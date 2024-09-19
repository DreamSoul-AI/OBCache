import os, torch

from tqdm import tqdm
import numpy as np


"""adapted from https://github.com/mit-han-lab/streaming-llm/tree/main"""
def eval_long_ppl(model, # hf causal lm
                  tokenizer, # hf tokenizer
                  data, # hf dataset
                  kv_quant_func = None,
                  k_bits = 8, v_bits = 8,
                  num_samples = 100, 
                  num_eval_tokens = None,
                  device = "cuda",
                  output_dir = "",):

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        f = open(f"{output_dir}/log.txt", "w")

    model = model.to(device)
    model.eval()
    loss_fn = torch.nn.CrossEntropyLoss(reduction="none")

    past_key_values = None
    eval_tokens, nlls = 0, []
    for text in data["text"][: num_samples]:
        encodings = tokenizer(text, return_tensors="pt")
        seq_len = encodings.input_ids.size(1)
        print(f"seq_len: {seq_len}")
        pbar = tqdm(range(0, seq_len - 1))
        for idx in pbar:
            # decoding loop (with teacher forcing)
            input_ids = encodings.input_ids[:, idx:idx+1].to(device)
            print("iteration: ", eval_tokens+1)
            with torch.no_grad():
                outputs = model(
                    input_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                logits = outputs.logits.view(-1, model.config.vocab_size)
                past_key_values = outputs.past_key_values
                label = encodings.input_ids[:, idx+1 : idx+2].to(logits.device).view(-1)
                neg_log_likelihood = loss_fn(logits, label)
                if kv_quant_func is not None:
                    past_key_values, codes, losses = kv_quant_func(past_key_values)
                    k_ct_loss = np.mean([l[0].item() for l in losses])
                    v_ct_loss = np.mean([l[1].item() for l in losses])
                    k_active = np.mean([q[0].unique().numel() / 2**k_bits for q in codes])
                    v_active = np.mean([q[1].unique().numel() / 2**v_bits for q in codes])

            nlls.append(neg_log_likelihood)
            desc = f"nll: {neg_log_likelihood.item():.2f}, ppl: {torch.exp(neg_log_likelihood).item():.2f}, " \
                f"k_commit: {k_ct_loss:.3f}, v_commit: {v_ct_loss:.3f}, " \
                f"k_active: {k_active:.2f}, v_active: {v_active:.2f}"
            pbar.set_description(desc)
            if output_dir:
                print(desc, file=f, flush=True)
            eval_tokens += 1
            if num_eval_tokens is not None and eval_tokens >= num_eval_tokens:
                break
        if num_eval_tokens is not None and eval_tokens >= num_eval_tokens:
            break
    
    ppl = torch.exp(torch.stack(nlls).mean())
    print(ppl.item())
    
    if output_dir:
        f.close()
        with open(f"{output_dir}/ppl.txt", "w") as f:
            f.write(f"{ppl.item()}\n")
    return


def train_prefill(model, # hf causal lm
                  data_loader, # torch DataLoader
                  kv_quant_func = None,
                  k_bits = 8, v_bits = 8,
                  num_eval_tokens = 100,
                  num_train_steps = 1000,
                  device = "cuda",
                  output_dir = "",):

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        f = open(f"{output_dir}/log.txt", "w")

    model = model.to(device)
    model.eval()

    eval_tokens, nlls = 0, []
    pbar = tqdm(range(0, num_train_steps))
    print('input id shape: ', next(iter(data_loader))['input_ids'].size())
    while True:
        for i, inputs in enumerate(data_loader):

            with torch.no_grad():
                outputs = model(
                    inputs["input_ids"].to(device),
                    inputs['attention_mask'].to(device), 
                    labels = inputs['labels'].to(device),
                    past_key_values=None,
                    use_cache=True,
                )
                neg_log_likelihood = outputs.loss
                if kv_quant_func is not None:
                    quant_past_key_values, codes, losses = kv_quant_func(outputs.past_key_values)
                    k_ct_loss = np.mean([l[0].item() for l in losses])
                    v_ct_loss = np.mean([l[1].item() for l in losses])
                    k_active = np.mean([q[0].unique().numel() / 2**k_bits for q in codes])
                    v_active = np.mean([q[1].unique().numel() / 2**v_bits for q in codes])

            nlls.append(neg_log_likelihood)
            desc = f"nll: {neg_log_likelihood.item():.2f}, ppl: {torch.exp(neg_log_likelihood).item():.2f}, " \
                f"k_commit: {k_ct_loss:.3f}, v_commit: {v_ct_loss:.3f}, " \
                f"k_active: {k_active:.2f}, v_active: {v_active:.2f}"
            pbar.set_description(desc)
            pbar.update(1)
            if output_dir:
                print(desc, file=f, flush=True)
            eval_tokens += inputs["input_ids"].size(1) * inputs["input_ids"].size(0)
            
            if eval_tokens >= num_eval_tokens or pbar.n == num_train_steps-1:
                break
        if eval_tokens >= num_eval_tokens or pbar.n == num_train_steps-1:
            break
    
    ppl = torch.exp(torch.stack(nlls).mean())
    print(ppl.item())
    
    if output_dir:
        f.close()
        with open(f"{output_dir}/ppl.txt", "w") as f:
            f.write(f"{ppl.item()}\n")
    return