import os
import argparse
import time
import torch
from tqdm import tqdm
import numpy as np

import sys
sys.path.append("../../EfficientKV")

from obc.utils import enable_optimal_brain_kv
from utils import load_model_and_tokenizer, load_kv_cache, seed_everything


def load_data(data_name):
    from datasets import load_dataset
    if data_name == "wikitext-2":
        data = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
        text = data['text']
    elif data_name == "pg19":
        from datasets import load_dataset
        data = load_dataset("emozilla/pg19-test", split="test")
        text = data['text']
    return text

def split_data(data, tokenizer, num_eval_tokens, num_trials):
    """
    Splits the data into trials for evaluation.
    Returns: trial_data(dict): each value is a list of sentences for that trial
    """
    
    all_text = " ".join(data)
    raw_sentences = [s.strip() for s in all_text.split(".") if s.strip()]
    sentences = [s + '.' for s in raw_sentences] 

    trial_data = {f'trial_{i}': [] for i in range(1, num_trials + 1)}
    trial_idx, trial_total_seq_len = 1, 0
    for sent in sentences:
        sent_len = tokenizer(sent, return_tensors="pt").input_ids.size(1) 
        trial_total_seq_len += sent_len
        trial_data[f'trial_{trial_idx}'].append(sent)
        
        if trial_total_seq_len >= num_eval_tokens+500:
            trial_idx += 1
            trial_total_seq_len = 0
            if trial_idx > num_trials:
                break
    
    return trial_data

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--save_dir", type=str, default="", help="Path to save the results")
    parser.add_argument("--model_name", type=str, required=True, help="LLM model name")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the model")
    parser.add_argument("--precision", type=str, default="fp16", choices=["fp16", "bf16", "fp32"], help="Model precision")
    parser.add_argument("--hf_cache_dir", type=str, default=None, help="Hugging Face cache directory")

    parser.add_argument("--num_eval_token", type=int, default=4000000, help="Number of tokens to evaluate")
    parser.add_argument("--num_trials", type=int, default=5, help="Number of trials for evaluation")

    parser.add_argument("--data_name", type=str, default="wikitext-2", choices=["wikitext-2", "pg19", "c4"], help="Dataset to evaluate on")

    parser.add_argument("--cache_type", type=str, default="obc_p2",)
    parser.add_argument("--special_token_num", type=int, default=4, help="Number of special tokens in the cache")
    parser.add_argument("--recent_token_num", type=int, default=2048, help="Number of tokens in the cache")
    parser.add_argument("--special_token_ratio", type=float, default=None, help="Ratio of special tokens in the cache")
    parser.add_argument("--recent_token_ratio", type=float, default=None, help="Ratio of recent tokens in the cache")
    
    args = parser.parse_args()
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return args

def main():
    args = parse_args()
    seed_everything(42)

    model, tokenizer = load_model_and_tokenizer(args.model_path, 
                                                args.precision, 
                                                args.hf_cache_dir, 
                                                flash_attn=(args.cache_type == 'full'))  
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    print("Model, tokenizer loaded.")
    model = model.to(args.device)
    print(f"Model moved to {args.device}")

    if args.cache_type != 'full':
        enable_optimal_brain_kv(model, model_name="llama" if "llama" in args.model_name.lower() else "qwen2")
        # consider using long-context models if ppl test context exceeds pretrained context length

    past_key_values = load_kv_cache(args.cache_type, 
                                    num_recent_tokens=args.recent_token_num,
                                    num_special_tokens=args.special_token_num,
                                    decode_evict=True)
    print("Cache eviction algorithm loaded: \n", past_key_values)

    data = load_data(args.data_name)
    trial_data = split_data(data, tokenizer, args.num_eval_token, args.num_trials)

    save_file_folder = os.path.join(args.save_dir, args.data_name, args.model_name,
                                    f"{args.cache_type}_{args.special_token_num}+{args.recent_token_num}" if args.cache_type != 'full' else 'full')
    os.makedirs(save_file_folder, exist_ok=True)
    
    start_time = time.time()
    with torch.no_grad():
        evaluate_ppl(trial_data, args.num_eval_token,
                    model, tokenizer, past_key_values,
                    save_file_folder=save_file_folder,
                    position_rolling=False)

    end_time = time.time()
    print(f"Perplexity Evaluation completed in {end_time - start_time:.2f} seconds\n"
          f"Results saved to {save_file_folder}")


def evaluate_ppl(trial_data: dict[str, list[str]],
                 num_eval_tokens,
                 model, tokenizer, past_key_values, 
                 save_file_folder,
                 position_rolling=True):
    
    loss_fn = torch.nn.CrossEntropyLoss(reduction="none")

    if past_key_values is None: # full kv
        print("Evaluating with full kv budget...")
        for trial_name, sentences in trial_data.items():
            all_text = " ".join(sentences)
            input_ids = tokenizer(all_text, return_tensors="pt").input_ids.to(model.device)
            print("Total tokens in this trial:", input_ids.size(1))
            prefill_chunk_size = 1024 
            nlls, ppls = [], []
            for start_idx in range(0, input_ids.size(1)-1, prefill_chunk_size):
                print(f"Prefilling from token {start_idx} to {min(start_idx + prefill_chunk_size, input_ids.size(1)-1)}")
                end_idx = min(start_idx + prefill_chunk_size, input_ids.size(1)-1)
                position_ids = torch.arange(start_idx, end_idx, device=model.device).unsqueeze(0)
                outputs = model(input_ids[:, start_idx:end_idx].to(model.device),
                               position_ids=position_ids,
                               past_key_values=past_key_values,)
                past_key_values = outputs.past_key_values

                logits = outputs.logits.view(-1, model.config.vocab_size)
                label = input_ids[:, start_idx+1:end_idx+1].to(model.device).view(-1)
                neg_log_likelihood = loss_fn(logits, label)
                perplexity = torch.exp(neg_log_likelihood)
                nlls.extend(neg_log_likelihood.tolist())
                ppls.extend(perplexity.tolist())

            with open(os.path.join(save_file_folder, f"{trial_name}.txt"), "w") as f:
                for idx, nll in enumerate(nlls):
                    desc = (f"[{trial_name}] eval_tokens: {idx+1} "
                        f"nll: {nll:.4f}, ppl: {ppls[idx]:.4f}")
                    f.write(desc + "\n")
                f.write(f"[{trial_name}] Final perplexity evaluated on all {input_ids.size(1)-1} tokens: {np.exp(np.mean(nlls)):.4f}")
        return

    max_cache_size = past_key_values.get_max_cache_shape()
    
    for trial_name, sentences in trial_data.items():
        nlls = []
        past_key_values.reset()
        with open(os.path.join(save_file_folder, f"{trial_name}.txt"), "w") as f:
            pbar = tqdm(total=num_eval_tokens, desc=f"Evaluating {trial_name}")
            all_text = " ".join(sentences)
            input_ids = tokenizer(all_text, return_tensors="pt").input_ids.to(model.device)
            print("Total tokens in this trial:", input_ids.size(1))
            for idx in range(input_ids.size(1)-1):
                input_id = input_ids[:, idx:idx+1].to(model.device)
                label = input_ids[:, idx+1:idx+2].to(model.device).view(-1)
                position_ids = torch.tensor([[idx]], device=model.device, 
                                         dtype=torch.long) if not position_rolling else None
                outputs = model(input_id, position_ids=position_ids,
                                past_key_values=past_key_values, 
                                output_attentions=True)
                logits = outputs.logits.view(-1, model.config.vocab_size)

                neg_log_likelihood = loss_fn(logits, label)
                perplexity = torch.exp(neg_log_likelihood)
                nlls.append(neg_log_likelihood)
                pbar.update(1)

                desc = (f"[{trial_name}] eval_tokens: {pbar.n} cache budget: {past_key_values.get_seq_length()} "
                            f"nll: {neg_log_likelihood.item():.4f}, ppl: {perplexity.item():.4f}")
                pbar.set_description(desc)
                
                f.write(desc + "\n")
                f.flush()
                if pbar.n >= num_eval_tokens:
                    break

            ppl = torch.exp(torch.stack(nlls).mean())
            print(f"[{trial_name}] Final perplexity evaluated on all {pbar.n} tokens:", ppl.item(), file=f, flush=True)
            if len(nlls) > max_cache_size:
                ppl_above_maxlen = torch.exp(torch.stack(nlls[max_cache_size:]).mean())
                print(f"[{trial_name}] Final perplexity evaluated on {max_cache_size+1} ~ {pbar.n} tokens when cache is evicted", ppl_above_maxlen.item(), file=f, flush=True)

        f.close()

    return


if __name__ == "__main__":
    main()

"""
for method in h2o+ptb_window obc_value_p2; do
    python pred.py \
        --save_dir ../../../obc_exp_results/exp_ppl \
        --model_name Qwen-2.5-7B-Instruct \
        --data_name pg19 \
        --model_path Qwen/Qwen2.5-7B-Instruct \
        --hf_cache_dir ../../../llm_ckpts \
        --precision bf16 \
        --cache_type $method \
        --special_token_num 32 \
        --recent_token_num 992 \
        --num_eval_token 5000 \
        --num_trials 1
done
"""   