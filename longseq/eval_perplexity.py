"""Adapt from https://github.com/mit-han-lab/streaming-llm/tree/main/examples
Used to evaluate perplexity with H2O cache enabled
"""
import argparse
import os.path
import tqdm
import torch
import numpy as np

from datasets import Dataset as HF_Dataset
from utils import *

def set_seed(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_path", type=str, default="")
    parser.add_argument("--output_path", type=str, default="")
    parser.add_argument("--exp_name", type=str, default="")

    parser.add_argument("--model_name", type=str, default="")
    parser.add_argument("--cache_dir", type=str, default=None)

    parser.add_argument("--hh_size", type=int, default=None)
    parser.add_argument("--recent_size", type=int, default=None)
    # parser.add_argument("--hh_ratio", type=float, default=None)
    # parser.add_argument("--recent_ratio", type=float, default=None)
    parser.add_argument("--real_drop", action="store_true")

    parser.add_argument('--enable_h2o_cache', action='store_true')

    parser.add_argument("--sample_num", type=int, default=100)
    parser.add_argument("--eval_token_num", type=int, default=4000000)
    parser.add_argument("--k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42, help="random seed for initialization")
    parser.add_argument("--no_cuda", action="store_true", help="Avoid using CUDA when available")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Whether to use 16-bit (mixed) precision (through NVIDIA apex) instead of 32-bit",
    )
    args = parser.parse_args()

    args.device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    args.n_gpu = 0 if args.no_cuda else torch.cuda.device_count()
    return args

@torch.no_grad()
def eval_ppl_loop(args, model, tokenizer, data: HF_Dataset, num_eval_tokens = 4000000):
    if args.output_path:
        os.makedirs(args.output_path, exist_ok=True)
        f = open(os.path.join(args.output_path, f"{args.exp_name}.txt"), "w")
    
    loss_fn = torch.nn.CrossEntropyLoss(reduction="none")

    past_key_values = None
    eval_tokens, nlls = 0, []
    
    if args.enable_h2o_cache:
        attn_layer = model.get_decoder().layers[0].self_attn
        print(f"heavy_budget: {attn_layer.heavy_budget} recent_budget: {attn_layer.recent_budget} cache_budget: {attn_layer.cache_budget}", file=f)
    
    # decoding loop (with teacher forcing)
    for text in data["text"][:args.sample_num]:
        encodings = tokenizer(text, return_tensors="pt")
        seq_len = encodings.input_ids.size(1)
        
        pbar = tqdm.tqdm(range(0, seq_len-1))
        for idx in pbar:
            
            input_ids = encodings.input_ids[:, idx:idx+1].to(model.device)
            outputs = model(
                input_ids,
                past_key_values=past_key_values,
                use_cache=True,
            )
            logits = outputs.logits.view(-1, model.config.vocab_size)
            past_key_values = outputs.past_key_values
            label = encodings.input_ids[:, idx+1 : idx+2].to(logits.device).view(-1)
            neg_log_likelihood = loss_fn(logits, label)

            nlls.append(neg_log_likelihood)
            desc = f"[decoding] eval_tokens: {eval_tokens} nll: {neg_log_likelihood.item():.2f}, ppl: {torch.exp(neg_log_likelihood).item():.2f}" \
                
            pbar.set_description(desc)
            if args.output_path:
                print(desc, file=f, flush=True)
            eval_tokens += 1
            if eval_tokens >= num_eval_tokens:
                break
        if eval_tokens >= num_eval_tokens:
            break
    
    ppl = torch.exp(torch.stack(nlls).mean())
    print(f"Final perplexity evaluated on {eval_tokens} tokens:", ppl.item())

if __name__ == "__main__":

    args = parse_args()
    set_seed(args)

    model, tokenizer = load(args.model_name, args.cache_dir, args.enable_h2o_cache, 
                            args.hh_size, args.recent_size, None, None, 
                            args.real_drop)
    if args.batch_size > 1:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    model = model.to(args.device)

    from datasets import load_dataset
    data = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')

    eval_ppl_loop(args, model, tokenizer, data, args.eval_token_num)
    visualize_h2o(model)


"""
python eval_perplexity.py \
    --model_name facebook/opt-125m \
    --output_path ../../outputs/h2o \
    --exp_name wikitext_opt125m_baseline \
    --sample_num 5000 \
    --eval_token_num 2500 \
    --cache_dir ../../ \
    --no_cuda

"""