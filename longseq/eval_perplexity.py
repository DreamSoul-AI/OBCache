"""Adapt from https://github.com/mit-han-lab/streaming-llm/tree/main/examples
Used to evaluate perplexity with H2O cache enabled
"""
import argparse
import os.path

import tqdm
import torch
import copy

import numpy as np

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from datasets import Dataset as HF_Dataset
from models.modify_opt_modeling import convert_kvcache_opt_heavy_recent, OPTAttention_Mask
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

    parser.add_argument("--hh_size", type=int, default=1024)
    parser.add_argument("--recent_size", type=int, default=1024)
    parser.add_argument("--heavy_ratio", type=float, default=0.1)
    parser.add_argument("--recent_ratio", type=float, default=0.1)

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


def load(args):
    """
    Load model & tokenizer (with heavy hitter implemented)
    """
    model_name = args.model_name
    config = AutoConfig.from_pretrained(model_name, cache_dir=args.cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, cache_dir=args.cache_dir)
    model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=args.cache_dir)

    if args.batch_size > 1:
        tokenizer.pad_token = tokenizer.eos_token

    if args.enable_h2o_cache:
        print('Enabling H2O KV cache')
        # config.hh_size = args.hh_size
        # config.recent_size = args.recent_size
        config.heavy_ratio = args.heavy_ratio
        config.recent_ratio = args.recent_ratio
        checkpoint = copy.deepcopy(model.state_dict())
        model = convert_kvcache_opt_heavy_recent(model, config)
        model.load_state_dict(checkpoint)

    return model, tokenizer

@torch.no_grad()
def eval_ppl_loop(args, model, tokenizer, data: HF_Dataset, num_eval_tokens = 4000000):
    if args.output_path:
        os.makedirs(args.output_path, exist_ok=True)
        f = open(os.path.join(args.output_path, f"{args.exp_name}.txt"), "w")
    
    loss_fn = torch.nn.CrossEntropyLoss(reduction="none")

    past_key_values = None
    eval_tokens, nlls = 0, []

    # take the first seq as pre-filling stage
    prefill_encodings = tokenizer(data["text"][3], return_tensors="pt") # better choose a long text prompt
    outputs = model(prefill_encodings.input_ids.to(model.device), 
                    labels=prefill_encodings.input_ids.to(model.device), 
                    use_cache=True)
    past_key_values = outputs.past_key_values
    nlls.append(outputs.loss.unsqueeze(0))
    attn_layer = model.get_decoder().layers[0].self_attn
    print(f"heavy_budget: {attn_layer.heavy_budget} recent_budget: {attn_layer.recent_budget} cache_budget: {attn_layer.cache_budget}", file=f)
    print(f"[prefilling] nll: {nlls[0].item():.2f}, ppl: {torch.exp(nlls[0]).item():.2f}", file=f)
    
    # decoding loop (with teacher forcing)
    for text in data["text"][4:args.sample_num+3]:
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
            desc = f"[decoding] nll: {neg_log_likelihood.item():.2f}, ppl: {torch.exp(neg_log_likelihood).item():.2f}" \
                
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

    model, tokenizer = load(args)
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
    --exp_name wikitext_opt125m_ppl \
    --sample_num 5 \
    --cache_dir ../../ \
    --enable_h2o_cache \
    --no_cuda

"""