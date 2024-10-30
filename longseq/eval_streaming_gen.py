"""Adapt from https://github.com/mit-han-lab/streaming-llm/tree/main/examples
Used to perform real-time generation with H2O cache enabled
"""
import argparse

import tqdm
import torch
import copy

import numpy as np

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from models.modify_opt_modeling import convert_kvcache_opt_heavy_recent, OPTAttention_Mask
from utils import *


def set_seed(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_name", type=str, default="")
    parser.add_argument("--cache_dir", type=str, default=None)

    parser.add_argument("--hh_size", type=int, default=1024)
    parser.add_argument("--recent_size", type=int, default=1024)
    parser.add_argument("--heavy_ratio", type=float, default=0.1)
    parser.add_argument("--recent_ratio", type=float, default=0.1)
    parser.add_argument("--max_gen_len", type=int, default=32)

    parser.add_argument('--enable_h2o_cache', action='store_true')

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


def prep_data():
    """
    Gather input prompts
    """
    prompt_text = 'In a small, bustling cafe nestled in the heart of a vibrant city, ' \
                'a serendipitous event unfolded, ' \
                'leaving a lasting impression on all who witnessed it. ' \
                'As the patrons sat sipping their coffees and engaging in animated conversations, ' \
                'a talented street musician entered the cafe, carrying a weathered guitar and radiating an aura of creativity.'

    return prompt_text*29


@torch.no_grad()
def gen_loop(args, model, tokenizer, prompt_text):
    """
    LLM greedy generation loop over one single prompt
    """
    
    # prefill
    past_key_values = None
    input_ids = tokenizer(prompt_text, add_special_tokens=False, return_tensors='pt').input_ids.to(model.device)
    print("prompt len:", input_ids.size(1))

    outputs = model(input_ids, past_key_values=past_key_values)
    past_key_values = outputs.past_key_values
    pred_token_idx = outputs.logits[:, -1, :].argmax(dim=-1).unsqueeze(1)

    attn_layer = model.get_decoder().layers[0].self_attn
    print(f"heavy_budget: {attn_layer.heavy_budget} recent_budget: {attn_layer.recent_budget} cache_budget: {attn_layer.cache_budget}")
    
    generated_ids = [pred_token_idx.item()]
    pos = 0
    # decode
    for _ in range(args.max_gen_len-1):
        outputs = model(pred_token_idx, past_key_values=past_key_values)
        past_key_values = outputs.past_key_values
        pred_token_idx = outputs.logits[:, -1, :].argmax(dim=-1).unsqueeze(1)

        generated_ids.append(pred_token_idx.item())
        generated_text = tokenizer.decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
                spaces_between_special_tokens=False,
            ).strip().split(" ")
        
        now = len(generated_text) - 1
        if now > pos:
            print(" ".join(generated_text[pos:now]), end=" ", flush=True)
            pos = now

        if pred_token_idx == tokenizer.eos_token_id:
            break

    print(" ".join(generated_text[pos:]), flush=True)
    return past_key_values

if __name__ == '__main__':
    
    args = parse_args()
    set_seed(args)

    model, tokenizer = load(args)
    model.eval()
    model = model.to(args.device)
    
    results = gen_loop(args, model, tokenizer, prep_data())

    # visualize_h2o(model)


"""
python eval_streaming_gen.py \
    --model_name facebook/opt-125m \
    --cache_dir ../../ \
    --max_gen_len 3000 \
    --enable_h2o_cache \
    --no_cuda
"""