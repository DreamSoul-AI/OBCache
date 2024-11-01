"""Adapt from https://github.com/mit-han-lab/streaming-llm/tree/main/examples
Used to perform real-time generation with H2O cache enabled
"""
import argparse

import torch
import numpy as np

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

    parser.add_argument("--hh_size", type=int, default=None)
    parser.add_argument("--recent_size", type=int, default=None)
    parser.add_argument("--hh_ratio", type=float, default=None)
    parser.add_argument("--recent_ratio", type=float, default=None)
    parser.add_argument("--real_drop", action="store_true")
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
            ).strip().split(" ") # NOTE: when tokens are repetitive, this can yield no flush display bugs
        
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

    model, tokenizer = load(args.model_name, args.cache_dir, args.enable_h2o_cache, 
                            args.hh_size, args.recent_size, args.hh_ratio, args.recent_ratio, 
                            args.real_drop)
    if args.batch_size > 1:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    model = model.to(args.device)
    
    results = gen_loop(args, model, tokenizer, prep_data())

    # visualize_h2o(model)


"""
python eval_streaming_gen.py \
    --model_name facebook/opt-125m \
    --cache_dir ../../ \
    --hh_size 24 \
    --recent_size 256 \
    --max_gen_len 3000 \
    --enable_h2o_cache \
    --no_cuda

python eval_streaming_gen.py \
    --model_name facebook/opt-125m \
    --cache_dir ../../ \
    --hh_ratio 0.1 \
    --recent_ratio 0.1 \
    --max_gen_len 3000 \
    --enable_h2o_cache \
    --no_cuda
"""