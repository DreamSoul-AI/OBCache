"""Adapt from https://github.com/mit-han-lab/streaming-llm/tree/main/examples
Used to perform real-time generation with cache pruning enabled
"""
import argparse
import os
import json

import torch
import torch.nn.functional as F

from utils import *
from utils_real_drop.modify_opt_h2o import OPTAttentionH2O
from utils_real_drop.modify_opt_sink import OPTAttentionSink

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_path", type=str, default="")
    parser.add_argument("--output_path", type=str, default="")
    parser.add_argument("--exp_name", type=str, default="")

    parser.add_argument("--model_name", type=str, default="")
    parser.add_argument("--cache_dir", type=str, default=None)

    parser.add_argument("--hh_size", type=int, default=None)
    parser.add_argument("--sink_size", type=int, default=None)
    parser.add_argument("--recent_size", type=int, default=None)
    
    parser.add_argument("--min_gen_len", type=int, default=0)
    parser.add_argument("--max_gen_len", type=int, default=1024)

    parser.add_argument('--enable_h2o_cache', action='store_true')
    parser.add_argument('--enable_sink_cache', action='store_true')

    parser.add_argument("--sample_num", type=int, default=10)
    parser.add_argument("--top_k", type=int, default=-1)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--min_gen_len", type=int, default=0)
    parser.add_argument("--max_gen_len", type=int, default=1000)
    parser.add_argument("--do_sample", action="store_true")

    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--no_cuda", action="store_true", help="Avoid using CUDA when available")
    
    parser.add_argument("--half_prec", action="store_true")
    args = parser.parse_args()

    args.device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    args.n_gpu = 0 if args.no_cuda else torch.cuda.device_count()
    return args


def prep_data(input_path):
    requests = []
    with open(input_path, 'r') as f:
        for line in f:
            if line.strip() != '':
                requests.append(json.loads(line))
    return requests


@torch.no_grad()
def lm_generate(model, tokenizer, input_ids, past_key_values, min_gen_len, max_gen_len, temperature, do_sample, top_k, top_p, f=None):
    """lm response at individual round"""
    def decode_next_from_logits(logits):
        logits = logits / temperature
        logits = top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)
        if do_sample:   next_token = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        else:   next_token = torch.argmax(logits, dim=-1).unsqueeze(1)
        return next_token
    
    # pre-filling
    outputs = model(
        input_ids=input_ids,
        past_key_values=past_key_values,
        use_cache=True,
    )
    past_key_values = outputs.past_key_values
    pred_token_idx = decode_next_from_logits(outputs.logits[:, -1, :])
    generated_ids = [pred_token_idx.item()]
    
    # decoding
    pos = 0
    for step in range(max_gen_len - 1):
        outputs = model(
            input_ids=pred_token_idx,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = outputs.past_key_values
        pred_token_idx = decode_next_from_logits(outputs.logits[:, -1, :])
        generated_ids.append(pred_token_idx.item())
        
        generated_text = (
            tokenizer.decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
                spaces_between_special_tokens=False,
            )
            .strip()
            .split(" ")
        )

        now = len(generated_text) - 1
        if now > pos:
            print(" ".join(generated_text[pos:now]), end=" ", file=f, flush=True)
            pos = now

        if pred_token_idx == tokenizer.eos_token_id and step+1 >= min_gen_len:
            break
    print(" ".join(generated_text[pos:]), file=f, flush=True)
    return past_key_values

@torch.no_grad()
def streaming_inference(args, model, tokenizer, prompts,
                        min_gen_len=0,
                        max_gen_len=1000, 
                        temperature=1.0, 
                        do_sample=True, 
                        top_k=0, 
                        top_p=1.0,):
    if args.output_path:
        print("saving output into ", os.path.join(args.output_path, f"{args.exp_name}.txt"))
        os.makedirs(args.output_path, exist_ok=True)
        f = open(os.path.join(args.output_path, f"{args.exp_name}.txt"), "w")
    else:
        f = None

    past_key_values = None
    for idx, prompt in enumerate(prompts):
        print(f"\n\n-----------------------------------ROUND {idx+1} START-----------------------------------\n\n", file=f)
        prompt = "USER: " + prompt + "\n\nASSISTANT: " # input format for lmsys/vicuna models
        print("\n" + prompt, file=f, end="")
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids
        input_ids = input_ids.to(model.device)
        seq_len = input_ids.shape[1]

        if past_key_values is not None:
            space_needed = seq_len 
            for name, m in model.named_modules():
                if isinstance(m, OPTAttentionSink) or isinstance(m, OPTAttentionH2O):
                    layer_idx = int(name.split(".")[3])
                    past_key_values = list(past_key_values)
                    past_key_values[layer_idx] = m.evict_fn.evict_for_space(past_key_values[layer_idx], space_needed) 
                    
        past_key_values = lm_generate(
            model, tokenizer, input_ids, past_key_values,min_gen_len=min_gen_len, max_gen_len=max_gen_len,
            temperature=temperature, do_sample=do_sample, top_k=top_k, top_p=top_p, f=f
        )
        print(f"\n\n-----------------------------------ROUND {idx+1} END----------------------------------\n\n", file=f)


if __name__ == '__main__':
    
    args = parse_args()
    set_seed(args.seed)

    if args.enable_h2o_cache: algo = 'h2o'
    elif args.enable_sink_cache: algo = 'sink'
    else: algo = None
    model, tokenizer = load(args.model_name, args.cache_dir, algo, 
                            hh_size=args.hh_size, sink_size=args.sink_size, recent_size=args.recent_size,
                            half_prec=args.half_prec)

    model.eval()
    model = model.to(args.device)
    
    requests = prep_data(args.input_path)
    prompts = []
    for sample in requests:
        prompts += sample["turns"]
    prompts = prompts[:args.sample_num]
    print("Number of prompts (user-agent conversations): ", len(prompts))

    streaming_inference(args, model, tokenizer, prompts, 
                        args.min_gen_len, args.max_gen_len,
                        args.temperature, args.do_sample, args.top_k, args.top_p)