"""Adapt from https://github.com/FMInference/H2O/blob/main/h2o_hf/run_summarization.py
Used to generate summaries (on an eval. set) with cache pruning enabled
(can be adapted to other common task-based benchmarks)
"""
import argparse
import json
import os.path

import tqdm
import torch

import rouge
import numpy as np

from utils import *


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

    parser.add_argument('--enable_h2o_cache', action='store_true')
    parser.add_argument('--enable_sink_cache', action='store_true')

    parser.add_argument("--sample_num", type=int, default=100, help="number of samples from dataset to evaluate")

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

def prep_data(input_path, sample_num):
    """ Gather input prompts """
    requests = []
    with open(input_path, 'r') as f:
        for line in f:
            if line.strip() != '':
                requests.append(json.loads(line))
    
    if sample_num < len(requests):
        print('Sample {} Examples from {} samples'.format(args.sample_num, len(requests)))
        requests = requests[:args.sample_num]
    return requests

@torch.no_grad()
def eval_loop(args, model, tokenizer, requests):
    """ LLM inference loop over input prompts """
    results = []
    r1, r2, rl = [], [], []
    metric_func = rouge.Rouge()
    
    pbar = tqdm.tqdm(total=len(requests))
    for request in requests:
        result = {'result': {}} #, 'request': request}
        prompt = request['article']
        label = request['summary_gt']

        # decoding
        input_ids = tokenizer(prompt, add_special_tokens=False, return_tensors='pt').input_ids.to(model.device)
        outputs = model.generate(
                input_ids=input_ids,
                max_length=request['max_tokens'] + len(input_ids[0]),
                temperature=request['temperature'],
                top_p=request['top_p'],
                do_sample=True,
                num_return_sequences=request['n'],
                return_dict_in_generate=True, output_scores=True,
                use_cache=True
            )

        # post-process decoded tokens
        generate_text = tokenizer.decode(outputs['sequences'].squeeze(0)[len(input_ids[0]):])
        generate_text = generate_text[: generate_text.find(request['stop'][0])]

        # compute metrics
        scores = metric_func.get_scores(generate_text, label)[0]
        r1.append(scores['rouge-1']['f'])
        r2.append(scores['rouge-2']['f'])
        rl.append(scores['rouge-l']['f'])

        # saving outputs
        result['result'] = {
            "decoded_text": generate_text,
            "gt_text": label,
            "input_length": input_ids.size(1),
            "rouge-1": round(scores['rouge-1']['f'], 4),
            "rouge-2": round(scores['rouge-2']['f'], 4),
            "rouge-l": round(scores['rouge-l']['f'], 4)
            }
        
        pbar.update(1)
        pbar.set_description(
            'input_len: {}, rouge-1: {:.6f}, rouge-2: {:.6f}, rouge-l: {:.6f}'.format(
                input_ids.size(1), np.mean(r1), np.mean(r2), np.mean(rl))
            )
        results.append(result)
        
    pbar.close()
    stats_desc = 'Results: Rouge-1: {:.6f}, Rouge-2: {:.6f}, Rouge-l: {:.6f}'.format(np.mean(r1), np.mean(r2), np.mean(rl))
    results = [{'stats_all': stats_desc}] + results
    print(stats_desc)
    
    return results

def save_results(results, output_path, exp_name):
    if not os.path.exists(output_path): os.makedirs(output_path)
    with open(os.path.join(output_path, f"{exp_name}.jsonl"), 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')
    print("Results saved at", os.path.join(output_path, f"{exp_name}.jsonl"))


if __name__ == '__main__':
    
    args = parse_args()
    set_seed(args.seed)
    
    if args.enable_h2o_cache: algo = 'h2o'
    elif args.enable_sink_cache: algo = 'sink'
    else: algo = None
    model, tokenizer = load(args.model_name, args.cache_dir, algo, hh_size=args.hh_size, sink_size=args.sink_size, recent_size=args.recent_size)

    if args.batch_size > 1:
        tokenizer.pad_token = tokenizer.eos_token
    
    model.eval()
    model = model.to(args.device)

    requests = prep_data(args.input_path, args.sample_num)
    results = eval_loop(args, model, tokenizer, requests)
    save_results(results, args.output_path, args.exp_name)