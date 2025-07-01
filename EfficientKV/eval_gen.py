# evaluation pipeline for text-generation-based tasks, e.g., summarization, translation, etc.
import argparse, tqdm, json, os
import torch

import rouge
import numpy as np

from utils_lm.generation_utils import LMGenerator, LMGenerationConfig
from utils import *



def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_path", type=str, default="", help="Path to the input data")
    parser.add_argument("--save_path", type=str, default="", help="Path to save the results")
    parser.add_argument("--exp_name", type=str, default="", help="Experiment name")

    parser.add_argument("--model_name", type=str, default="", help="LLM model name")
    parser.add_argument("--num_eval_sample", type=int, default=1000, help="Number of prompts to complete")

    parser.add_argument("--cache_type", type=str, default="sink-cache", choices=["sink-cache", "h2o-cache", "cam-cache", "ob-cache", "recent-cache"],)
    parser.add_argument("--special_token_num", type=int, default=4, help="Number of special tokens in the cache")
    parser.add_argument("--cache_bugdet_num", type=int, default=2048, help="Number of tokens in the cache")
    parser.add_argument("--special_token_ratio", type=float, default=None, help="Ratio of special tokens in the cache")
    parser.add_argument("--cache_budget_ratio", type=float, default=None, help="Ratio of cache budget")
    parser.add_argument("--p", type=int, default=1, help="norm p")
    
    parser.add_argument("--seed", type=int, default=42, help="random seed for initialization")
    parser.add_argument("--no_cuda", action="store_true", help="Avoid using CUDA when available")
    args = parser.parse_args()

    args.device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    args.n_gpu = 0 if args.no_cuda else torch.cuda.device_count()
    return args


def prep_data(input_path, num_eval_sample):
    requests = []
    with open(input_path, 'r') as f:
        for line in f:
            if line.strip() != '':
                requests.append(json.loads(line))
    
    if num_eval_sample < len(requests):
        requests = requests[:num_eval_sample]
    return requests


def save_results(results, output_path, exp_name):
    if not os.path.exists(output_path): os.makedirs(output_path)
    with open(os.path.join(output_path, f"{exp_name}.jsonl"), 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')
    print("Results saved at", os.path.join(output_path, f"{exp_name}.jsonl"))


def run():
    args = parse_args()
    seed_everything(args.seed)

    model, tokenizer, past_key_values = load_models(args.model_name, cache_config=make_cache_config(args))
    model.half().eval()
    model = model.to(args.device)
    print(f"model loaded on {args.device}")

    requests = prep_data(args.input_path, args.num_eval_sample)
    print("data loaded -- {} samples to evaluate".format(len(requests)))

    apply_chat_template = "Instruct" in model.name_or_path or "chat" in model.name_or_path
    if apply_chat_template:
        print("Apply chat template for generation...")
    
    results = []
    r1, r2, rl = [], [], []
    metric_func = rouge.Rouge()
    
    pbar = tqdm.tqdm(total=len(requests), desc="LLM evaluating...")
    for request in requests:
        prompt = request['article']
        if apply_chat_template:
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = prompt

        past_key_values.reset() # reset cache for each new prompt
        input_ids = tokenizer.encode(text, add_special_tokens=False, return_tensors="pt").to(model.device)
        outputs = model.generate(
                    input_ids=input_ids, 
                    past_key_values=past_key_values,
                    return_dict_in_generate=True,
                    output_attentions=True,
                    max_length=request['max_tokens'] + input_ids.size(1), 
                    num_return_sequences=request['n'],
                    output_scores=True,
                    do_sample=True, 
                    temperature=request['temperature'], 
                    top_k=0, 
                    top_p=request['top_p']
                )
        generated_text = tokenizer.decode(outputs['sequences'].squeeze(0)[input_ids.size(1):])        
        generated_text = generated_text[: generated_text.find(request['stop'][0])]

        scores = metric_func.get_scores(generated_text, request['summary_gt'])[0]
        r1.append(scores['rouge-1']['f'])
        r2.append(scores['rouge-2']['f'])
        rl.append(scores['rouge-l']['f'])

        results.append({
            "decoded_text": generated_text,
            "gt_text": request['summary_gt'],
            "input_length": input_ids.size(1),
            "rouge-1": round(scores['rouge-1']['f'], 6),
            "rouge-2": round(scores['rouge-2']['f'], 6),
            "rouge-l": round(scores['rouge-l']['f'], 6)
        })
        pbar.update(1)
        pbar.set_description(
            'input_len: {}, rouge-1: {:.6f}, rouge-2: {:.6f}, rouge-l: {:.6f}'.format(
                input_ids.size(1), np.mean(r1), np.mean(r2), np.mean(rl))
            )
    pbar.close()
    
    stats = '[Evaluation Results] Rouge-1: {:.6f}, Rouge-2: {:.6f}, Rouge-l: {:.6f}'.format(np.mean(r1), np.mean(r2), np.mean(rl))
    print(stats)

    results = [{"stats_avg": stats}] + results
    save_results(results, args.save_path, args.exp_name)


if __name__ == "__main__":
    run()


"""

python eval_gen.py \
    --input_path ../data/helm/xsum_0shot.jsonl \
    --save_path ../exp_summ/ \
    --exp_name toy_xsum0shot_sink_4_256__test \
    --model_name qwen2 \
    --cache_config_path conf/kv/sink_base.yaml \
    --num_eval_sample 5

    
python eval_gen.py \
    --input_path ../data/helm/xsum_0shot.jsonl \
    --save_path ../exp_summ/ \
    --exp_name toy_xsum0shot_h2o_128_256__test \
    --model_name qwen2 \
    --cache_config_path conf/kv/h2o_base.yaml \
    --num_eval_sample 1
"""