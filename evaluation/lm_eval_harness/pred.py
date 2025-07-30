import argparse
import time
import json, tqdm
import torch
import os

from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.append('../../EfficientKV')
from prefill.utils import enable_obc_attention

def enable_cache_eviction(model, model_name, method, window_ratio=0.2, heavy_ratio=0.1):
    if method == 'h2o':
        use_act, p = False, 1
    elif method == 'obc_p1':
        use_act, p = True, 1
    elif method == 'obc_p2':
        use_act, p = True, 2
    else:
        use_act, p = None, None

    kv_conf = {
        'window_ratio': window_ratio,
        'heavy_ratio': heavy_ratio,
        'use_act': use_act,
        'p': p
        }
    if method != 'full':
        enable_obc_attention(model, model_name, kv_conf=kv_conf)
        print("Enabled OBC perfill-attention with method:", method, 'config:', kv_conf)


if __name__ == '__main__':
    """
    python pred.py \
        --data_dir ../lm_eval_outputs \
        --task openbookqa \
        --num_fewshot 0 \
        --save_dir ../lm_eval_outputs \
        --model_name qwen2-0.5b-instruct \
        --model_path Qwen/Qwen2-0.5B-Instruct \
        --window_ratio 0.2 \
        --heavy_ratio 0.1 \
        --method obc_p2
    """

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help='path to load the dataset jsonl files')
    parser.add_argument("--task", type=str, default='openbookqa', help='task name')
    parser.add_argument("--num_fewshot", type=int, default=0, help='number of few-shot examples')

    parser.add_argument("--save_dir", required=True, help='path to save the prediction jsonl files')    
    parser.add_argument("--model_name", type=str, default='qwen2-0.5b-instruct')
    parser.add_argument("--model_path", type=str, default='Qwen/Qwen2-0.5B-Instruct')
    parser.add_argument("--hf_cache_dir", type=str, default=None)
    parser.add_argument("--precision", type=str, default='fp16', choices=['fp16', 'bf16', 'fp32'], help='precision for model loading')

    parser.add_argument("--window_ratio", type=float, default=0.2)
    parser.add_argument("--heavy_ratio", type=float, default=0.1)
    parser.add_argument("--method", type=str, choices=['h2o', 'obc_p1', 'obc_p2', 'full'], default='obc_p2')

    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    start_time = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, cache_dir=args.hf_cache_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, trust_remote_code=True, 
                                                 attn_implementation='eager', # must set for obc prefill attention 
                                                 torch_dtype=torch.float16 if args.precision == 'fp16' else
                                                 torch.bfloat16 if args.precision == 'bf16' else torch.float32, 
                                                 cache_dir=args.hf_cache_dir).to(device)
    model = model.eval()
    
    enable_cache_eviction(
        model, args.model_name, args.method, 
        window_ratio=args.window_ratio, heavy_ratio=args.heavy_ratio
    )



    requests = []
    args.data_path = os.path.join(args.data_dir, args.task, f'input_{args.num_fewshot}shot.jsonl')
    with open(args.data_path, 'r') as f:
        for line in f:
            if line.strip() != '':
                requests.append(json.loads(line))

    os.makedirs(os.path.join(args.save_dir, args.task, f'pred_{args.num_fewshot}shot', args.model_name), exist_ok=True)
    args.save_path = os.path.join(args.save_dir, args.task, f'pred_{args.num_fewshot}shot/{args.model_name}/{args.method}-w{args.window_ratio}-h{args.heavy_ratio}.jsonl')
    with open(args.save_path, 'w') as f:
        with torch.no_grad():
            for request in tqdm.tqdm(requests, desc="Processing requests (prefilling)"):
                result = {'request': request, 'result': {}}
                prompt = request['prompt']
                input_ids = tokenizer(prompt, add_special_tokens=False, return_tensors='pt').input_ids.to(model.device)

                logits = model(input_ids).logits.log_softmax(dim=-1)
                values, indices = logits.squeeze(0).topk(dim=-1, k=1)
                tokens = tokenizer.convert_ids_to_tokens(input_ids.squeeze(0))
                
                gold_indices = input_ids[:, 1:] # skip first
                logprobs = [None] + torch.gather(logits, -1, gold_indices.unsqueeze(-1)).squeeze(-1).squeeze(0).detach().cpu().tolist()
                top_logprobs = [None] + [{tokenizer.convert_ids_to_tokens(i.item()): v.item()} for v, i in zip(values.squeeze(-1), indices.squeeze(-1))]
                
                result['result'] = {
                    "choices": [
                        {
                            "text": prompt, 
                            "logprobs": {
                                "tokens": tokens, 
                                "token_logprobs": logprobs, 
                                "top_logprobs": top_logprobs, 
                                "text_offset": []
                            }, 
                            "finish_reason": "length"
                        }
                    ], 
                    "request_time": {
                        "batch_time": 0, 
                        "batch_size": 1}
                }
                
                f.write(json.dumps(result) + '\n')
    f.close()
    end_time = time.time()
    print(f"Finished processing {len(requests)} requests in {end_time - start_time:.2f} seconds.")
    print(f"Results saved to {args.save_path}")
