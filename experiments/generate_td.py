# Code adapted from https://github.com/FMInference/H2O/blob/main/h2o_hf/generate_task_data.py
# 'td' means "task data"
import argparse
import json
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

from lm_eval import evaluator
from tasks.eval_harness import EvalHarnessAdaptor
from tqdm import tqdm
from urllib.parse import quote
from utils_lm.cache_utils import H2OCache, SinkCache, CaMCache #TODO: Need to modify cache path according to the real relative file path

class DryRunner:
    def __init__(self, output_file):
        self.output_file = output_file

    def eval(self, batch):
        with open(self.output_file, 'a') as f:
            for text in batch['text']:
                item = {
                    "best_of": 1, 
                    "echo": True, 
                    "logprobs": 1, 
                    "max_tokens": 0, 
                    "model": "x", 
                    "n": 1, 
                    "prompt": text, 
                    "request_type": "language-model-inference", 
                    "stop": None, 
                    "temperature": 0, 
                    "top_p": 1
                }
                f.write(json.dumps(item) + '\n')
                
        return {
            'mask_loss': [1.0] * len(batch),
            'each_correct': [True] * len(batch),
        }


def generate_paths(args):
    # model name
    def sanitize_model_name(model_name: str) -> str:
        return quote(model_name.replace('/', '_'), safe='')
    
    model_name = sanitize_model_name(args.model_name)
    # task data path
    task_path = os.path.join(
        "./data/tasks",
        f"{args.task_name}_{args.num_fewshot}_{model_name}.jsonl"
    )
    
    # inference result path
    result_path = os.path.join(
        "./data/inference_results",
        f"{args.task_name}_{args.num_fewshot}_"
        f"{model_name}_{args.cache_type}.jsonl"
    )
    
    for path in [task_path, result_path]:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    
    return task_path, result_path


def load_cache(model, args): # TODO: pre-filling has not been implemented yet, and it may not be implemented using the cache class. Need modifications according to the specific implementation.
    if args.cache_type == "h2o":
        heavy_ratio = args.special_ratio
        past_key_values = H2OCache(model, args.window_ratio, heavy_ratio)
    elif args.cache_type == "sink":
        sink_ratio = args.special_ratio
        past_key_values = SinkCache(model, args.window_ratio, sink_ratio)
    elif args.cache_type == "cam": 
        evict_fn = args.evict_method
        m = args.num_merge_tokens
        special_ratio = args.special_ratio
        past_key_values = CaMCache(model, m, evict_fn, args.window_ratio, special_ratio)

    return past_key_values    

def inference_lm_eval(model, tokenizer, past_key_values, input_path: str, output_path: str):
    # Check if input file exists
    if not os.path.isfile(input_path):
        raise ValueError(f"Input file not found: {input_path}")

    print(f"Processing file: {input_path}")

    """
    Model inference slows down over time, probably due to the initialization of past_key_values here, leading to cache accumulation (DynamicCache doesn't have the `reset()` function)
    """
    # if cache_type == "h2o":
    #     past_key_values = H2OCache()
    # elif cache_type == "sink":
    #     past_key_values = SinkCache() 
    # elif cache_type == "dynamic":
    #     past_key_values = DynamicCache()
    
    # past_key_values = load_cache(model, args)

    print(f"Processing file: {input_path}")

    pkv = past_key_values

    # prepare data
    requests = []
    with open(input_path, 'r') as f:
        for line in f:
            if line.strip() != '':
                requests.append(json.loads(line))
    
    results = []
    with torch.no_grad():
        for request in tqdm(requests, desc=f"Processing {input_path}"):
            
            prompt = request['prompt']
            messages = [
                {"role": "system", "content": "You are a    helpful assistant."},
                {"role": "user", "content": prompt}
            ] # required step for Qwen2-Instruct   
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)  
            input_ids = tokenizer.encode(text, add_special_tokens=False, return_tensors='pt').to(model.device)
            
            # Initialize cache for each request
            # maybe need to change this initialization to a `reset` function
            # past_key_values = load_cache(model, cache_type, window_ratio, special_ratio)
             
            past_key_values = pkv               
            logits = model(input_ids=input_ids, past_key_values=past_key_values, use_cache=True, return_dict_in_generate=True, output_attentions=True).logits.log_softmax(dim=-1)
            
            values, indices = logits.squeeze(0).topk(dim=-1, k=1)
            tokens = tokenizer.convert_ids_to_tokens(input_ids.squeeze(0))
            gold_indices = input_ids[:, 1:]  # Skip first token
            logprobs = [None] + torch.gather(logits, -1, gold_indices.unsqueeze(-1)).squeeze(-1).squeeze(0).detach().cpu().tolist()
            top_logprobs = [None] + [{tokenizer.convert_ids_to_tokens(i.item()): v.item()} for v, i in zip(values.squeeze(-1), indices.squeeze(-1))]
            
            result = {
                "request": request,
                "result": {
                    "choices": [{
                        "text": prompt,
                        "logprobs": {
                            "tokens": tokens,
                            "token_logprobs": logprobs,
                            "top_logprobs": top_logprobs,
                            "text_offset": []
                        },
                        "finish_reason": "length"
                    }],
                    "request_time": {
                        "batch_time": 0,
                        "batch_size": 1
                    }
                }
            }
            results.append(result)

            past_key_values.reset() # reset kv cache
    
    with open(output_path, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')
    
    print(f"Completed processing {input_path}. Results saved to {output_path}")

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--task-name', type=str, default="openbookqa", help='Task name')

    parser.add_argument('--model-name', type=str, default="")
    parser.add_argument("--cache-dir", type=str, default='../../checkpoint/', help='local ckpt path') # usually use default value
    parser.add_argument('--cache-type', type=str, default="h2o", help="Choose h2o/sink/cam")

    parser.add_argument('--window-ratio', type=float, default=0.2)
    parser.add_argument('--special-ratio', type=float, default=0.1)
    parser.add_argument('--num-fewshot', type=int, default=0)

    # evict_method and num_merge_tokens are only used for CaMCache
    parser.add_argument('--evict-method', type=str, default=None)
    parser.add_argument('--num_merge_tokens', type=int, default=None)
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = parse_args()

    seq = 1024
    total_batch = 1
    pe = 'fixed'

    """Generate task data"""
    task_path, result_path = generate_paths(args)

    t = DryRunner(task_path)
    adaptor = EvalHarnessAdaptor(t, seq, total_batch, shrink=pe != "fixed")
        
    _ = evaluator.simple_evaluate(adaptor, None, [args.task_name], args.num_fewshot)

    print(f'{args.task_name} preparation completed!')

    """Inference"""
    model_name = args.model_name

    config = AutoConfig.from_pretrained(model_name, cache_dir=args.cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=args.cache_dir)
    model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=args.cache_dir)

    model.half().eval().cuda()
    
    print(f"Model [ {model_name} ] and tokenizer loaded.")
    print('---------------------------------------------------------------------------')
    print('Starting inference...')

    # inference
    # inference_lm_eval(
    #     model, 
    #     tokenizer, 
    #     cache_type=args.cache_type, 
    #     window_ratio=args.window_ratio, 
    #     special_ratio=args.special_ratio,
    #     input_path=task_path, 
    #     output_path=result_path)
    past_key_values = load_cache(model, args)
    inference_lm_eval(
        model, 
        tokenizer, 
        past_key_values,
        input_path=task_path, 
        output_path=result_path)
    
    print(f'Inference completed! The results are saved in {result_path}')