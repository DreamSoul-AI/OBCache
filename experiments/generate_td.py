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

from utils_lm.cache_utils import H2OCache, SinkCache, DynamicCache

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

def inference_lm_eval(model, tokenizer, cache_type: str, input_dir: str, output_dir: str):
    if not os.path.isdir(input_dir):
        raise ValueError(f"Invalid directory path: {input_dir}")
    os.makedirs(output_dir, exist_ok=True) # Directory to save inference results
    
    task_files = [
        os.path.join(input_dir, f) for f in os.listdir(input_dir)
        if f.endswith(".jsonl") and os.path.isfile(os.path.join(input_dir, f))
    ]

    """
    Model inference slows down over time, probably due to the initialization of past_key_values here, leading to cache accumulation (DynamicCache doesn't have the `reset()` function)
    """
    # if cache_type == "h2o":
    #     past_key_values = H2OCache()
    # elif cache_type == "sink":
    #     past_key_values = SinkCache() 
    # elif cache_type == "dynamic":
    #     past_key_values = DynamicCache()

    
    # process each JSONL file
    for input_file in task_files:
        print(f"Processing file: {input_file}")

        base_name = os.path.splitext(os.path.basename(input_file))[0]
        output_file = os.path.join(output_dir, f"{base_name}_inference.jsonl")

        # prepare data
        requests = []
        with open(input_file, 'r') as f:
            for line in f:
                if line.strip() != '':
                    requests.append(json.loads(line))
        
        results = []
        with torch.no_grad():
            for request in tqdm(requests, desc=f"Processing {base_name}"):
                
                prompt = request['prompt']
                messages = [
                    {"role": "system", "content": "You are a    helpful assistant."},
                    {"role": "user", "content": prompt}
                ] # required step for Qwen2-Instruct   
                text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)  

                input_ids = tokenizer(text, add_special_tokens=False, return_tensors='pt').input_ids.to(model.device)

                # maybe need to change this initialization to a reset function
                if cache_type == "h2o":
                    past_key_values = H2OCache() #TODO: add cache params
                elif cache_type == "sink":
                    past_key_values = SinkCache() #TODO: add cache params
                elif cache_type == "dynamic":
                    past_key_values = DynamicCache()                
                
                logits = model(input_ids=input_ids, past_key_values=past_key_values, use_cache=True, output_attentions=True).logits.log_softmax(dim=-1)
                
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
        
        with open(output_file, 'w') as f:
            for result in results:
                f.write(json.dumps(result) + '\n')
        
        print(f"Completed processing {input_file}. Results saved to {output_file}")

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--output-dir', type=str, default='./data/lm_eval_data', help='Directory to save input(inference) data files')
    parser.add_argument('--result-dir', type=str, default="./data/inference_results", help='Directory to save inference result')

    parser.add_argument('--datasets', type=str, default="openbookqa,piqa,winogrande", help='List of task names')

    parser.add_argument('--model-name', type=str, default="")
    parser.add_argument("--cache-dir", type=str, default='../../checkpoint/', help='local ckpt path') # usually use default value
    parser.add_argument('--cache-type', type=str, default="", help="Choose h2o/sink/dynamic")
    
    parser.add_argument('--num-fewshot', type=int, default=0)
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = parse_args()
    
    # Make inference data directory 
    os.makedirs(args.output_dir, exist_ok=True)

    # task name: str --> list
    task_list = [task.strip() for task in args.datasets.split(',')]
    
    seq = 1024
    total_batch = 1
    pe = 'fixed'  # positional embedding

    """Generate task data"""
    for task_name in task_list:

        filename = f"{task_name}_{args.num_fewshot}.jsonl"
        output_file = os.path.join(args.output_dir, filename)

        t = DryRunner(output_file)
        adaptor = EvalHarnessAdaptor(t, seq, total_batch, shrink=pe != "fixed")
        
        _ = evaluator.simple_evaluate(adaptor, None, [task_name], args.num_fewshot)

    print('Data preparation completed!')

    """Inference"""
    # Prepare model and tokenizer
    model_name = args.model_name

    config = AutoConfig.from_pretrained(model_name, cache_dir=args.cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=args.cache_dir)
    model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=args.cache_dir)

    model.half().eval().cuda()
    
    print(f"Model [ {model_name} ] and tokenizer loaded.")
    print('---------------------------------------------------------------------------')
    print('Starting inference...')

    inference_lm_eval(model, tokenizer, cache_type="dynamic", input_dir=args.output_dir, output_dir=args.result_dir)
    print(f'Inference completed! The results are saved in {args.result_dir}')


"""
python generate_td.py \
    --output-dir ./data/tasks \
    --result-dir ./data/inference_results \
    --datasets openbookqa,piqa,winogrande \
    --model-name Qwen/Qwen2-0.5B-Instruct \
    --cache-type dynamic \
    --num-fewshot 0
"""