import argparse
import json
import yaml
import os
from lm_eval import evaluator
from tasks.eval_harness import EvalHarnessAdaptor

def json_to_key(obj):
    return json.dumps(obj)

def save_results(results, output_dir, task_name, model_type, cache_type, format="json"):

    os.makedirs(output_dir, exist_ok=True)
    
    results_with_metadata = {
        "experiment_name": task_name,
        "cache_type": cache_type,
        "task_name": task_name,
        "model_type": args.model_type,
        "num_fewshot": args.num_fewshot,
        "results": results
    }
    
    file_extension = ".json" if format == "json" else ".yaml"
    file_path = os.path.join(output_dir, f"{task_name}_{model_type}_{cache_type}{file_extension}")
    
    with open(file_path, "w") as f:
        if format == "json":
            json.dump(results_with_metadata, f, indent=4)
        elif format == "yaml":
            yaml.dump(results_with_metadata, f)
    
    print(f"Results saved to {file_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    # Note: datasets, model-type and num-fewshot should be the same as the data generation phase.
    parser.add_argument('--datasets', type=str, default='openbookqa,piqa,winogrande', help='List of task names')
    parser.add_argument('--input-dir', type=str, required=True, help='Directory containing input JSONL files')
    parser.add_argument('--save-dir', type=str, required=True, help='Directory to save evaluation results')
    parser.add_argument('--model-type', type=str, default='qwen')
    parser.add_argument('--cache-type', type=str, default='dynamic', help='Only used for metadata generation')
    parser.add_argument('--num-fewshot', type=int, default=0)
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    if args.model_type == 'qwen':
        os.environ['MODEL_NAME'] = "Qwen/Qwen2-0.5B-Instruct"
    
    seq = 1024
    total_batch = 1
    pe = 'fixed'
    
    task_list = [task.strip() for task in args.datasets.split(',')] 
    num_tasks = len(task_list)
    pc = 0 # current process

    input_files = [
        os.path.join(args.input_dir, f)
        for f in os.listdir(args.input_dir)
        if f.endswith(".jsonl")
    ]

    class RealRunner:     
        def __init__(self, input_file):

            self.results = {}

            with open(input_file, 'r') as f:  
                for line in f:
                    if line.strip() == '':
                        continue
                    
                    item = json.loads(line)
                    
                    request = item['request']
                    result = item['result']
                    
                    self.results[json_to_key(request)] = result
            
            print(f"{len(self.results)} items in the cache")
        
        def eval(self, batch):
            
            from tasks.eval_harness import tokenizer
            
            mask_loss = []
            each_correct = []

            for i, text in enumerate(batch['text']):
                
                request = {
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
                print(request)
                
                key = json_to_key(request)
                
                correct = True
                
                if key in self.results:
                    result = self.results[key]
                    print('past')
                    
                    token_logprobs = result['choices'][0]['logprobs']['token_logprobs']
                    tokens = result['choices'][0]['logprobs']['tokens']
                    top_logprobs = result['choices'][0]['logprobs']['top_logprobs']
                    assert token_logprobs[0] is None
                    
                    token_ids = tokenizer.convert_tokens_to_ids(tokens)
                    
                    obs = batch['obs'][i]
                    target = batch['target'][i]
                    eval_mask = batch['eval_mask'][i]
                    
                    n_positive = 0
                    sum_lobprob = 0
                    for i, mask in enumerate(eval_mask):
                        try:
                            
                            if i+1 >= len(tokens):
                                break
                            
                            if mask == True:
                                correct = correct and (tokens[i+1] == next(iter(top_logprobs[i+1].keys())))
                                sum_lobprob += token_logprobs[i+1]
                                n_positive += 1
                        except Exception as e:
                            raise e
                    
                    # avg_logprob = sum(token_logprobs[1:]) / (len(token_logprobs) - 1)
                    avg_logprob = sum_lobprob / n_positive
                    mask_loss.append( - avg_logprob)
                    each_correct.append( correct )
                    
                else:
                    assert False
                
            out = {
                'mask_loss': mask_loss,
                'each_correct': each_correct,
            }
            
            return out

    for input_file in input_files:

        t = RealRunner(input_file)
        adaptor = EvalHarnessAdaptor(t, seq, total_batch, shrink=pe != "fixed")
        
        if pc < num_tasks:

            results = evaluator.simple_evaluate(
                adaptor,
                None,
                [task_list[pc]],
                args.num_fewshot
            )

            save_results(
                results,
                args.save_dir,
                task_name=task_list[pc],
                model_type=args.model_type,
                cache_type=args.cache_type,
                format="json"
            )
            pc += 1
        else:
            print('All tasks have been evaluated.')
    
    print("All evaluations completed!")


"""
python eval_lm.py \
    --datasets openbookqa,piqa,winogrande \
    --input-dir ./data/inference_results \
    --save-dir ./data/results-lm-eval \
    --model-type qwen \
    --cache-type dynamic \
    --num-fewshot 0
"""