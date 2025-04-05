import argparse
import json
import yaml
import os
from lm_eval import evaluator
from tasks.eval_harness import EvalHarnessAdaptor

def json_to_key(obj):
    return json.dumps(obj)

def save_results(results, output_dir, task_name, model_type, cache_type, window_ratio, special_ratio, evict_method, num_merge_tokens, format="json"):

    os.makedirs(output_dir, exist_ok=True)
    
    results_with_metadata = {
        "experiment_name": task_name,
        "cache_type": cache_type,
        "evict_method": evict_method , 
        "num_merge_tokens": num_merge_tokens,
        "window_ratio": window_ratio,
        "special_ratio": special_ratio,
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
    # Note: datasets, model-type and num-fewshot should be the same as the task data generation phase.
    parser.add_argument('--datasets', type=str, default='openbookqa,piqa,winogrande', help='List of task names')
    parser.add_argument('--input-path', type=str, required=True)
    parser.add_argument('--task-name', type=str, default='openbookqa')
    parser.add_argument('--save-dir', type=str, required=True, help='Directory to save evaluation results')
    parser.add_argument('--model-type', type=str, default='Qwen2-0.5B-Instruct')
    parser.add_argument('--cache-type', type=str, default='h2o') # only used for experiment metadata generation
    
    parser.add_argument('--window-ratio', type=float, required=True)
    parser.add_argument('--special-ratio', type=float, required=True)
    parser.add_argument('--evict-method', type=str, default=None, help='Eviction method for CaMCache')
    parser.add_argument('--num-merge-tokens', type=int, default=32)
    
    parser.add_argument('--num-fewshot', type=int, default=0)
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    # TODO: add more model configuration here
    if args.model_type == 'Qwen2-0.5B-Instruct':
        os.environ['MODEL_NAME'] = "Qwen/Qwen2-0.5B-Instruct" 
        model_arch = 'qwen' # only be used for metadata generation
    
    seq = 1024
    total_batch = 1
    pe = 'fixed'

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

    t = RealRunner(args.input_path)
    adaptor = EvalHarnessAdaptor(t, seq, total_batch, shrink=pe != "fixed")
        

    results = evaluator.simple_evaluate(
        adaptor,
        None,
        [args.task_name],
        args.num_fewshot
    )

    save_results(
        results,
        args.save_dir,
        task_name = args.task_name,
        model_type = model_arch,
        cache_type = args.cache_type,
        evict_method = args.evict_method, 
        num_merge_tokens = args.num_merge_tokens,
        window_ratio=args.window_ratio,
        special_ratio=args.special_ratio,
        format="json"
    )
    
    print("All evaluations completed!")