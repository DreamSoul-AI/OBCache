import argparse
import json
import os

from lm_eval.evaluator import simple_evaluate
from tasks.eval_harness import EvalHarnessAdaptor


if __name__ == '__main__':
    """
    python eval.py --save_dir ../lm_eval_outputs \
        --task openbookqa --num_fewshot 0 \
        --model_name qwen2-0.5b-instruct --model_path Qwen/Qwen2-0.5B-Instruct
    """

    parser = argparse.ArgumentParser()

    parser.add_argument('--save_dir', type=str, default='../lm_eval_outputs')
    parser.add_argument('--task', type=str, default='openbookqa')
    parser.add_argument('--num_fewshot', type=int, default=0, help='number of few-shot examples')
    parser.add_argument('--limit', type=int, default=None, help='Limit the number of examples to process')

    parser.add_argument('--model_name', type=str, default='qwen2-0.5b-instruct', help='Name of the model to use')
    parser.add_argument('--model_path', type=str, default='Qwen/Qwen2-0.5B-Instruct', help='Path to the model directory')
    parser.add_argument("--hf_cache_dir", type=str, default=None)
    
    args = parser.parse_args()
    os.environ['MODEL_PATH'] = args.model_path # for loading tokenizer
    os.environ['HF_CACHE_DIR'] = args.hf_cache_dir

    seq_len = 1024
    total_batch = 1
    pe = 'fixed'

    result_file_folder = os.listdir(os.path.join(args.save_dir, args.task, f'pred_{args.num_fewshot}shot', args.model_name))
    result_file_paths = [
        os.path.join(args.save_dir, args.task, f'pred_{args.num_fewshot}shot', args.model_name, file) for file in result_file_folder
        if file.endswith('.jsonl')
    ]

    class RealRunner:
        def __init__(self, result_file_path):
            self.results = {}
            with open(result_file_path, 'r') as f:
                for line in f:
                    if line.strip() == '':
                        continue
                    
                    item = json.loads(line)
                    
                    request = item['request']
                    result = item['result']
                    
                    self.results[json.dumps(request)] = result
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
                
                key = json.dumps(request)
                correct = True
                if key in self.results:
                    result = self.results[key]
                    
                    token_logprobs = result['choices'][0]['logprobs']['token_logprobs']
                    tokens = result['choices'][0]['logprobs']['tokens']
                    top_logprobs = result['choices'][0]['logprobs']['top_logprobs']
                    assert token_logprobs[0] is None
                    
                    token_ids = tokenizer.convert_tokens_to_ids(tokens)
                    obs = batch['obs'][i]
                    target = batch['target'][i]
                    eval_mask = batch['eval_mask'][i]
                    
                    n_positive = 0
                    sum_logprobs = 0
                    for i, mask in enumerate(eval_mask):
                        try:
                            if i+1 >= len(tokens):
                                break
                            if mask == True:
                                correct = correct and (tokens[i+1] == next(iter(top_logprobs[i+1].keys())))
                                sum_logprobs += token_logprobs[i+1]
                                n_positive += 1
                        except Exception as e:
                            raise e
                    
                    avg_logprob = sum_logprobs / n_positive
                    mask_loss.append(-avg_logprob)
                    each_correct.append(correct)
                
                else:
                    assert False
                
            out = {
                'mask_loss': mask_loss,
                'each_correct': each_correct,
            }
            return out

    for result_file_path in result_file_paths:
        print(f"Evaluating results from {result_file_path}...")
        t = RealRunner(result_file_path)

        adaptor = EvalHarnessAdaptor(t, seq_len, total_batch, shrink=(pe != "fixed"))
        results = simple_evaluate(adaptor, 
                                  tasks=[args.task],
                                  num_fewshot=args.num_fewshot, 
                                  limit=args.limit)
        
        summ_folder = os.path.join(args.save_dir, args.task, f'pred_{args.num_fewshot}shot', args.model_name, 'summary')
        os.makedirs(summ_folder, exist_ok=True)
        exp_file = result_file_path.split('/')[-1]
        with open(os.path.join(summ_folder, exp_file), 'w') as f:
            json.dump(results, f, indent=2)

        print("Evaluation results saved to " + os.path.join(summ_folder, exp_file))
    
    adaptor.pool.close()
    adaptor.pool.join()