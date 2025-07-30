import argparse
import json
import os

from lm_eval.evaluator import simple_evaluate
from tasks.eval_harness import EvalHarnessAdaptor


if __name__ == '__main__':
    """
    python generate_data.py --task hellaswag --save_dir ../lm_eval_outputs
    """

    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='hellaswag')
    parser.add_argument("--save_dir", required=True, type=str)
    parser.add_argument('--num_fewshot', type=int, default=0)
    parser.add_argument('--limit', type=int, default=None, help='Limit the number of examples to process')

    args = parser.parse_args()
    os.makedirs(os.path.join(args.save_dir, args.task), exist_ok=True)
    args.output_file = os.path.join(args.save_dir, args.task, f'input_{args.num_fewshot}shot.jsonl')

    seq_len = 1024
    total_batch = 1
    pe = 'fixed'

    class DryRunner:
        def eval(self, batch):
            with open(args.output_file, 'a') as f:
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

            out = {
                'mask_loss': [1.0] * len(batch),
                'each_correct': [True] * len(batch),
            }
            return out

    t = DryRunner()
    adaptor = EvalHarnessAdaptor(t, seq_len, total_batch, shrink=(pe != "fixed"))
    results = simple_evaluate(adaptor, tasks=[args.task],
                              num_fewshot=args.num_fewshot,
                              limit=args.limit) 
    print('Finished! Task dataset saved to:', args.output_file)
    adaptor.pool.close()
    adaptor.pool.join()