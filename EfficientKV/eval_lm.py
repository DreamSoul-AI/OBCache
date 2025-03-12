# perplexity evaluation for basic language modeling ability
import argparse
import torch

from utils_lm.generation_utils import LMGenerator
from utils import *


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--save_path", type=str, default="", help="Path to save the results")
    parser.add_argument("--exp_name", type=str, default="", help="Experiment name")

    parser.add_argument("--model_name", type=str, default="", help="LLM model name")
    parser.add_argument("--num_eval_token", type=int, default=4000000, help="Number of tokens to evaluate")

    parser.add_argument("--cache_config_path", type=str, default="", help="Path to the cache config file")
    
    parser.add_argument("--seed", type=int, default=1234, help="random seed for initialization")
    parser.add_argument("--no_cuda", action="store_true", help="Avoid using CUDA when available")
    args = parser.parse_args()

    args.device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    args.n_gpu = 0 if args.no_cuda else torch.cuda.device_count()
    return args


def run():
    args = parse_args()
    seed_everything(args.seed)

    model, tokenizer, past_key_values = load_models(args.model_name, args.cache_config_path)
    replace_attn_fwd(model, args.model_name)
    print("model and tokenizer loaded")
    model.eval()
    model = model.to(args.device)
    print(f"model moved to {args.device}")

    lm_generator = LMGenerator(model, tokenizer)

    from datasets import load_dataset
    data = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')

    lm_generator.eval_perplexity(data['text'], 
                                 past_key_values,
                                 args.num_eval_token,
                                 save_path=args.save_path,
                                 exp_name=args.exp_name)
                                 

if __name__ == "__main__":
    run()


"""
python eval_lm.py \
    --save_path ../exp_ppl/ \
    --exp_name toy_ppl_sink_4_256 \
    --model_name qwen2 \
    --cache_config_path conf/kv/sink_base.yaml \
    --num_eval_token 500

python eval_lm.py \
    --save_path ../exp_ppl/ \
    --exp_name toy_ppl_h2o_4_256__test \
    --model_name qwen2 \
    --cache_config_path conf/kv/h2o_base.yaml \
    --num_eval_token 500
"""