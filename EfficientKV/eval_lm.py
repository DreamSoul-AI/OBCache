# perplexity evaluation for basic language modeling ability
import argparse
import torch

from utils_lm.generation_utils import LMGenerator
from utils_lm.cache_utils import *
from utils_lm.utils import OBCScoreTracker

from utils import *


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--save_path", type=str, default="", help="Path to save the results")
    parser.add_argument("--exp_name", type=str, default="", help="Experiment name")

    parser.add_argument("--model_name", type=str, default="", help="LLM model name")
    parser.add_argument("--num_eval_token", type=int, default=4000000, help="Number of tokens to evaluate")

    parser.add_argument("--cache_type", type=str, default="sink-cache", choices=["sink-cache", "h2o-cache", "cam-cache", "ob-cache"],)
    parser.add_argument("--special_token_num", type=int, default=4, help="Number of special tokens in the cache")
    parser.add_argument("--cache_bugdet_num", type=int, default=2048, help="Number of tokens in the cache")
    parser.add_argument("--special_token_ratio", type=float, default=None, help="Ratio of special tokens in the cache")
    parser.add_argument("--cache_budget_ratio", type=float, default=None, help="Ratio of cache budget")
    parser.add_argument("--p", type=int, default=1, help="norm p")
    
    parser.add_argument("--seed", type=int, default=1234, help="random seed for initialization")
    parser.add_argument("--no_cuda", action="store_true", help="Avoid using CUDA when available")
    args = parser.parse_args()

    args.device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    args.n_gpu = 0 if args.no_cuda else torch.cuda.device_count()
    return args

def make_cache_config(args):
    cache_config = {
        "cache_type": args.cache_type,
        "cache_params": {
            "window_length": args.cache_bugdet_num,
            "window_ratio": args.cache_budget_ratio,
        }
    }
    if args.cache_type in ["ob-cache", "h2o-cache", "cam-cache"]:
        cache_config["cache_params"]["num_heavy_tokens"] = args.special_token_num
        cache_config["cache_params"]["heavy_ratio"] = args.special_token_ratio

    elif args.cache_type == "sink-cache":
        cache_config["cache_params"]["num_sink_tokens"] = args.special_token_num
        cache_config["cache_params"]["sink_ratio"] = args.special_token_ratio

    if args.cache_type == "ob-cache":
        cache_config["cache_params"]["score_tracker"] = {
            "p": args.p,
            "use_act": True
        }

    if args.cache_type == "cam-cache":
        cache_config["cache_params"]["m"] = 32
        cache_config["cache_params"]["evict_method"] = "h2o"
    
    return cache_config
    

def run():
    args = parse_args()
    seed_everything(args.seed)

    model, tokenizer, past_key_values = load_models(args.model_name, cache_config=make_cache_config(args))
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
    --exp_name ppl_sink_4_508 \
    --model_name qwen2 \
    --cache_type sink-cache \
    --cache_bugdet_num 512 \
    --special_token_num 4 \
    --num_eval_token 3000

python eval_lm.py \
    --save_path ../exp_ppl/ \
    --exp_name ppl_h2o_128_128 \
    --model_name qwen2 \
    --cache_type h2o-cache \
    --cache_bugdet_num 256 \
    --special_token_num 128 \
    --num_eval_token 3000

python eval_lm.py \
    --save_path ../exp_ppl/ \
    --exp_name ppl_obc_256_256_p1 \
    --model_name qwen2 \
    --cache_type obc-cache \
    --cache_bugdet_num 512 \
    --special_token_num 256 \
    --p 1 \
    --num_eval_token 3000

python eval_lm.py \
    --save_path ../exp_ppl/ \
    --exp_name ppl_obc_256_256_p2 \
    --model_name qwen2 \
    --cache_type obc-cache \
    --cache_bugdet_num 512 \
    --special_token_num 256 \
    --p 2 \
    --num_eval_token 3000
"""