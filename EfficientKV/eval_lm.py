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
    parser.add_argument("--num_trials", type=int, default=5, help="Number of trials for evaluation")

    parser.add_argument("--data_name", type=str, default="wikitext-2", choices=["wikitext-2", "pg19", "c4"], help="Dataset to evaluate on")

    parser.add_argument("--cache_type", type=str, default="sink-cache", choices=["sink-cache", "h2o-cache", "cam-cache", "ob-cache", "recent-cache"],)
    parser.add_argument("--special_token_num", type=int, default=4, help="Number of special tokens in the cache")
    parser.add_argument("--cache_budget_num", type=int, default=2048, help="Number of tokens in the cache")
    parser.add_argument("--special_token_ratio", type=float, default=None, help="Ratio of special tokens in the cache")
    parser.add_argument("--cache_budget_ratio", type=float, default=None, help="Ratio of cache budget")
    parser.add_argument("--p", type=int, default=1, help="norm p")
    
    parser.add_argument("--seed", type=int, default=1234, help="random seed for initialization")
    parser.add_argument("--no_cuda", action="store_true", help="Avoid using CUDA when available")
    args = parser.parse_args()

    args.device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    args.n_gpu = 0 if args.no_cuda else torch.cuda.device_count()
    return args


def run():
    args = parse_args()
    seed_everything(args.seed)

    model, tokenizer, past_key_values = load_models(args.model_name, cache_config=make_cache_config(args))
    print("model, tokenizer, cache algorithm loaded")
    if args.cache_type != "recent-cache":
        replace_attn_fwd(model, model_name="llama" if "llama" in args.model_name else "qwen2")
        print("position rolling enabled")
    
    model.eval()
    model = model.to(args.device)
    print(f"model moved to {args.device}")

    lm_generator = LMGenerator(model, tokenizer)

    if args.data_name == "wikitext-2":
        from datasets import load_dataset
        data = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
        text = data['text']
    elif args.data_name == "pg19":
        with open("../data/perplexity/pg19_test_10146.txt", "r", encoding="utf-8") as f:
            text = f.read() # 57721 tokens
        text = [text]

    with torch.no_grad():
        lm_generator.eval_perplexity(text, 
                                    past_key_values,
                                    args.num_eval_token,
                                    num_trials=args.num_trials,
                                    save_path=args.save_path,
                                    exp_name=args.exp_name)
                                 

if __name__ == "__main__":
    run()


"""
python eval_lm.py \
    --save_path ../exp_ppl/ \
    --exp_name ppl_sink_4_252 \
    --model_name qwen2 \
    --cache_type sink-cache \
    --cache_budget_num 256 \
    --special_token_num 4 \
    --num_eval_token 10000

python eval_lm.py \
    --save_path ../exp_ppl/ \
    --exp_name ppl_h2o_128_128 \
    --model_name qwen2 \
    --cache_type h2o-cache \
    --cache_budget_num 256 \
    --special_token_num 128 \
    --num_eval_token 10000

python eval_lm.py \
    --save_path ../exp_ppl/ \
    --exp_name ppl_h2o+cam_128_128 \
    --model_name qwen2 \
    --cache_type cam-cache \
    --cache_budget_num 256 \
    --special_token_num 128 \
    --num_eval_token 10000

python eval_lm.py \
    --save_path ../exp_ppl/ \
    --exp_name ppl_obc_128_128_p1 \
    --model_name qwen2 \
    --cache_type ob-cache \
    --cache_budget_num 256 \
    --special_token_num 128 \
    --p 1 \
    --num_eval_token 10000

python eval_lm.py \
    --save_path ../exp_ppl/ \
    --exp_name ppl_obc_128_128_p2 \
    --model_name qwen2 \
    --cache_type ob-cache \
    --cache_budget_num 256 \
    --special_token_num 128 \
    --p 2 \
    --num_eval_token 10000
"""