import os
import argparse
import time
import torch
from tqdm import tqdm

import sys
sys.path.append("../../EfficientKV")

from obc.utils import enable_optimal_brain_kv
from position_shift.utils import enable_optimal_brain_kv_w_position_shift
from utils import load_model_and_tokenizer, load_kv_cache, seed_everything



def load_data(data_name):
    from datasets import load_dataset
    if data_name == "wikitext-2":
        data = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
        text = data['text']
    elif data_name == "pg19":
        from datasets import load_dataset
        data = load_dataset("emozilla/pg19-test", split="test")
        text = data['text']
    return text

def split_data(data, tokenizer, num_eval_tokens, num_trials):
    """
    Splits the data into trials for evaluation.
    Returns: trial_data(dict): each value is a list of sentences for that trial
    """
    
    all_text = " ".join(data)
    raw_sentences = [s.strip() for s in all_text.split(".") if s.strip()]
    sentences = [s + '.' for s in raw_sentences] 

    trial_data = {f'trial_{i}': [] for i in range(1, num_trials + 1)}
    trial_idx, trial_total_seq_len = 1, 0
    for sent in sentences:
        sent_len = tokenizer(sent, return_tensors="pt").input_ids.size(1) 
        trial_total_seq_len += sent_len
        trial_data[f'trial_{trial_idx}'].append(sent)
        
        if trial_total_seq_len >= num_eval_tokens+500:
            trial_idx += 1
            trial_total_seq_len = 0
            if trial_idx > num_trials:
                break
    
    return trial_data

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--save_dir", type=str, default="", help="Path to save the results")
    parser.add_argument("--model_name", type=str, required=True, help="LLM model name")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the model")
    parser.add_argument("--precision", type=str, default="fp16", choices=["fp16", "bf16", "fp32"], help="Model precision")
    parser.add_argument("--hf_cache_dir", type=str, default=None, help="Hugging Face cache directory")

    parser.add_argument("--num_eval_token", type=int, default=4000000, help="Number of tokens to evaluate")
    parser.add_argument("--num_trials", type=int, default=5, help="Number of trials for evaluation")
    parser.add_argument("--enable_position_rolling", action="store_true", help="Enable position rolling for the model")

    parser.add_argument("--data_name", type=str, default="wikitext-2", choices=["wikitext-2", "pg19", "c4"], help="Dataset to evaluate on")

    parser.add_argument("--cache_type", type=str, default="obc_p2",)
    parser.add_argument("--special_token_num", type=int, default=4, help="Number of special tokens in the cache")
    parser.add_argument("--recent_token_num", type=int, default=2048, help="Number of tokens in the cache")
    parser.add_argument("--special_token_ratio", type=float, default=None, help="Ratio of special tokens in the cache")
    parser.add_argument("--recent_token_ratio", type=float, default=None, help="Ratio of recent tokens in the cache")
    
    args = parser.parse_args()
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return args

def main():
    args = parse_args()
    seed_everything(42)

    model, tokenizer = load_model_and_tokenizer(args.model_path, args.precision, args.hf_cache_dir)  
    if args.enable_position_rolling:
        enable_optimal_brain_kv_w_position_shift(model, model_name="llama" if "llama" in args.model_name.lower() else "qwen2")
        print("Position rolling enabled")
    else:
        enable_optimal_brain_kv(model, model_name="llama" if "llama" in args.model_name.lower() else "qwen2")
        print("Position rolling disabled") # consider using long-context models if ppl test context exceeds pretrained context length

    past_key_values = load_kv_cache(model, args.cache_type, 
                                    num_recent_tokens=args.recent_token_num,
                                    num_special_tokens=args.special_token_num,
                                    recent_ratio=args.recent_token_ratio,
                                    special_ratio=args.special_token_ratio)
    print("Model, tokenizer, cache algorithm loaded")
    print("Cache: ", past_key_values)

    model.eval()
    model = model.to(args.device)
    print(f"Model moved to {args.device}")

    data = load_data(args.data_name)
    trial_data = split_data(data, tokenizer, args.num_eval_token, args.num_trials)

    save_file_folder = os.path.join(args.save_dir, args.data_name, args.model_name,
                                    f"{args.cache_type}_{args.special_token_num}+{args.recent_token_num}")
    os.makedirs(save_file_folder, exist_ok=True)
    
    start_time = time.time()
    with torch.no_grad():
        evaluate_ppl(trial_data, args.num_eval_token,
                    model, tokenizer, past_key_values,
                    save_file_folder=save_file_folder,
                    position_rolling=args.enable_position_rolling)

    end_time = time.time()
    print(f"Perplexity Evaluation completed in {end_time - start_time:.2f} seconds\n"
          f"Results saved to {save_file_folder}")


def evaluate_ppl(trial_data: dict[str, list[str]],
                 num_eval_tokens,
                 model, tokenizer, past_key_values, 
                 save_file_folder,
                 position_rolling=True):
    
    loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
    max_cache_size = past_key_values.get_max_cache_shape()
    
    for trial_name, sentences in trial_data.items():
        nlls = []
        past_key_values.reset()
        with open(os.path.join(save_file_folder, f"{trial_name}.txt"), "w") as f:
            pbar = tqdm(total=num_eval_tokens, desc=f"Evaluating {trial_name}")
            all_text = " ".join(sentences)
            input_ids = tokenizer(all_text, return_tensors="pt").input_ids.to(model.device)
            print("Total tokens in this trial:", input_ids.size(1))
            for idx in range(input_ids.size(1)-1):
                input_id = input_ids[:, idx:idx+1].to(model.device)
                label = input_ids[:, idx+1:idx+2].to(model.device).view(-1)
                position_ids = torch.tensor([[idx]], device=model.device, 
                                         dtype=torch.long) if not position_rolling else None
                outputs = model(input_id, position_ids=position_ids,
                                past_key_values=past_key_values, 
                                output_attentions=True)
                # past_key_values.evict()
                logits = outputs.logits.view(-1, model.config.vocab_size)

                neg_log_likelihood = loss_fn(logits, label)
                perplexity = torch.exp(neg_log_likelihood)
                nlls.append(neg_log_likelihood)
                pbar.update(1)

                desc = (f"[{trial_name}] eval_tokens: {pbar.n} cache budget: {past_key_values.get_seq_length()} "
                            f"nll: {neg_log_likelihood.item():.4f}, ppl: {perplexity.item():.4f}")
                pbar.set_description(desc)
                
                f.write(desc + "\n")
                f.flush()
                if pbar.n >= num_eval_tokens:
                    break

            ppl = torch.exp(torch.stack(nlls).mean())
            print(f"[{trial_name}] Final perplexity evaluated on all {pbar.n} tokens:", ppl.item(), file=f, flush=True)
            if len(nlls) > max_cache_size:
                ppl_above_maxlen = torch.exp(torch.stack(nlls[max_cache_size:]).mean())
                print(f"[{trial_name}] Final perplexity evaluated on {max_cache_size+1} ~ {pbar.n} tokens when cache is evicted", ppl_above_maxlen.item(), file=f, flush=True)

        f.close()

    return


if __name__ == "__main__":
    main()

"""
for method in obc_value_p2 obc_key_p2 obc_value_key_p2 obc_value_key_p2_wo_cross; do
    python pred.py \
        --save_dir ../exp_ppl_long/ \
        --model_name qwen2-0.5b-instruct \
        --model_path ../../../../../Models/Qwen2-0.5B-Instruct \
        --precision fp32 \
        --cache_type obc_value_p2 \
        --special_token_num 128 \
        --recent_token_num 128 \
        --num_eval_token 30000 \
        --num_trials 1
done

python pred.py \
        --save_dir ../exp_ppl_wo_pe/ \
        --model_name qwen2-0.5b-instruct \
        --model_path ../../../../../Models/Qwen2-0.5B-Instruct \
        --precision fp32 \
        --cache_type h2o \
        --special_token_num 128 \
        --recent_token_num 128 \
        --num_eval_token 20000 \
        --num_trials 3

python pred.py \
    --save_dir ../exp_ppl_long_wo_pe/ \
    --model_name qwen2-0.5b-instruct \
    --model_path ../../../../../Models/Qwen2-0.5B-Instruct \
    --precision fp32 \
    --cache_type obc_value_key_p2 \
    --special_token_num 128 \
    --recent_token_num 128 \
    --num_eval_token 30000 \
    --num_trials 1
"""   