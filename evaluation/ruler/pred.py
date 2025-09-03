import torch

import json
import sys
import os
import time

from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.append("../../EfficientKV")
from utils_lm.cache_utils import *
from obc.utils import enable_optimal_brain_kv, enable_optimal_brain_kv_flashattn2
from utils import load_model_and_tokenizer, load_kv_cache, seed_everything


def process(
    model,
    tokenizer,
    prompt,
    past_key_values,
    tokens_to_generate: int = 128,
    stop: str = None,
):  
    model_inputs = tokenizer([prompt], return_tensors="pt")
    generated_ids = model.generate(
                            model_inputs.input_ids.to(model.device), 
                            past_key_values=past_key_values,
                            max_new_tokens=tokens_to_generate,
                            do_sample=False,
                            stop_strings=stop,
                            tokenizer=tokenizer)
    generated_ids = [
    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response

def make_prompt(model_name, prompt):
    if "llama-2" in model_name.lower():
        prompt = f"[INST]\n{prompt}\n[/INST]"
    return prompt

def post_process(response, model_name):
    if "llama-3" in model_name.lower():
        response = (
            response.split(".assistant")[0]
            .split("\n\nQuestion")[0]
            .split("</s>")[0]
            .strip()
        )
    elif "Llama-2-7B-32K-Instruct" in model_name:
        response = (
            response.split("(Document")[0]
            .split("\n\nQuestion")[0]
            .split("\n\nAnswer")[0]
            .split("(Passage")[0]
            .strip()
        )
    return response

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run inference with a language model.")
    parser.add_argument("--model_name_or_path", type=str, required=True, help="Path to the model.")
    parser.add_argument("--hf_cache_dir", type=str, default=None, help="Path to the Hugging Face cache directory.")
    parser.add_argument("--precision", type=str, default='fp16', choices=['fp16', 'bf16', 'fp32'], help="Model precision.")

    parser.add_argument("--cache_type", type=str, required=True)
    parser.add_argument("--num_recent", type=int, default=32)
    parser.add_argument("--num_special", type=int, default=992)
    parser.add_argument("--cache_ratio", type=float, default=None, help="cache ratio")
    parser.add_argument("--use_ptb_window", action="store_true")
    parser.add_argument("--use_pooling", action="store_true")
    parser.add_argument("--prefill_evict_only", action="store_true", help="only evict prefill cache, not during decoding")
    parser.add_argument("--flash_attn", action="store_true", help="use flash attention for prefilling")

    parser.add_argument("--data_path", required=True, help='path to jsonl data file')
    parser.add_argument("--save_dir", required=True, help='path to save the prediction jsonl files')

    args = parser.parse_args()
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(42)

    model, tokenizer = load_model_and_tokenizer(args.model_name_or_path, args.precision, args.hf_cache_dir,
                                               flash_attn=args.flash_attn)
    
    if not args.flash_attn:
        enable_optimal_brain_kv(model, model_name="llama" if "llama" in args.model_name_or_path.lower() else "qwen2")
    else:
        enable_optimal_brain_kv_flashattn2(model, model_name="llama" if "llama" in args.model_name_or_path.lower() else "qwen2")
        print("Enabled flash-attn2 for prefilling")

    recent_ratio = 0.05 * args.cache_ratio if args.cache_ratio is not None else None
    special_ratio = 0.95 * args.cache_ratio if args.cache_ratio is not None else None
    past_key_values = load_kv_cache(model, args.cache_type, 
                                    num_recent_tokens=args.num_recent,
                                    num_special_tokens=args.num_special,
                                    recent_ratio=recent_ratio,
                                    special_ratio=special_ratio,
                                    use_ptb_window=args.use_ptb_window,
                                    use_pooling=args.use_pooling,
                                    decode_evict=args.prefill_evict_only,
                                    ptb_is_recent=False)
    print("Model, tokenizer, cache algorithm loaded")
    print("Cache: ", past_key_values)
    model.eval()
    model = model.to(args.device)
    print(f"Model moved to {args.device}")

    assert args.data_path.endswith('.jsonl'), "The input file should be a jsonl file."
    benchmark_name = args.data_path.split("/")[-2]
    assert benchmark_name in ['niah_single_1', 'niah_single_2', 'niah_single_3']
    s_name = f"{args.cache_type}-cr{args.cache_ratio}"
    s_name += "-wo_ptb_window" if not args.use_ptb_window else ""
    s_name += "-maxpool" if args.use_pooling else ""
    s_name += "-prefill_evict_only" if args.prefill_evict_only else ""

    save_folder = os.path.join(args.save_dir, s_name)
    os.makedirs(save_folder, exist_ok=True)

    with open(args.data_path, 'r') as f:
        data = [json.loads(line) for line in f]
    start_time = time.time()
    with open(os.path.join(save_folder, f"{benchmark_name}.jsonl"), 'w') as f:
        with torch.no_grad():
            for item in tqdm(data, total=len(data), desc="Inferring NIAH..."):
                prompt = item['input']
                prompt = make_prompt(args.model_name_or_path, prompt)
                pred = process(
                    model, 
                    tokenizer,
                    prompt,
                    past_key_values=past_key_values,
                    tokens_to_generate=64,
                    stop = ['[INST]', '[/INST]'] if "llama-2" in args.model_name_or_path.lower() else None,
                )
                pred = post_process(pred, args.model_name_or_path)
                if past_key_values is not None:
                    past_key_values.reset()

                result = {
                    'index': item['index'],
                    'pred': pred,
                    'input': prompt,
                    'outputs': item['outputs'],
                    'others': item.get('others', {}),
                    'truncation': item.get('truncation', -1),
                    'length': item.get('length', -1)
                }
                f.write(json.dumps(result) + '\n')
                f.flush()
    f.close()
    
    end_time = time.time()
    duration = end_time - start_time
    print(f"Inference completed in {duration:.2f} seconds.")

if __name__ == "__main__":
    main()