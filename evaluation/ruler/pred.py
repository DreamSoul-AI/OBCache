import torch

import json
import sys
import os
import time

from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.append("../../EfficientKV")
from utils_lm.cache_utils import *
from obc.utils import enable_optimal_brain_kv
from position_shift.utils import enable_optimal_brain_kv_w_position_shift
from utils import load_model_and_tokenizer, load_kv_cache, seed_everything


def process(
    model,
    tokenizer,
    prompt,
    past_key_values,
    tokens_to_generate: int = 128,
    stop: list[str] = [""],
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
    if "llama" in model_name.lower():
        # prompt = f"[INST]\n{prompt}\n[/INST]"
        prompt = f"<s>[INST] <<SYS>>\nYou are a helpful assistant.\n<</SYS>>\n\n{prompt} [/INST]"
    # elif "qwen" in model_name.lower():
    #     prompt = f"""<s>[INST] {prompt} [/INST]"""
    return prompt

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run inference with a language model.")
    parser.add_argument("--model_name_or_path", type=str, required=True, help="Path to the model.")
    parser.add_argument("--hf_cache_dir", type=str, default=None, help="Path to the Hugging Face cache directory.")
    parser.add_argument("--precision", type=str, default='fp16', choices=['fp16', 'bf16', 'fp32'], help="Model precision.")

    parser.add_argument("--cache_type", type=str, required=True, help="Cache method to use.")
    parser.add_argument("--cache_ratio", type=float, default=0.8, help="Cache ratio.")

    parser.add_argument("--data_path", required=True, help='path to jsonl data file')
    parser.add_argument("--save_dir", required=True, help='path to save the prediction jsonl files')

    args = parser.parse_args()
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(42)

    model, tokenizer = load_model_and_tokenizer(args.model_name_or_path, args.precision, args.hf_cache_dir)
    enable_optimal_brain_kv(model, model_name="llama" if "llama" in args.model_name_or_path.lower() else "qwen2")

    past_key_values = load_kv_cache(model, args.cache_type, 
                                    recent_ratio=0.05 * args.cache_ratio,
                                    special_ratio=0.95 * args.cache_ratio,
                                    use_ptb_window=True)
    print("Model, tokenizer, cache algorithm loaded")
    print("Cache: ", past_key_values)
    model.eval()
    model = model.to(args.device)
    print(f"Model moved to {args.device}")

    assert args.data_path.endswith('.jsonl'), "The input file should be a jsonl file."
    benchmark_name = args.data_path.split("/")[-2]
    assert benchmark_name in ['niah_single_1', 'niah_single_2', 'niah_single_3']
    save_folder = os.path.join(args.save_dir, f"{args.cache_type}_cr{args.cache_ratio}")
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
                    tokens_to_generate=128,
                    stop=["[/INST]"],
                )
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