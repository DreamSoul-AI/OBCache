import torch

import json
import sys
import os
import time

from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.append("../../EfficientKV")
from utils_lm.cache_utils import OBCache, OBCScoreTracker, H2OCache


def get_llm(name_or_path, device, precision='fp16', cache_dir=None):
    tokenizer = AutoTokenizer.from_pretrained(name_or_path, trust_remote_code=True, cache_dir=cache_dir)
    model = AutoModelForCausalLM.from_pretrained(name_or_path, trust_remote_code=True, 
                                                 attn_implementation='eager',
                                                 torch_dtype=torch.float16 if precision == 'fp16' else torch.bfloat16 if precision == 'bf16' else torch.float32,
                                                 cache_dir=cache_dir).to(device)
    if tokenizer.pad_token is None:
        tokenizer.padding_side = 'left'
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    return tokenizer, model


def get_cache(model, method, cr):
    if method == "h2o":
        past_key_values = H2OCache(model, window_ratio=cr, heavy_ratio=cr/2)
    elif method == "obc_p1":
        past_key_values = OBCache(model, score_tracker=OBCScoreTracker(p=1), window_ratio=cr, heavy_ratio=cr/2)
    elif method == "obc_p2":
        past_key_values = OBCache(model, score_tracker=OBCScoreTracker(p=2), window_ratio=cr, heavy_ratio=cr/2)
    elif method == "full":
        past_key_values = None

    return past_key_values


def process(
        model,
        tokenizer,
        past_key_values,
        prompt,
        tokens_to_generate: int = 64,
):  

    prompt = tokenizer.apply_chat_template([
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ], tokenize=False, add_generation_prompt=True)

    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(model.device)
    input_len = inputs.input_ids.shape[1]
    outputs = model.generate(
        input_ids=inputs.input_ids,
        do_sample=False,
        past_key_values=past_key_values,
        return_dict_in_generate=True,
        output_attentions=True,
        max_new_tokens=tokens_to_generate,
        temperature=1.0,
    )
    generated_tokens = outputs.sequences[0][input_len:]
    generated_text = tokenizer.decode(generated_tokens.tolist(), skip_special_tokens=True).strip()

    answer = generated_text.replace(tokenizer.eos_token or "", "").strip()
    return answer

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run inference with a language model.")
    parser.add_argument("--model_name_or_path", type=str, required=True, help="Path to the model.")
    parser.add_argument("--hf_cache_dir", type=str, default=None, help="Path to the Hugging Face cache directory.")
    parser.add_argument("--precision", type=str, default='fp16', choices=['fp16', 'bf16', 'fp32'], help="Model precision.")

    parser.add_argument("--method", type=str, choices=["h2o", "obc_p1", "obc_p2", "full"], required=True, help="Cache method to use.")
    parser.add_argument("--cr", type=float, default=0.8, help="Cache ratio.")

    parser.add_argument("--data_path", required=True, help='path to jsonl data file')
    parser.add_argument("--save_dir", required=True, help='path to save the prediction jsonl files')

    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start_time = time.time()

    tokenizer, model = get_llm(args.model_name_or_path, device, precision=args.precision, cache_dir=args.hf_cache_dir)
    model.eval()
    past_key_values = get_cache(model, args.method, args.cr)


    assert args.data_path.endswith('.jsonl'), "The input file should be a jsonl file."
    benchmark_name = args.data_path.split("/")[-2]
    assert benchmark_name in ['niah_single_1', 'niah_single_2', 'niah_single_3']
    save_folder = os.path.join(args.save_dir, f"{args.method}_cr{args.cr}")
    os.makedirs(save_folder, exist_ok=True)

    with open(args.data_path, 'r') as f:
        data = [json.loads(line) for line in f]

    with open(os.path.join(save_folder, f"{benchmark_name}.jsonl"), 'w') as f:
        with torch.no_grad():
            for item in tqdm(data, total=len(data), desc="Inferring NIAH..."):
                prompt = item['input']
                pred = process(
                    model=model,
                    tokenizer=tokenizer,
                    past_key_values=past_key_values,
                    prompt=prompt,
                    tokens_to_generate=128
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