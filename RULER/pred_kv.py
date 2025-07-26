import torch

import json
import sys
import os

from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.append("../../EfficientKV")
from utils_lm.cache_utils import OBCache, OBCScoreTracker, H2OCache



def get_llm(name_or_path):
    tokenizer = AutoTokenizer.from_pretrained(name_or_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(name_or_path, trust_remote_code=True, device_map="auto", torch_dtype=torch.float16,)

    if tokenizer.pad_token is None:
        # add pad token to allow batching (known issue for llama2)
        tokenizer.padding_side = 'left'
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    return tokenizer, model


def get_cache(model, 
              method,
              cr):

    if method == "h2o":
        past_key_values = H2OCache(model, window_ratio=cr, heavy_ratio=cr/2)
    elif method == "obc_p1":
        past_key_values = OBCache(model, score_tracker=OBCScoreTracker(p=1), window_ratio=cr, heavy_ratio=cr/2)
    elif method == "obc_p2":
        past_key_values = OBCache(model, score_tracker=OBCScoreTracker(p=2), window_ratio=cr, heavy_ratio=cr/2)

    return past_key_values


def process(
        model,
        tokenizer,
        past_key_values,
        prompt,
        stop_words: str = ""
):  

    prompt = tokenizer.apply_chat_template([
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ], tokenize=False, add_generation_prompt=True)

    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(model.device)
    outputs = model.generate(
        input_ids=inputs.input_ids,
        do_sample=False,
        past_key_values=past_key_values,
        return_dict_in_generate=True,
        output_attentions=True,
        max_new_tokens=64,
        temperature=1.0,
    )

    stop = list(filter(None, stop_words.split(',')))
    generated_text = tokenizer.decode(outputs.sequences[0].tolist(), skip_special_tokens=False)
    
    answer = generated_text[len(prompt):].replace(tokenizer.eos_token, "").strip()
    return answer

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run inference with a language model.")
    parser.add_argument("--model_name_or_path", type=str, required=True, help="Path to the model.")
    parser.add_argument("--method", type=str, choices=["h2o", "obc_p1", "obc_p2"], required=True, help="Cache method to use.")
    parser.add_argument("--cr", type=float, default=0.8, help="Cache ratio.")

    parser.add_argument("--data_path", required=True, help='path to load the dataset jsonl files')
    parser.add_argument("--save_dir", required=True, help='path to save the prediction jsonl files')

    args = parser.parse_args()

    tokenizer, model = get_llm(args.model_name_or_path)
    past_key_values = get_cache(model, args.method, args.cr)

    fname = args.data_path.split('/')[-1]
    benchmark_name = args.data_path.split('/')[-2]
    assert fname.endswith('.jsonl'), "The input file should be a jsonl file."
    assert benchmark_name in ['niah_single_1', 'niah_single_2', 'niah_single_3']
    with open(args.data_path, 'r') as f:
        data = [json.loads(line) for line in f]
        
        
    save_folder = os.path.join(args.save_dir, f"{args.method}_cr{args.cr}")
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)
    with open(os.path.join(save_folder, benchmark_name+".jsonl"), 'w') as f:
        for item in tqdm(data, total=len(data), desc="Inferring NIAH..."):
            prompt = item['input']
            pred = process(
                model=model,
                tokenizer=tokenizer,
                past_key_values=past_key_values,
                prompt=prompt,
                stop_words=item.get('stop', "")
            )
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


if __name__ == "__main__":
    main()


"""
python pred_kv.py \
    --model_name_or_path /Users/tracy/Desktop/Qwen2-0.5B-Instruct \
    --method h2o \
    --cr 0.5 \
    --data_path ./data/niah_single_1/validation.jsonl \
    --save_dir ./data/niah_single_1

"""