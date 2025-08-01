import os
from datasets import load_dataset
import torch
import json
from transformers import (
    AutoTokenizer,
    AutoConfig,
    LlamaTokenizer,
    LlamaForCausalLM,
    AutoModelForCausalLM,
)
from tqdm import tqdm
import numpy as np
import random
import argparse

import sys
sys.path.append("../../EfficientKV")
from utils_lm.cache_utils import *
from utils_lm.generation_utils import LMGenerator
from position_shift.utils import enable_position_shift
from utils import load_model_and_tokenizer, load_kv_cache, seed_everything


def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=[
            "qwen2-0.5b-instruct",
            "llama2-7b-chat-4k",
            "longchat-v1.5-7b-32k",
            "xgen-7b-8k",
            "internlm-7b-8k",
            "chatglm2-6b",
            "chatglm2-6b-32k",
            "chatglm3-6b-32k",
            "vicuna-v1.5-7b-16k",
            "Mistral-7B-Instruct-v0.3",
            "Meta-Llama-3.1-8B-Instruct",
        ],
    )
    parser.add_argument("--precision", type=str, default="fp16", choices=["fp16", "bf16", "fp32"], help="Model precision")
    parser.add_argument("--hf_cache_dir", type=str, default=None, help="Huggingface cache directory")
    parser.add_argument("--e", action="store_true", help="Evaluate on LongBench-E")
    parser.add_argument("--task", type=str, help="task name", required=True)

    parser.add_argument("--cache_type", type=str, required=True, choices=["h2o", "obc_p1", "obc_p2", "full"])
    parser.add_argument("--cache_ratio", type=float, default=0.8, help="cache ratio")

    parser.add_argument("--num_samples", type=int, default=None, help="number of samples to predict, default is None (predict all samples)")
    parser.add_argument("--save_dir", type=str, default="pred", help="directory to save predictions")
    return parser.parse_args(args)


# This is the customized building prompt for chat models
def build_chat(tokenizer, prompt, model_name):
    if "chatglm3" in model_name:
        prompt = tokenizer.build_chat_input(prompt)
    elif "chatglm" in model_name:
        prompt = tokenizer.build_prompt(prompt)
    elif "longchat" in model_name or "vicuna" in model_name:
        from fastchat.model import get_conversation_template

        conv = get_conversation_template("vicuna")
        conv.append_message(conv.roles[0], prompt)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
    elif "llama2" in model_name:
        prompt = f"[INST]{prompt}[/INST]"
    elif "xgen" in model_name:
        header = (
            "A chat between a curious human and an artificial intelligence assistant. "
            "The assistant gives helpful, detailed, and polite answers to the human's questions.\n\n"
        )
        prompt = header + f" ### Human: {prompt}\n###"
    elif "internlm" in model_name:
        prompt = f"<|User|>:{prompt}<eoh>\n<|Bot|>:"

    elif "qwen" in model_name:
        prompt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


def post_process(response, model_name):
    if "xgen" in model_name:
        response = response.strip().replace("Assistant:", "")
    elif "internlm" in model_name:
        response = response.split("<eoa>")[0]
    return response


def get_pred(
    model,
    tokenizer,
    data,
    max_length,
    max_gen,
    prompt_format,
    dataset,
    device,
    model_name,
    past_key_values=None,
    out_path=None,
):
    preds = []
    with open(out_path, "w", encoding="utf-8") as out_f:
        for json_obj in tqdm(data, total=len(data), desc=f"Inference on {dataset} with {model_name}..."):
            prompt = prompt_format.format(**json_obj)
            # truncate to fit max_length (we suggest truncate in the middle, since the left and right side may contain crucial instructions)
            tokenized_prompt = tokenizer(
                prompt, truncation=False, return_tensors="pt"
            ).input_ids[0]
            if "chatglm3" in model_name:
                tokenized_prompt = tokenizer(
                    prompt, truncation=False, return_tensors="pt", add_special_tokens=False
                ).input_ids[0]
            if len(tokenized_prompt) > max_length:
                half = int(max_length / 2)
                prompt = tokenizer.decode(
                    tokenized_prompt[:half], skip_special_tokens=True
                ) + tokenizer.decode(tokenized_prompt[-half:], skip_special_tokens=True)
            if dataset not in [
                "trec",
                "triviaqa",
                "samsum",
                "lsht",
                "lcc",
                "repobench-p",
            ]:  # chat models are better off without build prompts on these tasks
                prompt = build_chat(tokenizer, prompt, model_name)

            # if "chatglm3" in model_name:
            #     input = prompt.to(device)
            # else:
            #     input = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)

            # context_length = input.input_ids.shape[-1]

            if (
                dataset == "samsum"
            ):  # prevent illegal output on samsum (model endlessly repeat "\nDialogue"), might be a prompting issue
                assert False
            else:
                # with torch.no_grad():
                #     output = model.generate(
                #         **input,
                #         max_new_tokens=max_gen,
                #         num_beams=1,
                #         do_sample=False,
                #         temperature=1.0,
                #         past_key_values=past_key_values,
                #         use_cache=True,
                #         return_dict_in_generate=True,
                #         output_attentions=True,
                #     )[0]
                lm_generator = LMGenerator(model, tokenizer)
                outputs = lm_generator.generate(
                            prompt, 
                            past_key_values,
                            max_gen_length=max_gen,
                            do_sample=False)
                pred = outputs.generated_text
                if past_key_values is not None:
                    past_key_values.reset()

            # pred = tokenizer.decode(output[0][context_length:], skip_special_tokens=True)
            pred = post_process(pred, model_name)
            
            result = {
                    "pred": pred,
                    "answers": json_obj["answers"],
                    "all_classes": json_obj["all_classes"],
                    "length": json_obj["length"],
                }

            out_f.write(json.dumps(result, ensure_ascii=False)+"\n")
            out_f.flush()

            preds.append(result)
    return preds


def load_model_and_tokenizer(path, model_name, device, precision="fp16", cache_dir=None):
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, cache_dir=cache_dir)
    model = AutoModelForCausalLM.from_pretrained(
        path, trust_remote_code=True, attn_implementation='eager',
        torch_dtype=torch.float16 if precision == "fp16" else torch.bfloat16 if precision == "bf16" else torch.float32, cache_dir=cache_dir
    ).to(device)
    model = model.eval()
    return model, tokenizer


if __name__ == "__main__":
    seed_everything(42)
    args = parse_args()
    model2path = json.load(open("config/model2path.json", "r"))
    model2maxlen = json.load(open("config/model2maxlen.json", "r"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = args.model
    
    model, tokenizer = load_model_and_tokenizer(
        model2path[model_name], model_name, device, args.precision, args.hf_cache_dir
    )
    # enable_position_shift(model, model_name="llama" if "llama" in args.model_name.lower() else "qwen2")
    # print("Position rolling enabled")
    past_key_values = load_kv_cache(model, args.cache_type, 
                                    recent_ratio=args.cache_ratio/2,
                                    special_ratio=args.cache_ratio/2)
    print("Model, tokenizer, cache algorithm loaded")
    print("Cache: ", past_key_values)
    
    max_length = model2maxlen[model_name]
    if args.e:
        datasets = [
            "qasper",
            "multifieldqa_en",
            "hotpotqa",
            "2wikimqa",
            "gov_report",
            "multi_news",
            "trec",
            "triviaqa",
            "samsum",
            "passage_count",
            "passage_retrieval_en",
            "lcc",
            "repobench-p",
        ]
    else:
        datasets = [args.task]
    # we design specific prompt format and max generation length for each task, feel free to modify them to optimize model output
    dataset2prompt = json.load(open("config/dataset2prompt.json", "r"))
    dataset2maxlen = json.load(open("config/dataset2maxlen.json", "r"))
    # predict on each dataset
    
    
    for dataset in datasets:
        if args.e:
            output_dir = os.path.join(args.save_dir, "pred_e")
            os.makedirs(output_dir, exist_ok=True)

            data = load_dataset("THUDM/LongBench", f"{dataset}_e", split="test")
            if not os.path.exists(f"{output_dir}/{model_name}"):
                os.makedirs(f"{output_dir}/{model_name}")
            out_path = f"{output_dir}/{model_name}/{dataset}.jsonl"
            if args.method != "full":
                out_path = f"{output_dir}/{model_name}/{dataset}-{args.method}-cr{args.cr}.jsonl"
            else:
                out_path = f"{output_dir}/{model_name}/{dataset}-full.jsonl"
        else:
            output_dir = os.path.join(args.save_dir, "pred")
            os.makedirs(output_dir, exist_ok=True)

            data = load_dataset("THUDM/LongBench", dataset, split="test")
            if not os.path.exists(f"{output_dir}/{model_name}"):
                os.makedirs(f"{output_dir}/{model_name}")
            if args.method != "full":
                out_path = f"{output_dir}/{model_name}/{dataset}-{args.method}-cr{args.cr}.jsonl"
            else:
                out_path = f"{output_dir}/{model_name}/{dataset}-full.jsonl"

        if args.num_samples is not None:
            dataset_samples = len(data)
            data = data[:args.num_samples]
            print(f"Using subset {args.num_samples}/{dataset_samples} samples for prediction on {dataset}.")

        prompt_format = dataset2prompt[dataset]
        max_gen = dataset2maxlen[dataset]
        preds = get_pred(
            model,
            tokenizer,
            data,
            max_length,
            max_gen,
            prompt_format,
            dataset,
            device,
            model_name,
            past_key_values=past_key_values,
            out_path=out_path,
        )