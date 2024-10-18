import argparse
import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from func.eval import eval_ppl, eval_zero_shot

def get_llm(model_name, cache_dir="llm_weights"):
    model = AutoModelForCausalLM.from_pretrained(
        model_name, 
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32, 
        cache_dir=cache_dir, 
        low_cpu_mem_usage=True, 
        device_map="auto" if torch.cuda.is_available() else None
    )
    model.seqlen = model.config.max_position_embeddings 
    model.eval()
    return model

def main():
    parser = argparse.ArgumentParser(description="High-level Evaluation Framework for Pretrained Language Models")
    
    # Model parameters
    parser.add_argument('--model', type=str, required=True, help='Pretrained model name or path (e.g., "gpt2")')
    parser.add_argument('--cache_dir', type=str, default="llm_weights", help='Cache directory for models and tokenizers')
    
    # Evaluation parameters
    parser.add_argument('--ctx_length', type=int, default=1024, help='Context length for perplexity evaluation')  # GPT-2 max_length=1024
    parser.add_argument('--seed', type=int, default=0, help='Random seed for reproducibility')
    # parser.add_argument('--nsamples', type=int, default=128, help='Number of calibration samples')
    
    # Save eval results (include 2 json files)
    parser.add_argument('--save', type=str, default='./results', help='Path to save results')
    # parser.add_argument('--save_model', type=str, default=None, help='Path to save the model')
    
    # Evaluation zero-shot performance
    parser.add_argument('--eval_zero_shot', action='store_true', help='Whether to evaluate zero-shot tasks')
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Load model
    print(f"Loading model: {args.model}")
    model = get_llm(args.model, args.cache_dir)
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        cache_dir=args.cache_dir,
        padding_side="right",
        use_fast=False,
        clean_up_tokenization_spaces=True
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Perplexity
    ppl_test = eval_ppl(args, model, tokenizer, device)
    print(f"Wikitext2 Perplexity: {ppl_test}")
    
    # Save results to given path
    if args.save:
        os.makedirs(args.save, exist_ok=True)
        save_filepath = os.path.join(args.save, "ppl_results.json")
        results = {
            "model": args.model,
            "perplexity": ppl_test
        }
        with open(save_filepath, "w") as f:
            json.dump(results, f, indent=4)
        print(f"Saved evaluation results to {save_filepath}")
    
    # Evaluation on zero-shot tasks (lm-eval)
    if args.eval_zero_shot:
        # task_list = [#"boolq", 
        #              "rte", 
        #              "hellaswag", 
        #              #"winogrande", 
        #              "arc_easy", 
        #              "arc_challenge", 
        #              "openbookqa"]
        task_list = ["rte", 
                     "arc_easy", 
                     "arc_challenge", 
                     "openbookqa",
                    ]
        print("Evaluating zero-shot tasks")
        results = eval_zero_shot(
            model_name=args.model,
            model=model,
            # tokenizer=tokenizer,
            task_list=task_list,
            num_fewshot=0,
            use_accelerate=False,
            # add_special_tokens=False
        )
        print("Zero-shot Evaluation Results:")
        # print(json.dumps(results, indent=4))
        print(results)
        print(type(results))
        class dtypeEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, torch.dtype): # might wanna add np, jnp types too?
                    return str(obj)
                return json.JSONEncoder.default(self, obj)

        print(json.dumps(results, indent=4, cls=dtypeEncoder))

        # Save zero-shot results
        if args.save:
            zero_shot_filepath = os.path.join(args.save, "zero_shot_results.json")
            with open(zero_shot_filepath, "w") as f:
                json.dump(results, f, indent=4, cls=dtypeEncoder)
            print(f"Saved zero-shot evaluation results to {zero_shot_filepath}")
    
    # Save model
    # if args.save_model:
    #     model.save_pretrained(args.save_model)
    #     tokenizer.save_pretrained(args.save_model)
    #     print(f"Saved model to {args.save_model}")

if __name__ == '__main__':
    main()

"""
python run_eval.py --model openai-community/gpt2 --save ./results --eval_zero_shot
"""