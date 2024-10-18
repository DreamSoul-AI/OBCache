# Code adapted from https://github.com/locuslab/wanda/blob/main/lib/eval.py

import torch
import torch.nn as nn
from func.data import get_loaders  # from data.py
import fnmatch
# from lm_eval.models.huggingface import HFLM
# import datasets

# Function to evaluate perplexity (ppl) on a specified model and tokenizer
def eval_ppl(args, model, tokenizer, device=torch.device("cuda:0")):
    dataset = "wikitext2"
    print(f"Evaluating perplexity on {dataset}")
    
    _, testloader = get_loaders(
        dataset, seed=0, seqlen=model.seqlen, tokenizer=tokenizer 
    )
    
    with torch.no_grad():
        ppl_test = eval_ppl_wikitext(model, testloader, batch_size=1, device=device)
    return ppl_test 

# Calculate perplexity on wikitext
def eval_ppl_wikitext(model, testenc, batch_size=1, device=None):
    testenc = testenc.input_ids
    nsamples = testenc.numel() // model.seqlen
    nlls = []
    print(f"Number of samples: {nsamples}")
    
    for i in range(0, nsamples, batch_size):
        if i % 50 == 0:
            print(f"Processing sample {i}/{nsamples}")
        
        j = min(i + batch_size, nsamples)
        inputs = testenc[:, (i * model.seqlen):(j * model.seqlen)].to(device)
        inputs = inputs.reshape(j - i, model.seqlen)
        
        lm_logits = model(inputs).logits
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = inputs[:, 1:]
        
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        )
        
        neg_log_likelihood = loss.float() * model.seqlen * (j - i)
        nlls.append(neg_log_likelihood)
    
    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * model.seqlen))
    torch.cuda.empty_cache()
    return ppl.item()

# Evaluate zero-shot performance on lm-eval-harness
def eval_zero_shot(model_name, model, task_list=None, num_fewshot=0, use_accelerate=False):
    if task_list is None:
        # task_list = ["boolq",
        #              "rte",
        #              "hellaswag",
        #              "winogrande",
        #              "arc_challenge",
        #              "arc_easy",
        #              "openbookqa"]
        task_list = ["hellaswag","openbookqa","winogrande","arc_challenge","arc_easy","boolq","piqa"]
    
    from lm_eval import evaluator, tasks
    from lm_eval.tasks import TaskManager
    import lm_eval
    
    def pattern_match(patterns, source_list):
        task_names = set()
        for pattern in patterns:
            for matching in fnmatch.filter(source_list, pattern):
                task_names.add(matching)
        return list(task_names)
    
    # datasets.config.TRUST_REMOTE_CODE = True

    tm = TaskManager()
    all_task_names = tm.all_tasks
    # print(f"All available tasks: {all_task_names}")
    task_names = pattern_match(task_list, all_task_names)
    print(f"Selected tasks for evaluation: {task_names}")

    model_args = f"pretrained={model_name},cache_dir=./llm_weights,dtype=bfloat16"
    limit = None 
    # if any(x in model_name.lower() for x in ["70b", "65b"]):
    #     limit = 2000
    # if use_accelerate:
    #     model_args += ",use_accelerate=True"
    #     pass

    # wrapped_model = HFLM(model)
    
    # lm_eval.tasks.initialize_tasks()
    results = evaluator.simple_evaluate(
        model="hf",
        model_args=model_args,
        tasks=task_names,
        num_fewshot=num_fewshot,
        batch_size=None,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        use_cache=None,
        limit=limit,
        # description_dict={},
        # decontamination_ngrams_path=None,
        check_integrity=False,
        # pretrained_model=model,
        # tokenizer=tokenizer, 
        # add_special_tokens=add_special_tokens
        log_samples=False,
    )
    
    return results