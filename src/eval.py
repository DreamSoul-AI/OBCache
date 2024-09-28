import torch
import torch.nn as nn
from data import make_data_loader  # 确保你有数据加载的函数
import fnmatch
from lm_eval import tasks, evaluator

def eval_ppl(args, model, tokenizer, device):
    # load evaluation data
    test_loader = make_data_loader(
        data_name="wikitext",
        data_path=None,
        split='test',
        tokenizer_ckpt=None,
        seq_len=model.config.n_positions,
        num_samples=None,
        tokenizer=tokenizer,
        batch_size=1,
        shuffle=False
    )

    model.to(device)
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for batch in test_loader:
            inputs = batch[0].to(device)
            labels = inputs.clone()
            outputs = model(inputs, labels=labels)
            loss = outputs.loss
            total_loss += loss.item() * inputs.size(1)
            total_tokens += inputs.size(1)

    avg_loss = total_loss / total_tokens
    perplexity = torch.exp(torch.tensor(avg_loss))
    return perplexity.item()

# 对 wikitext 进行评估的具体函数
def eval_ppl_wikitext(model, testloader, bs=1, device=None):
    nsamples = len(testloader)
    nlls = []
    print(f"样本数量: {nsamples}")

    for i in range(0, nsamples, bs):
        if i % 50 == 0:
            print(f"正在处理样本 {i}")

        j = min(i+bs, nsamples)
        inputs = testloader[i][0].to(device)
        inputs = inputs.reshape(j-i, model.seqlen)

        # 模型前向传递
        lm_logits = model(inputs).logits
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = inputs[:, 1:]

        # 计算交叉熵损失
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1))

        # 计算负对数似然
        neg_log_likelihood = loss.float() * model.seqlen * (j-i)
        nlls.append(neg_log_likelihood)

    # 计算困惑度
    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * model.seqlen))

    # 清理 GPU 缓存
    torch.cuda.empty_cache()
    
    return ppl.item()

# Zero-shot evalutation
def eval_zero_shot(model_name, model, tokenizer, task_list=None, num_fewshot=0, add_special_tokens=False):
    if task_list is None:
        task_list = ["boolq", "rte", "hellaswag", "winogrande", "arc_challenge", "arc_easy", "openbookqa"]

    # 匹配任务
    def pattern_match(patterns, source_list):
        task_names = set()
        for pattern in patterns:
            for matching in fnmatch.filter(source_list, pattern):
                task_names.add(matching)
        return list(task_names)

    # 从任务列表中匹配任务
    task_names = pattern_match(task_list, tasks.ALL_TASKS)

    # 调用评估器进行评估
    results = evaluator.simple_evaluate(
        model="hf-causal-experimental",
        model_args=f"pretrained={model_name},cache_dir=./llm_weights",
        tasks=task_names,
        num_fewshot=num_fewshot,
        batch_size=None,
        device=None,
        no_cache=True,
        description_dict={},
        decontamination_ngrams_path=None,
        check_integrity=False,
        pretrained_model=model,
        tokenizer=tokenizer,
        add_special_tokens=add_special_tokens
    )

    return results