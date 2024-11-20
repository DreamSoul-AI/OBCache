## Long Seq LLMs

Implementation of LLM efficient inference based on KV cache eviction algorithms. Code mainly adapted from [H2O](https://arxiv.org/abs/2306.14048) and [Attention Sink](https://arxiv.org/abs/2309.17453). 

### Folder Structure
- `eval/`: includes folders for conducting LLM evaluation benchmarks (HELM, lm-eval-harness, LongBench).
- `models/`: modified hf LLM structures, use attn mask for fake pruning implementation (deprecated).
- `utils_real_drop/`: modified hf LLM attention modules with kv cache real eviction functionalities.

### To Evaluate Long Context Language Modeling Abilities
```bash
python eval_perplexity.py \
    --model_name facebook/opt-125m \
    --output_path ../../outputs/h2o \
    --exp_name wikitext_opt125m_4_2044 \
    --enable_h2o_cache \ ## if use sink, replace with --enable_sink_cache
    --hh_size 4 \ ## if use sink, replace with --sink_size 4
    --recent_size 2043 \ ## the actual recent budget is this plus 1
    --eval_token_num 3000 ## number of tokens to evaluate long context ppl scores over
```
This performs perplexity computation in a token-by-token manner (with teacher forcing) with kv eviction algorithms enabled. Full scripts can be referred to at `scripts/eval_ppl.sh`. The main purpose of this is to evaluate how good the LLM is when they need to **generate long** (i.e., focus on decoding).

Note: when the # of evaluated tokens is within max attention length, this is equivalent to full cache decoding. The main purpose is to evalute LLM's language modeling ability (continue to generate smooth contents) even though decoding is performed beyond the pre-trained attention window. Besides, can also set a smaller cache budget than pretrained max length in H2O (but this is not the purpose of attention sink). 

### To Evaluate Long Context Task Performances
```bash
python eval_summ.py \
    --model_name facebook/opt-125m \
    --input_path ../../data/helm/xsum_3shot.jsonl \
    --output_path ../../outputs/h2o \
    --exp_name xsum3shot_opt125m_4_2044 \
    --enable_h2o_cache \ ## if use sink, replace with --enable_sink_cache
    --hh_size 4 \ ## if use sink, replace with --sink_size 4
    --recent_size 2043 \ ## the actual recent budget is this plus 1
    --sample_num 100 ## number of examples to evaluate 
```
This performs text generation for (long context) summarization tasks with kv cache eviction algorithms enabled. Full scripts can be referred to at `scripts/eval_summ.sh`. The main purpose of this is to evaluate how good the LLM is when the **input prompt is long** (i.e., focus on pre-filling).

Note: this is not the main purpose of attention sink (non-stop != infinite length). For H2O, they typically use a RATIO for heavyhitter and recent cache budget based on varying input length. The current implementation uses a CONSTANT cache budget. Alternatively, this file can be adapted to other long context tasks other than summarization, e.g., long context QA, few shot tasks, code generation ...

### To Evaluate Long Context Multi-Round Streaming Performance (Most Practical)
```bash
python eval_streaming.py \
    --model_name facebook/opt-1.3b \
    --input_path ../data/llm_judge/mt_bench.jsonl \
    --exp_name streaming_opt1.3b_4_2044 \
    --enable_sink_cache \ ## if use h2o, replace with --enable_h2o_cache
    --sink_size 4 \ ## if use h2o, replace with --hh_size 4
    --recent_size 2043 \ ## the actual recent budget is this plus 1
    --max_gen_len 1024 \
    --sample_num 5 ## number of user inputs to simulate
```

This simulates a streaming scenario of LLMs with kv cache eviction algorithms enabled. It uses some multi-turn open-ended questions from [judge-llm-as-a-judge](https://github.com/lm-sys/FastChat/tree/main/fastchat/llm_judge) as user input for evaluating chat assistants. The main purpose of this can be a combination of previous two tasks. 

Note: need further investigation on the evaluation part, current code is only a demo. This is also more relevant to the notion of LLM memory.  


### TODO:
baseline experiments
1. add another baseline [CAM(cache merging)](https://github.com/zyxxmu/cam) into current implementation.
2. add other common LLMs, e.g., Llamma, Mistral, ...
3. more sota baselines coming out, e.g., SnapKV, MInference, ...

our approach
3. brainstorm ideas for improving CaM, e.g., perturbation perspecitve, better merging approach, better merge set selection