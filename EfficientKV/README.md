# Efficient KV-Cache For LLMs

A unified kv-cache implementation for LLMs based on [HF's cache utilities](https://huggingface.co/docs/transformers/en/kv_cache#generate-with-cache)

## Install Dependencies
```bash
pip install transformers==4.47.0
```

## KV-Cache Classes
KV-Cache algorithms are implemented based on [Cache](https://github.com/huggingface/transformers/blob/v4.48.2/src/transformers/cache_utils.py#L27). They are put under `utils_lm/cache_utils.py`. HF has provided an extensive list of KV-Cache algorithms implementation. We have re-implemented [SinkCache](https://arxiv.org/abs/2309.17453) and additionally provided [H2OCache](https://arxiv.org/abs/2306.14048) and [CaMCache](https://openreview.net/forum?id=LCTmppB165)

Below is an example programmatic usage for LLM decoding process: 

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from utils_lm.cache_utils import SinkCache, H2OCache, CaMCache

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B-Instruct")

# To use SinkCache
past_key_values = SinkCache(model, window_length=256, num_sink_tokens=4)

# To use H2OCache
past_key_values = H2OCache(model, window_length=256, num_heavy_tokens=128)

# To use CaMCache
past_key_values = CaMCache(model, m=32,          # number of to-be-merged tokens
                           evict_method="sink",  # or "h2o"
                           merge_score_fn="acc", # or "cur" (current-step attention)
                           window_length=256,
                           num_sink_tokens=4     # or `num_heavy_tokens`=32 
)

prompt = "Give me a short introduction to large language models."
input_ids = tokenizer.encode(prompt, return_tensors="pt")
outputs = model.generate(input_ids=input_ids, past_key_values=past_key_values,
    return_dict_in_generate=True, output_attentions=True,
    max_new_tokens=64, min_new_tokens=32, do_sample=True, temperature=0.7, top_k=20, top_p=0.8
)
generated_text = tokenizer.decode(outputs['sequences'].squeeze(0)[input_ids.size(1):])

# To clear kv cache
past_key_values.reset()
```


## Evaluation

- `eval_lm.py`: evaluate standard language modeling abilities when using different kv-cache algorithms; this reports perplexity scores
- `eval_gen.py`: evaluate text-completion-based tasks; currently it's only implemented for the [XSUM](https://paperswithcode.com/dataset/xsum) summarization benchmark
- `eval_cls.py`: evaluate classification-based tasks (such as QA from [lm-eval-harness](https://github.com/EleutherAI/lm-evaluation-harness)); not implemented yet 
- `streaming.py`: use LLMs with KVCache algorithms enabled in real-time (e.g., chat-bot); not implemented yet


## TODOs

- [ ] augment evaluation scripts (more benchmarks with streamlined scripts)
- [x] reproduce H2O and Sink results
- [x] implement CaM cache, reproduce its results
- [ ] brainstorm new ideas for cache merging (OBS, OBD)