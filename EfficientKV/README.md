# Efficient KV-Cache For LLMs

A unified kv-cache implementation for LLMs based on [HF's cache utilities](https://huggingface.co/docs/transformers/en/kv_cache#generate-with-cache)


## Adding KV-Cache Algorithms
KV-Cache algorithms are implemented based on [Cache](https://github.com/huggingface/transformers/blob/v4.48.2/src/transformers/cache_utils.py#L27). They are put under `utils_lm/cache_utils.py`. HF has provided an extensive list of KV-Cache algorithms implementation. We have additionally implemented [H2OCache](https://arxiv.org/abs/2306.14048). 

Below is an example LLM decoding process with [SinkCache](https://github.com/huggingface/transformers/blob/v4.48.2/src/transformers/cache_utils.py#L882) enabled: 

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from cache_utils import SinkCache

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B-Instruct")

lm_generator = LMGenerator(model, tokenizer)
gen_config = LMGenerationConfig(max_gen_length=50, do_sample=True, temperature=0.7)

past_key_values = SinkCache(window_length=256, num_sink_tokens=4)
outputs = lm_generator.generate("My name is Qwen2", gen_config, past_key_values)
```

See more detailed usage examples in `example_generation.py`. 


## Evaluating Different KV-Cache Algorithms

- `eval_lm.py`: evaluate standard language modeling abilities when using different kv-cache algorithms; this reports perplexity scores
- `eval_gen.py`: evaluate text-completion-based tasks; currently it's only implemented for the [XSUM](https://paperswithcode.com/dataset/xsum) summarization benchmark
- `eval_cls.py`: evaluate classification-based tasks (such as QA from [lm-eval-harness](https://github.com/EleutherAI/lm-evaluation-harness)); not implemented yet 
- `streaming.py`: use LLMs with KVCache algorithms enabled in real-time (e.g., chat-bot); not implemented yet


## TODOs

- [x] verify Sink and H2O functionalities 
- [x] H2O and Sink Cache implementation needs key re-rotation, which might be a concern (Sink uses rerotation cached; H2O cannot when num_coming > 1)
- [] complete evaluation scripts (more benchmarks, more tasks and models...)
- [] reproduce H2O and Sink results
- [] implement CaM cache, reproduce its results
- [] brainstorm new ideas for cache merging