# OBCache: Optimal Brain KV Cache Pruning for Efficient Long-Context LLM Inference

Official code repository for the KV-cache eviction method presented in the paper **OBCache: Optimal Brain KV Cache Pruning for Efficient Long-Context LLM Inference**.

## Usage

### Environment Setup
```bash
conda create -n obc python=3.12
conda activate obc

pip install transformers==4.47.0
pip install flash-attn==2.7.3 --no-build-isolation
```

### LLM Inference with Cache Eviction
Our cache eviction implementation are based on [transformers cache utilities](https://huggingface.co/docs/transformers/en/kv_cache#generate-with-cache). `OBCache` generalizes existing attention-based methods, e.g., [H2O](https://arxiv.org/abs/2306.14048), [TOVA](https://arxiv.org/abs/2401.06104) and [SnapKV](https://arxiv.org/abs/2404.14469). Below is an example demonstrating how to generate with `OBCache` with transformers library. More details are provided in `example_generate.py` script.

```python
from utils import load_kv_cache, load_model_and_tokenizer
from monkey_patch.utils import enable_optimal_brain_kv
from cache_utils import OBCache

model_name = "meta-llama/Llama-3.1-8B-Instruct"
model, tokenizer = load_model_and_tokenizer(model_name)
enable_optimal_brain_kv(model)
past_key_values = load_kv_cache(
    method = "obc_value_p2",
    num_recent = 16, num_heavy = 48,
)

prompt = "Compose an engaging travel blog post about a recent trip to Hawaii, highlighting cultural experiences and must-see attractions."
model_inputs = tokenizer([prompt], return_tensors="pt")
generated_ids = model.generate(
    **model_inputs,
    max_new_tokens = 64,
    past_key_values = past_key_values,
)
generated_ids = [
    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]
response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
print("generated response:\n", response)
```
