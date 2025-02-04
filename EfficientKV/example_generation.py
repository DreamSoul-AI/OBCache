"""
An example of LLM generation using the kv-cache utilities.
"""

from transformers import AutoTokenizer, AutoModelForCausalLM
from utils_lm.cache_utils import *
from utils_lm.generation_utils import LMGenerator, LMGenerationConfig

ckpt_pth = "Qwen/Qwen2-0.5B-Instruct" # ckpt_pth = "/Desktop/Qwen2-0.5B-Instruct" local ckpt path
model = AutoModelForCausalLM.from_pretrained(ckpt_pth)
tokenizer = AutoTokenizer.from_pretrained(ckpt_pth)
print("model and tokenizer loaded")


prompt = "Give me a short introduction to large language model."
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": prompt}
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) # Required template for Qwen2
print("input text: \n", text)


lm_generator = LMGenerator(model, tokenizer)
gen_config = LMGenerationConfig(max_gen_length=128, min_gen_length=64, # length parameters
                                do_sample=True, temperature=0.7, top_k=20, top_p=0.8) # default qwen2 generation configs

past_key_values = DynamicCache() # specify cache type
# past_key_values = SinkCache(window_length=32, num_sink_tokens=4)

outputs = lm_generator.generate(text, gen_config, past_key_values)
print("generated response: \n", outputs.generated_text)