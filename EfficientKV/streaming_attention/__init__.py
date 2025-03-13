"""
This module is used to rolling Positional Embedding orders in Huggingface's attention implementations.
This is useful in streaming to extend infinite context generation
"""

from .llama_attention import llama_attention_forward, qwen2_attention_forward


from transformers.models.llama.modeling_llama import LlamaAttention
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention


hf_attention_maps = {
    "llama": LlamaAttention,
    "qwen2": Qwen2Attention,
}

modified_attention_maps = {
    "llama": llama_attention_forward,
    "qwen2": qwen2_attention_forward,
}