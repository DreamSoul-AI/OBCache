import types

from .llama import llama_attention_forward as llama_attention_optimal_brain_cache_w_position_shift 

from transformers.models.llama.modeling_llama import LlamaAttention
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention



def name2hfattention(model_name):
    if 'llama' in model_name.lower():
        return LlamaAttention
    elif 'qwen2' in model_name.lower():
        return Qwen2Attention
    else:
        raise ValueError(f"Unsupported model name: {model_name}")
    
def name2modified_attention_func(model_name):
    if 'llama' in model_name.lower():
        return llama_attention_optimal_brain_cache_w_position_shift
    elif 'qwen2' in model_name.lower():
        return llama_attention_optimal_brain_cache_w_position_shift
    else:
        raise ValueError(f"Unsupported model name: {model_name}")
    
def enable_optimal_brain_kv_w_position_shift(model, model_name):
    for name, module in reversed(model._modules.items()):
        if len(list(module.children())) > 0:
            enable_optimal_brain_kv_w_position_shift(module, model_name)

        if isinstance(module, name2hfattention(model_name)):
            model._modules[name].forward = types.MethodType(
                name2modified_attention_func(model_name), model._modules[name]
            )