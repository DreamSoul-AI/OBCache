import types

from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention
from transformers.models.llama.modeling_llama import LlamaAttention

from .llama_attention import (
    llama_attention_forward,
    qwen2_attention_forward
)


def name2hfattention(model_name):
    if 'llama' in model_name.lower():
        return LlamaAttention
    elif 'qwen2' in model_name.lower():
        return Qwen2Attention
    else:
        raise ValueError(f"Unsupported model name: {model_name}")
    
def name2modified_attention_func(model_name):
    if 'llama' in model_name.lower():
        return llama_attention_forward
    elif 'qwen2' in model_name.lower():
        return qwen2_attention_forward
    else:
        raise ValueError(f"Unsupported model name: {model_name}")


def enable_obc_attention(model, 
                         model_name,
                         kv_conf):
    for name, module in reversed(model._modules.items()):
        if len(list(module.children())) > 0:
            enable_obc_attention(module, model_name, kv_conf)

        if isinstance(module, name2hfattention(model_name)):
            model._modules[name].forward = types.MethodType(
                name2modified_attention_func(model_name), model._modules[name]
            )
            model._modules[name].window_ratio = kv_conf['window_ratio']
            model._modules[name].heavy_ratio = kv_conf['heavy_ratio']
            model._modules[name].use_act = kv_conf['use_act']
            model._modules[name].p = kv_conf['p']