import torch, rouge, tqdm, copy
import numpy as np

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from transformers.models.opt.modeling_opt import OPTAttention

from models.modify_opt_modeling import OPTAttention_Mask as FakeHHOPTAttention
from models.modify_opt_modeling_real_drop import OPTAttention_Mask as RealHHOPTAttention


def visualize_h2o(model):
    for name, m in model.named_modules():
        if isinstance(m, FakeHHOPTAttention) or isinstance(m, RealHHOPTAttention):
            print(f'attention layer: {name}  input_len_history: {m.input_length}, cache_budget_history: {m.cache_budget_records}')


def convert_kvcache_opt_heavy_recent(model, config, real_drop):
    """
    Modify OPTAttention to customized attention layers
    """
    for name, module in reversed(model._modules.items()):

        if len(list(module.children())) > 0:
            model._modules[name] = convert_kvcache_opt_heavy_recent(module, config, real_drop)

        m_attn = RealHHOPTAttention if real_drop else FakeHHOPTAttention
        if isinstance(module, OPTAttention):
            model._modules[name] = m_attn(
                embed_dim=module.embed_dim,
                num_heads=config.num_attention_heads,
                heavy = config.heavy,
                recent = config.recent,
                dropout=config.attention_dropout,
                is_decoder=True,
                bias=config.enable_bias,
            )
    return model

def load(model_name: str, 
         cache_dir: str, 
         enable_h2o_cache: bool,
         hh_size: int = None,
         recent_size: int = None,
         heavy_ratio: float = None,
         recent_ratio: float = None,
         real_drop: bool = False):
    """
    Load model & tokenizer (with heavy hitter implemented)
    """
    config = AutoConfig.from_pretrained(model_name, cache_dir=cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, cache_dir=cache_dir)
    model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=cache_dir)

    if enable_h2o_cache:
        print('--Enabling H2O KV cache--')
        config.heavy = hh_size or heavy_ratio
        if hh_size == 0: config.heavy = 0
        if heavy_ratio == 0.: config.heavy = 0.
        config.recent = recent_size or recent_ratio
        print(f'[const budget size]: heavy = {config.heavy} recent = {config.recent}' if isinstance(config.heavy, int) else
              f'[dynamic budget ratio]: heavy = {100*config.heavy}% recent = {100*config.recent}%')
        checkpoint = copy.deepcopy(model.state_dict())
        model = convert_kvcache_opt_heavy_recent(model, config, real_drop)
        model.load_state_dict(checkpoint)

    return model, tokenizer