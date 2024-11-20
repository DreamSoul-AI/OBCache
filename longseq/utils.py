import torch
import random
import copy

import numpy as np

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

from utils_real_drop.modify_opt_h2o import enable_opt_h2o
from utils_real_drop.modify_opt_sink import enable_opt_sink


ENABLE_EVICTION_FUNCS = {
    'h2o': enable_opt_h2o,
    'sink': enable_opt_sink,
}


def set_seed(seed):
    random.seed(seed) 
    np.random.seed(seed) 
    torch.manual_seed(seed) 
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load(model_name: str, 
         cache_dir: str, 
         algo: str,
         hh_size: int = None,
         sink_size: int = None,
         recent_size: int = None):
    """
    Load model & tokenizer (with h2o / sink enabled)
    """
    config = AutoConfig.from_pretrained(model_name, cache_dir=cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, cache_dir=cache_dir)
    model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=cache_dir)

    if algo is None: 
        print("Loaded full precision model")
        return model, tokenizer

    if algo not in ENABLE_EVICTION_FUNCS.keys():
        raise ValueError(f'Invalid method: {algo}')
    
    config.hh_size = hh_size
    config.sink_size = sink_size
    config.recent_size = recent_size

    checkpoint = copy.deepcopy(model.state_dict())
    model = ENABLE_EVICTION_FUNCS[algo](model, config)
    model.load_state_dict(checkpoint)

    print(f'---- H2O KV Cache Enabled ----\n[budget size]: heavy = {hh_size} recent = {recent_size+1}' if algo=='h2o' else
          f'---- Sink KV Cache Enabled ----\n[budget size]: sink = {sink_size} recent = {recent_size+1}')

    return model, tokenizer
