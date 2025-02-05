import random, yaml, json, argparse

import torch

import numpy as np


from transformers import AutoTokenizer, AutoModelForCausalLM
from utils_lm.cache_utils import *

cache_maps = {
    "dynamic-cache": DynamicCache,
    "sliding-window-cache": SlidingWindowCache,
    "sink-cache": SinkCache,
    "h2o-cache": H2OCache,
}


def seed_everything(seed):
    random.seed(seed) 
    np.random.seed(seed) 
    torch.manual_seed(seed) 
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_models(model_name, cache_config_path):
    # TODO: add half-precision loading, etc.
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    cache_config = read_yaml(cache_config_path)
    cache_type = cache_config["cache_type"]
    cache_params = cache_config["cache_params"]
    
    if cache_type not in cache_maps:
        raise ValueError(f"Cache type {cache_type} not supported")

    if cache_type == "h2o-cache":
        past_key_values = cache_maps[cache_type](model, **cache_params)
    else:
        past_key_values = cache_maps[cache_type](**cache_params)
    
    print(f"Cache type: {cache_type} loaded with params: \n{cache_params}")
    return model, tokenizer, past_key_values


def dict2namespace(config):
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict):
            new_value = dict2namespace(value)
        else:
            new_value = value
        setattr(namespace, key, new_value)
    return namespace

def namespace2dict(config):
    return vars(config)

def read_yaml(pth):
    with open(pth, 'r') as f:
        config = yaml.safe_load(f)
    return config