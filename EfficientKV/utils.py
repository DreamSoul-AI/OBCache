import random, yaml, json, argparse
import torch
import types

import numpy as np

from transformers import AutoTokenizer, AutoModelForCausalLM

from streaming_attention import *
from utils_lm.cache_utils import *


cache_maps = {
    "sink-cache": SinkCache,
    "h2o-cache": H2OCache,
}

model_path_maps = {
    "llama": "../../../../Models/Llama-2-7b-chat-hf",
    "qwen2": "../../../../Models/Qwen2-0.5B-Instruct",
}


def load_models(model_name, 
                cache_config_path,
                streaming=False):

    # load model
    model = AutoModelForCausalLM.from_pretrained(model_path_maps[model_name], attn_implementation="eager")
    tokenizer = AutoTokenizer.from_pretrained(model_path_maps[model_name])
    
    if streaming:
        replace_attn_fwd(model, model_name)
        print("Position Rolling Enabeled for Streaming Attention")

    # init cache algorithm
    cache_config = read_yaml(cache_config_path)
    cache_type = cache_config["cache_type"]
    cache_params = cache_config["cache_params"]

    if cache_type == "h2o-cache":
        past_key_values = cache_maps[cache_type](model, **cache_params)
    else:
        past_key_values = cache_maps[cache_type](**cache_params)

    return model, tokenizer, past_key_values


def replace_attn_fwd(model, model_name):
    for name, module in reversed(model._modules.items()):
        if len(list(module.children())) > 0:
            replace_attn_fwd(module, model_name)

        if isinstance(module, hf_attention_maps[model_name]):
            model._modules[name].forward = types.MethodType(
                modified_attention_maps[model_name], model._modules[name]
            )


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


def seed_everything(seed):
    random.seed(seed) 
    np.random.seed(seed) 
    torch.manual_seed(seed) 
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False