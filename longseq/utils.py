import torch, rouge, tqdm
import numpy as np

from models.modify_opt_modeling import convert_kvcache_opt_heavy_recent, OPTAttention_Mask

def visualize_h2o(model):
    for name, m in model.named_modules():
        if isinstance(m, OPTAttention_Mask):
            print(f'attention layer: {name}  input_len_history: {m.input_length}, cache_budget_history: {m.cache_budget_records}')