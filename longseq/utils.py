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
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load(model_name: str, 
         cache_dir: str, 
         algo: str,
         hh_size: int = None,
         sink_size: int = None,
         recent_size: int = None,
         half_prec: bool = False):
    """
    Load model & tokenizer (with h2o / sink enabled)
    """
    config = AutoConfig.from_pretrained(model_name, cache_dir=cache_dir, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, cache_dir=cache_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=cache_dir, 
                                                 device_map="auto",
                                                 torch_dtype=torch.float16 if half_prec else torch.float32,
                                                 trust_remote_code=True)

    if algo is None: 
        print("Loaded vanilla model with dense attention")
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


def top_k_top_p_filtering(
    logits: torch.Tensor,
    top_k: int = 0,
    top_p: float = 1.0,
    filter_value: float = -float("Inf"),
    min_tokens_to_keep: int = 1,
) -> torch.Tensor:
    """Filter a distribution of logits using top-k and/or nucleus (top-p) filtering
    Args:
        logits: logits distribution shape (batch size, vocabulary size)
        if top_k > 0: keep only top k tokens with highest probability (top-k filtering).
        if top_p < 1.0: keep the top tokens with cumulative probability >= top_p (nucleus filtering).
            Nucleus filtering is described in Holtzman et al. (http://arxiv.org/abs/1904.09751)
        Make sure we keep at least min_tokens_to_keep per batch example in the output
    From: https://gist.github.com/thomwolf/1a5a29f6962089e871b94cbd09daf317
    """
    if top_k > 0:
        top_k = min(max(top_k, min_tokens_to_keep), logits.size(-1))  # Safety check
        # Remove all tokens with a probability less than the last token of the top-k
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = filter_value

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(torch.nn.functional.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability above the threshold (token with 0 are kept)
        sorted_indices_to_remove = cumulative_probs > top_p
        if min_tokens_to_keep > 1:
            # Keep at least min_tokens_to_keep (set to min_tokens_to_keep-1 because we add the first one below)
            sorted_indices_to_remove[..., :min_tokens_to_keep] = 0
        # Shift the indices to the right to keep also the first token above the threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        # scatter sorted tensors to original indexing
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        logits[indices_to_remove] = filter_value
    
    return logits