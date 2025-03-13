"""
Most copied from github.com/huggingface/transformers/blob/main/src/transformers/cache_utils.py
Require transformers==4.47.0
Newly implemented cache functionality: 
    - SinkCache (re-implemented)
    - H2OCache
    - CaMCache
"""

from typing import Any, Dict, List, Optional, Tuple

import torch

from transformers.cache_utils import Cache

from transformers.models.llama.modeling_llama import repeat_kv


class SinkCache(Cache):
    """
    A cache that as described in the [Attention Sinks paper](https://arxiv.org/abs/2309.17453). It allows the model to
    generate beyond the length of its context window, without losing fluency in the conversation. As it discards past
    tokens, the model will lose the ability to generate tokens that depend on the context that was discarded.

    It stores the Key and Value states as a list of tensors, one for each layer. The expected shape for each tensor is
    `[batch_size, num_heads, seq_len, head_dim]`.

    Parameters:
        window_length (`int`):
            The length of the context window.
        num_sink_tokens (`int`):
            The number of sink tokens. See the original paper for more information.

    Example:

        ```python
        >>> from transformers import AutoTokenizer, AutoModelForCausalLM, SinkCache

        >>> model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
        >>> tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B-Instruct")

        >>> inputs = tokenizer(text="My name is Qwen2", return_tensors="pt")

        >>> # Prepare a cache class and pass it to model's forward
        >>> past_key_values = SinkCache(window_length=256, num_sink_tokens=4)
        >>> outputs = model(**inputs, past_key_values=past_key_values, use_cache=True)
        >>> outputs.past_key_values # access cache filled with key/values from generation
        SinkCache()
        ```
    """

    is_sliding = True

    def __init__(self, window_length: int, num_sink_tokens: int) -> None:
        super().__init__()
        self.key_cache: List[torch.Tensor] = []
        self.value_cache: List[torch.Tensor] = []

        self.window_length = window_length
        self.num_sink_tokens = num_sink_tokens

        self._seen_tokens = 0  # Used in `generate` to keep tally of how many tokens the cache has seen


    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Returns the sequence length of the cached states. A layer index can be optionally passed."""
        # TODO: deprecate this function in favor of `cache_position`
        # Workaround to make 'key_states.shape[-2] + past_key_value.get_seq_length(self.layer_idx)' <= window_length
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2]


    def get_max_cache_shape(self) -> Optional[int]:
        """Returns the maximum sequence length of the cache object, in case of SinkCache it is the window length."""
        return self.window_length
    

    @property
    def is_full(self, layer_idx: Optional[int] = 0) -> bool:
        return self.get_seq_length(layer_idx) >= self.window_length


    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Updates the cache with the new `key_states` and `value_states` for the layer `layer_idx`.

        Parameters:
            key_states (`torch.Tensor`):
                The new key states to cache.
            value_states (`torch.Tensor`):
                The new value states to cache.
            layer_idx (`int`):
                The index of the layer to cache the states for.
            cache_kwargs (`Dict[str, Any]`, `optional`):
                Additional arguments for the cache subclass.

        Return:
            A tuple containing the updated key and value states.
        """
        num_coming = key_states.shape[-2]
        if layer_idx == 0:
            self._seen_tokens += num_coming

        # [bsz, num_heads, seq_len, head_dim]
        if len(self.key_cache) <= layer_idx:
            ## Empty cache
            if num_coming > self.window_length: # prefilling eviction
                key_states = torch.cat([
                    key_states[:, :, : self.num_sink_tokens],
                    key_states[:, :, -self.window_length + self.num_sink_tokens :]
                ], dim=-2)
                value_states = torch.cat([
                    value_states[:, :, : self.num_sink_tokens],
                    value_states[:, :, -self.window_length + self.num_sink_tokens :]
                ], dim=-2)

            self.key_cache.append(key_states)
            self.value_cache.append(value_states)

        elif num_coming + self.get_seq_length(layer_idx) <= self.window_length:
            ## Growing cache
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)

        else:
            ## Shifting cache (decoding eviction)

            # Concatenate sink tokens, shifted & rotated tokens (if needed), and new tokens
            keys_to_keep = self.key_cache[layer_idx][
                :, :, -self.window_length + self.num_sink_tokens + num_coming :
            ]
            sink_keys = self.key_cache[layer_idx][:, :, : self.num_sink_tokens]
            self.key_cache[layer_idx] = torch.cat([sink_keys, keys_to_keep, key_states], dim=-2)
            
            values_to_keep = self.value_cache[layer_idx][
                :, :, -self.window_length + self.num_sink_tokens + num_coming :
            ]
            sink_values = self.value_cache[layer_idx][:, :, : self.num_sink_tokens]
            self.value_cache[layer_idx] = torch.cat([sink_values, values_to_keep, value_states], dim=-2)

        return self.key_cache[layer_idx], self.value_cache[layer_idx]
    

    def reset(self):
        del self.key_cache
        del self.value_cache
        
        self.key_cache = []
        self.value_cache = []
        self._seen_tokens = 0



class H2OCache(Cache):

    is_sliding = True

    def __init__(self, model,
                 window_length: int=1024, 
                 num_heavy_tokens: int=256, 
                 window_ratio: float = None, 
                 heavy_ratio: float = None) -> None:
        super().__init__()
        self.key_cache: List[torch.Tensor] = []
        self.value_cache: List[torch.Tensor] = []        
        self.window_length = window_length
        self.num_heavy_tokens = num_heavy_tokens

        if window_ratio is not None :
            self.window_ratio = window_ratio
        if heavy_ratio is not None:
            self.heavy_ratio = heavy_ratio
    
        self._seen_tokens = 0  # Used in `generate` to keep tally of how many tokens the cache has seen
        
        self._register_attn_hooks(model)
        self.attn_score: List[torch.Tensor] = [] # attention score for heavy hitter selection


    def _register_attn_hooks(self, model):

        tf_layers = model.get_decoder().layers
        for layer_idx, layer in enumerate(tf_layers):
            if hasattr(layer, "self_attn"):
                layer.self_attn.register_forward_hook(accumulate_attn_forward_hook, with_kwargs=True)
            else:
                raise ValueError("Model may have a different name for attention layers")
        print("[H2O cache enabled] forward hooks registered for accumulating attention scores")

        
    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Returns the sequence length of the cached states. A layer index can be optionally passed."""
        # TODO: deprecate this function in favor of `cache_position`
        # Workaround to make 'key_states.shape[-2] + past_key_value.get_seq_length(self.layer_idx)' <= window_length
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2]


    def get_max_cache_shape(self) -> Optional[int]:
        """Returns the maximum sequence length of the cache object, in case of H2OCache it is the window length."""
        return self.window_length
    

    @property
    def is_full(self, layer_idx: Optional[int] = 0) -> bool:
        return self.get_seq_length(layer_idx) >= self.window_length


    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Updates the cache with the new `key_states` and `value_states` for the layer `layer_idx`.

        Parameters:
            key_states (`torch.Tensor`):
                The new key states to cache. Tensor of shape [bsz, num_heads, seq_len, head_dim]
            value_states (`torch.Tensor`):
                The new value states to cache. Tensor of shape [bsz, num_heads, seq_len, head_dim]
            layer_idx (`int`):
                The index of the layer to cache the states for.
            cache_kwargs (`Dict[str, Any]`, `optional`):
                Additional arguments for the cache subclass.

        Return:
            A tuple containing the updated key and value states.
        """
        num_coming = key_states.shape[-2]
        if layer_idx == 0:
            self._seen_tokens += num_coming
    
        if len(self.key_cache) <= layer_idx:
            ## Empty cache
            if hasattr(self, "window_ratio") and hasattr(self, "heavy_ratio"):
                assert self.heavy_ratio < self.window_ratio, "Heavy ratio should be smaller than window ratio"
                self.window_length = int(num_coming * self.window_ratio)
                self.num_heavy_tokens = int(num_coming * self.heavy_ratio)

            if num_coming > self.window_length: # prefilling eviction
                # NOTE: need to perform prefilling eviction here
                # however, since hf's Cache.update() is called before attention computation
                # we simply evict tokens in the next step
                pass

            self.key_cache.append(key_states)
            self.value_cache.append(value_states)

        elif num_coming + self.get_seq_length(layer_idx) <= self.window_length:
            ## Growing cache
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)

        else:
            ## Shifting cache (decoding eviction)
            self.key_cache[layer_idx], self.value_cache[layer_idx], self.attn_score[layer_idx] = self.hh_eviction(
                self.key_cache[layer_idx], self.value_cache[layer_idx], self.attn_score[layer_idx], 
                num_coming, key_states, value_states,
            )

        return self.key_cache[layer_idx], self.value_cache[layer_idx]
    

    def hh_eviction(self, key_cache, value_cache, attn_score, num_coming = 0, key_states = None, value_states = None):
        keys_to_keep = key_cache[:, :, -self.window_length + self.num_heavy_tokens + num_coming :] 
        values_to_keep = value_cache[:, :, -self.window_length + self.num_heavy_tokens + num_coming :]  # [bsz, num_heads, num_recent_tokens, head_dim] 
        
        # Select heavy hitter tokens
        keys_to_select = key_cache[:, :, : -self.window_length + self.num_heavy_tokens + num_coming] 
        values_to_select = value_cache[:, :, : -self.window_length + self.num_heavy_tokens + num_coming] # [bsz, num_heads, num_hh + num_coming, head_dim]

        score_to_select = attn_score[:, : -self.window_length + self.num_heavy_tokens + num_coming]    # [num_heads, num_hh + num_coming]
        _, keep_topk_idx = torch.topk(score_to_select, self.num_heavy_tokens, dim=-1)
        keep_topk_idx = keep_topk_idx.sort().values
        hh_mask = torch.zeros(score_to_select.shape, dtype=torch.bool).to(key_cache.device).scatter(
            -1, keep_topk_idx, 1
        )

        hh_keys = keys_to_select[:, hh_mask].view(
                keys_to_select.shape[0], -1, self.num_heavy_tokens, keys_to_select.shape[-1]) # [bsz, num_heads, num_heavy_tokens, head_dim]
        hh_values = values_to_select[:, hh_mask].view(
                values_to_select.shape[0], -1, self.num_heavy_tokens, values_to_select.shape[-1])
        
        # Concatenate heavy tokens, shifted & rotated tokens (if needed), and new tokens
        if num_coming > 0:
            key_cache = torch.cat([hh_keys, keys_to_keep, key_states], dim=-2)
            value_cache = torch.cat([hh_values, values_to_keep, value_states], dim=-2)
        else:
            key_cache = torch.cat([hh_keys, keys_to_keep], dim=-2)
            value_cache = torch.cat([hh_values, values_to_keep], dim=-2)

        # Prune attn_score for evicted tokens
        score_to_keep = attn_score[:, -self.window_length + self.num_heavy_tokens + num_coming :]
        score_to_select = attn_score[:, : -self.window_length + self.num_heavy_tokens + num_coming]
        hh_score = score_to_select[hh_mask]
        hh_score = hh_score.view(-1, self.num_heavy_tokens)
        attn_score = torch.cat([hh_score, score_to_keep], dim=-1)

        return key_cache, value_cache, attn_score
    

    def reset(self):
        del self.key_cache
        del self.value_cache
        del self.attn_score

        self.key_cache = []
        self.value_cache = []
        self._seen_tokens = 0

        self.attn_score = []
    

def accumulate_attn_forward_hook(module, args, kwargs, outputs):
    
    past_key_value = kwargs.get("past_key_value")         # past_key_values: H2OCache()
    attn_output, attn_weights, _ = outputs                # attn_weights: [bsz, num_heads, q_len, kv_len]
   
    num_new_tokens = attn_weights.shape[2]

    if len(past_key_value.attn_score) <= module.layer_idx:
        # initialize attn score
        attn_weights = attn_weights.sum(0).sum(1) # [num_heads, kv_len]
        kv_len = attn_weights.size(1)
        if hasattr(module, "num_key_value_groups"): # models with GQA
            attn_weights = attn_weights.view(-1, module.num_key_value_groups, kv_len).sum(1)
            # attn_weights: [num_key_value_heads, kv_len]
        
        past_key_value.attn_score.append(attn_weights)

    else:
        # accumulate previous attn scores
        attn_weights = attn_weights.sum(0).sum(1) # [num_heads, kv_len]
        kv_len = attn_weights.size(1)
        if hasattr(module, "num_key_value_groups"): # models with GQA
            attn_weights = attn_weights.view(-1, module.num_key_value_groups, kv_len).sum(1)
            # attn_weights: [num_key_value_heads, kv_len]

        attn_weights[:, :-num_new_tokens] += past_key_value.attn_score[module.layer_idx]
        past_key_value.attn_score[module.layer_idx] = attn_weights
    
    return


# class CaMCache(Cache):


