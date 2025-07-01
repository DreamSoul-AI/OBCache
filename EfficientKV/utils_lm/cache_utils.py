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
import warnings

from transformers.cache_utils import Cache
from transformers.models.llama.modeling_llama import repeat_kv

from .utils import *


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

    def __init__(self, model, score_tracker,
                 window_length: int = 1024, 
                 num_sink_tokens: int = 4, 
                 window_ratio: float = None, 
                 sink_ratio: float = None,
                 streaming: bool = False) -> None:
        super().__init__()
        self.key_cache: List[torch.Tensor] = []
        self.value_cache: List[torch.Tensor] = []

        self.window_length = window_length
        self.num_sink_tokens = num_sink_tokens

        if window_ratio is not None :
            self.window_ratio = window_ratio
        if sink_ratio is not None:
            self.sink_ratio = sink_ratio

        self._seen_tokens = 0  # Used in `generate` to keep tally of how many tokens the cache has seen
        self.streaming = streaming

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
        return_evicted: bool = False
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
            return_evicted (`bool`, `optional`):
                Whether to return the evicted values. Only used for CaMCache.

        Return:
            A tuple containing the updated key and value states.
        """
        num_coming = key_states.shape[-2]
        if layer_idx == 0:
            self._seen_tokens += num_coming

        # [bsz, num_heads, seq_len, head_dim]
        if len(self.key_cache) <= layer_idx:
            ## Empty cache
            if hasattr(self, "window_ratio") and hasattr(self, "sink_ratio"):
                assert self.sink_ratio < self.window_ratio, "Sink ratio should be smaller than window ratio"
                self.window_length = int(num_coming * self.window_ratio)
                self.num_sink_tokens = int(num_coming * self.sink_ratio)

            self.key_cache.append(key_states)
            self.value_cache.append(value_states)

        elif num_coming + self.get_seq_length(layer_idx) <= self.window_length:
            ## Growing cache
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)

        else:
            ## Shifting cache (decoding eviction)
            if not self.streaming: 
                num_coming = 0 # in non-streaming mode, always have seq_len = cache_size + 1

            outputs = self.sink_eviction(self.key_cache, self.value_cache, layer_idx, num_coming, key_states, value_states, return_evicted)
            self.key_cache[layer_idx] = outputs["new_key_cache"]
            self.value_cache[layer_idx] = outputs["new_value_cache"]

            if return_evicted:
                return outputs

        return self.key_cache[layer_idx], self.value_cache[layer_idx]
    

    def sink_eviction(self,
                      key_caches,          # key_states of all layers
                      value_caches,        # value_states of all layers
                      layer_idx,           # layer index
                      num_coming=0,        # when tokens come 1 by 1, this is set to 0, otherwise it is the number of new tokens
                      key_states=None,     # new key states
                      value_states=None,   # new value states
                      return_evicted=False # whether to return the evicted values (used for merging algorithms)
                      ):
        
        key_cache = key_caches[layer_idx]
        value_cache = value_caches[layer_idx]

        # Concatenate sink tokens, shifted & rotated tokens (if needed), and new tokens
        keys_to_keep = key_cache[:, :, -self.window_length + self.num_sink_tokens + num_coming :]
        sink_keys = key_cache[:, :, : self.num_sink_tokens]
        if return_evicted:
            keys_to_evict = key_cache[:, :, self.num_sink_tokens : -self.window_length + self.num_sink_tokens + num_coming]
        key_cache = torch.cat([sink_keys, keys_to_keep, key_states], dim=-2)

        values_to_keep = value_cache[:, :, -self.window_length + self.num_sink_tokens + num_coming :]
        sink_values = value_cache[:, :, : self.num_sink_tokens]
        if return_evicted:
            values_to_evict = value_cache[:, :, self.num_sink_tokens : -self.window_length + self.num_sink_tokens + num_coming]
        value_cache = torch.cat([sink_values, values_to_keep, value_states], dim=-2)

        outputs = {
            "new_key_cache": key_cache,
            "new_value_cache": value_cache,
        }
        if return_evicted:
            if keys_to_evict.size(-2) == 0: # a special case when cache grows to budget_size
                outputs['evicted_key'] = None
                outputs['evicted_value'] = None
                outputs['evicted_score'] = None
            else:
                outputs['evicted_key'] = keys_to_evict
                outputs['evicted_value'] = values_to_evict
                if not hasattr(self, "score_tracker"):
                    raise ValueError("No AttentionScoreTracker found. Please assign it to the SinkCache object.")
                
                full_attn = self.score_tracker.all_attn_scores[layer_idx]
                outputs['evicted_score'] = full_attn[:, self.num_sink_tokens : -self.window_length + self.num_sink_tokens + num_coming]    
                self.score_tracker.all_attn_scores[layer_idx] = torch.cat(
                        [full_attn[:, : self.num_sink_tokens], 
                         full_attn[:, -self.window_length + self.num_sink_tokens + num_coming :]], dim=-1
                    )
        return outputs

    def reset(self):

        self.key_cache.clear()
        self.value_cache.clear()
        self._seen_tokens = 0


class H2OCache(Cache):

    is_sliding = True

    def __init__(self, model,
                 score_tracker: Optional[OBCScoreTracker] = None,
                 window_length: int=1024, 
                 num_heavy_tokens: int=256, 
                 window_ratio: float = None, 
                 heavy_ratio: float = None,
                 streaming: bool = False) -> None:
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
        self.streaming = streaming
        
        if not attn_hook_registered(model):
            register_attn_hooks(model)
        
        if score_tracker is None:
            score_tracker = OBCScoreTracker(p=1, use_hist_attn=True, use_act=False, accumulative=True)
        
        self.score_tracker = score_tracker
        assert self.score_tracker.accumulative and \
                self.score_tracker.use_hist_attn and \
                 (not self.score_tracker.use_act) and \
                    self.score_tracker.p == 1 

        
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
        return_evicted: bool = False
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
            return_evicted (`bool`, `optional`):
                Whether to return the evicted values. Only used for CaMCache.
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

            self.key_cache.append(key_states)
            self.value_cache.append(value_states)

        elif num_coming + self.get_seq_length(layer_idx) <= self.window_length:
            ## Growing cache
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)

        else:
            ## Shifting cache (decoding eviction)
            if not self.streaming: 
                num_coming = 0 # in non-streaming mode, always have seq_len = cache_size + 1

            outputs = self.hh_eviction(
                self.key_cache, self.value_cache, self.score_tracker, layer_idx, num_coming, key_states, value_states, return_evicted
            )
            self.key_cache[layer_idx] = outputs["new_key_cache"]
            self.value_cache[layer_idx] = outputs["new_value_cache"]

            if return_evicted:
                return outputs

        return self.key_cache[layer_idx], self.value_cache[layer_idx]
    

    def hh_eviction(self, 
                    key_caches,          # key_states of all layers
                    value_caches,        # value_states of all layers
                    score_tracker,          # AttentionScoreTracker (accumulative attention scores of all layers)
                    layer_idx,           # layer index
                    num_coming=0,        # when tokens come 1 by 1, this is set to 0, otherwise it is the number of new tokens
                    key_states=None,     # new key states
                    value_states=None,   # new value states
                    return_evicted=False # whether to return the evicted values (used for merging algorithms)
                    ):
        
        key_cache, value_cache = key_caches[layer_idx], value_caches[layer_idx]
         
        keys_to_keep = key_cache[:, :, -self.window_length + self.num_heavy_tokens + num_coming :] 
        values_to_keep = value_cache[:, :, -self.window_length + self.num_heavy_tokens + num_coming :]   # [bsz, num_heads, num_recent_tokens, head_dim] 
        
        keys_to_select = key_cache[:, :, : -self.window_length + self.num_heavy_tokens + num_coming] 
        values_to_select = value_cache[:, :, : -self.window_length + self.num_heavy_tokens + num_coming] # [bsz, num_heads, num_hh + num_coming, head_dim]

        if return_evicted: 
            attn_to_select = score_tracker.all_attn_scores[layer_idx][:, : -self.window_length + self.num_heavy_tokens + num_coming]
        
        hh_mask = score_tracker.update_evict(self.window_length, self.num_heavy_tokens, num_coming, layer_idx)
        hh_mask = hh_mask.to(key_cache.device)

        hh_keys = keys_to_select[:, hh_mask].view(
                keys_to_select.shape[0], keys_to_select.shape[1], self.num_heavy_tokens, keys_to_select.shape[-1]) # [bsz, num_heads, num_heavy_tokens, head_dim]
        hh_values = values_to_select[:, hh_mask].view(
                values_to_select.shape[0], values_to_select.shape[1], self.num_heavy_tokens, values_to_select.shape[-1])
        
        # Concatenate heavy tokens, shifted & rotated tokens (if needed), and new tokens
        key_cache = torch.cat([hh_keys, keys_to_keep, key_states], dim=-2)
        value_cache = torch.cat([hh_values, values_to_keep, value_states], dim=-2)

        outputs = {
            "new_key_cache": key_cache,
            "new_value_cache": value_cache,
        }

        if return_evicted:
            num_evicted = keys_to_select.shape[-2] - self.num_heavy_tokens
            if num_evicted == 0: # a special case when cache grows to budget_size
                outputs['evicted_key'] = None
                outputs['evicted_value'] = None
                outputs['evicted_score'] = None
            else:
                outputs['evicted_key'] = keys_to_select[:, ~hh_mask].view(
                    keys_to_select.shape[0], -1, num_evicted, keys_to_select.shape[-1])
                outputs['evicted_value'] = values_to_select[:, ~hh_mask].view(
                    values_to_select.shape[0], -1, num_evicted, values_to_select.shape[-1])
                outputs['evicted_score'] = attn_to_select[~hh_mask].view(attn_to_select.size(0), -1)

        return outputs
    

    def reset(self):

        self.key_cache.clear()
        self.value_cache.clear()
        self._seen_tokens = 0

        self.score_tracker.reset()
    

class CaMCache(Cache):
    VALID_EVICTION = ["sink", "h2o"]
    def __init__(self, 
                 model, 
                 score_tracker,
                 m: int=32, # number of to-be-merged tokens
                 evict_method: str="sink", 
                 **ekwargs):
        super().__init__()
        assert evict_method in self.VALID_EVICTION, f"Eviction algorithm {evict_method} not in {self.VALID_EVICTION}"

        self.m = m
        register_attn_hooks(model)
        
        self.score_tracker = OBCScoreTracker(p=1, use_hist_attn=True, use_act=False, accumulative=True)
        if evict_method == "sink":
            self.evict_fn = SinkCache(model, **ekwargs)
            self.evict_fn.score_tracker = self.score_tracker
            self.recent_tokens = self.evict_fn.window_length - self.evict_fn.num_sink_tokens

        elif evict_method == "h2o":
            self.evict_fn = H2OCache(model, self.score_tracker, **ekwargs)
            self.evict_fn.score_tracker = self.score_tracker
            self.recent_tokens = self.evict_fn.window_length - self.evict_fn.num_heavy_tokens

        if self.m > self.recent_tokens:
            self.m = self.recent_tokens
            warnings.warn(
                f"Number of tokens to be merged {self.m} is set larger than the number of recent tokens {self.recent_tokens}. It is reset to {self.recent_tokens}.")
    
    def merge_score(self, layer_idx):
        return self.score_tracker.retrieve_score(layer_idx)

    @property
    def key_cache(self):
        return self.evict_fn.key_cache
    
    @property
    def value_cache(self):
        return self.evict_fn.value_cache
    
    @property
    def _seen_tokens(self):
        return self.evict_fn._seen_tokens
    
    @property
    def is_full(self, layer_idx: Optional[int] = 0) -> bool:
        return self.evict_fn.is_full

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        return self.evict_fn.get_seq_length(layer_idx)
    
    def get_max_cache_shape(self) -> Optional[int]:
        """Returns the maximum sequence length of the cache object, in case of H2OCache it is the window length."""
        return self.evict_fn.window_length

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

        outputs = self.evict_fn.update(key_states, value_states, layer_idx, cache_kwargs, return_evicted=True)
        
        if isinstance(outputs, tuple):  # growing/empty cache
            key_states, value_states = outputs
        
        elif isinstance(outputs, dict): # evicting cache
            key_states = outputs.get('new_key_cache')
            value_states = outputs.get('new_value_cache')
            
            evicted_value = outputs.get('evicted_value')
            evicted_score = outputs.get('evicted_score')
            if evicted_value is not None:
                merged_value_states = self.merge_fn(value_states, evicted_value, evicted_score, layer_idx)
                self.evict_fn.value_cache[layer_idx] = merged_value_states

        return self.key_cache[layer_idx], self.value_cache[layer_idx]


    def merge_fn(self, value_states, evicted_value, evicted_score, layer_idx):
        """
        Args:
            value_states(tensor): value cache after eviction [bsz, num_heads, kv_len, head_dim]
            evicted_value(tensor): evicted value states [bsz, num_heads, num_evict, head_dim]
            evicted_score(tensor): evicted attention scores [num_heads, num_evict]
            layer_idx(int): layer index
        """

        if evicted_value.shape[-2] > 1: # CaM only supports merging from 1 evicted token
            # evicted_value = evicted_value[:, :, -1:]
            # evicted_score = evicted_score[:, -1:]
            # no merging during prefilling eviction
            return value_states

        recent_mean = self.merge_score(layer_idx)[:, -self.recent_tokens:].mean(dim=-1, keepdim=True)  # [num_heads, 1]
        merge_prob = evicted_score / recent_mean                                                       # [num_heads, 1]
        # if layer_idx == 0: (when merge_prob > 0.5, merging should perform better than pure eviction)
        #     print("merge_prob: ", merge_prob.tolist(), " > 0.5 ? ", (merge_prob>0.5).tolist(), end = " ")

        M = torch.bernoulli(merge_prob.clamp(min=0, max=1))                                            # [num_heads, 1]
        merge_value = evicted_value.clone() * M[None, :, :, None] / self.m                             # [bsz, num_heads, 1, head_dim]         
        value_states[:, :, -self.recent_tokens: -self.recent_tokens + self.m] += merge_value
        
        return value_states
    

    def reset(self):
        self.evict_fn.reset()
        self.score_tracker.reset()



class OBCache(Cache):

    is_sliding = True

    def __init__(self, model,
                 score_tracker: OBCScoreTracker,
                 window_length: int=1024, 
                 num_heavy_tokens: int=256, 
                 window_ratio: float = None, 
                 heavy_ratio: float = None,
                 streaming: bool = False) -> None:
        
        self.key_cache: List[torch.Tensor] = []
        self.value_cache: List[torch.Tensor] = []        
        self.window_length = window_length
        self.num_heavy_tokens = num_heavy_tokens

        if window_ratio is not None :
            self.window_ratio = window_ratio
        if heavy_ratio is not None:
            self.heavy_ratio = heavy_ratio
    
        self._seen_tokens = 0  # Used in `generate` to keep tally of how many tokens the cache has seen
        self.streaming = streaming
        
        if not attn_hook_registered(model):
            register_attn_hooks(model)
        
        self.score_tracker = score_tracker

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
        return_evicted: bool = False
    ):
        
        num_coming = key_states.shape[-2]
        if layer_idx == 0:
            self._seen_tokens += num_coming
    
        if len(self.key_cache) <= layer_idx:
            ## Empty cache
            if hasattr(self, "window_ratio") and hasattr(self, "heavy_ratio"):
                assert self.heavy_ratio < self.window_ratio, "Heavy ratio should be smaller than window ratio"
                self.window_length = int(num_coming * self.window_ratio)
                self.num_heavy_tokens = int(num_coming * self.heavy_ratio)

            self.key_cache.append(key_states)
            self.value_cache.append(value_states)

        elif num_coming + self.get_seq_length(layer_idx) <= self.window_length:
            ## Growing cache
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)

        else:
            ## Shifting cache (decoding eviction)
            if not self.streaming: 
                num_coming = 0 # in non-streaming mode, always have seq_len = cache_size + 1

            outputs = self.obc_eviction(
                self.key_cache, self.value_cache, self.score_tracker, layer_idx, num_coming, key_states, value_states, return_evicted
            )
            self.key_cache[layer_idx] = outputs["new_key_cache"]
            self.value_cache[layer_idx] = outputs["new_value_cache"]

        # update key/value activation norms
        self.score_tracker.update_act(key_states, value_states, layer_idx)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def obc_eviction(self, 
                     key_caches,          # key_states of all layers
                     value_caches,        # value_states of all layers
                     score_tracker,       # ScoreTracker
                     layer_idx,           # layer index
                     num_coming=0,        # when tokens come 1 by 1, this is set to 0, otherwise it is the number of new tokens
                     key_states=None,     # new key states
                     value_states=None,   # new value states
                     return_evicted=False # whether to return the evicted values (used for merging algorithms)
                     ):
        
        key_cache, value_cache = key_caches[layer_idx], value_caches[layer_idx]

        keys_to_keep = key_cache[:, :, -self.window_length + self.num_heavy_tokens + num_coming :] 
        values_to_keep = value_cache[:, :, -self.window_length + self.num_heavy_tokens + num_coming :]   # [bsz, num_heads, num_recent_tokens, head_dim] 

        keys_to_select = key_cache[:, :, : -self.window_length + self.num_heavy_tokens + num_coming] 
        values_to_select = value_cache[:, :, : -self.window_length + self.num_heavy_tokens + num_coming] # [bsz, num_heads, num_hh + num_coming, head_dim]

        hh_mask = score_tracker.update_evict(self.window_length, self.num_heavy_tokens, num_coming, layer_idx)
        hh_mask = hh_mask.to(key_cache.device)

        hh_keys = keys_to_select[:, hh_mask].view(
                keys_to_select.shape[0], keys_to_select.shape[1], self.num_heavy_tokens, keys_to_select.shape[-1]) # [bsz, num_heads, num_heavy_tokens, head_dim]
        hh_values = values_to_select[:, hh_mask].view(
                values_to_select.shape[0], values_to_select.shape[1], self.num_heavy_tokens, values_to_select.shape[-1])
        
        # Concatenate heavy tokens, shifted & rotated tokens (if needed), and new tokens
        key_cache = torch.cat([hh_keys, keys_to_keep, key_states], dim=-2)
        value_cache = torch.cat([hh_values, values_to_keep, value_states], dim=-2)

        outputs = {
            "new_key_cache": key_cache,
            "new_value_cache": value_cache,
        }

        if return_evicted:
            num_evicted = keys_to_select.shape[-2] - self.num_heavy_tokens
            if num_evicted == 0: # a special case when cache grows to budget_size
                outputs['evicted_key'] = None
                outputs['evicted_value'] = None
                outputs['evicted_score'] = None
            else:
                outputs['evicted_key'] = keys_to_select[:, ~hh_mask].view(
                    keys_to_select.shape[0], -1, num_evicted, keys_to_select.shape[-1])
                outputs['evicted_value'] = values_to_select[:, ~hh_mask].view(
                    values_to_select.shape[0], -1, num_evicted, values_to_select.shape[-1])
        return outputs
    
    def reset(self):

        self.key_cache.clear()
        self.value_cache.clear()
        self._seen_tokens = 0

        self.score_tracker.reset()