"""
Inherited from Cache class in github.com/huggingface/transformers/blob/main/src/transformers/cache_utils.py
Requires transformers==4.47.0
Newly implemented cache functionality: 
    - SinkCache (re-implemented)
    - H2OCache (special case of OBCache)
    - CaMCache
    - OBCache (our method)
"""

import torch
import warnings
from typing import Any, Dict, List, Optional, Tuple
from transformers.cache_utils import Cache

from .utils import *


class SinkCache(Cache):
    def __init__(self, model=None, score_tracker=None,
                 num_recent_tokens: int = 1024, 
                 num_sink_tokens: int = 4, 
                 recent_ratio: float = None, 
                 sink_ratio: float = None) -> None:
        super().__init__()
        self.key_cache: List[torch.Tensor] = []
        self.value_cache: List[torch.Tensor] = []

        self.num_recent_tokens = num_recent_tokens
        self.num_sink_tokens = num_sink_tokens

        if recent_ratio is not None:
            self.recent_ratio = recent_ratio
        if sink_ratio is not None:
            self.sink_ratio = sink_ratio

        self._seen_tokens = 0  # Used in `generate` to keep tally of how many tokens the cache has seen

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Returns the sequence length of the cached states. A layer index can be optionally passed."""
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2]

    def get_max_cache_shape(self) -> Optional[int]:
        """Returns the maximum sequence length of the cache object, in case of H2OCache it is the window length."""
        return self.num_recent_tokens + self.num_sink_tokens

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

        if len(self.key_cache) <= layer_idx:
            ## Empty cache
            if hasattr(self, "recent_ratio") and hasattr(self, "sink_ratio"):
                assert self.sink_ratio <= self.recent_ratio, "Sink ratio should be smaller than recent ratio"
                self.num_recent_tokens = int(num_coming * self.recent_ratio)
                self.num_sink_tokens = int(num_coming * self.sink_ratio)

            self.key_cache.append(key_states)
            self.value_cache.append(value_states)
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)

        return self.key_cache[layer_idx], self.value_cache[layer_idx]
    
    def evict(self, num_coming=0):
        """ KV Cache Pruning 
        Args: 
            num_coming (int): Number of tokens coming in the next step.
        """
        seq_len = self.get_seq_length()
        if seq_len + num_coming <= self.get_max_cache_shape():
            return
        
        recent_cutoff = seq_len - self.num_recent_tokens + num_coming
        for layer_idx in range(len(self.key_cache)):
            k = self.key_cache[layer_idx]
            v = self.value_cache[layer_idx]

            self.key_cache[layer_idx] = torch.cat(
                [
                    k[:, :, :self.num_sink_tokens], 
                    k[:, :, recent_cutoff:]
                ], dim=-2
            )
            self.value_cache[layer_idx] = torch.cat(
                [
                    v[:, :, :self.num_sink_tokens], 
                    v[:, :, recent_cutoff:]
                ], dim=-2
            )

    def reset(self):
        self.key_cache.clear()
        self.value_cache.clear()
        self._seen_tokens = 0

    def __repr__(self):
        return f"SinkCache: num_recent_tokens={self.num_recent_tokens}, num_sink_tokens={self.num_sink_tokens}, " \
               f"recent_ratio={getattr(self, 'recent_ratio', None)}, sink_ratio={getattr(self, 'sink_ratio', None)}"



class OBCache(Cache):
    def __init__(self, 
                 score_tracker: OBCScoreTracker,
                 num_recent_tokens: int=1024, 
                 num_heavy_tokens: int=256, 
                 recent_ratio: float = None, 
                 heavy_ratio: float = None) -> None:
        
        self.key_cache: List[torch.Tensor] = []
        self.value_cache: List[torch.Tensor] = []   

        self.num_recent_tokens = num_recent_tokens
        self.num_heavy_tokens = num_heavy_tokens

        if recent_ratio is not None :
            self.recent_ratio = recent_ratio
        if heavy_ratio is not None:
            self.heavy_ratio = heavy_ratio
    
        self._seen_tokens = 0  # Used in `generate` to keep tally of how many tokens the cache has seen
        self.score_tracker = score_tracker

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Returns the sequence length of the cached states. A layer index can be optionally passed."""
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2]

    def get_max_cache_shape(self) -> Optional[int]:
        """Returns the maximum sequence length of the cache object, in case of H2OCache it is the window length."""
        return self.num_recent_tokens + self.num_heavy_tokens
    
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None
    ):  
        """ Cache update method called in hf's attention forward """ 

        num_coming = key_states.shape[-2]
        if layer_idx == 0:
            self._seen_tokens += num_coming

        if len(self.key_cache) <= layer_idx:
            ## Empty cache
            if hasattr(self, "recent_ratio") and hasattr(self, "heavy_ratio"):
                self.num_recent_tokens = int(num_coming * self.recent_ratio)
                self.num_heavy_tokens = int(num_coming * self.heavy_ratio)

            self.key_cache.append(key_states)
            self.value_cache.append(value_states)
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)

        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def evict(self, layer_idx, num_coming=0):
        """ KV Cache Pruning 
        Args: 
            num_coming (int): Number of tokens coming in the next step.
        """
        seq_len = self.get_seq_length(layer_idx)
        if seq_len + num_coming <= self.get_max_cache_shape():
            return
        
        recent_cutoff = seq_len - self.num_recent_tokens + num_coming
        
        k = self.key_cache[layer_idx]
        v = self.value_cache[layer_idx]

        keys_keep   = k[:, :, recent_cutoff:]     
        values_keep = v[:, :, recent_cutoff:]

        keys_sel   = k[:, :, :recent_cutoff]
        values_sel = v[:, :, :recent_cutoff]

        hh_mask = self.score_tracker.evict(
            self.num_recent_tokens,
            self.num_heavy_tokens,
            num_coming,
            layer_idx
        ).to(k.device)

        hh_keys   = keys_sel[hh_mask].view(
                        k.size(0), k.size(1), self.num_heavy_tokens, k.size(-1))
        hh_values = values_sel[hh_mask].view(
                        v.size(0), v.size(1), self.num_heavy_tokens, v.size(-1))
        
        self.key_cache[layer_idx] = torch.cat(
            [hh_keys, keys_keep], dim=-2
        )
        self.value_cache[layer_idx] = torch.cat(
            [hh_values, values_keep], dim=-2
        )
    
    def reset(self):
        self.key_cache.clear()
        self.value_cache.clear()
        self._seen_tokens = 0

        self.score_tracker.reset()
    
    def __repr__(self):
        return f"OBCache: num_recent_tokens={self.num_recent_tokens}, num_heavy_tokens={self.num_heavy_tokens}, " \
               f"recent_ratio={getattr(self, 'recent_ratio', None)}, heavy_ratio={getattr(self, 'heavy_ratio', None)}, " \
               f"use_v_score={self.score_tracker.use_v_score}, use_k_score={self.score_tracker.use_k_score}, " \
               f"p={self.score_tracker.p}, use_act={self.score_tracker.use_act}, "


# class OBCacheMerge(OBCache):
#     def __init__(self, 
#                  model, 
#                  score_tracker, 
#                  num_recent_tokens = 1024, 
#                  num_heavy_tokens = 256, 
#                  recent_ratio = None, 
#                  heavy_ratio = None):
#         super().__init__(model, score_tracker, num_recent_tokens, num_heavy_tokens, recent_ratio, heavy_ratio)


#     def evict(self, num_coming=0):
#         """ KV Cache Pruning with OBS merging
#         Args: 
#             num_coming (int): Number of tokens coming in the next step.
#         """
#         seq_len = self.get_seq_length()
#         if seq_len + num_coming <= self.get_max_cache_shape():
#             return
        
#         recent_cutoff = seq_len - self.num_recent_tokens + num_coming
#         for layer_idx in reversed(range(len(self.key_cache))):
#             k = self.key_cache[layer_idx]
#             v = self.value_cache[layer_idx]
            
#             keys_keep   = k[:, :, recent_cutoff:]     
#             values_keep = v[:, :, recent_cutoff:]

#             keys_sel   = k[:, :, :recent_cutoff]
#             values_sel = v[:, :, :recent_cutoff]

#             hh_mask, score, inv_H = self.score_tracker.update_evict(
#                 recent_cutoff,
#                 self.num_heavy_tokens,
#                 layer_idx
#             )
            
#             hh_mask = hh_mask.to(k.device)
#             score = score.to(k.device)
#             inv_H = inv_H.to(k.device)
#             # values_sel = self._merge(score, inv_H, hh_mask, values_sel)

#             hh_keys   = keys_sel[:, hh_mask].view(
#                             k.size(0), k.size(1), self.num_heavy_tokens, k.size(-1))
#             hh_values = values_sel[:, hh_mask].view(
#                             values_sel.size(0), values_sel.size(1), self.num_heavy_tokens, values_sel.size(-1))

#             self.key_cache[layer_idx] = torch.cat(
#                 [hh_keys, keys_keep], dim=-2
#             )
#             self.value_cache[layer_idx] = torch.cat(
#                 [hh_values, values_keep], dim=-2
#             )
            
#     def _merge(self, score, inv_H, hh_mask, values_sel):
#         """
#         Args:
#             score (tensor): [(A^TA)^{-1}]_{ii} * |V_i|_2 [num_heads, recent_cutoff]
#             inv_H (tensor): [(A^TA)^{-1}] [num_heads, recent_cutoff, recent_cutoff]
#             hh_mask (tensor): heavy token mask [num_heads, recent_cutoff]
#             values_sel (tensor): value states to select before eviction [bsz, num_heads, recent_cutoff, head_dim]
#         """
#         evicted_value = values_sel[:, ~hh_mask].view(
#             values_sel.size(0), values_sel.size(1), -1, values_sel.size(-1)
#         ) # [bsz, num_heads, num_evict, head_dim]
#         num_evict = evicted_value.size(-2)
#         if num_evict > 1:
#             return values_sel

#         evicted_idx = (~hh_mask).nonzero(as_tuple=False).view(values_sel.size(1), num_evict, 2)[:, :, 1] # [num_heads, num_evict]
#         merge_values = inv_H.gather(dim=2, index=evicted_idx.unsqueeze(1).expand(
#             inv_H.size(0), inv_H.size(1), evicted_idx.size(-1))
#             ) # [num_heads, kv_len, num_evict]

#         merge_values /= torch.diagonal(inv_H, dim1=-2, dim2=-1).unsqueeze(-1)  # [num_heads, kv_len, num_evict]

#         evicted_value = evicted_value[:, :, 0] # [bsz, num_heads, head_dim]
#         merge_values = merge_values[:, :, 0]   # [num_heads, kv_len]

#         merge_values = evicted_value.unsqueeze(-2) * merge_values.unsqueeze(0).unsqueeze(-1) # [bsz, num_heads, kv_len, head_dim]

#         values_sel -= merge_values
#         return values_sel

#     def __repr__(self):
#         return f"OBCacheMerge: num_recent_tokens={self.num_recent_tokens}, num_heavy_tokens={self.num_heavy_tokens}, " \
#                f"recent_ratio={getattr(self, 'recent_ratio', None)}, heavy_ratio={getattr(self, 'heavy_ratio', None)}, " \
#                f"use_act={self.score_tracker.use_act}, p={self.score_tracker.p}"


class CaMCache(Cache):
    ## Currently DEPRECATED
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