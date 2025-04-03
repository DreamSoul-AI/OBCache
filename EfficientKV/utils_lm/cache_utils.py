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

from .utils import register_attn_hooks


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

    def __init__(self, window_length: int, num_sink_tokens: int, streaming: bool = False) -> None:
        super().__init__()
        self.key_cache: List[torch.Tensor] = []
        self.value_cache: List[torch.Tensor] = []

        self.window_length = window_length
        self.num_sink_tokens = num_sink_tokens

        self._seen_tokens = 0  # Used in `generate` to keep tally of how many tokens the cache has seen
        self.streaming = streaming

        self.evict_indices: List[torch.LongTensor] = [] # record the indices of evicted tokens (only when streaming=False)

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

            # Concatenate sink tokens, shifted & rotated tokens (if needed), and new tokens
            keys_to_keep = self.key_cache[layer_idx][
                :, :, -self.window_length + self.num_sink_tokens + num_coming :
            ]
            sink_keys = self.key_cache[layer_idx][:, :, : self.num_sink_tokens]
            num_eviction = self.key_cache[layer_idx].shape[-2] - (keys_to_keep.size(-2) + self.num_sink_tokens)
            self.key_cache[layer_idx] = torch.cat([sink_keys, keys_to_keep, key_states], dim=-2)
            
            values_to_keep = self.value_cache[layer_idx][
                :, :, -self.window_length + self.num_sink_tokens + num_coming :
            ]
            sink_values = self.value_cache[layer_idx][:, :, : self.num_sink_tokens]
            self.value_cache[layer_idx] = torch.cat([sink_values, values_to_keep, value_states], dim=-2)

            # record the indices of evicted tokens
            evict_idx = torch.arange(self.num_sink_tokens, self.num_sink_tokens+num_eviction).repeat(
                                     key_states.size(1), 1) # [num_heads, num_eviction]
            if len(self.evict_indices) <= layer_idx:
                self.evict_indices.append(evict_idx)
            else:
                self.evict_indices[layer_idx] = torch.cat(
                    [self.evict_indices[layer_idx], evict_idx], dim=-1
                )

        return self.key_cache[layer_idx], self.value_cache[layer_idx]
    

    def reset(self):
        del self.key_cache
        del self.value_cache
        
        self.key_cache = []
        self.value_cache = []
        self.evict_indices = []
        self._seen_tokens = 0


class H2OCache(Cache):

    is_sliding = True

    def __init__(self, model,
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
        self.evict_indices: List[torch.LongTensor] = [] # record the indices of evicted tokens, each of shape [num_heads, sum_num_evicted]
        
        register_attn_hooks(model)
        self.acc_attn_score: List[torch.Tensor] = [] # accumulative attention score for heavy hitter selection

        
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

            self.key_cache[layer_idx], self.value_cache[layer_idx], self.acc_attn_score[layer_idx] = self.hh_eviction(
                self.key_cache, self.value_cache, self.acc_attn_score, layer_idx, 
                num_coming, key_states, value_states
            )

        return self.key_cache[layer_idx], self.value_cache[layer_idx]
    

    def hh_eviction(self, key_caches, value_caches, acc_attn_scores, layer_idx, num_coming=0, key_states=None, value_states=None):
        key_cache = key_caches[layer_idx]
        value_cache = value_caches[layer_idx]
        acc_attn_score = acc_attn_scores[layer_idx]

        keys_to_keep = key_cache[:, :, -self.window_length + self.num_heavy_tokens + num_coming :] 
        values_to_keep = value_cache[:, :, -self.window_length + self.num_heavy_tokens + num_coming :]   # [bsz, num_heads, num_recent_tokens, head_dim] 
        
        # Select heavy hitter tokens
        keys_to_select = key_cache[:, :, : -self.window_length + self.num_heavy_tokens + num_coming] 
        values_to_select = value_cache[:, :, : -self.window_length + self.num_heavy_tokens + num_coming] # [bsz, num_heads, num_hh + num_coming, head_dim]

        score_to_select = acc_attn_score[:, : -self.window_length + self.num_heavy_tokens + num_coming]  # [num_heads, num_hh + num_coming]
        _, keep_topk_idx = torch.topk(score_to_select, self.num_heavy_tokens, dim=-1)
        keep_topk_idx = keep_topk_idx.sort().values
        hh_mask = torch.zeros(score_to_select.shape, dtype=torch.bool).to(key_cache.device).scatter(
            -1, keep_topk_idx, 1
        )

        # record the indices of evicted tokens
        num_eviction = score_to_select.size(-1) - self.num_heavy_tokens
        _, evict_idx = (~hh_mask).int().topk(k=num_eviction, dim=-1) # [num_heads, num_eviction]
        if len(self.evict_indices) <= layer_idx:
            self.evict_indices.append(evict_idx)
        else:
            self.evict_indices[layer_idx] = torch.cat(
                [self.evict_indices[layer_idx], evict_idx], dim=-1
            )

        hh_keys = keys_to_select[:, hh_mask].view(
                keys_to_select.shape[0], -1, self.num_heavy_tokens, keys_to_select.shape[-1]) # [bsz, num_heads, num_heavy_tokens, head_dim]
        hh_values = values_to_select[:, hh_mask].view(
                values_to_select.shape[0], -1, self.num_heavy_tokens, values_to_select.shape[-1])
        
        # Concatenate heavy tokens, shifted & rotated tokens (if needed), and new tokens
        key_cache = torch.cat([hh_keys, keys_to_keep, key_states], dim=-2)
        value_cache = torch.cat([hh_values, values_to_keep, value_states], dim=-2)

        # Prune acc_attn_score for evicted tokens
        score_to_keep = acc_attn_score[:, -self.window_length + self.num_heavy_tokens + num_coming :]
        score_to_select = acc_attn_score[:, : -self.window_length + self.num_heavy_tokens + num_coming]
        hh_score = score_to_select[hh_mask]
        hh_score = hh_score.view(-1, self.num_heavy_tokens)
        acc_attn_score = torch.cat([hh_score, score_to_keep], dim=-1)

        return key_cache, value_cache, acc_attn_score
    

    def reset(self):
        del self.key_cache
        del self.value_cache
        del self.acc_attn_score

        self.key_cache = []
        self.value_cache = []
        self._seen_tokens = 0
        self.evict_indices = []

        self.acc_attn_score = []
    




# class CaMCache(Cache):
#     def __init__(self, evict_method="sink", **ekwargs):
#         super().__init__()

#         self.m = 32 # number of to-be-merged tokens

        
#         if evict_method == "sink":
#             self.evict_fn = SinkCache(window_length=, num_sink_tokens=,)

#         elif evict_method == "h2o":
#             self.evict_fn = H2OCache(model, window_length=, num_heavy_tokens=, window_ratio=, heavy_ratio=)

#         else:
#             raise ValueError(f"Eviction method {evict_method} not in ['sink', 'h2o']")

#     def merge_fn(self, value_states, attn_score,):


#         return value_states

    
#     def update(
#         self,
#         key_states: torch.Tensor,
#         value_states: torch.Tensor,
#         layer_idx: int,
#         cache_kwargs: Optional[Dict[str, Any]] = None,
#     ) -> Tuple[torch.Tensor, torch.Tensor]:
#         """
#         Updates the cache with the new `key_states` and `value_states` for the layer `layer_idx`.

#         Parameters:
#             key_states (`torch.Tensor`):
#                 The new key states to cache. Tensor of shape [bsz, num_heads, seq_len, head_dim]
#             value_states (`torch.Tensor`):
#                 The new value states to cache. Tensor of shape [bsz, num_heads, seq_len, head_dim]
#             layer_idx (`int`):
#                 The index of the layer to cache the states for.
#             cache_kwargs (`Dict[str, Any]`, `optional`):
#                 Additional arguments for the cache subclass.

#         Return:
#             A tuple containing the updated key and value states.
#         """

#         # eviction
#         key_states, value_states = self.evict_fn.update(key_states, value_states, layer_idx, cache_kwargs)

#         # merge
#         if self.evict_fn.evict_indices[layer_idx]: # during decoding
#             evict_idx = self.evict_fn.evict_indices[layer_idx][-1]



#     def local_cam_mask(value_states,attn_score,start_budget,recent_budget):
#         merge_budget = 32
#         #(1,nhead,k-token-1)
#         token_index=attn_score.shape[-1] # seq_len
#         attn_score = attn_score.squeeze(0).squeeze(1)
#         mean_attn=torch.mean(attn_score[:,token_index-recent_budget+2:token_index+1],dim=-1) # mean of recent tokens
#         merge_prob=attn_score[:,token_index-recent_budget+1]/mean_attn # A_i / mean of recent tokens (num_heads, )

#         if torch.isnan(merge_prob).any(): merge_prob[torch.isnan(merge_prob)] = 0
#         if torch.isinf(merge_prob).any(): merge_prob[torch.isnan(merge_prob)] = 1

#         merge_mask = torch.bernoulli(merge_prob.clamp(min=0,max=1))
#         score1 = value_states[:,:,token_index-recent_budget+1,...].clone()*merge_mask.unsqueeze(-1)/merge_budget # M * V_i / m
#         value_states[:,:,token_index-recent_budget+2:token_index-recent_budget+merge_budget+2,:]+=score1.unsqueeze(2) # add to recent tokens
#         return value_states