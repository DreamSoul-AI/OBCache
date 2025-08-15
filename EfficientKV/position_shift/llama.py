import torch
import torch.nn as nn

import math

from typing import Optional, Tuple, Callable

from transformers.cache_utils import Cache 
from transformers.models.llama.modeling_llama import rotate_half, repeat_kv



def apply_rotary_pos_emb_single(x, cos, sin, position_ids=None, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    x_embed = (x * cos) + (rotate_half(x) * sin)
    return x_embed


def llama_attention_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # will become mandatory in v4.46
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        # use -1 to infer num_heads and num_key_value_heads as they may vary if tensor parallel is used
        query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states = apply_rotary_pos_emb_single(query_states, cos, sin)
        kv_len = q_len
        if past_key_value is not None:
            kv_len += past_key_value.get_seq_length(self.layer_idx)
        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        # key position is shifted [0, ..., kv_len-1]
        shifted_position_ids = torch.arange(kv_len, device=position_ids.device).unsqueeze(0)
        cos, sin = self.rotary_emb(value_states, shifted_position_ids)
        key_states = apply_rotary_pos_emb_single(key_states, cos, sin)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
        
        ## 1. additionally store pre-softmax attn_weights
        if (past_key_value is not None) and (past_key_value.score_tracker.use_k_score):
            qK = attn_weights.detach().clone() # [bsz, num_heads, q_len, kv_len]
        else:
            qK = None
        
        if attention_mask is not None:  # no matter the length, we just slice it
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            attn_weights = attn_weights + causal_mask

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states)

        ## 2. additionally store pre-o-proj attn_output
        if (past_key_value is not None) and (past_key_value.score_tracker.use_k_score):
            O = attn_output.detach().clone()  # [bsz, num_heads, q_len, head_dim]
        else:
            O = None

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()

        attn_output = attn_output.reshape(bsz, q_len, -1)

        attn_output = self.o_proj(attn_output)

        if past_key_value is not None:
            past_key_value.score_tracker.update(
                 A  = attn_weights.detach().clone(),
                 V  = past_key_value.value_cache[self.layer_idx].detach().clone(),
                 qK = qK,
                 O  = O, 
                 layer_idx = self.layer_idx,                
            )
            past_key_value.evict(self.layer_idx)
            

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value