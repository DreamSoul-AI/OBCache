from typing import Optional, Tuple, Union

import torch, copy
import torch.nn as nn

from vq import KVStatesVectorQuantize
from .utils import update_kvcache, load_kvvq, save_kvvq

from transformers.models.opt.modeling_opt import OPTAttention, OPTForCausalLM
from transformers import AutoConfig

class OPTAttentionVQ(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""
    FULL_WINDOW_LEN = 32
    def __init__(
        self,
        config,
        is_decoder: bool = False,
        **kwargs,
    ):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.dropout = config.attention_dropout
        self.enable_bias = config.enable_bias

        self.head_dim = self.embed_dim // self.num_heads
        self.is_causal = True

        if (self.head_dim * self.num_heads) != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.scaling = self.head_dim**-0.5
        self.is_decoder = is_decoder

        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=self.enable_bias)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=self.enable_bias)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=self.enable_bias)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=self.enable_bias)

        # vector quantizers
        self.k_vq = KVStatesVectorQuantize(2**config.k_bits, config.codeword_dim, self.embed_dim, 
                                           config.use_l2norm, config.use_ema, config.ema_decay, config.ema_eps, config.init_method,
                                           config.random_proj_dim)
        self.v_vq = KVStatesVectorQuantize(2**config.v_bits, config.codeword_dim, self.embed_dim, 
                                           config.use_l2norm, config.use_ema, config.ema_decay, config.ema_eps, config.init_method,
                                           config.random_proj_dim)
        
        self.quant = True

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor, # (bsz, seq_len, hidden) seq_len=1 during generation phase
        key_value_states: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None, # Modify this with quantized kv cache in forward()
        attention_mask: Optional[torch.Tensor] = None,
        layer_head_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        """Input shape: Batch x Time x Channel"""

        # if key_value_states are provided this layer is used as a cross-attention layer
        # for the decoder
        is_cross_attention = key_value_states is not None

        bsz, tgt_len, _ = hidden_states.size()

        # get query proj
        query_states = self.q_proj(hidden_states) * self.scaling
        # get key, value proj
        if is_cross_attention and past_key_value is not None:
            # reuse k,v, cross_attentions
            key_states = past_key_value[0]
            value_states = past_key_value[1]
        elif is_cross_attention:
            # cross_attentions
            key_states = self._shape(self.k_proj(key_value_states), -1, bsz)
            value_states = self._shape(self.v_proj(key_value_states), -1, bsz)

        ## --------------------------------- ##
        ## KV CACHE MODIFICATION STARTS HERE ##
        #### key/value_codes (LongTensor): indices with shape (bsz, seq_len) 
        #### key/value_quant (Tensor): quantized cache with shape (bsz, num_heads, seq_len, head_dim)
        #### key/value_loss (Tensor): l2 distance with shape (bsz, seq_len) 
        ## --------------------------------- ##
        elif past_key_value is not None:
            ### reuse k, v, self_attention [kv cache update]
            k_full = self.k_proj(hidden_states)     # (bsz, 1, embed_dim)
            v_full = self.v_proj(hidden_states)     # (bsz, 1, embed_dim)

            ## Update quantized code (bsz X 1), quantized cache (bsz X 1 X embed_dim), l2 loss (bsz X 1)
            k_vq_outputs = self.k_vq(k_full)
            v_vq_outputs = self.v_vq(v_full)

            k_vq_outputs['quant_states'] = self._shape(k_vq_outputs['quant_states'], -1, bsz)
            v_vq_outputs['quant_states'] = self._shape(v_vq_outputs['quant_states'], -1, bsz)

            K_full, V_full, K_vq_outputs, V_vq_outputs = past_key_value

            # update quantized kv cache vq outputs (concatenation)
            K_vq_outputs = update_kvcache(K_vq_outputs, k_vq_outputs)
            V_vq_outputs = update_kvcache(V_vq_outputs, v_vq_outputs)

            ## update full-precision kv cache 
            K_full = torch.cat([K_full, self._shape(k_full, -1, bsz)], dim=2)  # (bsz, num_heads, seq_len + 1, head_dim)
            V_full = torch.cat([V_full, self._shape(v_full, -1, bsz)], dim=2)  # (bsz, num_heads, seq_len + 1, head_dim)
            
            # full_prec_len += 1
            # if full_prec_len == self.FULL_WINDOW_LEN:
            #     key, value = K_vq_outputs['quant_states'], V_vq_outputs['quant_states']
            # def consturct_mix_precision_cache(full, quant):
            #     if full_prec_len == self.FULL_WINDOW_LEN:
            #         return quant
            #     return torch.cat(
            #         [quant[:, :, :-full_prec_len], 
            #          full[:, :, -full_prec_len:]], dim = 2
            #     ) 
            key, value = torch.cat([K_vq_outputs['quant_states'][:,:,:-1],
                                    self._shape(k_full, -1, bsz)], dim=2) , \
                         torch.cat([V_vq_outputs['quant_states'][:,:,:-1],
                                    self._shape(v_full, -1, bsz)], dim=2)
        else:
            ## self_attention [compute kv for input prompt embedding -- prefilling]
            K_full = self.k_proj(hidden_states)     # (bsz, input_len, embed_dim)
            V_full = self.v_proj(hidden_states)   # (bsz, input_len, embed_dim)

            K_vq_outputs = self.k_vq(K_full)
            V_vq_outputs = self.v_vq(V_full)

            K_vq_outputs['quant_states'] = self._shape(K_vq_outputs['quant_states'], -1, bsz)
            V_vq_outputs['quant_states'] = self._shape(V_vq_outputs['quant_states'], -1, bsz)
            
            K_full = self._shape(K_full, -1, bsz)
            V_full = self._shape(V_full, -1, bsz) 

            # full_prec_len = 0
            # key, value = K_full, V_full

        # if not self.k_vq.training and not self.v_vq.training:
        key, value = K_vq_outputs['quant_states'], V_vq_outputs['quant_states']

        # TODO: in generation, first step uses full kv full states
        # TODO: in language modeling, always use kv quantized states
        # if not self.quant:
        #     key, value = K_full, V_full
        # else:
        #     key, value = K_vq_outputs['quant_states'], V_vq_outputs['quant_states']      
            
        if self.is_decoder:
            # if cross_attention save Tuple(torch.Tensor, torch.Tensor) of all cross attention key/value_states.
            # Further calls to cross_attention layer can then reuse all cross-attention
            # key/value_states (first "if" case)
            # if uni-directional self-attention (decoder) save Tuple(torch.Tensor, torch.Tensor) of
            # all previous decoder key/value_states. Further calls to uni-directional self-attention
            # can concat previous decoder key/value_states to current projected key/value_states (third "elif" case)
            # if encoder bi-directional self-attention `past_key_value` is always `None`
            # modified here
            past_key_value = ( 
                    K_full, V_full,
                    K_vq_outputs, V_vq_outputs, 
                    # full_prec_len
                )
        ## --------------------------------- ##
        ## KV CACHE MODIFICATION ENDS HERE ##
        #### K_full/V_full (Tensor): full-precision kv cache with shape (bsz, num_head, seq_len, head_dim) 
        #### K_outputs/V_outputs (dict): vq outputs containing quantized kv cache, codes, losses
        ## --------------------------------- ##


        proj_shape = (bsz * self.num_heads, -1, self.head_dim)
        query_states = self._shape(query_states, tgt_len, bsz).view(*proj_shape)
        key = key.view(*proj_shape)
        value = value.view(*proj_shape)

        src_len = key.size(1)
        attn_weights = torch.bmm(query_states, key.transpose(1, 2))

        if attn_weights.size() != (bsz * self.num_heads, tgt_len, src_len):
            raise ValueError(
                f"Attention weights should be of size {(bsz * self.num_heads, tgt_len, src_len)}, but is"
                f" {attn_weights.size()}"
            )

        if attention_mask is not None:
            if attention_mask.size() != (bsz, 1, tgt_len, src_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, tgt_len, src_len)}, but is {attention_mask.size()}"
                )
            attn_weights = attn_weights.view(bsz, self.num_heads, tgt_len, src_len) + attention_mask
            attn_weights = torch.max(
                attn_weights, torch.tensor(torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
            )
            attn_weights = attn_weights.view(bsz * self.num_heads, tgt_len, src_len)

        # upcast to fp32 if the weights are in fp16. Please see https://github.com/huggingface/transformers/pull/17437
        if attn_weights.dtype == torch.float16:
            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(torch.float16)
        else:
            attn_weights = nn.functional.softmax(attn_weights, dim=-1)

        if layer_head_mask is not None:
            if layer_head_mask.size() != (self.num_heads,):
                raise ValueError(
                    f"Head mask for a single layer should be of size {(self.num_heads,)}, but is"
                    f" {layer_head_mask.size()}"
                )
            attn_weights = layer_head_mask.view(1, -1, 1, 1) * attn_weights.view(bsz, self.num_heads, tgt_len, src_len)
            attn_weights = attn_weights.view(bsz * self.num_heads, tgt_len, src_len)

        if output_attentions:
            # this operation is a bit awkward, but it's required to
            # make sure that attn_weights keeps its gradient.
            # In order to do so, attn_weights have to be reshaped
            # twice and have to be reused in the following
            attn_weights_reshaped = attn_weights.view(bsz, self.num_heads, tgt_len, src_len)
            attn_weights = attn_weights_reshaped.view(bsz * self.num_heads, tgt_len, src_len)
        else:
            attn_weights_reshaped = None

        attn_probs = nn.functional.dropout(attn_weights, p=self.dropout, training=self.training)

        attn_output = torch.bmm(attn_probs, value)

        if attn_output.size() != (bsz * self.num_heads, tgt_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, tgt_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.view(bsz, self.num_heads, tgt_len, self.head_dim)
        attn_output = attn_output.transpose(1, 2)

        # Use the `embed_dim` from the config (stored in the class) rather than `hidden_state` because `attn_output` can be
        # partitioned aross GPUs when using tensor-parallelism.
        attn_output = attn_output.reshape(bsz, tgt_len, self.embed_dim)

        attn_output = self.out_proj(attn_output)

        return attn_output, attn_weights_reshaped, past_key_value

def convert_kvcache_opt_vq(model, config):

    for name, module in reversed(model._modules.items()):

        if len(list(module.children())) > 0:
            model._modules[name] = convert_kvcache_opt_vq(module, config)

        if isinstance(module, OPTAttention):
            model._modules[name] = OPTAttentionVQ(       
                config=config,         
                is_decoder=True,
            )
    return model

class OPTForCausalLMVQ(OPTForCausalLM):
    """
    vq_config = {"k_bits": 4, "v_bits": 4, use_l2norm: True, use_ema: True, ...}
    model = OPTForCausalLMVQ.from_pretrained(
            model_name = "facebook/opt-350m",
            vq_config = vq_config,
            vq_path = "path/to/vq_trained.pth"
        )
    """
    def __init__(self, 
                 config,):
        super().__init__(config)

    @classmethod
    def from_pretrained(cls, 
                        model_name: str, 
                        vq_config: dict,
                        cache_dir = None, 
                        vq_path = None):
        config = AutoConfig.from_pretrained(model_name, cache_dir=cache_dir)
        for key, value in vq_config.items():
            setattr(config, key, value)

        model = super().from_pretrained(model_name, config=config, cache_dir=cache_dir)
        
        checkpoint = copy.deepcopy(model.state_dict())
        model = convert_kvcache_opt_vq(model, config)
        
        if vq_path is not None:
            model = load_kvvq(model, checkpoint, vq_path)
            print(f"loaded VQ4KV parameters from {vq_path}")
        else:
            model.load_state_dict(checkpoint, strict=False)
        
        return model
    
    def set_warmup(self, warmup: bool):
        self.warmup = warmup
        for layer in self.model.decoder.layers:
            layer.self_attn.warmup = warmup

    # def forward(self, input_ids, is_generation=False, **kwargs):
    #     # Modify the decoder layers to pass the is_generation argument directly to the attention layers
    #     for layer in self.model.decoder.layers:
    #         # Modify the forward call to include is_generation when calling the attention layer
    #         layer.self_attn.forward = lambda *args, **forward_kwargs: layer.self_attn.forward(
    #             *args, is_generation=is_generation, **forward_kwargs
    #         )

    #     # Proceed with the standard forward pass
    #     return super().forward(input_ids, **kwargs)




