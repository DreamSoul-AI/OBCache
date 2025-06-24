import torch


def act_norm(value_states, p=1):
    """ Calculate the activation norm for each value token.
    Args: 
        value_states: [bsz, num_heads, q_len=kv_len or 1, head_dim]
    """
    return torch.norm(value_states, p=p, dim=-1).sum(dim=0)  # [num_heads, q_len]


class OBCScoreTracker:
    def __init__(self,  
                 p=2, 
                 use_hist_attn=True,  # if False, only current-step attention scores are recorded 
                 use_act=True,        # whether to record activation norms
                 accumulative=True    # if False, stack-up attention vectors at each step (for cache merging)
                 ):
        
        self.p = p
        self.use_hist_attn = use_hist_attn
        self.use_act = use_act
        self.accumulative = accumulative

        self.all_attn_scores = []      # [(num_heads, kv_len), ...]
        
        if self.use_act:
            self.all_act_norms = []    # [(num_heads, kv_len), ...]
    
    def retrieve_score(self, layer_idx):
        score = self.all_attn_scores[layer_idx]  
        score = score ** (1.0 / self.p)
        if self.use_act:
            score = score * self.all_act_norms[layer_idx] 

        return score # [num_heads, kv_len]

    def update_act(self, key_states, value_states, layer_idx):
        """ update activation norms (cache growing phase)
        Args:
            key_states: [bsz, num_heads, q_len, head_dim]
            value_states: [bsz, num_heads, q_len, head_dim]
            layer_idx: index of the layer to update
        """
        if not self.use_act:
            return
        
        v = act_norm(value_states, p=self.p)  
        if len(self.all_act_norms) <= layer_idx:    # prefilling  v: [num_heads, kv_len]
            self.all_act_norms.append(v) 
        else:                                       # decoding    v: [num_heads, q_len]
            self.all_act_norms[layer_idx] = torch.cat(
                [self.all_act_norms[layer_idx], v], 
                dim=1)                              # v: [num_heads, kv_len + q_len]

    def update_attn(self, attn_weights, q_len, layer_idx):
        """ update attention scores (cache growing phase)
        Args: 
            attn_weights: [bsz, num_heads, q_len, kv_len] when accumulative is False,
                          [num_heads, kv_len] when accumulative is True,
                           see from `obc_attn_forward_hook` for details
        """
        # (a) store all-step attention scores for cache merging
        if not self.accumulative:
            if len(self.all_attn_scores) <= layer_idx:          # prefilling  attn_weights: [bsz, num_heads, kv_len, kv_len]
                self.all_attn_scores.append(attn_weights)
            else:                                               # decoding    attn_weights: [bsz, num_heads, q_len, kv_len+q_len]                
                A = self.all_act_scores[layer_idx]
                bsz, num_heads, kv_len, _ = A.shape
                A_pad_col = torch.zeros(bsz, num_heads, kv_len, q_len, device=A.device, dtype=A.dtype)
                A_extended = torch.cat([A, A_pad_col], dim=-1)
                self.all_act_scores[layer_idx] = torch.cat(
                    [A_extended, attn_weights], dim=-2)
            return
                        
        # (b) only current-step attention scores are recorded
        if not self.use_hist_attn:                 
            if len(self.all_attn_scores) <= layer_idx:          
                self.all_attn_scores.append(attn_weights)   
            else:
                self.all_attn_scores[layer_idx] = attn_weights                          

        # (c) accumulate all-step attention scores
        else:  
            if len(self.all_attn_scores) <= layer_idx:          # prefilling  attn_weights: [num_heads, kv_len]
                self.all_attn_scores.append(attn_weights)
            else:                                               # decoding    attn_weights: [num_heads, kv_len+q_len]                 
                attn_weights[:, :-q_len] += self.all_attn_scores[layer_idx]
                self.all_attn_scores[layer_idx] = attn_weights 

    
    def update_evict(self, 
                     window_length, 
                     num_heavy_tokens, 
                     num_coming,
                     layer_idx):
        """ update and evict attention scores / activation norms (cache eviction phase)
        Args:
            window_length: length of the sliding window (kv budget)
            num_heavy_tokens: number of heavy tokens to keep
            num_coming: number of new tokens coming in (q_len)
            layer_idx: index of the layer to update
        """
        score = self.retrieve_score(layer_idx)  # [num_heads, kv_len]

        # select heavy tokens (to keep)
        score_to_select = score[:, : -window_length + num_heavy_tokens + num_coming]  # [num_heads, num_hh + num_coming]
        _, keep_topk_idx = torch.topk(score_to_select, num_heavy_tokens, dim=-1)
        keep_topk_idx = keep_topk_idx.sort().values
        hh_mask = torch.zeros(score_to_select.shape, dtype=torch.bool, device=score_to_select.device).scatter(-1, keep_topk_idx, 1)

        # update score: remove evicted entries for both attn and act
        attn_to_keep = self.all_attn_scores[layer_idx][:, -window_length + num_heavy_tokens + num_coming :]
        attn_to_select = self.all_attn_scores[layer_idx][:, : -window_length + num_heavy_tokens + num_coming]
        attn_hh = attn_to_select[hh_mask].view(-1, num_heavy_tokens)
        self.all_attn_scores[layer_idx] = torch.cat([attn_hh, attn_to_keep], dim=-1)
        
        if self.use_act:
            act_to_keep = self.all_act_norms[layer_idx][:, -window_length + num_heavy_tokens + num_coming :]
            act_to_select = self.all_act_norms[layer_idx][:, : -window_length + num_heavy_tokens + num_coming]
            act_hh = act_to_select[hh_mask].view(-1, num_heavy_tokens)
            self.all_act_norms[layer_idx] = torch.cat([act_hh, act_to_keep], dim=-1)

        return hh_mask

    def reset(self):
        self.all_attn_scores.clear()
        if self.use_act:
            self.all_act_norms.clear()



def obc_attn_forward_hook(module, args, kwargs, outputs):
    """
    At each forward pass, record current/accumulative attention scores for all layers
    """
    
    past_key_value = kwargs.get("past_key_value")         # past_key_values: Cache()
    attn_output, attn_weights, _ = outputs                # attn_weights: [bsz, num_heads, q_len, kv_len]

    attn_weights = attn_weights.detach().clone()
    q_len = attn_weights.shape[2]

    if past_key_value.score_tracker.accumulative:
        attn_weights = attn_weights ** past_key_value.score_tracker.p
        attn_weights = attn_weights.sum(-2).sum(0)        # [num_heads, kv_len]

    if hasattr(module, "num_key_value_groups"): 
        # for models with GQA [num_heads, kv_len] -> [num_key_value_heads, kv_len]
        kv_len = attn_weights.size(1)
        attn_weights = attn_weights.view(-1, module.num_key_value_groups, kv_len).sum(1)
    
    past_key_value.score_tracker.update_attn(attn_weights, q_len, module.layer_idx)
    return


def register_attn_hooks(model):
    tf_layers = model.get_decoder().layers
    for layer_idx, layer in enumerate(tf_layers):
        if hasattr(layer, "self_attn"):
            layer.self_attn.register_forward_hook(obc_attn_forward_hook, with_kwargs=True)
        else:
            raise ValueError("Model may have a different name for attention layers")
    print(f"attention forward hooks registered for each attention layer to record attention scores")



def attn_hook_registered(model):
    tf_layers = model.get_decoder().layers
    is_hooked = True
    for layer_idx, layer in enumerate(tf_layers):
        if hasattr(layer, "self_attn"):
            hooked = any(hook is obc_attn_forward_hook for hook in layer.self_attn._forward_hooks.values())
            is_hooked = is_hooked and hooked
        else:
            raise ValueError("Model may have a different name for attention layers")
    return is_hooked