from typing import List


class AttentionScoreTracker:
    VALID_SCORES = {"cur", "acc"}
    def __init__(self, score_fn: List[str]):
        
        self.score_dict = {}
        for k in score_fn:
            if k not in self.VALID_SCORES:
                raise ValueError(f"Invalid score function: {score_fn}. Must be one of {self.VALID_SCORES}")
            self.score_dict[k] = [] # [(num_heads, kv_len), ...]

    @property
    def cur_attn(self):
        return self.score_dict.get("cur")
    
    @property
    def acc_attn(self):
        return self.score_dict.get("acc")
    
    def update(self, attn_weights, num_new_tokens, layer_idx):
        for k in self.score_dict.keys():
            if k == "cur":
                self.update_cur_attn(attn_weights, num_new_tokens, layer_idx)
            elif k == "acc":
                self.update_acc_attn(attn_weights, num_new_tokens, layer_idx)
    
    def update_cur_attn(self, attn_weights, num_new_tokens, layer_idx):
        if len(self.cur_attn) <= layer_idx:
            self.cur_attn.append(attn_weights)
        else:
            self.cur_attn[layer_idx] = attn_weights

    def update_acc_attn(self, attn_weights, num_new_tokens, layer_idx):
        if len(self.acc_attn) <= layer_idx:
            self.acc_attn.append(attn_weights)
        else:
            attn_weights[:, :-num_new_tokens] += self.acc_attn[layer_idx]
            self.acc_attn[layer_idx] = attn_weights

    def reset(self):
        for k in self.score_dict.keys():
            self.score_dict[k].clear()


def attn_forward_hook(module, args, kwargs, outputs):
    """
    At each forward pass, record current/accumulative attention scores for all layers
    """
    
    past_key_value = kwargs.get("past_key_value")         # past_key_values: Cache()
    attn_output, attn_weights, _ = outputs                # attn_weights: [bsz, num_heads, q_len, kv_len]
    
    attn_weights = attn_weights.detach().clone()
    num_new_tokens = attn_weights.shape[2]
    attn_weights = attn_weights.sum(0).sum(1)             # [num_heads, kv_len]
    
    if hasattr(module, "num_key_value_groups"): 
        # for models with GQA [num_heads, kv_len] -> [num_key_value_heads, kv_len]
        kv_len = attn_weights.size(1)
        attn_weights = attn_weights.view(-1, module.num_key_value_groups, kv_len).sum(1)
    
    past_key_value.attn_score.update(attn_weights, num_new_tokens, module.layer_idx)
    return


def register_attn_hooks(model):
    tf_layers = model.get_decoder().layers
    for layer_idx, layer in enumerate(tf_layers):
        if hasattr(layer, "self_attn"):
            layer.self_attn.register_forward_hook(attn_forward_hook, with_kwargs=True)
        else:
            raise ValueError("Model may have a different name for attention layers")
    print(f"attention forward hooks registered for each attention layer to record attention scores")


def attn_hook_registered(model):
    tf_layers = model.get_decoder().layers
    is_hooked = True
    for layer_idx, layer in enumerate(tf_layers):
        if hasattr(layer, "self_attn"):
            hooked = any(hook is attn_forward_hook for hook in layer.self_attn._forward_hooks.values())
            is_hooked = is_hooked and hooked
        else:
            raise ValueError("Model may have a different name for attention layers")
    return is_hooked