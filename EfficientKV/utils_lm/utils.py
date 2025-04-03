



def attn_forward_hook(module, args, kwargs, outputs):
    """
    At each forward pass, record accumulative/current attention scores for all layers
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


    if len(past_key_value.acc_attn_score) <= module.layer_idx: 
        # initialize
        if hasattr(past_key_value, "cur_attn_score"):
            past_key_value.cur_attn_score.append(attn_weights)
        if hasattr(past_key_value, "acc_attn_score"):
            past_key_value.acc_attn_score.append(attn_weights)
        
    else: # update
        if hasattr(past_key_value, "cur_attn_score"):
            past_key_value.cur_attn_score[module.layer_idx] = attn_weights
        if hasattr(past_key_value, "acc_attn_score"):
            attn_weights[:, :-num_new_tokens] += past_key_value.acc_attn_score[module.layer_idx]
            past_key_value.acc_attn_score[module.layer_idx] = attn_weights
        
    return


def register_attn_hooks(model):
    tf_layers = model.get_decoder().layers
    for layer_idx, layer in enumerate(tf_layers):
        if hasattr(layer, "self_attn"):
            layer.self_attn.register_forward_hook(attn_forward_hook, with_kwargs=True)
        else:
            raise ValueError("Model may have a different name for attention layers")
    print(f"attention forward hooks registered for each attention layer to record attention scores")