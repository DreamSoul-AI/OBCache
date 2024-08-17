import torch


def update(past, current, seq_dim: int):
    past = torch.cat([past, current], dim=seq_dim)
    return past

def update_kvcache(past_vq_outputs: dict, vq_outputs: dict):
    """kv cache update: perform concatenation [K, k] / [V, v]"""
    for k, v in vq_outputs.items():
        if k in ['cm_loss', 'cb_loss', 'codes']: # (bsz, seq_len)
            seq_dim = 1

        elif k in ['quant_states']: # (bsz, num_heads, seq_len, head_dim)
            seq_dim = 2

        elif k in ['z_q']: # (bsz, seq_len, codeword_dim)
            continue
        
        past_vq_outputs[k] = update(past_vq_outputs[k], v, seq_dim)
    
    return past_vq_outputs