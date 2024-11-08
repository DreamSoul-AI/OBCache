import torch

def local_cam_mask(value_states,
                   attn_score,
                   start_budget,
                   recent_budget):
    """
    This is used during decoding stage
    Args:
        value_states: Tensor of shape (bsz*heads, seq_len, head_dim) current updated value states 
        attn_score: Tensor of (bsz*heads, seq_len-1) attn score from previous decoding step
        start_budget: int, the number of inital tokens to be retained (attention sinks)
        recent_budget: int, the number of recent tokens to be retained (recent window)
    """
    m = 32 # number of recent tokens to be merged, i.e., j, ..., j+m (in paper, m is set to all recent budget tokens)

    mean_attn = torch.mean(
            torch.cat(
                (attn_score[:, :start_budget], attn_score[:, -recent_budget:]), dim=-1),
            dim=-1) # ?? This implementation for mean_attn is calculated for all kv tokens (but in paper it's calculated only on j, j+1, ..., j+m tokens)
    
    # bernoulli merge prob: A_i / mean(A_j, ..., A_j+m)
    merge_prob = attn_score[:, -recent_budget] / mean_attn       # [bsz*heads,]
    
    # given the prob., sample binary mask for merging
    merge_mask = torch.bernoulli(merge_prob.clamp(min=0, max=1)) # [bsz*heads,]
    
    # compute the values to be merged given the evicted token V_i:  M * V_i / m
    score1 = value_states[:, -recent_budget, :].clone() * merge_mask.unsqueeze(-1) / m # [bsz*heads, head_dim]
    
    # merge with the values of j, j+1, ..., j+m tokens: V_k = V_k + M * V_i / m, k = j, ..., j+m
    value_states[:, -recent_budget+1:-recent_budget+m+1, :] += score1.unsqueeze(1) 
    
    return value_states