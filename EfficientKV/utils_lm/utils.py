import torch

from typing import List, Tuple


class OBCScoreTracker:
    def __init__(self,  
                 model,
                 use_v_score=True,
                 use_k_score=True,
                 p=2, 
                 use_act=True,
                 use_cross=True
                 ):

        self.use_v_score = use_v_score
        self.use_k_score = use_k_score        
        self.p = p
        self.use_act = use_act
        self.use_cross = use_cross

        if hasattr(model.config, "num_key_value_heads") and hasattr(model.config, "num_attention_heads"):
            if model.config.num_attention_heads > model.config.num_key_value_heads:
                self.num_key_value_groups = model.config.num_attention_heads // model.config.num_key_value_heads 

        if self.use_v_score:
            self.all_a_normp: List[torch.Tensor] = []         # [(bsz, num_heads, kv_len), ...]
            if self.use_act:
                self.all_v_normp: List[torch.Tensor] = []     # [(bsz, num_heads, kv_len), ...]

        if self.use_k_score:
            self.all_k_scores: List[torch.Tensor] = []        # [(bsz, num_heads, kv_len), ...]

    @torch.no_grad()
    def retrieve_score(self, layer_idx):
        score = None
        if self.use_v_score:
            score = self.all_a_normp[layer_idx]
            if self.use_act:
                score = score * self.all_v_normp[layer_idx]

        if self.use_k_score:
            k_score = self.all_k_scores[layer_idx]
            score = k_score if score is None else (score + k_score)

        return score # [bsz, num_heads, kv_len]

    @torch.no_grad()
    def update(self, A, V, qK, O, layer_idx):
        """ Update attention scores and activation norms.
        Args:
            A (tensor): attn_weights of shape [bsz, num_heads, q_len, kv_len+q_len]
            V (tensor): value_states of shape [bsz, num_heads, kv_len+q_len, head_dim]
            qK (tensor): pre-softmax attn_weights of shape [bsz, num_heads, q_len, kv_len+q_len]
            O (tensor): pre-o-proj attn_output of shape [bsz, num_heads, q_len, head_dim]
            layer_idx (int): index of the layer to update
        """
        if self.use_v_score:
            self.v_update(A, V, layer_idx=layer_idx)

        if self.use_k_score:
            self.k_update(A, V, qK, O, layer_idx=layer_idx)

    @torch.no_grad()
    def v_update(self, A, V, layer_idx):
        """ Update attention scores and activation norms for isolated value pruning
        Args:
            A (tensor): attn_weights of shape [bsz, num_attn_heads, q_len, kv_len+q_len]
            V (tensor): value_states of shape [bsz, num_kv_heads, kv_len+q_len, head_dim]
            layer_idx (int): index of the layer to update
        """
        bsz, num_heads, q_len, kv_len = A.shape
        if hasattr(self, "num_key_value_groups"): 
            A_g = A.view(bsz, -1, self.num_key_value_groups, q_len, kv_len) # [bsz, num_kv_heads, num_kv_groups, q_len, kv_len]
            A_normp = A_g.pow(self.p).sum(dim=-2).sum(dim=-2)               # [bsz, num_kv_heads, kv_len]
        else:
            A_normp = A.pow(self.p).sum(-2)                                 # [bsz, num_attn_heads, kv_len]

        if len(self.all_a_normp) <= layer_idx:
            self.all_a_normp.append(A_normp)
        else:
            prev = self.all_a_normp[layer_idx]
            A_normp[..., :-q_len] += prev
            self.all_a_normp[layer_idx] = A_normp                           # accumulate: [bsz, num_heads, kv_len] -> [bsz, num_heads, kv_len+q_len]


        if self.use_act:
            if self.p == 1:
                V_normp = V[..., -q_len:, :].abs().sum(dim=-1)              # [bsz, num_heads, q_len]
            else:
                V_normp = V[..., -q_len:, :].pow(self.p).sum(dim=-1)        # [bsz, num_heads, q_len]

            if len(self.all_v_normp) <= layer_idx:
                self.all_v_normp.append(V_normp)
            else:
                V_normp = torch.cat([self.all_v_normp[layer_idx], V_normp], dim=2)
                self.all_v_normp[layer_idx] = V_normp                       # [bsz, num_heads, kv_len] -> [bsz, num_heads, kv_len+q_len]

    @torch.no_grad()
    def k_update(self, A, V, qK, O, layer_idx):
        """ Update attention scores and activation norms for isolated value pruning
        Args:
            A (tensor): attn_weights of shape [bsz, num_attn_heads, q_len, kv_len+q_len]
            V (tensor): value_states of shape [bsz, num_kv_heads, kv_len+q_len, head_dim]
            qK (tensor): pre-softmax attn_weights of shape [bsz, num_attn_heads, q_len, kv_len+q_len]
            O (tensor): pre-o-proj attn_output of shape [bsz, num_attn_heads, q_len, head_dim]
            layer_idx (int): index of the layer to update
        """
        bsz, num_heads, q_len, kv_len = A.shape

        # az_vo: key isolated pruning score
        if hasattr(self, "num_key_value_groups"): 
            A = A.view(bsz, -1, self.num_key_value_groups, q_len, kv_len)     # [bsz, num_kv_heads, num_kv_groups, q_len, kv_len]
            qK = qK.view(bsz, -1, self.num_key_value_groups, q_len, kv_len)
            O = O.view(bsz, -1, self.num_key_value_groups, q_len, O.size(-1)) # [bsz, num_kv_heads, num_kv_groups, q_len, head_dim]
            V = V.unsqueeze(2)                                                # [bsz, num_kv_heads, 1, kv_len, head_dim]

            az = A * qK                                                       # [bsz, num_kv_heads, num_kv_groups, q_len, kv_len]

            # ----- ||V||^2 + ||O||^2 - 2 V·O -----
            V_sq = (V * V).sum(dim=-1)                     # [bsz, num_kv_heads, 1, kv_len]
            O_sq = (O * O).sum(dim=-1)                     # [bsz, num_kv_heads, num_kv_groups, q_len]
            dot  = torch.einsum('bhgqd,bhgpd->bhgqp', O, V)
            vop = V_sq[:, :, :, None, :] + O_sq[:, :, :, :, None] - 2.0 * dot
            
            # # vo = |V_p - O_i|
            # vo = (V.unsqueeze(2) - O.unsqueeze(4))        # [bsz, num_kv_heads, num_kv_groups, q_len, kv_len, head_dim]
            # vop = vo.pow(self.p).sum(dim=-1)              # [bsz, num_kv_heads, num_kv_groups, q_len, kv_len]

            # az_vo = (A * Z)^2  * |V_p - O_i|^2
            az_vo = az * az * vop
            key_score = az_vo.sum(dim=-2).sum(dim=-2)    # sum over q_len and num_kv_groups [bsz, num_kv_heads, kv_len]

            if self.use_v_score and self.use_cross:
                # a2z = A^2 * Z
                a2z = (A.pow(self.p)) * qK               # [bsz, num_kv_heads, num_kv_groups, q_len, kv_len]

                # vvo = V_p^T (V_p - O_i)                    
                # vvo = (V.unsqueeze(2) * vo).sum(dim=-1)  # [bsz, num_kv_heads, num_kv_groups, q_len, kv_len, head_dim]
                vvo = V_sq[:, :, :, None, :] - dot         # [bsz, num_kv_heads, num_kv_groups, q_len, kv_len]  
                a2z_vvo = 2.0 * a2z * vvo               

                kv_cross = a2z_vvo.sum(dim=-2).sum(dim=-2)  # sum over q_len and num_kv_groups -> [bsz, num_kv_heads, kv_len]
            
            else:
                kv_cross = 0                

        else:
            az = A * qK                                                       # [bsz, num_heads, q_len, kv_len]
            # ----- ||V||^2 + ||O||^2 - 2 V·O -----
            V_sq = (V * V).sum(dim=-1)                     # [bsz, num_heads, kv_len]
            O_sq = (O * O).sum(dim=-1)                     # [bsz, num_heads, q_len]
            dot  = torch.einsum('bhqd,bhpd->bhqp', O, V)

            vop = V_sq[:, :, None, :] + O_sq[:, :, :, None] - 2.0 * dot  # [bsz, num_heads, q_len, kv_len]

            # vo = (V.unsqueeze(2) - O.unsqueeze(3))                            # [bsz, num_heads, q_len, kv_len, head_dim]
            # vop = vo.pow(self.p).sum(dim=-1)                                  # [bsz, num_heads, q_len, kv_len]

            az_vo = az * az * vop
            key_score = az_vo.sum(dim=-2)                                     # [bsz, num_heads, kv_len]

            if self.use_v_score and self.use_cross:
                # a2z = A^2 * Z
                a2z = (A.pow(self.p)) * qK

                # vvo = V_p^T (V_p - O_i)                    
                # vvo = (V.unsqueeze(2) * vo                                    # [bsz, num_heads, q_len, kv_len, head_dim]
                #        ).sum(dim=-1)             
                vvo = V_sq[:, :, None, :] - dot                                 # [bsz, num_heads, q_len, kv_len]          
                
                a2z_vvo = 2.0 * a2z * vvo
                kv_cross = a2z_vvo.sum(dim=-2)                                  # [bsz, num_heads, kv_len]
            
            else:
                kv_cross = 0

        key_score = key_score + kv_cross                                             
        if len(self.all_k_scores) <= layer_idx:
            self.all_k_scores.append(key_score)
        else:
            prev_key_score = self.all_k_scores[layer_idx]
            key_score[:, :, :-q_len] += prev_key_score                        # accumulate: [bsz, num_heads, kv_len] -> [bsz, num_heads, kv_len+q_len]
            self.all_k_scores[layer_idx] = key_score

    @torch.no_grad()
    def evict(self, 
              num_recent_tokens, 
              num_heavy_tokens, 
              num_coming,
              layer_idx):
        """ update and evict attention scores / activation norms (cache eviction phase)
        Args:
            num_recent_tokens: number of recent tokens to keep
            num_heavy_tokens: number of heavy tokens to keep
            num_coming: number of new tokens coming in (q_len)
            layer_idx: index of the layer to update
        """
        score = self.retrieve_score(layer_idx)  # [bsz, num_heads, kv_len]
        bsz, num_heads, seq_len = score.shape

        # select heavy tokens to keep
        recent_cutoff = seq_len - num_recent_tokens + num_coming
        score_to_select = score[..., :recent_cutoff]
        _, keep_topk_idx = torch.topk(score_to_select, num_heavy_tokens, dim=-1)
        keep_topk_idx = keep_topk_idx.sort().values        # [bsz, num_heads, num_heavy_tokens]

        # update scores: remove evicted columns
        if self.use_v_score:
            self.all_a_normp[layer_idx] = take_gather(self.all_a_normp[layer_idx], keep_topk_idx, recent_cutoff)

            if self.use_act:
                self.all_v_normp[layer_idx] = take_gather(self.all_v_normp[layer_idx], keep_topk_idx, recent_cutoff)

        if self.use_k_score:
            self.all_k_scores[layer_idx] = take_gather(self.all_k_scores[layer_idx], keep_topk_idx, recent_cutoff)

        return keep_topk_idx
    
    def reset(self):
        if self.use_v_score:
            self.all_a_normp.clear()
            if self.use_act:
                self.all_v_normp.clear()
        
        if self.use_k_score:
            self.all_k_scores.clear()


def take_gather(buf, keep_topk_idx, recent_cutoff):
    """
    Args: 
        buf: [bsz, heads, seq_len, ...]
        keep_topk_idx: [bsz, heads, num_hh]
        recent_cutoff: int
    """    
    if buf.dim() == keep_topk_idx.dim() + 1:
        select_buf = buf[..., :recent_cutoff, :]                                      # [bsz, heads, recent_cutoff, ...]
        keep_recent = buf[..., recent_cutoff:, :] 
        keep_topk_idx = keep_topk_idx.unsqueeze(-1).expand(-1, -1, -1, buf.size(-1))  # [bsz, heads, num_hh, ...]
        gather_dim = -2

    else:
        select_buf = buf[..., :recent_cutoff]                                         # [bsz, heads, recent_cutoff]
        keep_recent = buf[..., recent_cutoff:]                                        # [bsz, heads, num_recent]
        gather_dim = -1

    hh = torch.gather(select_buf, dim=gather_dim, index=keep_topk_idx)                # [bsz, heads, num_hh, ...]
    return torch.cat([hh, keep_recent], dim=gather_dim)                               # [bsz, heads, num_hh + num_recent, ...]



# class OBCScoreTracker:
#     def __init__(self,  
#                  p=2, 
#                  use_hist_attn=True,  # if False, only current-step attention scores are recorded 
#                  use_act=True,        # whether to record activation norms
#                  ):
        
#         self.p = p
#         self.use_hist_attn = use_hist_attn
#         self.use_act = use_act

#         self.all_attn_scores = []      # [(num_heads, kv_len), ...]
        
#         if self.use_act:
#             self.all_act_norms = []    # [(num_heads, kv_len), ...]
    
#     def retrieve_score(self, layer_idx):
#         score = self.all_attn_scores[layer_idx]  
#         score = score ** (1.0 / self.p)
#         if self.use_act:
#             score = score * self.all_act_norms[layer_idx] 

#         return score # [num_heads, kv_len]

#     def update_act(self, key_states, value_states, layer_idx):
#         """ update activation norms (cache growing phase)
#         Args:
#             key_states: [bsz, num_heads, q_len, head_dim]
#             value_states: [bsz, num_heads, q_len, head_dim]
#             layer_idx: index of the layer to update
#         """
#         if not self.use_act:
#             return
        
#         v = act_norm(value_states, p=self.p)  
#         if len(self.all_act_norms) <= layer_idx:    # prefilling  v: [num_heads, kv_len]
#             self.all_act_norms.append(v) 
#         else:                                       # decoding    v: [num_heads, q_len]
#             self.all_act_norms[layer_idx] = torch.cat(
#                 [self.all_act_norms[layer_idx], v], 
#                 dim=1)                              # v: [num_heads, kv_len + q_len]

#     def update_attn(self, attn_weights, q_len, layer_idx):
#         """ update attention scores (cache growing phase)
#         Args: 
#             attn_weights: [bsz, num_heads, q_len, kv_len] when accumulative is False,
#                           [num_heads, kv_len] when accumulative is True,
#                            see from `obc_attn_forward_hook` for details
#         """             
#         # (a) only current-step attention scores are recorded
#         if not self.use_hist_attn:                 
#             if len(self.all_attn_scores) <= layer_idx:          
#                 self.all_attn_scores.append(attn_weights)   
#             else:
#                 self.all_attn_scores[layer_idx] = attn_weights                          

#         # (b) accumulate all-step attention scores
#         else:  
#             if len(self.all_attn_scores) <= layer_idx:          # prefilling  attn_weights: [num_heads, kv_len]
#                 self.all_attn_scores.append(attn_weights)
#             else:                                               # decoding    attn_weights: [num_heads, kv_len+q_len]              
#                 attn_weights[:, :-q_len] += self.all_attn_scores[layer_idx]
#                 self.all_attn_scores[layer_idx] = attn_weights 
    
#     def update_evict(self, 
#                      num_recent_tokens, 
#                      num_heavy_tokens, 
#                      num_coming,
#                      layer_idx):
#         """ update and evict attention scores / activation norms (cache eviction phase)
#         Args:
#             num_recent_tokens: number of recent tokens to keep
#             num_heavy_tokens: number of heavy tokens to keep
#             num_coming: number of new tokens coming in (q_len)
#             layer_idx: index of the layer to update
#         """
#         score = self.retrieve_score(layer_idx)  # [num_heads, kv_len]
#         seq_len = score.shape[1]

#         # select heavy tokens (to keep)
#         recent_cutoff = seq_len - num_recent_tokens + num_coming
#         score_to_select = score[:, : recent_cutoff]
#         _, keep_topk_idx = torch.topk(score_to_select, num_heavy_tokens, dim=-1)
#         keep_topk_idx = keep_topk_idx.sort().values
#         hh_mask = torch.zeros(score_to_select.shape, 
#                               dtype=torch.bool, 
#                               device=score_to_select.device).scatter(-1, keep_topk_idx, 1)

#         # update score: remove evicted entries for both attn and act
#         attn_to_keep = self.all_attn_scores[layer_idx][:, recent_cutoff:]
#         attn_to_select = self.all_attn_scores[layer_idx][:, :recent_cutoff]
#         attn_hh = attn_to_select[hh_mask].view(-1, num_heavy_tokens)
#         self.all_attn_scores[layer_idx] = torch.cat([attn_hh, attn_to_keep], dim=-1)
        
#         if self.use_act:
#             act_to_keep = self.all_act_norms[layer_idx][:, recent_cutoff:]
#             act_to_select = self.all_act_norms[layer_idx][:, :recent_cutoff]
#             act_hh = act_to_select[hh_mask].view(-1, num_heavy_tokens)
#             self.all_act_norms[layer_idx] = torch.cat([act_hh, act_to_keep], dim=-1)

#         return hh_mask


#     def reset(self):
#         self.all_attn_scores.clear()
#         if self.use_act:
#             self.all_act_norms.clear()


# def act_norm(value_states, p=1):
#     """ Calculate the activation norm for each value token.
#     Args: 
#         value_states: [bsz, num_heads, q_len=kv_len or 1, head_dim]
#     """
#     return torch.norm(value_states, p=p, dim=-1).sum(dim=0)  # [num_heads, q_len]

# class OBCMergeScoreTracker(OBCScoreTracker):
#     def __init__(self, num_target_tokens=None, # number of recent target tokens to minimize output perturbation
#                  ):
#         super().__init__(p=2, use_hist_attn=True, use_act=True)
        
#         self.num_target_tokens = num_target_tokens
#         self.evicted_indices: List[torch.Tensor] = []


#     def retrieve_score(self, layer_idx, recent_cutoff):
#         A = self.all_attn_scores[layer_idx]  # [bsz, num_heads, true_len, kv_len]
#         if self.num_target_tokens is not None:
#             # only use the last num_target_tokens for score calculation
#             true_len = A.shape[-2]
#             if true_len > self.num_target_tokens:
#                 A = A[:, :, true_len-self.num_target_tokens:, :]
#                 self.all_attn_scores[layer_idx] = A
        
#         A = A[:, :, :, :recent_cutoff]

#         G = A.transpose(-1, -2) @ A
#         inv_H = torch.linalg.inv(G).sum(0)   # [num_heads, kv_len, kv_len]
#         score = torch.diagonal(inv_H, dim1=-2, dim2=-1)    # [num_heads, kv_len]

#         if self.use_act:
#             act_norm = self.all_act_norms[layer_idx][:, :recent_cutoff] 
#             # score = act_norm / score
#             score = (act_norm)**self.p / score  # [num_heads, kv_len]

#         return score, inv_H
    

#     def update_attn(self, attn_weights, q_len, layer_idx):
#         # store all-step attention scores for cache merging
#         if len(self.all_attn_scores) <= layer_idx:          # prefilling  attn_weights: [bsz, num_heads, kv_len, kv_len]
#             self.all_attn_scores.append(attn_weights)
#         else:                                               # decoding    attn_weights: [bsz, num_heads, q_len, kv_len+q_len]                
#             A = self.all_attn_scores[layer_idx]
#             bsz, num_heads, kv_len, _ = A.shape
#             A_pad_col = torch.zeros(bsz, num_heads, kv_len, q_len, device=A.device, dtype=A.dtype)
#             A_extended = torch.cat([A, A_pad_col], dim=-1)
#             self.all_attn_scores[layer_idx] = torch.cat(
#                 [A_extended, attn_weights], dim=-2)
#         return
    
#     def update_evict(self, 
#                      recent_cutoff, 
#                      num_heavy_tokens, 
#                      layer_idx):

#         score, inv_H = self.retrieve_score(layer_idx, recent_cutoff)  # [num_heads, kv_len]

#         # select heavy tokens (to keep)
#         score_to_select = score[:, : recent_cutoff]
#         _, keep_topk_idx = torch.topk(score_to_select, num_heavy_tokens, dim=-1)
#         keep_topk_idx = keep_topk_idx.sort().values
#         hh_mask = torch.zeros(score_to_select.shape, 
#                               dtype=torch.bool, 
#                               device=score_to_select.device).scatter(-1, keep_topk_idx, 1)

#         # update score: remove evicted entries for both attn and act
#         self.all_attn_scores[layer_idx] = slice_1d_attention(self.all_attn_scores[layer_idx], hh_mask)

#         if self.use_act: # update activation norms
#             act_to_keep = self.all_act_norms[layer_idx][:, recent_cutoff:]
#             act_to_select = self.all_act_norms[layer_idx][:, :recent_cutoff]
#             act_hh = act_to_select[hh_mask].view(-1, num_heavy_tokens)
#             self.all_act_norms[layer_idx] = torch.cat([act_hh, act_to_keep], dim=-1)

#         return hh_mask, score, inv_H
    

# def obc_attn_forward_hook(module, args, kwargs, outputs):
#     """
#     At each forward pass, record current/accumulative attention scores for all layers
#     """
    
#     past_key_value = kwargs.get("past_key_value")         # past_key_values: Cache()
#     attn_output, attn_weights, _ = outputs                # attn_weights: [bsz, num_heads, q_len, kv_len]

#     attn_weights = attn_weights.detach().clone()
#     q_len = attn_weights.shape[2]

#     if not isinstance(past_key_value.score_tracker, OBCMergeScoreTracker):
#         attn_weights = attn_weights ** past_key_value.score_tracker.p
#         attn_weights = attn_weights.sum(-2).sum(0)        # [num_heads, kv_len]

#         if hasattr(module, "num_key_value_groups"): 
#             # for models with GQA [num_heads, kv_len] -> [num_key_value_heads, kv_len]
#             kv_len = attn_weights.size(1)
#             attn_weights = attn_weights.view(-1, module.num_key_value_groups, kv_len).sum(1)

#     else:
#         if hasattr(module, "num_key_value_groups"):
#             # for models with GQA [bsz, num_heads, q_len, kv_len] -> [bsz, num_key_value_heads, q_len, kv_len]
#             kv_len = attn_weights.size(-1)
#             attn_weights = attn_weights.view(attn_weights.size(0), -1, module.num_key_value_groups, q_len, kv_len).mean(2)

#     past_key_value.score_tracker.update_attn(attn_weights, q_len, module.layer_idx)
#     return


# def slice_1d_attention(
#     attentions: torch.Tensor,  # [bsz, num_heads, true_len, kv_len]
#     mask: torch.BoolTensor     # [num_heads, sub_seq_len]
# ):
#     """
#     For each head `h`, remove the i-th **column only** from attentions[:, h]
#     whenever mask[h, i] is 'False' (only i < sub_seq_len are considered).

#     Returns:
#         Tensor of shape [bsz, num_heads, kv_len, new_len_h]
#     """
#     bsz, num_heads, true_len, kv_len = attentions.shape
#     sub_seq_len = mask.shape[1]
#     device = attentions.device

#     full_mask = torch.ones((num_heads, kv_len), dtype=torch.bool, device=device)
#     full_mask[:, :sub_seq_len] = mask

#     full_mask = full_mask.unsqueeze(-2).expand(num_heads, true_len, kv_len)  # [num_heads, true_len, kv_len]

#     out = attentions[full_mask.unsqueeze(0)].view(bsz, num_heads, true_len, -1)  # [bsz, num_heads, kv_len, new_len_h]
#     return out
    
    
# def slice_2d_attention(
#     attentions: torch.Tensor,  # [bsz, num_heads, kv_len, kv_len]
#     mask: torch.BoolTensor     # [num_heads, sub_seq_len]
# ):
#     """
#     For each head `h`, remove the i-th row & column from attentions[:, h]
#     whenever masks[h, i] is 'False' (only i < sub_seq_len are considered).
    
#     returns a Tensor of shape
#     [batch_size, num_heads, new_len_h, new_len_h].
#     """
#     bsz, num_heads, kv_len, _ = attentions.shape
#     sub_seq_len = mask.shape[1]
#     device = attentions.device

#     all_idx = torch.arange(kv_len, device=device)
#     full_mask = torch.ones((num_heads, kv_len), dtype=torch.bool, device=device)
#     full_mask[:, :sub_seq_len] = mask

#     out = []
#     for h in range(num_heads):
#         keep_idx = all_idx[full_mask[h]]
#         att_h = attentions[:, h]                           # [bsz, kv_len, kv_len]
#         att_h_sliced = att_h[:, keep_idx][:, :, keep_idx]  # [bsz, new_len_h, new_len_h]
#         out.append(att_h_sliced)

#     return torch.stack(out, dim=1)  # [bsz, num_heads, new_len_h, new_len_h]


# def register_attn_hooks(model):
#     tf_layers = model.get_decoder().layers
#     for layer_idx, layer in enumerate(tf_layers):
#         if hasattr(layer, "self_attn"):
#             layer.self_attn.register_forward_hook(obc_attn_forward_hook, with_kwargs=True)
#         else:
#             raise ValueError("Model may have a different name for attention layers")
#     print(f"attention forward hooks registered for each attention layer to record attention scores")


# def attn_hook_registered(model):
#     tf_layers = model.get_decoder().layers
#     is_hooked = True
#     for layer_idx, layer in enumerate(tf_layers):
#         if hasattr(layer, "self_attn"):
#             hooked = any(hook is obc_attn_forward_hook for hook in layer.self_attn._forward_hooks.values())
#             is_hooked = is_hooked and hooked
#         else:
#             raise ValueError("Model may have a different name for attention layers")
#     return is_hooked