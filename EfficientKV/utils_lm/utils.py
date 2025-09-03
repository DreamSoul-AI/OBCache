import torch
import math

from typing import List, Tuple


class OBCScoreTracker:
    def __init__(self,  
                 model,
                 use_v_score=True,
                 use_k_score=True,
                 p=2, 
                 use_act=True,
                 use_cross=True,
                 ptb_window=None, # minimize output perturbation starting from `-ptb_window : ...` tokens
                 ptb_window_ratio=None, # ratio version of ptb_window
                 ptb_is_recent=False, # minimize output perturbation on the most recent ptb_window tokens (need store full attn matrix)
                 use_pooling=False,
                 ):

        self.use_v_score = use_v_score
        self.use_k_score = use_k_score        
        self.p = p
        self.use_act = use_act
        self.use_cross = use_cross
        self.use_pooling = use_pooling
        self.ptb_is_recent = ptb_is_recent

        if ptb_window is not None:
            self.ptb_window = ptb_window
        if ptb_window_ratio is not None:
            self.ptb_window_ratio = ptb_window_ratio
        
        if hasattr(model.config, "num_key_value_heads") and hasattr(model.config, "num_attention_heads"):
            if model.config.num_attention_heads > model.config.num_key_value_heads:
                self.num_key_value_groups = model.config.num_attention_heads // model.config.num_key_value_heads 

        if self.use_v_score:
            self.all_a_normp: List[torch.Tensor] = []         # [(bsz, num_heads, kv_len), ...] or [(bsz, num_heads, q_len, kv_len), ...] when ptb_is_recent=True
            if self.use_act:
                self.all_v_normp: List[torch.Tensor] = []     # [(bsz, num_heads, kv_len), ...]

        if self.use_k_score:
            self.all_k_scores: List[torch.Tensor] = []        # [(bsz, num_heads, kv_len), ...] or [(bsz, num_heads, q_len, kv_len), ...] when ptb_is_recent=True

    @torch.no_grad()
    def retrieve_score(self, layer_idx):
        score = None
        if self.use_v_score:
            score = self.all_a_normp[layer_idx]
            if score.dim() == 4: # sum over q_len
                score = score.sum(dim=-2)
            if self.use_act:
                score = score * self.all_v_normp[layer_idx]

        if self.use_k_score:
            k_score = self.all_k_scores[layer_idx]
            if k_score.dim() == 4: # sum over q_len
                k_score = k_score.sum(dim=-2)
            score = k_score if score is None else (score + k_score)

        return score # [bsz, num_heads, kv_len]

    @torch.no_grad()
    def update(self, A, V, qK, O, Q=None, K=None, layer_idx=0):
        """ Update attention scores and activation norms.
        Args:
            A (tensor): attn_weights of shape [bsz, num_heads, q_len, kv_len+q_len]
            V (tensor): value_states of shape [bsz, num_heads, kv_len+q_len, head_dim]
            qK (tensor): pre-softmax attn_weights of shape [bsz, num_heads, q_len, kv_len+q_len]
            O (tensor): pre-o-proj attn_output of shape [bsz, num_heads, q_len, head_dim]
            layer_idx (int): index of the layer to update
        """
        if A is None and qK is None: # prefill w/ flashattn: manually compute attn_weights (adapted from SnapKV)
            if hasattr(self, 'ptb_window'):
                Q = Q[..., -self.ptb_window:, :]
            qK = torch.matmul(Q, K.transpose(2, 3)) / math.sqrt(Q.size(-1))
            mask = torch.full((Q.size(-2), Q.size(-2)), torch.finfo(qK.dtype).min, device=qK.device)
            mask_cond = torch.arange(mask.size(-1), device=qK.device)
            mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
            mask = mask.to(qK.device)
            attention_mask = mask[None, None, :, :]

            A = qK[:, :, -Q.size(-2):, -Q.size(-2):] + attention_mask
            A = torch.nn.functional.softmax(A, dim=-1, dtype=torch.float32).to(Q.dtype)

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
        if q_len == kv_len and hasattr(self, 'ptb_window'): # prefill
            A = A[..., -self.ptb_window:, :]
        
        if hasattr(self, "num_key_value_groups"): 
            A_g = A.view(bsz, -1, self.num_key_value_groups, A.size(-2), kv_len)       # [bsz, num_kv_heads, num_kv_groups, q_len, kv_len]
            if not self.ptb_is_recent:
                A_normp = A_g.pow(self.p).sum(dim=-2).sum(dim=-2)                      # sum over q_len & num_kv_groups -> [bsz, num_kv_heads, kv_len]
            else:
                A_normp = A_g.pow(self.p).sum(dim=-3)
        else:
            if not self.ptb_is_recent:
                A_normp = A.pow(self.p).sum(-2)                                        # sum over q_len [bsz, num_attn_heads, kv_len]
            else:
                A_normp = A                                                           

        if len(self.all_a_normp) <= layer_idx:
            self.all_a_normp.append(A_normp)
        else:
            prev = self.all_a_normp[layer_idx]
            if not self.ptb_is_recent: # accumulate:  [bsz, num_heads, kv_len] -> [bsz, num_heads, kv_len+q_len]
                A_normp[..., :-q_len] += prev
                self.all_a_normp[layer_idx] = A_normp
            else:                      # concatenate: [bsz, num_heads, kv_len, kv_len] -> [bsz, num_heads, kv_len+q_len, kv_len+q_len]
                prev = prev[..., -self.ptb_window+q_len:, :] # keep only recent ptw_window scores
                prev_pad_col = torch.zeros(
                    prev.shape[:-1] + (q_len,), device=prev.device, dtype=prev.dtype
                )
                prev_extended = torch.cat([prev, prev_pad_col], dim=-1)
                self.all_a_normp[layer_idx] = torch.cat([prev_extended, A_normp], dim=-2)

        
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
        if q_len == kv_len and hasattr(self, 'ptb_window'):
            A = A[..., -self.ptb_window:, :]
            qK = qK[..., -self.ptb_window:, :]
            O = O[..., -self.ptb_window:, :]

        # az_vo: key isolated pruning score
        if hasattr(self, "num_key_value_groups"): 
            A = A.view(bsz, -1, self.num_key_value_groups, A.size(-2), kv_len)     # [bsz, num_kv_heads, num_kv_groups, q_len, kv_len]
            qK = qK.view(bsz, -1, self.num_key_value_groups, A.size(-2), kv_len)
            O = O.view(bsz, -1, self.num_key_value_groups, A.size(-2), O.size(-1)) # [bsz, num_kv_heads, num_kv_groups, q_len, head_dim]
            V = V.unsqueeze(2)                                                # [bsz, num_kv_heads, 1, kv_len, head_dim]

            az = A * qK                                                       # [bsz, num_kv_heads, num_kv_groups, q_len, kv_len]

            # vop = |V_p - O_i|^2 (= ||V_p||^2 + ||O_i||^2 - 2 V_p^T O_i)
            V_sq = (V * V).sum(dim=-1)                      # [bsz, num_kv_heads, 1, kv_len]
            O_sq = (O * O).sum(dim=-1)                      # [bsz, num_kv_heads, num_kv_groups, q_len]
            dot  = torch.einsum('bhgqd,bhgpd->bhgqp', O, V) # [bsz, num_kv_heads, num_kv_groups, q_len, kv_len]
            vop = V_sq[:, :, :, None, :] + O_sq[:, :, :, :, None] - 2.0 * dot

            # az_vo = (A * Z)^2  * |V_p - O_i|^2
            az_vo = az * az * vop
            if not self.ptb_is_recent:
                key_score = az_vo.sum(dim=-2).sum(dim=-2)       # sum over q_len and num_kv_groups [bsz, num_kv_heads, kv_len]
            else:
                key_score = az_vo.sum(dim=-3)                   # sum over num_kv_groups [bsz, num_kv_heads, q_len, kv_len]

            if self.use_v_score and self.use_cross:
                # a2z = A^2 * Z
                a2z = (A.pow(self.p)) * qK                  # [bsz, num_kv_heads, num_kv_groups, q_len, kv_len]

                # vvo = V_p^T (V_p - O_i) = ||V_p||^2 - V_p^T O_i                  
                vvo = V_sq[:, :, :, None, :] - dot          # [bsz, num_kv_heads, num_kv_groups, q_len, kv_len]  
                a2z_vvo = 2.0 * a2z * vvo               

                if not self.ptb_is_recent:
                    kv_cross = a2z_vvo.sum(dim=-2).sum(dim=-2)  # sum over q_len and num_kv_groups -> [bsz, num_kv_heads, kv_len]
                else:
                    kv_cross = a2z_vvo.sum(dim=-3)              # sum over num_kv_groups -> [bsz, num_kv_heads, q_len, kv_len]
            
            else:
                kv_cross = 0                

        else:
            az = A * qK                                             # [bsz, num_heads, q_len, kv_len]

            # vop = |V_p - O_i|^2 (= ||V_p||^2 + ||O_i||^2 - 2 V_p^T O_i)
            V_sq = (V * V).sum(dim=-1)                              # [bsz, num_heads, kv_len]
            O_sq = (O * O).sum(dim=-1)                              # [bsz, num_heads, q_len]
            dot  = torch.einsum('bhqd,bhpd->bhqp', O, V)            # [bsz, num_heads, q_len, kv_len]
            vop = V_sq[:, :, None, :] + O_sq[:, :, :, None] - 2.0 * dot 

            # az_vo = (A * Z)^2  * |V_p - O_i|^2
            az_vo = az * az * vop
            if not self.ptb_is_recent:
                key_score = az_vo.sum(dim=-2)                           # sum over q_len [bsz, num_heads, kv_len]
            else:
                key_score = az_vo

            if self.use_v_score and self.use_cross:
                # a2z = A^2 * Z
                a2z = (A.pow(self.p)) * qK

                # vvo = V_p^T (V_p - O_i)                                
                vvo = V_sq[:, :, None, :] - dot                     # [bsz, num_heads, q_len, kv_len]          
                a2z_vvo = 2.0 * a2z * vvo
                if not self.ptb_is_recent:
                    kv_cross = a2z_vvo.sum(dim=-2)                      # sum over q_len [bsz, num_heads, kv_len]
                else:
                    kv_cross = a2z_vvo

            else:
                kv_cross = 0

        key_score = key_score + kv_cross                                             
        if len(self.all_k_scores) <= layer_idx:
            self.all_k_scores.append(key_score)
        else:
            prev_key_score = self.all_k_scores[layer_idx]
            if not self.ptb_is_recent: # accumulate:  [bsz, num_heads, kv_len] -> [bsz, num_heads, kv_len+q_len]
                key_score[..., :-q_len] += prev_key_score
                self.all_k_scores[layer_idx] = key_score
            else:                      # concatenate: [bsz, num_heads, kv_len, kv_len] -> [bsz, num_heads, kv_len+q_len, kv_len+q_len]
                prev_key_score = prev_key_score[..., -self.ptb_window+q_len:, :] # keep only recent ptw_window scores
                prev_key_score_pad_col = torch.zeros(
                    prev_key_score.shape[:-1] + (q_len,), device=prev_key_score.device, dtype=prev_key_score.dtype
                )
                prev_key_score_extended = torch.cat([prev_key_score, prev_key_score_pad_col], dim=-1)
                self.all_k_scores[layer_idx] = torch.cat([prev_key_score_extended, key_score], dim=-2)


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
        if self.use_pooling:
            score_to_select = torch.nn.functional.max_pool1d(score_to_select, kernel_size=5, padding=2, stride=1)
        _, keep_topk_idx = torch.topk(score_to_select, num_heavy_tokens, dim=-1)
        keep_topk_idx = keep_topk_idx.sort().values        # [bsz, num_heads, num_heavy_tokens]

        # update scores: remove evicted columns
        if self.use_v_score:
            self.all_a_normp[layer_idx] = take_gather(self.all_a_normp[layer_idx], keep_topk_idx, recent_cutoff, gather_dim=-1)

            if self.use_act:
                self.all_v_normp[layer_idx] = take_gather(self.all_v_normp[layer_idx], keep_topk_idx, recent_cutoff, gather_dim=-1)
    
        if self.use_k_score:
            self.all_k_scores[layer_idx] = take_gather(self.all_k_scores[layer_idx], keep_topk_idx, recent_cutoff, gather_dim=-1)

        return keep_topk_idx
    
    def reset(self):
        if self.use_v_score:
            self.all_a_normp.clear()
            if self.use_act:
                self.all_v_normp.clear()
        
        if self.use_k_score:
            self.all_k_scores.clear()


def take_gather(buf, keep_topk_idx, recent_cutoff, gather_dim=-2):
    """
    Args: 
        buf: [bsz, heads, (...), seq_len, (...)]
        keep_topk_idx: [bsz, heads, num_hh]
        recent_cutoff: int
    """    
    if gather_dim == -1: 
        if buf.dim() == keep_topk_idx.dim():
            # buf: [bsz, heads, seq_len] for accumulative scores
            select_buf = buf[..., :recent_cutoff]                                         # [bsz, heads, recent_cutoff]
            keep_recent = buf[..., recent_cutoff:]                                        # [bsz, heads, num_recent]
        elif buf.dim() == keep_topk_idx.dim() + 1:
            # buf: [bsz, heads, q_len, seq_len] for scores (before accumulation)
            select_buf = buf[..., :recent_cutoff]                                         # [bsz, heads, q_len, recent_cutoff]
            keep_recent = buf[..., recent_cutoff:]                                        # [bsz, heads, q_len, num_recent]
            keep_topk_idx = keep_topk_idx.unsqueeze(-2).expand(-1, -1, buf.size(-2), -1)  # [bsz, heads, q_len, num_hh]

    elif gather_dim == -2: # buf: [bsz, heads, seq_len, head_dim] for kv
        select_buf = buf[..., :recent_cutoff, :]                                          # [bsz, heads, recent_cutoff, head_dim]
        keep_recent = buf[..., recent_cutoff:, :]                                         # [bsz, heads, num_recent, head_dim]
        keep_topk_idx = keep_topk_idx.unsqueeze(-1).expand(-1, -1, -1, buf.size(-1))      # [bsz, heads, num_hh, head_dim]

    else:
        raise ValueError(f"gather_dim {gather_dim} not supported")


    hh = torch.gather(select_buf, dim=gather_dim, index=keep_topk_idx)                # [bsz, heads, num_hh, ...]
    return torch.cat([hh, keep_recent], dim=gather_dim)                               # [bsz, heads, num_hh + num_recent, ...]