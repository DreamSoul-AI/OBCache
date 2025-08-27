import math
from typing import List, Optional, Tuple, Union

import torch
from torch import nn

from transformers.cache_utils import Cache, DynamicCache
from transformers.models.llama.modeling_llama import repeat_kv, apply_rotary_pos_emb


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

        if position_embeddings is None:
            cos, sin = self.rotary_emb(value_states, position_ids)
        else:
            cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
        
        ## 1. additionally store pre-softmax attn_weights
        if not isinstance(past_key_value, DynamicCache):
            if past_key_value.score_tracker.use_k_score:
                qK = attn_weights.detach()  # [bsz, num_heads, q_len, kv_len]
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
        if not isinstance(past_key_value, DynamicCache):
            if past_key_value.score_tracker.use_k_score:
                O = attn_output.detach()   # [bsz, num_heads, q_len, head_dim]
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

        if not isinstance(past_key_value, DynamicCache):
            past_key_value.score_tracker.update(
                 A  = attn_weights.detach(),
                 V  = past_key_value.value_cache[self.layer_idx].detach(),
                 qK = qK,
                 O  = O, 
                 layer_idx = self.layer_idx,                
            )
            kv_len = key_states.size(-2)
            decode_evict = getattr(past_key_value, "decode_evict", True)
            if (kv_len == q_len) or decode_evict:
                past_key_value.evict(self.layer_idx)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value


def llama_attention_forward_autodiff(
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

        if position_embeddings is None:
            cos, sin = self.rotary_emb(value_states, position_ids)
        else:
            cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        
        Q_for_ad = query_states    # no detach
        K_for_ad = key_states      # no detach
        V_for_ad = value_states    # no detach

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

        
        # Save *non-detached* attention & pre-o-proj output for verification
        A_for_ad = attn_weights
        O_for_ad = attn_output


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

        self.verifier = AutoDiffScoreVerifier(scale_dk=True)
        res = self.verifier.verify(
            Q=Q_for_ad,
            K=K_for_ad,
            V=V_for_ad,
            attn_mask=attention_mask
        )
        self.verifier.report(res)
            

        if not output_attentions:
            attn_weights = None
        1/0
        return attn_output, attn_weights, past_key_value




import torch
import math
from dataclasses import dataclass

@dataclass
class AutoDiffResults:
    S_value_ad: torch.Tensor
    S_key_ad: torch.Tensor
    S_cross_ad: torch.Tensor
    S_value_formula: torch.Tensor
    S_key_formula: torch.Tensor
    S_cross_formula: torch.Tensor

class AutoDiffScoreVerifier:
    """
    Verifies OBD scores via directional second derivatives using PyTorch autograd.
    Shapes use your attention convention:
      Q,K,V: [B, H, T, D] with D = d_k for Q/K and D = d_v for V (LLaMA uses same head_dim, ok)
      A: [B, H, T_q, T_k]
      O: [B, H, T_q, D]
    We verify per (batch, head, key_index p). Vectorized over (B,H).
    """

    def __init__(self, scale_dk: bool = True):
        self.scale_dk = scale_dk

    @staticmethod
    def _softmax_logits(Q, K, dk, attn_mask=None):
        # Q,K: [B,H,Tq,D], [B,H,Tk,D]
        logits = torch.matmul(Q, K.transpose(-2, -1))
        if dk:
            logits = logits / math.sqrt(dk)
        if attn_mask is not None:
            logits = logits + attn_mask[..., :K.size(-2)]
        A = torch.softmax(logits, dim=-1)
        return A

    def _make_O(self, Q, K, V, dk, attn_mask=None):
        A = self._softmax_logits(Q, K, dk, attn_mask)
        O = torch.matmul(A, V)
        return O, A

    def _directional_second_derivative(self, E, vars_tuple, dirs_tuple):
        """
        Given scalar E(vars), compute d^2/dε^2 E(vars + ε*dir) at ε=0:
        = sum_i ⟨H_i, dir_i⟩ where H is the Hessian-vector product of each var block.
        Implementation: grad1 = ∂E/∂vars (create_graph=True)
                        phi  = Σ ⟨grad1_i, dir_i⟩
                        grad2 = ∂phi/∂vars
                        return Σ ⟨grad2_i, dir_i⟩
        """
        grad1 = torch.autograd.grad(E, vars_tuple, create_graph=True, retain_graph=True)
        print(len(grad1), grad1[0][0, :2, :5, 0])
        phi = sum((g * d).sum() for g, d in zip(grad1, dirs_tuple))
        print("phi:", phi)
        grad2 = torch.autograd.grad(phi, vars_tuple, retain_graph=True)
        print(len(grad2), grad2[0][0, :2, :5, 0])
        d2 = sum((g2 * d).sum() for g2, d in zip(grad2, dirs_tuple))
        print("d2:", d2)
        return d2

    def verify(self, Q, K, V, attn_mask=None):
        """
        Inputs must require_grad for K,V when computing curvature.
        Returns per-(B,H,Tk) scores.
        """
        B, H, Tq, Dk = Q.shape
        Tk = K.size(-2)
        Dv = V.size(-1)
        dk_scale = Dk if self.scale_dk else None
        print("Q: ", Q.shape, "K:", K.shape, "V:", V.shape, "dk_scale:", dk_scale)

        # Baseline O and fixed target O (stopgrad) so E(base)=0
        O_base, A_base = self._make_O(Q, K, V, dk_scale, attn_mask)
        O_target = O_base.detach()  # treat baseline as "ground truth"

        # Define E(K,V) = || O*(K,V) - O_target ||^2
        def E_of(K_, V_):
            O_star, _ = self._make_O(Q, K_, V_, dk_scale, attn_mask)
            return torch.sum((O_star - O_target)**2)

        # Prepare outputs
        S_value_ad   = torch.zeros(B, H, Tk, device=K.device, dtype=K.dtype)
        S_key_ad     = torch.zeros_like(S_value_ad)
        S_cross_ad   = torch.zeros_like(S_value_ad)
        S_value_form = torch.zeros_like(S_value_ad)
        S_key_form   = torch.zeros_like(S_value_ad)
        S_cross_form = torch.zeros_like(S_value_ad)

        # Ensure grad
        K = K.clone().requires_grad_(True)
        V = V.clone().requires_grad_(True)

        # Compute some reusable tensors for formulas
        # A and O at baseline:
        A = A_base.detach()  # formula uses values, not gradients
        O = O_base.detach()  # [B,H,Tq,Dv]
        Z = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(Dk)  # scaled logits at baseline

        # Loop over key indices p; vectorization over (B,H)
        eye_Tk = torch.eye(Tk, device=K.device, dtype=K.dtype)

        for p in range(Tk):
            # Directions: dV has only row p; dK has only row p
            # Shapes: K,V: [B,H,Tk,D], so row-selector mask:
            row_mask = eye_Tk[p].view(1,1,Tk,1)  # broadcast

            dV = (-V.detach()) * row_mask     # -V_p at row p, zeros elsewhere
            dK = (-K.detach()) * row_mask     # -K_p at row p, zeros elsewhere

            # VALUE curvature: d = (0, dV)
            E = E_of(K, V)
            print("V part")
            d2_val = self._directional_second_derivative(E, (K, V), (torch.zeros_like(K), dV))
            S_value_ad[..., p] = 0.5 * d2_val  # Taylor: 0.5 * d^T H d

            # KEY curvature: d = (dK, 0)
            print("K part")
            d2_key = self._directional_second_derivative(E, (K, V), (dK, torch.zeros_like(V)))
            S_key_ad[..., p] = 0.5 * d2_key

            # BOTH curvature for cross: d = (dK, dV)
            print("Cross part")
            d2_both = self._directional_second_derivative(E, (K, V), (dK, dV))
            # cross = 0.5*( both - key - value )
            S_cross_ad[..., p] = 0.5 * (d2_both - d2_key - d2_val)

            # ===== Closed-form formulas (your derivations) =====

            # Value:  || A_{:,p} ||^2 * || V_p ||^2
            A_col_p = A[..., :, p]                    # [B,H,Tq]
            V_row_p = V.detach()[..., p, :]           # [B,H,Dv]
            S_value_form[..., p] = (A_col_p**2).sum(dim=-1) * (V_row_p**2).sum(dim=-1)
            print("V part formula: ", S_value_form[..., p])

            # Key: sum_i A_{ip}^2 Z_{ip}^2 || V_p - O_i ||^2
            Z_ip = Z[..., :, p]                       # [B,H,Tq]
            diff = V_row_p.unsqueeze(-2) - O          # [B,H,Tq,Dv]
            S_key_form[..., p] = torch.sum( (A_col_p**2) * (Z_ip**2) * (diff**2).sum(dim=-1), dim=-1 )
            print("K part formula: ", S_key_form[..., p])

            # Cross: 2 * sum_i A_{ip}^2 * Z_{ip} * ( ||V_p||^2 - V_p·O_i )
            V_norm2 = (V_row_p**2).sum(dim=-1, keepdim=True)   # [B,H,1]
            V_dot_O = torch.sum(V_row_p.unsqueeze(-2) * O, dim=-1)  # [B,H,Tq]
            S_cross_form[..., p] = 2.0 * torch.sum( (A_col_p**2) * Z_ip * (V_norm2 - V_dot_O), dim=-1 )
            print("Cross part formula: ", S_cross_form[..., p])
            1/0

        return AutoDiffResults(
            S_value_ad=S_value_ad, S_key_ad=S_key_ad, S_cross_ad=S_cross_ad,
            S_value_formula=S_value_form, S_key_formula=S_key_form, S_cross_formula=S_cross_form
        )

    @staticmethod
    def report(res: AutoDiffResults, eps: float = 1e-6, name: str = "Scores"):
        def rel_err(a, b):
            denom = b.abs().clamp_min(eps)
            return ( (a - b).abs() / denom ).nan_to_num()
        print(res.S_value_ad[0, 0], res.S_value_formula[0, 0])
        print(res.S_key_ad[0, 0], res.S_key_formula[0, 0])
        print(res.S_cross_ad[0, 0], res.S_cross_formula[0, 0])

        rv = rel_err(res.S_value_ad, res.S_value_formula)
        rk = rel_err(res.S_key_ad,   res.S_key_formula)
        rc = rel_err(res.S_cross_ad, res.S_cross_formula)
        print(f"[{name}] relerr value: mean={rv.mean().item():.3e}, max={rv.max().item():.3e}")
        print(f"[{name}] relerr key  : mean={rk.mean().item():.3e}, max={rk.max().item():.3e}")
        print(f"[{name}] relerr cross: mean={rc.mean().item():.3e}, max={rc.max().item():.3e}")