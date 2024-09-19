import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Literal

from .base import _BaseVectorQuantize
from .utils.init import vq_init_forward_hook

class KVStatesVectorQuantize(nn.Module):
    def __init__(self, 
                 num_codewords: int, 
                 embedding_dim: int,
                 input_dim: int,
                 l2norm: bool, # cosine similarity
                 ema: bool = True, 
                 num_heads: int = 1, # if greater than 1, apply vq to each head_dim
                 share = True, # whether to share codebook across heads
                 decay: float = 0.995,
                 eps: float = 1e-5,
                 init_method: Literal['kaiming', 'kmeans', 'random_fill'] = 'kaiming',
                 random_proj_dim: int = 0, # random projection
                 ) -> None:
        super().__init__()

        # # latent dimension reduction (DEPRECATED)
        # if input_dim != embedding_dim:
        #     self.down_proj = nn.Linear(input_dim, embedding_dim, bias=False)
        #     self.up_proj = nn.Linear(embedding_dim, input_dim, bias=False)
        embedding_dim = input_dim // num_heads
        # exponential moving average
        # if ema: 
        if share:
            self.vq = VectorQuantizeEMA(num_codewords, embedding_dim, decay, eps, l2norm, random_proj_dim)
        # else:
        #     self.vq = nn.ModuleList([VectorQuantizeEMA(num_codewords, embedding_dim, decay, eps, l2norm, random_proj_dim) for _ in range(num_heads)])
        # else: (DEPRECATED)
        #     self.vq = VectorQuantize(num_codewords, embedding_dim, l2norm, random_proj_dim)

        if init_method != 'kaiming':
            self.register_buffer('vq_initialized', torch.zeros(1))
            self.register_forward_hook(vq_init_forward_hook)
            self.init_method = init_method

    def forward(self, past_key_value):
        """ Compress Attention KV Cache with Vector Quantization
        Args:
            past_key_value (Tensor): key/value states of shape (bsz, num_heads, seq_len, head_dim) 
        
        Returns:
            --dict--
                codes: quantized codebook indices
                z_e: input (projected) key/value states (equiv to `kv_states` when `input_dim` == `embedding_dim`)
                z_q: quantized latents
                quant_states: quantized key/value states (equiv to `z_q` when `input_dim` == `embedding_dim`)
                cm_loss: commitment loss 
                cb_loss: codebook loss (only when `ema` is False)
        """

        # z_e = self.down_proj(kv_states) if hasattr(self, 'down_proj') else kv_states
        z_e = past_key_value
        outputs = self.vq(z_e)
        quant_states = outputs['z_q']
        # quant_states = self.up_proj(outputs['z_q']) if hasattr(self, 'up_proj') else outputs['z_q']
        
        outputs['quant_states'] = quant_states
        outputs['z_e'] = z_e
        return outputs

    @torch.no_grad()
    def encode(self, kv_states):
        """encode to code indices"""
        z_e = self.down_proj(kv_states) if hasattr(self, 'down_proj') else kv_states
        return self.vq.encode(z_e)

    @torch.no_grad()
    def decode(self, codes):
        """decode from code indices"""
        z_q = self.vq.decode(codes)
        quant_states = self.up_proj(z_q) if hasattr(self, 'up_proj') else z_q
        return quant_states


class VectorQuantizeEMA(_BaseVectorQuantize):
    def __init__(self, 
                 num_codewords: int, 
                 embedding_dim: int, 
                 decay: float = 0.99,
                 eps: float = 1e-5,
                 l2norm: bool = False,
                 random_proj_dim: int = 0,
                 process_fns: tuple = (None, None)
                 ):
        
        super().__init__(num_codewords, embedding_dim, l2norm, random_proj_dim, process_fns)

        self.decay, self.eps = decay, eps

        embedding = nn.init.kaiming_normal_(torch.randn(self.num_codewords, self.embedding_dim,))
        self.register_buffer('embedding', embedding)
        self.register_buffer('cluster_size', torch.zeros(self.num_codewords)) # (num_codewords, )
        self.register_buffer('embedding_mean', embedding.clone()) # (num_codewords, embedding_dim)

    def forward(self, z):

        z_e = self.pre_process(z)

        with torch.no_grad():
            q = self.dist_func(z_e, self.embedding)

        z_q = F.embedding(q, self.embedding)

        cm_loss = F.mse_loss(z_q.detach(), z_e)

        if self.training:
            self.ema_update(z_e, q)
            # z_q = ste(z_e, z_q)

        z_q = self.post_process(z_q)

        return {
            "z_q": z_q,
            "cm_loss": cm_loss,
            "codes": q 
        }
    
    @torch.no_grad()
    def encode(self, z):
        """
        Quantize input vector to codes

        Args:
            z (Tensor): input vector with shape (Bsz, *, dim)
            codebook (Tensor): embedding with shape (num_codewords, embedding_dim)
        """

        z_e = self.pre_process(z)

        return self.dist_func(z_e, self.embedding)
    
    @torch.no_grad()
    def decode(self, q):
        """
        Retrieve code-vectors from codes

        Args:
            q (Tensor): discrete indices with shape (Bsz, *)
        """

        z_q = F.embedding(q, self.embedding)

        return self.post_process(z_q)
    
    @torch.no_grad()
    def ema_update(self, z_e, indices):
        """
        Update codebook with exponetial moving average

        Args:
            z_e (Tensor): latent with shape (Bsz, *, embedding_dim)
            indices (Tensor): discrete indices with shape (Bsz, *) 
        """

        z_e = z_e.view(-1, z_e.size(-1))
        indices = indices.view(-1)

        usage_onehot = F.one_hot(indices, self.num_codewords).type(z_e.dtype)
        self.cluster_size.data.mul_(self.decay).add_(usage_onehot.sum(0), alpha=1-self.decay)

        embedding_sum = usage_onehot.t() @ z_e
        self.embedding_mean.data.mul_(self.decay).add_(embedding_sum, alpha=1-self.decay)
        
        n = self.cluster_size.sum()
        cluster_size = (
                (self.cluster_size + self.eps) / (n + self.num_codewords * self.eps) * n
        )
        embedding_normalized = self.embedding_mean / cluster_size.unsqueeze(1)
        self.embedding.data.copy_(embedding_normalized)

class VectorQuantize(_BaseVectorQuantize):
    def __init__(self, 
                 num_codewords: int, 
                 embedding_dim: int,
                 l2norm: bool = False,
                 random_proj_dim: int = 0,
                 process_fns: tuple = (None, None)
                 ):
        
        super().__init__(num_codewords, embedding_dim, l2norm, random_proj_dim, process_fns)

        self.embedding = nn.Embedding(num_codewords, embedding_dim)
        init_embedding(self.embedding)

    @torch.no_grad()
    def encode(self, z):
        """
        Quantize input vector to codes

        Args:
            z (Tensor): input vector with shape (Bsz, *, dim)
            codebook (Tensor): embedding with shape (num_codewords, embedding_dim)
        """

        z_e = self.pre_process(z)

        return self.dist_func(z_e, self.embedding.weight)
    
    @torch.no_grad()
    def decode(self, q):
        """
        Retrieve code-vectors from codes

        Args:
            q (Tensor): discrete indices with shape (Bsz, *)
        """

        z_q = F.embedding(q, self.embedding.weight)

        return self.post_process(z_q)

    def forward(self, z):

        z_e = self.pre_process(z)

        with torch.no_grad():
            q = self.dist_func(z_e, self.embedding.weight)

        z_q = F.embedding(q, self.embedding.weight)

        cm_loss = F.mse_loss(z_q.detach(), z_e, reduction="none").mean([2]) # loss of shape (Bsz, L)
        cb_loss = F.mse_loss(z_q, z_e.detach(), reduction="none").mean([2]) # loss of shape (Bsz, L)

        if self.training:
            z_q = ste(z_e, z_q)

        z_q = self.post_process(z_q)

        return {
            "z_q": z_q,
            "cb_loss": cb_loss,
            "cm_loss": cm_loss,
            "codes": q 
        }

def ste(z_e, z_q):
    """skip gradients from z_q to z"""

    z_q = z_e + (z_q - z_e).detach()

    return z_q


def init_embedding(codebook: nn.Embedding):
    nn.init.kaiming_normal_(codebook.weight)
