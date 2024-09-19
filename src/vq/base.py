import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Literal

class _BaseVectorQuantize(nn.Module):
    """Base vector quantization layer"""
    def __init__(self,
                 num_codewords: int,
                 embedding_dim: int,
                 l2norm: bool,
                 random_proj_dim: int = 0,
                 process_fns: tuple = (None, None),
                 ) -> None:
        super().__init__()
        
        self.num_codewords = num_codewords
        self.embedding_dim = embedding_dim

        if random_proj_dim != 0:
            rand_proj = torch.empty(embedding_dim, random_proj_dim)
            nn.init.xavier_normal_(rand_proj)
            self.register_buffer('rand_proj', rand_proj)
        
        self.l2norm = l2norm

        if callable(process_fns[0]): self.pre_process_fn = process_fns[0]
        if callable(process_fns[1]): self.post_process_fn = process_fns[1]

    def encode(self, z_e):

        raise NotImplementedError
    
    def decode(self, q):

        raise NotImplementedError
    
    def pre_process(self, z):
        if hasattr(self, 'pre_process_fn'): 
            return self.pre_process_fn(z)
        return z
    
    def post_process(self, z_q):
        if hasattr(self, 'post_process_fn'): 
            return self.post_process_fn(z_q)
        return z_q
    
    def dist_func(self, z_e, codebook):
        """
        Computes euclidean/cosine distance between z and each codewords in codebook
        
        Args:
            z_e (Tensor): latent with shape (bsz, ..., embedding_dim)
            codebook (Tensor): embedding weight tensor with shape (num_codewords, embedding_dim)
            
        Returns:
            codes (Tensor): discrete embedding indices for nearest codewords with shape (bsz, *)
        """
        z_e_shape = z_e.shape
        z_e = z_e.view(-1, z_e_shape[-1])

        if hasattr(self, 'rand_proj'):
            z_e = z_e @ self.rand_proj
            codebook = codebook @ self.rand_proj

        if self.l2norm:
            z_e = F.normalize(z_e, dim=-1)
            codebook = F.normalize(codebook, dim=-1)

        dists = (
            z_e.pow(2).sum(dim=-1, keepdim=True) + \
            codebook.pow(2).sum(dim=-1, keepdim=True).t() - \
            2 * torch.einsum('nd,md->nm', z_e, codebook)
        ) # (*, num_codewords)

        codes = dists.min(-1).indices.view(*z_e_shape[:-1])
        return codes
    