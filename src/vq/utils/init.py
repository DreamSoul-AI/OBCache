import torch
import torch.nn as nn
import warnings


@torch.no_grad()
def vq_init_forward_hook(self, input, output):
    """ VQ forward hook: to initialize codebook from data """
    
    if (not self.training) or (self.vq_initialized.item() == 1):
        return  # no initialization during inference

    z_e = output['z_e']  # (bsz, seq_len, dim)
    if self.init_method == 'kmeans':
        kmeans_init = True
    elif self.init_method == 'random_fill':
        kmeans_init = False

    codebook_weight = sample_centroids(z_e, self.vq.codebook_size, kmeans_init)

    if isinstance(self.vq.embedding, nn.Embedding):
        self.vq.embedding.weight.data = codebook_weight
    elif isinstance(self.vq.embedding, torch.Tensor):  # Corrected from torch.tensor
        self.vq.embedding = codebook_weight

    self.vq_initialized.fill_(1)  # set boolean flag
    return

@torch.no_grad()
def sample_centroids(z_e, codebook_size, use_kmeans=False):
    """Create and initialize codebook one-time from z_e.

    Args: 
        z_e (Tensor): Encoded embedding tensor of shape (bsz, seq_len, dim)
        codebook_size (int): Number of codewords
        use_kmeans (bool): Whether to sample centroids using k-means

    Returns: 
        new_codes (Tensor): Data-dependent codebook weight, tensor of shape (codebook_size, dim)
    """

    z_e = z_e.reshape(-1, z_e.size(-1))  # Reshape to (bsz*seq_len, dim)
    
    if codebook_size >= z_e.size(0):
        e_msg = f'\nCodebook size > warmup samples: {codebook_size} vs {z_e.size(0)}. ' + \
                'Recommended to decrease the codebook size or increase batch size.'
        warnings.warn(e_msg)
        
        # Repeat until it fits and add noise
        repeat = 1 + codebook_size // z_e.shape[0]
        new_codes = z_e.detach().repeat(repeat, 1)[:codebook_size]  # Corrected from .tile() to .repeat()
        new_codes += 1e-3 * torch.randn_like(new_codes)  # Add noise
        print("Init codebook weights from data [random filling]")
    else:
        # More warmup samples than codebook size; subsample data
        if use_kmeans:
            from torchpq.clustering import KMeans
            kmeans = KMeans(n_clusters=codebook_size, distance='euclidean', init_mode="kmeans++")
            kmeans.fit(z_e.T.contiguous())
            new_codes = kmeans.centroids.T
            print("Init codebook weights from data [kmeans]")
        else:
            indices = torch.randint(low=0, high=z_e.size(0), size=(codebook_size,))  # Fixed high range
            indices = indices.to(z_e.device)
            new_codes = torch.index_select(z_e, 0, indices).detach()
            print("Init codebook weights from data [random filling]")

    return new_codes
