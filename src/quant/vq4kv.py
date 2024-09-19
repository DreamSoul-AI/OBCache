import torch.nn as nn

from vq.vector_quantize import KVStatesVectorQuantize


class VQ4KV(nn.Module):
    def __init__(self, 
                 num_layers: int = 24,
                 k_bits: int = 8, v_bits: int = 8,
                 embedding_dim: int = 1024,
                 input_dim: int = 1024,
                 l2norm: bool = True, # cosine similarity
                 num_heads: int = 1, # 8 # if greater than 1, apply vq to each head_dim
                 share = True, # whether to share codebook across heads
                 decay: float = 0.995,
                 eps: float = 1e-5,
                 init_method = 'kaiming',
                 random_proj_dim = 0):
        super(VQ4KV, self).__init__()
        
        self.kvqs = nn.ModuleList([
            KVStatesVectorQuantize(
                2**k_bits, embedding_dim, input_dim, l2norm, True, 
                num_heads, share, decay, eps, init_method, random_proj_dim) for _ in range(num_layers)])
        
        self.vvqs = nn.ModuleList([
            KVStatesVectorQuantize(
                2**v_bits, embedding_dim, input_dim, l2norm, True, 
                num_heads, share, decay, eps, init_method, random_proj_dim) for _ in range(num_layers)])

    def forward(self, past_key_values):
        """
        Args:
            past_key_values(Tuple): tuple of `num_layer`# of tuple(`key`, `value`) hidden states
                `key`(Tensor): key state of shape (bsz, num_heads, seq_len, head_dim) 
                `value`(Tensor): value state of shape (bsz, num_heads, seq_len, head_dim)
        
        Returns:
            quant_past_key_values(Tuple): vector quantized kv states
            codes(Tuple): kv states codes
            losses(Tuple): commitment losses
        """
        
        quant_past_key_values = []
        codes, losses = [], []
        for l, (kvq, vvq) in enumerate(zip(self.kvqs, self.vvqs)):
            k, v = past_key_values[l]
            # print(f'Layer: {l+1}', 'k: ', k[0, :2, -1, :4], 'v: ', v[0, :2, -1, :4])
            k_outs, v_outs = kvq(k), vvq(v)

            quant_past_key_values.append( (k_outs['quant_states'], v_outs['quant_states']) )
            codes.append( (k_outs['codes'], v_outs['codes']) )
            losses.append( (k_outs['cm_loss'], v_outs['cm_loss']) )

            # print('k_outs: ', k_outs['quant_states'][0, :2, -1, :4], 'v_outs: ', v_outs['quant_states'][0, :2, -1, :4])
            # print('k_code: ', k_outs['codes'][0, :2, -1], 'v_code: ', v_outs['codes'][0, :2, -1])
            # print('k_loss: ', k_outs['cm_loss'], 'v_loss: ', v_outs['cm_loss'])
            # print()
        return tuple(quant_past_key_values), tuple(codes), tuple(losses)
    

    # def encode(self,):