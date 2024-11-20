"""KV Cache Real Eviction Implementations"""

import torch

class HeavyHitterOracle:
    """H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models (Neurips '23)"""
    def __init__(
        self,
        hh_size=4, # token budget for heavy hitter tokens
        recent_size=512,
        k_seq_dim=2,
        v_seq_dim=2,
    ):

        self.hh_size = hh_size
        self.recent_size = recent_size
        self.cache_size = hh_size + recent_size
        
        self.k_seq_dim = k_seq_dim
        self.v_seq_dim = v_seq_dim
        self.hh_score = None

    def __call__(self, past_key_values, attn_score_cache):
        """used at each decoding step: maintain kv cache budget and perform pruning"""

        self._update_hh_score(attn_score_cache) # accumulate attn score
        k_hh_recent, v_hh_recent = self.select_hh(past_key_values, num_coming=0)
        return (k_hh_recent, v_hh_recent)

    def evict_for_space(self, past_key_values, num_coming):
        """used at streaming scenario: input is a sequence of tokens with length `num_coming` """
        
        k_hh_recent, v_hh_recent = self.select_hh(past_key_values, num_coming)
        return (k_hh_recent, v_hh_recent)
    
    def select_hh(self, past_key_values, num_coming=0):
        """
        - can only be used in each attention layer, past_key_values is (key_states, value_states) with each shape of (bsz, num_heads, seq_len, head_dim) -> seq_dim = 2
        """
        # pre-filling stage
        if past_key_values is None:
            return None
        
        # kv budget not filled
        seq_len = past_key_values[0].size(self.k_seq_dim)
        if seq_len + num_coming <= self.cache_size: 
            return past_key_values

        bsz, num_heads, _, head_dim = past_key_values[0].shape
        
        # select heavy hitter tokens
        select_hh_scores = self.hh_score[:, :seq_len - self.recent_size + num_coming]
        _, keep_topk = torch.topk(select_hh_scores, self.hh_size, dim=-1)
        keep_topk = keep_topk.sort().values

        # keep recent tokens
        keep_recent = torch.arange(seq_len - self.recent_size + num_coming, seq_len, 
                                   device=keep_topk.device).repeat(keep_topk.shape[0], 1)
        
        # use mask to get hh + recent kv states
        keep_idx = torch.cat([keep_topk, keep_recent], dim=-1)
        mask = torch.zeros(self.hh_score.shape, dtype=torch.bool).to(past_key_values[0].device)
        mask = mask.scatter(-1, keep_idx, 1)

        k_hh_recent = past_key_values[0].squeeze()[mask].view(bsz, num_heads, -1, head_dim)
        v_hh_recent = past_key_values[1].squeeze()[mask].view(bsz, num_heads, -1, head_dim)

        # prune attn scores for evicted tokens
        self.hh_score = self.hh_score[mask].view(num_heads, self.cache_size - num_coming) # in streaming, need to reserve num_coming (next prompt length) additional cache budget 
        return (k_hh_recent, v_hh_recent)

    def _update_hh_score(self, attn_score_cache):
        """
        Args:
            attn_score_cache: Tensor of shape (bsz, num_heads, q_len, kv_len), attention distribution after softmax
        """

        num_new_tokens = attn_score_cache.shape[2]
        
        if self.hh_score is None:
            self.hh_score = attn_score_cache.sum(0).sum(1)
        else:
            attn_score_cache = attn_score_cache.sum(0).sum(1)
            # accumulate previous attn scores
            attn_score_cache[:, :-num_new_tokens] += self.hh_score
            self.hh_score = attn_score_cache

    def _clean_scores(self):
        
        self.hh_score = None
        # hh_score: Tensor of shape (num_heads, kv_len)

def slice2d(x, start, end):
    return x[:, :, start:end, ...]

def slice3d(x, start, end):
    return x[:, :, :, start:end, ...]

def slice1d(x, start, end):
    return x[:, start:end, ...]


class AttentionSink:
    """Efficient Streaming Language Models with Attention Sinks (ICLR '24)"""
    DIM_TO_SLICE = {
        1: slice1d,
        2: slice2d,
        3: slice3d,
    }
    def __init__(
        self,
        start_size=4, # token budget for attention sink tokens
        recent_size=512,
        k_seq_dim=2,
        v_seq_dim=2,
    ):

        self.start_size = start_size
        self.recent_size = recent_size
        self.cache_size = start_size + recent_size
        
        self.k_seq_dim = k_seq_dim
        self.v_seq_dim = v_seq_dim
        self.k_slice = self.DIM_TO_SLICE[k_seq_dim]
        self.v_slice = self.DIM_TO_SLICE[v_seq_dim]

    def __call__(self, past_key_values):
        """used at each decoding step: maintain kv cache budget and perform pruning"""
        
        return self.rolling_kv_sink(past_key_values, num_coming=0)

    def evict_for_space(self, past_key_values, num_coming):
        """used at streaming scenario: input is a sequence of tokens with length `num_coming` """

        return self.rolling_kv_sink(past_key_values, num_coming)
    
    def rolling_kv_sink(self, past_key_values, num_coming=0):
        """
        - when used in each attention layer, past_key_values is (key_states, value_states) with each shape of (bsz, num_heads, seq_len, head_dim) -> seq_dim = 2
        - when used in model forward output, past_key_values is ((key_states, value_states), ... * num_attn_layers) with each shape of (bsz, num_heads, seq_len, head_dim) -> seq_dim = 2
        """
        # pre-filling stage
        if past_key_values is None:
            return None
        
        # model forward output
        if isinstance(past_key_values[0], tuple): 
            seq_len = past_key_values[0][0].size(self.k_seq_dim)

            # kv budget not filled
            if seq_len + num_coming <= self.cache_size: 
                return past_key_values
            
            # keep sink tokens, and recent tokens
            return [
                [
                    torch.cat([
                        self.k_slice(k, 0, self.start_size),
                        self.k_slice(k, seq_len - self.recent_size + num_coming, seq_len)], dim=self.k_seq_dim,
                        ),
                    torch.cat([
                        self.v_slice(v, 0, self.start_size),
                        self.v_slice(v, seq_len - self.recent_size + num_coming, seq_len)], dim=self.v_seq_dim,
                        ),
                ]
                for k, v in past_key_values
            ]
        
        # output at each attention layer
        else:
            seq_len = past_key_values[0].size(self.k_seq_dim)

            # kv budget not filled
            if seq_len + num_coming <= self.cache_size: 
                return past_key_values
            
            k, v = past_key_values
            past_key_values = [
                torch.cat([
                    self.k_slice(k, 0, self.start_size),
                    self.k_slice(k, seq_len - self.recent_size + num_coming, seq_len)], dim=self.k_seq_dim,
                    ),
                torch.cat([
                    self.v_slice(v, 0, self.start_size),
                    self.v_slice(v, seq_len - self.recent_size + num_coming, seq_len)], dim=self.v_seq_dim,
                    ),
            ]
            return past_key_values