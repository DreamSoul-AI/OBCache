import random
import torch
import numpy as np

from transformers import AutoTokenizer, AutoModelForCausalLM

from utils_lm.cache_utils import *


def load_model_and_tokenizer( 
                model_name_or_path,
                precision="fp16",
                hf_cache_dir=None,
                flash_attn=False,
                ):

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True, cache_dir=hf_cache_dir)
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, 
                                                 attn_implementation="eager" if not flash_attn else "flash_attention_2",
                                                 torch_dtype=torch.float16 if precision == "fp16" else torch.bfloat16 if precision == "bf16" else torch.float32,
                                                 trust_remote_code=True,
                                                 cache_dir=hf_cache_dir)

    return model, tokenizer


def load_kv_cache(
    model,
    method,
    num_recent_tokens: int = 1024,
    num_special_tokens: int = 1024,
    recent_ratio: float = None,
    special_ratio: float = None,
    use_ptb_window: bool = True, # when False, perturbation window is the entire history
    ptb_is_recent: bool = False,
    decode_evict: bool = True,
    use_pooling: bool = False,
):
    if method == 'sink':
        past_key_values = SinkCache(num_recent_tokens=num_recent_tokens,
                                   num_sink_tokens=num_special_tokens,
                                   recent_ratio=recent_ratio,
                                   sink_ratio=special_ratio)
    elif method == 'cam':
        score_tracker = OBCScoreTracker(model, use_v_score=True, use_k_score=False, p=1, use_act=False)
        past_key_values = CaMCache(score_tracker,
                                   m=32,
                                   evict_method='sink',
                                   num_recent_tokens=num_recent_tokens,
                                   num_sink_tokens=num_special_tokens,)
        
    elif method in ['h2o', 'obc_value_p1', 'obc_value_p2', 'obc_key_p2', 'obc_value_key_p2', 'obc_value_key_p2_wo_cross']:
        if method == 'h2o':
            score_tracker = OBCScoreTracker(model, use_v_score=True, use_k_score=False, p=1, use_act=False,
                                        ptb_window=num_recent_tokens if use_ptb_window else None,
                                        ptb_window_ratio=recent_ratio if use_ptb_window else None,
                                        ptb_is_recent=ptb_is_recent,
                                        use_pooling=use_pooling)
        elif method == 'obc_value_p1':
            score_tracker = OBCScoreTracker(model, use_v_score=True, use_k_score=False, p=1, use_act=True,
                                        ptb_window=num_recent_tokens if use_ptb_window else None,
                                        ptb_window_ratio=recent_ratio if use_ptb_window else None,
                                        ptb_is_recent=ptb_is_recent,
                                        use_pooling=use_pooling)
        elif method == 'obc_value_p2':
            score_tracker = OBCScoreTracker(model, use_v_score=True, use_k_score=False, p=2, use_act=True,
                                        ptb_window=num_recent_tokens if use_ptb_window else None,
                                        ptb_window_ratio=recent_ratio if use_ptb_window else None,
                                        ptb_is_recent=ptb_is_recent,
                                        use_pooling=use_pooling)
        elif method == 'obc_key_p2':
            score_tracker = OBCScoreTracker(model, use_v_score=False, use_k_score=True, p=2, use_act=True,
                                        ptb_window=num_recent_tokens if use_ptb_window else None,
                                        ptb_window_ratio=recent_ratio if use_ptb_window else None,
                                        ptb_is_recent=ptb_is_recent,
                                        use_pooling=use_pooling)
        elif method == 'obc_value_key_p2':
            score_tracker = OBCScoreTracker(model, use_v_score=True, use_k_score=True, p=2, use_act=True,
                                        ptb_window=num_recent_tokens if use_ptb_window else None,
                                        ptb_window_ratio=recent_ratio if use_ptb_window else None,
                                        ptb_is_recent=ptb_is_recent,
                                        use_pooling=use_pooling)
        elif method == 'obc_value_key_p2_wo_cross':
            score_tracker = OBCScoreTracker(model, use_v_score=True, use_k_score=True, p=2, use_act=True, use_cross=False,
                                        ptb_window=num_recent_tokens if use_ptb_window else None,
                                        ptb_window_ratio=recent_ratio if use_ptb_window else None,
                                        ptb_is_recent=ptb_is_recent,
                                        use_pooling=use_pooling)
        
        past_key_values = OBCache(score_tracker=score_tracker,
                                  num_recent_tokens=num_recent_tokens,
                                  num_heavy_tokens=num_special_tokens,
                                  recent_ratio=recent_ratio,
                                  heavy_ratio=special_ratio,
                                  decode_evict=decode_evict)
    
    elif method == 'full':
        past_key_values = None

    return past_key_values

def seed_everything(seed):
    random.seed(seed) 
    np.random.seed(seed) 
    torch.manual_seed(seed) 
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False