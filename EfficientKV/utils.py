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
    method,
    num_recent_tokens: int = 1024,
    num_special_tokens: int = 1024,
    recent_ratio: float = None,
    special_ratio: float = None,
    decode_evict: bool = True,   # whether to evict during decoding
    ptb_is_recent: bool = False, # when True, the ptb_window is always the most recent tokens
):
    if method == 'sink':
        past_key_values = SinkCache(num_recent_tokens=num_recent_tokens,
                                   num_sink_tokens=num_special_tokens,
                                   recent_ratio=recent_ratio,
                                   sink_ratio=special_ratio)
    elif method == 'cam':
        score_tracker = OBCScoreTracker(use_v_score=True, use_k_score=False, p=1, use_act=False)
        past_key_values = CaMCache(score_tracker,
                                   m=32,
                                   evict_method='sink',
                                   num_recent_tokens=num_recent_tokens,
                                   num_sink_tokens=num_special_tokens,)
        
    elif method in ['h2o', 'h2o+ptb_window', 'h2o+maxpool', 'h2o+avgpool', 'snapkv',
                    'obc_value_p1', 'obc_value_p1+maxpool', 'obc_value_p1+avgpool',
                    'obc_value_p2', 'obc_value_p2+maxpool', 'obc_value_p2+avgpool',
                    'obc_key_p2', 'obc_key_p2+maxpool', 'obc_key_p2+avgpool',
                    'obc_value_key_p2', 'obc_value_key_p2+maxpool', 'obc_value_key_p2+avgpool',
                    'obc_value_key_p2_wo_cross']:
        if method.startswith('h2o'):
            use_v_score = True; use_k_score = False; use_cross = False 
            p = 1; use_act = False
            use_ptb_window = "ptb_window" in method
            pool_fn = "maxpool" if "maxpool" in method else "avgpool" if "avgpool" in method else None
        
        elif method.startswith('snapkv'):
            use_v_score = True; use_k_score = False; use_cross = False 
            p = 1; use_act = False
            use_ptb_window = True
            pool_fn = "maxpool"

        elif method.startswith('obc_value'):
            use_v_score = True; use_act = True; use_ptb_window = True
            if "key" in method:
                use_k_score = True
                use_cross = True if "wo_cross" not in method else False
            else:
                use_k_score = False
                use_cross = False
            
            p = 1 if 'p1' in method else 2
            pool_fn = "maxpool" if "maxpool" in method else "avgpool" if "avgpool" in method else None
        
        elif method.startswith('obc_key'):
            use_v_score = False; use_k_score = True; use_cross = False 
            p = 2; use_act = True
            use_ptb_window = True
            pool_fn = "maxpool" if "maxpool" in method else "avgpool" if "avgpool" in method else None

        
        score_tracker = OBCScoreTracker(use_v_score=use_v_score,
                                        use_k_score=use_k_score,
                                        use_cross=use_cross,
                                        p=p,
                                        use_act=use_act,
                                        ptb_window=num_recent_tokens if use_ptb_window else None,
                                        ptb_window_ratio=recent_ratio if use_ptb_window else None,
                                        ptb_is_recent=ptb_is_recent,
                                        pool_fn=pool_fn)
        past_key_values = OBCache(score_tracker=score_tracker,
                                  num_recent_tokens=num_recent_tokens,
                                  num_heavy_tokens=num_special_tokens,
                                  recent_ratio=recent_ratio,
                                  heavy_ratio=special_ratio,
                                  decode_evict=decode_evict)
        past_key_values.method = method

    elif method == 'full':
        past_key_values = None

    else:
        raise ValueError(f"Unknown kv_cache method: {method}")

    return past_key_values

def seed_everything(seed):
    random.seed(seed) 
    np.random.seed(seed) 
    torch.manual_seed(seed) 
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False