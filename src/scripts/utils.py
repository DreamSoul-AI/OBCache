import torch, argparse, yaml, random, os
import numpy as np

from models import OPTAttentionVQ
from vq import VectorQuantizeEMA

def prepare_vqllm_for_training(model):
    """
    Ensures all original LLM weights in evaluation mode (no gradient), 
    while leaving k_vq and v_vq modules in training mode. [currently only supports OPT]

    Args:
        model: The modified LLM.
    """
    for name, module in model.named_modules():
        if 'k_vq' not in name and 'v_vq' not in name:
            module.eval()
            for param in module.parameters():
                param.requires_grad = False
        elif name.endswith('k_vq') or name.endswith('v_vq'):
            # Ensure that k_vq and v_vq modules are in train mode and their parameters are trainable
            module.train()
            is_ema = isinstance(module.vq, VectorQuantizeEMA)
            for name, param in module.named_parameters():
                if not (is_ema and name == 'vq.embedding'):
                    param.requires_grad = True

def save_kvvq(model, save_path, save_name):
    kv_vq_state_dict = {}
    # Iterate through the model to find k_vq and v_vq modules
    for name, module in model.named_modules():
        if isinstance(module, OPTAttentionVQ):
            for param_name, param in module.named_parameters(recurse=False):
                if 'k_vq' in param_name or 'v_vq' in param_name:
                    kv_vq_state_dict[f"{name}.{param_name}"] = param.data

            # for ema vqs
            for buffer_name, buffer in module.named_buffers(recurse=False):
                if 'k_vq' in buffer_name or 'v_vq' in buffer_name:
                    kv_vq_state_dict[f"{name}.{buffer_name}"] = buffer
    
    if not os.path.exists(save_path): os.makedirs(save_path)
    vq_save_path = f"{save_path}/{save_name}"
    torch.save(kv_vq_state_dict, vq_save_path)
    print(f"k_vq and v_vq modules have been saved to {vq_save_path}")

def load_kvvq(model, model_state_dict, kvvq_save_path):

    kvvq_state_dict = torch.load(kvvq_save_path, map_location='cpu')
    model.load_state_dict(
        {**model_state_dict, **kvvq_state_dict}, 
    )
    return model

def prepare_wandb_logs(split: str, log_stats: dict):
    """add split information, e.g., train.ce_loss"""
    modify_key = lambda k: f"{split}.{k}" 
    modify_stats = {}
    for key, value in log_stats.items():
        modify_stats[modify_key(key)] = value
    return modify_stats

def dict2namespace(config):
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict):
            new_value = dict2namespace(value)
        else:
            new_value = value
        setattr(namespace, key, new_value)
    return namespace

def namespace2dict(namespace):
    result = {}
    for key, value in vars(namespace).items():
        if isinstance(value, argparse.Namespace):
            result[key] = namespace2dict(value)
        else:
            result[key] = value
    return result

def read_yaml(pth):
    with open(pth, 'r') as f:
        config = yaml.safe_load(f)
    return config

def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)

def log_kvcache_vq_loss(kv_losses=None, past_key_values=None):
    """ log vq losses """
    if kv_losses is not None: k_losses, v_losses = kv_losses
    else: k_losses, v_losses = retrieve_vq_outputs(past_key_values, keys=['cm_loss'])

    out = "VQLoss(Key/Value): \n"
    if len(k_losses) == 2: # outputs from `retrieve_vq_loss`
        for i, loss in enumerate(k_losses['cm_loss']):
            p = "layer-{} {}/{} | ".format(
                i+1, round(loss, 2), round(v_losses['cm_loss'][i], 2)
            ) # layer-1 .../...
            if i%6 == 0: p = "    " + p # indent
            if i%6 == 5: p += "\n"      # nextline 
            out += p
    else:  # from trainer.log_stats
        for i, (k, _) in enumerate(k_losses.items()):
            p = "{} {}/{} | ".format(
                k, round(k_losses[k], 2), round(v_losses[k], 2)
            ) # layer-1 .../...
            if i%6 == 0: p = "    " + p # indent
            if i%6 == 5: p += "\n"      # nextline 
            out += p
    return out

def retrieve_vq_outputs(past_key_values, keys=["cm_loss", ]):
    """ retrieve kvcache vq outputs at each transformer layer
    Args:
        past_key_values: Tuple(Tuple(K_full, V_full, K_vq_outputs, V_vq_outputs), ...)
        keys: K_vq_outputs/V_vq_outputs key names to retrieve

    Returns:
        k_outputs/v_outputs
        --dict--
            cm_loss (list): [loss @ layer-{i} Tensor of shape (bsz, seq_len)]
            cb_loss (list): [loss @ layer-{i} Tensor of shape (bsz, seq_len)] (only when not using ema)
            quant_states (list): [quant_states @ layer-{i} Tensor of shape (bsz, seq_len, embed_dim)]
            codes (list): [code indices @ layer-{i} Tensor of shape (bsz, seq_len)]
    """
    num_layers = len(past_key_values)

    k_outputs, v_outputs = {r_keys:[] for r_keys in keys}, {r_keys:[] for r_keys in keys}
    for i in range(num_layers):
        K_vq_outputs = past_key_values[i][-2]       
        V_vq_outputs = past_key_values[i][-1]

        for r_keys in keys:
            k_outputs[r_keys].append(K_vq_outputs[r_keys])
            v_outputs[r_keys].append(V_vq_outputs[r_keys])

    return k_outputs, v_outputs

# TODO: add this to navigate kv-vq-loss patterns (see ../../test.py)
def vis_kvcache_vq_loss(past_key_values):
    return