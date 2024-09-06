import torch, os


def update(past, current, seq_dim: int):
    past = torch.cat([past, current], dim=seq_dim)
    return past

def update_kvcache(past_vq_outputs: dict, vq_outputs: dict):
    """kv cache update: perform concatenation [K, k] / [V, v]"""
    for k, v in vq_outputs.items():
        if k in ['cm_loss', 'cb_loss', 'codes']: # (bsz, seq_len)
            seq_dim = 1

        elif k in ['quant_states']: # (bsz, num_heads, seq_len, head_dim)
            seq_dim = 2

        elif k in ['z_q', 'z_e']: # (bsz, seq_len, codeword_dim)
            continue
        
        past_vq_outputs[k] = update(past_vq_outputs[k], v, seq_dim)
    
    return past_vq_outputs

def save_kvvq(model, save_path, save_name):
    kv_vq_state_dict = {}
    for name, param in model.named_parameters():
        if 'k_vq' in name or 'v_vq' in name:
            kv_vq_state_dict[name] = param
    # store VectorQuantizeEMA parameters
    for name, buffers in model.named_buffers():
        kv_vq_state_dict[name] = buffers
    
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


class ProgressiveScheduler:
    def __init__(self, lm, start_layer: int = 0, ):
        self.num_layers = lm.config.num_hidden_layers # 24
        self.lm = lm # llm in eval mode
        self.prog_step = start_layer

    def init(self, ):
        self.step()

    def step(self, ):
        """progress one step of layer: unfreeze VQ at current layer"""
        
        if self.prog_step == self.num_layers: 
            print("ProgressiveScheduler: all layers are activated")
            return
        
        self.prog_step += 1
        for i in range(self.prog_step):
            self.lm_layer(i).self_attn.quant = True
            self.lm_layer(i).self_attn.k_vq.train()
            self.lm_layer(i).self_attn.v_vq.train()
        
        for i in range(self.prog_step, self.num_layers):
            self.lm_layer(i).self_attn.quant = False
            self.lm_layer(i).self_attn.k_vq.eval()
            self.lm_layer(i).self_attn.v_vq.eval()
        
        print(f"ProgressiveScheduler: activated {self.prog_step} VQ attention layers")
        
    @property
    def lm_layer(self, idx):
        return self.lm.decoder.layers[idx]
        
