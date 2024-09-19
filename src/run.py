import matplotlib.pyplot as plt
import numpy as np
import json

from models.decode import eval_long_ppl, train_prefill
from quant.vq4kv import VQ4KV
from data import make_data_loader
from datasets import load_dataset
from scripts.utils import seed_everything

from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM

model_name = "facebook/opt-350m"
config = AutoConfig.from_pretrained(model_name, cache_dir = '/Users/tracy/Desktop')
tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir = '/Users/tracy/Desktop')
model = AutoModelForCausalLM.from_pretrained(model_name,  cache_dir = '/Users/tracy/Desktop')


if __name__ == "__main__":
    seed_everything(1111)

    k_bits, v_bits = 8, 8
    device = 'cpu'
    kv_quant_func = VQ4KV(24, k_bits, v_bits,
                 embedding_dim=1024,
                 input_dim=1024,
                 l2norm=True, # cosine similarity
                 num_heads=16, # 16 # if greater than 1, apply vq to each head_dim
                 share=True, # whether to share codebook across heads
                 decay=0.95,
                 eps=1e-5,
                 init_method='kaiming',
                 random_proj_dim=0).to(device)
    kv_quant_func.train()

    ## train during decoding (w/ teacher forcing)
    # data = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
    # eval_long_ppl(model, tokenizer, data,
    #               kv_quant_func,
    #               k_bits, v_bits,
    #               num_samples = 100, 
    #               num_eval_tokens = 4,
    #               device = "cpu",
    #               output_dir = "./outputs",)

    ## train during pre-filling
    dataloader = make_data_loader(data_name = 'wikitext', data_path='../../data', split='train', tokenizer_ckpt='facebook/opt-350m', 
                     seq_len = 128, num_samples = 10000, batch_size = 4, shuffle = True)
    train_prefill(model, dataloader, kv_quant_func,
                k_bits, v_bits, num_eval_tokens = 100000,
                num_train_steps = 3,
                device = device,
                output_dir = "./outputs")
    
    ## evaluate step
    kv_quant_func.eval()
    data = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
    eval_long_ppl(model, tokenizer, data,
                  kv_quant_func,
                  k_bits, v_bits,
                  num_samples = 100, 
                  num_eval_tokens = 100,
                  device = device,
                  output_dir = "./outputs",)