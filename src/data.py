import torch

from torch.utils.data import DataLoader, default_collate

from dataset import WikiText


def make_data_loader(data_name, 
                     data_path, 
                     split, 
                     tokenizer_ckpt, 
                     seq_len, 
                     num_samples,
                     **kwargs):

    if data_name == "wikitext":         
        ds = WikiText(data_path, split, tokenizer_ckpt, seq_len, num_samples)
        dl = DataLoader(ds, **kwargs)
        return dl
    
    else: 
        raise ValueError(f"Data name '{data_name}' is not supported")

def collate_func(batch):
    item = batch[0]
    if isinstance(item, dict):
        out = {key:[] for key in item.keys()}
        for b in batch:
            for k, v in b.items():
                out[k].append(v)
        for key, val in out.items():
            out[key] = torch.stack(val, dim=0)
    
    else:
        return default_collate(batch)
