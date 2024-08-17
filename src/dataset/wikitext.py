import os
import torch

from torch.utils.data import Dataset
from datasets import load_dataset, load_from_disk
from transformers import AutoTokenizer


class WikiText(Dataset):
    data_name = 'wikitext-2-raw-v1'

    def __init__(self, 
                 data_path: str, 
                 split: str, 
                 tokenizer_ckpt: str = 'facebook/opt',
                 seq_len: int = 128,
                 num_samples: int = None) -> None:
        super().__init__()

        self.data_path, self.split, self.seq_len = data_path, split, seq_len
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_ckpt, use_fast=True)

        if not self.is_processed: self.process()

        self.ds = load_from_disk(os.path.join(self.processed_data_path, self.split))
        if num_samples is not None: self.ds = self.ds.select(range(min(num_samples,len(self.ds))))

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        return {
            "input_ids": torch.LongTensor(self.ds[idx]['input_ids']),
            "attention_mask": torch.LongTensor(self.ds[idx]['attention_mask']),
            "labels": torch.LongTensor(self.ds[idx]['labels']),
        }
    
    def process(self, ):
        """load and pre-process all splits, save to disk"""
        def tokenize_func(examples):
            return self.tokenizer(examples["text"])
        
        datasets = load_dataset('wikitext', self.data_name)
        tokenized_datasets = datasets.map(tokenize_func, batched=True, num_proc=4, remove_columns=["text"])
        
        def group_texts(examples):
            """concatenate entire language modeling dataset, split to fixed-length chuncks"""
            # Concatenate all texts.
            concatenated_examples = {k: sum(examples[k], []) for k in examples.keys()}
            total_length = len(concatenated_examples[list(examples.keys())[0]])
            # We drop the small remainder, we could add padding if the model supported it instead of this drop, you can
            # customize this part to your needs.
            total_length = (total_length // self.seq_len) * self.seq_len
            # Split by chunks of max_len.
            result = {
                k: [t[i : i + self.seq_len] for i in range(0, total_length, self.seq_len)]
                for k, t in concatenated_examples.items()
            }
            result["labels"] = result["input_ids"].copy()
            return result
        
        lm_datasets = tokenized_datasets.map(
                        group_texts, batched=True, batch_size=1000, num_proc=4,
                    )
        lm_datasets.save_to_disk(self.processed_data_path) 
    
    @property
    def processed_data_path(self, ):
        return os.path.join(self.data_path, f"{self.data_name}_hf_processed")
    
    @property
    def is_processed(self, ):
        return os.path.exists(self.processed_data_path)