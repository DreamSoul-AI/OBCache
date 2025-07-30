from functools import partial
from tqdm import tqdm
import numpy as np

import os
import multiprocessing
import ftfy

from lm_eval.api.model import LM
from transformers import AutoTokenizer

from .utils import sample_batch, shrink_seq


tokenizer = None
def process_init():
    global tokenizer
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    model_path = os.environ.get('MODEL_PATH', 'facebook/opt-1.3b')
    cache_dir = os.environ.get('HF_CACHE_DIR', None)

    if 'llama' in model_path.lower():
        tokenizer = AutoTokenizer.from_pretrained(model_path, cache_dir=cache_dir)
        tokenizer.model_max_length = int(1e30)
        tokenizer.pad_token = "<|endoftext|>"
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_path, cache_dir=cache_dir)
        tokenizer.add_bos_token = False

def process_request(x, seq_len):
    global tokenizer

    ctx, cont = x.args
    ctx_text = ftfy.fix_text(ctx, normalization="NFKC")
    cont_text = ftfy.fix_text(cont, normalization="NFKC")
    all_text = ctx_text + cont_text

    ctx_tokens = tokenizer(ctx_text, add_special_tokens=False)['input_ids']
    cont_tokens = tokenizer(cont_text, add_special_tokens=False)['input_ids']

    all_tokens = ctx_tokens + cont_tokens
    all_tokens = np.array(all_tokens)[-seq_len:]  # truncate sequence at seq length

    provided_ctx = len(all_tokens) - 1
    pad_amount = seq_len - provided_ctx

    return {
        "obs": np.pad(all_tokens[:-1], ((0, pad_amount),), constant_values=tokenizer.pad_token_id),
        "target": np.pad(all_tokens[1:], ((0, pad_amount),), constant_values=tokenizer.pad_token_id),
        "ctx_length": seq_len,
        "eval_mask": np.logical_and(
            np.arange(0, seq_len) > len(all_tokens) - len(cont_tokens) - 2,
            np.arange(0, seq_len) < len(all_tokens) - 1
        ),
        "prompt": ctx_text,
        "target": cont_text,
        "text": all_text,
    }


class EvalHarnessAdaptor(LM):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def generate_until(self, requests):
        raise Exception("unimplemented")

    def loglikelihood_rolling(self, requests):
        raise Exception("unimplemented")

    def __init__(self, tpu_cluster, seq_len, batch, shrink, min_seq=None):
        super().__init__()
        self.tpu = tpu_cluster
        self.seq_len = seq_len
        self.batch = batch
        self.shrink = shrink
        self.min_seq = min_seq

        self.pool = multiprocessing.Pool(processes=1, initializer=process_init)
        process_init()

    def convert_requests(self, requests):
        return self.pool.imap(partial(process_request, seq_len=self.seq_len), requests)

    def loglikelihood(self, requests):
        output = []

        r = self.convert_requests(requests)
        zero_example = process_request(requests[0], self.seq_len)

        for b in tqdm(sample_batch(r, self.batch, zero_example),
                      desc="LM eval harness",
                      total=len(requests) // self.batch):

            if self.shrink:
                b = shrink_seq(b, min_seq=self.min_seq)

            out = self.tpu.eval(b)

            for loss, correct in zip(out["mask_loss"], out["each_correct"]):
                output.append((float(-loss), bool(correct)))

        return output

