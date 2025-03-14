from functools import partial

import os
import transformers
from lm_eval.api.model import LM
from tqdm import tqdm
import numpy as np

from tasks.util import sample_batch, shrink_seq
import multiprocessing
import ftfy

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

tokenizer = None

def process_init():
    global tokenizer
    model_name = os.environ.get('MODEL_NAME', 'Qwen/Qwen2-0.5B-Instruct')

    if model_name == "Qwen/Qwen2-0.5B-Instruct":
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        tokenizer.model_max_length = int(1e30)
        tokenizer.pad_token = "<|endoftext|>"
    else:
        """
        FIX: `transformers` library updated special token configurations: `bos_token` is now set via `bos_token=False` in AutoTokenizer.from_pretrained(), instead of `xxx.add_bos_token=False`.
        """
        tokenizer = AutoTokenizer.from_pretrained(model_name, add_bos_token=False) 
        # tokenizer.add_bos_token = False

def process_request(x, seq):
    global tokenizer

    """
    FIX: library's return parameter format has been updated from a Tuple (context, continuation) to an Instance, requiring access via `x.args`.
    """
    ctx, cont = x.args 
    # ctx, cont = x
    
    # ctx_tokens = tokenizer.encode("<|endoftext|>" + ftfy.fix_text(ctx, normalization="NFKC"))
    ctx_text = ftfy.fix_text(ctx, normalization="NFKC")
    cont_text = ftfy.fix_text(cont, normalization="NFKC")
    all_text = ctx_text + cont_text

    ctx_tokens = tokenizer(ctx_text, add_special_tokens=False)['input_ids']
    cont_tokens = tokenizer(cont_text, add_special_tokens=False)['input_ids']

    all_tokens = ctx_tokens + cont_tokens
    all_tokens = np.array(all_tokens)[-seq:]  # truncate sequence at seq length

    provided_ctx = len(all_tokens) - 1
    pad_amount = seq - provided_ctx

    return {
        "obs": np.pad(all_tokens[:-1], ((0, pad_amount),), constant_values=tokenizer.pad_token_id),
        "target": np.pad(all_tokens[1:], ((0, pad_amount),), constant_values=tokenizer.pad_token_id),
        "ctx_length": seq,
        "eval_mask": np.logical_and(
            np.arange(0, seq) > len(all_tokens) - len(cont_tokens) - 2,
            np.arange(0, seq) < len(all_tokens) - 1
        ),
        "prompt": ctx_text,
        "target": cont_text,
        "text": all_text,
    }


class EvalHarnessAdaptor(LM):
    # def greedy_until(self, requests):
    #     raise Exception("unimplemented")
    def generate_until(self, requests):
        raise Exception("unimplemented")

    def loglikelihood_rolling(self, requests):
        raise Exception("unimplemented")

    def __init__(self, tpu_cluster, seq, batch, shrink, min_seq=None):
        super().__init__()
        self.tpu = tpu_cluster
        self.seq = seq
        self.batch = batch
        self.shrink = shrink
        self.min_seq = min_seq

        self.pool = multiprocessing.Pool(processes=1, initializer=process_init)
        # self.pool = multiprocessing.Pool(initializer=process_init)
        process_init()

    def convert_requests(self, requests):
        return self.pool.imap(partial(process_request, seq=self.seq), requests)

    def loglikelihood(self, requests):
        output = []
        print(requests)

        r = self.convert_requests(requests)
        zero_example = process_request(requests[0], self.seq)

        for b in tqdm(sample_batch(r, self.batch, zero_example),
                      desc="LM eval harness",
                      total=len(requests) // self.batch):

            if self.shrink:
                b = shrink_seq(b, min_seq=self.min_seq)

            out = self.tpu.eval(b)

            for loss, correct in zip(out["mask_loss"], out["each_correct"]):
                output.append((float(-loss), bool(correct)))

        self._close_pool() # FIX: _close_pool()
        return output

    def _close_pool(self):
        """
        FIX: add _close_pool() function, to close the pool
        """
        if hasattr(self, 'pool') and self.pool is not None:
            try:
                self.pool.close()
                self.pool.join()
            except Exception as e:
                print(f"Error closing pool: {e}")
