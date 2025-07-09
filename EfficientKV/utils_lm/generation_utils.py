import json, os

import torch 
import torch.nn.functional as F

from dataclasses import dataclass
from tqdm import tqdm

from .cache_utils import Cache


@dataclass
class LMGenerationConfig:
    """ Language model generation configuration parameters """
    
    max_gen_length: int = 50
    min_gen_length: int = 0
    do_sample: bool = False
    temperature: float = 1.0
    top_k: int = 50
    top_p: float = 1.0

    def __repr__(self):
        return f"{self.__class__.__name__} {self.to_json_string()}"

    def to_json_string(self):
        return json.dumps(self.__dict__, indent=2) + "\n"
    

@dataclass
class LMGenerationOutput:
    """ Language model generation output """
    
    input_ids: torch.Tensor
    generated_ids: list[int]
    generated_text: str
    
    

class LMGenerator:
    """ 
    Language model generator 
        
        Example Usage: 
            ```
                from transformers import AutoTokenizer, AutoModelForCausalLM
                from cache_utils import DynamicCache

                model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
                tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B-Instruct")

                lm_generator = LMGenerator(model, tokenizer)
                gen_config = LMGenerationConfig(max_gen_length=50, do_sample=True)
                past_key_values = DynamicCache()
                generated_ids, generated_text = lm_generator.generate(
                            "My name is Qwen2", gen_config, past_key_values)
            ```
    """
    def __init__(self, model, tokenizer):
        
        self.model = model
        self.tokenizer = tokenizer

    def _prepare_inputs(self, text: str):
        inputs = self.tokenizer([text], return_tensors="pt")
        return inputs


    def generate(self, 
                 prompt: str, 
                 gen_config: LMGenerationConfig,
                 past_key_values: Cache,
                 use_pbar: bool = False):
        """Standard language model decoding given a prompt with cache functionality"""
        
        input_ids = self._prepare_inputs(prompt).input_ids.to(self.model.device)
        bsz, prompt_len = input_ids.size(0), input_ids.size(1)
        if bsz > 1:
            raise ValueError("Batch size > 1 is not supported")
        
        if use_pbar: 
            pbar = tqdm(total=gen_config.max_gen_length)

        # Pre-filling
        outputs = self.model(input_ids=input_ids, past_key_values=past_key_values, use_cache=True, output_attentions=True)
        pred_token_idx = self._decode_next_from_logits(outputs.logits[:, -1, :], gen_config)
        if use_pbar: 
            pbar.update(1)
            pbar.set_description(f"[Pre-filling] cache size = {past_key_values.get_seq_length()}")
        
        # Decoding
        generated_ids = [pred_token_idx.item()]
        for step in range(gen_config.max_gen_length-1):
            outputs = self.model(input_ids=pred_token_idx, past_key_values=past_key_values, use_cache=True, output_attentions=True)
            pred_token_idx = self._decode_next_from_logits(outputs.logits[:, -1, :], gen_config)
            generated_ids.append(pred_token_idx.item())

            if use_pbar: 
                pbar.update(1)
                pbar.set_description(f"[Decoding] cache size = {past_key_values.get_seq_length()}")

            if pred_token_idx == self.tokenizer.eos_token_id and (
                step+1 >= gen_config.min_gen_length):  break

        generated_text = self.tokenizer.decode(
                generated_ids,
                skip_special_tokens=True,
            ).strip()
        
        return LMGenerationOutput(
            generated_ids=generated_ids,
            generated_text=generated_text,
            input_ids=input_ids
        )
    

    def eval_perplexity(self, 
                        data: list[str],
                        past_key_values: Cache,
                        num_eval_tokens: int = 100000,
                        num_trials: int = 1,
                        save_path: str = None,
                        exp_name: str = None):
        """Evaluate language modeling ability on a given text corpus with cache functionality"""
        
        save_path = "../exp_ppl/" if save_path is None else save_path
        exp_name = "ppl_output" if exp_name is None else exp_name
        os.makedirs(os.path.join(save_path, exp_name), exist_ok=True)

        all_text = " ".join(data)
        raw_sentences = [s.strip() for s in all_text.split(".") if s.strip()]
        sentences = [s + '.' for s in raw_sentences]  
        
        tokenized_sentences = []
        for s in sentences:
            encoding = self.tokenizer(s, return_tensors="pt")
            s_len = encoding.input_ids.size(1)
            tokenized_sentences.append((s, s_len))

        trials = {f"trial_{trial_idx}": [] for trial_idx in range(1, num_trials+1)}
        trial_idx, trial_seq_len = 1, 0
        for s, s_len in tokenized_sentences:
            trial_seq_len += s_len
            trials[f"trial_{trial_idx}"].append(s)
            if trial_seq_len >= num_eval_tokens+1:
                trial_idx += 1
                trial_seq_len = 0
            if trial_idx > num_trials:
                break
        for k, v in trials.items():
            trials[k] = self.tokenizer(" ".join(v), return_tensors="pt").input_ids


        for k, input_ids in trials.items():
            fpath = os.path.join(save_path, exp_name, f"{k}.txt")
            with open(fpath, "w") as f:
                eval_tokens = 0
                nlls = []
                loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
                max_cache_size = past_key_values.get_max_cache_shape()
                past_key_values.reset()

                pbar = tqdm(range(input_ids.size(1)-1))
                for idx in pbar:
                    input_id = input_ids[:, idx:idx+1].to(self.model.device)
                    label = input_ids[:, idx+1:idx+2].to(self.model.device).view(-1)

                    outputs = self.model(input_id, past_key_values=past_key_values, use_cache=True, output_attentions=True)
                    logits = outputs.logits.view(-1, self.model.config.vocab_size)

                    neg_log_likelihood = loss_fn(logits, label)
                    nlls.append(neg_log_likelihood)

                    desc = (f"[{k}] eval_tokens: {eval_tokens+1} cache budget: {past_key_values.get_seq_length()} "
                            f"nll: {neg_log_likelihood.item():.2f}, ppl: {torch.exp(neg_log_likelihood).item():.2f}")
                    pbar.set_description(desc)
                    print(desc, file=f, flush=True)

                    eval_tokens += 1
                    if eval_tokens >= num_eval_tokens:
                        break
                pbar.close()

                ppl = torch.exp(torch.stack(nlls).mean())
                print(f"[{k}] Final perplexity evaluated on all {eval_tokens} tokens:", ppl.item(), file=f, flush=True)
                if len(nlls) > max_cache_size:
                    ppl_above_maxlen = torch.exp(torch.stack(nlls[max_cache_size:]).mean())
                    print(f"[{k}] Final perplexity evaluated on {max_cache_size+1} ~ {eval_tokens} tokens when cache is evicted", ppl_above_maxlen.item(), file=f, flush=True)

        return
    

    def run_classification(self, ):
        """for classification-based tasks, only prefilling required"""
        raise NotImplementedError

    def _decode_next_from_logits(self, 
                                 logits: torch.Tensor,
                                 gen_config: LMGenerationConfig
                                 ):
        """
        Args:
            logits: tensor of shape (bsz, vocab_size)
        Returns:
            next_token: tensor of shape (bsz, 1)
        """
        logits = logits / gen_config.temperature
        if gen_config.do_sample:   
            logits = top_k_top_p_filtering(logits, top_k=gen_config.top_k, top_p=gen_config.top_p)
            next_token = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        else:   
            next_token = torch.argmax(logits, dim=-1).unsqueeze(1)
        
        return next_token


def top_k_top_p_filtering(
    logits: torch.Tensor,
    top_k: int = 0,
    top_p: float = 1.0,
    filter_value: float = -float("Inf"),
    min_tokens_to_keep: int = 1,
) -> torch.Tensor:
    """Filter a distribution of logits using top-k and/or nucleus (top-p) filtering
    Args:
        logits: logits distribution shape (batch size, vocabulary size)
        if top_k > 0: keep only top k tokens with highest probability (top-k filtering).
        if top_p < 1.0: keep the top tokens with cumulative probability >= top_p (nucleus filtering).
            Nucleus filtering is described in Holtzman et al. (http://arxiv.org/abs/1904.09751)
        Make sure we keep at least min_tokens_to_keep per batch example in the output
    From: https://gist.github.com/thomwolf/1a5a29f6962089e871b94cbd09daf317
    """
    if top_k > 0:
        top_k = min(max(top_k, min_tokens_to_keep), logits.size(-1))  # Safety check
        # Remove all tokens with a probability less than the last token of the top-k
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = filter_value

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(torch.nn.functional.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability above the threshold (token with 0 are kept)
        sorted_indices_to_remove = cumulative_probs > top_p
        if min_tokens_to_keep > 1:
            # Keep at least min_tokens_to_keep (set to min_tokens_to_keep-1 because we add the first one below)
            sorted_indices_to_remove[..., :min_tokens_to_keep] = 0
        # Shift the indices to the right to keep also the first token above the threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        # scatter sorted tensors to original indexing
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        logits[indices_to_remove] = filter_value
    
    return logits


