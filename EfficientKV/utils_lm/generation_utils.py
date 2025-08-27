import json, os
import torch 
import torch.nn.functional as F

from dataclasses import dataclass
from tqdm import tqdm

from .cache_utils import Cache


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
                from utils_lm.cache_utils import OBCache

                model = AutoModelForCausalLM.from_pretrained("meta-llama/llama-2-7b-chat-hf")
                tokenizer = AutoTokenizer.from_pretrained("meta-llama/llama-2-7b-chat-hf")

                lm_generator = LMGenerator(model, tokenizer)
                past_key_values = OBCache()
                outputs = lm_generator.generate(
                            "Given me a short introduction to large language models.", 
                            past_key_values,
                            max_gen_length=50,
                            do_sample=True,
                            temperature=0.7,)
            ```
    """
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    @torch.no_grad()
    def generate(self, 
                 prompt: str, 
                 past_key_values: Cache,
                 max_gen_length: int = 20,
                 min_gen_length: int = 1,
                 position_rolling: bool = False,
                 stop: list[str] = None,
                 **gen_kwargs):
        """ Generate text from a given prompt with the model and cache eviction algorithms.
        Args:
            prompt (str): The input text to generate from.
            past_key_values (Cache): hf's Cache object for storing past key values.
            max_gen_length (int): Maximum length of generated text.
            min_gen_length (int): Minimum length of generated text.
            position_rolling (bool): Whether to use position rolling in generation; Customized attention class is needed when True.
            **gen_kwargs: Additional keyword arguments for generation, such as sampling parameters.
        """

        input_ids = self._prepare_inputs(prompt).input_ids.to(self.model.device)
        bsz, prompt_len = input_ids.size(0), input_ids.size(1)

        # 1. Pre-fill 
        outputs = self.model(input_ids=input_ids, 
                             past_key_values=past_key_values, 
                             output_attentions=True)
        pred_token_idx = self._decode_next_from_logits(logits=outputs.logits[:, -1, :], **gen_kwargs)

        # 2. Decoding
        generated_ids = [pred_token_idx.item()]
        for step in range(1, max_gen_length):
            # in transformers v.4.47 position_ids is kv_len: need to manually pass position_ids
            position_ids = torch.tensor([[prompt_len]], device=self.model.device, 
                                         dtype=torch.long) if not position_rolling else None

            outputs = self.model(input_ids=pred_token_idx.to(self.model.device), 
                                 position_ids=position_ids, 
                                 past_key_values=past_key_values, 
                                 output_attentions=True)
            pred_token_idx = self._decode_next_from_logits(outputs.logits[:, -1, :], **gen_kwargs)
            generated_ids.append(pred_token_idx.item())

            if pred_token_idx in [self.tokenizer.eos_token_id, self.tokenizer.pad_token_id] and (step >= min_gen_length):
                break 

            if position_ids is not None:
                prompt_len += 1

        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        stop_idx = min([generated_text.find(s) for s in stop if s in generated_text], default=-1) if stop is not None else -1
        if stop_idx != -1:
            generated_text = generated_text[:stop_idx].strip()
        return LMGenerationOutput(
            generated_ids=generated_ids,
            generated_text=generated_text,
            input_ids=input_ids
        )
    
    def _prepare_inputs(self, prompt: str):
        inputs = self.tokenizer([prompt], return_tensors="pt")
        return inputs
    
    def _decode_next_from_logits(self, 
                                 logits: torch.Tensor,
                                 do_sample: bool = True,
                                 temperature: float = 1.0,
                                 top_k: int = 50,
                                 top_p: float = 0.8,
                                 ):
        if do_sample:   
            logits = logits / temperature
            logits = top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)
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


