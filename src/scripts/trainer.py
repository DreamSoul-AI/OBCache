"""Customized Trainer [Single GPU]"""
"""Train VQ during language-modeling / LM Generation [with a calibration dataset]"""
"""Supports Facebook/OPT https://huggingface.co/docs/transformers/en/model_doc/opt"""
import argparse, copy, math, os, torch
import wandb
import numpy as np

from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

from models import OPTForCausalLMVQ, save_kvvq
from data import make_data_loader

from .utils import *
from .metrics import *

class VQLMTrainer:
    """
    Standard VQ-LLM trainer during language modeling
    requires projection layers
    use optimizers during training
    """
    def __init__(self, 
                 config: argparse.Namespace, 
                 args: argparse.Namespace):
        
        self.config = config
        self.args = args

    def loss_fn(self, outputs):
        """compute total objective"""
        k_outputs, v_outputs = retrieve_vq_outputs(outputs.past_key_values, keys=['cm_loss'])
        # naively, summing all vq losses across all layers
        outputs.total_loss = outputs.loss + \
            self.config.experiment.vq_commit * ( sum(k_outputs['cm_loss']).mean() + \
            sum(v_outputs['cm_loss']).mean() )
        
        if not self.config.model.use_ema:
            k_outputs, v_outputs = retrieve_vq_outputs(outputs.past_key_values, keys=['cb_loss'])
            # naively, summing all vq losses across all layers
            outputs.total_loss = outputs.loss + \
                sum(k_outputs['cb_loss']).mean() + \
                sum(v_outputs['cb_loss']).mean()
        
        return outputs

    def train_step(self, inputs: dict):
        device = self.args.device

        outputs = self.model(inputs['input_ids'].to(device), inputs['attention_mask'].to(device), 
                   labels = inputs['labels'].to(device), use_cache = True)
        
        self.optimizer.zero_grad()
        outputs = self.loss_fn(outputs)
        outputs.total_loss.backward()
        self.optimizer.step()

        # update log-stats
        self._update_log_stats(outputs)
    
    def train(self, ):
        
        self.model, self.dls = self.load()
        # self.eval_base_lm()
        self.model.to(self.args.device)

        exp_cfg = self.config.experiment
        params = [
            param for name, param in self.model.named_parameters() if 'k_vq' in name or 'v_vq' in name
        ]
        self.optimizer = torch.optim.Adam(params, exp_cfg.lr, exp_cfg.betas, exp_cfg.eps)
        print(f"Optimizer: Adam, learning rate {exp_cfg.lr}, betas {exp_cfg.betas}, eps {exp_cfg.eps}")
        
        self.pbar = tqdm(total=exp_cfg.total_train_steps, desc="Training VQ-LLM")

        self._reset_log_stats()
        while True:
            prepare_vqllm_for_training(self.model) # freeze llm original params
            for i, inputs in enumerate(self.dls['train']):
                
                self.train_step(inputs)

                if (self.pbar.n+1) % exp_cfg.log_every == 0:
                    self._log_step(prefix=f"[Training step {self.pbar.n}/{exp_cfg.total_train_steps}]")

                if (self.pbar.n+1) % exp_cfg.eval_every == 0:
                    self.model.eval()
                    self.eval_epoch(split="validation", save_model=True)
                    prepare_vqllm_for_training(self.model)

                self.pbar.update(1)
                if self.pbar.n == exp_cfg.total_train_steps: 
                    self.model.eval()
                    self.eval_epoch(split="validation")
                    self.eval_epoch(split="test", save_model=True)
                    return

    @torch.no_grad()
    def eval_epoch(self, split: str, save_model: bool = False):
        device = self.args.device
        dl = self.dls[split]

        assert self.model.get_decoder().layers[0].self_attn.k_vq.training == False, 'k_vq must be in eval mode'
        assert self.model.get_decoder().layers[0].self_attn.k_vq.training == False, 'v_vq must be in eval mode'

        self._reset_log_stats()
        for i, inputs in tqdm(enumerate(dl), 
                                   total=len(dl), 
                                   desc=f"Evaluation [{split}] Epoch..."):

            outputs = self.model(inputs['input_ids'].to(device), inputs['attention_mask'].to(device), 
                    labels = inputs['labels'].to(device), use_cache = True)
            outputs = self.loss_fn(outputs)

            self._update_log_stats(outputs)

        self._log_step(prefix=f"[Evaluation ({split})]", split=split)
        if save_model: 
            save_kvvq(self.model, save_path=os.path.join(self.args.save_path, self.args.exp_name), 
                      save_name="vq_final.pth" if split=="test" else f"step_{self.pbar.n+1}_vq_checkpoint.pth")
    
    def _log_step(self, prefix="", split="train"):
        # compute mean
        for k, v in self.log_stats.items():
            if isinstance(v, list):
                self.log_stats[k] = np.mean(v)
            elif isinstance(v, dict):
                for l, vs in v.items():
                    v[l] = np.mean(vs)
                self.log_stats[k] = v
        
        # compute kv vq utilization stats
        self.log_stats["key_util_total"], k_util_per_vq = self.k_counter.compute_utilization()
        self.log_stats["key_util"] = {f'layer-{i+1}': util_stats for i, util_stats in enumerate(k_util_per_vq.values())}
        self.log_stats["value_util_total"], v_util_per_vq = self.v_counter.compute_utilization()
        self.log_stats["value_util"] = {f'layer-{i+1}': util_stats for i, util_stats in enumerate(v_util_per_vq.values())}

        if wandb.run is not None:  # logging via wandb
            wandb.log(prepare_wandb_logs(split, self.log_stats))
        else:                      # logging on terminal
            print(f"{prefix} CEloss {self.log_stats['ce_loss']:.2f} | Perplexity {self.log_stats['perplexity']:.2f}")
            print(prefix, " ", log_kvcache_vq_loss((self.log_stats['key_loss'], self.log_stats['value_loss'])))
        
        self._reset_log_stats()
    
    def _update_log_stats(self, outputs):
        self.log_stats['ce_loss'].append(outputs.loss.item())
        self.log_stats['perplexity'].append(math.exp(outputs.loss.item()))

        k_outputs, v_outputs = retrieve_vq_outputs(outputs.past_key_values, keys=['cm_loss', 'codes'])
        k_vq_codes, v_vq_codes = [], [] 
        for l, k_vq_loss in enumerate(k_outputs['cm_loss']):
            v_vq_loss = v_outputs['cm_loss'][l]
            self.log_stats['key_loss'][f'layer-{l+1}'].append(k_vq_loss.mean().item())
            self.log_stats['value_loss'][f'layer-{l+1}'].append(v_vq_loss.mean().item())

            k_vq_code, v_vq_code = k_outputs['codes'][l], v_outputs['codes'][l]
            k_vq_codes.append(k_vq_code)
            v_vq_codes.append(v_vq_code)
        
        self.k_counter.update(torch.stack(k_vq_codes, dim=1).unsqueeze(2)) # bsz X num_layers X 1 X seq_len
        self.v_counter.update(torch.stack(v_vq_codes, dim=1).unsqueeze(2))

        self.log_stats['total_loss'].append(
            outputs.total_loss.item()
        )
    
    def _reset_log_stats(self):
        self.log_stats = {"total_loss": [],
                          "ce_loss": [], "perplexity": [], 
                          "key_loss": {f'layer-{i+1}': [] for i in range(self.model.config.num_hidden_layers)}, 
                          "value_loss": {f'layer-{i+1}': [] for i in range(self.model.config.num_hidden_layers)},}

        self.k_counter.reset_stats(self.k_counter.num_streams)
        self.v_counter.reset_stats(self.v_counter.num_streams)
    def load(self):
        # Load dataset
        data_cfg = self.config.data
        dls = {
                split: make_data_loader(
                    data_cfg.data_name, data_cfg.data_path, split, data_cfg.tokenizer_ckpt, **val
                    ) for split, val in namespace2dict(data_cfg.splits).items()
            }
        
        print(f"Dataset {data_cfg.data_name} Loaded:")
        for s, dl in dls.items():
            exp = next(iter(dl))
            print(
                f"[{s} split] #batches {len(dl)}, bsz {exp['input_ids'].size(0)}, seq_len {exp['input_ids'].size(1)}"
            )
        
        # Load model
        model_cfg = self.config.model
        vq_config = {
            'k_bits': model_cfg.k_bits, 'v_bits': model_cfg.v_bits,
            'use_l2norm': model_cfg.use_l2norm, 'codeword_dim': model_cfg.codeword_dim,
            'use_ema': model_cfg.use_ema, 'ema_decay': model_cfg.ema_decay, 'ema_eps': model_cfg.ema_eps,
            'init_method': model_cfg.init_method, 'random_proj_dim': model_cfg.random_proj_dim,
        }
        model = OPTForCausalLMVQ.from_pretrained(model_cfg.model_name, vq_config, model_cfg.cache_dir)
        print("VQ-LLM Loaded:\n  k-bits: {}, v-bits: {}\n  l2Norm: {}, latent dim reduction:{}->{}\n  EMA: {}, decay={}, eps={}\n  init: {} random proj dimension: {}".format(
            model_cfg.k_bits, model_cfg.v_bits,
            model_cfg.use_l2norm, model.config.hidden_size, model_cfg.codeword_dim,
            model_cfg.use_ema, model_cfg.ema_decay, model_cfg.ema_eps, model_cfg.init_method, model_cfg.random_proj_dim,
        ))

        # load codebook stats counter
        self.k_counter = VQCodebookCounter(2**model_cfg.k_bits, model.config.num_hidden_layers, device=self.args.device)
        self.v_counter = VQCodebookCounter(2**model_cfg.v_bits, model.config.num_hidden_layers, device=self.args.device)

        assert (model.config.hidden_size != model_cfg.codeword_dim), \
            f"requires llm's hidden_size != codeword_dim, but found hidden_size = {model.config.hidden_size} and codeword_dim = {model_cfg.codeword_dim}"
        return model, dls
    
    @torch.no_grad()
    def eval_base_lm(self,):
        print("Evaluating Full-Precision Model")
        model_cfg = self.config.model
        device = self.args.device

        model = AutoModelForCausalLM.from_pretrained(model_cfg.model_name, cache_dir=model_cfg.cache_dir).to(device)
        dl = self.dls['validation']

        ce_loss = []
        model.eval()
        for i, inputs in tqdm(enumerate(dl), 
                                   total=len(dl), 
                                   desc=f"Evaluation [validation] Full-Precision {model_cfg.model_name}"):

            outputs = model(inputs['input_ids'].to(device), inputs['attention_mask'].to(device), 
                    labels = inputs['labels'].to(device), use_cache = True)
            
            ce_loss.append(outputs.loss.item())
        ce_loss = np.mean(ce_loss)

        print("CELoss: {} Perplexity: {}".format(
            round(ce_loss, 2), round(math.exp(ce_loss), 2)
        ))
        return

def run(args, config):
    
    seed_everything(args.seed)
    if args.wandb_logging is not None:
        wandb.login()
        wandb.init(project=args.wandb_logging, name=args.exp_name)
    else:   
        print("wandb logging has been deactivated")

    trainer = VQLMTrainer(config, args)
    trainer.train()
