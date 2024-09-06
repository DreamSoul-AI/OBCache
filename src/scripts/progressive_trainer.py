import tqdm, argparse, wandb

from models import ProgressiveScheduler
from .trainer_ema import VQLMEMATrainer
from .utils import *

class VQLMEMAProgressiveTrainer(VQLMEMATrainer):
    def __init__(self, 
                 config: argparse.Namespace, 
                 args: argparse.Namespace):
        super().__init__(config, args)
    
    def train(self, ):
        
        self.model, self.dls = self.load()
        self.model.to(self.args.device)
        # self.eval_base_lm()

        exp_cfg = self.config.experiment
        self.pbar = tqdm.tqdm(total=exp_cfg.total_train_steps, desc="Training VQ-LLM")
        
        prog_scheduler = ProgressiveScheduler(self.model, start_layer=0)
        prepare_vqllm_for_training(self.model) # freeze llm original params
        prog_scheduler.init()

        self._reset_log_stats()
        while True:
            for i, inputs in enumerate(self.dls['train']):
                
                self.train_step(inputs)

                if (self.pbar.n+1) % exp_cfg.log_every == 0:
                    self._log_step(prefix=f"[Training step {self.pbar.n}/{exp_cfg.total_train_steps}]")

                if (self.pbar.n+1) % exp_cfg.eval_every == 0:
                    print(f"Evaluating with first {prog_scheduler.prog_step} layers quantized")
                    self.model.eval()
                    self.eval_epoch(split="validation", save_model=False)
                    prepare_vqllm_for_training(self.model)
                    prog_scheduler.step()

                self.pbar.update(1)
                if self.pbar.n == exp_cfg.total_train_steps: 
                    self.model.eval()
                    self.eval_epoch(split="validation")
                    self.eval_epoch(split="test", save_model=True)
                    return

def run(args, config):
    
    seed_everything(args.seed)
    if args.wandb_logging is not None:
        wandb.login()
        wandb.init(project=args.wandb_logging, name=args.exp_name)
    else:   
        print("wandb logging has been deactivated")

    trainer = VQLMEMAProgressiveTrainer(config, args)
    trainer.train()