import argparse

from scripts.trainer import run as run_base
from scripts.trainer_ema import run as run_ema
from scripts.progressive_trainer import run as run_ema_progressive
from scripts.utils import read_yaml, dict2namespace

def parse_args_config():
    parser = argparse.ArgumentParser()
    
    # Experimental Setups
    parser.add_argument("--exp_name", default="opt_kvvq_lm", type=str)
    parser.add_argument("--wandb_logging", default=None, type=str)
    parser.add_argument("--device", default='cuda', type=str)
    
    parser.add_argument("--cfg_path", default="./conf/vq_opt.yaml")
    parser.add_argument("--save_path", default="../output", type=str)
    parser.add_argument("--seed", default=1234, type=int)

    parser.add_argument("--use_projection", action="store_true")

    args = parser.parse_args()    
    config = dict2namespace(read_yaml(args.cfg_path))
    return args, config


if __name__ == "__main__":
    args, config = parse_args_config()
    
    # if args.use_projection:
    #     run_base(args, config)
    # else:
    #     run_ema(args, config)
    run_ema_progressive(args, config)

"""
python main.py \
    --exp_name opt_kvvq_lm \
    --device cuda \
    --cfg_path ./conf/vq_opt.yaml \
    --save_path ../output \
    --seed 1234

    
python main.py \
    --exp_name opt_kvvq_ema_base \
    --wandb_logging VQ-LLM \
    --device cuda \
    --cfg_path ./conf/vq_opt_ema_base.yaml \
    --save_path ../output \
    --seed 1234

python main.py \
    --exp_name opt_kvvq_ema_kmeans \
    --wandb_logging VQ-LLM \
    --device cuda \
    --cfg_path ./conf/vq_init/vq_opt_ema_kmeans.yaml \
    --save_path ../output \
    --seed 1234

python main.py \
    --exp_name opt_kvvq_ema_filling \
    --wandb_logging VQ-LLM \
    --device cuda \
    --cfg_path ./conf/vq_init/vq_opt_ema_filling.yaml \
    --save_path ../output \
    --seed 1234
"""