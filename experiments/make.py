import argparse
import os
import subprocess
import itertools
from urllib.parse import quote
import yaml

def generate_controls(args):
    """
    Generate all experiment combinations: 
    (dataset, model, compression, evict_methods, num_merge_tokens)

    Note: `evict_methods` and `num_merge_tokens` are only used in CaM.
    """
    # base cfg
    datasets = [d.strip() for d in args.datasets.split(',')]
    models = [m.strip() for m in args.model_names.split(',')]
    compressions = [c.strip() for c in args.cache_type.split(',')]

    base_controls = list(itertools.product(datasets, models, compressions))

    # CaM-specific cfg
    cam_evict_methods = [m.strip() for m in args.evict_methods.split(',')] if args.evict_methods else []
    cam_merge_tokens = [int(t.strip()) for t in args.num_merge_tokens.split(',')] if args.num_merge_tokens else []

    cam_controls = list(itertools.product(cam_evict_methods, cam_merge_tokens))

    controls = []
    for dataset, model, compression in base_controls:
        if compression == 'cam':           
            if not cam_evict_methods or not cam_merge_tokens:
                raise ValueError("CaM mode requires specific evict_methods and num_merge_tokens")
            
            # Create all combinations of evict_methods and num_merge_tokens
            for evict, token in cam_controls:
                controls.append((dataset, model, compression, evict, token))
        else:
            controls.append((dataset, model, compression, None, None))

    return controls

def build_config(combo, args):
    """
    Build the config dict for one experiment combo and return it
    along with a unique control_name for file naming.
    """
    dataset, model, compression, evict_method, num_merge_tokens = combo
    safe_model = quote(model.replace('/', '_'), safe='')

    # Build suffix for filenames
    suffix = compression
    if compression == 'cam':
        suffix += f"_{evict_method}{num_merge_tokens}"
    control_name = f"{dataset}_{safe_model}_{suffix}"

    cfg = {
        'dataset': dataset,
        'model': model,
        'compression': compression,
        'evict_method': evict_method,
        'merge_tokens': num_merge_tokens,
        'output_path': f"./data/tasks/{dataset}_{args.num_fewshot}.jsonl",
        'result_path': f"./data/inference_results/{dataset}_{args.num_fewshot}_{safe_model}_{suffix}.jsonl",
        'eval_path': f"{args.eval_output_dir}/{dataset}_{args.num_fewshot}_{safe_model}_{suffix}_eval.json"
    }
    return cfg, control_name

def generate_inference_cmd(cfg, args):
    """Generate the inference command for one experiment."""
    cmd = (
        f"""python generate_td.py \\
        --task-name {cfg['dataset']} \\
        --model-name {cfg['model']} \\
        --cache-type {cfg['compression']} \\
        --window-ratio {args.window_ratio} \\
        --special-ratio {args.special_ratio} \\
        --num-fewshot {args.num_fewshot}"""
    )
    
    if cfg['compression'] == 'cam':
        cmd += (
            f" --evict-method {cfg['evict_method']} "
            f"--num-merge-tokens {cfg['merge_tokens']}"
        )

    return cmd

def generate_eval_cmd(cfg, args):
    """Generate the evaluation command for one experiment."""
    model_type = cfg['model'].split('/')[-1]
    
    base_cmd = f"""python eval_lm.py \\
        --task-name {cfg['dataset']} \\
        --input-path {cfg['result_path']} \\
        --save-dir {args.eval_output_dir} \\
        --model-type {model_type} \\
        --cache-type {cfg['compression']} \\
        --window-ratio {args.window_ratio} \\
        --special-ratio {args.special_ratio} \\
        --num-fewshot {args.num_fewshot}"""
    
    # In evaluation phase, evict_method and num_merge_tokens are used for metadata generation.
    if cfg['compression'] == 'cam':
        base_cmd += f""" \\
        --evict-method {cfg['evict_method']} \\
        --num-merge-tokens {cfg['merge_tokens']}"""

    return base_cmd

def parse_args():
    parser = argparse.ArgumentParser(description="Experiment pipeline for EfficientKV")
    parser.add_argument('--datasets', type=str, required=True)
    parser.add_argument('--model-names', type=str, required=True)
    parser.add_argument('--cache-type', type=str, required=True,
                        help='e.g., h2o,sink,cam')
    
    parser.add_argument('--evict-methods', type=str, default='h2o', 
                        help='Eviction method for CAM compression [default: h2o]')
    parser.add_argument('--num-merge-tokens', type=str, default=32,
                        help='Number of merge tokens for CAM [default: 32]')
    
    parser.add_argument('--window-ratio', type=float, default=0.2)
    parser.add_argument('--special-ratio', type=float, default=0.1)

    parser.add_argument('--num-fewshot', type=int, default=0)

    parser.add_argument('--num-gpus', type=int, default=1)
    parser.add_argument('--parallel', type=int, default=1)
    parser.add_argument('--dry-run', action='store_true',
                        help='If set, do not execute the script, only print it')
    
    parser.add_argument('--eval-output-dir', type=str, default='./data/eval_results')
    return parser.parse_args()

def main():
    args = parse_args()

    # Create necessary directories
    script_dir = os.path.join('output', 'script')
    config_dir = os.path.join('output', 'config')
    tasks_dir = os.path.join('data', 'tasks')
    inf_results_dir = os.path.join('data', 'inference_results')

    os.makedirs(script_dir, exist_ok=True)
    os.makedirs(config_dir, exist_ok=True)
    os.makedirs(args.eval_output_dir, exist_ok=True)
    os.makedirs(inf_results_dir, exist_ok=True)
    os.makedirs(tasks_dir, exist_ok=True)

    # Generate all experiment controls
    controls = generate_controls(args)

    # Write each config to YAML
    for combo in controls:
        cfg, control_name = build_config(combo, args)
        path = os.path.join(config_dir, f"{control_name}.yaml")
        with open(path, 'w') as f:
            yaml.dump(cfg, f, default_flow_style=False)

    # Build the bash script
    lines = [
        "#!/bin/bash",
        "echo '========== Experiment Pipeline Start =========='",
        "",
        "# --- Inference ---"
    ]

    # Prepare GPU assignment list
    gpu_ids = [str(i) for i in range(args.num_gpus) for _ in range(args.parallel)]

    for idx, combo in enumerate(controls):
        cfg, control_name = build_config(combo, args)
        cmd = generate_inference_cmd(cfg, args)
        gpu = gpu_ids[idx % len(gpu_ids)]
        lines.append(f"CUDA_VISIBLE_DEVICES={gpu} {cmd} &")
        # Insert wait after filling all GPUs
        if (idx + 1) % (args.num_gpus * args.parallel) == 0:
            lines.append("wait\n")

    lines.append("wait  # wait for all inference jobs to finish\n")
    lines.append("# --- Evaluation ---")

    for combo in controls:
        cfg, control_name = build_config(combo, args)
        cmd = generate_eval_cmd(cfg, args)
        lines.append(cmd)

    # Save and make the script executable
    script_path = os.path.join(script_dir, 'run.sh')
    with open(script_path, 'w') as f:
        f.write("\n".join(lines))
    os.chmod(script_path, 0o755)

    if args.dry_run:
        print("Generated experiment script:\n" + "\n".join(lines))
    else:
        subprocess.run([script_path], check=True)

if __name__ == '__main__':
    main()

"""
python make.py \
  --datasets openbookqa,piqa,winogrande \
  --model-names Qwen/Qwen2-0.5B-Instruct \
  --cache-type h2o,sink,cam \
  --evict-methods h2o,sink \
  --num-merge-tokens 32 \
  --num-gpus 1 \
  --parallel 1 \
  --dry-run
"""