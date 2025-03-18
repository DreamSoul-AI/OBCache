# import argparse
# import os
# import subprocess
# from urllib.parse import quote

# def parse_args():
#     parser = argparse.ArgumentParser(description='Experiment Pipeline Generator')
#     parser.add_argument('--datasets', type=str, required=True,
#                       help='Comma-separated dataset list (e.g., "openbookqa,piqa,arc")')
#     parser.add_argument('--model-name', type=str, required=True,
#                       help='Pretrained model identifier (e.g., Qwen/Qwen1.5-7B)')
#     parser.add_argument('--cache-type', type=str, default="h2o",
#                       help='Cache type: h2o/sink/dynamic')
#     parser.add_argument('--window-ratio', type=float, default=0.2)
#     parser.add_argument('--special-ratio', type=float, default=0.1)
#     parser.add_argument('--num-fewshot', type=int, default=0)
#     parser.add_argument('--num-gpus', type=int, default=1,
#                       help='Number of available GPUs')
#     parser.add_argument('--parallel', type=int, default=1,
#                       help='Number of parallel processes per GPU')
#     parser.add_argument('--dry-run', action='store_true',
#                       help='Generate commands without execution') # dry run
#     return parser.parse_args()

# def sanitize_model_name(model_name: str) -> str:
#     """Convert model names to filesystem-safe format"""
#     return quote(model_name.replace('/', '_'), safe='')

# def build_paths(dataset: str, args) -> dict:
#     # construct base directories
#     base_dirs = ['./data/tasks', './data/inference_results']
#     for d in base_dirs:
#         os.makedirs(d, exist_ok=True)

#     # generate standard file paths
#     safe_model_name = sanitize_model_name(args.model_name)
#     return {
#         'output_path': os.path.join(
#             './data/tasks',
#             f"{dataset}_{args.num_fewshot}.jsonl"
#         ),
#         'result_path': os.path.join(
#             './data/inference_results',
#             f"{dataset}_{args.num_fewshot}_{safe_model_name}_{args.cache_type}.jsonl"
#         )
#     }

# def build_command(dataset: str, args) -> str:
#     paths = build_paths(dataset, args)
#     return f"""
# python generate_td.py \\
#     --task-name {dataset} \\
#     --model-name {args.model_name} \\
#     --cache-type {args.cache_type} \\
#     --window-ratio {args.window_ratio} \\
#     --special-ratio {args.special_ratio} \\
#     --num-fewshot {args.num_fewshot} \\
#     --output-path "{paths['output_path']}" \\
#     --result-path "{paths['result_path']}" \\
#     --cache-dir ../../checkpoint/
#     """

# def generate_gpu_assignments(num_gpus, parallel):
#     return [str(gpu_id) for gpu_id in range(num_gpus) for _ in range(parallel)]

# def main():
#     args = parse_args()
#     datasets = [d.strip() for d in args.datasets.split(',')]
    
#     # generate all commands
#     commands = []
#     for dataset in datasets:
#         cmd = build_command(dataset, args)
#         commands.append(cmd.strip())

#     # gpu assignments
#     gpu_assignments = generate_gpu_assignments(args.num_gpus, args.parallel)
    
#     # make and run scripts
#     script = ["#!/bin/bash\n"]
#     for i, cmd in enumerate(commands):
#         gpu = gpu_assignments[i % len(gpu_assignments)]
#         script.append(f"CUDA_VISIBLE_DEVICES={gpu} {cmd} &")
        
#         if (i+1) % (args.num_gpus * args.parallel) == 0:
#             script.append("wait\n")
    
#     script.append("wait\n")  # wait
    
#     # save scripts
#     script_path = './data/run_experiments.sh'
#     with open(script_path, 'w') as f:
#         f.write('\n'.join(script))
    
#     os.chmod(script_path, 0o755)
    
#     if not args.dry_run: # just save scripts, dont execute.
#         subprocess.run([script_path], check=True)
#     else:
#         print("Generated commands:\n" + '\n'.join(commands))

# if __name__ == '__main__':
#     main()

# """
# python make.py \
#     --datasets openbookqa,piqa,arc \
#     --model-name Qwen/Qwen2-0.5B-Instruct \
#     --cache-type h2o \
#     --window-ratio 0.2 \
#     --special-ratio 0.1 \
#     --num-fewshot 0 \
#     --dry-run
# """

import argparse
import os
import subprocess
from urllib.parse import quote

def parse_args():
    parser = argparse.ArgumentParser(description='Experiment Pipeline Generator')
    parser.add_argument('--datasets', type=str, required=True,
                      help='Comma-separated dataset list (e.g., "openbookqa,piqa,arc")')
    parser.add_argument('--model-name', type=str, required=True,
                      help='Pretrained model identifier (e.g., Qwen/Qwen2-0.5B-Instruct)')
    parser.add_argument('--cache-type', type=str, default="h2o",
                      help='Cache type: h2o/sink/dynamic')
    parser.add_argument('--window-ratio', type=float, default=0.2) # window_ratio = special_ratio + recent_ratio
    parser.add_argument('--special-ratio', type=float, default=0.1)
    parser.add_argument('--num-fewshot', type=int, default=0)
    parser.add_argument('--num-gpus', type=int, default=1,
                      help='Number of available GPUs')
    parser.add_argument('--parallel', type=int, default=1,
                      help='Number of parallel processes per GPU')
    parser.add_argument('--dry-run', action='store_true',
                      help='Generate commands without execution')
    parser.add_argument('--eval-output-dir', type=str, default='./data/eval_results',
                      help='Directory to save evaluation results') 
    return parser.parse_args()

def sanitize_model_name(model_name: str) -> str:
    return quote(model_name.replace('/', '_'), safe='')

def build_paths(dataset: str, args) -> dict:
    base_dirs = ['./data/tasks', './data/inference_results', args.eval_output_dir]
    for d in base_dirs:
        os.makedirs(d, exist_ok=True)

    safe_model_name = sanitize_model_name(args.model_name)
    return {
        'output_path': os.path.join(
            './data/tasks',
            f"{dataset}_{args.num_fewshot}.jsonl"
        ),
        'result_path': os.path.join(
            './data/inference_results',
            f"{dataset}_{args.num_fewshot}_{safe_model_name}_{args.cache_type}.jsonl"
        ),
        'eval_path': os.path.join(
            args.eval_output_dir,
            f"{dataset}_{args.num_fewshot}_{safe_model_name}_{args.cache_type}_eval.json"
        )
    }

def build_command(dataset: str, args) -> str:
    paths = build_paths(dataset, args)
    return f"""
python generate_td.py \\
    --task-name {dataset} \\
    --model-name {args.model_name} \\
    --cache-type {args.cache_type} \\
    --window-ratio {args.window_ratio} \\
    --special-ratio {args.special_ratio} \\
    --num-fewshot {args.num_fewshot} \\
    --output-path "{paths['output_path']}" \\
    --result-path "{paths['result_path']}" \\
    --cache-dir ../../checkpoint/
    """

def build_eval_command(dataset: str, result_path: str, args) -> str:
    return f"""
python eval_lm.py \\
    --task-name {dataset} \\
    --input-path "{result_path}" \\
    --save-dir "{args.eval_output_dir}" \\
    --model-type "{args.model_name.split('/')[-1]}" \\
    --cache-type {args.cache_type} \\
    --window-ratio {args.window_ratio} \\
    --special-ratio {args.special_ratio} \\
    --num-fewshot {args.num_fewshot}
    """

def generate_gpu_assignments(num_gpus, parallel):
    return [str(gpu_id) for gpu_id in range(num_gpus) for _ in range(parallel)]

def main():
    args = parse_args()
    datasets = [d.strip() for d in args.datasets.split(',')]
    
    # generate inference command and result path
    inference_commands = []
    result_paths = []
    for dataset in datasets:
        paths = build_paths(dataset, args)
        cmd = build_command(dataset, args)
        inference_commands.append(cmd.strip())
        result_paths.append(paths['result_path'])
    
    # generate eval command
    eval_commands = []
    for dataset, result_path in zip(datasets, result_paths):
        cmd = build_eval_command(dataset, result_path, args)
        eval_commands.append(cmd.strip())
    
    # create full script
    full_script = ["#!/bin/bash\n"]
    full_script.append("echo '========== Inference Phase =========='")
    
    # add inference commands
    gpu_assignments = generate_gpu_assignments(args.num_gpus, args.parallel)
    for i, cmd in enumerate(inference_commands):
        gpu = gpu_assignments[i % len(gpu_assignments)]
        full_script.append(f"CUDA_VISIBLE_DEVICES={gpu} {cmd} &")
        if (i+1) % (args.num_gpus * args.parallel) == 0:
            full_script.append("wait\n")
    
    full_script.append("wait") 
    full_script.append("\necho '========== Evaluation Phase =========='")
    
    # add eval commands
    for cmd in eval_commands:
        full_script.append(f"{cmd}")
    
    full_script.append("echo 'All tasks completed!'")
    
    # save scripts
    script_path = './data/run_exp.sh'
    with open(script_path, 'w') as f:
        f.write('\n'.join(full_script))
    
    os.chmod(script_path, 0o755)
    
    if not args.dry_run:
        subprocess.run([script_path], check=True)
    else:
        print("Generated full pipeline commands:\n" + '\n'.join(full_script))

if __name__ == '__main__':
    main()


"""
python make.py \
    --datasets openbookqa,piqa,winogrande \
    --model-name Qwen/Qwen2-0.5B-Instruct \
    --cache-type h2o \
    --window-ratio 0.2 \
    --special-ratio 0.1 \
    --num-fewshot 0 \
    --eval-output-dir ./data/eval_results \
    --num-gpus 1 \
    --parallel 1 \
    --dry-run
"""