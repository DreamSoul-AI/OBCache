#!/bin/bash
echo '========== Experiment Pipeline Start =========='

# --- Inference Commands ---
CUDA_VISIBLE_DEVICES=0 python generate_td.py \
        --task-name openbookqa \
        --model-name Qwen/Qwen2-0.5B-Instruct \
        --cache-type h2o \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0 &
wait

CUDA_VISIBLE_DEVICES=0 python generate_td.py \
        --task-name openbookqa \
        --model-name Qwen/Qwen2-0.5B-Instruct \
        --cache-type sink \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0 &
wait

CUDA_VISIBLE_DEVICES=0 python generate_td.py \
        --task-name openbookqa \
        --model-name Qwen/Qwen2-0.5B-Instruct \
        --cache-type cam \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0 --evict-method h2o --num-merge-tokens 32 &
wait

CUDA_VISIBLE_DEVICES=0 python generate_td.py \
        --task-name openbookqa \
        --model-name Qwen/Qwen2-0.5B-Instruct \
        --cache-type cam \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0 --evict-method sink --num-merge-tokens 32 &
wait

CUDA_VISIBLE_DEVICES=0 python generate_td.py \
        --task-name piqa \
        --model-name Qwen/Qwen2-0.5B-Instruct \
        --cache-type h2o \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0 &
wait

CUDA_VISIBLE_DEVICES=0 python generate_td.py \
        --task-name piqa \
        --model-name Qwen/Qwen2-0.5B-Instruct \
        --cache-type sink \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0 &
wait

CUDA_VISIBLE_DEVICES=0 python generate_td.py \
        --task-name piqa \
        --model-name Qwen/Qwen2-0.5B-Instruct \
        --cache-type cam \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0 --evict-method h2o --num-merge-tokens 32 &
wait

CUDA_VISIBLE_DEVICES=0 python generate_td.py \
        --task-name piqa \
        --model-name Qwen/Qwen2-0.5B-Instruct \
        --cache-type cam \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0 --evict-method sink --num-merge-tokens 32 &
wait

CUDA_VISIBLE_DEVICES=0 python generate_td.py \
        --task-name winogrande \
        --model-name Qwen/Qwen2-0.5B-Instruct \
        --cache-type h2o \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0 &
wait

CUDA_VISIBLE_DEVICES=0 python generate_td.py \
        --task-name winogrande \
        --model-name Qwen/Qwen2-0.5B-Instruct \
        --cache-type sink \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0 &
wait

CUDA_VISIBLE_DEVICES=0 python generate_td.py \
        --task-name winogrande \
        --model-name Qwen/Qwen2-0.5B-Instruct \
        --cache-type cam \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0 --evict-method h2o --num-merge-tokens 32 &
wait

CUDA_VISIBLE_DEVICES=0 python generate_td.py \
        --task-name winogrande \
        --model-name Qwen/Qwen2-0.5B-Instruct \
        --cache-type cam \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0 --evict-method sink --num-merge-tokens 32 &
wait

wait  # wait for all inference jobs to finish

# --- Evaluation Commands ---
python eval_lm.py \
        --task-name openbookqa \
        --input-path ./data/inference_results/openbookqa_0_Qwen_Qwen2-0.5B-Instruct_h2o.jsonl \
        --save-dir ./data/eval_results \
        --model-type Qwen2-0.5B-Instruct \
        --cache-type h2o \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0
python eval_lm.py \
        --task-name openbookqa \
        --input-path ./data/inference_results/openbookqa_0_Qwen_Qwen2-0.5B-Instruct_sink.jsonl \
        --save-dir ./data/eval_results \
        --model-type Qwen2-0.5B-Instruct \
        --cache-type sink \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0
python eval_lm.py \
        --task-name openbookqa \
        --input-path ./data/inference_results/openbookqa_0_Qwen_Qwen2-0.5B-Instruct_cam_h2o32.jsonl \
        --save-dir ./data/eval_results \
        --model-type Qwen2-0.5B-Instruct \
        --cache-type cam \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0 \
        --evict-method h2o \
        --num-merge-tokens 32
python eval_lm.py \
        --task-name openbookqa \
        --input-path ./data/inference_results/openbookqa_0_Qwen_Qwen2-0.5B-Instruct_cam_sink32.jsonl \
        --save-dir ./data/eval_results \
        --model-type Qwen2-0.5B-Instruct \
        --cache-type cam \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0 \
        --evict-method sink \
        --num-merge-tokens 32
python eval_lm.py \
        --task-name piqa \
        --input-path ./data/inference_results/piqa_0_Qwen_Qwen2-0.5B-Instruct_h2o.jsonl \
        --save-dir ./data/eval_results \
        --model-type Qwen2-0.5B-Instruct \
        --cache-type h2o \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0
python eval_lm.py \
        --task-name piqa \
        --input-path ./data/inference_results/piqa_0_Qwen_Qwen2-0.5B-Instruct_sink.jsonl \
        --save-dir ./data/eval_results \
        --model-type Qwen2-0.5B-Instruct \
        --cache-type sink \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0
python eval_lm.py \
        --task-name piqa \
        --input-path ./data/inference_results/piqa_0_Qwen_Qwen2-0.5B-Instruct_cam_h2o32.jsonl \
        --save-dir ./data/eval_results \
        --model-type Qwen2-0.5B-Instruct \
        --cache-type cam \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0 \
        --evict-method h2o \
        --num-merge-tokens 32
python eval_lm.py \
        --task-name piqa \
        --input-path ./data/inference_results/piqa_0_Qwen_Qwen2-0.5B-Instruct_cam_sink32.jsonl \
        --save-dir ./data/eval_results \
        --model-type Qwen2-0.5B-Instruct \
        --cache-type cam \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0 \
        --evict-method sink \
        --num-merge-tokens 32
python eval_lm.py \
        --task-name winogrande \
        --input-path ./data/inference_results/winogrande_0_Qwen_Qwen2-0.5B-Instruct_h2o.jsonl \
        --save-dir ./data/eval_results \
        --model-type Qwen2-0.5B-Instruct \
        --cache-type h2o \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0
python eval_lm.py \
        --task-name winogrande \
        --input-path ./data/inference_results/winogrande_0_Qwen_Qwen2-0.5B-Instruct_sink.jsonl \
        --save-dir ./data/eval_results \
        --model-type Qwen2-0.5B-Instruct \
        --cache-type sink \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0
python eval_lm.py \
        --task-name winogrande \
        --input-path ./data/inference_results/winogrande_0_Qwen_Qwen2-0.5B-Instruct_cam_h2o32.jsonl \
        --save-dir ./data/eval_results \
        --model-type Qwen2-0.5B-Instruct \
        --cache-type cam \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0 \
        --evict-method h2o \
        --num-merge-tokens 32
python eval_lm.py \
        --task-name winogrande \
        --input-path ./data/inference_results/winogrande_0_Qwen_Qwen2-0.5B-Instruct_cam_sink32.jsonl \
        --save-dir ./data/eval_results \
        --model-type Qwen2-0.5B-Instruct \
        --cache-type cam \
        --window-ratio 0.2 \
        --special-ratio 0.1 \
        --num-fewshot 0 \
        --evict-method sink \
        --num-merge-tokens 32