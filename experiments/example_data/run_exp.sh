#!/bin/bash

echo '========== Inference Phase =========='
CUDA_VISIBLE_DEVICES=0 python generate_td.py \
    --task-name openbookqa \
    --model-name Qwen/Qwen2-0.5B-Instruct \
    --cache-type h2o \
    --window-ratio 0.2 \
    --special-ratio 0.1 \
    --num-fewshot 0 \
    --output-path "./data/tasks/openbookqa_0.jsonl" \
    --result-path "./data/inference_results/openbookqa_0_Qwen_Qwen2-0.5B-Instruct_h2o.jsonl" \
    --cache-dir ../../checkpoint/ &
wait

CUDA_VISIBLE_DEVICES=0 python generate_td.py \
    --task-name piqa \
    --model-name Qwen/Qwen2-0.5B-Instruct \
    --cache-type h2o \
    --window-ratio 0.2 \
    --special-ratio 0.1 \
    --num-fewshot 0 \
    --output-path "./data/tasks/piqa_0.jsonl" \
    --result-path "./data/inference_results/piqa_0_Qwen_Qwen2-0.5B-Instruct_h2o.jsonl" \
    --cache-dir ../../checkpoint/ &
wait

CUDA_VISIBLE_DEVICES=0 python generate_td.py \
    --task-name winogrande \
    --model-name Qwen/Qwen2-0.5B-Instruct \
    --cache-type h2o \
    --window-ratio 0.2 \
    --special-ratio 0.1 \
    --num-fewshot 0 \
    --output-path "./data/tasks/winogrande_0.jsonl" \
    --result-path "./data/inference_results/winogrande_0_Qwen_Qwen2-0.5B-Instruct_h2o.jsonl" \
    --cache-dir ../../checkpoint/ &
wait

wait

echo '========== Evaluation Phase =========='
python eval_lm.py \
    --task-name openbookqa \
    --input-path "./data/inference_results/openbookqa_0_Qwen_Qwen2-0.5B-Instruct_h2o.jsonl" \
    --save-dir "./data/eval_results" \
    --model-type "Qwen2-0.5B-Instruct" \
    --cache-type h2o \
    --window-ratio 0.2 \
    --special-ratio 0.1 \
    --num-fewshot 0
python eval_lm.py \
    --task-name piqa \
    --input-path "./data/inference_results/piqa_0_Qwen_Qwen2-0.5B-Instruct_h2o.jsonl" \
    --save-dir "./data/eval_results" \
    --model-type "Qwen2-0.5B-Instruct" \
    --cache-type h2o \
    --window-ratio 0.2 \
    --special-ratio 0.1 \
    --num-fewshot 0
python eval_lm.py \
    --task-name winogrande \
    --input-path "./data/inference_results/winogrande_0_Qwen_Qwen2-0.5B-Instruct_h2o.jsonl" \
    --save-dir "./data/eval_results" \
    --model-type "Qwen2-0.5B-Instruct" \
    --cache-type h2o \
    --window-ratio 0.2 \
    --special-ratio 0.1 \
    --num-fewshot 0
echo 'All tasks completed!'