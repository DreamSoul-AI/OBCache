Code in this folder is designed to implement large-scale experimental pipelines.

# lm-eval-harness

## Structure
`/experiments`:
- `/data`: save all intermediate files generated during the process and the final result files.
- `/lm_eval`: some essential tools copied from `lm-evaluation-harness` official repo.
- `/tasks`: useful tools adapted from H2O official repo.
- `generate_td.py`: a pipeline to process multiple tasks, generate data and load the given model to inference. (All the data generated will be saved in `/data` ) 
- `eval_lm.py`: evaluate the inference results.

## Usage

An usage example is provided below.
- Model: `Qwen/Qwen2-0.5B-Instruct`
- Benchmark: `OpenBookQA`, `PiQA`, `Winogrande`

1. Generate data and inference:
```bash
python generate_td.py \
    --output-dir ./data/tasks \
    --result-dir ./data/inference_results \
    --datasets openbookqa,piqa,winogrande \
    --model-name Qwen/Qwen2-0.5B-Instruct \
    --cache-type dynamic \
    --num-fewshot 0
```

2. Evaluate the inference results:
```bash
python eval_lm.py \
    --datasets openbookqa,piqa,winogrande \
    --input-dir ./data/inference_results \
    --save-dir ./data/results-lm-eval \
    --model-type qwen \
    --cache-type dynamic \
    --num-fewshot 0
```

### TODO
- [ ] Need to add processing logic for cache parameters (such as `window_ratio`, `special_tokens_ratio`, and other configurations).
- [ ] Implement a more streamlined experimental pipeline to prevent errors caused by inconsistent input parameters. (maybe use some bash scripts)
    - [ ] Modify the experiment pipeline by referencing [RPipe](https://github.com/diaoenmao/RPipe/tree/main), using the `make.py` file. (03/15/2025)
- [ ] Add more benchmarks
- [ ] Improve file directory reading mechanism