Code in this folder is designed to implement large-scale experimental pipelines.

# lm-eval-harness

## Structure
`/experiments`:
- `/data`: save all intermediate files generated during the process and the final result files.
- `/lm_eval`: some essential tools copied from `lm-evaluation-harness` official repo.
- `/tasks`: useful tools adapted from H2O official repo.
- `generate_td.py`: generate task data and load the given model to inference. (All the data generated will be saved in `/data` ) 
- `eval_lm.py`: evaluate the inference results.
- `make.py`: a pipeline to generate the bash scripts for the experiments.

## Usage

An usage example is provided below.
- Model: `Qwen/Qwen2-0.5B-Instruct`
- Benchmark: `OpenBookQA`, `PiQA`, `Winogrande`

1. **Generate exp scripts**:
    > Note: If use the param `dry-run`, the `make.py` will only generate the exp script without execution.
```bash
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
```
    All the bash scripts will be saved in `.data/run_exp.sh`


2. **Run the exp scripts**:
    If you didn't use `dry-run` in the previous step, the evaluation was automatically executed on the CPU. To  run the script **separately**, use:
```bash
bash .data/run_exp.sh
```

## Example folder 
An example of `data` folder can be found at `./example_data`.
```bash
example_data/
|__ eval_results/
    |__ ...
|__ inference_results/
    |__ ...
|__ task_data/
    |__ ...
|__ run_exp.sh
```


## TODO
- [x] Add processing logic for cache parameters (such as `window_ratio`, `special_ratio`, and other configurations).
- [ ] Implement a more streamlined experimental pipeline to prevent errors caused by inconsistent input parameters. (maybe use some bash scripts)
    - [x] Modify the experiment pipeline by referencing [RPipe](https://github.com/diaoenmao/RPipe/tree/main), using the `make.py` file. (03/15/2025)
- [ ] Add more benchmarks