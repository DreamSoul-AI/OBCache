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
- Cache: `h2o`, `sink`, `cam`

1. **Generate exp scripts**:
    
All the commands will be saved in `./output/script/run.sh`, and cfg files will be saved in `./output/config`.
> Note: If use the param `dry-run`, the `make.py` will only generate the exp script without execution.

```bash
python make.py \
  --datasets openbookqa,piqa,winogrande \
  --model-names Qwen/Qwen2-0.5B-Instruct \
  --cache-type h2o,sink,cam \
  --evict-methods h2o,sink \
  --num-merge-tokens 32 \
  --num-gpus 1 \
  --parallel 1 \
  --dry-run
```


2. **Run the exp scripts**:

If you didn't use `dry-run` in the previous step, the evaluation was automatically executed on the CPU. To  run the script **separately**, use:
```bash
bash ./output/script/run.sh
```

## Example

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
- [x] Implement a more streamlined experimental pipeline.
    - [ ] Modify the experiment pipeline by referencing [RPipe](https://github.com/diaoenmao/RPipe/tree/main), using the `make.py` file. (03/15/2025)
- [ ] Does cache setting (e.g. `ratio`) need to be combined with other parameters? 
- [ ] Add more benchmarks