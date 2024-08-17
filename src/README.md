# VQ4KV

## Install Dependencies 
```ruby
pip install -r requirements
```

## Run the Baseline

```ruby
python main.py \
    --exp_name opt_kv4vq \
    --wandb_logging VQ4KV \
    --device cuda \
    --cfg_path ./conf/vq_opt.yaml \
    --save_path ../output \
    --seed 1234
```
This trains vq4kv on `facebook/opt` model series. For detail configurations, refer to `./conf/experiment.yaml`

## Repository Structure

Below is the current repository structure

#### `dataset/`
  - `wikitext.py`: handles wikitext dataset (downloading and loading) from huggingface 
  - `utils.py`: utilities

#### `models/`
  - `vq_opt.py`: handles modified `OPTAttentionVQ` from hugginface `OPTModel` (the core methods)
  - `utils.py`: utilities

#### `vq/`
  - `base.py`: `_BaseVectorQuantize` for all VQ modules to inherit
  - `vector_quantize.py`: handles basic `VectorQuantize`, EMA version `VectorQuantizeEMA`

#### `scripts/`
  - `trainer.py`: main trainer 
  - `metrics.py`: handles metrics, e.g., navigate codebook utilization
  - `utils.py`: utilities

#### `conf/`
  - `vq_opt.yaml`: configuration file for data, model, experiment

#### `data.py`
  - handles dataloaders building

#### `main.py`
  - main script to run experiments