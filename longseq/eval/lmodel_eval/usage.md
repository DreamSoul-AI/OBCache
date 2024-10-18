## Usage

Implemented evaluation part based on [lm-eval-harness](https://github.com/EleutherAI/lm-evaluation-harness). 

### Structure 
- `func/data.py`: datasets loader
- `func/eval.py`: functions for calculate perplexity (based on wikitext2) and accuracy (based on lm-eval-harness) respectively.
- `run_eval.py`: computing metric results on the model, with result stats saved into `./results/ppl_results.json` and `./results/zero_shot_results.json`
    -  `task_list` can be selected as needed.

### How to run the eval script
Run the following commands sequentially:
```shell
git clone https://github.com/EleutherAI/lm-evaluation-harness.git
cd lm-evaluation-harness
pip install -e .
cd ..

# gpt2 is a test model
python run_eval.py --model openai-community/gpt2 --save ./results --eval_zero_shot
```