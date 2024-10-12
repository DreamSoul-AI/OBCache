## Usage 

Adapt from https://github.com/THUDM/LongBench/tree/main to evaluate long context LLM performance.

### Structure 
- `conf/`: stores task/dataset specific parameter setups
- `pred.py`: running LLM inference on the included long-bench datasets, with results saved into `output_path/pred/model_name/dataset.jsonl`
- `eval.py`: computing metric results on the decoding outputs, with result stats saved into `output_path/pred/model_name/result.json`

### Details
Following [Duanmu et al. (COLM '24)](https://openreview.net/forum?id=nI6JyFSnyV#discussion), we customize our experiments within the following tasks: 
- MultiFieldQA-en (F1 score): single-document QA
- 2WikiMultihopQA (F1 score): multi-document QA
- GovReport (ROUGE): summarization
- TREC (classification score): few-shot learning task
- LCC (similarity score): code completion
- RepoBench-P (similarity score): code completion
- Needle-in-a-Haystack (not in longbench)

For task details plz refer to https://github.com/THUDM/LongBench/blob/main/task.md 