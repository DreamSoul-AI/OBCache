## Long Seq LLMs

At this moment, this repo only supports OPT models and adopts [H2O](https://arxiv.org/abs/2306.14048) KV eviction approach. 

### Tentative Structure
- `eval/`: folders for conducting LLM evaluation benchmarks
- `models/`: modified hf LLM structures for improved long seq performance

- `eval_perplexity.py`: implemented for perplexity evaluation (wikitext, ...)
- `eval_summ.py`: implemented for summarization tasks (and can be adapted for any task-based benchmark evaluation)
- `eval_streaming_gen.py`: implemented for real-time streaming and generation 

### TODO:
1. implement real pruning (instead of attention mask), and evaluate on long ctx benchmarks
2. add [attention sink](https://arxiv.org/abs/2309.17453), 
2. conduct attention pattern analysis; conduct token pruning analysis
4. add our test-time learning embedding decoding approach