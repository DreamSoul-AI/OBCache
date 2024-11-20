
## h2o (hh=1024, recent=1024)
python eval_streaming.py \
    --model_name facebook/opt-1.3b \
    --input_path ../../data/llm_judge/mt_bench.jsonl \
    --exp_name streaming_opt1.3b_h2o_1024_1024 \
    --enable_h2o_cache \
    --hh_size 1024 \
    --recent_size 1023 \
    --max_gen_len 512 \
    --sample_num 20 \
    --cache_dir ../../

## attention sink (sink=4, recent=2044)
python eval_streaming.py \
    --model_name facebook/opt-1.3b \
    --input_path ../../data/llm_judge/mt_bench.jsonl \
    --exp_name streaming_opt1.3b_4_2044 \
    --enable_sink_cache \
    --sink_size 4 \
    --recent_size 2043 \
    --max_gen_len 512 \
    --sample_num 20 \
    --cache_dir ../../