
python eval_gen.py \
    --input_path ../data/helm/xsum_0shot.jsonl \
    --save_path ../exp_summ/ \
    --exp_name llama7bchat_xsum0shot_sink_4_252 \
    --model_name llama \
    --cache_config_path conf/kv/sink_base.yaml \
    --num_eval_sample 100


python eval_gen.py \
    --input_path ../data/helm/xsum_0shot.jsonl \
    --save_path ../exp_summ/ \
    --exp_name llama7bchat_xsum0shot_sink_0.15_0.15 \
    --model_name llama \
    --cache_config_path conf/kv/sink_base_ratio.yaml \
    --num_eval_sample 100