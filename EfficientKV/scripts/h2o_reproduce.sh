

python eval_gen.py \
    --input_path ../data/helm/xsum_0shot.jsonl \
    --save_path ../exp_summ/ \
    --exp_name llama7bchat_xsum0shot_h2o_128_128 \
    --model_name llama \
    --cache_config_path conf/kv/h2o_base.yaml \
    --num_eval_sample 100


python eval_gen.py \
    --input_path ../data/helm/xsum_0shot.jsonl \
    --save_path ../exp_summ/ \
    --exp_name llama7bchat_xsum0shot_h2o_0.1_0.1 \
    --model_name llama \
    --cache_config_path conf/kv/h2o_base_ratio.yaml \
    --num_eval_sample 100