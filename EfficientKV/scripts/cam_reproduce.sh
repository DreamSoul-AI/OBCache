

python eval_gen.py \
    --input_path ../data/helm/xsum_0shot.jsonl \
    --save_path ../exp_summ/ \
    --exp_name llama7bchat_xsum0shot_cam+h2o_128_128 \
    --model_name llama \
    --cache_config_path conf/kv/cam_w_h2o.yaml \
    --num_eval_sample 100


python eval_gen.py \
    --input_path ../data/helm/xsum_0shot.jsonl \
    --save_path ../exp_summ/ \
    --exp_name llama7bchat_xsum0shot_cam+sink_0.15_0.15 \
    --model_name llama \
    --cache_config_path conf/kv/cam_w_sink_ratio.yaml \
    --num_eval_sample 100