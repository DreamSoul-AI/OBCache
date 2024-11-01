# full cache
python eval_summ.py \
    --model_name facebook/opt-125m \
    --input_path ../../data/helm/xsum_0shot.jsonl \
    --output_path ../../outputs/h2o \
    --exp_name xsum0shot_opt125m_full \
    --sample_num 200 \
    --cache_dir ../../ 


python eval_summ.py \
    --model_name facebook/opt-125m \
    --input_path ../../data/helm/xsum_0shot.jsonl \
    --output_path ../../outputs/h2o \
    --hh_ratio 0.0 \
    --recent_ratio 0.2 \
    --exp_name xsum0shot_opt125m_0.0_0.2 \
    --sample_num 200 \
    --cache_dir ../../ \
    --enable_h2o_cache 


python eval_summ.py \
    --model_name facebook/opt-125m \
    --input_path ../../data/helm/xsum_0shot.jsonl \
    --output_path ../../outputs/h2o \
    --hh_ratio 0.1 \
    --recent_ratio 0.1 \
    --exp_name xsum0shot_opt125m_0.1_0.1 \
    --sample_num 200 \
    --cache_dir ../../ \
    --enable_h2o_cache 