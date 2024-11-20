## full cache (cannot exceed pre-trained attention window)
python eval_summ.py \
    --model_name facebook/opt-125m \
    --input_path ../../data/helm/xsum_3shot.jsonl \
    --output_path ../../outputs/h2o \
    --exp_name xsum0shot_opt125m_full \
    --sample_num 100 \
    --cache_dir ../../ 

## recent only (maintain only the pre-trained window length in kv cache)
python eval_summ.py \
    --model_name facebook/opt-125m \
    --input_path ../../data/helm/xsum_3shot.jsonl \
    --output_path ../../outputs/sink \
    --exp_name xsum3shot_opt125m_0_2048 \
    --enable_sink_cache \
    --sink_size 0 \
    --recent_size 2047 \
    --sample_num 100 \
    --cache_dir ../../ \
    --no_cuda

## hh + recent (4 + 2044)
python eval_summ.py \
    --model_name facebook/opt-125m \
    --input_path ../../data/helm/xsum_3shot.jsonl \
    --output_path ../../outputs/h2o \
    --exp_name xsum3shot_opt125m_4_2044 \
    --enable_h2o_cache \
    --hh_size 4 \
    --recent_size 2043 \
    --sample_num 100 \
    --cache_dir ../../ \
    --no_cuda  
## hh + recent (1024 + 1024)
python eval_summ.py \
    --model_name facebook/opt-125m \
    --input_path ../../data/helm/xsum_3shot.jsonl \
    --output_path ../../outputs/h2o \
    --exp_name xsum3shot_opt125m_1024_1024 \
    --enable_h2o_cache \
    --hh_size 1024 \
    --recent_size 1023 \
    --sample_num 100 \
    --cache_dir ../../ \
    --no_cuda   

## sink + recent (4 + 2044)
python eval_summ.py \
    --model_name facebook/opt-125m \
    --input_path ../../data/helm/xsum_3shot.jsonl \
    --output_path ../../outputs/sink \
    --exp_name xsum3shot_opt125m_4_2044 \
    --enable_sink_cache \
    --sink_size 4 \
    --recent_size 2043 \
    --sample_num 100 \
    --cache_dir ../../ \
    --no_cuda 
## sink + recent (8 + 2040)
python eval_summ.py \
    --model_name facebook/opt-125m \
    --input_path ../../data/helm/xsum_3shot.jsonl \
    --output_path ../../outputs/sink \
    --exp_name xsum3shot_opt125m_8_2040 \
    --enable_sink_cache \
    --sink_size 8 \
    --recent_size 2040 \
    --sample_num 100 \
    --cache_dir ../../ \
    --no_cuda 