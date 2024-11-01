## full cache
python eval_perplexity.py \
    --model_name facebook/opt-125m \
    --output_path ../../outputs/h2o \
    --exp_name wikitext_opt125m_full \
    --sample_num 5000 \
    --eval_token_num 2000 \
    --cache_dir ../../ \
    --no_cuda


python eval_perplexity.py \
    --model_name facebook/opt-125m \
    --output_path ../../outputs/h2o \
    --exp_name wikitext_opt125m_0_280 \
    --hh_size 0 \
    --recent_size 280 \
    --sample_num 5000 \
    --eval_token_num 2000 \
    --cache_dir ../../ \
    --enable_h2o_cache \
    --no_cuda


python eval_perplexity.py \
    --model_name facebook/opt-125m \
    --output_path ../../outputs/h2o \
    --exp_name wikitext_opt125m_24_256 \
    --hh_size 24 \
    --recent_size 256 \
    --sample_num 5000 \
    --eval_token_num 2000 \
    --cache_dir ../../ \
    --enable_h2o_cache \
    --no_cuda
