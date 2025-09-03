SAVE_DIR=../exp_longbench

TASKS=("qasper" "narrativeqa" "hotpotqa" "multifieldqa_en" "triviaqa" "lcc" "repobench-p" "passage_retrieval_en" "passage_count" "gov_report" "2wikimqa" "musique")
model=Llama-2-7b-chat-4k
hf_cache_dir=../../../llm_ckpts
METHODS=("h2o" "obc_value_p2" "obc_key_p2" "obc_value_key_p2")

CRS=(0.2)
for task in "${TASKS[@]}"
do
    for cr in "${CRS[@]}"; do
        for method in "${METHODS[@]}"; do
            python -u pred.py \
                --model ${model} --task ${task} \
                --cache_type ${method} --cache_ratio ${cr} --hf_cache_dir ${hf_cache_dir} --precision fp16 \
                --save_dir ${SAVE_DIR}
        done
    done
done

for task in "${TASKS[@]}"
do  
    python -u pred.py \
            --model ${model} --task ${task} \
            --cache_type full \
            --hf_cache_dir ${hf_cache_dir} --precision fp16 \
            --save_dir ${SAVE_DIR}
    
    for method in "${METHODS[@]}"; do
        python -u pred.py \
            --model ${model} --task ${task} \
            --cache_type ${method} --num_recent 32 --num_special 992 \
            --use_ptb_window \
            --use_pooling \
            --prefill_evict_only \
            --hf_cache_dir ${hf_cache_dir} --precision fp16 \
            --flash_attn \
            --save_dir ${SAVE_DIR}
    done
done

python -u pred.py \
    --model ${model} --task qasper \
    --cache_type h2o --cache_ratio 0.2 --hf_cache_dir ${hf_cache_dir} --precision fp16 \
    --save_dir ${SAVE_DIR} --e

python -u eval.py --model ${model} --save_dir ${SAVE_DIR}