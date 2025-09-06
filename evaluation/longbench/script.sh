SAVE_DIR=../../../obc_exp_results/exp_longbench
model=Llama-3-8B-Instruct-8k
hf_cache_dir=../../../llm_ckpts

TASKS=(narrativeqa qasper multifieldqa_en hotpotqa 2wikimqa musique triviaqa gov_report)
METHODS=(h2o obc_value_p2 obc_key_p2 obc_value_key_p2)

CRS=(0.1 0.2)
for cr in "${CRS[@]}"; do
    for task in "${TASKS[@]}"; do
        for method in "${METHODS[@]}"; do
            python -u pred.py \
                --model ${model} --task ${task} \
                --cache_type ${method} \
                --hf_cache_dir ${hf_cache_dir} \
                --precision bf16 \
                --flash_attn \
                --save_dir ${SAVE_DIR}
        done
    done
done

python -u eval.py --model ${model} --save_dir ${SAVE_DIR}