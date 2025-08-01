SAVE_DIR=../../../outputs/longbench

TASKS=("qasper" "narrativeqa" "hotpotqa" "multifieldqa_en" "gov_report" "triviaqa")
model=llama2-7b-chat-4k
hf_cache_dir=../../llm_ckpts
num_samples=25

CRS=(0.4 0.6 0.8)
METHODS=("h2o" "obc_p1" "obc_p2")

for task in "${TASKS[@]}"
do
    python -u pred.py \
        --model ${model} --task ${task} --num_samples ${num_samples} \
        --save_dir ${SAVE_DIR} \
        --hf_cache_dir ${hf_cache_dir} --precision fp16 \
        --cache_type full 

    for cr in "${CRS[@]}"; do
        for method in "${METHODS[@]}"; do
            python -u pred.py \
                --model ${model} --task ${task} --num_samples ${num_samples} \
                --cache_type ${method} --cache_ratio ${cr} --hf_cache_dir ${hf_cache_dir} --precision fp16 \
                --save_dir ${SAVE_DIR}
        done
    done
done

python -u eval.py --model ${model} --save_dir ${SAVE_DIR}