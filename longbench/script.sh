cd longBench

# "qasper" "narrativeqa" "hotpotqa" "multifieldqa_en" "gov_report" "triviaqa"
model="qwen2-0.5b-instruct"
num_samples=20
for task in "multifieldqa_en"
do
    python -u pred.py \
        --model ${model} --task ${task} --num_samples ${num_samples} \
        --method full 

    for cr in 0.4 0.6 0.8; do
        for method in "h2o" "obc_p1" "obc_p2"; do
            python -u pred.py \
                --model ${model} --task ${task} --num_samples ${num_samples} \
                --method ${method} --cr ${cr}
        done
    done
done

python -u eval.py --model ${model}