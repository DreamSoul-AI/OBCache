ROOT_DIR=../exp_niah

MODEL_NAME=Qwen2-0.5B-Instruct
MODEL_PATH=../../../../../Models/Qwen2-0.5B-Instruct
# MODEL_NAME=Meta-Llama-3-8B-Instruct
# MODEL_PATH=meta-llama/Meta-Llama-3-8B-Instruct
CACHE_DIR=../../../llm_ckpts

MAX_SEQ_LEN=4096
TASK=niah_single_2
RESULTS_DIR="$ROOT_DIR/$MODEL_NAME/$MAX_SEQ_LEN"

DATA_DIR="$RESULTS_DIR/data"
PRED_DIR="$RESULTS_DIR/pred"

NUM_SAMPLES=100

CRS=(0.6 0.8)
METHODS=(h2o obc_value_p2 obc_key_p2 obc_value_key_p2)

python data/prepare.py \
    --save_dir=$DATA_DIR \
    --benchmark synthetic \
    --task=niah_single_2 \
    --tokenizer_path=$MODEL_PATH \
    --tokenizer_type=hf \
    --hf_cache_dir=$CACHE_DIR \
    --max_seq_length=$MAX_SEQ_LEN \
    --model_template_type base \
    --num_samples=$NUM_SAMPLES 

# inference
python pred.py \
    --data_path "$DATA_DIR/$TASK/validation.jsonl" \
    --save_dir $PRED_DIR \
    --model_name_or_path $MODEL_PATH \
    --hf_cache_dir $CACHE_DIR \
    --precision fp16 \
    --cache_type full 

for cr in ${CRS[@]}; do
    for method in ${METHODS[@]}; do
        python pred.py \
            --data_path "$DATA_DIR/$TASK/validation.jsonl" \
            --save_dir $PRED_DIR \
            --model_name_or_path $MODEL_PATH \
            --hf_cache_dir $CACHE_DIR \
            --precision fp32 \
            --cache_type $method \
            --cache_ratio $cr
    done
done 

# evaluate
python eval/evaluate.py --data_dir "$PRED_DIR/full" --benchmark synthetic
for cr in ${CRS[@]}; do
    for method in ${METHODS[@]}; do
        python eval/evaluate.py --data_dir "$PRED_DIR/${method}_cr${cr}" --benchmark synthetic
    done
done