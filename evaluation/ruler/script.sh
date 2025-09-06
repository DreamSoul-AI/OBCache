ROOT_DIR=../../../obc_exp_results/exp_niah
MODEL_NAME=Meta-Llama-3.1-8B-Instruct
MODEL_PATH=meta-llama/Meta-Llama-3.1-8B-Instruct
CACHE_DIR=../../../llm_ckpts

MAX_SEQ_LEN=8192
TASK=niah_single_2
RESULTS_DIR="$ROOT_DIR/$MODEL_NAME/$MAX_SEQ_LEN"

DATA_DIR="$RESULTS_DIR/data"
PRED_DIR="$RESULTS_DIR/pred"

NUM_SAMPLES=200

echo "Preparing data..."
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

CRS=(0.2 0.4 0.6)
METHODS=(h2o+ptb_window snapkv obc_value_p2+maxpool obc_value_p2+avgpool obc_key_p2+maxpool obc_key_p2+avgpool obc_value_key_p2+maxpool obc_value_key_p2+avgpool)
echo "Running predictions..."
for cr in ${CRS[@]}; do
    for method in ${METHODS[@]}; do
        python pred.py \
            --data_path "$DATA_DIR/$TASK/validation.jsonl" \
            --save_dir $PRED_DIR \
            --model_name_or_path $MODEL_PATH \
            --hf_cache_dir $CACHE_DIR \
            --precision bf16 \
            --cache_type $method \
            --cache_ratio $cr \
            --flash_attn 
    done
done 

# evaluate
for cr in ${CRS[@]}; do
    for method in ${METHODS[@]}; do
        python eval/evaluate.py --data_dir "$PRED_DIR/${method}_cr${cr}"
    done
done