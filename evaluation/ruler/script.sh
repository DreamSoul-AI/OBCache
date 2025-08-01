ROOT_DIR=../../../outputs/exp_niah

# MODEL_NAME=Qwen2-0.5B-Instruct
# MODEL_PATH=../../../../../Models/Qwen2-0.5B-Instruct
MODEL_NAME=Llama-2-7b-chat-hf
MODEL_PATH=meta-llama/Llama-2-7b-chat-hf
CACHE_DIR=../../../llm_ckpts

MAX_SEQ_LEN=1024
BENCHMARK=niah_single_2
RESULTS_DIR="$ROOT_DIR/$MODEL_NAME/$MAX_SEQ_LEN"

DATA_DIR="$RESULTS_DIR/data"
PRED_DIR="$RESULTS_DIR/pred"

NUM_SAMPLES=250

CRS=(0.4 0.6 0.8)
METHODS=(h2o obc_p1 obc_p2)

python data/synthetic/niah.py \
    --save_dir=$DATA_DIR \
    --save_name=$BENCHMARK \
    --tokenizer_path=$MODEL_PATH \
    --tokenizer_type=hf \
    --hf_cache_dir=$CACHE_DIR \
    --max_seq_length=$MAX_SEQ_LEN \
    --tokens_to_generate=128 \
    --num_samples=$NUM_SAMPLES \
    --template="Some special magic {type_needle_v} are hidden within the following text. Make sure to memorize it. I will quiz you about the {type_needle_v} afterwards.\n{context}\nWhat are all the special magic {type_needle_v} for {query} mentioned in the provided text? The special magic {type_needle_v} for {query} mentioned in the provided text are"

# inference
python pred.py \
    --data_path "$DATA_DIR/$BENCHMARK/validation.jsonl" \
    --save_dir $PRED_DIR \
    --model_name_or_path $MODEL_PATH \
    --hf_cache_dir $CACHE_DIR \
    --precision fp16 \
    --cache_type full 

for cr in ${CRS[@]}; do
    for method in ${METHODS[@]}; do
        python pred.py \
            --data_path "$DATA_DIR/$BENCHMARK/validation.jsonl" \
            --save_dir $PRED_DIR \
            --model_name_or_path $MODEL_PATH \
            --hf_cache_dir $CACHE_DIR \
            --precision fp16 \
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