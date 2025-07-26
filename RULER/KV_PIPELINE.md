## Evaluating NIAH Tasks for KV Eviction Algorithms
```bash
cd scripts
```

1. Generate Synthetic Data: 
2. 

```bash
ROOT_DIR="../outputs"
MODEL_NAME="Qwen2-0.5B-Instruct"
MODEL_PATH="/Users/tracy/Desktop/Qwen2-0.5B-Instruct"
MAX_SEQ_LEN=1024
BENCHMARK="niah_single_2"
RESULTS_DIR="${ROOT_DIR}/${MODEL_NAME}/${MAX_SEQ_LEN}"

DATA_DIR="${RESULTS_DIR}/data"
PRED_DIR="${RESULTS_DIR}/pred"

python data/synthetic/niah.py \
    --save_dir=${DATA_DIR} \
    --save_name=${BENCHMARK} \
    --tokenizer_path=${MODEL_PATH} \
    --tokenizer_type=hf \
    --max_seq_length=${MAX_SEQ_LEN} \
    --tokens_to_generate=128 \
    --num_samples=100 \
    --template="Some special magic {type_needle_v} are hidden within the following text. Make sure to memorize it. I will quiz you about the {type_needle_v} afterwards.\n{context}\nWhat are all the special magic {type_needle_v} for {query} mentioned in the provided text? The special magic {type_needle_v} for {query} mentioned in the provided text are"

python pred_kv.py \
    --data_path "${DATA_DIR}/${BENCHMARK}/validation.jsonl" \
    --save_dir ${PRED_DIR} \
    --model_name_or_path ${MODEL_PATH} \
    --method h2o \
    --cr 0.8

python pred_kv.py \
    --data_path "${DATA_DIR}/${BENCHMARK}/validation.jsonl" \
    --save_dir ${PRED_DIR} \
    --model_name_or_path ${MODEL_PATH} \
    --method obc_p1 \
    --cr 0.8

python pred_kv.py \
    --data_path "${DATA_DIR}/${BENCHMARK}/validation.jsonl" \
    --save_dir ${PRED_DIR} \
    --model_name_or_path ${MODEL_PATH} \
    --method obc_p2 \
    --cr 0.8 
    

python eval/evaluate.py \
    --data_dir "${PRED_DIR}/h2o_cr0.8" \
    --benchmark synthetic
```