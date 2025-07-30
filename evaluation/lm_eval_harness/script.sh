TASK_NAME=openbookqa
NUM_FEWSHOT=0
# LIMIT=10 testing

MODEL_NAME=llama2-7b-chat
MODEL_PATH=meta-llama/Llama-2-7b-chat-hf

CACHE_DIR=../../../llm_ckpts
SAVE_DIR=../../../outputs/lm_eval

python generate_data.py --task $TASK_NAME --save_dir $SAVE_DIR --num_fewshot $NUM_FEWSHOT #--limit $LIMIT

for method in full obc_p2 h2o obc_p1; do
    python pred.py \
            --data_dir $SAVE_DIR \
            --task $TASK_NAME \
            --num_fewshot $NUM_FEWSHOT \
            --save_dir $SAVE_DIR \
            --model_name $MODEL_NAME \
            --model_path $MODEL_PATH \
            --hf_cache_dir $CACHE_DIR \
            --precision fp16 \
            --window_ratio 0.2 \
            --heavy_ratio 0.1 \
            --method $method
done

python eval.py --save_dir $SAVE_DIR \
        --task $TASK_NAME --num_fewshot $NUM_FEWSHOT \
        --model_name $MODEL_NAME --model_path $MODEL_PATH \
        --hf_cache_dir $CACHE_DIR #--limit $LIMIT