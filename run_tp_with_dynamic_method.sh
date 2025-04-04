#!/bin/bash

# Check if the correct number of arguments are provided
if [ "$#" -ne 5 ]; then
    echo "Usage: $0 <tp_size> <model_type> <global_batch_size> <seq_length> <transposew>"
    exit 1
fi

# Tensor model parallel size
if [ "$1" -eq 4 ]; then
    export CUDA_VISIBLE_DEVICES=4,5,6,7
    TP_ARGS="--tensor-model-parallel-size 4"
    GPUS_PER_NODE=4
elif [ "$1" -eq 8 ]; then
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    TP_ARGS="--tensor-model-parallel-size 8"
    GPUS_PER_NODE=8
else
    echo "Invalid tensor model parallel size: $1"
    exit 1
fi

# Model type
if [ "$2" = "opt6" ]; then
    HIDDEN_SIZE=4096
    MODEL_ARGS="
        --num-layers 32 \
        --hidden-size 4096 \
        --num-attention-heads 32
    "
elif [ "$2" = "opt13" ]; then
    HIDDEN_SIZE=5120
    MODEL_ARGS="
        --num-layers 40 \
        --hidden-size 5120 \
        --num-attention-heads 40
    "
elif [ "$2" = "gpt3" ]; then
    HIDDEN_SIZE=2560
    MODEL_ARGS="
        --num-layers 32 \
        --hidden-size 2560 \
        --num-attention-heads 32
    "
else
    echo "Invalid model type: $2"
    exit 1
fi

# Batch size and sequence length
BATCH_ARGS="
    --global-batch-size $3 \
    --micro-batch-size $3
"

SEQ_ARGS="
    --seq-length $4 \
    --max-position-embeddings $4
"

# Custom transpose weight
if [ "$5" = "on" ]; then
    OUTPUT_ORIGIN=$(python3 dynamic.py -b $3 -d $HIDDEN_SIZE -t $1 -s $4 2>/dev/null)
    OUTPUT=$(echo "$OUTPUT_ORIGIN" | grep "^\[wqq\]:")
    declare -A KEYWORDS=(
        ["QKV"]="--custom-transpose-w-qkv"
        ["dense"]="--custom-transpose-w-dense"
        ["mlp1"]="--custom-transpose-w-mlp1"
        ["mlp2"]="--custom-transpose-w-mlp2"
        # ["llt"]="--custom-transpose-w-llt"
    )
    TRANS_ARGS=""
    for keyword in "${!KEYWORDS[@]}"; do
        if echo "$OUTPUT" | grep -q "$keyword"; then
            TRANS_ARGS="$TRANS_ARGS ${KEYWORDS[$keyword]}"
        fi
    done
    TW_ARGS="$TRANS_ARGS"
else
    TW_ARGS=""
fi

sleep 10

export CUDA_DEVICE_MAX_CONNECTIONS=1

get_free_port() {
    python3 -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()' 
}

# Change for multinode config
MASTER_ADDR=localhost
MASTER_PORT=$(get_free_port)
NNODES=1
NODE_RANK=0
WORLD_SIZE=$(($GPUS_PER_NODE * $NNODES))

base=$(pwd)

CHECKPOINT_PATH=$base"/data/ckpt" 
VOCAB_FILE=$base"/data/tokenizer/gpt2-vocab.json"
MERGE_FILE=$base"/data/tokenizer/gpt2-merges.txt"
DATA_PATH=$base"/data/dataset/if"

DISTRIBUTED_ARGS="
    --nproc_per_node $GPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT \
    --monitor_interval=300
"

TRAINING_ARGS="
    --transposew-granularity full \
    --transposew-method null \
    --lr 0.00015 \
    --train-iters 50 \
    --lr-decay-iters 320000 \
    --lr-decay-style cosine \
    --min-lr 1.0e-5 \
    --weight-decay 1e-2 \
    --lr-warmup-fraction .01 \
    --clip-grad 1.0 \
    --use-rotary-position-embeddings \
    --recompute-granularity full \
    --recompute-method uniform \
    --recompute-num-layers 1 \
    --use-distributed-optimizer \
    --initial-loss-scale 8192 \
    --fp16
"

DATA_ARGS="
    --data-path $DATA_PATH \
    --vocab-file $VOCAB_FILE \
    --merge-file $MERGE_FILE \
    --data-impl mmap \
    --split 949,50,1
"

OUTPUT_ARGS="
    --log-interval 1 \
    --save-interval 200000 \
    --eval-interval 100000 \
    --eval-iters 100000 \
    --no-save-optim \
    --no-save-rng
"

time=$(date "+%Y.%m.%d_%H.%M")

echo "test $2 $1 $3 $4 $5"

# Ensure log directory exists
mkdir -p "$base/data/output/"

# Execute training command and redirect output to log file
torchrun $DISTRIBUTED_ARGS ./pretrain_gpt.py \
    $TRAINING_ARGS \
    $DATA_ARGS \
    $OUTPUT_ARGS \
    $TP_ARGS \
    $MODEL_ARGS \
    $BATCH_ARGS \
    $SEQ_ARGS \
    $TW_ARGS \
    --distributed-backend nccl \
    --no-load-rng \
    --no-load-optim \
    --distributed-timeout-minutes 10000 \
    --no-store-mid-tensor \
    &> "$base/data/output/$2-$1-$3-$4-$5.log"
