#!/bin/bash
export ALLREDUCE_STREAM_WITH_COMPUTE=0
export SENDRECV_STREAM_WITH_COMPUTE=0

# Check if the correct number of arguments are provided
if [ "$#" -ne 3 ]; then
    echo "Usage: $0 <dist_type> <model_type> <micro_batch_size>"
    exit 1
fi

base=$(pwd)
LOG_PATH="$base/data/output/"
mkdir -p "$LOG_PATH"
rm -r ./data/pt/



if [ "$1" = "pp2" ]; then
    export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    GPUS_PER_NODE=8
    DIST_ARGS="--pipeline-model-parallel-size 2"
else 
    echo "Invalid distribute type: $1"
    exit 1
fi


# Model type
if [ "$2" = "opt6" ]; then
    MODEL_ARGS="
        --num-layers 32 \
        --hidden-size 4608 \
        --num-attention-heads 48 \
        --seq-length 2048 \
        --max-position-embeddings 2048 \
    "
elif [ "$2" = "opt13" ]; then
    MODEL_ARGS="
        --num-layers 8 \
        --hidden-size 6144 \
        --num-attention-heads 48 \
        --seq-length 2048 \
        --max-position-embeddings 2048\
    "
elif [ "$2" = "llama7" ]; then
    MODEL_ARGS="
        --num-layers 12 \
        --hidden-size 4608 \
        --num-attention-heads 36 \
        --seq-length 4096 \
        --max-position-embeddings 4096\
    "
else
    echo "Invalid model type: $2"
    exit 1
fi



# Batch size
global_batch_size=$(($3*16))
BATCH_ARGS="
    --global-batch-size $global_batch_size \
    --micro-batch-size $3
"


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
    --lr 0.0015 \
    --train-iters 2 \
    --lr-decay-iters 320000 \
    --lr-decay-style cosine \
    --min-lr 1.0e-5 \
    --weight-decay 1e-2 \
    --lr-warmup-fraction .01 \
    --clip-grad 1.0 \
    --use-rotary-position-embeddings \
    --initial-loss-scale 8192 \
"

DATA_ARGS="
    --data-path $DATA_PATH \
    --vocab-file $VOCAB_FILE \
    --merge-file $MERGE_FILE \
    --data-impl mmap \
    --split 949,50,1
"


time=$(date "+%Y.%m.%d_%H.%M")

echo "$time test $1 $2 $3"

# Execute training command and redirect output to log file
torchrun $DISTRIBUTED_ARGS ./pretrain_gpt.py \
    $TRAINING_ARGS \
    $DATA_ARGS \
    $DIST_ARGS \
    $MODEL_ARGS \
    $BATCH_ARGS \
    &> "$1.$3.log"