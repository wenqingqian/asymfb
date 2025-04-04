#!/bin/bash
model=$1
tp_size=$2
pp_size=$3
microbatch=$4
globalbatch=$5
seqlen=$6

# Check if the correct number of arguments are provided
if [ "$#" -ne 6 ]; then
    echo "Usage: $0 <model_type> <tpsize> <ppsize> <microbatch> <globalbatch> <seqlen>"
    exit 1
fi

LOG_PATH="$base/data/output/"
mkdir -p "$LOG_PATH"

# Model type
if [ "$model" = "opt6" ]; then
    MODEL_ARGS="
        --num-layers 32 \
        --hidden-size 4096 \
        --num-attention-heads 32
    "
elif [ "$model" = "opt13" ]; then
    MODEL_ARGS="
        --num-layers 40 \
        --hidden-size 5120 \
        --num-attention-heads 40
    "
else
    echo "Invalid model type: $1"
    exit 1
fi

ws=$(($tp_size * $pp_size))
GPUS_PER_NODE=$ws
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
TP_ARGS="
    --tensor-model-parallel-size $tp_size \
    --pipeline-model-parallel-size $pp_size
"

# Batch size and sequence length
BATCH_ARGS="
    --global-batch-size $globalbatch \
    --micro-batch-size $microbatch
"

SEQ_ARGS="
    --seq-length $seqlen \
    --max-position-embeddings 2048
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
    --lr 0.00015 \
    --train-iters 5 \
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

echo "test $2 $1 $3 $4 $5 $6"

# Execute training command and redirect output to log file
torchrun $DISTRIBUTED_ARGS ./pretrain_gpt.py \
    $TRAINING_ARGS \
    $DATA_ARGS \
    $OUTPUT_ARGS \
    $TP_ARGS \
    $MODEL_ARGS \
    $BATCH_ARGS \
    $SEQ_ARGS \
    --distributed-backend nccl \
    --no-load-rng \
    --no-load-optim \
    --distributed-timeout-minutes 10000 \
    --no-store-mid-tensor \
    &> "$LOG_PATH/$1-$2-$3-$4-$5-$6.log"
