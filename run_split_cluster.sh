
#!/bin/bash
export ALLREDUCE_STREAM_WITH_COMPUTE=0
export SENDRECV_STREAM_WITH_COMPUTE=0

# Check if the correct number of arguments are provided
if [ "$#" -ne 4 ]; then
    echo "Usage: $0 <dist_type> <model_type> <micro_batch_size> <log>"
    exit 1
fi

base=$(pwd)
LOG_PATH="$base/data/output/"
mkdir -p "$LOG_PATH"
rm -r ./data/pt/

micro_batch_size_rebuild=$3
if [ "$1" = "tp4" ]; then
    export CUDA_VISIBLE_DEVICES=0,1,2,3
    GPUS_PER_NODE=4
    DIST_ARGS="--tensor-model-parallel-size 4"
elif [ "$1" = "split4" ]; then
    export CUDA_VISIBLE_DEVICES=0,1,2,3
    GPUS_PER_NODE=4
    DIST_ARGS="
        --split-model-parallel-size 4 \
        --manual-pre-post-process \
        --selective-split-parallel 
    "
elif [ "$1" = "tp2pp2" ]; then
    export CUDA_VISIBLE_DEVICES=0,1,2,3
    GPUS_PER_NODE=4
    DIST_ARGS="
        --pipeline-model-parallel-size 2 \
        --tensor-model-parallel-size 2
    "
elif [ "$1" = "tp8" ]; then
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    GPUS_PER_NODE=8
    DIST_ARGS="--tensor-model-parallel-size 8"
elif [ "$1" = "tp4pp2" ]; then
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    GPUS_PER_NODE=8
    DIST_ARGS="
        --pipeline-model-parallel-size 2 \
        --tensor-model-parallel-size 4
    "
elif [ "$1" = "tp2pp4" ]; then
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    GPUS_PER_NODE=8
    DIST_ARGS="
        --pipeline-model-parallel-size 4 \
        --tensor-model-parallel-size 2
    "
elif [ "$1" = "pp8" ]; then
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    GPUS_PER_NODE=8
    DIST_ARGS="--pipeline-model-parallel-size 8"
elif [ "$1" = "split8" ]; then
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    GPUS_PER_NODE=8
    DIST_ARGS="
        --split-model-parallel-size 8 \
        --manual-pre-post-process \
        --selective-split-parallel 
    "
    micro_batch_size_rebuild=$(($micro_batch_size_rebuild / 2))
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


# # Model type
# if [ "$2" = "opt6" ]; then
#     MODEL_ARGS="
#         --num-layers 32 \
#         --hidden-size 4608 \
#         --num-attention-heads 48 \
#         --seq-length 2048 \
#         --max-position-embeddings 2048 \
#     "
# elif [ "$2" = "opt13" ]; then
#     MODEL_ARGS="
#         --num-layers 8 \
#         --hidden-size 6144 \
#         --num-attention-heads 48 \
#         --seq-length 2048 \
#         --max-position-embeddings 2048\
#     "
# elif [ "$2" = "llama7" ]; then
#     MODEL_ARGS="
#         --num-layers 12 \
#         --hidden-size 4608 \
#         --num-attention-heads 36 \
#         --seq-length 4096 \
#         --max-position-embeddings 4096\
#     "
# else
#     echo "Invalid model type: $2"
#     exit 1
# fi

# Batch size
global_batch_size=$(($micro_batch_size_rebuild*4))
BATCH_ARGS="
    --global-batch-size $global_batch_size \
    --micro-batch-size $micro_batch_size_rebuild
"


export CUDA_DEVICE_MAX_CONNECTIONS=1

get_free_port() {
    python3 -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()' 
}

# Change for multinode config
# DISTRIBUTED
MASTER_ADDR=10.0.4.169
MASTER_PORT=29415
NNODES=2

# IP
ALL_LOCAL_IPS=$(hostname -I)
if [[ "$ALL_LOCAL_IPS" == *"10.0.4.164"* ]]; then
    NODE_RANK=1
elif [[ "$ALL_LOCAL_IPS" == *"10.0.4.169"* ]]; then
    NODE_RANK=0
else
    echo "WRONG IP: $ALL_LOCAL_IPS"
    exit 1
fi

# RDMA
export NCCL_IB_DISABLE=0
export NCCL_IB_HCA=mlx5_1
export NCCL_SOCKET_IFNAME=ibs72
export NCCL_DEBUG=INFO
export GLOO_IB_DISABLE=0
export GLOO_SOCKET_IFNAME=ibs72
export PYTHONUNBUFFERED=1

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
    --no-save-rng \
    --no-store-mid-tensor \
    --store-mid-tensor-path /workspace/data/pt \
    --store-mid-tensor-type output rng \
    --store-mid-tensor-in-categories \
    --no-log \
"

time=$(date "+%Y.%m.%d_%H.%M")

echo "$time test $1 $2 $3"

if [ "$4" = "redirect" ]; then
    # Execute training command and redirect output to log file
    torchrun $DISTRIBUTED_ARGS ./pretrain_gpt.py \
        $TRAINING_ARGS \
        $DATA_ARGS \
        $OUTPUT_ARGS \
        $DIST_ARGS \
        $MODEL_ARGS \
        $BATCH_ARGS \
        --distributed-backend nccl \
        --no-load-rng \
        --no-load-optim \
        --distributed-timeout-minutes 10000 \
        &> "$LOG_PATH/$1-$2-$3.log"
else
    # Execute training command and redirect output to log file
    torchrun $DISTRIBUTED_ARGS ./pretrain_gpt.py \
        $TRAINING_ARGS \
        $DATA_ARGS \
        $OUTPUT_ARGS \
        $DIST_ARGS \
        $MODEL_ARGS \
        $BATCH_ARGS \
        --distributed-backend nccl \
        --no-load-rng \
        --no-load-optim \
        --distributed-timeout-minutes 10000
fi
