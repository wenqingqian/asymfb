#!/bin/bash
# benchmark.sh

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_DEVICE_MAX_CONNECTIONS=1

get_free_port() {
    python3 -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()' 
}

MASTER_ADDR=localhost
MASTER_PORT=$(get_free_port)
NNODES=1
NODE_RANK=0
GPUS_PER_NODE=8
DISTRIBUTED_ARGS="
    --nproc_per_node $GPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT \
    --monitor_interval=300
"


if [ "$1" = "sendrecv" ]; then
    # Test send/recv implementation
    echo "Testing send/recv implementation..."
    torchrun $DISTRIBUTED_ARGS sendrecv.py &> "$(pwd)/output_wqq.sr.log"
elif [ "$1" = "broadcast" ]; then
    # Test broadcast implementation
    echo "Testing broadcast implementation..."
    torchrun $DISTRIBUTED_ARGS broadcast.py &> "$(pwd)/output_wqq.bc.log"
elif [ "$1" = "broadcast_async" ]; then
    # Test broadcast implementation
    echo "Testing broadcast async implementation..."
    torchrun $DISTRIBUTED_ARGS broadcast_async_deadlock.py &> "$(pwd)/output_wqq.bc.async.log"
elif [ "$1" = "random" ]; then
    # Test rng state 
    echo "Testing rng state by different size"
    torchrun $DISTRIBUTED_ARGS random_.py &> "$(pwd)/output_wqq.rd.log"
elif [ "$1" = "allreduce" ]; then
    # Test rng state 
    echo "Testing allreduce"
    torchrun $DISTRIBUTED_ARGS test_allreduce.py &> "$(pwd)/output_wqq.ta.log"
else
    echo "Invalid option $1"
fi