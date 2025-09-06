# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.

import random
import os
import numpy as np
import torch
from datetime import timedelta
from .parallel_state import _PARALLEL_STATE as ps
from asymfb import get_args
from .arguments import parse_args
from .global_vars import set_global_args, initialize_global_mem_buffer, set_global_tokenizer
from .tokenizer import build_tokenizer

def log(m, flush=False):
    print(m, flush=flush)

def initialize_megatron():
    args = parse_args()
    set_global_args(args)
    args = get_args()
    args.padded_vocab_size = 0
    _initialize_distributed()
    _set_random_seed(args.seed)
    _compile_dependencies()
    initialize_global_mem_buffer()
    t = build_tokenizer(args)
    set_global_tokenizer(t)

def _compile_dependencies():

    args = get_args()

    if torch.distributed.get_rank() == 0:
        from .data.compile_helper import compile_helper
        compile_helper()

    torch.distributed.barrier()

def _initialize_distributed():
    args = get_args()

    device_count = torch.cuda.device_count()
    assert device_count > 0
    if torch.distributed.is_initialized():
        if args.rank == 0:
            log('torch distributed is already initialized, '
                  'skipping initialization ...', flush=True)
        args.rank = torch.distributed.get_rank()
        args.world_size = torch.distributed.get_world_size()

    else:
        if args.rank == 0:
            log('initializing torch distributed ...', flush=True)
        device = args.rank % device_count
        if args.local_rank is not None:
            assert args.local_rank == device, \
                'expected local-rank to be the same as rank % device-count.'
        else:
            args.local_rank = device
        torch.cuda.set_device(device)

        torch.distributed.init_process_group(
            backend='nccl',
            world_size=args.world_size, rank=args.rank,
            timeout=timedelta(minutes=3))

    if ps.model_parallel_is_initialized():
        log('model parallel is already initialized')
    else:
        ps.initialize_model_parallel(args.pipeline_model_parallel_size)
    


def _set_random_seed(seed_):
    """Set random seed for reproducability."""
    if seed_ is not None and seed_ > 0:
        # Ensure that different pipeline MP stages get different seeds.
        seed = seed_ + (100 * ps.get_pipeline_model_parallel_rank())
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.device_count() > 0:
            # tensor_parallel.model_parallel_cuda_manual_seed(seed)
            pass
            #TODO
    else:
        raise ValueError('Seed ({}) should be a positive integer.'.format(seed))