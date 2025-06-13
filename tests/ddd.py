# broadcast_impl.py
import torch
import torch.distributed as dist

def create_subgroup(ranks):
    group = dist.new_group(ranks=ranks)
    return group

def run(rank, world_size):
    torch.cuda.set_device(rank)

    ranks = [0,1,2,3,4,5,6,7]
    dist.new_group(ranks, backend="gloo")

    print(f"rank {rank} success")

if __name__ == "__main__":
    print("Main process started")
    import os
    world_size = 8
    dist.init_process_group(backend='nccl', world_size=world_size, rank=int(os.getenv('RANK', '0')))
    run(dist.get_rank(), world_size)