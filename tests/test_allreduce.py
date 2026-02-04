# broadcast_impl.py
import torch
import torch.distributed as dist

def create_subgroup(ranks):
    group = dist.new_group(ranks=ranks)
    return group

def run(rank, world_size):
    torch.cuda.set_device(rank)

    s, b, h = 2048, 2, 4608
    device = torch.device(f'cuda:{rank}')
    dtype  = torch.float16

    group_b = create_subgroup(list(range(2, world_size)))
    group_a = create_subgroup([0,1] + list(range(2, world_size)))

    if rank > 1:
        data_b = torch.randn((s,b,h), dtype=dtype, device=device)
        data_a = data_b.clone()
    if rank < 2:
        data_a = torch.zeros((s,b,h), dtype=dtype, device=device)
    if rank > 1:
        torch.distributed.all_reduce(data_b, group=group_b)

    torch.cuda.synchronize()

    torch.distributed.all_reduce(data_a, group=group_a)
    torch.cuda.synchronize()
    if rank > 1:
        assert torch.allclose(data_a, data_b, atol=1e-6), f"Validation failed on GPU{rank}"
    dist.barrier()

if __name__ == "__main__":
    print("Main process started")
    import os
    world_size = 8
    dist.init_process_group(backend='nccl', world_size=world_size, rank=int(os.getenv('RANK', '0')))
    run(dist.get_rank(), world_size)