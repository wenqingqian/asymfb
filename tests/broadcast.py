# broadcast_impl.py
import torch
import torch.distributed as dist

def create_subgroup(ranks):
    group = dist.new_group(ranks=ranks)
    return group

def run(rank, world_size):
    torch.cuda.set_device(rank)

    s, b, h = 1024, 512, 256
    device = torch.device(f'cuda:{rank}')
    dtype  = torch.float

    group0 = create_subgroup([0] + list(range(2, world_size)))
    group1 = create_subgroup([1] + list(range(2, world_size)))

    if rank == 0:
        data = torch.full((s, b, h), rank, dtype=dtype, device=device)
        dist.broadcast(data, src=0, group=group0)
    elif rank == 1:
        data = torch.full((s, b, h), rank, dtype=dtype, device=device)
        dist.broadcast(data, src=1, group=group1)
    elif rank >= 2:
        
        tensor_from_gpu0 = torch.empty(s, b, h, dtype=dtype, device=device)
        tensor_from_gpu1 = torch.empty(s, b, h, dtype=dtype, device=device)
        
        dist.broadcast(tensor_from_gpu0, src=0, group=group0)
        dist.broadcast(tensor_from_gpu1, src=1, group=group1)

        concatenated = torch.cat([tensor_from_gpu0, tensor_from_gpu1], dim=1)

        expected = torch.cat([
            torch.full((s, b, h), 0, dtype=dtype, device=device),
            torch.full((s, b, h), 1, dtype=dtype, device=device)
        ], dim=1)
        assert torch.allclose(concatenated, expected, atol=1e-6), f"Validation failed on GPU{rank}"

    dist.barrier()
    if rank == 0:
        print("broadcast validation passed")
        

if __name__ == "__main__":
    print("Main process started")
    import os
    world_size = 8
    dist.init_process_group(backend='nccl', world_size=world_size, rank=int(os.getenv('RANK', '0')))
    run(dist.get_rank(), world_size)