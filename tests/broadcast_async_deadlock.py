# broadcast_impl.py
import torch
import torch.distributed as dist
import random, os

def create_subgroup(ranks):
    group = dist.new_group(ranks=ranks)
    return group

def run(rank, world_size):
    torch.cuda.set_device(rank)

    s, b, h = 2048, 6, 4068
    device = torch.device(f'cuda:{rank}')
    dtype  = torch.float16

    all_reduce = torch.full((s,b,h), 1, dtype=dtype, device=device)
    all_reduce_ex = torch.full((s,b,h), 8, dtype=dtype, device=device)

    group  = create_subgroup([0,1,2,3,4,5,6,7])
    group0 = create_subgroup([0] + list(range(2, world_size)))
    group1 = create_subgroup([1] + list(range(2, world_size)))

    tensor_from_gpu0 = torch.empty(s, b, h, dtype=dtype, device=device)
    tensor_from_gpu1 = torch.empty(s, b, h, dtype=dtype, device=device)
    
    rng_buffer = torch.full((40,), 0, dtype=torch.uint8, device=device)

    for step in range(500000):
        print(f"rank {rank} : broadcast aync step {step} start ", flush=True)
        all_reduce = torch.full((s,b,h), 1, dtype=dtype, device=device)
        if rank == 0:
            rng  = torch.full((40,), (rank+step)%200, dtype=torch.uint8, device=device)
            req0 = dist.broadcast(rng, src=0, group=group0, async_op=True)
            data = torch.full((s, b, h), rank+step, dtype=dtype, device=device)
            req1 = dist.broadcast(data, src=0, group=group0, async_op=True)
            # os.system(f"sleep {random.randint(1,5)}")
            dist.all_reduce(all_reduce, group=group)
            req0.wait()
            req1.wait()
        elif rank == 1:
            data = torch.full((s, b, h), rank+step, dtype=dtype, device=device)
            req = dist.broadcast(data, src=1, group=group1, async_op=True)
            # os.system(f"sleep {random.randint(1,5)}")
            dist.all_reduce(all_reduce, group=group)

            req.wait()
        elif rank >= 2:
            req0 = dist.broadcast(rng_buffer, src=0, group=group0, async_op=True)
            req1 = dist.broadcast(tensor_from_gpu0, src=0, group=group0, async_op=True)
            req2 = dist.broadcast(tensor_from_gpu1, src=1, group=group1, async_op=True)
            # os.system(f"sleep {random.randint(1,5)}")
            dist.all_reduce(all_reduce, group=group)
            req0.wait()
            req1.wait()
            req2.wait()
            
            rng  = torch.full((40,), step%200, dtype=torch.uint8, device=device)
            concatenated = torch.cat([tensor_from_gpu0, tensor_from_gpu1], dim=1)

            expected = torch.cat([
                torch.full((s, b, h), 0+step, dtype=dtype, device=device),
                torch.full((s, b, h), 1+step, dtype=dtype, device=device)
            ], dim=1)
            assert torch.allclose(concatenated, expected, atol=1e-6), f"Validation failed (hidden state) on GPU{rank} on step{step}"
            assert torch.allclose(rng, rng_buffer, atol=1e-6), f"Validation failed (rng state) on GPU{rank} on step{step}"
            assert torch.allclose(all_reduce, all_reduce_ex, atol=1e-6), f"Validation failed (all reduce) on GPU{rank} on step{step}"

    dist.barrier()
    print(f"broadcast aync successfully exit on rank {rank}", flush=True)

if __name__ == "__main__":
    print("Main process started")
    import os
    world_size = 8
    dist.init_process_group(backend='nccl', world_size=world_size, rank=int(os.getenv('RANK', '0')))
    run(dist.get_rank(), world_size)