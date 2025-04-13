# send_recv_impl.py
import torch
import torch.distributed as dist

def run(rank, world_size):
    torch.cuda.set_device(rank)
    s, b, h = 3, 3, 3  # 增大张量尺寸以便测试性能
    device = torch.device(f'cuda:{rank}')
    dtype = torch.float

    if rank in [0, 1]:
        # Source nodes (GPU0/1)
        data = torch.full((s, b, h), rank, dtype=dtype, device=device)
        reqs = []
        for dst in range(2, world_size):
            req = dist.isend(data, dst=dst)
            reqs.append(req)
        for req in reqs:
            req.wait()
    elif rank >= 2:
        # Destination nodes (GPU2-7)
        concat_tensor = torch.empty(s, 2*b, h, dtype=dtype, device=device)
        req0 = dist.irecv(concat_tensor[:, :b, :], src=0)
        req0.wait()
        print(f"t0: {concat_tensor}")
        req1 = dist.irecv(concat_tensor[:, b:, :], src=1)
        # req0.wait()
        req1.wait()

        # Verification
        expected = torch.cat([
            torch.full((s,b,h), 0, dtype=dtype, device=device),
            torch.full((s,b,h), 1, dtype=dtype, device=device)
        ], dim=1)
        print(f"t1: {concat_tensor}")
        print(f"t2: {expected}")
        assert torch.allclose(concat_tensor, expected, atol=1e-6), f"Validation failed on GPU{rank}"

    dist.barrier()
    if rank == 0:
        print("send/recv validation passed")


if __name__ == "__main__":
    print("Main process started")
    import os
    world_size = 8
    dist.init_process_group(backend='nccl', world_size=world_size, rank=int(os.getenv('RANK', '0')))
    run(dist.get_rank(), world_size)