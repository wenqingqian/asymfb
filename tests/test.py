# broadcast_impl.py
import torch
import torch.distributed as dist

def create_subgroup(ranks):
    group = dist.new_group(ranks=ranks)
    return group

def run(rank, world_size):
    torch.cuda.set_device(rank)

    device = torch.device(f'cuda:{rank}')
    dtype  = torch.float

    torch.cuda.manual_seed(1234)
    t1 = torch.cuda.get_rng_state()
    
    _ = torch.rand(1, device=device)

    t2 = torch.cuda.get_rng_state()

    print(f"rank:{rank}, {t1}, {t2}")
        

if __name__ == "__main__":
    print("Main process started")
    import os
    world_size = 8
    dist.init_process_group(backend='nccl', world_size=world_size, rank=int(os.getenv('RANK', '0')))
    run(dist.get_rank(), world_size)