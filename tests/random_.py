# broadcast_impl.py
import torch
import torch.distributed as dist

class CudaRNGStatesCompensator:
    def __init__(self, is_split_8, rank):
        self.split8 = is_split_8
        if not self.split8:
            return 
        compensate_rank = [0,1]
        if rank not in compensate_rank:
            self.split8 = False
        if not self.split8:
            return             
        
        device_props = torch.cuda.get_device_properties(torch.cuda.current_device())
        self.max_threads_per_sm = device_props.max_threads_per_multi_processor
        self.multi_processor_count = device_props.multi_processor_count

        self.block_size = 256
        self.philox_unroll = 4
        blocks_per_sm = self.max_threads_per_sm // self.block_size
        self.grid_x = self.multi_processor_count * blocks_per_sm
        assert self.grid_x != 0

    def philox_offset(self, nelem):
        assert nelem >= 1, f"{nelem}"
        grid_x = min((nelem + self.block_size - 1) // self.block_size, self.grid_x)
        total_threads = self.block_size * grid_x * self.philox_unroll
        counter_offset = ((nelem - 1) // total_threads + 1) * self.philox_unroll
        return counter_offset

    def compensate(self, size):
        """
        Compensate the RNG state using the formula:

        """
        if not self.split8:
            return 

        rng = torch.cuda.get_rng_state()
        v1   = self.philox_offset(size)
        v0   = self.philox_offset(size*2)
        v    = v0 - v1
        print(f"rank? philox is {v}")
        assert rng.shape == (16,) and rng.dtype == torch.uint8
        
        # 转换为 int32 处理溢出
        rng_int = rng.to(torch.int32)
        
        # 初始加法
        rng_int[8] += v
        
        # 进位处理
        carry = rng_int[8] // 256
        rng_int[8] %= 256
        
        for i in range(9, 16):
            if carry == 0:
                break
            rng_int[i] += carry
            carry = rng_int[i] // 256
            rng_int[i] %= 256

        torch.cuda.set_rng_state(rng_int.to(torch.uint8))



def create_subgroup(ranks):
    group = dist.new_group(ranks=ranks)
    return group

def run(rank, world_size):
    if rank == 0:
        print("\n========== test without rng compensator ==========\n", flush=True)
    dist.barrier()
    torch.cuda.set_device(rank)

    device = torch.device(f'cuda:{rank}')
    dtype  = torch.float
    
    b = 2 if rank < 2 else 4
    tensor = torch.rand((2048,b,4608),dtype=dtype,device=device)

    torch.cuda.manual_seed(1234)

    ini_rng = torch.cuda.get_rng_state()
    rng_list = [ini_rng]
    tensor_list = []
    for _ in range(4):
        torch.nn.functional.dropout(tensor, p=0.1, training=True)
        rng_list.append(torch.cuda.get_rng_state())

    print(f"\nrank{rank}: {rng_list}")

    run_with_dynamic_rng_dynamic_compensator(rank, tensor)

def run_with_dynamic_rng_dynamic_compensator(rank, tensor):
    dist.barrier()
    if rank == 0:
        print("\n========== test with rng compensator ==========\n", flush=True)
    dist.barrier()
    
    rngcompensator = CudaRNGStatesCompensator(True, rank)

    torch.cuda.manual_seed(1234)

    ini_rng = torch.cuda.get_rng_state()

    rng_list = [ini_rng]
    for _ in range(10):
        torch.nn.functional.dropout(tensor, p=0.1, training=True)
        rngcompensator.compensate(tensor.numel())
        rng_list.append(torch.cuda.get_rng_state())

    print(f"\nrank{rank}: {rng_list}")
    verify(rank)

def verify(rank):
    b_ = 2
    b  = b_ if rank < 2 else 2*b_
    
    torch.cuda.manual_seed(1234)
    
    device = torch.device(f'cuda:{rank}')
    dtype  = torch.float
    rngcompensator = CudaRNGStatesCompensator(True, rank)

    for i in range(1, 20):
        zero = torch.zeros((i*100,b,i*100),dtype=dtype,device=device)
        tensor = torch.full((i*100,b,i*100),1,dtype=dtype,device=device)
        if rank < 2:
            tensor = torch.concat([tensor,zero] if rank == 0 else [zero,tensor], dim=1)
        output = torch.nn.functional.dropout(tensor,p=0.1,training=True)
        if rank < 2:
            output0, output1 = torch.split(output, split_size_or_sections=b, dim=1)
            if rank == 0:
                output = output0
            else:
                output = output1
        torch.save(torch.cuda.get_rng_state(),f"/workspace/tests/pt/rank{rank}_step{i}.rng.pt")
        torch.save(output,f"/workspace/tests/pt/rank{rank}_step{i}.pt")

    dist.barrier()

    if rank != 0:
        return
    for i in range(1, 20):
        r0 = torch.load(f"/workspace/tests/pt/rank0_step{i}.pt")
        r1 = torch.load(f"/workspace/tests/pt/rank1_step{i}.pt").to(r0.device)
        rl = torch.concat([r0,r1],dim=1)
        for rrr in range(2,8):
            rr = torch.load(f"/workspace/tests/pt/rank{rrr}_step{i}.pt").to(r0.device)
            if not torch.allclose(rl,rr,atol=1e-8):
                print(f"tensor not equal at step{i} between rank01 and rank{rrr}")
            else:
                print(f"pass at step{i} between rank01 and rank{rrr}")

    for i in range(1, 20):
        r0 = torch.load(f"/workspace/tests/pt/rank0_step{i}.rng.pt")
        r1 = torch.load(f"/workspace/tests/pt/rank1_step{i}.rng.pt").to(r0.device)
        for rrr in range(2,8):
            rr = torch.load(f"/workspace/tests/pt/rank{rrr}_step{i}.rng.pt").to(r0.device)
            if not torch.allclose(r0,rr,atol=1e-8) or not torch.allclose(r1,rr,atol=1e-8):
                print(f"rng tensor not equal at step{i} between rank01 and rank{rrr}")
            else:
                print(f"rng pass at step{i} between rank01 and rank{rrr}")

if __name__ == "__main__":
    print("Main process started")
    import os
    world_size = 8
    dist.init_process_group(backend='nccl', world_size=world_size, rank=int(os.getenv('RANK', '0')))
    run(dist.get_rank(), world_size)