import torch

def drop(inp, do_split):
    out = torch.nn.functional.dropout(inp, p=0.1, training=True)
    if do_split>=0:
        split_size:int = int(out.shape[1]/2)
        output0, output1 = torch.split(out, split_size, dim=1)
        out = output0 if do_split == 0 else output1
    return out

def drop2(inp, do_split):
    out = torch.nn.functional.dropout(inp, p=0.1, training=True)
    if do_split>=0:
        split_size:int = int(out.shape[1]/2)
        out = out[:, :split_size] if do_split == 0 else out[:, split_size:]
    return out
            
def test_method_a(do_split):
    hidden_state = torch.randn(2048,2,4096,dtype=torch.float16,device='cuda')
    for _ in range(5):
        inpp = hidden_state.clone()
        with torch.no_grad():
            for _ in range(12):
                inpp = fa(inpp)


    return torch.cuda.max_memory_allocated()
def fa(inp):
    zero = torch.zeros_like(inp, dtype=torch.float16, device=torch.cuda.current_device())
    attention_output = torch.concat([inp, zero], dim=1)
    dropo = drop(attention_output, 0)
    lm_output = torch.concat([dropo, zero], dim=1)
    dropo2 = drop(lm_output, 1)
    return dropo2

def test_method_b(do_split):
    hidden_state = torch.randn(2048,2,4096,dtype=torch.float16,device='cuda')
    zero = torch.zeros_like(hidden_state, dtype=torch.float16, device=torch.cuda.current_device())
    for _ in range(5):
        inpp = hidden_state.clone()
        with torch.no_grad():
            for _ in range(12):
                inpp = fb(inpp, zero)

    return torch.cuda.max_memory_allocated()

def fb(inp, zero):
    
    attention_output = torch.concat([inp, zero], dim=1)
    dropo = drop2(attention_output, 0)
    lm_output = torch.concat([dropo, zero], dim=1)
    dropo2 = drop2(lm_output, 1)
    return dropo2
# 清除缓存并运行测试
torch.cuda.empty_cache()
print("Method A (with split and temp vars):", test_method_a(0) / 1024**2, "MB")
torch.cuda.empty_cache()
print("Method B (direct slicing):", test_method_b(0) / 1024**2, "MB")