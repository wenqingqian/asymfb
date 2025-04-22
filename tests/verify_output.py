import torch

# @ in [input, output]

split8_forward_list = [
    "forward_@_rank2_step1.pt",
    "forward_@_rank2_step0.pt",
    "forward_@_rank#_step1.pt",
    "forward_@_rank#_step0.pt",
    "forward_@_rank#_step3.pt",
    "forward_@_rank#_step2.pt",
    "forward_@_rank#_step5.pt",
    "forward_@_rank#_step4.pt",
]

def verify_output(PATH):

    n, m = 0, 0
    for c in ("input","output"):
        flag = True
        for i in range(8):
            flag = True
            bt_str  = f"{PATH}recompute_{c}_rank2_step{i}.pt"
            btensor = torch.load(bt_str)
            ft_str  = f"{PATH}{split8_forward_list[i].replace('@', c)}"
            if '#' in ft_str:
                ft0 = torch.load(ft_str.replace('#', '0'))
                ft1 = torch.load(ft_str.replace('#', '1')).to(ft0.device)
                assert isinstance(ft0, torch.Tensor)
                assert isinstance(ft1, torch.Tensor)
                ftensor = torch.concat([ft0,ft1], dim=1).to(btensor.device)
            else:
                ftensor = torch.load(ft_str).to(btensor.device)
            assert isinstance(ftensor, torch.Tensor)
            assert isinstance(btensor, torch.Tensor)

            if not ftensor.dtype == btensor.dtype:
                print(f"{ft_str} dtype is {ftensor.dtype} while {bt_str} dtype is {btensor.dtype}")
                flag = False
            if not ftensor.shape == btensor.shape:
                print(f"{ft_str} shape is {ftensor.shape} while {bt_str} shape is {btensor.shape}")
                flag = False
            if not torch.allclose(ftensor, btensor, atol=1e-8, rtol=1e-5):
                print(f"tensor not equal between {ft_str} and {bt_str}")
                flag = False
            if flag == True: 
                n += 1
            else:
                m += 1        
    
    print(f"\n\033[34mtests end : \033[32m({n} of {n+m}) passed\033[0m")