import torch

def verify_weight(PATH):
    t_str = f"{PATH}weight_input_layernorm_rank?_layer@_#.pt"
    for rank in range(8):
        bweight = torch.load(t_str.replace('?',f"{rank}").replace('@','0').replace('#', "before"))
        aweight = torch.load(t_str.replace('?',f"{rank}").replace('@','0').replace('#', "after_iter208")).to(bweight.device)
        if torch.allclose(bweight, aweight, atol=0, rtol=0):
            print(f"rank: {rank} input layernorm weight not update successfully")

    t_str = f"{PATH}weight_post_attention_layernorm_rank?_layer@_#.pt"
    for rank in range(8):
        bweight = torch.load(t_str.replace('?',f"{rank}").replace('@','0').replace('#', "before"))
        aweight = torch.load(t_str.replace('?',f"{rank}").replace('@','0').replace('#', "after_iter208")).to(bweight.device)
        if torch.allclose(bweight, aweight, atol=0, rtol=0):
            print(f"rank: {rank} post attention layernorm weight not update successfully")
    print("test end")
