import torch

# @ in [input, output]

split8_forward_list = [
    "forward_@.cnt1.rank2.pt",
    "forward_@.cnt0.rank2.pt",
    "forward_@.cnt1.rank#.pt",
    "forward_@.cnt0.rank#.pt",
    "forward_@.cnt3.rank#.pt",
    "forward_@.cnt2.rank#.pt",
    "forward_@.cnt5.rank#.pt",
    "forward_@.cnt4.rank#.pt",

]
split4_forward_list = [
    "forward_@.cnt1.rank2.pt",
    "forward_@.cnt0.rank2.pt",
    "forward_@.cnt1.rank0.pt",
    "forward_@.cnt0.rank0.pt",
    "forward_@.cnt3.rank0.pt",
    "forward_@.cnt2.rank0.pt",
    "forward_@.cnt5.rank0.pt",
    "forward_@.cnt4.rank0.pt",

]
def verify_output(PATH):

    n, m = 0, 0
    for c in ("input","output"):
        flag = True
        for i in range(8):
            flag = True
            bt_str  = f"{PATH}recompute_{c}.cnt{i}.rank2.pt"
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
                print(f"tensor not equal between {ft_str.split('/')[-1]} and {bt_str.split('/')[-1]}")
                flag = False
            if flag == True: 
                n += 1
            else:
                m += 1        
    
    print(f"\n\033[34me2e output tests end : \033[32m({n} of {n+m}) passed\033[0m")
    verify_output_within_layer(PATH)

# @ in [2-7]
# * in [entry_hidden_state, input_layernorm, attention_output, attention_bias,
# *     dropout_output, post_attn_layernorm, mlp_output, mlp_bias, before_final_layernorm, after_final_layernorm]
# # concat by [0,1]
split8_mid_tensor_list = [
    ["forward_transformer_layer_*.cnt0.rank@.pt", "recompute_transformer_layer_*.cnt1.rank@.pt"],
    ["forward_transformer_layer_*.cnt1.rank@.pt", "recompute_transformer_layer_*.cnt0.rank@.pt"],

    ["forward_transformer_layer_*.cnt0.rank#.pt", "recompute_transformer_layer_*.cnt3.rank@.pt"],
    ["forward_transformer_layer_*.cnt1.rank#.pt", "recompute_transformer_layer_*.cnt2.rank@.pt"],
    ["forward_transformer_layer_*.cnt2.rank#.pt", "recompute_transformer_layer_*.cnt5.rank@.pt"],
    ["forward_transformer_layer_*.cnt3.rank#.pt", "recompute_transformer_layer_*.cnt4.rank@.pt"],
    ["forward_transformer_layer_*.cnt4.rank#.pt", "recompute_transformer_layer_*.cnt7.rank@.pt"],
    ["forward_transformer_layer_*.cnt5.rank#.pt", "recompute_transformer_layer_*.cnt6.rank@.pt"],
]
def verify_output_within_layer(PATH):
    new_list = expand_with(split8_mid_tensor_list, '@')
    new_list = expand_with(new_list, '*')

    assumed_shape = torch.Size([2048,1,4608])

    flag = True
    n = 0
    for item in new_list:
        flag = True
        if '#' in item[0]:
            ft0 = torch.load(f"{PATH}{item[0].replace('#', '0')}")
            ft1 = torch.load(f"{PATH}{item[0].replace('#', '1')}").to(ft0.device)
            assert isinstance(ft0, torch.Tensor)
            assert isinstance(ft1, torch.Tensor)
            if ft0.shape == assumed_shape and ft1.shape == assumed_shape:
                ftensor = torch.concat([ft0,ft1], dim=1)
            else:
                ftensor = ft0
        else:
            ftensor = torch.load(f"{PATH}{item[0]}")
        btensor = torch.load(f"{PATH}{item[1]}").to(ftensor.device)
        assert isinstance(ftensor, torch.Tensor)
        assert isinstance(btensor, torch.Tensor)
        if not ftensor.dtype == btensor.dtype:
            print(f"{item[0]} dtype is {ftensor.dtype} while {item[1]} dtype is {btensor.dtype}")
            flag = False
        if flag and not ftensor.shape == btensor.shape:
            print(f"{item[0]} shape is {ftensor.shape} while {item[1]} shape is {btensor.shape}")
            flag = False
        if flag and not torch.allclose(ftensor, btensor, atol=1e-8, rtol=1e-5):
            print(f"tensor not equal between {item[0]} and {item[1]}")
            flag = False
        if flag == True:
            n += 1

    print(f"\n\033[34minner layer mid tensor tests end : \033[32m({n} of {len(new_list)}) passed\033[0m")

def expand_with(lists, char):
    new_list = []
    for item in lists:
        lstr, rstr = item
        if char in lstr or char in rstr:
            if char == '@':
                for i in range(2,8):
                    lstr_new = lstr.replace('@', str(i))
                    rstr_new = rstr.replace('@', str(i))
                    new_list.append([lstr_new, rstr_new])
            elif char == '*':
                for t in ("entry_hidden_state", "input_layernorm", "attention_output", "attention_bias",\
                          "dropout_output", "post_attn_layernorm", "mlp_output", "mlp_bias", "before_final_layernorm", "after_final_layernorm"):
                    lstr_new = lstr.replace('*', f"{t}")
                    rstr_new = rstr.replace('*', f"{t}")
                    new_list.append([lstr_new, rstr_new])
            elif char == '#':
                lstr_new = lstr.replace('#', "0")
                rstr_new = rstr.replace('#', "0")
                new_list.append([lstr_new, rstr_new])
        else:
            new_list.append(item)
    return new_list
