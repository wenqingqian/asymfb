import torch
split8_forward_rng_list = [
    "forward_rng_cpu_#.cnt0.rank2",
    "forward_rng_gpu_#.cnt0.rank2",
    "forward_rng_model-parallel-rng0_#.cnt0.rank2",
    "forward_rng_model-parallel-rng1_#.cnt0.rank3",
    "forward_rng_model-parallel-rng2_#.cnt0.rank4",
    "forward_rng_model-parallel-rng3_#.cnt0.rank5",
    "forward_rng_model-parallel-rng4_#.cnt0.rank6",
    "forward_rng_model-parallel-rng5_#.cnt0.rank7",
    "forward_rng_cpu_#.cnt1.rank2",
    "forward_rng_gpu_#.cnt1.rank2",
    "forward_rng_model-parallel-rng0_#.cnt1.rank2",
    "forward_rng_model-parallel-rng1_#.cnt1.rank3",
    "forward_rng_model-parallel-rng2_#.cnt1.rank4",
    "forward_rng_model-parallel-rng3_#.cnt1.rank5",
    "forward_rng_model-parallel-rng4_#.cnt1.rank6",
    "forward_rng_model-parallel-rng5_#.cnt1.rank7",
    "forward_rng_cpu_#.cnt0.rank?",
    "forward_rng_gpu_#.cnt0.rank?",
    "forward_rng_model-parallel-rng0_#.cnt0.rank?",
    "forward_rng_model-parallel-rng1_#.cnt0.rank?",
    "forward_rng_model-parallel-rng2_#.cnt0.rank?",
    "forward_rng_model-parallel-rng3_#.cnt0.rank?",
    "forward_rng_model-parallel-rng4_#.cnt0.rank?",
    "forward_rng_model-parallel-rng5_#.cnt0.rank?",
    "forward_rng_cpu_#.cnt1.rank?",
    "forward_rng_gpu_#.cnt1.rank?",
    "forward_rng_model-parallel-rng0_#.cnt1.rank?",
    "forward_rng_model-parallel-rng1_#.cnt1.rank?",
    "forward_rng_model-parallel-rng2_#.cnt1.rank?",
    "forward_rng_model-parallel-rng3_#.cnt1.rank?",
    "forward_rng_model-parallel-rng4_#.cnt1.rank?",
    "forward_rng_model-parallel-rng5_#.cnt1.rank?",
    "forward_rng_cpu_#.cnt2.rank?",
    "forward_rng_gpu_#.cnt2.rank?",
    "forward_rng_model-parallel-rng0_#.cnt2.rank?",
    "forward_rng_model-parallel-rng1_#.cnt2.rank?",
    "forward_rng_model-parallel-rng2_#.cnt2.rank?",
    "forward_rng_model-parallel-rng3_#.cnt2.rank?",
    "forward_rng_model-parallel-rng4_#.cnt2.rank?",
    "forward_rng_model-parallel-rng5_#.cnt2.rank?",
    "forward_rng_cpu_#.cnt3.rank?",
    "forward_rng_gpu_#.cnt3.rank?",
    "forward_rng_model-parallel-rng0_#.cnt3.rank?",
    "forward_rng_model-parallel-rng1_#.cnt3.rank?",
    "forward_rng_model-parallel-rng2_#.cnt3.rank?",
    "forward_rng_model-parallel-rng3_#.cnt3.rank?",
    "forward_rng_model-parallel-rng4_#.cnt3.rank?",
    "forward_rng_model-parallel-rng5_#.cnt3.rank?",
    "forward_rng_cpu_#.cnt4.rank?",
    "forward_rng_gpu_#.cnt4.rank?",
    "forward_rng_model-parallel-rng0_#.cnt4.rank?",
    "forward_rng_model-parallel-rng1_#.cnt4.rank?",
    "forward_rng_model-parallel-rng2_#.cnt4.rank?",
    "forward_rng_model-parallel-rng3_#.cnt4.rank?",
    "forward_rng_model-parallel-rng4_#.cnt4.rank?",
    "forward_rng_model-parallel-rng5_#.cnt4.rank?",
    "forward_rng_cpu_#.cnt5.rank?",
    "forward_rng_gpu_#.cnt5.rank?",
    "forward_rng_model-parallel-rng0_#.cnt5.rank?",
    "forward_rng_model-parallel-rng1_#.cnt5.rank?",
    "forward_rng_model-parallel-rng2_#.cnt5.rank?",
    "forward_rng_model-parallel-rng3_#.cnt5.rank?",
    "forward_rng_model-parallel-rng4_#.cnt5.rank?",
    "forward_rng_model-parallel-rng5_#.cnt5.rank?",
]

split8_recompute_rng_list = [
    "recompute_rng_cpu_#.cnt1.rank2",
    "recompute_rng_gpu_#.cnt1.rank2",
    "recompute_rng_model-parallel-rng0_#.cnt1.rank2",
    "recompute_rng_model-parallel-rng1_#.cnt1.rank3",
    "recompute_rng_model-parallel-rng2_#.cnt1.rank4",
    "recompute_rng_model-parallel-rng3_#.cnt1.rank5",
    "recompute_rng_model-parallel-rng4_#.cnt1.rank6",
    "recompute_rng_model-parallel-rng5_#.cnt1.rank7",
    "recompute_rng_cpu_#.cnt0.rank2",
    "recompute_rng_gpu_#.cnt0.rank2",
    "recompute_rng_model-parallel-rng0_#.cnt0.rank2",
    "recompute_rng_model-parallel-rng1_#.cnt0.rank3",
    "recompute_rng_model-parallel-rng2_#.cnt0.rank4",
    "recompute_rng_model-parallel-rng3_#.cnt0.rank5",
    "recompute_rng_model-parallel-rng4_#.cnt0.rank6",
    "recompute_rng_model-parallel-rng5_#.cnt0.rank7",
    "recompute_rng_cpu_#.cnt3.rank2",
    "recompute_rng_gpu_#.cnt3.rank2",
    "recompute_rng_model-parallel-rng0_#.cnt3.rank2",
    "recompute_rng_model-parallel-rng1_#.cnt3.rank3",
    "recompute_rng_model-parallel-rng2_#.cnt3.rank4",
    "recompute_rng_model-parallel-rng3_#.cnt3.rank5",
    "recompute_rng_model-parallel-rng4_#.cnt3.rank6",
    "recompute_rng_model-parallel-rng5_#.cnt3.rank7",
    "recompute_rng_cpu_#.cnt2.rank2",
    "recompute_rng_gpu_#.cnt2.rank2",
    "recompute_rng_model-parallel-rng0_#.cnt2.rank2",
    "recompute_rng_model-parallel-rng1_#.cnt2.rank3",
    "recompute_rng_model-parallel-rng2_#.cnt2.rank4",
    "recompute_rng_model-parallel-rng3_#.cnt2.rank5",
    "recompute_rng_model-parallel-rng4_#.cnt2.rank6",
    "recompute_rng_model-parallel-rng5_#.cnt2.rank7",
    "recompute_rng_cpu_#.cnt5.rank2",
    "recompute_rng_gpu_#.cnt5.rank2",
    "recompute_rng_model-parallel-rng0_#.cnt5.rank2",
    "recompute_rng_model-parallel-rng1_#.cnt5.rank3",
    "recompute_rng_model-parallel-rng2_#.cnt5.rank4",
    "recompute_rng_model-parallel-rng3_#.cnt5.rank5",
    "recompute_rng_model-parallel-rng4_#.cnt5.rank6",
    "recompute_rng_model-parallel-rng5_#.cnt5.rank7",
    "recompute_rng_cpu_#.cnt4.rank2",
    "recompute_rng_gpu_#.cnt4.rank2",
    "recompute_rng_model-parallel-rng0_#.cnt4.rank2",
    "recompute_rng_model-parallel-rng1_#.cnt4.rank3",
    "recompute_rng_model-parallel-rng2_#.cnt4.rank4",
    "recompute_rng_model-parallel-rng3_#.cnt4.rank5",
    "recompute_rng_model-parallel-rng4_#.cnt4.rank6",
    "recompute_rng_model-parallel-rng5_#.cnt4.rank7",
    "recompute_rng_cpu_#.cnt7.rank2",
    "recompute_rng_gpu_#.cnt7.rank2",
    "recompute_rng_model-parallel-rng0_#.cnt7.rank2",
    "recompute_rng_model-parallel-rng1_#.cnt7.rank3",
    "recompute_rng_model-parallel-rng2_#.cnt7.rank4",
    "recompute_rng_model-parallel-rng3_#.cnt7.rank5",
    "recompute_rng_model-parallel-rng4_#.cnt7.rank6",
    "recompute_rng_model-parallel-rng5_#.cnt7.rank7",
    "recompute_rng_cpu_#.cnt6.rank2",
    "recompute_rng_gpu_#.cnt6.rank2",
    "recompute_rng_model-parallel-rng0_#.cnt6.rank2",
    "recompute_rng_model-parallel-rng1_#.cnt6.rank3",
    "recompute_rng_model-parallel-rng2_#.cnt6.rank4",
    "recompute_rng_model-parallel-rng3_#.cnt6.rank5",
    "recompute_rng_model-parallel-rng4_#.cnt6.rank6",
    "recompute_rng_model-parallel-rng5_#.cnt6.rank7",
]

def verify_rng(PATH):
    assert len(split8_forward_rng_list) == len(split8_recompute_rng_list)
    for postfix in ("before",):
        for i in range(len(split8_forward_rng_list)):
            ft_str = f"{PATH}{split8_forward_rng_list[i].replace('#',postfix)}.pt"
            if '?' in ft_str:
                ft0 = torch.load(ft_str.replace('?', '0'))
                ft1 = torch.load(ft_str.replace('?', '1')).to(ft0.device)
                ftensor = [ft0, ft1]
                if not ftensor[0].dtype == ftensor[1].dtype:
                    print(f"ftensor[0] dtype is {ftensor[0].dtype} while ftensor[1] dtype is {ftensor[1].dtype}")
                if not ftensor[0].shape == ftensor[1].shape:
                    print(f"ftensor[0] shape is {ftensor[0].shape} while ftensor[1] shape is {ftensor[1].shape}")
                if not torch.allclose(ftensor[0], ftensor[1], atol=1e-8, rtol=1e-5):
                    print(f"inner test tensor not equal between {ft_str.replace('?','0')} and {ft_str.replace('?','1')}")
            else:
                ftensor = [torch.load(ft_str)]
            btensor = torch.load(f"{PATH}{split8_recompute_rng_list[i].replace('#',postfix)}.pt").to(ftensor[0].device)
            assert isinstance(ftensor[0], torch.Tensor)
            assert isinstance(btensor, torch.Tensor)
            if not ftensor[0].dtype == btensor.dtype:
                print(f"ftensor dtype is {ftensor.dtype} while btensor dtype is {btensor.dtype}")
            if not ftensor[0].shape == btensor.shape:
                print(f"ftensor shape is {ftensor.shape} while btensor shape is {btensor.shape}")
            if not torch.allclose(ftensor[0], btensor, atol=1e-8, rtol=1e-5):
                print(f"tensor not equal between {split8_forward_rng_list[i].replace('#',postfix)} and {split8_recompute_rng_list[i].replace('#',postfix)}")
                # print(f"ftensor {ftensor}, btensor {btensor}")
    print("rng tests between before forward and before recompute end")
    verify_rng_each_layer(PATH)

# @ belong to [2-7]
# & in [c, g]
# * in [bias]
# ! = @ - 2
rng_each_layer_list = [
    ["forward_rng_rank@_&pu_attention_dropout_0.pt", "recompute_rng_rank@_&pu_attention_dropout_3.pt"],
    ["forward_rng_rank@_&pu_attention_dropout_1.pt", "recompute_rng_rank@_&pu_attention_dropout_2.pt"],

    ["forward_rng_rank0_&pu_attention_dropout_0_!.pt", "recompute_rng_rank@_&pu_attention_dropout_5.pt"],
    ["forward_rng_rank0_&pu_attention_dropout_1_!.pt", "recompute_rng_rank@_&pu_attention_dropout_4.pt"],
    ["forward_rng_rank1_&pu_attention_dropout_0_!.pt", "recompute_rng_rank@_&pu_attention_dropout_5.pt"],
        ["forward_rng_rank1_&pu_attention_dropout_1_!.pt", "recompute_rng_rank@_&pu_attention_dropout_4.pt"],
    ["forward_rng_rank0_&pu_attention_dropout_2_!.pt", "recompute_rng_rank@_&pu_attention_dropout_7.pt"],
    ["forward_rng_rank0_&pu_attention_dropout_3_!.pt", "recompute_rng_rank@_&pu_attention_dropout_6.pt"],
    ["forward_rng_rank1_&pu_attention_dropout_2_!.pt", "recompute_rng_rank@_&pu_attention_dropout_7.pt"],
        ["forward_rng_rank1_&pu_attention_dropout_3_!.pt", "recompute_rng_rank@_&pu_attention_dropout_6.pt"],
    ["forward_rng_rank0_&pu_attention_dropout_4_!.pt", "recompute_rng_rank@_&pu_attention_dropout_9.pt"],
    ["forward_rng_rank0_&pu_attention_dropout_5_!.pt", "recompute_rng_rank@_&pu_attention_dropout_8.pt"],
    ["forward_rng_rank1_&pu_attention_dropout_4_!.pt", "recompute_rng_rank@_&pu_attention_dropout_9.pt"],
        ["forward_rng_rank1_&pu_attention_dropout_5_!.pt", "recompute_rng_rank@_&pu_attention_dropout_8.pt"],


    ["forward_rng_&pu_*_dropout.cnt0.rank@.pt", "recompute_rng_&pu_*_dropout.cnt1.rank@.pt"],
    ["forward_rng_&pu_*_dropout.cnt1.rank@.pt", "recompute_rng_&pu_*_dropout.cnt0.rank@.pt"],

    ["forward_rng_&pu_*_dropout.cnt0.rank0.pt", "recompute_rng_&pu_*_dropout.cnt3.rank@.pt"],
    ["forward_rng_&pu_*_dropout.cnt1.rank0.pt", "recompute_rng_&pu_*_dropout.cnt2.rank@.pt"],
    ["forward_rng_&pu_*_dropout.cnt0.rank1.pt", "recompute_rng_&pu_*_dropout.cnt3.rank@.pt"],
        ["forward_rng_&pu_*_dropout.cnt1.rank1.pt", "recompute_rng_&pu_*_dropout.cnt2.rank@.pt"],
    ["forward_rng_&pu_*_dropout.cnt2.rank0.pt", "recompute_rng_&pu_*_dropout.cnt5.rank@.pt"],
    ["forward_rng_&pu_*_dropout.cnt3.rank0.pt", "recompute_rng_&pu_*_dropout.cnt4.rank@.pt"],
    ["forward_rng_&pu_*_dropout.cnt2.rank1.pt", "recompute_rng_&pu_*_dropout.cnt5.rank@.pt"],
        ["forward_rng_&pu_*_dropout.cnt3.rank1.pt", "recompute_rng_&pu_*_dropout.cnt4.rank@.pt"],
    ["forward_rng_&pu_*_dropout.cnt4.rank0.pt", "recompute_rng_&pu_*_dropout.cnt7.rank@.pt"],
    ["forward_rng_&pu_*_dropout.cnt5.rank0.pt", "recompute_rng_&pu_*_dropout.cnt6.rank@.pt"],
    ["forward_rng_&pu_*_dropout.cnt4.rank1.pt", "recompute_rng_&pu_*_dropout.cnt7.rank@.pt"],
        ["forward_rng_&pu_*_dropout.cnt5.rank1.pt", "recompute_rng_&pu_*_dropout.cnt6.rank@.pt"],

    ["forward_rng_rank@_model-parallel-rng!_attention_dropout_0.pt", "recompute_rng_rank@_model-parallel-rng!_attention_dropout_3.pt"],
    ["forward_rng_rank@_model-parallel-rng!_attention_dropout_1.pt", "recompute_rng_rank@_model-parallel-rng!_attention_dropout_2.pt"],

    ["forward_rng_rank0_model-parallel-rng!_attention_dropout_0.pt", "recompute_rng_rank@_model-parallel-rng!_attention_dropout_5.pt"],
    ["forward_rng_rank0_model-parallel-rng!_attention_dropout_1.pt", "recompute_rng_rank@_model-parallel-rng!_attention_dropout_4.pt"],
    ["forward_rng_rank1_model-parallel-rng!_attention_dropout_0.pt", "recompute_rng_rank@_model-parallel-rng!_attention_dropout_5.pt"],
        ["forward_rng_rank1_model-parallel-rng!_attention_dropout_1.pt", "recompute_rng_rank@_model-parallel-rng!_attention_dropout_4.pt"],
    ["forward_rng_rank0_model-parallel-rng!_attention_dropout_2.pt", "recompute_rng_rank@_model-parallel-rng!_attention_dropout_7.pt"],
    ["forward_rng_rank0_model-parallel-rng!_attention_dropout_3.pt", "recompute_rng_rank@_model-parallel-rng!_attention_dropout_6.pt"],
    ["forward_rng_rank1_model-parallel-rng!_attention_dropout_2.pt", "recompute_rng_rank@_model-parallel-rng!_attention_dropout_7.pt"],
        ["forward_rng_rank1_model-parallel-rng!_attention_dropout_3.pt", "recompute_rng_rank@_model-parallel-rng!_attention_dropout_6.pt"],
    ["forward_rng_rank0_model-parallel-rng!_attention_dropout_4.pt", "recompute_rng_rank@_model-parallel-rng!_attention_dropout_9.pt"],
    ["forward_rng_rank0_model-parallel-rng!_attention_dropout_5.pt", "recompute_rng_rank@_model-parallel-rng!_attention_dropout_8.pt"],
    ["forward_rng_rank1_model-parallel-rng!_attention_dropout_4.pt", "recompute_rng_rank@_model-parallel-rng!_attention_dropout_9.pt"],
        ["forward_rng_rank1_model-parallel-rng!_attention_dropout_5.pt", "recompute_rng_rank@_model-parallel-rng!_attention_dropout_8.pt"],
]

def verify_rng_each_layer(PATH):
    new_list = expand_with(rng_each_layer_list, '@')
    new_list = expand_with(new_list, '&')
    new_list = expand_with(new_list, '*')

    print(f"\033[32meach rng state before dropout number: {len(new_list)}\033[0m")
    
    flag = True
    n = 0
    for item in new_list:
        flag = True
        ftensor = torch.load(f"{PATH}{item[0]}")
        btensor = torch.load(f"{PATH}{item[1]}").to(ftensor.device)
        assert isinstance(ftensor, torch.Tensor)
        assert isinstance(btensor, torch.Tensor)
        if not ftensor.dtype == btensor.dtype:
            print(f"{item[0]} dtype is {ftensor.dtype} while {item[1]} dtype is {btensor.dtype}")
            flag = False
        if not ftensor.shape == btensor.shape:
            print(f"{item[0]} shape is {ftensor.shape} while {item[1]} shape is {btensor.shape}")
            flag = False
        if not torch.allclose(ftensor, btensor, atol=1e-8, rtol=1e-5):
            print(f"tensor not equal between {item[0]} and {item[1]}")
            flag = False
        if flag == True:
            n += 1

    print(f"\n\033[34mtests end : \033[32m({n} of {len(new_list)}) passed\033[0m")

def expand_with(lists, char):
    new_list = []
    for item in lists:
        lstr, rstr = item
        if char in lstr or char in rstr:
            if char == '@':
                for i in range(2, 8):
                    lstr_new = lstr.replace('@', str(i)).replace('!', str(i-2))
                    rstr_new = rstr.replace('@', str(i)).replace('!', str(i-2))
                    new_list.append([lstr_new, rstr_new])
            elif char == '&':
                for cg in ('c', 'g'):
                    lstr_new = lstr.replace('&', f"{cg}")
                    rstr_new = rstr.replace('&', f"{cg}")
                    new_list.append([lstr_new, rstr_new])
            elif char == '*':
                for ba in ('bias',):
                    lstr_new = lstr.replace('*', f"{ba}")
                    rstr_new = rstr.replace('*', f"{ba}")
                    new_list.append([lstr_new, rstr_new])
        else:
            new_list.append(item)
    return new_list

