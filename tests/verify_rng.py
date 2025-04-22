import torch
split8_forward_rng_list = [
    "forward_rng_rank2_step0_cpu_#",
    "forward_rng_rank2_step0_gpu_#",
    "forward_rng_rank2_step0_model-parallel-rng0_#",
    "forward_rng_rank3_step0_model-parallel-rng1_#",
    "forward_rng_rank4_step0_model-parallel-rng2_#",
    "forward_rng_rank5_step0_model-parallel-rng3_#",
    "forward_rng_rank6_step0_model-parallel-rng4_#",
    "forward_rng_rank7_step0_model-parallel-rng5_#",
    "forward_rng_rank2_step1_cpu_#",
    "forward_rng_rank2_step1_gpu_#",
    "forward_rng_rank2_step1_model-parallel-rng0_#",
    "forward_rng_rank3_step1_model-parallel-rng1_#",
    "forward_rng_rank4_step1_model-parallel-rng2_#",
    "forward_rng_rank5_step1_model-parallel-rng3_#",
    "forward_rng_rank6_step1_model-parallel-rng4_#",
    "forward_rng_rank7_step1_model-parallel-rng5_#",
    "forward_rng_rank?_step0_cpu_#",
    "forward_rng_rank?_step0_gpu_#",
    "forward_rng_rank?_step0_model-parallel-rng0_#",
    "forward_rng_rank?_step0_model-parallel-rng1_#",
    "forward_rng_rank?_step0_model-parallel-rng2_#",
    "forward_rng_rank?_step0_model-parallel-rng3_#",
    "forward_rng_rank?_step0_model-parallel-rng4_#",
    "forward_rng_rank?_step0_model-parallel-rng5_#",
    "forward_rng_rank?_step1_cpu_#",
    "forward_rng_rank?_step1_gpu_#",
    "forward_rng_rank?_step1_model-parallel-rng0_#",
    "forward_rng_rank?_step1_model-parallel-rng1_#",
    "forward_rng_rank?_step1_model-parallel-rng2_#",
    "forward_rng_rank?_step1_model-parallel-rng3_#",
    "forward_rng_rank?_step1_model-parallel-rng4_#",
    "forward_rng_rank?_step1_model-parallel-rng5_#",
    "forward_rng_rank?_step2_cpu_#",
    "forward_rng_rank?_step2_gpu_#",
    "forward_rng_rank?_step2_model-parallel-rng0_#",
    "forward_rng_rank?_step2_model-parallel-rng1_#",
    "forward_rng_rank?_step2_model-parallel-rng2_#",
    "forward_rng_rank?_step2_model-parallel-rng3_#",
    "forward_rng_rank?_step2_model-parallel-rng4_#",
    "forward_rng_rank?_step2_model-parallel-rng5_#",
    "forward_rng_rank?_step3_cpu_#",
    "forward_rng_rank?_step3_gpu_#",
    "forward_rng_rank?_step3_model-parallel-rng0_#",
    "forward_rng_rank?_step3_model-parallel-rng1_#",
    "forward_rng_rank?_step3_model-parallel-rng2_#",
    "forward_rng_rank?_step3_model-parallel-rng3_#",
    "forward_rng_rank?_step3_model-parallel-rng4_#",
    "forward_rng_rank?_step3_model-parallel-rng5_#",
    "forward_rng_rank?_step4_cpu_#",
    "forward_rng_rank?_step4_gpu_#",
    "forward_rng_rank?_step4_model-parallel-rng0_#",
    "forward_rng_rank?_step4_model-parallel-rng1_#",
    "forward_rng_rank?_step4_model-parallel-rng2_#",
    "forward_rng_rank?_step4_model-parallel-rng3_#",
    "forward_rng_rank?_step4_model-parallel-rng4_#",
    "forward_rng_rank?_step4_model-parallel-rng5_#",
    "forward_rng_rank?_step5_cpu_#",
    "forward_rng_rank?_step5_gpu_#",
    "forward_rng_rank?_step5_model-parallel-rng0_#",
    "forward_rng_rank?_step5_model-parallel-rng1_#",
    "forward_rng_rank?_step5_model-parallel-rng2_#",
    "forward_rng_rank?_step5_model-parallel-rng3_#",
    "forward_rng_rank?_step5_model-parallel-rng4_#",
    "forward_rng_rank?_step5_model-parallel-rng5_#",
]

split8_recompute_rng_list = [
    "recompute_rng_rank2_step1_cpu_#",
    "recompute_rng_rank2_step1_gpu_#",
    "recompute_rng_rank2_step1_model-parallel-rng0_#",
    "recompute_rng_rank3_step1_model-parallel-rng1_#",
    "recompute_rng_rank4_step1_model-parallel-rng2_#",
    "recompute_rng_rank5_step1_model-parallel-rng3_#",
    "recompute_rng_rank6_step1_model-parallel-rng4_#",
    "recompute_rng_rank7_step1_model-parallel-rng5_#",
    "recompute_rng_rank2_step0_cpu_#",
    "recompute_rng_rank2_step0_gpu_#",
    "recompute_rng_rank2_step0_model-parallel-rng0_#",
    "recompute_rng_rank3_step0_model-parallel-rng1_#",
    "recompute_rng_rank4_step0_model-parallel-rng2_#",
    "recompute_rng_rank5_step0_model-parallel-rng3_#",
    "recompute_rng_rank6_step0_model-parallel-rng4_#",
    "recompute_rng_rank7_step0_model-parallel-rng5_#",
    "recompute_rng_rank2_step3_cpu_#",
    "recompute_rng_rank2_step3_gpu_#",
    "recompute_rng_rank2_step3_model-parallel-rng0_#",
    "recompute_rng_rank3_step3_model-parallel-rng1_#",
    "recompute_rng_rank4_step3_model-parallel-rng2_#",
    "recompute_rng_rank5_step3_model-parallel-rng3_#",
    "recompute_rng_rank6_step3_model-parallel-rng4_#",
    "recompute_rng_rank7_step3_model-parallel-rng5_#",
    "recompute_rng_rank2_step2_cpu_#",
    "recompute_rng_rank2_step2_gpu_#",
    "recompute_rng_rank2_step2_model-parallel-rng0_#",
    "recompute_rng_rank3_step2_model-parallel-rng1_#",
    "recompute_rng_rank4_step2_model-parallel-rng2_#",
    "recompute_rng_rank5_step2_model-parallel-rng3_#",
    "recompute_rng_rank6_step2_model-parallel-rng4_#",
    "recompute_rng_rank7_step2_model-parallel-rng5_#",
    "recompute_rng_rank2_step5_cpu_#",
    "recompute_rng_rank2_step5_gpu_#",
    "recompute_rng_rank2_step5_model-parallel-rng0_#",
    "recompute_rng_rank3_step5_model-parallel-rng1_#",
    "recompute_rng_rank4_step5_model-parallel-rng2_#",
    "recompute_rng_rank5_step5_model-parallel-rng3_#",
    "recompute_rng_rank6_step5_model-parallel-rng4_#",
    "recompute_rng_rank7_step5_model-parallel-rng5_#",
    "recompute_rng_rank2_step4_cpu_#",
    "recompute_rng_rank2_step4_gpu_#",
    "recompute_rng_rank2_step4_model-parallel-rng0_#",
    "recompute_rng_rank3_step4_model-parallel-rng1_#",
    "recompute_rng_rank4_step4_model-parallel-rng2_#",
    "recompute_rng_rank5_step4_model-parallel-rng3_#",
    "recompute_rng_rank6_step4_model-parallel-rng4_#",
    "recompute_rng_rank7_step4_model-parallel-rng5_#",
    "recompute_rng_rank2_step7_cpu_#",
    "recompute_rng_rank2_step7_gpu_#",
    "recompute_rng_rank2_step7_model-parallel-rng0_#",
    "recompute_rng_rank3_step7_model-parallel-rng1_#",
    "recompute_rng_rank4_step7_model-parallel-rng2_#",
    "recompute_rng_rank5_step7_model-parallel-rng3_#",
    "recompute_rng_rank6_step7_model-parallel-rng4_#",
    "recompute_rng_rank7_step7_model-parallel-rng5_#",
    "recompute_rng_rank2_step6_cpu_#",
    "recompute_rng_rank2_step6_gpu_#",
    "recompute_rng_rank2_step6_model-parallel-rng0_#",
    "recompute_rng_rank3_step6_model-parallel-rng1_#",
    "recompute_rng_rank4_step6_model-parallel-rng2_#",
    "recompute_rng_rank5_step6_model-parallel-rng3_#",
    "recompute_rng_rank6_step6_model-parallel-rng4_#",
    "recompute_rng_rank7_step6_model-parallel-rng5_#",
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


    ["forward_rng_rank@_&pu_*_dropout_0.pt", "recompute_rng_rank@_&pu_*_dropout_3.pt"],
    ["forward_rng_rank@_&pu_*_dropout_1.pt", "recompute_rng_rank@_&pu_*_dropout_2.pt"],

    ["forward_rng_rank0_&pu_*_dropout_0.pt", "recompute_rng_rank@_&pu_*_dropout_5.pt"],
    ["forward_rng_rank0_&pu_*_dropout_1.pt", "recompute_rng_rank@_&pu_*_dropout_4.pt"],
    ["forward_rng_rank1_&pu_*_dropout_0.pt", "recompute_rng_rank@_&pu_*_dropout_5.pt"],
        ["forward_rng_rank1_&pu_*_dropout_1.pt", "recompute_rng_rank@_&pu_*_dropout_4.pt"],
    ["forward_rng_rank0_&pu_*_dropout_2.pt", "recompute_rng_rank@_&pu_*_dropout_7.pt"],
    ["forward_rng_rank0_&pu_*_dropout_3.pt", "recompute_rng_rank@_&pu_*_dropout_6.pt"],
    ["forward_rng_rank1_&pu_*_dropout_2.pt", "recompute_rng_rank@_&pu_*_dropout_7.pt"],
        ["forward_rng_rank1_&pu_*_dropout_3.pt", "recompute_rng_rank@_&pu_*_dropout_6.pt"],
    ["forward_rng_rank0_&pu_*_dropout_4.pt", "recompute_rng_rank@_&pu_*_dropout_9.pt"],
    ["forward_rng_rank0_&pu_*_dropout_5.pt", "recompute_rng_rank@_&pu_*_dropout_8.pt"],
    ["forward_rng_rank1_&pu_*_dropout_4.pt", "recompute_rng_rank@_&pu_*_dropout_9.pt"],
        ["forward_rng_rank1_&pu_*_dropout_5.pt", "recompute_rng_rank@_&pu_*_dropout_8.pt"],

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

