# Verify that the recomputed output tensor of each layer is equal to the corresponding forward output tensor 
# to confirm that the rng state is the same

import torch

PATH="./data/pt/"

split4_forward_list = [
    "forward_output_rank1_step1.pt",
    "forward_output_rank1_step0.pt",
    "forward_output_rank0_step1.pt",
    "forward_output_rank0_step0.pt",
    "forward_output_rank0_step3.pt",
    "forward_output_rank0_step2.pt",
    "forward_output_rank0_step5.pt",
    "forward_output_rank0_step4.pt",
]

split8_forward_list = [
    "forward_output_rank2_step1.pt",
    "forward_output_rank2_step0.pt",
    "forward_output_rank#_step1.pt",
    "forward_output_rank#_step0.pt",
    "forward_output_rank#_step3.pt",
    "forward_output_rank#_step2.pt",
    "forward_output_rank#_step5.pt",
    "forward_output_rank#_step4.pt",
]

split4_forward_rng_list = [
    "forward_rng_rank1_step0_cpu_#",
    "forward_rng_rank1_step0_gpu_#",
    "forward_rng_rank1_step0_model-parallel-rng0_#",
    "forward_rng_rank2_step0_model-parallel-rng1_#",
    "forward_rng_rank3_step0_model-parallel-rng2_#",
    "forward_rng_rank1_step1_cpu_#",
    "forward_rng_rank1_step1_gpu_#",
    "forward_rng_rank1_step1_model-parallel-rng0_#",
    "forward_rng_rank2_step1_model-parallel-rng1_#",
    "forward_rng_rank3_step1_model-parallel-rng2_#",
    "forward_rng_rank0_step0_cpu_#",
    "forward_rng_rank0_step0_gpu_#",
    "forward_rng_rank0_step0_model-parallel-rng0_#",
    "forward_rng_rank0_step0_model-parallel-rng1_#",
    "forward_rng_rank0_step0_model-parallel-rng2_#",
    "forward_rng_rank0_step1_cpu_#",
    "forward_rng_rank0_step1_gpu_#",
    "forward_rng_rank0_step1_model-parallel-rng0_#",
    "forward_rng_rank0_step1_model-parallel-rng1_#",
    "forward_rng_rank0_step1_model-parallel-rng2_#",
    "forward_rng_rank0_step2_cpu_#",
    "forward_rng_rank0_step2_gpu_#",
    "forward_rng_rank0_step2_model-parallel-rng0_#",
    "forward_rng_rank0_step2_model-parallel-rng1_#",
    "forward_rng_rank0_step2_model-parallel-rng2_#",
    "forward_rng_rank0_step3_cpu_#",
    "forward_rng_rank0_step3_gpu_#",
    "forward_rng_rank0_step3_model-parallel-rng0_#",
    "forward_rng_rank0_step3_model-parallel-rng1_#",
    "forward_rng_rank0_step3_model-parallel-rng2_#",
    "forward_rng_rank0_step4_cpu_#",
    "forward_rng_rank0_step4_gpu_#",
    "forward_rng_rank0_step4_model-parallel-rng0_#",
    "forward_rng_rank0_step4_model-parallel-rng1_#",
    "forward_rng_rank0_step4_model-parallel-rng2_#",
    "forward_rng_rank0_step5_cpu_#",
    "forward_rng_rank0_step5_gpu_#",
    "forward_rng_rank0_step5_model-parallel-rng0_#",
    "forward_rng_rank0_step5_model-parallel-rng1_#",
    "forward_rng_rank0_step5_model-parallel-rng2_#"
]

split4_recompute_rng_list = [
    "recompute_rng_rank1_step1_cpu_#",
    "recompute_rng_rank1_step1_gpu_#",
    "recompute_rng_rank1_step1_model-parallel-rng0_#",
    "recompute_rng_rank2_step1_model-parallel-rng1_#",
    "recompute_rng_rank3_step1_model-parallel-rng2_#",
    "recompute_rng_rank1_step0_cpu_#",
    "recompute_rng_rank1_step0_gpu_#",
    "recompute_rng_rank1_step0_model-parallel-rng0_#",
    "recompute_rng_rank2_step0_model-parallel-rng1_#",
    "recompute_rng_rank3_step0_model-parallel-rng2_#",
    "recompute_rng_rank1_step3_cpu_#",
    "recompute_rng_rank1_step3_gpu_#",
    "recompute_rng_rank1_step3_model-parallel-rng0_#",
    "recompute_rng_rank2_step3_model-parallel-rng1_#",
    "recompute_rng_rank3_step3_model-parallel-rng2_#",
    "recompute_rng_rank1_step2_cpu_#",
    "recompute_rng_rank1_step2_gpu_#",
    "recompute_rng_rank1_step2_model-parallel-rng0_#",
    "recompute_rng_rank2_step2_model-parallel-rng1_#",
    "recompute_rng_rank3_step2_model-parallel-rng2_#",
    "recompute_rng_rank1_step5_cpu_#",
    "recompute_rng_rank1_step5_gpu_#",
    "recompute_rng_rank1_step5_model-parallel-rng0_#",
    "recompute_rng_rank2_step5_model-parallel-rng1_#",
    "recompute_rng_rank3_step5_model-parallel-rng2_#",
    "recompute_rng_rank1_step4_cpu_#",
    "recompute_rng_rank1_step4_gpu_#",
    "recompute_rng_rank1_step4_model-parallel-rng0_#",
    "recompute_rng_rank2_step4_model-parallel-rng1_#",
    "recompute_rng_rank3_step4_model-parallel-rng2_#",
    "recompute_rng_rank1_step7_cpu_#",
    "recompute_rng_rank1_step7_gpu_#",
    "recompute_rng_rank1_step7_model-parallel-rng0_#",
    "recompute_rng_rank2_step7_model-parallel-rng1_#",
    "recompute_rng_rank3_step7_model-parallel-rng2_#",
    "recompute_rng_rank1_step6_cpu_#",
    "recompute_rng_rank1_step6_gpu_#",
    "recompute_rng_rank1_step6_model-parallel-rng0_#",
    "recompute_rng_rank2_step6_model-parallel-rng1_#",
    "recompute_rng_rank3_step6_model-parallel-rng2_#",
]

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

def verify_split4():
    assert len(split4_forward_rng_list) == len(split4_recompute_rng_list)
    for postfix in ("before",):
        for i in range(len(split4_forward_rng_list)):
            ftensor = torch.load(f"{PATH}{split4_forward_rng_list[i].replace('#',postfix)}.pt")
            btensor = torch.load(f"{PATH}{split4_recompute_rng_list[i].replace('#',postfix)}.pt").to(ftensor.device)
            assert isinstance(ftensor, torch.Tensor)
            assert isinstance(btensor, torch.Tensor)
            if not ftensor.dtype == btensor.dtype:
                print(f"ftensor dtype is {ftensor.dtype} while btensor dtype is {btensor.dtype}")
            if not ftensor.shape == btensor.shape:
                print(f"ftensor shape is {ftensor.shape} while btensor shape is {btensor.shape}")
            if not torch.allclose(ftensor, btensor, atol=1e-8, rtol=1e-5):
                print(f"tensor not equal between {split4_forward_rng_list[i].replace('#',postfix)} and {split4_recompute_rng_list[i].replace('#',postfix)}")
                print(f"ftensor {ftensor}, btensor {btensor}")
    print("rng tests end")
    for i in range(8):
        ftensor = torch.load(f"{PATH}{split4_forward_list[i]}")
        btensor = torch.load(f"{PATH}recompute_output_rank1_step{i}.pt").to(ftensor.device)
        assert isinstance(ftensor, torch.Tensor)
        assert isinstance(btensor, torch.Tensor)
        if not ftensor.dtype == btensor.dtype:
            print(f"ftensor dtype is {ftensor.dtype} while btensor dtype is {btensor.dtype}")
        if not ftensor.shape == btensor.shape:
            print(f"ftensor shape is {ftensor.shape} while btensor shape is {btensor.shape}")
        if not torch.allclose(ftensor, btensor, atol=1e-8, rtol=1e-5):
            print(f"tensor not equal at step {i}")
    print("all tests end")

def verify_split8():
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
    print("rng tests end")
    for i in range(8):
        btensor = torch.load(f"{PATH}recompute_output_rank2_step{i}.pt")
        ft_str  = f"{PATH}{split8_forward_list[i]}"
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
            print(f"ftensor dtype is {ftensor.dtype} while btensor dtype is {btensor.dtype}")
        if not ftensor.shape == btensor.shape:
            print(f"ftensor shape is {ftensor.shape} while btensor shape is {btensor.shape}")
        if not torch.allclose(ftensor, btensor, atol=1e-8, rtol=1e-5):
            print(f"tensor not equal at step {i}")
    print("all tests end")

def verify_weight():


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
    # for rank in range(4):
    #     for layer in range(2):
    #         bweight = torch.load(t_str.replace('?',f"{rank}").replace('@',f"{layer}").replace('#', "before"))
    #         aweight = torch.load(t_str.replace('?',f"{rank}").replace('@',f"{layer}").replace('#', "after")).to(bweight.device)
    #         if torch.allclose(bweight, aweight, atol=1e-8, rtol=1e-5):
    #             print(f"rank: {rank}, layer: {layer} weight not update successfully")

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="verify")

    parser.add_argument("--type", "-t", type=str, required=True, help="split world size")

    args = parser.parse_args()
    if args.type == "split8":
        verify_split8()
    elif args.type == "split4":
        verify_split4()
    elif args.type == "weight":
        verify_weight()
