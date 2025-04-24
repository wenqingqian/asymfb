import torch

if __name__ == "__main__":
    dtype = torch.int
    device = "cuda"

    c1 = torch.full((2,3,2,3), 0, dtype=dtype, device=device)
    c2 = torch.full((2,3,2,3), 1, dtype=dtype, device=device)

    c  = torch.concat([c1,c2],dim=2)

    c3 = torch.full((2,3,4,3),2,dtype=dtype,device=device)

    c3[:,:,:2,:]=c1
    c3[:,:,2:,:]=c2

    print(c)
    print(c3)