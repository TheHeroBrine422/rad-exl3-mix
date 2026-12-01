import torch
d=torch.device("cuda")
t=torch.randn(1,4,300000,128,dtype=torch.bfloat16,device=d); n=200000
src=t[:,:,:n]
for mode in ("old","new"):
    h=torch.empty(src.shape,dtype=src.dtype,pin_memory=True)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base=torch.cuda.memory_allocated()
    if mode=="old": h.copy_(src,non_blocking=True)
    else:
        for b in range(1):
            for k in range(4): h[b,k].copy_(t[b,k,:n],non_blocking=True)
    torch.cuda.synchronize()
    print(mode,"extra card MiB",(torch.cuda.max_memory_allocated()-base)/2**20,"equal",torch.equal(h,src.cpu()))
