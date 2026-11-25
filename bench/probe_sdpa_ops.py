import torch
from torch.profiler import profile, ProfilerActivity
q=torch.randn(2,4,64,32,device='mps',dtype=torch.float16,requires_grad=True)
with torch.autocast('mps',dtype=torch.float16):
    y=torch.nn.functional.scaled_dot_product_attention(q,q,q,is_causal=True)
loss=y.float().sum()
loss.backward()
torch.mps.synchronize()
with profile(activities=[ProfilerActivity.CPU], with_stack=False) as prof:
    with torch.autocast('mps',dtype=torch.float16):
        y=torch.nn.functional.scaled_dot_product_attention(q,q,q,is_causal=True)
    torch.mps.synchronize()
print(prof.key_averages().table(sort_by='self_cpu_time_total', row_limit=20))
