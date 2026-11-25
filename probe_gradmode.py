"""Where does the MPS grad-mode vs no_grad forward bitwise difference come from?"""
import numpy as np
import torch
import torch.nn.functional as F

device = "mps"
torch.manual_seed(0)
B, S, D, H = 1, 513, 256, 4
x0 = torch.randn(B, S, D, device=device)

def bits(t):
    return t.detach().cpu().numpy().tobytes()

def cmp(tag, a, b):
    print(f"  {tag}: {'BITWISE IDENTICAL' if bits(a) == bits(b) else 'DIFFER'}")

# 1. plain linear
lin = torch.nn.Linear(D, D, bias=False).to(device)
with torch.no_grad():
    a = lin(x0)
b = lin(x0)
cmp("Linear grad vs no_grad", a, b)

# 1b. linear with weight requiring grad (it does) but input not — same as above.
# 2. SDPA
q = torch.randn(B, H, S, D // H, device=device)
k = torch.randn(B, H, S, D // H, device=device)
v = torch.randn(B, H, S, D // H, device=device)
with torch.no_grad():
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
b = F.scaled_dot_product_attention(q, k, v, is_causal=True)
cmp("SDPA(grad inputs) vs no_grad", a, b)
q2 = q.detach()
k2 = k.detach()
v2 = v.detach()
with torch.no_grad():
    a = F.scaled_dot_product_attention(q2, k2, v2, is_causal=True)
cmp("SDPA detached-inputs both", a, b)

# 3. SDPA where inputs require grad vs not, both in grad-enabled context
qg = q.clone().requires_grad_(True)
kg = k.clone().requires_grad_(True)
vg = v.clone().requires_grad_(True)
c = F.scaled_dot_product_attention(qg, kg, vg, is_causal=True)
with torch.no_grad():
    d = F.scaled_dot_product_attention(q2, k2, v2, is_causal=True)
cmp("SDPA req-grad inputs vs detached (grad ctx vs no_grad)", c, d)

# 4. embedding one-hot matmul grad vs no_grad
w = torch.randn(256, D, device=device, requires_grad=True)
idx = torch.randint(0, 256, (B, S), device=device)
with torch.no_grad():
    a = F.one_hot(idx, 256).to(w.dtype) @ w
b = F.one_hot(idx, 256).to(w.dtype) @ w
cmp("onehot-matmul grad vs no_grad", a, b)

# 5. matmul generally
m1 = torch.randn(S, D, device=device)
m2 = torch.randn(D, D, device=device, requires_grad=True)
with torch.no_grad():
    a = m1 @ m2
b = m1 @ m2
cmp("matmul grad vs no_grad", a, b)

# 6. rsqrt/mean elementwise chains
with torch.no_grad():
    a = x0 * torch.rsqrt(x0.pow(2).mean(-1, keepdim=True) + 1e-5)
b = x0 * torch.rsqrt(x0.pow(2).mean(-1, keepdim=True) + 1e-5)
cmp("rmsnorm-ish grad vs no_grad", a, b)
