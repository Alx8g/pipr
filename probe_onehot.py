"""Test: embedding-as-onehot-matmul backward determinism on MPS, plus
bitwise comparison of forward result vs gather."""
import sys
import numpy as np
import torch
import torch.nn.functional as F

device = sys.argv[1] if len(sys.argv) > 1 else "mps"
print(f"device {device}")
torch.manual_seed(0)
V, D, S = 256, 256, 513
w = torch.randn(V, D, device=device, requires_grad=True)
idx = torch.randint(0, V, (1, S), device=device)

# forward bitwise: gather vs onehot-matmul
g = F.embedding(idx, w)
oh = F.one_hot(idx, V).to(w.dtype) @ w
print("forward onehot-matmul == gather bitwise:", (g - oh).abs().max().item() == 0.0,
      (g.detach().cpu().numpy().tobytes() == oh.detach().cpu().numpy().tobytes()))

def grad_once(use_onehot):
    w.grad = None
    if use_onehot:
        x = F.one_hot(idx, V).to(w.dtype) @ w
    else:
        x = F.embedding(idx, w)
    loss = (x * x).sum()
    loss.backward()
    return w.grad.detach().cpu().numpy().tobytes()

for use_oh in (False, True):
    r1 = grad_once(use_oh)
    r2 = grad_once(use_oh)
    r3 = grad_once(use_oh)
    print(f"use_onehot={use_oh}: run1==run2 {r1 == r2}, run1==run3 {r1 == r3}")
