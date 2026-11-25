"""Reproduce full-model embed grad nondeterminism in isolation:
tied embedding/head weight, realistic CE backward."""
import sys
import numpy as np
import torch
import torch.nn.functional as F

device = sys.argv[1] if len(sys.argv) > 1 else "mps"
print(f"device {device}")
torch.manual_seed(0)
V, D, S = 256, 256, 512
idx = torch.randint(0, V, (1, S + 1), device=device)
tgt = torch.randint(0, V, (1, S), device=device)

def run(mode, trials=4):
    """mode: 'tied', 'onehot', 'untied'"""
    outs = []
    for _ in range(trials):
        torch.manual_seed(0)
        w = torch.randn(V, D, device=device, requires_grad=True)
        if mode == "tied":
            x = F.embedding(idx, w)
            logits = x @ w.t()
        elif mode == "onehot":
            x = F.one_hot(idx, V).to(w.dtype) @ w
            logits = x @ w.t()
        elif mode == "untied":
            w2 = torch.randn(V, D, device=device, requires_grad=True)
            x = F.embedding(idx, w)
            logits = x @ w2.t()
        loss = F.cross_entropy(logits[:, :S].reshape(-1, V).float(), tgt.reshape(-1))
        loss.backward()
        outs.append(w.grad.detach().cpu().numpy().tobytes())
    same = all(o == outs[0] for o in outs)
    print(f"  mode={mode}: grads bitwise identical across {trials} runs: {same}")
    return same

print("tied embedding+head CE backward:")
for mode in ("tied", "onehot", "untied"):
    run(mode)
