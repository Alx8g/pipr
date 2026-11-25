"""Isolate which part of the backward pass is nondeterministic on MPS."""
import sys
import numpy as np
import torch
import torch.nn.functional as F

from model import ByteTransformer

device = sys.argv[1] if len(sys.argv) > 1 else "mps"
print(f"device {device}")

def build():
    torch.manual_seed(1234)
    maxlen = 256 + 256 + 2
    return ByteTransformer(256, 4, 256, 4, ctx_len=maxlen).to(device)

torch.manual_seed(0)
m = build()
rng = np.random.RandomState(0)
winlen = 512
inp = np.zeros((1, winlen + 1), dtype=np.int64)
inp[0, 1:] = rng.randint(0, 256, size=winlen)
tgt = inp[0, 1:].copy()
inp_t = torch.from_numpy(inp).to(device)
tgt_t = torch.from_numpy(tgt).to(device)

def grads_once():
    logits = m(inp_t)
    loss = F.cross_entropy(logits[:, :winlen].reshape(-1, 256).float(), tgt_t.reshape(-1))
    m.zero_grad(set_to_none=True)
    loss.backward()
    return {n: p.grad.detach().cpu().numpy().tobytes() for n, p in m.named_parameters()}

g1 = grads_once()
g2 = grads_once()
print("per-parameter gradient bitwise comparison across two identical backwards:")
for n in g1:
    same = g1[n] == g2[n]
    if not same:
        a = np.frombuffer(g1[n], dtype=np.float32)
        b = np.frombuffer(g2[n], dtype=np.float32)
        d = np.abs(a - b)
        print(f"  {n}: DIFFER maxdiff={d.max():.3e} n_diff={(d>0).sum()}/{d.size}")
    else:
        print(f"  {n}: same")
allsame = all(g1[n] == g2[n] for n in g1)
print("ALL GRADS SAME" if allsame else "GRADS DIFFER SOMEWHERE")
