"""Isolate train-step nondeterminism on MPS: run an identical train sequence
twice in-process from the same seed; compare forward logits and weights bitwise
after each step."""
import sys
import numpy as np
import torch
import torch.nn.functional as F

from model import ByteTransformer

def build(device):
    torch.manual_seed(1234)
    maxlen = 256 + 256 + 2
    return ByteTransformer(256, 4, 256, 4, ctx_len=maxlen).to(device)

def wbits(model):
    return b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())

def run_seq(device, steps=6, winlen=512):
    torch.manual_seed(1234)
    m = build(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    rng = np.random.RandomState(0)
    inp = np.zeros((1, winlen + 1), dtype=np.int64)
    inp[0, 1:] = rng.randint(0, 256, size=winlen)
    tgt = np.zeros((1, winlen), dtype=np.int64)
    tgt[0] = inp[0, 1:]
    inp_t = torch.from_numpy(inp).to(device)
    tgt_t = torch.from_numpy(tgt).to(device)
    log = []
    torch.manual_seed(555)  # any dropout-like randomness parity
    for si in range(steps):
        logits = m(inp_t)
        lb = logits.detach().cpu().numpy().tobytes()
        loss = F.cross_entropy(logits[:, :winlen].reshape(-1, 256).float(), tgt_t.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        log.append((lb, loss.item(), wbits(m)))
    return log

device = sys.argv[1] if len(sys.argv) > 1 else "mps"
print(f"device {device}")
a = run_seq(device)
b = run_seq(device)
for i, (x, y) in enumerate(zip(a, b)):
    fsame = x[0] == y[0]
    wsame = x[2] == y[2]
    print(f"step {i}: logits bitwise {'SAME' if fsame else 'DIFFER'}  loss {x[1]:.8f}/{y[1]:.8f}  weights-after-step {'SAME' if wsame else 'DIFFER'}")
    if not wsame:
        # find first differing param bytes count
        diff = sum(1 for cx, cy in zip(x[2], y[2]) if cx != cy)
        print(f"   weight bytes differing: {diff}")
        break
