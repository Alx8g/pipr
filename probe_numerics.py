"""Probe bitwise numerics of the model forward on mps vs cpu.

Questions:
 Q1: same input, same shape, run twice -> bitwise identical? (determinism)
 Q2: full window (real future bytes) vs zero-padded future -> logits at the
     query position bitwise identical? (causal-mask bitwise isolation)
 Q3: grad-enabled forward vs no_grad forward -> bitwise identical?
 Q4: batch row in a B=4 batch vs same row in a B=1 batch -> bitwise identical?
"""
import sys
import numpy as np
import torch

from model import ByteTransformer

def build(device):
    torch.manual_seed(1234)
    maxlen = 256 + 256 + 2
    return ByteTransformer(256, 4, 256, 4, ctx_len=maxlen).to(device)

def bits(t):
    return t.detach().float().cpu().numpy().tobytes()

def cmp(tag, a, b):
    same = bits(a) == bits(b)
    if same:
        print(f"  {tag}: BITWISE IDENTICAL")
    else:
        d = (a.detach().float().cpu() - b.detach().float().cpu()).abs()
        nz = (d > 0).sum().item()
        print(f"  {tag}: DIFFER  maxdiff={d.max().item():.3e} n_diff={nz}/{d.numel()}")
    return same

def probe(device):
    print(f"== device {device} ==")
    torch.manual_seed(99)
    m = build(device)
    winlen = 512  # window positions excl BOS
    rng = np.random.RandomState(0)
    inp_full = np.zeros((1, winlen + 1), dtype=np.int64)
    inp_full[0, 0] = 0
    inp_full[0, 1:] = rng.randint(0, 256, size=winlen)
    x_full = torch.from_numpy(inp_full).to(device)

    qpos = 300  # query position in the output

    with torch.no_grad():
        out1 = m(x_full)
        out2 = m(x_full)
    cmp("Q1 no_grad determinism", out1, out2)

    # grad mode forward
    out3 = m(x_full)
    cmp("Q3 grad vs no_grad", out1, out3)
    out3b = m(x_full)
    cmp("Q1b grad determinism", out3, out3b)

    # zero-padded variant: same content up to qpos, zeros after
    inp_pad = inp_full.copy()
    inp_pad[0, qpos + 1 + 1:] = 0  # input idx qpos+1 holds byte feeding output qpos; zero after that
    # careful: output[qpos] may attend inputs 0..qpos inclusive. Zero positions > qpos.
    inp_pad = inp_full.copy()
    inp_pad[0, qpos + 1:] = 0
    x_pad = torch.from_numpy(inp_pad).to(device)
    with torch.no_grad():
        outp = m(x_pad)
    cmp("Q2 full vs zero-pad @qpos (no_grad)", out1[0, qpos, :], outp[0, qpos, :])
    outpg = m(x_pad)
    cmp("Q2 full vs zero-pad @qpos (grad)", out3[0, qpos, :], outpg[0, qpos, :])

    # also compare a full row slice across all positions <= qpos
    cmp("Q2 prefix rows full-vs-pad", out1[0, :qpos + 1, :], outp[0, :qpos + 1, :])

    # Q4: batch dependence
    inp4 = np.tile(inp_full, (4, 1))
    for r in range(1, 4):
        inp4[r, 1:] = rng.randint(0, 256, size=winlen)
    inp4[0] = inp_full[0]
    x4 = torch.from_numpy(inp4).to(device)
    with torch.no_grad():
        out4 = m(x4)
    cmp("Q4 row0 in batch4 vs batch1", out4[0], out1[0])

    # Q4b: same shape [4,...] but compare row0 across two runs where other rows differ
    inp4b = inp4.copy()
    inp4b[1, 1:] = (inp4b[1, 1:] + 1) % 256
    x4b = torch.from_numpy(inp4b).to(device)
    with torch.no_grad():
        out4b = m(x4b)
    cmp("Q4b row0 batch4 vs batch4(other rows differ)", out4[0], out4b[0])
    print()

for dev in ("mps", "cpu"):
    probe(dev)
