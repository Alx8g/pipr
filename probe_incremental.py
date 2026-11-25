"""Bitwise symmetry probe for the KV-cached incremental coding path.

Simulates encoder and decoder in one process.  At every coding position it
compares logits and quantization tables bit-for-bit; after every training step
it compares all model weights bit-for-bit.  The arithmetic coder itself is an
exact integer inverse, so this probe isolates the neural-network symmetry that
prevents encode/decode desynchronisation.
"""

import sys

import numpy as np
import torch

from model import ByteTransformer
from nzipcore import make_tables
from nzip import begin_incremental_chunk, build_train_tensors, train_chunk


def build(device, seed=1234, layers=4, dmodel=256, heads=4, ctx=256, block=256):
    torch.manual_seed(seed)
    maxlen = ctx + block + 2
    return ByteTransformer(256, layers, dmodel, heads, ctx_len=maxlen).to(device)


def bits(t):
    return t.detach().cpu().numpy().tobytes()


def wbits(model):
    return b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "mps"
    nbytes = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    batch = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    steps = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    ctx = int(sys.argv[5]) if len(sys.argv) > 5 else 256
    block = int(sys.argv[6]) if len(sys.argv) > 6 else 256
    seglen = int(sys.argv[7]) if len(sys.argv) > 7 else 4096
    layers = int(sys.argv[8]) if len(sys.argv) > 8 else 4
    dmodel = int(sys.argv[9]) if len(sys.argv) > 9 else 256
    heads = int(sys.argv[10]) if len(sys.argv) > 10 else 4
    lr = 5e-4

    data = open("data/ns_corpus.bin", "rb").read()[:nbytes]
    enc_m = build(device, layers=layers, dmodel=dmodel, heads=heads, ctx=ctx, block=block)
    dec_m = build(device, layers=layers, dmodel=dmodel, heads=heads, ctx=ctx, block=block)
    if wbits(enc_m) != wbits(dec_m):
        print("FAIL: initial weights differ")
        return 1
    enc_opt = torch.optim.AdamW(enc_m.parameters(), lr=lr)
    dec_opt = torch.optim.AdamW(dec_m.parameters(), lr=lr)

    n = len(data)
    nsegs = (n + seglen - 1) // seglen
    padded_enc = bytearray(data) + bytearray(nsegs * seglen - n)
    padded_dec = bytearray(nsegs * seglen)
    positions = 0

    for sb in range(0, nsegs, batch):
        rows = list(range(sb, min(sb + batch, nsegs)))
        cache_len = ctx + block + 1
        ecache = enc_m.init_cache(len(rows), cache_len, device=device)
        dcache = dec_m.init_cache(len(rows), cache_len, device=device)
        ehost = torch.empty((len(rows), 1), dtype=torch.int64)
        dhost = torch.empty((len(rows), 1), dtype=torch.int64)
        edev = torch.empty((len(rows), 1), dtype=torch.int64, device=device)
        ddev = torch.empty((len(rows), 1), dtype=torch.int64, device=device)

        for t in range(0, seglen, block):
            blk = min(block, seglen - t)
            wstart, winlen, base = begin_incremental_chunk(
                enc_m, ecache, ehost, edev, padded_enc, rows, seglen,
                t, blk, ctx, device)
            dwstart, dwinlen, dbase = begin_incremental_chunk(
                dec_m, dcache, dhost, ddev, padded_dec, rows, seglen,
                t, blk, ctx, device)
            if (wstart, winlen, base) != (dwstart, dwinlen, dbase):
                print(f"FAIL: geometry mismatch at t={t}")
                return 1
            if torch.ne(ehost, dhost).any():
                print(f"FAIL: initial token mismatch at t={t}")
                return 1

            for j in range(blk):
                pos = t + j
                with torch.no_grad():
                    elg = enc_m.step(edev, ecache, base + j)
                    dlg = dec_m.step(ddev, dcache, base + j)
                if bits(elg) != bits(dlg):
                    diff = (elg.detach().cpu() - dlg.detach().cpu()).abs()
                    print(f"FAIL: logits differ at pos={pos} t={t} j={j}: "
                          f"maxdiff={diff.max().item():.3e} "
                          f"ndiff={(diff > 0).sum().item()}/256")
                    return 1
                etb = make_tables(elg)
                dtb = make_tables(dlg)
                if not np.array_equal(etb, dtb):
                    print(f"FAIL: tables differ at pos={pos} despite equal logits")
                    return 1
                for k, r in enumerate(rows):
                    lo = r * seglen
                    sym = padded_enc[lo + pos]
                    padded_dec[lo + pos] = sym
                    ehost[k, 0] = sym
                    dhost[k, 0] = sym
                if j + 1 < blk:
                    edev.copy_(ehost)
                    ddev.copy_(dhost)
                positions += len(rows)

            einp, etgt = build_train_tensors(padded_enc, rows, seglen, wstart,
                                             t, blk, winlen, device)
            dinp, dtgt = build_train_tensors(padded_dec, rows, seglen, wstart,
                                             t, blk, winlen, device)
            if bits(einp) != bits(dinp) or bits(etgt) != bits(dtgt):
                print(f"FAIL: training tensors differ at t={t}")
                return 1
            for si in range(steps):
                # Keep the two optimizers in the same state and compare after
                # each individual AdamW update.
                train_chunk(enc_m, enc_opt, einp, etgt, winlen, 1)
                train_chunk(dec_m, dec_opt, dinp, dtgt, winlen, 1)
                if wbits(enc_m) != wbits(dec_m):
                    print(f"FAIL: weights differ after training t={t} step={si}")
                    return 1
            print(f"chunk t={t}: bitwise OK", flush=True)

    print(f"NO DIVERGENCE: incremental encode/decode bitwise equal for "
          f"{positions} coded row-positions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
