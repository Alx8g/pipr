"""In-process encode/decode bitwise divergence hunter.

Simulates both sides simultaneously in one process:
  - enc_model encodes, dec_model decodes, both train in lockstep.
  - after every forward/training step, compare logits/weights bitwise.
  - report the FIRST divergence: which position, which side artifact,
    whether coding logits or training weights diverged first.
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F

from model import ByteTransformer
from nzipcore import make_tables, BOS_PAD

def build(device, seed=1234, ctx=256, block=256):
    torch.manual_seed(seed)
    maxlen = ctx + block + 2
    return ByteTransformer(256, 4, 256, 4, ctx_len=maxlen).to(device)

def bits(t):
    return t.detach().cpu().numpy().tobytes()

def wbits(model):
    return b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())

def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "mps"
    nbytes = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    batch = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    lr = 1e-3
    steps = 3
    ctx, block, seglen = 256, 256, 4096

    data = open("data/ns_corpus.bin", "rb").read()[:nbytes]
    enc_m = build(device)
    dec_m = build(device)
    assert wbits(enc_m) == wbits(dec_m), "init weights differ?!"
    enc_opt = torch.optim.AdamW(enc_m.parameters(), lr=lr)
    dec_opt = torch.optim.AdamW(dec_m.parameters(), lr=lr)

    n = len(data)
    nsegs = (n + seglen - 1) // seglen
    padded_enc = bytearray(data) + bytearray(nsegs * seglen - n)
    padded_dec = bytearray(nsegs * seglen)

    n_fwd = 0
    for sb in range(0, nsegs, batch):
        rows = list(range(sb, min(sb + batch, nsegs)))
        for t in range(0, seglen, block):
            blk = min(block, seglen - t)
            wstart = max(0, t - ctx)
            winlen = (t + blk) - wstart
            base = t - wstart
            if wstart + winlen > n and t >= n:
                break

            # ---------- encode coding forward ----------
            inp = np.zeros((len(rows), winlen + 1), dtype=np.int64)
            inp[:, 0] = BOS_PAD
            for k, r in enumerate(rows):
                lo = r * seglen
                inp[k, 1:] = padded_enc[lo + wstart: lo + t + blk]
            inp_t = torch.from_numpy(inp).to(device)
            with torch.no_grad():
                enc_logits = enc_m(inp_t)

            # ---------- decode byte-by-byte ----------
            dec_coding_logits = {}
            for j in range(blk):
                pos = t + j
                plen = pos - wstart
                dinp = np.zeros((len(rows), winlen + 1), dtype=np.int64)
                dinp[:, 0] = BOS_PAD
                if plen:
                    for k, r in enumerate(rows):
                        lo = r * seglen
                        dinp[k, 1:plen + 1] = padded_dec[lo + wstart: lo + pos]
                dinp_t = torch.from_numpy(dinp).to(device)
                with torch.no_grad():
                    dlg = dec_m(dinp_t)[:, base + j, :]
                # bitwise compare vs encode logits at this position
                for k, r in enumerate(rows):
                    el = enc_logits[k, base + j, :]
                    dl = dlg[k]
                    if bits(el) != bits(dl):
                        d = (el.float().cpu() - dl.float().cpu()).abs()
                        print(f"LOGITS DIVERGE at pos {pos} (t={t} j={j} row={r}): "
                              f"maxdiff {d.max().item():.3e} ndiff {(d>0).sum().item()}/256")
                        print(f"  weights same before this chunk? checked below")
                        sys.exit(1)
                tb_all = make_tables(dlg[:, None, :])
                for k, r in enumerate(rows):
                    lo = r * seglen
                    # decode using the table; compare with true byte
                    sym = int(np.argmax(np.array(tb_all[k, 0]) > 0))  # placeholder; real decode needs stream
                    # instead of really arithmetic-decoding, copy the true byte
                    # ONLY if the table matches the encoder table; we test table equality
                    etb = make_tables(enc_logits[k:k+1, base+j:base+j+1, :])[0, 0]
                    if not np.array_equal(etb, tb_all[k, 0]):
                        print(f"TABLE DIVERGE at pos {pos} row {r} despite equal logits?!")
                        sys.exit(1)
                    padded_dec[lo + pos] = padded_enc[lo + pos]  # pretend decode correct

            # ---------- training both sides ----------
            tgt = np.empty((len(rows), winlen), dtype=np.int64)
            einp = np.zeros((len(rows), winlen + 1), dtype=np.int64)
            einp[:, 0] = BOS_PAD
            for k, r in enumerate(rows):
                lo = r * seglen
                einp[k, 1:] = padded_enc[lo + wstart: lo + t + blk]
                tgt[k] = padded_enc[lo + wstart: lo + t + blk]
            einp_t = torch.from_numpy(einp).to(device)
            tgt_t = torch.from_numpy(tgt).to(device)
            # decoder training input built from its own padded_dec
            dinp2 = np.zeros((len(rows), winlen + 1), dtype=np.int64)
            dinp2[:, 0] = BOS_PAD
            dtgt = np.empty((len(rows), winlen), dtype=np.int64)
            for k, r in enumerate(rows):
                lo = r * seglen
                dinp2[k, 1:] = padded_dec[lo + wstart: lo + t + blk]
                dtgt[k] = padded_dec[lo + wstart: lo + t + blk]
            if not np.array_equal(einp, dinp2) or not np.array_equal(tgt, dtgt):
                print(f"TRAIN INPUT DIVERGE at t={t}")
                sys.exit(1)
            for si in range(steps):
                elog = enc_m(einp_t)
                loss_e = F.cross_entropy(elog[:, :winlen].reshape(-1, 256).float(), tgt_t.reshape(-1))
                enc_opt.zero_grad(set_to_none=True)
                loss_e.backward()
                torch.nn.utils.clip_grad_norm_(enc_m.parameters(), 1.0)
                enc_opt.step()

                dlog = dec_m(einp_t)
                loss_d = F.cross_entropy(dlog[:, :winlen].reshape(-1, 256).float(), tgt_t.reshape(-1))
                dec_opt.zero_grad(set_to_none=True)
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(dec_m.parameters(), 1.0)
                dec_opt.step()

                if bits(elog) != bits(dlog):
                    print(f"TRAIN-FORWARD LOGITS DIVERGE at t={t} step={si}")
                    sys.exit(1)
                if wbits(enc_m) != wbits(dec_m):
                    print(f"WEIGHTS DIVERGE after training step at t={t} step={si}")
                    sys.exit(1)
            print(f"chunk t={t}: OK (logits+tables+weights bitwise equal)", flush=True)
    print("NO DIVERGENCE: encode/decode bitwise consistent throughout")

main()
