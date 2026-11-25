"""Bitwise row-stability probe for frozen-hybrid independent-stream batching.

For width at least four, PyTorch CPU kernel blocking preserves each row's
floating-point reduction order in this model geometry.  This probe compares
full float64 external-probability tensors from grouped chunk batches with the
width-four per-chunk reference.  It is a regression check for the fast encoder;
end-to-end cmp verification remains the authoritative contract.
"""

from argparse import Namespace

import numpy as np
import torch

from model import ByteTransformer
from pipr import precompute_frozen_neural_group


def main():
    torch.manual_seed(1234)
    torch.set_num_threads(4)
    rng = np.random.default_rng(20260213)
    rows = list(range(4))
    block = 32
    nfull = 16
    seg = block * (nfull + 1)
    args = Namespace(block=block, ctx=block)
    padded = bytearray(rng.integers(0, 256, len(rows) * seg, dtype=np.uint8).tobytes())

    base = block  # ctx == block in the benchmark geometry
    chunks = [(c, block) for c in range(1, nfull + 1)]

    refs = []
    for chunk in chunks:
        # Reconstruct identical deterministic weights for every comparison.
        torch.manual_seed(1234)
        model = ByteTransformer(256, 4, 128, 4, ctx_len=block * 2 + 2).cpu().eval()
        ext = precompute_frozen_neural_group(
            model, padded, rows, seg, args, [chunk], base, block, "cpu")
        refs.append(ext[0].copy())

    ok = True
    for nchunks in (2, 4, 8, 16):
        torch.manual_seed(1234)
        model = ByteTransformer(256, 4, 128, 4, ctx_len=block * 2 + 2).cpu().eval()
        ext = precompute_frozen_neural_group(
            model, padded, rows, seg, args, chunks[:nchunks], base, block, "cpu")
        for ci in range(nchunks):
            same = ext[ci].tobytes() == refs[ci].tobytes()
            ok &= same
            if not same:
                print(f"width {4*nchunks} chunk {chunks[ci][0]} mismatch")
    print("PASS width row-stable" if ok else "FAIL width row-stable")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
