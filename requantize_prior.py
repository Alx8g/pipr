"""Requantize an exact fp32 nzip prior artifact into a smaller transmission format."""

import argparse

import torch

from model import ByteTransformer
from weightio import load_prior, save_prior, snapshot_state, describe_prior


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inp", help="exact fp32 artifact (or any artifact with final weights)")
    p.add_argument("out")
    p.add_argument("--mode", required=True, choices=["fp32", "fp16", "int8", "int4", "int3", "int2", "int5", "int6", "int7", "delta8", "delta4", "delta3", "delta2", "delta5", "delta6", "delta7", "delta16", "mix43", "mix42", "mix32", "mix82", "mixf2", "dmix43", "dmix53", "dmix54", "dmix64"])
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--dmodel", type=int, default=256)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ctx", type=int, default=256)
    p.add_argument("--block", type=int, default=256)
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    maxlen = args.ctx + args.block + 2
    init_model = ByteTransformer(256, args.layers, args.dmodel, args.heads, ctx_len=maxlen)
    initial = snapshot_state(init_model)
    payload = load_prior(init_model, args.inp)  # init_model now final trained weights
    meta = payload.get("meta", {})
    size, err = save_prior(init_model, args.out, mode=args.mode, initial_state=initial, meta=meta)
    print(describe_prior(args.out))
    print(f"max reconstruction error versus final weights used for saving: {err:.6g}; bytes={size}")


if __name__ == "__main__":
    main()
