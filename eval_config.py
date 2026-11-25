"""Repeatable compression evaluation harness for nzip experiments.

Compresses the first N corpus bytes with a specified configuration, records stream
size, honest prior-artifact bytes, bits/byte, wall time, and optionally verifies a
full decode/cmp roundtrip.  Appends JSONL records to bench/evals.jsonl.
"""

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(ROOT, "venv", "bin", "python")
CORPUS = os.path.join(ROOT, "data", "ns_corpus.bin")
OUTJSONL = os.path.join(ROOT, "bench", "evals.jsonl")


def run_one(args, nbytes, tag):
    enc = f"/tmp/exp_eval_{tag}_{nbytes}.nz"
    dec = f"/tmp/exp_eval_{tag}_{nbytes}.out"
    log = f"/tmp/exp_eval_{tag}_{nbytes}.log"
    cmd = [
        PY, os.path.join(ROOT, "nzip.py"), "c", CORPUS, enc,
        "--device", args.device,
        "--layers", str(args.layers), "--dmodel", str(args.dmodel), "--heads", str(args.heads),
        "--ctx", str(args.ctx), "--block", str(args.block), "--batch", str(args.batch),
        "--seglen", str(args.seglen), "--lr", str(args.lr), "--steps", str(args.steps),
        "--beta1", str(args.beta1), "--beta2", str(args.beta2),
        "--eps", str(args.eps), "--weight-decay", str(args.weight_decay),
        "--seed", str(args.seed), "--max-bytes", str(nbytes),
    ]
    if args.lr_decay:
        cmd += ["--lr-decay"]
    if args.prior:
        cmd += ["--prior", args.prior]
    t0 = time.time()
    with open(log, "w") as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode
    enc_time = time.time() - t0
    if rc != 0:
        raise RuntimeError(f"encode failed rc={rc}; see {log}")
    stream = os.path.getsize(enc)
    weights = os.path.getsize(args.prior) if args.prior else 0
    result = {
        "name": args.name,
        "tag": tag,
        "bytes": nbytes,
        "stream_bytes": stream,
        "weights_bytes": weights,
        "total_bytes": stream + weights,
        "bits_per_byte_stream": 8.0 * stream / nbytes,
        "bits_per_byte_total_slice": 8.0 * (stream + weights) / nbytes,
        "encode_wall_sec": enc_time,
        "encode_bytes_per_sec": nbytes / enc_time,
        "config": {
            "layers": args.layers, "dmodel": args.dmodel, "heads": args.heads,
            "ctx": args.ctx, "block": args.block, "batch": args.batch,
            "seglen": args.seglen, "lr": args.lr, "steps": args.steps,
            "beta1": args.beta1, "beta2": args.beta2, "eps": args.eps,
            "weight_decay": args.weight_decay, "lr_decay": args.lr_decay,
            "seed": args.seed, "prior": args.prior or None,
        },
        "log": log,
    }
    if args.decode:
        cmd = [
            PY, os.path.join(ROOT, "nzip.py"), "d", enc, dec,
            "--device", args.device,
            "--layers", str(args.layers), "--dmodel", str(args.dmodel), "--heads", str(args.heads),
            "--ctx", str(args.ctx), "--block", str(args.block), "--batch", str(args.batch),
            "--seglen", str(args.seglen), "--lr", str(args.lr), "--steps", str(args.steps),
            "--beta1", str(args.beta1), "--beta2", str(args.beta2),
            "--eps", str(args.eps), "--weight-decay", str(args.weight_decay),
            "--seed", str(args.seed),
        ]
        if args.lr_decay:
            cmd += ["--lr-decay"]
        if args.prior:
            cmd += ["--prior", args.prior]
        t0 = time.time()
        with open(log + ".dec", "w") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode
        dec_time = time.time() - t0
        if rc != 0:
            raise RuntimeError(f"decode failed rc={rc}; see {log}.dec")
        with open(CORPUS, "rb") as f:
            truth = f.read(nbytes)
        with open(dec, "rb") as f:
            got = f.read()
        result["decode_wall_sec"] = dec_time
        result["decode_bytes_per_sec"] = nbytes / dec_time
        result["roundtrip_ok"] = (got == truth)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--bytes", type=int, default=524288)
    p.add_argument("--half-marginal", action="store_true", help="also compress N/2 and report marginal latter-half bits/byte")
    p.add_argument("--decode", action="store_true")
    p.add_argument("--device", default="mps" if torch_device_available() else "cpu")
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--dmodel", type=int, default=256)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ctx", type=int, default=256)
    p.add_argument("--block", type=int, default=256)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seglen", type=int, default=65536)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.999)
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--lr-decay", action="store_true")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--prior", default="")
    args = p.parse_args()

    tag = f"{args.name}_{int(time.time())}"
    results = [run_one(args, args.bytes, tag)]
    if args.half_marginal and args.bytes >= 2:
        half = run_one(args, args.bytes // 2, tag)
        full = results[0]
        marginal_stream = full["stream_bytes"] - half["stream_bytes"]
        full["marginal_latter_half_stream_bits_per_byte"] = 8.0 * marginal_stream / (args.bytes - args.bytes // 2)
        results.append(half)
    for r in results:
        with open(OUTJSONL, "a") as f:
            f.write(json.dumps(r, sort_keys=True) + "\n")
        print(json.dumps(r, indent=2, sort_keys=True), flush=True)


def torch_device_available():
    try:
        import torch
        return torch.backends.mps.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    main()
