#!/usr/bin/env python3
"""Interleaved user-time benchmark for fixeddirect 1 MiB encodes.

Usage: bench_micro.py BIN [BIN...] [--reps N]
Each round runs every binary once in round-robin order and records child user
time.  This makes before/after comparisons robust to slow machine-wide drift.
"""
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parent
inp = root / "one_mib.bin"
out = root / ".bench-out.pz"

def run_one(binary: str) -> float:
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime
    with open(os.devnull, "wb") as devnull:
        subprocess.run([binary, "c", str(inp), "/dev/null"], stdout=devnull, stderr=devnull, check=True)
    after = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime
    return after - before

def sha(binary: str) -> str:
    subprocess.run([binary, "c", str(inp), str(out)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    import hashlib
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    try:
        out.unlink()
    except FileNotFoundError:
        pass
    return h

def main() -> int:
    args = sys.argv[1:]
    reps = 5
    if "--reps" in args:
        i = args.index("--reps")
        reps = int(args[i + 1])
        del args[i:i+2]
    bins = args or [str(root / "rustmixer/target/release/pipr")]
    results = {b: [] for b in bins}
    # Warm all binaries once outside measurement.
    for b in bins:
        run_one(b)
    for _ in range(reps):
        for b in bins:
            results[b].append(run_one(b))
    print("binary\tmin\tmedian\tmean\tall_user_seconds")
    for b in bins:
        xs = sorted(results[b])
        med = xs[len(xs)//2] if len(xs)%2 else (xs[len(xs)//2-1]+xs[len(xs)//2])/2
        mean = sum(xs)/len(xs)
        print(f"{b}\t{min(xs):.4f}\t{med:.4f}\t{mean:.4f}\t{','.join(f'{x:.4f}' for x in results[b])}")
    for b in bins:
        print(f"sha256({b})={sha(b)}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
