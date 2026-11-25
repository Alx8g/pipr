#!/usr/bin/env python3
"""Measure E8E9 transform value across substrate generations.

This probe uses the actual grand-v2 control binary, not a feature-disable
approximation, to compare raw versus externally E8E9-transformed inputs under
(a) the legacy final-merge model and (b) the grand-v2 copy substrate.  The
modern grand-v9/e8e9 candidate values come from the integrated try-both log in
the main binary benchmark; this script's JSONL is designed to join with them.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def run_logged(cmd, log_path):
    with log_path.open("w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(map(str, cmd))}; see {log_path}")


def payload_from_log(log_path, compressed):
    text = log_path.read_text()
    m = re.search(r"\bpayload=(\d+)", text)
    if m:
        return int(m.group(1))
    # All self-describing containers in this family have a 16-byte header.
    return compressed.stat().st_size - 16


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipr-v2", required=True, type=Path)
    parser.add_argument("--e8e9-transform", required=True, type=Path)
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()

    v2 = args.pipr_v2.resolve()
    transform = args.e8e9_transform.resolve()
    work = args.workdir.resolve()
    logs = work / "logs"
    outdir = work / "out"
    work.mkdir(parents=True, exist_ok=True)
    logs.mkdir(exist_ok=True)
    outdir.mkdir(exist_ok=True)
    rows = []
    for source in args.inputs:
        source = source.resolve()
        name = source.name.replace(".", "_")
        transformed = outdir / f"{name}.e8e9input"
        run_logged([transform, "forward", source, transformed], logs / f"{name}.transform.log")
        row = {"input": source.name, "input_bytes": source.stat().st_size}
        for mode, extra in (("legacy", ["--legacy"]), ("grandv2", [])):
            for form, inp in (("raw", source), ("e8e9", transformed)):
                out = outdir / f"{name}.{mode}.{form}.pz"
                log = logs / f"{name}.{mode}.{form}.log"
                out.unlink(missing_ok=True)
                run_logged([v2, "c", *extra, inp, out], log)
                row[f"{mode}_{form}_payload"] = payload_from_log(log, out)
                row[f"{mode}_{form}_compressed"] = out.stat().st_size
            row[f"{mode}_e8e9_delta"] = row[f"{mode}_e8e9_payload"] - row[f"{mode}_raw_payload"]
        rows.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
    results = work / "e8e9_erosion_results.jsonl"
    with results.open("w") as out:
        for row in rows:
            out.write(json.dumps(row, sort_keys=True) + "\n")
    print(f"E8E9_EROSION_PROBE_OK rows={len(rows)} results={results}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"E8E9_EROSION_PROBE_FAIL {exc}", file=sys.stderr)
        raise SystemExit(1)
