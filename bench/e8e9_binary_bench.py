#!/usr/bin/env python3
"""Sequential 1 MiB binary/control benchmark for the E8E9 try-both candidate.

For every input the harness performs one real default encode and one decode,
cmp-verifies the roundtrip, and records the three measured candidate payload
sizes printed by the integrated encoder.  It intentionally does not estimate or
reuse compressed sizes: raw, PP41, and E8E9 candidates are all real arithmetic
encodes by the binary under test.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

E8 = 0xE8
E9 = 0xE9


def scan_positions(data):
    positions = 0
    pos = 0
    while pos + 5 <= len(data):
        if data[pos] in (E8, E9):
            positions += 1
            pos += 5
        else:
            pos += 1
    return positions


def run_logged(cmd, log_path):
    started = time.time()
    with log_path.open("w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(map(str, cmd))}; see {log_path}")
    return time.time() - started


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fields(text):
    return dict(re.findall(r"\b([A-Za-z0-9_]+)=([^\s]+)", text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipr", required=True, type=Path)
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()

    pipr = args.pipr.resolve()
    if not pipr.is_file():
        raise SystemExit(f"missing pipr binary: {pipr}")
    work = args.workdir.resolve()
    logs = work / "logs"
    outdir = work / "out"
    work.mkdir(parents=True, exist_ok=True)
    logs.mkdir(exist_ok=True)
    outdir.mkdir(exist_ok=True)
    results_path = work / "e8e9_binary_results.jsonl"

    rows = []
    for source in args.inputs:
        source = source.resolve()
        name = source.name.replace(".", "_")
        compressed = outdir / f"{name}.pz"
        decoded = outdir / f"{name}.out"
        for path in (compressed, decoded):
            path.unlink(missing_ok=True)
        enc_log = logs / f"{name}.enc.log"
        dec_log = logs / f"{name}.dec.log"
        enc_wall = run_logged([pipr, "c", source, compressed], enc_log)
        dec_wall = run_logged([pipr, "d", compressed, decoded], dec_log)
        same = source.read_bytes() == decoded.read_bytes()
        enc_text = enc_log.read_text()
        dec_text = dec_log.read_text()
        enc = fields(enc_text)
        dec = fields(dec_text)
        header = compressed.read_bytes()[:17]
        byte10 = header[10] if len(header) >= 16 else None
        byte16 = header[16] if len(header) >= 17 and (byte10 or 0) & 0x80 else None
        data = source.read_bytes()
        row = {
            "input": source.name,
            "input_bytes": source.stat().st_size,
            "input_sha256": sha256(source),
            "scan_hits": scan_positions(data),
            "compressed_bytes": compressed.stat().st_size,
            "compressed_sha256": sha256(compressed),
            "byte10": f"0x{byte10:02x}" if byte10 is not None else None,
            "byte16": f"0x{byte16:02x}" if byte16 is not None else None,
            "selection": enc.get("preproc"),
            "payload": int(enc["payload"]),
            "raw_payload": int(enc["raw_payload"]),
            "pp41_bundle": int(enc["pp41_bundle"]),
            "pp41_payload": int(enc["pp41_payload"]),
            "e8e9_payload": int(enc["e8e9_payload"]),
            "encode_seconds_internal": float(enc["seconds"]),
            "encode_wall_seconds": enc_wall,
            "decode_seconds_internal": float(dec["seconds"]),
            "decode_wall_seconds": dec_wall,
            "roundtrip": same,
        }
        row["e8e9_delta_vs_raw"] = row["e8e9_payload"] - row["raw_payload"]
        row["pp41_delta_vs_raw"] = row["pp41_payload"] - row["raw_payload"]
        row["selected_delta_vs_raw"] = row["payload"] - row["raw_payload"]
        rows.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
        if not same:
            raise RuntimeError(f"{source}: roundtrip mismatch")

    with results_path.open("w") as out:
        for row in rows:
            out.write(json.dumps(row, sort_keys=True) + "\n")
    print(f"E8E9_BINARY_BENCH_OK rows={len(rows)} results={results_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"E8E9_BINARY_BENCH_FAIL {exc}", file=sys.stderr)
        raise SystemExit(1)
