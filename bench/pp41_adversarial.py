#!/usr/bin/env python3
"""Adversarial PP41 container roundtrip suite.

This is the grand-v9 port of the p64 validation gauntlet.  It exercises both
natural try-both outcomes and forced PP41 inverse paths on inputs chosen to be
hostile to identifier preprocessing: empty/one-byte inputs, control bytes,
every byte value, non-UTF-8 bytes, deterministic random binary, and repetitive
ASCII/Unicode identifier text.

The suite is intentionally sequential: compression benchmarks on the shared
measurement machine must not run concurrently with one another.
"""

import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path


def fixture_bytes():
    control_block = bytes(range(32)) + b"alpha alpha beta beta\n"
    unicode_line = "ℝ ττ μν alpha_long_identifier beta_long_identifier\n".encode()
    ascii_line = (
        b"theorem very_long_identifier_alpha veryLongIdentifierBeta "
        b"gamma_distribution_proof very_long_identifier_alpha "
        b"veryLongIdentifierBeta gamma_distribution_proof := by\n"
    )
    return {
        "empty": b"",
        "one_byte": b"x",
        "control_heavy": control_block * 100,
        "all_bytes": bytes(range(256)) * 18,
        "nonutf8": b"\xff\xfe\x00abc\xff\x80\x80" * 100,
        "binary_random": random.Random(641).randbytes(8192),
        "unicode_repetitive": unicode_line * 3000,
        "ascii_repetitive": ascii_line * 1500,
    }


def run_logged(cmd, log_path):
    with log_path.open("w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(map(str, cmd))}; see {log_path}")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def container_row(name, source, compressed, output, pp41_selected):
    return {
        "case": name,
        "input_bytes": source.stat().st_size,
        "container_bytes": compressed.stat().st_size,
        "sha256": sha256(compressed),
        "byte10": f"0x{compressed.read_bytes()[10]:02x}",
        "pp41_selected": pp41_selected,
        "roundtrip": source.read_bytes() == output.read_bytes(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipr", required=True, type=Path, help="release pipr binary")
    parser.add_argument(
        "--pp41-transform",
        type=Path,
        default=None,
        help="pp41_transform utility (default: sibling of --pipr)",
    )
    parser.add_argument("--workdir", required=True, type=Path, help="artifact directory")
    args = parser.parse_args()

    pipr = args.pipr.resolve()
    transform = (args.pp41_transform or pipr.with_name("pp41_transform")).resolve()
    if not pipr.is_file():
        raise SystemExit(f"missing pipr binary: {pipr}")
    if not transform.is_file():
        raise SystemExit(f"missing pp41_transform binary: {transform}")

    work = args.workdir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    adv = work / "adversarial"
    forced = work / "forced_inverse"
    adv.mkdir(exist_ok=True)
    forced.mkdir(exist_ok=True)

    fixtures = fixture_bytes()
    rows = []
    for name, data in fixtures.items():
        source = adv / f"{name}.bin"
        compressed = adv / f"{name}.pz"
        output = adv / f"{name}.out"
        source.write_bytes(data)
        for path in (compressed, output):
            path.unlink(missing_ok=True)
        run_logged([pipr, "c", source, compressed], adv / f"{name}.enc.log")
        run_logged([pipr, "d", compressed, output], adv / f"{name}.dec.log")
        header = compressed.read_bytes()[:16]
        if len(header) != 16 or header[:4] != b"PIPR" or header[4] != 5:
            raise RuntimeError(f"{name}: expected a version-5 registry container, header {header.hex()}")
        pp41_selected = bool(header[10] & 0x08)
        row = container_row(name, source, compressed, output, pp41_selected)
        if not row["roundtrip"]:
            raise RuntimeError(f"{name}: default roundtrip mismatch")
        rows.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)

    # Selection behavior is part of the regression contract at this scale:
    # binary/control inputs must fall back raw, while repetitive identifier
    # fixtures must exercise the PP41 inverse naturally.
    for name in ("empty", "one_byte", "control_heavy", "all_bytes", "nonutf8", "binary_random"):
        if any(row["case"] == name and row["pp41_selected"] for row in rows):
            raise RuntimeError(f"{name}: expected raw try-both selection")
    for name in ("unicode_repetitive", "ascii_repetitive"):
        if not any(row["case"] == name and row["pp41_selected"] for row in rows):
            raise RuntimeError(f"{name}: expected PP41 try-both selection")

    ascii_pz = adv / "ascii_repetitive.pz"
    ascii_repeat = adv / "ascii_repetitive_repeat.pz"
    run_logged([pipr, "c", adv / "ascii_repetitive.bin", ascii_repeat], adv / "ascii_repeat.enc.log")
    determinism = ascii_pz.read_bytes() == ascii_repeat.read_bytes()
    determinism_row = {
        "case": "determinism",
        "identical": determinism,
        "pp41_selected": bool(ascii_repeat.read_bytes()[10] & 0x08),
    }
    rows.append(determinism_row)
    print(json.dumps(determinism_row, sort_keys=True), flush=True)
    if not determinism:
        raise RuntimeError("independent-process repeat encode differed")

    forced_rows = []
    for name, data in fixtures.items():
        source = forced / f"{name}.bin"
        bundle = forced / f"{name}.pp41bundle"
        carrier = forced / f"{name}.rawcarrier.pz"
        forced_pz = forced / f"{name}.forced.pz"
        output = forced / f"{name}.out"
        source.write_bytes(data)
        for path in (bundle, carrier, forced_pz, output):
            path.unlink(missing_ok=True)
        run_logged([transform, "forward", source, bundle], forced / f"{name}.forward.log")
        # --no-preproc is essential here: the bundle itself must be carried as
        # plaintext in a normal container so that flipping the container bit
        # afterwards is a valid forced-inverse construction.
        run_logged([pipr, "c", "--no-preproc", bundle, carrier], forced / f"{name}.carrier.enc.log")
        mutated = bytearray(carrier.read_bytes())
        if len(mutated) < 16 or mutated[:4] != b"PIPR" or mutated[4] != 5:
            raise RuntimeError(f"{name}: raw carrier is not a version-5 registry container")
        if mutated[10] & 0x08:
            raise RuntimeError(f"{name}: raw carrier unexpectedly already has the PP41 bit")
        mutated[10] |= 0x08
        forced_pz.write_bytes(mutated)
        run_logged([pipr, "d", forced_pz, output], forced / f"{name}.forced.dec.log")
        ok = output.read_bytes() == data
        row = {
            "case": name,
            "input_bytes": len(data),
            "bundle_bytes": bundle.stat().st_size,
            "byte10": f"0x{mutated[10]:02x}",
            "forced_inverse": ok,
        }
        if not ok:
            raise RuntimeError(f"{name}: forced PP41 inverse mismatch")
        forced_rows.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)

    results = work / "pp41_adversarial_results.jsonl"
    with results.open("w") as out:
        for row in rows:
            out.write(json.dumps({**row, "suite": "default"}, sort_keys=True) + "\n")
        for row in forced_rows:
            out.write(json.dumps({**row, "suite": "forced_inverse"}, sort_keys=True) + "\n")
    print(
        f"PP41_ADVERSARIAL_OK cases={len(fixtures)} forced={len(forced_rows)} determinism=true results={results}",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # keep shell logs concise and machine-parseable
        print(f"PP41_ADVERSARIAL_FAIL {exc}", file=sys.stderr)
        raise SystemExit(1)
