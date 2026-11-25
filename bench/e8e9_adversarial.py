#!/usr/bin/env python3
"""Adversarial E8E9 transform/container roundtrip suite.

The suite exercises the real CLI in two ways:

* natural default try-both encodes, including a repetitive x86-call fixture that
  must naturally select chained byte16 bit 0x04;
* forced inverse carriers for every fixture, constructed by externally applying
  the forward transform, compressing those bytes with --no-preproc, and then
  setting the self-describing chained E8E9 selection bit.

Fixtures deliberately include incomplete tails, opcodes exactly at/past the end
boundary, nested/overlapping candidates, wrapping rel32 values, opcode-biased
random binary, text, and repetitive contiguous CALL rel32 code.  The suite is
sequential by design for the shared measurement machine.
"""

import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

E8 = 0xE8
E9 = 0xE9


def scan_positions(data):
    """Reference scan-position count using the documented skip-five rule."""
    positions = []
    pos = 0
    while pos + 5 <= len(data):
        if data[pos] in (E8, E9):
            positions.append(pos)
            pos += 5
        else:
            pos += 1
    return positions


def call_stream(length, target):
    """Contiguous E8 rel32 instructions whose absolute target is fixed."""
    out = bytearray()
    while len(out) + 5 <= length:
        pos = len(out)
        rel = (target - (pos + 5)) & 0xFFFFFFFF
        out.append(E8)
        out += rel.to_bytes(4, "little")
    while len(out) < length:
        out.append(0x90)
    return bytes(out)


def fixture_bytes():
    rng = random.Random(89079)
    opcode_random = bytearray()
    for i in range(4096):
        r = rng.randrange(11)
        if r == 0:
            opcode_random.append(E8)
        elif r == 1:
            opcode_random.append(E9)
        elif r == 2:
            opcode_random.append((i * 37 + 255) & 0xFF)
        else:
            opcode_random.append(rng.randrange(256))

    wrapping = bytearray(b"head")
    for rel in (0xFFFFFFFF, 0xFFFFFFFE, 0x80000000, 0x7FFFFFFF, 0, 1):
        wrapping.append(E8)
        wrapping += rel.to_bytes(4, "little")
        wrapping.append(0x90)
        wrapping.append(E9)
        wrapping += rel.to_bytes(4, "little")
        wrapping += b"tail"

    ascii_line = (
        b"theorem very_long_identifier_alpha veryLongIdentifierBeta "
        b"gamma_distribution_proof very_long_identifier_alpha "
        b"veryLongIdentifierBeta gamma_distribution_proof := by\n"
    )

    return {
        "empty": b"",
        "one_e8": bytes([E8]),
        "incomplete_tail4": bytes([E8, 1, 2, 3]),
        "exact_end_candidate": bytes([0x90, E8, 1, 0, 0, 0]),
        "overlap_dense": bytes(
            [E8, E8, 0, 0, 0, E9, 1, 0, 0, 0, 0x90, E8, E9, E8, E9, E8, 0xFF]
        ),
        "wrapping_offsets": bytes(wrapping),
        "opcode_random": bytes(opcode_random),
        "all_bytes": bytes(range(256)) * 8,
        "ascii_repetitive": ascii_line * 120,
        "x86_calls": call_stream(16_384, 8_192),
    }


def run_logged(cmd, log_path, expect=0):
    with log_path.open("w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
    if expect is not None and proc.returncode != expect:
        raise RuntimeError(
            f"command rc {proc.returncode}, expected {expect}: {' '.join(map(str, cmd))}; see {log_path}"
        )
    return proc.returncode


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def chained_byte(header):
    return header[16] if len(header) > 16 and (header[10] & 0x80) else 0


def selection_name(header):
    byte10 = header[10]
    chain = chained_byte(header)
    pp41 = bool(byte10 & 0x08)
    e8e9 = bool(chain & 0x04)
    if pp41 and e8e9:
        return "conflict"
    if pp41:
        return "pp41"
    if e8e9:
        return "e8e9"
    return "raw"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipr", required=True, type=Path, help="release pipr binary")
    parser.add_argument(
        "--e8e9-transform",
        type=Path,
        default=None,
        help="e8e9_transform utility (default: sibling of --pipr)",
    )
    parser.add_argument("--workdir", required=True, type=Path, help="artifact directory")
    args = parser.parse_args()

    pipr = args.pipr.resolve()
    transform = (args.e8e9_transform or pipr.with_name("e8e9_transform")).resolve()
    if not pipr.is_file():
        raise SystemExit(f"missing pipr binary: {pipr}")
    if not transform.is_file():
        raise SystemExit(f"missing e8e9_transform binary: {transform}")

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

        # The utility-level inverse is cheap exactness validation independent
        # of arithmetic coding and container parsing.
        direct = adv / f"{name}.e8e9"
        direct_round = adv / f"{name}.e8e9.round"
        run_logged([transform, "forward", source, direct], adv / f"{name}.fwd.log")
        run_logged([transform, "inverse", direct, direct_round], adv / f"{name}.inv.log")
        if direct_round.read_bytes() != data:
            raise RuntimeError(f"{name}: direct transform inverse mismatch")

        run_logged([pipr, "c", source, compressed], adv / f"{name}.enc.log")
        run_logged([pipr, "d", compressed, output], adv / f"{name}.dec.log")
        header = compressed.read_bytes()[:17]
        if len(header) < 16 or header[:4] != b"PIPR" or header[4] != 5:
            raise RuntimeError(f"{name}: expected a version-5 registry container, header {header.hex()}")
        byte10 = header[10]
        row = {
            "case": name,
            "input_bytes": len(data),
            "scan_hits": len(scan_positions(data)),
            "container_bytes": compressed.stat().st_size,
            "sha256": sha256(compressed),
            "byte10": f"0x{byte10:02x}",
            "selection": selection_name(header),
            "roundtrip": output.read_bytes() == data,
        }
        if not row["roundtrip"]:
            raise RuntimeError(f"{name}: default roundtrip mismatch")
        rows.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)

    by_case = {row["case"]: row for row in rows}
    if by_case["x86_calls"]["selection"] != "e8e9":
        raise RuntimeError("x86_calls: expected natural E8E9 try-both selection")
    if by_case["ascii_repetitive"]["selection"] != "pp41":
        raise RuntimeError("ascii_repetitive: expected incumbent PP41 selection in text domain")

    calls_pz = adv / "x86_calls.pz"
    calls_repeat = adv / "x86_calls_repeat.pz"
    run_logged([pipr, "c", adv / "x86_calls.bin", calls_repeat], adv / "x86_calls_repeat.enc.log")
    determinism = calls_pz.read_bytes() == calls_repeat.read_bytes()
    determinism_row = {
        "case": "determinism",
        "identical": determinism,
        "selection": selection_name(calls_repeat.read_bytes()[:17]),
    }
    rows.append(determinism_row)
    print(json.dumps(determinism_row, sort_keys=True), flush=True)
    if not determinism:
        raise RuntimeError("independent-process repeat encode differed")

    forced_rows = []
    for name, data in fixtures.items():
        source = forced / f"{name}.bin"
        transformed = forced / f"{name}.e8e9input"
        carrier = forced / f"{name}.rawcarrier.pz"
        forced_pz = forced / f"{name}.forced.pz"
        output = forced / f"{name}.out"
        source.write_bytes(data)
        for path in (transformed, carrier, forced_pz, output):
            path.unlink(missing_ok=True)
        run_logged([transform, "forward", source, transformed], forced / f"{name}.forward.log")
        if len(transformed.read_bytes()) != len(data):
            raise RuntimeError(f"{name}: E8E9 changed the plaintext length")
        run_logged(
            [pipr, "c", "--no-preproc", transformed, carrier],
            forced / f"{name}.carrier.enc.log",
        )
        mutated = bytearray(carrier.read_bytes())
        if len(mutated) < 16 or mutated[:4] != b"PIPR" or mutated[4] != 5:
            raise RuntimeError(f"{name}: raw carrier is not a version-5 registry container")
        if mutated[10] & 0x08:
            raise RuntimeError(f"{name}: raw carrier unexpectedly already has the PP41 bit")
        if len(mutated) < 17 or not (mutated[10] & 0x80):
            raise RuntimeError(f"{name}: raw carrier lacks the canonical chained byte")
        if mutated[16] & 0x04:
            raise RuntimeError(f"{name}: raw carrier unexpectedly already has the E8E9 bit")
        mutated[16] |= 0x04
        forced_pz.write_bytes(mutated)
        run_logged([pipr, "d", forced_pz, output], forced / f"{name}.forced.dec.log")
        ok = output.read_bytes() == data
        row = {
            "case": name,
            "input_bytes": len(data),
            "byte10": f"0x{mutated[10]:02x}",
            "byte16": f"0x{mutated[16]:02x}",
            "forced_inverse": ok,
        }
        if not ok:
            raise RuntimeError(f"{name}: forced E8E9 inverse mismatch")
        forced_rows.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)

    # Conflicting preprocessing selection metadata must fail loudly before an
    # output file is created.  Use one valid carrier and set both bits.
    conflict_src = forced / "overlap_dense.rawcarrier.pz"
    conflict = forced / "overlap_dense.conflict.pz"
    conflict_out = forced / "overlap_dense.conflict.out"
    conflict_out.unlink(missing_ok=True)
    mutated = bytearray(conflict_src.read_bytes())
    mutated[10] |= 0x08
    mutated[16] |= 0x04
    conflict.write_bytes(mutated)
    rc = run_logged(
        [pipr, "d", conflict, conflict_out],
        forced / "overlap_dense.conflict.dec.log",
        expect=None,
    )
    conflict_rejected = rc != 0 and not conflict_out.exists()
    conflict_row = {"case": "conflicting_selection_bits", "rejected_no_output": conflict_rejected}
    print(json.dumps(conflict_row, sort_keys=True), flush=True)
    if not conflict_rejected:
        raise RuntimeError("conflicting PP41 byte10 + E8E9 chained bits did not reject cleanly")

    results = work / "e8e9_adversarial_results.jsonl"
    with results.open("w") as out:
        for row in rows:
            out.write(json.dumps({**row, "suite": "default"}, sort_keys=True) + "\n")
        for row in forced_rows:
            out.write(json.dumps({**row, "suite": "forced_inverse"}, sort_keys=True) + "\n")
        out.write(json.dumps({**conflict_row, "suite": "malformed_metadata"}, sort_keys=True) + "\n")
    print(
        f"E8E9_ADVERSARIAL_OK cases={len(fixtures)} forced={len(forced_rows)} determinism=true results={results}",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # keep shell logs concise and machine-parseable
        print(f"E8E9_ADVERSARIAL_FAIL {exc}", file=sys.stderr)
        raise SystemExit(1)
