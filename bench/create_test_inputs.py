#!/usr/bin/env python3

import argparse
import random
from pathlib import Path

MIB = 1024 * 1024


def repeated_bytes(seed, size):
    unit = seed.encode("utf-8") + b"\n"
    return (unit * (size // len(unit) + 1))[:size]


def write_input(root, name, data, force):
    path = root / name
    if path.exists() and not force:
        print(f"kept existing {path}")
        return False
    path.write_bytes(data)
    print(f"wrote {path}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Create deterministic pipr integration test inputs.")
    parser.add_argument("output_dir", nargs="?", default="/tmp/pipr2/inputs")
    parser.add_argument("--force", action="store_true", help="replace existing inputs")
    args = parser.parse_args()

    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)

    inputs = {
        "enwik1m.bin": repeated_bytes(
            "<page><title>pipr integration article</title><text>lossless compression test data</text></page>",
            MIB,
        ),
        "lean1m.bin": repeated_bytes(
            "The quick brown fox jumps over the lazy dog while archiving source trees and plain text.",
            MIB,
        ),
        "mozilla1m.bin": repeated_bytes("\x00\x01\x02\x03binary-archive-record\x7f", MIB),
        "xray1m.bin": bytes((i * i + 17 * i) % 251 for i in range(MIB)),
        "zeros1m.bin": bytes(MIB),
        "random64k.bin": random.Random(911).randbytes(65536),
    }

    created = 0
    for name, data in inputs.items():
        created += write_input(root, name, data, args.force)
    print(f"ready {len(inputs)} inputs in {root}; wrote {created}")


if __name__ == "__main__":
    main()
