"""Compatibility wrapper for the incremental encode/decode divergence probe.

The historical probe_ab compared the old non-KV encode path with byte-at-a-time
decode.  The integrated codec intentionally uses the same KV-cached operation
sequence on both sides, so probe_incremental is now the meaningful bitwise
probe.  This wrapper preserves the first three probe_ab arguments
(device, nbytes, batch) and uses the probe_incremental defaults for the rest.
"""

import sys

from probe_incremental import main as probe_incremental_main


def main():
    argv = ["probe_incremental.py"]
    if len(sys.argv) > 1:
        argv.append(sys.argv[1])  # device
    if len(sys.argv) > 2:
        argv.append(sys.argv[2])  # nbytes
    if len(sys.argv) > 3:
        argv.append(sys.argv[3])  # batch
    # Keep the legacy three-argument invocation inexpensive: use a
    # small two-layer/d64 probe model unless the caller invokes
    # probe_incremental.py directly with explicit architecture arguments.
    argv += ["1", "64", "64", "256", "2", "64", "2"]
    sys.argv = argv
    probe_incremental_main()


if __name__ == "__main__":
    main()
