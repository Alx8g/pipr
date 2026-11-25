"""Backward-compatible entry point for the unified pipr codec.

All compression/decompression logic lives in pipr.py.  Invoking nzip.py keeps
the original positional CLI shape and defaults to pipr's pure-neural online
mode (``--codec neural``).
"""

from pipr import main


if __name__ == "__main__":
    main()
