"""ctypes bridge to the bit-compatible Rust hybrid mixer.

The Rust objects implement exactly the same streaming ``Mixer(external=True)``
state machine as matcher.py.  Batching is only over independent rows at one
position; no cross-row state is shared.  All arrays are row-major contiguous
and the arithmetic coder remains in Python, preserving the codec's existing
position-major integer operation order.
"""

import ctypes
import os
import subprocess
import sys

import numpy as np


_HERE = os.path.dirname(os.path.abspath(__file__))


def _library_path():
    for name in ("libpipr.dylib", "libpipr.so", "pipr.dll"):
        path = os.path.join(_HERE, "rustmixer", "target", "release", name)
        if os.path.exists(path):
            return path
    return None


def build_rust_mixer(verbose=True):
    """Build the Rust mixer library if needed and return its path."""
    path = _library_path()
    if path is not None:
        return path
    cmd = ["cargo", "build", "--release"]
    cwd = os.path.join(_HERE, "rustmixer")
    if verbose:
        print("building bit-compatible Rust mixer library...", file=sys.stderr)
    subprocess.run(cmd, cwd=cwd, check=True)
    path = _library_path()
    if path is None:
        raise RuntimeError("cargo build completed but libpipr was not produced")
    return path


class RustMixerBatch:
    """Row-batched FFI owner for independent ``Mixer(external=True)`` streams."""

    def __init__(self, rows):
        rows = int(rows)
        if rows < 1:
            raise ValueError("rows must be positive")
        self.rows = rows
        path = build_rust_mixer()
        self._lib = ctypes.CDLL(path)
        lib = self._lib
        lib.pipr_hyb_mixer_new.argtypes = [ctypes.c_size_t]
        lib.pipr_hyb_mixer_new.restype = ctypes.c_void_p
        lib.pipr_hyb_mixer_free.argtypes = [ctypes.c_void_p]
        lib.pipr_hyb_mixer_free.restype = None
        lib.pipr_hyb_mixer_tables_update_external.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_uint32,
        ]
        lib.pipr_hyb_mixer_tables_update_external.restype = ctypes.c_int
        lib.pipr_hyb_mixer_tables_external.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_uint32,
        ]
        lib.pipr_hyb_mixer_tables_external.restype = ctypes.c_int
        lib.pipr_hyb_mixer_update.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.pipr_hyb_mixer_update.restype = ctypes.c_int

        self._handle = lib.pipr_hyb_mixer_new(rows)
        if not self._handle:
            raise MemoryError("Rust hybrid mixer allocation failed")
        self._externals = np.empty((rows, 256), dtype=np.float64)
        self._tables_u32 = np.empty((rows, 256), dtype=np.uint32)
        # codec.py converts entries with int(...), so uint32 values are exact;
        # no per-position dtype conversion copy is needed.
        self._tables = self._tables_u32
        self._symbols = np.empty(rows, dtype=np.uint8)

    def close(self):
        handle = getattr(self, "_handle", 0)
        if handle:
            self._lib.pipr_hyb_mixer_free(handle)
            self._handle = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def tables_update(self, externals, symbols, total):
        """Return cumulative tables and reveal one known byte per row.

        ``externals`` must be row-major float64 ``[rows,256]``.  ``symbols`` may
        be bytes-like or a uint8 array of length ``rows``.  The returned int64
        view is reused by the next call.
        """
        ext = np.asarray(externals)
        if ext.dtype != np.float64 or ext.shape != (self.rows, 256):
            raise ValueError("externals must have dtype float64 and shape (rows,256)")
        if not ext.flags.c_contiguous:
            ext = np.ascontiguousarray(ext)
        if isinstance(symbols, np.ndarray):
            if symbols.dtype != np.uint8 or symbols.shape != (self.rows,):
                raise ValueError("symbols array must have dtype uint8 and shape (rows,)")
            if not symbols.flags.c_contiguous:
                symbols = np.ascontiguousarray(symbols)
            sym = symbols
        else:
            if len(symbols) != self.rows:
                raise ValueError("symbols must have length rows")
            self._symbols[:] = list(symbols)
            sym = self._symbols
        rc = self._lib.pipr_hyb_mixer_tables_update_external(
            self._handle,
            ext.ctypes.data,
            sym.ctypes.data,
            self._tables_u32.ctypes.data,
            self.rows,
            int(total),
        )
        if rc:
            raise RuntimeError(f"Rust mixer tables_update failed with status {rc}")
        return self._tables

    def tables(self, externals, total):
        """Return cumulative tables for one position without revealing bytes."""
        ext = np.asarray(externals)
        if ext.dtype != np.float64 or ext.shape != (self.rows, 256):
            raise ValueError("externals must have dtype float64 and shape (rows,256)")
        if not ext.flags.c_contiguous:
            ext = np.ascontiguousarray(ext)
        rc = self._lib.pipr_hyb_mixer_tables_external(
            self._handle,
            ext.ctypes.data,
            self._tables_u32.ctypes.data,
            self.rows,
            int(total),
        )
        if rc:
            raise RuntimeError(f"Rust mixer table evaluation failed with status {rc}")
        return self._tables

    def update(self, symbols):
        """Reveal one byte per row after :meth:`tables`."""
        if isinstance(symbols, np.ndarray):
            if symbols.dtype != np.uint8 or symbols.shape != (self.rows,):
                raise ValueError("symbols array must have dtype uint8 and shape (rows,)")
            sym = symbols if symbols.flags.c_contiguous else np.ascontiguousarray(symbols)
        else:
            if len(symbols) != self.rows:
                raise ValueError("symbols must have length rows")
            self._symbols[:] = list(symbols)
            sym = self._symbols
        rc = self._lib.pipr_hyb_mixer_update(self._handle, sym.ctypes.data, self.rows)
        if rc:
            raise RuntimeError(f"Rust mixer update failed with status {rc}")


def rust_mixer_available():
    try:
        build_rust_mixer(verbose=False)
        return True
    except Exception:
        return False
