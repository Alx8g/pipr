"""ctypes bridge to the fixed-point memory-diet mixer external-expert ABI."""

import ctypes
import os

import numpy as np

from rustbridge import build_rust_mixer


class RustFixedMixerBatch:
    """Row-batched fixed-point mixers with mandatory external byte experts."""

    def __init__(self, rows, zoo32=True):
        rows = int(rows)
        if rows < 1:
            raise ValueError("rows must be positive")
        self.rows = rows
        path = build_rust_mixer(verbose=False)
        self._lib = ctypes.CDLL(path)
        lib = self._lib
        lib.pipr_fixed_mixer_new.argtypes = [ctypes.c_size_t, ctypes.c_int]
        lib.pipr_fixed_mixer_new.restype = ctypes.c_void_p
        lib.pipr_fixed_mixer_free.argtypes = [ctypes.c_void_p]
        lib.pipr_fixed_mixer_free.restype = None
        lib.pipr_fixed_mixer_set_externals.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.pipr_fixed_mixer_set_externals.restype = ctypes.c_int
        lib.pipr_fixed_mixer_bit_probs.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.pipr_fixed_mixer_bit_probs.restype = ctypes.c_int
        lib.pipr_fixed_mixer_update_bits.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.pipr_fixed_mixer_update_bits.restype = ctypes.c_int
        self._handle = lib.pipr_fixed_mixer_new(rows, 1 if zoo32 else 0)
        if not self._handle:
            raise MemoryError("Rust fixed mixer allocation failed")
        self._p1 = np.empty(rows, dtype=np.int32)
        self._bits = np.empty(rows, dtype=np.uint8)

    def close(self):
        handle = getattr(self, "_handle", 0)
        if handle:
            self._lib.pipr_fixed_mixer_free(handle)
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

    def set_externals(self, externals):
        ext = np.asarray(externals)
        if ext.dtype != np.float64 or ext.shape != (self.rows, 256):
            raise ValueError("externals must have dtype float64 and shape (rows,256)")
        if not ext.flags.c_contiguous:
            ext = np.ascontiguousarray(ext)
        rc = self._lib.pipr_fixed_mixer_set_externals(self._handle, ext.ctypes.data, self.rows)
        if rc:
            raise RuntimeError(f"fixed mixer set_externals failed with status {rc}")

    def bit_probs(self):
        rc = self._lib.pipr_fixed_mixer_bit_probs(self._handle, self._p1.ctypes.data, self.rows)
        if rc:
            raise RuntimeError(f"fixed mixer bit_probs failed with status {rc}")
        return self._p1

    def update_bits(self, bits):
        arr = np.asarray(bits)
        if arr.dtype != np.uint8 or arr.shape != (self.rows,):
            arr = np.asarray(list(bits), dtype=np.uint8)
        if arr.shape != (self.rows,):
            raise ValueError("bits must have shape (rows,)")
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        rc = self._lib.pipr_fixed_mixer_update_bits(self._handle, arr.ctypes.data, self.rows)
        if rc:
            raise RuntimeError(f"fixed mixer update_bits failed with status {rc}")
