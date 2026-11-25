"""Quantized offline-prior weight serialization for nzip.

The compressed artifact is part of the honest compressed representation: its exact
file size must be added to the arithmetic stream size.  Files contain pickled
integer/low-precision arrays compressed as one zlib stream.  Loading reconstructs
float32 tensors by fixed IEEE numpy operations and copies those exact values into
an already-constructed model.  Delta modes are relative to the deterministic
random initialization already present in that model (same seed/config on both
sides), so the random initialization itself need not be transmitted.
"""

import json
import os
import pickle
import zlib

import numpy as np
import torch

MAGIC = b"NZPWGT1\0"


def _as_fp32_cpu(t):
    return t.detach().cpu().numpy().astype(np.float32, copy=True)


def _quant_sym(arr, bits):
    """Symmetric per-output-row (dim 0) integer quantization.

    Returns quantized array, fp32 scales, dequantized fp32 reconstruction.
    Scale shape is broadcastable to arr.  Zero rows use scale 1.0 (their quantized
    values are all zero), avoiding division by zero while remaining exact.
    """
    assert bits in (4, 8)
    qmax = (1 << (bits - 1)) - 1
    a = arr.astype(np.float32, copy=False)
    if a.ndim >= 2:
        axes = tuple(range(1, a.ndim))
        maxabs = np.max(np.abs(a), axis=axes, keepdims=True)
    else:
        maxabs = np.max(np.abs(a), keepdims=True)
    scale = (maxabs / np.float32(qmax)).astype(np.float32)
    scale = np.where(scale == 0, np.float32(1.0), scale).astype(np.float32)
    q = np.rint(a / scale)
    q = np.clip(q, -qmax, qmax)
    q = q.astype(np.int8 if bits == 8 else np.int8)
    if bits == 4:
        # Pack two signed nibbles per byte.  Values are first biased by +8 into
        # [1,15] (qmax=7, qmin=-7), high nibble first.  This is exact and compact.
        flat = q.reshape(-1)
        if flat.size % 2:
            flat = np.concatenate([flat, np.zeros(1, dtype=np.int8)])
        biased = (flat.astype(np.int16) + 8).astype(np.uint8)
        packed = ((biased[0::2] << 4) | biased[1::2]).astype(np.uint8)
        qstore = packed
    else:
        qstore = q
    deq = q.astype(np.float32) * scale.astype(np.float32)
    return qstore, scale.astype(np.float32, copy=False), deq.astype(np.float32)


def _unpack_q4(packed, shape):
    count = int(np.prod(shape))
    u = np.frombuffer(packed.tobytes(), dtype=np.uint8).copy()
    hi = (u >> 4).astype(np.int16) - 8
    lo = (u & 15).astype(np.int16) - 8
    flat = np.empty(u.size * 2, dtype=np.int8)
    flat[0::2] = hi.astype(np.int8)
    flat[1::2] = lo.astype(np.int8)
    return flat[:count].reshape(shape)


def _encode_tensor(arr, mode, initial=None):
    a = arr.astype(np.float32, copy=True)
    if mode == "fp32":
        return {"kind": "fp32", "shape": a.shape, "data": a}, a
    if mode == "fp16":
        h = a.astype(np.float16)
        return {"kind": "fp16", "shape": a.shape, "data": h}, h.astype(np.float32)
    if mode in ("int8", "int4"):
        bits = 8 if mode == "int8" else 4
        q, scale, deq = _quant_sym(a, bits)
        return {"kind": mode, "shape": a.shape, "q": q, "scale": scale}, deq
    if mode in ("delta8", "delta4", "delta16"):
        if initial is None:
            raise ValueError("delta mode requires initial tensor")
        delta = (a - initial.astype(np.float32)).astype(np.float32)
        if mode == "delta16":
            h = delta.astype(np.float16)
            rec = initial.astype(np.float32) + h.astype(np.float32)
            return {"kind": mode, "shape": a.shape, "data": h}, rec.astype(np.float32)
        bits = 8 if mode == "delta8" else 4
        q, scale, deqd = _quant_sym(delta, bits)
        rec = initial.astype(np.float32) + deqd.astype(np.float32)
        return {"kind": mode, "shape": a.shape, "q": q, "scale": scale}, rec.astype(np.float32)
    raise ValueError(f"unknown weight serialization mode {mode!r}")


def _decode_tensor(rec):
    kind = rec["kind"]
    shape = tuple(rec["shape"])
    if kind == "fp32":
        return rec["data"].astype(np.float32, copy=False).reshape(shape)
    if kind in ("fp16", "delta16"):
        return rec["data"].astype(np.float32).reshape(shape)
    if kind in ("int8", "delta8"):
        q = rec["q"].astype(np.int8, copy=False).reshape(shape)
    elif kind in ("int4", "delta4"):
        q = _unpack_q4(rec["q"], shape)
    else:
        raise ValueError(f"unknown serialized tensor kind {kind!r}")
    return q.astype(np.float32) * rec["scale"].astype(np.float32)


def save_prior(model, path, mode="int8", initial_state=None, meta=None):
    """Serialize model parameters to path.  If initial_state is supplied it must
    map parameter names to CPU fp32 numpy arrays representing the deterministic
    initialization before offline training."""
    if initial_state is None and mode.startswith("delta"):
        raise ValueError("delta serialization requires initial_state")
    tensors = {}
    reconstruction_error = 0.0
    for name, p in model.named_parameters():
        arr = _as_fp32_cpu(p)
        init = None if initial_state is None else initial_state[name]
        rec, deq = _encode_tensor(arr, mode, init)
        tensors[name] = rec
        reconstruction_error = max(
            reconstruction_error,
            float(np.max(np.abs(deq.astype(np.float32) - arr))) if arr.size else 0.0,
        )
    payload = {
        "format": 1,
        "mode": mode,
        "meta": meta or {},
        "tensors": tensors,
    }
    blob = zlib.compress(pickle.dumps(payload, protocol=4), 9)
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(blob)
    return os.path.getsize(path), reconstruction_error


def read_prior_payload(path):
    with open(path, "rb") as f:
        magic = f.read(len(MAGIC))
        if magic != MAGIC:
            raise ValueError(f"{path} is not an nzip prior artifact")
        blob = f.read()
    return pickle.loads(zlib.decompress(blob))


def snapshot_state(model):
    return {name: _as_fp32_cpu(p) for name, p in model.named_parameters()}


def load_prior(model, path, expected_meta=None):
    """Load exact serialized/dequantized weights into model.  For delta modes the
    model's current weights are treated as the deterministic initial values."""
    payload = read_prior_payload(path)
    meta = payload.get("meta", {})
    if expected_meta:
        mismatches = {}
        for k, v in expected_meta.items():
            if k in meta and meta[k] != v:
                mismatches[k] = (meta[k], v)
        if mismatches:
            raise ValueError(f"prior config mismatch: {mismatches}")
    initial = None
    if payload["mode"].startswith("delta"):
        initial = snapshot_state(model)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name not in payload["tensors"]:
                raise ValueError(f"prior artifact missing parameter {name}")
            val = _decode_tensor(payload["tensors"][name])
            if payload["tensors"][name]["kind"].startswith("delta"):
                val = initial[name].astype(np.float32) + val.astype(np.float32)
            val = val.astype(np.float32, copy=False)
            if tuple(val.shape) != tuple(p.shape):
                raise ValueError(f"shape mismatch for {name}: {val.shape} vs {tuple(p.shape)}")
            p.copy_(torch.from_numpy(val.copy()).to(p.device))
    return payload


def artifact_size(path):
    return os.path.getsize(path) if path else 0


def describe_prior(path):
    payload = read_prior_payload(path)
    return {
        "path": path,
        "bytes": os.path.getsize(path),
        "mode": payload.get("mode"),
        "meta": payload.get("meta", {}),
        "tensors": len(payload.get("tensors", {})),
    }
