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
    assert bits in (2, 3, 4, 5, 6, 7, 8)
    qmax = (1 << (bits - 1)) - 1
    a = arr.astype(np.float32, copy=False)
    if a.ndim >= 2:
        axes = tuple(range(1, a.ndim))
        maxabs = np.max(np.abs(a), axis=axes, keepdims=True)
    else:
        maxabs = np.max(np.abs(a), keepdims=True)
    base_scale = (maxabs / np.float32(qmax)).astype(np.float32)
    base_scale = np.where(base_scale == 0, np.float32(1.0), base_scale).astype(np.float32)

    # Max-abs scaling is needlessly conservative when a row has one or two large
    # outliers.  Choose the per-row scale minimizing actual reconstruction MSE
    # from a small deterministic candidate ladder; clipping outliers is often
    # much less harmful than coarse quantization of every ordinary weight.  The
    # selected fp32 scale is serialized, so encoder/decoder reconstruct exactly
    # the same values regardless of how the choice was made offline.
    flat = a.reshape(-1, a.shape[-1] if a.ndim == 1 else int(np.prod(a.shape[1:])))
    # For ndim>=2 rows are dim 0; for 1-D there is one row.
    if a.ndim >= 2:
        work = a.reshape(flat.shape)
        base_flat = base_scale.reshape(-1, 1)
    else:
        work = a.reshape(1, -1)
        base_flat = base_scale.reshape(1, 1)
    best_err = np.full(work.shape[0], np.inf, dtype=np.float64)
    best_scale = base_flat[:, 0].copy()
    best_q = np.zeros_like(work, dtype=np.int8)
    # Include 1.0 so the optimized path is never worse than the original ladder.
    for frac in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
        sc = base_flat * np.float32(frac)
        qq = np.clip(np.rint(work / sc), -qmax, qmax).astype(np.int8)
        deqq = qq.astype(np.float32) * sc
        err = np.mean((deqq - work).astype(np.float64) ** 2, axis=1)
        better = err < best_err
        best_err[better] = err[better]
        best_scale[better] = sc[better, 0]
        best_q[better] = qq[better]
    q = best_q.reshape(a.shape)
    scale_shape = (a.shape[0],) + (1,) * (a.ndim - 1) if a.ndim >= 2 else (1,)
    scale = best_scale.reshape(scale_shape).astype(np.float32)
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
    if mode in ("int8", "int4", "int3", "int2", "int5", "int6", "int7"):
        bits = {"int8": 8, "int4": 4, "int3": 3, "int2": 2, "int5": 5, "int6": 6, "int7": 7}[mode]
        q, scale, deq = _quant_sym(a, bits)
        return {"kind": mode, "shape": a.shape, "q": q, "scale": scale}, deq
    if mode in ("delta8", "delta4", "delta3", "delta2", "delta5", "delta6", "delta7", "delta16"):
        if initial is None:
            raise ValueError("delta mode requires initial tensor")
        delta = (a - initial.astype(np.float32)).astype(np.float32)
        if mode == "delta16":
            h = delta.astype(np.float16)
            rec = initial.astype(np.float32) + h.astype(np.float32)
            return {"kind": mode, "shape": a.shape, "data": h}, rec.astype(np.float32)
        bits = {"delta8": 8, "delta4": 4, "delta3": 3, "delta2": 2, "delta5": 5, "delta6": 6, "delta7": 7}[mode]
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
    if kind in ("int8", "delta8", "int3", "int2", "delta3", "delta2", "int5", "int6", "int7", "delta5", "delta6", "delta7"):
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
        encmode = mode
        if mode.startswith("mix") or mode.startswith("dmix"):
            # Mixed precision is tensor-wise but reconstructs through exactly the
            # same artifact format.  The byte embedding/head is tied and unusually
            # sensitive; 1-D RMSNorm weights are tiny, so spending a few extra bits
            # there costs almost nothing.  Large matrices use the second digit.
            sensitive = (name == "embed.weight") or (arr.ndim == 1)
            if mode == "mix43":
                encmode = "int4" if sensitive else "int3"
            elif mode == "mix42":
                encmode = "int4" if sensitive else "int2"
            elif mode == "mix32":
                encmode = "int3" if sensitive else "int2"
            elif mode == "mix82":
                encmode = "int8" if name == "embed.weight" else ("int4" if arr.ndim == 1 else "int2")
            elif mode == "mixf2":
                encmode = "fp16" if name == "embed.weight" else ("int4" if arr.ndim == 1 else "int2")
            elif mode == "dmix43":
                encmode = "delta4" if sensitive else "delta3"
            elif mode == "dmix53":
                encmode = "delta5" if sensitive else "delta3"
            elif mode == "dmix54":
                encmode = "delta5" if sensitive else "delta4"
            elif mode == "dmix64":
                encmode = "delta6" if sensitive else "delta4"
            else:
                raise ValueError(f"unknown mixed mode {mode!r}")
        rec, deq = _encode_tensor(arr, encmode, init)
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
    needs_initial = any(
        str(rec.get("kind", "")).startswith("delta")
        for rec in payload.get("tensors", {}).values()
    )
    if needs_initial:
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
