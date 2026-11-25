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
import re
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


# ---------------------------------------------------------------------------
# Row-scale packed quantization (QPI/Cycle2-style)
# ---------------------------------------------------------------------------
#
# The row* formats below store one fp16 scale per dim-0 row and a packed integer
# code for every value.  Codes are packed least-significant-bit first in a flat
# little-endian bitstream.  Decode uses only fixed-width integer conversion plus
# float32 multiplication, so independent encoder/decoder processes reconstruct
# bitwise-identical fp32 tensors.  Quantization itself is offline-only; it is
# deterministic numpy CPU arithmetic, and its result is fully serialized.

def _pack_bits(values, bits):
    """Pack nonnegative integer values LSB-first into a deterministic bitstream."""
    vals = np.asarray(values, dtype=np.uint8).reshape(-1)
    if vals.size == 0:
        return np.zeros(0, dtype=np.uint8)
    bit_index = np.arange(bits, dtype=np.uint8)
    expanded = ((vals[:, None] >> bit_index[None, :]) & np.uint8(1)).astype(np.uint8)
    return np.packbits(expanded.reshape(-1), bitorder="little")


def _unpack_bits(packed, count, bits):
    """Inverse of _pack_bits, truncating padding bits after count values."""
    if count == 0:
        return np.zeros(0, dtype=np.uint8)
    unpacked = np.unpackbits(
        np.asarray(packed, dtype=np.uint8), count=int(count) * int(bits), bitorder="little"
    )
    shifts = np.arange(bits, dtype=np.uint8)
    vals = (unpacked.reshape(int(count), int(bits)) << shifts[None, :]).sum(axis=1)
    return vals.astype(np.uint8)


# ---------------------------------------------------------------------------
# Optional order-0 arithmetic coding of packed integer codes
# ---------------------------------------------------------------------------
#
# Bit packing is information-preserving but mechanically interleaves the biased
# quantization levels, making them nearly invisible to byte-oriented zlib even
# when the marginal distribution is highly skewed.  The optional ac0 record
# therefore arithmetic-codes the unpacked integer symbols with the exact static
# histogram stored in the artifact.  This is still pure integer coding: encoder
# and decoder use the same counts and fixed integer arithmetic, so reloads are
# bit-exact.  A tensor keeps plain packed bits unless ac0 is smaller.

def _ac_encode_values(values, alphabet):
    """Arithmetic-code uint8 symbols with their exact order-0 histogram."""
    import io
    from codec import ArithmeticEncoder, FastBitOutputStream

    vals = np.asarray(values, dtype=np.uint8).reshape(-1)
    hist = np.bincount(vals, minlength=int(alphabet)).astype(np.uint32)
    cum = np.cumsum(hist.astype(np.uint64)).astype(np.uint64)
    out = io.BytesIO()
    bitout = FastBitOutputStream(out)
    enc = ArithmeticEncoder(32, bitout)
    for v in vals:
        enc.write(cum, int(v))
    enc.finish()
    bitout.finish()
    return out.getvalue(), hist


def _ac_decode_values(data, hist, count):
    """Inverse of _ac_encode_values for exactly count symbols."""
    import io
    from codec import ArithmeticDecoder, FastBitInputStream

    hist = np.asarray(hist, dtype=np.uint32).reshape(-1)
    cum = np.cumsum(hist.astype(np.uint64)).astype(np.uint64)
    bitin = FastBitInputStream(io.BytesIO(bytes(data)))
    dec = ArithmeticDecoder(32, bitin)
    return np.array([dec.read(cum) for _ in range(int(count))], dtype=np.uint8)


def _maybe_entropy_code_q4_record(rec):
    """Arithmetic-code packed signed-nibble int4/delta4 tensors when smaller."""
    kind = str(rec.get("kind", ""))
    if kind not in ("int4", "delta4") or rec.get("coding") == "ac0":
        return rec
    shape = tuple(rec["shape"])
    count = int(np.prod(shape))
    packed = np.asarray(rec["q"], dtype=np.uint8)
    signed = _unpack_q4(packed, shape).reshape(-1)
    values = (signed.astype(np.int16) + 8).astype(np.uint8)
    encoded, hist = _ac_encode_values(values, 16)
    if len(encoded) + hist.nbytes < packed.nbytes:
        rec = dict(rec)
        rec["q"] = encoded
        rec["coding"] = "ac0"
        rec["count"] = count
        rec["hist"] = hist
    return rec


def _maybe_entropy_code_row_record(rec):
    """Replace packed integer codes by smaller static arithmetic coding if useful."""
    kind = str(rec.get("kind", ""))
    if not (kind.startswith("row") or kind.startswith("drow")):
        return _maybe_entropy_code_q4_record(rec)
    bits = int(rec.get("packed_bits", 0))
    if bits <= 1 or bits > 8 or rec.get("packing") != "lsb-v1":
        return rec
    shape = tuple(rec["shape"])
    count = int(np.prod(shape))
    packed = np.asarray(rec["q"], dtype=np.uint8)
    codes = _unpack_bits(packed, count, bits)
    encoded, hist = _ac_encode_values(codes, 1 << bits)
    # The histogram is part of the compressed representation.  Keep the plain
    # packed form unless arithmetic coding beats it even after histogram bytes.
    if len(encoded) + hist.nbytes < packed.nbytes:
        rec = dict(rec)
        rec["q"] = encoded
        rec["coding"] = "ac0"
        rec["count"] = count
        rec["hist"] = hist
    return rec


def _fp16_scale_candidates(scales):
    """Small deterministic neighborhood around fp16-rounded positive scales."""
    center = scales.astype(np.float16)
    posinf = np.full_like(center, np.inf, dtype=np.float16)
    neginf = np.full_like(center, -np.inf, dtype=np.float16)
    up1 = np.nextafter(center, posinf, dtype=np.float16)
    up2 = np.nextafter(up1, posinf, dtype=np.float16)
    down1 = np.nextafter(center, neginf, dtype=np.float16)
    down2 = np.nextafter(down1, neginf, dtype=np.float16)
    # Clamp tiny negative/zero down-neighbors at zero.  A zero scale is legal for
    # an all-zero row; otherwise the MSE comparison rejects it naturally.
    down1 = np.maximum(down1, np.float16(0.0))
    down2 = np.maximum(down2, np.float16(0.0))
    return (center, up1, up2, down1, down2)


def _rows_and_shape(arr):
    a = arr.astype(np.float32, copy=False)
    if a.ndim >= 2:
        row_count = a.shape[0]
        row_width = int(np.prod(a.shape[1:]))
    else:
        row_count = 1
        row_width = a.size
    return a.reshape(row_count, row_width), row_count, row_width


def _quant_sign_rows(arr):
    """One-bit sign matrix plus fp16 row scale, minimizing row reconstruction MSE.

    For fixed signs +/-s the exact least-squares scale is mean(abs(w)).  We still
    test adjacent fp16 values because serialization rounds the scale itself.
    Zero weights are assigned the + sign; this choice is deterministic and has no
    effect on the achievable reconstruction of that element.
    """
    work, rows, _ = _rows_and_shape(arr)
    q01 = (work >= 0).astype(np.uint8)
    signed = q01.astype(np.int16) * 2 - 1
    ideal = np.mean(np.abs(work), axis=1).astype(np.float64)
    best_err = np.full(rows, np.inf, dtype=np.float64)
    best_scale16 = np.zeros(rows, dtype=np.float16)
    for cand in _fp16_scale_candidates(ideal):
        sc32 = cand.astype(np.float32).reshape(rows, 1)
        deq = signed.astype(np.float32) * sc32
        err = np.mean((deq - work).astype(np.float64) ** 2, axis=1)
        # Ties intentionally keep the earlier candidate, making the ordering
        # part of the deterministic quantization specification.
        better = err < best_err
        best_err[better] = err[better]
        best_scale16[better] = cand[better]
    scale = best_scale16.reshape((arr.shape[0],) + (1,) * (arr.ndim - 1) if arr.ndim >= 2 else (1,))
    deq = signed.astype(np.float32).reshape(arr.shape) * scale.astype(np.float32)
    return _pack_bits(q01, 1), scale.astype(np.float16), deq.astype(np.float32)


def _quant_int_rows_fp16(arr, bits):
    """Symmetric row quantization with fp16 scales and deterministic scale search.

    This improves on max-abs scaling in two ways: Lloyd-style alternation finds a
    least-squares scale for the discrete integer assignments, and a small fp16
    neighborhood search accounts for the exact serialized scale precision.
    """
    assert bits in (2, 3, 4, 5, 6, 7, 8)
    qmax = (1 << (bits - 1)) - 1
    work, rows, _ = _rows_and_shape(arr)
    maxabs = np.max(np.abs(work), axis=1)
    base = (maxabs / np.float32(qmax)).astype(np.float64)
    best_err = np.full(rows, np.inf, dtype=np.float64)
    best_q = np.zeros_like(work, dtype=np.int8)
    best_scale16 = np.zeros(rows, dtype=np.float16)

    # Multiple starts protect the fixed-point scale iteration from poor local
    # minima.  The ordering is fixed; ties keep the earliest candidate.
    for frac in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2):
        sc = base * frac
        nonzero = sc > 0.0
        for _ in range(16):
            sc_safe = np.where(nonzero, sc, 1.0).reshape(rows, 1)
            qf = np.clip(np.rint(work / sc_safe), -qmax, qmax).astype(np.float64)
            qf = np.where(nonzero.reshape(rows, 1), qf, 0.0)
            denom = np.sum(qf * qf, axis=1)
            numer = np.sum(qf * work, axis=1)
            newsc = np.where(denom > 0.0, numer / np.maximum(denom, 1.0), sc)
            newsc = np.maximum(newsc, 0.0)
            # fp64 iteration in an offline one-way transform; exact bitwise
            # reproducibility of this search is not required across PyTorch
            # devices because the chosen scale/codes are serialized explicitly.
            if np.max(np.abs(newsc - sc) / np.maximum(sc, 1e-300)) < 1e-12:
                sc = newsc
                break
            sc = newsc
        for cand in _fp16_scale_candidates(sc):
            sc32 = cand.astype(np.float32)
            valid = sc32 > 0.0
            sc_safe = np.where(valid, sc32, np.float32(1.0)).reshape(rows, 1)
            q = np.clip(np.rint(work / sc_safe), -qmax, qmax).astype(np.int8)
            q = np.where(valid.reshape(rows, 1), q, 0).astype(np.int8)
            deq = q.astype(np.float32) * sc32.reshape(rows, 1)
            err = np.mean((deq - work).astype(np.float64) ** 2, axis=1)
            better = err < best_err
            best_err[better] = err[better]
            best_q[better] = q[better]
            best_scale16[better] = cand[better]

    qflat = best_q.reshape(-1)
    bias = qmax
    packed = _pack_bits((qflat.astype(np.int16) + bias).astype(np.uint8), bits)
    scale = best_scale16.reshape((arr.shape[0],) + (1,) * (arr.ndim - 1) if arr.ndim >= 2 else (1,))
    deq = best_q.reshape(arr.shape).astype(np.float32) * scale.astype(np.float32)
    return packed, scale.astype(np.float16), deq.astype(np.float32)


def _quant_rowwise(arr, bits):
    if bits == 1:
        return _quant_sign_rows(arr)
    return _quant_int_rows_fp16(arr, bits)


def _decode_row_tensor(rec, shape):
    bits = int(rec.get("packed_bits", int(rec["kind"].replace("drow", "").replace("row", ""))))
    count = int(np.prod(shape))
    if rec.get("coding") == "ac0":
        codes = _ac_decode_values(rec["q"], rec["hist"], count)
    else:
        codes = _unpack_bits(rec["q"], count, bits)
    if bits == 1:
        signed = codes.astype(np.int16) * 2 - 1
    else:
        qmax = (1 << (bits - 1)) - 1
        signed = codes.astype(np.int16) - qmax
    scales = rec["scale"].astype(np.float32)
    if len(shape) >= 2:
        scale_shape = (shape[0],) + (1,) * (len(shape) - 1)
    else:
        scale_shape = (1,)
    return signed.astype(np.float32).reshape(shape) * scales.reshape(scale_shape)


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
    if mode.startswith("row") or mode.startswith("drow"):
        delta_mode = mode.startswith("drow")
        bits = int(mode[4:] if delta_mode else mode[3:])
        if bits not in (1, 2, 3, 4, 5, 6, 7, 8):
            raise ValueError(f"unsupported row quantization width in {mode!r}")
        source = a
        if delta_mode:
            if initial is None:
                raise ValueError("delta row mode requires initial tensor")
            source = (a - initial.astype(np.float32)).astype(np.float32)
        q, scale, deq_source = _quant_rowwise(source, bits)
        rec = {"kind": mode, "shape": a.shape, "q": q, "scale": scale,
               "packed_bits": bits, "packing": "lsb-v1"}
        deq = deq_source.astype(np.float32)
        if delta_mode:
            deq = (initial.astype(np.float32) + deq).astype(np.float32)
        return rec, deq.astype(np.float32)
    raise ValueError(f"unknown weight serialization mode {mode!r}")


def _decode_tensor(rec):
    kind = rec["kind"]
    shape = tuple(rec["shape"])
    if kind == "fp32":
        return rec["data"].astype(np.float32, copy=False).reshape(shape)
    if kind in ("fp16", "delta16"):
        return rec["data"].astype(np.float32).reshape(shape)
    if kind.startswith("row") or kind.startswith("drow"):
        return _decode_row_tensor(rec, shape).astype(np.float32)
    if kind in ("int8", "delta8", "int3", "int2", "delta3", "delta2", "int5", "int6", "int7", "delta5", "delta6", "delta7"):
        q = rec["q"].astype(np.int8, copy=False).reshape(shape)
    elif kind in ("int4", "delta4"):
        if rec.get("coding") == "ac0":
            vals = _ac_decode_values(rec["q"], rec["hist"], int(np.prod(shape)))
            q = (vals.astype(np.int16) - 8).astype(np.int8).reshape(shape)
        else:
            q = _unpack_q4(rec["q"], shape)
    else:
        raise ValueError(f"unknown serialized tensor kind {kind!r}")
    return q.astype(np.float32) * rec["scale"].astype(np.float32)


def _row_mode_parts(mode):
    """Parse rowN[/e4/e8/f] and drowN[/e4/e8/f] mode names."""
    delta = mode.startswith("drow")
    if not (mode.startswith("row") or delta):
        return None
    rest = mode[4:] if delta else mode[3:]
    embed_part = ""
    for suffix in ("e4", "e8", "f"):
        if rest.endswith(suffix):
            embed_part = suffix
            rest = rest[:-len(suffix)]
            break
    if not rest.isdigit():
        return None
    bits = int(rest)
    if bits not in (1, 2, 3, 4, 5, 6, 7, 8):
        return None
    return delta, bits, embed_part


def _resolve_tensor_mode(name, arr, mode):
    """Resolve tensorwise mixed serialization modes to concrete tensor kinds.

    rowN modes are the Cycle2-style layout: matrices use packed N-bit row-scale
    quantization while tiny one-dimensional norm vectors use row8.  e4/e8/f
    variants spend extra bits on the tied byte embedding/head, which is small
    but unusually sensitive.  drow* variants quantize the deterministic-init
    delta instead of the absolute weight.
    """
    rowparts = _row_mode_parts(mode)
    if rowparts is not None:
        delta, bits, embed_part = rowparts
        prefix = "drow" if delta else "row"
        if arr.ndim == 1:
            return "fp16" if embed_part == "f" else prefix + "8"
        if name == "embed.weight":
            if embed_part == "f":
                return "fp16"
            if embed_part in ("e4", "e8"):
                return prefix + embed_part[1]
        return prefix + str(bits)

    if mode.startswith("mix") or mode.startswith("dmix"):
        sensitive = (name == "embed.weight") or (arr.ndim == 1)
        if mode == "mix43":
            return "int4" if sensitive else "int3"
        if mode == "mix42":
            return "int4" if sensitive else "int2"
        if mode == "mix32":
            return "int3" if sensitive else "int2"
        if mode == "mix82":
            return "int8" if name == "embed.weight" else ("int4" if arr.ndim == 1 else "int2")
        if mode == "mixf2":
            return "fp16" if name == "embed.weight" else ("int4" if arr.ndim == 1 else "int2")
        if mode == "dmix43":
            return "delta4" if sensitive else "delta3"
        if mode == "dmix53":
            return "delta5" if sensitive else "delta3"
        if mode == "dmix54":
            return "delta5" if sensitive else "delta4"
        if mode == "dmix64":
            return "delta6" if sensitive else "delta4"
        raise ValueError(f"unknown mixed mode {mode!r}")
    return mode


ROW_MODES = tuple(
    prefix + str(bits) + suffix
    for prefix in ("row", "drow")
    for bits in (1, 2, 3, 4)
    for suffix in ("", "e4", "e8", "f")
) + ("row8", "drow8")

SERIALIZATION_MODES = (
    "fp32", "fp16", "int8", "int4", "int3", "int2", "int5", "int6", "int7",
    "delta8", "delta4", "delta3", "delta2", "delta5", "delta6", "delta7", "delta16",
    "mix43", "mix42", "mix32", "mix82", "mixf2", "dmix43", "dmix53", "dmix54", "dmix64",
) + ROW_MODES


def save_prior(model, path, mode="int8", initial_state=None, meta=None):
    """Serialize model parameters to path.  If initial_state is supplied it must
    map parameter names to CPU fp32 numpy arrays representing the deterministic
    initialization before offline training."""
    if initial_state is None and (mode.startswith("delta") or mode.startswith("drow") or mode.startswith("dmix")):
        raise ValueError("delta serialization requires initial_state")
    tensors = {}
    reconstruction_error = 0.0
    for name, p in model.named_parameters():
        arr = _as_fp32_cpu(p)
        init = None if initial_state is None else initial_state[name]
        encmode = _resolve_tensor_mode(name, arr, mode)
        rec, deq = _encode_tensor(arr, encmode, init)
        tensors[name] = _maybe_entropy_code_row_record(rec)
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


def _compatible_depth(meta_layers, target_layers):
    """True when a source-depth artifact may initialize a deeper tiled target."""
    try:
        src = int(meta_layers)
        dst = int(target_layers)
    except Exception:
        return False
    return src == dst or (0 < src < dst and dst % src == 0)


def _source_tensor_name(name, tensors, meta):
    """Map a target parameter name to its serialized cycle-source tensor.

    Cycle priors store only the first `weight_layers` physical blocks.  Target
    block i is initialized from source block i mod weight_layers (ABAB...), but
    after loading the target blocks are independent tensors.  This mirrors the
    TufaZip loop-untying initialization while preserving the smaller artifact.
    """
    if name in tensors:
        return name
    m = re.fullmatch(r"blocks\.(\d+)\.(.+)", name)
    if not m:
        raise ValueError(f"prior artifact missing parameter {name}")
    target_index = int(m.group(1))
    suffix = m.group(2)
    weight_layers = meta.get("weight_layers", meta.get("layers"))
    if weight_layers is None:
        raise ValueError(f"prior artifact missing parameter {name}")
    weight_layers = int(weight_layers)
    if weight_layers <= 0:
        raise ValueError(f"invalid cycle weight_layers={weight_layers}")
    source_name = "blocks.{}.{}".format(target_index % weight_layers, suffix)
    if source_name not in tensors:
        raise ValueError(f"prior artifact missing parameter {name} (cycle source {source_name})")
    return source_name


def load_prior(model, path, expected_meta=None):
    """Load exact serialized/dequantized weights into model.

    For delta modes the model's current weights are treated as deterministic
    initial values.  If the artifact is a cycle/loop prior, missing deeper block
    parameters are initialized by tiling the stored source blocks ABAB-style;
    copies in the target remain independent after loading.
    """
    payload = read_prior_payload(path)
    meta = payload.get("meta", {})
    if expected_meta:
        mismatches = {}
        for k, v in expected_meta.items():
            if k in meta and meta[k] != v:
                if k == "layers" and _compatible_depth(meta[k], v):
                    continue
                mismatches[k] = (meta[k], v)
        if mismatches:
            raise ValueError(f"prior config mismatch: {mismatches}")
    tensors = payload.get("tensors", {})
    initial = None
    needs_initial = any(
        str(rec.get("kind", "")).startswith(("delta", "drow"))
        for rec in tensors.values()
    )
    if needs_initial:
        initial = snapshot_state(model)
    with torch.no_grad():
        for name, p in model.named_parameters():
            source_name = _source_tensor_name(name, tensors, meta)
            val = _decode_tensor(tensors[source_name])
            if tensors[source_name]["kind"].startswith(("delta", "drow")):
                # The source block index, not the tiled target index, determines
                # the deterministic random initialization for a delta tensor.
                val = initial[source_name].astype(np.float32) + val.astype(np.float32)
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
