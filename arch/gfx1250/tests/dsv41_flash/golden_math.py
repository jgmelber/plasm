# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""NumPy numerical primitives for the gfx1250 DeepSeek-V4.1 text fixtures."""

import math
from functools import lru_cache

import numpy as np


def dot_rows(x, w):
    """Fixed reduction order, independent of the prefill batch or expert population."""
    return np.einsum("...k,nk->...n", x, w, optimize=False)


def bf(x):
    """Round to nearest even at a BF16 boundary and store the result as float32."""
    a = np.asarray(x, np.float32)
    b = a.view(np.uint32)
    out = (b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return out.view(np.float32)


def codebook(bits):
    if bits == 4:
        pos = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    elif bits == 8:
        pos = [i / 512 if i < 8 else (1 + (i % 8) / 8) * 2 ** (i // 8 - 7) for i in range(127)]
    else:
        raise ValueError(bits)
    return np.array(pos, np.float32)


FP4, FP8 = codebook(4), codebook(8)


def encode(x, table):
    """Return sign-magnitude E2M1 or E4M3FN codes with finite saturation."""
    x = np.asarray(x, np.float32)
    if not np.isfinite(x).all():
        raise ValueError("non-finite input")
    a = np.minimum(np.abs(x), table[-1])
    hi = np.searchsorted(table, a)
    lo = np.maximum(0, hi - 1)
    dh, dl = table[hi] - a, a - table[lo]
    idx = np.where((dh < dl) | ((dh == dl) & (hi % 2 == 0)), hi, lo)
    return (idx + np.signbit(x) * (8 if table is FP4 else 128)).astype(np.uint8)


def quant(x, mode):
    """Return rounded values, packed data bytes and scale bytes in logical row order."""
    table = {"window": FP8, "index": FP4, "latent": FP4}[mode]
    size = 16 if mode == "latent" else 32
    x = np.asarray(x, np.float32)
    if x.shape[-1] % size:
        raise ValueError(x.shape)
    v = x.reshape(*x.shape[:-1], x.shape[-1] // size, size)
    peak = np.max(np.abs(v), axis=-1)
    if mode == "latent":
        raw = encode(np.maximum(peak, np.float32(6 / 512)) / 6, FP8)
        scale = FP8[raw]
    else:
        floor = np.float32(1e-4 if table is FP8 else 6 * 2.0**-126)
        frac, exp = np.frexp(np.maximum(peak, floor) * np.float32(1 / table[-1]))
        exp = exp - (frac == 0.5)
        scale = np.ldexp(np.ones_like(peak), exp)
        raw = (exp + 127).astype(np.uint8)
    codes = encode(v / scale[..., None], table)
    sign = 8 if table is FP4 else 128
    out = np.where(codes >= sign, -1.0, 1.0).astype(np.float32) * table[codes % sign]
    packed = codes.reshape(x.shape)
    if table is FP4:
        packed = packed[..., ::2] | (packed[..., 1::2] << 4)
    return bf((out * scale[..., None]).reshape(x.shape)), packed, raw


def rms(x, weight):
    return bf(x * (1 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(1e-20))) * weight)


def rotation_table(positions, compressed, inverse=False):
    base = 160000 if compressed else 10000
    j = np.arange(32, dtype=np.float32)
    omega = 1 / np.power(np.float32(base), j / 32)
    if compressed:

        def boundary(turns):
            return 32 * math.log(65536 / (turns * 2 * math.pi)) / math.log(base)

        low, high = max(0, math.floor(boundary(32))), min(63, math.ceil(boundary(1)))
        ramp = np.clip((j - low) / max(0.001, high - low), 0, 1)
        omega = omega / 16 * ramp + omega * (1 - ramp)
    angle = np.outer(np.asarray(positions, np.float32), omega)
    if inverse:
        angle = -angle
    return np.stack([np.cos(angle), np.sin(angle)], axis=-1)


def rotate(x, positions, compressed, inverse=False):
    """Only the final 64 columns rotate. Positions identify the first token of each group."""
    table = rotation_table(positions, compressed, inverse)
    if x.ndim == 3:
        table = table[:, None]
    co, si = table[..., 0], table[..., 1]
    r, i = x[..., -64::2], x[..., -63::2]
    y = x.copy()
    y[..., -64::2], y[..., -63::2] = bf(r * co - i * si), bf(r * si + i * co)
    return y


def sigmoid(x):
    return np.exp(-np.logaddexp(np.float32(0), -x))


def split_mix(logits, scale, bias):
    z = logits * np.repeat(scale, [4, 4, 16]) + bias
    pre = sigmoid(z[:, :4]) + 1e-6
    post = 2 * sigmoid(z[:, 4:8])
    comb = z[:, 8:].reshape(-1, 4, 4)
    comb = np.exp(comb - comb.max(-1, keepdims=True))
    comb = comb / comb.sum(-1, keepdims=True) + 1e-6
    comb /= comb.sum(-2, keepdims=True) + 1e-6
    for _ in range(19):
        comb /= comb.sum(-1, keepdims=True) + 1e-6
        comb /= comb.sum(-2, keepdims=True) + 1e-6
    return pre, post, comb


def select(scores, k):
    # A stable tie convention for fixtures. Framework topk order can differ.
    return np.argsort(-scores, axis=-1, kind="stable")[..., :k]


def candidate_mask(score):
    if not len(score):
        return np.zeros(0, bool)
    blocks = np.pad(score, (0, -len(score) % 8), constant_values=-np.inf).reshape(-1, 8).max(1)
    blocks[-1] = np.inf
    keep = np.zeros(len(blocks), bool)
    keep[select(blocks, 2048)] = True
    return keep.repeat(8)[: len(score)]


def route(logits, bias, k):
    scores = np.sqrt(np.logaddexp(np.float32(0), logits))
    ids = select(scores + bias, k)
    picked = np.take_along_axis(scores, ids, axis=-1)
    return ids, picked / (picked.sum(-1, keepdims=True) + 1e-20) * 1.5


def sparse(q, kv, sink, valid=None):
    """Shared latent K and V. Online softmax, 64-row tiles, BF16 P before PV."""
    peak = np.full((len(q), 1), -1e30, np.float32)
    den = np.zeros_like(peak)
    value = np.zeros_like(q)
    for i in range(0, len(kv), 64):
        rows = kv[i : i + 64]
        if valid is not None:
            rows = rows[valid[i : i + 64]]
            if not len(rows):
                continue
        scores = (q @ rows.T) * np.float32(512**-0.5)
        hi = np.maximum(peak, scores.max(axis=1, keepdims=True))
        gain = np.exp(peak - hi)
        p = np.exp(scores - hi)
        den = den * gain + p.sum(axis=1, keepdims=True)
        value = value * gain + bf(p) @ rows
        peak = hi
    if not len(kv) or (valid is not None and not np.any(valid)):
        return value
    return bf(value / (den + np.exp(sink[:, None] - peak)))


@lru_cache(None)
def engram_params(layer):
    if layer not in (1, 14):
        raise ValueError(layer)
    primes = []
    x = 16000000
    while len(primes) < 48:
        if all(x % d for d in range(2, math.isqrt(x) + 1)):
            primes.append(x)
        x += 1
    primes = np.array(primes, np.int64).reshape(2, 24)[int(layer == 14)]
    offsets = primes.cumsum() - primes
    rng = np.random.default_rng(10007 * layer)
    mult = rng.integers(0, (np.iinfo(np.int64).max // 99092) // 2, 4, dtype=np.int64) * 2 + 1
    return primes, offsets, mult


def ngrams(layer, history, tokens, pad):
    """Input is compressed vocabulary IDs. -1 is a barrier. Keep three preceding IDs."""
    primes, offsets, mult = engram_params(layer)
    ids = np.array([pad] * 3 + list(history)[-3:] + list(tokens), np.int64)
    if np.any((ids < -1) | (ids >= 99092)):
        raise ValueError("invalid compressed token ID")
    windows = np.lib.stride_tricks.sliding_window_view(ids, 4)[-len(tokens) :, ::-1]
    values = np.where(np.logical_or.accumulate(windows == -1, axis=1), pad, windows)
    hashed = np.bitwise_xor.accumulate(values * mult, axis=1)
    return np.repeat(hashed[:, 1:], 8, axis=1) % primes + offsets
