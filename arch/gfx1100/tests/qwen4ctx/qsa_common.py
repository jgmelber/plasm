# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""qsa_common.py - float64 reference helpers shared by the QSA kernel checkers (stdlib only).

Semantics follow llama.cpp v1.1.1 (1579b025), see arch/gfx1201/engines/qwen4/qwen4_ctx.inc section 1."""

import math
import struct
from decimal import Decimal, getcontext

getcontext().prec = 60

N_ROT = 64  # rope dims per head (qwen4exp.rope.dimension_count)
FREQ_BASE = 10000000.0
RMS_EPS = 1e-6
IDX_SCALE = struct.unpack("<f", struct.pack("<I", 0x3DB504F3))[0]  # f32(1/sqrt(128))
ATTN_SCALE = 0.0625


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f16(x):
    """round to f16 (nearest even, as v_cvt_f16_f32 and __float2half) and back to a Python float"""
    try:
        return struct.unpack("<e", struct.pack("<e", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bits_f32(u):
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _round_dec_to_f32(d):
    """correctly rounded Decimal -> f32 value (positive normal range)"""
    x = f32(float(d))
    u = f32_bits(x)
    best = None
    for c in (u - 1, u, u + 1):
        v = bits_f32(c)
        err = abs(Decimal(v) - d)
        if best is None or err < best[0] or (err == best[0] and (c & 1) == 0):
            best = (err, v)
    return best[1]


def _theta_scale():
    # powf(1e7, -2/64) on the host (glibc powf, correctly rounded for this input)
    d = (Decimal(10) ** 7).ln() * Decimal(-2) / Decimal(64)
    return _round_dec_to_f32(d.exp())


THETA_SCALE = _theta_scale()
# powf(theta_scale, i) on the device, i = 0..31 (taken as correctly rounded)
FREQ = [_round_dec_to_f32(Decimal(THETA_SCALE) ** i) for i in range(N_ROT // 2)]


def theta(p, i):
    """llama.cpp rope angle: f32(pos) * f32(powf(theta_scale, i)), rounded to f32"""
    return f32(f32(p) * FREQ[i])


def rope_neox(x, p):
    """NeoX rope on dims 0..63 of x (len 128 or 256), pairs (i, i+32); float64 math on llama's f32 angle"""
    y = list(x)
    for i in range(N_ROT // 2):
        t = theta(p, i)
        c, s = math.cos(t), math.sin(t)
        x0, x1 = x[i], x[i + N_ROT // 2]
        y[i] = x0 * c - x1 * s
        y[i + N_ROT // 2] = x0 * s + x1 * c
    return y


def rms_norm(x, w, eps=RMS_EPS):
    ms = sum(v * v for v in x) / len(x)
    sc = 1.0 / math.sqrt(ms + eps)
    return [v * sc * wv for v, wv in zip(x, w)]


def nv_of(r):
    return (r + 1) >> 2


def ncols_of(p0, nrows):
    """llama's padded pool count for a ubatch that ends with p0 + nrows cells in the cache"""
    n = ((p0 + nrows) >> 2) + 1
    return max(64, (n + 63) // 64 * 64)


def kept_cells(r, blocks):
    """cells row r attends to: all when nv <= 512, else 4 cells of each selected block + the tail"""
    nv = nv_of(r)
    if nv <= 512:
        return list(range(r + 1))
    cells = []
    for j in blocks:
        cells += [4 * j, 4 * j + 1, 4 * j + 2, 4 * j + 3]
    cells += list(range(4 * nv, r + 1))
    return cells
