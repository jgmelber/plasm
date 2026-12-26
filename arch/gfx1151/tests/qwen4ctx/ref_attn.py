# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""ref_attn.py - float64 reference of the QSA gathered attention (k_qsa_attn + k_qsa_combine), stdlib only.

out[h] = sigmoid(gate[h]) * sum_c softmax_c(scale * q[h].K[c][g]) V[c][g], g = h // 8, over the kept cells of
row r (qsa_common.kept_cells: all cells 0..r when nv <= 512, else the 512 selected blocks and the tail).
Also: the kernel's list-entry -> cell mapping (modes dense / block / tail by groups of 4), its chunk split
and log2-domain merge emulated in float64 (must equal the direct formula), and an f32 emulation of the
kernel's arithmetic order used to size the GPU check bound."""

import math
import operator
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qsa_common import f32, nv_of

CHUNK = 64
NCH = 33
LOG2E = 1.4426950408889634


def hash_val(idx, seed):
    """value of element idx of a test K or V buffer; the same function as gpu_test_attn.c kv_val()"""
    x = (idx * 0x9E3779B1 + seed) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x85EBCA6B) & 0xFFFFFFFF
    x ^= x >> 13
    x = (x * 0xC2B2AE35) & 0xFFFFFFFF
    x ^= x >> 16
    return (x >> 8) * (1.0 / 8388608.0) - 1.0


def kv_row(seed, cell, g):
    """K or V [cell][g][0..255] of the test buffers (f32 [pos][2][256])"""
    b = (cell * 512 + g * 256) & 0xFFFFFFFF
    return [hash_val((b + d) & 0xFFFFFFFF, seed) for d in range(256)]


def n_cells_of(r):
    nv = nv_of(r)
    return r + 1 if nv <= 512 else 2048 + ((r + 1) & 3)


def n_chunks_of(r):
    return (n_cells_of(r) + CHUNK - 1) // CHUNK


def kernel_cells(r, blocks):
    """the cell list exactly as k_qsa_attn walks it: per chunk, groups of 4 entries = 4 consecutive cells"""
    nv = nv_of(r)
    n = n_cells_of(r)
    out = []
    for chunk in range((n + CHUNK - 1) // CHUNK):
        cnt = min(CHUNK, n - chunk * CHUNK)
        for i in range(0, cnt, 4):
            if nv <= 512:
                cb = chunk * CHUNK + i
            elif chunk < 32:
                cb = 4 * blocks[(chunk * CHUNK + i) >> 2]
            else:
                cb = 4 * nv + i
            for j in range(4):
                if i + j < cnt:
                    out.append(cb + j)
    return out


def attn_head(q, cells, krows, vrows, scale):
    """softmax(scale*q.k) v over cells (float64); krows/vrows map cell -> 256 floats"""
    s = [scale * sum(map(operator.mul, q, krows[c])) for c in cells]
    m = max(s)
    p = [math.exp(x - m) for x in s]
    tot = sum(p)
    o = [0.0] * 256
    for pc, c in zip(p, cells):
        v = vrows[c]
        for d in range(256):
            o[d] += pc * v[d]
    return [x / tot for x in o]


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def attn_row(q16, gate16, cells, kfun, vfun, scale):
    """out f32-free float64 [16][256]; kfun(cell, g), vfun(cell, g) return 256 floats"""
    out = []
    for g in range(2):
        kr = {c: kfun(c, g) for c in cells}
        vr = {c: vfun(c, g) for c in cells}
        for h in range(8 * g, 8 * g + 8):
            o = attn_head(q16[h], cells, kr, vr, scale)
            out.append([o[d] * sigmoid(gate16[h][d]) for d in range(256)])
    return out


def chunked_head(q, cells, krows, vrows, scale, rescale=True):
    """float64 emulation of the kernel: chunks of 64, groups of 4, online softmax in the log2 domain, merge"""
    parts = []
    for c0 in range(0, len(cells), CHUNK):
        ch = cells[c0 : c0 + CHUNK]
        m, l, o = -(2.0**99), 0.0, [0.0] * 256
        for g0 in range(0, len(ch), 4):
            grp = ch[g0 : g0 + 4]
            t = [scale * LOG2E * sum(map(operator.mul, q, krows[c])) for c in grp]
            mn = max([m] + t)
            alpha = 2.0 ** (m - mn) if rescale else 1.0
            p = [2.0 ** (x - mn) for x in t]
            l = l * alpha + sum(p)
            o = [x * alpha for x in o]
            for pc, c in zip(p, grp):
                v = vrows[c]
                o = [x + pc * vv for x, vv in zip(o, v)]
            m = mn
        parts.append((m, l, o))
    M = max(pm for pm, _, _ in parts)
    L = sum(pl * 2.0 ** (pm - M) for pm, pl, _ in parts)
    O = [0.0] * 256
    for pm, _, po in parts:
        w = 2.0 ** (pm - M)
        O = [x + w * y for x, y in zip(O, po)]
    return [x / L for x in O]


def f32_head(q, cells, krows, vrows, scale):
    """f32 emulation of k_qsa_attn + k_qsa_combine's operation order (exp2/rcp exact-rounded): error model"""
    sc = f32(f32(scale) * f32(LOG2E))
    parts = []
    for c0 in range(0, len(cells), CHUNK):
        ch = cells[c0 : c0 + CHUNK]
        m, l, o = f32(-(2.0**99)), 0.0, [0.0] * 256
        for g0 in range(0, len(ch), 4):
            grp = ch[g0 : g0 + 4]
            t = []
            for c in grp:
                k = krows[c]
                lane = []
                for ln in range(32):
                    idx = [
                        4 * ln,
                        4 * ln + 1,
                        4 * ln + 2,
                        4 * ln + 3,
                        128 + 4 * ln,
                        129 + 4 * ln,
                        130 + 4 * ln,
                        131 + 4 * ln,
                    ]
                    a = f32(q[idx[0]] * k[idx[0]])
                    for i in idx[1:]:
                        a = f32(a + q[i] * k[i])  # fma: one rounding
                    lane.append(a)
                for off in (1, 2, 4, 8, 16):  # butterfly; the f32 sum is order-symmetric
                    lane = [f32(lane[i] + lane[i ^ off]) for i in range(32)]
                t.append(f32(lane[0] * sc))
            mn = max([m] + t)
            alpha = f32(2.0 ** f32(m - mn))
            p = [f32(2.0 ** f32(x - mn)) for x in t]
            l = f32(l * alpha)
            for x in p:
                l = f32(l + x)
            o = [f32(x * alpha) for x in o]
            for pc, c in zip(p, grp):
                v = vrows[c]
                o = [f32(x + pc * vv) for x, vv in zip(o, v)]
            m = mn
        parts.append((m, l, o))
    M = max(pm for pm, _, _ in parts)
    L = 0.0
    O = [0.0] * 256
    for pm, pl, po in parts:
        w = f32(2.0 ** f32(pm - M))
        L = f32(L + pl * w)
        O = [f32(x + w * y) for x, y in zip(O, po)]
    rl = f32(1.0 / L)
    return [f32(x * rl) for x in O]
