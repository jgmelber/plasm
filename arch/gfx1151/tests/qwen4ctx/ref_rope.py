# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""ref_rope.py - float64 references (and an f32 emulation) of k_qsa_qk_rope and k_qsa_iprep.

ref_*: llama.cpp's math in float64 on the same inputs (qsa_common: rms_norm, rope_neox on llama's f32 angle,
f16 rounding where llama stores F16). emu_*: the kernels' f32 operation order, with exact cos/sin of the
reduced angle; used on the CPU to check that check_rope.py's tolerances accept a correct f32 kernel.
Kernel semantics: arch/gfx1201/engines/qwen4/qwen4_ctx.inc section 1."""

import math
import struct

from qsa_common import FREQ, f16, f32, rms_norm, rope_neox

INV2PI64 = struct.unpack("<d", struct.pack("<Q", 0x3FC45F306DC9C883))[0]
EPS32 = f32(1e-6)


def ref_head(x, w, p):
    """RMSNorm(x) * w, then NeoX rope on dims 0..63 at position p (float64)"""
    return rope_neox(rms_norm(x, w), p)


def ref_qk_rope(qfull, kin, vin, qn, kn, p0, nrows):
    """-> qout[r][16*256], gout[r][16*256], kc[r][512], vc[r][512]"""
    qout, gout, kc, vc = [], [], [], []
    for r in range(nrows):
        p = p0 + r
        q, g = [], []
        for h in range(16):
            base = r * 8192 + h * 512
            q += ref_head(qfull[base : base + 256], qn, p)
            g += qfull[base + 256 : base + 512]
        qout.append(q)
        gout.append(g)
        k = []
        for kvh in range(2):
            base = r * 512 + kvh * 256
            k += ref_head(kin[base : base + 256], kn, p)
        kc.append(k)
        vc.append(vin[r * 512 : (r + 1) * 512])
    return qout, gout, kc, vc


def pool_pre(keys):
    """mean of the 4 member raw keys (f16 values as floats), llama's ((k0+k1)+k2)+k3 then * 0.25"""
    return [(((keys[0][d] + keys[1][d]) + keys[2][d]) + keys[3][d]) * 0.25 for d in range(128)]


def ref_iprep(iqk, iqn, ikn, ik_prev, p0, nrows):
    """iqk[r*640 ..], ik_prev {pos: [128 f16 values]} for pos < p0.
    -> iqo[r][512] (f64), ik_new {pos: [128 f16 values]}, ip {j: (pre-rounding f64 [128], f16 [128])}"""
    iqo, ik_new, ip = [], {}, {}
    for r in range(nrows):
        p = p0 + r
        row = iqk[r * 640 : (r + 1) * 640]
        q = []
        for h in range(4):
            q += ref_head(row[h * 128 : (h + 1) * 128], iqn, p)
        iqo.append(q)
        ik_new[p] = [f16(v) for v in row[512:640]]
    allk = dict(ik_prev)
    allk.update(ik_new)
    for r in range(nrows):
        p = p0 + r
        if (p & 3) != 3:
            continue
        j = p >> 2
        pre = ref_head(pool_pre([allk[4 * j + t] for t in range(4)]), ikn, 4 * j)
        ip[j] = (pre, [f16(v) for v in pre])
    return iqo, ik_new, ip


# ---- f32 emulation of the kernels (operation order of qsa_qk_rope.s / qsa_iprep.s) ----


def _fma(a, b, c):
    return f32(a * b + c)


def emu_head(x, w, p):
    n = len(x)
    lanes = []
    for l in range(32):
        acc = f32(x[l] * x[l])
        for k in range(1, n // 32):
            acc = _fma(x[l + 32 * k], x[l + 32 * k], acc)
        lanes.append(acc)
    for m in (16, 8, 4, 2, 1):
        lanes = [f32(lanes[l] + lanes[l ^ m]) for l in range(32)]
    mean = f32(lanes[0] * (1.0 / n))
    sc = f32(1.0 / math.sqrt(f32(mean + EPS32)))
    y = [f32(f32(sc * x[d]) * w[d]) for d in range(n)]
    for i in range(32):
        th = f32(f32(p) * FREQ[i])
        t = th * INV2PI64
        r32 = f32(t - math.floor(t))
        c, s = f32(math.cos(2 * math.pi * r32)), f32(math.sin(2 * math.pi * r32))
        x0, x1 = y[i], y[i + 32]
        t1 = _fma(x0, s, f32(x1 * c))
        y[i] = _fma(x0, c, -f32(x1 * s))
        y[i + 32] = t1
    return y


def emu_qk_rope(qfull, kin, vin, qn, kn, p0, nrows):
    qout, gout, kc, vc = [], [], [], []
    for r in range(nrows):
        p = p0 + r
        q, g = [], []
        for h in range(16):
            base = r * 8192 + h * 512
            q += emu_head(qfull[base : base + 256], qn, p)
            g += qfull[base + 256 : base + 512]
        qout.append(q)
        gout.append(g)
        kc.append(emu_head(kin[r * 512 : r * 512 + 256], kn, p) + emu_head(kin[r * 512 + 256 : r * 512 + 512], kn, p))
        vc.append(vin[r * 512 : (r + 1) * 512])
    return qout, gout, kc, vc


def emu_iprep(iqk, iqn, ikn, ik_prev, p0, nrows):
    """-> iqo, ik_new {pos: f16 list}, ip {j: f16 list}"""
    iqo, ik_new, ip = [], {}, {}
    lds = {}
    for r in range(nrows):
        p = p0 + r
        row = iqk[r * 640 : (r + 1) * 640]
        q = []
        for h in range(4):
            q += emu_head(row[h * 128 : (h + 1) * 128], iqn, p)
        iqo.append(q)
        ik_new[p] = [f16(v) for v in row[512:640]]
        lds[r] = ik_new[p]
    for r in range(nrows):
        p = p0 + r
        if (p & 3) != 3:
            continue
        j = p >> 2
        acc = None
        for t in range(4):
            m = 4 * j + t
            src = lds[m - p0] if m >= p0 else ik_prev[m]
            acc = list(src) if acc is None else [f32(a + b) for a, b in zip(acc, src)]
        acc = [f32(a * 0.25) for a in acc]
        ip[j] = [f16(v) for v in emu_head(acc, ikn, 4 * j)]
    return iqo, ik_new, ip
