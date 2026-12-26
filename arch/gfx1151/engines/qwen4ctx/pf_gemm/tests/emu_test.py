#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""emu_test.py - run every pf_* kernel's assembly in the CPU emulator (gen/pfemu.py) on chosen workgroups
and compare against the float64 references in pf_ref.c (via ctypes). CPU only.

Usage: emu_test.py <build dir> <libpfref.so> [kernel-name-substring ...] [--plant] [--rev] [--quick]
  --plant  mutate each kernel's text (one DPP lane index, or one constant) and require the test to FAIL
  --rev    run the waves of each workgroup in reverse order between barriers (exposes missing barriers)
Tolerances: iu8 kernels |y - ref| <= 1e-5 * sum_k |x_k w_k| (f32 epilogue sums; the int8 dots are exact);
bf16 kernels 4e-5 * sum|x w| (x split into two bf16: |x - hi - lo| <= 2^-16 |x|); SwiGLU+Q8_1 output within
half a quantization step plus 1e-4 of the block max; integer outputs (grouping) exact.
f16 activation stores (pfgen.py f16_sat: out16 rows, routed and shared-expert H, f16 Ypair) are compared with the
reference clamped to [-65504, 65504] (f16_sat / f16_sat_tol below); in range the check is the unclamped one.
"""

import ctypes
import json
import math
import os
import random
import re
import struct
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "gen"))
from pathlib import Path

import pfemu
import pfgen

NANB = struct.pack("<I", 0x7FC00000)
TID = {"Q4_0": 2, "Q8_0": 8, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "IQ4_XS": 23}


class Ref:
    def __init__(self, so):
        L = ctypes.CDLL(so)
        self.L = L
        P, I, _D = ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_double)
        L.pf_quant_q8_1.argtypes = [P, P, I]
        L.pf_ref_mm_q8.argtypes = [P, I, I, I, P, I, P, I]
        L.pf_ref_mm_q8_abs.argtypes = [P, I, I, I, P, I, P, I]
        L.pf_ref_mm_bf16.argtypes = [P, I, I, P, I, P, I]
        L.pf_deq_q8_1.argtypes = [P, P, I]
        L.pf_ref_group.argtypes = [P, P, I, P, P, P, P]
        L.pf_dequant_row.argtypes = [I, P, P, I]

    def quant(self, xs):
        n = len(xs)
        src = (ctypes.c_float * n)(*xs)
        out = (ctypes.c_uint8 * (n // 32 * 40))()
        self.L.pf_quant_q8_1(src, out, n)
        return bytes(out)

    def mm(self, X, C, K, t, W, N, absv=False):
        Y = (ctypes.c_double * (C * N))()
        xb = ctypes.create_string_buffer(X, len(X))
        wb = ctypes.create_string_buffer(W, len(W))
        (self.L.pf_ref_mm_q8_abs if absv else self.L.pf_ref_mm_q8)(xb, C, K, t, wb, N, Y, N)
        return [list(Y[m * N : (m + 1) * N]) for m in range(C)]

    def mm_bf16(self, X, C, K, W, N):
        Y = (ctypes.c_double * (C * N))()
        xb = ctypes.create_string_buffer(X, len(X))
        wb = ctypes.create_string_buffer(W, len(W))
        self.L.pf_ref_mm_bf16(xb, C, K, wb, N, Y, N)
        return [list(Y[m * N : (m + 1) * N]) for m in range(C)]

    def group(self, ids, w, C):
        ib = (ctypes.c_uint32 * (C * 8))(*ids)
        wb = (ctypes.c_float * (C * 8))(*w)
        ei = (ctypes.c_uint32 * 512)()
        st = (ctypes.c_uint32 * (C * 8))()
        sw = (ctypes.c_float * (C * 8))()
        ts = (ctypes.c_uint32 * (C * 8))()
        self.L.pf_ref_group(ib, wb, C, ei, st, sw, ts)
        return list(ei), list(st), list(sw), list(ts)


def silu(g):
    return g / (1 + math.exp(-g)) if g > -700 else 0.0


def check_q8_block(G, U, GB, UB, base, Hb, o):
    """One Q8_1 block of h = silu(g)*u against float64. G/U: refs, GB/UB: sum|x w| bounds (32 each).
    The kernel's h carries the f32 GEMM error (<= 1e-5 of the bound) times d(h)/dg, d(h)/du; its block
    scale follows its own amax, so the budget is half a step + eh_i + max(eh) (scale shift)."""
    hd = [silu(G[i]) * U[i] for i in range(32)]
    eh = [1e-5 * (1.1 * GB[i] * abs(U[i]) + abs(silu(G[i])) * UB[i]) + 1e-6 * abs(hd[i]) for i in range(32)]
    d, s = struct.unpack_from("<ff", Hb, o)
    q = struct.unpack_from("<32b", Hb, o + 8)
    amax = max(abs(v) for v in hd)
    meh = max(eh)
    bad, worst = 0, 0.0
    if abs(d - amax / 127) > 1e-6 * amax + meh / 127 + 1e-30:
        bad += 1
    if s != pfemu.rf(d * float(sum(q))):
        bad += 1
    for i in range(32):
        e = abs(d * q[i] - hd[i])
        if e > 0.5001 * d + eh[i] + meh:
            bad += 1
        worst = max(worst, e / (amax + 1e-30))
    return bad, worst


def f16b(x):
    return struct.pack("<e", x)


def rand_blocks(t, nblk, rng):
    bb = pfgen.FMT[t]["bb"]
    out = bytearray(rng.getrandbits(8) for _ in range(nblk * bb))
    for i in range(nblk):
        b = i * bb
        if t in ("Q4_0", "Q8_0"):
            out[b : b + 2] = f16b(rng.uniform(-0.02, 0.02))
        elif t == "IQ4_XS":
            out[b : b + 2] = f16b(rng.uniform(-0.0005, 0.0005))
        elif t in ("Q4_K", "Q5_K"):
            out[b : b + 2] = f16b(rng.uniform(1e-4, 4e-3))
            out[b + 2 : b + 4] = f16b(rng.uniform(1e-4, 4e-3))
        elif t == "Q6_K":
            out[b + 208 : b + 210] = f16b(rng.uniform(1e-4, 2e-3))
    return bytes(out)


def rand_matrix(t, N, K, rng):
    return rand_blocks(t, N * K // pfgen.FMT[t]["qk"], rng)


def pack_kargs(man, vals):
    buf = bytearray(man["karg_size"])
    for off, size, name in man["kargs"]:
        if name == "pad":
            continue
        struct.pack_into("<Q" if size == 8 else "<I", buf, off, vals[name])
    return bytes(buf)


def readf(mem, base, n):
    return list(struct.unpack("<%df" % n, bytes(mem.region(base)[: 4 * n])))


class Fail(Exception):
    pass


F16_MAX = 65504.0  # the largest finite f16


def f16_sat(x):
    """pfgen.py's f16_sat on a float64 reference: the kernels clamp an f16 activation to the finite f16 range
    [-65504, 65504] before v_cvt_f16_f32, so an out-of-range value is stored as the range end, not as inf."""
    return min(max(x, -F16_MAX), F16_MAX)  # x first: a NaN reference stays NaN


def f16_sat_tol(x, tol):
    """Tolerance of a store through f16_sat against the reference f16_sat(x), where tol bounds the error of the
    unclamped value x (f32 arithmetic and f16 rounding). In range it is tol. For x beyond the range by d the
    kernel's f32 value, within tol of x, is clamped to the range end (stored exactly) or lies less than tol - d
    inside it: the tolerance is tol - d, and 0 (exactly +-65504) once d >= tol."""
    d = abs(x) - F16_MAX
    return max(0.0, tol - d) if d > 0 else tol


def check_close(tag, got, ref, bnd, tol, extra_nan_ok=False, sat=False):
    """sat: got was stored through pfgen.py's f16_sat (f16 outputs)."""
    worst = 0.0
    nbad = 0
    for g, r, b in zip(got, ref, bnd):
        if math.isnan(g):
            nbad += 1
            continue
        t = tol * b
        if sat:
            t = f16_sat_tol(r, t)
            r = f16_sat(r)
        e = abs(g - r) / (b + 1e-30)
        worst = max(worst, e)
        if abs(g - r) > t + 1e-30:
            nbad += 1
    return worst, nbad


# ------------------------------------------------------------------------------------------------
def wg_id(man, t, mb, MB):
    """workgroup id of (tile t, M-block mb): build_dense16's banded order (notes "gm"), else M-block fastest."""
    GM = man["notes"].get("gm") or MB
    NT = man["notes"].get("NT", 0)
    return ((mb // GM) * NT + t) * GM + mb % GM


def test_dense(name, man, text, ref, rng, quick, c_override=None):
    cfg = man["cfg"]
    K, segs, TM, CMAX = cfg["K"], cfg["segs"], cfg["TM"], cfg["CMAX"]
    h16 = man["notes"].get("mode") == "h16"  # dense f16: 128-column tiles, f16 rounding tolerance
    epi = cfg.get("epi", "f32")
    BM = 16 * TM
    MB = CMAX // BM
    C = BM + 9 if BM + 9 <= CMAX else CMAX - 7  # one full M-block and one partial
    if c_override:
        C = c_override
    mem = pfemu.Mem()
    xs = [rng.uniform(-2, 2) * (8.0 if rng.random() < 0.02 else 1.0) for _ in range(C * K)]
    X = ref.quant(xs)
    xa = mem.alloc(X, "X")
    vals = {"X": xa, "C": C}
    Ws, Ys = [], []
    for i, (f, n) in enumerate(segs):
        W = rand_matrix(f, n, K, rng)
        wa = mem.alloc(W, "W%d" % i)
        Ws.append((f, n, W, wa))
    if epi == "swiglu":
        H = mem.alloc(bytearray(C * (segs[0][1] // 32) * 40), "H")
        vals.update(W0=Ws[0][3], W1=Ws[1][3], Y0=H, Y1=0)
    else:
        for i, (f, n, W, wa) in enumerate(Ws):
            ya = mem.alloc(NANB * (C * n), "Y%d" % i)
            Ys.append(ya)
            vals["W%d" % i] = wa
            vals["Y%d" % i] = ya
    emu = pfemu.Emu(text, mem)
    ka = pack_kargs(man, vals)
    NT = man["notes"]["NT"]
    # choose tiles: first, last, each segment start/end
    tiles = {0, NT - 1}
    BN = 128 if h16 else 64 if epi == "swiglu" else 64 * cfg["TN"]
    t0 = 0
    if epi != "swiglu":
        for f, n in segs:
            nt = (n + BN - 1) // BN
            tiles |= {t0, t0 + nt - 1}
            t0 += nt
    if quick:
        tiles = set(sorted(tiles)[:2])
    mbs = sorted({0, (C - 1) // BM})
    wgs = [wg_id(man, t, mb, MB) for t in sorted(tiles) for mb in mbs]
    emu.dispatch(ka, 128, wgs, order=OPTS["order"])
    # also one WG beyond C (must exit without writing)
    if MB > (C - 1) // BM + 1:
        emu.dispatch(ka, 128, [wg_id(man, min(tiles), MB - 1, MB)], order=OPTS["order"])
    worst, nbad, ncheck = 0.0, 0, 0
    if epi == "swiglu":
        f, n, Wg, _ = Ws[0]
        Wu = Ws[1][2]
        rb = pfgen.rowbytes(f, K)
        Hb = bytes(mem.region(H))
        for t in sorted(tiles):
            c0, c1 = t * 64, min(n, t * 64 + 64)
            G = ref.mm(X, C, K, TID[f], Wg[c0 * rb : c1 * rb], c1 - c0)
            U = ref.mm(X, C, K, TID[f], Wu[c0 * rb : c1 * rb], c1 - c0)
            GB = ref.mm(X, C, K, TID[f], Wg[c0 * rb : c1 * rb], c1 - c0, absv=True)
            UB = ref.mm(X, C, K, TID[f], Wu[c0 * rb : c1 * rb], c1 - c0, absv=True)
            for m in range(C):
                for blk in range((c1 - c0) // 32):
                    sl = slice(32 * blk, 32 * blk + 32)
                    o = m * (n // 32) * 40 + (c0 // 32 + blk) * 40
                    b_, w_ = check_q8_block(G[m][sl], U[m][sl], GB[m][sl], UB[m][sl], 0, Hb, o)
                    nbad += b_
                    worst = max(worst, w_)
                    ncheck += 32
        return worst, nbad, ncheck, len(wgs)
    for i, (f, n, W, wa) in enumerate(Ws):
        rb = pfgen.rowbytes(f, K)
        o16 = man["cfg"].get("out16", False)  # f16 output rows (pf_gemm_h16o_*)
        if o16:
            Yg = [pfemu.h2f(v) for v in struct.unpack("<%dH" % (C * n), bytes(mem.region(Ys[i]))[: 2 * C * n])]
        else:
            Yg = readf(mem, Ys[i], C * n)
        segt0 = sum((nn + BN - 1) // BN for _, nn in segs[:i])
        segt1 = segt0 + (n + BN - 1) // BN
        for t in range(segt0, segt1):
            c0, c1 = (t - segt0) * BN, min(n, (t - segt0) * BN + BN)
            if t not in tiles and o16:
                continue  # f16 rows: NaN-fill check does not apply (pf_gpu checks rows past C)
            if t not in tiles:
                # untouched: still NaN
                for m in range(C):
                    for cc in range(c0, c1):
                        if Yg[m * n + cc] == Yg[m * n + cc]:
                            nbad += 1
                continue
            R = ref.mm(X, C, K, TID[f], W[c0 * rb : c1 * rb], c1 - c0)
            B = ref.mm(X, C, K, TID[f], W[c0 * rb : c1 * rb], c1 - c0, absv=True)
            for m in range(C):
                got = Yg[m * n + c0 : m * n + c1]
                w_, b_ = check_close(name, got, R[m], B[m], 2e-3 if h16 else 1e-5, sat=o16)
                worst = max(worst, w_)
                nbad += b_
                ncheck += c1 - c0
    return worst, nbad, ncheck, len(wgs)


def test_bf16(name, man, text, ref, rng, quick):
    cfg = man["cfg"]
    K, segs, CMAX = cfg["K"], cfg["segs"], cfg["CMAX"]
    BM, MB = 32, CMAX // 32
    C = 41
    mem = pfemu.Mem()
    xs = [rng.uniform(-3, 3) for _ in range(C * K)]
    X = struct.pack("<%df" % len(xs), *xs)
    xa = mem.alloc(X, "X")
    vals = {"X": xa, "C": C}
    Ws, Ys = [], []
    for i, (f, n) in enumerate(segs):
        W = struct.pack(
            "<%dH" % (n * K),
            *[(struct.unpack("<I", struct.pack("<f", rng.uniform(-0.05, 0.05)))[0] >> 16) for _ in range(n * K)],
        )
        Ws.append((n, W))
        vals["W%d" % i] = mem.alloc(W, "W%d" % i)
        Ys.append(mem.alloc(NANB * (C * n), "Y%d" % i))
        vals["Y%d" % i] = Ys[-1]
    emu = pfemu.Emu(text, mem)
    ka = pack_kargs(man, vals)
    NT = man["notes"]["NT"]
    tiles = sorted(set([0, NT - 1] + ([] if quick else [len(range(0, segs[0][1], 64))])))
    tiles = [t for t in tiles if t < NT]
    mbs = [0, (C - 1) // BM]
    emu.dispatch(ka, 128, [wg_id(man, t, mb, MB) for t in tiles for mb in mbs], order=OPTS["order"])
    worst, nbad, ncheck = 0.0, 0, 0
    t0 = 0
    for i, (n, W) in enumerate(Ws):
        nt = n // 64
        Yg = readf(mem, Ys[i], C * n)
        for t in tiles:
            if not (t0 <= t < t0 + nt):
                continue
            c0 = (t - t0) * 64
            Wt = W[c0 * K * 2 : (c0 + 64) * K * 2]
            R = ref.mm_bf16(X, C, K, Wt, 64)
            # bound: sum |x w|
            wv = struct.unpack("<%dH" % (64 * K), Wt)
            for m in range(C):
                xr = xs[m * K : (m + 1) * K]
                for cc in range(64):
                    b = sum(abs(xr[k] * pfemu.bf2f(wv[cc * K + k])) for k in range(K))
                    g = Yg[m * n + c0 + cc]
                    if math.isnan(g) or abs(g - R[m][cc]) > 4e-5 * b:
                        nbad += 1
                    worst = max(worst, abs(g - R[m][cc]) / (b + 1e-30) if not math.isnan(g) else 1)
                    ncheck += 1
        t0 += nt
    return worst, nbad, ncheck, len(tiles) * len(mbs)


def routing(C, rng, hot=None, hot_n=0):
    ids, w = [], []
    for t in range(C):
        used = set()
        if hot is not None and t < hot_n:
            used.add(hot)
        while len(used) < 8:
            used.add(rng.randrange(256))
        lst = list(used)
        rng.shuffle(lst)
        ids += lst
        ww = [rng.random() for _ in range(8)]
        sm = sum(ww)
        w += [x / sm for x in ww]
    return ids, w


def sigma4(c):
    return (c & ~3) | ((c & 1) << 1) | ((c >> 1) & 1)


def h16(b):
    return pfemu.h2f(b)


def test_moe16(name, man, text, ref, rng, quick):
    """f16 MoE kernels: hgu (Q8_1 X -> H f16 in sigma column order) and hdn (H f16 -> Ypair f32).
    Tolerance: A and W rounded to f16 once each (2^-11) -> 2e-3 of sum|x w| (gu also f16 output: + 1e-3 |h|);
    dn 1.5e-3 of sum|h w| times the routing weight."""
    cfg = man["cfg"]
    mode, K, f = cfg["mode"], cfg["K"], cfg["fmt"]
    gu = mode == "hgu"
    C = 48
    hot = 7
    ids, w = routing(C, rng, hot=hot, hot_n=40)  # expert 7: 40+ rows -> nT = 3
    ei, st, sw, _ts = ref.group(ids, w, C)
    one = next(e for e in range(256) if ei[2 * e + 1] == 1)
    zero = next((e for e in range(256) if ei[2 * e + 1] == 0), None)
    mem = pfemu.Mem()
    NE = 512 if gu else 2048
    rb = pfgen.rowbytes(f, K)
    exps = [hot, one] + ([zero] if zero is not None else [])
    tensors = []
    for g in range(2 if gu else 1):
        buf = bytearray(256 * NE * rb)
        for e in exps:
            buf[e * NE * rb : (e + 1) * NE * rb] = rand_matrix(f, NE, K, rng)
        tensors.append(bytes(buf))
    ea = mem.alloc(struct.pack("<512I", *ei), "einfo")
    NAN16 = b"\xff\xff"
    if gu:
        xs = [rng.uniform(-2, 2) for _ in range(C * K)]
        X = ref.quant(xs)
        H = mem.alloc(NAN16 * ((C * 8 + 64) * 512), "H")
        sta = mem.alloc(struct.pack("<%dI" % (C * 8 + 64), *(st + [0] * 64)), "slot_tok")
        vals = {
            "X": mem.alloc(X, "X"),
            "C": C,
            "Wgate": mem.alloc(tensors[0]),
            "Wup": mem.alloc(tensors[1]),
            "H": H,
            "einfo": ea,
            "slot_tok": sta,
        }
    else:
        hv = [pfemu.f2h(rng.uniform(-1, 1)) for _ in range(C * 8 * K)]
        ha = mem.alloc(struct.pack("<%dH" % len(hv), *hv), "H")
        # NaN canary: f32 NaN, or all-ones (f16 NaN) for the f16 Ypair kernels
        Yp = mem.alloc(b"\xff" * (2 * C * 8 * 2048) if "_y16" in name else NANB * (C * 8 * 2048), "Ypair")
        swa = mem.alloc(struct.pack("<%df" % (C * 8 + 64), *(sw + [0.0] * 64)), "slot_w")
        vals = {"H": ha, "C": C, "Wdown": mem.alloc(tensors[0]), "Ypair": Yp, "einfo": ea, "slot_w": swa}
    emu = pfemu.Emu(text, mem)
    NT = man["notes"]["NT"]
    nts = [0, NT - 1] if not quick else [NT - 1]
    wgs = [e * NT + t for e in exps for t in nts]
    emu.dispatch(pack_kargs(man, vals), 128, wgs, order=OPTS["order"])
    worst, nbad, ncheck = 0.0, 0, 0
    TIDf = TID[f]
    if gu:
        Hb = bytes(mem.region(H))
        hval = lambda s_, p_: h16(struct.unpack_from("<H", Hb, 2 * (s_ * 512 + p_))[0])
        tested = set()
        for e in exps[:2]:
            off, cnt = ei[2 * e], ei[2 * e + 1]
            Xg = b"".join(X[st[s_] * (K // 32 * 40) : (st[s_] + 1) * (K // 32 * 40)] for s_ in range(off, off + cnt))
            for t in nts:
                c0 = t * 64
                Wg = tensors[0][e * NE * rb + c0 * rb : e * NE * rb + (c0 + 64) * rb]
                Wu = tensors[1][e * NE * rb + c0 * rb : e * NE * rb + (c0 + 64) * rb]
                G, U = ref.mm(Xg, cnt, K, TIDf, Wg, 64), ref.mm(Xg, cnt, K, TIDf, Wu, 64)
                GB, UB = ref.mm(Xg, cnt, K, TIDf, Wg, 64, absv=True), ref.mm(Xg, cnt, K, TIDf, Wu, 64, absv=True)
                for m in range(cnt):
                    for j in range(64):
                        g, u = G[m][j], U[m][j]
                        hr = silu(g) * u
                        got = hval(off + m, c0 + sigma4(j))
                        sg = 1 / (1 + math.exp(-g)) if g > -700 else 0.0
                        bnd = 2e-3 * (1.1 * abs(u) * GB[m][j] + abs(g * sg) * UB[m][j]) + 1e-3 * abs(hr)
                        bnd = f16_sat_tol(hr, bnd)  # the kernel stores f16_sat(h)
                        e_ = abs(got - f16_sat(hr)) if not math.isnan(got) else math.inf
                        worst = max(worst, e_ / (bnd + 1e-30))
                        nbad += not (e_ <= bnd + 1e-30)
                        ncheck += 1
                    tested |= {(off + m, c0 + j) for j in range(64)}
        # untouched: every other (slot, col) of H must still be the NaN canary
        for s_ in range(C * 8):
            for p_ in range(512):
                if (s_, p_) not in tested and not any(  # noqa: SIM102
                    ei[2 * e] <= s_ < ei[2 * e] + ei[2 * e + 1] and (p_ // 64) in nts for e in exps
                ):
                    if Hb[2 * (s_ * 512 + p_) : 2 * (s_ * 512 + p_) + 2] != NAN16:
                        nbad += 1
        return worst, nbad, ncheck, len(wgs)
    y16 = "_y16" in name  # f16 Ypair (2^-11 output rounding: tolerance 2e-3)
    if y16:
        raw = bytes(mem.region(Yp))[: 2 * C * 8 * 2048]
        Yg = [h16(v) for v in struct.unpack("<%dH" % (C * 8 * 2048), raw)]
    else:
        Yg = readf(mem, Yp, C * 8 * 2048)
    hb = struct.pack("<%dH" % len(hv), *hv)  # noqa: F841
    for e in exps:
        off, cnt = ei[2 * e], ei[2 * e + 1]
        if cnt == 0:
            continue
        for t in nts:
            c0 = t * 128
            Wt = tensors[0][e * NE * rb + c0 * rb : e * NE * rb + (c0 + 128) * rb]
            # dequantized weights via the Q8_1 reference with a one-hot X would be slow; use H as Q8_1-free
            # float64: R[m][n] = sum_k h[m][sigma(k)] * W[n][k]
            Wd = deq_rows(ref, f, Wt, 128, K)
            for m in range(cnt):
                hrow = [h16(hv[(off + m) * K + sigma4(q)]) for q in range(K)]
                ws = sw[off + m]
                for n in range(128):
                    r = sum(a * b for a, b in zip(hrow, Wd[n]))
                    b = sum(abs(a * b) for a, b in zip(hrow, Wd[n]))
                    got = Yg[(off + m) * 2048 + c0 + n]
                    yr, tol = r * ws, (2e-3 if y16 else 1.5e-3) * b * ws
                    if y16:  # f16 Ypair: the kernel stores f16_sat(y)
                        tol = f16_sat_tol(yr, tol)
                        yr = f16_sat(yr)
                    e_ = abs(got - yr) if not math.isnan(got) else math.inf
                    worst = max(worst, e_ / (b * ws + 1e-30))
                    nbad += not (e_ <= tol + 1e-30)
                    ncheck += 1
    tested = set()
    for e in exps:
        tested |= set(range(ei[2 * e], ei[2 * e] + ei[2 * e + 1]))
    for s_ in range(C * 8):
        row = Yg[s_ * 2048 : (s_ + 1) * 2048]
        for n in range(2048):
            written = s_ in tested and (n // 128) in nts
            if written != (not math.isnan(row[n])):
                nbad += 1
    return worst, nbad, ncheck, len(wgs)


def test_dense16x(name, man, text, ref, rng, quick, c_override=None):
    """h16 shared-expert kernels: epi swiglu (Q8_1 X -> H f16 [C][512] in sigma order, the moe_hgu
    bound) and a16 (H f16 sigma order -> Y f32, 1.5e-3 of sum|h w| as moe_hdn). Rows past C untouched."""
    cfg = man["cfg"]
    K, segs, TM, CMAX = cfg["K"], cfg["segs"], cfg["TM"], cfg["CMAX"]
    sw_ = cfg.get("epi") == "swiglu"
    BM = 16 * TM
    MB = CMAX // BM
    C = BM + 9 if BM + 9 <= CMAX else CMAX - 7
    if c_override:
        C = c_override
    mem = pfemu.Mem()
    f = segs[0][0]
    rb = pfgen.rowbytes(f, K)
    NAN16 = b"\xff\xff"
    Ws = [rand_matrix(f, n, K, rng) for _, n in segs]
    vals = {"C": C}
    for i, W in enumerate(Ws):
        vals["W%d" % i] = mem.alloc(W, "W%d" % i)
    if sw_:
        xs = [rng.uniform(-2, 2) * (8.0 if rng.random() < 0.02 else 1.0) for _ in range(C * K)]
        X = ref.quant(xs)
        vals["X"] = mem.alloc(X, "X")
        H = mem.alloc(NAN16 * (CMAX * 512), "H")
        vals.update(Y0=H, Y1=0)
    else:
        hv = [pfemu.f2h(rng.uniform(-1, 1)) for _ in range(C * K)]
        vals["X"] = mem.alloc(struct.pack("<%dH" % len(hv), *hv), "X")
        n = segs[0][1]
        Y = mem.alloc(NANB * (CMAX * n), "Y0")
        vals["Y0"] = Y
    emu = pfemu.Emu(text, mem)
    NT = man["notes"]["NT"]
    tiles = sorted({0, NT - 1})
    if quick:
        tiles = tiles[:1]
    mbs = sorted({0, (C - 1) // BM})
    wgs = [wg_id(man, t, mb, MB) for t in tiles for mb in mbs]
    emu.dispatch(pack_kargs(man, vals), 128, wgs, order=OPTS["order"])
    if MB > (C - 1) // BM + 1:
        emu.dispatch(pack_kargs(man, vals), 128, [wg_id(man, tiles[0], MB - 1, MB)], order=OPTS["order"])
    worst, nbad, ncheck = 0.0, 0, 0
    if sw_:
        Hb = bytes(mem.region(H))
        hval = lambda r_, p_: h16(struct.unpack_from("<H", Hb, 2 * (r_ * 512 + p_))[0])
        for t in tiles:
            c0 = t * 64
            Wg, Wu = Ws[0][c0 * rb : (c0 + 64) * rb], Ws[1][c0 * rb : (c0 + 64) * rb]
            G, U = ref.mm(X, C, K, TID[f], Wg, 64), ref.mm(X, C, K, TID[f], Wu, 64)
            GB, UB = ref.mm(X, C, K, TID[f], Wg, 64, absv=True), ref.mm(X, C, K, TID[f], Wu, 64, absv=True)
            for m in range(C):
                for j in range(64):
                    g, u = G[m][j], U[m][j]
                    hr = silu(g) * u
                    got = hval(m, c0 + sigma4(j))
                    sg = 1 / (1 + math.exp(-g)) if g > -700 else 0.0
                    bnd = 2e-3 * (1.1 * abs(u) * GB[m][j] + abs(g * sg) * UB[m][j]) + 1e-3 * abs(hr)
                    bnd = f16_sat_tol(hr, bnd)  # the kernel stores f16_sat(h)
                    e_ = abs(got - f16_sat(hr)) if not math.isnan(got) else math.inf
                    worst = max(worst, e_ / (bnd + 1e-30))
                    nbad += not (e_ <= bnd + 1e-30)
                    ncheck += 1
        for r_ in range(CMAX):
            for p_ in range(512):
                written = r_ < C and (p_ // 64) in tiles
                if (Hb[2 * (r_ * 512 + p_) : 2 * (r_ * 512 + p_) + 2] != NAN16) != written:
                    nbad += 1
        return worst, nbad, ncheck, len(wgs)
    n = segs[0][1]
    Yg = readf(mem, Y, CMAX * n)
    for t in tiles:
        c0 = t * 128
        Wd = deq_rows(ref, f, Ws[0][c0 * rb : (c0 + 128) * rb], 128, K)
        for m in range(C):
            hrow = [h16(hv[m * K + sigma4(q)]) for q in range(K)]
            for j in range(128):
                r = sum(a * b for a, b in zip(hrow, Wd[j]))
                b = sum(abs(a * b) for a, b in zip(hrow, Wd[j]))
                got = Yg[m * n + c0 + j]
                e_ = abs(got - r) if not math.isnan(got) else math.inf
                worst = max(worst, e_ / (b + 1e-30))
                nbad += not (e_ <= 1.5e-3 * b + 1e-30)
                ncheck += 1
    for m in range(CMAX):
        for j in range(0, n, 7):
            written = m < C and (j // 128) in tiles
            if written != (not math.isnan(Yg[m * n + j])):
                nbad += 1
    return worst, nbad, ncheck, len(wgs)


def deq_rows(ref, f, W, N, K):
    out = []
    buf = (ctypes.c_double * K)()
    rb = pfgen.rowbytes(f, K)
    for n in range(N):
        rbuf = ctypes.create_string_buffer(W[n * rb : (n + 1) * rb], rb)
        ref.L.pf_dequant_row(TID[f], rbuf, buf, K)
        out.append(list(buf))
    return out


def test_moe(name, man, text, ref, rng, quick):
    cfg = man["cfg"]
    mode, K, f, _CMAX = cfg["mode"], cfg["K"], cfg["segs"][0][0], cfg["CMAX"]
    C = 48
    hot = 7
    ids, w = routing(C, rng, hot=hot, hot_n=40)  # expert 7: 40+ rows -> two M-groups
    ei, st, sw, _ts = ref.group(ids, w, C)
    one = next(e for e in range(256) if ei[2 * e + 1] == 1)
    zero = next((e for e in range(256) if ei[2 * e + 1] == 0), None)
    mem = pfemu.Mem()
    NE = 512 if mode == "gu" else 2048
    rb = pfgen.rowbytes(f, K)
    # weights for all 256 experts would be large; allocate the full tensor but fill only tested experts
    exps = [hot, one] + ([zero] if zero is not None else [])
    bytearray(256 * NE * rb) if mode == "dn" else None
    tensors = []
    for g in range(2 if mode == "gu" else 1):
        buf = bytearray(256 * NE * rb)
        for e in exps:
            buf[e * NE * rb : (e + 1) * NE * rb] = rand_matrix(f, NE, K, rng)
        tensors.append(bytes(buf))
    eib = struct.pack("<512I", *ei)
    ea = mem.alloc(eib, "einfo")
    if mode == "gu":
        xs = [rng.uniform(-2, 2) for _ in range(C * K)]
        X = ref.quant(xs)
        xa = mem.alloc(X, "X")
        H = mem.alloc(bytearray(C * 8 * 16 * 40 + 64 * 40), "H")
        sta = mem.alloc(struct.pack("<%dI" % (C * 8 + 64), *(st + [0] * 64)), "slot_tok")
        vals = {
            "X": xa,
            "C": C,
            "Wgate": mem.alloc(tensors[0]),
            "Wup": mem.alloc(tensors[1]),
            "H": H,
            "einfo": ea,
            "slot_tok": sta,
        }
    else:
        hs = [rng.uniform(-1, 1) for _ in range(C * 8 * K)]
        Hq = ref.quant(hs)
        ha = mem.alloc(Hq, "H")
        Yp = mem.alloc(NANB * (C * 8 * 2048), "Ypair")
        swa = mem.alloc(struct.pack("<%df" % (C * 8 + 64), *(sw + [0.0] * 64)), "slot_w")
        vals = {"H": ha, "C": C, "Wdown": mem.alloc(tensors[0]), "Ypair": Yp, "einfo": ea, "slot_w": swa}
    emu = pfemu.Emu(text, mem)
    ka = pack_kargs(man, vals)
    NT = man["notes"]["NT"]
    nts = [0, NT - 1] if not quick else [0]
    wgs = [e * NT + t for e in exps for t in nts]
    emu.dispatch(ka, 128, wgs, order=OPTS["order"])
    worst, nbad, ncheck = 0.0, 0, 0
    if mode == "gu":
        Hb = bytes(mem.region(H))
        for e in exps[:2]:
            off, cnt = ei[2 * e], ei[2 * e + 1]
            Xg = b"".join(X[st[s] * (K // 32 * 40) : (st[s] + 1) * (K // 32 * 40)] for s in range(off, off + cnt))
            for t in nts:
                c0 = t * 64
                Wg = tensors[0][e * NE * rb + c0 * rb : e * NE * rb + (c0 + 64) * rb]
                Wu = tensors[1][e * NE * rb + c0 * rb : e * NE * rb + (c0 + 64) * rb]
                G = ref.mm(Xg, cnt, K, TID[f], Wg, 64)
                U = ref.mm(Xg, cnt, K, TID[f], Wu, 64)
                GB = ref.mm(Xg, cnt, K, TID[f], Wg, 64, absv=True)
                UB = ref.mm(Xg, cnt, K, TID[f], Wu, 64, absv=True)
                for m in range(cnt):
                    for blk in range(2):
                        sl = slice(32 * blk, 32 * blk + 32)
                        o = (off + m) * 640 + (c0 // 32 + blk) * 40
                        b_, w_ = check_q8_block(G[m][sl], U[m][sl], GB[m][sl], UB[m][sl], 0, Hb, o)
                        nbad += b_
                        worst = max(worst, w_)
                        ncheck += 32
        return worst, nbad, ncheck, len(wgs)
    Yg = readf(mem, Yp, C * 8 * 2048)
    for e in exps:
        off, cnt = ei[2 * e], ei[2 * e + 1]
        for t in nts:
            c0 = t * 64
            Wt = tensors[0][e * NE * rb + c0 * rb : e * NE * rb + (c0 + 64) * rb]
            Hs = Hq[off * (K // 32 * 40) : (off + cnt) * (K // 32 * 40)]
            if cnt == 0:
                continue
            R = ref.mm(Hs, cnt, K, TID[f], Wt, 64)
            B = ref.mm(Hs, cnt, K, TID[f], Wt, 64, absv=True)
            for m in range(cnt):
                ws = sw[off + m]
                got = Yg[(off + m) * 2048 + c0 : (off + m) * 2048 + c0 + 64]
                w_, b_ = check_close(name, got, [r * ws for r in R[m]], [b * ws for b in B[m]], 1e-5)
                worst = max(worst, w_)
                nbad += b_
                ncheck += 64
    # nothing written outside the tested experts' slots
    tested = set()
    for e in exps:
        tested |= set(range(ei[2 * e], ei[2 * e] + ei[2 * e + 1]))
    for s in range(C * 8):
        if s in tested:
            continue
        if any(Yg[s * 2048 + c] == Yg[s * 2048 + c] for c in range(0, 2048, 61)):
            nbad += 1
    return worst, nbad, ncheck, len(wgs)


def test_group(name, man, text, ref, rng, quick):
    C = man["cfg"]["CMAX"] - 3
    ids, w = routing(C, rng, hot=3, hot_n=C // 2)
    ei, st, sw, ts = ref.group(ids, w, C)
    mem = pfemu.Mem()
    vals = {
        "topk_ids": mem.alloc(struct.pack("<%dI" % (C * 8), *ids)),
        "topk_w": mem.alloc(struct.pack("<%df" % (C * 8), *w)),
        "C": C,
        "einfo": mem.alloc(bytearray(2048)),
        "slot_tok": mem.alloc(bytearray(4 * C * 8)),
        "slot_w": mem.alloc(bytearray(4 * C * 8)),
        "tok_slot": mem.alloc(bytearray(4 * C * 8)),
    }
    emu = pfemu.Emu(text, mem)
    emu.dispatch(pack_kargs(man, vals), 1024, [0], order=OPTS["order"])
    g = lambda k, n, fmt="I": list(struct.unpack("<%d%s" % (n, fmt), bytes(mem.region(vals[k]))[: 4 * n]))
    nbad = (
        (g("einfo", 512) != ei)
        + (g("slot_tok", C * 8) != st)
        + (g("tok_slot", C * 8) != ts)
        + (g("slot_w", C * 8, "f") != [pfemu.rf(x) for x in sw])
    )
    return 0.0, nbad, C * 8, 1


def test_combine(name, man, text, ref, rng, quick):
    C = 5
    ids, w = routing(C, rng)
    _ei, _st, _sw, ts = ref.group(ids, w, C)
    mem = pfemu.Mem()
    yp = [pfemu.rf(rng.uniform(-1, 1)) for _ in range(C * 8 * 2048)]
    if name.endswith("_h"):  # f16 Ypair
        yb = [pfemu.f2h(x) for x in yp]
        yp = [pfemu.h2f(x) for x in yb]
        ybuf = struct.pack("<%dH" % len(yb), *yb)
    else:
        ybuf = struct.pack("<%df" % len(yp), *yp)
    vals = {
        "out": mem.alloc(NANB * (C * 2048)),
        "Ypair": mem.alloc(ybuf),
        "tok_slot": mem.alloc(struct.pack("<%dI" % (C * 8), *ts)),
    }
    emu = pfemu.Emu(text, mem)
    emu.dispatch(pack_kargs(man, vals), 256, list(range(C)), order=OPTS["order"])
    got = readf(mem, vals["out"], C * 2048)
    nbad = 0
    for t in range(C):
        for n in range(2048):
            acc = yp[ts[t * 8] * 2048 + n]
            for j in range(1, 8):
                acc = pfemu.rf(acc + yp[ts[t * 8 + j] * 2048 + n])
            nbad += got[t * 2048 + n] != acc
    return 0.0, nbad, C * 2048, C


def test_dot(name, man, text, ref, rng, quick):
    C, K = 3, 2048
    xs = [pfemu.rf(rng.uniform(-2, 2)) for _ in range(C * K)]
    ws = [pfemu.rf(rng.uniform(-0.1, 0.1)) for _ in range(K)]
    mem = pfemu.Mem()
    vals = {
        "y": mem.alloc(NANB * C),
        "X": mem.alloc(struct.pack("<%df" % len(xs), *xs)),
        "w": mem.alloc(struct.pack("<%df" % K, *ws)),
    }
    emu = pfemu.Emu(text, mem)
    emu.dispatch(pack_kargs(man, vals), 32, list(range(C)), order=OPTS["order"])
    got = readf(mem, vals["y"], C)
    nbad, worst = 0, 0.0
    for t in range(C):
        r = sum(xs[t * K + k] * ws[k] for k in range(K))
        b = sum(abs(xs[t * K + k] * ws[k]) for k in range(K))
        e = abs(got[t] - r) / b
        worst = max(worst, e)
        nbad += e > 1e-5
    return worst, nbad, C, C


OPTS = {"order": "fwd"}


def plant(text, name):
    """Mutate one instruction so a correct test must fail."""
    if "row_share:2 " in text:
        return text.replace("row_share:2 ", "row_share:4 ", 1), "DPP row_share:2 -> 4 (one row scale)"
    if "v_bcnt_u32_b32" in text:
        return text.replace("v_bcnt_u32_b32", "v_add_nc_u32", 1), "popcount -> add"
    if "row_xmask:8" in text:
        return text.replace("row_xmask:8", "row_xmask:4", 1), "DPP row_xmask:8 -> 4"
    m = re.search(r"v_wmma_f32_16x16x16_bf16 (v\[\d+:\d+\]), (v\[\d+:\d+\]), (v\[\d+:\d+\]), (v\[\d+:\d+\])", text)
    if m:
        return text.replace(m.group(0), "v_nop", 1), "drop one bf16 WMMA"
    m = re.search(r"v_wmma_f32_16x16x16_f16 (v\[\d+:\d+\]), (v\[\d+:\d+\]), (v\[\d+:\d+\]), (v\[\d+:\d+\])", text)
    if m:
        return text.replace(m.group(0), "v_nop", 1), "drop one f16 WMMA"
    if "global_load_b128" in text:
        i = text.index("v_add_f32_e32")
        return text[:i] + "v_sub_f32_e32" + text[i + len("v_add_f32_e32") :], "add -> sub"
    raise SystemExit("no plant for " + name)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    bdir, so = args[0], args[1]
    filt = args[2:]
    if "--rev" in flags:
        OPTS["order"] = "rev"
    quick = "--quick" in flags
    ref = Ref(so)
    man = json.loads(Path(os.path.join(bdir, "src", "pf_manifest.json")).read_text())
    results = []
    for name in sorted(man):
        if filt and not any(f in name for f in filt):
            continue
        m = man[name]
        text = Path(os.path.join(bdir, "src", name + ".s")).read_text()
        note = ""
        if "--plant" in flags:
            text, note = plant(text, name)
        mode = m["notes"].get("mode")
        if mode == "hcmix":
            continue  # pf_gemm_hc_upmix: GPU-tested bit for bit against its kernel chain (tests/qwen4ctx/gpu_test_pfhc.c)
        if mode == "h16" and (m["notes"].get("a16") or m["notes"].get("epi") == "swiglu_f16"):
            mode = "h16x"
        fn = {
            "h16x": test_dense16x,
            "dense": test_dense,
            "h16": test_dense,
            "bf16": test_bf16,
            "gu": test_moe,
            "dn": test_moe,
            "hgu": test_moe16,
            "hdn": test_moe16,
            "group": test_group,
            "combine": test_combine,
            "dot": test_dot,
        }[mode]
        rng = random.Random(zlib.crc32(name.encode()) + int(os.environ.get("PF_SEED", "0")))
        try:
            worst, nbad, ncheck, nwg = fn(name, m, text, ref, rng, quick)
            BMh = 16 * m["cfg"].get("TM", 0)
            if mode in ("h16", "h16x") and m["cfg"]["CMAX"] <= BMh + 8:
                # one M-block per chunk: also a C = 9 chunk so the nT = 1 code path runs (the plant's target)
                w2, b2, c2, g2 = fn(name, m, text, ref, rng, quick, c_override=9)
                worst, nbad, ncheck, nwg = max(worst, w2), nbad + b2, ncheck + c2, nwg + g2
            ok = nbad == 0
            msg = "checked %d outputs on %d WGs, worst err/bound %.2e, %d bad" % (ncheck, nwg, worst, nbad)
        except pfemu.EmuError as e:
            ok, msg = False, "EMU ERROR: %s" % e
        if "--plant" in flags:
            status = "PLANT CAUGHT" if not ok else "PLANT MISSED"
            ok = not ok
            msg = note + " -> " + msg
        else:
            status = "PASS" if ok else "FAIL"
        print("%-28s %-12s %s" % (name, status, msg), flush=True)
        results.append(ok)
    print("%s: %d/%d" % ("ALL PASS" if all(results) else "SOME FAIL", sum(results), len(results)))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
