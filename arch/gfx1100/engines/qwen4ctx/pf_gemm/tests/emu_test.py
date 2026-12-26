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
Layouts come from the generator, not from a copy here: the einfo buffer and its M-tile lists from
pfgen.EINFO_BYTES / EINFO_TILES, output row strides from the manifest's cfg "ldy". Outputs start as NaN or a fill
byte, and whatever the dispatched workgroups do not own must still hold it afterwards.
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
        L.pf_ref_tiles.argtypes = [P, I, P]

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

    def tiles(self, ei, bm):
        """The M-tile list for tile height bm: (e, first slot, rows, 0) per tile."""
        out = (ctypes.c_uint32 * (4 * sum(ei[1::2])))()
        n = self.L.pf_ref_tiles((ctypes.c_uint32 * 512)(*ei), bm, out)
        return [tuple(out[4 * i : 4 * i + 4]) for i in range(n)]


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


def check_close(tag, got, ref, bnd, tol, extra_nan_ok=False):
    worst = 0.0
    nbad = 0
    for g, r, b in zip(got, ref, bnd):
        if math.isnan(g):
            nbad += 1
            continue
        e = abs(g - r) / (b + 1e-30)
        worst = max(worst, e)
        if abs(g - r) > tol * b + 1e-30:
            nbad += 1
    return worst, nbad


def alloc_y(mem, cfg, C):
    """NaN-filled f32 outputs of a dense or bf16 kernel, laid out as the engine does. Per segment (kernarg address,
    buffer base, floats per row, first column): one [C][N] matrix each, or with cfg "ldy" one buffer of ldy-byte
    rows that holds the segments side by side (prefill_qwen4.asm pf_hc_mix_body, pf_qsa_index_gemv)."""
    segs, ld = cfg["segs"], cfg.get("ldy", 0) // 4
    if not ld:
        bases = [mem.alloc(NANB * (C * n), "Y%d" % i) for i, (_, n) in enumerate(segs)]
        return [(b, b, n, 0) for b, (_, n) in zip(bases, segs)]
    if sum(n for _, n in segs) > ld:
        raise SystemExit("%s: the segments do not fit a row of %d floats" % (cfg["name"], ld))
    base = mem.alloc(NANB * (C * ld), "Y")
    return [(base + 4 * c, base, ld, c) for c in (sum(n for _, n in segs[:i]) for i in range(len(segs)))]


def stray(mem, ys, C, own):
    """Outputs that are no longer NaN outside own[buffer base], the columns of the tiles that ran."""
    bad = 0
    for base, ld in sorted({(y[1], y[2]) for y in ys}):
        Yg = readf(mem, base, C * ld)
        skip = own.get(base, set())
        bad += sum(Yg[m * ld + c] == Yg[m * ld + c] for c in range(ld) if c not in skip for m in range(C))
    return bad


Q8_FILL = b"\xff" * 40


def stray_q8(Hb, ran):
    """Q8_1 blocks of an H buffer that started as Q8_FILL, at offsets not in ran, that no longer hold it."""
    return sum(Hb[o : o + 40] != Q8_FILL for o in range(0, len(Hb), 40) if o not in ran)


def einfo_image(ref, ei, cmax, fill=0):
    """The einfo buffer pf_gemm_moe_group leaves for the routing ei (pfgen.EINFO_TILES): the expert table, then
    per M-tile height the tile count and the tile list; every other byte is fill. A list is given room for the
    most tiles a chunk of cmax rows can have, and no field may reach the next one or the end of the buffer."""
    fields = [(0, 2048, struct.pack("<512I", *ei))]  # (offset, bytes reserved, content)
    for bm, o in pfgen.EINFO_TILES.items():
        tl = ref.tiles(ei, bm)
        fields.append((o["cnt"], 4, struct.pack("<I", len(tl))))
        fields.append((o["list"], 16 * pfgen.moe_max_tiles(cmax, bm), b"".join(struct.pack("<4I", *t) for t in tl)))
    img = bytearray([fill]) * pfgen.EINFO_BYTES
    end = 0
    for off, room, data in sorted(fields):
        if off < end or len(data) > room or off + room > len(img):
            raise SystemExit("einfo layout: the field at 0x%x overlaps its neighbour or leaves the buffer" % off)
        img[off : off + len(data)] = data
        end = off + room
    return bytes(img)


# ------------------------------------------------------------------------------------------------
def test_dense(name, man, text, ref, rng, quick):
    cfg = man["cfg"]
    K, segs, TM, CMAX = cfg["K"], cfg["segs"], cfg["TM"], cfg["CMAX"]
    epi = cfg["epi"]
    BM = 16 * TM
    MB = CMAX // BM
    C = BM + 9 if BM + 9 <= CMAX else CMAX - 7  # one full M-block and one partial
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
        H = mem.alloc(Q8_FILL * (C * (segs[0][1] // 32)), "H")
        vals.update(W0=Ws[0][3], W1=Ws[1][3], Y0=H, Y1=0)
    else:
        Ys = alloc_y(mem, cfg, C)
        for i, (f, n, W, wa) in enumerate(Ws):
            vals["W%d" % i] = wa
            vals["Y%d" % i] = Ys[i][0]
    emu = pfemu.Emu(text, mem)
    ka = pack_kargs(man, vals)
    NT = man["notes"]["NT"]
    # choose tiles: first, last, each segment start/end
    tiles = {0, NT - 1}
    starts = {0}
    BN = 64 if epi == "swiglu" else 64 * cfg["TN"]
    t0 = 0
    if epi != "swiglu":
        for f, n in segs:
            nt = (n + BN - 1) // BN
            tiles |= {t0, t0 + nt - 1}
            starts.add(t0)
            t0 += nt
    if quick:
        tiles = starts | {NT - 1}  # every segment once, and the last tile
    mbs = sorted({0, (C - 1) // BM})
    wgs = [t * MB + mb for t in sorted(tiles) for mb in mbs]
    emu.dispatch(ka, 128, wgs, order=OPTS["order"])
    # also one WG beyond C (must exit without writing)
    if MB > (C - 1) // BM + 1:
        emu.dispatch(ka, 128, [min(tiles) * MB + MB - 1], order=OPTS["order"])
    worst, nbad, ncheck = 0.0, 0, 0
    if epi == "swiglu":
        f, n, Wg, _ = Ws[0]
        Wu = Ws[1][2]
        rb = pfgen.rowbytes(f, K)
        Hb = bytes(mem.region(H))
        ran = set()  # offsets of the Q8_1 blocks the dispatched workgroups own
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
                    ran.add(o)
                    b_, w_ = check_q8_block(G[m][sl], U[m][sl], GB[m][sl], UB[m][sl], 0, Hb, o)
                    nbad += b_
                    worst = max(worst, w_)
                    ncheck += 32
        nbad += stray_q8(Hb, ran)
        return worst, nbad, ncheck, len(wgs)
    own = {}
    for i, (f, n, W, wa) in enumerate(Ws):
        rb = pfgen.rowbytes(f, K)
        _, base, ld, col0 = Ys[i]
        Yg = readf(mem, base, C * ld)
        segt0 = sum((nn + BN - 1) // BN for _, nn in segs[:i])
        segt1 = segt0 + (n + BN - 1) // BN
        for t in range(segt0, segt1):
            if t not in tiles:
                continue
            c0, c1 = (t - segt0) * BN, min(n, (t - segt0) * BN + BN)
            own.setdefault(base, set()).update(range(col0 + c0, col0 + c1))
            R = ref.mm(X, C, K, TID[f], W[c0 * rb : c1 * rb], c1 - c0)
            B = ref.mm(X, C, K, TID[f], W[c0 * rb : c1 * rb], c1 - c0, absv=True)
            for m in range(C):
                got = Yg[m * ld + col0 + c0 : m * ld + col0 + c1]
                w_, b_ = check_close(name, got, R[m], B[m], 1e-5)
                worst = max(worst, w_)
                nbad += b_
                ncheck += c1 - c0
    nbad += stray(mem, Ys, C, own)  # tiles that did not run, row padding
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
    Ws, Ys = [], alloc_y(mem, cfg, C)
    for i, (f, n) in enumerate(segs):
        W = struct.pack(
            "<%dH" % (n * K),
            *[(struct.unpack("<I", struct.pack("<f", rng.uniform(-0.05, 0.05)))[0] >> 16) for _ in range(n * K)],
        )
        Ws.append((n, W))
        vals["W%d" % i] = mem.alloc(W, "W%d" % i)
        vals["Y%d" % i] = Ys[i][0]
    emu = pfemu.Emu(text, mem)
    ka = pack_kargs(man, vals)
    NT = man["notes"]["NT"]
    tiles = sorted(set([0, NT - 1] + ([] if quick else [len(range(0, segs[0][1], 64))])))
    tiles = [t for t in tiles if t < NT]
    mbs = [0, (C - 1) // BM]
    emu.dispatch(ka, 128, [t * MB + mb for t in tiles for mb in mbs], order=OPTS["order"])
    worst, nbad, ncheck = 0.0, 0, 0
    t0 = 0
    own = {}
    for i, (n, W) in enumerate(Ws):
        nt = n // 64
        _, base, ld, col0 = Ys[i]
        Yg = readf(mem, base, C * ld)
        for t in tiles:
            if not (t0 <= t < t0 + nt):
                continue
            c0 = (t - t0) * 64
            own.setdefault(base, set()).update(range(col0 + c0, col0 + c0 + 64))
            Wt = W[c0 * K * 2 : (c0 + 64) * K * 2]
            R = ref.mm_bf16(X, C, K, Wt, 64)
            # bound: sum |x w|
            wv = struct.unpack("<%dH" % (64 * K), Wt)
            for m in range(C):
                xr = xs[m * K : (m + 1) * K]
                for cc in range(64):
                    b = sum(abs(xr[k] * pfemu.bf2f(wv[cc * K + k])) for k in range(K))
                    g = Yg[m * ld + col0 + c0 + cc]
                    if math.isnan(g) or abs(g - R[m][cc]) > 4e-5 * b:
                        nbad += 1
                    worst = max(worst, abs(g - R[m][cc]) / (b + 1e-30) if not math.isnan(g) else 1)
                    ncheck += 1
        t0 += nt
    nbad += stray(mem, Ys, C, own)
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


def test_moe(name, man, text, ref, rng, quick):
    cfg = man["cfg"]
    mode, K, f, CMAX = cfg["mode"], cfg["K"], cfg["segs"][0][0], cfg["CMAX"]
    C = 48
    hot = 7
    ids, w = routing(C, rng, hot=hot, hot_n=40)  # expert 7: 40+ rows -> full M-tiles and a short last one
    ei, st, sw, _ts = ref.group(ids, w, C)
    one = next(e for e in range(256) if ei[2 * e + 1] == 1)
    tl = ref.tiles(ei, man["notes"]["BM"])  # the list this kernel reads; workgroup = (tile, N-tile)
    mem = pfemu.Mem()
    NE = 512 if mode == "gu" else 2048
    rb = pfgen.rowbytes(f, K)
    # weights for all 256 experts would be large; allocate the full tensor but fill only tested experts:
    # the two above and the expert of the last tile, which a kernel reading too small a tile count skips
    exps = list(dict.fromkeys([hot, one, tl[-1][0]]))
    bytearray(256 * NE * rb) if mode == "dn" else None
    tensors = []
    for g in range(2 if mode == "gu" else 1):
        buf = bytearray(256 * NE * rb)
        for e in exps:
            buf[e * NE * rb : (e + 1) * NE * rb] = rand_matrix(f, NE, K, rng)
        tensors.append(bytes(buf))
    # past its count a list holds a fill, as the engine's buffer holds the tiles of an earlier layer there:
    # a kernel that runs such an entry faults on it
    ea = mem.alloc(einfo_image(ref, ei, CMAX, 0xA5), "einfo")
    if mode == "gu":
        xs = [rng.uniform(-2, 2) for _ in range(C * K)]
        X = ref.quant(xs)
        xa = mem.alloc(X, "X")
        H = mem.alloc(Q8_FILL * (C * 8 * 16 + 64), "H")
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
    wgs = [i * NT + t for i, tile in enumerate(tl) if tile[0] in exps for t in nts]
    emu.dispatch(ka, 128, wgs, order=OPTS["order"])
    # the grid is max_tiles * NT workgroups: those past the list must exit without writing
    emu.dispatch(ka, 128, [len(tl) * NT, man["notes"]["max_tiles"] * NT - 1], order=OPTS["order"])
    worst, nbad, ncheck = 0.0, 0, 0
    if mode == "gu":
        Hb = bytes(mem.region(H))
        ran = set()  # offsets of the Q8_1 blocks the dispatched workgroups own
        for e in exps:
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
                        ran.add(o)
                        b_, w_ = check_q8_block(G[m][sl], U[m][sl], GB[m][sl], UB[m][sl], 0, Hb, o)
                        nbad += b_
                        worst = max(worst, w_)
                        ncheck += 32
        nbad += stray_q8(Hb, ran)
        return worst, nbad, ncheck, len(wgs)
    Yg = readf(mem, Yp, C * 8 * 2048)
    for e in exps:
        off, cnt = ei[2 * e], ei[2 * e + 1]
        for t in nts:
            c0 = t * 64
            Wt = tensors[0][e * NE * rb + c0 * rb : e * NE * rb + (c0 + 64) * rb]
            Hs = Hq[off * (K // 32 * 40) : (off + cnt) * (K // 32 * 40)]
            R = ref.mm(Hs, cnt, K, TID[f], Wt, 64)
            B = ref.mm(Hs, cnt, K, TID[f], Wt, 64, absv=True)
            for m in range(cnt):
                ws = sw[off + m]
                got = Yg[(off + m) * 2048 + c0 : (off + m) * 2048 + c0 + 64]
                w_, b_ = check_close(name, got, [r * ws for r in R[m]], [b * ws for b in B[m]], 1e-5)
                worst = max(worst, w_)
                nbad += b_
                ncheck += 64
    # nothing written outside the tested experts' slots and the N-tiles that ran
    tested = set()
    for e in exps:
        tested |= set(range(ei[2 * e], ei[2 * e] + ei[2 * e + 1]))
    cols = {c for t in nts for c in range(64 * t, 64 * t + 64)}
    for s in range(C * 8):
        row = Yg[s * 2048 : (s + 1) * 2048]
        nbad += sum(not math.isnan(v) for c, v in enumerate(row) if not (s in tested and c in cols))
    return worst, nbad, ncheck, len(wgs)


def test_group(name, man, text, ref, rng, quick):
    CMAX = man["cfg"]["CMAX"]
    C = CMAX - 3
    ids, w = routing(C, rng, hot=3, hot_n=C // 2)
    ei, st, sw, ts = ref.group(ids, w, C)
    mem = pfemu.Mem()
    fill = 0xA5  # the kernel writes the expert table, the tile counts and the tiles; the rest must stay
    vals = {
        "topk_ids": mem.alloc(struct.pack("<%dI" % (C * 8), *ids)),
        "topk_w": mem.alloc(struct.pack("<%df" % (C * 8), *w)),
        "C": C,
        "einfo": mem.alloc(bytes([fill]) * pfgen.EINFO_BYTES),
        "slot_tok": mem.alloc(bytearray(4 * C * 8)),
        "slot_w": mem.alloc(bytearray(4 * C * 8)),
        "tok_slot": mem.alloc(bytearray(4 * C * 8)),
    }
    emu = pfemu.Emu(text, mem)
    emu.dispatch(pack_kargs(man, vals), 1024, [0], order=OPTS["order"])
    g = lambda k, n, fmt="I": list(struct.unpack("<%d%s" % (n, fmt), bytes(mem.region(vals[k]))[: 4 * n]))
    nbad = (
        (bytes(mem.region(vals["einfo"])) != einfo_image(ref, ei, CMAX, fill))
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
    vals = {
        "out": mem.alloc(NANB * (C * 2048)),
        "Ypair": mem.alloc(struct.pack("<%df" % len(yp), *yp)),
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
        fn = {
            "dense": test_dense,
            "bf16": test_bf16,
            "gu": test_moe,
            "dn": test_moe,
            "group": test_group,
            "combine": test_combine,
            "dot": test_dot,
        }[mode]
        rng = random.Random(zlib.crc32(name.encode()) + int(os.environ.get("PF_SEED", "0")))
        try:
            worst, nbad, ncheck, nwg = fn(name, m, text, ref, rng, quick)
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
