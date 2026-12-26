# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The frame of the generator (sync.py, belt.py, phase.py, build.py) on the CPU emulator, 4 GPUs.

  test_frame.py WORKDIR [cut] [whole] [belt] [dense] [fail] [args] [--waitcheck]

cut   cut 1-6 with stubs for every phase but P5: P4 stub copies x_bf16 into ATT, P5 is the real gemm32, P6 stub adds the four AR1 partials
      of row r into x_hidden and empties its inbox row. So P5 and P6 really wait for other CUs and GPUs, PX runs, and afterwards ATT and the
      inboxes must be empty again. Three landing flags, M = 1, 7, 16
belt  cell kinds with a line count that is only known at run time, one and two TDMs a cell, a loader that waits for the C waves: every wave
      stores a checksum of each of its cells
fail  P5 without row 3 of ATT and with a time bound: the kernel must end by itself, mono_err and the records must name P5
dense checksums of all QKV, RT, SU, SD cells of all CUs
whole phases 1-14 with stubs beside P5 and P10: the reset points E1 and E2
args  wrong cut word, M = 0 and M = 17: error of phase 0"""

import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../../kernels/gen")]
import ref
import spec
from mono import belt as BL
from mono import build as B
from mono import lds as L
from mono import phase as P
from mono import regs as R
from mono.asm import S
from mono.boxes import BOX
from mono.sync import Op


class Nop(P.Phase):
    def __init__(self, num):
        self.num, self.name = num, "stub"

    def run(self, a, sy, rf):
        pass


class CopyAtt(Nop):
    """task (row r, head j) = 16 r + j, one a CU: columns 128 j ..+127 of row r of x_bf16 -> ATT, 8 copies"""

    gives = ("ATT",)

    def run(self, a, sy, rf):
        skip = a.newlabel("ca")
        p, x, q = rf.s(2), rf.s(2), rf.s(2)
        r, t = rf.s(), R.T[0]
        v, va, vb = rf.v(4), rf.v(), rf.v()
        a.i(f"s_lshr_b32 {r}, {R.C}, 4")
        a.i(f"s_cmp_ge_u32 {r}, {R.M}")
        a.br("scc1", skip)
        a.i(f"s_cmp_lg_u32 {R.W}, 0")
        a.br("scc1", skip)
        sy.karg(x, "x_bf16")
        a.wait0("km")
        a.smul(t, r, 16384)
        a.add64(x, x, t)
        a.smul(t, R.N, 256)
        a.add64(x, x, t)
        a.i(f"v_lshrrev_b32_e32 {va}, 1, {R.VLANE}")  # lane: block lane >> 1, half lane & 1
        a.i(f"v_and_b32_e32 {vb}, 1, {R.VLANE}")
        a.i(f"v_lshlrev_b32_e32 {va}, 9, {va}")
        a.i(f"v_lshl_add_u32 {va}, {vb}, 4, {va}")
        a.exec_(0xFFFF)
        a.load(v, R.VL16, x, 0, "x")
        a.need("x")
        a.smul(t, r, 32)
        a.i("s_sleep 100")
        o = BOX["ATT"].addr(a, p, block=(R.N, 8, 0))
        a.add64(p, p, t)
        for k in range(8):
            a.store(va, v, p, o + k * BOX["ATT"].stride["copy"], "DEV")
        a.exec_(-1)
        a.label(skip)
        rf.free(p, x, q, r, v, va, vb)

    def resets(self, a, sy, rf, point, rows, par):
        if point == "PX":  # wave w: blocks 16 w .. +15 of copy K, by the 32 CUs with this K: CU >> 3 = 0
            no = a.newlabel("cr")
            a.i(f"s_cmp_ge_u32 {R.C}, 8")
            a.br("scc1", no)
            sy.reset(BOX["ATT"], [dict(copy=R.K, block=(R.W, 16, 0))], n=16, lane="tile", exec=R.XT)  # noqa: C408
            a.label(no)


class SumAr1(Nop):
    needs = ("AR1",)

    def run(self, a, sy, rf):
        skip = a.newlabel("sa")
        a.i(f"s_cmp_ge_u32 {R.C}, {R.M}")
        a.br("scc1", skip)
        box, mine, xh = BOX["AR1"], rf.s(8), rf.s(2)
        q, p, t = rf.s(2), rf.s(2), R.T[0]
        v, va, y, vb = rf.v(64, 2), rf.v(), rf.v(8, 2), rf.v()
        sy.karg(mine, "inbox")
        sy.karg(xh, "x_hidden")
        a.wait0("km")
        a.i(f"s_lshl_b32 {t}, {R.RANK}, 1")  # own inbox pointer
        for d in range(4):
            a.i(f"s_cmp_eq_u32 {R.RANK}, {d}")
            for i in range(2):
                a.i(f"s_cselect_b32 {q[i]}, {mine[2 * d + i]}, {q[i]}")
        a.i(f"v_lshrrev_b32_e32 {va}, 2, {R.VLANE}")  # lane: stripe lane >> 2, 16 bytes lane & 3
        a.i(f"v_and_b32_e32 {vb}, 3, {R.VLANE}")
        a.i(f"v_mul_u32_u24_e32 {va}, 0x{box.stride['c']:x}, {va}")
        a.i(f"v_lshl_add_u32 {va}, {vb}, 4, {va}")
        o = box.addr(a, p, base=q, par=R.PAR, c=(R.W, 32, 0))
        a.smul(t, R.C, 64)  # row = CU: row group C >> 3 (512 B) and row C & 7 (64 B)
        a.add64(p, p, t)
        sy.poll(
            [
                Op(v.sub(4 * (4 * g + i), 4), va, p, o + g * box.stride["src"] + 8 * i * box.stride["c"], "SYS")
                for g in range(4)
                for i in range(4)
            ],
            self.site(1),
        )
        a.smul(t, R.C, 32768)
        a.add64(xh, xh, t)
        a.smul(t, R.W, 4096)
        a.add64(xh, xh, t)
        for i in range(4):
            for k in range(4):
                for h in range(2):
                    e = "v_lshlrev_b32_e32 {}, 16, {}" if h == 0 else "v_and_b32_e32 {}, 0xffff0000, {}"
                    a.i(e.format(y[2 * k + h], v[4 * i + k]))
                    for g in range(1, 4):
                        a.i(e.format(R.VS[0], v[4 * (4 * g + i) + k]))
                        a.i(f"v_add_f32_e32 {y[2 * k + h]}, {y[2 * k + h]}, {R.VS[0]}")
            a.i(f"v_lshlrev_b32_e32 {vb}, 5, {R.VLANE}")
            a.store(vb, y.sub(0, 4), xh, 1024 * i, "DEV")
            a.store(vb, y.sub(4, 4), xh, 1024 * i + 16, "DEV")
        for k in range(4):
            a.i(f"v_mov_b32_e32 {R.VS[k]}, -1")
        for g in range(4):
            for i in range(4):
                a.store(va, R.VS, p, o + g * box.stride["src"] + 8 * i * box.stride["c"], "DEV")
        a.label(skip)
        rf.free(mine, xh, q, p, v, va, y, vb)


class KvStub:
    """(C & 3) + 1 lines, cells of 16 x 512 B from the QKV matrix: row 128 (C + 7 line) + 16 k"""

    name, lines = "KV", R.LKV

    def entry(self, a, rf):
        a.i(f"s_and_b32 {R.LKV}, {R.C}, 3")
        a.sadd(R.LKV, R.LKV, 1)

    def load(self, b):
        a, rf = b.a, b.rf
        ptr, i, at = rf.s(2), rf.s(), S(R.T[0], 2)
        b.sync.ltab(ptr, "wqkv")
        a.wait0("km")
        a.smov(b.D1[5], 16384)
        a.smov(i, 0)
        loop = a.newlabel("kv")
        a.label(loop)

        def issue():
            t = R.T[2]
            a.smul(t, i, 7)
            a.i(f"s_add_co_u32 {t}, {t}, {R.C}")
            a.i(f"s_lshl3_add_u32 {t}, {t}, {R.W}")
            a.smul(t, t, 16 * 16384)
            a.i(f"s_and_b32 {t}, {t}, 0x1ffffff")
            a.add64(at, ptr, t)
            b.tdm(at, b.D1)

        b.step(self, i, issue, 1, 1, (BL.Dense.LAST,))
        a.sadd(i, i, 1)
        a.i(f"s_cmp_lt_u32 {i}, {self.lines}")
        a.br("scc1", loop)
        rf.free(ptr, i)


class W1Stub:
    """NEX = 5 lines; cell k of line i: two runs of 4 KiB at 64 KiB distance"""

    name, lines = "W1", R.NEX

    def load(self, b):
        a, rf = b.a, b.rf
        b.land()
        b.sync.spin(L.CNT["T8CNT"], 8, 0xF10)
        a.smov(R.NEX, 5)
        ptr, i, d1, at = rf.s(2), rf.s(), rf.s(8), S(R.T[0], 2)
        b.sync.ltab(ptr, "wqkv")
        b.shape(d1, 256, 16, 256, 0)
        a.wait0("km")
        a.smov(i, 0)
        loop = a.newlabel("w1")
        a.label(loop)

        def issue():
            t = R.T[2]
            a.smul(t, i, 1 << 21)
            a.add64(at, ptr, t)
            a.smul(t, R.W, 1 << 17)
            a.add64(at, at, t)
            a.smul(t, R.C, 256)
            a.add64(at, at, t)
            b.tdm(at, d1)
            a.add64(at, at, 1 << 16)
            b.tdm(at, d1, 4096)

        b.step(self, i, issue, 1, 2, (4092, 8188))
        a.sadd(i, i, 1)
        a.i(f"s_cmp_lt_u32 {i}, {self.lines}")
        a.br("scc1", loop)
        rf.free(ptr, i, d1)


class BeltPhase(Nop):
    cells = ("KV", "WO", "W1")

    def sums(self, a, sy, rf, kind, lines, box, two):
        i, base, acc, x, va = rf.s(), rf.s(2), rf.v(4), rf.v(4), rf.v()
        a.smov(i, 0)
        loop = a.newlabel("bp")
        a.label(loop)
        cell = sy.take(kind, i)
        if two:
            a.i(f"v_add_nc_u32_e32 {va}, {cell.base}, {R.VL16}")
            offs = [512 * k for k in range(16)]
        else:
            BL.row_addr(a, va, cell)
            offs = [64 * k + 16 * (k >> 2) + 32 * h for k in range(8) for h in range(2)]
        for n, o in enumerate(offs):
            a.ds_load(x if n else acc, va, o, "c")
            a.dneed("c")
            if n:
                for k in range(4):
                    a.i(f"v_mul_lo_u32 {acc[k]}, {acc[k]}, 3")
                    a.i(f"v_add_nc_u32_e32 {acc[k]}, {acc[k]}, {x[k]}")
        sy.release(cell)
        t = R.T[4]
        a.i(f"s_lshl3_add_u32 {t}, {R.C}, {i}")
        a.i(f"s_lshl3_add_u32 {t}, {t}, {R.W}")
        a.smul(t, t, 512)
        a.add64(base, R.WS, t)
        a.add64(base, base, BOX[box].at)
        a.store(R.VL16, acc, base, 0, "DEV")
        a.sadd(i, i, 1)
        a.i(f"s_cmp_lt_u32 {i}, {lines}")
        a.br("scc1", loop)
        rf.free(i, base, acc, x, va)

    def run(self, a, sy, rf):
        self.sums(a, sy, rf, "KV", R.LKV, "SPP", False)
        for g in range(2):  # nobody needs these: they only have to pass
            sy.release(sy.take("WO", g))
        a.smov(R.NEX, 5)
        sy.arrive("T8CNT")
        self.sums(a, sy, rf, "W1", R.NEX, "QPP", True)


class DensePhase(BeltPhase):
    """every dense cell of the CU: slot 0..7 = the lines below, a wave each; k = wave & mask"""

    cells = ("QKV", "RT", "SU", "SD")
    LINES = (
        ("QKV", 0, 7),
        ("QKV", 1, 7),
        ("QKV", 2, 3),
        ("RT", 0, 1),
        ("SU", 0, 7),
        ("SU", 1, 7),
        ("SD", 0, 7),
        ("SD", 1, 7),
    )

    def run(self, a, sy, rf):
        base, acc, x, va, k, t = rf.s(2), rf.v(4), rf.v(4), rf.v(), rf.s(), R.T[0]
        for j, (kind, line, mask) in enumerate(self.LINES):
            a.i(f"s_and_b32 {k}, {R.W}, {mask}")
            cell = sy.take(kind, line, k=k)
            BL.row_addr(a, va, cell)
            for n in range(16):
                a.ds_load(x if n else acc, va, 64 * (n >> 1) + 16 * (n >> 3) + 32 * (n & 1), "c")
                a.dneed("c")
                for i in range(4 if n else 0):
                    a.i(f"v_mul_lo_u32 {acc[i]}, {acc[i]}, 3")
                    a.i(f"v_add_nc_u32_e32 {acc[i]}, {acc[i]}, {x[i]}")
            sy.release(cell)
            a.i(f"s_lshl_b32 {t}, {R.C}, 6")
            a.i(f"s_add_co_u32 {t}, {t}, {R.W}")
            a.sadd(t, t, 8 * j)
            a.smul(t, t, 512)
            a.add64(base, R.WS, t)
            a.add64(base, base, BOX["SPP"].at)
            a.store(R.VL16, acc, base, 0, "DEV")
        rf.free(base, acc, x, va, k)


def cellsum(w, stride, row, at, mul=np.array([3 ** (15 - n) & 0xFFFFFFFF for n in range(16)], np.uint32)[:, None]):  # noqa: B008
    """what the belt phases compute of 16 rows x 512 B: w = matrix as dwords, stride = dwords a row, at = first byte of the columns"""
    x, lane = np.stack([w[(row + i) * stride + at // 4 :][:128] for i in range(16)]), np.arange(32)
    parts = np.stack(
        [
            x[lane & 15][lane[:, None], ((n >> 1) * 64 + 32 * (n & 1) + 16 * (lane >> 4))[:, None] // 4 + np.arange(4)]
            for n in range(16)
        ]
    )
    return (parts.reshape(16, -1) * mul).sum(0, dtype=np.uint32)


def t_dense(work, wc):
    ok, rng = True, np.random.default_rng(5)
    W = {
        n: rng.integers(0, 1 << 32, s, np.uint32)
        for n, s in (
            ("wqkv", 2560 * 4096),
            ("gate", 256 * 4096),
            ("shared_up", 2048 * 4096),
            ("shared_dn", 8192 * 1024),
        )
    }
    mod = types.ModuleType("mono.densestub")
    mod.PHASES = {5: DensePhase(5)}
    sys.modules[mod.__name__] = mod
    keep, P.MODULES[5] = P.MODULES[5], "densestub"
    for flag in ("readback", "plain", "barrier"):
        img = f"{work}/dense_{flag}.bin"
        B.build(P.Cfg((5, 5), flag), img)
        m = spec.Mono(f"{work}/dense_{flag}", M=7, ngpu=1, flags=2)
        m.weights(W)
        got = (
            m.run(img, phases=(5, 5), dump=["SPP"])
            .raw("SPP")
            .view(np.uint32)
            .reshape(-1)[: 256 * 8 * 8 * 128]
            .reshape(256, 8, 8, 128)
        )
        bad = {}
        for c in range(256):
            n, h = c & 15, c >> 4
            for w in range(8):
                want = [cellsum(W["wqkv"], 4096, 128 * n + 16 * w, 1024 * h + 512 * g) for g in range(2)]
                want.append(cellsum(W["wqkv"], 4096, 2048 + 32 * n + 16 * (w & 1), 1024 * h + 512 * (w >> 1 & 1)))
                want.append(cellsum(W["gate"], 4096, 16 * n, 1024 * h + 512 * (w & 1)))
                want += [cellsum(W["shared_up"], 4096, 128 * n + 16 * w, 1024 * h + 512 * g) for g in range(2)]
                want += [cellsum(W["shared_dn"], 1024, 32 * c + 16 * g, 512 * w) for g in range(2)]
                for j, x in enumerate(want):
                    if (got[c, j, w] != x).any():
                        bad[DensePhase.LINES[j][:2]] = bad.get(DensePhase.LINES[j][:2], 0) + 1
        print("ok  " if not bad else "FAIL", f"dense kinds {flag}: wrong cells {bad}")
        ok &= not bad
        if wc:
            ok &= m.waitcheck(img) == 0
    P.MODULES[5] = keep
    return ok


def stubs():
    for n in (1, 2, 3):
        m = types.ModuleType(f"mono.{P.MODULES[n]}")
        m.PHASES = {n: Nop(n)}
        sys.modules[m.__name__] = m
    for n, c in ((4, CopyAtt), (6, SumAr1)):
        m = types.ModuleType(f"mono.{P.MODULES[n]}")
        m.PHASES = {n: c(n)}
        sys.modules[m.__name__] = m


def weights(rng):
    return [ref.bf(rng.standard_normal((ref.H, ref.ATT), np.float32) / 90) for _ in range(4)]


def t_cut(work, wc):
    ok, rng = True, np.random.default_rng(1)
    W = weights(rng)
    for i, flag in enumerate(("readback", "plain", "barrier")):
        img = f"{work}/cut_{flag}.bin"
        B.build(P.Cfg((1, 6), flag), img)
        for M in (7, 1, 16) if i == 0 else (7,):
            m = spec.Mono(f"{work}/cut_{flag}_{M}", M=M, ngpu=4, seq=6 + i, flags=2)
            x = ref.bf(rng.standard_normal((M, 8192), np.float32))
            for g in range(4):
                m.weights({"wo": W[g]}, g=g)
            m.put("x_bf16", x, nan=True)
            r = m.run(img, phases=(1, 6), dump=["AR1", "ATT", "END", "x_hidden"])
            want = ref.fsum([ref.unbf(ref.gemm32(x[:, :2048], W[g])) for g in range(4)])
            hid = [r.get("x_hidden", g=g) for g in range(4)]
            good = spec.check(f"cut A {flag} M={M}: sum of 4 GPUs", hid[0], want, rel=0.012, abs_=6e-3)
            good &= all(h.tobytes() == hid[0].tobytes() for h in hid)
            for g in range(4):
                good &= (r.raw("ATT", g) == 0xFFFF).all() and (
                    np.fromfile(r.outs[("inbox", g)], np.uint16) == 0xFFFF
                ).all()
                good &= (r.raw("END", g)[:, :M] == (m.seq & 0x7FFFFFFF)).all()
            print(
                "ok  " if good else "FAIL",
                f"cut A {flag} M={M}: 4 GPUs identical, ATT and inboxes empty again, END = seq",
            )
            ok &= bool(good)
        if wc:
            ok &= m.waitcheck(img) == 0
    return ok


class Clean(Nop):
    """stands for P1 and P7 of the whole layer: the counter, then the reset point"""

    def __init__(self, num, counter, point):
        super().__init__(num)
        self.counter, self.point = counter, point

    def run(self, a, sy, rf):
        sy.arrive(self.counter)
        self.reset_point(a, sy, rf, self.point)
        sy.drain("D1")


class Mark(Clean):
    """resets: CU 16 r + h, wave 0, r < rows: piece `num` of QPP [r][h] (E1), of SPP [r][num][h] (E2); parity bit in T8"""

    def __init__(self, num, *clean):
        super().__init__(num, *(clean or (None, None)))
        if not clean:
            self.run = lambda a, sy, rf: None

    def resets(self, a, sy, rf, point, rows, par):
        no, r = a.newlabel("mk"), rf.s()
        a.i(f"s_lshr_b32 {r}, {R.C}, 4")
        a.i(f"s_cmp_ge_u32 {r}, {rows}")
        a.br("scc1", no)
        a.i(f"s_cmp_lg_u32 {R.W}, 0")
        a.br("scc1", no)
        if point == "E1":
            sy.reset(BOX["QPP"], [dict(piece=self.num, row=r, h=R.N)])  # noqa: C408
        else:
            sy.reset(BOX["SPP"], [dict(row=r, n=self.num, h=R.N)])  # noqa: C408
        sy.reset(BOX["T8"], [dict(par=par, copy=self.num & 7, row=(r, 1, 32))], exec=0xF)  # noqa: C408
        a.label(no)
        rf.free(r)


def t_whole(work, wc):
    """phases 1-14 with stubs beside P5 and P10: which phases E1 and E2 call, with which rows and parity; both gemm32 in one image"""
    ok, rng, keep = True, np.random.default_rng(4), dict(P.MODULES)
    for n in P.MODULES:
        if n not in (5, 10):
            m = types.ModuleType(f"mono.whole{n}")
            m.PHASES = {n: Mark(n, "T8CNT", "E1") if n == 1 else Mark(n, "XINCNT", "E2") if n == 7 else Mark(n)}
            sys.modules[m.__name__] = m
            P.MODULES[n] = f"whole{n}"
    img = f"{work}/whole.bin"
    B.build(P.Cfg((1, 14)), img)
    P.MODULES.update(keep)
    W, W2 = weights(rng), weights(rng)
    for M, prev, seq in ((7, 3, 6), (2, 16, 9)):
        m = spec.Mono(f"{work}/whole_{M}", M=M, M_prev=prev, ngpu=4, seq=seq, flags=2)
        x, z = (ref.bf(rng.standard_normal((M, ref.ATT), np.float32)) for _ in range(2))
        for g in range(4):
            m.weights({"wo": W[g], "shared_dn": W2[g]}, g=g)
            for name in ("QPP", "SPP", "T8"):
                m.box(name, g)[...] = 0
        m.put("ATT", x)
        m.put("MID", z)
        r = m.run(img, phases=(1, 14), dump=["AR1", "AR2a", "QPP", "SPP", "T8"])
        good = True
        for d in range(4):
            for g in range(4):
                good &= spec.check(
                    f"P5 {g} -> {d}",
                    ref.unbf(r.get("AR1", g=g, dst=d)),
                    ref.unbf(ref.gemm32(x, W[g])),
                    rel=0.012,
                    abs_=2e-3,
                    show=False,
                )
                good &= spec.check(
                    f"P10 {g} -> {d}",
                    ref.unbf(r.get("AR2a", g=g, dst=d)),
                    ref.unbf(ref.gemm32(z, W2[g])),
                    rel=0.012,
                    abs_=2e-3,
                    show=False,
                )
            q, s, t = (r.raw(n, d).view(np.uint32) for n in ("QPP", "SPP", "T8"))
            wq, wsp, wt = (np.zeros_like(v) for v in (q, s, t))
            other = seq & 1 ^ 1
            for n in (7, 8, 9, 11, 12, 13):  # E1: rows of the layer before
                wq[n, :prev] = 0xFFFFFFFF
                wt[other, n & 7, 32 : 32 + prev] = 0xFFFFFFFF
            for n, rows, par in ((1, M, seq & 1), (2, M, seq & 1), (3, M, seq & 1), (4, M, seq & 1), (8, prev, other)):
                wsp[:rows, n] = 0xFFFFFFFF
                wt[par, n & 7, 32 : 32 + rows] = 0xFFFFFFFF
            good &= (q == wq).all() and (s == wsp).all() and (t == wt).all()
        print(
            "ok  " if good else "FAIL",
            f"1-14 M={M} M_prev={prev} seq={seq}: 32 inbox pieces, E1 / E2 reset what they should and nothing else",
        )
        ok &= bool(good)
        if wc:
            ok &= m.waitcheck(img) == 0
    return ok


def t_belt(work, wc):
    ok, rng = True, np.random.default_rng(3)
    w = rng.integers(0, 1 << 32, 2560 * 4096, np.uint32)
    m5 = types.ModuleType("mono.beltstub")
    m5.PHASES, m5.CELLS = {5: BeltPhase(5)}, [KvStub(), W1Stub()]
    sys.modules[m5.__name__] = m5
    keep, P.MODULES[5] = P.MODULES[5], "beltstub"
    mul = np.array([3 ** (15 - n) & 0xFFFFFFFF for n in range(16)], np.uint32)[:, None]
    lane = np.arange(32)
    for flag in ("readback", "plain", "barrier"):
        for flags in (0, 2) if flag == "plain" else (2,):
            img = f"{work}/belt_{flag}.bin"
            B.build(P.Cfg((5, 5), flag), img)
            m = spec.Mono(f"{work}/belt_{flag}{flags}", M=7, ngpu=1, flags=flags)
            m.weights({"wqkv": w, "wo": w[: 4096 * 2048]})
            r = m.run(img, phases=(5, 5), dump=["SPP", "QPP"])
            kv = r.raw("SPP").view(np.uint32).reshape(256, 8, 8, 128)
            w1 = r.raw("QPP").view(np.uint32).reshape(-1)[: 256 * 8 * 8 * 128].reshape(256, 8, 8, 128)
            bad = 0
            for c in range(256):
                for k in range(8):
                    for i in range((c & 3) + 1):
                        x = w[(((c + 7 * i) * 8 + k) * 16 * 16384 & 0x1FFFFFF) // 4 :][: 16 * 4096].reshape(16, 4096)[
                            :, :128
                        ]
                        parts = np.stack(
                            [
                                x[lane & 15][
                                    lane[:, None],
                                    ((n >> 1) * 64 + 32 * (n & 1) + 16 * (lane >> 4))[:, None] // 4 + np.arange(4),
                                ]
                                for n in range(16)
                            ]
                        )
                        bad += (kv[c, i, k] != (parts.reshape(16, -1) * mul).sum(0, dtype=np.uint32)).any()
                    for i in range(5):
                        at = (i << 21) + (k << 17) + 256 * c
                        x = np.concatenate([w[(at + (j << 16)) // 4 :][:1024] for j in range(2)]).reshape(16, 128)
                        bad += (w1[c, i, k] != (x * mul).sum(0, dtype=np.uint32)).any()
            print("ok  " if not bad else "FAIL", f"belt {flag} flags {flags}: {bad} cells with wrong data")
            ok &= not bad
            if wc:
                ok &= m.waitcheck(img) == 0
    P.MODULES[5] = keep
    return ok


def t_fail(work, wc):
    rng = np.random.default_rng(2)
    img = f"{work}/fail.bin"
    B.build(P.Cfg((5, 5)), img)
    m = spec.Mono(f"{work}/fail", M=7, ngpu=1, seq=1, flags=2, bound=20_000_000)
    m.weights({"wo": weights(rng)[0]})
    m.put("ATT", ref.bf(rng.standard_normal((7, ref.ATT), np.float32)))
    m.box("ATT")[:, 0, :, 3] = 0xFFFF
    r = m.run(img, phases=(5, 5), dump=["AR1"], expect_err=True, timeout=120)
    rec = r.records()
    late = [x for x in rec if x[3][1] >> 16]
    good = (
        r.err == 0x90000000 | m.il << 8 | 5
        and late
        and all(x[3][0] >> 4 == 5 and x[3][1] & 0xFFFF == m.il for x in rec)
    )
    print(
        "ok  " if good else "FAIL",
        f"missing row: mono_err {r.err:#x}, {len(rec)} records, {len(late)} of waves whose own wait ended, first {rec[:1]}",
    )
    return bool(good)


def t_args(work, wc):
    img, ok = f"{work}/args.bin", True
    B.build(P.Cfg((5, 5)), img)
    for name, kw, ph in (("cut word", dict(M=7), (5, 6)), ("M = 17", dict(M=17), (5, 5)), ("M = 0", dict(M=0), (5, 5))):  # noqa: C408
        m = spec.Mono(f"{work}/args", ngpu=1, **{**kw, "M": kw["M"] or 1})
        m.M = kw["M"]
        r = m.run(img, phases=ph, dump=[], expect_err=True, timeout=60)
        good = r.err == 0x90000000 | m.il << 8
        print(
            "ok  " if good else "FAIL",
            f"wrong {name}: mono_err {r.err:#x}, site {r.records()[0][3][0] if r.err else None}",
        )
        ok &= good
    return ok


if __name__ == "__main__":
    work, names = (
        sys.argv[1],
        [x for x in sys.argv[2:] if x[0] != "-"] or ["cut", "whole", "belt", "dense", "fail", "args"],
    )
    os.makedirs(work, exist_ok=True)
    stubs()
    res = [
        dict(cut=t_cut, whole=t_whole, belt=t_belt, dense=t_dense, fail=t_fail, args=t_args)[n](  # noqa: C408
            work, "--waitcheck" in sys.argv
        )
        for n in names
    ]
    print("PASS" if all(res) else "FAIL")
    sys.exit(not all(res))
