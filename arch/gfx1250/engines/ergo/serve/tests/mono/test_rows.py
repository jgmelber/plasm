# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""P6, P14 (tail.py), P7 (front.py), P8 (route.py), P9 (shmid.py) on the CPU emulator against ref.py.

  test_rows.py WORKDIR [tail1] [pair] [cuta] [tail2] [front] [front67] [route] [ties] [extreme] [fused] [fail] [mid] [cutb] [whole] [--M 7,16] [--flag readback]
               [--flags 2] [--seq 5] [--waitcheck]

tail1    P6 on 4 GPUs: x_hidden bit-identical, XF, XF8, inbox row empty again      pair     P5 + P6: the preload under P5, a real exchange
cuta     cut 1-6, P1..P5 stubs: x' goes to x_bf16                                   tail2    P14 on 4 GPUs, a tap layer and a plain one
front    P7 as first phase: x_bf16 -> XF8, LOGP, SPP, XIN and XE in LDS              front67  P6 .. P9 on 4 GPUs: XF, XF8 through memory
route    P8: T8, tables in LDS, AM, NEX for every rank; M rows of random logits     ties     P8 with few different scores: tie order
fused    P7 + P8 against k_cb_router_fused_ergo: same experts, same order (ties, scores of exactly 1.0)
extreme  P8: every pick on GPU 2, 64 active experts there and none on the others     fail     a missing piece in P6, P8, P9, P14
mid      P9                                                                         cutb     cut 7-14, P10..P13 stubs: everything empty at the end
whole    1-14 with stubs: E1 and E2 resets of P7..P9 with M_prev, preload of P14 under P13

The first phase of an image starts with poison (NaN) in all free registers and in the LDS areas that nobody has to clear."""

import argparse
import os
import subprocess
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../../kernels/gen")]
import ref
import spec
from mono import build as B
from mono import front, gemm32, route, shmid, tail
from mono import lds as L
from mono import phase as P
from mono import regs as R
from mono.asm import V
from mono.boxes import BOX
from mono.sync import Op

F32, U32 = np.float32, np.uint32
REAL = {5: gemm32, 6: tail, 7: front, 8: route, 9: shmid, 10: gemm32, 14: tail}
NAN = 0x7FC1DEAD


def poison(a, sy):
    a.c("test: poison")
    for r in (*range(24, 56), *range(60, 98)):
        a.i(f"s_mov_b32 s{r}, 0x{NAN:x}")
    for r in range(4, 252):
        a.i(f"v_mov_b32_e32 v{r}, 0x{NAN:x}")
    # LDS: TAB without RMASK, BANK .. end; wave w takes every 8th KiB
    for lo, hi in ((L.T8W, L.RMASK), (L.PICK, L.T8E + 512), (L.BANK[0].at, L.SIZE)):
        loop, end = a.newlabel("po"), a.newlabel("pe")
        t = R.T[0]
        a.smul(t, R.W, 512)
        a.sadd(t, t, lo)
        a.label(loop)
        a.i(f"s_cmp_ge_u32 {t}, 0x{hi:x}")
        a.br("scc1", end)
        a.i(f"v_add_nc_u32_e32 {R.VS[0]}, {t}, {R.VL16}")
        a.ds_store(R.VS[0], V(4, 4))
        a.wait0("ds")
        a.sadd(t, t, 4096)
        a.br("", loop)
        a.label(end)
    sy.arrive("ATQCNT")
    sy.await_all("ATQCNT", 0xE)


def poisoned(real):
    def run(self, a, sy, rf):
        poison(a, sy)
        type(real).run(self, a, sy, rf)

    o = object.__new__(type("Poisoned" + type(real).__name__, (type(real),), dict(run=run)))  # noqa: C408
    o.__dict__.update(real.__dict__)
    return o


class Nop(P.Phase):
    def __init__(self, num):
        self.num, self.name = num, "stub"

    def run(self, a, sy, rf):
        self.hooks(a, sy, rf)


class First(Nop):
    """stands for P1 of the whole layer: counter and reset point E1"""

    def run(self, a, sy, rf):
        sy.arrive("XINCNT")
        self.reset_point(a, sy, rf, "E1")


class Gate(Nop):
    """stands for a phase whose push the next tail waits for: drains the stores, then waits for all 2048 C waves of the GPU. The inbox comes
    from the test, so without it a fast CU gets to the resets of the tail or of PX before a slow one has read its boxes.
    UPP + 8 KiB * num: one word a wave, empty before the run"""

    def run(self, a, sy, rf):
        p, v = rf.s(2), rf.v(16)
        a.add64(p, R.WS, BOX["UPP"].at + 8192 * self.num)
        a.wait0("store")
        a.i(f"s_lshl_b32 {R.T[0]}, {R.C}, 5")
        a.i(f"s_lshl2_add_u32 {R.T[0]}, {R.W}, {R.T[0]}")
        a.i(f"v_mov_b32_e32 {R.VS[0]}, {R.T[0]}")
        a.i(f"v_mov_b32_e32 {R.VS[1]}, 1")
        a.exec_(1)
        a.store(R.VS[0], R.VS[1], p, 0, "DEV")
        a.exec_(-1)
        for i in range(4):
            sy.poll([Op(v.sub(4 * j, 4), R.VL16, p, 2048 * i + 512 * j) for j in range(4)], self.site(14))
        rf.free(p, v)
        self.hooks(a, sy, rf)


class Dump(Nop):
    """LDS TAB, AMASK, R.NEX / R.AM of every wave, XIN, XE -> UPP [CU][64 KiB]"""

    def run(self, a, sy, rf):
        p, v, t = rf.s(2), rf.v(4), R.T[0]
        a.smul(t, R.C, 65536)
        a.add64(p, R.WS, t)
        a.add64(p, p, BOX["UPP"].at)
        for i, x in enumerate((R.NEX, R.AM[0], R.AM[1], R.W)):
            a.i(f"v_mov_b32_e32 {v[i]}, {x}")
        a.i(f"s_lshl_b32 {t}, {R.W}, 4")
        a.i(f"v_mov_b32_e32 {R.VS[0]}, {t}")
        a.exec_(1)
        a.store(R.VS[0], v, p, 0x2000, "DEV")
        a.exec_(-1)
        end = a.newlabel("du")
        a.i(f"s_cmp_lg_u32 {R.W}, 0")
        a.br("scc1", end)
        a.wait0("ds")
        a.wait0("store")
        for lds, out, n in (
            (L.TAB, 0, 14),
            (L.AMASK & ~0x1FF, 0x2200, 1),
            (L.XE.at, 0x4000, 16),
            (L.XIN.at, 0x8000, 32),
        ):
            for i in range(n):
                a.i(f"v_add_nc_u32_e32 {R.VS[0]}, 0x{lds + 512 * i:x}, {R.VL16}")
                a.ds_load(v, R.VS[0], 0, "d")
                a.dneed("d")
                a.store(R.VL16, v, p, out + 512 * i, "DEV")
                a.i("s_wait_storecnt 8")
        a.i(f"v_add_nc_u32_e32 {R.VS[0]}, 0x{L.XE.at + 8192:x}, {R.VL16}")
        a.exec_(0xFFFF)
        a.ds_load(v, R.VS[0], 0, "d")
        a.dneed("d")
        a.store(R.VL16, v, p, 0x6000, "DEV")
        a.exec_(-1)
        a.label(end)
        rf.free(p, v)


def image(work, name, phases, stubs=None, flag=None):
    """build with the given stand-ins {phase: object}; poison before the first phase"""
    stubs, keep = dict(stubs or {}), dict(P.MODULES)
    lo, hi = phases
    try:
        for n in range(lo, hi + 1):
            o = stubs.get(n) or REAL[n].PHASES[n]
            m = types.ModuleType(f"mono.rows{n}")
            m.PHASES = {n: poisoned(o) if n == lo else o}
            sys.modules[m.__name__] = m
            P.MODULES[n] = f"rows{n}"
        img = f"{work}/{name}_{flag or A.flag}.bin"
        B.build(P.Cfg(phases, flag or A.flag), img)
    finally:
        P.MODULES.update(keep)
    return img


def say(good, text):
    print("ok  " if good else "FAIL", text)
    return bool(good)


def same_rows(r, m, name, before):
    """rows >= M of x_hidden / x_bf16 are as before (NaN)"""
    dt = before.dtype
    a = np.fromfile(r.outs[(name, 0)], dt).reshape(64, 8192)[m.M :]
    return a.tobytes() == np.full_like(a, before.flat[0]).tobytes()


NAN_F, NAN_B = np.full(1, np.nan, F32), np.full(1, 0x7FC0, np.uint16)
EMPTY = lambda a: bool((np.ascontiguousarray(a).view(np.uint8) == 0xFF).all())


def wc(m, img):
    return (
        m.waitcheck(img, args=["--late-stores"] * A.late_stores, quiet=not A.verbose) == 0
        or say(False, f"waitcheck, spec {m.last[0]}")
        if A.waitcheck
        else True
    )


def parts(rng, M, amp=1.0):
    return [ref.bf(rng.standard_normal((M, 8192)).astype(F32) * F32(amp)) for _ in range(4)]


def check_tail(r, m, g4, want_y, want_x, name, xname):
    ok = True
    hid = [r.get("x_hidden", g=g) for g in g4]
    ok &= spec.check(f"{name}: x_hidden", hid[0], want_y, rel=3e-6, abs_=3e-6)
    ok &= say(all(h.tobytes() == hid[0].tobytes() for h in hid), f"{name}: x_hidden bit-identical on {len(hid)} GPUs")
    xs = [r.get(xname, g=g) for g in g4]
    ok &= spec.check(f"{name}: {xname}", ref.unbf(xs[0]), ref.unbf(want_x), rel=2**-7, abs_=1e-6)
    off = float((xs[0] != want_x).mean())  # a factor that is 0.1% off changes a quarter of the BF16 codes
    ok &= say(off < 0.005, f"{name}: {xname}: {100 * off:.3f}% of the codes differ from the reference")
    ok &= say(all(x.tobytes() == xs[0].tobytes() for x in xs), f"{name}: {xname} bit-identical")
    ok &= say(same_rows(r, m, "x_hidden", NAN_F), f"{name}: rows >= M of x_hidden untouched")
    return ok, xs


def inbox_after(r, m, kinds):
    """row r < M of these kinds is empty again, everything else as put (rows >= M: NaN)"""
    good = True
    for d in range(4):
        a = np.fromfile(r.outs[("inbox", d)], np.uint16).reshape(spec.INBOX)
        p = m.seq & 1
        for k in range(3):
            rows = a[k, p].transpose(2, 3, 0, 1, 4).reshape(64, -1)
            if k in kinds:
                good &= EMPTY(rows[: m.M]) and bool((rows[m.M :] == 0x7FC0).all())
            else:
                good &= EMPTY(rows)
        good &= EMPTY(a[:, p ^ 1])
    return good


def vectors(m, W, names):
    m.weights({n: W[n] for n in names})


N6 = ("post_attn_norm", "attn_res_bc", "attn_res_rc", "ffn_norm")
N14 = ("shared_out_norm", "post_ffn_norm", "ffn_res_bc", "ffn_res_rc", "next_norm")


def t_tail1(M, work, cuta=False):
    phases = (1, 6) if cuta else (6, 6)
    name = "cuta" if cuta else "tail1"
    img = image(work, name, phases, {n: Nop(n) for n in range(1, 6)} if cuta else {})
    m = spec.Mono(f"{work}/{name}{M}", M=M, ngpu=4, seq=A.seq, flags=A.flags)
    rng = np.random.default_rng(600 + M)
    p, (_, h), W = parts(rng, M), ref.rand_x(M, M), ref.rand_weights(M)
    m.put("AR1", p, nan=True)
    m.put("x_hidden", h, nan=True)
    m.put("x_bf16", np.zeros((M, 8192), np.uint16), nan=True)
    vectors(m, W, N6)
    y, x, _, _ = ref.p6_tail1(p, h, *(W[n] for n in N6))
    out = "x_bf16" if cuta else "XF"
    r = m.run(img, phases=phases, dump=["x_hidden", "AR1", "XF", "XF8", "x_bf16", "END"])
    ok, xs = check_tail(r, m, range(4), y, x, f"{name} M={M}", out)
    if cuta:
        ok &= say(
            all(EMPTY(r.raw("XF", g)) and EMPTY(r.raw("XF8", g)) for g in range(4))
            and same_rows(r, m, "x_bf16", NAN_B),
            "XF, XF8, rows >= M of x_bf16 untouched",
        )
    else:
        ok &= xf8_exact(r, m, range(4), xs[0], f"tail1 M={M}")
        for g in range(4):
            a = r.raw("XF", g)
            rows = a.transpose(0, 2, 1, 3).reshape(64, -1)
            ok &= EMPTY(rows[M:]) or say(False, "XF: store in a row >= M")
    ok &= say(inbox_after(r, m, (0,)), "AR1 rows < M empty again, the rest as it was")
    return ok and wc(m, img)


def xf8_exact(r, m, gs, x, name):
    q, s = ref.mxfp8(ref.unbf(x))
    good = True
    for g in gs:
        a, b = r.get("XF8", g=g)
        good &= bool((a == q).all() and (b == s).all())
        raw = r.raw("XF8", g)
        good &= EMPTY(raw[:, m.M :]) and EMPTY(raw[:, :, 528:])
    return say(good, f"{name}: XF8 codes and scales equal the reference, nothing stored outside")


def t_pair(M, work):
    img = image(work, "pair", (5, 6))
    m = spec.Mono(f"{work}/pair{M}", M=M, ngpu=4, seq=A.seq, flags=A.flags)
    rng = np.random.default_rng(560 + M)
    (_, h), W = ref.rand_x(M, M), ref.rand_weights(M)
    wo = [ref.bf(rng.standard_normal((8192, 2048), F32) / 90) for _ in range(4)]
    att = [ref.bf(rng.standard_normal((M, 2048), F32)) for _ in range(4)]
    for g in range(4):
        m.weights({"wo": wo[g]}, g=g)
        m.put("ATT", att[g], g=g, nan=True)
    m.put("x_hidden", h, nan=True)
    vectors(m, W, N6)
    y, x, _, _ = ref.p6_tail1([ref.gemm32(att[g], wo[g]) for g in range(4)], h, *(W[n] for n in N6))
    r = m.run(img, phases=(5, 6), dump=["x_hidden", "AR1", "XF", "XF8"])
    hid = [r.get("x_hidden", g=g) for g in range(4)]
    ok = spec.check(f"pair M={M}: x_hidden", hid[0], y, rel=0.012, abs_=0.01)
    ok &= spec.check(f"pair M={M}: XF", ref.unbf(r.get("XF")), ref.unbf(x), rel=0.012, abs_=0.012)
    ok &= say(all(v.tobytes() == hid[0].tobytes() for v in hid), "bit-identical on 4 GPUs")
    ok &= xf8_exact(r, m, range(4), r.get("XF"), f"pair M={M}")
    ok &= say(all(EMPTY(np.fromfile(r.outs[("inbox", d)], np.uint8)) for d in range(4)), "inboxes empty again")
    return ok and wc(m, img)


def t_tail2(M, work):
    ok, img = True, image(work, "tail2", (14, 14))
    for il in (1, 2) if M in (7, 16) else (2,):
        m = spec.Mono(f"{work}/tail2_{M}_{il}", M=M, ngpu=4, seq=A.seq, flags=A.flags, il=il)
        rng = np.random.default_rng(1400 + M)
        a, b, (_, h), W = parts(rng, M), parts(rng, M, 0.3), ref.rand_x(M, M), ref.rand_weights(M)
        m.put("AR2a", a, nan=True)
        m.put("AR2b", b, nan=True)
        m.put("x_hidden", h, nan=True)
        m.put("x_bf16", np.zeros((M, 8192), np.uint16), nan=True)
        x0 = ref.bf(rng.standard_normal((M, 8192)))
        m.put("XF8", ref.mxfp8(ref.unbf(x0)), nan=True)
        vectors(m, W, N14)
        y, x = ref.p14_tail2(a, b, h, *(W[n] for n in N14))
        r = m.run(img, phases=(14, 14), dump=["x_hidden", "x_bf16", "AR2a", "taps", "XF8"], layers=[il])
        good, _ = check_tail(r, m, range(4), y, x, f"tail2 M={M} il={il}", "x_bf16")
        good &= say(same_rows(r, m, "x_bf16", NAN_B), "rows >= M of x_bf16 untouched")
        good &= say(inbox_after(r, m, (1, 2)), "AR2a, AR2b rows < M empty again, the rest as it was")
        for g in range(4):
            raw = r.raw("XF8", g)
            good &= (EMPTY(raw[:, :M, :528]) and not (raw[:, M:] == 0xFF).any()) or say(False, "XF8 reset")
            t = np.fromfile(r.outs[("taps", g)], np.uint16).reshape(64, 5, 8192)
            want = np.zeros_like(t)
            if il == 1:
                want[:M, 0] = ref.tap(r.get("x_hidden", g=g))
            good &= bool((t == want).all()) or say(False, "taps")
        ok &= good
        ok &= wc(m, img)
    return ok


def lds_of(r, g=0):
    a = r.raw("UPP", g).view(np.uint8).reshape(-1)[: 256 << 16].reshape(256, 65536)
    t = lambda at, n, dt: np.ascontiguousarray(a[:, at : at + n]).view(dt)
    return dict(  # noqa: C408
        T8W=t(0, 0x800, F32).reshape(256, 64, 8),
        RMASK=t(0x800, 512, np.uint64),
        PICK=a[:, 0xA00:0x1A00].reshape(256, 64, 64),
        T8E=a[:, 0x1A00:0x1C00].reshape(256, 64, 8),
        regs=t(0x2000, 128, U32).reshape(256, 8, 4),
        AMASK=t(0x2200 + 0x100, 8, np.uint64)[:, 0],
        XE=a[:, 0x4000 : 0x4000 + 8448].reshape(256, 16, 528),
        XIN=t(0x8000, 16384, np.uint16).reshape(256, 32, 16, 16),
    )


def check_front(r, m, gs, x, W, name):
    ok, M = True, m.M
    lw, sw = ref.p7_router(x, W["gate"]), ref.p7_shup(x, W["shared_up"])
    q, s = ref.mxfp8(ref.unbf(x))
    for g in gs:
        lo, sp, L_ = r.get("LOGP", g=g), r.get("SPP", g=g), lds_of(r, g)
        ok &= spec.check(f"{name}: LOGP GPU {g}", lo, lw, abs_=1e-5, rel=1e-5, show=g == 0)
        ok &= spec.check(f"{name}: SPP GPU {g}", sp, sw, abs_=1e-5, rel=1e-5, show=g == 0)
        ok &= (
            say(r.untouched("LOGP", g) and r.untouched("SPP", g), "rows >= M untouched")
            if g == 0
            else r.untouched("LOGP", g) and r.untouched("SPP", g)
        )
        good = True
        for c in range(256):
            h = c >> 4
            good &= bool(
                (L_["XE"][c, :M, :512] == q[:, 512 * h : 512 * h + 512]).all()
                and (L_["XE"][c, :M, 512:] == s[:, 16 * h : 16 * h + 16]).all()
            )
            good &= bool(
                (L_["XIN"][c, :, :M] == x[:, 512 * h : 512 * h + 512].reshape(M, 32, 16).transpose(1, 0, 2)).all()
            )
        ok &= say(good, f"XIN and XE of all CUs, GPU {g}") if g == 0 or not good else True
    return ok


def t_front(M, work):
    img = image(work, "front", (7, 8), {8: Dump(8)})
    m = spec.Mono(f"{work}/front{M}", M=M, ngpu=1, seq=A.seq, flags=A.flags)
    x, W = ref.rand_x(M, 70 + M)[0], ref.rand_weights(7)
    m.put("x_bf16", x, nan=True)
    m.weights({n: W[n] for n in ("gate", "shared_up")})
    r = m.run(img, phases=(7, 8), dump=["LOGP", "SPP", "XF8", "UPP", "XF"])
    ok = xf8_exact(r, m, [0], x, f"front M={M}")
    ok &= check_front(r, m, [0], x, W, f"front M={M}")
    return ok and wc(m, img)


def t_front67(M, work):
    img = image(work, "front67", (6, 10), {10: Dump(10)})
    m = spec.Mono(f"{work}/front67_{M}", M=M, ngpu=4, seq=A.seq, flags=A.flags)
    rng = np.random.default_rng(670 + M)
    p, (_, h), W = parts(rng, M), ref.rand_x(M, M), ref.rand_weights(M)
    m.put("AR1", p, nan=True)
    m.put("x_hidden", h, nan=True)
    m.weights({n: W[n] for n in (*N6, "gate", "shared_up", "router_bias")})
    r = m.run(img, phases=(6, 10), dump=["LOGP", "SPP", "XF8", "UPP", "XF", "T8", "MID", "AR1", "x_hidden"])
    x = [r.get("XF", g=g) for g in range(4)]
    ok = say(all(v.tobytes() == x[0].tobytes() for v in x), f"front67 M={M}: XF bit-identical")
    ok &= check_front(r, m, range(4), x[0], W, f"front67 M={M}")
    lo = r.get("LOGP")
    ok &= check_t8(r, m, range(4), lo, W["router_bias"], f"front67 M={M}")
    want = ref.p9_mid(r.get("SPP"))
    for g in range(4):
        ok &= spec.check(f"MID GPU {g}", ref.unbf(r.get("MID", g=g)), ref.unbf(want), rel=2**-7, abs_=1e-9, show=g == 0)
    return ok and wc(m, img)


def check_t8(r, m, gs, logp, bias, name):
    ok, M = True, m.M
    w, ids = ref.p8a_top8(logp, bias)
    for g in gs:
        gw, gi = r.get("T8", g=g)
        bad = np.argwhere(gi != ids)
        ok &= say(not len(bad), f"{name}: expert ids and order, GPU {g}") if g == gs[0] or len(bad) else True
        if len(bad):
            i = bad[0]
            print("   first difference", i, gi[i[0]], ids[i[0]])
        ok &= spec.check(f"{name}: weights", gw, w, rel=2e-6, show=g == gs[0])
        raw = r.raw("T8", g)
        ok &= (EMPTY(raw[m.seq & 1 ^ 1]) and EMPTY(raw[:, :, M:])) or say(False, "T8: store outside its rows")
        rank, D = m.ranks[g], lds_of(r, g)
        routes = ref.p8_routes(ids, rank)
        am = sum(1 << e for e in routes)
        good = bool((D["AMASK"] == am).all())
        good &= bool(
            (D["regs"][:, :, 0] == len(routes)).all()
            and (D["regs"][:, :, 1] == am & 0xFFFFFFFF).all()
            and (D["regs"][:, :, 2] == am >> 32).all()
        )
        rm = np.zeros(64, np.uint64)
        for e, rr in routes.items():
            rm[e] = sum(1 << row for row, _ in rr)
            for row, q in rr:
                good &= bool((D["PICK"][:, e, row] == q).all())
        good &= bool((D["RMASK"] == rm).all())
        good &= bool((D["T8W"][:, :M] == gw).all()) and bool(
            (D["T8E"][:, :M] == np.where(ids >> 6 == rank, ids & 63, 0xFF)).all()
        )
        ok &= say(good, f"{name}: T8W T8E RMASK PICK AMASK NEX AM in all CUs, rank {rank}, {len(routes)} experts")
    return ok


def t_route(M, work, ties=False, extreme=False):
    name = "ties" if ties else "extreme" if extreme else "route"
    img = image(work, "route", (8, 9), {9: Dump(9)})
    m = spec.Mono(f"{work}/{name}{M}", M=M, ngpu=4, seq=A.seq, flags=A.flags)
    rng = np.random.default_rng(800 + M)
    if ties:  # few different logits, partial sums exact
        z = rng.integers(-2, 3, (M, 256)) / 4.0
        z[0] = 0
        lp = np.zeros((M, 16, 256), F32)
        lp[:, :15] = rng.integers(-64, 65, (M, 15, 256)) / 64.0
        lp[:, 15] = z - lp[:, :15].sum(1)
        bias = np.zeros(256, F32)
    elif extreme:  # all picks on GPU 2, from 8 rows on all of its 64 experts
        lp, bias = np.zeros((M, 16, 256), F32), np.zeros(256, F32)
        for row in range(M):
            lp[row, 0, 128 + (np.arange(8) + 8 * row) % 64] = rng.permutation(8) / 8 + 1
    else:
        lp = (rng.standard_normal((M, 16, 256)) * 0.6).astype(F32)
        bias = rng.uniform(-0.2, 0.2, 256).astype(F32)
        if M > 1:
            lp[1, :, 64:128] += 0.5  # all 8 picks of a row on GPU 1
    m.put("LOGP", lp, nan=True)
    m.weights({"router_bias": bias})
    r = m.run(img, phases=(8, 9), dump=["T8", "UPP"])
    return check_t8(r, m, range(4), lp, bias, f"{name} M={M}") and wc(m, img)


def t_fail(M, work):
    """a missing piece in the box polls of P6, P8a, P9 and P14 (not P7, not the T8 poll of P8): the kernel ends by itself and names phase and piece"""
    ok = True
    rng = np.random.default_rng(1)
    x, h, W = *ref.rand_x(M, 1), ref.rand_weights(1)  # noqa: F841
    row = M - 1
    for name, ph, box, hole, site, miss in (
        (
            "P6 AR1 of GPU 2, stripe 37",
            (6, 6),
            "AR1",
            lambda a: a[:, A.seq & 1, 2, 37, row // 8, row % 8].fill(0xFFFF),
            0x63,
            1 << 15 - 8,
        ),
        (
            "P14 AR2a of GPU 3, stripe 255",
            (14, 14),
            "AR2a",
            lambda a: a[1, A.seq & 1, 3, 255, row // 8, row % 8].fill(0xFFFF),
            0xE1,
            1,
        ),
        (
            "P14 AR2b of GPU 0, stripe 0",
            (14, 14),
            "AR2b",
            lambda a: a[2, A.seq & 1, 0, 0, row // 8, row % 8].fill(0xFFFF),
            0xE3,
            1 << 15,
        ),
        ("P8 LOGP, slice 5", (8, 8), "LOGP", lambda a: a.view(U32)[row, 5, 9, 4:8].fill(0xFFFFFFFF), 0x81, 1),
        (
            "P9 SPP, output group 3, slice 15",
            (9, 9),
            "SPP",
            lambda a: a.view(U32)[row, 3, 15, 60:64].fill(0xFFFFFFFF),
            0x91,
            1,
        ),
    ):
        img = image(work, f"fail{ph[0]}", ph)
        m = spec.Mono(f"{work}/fail{ph[0]}{box}", M=M, ngpu=1, seq=A.seq, flags=A.flags, bound=30_000_000)
        for n in ("AR1", "AR2a", "AR2b"):
            m.put(n, parts(rng, M))
        m.put("x_hidden", h)
        m.put("LOGP", rng.standard_normal((M, 16, 256)).astype(F32))
        m.put("SPP", rng.standard_normal((M, 16, 16, 128)).astype(F32))
        m.weights({n: W[n] for n in (*N6, *N14, "router_bias")})
        hole(m._inbox(0) if box in spec.KINDS else m.box(box))
        r = m.run(img, phases=ph, dump=[], expect_err=True, timeout=100)
        late = [v for v in r.records() if v[3][1] >> 16]
        hit = [
            v for v in r.records() if v[3][0] == site
        ]  # the first wave past the deadline ends all: it may be one that waits for this one
        good = r.err == 0x90000000 | m.il << 8 | ph[0] and late and len(hit) == 1 and hit[0][3][2] == miss
        ok &= say(
            good,
            f"fail {name}, row {row}: mono_err {r.err:#x}, records with site {site:#x}: {[(v[1], v[2], hex(v[3][2])) for v in hit]} (CU, wave, missing), {len(late)} late waves",
        )
    return ok


def fused_router(M, work, x, gate, bias):
    """k_cb_router_fused_ergo (the kernel of today's path) on the same data, one dispatch a rank -> weights, global ids [M, 8]"""
    d = f"{work}/fused{M}"
    os.makedirs(d, exist_ok=True)
    tool = os.path.join(HERE, "../../../../../../../toolchain/isa/")
    img = f"{d}/k_cb_router_fused_ergo.bin"
    subprocess.run(
        ["nasm", "-w-all", "-I", tool, "-f", "bin", "-o", img, "kernels/k_cb_router_fused_ergo.asm"],
        check=True,
        cwd=os.path.join(HERE, "../.."),
    )
    for n, v in (("x", x), ("w", gate), ("bias", bias)):
        v.tofile(f"{d}/{n}.in")
    L_ = [
        "gpus 1",
        "on 0",
        f"buf x {x.nbytes} file {d}/x.in",
        f"buf w {gate.nbytes} file {d}/w.in",
        f"buf bias 1024 file {d}/bias.in",
        "buf err 4096 zero",
    ]
    for r in range(4):
        L_ += [
            f"buf part{r} {M * 32768} fill 0xFF",
            f"buf mail{r} 4096 fill 0xFF",
            f"buf prev{r} {M * 32768} fill 0xFF",
        ]
        L_ += [f"buf {n}{r} 16384 zero" for n in ("ids", "wts", "te", "tt", "sl", "mt")]
        L_ += [
            f"kernel {img}",
            "block 32",
            "grid 257",
            "lds 20992",
            "kargs 144",
            "arg 0 ptr x",
            "arg 8 ptr w",
            "arg 16 ptr bias",
            f"arg 24 ptr part{r}",
            f"arg 32 ptr mail{r}",
        ] + [
            f"arg {o} ptr {n}{r}" for o, n in ((40, "ids"), (48, "wts"), (56, "te"), (64, "tt"), (72, "sl"), (80, "mt"))
        ]
        L_ += [
            f"arg 88 u32 {M}",
            "arg 92 u32 128",
            f"arg 96 u32 {r}",
            f"arg 100 u32 {0x403504F3}",
            "arg 104 ptr err",
            "arg 112 null",
            "arg 120 u32 0",
            "arg 124 u32 1",
            f"arg 128 ptr prev{r}",
            "arg 136 u32 0",
            "arg 140 u32 4",
            "run",
            f"dump ids{r} {d}/ids{r}.out",
            f"dump wts{r} {d}/wts{r}.out",
        ]
    L_ += [f"dump err {d}/err.out 0 4"]
    with open(f"{d}/k.spec", "w") as f:
        f.write("\n".join(L_) + "\n")
    env = dict(os.environ, NGPU="1", RJ_TIMEOUT="100", RJ_ITERS="1")
    p = subprocess.run([str(spec._exp() / "probes" / "emu.sh"), f"{d}/k.spec"], env=env, capture_output=True, text=True)  # noqa: PLW1510
    if p.returncode or np.fromfile(f"{d}/err.out", U32)[0]:
        raise RuntimeError(f"router_fused: exit {p.returncode} {p.stdout[-300:]} {p.stderr[-600:]}")
    ids, w, seen = np.zeros((M, 8), np.int64), np.zeros((M, 8), F32), np.zeros((M, 8), int)
    for r in range(4):
        i, v = (
            np.fromfile(f"{d}/ids{r}.out", np.int32)[: 8 * M].reshape(M, 8),
            np.fromfile(f"{d}/wts{r}.out", F32)[: 8 * M].reshape(M, 8),
        )
        ids[i >= 0], w[i >= 0] = (i + 64 * r)[i >= 0], v[i >= 0]
        seen += i >= 0
    assert (seen == 1).all()
    return w, ids


def t_fused(M, work):
    """P7 + P8 against k_cb_router_fused_ergo: the same experts in the same order, also among equal scores"""
    img, ok = image(work, "fused", (7, 9), {9: Dump(9)}), True
    rng = np.random.default_rng(880 + M)
    for data in ("normal", "ties", "allties", "wide", "hot"):
        x, W = ref.rand_x(M, 88 + M)[0], ref.rand_weights(8)
        gate, bias = W["gate"].copy(), W["router_bias"].copy()
        if data in ("ties", "allties"):  # groups of experts with the same weights and the same bias
            src = rng.integers(0, 24 if data == "ties" else 1, 256)
            gate, bias = gate[src], bias[src]
        if data == "wide":  # scores that round to exactly 1.0
            gate, bias = ref.bf(ref.unbf(gate) * 12), bias * 0
        if data == "hot":
            bias[[3, 60, 64, 127, 130, 255]] += 0.6
        w, ids = fused_router(M, f"{work}", x, gate, bias)
        m = spec.Mono(f"{work}/fused_{data}{M}", M=M, ngpu=1, seq=A.seq, flags=A.flags)
        m.put("x_bf16", x, nan=True)
        m.weights({"gate": gate, "shared_up": W["shared_up"], "router_bias": bias})
        gw, gi = m.run(img, phases=(7, 9), dump=["T8"]).get("T8")
        d = int((gi != ids).sum())
        sel = np.sort(
            1 / (1 + np.exp(-(ref.unbf(x).astype(np.float64) @ ref.unbf(gate).astype(np.float64).T))).astype(F32)
            + bias,
            1,
        )[:, ::-1]
        ok &= say(
            d == 0,
            f"fused M={M} {data}: experts and order equal k_cb_router_fused_ergo ({d} differ; equal neighbours in the best 9: {int((np.diff(sel[:, :9]) == 0).sum())})",
        )
        ok &= spec.check(f"fused M={M} {data}: weights", gw, w, rel=3e-6)
    return ok


def t_mid(M, work):
    img = image(work, "mid", (9, 9))
    m = spec.Mono(f"{work}/mid{M}", M=M, ngpu=1, seq=A.seq, flags=A.flags)
    sp = (np.random.default_rng(900 + M).standard_normal((M, 16, 16, 128)) * 0.3).astype(F32)
    m.put("SPP", sp, nan=True)
    r = m.run(img, phases=(9, 9), dump=["MID"])
    ok = spec.check(f"mid M={M}", ref.unbf(r.get("MID")), ref.unbf(ref.p9_mid(sp)), rel=1e-7)
    raw = r.raw("MID")
    ok &= say(EMPTY(raw[:, 1:]) and EMPTY(raw[:, 0].transpose(0, 2, 1, 3)[:, M:]), "rows >= M untouched")
    return ok and wc(m, img)


FFN = ("gate", "shared_up", "router_bias")


def t_cutb(M, work):
    """AR2a and AR2b come from the test; P7 .. P9 and P14 run, PX empties the slab"""
    img = image(work, "cutb", (7, 14), {n: (Gate if n == 13 else Nop)(n) for n in (10, 11, 12, 13)})
    m = spec.Mono(f"{work}/cutb{M}", M=M, ngpu=4, seq=A.seq, flags=A.flags)
    rng = np.random.default_rng(714 + M)
    (x, h), W = ref.rand_x(M, M), ref.rand_weights(M)
    a, b = parts(rng, M), parts(rng, M, 0.3)
    m.put("AR2a", a, nan=True)
    m.put("AR2b", b, nan=True)
    m.put("x_hidden", h, nan=True)
    m.put("x_bf16", x, nan=True)
    m.weights({n: W[n] for n in (*N14, *FFN)})
    slab = ["LOGP", "SPP", "MID", "T8", "XF", "XF8"]
    r = m.run(img, phases=(7, 14), dump=["x_hidden", "x_bf16", "AR2a", "END", *slab])
    y, x2 = ref.p14_tail2(a, b, h, *(W[n] for n in N14))
    ok, _ = check_tail(r, m, range(4), y, x2, f"cutb M={M}", "x_bf16")
    for g in range(4):
        dirty = [n for n in slab if not EMPTY(r.raw(n, g))]
        ok &= not dirty or say(False, f"GPU {g}: not empty after PX: {dirty}")
        ok &= bool((r.raw("END", g)[:, :M] == (m.seq & 0x7FFFFFFF)).all()) or say(False, "END")
    ok &= say(inbox_after(r, m, (1, 2)), "slab and inbox rows empty again")
    return ok and wc(m, img)


def t_whole(M, work):
    prev = {1: 16, 7: 3, 16: 7}.get(M, 8)
    real = (6, 7, 8, 9, 14)
    img = image(
        work, "whole", (1, 14), {n: {1: First, 5: Gate, 13: Gate}.get(n, Nop)(n) for n in range(1, 14) if n not in real}
    )
    m = spec.Mono(f"{work}/whole{M}", M=M, M_prev=prev, ngpu=4, seq=A.seq, flags=A.flags)
    rng = np.random.default_rng(100 + M)
    (_, h), W = ref.rand_x(M, M), ref.rand_weights(M)
    p, a, b = parts(rng, M), parts(rng, M), parts(rng, M, 0.3)
    for n, v in (("AR1", p), ("AR2a", a), ("AR2b", b)):
        m.put(n, v, nan=True)
    m.put("x_hidden", h, nan=True)
    m.weights({n: W[n] for n in (*N6, *N14, *FFN)})
    par = A.seq & 1
    # what the layer before left behind: rows < M_prev of the FFN boxes, T8 of the other parity. E1 / E2 have to remove it
    for g in range(4):
        for n in ("LOGP", "SPP"):
            m.box(n, g)[:prev] = 0
        m.box("MID", g)[:, 0, :, :prev] = 0
        m.box("T8", g)[par ^ 1, :, :prev] = 0
    slab = ["LOGP", "SPP", "MID", "T8", "XF", "XF8"]
    r = m.run(img, phases=(1, 14), dump=["x_hidden", "x_bf16", "AR1", *slab])
    y1, x1, _, _ = ref.p6_tail1(p, h, *(W[n] for n in N6))
    y, x2 = ref.p14_tail2(a, b, y1, *(W[n] for n in N14))
    ok, _ = check_tail(r, m, range(4), y, x2, f"whole M={M} M_prev={prev}", "x_bf16")
    for g in range(4):
        ok &= spec.check(f"LOGP GPU {g}", r.get("LOGP", g=g), ref.p7_router(x1, W["gate"]), abs_=0.02, show=g == 0)
        good = r.untouched("LOGP", g) and r.untouched("SPP", g) and EMPTY(r.raw("XF", g)) and EMPTY(r.raw("XF8", g))
        t, mid = r.raw("T8", g), r.raw("MID", g)
        good &= EMPTY(t[par ^ 1]) and EMPTY(t[par, :, M:]) and not (t[par, :, :M] == 0xFFFFFFFF).any()
        good &= EMPTY(mid[:, 0].transpose(0, 2, 1, 3)[:, M:]) and not EMPTY(mid[:, 0].transpose(0, 2, 1, 3)[:, :M])
        ok &= good or say(False, f"GPU {g}: resets of E1 / E2 / P14")
    ok &= say(inbox_after(r, m, (0, 1, 2)), "resets of E1, E2, P6, P14")
    return ok and wc(m, img)


TESTS = dict(  # noqa: C408
    tail1=t_tail1,
    pair=t_pair,
    cuta=lambda M, w: t_tail1(M, w, True),
    tail2=t_tail2,
    front=t_front,
    front67=t_front67,
    route=t_route,
    ties=lambda M, w: t_route(M, w, True),
    extreme=lambda M, w: t_route(M, w, extreme=True),
    fused=t_fused,
    fail=t_fail,
    mid=t_mid,
    cutb=t_cutb,
    whole=t_whole,
)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("tests", nargs="*")
    ap.add_argument("--M", default="7,16")
    ap.add_argument("--flag", default="readback")
    ap.add_argument("--flags", type=int, default=2)
    ap.add_argument("--seq", type=int, default=5)
    ap.add_argument("--waitcheck", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--late-stores", action="store_true", help="waitcheck: resets land as late as they may")
    A = ap.parse_args()
    os.makedirs(A.work, exist_ok=True)
    res = {}
    for n in A.tests or TESTS:
        for M in map(int, A.M.split(",")):
            try:
                res[(n, M)] = bool(TESTS[n](M, A.work))
            except RuntimeError as e:
                res[(n, M)] = say(False, f"{n} M={M}: {e}")
    print("PASS" if all(res.values()) else f"FAIL {[k for k, v in res.items() if not v]}")
    sys.exit(not all(res.values()))
