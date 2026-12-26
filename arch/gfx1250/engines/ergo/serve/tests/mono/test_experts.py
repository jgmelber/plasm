# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""P11 (expert up, reduce), P12 (down), P13 (fold, push) on the CPU emulator against ref.py and against the engine's expert kernel.

  test_experts.py WORKDIR [--case 7:12,16:64,..] [--mode all|dn|px|e1|front] [--flag readback] [--flags 2] [--seq 5] [--rank 1] [--engine BIN] [--waitcheck]

A case is M:N = rows : active experts on this GPU; N = 'one' (all rows on one expert), 'all8' (all picks of all rows on this GPU), 'gpus' (4 GPUs with
0, 1, 12 local experts and the rest of the picks). mode dn: P11 is a stub and INTER comes from ref.py. Modes px, e1: the resets of the three phases alone.
mode front (a case is just M): phases 7..13 as they are, no stubs.
The image is phases 8..13: a stub for P8 poisons LDS and registers with NaN, fills XE and the routing tables (made here, garbage in every field that nobody
may read) and sets NEX, AM; P9, P10 are empty. Every stage is compared with ref.py on the kernel's own input of that stage: UPP on XF8, INTER on UPP, SSQ on
INTER, AR2b on INTER; at last the whole chain.
--engine: k_cb_moe_fused_m64_ergo.bin on the same weights, rows and routes: its up output against INTER, its down output through ref.p13_fold against AR2b."""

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
from mono import lds as L
from mono import phase as P
from mono import regs as R
from mono.asm import S, V
from mono.boxes import BOX

NAN = 0x7FC07FC0
BOUND = 1_500_000_000  # 15 s on the clock: a hang ends as mono_err with a record. Off for the slowest cases


class Tables(P.Phase):
    num, name = 8, "tables from memory (test)"
    hook = True  # preloads of P11, P13 at the end of P8, as in route.py

    def run(self, a, sy, rf):
        i, p, q = rf.s(), rf.s(2), rf.s(2)
        for r in R.S_FREE:
            if r not in (int(i), int(p), int(p) + 1, int(q), int(q) + 1):
                a.smov(S(r), NAN)
        for r in R.V_FREE:
            a.i(f"v_mov_b32_e32 {V(r)}, 0x{NAN:x}")
        v, va = V(8, 4), V(12)
        a.smul(i, R.W, 77 * 512)
        a.sadd(i, i, 0x3000)
        a.i(f"v_add_nc_u32_e32 {va}, {i}, {R.VL16}")
        for k in range(77):
            a.ds_store(va, v, 512 * k)
        sy.arrive("XINCNT")
        sy.await_all("XINCNT", self.site(1))
        a.c("XE: rows w, w + 8")
        o = BOX["XF8"].addr(a, p, h=R.H, row=(R.W, 1, 0))
        a.smul(i, R.W, 528)
        a.sadd(i, i, L.XE.at)
        a.i(f"v_add_nc_u32_e32 {va}, {i}, {R.VL16}")
        for r in range(2):
            for part, ex in ((0, -1), (512, 1)):
                a.exec_(ex)
                a.load(v, R.VL16, p, o + r * 8 * 640 + part, "x", "DEV")
                a.need("x")
                a.ds_store(va, v, r * 8 * 528 + part)
                a.wait0("ds")
                a.exec_(-1)
        a.c("tables: 1 KiB a wave of 0x1000 .. 0x2fff; AMASK behind them")
        t = BOX["KVN"].addr(a, q)
        a.smul(i, R.W, 1024)
        a.add64(p, q, i)
        a.i(f"v_add_nc_u32_e32 {va}, {i}, {R.VL16}")
        for k in range(2):
            a.load(v, R.VL16, p, t + 512 * k, "t", "DEV")
            a.need("t")
            a.ds_store(va, v, L.TAB + 512 * k)
            a.wait0("ds")
        a.load(v.sub(0, 2), R.VZERO, q, t + 8192, "t", "DEV")
        a.need("t")
        for k in range(2):
            a.i(f"v_readfirstlane_b32 {R.AM[k]}, {v[k]}")
        a.i(f"s_bcnt1_i32_b64 {R.NEX}, {R.AM}")
        only0 = a.newlabel("tb")
        a.i(f"s_cmp_lg_u32 {R.W}, 0")
        a.br("scc1", only0)
        a.exec_(1)
        a.ds_store(R.VZERO, v.sub(0, 2), L.AMASK)
        a.exec_(-1)
        a.label(only0)
        sy.arrive("T8CNT")
        sy.await_all("T8CNT", self.site(2))
        rf.free(i, p, q)
        if self.hook:
            self.hooks(a, sy, rf)


class Nop(P.Phase):
    def __init__(self, num):
        self.num, self.name = num, "stub"

    def run(self, a, sy, rf):
        pass


class Clean(Nop):
    """calls the resets of P11..P13 the way PX or P1 do"""

    def __init__(self, num, point):
        super().__init__(num)
        self.point = point

    def run(self, a, sy, rf):
        from mono import down, fold, up

        par = rf.s()
        a.i(f"s_xor_b32 {par}, {R.PAR}, {int(self.point == 'E1')}")
        for ph in (up.PHASES[11], down.PHASES[12], fold.PHASES[13]):
            ph.resets(a, sy, rf, self.point, R.MPREV if self.point == "E1" else R.M, par)
        rf.free(par)


def resets(A, M, n, point):
    """slab as run() left it (boxes full of data for exactly the routes of M rows) -> all of UPP, INTER, SSQ must be empty again"""
    keep = dict(P.MODULES)
    for k, ph in ((8, Tables()), (9, Clean(9, point))):
        m = types.ModuleType(f"mono.rstub{k}")
        m.PHASES = {k: ph}
        sys.modules[m.__name__] = m
        P.MODULES[k] = f"rstub{k}"
    img = f"{A.work}/reset_{point}.bin"
    B.build(P.Cfg((8, 9), A.flag), img)
    P.MODULES.update(keep)
    now = 3 if point == "E1" else M  # E1 cleans the rows of the layer before, not today's
    m = spec.Mono(
        f"{A.work}/reset_{point}_{M}_{n}",
        M=now,
        M_prev=M if point == "E1" else 0,
        ngpu=1,
        seq=A.seq,
        flags=A.flags,
        bound=BOUND,
        ranks=[A.rank],
    )
    w, ids = routing(M, n, A.rank, 7)
    m.box("KVN").view(np.uint8).reshape(-1)[:8200] = tables(w, ids, A.rank, 3)
    m.put("XF8", ref.mxfp8(np.zeros((now, ref.H), np.float32)))
    if point == "E1":
        m.put("T8", (w, ids), parity=~A.seq & 1)
    for r, q in [k for v in ref.p8_routes(ids, A.rank).values() for k in v]:
        m.box("UPP")[r, q] = 0x1234
        m.box("INTER")[r, q, :, :512] = 0x12
        m.box("INTER")[r, q, :, 640:656] = 0x34
        m.box("SSQ")[:, r, q] = 1.5
    r = m.run(img, phases=(8, 9), dump=["UPP", "INTER", "SSQ"])
    good = all((r.raw(b).view(np.uint8) == 0xFF).all() for b in ("UPP", "INTER", "SSQ"))
    print("ok  " if good else "FAIL", f"resets {point}, M={M} N={n}: UPP, INTER, SSQ are empty again")
    if A.waitcheck:
        good &= m.waitcheck(img) == 0
    return bool(good)


def image(work, flag, mode):
    stubs = {8: Tables(), 9: Nop(9), 10: Nop(10)}
    if mode == "dn":
        stubs[11] = Nop(11)
    keep = dict(P.MODULES)
    for n, ph in stubs.items():
        m = types.ModuleType(f"mono.xstub{n}")
        m.PHASES = {n: ph}
        sys.modules[m.__name__] = m
        P.MODULES[n] = f"xstub{n}"
    img = f"{work}/ex_{mode}_{flag}.bin"
    B.build(P.Cfg((8, 13), flag), img)
    P.MODULES.update(keep)
    return img


def tables(w, ids, rank, seed):
    """-> the 8 KiB of TAB + AMASK as P8 leaves them, garbage where no reader may look"""
    g, M = np.random.default_rng(seed), len(ids)
    t = g.integers(1, 255, 8192 + 8, np.uint8)
    off = lambda x: x - L.TAB
    t[off(L.RMASK) : off(L.RMASK) + 512] = 0
    am = 0
    t8w = t[off(L.T8W) :][:2048].view(np.float32).reshape(64, 8)
    t8w[:] = np.nan
    rm, pick = t[off(L.RMASK) :][:512].view(np.uint64), t[off(L.PICK) :][:4096].reshape(64, 64)
    t8e = t[off(L.T8E) :][:512].reshape(64, 8)
    for r in range(M):
        for q in range(8):
            t8w[r, q], here = w[r, q], ids[r, q] >> 6 == rank
            t8e[r, q] = 255
            if here:
                e = int(ids[r, q]) & 63
                t8e[r, q], pick[e, r], am = e, q, am | 1 << e
                rm[e] |= np.uint64(1 << r)
    t[8192:].view(np.uint64)[0] = am
    return t


def routing(M, n, rank, seed):
    g = np.random.default_rng(seed)
    if n == "one":
        w, ids = ref.force_routes(1, M, rank, seed)
        ids[ids >> 6 == rank] = 64 * rank + 37
        return w, ids
    if n == "all8":
        w, _ = ref.force_routes(0, M, rank, seed)
        return w, np.stack([g.permutation(64 * rank + (8 * r * 5 + np.arange(8) * 9) % 64) for r in range(M)]).astype(
            np.uint32
        )
    w, ids = ref.force_routes(int(n), M, rank, seed)
    for r in range(M):  # force_routes repeats an expert in a row for n = 3..7; a top-8 never does
        for q in range(1, 8):
            if ids[r, q] in ids[r, :q]:
                ids[r, q] = next(e for e in range(256) if e >> 6 != rank and e not in ids[r])
    if int(n) < 60:  # spread the ids over 0..63
        here = ids >> 6 == rank
        ids[here] = 64 * rank + (ids[here] % 64) * (63 // max(1, int(n) - 1) if int(n) > 1 else 0)
    return w, ids


def case(A, img, M, n, ok=True):
    gpus = n == "gpus"
    ranks = range(4) if gpus else [A.rank]
    slow = n in ("all8", "64") or gpus
    m = spec.Mono(
        f"{A.work}/M{M}_{n}_{A.mode}",
        M=M,
        ngpu=len(ranks),
        seq=A.seq,
        flags=A.flags,
        bound=0 if slow else BOUND,
        ranks=ranks,
    )
    rng = np.random.default_rng(M)
    x = ref.mxfp8(rng.standard_normal((M, ref.H), np.float32) * 1.3)
    if gpus:  # the same ids on all GPUs: 1 expert on GPU 1, 12 at most on GPU 2, the rest on 3
        w, ids = ref.force_routes(0, M, 0, 5)
        for r in range(M):
            ids[r] = rng.permutation(
                np.concatenate(
                    [[64 + 9], 128 + rng.choice(12, 3, replace=False) * 5, 192 + rng.choice(20, 4, replace=False)]
                )
            )
    else:
        w, ids = routing(M, n, A.rank, 7)
    ex = [ref.Experts(seed=20 + g) for g in ranks]
    routes = [ref.p8_routes(ids, g) for g in ranks]
    m.put("XF8", x, nan=True)
    for g, rk in enumerate(ranks):
        m.box("KVN", g).view(np.uint8).reshape(-1)[:8200] = tables(w, ids, rk, 3)
        m.experts(ex[g], routes[g].keys(), g=g)
        if A.mode == "dn":
            up = ref.p11_up(*x, routes[g], ex[g])
            m.put("INTER", ref.p11r_reduce(up), g=g)
    r = m.run(img, phases=(8, 13), dump=["UPP", "INTER", "SSQ", "AR2b"])
    for g, rk in enumerate(ranks):
        rt, tag = routes[g], f"M={M} N={len(routes[g])} routes={sum(map(len, routes[g].values()))} GPU {rk}"
        keys = [k for v in rt.values() for k in v]
        inter = r.get("INTER", g, routes=rt)
        if A.mode == "all":
            upp = r.get("UPP", g, routes=rt)
            want = ref.p11_up(*x, rt, ex[g])
            if keys:
                a_, b_ = (np.stack([ref.unbf(d[k]) for k in keys]) for d in (upp, want))
                ok &= spec.check(f"{tag}: UPP", a_, b_, rel=0.006, abs_=2e-3 * float(np.sqrt((b_**2).mean())))
                red = ref.p11r_reduce(upp)
                dq = max(np.abs((inter[k][0] & 127).astype(int) - (red[k][0] & 127)).max() for k in keys)
                df = np.mean([(inter[k][0] != red[k][0]).mean() for k in keys])
                sc = all((inter[k][1] == red[k][1]).all() for k in keys)
                good = dq <= 1 and df < 1e-3 and sc
                ok &= bool(good)
                print(
                    "ok  " if good else "FAIL",
                    f"{tag}: INTER, scales equal {sc}, codes different {df:.2e}, by {dq} step(s) at most",
                )
            raw = r.raw("UPP", g).copy()
            for k in keys:
                raw[k] = 0xFFFF
            clean = (raw == 0xFFFF).all()
            raw = r.raw("INTER", g).copy()
            for k in keys:
                raw[k][:, :512] = raw[k][:, 640:656] = 0xFF
            clean &= (raw == 0xFF).all()
            ok &= bool(clean)
            print("ok  " if clean else "FAIL", f"{tag}: nothing else stored in UPP and INTER")
        Y, ssq = ref.p12_down(inter, rt, ex[g])
        got = r.get("SSQ", g, routes=rt)
        if keys:
            ok &= spec.check(
                f"{tag}: SSQ, 8 copies", np.stack([got[k] for k in keys]), np.stack([ssq[k] for k in keys]), rel=2e-3
            )
        raw = r.raw("SSQ", g).copy()
        for k in keys:
            raw[:, k[0], k[1]] = 0
        for k in np.ndindex(64, 8):
            if k not in keys:
                clean = (raw[:, k[0], k[1]].view(np.uint32) == 0xFFFFFFFF).all()
                if not clean:
                    print(f"FAIL {tag}: SSQ of route {k} was written")
                ok &= bool(clean)
        want = ref.unbf(ref.p13_fold(Y, ssq, rt, w, ex[g], M))
        rms = float(np.sqrt((want**2).mean())) or 1.0
        for d in range(4):
            part = ref.unbf(r.get("AR2b", g=g, dst=d))
            ok &= spec.check(f"{tag}: AR2b -> inbox {d}", part, want, rel=2**-7, abs_=2e-3 * rms, show=d == 0)
            none = [q for q in range(M) if not any(k[0] == q for k in keys)]
            ok &= bool((part[none].view(np.uint32) == 0).all())
        chain = ref.unbf(
            ref.p13_fold(*ref.p12_down(ref.p11r_reduce(ref.p11_up(*x, rt, ex[g])), rt, ex[g]), rt, w, ex[g], M)
        )
        if keys:
            print(
                f"     {tag}: whole chain against ref.py: rms error {np.sqrt(((part - chain) ** 2).mean()) / max(rms, 1e-30):.2e} of the rms"
            )
        if A.engine and keys and not gpus:
            ok &= engine(A, m, r, x, rt, ex[g], w, part, inter, rms, tag)
    for d in range(4):
        raw = np.fromfile(r.outs[("inbox", d)], np.uint16).reshape(spec.INBOX)
        k, p = spec.KINDS["AR2b"], A.seq & 1
        mine = raw[k, p][list(ranks)].transpose(2, 3, 0, 1, 4).reshape(64, -1)
        good = (mine[M:] == 0xFFFF).all() and not (mine[:M].reshape(-1, 2) == 0xFFFF).all(-1).any()
        raw[k, p][list(ranks)] = 0xFFFF
        if not (good and (raw == 0xFFFF).all()):
            ok = False
            print(f"FAIL inbox {d}: stores outside the rows < M of AR2b, or a row that is still empty")
    if A.waitcheck:
        ok &= m.waitcheck(img) == 0
    return ok


def front(A, M):
    """phases 7..13 with the real front, routing, shared expert and belt before the experts: x_bf16 -> AR2b, against the chain of ref.py"""
    img = f"{A.work}/front_{A.flag}.bin"
    B.build(P.Cfg((7, 13), A.flag), img)
    m = spec.Mono(f"{A.work}/front_{M}", M=M, ngpu=1, seq=A.seq, flags=A.flags, bound=BOUND, ranks=[A.rank])
    W, ex, rt = ref.rand_weights(), ref.Experts(seed=20), {}
    for seed in range(M, M + 5000, 100):  # an input that has a local expert
        if not rt:
            x = ref.rand_x(M, seed=seed)[0]
            w, ids = ref.p8a_top8(ref.p7_router(x, W["gate"]), W["router_bias"])
            rt = ref.p8_routes(ids, A.rank)
    x8 = ref.mxfp8(ref.unbf(x))
    m.weights(W)
    m.experts(ex, sorted({*rt, 63}))  # 63: waitcheck makes up the router's scores and may load any expert
    m.put("x_bf16", x, nan=True)
    r = m.run(img, phases=(7, 13), dump=["INTER", "SSQ", "AR2b", "T8"])
    good = (r.get("T8")[1] == ids).all()
    print(
        "ok  " if good else "FAIL",
        f"front M={M}: ids of the top-8, {len(rt)} active experts, {sum(map(len, rt.values()))} routes",
    )
    inter = r.get("INTER", routes=rt)
    want = ref.unbf(ref.p13_fold(*ref.p12_down(inter, rt, ex), rt, w, ex, M))
    rms = float(np.sqrt((want**2).mean()))
    good &= spec.check(f"front M={M}: AR2b", ref.unbf(r.get("AR2b")), want, rel=2**-7, abs_=2e-3 * rms)
    chain = ref.unbf(ref.p13_fold(*ref.p12_down(ref.p11r_reduce(ref.p11_up(*x8, rt, ex)), rt, ex), rt, w, ex, M))
    e = np.sqrt(((ref.unbf(r.get("AR2b")) - chain) ** 2).mean()) / max(rms, 1e-30)
    good &= e < 5e-3
    print("ok  " if e < 5e-3 else "FAIL", f"front M={M}: whole chain against ref.py: rms error {e:.2e} of the rms")
    if A.waitcheck:
        good &= m.waitcheck(img) == 0
    return bool(good)


def engine(A, m, r, x, rt, ex, w, part, inter, rms, tag):
    """the engine's fused expert kernel on the same input: one 64-row tile an expert"""
    d = m.dir / "engine"
    d.mkdir(exist_ok=True)
    n, M = len(rt), m.M
    te, tt = np.full(n, -1, np.int32), np.full((n, 64), -1, np.int32)
    for i, (e, rr) in enumerate(rt.items()):
        te[i], tt[i, : len(rr)] = e, [q for q, _ in rr]
    top = max(rt) + 1
    L_ = ["gpus 1", "on 0"]
    for name, v in (("x", x[0]), ("xs", x[1]), ("te", te), ("tt", tt), ("me", np.array([n] + [0] * 15, np.int32))):
        np.ascontiguousarray(v).tofile(d / f"{name}.in")
        L_.append(f"buf {name} {v.nbytes} file {d}/{name}.in")
    for name, size in (("up_w", 16 << 20), ("up_s", 1 << 20), ("dn_w", 16 << 20), ("dn_s", 1 << 20)):
        L_.append(f"buf {name} {size * top} none")
        L_ += [f"loadat {name} {e * size} {m._expert_files(ex, e)[name]}" for e in rt]
    L_ += [
        f"buf mid {n * 64 * 4096} zero",
        f"buf mids {n * 64 * 128} zero",
        f"buf y {n * 64 * 16384} zero",
        "buf fl 1048576 zero",
    ]
    nwg = (n + 15) // 16 * 16 * 48
    lds = int(
        next(
            ln.split()[2]
            for ln in open(os.path.join(HERE, "../../kernels/k_cb_moe_fused_m64_ergo.inc"))  # noqa: SIM115
            if "_LDS " in ln
        )
    )
    L_ += [f"kernel {A.engine}", "block 128", f"grid {nwg}", f"lds {lds}", "kargs 256"]
    L_ += [f"arg {8 * i} ptr {p}" for i, p in enumerate(("mid", "mids", "x", "xs", "up_w", "up_s", "te", "tt", "me"))]
    L_ += [f"arg 72 u32 {nwg}", f"arg 76 u32 {M}", "arg 80 ptr fl", "arg 88 u32 1"]
    L_ += [f"arg {o} ptr {p}" for o, p in ((96, "y"), (112, "mid"), (120, "mids"), (128, "dn_w"), (136, "dn_s"))]
    L_ += [
        "stage",
        "timestaged 0 1",
        f"dump y {d}/y.out 0 {n * 64 * 16384}",
        f"dump mid {d}/mid.out 0 {n * 64 * 4096}",
        f"dump mids {d}/mids.out 0 {n * 64 * 128}",
    ]
    (d / "k.spec").write_text("\n".join(L_) + "\n")
    env = dict(
        os.environ,
        NGPU="1",
        THR=os.environ.get("THR", "12"),
        RJK=str(m._runner()),
        RJ_ITERS="1",
        RJ_TIMEOUT="300",
        CPUS=os.environ.get("CPUS", "32-63,128-159"),
    )
    env.setdefault("EMU_TMP", str(m.dir / "emu"))
    q = subprocess.run(  # noqa: PLW1510
        [str(spec._exp() / "probes" / "emu.sh"), str(d / "k.spec")], env=env, capture_output=True, text=True
    )
    if q.returncode:
        print(f"FAIL {tag}: engine kernel: emulator exit {q.returncode}\n{q.stderr[-800:]}{q.stdout[-400:]}")
        return False
    y = ref.unbf(np.fromfile(d / "y.out", np.uint16)).reshape(n, 64, 8192)
    mid, mids = (
        np.fromfile(d / "mid.out", np.uint8).reshape(n, 64, 4096),
        np.fromfile(d / "mids.out", np.uint8).reshape(n, 64, 128),
    )
    Y, ssq, e1, e2, nrm = {}, {}, 0.0, 0.0, 0.0
    exact = np.zeros(2)  # error of both against float64 without any rounding of the up output
    for i, rr in enumerate(rt.values()):
        c = ex.get(list(rt)[i])
        h = np.maximum(ref.mxfp8_dq(*x)[[q for q, _ in rr]] @ ref.Experts.dq(c["up"], c["ups"]).T, 0) ** 2
        for j, k in enumerate(rr):
            Y[k] = y[i, j].reshape(256, 32)
            ssq[k] = ref.sumsq(Y[k])
            a_, b_ = ref.mxfp8_dq(*inter[k][:2]), ref.mxfp8_dq(mid[i, j], mids[i, j])
            exact += ((a_ - h[j]) ** 2).sum(), ((b_ - h[j]) ** 2).sum()
            e1, nrm = e1 + ((a_ - b_) ** 2).sum(), nrm + (b_**2).sum()
    want = ref.unbf(ref.p13_fold(Y, ssq, rt, w, ex, M))
    e1, e2 = float(np.sqrt(e1 / nrm)), float(np.sqrt(((part - want) ** 2).mean()) / rms)
    exact = np.sqrt(exact / nrm)
    good = e1 < 0.02 and e2 < 0.02 and exact[0] < 1.1 * exact[1]
    print(
        "ok  " if good else "FAIL",
        f"{tag}: against k_cb_moe_fused_m64_ergo: up output rms difference {e1:.2e}, AR2b {e2:.2e}; "
        f"error of the up output against float64: here {exact[0]:.3e}, there {exact[1]:.3e}",
    )
    return good


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--case", default="7:12")
    ap.add_argument("--mode", default="all", choices=("all", "dn", "px", "e1", "front"))
    ap.add_argument("--flag", default="readback")
    ap.add_argument("--flags", type=int, default=2)
    ap.add_argument("--seq", type=int, default=5)
    ap.add_argument("--rank", type=int, default=1)
    ap.add_argument("--engine")
    ap.add_argument("--nohook", action="store_true", help="P11 and P13 make their preloads themselves")
    ap.add_argument("--waitcheck", action="store_true")
    A = ap.parse_args()
    Tables.hook = not A.nohook
    os.makedirs(A.work, exist_ok=True)
    good = True
    img = image(A.work, A.flag, A.mode) if A.mode in ("all", "dn") else None
    for c in A.case.split(","):
        M, _, n = c.partition(":")
        good &= (
            case(A, img, int(M), n)
            if img
            else front(A, int(M))
            if A.mode == "front"
            else resets(A, int(M), n, A.mode.upper())
        )
    print("PASS" if good else "FAIL")
    sys.exit(not good)
