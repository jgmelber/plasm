# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""4-GPU test + timing of the fused all-reduce + tail kernels (k_cb_ar_tail_tp4_ergo.asm).

  flock ~/plasm_work/ops/gpu.lock python3 tests/ar_tail_bench.py --M 42 [--hops 1|2] [--norm] [--add] [--wg N]

--w1 tests k_cb_ar1w_tail_tp4_ergo (one hop, 32 single-wave workgroups a row).
Every timed iteration runs 3 all-reduces (6 with --w1, whose exchange slots need a new epoch every time a slot comes
round), rotating slots, each on its own residual / output buffers; the time printed is that of one. The residual is updated in place, so the checked run uses one iteration (--iters 1 --warm 0
semantics: the reference applies the update as often as krun ran it). Checks: res / out against numpy, the 4 GPUs
bit-identical, every used inbox range back at the 0x8000 sentinel.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KD = Path(os.environ.get("AR_KDIR", HERE.parent / "build"))
KRUN = Path(os.environ.get("AR_KRUN", HERE.parent.parent / "tep4/build/krun"))
H = 8192
INBOX = 192 << 20


def b2f(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def f2b(x):
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF).astype(np.uint16)


def san(u):
    u = u.copy()
    u[u == 0x8000] = 0
    return u


def rms(x):
    return 1.0 / np.sqrt((x.astype(np.float64) ** 2).mean(-1, keepdims=True) + 1e-12)


ap = argparse.ArgumentParser()
ap.add_argument("--M", type=int, required=True)
ap.add_argument("--hops", type=int, default=0)
ap.add_argument("--w1", action="store_true")
ap.add_argument("--norm", action="store_true")
ap.add_argument("--add", action="store_true")
ap.add_argument("--wg", type=int, default=0)
ap.add_argument("--iters", type=int, default=20)
ap.add_argument("--check", type=int, default=1)
ap.add_argument("--kernel", default="")
ap.add_argument(
    "--prof", action="store_true", help="kernels built with -DPROF: print the cycle stamps of the timed run"
)
ap.add_argument("--work", default=os.path.expanduser("~/plasm_work/exp/ar_work"))
a = ap.parse_args()
M = a.M
hops = 1 if a.w1 else a.hops or (1 if M <= 64 else 2)
wg = M * 32 if a.w1 else a.wg or min(M, 256)
NS = 6 if a.w1 else 3
kern = a.kernel or f"k_cb_ar{'1w' if a.w1 else hops}_{'norm' if a.norm else 'tail'}_tp4_ergo.bin"
wd = Path(a.work) / f"tail{'1w' if a.w1 else hops}{'n' if a.norm else ''}_M{M}"
wd.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7 + M)
X = []
for g in range(4):
    x = (rng.standard_normal((M, H)) * (0.5 + g)).astype(np.float32)
    x[rng.random((M, H)) < 0.01] = 0
    u = (x.view(np.uint32) >> 16).astype(np.uint16)
    u[rng.random((M, H)) < 0.002] = 0x8000
    X.append(u)
    u.tofile(wd / f"a{g}.bin")
v = lambda lo, hi: rng.uniform(lo, hi, H).astype(np.float32)
W = dict(pw=v(0.2, 2), bc=v(0.05, 0.5), rc=v(0.5, 1), nw=v(0.2, 2))  # noqa: C408
for k, t in W.items():
    t.tofile(wd / f"{k}.bin")
res0 = (rng.standard_normal((M, H)) * 3).astype(np.float32)
res0.tofile(wd / "res.bin")
add = (rng.standard_normal((M, H)) * 1.5).astype(np.float32)
add.tofile(wd / "add.bin")
L = ["gpus 4"]
for g in range(4):
    L += [
        f"on {g}",
        f"bufp2p rs{g} {INBOX} u16 0x8000",
        f"bufp2p ag{g} {INBOX} u16 0x8000",
        f"buf a{g} {M * H * 2} file {wd / f'a{g}.bin'}",
    ]
    L += [f"buf {k}{g} {H * 4} file {wd / f'{k}.bin'}" for k in W] + [f"buf add{g} {M * H * 4} file {wd / 'add.bin'}"]
    if a.prof:
        L.append(f"buf dbg{g} {8192 * 64} zero")
    for s in range(NS):
        L += [f"buf res{g}_{s} {M * H * 4} file {wd / 'res.bin'}", f"buf out{g}_{s} {M * H * 2} zero"]
for s in range(NS):
    for g in range(4):
        L += [
            f"on {g}",
            f"kernel {KD / kern}",
            f"block {32 if a.w1 else 256}",
            f"grid {wg}",
            f"kargs {176 if a.prof else 160}",
        ]
        P = [(8 * p, f"rs{p}") for p in range(4)] + [(0x20 + 8 * p, f"ag{p}") for p in range(4)]
        P += [
            (0x40, f"a{g}"),
            (0x48, f"res{g}_{s}"),
            (0x70, f"pw{g}"),
            (0x78, f"bc{g}"),
            (0x80, f"rc{g}"),
            (0x88, f"nw{g}"),
            (0x90, f"out{g}_{s}"),
        ]
        if a.add:
            P.append((0x98, f"add{g}"))
        if a.prof:
            P.append((0xA0, f"dbg{g}"))
        L += [f"arg {o:#x} ptr {n}" for o, n in P] + [f"arg {o:#x} null" for o in ([0x60] if a.add else [0x60, 0x98])]
        L += [
            f"arg {o:#x} u32 {x}"
            for o, x in (
                (0x50, g),
                (0x54, M),
                (0x58, s % 3 << 26),
                (0x5C, s + 1 if a.w1 else s << 26),
                (0x68, wg),
                (0x6C, 1 << 18),
            )
        ] + ["stage"]


def run(warm, iters, dump):
    T = L + [f"timestaged {warm} {iters}"]
    if a.prof and not dump:
        T.append(f"dump dbg0 {wd / 'dbg.o'}")
    if dump:
        for g in range(4):
            for s in range(NS):
                T += [f"dump res{g}_{s} {wd / f'r{g}_{s}.o'}", f"dump out{g}_{s} {wd / f'o{g}_{s}.o'}"]
            rb = 16384 if hops == 1 else 4096
            for nm in ("rs", "ag"):
                for s in range(3):
                    for r in range(4):
                        if a.w1 and nm == "rs" and r == g:
                            continue  # the row exchange records live there
                        T.append(f"dump {nm}{g} {wd / f'{nm}{g}_{s}_{r}.o'} {(s << 26) + (r << 24)} {M * rb}")
    (wd / "spec.txt").write_text("\n".join(T) + "\n")
    p = subprocess.run([str(KRUN), str(wd / "spec.txt")], capture_output=True, text=True, timeout=300)  # noqa: PLW1510
    if p.returncode:
        print((p.stdout + p.stderr)[-2500:])
        sys.exit(f"krun rc={p.returncode}")
    return (
        float(
            [l for l in p.stdout.splitlines() + p.stderr.splitlines() if "timestaged" in l][-1]
            .split(":")[1]
            .split("us")[0]
        )
        / NS
    )


msg = ""
if a.check:
    n = 2
    run(1, 1, True)  # krun runs warm + iters = 2 iterations
    xs = [b2f(san(u)) for u in X]
    br = ((xs[0] + xs[1]) + xs[2]) + xs[3]
    if hops == 2:
        br = b2f(san(f2b(br)))
    if a.add:
        br = br + add
    if a.norm:
        ref = br * rms(br) * W["pw"]
        refo = None
    else:
        ref = res0.astype(np.float64)
        for _ in range(n):
            ref = W["rc"] * ref + W["bc"].astype(np.float64) * W["pw"] * br * rms(br)
        refx = ref * rms(ref) * W["nw"]
        refo = f2b(refx.astype(np.float32))
    rowrms = 1 / rms(ref)
    ok = True
    me = 0
    mo = 0
    nd = 0
    for s in range(NS):
        r = [np.fromfile(wd / f"r{g}_{s}.o", np.float32).reshape(M, H) for g in range(4)]
        ok &= all(np.array_equal(r[0].view(np.uint32), q.view(np.uint32)) for q in r[1:])
        me = max(me, float((np.abs(r[0] - ref) / (np.abs(ref) + rowrms)).max()))
        if refo is not None:
            o = [np.fromfile(wd / f"o{g}_{s}.o", np.uint16).reshape(M, H) for g in range(4)]
            ok &= all(np.array_equal(o[0], q) for q in o[1:])
            e = np.abs(b2f(o[0]).astype(np.float64) - refx) - np.abs(refx) * 2.0**-8 * 1.0001  # beyond half a bf16 ulp
            mo = max(mo, float(e.max()))
            nd = max(nd, float((o[0] != refo).mean()))
    clean = all(
        np.all(np.fromfile(f, np.uint16) == 0x8000) for f in list(wd.glob("rs*_*.o")) + list(wd.glob("ag*_*.o"))
    )
    good = ok and clean and me < 1e-6 and mo < 4e-6 and nd < 1e-3
    msg = f"{'PASS' if good else 'FAIL'} same={ok} clean={clean} res_err={me:.1e} out_err={mo:.1e} ({nd:.1e} differ)"
    for f in wd.glob("*.o"):
        f.unlink()
t = run(3, a.iters, False) if a.iters else 0
if a.prof:
    d = np.fromfile(wd / "dbg.o", np.uint32).reshape(-1, 16)[:wg, :11].astype(np.int64)
    d = (d - d[:, :1]) & 0xFFFFFFFF
    print(
        "stamps (cycles, median over workgroups; stamps a kernel does not set are garbage):",
        " ".join(f"{i}:{int(np.median(d[:, i]))}" for i in range(11)),
    )
print(f"{kern[:-14]:12s} M={M:<5d} wg={wg:<4d} add={int(a.add)} {t:7.2f} us  {msg}")
