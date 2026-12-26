# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""moe_fused_test.py: tests and times k_cb_moe_fused_m64_ergo (gen/gen_moe_fused.py) against the expert GEMM pair
ergo_moe_{up,dn}_m64_n256_k256_df and a float64 reference.

  moe_fused_test.py --krun KRUN --build DIR --work DIR [--runner "CMD.."] [--tables DIR] [--cases 998_12_0,s998,e7]
                    [--time] [--g N[,N]] [--ref TILES] [--img NAME[,NAME]]

Cases: ROWS_LAYER_GPU = a tile table dumped by the engine (--tables: m*, e*, t* files); sROWS[xSEED] = synthetic routing;
eSEED = edge cases (tiles of 1 to 64 rows, one expert in many tiles, experts 0 and 63); hSEED = five tiles of two experts. Suffixes: :h / :l experts with the most /
fewest rows first, :x launch only the live tiles.
Every case: y and mid of the live rows must be the same bytes as from the pair, twice; --ref tiles are checked against numpy.
The pair runs with a barrier between its two dispatches here (krun has no barrier-free enqueue)."""

import argparse
import re
import subprocess
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--krun", required=True)
ap.add_argument("--build", required=True)
ap.add_argument("--work", required=True)
ap.add_argument("--runner", default="")
ap.add_argument("--tables")
ap.add_argument("--cases", default="e1,s998")
ap.add_argument("--img", default="k_cb_moe_fused_m64_ergo")
ap.add_argument("--img-dir", help="look here for --img first")
ap.add_argument("--g", default="0", help="workgroups of the fused dispatch (0: one a task)")
ap.add_argument("--time", action="store_true")
ap.add_argument("--iters", type=int, default=20, help="timed iterations of three layers each")
ap.add_argument("--no-check", action="store_true")
ap.add_argument("--once", action="store_true", help="check each image with one dispatch, not two")
ap.add_argument("--ref", type=int, default=4)
a = ap.parse_args()
W = Path(a.work)
W.mkdir(parents=True, exist_ok=True)
TEP4 = Path(__file__).resolve().parents[2] / "tep4" / "kernels"
UP, DN = "ergo_moe_up_m64_n256_k256_df", "ergo_moe_dn_m64_n256_k256_df"
KDIR = Path(__file__).resolve().parents[1] / "kernels"
KARG = 144
MAXROWS = 4096


def iface(n):
    return {
        m[1]: int(m[2])
        for m in re.finditer(rf"^%define {n.upper()}_(\w+)\s+(\d+)", (TEP4 / f"{n}.inc").read_text(), re.MULTILINE)
    }


def image(n):
    p = Path(a.img_dir or a.build) / f"{n}.bin"
    return p if p.exists() else Path(a.build) / f"{n}.bin"


def meta(n, key):
    p = image(n).with_suffix(".inc")
    m = re.search(rf"_{key} (\d+)", (p if p.exists() else KDIR / f"{n}.inc").read_text())
    return int(m[1]) if m else 1


def data(n, size, seed, lo=0, hi=256):
    p = W / f"{n}.rnd"
    if not p.exists() or p.stat().st_size != size:
        np.random.default_rng(seed).integers(lo, hi, size, np.uint8).tofile(p)
    return p


def make_x():
    p = W / "x.rnd"
    if not p.exists():
        g = np.random.default_rng(5)
        (g.integers(0, 2, MAXROWS * 8192, np.uint8) << 7 | g.integers(24, 88, MAXROWS * 8192, np.uint8)).astype(
            np.uint8
        ).tofile(p)
    return p


def table(case):
    """-> tiles [(expert, rows)], M"""
    if case[0] == "e":
        g = np.random.default_rng(int(case[1:]))
        c = [64, 1, 16, 17, 32, 33, 48, 49, 63, 15, 31, 47] + [64] * 9 + [7] + list(g.integers(1, 65, 30))
        ex = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 63] + [20] * 10 + list(np.sort(g.integers(21, 63, 30)))
        return [(e, np.sort(g.choice(998, n, replace=False))) for e, n in zip(ex, c)], 998
    if case[0] == "h":  # five tiles, two experts
        g = np.random.default_rng(int(case[1:]))
        return [
            (e, np.sort(g.choice(998, n, replace=False))) for e, n in ((3, 64), (3, 64), (3, 10), (9, 64), (9, 5))
        ], 998
    if case[0] == "s":
        q = case[1:].split("x")
        M, g = int(q[0]), np.random.default_rng(int(q[1]) if len(q) > 1 else 0)
        lg = g.standard_normal((M, 256)) + 0.8 * g.standard_normal(256)
        ids = np.argsort(-lg, 1, kind="stable")[:, :8]
        ids = ids[:, :] if M else ids
        tl = []
        for e in range(64):
            r = np.nonzero((ids == e).any(1))[0]
            tl += [(e, r[i : i + 64]) for i in range(0, len(r), 64)]
        return tl, M
    r = int(case.split("_")[0])
    d = Path(a.tables)
    n = int(np.fromfile(d / f"m{case}", np.uint32)[0])
    bm = 32 if r < 680 else 64
    e = np.fromfile(d / f"e{case}", np.int32)[:n] & 63
    t = np.fromfile(d / f"t{case}", np.int32)[: n * bm].reshape(n, bm)
    tl = []
    for x in range(64):  # re-tile to 64 rows
        q = t[e == x]
        q = q[q >= 0]
        tl += [(x, q[i : i + 64]) for i in range(0, len(q), 64)]
    return tl, r


E4M3 = np.array(
    [
        (-1) ** (c >> 7)
        * ((c & 7) / 8 * 2.0**-6 if (c >> 3 & 15) == 0 else (1 + (c & 7) / 8) * 2.0 ** ((c >> 3 & 15) - 7))
        for c in range(256)
    ]
)
FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def weights(nm, e, N, K):
    """expert e's matrix [N, K] in float64 from the preshuffled files"""
    w = (
        np.fromfile(W / f"{nm}.rnd", np.uint8, N * K // 2, offset=e * N * K // 2)
        .reshape(N // 16, K // 32, 16, 16)
        .transpose(0, 2, 1, 3)
        .reshape(N, K // 2)
    )
    s = (
        np.fromfile(W / f"{nm}s.rnd", np.uint8, N * K // 32, offset=e * N * K // 32)
        .reshape(N // 32, K // 128, 32, 4)
        .transpose(0, 2, 1, 3)
        .reshape(N, K // 32)
    )
    v = np.stack([FP4[w & 15], FP4[w >> 4]], -1).reshape(N, K)
    return v * np.repeat(np.exp2(s.astype(float) - 127), 32, 1)


def deq(q, s):
    return E4M3[q] * np.repeat(np.exp2(s.astype(float) - 127), 32, 1)


def reference(tl, k, y, mid, mids):
    """tile k against float64: up on x, down on the GPU's own up output"""
    e, rows = tl[k]
    n = len(rows)
    x = np.fromfile(W / "x.rnd", np.uint8).reshape(-1, 8192)[rows]
    xs = np.fromfile(W / "xs.rnd", np.uint8).reshape(-1, 256)[rows]
    h = np.maximum(deq(x, xs) @ weights("wu", e, 4096, 8192).T, 0) ** 2
    q, s = mid[k, :n], mids[k, :n]
    g = deq(q, s)
    amax = np.abs(h.reshape(n, -1, 32)).max(-1)
    want = np.maximum(np.ceil(np.log2(np.maximum(amax, 1e-300) / 448)) + 127, 1)
    es = np.abs(want - s).max()
    eu = (np.abs(g - h) / (np.repeat(np.exp2(s - 127.0), 32, 1) * 2.0**-10 + np.abs(h) * 0.0626)).max()
    r = g @ weights("wd", e, 8192, 4096).T
    b = (y[k, :n].astype(np.uint32) << 16).view(np.float32).astype(float)
    ed = (np.abs(b - r) / (1e-3 * np.sqrt((r**2).mean()) + np.abs(r) * 2.0**-8)).max()
    ok = es <= 1 and eu <= 1.01 and ed <= 1
    print(
        f"    {'PASS' if ok else 'FAIL'} float64 tile {k} (expert {e}, {n} rows): scale steps {es:.0f}, up {eu:.3f}, down {ed:.3f} of the limit"
    )
    return ok


def main():
    data("wu", 1 << 30, 1), data("wd", 1 << 30, 2), data("wus", 1 << 26, 3, 117, 121), data("wds", 1 << 26, 4, 117, 121)
    make_x(), data("xs", MAXROWS * 256, 6, 124, 129)
    L = ["gpus 1", "on 0"] + [
        f"buf {n} {(W / f'{n}.rnd').stat().st_size} file {W}/{n}.rnd" for n in ("wu", "wus", "wd", "wds", "x", "xs")
    ]
    T = 330
    L += [
        f"buf mid {T * 64 * 4096} zero",
        f"buf mids {T * 64 * 128} zero",
        f"buf y {T * 64 * 16384} zero",
        "buf fl 1048576 zero",
    ]
    ui, di = iface(UP), iface(DN)
    imgs = [("pair", 0)] + [(i, int(g)) for i in a.img.split(",") for g in a.g.split(",")]
    jobs, ep = [], 0

    def stage(im, g, k, M, mx, n, up_dn=(True, True)):
        nonlocal ep
        ep += 1
        if im != "pair":
            nwg, cl = (
                g or (mx + 15) // 16 * 16 * 48,
                meta(im, "CLUSTER"),
            )  # cl > 1 needs a krun with the cluster directive
            o = (
                [f"kernel {image(im)}", "block 128", f"grid {nwg}"]
                + ([f"cluster {cl}"] if cl > 1 else [])
                + [f"lds {meta(im, 'LDS')}", f"kargs {KARG + 112}"]
            )
            ptr = ("mid", "mids", "x", "xs", "wu", "wus", f"te{k}", f"tt{k}", f"me{k}")
            o += [f"arg {8 * i} ptr {p}" for i, p in enumerate(ptr)] + [
                f"arg 72 u32 {nwg}",
                f"arg 76 u32 {M}",
                "arg 80 ptr fl",
                f"arg 88 u32 {ep}",
            ]
            return (
                o
                + [
                    f"arg {off} ptr {p}"
                    for off, p in ((96, "y"), (112, "mid"), (120, "mids"), (128, "wd"), (136, "wds"))
                ]
                + ["stage"]
                + (["cluster 1"] if cl > 1 else [])
            )
        o = []
        for nm, f, up in ((UP, ui, 1), (DN, di, 0)):
            o += [f"kernel {image(nm)}", "block 128", f"grid {mx * (16 if up else 32)}", f"lds {f['LDS']}", "kargs 128"]
            A = [
                ("KA_Y", "mid" if up else "y"),
                ("KA_X", "x" if up else "mid"),
                ("KA_XS", "xs" if up else "mids"),
                ("KA_W", "wu" if up else "wd"),
                ("KA_WS", "wus" if up else "wds"),
                ("KA_TILEE", f"te{k}"),
                ("KA_TILETOK", f"tt{k}"),
                ("KA_META", f"me{k}"),
                ("KA_GLOBAL_SCRATCH", "fl"),
            ]
            A += [("KA_YS", "mids")] if up else []
            o += [f"arg {f[x]} ptr {v}" for x, v in A] + [
                f"arg {f['KA_MAX_TILES']} u32 {mx}",
                f"arg {f['KA_N_X_ROWS']} u32 {M}",
                f"arg {f['KA_PROFILE_SCRATCH']} u32 {ep}",
                "stage",
            ]
        return o

    for k, c in enumerate(a.cases.split(",")):
        c, *opt = c.split(":")
        tl, M = table(c)
        if "h" in opt or "l" in opt:  # experts by rows, most (h) or fewest (l) first
            rows = {e: sum(len(r) for x, r in tl if x == e) for e in {e for e, _ in tl}}
            tl = sorted(tl, key=lambda t: (-rows[t[0]] if "h" in opt else rows[t[0]], t[0]))
        c = ":".join([c] + opt)
        n, P = len(tl), 8 * M
        mx = max(n, min((P + 64 * 63) // 64, 64 * ((M + 63) // 64), P))
        mx = n if "x" in opt else mx  # x: no idle workgroups
        assert mx <= T, mx
        te, tt = np.full(mx, -1, np.int32), np.full((mx, 64), -1, np.int32)
        for i, (e, r) in enumerate(tl):
            te[i], tt[i, : len(r)] = e, r
        for nm, v in (("te", te), ("tt", tt), ("me", np.array([n] + [0] * 15, np.int32))):
            v.tofile(W / f"{nm}{k}.in")
            L.append(f"buf {nm}{k} {v.nbytes} file {W}/{nm}{k}.in")
        job = dict(case=c, tl=tl, M=M, mx=mx, dumps=[], t=len(jobs))  # noqa: C408
        if not a.no_check:
            for j, (im, g) in enumerate(imgs + ([] if a.once else imgs[1:])):
                L += (
                    ["stage clear", f"load y {W}/zero.in", f"load mid {W}/zero.in"]
                    + stage(im, g, k, M, mx, n)
                    + ["timestaged 0 1"]
                )
                d = W / f"o{k}_{j}"
                L += [
                    f"dump y {d}y 0 {n * 64 * 16384}",
                    f"dump mid {d}m 0 {n * 64 * 4096}",
                    f"dump mids {d}s 0 {n * 64 * 128}",
                ]
                job["dumps"].append((im, g, str(d)))
        if a.time:
            for im, g in imgs:
                L += ["stage clear"]
                for _ in range(3):  # three epochs, so a flag never holds the current one
                    L += stage(im, g, k, M, mx, n)
                L += [f"timestaged 3 {a.iters}"]
        jobs.append(job)
    np.zeros(1 << 20, np.uint8).tofile(W / "zero.in")
    spec = W / "moe_fused.spec"
    spec.write_text("\n".join(L) + "\n")
    r = subprocess.run(a.runner.split() + [a.krun, str(spec)], capture_output=True, text=True)  # noqa: PLW1510
    if r.returncode:
        print(r.stdout[-1000:], r.stderr[-1000:])
        raise SystemExit(r.returncode)
    tm = iter(float(m[1]) for m in re.finditer(r"timestaged line \d+: ([\d.]+) us", r.stdout))
    good = True
    for job in jobs:
        tl = job["tl"]
        v = np.array([len(r) for _, r in tl])
        print(
            f"  case {job['case']}: {len(tl)} tiles, {len({e for e, _ in tl})} experts, {v.sum()} rows, {int(np.ceil(v / 16).sum())} blocks of 16, max_tiles {job['mx']}"
        )
        ref = None
        live = np.arange(64) < v[:, None]
        for im, g, d in job["dumps"]:
            next(tm)
            n = len(tl)
            y = np.fromfile(d + "y", np.uint16).reshape(n, 64, 8192)
            mid, mids = (
                np.fromfile(d + "m", np.uint8).reshape(n, 64, 4096),
                np.fromfile(d + "s", np.uint8).reshape(n, 64, 128),
            )
            for q in "yms":
                Path(d + q).unlink()
            if ref is None:
                ref = (y, mid, mids)
                nan = int(((y[live] & 0x7F80) == 0x7F80).sum())
                print(f"    pair: {nan} non-finite outputs, zero words {np.mean(y[live] == 0):.4f}")
                good &= nan == 0
                continue
            bad = [int((p[live] != q[live]).sum()) for p, q in zip((y, mid, mids), ref)]
            good &= not any(bad)
            print(
                f"    {'FAIL' if any(bad) else 'PASS'} {im} g={g}: different y / mid / scale words {bad}"
                + (f" tiles {np.nonzero((y != ref[0]).any(2) & live)[0][:8]}" if any(bad) else "")
            )
        if job["dumps"]:
            order = np.argsort(v, kind="stable")
            for k in sorted({int(order[i]) for i in np.linspace(0, len(tl) - 1, a.ref).astype(int)}) if a.ref else []:
                good &= reference(tl, k, y, mid, mids)
        if a.time:
            for im, g in imgs:
                print(f"    time {im:32s} g={g:<5d} {next(tm) / 3:7.1f} us up + down")
    print("ALL PASS" if good else "FAILED")
    raise SystemExit(not good)


main()
