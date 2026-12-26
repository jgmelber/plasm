# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Test k_cb_lmhead_topk_hist_ergo against numpy and k_cb_lmhead_sample_topk_ergo.

  test_topk_hist_ergo.py --krun KRUN --build BUILD_DIR --work DIR [--launch "CMD ..."] [--time]

KRUN is tools/krun, BUILD_DIR holds the kernel images, DIR receives specs and data, and --launch is
put in front of the krun command (GPU locks). Candidates and m must match numpy bit for bit (y
descending, equal y by ascending id); Z within 1e-5. The scale is rcp(T) of the GPU, so it is
taken from the candidates: the float within 2 ulp of 1/T that reproduces all of them.
"""

import argparse
import os
import re
import shlex
import subprocess
import sys

import numpy as np

V = 65536
ROW = V * 4
SLOT_STRIDE = 8 * ROW  # the drafter's request stride
VOFF = 131072
NEW, OLD = "k_cb_lmhead_topk_hist_ergo", "k_cb_lmhead_sample_topk_ergo"
LDS = {NEW: 6720, OLD: 1536}


def lm_rows(rng, n):
    x = rng.normal(-1.0, 2.2, (n, V)).astype(np.float32)
    for r in range(n):
        k = int(rng.integers(20, 400))
        ix = rng.choice(V, k, replace=False)
        x[r, ix] += rng.exponential(4.0, k).astype(np.float32) + 2.0
    return x


def edge_rows(rng):
    inf = np.float32(np.inf)
    n = lambda s=3.0: rng.normal(0, s, V).astype(np.float32)
    c = {"all zero": np.zeros(V), "all equal -7.25": np.full(V, -7.25), "all -inf": np.full(V, -inf)}
    a = n()
    a[1234] = 1000
    c["one huge"] = a
    a = n()
    a[65535] = 1e30
    c["one enormous, last id"] = a
    a = n()
    a[rng.choice(V, 100, False)] = 20
    c["100 equal maxima"] = a
    a = n()
    a[rng.choice(V, 600, False)] = 20
    c["600 equal maxima"] = a
    a = n()
    a[:3000] = 20
    c["3000 equal maxima, low ids"] = a
    a = n()
    a[rng.random(V) < 0.3] = -inf
    c["30% -inf"] = a
    for k in (1, 40, 63, 64, 65, 200):
        a = np.full(V, -inf)
        a[rng.choice(V, k, False)] = rng.normal(0, 1, k)
        c[f"{k} finite"] = a
    a = np.full(V, -3.0)
    a[[5, 70, 60000]] = [1, 2, 3]
    c["3 above ties"] = a
    a = n()
    a[:400] += 15
    c["clustered ids"] = a
    a = n()
    a[2048 * np.arange(32)] += 30
    a[2048 * np.arange(32) + 1] += 30
    c["one lane"] = a
    c["tiny spread at 30"] = rng.normal(0, 1e-6, V) + 30
    c["all negative"] = rng.normal(0, 3e-3, V) - 50
    c["steps of 1/8"] = np.round(n() * 8) / 8
    c["uniform"] = rng.random(V)
    c["signed zeros"] = np.where(rng.random(V) < 0.5, 0.0, -0.0)
    a = np.minimum(n(), 0)
    a[a == 0] = np.where(rng.random((a == 0).sum()) < 0.5, 0.0, -0.0)
    c["max is +-0"] = a
    a = n()
    a[[9, 77, 4096]] = inf
    c["3 +inf"] = a
    c["ascending"] = np.arange(V) * 1e-3
    c["descending"] = -np.arange(V) * 1e-3
    c["denormals"] = rng.random(V) * 1e-39
    return list(c), np.stack([np.asarray(a, np.float32) for a in c.values()])


class Bench:
    def __init__(self, a):
        self.a = a
        os.makedirs(a.work, exist_ok=True)

    def path(self, n):
        return os.path.join(self.a.work, n)

    def run(self, name, lines):
        p = self.path(name + ".spec")
        with open(p, "w") as f:
            f.write("gpus 1\non 0\n" + "\n".join(lines) + "\n")
        r = subprocess.run(shlex.split(self.a.launch) + [self.a.krun, p], capture_output=True, text=True)  # noqa: PLW1510
        if r.returncode:
            sys.exit(
                f"{r.stdout}{r.stderr}\nkrun exit status {r.returncode}"
                + (" (GPU timeout)" if r.returncode == 2 else "")
            )
        return r.stdout

    def kernel(self, k, R, stride, K=64):
        return [
            f"kernel {self.a.build}/{k}.bin",
            "block 1024",
            f"grid {R}",
            f"lds {LDS[k]}",
            "kargs 64",
            "arg 0 ptr logits",
            "arg 8 ptr temps",
            "arg 16 ptr cand",
            "arg 24 ptr stats",
            f"arg 32 u32 {stride}",
            f"arg 36 u32 {V}",
            f"arg 40 u32 {VOFF}",
            f"arg 44 u32 {R}",
            f"arg 48 u32 {K}",
        ]

    def data(self, x, temps, rows):
        x.tofile(self.path("logits.f32"))
        np.asarray(temps, np.float32).tofile(self.path("temps.f32"))
        return [
            f"buf logits {rows * ROW} file {self.path('logits.f32')}",
            f"buf temps {4 * len(temps)} file {self.path('temps.f32')}",
            f"bufgtt cand {rows * 512} fill 170",
            f"bufgtt stats {rows * 8} fill 170",
        ]


def scale_of(T, x, ids, y):
    if not T > np.float32(1e-4):
        return np.float32(1)
    s = np.float32(1) / np.float32(T)
    lo = np.nextafter(np.nextafter(s, np.float32(0)), np.float32(0))
    fin = np.isfinite(x[ids])
    for _ in range(5):
        if ((x[ids] * lo + np.float32(0))[fin] == y[fin]).all():
            return lo
        lo = np.nextafter(lo, np.float32(np.inf))
    return None


def check(x, T, K, cand, stats, exact_ids=True):
    """-> (error text or None, relative Z error)"""
    y, ids = cand[:, 0].view(np.float32), cand[:, 1].astype(np.int64) - VOFF
    if (ids < 0).any() or (ids >= V).any():
        return "id out of range", 0
    with np.errstate(all="ignore"):
        s = scale_of(T, x, ids, y)
        if s is None:
            return "y is not x * rcp(T)", 0
        yy = x * s + np.float32(0)
        order = np.lexsort((np.arange(V), -yy.astype(np.float64)))[:K]
        m = yy.max()
        Z = np.exp(yy.astype(np.float64) - np.float64(m)).sum()
    if not (yy[order] == y).all():
        return f"values differ from rank {int(np.argmax(yy[order] != y))}", 0
    if exact_ids and not (order == ids).all():
        return f"ids differ from rank {int(np.argmax(order != ids))}", 0
    gm, gz = stats
    if not gm == m:  # noqa: SIM201
        return f"m {gm} expected {m}", 0
    ez = 0 if (np.isnan(Z) and np.isnan(gz)) else abs(gz - Z) / Z
    return (None if ez <= 1e-5 else f"Z {gz} expected {Z}"), ez


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--krun", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--launch", default="")
    ap.add_argument("--first", action="store_true", help="one LM-like row only")
    ap.add_argument("--time", action="store_true")
    a = ap.parse_args()
    b = Bench(a)
    rng = np.random.default_rng(17)
    bad = 0

    def compare(tag, names, x, temps, R, stride, K, kernels=(NEW, OLD)):
        nonlocal bad
        rows = [r * stride // ROW for r in range(R)]
        L = b.data(x, temps, len(x))
        for i, k in enumerate(kernels):
            L += b.kernel(k, R, stride, K) + [
                "run",
                f"dump cand {b.path(f'cand{i}')} 0 {R * K * 8}",
                f"dump stats {b.path(f'stats{i}')} 0 {R * 8}",
            ]
        b.run("topk", L)
        out = [
            (
                np.fromfile(b.path(f"cand{i}"), np.uint32).reshape(R, K, 2),
                np.fromfile(b.path(f"stats{i}"), np.float32).reshape(R, 2),
            )
            for i in range(len(kernels))
        ]
        ez, n = 0, 0
        for r in range(R):
            err, e = check(x[rows[r]], np.float32(temps[r]), K, out[0][0][r], out[0][1][r])
            ez = max(ez, e)
            if err is None and len(kernels) > 1 and np.isfinite(x[rows[r]]).sum() >= K:
                if not (out[0][0][r, :, 0].view(np.float32) == out[1][0][r, :, 0].view(np.float32)).all():
                    err = "values differ from the old kernel"
                elif not out[0][1][r, 0] == out[1][1][r, 0]:  # noqa: SIM201
                    err = "m differs from the old kernel"
            if err:
                n += 1
                print(f"  FAIL row {r} ({names[r] if names else 'LM-like'}, T {temps[r]:.3f}): {err}")
        bad += n
        print(f"{tag:34s} R {R:3d} K {K:2d}: {R - n} rows ok, {n} bad, max Z error {ez:.1e}", flush=True)

    t = lambda n: np.where(np.arange(n) % 4 == 0, 0, 0.6 + 0.4 * rng.random(n)).astype(np.float32)
    if a.first:
        compare("first", None, lm_rows(rng, 1), t(1), 1, SLOT_STRIDE, 64, (NEW,))
        return bad != 0
    x = lm_rows(rng, 256)
    for R in (1, 3, 6, 10, 14, 20, 32):
        compare("draft step", None, x[: 8 * R], t(R), R, SLOT_STRIDE, 64)
    for R in (7, 42, 98, 224):
        compare("contiguous rows", None, x[:R], t(R), R, ROW, 64)
    names, e = edge_rows(rng)
    for T in (0.0, 0.7):
        for K in (64, 63, 33, 10, 1):
            compare(f"edge rows, T {T}", names, e, np.full(len(e), T, np.float32), len(e), ROW, K)
    if a.time:
        L, tags = b.data(x, t(256), 256), []
        for R, stride in [(r, SLOT_STRIDE) for r in (1, 3, 6, 10, 14, 20, 32)] + [(r, ROW) for r in (7, 42, 98, 224)]:
            for k in (OLD, NEW):
                L += b.kernel(k, R, stride) + ["time 3 60"]
            tags.append((R, stride))
        us = [float(v) for v in re.findall(r"^time[^:]*: ([0-9.]+) us", b.run("topk_time", L), re.MULTILINE)]
        for i, (R, stride) in enumerate(tags):
            print(f"time R {R:3d} stride {stride // ROW} rows: old {us[2 * i]:6.2f} us, new {us[2 * i + 1]:6.2f} us")
    print("FAILED" if bad else "PASSED")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
