# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Test k_dsp_markov_wmma against numpy (float64) and k_dsp_markov_bias.

Same options as test_topk_hist_ergo.py. The old kernel must be within 1e-4 of the float64 result, the
new one within twice the old one's largest error; every other row of the logits must keep its bits.
--time also times bias + top-K, the two dispatches of a draft step, old pair against new pair.
"""

import argparse
import re
import sys

import numpy as np
from test_topk_hist_ergo import NEW, OLD, ROW, SLOT_STRIDE, Bench, V, lm_rows

STEP = 3  # the biased slot row


def bf16(a):
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    return ((u + ((u >> 16) & 1) + 0x7FFF) >> 16).astype(np.uint16)


def f32(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


class Markov(Bench):
    def setup(self, creq):
        rng = np.random.default_rng(23)
        self.w1 = bf16(rng.normal(0, 0.12, (262144, 256)).astype(np.float32))
        self.w2 = bf16(rng.normal(0, 0.8, (V, 256)).astype(np.float32))
        self.x = np.tile(lm_rows(rng, 8), (creq, 1)) + rng.normal(0, 1, (creq * 8, 1)).astype(np.float32)
        self.prev = rng.integers(0, 262144, 64).astype(np.uint32)
        self.prev[:4] = [0, 262143, 5, 5]
        for n in ("w1", "w2", "x", "prev"):
            getattr(self, n).tofile(self.path(n))
        temps = np.where(np.arange(creq) % 4 == 0, 0, 0.8).astype(np.float32)
        temps.tofile(self.path("temps"))
        self.bufs = [
            f"buf logits {creq * SLOT_STRIDE} file {self.path('x')}",
            f"buf w1 {262144 * 512} file {self.path('w1')}",
            f"buf w2 {V * 512} file {self.path('w2')}",
            f"buf temps 1024 file {self.path('temps')}",
            "bufgtt cand 262144 zero",
            "bufgtt stats 4096 zero",
        ]

    def old(self, c, step=STEP):
        p = np.where(np.arange(64) < c, self.prev, 0).astype(np.uint32)
        p.tofile(self.path(f"prev{c}"))
        return [
            f"kernel {self.a.build}/k_dsp_markov_bias.bin",
            "block 256",
            "grid 256",
            "lds 65536",
            "kargs 40",
            f"arg 0 ptr logits {step * ROW}",
            "arg 8 ptr w2",
            "arg 16 ptr w1",
            f"arg 24 u32 {c}",
            f"arg 28 u32 {SLOT_STRIDE}",
            f"arg 32 ptr prev{c}",
        ]

    def new(self, c, step=STEP):
        w = self.a.waves
        return [
            f"kernel {self.a.dsbuild}/k_dsp_markov_wmma.bin",
            f"block {32 * w}",
            f"grid {4096 // w}",
            "lds 0",
            "kargs 288",
            f"arg 0 ptr logits {step * ROW}",
            "arg 8 ptr w2",
            "arg 16 ptr w1",
            f"arg 24 u32 {c}",
            f"arg 28 u32 {SLOT_STRIDE}",
        ] + [f"arg {32 + 4 * i} u32 {self.prev[i]}" for i in range(c)]

    def prevs(self, cs):
        for c in cs:
            self.old(c)
        return [f"buf prev{c} 256 file {self.path(f'prev{c}')}" for c in cs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--krun", required=True)
    ap.add_argument("--build", required=True, help="serve/build")
    ap.add_argument("--dsbuild", required=True, help="serve/dspark/build")
    ap.add_argument("--work", required=True)
    ap.add_argument("--launch", default="")
    ap.add_argument("--waves", type=int, default=8, help="WG_WAVES of the image")
    ap.add_argument("--first", action="store_true", help="one request only")
    ap.add_argument("--time", action="store_true")
    a = ap.parse_args()
    b, bad = Markov(a), 0
    cs = [1] if a.first else [1, 2, 3, 6, 8, 9, 10, 14, 16, 17, 20, 24, 25, 32, 33, 48, 49, 64]
    b.setup(max(cs))
    W2 = f32(b.w2).astype(np.float64)
    for c in cs:
        L = b.bufs + b.prevs([c])
        n = c * SLOT_STRIDE
        for tag, k in (("old", b.old(c)), ("new", b.new(c))):
            L += [f"load logits {b.path('x')}"] + k + ["run", f"dump logits {b.path(tag)} 0 {len(b.x) * ROW}"]
        b.run("markov", L)
        rows = np.arange(c) * 8 + STEP
        ref = b.x[rows].astype(np.float64) + f32(b.w1[b.prev[:c]]).astype(np.float64) @ W2.T
        err = {}
        for tag in ("old", "new"):
            y = np.fromfile(b.path(tag), np.float32).reshape(-1, V)
            err[tag] = np.abs(y[rows] - ref).max()
            keep = np.setdiff1d(np.arange(len(b.x)), rows)
            if not np.array_equal(y[keep].view(np.uint32), b.x[keep].view(np.uint32)):
                bad += 1
                print(f"  FAIL c {c}: {tag} kernel changed another row")
        ok = err["old"] < 1e-4 and err["new"] <= 2 * err["old"] and np.abs(ref - b.x[rows]).max() > 0.5
        bad += not ok
        print(
            f"c {c:2d}: largest error old {err['old']:.2e} new {err['new']:.2e} (bias up to "
            f"{np.abs(ref - b.x[rows]).max():.1f}) {'ok' if ok else 'FAIL'}",
            flush=True,
        )
    if a.time:
        ts = [1, 3, 6, 10, 14, 20, 32]
        L = b.bufs + b.prevs(ts)
        for c in ts:
            L += b.old(c) + ["time 3 60"] + b.new(c) + ["time 3 60"]
            for bias, k in ((b.old(c), OLD), (b.new(c), NEW)):
                L += ["stage clear"] + bias + ["stage"] + b.kernel(k, c, SLOT_STRIDE)
                L += [f"arg 0 ptr logits {STEP * ROW}", "stage", "timestaged 3 60"]
        us = [float(v) for v in re.findall(r"^time[^:]*: ([0-9.]+) us", b.run("markov_time", L), re.MULTILINE)]
        for i, c in enumerate(ts):
            o, n, po, pn = us[4 * i : 4 * i + 4]
            print(f"time c {c:2d}: bias {o:6.2f} -> {n:6.2f} us, bias + top-K {po:6.2f} -> {pn:6.2f} us")
    print("FAILED" if bad else "PASSED")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
