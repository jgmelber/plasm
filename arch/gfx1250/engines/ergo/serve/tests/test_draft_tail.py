# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Run the end of a drafter step on one GPU: final norm, LM head, then Markov bias + top-K for each of
the K drafts, once with the current kernels and once with those of --dsp-lm-rows, --lm-dense,
--dsp-fast-markov and --fast-topk, with the row addresses of dspark_runner.asm. The previous tokens are
given: the merge of the GPUs on the host is not part of it.

The normed rows must have the same bits, the biased logits must be within 1e-4 of float64 (new kernels:
within twice the current ones' error), and the candidates of either chain the exact top 64 of its own
logits. --time also times both chains, all dispatches behind barriers. Other options: test_lmhead_rows.py.
"""

import argparse
import re
import sys

import numpy as np
from test_lmhead_rows import GUARD, SLOT, D, LmHead, Norm, bf16, f64
from test_topk_hist_ergo import NEW, OLD, ROW, V, check


class Tail(Norm):
    def setup(self, c, k):
        rng = np.random.default_rng(53)
        LmHead.setup(self, 8)
        bufs = self.bufs + Norm.setup(self, c, special=False)
        self.w1 = bf16(rng.normal(0, 0.12, (262144, 256)).astype(np.float32))
        self.w2 = bf16(rng.normal(0, 0.8, (V, 256)).astype(np.float32))
        self.prev = np.where(np.arange(64) < c, rng.integers(0, 262144, (SLOT, 64)), 0).astype(np.uint32)
        self.temps = np.where(np.arange(64) % 3 == 1, 0, 0.6 + 0.4 * rng.random(64)).astype(np.float32)
        for n in ("w1", "w2", "prev", "temps"):
            getattr(self, n).tofile(self.path(n))
        np.full((k * c + 2) * V, GUARD, np.uint32).tofile(self.path("guard"))
        bufs += [
            f"buf w1 {self.w1.nbytes} file {self.path('w1')}",
            f"buf w2 {self.w2.nbytes} file {self.path('w2')}",
            f"buf prev {self.prev.nbytes} file {self.path('prev')}",
            f"buf temps 256 file {self.path('temps')}",
        ]
        for t, rows in (("o", SLOT * c), ("n", k * c)):
            bufs += [
                f"buf h{t} {rows * D * 2} zero",
                f"buf y{t} {(rows + 2) * ROW} " + ("zero" if t == "o" else f"file {self.path('guard')}"),
                f"bufgtt c{t} {SLOT << 15} zero",
                f"bufgtt s{t} {SLOT << 9} zero",
            ]
        return bufs

    def topk(self, kern, t, c, s, stride):
        ptr = {0: f"y{t} {s * ROW}", 16: f"c{t} {s << 15}", 24: f"s{t} {s << 9}"}
        return [
            next((f"arg {o} ptr {p}" for o, p in ptr.items() if v.startswith(f"arg {o} ptr")), v)
            for v in self.kernel(kern, c, stride)
        ]

    def chain(self, new, c, k):
        t, rows = ("n", k) if new else ("o", SLOT)  # rows of a request in the logits
        lm = self.switched if new else self.current
        out = [Norm.new(self, c, k, "hn") if new else self.old(c, "ho"), lm(rows * c, f"h{t}", f"y{t}")]
        for s in range(k):
            args = [
                f"arg 0 ptr y{t} {s * ROW}",
                "arg 8 ptr w2",
                "arg 16 ptr w1",
                f"arg 24 u32 {c}",
                f"arg 28 u32 {rows * ROW}",
            ]
            if new:
                out.append(
                    [f"kernel {self.a.dsbuild}/k_dsp_markov_wmma.bin", "block 256", "grid 512", "lds 0", "kargs 288"]
                    + args
                    + [f"arg {32 + 4 * i} u32 {p}" for i, p in enumerate(self.prev[s])]
                )
            else:
                out.append(
                    [f"kernel {self.a.build}/k_dsp_markov_bias.bin", "block 256", "grid 256", "lds 65536", "kargs 40"]
                    + args
                    + [f"arg 32 ptr prev {s * 256}"]
                )
            out.append(self.topk(NEW if new else OLD, t, c, s, rows * ROW))
        return out


def test(b, c, k):
    L = b.setup(c, k)
    for new in (True, False):  # the current norm updates res_x: it runs last
        for d in b.chain(new, c, k):
            L += d + ["run"]
    for n in ("hn", "ho", "yn", "yo", "cn", "co", "sn", "so"):
        L += [f"dump {n} {b.path(n)}"]
    b.run("tail", L)
    load = lambda n, t, *s: np.fromfile(b.path(n), t).reshape(*s)
    src = np.arange(c * k) // k * SLOT + np.arange(c * k) % k
    hn, ho = load("hn", np.uint16, -1, D), load("ho", np.uint16, -1, D)[src]
    yn, yo = load("yn", np.float32, -1, V), load("yo", np.float32, -1, V)[src]
    b.x = ho
    req, step = np.arange(c * k) // k, np.arange(c * k) % k
    ref = b.logits(c * k) + f64(b.w1[b.prev[step, req]]) @ f64(b.w2).T
    en, eo = np.abs(yn[: c * k] - ref).max(), np.abs(yo - ref).max()
    bad = [] if np.array_equal(hn, ho) else ["normed rows differ"]
    if not (eo < 1e-4 and en <= 2 * eo):
        bad.append("logits")
    if (yn[c * k :].view(np.uint32) != GUARD).any():
        bad.append("rows behind the last one changed")
    same = 0
    for r in range(c * k):
        ids = []
        for t, y in (("n", yn), ("o", yo)):
            cand = load("c" + t, np.uint32, SLOT, 64, 64, 2)[step[r], req[r]]
            err, _ = check(
                y[r], b.temps[req[r]], 64, cand, load("s" + t, np.float32, SLOT, 64, 2)[step[r], req[r]], t == "n"
            )
            if err:
                bad.append(f"request {req[r]} draft {step[r]} {'new' if t == 'n' else 'current'} top-K: {err}")
            ids.append(cand[:, 1])
        same += np.array_equal(*ids)
    print(
        f"{c:2d} requests, K {k}: largest logit error current {eo:.2e} new {en:.2e}, same candidate list in {same} of "
        f"{c * k} rows {'FAIL: ' + '; '.join(bad[:3]) if bad else 'ok'}",
        flush=True,
    )
    return len(bad)


def main():
    ap = argparse.ArgumentParser()
    for n in ("--krun", "--build", "--dsbuild", "--work"):
        ap.add_argument(n, required=True)
    ap.add_argument("--launch", default="")
    ap.add_argument("--first", action="store_true", help="one request only")
    ap.add_argument("--time", action="store_true")
    a = ap.parse_args()
    b = Tail(a)
    cases = (
        [(1, 1)]
        if a.first
        else [(1, 6), (3, 6), (6, 6), (7, 7), (8, 6), (10, 6), (14, 6), (16, 6), (20, 6), (32, 6), (33, 3)]
    )
    bad = sum(test(b, c, k) for c, k in cases)
    if a.time and not bad:
        cs, k = [1, 3, 6, 10, 14, 20, 32], 6
        for c in cs:
            L = b.setup(c, k)
            for new in (False, True):
                L += ["stage clear"] + sum((d + ["stage"] for d in b.chain(new, c, k)), []) + ["timestaged 3 40"]  # noqa: RUF017
            us = [float(v) for v in re.findall(r"^timestaged[^:]*: ([0-9.]+) us", b.run("tail_time", L), re.MULTILINE)]
            print(
                f"time {c:2d} requests, K {k}: norm + LM head + {k} x (bias + top-K) {us[0]:7.2f} -> {us[1]:7.2f} us",
                flush=True,
            )
    print("FAILED" if bad else "PASSED")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
