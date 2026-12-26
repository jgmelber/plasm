#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""GPU fixtures for k_dsv41_hc_seam: inputs + reference outputs (test_hc_seam.reference).
Format DSV4HCS1: u32 M, n_src, has_fn, src_kind; then src f32 [n_src][M][5120] (src_kind 1:
[4 ranks][2 partials][M][5120], pushed by dsv41_ar_push into Lamport inbox slots on the GPU), R bf16 [M][4][5120],
coef f32 [M][24], fn f32 [24][20480] (if has_fn), base f32 [24], scale f32 [3] (+pad 1),
w bf16 [5120]; expected: S bf16, xb bf16, coef f32 [M][24], xn bf16, xq u8 [M][5120], xs u8 [M][160]."""

import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_hc_seam as T


def write(path, M, ns, first=False, with_fn=True, seed=0):
    rng = np.random.default_rng(seed)
    src, R, coef, fn, base, scale, w = T.make(rng, M, ns, first)
    ref = T.reference(src, R, coef, fn if with_fn else None, base, scale, w)
    with open(path, "wb") as f:
        f.write(b"DSV4HCS1" + struct.pack("<4I", M, ns, int(with_fn), 0))
        f.writelines(np.ascontiguousarray(a).tobytes() for a in (src, R, coef))
        if with_fn:
            f.write(fn.tobytes())
        f.write(base.tobytes() + scale.tobytes() + b"\0" * 4 + w.tobytes())
        coef_ref = ref["coef"].astype(np.float32) if with_fn else np.zeros((M, 24), np.float32)
        f.writelines(
            np.ascontiguousarray(a).tobytes() for a in (ref["S"], ref["XB"], coef_ref, ref["XN"], ref["XQ"], ref["XS"])
        )


def write_lamport(path, M, seed):
    rng = np.random.default_rng(seed)
    _, R, coef, fn, base, scale, w = T.make(rng, M, 1)
    pa = (rng.standard_normal((4, M, 5120)) * 0.3).astype(np.float32)
    pb = (rng.standard_normal((4, M, 5120)) * 0.1).astype(np.float32)
    pa[1, 0, :8] = -0.0
    pb[1, 0, :8] = -0.0
    s = T.bf2f(T.bf16(pa + pb))
    s[s == 0] = 0.0
    ref = T.reference(s, R, coef, fn, base, scale, w)
    with open(path, "wb") as f:
        f.write(b"DSV4HCS1" + struct.pack("<4I", M, 4, 1, 1))
        f.write(np.ascontiguousarray(np.stack([pa, pb], 1)).tobytes())
        f.write(R.tobytes() + coef.tobytes() + fn.tobytes())
        f.write(base.tobytes() + scale.tobytes() + b"\0" * 4 + w.tobytes())
        f.writelines(
            np.ascontiguousarray(a).tobytes()
            for a in (ref["S"], ref["XB"], ref["coef"].astype(np.float32), ref["XN"], ref["XQ"], ref["XS"])
        )


def write_engram(path, M, seed):
    """kind 2: HC_POST (fn = norm_w = null) then HC_MIX (src_kind 2, S = null) on R2 = gated stream.
    Extra after w: R2 bf16 [M][4][5120]. Expected: S of the post, then xb, coef, xn, xq, xs of the mix."""
    rng = np.random.default_rng(seed)
    src, R, coef, fn, base, scale, w = T.make(rng, M, 4)
    post = T.reference(src, R, coef, fn, base, scale, w)
    R2 = T.bf16(T.bf2f(post["S"]) + (rng.standard_normal(post["S"].shape) * 0.05).astype(np.float32))
    eye = coef.copy()
    eye[:, 4:8] = 0
    eye[:, 8:24] = np.eye(4, dtype=np.float32).reshape(16)
    mix = T.reference(np.zeros((0, M, 5120), np.float32), R2, eye, fn, base, scale, w)
    assert np.array_equal(mix["S"], R2)
    with open(path, "wb") as f:
        f.write(b"DSV4HCS1" + struct.pack("<4I", M, 4, 1, 2))
        f.writelines(np.ascontiguousarray(a).tobytes() for a in (src, R, coef, fn))
        f.write(base.tobytes() + scale.tobytes() + b"\0" * 4 + w.tobytes() + R2.tobytes())
        f.writelines(
            np.ascontiguousarray(a).tobytes()
            for a in (post["S"], mix["XB"], mix["coef"].astype(np.float32), mix["XN"], mix["XQ"], mix["XS"])
        )


if __name__ == "__main__":
    out = sys.argv[1]
    for name, M, ns, first, fnp in (
        ("m6_src4", 6, 4, False, True),
        ("m12_src8", 12, 8, False, True),
        ("m13_src2", 13, 2, False, True),
        ("m96_src4", 96, 4, False, True),
        ("first_m6", 6, 0, True, True),
        ("final_m6", 6, 4, False, False),
    ):
        write(f"{out}/{name}.bin", M, ns, first, fnp, seed=M * 31 + ns)
        print("wrote", name)
    for name, M in (("engram_m6", 6), ("engram_m13", 13)):
        write_engram(f"{out}/{name}.bin", M, seed=M * 7 + 1)
        print("wrote", name)
    for name, M in (("lamport_m6", 6), ("lamport_m13", 13)):
        write_lamport(f"{out}/{name}.bin", M, seed=M * 101)
        print("wrote", name)
