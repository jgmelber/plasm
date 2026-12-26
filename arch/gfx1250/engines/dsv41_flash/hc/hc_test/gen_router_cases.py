#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""GPU fixtures for k_dsv41_router. Format DSV4RTR1: u32 M, E, top_k, max_tasks; xn bf16 [M][5120],
w bf16 [E][5120], bias f32 [E]; expected ids i32 [M][top_k], weights f32 [M][top_k], u32 n_tasks,
tasks [n_tasks] (208 B each, from dsv41_moe_build_tasks on the expected ids/weights)."""

import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_router as T
from test_hc_seam import bf16


def write(path, M, E, top_k, seed, hot=False):
    rng = np.random.default_rng(seed)
    xn = bf16((rng.standard_normal((M, 5120)) * (0.5 + rng.random((M, 1)))).astype(np.float32))
    w = bf16((rng.standard_normal((E, 5120)) * 0.02).astype(np.float32))
    bias = (rng.standard_normal(E) * 0.05).astype(np.float32)
    if hot:
        bias[7] = 100.0
    mt = T.max_tasks_bound(M, E, top_k)
    ids, wt, _ = T.reference(xn, w, bias, top_k)
    wt = wt.astype(np.float32)
    n, tasks = T.agy_tasks(ids, wt, E, top_k, mt)
    assert n >= 0
    with open(path, "wb") as f:
        f.write(b"DSV4RTR1" + struct.pack("<4I", M, E, top_k, mt))
        f.write(xn.tobytes() + w.tobytes() + bias.tobytes() + ids.tobytes() + wt.tobytes())
        f.write(struct.pack("<I", n) + tasks[:n].tobytes())


if __name__ == "__main__":
    out = sys.argv[1]
    for name, M, E, k, hot in (
        ("m6_e384", 6, 384, 6, False),
        ("m12_e384", 12, 384, 6, False),
        ("m96_e384_hot", 96, 384, 6, True),
        ("m40_e384_hot", 40, 384, 6, True),
        ("m5_e128_top3", 5, 128, 3, False),
        ("m77_e128_hot", 77, 128, 3, True),
        # big kernel only (--big); the M <= 96 kernels must reject them
        ("m300_e384_hot", 300, 384, 6, True),
        ("m1024_e384", 1024, 384, 6, False),
        ("m500_e128_hot", 500, 128, 3, True),
    ):
        write(f"{out}/rt_{name}.bin", M, E, k, seed=M * 7 + E, hot=hot)
        print("wrote", name)
