#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""CPU check of the hc seam contract against golden model (layer-0 attention -> ffn seam).

Feeds the golden wo_b rank partials as 4 Lamport inbox slots (src_kind 1) into the CPU build of the
seam (hc_test/libhcseam_cpu.so) and compares S, xb, xn, coef_out with golden. Also checks the slots
are re-armed. Catches contract mismatches (delayed pre, comb transpose, eps, order) before the GPU.
  python3 -I cpu_seam_vs_golden.py cases/l0_attn.bin
"""

import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "hc", "hc_test"))
import test_hc_seam as T

M, D = 4, 5120


def records(path):
    b = open(path, "rb").read()  # noqa: SIM115
    assert b[:8] == b"DSV4SMK1"
    off, out = 8, {}
    while off < len(b):
        name = b[off : off + 32].rstrip(b"\0").decode()
        (n,) = struct.unpack("<Q", b[off + 32 : off + 40])
        out[name] = b[off + 40 : off + 40 + n]
        off += 40 + n
    return out


def bf(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def main():
    r = records(sys.argv[1])
    g = lambda k, dt, shape: np.frombuffer(r[k], dt).reshape(shape).copy()
    inbox = [g(f"e{k}.partial", np.uint16, (M, D)).view(np.uint32).copy() for k in range(4)]
    R = g("R", np.uint16, (M, 4, D))
    b = T.run_kernel(
        inbox,
        R,
        g("coef_in", np.float32, (M, 24)),
        g("hc_fn", np.float32, (24, 20480)),
        g("hc_base", np.float32, 24),
        g("hc_scale", np.float32, 3),
        g("ffn_norm_w", np.uint16, D),
        src_kind=1,
    )
    res = {
        "S": rel(bf(b["S"]), bf(g("e.S", np.uint16, (M, 4, D)))),
        "xb": rel(bf(b["xb"]), bf(g("e.xb", np.uint16, (M, D)))),
        "xn": rel(bf(b["xn"]), bf(g("e.xn", np.uint16, (M, D)))),
        "coef_out": rel(b["coef_out"], g("e.coef", np.float32, (M, 24))),
    }
    sum_ok = rel(bf(g("e.wo_b", np.uint16, (M, D))), sum(bf(g(f"e{k}.partial", np.uint16, (M, D))) for k in range(4)))
    rearmed = all((x == 0x80008000).all() for x in inbox)
    ok = all(v < 1e-2 for v in res.values()) and res["coef_out"] < 1e-3 and rearmed and b["err"][0] == 0
    for k, v in res.items():
        print(f"  seam {k:9s} rel vs golden {v:.2e}")
    print(f"  golden wo_b vs sum of rank partials rel {sum_ok:.2e}; slots re-armed {rearmed}; err {b['err'][0]}")
    print("SMOKE_SEAM_CPU_OK" if ok else "SMOKE_SEAM_CPU_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
