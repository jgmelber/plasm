#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""CPU check of the fused GEMM epilogues against golden model (layer-0 attention, 4 ranks).

QROPE : golden wq_b output (rank slice) -> EPI_QROPE -> FP8 Q, vs golden bf16 Q after RoPE
        (golden keeps Q in bf16: expect FP8-level error, and the RoPE pair layout must agree)
MXFP8 : golden wo_a output (2 groups of the rank) -> EPI_MXFP8, vs golden wo_b input codes:
        the same act_quant recipe, so the bytes must match exactly
PUSH  : golden wo_b rank partial (f32 of bf16) -> EPI_PUSH -> inbox, must equal the bf16 bits
python3 -I cpu_epi_vs_golden.py cases/l0_attn.bin
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "gemm_test"))
sys.path.insert(0, HERE)
import test_gemm_epi as E
from cpu_seam_vs_golden import bf, records, rel

M, D = 4, 5120
E4M3 = np.array(
    [
        (np.ldexp(1 + (c & 7) / 8, ((c >> 3) & 15) - 7) if (c >> 3) & 15 else np.ldexp((c & 7) / 8, -6))
        * (-1 if c & 128 else 1)
        for c in range(256)
    ],
    np.float64,
)


def deq(q, qs):
    return E4M3[q] * np.ldexp(1.0, np.repeat(qs.astype(np.int64) - 127, 32, -1))


def main():
    r = records(sys.argv[1])
    g = lambda k, dt, shape: np.frombuffer(r[k], dt).reshape(shape).copy()
    rot = g("rot", np.float32, (M, 32, 2))
    pos = g("pos", np.uint32, M)
    ok = True
    for k in range(4):
        y = bf(g(f"g{k}.wq_b", np.uint16, (M, 8192))).copy()
        q, qs = np.zeros((M, 8192), np.uint8), np.zeros((M, 256), np.uint8)
        E.run(3, y, 1, M, 8192, 8192, 4, q=q, qs=qs, q_ld=8192, qs_ld=256, rot=rot, pos=pos)
        eq = bf(g(f"e{k}.q", np.uint16, (M, 8192)))
        rq = rel(deq(q, qs), eq)
        rope = rel(deq(q, qs).reshape(M, 16, 512)[..., 448:], eq.reshape(M, 16, 512)[..., 448:])
        qb = float((q != g(f"e{k}.q8", np.uint8, (M, 8192))).mean())
        qsb = float((qs != g(f"e{k}.q8s", np.uint8, (M, 256))).mean())
        y = bf(g(f"g{k}.wo_a", np.uint16, (M, 2048))).copy()
        x, xs = np.zeros((M, 2048), np.uint8), np.zeros((M, 64), np.uint8)
        # wo_a output is [M][2 groups][1024]: run as G=2, N=1024, y_g = M*1024 (the kernel's layout)
        yg = np.ascontiguousarray(y.reshape(M, 2, 1024).transpose(1, 0, 2))
        E.run(2, yg, 2, M, 1024, 1024, 4, q=x, qs=xs, q_ld=2048, qs_ld=64)
        dx = int((x != g(f"e{k}.wo_b_x", np.uint8, (M, 2048))).sum())
        ds = int((xs != g(f"e{k}.wo_b_xs", np.uint8, (M, 64))).sum())
        part = g(f"e{k}.partial", np.uint16, (M, D))
        y = bf(part).copy()
        inbox = np.full((M, D // 2), 0x80008000, np.uint32)
        E.run(1, y, 1, M, D, D, 4, dst=[inbox], dst_ld=D)
        dp = int((inbox.view(np.uint16).reshape(M, D) != np.where(part == 0x8000, 0, part)).sum())
        good = rq < 4e-2 and rope < 4e-2 and dx == 0 and ds == 0 and dp == 0 and qb < 2e-2 and qsb < 2e-2
        ok &= good
        print(
            f"  rank {k}: QROPE Q rel {rq:.2e} (rope cols {rope:.2e}), bytes vs golden FP8 Q {qb:.1e}+{qsb:.1e}; MXFP8 bytes diff {dx}+{ds}; "
            f"PUSH diff {dp} -> {'PASS' if good else 'FAIL'}"
        )
    print("SMOKE_EPI_CPU_OK" if ok else "SMOKE_EPI_CPU_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
