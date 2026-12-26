#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""mb_gen.py OUTDIR - WMMA/VALU issue microbenchmarks for gfx1151 (one .s per variant).
Each wave runs ITER iterations of a body; variants mix independent WMMAs with VALU ops."""

import os
import sys

HDR = """.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl {n}
.p2align 8
.type {n},@function
{n}:
"""
FTR = """.L{n}_end:
.size {n}, .L{n}_end-{n}
.rodata
.p2align 6
.amdhsa_kernel {n}
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 8
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr {nv}
    .amdhsa_next_free_sgpr 16
.end_amdhsa_kernel
"""
ITER = 4096


def kern(name, nw, nvalu, op="iu8", dep=False, nacc=4):
    L = ["    s_mov_b32 s10, %d" % ITER]
    for i in range(1, 120):
        L.append("    v_mov_b32 v%d, %d" % (i, i & 7))
    L.append(".L%s_loop:" % name)
    for w in range(nw):
        acc = 40 + 8 * (w % nacc)
        if op == "iu8":
            L.append(
                "    v_wmma_i32_16x16x16_iu8 v[%d:%d], v[8:11], v[12:15], v[%d:%d] neg_lo:[1,1,0]"
                % (acc, acc + 7, acc, acc + 7)
            )
        elif op == "f16":
            L.append("    v_wmma_f32_16x16x16_f16 v[%d:%d], v[8:15], v[16:23], v[%d:%d]" % (acc, acc + 7, acc, acc + 7))
        for j in range(nvalu // max(nw, 1)):
            r = 100 + (j % 16)
            L.append("    v_fmac_f32_e32 v%d, v%d, v%d" % (r, 24 + j % 8, 25 + j % 8))
    if nw == 0:
        for j in range(nvalu):
            r = 100 + (j % 16)
            L.append("    v_fmac_f32_e32 v%d, v%d, v%d" % (r, 24 + j % 8, 25 + j % 8))
    L.append("    s_sub_u32 s10, s10, 1")
    L.append("    s_cmp_lg_u32 s10, 0")
    L.append("    s_cbranch_scc1 .L%s_loop" % name)
    L.append("    s_endpgm")
    return HDR.format(n=name) + "\n".join(L) + "\n" + FTR.format(n=name, nv=128)


out = sys.argv[1]
os.makedirs(out, exist_ok=True)
V = {
    "mb_iu8_8": (8, 0, "iu8"),
    "mb_f16_8": (8, 0, "f16"),
    "mb_iu8_8_v32": (8, 32, "iu8"),
    "mb_iu8_8_v64": (8, 64, "iu8"),
    "mb_iu8_8_v128": (8, 128, "iu8"),
    "mb_iu8_8_v256": (8, 256, "iu8"),
    "mb_valu_256": (0, 256, "iu8"),
    "mb_iu8_8_dep1": (8, 0, "iu8"),
}
for n, (nw, nv, op) in V.items():
    nacc = 1 if n.endswith("dep1") else 4
    open(os.path.join(out, n + ".s"), "w").write(kern(n, nw, nv, op, nacc=nacc))  # noqa: SIM115
print(" ".join(V))
