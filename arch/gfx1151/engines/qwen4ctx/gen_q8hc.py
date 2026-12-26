#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gen_q8hc.py - gfx1151 decode HC-down low-rank Q8_0 x Q8_1 GEMV for the 4-token verify batch
(dec_q8hc_k8192.s; LLVM AMDGPU assembly, built by build_dec.sh).

Usage: python3 -I gen_q8hc.py [--rows R] [out_dir]   (default: R = 1, next to this script; the .s file is committed)

Replaces the translated gfx1201 k_gemv_q8_b4_k8192 (HC down, 260 or 256 x 8192, 81 calls per MTP step): same
48-byte kernarg (y, W, x, M, K, y_stride, x_stride, B), same outputs bit for bit. Q8_0 row = K/32 blocks of 34 B
{f16 d, i8 q[32]}; Q8_1 x = blocks of 40 B {f32 d, f32 s, i8 q[32]}. (The HC-up k_gemv_q8_b4_k256 is the fused
scale_silu + hc_up + pre_mix kernel of gemv/gen_q8_b4_k256.py, -DHC_UP_MIX.)

The translated kernel reloads all four x rows for every weight row (40 KB of x per 8.7 KB weight row) and waits
for memory twice per row. Here a workgroup loads its x blocks once and the weights of its rows at once, then
computes the rows in order as their loads land. The arithmetic per (row, token) is the translated instruction
sequence: d = f32(f16 d); dot = 8 chained v_dot4_i32_iu8 over the block; t = d * dx; y = t * f32(dot); then the
same reduction: 256 threads per row (thread = block), DPP quad_perm [1,0,3,2], [2,3,0,1], row_xmask:4,
row_xmask:8, plus lane 16 (v_readlane instead of ds_bpermute, same operand order), the 8 wave sums through LDS,
then lanes 0..7 DPP quad_perm [1,0,3,2], [2,3,0,1], row_xmask:4. One 256-thread workgroup does R rows (all
their partials first, one barrier); wave w finishes row w; grid = ceil(M / R) groups. Rows past M are clipped
(loads clamped to row M - 1, no store). The engine launches the translated grid (R = 1, the default): in engine
KPROF (p1024, ms per MTP step) R = 1 gave 1.043, R = 2 1.099, R = 4 1.098 (translated 1.107). --rows R
generates the other variants for experiments; they need a matching grid (the engine's is R = 1).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_pf import LICENSE_HEADER, K, check_vopd

R8192 = 1  # k8192: rows per 256-thread workgroup (1: the translated grid)

DPP = ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_xmask:4", "row_xmask:8")


def dot_row(k, vd, vw, vx, vout, vt):
    """translated sequence: vout = (d * dx) * f32(dot(w, xq)); vd = f32 d, vw = 8 weight dwords, vx = {dx, xq[8]}"""
    for i in range(8):
        k("v_dot4_i32_iu8 v%d, v%d, v%d, %s neg_lo:[1,1,0]" % (vt, vw + i, vx + 1 + i, "0" if i == 0 else "v%d" % vt))
    k("v_cvt_f32_i32_e32 v%d, v%d" % (vt, vt))
    k("v_mul_f32_e32 v%d, v%d, v%d" % (vt + 1, vd, vx))
    k("v_mul_f32_e32 v%d, v%d, v%d" % (vout, vt + 1, vt))


def load_x(k, vx, voff, sx):
    """x blocks of the 4 tokens at x + t * x_stride + voff: 9 dwords each {dx, q[8]} -> vx + 9 t"""
    for t in range(4):
        k("global_load_b32 v%d, v%d, s[%d:%d]" % (vx + 9 * t, voff, sx[t], sx[t] + 1))
        k(
            "global_load_b128 v[%d:%d], v%d, s[%d:%d] offset:8"
            % (vx + 9 * t + 1, vx + 9 * t + 4, voff, sx[t], sx[t] + 1)
        )
        k(
            "global_load_b128 v[%d:%d], v%d, s[%d:%d] offset:24"
            % (vx + 9 * t + 5, vx + 9 * t + 8, voff, sx[t], sx[t] + 1)
        )


def load_w(k, vw, voff, sw):
    """one Q8_0 block: u16 d -> vw, q[32] -> vw+1 .. vw+8"""
    k("global_load_u16 v%d, v%d, s[%d:%d]" % (vw, voff, sw, sw + 1))
    k("global_load_b128 v[%d:%d], v%d, s[%d:%d] offset:2" % (vw + 1, vw + 4, voff, sw, sw + 1))
    k("global_load_b128 v[%d:%d], v%d, s[%d:%d] offset:18" % (vw + 5, vw + 8, voff, sw, sw + 1))


def prologue(k):
    # s[4:5] y, s[6:7] W, s[8:9] x, s10 M, s11 K, s24 y_stride, s25 x_stride; x rows of tokens 1..3: s[18:23]
    k("s_load_b256 s[4:11], s[0:1], 0x0")
    k("s_load_b64 s[24:25], s[0:1], 0x20")
    k("s_waitcnt lgkmcnt(0)")
    k("s_add_u32 s18, s8, s25")
    k("s_addc_u32 s19, s9, 0")
    k("s_add_u32 s20, s18, s25")
    k("s_addc_u32 s21, s19, 0")
    k("s_add_u32 s22, s20, s25")
    k("s_addc_u32 s23, s21, 0")
    return (8, 18, 20, 22)


def gen_k8192(R):
    assert 1 <= R <= 8
    k = K("k_dec_q8hc_k8192")
    sx = prologue(k)
    k("v_mul_lo_u32 v10, v0, 40")  # x offset (thread = block)
    k("v_mul_lo_u32 v12, v0, 34")  # W offset in the row
    VX, VW = 20, 56
    load_x(k, VX, 10, sx)
    k("s_add_u32 s26, s10, -1")  # last row
    for r in range(R):
        k("s_mul_i32 s27, s2, %d" % R)
        if r:
            k("s_add_u32 s27, s27, %d" % r)
        k("s_min_u32 s27, s27, s26")
        k("s_mulk_i32 s27, 0x2200")
        k("s_add_u32 s%d, s6, s27" % (28 + 2 * r))
        k("s_addc_u32 s%d, s7, 0" % (29 + 2 * r))
        load_w(k, VW + 9 * r, 12, 28 + 2 * r)
    VO = VW + 9 * R
    for r in range(R):
        k("s_waitcnt vmcnt(%d)" % (3 * (R - 1 - r)))
        vd = VW + 9 * r
        k("v_cvt_f32_f16_e32 v%d, v%d.l" % (vd, vd))
        for t in range(4):
            dot_row(k, vd, vd + 1, VX + 9 * t, VO + 4 * r + t, 1)
    n = 4 * R
    for d in DPP:
        for i in range(n):
            v = VO + i
            k("v_add_f32_dpp v%d, v%d, v%d %s row_mask:0xf bank_mask:0xf" % (v, v, v, d))
    for i in range(n):
        k("v_readlane_b32 s%d, v%d, 16" % (40 + i, VO + i))
        k("v_add_f32_e64 v%d, v%d, s%d" % (VO + i, VO + i, 40 + i))
    # wave sums -> LDS [(r * 4 + t) * 32 + wave * 4]
    k("v_and_b32_e32 v13, 31, v0")
    k("v_cmp_eq_u32_e32 vcc_lo, 0, v13")
    k("s_and_saveexec_b32 s14, vcc_lo")
    k("v_lshrrev_b32_e32 v13, 5, v0")
    k("v_lshlrev_b32_e32 v13, 2, v13")
    for i in range(n):
        k("ds_store_b32 v13, v%d offset:%d" % (VO + i, 32 * i))
    k("s_mov_b32 exec_lo, s14")
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    # wave w finishes row w (w < R): lanes 0..7 load the 8 wave sums of its 4 tokens
    k("v_lshrrev_b32_e32 v13, 5, v0")
    k("v_readfirstlane_b32 s15, v13")  # wave
    k("s_cmp_ge_u32 s15, %d" % R)
    k("s_cbranch_scc1 .Lend")
    k("s_mul_i32 s27, s2, %d" % R)
    k("s_add_u32 s27, s27, s15")
    k("s_cmp_gt_u32 s27, s26")
    k("s_cbranch_scc1 .Lend")
    k("v_and_b32_e32 v14, 31, v0")
    k("v_cmp_gt_u32_e32 vcc_lo, 8, v14")
    k("s_and_saveexec_b32 s14, vcc_lo")
    k("s_lshl_b32 s16, s15, 7")  # wave * 128 = row's LDS base (4 tokens x 32 B)
    k("v_lshl_add_u32 v14, v14, 2, s16")
    for t in range(4):
        k("ds_load_b32 v%d, v14 offset:%d" % (1 + t, 32 * t))
    k("s_waitcnt lgkmcnt(0)")
    for d in DPP[:3]:
        for t in range(4):
            k("v_add_f32_dpp v%d, v%d, v%d %s row_mask:0xf bank_mask:0xf" % (1 + t, 1 + t, 1 + t, d))
    k("v_and_b32_e32 v14, 31, v0")
    k("v_cmp_eq_u32_e32 vcc_lo, 0, v14")
    k("s_and_b32 exec_lo, exec_lo, vcc_lo")
    k("s_lshl_b32 s27, s27, 2")
    k("s_add_u32 s16, s4, s27")
    k("s_addc_u32 s17, s5, 0")
    k("v_mov_b32_e32 v14, 0")
    for t in range(4):
        if t:
            k("s_add_u32 s16, s16, s24")
            k("s_addc_u32 s17, s17, 0")
        k("global_store_b32 v14, v%d, s[16:17]" % (1 + t))
    k.label(".Lend")
    return k, VO + 4 * R, 128 * R


def main():
    args = sys.argv[1:]
    R = R8192
    if args[:1] == ["--rows"]:
        R, args = int(args[1]), args[2:]
    out = args[0] if args else os.path.dirname(os.path.abspath(__file__))
    doc = __doc__.split("Usage")[0].strip()
    k, nv, lds = gen_k8192(R)
    jobs = [("dec_q8hc_k8192", k, nv, lds, "%d" % R)]
    for name, k, nv, lds, rows in jobs:
        txt = k.text(48, lds, nv, 64, doc).replace("Generated by gen_pf.py", "Generated by gen_q8hc.py")
        bad = check_vopd(txt)
        if bad:
            sys.exit("VOPD parity violations: %s" % bad[:3])
        with open(os.path.join(out, name + ".s"), "w") as f:
            f.write(LICENSE_HEADER + txt)
        print("%-16s %4d lines  VGPRs %d  LDS %d  rows %s" % (name, len(k.lines), nv, lds, rows))


if __name__ == "__main__":
    main()
