#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gen_q4gemv.py - generate the gfx1151 decode Q4_0 x Q8_1 GEMV kernel for B = 4 token rows (LLVM AMDGPU asm).

k_gemv_q4_0_b4_fast: drop-in for the gfx1201 kernel of the same name (arch/gfx1201/engines/qwen4/kernels/
k_gemv_q4_0_b4_fast.asm): same kernarg (48 B: y, W, x, M, K, y_stride, x_stride), same output, same float32
arithmetic, so the engine's tokens do not change. K must be 2048 or 4096: the gfx1151 engine sends only those here
(run_gemv_q4_0_b4 sends any other K to k_gemv_q4_0_b4); another K would take the 4096 path and be wrong.

Why a rewrite: the gfx1201 kernel gives each 64-thread workgroup one row: it reloads all four activation rows
(10 KB) from cache for every 1.1 KB weight row, waits for memory twice per row and reduces through LDS and a
barrier. On gfx1151 that streams W at 140-185 GB/s. Here each wave keeps its share of x in VGPRs, loads it once
with its first two weight rows, then computes row i while row i+1 streams in; the row reduction is DPP plus
v_permlanex16, no LDS. Measured (tests/qwen4ctx/gpu_test_q4gemv.c, W from DRAM, us per call, gfx1201 kernel ->
this one): 12288x2048 77.1 -> 63.3 (224 GB/s), 8192x2048 52.8 -> 43.7, 2048x4096 25.1 -> 25.5, 512x2048 4.8 -> 4.6.
More rows per workgroup amortize x better but leave too few waves (ROWS 8, 16, 32 were slower); for K = 4096
2 rows per workgroup beat 4 (2048 x 4096: 23.9 against 25.8 us), so the two K paths have their own ROWS.

Layout. Q4_0 row = K/32 blocks of 18 B {f16 d, u8 qs[16]} (element j: low nibble of qs[j]; j+16: high nibble).
Lane l of a wave owns the block pair {2l, 2l+1} of every 2048-element segment: 36 contiguous bytes per row and
segment (b128 + b128 + b32 at 36*l) and the matching 80 bytes of each Q8_1 activation row (5 x b128 at 80*l).
  K = 2048: a wave owns all 4 tokens (x: 80 VGPRs) and ROWS2K/2 rows; the two waves of a workgroup take
            consecutive row ranges.
  K = 4096: a wave owns 2 tokens and both segments (x: 80 VGPRs); the two waves of a workgroup take the same
            ROWS4K rows, wave w tokens 2w and 2w+1.
Arithmetic, identical to the gfx1201 kernel: per block, fv = fma(-8, sx, dx * float(dot(nibbles, qx))) and
p = fma(dw, fv, 0); for K = 4096 the block b + 64 term is fma(dw', fv', p) (the gfx1201 lane's second K
iteration). The gfx1201 kernel sums its 64 lane values with a butterfly (xor 1, 2, 4, 8 in DPP, then lane 16,
then wave 1 through LDS), a balanced binary tree over the 64 leaves in block order; here lane l adds its two
leaves (blocks 2l, 2l+1: the xor-1 level) and a 32-lane butterfly does the other five levels. Float addition is
commutative, so every sum is bit-identical.

Launch: block_x = 64 (2 waves), grid_x = ceil(M / ROWS) * 64 with ROWS = ROWS2K (default 4) for K = 2048 and
ROWS4K (default 2) for K = 4096. The engine (main.asm run_gemv_q4_0_b4, -DQ4GEMV_ROWS_LOG2 and
-DQ4GEMV_ROWS_LOG2_K4096 from build_qwen4.sh, which reads them from the blob's .rows file) sizes its grid so;
workgroups past the last row exit at once, so the gfx1201 grid (M * 64) is also correct, only slower.
The code must fit the engine's 4 KiB kernel slot (build_q4gemv.sh checks), hence one row body per K.
LDS 0. Usage: gen_q4gemv.py <out.s> [ROWS2K [ROWS4K]]
"""

import sys

ROWS2K, ROWS4K = 4, 2


def gen(rows, rows4k):
    assert rows % 2 == 0 and 2 <= rows <= 32, "ROWS2K: even, 2..32 (one output lane per row)"
    assert 1 <= rows4k <= 32, "ROWS4K: 1..32"
    o = []
    e = o.append

    # ---- register map ----
    V_WOFF, V_XOFF, V_YOFF, V_LANE = 1, 2, 3, 4
    V_OUT = 5  # 4 output collectors (K=2048: tokens 0..3; K=4096: tokens tb, tb+1)
    V_X = 10  # 80: x[tok][seg]: 20 dwords {d0, s0, q0[8], d1, s1, q1[8]} per (token, segment)
    V_A = 90  # 18: weights of the current row (seg 0: 9 dwords, seg 1: 9 dwords)
    V_B = 108  # 18: prefetch buffer (row i+1)
    V_U = 126  # 18: unpacked segment: lo0[4] hi0[4] lo1[4] hi1[4] dw0 dw1
    V_T = 144  # 8: dot / fv temporaries
    V_P = 152  # 8: per (token, block) partials
    NV = 160
    S_MASK, S_NEG8, S_SEL0, S_SEL1 = 21, 22, 23, 24

    def hdr(name):
        e('.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"')
        e(".text")
        e(f".globl {name}")
        e(".p2align 8")
        e(f".type {name},@function")
        e(f"{name}:")

    def unpack(wbase):
        """9 dwords at wbase (block pair: d0 | qs0 at byte 2 | d1 at byte 18 | qs1 at byte 20) -> V_U"""
        lo0, hi0, lo1, hi1, dw0, dw1 = V_U, V_U + 4, V_U + 8, V_U + 12, V_U + 16, V_U + 17
        w = [wbase + i for i in range(9)]
        e(f"    v_cvt_f32_f16_e64 v{dw0}, v{w[0]}")
        e(f"    v_cvt_f32_f16_e64 v{dw1}, v{w[4]}.h")
        for k in range(4):
            e(f"    v_alignbit_b32 v{lo0 + k}, v{w[k + 1]}, v{w[k]}, 16")
            e(f"    v_alignbit_b32 v{hi0 + k}, v{w[k + 1]}, v{w[k]}, 20")
            e(f"    v_alignbit_b32 v{hi1 + k}, v{w[5 + k]}, v{w[5 + k]}, 4")
            e(f"    v_and_b32_e32 v{lo1 + k}, s{S_MASK}, v{w[5 + k]}")
        for k in range(4):
            e(f"    v_and_b32_e32 v{lo0 + k}, s{S_MASK}, v{lo0 + k}")
            e(f"    v_and_b32_e32 v{hi0 + k}, s{S_MASK}, v{hi0 + k}")
            e(f"    v_and_b32_e32 v{hi1 + k}, s{S_MASK}, v{hi1 + k}")

    def blocks(xb, pairs):
        """pairs: list of (token slot ts, block j, dst p reg, first: bool). Two dot chains interleaved."""
        lo = [V_U, V_U + 8]
        hi = [V_U + 4, V_U + 12]
        dw = [V_U + 16, V_U + 17]
        for g in range(0, len(pairs), 2):
            grp = pairs[g : g + 2]
            regs = []
            for n, (ts, j, p, first) in enumerate(grp):
                xr = xb(ts) + 10 * j  # {d, s, q[8]}
                regs.append((xr, V_T + n, j, p, first))
            for k in range(8):
                for xr, t, j, p, first in regs:
                    wv = lo[j] + k if k < 4 else hi[j] + k - 4
                    c = "0" if k == 0 else f"v{t}"
                    e(f"    v_dot4_i32_iu8 v{t}, v{wv}, v{xr + 2 + k}, {c} neg_lo:[1,1,0]")
            for xr, t, j, p, first in regs:
                e(f"    v_cvt_f32_i32_e32 v{t}, v{t}")
            for xr, t, j, p, first in regs:
                e(f"    v_mul_f32_e32 v{t}, v{xr}, v{t}")
            for xr, t, j, p, first in regs:
                e(f"    v_fmac_f32_e32 v{t}, s{S_NEG8}, v{xr + 1}")
            for xr, t, j, p, first in regs:
                if first:
                    e(f"    v_fma_f32 v{p}, v{dw[j]}, v{t}, 0")
                else:
                    e(f"    v_fmac_f32_e32 v{p}, v{dw[j]}, v{t}")

    def reduce_collect(vals, outs):
        for v in vals:
            e(f"    v_add_f32_dpp v{v}, v{v}, v{v} quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf")
        for v in vals:
            e(f"    v_add_f32_dpp v{v}, v{v}, v{v} quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf")
        for v in vals:
            e(f"    v_add_f32_dpp v{v}, v{v}, v{v} row_xmask:4 row_mask:0xf bank_mask:0xf")
        for v in vals:
            e(f"    v_add_f32_dpp v{v}, v{v}, v{v} row_xmask:8 row_mask:0xf bank_mask:0xf")
        for n, v in enumerate(vals):
            e(f"    v_permlanex16_b32 v{V_T + n}, v{v}, s{S_SEL0}, s{S_SEL1}")
        for n, v in enumerate(vals):
            e(f"    v_add_f32_e32 v{v}, v{v}, v{V_T + n}")
        e(f"    v_cmp_eq_u32_e32 vcc_lo, s17, v{V_LANE}")
        for v, ov in zip(vals, outs):
            e(f"    v_cndmask_b32_e32 v{ov}, v{ov}, v{v}, vcc_lo")

    def wload(dst, seg):
        off = seg * 1152
        e(f"    global_load_b128 v[{dst}:{dst + 3}], v{V_WOFF}, s[18:19] offset:{off}")
        e(f"    global_load_b128 v[{dst + 4}:{dst + 7}], v{V_WOFF}, s[18:19] offset:{off + 16}")
        e(f"    global_load_b32 v{dst + 8}, v{V_WOFF}, s[18:19] offset:{off + 32}")

    def row_loop(tag, nseg, xloads, compute):
        """s18:19 -> row0, s16 = n rows. A <- row0, x, B <- row min(1, n-1); row i+1 streams into B while
        row i is computed from A."""
        nw = 9 * nseg
        for c in range(nseg):
            wload(V_A + 9 * c, c)
        xloads()
        e("    s_cmp_gt_u32 s16, 1")
        e("    s_cselect_b32 s25, s20, 0")
        e("    s_add_u32 s18, s18, s25")
        e("    s_addc_u32 s19, s19, 0")
        for c in range(nseg):
            wload(V_B + 9 * c, c)
        e(f"    s_waitcnt vmcnt({3 * nseg})")
        e(f".Lrow{tag}:")
        compute()
        e("    s_add_u32 s17, s17, 1")
        e("    s_cmp_lt_u32 s17, s16")
        e(f"    s_cbranch_scc0 .Ldone{tag}")
        e("    s_waitcnt vmcnt(0)")
        for i in range(nw):
            e(f"    v_mov_b32_e32 v{V_A + i}, v{V_B + i}")
        e("    s_add_u32 s25, s17, 1")
        e("    s_cmp_lt_u32 s25, s16")
        e(f"    s_cbranch_scc0 .Lrow{tag}")
        e("    s_add_u32 s18, s18, s20")
        e("    s_addc_u32 s19, s19, 0")
        for c in range(nseg):
            wload(V_B + 9 * c, c)
        e(f"    s_branch .Lrow{tag}")
        e(f".Ldone{tag}:")

    name = "k_gemv_q4_0_b4_fast"
    hdr(name)
    e("    s_load_b256 s[4:11], s[0:1], 0x0          // s[4:5] y, s[6:7] W, s[8:9] x, s10 M, s11 K")
    e("    s_load_b64 s[12:13], s[0:1], 0x20         // s12 y_stride, s13 x_stride")
    e("    v_lshrrev_b32_e32 v9, 5, v0")
    e("    v_readfirstlane_b32 s14, v9                // wave in workgroup")
    e(f"    v_and_b32_e32 v{V_LANE}, 31, v0")
    e(f"    v_mul_u32_u24_e32 v{V_WOFF}, 36, v{V_LANE}")
    e(f"    v_mul_u32_u24_e32 v{V_XOFF}, 80, v{V_LANE}")
    e(f"    v_lshlrev_b32_e32 v{V_YOFF}, 2, v{V_LANE}")
    e(f"    s_mov_b32 s{S_MASK}, 0x0f0f0f0f")
    e(f"    s_mov_b32 s{S_NEG8}, 0xc1000000           // -8.0f")
    e(f"    s_mov_b32 s{S_SEL0}, 0x76543210")
    e(f"    s_mov_b32 s{S_SEL1}, 0xfedcba98")
    for i in range(4):
        e(f"    v_mov_b32_e32 v{V_OUT + i}, 0")
    e("    s_mov_b32 s17, 0                          // row index within the wave")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_cmp_eq_u32 s11, 2048")
    e("    s_cbranch_scc0 .Lk4096")

    # ================= K = 2048: 4 tokens, ROWS/2 rows per wave =================
    rw = rows // 2
    e("    s_lshl_b32 s15, s2, 1")
    e("    s_add_u32 s15, s15, s14")
    e(f"    s_mul_i32 s15, s15, {rw}                  // row0")
    e("    s_sub_u32 s16, s10, s15")
    e("    s_cmp_le_i32 s16, 0")
    e("    s_cbranch_scc1 .Lexit")
    e(f"    s_min_u32 s16, s16, {rw}                  // rows of this wave")
    e("    s_mov_b32 s20, 1152                       // row stride")
    e("    s_mul_i32 s25, s15, 1152")
    e("    s_add_u32 s18, s6, s25")
    e("    s_addc_u32 s19, s7, 0")
    # x pointers per token: s[26+2t : 27+2t]
    e("    s_mov_b32 s26, s8")
    e("    s_mov_b32 s27, s9")
    for t in range(1, 4):
        e(f"    s_add_u32 s{26 + 2 * t}, s{24 + 2 * t}, s13")
        e(f"    s_addc_u32 s{27 + 2 * t}, s{25 + 2 * t}, 0")

    def xl2048():
        for t in range(4):
            xr = V_X + 20 * t
            for k in range(5):
                e(
                    f"    global_load_b128 v[{xr + 4 * k}:{xr + 4 * k + 3}], v{V_XOFF}, s[{26 + 2 * t}:{27 + 2 * t}] offset:{16 * k}"
                )

    def c2048():
        unpack(V_A)
        for t in range(4):
            blocks(lambda ts: V_X + 20 * ts, [(t, 0, V_P + 2 * t, True), (t, 1, V_P + 2 * t + 1, True)])
        for t in range(4):
            e(f"    v_add_f32_e32 v{V_P + 2 * t}, v{V_P + 2 * t}, v{V_P + 2 * t + 1}")
        reduce_collect([V_P + 2 * t for t in range(4)], [V_OUT + t for t in range(4)])

    row_loop("2048", 1, xl2048, c2048)
    # store: y + t*y_stride + row0*4 + lane*4, lanes < n
    e("    s_lshl_b32 s25, s15, 2")
    e("    s_add_u32 s4, s4, s25")
    e("    s_addc_u32 s5, s5, 0")
    e("    s_bfm_b64 s[28:29], s16, 0")
    e("    s_mov_b32 exec_lo, s28")
    for t in range(4):
        if t:
            e("    s_add_u32 s4, s4, s12")
            e("    s_addc_u32 s5, s5, 0")
        e(f"    global_store_b32 v{V_YOFF}, v{V_OUT + t}, s[4:5]")
    e("    s_endpgm")

    # ================= K = 4096: 2 tokens per wave, both segments, ROWS4K rows per workgroup =================
    e(".Lk4096:")
    e(f"    s_mul_i32 s15, s2, {rows4k}                 // row0")
    e("    s_sub_u32 s16, s10, s15")
    e("    s_cmp_le_i32 s16, 0")
    e("    s_cbranch_scc1 .Lexit")
    e(f"    s_min_u32 s16, s16, {rows4k}")
    e("    s_mov_b32 s20, 2304")
    e("    s_mul_i32 s25, s15, 2304")
    e("    s_add_u32 s18, s6, s25")
    e("    s_addc_u32 s19, s7, 0")
    e("    s_lshl_b32 s25, s14, 1                    // first token tb = 2*wave")
    e("    s_mul_i32 s30, s25, s13")
    e("    s_add_u32 s26, s8, s30")
    e("    s_addc_u32 s27, s9, 0")
    e("    s_add_u32 s28, s26, s13")
    e("    s_addc_u32 s29, s27, 0")
    e("    s_mul_i32 s30, s25, s12")
    e("    s_add_u32 s4, s4, s30                     // y row of token tb")
    e("    s_addc_u32 s5, s5, 0")

    def xl4096():
        for tt in range(2):
            for c in range(2):
                xr = V_X + 40 * tt + 20 * c
                for k in range(5):
                    e(
                        f"    global_load_b128 v[{xr + 4 * k}:{xr + 4 * k + 3}], v{V_XOFF}, s[{26 + 2 * tt}:{27 + 2 * tt}] offset:{2560 * c + 16 * k}"
                    )

    def c4096():
        unpack(V_A)
        for tt in range(2):
            blocks(lambda ts: V_X + 40 * ts, [(tt, 0, V_P + 2 * tt, True), (tt, 1, V_P + 2 * tt + 1, True)])
        unpack(V_A + 9)
        for tt in range(2):
            blocks(lambda ts: V_X + 40 * ts + 20, [(tt, 0, V_P + 2 * tt, False), (tt, 1, V_P + 2 * tt + 1, False)])
        for tt in range(2):
            e(f"    v_add_f32_e32 v{V_P + 2 * tt}, v{V_P + 2 * tt}, v{V_P + 2 * tt + 1}")
        reduce_collect([V_P + 2 * tt for tt in range(2)], [V_OUT + tt for tt in range(2)])

    row_loop("4096", 2, xl4096, c4096)
    e("    s_lshl_b32 s25, s15, 2")
    e("    s_add_u32 s4, s4, s25")
    e("    s_addc_u32 s5, s5, 0")
    e("    s_bfm_b64 s[28:29], s16, 0")
    e("    s_mov_b32 exec_lo, s28")
    e(f"    global_store_b32 v{V_YOFF}, v{V_OUT}, s[4:5]")
    e("    s_add_u32 s4, s4, s12")
    e("    s_addc_u32 s5, s5, 0")
    e(f"    global_store_b32 v{V_YOFF}, v{V_OUT + 1}, s[4:5]")
    e(".Lexit:")
    e("    s_endpgm")
    e(f".L{name}_end:")
    e(f".size {name}, .L{name}_end-{name}")
    e("")
    e(".rodata")
    e(".p2align 6")
    e(f".amdhsa_kernel {name}")
    e("    .amdhsa_user_sgpr_kernarg_segment_ptr 1")
    e("    .amdhsa_system_sgpr_workgroup_id_x 1")
    e("    .amdhsa_kernarg_size 48")
    e("    .amdhsa_group_segment_fixed_size 0")
    e("    .amdhsa_wavefront_size32 1")
    e("    .amdhsa_ieee_mode 0")
    e("    .amdhsa_dx10_clamp 0")
    e("    .amdhsa_float_denorm_mode_32 3")
    e("    .amdhsa_float_denorm_mode_16_64 3")
    e(f"    .amdhsa_next_free_vgpr {NV}")
    e("    .amdhsa_next_free_sgpr 40")
    e(".end_amdhsa_kernel")
    return "\n".join(o) + "\n"


if __name__ == "__main__":
    out = sys.argv[1]
    rows = int(sys.argv[2]) if len(sys.argv) > 2 else ROWS2K
    rows4k = int(sys.argv[3]) if len(sys.argv) > 3 else ROWS4K
    with open(out, "w") as f:
        f.write(f"// generated by arch/gfx1151/engines/qwen4ctx/gen_q4gemv.py (ROWS={rows} {rows4k}); do not edit\n")
        f.write(gen(rows, rows4k))
