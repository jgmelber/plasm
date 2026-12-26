#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gen_pf_qsa_fattn.py - generate pf_qsa_fattn.s: the QSA gathered attention of chunked prefill on WMMA (gfx1151,
wave32, LLVM AMDGPU asm). One blob, two launches per layer and chunk (kernarg word +0x3c selects the mode).
--kv16 generates pf_qsa_fattn_kv16.s: the same kernel for a context store built with -DQSA_KV_F16 (qwen4_ctx.inc: K
and V stored as f16, 1 KiB per position and cache), which the engine's prefill includes instead; only mode 1 differs:

mode 1 (K/V split): cells of the context store (the blocks first .. first+blocks-1) are converted once to f16
hi/lo pairs (x = hi + lo, |x - hi - lo| <= 2^-22 |x|) in a scratch region laid out as the WMMA operands want them:
  KS [cell][kv head][hi 256 | lo 256] f16 (2 KiB per cell)
  VS [block][kv head][hi: 256 dims x 4 cells | lo: same] f16 (8 KiB per block of 4 cells; V^T rows of one block)
  --kv16: the cells are f16 already (k_qsa_qk_rope rounded them, as the decode's k_qsa_attn reads them): each value
  converts to f32 exactly and goes through the same split, so hi is the stored f16 and lo is 0. The attention then
  runs on the stored (rounded) K and V, as the decode does.
mode 0 (attention): a workgroup of 4 waves runs 2 consecutive rows x the 8 q heads of one kv head (16 WMMA
columns) over the union of the blocks the 2 rows keep (qwen4_ctx.inc cell rule), every score masked to its own
row's cells (exact; the union only shares the columns), and writes out = (O / L) * sigmoid(gate). Wave qd owns a
quarter of the 256 dims: its 4 k-steps of the score and its 4 16-dim tiles of O; WMMA operands come straight from
KS / VS (global, no LDS staging). The 4 waves add their score partials in one fixed order through LDS (double
buffered: one barrier per tile), so they agree on S, m and l bit for bit.

Union of 2 rows: 16K bench prompt, all 160 launches: 660 blocks per 2 rows (834 per 4, 1037 per 8; 513 per row):
the masked WMMA work grows with the group, the shared conversion now costs nothing per group, so 2 rows is best.

Precision: products lo*hi + hi*lo + hi*hi by 3 WMMAs (scores S^T = K . Q'^T, Q' = Q * scale * log2 e; and
O^T += V^T . P^T, P = exp2(S - m) split the same way). gfx1151 WMMA f32 accumulation rounds toward zero (measured:
a 16-term dot is exact, then truncated), so every k-step's / tile's product starts from a zero accumulator (one
truncation at full magnitude) and is added by a VALU add / fma (round to nearest); O is folded into row totals
every 4 tiles (64 cells) as k_qsa_combine merges chunk partials.
Split bound: hi = f16(x), lo = f16(x - hi) gives |x - hi - lo| <= 2^-22 |x| only while x - hi is an f16 normal
(|x| >= ~0.125; Q' ~ 0.03 and P <= 1, so often not); below that lo is subnormal and the bound is absolute,
<= 2^-25 (half the f16 subnormal step), and for |x| < 2^-25 the value is lost entirely. So this is not f32
accuracy per element: measured error vs float64 (gpu_test_pffattn, random data at the engine's scales) is RMS
1.0-1.4x the f32 VALU kernel it replaced, max up to 2.2x on one shape; values beyond +-65504 saturate.

Kernarg (64 B):
  mode 0: +0x00 q f32 [rows][16][256]  +0x08 KS  +0x10 VS  +0x18 sel u32 [rows][1024] (QSA_SEL_STRIDE; rows with
          nv > 512)  +0x20 out f32 [rows][16][256]  +0x28 gate f32 [rows][16][256]  +0x30 u32 pos0  +0x34 u32 nrows
          +0x38 f32 scale  +0x3c u32 0
  mode 1: +0x00 KS  +0x08 K cache f32 [pos][2][256] (--kv16: f16 [pos][2][256])  +0x10 V cache (the same layout)
          +0x18 VS  +0x30 u32 first block  +0x34 u32 blocks  +0x3c u32 1
Launch: mode 0: block_x = 128, grid_x = ceil(nrows/2)*2*128; mode 1: block_x = 128, grid_x = blocks*128 (the
engine converts only the blocks a chunk appends: from the layer's converted high-water mark to its last position);
lds from the descriptor.
Usage: gen_pf_qsa_fattn.py [--prof] [--kv16] <out.s>   (--prof: per-phase cycle counters, experiments only; never
in a build)
"""

import os
import sys

LICENSE_HEADER = "// Copyright (C) 2026 Advanced Micro Devices, Inc.\n// SPDX-License-Identifier: MIT\n\n"

NR, NWV = 2, 4  # rows per workgroup, waves per workgroup

# ---- LDS map (bytes)
UL = 0  # union entries u32 (<= 2 x 513 + 3 pads)
SX = 4352  # score partials, 2 buffers x [4 waves][32 lanes][8] f32
WC = SX + 8192  # 4 per-wave counts
# union build scratch, over SX (unused until the tiles): L_0, L_1 (1024 entries each, sentinel padded); M after WC,
# sentinel prefilled from MF (M[-1] and the dedup look-ahead read sentinels). 18.5 KiB in all (the epilogue's
# transpose takes 17 KiB), so 6 workgroups fit a WGP: 6 waves per SIMD, the VGPR limit
LB = SX
MF = WC + 16
MM = MF + 16
LDS = MF + 3 * 2048 + 256
SENT = 0xFFFFFFFF

# ---- VGPRs
LANE, VKO, VVO, JBIT, RR, SELH, SELL, VM, VL = 1, 2, 3, 4, 5, 6, 7, 8, 9
SXW, SXR, CLO = 12, 13, 14
LMLT = 16  # union build only
VMT, VLT = 16, 17  # row totals M, L (per lane: its q row)
QH, QL, O, OT, S = 24, 56, 88, 120, 152  # Q hi / lo B operands, O of the chunk, O totals, scores
OPS = 160  # 64 VGPRs: K operands (4 k-steps x hi, lo) of the tile, then its V^T operands (4 dim tiles x hi, lo)
AB = (192, 200, 208, 216)
PH, PL = 224, 232
TT = 240
TMP = 248  # 248..255

# ---- SGPRs
SW, SG, SGG, SR, SU, SVALID, SI, STT = 20, 21, 22, 23, 24, 25, 26, 27
ECUR, ENXT = 28, 32  # tile entries (4 each)
SKG, SVG = 36, 38  # KS + g*1024, VS + g*4096
SVB = 40  # 40..47: V^T block bases of the tile's 4 entries
PX0, PX1, SCL = 48, 49, 50
T0, T1, T2, T3, T4, T5 = 51, 52, 53, 54, 55, 56
LM = 57  # 57..59: lanes whose cell (lane % 16) is in entry 1, 2, 3
SN = 60  # 60, 61: n_j
SSP = 62  # 62, 63: sparse_j masks
SNV = 64  # 64, 65: nv_j
SSEL = 66  # 66..69: sel row bases
SBAL = 70  # 70..78: dedup ballots
PROF = False  # set by --prof (main): per-phase cycle counters, experiments only


def gen(kv16=False):
    """kv16: pf_qsa_fattn_kv16, whose mode 1 reads the f16 K/V cache of a -DQSA_KV_F16 context store."""
    name = "pf_qsa_fattn_kv16" if kv16 else "pf_qsa_fattn"
    o = []
    e = o.append

    def ts(k):
        # --prof: add the shader cycles since the last mark to s[96 + k] (20-bit counter)
        if not PROF:
            return
        e("    s_getreg_b32    s105, hwreg(HW_REG_SHADER_CYCLES, 0, 20)")
        e("    s_sub_u32       s103, s105, s104")
        e("    s_and_b32       s103, s103, 0xfffff")
        e(f"    s_add_u32       s{96 + k}, s{96 + k}, s103")
        e("    s_mov_b32       s104, s105")

    def V(a, b=None):
        return f"v{a}" if b is None else f"v[{a}:{b}]"

    def wm(d, a, b, c):
        cc = "0" if c is None else V(c, c + 7)
        e(f"    v_wmma_f32_16x16x16_f16 {V(d, d + 7)}, {V(a, a + 7)}, {V(b, b + 7)}, {cc}")

    e("// generated by arch/gfx1151/engines/qwen4ctx/gen_pf_qsa_fattn.py; do not edit")
    e('.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"')
    e(".text")
    e(f".globl {name}")
    e(".p2align 8")
    e(f".type {name},@function")
    e(f"{name}:")
    e("    s_load_b512     s[4:19], s[0:1], 0x0        // mode 0: Q, KS, VS, sel, out, gate, pos0, nrows, scale, mode")
    e(f"    v_and_b32       v{LANE}, 31, v0")
    e("    v_lshrrev_b32   v17, 5, v0")
    e(f"    v_readfirstlane_b32 s{SW}, v17              // wave w = dim quarter qd")
    e("    s_waitcnt       lgkmcnt(0)")
    e("    s_cmp_eq_u32    s19, 1")
    e("    s_cbranch_scc1  .Lsplit")
    e(f"    s_lshr_b32      s{SG}, s2, 1                // group G: rows 2G, 2G+1")
    e(f"    s_and_b32       s{SGG}, s2, 1               // kv head g")
    e(f"    s_lshl_b32      s{T0}, s{SG}, 1")
    e(f"    s_cmp_ge_u32    s{T0}, s17")
    e("    s_cbranch_scc1  .Lexit")
    e(f"    s_add_u32       s{SR}, s16, s{T0}           // r_0")
    # ---- per-row scalars
    e(f"    s_mov_b32       s{SVALID}, 0")
    for j in range(NR):
        e(f"    s_add_u32       s{T1}, s{T0}, {j}              // b_j")
        e(f"    s_add_u32       s{T5}, s{SR}, {j}              // r_j")
        e(f"    s_add_u32       s{T2}, s{T5}, 1")
        e(f"    s_lshr_b32      s{T3}, s{T2}, 2                 // nv_j")
        e(f"    s_and_b32       s{T4}, s{T2}, 3                 // tail_j")
        e(f"    s_lshr_b32      s{SN + j}, s{T5}, 2")
        e(f"    s_add_u32       s{SN + j}, s{SN + j}, 1         // dense: n_j = (r_j >> 2) + 1")
        e(f"    s_cmp_lg_u32    s{T4}, 0")
        e(f"    s_cselect_b32   s{T4}, 1, 0")
        e(f"    s_add_u32       s{T4}, s{T4}, 512")
        e(f"    s_cmp_gt_u32    s{T3}, 512")
        e(f"    s_cselect_b32   s{SSP + j}, -1, 0               // sparse_j")
        e(f"    s_cselect_b32   s{SN + j}, s{T4}, s{SN + j}       // sparse: 512 + (tail > 0)")
        e(f"    s_cmp_lt_u32    s{T1}, s17")
        e(f"    s_cselect_b32   s{SN + j}, s{SN + j}, 0          // invalid row: empty")
        e(f"    s_cselect_b32   s{SSP + j}, s{SSP + j}, 0")
        e(f"    s_cselect_b32   s{T2}, {1 << j}, 0")
        e(f"    s_or_b32        s{SVALID}, s{SVALID}, s{T2}")
        e(f"    s_mov_b32       s{SNV + j}, s{T3}")
        e(f"    s_lshl_b32      s{SSEL + 2 * j}, s{T1}, 12       // sel + b_j*4096 + 16")
        e(f"    s_add_u32       s{SSEL + 2 * j}, s{SSEL + 2 * j}, 16")
        e(f"    s_add_u32       s{SSEL + 2 * j}, s10, s{SSEL + 2 * j}")
        e(f"    s_addc_u32      s{SSEL + 2 * j + 1}, s11, 0")
    # ---- union build, phase 1: lists L_j (k = tid + 128 s; sentinel padded to 1024) + sentinel fill of M
    e("    v_lshlrev_b32   v17, 2, v0                  // 4 tid")
    for j in range(NR):
        e(f"    s_cmp_lg_u32    s{SSP + j}, 0")
        e(f"    s_cbranch_scc0  .Lnosel{j}")
        for s in range(4):
            e(f"    global_load_b32 v{100 + 4 * j + s}, v17, s[{SSEL + 2 * j}:{SSEL + 2 * j + 1}] offset:{512 * s}")
        e(f".Lnosel{j}:")
    # Q rows of this wave: lane's q row n = lane % 16 is row b = 2G + n/8 (clamped to 2G), head h = 8g + n%8
    e("    v_and_b32       v110, 15, v1")
    e("    v_lshrrev_b32   v111, 3, v110")
    e(f"    s_lshl_b32      s{T1}, s{SG}, 1")
    e(f"    v_add_nc_u32    v112, s{T1}, v111           // b")
    e("    v_cmp_gt_u32_e32 vcc_lo, s17, v112")
    e(f"    v_cndmask_b32_e32 v112, s{T1}, v112, vcc_lo")
    e("    v_and_b32       v113, 7, v110")
    e(f"    s_lshl_b32      s{T2}, s{SGG}, 3")
    e(f"    v_add_nc_u32    v113, s{T2}, v113           // h")
    e("    v_lshl_add_u32  v113, v112, 4, v113         // b*16 + h")
    e(f"    s_lshl_b32      s{T2}, s{SW}, 8")
    e(f"    v_lshl_add_u32  v114, v113, 10, s{T2}       // Q offset of the quarter's 64 dims")
    for kk in range(4):
        for p in range(4):
            e(
                f"    global_load_b128 v[{160 + 16 * kk + 4 * p}:{163 + 16 * kk + 4 * p}], v114, s[4:5] offset:{64 * kk + 16 * p}"
            )
    e(f"    v_mov_b32       v18, {SENT:#x}")
    e("    v_mov_b32       v19, v18")
    e("    v_mov_b32       v20, v18")
    e("    v_mov_b32       v21, v18")
    e("    v_lshlrev_b32   v22, 4, v0                  // 16 tid")
    for it in range(3):
        e(f"    ds_store_b128   v22, v[18:21] offset:{MF + 2048 * it}")
    e("    s_waitcnt       vmcnt(16)                   // block ids (the 16 Q loads may still be in flight)")
    for j in range(NR):
        for s in range(8):
            e(f"    v_add_nc_u32    v23, {128 * s}, v0")
            if s < 4:
                e(f"    v_cndmask_b32_e64 v24, v23, v{100 + 4 * j + s}, s{SSP + j}")
            elif s == 4:
                e(f"    v_mov_b32       v25, s{SNV + j}")
                e(f"    v_cndmask_b32_e64 v24, v23, v25, s{SSP + j}")
            else:
                e("    v_mov_b32       v24, v23")
            e(f"    v_lshl_or_b32   v24, v24, 4, {1 << j}")
            e(f"    v_cmp_gt_u32_e32 vcc_lo, s{SN + j}, v23")
            e(f"    v_cndmask_b32_e32 v24, {SENT:#x}, v24, vcc_lo")
            e(f"    ds_store_b32    v17, v24 offset:{LB + 4096 * j + 512 * s}")
    e("    s_waitcnt       lgkmcnt(0)")
    e("    s_barrier")
    # ---- merge by rank: x = L_a[k] goes to M[k + #(L_{1-a} < x)] (values distinct: row bits differ)
    el = [(LB + 4096 * a, 128 * s, LB + 4096 * (1 - a), SN + a) for a in range(2) for s in range(5)]
    for i, (sb, ks, ob, ns) in enumerate(el):
        e(f"    ds_load_b32     v{30 + i}, v17 offset:{sb + 4 * ks}")
        e(f"    v_mov_b32       v{40 + i}, {ob}")
    e("    s_waitcnt       lgkmcnt(0)")
    for st in (512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
        for i in range(len(el)):
            e(f"    ds_load_b32     v{50 + i}, v{40 + i} offset:{4 * (st - 1)}")
        e("    s_waitcnt       lgkmcnt(0)")
        for i in range(len(el)):
            e(f"    v_cmp_lt_u32_e32 vcc_lo, v{50 + i}, v{30 + i}")
            e(f"    v_cndmask_b32_e64 v{50 + i}, 0, {4 * st}, vcc_lo")
            e(f"    v_add_nc_u32    v{40 + i}, v{40 + i}, v{50 + i}")
    for i, (sb, ks, ob, ns) in enumerate(el):
        e(f"    v_add3_u32      v{50 + i}, v{40 + i}, v17, {(MM + 4 * ks - ob) & 0xFFFFFFFF:#x}")
        e(f"    v_add_nc_u32    v23, {ks}, v0")
        e(f"    v_cmp_gt_u32_e32 vcc_lo, s{ns}, v23")
        e(f"    s_and_saveexec_b32 s{T0}, vcc_lo")
        e(f"    ds_store_b32    v{50 + i}, v{30 + i}")
        e(f"    s_mov_b32       exec_lo, s{T0}")
    e(f"    s_add_u32       s{T5}, s{SN}, s{SN + 1}             // n")
    e("    s_waitcnt       lgkmcnt(0)")
    e("    s_barrier")
    # ---- dedup: runs of one block (<= 2) -> union entries (blk << 4 | rows). Wave w owns M[288 w ..] (9 x 32)
    e(f"    s_mul_i32       s{T0}, s{SW}, 288")
    e(f"    v_add_nc_u32    v23, s{T0}, v{LANE}")
    e(f"    v_lshl_add_u32  v24, v23, 2, {MM - 4}           // &M[k-1]")
    e(f"    s_mov_b32       s{T1}, 0")
    for c in range(9):
        for q in range(3):
            e(f"    ds_load_b32     v{30 + 3 * c + q}, v24 offset:{128 * c + 4 * q}")
    e("    s_waitcnt       lgkmcnt(0)")
    for c in range(9):
        b = 30 + 3 * c
        e(f"    v_xor_b32       v26, v{b}, v{b + 1}")
        e(f"    v_cmp_lt_u32_e64 s{T2}, 15, v26")
        e(f"    v_add_nc_u32    v25, {32 * c}, v23")
        e(f"    v_cmp_gt_u32_e32 vcc_lo, s{T5}, v25")
        e(f"    s_and_b32       s{SBAL + c}, vcc_lo, s{T2}")
        e(f"    s_bcnt1_i32_b32 s{T2}, s{SBAL + c}")
        e(f"    s_add_u32       s{T1}, s{T1}, s{T2}")
    e(f"    v_mov_b32       v26, s{T1}")
    e(f"    s_lshl_b32      s{T2}, s{SW}, 2")
    e(f"    v_mov_b32       v27, s{T2}")
    e("    s_mov_b32       exec_lo, 1")
    e(f"    ds_store_b32    v27, v26 offset:{WC}")
    e("    s_mov_b32       exec_lo, -1")
    e("    s_waitcnt       lgkmcnt(0)")
    e("    s_barrier")
    e("    v_mov_b32       v27, 0")
    e(f"    ds_load_b128    v[18:21], v27 offset:{WC}")
    e("    s_waitcnt       lgkmcnt(0)")
    e(f"    s_mov_b32       s{T1}, 0                        // offset of this wave")
    e(f"    s_mov_b32       s{SU}, 0")
    for i in range(NWV):
        e(f"    v_readfirstlane_b32 s{T2}, v{18 + i}")
        e(f"    s_cmp_lt_u32    {i}, s{SW}")
        e(f"    s_cselect_b32   s{T3}, s{T2}, 0")
        e(f"    s_add_u32       s{T1}, s{T1}, s{T3}")
        e(f"    s_add_u32       s{SU}, s{SU}, s{T2}")
    e(f"    v_lshlrev_b32   v{LMLT}, v{LANE}, 1")
    e(f"    v_subrev_nc_u32 v{LMLT}, 1, v{LMLT}")
    for c in range(9):
        b = 30 + 3 * c
        e(f"    v_and_b32       v25, 15, v{b + 1}")
        e(f"    v_xor_b32       v26, v{b + 1}, v{b + 2}")
        e("    v_cmp_ge_u32_e32 vcc_lo, 15, v26")
        e(f"    v_cndmask_b32_e32 v26, 0, v{b + 2}, vcc_lo")
        e("    v_and_or_b32    v25, v26, 15, v25")
        e(f"    v_and_or_b32    v25, v{b + 1}, 0xfffffff0, v25")
        e(f"    v_and_b32       v26, s{SBAL + c}, v{LMLT}")
        e(f"    v_bcnt_u32_b32  v26, v26, s{T1}")
        e(f"    v_lshl_add_u32  v26, v26, 2, {UL}")
        e(f"    s_mov_b32       exec_lo, s{SBAL + c}")
        e("    ds_store_b32    v26, v25")
        e("    s_mov_b32       exec_lo, -1")
        e(f"    s_bcnt1_i32_b32 s{T2}, s{SBAL + c}")
        e(f"    s_add_u32       s{T1}, s{T1}, s{T2}")
    e(f"    s_cmp_eq_u32    s{SW}, 0")
    e("    s_cbranch_scc0  .Lnopad")
    e(f"    v_add_nc_u32    v26, s{SU}, v{LANE}")
    e(f"    v_lshl_add_u32  v26, v26, 2, {UL}")
    e("    v_mov_b32       v25, 0")
    e("    s_mov_b32       exec_lo, 7")
    e("    ds_store_b32    v26, v25")
    e("    s_mov_b32       exec_lo, -1")
    e(".Lnopad:")
    e(f"    s_add_u32       s{STT}, s{SU}, 3")
    e(f"    s_lshr_b32      s{STT}, s{STT}, 2               // tiles")
    e("    s_waitcnt       lgkmcnt(0)")
    e("    s_barrier")

    # ---- lane constants
    e("    v_and_b32       v17, 15, v1                 // n = WMMA column (q row) = row of the K operand")
    e("    v_and_b32       v18, 3, v17")
    e(f"    v_mov_b32       v{CLO}, v18                 // cell of the block")
    e(f"    s_lshl_b32      s{T1}, s{SW}, 7")
    e(f"    v_mov_b32       v{VKO}, s{T1}               // k-steps of quarter qd: + 128 qd")
    e(f"    s_lshl_b32      s{T1}, s{SW}, 6")
    e(f"    v_add_nc_u32    v18, s{T1}, v17")
    e(f"    v_lshlrev_b32   v{VVO}, 3, v18              // V^T operand row: dim 64 qd + n, 8 B per block")
    for q, m in enumerate((0x00F000F0, 0x0F000F00, 0xF000F000)):
        e(f"    s_mov_b32       s{LM + q}, {m:#x}              // lanes whose cell is in entry {q + 1}")
    e("    v_lshrrev_b32   v18, 3, v17")
    e(f"    v_lshlrev_b32   v{JBIT}, v18, 1              // row bit of jl = n/8")
    e(f"    v_add_nc_u32    v19, s{SR}, v18             // r_jl")
    e(f"    v_lshrrev_b32   v20, 4, v{LANE}")
    e(f"    v_sub_nc_u32    v{RR}, v19, v20             // r_jl - lane/16")
    e(f"    v_cmp_gt_u32_e32 vcc_lo, 16, v{LANE}")
    e("    v_mov_b32       v21, 0x01000504")
    e(f"    v_cndmask_b32_e64 v{SELH}, v21, 0x05040100, vcc_lo")
    e("    v_mov_b32       v21, 0x03020706")
    e(f"    v_cndmask_b32_e64 v{SELL}, v21, 0x07060302, vcc_lo")
    e(f"    v_lshlrev_b32   v21, 5, v{LANE}")
    e(f"    s_lshl_b32      s{T1}, s{SW}, 10")
    e(f"    v_add3_u32      v{SXW}, v21, s{T1}, {SX}")
    e(f"    v_add_nc_u32    v{SXR}, {SX}, v21")
    e(f"    s_mov_b32       s{PX0}, 0x76543210")
    e(f"    s_mov_b32       s{PX1}, 0xfedcba98")
    e("    v_mov_b32       v21, s18")
    e("    v_mul_f32_e32   v21, 0x3fb8aa3b, v21        // scale * log2(e)")
    e(f"    v_readfirstlane_b32 s{SCL}, v21")
    e(f"    s_lshl_b32      s{T1}, s{SGG}, 10")
    e(f"    s_add_u32       s{SKG}, s6, s{T1}")
    e(f"    s_addc_u32      s{SKG + 1}, s7, 0")
    e(f"    s_lshl_b32      s{T1}, s{SGG}, 12")
    e(f"    s_add_u32       s{SVG}, s8, s{T1}")
    e(f"    s_addc_u32      s{SVG + 1}, s9, 0")

    # ---- Q: B operands of this wave's 4 k-steps, scaled by scale*log2e and split hi / lo
    e("    s_waitcnt       vmcnt(0)")
    for kk in range(4):
        for i in range(8):
            a, b = 160 + 16 * kk + 2 * i, 161 + 16 * kk + 2 * i
            split_pack(e, a, b, QH + 8 * kk + i, QL + 8 * kk + i, scale=f"s{SCL}")
    e(f"    v_mov_b32       v{VM}, 0xf1000000")
    e(f"    v_mov_b32       v{VL}, 0")
    e(f"    v_mov_b32       v{VMT}, 0xf1000000")
    e(f"    v_mov_b32       v{VLT}, 0")
    for i in range(32):
        e(f"    v_mov_b32       v{O + i}, 0")
        e(f"    v_mov_b32       v{OT + i}, 0")
    e(f"    s_mov_b32       s{SI}, 0")

    def fetch(dst):
        # union entries of tile s[SI] (+1 when dst is ENXT) -> s[dst .. dst+3]
        e(f"    s_lshl_b32      s{T1}, s{SI}, 4")
        if dst == ENXT:
            e(f"    s_add_u32       s{T1}, s{T1}, 16")
        e(f"    v_mov_b32       v18, s{T1}")
        e(f"    ds_load_b128    v[{TMP}:{TMP + 3}], v18 offset:{UL}")
        e("    s_waitcnt       lgkmcnt(0)")
        for q in range(4):
            e(f"    v_readfirstlane_b32 s{dst + q}, v{TMP + q}")

    KA = 19  # K operand address of the lane (kept between the two halves of a tile's K loads)

    def kload(es, kks=(0, 1, 2, 3)):
        # K operands of the tile: lane's cell n -> entry n/4 (lane masks), cell 4 blk + n%4 of KS (+ g*1024)
        if kks[0] == 0:
            e(f"    v_mov_b32       v{KA}, s{es}")
            for q in range(3):
                e(f"    v_cndmask_b32_e64 v{KA}, v{KA}, s{es + 1 + q}, s{LM + q}")
            e(f"    v_lshrrev_b32   v{KA}, 4, v{KA}")
            e(f"    v_lshl_or_b32   v{KA}, v{KA}, 2, v{CLO}")
            e(f"    v_lshl_add_u32  v{KA}, v{KA}, 11, v{VKO}")
        for kk in kks:
            for p in range(4):
                off = 32 * kk + (0, 16, 512, 528)[p]
                e(
                    f"    global_load_b128 v[{OPS + 16 * kk + 4 * p}:{OPS + 16 * kk + 4 * p + 3}], v{KA}, s[{SKG}:{SKG + 1}] offset:{off}"
                )

    def vbase(es):
        # V^T operands: block e's 4 cells of the lane's dim are 8 B (hi) at VS + blk*8192 (+ g*4096) + dim*8, lo +2048
        for q in range(4):
            b = SVB + 2 * q
            e(f"    s_lshr_b32      s{T1}, s{es + q}, 4")
            e(f"    s_lshl_b32      s{b}, s{T1}, 13")
            e(f"    s_lshr_b32      s{b + 1}, s{T1}, 19")
            e(f"    s_add_u32       s{b}, s{b}, s{SVG}")
            e(f"    s_addc_u32      s{b + 1}, s{b + 1}, s{SVG + 1}")

    def vload(dts):
        for dt in dts:
            for hl in range(2):
                for q in range(4):
                    r = OPS + 16 * dt + 8 * hl + 2 * q
                    e(
                        f"    global_load_b64 v[{r}:{r + 1}], v{VVO}, s[{SVB + 2 * q}:{SVB + 2 * q + 1}] offset:{128 * dt + 2048 * hl}"
                    )

    fetch(ECUR)
    kload(ECUR)

    # ================= tile loop
    if PROF:
        for k in range(7):
            e(f"    s_mov_b32       s{96 + k}, 0")
        e("    s_getreg_b32    s104, hwreg(HW_REG_SHADER_CYCLES, 0, 20)")
    e(".Ltile:")
    e(f"    s_add_u32       s{T0}, s{SI}, 1")
    e(f"    s_cmp_lt_u32    s{T0}, s{STT}")
    e("    s_cbranch_scc0  .Lnonext")
    fetch(ENXT)
    e(".Lnonext:")
    e("    s_waitcnt       vmcnt(8)                    // K operands of k-steps 0, 1 (2, 3 may still load)")
    ts(0)
    # scores: per k-step KL.QH + KH.QL + KH.QH from a zero accumulator, the 4 k-steps added by VALU
    for kk in range(4):
        hi, lo = OPS + 16 * kk, OPS + 16 * kk + 8
        if kk == 2:
            e("    s_waitcnt       vmcnt(0)                    // k-steps 2, 3")
        d = S if kk == 0 else TT
        wm(d, lo, QH + 8 * kk, None)
        wm(d, hi, QL + 8 * kk, d)
        wm(d, hi, QH + 8 * kk, d)
        if kk:
            e("    v_nop")
            for i in range(0, 8, 2):
                e(
                    f"    v_dual_add_f32  v{S + i}, v{S + i}, v{TT + i} :: v_dual_add_f32 v{S + i + 1}, v{S + i + 1}, v{TT + i + 1}"
                )
    vbase(ECUR)
    vload((0, 1))  # into the K operand registers (dims tiles 2, 3 after the P packing, over its temporaries)
    ts(3)
    # partials -> SX[tile & 1]; one barrier per tile (a wave passes barrier i+1 only after every wave read tile i)
    e(f"    s_and_b32       s{T0}, s{SI}, 1")
    e(f"    s_lshl_b32      s{T0}, s{T0}, 12")
    e(f"    v_add_nc_u32    v{TMP}, s{T0}, v{SXW}")
    e(f"    v_add_nc_u32    v{TMP + 1}, s{T0}, v{SXR}")
    e(f"    ds_store_b128   v{TMP}, v[{S}:{S + 3}]")
    e(f"    ds_store_b128   v{TMP}, v[{S + 4}:{S + 7}] offset:16")
    e("    s_waitcnt       lgkmcnt(0)")
    e("    s_barrier                                   // score partials in LDS")
    ts(1)
    for q in range(4):
        e(f"    ds_load_b128    v[{AB[q]}:{AB[q] + 3}], v{TMP + 1} offset:{1024 * q}")
        e(f"    ds_load_b128    v[{AB[q] + 4}:{AB[q] + 7}], v{TMP + 1} offset:{1024 * q + 16}")
    e("    s_waitcnt       lgkmcnt(4)")
    for i in range(0, 8, 2):
        e(
            f"    v_dual_add_f32  v{S + i}, v{AB[0] + i}, v{AB[1] + i} :: v_dual_add_f32 v{S + i + 1}, v{AB[0] + i + 1}, v{AB[1] + i + 1}"
        )
    e("    s_waitcnt       lgkmcnt(0)")
    for i in range(0, 8, 2):
        e(
            f"    v_dual_add_f32  v{AB[2] + i}, v{AB[2] + i}, v{AB[3] + i} :: v_dual_add_f32 v{AB[2] + i + 1}, v{AB[2] + i + 1}, v{AB[3] + i + 1}"
        )
    for i in range(0, 8, 2):
        e(
            f"    v_dual_add_f32  v{S + i}, v{S + i}, v{AB[2] + i} :: v_dual_add_f32 v{S + i + 1}, v{S + i + 1}, v{AB[2] + i + 1}"
        )
    # masks: lane's cells 2v + lane/16 -> entry v/2, cell 4 blk + lane/16 + 2 (v & 1); valid iff the row's bit is
    # set in the entry and cell <= r (cell - lane/16 <= r - lane/16 = RR).
    # Fast path: every valid row keeps all 4 entries and the tile's last cell is <= the first row's position.
    e(f"    s_and_b32       s{T0}, s{ECUR}, s{ECUR + 1}")
    e(f"    s_and_b32       s{T0}, s{T0}, s{ECUR + 2}")
    e(f"    s_and_b32       s{T0}, s{T0}, s{ECUR + 3}")
    e(f"    s_and_b32       s{T0}, s{T0}, s{SVALID}")
    e(f"    s_cmp_eq_u32    s{T0}, s{SVALID}")
    e("    s_cbranch_scc0  .Lmask")
    e(f"    s_lshr_b32      s{T1}, s{ECUR + 3}, 4")
    e(f"    s_lshl_b32      s{T1}, s{T1}, 2")
    e(f"    s_add_u32       s{T1}, s{T1}, 3")
    e(f"    s_cmp_le_u32    s{T1}, s{SR}")
    e("    s_cbranch_scc1  .Lmasked")
    e(".Lmask:")
    e(f"    s_max_u32       s{T1}, s{ECUR}, s{ECUR + 1}")
    e(f"    s_max_u32       s{T1}, s{T1}, s{ECUR + 2}")
    e(f"    s_max_u32       s{T1}, s{T1}, s{ECUR + 3}")
    e(f"    s_lshr_b32      s{T1}, s{T1}, 4                 // the tile's largest block")
    e(f"    s_add_u32       s{T2}, s{SR}, 1")
    e(f"    s_lshr_b32      s{T2}, s{T2}, 2")
    e(f"    s_cmp_lt_u32    s{T1}, s{T2}")
    e("    s_cbranch_scc0  .Lmaskc")
    for q in range(4):
        e(f"    v_and_b32       v{TMP}, s{ECUR + q}, v{JBIT}")
        e(f"    v_cmp_ne_u32_e32 vcc_lo, 0, v{TMP}")
        e(f"    v_cndmask_b32_e32 v{S + 2 * q}, 0xff800000, v{S + 2 * q}, vcc_lo")
        e(f"    v_cndmask_b32_e32 v{S + 2 * q + 1}, 0xff800000, v{S + 2 * q + 1}, vcc_lo")
    e("    s_branch        .Lmasked")
    e(".Lmaskc:")
    for q in range(4):
        e(f"    v_and_b32       v{TMP}, s{ECUR + q}, v{JBIT}")
        e(f"    v_cmp_ne_u32_e64 s{T0}, 0, v{TMP}")
        e(f"    s_lshr_b32      s{T1}, s{ECUR + q}, 4")
        e(f"    s_lshl_b32      s{T1}, s{T1}, 2")
        for p in range(2):
            if p:
                e(f"    s_add_u32       s{T1}, s{T1}, 2")
            e(f"    v_cmp_le_i32_e32 vcc_lo, s{T1}, v{RR}")
            e(f"    s_and_b32       vcc_lo, vcc_lo, s{T0}")
            e(f"    v_cndmask_b32_e32 v{S + 2 * q + p}, 0xff800000, v{S + 2 * q + p}, vcc_lo")
    e(".Lmasked:")
    # online softmax per q row (lanes l, l^16 hold its 16 cells)
    t = TMP
    e(f"    v_max_f32_e32   v{t}, v{S}, v{S + 1}")
    e(f"    v_max_f32_e32   v{t + 1}, v{S + 2}, v{S + 3}")
    e(f"    v_max_f32_e32   v{t + 2}, v{S + 4}, v{S + 5}")
    e(f"    v_max_f32_e32   v{t + 3}, v{S + 6}, v{S + 7}")
    e(f"    v_max_f32_e32   v{t}, v{t}, v{t + 1}")
    e(f"    v_max_f32_e32   v{t + 2}, v{t + 2}, v{t + 3}")
    e(f"    v_max_f32_e32   v{t}, v{t}, v{t + 2}")
    e(f"    v_permlanex16_b32 v{t + 1}, v{t}, s{PX0}, s{PX1}")
    e(f"    v_max_f32_e32   v{t}, v{t}, v{t + 1}")
    e(f"    v_max_f32_e32   v{t}, v{VM}, v{t}           // m_new")
    e(f"    v_sub_f32_e32   v{t + 4}, v{VM}, v{t}")
    e(f"    v_mov_b32       v{VM}, v{t}")
    e(f"    v_mov_b32       v{t + 3}, v{t}                  // (odd copy for the Y half of VOPD)")
    for i in range(0, 8, 2):
        e(f"    v_dual_sub_f32  v{S + i}, v{S + i}, v{t} :: v_dual_sub_f32 v{S + i + 1}, v{S + i + 1}, v{t + 3}")
    e(f"    v_exp_f32_e32   v{t + 4}, v{t + 4}           // alpha")
    for i in range(8):
        e(f"    v_exp_f32_e32   v{S + i}, v{S + i}")
    e("    s_waitcnt_depctr depctr_va_vdst(0)")
    e(f"    v_add_f32_e32   v{t}, v{S}, v{S + 1}")
    e(f"    v_add_f32_e32   v{t + 1}, v{S + 2}, v{S + 3}")
    e(f"    v_add_f32_e32   v{t + 2}, v{S + 4}, v{S + 5}")
    e(f"    v_add_f32_e32   v{t + 3}, v{S + 6}, v{S + 7}")
    e(f"    v_add_f32_e32   v{t}, v{t}, v{t + 1}")
    e(f"    v_add_f32_e32   v{t + 2}, v{t + 2}, v{t + 3}")
    e(f"    v_add_f32_e32   v{t}, v{t}, v{t + 2}")
    e(f"    v_permlanex16_b32 v{t + 1}, v{t}, s{PX0}, s{PX1}")
    e(f"    v_add_f32_e32   v{t}, v{t}, v{t + 1}")
    e(f"    v_mul_f32_e32   v{VL}, v{VL}, v{t + 4}")
    e(f"    v_add_f32_e32   v{VL}, v{VL}, v{t}")
    # P^T hi / lo as B operands: dword v = cells (2v, 2v+1) of column n; own cell 2v + lane/16, partner's other
    H8, L8, X8, Y8 = AB
    for i in range(8):
        e(f"    v_cvt_f16_f32_e64 v{H8 + i}, v{S + i}")
    for i in range(8):
        e(f"    v_fma_mix_f32   v{L8 + i}, v{H8 + i}, -1.0, v{S + i} op_sel_hi:[1,0,0]   // p - hi")
    for i in range(8):
        e(f"    v_cvt_f16_f32_e64 v{L8 + i}, v{L8 + i}")
    for i in range(8):
        e(f"    v_pack_b32_f16  v{X8 + i}, v{H8 + i}, v{L8 + i}")
    for i in range(8):
        e(f"    v_permlanex16_b32 v{Y8 + i}, v{X8 + i}, s{PX0}, s{PX1}")
    for i in range(8):
        e(f"    v_perm_b32      v{PH + i}, v{Y8 + i}, v{X8 + i}, v{SELH}")
        e(f"    v_perm_b32      v{PL + i}, v{Y8 + i}, v{X8 + i}, v{SELL}")
    vload((2, 3))
    ts(4)
    # O^T[dt] = O^T[dt] * alpha + (VTL.PH + VTH.PL + VTH.PH), the tile's product from a zero accumulator
    for dt in range(4):
        if dt == 0:
            e("    s_waitcnt       vmcnt(16)                   // V^T operands of dim tiles 0, 1")
        if dt == 2:
            e("    s_waitcnt       vmcnt(0)                    // dim tiles 2, 3")
            # the next tile's K operands of k-steps 0, 1 go to the registers dim tiles 0, 1 just used
            e(f"    s_add_u32       s{T0}, s{SI}, 1")
            e(f"    s_cmp_lt_u32    s{T0}, s{STT}")
            e("    s_cbranch_scc0  .Lnok01")
            kload(ENXT, (0, 1))
            e(".Lnok01:")
        bh, bl = OPS + 16 * dt, OPS + 16 * dt + 8
        tt = (TT, S)[dt & 1]
        wm(tt, bl, PH, None)
        wm(tt, bh, PL, tt)
        wm(tt, bh, PH, tt)
        if dt:
            pt, od = (TT, S)[(dt - 1) & 1], O + 8 * (dt - 1)
            for i in range(8):
                e(f"    v_fma_f32       v{od + i}, v{od + i}, v{t + 4}, v{pt + i}")
    e("    v_nop")
    for i in range(8):
        e(f"    v_fma_f32       v{O + 24 + i}, v{O + 24 + i}, v{t + 4}, v{S + i}")
    # the next tile's K operands of k-steps 2, 3 (dim tiles 2, 3 have been read)
    e(f"    s_add_u32       s{T0}, s{SI}, 1")
    e(f"    s_cmp_lt_u32    s{T0}, s{STT}")
    e("    s_cbranch_scc0  .Lnokload")
    kload(ENXT, (2, 3))
    e(".Lnokload:")
    # every 4 tiles (64 cells) and after the last: fold the chunk's (m, l, O) into the row totals, as
    # k_qsa_combine merges chunk partials (a single running sum over all tiles measured ~2x the float64 error):
    # M' = max(M, m), a = exp2(M - M'), b = exp2(m - M'), L = L*a + l*b, O_tot = O_tot*a + O*b; m restarts
    # (the chunk's O and l need no reset: the first tile with a valid cell scales them by exp2(-huge) = 0)
    e(f"    s_add_u32       s{T1}, s{SI}, 1")
    e(f"    s_cmp_eq_u32    s{T1}, s{STT}")
    e("    s_cbranch_scc1  .Lmerge")
    e(f"    s_and_b32       s{T1}, s{SI}, 3")
    e(f"    s_cmp_eq_u32    s{T1}, 3")
    e("    s_cbranch_scc0  .Lnomerge")
    e(".Lmerge:")
    e(f"    v_max_f32_e32   v{t}, v{VMT}, v{VM}")
    e(f"    v_sub_f32_e32   v{t + 1}, v{VMT}, v{t}")
    e(f"    v_sub_f32_e32   v{t + 2}, v{VM}, v{t}")
    e(f"    v_mov_b32       v{VMT}, v{t}")
    e(f"    v_exp_f32_e32   v{t + 1}, v{t + 1}")
    e(f"    v_exp_f32_e32   v{t + 2}, v{t + 2}")
    e(f"    v_mov_b32       v{VM}, 0xf1000000")
    e("    s_waitcnt_depctr depctr_va_vdst(0)")
    e(f"    v_mul_f32_e32   v{VLT}, v{VLT}, v{t + 1}")
    e(f"    v_fmac_f32_e32  v{VLT}, v{VL}, v{t + 2}")
    e(f"    v_mov_b32       v{t + 6}, v{t + 1}              // (even copy of a, odd copy of b for VOPD)")
    e(f"    v_mov_b32       v{t + 5}, v{t + 2}")
    for i in range(0, 32, 2):
        e(
            f"    v_dual_mul_f32  v{OT + i}, v{OT + i}, v{t + 6} :: v_dual_mul_f32 v{OT + i + 1}, v{OT + i + 1}, v{t + 1}"
        )
    for i in range(0, 32, 2):
        e(f"    v_dual_fmac_f32 v{OT + i}, v{O + i}, v{t + 2} :: v_dual_fmac_f32 v{OT + i + 1}, v{O + i + 1}, v{t + 5}")
    e(".Lnomerge:")
    ts(5)
    for q in range(4):
        e(f"    s_mov_b32       s{ECUR + q}, s{ENXT + q}")
    e(f"    s_add_u32       s{SI}, s{SI}, 1")
    e(f"    s_cmp_lt_u32    s{SI}, s{STT}")
    e("    s_cbranch_scc1  .Ltile")

    # ================= epilogue: out = (O * rcp(L)) * rcp(1 + exp2(-gate * log2(e))), rows < nrows only.
    # O^T (lane = q row, VGPRs = dims) goes through LDS ([16 q rows][64 dims] per wave, row pitch 272 B) so gate
    # loads and out stores are row-contiguous b128: lane l takes q row l/2, dims 32 (l & 1) .. +31.
    OP = 272
    e("    v_lshrrev_b32   v110, 1, v1")
    e("    v_lshrrev_b32   v111, 3, v110               // jl of q row l/2")
    e(f"    s_lshl_b32      s{T1}, s{SG}, 1")
    e(f"    v_add_nc_u32    v112, s{T1}, v111           // b")
    e("    v_and_b32       v113, 7, v110")
    e(f"    s_lshl_b32      s{T2}, s{SGG}, 3")
    e(f"    v_add_nc_u32    v113, s{T2}, v113           // h")
    e("    v_lshl_add_u32  v113, v112, 4, v113         // b*16 + h")
    e("    v_and_b32       v115, 1, v1")
    e(f"    s_lshl_b32      s{T2}, s{SW}, 8")
    e(f"    v_lshl_add_u32  v115, v115, 7, s{T2}")
    e("    v_lshl_add_u32  v114, v113, 10, v115        // row offset + 256 qd + 128 (l & 1)")
    e(f"    v_cmp_gt_u32_e64 s{T3}, s17, v112            // row valid")
    G = OPS  # 32 gate values
    e(f"    s_mov_b32       exec_lo, s{T3}")
    for k in range(8):
        e(f"    global_load_b128 v[{G + 4 * k}:{G + 4 * k + 3}], v114, s[14:15] offset:{16 * k}")
    e("    s_mov_b32       exec_lo, -1")
    e(f"    v_rcp_f32_e32   v{TMP}, v{VLT}")
    e("    s_waitcnt_depctr depctr_va_vdst(0)")
    for i in range(32):
        e(f"    v_mul_f32_e32   v{OT + i}, v{OT + i}, v{TMP}")
    e(f"    s_mul_i32       s{T1}, s{SW}, {16 * OP}")
    e("    v_and_b32       v116, 15, v1")
    e(f"    v_mad_u32_u24   v116, v116, {OP}, s{T1}")
    e("    v_lshrrev_b32   v117, 4, v1")
    e("    v_lshl_add_u32  v116, v117, 2, v116")
    e("    v_lshrrev_b32   v117, 1, v1")
    e(f"    v_mad_u32_u24   v117, v117, {OP}, s{T1}")
    e("    v_and_b32       v118, 1, v1")
    e("    v_lshl_add_u32  v117, v118, 7, v117          // read: row l/2, dims 32 (l & 1)")
    e("    s_barrier                                   // every wave is done with the last tile's LDS")
    for dt in range(4):
        for i in range(8):
            e(f"    ds_store_b32    v116, v{OT + 8 * dt + i} offset:{4 * (16 * dt + 2 * i)}")
    for k in range(8):
        e(f"    ds_load_b128    v[{AB[0] + 4 * k}:{AB[0] + 4 * k + 3}], v117 offset:{16 * k}")
    e("    s_waitcnt       vmcnt(0)")
    for i in range(32):
        e(f"    v_mul_f32_e32   v{G + i}, 0xbfb8aa3b, v{G + i}")
    for i in range(32):
        e(f"    v_exp_f32_e32   v{G + i}, v{G + i}")
    e("    s_waitcnt_depctr depctr_va_vdst(0)")
    for i in range(32):
        e(f"    v_add_f32_e32   v{G + i}, 1.0, v{G + i}")
    for i in range(32):
        e(f"    v_rcp_f32_e32   v{G + i}, v{G + i}")
    e("    s_waitcnt_depctr depctr_va_vdst(0)")
    e("    s_waitcnt       lgkmcnt(0)")
    for i in range(32):
        e(f"    v_mul_f32_e32   v{AB[0] + i}, v{AB[0] + i}, v{G + i}")
    e(f"    s_mov_b32       exec_lo, s{T3}")
    for k in range(8):
        e(f"    global_store_b128 v114, v[{AB[0] + 4 * k}:{AB[0] + 4 * k + 3}], s[12:13] offset:{16 * k}")
    e("    s_mov_b32       exec_lo, -1")
    if PROF:
        # wave w's counters -> out row 2G, head 8g, dims 8w .. 8w+6 (after every wave's epilogue stores)
        e("    s_waitcnt_vscnt null, 0x0")
        e("    s_barrier")
        e("    s_mov_b32       exec_lo, 1")
        e(f"    s_lshl_b32      s{T1}, s{SG}, 15")
        e(f"    s_lshl_b32      s{T2}, s{SGG}, 13")
        e(f"    s_add_u32       s{T1}, s{T1}, s{T2}")
        e(f"    s_lshl_b32      s{T2}, s{SW}, 5")
        e(f"    s_add_u32       s{T1}, s{T1}, s{T2}")
        e(f"    v_mov_b32       v19, s{T1}")
        for k in range(6):
            e(f"    v_mov_b32       v18, s{96 + k}")
            e(f"    global_store_b32 v19, v18, s[12:13] offset:{4 * k}")
        e(f"    v_mov_b32       v18, s{STT}")
        e("    global_store_b32 v19, v18, s[12:13] offset:24")
    e(".Lexit:")
    e("    s_endpgm")

    # ================= mode 1: K/V -> f16 hi/lo (KS, VS) for block s2 (both kv heads)
    # K: thread t = cell t>>5, head (t>>4)&1, dims 16 (t&15) .. +15; V: head t>>6, dims 4 (t&63) .. +3 of the
    # block's 4 cells (stored dim-major: [dim][cell])
    e(".Lsplit:")
    e("    s_cmp_ge_u32    s2, s17")
    e("    s_cbranch_scc1  .Lexit")
    e("    s_add_u32       s30, s2, s16                // block = first block + workgroup")
    e("    v_and_b32       v0, 127, v0")
    e("    s_lshl_b32      s20, s30, 13                // block * 8192 (4 cells x 2 KiB; VS block stride)")
    e("    s_lshr_b32      s21, s30, 19")
    e("    v_lshrrev_b32   v1, 4, v0                   // cell*2 + head")
    e("    v_and_b32       v2, 15, v0")
    e("    v_lshlrev_b32   v3, 10, v1                  // (cell*2 + head) * 1024")
    if kv16:
        e("    v_lshlrev_b32   v4, 9, v1                   // K cache (f16): (cell*2 + head) * 512")
        e("    v_lshl_add_u32  v4, v2, 5, v4               // + 16 dims * 2 B")
    else:
        e("    v_lshl_add_u32  v4, v2, 6, v3               // K cache: + 16 dims * 4 B")
    e("    v_lshl_add_u32  v5, v2, 5, v3               // KS: + 16 dims * 2 B")
    e("    v_lshrrev_b32   v6, 6, v0                   // V head")
    e("    v_and_b32       v7, 63, v0")
    if kv16:
        e("    v_lshlrev_b32   v8, 3, v7                   // V cache (f16): + 4 dims * 2 B")
        e("    v_lshl_add_u32  v8, v6, 9, v8               // + head * 512")
    else:
        e("    v_lshlrev_b32   v8, 4, v7                   // V cache: + 4 dims * 4 B")
        e("    v_lshl_add_u32  v8, v6, 10, v8              // + head * 1024")
    e("    v_lshlrev_b32   v9, 5, v7                   // VS: + 4 dims * 8 B")
    e("    v_lshl_add_u32  v9, v6, 12, v9              // + head * 4096")
    if kv16:
        # f16 cache: 1 KiB per cell (4 KiB per block); KS / VS keep their 8 KiB per block
        e("    s_lshl_b32      s31, s30, 12                // block * 4096 (4 cells x 1 KiB of f16 K or V)")
        e("    s_lshr_b32      s32, s30, 20")
        for (lo, hi), base, blk in (((22, 23), 6, 31), ((24, 25), 8, 31), ((26, 27), 4, 20), ((28, 29), 10, 20)):
            e(f"    s_add_u32       s{lo}, s{base}, s{blk}")
            e(f"    s_addc_u32      s{hi}, s{base + 1}, s{blk + 1}")
        # K: 16 halves (32 B) -> v32..v39 (dims 2i, 2i+1 in v[32+i]); V: 4 halves (8 B) per cell -> the upper dwords
        e("    global_load_b128 v[32:35], v4, s[22:23]")
        e("    global_load_b128 v[36:39], v4, s[22:23] offset:16")
        e("    s_add_u32       s24, s24, 2048              // cell 2 of the block")
        e("    s_addc_u32      s25, s25, 0")
        for c in range(4):
            e(f"    global_load_b64 v[{50 + 4 * c}:{51 + 4 * c}], v8, s[24:25] offset:{1024 * (c - 2)}")
        e("    s_waitcnt       vmcnt(4)")
        # exact f16 -> f32, K in place from the top (the targets v[32+2i], v[33+2i] are above every unread source)
        for i in range(7, -1, -1):
            e(f"    v_lshrrev_b32   v{33 + 2 * i}, 16, v{32 + i}")
            e(f"    v_cvt_f32_f16_e64 v{32 + 2 * i}, v{32 + i}")
            e(f"    v_cvt_f32_f16_e64 v{33 + 2 * i}, v{33 + 2 * i}")
        e("    s_waitcnt       vmcnt(0)")
        for c in range(4):
            r = 48 + 4 * c
            e(f"    v_cvt_f32_f16_e64 v{r}, v{r + 2}")
            e(f"    v_lshrrev_b32   v{r + 1}, 16, v{r + 2}")
            e(f"    v_cvt_f32_f16_e64 v{r + 1}, v{r + 1}")
            e(f"    v_cvt_f32_f16_e64 v{r + 2}, v{r + 3}")
            e(f"    v_lshrrev_b32   v{r + 3}, 16, v{r + 3}")
            e(f"    v_cvt_f32_f16_e64 v{r + 3}, v{r + 3}")
    else:
        for (lo, hi), base in (((22, 23), 6), ((24, 25), 8), ((26, 27), 4), ((28, 29), 10)):
            e(f"    s_add_u32       s{lo}, s{base}, s20")
            e(f"    s_addc_u32      s{hi}, s{base + 1}, s21")
        for p in range(4):
            e(f"    global_load_b128 v[{32 + 4 * p}:{35 + 4 * p}], v4, s[22:23] offset:{16 * p}")
        e("    s_add_u32       s24, s24, 4096              // cell 2 of the block")
        e("    s_addc_u32      s25, s25, 0")
        for c in range(4):
            e(f"    global_load_b128 v[{48 + 4 * c}:{51 + 4 * c}], v8, s[24:25] offset:{2048 * (c - 2)}")
        e("    s_waitcnt       vmcnt(4)")
    split8(e, 32, 64, 68, 96, 104)
    split8(e, 40, 72, 76, 96, 104)
    e("    global_store_b128 v5, v[64:67], s[26:27]")
    e("    global_store_b128 v5, v[72:75], s[26:27] offset:16")
    e("    global_store_b128 v5, v[68:71], s[26:27] offset:512")
    e("    global_store_b128 v5, v[76:79], s[26:27] offset:528")
    e("    s_waitcnt       vmcnt(0)")
    # transpose to [dim][cell]: x[4 d + c] = cell c, dim d
    for d in range(4):
        for c in range(4):
            e(f"    v_mov_b32       v{80 + 4 * d + c}, v{48 + 4 * c + d}")
    split8(e, 80, 64, 68, 96, 104)
    split8(e, 88, 72, 76, 96, 104)
    e("    global_store_b128 v9, v[64:67], s[28:29]")
    e("    global_store_b128 v9, v[72:75], s[28:29] offset:16")
    e("    global_store_b128 v9, v[68:71], s[28:29] offset:2048")
    e("    global_store_b128 v9, v[76:79], s[28:29] offset:2064")
    e("    s_endpgm")
    e(f".L{name}_end:")
    e(f".size {name}, .L{name}_end-{name}")
    e("")
    e(".rodata")
    e(".p2align 6")
    e(f".amdhsa_kernel {name}")
    e("    .amdhsa_user_sgpr_kernarg_segment_ptr 1")
    e("    .amdhsa_system_sgpr_workgroup_id_x 1")
    e("    .amdhsa_kernarg_size 64")
    e(f"    .amdhsa_group_segment_fixed_size {LDS}")
    e("    .amdhsa_wavefront_size32 1")
    e("    .amdhsa_workgroup_processor_mode 1")
    e("    .amdhsa_ieee_mode 0")
    e("    .amdhsa_dx10_clamp 0")
    e("    .amdhsa_float_denorm_mode_32 3")
    e("    .amdhsa_float_denorm_mode_16_64 3")
    e("    .amdhsa_next_free_vgpr 256")
    e(f"    .amdhsa_next_free_sgpr {106 if PROF else 80}")
    e(".end_amdhsa_kernel")
    return "\n".join(o) + "\n"


F16MAX, F16MIN = "0x477fe000", "0xc77fe000"  # +-65504.0, the largest finite f16


def clamp16(e, x):
    """v[x] = min(max(v[x], -65504), 65504) in place: identical for |x| <= 65504 (every finite f16 range value), so
    hi = f16(x) and lo = f16(x - hi) reconstruct it as before; a value outside saturates instead of turning hi into
    inf (and lo into NaN), which would poison the attention of every row reading that cell."""
    e(f"    v_max_f32_e32   v{x}, {F16MIN}, v{x}")
    e(f"    v_min_f32_e32   v{x}, {F16MAX}, v{x}")


def split8(e, src, dh, dl, th, tr):
    """f32 v[src .. src+7] (clamped to the f16 range in place) -> dh .. dh+3 = packed f16 hi pairs, dl .. dl+3 = lo
    pairs (temps th, tr: 8 each), stage by stage so the 8 conversions are independent."""
    for i in range(8):
        clamp16(e, src + i)
    for i in range(8):
        e(f"    v_cvt_f16_f32_e64 v{th + i}, v{src + i}")
    for i in range(8):
        e(f"    v_fma_mix_f32   v{tr + i}, v{th + i}, -1.0, v{src + i} op_sel_hi:[1,0,0]   // x - hi")
    for i in range(8):
        e(f"    v_cvt_f16_f32_e64 v{tr + i}, v{tr + i}")
    for i in range(4):
        e(f"    v_pack_b32_f16  v{dh + i}, v{th + 2 * i}, v{th + 2 * i + 1}")
    for i in range(4):
        e(f"    v_pack_b32_f16  v{dl + i}, v{tr + 2 * i}, v{tr + 2 * i + 1}")


def split_pack(e, a, b, dh, dl, scale=None):
    """f32 v[a], v[b] (times scale, clamped to the f16 range) -> dh = (hi(a), hi(b)), dl = (lo(a), lo(b)) as packed
    f16. hi = f16(x), lo = f16(x - hi): |x - hi - lo| <= 2^-22 |x| while x - hi is an f16 normal (|x| >= ~0.125);
    below that lo is subnormal and the error is at most 2^-25 absolute (half the f16 subnormal step)."""
    for x in (a, b):
        if scale:
            e(f"    v_mul_f32_e32   v{x}, {scale}, v{x}")
        clamp16(e, x)
    e(f"    v_cvt_f16_f32_e64 v{dh}, v{a}")
    e(f"    v_cvt_f16_f32_e64 v{dl}, v{b}")
    e(f"    v_cvt_f32_f16_e64 v252, v{dh}")
    e(f"    v_cvt_f32_f16_e64 v253, v{dl}")
    e(f"    v_sub_f32_e32   v252, v{a}, v252")
    e(f"    v_sub_f32_e32   v253, v{b}, v253")
    e(f"    v_pack_b32_f16  v{dh}, v{dh}, v{dl}")
    e("    v_cvt_f16_f32_e64 v252, v252")
    e("    v_cvt_f16_f32_e64 v253, v253")
    e(f"    v_pack_b32_f16  v{dl}, v252, v253")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gen_pf import check_vopd  # gfx11 VOPD operand parity interlock rule

    args = sys.argv[1:]
    if args and args[0] == "--prof":
        PROF = True
        args = args[1:]
    kv16 = bool(args) and args[0] == "--kv16"
    if kv16:
        args = args[1:]
    if len(args) != 1:
        sys.exit("usage: gen_pf_qsa_fattn.py [--prof] [--kv16] <out.s>")
    text = gen(kv16)
    bad = check_vopd(text)
    if bad:
        sys.exit("VOPD parity rule violated:\n" + "\n".join(bad[:8]))
    with open(args[0], "w") as f:
        f.write(LICENSE_HEADER + text)
