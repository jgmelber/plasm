#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gen_lmh.py - generate the gfx1151 LM-head screen kernels (LLVM AMDGPU asm) of the qwen4 engine (-DLMH_SCREEN).

The MTP draft head (the first 65,536 rows of output.weight) is Q4_0 [rows x 2048], scored by k_lmhead_q4_0_b1_r128
+ k_argmax_partials. With LMH_SCREEN the engine reads a 2-bit copy instead (the
screen: 576 B per row instead of 1,152 B), takes the rows whose screen score is at least the K-th largest of the
per-128-row screen maxima (K = 64: a superset of the screen's 64 best rows), and scores only those rows from the
Q4_0 weights with the arithmetic of k_lmhead_q4_0_b*_r128 (same products, same pairwise sum over the 64 blocks)
and the same tie order (a workgroup per chunk residue mod 256, as k_argmax_partials scans the chunk partials).
So the result is that kernel pair's argmax whenever the rows that reach the maximum are in the candidate set.

Only the draft head is screened. No cheap bound proves the candidate set holds the argmax: on 1,541 decode-time
head evaluations the sound bounds on the screen error (per-row Cauchy-Schwarz ||x|| ||w - screen||, per-block C-S,
L1) are ~68x the actual error and certify none, so a screened verify head could not be exact. Drafts only propose
tokens (greedy verify keeps a draft only if it equals the exact verify argmax), so a screen miss there can lower
acceptance but cannot change the generated ids. The kernels take NT (tokens per launch) as a parameter; the
engine uses NT = 1.

Screen layout (built at load, arch/gfx1201/engines/qwen4/lmh_screen.inc; 576 B per row): 128-row chunks c of
16 groups g (elements 128g .. 128g+127 = Q4_0 blocks 4g .. 4g+3); group g of chunk c at (g * n_chunks + c) * 4608
(group-major: the workgroups of one launch, which run the same group at about the same time, read adjacent
memory):
    +0     u8  scale[128 rows][4 blocks]   = 3.5 * d of the Q4_0 block as E5M2 (the high byte of the f16, rounded
                                             to nearest even): f16 bits = byte << 8
    +512   u32 codeA[128 rows][4]          = blocks 4g, 4g + 1 (2 words each)
    +2560  u32 codeB[128 rows][4]          = blocks 4g + 2, 4g + 3
                                             a block's word 0 holds elements 0..15, word 1 elements 16..31; element
                                             4q + b of a word at bit 8b + 2q, so (word >> 2q) & 0x03030303 holds
                                             elements 4q .. 4q+3 as bytes (the order of a q8_1 dword)
The code of a Q4_0 nibble q is 0 (q <= 4), 1 (5..8), 2 (9..11), 3 (12..15): the 2-bit level nearest to
(q - 8) / 3.5 + 1.5. Screen score of a row: sum over blocks of scale * (dx * sum(code * qx) - 1.5 * sx), with
(dx, sx, qx) the q8_1 block of x (sx = dx * sum(qx)).

Kernels (wave32, 1-D grid, kernarg pointer in s[0:1], workgroup id in s2):

k_lmh_screen_b4 / k_lmh_screen_b1 (NT = 4 / 1 tokens). Kernarg (56 B):
    +0x00 u64 T     f32 [NT][M] screen scores        +0x08 u64 CM   f32 [NT][2048] per-chunk screen maxima
    +0x10 u64 S     screen (its first M / 128 chunks) +0x18 u64 x    q8_1, token t at x + 2560 t
    +0x20 u32 M     rows (multiple of 128, M / 128 <= 2048)
    +0x24 u32 K     candidate rank (1 .. M / 128)
    +0x28 u64 sync  u32[1 + NT]: [0] workgroup counter (0 between launches), [1 + t] threshold key of token t
    +0x30 u32 gstride  bytes from a group to the next (n_chunks of the whole screen * 4608; the draft head
                       reads the first 512 chunks of the verify head's screen)
    Launch: block 128 (1 lane = 1 row), grid (M / 128) * 128, LDS 128 B. The last workgroup to finish (counter)
    computes each token's threshold and resets the counter. Threshold: with the order-preserving u32 key
    (key(f) = f ^ 0x80000000 for f >= 0, ~f otherwise), (K-th largest of key(chunk max) >> 16) << 16: at most the
    K-th largest chunk maximum, so the candidates (rows with key(T) >= threshold) include the screen's K best.

k_lmh_pick: exact Q4_0 scores of the candidates. Kernarg (64 B):
    +0x00 u64 P_val f32 [NT][256]   +0x08 u64 P_idx u32 [NT][256]   best row of chunks g, g + 256, ...
    +0x10 u64 W     Q4_0 rows (1152 B)               +0x18 u64 x    q8_1, token t at x + 2560 t
    +0x20 u64 T     as above                          +0x28 u64 CM   as above
    +0x30 u32 M     +0x34 u32 n_chunks (= M / 128)   +0x38 u64 sync as above
    Launch: block 32, grid NT * 256 * 32, LDS 0. Workgroup w: token w >> 8, chunks (w & 255) + 256 i; a row
    replaces the best if strictly greater, or equal and earlier in the Q4_0 head's tie order (lower chunk, then
    smaller bit-reversed row & 63, then row < 64); 0xF1000000 / 0 when no row qualifies.
    Then k_argmax_partials (n_chunks = 256) gives the token's argmax, as after k_lmhead_q4_0_b*_r128.
"""

import sys
from pathlib import Path

LICENSE_HEADER = "// Copyright (C) 2026 Advanced Micro Devices, Inc.\n// SPDX-License-Identifier: MIT\n\n"

CHUNK_BYTES = 4608
XSTRIDE = 2560


def header(name, doc):
    return [
        f"// {name} - {doc}",
        "// Generated by gen_lmh.py. Do not edit by hand.",
        '.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"',
        ".text",
        f".globl {name}",
        ".p2align 8",
        f".type {name},@function",
        f"{name}:",
    ]


def trailer(name, karg, lds, vgprs, sgprs):
    return [
        f".L{name}_end:",
        f".size {name}, .L{name}_end-{name}",
        "",
        ".rodata",
        ".p2align 6",
        f".amdhsa_kernel {name}",
        "    .amdhsa_user_sgpr_kernarg_segment_ptr 1",
        "    .amdhsa_system_sgpr_workgroup_id_x 1",
        f"    .amdhsa_kernarg_size {karg}",
        f"    .amdhsa_group_segment_fixed_size {lds}",
        "    .amdhsa_wavefront_size32 1",
        f"    .amdhsa_next_free_vgpr {vgprs}",
        f"    .amdhsa_next_free_sgpr {sgprs}",
        "    .amdhsa_float_denorm_mode_32 3",
        "    .amdhsa_float_denorm_mode_16_64 3",
        "    .amdhsa_ieee_mode 0",
        "    .amdhsa_dx10_clamp 0",
        "    .amdhsa_workgroup_processor_mode 1",
        "    .amdhsa_memory_ordered 1",
        "    .amdhsa_forward_progress 1",
        ".end_amdhsa_kernel",
        "",
    ]


def to_key(e, v, tmp):
    """order-preserving f32 -> u32 key, in place"""
    e(f"    v_ashrrev_i32_e32 v{tmp}, 31, v{v}")
    e(f"    v_or_b32_e32 v{tmp}, 0x80000000, v{tmp}")
    e(f"    v_xor_b32_e32 v{v}, v{v}, v{tmp}")


# ---------------------------------------------------------------------------------------------------------------
# screen
# SGPRs: s[4:5] T, s[6:7] CM, s[8:9] S (group pair base), s[10:11] x, s12 M, s13 K, s[14:15] sync, s3 loop count,
#        s[16:17] x cursor, s[18:19] S + gstride, s23 gstride, s20..s23 temp; SMEM bank b token t: dx,sx at DX(b,t), qx at QX(b,t)
# VGPRs: v0 tid, v1 tid*4, v2 tid*16+512, set A: v4 scales v[8:15] codes, set B: v6 v[16:23],
#        v[24:31] codes, v32 scale, v[33:36] dots, v[41:44] acc, v[45:47] temp, v[48:95] chunk keys (tail)
# ---------------------------------------------------------------------------------------------------------------
def DX(b, t):
    return 24 + 40 * b + 2 * t


def QX(b, t):
    return 32 + 40 * b + 8 * t


def screen(nt):
    name = f"k_lmh_screen_b{nt}"
    L = header(name, f"2-bit LM-head screen, {nt} token(s), 1 lane per row, 128 rows per workgroup.")
    e = L.append
    e("    s_load_b256 s[4:11], s[0:1], 0x0")
    e("    s_load_b128 s[12:15], s[0:1], 0x20")
    e("    s_load_b32 s23, s[0:1], 0x30")
    e("    v_lshlrev_b32_e32 v1, 2, v0")
    e("    v_lshlrev_b32_e32 v2, 4, v0")
    e("    v_add_nc_u32_e32 v2, 0x200, v2")
    for t in range(nt):
        e(f"    v_mov_b32_e32 v{41 + t}, 0")
    e("    s_waitcnt lgkmcnt(0)")
    e(f"    s_mul_i32 s20, s2, {CHUNK_BYTES}")
    e("    s_add_u32 s8, s8, s20")
    e("    s_addc_u32 s9, s9, 0")
    e("    s_mov_b32 s16, s10")
    e("    s_mov_b32 s17, s11")
    e("    s_mov_b32 s3, 8")
    # group 0 -> set A, x block 0 -> bank 0
    e("    global_load_b32 v4, v1, s[8:9]")
    e("    global_load_b128 v[8:11], v2, s[8:9]")
    e("    global_load_b128 v[12:15], v2, s[8:9] offset:2048")

    def smem(bank, off):
        for t in range(nt):
            e(f"    s_load_b64 s[{DX(bank, t)}:{DX(bank, t) + 1}], s[16:17], {hex(t * XSTRIDE + off)}")
            e(f"    s_load_b256 s[{QX(bank, t)}:{QX(bank, t) + 7}], s[16:17], {hex(t * XSTRIDE + off + 8)}")

    smem(0, 0)
    e(".Lloop:")
    e("    s_add_u32 s18, s8, s23")
    e("    s_addc_u32 s19, s9, 0")
    e("    global_load_b32 v6, v1, s[18:19]")
    e("    global_load_b128 v[16:19], v2, s[18:19]")
    e("    global_load_b128 v[20:23], v2, s[18:19] offset:2048")
    e("    s_waitcnt vmcnt(3)")
    for blk in range(8):
        bank = blk % 2
        sc = 4 if blk < 4 else 6
        cbase = (8 if blk < 4 else 16) + 2 * (blk % 4)
        if blk == 4:
            # set A is consumed: prefetch the next group pair into it (not on the last iteration)
            e("    s_add_u32 s8, s18, s23")
            e("    s_addc_u32 s9, s19, 0")
            e("    s_cmp_eq_u32 s3, 1")
            e("    s_cbranch_scc1 .Lno_vpf")
            e("    global_load_b32 v4, v1, s[8:9]")
            e("    global_load_b128 v[8:11], v2, s[8:9]")
            e("    global_load_b128 v[12:15], v2, s[8:9] offset:2048")
            e("    s_waitcnt vmcnt(3)")
            e("    s_branch .Lvpf_done")
            e(".Lno_vpf:")
            e("    s_waitcnt vmcnt(0)")
            e(".Lvpf_done:")
        e("    s_waitcnt lgkmcnt(0)")
        for t in range(nt):
            e(f"    s_mul_f32 s{DX(bank, t) + 1}, s{DX(bank, t) + 1}, 0xbfc00000")
        # next x block into the other bank (the last block of the last iteration has none)
        if blk < 7:
            smem(1 - bank, (blk + 1) * 40)
        else:
            e("    s_cmp_eq_u32 s3, 1")
            e("    s_cbranch_scc1 .Lno_spf")
            smem(1 - bank, 8 * 40)
            e(".Lno_spf:")
        e(f"    v_perm_b32 v32, 0, v{sc}, 0x0c0c{blk % 4:02x}0c")  # f16 bits = scale byte << 8
        e("    v_cvt_f32_f16_e32 v32, v32.l")
        for w in range(2):
            src = cbase + w
            for q in range(4):
                d = 24 + 4 * w + q
                if q == 0:
                    e(f"    v_and_b32_e32 v{d}, 0x3030303, v{src}")
                else:
                    e(f"    v_lshrrev_b32_e32 v{d}, {2 * q}, v{src}")
                    e(f"    v_and_b32_e32 v{d}, 0x3030303, v{d}")
        if nt == 1:
            # two independent chains (integer sums: exact in any order)
            for k in range(8):
                acc = 33 + (k % 2)
                c = "0" if k < 2 else f"v{acc}"
                e(f"    v_dot4_i32_iu8 v{acc}, v{24 + k}, s{QX(bank, 0) + k}, {c} neg_lo:[1,1,0]")
            e("    v_add_nc_u32_e32 v33, v33, v34")
        else:
            for k in range(8):
                for t in range(nt):
                    c = "0" if k == 0 else f"v{33 + t}"
                    e(f"    v_dot4_i32_iu8 v{33 + t}, v{24 + k}, s{QX(bank, t) + k}, {c} neg_lo:[1,1,0]")
        for t in range(nt):
            e(f"    v_cvt_f32_i32_e32 v{33 + t}, v{33 + t}")
        for t in range(nt):
            e(f"    v_fma_f32 v{33 + t}, v{33 + t}, s{DX(bank, t)}, s{DX(bank, t) + 1}")
        for t in range(nt):
            e(f"    v_fmac_f32_e32 v{41 + t}, v{33 + t}, v32")
    e(f"    s_add_u32 s16, s16, {8 * 40}")
    e("    s_addc_u32 s17, s17, 0")
    e("    s_sub_u32 s3, s3, 1")
    e("    s_cmp_lg_u32 s3, 0")
    e("    s_cbranch_scc1 .Lloop")
    # scores: T[t][tgid*128 + tid]
    e("    v_lshlrev_b32_e32 v3, 2, v0")
    e("    s_lshl_b32 s20, s2, 9")
    e("    s_add_u32 s4, s4, s20")
    e("    s_addc_u32 s5, s5, 0")
    e("    s_lshl_b32 s21, s12, 2")
    for t in range(nt):
        e(f"    global_store_b32 v3, v{41 + t}, s[4:5]")
        if t + 1 < nt:
            e("    s_add_u32 s4, s4, s21")
            e("    s_addc_u32 s5, s5, 0")
    # chunk max per token: wave max (DPP + permlanex16), then the 4 waves through LDS
    e("    s_mov_b32 s24, 0x76543210")
    e("    s_mov_b32 s25, 0xfedcba98")
    for t in range(nt):
        v = 41 + t
        e(f"    v_max_f32_dpp v{v}, v{v}, v{v} quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf")
        e(f"    v_max_f32_dpp v{v}, v{v}, v{v} quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf")
        e(f"    v_max_f32_dpp v{v}, v{v}, v{v} row_xmask:4 row_mask:0xf bank_mask:0xf")
        e(f"    v_max_f32_dpp v{v}, v{v}, v{v} row_xmask:8 row_mask:0xf bank_mask:0xf")
        e(f"    v_permlanex16_b32 v45, v{v}, s24, s25")
        e(f"    v_max_f32_e32 v{v}, v{v}, v45")
    e("    v_lshrrev_b32_e32 v46, 5, v0")
    e("    v_lshlrev_b32_e32 v46, 4, v46")
    e("    v_and_b32_e32 v47, 31, v0")
    e("    v_cmp_eq_u32_e32 vcc_lo, 0, v47")
    e("    s_and_saveexec_b32 s20, vcc_lo")
    for t in range(nt):
        e(f"    ds_store_b32 v46, v{41 + t} offset:{4 * t}")
    e("    s_mov_b32 exec_lo, s20")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    # lanes t < NT of wave 0: CM[t][tgid]; then lane 0 counts the workgroup and flags the last one in LDS[64]
    e("    v_mov_b32_e32 v45, 0")
    e(f"    v_cmp_gt_u32_e32 vcc_lo, {nt}, v0")
    e("    s_and_saveexec_b32 s20, vcc_lo")
    e("    s_cbranch_execz .Lcm_done")
    e("    v_lshlrev_b32_e32 v46, 2, v0")
    e("    ds_load_b32 v41, v46")
    e("    ds_load_b32 v42, v46 offset:16")
    e("    ds_load_b32 v43, v46 offset:32")
    e("    ds_load_b32 v44, v46 offset:48")
    e("    s_waitcnt lgkmcnt(0)")
    e("    v_max_f32_e32 v41, v41, v42")
    e("    v_max_f32_e32 v43, v43, v44")
    e("    v_max_f32_e32 v41, v41, v43")
    e("    v_lshlrev_b32_e32 v46, 11, v0")  # t * 2048
    e("    v_add_nc_u32_e32 v46, s2, v46")
    e("    v_lshlrev_b32_e32 v46, 2, v46")
    e("    global_store_b32 v46, v41, s[6:7]")
    e("    s_waitcnt_vscnt null, 0x0")
    e("    s_mov_b32 exec_lo, 1")
    e("    v_mov_b32_e32 v46, 0")
    e("    v_mov_b32_e32 v47, 1")
    e("    global_atomic_add_u32 v45, v46, v47, s[14:15] glc")
    e("    s_waitcnt vmcnt(0)")
    e("    s_lshr_b32 s21, s12, 7")
    e("    s_sub_u32 s21, s21, 1")
    e("    v_cmp_eq_u32_e32 vcc_lo, s21, v45")
    e("    v_cndmask_b32_e64 v45, 0, 1, vcc_lo")
    e("    ds_store_b32 v46, v45 offset:64")
    e("    s_waitcnt lgkmcnt(0)")
    e(".Lcm_done:")
    e("    s_mov_b32 exec_lo, s20")
    e("    s_barrier")
    e("    v_mov_b32_e32 v46, 0")
    e("    ds_load_b32 v45, v46 offset:64")
    e("    s_waitcnt lgkmcnt(0)")
    e("    v_readfirstlane_b32 s21, v45")
    e("    s_cmp_eq_u32 s21, 0")
    e("    s_cbranch_scc1 .Lend")
    # last workgroup: wave w < NT computes token w's threshold key; wave 0 resets the counter
    e("    v_readfirstlane_b32 s22, v0")
    e("    s_lshr_b32 s22, s22, 5")  # wave id = token
    e(f"    s_cmp_ge_u32 s22, {nt}")
    e("    s_cbranch_scc1 .Lend")
    e("    s_lshr_b32 s21, s12, 7")  # n_chunks
    e("    s_lshl_b32 s23, s22, 13")  # token * 8192 B
    e("    s_add_u32 s16, s6, s23")
    e("    s_addc_u32 s17, s7, 0")
    e("    s_add_u32 s18, s16, 0x1000")
    e("    s_addc_u32 s19, s17, 0")
    e("    v_and_b32_e32 v47, 31, v0")
    e("    v_lshlrev_b32_e32 v46, 2, v47")
    # lane l holds the chunk maxima l + 32 k (k = 0..63) as the high 16 bits of their keys (0 past n_chunks), two
    # per VGPR in v[48:79]; 16 k at a time through v[80:95]; blocks of 16 k past n_chunks (s21) are skipped
    for kb in range(4):
        if kb:
            e(f"    s_cmp_le_u32 s21, {512 * kb}")
            e("    s_cbranch_scc1 .Lkeys_done")
        for k in range(16 * kb, 16 * kb + 16):
            base = "s[16:17]" if k < 32 else "s[18:19]"
            e(f"    global_load_b32 v{80 + k % 16}, v46, {base} offset:{(k % 32) * 128} glc dlc")
        e("    s_waitcnt vmcnt(0)")
        for k in range(16 * kb, 16 * kb + 16):
            v = 80 + k % 16
            to_key(e, v, 45)
            e(f"    s_sub_i32 s20, s21, {32 * k}")
            e("    v_cmp_gt_i32_e32 vcc_lo, s20, v47")
            e(f"    v_cndmask_b32_e32 v{v}, 0, v{v}, vcc_lo")
        for i in range(8):
            e(f"    v_perm_b32 v{48 + 8 * kb + i}, v{81 + 2 * i}, v{80 + 2 * i}, 0x7060302")
    e(".Lkeys_done:")
    # thr16 = largest 16-bit key with count(key16 >= thr16) >= K (the K-th largest key16), one bit at a time from
    # the top; the threshold key thr16 << 16 is at most the K-th largest key, so the candidates are a superset of
    # the rows >= the K-th largest chunk maximum. Counts per lane in v46 (VALU only), then a wave sum.
    e("    s_mov_b32 s24, 0x76543210")
    e("    s_mov_b32 s25, 0xfedcba98")
    e("    s_mov_b32 s20, 0")
    e("    s_mov_b32 s23, 0x8000")
    e(".Lbis:")
    e("    s_or_b32 s26, s20, s23")
    e("    v_mov_b32_e32 v46, 0")
    for kb in range(4):
        if kb:
            e(f"    s_cmp_le_u32 s21, {512 * kb}")
            e("    s_cbranch_scc1 .Lcnt_done")
        for i in range(8):
            for h in "lh":
                e(f"    v_cmp_le_u16_e32 vcc_lo, s26, v{48 + 8 * kb + i}.{h}")
                e("    v_add_co_ci_u32_e32 v46, vcc_lo, 0, v46, vcc_lo")
    e(".Lcnt_done:")
    e("    v_add_nc_u32_dpp v46, v46, v46 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf")
    e("    v_add_nc_u32_dpp v46, v46, v46 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf")
    e("    v_add_nc_u32_dpp v46, v46, v46 row_xmask:4 row_mask:0xf bank_mask:0xf")
    e("    v_add_nc_u32_dpp v46, v46, v46 row_xmask:8 row_mask:0xf bank_mask:0xf")
    e("    v_permlanex16_b32 v45, v46, s24, s25")
    e("    v_add_nc_u32_e32 v46, v46, v45")
    e("    v_readfirstlane_b32 s27, v46")
    e("    s_cmp_lt_u32 s27, s13")
    e("    s_cselect_b32 s20, s20, s26")
    e("    s_lshr_b32 s23, s23, 1")
    e("    s_cmp_lg_u32 s23, 0")
    e("    s_cbranch_scc1 .Lbis")
    e("    s_lshl_b32 s20, s20, 16")
    e("    s_lshl_b32 s23, s22, 2")
    e("    v_mov_b32_e32 v45, s23")
    e("    v_mov_b32_e32 v46, s20")
    e("    v_mov_b32_e32 v47, 0")
    e("    s_mov_b32 exec_lo, 1")
    e("    global_store_b32 v45, v46, s[14:15] offset:4")
    e("    s_cmp_eq_u32 s22, 0")
    e("    s_cbranch_scc0 .Lend")
    e("    global_store_b32 v47, v47, s[14:15]")  # counter = 0 for the next launch
    e(".Lend:")
    e("    s_endpgm")
    return L + trailer(name, 56, 128, 96, max(QX(1, nt - 1) + 8, 28))


# ---------------------------------------------------------------------------------------------------------------
# pick
# SGPRs: s[4:5] P_val s[6:7] P_idx s[8:9] W s[10:11] x s[12:13] T s[14:15] CM s16 M s17 n_chunks s[18:19] sync
#        s20 tok, s21 g, s22 thr key, s26/s27 tmp, s30 best val, s31 best idx, s35 best tie key, s32 chunk mask, s33 lane, s34 chunk,
#        s[36:39] row masks, s40 j, s41 row, s[42:43] row ptr, s44 val, s45 mask, s[46:47] T chunk ptr, s48/s49
# VGPRs: v0 lane, v1 lane*40, v[2:3] dx0 sx0, v[4:11] qx0, v[12:13] dx1 sx1, v[14:21] qx1, v22 lane*18,
#        v23 lane*4, v[24:27] q blk0, v[28:31] q blk1, v32/v33 d, v[34:41] nibbles, v42..v47 temp
# ---------------------------------------------------------------------------------------------------------------
def pick():
    name = "k_lmh_pick"
    L = header(name, "exact Q4_0 scores of the screen candidates (rows >= K-th largest chunk maximum).")
    e = L.append
    e("    s_load_b512 s[4:19], s[0:1], 0x0")
    e("    v_lshlrev_b32_e32 v23, 2, v0")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_lshr_b32 s20, s2, 8")  # token
    e("    s_and_b32 s21, s2, 0xff")  # g
    e("    s_lshl_b32 s26, s20, 2")
    e("    v_mov_b32_e32 v42, s26")
    e("    global_load_b32 v43, v42, s[18:19] offset:4 glc dlc")
    e("    s_lshl_b32 s26, s20, 13")  # token * 2048 * 4
    e("    s_add_u32 s14, s14, s26")
    e("    s_addc_u32 s15, s15, 0")
    # my chunks: c = g + 256 * lane (lanes 0..7)
    e("    v_lshlrev_b32_e32 v44, 8, v0")
    e("    v_add_nc_u32_e32 v44, s21, v44")
    e("    v_cmp_gt_u32_e64 s26, s17, v44")
    e("    v_lshlrev_b32_e32 v44, 2, v44")
    e("    v_cndmask_b32_e64 v44, 0, v44, s26")
    e("    global_load_b32 v45, v44, s[14:15]")
    e("    s_waitcnt vmcnt(0)")
    e("    v_readfirstlane_b32 s22, v43")
    to_key(e, 45, 46)
    e("    v_cmp_le_u32_e32 vcc_lo, s22, v45")
    e("    s_and_b32 s32, vcc_lo, s26")
    e("    s_mov_b32 s30, 0xf1000000")
    e("    s_mov_b32 s31, 0")
    e("    s_mov_b32 s35, -1")
    e("    s_cmp_eq_u32 s32, 0")
    e("    s_cbranch_scc1 .Lout")
    e(f"    s_mul_i32 s26, s20, {XSTRIDE}")
    e("    s_add_u32 s10, s10, s26")
    e("    s_addc_u32 s11, s11, 0")
    e("    s_mul_i32 s26, s20, s16")  # token * M
    e("    s_lshl_b32 s26, s26, 2")
    e("    s_add_u32 s12, s12, s26")
    e("    s_addc_u32 s13, s13, 0")
    e("    v_mul_u32_u24_e32 v1, 40, v0")
    e("    v_mul_u32_u24_e32 v22, 18, v0")
    # x blocks lane and lane + 32
    e("    global_load_b64 v[2:3], v1, s[10:11]")
    e("    global_load_b128 v[4:7], v1, s[10:11] offset:8")
    e("    global_load_b128 v[8:11], v1, s[10:11] offset:24")
    e("    global_load_b64 v[12:13], v1, s[10:11] offset:1280")
    e("    global_load_b128 v[14:17], v1, s[10:11] offset:1288")
    e("    global_load_b128 v[18:21], v1, s[10:11] offset:1304")
    e("    s_waitcnt vmcnt(0)")
    e("    v_mul_f32_e32 v3, 0xc1000000, v3")  # -8 sx, as the Q4_0 head
    e("    v_mul_f32_e32 v13, 0xc1000000, v13")
    e("    s_mov_b32 s48, 0x76543210")
    e("    s_mov_b32 s49, 0xfedcba98")
    e(".Lchunk:")
    e("    s_cmp_eq_u32 s32, 0")
    e("    s_cbranch_scc1 .Lout")
    e("    s_ff1_i32_b32 s33, s32")
    e("    s_bitset0_b32 s32, s33")
    e("    s_lshl_b32 s34, s33, 8")
    e("    s_add_u32 s34, s34, s21")  # chunk
    e("    s_lshl_b32 s26, s34, 9")
    e("    s_add_u32 s46, s12, s26")
    e("    s_addc_u32 s47, s13, 0")
    for j in range(4):
        e(f"    global_load_b32 v{44 + j}, v23, s[46:47] offset:{128 * j}")
    e("    s_waitcnt vmcnt(0)")
    for j in range(4):
        to_key(e, 44 + j, 43)
        e(f"    v_cmp_le_u32_e64 s{36 + j}, s22, v{44 + j}")
    e("    s_mov_b32 s40, 0")
    e(".Lsub:")
    e("    s_cmp_eq_u32 s40, 0")
    e("    s_cselect_b32 s45, s36, s37")
    e("    s_cmp_eq_u32 s40, 2")
    e("    s_cselect_b32 s45, s38, s45")
    e("    s_cmp_eq_u32 s40, 3")
    e("    s_cselect_b32 s45, s39, s45")
    e(".Lrow:")
    e("    s_cmp_eq_u32 s45, 0")
    e("    s_cbranch_scc1 .Lsub_next")
    e("    s_ff1_i32_b32 s26, s45")
    e("    s_bitset0_b32 s45, s26")
    e("    s_lshl_b32 s41, s34, 7")
    e("    s_lshl_b32 s33, s40, 5")
    e("    s_add_u32 s41, s41, s33")
    e("    s_add_u32 s41, s41, s26")  # row
    e("    s_mul_i32 s26, s41, 1152")
    e("    s_add_u32 s42, s8, s26")
    e("    s_addc_u32 s43, s9, 0")
    e("    global_load_u16 v32, v22, s[42:43]")
    e("    global_load_b128 v[24:27], v22, s[42:43] offset:2")
    e("    global_load_u16 v33, v22, s[42:43] offset:576")
    e("    global_load_b128 v[28:31], v22, s[42:43] offset:578")
    e("    s_waitcnt vmcnt(0)")
    # lane l: blocks l and l + 32; p = d * fma(float(sum q * qx), dx, -8 sx) as k_lmhead_q4_0_b*_r128
    for blk, (dv, qv, xd, xq) in enumerate(((32, 24, 2, 4), (33, 28, 12, 14))):
        e(f"    v_cvt_f32_f16_e32 v{dv}, v{dv}.l")
        for i in range(4):
            e(f"    v_and_b32_e32 v{34 + i}, 0xf0f0f0f, v{qv + i}")
            e(f"    v_lshrrev_b32_e32 v{38 + i}, 4, v{qv + i}")
            e(f"    v_and_b32_e32 v{38 + i}, 0xf0f0f0f, v{38 + i}")
        acc = 42 + blk
        for i in range(8):
            c = "0" if i == 0 else f"v{acc}"
            e(f"    v_dot4_i32_iu8 v{acc}, v{34 + i}, v{xq + i}, {c} neg_lo:[1,1,0]")
        e(f"    v_cvt_f32_i32_e32 v{acc}, v{acc}")
        e(f"    v_fma_f32 v{acc}, v{acc}, v{xd}, v{xd + 1}")
        e(f"    v_mul_f32_e32 v{acc}, v{dv}, v{acc}")
    # pairwise sum of 16-lane rows (xor 1, 2, 4, 8), then the two rows, then blocks 0..31 + blocks 32..63:
    # the association of the Q4_0 head (16-lane DPP tree, lane 0 + lane 16, wave 0 + wave 1)
    for acc in (42, 43):
        e(f"    v_add_f32_dpp v{acc}, v{acc}, v{acc} quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf")
        e(f"    v_add_f32_dpp v{acc}, v{acc}, v{acc} quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf")
        e(f"    v_add_f32_dpp v{acc}, v{acc}, v{acc} row_xmask:4 row_mask:0xf bank_mask:0xf")
        e(f"    v_add_f32_dpp v{acc}, v{acc}, v{acc} row_xmask:8 row_mask:0xf bank_mask:0xf")
        e(f"    v_permlanex16_b32 v{acc + 4}, v{acc}, s48, s49")
        e(f"    v_add_f32_e32 v{acc}, v{acc}, v{acc + 4}")
    e("    v_add_f32_e32 v42, v42, v43")
    e("    v_readfirstlane_b32 s44, v42")
    # tie order of k_lmhead_q4_0_b*_r128 inside a chunk: row rr sits in lane rr & 63 (rr >= 64 loses to rr - 64
    # on a tie) and the 64-lane tree keeps the lower lane of each pair, so the earlier row of a tie is the one
    # with the smaller bit-reversed lane; across this workgroup's chunks the lower chunk wins (k_argmax_partials)
    e("    s_and_b32 s26, s41, 63")
    e("    s_brev_b32 s26, s26")
    e("    s_lshr_b32 s26, s26, 25")
    e("    s_bfe_u32 s27, s41, 0x10006")
    e("    s_or_b32 s26, s26, s27")
    e("    s_lshl_b32 s27, s34, 7")
    e("    s_or_b32 s26, s26, s27")  # tie order key of the row
    e("    s_cmp_gt_f32 s44, s30")
    e("    s_cbranch_scc1 .Ltake")
    e("    s_cmp_eq_f32 s44, s30")
    e("    s_cbranch_scc0 .Lrow")
    e("    s_cmp_lt_u32 s26, s35")
    e("    s_cbranch_scc0 .Lrow")
    e(".Ltake:")
    e("    s_mov_b32 s30, s44")
    e("    s_mov_b32 s31, s41")
    e("    s_mov_b32 s35, s26")
    e("    s_branch .Lrow")
    e(".Lsub_next:")
    e("    s_add_u32 s40, s40, 1")
    e("    s_cmp_lt_u32 s40, 4")
    e("    s_cbranch_scc1 .Lsub")
    e("    s_branch .Lchunk")
    e(".Lout:")
    e("    s_lshl_b32 s26, s2, 2")
    e("    v_mov_b32_e32 v42, s26")
    e("    v_mov_b32_e32 v43, s30")
    e("    v_mov_b32_e32 v44, s31")
    e("    s_mov_b32 exec_lo, 1")
    e("    global_store_b32 v42, v43, s[4:5]")
    e("    global_store_b32 v42, v44, s[6:7]")
    e("    s_endpgm")
    return L + trailer(name, 64, 0, 48, 50)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    for fname, lines in (("lmh_screen_b1.s", screen(1)), ("lmh_pick.s", pick())):
        (out / fname).write_text(LICENSE_HEADER + "\n".join(lines) + "\n")
        print("wrote", out / fname)


if __name__ == "__main__":
    main()
