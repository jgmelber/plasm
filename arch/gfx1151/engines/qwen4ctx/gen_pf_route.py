#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gen_pf_route.py - generate the chunked-prefill MoE routing kernels (gfx1151 LLVM AMDGPU assembly).

Usage: python3 -I gen_pf_route.py <out_dir>
Writes pf_moe_topk.s and pf_moe_group.s (committed next to this script; build_prefill.sh regenerates and compares).

pf_moe_topk replaces Plasm's k_moe_router (one 256-thread workgroup per row, every reduction step an LDS round trip
plus a barrier) in the chunked prefill. One wave per row, 8 rows per workgroup, no LDS and no barriers. The output
bits are k_moe_router's: the same instructions per value (v_sub, mul by log2e, v_exp, v_rcp, mul), the sum of the 256
exps in k_moe_router's LDS tree order (a[l] += a[l + s], s = 128, 64, ..., 1; lane x holds the elements x + 32m, so
s >= 32 are in-lane adds, s = 16 a permlanex16, s <= 8 DPP row_shl), and the top-8 argmax in the same tree with the
same tie rule (the partner replaces the candidate only when strictly greater), so ties resolve identically.

pf_moe_group replaces pf_gemm_moe_group_c<C> (same kernarg, same outputs bit for bit, any C <= 16384): the slot
rank of a (token, expert) pair reads a per-(expert, word) popcount prefix from LDS instead of walking the expert's
bitmap one ds_load + wait per word.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_pf import LICENSE_HEADER, K, add64, check_vopd

LOG2E = "0x3fb8aa3b"
NEG1 = "-1.0"


def gen_moe_topk():
    k = K("pf_moe_topk")
    doc = """
pf_moe_topk - Qwen4 MoE router softmax + top-8 + renormalisation for the rows of a prefill chunk; k_moe_router's
output bits (gen_pf_route.py). Wave w of workgroup g handles row r = 8g + w (rows r >= C exit).
  p = softmax(logits[r]) (max, exp2((l - max) log2e), sum in k_moe_router's tree order, p = e * rcp(sum));
  8 times: (best, i) = argmax p (k_moe_router's tree and tie rule), w_sum += best, p[i] = -1;
  topk_ids[r][k] = i_k, topk_w[r][k] = best_k * rcp(w_sum).

Kernarg (32 B):
  +0x00 u64 topk_ids  u32 [C][8]
  +0x08 u64 topk_w    f32 [C][8]
  +0x10 u64 logits    f32 [C][256]
  +0x18 u32 C
Launch: block_x = 256, grid_x = ceil(C / 8) * 256, lds_bytes = 0
"""
    k("s_load_b256 s[4:11], s[0:1], 0x0")  # ids s[4:5], w s[6:7], logits s[8:9], C s10
    k("v_and_b32_e32 v1, 31, v0")  # lane x
    k("v_lshrrev_b32_e32 v2, 5, v0")
    k("v_readfirstlane_b32 s12, v2")  # wave
    k("s_lshl_b32 s13, s2, 3")
    k("s_add_u32 s13, s13, s12")  # row r
    k("s_waitcnt lgkmcnt(0)")
    k("s_cmp_ge_u32 s13, s10")
    k("s_cbranch_scc1 .Ltopk_end")
    k("s_lshl_b32 s14, s13, 10")
    add64(k, 16, 8, "s14")  # logits row
    k("v_lshlrev_b32_e32 v3, 2, v1")  # x * 4
    A, IDX, B, I, T, TI = 8, 16, 24, 32, 40, 41  # values, element index, argmax candidates, temps
    for m in range(8):
        k("global_load_b32 v%d, v3, s[16:17] offset:%d" % (A + m, 128 * m))
        k("v_add_nc_u32_e32 v%d, %d, v1" % (IDX + m, 32 * m))
    k("s_mov_b32 s20, 0x76543210")
    k("s_mov_b32 s21, 0xfedcba98")
    k("s_waitcnt vmcnt(0)")
    # max (exact in any order)
    k("v_max_f32_e32 v%d, v%d, v%d" % (T, A, A + 1))
    for m in range(2, 8):
        k("v_max_f32_e32 v%d, v%d, v%d" % (T, T, A + m))
    k("v_permlanex16_b32 v%d, v%d, s20, s21" % (TI, T))
    k("v_max_f32_e32 v%d, v%d, v%d" % (T, T, TI))
    for s in (8, 4, 2, 1):
        k("v_max_f32_dpp v%d, v%d, v%d row_ror:%d row_mask:0xf bank_mask:0xf" % (T, T, T, s))
    k("v_readlane_b32 s22, v%d, 0" % T)  # max
    # e = exp2((l - max) * log2e)
    for m in range(8):
        k("v_sub_f32_e64 v%d, v%d, s22" % (A + m, A + m))
        k("v_mul_f32_e32 v%d, %s, v%d" % (A + m, LOG2E, A + m))
        k("v_exp_f32_e32 v%d, v%d" % (A + m, A + m))
    # sum in k_moe_router's LDS tree order: a[l] = a[l] + a[l + s]
    for m in range(8):
        k("v_mov_b32_e32 v%d, v%d" % (B + m, A + m))
    for s, pairs in ((128, [(0, 4), (1, 5), (2, 6), (3, 7)]), (64, [(0, 2), (1, 3)]), (32, [(0, 1)])):
        for a, b in pairs:
            k("v_add_f32_e32 v%d, v%d, v%d" % (B + a, B + a, B + b))
    k("v_permlanex16_b32 v%d, v%d, s20, s21" % (TI, B))
    k("v_add_f32_e32 v%d, v%d, v%d" % (B, B, TI))  # s = 16 (lanes 0..15)
    for s in (8, 4, 2, 1):
        k("v_mov_b32_dpp v%d, v%d row_shl:%d row_mask:0xf bank_mask:0xf" % (TI, B, s))
        k("v_add_f32_e32 v%d, v%d, v%d" % (B, B, TI))
    k("v_readlane_b32 s23, v%d, 0" % B)  # sum
    k("v_rcp_f32_e32 v%d, s23" % T)
    for m in range(8):
        k("v_mul_f32_e32 v%d, v%d, v%d" % (A + m, A + m, T))  # p = e * rcp(sum)
    # top-8
    k("v_mov_b32_e32 v%d, 0" % (T + 2))  # w_sum (uniform)
    for kk in range(8):
        for m in range(8):
            k("v_mov_b32_e32 v%d, v%d" % (B + m, A + m))
            k("v_mov_b32_e32 v%d, v%d" % (I + m, IDX + m))
        for s, pairs in ((128, [(0, 4), (1, 5), (2, 6), (3, 7)]), (64, [(0, 2), (1, 3)]), (32, [(0, 1)])):
            for a, b in pairs:
                k("v_cmp_gt_f32_e32 vcc_lo, v%d, v%d" % (B + b, B + a))  # other > best
                k("v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo" % (B + a, B + a, B + b))
                k("v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo" % (I + a, I + a, I + b))
        for s in (16, 8, 4, 2, 1):
            if s == 16:
                k("v_permlanex16_b32 v%d, v%d, s20, s21" % (T, B))
                k("v_permlanex16_b32 v%d, v%d, s20, s21" % (TI, I))
            else:
                k("v_mov_b32_dpp v%d, v%d row_shl:%d row_mask:0xf bank_mask:0xf" % (T, B, s))
                k("v_mov_b32_dpp v%d, v%d row_shl:%d row_mask:0xf bank_mask:0xf" % (TI, I, s))
            k("v_cmp_gt_f32_e32 vcc_lo, v%d, v%d" % (T, B))
            k("v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo" % (B, B, T))
            k("v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo" % (I, I, TI))
        k("v_readlane_b32 s%d, v%d, 0" % (24 + kk, B))  # best_p
        k("v_readlane_b32 s%d, v%d, 0" % (32 + kk, I))  # best id
        k("v_add_f32_e32 v%d, s%d, v%d" % (T + 2, 24 + kk, T + 2))  # w_sum += best_p
        if kk < 7:
            for m in range(8):
                k("v_cmp_eq_u32_e32 vcc_lo, s%d, v%d" % (32 + kk, IDX + m))
                k("v_cndmask_b32_e64 v%d, v%d, %s, vcc_lo" % (A + m, A + m, NEG1))
    # lane k < 8: topk_ids[r][k] = id_k, topk_w[r][k] = best_k * rcp(w_sum)
    W, ID = 44, 45
    for kk in range(8):
        k("v_writelane_b32 v%d, s%d, %d" % (W, 24 + kk, kk))
        k("v_writelane_b32 v%d, s%d, %d" % (ID, 32 + kk, kk))
    k("v_rcp_f32_e32 v%d, v%d" % (T + 3, T + 2))
    k("v_mul_f32_e32 v%d, v%d, v%d" % (W, W, T + 3))
    k("s_lshl_b32 s14, s13, 5")
    add64(k, 16, 4, "s14")
    add64(k, 18, 6, "s14")
    k("s_mov_b32 exec_lo, 0xff")
    k("global_store_b32 v3, v%d, s[16:17]" % ID)
    k("global_store_b32 v3, v%d, s[18:19]" % W)
    k.label(".Ltopk_end")
    return k.text(32, 0, 48, 40, doc)


G_BM, G_PFX, G_CNT, G_OFF, G_BASE, G_TOT = 0x0000, 0x8000, 0xC000, 0xC400, 0xC800, 0xCC00
G_LDS = 0xD000


def gen_moe_group():
    """Drop-in for pf_gemm_moe_group_c<C> (same kernarg, same outputs bit for bit) for any C <= 16384."""
    k = K("pf_moe_group")
    doc = (
        """
pf_moe_group - (token, expert) pairs of the top-8 -> per-expert contiguous slots for the routed expert GEMMs
(gen_pf_route.py). Same kernarg and the same outputs as pf_gemm_moe_group_c<C> (pf_gemm/gen/pfgen.py build_group):
slots of expert e are off[e] .. off[e] + cnt[e] - 1 in ascending token order, off = exclusive prefix of cnt.
One workgroup of 1024 threads, any C <= 16384, no global atomics:
  counts by LDS atomic add (integers: order-free), off by a wave scan;
  per block of 1024 tokens: bitmap [256 experts][32 words], per-(expert, word) exclusive popcount prefix (u16),
  rank of (t, e) = off[e] + (count of e in earlier blocks) + prefix[e][t / 32] + popc(word & bits below t).
Each rank is 4 LDS loads behind one wait (build_group walks the bitmap words one wait at a time).

Kernarg (56 B):
  +0x00 u64 topk_ids  u32 [C][8]
  +0x08 u64 topk_w    f32 [C][8]
  +0x10 u32 C
  +0x18 u64 einfo     {u32 off, u32 cnt} [256]
  +0x20 u64 slot_tok  u32 [C * 8]
  +0x28 u64 slot_w    f32 [C * 8]
  +0x30 u64 tok_slot  u32 [C][8]
Launch: block_x = 1024, grid_x = 1024, lds_bytes = %d
"""
        % G_LDS
    )
    k(
        "s_load_b512 s[4:19], s[0:1], 0x0"
    )  # ids 4:5, w 6:7, C 8, einfo 10:11, slot_tok 12:13, slot_w 14:15, tok_slot 16:17
    k("v_lshlrev_b32_e32 v1, 2, v0")  # tid * 4
    k("v_lshrrev_b32_e32 v2, 5, v0")
    k("v_readfirstlane_b32 s20, v2")  # wave
    k("v_and_b32_e32 v3, 31, v0")  # lane
    k("v_mov_b32_e32 v4, 0")
    k("v_cmp_gt_u32_e32 vcc_lo, 256, v0")
    k("s_and_saveexec_b32 s21, vcc_lo")
    k("ds_store_b32 v1, v4 offset:%d" % G_CNT)
    k("ds_store_b32 v1, v4 offset:%d" % G_BASE)
    k("s_mov_b32 exec_lo, s21")
    k("s_waitcnt lgkmcnt(0)")
    k("s_lshl_b32 s22, s8, 3")  # pairs 8C
    k("s_barrier")
    # 1. counts: pairs p = tid + 1024 i
    k("v_mov_b32_e32 v5, 1")
    k("s_mov_b32 s23, 0")
    k.label(".Lg_cnt")
    k("v_add_nc_u32_e32 v6, s23, v0")
    k("v_cmp_gt_u32_e32 vcc_lo, s22, v6")
    k("s_and_saveexec_b32 s21, vcc_lo")
    k("v_lshlrev_b32_e32 v7, 2, v6")
    k("global_load_b32 v8, v7, s[4:5]")
    k("s_waitcnt vmcnt(0)")
    k("v_lshlrev_b32_e32 v8, 2, v8")
    k("ds_add_u32 v8, v5 offset:%d" % G_CNT)
    k("s_mov_b32 exec_lo, s21")
    k("s_addk_i32 s23, 0x400")
    k("s_cmp_lt_u32 s23, s22")
    k("s_cbranch_scc1 .Lg_cnt")
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    # 2. off = exclusive prefix of cnt (wave 0: lane l owns experts 8l .. 8l+7), einfo
    k("s_cmp_lg_u32 s20, 0")
    k("s_cbranch_scc1 .Lg_scan_done")
    k("v_lshlrev_b32_e32 v6, 5, v3")  # lane * 32 bytes
    k("ds_load_b128 v[8:11], v6 offset:%d" % G_CNT)
    k("ds_load_b128 v[12:15], v6 offset:%d" % (G_CNT + 16))
    k("s_waitcnt lgkmcnt(0)")
    k("v_mov_b32_e32 v16, 0")  # exclusive local prefixes v16..v23
    for j in range(1, 8):
        k("v_add_nc_u32_e32 v%d, v%d, v%d" % (16 + j, 16 + j - 1, 8 + j - 1))
    k("v_add_nc_u32_e32 v24, v23, v15")  # lane total
    # inclusive scan of lane totals over 32 lanes (integers: any order)
    k("v_mov_b32_e32 v25, v24")
    for sh in (1, 2, 4, 8):
        k("v_mov_b32_dpp v26, v25 row_shr:%d row_mask:0xf bank_mask:0xf bound_ctrl:1" % sh)
        k("v_add_nc_u32_e32 v25, v25, v26")
    k("v_readlane_b32 s24, v25, 15")
    k("v_cmp_le_u32_e32 vcc_lo, 16, v3")
    k("v_cndmask_b32_e64 v26, 0, s24, vcc_lo")
    k("v_add_nc_u32_e32 v25, v25, v26")
    k("v_sub_nc_u32_e32 v25, v25, v24")  # exclusive lane base
    for j in range(8):
        k("v_add_nc_u32_e32 v%d, v%d, v25" % (16 + j, 16 + j))
    k("ds_store_b128 v6, v[16:19] offset:%d" % G_OFF)
    k("ds_store_b128 v6, v[20:23] offset:%d" % (G_OFF + 16))
    # einfo[8l + j] = {off, cnt}
    k("v_lshlrev_b32_e32 v6, 6, v3")  # lane * 64
    for j in range(8):
        k("v_mov_b32_e32 v%d, v%d" % (28 + 2 * (j % 2), 16 + j))
        k("v_mov_b32_e32 v%d, v%d" % (29 + 2 * (j % 2), 8 + j))
        k("global_store_b64 v6, v[%d:%d], s[10:11] offset:%d" % (28 + 2 * (j % 2), 29 + 2 * (j % 2), 8 * j))
    k.label(".Lg_scan_done")
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    # 3. blocks of 1024 tokens
    k("s_mov_b32 s25, 0")  # token block base t0
    k.label(".Lg_blk")
    # a. zero the bitmap (8192 dwords)
    k("v_lshlrev_b32_e32 v6, 5, v0")  # tid * 32
    k("v_mov_b32_e32 v8, 0")
    k("v_mov_b32_e32 v9, 0")
    k("v_mov_b32_e32 v10, 0")
    k("v_mov_b32_e32 v11, 0")
    k("ds_store_b128 v6, v[8:11] offset:%d" % G_BM)
    k("ds_store_b128 v6, v[8:11] offset:%d" % (G_BM + 16))
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    # b. set bits for the block's pairs p = 8 t0 + tid + 1024 i (i < 8); keep e, p in v[32..47]
    E, P = 72, 80
    k("s_lshl_b32 s26, s25, 3")
    for i in range(8):
        k("v_add_nc_u32_e32 v%d, s26, v0" % (P + i))
        if i:
            k("v_add_nc_u32_e32 v%d, %d, v%d" % (P + i, 1024 * i, P + i))
        k("v_mov_b32_e32 v%d, -1" % (E + i))
        k("v_cmp_gt_u32_e32 vcc_lo, s22, v%d" % (P + i))
        k("s_and_saveexec_b32 s21, vcc_lo")
        k("v_lshlrev_b32_e32 v6, 2, v%d" % (P + i))
        k("global_load_b32 v%d, v6, s[4:5]" % (E + i))
        k("s_mov_b32 exec_lo, s21")
    k("s_waitcnt vmcnt(0)")
    for i in range(8):
        k("v_cmp_gt_u32_e32 vcc_lo, s22, v%d" % (P + i))
        k("s_and_saveexec_b32 s21, vcc_lo")
        k("v_lshrrev_b32_e32 v6, 3, v%d" % (P + i))  # t
        k("v_subrev_nc_u32_e32 v6, s25, v6")  # t - t0
        k("v_lshrrev_b32_e32 v7, 5, v6")  # word
        k("v_lshl_add_u32 v7, v%d, 5, v7" % (E + i))  # e * 32 + word
        k("v_lshlrev_b32_e32 v7, 2, v7")
        k("v_and_b32_e32 v6, 31, v6")
        k("v_lshlrev_b32_e64 v6, v6, 1")
        k("ds_or_b32 v7, v6 offset:%d" % G_BM)
        k("s_mov_b32 exec_lo, s21")
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    # c. thread e < 256: exclusive popcount prefix per word (u16), block total
    k("v_cmp_gt_u32_e32 vcc_lo, 256, v0")
    k("s_and_saveexec_b32 s21, vcc_lo")
    k("v_lshlrev_b32_e32 v6, 7, v0")  # e * 128
    for q in range(8):
        k("ds_load_b128 v[%d:%d], v6 offset:%d" % (8 + 4 * q, 11 + 4 * q, G_BM + 16 * q))
    k("s_waitcnt lgkmcnt(0)")
    k("v_mov_b32_e32 v48, 0")
    for w in range(32):
        if w % 2 == 0:
            k("v_mov_b32_e32 v%d, v48" % (49 + w // 2))  # low half: prefix of word w
        else:
            k("v_lshl_or_b32 v%d, v48, 16, v%d" % (49 + w // 2, 49 + w // 2))
        k("v_bcnt_u32_b32 v48, v%d, v48" % (8 + w))
    k("v_lshlrev_b32_e32 v7, 6, v0")  # e * 64
    for q in range(4):
        k("ds_store_b128 v7, v[%d:%d] offset:%d" % (49 + 4 * q, 52 + 4 * q, G_PFX + 16 * q))
    k("ds_store_b32 v1, v48 offset:%d" % G_TOT)
    k("s_mov_b32 exec_lo, s21")
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    # d. ranks
    for i in range(8):
        k("v_cmp_gt_u32_e32 vcc_lo, s22, v%d" % (P + i))
        k("s_and_saveexec_b32 s21, vcc_lo")
        k("v_lshrrev_b32_e32 v6, 3, v%d" % (P + i))  # t
        k("v_subrev_nc_u32_e32 v7, s25, v6")  # tl
        k("v_lshrrev_b32_e32 v12, 5, v7")  # word
        k("v_lshlrev_b32_e32 v13, 2, v%d" % (E + i))  # e * 4
        k("v_lshl_add_u32 v14, v%d, 5, v12" % (E + i))
        k("v_lshlrev_b32_e32 v14, 2, v14")  # bitmap word address
        k("v_lshlrev_b32_e32 v15, 6, v%d" % (E + i))
        k("v_lshl_add_u32 v15, v12, 1, v15")  # e * 64 + word * 2
        k("ds_load_b32 v16, v13 offset:%d" % G_OFF)
        k("ds_load_b32 v17, v13 offset:%d" % G_BASE)
        k("ds_load_u16 v18, v15 offset:%d" % G_PFX)
        k("ds_load_b32 v19, v14 offset:%d" % G_BM)
        k("v_lshlrev_b32_e32 v20, 2, v%d" % (P + i))
        k("global_load_b32 v21, v20, s[6:7]")  # w
        k("s_waitcnt lgkmcnt(0)")
        k("v_and_b32_e32 v7, 31, v7")
        k("v_bfe_u32 v19, v19, 0, v7")  # bits below t
        k("v_add_nc_u32_e32 v16, v16, v17")
        k("v_add_nc_u32_e32 v16, v16, v18")
        k("v_bcnt_u32_b32 v16, v19, v16")  # slot
        k("global_store_b32 v20, v16, s[16:17]")  # tok_slot[p]
        k("v_lshlrev_b32_e32 v22, 2, v16")
        k("global_store_b32 v22, v6, s[12:13]")  # slot_tok
        k("s_waitcnt vmcnt(0)")
        k("global_store_b32 v22, v21, s[14:15]")  # slot_w
        k("s_mov_b32 exec_lo, s21")
    k("s_barrier")
    # e. base += block totals
    k("v_cmp_gt_u32_e32 vcc_lo, 256, v0")
    k("s_and_saveexec_b32 s21, vcc_lo")
    k("ds_load_b32 v6, v1 offset:%d" % G_BASE)
    k("ds_load_b32 v7, v1 offset:%d" % G_TOT)
    k("s_waitcnt lgkmcnt(0)")
    k("v_add_nc_u32_e32 v6, v6, v7")
    k("ds_store_b32 v1, v6 offset:%d" % G_BASE)
    k("s_mov_b32 exec_lo, s21")
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    k("s_addk_i32 s25, 0x400")
    k("s_cmp_lt_u32 s25, s8")
    k("s_cbranch_scc1 .Lg_blk")
    return k.text(56, G_LDS, 88, 32, doc)


GEN = {"pf_moe_topk": gen_moe_topk, "pf_moe_group": gen_moe_group}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    for name, fn in GEN.items():
        txt = fn().replace("Generated by gen_pf.py", "Generated by gen_pf_route.py")
        bad = check_vopd(txt)
        if bad:
            sys.exit("%s: VOPD parity violations: %s" % (name, bad[:3]))
        with open(os.path.join(out, name + ".s"), "w") as f:
            f.write(LICENSE_HEADER + txt)
        n = sum(1 for l in txt.split("\n") if l.startswith("    ") and not l.strip().startswith(("//", ".")))
        print("%-20s %5d instructions" % (name, n))


if __name__ == "__main__":
    main()
