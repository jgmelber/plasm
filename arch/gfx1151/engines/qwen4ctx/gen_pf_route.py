#!/usr/bin/env python3
"""gen_pf_route.py - generate the chunked-prefill MoE routing kernels (gfx1151 LLVM AMDGPU assembly).

Usage: python3 -I gen_pf_route.py <out_dir>
Writes pf_moe_topk.s (committed next to this script; build_prefill.sh regenerates and compares).

pf_moe_topk replaces Plasm's k_moe_router (one 256-thread workgroup per row, every reduction step an LDS round trip
plus a barrier) in the chunked prefill. One wave per row, 8 rows per workgroup, no LDS and no barriers. The output
bits are k_moe_router's: the same instructions per value (v_sub, mul by log2e, v_exp, v_rcp, mul), the sum of the 256
exps in k_moe_router's LDS tree order (a[l] += a[l + s], s = 128, 64, ..., 1; lane x holds the elements x + 32m, so
s >= 32 are in-lane adds, s = 16 a permlanex16, s <= 8 DPP row_shl), and the top-8 argmax in the same tree with the
same tie rule (the partner replaces the candidate only when strictly greater), so ties resolve identically.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_pf import K, add64, check_vopd  # noqa: E402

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


GEN = {"pf_moe_topk": gen_moe_topk}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    for name, fn in GEN.items():
        txt = fn().replace("Generated by gen_pf.py", "Generated by gen_pf_route.py")
        bad = check_vopd(txt)
        if bad:
            sys.exit("%s: VOPD parity violations: %s" % (name, bad[:3]))
        with open(os.path.join(out, name + ".s"), "w") as f:
            f.write(txt)
        n = sum(1 for l in txt.split("\n") if l.startswith("    ") and not l.strip().startswith(("//", ".")))
        print("%-20s %5d instructions" % (name, n))


if __name__ == "__main__":
    main()
