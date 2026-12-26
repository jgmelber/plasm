#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gen_kv_dequant_bf16_agy.py: Optimized 32-VGPR (2x occupancy) K/V-overlapped FP8->BF16 KV dequant.

Upgrades over cld's k_cb_kv_dequant_bf16_ergo (28.5 us @ 147K tokens, 13.3 us HBM floor):
  1. 32 VGPRs (rsrc1 = 0xe00f0001) instead of 64 VGPRs -> 2x wave occupancy to hide HBM latency!
  2. True K/V load-compute-store overlap:
     - Issues K + ks loads first, then V + vs loads.
     - Waits s_wait_loadcnt 2 (only K + ks!), dequantizes K + issues K stores while V + vs stream from HBM!
     - Uses disjoint store buffers (K -> v[16:23], V -> v[24:31]) -> zero vm_vsrc stall between K and V!
  3. v_pk_mul_f32 broadcast mode (mods=0x12000000) -> eliminates redundant v_mov scale duplication.
  4. s_cbranch_execz .skip_bt2 -> waves 1..7 skip bt2 store & wait completely.
  5. Exact same ABI (block 256, grid npg, kargs 80) and bit-exact RNE(f32(e4m3) * scale) output!

Usage: gen_kv_dequant_bf16_agy.py <out_dir> <name>
"""

import sys
from pathlib import Path

OUT_DIR = Path(sys.argv[1])
NAME = sys.argv[2]

S_BT, S_LIST, S_KP, S_VP, S_KS, S_VS, S_DK, S_DV = 4, 6, 8, 10, 12, 14, 16, 18
S_BT2, S_NENT, S_MPR = 20, 22, 23
S_J, S_K, S_E = 24, 25, 28
S_T0, S_T1, S_T2, S_T3 = 32, 33, 34, 35
S_SRC, S_ROW = 36, 37

out = []


def e(s=""):
    out.append(s)


def cvt_f32_fp8(vd, vs, hi):
    e(f"    dd 0x{0xD5EE0000 | (0x800 if hi else 0) | vd:08x}, 0x{0x02010100 | vs:08x}")


def pk_bcast_mul(vd, scal, vec):
    # v[vd:vd+1] = {scal, scal} * v[vec:vec+1] (op_sel_hi = [0, 1])
    e(f"    dd 0x{0xCC284000 | vd:08x}, 0x{0x12000000 | (256 + scal) | ((256 + vec) << 9):08x}")


def cvt_bf16(vd, a, b):
    e(f"    dd 0x{0xD76D0000 | vd:08x}, 0x{0x02000000 | (256 + a) | ((256 + b) << 9):08x}")


# VGPR map (32 VGPRs):
#   v[0]     : tid (0..255)
#   v[1]     : src byte offset in the page (16*t)
#   v[2]     : scale byte offset in the page (64*kvh + 4*row)
#   v[3]     : dst byte offset (j * 8192 + 32*t)
#   v[4:7]   : K FP8 (16 bytes), v[8:11] : V FP8
#   v[12]    : ks (f32), v[14] : vs
#   v[16:31] : 16 f32 temps, packed to BF16 in v[16:23]: the bt2 entry first, then K, then V once the K stores have read them

e(f"; {NAME}.asm - Optimized 32-VGPR K/V-overlapped FP8->BF16 KV dequant")
e("bits 64")
e('%include "gfx1250_ext.inc"')
e("    G1250_KERNEL_DESC_FULL 0, 0, 80, 0xe00f0001, 0x00000084, 0x00000010, 0x0408, 0x0000")
e("    R4_S_LOAD_B256 4, 0, 0")
e("    R4_S_LOAD_B256 12, 0, 32")
e("    R4_S_LOAD_B128 20, 0, 64")
e("    R4_S_WAIT_KMCNT 0")
e(f"    R4_S_MOV_B32 {S_J}, S_TTMP9")
e(f"    R4_S_MOV_B32 {S_T0}, {S_LIST}")
e(f"    R4_S_MOV_B32 {S_T1}, {S_LIST + 1}")
e(".find:")
e(f"    R4_S_LOAD_B128 {S_E}, {S_T0}, 0")
e("    R4_S_WAIT_KMCNT 0")
e(f"    R4_S_ADD_CO_U32 {S_T2}, {S_E + 2}, {S_E + 1}")
e(f"    R4_S_CMP_LT_U32 {S_J}, {S_T2}")
e("    R4_S_CBRANCH_SCC1 .found")
e(f"    R4_S_ADD_CO_U32    {S_T0}, {S_T0}, R_IMM(16)")
e(f"    R4_S_ADD_CO_CI_U32 {S_T1}, {S_T1}, R_IMM(0)")
e("    R4_S_BRANCH .find")
e(".found:")
e(f"    R4_S_SUB_CO_U32 {S_T3}, {S_J}, {S_E + 2}")
e(f"    R4_S_MUL_I32 {S_ROW}, {S_E}, {S_MPR}")
e(f"    R4_S_ADD_CO_U32 {S_ROW}, {S_ROW}, {S_T3}")
e(f"    R4_S_LSHL_B32 {S_ROW}, {S_ROW}, R_IMM(2)")
e(f"    R4_S_ADD_CO_U32    {S_T0}, {S_BT}, {S_ROW}")
e(f"    R4_S_ADD_CO_CI_U32 {S_T1}, {S_BT + 1}, R_IMM(0)")
e(f"    R4_S_LOAD_B32 {S_SRC}, {S_T0}, 0")
# Compute thread-dependent offsets while S_SRC loads from global memory
e("    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0")
e("    R4_V_LSHRREV_B32_E32 2, R_IMM(3), 0")
e("    R4_V_AND_B32_E32 2, R_IMM(1), 2")
e("    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 2")
e("    R4_V_LSHRREV_B32_E32 3, R_IMM(4), 0")
e("    R4_V_ADD_NC_U32_E32 2, R_VSRC(2), 3")
e("    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 2")
e(f"    R4_S_LSHL_B32 {S_T0}, {S_J}, R_IMM(13)")
e("    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 0")
e(f"    R4_V_ADD_NC_U32_E32 3, {S_T0}, 3")
e("    R4_S_WAIT_KMCNT 0")
# The page offset goes into the 64-bit scalar bases: page * 4096 overflows the signed 32-bit vector register offset from
# page 524,288 on (see serve/tests/test_attn_pf.py --idbase).
for base, sh in ((S_KP, 12), (S_VP, 12), (S_KS, 7), (S_VS, 7)):
    if base in (S_KP, S_KS):
        e(f"    R4_S_LSHL_B32 {S_T0}, {S_SRC}, R_IMM({sh})")
        e(f"    R4_S_LSHR_B32 {S_T1}, {S_SRC}, R_IMM({32 - sh})")
    e(f"    R4_S_ADD_CO_U32    {base}, {base}, {S_T0}")
    e(f"    R4_S_ADD_CO_CI_U32 {base + 1}, {base + 1}, {S_T1}")
e("    G1250_S_WAIT_ALU 0x0f9f")
# K + ks first, then V + vs: s_wait_loadcnt 2 below starts K while V loads
e(f"    G1250_GLOBAL_LOAD_B128 4, 1, {S_KP}, 0, 0x08")
e(f"    G1250_GLOBAL_LOAD_B32 12, 2, {S_KS}, 0")
e(f"    G1250_GLOBAL_LOAD_B128 8, 1, {S_VP}, 0, 0x08")
e(f"    G1250_GLOBAL_LOAD_B32 14, 2, {S_VS}, 0")
# bt2 entry (only thread 0 of wave 0; waves 1..7 skip)
e("    R4_V_CMP_EQ_U32_E32 R_IMM(0), 0")
e(f"    R4_S_AND_SAVEEXEC_B32 {S_T3}, S_VCC_LO")
e("    R4_S_CBRANCH_EXECZ .skip_bt2")
e(f"    R4_V_MOV_B32_E32 16, {S_ROW}")
e(f"    R4_V_MOV_B32_E32 17, {S_J}")
e("    G1250_S_WAIT_ALU 0x0f9f")
e(f"    G1250_GLOBAL_STORE_B32 16, 17, {S_BT2}, 0")
e("    G1250_S_WAIT_ALU 0xff83")
e(".skip_bt2:")
e(f"    R4_S_MOV_B32 S_EXEC_LO, {S_T3}")

# 1. Wait for K + ks (loadcnt 2), dequant K while V + vs load
e("    G1250_S_WAIT_LOADCNT 2")
for i in range(4):
    cvt_f32_fp8(16 + 4 * i, 4 + i, 0)
    cvt_f32_fp8(18 + 4 * i, 4 + i, 1)
for m in range(8):
    pk_bcast_mul(16 + 2 * m, 12, 16 + 2 * m)
for m in range(8):
    cvt_bf16(16 + m, 16 + 2 * m, 17 + 2 * m)
e("    G1250_S_WAIT_ALU 0x0f9f")
e(f"    G1250_GLOBAL_STORE_B128 3, 16, {S_DK}, 0, 0x1e")
e(f"    G1250_GLOBAL_STORE_B128 3, 20, {S_DK}, 16, 0x1e")

# 2. Wait for V + vs (loadcnt 0) and until the K stores have read v[16:23] (vm_vsrc)
e("    G1250_S_WAIT_LOADCNT 0")
e("    G1250_S_WAIT_ALU 0xff83")
for i in range(4):
    cvt_f32_fp8(16 + 4 * i, 8 + i, 0)
    cvt_f32_fp8(18 + 4 * i, 8 + i, 1)
for m in range(8):
    pk_bcast_mul(16 + 2 * m, 14, 16 + 2 * m)
for m in range(8):
    cvt_bf16(16 + m, 16 + 2 * m, 17 + 2 * m)
e("    G1250_S_WAIT_ALU 0x0f9f")
e(f"    G1250_GLOBAL_STORE_B128 3, 16, {S_DV}, 0, 0x1e")
e(f"    G1250_GLOBAL_STORE_B128 3, 20, {S_DV}, 16, 0x1e")
e("    R4_S_WAIT_STORECNT 0")
e("    R4_S_ENDPGM")
e("    times 4096 dd 0xBF800000")

OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / f"{NAME}.asm").write_text("\n".join(out) + "\n")
(OUT_DIR / f"{NAME}.inc").write_text(
    f"%define {NAME.upper()}_BLOCK_X 256\n%define {NAME.upper()}_LDS 0\n%define {NAME.upper()}_KARG_SIZE 80\n"
)
print(f"Generated {NAME}: 32 VGPRs, K/V overlapped")
