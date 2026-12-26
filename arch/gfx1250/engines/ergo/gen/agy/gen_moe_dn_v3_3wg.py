#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gen_moe_dn_v3_3wg.py: 256-VGPR, 3-WG/CU (12 waves/CU) hand-written gfx1250 MoE A8W4 down-proj

Upgrades:
  --splitbar : hides s_barrier_signal -> last 6 WMMAs -> s_barrier_wait
  --ovlp     : overlaps kh=1 W ds_loads with i=1 serpentine WMMAs in-place (0 extra VGPRs!)
  --prio     : AITER s_setprio 1 during WMMA bursts, s_setprio 0 during TDM/DS
"""

import sys
from pathlib import Path

OUT_DIR = Path(sys.argv[1])
NAME = sys.argv[2]
SPLITBAR = "--splitbar" in sys.argv
OVLP = "--ovlp" in sys.argv
PRIO = "--prio" in sys.argv
BM, BN, BK, NST = 64, 256, 256, 2
N_DIM, K_DIM = 8192, 4096

WR_M, WR_N = BM // 2, BN // 2
MI, NJ, NK = WR_M // 16, WR_N // 16, K_DIM // BK  # 2, 8, 16

PN_W, PK_W = BN // 16, (BK // 2) * 16
W_BYTES = PN_W * PK_W
X_STR, X_BYTES = BK + 16, BM * (BK + 16)
PN_S, WS_STR = BN // 32, BK + 16
WS_BYTES = PN_S * WS_STR
SBK, XS_BYTES = BK // 32, BM * (BK // 32)

OFF_W = 0
OFF_X = OFF_W + W_BYTES
OFF_WS = OFF_X + X_BYTES
OFF_XS = OFF_WS + WS_BYTES - 16  # the last WS row needs no 16 B pad
STAGE = OFF_XS + XS_BYTES  # 52848 B (16-byte aligned)
LDS = NST * STAGE  # 105,696 B, 3 WGs/CU

TDM_DW0_NOPAD = 0x00000000
TDM_DW0_PAD256 = 0x07500000

W_REG = 16  # v[16:79]
X_REG = 80  # v[80:111]
WS_REG = 112  # v[112:115]
XS_REG = 116  # v[116:117]
V_W_ST = [118, 119]
V_X_ST = [120, 121]
V_WS_ST = [122, 123]
V_XS_ST = [124, 125]
ACC = 128  # v[128:255]
VGPRS = 256

S_Y, S_X, S_XS, S_W, S_WS = 4, 8, 10, 12, 14
S_TILEE, S_META, S_MAXT, S_NX = 16, 20, 22, 23
S_WAVE, S_WM, S_WN = 24, 25, 26
S_TILE, S_PIDN, S_EXPT, S_KI = 27, 28, 29, 30
S_DW0, S_DW1 = 32, 36
S_DX0, S_DX1 = 44, 48
S_DS0, S_DS1 = 56, 60
S_LDS_W, S_LDS_X, S_LDS_WS = 68, 69, 70
S_T0, S_T1, S_T2, S_T3 = 72, 73, 74, 75

out = []


def e(s=""):
    out.append(s)


def acc_reg(i, j):
    return ACC + 8 * (i * NJ + j)


WAIT_VA_VDST0 = "    G1250_S_WAIT_ALU 0x0f9f"
WAIT_VM_VSRC0 = "    G1250_S_WAIT_ALU 0xff83"


def emit_tdm_stage(st, tag):
    st_off = st * STAGE
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {st_off}")
    e(f"    R4_S_ADD_CO_U32 {S_DW0 + 1}, {S_LDS_W}, {S_T0}")
    e(f"    G1250_TENSOR_LOAD_TO_LDS {S_DW0}, {S_DW1}")
    e(f"    R4_S_MOV_B32_LIT {S_T1}, {PK_W}")
    e(f"    R4_S_ADD_CO_U32 {S_DW0 + 2}, {S_DW0 + 2}, {S_T1}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_DW0 + 3}, {S_DW0 + 3}, R_IMM(0)")
    e(f"    R4_S_ADD_CO_U32 {S_DX0 + 1}, {S_LDS_X}, {S_T0}")
    e(f"    G1250_TENSOR_LOAD_TO_LDS {S_DX0}, {S_DX1}")
    e(f"    R4_S_MOV_B32_LIT {S_T1}, {BK}")
    e(f"    R4_S_ADD_CO_U32 {S_DX0 + 2}, {S_DX0 + 2}, {S_T1}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_DX0 + 3}, {S_DX0 + 3}, R_IMM(0)")
    e(f"    R4_S_ADD_CO_U32 {S_DS0 + 1}, {S_LDS_WS}, {S_T0}")
    e(f"    G1250_TENSOR_LOAD_TO_LDS {S_DS0}, {S_DS1}")
    e(f"    R4_S_ADD_CO_U32 {S_DS0 + 2}, {S_DS0 + 2}, {S_T1}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_DS0 + 3}, {S_DS0 + 3}, R_IMM(0)")
    e(f"    R4_S_CMP_LT_U32 {S_WAVE}, R_IMM(2)")
    e(f"    R4_S_CBRANCH_SCC0 .xs_skip_{tag}_{st}")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {st_off + OFF_XS}")
    e(f"    R4_V_ADD_NC_U32_E32 11, {S_T0}, 7")
    e(WAIT_VA_VDST0)
    e("    G1250_GLOBAL_LOAD_ASYNC_TO_LDS_B64 11, 8, S_NULL, 0")
    e("    G1250_S_WAIT_XCNT 0")  # vm_vsrc does not cover the translation of v[8:9] (tools/gluon2plasm/xcnt_fix.py)
    e(WAIT_VM_VSRC0)
    e(f"    G1250_V_ADD_NC_U64_E32 8, R_IMM({SBK}), 8")
    e(f".xs_skip_{tag}_{st}:")


def emit_ds_x_scales(kh, st):
    for i in range(MI):
        base_off = i * 16 * X_STR + kh * 128
        r = X_REG + 16 * i
        for h in range(4):
            e(f"    R4_DS_LOAD_B128 {r + 4 * h}, {V_X_ST[st]}, {base_off + h * 32}")
    for i in range(MI):
        e(f"    R4_DS_LOAD_B32 {XS_REG + i}, {V_XS_ST[st]}, {i * 16 * SBK + kh * 4}")
    for js in range(NJ // 2):
        e(f"    R4_DS_LOAD_B32 {WS_REG + js}, {V_WS_ST[st]}, {js * WS_STR + kh * 128}")


def emit_ds_w_all(kh, st):
    for j in range(NJ):
        base_off = j * PK_W + kh * 1024
        r = W_REG + 8 * j
        e(f"    R4_DS_LOAD_B128 {r}, {V_W_ST[st]}, {base_off}")
        e(f"    R4_DS_LOAD_B128 {r + 4}, {V_W_ST[st]}, {base_off + 512}")


def emit_wmma_ij(i, j, smods):
    r = acc_reg(i, j)
    rw = W_REG + 8 * j
    rx = X_REG + 16 * i
    rws = WS_REG + (j // 2)
    rxs = XS_REG + i
    sm_str = "|".join(smods) if smods else "0"
    e(
        f"    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 {r}, R_VSRC({rw}), R_VSRC({rx}), R_VSRC({r}), R_VSRC({rws}), R_VSRC({rxs}), WMMA_A_FMT(MATRIX_FMT_FP4), {sm_str}"
    )


def emit_kh0_wmmas(st):
    if PRIO:
        e("    dd 0xBFB50001 ; s_setprio 1")
    # i=0: j=0..7 with fine-grained s_wait_dscnt
    for j in range(NJ):
        e(f"    R4_S_WAIT_DSCNT {2 * (NJ - 1 - j)}")
        smods = []
        if j % 2 == 1:
            smods.append("WS_A_SCALE_ROW1")
        if j < NJ - 1:
            smods.append("WS_B_REUSE")
        else:
            smods.append("WS_A_REUSE")
        emit_wmma_ij(0, j, smods)
    # i=1: j=7..0. With OVLP, kh=1's W[j] is loaded over kh=0's two WMMAs after the one that reads it: a load that
    # returned before that WMMA has read W[j] would overwrite it (WAR hazard)
    for idx_j, j in enumerate(range(NJ - 1, -1, -1)):
        smods = []
        if j % 2 == 1:
            smods.append("WS_A_SCALE_ROW1")
        if idx_j < NJ - 1:
            smods.append("WS_B_REUSE")
        emit_wmma_ij(1, j, smods)
        if OVLP and idx_j >= 2:
            jp = j + 2
            base_off = jp * PK_W + 1024
            r = W_REG + 8 * jp
            e(f"    R4_DS_LOAD_B128 {r}, {V_W_ST[st]}, {base_off}")
            e(f"    R4_DS_LOAD_B128 {r + 4}, {V_W_ST[st]}, {base_off + 512}")
    if PRIO:
        e("    dd 0xBFB50000 ; s_setprio 0")
    if OVLP:
        # Finish remaining 2 W tiles (j=1, j=0) + X/XS/WS for kh=1
        for jp in (1, 0):
            base_off = jp * PK_W + 1024
            r = W_REG + 8 * jp
            e(f"    R4_DS_LOAD_B128 {r}, {V_W_ST[st]}, {base_off}")
            e(f"    R4_DS_LOAD_B128 {r + 4}, {V_W_ST[st]}, {base_off + 512}")


def emit_kh1_wmmas_and_barrier(st, tag):
    # With OVLP: W[7..0] are loaded first, then X (8) + XS (2) + WS (4) = 14 loads; wait for all of them before kh=1
    if OVLP:
        emit_ds_x_scales(1, st)
        e("    R4_S_WAIT_DSCNT 0")
    else:
        emit_ds_x_scales(1, st)
        emit_ds_w_all(1, st)

    if PRIO:
        e("    dd 0xBFB50001 ; s_setprio 1")
    # i=0: j=0..7
    for j in range(NJ):
        if not OVLP:
            e(f"    R4_S_WAIT_DSCNT {2 * (NJ - 1 - j)}")
        smods = []
        if j % 2 == 1:
            smods.append("WS_A_SCALE_ROW1")
        if j < NJ - 1:
            smods.append("WS_B_REUSE")
        else:
            smods.append("WS_A_REUSE")
        emit_wmma_ij(0, j, smods)
    # i=1: j=7..0 (with optional split barrier around last 6 WMMAs)
    if SPLITBAR:
        for idx_j, j in enumerate((7, 6)):
            smods = ["WS_B_REUSE"]
            if j % 2 == 1:
                smods.append("WS_A_SCALE_ROW1")
            emit_wmma_ij(1, j, smods)
        if PRIO:
            e("    dd 0xBFB50000 ; s_setprio 0")
        e(f"    R4_S_ADD_CO_U32 {S_KI}, {S_KI}, R_IMM(1)")
        e(f"    R4_S_CMP_LT_U32 {S_KI}, R_IMM({NK})")
        e(f"    R4_S_CBRANCH_SCC0 .tail_{tag}_{st}")
        e("    G1250_S_WAIT_TENSORCNT 0")
        e("    G1250_S_WAIT_ASYNCCNT 0")
        e("    G1250_S_BARRIER_SIGNAL R_NEG(1)")
        if PRIO:
            e("    dd 0xBFB50001 ; s_setprio 1")
        for idx_j, j in enumerate((5, 4, 3, 2, 1, 0)):
            smods = []
            if j % 2 == 1:
                smods.append("WS_A_SCALE_ROW1")
            if j > 0:
                smods.append("WS_B_REUSE")
            emit_wmma_ij(1, j, smods)
        if PRIO:
            e("    dd 0xBFB50000 ; s_setprio 0")
        e("    G1250_S_BARRIER_WAIT 0xffff")
    else:
        for idx_j, j in enumerate(range(NJ - 1, -1, -1)):
            smods = []
            if j % 2 == 1:
                smods.append("WS_A_SCALE_ROW1")
            if idx_j < NJ - 1:
                smods.append("WS_B_REUSE")
            emit_wmma_ij(1, j, smods)
        if PRIO:
            e("    dd 0xBFB50000 ; s_setprio 0")
        e(f"    R4_S_ADD_CO_U32 {S_KI}, {S_KI}, R_IMM(1)")
        e(f"    R4_S_CMP_LT_U32 {S_KI}, R_IMM({NK})")
        e("    R4_S_CBRANCH_SCC0 .epilogue")
        e("    G1250_S_WAIT_TENSORCNT 0")
        e("    G1250_S_WAIT_ASYNCCNT 0")
        e("    G1250_S_BARRIER_SIGNAL R_NEG(1)")
        e("    G1250_S_BARRIER_WAIT 0xffff")


e(f"; {NAME}.asm - 256-VGPR 3-WG/CU hand-written gfx1250 MoE A8W4 down-proj")
e("bits 64")
e('%include "gfx1250_ext.inc"')

vgpr_gran = (VGPRS // 16) - 1
rsrc1 = 0xC00F0000 | vgpr_gran
e(f"    G1250_KERNEL_DESC_FULL {LDS}, 0, 88, 0x{rsrc1:08x}, 0x00000384, 0x00000520, 0x0408, 0x0000")
e("    G1250_S_SETREG_IMM32_B32 HWREG(26, 0, 2), 0x2")
e("    G1250_S_SETREG_IMM32_B32 HWREG(26, 2, 1), 0x1")

e("    R4_S_MOV_B32 2, S_TTMP9")
e(f"    R4_S_LOAD_B64  {S_Y},     0, 0")
e(f"    R4_S_LOAD_B256 {S_X},     0, 8")
e(f"    R4_S_LOAD_B64  {S_TILEE}, 0, 40")
e(f"    R4_S_LOAD_B128 {S_META},  0, 56")
e("    R4_S_WAIT_KMCNT 0")

e(f"    R4_S_LOAD_B32 {S_T0}, {S_META}, 0")
e("    R4_S_WAIT_KMCNT 0")
e(f"    R4_S_LSHR_B32 {S_TILE}, 2, R_IMM(5)")
e(f"    R4_S_AND_B32  {S_PIDN}, 2, R_IMM(31)")
e(f"    R4_S_CMP_LT_U32 {S_TILE}, {S_T0}")
e("    R4_S_CBRANCH_SCC1 .active_tile")
e("    R4_S_ENDPGM")
e(".active_tile:")

e(f"    R4_S_LSHL_B32 {S_T0}, {S_TILE}, R_IMM(2)")
e(f"    R4_S_ADD_CO_U32 {S_T2}, {S_TILEE}, {S_T0}")
e(f"    R4_S_ADD_CO_CI_U32 {S_T3}, {S_TILEE + 1}, R_IMM(0)")
e(f"    R4_S_LOAD_B32 {S_EXPT}, {S_T2}, 0")
e("    R4_S_WAIT_KMCNT 0")

e(f"    G1250_S_BFE_U32 {S_WAVE}, S_TTMP(8), S_LIT32, 0x50019")
e(f"    R4_S_LSHR_B32 {S_WM}, {S_WAVE}, R_IMM(1)")
e(f"    R4_S_AND_B32  {S_WN}, {S_WAVE}, R_IMM(1)")
e("    R4_V_AND_B32_E32 1, R_IMM(15), 0")
e("    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0")
e("    R4_V_AND_B32_E32 2, R_IMM(1), 2")
e("    R4_V_AND_B32_E32 0, R_IMM(31), 0")

e(f"    R4_S_MOV_B32_LIT {S_T0}, {(N_DIM * K_DIM) // 2}")
e(f"    G1250_S_MUL_HI_U32 {S_T1}, {S_EXPT}, {S_T0}")
e(f"    R4_S_MUL_I32       {S_T2}, {S_EXPT}, {S_T0}")
e(f"    R4_S_ADD_CO_U32    {S_W},     {S_W},     {S_T2}")
e(f"    R4_S_ADD_CO_CI_U32 {S_W + 1}, {S_W + 1}, {S_T1}")

e(f"    R4_S_MOV_B32_LIT {S_T0}, {(N_DIM * K_DIM) // 32}")
e(f"    G1250_S_MUL_HI_U32 {S_T1}, {S_EXPT}, {S_T0}")
e(f"    R4_S_MUL_I32       {S_T2}, {S_EXPT}, {S_T0}")
e(f"    R4_S_ADD_CO_U32    {S_WS},     {S_WS},     {S_T2}")
e(f"    R4_S_ADD_CO_CI_U32 {S_WS + 1}, {S_WS + 1}, {S_T1}")

W_ROWS_W, X_ROWS_W, WS_ROWS_W = PN_W // 4, BM // 4, PN_S // 4
e(f"    R4_S_MOV_B32_LIT {S_T0}, {PN_W * K_DIM * 8}")
e(f"    R4_S_MUL_I32 {S_T1}, {S_PIDN}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {W_ROWS_W * K_DIM * 8}")
e(f"    R4_S_MUL_I32 {S_T2}, {S_WAVE}, {S_T0}")
e(f"    R4_S_ADD_CO_U32 {S_T1}, {S_T1}, {S_T2}")
e(f"    R4_S_ADD_CO_U32    {S_DW0 + 2}, {S_W},     {S_T1}")
e(f"    R4_S_ADD_CO_CI_U32 {S_DW0 + 3}, {S_W + 1}, R_IMM(0)")
e(f"    R4_S_MOV_B32 {S_DW0}, R_IMM(1)")
e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x01FFFFFF")
e(f"    R4_S_AND_B32 {S_DW0 + 3}, {S_DW0 + 3}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x80000000")
e(f"    R4_S_OR_B32  {S_DW0 + 3}, {S_DW0 + 3}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_DW1},     0x{TDM_DW0_NOPAD:08x}")
e(f"    R4_S_MOV_B32_LIT {S_DW1 + 1}, {(K_DIM * 8) << 16}")
e(f"    R4_S_MOV_B32_LIT {S_DW1 + 2}, {W_ROWS_W << 16}")
e(f"    R4_S_MOV_B32_LIT {S_DW1 + 3}, {PK_W << 16}")
e(f"    R4_S_MOV_B32_LIT {S_DW1 + 4}, {W_ROWS_W}")
e(f"    R4_S_MOV_B32_LIT {S_DW1 + 5}, {K_DIM * 8}")
e(f"    R4_S_MOV_B32     {S_DW1 + 6}, R_IMM(0)")
e(f"    R4_S_MOV_B32     {S_DW1 + 7}, R_IMM(0)")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {W_ROWS_W * PK_W}")
e(f"    R4_S_MUL_I32 {S_LDS_W}, {S_WAVE}, {S_T0}")

e(f"    R4_S_MOV_B32_LIT {S_T0}, {BM * K_DIM}")
e(f"    R4_S_MUL_I32 {S_T1}, {S_TILE}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {X_ROWS_W * K_DIM}")
e(f"    R4_S_MUL_I32 {S_T2}, {S_WAVE}, {S_T0}")
e(f"    R4_S_ADD_CO_U32 {S_T1}, {S_T1}, {S_T2}")
e(f"    R4_S_ADD_CO_U32    {S_DX0 + 2}, {S_X},     {S_T1}")
e(f"    R4_S_ADD_CO_CI_U32 {S_DX0 + 3}, {S_X + 1}, R_IMM(0)")
e(f"    R4_S_MOV_B32 {S_DX0}, R_IMM(1)")
e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x01FFFFFF")
e(f"    R4_S_AND_B32 {S_DX0 + 3}, {S_DX0 + 3}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x80000000")
e(f"    R4_S_OR_B32  {S_DX0 + 3}, {S_DX0 + 3}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_DX1},     0x{TDM_DW0_PAD256:08x}")
e(f"    R4_S_MOV_B32_LIT {S_DX1 + 1}, {K_DIM << 16}")
e(f"    R4_S_MOV_B32_LIT {S_DX1 + 2}, {X_ROWS_W << 16}")
e(f"    R4_S_MOV_B32_LIT {S_DX1 + 3}, {BK << 16}")
e(f"    R4_S_MOV_B32_LIT {S_DX1 + 4}, {X_ROWS_W}")
e(f"    R4_S_MOV_B32_LIT {S_DX1 + 5}, {K_DIM}")
e(f"    R4_S_MOV_B32     {S_DX1 + 6}, R_IMM(0)")
e(f"    R4_S_MOV_B32     {S_DX1 + 7}, R_IMM(0)")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {X_ROWS_W * X_STR}")
e(f"    R4_S_MUL_I32 {S_T1}, {S_WAVE}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {OFF_X}")
e(f"    R4_S_ADD_CO_U32 {S_LDS_X}, {S_T0}, {S_T1}")

e(f"    R4_S_MOV_B32_LIT {S_T0}, {PN_S * K_DIM}")
e(f"    R4_S_MUL_I32 {S_T1}, {S_PIDN}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {WS_ROWS_W * K_DIM}")
e(f"    R4_S_MUL_I32 {S_T2}, {S_WAVE}, {S_T0}")
e(f"    R4_S_ADD_CO_U32 {S_T1}, {S_T1}, {S_T2}")
e(f"    R4_S_ADD_CO_U32    {S_DS0 + 2}, {S_WS},     {S_T1}")
e(f"    R4_S_ADD_CO_CI_U32 {S_DS0 + 3}, {S_WS + 1}, R_IMM(0)")
e(f"    R4_S_MOV_B32 {S_DS0}, R_IMM(1)")
e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x01FFFFFF")
e(f"    R4_S_AND_B32 {S_DS0 + 3}, {S_DS0 + 3}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x80000000")
e(f"    R4_S_OR_B32  {S_DS0 + 3}, {S_DS0 + 3}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_DS1},     0x{TDM_DW0_PAD256:08x}")
e(f"    R4_S_MOV_B32_LIT {S_DS1 + 1}, {K_DIM << 16}")
e(f"    R4_S_MOV_B32_LIT {S_DS1 + 2}, {WS_ROWS_W << 16}")
e(f"    R4_S_MOV_B32_LIT {S_DS1 + 3}, {BK << 16}")
e(f"    R4_S_MOV_B32_LIT {S_DS1 + 4}, {WS_ROWS_W}")
e(f"    R4_S_MOV_B32_LIT {S_DS1 + 5}, {K_DIM}")
e(f"    R4_S_MOV_B32     {S_DS1 + 6}, R_IMM(0)")
e(f"    R4_S_MOV_B32     {S_DS1 + 7}, R_IMM(0)")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {WS_ROWS_W * WS_STR}")
e(f"    R4_S_MUL_I32 {S_T1}, {S_WAVE}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {OFF_WS}")
e(f"    R4_S_ADD_CO_U32 {S_LDS_WS}, {S_T0}, {S_T1}")

e(f"    R4_S_MOV_B32_LIT {S_T0}, {BM * (K_DIM // 32)}")
e(f"    R4_S_MUL_I32 {S_T1}, {S_TILE}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {32 * (K_DIM // 32)}")
e(f"    R4_S_MUL_I32 {S_T2}, {S_WAVE}, {S_T0}")
e(f"    R4_S_ADD_CO_U32 {S_T1}, {S_T1}, {S_T2}")
e(f"    R4_S_ADD_CO_U32    {S_T2}, {S_XS},     {S_T1}")
e(f"    R4_S_ADD_CO_CI_U32 {S_T3}, {S_XS + 1}, R_IMM(0)")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {K_DIM // 32}")
e(f"    R4_V_MUL_LO_U32 12, R_VSRC(0), {S_T0}")
e("    R4_V_MOV_B32_E32 13, R_IMM(0)")
e(f"    R4_V_MOV_B32_E32 8, {S_T2}")
e(f"    R4_V_MOV_B32_E32 9, {S_T3}")
e("    G1250_V_ADD_NC_U64_E32 8, R_VSRC(8), 12")
e(f"    R4_S_LSHL_B32 {S_T0}, {S_WAVE}, R_IMM(8)")
e("    R4_V_LSHLREV_B32_E32 7, R_IMM(3), 0")
e(f"    R4_V_ADD_NC_U32_E32 7, {S_T0}, 7")

e(f"    R4_S_MOV_B32_LIT {S_T0}, {NJ * PK_W}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_WN}, {S_T0}")
e("    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0")
e(f"    R4_V_ADD_NC_U32_E32 3, {S_T0}, 3")

e(f"    R4_S_MOV_B32_LIT {S_T0}, {WR_M * X_STR}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_WM}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T1}, {X_STR}")
e(f"    R4_V_MUL_LO_U32 4, R_VSRC(1), {S_T1}")
e("    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 2")
e("    R4_V_ADD_NC_U32_E32 4, R_VSRC(4), 11")
e(f"    R4_V_ADD_NC_U32_E32 4, {S_T0}, 4")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {OFF_X}")
e(f"    R4_V_ADD_NC_U32_E32 4, {S_T0}, 4")

e(f"    R4_S_MOV_B32_LIT {S_T0}, {(NJ // 2) * WS_STR}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_WN}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T1}, {OFF_WS}")
e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, {S_T1}")
e("    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 0")
e(f"    R4_V_ADD_NC_U32_E32 5, {S_T0}, 5")

e(f"    R4_S_MOV_B32_LIT {S_T0}, {WR_M * SBK}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_WM}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T1}, {OFF_XS}")
e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, {S_T1}")
e("    R4_V_LSHLREV_B32_E32 6, R_IMM(3), 1")
e(f"    R4_V_ADD_NC_U32_E32 6, {S_T0}, 6")

for st in range(2):
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {st * STAGE}")
    e(f"    R4_V_ADD_NC_U32_E32 {V_W_ST[st]},  {S_T0}, 3")
    e(f"    R4_V_ADD_NC_U32_E32 {V_X_ST[st]},  {S_T0}, 4")
    e(f"    R4_V_ADD_NC_U32_E32 {V_WS_ST[st]}, {S_T0}, 5")
    e(f"    R4_V_ADD_NC_U32_E32 {V_XS_ST[st]}, {S_T0}, 6")

for r in range(ACC, ACC + 128):
    e(f"    R4_V_MOV_B32_E32 {r}, R_IMM(0)")

emit_tdm_stage(0, "pro")
e(WAIT_VA_VDST0)
e("    G1250_S_WAIT_TENSORCNT 0")
e("    G1250_S_WAIT_ASYNCCNT 0")
e("    G1250_S_BARRIER_SIGNAL R_NEG(1)")
e("    G1250_S_BARRIER_WAIT 0xffff")
e(f"    R4_S_MOV_B32 {S_KI}, R_IMM(0)")

for st in range(2):
    nx = 1 - st
    e(f".k{st}:")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM(1)")
    e(f"    R4_S_CMP_LT_U32 {S_T0}, R_IMM({NK})")
    e(f"    R4_S_CBRANCH_SCC0 .notdm_{st}")
    emit_tdm_stage(nx, f"lp{st}")
    e(f".notdm_{st}:")
    emit_ds_x_scales(0, st)
    emit_ds_w_all(0, st)
    emit_kh0_wmmas(st)
    emit_kh1_wmmas_and_barrier(st, "lp")
e("    R4_S_BRANCH .k0")

if SPLITBAR:
    for st in range(2):
        e(f".tail_lp_{st}:")
        for j in (5, 4, 3, 2, 1, 0):
            smods = []
            if j % 2 == 1:
                smods.append("WS_A_SCALE_ROW1")
            if j > 0:
                smods.append("WS_B_REUSE")
            emit_wmma_ij(1, j, smods)
        e("    R4_S_BRANCH .epilogue")

e(".epilogue:")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {BM}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_TILE}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T1}, {WR_M}")
e(f"    R4_S_MUL_I32 {S_T1}, {S_WM}, {S_T1}")
e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, {S_T1}")
e(f"    R4_S_MOV_B32_LIT {S_T1}, {N_DIM * 2}")
e(f"    G1250_S_MUL_HI_U32 {S_T2}, {S_T0}, {S_T1}")
e(f"    R4_S_MUL_I32       {S_T3}, {S_T0}, {S_T1}")
e(f"    R4_S_ADD_CO_U32    {S_Y},     {S_Y},     {S_T3}")
e(f"    R4_S_ADD_CO_CI_U32 {S_Y + 1}, {S_Y + 1}, {S_T2}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {BN * 2}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_PIDN}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T1}, {WR_N * 2}")
e(f"    R4_S_MUL_I32 {S_T1}, {S_WN}, {S_T1}")
e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, {S_T1}")
e(f"    R4_S_ADD_CO_U32    {S_Y},     {S_Y},     {S_T0}")
e(f"    R4_S_ADD_CO_CI_U32 {S_Y + 1}, {S_Y + 1}, R_IMM(0)")

e(f"    R4_S_MOV_B32_LIT {S_T0}, {N_DIM * 2}")
e(f"    R4_V_MUL_LO_U32 10, R_VSRC(1), {S_T0}")
e("    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 2")
e("    R4_V_ADD_NC_U32_E32 10, R_VSRC(10), 11")
e(WAIT_VA_VDST0)

for i in range(MI):
    if i > 0:
        e(f"    R4_S_MOV_B32_LIT {S_T0}, {16 * N_DIM * 2}")
        e(f"    R4_S_ADD_CO_U32    {S_Y},     {S_Y},     {S_T0}")
        e(f"    R4_S_ADD_CO_CI_U32 {S_Y + 1}, {S_Y + 1}, R_IMM(0)")
    for j in range(NJ):
        r = acc_reg(i, j)
        dst = 16 + (j & 1) * 4
        if j >= 2:
            e(WAIT_VM_VSRC0)
        e(f"    G1250_V_CVT_PK_BF16_F32 {dst + 0}, R_VSRC({r + 0}), R_VSRC({r + 1})")
        e(f"    G1250_V_CVT_PK_BF16_F32 {dst + 1}, R_VSRC({r + 2}), R_VSRC({r + 3})")
        e(f"    G1250_V_CVT_PK_BF16_F32 {dst + 2}, R_VSRC({r + 4}), R_VSRC({r + 5})")
        e(f"    G1250_V_CVT_PK_BF16_F32 {dst + 3}, R_VSRC({r + 6}), R_VSRC({r + 7})")
        e(WAIT_VA_VDST0)
        e(f"    G1250_GLOBAL_STORE_B128 10, {dst}, {S_Y}, {j * 32}")
    e(WAIT_VM_VSRC0)

e("    R4_S_WAIT_STORECNT 0")
e("    R4_S_ENDPGM")
e("    times 4096 dd 0xBF800000")

OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / f"{NAME}.asm").write_text("\n".join(out) + "\n")
(OUT_DIR / f"{NAME}.inc").write_text(
    f"%define {NAME.upper()}_BLOCK_X 128\n%define {NAME.upper()}_LDS {LDS}\n%define {NAME.upper()}_KARG_SIZE 88\n%define {NAME.upper()}_VGPRS {VGPRS}\n"
)
print(f"Generated {NAME}: 256 VGPRs, LDS={LDS}, splitbar={SPLITBAR}, ovlp={OVLP}, prio={PRIO}")
