#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gen_moe_up_v3_3wg.py: 256-VGPR, 3-WG/CU (12 waves/CU) hand-written gfx1250 MoE A8W4 up-proj

Shape: N=4096, K=8192, GATHER=True, RELU2_MX_OUT=True, BM=64, BN=256, BK=256, NST=2, NW=4.
Key upgrades over cld's Gluon kernel (362 VGPRs, 2 WGs/CU, 4-barrier LDS epilogue):
  1. 256 VGPRs, ZERO s_set_vgpr_msb, 105,696 B LDS -> 3 WGs/CU (12 waves/CU = +50% occupancy!).
  2. All 16 gather row indices cached in SGPRs s[80:95] -> ZERO v_readfirstlane in the K-loop!
  3. Compact ninner grid (pid_n = pid & 15, tile = pid >> 4) -> 100% L2 X hit + MALL W hit.
  4. In-register ZERO-LDS, ZERO-BARRIER ReLU^2 + MXFP8 + E8M0 epilogue using v_permlanex16_b32
     and v_cvt_scalef32_pk8_fp8_f32!
  5. Optional --splitbar, --ovlp, --prio (0xBFB50001 / 0xBFB50000).
"""

import sys
from pathlib import Path

OUT_DIR = Path(sys.argv[1])
NAME = sys.argv[2]
SPLITBAR = "--splitbar" in sys.argv
OVLP = "--ovlp" in sys.argv
PRIO = "--prio" in sys.argv
TINNER = "--tinner" in sys.argv

BM, BN, BK, NST = 64, 256, 256, 2
N_DIM, K_DIM = 4096, 8192

WR_M, WR_N = BM // 2, BN // 2  # 32, 128
MI, NJ, NK = WR_M // 16, WR_N // 16, K_DIM // BK  # 2, 8, 32

PN_W, PK_W = BN // 16, (BK // 2) * 16  # 16, 2048
W_BYTES = PN_W * PK_W  # 32768
X_STR, X_BYTES = BK + 16, BM * (BK + 16)  # 272, 17408
PN_S, WS_STR = BN // 32, BK + 16  # 8, 272
WS_BYTES = PN_S * WS_STR  # 2176
SBK, XS_BYTES = BK // 32, BM * (BK // 32)  # 8, 512

OFF_W = 0
OFF_X = OFF_W + W_BYTES  # 32768
OFF_WS = OFF_X + X_BYTES  # 50176
OFF_XS = OFF_WS + WS_BYTES - 16  # 52336
STAGE = OFF_XS + XS_BYTES  # 52848
LDS = NST * STAGE  # 105696 B (exact 3 WGs/CU)

TDM_DW0_NOPAD = 0x00000000
TDM_DW0_PAD256 = 0x07500000

# VGPR map (256 VGPRs, no MSB switches)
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

# SGPR map (96 SGPRs)
S_Y, S_YS, S_X, S_XS = 4, 6, 8, 10
S_W, S_WS, S_TILEE, S_TT = 12, 14, 16, 18
S_META, S_MAXT, S_NX = 20, 22, 23
S_WAVE, S_WM, S_WN = 24, 25, 26
S_TILE, S_PIDN, S_EXPT, S_KI = 27, 28, 29, 30
S_DW0, S_DW1 = 32, 36
S_DX0, S_DX1 = 44, 48
S_DS0, S_DS1 = 56, 60
S_LDS_W, S_LDS_X0, S_LDS_X1, S_LDS_WS = 68, 69, 70, 71
S_T0, S_T1, S_T2, S_T3 = 72, 73, 74, 75
S_X16_LO, S_X16_HI = 76, 77
S_IDX = 80  # s[80:95] = 16 gather row indices for this wave

out = []


def e(s=""):
    out.append(s)


def acc_reg(i, j):
    return ACC + 8 * (i * NJ + j)


WAIT_VA_VDST0 = "    G1250_S_WAIT_ALU 0x0f9f"
WAIT_VM_VSRC0 = "    G1250_S_WAIT_ALU 0xff83"


def emit_pk_mul(vdst, v0, v1):
    e(f"    dd 0x{0xCC284000 | vdst:08x}, 0x{0x1A000000 | (256 + v0) | ((256 + v1) << 9):08x}")


def emit_pk_bcast_mul(vdst, vscalar, vvec):
    e(f"    dd 0x{0xCC284000 | vdst:08x}, 0x{0x12000000 | (256 + vscalar) | ((256 + vvec) << 9):08x}")


def emit_max3(vdst, v0, v1, v2):
    e(f"    dd 0x{0xD62A0000 | vdst:08x}, 0x{(256 + v0) | ((256 + v1) << 9) | ((256 + v2) << 18):08x}")


def emit_max_num(vdst, v0, v1):
    e(f"    dd 0x{0x2C000000 | (vdst << 17) | (v1 << 9) | (256 + v0):08x}")


def emit_x16(vdst, vsrc):
    e(f"    dd 0x{0xD65C0000 | vdst:08x}, 0x{(256 + vsrc) | (S_X16_LO << 9) | (S_X16_HI << 18):08x}")


def emit_tdm_stage(st, tag):
    st_off = st * STAGE
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {st_off}")
    # 1. W TDM
    e(f"    R4_S_ADD_CO_U32 {S_DW0 + 1}, {S_LDS_W}, {S_T0}")
    e(f"    G1250_TENSOR_LOAD_TO_LDS {S_DW0}, {S_DW1}")
    e(f"    R4_S_MOV_B32_LIT {S_T1}, {PK_W}")
    e(f"    R4_S_ADD_CO_U32 {S_DW0 + 2}, {S_DW0 + 2}, {S_T1}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_DW0 + 3}, {S_DW0 + 3}, R_IMM(0)")
    # 2. X Gather TDM (2 calls x 8 rows = 16 rows/wave using s[80:95])
    e(f"    R4_S_ADD_CO_U32 {S_DX0 + 1}, {S_LDS_X0}, {S_T0}")
    e(f"    G1250_TENSOR_LOAD_TO_LDS_D4 {S_DX0}, {S_DX1}, {S_IDX}, {S_IDX + 4}")
    e(f"    R4_S_ADD_CO_U32 {S_DX0 + 1}, {S_LDS_X1}, {S_T0}")
    e(f"    G1250_TENSOR_LOAD_TO_LDS_D4 {S_DX0}, {S_DX1}, {S_IDX + 8}, {S_IDX + 12}")
    e(f"    R4_S_MOV_B32_LIT {S_T1}, {BK}")
    e(f"    R4_S_ADD_CO_U32 {S_DX0 + 2}, {S_DX0 + 2}, {S_T1}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_DX0 + 3}, {S_DX0 + 3}, R_IMM(0)")
    # 3. WS TDM
    e(f"    R4_S_ADD_CO_U32 {S_DS0 + 1}, {S_LDS_WS}, {S_T0}")
    e(f"    G1250_TENSOR_LOAD_TO_LDS {S_DS0}, {S_DS1}")
    e(f"    R4_S_ADD_CO_U32 {S_DS0 + 2}, {S_DS0 + 2}, {S_T1}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_DS0 + 3}, {S_DS0 + 3}, R_IMM(0)")
    # 4. XS Gather async_to_lds_b64 (waves 0 & 1 load 32 rows each)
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
        for jp in (1, 0):
            base_off = jp * PK_W + 1024
            r = W_REG + 8 * jp
            e(f"    R4_DS_LOAD_B128 {r}, {V_W_ST[st]}, {base_off}")
            e(f"    R4_DS_LOAD_B128 {r + 4}, {V_W_ST[st]}, {base_off + 512}")


def emit_kh1_wmmas_and_barrier(st, tag):
    if OVLP:
        emit_ds_x_scales(1, st)
        e("    R4_S_WAIT_DSCNT 0")
    else:
        emit_ds_x_scales(1, st)
        emit_ds_w_all(1, st)

    if PRIO:
        e("    dd 0xBFB50001 ; s_setprio 1")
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
    if SPLITBAR:
        for j in (7, 6):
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
        for j in (5, 4, 3, 2, 1, 0):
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


# ---- Emit Kernel ----
e(f"; {NAME}.asm - 256-VGPR 3-WG/CU hand-written gfx1250 MoE A8W4 up-proj (GATHER + RELU2_MX_OUT)")
e("bits 64")
e('%include "gfx1250_ext.inc"')

vgpr_gran = (VGPRS // 16) - 1
rsrc1 = 0xC00F0000 | vgpr_gran
e(f"    G1250_KERNEL_DESC_FULL {LDS}, 0, 96, 0x{rsrc1:08x}, 0x00000384, 0x00000520, 0x0408, 0x0000")
e("    G1250_S_SETREG_IMM32_B32 HWREG(26, 0, 2), 0x2")
e("    G1250_S_SETREG_IMM32_B32 HWREG(26, 2, 1), 0x1")

# Load kernargs (96 bytes: +0..+79)
e("    R4_S_MOV_B32 2, S_TTMP9")
e(f"    R4_S_LOAD_B256 {S_Y},    0, 0")
e(f"    R4_S_LOAD_B256 {S_W},    0, 32")
e(f"    R4_S_LOAD_B128 {S_META}, 0, 64")
e("    R4_S_WAIT_KMCNT 0")

# Grid mapping: compact ninner (pid_n=pid&15, tile=pid>>4) OR active-compact tinner (tile=pid%active_tiles, pid_n=pid//active_tiles)
e(f"    R4_S_LOAD_B32 {S_T0}, {S_META}, 0")
e("    R4_S_WAIT_KMCNT 0")
if TINNER:
    # Active-compact tinner: if pid >= active_tiles * 16 -> exit; else pid_n = pid // active_tiles, tile = pid % active_tiles
    e(f"    R4_S_LSHL_B32 {S_T1}, {S_T0}, R_IMM(4)")
    e(f"    R4_S_CMP_LT_U32 2, {S_T1}")
    e("    R4_S_CBRANCH_SCC1 .active_tile_div")
    e("    R4_S_ENDPGM")
    e(".active_tile_div:")
    # Fast 4-bit restoring division (since pid_n is strictly in 0..15)
    e(f"    R4_S_MOV_B32 {S_PIDN}, R_IMM(0)")
    e(f"    R4_S_MOV_B32 {S_TILE}, 2")
    for bit in (3, 2, 1, 0):
        e(f"    R4_S_LSHL_B32 {S_T1}, {S_T0}, R_IMM({bit})")
        e(f"    R4_S_CMP_GE_U32 {S_TILE}, {S_T1}")
        e(f"    R4_S_CBRANCH_SCC0 .div_b{bit}_skip")
        e(f"    R4_S_SUB_CO_U32 {S_TILE}, {S_TILE}, {S_T1}")
        e(f"    R4_S_OR_B32 {S_PIDN}, {S_PIDN}, R_IMM({1 << bit})")
        e(f".div_b{bit}_skip:")
    e(".active_tile:")
else:
    e(f"    R4_S_LSHR_B32 {S_TILE}, 2, R_IMM(4)")
    e(f"    R4_S_AND_B32  {S_PIDN}, 2, R_IMM(15)")
    e(f"    R4_S_CMP_LT_U32 {S_TILE}, {S_T0}")
    e("    R4_S_CBRANCH_SCC1 .active_tile")
    e("    R4_S_ENDPGM")
    e(".active_tile:")

# Load expert id
e(f"    R4_S_LSHL_B32 {S_T0}, {S_TILE}, R_IMM(2)")
e(f"    R4_S_ADD_CO_U32 {S_T2}, {S_TILEE}, {S_T0}")
e(f"    R4_S_ADD_CO_CI_U32 {S_T3}, {S_TILEE + 1}, R_IMM(0)")
e(f"    R4_S_LOAD_B32 {S_EXPT}, {S_T2}, 0")
e("    R4_S_WAIT_KMCNT 0")

# Wave & lane IDs
e(f"    G1250_S_BFE_U32 {S_WAVE}, S_TTMP(8), S_LIT32, 0x50019")
e(f"    R4_S_LSHR_B32 {S_WM}, {S_WAVE}, R_IMM(1)")
e(f"    R4_S_AND_B32  {S_WN}, {S_WAVE}, R_IMM(1)")
e("    R4_V_AND_B32_E32 1, R_IMM(15), 0")
e("    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0")
e("    R4_V_AND_B32_E32 2, R_IMM(1), 2")
e("    R4_V_AND_B32_E32 0, R_IMM(31), 0")

# Load this wave's 16 gather row indices from TileTok[tile*64 + wave*16 .. +15] into s[80:95]
e(f"    R4_S_LSHL_B32 {S_T0}, {S_TILE}, R_IMM(8)")  # tile * 64 * 4 = tile * 256
e(f"    R4_S_LSHL_B32 {S_T1}, {S_WAVE}, R_IMM(6)")  # wave * 16 * 4 = wave * 64
e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, {S_T1}")
e(f"    R4_S_ADD_CO_U32    {S_T2}, {S_TT},     {S_T0}")
e(f"    R4_S_ADD_CO_CI_U32 {S_T3}, {S_TT + 1}, R_IMM(0)")
e(f"    R4_S_LOAD_B256 {S_IDX},     {S_T2}, 0")
e(f"    R4_S_LOAD_B256 {S_IDX + 8}, {S_T2}, 32")
e("    R4_S_WAIT_KMCNT 0")
# Clamp negative row indices to n_x_rows: outside the descriptor's range, read as 0.0
for k in range(16):
    e(f"    G1250_S_CMP_LT_I32 {S_IDX + k}, R_IMM(0)")
    e(f"    G1250_S_CSELECT_B32 {S_IDX + k}, {S_NX}, {S_IDX + k}")

# Expert W & WS pointers: W_stride = (N*K)/2 = 16MB, WS_stride = (N*K)/32 = 1MB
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

W_ROWS_W, WS_ROWS_W = PN_W // 4, PN_S // 4
# W TDM descriptor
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
e(f"    R4_S_MOV_B32_LIT {S_DW1 + 1}, {((K_DIM * 8) << 16) & 0xFFFFFFFF}")
e(f"    R4_S_MOV_B32_LIT {S_DW1 + 2}, {(W_ROWS_W << 16) | ((K_DIM * 8) >> 16)}")
e(f"    R4_S_MOV_B32_LIT {S_DW1 + 3}, {PK_W << 16}")
e(f"    R4_S_MOV_B32_LIT {S_DW1 + 4}, {W_ROWS_W}")
e(f"    R4_S_MOV_B32_LIT {S_DW1 + 5}, {K_DIM * 8}")
e(f"    R4_S_MOV_B32     {S_DW1 + 6}, R_IMM(0)")
e(f"    R4_S_MOV_B32     {S_DW1 + 7}, R_IMM(0)")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {W_ROWS_W * PK_W}")
e(f"    R4_S_MUL_I32 {S_LDS_W}, {S_WAVE}, {S_T0}")

# X Gather TDM descriptor (0xC0000001, 8 rows per call, 2 calls/wave)
e(f"    R4_S_MOV_B32_LIT {S_DX0},     0xC0000001")
e(f"    R4_S_MOV_B32     {S_DX0 + 2}, {S_X}")
e(f"    R4_S_MOV_B32     {S_DX0 + 3}, {S_X + 1}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x01FFFFFF")
e(f"    R4_S_AND_B32 {S_DX0 + 3}, {S_DX0 + 3}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x80000000")
e(f"    R4_S_OR_B32  {S_DX0 + 3}, {S_DX0 + 3}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_DX1},     0x{TDM_DW0_PAD256:08x}")
e(f"    R4_S_MOV_B32_LIT {S_DX1 + 1}, {K_DIM << 16}")
e(f"    R4_S_LSHL_B32    {S_DX1 + 2}, {S_NX}, R_IMM(16)")
e(f"    R4_S_LSHR_B32    {S_T0},      {S_NX}, R_IMM(16)")
e(f"    R4_S_MOV_B32_LIT {S_T1},      {BK << 16}")
e(f"    R4_S_OR_B32      {S_DX1 + 3}, {S_T0}, {S_T1}")
e(f"    R4_S_MOV_B32     {S_DX1 + 4}, R_IMM(8)")
e(f"    R4_S_MOV_B32_LIT {S_DX1 + 5}, {K_DIM}")
e(f"    R4_S_MOV_B32     {S_DX1 + 6}, R_IMM(0)")
e(f"    R4_S_MOV_B32     {S_DX1 + 7}, R_IMM(0)")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {16 * X_STR}")
e(f"    R4_S_MUL_I32     {S_T1}, {S_WAVE}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {OFF_X}")
e(f"    R4_S_ADD_CO_U32  {S_LDS_X0}, {S_T0}, {S_T1}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {8 * X_STR}")
e(f"    R4_S_ADD_CO_U32  {S_LDS_X1}, {S_LDS_X0}, {S_T0}")

# WS TDM descriptor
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

# XS gather pointer (v[8:9]) for waves 0 & 1: each lane loads TileTok[tile*64 + wave*32 + lane]
e(f"    R4_S_CMP_LT_U32 {S_WAVE}, R_IMM(2)")
e("    R4_S_CBRANCH_SCC0 .xs_init_done")
e(f"    R4_S_LSHL_B32 {S_T0}, {S_TILE}, R_IMM(8)")  # tile * 64 * 4
e(f"    R4_S_LSHL_B32 {S_T1}, {S_WAVE}, R_IMM(7)")  # wave * 32 * 4
e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, {S_T1}")
e(f"    R4_S_ADD_CO_U32    {S_T2}, {S_TT},     {S_T0}")
e(f"    R4_S_ADD_CO_CI_U32 {S_T3}, {S_TT + 1}, R_IMM(0)")
e("    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 0")
e("    R4_V_MOV_B32_E32 13, R_IMM(0)")
e(f"    R4_V_MOV_B32_E32 14, {S_T2}")
e(f"    R4_V_MOV_B32_E32 15, {S_T3}")
e("    G1250_V_ADD_NC_U64_E32 14, R_VSRC(14), 12")
e(WAIT_VA_VDST0)
e("    G1250_GLOBAL_LOAD_B32 10, 14, S_NULL, 0")
e("    R4_S_WAIT_LOADCNT 0")
e("    G1250_V_MAX_I32_E32 10, R_IMM(0), 10")  # clamp -1 -> 0 (in-bounds; X is 0)
e("    R4_V_LSHLREV_B32_E32 12, R_IMM(8), 10")  # tok * (K/32 = 256)
e("    R4_V_LSHRREV_B32_E32 13, R_IMM(24), 10")
e(f"    R4_V_MOV_B32_E32 8, {S_XS}")
e(f"    R4_V_MOV_B32_E32 9, {S_XS + 1}")
e("    G1250_V_ADD_NC_U64_E32 8, R_VSRC(8), 12")
e(f"    R4_S_LSHL_B32 {S_T0}, {S_WAVE}, R_IMM(8)")
e("    R4_V_LSHLREV_B32_E32 7, R_IMM(3), 0")
e(f"    R4_V_ADD_NC_U32_E32 7, {S_T0}, 7")
e(".xs_init_done:")

# LDS read addresses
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

# Prologue TDM stage 0
emit_tdm_stage(0, "pro")
e(WAIT_VA_VDST0)
e("    G1250_S_WAIT_TENSORCNT 0")
e("    G1250_S_WAIT_ASYNCCNT 0")
e("    G1250_S_BARRIER_SIGNAL R_NEG(1)")
e("    G1250_S_BARRIER_WAIT 0xffff")
e(f"    R4_S_MOV_B32 {S_KI}, R_IMM(0)")

# Main K-loop (NK = 32 iterations)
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

# ---- In-register ReLU^2 + MXFP8 + E8M0 epilogue (no LDS, no barrier) ----
e(".epilogue:")
e(WAIT_VA_VDST0)
e(f"    R4_S_MOV_B32_LIT {S_X16_LO}, 0x76543210")
e(f"    R4_S_MOV_B32_LIT {S_X16_HI}, 0xFEDCBA98")

# Base Y pointer for this wave: Y + (tile*64 + wm*32 + lr) * 4096 + pid_n*256 + wn*128 + half*8
e(f"    R4_S_MOV_B32_LIT {S_T0}, {BM}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_TILE}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T1}, {WR_M}")
e(f"    R4_S_MUL_I32 {S_T1}, {S_WM}, {S_T1}")
e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, {S_T1}")  # S_T0 = base_row (tile*64 + wm*32)
# Y_base = Y + base_row * 4096 + pid_n * 256 + wn * 128
e(f"    R4_S_LSHL_B32 {S_T2}, {S_T0}, R_IMM(12)")
e(f"    R4_S_LSHR_B32 {S_T3}, {S_T0}, R_IMM(20)")
e(f"    R4_S_ADD_CO_U32    {S_Y},     {S_Y},     {S_T2}")
e(f"    R4_S_ADD_CO_CI_U32 {S_Y + 1}, {S_Y + 1}, {S_T3}")
e(f"    R4_S_LSHL_B32 {S_T1}, {S_PIDN}, R_IMM(8)")
e(f"    R4_S_LSHL_B32 {S_T2}, {S_WN},   R_IMM(7)")
e(f"    R4_S_ADD_CO_U32 {S_T1}, {S_T1}, {S_T2}")
e(f"    R4_S_ADD_CO_U32    {S_Y},     {S_Y},     {S_T1}")
e(f"    R4_S_ADD_CO_CI_U32 {S_Y + 1}, {S_Y + 1}, R_IMM(0)")

# YS_base = YS + base_row * 128 + pid_n * 8 + wn * 4
e(f"    R4_S_LSHL_B32 {S_T2}, {S_T0}, R_IMM(7)")
e(f"    R4_S_LSHR_B32 {S_T3}, {S_T0}, R_IMM(25)")
e(f"    R4_S_ADD_CO_U32    {S_YS},     {S_YS},     {S_T2}")
e(f"    R4_S_ADD_CO_CI_U32 {S_YS + 1}, {S_YS + 1}, {S_T3}")
e(f"    R4_S_LSHL_B32 {S_T1}, {S_PIDN}, R_IMM(3)")
e(f"    R4_S_LSHL_B32 {S_T2}, {S_WN},   R_IMM(2)")
e(f"    R4_S_ADD_CO_U32 {S_T1}, {S_T1}, {S_T2}")
e(f"    R4_S_ADD_CO_U32    {S_YS},     {S_YS},     {S_T1}")
e(f"    R4_S_ADD_CO_CI_U32 {S_YS + 1}, {S_YS + 1}, R_IMM(0)")

# Per-lane Y addr for i=0 in v[20:21], i=1 in v[22:23]; YS addr for i=0 in v[24:25], i=1 in v[26:27]
e("    R4_V_LSHLREV_B32_E32 10, R_IMM(12), 1")  # lr * 4096
e("    R4_V_LSHLREV_B32_E32 11, R_IMM(3), 2")  # half * 8
e("    R4_V_ADD_NC_U32_E32 10, R_VSRC(10), 11")
e("    R4_V_MOV_B32_E32 11, R_IMM(0)")
e(f"    R4_V_MOV_B32_E32 20, {S_Y}")
e(f"    R4_V_MOV_B32_E32 21, {S_Y + 1}")
e("    G1250_V_ADD_NC_U64_E32 20, R_VSRC(20), 10")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {16 * N_DIM}")
e(f"    R4_V_MOV_B32_E32 10, {S_T0}")
e("    R4_V_MOV_B32_E32 11, R_IMM(0)")
e("    G1250_V_ADD_NC_U64_E32 22, R_VSRC(20), 10")

e("    R4_V_LSHLREV_B32_E32 10, R_IMM(7), 1")  # lr * 128
e("    R4_V_MOV_B32_E32 11, R_IMM(0)")
e(f"    R4_V_MOV_B32_E32 24, {S_YS}")
e(f"    R4_V_MOV_B32_E32 25, {S_YS + 1}")
e("    G1250_V_ADD_NC_U64_E32 24, R_VSRC(24), 10")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {16 * (N_DIM // 32)}")
e(f"    R4_V_MOV_B32_E32 10, {S_T0}")
e("    R4_V_MOV_B32_E32 11, R_IMM(0)")
e("    G1250_V_ADD_NC_U64_E32 26, R_VSRC(24), 10")

# Constants in SGPRs
e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x3B124925")  # 1.0 / 448.0
e(f"    R4_S_MOV_B32_LIT {S_T1}, 0x007FFFFF")  # mantissa mask
e(f"    R4_S_MOV_B32_LIT {S_T2}, 0x7F000000")  # 2^127 f32 exp

# For each 16-row block i in (0, 1):
#   v30 = packed 4 E8M0 bytes for blocks b=0..3
#   Scratch VGPRs: v[32:63] (plenty of free VGPRs)
e("    R4_V_MOV_B32_E32 60, R_IMM(0)")  # constant 0.0f
for i in range(MI):
    y_addr = 20 + i * 2
    ys_addr = 24 + i * 2
    e("    R4_V_MOV_B32_E32 30, R_IMM(0)")  # packed 4 E8M0 bytes
    for b in range(4):
        r0 = acc_reg(i, 2 * b)  # 8 floats: cols 32*b + half*8 + 0..7
        r1 = acc_reg(i, 2 * b + 1)  # 8 floats: cols 32*b + 16 + half*8 + 0..7
        # 1. ReLU: max(0.0, x) for all 16 floats
        for r in (r0, r1):
            for v in range(8):
                emit_max_num(r + v, r + v, 60)
        # 2. Square: x = x * x (8x v_pk_mul_f32)
        for r in (r0, r1):
            for v in range(0, 8, 2):
                emit_pk_mul(r + v, r + v, r + v)
        # 3. Local max of 16 non-negative floats (4-way tree in v32..35)
        emit_max3(32, r0 + 0, r0 + 1, r0 + 2)
        emit_max3(33, r0 + 3, r0 + 4, r0 + 5)
        emit_max3(34, r0 + 6, r0 + 7, r1 + 0)
        emit_max3(35, r1 + 1, r1 + 2, r1 + 3)
        emit_max3(32, 32, r1 + 4, r1 + 5)
        emit_max3(33, 33, r1 + 6, r1 + 7)
        emit_max_num(32, 32, 34)
        emit_max_num(33, 33, 35)
        emit_max_num(32, 32, 33)  # v32 = local max of 16 floats
        # 4. Exchange with partner lane (lr <-> lr+16) via v_permlanex16_b32 -> exact 32-elem amax
        emit_x16(33, 32)
        emit_max_num(32, 32, 33)  # v32 = amax over all 32 cols
        # 5. Exact ceil E8M0 scale:
        #    s_f = amax * (1/448)
        #    exp = (s_f >> 23) & 0xFF; mant = s_f & 0x7FFFFF
        #    if (mant != 0 && exp < 254) exp += 1
        #    e8m0 = max(1, exp)
        e(f"    R4_V_MUL_F32_E32 32, {S_T0}, 32")
        e("    R4_V_LSHRREV_B32_E32 33, R_IMM(23), 32")
        e(f"    R4_S_MOV_B32_LIT {S_T3}, 0xFF")
        e(f"    R4_V_AND_B32_E32 33, {S_T3}, 33")  # v33 = exp (0..255)
        e(f"    R4_V_AND_B32_E32 34, {S_T1}, 32")  # v34 = mant
        e("    R4_V_CMP_NE_U32_E32 R_IMM(0), 34")  # vcc = (mant != 0)
        e("    R4_S_MOV_B32 68, S_VCC_LO")
        e(f"    R4_S_MOV_B32_LIT {S_T3}, 254")
        e(f"    R4_V_CMP_GT_U32_E32 {S_T3}, 33")  # vcc = (254 > exp) i.e. exp < 254
        e("    R4_S_AND_B32 S_VCC_LO, 68, S_VCC_LO")
        e("    R4_V_ADD_NC_U32_E32 34, R_IMM(1), 33")
        e("    R4_V_CNDMASK_B32_E32 33, R_VSRC(33), 34")  # v33 = rounded-up exp
        e("    G1250_V_MAX_U32_E32 33, R_IMM(1), 33")  # v33 = e8m0 in [1..254]
        # Pack e8m0 byte into v30 at bit offset b*8
        if b == 0:
            e("    R4_V_MOV_B32_E32 30, R_VSRC(33)")
        else:
            e(f"    R4_V_LSHLREV_B32_E32 34, R_IMM({b * 8}), 33")
            e("    R4_V_OR_B32_E32 30, R_VSRC(30), 34")
        # 6. inv_scale_f32 = 0x7F000000 - (e8m0 << 23) in even v36
        e("    R4_V_LSHLREV_B32_E32 35, R_IMM(23), 33")
        e(f"    G1250_V_SUB_NC_U32_E32 36, {S_T2}, 35")  # v36 (even) = inv_scale_f32
        # 7. Scale all 16 floats & convert to 16 FP8 bytes via 2x v_cvt_scalef32_pk8_fp8_f32
        for r in (r0, r1):
            for v in range(0, 8, 2):
                emit_pk_bcast_mul(r + v, 36, r + v)
        dst_fp8 = 40 + (b & 1) * 4  # ping-pong v[40:43] / v[44:47]
        if b >= 2:
            e(WAIT_VM_VSRC0)
        e(f"    G1250_V_CVT_SCALEF32_PK8_FP8_F32 {dst_fp8},     R_VSRC({r0}), R_F1, R_IMM(0)")
        e(f"    G1250_V_CVT_SCALEF32_PK8_FP8_F32 {dst_fp8 + 2}, R_VSRC({r1}), R_F1, R_IMM(0)")
        e(WAIT_VA_VDST0)
        e(f"    G1250_GLOBAL_STORE_B64 {y_addr}, {dst_fp8},     S_NULL, {b * 32}")
        e(f"    G1250_GLOBAL_STORE_B64 {y_addr}, {dst_fp8 + 2}, S_NULL, {b * 32 + 16}")
    e(WAIT_VM_VSRC0)
    # Store 4 packed E8M0 bytes (half == 0 lanes only)
    e("    R4_V_CMP_EQ_U32_E32 R_IMM(0), 2")
    e("    R4_S_AND_SAVEEXEC_B32 69, S_VCC_LO")
    e(WAIT_VA_VDST0)
    e(f"    G1250_GLOBAL_STORE_B32 {ys_addr}, 30, S_NULL, 0")
    e(WAIT_VM_VSRC0)
    e("    R4_S_MOV_B32 S_EXEC_LO, 69")

e("    R4_S_WAIT_STORECNT 0")
e("    R4_S_ENDPGM")
e("    times 4096 dd 0xBF800000")

OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / f"{NAME}.asm").write_text("\n".join(out) + "\n")
(OUT_DIR / f"{NAME}.inc").write_text(
    f"%define {NAME.upper()}_BLOCK_X 128\n"
    f"%define {NAME.upper()}_LDS {LDS}\n"
    f"%define {NAME.upper()}_KARG_SIZE 96\n"
    f"%define {NAME.upper()}_VGPRS {VGPRS}\n"
)
print(f"Generated {NAME}: VGPRS={VGPRS} LDS={LDS} SPLITBAR={SPLITBAR} OVLP={OVLP} PRIO={PRIO}")
