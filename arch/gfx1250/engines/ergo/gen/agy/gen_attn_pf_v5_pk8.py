#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gen_attn_pf_v5.py: gfx1250 global prefill attention.

Two-phase full hardware overlap in 256 VGPRs (ZERO s_set_vgpr_msb, 2 WGs/CU = 16 waves/CU):
  Phase A: QK(t) (8 WMMAs + 32 ds_load K) OVERLAPPED with:
           - 4-deep ks ring buffer in v[64:95] (16 ds_load ks)
           - 32x v_pk_mul_f32 (S[kt-2] *= ks[kt-2])
           - 32x v_max3_num_f32 (4-way parallel rowmax tree on S[kt-2])
           -> ZERO WAIT_VA_VDST0 inside QK loop! (2 WMMAs = 32 cycles between WMMA and pk_mul!)
  Phase B: PV(t-1) (8 WMMAs + 64 ds_load_tr8 V + 32 v_pk_fma O_acc) OVERLAPPED with:
           - 64x v_exp_f32 (TRANS pipe)
           - 32x fused AITER v_pk_fma_f32(S, q_scale, -m_new)
           - 16x ds_load vs + 32x tree += p + 32x p *= vs + 32x 4-way pv_max
  Phase C: Stall-free P_fp8 quant (16x cvt_lo then 16x cvt_hi) + split barrier hiding 32-op X16 swap.

Usage: gen_attn_pf_v5.py <out_dir> <name> [--prio]
"""

import sys
from pathlib import Path

OUT_DIR = Path(sys.argv[1])
NAME = sys.argv[2]
PRIO = "--prio" in sys.argv

BQ, NW, MI = 16, 8, 1
TN, HD, GQA, NQ, NKV = 128, 128, 8, 16, 2
NST = 3
Q_ROWS_WG = BQ * GQA
Q_ROWS_WAVE = Q_ROWS_WG // NW
NJ = TN // 16

KV_STR = 144
K_BYTES = TN * KV_STR
V_BYTES = TN * KV_STR
KS_BYTES = TN * 4
VS_BYTES = TN * 4
OFF_K = 0
OFF_V = OFF_K + K_BYTES
OFF_KS = OFF_V + V_BYTES
OFF_VS = OFF_KS + KS_BYTES
STAGE = ((OFF_VS + VS_BYTES + 255) // 256) * 256  # 37888
LDS = NST * STAGE  # 113664 B

TDM_DW0_PAD128_16 = 0x07100000

V_Q = 16
V_KV = [32, 48]
V_PV = [64, 72]
V_SC = [80, 88]
# During QK: v[64:95] is a 4-deep ks ring buffer: V_KS_RING[0..3] = 64, 72, 80, 88
V_KS_RING = [64, 72, 80, 88]
V_P = 96
V_QSC = 112
V_M = 113
V_L = 114
V_PSC = 115
V_TREE = 116
V_SCR = 124
S_BASE = 128
ACC_O = 192
VGPRS = 256

S_O, S_ML, S_Q, S_K = 4, 6, 8, 10
S_V, S_KS, S_VS, S_BT = 12, 14, 16, 18
S_TILES, S_NPAGES, S_MPR = 20, 22, 23
S_WIN, S_MTOT, S_NSPLITS = 24, 25, 26
S_WAVE, S_TILE, S_KVH, S_SPLIT = 28, 29, 30, 31
S_TOK0, S_POS0, S_SLOT, S_TILEM = 32, 33, 34, 35
S_A0, S_A1, S_NITER, S_IT = 36, 37, 38, 39
S_D0, S_D1 = 40, 44
S_BT_ROW = 52
S_LASTPG = 54
S_TCUR = 55
S_P0 = 56
S_T0, S_T1, S_T2, S_T3 = 60, 61, 62, 63
S_T4, S_T5 = 64, 65
S_WIN_MAX = 66
S_X16_LO, S_X16_HI = 76, 77
S_CATT, S_F440, S_INV440, S_NEG1E30 = 78, 79, 80, 81

out = []


def e(s=""):
    out.append(s)


WAIT_VA_VDST0 = "    G1250_S_WAIT_ALU 0x0f9f"
WAIT_VM_VSRC0 = "    G1250_S_WAIT_ALU 0xff83"


def emit_wmma128_zero(vdst, va, vb):
    e(f"    dd 0x{0xCC800000 | vdst:08x}, 0x{0x1A000000 | (256 + va) | ((256 + vb) << 9) | (0x80 << 18):08x}")


def emit_ds_tr8(vdst, vaddr, off):
    e(f"    dd 0x{0xDBF40000 | (off & 0xFFFF):08x}, 0x{(vdst << 24) | vaddr:08x}")


def emit_cvt_pk_fp8_lo(vdst, v0, v1):
    e(f"    dd 0x{0xD7690000 | vdst:08x}, 0x{0x02000000 | ((256 + v1) << 9) | (256 + v0):08x}")


def emit_cvt_pk_fp8_hi(vdst, v0, v1):
    e(f"    dd 0x{0xD7694000 | vdst:08x}, 0x{0x02000000 | ((256 + v1) << 9) | (256 + v0):08x}")


def emit_x16(vdst, vsrc):
    e(f"    dd 0x{0xD65C0000 | vdst:08x}, 0x{(256 + vsrc) | (76 << 9) | (77 << 18):08x}")


def emit_max3(vdst, v0, v1, v2):
    e(f"    dd 0x{0xD62A0000 | vdst:08x}, 0x{(256 + v0) | ((256 + v1) << 9) | ((256 + v2) << 18):08x}")


def emit_max3_abs(vdst, v0, v1, v2):
    e(f"    dd 0x{0xD62A0700 | vdst:08x}, 0x{(256 + v0) | ((256 + v1) << 9) | ((256 + v2) << 18):08x}")


def emit_max_num(vdst, v0, v1):
    e(f"    dd 0x{0x2C000000 | (vdst << 17) | (v1 << 9) | (256 + v0):08x}")


def emit_pk_mul(vdst, v0, v1):
    e(f"    dd 0x{0xCC284000 | vdst:08x}, 0x{0x1A000000 | (256 + v0) | ((256 + v1) << 9):08x}")


def emit_pk_bcast_mul(vdst, vscalar, vvec):
    e(f"    dd 0x{0xCC284000 | vdst:08x}, 0x{0x12000000 | (256 + vscalar) | ((256 + vvec) << 9):08x}")


def emit_pk_add(vdst, v0, v1):
    e(f"    dd 0x{0xCC294000 | vdst:08x}, 0x{0x1A000000 | (256 + v0) | ((256 + v1) << 9):08x}")


def emit_pk_fma_bcast(vdst, vvec, vscalar):
    e(
        f"    dd 0x{0xCC1F4000 | vdst:08x}, 0x{0x08000000 | (256 + vvec) | ((256 + vscalar) << 9) | ((256 + vdst) << 18):08x}"
    )


def emit_pk_fma_scale_shift(vdst, vscalar1, vvec, vscalar2):
    e(
        f"    dd 0x{0xCC1F0000 | vdst:08x}, 0x{0x10000000 | (256 + vscalar1) | ((256 + vvec) << 9) | ((256 + vscalar2) << 18):08x}"
    )


V_TR_OFFS = [0, 8 * KV_STR, 32 * KV_STR, 40 * KV_STR, 64 * KV_STR, 72 * KV_STR, 96 * KV_STR, 104 * KV_STR]


def emit_kv_load(st, t_sgpr):
    st_off = st * STAGE
    e(f"    R4_S_LSHR_B32 {S_T0}, {t_sgpr}, R_IMM(4)")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, {S_WAVE}")
    e(f"    G1250_S_MIN_U32 {S_T1}, {S_T0}, {S_LASTPG}")
    e(f"    R4_S_LSHL_B32 {S_T1}, {S_T1}, R_IMM(2)")
    e(f"    R4_S_ADD_CO_U32    {S_T4}, {S_BT_ROW},     {S_T1}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_T5}, {S_BT_ROW + 1}, R_IMM(0)")
    e(f"    R4_S_LOAD_B32 {S_P0}, {S_T4}, 0")
    e("    R4_S_WAIT_KMCNT 0")
    e(f"    R4_S_LSHL_B32 {S_T0}, {S_P0}, R_IMM(12)")
    e(f"    R4_S_LSHR_B32 {S_T1}, {S_P0}, R_IMM(20)")
    e(f"    R4_S_LSHL_B32 {S_T2}, {S_KVH}, R_IMM(7)")
    e(f"    R4_S_ADD_CO_U32    {S_T0}, {S_T0}, {S_T2}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_T1}, {S_T1}, R_IMM(0)")
    e(f"    R4_S_ADD_CO_U32    {S_D0 + 2}, {S_K},     {S_T0}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_D0 + 3}, {S_K + 1}, {S_T1}")
    e(f"    R4_S_MOV_B32_LIT {S_T2}, 0x01FFFFFF")
    e(f"    R4_S_AND_B32 {S_D0 + 3}, {S_D0 + 3}, {S_T2}")
    e(f"    R4_S_MOV_B32_LIT {S_T2}, 0x80000000")
    e(f"    R4_S_OR_B32  {S_D0 + 3}, {S_D0 + 3}, {S_T2}")
    e(f"    R4_S_MOV_B32_LIT {S_T2}, {16 * KV_STR}")
    e(f"    R4_S_MUL_I32 {S_T3}, {S_WAVE}, {S_T2}")
    e(f"    R4_S_MOV_B32_LIT {S_T2}, {st_off + OFF_K}")
    e(f"    R4_S_ADD_CO_U32 {S_D0 + 1}, {S_T3}, {S_T2}")
    e(f"    G1250_TENSOR_LOAD_TO_LDS {S_D0}, {S_D1}")
    e(f"    R4_S_ADD_CO_U32    {S_D0 + 2}, {S_V},     {S_T0}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_D0 + 3}, {S_V + 1}, {S_T1}")
    e(f"    R4_S_MOV_B32_LIT {S_T2}, 0x01FFFFFF")
    e(f"    R4_S_AND_B32 {S_D0 + 3}, {S_D0 + 3}, {S_T2}")
    e(f"    R4_S_MOV_B32_LIT {S_T2}, 0x80000000")
    e(f"    R4_S_OR_B32  {S_D0 + 3}, {S_D0 + 3}, {S_T2}")
    e(f"    R4_S_MOV_B32_LIT {S_T2}, {st_off + OFF_V}")
    e(f"    R4_S_ADD_CO_U32 {S_D0 + 1}, {S_T3}, {S_T2}")
    e(f"    G1250_TENSOR_LOAD_TO_LDS {S_D0}, {S_D1}")
    e(f"    R4_S_LSHL_B32 {S_T0}, {S_P0}, R_IMM(7)")
    e(f"    R4_S_LSHR_B32 {S_T1}, {S_P0}, R_IMM(25)")
    e(f"    R4_S_LSHL_B32 {S_T2}, {S_KVH}, R_IMM(6)")
    e(f"    R4_S_ADD_CO_U32    {S_T0}, {S_T0}, {S_T2}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_T1}, {S_T1}, R_IMM(0)")
    e(f"    R4_S_ADD_CO_U32    {S_T2}, {S_KS},     {S_T0}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_T3}, {S_KS + 1}, {S_T1}")
    e(f"    R4_S_ADD_CO_U32    {S_T4}, {S_VS},     {S_T0}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_T5}, {S_VS + 1}, {S_T1}")
    e("    R4_V_CMP_EQ_U32_E32 R_IMM(0), 2")
    e(f"    R4_V_MOV_B32_E32 12, {S_T2}")
    e(f"    R4_V_CNDMASK_B32_E32 12, {S_T4}, 12")
    e(f"    R4_V_MOV_B32_E32 13, {S_T3}")
    e(f"    R4_V_CNDMASK_B32_E32 13, {S_T5}, 13")
    e("    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 1")
    e("    R4_V_MOV_B32_E32 15, R_IMM(0)")
    e("    G1250_V_ADD_NC_U64_E32 12, R_VSRC(12), 14")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {st_off}")
    e(f"    R4_V_ADD_NC_U32_E32 11, {S_T0}, 7")
    e(WAIT_VA_VDST0)
    e("    G1250_ENC_VGLOBAL 0x60, 11, 12, 0, S_NULL, 0, 0")
    e("    G1250_S_WAIT_XCNT 0")  # vm_vsrc does not cover the translation of v[12:13] (tools/gluon2plasm/xcnt_fix.py)
    e(WAIT_VM_VSRC0)


def emit_qk_ks_rowmax(k_base_v, ks_base_v, tag):
    """PHASE A: 8x QK WMMA OVERLAPPED with 4-deep ks ring buffer + 32x pk_mul(ks) + 4-way rowmax (on interior chunks)!"""
    # Compute boundary mask flag S_T5 FIRST so we know whether we can fuse rowmax inside QK
    e(f"    R4_S_MOV_B32 {S_T5}, R_IMM(1)")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_TCUR}, R_IMM(64)")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, R_IMM(64)")
    e(f"    R4_S_CMP_LT_U32 {S_POS0}, {S_T0}")
    e(f"    R4_S_CBRANCH_SCC1 .mfd_{tag}")
    e(f"    R4_S_CMP_LT_U32 {S_A1}, {S_T0}")
    e(f"    R4_S_CBRANCH_SCC1 .mfd_{tag}")
    e(f"    R4_S_CMP_LT_U32 {S_TCUR}, {S_WIN_MAX}")
    e(f"    R4_S_CBRANCH_SCC1 .mfd_{tag}")
    e(f"    R4_S_MOV_B32 {S_T5}, R_IMM(0)")
    e(f".mfd_{tag}:")

    # Init 4-way rowmax accumulators in V_TREE[0..3]
    for i in range(4):
        e(f"    R4_V_MOV_B32_E32 {V_TREE + i}, {S_NEG1E30}")

    # Prime K[0] + ks[0]
    for h in range(4):
        e(f"    R4_DS_LOAD_B128 {V_KV[0] + h * 4}, {k_base_v}, {h * 32}")
    e(f"    R4_DS_LOAD_B128 {V_KS_RING[0]},     {ks_base_v}, 0")
    e(f"    R4_DS_LOAD_B128 {V_KS_RING[0] + 4}, {ks_base_v}, 16")

    if PRIO:
        e("    dd 0xBFB50001 ; s_setprio 1")
    for kt in range(NJ):
        p = kt & 1
        np_ = 1 - p
        if kt + 1 < NJ:
            off_k = (kt + 1) * 16 * KV_STR
            for h in range(4):
                e(f"    R4_DS_LOAD_B128 {V_KV[np_] + h * 4}, {k_base_v}, {off_k + h * 32}")
            kr_n = V_KS_RING[(kt + 1) & 3]
            e(f"    R4_DS_LOAD_B128 {kr_n},     {ks_base_v}, {(kt + 1) * 64}")
            e(f"    R4_DS_LOAD_B128 {kr_n + 4}, {ks_base_v}, {(kt + 1) * 64 + 16}")
            e("    R4_S_WAIT_DSCNT 6")
        else:
            e("    R4_S_WAIT_DSCNT 0")
        emit_wmma128_zero(S_BASE + kt * 8, V_KV[p], V_Q)
        # S[kt-2] *= ks[kt-2] and rowmax(S[kt-3]) go right behind WMMA(kt)
        if kt >= 2:
            km2 = kt - 2
            kr2 = V_KS_RING[km2 & 3]
            for v in range(0, 8, 2):
                emit_pk_mul(S_BASE + km2 * 8 + v, S_BASE + km2 * 8 + v, kr2 + v)
        if kt >= 3:
            km3 = kt - 3
            for idx, v in enumerate(range(0, 8, 2)):
                emit_max3(V_TREE + idx, V_TREE + idx, S_BASE + km3 * 8 + v, S_BASE + km3 * 8 + v + 1)
    if PRIO:
        e("    dd 0xBFB50000 ; s_setprio 0")

    # Drain kt=6 and kt=7 ks multiply + kt=5,6,7 rowmax
    e(WAIT_VA_VDST0)
    for km in (6, 7):
        kr = V_KS_RING[km & 3]
        for v in range(0, 8, 2):
            emit_pk_mul(S_BASE + km * 8 + v, S_BASE + km * 8 + v, kr + v)
    # Rowmax for km=5 (already finished pk_mul during kt=7), then 6, then 7
    for km in (5, 6, 7):
        for idx, v in enumerate(range(0, 8, 2)):
            emit_max3(V_TREE + idx, V_TREE + idx, S_BASE + km * 8 + v, S_BASE + km * 8 + v + 1)

    # Boundary mask: a chunk that needs it recomputes the 4-way rowmax after masking
    e(f"    R4_S_CMP_EQ_U32 {S_T5}, R_IMM(0)")
    e(f"    R4_S_CBRANCH_SCC1 .nomask_{tag}")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {Q_ROWS_WAVE}")
    e(f"    R4_S_MUL_I32 {S_T0}, {S_WAVE}, {S_T0}")
    e(f"    R4_V_ADD_NC_U32_E32 8, {S_T0}, 1")
    e("    R4_V_LSHRREV_B32_E32 8, R_IMM(3), 8")
    e(f"    R4_V_ADD_NC_U32_E32 9, {S_POS0}, 8")
    e("    R4_V_MOV_B32_E32 10, R_IMM(0)")
    e(f"    R4_S_CMP_EQ_U32 {S_WIN}, R_IMM(0)")
    e(f"    R4_S_CBRANCH_SCC1 .qlo_{tag}")
    e("    R4_V_ADD_NC_U32_E32 15, R_IMM(1), 9")
    e(f"    G1250_V_SUBREV_NC_U32_E32 10, {S_WIN}, 15")
    e(f"    R4_V_CMP_GT_U32_E32 {S_WIN}, 15")
    e("    R4_V_MOV_B32_E32 15, R_IMM(0)")
    e("    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 15")
    e(f".qlo_{tag}:")
    e(f"    R4_S_SUB_CO_U32 {S_T0}, {S_A1}, R_IMM(1)")
    e(f"    G1250_V_MIN_U32_E32 9, {S_T0}, 9")
    e(f"    R4_S_MOV_B32_LIT {S_T1}, 0xFF800000")
    e(f"    R4_V_MOV_B32_E32 {V_SCR}, {S_T1}")
    e("    R4_V_LSHLREV_B32_E32 15, R_IMM(3), 2")
    e(f"    R4_V_ADD_NC_U32_E32 15, {S_TCUR}, 15")
    for kt in range(NJ):
        for v in range(8):
            off_k = kt * 16 + v
            if off_k <= 64:
                e(f"    R4_V_ADD_NC_U32_E32 8, R_IMM({off_k}), 15")
            else:
                e(f"    R4_S_MOV_B32_LIT {S_T0}, {off_k}")
                e(f"    R4_V_ADD_NC_U32_E32 8, {S_T0}, 15")
            e("    R4_V_CMP_GT_U32_E32 R_VSRC(8), 9")
            e(f"    R4_V_CNDMASK_B32_E32 {S_BASE + kt * 8 + v}, R_VSRC({S_BASE + kt * 8 + v}), {V_SCR}")
            e("    R4_V_CMP_LT_U32_E32 R_VSRC(8), 10")
            e(f"    R4_V_CNDMASK_B32_E32 {S_BASE + kt * 8 + v}, R_VSRC({S_BASE + kt * 8 + v}), {V_SCR}")
    for i in range(4):
        e(f"    R4_V_MOV_B32_E32 {V_TREE + i}, {S_NEG1E30}")
    for k in range(0, 64, 2):
        t = V_TREE + ((k >> 1) & 3)
        emit_max3(t, t, S_BASE + k, S_BASE + k + 1)
    e(f".nomask_{tag}:")


def emit_finish_rowmax_and_rescale(tag, rescale_o=True):
    """Reduce 4-way rowmax in V_TREE[0..3], update m_run, rescale l_run + O_acc + psc_prev if alpha != 1.0."""
    emit_max_num(V_TREE + 0, V_TREE + 0, V_TREE + 2)
    emit_max_num(V_TREE + 1, V_TREE + 1, V_TREE + 3)
    emit_max_num(V_SCR, V_TREE + 0, V_TREE + 1)
    emit_x16(V_SCR + 1, V_SCR)
    emit_max_num(V_SCR, V_SCR, V_SCR + 1)
    e(f"    R4_V_MUL_F32_E32 {V_SCR}, R_VSRC({V_SCR}), {V_QSC}")
    emit_max_num(V_SCR + 1, V_M, V_SCR)
    if rescale_o:
        e(f"    G1250_V_CMP_EQ_F32_E32 R_VSRC({V_M}), {V_SCR + 1}")
        e("    R4_S_CMP_EQ_U32 S_VCC_LO, R_NEG(1)")
        e(f"    R4_S_CBRANCH_SCC1 .skip_resc_{tag}")
        e(f"    R4_V_SUB_F32_E32 {V_SCR}, R_VSRC({V_M}), {V_SCR + 1}")
        e(f"    R4_V_EXP_F32_E32 {V_SCR}, R_VSRC({V_SCR})")
        e(f"    R4_V_MOV_B32_E32 {V_M}, R_VSRC({V_SCR + 1})")
        e(f"    R4_V_MUL_F32_E32 {V_L}, R_VSRC({V_L}), {V_SCR}")
        e(f"    R4_V_MUL_F32_E32 {V_PSC}, R_VSRC({V_PSC}), {V_SCR}")
        for d in range(0, 64, 2):
            emit_pk_bcast_mul(ACC_O + d, V_SCR, ACC_O + d)
        e(f".skip_resc_{tag}:")
    else:
        e(f"    R4_V_MOV_B32_E32 {V_M}, R_VSRC({V_SCR + 1})")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x80000000")
    e(f"    R4_V_XOR_B32_E32 {V_SCR + 2}, {S_T0}, {V_SCR + 1}")
    e(f"    R4_V_MOV_B32_E32 {V_SCR}, R_VSRC({V_PSC})")
    e("    R4_V_MOV_B32_E32 8, R_IMM(0)")
    e("    R4_V_MOV_B32_E32 9, R_IMM(0)")
    e("    R4_V_MOV_B32_E32 10, R_IMM(0)")
    e(f"    R4_V_MOV_B32_E32 {V_SCR + 1}, R_IMM(0)")
    for r in range(8):
        e(f"    R4_V_MOV_B32_E32 {V_TREE + r}, R_IMM(0)")


def emit_quant_p_and_split_bar(do_split_bar=False):
    emit_pk_add(V_TREE + 0, V_TREE + 0, V_TREE + 2)
    emit_pk_add(V_TREE + 4, V_TREE + 4, V_TREE + 6)
    emit_max_num(8, 8, 9)
    emit_max_num(10, 10, V_SCR + 1)
    emit_pk_add(V_TREE + 0, V_TREE + 0, V_TREE + 4)
    emit_max_num(V_SCR + 1, 8, 10)
    e(f"    R4_V_ADD_F32_E32 {V_SCR}, R_VSRC({V_TREE + 0}), {V_TREE + 1}")
    emit_x16(V_SCR + 2, V_SCR + 1)
    emit_x16(V_SCR + 3, V_SCR)
    emit_max_num(V_SCR + 1, V_SCR + 1, V_SCR + 2)
    e(f"    R4_V_ADD_F32_E32 {V_SCR}, R_VSRC({V_SCR}), {V_SCR + 3}")
    e(f"    R4_V_ADD_F32_E32 {V_L}, R_VSRC({V_L}), {V_SCR}")
    e(f"    R4_V_MUL_F32_E32 {V_PSC}, {S_INV440}, {V_SCR + 1}")
    e(f"    R4_V_RCP_F32_E32 {V_SCR + 2}, R_VSRC({V_SCR + 1})")
    e(f"    R4_V_MUL_F32_E32 {V_SCR + 2}, {S_F440}, {V_SCR + 2}")
    e(f"    G1250_V_CMP_EQ_F32_E32 R_IMM(0), {V_SCR + 1}")
    e(f"    R4_V_MOV_B32_E32 {V_SCR + 3}, R_F1")
    e(f"    R4_V_CNDMASK_B32_E32 {V_PSC}, R_VSRC({V_PSC}), {V_SCR + 3}")
    e(f"    R4_V_CNDMASK_B32_E32 {V_SCR + 2}, R_VSRC({V_SCR + 2}), {V_SCR + 3}")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x7E800000")
    e(f"    R4_V_CMP_LT_F32_E32 {S_T0}, {V_SCR + 2}")
    e(f"    R4_V_MOV_B32_E32 {V_SCR + 3}, {S_T0}")
    e(f"    R4_V_CNDMASK_B32_E32 {V_SCR + 2}, R_VSRC({V_SCR + 2}), {V_SCR + 3}")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x00800000")
    e(f"    R4_V_MOV_B32_E32 {V_SCR + 3}, {S_T0}")
    e(f"    R4_V_CNDMASK_B32_E32 {V_PSC}, R_VSRC({V_PSC}), {V_SCR + 3}")
    for k in range(0, 64, 2):
        emit_pk_bcast_mul(S_BASE + k, V_SCR + 2, S_BASE + k)
    for g in range(8):
        e(f"    G1250_V_CVT_SCALEF32_PK8_FP8_F32 {V_P + g * 2}, R_VSRC({S_BASE + g * 8}), R_F1, R_IMM(0)")
    if do_split_bar:
        e("    G1250_S_WAIT_TENSORCNT 0")
        e("    G1250_S_WAIT_ASYNCCNT 0")
        e("    G1250_S_BARRIER_SIGNAL R_NEG(1)")
    e("    R4_V_CMP_EQ_U32_E32 R_IMM(0), 2")
    for g in range(4):
        p0 = V_P + 4 * g
        emit_x16(V_TREE + 0, p0 + 0)
        emit_x16(V_TREE + 1, p0 + 1)
        emit_x16(V_TREE + 2, p0 + 2)
        emit_x16(V_TREE + 3, p0 + 3)
        e(f"    R4_V_CNDMASK_B32_E32 {p0 + 0}, R_VSRC({V_TREE + 2}), {p0 + 0}")
        e(f"    R4_V_CNDMASK_B32_E32 {p0 + 1}, R_VSRC({V_TREE + 3}), {p0 + 1}")
        e(f"    R4_V_CNDMASK_B32_E32 {p0 + 2}, R_VSRC({p0 + 2}), {V_TREE + 0}")
        e(f"    R4_V_CNDMASK_B32_E32 {p0 + 3}, R_VSRC({p0 + 3}), {V_TREE + 1}")
    if do_split_bar:
        e("    G1250_S_BARRIER_WAIT 0xffff")


def emit_pv_and_softmax_overlapped(v_base_pv, vs_base_qk):
    for j, off in enumerate(V_TR_OFFS):
        emit_ds_tr8(V_KV[0] + j * 2, v_base_pv, off)
    e(f"    R4_DS_LOAD_B128 {V_SC[0]},     {vs_base_qk}, 0")
    e(f"    R4_DS_LOAD_B128 {V_SC[0] + 4}, {vs_base_qk}, 16")
    for v in range(0, 8, 2):
        emit_pk_fma_scale_shift(S_BASE + v, V_QSC, S_BASE + v, V_SCR + 2)

    PVM = [8, 9, 10, V_SCR + 1]
    if PRIO:
        e("    dd 0xBFB50001 ; s_setprio 1")
    for dt in range(8):
        p = dt & 1
        np_ = 1 - p
        if dt + 1 < 8:
            for j, off in enumerate(V_TR_OFFS):
                emit_ds_tr8(V_KV[np_] + j * 2, v_base_pv, (dt + 1) * 16 + off)
            e(f"    R4_DS_LOAD_B128 {V_SC[np_]},     {vs_base_qk}, {(dt + 1) * 64}")
            e(f"    R4_DS_LOAD_B128 {V_SC[np_] + 4}, {vs_base_qk}, {(dt + 1) * 64 + 16}")
            e("    R4_S_WAIT_DSCNT 10")
        else:
            e("    R4_S_WAIT_DSCNT 0")

        emit_wmma128_zero(V_PV[p], V_KV[p], V_P)

        s0 = S_BASE + dt * 8
        sn = S_BASE + (dt + 1) * 8
        op = ACC_O + (dt - 1) * 8
        for k in range(8):
            e(f"    R4_V_EXP_F32_E32 {s0 + k}, R_VSRC({s0 + k})")
            if (k & 1) == 0:
                if dt + 1 < 8:
                    emit_pk_fma_scale_shift(sn + k, V_QSC, sn + k, V_SCR + 2)
            else:
                if dt > 0:
                    emit_pk_fma_bcast(op + (k - 1), V_PV[np_] + (k - 1), V_SCR)
            if k == 4:
                emit_pk_add(V_TREE + 0, V_TREE + 0, s0 + 0)
                emit_pk_mul(s0 + 0, s0 + 0, V_SC[p] + 0)
            elif k == 6:
                emit_pk_add(V_TREE + 2, V_TREE + 2, s0 + 2)
                emit_pk_mul(s0 + 2, s0 + 2, V_SC[p] + 2)
        emit_pk_add(V_TREE + 4, V_TREE + 4, s0 + 4)
        emit_pk_mul(s0 + 4, s0 + 4, V_SC[p] + 4)
        emit_pk_add(V_TREE + 6, V_TREE + 6, s0 + 6)
        emit_pk_mul(s0 + 6, s0 + 6, V_SC[p] + 6)
        emit_max3(PVM[0], PVM[0], s0 + 0, s0 + 1)
        emit_max3(PVM[1], PVM[1], s0 + 2, s0 + 3)
        emit_max3(PVM[2], PVM[2], s0 + 4, s0 + 5)
        emit_max3(PVM[3], PVM[3], s0 + 6, s0 + 7)
    if PRIO:
        e("    dd 0xBFB50000 ; s_setprio 0")

    e(WAIT_VA_VDST0)
    for v in range(0, 8, 2):
        emit_pk_fma_bcast(ACC_O + 7 * 8 + v, V_PV[1] + v, V_SCR)


def emit_softmax_only(vs_base_qk):
    e(f"    R4_DS_LOAD_B128 {V_SC[0]},     {vs_base_qk}, 0")
    e(f"    R4_DS_LOAD_B128 {V_SC[0] + 4}, {vs_base_qk}, 16")
    for v in range(0, 8, 2):
        emit_pk_fma_scale_shift(S_BASE + v, V_QSC, S_BASE + v, V_SCR + 2)
    PVM = [8, 9, 10, V_SCR + 1]
    for dt in range(8):
        p = dt & 1
        np_ = 1 - p
        if dt + 1 < 8:
            e(f"    R4_DS_LOAD_B128 {V_SC[np_]},     {vs_base_qk}, {(dt + 1) * 64}")
            e(f"    R4_DS_LOAD_B128 {V_SC[np_] + 4}, {vs_base_qk}, {(dt + 1) * 64 + 16}")
            e("    R4_S_WAIT_DSCNT 2")
        else:
            e("    R4_S_WAIT_DSCNT 0")
        s0 = S_BASE + dt * 8
        sn = S_BASE + (dt + 1) * 8
        for k in range(8):
            e(f"    R4_V_EXP_F32_E32 {s0 + k}, R_VSRC({s0 + k})")
            if (k & 1) == 0 and dt + 1 < 8:
                emit_pk_fma_scale_shift(sn + k, V_QSC, sn + k, V_SCR + 2)
            if k == 4:
                emit_pk_add(V_TREE + 0, V_TREE + 0, s0 + 0)
                emit_pk_mul(s0 + 0, s0 + 0, V_SC[p] + 0)
            elif k == 6:
                emit_pk_add(V_TREE + 2, V_TREE + 2, s0 + 2)
                emit_pk_mul(s0 + 2, s0 + 2, V_SC[p] + 2)
        emit_pk_add(V_TREE + 4, V_TREE + 4, s0 + 4)
        emit_pk_mul(s0 + 4, s0 + 4, V_SC[p] + 4)
        emit_pk_add(V_TREE + 6, V_TREE + 6, s0 + 6)
        emit_pk_mul(s0 + 6, s0 + 6, V_SC[p] + 6)
        emit_max3(PVM[0], PVM[0], s0 + 0, s0 + 1)
        emit_max3(PVM[1], PVM[1], s0 + 2, s0 + 3)
        emit_max3(PVM[2], PVM[2], s0 + 4, s0 + 5)
        emit_max3(PVM[3], PVM[3], s0 + 6, s0 + 7)


def emit_pv_only(v_base_pv):
    e(f"    R4_V_MOV_B32_E32 {V_SCR}, R_VSRC({V_PSC})")
    for j, off in enumerate(V_TR_OFFS):
        emit_ds_tr8(V_KV[0] + j * 2, v_base_pv, off)
    for dt in range(8):
        p = dt & 1
        np_ = 1 - p
        if dt + 1 < 8:
            for j, off in enumerate(V_TR_OFFS):
                emit_ds_tr8(V_KV[np_] + j * 2, v_base_pv, (dt + 1) * 16 + off)
            e("    R4_S_WAIT_DSCNT 8")
        else:
            e("    R4_S_WAIT_DSCNT 0")
        emit_wmma128_zero(V_PV[p], V_KV[p], V_P)
        if dt > 0:
            e(WAIT_VA_VDST0)
            for v in range(0, 8, 2):
                emit_pk_fma_bcast(ACC_O + (dt - 1) * 8 + v, V_PV[np_] + v, V_SCR)
    e(WAIT_VA_VDST0)
    for v in range(0, 8, 2):
        emit_pk_fma_bcast(ACC_O + 7 * 8 + v, V_PV[1] + v, V_SCR)


# ---- Emit Kernel ----
e(f"; {NAME}.asm - gfx1250 global prefill attention v5")
e("bits 64")
e('%include "gfx1250_ext.inc"')

vgpr_gran = (VGPRS // 16) - 1
rsrc1 = 0xC00F0000 | vgpr_gran
e(f"    G1250_KERNEL_DESC_FULL {LDS}, 0, 112, 0x{rsrc1:08x}, 0x00000384, 0x00000520, 0x0408, 0x0000")
e("    G1250_S_SETREG_IMM32_B32 HWREG(26, 0, 2), 0x2")
e("    G1250_S_SETREG_IMM32_B32 HWREG(26, 2, 1), 0x1")

e("    R4_S_MOV_B32 2, S_TTMP9")
e(f"    R4_S_LOAD_B256 {S_O},     0, 0")
e(f"    R4_S_LOAD_B256 {S_V},     0, 32")
e(f"    R4_S_LOAD_B128 {S_TILES}, 0, 64")
e(f"    R4_S_LOAD_B128 {S_WIN},   0, 80")
e("    R4_S_WAIT_KMCNT 0")

e(f"    R4_S_MOV_B32_LIT {S_X16_LO}, 0x76543210")
e(f"    R4_S_MOV_B32_LIT {S_X16_HI}, 0xFEDCBA98")
e(f"    R4_S_MOV_B32_LIT {S_CATT},   0x3E0293EE")
e(f"    R4_S_MOV_B32_LIT {S_F440},   0x43DC0000")
e(f"    R4_S_MOV_B32_LIT {S_INV440}, 0x3B14F209")
e(f"    R4_S_MOV_B32_LIT {S_NEG1E30},0xF193E593")

e(f"    G1250_S_MAX_U32 {S_T0}, {S_NSPLITS}, R_IMM(1)")
e(f"    R4_S_CMP_EQ_U32 {S_T0}, R_IMM(1)")
e("    R4_S_CBRANCH_SCC1 .ns_is_1")
e(f"    R4_S_MOV_B32 {S_T1}, R_IMM(0)")
e(f"    R4_S_MOV_B32 {S_SPLIT}, R_IMM(0)")
e(f"    R4_S_MOV_B32 {S_T2}, R_IMM(15)")
e(".div_pid:")
e(f"    R4_S_LSHL_B32 {S_SPLIT}, {S_SPLIT}, R_IMM(1)")
e(f"    R4_S_LSHR_B32 {S_T3}, 2, {S_T2}")
e(f"    R4_S_AND_B32  {S_T3}, {S_T3}, R_IMM(1)")
e(f"    R4_S_OR_B32   {S_SPLIT}, {S_SPLIT}, {S_T3}")
e(f"    R4_S_CMP_GE_U32 {S_SPLIT}, {S_T0}")
e("    R4_S_CBRANCH_SCC0 .div_pid_nosub")
e(f"    R4_S_SUB_CO_U32 {S_SPLIT}, {S_SPLIT}, {S_T0}")
e(f"    R4_S_LSHL_B32 {S_T3}, R_IMM(1), {S_T2}")
e(f"    R4_S_OR_B32   {S_T1}, {S_T1}, {S_T3}")
e(".div_pid_nosub:")
e(f"    R4_S_CMP_EQ_U32 {S_T2}, R_IMM(0)")
e("    R4_S_CBRANCH_SCC1 .div_pid_done")
e(f"    R4_S_SUB_CO_U32 {S_T2}, {S_T2}, R_IMM(1)")
e("    R4_S_BRANCH .div_pid")
e(".ns_is_1:")
e(f"    R4_S_MOV_B32 {S_SPLIT}, R_IMM(0)")
e(f"    R4_S_MOV_B32 {S_T1}, 2")
e(".div_pid_done:")
e(f"    R4_S_AND_B32  {S_KVH},  {S_T1}, R_IMM(1)")
e(f"    R4_S_LSHR_B32 {S_TILE}, {S_T1}, R_IMM(1)")

e(f"    R4_S_LSHL_B32 {S_T1}, {S_TILE}, R_IMM(4)")
e(f"    R4_S_ADD_CO_U32    {S_T4}, {S_TILES},     {S_T1}")
e(f"    R4_S_ADD_CO_CI_U32 {S_T5}, {S_TILES + 1}, R_IMM(0)")
e(f"    R4_S_LOAD_B128 {S_TOK0}, {S_T4}, 0")
e("    R4_S_WAIT_KMCNT 0")

e(f"    G1250_S_BFE_U32 {S_WAVE}, S_TTMP(8), S_LIT32, 0x50019")
e("    R4_V_AND_B32_E32 1, R_IMM(15), 0")
e("    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0")
e("    R4_V_AND_B32_E32 2, R_IMM(1), 2")
e("    R4_V_AND_B32_E32 0, R_IMM(31), 0")

e(f"    R4_S_MOV_B32 {S_T1}, R_IMM(0)")
e(f"    R4_S_CMP_EQ_U32 {S_WIN}, R_IMM(0)")
e("    R4_S_CBRANCH_SCC1 .t0_done")
e(f"    R4_S_ADD_CO_U32 {S_T2}, {S_POS0}, R_IMM(1)")
e(f"    R4_S_CMP_LT_U32 {S_WIN}, {S_T2}")
e("    R4_S_CBRANCH_SCC0 .t0_done")
e(f"    R4_S_SUB_CO_U32 {S_T1}, {S_T2}, {S_WIN}")
e(f"    R4_S_AND_B32 {S_T1}, {S_T1}, R_NEG(16)")
e(".t0_done:")
e(f"    R4_S_ADD_CO_U32 {S_T2}, {S_POS0}, {S_TILEM}")
e(f"    R4_S_SUB_CO_U32 {S_T3}, {S_T2}, {S_T1}")
e(f"    R4_S_ADD_CO_U32 {S_T3}, {S_T3}, R_IMM(63)")
e(f"    R4_S_ADD_CO_U32 {S_T3}, {S_T3}, R_IMM(64)")
e(f"    R4_S_LSHR_B32   {S_T3}, {S_T3}, R_IMM(7)")
e(f"    R4_S_ADD_CO_U32 {S_T4}, {S_T3}, {S_T0}")
e(f"    R4_S_SUB_CO_U32 {S_T4}, {S_T4}, R_IMM(1)")
e(f"    R4_S_MOV_B32 {S_T5}, R_IMM(0)")
e(f"    R4_S_MOV_B32 {S_P0}, R_IMM(0)")
e("    R4_S_MOV_B32 57, R_IMM(15)")
e(".div_cps:")
e(f"    R4_S_LSHL_B32 {S_P0}, {S_P0}, R_IMM(1)")
e(f"    R4_S_LSHR_B32 {S_TCUR}, {S_T4}, 57")
e(f"    R4_S_AND_B32  {S_TCUR}, {S_TCUR}, R_IMM(1)")
e(f"    R4_S_OR_B32   {S_P0}, {S_P0}, {S_TCUR}")
e(f"    R4_S_CMP_GE_U32 {S_P0}, {S_T0}")
e("    R4_S_CBRANCH_SCC0 .div_cps_ns")
e(f"    R4_S_SUB_CO_U32 {S_P0}, {S_P0}, {S_T0}")
e(f"    R4_S_LSHL_B32 {S_TCUR}, R_IMM(1), 57")
e(f"    R4_S_OR_B32   {S_T5}, {S_T5}, {S_TCUR}")
e(".div_cps_ns:")
e("    R4_S_CMP_EQ_U32 57, R_IMM(0)")
e("    R4_S_CBRANCH_SCC1 .div_cps_done")
e("    R4_S_SUB_CO_U32 57, 57, R_IMM(1)")
e("    R4_S_BRANCH .div_cps")
e(".div_cps_done:")
e(f"    R4_S_MUL_I32 {S_T4}, {S_SPLIT}, {S_T5}")
e(f"    R4_S_LSHL_B32 {S_T4}, {S_T4}, R_IMM(7)")
e(f"    R4_S_ADD_CO_U32 {S_A0}, {S_T1}, {S_T4}")
e(f"    R4_S_LSHL_B32 {S_T5}, {S_T5}, R_IMM(7)")
e(f"    R4_S_ADD_CO_U32 {S_A1}, {S_A0}, {S_T5}")
e(f"    G1250_S_MIN_U32 {S_A1}, {S_A1}, {S_T2}")
e(f"    R4_S_MOV_B32 {S_NITER}, R_IMM(0)")
e(f"    R4_S_CMP_LT_U32 {S_A0}, {S_T2}")
e("    R4_S_CBRANCH_SCC0 .niter_done")
e(f"    R4_S_SUB_CO_U32 {S_NITER}, {S_A1}, {S_A0}")
e(f"    R4_S_ADD_CO_U32 {S_NITER}, {S_NITER}, R_IMM(63)")
e(f"    R4_S_ADD_CO_U32 {S_NITER}, {S_NITER}, R_IMM(64)")
e(f"    R4_S_LSHR_B32   {S_NITER}, {S_NITER}, R_IMM(7)")
e(".niter_done:")

for r in range(ACC_O, ACC_O + 64):
    e(f"    R4_V_MOV_B32_E32 {r}, R_IMM(0)")
e(f"    R4_S_MOV_B32_LIT {S_T0}, 0xFF800000")
e(f"    R4_V_MOV_B32_E32 {V_M}, {S_T0}")
e(f"    R4_V_MOV_B32_E32 {V_L}, R_IMM(0)")
e(f"    R4_V_MOV_B32_E32 {V_PSC}, R_IMM(0)")

e(f"    R4_S_CMP_EQ_U32 {S_NITER}, R_IMM(0)")
e("    R4_S_CBRANCH_SCC1 .epilogue")

e(f"    R4_V_MOV_B32_E32 {V_M}, {S_NEG1E30}")

e(f"    R4_S_MOV_B32 {S_WIN_MAX}, R_IMM(0)")
e(f"    R4_S_CMP_EQ_U32 {S_WIN}, R_IMM(0)")
e("    R4_S_CBRANCH_SCC1 .winmax_done")
e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_POS0}, {S_TILEM}")
e(f"    R4_S_CMP_LT_U32 {S_WIN}, {S_T0}")
e("    R4_S_CBRANCH_SCC0 .winmax_done")
e(f"    R4_S_SUB_CO_U32 {S_WIN_MAX}, {S_T0}, {S_WIN}")
e(".winmax_done:")

e(f"    R4_S_MUL_I32 {S_T0}, {S_SLOT}, {S_MPR}")
e(f"    R4_S_LSHL_B32 {S_T0}, {S_T0}, R_IMM(2)")
e(f"    R4_S_ADD_CO_U32    {S_BT_ROW},     {S_BT},     {S_T0}")
e(f"    R4_S_ADD_CO_CI_U32 {S_BT_ROW + 1}, {S_BT + 1}, R_IMM(0)")
e(f"    R4_S_SUB_CO_U32 {S_LASTPG}, {S_A1}, R_IMM(1)")
e(f"    R4_S_LSHR_B32   {S_LASTPG}, {S_LASTPG}, R_IMM(4)")

e(f"    R4_S_MOV_B32     {S_D0},     R_IMM(1)")
e(f"    R4_S_MOV_B32_LIT {S_D1},     0x{TDM_DW0_PAD128_16:08x}")
e(f"    R4_S_MOV_B32_LIT {S_D1 + 1}, {256 << 16}")
e(f"    R4_S_MOV_B32_LIT {S_D1 + 2}, {16 << 16}")
e(f"    R4_S_MOV_B32_LIT {S_D1 + 3}, {128 << 16}")
e(f"    R4_S_MOV_B32_LIT {S_D1 + 4}, 16")
e(f"    R4_S_MOV_B32_LIT {S_D1 + 5}, 256")
e(f"    R4_S_MOV_B32     {S_D1 + 6}, R_IMM(0)")
e(f"    R4_S_MOV_B32     {S_D1 + 7}, R_IMM(0)")

e(f"    R4_S_MOV_B32_LIT {S_T0}, {KV_STR}")
e(f"    R4_V_MUL_LO_U32 3, R_VSRC(1), {S_T0}")
e("    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 2")
e("    R4_V_ADD_NC_U32_E32 3, R_VSRC(3), 11")
e("    R4_V_AND_B32_E32 11, R_IMM(3), 0")
e("    R4_V_LSHRREV_B32_E32 12, R_IMM(1), 0")
e("    R4_V_AND_B32_E32 12, R_IMM(4), 12")
e("    R4_V_OR_B32_E32  11, R_VSRC(11), 12")
e(f"    R4_V_MUL_LO_U32 4, R_VSRC(11), {S_T0}")
e("    R4_V_AND_B32_E32 11, R_IMM(4), 0")
e("    R4_V_LSHLREV_B32_E32 11, R_IMM(1), 11")
e("    R4_V_ADD_NC_U32_E32 4, R_VSRC(4), 11")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {16 * KV_STR}")
e(f"    R4_V_MUL_LO_U32 11, R_VSRC(2), {S_T0}")
e("    R4_V_ADD_NC_U32_E32 4, R_VSRC(4), 11")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {OFF_V}")
e(f"    R4_V_ADD_NC_U32_E32 4, {S_T0}, 4")

e("    R4_V_LSHLREV_B32_E32 11, R_IMM(5), 2")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {OFF_KS}")
e(f"    R4_V_ADD_NC_U32_E32 5, {S_T0}, 11")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {OFF_VS}")
e(f"    R4_V_ADD_NC_U32_E32 6, {S_T0}, 11")

e(f"    R4_S_MOV_B32_LIT {S_T0}, {OFF_KS}")
e(f"    R4_S_MOV_B32_LIT {S_T1}, {OFF_VS}")
e("    R4_V_CMP_EQ_U32_E32 R_IMM(0), 2")
e(f"    R4_V_MOV_B32_E32 7, {S_T0}")
e(f"    R4_V_CNDMASK_B32_E32 7, {S_T1}, 7")
e(f"    R4_S_LSHL_B32 {S_T0}, {S_WAVE}, R_IMM(6)")
e(f"    R4_V_ADD_NC_U32_E32 7, {S_T0}, 7")
e("    R4_V_LSHLREV_B32_E32 11, R_IMM(2), 1")
e("    R4_V_ADD_NC_U32_E32 7, R_VSRC(7), 11")

emit_kv_load(0, S_A0)

e(f"    R4_S_MOV_B32_LIT {S_T0}, {Q_ROWS_WAVE}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_WAVE}, {S_T0}")
e(f"    R4_V_ADD_NC_U32_E32 11, {S_T0}, 1")
e("    R4_V_LSHRREV_B32_E32 8, R_IMM(3), 11")
e("    R4_V_AND_B32_E32 9, R_IMM(7), 11")
e(f"    R4_S_SUB_CO_U32 {S_T1}, {S_TILEM}, R_IMM(1)")
e(f"    G1250_V_MIN_U32_E32 10, {S_T1}, 8")
e(f"    R4_V_ADD_NC_U32_E32 10, {S_TOK0}, 10")
e("    R4_V_LSHLREV_B32_E32 10, R_IMM(4), 10")
e(f"    R4_S_LSHL_B32 {S_T1}, {S_KVH}, R_IMM(3)")
e(f"    R4_V_ADD_NC_U32_E32 9, {S_T1}, 9")
e("    R4_V_ADD_NC_U32_E32 10, R_VSRC(10), 9")
e("    R4_V_LSHLREV_B32_E32 12, R_IMM(9), 10")
e("    R4_V_LSHRREV_B32_E32 13, R_IMM(23), 10")
e("    R4_V_LSHLREV_B32_E32 11, R_IMM(6), 2")
e("    R4_V_MOV_B32_E32 14, R_VSRC(11)")
e("    R4_V_MOV_B32_E32 15, R_IMM(0)")
e("    G1250_V_ADD_NC_U64_E32 12, R_VSRC(12), 14")
e(f"    R4_V_MOV_B32_E32 14, {S_Q}")
e(f"    R4_V_MOV_B32_E32 15, {S_Q + 1}")
e("    G1250_V_ADD_NC_U64_E32 12, R_VSRC(12), 14")
e(WAIT_VA_VDST0)
for h in range(4):
    for g in range(4):
        e(f"    G1250_GLOBAL_LOAD_B128 {32 + h * 16 + g * 4}, 12, S_NULL, {h * 128 + g * 16}")
e("    R4_S_WAIT_LOADCNT 0")
e(f"    R4_V_MOV_B32_E32 {V_SCR}, {S_CATT}")
for k in range(0, 64, 2):
    emit_pk_bcast_mul(32 + k, V_SCR, 32 + k)
e(f"    R4_V_MOV_B32_E32 {V_SCR + 1}, R_IMM(0)")
for k in range(0, 64, 2):
    emit_max3_abs(V_SCR + 1, V_SCR + 1, 32 + k, 32 + k + 1)
emit_x16(V_SCR + 2, V_SCR + 1)
emit_max_num(V_SCR + 1, V_SCR + 1, V_SCR + 2)
e(f"    R4_V_MUL_F32_E32 {V_QSC}, {S_INV440}, {V_SCR + 1}")
e(f"    R4_V_RCP_F32_E32 {V_SCR + 2}, R_VSRC({V_SCR + 1})")
e(f"    R4_V_MUL_F32_E32 {V_SCR + 2}, {S_F440}, {V_SCR + 2}")
e(f"    G1250_V_CMP_EQ_F32_E32 R_IMM(0), {V_SCR + 1}")
e(f"    R4_V_MOV_B32_E32 {V_SCR + 3}, R_F1")
e(f"    R4_V_CNDMASK_B32_E32 {V_QSC}, R_VSRC({V_QSC}), {V_SCR + 3}")
e(f"    R4_V_CNDMASK_B32_E32 {V_SCR + 2}, R_VSRC({V_SCR + 2}), {V_SCR + 3}")
for k in range(0, 64, 2):
    emit_pk_bcast_mul(32 + k, V_SCR + 2, 32 + k)
for r in range(16):
    k = r * 4
    emit_cvt_pk_fp8_lo(V_Q + r, 32 + k, 32 + k + 1)
for r in range(16):
    k = r * 4
    emit_cvt_pk_fp8_hi(V_Q + r, 32 + k + 2, 32 + k + 3)

e("    G1250_S_WAIT_TENSORCNT 0")
e("    G1250_S_WAIT_ASYNCCNT 0")
e("    G1250_S_BARRIER_SIGNAL R_NEG(1)")
e("    G1250_S_BARRIER_WAIT 0xffff")

e(f"    R4_S_MOV_B32 {S_IT}, R_IMM(0)")
e(f"    R4_S_MOV_B32 {S_TCUR}, {S_A0}")
e(f"    R4_S_CMP_LT_U32 R_IMM(1), {S_NITER}")
e("    R4_S_CBRANCH_SCC0 .pro_notdm1")
e(f"    R4_S_ADD_CO_U32 {S_T4}, {S_TCUR}, R_IMM(64)")
e(f"    R4_S_ADD_CO_U32 {S_T4}, {S_T4}, R_IMM(64)")
emit_kv_load(1, S_T4)
e(".pro_notdm1:")

emit_qk_ks_rowmax(3, 5, "pro")
emit_finish_rowmax_and_rescale("pro", rescale_o=False)
emit_softmax_only(6)

e(f"    R4_S_CMP_EQ_U32 {S_NITER}, R_IMM(1)")
e("    R4_S_CBRANCH_SCC1 .pro_is_last")
emit_quant_p_and_split_bar(do_split_bar=True)
e(f"    R4_S_MOV_B32 {S_IT}, R_IMM(1)")
e(f"    R4_S_ADD_CO_U32 {S_TCUR}, {S_TCUR}, R_IMM(64)")
e(f"    R4_S_ADD_CO_U32 {S_TCUR}, {S_TCUR}, R_IMM(64)")
e("    R4_S_BRANCH .kv1")

e(".pro_is_last:")
emit_quant_p_and_split_bar(do_split_bar=False)
e("    R4_S_BRANCH .pv_tail_0")

for st_qk in (1, 2, 0):
    st_pv = (st_qk + 2) % 3
    st_tdm = (st_qk + 1) % 3
    e(f".kv{st_qk}:")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_IT}, R_IMM(1)")
    e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NITER}")
    e(f"    R4_S_CBRANCH_SCC0 .notdm_{st_qk}")
    e(f"    R4_S_ADD_CO_U32 {S_T4}, {S_TCUR}, R_IMM(64)")
    e(f"    R4_S_ADD_CO_U32 {S_T4}, {S_T4}, R_IMM(64)")
    emit_kv_load(st_tdm, S_T4)
    e(f".notdm_{st_qk}:")

    if st_qk == 0:
        k_base_v, ks_base_v, vs_base_v = 3, 5, 6
    else:
        e(f"    R4_S_MOV_B32_LIT {S_T0}, {st_qk * STAGE}")
        e(f"    R4_V_ADD_NC_U32_E32 11, {S_T0}, 3")
        e(f"    R4_V_ADD_NC_U32_E32 13, {S_T0}, 5")
        e(f"    R4_V_ADD_NC_U32_E32 14, {S_T0}, 6")
        k_base_v, ks_base_v, vs_base_v = 11, 13, 14
    if st_pv == 0:
        v_base_pv = 4
    else:
        e(f"    R4_S_MOV_B32_LIT {S_T0}, {st_pv * STAGE}")
        e(f"    R4_V_ADD_NC_U32_E32 12, {S_T0}, 4")
        v_base_pv = 12
    e(WAIT_VA_VDST0)

    emit_qk_ks_rowmax(k_base_v, ks_base_v, f"s{st_qk}")
    emit_finish_rowmax_and_rescale(f"s{st_qk}", rescale_o=True)
    emit_pv_and_softmax_overlapped(v_base_pv, vs_base_v)

    e(f"    R4_S_ADD_CO_U32 {S_IT}, {S_IT}, R_IMM(1)")
    e(f"    R4_S_CMP_LT_U32 {S_IT}, {S_NITER}")
    e(f"    R4_S_CBRANCH_SCC0 .last_{st_qk}")
    e(f"    R4_S_ADD_CO_U32 {S_TCUR}, {S_TCUR}, R_IMM(64)")
    e(f"    R4_S_ADD_CO_U32 {S_TCUR}, {S_TCUR}, R_IMM(64)")
    emit_quant_p_and_split_bar(do_split_bar=True)
e("    R4_S_BRANCH .kv1")

for st_end in (0, 1, 2):
    e(f".last_{st_end}:")
    emit_quant_p_and_split_bar(do_split_bar=False)
    e(f".pv_tail_{st_end}:")
    if st_end == 0:
        v_base_tail = 4
    else:
        e(f"    R4_S_MOV_B32_LIT {S_T0}, {st_end * STAGE}")
        e(f"    R4_V_ADD_NC_U32_E32 12, {S_T0}, 4")
        e(WAIT_VA_VDST0)
        v_base_tail = 12
    emit_pv_only(v_base_tail)
    e("    R4_S_BRANCH .epilogue")

# ---- Epilogue ----
e(".epilogue:")
e(f"    R4_S_CMP_EQ_U32 {S_NSPLITS}, R_IMM(0)")
e("    R4_S_CBRANCH_SCC1 .epi_fused")

e(f"    R4_S_MUL_I32 {S_T0}, {S_SPLIT}, {S_MTOT}")
e(f"    R4_S_MOV_B32_LIT {S_T1}, {Q_ROWS_WAVE}")
e(f"    R4_S_MUL_I32 {S_T1}, {S_WAVE}, {S_T1}")
e(f"    R4_V_ADD_NC_U32_E32 11, {S_T1}, 1")
e("    R4_V_LSHRREV_B32_E32 8, R_IMM(3), 11")
e("    R4_V_AND_B32_E32 9, R_IMM(7), 11")
e(f"    R4_V_CMP_GT_U32_E32 {S_TILEM}, 8")
e("    R4_S_AND_SAVEEXEC_B32 68, S_VCC_LO")
e(f"    R4_S_ADD_CO_U32 {S_T2}, {S_T0}, {S_TOK0}")
e(f"    R4_V_ADD_NC_U32_E32 8, {S_T2}, 8")
e("    R4_V_LSHLREV_B32_E32 8, R_IMM(4), 8")
e(f"    R4_S_LSHL_B32 {S_T2}, {S_KVH}, R_IMM(3)")
e(f"    R4_V_ADD_NC_U32_E32 9, {S_T2}, 9")
e("    R4_V_ADD_NC_U32_E32 8, R_VSRC(8), 9")
e("    R4_V_LSHLREV_B32_E32 12, R_IMM(9), 8")
e("    R4_V_LSHRREV_B32_E32 13, R_IMM(23), 8")
e("    R4_V_LSHLREV_B32_E32 11, R_IMM(5), 2")
e("    R4_V_MOV_B32_E32 14, R_VSRC(11)")
e("    R4_V_MOV_B32_E32 15, R_IMM(0)")
e("    G1250_V_ADD_NC_U64_E32 12, R_VSRC(12), 14")
e(f"    R4_V_MOV_B32_E32 14, {S_O}")
e(f"    R4_V_MOV_B32_E32 15, {S_O + 1}")
e("    G1250_V_ADD_NC_U64_E32 12, R_VSRC(12), 14")
e(WAIT_VA_VDST0)
for dt in range(8):
    r = ACC_O + dt * 8
    e(f"    G1250_GLOBAL_STORE_B128 12, {r},     S_NULL, {dt * 64}")
    e(f"    G1250_GLOBAL_STORE_B128 12, {r + 4}, S_NULL, {dt * 64 + 16}")
e(WAIT_VM_VSRC0)
e("    R4_V_CMP_EQ_U32_E32 R_IMM(0), 2")
e("    R4_S_AND_SAVEEXEC_B32 69, S_VCC_LO")
e("    R4_V_LSHLREV_B32_E32 12, R_IMM(3), 8")
e("    R4_V_LSHRREV_B32_E32 13, R_IMM(29), 8")
e(f"    R4_V_MOV_B32_E32 14, {S_ML}")
e(f"    R4_V_MOV_B32_E32 15, {S_ML + 1}")
e("    G1250_V_ADD_NC_U64_E32 12, R_VSRC(12), 14")
e(f"    R4_V_MOV_B32_E32 {V_TREE},     R_VSRC({V_M})")
e(f"    R4_V_MOV_B32_E32 {V_TREE + 1}, R_VSRC({V_L})")
e(WAIT_VA_VDST0)
e(f"    G1250_GLOBAL_STORE_B64 12, {V_TREE}, S_NULL, 0")
e(WAIT_VM_VSRC0)
e("    R4_S_MOV_B32 S_EXEC_LO, 68")
e("    R4_S_WAIT_STORECNT 0")
e("    R4_S_ENDPGM")

e(".epi_fused:")
e(f"    R4_S_MOV_B32_LIT {S_T1}, {Q_ROWS_WAVE}")
e(f"    R4_S_MUL_I32 {S_T1}, {S_WAVE}, {S_T1}")
e(f"    R4_V_ADD_NC_U32_E32 11, {S_T1}, 1")
e("    R4_V_LSHRREV_B32_E32 8, R_IMM(3), 11")
e("    R4_V_AND_B32_E32 9, R_IMM(7), 11")
e(f"    R4_V_CMP_GT_U32_E32 {S_TILEM}, 8")
e("    R4_S_AND_SAVEEXEC_B32 68, S_VCC_LO")
e(f"    R4_V_RCP_F32_E32 {V_SCR}, R_VSRC({V_L})")
e(f"    R4_V_ADD_NC_U32_E32 8, {S_TOK0}, 8")
e("    R4_V_LSHLREV_B32_E32 8, R_IMM(4), 8")
e(f"    R4_S_LSHL_B32 {S_T2}, {S_KVH}, R_IMM(3)")
e(f"    R4_V_ADD_NC_U32_E32 9, {S_T2}, 9")
e("    R4_V_ADD_NC_U32_E32 8, R_VSRC(8), 9")
e("    R4_V_LSHLREV_B32_E32 12, R_IMM(8), 8")
e("    R4_V_LSHRREV_B32_E32 13, R_IMM(24), 8")
e("    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 2")
e("    R4_V_MOV_B32_E32 14, R_VSRC(11)")
e("    R4_V_MOV_B32_E32 15, R_IMM(0)")
e("    G1250_V_ADD_NC_U64_E32 12, R_VSRC(12), 14")
e(f"    R4_V_MOV_B32_E32 14, {S_O}")
e(f"    R4_V_MOV_B32_E32 15, {S_O + 1}")
e("    G1250_V_ADD_NC_U64_E32 12, R_VSRC(12), 14")
e(WAIT_VA_VDST0)
for dt in range(8):
    r = ACC_O + dt * 8
    dst = V_TREE + (dt & 1) * 4
    if dt >= 2:
        e(WAIT_VM_VSRC0)
    for v in range(0, 8, 2):
        emit_pk_bcast_mul(r + v, V_SCR, r + v)
    e(f"    G1250_V_CVT_PK_BF16_F32 {dst + 0}, R_VSRC({r + 0}), R_VSRC({r + 1})")
    e(f"    G1250_V_CVT_PK_BF16_F32 {dst + 1}, R_VSRC({r + 2}), R_VSRC({r + 3})")
    e(f"    G1250_V_CVT_PK_BF16_F32 {dst + 2}, R_VSRC({r + 4}), R_VSRC({r + 5})")
    e(f"    G1250_V_CVT_PK_BF16_F32 {dst + 3}, R_VSRC({r + 6}), R_VSRC({r + 7})")
    e(WAIT_VA_VDST0)
    e(f"    G1250_GLOBAL_STORE_B128 12, {dst}, S_NULL, {dt * 32}")
e(WAIT_VM_VSRC0)
e("    R4_S_MOV_B32 S_EXEC_LO, 68")
e("    R4_S_WAIT_STORECNT 0")
e("    R4_S_ENDPGM")
e("    times 4096 dd 0xBF800000")

OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / f"{NAME}.asm").write_text("\n".join(out) + "\n")
(OUT_DIR / f"{NAME}.inc").write_text(
    f"%define {NAME.upper()}_BLOCK_X {NW * 32}\n"
    f"%define {NAME.upper()}_LDS {LDS}\n"
    f"%define {NAME.upper()}_KARG_SIZE 112\n"
    f"%define {NAME.upper()}_VGPRS {VGPRS}\n"
)
print(f"Generated {NAME}: BQ={BQ} NW={NW} NST={NST} VGPRS={VGPRS} LDS={LDS} PRIO={PRIO}")
