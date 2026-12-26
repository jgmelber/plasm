#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gen_attn_pf_bf16.py: gfx1250 Ergo prefill attention with BF16 compute (AgentX rule: attention computes in BF16,
KV may be FP8). Same ABI, tiles, splits and LDS pipeline (TDM, 3 stages of 128 keys) as gen_attn_pf_v5_pk8.py.

Math per 128-key tile, 16 query rows per wave:
  Q_bf16 = bf16(q)                                          (once, prologue)
  S      = (Q_bf16 . K_e4m3->bf16) * ks * C_ATT             (v_wmma_f32_16x16x32_bf16, f32 accumulate; e4m3 is exact in bf16)
  p      = exp2(S - m), l += sum p                          (f32)
  O      = O * alpha + bf16(p * vs) . V_e4m3->bf16          (v_wmma_f32_16x16x32_bf16 accumulating in O)
FP8 K/V stay FP8 in HBM and LDS; v_cvt_scale_pk8_bf16_fp8 (scale 2^0) converts fragments in registers.

Usage: gen_attn_pf_bf16.py <out_dir> <name>
"""

import sys
from pathlib import Path

OUT_DIR = Path(sys.argv[1])
NAME = sys.argv[2]
PRIO = "--prio" in sys.argv
import os

ABL = set(
    os.environ.get("ABL", "").split(",")
)  # timing ablations only (wrong results): nocvt, nosm, nowmma, nokcvt, novcvt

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

V_Q = 16  # Q bf16: 4 k-groups x 8 VGPRs (slot j of group w <-> d = 32 w + 16 half + j)
V_F = [48, 52, 56, 60]  # fp8 staging ring (K: ds_load_b128; V: 2x ds_load_tr8_b64)
V_B = [64, 72, 112, 120]  # bf16 fragment ring (WMMA A operand)
V_KS = 80  # ks (QK) / vs (PV) of 2 x 16 keys: 16 VGPRs
V_TREE = 96  # 4-way rowmax / 8-way row-sum accumulators
V_QSC = 104  # C_ATT
V_M = 105
V_L = 106
V_E8 = 107  # 0x7F7F7F7F: E8M0 scale 2^0 for v_cvt_scale_pk8_bf16_fp8
V_SCR = 108  # 108..111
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


def emit_kv_load(st, t_sgpr):
    if "notdm" in ABL:
        return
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
    e(WAIT_VM_VSRC0)


# ---------------------------------------------------------------------------------------------
# BF16-compute inner loop (no deferred PV): per 128-key tile
#   QK : 32x v_wmma_f32_16x16x32_bf16 (S[kt] (+)= K_bf16[kt, w] . Q_bf16[w]); K fp8 -> bf16 in registers
#   S *= ks, rowmax, rescale O by alpha
#   PV : per 32-key group w: softmax(S[2w], S[2w+1]) -> P_bf16[w] (in place), 8x WMMA O[dt] += V_bf16[w, dt] . P[w]
#        softmax(w+1) VALU interleaved with the WMMAs of group w
# ---------------------------------------------------------------------------------------------
class DSQ:
    """In-order LDS completion tracker: need(tag) emits the smallest s_wait_dscnt that retires tag."""

    def __init__(self):
        self.q = []

    def issue(self, tag):
        self.q.append(tag)

    def need(self, tag):
        if tag not in self.q:
            return
        i = self.q.index(tag)
        after = len(self.q) - i - 1
        if "nods" not in ABL:
            e(f"    R4_S_WAIT_DSCNT {after}")
        self.q = self.q[i + 1 :]

    def drain(self):
        if self.q:
            e("    R4_S_WAIT_DSCNT 0")
        self.q = []


DS = DSQ()


def wmma_bf16(vd, va, vb, vc=None):
    if "nowmma" in ABL:
        return
    src2 = 0x80 if vc is None else 256 + vc
    e(f"    dd 0x{0xCC620000 | vd:08x}, 0x{0x18000000 | (src2 << 18) | ((256 + vb) << 9) | (256 + va):08x}")


def cvt8(vdst, vsrc, kind=""):
    if "nocvt" in ABL or (kind and ("no" + kind + "cvt") in ABL):
        return
    e(f"    G1250_V_CVT_SCALE_PK8_BF16_FP8 {vdst}, R_VSRC({vsrc}), R_VSRC({V_E8})")


def cvt_bf16(vdst, a, b):
    e(f"    G1250_V_CVT_PK_BF16_F32 {vdst}, R_VSRC({a}), R_VSRC({b})")


QK_STEPS = [(j, w, 2 * j + h) for j in range(4) for w in range(4) for h in range(2)]


def emit_ks_load(ksb, j):
    for h in range(2):
        kt = 2 * j + h
        e(f"    R4_DS_LOAD_B128 {V_KS + 8 * h},     {ksb}, {kt * 64}")
        e(f"    R4_DS_LOAD_B128 {V_KS + 8 * h + 4}, {ksb}, {kt * 64 + 16}")
    DS.issue(("ks", j))


def emit_ks_apply(j):
    DS.need(("ks", j))
    for h in range(2):
        s0 = S_BASE + (2 * j + h) * 8
        for v in range(0, 8, 2):
            emit_pk_mul(s0 + v, s0 + v, V_KS + 8 * h + v)
    for h in range(2):
        s0 = S_BASE + (2 * j + h) * 8
        for i, v in enumerate(range(0, 8, 2)):
            emit_max3(V_TREE + i, V_TREE + i, s0 + v, s0 + v + 1)


def emit_qk(kb, ksb, tag):
    e(f"; ---- QK {tag}")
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

    for i in range(4):
        e(f"    R4_V_MOV_B32_E32 {V_TREE + i}, {S_NEG1E30}")

    def kload(n):
        j, w, kt = QK_STEPS[n]  # noqa: RUF059
        if "nods" not in ABL:
            e(f"    R4_DS_LOAD_B128 {V_F[n % 4]}, {kb}, {kt * 16 * KV_STR + w * 32}")
        DS.issue(("k", n))

    def kcvt(n):
        DS.need(("k", n))
        cvt8(V_B[n % 4], V_F[n % 4], "k")
        cvt8(V_B[n % 4] + 4, V_F[n % 4] + 2, "k")

    kload(0)
    kload(1)
    kload(2)
    kcvt(0)
    for n in range(32):
        j, w, kt = QK_STEPS[n]
        if n + 3 < 32:
            kload(n + 3)
        sd = S_BASE + kt * 8
        wmma_bf16(sd, V_B[n % 4], V_Q + 8 * w, None if w == 0 else sd)
        if n + 1 < 32:
            kcvt(n + 1)
        if n % 8 == 2 and n >= 8:
            emit_ks_apply(j - 1)
        if n % 8 == 3:
            emit_ks_load(ksb, j)
    emit_ks_apply(3)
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


def emit_finish_rowmax_and_rescale(tag):
    emit_max_num(V_TREE + 0, V_TREE + 0, V_TREE + 2)
    emit_max_num(V_TREE + 1, V_TREE + 1, V_TREE + 3)
    emit_max_num(V_SCR, V_TREE + 0, V_TREE + 1)
    emit_x16(V_SCR + 1, V_SCR)
    emit_max_num(V_SCR, V_SCR, V_SCR + 1)
    e(f"    R4_V_MUL_F32_E32 {V_SCR}, R_VSRC({V_SCR}), {V_QSC}")
    emit_max_num(V_SCR + 1, V_M, V_SCR)
    e(f"    G1250_V_CMP_EQ_F32_E32 R_VSRC({V_M}), {V_SCR + 1}")
    e("    R4_S_CMP_EQ_U32 S_VCC_LO, R_NEG(1)")
    e(f"    R4_S_CBRANCH_SCC1 .skip_resc_{tag}")
    e(f"    R4_V_SUB_F32_E32 {V_SCR}, R_VSRC({V_M}), {V_SCR + 1}")
    e(f"    R4_V_EXP_F32_E32 {V_SCR}, R_VSRC({V_SCR})")
    e(f"    R4_V_MOV_B32_E32 {V_M}, R_VSRC({V_SCR + 1})")
    e(f"    R4_V_MUL_F32_E32 {V_L}, R_VSRC({V_L}), {V_SCR}")
    for d in range(0, 64, 2):
        emit_pk_bcast_mul(ACC_O + d, V_SCR, ACC_O + d)
    e(f".skip_resc_{tag}:")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x80000000")
    e(f"    R4_V_XOR_B32_E32 {V_SCR + 2}, {S_T0}, {V_SCR + 1}")
    for r in range(8):
        e(f"    R4_V_MOV_B32_E32 {V_TREE + r}, R_IMM(0)")


def softmax_ops(w):
    """VALU ops turning S[2w], S[2w+1] (f32, *ks) into P_bf16[w] (8 VGPRs at S_BASE + 16 w); vs in V_KS."""
    ops = []
    for h in range(2):
        s0 = S_BASE + (2 * w + h) * 8
        for v in range(0, 8, 2):
            ops.append(("v", lambda s0=s0, v=v: emit_pk_fma_scale_shift(s0 + v, V_QSC, s0 + v, V_SCR + 2)))
    for h in range(2):
        s0 = S_BASE + (2 * w + h) * 8
        for k in range(8):
            ops.append(("v", lambda s0=s0, k=k: e(f"    R4_V_EXP_F32_E32 {s0 + k}, R_VSRC({s0 + k})")))
    for h in range(2):
        s0 = S_BASE + (2 * w + h) * 8
        for v in range(0, 8, 2):
            ops.append(("v", lambda s0=s0, v=v: emit_pk_add(V_TREE + v, V_TREE + v, s0 + v)))
    ops.append(("vs", w))
    for h in range(2):
        s0 = S_BASE + (2 * w + h) * 8
        for v in range(0, 8, 2):
            ops.append(("v", lambda s0=s0, h=h, v=v: emit_pk_mul(s0 + v, s0 + v, V_KS + 8 * h + v)))
    p0 = S_BASE + 16 * w
    for i in range(8):
        ops.append(("v", lambda p0=p0, i=i: cvt_bf16(p0 + i, p0 + 2 * i, p0 + 2 * i + 1)))
    return ops


def run_ops(ops):
    if "nosm" in ABL:
        ops = [o for o in ops if o[0] == "vs"]
    for kind, f in ops:
        if kind == "vs":
            DS.need(("vs", f))
        else:
            f()


def emit_vs_load(vsb, w):
    for h in range(2):
        kt = 2 * w + h
        e(f"    R4_DS_LOAD_B128 {V_KS + 8 * h},     {vsb}, {kt * 64}")
        e(f"    R4_DS_LOAD_B128 {V_KS + 8 * h + 4}, {vsb}, {kt * 64 + 16}")
    DS.issue(("vs", w))


PV_STEPS = [(w, dt) for w in range(4) for dt in range(8)]


def emit_pv(vb, vsb, tag):
    e(f"; ---- softmax + PV {tag}")
    run_ops(softmax_ops(0))

    def vload(n):
        w, dt = PV_STEPS[n]
        if "nods" not in ABL:
            emit_ds_tr8(V_F[n % 4], vb, (32 * w) * KV_STR + dt * 16)
            emit_ds_tr8(V_F[n % 4] + 2, vb, (32 * w + 16) * KV_STR + dt * 16)
        DS.issue(("v", n))

    def vcvt(n):
        DS.need(("v", n))
        cvt8(V_B[n % 4], V_F[n % 4], "v")
        cvt8(V_B[n % 4] + 4, V_F[n % 4] + 2, "v")

    vload(0)
    vload(1)
    vload(2)
    vcvt(0)
    pending = []
    for n in range(32):
        w, dt = PV_STEPS[n]
        if dt == 0 and w + 1 < 4:
            emit_vs_load(vsb, w + 1)
            pending = softmax_ops(w + 1)
        if n + 3 < 32:
            vload(n + 3)
        od = ACC_O + dt * 8
        wmma_bf16(od, V_B[n % 4], S_BASE + 16 * w, od)
        if n + 1 < 32:
            vcvt(n + 1)
        if pending:
            take = -(-len(pending) // (8 - dt))
            run_ops(pending[:take])
            pending = pending[take:]
    DS.drain()
    # l += row sum of this tile's p
    emit_pk_add(V_TREE + 0, V_TREE + 0, V_TREE + 2)
    emit_pk_add(V_TREE + 4, V_TREE + 4, V_TREE + 6)
    emit_pk_add(V_TREE + 0, V_TREE + 0, V_TREE + 4)
    e(f"    R4_V_ADD_F32_E32 {V_SCR}, R_VSRC({V_TREE + 0}), {V_TREE + 1}")
    emit_x16(V_SCR + 3, V_SCR)
    e(f"    R4_V_ADD_F32_E32 {V_SCR}, R_VSRC({V_SCR}), {V_SCR + 3}")
    e(f"    R4_V_ADD_F32_E32 {V_L}, R_VSRC({V_L}), {V_SCR}")


def emit_tile(kb, ksb, vb, vsb, tag):
    e(WAIT_VA_VDST0)
    emit_qk(kb, ksb, tag)
    emit_vs_load(vsb, 0)
    emit_finish_rowmax_and_rescale(tag)
    emit_pv(vb, vsb, tag)


# ---- Emit Kernel ----
e(f"; {NAME}.asm - gfx1250 prefill attention, BF16 compute (FP8 KV converted in registers)")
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
e(f"    R4_S_MOV_B32_LIT {S_T0}, {8 * KV_STR}")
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

# Q f32 (v[32 + 16 w + j] <-> d = 32 w + 16 half + j) -> bf16 Q (v[16 + 8 w + i] = d pair 2i, 2i+1)
for w in range(4):
    for i in range(8):
        cvt_bf16(V_Q + 8 * w + i, 32 + 16 * w + 2 * i, 32 + 16 * w + 2 * i + 1)
e(f"    R4_V_MOV_B32_E32 {V_QSC}, {S_CATT}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x7F7F7F7F")
e(f"    R4_V_MOV_B32_E32 {V_E8}, {S_T0}")

# prologue: tile 0 (TDM'd above) + tile 1 in flight
e(f"    R4_S_MOV_B32 {S_IT}, R_IMM(0)")
e(f"    R4_S_MOV_B32 {S_TCUR}, {S_A0}")
e(f"    R4_S_CMP_LT_U32 R_IMM(1), {S_NITER}")
e("    R4_S_CBRANCH_SCC0 .pro_notdm1")
e(f"    R4_S_ADD_CO_U32 {S_T4}, {S_TCUR}, R_IMM(64)")
e(f"    R4_S_ADD_CO_U32 {S_T4}, {S_T4}, R_IMM(64)")
emit_kv_load(1, S_T4)
e(".pro_notdm1:")

# main loop: iteration t uses stage t % 3; TDM of tile t+2 goes to stage (t+2) % 3 after the barrier
for st in (0, 1, 2):
    e(f".kv{st}:")
    # tile t's own TDM/async parts done (t+1's may be in flight), then all waves' parts via the barrier
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_IT}, R_IMM(1)")
    e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NITER}")
    e(f"    R4_S_CBRANCH_SCC0 .w0_{st}")
    e("    G1250_S_WAIT_TENSORCNT 2")
    e("    G1250_S_WAIT_ASYNCCNT 1")
    e(f"    R4_S_BRANCH .wd_{st}")
    e(f".w0_{st}:")
    e("    G1250_S_WAIT_TENSORCNT 0")
    e("    G1250_S_WAIT_ASYNCCNT 0")
    e(f".wd_{st}:")
    e("    G1250_S_BARRIER_SIGNAL R_NEG(1)")
    e("    G1250_S_BARRIER_WAIT 0xffff")
    st2 = (st + 2) % 3
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_IT}, R_IMM(2)")
    e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NITER}")
    e(f"    R4_S_CBRANCH_SCC0 .notdm_{st}")
    e(f"    R4_S_ADD_CO_U32 {S_T4}, {S_TCUR}, R_IMM(64)")
    e(f"    R4_S_ADD_CO_U32 {S_T4}, {S_T4}, R_IMM(64)")
    e(f"    R4_S_ADD_CO_U32 {S_T4}, {S_T4}, R_IMM(64)")
    e(f"    R4_S_ADD_CO_U32 {S_T4}, {S_T4}, R_IMM(64)")
    emit_kv_load(st2, S_T4)
    e(f".notdm_{st}:")
    if st == 0:
        kb, vb, ksb, vsb = 3, 4, 5, 6
    else:
        e(f"    R4_S_MOV_B32_LIT {S_T0}, {st * STAGE}")
        e(f"    R4_V_ADD_NC_U32_E32 11, {S_T0}, 3")
        e(f"    R4_V_ADD_NC_U32_E32 12, {S_T0}, 4")
        e(f"    R4_V_ADD_NC_U32_E32 13, {S_T0}, 5")
        e(f"    R4_V_ADD_NC_U32_E32 14, {S_T0}, 6")
        kb, vb, ksb, vsb = 11, 12, 13, 14
    emit_tile(kb, ksb, vb, vsb, f"s{st}")
    e(f"    R4_S_ADD_CO_U32 {S_IT}, {S_IT}, R_IMM(1)")
    e(f"    R4_S_ADD_CO_U32 {S_TCUR}, {S_TCUR}, R_IMM(64)")
    e(f"    R4_S_ADD_CO_U32 {S_TCUR}, {S_TCUR}, R_IMM(64)")
    e(f"    R4_S_CMP_LT_U32 {S_IT}, {S_NITER}")
    e("    R4_S_CBRANCH_SCC0 .epilogue")
    if st == 2:
        e("    R4_S_BRANCH .kv0")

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
print(f"Generated {NAME}: BQ={BQ} NW={NW} NST={NST} VGPRS={VGPRS} LDS={LDS} (bf16 compute)")
