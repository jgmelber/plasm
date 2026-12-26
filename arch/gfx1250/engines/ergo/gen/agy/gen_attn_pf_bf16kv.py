#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gen_attn_pf_bf16kv.py: gfx1250 Ergo prefill attention, BF16 compute on a BF16 copy of the (FP8) KV cache.

The engine's dequant pass (k_cb_kv_dequant_bf16_ergo) writes the prefill requests' K/V pages as bf16(e4m3 * scale)
into a scratch pool with its own block table; this kernel then runs pure BF16 attention: no conversions, no ks/vs
multiplies in the inner loop (on gfx1250 v_cvt_scale_pk8_bf16_fp8 costs 4 VALU slots and never overlaps the WMMAs,
so converting per wave cost about as much as the WMMAs themselves).  32 query rows a wave (two WMMA blocks),
8 waves = 32 tokens x 8 heads a WG, 3 LDS stages of 128 keys (K and V rows 256 B + 16 B pad), 1 WG a CU.

Older text (FP8-KV in-register variant, gen_attn_pf_bf16_r32.py) follows for the shared parts:

Same kernel ABI, tile list, split rule and LDS stage layout as gen_attn_pf_v5_pk8.py (block 128 = 4 waves; a WG is a
tile of 16 tokens x 8 heads of one KV head; TDM brings 128 keys a stage, 3 stages).

Math per 128-key tile (one wave, query blocks a and b of 16 rows):
  Q_bf16 = bf16(q)                                   (prologue)
  S      = (Q_bf16 . bf16(K_e4m3)) * ks              v_wmma_f32_16x16x32_bf16, f32 accumulate (e4m3 -> bf16 is exact)
  m'     = max(m, rowmax(S) * C_ATT); p = exp2(S * C_ATT - m'); l = l * 2^(m - m') + sum p
  O      = O * 2^(m - m') + bf16(p * vs) . bf16(V_e4m3)
Why 32 rows: on gfx1250 v_cvt_scale_pk8_bf16_fp8 costs 4 VALU slots (one per output VGPR) and does not overlap the
WMMAs; ds_load_tr8_b64 moves 8 B/lane at ~1 DS op/ns/CU.  Sharing each converted fragment between two query blocks
halves both per WMMA.  512 VGPRs (s_set_vgpr_msb): bank 0 = addresses, Q, K/V rings, O; bank 1 = S and softmax state.

Usage: gen_attn_pf_bf16_r32.py <out_dir> <name>
"""

import os
import sys
from pathlib import Path

OUT_DIR = Path(sys.argv[1])
NAME = sys.argv[2]
ABL = set(os.environ.get("ABL", "").split(","))  # timing ablations only (wrong results)

NB = int(os.environ.get("NB", "2"))  # 16-row blocks a wave: 2 (8 waves, 2 a SIMD) or 4 (4 waves in 1024-VGPR mode)
BQ = int(
    os.environ.get("BQ", "32")
)  # tokens a tile: 32 / 16 / 8 -> 8 / 4 / 2 waves (16 and 8: sliding-window layers on their BF16 KV pool)
NW = BQ * 8 // (16 * NB)
TN, HD, GQA, NKV = 128, 128, 8, 2
NST = 3
ROWS_WAVE = BQ * GQA // NW  # 16 NB
# LDS row strides chosen for conflict-free reads (measured): K ds_load_b128 of 16 rows wants 272 B (68 dwords:
# 16 rows x 4 banks tile the 64 banks); V ds_load_tr16_b128 (8-lane groups at d and d+8 on the same 8 rows) wants
# 288 B (72 dwords: rows 8 banks apart, so the d+8 group falls in the gaps) -- 0.43 -> 0.68 DS ops/ns per CU.
KV_STR = 272  # K: bf16 row (256 B) + 16 B pad
V_STR = int(os.environ.get("V_STR", "288"))  # V: bf16 row + 32 B pad
OFF_K = 0
OFF_V = OFF_K + TN * KV_STR
STAGE = OFF_V + TN * V_STR  # 71680
LDS = NST * STAGE + int(os.environ.get("LDS_EXTRA", "0"))
TDM_DW0_PAD256_16 = 0x07500000  # u8 elements, 16 B pad every 256 B
TDM_DW0_PAD256_32 = 0x0F500000  # u8 elements, 32 B pad every 256 B
PAGE_SHIFT = 13  # bf16 page: 16 tokens x 2 kv heads x 256 B

# ---- VGPRs (absolute numbers; >= 256 is bank 1)
V_LANE, V_ROW, V_HALF = 0, 1, 2
V_KB0, V_VB0, V_KSB0, V_VSB0, V_ASYNC = 3, 4, 5, 6, 7
Q_ = [16, 48]  # Q bf16 of blocks a, b: 4 k-groups x 8 VGPRs (slot j of group w <-> d = 32 w + 16 half + j)
NRING = int(os.environ.get("NRING", "6"))  # slots in bank 1 (NRING > 6) give wrong results: keep the ring in bank 0
RING_ALL = [80 + 8 * i for i in range(6)] + [432 + 8 * i for i in range(10)]  # bank 0 80..127, bank 1 432..511
QHI = int(os.environ.get("QHI", "0"))  # 1: Q in bank 1 (432..495; only WMMA reads it), ring in bank 0 16..127
if QHI:
    Q_ = [432, 464]
    RING_ALL = [16 + 8 * i for i in range(14)]
    assert NRING <= 14
V_B = RING_ALL[:NRING]  # bf16 fragment ring; loads run NRING - 2 steps ahead
O_ = [128, 192]  # O^T accumulators: 8 d-blocks x 8 VGPRs
S_ = [256, 320]  # S^T (f32, 8 key-blocks x 8 VGPRs); P_bf16 group w packed in place at S + 16 w
V_KS = 384  # ks / vs of 32 keys (16 VGPRs)
TREE = [400, 408]  # 4-way rowmax / 8-way row-sum accumulators
V_QSC = 416
V_M = [417, 418]
V_L = [419, 420]
SCR = [424, 428]  # 4 scratch a block; SCR+2 holds -m during the softmax
V_QTMP = 128  # prologue: f32 Q rows (64 VGPRs) staged in O_[0] (bank 0), re-zeroed after
VGPRS = 496 if QHI else 432
if NB == 4:
    # bank 0: misc, ring 16..127 (DS loads), O_[0..1]; bank 1: S_; bank 2: O_[2..3], Q_; bank 3: softmax state
    Q_ = [640, 672, 704, 736]
    O_ = [128, 192, 512, 576]
    S_ = [256, 320, 384, 448]
    TREE = [768, 776, 784, 792]
    SCR = [800, 804, 808, 812]
    V_M = [816, 817, 818, 819]
    V_L = [820, 821, 822, 823]
    V_QSC = 824
    RING_ALL = [16 + 8 * i for i in range(14)]
    NRING = int(os.environ.get("NRING", "14"))
    assert NRING <= 14
    V_B = RING_ALL[:NRING]
    VGPRS = 832
assert NB in (2, 4)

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
S_E8 = 67
S_TLD = 70  # tile start key for the TDM loads
S_SAVE = 68  # 68, 69: exec saves in the epilogue
S_X16_LO, S_X16_HI = 76, 77
S_CATT, S_NEG1E30 = 78, 81

out = []


def e(s=""):
    out.append(s)


# ---- s_set_vgpr_msb tracking: bits [1:0] src0, [3:2] src1, [5:4] src2, [7:6] dst; imm16 = prev << 8 | new
cur_mode = 0


def need(dst=None, s0=None, s1=None, s2=None):
    global cur_mode
    mask = val = 0
    for sh, r in ((0, s0), (2, s1), (4, s2), (6, dst)):
        if r is None:
            continue
        mask |= 3 << sh
        val |= (r >> 8) << sh
    if "nomsb" in ABL:
        return
    if (cur_mode & mask) != val:
        new = (cur_mode & ~mask) | val
        e(f"    G1250_S_SET_VGPR_MSB 0x{(cur_mode << 8) | new:x}")
        cur_mode = new


def mode0():
    global cur_mode
    if cur_mode:
        e(f"    G1250_S_SET_VGPR_MSB 0x{cur_mode << 8:x}")
        cur_mode = 0


def label(name):
    mode0()
    e(f"{name}:")


def br(ins):
    mode0()
    e(f"    {ins}")


def lo(r):
    return r & 255


WAIT_VA_VDST0 = "    G1250_S_WAIT_ALU 0x0f9f"
WAIT_VM_VSRC0 = "    G1250_S_WAIT_ALU 0xff83"


# ---- VALU emitters (absolute VGPR numbers)
def vop3p(op, vd, a, b, c=None, mods=0x1A000000, hi=0x4000):
    need(vd, a, b, c)
    w1 = mods | (256 + lo(a)) | ((256 + lo(b)) << 9)
    if c is not None:
        w1 |= (256 + lo(c)) << 18
    e(f"    dd 0x{op | hi | lo(vd):08x}, 0x{w1:08x}")


def pk_mul(vd, a, b):
    vop3p(0xCC280000, vd, a, b)


def pk_add(vd, a, b):
    vop3p(0xCC290000, vd, a, b)


def pk_bcast_mul(vd, scal, vec):
    vop3p(0xCC280000, vd, scal, vec, mods=0x12000000)


def pk_fma_scale_shift(vd, scal1, vec, scal2):
    vop3p(0xCC1F0000, vd, scal1, vec, scal2, mods=0x10000000, hi=0)


def max3(vd, a, b, c):
    need(vd, a, b, c)
    e(f"    dd 0x{0xD62A0000 | lo(vd):08x}, 0x{(256 + lo(a)) | ((256 + lo(b)) << 9) | ((256 + lo(c)) << 18):08x}")


def max_num(vd, a, b):
    need(vd, a, b)
    e(f"    dd 0x{0x2C000000 | (lo(vd) << 17) | (lo(b) << 9) | (256 + lo(a)):08x}")


def x16(vd, vs):
    need(vd, vs)
    e(f"    dd 0x{0xD65C0000 | lo(vd):08x}, 0x{(256 + lo(vs)) | (S_X16_LO << 9) | (S_X16_HI << 18):08x}")


def vexp(vd, vs):
    need(vd, vs)
    e(f"    R4_V_EXP_F32_E32 {lo(vd)}, R_VSRC({lo(vs)})")


def vmov(vd, vs):
    need(vd, vs)
    e(f"    R4_V_MOV_B32_E32 {lo(vd)}, R_VSRC({lo(vs)})")


def vmov_s(vd, src):  # src: SGPR number or R_IMM(...) string
    need(vd)
    e(f"    R4_V_MOV_B32_E32 {lo(vd)}, {src}")


def vop2(mn, vd, a, b):  # a: VGPR (9-bit src0), b: VGPR (vsrc1)
    need(vd, a, b)
    e(f"    {mn} {lo(vd)}, R_VSRC({lo(a)}), {lo(b)}")


def vop2_s(mn, vd, s, b):  # s: SGPR / inline src0, b: VGPR
    need(vd, None, b)
    e(f"    {mn} {lo(vd)}, {s}, {lo(b)}")


def cvt_bf16(vd, a, b):
    need(vd, a, b)
    e(f"    G1250_V_CVT_PK_BF16_F32 {lo(vd)}, R_VSRC({lo(a)}), R_VSRC({lo(b)})")


def cvt8(vd, vs):
    if "nocvt" in ABL:
        return
    need(vd, vs)
    e(f"    G1250_V_CVT_SCALE_PK8_BF16_FP8 {lo(vd)}, R_VSRC({lo(vs)}), {S_E8}")


def wmma(vd, va, vb, vc=None):
    if "nowmma" in ABL:
        return
    need(vd, va, vb, vc if vc is not None else None)
    src2 = 0x80 if vc is None else 256 + lo(vc)
    e(f"    dd 0x{0xCC620000 | lo(vd):08x}, 0x{0x18000000 | (src2 << 18) | ((256 + lo(vb)) << 9) | (256 + lo(va)):08x}")


def ds_b128(vd, vaddr, off):
    need(vd, vaddr)
    e(f"    R4_DS_LOAD_B128 {lo(vd)}, {lo(vaddr)}, {off}")


def ds_tr8(vd, vaddr, off):
    need(vd, vaddr)
    e(f"    dd 0x{0xDBF40000 | (off & 0xFFFF):08x}, 0x{(lo(vd) << 24) | lo(vaddr):08x}")


class DSQ:
    """In-order LDS completion: need(tag) emits the smallest s_wait_dscnt that retires tag."""

    def __init__(self):
        self.q = []

    def issue(self, tag):
        self.q.append(tag)

    def need(self, tag):
        if tag not in self.q:
            return
        i = self.q.index(tag)
        e(f"    R4_S_WAIT_DSCNT {len(self.q) - i - 1}")
        self.q = self.q[i + 1 :]

    def drain(self):
        if self.q:
            e("    R4_S_WAIT_DSCNT 0")
        self.q = []


DS = DSQ()


# ---- TDM: this wave's page of the tile starting at key t_sgpr into stage st (K and V rows, bf16)
def emit_kv_load(st, t_sgpr, pg=0):
    st_off = st * STAGE
    e(f"    R4_S_LSHR_B32 {S_T0}, {t_sgpr}, R_IMM(4)")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, {S_WAVE}")
    if pg:
        e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, R_IMM({pg})")
    e(f"    G1250_S_MIN_U32 {S_T1}, {S_T0}, {S_LASTPG}")
    e(f"    R4_S_LSHL_B32 {S_T1}, {S_T1}, R_IMM(2)")
    e(f"    R4_S_ADD_CO_U32    {S_T4}, {S_BT_ROW},     {S_T1}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_T5}, {S_BT_ROW + 1}, R_IMM(0)")
    e(f"    R4_S_LOAD_B32 {S_P0}, {S_T4}, 0")
    e("    R4_S_WAIT_KMCNT 0")
    e(f"    R4_S_LSHL_B32 {S_T0}, {S_P0}, R_IMM({PAGE_SHIFT})")
    e(f"    R4_S_LSHR_B32 {S_T1}, {S_P0}, R_IMM({32 - PAGE_SHIFT})")
    e(f"    R4_S_LSHL_B32 {S_T2}, {S_KVH}, R_IMM(8)")
    e(f"    R4_S_ADD_CO_U32    {S_T0}, {S_T0}, {S_T2}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_T1}, {S_T1}, R_IMM(0)")
    for base, off, stride, dw0 in (
        (S_K, OFF_K, KV_STR, TDM_DW0_PAD256_16),
        (S_V, OFF_V, V_STR, TDM_DW0_PAD256_32 if V_STR == 288 else TDM_DW0_PAD256_16),
    ):
        e(f"    R4_S_MOV_B32_LIT {S_T2}, {16 * stride}")
        if pg:
            e(f"    R4_S_ADD_CO_U32 {S_T3}, {S_WAVE}, R_IMM({pg})")
            e(f"    R4_S_MUL_I32 {S_T3}, {S_T3}, {S_T2}")
        else:
            e(f"    R4_S_MUL_I32 {S_T3}, {S_WAVE}, {S_T2}")
        e(f"    R4_S_MOV_B32_LIT {S_D1}, 0x{dw0:08x}")
        e(f"    R4_S_ADD_CO_U32    {S_D0 + 2}, {base},     {S_T0}")
        e(f"    R4_S_ADD_CO_CI_U32 {S_D0 + 3}, {base + 1}, {S_T1}")
        e(f"    R4_S_MOV_B32_LIT {S_T2}, 0x01FFFFFF")
        e(f"    R4_S_AND_B32 {S_D0 + 3}, {S_D0 + 3}, {S_T2}")
        e(f"    R4_S_MOV_B32_LIT {S_T2}, 0x80000000")
        e(f"    R4_S_OR_B32  {S_D0 + 3}, {S_D0 + 3}, {S_T2}")
        e(f"    R4_S_MOV_B32_LIT {S_T2}, {st_off + off}")
        e(f"    R4_S_ADD_CO_U32 {S_D0 + 1}, {S_T3}, {S_T2}")
        e(f"    G1250_TENSOR_LOAD_TO_LDS {S_D0}, {S_D1}")


def emit_tile_load(st, t_sgpr):
    if "notdm" in ABL:
        return
    if NW == 8:
        emit_kv_load(st, t_sgpr)  # one page a wave
        return
    e(f"    R4_S_MOV_B32 {S_TLD}, {t_sgpr}")  # emit_kv_load clobbers S_T0..S_T5
    for pg in range(0, 8, NW):
        emit_kv_load(st, S_TLD, pg)


# ---- QK: steps (pair j, k-group w, key-block kt); each converted K fragment feeds blocks a and b
QK_STEPS = [(j, w, 2 * j + h) for j in range(4) for w in range(4) for h in range(2)]


def emit_rowmax(j):
    if "normax" in ABL:
        return
    for b in range(NB):
        for h in range(2):
            s0 = S_[b] + (2 * j + h) * 8
            for i, v in enumerate(range(0, 8, 2)):
                max3(TREE[b] + i, TREE[b] + i, s0 + v, s0 + v + 1)


def emit_mask_flag(tag):
    e(f"    R4_S_MOV_B32 {S_T5}, R_IMM(1)")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_TCUR}, R_IMM(64)")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, R_IMM(64)")
    e(f"    R4_S_CMP_LT_U32 {S_POS0}, {S_T0}")
    br(f"R4_S_CBRANCH_SCC1 .mfd_{tag}")
    e(f"    R4_S_CMP_LT_U32 {S_A1}, {S_T0}")
    br(f"R4_S_CBRANCH_SCC1 .mfd_{tag}")
    e(f"    R4_S_CMP_LT_U32 {S_TCUR}, {S_WIN_MAX}")
    br(f"R4_S_CBRANCH_SCC1 .mfd_{tag}")
    e(f"    R4_S_MOV_B32 {S_T5}, R_IMM(0)")
    label(f".mfd_{tag}")


def emit_mask(tag):
    """Boundary tiles only (causal edge, window start, split end): S = -inf outside [lo, qpos] / past A1, then rowmax again."""
    e(f"    R4_S_CMP_EQ_U32 {S_T5}, R_IMM(0)")
    br(f"R4_S_CBRANCH_SCC1 .nomask_{tag}")
    for b in range(NB):
        mode0()
        # v9 = qpos of this lane's row, v10 = window low bound (0 if no window)
        e(f"    R4_S_MOV_B32_LIT {S_T0}, {ROWS_WAVE}")
        e(f"    R4_S_MUL_I32 {S_T0}, {S_WAVE}, {S_T0}")
        e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, R_IMM({16 * b})")
        e(f"    R4_V_ADD_NC_U32_E32 8, {S_T0}, 1")
        e("    R4_V_LSHRREV_B32_E32 8, R_IMM(3), 8")
        e(f"    R4_V_ADD_NC_U32_E32 9, {S_POS0}, 8")
        e("    R4_V_MOV_B32_E32 10, R_IMM(0)")
        e(f"    R4_S_CMP_EQ_U32 {S_WIN}, R_IMM(0)")
        br(f"R4_S_CBRANCH_SCC1 .qlo_{tag}_{b}")
        e("    R4_V_ADD_NC_U32_E32 15, R_IMM(1), 9")
        e(f"    G1250_V_SUBREV_NC_U32_E32 10, {S_WIN}, 15")
        e(f"    R4_V_CMP_GT_U32_E32 {S_WIN}, 15")
        e("    R4_V_MOV_B32_E32 15, R_IMM(0)")
        e("    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 15")
        label(f".qlo_{tag}_{b}")
        e(f"    R4_S_SUB_CO_U32 {S_T0}, {S_A1}, R_IMM(1)")
        e(f"    G1250_V_MIN_U32_E32 9, {S_T0}, 9")
        e(f"    R4_S_MOV_B32_LIT {S_T1}, 0xFF800000")
        e("    R4_V_LSHLREV_B32_E32 15, R_IMM(3), 2")
        e(f"    R4_V_ADD_NC_U32_E32 15, {S_TCUR}, 15")
        vmov_s(SCR[b], S_T1)
        for kt in range(8):
            for v in range(8):
                off_k = kt * 16 + v
                mode0()
                if off_k <= 64:
                    e(f"    R4_V_ADD_NC_U32_E32 8, R_IMM({off_k}), 15")
                else:
                    e(f"    R4_S_MOV_B32_LIT {S_T0}, {off_k}")
                    e(f"    R4_V_ADD_NC_U32_E32 8, {S_T0}, 15")
                e("    R4_V_CMP_GT_U32_E32 R_VSRC(8), 9")
                r = S_[b] + kt * 8 + v
                vop2("R4_V_CNDMASK_B32_E32", r, r, SCR[b])
                mode0()
                e("    R4_V_CMP_LT_U32_E32 R_VSRC(8), 10")
                vop2("R4_V_CNDMASK_B32_E32", r, r, SCR[b])
        for i in range(4):
            vmov_s(TREE[b] + i, S_NEG1E30)
        for k in range(0, 64, 2):
            t = TREE[b] + ((k >> 1) & 3)
            max3(t, t, S_[b] + k, S_[b] + k + 1)
    label(f".nomask_{tag}")


def emit_qk(kb, ksb, tag):
    emit_mask_flag(tag)
    for b in range(NB):
        for i in range(4):
            vmov_s(TREE[b] + i, S_NEG1E30)

    def kload(n):
        j, w, kt = QK_STEPS[n]  # noqa: RUF059
        if "nods" not in ABL:
            ds_b128(V_B[n % NRING], kb, kt * 16 * KV_STR + w * 64)
            ds_b128(V_B[n % NRING] + 4, kb, kt * 16 * KV_STR + w * 64 + 16)
        DS.issue(("k", n))

    for n in range(NRING - 2):
        kload(n)
    for n in range(32):
        j, w, kt = QK_STEPS[n]
        DS.need(("k", n))
        for b in range(NB):
            sd = S_[b] + kt * 8
            wmma(sd, V_B[n % NRING], Q_[b] + 8 * w, None if w == 0 else sd)
        if n + NRING - 2 < 32:
            kload(n + NRING - 2)
        if n % 8 == 2 and n >= 8:
            emit_rowmax(j - 1)
    e("    R4_V_NOP")  # a WMMA result needs 4 VALU slots before a VALU reads it; the last 3 WMMAs are 3
    emit_rowmax(3)
    emit_mask(tag)


def emit_finish(tag):
    if "nofin" in ABL:
        return
    """m' = max(m, rowmax * C_ATT); if any lane's m moved: alpha = 2^(m - m'), l *= alpha, O *= alpha.  SCR+2 = -m'."""
    for b in range(NB):
        t, s = TREE[b], SCR[b]
        max_num(t + 0, t + 0, t + 2)
        max_num(t + 1, t + 1, t + 3)
        max_num(s, t + 0, t + 1)
        x16(s + 1, s)
        max_num(s, s, s + 1)
        need(s, s, V_QSC)
        e(f"    R4_V_MUL_F32_E32 {lo(s)}, R_VSRC({lo(s)}), {lo(V_QSC)}")
        max_num(s + 1, V_M[b], s)
        need(None, V_M[b], s + 1)
        e(f"    G1250_V_CMP_EQ_F32_E32 R_VSRC({lo(V_M[b])}), {lo(s + 1)}")
        e("    R4_S_CMP_EQ_U32 S_VCC_LO, R_NEG(1)")
        br(f"R4_S_CBRANCH_SCC1 .skip_resc_{tag}_{b}")
        need(s, V_M[b], s + 1)
        e(f"    R4_V_SUB_F32_E32 {lo(s)}, R_VSRC({lo(V_M[b])}), {lo(s + 1)}")
        vexp(s, s)
        vmov(V_M[b], s + 1)
        need(V_L[b], V_L[b], s)
        e(f"    R4_V_MUL_F32_E32 {lo(V_L[b])}, R_VSRC({lo(V_L[b])}), {lo(s)}")
        for d in range(0, 64, 2):
            pk_bcast_mul(O_[b] + d, s, O_[b] + d)
        label(f".skip_resc_{tag}_{b}")
        e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x80000000")
        vop2_s("R4_V_XOR_B32_E32", s + 2, S_T0, s + 1)
        for r in range(8):
            vmov_s(t + r, "R_IMM(0)")


def softmax_ops(b, w):
    """VALU ops turning S_b[2w], S_b[2w+1] (f32, *ks) into P_bf16 group w (in place at S_b + 16 w); vs in V_KS."""
    S0, t, s = S_[b], TREE[b], SCR[b]
    ops = []
    for h in range(2):
        s0 = S0 + (2 * w + h) * 8
        for v in range(0, 8, 2):
            ops.append(("v", lambda s0=s0, v=v: pk_fma_scale_shift(s0 + v, V_QSC, s0 + v, s + 2)))
    for h in range(2):
        s0 = S0 + (2 * w + h) * 8
        for k in range(8):
            ops.append(("v", lambda s0=s0, k=k: vexp(s0 + k, s0 + k)))
    for h in range(2):
        s0 = S0 + (2 * w + h) * 8
        for v in range(0, 8, 2):
            ops.append(("v", lambda s0=s0, v=v: pk_add(t + v, t + v, s0 + v)))
    p0 = S0 + 16 * w
    for i in range(8):
        ops.append(("v", lambda p0=p0, i=i: cvt_bf16(p0 + i, p0 + 2 * i, p0 + 2 * i + 1)))
    return ops


def softmax_both(w):
    per = [softmax_ops(b, w) for b in range(NB)]
    out_ = []
    for xs in zip(*per):
        out_.extend(xs)
    return out_


def run_ops(ops):
    if "nosm" in ABL:
        return
    for kind, f in ops:
        f()


def ds_tr16(vd, vaddr, off):
    need(vd, vaddr)
    e(f"    dd 0x{0xDBF00000 | (off & 0xFFFF):08x}, 0x{(lo(vd) << 24) | lo(vaddr):08x}")


PV_STEPS = [(w, dt) for w in range(4) for dt in range(8)]


def emit_pv(vb, vsb, tag):
    run_ops(softmax_both(0))

    def vload(n):
        w, dt = PV_STEPS[n]
        if "nods" not in ABL:
            ds_tr16(V_B[n % NRING], vb, (32 * w) * V_STR + dt * 32)
            ds_tr16(V_B[n % NRING] + 4, vb, (32 * w + 16) * V_STR + dt * 32)
        DS.issue(("v", n))

    for n in range(NRING - 2):
        vload(n)
    pending = []
    for n in range(32):
        w, dt = PV_STEPS[n]
        if dt == 0 and w + 1 < 4:
            pending = softmax_both(w + 1)
        DS.need(("v", n))
        for b in range(NB):
            od = O_[b] + dt * 8
            wmma(od, V_B[n % NRING], S_[b] + 16 * w, od)
        if n + NRING - 2 < 32:
            vload(n + NRING - 2)
        if pending:
            take = -(-len(pending) // (8 - dt))
            run_ops(pending[:take])
            pending = pending[take:]
    DS.drain()
    for b in range(NB):
        t, s = TREE[b], SCR[b]
        pk_add(t + 0, t + 0, t + 2)
        pk_add(t + 4, t + 4, t + 6)
        pk_add(t + 0, t + 0, t + 4)
        vop2("R4_V_ADD_F32_E32", s, t + 0, t + 1)
        x16(s + 3, s)
        vop2("R4_V_ADD_F32_E32", s, s, s + 3)
        vop2("R4_V_ADD_F32_E32", V_L[b], V_L[b], s)


def emit_tile(kb, ksb, vb, vsb, tag):
    mode0()
    e(WAIT_VA_VDST0)
    emit_qk(kb, ksb, tag)
    emit_finish(tag)
    emit_pv(vb, vsb, tag)


# =============================================================== kernel
e(f"; {NAME}.asm - gfx1250 Ergo prefill attention, BF16 compute, FP8 KV (generated by gen_attn_pf_bf16_r32.py)")
e("bits 64")
e('%include "gfx1250_ext.inc"')
vgpr_gran = (VGPRS + 15) // 16 - 1
e(f"    G1250_KERNEL_DESC_FULL {LDS}, 0, 112, 0x{0xC00F0000 | vgpr_gran:08x}, 0x00000384, 0x00000520, 0x0408, 0x0000")
e("    G1250_S_SETREG_IMM32_B32 HWREG(26, 0, 2), 0x2")
e("    G1250_S_SETREG_IMM32_B32 HWREG(26, 2, 1), 0x1")
e("    R4_S_MOV_B32 2, S_TTMP9")
e(f"    R4_S_LOAD_B256 {S_O},     0, 0")
e(f"    R4_S_LOAD_B256 {S_V},     0, 32")
e(f"    R4_S_LOAD_B128 {S_TILES}, 0, 64")
e(f"    R4_S_LOAD_B128 {S_WIN},   0, 80")
e("    R4_S_LOAD_B64  82, 0, 96")
e("    R4_S_WAIT_KMCNT 0")
e(f"    R4_S_MOV_B32_LIT {S_X16_LO}, 0x76543210")
e(f"    R4_S_MOV_B32_LIT {S_X16_HI}, 0xFEDCBA98")
e(f"    R4_S_MOV_B32_LIT {S_CATT},   0x3E0293EE")
e(f"    R4_S_MOV_B32_LIT {S_NEG1E30},0xF193E593")
e(f"    R4_S_MOV_B32_LIT {S_E8},     0x7F7F7F7F")

# program id -> (tile, kv head, split); work map: see gen_attn_pf_bf16_r32.py
e(f"    R4_S_OR_B32 {S_T1}, 82, 83")
e(f"    R4_S_CMP_EQ_U32 {S_T1}, R_IMM(0)")
e("    R4_S_CBRANCH_SCC1 .no_map")
e(f"    R4_S_LSHL_B32 {S_T1}, 2, R_IMM(2)")
e(f"    R4_S_ADD_CO_U32    82, 82, {S_T1}")
e("    R4_S_ADD_CO_CI_U32 83, 83, R_IMM(0)")
e(f"    R4_S_LOAD_B32 {S_T2}, 82, 0")
e("    R4_S_WAIT_KMCNT 0")
e(f"    G1250_S_BFE_U32 {S_SPLIT}, {S_T2}, S_LIT32, 0xA000B")
e(f"    R4_S_LSHR_B32 {S_T0}, {S_T2}, R_IMM(21)")
e(f"    R4_S_MOV_B32_LIT {S_T3}, 0x7FF")
e(f"    R4_S_AND_B32 {S_T1}, {S_T2}, {S_T3}")
e("    R4_S_BRANCH .div_pid_done")
e(".no_map:")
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

# key range of this split: [A0, A1), NITER tiles of 128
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

for b in range(NB):
    for r in range(O_[b], O_[b] + 64):
        vmov_s(r, "R_IMM(0)")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, 0xFF800000")
    vmov_s(V_M[b], S_T0)
    vmov_s(V_L[b], "R_IMM(0)")
e(f"    R4_S_CMP_EQ_U32 {S_NITER}, R_IMM(0)")
br("R4_S_CBRANCH_SCC1 .epilogue")
for b in range(NB):
    vmov_s(V_M[b], S_NEG1E30)
vmov_s(V_QSC, S_CATT)

e(f"    R4_S_MOV_B32 {S_WIN_MAX}, R_IMM(0)")
e(f"    R4_S_CMP_EQ_U32 {S_WIN}, R_IMM(0)")
br("R4_S_CBRANCH_SCC1 .winmax_done")
e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_POS0}, {S_TILEM}")
e(f"    R4_S_CMP_LT_U32 {S_WIN}, {S_T0}")
br("R4_S_CBRANCH_SCC0 .winmax_done")
e(f"    R4_S_SUB_CO_U32 {S_WIN_MAX}, {S_T0}, {S_WIN}")
label(".winmax_done")

e(f"    R4_S_MUL_I32 {S_T0}, {S_SLOT}, {S_MPR}")
e(f"    R4_S_LSHL_B32 {S_T0}, {S_T0}, R_IMM(2)")
e(f"    R4_S_ADD_CO_U32    {S_BT_ROW},     {S_BT},     {S_T0}")
e(f"    R4_S_ADD_CO_CI_U32 {S_BT_ROW + 1}, {S_BT + 1}, R_IMM(0)")
e(f"    R4_S_SUB_CO_U32 {S_LASTPG}, {S_A1}, R_IMM(1)")
e(f"    R4_S_LSHR_B32   {S_LASTPG}, {S_LASTPG}, R_IMM(4)")
e(f"    R4_S_MOV_B32     {S_D0},     R_IMM(1)")
e(f"    R4_S_MOV_B32_LIT {S_D1},     0x{TDM_DW0_PAD256_16:08x}")
e(f"    R4_S_MOV_B32_LIT {S_D1 + 1}, {512 << 16}")
e(f"    R4_S_MOV_B32_LIT {S_D1 + 2}, {16 << 16}")
e(f"    R4_S_MOV_B32_LIT {S_D1 + 3}, {256 << 16}")
e(f"    R4_S_MOV_B32_LIT {S_D1 + 4}, 16")
e(f"    R4_S_MOV_B32_LIT {S_D1 + 5}, 512")
e(f"    R4_S_MOV_B32     {S_D1 + 6}, R_IMM(0)")
e(f"    R4_S_MOV_B32     {S_D1 + 7}, R_IMM(0)")

# lane address bases (bank 0)
mode0()
e(f"    R4_S_MOV_B32_LIT {S_T0}, {KV_STR}")
e(f"    R4_V_MUL_LO_U32 3, R_VSRC(1), {S_T0}")  # K b128: row (l & 15), byte 32 * half
e("    R4_V_LSHLREV_B32_E32 11, R_IMM(5), 2")
e("    R4_V_ADD_NC_U32_E32 3, R_VSRC(3), 11")
e("    R4_V_AND_B32_E32 11, R_IMM(7), 0")  # V tr16: row (l & 7) + 8 half, byte 16 bit3
e("    R4_V_LSHLREV_B32_E32 12, R_IMM(3), 2")
e("    R4_V_ADD_NC_U32_E32 11, R_VSRC(11), 12")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {V_STR}")
e(f"    R4_V_MUL_LO_U32 4, R_VSRC(11), {S_T0}")
e("    R4_V_LSHRREV_B32_E32 11, R_IMM(3), 0")
e("    R4_V_AND_B32_E32 11, R_IMM(1), 11")
e("    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 11")
e("    R4_V_ADD_NC_U32_E32 4, R_VSRC(4), 11")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {OFF_V}")
e(f"    R4_V_ADD_NC_U32_E32 4, {S_T0}, 4")

emit_tile_load(0, S_A0)

# Q: rows S_WAVE*32 + 16 b + (l & 15); f32 [M, 16, 128] -> bf16 fragments
for b in range(NB):
    mode0()
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {ROWS_WAVE}")
    e(f"    R4_S_MUL_I32 {S_T0}, {S_WAVE}, {S_T0}")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, R_IMM({16 * b})")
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
            e(f"    G1250_GLOBAL_LOAD_B128 {V_QTMP + h * 16 + g * 4}, 12, S_NULL, {h * 128 + g * 16}")
    mode0()
    e("    R4_S_WAIT_LOADCNT 0")
    for w in range(4):
        for i in range(8):
            cvt_bf16(Q_[b] + 8 * w + i, V_QTMP + 16 * w + 2 * i, V_QTMP + 16 * w + 2 * i + 1)
    mode0()
    e(WAIT_VA_VDST0)
for r in range(V_QTMP, V_QTMP + 64):
    vmov_s(r, "R_IMM(0)")

e(f"    R4_S_MOV_B32 {S_IT}, R_IMM(0)")
e(f"    R4_S_MOV_B32 {S_TCUR}, {S_A0}")
e(f"    R4_S_CMP_LT_U32 R_IMM(1), {S_NITER}")
br("R4_S_CBRANCH_SCC0 .pro_notdm1")
e(f"    R4_S_ADD_CO_U32 {S_T4}, {S_TCUR}, R_IMM(64)")
e(f"    R4_S_ADD_CO_U32 {S_T4}, {S_T4}, R_IMM(64)")
emit_tile_load(1, S_T4)
label(".pro_notdm1")

# main loop: iteration t uses stage t % 3; tile t+2's TDM goes to stage (t+2) % 3 after the barrier
TCNT_NEXT = 0 if "notdm" in ABL else 2 * (8 // NW)
for st in (0, 1, 2):
    label(f".kv{st}")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_IT}, R_IMM(1)")
    e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NITER}")
    br(f"R4_S_CBRANCH_SCC0 .w0_{st}")
    e(f"    G1250_S_WAIT_TENSORCNT {TCNT_NEXT}")
    br(f"R4_S_BRANCH .wd_{st}")
    label(f".w0_{st}")
    e("    G1250_S_WAIT_TENSORCNT 0")
    label(f".wd_{st}")
    if "nobar" not in ABL:
        e("    G1250_S_BARRIER_SIGNAL R_NEG(1)")
        e("    G1250_S_BARRIER_WAIT 0xffff")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_IT}, R_IMM(2)")
    e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NITER}")
    br(f"R4_S_CBRANCH_SCC0 .notdm_{st}")
    e(f"    R4_S_ADD_CO_U32 {S_T4}, {S_TCUR}, R_IMM(64)")
    for _ in range(3):
        e(f"    R4_S_ADD_CO_U32 {S_T4}, {S_T4}, R_IMM(64)")
    emit_tile_load((st + 2) % 3, S_T4)
    label(f".notdm_{st}")
    if st == 0:
        kb, vb, ksb, vsb = V_KB0, V_VB0, V_KSB0, V_VSB0
    else:
        mode0()
        e(f"    R4_S_MOV_B32_LIT {S_T0}, {st * STAGE}")
        e(f"    R4_V_ADD_NC_U32_E32 11, {S_T0}, 3")
        e(f"    R4_V_ADD_NC_U32_E32 12, {S_T0}, 4")
        kb, vb, ksb, vsb = 11, 12, None, None
    emit_tile(kb, ksb, vb, vsb, f"s{st}")
    e(f"    R4_S_ADD_CO_U32 {S_IT}, {S_IT}, R_IMM(1)")
    e(f"    R4_S_ADD_CO_U32 {S_TCUR}, {S_TCUR}, R_IMM(64)")
    e(f"    R4_S_ADD_CO_U32 {S_TCUR}, {S_TCUR}, R_IMM(64)")
    e(f"    R4_S_CMP_LT_U32 {S_IT}, {S_NITER}")
    br("R4_S_CBRANCH_SCC0 .epilogue")
    if st == 2:
        br("R4_S_BRANCH .kv0")

# ---- epilogue: n_splits == 0 -> bf16 O / l; else f32 O partial [split, M, 16, 128] and (m, l) [split, M, 16, 2]
label(".epilogue")
e(f"    R4_S_CMP_EQ_U32 {S_NSPLITS}, R_IMM(0)")
br("R4_S_CBRANCH_SCC1 .epi_fused")
for b in range(NB):
    ob = O_[b] if O_[b] < 256 else O_[b - 2]
    if ob != O_[b]:
        for i in range(64):
            vmov(ob + i, O_[b] + i)
    mode0()
    e(f"    R4_S_MUL_I32 {S_T0}, {S_SPLIT}, {S_MTOT}")
    e(f"    R4_S_MOV_B32_LIT {S_T1}, {ROWS_WAVE}")
    e(f"    R4_S_MUL_I32 {S_T1}, {S_WAVE}, {S_T1}")
    e(f"    R4_S_ADD_CO_U32 {S_T1}, {S_T1}, R_IMM({16 * b})")
    e(f"    R4_V_ADD_NC_U32_E32 11, {S_T1}, 1")
    e("    R4_V_LSHRREV_B32_E32 8, R_IMM(3), 11")
    e("    R4_V_AND_B32_E32 9, R_IMM(7), 11")
    e(f"    R4_V_CMP_GT_U32_E32 {S_TILEM}, 8")
    e(f"    R4_S_AND_SAVEEXEC_B32 {S_SAVE}, S_VCC_LO")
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
        r = ob + dt * 8
        e(f"    G1250_GLOBAL_STORE_B128 12, {r},     S_NULL, {dt * 64}")
        e(f"    G1250_GLOBAL_STORE_B128 12, {r + 4}, S_NULL, {dt * 64 + 16}")
    e(WAIT_VM_VSRC0)
    e("    R4_V_CMP_EQ_U32_E32 R_IMM(0), 2")
    e(f"    R4_S_AND_SAVEEXEC_B32 {S_SAVE + 1}, S_VCC_LO")
    e("    R4_V_LSHLREV_B32_E32 12, R_IMM(3), 8")
    e("    R4_V_LSHRREV_B32_E32 13, R_IMM(29), 8")
    e(f"    R4_V_MOV_B32_E32 14, {S_ML}")
    e(f"    R4_V_MOV_B32_E32 15, {S_ML + 1}")
    e("    G1250_V_ADD_NC_U64_E32 12, R_VSRC(12), 14")
    vmov(10, V_M[b])
    vmov(11, V_L[b])
    mode0()
    e(WAIT_VA_VDST0)
    e("    G1250_GLOBAL_STORE_B64 12, 10, S_NULL, 0")
    e(WAIT_VM_VSRC0)
    e(f"    R4_S_MOV_B32 S_EXEC_LO, {S_SAVE}")
e("    R4_S_WAIT_STORECNT 0")
e("    R4_S_ENDPGM")

label(".epi_fused")
for b in range(NB):
    ob = O_[b] if O_[b] < 256 else O_[b - 2]
    if ob != O_[b]:
        for i in range(64):
            vmov(ob + i, O_[b] + i)
    mode0()
    e(f"    R4_S_MOV_B32_LIT {S_T1}, {ROWS_WAVE}")
    e(f"    R4_S_MUL_I32 {S_T1}, {S_WAVE}, {S_T1}")
    e(f"    R4_S_ADD_CO_U32 {S_T1}, {S_T1}, R_IMM({16 * b})")
    e(f"    R4_V_ADD_NC_U32_E32 11, {S_T1}, 1")
    e("    R4_V_LSHRREV_B32_E32 8, R_IMM(3), 11")
    e("    R4_V_AND_B32_E32 9, R_IMM(7), 11")
    e(f"    R4_V_CMP_GT_U32_E32 {S_TILEM}, 8")
    e(f"    R4_S_AND_SAVEEXEC_B32 {S_SAVE}, S_VCC_LO")
    need(10, V_L[b])
    e(f"    R4_V_RCP_F32_E32 10, R_VSRC({lo(V_L[b])})")
    mode0()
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
        r = ob + dt * 8
        for v in range(0, 8, 2):
            pk_bcast_mul(r + v, 10, r + v)
        # pack into r .. r+3 (bf16 pairs)
        for i in range(4):
            cvt_bf16(r + i, r + 2 * i, r + 2 * i + 1)
        mode0()
        e(WAIT_VA_VDST0)
        e(f"    G1250_GLOBAL_STORE_B128 12, {r}, S_NULL, {dt * 32}")
    e(WAIT_VM_VSRC0)
    e(f"    R4_S_MOV_B32 S_EXEC_LO, {S_SAVE}")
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
print(f"Generated {NAME}: BQ={BQ} NW={NW} rows/wave={ROWS_WAVE} VGPRS={VGPRS} LDS={LDS} (bf16 compute, bf16 KV)")
