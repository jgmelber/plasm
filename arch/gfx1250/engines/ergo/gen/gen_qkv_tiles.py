#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""gen_qkv_tiles.py: k_cb_qkv_tiles_mNNN_sS_ergo, the QKV GEMM, q/k RMSNorm, RoPE and paged KV write of a large step in one dispatch.

Usage: gen_qkv_tiles.py <out.asm> <rows a tile NNN: 128, 160, .. 352> <K slices S: 2, 3 or 6>

Replaces the QKV GEMM (128-row tiles, one workgroup a tile and head: 160 workgroups for 256 CUs at 1,000 rows) and
k_cb_qkv_rope_paged_kv_fp8_ergo; the math is theirs. gen_qkv_fused.py does the same for up to 224 rows.

Launch: grid ceil(M / NNN) * 20 * S workgroups, block 128 (4 waves of 1,024 VGPRs), LDS min(8, 327680 / stage) * stage bytes with
stage = 18432 + 144 NNN. Best with 240 workgroups: S = 12 / tiles. Kernarg, 128 bytes, as in gen_qkv_fused.py:
  +0x00 u64 x             bf16 [M, 8192]
  +0x08 u64 w             bf16 [2560, 8192]: 16 Q, 2 K and 2 V heads of 128
  +0x10 u64 partials      scratch, workgroups * NNN * 512 bytes
  +0x18 u32 M
  +0x1C u32 is_full_attn  0: RoPE
  +0x20 u64 tok_meta      u64 [M]: seq_pos, req_slot
  +0x28 u64 block_table   u32 [reqs, max_pages_req], 0xFFFFFFFF: no page, K and V of the row are not written
  +0x30 u32 max_pages_req
  +0x34 f32 q_scale
  +0x38 u64 q_out         f32 [M, 16, 128]
  +0x40 u64 k_pool, +0x48 u64 v_pool, +0x50 u64 k_scale_pool (0: BF16 pools), +0x58 u64 v_scale_pool
  +0x60 u64 q_norm_w, +0x68 u64 k_norm_w     f32 [128]
  +0x70 u64 counters      tiles * 20 * 128 bytes: zero before the first dispatch, then used by nothing else

Method: a workgroup computes one head of a tile over one of S slices of K, in stages of 64 K that arrive by tensor loads in an LDS
ring. A wave multiplies half of the rows by 64 columns and stores f32 partial sums. When all slices are in memory (see arrive())
the 4 S waves of the head share its rows, in groups of 4: sum of the S partials, norm, RoPE, output. Partials of a group are
[128 columns][4 rows], so a register holds 32 columns of one row on both sides.
The code is loops where it can be: while the tensor loads run, instructions that are not cached yet arrive slowly.
"""

import os
import sys
from pathlib import Path

from gen_dsp_attn_bf16 import V
from wave_asm import WaveAsm

OUT, MT, S = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
POLLS = int(os.environ.get("QT_POLLS", "4000"))  # polls before a wave leaves its rows to the last one (1: test builds)
NRB = MT // 16
R2, B2 = NRB // 2, 4  # blocks of 16 rows and of 16 columns a wave
STR = 144  # LDS row: 128 bytes (64 K) + 16 of padding
WB = 128 * STR  # weight part of a stage
STG = WB + MT * STR
RING = min(8, 327680 // STG)
NHEAD, NQ, NSTU = 20, 16, 128  # heads, Q heads, stages over all of K
NSMAX = -(-NSTU // S)
NWH = 4 * S  # waves a head
NG = -(-(MT // 4) // NWH)  # groups of 4 rows a wave has in the epilogue
NSET = -(-NG // 8)  # registers of 32 lanes for its rows
assert (
    MT % 32 == 0
    and 128 <= MT <= 352
    and NWH <= 48
    and NSTU // S >= NSMAX - 1
    and 4 <= RING < NSMAX - 3
    and 2 <= NG <= 16
)

# SGPRs
S_X, S_W, S_PART, S_M, S_FULL, S_META, S_BT, S_MPR, S_QSC, S_QOUT = 2, 4, 6, 8, 9, 10, 12, 14, 15, 16
S_KP, S_VP, S_KSC, S_VSC, S_QNW, S_KNW = 20, 22, 24, 26, 28, 30
S_D0, S_D1 = 32, 40  # TDM descriptor: 32..35, 40..47
S_HEAD, S_SLICE, S_WAVE, S_NST, S_TH = 36, 37, 38, 39, 48
S_K0, S_SLOT, S_LEND, S_LEFT, S_CNT = 49, 50, 51, 52, 53
T0, T1, T2, T3, T4, T5 = 54, 55, 56, 57, 58, 59
S_PARTP, S_A, S_AD = 60, 62, 64  # partials of the wave, of the wave's first group; output address
S_ST, S_OLD, S_TODO = 66, 68, 70
S_E, S_ROWB, S_RJ = 72, 73, 74  # wave of the head, first row of the tile, first row of the group
S_ABS, S_440, S_I440, S_XL, S_XH, S_E15, S_IDX, S_KVH = 75, 76, 77, 78, 79, 80, 81, 82
S_SCP = 84  # address of a scale
S_END, S_LN = 86, 87  # end of the tile's rows; lane of the group's first row in V_PG, V_POS, V_PF
S_POOL, S_SPOOL = 88, 90  # the head's pool and scale pool

# VGPRs
V_L, V_R, V_H, V_BW, V_BX, V_ST, V_L16, V_L4, V_L2, V_Z, V_SG = 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
V_AW, V_AX = [12, 13], [14, 15]
V_PG, V_PF, V_POS = (
    [16, 21],
    [17, 22],
    [18, 34],
)  # of the wave's rows, 4 lanes a group: page, position in f32, (position, slot)
V_NW, V_FQ = 24, 28  # norm weight and RoPE frequency of a column: 4 registers of 32 columns
V_T = 36  # scratch 36..63
BUF = 64  # 4 buffers of a half stage: 4 weight and R2 activation fragments
NBUF = 8 * (B2 + R2)
ACC = [i for i in range(BUF + 4 * NBUF, 1024, 8) if not 512 <= i < 576][
    : R2 * B2
]  # clear of the address registers in g1250_alu_hazards.py
PRT = 64  # epilogue, over the buffers: S * 16 a group, then the sums, 16 a group
assert PRT + 16 * S * NG <= 512 and ACC[-1] + 8 <= 1024 and len(ACC) == R2 * B2


def WR(p, kh, b):
    return BUF + NBUF * (2 * p + kh) + 8 * b


def XR(p, kh, r):
    return BUF + NBUF * (2 * p + kh) + 8 * (B2 + r)


def AR(r, b):
    return ACC[B2 * r + b]


a = WaveAsm()
s = a.s
DEV = "M_SCOPE_DEV"
s(f"G1250_KERNEL_DESC_FULL 0, 0, 128, 0x{0xE00F0000 | 63:08x}, 0x00000384, 0x00000010, 0x0408, 0x0000")
s("G1250_S_SETREG_IMM32_B32 HWREG(26, 0, 2), 0x2")
s(f"G1250_S_LOAD_B64 {S_X}, 0, 0")
s(f"G1250_S_LOAD_B256 {S_W}, 0, 8")
s(f"G1250_S_LOAD_B128 {S_BT}, 0, 40")
s(f"G1250_S_LOAD_B64 {S_QOUT}, 0, 56")
s(f"G1250_S_LOAD_B256 {S_KP}, 0, 64")
s(f"G1250_S_LOAD_B128 {S_QNW}, 0, 96")
s(f"G1250_S_LOAD_B64 {S_ST}, 0, 112")
a.smov(T0, (2**32 + S - 1) // S)
# [tile][head][slice]
s(f"G1250_S_MUL_HI_U32 {S_TH}, S_TTMP9, {T0}                 ; tile * 20 + head")
s(f"G1250_S_MUL_I32 {T1}, {S_TH}, S_LIT32, {S}")
s(f"R4_S_SUB_CO_U32 {S_SLICE}, S_TTMP9, {T1}                 ; K slice")
a.smov(T2, (2**32 + NHEAD - 1) // NHEAD)
s(f"G1250_S_MUL_HI_U32 {S_ROWB}, {S_TH}, {T2}")
s(f"G1250_S_MUL_I32 {T1}, {S_ROWB}, S_LIT32, {NHEAD}")
s(f"R4_S_SUB_CO_U32 {S_HEAD}, {S_TH}, {T1}")
s(f"G1250_S_MUL_I32 {S_ROWB}, {S_ROWB}, S_LIT32, {MT}")
s(f"G1250_S_BFE_U32 {S_WAVE}, S_TTMP(8), 255, 0x50019")
s(f"G1250_S_LSHL2_ADD_U32 {S_E}, {S_SLICE}, {S_WAVE}")
# K range of the slice, in stages
s(f"R4_S_LSHL_B32 {T1}, {S_SLICE}, R_IMM({NSTU.bit_length() - 1})")
s(f"G1250_S_MUL_HI_U32 {S_K0}, {T1}, {T0}")
s(f"G1250_S_ADD_CO_I32 {T1}, {T1}, S_LIT32, {NSTU}")
s(f"G1250_S_MUL_HI_U32 {S_NST}, {T1}, {T0}")
s(f"G1250_S_SUB_CO_I32 {S_NST}, {S_NST}, {S_K0}")
# TDM descriptors: waves 0, 1 the weights (64 rows each), waves 2, 3 the activations (half the tile each)
s(f"R4_S_MOV_B32 {S_D0}, R_IMM(1)")
for i, x in enumerate((0x07100000, 128 << 16, 0, 128 << 16, 0, 16384, 0, 0)):
    a.smov(S_D1 + i, x)
s(f"R4_S_LSHL_B32 {T3}, {S_K0}, R_IMM(7)")
s("R4_S_WAIT_KMCNT 0")
s(f"R4_S_CMP_LT_U32 {S_WAVE}, R_IMM(2)")
a.br("R4_S_CBRANCH_SCC0 .d_x")
s(f"R4_S_LSHL_B32 {T0}, {S_HEAD}, R_IMM(1)")
s(f"R4_S_ADD_CO_U32 {T0}, {T0}, {S_WAVE}")
s(f"R4_S_LSHL_B32 {T0}, {T0}, R_IMM(20)                      ; 64 rows of 16 KB")
s(f"R4_S_ADD_CO_U32 {T0}, {T0}, {T3}")
a.add64(S_D0 + 2, S_W, T0)
s(f"G1250_S_MUL_I32 {S_D0 + 1}, {S_WAVE}, S_LIT32, {64 * STR}")
s(f"R4_S_MOV_B32 {S_D1 + 4}, R_IMM(64)")
a.br("R4_S_BRANCH .d_ok")
a.label(".d_x")
s(f"R4_S_SUB_CO_U32 {T2}, {S_WAVE}, R_IMM(2)")
s(f"G1250_S_MUL_I32 {T0}, {T2}, S_LIT32, {MT // 2}           ; first row in the tile")
s(f"G1250_S_MUL_I32 {S_D0 + 1}, {T0}, S_LIT32, {STR}")
s(f"G1250_S_ADD_CO_I32 {S_D0 + 1}, {S_D0 + 1}, S_LIT32, {WB}")
s(f"R4_S_ADD_CO_U32 {T0}, {T0}, {S_ROWB}")
s(f"R4_S_SUB_CO_U32 {T4}, {S_M}, R_IMM(1)")
s(f"G1250_S_MIN_U32 {T0}, {T0}, {T4}                         ; no rows: load the last one again (unused)")
s(f"R4_S_SUB_CO_U32 {T2}, {S_M}, {T0}")
a.smov(T1, MT // 2)
s(f"G1250_S_MIN_U32 {S_D1 + 4}, {T2}, {T1}")
s(f"R4_S_LSHR_B32 {T1}, {T0}, R_IMM(18)")
s(f"R4_S_LSHL_B32 {T0}, {T0}, R_IMM(14)")
s(f"R4_S_ADD_CO_U32 {T0}, {T0}, {T3}")
a.add64(S_D0 + 2, S_X, T0)
a.label(".d_ok")
s(f"R4_S_LSHL_B32 {S_D1 + 2}, {S_D1 + 4}, R_IMM(16)")
s(f"G1250_S_AND_B32 {S_D0 + 3}, {S_D0 + 3}, S_LIT32, 0x01ffffff")
s(f"G1250_S_BITSET1_B32 {S_D0 + 3}, R_IMM(31)")


def tdm():
    s(f"G1250_TENSOR_LOAD_TO_LDS {S_D0}, {S_D1}")
    s(f"G1250_S_ADD_CO_I32 {S_D0 + 1}, {S_D0 + 1}, S_LIT32, {STG}")
    s(f"G1250_S_ADD_NC_U64 {S_D0 + 2}, {S_D0 + 2}, S_LIT32, 128")


a.sadd(S_LEND, S_D0 + 1, RING * STG)  # end of the ring for this wave's part


def first_loads():
    for i in range(RING):
        tdm()
    a.sadd(S_D0 + 1, S_D0 + 1, -RING * STG & 0xFFFFFFFF)


first_loads()
# ---- lane constants
a.v2("R4_V_AND_B32_E32", V_L, "R_IMM(31)", 0)
a.v2("R4_V_AND_B32_E32", V_R, "R_IMM(15)", V_L)
a.v2("R4_V_LSHRREV_B32_E32", V_H, "R_IMM(4)", V_L)
for r, n in ((V_L16, 4), (V_L4, 2), (V_L2, 1)):
    a.v2("R4_V_LSHLREV_B32_E32", r, f"R_IMM({n})", V_L)
a.v1("R4_V_MOV_B32_E32", V_Z, "R_IMM(0)")
a.v2("R4_V_XOR_B32_E32", V_SG, "R_IMM(1)", V_L)
a.v2("R4_V_LSHLREV_B32_E32", V_SG, "R_IMM(31)", V_SG)  # sign bit in the even lanes
a.smov(T0, STR)
a.v3("G1250_V_MUL_LO_U32", V_BX, V(V_R), T0)
a.v3("G1250_V_LSHL_ADD_U32", V_BX, V(V_H), "R_IMM(5)", V(V_BX))  # r * 144 + half * 32
s(f"R4_S_AND_B32 {T1}, {S_WAVE}, R_IMM(1)")
s(f"G1250_S_MUL_I32 {T1}, {T1}, S_LIT32, {64 * STR}")
a.v2("R4_V_ADD_NC_U32_E32", V_BW, T1, V_BX)  # weights: the wave's 64 columns
s(f"R4_S_LSHR_B32 {T1}, {S_WAVE}, R_IMM(1)")
s(f"G1250_S_MUL_I32 {T1}, {T1}, S_LIT32, {MT // 2 * STR}")
s(f"G1250_S_ADD_CO_I32 {T1}, {T1}, S_LIT32, {WB}")
a.v2("R4_V_ADD_NC_U32_E32", V_BX, T1, V_BX)  # activations: its half of the rows
a.v2("R4_V_LSHLREV_B32_E32", V_ST, "R_IMM(12)", V_H)
a.v3("G1250_V_LSHL_ADD_U32", V_ST, V(V_R), "R_IMM(4)", V(V_ST))  # partial store: half * 8 rows + column * 16
for r, x in ((S_ABS, 0x7FFFFFFF), (S_440, 0x43DC0000), (S_I440, 0x3B14F209), (S_XL, 0x76543210), (S_XH, 0xFEDCBA98)):
    a.smov(r, x)
FREQ = [
    0x3F800000,
    0x3F4E4BAD,
    0x3F263DE0,
    0x3F05F6EE,
    0x3ED7E89B,
    0x3EADFD00,
    0x3E8C3504,
    0x3E61F836,
    0x3E361888,
    0x3E12BD91,
    0x3DEC7FD7,
    0x3DBE94C7,
    0x3D99940E,
    0x3D778513,
    0x3D47763F,
    0x3D20BC1F,
    0x3D0186E3,
    0x3CD0C1A7,
    0x3CA8398C,
    0x3C879008,
    0x3C5A7BF5,
    0x3C301053,
    0x3C0DE12D,
    0x3BE4AA49,
    0x3BB8449D,
    0x3B947DAE,
    0x3B6F5211,
    0x3B40DAC6,
    0x3B1B690C,
    0x3AFA78EE,
    0x3AC9D761,
    0x3AA2A6F9,
    0x3A831270,
    0x3A533F28,
    0x3A2A3B42,
    0x3A092E06,
    0x39DD172A,
    0x39B229FD,
    0x398F9273,
    0x39676491,
    0x393A7759,
    0x39164327,
    0x38F22CE7,
    0x38C327B7,
    0x389D43A4,
    0x387D75D3,
    0x384C3FC4,
    0x382497AE,
    0x3804A2B5,
    0x37D5C443,
    0x37AC431D,
    0x378AD0F2,
    0x375FBA55,
    0x37344A0A,
    0x371148E4,
    0x36EA273C,
    0x36BCB0C0,
    0x36980E06,
    0x3675106B,
    0x36457BAE,
    0x361F23EC,
    0x36003DEC,
    0x35CEAF80,
    0x35A68E49,
]  # f32(1e6^(-2 i / 128)), as in k_cb_qkv_rope_paged_kv_fp8_ergo
assert len(FREQ) == 64


def dpp(op, d, x, y, ctl):
    """VOP2 d = x(permuted lanes) op y, or VOP1 v_mov"""
    y_ = [] if y is None else [y]
    w = op | 0xFA | (d << 17) | (0 if y is None else y << 9)
    a.bank(V(d), V(x), None if y is None else V(y))
    a.valu(f"dd 0x{w:08x}, 0x{0xFF000000 | (ctl << 8) | x:08x}   ; dpp", [d], [x, *y_])


ADD, MUL, MAX, MOV = 0x06000000, 0x10000000, 0x2C000000, 0x7E000200


def rows_setup(P):
    """rows of wave S_E of the head: groups S_E, S_E + NWH, .. of the tile, 4 lanes each. Their positions and pages"""
    s(f"R4_S_LSHL_B32 {T0}, {S_E}, R_IMM(2)")
    s(f"R4_S_ADD_CO_U32 {T0}, {T0}, {S_ROWB}")
    a.smov(T1, 4 * NWH)
    a.v2("R4_V_LSHRREV_B32_E32", V_T, "R_IMM(2)", V_L)
    a.v3("G1250_V_MUL_LO_U32", V_T, V(V_T), T1)
    a.v2("R4_V_AND_B32_E32", V_T + 1, "R_IMM(3)", V_L)
    a.v2("R4_V_ADD_NC_U32_E32", V_T, V(V_T + 1), V_T)
    s(f"R4_S_SUB_CO_U32 {T1}, {S_M}, R_IMM(1)")
    for i in range(NSET):
        a.v2("R4_V_ADD_NC_U32_E32", V_T + 2 + i, T0, V_T)
        a.v2("G1250_V_MIN_U32_E32", V_T + 2 + i, T1, V_T + 2 + i)  # past the end: the last row (unused)
        a.v2("R4_V_LSHLREV_B32_E32", V_T + 2 + i, "R_IMM(3)", V_T + 2 + i)
        a.load(V_POS[i], V_T + 2 + i, S_META, 0, ("meta", i), n=2)
        a.sadd(T0, T0, 32 * NWH)
    a.need(("meta", NSET - 1))
    for i in range(NSET):
        a.v1("R4_V_CVT_F32_U32_E32", V_PF[i], V(V_POS[i]))
    s(f"R4_S_CMP_GE_U32 {S_HEAD}, R_IMM({NQ})")
    a.br(f"R4_S_CBRANCH_SCC0 .nopg_{P}")
    for i in range(NSET):
        a.v3("G1250_V_MUL_LO_U32", V_T + i, V(V_POS[i] + 1), S_MPR)
        a.v2("R4_V_LSHRREV_B32_E32", V_T + 2, "R_IMM(4)", V_POS[i])
        a.v2("R4_V_ADD_NC_U32_E32", V_T + i, V(V_T + i), V_T + 2)
        a.v2("R4_V_LSHLREV_B32_E32", V_T + i, "R_IMM(2)", V_T + i)
        a.load(V_PG[i], V_T + i, S_BT, 0, ("pg",), n=1)
    a.lq.clear()  # waited for with the partials, before its first use
    a.label(f".nopg_{P}")


s(f"R4_S_CMP_LT_U32 {S_HEAD}, R_IMM({NQ})")
s(f"G1250_S_CSELECT_B32 {T2}, {S_QNW}, {S_KNW}")
s(f"G1250_S_CSELECT_B32 {T3}, {S_QNW + 1}, {S_KNW + 1}")
for g in range(4):
    a.load(V_NW + g, V_L4, T2, g * 128, ("nw",), n=1)
rows_setup("s")
s(f"R4_S_CMP_GE_U32 {S_HEAD}, R_IMM({NQ + 2})")
s(f"G1250_S_CSELECT_B32 {T0}, R_IMM(1), {S_FULL}")
s(f"R4_S_CMP_EQ_U32 {T0}, R_IMM(0)")
a.br("R4_S_CBRANCH_SCC0 .norope")
for i in range(64):  # columns 2 i, 2 i + 1
    a.valu(
        f"G1250_V_WRITELANE_B32 {V_FQ + (i >> 4)}, 255, R_IMM({2 * (i & 15)}), 128, 0, {FREQ[i]:#x}",
        [V_FQ + (i >> 4)],
        [],
    )
for g in range(4):
    dpp(MOV, V_FQ + g, V_FQ + g, None, 0xA0)
a.label(".norope")

# ---- GEMM: a loop of two stages, one for each pair of buffers; S_LEFT = stages left after the current one
s(f"R4_S_MOV_B32 {S_SLOT}, R_IMM(0)")


def addr(p):
    """LDS addresses of the stage at S_SLOT; S_SLOT -> next slot"""
    a.v2("R4_V_ADD_NC_U32_E32", V_AW[p], S_SLOT, V_BW)
    a.v2("R4_V_ADD_NC_U32_E32", V_AX[p], S_SLOT, V_BX)
    s(f"G1250_S_ADD_CO_I32 {S_SLOT}, {S_SLOT}, S_LIT32, {STG}")
    s(f"G1250_S_CMP_EQ_U32 {S_SLOT}, S_LIT32, {RING * STG}")
    s(f"G1250_S_CSELECT_B32 {S_SLOT}, R_IMM(0), {S_SLOT}")


def loads(p, kh):
    for b in range(B2):
        for q in range(2):
            yield WR(p, kh, b) + 4 * q, V_AW[p], b * 16 * STR + kh * 64 + 16 * q, ("w", kh, b)
    for r in range(R2):
        for q in range(2):
            yield XR(p, kh, r) + 4 * q, V_AX[p], r * 16 * STR + kh * 64 + 16 * q, ("x", kh, r)


def mul(p, kh, nxt=(), acc=True):
    """half stage kh of stage p; loads of nxt go out between the matrix instructions"""
    nxt = iter(nxt)
    for r in range(R2):
        for b in range(B2):
            a.dneed(("w", kh, b))
            a.dneed(("x", kh, r))
            a.mul(AR(r, b), XR(p, kh, r), WR(p, kh, b), acc)
            for ld in [next(nxt, None)]:
                if ld:
                    a.lds(*ld)
    for ld in nxt:
        a.lds(*ld)


def wait_stage(n):
    s(f"G1250_S_WAIT_TENSORCNT {n}")
    s("G1250_S_BARRIER_SIGNAL R_NEG(1)")
    s("G1250_S_BARRIER_WAIT 0xffff")


def barrier():
    s("G1250_S_BARRIER_SIGNAL R_NEG(1)")
    s("G1250_S_BARRIER_WAIT 0xffff")


def stage(p):
    """a stage whose first half is on its way to the registers. After the last one it loads old data once more (unused)"""
    addr(p ^ 1)
    mul(p, 0, loads(p, 1))
    # the next stage must be in LDS: S_LEFT - 1 tensor loads may be under way for later ones, RING - 3 while the ring is refilled
    s(f"G1250_S_WAIT_TENSORCNT {RING - 3}")
    for n in range(RING - 4, -1, -1):
        s(f"R4_S_CMP_LT_U32 {S_LEFT}, R_IMM({n + 2})")
        a.br(f"R4_S_CBRANCH_SCC0 .w{p}")
        s(f"G1250_S_WAIT_TENSORCNT {n}")
    a.label(f".w{p}")
    barrier()
    s(f"R4_S_CMP_LT_U32 {S_LEFT}, R_IMM({RING - 1})")
    a.br(f"R4_S_CBRANCH_SCC1 .f{p}")
    tdm()
    s(f"R4_S_CMP_EQ_U32 {S_D0 + 1}, {S_LEND}")
    s(f"G1250_S_CSELECT_B32 {T0}, S_LIT32, R_IMM(0), {RING * STG}")
    s(f"R4_S_SUB_CO_U32 {S_D0 + 1}, {S_D0 + 1}, {T0}")
    a.label(f".f{p}")
    mul(p, 1, loads(p ^ 1, 0))
    s(f"R4_S_SUB_CO_U32 {S_LEFT}, {S_LEFT}, R_IMM(1)            ; carry: that was the last one")


a.dq.clear()
s(f"G1250_S_WAIT_TENSORCNT {RING - 1}")
barrier()
addr(0)
for ld in loads(0, 0):
    a.lds(*ld)
addr(1)
mul(0, 0, loads(0, 1), False)
s(f"G1250_S_WAIT_TENSORCNT {RING - 2}")
barrier()
mul(0, 1, loads(1, 0))
s(f"R4_S_SUB_CO_U32 {S_LEFT}, {S_NST}, R_IMM(2)")
inflight = list(a.dq)
for p in (1, 0):
    a.label(f".p{p}")
    a.dq[:] = inflight
    stage(p)
    assert a.dq == inflight
    a.br("R4_S_CBRANCH_SCC1 .sums" if p else "R4_S_CBRANCH_SCC0 .p1")
a.label(".sums")
s("R4_S_WAIT_DSCNT 0                        ; the unused loads: their registers are used again")
a.done(a.dq, len(a.dq))
# ---- partials [tile][head][slice][group][128 columns][4 rows]
s(f"G1250_S_MUL_I32 {T3}, {S_TH}, S_LIT32, {S}")
s(f"R4_S_ADD_CO_U32 {T3}, {T3}, {S_SLICE}")
s(f"G1250_S_MUL_I32 {T3}, {T3}, S_LIT32, {MT * 512}")
s(f"R4_S_LSHR_B32 {T4}, {S_WAVE}, R_IMM(1)")
s(f"G1250_S_MUL_I32 {T4}, {T4}, S_LIT32, {MT // 2 * 512}")
s(f"R4_S_ADD_CO_U32 {T3}, {T3}, {T4}")
s(f"R4_S_AND_B32 {T4}, {S_WAVE}, R_IMM(1)")
s(f"R4_S_LSHL_B32 {T4}, {T4}, R_IMM(10)")
s(f"R4_S_ADD_CO_U32 {T3}, {T3}, {T4}")
a.add64(S_PARTP, S_PART, T3)
s("G1250_S_WAIT_ALU 0x0f9f")
for r in range(R2):
    for i in range(0, 8, 4):
        for b in range(B2):
            d = V(AR(r, b) + i)
            a.bank(None, V(V_ST), d)
            s(f"G1250_GLOBAL_STORE_B128 {V_ST}, {d & 255}, {S_PARTP}, {(r * 4 + i // 4) * 2048 + b * 256}, {DEV}")
a.bank0()
s("R4_S_WAIT_STORECNT 0")
a.wr, a.last = {}, {}


def atomic64(ret, vdata):
    """64-bit add to the head's word"""
    s("G1250_S_WAIT_ALU 0x0f9f")
    s(
        f"G1250_ENC_VGLOBAL 0x43, {ret or 0}, {V_Z}, {vdata}, {S_ST}, 0, {DEV}{'|M_TH(1)' if ret else ''}   ; global_atomic_add_u64"
    )
    s("G1250_S_WAIT_ALU 0xff83")


def pair(lo, hi):
    a.v1("R4_V_MOV_B32_E32", V_T, lo)
    a.v1("R4_V_MOV_B32_E32", V_T + 1, hi)


def rfl(d, v):
    a.valu(f"R4_V_READFIRSTLANE_B32 {d}, {v}", [], [v])


def arrive():
    """The slices of a head meet on one 64-bit word: bits 15:0 count arrivals (64 a dispatch, so bits 15:6 change when the last wave
    has stored its partials), bit 16 + e says that wave e left. A wave that has polled POLLS times leaves; the last one to arrive then
    does the rows of those as well. So the result does not depend on all workgroups running at once."""
    extra = (64 - NWH) // 4
    assert extra * 4 == 64 - NWH
    s(f"R4_S_CMP_EQ_U32 {S_SLICE}, R_IMM(0)")
    s(f"G1250_S_CSELECT_B32 {T0}, R_IMM({1 + extra}), R_IMM(1)")
    s(f"R4_S_LSHL_B32 {T1}, {S_TH}, R_IMM(7)")
    a.add64(S_ST, S_ST, T1)
    a.smov(S_TODO, 0)
    a.smov(S_TODO + 1, 0)
    pair(T0, "R_IMM(0)")
    s("R4_S_MOV_B32 S_EXEC_LO, R_IMM(1)")
    atomic64(V_T + 2, V_T)
    s("R4_S_WAIT_LOADCNT 0")
    rfl(S_OLD, V_T + 2)
    rfl(S_OLD + 1, V_T + 3)
    s(f"R4_S_ADD_CO_U32 {T1}, {S_OLD}, {T0}")
    s(f"R4_S_XOR_B32 {T2}, {T1}, {S_OLD}")
    s(f"R4_S_CMP_GE_U32 {T2}, R_IMM(64)")
    a.br("R4_S_CBRANCH_SCC1 .last")
    a.smov(S_CNT, POLLS)
    a.label(".poll")
    s("G1250_S_WAIT_ALU 0x0f9f")
    s(f"G1250_GLOBAL_LOAD_B32 {V_T + 2}, {V_Z}, {S_ST}, 0, {DEV}")
    s("R4_S_WAIT_LOADCNT 0")
    rfl(T1, V_T + 2)
    s(f"R4_S_XOR_B32 {T1}, {T1}, {S_OLD}")
    s(f"G1250_S_AND_B32 {T1}, {T1}, S_LIT32, 0xffc0")
    a.br("R4_S_CBRANCH_SCC1 .go")
    s(f"R4_S_SUB_CO_U32 {S_CNT}, {S_CNT}, R_IMM(1)")
    s(f"R4_S_CMP_EQ_U32 {S_CNT}, R_IMM(0)")
    a.br("R4_S_CBRANCH_SCC0 .poll")
    # leave, unless the last wave came in between (it did not see this bit then: take it back)
    s(f"R4_S_ADD_CO_U32 {T0}, {S_E}, R_IMM(16)")
    s(f"G1250_S_LSHL_B64 {T2}, R_IMM(1), {T0}")
    pair(T2, T3)
    atomic64(V_T + 2, V_T)
    s("R4_S_WAIT_LOADCNT 0")
    rfl(T1, V_T + 2)
    s(f"R4_S_XOR_B32 {T1}, {T1}, {S_OLD}")
    s(f"G1250_S_AND_B32 {T1}, {T1}, S_LIT32, 0xffc0")
    a.br("R4_S_CBRANCH_SCC1 .neg")
    s("R4_S_ENDPGM")
    # last wave: clear what it saw, keep the count within 7 bits
    a.label(".last")
    s(f"G1250_S_LSHR_B64 {S_TODO}, {S_OLD}, R_IMM(16)")
    s(f"G1250_S_AND_B32 {T2}, {S_OLD}, S_LIT32, 0xffff0000")
    s(f"G1250_S_AND_B32 {T1}, {T1}, S_LIT32, 128")
    s(f"R4_S_OR_B32 {T2}, {T2}, {T1}")
    s(f"R4_S_MOV_B32 {T3}, {S_OLD + 1}")
    s(f"R4_S_OR_B32 {T1}, {T2}, {T3}")
    a.br("R4_S_CBRANCH_SCC0 .go")
    a.label(".neg")
    s(f"R4_S_SUB_CO_U32 {T2}, R_IMM(0), {T2}")
    s(f"dd 0x{0x82800000 | (T3 << 16) | (T3 << 8) | 0x80:08x}   ; s_sub_co_ci_u32 T3, 0, T3")
    pair(T2, T3)
    atomic64(None, V_T)
    a.label(".go")
    s("R4_S_MOV_B32 S_EXEC_LO, R_NEG(1)")


arrive()
# ---- epilogue: the rows of wave S_E of the head, 4 at a time
a.label(".rows")
s(f"G1250_S_MUL_I32 {T0}, {S_TH}, S_LIT32, {S * MT * 512}")
s(f"R4_S_LSHL_B32 {T1}, {S_E}, R_IMM(11)")
s(f"R4_S_ADD_CO_U32 {T0}, {T0}, {T1}")
a.add64(S_A, S_PART, T0)
s(f"R4_S_LSHL_B32 {S_RJ}, {S_E}, R_IMM(2)")
s(f"R4_S_ADD_CO_U32 {S_RJ}, {S_RJ}, {S_ROWB}")
s(f"G1250_S_ADD_CO_I32 {S_END}, {S_ROWB}, S_LIT32, {MT}")
s(f"G1250_S_MIN_U32 {S_END}, {S_END}, {S_M}")
s(f"R4_S_MOV_B32 {S_LN}, R_IMM(0)")
s(f"R4_S_AND_B32 {S_KVH}, {S_HEAD}, R_IMM(1)                 ; kv head")
s(f"R4_S_CMP_GE_U32 {S_HEAD}, R_IMM({NQ + 2})")
for q in range(2):
    s(f"G1250_S_CSELECT_B32 {S_POOL + q}, {S_VP + q}, {S_KP + q}")
    s(f"G1250_S_CSELECT_B32 {S_SPOOL + q}, {S_VSC + q}, {S_KSC + q}")
s("R4_S_WAIT_LOADCNT 0                      ; norm weight, pages")
a.lq.clear()
s(f"R4_S_MOV_B32 {T1}, {S_RJ}")
for n in range(NG):
    s(f"R4_S_CMP_LT_U32 {T1}, {S_END}")
    a.br("R4_S_CBRANCH_SCC0 .loaded" if n else "R4_S_CBRANCH_SCC0 .end")  # no group at all: done
    for k in range(S):
        for g in range(4):
            a.load(PRT + 16 * (n * S + k) + 4 * g, V_L16, S_A, n * NWH * 2048 + k * MT * 512 + g * 512, ("part", n))
    a.sadd(T1, T1, 4 * NWH)
a.label(".loaded")
a.lq.clear()
s("R4_S_WAIT_LOADCNT 0")
a.va.clear()
a.rd = {}
for n in range(NG):  # sums of group n -> PRT + 16 n: never over partials that are still to be read
    for i in range(0, 16, 2):
        q = [V(PRT + 16 * (n * S + k) + i) for k in range(S)]
        a.pk("G1250_V_PK_ADD_F32", PRT + 16 * n + i, q[1], q[0])
        for k in range(2, S):
            a.pk("G1250_V_PK_ADD_F32", PRT + 16 * n + i, q[k], V(PRT + 16 * n + i))


def X(g, k):
    return PRT + 4 * g + k  # columns 32 g .. of row k of the group


def fold(op, t):
    """the lanes of v[t + k] folded into one value in every lane, k = 0..3; needs v[t + 4..7]"""
    for ctl in (0x00B1, 0x004E, 0x0164, 0x0168):
        for k in range(4):
            dpp(op, t + k, t + k, t + k, ctl)
    for k in range(4):
        a.v3("G1250_V_PERMLANEX16_B32", t + 4 + k, V(t + k), S_XL, S_XH)


def store(mn, va, vs, off):
    va, vs = V(va), V(vs)
    a.bank(None, va, vs)
    a._mem([va, vs], "store")
    s(f"G1250_GLOBAL_STORE_{mn} {va & 255}, {vs & 255}, {S_AD}, {off}")


def stored():
    s("G1250_S_WAIT_ALU 0xff83")
    a.rd = {}


a.label(".group")
t = V_T
s(f"R4_S_CMP_GE_U32 {S_HEAD}, R_IMM({NQ + 2})")
a.br("R4_S_CBRANCH_SCC1 .kv")
for k in range(4):
    a.v2("R4_V_MUL_F32_E32", t + k, V(X(0, k)), X(0, k))
for g in range(1, 4):
    for k in range(4):
        a.bank(V(t + k), V(X(g, k)), V(X(g, k)))
        a.valu(f"R4_V_FMAC_F32_E32 {t + k}, R_VSRC({X(g, k)}), {X(g, k)}", [t + k], [t + k, X(g, k)])
fold(ADD, t)
for k in range(4):
    a.v2("R4_V_ADD_F32_E32", t + k, V(t + k), t + 4 + k)
for k in range(4):
    a.valu(f"R4_V_MUL_F32_LIT {t + k}, 0x3C000000, {t + k}", [t + k], [t + k])
for k in range(4):
    a.valu(f"R4_V_ADD_F32_LIT {t + k}, 0x2B8CBCCC, {t + k}", [t + k], [t + k])
for k in range(4):
    a.v1("R4_V_RSQ_F32_E32", t + k, V(t + k))
for g in range(4):
    for k in range(4):
        a.v2("R4_V_MUL_F32_E32", X(g, k), V(X(g, k)), t + k)
for g in range(4):
    for k in range(4):
        a.v2("R4_V_MUL_F32_E32", X(g, k), V(X(g, k)), V_NW + g)
s(f"R4_S_CMP_EQ_U32 {S_FULL}, R_IMM(0)")
a.br("R4_S_CBRANCH_SCC0 .nr")
for k in range(4):  # column c: x cos -+ (its partner c ^ 1) sin
    an, co, si, w = t + 8, t + 12, t + 16, t + 20
    s(f"R4_S_ADD_CO_U32 {T1}, {S_LN}, R_IMM({k})")
    a.rlane(T0, V_PF[0], T1)
    for g in range(4):
        a.v2("R4_V_MUL_F32_E32", an + g, T0, V_FQ + g)
    for g in range(4):
        a.v2("R4_V_MUL_F32_E32", an + g, "R_INV2PI", an + g)
    for g in range(4):
        a.v1("QT_V_FRACT_F32", an + g, V(an + g))
    for g in range(4):
        a.v1("R4_V_COS_F32_E32", co + g, V(an + g))
        a.v1("R4_V_SIN_F32_E32", si + g, V(an + g))
    for g in range(4):
        a.v2("R4_V_XOR_B32_E32", si + g, V(si + g), V_SG)
    for g in range(4):
        dpp(MUL, w + g, X(g, k), si + g, 0xB1)
    for g in range(4):
        a.v3("G1250_V_FMA_F32", X(g, k), V(co + g), V(X(g, k)), V(w + g))
a.label(".nr")
s(f"R4_S_CMP_LT_U32 {S_HEAD}, R_IMM({NQ})")
a.br("R4_S_CBRANCH_SCC0 .kv")
for g in range(4):
    for k in range(4):
        a.v2("R4_V_MUL_F32_E32", X(g, k), S_QSC, X(g, k))
s(f"G1250_S_LSHL_B32 {T3}, {S_RJ}, R_IMM(4)")
s(f"R4_S_ADD_CO_U32 {T3}, {T3}, {S_HEAD}")
s(f"R4_S_LSHL_B32 {T3}, {T3}, R_IMM(9)")
a.add64(S_AD, S_QOUT, T3)
for k in range(4):
    if k:
        s(f"R4_S_ADD_CO_U32 {T1}, {S_RJ}, R_IMM({k})")
        s(f"R4_S_CMP_LT_U32 {T1}, {S_END}")
        a.br("R4_S_CBRANCH_SCC0 .next")
    for g in range(4):
        store("B32", V_L4, X(g, k), k * 8192 + g * 128)
a.br("R4_S_BRANCH .next")
# K or V
a.label(".kv")
sc, inv, pk, sh, one = t + 8, t + 12, t + 16, t + 20, t + 24
s(f"G1250_S_OR_B32 {T3}, {S_KSC}, {S_KSC + 1}")
s(f"R4_S_CMP_EQ_U32 {T3}, R_IMM(0)")
a.br("R4_S_CBRANCH_SCC0 .fp8")
for k in range(4):
    a.v3("G1250_V_CVT_PK_BF16_F32", pk + k, V(X(0, k)), V(X(1, k)))
    a.v3("G1250_V_CVT_PK_BF16_F32", sh + k, V(X(2, k)), V(X(3, k)))
a.br("R4_S_BRANCH .kvst")
a.label(".fp8")
for k in range(4):
    a.v2("R4_V_AND_B32_E32", t + k, S_ABS, X(0, k))
for g in range(1, 4):
    for k in range(4):
        a.v2("R4_V_AND_B32_E32", t + 4 + k, S_ABS, X(g, k))
    for k in range(4):
        a.v2("R4_V_MAX_NUM_F32_E32", t + k, V(t + k), t + 4 + k)
fold(MAX, t)
for k in range(4):
    a.v2("R4_V_MAX_NUM_F32_E32", t + k, V(t + k), t + 4 + k)
a.v1("R4_V_MOV_B32_E32", one, "R_F1")
for k in range(4):
    a.v2("R4_V_MUL_F32_E32", sc + k, S_I440, t + k)
for k in range(4):
    a.v1("R4_V_RCP_F32_E32", inv + k, V(t + k))
for k in range(4):
    a.v2("R4_V_MUL_F32_E32", inv + k, S_440, inv + k)
for k in range(4):
    a.cmp("R4_V_CMP_EQ_U32_E32", "R_IMM(0)", t + k)
    a.v2("R4_V_CNDMASK_B32_E32", sc + k, V(sc + k), one)  # scale
    a.v2("R4_V_CNDMASK_B32_E32", inv + k, V(inv + k), one)  # 1 / scale
for g in range(4):
    for k in range(4):
        a.v2("R4_V_MUL_F32_E32", X(g, k), V(X(g, k)), inv + k)
for hi, p in ((0xD7690000, 0), (0xD7694000, 2)):
    for k in range(4):
        x, y = X(p, k), X(p + 1, k)
        a.bank(V(pk + k), V(x), V(y))
        a.valu(
            f"dd 0x{hi | (pk + k):08x}, 0x{0x02000000 | ((256 + y) << 9) | (256 + x):08x}   ; v_cvt_pk_fp8_f32",
            [pk + k],
            [pk + k, x, y],
        )
for k in range(4):
    a.v2("R4_V_LSHRREV_B32_E32", sh + k, "R_IMM(8)", pk + k)
a.label(".kvst")
s("G1250_S_WAIT_ALU 0x0f9f                 ; two paths meet: all results are in the registers")
a.wr, a.last = {}, {}
for k in range(4):
    if k:
        s(f"R4_S_ADD_CO_U32 {T1}, {S_RJ}, R_IMM({k})")
        s(f"R4_S_CMP_LT_U32 {T1}, {S_END}")
        a.br("R4_S_CBRANCH_SCC0 .next")
    s(f"R4_S_ADD_CO_U32 {T0}, {S_LN}, R_IMM({k})")
    a.rlane(T2, V_PG[0], T0)
    a.rlane(T1, V_POS[0], T0)
    s(f"G1250_S_CMP_EQ_U32 {T2}, R_NEG(1)")
    a.br(f"R4_S_CBRANCH_SCC1 .kvn{k}")
    s(f"R4_S_AND_B32 {S_E15}, {T1}, R_IMM(15)")
    s(f"R4_S_LSHL_B32 {S_IDX}, {T2}, R_IMM(4)")
    s(f"R4_S_ADD_CO_U32 {S_IDX}, {S_IDX}, {S_E15}")
    s(f"G1250_S_LSHL1_ADD_U32 {S_IDX}, {S_IDX}, {S_KVH}             ; (page * 16 + slot) * 2 + kv head")
    s(f"R4_S_CMP_EQ_U32 {T3}, R_IMM(0)")
    a.br(f"R4_S_CBRANCH_SCC0 .f8s{k}")
    s(f"R4_S_LSHR_B32 {T4}, {S_IDX}, R_IMM(24)")
    s(f"R4_S_LSHL_B32 {S_IDX}, {S_IDX}, R_IMM(8)")
    s(f"R4_S_ADD_CO_U32 {S_AD}, {S_POOL}, {S_IDX}")
    s(f"R4_S_ADD_CO_CI_U32 {S_AD + 1}, {S_POOL + 1}, {T4}")
    store("B16", V_L2, pk + k, 0)
    store("D16_HI_B16", V_L2, pk + k, 64)
    store("B16", V_L2, sh + k, 128)
    store("D16_HI_B16", V_L2, sh + k, 192)
    a.br(f"R4_S_BRANCH .kvn{k}")
    a.label(f".f8s{k}")
    s(f"R4_S_LSHR_B32 {T4}, {S_IDX}, R_IMM(25)")
    s(f"R4_S_LSHL_B32 {S_IDX}, {S_IDX}, R_IMM(7)")
    s(f"R4_S_ADD_CO_U32 {S_AD}, {S_POOL}, {S_IDX}")
    s(f"R4_S_ADD_CO_CI_U32 {S_AD + 1}, {S_POOL + 1}, {T4}")
    store("B8", V_L, pk + k, 0)
    store("B8", V_L, sh + k, 32)
    store("D16_HI_B8", V_L, pk + k, 64)
    store("D16_HI_B8", V_L, sh + k, 96)
    # scale[(page * 2 + kv head) * 16 + slot]
    s(f"R4_S_LSHL_B32 {T4}, {T2}, R_IMM(1)")
    s(f"R4_S_ADD_CO_U32 {T4}, {T4}, {S_KVH}")
    s(f"R4_S_LSHL_B32 {T4}, {T4}, R_IMM(4)")
    s(f"R4_S_ADD_CO_U32 {T4}, {T4}, {S_E15}")
    s(f"R4_S_LSHL_B32 {T4}, {T4}, R_IMM(2)")
    a.add64(S_SCP, S_SPOOL, T4)
    s("R4_S_MOV_B32 S_EXEC_LO, R_IMM(1)")
    a.g_store(V_Z, sc + k, S_SCP, 0, 1)
    s("R4_S_MOV_B32 S_EXEC_LO, R_NEG(1)")
    a.label(f".kvn{k}")
    stored()
a.label(".next")
stored()
s(f"G1250_S_ADD_CO_I32 {S_RJ}, {S_RJ}, S_LIT32, {4 * NWH}")
s(f"R4_S_ADD_CO_U32 {S_LN}, {S_LN}, R_IMM(4)")
s(f"R4_S_CMP_LT_U32 {S_RJ}, {S_END}")
a.br("R4_S_CBRANCH_SCC0 .end")
for i in range(16 * (NG - 1)):
    a.v1("R4_V_MOV_B32_E32", PRT + i, V(PRT + 16 + i))
if NSET > 1:  # after 8 groups: the second registers
    s(f"R4_S_CMP_LT_U32 {S_LN}, R_IMM(32)")
    a.br("R4_S_CBRANCH_SCC1 .group")
    s(f"R4_S_MOV_B32 {S_LN}, R_IMM(0)")
    for x, y in ((V_PG[0], V_PG[1]), (V_PF[0], V_PF[1]), (V_POS[0], V_POS[1])):
        a.v1("R4_V_MOV_B32_E32", x, V(y))
a.br("R4_S_BRANCH .group")
a.label(".end")
# the last wave goes on with the rows of a wave that left
s(f"R4_S_OR_B32 {T0}, {S_TODO}, {S_TODO + 1}")
a.br("R4_S_CBRANCH_SCC1 .take")
s("R4_S_ENDPGM")
a.label(".take")
s(f"dd 0x{0xBE800900 | (S_E << 16) | S_TODO:08x}   ; s_ctz_i32_b64")
s(f"dd 0x{0xBE801100 | (S_TODO << 16) | S_E:08x}   ; s_bitset0_b64")
rows_setup("t")
a.br("R4_S_BRANCH .rows")
s("times 4096 dd 0xBF800000            ; instruction prefetch reads past s_endpgm")
a.write(
    OUT,
    f"""; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; k_cb_qkv_tiles_m{MT}_s{S}_ergo.asm: QKV GEMM, q/k norm, RoPE and paged KV write in one dispatch, tiles of {MT} rows, {S} K slices.
; Generated: python3 gen/gen_qkv_tiles.py <this file> {MT} {S} (contract and method: see there).
bits 64
%include "gfx1250_ext.inc"
%macro QT_V_FRACT_F32 2
    G1250_ENC_VOP1 0x20, %1, %2, 0
%endmacro
""",
)
print(f"rows {MT} slices {S}: ring {RING}, lds {RING * STG}, stages {NSMAX - 1}..{NSMAX}, {NG} groups of 4 rows a wave")
