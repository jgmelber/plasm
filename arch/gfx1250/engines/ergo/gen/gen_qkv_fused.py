#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""gen_qkv_fused.py: k_cb_qkv_fused_rNN_ergo, the QKV GEMM, q/k RMSNorm, RoPE and paged KV write in one dispatch (M <= 224).

Usage: gen_qkv_fused.py <out.asm> <row blocks NRB: 1..14>      (NN = NRB = ceil(M / 16))

Replaces the QKV GEMM (with its split-K reduction) and k_cb_qkv_rope_paged_kv_fp8_ergo; the math is theirs. One image a
row-block count, because the code of one size fits the 32 KB instruction prefetch: with all sizes in one image and a cold
instruction cache the larger ones took twice as long.

Launch: grid 240 workgroups, block 128 (4 waves of 1,024 VGPRs), LDS min(11, 327680 / stage) * stage bytes with
stage = 18432 + 2304 NRB. Kernarg, 128 bytes:
  +0x00 u64 x             bf16 [M, 8192]
  +0x08 u64 w             bf16 [2560, 8192]: 16 Q, 2 K and 2 V heads of 128
  +0x10 u64 partials      scratch, 1,966,080 NRB bytes
  +0x18 u32 M
  +0x1C u32 is_full_attn  0: RoPE
  +0x20 u64 tok_meta      u64 [M]: seq_pos, req_slot (reads up to 48 ceil(NRB / 3) entries)
  +0x28 u64 block_table   u32 [reqs, max_pages_req], 0xFFFFFFFF: no page, K and V of the row are not written
  +0x30 u32 max_pages_req
  +0x34 f32 q_scale
  +0x38 u64 q_out         f32 [M, 16, 128]
  +0x40 u64 k_pool, +0x48 u64 v_pool, +0x50 u64 k_scale_pool (0: BF16 pools), +0x58 u64 v_scale_pool
  +0x60 u64 q_norm_w, +0x68 u64 k_norm_w     f32 [128]
  +0x70 u64 counters      20 x 128 bytes: zero before the first dispatch, then used by nothing else

Method: a workgroup computes one head over one of 12 K slices (10 or 11 stages of 64 K). All its loads (tensor loads to LDS)
go out at once. Each wave multiplies 32 columns and stores f32 partial sums; when all slices of the head are in memory (see
arrive()), the 48 waves of the head share its rows: sum of the 12 partials, norm, RoPE, output.
"""

import os
import sys

OUT, NRB = sys.argv[1], int(sys.argv[2])  # one image a row-block count: M in 16 NRB - 15 .. 16 NRB
S = 12  # K slices a head
NRB_MAX = 14
POLLS = int(os.environ.get("QF_POLLS", "4000"))  # polls before a wave leaves its rows to the last one (1: test builds)
KST = 64  # K a stage: 128-byte TDM rows
STR = 144  # LDS row stride
NW = 4
LDSMAX = 327680
WB = 128 * STR  # weight part of a stage
NHEAD, NQ = 20, 16
NSTU = 8192 // KST  # K units over all slices
NSMAX = -(-NSTU // S)
assert NSTU // S >= NSMAX - 1

# SGPRs. s2..s17 are preloaded
S_X, S_W, S_PART, S_M, S_FULL, S_META, S_BT, S_MPR, S_QSC, S_QOUT = 2, 4, 6, 8, 9, 10, 12, 14, 15, 16
S_KP, S_VP, S_KSC, S_VSC, S_QNW, S_KNW = 20, 22, 24, 26, 28, 30
S_D0, S_D1 = 32, 40
S_HEAD, S_SLICE, S_WAVE, S_NST = 36, 37, 38, 39
S_K0, S_CNT, S_SLOT, S_STG, S_LEND = 48, 49, 50, 51, 52
T0, T1, T2, T3, T4, T5 = 54, 55, 56, 57, 58, 59
S_PARTP = 60  # store / load base of the partials
S_BTP = 62
S_ROW = 64  # rows of this wave: 64..68
S_POS = 70  # pos, slot of the rows: 70..79
S_PG = 80  # pages 80..84
S_ABS, S_440, S_I440 = 86, 87, 88
S_SAVE = 89
S_A = 90  # 90..93 store addresses
S_IDX, S_E15 = 94, 95
S_ST = 96  # arrival counters
S_OLD = 98
S_TODO = 100  # 100, 101: waves whose rows the last one takes over

# VGPRs
V_R, V_H = 1, 2
V_BW, V_BX = 3, 4
V_AW, V_AX = [5, 6], [7, 8]
V_ST = 9
V_L16, V_L4, V_L8, V_Z, V_X16 = 10, 11, 12, 13, 14
V_T = 48  # scratch 48..63
WBUF = [16, 32]
V_ROPE = 64  # 4 a row: 64..83
V_NW = 84  # norm weight, 4
XBUF = [256, 256 + 8 * NRB_MAX]
ACC = 512
PRT = 768  # partials of the epilogue: S * 4 a row
RMAX = -(-NRB * 16 // (NW * S))  # rows a wave
VGPRS = 1024
assert 1 <= NRB <= NRB_MAX and XBUF[1] + 8 * NRB_MAX <= 512 and ACC + 16 * NRB_MAX <= 768 and PRT + RMAX * S * 4 <= 1024

out = []


def e(s=""):
    out.append(s)


cur = 0


def need(dst=None, s0=None, s1=None, s2=None):
    global cur
    mask = val = 0
    for sh, r in ((0, s0), (2, s1), (4, s2), (6, dst)):
        if r is None:
            continue
        mask |= 3 << sh
        val |= (r >> 8) << sh
    if (cur & mask) != val:
        new = (cur & ~mask) | val
        e(f"    G1250_S_SET_VGPR_MSB 0x{(cur << 8) | new:x}")
        cur = new


def mode0():
    global cur
    if cur:
        e(f"    G1250_S_SET_VGPR_MSB 0x{cur << 8:x}")
        cur = 0


def label(n):
    mode0()
    e(f"{n}:")


def br(s):
    mode0()
    e(f"    {s}")


def lo(r):
    return r & 255


VA = "    G1250_S_WAIT_ALU 0x0f9f"
VS = "    G1250_S_WAIT_ALU 0xff83"


class DSQ:
    def __init__(self):
        self.q = []

    def issue(self, t):
        self.q.append(t)

    def need(self, t):
        if t in self.q:
            i = len(self.q) - 1 - self.q[::-1].index(t)
            e(f"    R4_S_WAIT_DSCNT {len(self.q) - i - 1}")
            self.q = self.q[i + 1 :]


DS = DSQ()


def wmma(d, a, b):
    need(d, a, b, d)
    e(f"    G1250_V_WMMA_F32_16X16X32_BF16 {lo(d)}, {lo(a)}, {lo(b)}, {lo(d)}")


def dsl(d, a, off, tag):
    if len(DS.q) >= 58:
        i = len(DS.q) - 48
        e("    R4_S_WAIT_DSCNT 48")
        DS.q = DS.q[i:]
    need(d, a)
    e(f"    R4_DS_LOAD_B128 {lo(d)}, {lo(a)}, {off}")
    DS.issue(tag)


def v1(mn, d, a):
    need(d, a)
    e(f"    {mn} {lo(d)}, R_VSRC({lo(a)})")


def v2(mn, d, a, b):
    need(d, a, b)
    e(f"    {mn} {lo(d)}, R_VSRC({lo(a)}), {lo(b)}")


def v2s(mn, d, s, b):
    need(d, None, b)
    e(f"    {mn} {lo(d)}, {s}, {lo(b)}")


def lit(s, v):
    e(f"    R4_S_MOV_B32_LIT {s}, {v:#x}" if v > 64 else f"    R4_S_MOV_B32 {s}, R_IMM({v})")


def add64(d, a, b32):
    """s[d:d+1] = s[a:a+1] + zext(s[b32])"""
    e(f"    R4_S_ADD_CO_U32 {d}, {a}, {b32}")
    e(f"    R4_S_ADD_CO_CI_U32 {d + 1}, {a + 1}, R_IMM(0)")


# ------------------------------------------------------------------------------------------------ prologue
e("; Copyright (C) 2026 Advanced Micro Devices, Inc.")
e("; SPDX-License-Identifier: MIT")
e(
    f"; k_cb_qkv_fused_r{NRB:02d}_ergo.asm: QKV GEMM, q/k norm, RoPE and paged KV write in one dispatch, {16 * NRB - 15} to {16 * NRB} rows. Generated:"
)
e(f"; python3 gen/gen_qkv_fused.py <this file> {NRB} (contract and method: see there).")
e("bits 64")
e('%include "gfx1250_ext.inc"')
e("    dd 0, 0, 128, 0")
e("    dq 256")
e("    times 20 db 0")
e("    dd 0x00000010")
e(f"    dd 0x{0xE00F0000 | ((VGPRS - 1) // 16):08x}")
e("    dd 0x00000384   ; user SGPRs: kernarg pointer")
e("    dw 0x0408")
e("    dw 0")
e("    dd 0")
e("    times (256 - 64) db 0")
e("    G1250_S_SETREG_IMM32_B32 HWREG(26, 0, 2), 0x2")
e(f"    G1250_S_LOAD_B64 {S_X}, 0, 0")
e(f"    G1250_S_LOAD_B256 {S_W}, 0, 8")
e(f"    G1250_S_LOAD_B128 {S_BT}, 0, 40")
e(f"    G1250_S_LOAD_B64 {S_QOUT}, 0, 56")
lit(T0, (2**32 + S - 1) // S)
e(f"    G1250_S_MUL_HI_U32 {S_HEAD}, S_TTMP9, {T0}        ; workgroup / S")
e(f"    G1250_S_MUL_I32 {T1}, {S_HEAD}, S_LIT32, {S}")
e(f"    R4_S_SUB_CO_U32 {S_SLICE}, S_TTMP9, {T1}          ; K slice")
e(f"    G1250_S_LOAD_B64 {S_ST}, 0, 112")
e(f"    G1250_S_BFE_U32 {S_WAVE}, S_TTMP(8), 255, 0x50019")
e(f"    G1250_S_LOAD_B256 {S_KP}, 0, 64")
e(f"    G1250_S_LOAD_B128 {S_QNW}, 0, 96")
e("    R4_S_WAIT_KMCNT 0")
# rows of the epilogue: slice * 4 + wave + 4 S j
e(f"    G1250_S_LSHL2_ADD_U32 {S_ROW}, {S_SLICE}, {S_WAVE}")
for j in range(1, RMAX):
    e(f"    G1250_S_ADD_CO_I32 {S_ROW + j}, {S_ROW + j - 1}, S_LIT32, {NW * S}")
for j in range(RMAX):
    e(f"    R4_S_LSHL_B32 {T0}, {S_ROW + j}, R_IMM(3)")
    e(f"    G1250_S_LOAD_B64 {S_POS + 2 * j}, {S_META}, 0, {T0}")
# K range of the slice, in stages
lit(T0, (2**32 + S - 1) // S)
e(f"    R4_S_LSHL_B32 {T1}, {S_SLICE}, R_IMM({NSTU.bit_length() - 1})")
e(f"    G1250_S_MUL_HI_U32 {S_K0}, {T1}, {T0}")
e(f"    G1250_S_ADD_CO_I32 {T1}, {T1}, S_LIT32, {NSTU}")
e(f"    G1250_S_MUL_HI_U32 {S_NST}, {T1}, {T0}")
e(f"    G1250_S_SUB_CO_I32 {S_NST}, {S_NST}, {S_K0}")
e(f"    R4_S_MOV_B32 {T5}, R_IMM({NRB})                      ; row blocks")
lit(S_STG, WB + NRB * 16 * STR)
# TDM descriptors: waves 0, 1 the weights (64 rows each), waves 2, 3 the activations (half the row blocks each)
e(f"    R4_S_MOV_B32 {S_D0}, R_IMM(1)")
e(f"    G1250_S_MOV_B32 {S_D1}, S_LIT32, 0x07100000")
e(f"    G1250_S_MOV_B32 {S_D1 + 1}, S_LIT32, {128 << 16}")
e(f"    G1250_S_MOV_B32 {S_D1 + 3}, S_LIT32, {128 << 16}")
e(f"    G1250_S_MOVK_I32 {S_D1 + 5}, 16384")
e(f"    R4_S_MOV_B32 {S_D1 + 6}, R_IMM(0)")
e(f"    R4_S_MOV_B32 {S_D1 + 7}, R_IMM(0)")
e(f"    R4_S_LSHL_B32 {T3}, {S_K0}, R_IMM(7)")
e(f"    R4_S_CMP_LT_U32 {S_WAVE}, R_IMM(2)")
br("R4_S_CBRANCH_SCC0 .d_x")
e(f"    R4_S_LSHL_B32 {T0}, {S_HEAD}, R_IMM(1)")
e(f"    R4_S_ADD_CO_U32 {T0}, {T0}, {S_WAVE}")
e(f"    R4_S_LSHL_B32 {T0}, {T0}, R_IMM(20)               ; 64 rows of 16 KB")
e(f"    R4_S_ADD_CO_U32 {T0}, {T0}, {T3}")
add64(S_D0 + 2, S_W, T0)
e(f"    G1250_S_MUL_I32 {S_D0 + 1}, {S_WAVE}, S_LIT32, {64 * STR}")
e(f"    R4_S_MOV_B32 {S_D1 + 4}, R_IMM(64)")
br("R4_S_BRANCH .d_ok")
label(".d_x")
e(f"    R4_S_LSHL_B32 {T1}, {T5}, R_IMM(3)                 ; rows of a half")
e(f"    R4_S_SUB_CO_U32 {T2}, {S_WAVE}, R_IMM(2)")
e(f"    R4_S_MUL_I32 {T0}, {T2}, {T1}                      ; first row")
e(f"    G1250_S_MUL_I32 {S_D0 + 1}, {T0}, S_LIT32, {STR}")
e(f"    G1250_S_ADD_CO_I32 {S_D0 + 1}, {S_D0 + 1}, S_LIT32, {WB}")
e(f"    R4_S_SUB_CO_U32 {T4}, {S_M}, R_IMM(1)")
e(f"    G1250_S_MIN_U32 {T0}, {T0}, {T4}                   ; no rows: load the last one again (unused)")
e(f"    R4_S_SUB_CO_U32 {T2}, {S_M}, {T0}")
e(f"    G1250_S_MIN_U32 {S_D1 + 4}, {T2}, {T1}")
e(f"    R4_S_LSHL_B32 {T0}, {T0}, R_IMM(14)")
e(f"    R4_S_ADD_CO_U32 {T0}, {T0}, {T3}")
add64(S_D0 + 2, S_X, T0)
label(".d_ok")
e(f"    R4_S_LSHL_B32 {S_D1 + 2}, {S_D1 + 4}, R_IMM(16)")
e(f"    G1250_S_AND_B32 {S_D0 + 3}, {S_D0 + 3}, S_LIT32, 0x01ffffff")
e(f"    G1250_S_BITSET1_B32 {S_D0 + 3}, R_IMM(31)")


def nring(nrb):
    return min(NSMAX, LDSMAX // (WB + nrb * 16 * STR))


def tdm():
    e(f"    G1250_TENSOR_LOAD_TO_LDS {S_D0}, {S_D1}")
    e(f"    R4_S_ADD_CO_U32 {S_D0 + 1}, {S_D0 + 1}, {S_STG}")
    e(f"    G1250_S_ADD_NC_U64 {S_D0 + 2}, {S_D0 + 2}, S_LIT32, 128")


# ------------------------------------------------------------------------------------------------ setup for every size
def setup(nrb):
    """after the first TDM loads: lane constants, pages, norm weights, RoPE factors"""
    mode0()
    e("    R4_V_AND_B32_E32 15, R_IMM(31), 0")
    e(f"    R4_V_AND_B32_E32 {V_R}, R_IMM(15), 15")
    e(f"    R4_V_LSHRREV_B32_E32 {V_H}, R_IMM(4), 15")
    e(f"    R4_V_LSHLREV_B32_E32 {V_L16}, R_IMM(4), 15")
    e(f"    R4_V_LSHLREV_B32_E32 {V_L8}, R_IMM(3), 15")
    e(f"    R4_V_LSHLREV_B32_E32 {V_L4}, R_IMM(2), 15")
    e(f"    R4_V_MOV_B32_E32 {V_Z}, R_IMM(0)")
    e(f"    R4_V_XOR_B32_E32 {V_X16}, R_IMM(16), 15")
    e(f"    R4_V_LSHLREV_B32_E32 {V_X16}, R_IMM(2), {V_X16}")
    lit(T0, STR)
    e(f"    G1250_V_MUL_LO_U32 {V_BW}, R_VSRC({V_R}), {T0}")
    e(f"    G1250_V_LSHL_ADD_U32 {V_BW}, R_VSRC({V_H}), R_IMM(5), R_VSRC({V_BW})   ; r * 144 + half * 32")
    e(f"    G1250_V_ADD_NC_U32_E32 {V_BX}, S_LIT32, {V_BW}, {WB}")
    e(f"    G1250_S_MUL_I32 {T1}, {S_WAVE}, S_LIT32, {32 * STR}")
    e(f"    R4_V_ADD_NC_U32_E32 {V_BW}, {T1}, {V_BW}           ; weights: + the wave's 32 columns")
    e(f"    R4_V_LSHLREV_B32_E32 {V_ST}, R_IMM(12), {V_H}")
    e(
        f"    G1250_V_LSHL_ADD_U32 {V_ST}, R_VSRC({V_R}), R_IMM(2), R_VSRC({V_ST})  ; partial store: half * 8 rows + n * 4"
    )
    e(f"    R4_S_MOV_B32_LIT {S_ABS}, 0x7FFFFFFF")
    e(f"    R4_S_MOV_B32_LIT {S_440}, 0x43DC0000")
    e(f"    R4_S_MOV_B32_LIT {S_I440}, 0x3B14F209")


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


def pages(tag, rows):
    """page ids of this wave's rows (K and V heads)"""
    e(f"    R4_S_CMP_GE_U32 {S_HEAD}, R_IMM({NQ})")
    br(f"R4_S_CBRANCH_SCC0 .{tag}_nopg")
    for j in range(rows):
        e(f"    R4_S_CMP_LT_U32 {S_ROW + j}, {S_M}")
        br(f"R4_S_CBRANCH_SCC0 .{tag}_nopg")
        e(f"    R4_S_LSHR_B32 {T0}, {S_POS + 2 * j}, R_IMM(4)")
        e(f"    R4_S_MUL_I32 {T1}, {S_POS + 2 * j + 1}, {S_MPR}")
        e(f"    R4_S_ADD_CO_U32 {T0}, {T0}, {T1}")
        e(f"    R4_S_LSHL_B32 {T0}, {T0}, R_IMM(2)")
        e(f"    G1250_S_LOAD_B32 {S_PG + j}, {S_BT}, 0, {T0}")
    label(f".{tag}_nopg")


def rope(rows):
    """cos and sin of this wave's rows"""
    for i in range(64):
        e(f"    G1250_V_WRITELANE_B32 {V_T + (i & 1)}, 255, R_IMM({i >> 1}), 128, 0, {FREQ[i]:#x}")
    for j in range(rows):
        c = V_ROPE + 4 * j
        e(f"    R4_V_CVT_F32_U32_E32 {V_T + 4}, {S_POS + 2 * j}")
        for k in range(2):
            e(f"    R4_V_MUL_F32_E32 {V_T + 2 + k}, R_VSRC({V_T + 4}), {V_T + k}")
            e(f"    R4_V_MUL_F32_E32 {V_T + 2 + k}, R_INV2PI, {V_T + 2 + k}")
            e(f"    G1250_ENC_VOP1 0x20, {V_T + 2 + k}, (256 + {V_T + 2 + k}), 0      ; v_fract_f32")
            e(f"    R4_V_COS_F32_E32 {c + 2 * k}, R_VSRC({V_T + 2 + k})")
            e(f"    R4_V_SIN_F32_E32 {c + 2 * k + 1}, R_VSRC({V_T + 2 + k})")


def atomic64(vdst, vdata):
    """64-bit add to the head's word; vdst None: no return value"""
    e(
        f"    G1250_ENC_VGLOBAL 0x43, {vdst or 0}, {V_Z}, {vdata}, {S_ST}, 0, M_SCOPE_DEV{'|M_TH(1)' if vdst else ''}   ; global_atomic_add_u64"
    )
    e(VS)


def arrive(P):
    """The K slices of a head meet on one 64-bit word: bits 15:0 count arrivals (64 a dispatch, so bits 15:6 change when the
    last wave has stored its partials), bit 16 + w says that wave w left. A wave that has polled POLLS times leaves; the last
    one to arrive then does the rows of those as well. So the result does not depend on all workgroups running at once."""
    extra = (64 - NW * S) // NW
    assert NW * S <= 48 and extra * NW == 64 - NW * S
    e(f"    R4_S_CMP_EQ_U32 {S_SLICE}, R_IMM(0)")
    e(f"    G1250_S_CSELECT_B32 {T0}, R_IMM({1 + extra}), R_IMM(1)")
    e(f"    R4_S_LSHL_B32 {T1}, {S_HEAD}, R_IMM(7)")
    add64(S_ST, S_ST, T1)
    e(f"    R4_S_MOV_B32 {S_TODO}, R_IMM(0)")
    e(f"    R4_S_MOV_B32 {S_TODO + 1}, R_IMM(0)")
    e(f"    R4_V_MOV_B32_E32 {V_T}, {T0}")
    e(f"    R4_V_MOV_B32_E32 {V_T + 1}, R_IMM(0)")
    e("    R4_S_MOV_B32 S_EXEC_LO, R_IMM(1)")
    e(VA)
    atomic64(V_T + 2, V_T)
    e("    R4_S_WAIT_LOADCNT 0")
    e(f"    R4_V_READFIRSTLANE_B32 {S_OLD}, {V_T + 2}")
    e(f"    R4_V_READFIRSTLANE_B32 {S_OLD + 1}, {V_T + 3}")
    e(f"    R4_S_ADD_CO_U32 {T1}, {S_OLD}, {T0}")
    e(f"    R4_S_XOR_B32 {T2}, {T1}, {S_OLD}")
    e(f"    R4_S_CMP_GE_U32 {T2}, R_IMM(64)")
    br(f"R4_S_CBRANCH_SCC1 .{P}_last")
    lit(S_CNT, POLLS)
    label(f".{P}_poll")
    e(VA)  # the load writes what the last v_readfirstlane reads
    e(f"    G1250_GLOBAL_LOAD_B32 {V_T + 2}, {V_Z}, {S_ST}, 0, M_SCOPE_DEV")
    e("    R4_S_WAIT_LOADCNT 0")
    e(f"    R4_V_READFIRSTLANE_B32 {T1}, {V_T + 2}")
    e(f"    R4_S_XOR_B32 {T1}, {T1}, {S_OLD}")
    e(f"    G1250_S_AND_B32 {T1}, {T1}, S_LIT32, 0xffc0")
    br(f"R4_S_CBRANCH_SCC1 .{P}_go")
    e(f"    R4_S_SUB_CO_U32 {S_CNT}, {S_CNT}, R_IMM(1)")
    e(f"    R4_S_CMP_EQ_U32 {S_CNT}, R_IMM(0)")
    br(f"R4_S_CBRANCH_SCC0 .{P}_poll")
    # leave, unless the last wave came in between (it did not see this bit then: take it back)
    e(f"    R4_S_ADD_CO_U32 {T0}, {S_ROW}, R_IMM(16)")
    e(f"    G1250_S_LSHL_B64 {T2}, R_IMM(1), {T0}")
    e(f"    R4_V_MOV_B32_E32 {V_T}, {T2}")
    e(f"    R4_V_MOV_B32_E32 {V_T + 1}, {T3}")
    e(VA)
    atomic64(V_T + 2, V_T)
    e("    R4_S_WAIT_LOADCNT 0")
    e(f"    R4_V_READFIRSTLANE_B32 {T1}, {V_T + 2}")
    e(f"    R4_S_XOR_B32 {T1}, {T1}, {S_OLD}")
    e(f"    G1250_S_AND_B32 {T1}, {T1}, S_LIT32, 0xffc0")
    br(f"R4_S_CBRANCH_SCC1 .{P}_neg")
    e("    R4_S_ENDPGM")
    # last wave: clear what it saw, keep the count within 7 bits
    label(f".{P}_last")
    e(f"    G1250_S_LSHR_B64 {S_TODO}, {S_OLD}, R_IMM(16)")
    e(f"    G1250_S_AND_B32 {T2}, {S_OLD}, S_LIT32, 0xffff0000")
    e(f"    G1250_S_AND_B32 {T1}, {T1}, S_LIT32, 128")
    e(f"    R4_S_OR_B32 {T2}, {T2}, {T1}")
    e(f"    R4_S_MOV_B32 {T3}, {S_OLD + 1}")
    e(f"    R4_S_OR_B32 {T1}, {T2}, {T3}")
    br(f"R4_S_CBRANCH_SCC0 .{P}_go")
    label(f".{P}_neg")
    e(f"    R4_S_SUB_CO_U32 {T2}, R_IMM(0), {T2}")
    e(f"    dd 0x{0x82800000 | (T3 << 16) | (T3 << 8) | 0x80:08x}   ; s_sub_co_ci_u32 T3, 0, T3")
    e(f"    R4_V_MOV_B32_E32 {V_T}, {T2}")
    e(f"    R4_V_MOV_B32_E32 {V_T + 1}, {T3}")
    e(VA)
    atomic64(None, V_T)
    label(f".{P}_go")
    e("    R4_S_MOV_B32 S_EXEC_LO, R_NEG(1)")


def takeover(P, rows):
    """after a wave's own rows: the last wave goes on with the rows of a wave that left"""
    e(f"    R4_S_OR_B32 {T0}, {S_TODO}, {S_TODO + 1}")
    br(f"R4_S_CBRANCH_SCC1 .{P}_take")
    e("    R4_S_WAIT_STORECNT 0")
    e("    R4_S_ENDPGM")
    label(f".{P}_take")
    e(VA)  # the next loads write what the last sums read
    e(VS)
    e(f"    dd 0x{0xBE800900 | (S_ROW << 16) | S_TODO:08x}   ; s_ctz_i32_b64")
    e(f"    dd 0x{0xBE801100 | (S_TODO << 16) | S_ROW:08x}   ; s_bitset0_b64")
    for j in range(rows):
        if j:
            e(f"    G1250_S_ADD_CO_I32 {S_ROW + j}, {S_ROW + j - 1}, S_LIT32, {NW * S}")
        e(f"    R4_S_LSHL_B32 {T0}, {S_ROW + j}, R_IMM(3)")
        e(f"    G1250_S_LOAD_B64 {S_POS + 2 * j}, {S_META}, 0, {T0}")
    e("    R4_S_WAIT_KMCNT 0")
    pages(P + "_t", rows)
    e(f"    R4_S_CMP_GE_U32 {S_HEAD}, R_IMM({NQ + 2})")
    br(f"R4_S_CBRANCH_SCC1 .{P}_rows")
    e(f"    R4_S_CMP_EQ_U32 {S_FULL}, R_IMM(0)")
    br(f"R4_S_CBRANCH_SCC0 .{P}_rows")
    rope(rows)
    br(f"R4_S_BRANCH .{P}_rows")


def emit_size(nrb):
    global cur  # noqa: PLW0602
    P = f"n{nrb}"
    ring = nring(nrb)
    stg = WB + nrb * 16 * STR
    mp = nrb * 16
    rows = -(-mp // (NW * S))
    label(f".{P}")
    # first TDM loads
    lit(S_LEND, ring * stg)
    e(f"    R4_S_ADD_CO_U32 {S_LEND}, {S_LEND}, {S_D0 + 1}         ; ring end for this wave's part")
    if ring >= NSMAX:
        for i in range(NSMAX - 1):
            tdm()
        e(f"    G1250_S_CMP_EQ_U32 {S_NST}, R_IMM({NSMAX})")
        br(f"R4_S_CBRANCH_SCC0 .{P}_tl")
        tdm()
        label(f".{P}_tl")
    else:
        for i in range(ring):
            tdm()
        e(f"    G1250_S_SUB_CO_I32 {S_D0 + 1}, {S_D0 + 1}, S_LIT32, {ring * stg}")
    setup(nrb)
    # pages, norm weight
    e("    R4_S_WAIT_KMCNT 0")
    pages(P, rows)
    e(f"    R4_S_CMP_GE_U32 {S_HEAD}, R_IMM({NQ + 2})")
    br(f"R4_S_CBRANCH_SCC1 .{P}_norope")
    e(f"    R4_S_CMP_LT_U32 {S_HEAD}, R_IMM({NQ})")
    e(f"    G1250_S_CSELECT_B32 {T0}, {S_QNW}, {S_KNW}")
    e(f"    G1250_S_CSELECT_B32 {T1}, {S_QNW + 1}, {S_KNW + 1}")
    e(VA)
    e(f"    R4_GLOBAL_LOAD_B128 {V_NW}, {V_L16}, {T0}, 0")
    e(f"    R4_S_CMP_EQ_U32 {S_FULL}, R_IMM(0)")
    br(f"R4_S_CBRANCH_SCC0 .{P}_norope")
    rope(rows)
    label(f".{P}_norope")
    for r in range(nrb * 16):
        need(ACC + r)
        e(f"    R4_V_MOV_B32_E32 {lo(ACC + r)}, R_IMM(0)")
    e(f"    R4_S_MOV_B32 {S_SLOT}, R_IMM(0)")

    def addr(p):
        """DS addresses of the stage at S_SLOT; S_SLOT -> next slot"""
        mode0()
        e(f"    R4_V_ADD_NC_U32_E32 {V_AW[p]}, {S_SLOT}, {V_BW}")
        e(f"    R4_V_ADD_NC_U32_E32 {V_AX[p]}, {S_SLOT}, {V_BX}")
        e(f"    R4_S_ADD_CO_U32 {S_SLOT}, {S_SLOT}, {S_STG}")
        if ring < NSMAX:
            e(f"    G1250_S_CMP_EQ_U32 {S_SLOT}, S_LIT32, {ring * stg}")
            e(f"    G1250_S_CSELECT_B32 {S_SLOT}, R_IMM(0), {S_SLOT}")
        e(VA)

    def loads(p, kh, busy=False):
        """busy: the last two instructions, both matrix multiplies, read WBUF[kh] + 8 b: wait for them before writing it"""
        for b in range(2):
            if busy:
                e(f"    G1250_S_WAIT_ALU 0x{1 - b}f9f")
            for q in range(2):
                dsl(WBUF[kh] + 8 * b + 4 * q, V_AW[p], b * 16 * STR + kh * 64 + 16 * q, ("w", kh, b, q))
        for r in range(nrb):
            for q in range(2):
                dsl(XBUF[kh] + 8 * r + 4 * q, V_AX[p], r * 16 * STR + kh * 64 + 16 * q, ("x", kh, r, q))

    def mul(kh):
        for r in range(nrb):
            for b in range(2):
                DS.need(("w", kh, b, 1))
                DS.need(("x", kh, r, 1))
                wmma(ACC + 8 * (2 * r + b), XBUF[kh] + 8 * r, WBUF[kh] + 8 * b)

    def wait_stage(n):
        e(f"    G1250_S_WAIT_TENSORCNT {n}")
        e("    G1250_S_BARRIER_SIGNAL R_NEG(1)")
        e("    G1250_S_BARRIER_WAIT 0xffff")

    def iteration(x, first):
        """x = stages left after this one (>= 1)"""
        p = x & 1
        mul(0)
        w = min(x - 1, ring - 2 if first else ring - 3) if ring < NSMAX else x - 1
        wait_stage(w)
        if ring < NSMAX and not first and x >= ring - 1:
            tdm()
            e(f"    G1250_S_CMP_EQ_U32 {S_D0 + 1}, {S_LEND}")
            e(f"    G1250_S_CSELECT_B32 {T0}, S_LIT32, R_IMM(0), {ring * stg}")
            e(f"    R4_S_SUB_CO_U32 {S_D0 + 1}, {S_D0 + 1}, {T0}")
        addr(p ^ 1)
        loads(p ^ 1, 0)
        mul(1)
        loads(p ^ 1, 1, busy=True)

    def start(x):
        DS.q = []
        wait_stage(min(x, ring - 1))
        addr(x & 1)
        loads(x & 1, 0)
        loads(x & 1, 1)
        iteration(x, True)

    e(f"    G1250_S_CMP_EQ_U32 {S_NST}, R_IMM({NSMAX})")
    br(f"R4_S_CBRANCH_SCC0 .{P}_short")
    start(NSMAX - 1)
    save = list(DS.q)
    br(f"R4_S_BRANCH .{P}_i{NSMAX - 2}")
    label(f".{P}_short")
    start(NSMAX - 2)
    br(f"R4_S_BRANCH .{P}_i{NSMAX - 3}")
    DS.q = save
    for x in range(NSMAX - 2, 0, -1):
        label(f".{P}_i{x}")
        iteration(x, False)
    label(f".{P}_i0")
    mul(0)
    mul(1)
    # ---- partials: part[head][slice][row][128]
    mode0()
    e(f"    R4_S_LSHL_B32 {T0}, {S_HEAD}, R_IMM(0)")
    lit(T1, S)
    e(f"    R4_S_MUL_I32 {T0}, {T0}, {T1}")
    e(f"    R4_S_ADD_CO_U32 {T2}, {T0}, {S_SLICE}")
    lit(T1, mp * 512)
    e(f"    R4_S_MUL_I32 {T3}, {T2}, {T1}")
    e(f"    R4_S_LSHL_B32 {T4}, {S_WAVE}, R_IMM(7)")
    e(f"    R4_S_ADD_CO_U32 {T3}, {T3}, {T4}")
    e(f"    R4_S_MUL_I32 {T0}, {T0}, {T1}                      ; the head's partials")
    add64(S_PARTP, S_PART, T3)
    add64(S_A, S_PART, T0)
    e(VA)
    for r in range(nrb):
        for i in range(8):
            for b in range(2):
                d = ACC + 8 * (2 * r + b) + i
                # VGLOBAL vdata takes its bank from src1
                need(None, V_ST, d)
                e(f"    G1250_GLOBAL_STORE_B32 {V_ST}, {lo(d)}, {S_PARTP}, {(r * 16 + i) * 512 + b * 64}, M_SCOPE_DEV")
    mode0()
    e("    R4_S_WAIT_STORECNT 0")
    arrive(P)
    # ---- epilogue: this wave's rows
    label(f".{P}_rows")
    for j in range(rows):
        e(f"    R4_S_CMP_LT_U32 {S_ROW + j}, {S_M}")
        br(f"R4_S_CBRANCH_SCC0 .{P}_ld")
        e(f"    R4_S_LSHL_B32 {T0}, {S_ROW + j}, R_IMM(9)")
        add64(T2, S_A, T0)
        for s in range(S):
            d = PRT + (j * S + s) * 4
            need(d, V_L16)
            e(f"    G1250_GLOBAL_LOAD_B128 {lo(d)}, {V_L16}, {T2}, {s * mp * 512}, M_SCOPE_DEV")
    label(f".{P}_ld")
    e("    R4_S_WAIT_LOADCNT 0")
    e("    R4_S_WAIT_KMCNT 0                           ; pages")
    for j in range(rows):
        e(f"    R4_S_CMP_LT_U32 {S_ROW + j}, {S_M}")
        br(f"R4_S_CBRANCH_SCC0 .{P}_end")
        for i in range(4):
            v1("R4_V_MOV_B32_E32", 40 + i, PRT + j * S * 4 + i)
        for s in range(1, S):
            for i in range(4):
                v2("R4_V_ADD_F32_E32", 40 + i, PRT + (j * S + s) * 4 + i, 40 + i)
        mode0()
        e(f"    R4_S_MOV_B32 {T0}, {S_ROW + j}")
        e(f"    R4_S_MOV_B32 {T1}, {S_POS + 2 * j}")
        e(f"    R4_S_MOV_B32 {T2}, {S_PG + j}")
        if rows > 1:
            for i in range(4):
                e(f"    R4_V_MOV_B32_E32 {44 + i}, R_VSRC({V_ROPE + 4 * j + i})")
        epilogue(f"{P}_{j}", 44 if rows > 1 else V_ROPE)
    label(f".{P}_end")
    takeover(P, rows)


def epilogue(tag, c):
    """v[40:43] = the head's row (lane l: dims 4 l .. 4 l + 3); T0 row, T1 pos, T2 page; c = cos0, sin0, cos1, sin1"""
    x = 40
    t, u = V_T, V_T + 1
    w = V_NW
    e(f"    R4_S_CMP_GE_U32 {S_HEAD}, R_IMM({NQ + 2})")
    br(f"R4_S_CBRANCH_SCC1 .kv_{tag}")
    e(f"    R4_V_MUL_F32_E32 {t}, R_VSRC({x}), {x}")
    for i in range(1, 4):
        e(f"    R4_V_FMAC_F32_E32 {t}, R_VSRC({x + i}), {x + i}")
    for ctl in ("0x00B1", "0x004E", "0x0164", "0x0168"):
        e(f"    R4_V_ADD_F32_DPP {t}, {t}, {t}, {ctl}")
    e(f"    R4_V_MOV_B32_E32 {u}, R_IMM(64)")
    e(VA)
    e(f"    R4_DS_BPERMUTE_B32 {u}, {u}, {t}")
    e("    R4_S_WAIT_DSCNT 0")
    e(f"    R4_V_ADD_F32_E32 {t}, R_VSRC({t}), {u}")
    e(f"    R4_V_READFIRSTLANE_B32 {T3}, {t}")
    e(f"    R4_V_MOV_B32_E32 {t}, {T3}")
    e(f"    R4_V_MUL_F32_LIT {t}, 0x3C000000, {t}")
    e(f"    R4_V_ADD_F32_LIT {t}, 0x2B8CBCCC, {t}")
    e(f"    R4_V_RSQ_F32_E32 {t}, R_VSRC({t})")
    for i in range(4):
        e(f"    R4_V_MUL_F32_E32 {x + i}, R_VSRC({x + i}), {t}")
    for i in range(4):
        e(f"    R4_V_MUL_F32_E32 {x + i}, R_VSRC({x + i}), {w + i}")
    e(f"    R4_S_CMP_EQ_U32 {S_FULL}, R_IMM(0)")
    br(f"R4_S_CBRANCH_SCC0 .nr_{tag}")
    for k in range(2):
        a, b, co, si = x + 2 * k, x + 2 * k + 1, c + 2 * k, c + 2 * k + 1
        e(f"    R4_V_MUL_F32_E32 {t}, R_VSRC({a}), {co}")
        e(f"    R4_V_MUL_F32_E32 {u}, R_VSRC({b}), {si}")
        e(f"    R4_V_SUB_F32_E32 {t}, R_VSRC({t}), {u}")
        e(f"    R4_V_MUL_F32_E32 {u}, R_VSRC({a}), {si}")
        e(f"    R4_V_FMAC_F32_E32 {u}, R_VSRC({b}), {co}")
        e(f"    R4_V_MOV_B32_E32 {a}, R_VSRC({t})")
        e(f"    R4_V_MOV_B32_E32 {b}, R_VSRC({u})")
    label(f".nr_{tag}")
    e(f"    R4_S_CMP_LT_U32 {S_HEAD}, R_IMM({NQ})")
    br(f"R4_S_CBRANCH_SCC0 .kv_{tag}")
    for i in range(4):
        e(f"    R4_V_MUL_F32_E32 {x + i}, {S_QSC}, {x + i}")
    e(f"    G1250_S_LSHL_B32 {T3}, {T0}, R_IMM(4)")
    e(f"    R4_S_ADD_CO_U32 {T3}, {T3}, {S_HEAD}")
    e(f"    R4_S_LSHL_B32 {T3}, {T3}, R_IMM(9)")
    add64(S_A + 2, S_QOUT, T3)
    e(VA)
    e(f"    G1250_GLOBAL_STORE_B128 {V_L16}, {x}, {S_A + 2}, 0")
    e(VS)
    br(f"R4_S_BRANCH .nx_{tag}")
    # K or V
    label(f".kv_{tag}")
    e(f"    G1250_S_CMP_EQ_U32 {T2}, R_NEG(1)")
    br(f"R4_S_CBRANCH_SCC1 .nx_{tag}")
    e(f"    R4_S_AND_B32 {T4}, {S_HEAD}, R_IMM(1)                 ; kv head")
    e(f"    R4_S_CMP_GE_U32 {S_HEAD}, R_IMM({NQ + 2})")
    for q in range(2):
        e(f"    G1250_S_CSELECT_B32 {S_A + 2 + q}, {S_VP + q}, {S_KP + q}")
    e(f"    R4_S_AND_B32 {S_E15}, {T1}, R_IMM(15)")
    e(f"    R4_S_LSHL_B32 {S_IDX}, {T2}, R_IMM(4)")
    e(f"    R4_S_ADD_CO_U32 {S_IDX}, {S_IDX}, {S_E15}")
    e(f"    G1250_S_LSHL1_ADD_U32 {S_IDX}, {S_IDX}, {T4}             ; (page * 16 + slot) * 2 + kv head")
    e(f"    G1250_S_OR_B32 {T3}, {S_KSC}, {S_KSC + 1}")
    e(f"    R4_S_CMP_EQ_U32 {T3}, R_IMM(0)")
    br(f"R4_S_CBRANCH_SCC0 .fp8_{tag}")
    e(f"    R4_S_LSHR_B32 {T3}, {S_IDX}, R_IMM(24)")
    e(f"    R4_S_LSHL_B32 {S_IDX}, {S_IDX}, R_IMM(8)")
    e(f"    R4_S_ADD_CO_U32 {S_A + 2}, {S_A + 2}, {S_IDX}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_A + 3}, {S_A + 3}, {T3}")
    e(f"    G1250_V_CVT_PK_BF16_F32 {t}, R_VSRC({x}), R_VSRC({x + 1})")
    e(f"    G1250_V_CVT_PK_BF16_F32 {t + 1}, R_VSRC({x + 2}), R_VSRC({x + 3})")
    e(VA)
    e(f"    G1250_GLOBAL_STORE_B64 {V_L8}, {t}, {S_A + 2}, 0")
    e(VS)
    br(f"R4_S_BRANCH .nx_{tag}")
    label(f".fp8_{tag}")
    e(f"    R4_S_CMP_GE_U32 {S_HEAD}, R_IMM({NQ + 2})")
    for q in range(2):
        e(f"    G1250_S_CSELECT_B32 {S_PARTP + q}, {S_VSC + q}, {S_KSC + q}")
    a = t
    e(f"    R4_V_AND_B32_E32 {a}, {S_ABS}, {x}")
    for i in range(1, 4):
        e(f"    R4_V_AND_B32_E32 {u}, {S_ABS}, {x + i}")
        e(f"    R4_V_MAX_NUM_F32_E32 {a}, R_VSRC({a}), {u}")
    for ctl in (0x00B1, 0x004E, 0x0164, 0x0168):
        e(
            f"    dd 0x{0x2C0000FA | (a << 17) | (a << 9):08x}, 0x{0xFF000000 | (ctl << 8) | a:08x}   ; v_max_num_f32 dpp"
        )
    e(VA)
    e(f"    R4_DS_BPERMUTE_B32 {u}, {V_X16}, {a}")
    e("    R4_S_WAIT_DSCNT 0")
    e(f"    R4_V_MAX_NUM_F32_E32 {a}, R_VSRC({a}), {u}")
    e(f"    R4_V_CMP_EQ_U32_E32 R_IMM(0), {a}")
    e(f"    R4_V_MUL_F32_E32 {t + 2}, {S_I440}, {a}")
    e(f"    R4_V_MOV_B32_E32 {t + 3}, R_F1")
    e(f"    R4_V_CNDMASK_B32_E32 {t + 2}, R_VSRC({t + 2}), {t + 3}     ; scale")
    e(f"    R4_V_RCP_F32_E32 {t + 4}, R_VSRC({a})")
    e(f"    R4_V_MUL_F32_E32 {t + 4}, {S_440}, {t + 4}")
    e(f"    R4_V_CNDMASK_B32_E32 {t + 4}, R_VSRC({t + 4}), {t + 3}     ; 1 / scale")
    for i in range(4):
        e(f"    R4_V_MUL_F32_E32 {x + i}, R_VSRC({x + i}), {t + 4}")
    for hi, (p0, p1) in ((0xD7690000, (x, x + 1)), (0xD7694000, (x + 2, x + 3))):
        e(f"    dd 0x{hi | (t + 5):08x}, 0x{0x02000000 | ((256 + p1) << 9) | (256 + p0):08x}   ; v_cvt_pk_fp8_f32")
    # scale[(page * 2 + kvh) * 16 + slot]
    e(f"    R4_S_LSHL_B32 {T3}, {T2}, R_IMM(1)")
    e(f"    R4_S_ADD_CO_U32 {T3}, {T3}, {T4}")
    e(f"    R4_S_LSHL_B32 {T3}, {T3}, R_IMM(4)")
    e(f"    R4_S_ADD_CO_U32 {T3}, {T3}, {S_E15}")
    e(f"    R4_S_LSHL_B32 {T3}, {T3}, R_IMM(2)")
    add64(S_PARTP, S_PARTP, T3)
    e(f"    R4_S_LSHR_B32 {T3}, {S_IDX}, R_IMM(25)")
    e(f"    R4_S_LSHL_B32 {S_IDX}, {S_IDX}, R_IMM(7)")
    e(f"    R4_S_ADD_CO_U32 {S_A + 2}, {S_A + 2}, {S_IDX}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_A + 3}, {S_A + 3}, {T3}")
    e(VA)
    e(f"    G1250_GLOBAL_STORE_B32 {V_L4}, {t + 5}, {S_A + 2}, 0")
    e(f"    R4_S_MOV_B32 {S_SAVE}, S_EXEC_LO")
    e("    R4_S_MOV_B32 S_EXEC_LO, R_IMM(1)")
    e(f"    R4_GLOBAL_STORE_B32 {V_Z}, {t + 2}, {S_PARTP}, 0")
    e(f"    R4_S_MOV_B32 S_EXEC_LO, {S_SAVE}")
    e(VS)
    label(f".nx_{tag}")


emit_size(NRB)
e("    times 4096 dd 0xBF800000   ; prefetch pad")
open(OUT, "w").write("\n".join(out) + "\n")  # noqa: SIM115
print("rows", 16 * NRB - 15, "to", 16 * NRB, "ring", nring(NRB), "lds", nring(NRB) * (WB + NRB * 16 * STR))
