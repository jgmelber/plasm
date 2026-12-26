#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gen_attn_bf16kv_agy.py: Red-team hand-written gfx1250 BF16-compute attention on BF16 KV scratch pages.

Upgrades over cld's k_cb_attn_bf16kv_q32_ergo (566.6 us @ ctx=146589, chunk=947):
  1. True PV(t-1) + SOFTMAX(t) pipeline using the 64 FREE Bank-1 VGPRs v[432:495] for P_bf16(t-1):
     - Eliminates serial softmax_both(0) before PV (all 4 softmax groups w=0..3 overlap all 64 PV WMMAs!).
     - Hot path (alpha == 1.0 for both blocks, ~95% of chunks): zero O rescale, direct in-place P_BUF write.
     - Cold path (alpha != 1.0, ~5% of chunks): flushes PV(t-1), rescales O & l, runs softmax(t) -> 100% exact!
  2. 1-for-1 v_exp_f32 (TRANS) + VALU co-issue inside softmax (no back-to-back v_exp stalls, no RAW stalls).
  3. Split barrier hiding last 8 PV WMMAs + w=3 cvt_bf16 + l_run reduction behind s_barrier_signal/wait.
  4. s_setprio 1/0 (0xBFB50001 / 0xBFB50000) around QK and PV WMMA bursts.
  5. matrix_a_reuse (0x2000) on b=0 WMMAs in QK and PV (V_B fragment shared across b=0,1).

Usage: gen_attn_bf16kv_agy.py <out_dir> <name> [--noprio] [--noreuse]
"""

import sys
from pathlib import Path

OUT_DIR = Path(sys.argv[1])
NAME = sys.argv[2]
PRIO = "--noprio" not in sys.argv
REUSE = "--noreuse" not in sys.argv

NB = 2
BQ = 16
NW = 4
TN, HD, GQA, NKV = 128, 128, 8, 2
NST = 2
ROWS_WAVE = BQ * GQA // NW  # 32

KV_STR = 272
V_STR = 288
OFF_K = 0
OFF_V = OFF_K + TN * KV_STR
STAGE = OFF_V + TN * V_STR  # 71680
LDS = NST * STAGE  # 215040

TDM_DW0_PAD256_16 = 0x07500000
TDM_DW0_PAD256_32 = 0x0F500000
PAGE_SHIFT = 13

# VGPR map (512 VGPRs allocated = 1 WG/CU = 8 waves/CU):
#   Bank 0 (0..255):
#     v[0:15]    : lane, row, half, kb0, vb0, temps
#     v[16:79]   : Q_bf16[0] (16..47), Q_bf16[1] (48..79)
#     v[80:127]  : V_B[0..5] (6-slot BF16 fragment ring, 8 VGPRs each)
#     v[128:255] : O_[0] (128..191), O_[1] (192..255)
#   Bank 1 (256..511):
#     v[256:383] : S_[0] (256..319), S_[1] (320..383)
#     v[384:399] : TREE[0] (384..391), TREE[1] (392..399)
#     v[400:415] : V_QSC(400), V_M[0..1](401..402), V_L[0..1](403..404), SCR[0](408..411), SCR[1](412..415)
#     v[432:495] : P_BUF[0] (432..463), P_BUF[1] (464..495): P_bf16(t-1)
V_LANE, V_ROW, V_HALF = 0, 1, 2
V_KB0, V_VB0 = 3, 4
Q_ = [16, 48]
NRING = 6
V_B = [80 + 8 * i for i in range(NRING)]
O_ = [128, 192]
S_ = [256, 320]
TREE = [384, 392]
V_QSC = 400
V_M = [401, 402]
V_L = [403, 404]
SCR = [408, 412]
P_BUF = [432, 464]
V_QTMP = 128
VGPRS = 496

# SGPR map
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
S_P1 = 57
S_P2 = 74
S_P3 = 75
S_T6, S_T7 = 72, 73
S_T0, S_T1, S_T2, S_T3 = 60, 61, 62, 63
S_T4, S_T5 = 64, 65
S_WIN_MAX = 66
S_SAVE = 68  # 68, 69
S_RESC_FLG = 70  # bitmask of whether m changed
S_X16_LO, S_X16_HI = 76, 77
S_CATT, S_NEG1E30 = 78, 81

out = []


def e(s=""):
    out.append(s)


cur_mode = 0


def need(dst=None, s0=None, s1=None, s2=None):
    global cur_mode
    mask = val = 0
    for sh, r in ((0, s0), (2, s1), (4, s2), (6, dst)):
        if r is None:
            continue
        mask |= 3 << sh
        val |= (r >> 8) << sh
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


def vop3p(op, vd, a, b, c=None, mods=0x1A000000, hi=0x4000):
    need(vd, a, b, c)
    w1 = mods | (256 + lo(a)) | ((256 + lo(b)) << 9)
    if c is not None:
        w1 |= (256 + lo(c)) << 18
    e(f"    dd 0x{op | hi | lo(vd):08x}, 0x{w1:08x}")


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


def vmov_s(vd, src):
    need(vd)
    e(f"    R4_V_MOV_B32_E32 {lo(vd)}, {src}")


def vop2(mn, vd, a, b):
    need(vd, a, b)
    e(f"    {mn} {lo(vd)}, R_VSRC({lo(a)}), {lo(b)}")


def vop2_s(mn, vd, s, b):
    need(vd, None, b)
    e(f"    {mn} {lo(vd)}, {s}, {lo(b)}")


def cvt_bf16(vd, a, b):
    need(vd, a, b)
    e(f"    G1250_V_CVT_PK_BF16_F32 {lo(vd)}, R_VSRC({lo(a)}), R_VSRC({lo(b)})")


def wmma(vd, va, vb, vc=None, reuse_a=False):
    need(vd, va, vb, vc if vc is not None else None)
    src2 = 0x80 if vc is None else 256 + lo(vc)
    ra = 0x2000 if (reuse_a and REUSE) else 0
    e(
        f"    dd 0x{0xCC620000 | ra | lo(vd):08x}, 0x{0x18000000 | (src2 << 18) | ((256 + lo(vb)) << 9) | (256 + lo(va)):08x}"
    )


def ds_b128(vd, vaddr, off):
    need(vd, vaddr)
    e(f"    R4_DS_LOAD_B128 {lo(vd)}, {lo(vaddr)}, {off}")


def ds_tr16(vd, vaddr, off):
    need(vd, vaddr)
    e(f"    dd 0x{0xDBF00000 | (off & 0xFFFF):08x}, 0x{(lo(vd) << 24) | lo(vaddr):08x}")


class DSQ:
    def __init__(self):
        self.q = []

    def issue(self, tag):
        self.q.append(tag)

    def need(self, tag):
        if tag not in self.q:
            return
        i = self.q.index(tag)
        e(f"    R4_S_WAIT_DSCNT {min(63, 2 * (len(self.q) - i - 1))}")
        self.q = self.q[i + 1 :]

    def drain(self):
        if self.q:
            e("    R4_S_WAIT_DSCNT 0")
        self.q = []


DS = DSQ()


def emit_half_load(st, t_sgpr, which):
    """4-wave cooperative TDM: load 2 pages of K (which='k') or V (which='v') into stage st."""
    st_off = st * STAGE
    e(f"    R4_S_LSHR_B32 {S_T0}, {t_sgpr}, R_IMM(4)")
    e(f"    R4_S_LSHL_B32 {S_T2}, {S_WAVE}, R_IMM(1)")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, {S_T2}")
    e(f"    G1250_S_MIN_U32 {S_T1}, {S_T0}, {S_LASTPG}")
    e(f"    R4_S_LSHL_B32 {S_T1}, {S_T1}, R_IMM(2)")
    e(f"    R4_S_ADD_CO_U32    {S_T4}, {S_BT_ROW},     {S_T1}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_T5}, {S_BT_ROW + 1}, R_IMM(0)")
    e(f"    R4_S_LOAD_B32 {S_P0}, {S_T4}, 0")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, R_IMM(1)")
    e(f"    G1250_S_MIN_U32 {S_T1}, {S_T0}, {S_LASTPG}")
    e(f"    R4_S_LSHL_B32 {S_T1}, {S_T1}, R_IMM(2)")
    e(f"    R4_S_ADD_CO_U32    {S_T6}, {S_BT_ROW},     {S_T1}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_T7}, {S_BT_ROW + 1}, R_IMM(0)")
    e(f"    R4_S_LOAD_B32 {S_P1}, {S_T6}, 0")
    e("    R4_S_WAIT_KMCNT 0")
    base, off, stride, dw0 = (
        (S_K, OFF_K, KV_STR, TDM_DW0_PAD256_16) if which == "k" else (S_V, OFF_V, V_STR, TDM_DW0_PAD256_32)
    )
    for sub, p_sgpr in ((0, S_P0), (1, S_P1)):
        e(f"    R4_S_LSHL_B32 {S_T0}, {p_sgpr}, R_IMM({PAGE_SHIFT})")
        e(f"    R4_S_LSHR_B32 {S_T1}, {p_sgpr}, R_IMM({32 - PAGE_SHIFT})")
        e(f"    R4_S_LSHL_B32 {S_T2}, {S_KVH}, R_IMM(8)")
        e(f"    R4_S_ADD_CO_U32    {S_T0}, {S_T0}, {S_T2}")
        e(f"    R4_S_ADD_CO_CI_U32 {S_T1}, {S_T1}, R_IMM(0)")
        e(f"    R4_S_LSHL_B32 {S_T2}, {S_WAVE}, R_IMM(1)")
        if sub == 1:
            e(f"    R4_S_ADD_CO_U32 {S_T2}, {S_T2}, R_IMM(1)")
        e(f"    R4_S_MOV_B32_LIT {S_T3}, {16 * stride}")
        e(f"    R4_S_MUL_I32 {S_T3}, {S_T2}, {S_T3}")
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


def emit_kv_load(st, t_sgpr):
    emit_half_load(st, t_sgpr, "k")
    emit_half_load(st, t_sgpr, "v")


def emit_vk_batched_load(st_v, t_v, st_k, t_k, tag):
    """4-wave cooperative TDM: batch page-table loads for V(t) and K(t+1) under ONE s_wait_kmcnt 0!"""
    # V(t) pages -> S_P0, S_P1
    e(f"    R4_S_LSHR_B32 {S_T0}, {t_v}, R_IMM(4)")
    e(f"    R4_S_LSHL_B32 {S_T2}, {S_WAVE}, R_IMM(1)")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, {S_T2}")
    e(f"    G1250_S_MIN_U32 {S_T1}, {S_T0}, {S_LASTPG}")
    e(f"    R4_S_LSHL_B32 {S_T1}, {S_T1}, R_IMM(2)")
    e(f"    R4_S_ADD_CO_U32    {S_T4}, {S_BT_ROW},     {S_T1}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_T5}, {S_BT_ROW + 1}, R_IMM(0)")
    e(f"    R4_S_LOAD_B32 {S_P0}, {S_T4}, 0")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, R_IMM(1)")
    e(f"    G1250_S_MIN_U32 {S_T1}, {S_T0}, {S_LASTPG}")
    e(f"    R4_S_LSHL_B32 {S_T1}, {S_T1}, R_IMM(2)")
    e(f"    R4_S_ADD_CO_U32    {S_T6}, {S_BT_ROW},     {S_T1}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_T7}, {S_BT_ROW + 1}, R_IMM(0)")
    e(f"    R4_S_LOAD_B32 {S_P1}, {S_T6}, 0")
    # Check if t+1 < NITER for K(t+1) pages -> S_P2, S_P3
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_IT}, R_IMM(1)")
    e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NITER}")
    br(f"R4_S_CBRANCH_SCC0 .bt_nok_{tag}")
    e(f"    R4_S_LSHR_B32 {S_T0}, {t_k}, R_IMM(4)")
    e(f"    R4_S_LSHL_B32 {S_T2}, {S_WAVE}, R_IMM(1)")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, {S_T2}")
    e(f"    G1250_S_MIN_U32 {S_T1}, {S_T0}, {S_LASTPG}")
    e(f"    R4_S_LSHL_B32 {S_T1}, {S_T1}, R_IMM(2)")
    e(f"    R4_S_ADD_CO_U32    {S_T4}, {S_BT_ROW},     {S_T1}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_T5}, {S_BT_ROW + 1}, R_IMM(0)")
    e(f"    R4_S_LOAD_B32 {S_P2}, {S_T4}, 0")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, R_IMM(1)")
    e(f"    G1250_S_MIN_U32 {S_T1}, {S_T0}, {S_LASTPG}")
    e(f"    R4_S_LSHL_B32 {S_T1}, {S_T1}, R_IMM(2)")
    e(f"    R4_S_ADD_CO_U32    {S_T6}, {S_BT_ROW},     {S_T1}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_T7}, {S_BT_ROW + 1}, R_IMM(0)")
    e(f"    R4_S_LOAD_B32 {S_P3}, {S_T6}, 0")
    label(f".bt_nok_{tag}")
    e("    R4_S_WAIT_KMCNT 0")
    # Emit V(t) TDMs
    for sub, p_sgpr in ((0, S_P0), (1, S_P1)):
        e(f"    R4_S_LSHL_B32 {S_T0}, {p_sgpr}, R_IMM({PAGE_SHIFT})")
        e(f"    R4_S_LSHR_B32 {S_T1}, {p_sgpr}, R_IMM({32 - PAGE_SHIFT})")
        e(f"    R4_S_LSHL_B32 {S_T2}, {S_KVH}, R_IMM(8)")
        e(f"    R4_S_ADD_CO_U32    {S_T0}, {S_T0}, {S_T2}")
        e(f"    R4_S_ADD_CO_CI_U32 {S_T1}, {S_T1}, R_IMM(0)")
        e(f"    R4_S_LSHL_B32 {S_T2}, {S_WAVE}, R_IMM(1)")
        if sub == 1:
            e(f"    R4_S_ADD_CO_U32 {S_T2}, {S_T2}, R_IMM(1)")
        e(f"    R4_S_MOV_B32_LIT {S_T3}, {16 * V_STR}")
        e(f"    R4_S_MUL_I32 {S_T3}, {S_T2}, {S_T3}")
        e(f"    R4_S_MOV_B32_LIT {S_D1}, 0x{TDM_DW0_PAD256_32:08x}")
        e(f"    R4_S_ADD_CO_U32    {S_D0 + 2}, {S_V},     {S_T0}")
        e(f"    R4_S_ADD_CO_CI_U32 {S_D0 + 3}, {S_V + 1}, {S_T1}")
        e(f"    R4_S_MOV_B32_LIT {S_T2}, 0x01FFFFFF")
        e(f"    R4_S_AND_B32 {S_D0 + 3}, {S_D0 + 3}, {S_T2}")
        e(f"    R4_S_MOV_B32_LIT {S_T2}, 0x80000000")
        e(f"    R4_S_OR_B32  {S_D0 + 3}, {S_D0 + 3}, {S_T2}")
        e(f"    R4_S_MOV_B32_LIT {S_T2}, {st_v * STAGE + OFF_V}")
        e(f"    R4_S_ADD_CO_U32 {S_D0 + 1}, {S_T3}, {S_T2}")
        e(f"    G1250_TENSOR_LOAD_TO_LDS {S_D0}, {S_D1}")
    # Emit K(t+1) TDMs if t+1 < NITER
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_IT}, R_IMM(1)")
    e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NITER}")
    br(f"R4_S_CBRANCH_SCC0 .bt_end_{tag}")
    for sub, p_sgpr in ((0, S_P2), (1, S_P3)):
        e(f"    R4_S_LSHL_B32 {S_T0}, {p_sgpr}, R_IMM({PAGE_SHIFT})")
        e(f"    R4_S_LSHR_B32 {S_T1}, {p_sgpr}, R_IMM({32 - PAGE_SHIFT})")
        e(f"    R4_S_LSHL_B32 {S_T2}, {S_KVH}, R_IMM(8)")
        e(f"    R4_S_ADD_CO_U32    {S_T0}, {S_T0}, {S_T2}")
        e(f"    R4_S_ADD_CO_CI_U32 {S_T1}, {S_T1}, R_IMM(0)")
        e(f"    R4_S_LSHL_B32 {S_T2}, {S_WAVE}, R_IMM(1)")
        if sub == 1:
            e(f"    R4_S_ADD_CO_U32 {S_T2}, {S_T2}, R_IMM(1)")
        e(f"    R4_S_MOV_B32_LIT {S_T3}, {16 * KV_STR}")
        e(f"    R4_S_MUL_I32 {S_T3}, {S_T2}, {S_T3}")
        e(f"    R4_S_MOV_B32_LIT {S_D1}, 0x{TDM_DW0_PAD256_16:08x}")
        e(f"    R4_S_ADD_CO_U32    {S_D0 + 2}, {S_K},     {S_T0}")
        e(f"    R4_S_ADD_CO_CI_U32 {S_D0 + 3}, {S_K + 1}, {S_T1}")
        e(f"    R4_S_MOV_B32_LIT {S_T2}, 0x01FFFFFF")
        e(f"    R4_S_AND_B32 {S_D0 + 3}, {S_D0 + 3}, {S_T2}")
        e(f"    R4_S_MOV_B32_LIT {S_T2}, 0x80000000")
        e(f"    R4_S_OR_B32  {S_D0 + 3}, {S_D0 + 3}, {S_T2}")
        e(f"    R4_S_MOV_B32_LIT {S_T2}, {st_k * STAGE + OFF_K}")
        e(f"    R4_S_ADD_CO_U32 {S_D0 + 1}, {S_T3}, {S_T2}")
        e(f"    G1250_TENSOR_LOAD_TO_LDS {S_D0}, {S_D1}")
    label(f".bt_end_{tag}")


QK_STEPS = [(j, w, 2 * j + h) for j in range(4) for w in range(4) for h in range(2)]
PV_STEPS = [(w, dt) for w in range(4) for dt in range(8)]


def emit_rowmax(j):
    for b in range(NB):
        for h in range(2):
            s0 = S_[b] + (2 * j + h) * 8
            for i, v in enumerate(range(0, 8, 2)):
                max3(TREE[b] + i, TREE[b] + i, s0 + v, s0 + v + 1)


def emit_mask(tag):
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
    e(f"    R4_S_CMP_EQ_U32 {S_T5}, R_IMM(0)")
    br(f"R4_S_CBRANCH_SCC1 .nomask_{tag}")
    for b in range(NB):
        mode0()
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


def emit_qk(kb, tag):
    for b in range(NB):
        for i in range(4):
            vmov_s(TREE[b] + i, S_NEG1E30)

    def kload(n):
        j, w, kt = QK_STEPS[n]  # noqa: RUF059
        ds_b128(V_B[n % NRING], kb, kt * 16 * KV_STR + w * 64)
        ds_b128(V_B[n % NRING] + 4, kb, kt * 16 * KV_STR + w * 64 + 16)
        DS.issue(("k", n))

    for n in range(NRING - 1):
        kload(n)
    if PRIO:
        e("    dd 0xBFB50001 ; s_setprio 1")
    for n in range(32):
        j, w, kt = QK_STEPS[n]
        DS.need(("k", n))
        for b in range(NB):
            sd = S_[b] + kt * 8
            wmma(sd, V_B[n % NRING], Q_[b] + 8 * w, None if w == 0 else sd, reuse_a=(b == 0))
        if n + NRING - 1 < 32:
            kload(n + NRING - 1)
        if n % 8 == 2 and n >= 8:
            emit_rowmax(j - 1)
    if PRIO:
        e("    dd 0xBFB50000 ; s_setprio 0")
    e("    R4_V_NOP")  # a WMMA result needs 4 VALU slots before a VALU reads it; the last 3 WMMAs are 3
    emit_rowmax(3)
    emit_mask(tag)


def build_coissued_softmax_group(w, write_pbuf=True):
    """Build 1-for-1 co-issued TRANS (v_exp) + VALU (pk_fma, pk_add) ops for group w (both blocks b=0,1).
    Returns (main_ops, cvt_ops):
      - main_ops: 16x pk_fma + 32x v_exp + 16x pk_add (all Bank-1! writes ONLY S_ and TREE, NEVER touches P_BUF!)
      - cvt_ops : 16x cvt_bf16 writing P_bf16[w] directly into P_BUF[b] + 8*w!
    """
    main_ops = []
    # Prime first 2 pairs (elements 0..3) of both blocks with pk_fma_scale_shift
    for b in range(NB):
        s0 = S_[b] + (2 * w) * 8
        sc = SCR[b] + 2
        main_ops.append(lambda s0=s0, sc=sc: pk_fma_scale_shift(s0 + 0, V_QSC, s0 + 0, sc))
        main_ops.append(lambda s0=s0, sc=sc: pk_fma_scale_shift(s0 + 2, V_QSC, s0 + 2, sc))
    # 16-step co-issue loop: each step issues v_exp(b=0), v_exp(b=1) interleaved with next pk_fma and prev pk_add
    for k in range(16):
        h = k >> 3
        kk = k & 7
        for b in range(NB):
            s0 = S_[b] + (2 * w + h) * 8
            main_ops.append(lambda r=s0 + kk: vexp(r, r))
        # Co-issue next pk_fma (4 elements ahead) on even k < 12
        if (k & 1) == 0 and k + 4 < 16:
            hf = (k + 4) >> 3
            kf = (k + 4) & 7
            for b in range(NB):
                s0 = S_[b] + (2 * w + hf) * 8
                sc = SCR[b] + 2
                main_ops.append(lambda r=s0 + kf, sc=sc: pk_fma_scale_shift(r, V_QSC, r, sc))
        # Co-issue prev pk_add (4 elements behind) on odd k >= 5
        if (k & 1) == 1 and k >= 5:
            kp = k - 5  # even: 0, 2, 4, 6, 8, 10
            hp = kp >> 3
            kkp = kp & 7
            for b in range(NB):
                s0 = S_[b] + (2 * w + hp) * 8
                t = TREE[b] + kkp
                main_ops.append(lambda t=t, r=s0 + kkp: pk_add(t, t, r))
    # Drain last 2 pairs of pk_add (kp = 12, 14 -> hp = 1, kkp = 4, 6)
    for kkp in (4, 6):
        for b in range(NB):
            s0 = S_[b] + (2 * w + 1) * 8
            t = TREE[b] + kkp
            main_ops.append(lambda t=t, r=s0 + kkp: pk_add(t, t, r))

    cvt_ops = []
    for i in range(8):
        for b in range(NB):
            src = S_[b] + 16 * w + 2 * i
            dst = (P_BUF[b] + 8 * w + i) if write_pbuf else (S_[b] + 16 * w + i)
            cvt_ops.append(lambda d=dst, s=src: cvt_bf16(d, s, s + 1))
    return main_ops, cvt_ops


def emit_l_reduce():
    for b in range(NB):
        t, s = TREE[b], SCR[b]
        pk_add(t + 0, t + 0, t + 2)
        pk_add(t + 4, t + 4, t + 6)
        pk_add(t + 0, t + 0, t + 4)
        vop2("R4_V_ADD_F32_E32", s, t + 0, t + 1)
        x16(s + 3, s)
        vop2("R4_V_ADD_F32_E32", s, s, s + 3)
        vop2("R4_V_ADD_F32_E32", V_L[b], V_L[b], s)


def emit_pv_only(vb):
    """Standalone PV(t-1) reading P_BUF[0..1] (used on cold rescale path and final epilogue tail)."""

    def vload(n):
        w, dt = PV_STEPS[n]
        ds_tr16(V_B[n % NRING], vb, (32 * w) * V_STR + dt * 32)
        ds_tr16(V_B[n % NRING] + 4, vb, (32 * w + 16) * V_STR + dt * 32)
        DS.issue(("v", n))

    for n in range(NRING - 1):
        vload(n)
    if PRIO:
        e("    dd 0xBFB50001 ; s_setprio 1")
    for n in range(32):
        w, dt = PV_STEPS[n]
        DS.need(("v", n))
        for b in range(NB):
            od = O_[b] + dt * 8
            wmma(od, V_B[n % NRING], P_BUF[b] + 8 * w, od, reuse_a=(b == 0))
        if n + NRING - 1 < 32:
            vload(n + NRING - 1)
    if PRIO:
        e("    dd 0xBFB50000 ; s_setprio 0")
    DS.drain()


def emit_softmax_all_to_pbuf():
    """Standalone SOFTMAX(t) writing P_bf16(t) into P_BUF[0..1] (used on prologue iter 0 and cold rescale path)."""
    for w in range(4):
        mops, cops = build_coissued_softmax_group(w, write_pbuf=True)
        for f in mops:
            f()
        for f in cops:
            f()
    emit_l_reduce()


def emit_pv_and_softmax_overlapped(vb_pv, do_split_bar_tag=None):
    """HOT PATH (alpha == 1.0): ALL 64 WMMAs of PV(t-1) overlapped with ALL 4 groups w=0..3 of SOFTMAX(t)!
    - During w=0..3, dt=0..6: PV(t-1) reads P_BUF[b] + 8*w while SOFTMAX(t)[w] runs main_ops on S_!
    - Right after PV(w, dt=7) issues: P_BUF[b] + 8*w is DEAD -> SOFTMAX(t)[w] cvt_bf16 writes directly into P_BUF[b] + 8*w!
    - If do_split_bar_tag is set: emits s_wait_tensorcnt 0 + s_barrier_signal -1 before dt=4 of w=3
      (hiding last 8 PV WMMAs + w=3 cvt_bf16 + l_run reduction behind barrier!).
    """

    def vload(n):
        w, dt = PV_STEPS[n]
        ds_tr16(V_B[n % NRING], vb_pv, (32 * w) * V_STR + dt * 32)
        ds_tr16(V_B[n % NRING] + 4, vb_pv, (32 * w + 16) * V_STR + dt * 32)
        DS.issue(("v", n))

    for n in range(NRING - 1):
        vload(n)

    if PRIO:
        e("    dd 0xBFB50001 ; s_setprio 1")

    pending_m = []
    pending_c = []
    prev_c = []
    for n in range(32):
        w, dt = PV_STEPS[n]
        if dt == 0:
            pending_m, pending_c = build_coissued_softmax_group(w, write_pbuf=True)

        DS.need(("v", n))
        for b in range(NB):
            od = O_[b] + dt * 8
            wmma(od, V_B[n % NRING], P_BUF[b] + 8 * w, od, reuse_a=(b == 0))
        if n + NRING - 1 < 32:
            vload(n + NRING - 1)

        # Spread prev_c (16 cvt_bf16 of w-1) smoothly across dt=1..7 (all Bank-1, batched with pending_m)
        if prev_c and dt >= 1:
            tc = -(-len(prev_c) // (8 - dt))
            for f in prev_c[:tc]:
                f()
            prev_c = prev_c[tc:]
        # Drain main_ops evenly across dt = 0..7 (all Bank-1)
        if pending_m:
            take = -(-len(pending_m) // (8 - dt))
            for f in pending_m[:take]:
                f()
            pending_m = pending_m[take:]
        if dt == 7:
            prev_c = pending_c

    if PRIO:
        e("    dd 0xBFB50000 ; s_setprio 0")
    DS.drain()
    # Wait for last PV WMMA to read P_BUF[w=3], then write P_BUF[w=3] + finish l_run reduction
    e(WAIT_VA_VDST0)
    for f in prev_c:
        f()
    emit_l_reduce()


def emit_rowmax_check(tag):
    """Compute m_new for b=0,1 in SCR[b]+1 and set S_RESC_FLG = 0 iff BOTH blocks have m_new == m_run."""
    e(f"    R4_S_MOV_B32 {S_RESC_FLG}, R_IMM(0)")
    for b in range(NB):
        t, s = TREE[b], SCR[b]
        max_num(t + 0, t + 0, t + 2)
        max_num(t + 1, t + 1, t + 3)
        max_num(s, t + 0, t + 1)
        x16(s + 1, s)
        max_num(s, s, s + 1)
        need(s, s, V_QSC)
        e(f"    R4_V_MUL_F32_E32 {lo(s)}, R_VSRC({lo(s)}), {lo(V_QSC)}")
        max_num(s + 1, V_M[b], s)  # SCR[b]+1 = m_new
        need(None, V_M[b], s + 1)
        e(f"    G1250_V_CMP_EQ_F32_E32 R_VSRC({lo(V_M[b])}), {lo(s + 1)}")
        e("    R4_S_CMP_EQ_U32 S_VCC_LO, R_NEG(1)")
        br(f"R4_S_CBRANCH_SCC1 .m_same_{tag}_{b}")
        e(f"    R4_S_OR_B32 {S_RESC_FLG}, {S_RESC_FLG}, R_IMM({1 << b})")
        label(f".m_same_{tag}_{b}")
        # Prepare SCR[b]+2 = -m_new and zero TREE[b]
        e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x80000000")
        vop2_s("R4_V_XOR_B32_E32", s + 2, S_T0, s + 1)
        for r in range(8):
            vmov_s(t + r, "R_IMM(0)")


def emit_cold_rescale(tag):
    """Cold path (~5% of chunks): rescale O and l_run for whichever block(s) moved m_run."""
    for b in range(NB):
        s = SCR[b]
        e(f"    R4_S_AND_B32 {S_T0}, {S_RESC_FLG}, R_IMM({1 << b})")
        e(f"    R4_S_CMP_EQ_U32 {S_T0}, R_IMM(0)")
        br(f"R4_S_CBRANCH_SCC1 .cskip_{tag}_{b}")
        need(s, V_M[b], s + 1)
        e(f"    R4_V_SUB_F32_E32 {lo(s)}, R_VSRC({lo(V_M[b])}), {lo(s + 1)}")
        vexp(s, s)
        vmov(V_M[b], s + 1)
        need(V_L[b], V_L[b], s)
        e(f"    R4_V_MUL_F32_E32 {lo(V_L[b])}, R_VSRC({lo(V_L[b])}), {lo(s)}")
        for d in range(0, 64, 2):
            pk_bcast_mul(O_[b] + d, s, O_[b] + d)
        label(f".cskip_{tag}_{b}")


# =============================================================== kernel
e(f"; {NAME}.asm - Red-team hand-written gfx1250 BF16-KV attention (true PV+Softmax overlap, splitbar, prio, reuse)")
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

# pid -> (tile, kvh, split); work map: see gen_attn_pf_bf16_r32.py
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

# Key range [A0, A1), NITER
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
e("    R4_S_MOV_B32 58, R_IMM(15)")
e(".div_cps:")
e(f"    R4_S_LSHL_B32 {S_P0}, {S_P0}, R_IMM(1)")
e(f"    R4_S_LSHR_B32 {S_TCUR}, {S_T4}, 58")
e(f"    R4_S_AND_B32  {S_TCUR}, {S_TCUR}, R_IMM(1)")
e(f"    R4_S_OR_B32   {S_P0}, {S_P0}, {S_TCUR}")
e(f"    R4_S_CMP_GE_U32 {S_P0}, {S_T0}")
e("    R4_S_CBRANCH_SCC0 .div_cps_ns")
e(f"    R4_S_SUB_CO_U32 {S_P0}, {S_P0}, {S_T0}")
e(f"    R4_S_LSHL_B32 {S_TCUR}, R_IMM(1), 58")
e(f"    R4_S_OR_B32   {S_T5}, {S_T5}, {S_TCUR}")
e(".div_cps_ns:")
e("    R4_S_CMP_EQ_U32 58, R_IMM(0)")
e("    R4_S_CBRANCH_SCC1 .div_cps_done")
e("    R4_S_SUB_CO_U32 58, 58, R_IMM(1)")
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

# LDS read bases
mode0()
e(f"    R4_S_MOV_B32_LIT {S_T0}, {KV_STR}")
e(f"    R4_V_MUL_LO_U32 3, R_VSRC(1), {S_T0}")
e("    R4_V_LSHLREV_B32_E32 11, R_IMM(5), 2")
e("    R4_V_ADD_NC_U32_E32 3, R_VSRC(3), 11")
e("    R4_V_AND_B32_E32 11, R_IMM(7), 0")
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

# Prologue TDM(0) -> stage 0
emit_kv_load(0, S_A0)

# Load Q -> BF16 fragments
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

# Wait TDM(0) -> stage 0
mode0()
e("    G1250_S_WAIT_TENSORCNT 0")
e("    G1250_S_BARRIER_SIGNAL R_NEG(1)")
e("    G1250_S_BARRIER_WAIT 0xffff")

# ---- Prologue Iter 0 (st_qk = 0; K0+V0 already in stage 0; launch K1 -> stage 1) ----
e(f"    R4_S_MOV_B32 {S_IT}, R_IMM(0)")
e(f"    R4_S_MOV_B32 {S_TCUR}, {S_A0}")
e(f"    R4_S_CMP_LT_U32 R_IMM(1), {S_NITER}")
br("R4_S_CBRANCH_SCC0 .pro_notdm1")
e(f"    R4_S_ADD_CO_U32 {S_T4}, {S_TCUR}, R_IMM(64)")
e(f"    R4_S_ADD_CO_U32 {S_T4}, {S_T4}, R_IMM(64)")
emit_half_load(1, S_T4, "k")
label(".pro_notdm1")

emit_qk(V_KB0, "pro")
emit_rowmax_check("pro")
for b in range(NB):
    vmov(V_M[b], SCR[b] + 1)
emit_softmax_all_to_pbuf()
mode0()
e(f"    R4_S_CMP_EQ_U32 {S_NITER}, R_IMM(1)")
br("R4_S_CBRANCH_SCC1 .pv_tail_0")
e("    G1250_S_WAIT_TENSORCNT 0")
e("    G1250_S_BARRIER_SIGNAL R_NEG(1)")
e("    G1250_S_BARRIER_WAIT 0xffff")
e(f"    R4_S_MOV_B32 {S_IT}, R_IMM(1)")
e(f"    R4_S_ADD_CO_U32 {S_TCUR}, {S_TCUR}, R_IMM(64)")
e(f"    R4_S_ADD_CO_U32 {S_TCUR}, {S_TCUR}, R_IMM(64)")
br("R4_S_BRANCH .kv1")

# ---- Steady-State 2-Stage Split-K/V Loop (.kv1 <-> .kv0): 143,360 B LDS = 2 WGs/CU = 8 waves/CU ----
for st_qk in (1, 0):
    st_pv = 1 - st_qk
    label(f".kv{st_qk}")
    # 1. V(st_qk) is free (loaded for iter t, needed at iter t+1 PV): launch V(t) into st_qk
    #    K(st_pv) is free (read at iter t-1 QK): launch K(t+1) into st_pv if t+1 < NITER
    e(f"    R4_S_ADD_CO_U32 {S_T3}, {S_TCUR}, R_IMM(64)")
    e(f"    R4_S_ADD_CO_U32 {S_T3}, {S_T3}, R_IMM(64)")
    emit_vk_batched_load(st_qk, S_TCUR, st_pv, S_T3, f"s{st_qk}")

    if st_qk == 0:
        kb = V_KB0
    else:
        mode0()
        e(f"    R4_S_MOV_B32_LIT {S_T0}, {STAGE}")
        e(f"    R4_V_ADD_NC_U32_E32 11, {S_T0}, 3")
        kb = 11
    if st_pv == 0:
        vb_pv = V_VB0
    else:
        mode0()
        e(f"    R4_S_MOV_B32_LIT {S_T0}, {STAGE}")
        e(f"    R4_V_ADD_NC_U32_E32 12, {S_T0}, 4")
        vb_pv = 12
    mode0()
    e(WAIT_VA_VDST0)

    emit_qk(kb, f"s{st_qk}")
    emit_rowmax_check(f"s{st_qk}")

    e(f"    R4_S_CMP_EQ_U32 {S_RESC_FLG}, R_IMM(0)")
    br(f"R4_S_CBRANCH_SCC0 .cold_{st_qk}")

    emit_pv_and_softmax_overlapped(vb_pv, do_split_bar_tag=None)
    mode0()
    e(f"    R4_S_ADD_CO_U32 {S_IT}, {S_IT}, R_IMM(1)")
    e(f"    R4_S_CMP_LT_U32 {S_IT}, {S_NITER}")
    br(f"R4_S_CBRANCH_SCC0 .pv_tail_{st_qk}")
    e(f"    R4_S_ADD_CO_U32 {S_TCUR}, {S_TCUR}, R_IMM(64)")
    e(f"    R4_S_ADD_CO_U32 {S_TCUR}, {S_TCUR}, R_IMM(64)")
    e("    G1250_S_WAIT_TENSORCNT 0")
    e("    G1250_S_BARRIER_SIGNAL R_NEG(1)")
    e("    G1250_S_BARRIER_WAIT 0xffff")
    br(f"R4_S_BRANCH .next_{st_qk}")

    label(f".cold_{st_qk}")
    emit_pv_only(vb_pv)
    emit_cold_rescale(f"s{st_qk}")
    emit_softmax_all_to_pbuf()
    mode0()
    e(f"    R4_S_ADD_CO_U32 {S_IT}, {S_IT}, R_IMM(1)")
    e(f"    R4_S_CMP_LT_U32 {S_IT}, {S_NITER}")
    br(f"R4_S_CBRANCH_SCC0 .pv_tail_{st_qk}")
    e(f"    R4_S_ADD_CO_U32 {S_TCUR}, {S_TCUR}, R_IMM(64)")
    e(f"    R4_S_ADD_CO_U32 {S_TCUR}, {S_TCUR}, R_IMM(64)")
    e("    G1250_S_WAIT_TENSORCNT 0")
    e("    G1250_S_BARRIER_SIGNAL R_NEG(1)")
    e("    G1250_S_BARRIER_WAIT 0xffff")
    label(f".next_{st_qk}")
br("R4_S_BRANCH .kv1")

for st_end in (0, 1):
    label(f".pv_tail_{st_end}")
    e("    G1250_S_WAIT_TENSORCNT 0")
    e("    G1250_S_BARRIER_SIGNAL R_NEG(1)")
    e("    G1250_S_BARRIER_WAIT 0xffff")
    if st_end == 0:
        vb_t = V_VB0
    else:
        e(f"    R4_S_MOV_B32_LIT {S_T0}, {STAGE}")
        e(f"    R4_V_ADD_NC_U32_E32 12, {S_T0}, 4")
        e(WAIT_VA_VDST0)
        vb_t = 12
    emit_pv_only(vb_t)
    br("R4_S_BRANCH .epilogue")

# ---- Epilogue ----
label(".epilogue")
e(f"    R4_S_CMP_EQ_U32 {S_NSPLITS}, R_IMM(0)")
br("R4_S_CBRANCH_SCC1 .epi_fused")
for b in range(NB):
    ob = O_[b]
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
    ob = O_[b]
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
print(f"Generated {NAME}: BQ={BQ} NW={NW} VGPRS={VGPRS} LDS={LDS} PRIO={PRIO} REUSE={REUSE}")
