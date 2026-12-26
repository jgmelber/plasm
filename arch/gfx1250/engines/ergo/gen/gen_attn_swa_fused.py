#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""gen_attn_swa_fused.py: k_cb_attn_swa_fused_pN_ergo, sliding-window attention of a small step in one dispatch.

Usage: gen_attn_swa_fused.py <out.asm> <N: key pages a split, 4 or 6>

Replaces k_cb_attn_bf16kvw_q8_ergo with split KV and k_cb_gqa_splitkv_merge_bf16_ergo; the math is theirs: BF16 queries, keys,
values and probabilities, f32 sums, softmax a key split, splits merged with weights 2^(m - max m), BF16 output.

Launch: block 32 (one wave), grid n_tiles * 2 * NWV workgroups, no LDS. Kernarg, 96 bytes (fields shared with the q8 kernel
keep its offsets):
  +0x00 u64 out           bf16 [M, 16, 128]
  +0x08 u64 partials      scratch, n_tiles * 2 * PB bytes
  +0x10 u64 q_rot         f32 [M, 16, 128]
  +0x18 u64 k_pool, +0x20 u64 v_pool     bf16 [pages, 16, 2, 128]
  +0x28 u64 counters      n_tiles * 2 * 128 bytes: zero before the first dispatch, then used by nothing else
  +0x38 u64 block_table   u32 [reqs, max_pages_req]; only the request's own row is read
  +0x40 u64 tiles         {tok_offset, seq_pos, req_slot, tile_m <= 8} [n_tiles]
  +0x4C u32 max_pages_req
  +0x50 u32 window        1..512

Method: a (tile, kv head) has 64 rows (8 tokens x 8 heads) and up to 34 key pages. NWV = 2 NS waves work on it in two phases.
  1. Wave w takes a row half and one of NS key splits of CP pages: S = K Q^T, softmax, P (bf16) and (m, l) to memory.
  2. When all of them have done so (arrive()), the first NU waves take 16 or 32 rows and 32 dims of all splits each: O_k = P_k V,
     merge, output. Their values are loaded while P is on its way to memory.
P is a quarter of the size of the partial sums O_k that the split-KV kernel writes, and stores are what costs most here.
"""

import os
import sys

OUT = sys.argv[1]
CP = int(sys.argv[2])  # pages a key split (even)
NS = -(-34 // CP)  # key splits
NB = 2  # 16-row blocks a wave in phase 1
NWV = 2 * NS  # waves a (tile, kv head)
RB = int(os.environ.get("AF_RB", "1" if CP == 4 else "2"))  # row blocks of a unit in phase 2
NUR = 4 // RB  # units along the rows
NU = 4 * NUR  # units (16 RB rows, 32 dims): waves with work in phase 2
POLLS = int(os.environ.get("AF_POLLS", "4000"))  # 1: test builds that force takeovers
PROF = int(os.environ.get("AF_PROF", "0"))  # 1: 100 MHz time stamps of every wave to counters + 512 KiB + wave * 64
NP = NS * CP  # pages of all splits
MLS = 8 * NS  # (m, l) of a row
PS = CP * 512  # P of 16 rows and a split
PB = 4 * NS * PS + 64 * MLS  # scratch bytes a (tile, kv head): P [row block][split], then (m, l) [row][split]
assert CP % 2 == 0 and CP <= 6 and NU <= NWV <= 48 and NP <= 36 and RB * NS <= 12

S_OUT, S_PART, S_Q, S_K, S_V, S_CNTB, S_BT, S_TILES, S_MPR, S_WIN = 4, 6, 8, 10, 12, 14, 18, 20, 23, 24
S_ROW, S_ML = 25, 26
S_PAIR, S_W, S_SPLIT, S_HALF, S_KVH, S_NC = 28, 29, 30, 31, 32, 33
S_TOK0, S_POS0, S_SLOT, S_TILEM = 36, 37, 38, 39
S_LOPG, S_HIPG, S_PG0, S_KEY0 = 40, 41, 42, 43
T0, T1, T2, T3, T4, T5 = 44, 45, 46, 47, 48, 49
S_ST, S_OLD, S_TODO, S_CNT, S_MASK = 50, 52, 54, 56, 57
S_PB, S_A = 58, 60
S_XL, S_XH, S_C, S_NEG, S_NINF = 62, 63, 64, 65, 66
S_KID = [16, 17, 22, 34, 35, 67]  # page ids of the wave's key split
S_PID = 68  # page ids of all splits: NP
S_P1, S_RET = 104, 105  # phase 1 has work; the value loads return to: 0 phase 1, 1 phase 2
S_STAMP = [0, 1, 6, 7, 8, 9, 10, 11, 18]

V_L, V_R, V_H, V_KA, V_VA, V_L16, V_MLA, V_Z = 0, 1, 2, 3, 4, 5, 6, 7
V_QA = [8, 9]  # query address of row block b
V_OA, V_C, V_NM, V_T = 10, 12, 14, 16  # output address, C_ATT, scratch 16..63
V_LO, V_HI = [22, 18], [23, 19]  # first and last key of the rows of block b, relative to the lane's first key
V_M, V_LS = [64, 66], [65, 67]  # (m, l) of row block b, a pair
V_ML, V_AC = 72, 96  # (m, l) of the splits, output sums
K0 = 128  # phase 1: keys, queries, scores / P
Q0 = K0 + 32 * CP
S0 = max(Q0 + 64 * NB, K0 + 8 * NP)
V0 = K0  # phase 2: values (loaded while P is on its way to memory: clear of S0), P, sums O_k
P0 = V0 + 8 * NP
O0 = P0 + 4 * NP * RB
VG = max(S0 + 8 * CP * NB, O0 + 16 * NS * RB)
assert VG <= 1024


def KR(p, w):
    return K0 + 32 * p + 8 * w  # keys: page p, dims 32 w..


def VR(g, d):
    return V0 + 16 * g + 8 * d  # values: key group g (2 pages), dims 16 d.. of the unit


def QR(b, w):
    return Q0 + 64 * b + 8 * w


def SR(b, p):
    return S0 + 8 * CP * b + 8 * p


def PR(r, g):
    return P0 + 4 * NP * r + 8 * g  # P: row block r of the unit, key group g


def OR(r, s, d):
    return O0 + 16 * (NS * r + s) + 8 * d  # O_k of split s


def ML(r, s):
    return V_ML + 2 * (NS * r + s)


def AC(r):
    return V_AC + 16 * r


out, cur = [], 0


def e(s=""):
    out.append(s)


def need(dst=None, s0=None, s1=None, s2=None):
    global cur
    mask = val = 0
    for sh, r in ((0, s0), (2, s1), (4, s2), (6, dst)):
        if r is not None:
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


VA, VS = "    G1250_S_WAIT_ALU 0x0f9f", "    G1250_S_WAIT_ALU 0xff83"


def vop3p(op, vd, a, b, c=None, mods=0x1A000000, hi=0x4000):
    need(vd, a, b, c)
    w1 = mods | (256 + lo(a)) | ((256 + lo(b)) << 9) | ((256 + lo(c)) << 18 if c is not None else 0)
    e(f"    dd 0x{op | hi | lo(vd):08x}, 0x{w1:08x}")


def pk_add(vd, a, b):
    vop3p(0xCC290000, vd, a, b)


def pk_fma_scale_shift(vd, s1, vec, s2):
    vop3p(0xCC1F0000, vd, s1, vec, s2, mods=0x10000000, hi=0)


def pk_fma_acc(vd, vec, s1):
    vop3p(0xCC1F0000, vd, vec, s1, vd, mods=0x08000000)


def max3(vd, a, b, c):
    need(vd, a, b, c)
    e(f"    dd 0x{0xD62A0000 | lo(vd):08x}, 0x{(256 + lo(a)) | ((256 + lo(b)) << 9) | ((256 + lo(c)) << 18):08x}")


def max_num(vd, a, b):
    need(vd, a, b)
    e(f"    R4_V_MAX_NUM_F32_E32 {lo(vd)}, R_VSRC({lo(a)}), {lo(b)}")


def x16(vd, vs):
    need(vd, vs)
    e(f"    dd 0x{0xD65C0000 | lo(vd):08x}, 0x{(256 + lo(vs)) | (S_XL << 9) | (S_XH << 18):08x}")


def v1(mn, vd, a):
    need(vd, a)
    e(f"    {mn} {lo(vd)}, R_VSRC({lo(a)})")


def vs1(vd, s):
    need(vd)
    e(f"    R4_V_MOV_B32_E32 {lo(vd)}, {s}")


def v2(mn, vd, a, b):
    need(vd, a, b)
    e(f"    {mn} {lo(vd)}, R_VSRC({lo(a)}), {lo(b)}")


def v2s(mn, vd, s, b):
    need(vd, None, b)
    e(f"    {mn} {lo(vd)}, {s}, {lo(b)}")


def cvt(vd, a, b):
    need(vd, a, b)
    e(f"    G1250_V_CVT_PK_BF16_F32 {lo(vd)}, R_VSRC({lo(a)}), R_VSRC({lo(b)})")


def wmma(vd, a, b, acc):
    need(vd, a, b, vd if acc else None)
    e(
        f"    dd 0x{0xCC620000 | lo(vd):08x}, 0x{0x18000000 | ((256 + lo(vd) if acc else 0x80) << 18) | ((256 + lo(b)) << 9) | (256 + lo(a)):08x}"
    )


class LQ:
    """global loads return in order: need(tag) waits until tag has arrived"""

    q = []  # noqa: RUF012

    def need(self, t):
        if t in self.q:
            i = len(self.q) - 1 - self.q[::-1].index(t)
            e(f"    R4_S_WAIT_LOADCNT {min(62, len(self.q) - i - 1)}")  # 63, the end of the counter, never waits
            self.q = self.q[i + 1 :]


L = LQ()


def gl(vd, va, sb, off, tag, tr=False, w=128):
    need(vd, va)
    if tr:
        e(f"    G1250_ENC_VGLOBAL 0x57, {lo(vd)}, {va}, 0, {sb}, {off}, 0   ; global_load_tr16_b128")
    else:
        e(f"    G1250_GLOBAL_LOAD_B{w} {lo(vd)}, {va}, {sb}, {off}, {'M_SCOPE_DEV' if tag[0] == 'p' else '0'}")
    L.q.append(tag)


def lit(s, v):
    e(f"    R4_S_MOV_B32_LIT {s}, {v:#x}" if v > 64 else f"    R4_S_MOV_B32 {s}, R_IMM({v})")


def add64(d, a, b32):
    e(f"    R4_S_ADD_CO_U32 {d}, {a}, {b32}")
    e(f"    R4_S_ADD_CO_CI_U32 {d + 1}, {a + 1}, R_IMM(0)")


def stamp(i):
    if PROF:
        mode0()
        e("    dd 0xBE824D83                                      ; s_sendmsg_rtn_b64 s[2:3], REALTIME")
        e("    R4_S_WAIT_KMCNT 0")
        e(f"    R4_S_MOV_B32 {S_STAMP[i]}, 2")


def atomic64(vdst, vdata):
    e(
        f"    G1250_ENC_VGLOBAL 0x43, {vdst or 0}, {V_Z}, {vdata}, {S_ST}, 0, M_SCOPE_DEV{'|M_TH(1)' if vdst else ''}   ; global_atomic_add_u64"
    )
    e(VS)


def arrive():
    """The waves of a (tile, kv head) meet on one 64-bit word: bits 15:0 count arrivals (64 a dispatch, so bits 15:6 change when
    the last wave has stored its part), bit 16 + w says that wave w left. A wave that has polled POLLS times leaves; the last
    one to arrive then does the units of those as well. So the result does not depend on all workgroups running at once."""
    label(".arrive")
    e(f"    R4_S_CMP_EQ_U32 {S_W}, R_IMM(0)")
    e(f"    G1250_S_CSELECT_B32 {T0}, R_IMM({65 - NWV}), R_IMM(1)")
    e(f"    R4_S_MOV_B32 {S_TODO}, R_IMM(0)")
    e(f"    R4_S_MOV_B32 {S_TODO + 1}, R_IMM(0)")
    e(VS)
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
    br("R4_S_CBRANCH_SCC1 .last")
    e(f"    R4_S_CMP_EQ_U32 {S_UV}, R_IMM(0)")
    br("R4_S_CBRANCH_SCC1 .fin")
    lit(S_CNT, POLLS)
    label(".poll")
    e(VA)  # the load writes what the last v_readfirstlane reads
    e(f"    G1250_GLOBAL_LOAD_B32 {V_T + 2}, {V_Z}, {S_ST}, 0, M_SCOPE_DEV")
    e("    R4_S_WAIT_LOADCNT 0")
    e(f"    R4_V_READFIRSTLANE_B32 {T1}, {V_T + 2}")
    e(f"    R4_S_XOR_B32 {T1}, {T1}, {S_OLD}")
    e(f"    G1250_S_AND_B32 {T1}, {T1}, S_LIT32, 0xffc0")
    br("R4_S_CBRANCH_SCC1 .go")
    e(f"    R4_S_SUB_CO_U32 {S_CNT}, {S_CNT}, R_IMM(1)")
    e(f"    R4_S_CMP_EQ_U32 {S_CNT}, R_IMM(0)")
    br("R4_S_CBRANCH_SCC0 .poll")
    # leave, unless the last wave came in between (it did not see this bit then: take it back)
    e(f"    R4_S_ADD_CO_U32 {T0}, {S_W}, R_IMM(16)")
    e(f"    G1250_S_LSHL_B64 {T2}, R_IMM(1), {T0}")
    e(f"    R4_V_MOV_B32_E32 {V_T}, {T2}")
    e(f"    R4_V_MOV_B32_E32 {V_T + 1}, {T3}")
    e(VA)
    atomic64(V_T + 2, V_T)
    e("    R4_S_WAIT_LOADCNT 0")
    e(f"    R4_V_READFIRSTLANE_B32 {T1}, {V_T + 2}")
    e(f"    R4_S_XOR_B32 {T1}, {T1}, {S_OLD}")
    e(f"    G1250_S_AND_B32 {T1}, {T1}, S_LIT32, 0xffc0")
    br("R4_S_CBRANCH_SCC1 .neg")
    e("    R4_S_ENDPGM")
    # last wave: clear what it saw, keep the count within 7 bits
    label(".last")
    e(f"    G1250_S_LSHR_B64 {S_TODO}, {S_OLD}, R_IMM(16)")
    e(f"    G1250_S_AND_B32 {T2}, {S_OLD}, S_LIT32, 0xffff0000")
    e(f"    G1250_S_AND_B32 {T1}, {T1}, S_LIT32, 128")
    e(f"    R4_S_OR_B32 {T2}, {T2}, {T1}")
    e(f"    R4_S_MOV_B32 {T3}, {S_OLD + 1}")
    e(f"    R4_S_OR_B32 {T1}, {T2}, {T3}")
    br("R4_S_CBRANCH_SCC0 .go")
    label(".neg")
    e(f"    R4_S_SUB_CO_U32 {T2}, R_IMM(0), {T2}")
    e(f"    dd 0x{0x82800000 | (T3 << 16) | (T3 << 8) | 0x80:08x}   ; s_sub_co_ci_u32 T3, 0, T3")
    e(f"    R4_V_MOV_B32_E32 {V_T}, {T2}")
    e(f"    R4_V_MOV_B32_E32 {V_T + 1}, {T3}")
    e(VA)
    atomic64(None, V_T)
    label(".go")
    e("    R4_S_MOV_B32 S_EXEC_LO, R_NEG(1)")
    stamp(6)


# ------------------------------------------------------------------------------------------------ prologue
S_UV = S_LOPG  # this wave has a unit in phase 2 (shares S_LOPG, whose last use is before that)


def splits_below_nc(s, target):
    """leave a loop over the splits at the first unused one"""
    if s:
        mode0()
        e(f"    R4_S_CMP_LT_U32 R_IMM({s}), {S_NC}")
        br(f"R4_S_CBRANCH_SCC0 {target}")


def unit_valid():
    """SCC = 1: unit S_ROW exists and has rows"""
    e(f"    R4_S_AND_B32 {T0}, {S_ROW}, R_IMM({NUR - 1})")
    e(f"    R4_S_LSHL_B32 {T0}, {T0}, R_IMM({RB})                          ; its first token")
    e(f"    R4_S_CMP_LT_U32 {T0}, {S_TILEM}")
    e(f"    G1250_S_CSELECT_B32 {T0}, R_IMM(1), R_IMM(0)")
    e(f"    R4_S_CMP_LT_U32 {S_ROW}, R_IMM({NU})")
    e(f"    G1250_S_CSELECT_B32 {T0}, {T0}, R_IMM(0)")
    e(f"    R4_S_CMP_LT_U32 R_IMM(0), {T0}")


e("; Copyright (C) 2026 Advanced Micro Devices, Inc.")
e("; SPDX-License-Identifier: MIT")
e(
    f"; k_cb_attn_swa_fused_p{CP}_ergo.asm: sliding-window attention of a small step, key splits and their merge in one dispatch."
)
e(f"; Generated: python3 gen/gen_attn_swa_fused.py <this file> {CP} (contract and method: see there).")
e("bits 64")
e('%include "gfx1250_ext.inc"')
e("    dd 0, 0, 96, 0")
e("    dq 256")
e("    times 20 db 0")
e("    dd 0x00000010")
e(f"    dd 0x{0xE00F0000 | ((VG + 15) // 16 - 1):08x}")
e("    dd 0x00000384")
e("    dw 0x0408, 0")
e("    dd 0")
e("    times (256 - 64) db 0")
e("    G1250_S_SETREG_IMM32_B32 HWREG(26, 0, 2), 0x2")
e("    G1250_S_SETREG_IMM32_B32 HWREG(26, 2, 1), 0x1")
e(f"    G1250_S_LOAD_B256 {S_OUT}, 0, 0")
e(f"    G1250_S_LOAD_B256 {S_V}, 0, 32")
e(f"    G1250_S_LOAD_B128 {S_TILES}, 0, 64")
e(f"    G1250_S_LOAD_B32 {S_WIN}, 0, 80")
stamp(0)
lit(T0, (2**32 + NWV - 1) // NWV)
e(f"    G1250_S_MUL_HI_U32 {S_PAIR}, S_TTMP9, {T0}                 ; tile * 2 + kv head")
e(f"    G1250_S_MUL_I32 {T1}, {S_PAIR}, S_LIT32, {NWV}")
e(f"    R4_S_SUB_CO_U32 {S_W}, S_TTMP9, {T1}                       ; wave of the pair")
e(f"    R4_S_CMP_GE_U32 {S_W}, R_IMM({NS})")
e(f"    G1250_S_CSELECT_B32 {S_HALF}, R_IMM(1), R_IMM(0)")
e(f"    G1250_S_CSELECT_B32 {T0}, R_IMM({NS}), R_IMM(0)")
e(f"    R4_S_SUB_CO_U32 {S_SPLIT}, {S_W}, {T0}")
e(f"    R4_S_AND_B32 {S_KVH}, {S_PAIR}, R_IMM(1)")
e(f"    R4_S_LSHR_B32 {T0}, {S_PAIR}, R_IMM(1)")
e(f"    R4_S_LSHL_B32 {T0}, {T0}, R_IMM(4)")
e(f"    R4_S_MOV_B32 {S_ROW}, {S_W}")
e(f"    R4_S_MOV_B32 {S_RET}, R_IMM(0)")
lit(S_XL, 0x76543210), lit(S_XH, 0xFEDCBA98), lit(S_C, 0x3E0293EE), lit(S_NEG, 0xF149F2CA), lit(S_NINF, 0xFF800000)
e(f"    R4_V_AND_B32_E32 {V_L}, R_IMM(31), 0")
e(f"    R4_V_AND_B32_E32 {V_R}, R_IMM(15), {V_L}")
e(f"    R4_V_LSHRREV_B32_E32 {V_H}, R_IMM(4), {V_L}")
e(f"    R4_V_LSHLREV_B32_E32 {V_L16}, R_IMM(4), {V_L}")
e(f"    R4_V_MOV_B32_E32 {V_Z}, R_IMM(0)")
e(f"    R4_V_LSHLREV_B32_E32 {V_KA}, R_IMM(9), {V_R}")
e(f"    G1250_V_LSHL_ADD_U32 {V_KA}, R_VSRC({V_H}), R_IMM(5), R_VSRC({V_KA})      ; K: key * 512 + half * 32")
e(f"    R4_V_AND_B32_E32 {V_VA}, R_IMM(7), {V_L}")
e(f"    G1250_V_LSHL_ADD_U32 {V_VA}, R_VSRC({V_H}), R_IMM(3), R_VSRC({V_VA})")
e(f"    R4_V_LSHLREV_B32_E32 {V_VA}, R_IMM(9), {V_VA}")
e(f"    R4_V_LSHRREV_B32_E32 {V_T}, R_IMM(3), {V_L}")
e(f"    R4_V_AND_B32_E32 {V_T}, R_IMM(1), {V_T}                    ; lane bit 3")
e(
    f"    G1250_V_LSHL_ADD_U32 {V_VA}, R_VSRC({V_T}), R_IMM(4), R_VSRC({V_VA})      ; V: (lane & 7 + 8 half) * 512 + 16 * bit 3"
)
e(f"    R4_V_AND_B32_E32 {V_OA}, R_IMM(7), {V_L}")
e(f"    R4_V_LSHLREV_B32_E32 {V_OA}, R_IMM(8), {V_OA}")
e(f"    G1250_V_LSHL_ADD_U32 {V_OA}, R_VSRC({V_T}), R_IMM(12), R_VSRC({V_OA})")
e(
    f"    G1250_V_LSHL_ADD_U32 {V_OA}, R_VSRC({V_H}), R_IMM(4), R_VSRC({V_OA})      ; output: token * 4096 + head * 256 + half * 16"
)
lit(T1, MLS)
e(f"    G1250_V_MUL_LO_U32 {V_MLA}, R_VSRC({V_R}), {T1}")
e(f"    R4_V_MOV_B32_E32 {V_C}, {S_C}")
e("    R4_S_WAIT_KMCNT 0")
e(f"    G1250_S_LOAD_B128 {S_TOK0}, {S_TILES}, 0, {T0}")
# scratch of the pair
e(f"    G1250_S_MUL_HI_U32 {T1}, {S_PAIR}, S_LIT32, {PB}")
e(f"    G1250_S_MUL_I32 {T0}, {S_PAIR}, S_LIT32, {PB}")
e(f"    R4_S_ADD_CO_U32 {S_PB}, {S_PART}, {T0}")
e(f"    R4_S_ADD_CO_CI_U32 {S_PB + 1}, {S_PART + 1}, {T1}")
lit(T0, 4 * NS * PS)
add64(S_ML, S_PB, T0)
e(f"    R4_S_LSHL_B32 {T0}, {S_PAIR}, R_IMM(7)")
add64(S_ST, S_CNTB, T0)
e("    R4_S_WAIT_KMCNT 0")
# ---- key pages: from the window start of the first row to the last row
e(f"    R4_S_ADD_CO_U32 {T0}, {S_POS0}, R_IMM(1)")
e(f"    R4_S_SUB_CO_U32 {T1}, {T0}, {S_WIN}")
e(f"    R4_S_CMP_LT_U32 {S_WIN}, {T0}")
e(f"    G1250_S_CSELECT_B32 {T1}, {T1}, R_IMM(0)")
e(f"    R4_S_LSHR_B32 {S_LOPG}, {T1}, R_IMM(4)")
e(f"    R4_S_ADD_CO_U32 {T2}, {S_POS0}, {S_TILEM}                  ; end")
e(f"    R4_S_SUB_CO_U32 {T3}, {T2}, R_IMM(1)")
e(f"    R4_S_LSHR_B32 {S_HIPG}, {T3}, R_IMM(4)")
e(f"    R4_S_SUB_CO_U32 {S_CNT}, {S_HIPG}, {S_LOPG}                 ; pages - 1")
if CP in (2, 4, 8):
    e(f"    R4_S_LSHR_B32 {T0}, {S_CNT}, R_IMM({CP.bit_length() - 1})")
else:
    lit(T1, (2**32 + CP - 1) // CP)
    e(f"    G1250_S_MUL_HI_U32 {T0}, {S_CNT}, {T1}")
e(f"    R4_S_ADD_CO_U32 {S_NC}, {T0}, R_IMM(1)                     ; key splits in use")
e(f"    R4_S_MUL_I32 {T4}, {S_SLOT}, {S_MPR}")
# page ids of all splits. Only entries of the request's row of the table are read: near its end one by one, up to the last page
e(f"    R4_S_ADD_CO_U32 {T1}, {S_LOPG}, R_IMM({NP})")
e(f"    R4_S_CMP_LT_U32 {S_MPR}, {T1}")
br("R4_S_CBRANCH_SCC1 .ids_end")
e(f"    R4_S_ADD_CO_U32 {T0}, {T4}, {S_LOPG}")
e(f"    R4_S_LSHL_B32 {T0}, {T0}, R_IMM(2)")
e(f"    G1250_S_LOAD_B512 {S_PID}, {S_BT}, 0, {T0}")
e(f"    R4_S_CMP_LT_U32 {S_CNT}, R_IMM(16)")
br("R4_S_CBRANCH_SCC1 .ids")
e(f"    G1250_S_LOAD_B512 {S_PID + 16}, {S_BT}, 64, {T0}")
e(f"    R4_S_CMP_LT_U32 {S_CNT}, R_IMM(32)")
br("R4_S_CBRANCH_SCC1 .ids")
e(f"    G1250_S_LOAD_B128 {S_PID + 32}, {S_BT}, 128, {T0}")
br("R4_S_BRANCH .ids")
label(".ids_end")
for p in range(NP):
    e(f"    R4_S_ADD_CO_U32 {T0}, {S_LOPG}, R_IMM({p})")
    e(f"    G1250_S_MIN_U32 {T0}, {T0}, {S_HIPG}")
    e(f"    R4_S_ADD_CO_U32 {T0}, {T0}, {T4}")
    e(f"    R4_S_LSHL_B32 {T0}, {T0}, R_IMM(2)")
    e(f"    G1250_S_LOAD_B32 {S_PID + p}, {S_BT}, 0, {T0}")
label(".ids")
e(f"    R4_S_LSHL_B32 {T0}, {S_HALF}, R_IMM(2)")
e(f"    R4_S_CMP_LT_U32 {T0}, {S_TILEM}                            ; second half: tokens 4..7")
e(f"    G1250_S_CSELECT_B32 {S_P1}, R_IMM(1), R_IMM(0)")
e(f"    R4_S_CMP_LT_U32 {S_SPLIT}, {S_NC}")
e(f"    G1250_S_CSELECT_B32 {S_P1}, {S_P1}, R_IMM(0)")
e(f"    R4_S_CMP_EQ_U32 {S_P1}, R_IMM(0)")
br("R4_S_CBRANCH_SCC1 .values")
# ------------------------------------------------------------------------------------------------ phase 1: load queries and keys
e(f"    G1250_S_MUL_I32 {T0}, {S_SPLIT}, S_LIT32, {CP}")
e(f"    R4_S_ADD_CO_U32 {S_PG0}, {S_LOPG}, {T0}")
e(f"    R4_S_LSHL_B32 {S_KEY0}, {S_PG0}, R_IMM(4)")
for p in range(CP):
    if p:
        e(f"    R4_S_ADD_CO_U32 {T0}, {S_PG0}, R_IMM({p})")
    e(f"    G1250_S_MIN_U32 {T0}, {T0 if p else S_PG0}, {S_HIPG}")
    e(f"    R4_S_ADD_CO_U32 {T0}, {T0}, {T4}")
    e(f"    R4_S_LSHL_B32 {T0}, {T0}, R_IMM(2)")
    e(f"    G1250_S_LOAD_B32 {S_KID[p]}, {S_BT}, 0, {T0}")
# mask needed: 1 = keys before the window of the last row (then in the first 2 pages), 2 = keys after the first row
e(f"    R4_S_SUB_CO_U32 {T1}, {T2}, {S_WIN}")
e(f"    R4_S_CMP_LT_U32 {S_WIN}, {T2}")
e(f"    G1250_S_CSELECT_B32 {T1}, {T1}, R_IMM(0)")
e(f"    R4_S_CMP_LT_U32 {S_KEY0}, {T1}")
e(f"    G1250_S_CSELECT_B32 {S_MASK}, R_IMM(1), R_IMM(0)")
e(f"    G1250_S_ADD_CO_I32 {T0}, {S_KEY0}, S_LIT32, {16 * CP - 1}")
e(f"    R4_S_CMP_LT_U32 {S_POS0}, {T0}")
e(f"    G1250_S_CSELECT_B32 {T0}, R_IMM(2), R_IMM(0)")
e(f"    R4_S_OR_B32 {S_MASK}, {S_MASK}, {T0}")
# queries: row = half * 32 + 16 b + lane & 15 = token * 8 + head
e(f"    R4_S_SUB_CO_U32 {T1}, {S_TILEM}, R_IMM(1)")
e(f"    R4_S_LSHL_B32 {T5}, {S_KVH}, R_IMM(3)")
for b in range(NB):
    e(f"    R4_S_LSHL_B32 {T0}, {S_HALF}, R_IMM(5)")
    e(f"    R4_S_ADD_CO_U32 {T0}, {T0}, R_IMM({16 * b})")
    e(f"    R4_V_ADD_NC_U32_E32 {V_T}, {T0}, {V_R}")
    e(f"    R4_V_LSHRREV_B32_E32 {V_T + 1}, R_IMM(3), {V_T}")
    e(f"    R4_V_AND_B32_E32 {V_T + 2}, R_IMM(7), {V_T}")
    e(f"    G1250_V_MIN_U32_E32 {V_T + 1}, {T1}, {V_T + 1}         ; rows past the tile: its last token again (unused)")
    e(f"    R4_V_ADD_NC_U32_E32 {V_T + 1}, {S_TOK0}, {V_T + 1}")
    e(f"    G1250_V_LSHL_ADD_U32 {V_T + 1}, R_VSRC({V_T + 1}), R_IMM(4), R_VSRC({V_T + 2})")
    e(f"    R4_V_ADD_NC_U32_E32 {V_T + 1}, {T5}, {V_T + 1}")
    e(f"    R4_V_LSHLREV_B32_E32 {V_QA[b]}, R_IMM(9), {V_T + 1}")
    e(f"    G1250_V_LSHL_ADD_U32 {V_QA[b]}, R_VSRC({V_H}), R_IMM(6), R_VSRC({V_QA[b]})")
e(VA)
for b in range(NB):
    for w in range(4):
        for g in range(4):
            gl(QR(b, 0) + 16 * w + 4 * g, V_QA[b], S_Q, w * 128 + g * 16, ("q", b))
mode0()
e("    R4_S_WAIT_KMCNT 0")
stamp(1)


def page_base(d, base, pid, low):
    """s[d:d+1] = base + page * 8192 + low (< 8192)"""
    e(f"    R4_S_LSHL_B32 {T0}, {pid}, R_IMM(13)")
    e(f"    R4_S_LSHR_B32 {T1}, {pid}, R_IMM(19)")
    e(f"    R4_S_OR_B32 {T0}, {T0}, {low}")
    e(f"    R4_S_ADD_CO_U32 {d}, {base}, {T0}")
    e(f"    R4_S_ADD_CO_CI_U32 {d + 1}, {base + 1}, {T1}")


e(f"    R4_S_LSHL_B32 {T5}, {S_KVH}, R_IMM(8)")
for p in range(CP):
    mode0()
    page_base(T2, S_K, S_KID[p], T5)
    for w in range(4):
        for i in range(2):
            gl(KR(p, w) + 4 * i, V_KA, T2, w * 64 + 16 * i, ("k", p))
for b in range(NB):
    L.need(("q", b))
    for w in range(4):
        for i in range(8):
            cvt(QR(b, w) + i, QR(b, 0) + 16 * w + 2 * i, QR(b, 0) + 16 * w + 2 * i + 1)
stamp(2)
L.need(("k", CP - 1))
stamp(3)
# ---- S^T = K . Q^T
for w in range(4):
    for p in range(CP):
        for b in range(NB):
            wmma(SR(b, p), KR(p, w), QR(b, w), w > 0)
# ---- mask: key 16 p + 8 half + i of the split, valid in [first key of the row - KEY0, its position - KEY0]
mode0()
e(f"    R4_S_CMP_EQ_U32 {S_MASK}, R_IMM(0)")
br("R4_S_CBRANCH_SCC1 .nomask")
e(f"    R4_V_MOV_B32_E32 {V_T + 4}, {S_NINF}")
for b in range(NB):
    e(f"    R4_S_LSHL_B32 {T0}, {S_HALF}, R_IMM(5)")
    e(f"    R4_S_ADD_CO_U32 {T0}, {T0}, R_IMM({16 * b})")
    e(f"    R4_V_ADD_NC_U32_E32 {V_T}, {T0}, {V_R}")
    e(f"    R4_V_LSHRREV_B32_E32 {V_T}, R_IMM(3), {V_T}")
    e(f"    R4_V_ADD_NC_U32_E32 {V_HI[b]}, {S_POS0}, {V_T}                ; position of the row")
    e(f"    R4_V_ADD_NC_U32_E32 {V_LO[b]}, R_IMM(1), {V_HI[b]}")
    e(f"    R4_V_CMP_GT_U32_E32 {S_WIN}, {V_LO[b]}")
    e(f"    G1250_V_SUBREV_NC_U32_E32 {V_LO[b]}, {S_WIN}, {V_LO[b]}")
    e(f"    R4_V_CNDMASK_B32_E32 {V_LO[b]}, R_VSRC({V_LO[b]}), {V_Z}         ; its first key")
    e(f"    R4_V_LSHLREV_B32_E32 {V_T + 1}, R_IMM(3), {V_H}")
    e(f"    R4_V_ADD_NC_U32_E32 {V_T + 1}, {S_KEY0}, {V_T + 1}")
    e(f"    G1250_V_SUB_NC_U32_E32 {V_LO[b]}, R_VSRC({V_LO[b]}), {V_T + 1}")
    e(f"    G1250_V_SUB_NC_U32_E32 {V_HI[b]}, R_VSRC({V_HI[b]}), {V_T + 1}")
for side, cmp, lim, pages in ((1, "LT", V_LO, 2), (2, "GT", V_HI, CP)):
    mode0()
    e(f"    R4_S_AND_B32 {T0}, {S_MASK}, R_IMM({side})")
    br(f"R4_S_CBRANCH_SCC0 .side{side}")
    for b in range(NB):
        for p in range(pages):
            for i in range(8):
                c = 16 * p + i
                mode0()
                if c > 64:
                    lit(T0, c)
                e(f"    G1250_V_CMP_{cmp}_I32_E32 {f'R_IMM({c})' if c <= 64 else T0}, {lim[b]}")
                v2("R4_V_CNDMASK_B32_E32", SR(b, p) + i, SR(b, p) + i, V_T + 4)
    label(f".side{side}")
label(".nomask")
# ---- softmax over the split: m = log2-domain maximum, P = 2^(S C - m), l = sum P
for b in range(NB):
    t = V_T + 8
    for i in range(4):
        vs1(t + i, S_NEG)
    for n in range(4 * CP):
        max3(t + (n & 3), t + (n & 3), SR(b, 0) + 2 * n, SR(b, 0) + 2 * n + 1)
    max_num(t, t, t + 1), max_num(t + 2, t + 2, t + 3), max_num(t, t, t + 2)
    x16(t + 1, t)
    max_num(t, t, t + 1)
    v2("R4_V_MUL_F32_E32", V_M[b], t, V_C)
    mode0()
    e(f"    R4_S_MOV_B32_LIT {T0}, 0x80000000")
    v2s("R4_V_XOR_B32_E32", V_NM, T0, V_M[b])
    for n in range(0, 8 * CP, 2):
        pk_fma_scale_shift(SR(b, 0) + n, V_C, SR(b, 0) + n, V_NM)
    for n in range(8 * CP):
        v1("R4_V_EXP_F32_E32", SR(b, 0) + n, SR(b, 0) + n)
    for i in range(8):
        v1("R4_V_MOV_B32_E32", t + i, SR(b, 0) + i)
    for n in range(8, 8 * CP, 2):
        pk_add(t + (n & 7), t + (n & 7), SR(b, 0) + n)
    pk_add(t, t, t + 2), pk_add(t + 4, t + 4, t + 6), pk_add(t, t, t + 4)
    v2("R4_V_ADD_F32_E32", t, t, t + 1)
    x16(t + 1, t)
    v2("R4_V_ADD_F32_E32", V_LS[b], t, t + 1)
    for n in range(4 * CP):  # P of key group g at SR(b, 2 g) .. + 7
        g, i = n // 8, n % 8
        cvt(SR(b, 2 * g) + i, SR(b, 2 * g) + 2 * i, SR(b, 2 * g) + 2 * i + 1)
# ---- to memory: P [row block][split] as it lies in the registers, (m, l) [row][split]
mode0()
if PROF:
    e(VA)
stamp(4)
e(VA)
for b in range(NB):
    mode0()
    e(f"    R4_S_LSHL_B32 {T4}, {S_HALF}, R_IMM(1)")
    e(f"    R4_S_ADD_CO_U32 {T4}, {T4}, R_IMM({b})                         ; row block")
    e(f"    G1250_S_MUL_I32 {T0}, {T4}, S_LIT32, {NS * PS}")
    e(f"    G1250_S_MUL_I32 {T1}, {S_SPLIT}, S_LIT32, {PS}")
    e(f"    R4_S_ADD_CO_U32 {T0}, {T0}, {T1}")
    add64(S_A, S_PB, T0)
    for g in range(CP // 2):
        for i in range(2):
            need(None, V_L16, SR(b, 2 * g))
            e(
                f"    G1250_GLOBAL_STORE_B128 {V_L16}, {lo(SR(b, 2 * g) + 4 * i)}, {S_A}, {g * 1024 + i * 512}, M_SCOPE_DEV"
            )
    mode0()
    e(f"    G1250_S_MUL_I32 {T0}, {T4}, S_LIT32, {16 * MLS}")
    e(f"    R4_S_LSHL_B32 {T1}, {S_SPLIT}, R_IMM(3)")
    e(f"    R4_S_ADD_CO_U32 {T0}, {T0}, {T1}")
    add64(T2, S_ML, T0)
    e("    R4_S_MOV_B32_LIT S_EXEC_LO, 0xffff")
    e(f"    G1250_GLOBAL_STORE_B64 {V_MLA}, {V_M[b]}, {T2}, 0, M_SCOPE_DEV")
    e("    R4_S_MOV_B32 S_EXEC_LO, R_NEG(1)")
# ------------------------------------------------------------------------------------------------ values of unit S_ROW, all splits
label(".values")  # waves without work in phase 1 come here at once
e("    R4_S_WAIT_KMCNT 0")
for p in range(NP):  # pages past the last one: that one again (their P is 0)
    if p % CP:
        e(f"    R4_S_CMP_LT_U32 {S_CNT}, R_IMM({p})")
        e(f"    G1250_S_CSELECT_B32 {S_PID + p}, {S_PID + p - 1}, {S_PID + p}")
unit_valid()
e(f"    G1250_S_CSELECT_B32 {S_UV}, R_IMM(1), R_IMM(0)")
br("R4_S_CBRANCH_SCC0 .stored")
label(".vload")
e(VA)
e(f"    R4_S_LSHR_B32 {T5}, {S_ROW}, R_IMM({NUR.bit_length() - 1})")
e(f"    R4_S_LSHL_B32 {T5}, {T5}, R_IMM(6)                         ; dims 32 * (unit / {NUR})")
e(f"    R4_S_LSHL_B32 {T0}, {S_KVH}, R_IMM(8)")
e(f"    R4_S_OR_B32 {T5}, {T5}, {T0}")
for p in range(NP):
    if p % CP == 0:
        splits_below_nc(p // CP, ".vdone")
    mode0()
    page_base(T2, S_V, S_PID + p, T5)
    for d in range(2):
        gl(VR(p // 2, d) + 4 * (p % 2), V_VA, T2, d * 32, ("v",), tr=True)
label(".vdone")
L.q = []
e(f"    R4_S_CMP_EQ_U32 {S_RET}, R_IMM(1)")
br("R4_S_CBRANCH_SCC1 .phase2")
label(".stored")
e("    R4_S_WAIT_STORECNT 0")
stamp(5)
arrive()
# ------------------------------------------------------------------------------------------------ phase 2: unit S_ROW
e(f"    R4_S_CMP_EQ_U32 {S_UV}, R_IMM(0)")
br("R4_S_CBRANCH_SCC1 .next")
label(".phase2")
e(VA)
e(f"    R4_S_AND_B32 {T4}, {S_ROW}, R_IMM({NUR - 1})")
if RB == 2:
    e(f"    R4_S_LSHL_B32 {T4}, {T4}, R_IMM(1)                         ; first row block: 2 tokens each")
for r in range(RB):
    mode0()
    e(f"    R4_S_ADD_CO_U32 {T5}, {T4}, R_IMM({r})")
    e(f"    G1250_S_MUL_I32 {T0}, {T5}, S_LIT32, {NS * PS}")
    add64(S_A, S_PB, T0)
    e(f"    G1250_S_MUL_I32 {T0}, {T5}, S_LIT32, {16 * MLS}")
    add64(T2, S_ML, T0)
    for s in range(NS):
        splits_below_nc(s, f".ploaded{r}")
        gl(ML(r, s), V_MLA, T2, 8 * s, ("p",), w=64)
        for g in range(CP // 2):
            for i in range(2):
                gl(PR(r, s * CP // 2 + g) + 4 * i, V_L16, S_A, s * PS + g * 1024 + i * 512, ("p",))
    label(f".ploaded{r}")
L.q = []
e("    R4_S_WAIT_LOADCNT 0")
stamp(7)
# ---- O_k^T = V_k^T . P_k^T
for g in range(CP // 2):
    for s in range(NS):
        splits_below_nc(s, f".o{g}")
        for r in range(RB):
            for d in range(2):
                wmma(OR(r, s, d), VR(s * CP // 2 + g, d), PR(r, s * CP // 2 + g), g > 0)
    label(f".o{g}")
# ---- merge: out = sum w_k O_k / sum w_k l_k, w_k = 2^(m_k - max m)
mode0()
e(VS)
for r in range(RB):
    mx, wt, ls = V_T + 8 * r, V_T + 8 * r + 2, V_T + 8 * r + 4
    v1("R4_V_MOV_B32_E32", mx, ML(r, 0))
    for s in range(1, NS):
        splits_below_nc(s, f".max{r}")
        max_num(mx, ML(r, s), mx)
    label(f".max{r}")
    vs1(ls, "R_IMM(0)")
    for i in range(16):
        vs1(AC(r) + i, "R_IMM(0)")
    for s in range(NS):
        splits_below_nc(s, f".merged{r}")
        v2("R4_V_SUB_F32_E32", wt, ML(r, s), mx)
        v1("R4_V_EXP_F32_E32", wt, wt)
        v2("R4_V_FMAC_F32_E32", ls, ML(r, s) + 1, wt)
        for i in range(0, 16, 2):
            pk_fma_acc(AC(r) + i, OR(r, s, 0) + i, wt)
    label(f".merged{r}")
    v1("R4_V_RCP_F32_E32", ls, ls)
    for i in range(16):
        v2("R4_V_MUL_F32_E32", AC(r) + i, AC(r) + i, ls)
    for i in range(8):
        cvt(AC(r) + i, AC(r) + 2 * i, AC(r) + 2 * i + 1)
mode0()
e(VA)
for r in range(RB):
    e(f"    R4_S_ADD_CO_U32 {T0}, {T4}, R_IMM({r})")
    e(f"    R4_S_LSHL_B32 {T0}, {T0}, R_IMM(1)                         ; first token of the row block")
    e(f"    R4_S_SUB_CO_U32 {T1}, {S_TILEM}, {T0}")
    e(f"    R4_S_CMP_LT_U32 {T0}, {S_TILEM}")
    br("R4_S_CBRANCH_SCC0 .out")
    e(f"    R4_S_ADD_CO_U32 {T0}, {T0}, {S_TOK0}")
    e(f"    R4_S_LSHL_B32 {T0}, {T0}, R_IMM(1)")
    e(f"    R4_S_ADD_CO_U32 {T0}, {T0}, {S_KVH}")
    e(f"    R4_S_LSHL_B32 {T0}, {T0}, R_IMM(11)                        ; (token * 16 + kv head * 8) * 256")
    e(f"    R4_S_LSHR_B32 {T2}, {S_ROW}, R_IMM({NUR.bit_length() - 1})")
    e(f"    R4_S_LSHL_B32 {T2}, {T2}, R_IMM(6)")
    e(f"    R4_S_ADD_CO_U32 {T0}, {T0}, {T2}")
    add64(T2, S_OUT, T0)
    e(f"    R4_S_CMP_EQ_U32 {T1}, R_IMM(1)")
    e("    R4_S_MOV_B32_LIT S_EXEC_LO, 0x00ff00ff                 ; the tile's last row block may hold one token")
    br(f"R4_S_CBRANCH_SCC1 .one{r}")
    e("    R4_S_MOV_B32 S_EXEC_LO, R_NEG(1)")
    label(f".one{r}")
    for d in range(2):
        e(f"    G1250_GLOBAL_STORE_B128 {V_OA}, {AC(r) + 4 * d}, {T2}, {32 * d}")
label(".out")
e("    R4_S_MOV_B32 S_EXEC_LO, R_NEG(1)")
# the last wave goes on with the units of waves that left
label(".next")
e(f"    R4_S_OR_B32 {T0}, {S_TODO}, {S_TODO + 1}")
br("R4_S_CBRANCH_SCC0 .fin")
e(f"    dd 0x{0xBE800900 | (S_ROW << 16) | S_TODO:08x}   ; s_ctz_i32_b64")
e(f"    dd 0x{0xBE801100 | (S_TODO << 16) | S_ROW:08x}   ; s_bitset0_b64")
unit_valid()
br("R4_S_CBRANCH_SCC0 .next")
e(f"    R4_S_MOV_B32 {S_RET}, R_IMM(1)")
br("R4_S_BRANCH .vload")
label(".fin")
if PROF:
    e("    R4_S_WAIT_STORECNT 0")
    stamp(8)
    e(f"    R4_S_LSHL_B32 {T0}, S_TTMP9, R_IMM(6)")
    e(f"    G1250_S_ADD_CO_I32 {T0}, {T0}, S_LIT32, {512 << 10}")
    add64(T2, S_CNTB, T0)
    e(VS)
    for i in range(9):
        vs1(V_T + i, S_STAMP[i])
    vs1(V_T + 9, S_W), vs1(V_T + 10, S_P1), vs1(V_T + 11, S_UV)
    e("    R4_S_MOV_B32 S_EXEC_LO, R_IMM(1)")
    e(VA)
    for i in range(3):
        e(f"    G1250_GLOBAL_STORE_B128 {V_Z}, {V_T + 4 * i}, {T2}, {16 * i}")
e("    R4_S_ENDPGM")
e("    times 4096 dd 0xBF800000   ; prefetch pad")
open(OUT, "w").write("\n".join(out) + "\n")  # noqa: SIM115
print(f"CP {CP} NS {NS} NH 2: {NWV} waves a (tile, kv head), {VG} VGPRs, {PB} bytes of partials each, {NU} units")
