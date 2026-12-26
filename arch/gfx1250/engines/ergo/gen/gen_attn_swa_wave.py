#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""gen_attn_swa_wave.py: k_cb_attn_swa_wNN_ergo, sliding-window attention of large steps in one dispatch, without key splits.

Usage: gen_attn_swa_wave.py <out.asm> <rows a wave: 16 or 32>

Replaces k_cb_attn_bf16kvw_q8_ergo + k_cb_attn_bf16kvw_q16_ergo (and the merge of their splits); the math is theirs: BF16 queries,
keys, values and probabilities, f32 sums, softmax over the window, BF16 output.

Launch: block 32 (one wave), grid n_tiles * 2 * NU workgroups (NU = 128 / rows a wave / 2: 4 or 2), no LDS. Kernarg, 96 bytes
(the layout of gen_attn_swa_fused.py):
  +0x00 u64 out           bf16 [M, 16, 128]
  +0x10 u64 q_rot         f32 [M, 16, 128]
  +0x18 u64 k_pool, +0x20 u64 v_pool     bf16 [pages, 16, 2, 128]
  +0x38 u64 block_table   u32 [reqs, max_pages_req]; only the request's own row is read
  +0x40 u64 tiles         {tok_offset, seq_pos, req_slot, tile_m <= 8} [n_tiles]
  +0x4C u32 max_pages_req
  +0x50 u32 window        1..512

Method: a wave takes 2 NB tokens x 8 heads of one KV head (NB blocks of 16 rows) and every key they see: at most 34 pages of 16
keys. All scores of the window fit in its registers, so the softmax has one maximum and no partial results: S = K Q^T page by
page, softmax, O = V^T P^T page by page. Keys and values are loaded straight into registers, as far ahead as there are free ones.
"""

import sys
from pathlib import Path

from gen_dsp_attn_bf16 import V
from wave_asm import WaveAsm

OUT = Path(sys.argv[1])
NB = int(sys.argv[2]) // 16
TW = 2 * NB  # tokens a wave
NU = 8 // TW  # waves a (tile, kv head)
NP = 34  # key pages: 512 + 3 keys, any alignment
assert NB in (1, 2)

S_OUT, S_Q, S_K, S_V, S_BT, S_TILES, S_MPR, S_WIN = 4, 8, 10, 12, 18, 20, 23, 24
S_KVH, S_U, S_CNT, S_LOPG, S_HIPG, S_ROWB, S_REL = 26, 27, 28, 29, 30, 31, 32
S_XL, S_XH, S_C, S_NEG, S_NINF, S_PAGE1 = 33, 34, 35, 2, 3, 25
S_TOK, S_POS, S_SLOT, S_M = 36, 37, 38, 39
T0, T1, T2, T3, T4, T5 = 40, 41, 42, 43, 44, 45
S_LOWK, S_LOWV = 46, 47
S_BASE = [48 + 2 * i for i in range(10)]  # base addresses of pages, in turn
S_PID = 68  # page ids: 36

V_L, V_R, V_H, V_KA, V_VA, V_OA, V_NINF, V_C = 1, 2, 3, 4, 5, 6, 7, 8
V_QA = [9, 10]
V_LO, V_HI = [11, 12], [13, 14]  # first and last key of the rows of block b, relative to the lane's first key
V_LS, V_NM = [16, 18], [20, 22]  # sum of P, - maximum of block b
V_T = 24  # 24..27
V_MX = [28, 32]  # row maxima, 4 a block
B0, NBLK = 40, 123  # blocks of 8 registers


def blk(i):
    return V(B0 + 8 * i)


class G(WaveAsm):
    nb = 0

    def page(self, base, p, low):
        """address of page p of a pool, + low (< 8192)"""
        d = S_BASE[self.nb % len(S_BASE)]
        self.nb += 1
        self.s(f"R4_S_LSHL_B32 {T0}, {S_PID + p}, R_IMM(13)")
        self.s(f"R4_S_LSHR_B32 {T1}, {S_PID + p}, R_IMM(19)")
        self.s(f"R4_S_OR_B32 {T0}, {T0}, {low}")
        self.s(f"R4_S_ADD_CO_U32 {d}, {base}, {T0}")
        self.s(f"R4_S_ADD_CO_CI_U32 {d + 1}, {base + 1}, {T1}")
        return d


a = G()
s = a.s
VG = B0 + 8 * NBLK
s(
    f"G1250_KERNEL_DESC_FULL 0, 0, 96, 0x{0xE00F0000 | ((VG + 15) // 16 - 1):08x}, 0x00000384, 0x00000010, 0x0408, 0x0000"
)
s("G1250_S_SETREG_IMM32_B32 HWREG(26, 0, 2), 0x2")
s("G1250_S_SETREG_IMM32_B32 HWREG(26, 2, 1), 0x1")
s(f"G1250_S_LOAD_B512 {S_OUT}, 0, 0")
s(f"G1250_S_LOAD_B128 {S_TILES}, 0, 64")
s(f"G1250_S_LOAD_B32 {S_WIN}, 0, 80")
s(f"R4_S_AND_B32 {S_U}, S_TTMP9, R_IMM({NU - 1})")
s(f"G1250_S_BFE_U32 {S_KVH}, S_TTMP9, S_LIT32, 0x{0x10000 | (NU // 2):x}")
s(f"R4_S_LSHR_B32 {T0}, S_TTMP9, R_IMM({NU // 2 + 1})")
s(f"R4_S_LSHL_B32 {T0}, {T0}, R_IMM(4)")
s(f"R4_S_MUL_I32 {S_U}, {S_U}, R_IMM({TW})                     ; first token of the wave in the tile")
s(f"R4_S_LSHL_B32 {S_LOWK}, {S_KVH}, R_IMM(8)")
for r, x in ((S_XL, 0x76543210), (S_XH, 0xFEDCBA98), (S_C, 0x3E0293EE), (S_NEG, 0xF149F2CA), (S_NINF, 0xFF800000)):
    a.smov(r, x)
a.v2("R4_V_AND_B32_E32", V_L, "R_IMM(31)", 0)
a.v2("R4_V_AND_B32_E32", V_R, "R_IMM(15)", V_L)
a.v2("R4_V_LSHRREV_B32_E32", V_H, "R_IMM(4)", V_L)
a.v2("R4_V_LSHLREV_B32_E32", V_KA, "R_IMM(9)", V_R)
a.v3("G1250_V_LSHL_ADD_U32", V_KA, V(V_H), "R_IMM(5)", V(V_KA))  # K: key * 512 + half * 32
a.v2("R4_V_AND_B32_E32", V_T, "R_IMM(7)", V_L)
a.v2("R4_V_LSHRREV_B32_E32", V_T + 1, "R_IMM(3)", V_R)
a.v3("G1250_V_LSHL_ADD_U32", V_VA, V(V_H), "R_IMM(3)", V(V_T))
a.v2("R4_V_LSHLREV_B32_E32", V_VA, "R_IMM(9)", V_VA)
a.v3("G1250_V_LSHL_ADD_U32", V_VA, V(V_T + 1), "R_IMM(4)", V(V_VA))  # V: (lane & 7 + 8 half) * 512 + 16 * bit 3
a.v2("R4_V_LSHLREV_B32_E32", V_OA, "R_IMM(8)", V_T)
a.v3("G1250_V_LSHL_ADD_U32", V_OA, V(V_T + 1), "R_IMM(12)", V(V_OA))
a.v3("G1250_V_LSHL_ADD_U32", V_OA, V(V_H), "R_IMM(4)", V(V_OA))  # output: token * 4096 + head * 256 + half * 16
a.v1("R4_V_MOV_B32_E32", V_C, S_C)
a.v1("R4_V_MOV_B32_E32", V_NINF, S_NINF)
s("R4_S_WAIT_KMCNT 0")
s(f"G1250_S_LOAD_B128 {S_TOK}, {S_TILES}, 0, {T0}")
for b in range(NB):
    for i in range(4):
        a.v1("R4_V_MOV_B32_E32", V_MX[b] + i, S_NEG)
s("R4_S_WAIT_KMCNT 0")
# ---- the wave's tokens and keys
s(f"R4_S_CMP_LT_U32 {S_U}, {S_M}")
a.br("R4_S_CBRANCH_SCC0 .end")
s(f"R4_S_SUB_CO_U32 {S_M}, {S_M}, {S_U}")
s(f"G1250_S_MIN_U32 {S_M}, {S_M}, R_IMM({TW})")
s(f"R4_S_ADD_CO_U32 {S_TOK}, {S_TOK}, {S_U}")
s(f"R4_S_ADD_CO_U32 {S_POS}, {S_POS}, {S_U}")
s(f"R4_S_ADD_CO_U32 {T0}, {S_POS}, R_IMM(1)")
s(f"R4_S_SUB_CO_U32 {T1}, {T0}, {S_WIN}")
s(f"R4_S_CMP_LT_U32 {S_WIN}, {T0}")
s(f"G1250_S_CSELECT_B32 {T1}, {T1}, R_IMM(0)")
s(f"R4_S_LSHR_B32 {S_LOPG}, {T1}, R_IMM(4)                          ; first key page")
s(f"R4_S_ADD_CO_U32 {T2}, {S_POS}, {S_M}")
s(f"R4_S_SUB_CO_U32 {T2}, {T2}, R_IMM(1)")
s(f"R4_S_LSHR_B32 {S_HIPG}, {T2}, R_IMM(4)")
s(f"R4_S_SUB_CO_U32 {S_CNT}, {S_HIPG}, {S_LOPG}                     ; pages - 1")
s(f"R4_S_LSHL_B32 {T3}, {S_LOPG}, R_IMM(4)")
s(
    f"R4_S_SUB_CO_U32 {S_REL}, {S_POS}, {T3}                          ; position of the first token, relative to the first page"
)
s(f"R4_S_LSHR_B32 {S_PAGE1}, {S_REL}, R_IMM(4)                      ; from this page on keys lie after a row")
s(f"R4_S_MUL_I32 {T4}, {S_SLOT}, {S_MPR}")
# page ids. Only entries of the request's row of the table are read: near its end one by one, up to the last page
s(f"R4_S_ADD_CO_U32 {T1}, {S_LOPG}, R_IMM(36)")
s(f"R4_S_CMP_LT_U32 {S_MPR}, {T1}")
a.br("R4_S_CBRANCH_SCC1 .ids_end")
s(f"R4_S_ADD_CO_U32 {T0}, {T4}, {S_LOPG}")
s(f"R4_S_LSHL_B32 {T0}, {T0}, R_IMM(2)")
s(f"G1250_S_LOAD_B512 {S_PID}, {S_BT}, 0, {T0}")
s(f"G1250_S_LOAD_B512 {S_PID + 16}, {S_BT}, 64, {T0}")
s(f"G1250_S_LOAD_B128 {S_PID + 32}, {S_BT}, 128, {T0}")
a.label(".ids")
# ---- queries: row = 16 b + lane & 15 = token * 8 + head
s(f"R4_S_SUB_CO_U32 {T1}, {S_M}, R_IMM(1)")
s(f"R4_S_LSHL_B32 {T5}, {S_KVH}, R_IMM(3)")
for b in range(NB):
    a.v2("R4_V_ADD_NC_U32_E32", V_T + 2, f"R_IMM({2 * b})", V_T + 1)
    a.v2("G1250_V_MIN_U32_E32", V_T + 2, T1, V_T + 2)  # rows past the tile: its last token (unused)
    a.v2("R4_V_ADD_NC_U32_E32", V_T + 2, S_TOK, V_T + 2)
    a.v3("G1250_V_LSHL_ADD_U32", V_T + 2, V(V_T + 2), "R_IMM(4)", V(V_T))
    a.v2("R4_V_ADD_NC_U32_E32", V_T + 2, T5, V_T + 2)
    a.v2("R4_V_LSHLREV_B32_E32", V_QA[b], "R_IMM(9)", V_T + 2)
    a.v3("G1250_V_LSHL_ADD_U32", V_QA[b], V(V_H), "R_IMM(6)", V(V_QA[b]))

# ---- registers: Q as loaded (its second half is free after the conversion), a pool for keys and values, S on top
QF = [list(range(8 * b, 8 * b + 8)) for b in range(NB)]
SB = [[NBLK - NB * NP + NB * p + b for p in range(NP)] for b in range(NB)]
free = list(range(8 * NB, NBLK - NB * NP))  # free blocks, oldest first


def release(blocks):
    free.extend(blocks)


def take(n, age=15):
    """n blocks no recent VALU instruction uses, or None"""
    r = [i for i in free if all(a.nv - 1 - a.last.get(x & 255, -99) >= age for x in range(blk(i), blk(i) + 8))][:n]
    if len(r) < n:
        return None
    for i in r:
        free.remove(i)
    return r


kreg, vreg = {}, {}
nextk, nextv = 0, 0


def feed(age=15, most=99):
    """load the next pages into free registers: all keys, then the values"""
    global nextk, nextv
    n = 0
    while n < most:
        if nextk < NP:
            r = take(4, age)
            if r is None:
                return
            kreg[nextk] = r
            d = a.page(S_K, nextk, S_LOWK)
            for w in range(4):
                for i in range(2):
                    a.load(blk(r[w]) + 4 * i, V_KA, d, w * 64 + 16 * i, ("k", nextk))
            nextk += 1
        elif nextv < NP:
            g = nextv // 2
            if g not in vreg:
                r = take(8, age)
                if r is None:
                    return
                vreg[g] = r
            d = a.page(S_V, nextv, S_LOWK)
            for w in range(8):
                a.load(blk(vreg[g][w]) + 4 * (nextv & 1), V_VA, d, w * 32, ("v", nextv), tr=True)
            nextv += 1
        else:
            return
        n += 1


for b in range(NB):
    for w in range(4):
        for g in range(4):
            a.load(blk(QF[b][2 * w]) + 4 * g, V_QA[b], S_Q, w * 128 + g * 16, ("q", b))
s("R4_S_WAIT_KMCNT 0")
for p in range(1, NP):  # pages past the last one: that one again (their P is 0)
    if p >= 32:
        s(f"R4_S_CMP_LT_U32 {S_CNT}, R_IMM({p})")
        s(f"G1250_S_CSELECT_B32 {S_PID + p}, {S_PID + p - 1}, {S_PID + p}")
s(f"R4_S_CMP_LT_U32 {S_CNT}, R_IMM(31)")
a.br("R4_S_CBRANCH_SCC1 .few")
a.label(".pages_ok")
feed()
QB = [[QF[b][w] for w in range(4)] for b in range(NB)]
for b in range(NB):
    a.need(("q", b))
    q = blk(QF[b][0])
    for i in range(32):
        a.v3("G1250_V_CVT_PK_BF16_F32", q + i, V(q + 2 * i), V(q + 2 * i + 1))
    release(QF[b][4:])


def rowmax(b, p):
    x = blk(SB[b][p])
    for n in range(4):
        a.v3("G1250_V_MAX3_NUM_F32", V_MX[b] + n, V(V_MX[b] + n), V(x + 2 * n), V(x + 2 * n + 1))


# ---- S^T = K . Q^T. The maxima of pages that can hold keys outside a row's window (0, 1, 31..) come after the mask
INNER = range(2, 31)
for p in range(NP):
    a.need(("k", p))
    for w in range(4):
        for b in range(NB):
            a.mul(blk(SB[b][p]), blk(kreg[p][w]), blk(QB[b][w]), w > 0)
    release(kreg[p])
    if p - 1 in INNER:
        for b in range(NB):
            rowmax(b, p - 1)
    feed()
# ---- mask: key 16 p + 8 half + i, valid in [first key of the row, its position]
for b in range(NB):
    a.v2("R4_V_ADD_NC_U32_E32", V_HI[b], f"R_IMM({2 * b})", V_T + 1)
    a.v2("R4_V_ADD_NC_U32_E32", V_LO[b], S_POS, V_HI[b])  # position of the row
    a.v2("R4_V_ADD_NC_U32_E32", V_LO[b], "R_IMM(1)", V_LO[b])
    a.cmp("R4_V_CMP_GT_U32_E32", S_WIN, V_LO[b])
    a.v2("G1250_V_SUBREV_NC_U32_E32", V_LO[b], S_WIN, V_LO[b])
    a.v1("R4_V_MOV_B32_E32", V_T + 2, "R_IMM(0)")
    a.v2("R4_V_CNDMASK_B32_E32", V_LO[b], V(V_LO[b]), V_T + 2)  # its first key
    s(f"R4_S_LSHL_B32 {T0}, {S_LOPG}, R_IMM(4)")
    a.v2("R4_V_LSHLREV_B32_E32", V_T + 2, "R_IMM(3)", V_H)
    a.v2("R4_V_ADD_NC_U32_E32", V_HI[b], S_REL, V_HI[b])
    a.v2("G1250_V_SUB_NC_U32_E32", V_HI[b], V(V_HI[b]), V_T + 2)
    a.v2("R4_V_ADD_NC_U32_E32", V_T + 2, T0, V_T + 2)
    a.v2("G1250_V_SUB_NC_U32_E32", V_LO[b], V(V_LO[b]), V_T + 2)


def mask(b, p, op, lim):
    x = blk(SB[b][p])
    for i in range(8):
        c = 16 * p + i
        if c > 64:
            a.smov(T0, c)
        a.cmp(f"G1250_V_CMP_{op}_I32_E32", f"R_IMM({c})" if c <= 64 else T0, lim)
        a.v2("R4_V_CNDMASK_B32_E32", x + i, V(x + i), V_NINF)


s(f"R4_S_CMP_LT_U32 {S_PAGE1}, R_IMM({INNER[-1] + 1})")
a.br("R4_S_CBRANCH_SCC1 .short")
a.label(".masked")
for b in range(NB):
    for p in (0, 1):
        mask(b, p, "LT", V_LO[b])
        mask(b, p, "GT", V_HI[b])
    for p in range(INNER[-1] + 1, NP):
        mask(b, p, "GT", V_HI[b])
    for p in (0, 1, *range(INNER[-1] + 1, NP)):
        rowmax(b, p)
feed()
# ---- softmax: m = log2-domain maximum, P = 2^(S C - m), l = sum P
for b in range(NB):
    t = V_MX[b]
    for x, y in ((0, 1), (2, 3), (0, 2)):
        a.v2("R4_V_MAX_NUM_F32_E32", t + x, V(t + x), t + y)
    a.v3("G1250_V_PERMLANEX16_B32", t + 1, V(t), S_XL, S_XH)
    a.v2("R4_V_MAX_NUM_F32_E32", t, V(t), t + 1)
    a.v2("R4_V_MUL_F32_E32", V_NM[b], V(t), V_C)
a.smov(T0, 0x80000000)
for b in range(NB):
    a.v2("R4_V_XOR_B32_E32", V_NM[b], T0, V_NM[b])
    for i in range(4):
        a.v1("R4_V_MOV_B32_E32", V_MX[b] + i, "R_IMM(0)")
ob = []
for b in range(NB):
    t = V_MX[b]
    for g in range(NP // 2):
        x = [blk(SB[b][2 * g]), blk(SB[b][2 * g + 1])]
        for y in x:
            for i in range(0, 8, 2):
                r = V(y + i)
                a.bank(r, V(V_C), r, V(V_NM[b]))
                a.valu(
                    f"dd 0x{0xCC1F0000 | (r & 255):08x}, 0x{0x10000000 | (256 + V_C) | ((256 + (r & 255)) << 9) | ((256 + V_NM[b]) << 18):08x}"
                    "   ; v_pk_fma_f32 r, C, r, -m",
                    [r, r + 1],
                    [V_C, V_NM[b], r, r + 1],
                )
        for y in x:
            for i in range(8):
                a.v1("R4_V_EXP_F32_E32", y + i, V(y + i))
        for y in x:
            for i in range(0, 8, 2):
                a.pk("G1250_V_PK_ADD_F32", t + (i & 2), V(t + (i & 2)), V(y + i))
        for i in range(8):
            y = x[i >> 2] + 2 * (i & 3)
            a.v3("G1250_V_CVT_PK_BF16_F32", x[0] + i, V(y), V(y + 1))
        if len(ob) < 8 * NB:  # the odd blocks of S: O first, then values
            ob.append(SB[b][2 * g + 1])
        else:
            release([SB[b][2 * g + 1]])
        feed(most=1)
    a.pk("G1250_V_PK_ADD_F32", t, V(t), V(t + 2))
    a.v2("R4_V_ADD_F32_E32", t, V(t), t + 1)
    a.v3("G1250_V_PERMLANEX16_B32", t + 1, V(t), S_XL, S_XH)
    a.v2("R4_V_ADD_F32_E32", V_LS[b], V(t), t + 1)
    a.v1("R4_V_RCP_F32_E32", V_LS[b], V(V_LS[b]))
# ---- O^T = V^T . P^T
ob = [ob[8 * b : 8 * b + 8] for b in range(NB)]
for g in range(NP // 2):
    while nextv < 2 * g + 2:  # a pool this small: wait for registers
        n = nextv
        feed(0, 1)
        assert nextv > n
    a.need(("v", 2 * g + 1))
    for w in range(8):
        for b in range(NB):
            a.mul(blk(ob[b][w]), blk(vreg[g][w]), blk(SB[b][2 * g]), g > 0)
    release(vreg[g])
    release([SB[b][2 * g] for b in range(NB)])
    feed()
# ---- out = bf16(O / l)
for b in range(NB):
    for w in range(8):
        x = blk(ob[b][w])
        for i in range(0, 8, 2):
            a.pk("G1250_V_PK_MUL_F32", x + i, V(V_LS[b]), V(x + i), bc0=True)
for b in range(NB):
    for w in range(8):
        x = blk(ob[b][w])
        for i in range(4):
            a.v3("G1250_V_CVT_PK_BF16_F32", x + i, V(x + 2 * i), V(x + 2 * i + 1))
for b in range(NB):
    s(f"R4_S_CMP_LT_U32 R_IMM({2 * b}), {S_M}")
    a.br("R4_S_CBRANCH_SCC0 .end")
    s(f"R4_S_CMP_EQ_U32 {S_M}, R_IMM({2 * b + 1})")
    s("G1250_S_CSELECT_B32 S_EXEC_LO, S_LIT32, R_NEG(1), 0x00ff00ff       ; the last block may hold one token")
    s(f"R4_S_ADD_CO_U32 {T0}, {S_TOK}, R_IMM({2 * b})")
    s(f"R4_S_LSHL_B32 {T0}, {T0}, R_IMM(1)")
    s(f"R4_S_ADD_CO_U32 {T0}, {T0}, {S_KVH}")
    s(f"R4_S_LSHL_B32 {T0}, {T0}, R_IMM(11)                         ; (token * 16 + kv head * 8) * 256")
    a.add64(S_BASE[b], S_OUT, T0)
    for w in range(8):
        a.g_store(V_OA, blk(ob[b][w]), S_BASE[b], 32 * w)
a.label(".end")
s("R4_S_ENDPGM")
# ---- contexts that do not fill the window (out of line: rare)
a.label(".short")
for b in range(NB):
    for i in range(4):
        a.v1("R4_V_MOV_B32_E32", V_MX[b] + i, S_NEG)
    for p in INNER:
        mask(b, p, "GT", V_HI[b])
        rowmax(b, p)
a.br("R4_S_BRANCH .masked")
a.label(".few")
for p in range(1, 32):
    s(f"R4_S_CMP_LT_U32 {S_CNT}, R_IMM({p})")
    s(f"G1250_S_CSELECT_B32 {S_PID + p}, {S_PID + p - 1}, {S_PID + p}")
for p in (32, 33):
    s(f"R4_S_MOV_B32 {S_PID + p}, {S_PID + p - 1}")
a.br("R4_S_BRANCH .pages_ok")
a.label(".ids_end")
for p in range(NP):
    s(f"R4_S_ADD_CO_U32 {T0}, {S_LOPG}, R_IMM({p})")
    s(f"G1250_S_MIN_U32 {T0}, {T0}, {S_HIPG}")
    s(f"R4_S_ADD_CO_U32 {T0}, {T0}, {T4}")
    s(f"R4_S_LSHL_B32 {T0}, {T0}, R_IMM(2)")
    s(f"G1250_S_LOAD_B32 {S_PID + p}, {S_BT}, 0, {T0}")
a.br("R4_S_BRANCH .ids")
s("times 4096 dd 0xBF800000            ; instruction prefetch reads past s_endpgm")
a.write(
    OUT,
    f"""; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; k_cb_attn_swa_w{16 * NB}_ergo.asm: sliding-window attention of a large step, {16 * NB} rows and the whole window a wave.
; Generated: python3 gen/gen_attn_swa_wave.py <this file> {16 * NB} (contract and method: see there).
bits 64
%include "gfx1250_ext.inc"
""",
)
