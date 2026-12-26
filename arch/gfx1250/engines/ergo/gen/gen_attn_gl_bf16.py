#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""gen_attn_gl_bf16.py: global-layer attention of decode / verify tiles (1 .. 8 rows, long contexts), BF16 compute, FP8 KV:

k_cb_attn_gl_bf16_ergo   one 32-lane wave a workgroup owns the 64 query rows (8 tokens x 8 heads) of one (tile, kv head) and a
                         run of 32-key units (2 pages) of its context. No barriers.
k_cb_attn_gl_merge_ergo  adds up the partial results of the splits and writes the BF16 output rows.

Same math as k_cb_attn_bf16_q8_ergo + k_cb_gqa_splitkv_merge_bf16_ergo, up to float rounding order:
  S = bf16(q) . bf16(K) * ks * log2(e) / sqrt(128);  p = 2^(S - m);  l = sum p;  O = bf16(p * vs) . bf16(V)
with (m, l, O) of a split in F32; the merge weighs the splits by 2^(m - max m) and divides by l. m is any reference near the
row's maximum: it is set by the first unit and moved only when a later score is more than 32 above it.

Keys: K and V of a page (16 tokens x 128 B, 256 B apart) come by TDM into a ring of NST units in LDS, the 64 scales of a unit by
one async load. Page ids: 8 units at the start, then one unit a pass, a pass ahead.

Attention map, 16 B a workgroup:
  +0 u32 first row of the tile | rows << 16 | kv head << 20;  +4 u32 block table row;  +8 u32 first unit | units << 16;
  +12 u32 position of the tile's first row
Merge map, 16 B a (tile, kv head): +0 as above, +4 u32 its first workgroup, +8 u32 its workgroups, +12 u32 0

Usage: gen_attn_gl_bf16.py <out_dir>
"""

import os
import sys
from pathlib import Path

from gen_dsp_attn_bf16 import Asm, V, desc, tail

ABL = set(os.environ.get("ABL", "").split(","))  # timing ablations only (wrong results)
NST = int(os.environ.get("NST", "8"))  # units in flight
ROWB = 144  # LDS bytes of a 128 B row
PART = 32 * ROWB  # K or V of a unit
SCO = 2 * PART  # its scales: ks[32], vs[32]
STG = SCO + 256
LDS = NST * STG
TDM_DW0 = 0x07100000  # pad 16 B after every 128
C_ATT = 0x3E0293EE  # log2(e) / sqrt(128)
assert 2 <= NST <= 8


class A2(Asm):
    """Asm + waits for loads into VGPRs that a recent VALU instruction still reads or writes, FP8 conversion, LDS queue"""

    def __init__(self):
        super().__init__()
        self.touch = {}
        self.dq = []

    def valu(self, line, dst, src, ab=None, c=()):
        dst, src = list(dst), list(src)
        super().valu(line, dst, src, ab, c)
        for r in (*dst, *src):
            self.touch[r] = self.nv - 1

    def dst_wait(self, regs):
        ages = [self.nv - self.touch[r] - 1 for r in regs if r in self.touch]
        ages = [k for k in ages if k < 14]
        if ages:
            k = min(ages)
            self.s(f"G1250_S_WAIT_ALU 0x{0x0F9F | (k << 12):04x}")
            self.touch = {r: n for r, n in self.touch.items() if self.nv - n - 1 < k}
            self.wr = {r: n for r, n in self.wr.items() if self.nv - n - 1 < k}

    def ds(self, tag, vd, va, off, tr8=False):
        n = 2 if tr8 else 4
        vd, va = V(vd), V(va)
        self.bank(vd, va)
        self._mem([va], "ds")
        self.dst_wait(range(vd, vd + n))
        self.s(f"G1250_ENC_VDS 0x{0xFD if tr8 else 0xFF:x}, {vd & 255}, {va & 255}, 0, 0, {off & 255}, {off >> 8}")
        self.dq.append(tag)

    def need(self, tag):
        """all LDS loads with this tag have landed"""
        if tag in self.dq:
            i = len(self.dq) - 1 - self.dq[::-1].index(tag)
            self.s(f"R4_S_WAIT_DSCNT {len(self.dq) - i - 1}")
            self.dq = self.dq[i + 1 :]

    def g_load(self, vd, va, sb, off, n=4):
        self.dst_wait(range(vd, vd + n))
        super().g_load(vd, va, sb, off, n)

    def cvt8(self, vd, vs, sc):
        if "nocvt" in ABL:
            return
        vd, vs = V(vd), V(vs)
        self.bank(vd, vs)
        self.valu(f"G1250_V_CVT_SCALE_PK8_BF16_FP8 {vd & 255}, {self.f(vs)}, {sc}", range(vd, vd + 4), [vs, vs + 1])

    def wmma0(self, vd, va, vb, vc=None):
        """vc None: start from 0"""
        if "nowmma" in ABL:
            return
        if vc is not None:
            return self.wmma(vd, va, vb, vc)
        vd, va, vb = V(vd), V(va), V(vb)
        self.bank(vd, va, vb)
        self.valu(
            f"G1250_V_WMMA_F32_16X16X32_BF16_M {vd & 255}, {self.f(va)}, {self.f(vb)}, R_IMM(0), P_OPSEL_HI(3)",
            self.rng(vd, 8),
            [*self.rng(va, 8), *self.rng(vb, 8)],
            ab=[*self.rng(va, 8), *self.rng(vb, 8)],
        )

    def fma2(self, vd, a, b, c):
        """pair vd = a * b + c.lo"""
        vd = V(vd)
        self.bank(vd, a, b, c)
        self.valu(
            f"GL_V_PK_FMA_F32 {vd & 255}, {self.f(a)}, {self.f(b)}, {self.f(c)}, P_OPSEL_HI(3)",
            self.rng(vd, 2),
            [*self.rng(a, 2), *self.rng(b, 2), *self.rng(c, 1)],
        )


# ====================================================================================================== attention
def gen_attn():
    a = A2()
    s = a.s
    NB = 4  # blocks of 16 query rows
    # ---- VGPRs. bank 0: Q, fragments, scratch; bank 1: S and the softmax; bank 2: O
    L, C, H, H8, VST = 1, 2, 3, 4, 5  # lane, row in a block, half, 8 * half, 16 * lane
    T = 6  # 6..15 scratch
    Q_ = [16 + 32 * b for b in range(NB)]  # bf16 Q of block b: 4 k-groups x 8
    FR = [144 + 4 * i for i in range(6)]  # FP8 fragments
    BF = [168 + 8 * i for i in range(4)]  # BF16 fragments
    KS, VS = 200, 216  # scales of a unit: 2 pages x 8
    KO, VO, SO, KA, VA, SA = 232, 233, 234, 235, 236, 237  # LDS offsets of a lane, and with the stage added
    AD, AO, AB, AT = 238, 239, 240, 242  # async scale load: LDS address, its offset, base (64 bits), address (64 bits)
    CAT, NINF = 244, 245
    S_ = [256 + 16 * b for b in range(NB)]  # S^T of a unit (2 pages x 8), then P in the first 8
    LA = [320 + 8 * b for b in range(NB)]  # l, 8 partial sums of 2 keys a lane half
    MR = [352 + b for b in range(NB)]  # m
    NM = [356 + 2 * b for b in range(NB)]  # -m (even: a packed operand)
    HI = [364 + b for b in range(NB)]  # last key a row sees
    TM = [368 + 4 * b for b in range(NB)]
    O_ = [528 + 64 * b for b in range(NB)]  # O^T: 8 d-blocks x 8 (512..527 stay free, see gen_dsp_attn_bf16.py)
    VGPRS = 784
    # ---- SGPRs
    TG = 2
    OP, ML, QP, KP, VP, KSP, VSP, BT, MAP = 4, 6, 8, 10, 12, 14, 16, 18, 20
    MPR = 22
    REC = 24  # map entry
    TOK0, TILEM, KVH, U0, NIT, IT, R, STB = 28, 29, 30, 31, 32, 33, 34, 35
    KB, VB = 36, 38
    D0, D1 = 40, 44
    T0, T1, T2, T3, T4, T5 = 52, 53, 54, 55, 56, 57  # noqa: F841
    LASTPG, POS0, E8 = 58, 27, 59
    X0, X1, C32 = 62, 63, 64
    CM = [66, 67, 68, 69]
    BTR, NXT, IDS = 70, 76, 80  # block table row, ids of the next unit, ids of the first 8 units
    KTM = 72  # lanes of a unit's second page
    STN = 73  # stage of the next unit

    desc(a, LDS, 80, VGPRS, 96)
    s(f"R4_S_MOV_B32 {TG}, S_TTMP9")
    s(f"G1250_S_LOAD_B512 {OP}, 0, 0")
    s(f"R4_S_LOAD_B128 {MAP}, 0, 64")
    a.smov(X0, 0x76543210)
    a.smov(X1, 0xFEDCBA98)
    a.smov(C32, 0x42000000)
    a.smov(E8, 0x7F7F7F7F)
    a.smov(KTM, 0xFF00FF00)
    s(f"R4_S_LSHL_B32 {T0}, {TG}, R_IMM(4)")
    a.smov(T1, 0)
    s("R4_S_WAIT_KMCNT 0")
    s(f"G1250_S_ADD_NC_U64 {T0}, {MAP}, {T0}")
    s(f"R4_S_LOAD_B128 {REC}, {T0}, 0")
    # lane constants
    a.v2("R4_V_AND_B32_E32", L, "R_IMM(31)", 0)
    a.v2("R4_V_AND_B32_E32", C, "R_IMM(15)", L)
    a.v2("R4_V_LSHRREV_B32_E32", H, "R_IMM(4)", L)
    a.v2("R4_V_LSHLREV_B32_E32", H8, "R_IMM(3)", H)
    a.v2("R4_V_LSHLREV_B32_E32", VST, "R_IMM(4)", L)
    a.smov(T4, ROWB)
    # K: row c, byte 16 half
    a.v3("R4_V_MUL_LO_U32", KO, V(C), T4)
    a.v2("R4_V_LSHLREV_B32_E32", T, "R_IMM(4)", H)
    a.v2("R4_V_ADD_NC_U32_E32", KO, V(KO), T)
    # V (ds_load_tr8_b64): row (l & 3) + 4 bit3 + 8 half, byte 8 bit2
    a.v2("R4_V_AND_B32_E32", T, "R_IMM(3)", L)
    a.v2("R4_V_LSHRREV_B32_E32", T + 1, "R_IMM(1)", L)
    a.v2("R4_V_AND_B32_E32", T + 1, "R_IMM(4)", T + 1)
    a.v2("R4_V_OR_B32_E32", T, V(T), T + 1)
    a.v2("R4_V_ADD_NC_U32_E32", T, V(T), H8)
    a.v3("R4_V_MUL_LO_U32", VO, V(T), T4)
    a.v2("R4_V_AND_B32_E32", T, "R_IMM(4)", L)
    a.v2("R4_V_LSHLREV_B32_E32", T, "R_IMM(1)", T)
    a.v2("R4_V_ADD_NC_U32_E32", VO, V(VO), T)
    a.smov(T4, PART)
    a.v2("R4_V_ADD_NC_U32_E32", VO, T4, VO)
    # scales as the softmax wants them: 32 half
    a.v2("R4_V_LSHLREV_B32_E32", SO, "R_IMM(5)", H)
    a.smov(T4, SCO)
    a.v2("R4_V_ADD_NC_U32_E32", SO, T4, SO)
    # scales as they are loaded: lane = val:1 | page of the unit:1 | pair:3
    a.v2("R4_V_LSHLREV_B32_E32", AO, "R_IMM(3)", L)
    a.v2("R4_V_ADD_NC_U32_E32", AO, T4, AO)
    a.v2("R4_V_AND_B32_E32", T, "R_IMM(7)", L)
    a.v2("R4_V_LSHLREV_B32_E32", T, "R_IMM(3)", T)
    a.v1("R4_V_MOV_B32_E32", T + 1, "R_IMM(0)")
    a.v1("R4_V_MOV_B32_E32", AT + 1, "R_IMM(0)")
    a.smov(T4, C_ATT)
    a.v1("R4_V_MOV_B32_E32", CAT, T4)
    a.smov(D0, 1)
    for i, x in enumerate([TDM_DW0, 256 << 16, 16 << 16, 128 << 16, 16, 256, 0, 0]):
        a.smov(D1 + i, x)
    s("R4_S_WAIT_KMCNT 0")
    a.smov(T1, 0)  # (was the high half of the map entry's address)
    s(f"G1250_S_AND_B32 {TOK0}, {REC}, S_LIT32, 0xFFFF")
    s(f"G1250_S_BFE_U32 {TILEM}, {REC}, S_LIT32, 0x40010")
    s(f"G1250_S_BFE_U32 {KVH}, {REC}, S_LIT32, 0x10014")
    s(f"G1250_S_AND_B32 {U0}, {REC + 2}, S_LIT32, 0xFFFF")
    s(f"R4_S_LSHR_B32 {NIT}, {REC + 2}, R_IMM(16)")
    s(f"R4_S_ADD_CO_U32 {LASTPG}, {POS0}, {TILEM}")
    s(f"R4_S_SUB_CO_U32 {LASTPG}, {LASTPG}, R_IMM(1)")
    s(f"R4_S_LSHR_B32 {LASTPG}, {LASTPG}, R_IMM(4)")
    s(f"R4_S_MUL_I32 {T0}, {REC + 1}, {MPR}")
    s(f"R4_S_LSHL_B32 {T0}, {T0}, R_IMM(2)")
    s(f"G1250_S_ADD_NC_U64 {BTR}, {BT}, {T0}")  # block table row of the request (T1 = 0)
    s(f"R4_S_LSHL_B32 {T0}, {U0}, R_IMM(3)")
    s(f"G1250_S_ADD_NC_U64 {T2}, {BTR}, {T0}")
    s(f"G1250_S_LOAD_B512 {IDS}, {T2}, 0")
    # bases of the kv head
    s(f"R4_S_LSHL_B32 {T0}, {KVH}, R_IMM(6)")
    s(f"G1250_S_ADD_NC_U64 {KSP}, {KSP}, {T0}")
    s(f"G1250_S_ADD_NC_U64 {VSP}, {VSP}, {T0}")
    s(f"R4_S_LSHL_B32 {T0}, {KVH}, R_IMM(7)")
    s(f"G1250_S_ADD_NC_U64 {KB}, {KP}, {T0}")
    s(f"G1250_S_ADD_NC_U64 {VB}, {VP}, {T0}")
    a.smov(T0, 0x80000000)
    s(f"R4_S_OR_B32 {KB + 1}, {KB + 1}, {T0}")
    s(f"R4_S_OR_B32 {VB + 1}, {VB + 1}, {T0}")
    a.smov("S_EXEC_LO", 0xFFFF)
    a.v1("R4_V_MOV_B32_E32", AB, KSP)
    a.v1("R4_V_MOV_B32_E32", AB + 1, KSP + 1)
    a.smov("S_EXEC_LO", 0xFFFF0000)
    a.v1("R4_V_MOV_B32_E32", AB, VSP)
    a.v1("R4_V_MOV_B32_E32", AB + 1, VSP + 1)
    s("R4_S_MOV_B32 S_EXEC_LO, R_NEG(1)")
    a.v2("G1250_V_ADD_NC_U64_E32", AB, V(AB), T)
    a.wr[AB + 1] = a.nv - 1
    # scratch 6..13: token and head of the lane's rows
    a.v2("R4_V_LSHRREV_B32_E32", T + 2, "R_IMM(3)", C)
    a.v2("R4_V_AND_B32_E32", T + 3, "R_IMM(7)", C)
    a.v2("R4_V_LSHLREV_B32_E32", T + 3, "R_IMM(9)", T + 3)
    a.v2("R4_V_LSHLREV_B32_E32", T + 4, "R_IMM(6)", H)
    a.v2("R4_V_ADD_NC_U32_E32", T + 3, V(T + 3), T + 4)
    s(f"R4_S_SUB_CO_U32 {T2}, {TILEM}, R_IMM(1)")
    QA = [T + 4 + b for b in range(NB)]
    for b in range(NB):
        a.v2("R4_V_ADD_NC_U32_E32", QA[b], f"R_IMM({2 * b})", T + 2)
        a.v2("G1250_V_MIN_U32_E32", QA[b], T2, QA[b])  # rows past the tile repeat its last one
        a.v2("R4_V_ADD_NC_U32_E32", HI[b], POS0, QA[b])
        a.v2("R4_V_LSHLREV_B32_E32", QA[b], "R_IMM(13)", QA[b])
        a.v2("R4_V_ADD_NC_U32_E32", QA[b], V(QA[b]), T + 3)
    a.smov(IT, 0)
    a.smov(STB, 0)

    def fetch(ids, t_add, AD=AD, AT=AT):
        """request K, V and scales of unit IT + t_add (page ids in ids, ids + 1) into stage STB. AD, AT: the async load's address
        registers; a write to them before the load is translated hangs the wave (see tools/gluon2plasm/xcnt_fix.py)"""
        if "noload" in ABL:
            return
        if t_add == NST:
            s("G1250_S_WAIT_XCNT 0")  # the load of a pass ago
        # the last unit may have one page: read it twice (its keys are masked)
        s(f"R4_S_ADD_CO_U32 {T0}, {U0}, {IT}")
        if t_add:
            a.sadd(T0, T0, t_add)
        s(f"R4_S_LSHL_B32 {T0}, {T0}, R_IMM(1)")
        s(f"R4_S_CMP_LT_U32 {T0}, {LASTPG}")
        s(f"G1250_S_CSELECT_B32 {ids + 1}, {ids + 1}, {ids}")
        for val in range(2):
            for kt in range(2):
                s(f"R4_S_LSHL_B32 {T0}, {ids + kt}, R_IMM(12)")
                s(f"R4_S_LSHR_B32 {T1}, {ids + kt}, R_IMM(20)")
                s(f"G1250_S_ADD_NC_U64 {D0 + 2}, {VB if val else KB}, {T0}")
                a.sadd(D0 + 1, STB, val * PART + kt * 16 * ROWB)
                s(f"G1250_TENSOR_LOAD_TO_LDS {D0}, {D1}")
        a.v1("R4_V_MOV_B32_E32", AT, ids)
        a.v3("G1250_V_CNDMASK_B32_E64", AT, V(AT), ids + 1, KTM)
        a.v2("R4_V_LSHLREV_B32_E32", AT, "R_IMM(7)", AT)
        a.v1("R4_V_MOV_B32_E32", AT + 1, "R_IMM(0)")
        a.v2("G1250_V_ADD_NC_U64_E32", AT, V(AT), AB)
        a.wr[AT + 1] = a.nv - 1
        a.v2("R4_V_ADD_NC_U32_E32", AD, STB, AO)
        a.bank0()
        a._mem([AD, AT, AT + 1], "async")
        s(f"G1250_ENC_VGLOBAL 0x61, {AD}, {AT}, 0, S_NULL, 0, 0")

    s("R4_S_WAIT_KMCNT 0")
    # the first units
    for q in range(NST):
        if q:
            s(f"R4_S_CMP_LT_U32 R_IMM({q}), {NIT}")
            a.br("R4_S_CBRANCH_SCC0 .pro_done")
            a.smov(STB, q * STG)
        fetch(IDS + 2 * q, q, KS + 4 * q + 2, KS + 4 * q)  # (KS, VS: not in use yet)
    a.label(".pro_done")
    a.smov(STB, 0)
    a.smov(T1, 0)

    def next_ids(t_add):
        """ids of unit IT + t_add (or of the last one) -> NXT"""
        s(f"R4_S_ADD_CO_U32 {T0}, {U0}, {IT}")
        a.sadd(T0, T0, t_add)
        s(f"R4_S_LSHR_B32 {T2}, {LASTPG}, R_IMM(1)")
        s(f"G1250_S_MIN_U32 {T0}, {T0}, {T2}")
        s(f"R4_S_LSHL_B32 {T0}, {T0}, R_IMM(3)")
        a.smov(T1, 0)
        s(f"G1250_S_ADD_NC_U64 {T2}, {BTR}, {T0}")
        s(f"R4_S_LOAD_B64 {NXT}, {T2}, 0")

    next_ids(NST)
    # Q rows, staged as F32 in O's registers: dims 32 w + 16 half + 4 g + 0..3 in register 16 w + 4 g ..
    s(f"R4_S_LSHL_B32 {T0}, {TOK0}, R_IMM(13)")
    s(f"R4_S_LSHL_B32 {T2}, {KVH}, R_IMM(12)")
    s(f"R4_S_ADD_CO_U32 {T0}, {T0}, {T2}")
    s(f"G1250_S_ADD_NC_U64 {QP}, {QP}, {T0}")
    nl = 0
    for b in range(NB):
        for w in range(4):
            for g in range(4):
                if nl == 60:
                    s("R4_S_WAIT_LOADCNT 40")
                a.g_load(O_[b] + 16 * w + 4 * g, QA[b], QP, 128 * w + 16 * g)
                nl += 1
    for b in range(NB):
        for r in range(0, 8, 2):
            a.v1("G1250_V_MOV_B64_E32", LA[b] + r, "R_IMM(0)", 2)
        a.v1("R4_V_MOV_B32_E32", MR[b], "R_IMM(0)")
        a.v1("R4_V_MOV_B32_E32", NM[b], "R_IMM(0)")
    a.smov(T2, 0xFF800000)
    a.v1("R4_V_MOV_B32_E32", NINF, T2)
    a.wait0("load")
    for b in range(NB):
        for i in range(32):
            a.v3("G1250_V_CVT_PK_BF16_F32", Q_[b] + i, V(O_[b] + 2 * i), V(O_[b] + 2 * i + 1))
    for b in range(NB):
        for i in range(0, 64, 2):
            a.v1("G1250_V_MOV_B64_E32", O_[b] + i, "R_IMM(0)", 2)

    # ---- the loop. Pass IT: S of unit IT + 1, with the softmax of unit IT between its WMMAs, then O of unit IT. Two copies of
    # the pass take turns with the two S buffers; each has a variant for the last unit, without the next S.
    NF, NB_ = 6, 4  # rings of fragments: FP8, BF16
    AH = 4  # fragments loaded ahead

    def landed(first, extra):
        """wait until unit IT + first has landed; extra: units after unit IT (register), at least first"""
        if "noload" in ABL:
            return
        n = NST - 1 - first
        s(f"G1250_S_WAIT_TENSORCNT {4 * n}")
        s(f"G1250_S_WAIT_ASYNCCNT {n}")
        tag = f".in{len(a.out)}"
        for r in range(n - 1, -1, -1):
            s(f"R4_S_CMP_LT_U32 R_IMM({r + first}), {extra}")
            a.br(f"R4_S_CBRANCH_SCC1 {tag}")
            s(f"G1250_S_WAIT_TENSORCNT {4 * r}")
            s(f"G1250_S_WAIT_ASYNCCNT {r}")
        a.label(tag)

    def k_frag(f, S):
        w, kt = f >> 1, f & 1
        return (
            ("k", f),
            lambda r: a.ds(("k", f), r, KA, kt * 16 * ROWB + 32 * w),
            [
                lambda r, b=b: a.wmma0(S[b] + 8 * kt, r, Q_[b] + 8 * w, None if w == 0 else S[b] + 8 * kt)
                for b in range(NB)
            ],
        )

    def v_frag(dt, S):
        def load(r):
            for n in range(2):
                a.ds(("v", dt), r + 2 * n, VA, n * 16 * ROWB + 16 * dt, tr8=True)

        return (("v", dt), load, [lambda r, b=b: a.wmma0(O_[b] + 8 * dt, r, S[b], O_[b] + 8 * dt) for b in range(NB)])

    def scales():
        for tag, off in (("ks", 0), ("vs", 128)):
            for i in range(4):
                a.ds(tag, (KS if tag == "ks" else VS) + 4 * i, SA, off + 64 * (i >> 1) + 16 * (i & 1))

    class Feed:
        """fragments in order: LDS -> FR -> BF -> their WMMAs, with other VALU work spread between the WMMAs"""

        def __init__(self, frags):
            self.f, self.n = frags, 0
            for i in range(min(AH, len(frags))):
                self.load(i)

        def load(self, i):
            self.f[i][1](FR[i % NF])

        def run(self, count, ops=()):
            ops, slots, done = list(ops), max(count, 1) * NB, 0
            for c in range(count):
                i = self.n
                a.need(self.f[i][0])
                a.cvt8(BF[i % NB_], FR[i % NF], E8)
                a.cvt8(BF[i % NB_] + 4, FR[i % NF] + 2, E8)
                if i + AH < len(self.f):
                    self.load(i + AH)
                for u in self.f[i][2]:
                    u(BF[i % NB_])
                    done += 1
                    while ops and len(ops) > (slots - done) * self.share:
                        ops.pop(0)()
                self.n += 1
            for o in ops:
                o()

        share = 0

    def run(fd, count, ops):
        fd.share = -(-len(ops) // max(count * NB, 1))
        fd.run(count, ops)

    SB = [S_, [r + 128 for r in S_]]  # 256 .. 319, 384 .. 447

    def vals(*fs, S):
        return [lambda f=f, b=b: f(S[b], TM[b], b) for f in fs for b in range(NB)]

    def one_pass(par, last):
        S, SN = SB[par], SB[par ^ 1]
        tag = f"{par}{'l' if last else ''}"
        a.dq = ["ks"] * 4 + ["vs"] * 4
        fd = Feed(([] if last else [k_frag(f, SN) for f in range(8)]) + [v_frag(d, S) for d in range(8)])
        # S * ks' - m
        ops = [lambda i=i: a.pk("G1250_V_PK_MUL_F32", KS + i, V(CAT), V(KS + i), bc0=True) for i in range(0, 16, 2)]
        for i in range(0, 16, 2):
            ops += vals(lambda S, t, b, i=i: a.fma2(S + i, V(S + i), V(KS + i), V(NM[b])), S=S)
        a.need("ks")
        run(fd, 0 if last else 1, ops)
        # mask: units that reach past the tile's first row
        s(f"R4_S_ADD_CO_U32 {T0}, {U0}, {IT}")
        s(f"R4_S_LSHL_B32 {T0}, {T0}, R_IMM(5)")
        a.sadd(T2, T0, 31)
        s(f"R4_S_CMP_LT_U32 {POS0}, {T2}")
        a.br(f"R4_S_CBRANCH_SCC0 .no_mask{tag}")
        a.v2("R4_V_ADD_NC_U32_E32", T, T0, H8)
        for i in range(16):
            a.v2("R4_V_ADD_NC_U32_E32", T + 1, f"R_IMM({(i >> 3) * 16 + (i & 7)})", T)
            for b in range(NB):
                a.cmp("R4_V_CMP_GT_U32_E32", V(T + 1), HI[b])
                a.v2("R4_V_CNDMASK_B32_E32", S[b] + i, V(S[b] + i), NINF)
        a.label(f".no_mask{tag}")
        m3 = "G1250_V_MAX3_NUM_F32"
        ops = vals(
            lambda S, t, b: a.v3(m3, t, V(S), V(S + 1), V(S + 2)),
            lambda S, t, b: a.v3(m3, t + 1, V(S + 3), V(S + 4), V(S + 5)),
            lambda S, t, b: a.v3(m3, t + 2, V(S + 6), V(S + 7), V(S + 8)),
            lambda S, t, b: a.v3(m3, t + 3, V(S + 9), V(S + 10), V(S + 11)),
            lambda S, t, b: a.v3(m3, t, V(t), V(S + 12), V(S + 13)),
            lambda S, t, b: a.v3(m3, t + 1, V(t + 1), V(S + 14), V(S + 15)),
            lambda S, t, b: a.v3(m3, t, V(t), V(t + 1), V(t + 2)),
            lambda S, t, b: a.v2("R4_V_MAX_NUM_F32_E32", t, V(t), t + 3),
            lambda S, t, b: a.cmp64("G1250_V_CMP_GT_F32_E64", CM[b], V(t), C32),
            S=S,
        )
        run(fd, 0 if last else 2, ops)
        s(f"R4_S_CMP_EQ_U32 {IT}, R_IMM(0)")
        a.br(f"R4_S_CBRANCH_SCC1 .shift{tag}")
        s(f"R4_S_OR_B32 {T0}, {CM[0]}, {CM[1]}")
        s(f"R4_S_OR_B32 {T1}, {CM[2]}, {CM[3]}")
        s(f"R4_S_OR_B32 {T0}, {T0}, {T1}")
        s(f"R4_S_CMP_EQ_U32 {T0}, R_IMM(0)")
        a.br(f"R4_S_CBRANCH_SCC1 .m_ok{tag}")
        # first unit, or rare: a score more than 32 above m. m rises to it in those rows; l and O follow
        a.label(f".shift{tag}")
        for o in vals(
            lambda S, t, b: a.v3("G1250_V_PERMLANEX16_B32", t + 1, V(t), X0, X1),
            lambda S, t, b: a.v2("R4_V_MAX_NUM_F32_E32", t, V(t), t + 1),
            S=S,
        ):
            o()
        a.smov(T2, 0xF149F2CA)  # -1e30: a split none of whose keys the row sees
        a.smov(T3, 0x3F000000)  # l and O (terms up to 2^32) take the step in two halves: 2^-step may underflow
        for b in range(NB):
            t = TM[b]
            a.cmp64("G1250_V_CMP_GT_F32_E64", CM[b], V(t), C32)
            a.v2("R4_V_MAX_NUM_F32_E32", t, T2, t)
            s(f"R4_S_CMP_EQ_U32 {IT}, R_IMM(0)")
            s(f"G1250_S_CSELECT_B32 {CM[b]}, R_NEG(1), {CM[b]}")
            a.v3("G1250_V_CNDMASK_B32_E64", t + 2, "R_IMM(0)", V(t), CM[b])
            a.v2("R4_V_SUB_F32_E32", t + 3, "R_IMM(0)", t + 2)
            a.v2("R4_V_MUL_F32_E32", t, T3, t + 3)
            a.v1("R4_V_EXP_F32_E32", t, V(t))
        s(f"R4_S_CMP_EQ_U32 {IT}, R_IMM(0)")
        a.br(f"R4_S_CBRANCH_SCC1 .m_set{tag}")
        for b in range(NB):
            t = TM[b]
            for _ in range(2):
                for i in range(0, 8, 2):
                    a.pk("G1250_V_PK_MUL_F32", LA[b] + i, V(t), V(LA[b] + i), bc0=True)
                for i in range(0, 64, 2):
                    a.pk("G1250_V_PK_MUL_F32", O_[b] + i, V(t), V(O_[b] + i), bc0=True)
        a.label(f".m_set{tag}")
        for b in range(NB):
            t = TM[b]
            a.v2("R4_V_ADD_F32_E32", MR[b], V(MR[b]), t + 2)
            for i in range(0, 16, 2):
                a.pk("G1250_V_PK_ADD_F32", S[b] + i, V(S[b] + i), V(t + 2), bc1=True, neg1=True)
            a.v2("R4_V_SUB_F32_E32", NM[b], "R_IMM(0)", MR[b])
        a.label(f".m_ok{tag}")
        # p, l, bf16(p * vs)
        ops = []
        if "nosm" not in ABL:
            for i in range(16):
                ops += vals(lambda S, t, b, i=i: a.v1("R4_V_EXP_F32_E32", S + i, V(S + i)), S=S)
            for i in range(0, 16, 2):
                ops += vals(
                    lambda S, t, b, i=i: a.pk("G1250_V_PK_ADD_F32", LA[b] + (i & 7), V(LA[b] + (i & 7)), V(S + i)), S=S
                )
            for i in range(0, 16, 2):
                ops += vals(lambda S, t, b, i=i: a.pk("G1250_V_PK_MUL_F32", S + i, V(S + i), V(VS + i)), S=S)
            for i in range(8):
                ops += vals(
                    lambda S, t, b, i=i: a.v3("G1250_V_CVT_PK_BF16_F32", S + i, V(S + 2 * i), V(S + 2 * i + 1)), S=S
                )
        a.need("vs")
        run(fd, 0 if last else 5, ops)
        # O; the next unit's scales are loaded behind the last V fragment
        run(fd, 4, [])
        if not last:
            scales()
        run(fd, 4, [])

    s(f"R4_S_SUB_CO_U32 {R}, {NIT}, R_IMM(1)")  # units after this one
    landed(0, R)
    s("G1250_S_WAIT_XCNT 0")  # KS and VS held the addresses of the first loads
    a.v2("R4_V_ADD_NC_U32_E32", KA, STB, KO)
    a.v2("R4_V_ADD_NC_U32_E32", SA, STB, SO)
    fd = Feed([k_frag(f, SB[0]) for f in range(8)])
    run(fd, 4, [])
    scales()
    run(fd, 4, [])
    for par in range(2):
        a.label(f".pass{par}")
        a.v2("R4_V_ADD_NC_U32_E32", VA, STB, VO)
        s(f"R4_S_CMP_EQ_U32 {R}, R_IMM(0)")
        a.br(f"R4_S_CBRANCH_SCC1 .last{par}")
        landed(1, R)
        a.sadd(STN, STB, STG)
        s(f"G1250_S_CMP_EQ_U32 {STN}, S_LIT32, {NST * STG}")
        s(f"G1250_S_CSELECT_B32 {STN}, R_IMM(0), {STN}")
        a.v2("R4_V_ADD_NC_U32_E32", KA, STN, KO)
        a.v2("R4_V_ADD_NC_U32_E32", SA, STN, SO)
        one_pass(par, False)
        # the stage is free: unit IT + NST
        s(f"R4_S_CMP_LT_U32 R_IMM({NST - 1}), {R}")
        a.br(f"R4_S_CBRANCH_SCC0 .no_fetch{par}")
        s("R4_S_WAIT_KMCNT 0")
        fetch(NXT, NST)
        next_ids(NST + 1)
        a.label(f".no_fetch{par}")
        s(f"R4_S_MOV_B32 {STB}, {STN}")
        s(f"R4_S_ADD_CO_U32 {IT}, {IT}, R_IMM(1)")
        s(f"R4_S_SUB_CO_U32 {R}, {R}, R_IMM(1)")
        if par:
            a.br("R4_S_BRANCH .pass0")
    a.label(".last0")
    one_pass(0, True)
    a.br("R4_S_BRANCH .out")
    a.label(".last1")
    one_pass(1, True)
    a.label(".out")

    # ---- partial: O as it lies in the registers, [4 row blocks, 8 d-blocks, 2, 32 lanes, 4] F32, and (m, l) [4, 16 rows, 2]
    s("R4_S_WAIT_KMCNT 0")
    s(f"R4_S_LSHL_B32 {T0}, {TG}, R_IMM(15)")
    a.smov(T1, 0)
    s(f"G1250_S_ADD_NC_U64 {OP}, {OP}, {T0}")
    s(f"R4_S_LSHL_B32 {T0}, {TG}, R_IMM(9)")
    s(f"G1250_S_ADD_NC_U64 {ML}, {ML}, {T0}")
    for b in range(NB):
        if b == NB - 1:
            s("R4_S_WAIT_STORECNT 40")  # 68 stores in all, the counter ends at 63
        for i in range(16):
            a.g_store(VST, O_[b] + 4 * i, OP, b * 8192 + 512 * i)
    for i in (4, 2):  # l = sum of the 8 registers and both halves
        for b in range(NB):
            for r in range(0, i, 2):
                a.pk("G1250_V_PK_ADD_F32", LA[b] + r, V(LA[b] + r), V(LA[b] + r + i))
    for b in range(NB):
        a.v2("R4_V_ADD_F32_E32", LA[b], V(LA[b]), LA[b] + 1)
    for b in range(NB):
        a.v3("G1250_V_PERMLANEX16_B32", LA[b] + 1, V(LA[b]), X0, X1)
    for b in range(NB):
        a.v2("R4_V_ADD_F32_E32", TM[b] + 1, V(LA[b]), LA[b] + 1)
        a.v1("R4_V_MOV_B32_E32", TM[b], V(MR[b]))
    a.v2("R4_V_LSHLREV_B32_E32", T, "R_IMM(3)", C)
    a.smov("S_EXEC_LO", 0xFFFF)
    for b in range(NB):
        a.g_store(T, TM[b], ML, b * 128, 2)
    a.wait0("store")
    a.bank0()
    tail(a)
    return a


# ========================================================================================================== merge
CH = 20  # splits a wave loads at once: 60 loads (the load counter ends at 63)
NWMAX = 16  # most waves a workgroup


def gen_merge():
    a = A2()
    s = a.s
    L, C, H, VO16, VM8 = 1, 2, 3, 4, 5
    T = 6  # 6..15 scratch
    MB = [16 + 2 * q for q in range(CH)]  # (m, l) of a split
    OB = [56 + 8 * q for q in range(CH)]  # its O slice
    ACC, M, LL = 216, 224, 225
    VGPRS = 240
    TG, OUT, OP, ML, MAP, NW = 2, 4, 6, 8, 10, 13
    REC = 16
    SL, RB, DT, KVH, N, FIRST, W, J, CNT, TOK0, TILEM = 20, 21, 22, 24, 25, 26, 27, 28, 29, 38, 39
    OS, MS = 30, 32
    T0, T1, T2, T3 = 34, 35, 36, 37
    WLDS = 1280  # LDS bytes a wave: O slice (2 x 512), (m, l) 256
    desc(a, NWMAX * WLDS, 48, VGPRS, 40)
    s(f"R4_S_MOV_B32 {TG}, S_TTMP9")
    s(f"R4_S_LOAD_B256 {OUT}, 0, 0")
    s(f"R4_S_LOAD_B64 {NW - 1}, 0, 32")
    s(f"G1250_S_BFE_U32 {W}, S_TTMP(8), S_LIT32, 0x50019")
    # workgroup = (tile, kv head), row block, d-block
    s(f"R4_S_AND_B32 {SL}, {TG}, R_IMM(31)")
    s(f"R4_S_LSHR_B32 {RB}, {SL}, R_IMM(3)")
    s(f"R4_S_AND_B32 {DT}, {SL}, R_IMM(7)")
    s(f"R4_S_LSHR_B32 {T0}, {TG}, R_IMM(5)")
    s(f"R4_S_LSHL_B32 {T0}, {T0}, R_IMM(4)")
    a.smov(T1, 0)
    a.v2("R4_V_AND_B32_E32", L, "R_IMM(31)", 0)
    a.v2("R4_V_AND_B32_E32", C, "R_IMM(15)", L)
    a.v2("R4_V_LSHRREV_B32_E32", H, "R_IMM(4)", L)
    a.v2("R4_V_LSHLREV_B32_E32", VO16, "R_IMM(4)", L)
    a.v2("R4_V_LSHLREV_B32_E32", VM8, "R_IMM(3)", C)
    s("R4_S_WAIT_KMCNT 0")
    s(f"G1250_S_ADD_NC_U64 {T0}, {MAP}, {T0}")
    s(f"R4_S_LOAD_B128 {REC}, {T0}, 0")
    s(f"G1250_S_MAX_U32 {NW}, {NW}, R_IMM(1)")  # 0 would never leave the loop below
    s(f"R4_S_LSHL_B32 {OS}, {NW}, R_IMM(15)")
    a.smov(OS + 1, 0)
    s(f"R4_S_LSHL_B32 {MS}, {NW}, R_IMM(9)")
    a.smov(MS + 1, 0)
    a.smov(T2, 0xF149F2CA)  # -1e30
    a.v1("R4_V_MOV_B32_E32", M, T2)
    a.v1("R4_V_MOV_B32_E32", LL, "R_IMM(0)")
    for i in range(8):
        a.v1("R4_V_MOV_B32_E32", ACC + i, "R_IMM(0)")
    s("R4_S_WAIT_KMCNT 0")
    s(f"G1250_S_BFE_U32 {TILEM}, {REC}, S_LIT32, 0x40010")
    s(f"R4_S_LSHL_B32 {T0}, {RB}, R_IMM(1)")
    s(f"R4_S_CMP_LT_U32 {T0}, {TILEM}")
    a.br("R4_S_CBRANCH_SCC1 .rows")
    s("R4_S_ENDPGM")  # no rows in this block
    a.label(".rows")
    s(f"G1250_S_AND_B32 {TOK0}, {REC}, S_LIT32, 0xFFFF")
    s(f"G1250_S_BFE_U32 {KVH}, {REC}, S_LIT32, 0x10014")
    s(f"R4_S_MOV_B32 {FIRST}, {REC + 1}")
    s(f"R4_S_MOV_B32 {N}, {REC + 2}")
    s(f"R4_S_ADD_CO_U32 {T2}, {FIRST}, {W}")
    s(f"R4_S_LSHL_B32 {T0}, {T2}, R_IMM(15)")
    s(f"R4_S_LSHL_B32 {T3}, {SL}, R_IMM(10)")
    s(f"R4_S_ADD_CO_U32 {T0}, {T0}, {T3}")
    a.smov(T1, 0)
    s(f"G1250_S_ADD_NC_U64 {OP}, {OP}, {T0}")
    s(f"R4_S_LSHL_B32 {T0}, {T2}, R_IMM(9)")
    s(f"R4_S_LSHL_B32 {T3}, {RB}, R_IMM(7)")
    s(f"R4_S_ADD_CO_U32 {T0}, {T0}, {T3}")
    s(f"G1250_S_ADD_NC_U64 {ML}, {ML}, {T0}")
    s(f"R4_S_MOV_B32 {J}, {W}")

    def add_up(tag):
        """CNT splits in MB / OB into (M, LL, ACC)"""
        mn, al = T, T + 2
        a.v1("R4_V_MOV_B32_E32", mn, V(M))
        for q in range(CH):
            if q:
                s(f"R4_S_CMP_LT_U32 R_IMM({q}), {CNT}")
                a.br(f"R4_S_CBRANCH_SCC0 .max_{tag}")
            a.v2("R4_V_MAX_NUM_F32_E32", mn, V(mn), MB[q])
        a.label(f".max_{tag}")
        a.v2("R4_V_SUB_F32_E32", al, V(M), mn)
        a.v2("R4_V_MUL_F32_E32", al, T3, al)  # weights in two halves, as in the attention kernel
        a.v1("R4_V_EXP_F32_E32", al, V(al))
        for _ in range(2):
            a.v2("R4_V_MUL_F32_E32", LL, V(LL), al)
            for i in range(0, 8, 2):
                a.pk("G1250_V_PK_MUL_F32", ACC + i, V(al), V(ACC + i), bc0=True)
        a.v1("R4_V_MOV_B32_E32", M, V(mn))
        for q in range(CH):
            if q:
                s(f"R4_S_CMP_LT_U32 R_IMM({q}), {CNT}")
                a.br(f"R4_S_CBRANCH_SCC0 .sum_{tag}")
            w = T + 4 + 2 * (q & 1)
            a.v2("R4_V_SUB_F32_E32", w, V(MB[q]), M)
            a.v2("R4_V_MUL_F32_E32", w, T3, w)
            a.v1("R4_V_EXP_F32_E32", w, V(w))
            a.v2("R4_V_MUL_F32_E32", MB[q] + 1, V(w), MB[q] + 1)
            for i in range(0, 8, 2):
                a.pk("G1250_V_PK_MUL_F32", OB[q] + i, V(w), V(OB[q] + i), bc0=True)
            a.v2("R4_V_FMAC_F32_E32", LL, V(w), MB[q] + 1)
            for i in range(0, 8, 2):
                a.pk("GL_V_PK_FMA_F32", ACC + i, V(w), V(OB[q] + i), V(ACC + i), bc0=True)
        a.label(f".sum_{tag}")

    # splits W, W + NW, ..: CH at a time
    a.smov(T3, 0x3F000000)
    s("G1250_S_WAIT_ALU 0x0f9f")
    a.label(".chunk")
    a.smov(CNT, 0)
    for q in range(CH):
        s(f"R4_S_CMP_LT_U32 {J}, {N}")
        a.br("R4_S_CBRANCH_SCC0 .ml_out")
        a.g_load(MB[q], VM8, ML, 0, 2)
        s(f"G1250_S_ADD_NC_U64 {ML}, {ML}, {MS}")
        s(f"R4_S_ADD_CO_U32 {J}, {J}, {NW}")
        s(f"R4_S_ADD_CO_U32 {CNT}, {CNT}, R_IMM(1)")
    a.label(".ml_out")
    for q in range(CH):
        s(f"R4_S_CMP_LT_U32 R_IMM({q}), {CNT}")
        a.br("R4_S_CBRANCH_SCC0 .o_out")
        a.g_load(OB[q], VO16, OP, 0)
        a.g_load(OB[q] + 4, VO16, OP, 512)
        s(f"G1250_S_ADD_NC_U64 {OP}, {OP}, {OS}")
    a.label(".o_out")
    a.wait0("load")
    s(f"R4_S_CMP_EQ_U32 {CNT}, R_IMM(0)")
    a.br("R4_S_CBRANCH_SCC1 .wave_done")
    add_up("m")
    s(f"R4_S_CMP_LT_U32 {J}, {N}")
    a.br("R4_S_CBRANCH_SCC1 .chunk")
    a.label(".wave_done")
    s(f"R4_S_CMP_EQ_U32 {NW}, R_IMM(1)")
    a.br("R4_S_CBRANCH_SCC1 .final")
    # the waves of a workgroup meet in LDS; wave 0 adds them up
    s(f"G1250_S_MUL_I32 {T0}, {W}, S_LIT32, {WLDS}")
    a.v2("R4_V_ADD_NC_U32_E32", T, T0, VO16)
    a.v2("R4_V_LSHLREV_B32_E32", T + 1, "R_IMM(3)", L)
    a.v2("R4_V_ADD_NC_U32_E32", T + 1, T0, T + 1)
    a.ds_store(T, ACC, 0)
    a.ds_store(T, ACC + 4, 512)
    a.ds_store(T + 1, M, 1024, 2)
    a.wait0("ds")
    s("G1250_S_BARRIER_SIGNAL R_NEG(1)")
    s("G1250_S_BARRIER_WAIT 0xffff")
    s(f"R4_S_CMP_EQ_U32 {W}, R_IMM(0)")
    a.br("R4_S_CBRANCH_SCC1 .gather")
    s("R4_S_ENDPGM")
    a.label(".gather")
    s(f"R4_S_SUB_CO_U32 {CNT}, {NW}, R_IMM(1)")
    a.v2("R4_V_LSHLREV_B32_E32", T + 1, "R_IMM(3)", L)
    s("G1250_S_WAIT_ALU 0x0f9f")
    for q in range(NWMAX - 1):
        if q:
            s(f"R4_S_CMP_LT_U32 R_IMM({q}), {CNT}")
            a.br("R4_S_CBRANCH_SCC0 .lds_out")
        a.ds_load(MB[q], T + 1, (q + 1) * WLDS + 1024, 2)
        a.ds_load(OB[q], VO16, (q + 1) * WLDS)
        a.ds_load(OB[q] + 4, VO16, (q + 1) * WLDS + 512)
    a.label(".lds_out")
    a.wait0("ds")
    add_up("w")
    a.label(".final")
    # O / l -> bf16 [row, kv head * 8 + head, 16 dt + 8 half + 0..7]
    a.v1("R4_V_RCP_F32_E32", T, V(LL))
    for i in range(0, 8, 2):
        a.pk("G1250_V_PK_MUL_F32", ACC + i, V(T), V(ACC + i), bc0=True)
    for i in range(4):
        a.v3("G1250_V_CVT_PK_BF16_F32", OB[0] + i, V(ACC + 2 * i), V(ACC + 2 * i + 1))
    a.v2("R4_V_LSHRREV_B32_E32", T + 2, "R_IMM(3)", C)
    a.v2("R4_V_LSHLREV_B32_E32", T, "R_IMM(12)", T + 2)
    a.v2("R4_V_AND_B32_E32", T + 1, "R_IMM(7)", C)
    a.v2("R4_V_LSHLREV_B32_E32", T + 1, "R_IMM(8)", T + 1)
    a.v2("R4_V_ADD_NC_U32_E32", T, V(T), T + 1)
    a.v2("R4_V_LSHLREV_B32_E32", T + 1, "R_IMM(4)", H)
    a.v2("R4_V_ADD_NC_U32_E32", T, V(T), T + 1)
    s(f"R4_S_LSHL_B32 {T0}, {TOK0}, R_IMM(12)")
    s(f"R4_S_LSHL_B32 {T2}, {RB}, R_IMM(13)")
    s(f"R4_S_ADD_CO_U32 {T0}, {T0}, {T2}")
    s(f"R4_S_LSHL_B32 {T2}, {KVH}, R_IMM(11)")
    s(f"R4_S_ADD_CO_U32 {T0}, {T0}, {T2}")
    s(f"R4_S_LSHL_B32 {T2}, {DT}, R_IMM(5)")
    s(f"R4_S_ADD_CO_U32 {T0}, {T0}, {T2}")
    a.smov(T1, 0)
    s(f"G1250_S_ADD_NC_U64 {OUT}, {OUT}, {T0}")
    # rows of the block that the tile has
    s(f"R4_S_LSHL_B32 {T2}, {RB}, R_IMM(1)")
    s(f"R4_S_SUB_CO_U32 {T2}, {TILEM}, {T2}")
    a.cmp("R4_V_CMP_GT_U32_E32", T2, T + 2)
    s("R4_S_MOV_B32 S_EXEC_LO, S_VCC_LO")
    a.g_store(T, OB[0], OUT, 0)
    a.wait0("store")
    tail(a)
    return a


HEAD = """; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; {name}.asm: generated by arch/gfx1250/engines/ergo/gen/gen_attn_gl_bf16.py; regenerate, do not edit.
{doc}
bits 64
%include "gfx1250_ext.inc"
%macro GL_V_PK_FMA_F32 5              ; vdst, src0, src1, src2, mods
    G1250_ENC_VOP3P 0x1f, %1, %2, %3, %4, %5, 0
%endmacro
"""
DOC_ATTN = """; Global-layer attention of decode / verify tiles, one wave a workgroup (see the generator for math, maps and layouts).
; Kernarg (80 B): +0x00 O partials f32 [workgroups, 32 KB], +0x08 (m, l) partials [workgroups, 512 B], +0x10 Q f32 [rows, 16, 128],
;   +0x18 K, +0x20 V pools fp8 [page][16][2][128], +0x28 K, +0x30 V scales f32 [page][2][16], +0x38 block table u32 [reqs][pages],
;   +0x40 attention map, +0x48 u32 pages a request in the block table
; Launch: block 32, one workgroup a map entry, LDS and VGPRs from the descriptor."""
DOC_MERGE = """; Merge of the partials of k_cb_attn_gl_bf16_ergo into bf16 [rows, 16, 128].
; Kernarg (48 B): +0x00 out, +0x08 O partials, +0x10 (m, l) partials, +0x18 merge map, +0x24 u32 waves a workgroup NW (1 .. 16;
;   best when every (tile, kv head) has at most 20 NW splits)
; Launch: block 32 NW, 32 workgroups a (tile, kv head)."""

if __name__ == "__main__":
    out_dir = Path(sys.argv[1])
    for name, gen, doc in (
        ("k_cb_attn_gl_bf16_ergo", gen_attn, DOC_ATTN),
        ("k_cb_attn_gl_merge_ergo", gen_merge, DOC_MERGE),
    ):
        gen().write(out_dir / f"{name}.asm", HEAD.format(name=name, doc=doc))
