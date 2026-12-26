#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""gen_dsp_attn_bf16.py: attention of the DSpark drafter over its per-request context rings (gfx1250, BF16), two kernels:

k_dsp_attn_bf16        one 32-lane wave a workgroup. A wave owns all 64 query rows (8 block rows x 8 heads) of one
                       (request, kv head) and a run of 32-key tiles of the ring. No barriers, no shared LDS.
k_dsp_attn_merge_bf16  adds up the partial results of the splits and writes the BF16 output rows.

Same math as k_dsp_gqa_splitkv + k_cb_df_gqa_splitkv_merge_fp8, up to float rounding order:
  Q_bf16 = bf16(q * log2(e) / sqrt(128));  S = Q_bf16 . K_bf16 (BF16 WMMA, F32 sums);  p = bf16(2^(S - m));  O = p . V_bf16;
  every split keeps (m, l = sum p, O) in F32; the merge weighs the splits by 2^(m - max m) and divides by l.
l adds the rounded p (a WMMA with an all-ones operand), the same numbers that weigh V, so the weights sum to 1 exactly.
m is any reference near the row's maximum: it is set by the first tile and moved only when a later score is more than 32 above
it (2^32 is far inside the BF16 / F32 range), so O is almost never rescaled.

Keys of a tile come from the ring (K and V rows of 256 B, 512 B apart) by TDM into a 4-stage LDS ring, up to 4 tiles ahead. Tiles
are aligned to 32 absolute positions, so none crosses the ring's end. Keys outside the split's range are masked: score -inf,
V row 0. The live block rows (K_blk / V_blk, causal inside the block) are a split of their own.

Work map, 32 B a request (built by the host, dsp_build_map in dspark_runner.asm):
  +0 u32 first workgroup of the request (0xFFFFFFFF past the last request; 32 or 64 entries are read)
  +4 u32 splits a kv head in the donor's ring | splits in its own ring << 16
  +8 u32 own slot | donor slot << 8
  +12 u32 first key (absolute position), +16 u32 first key read from its own ring, +20 u32 end
A request has 2 * n workgroups, n = donor splits + own splits + 1 (the block): kv head 0 first. A split is TILES tiles.

Usage: gen_dsp_attn_bf16.py <out_dir>
"""

import sys
from pathlib import Path

TN = 32  # keys a tile
ROWB = 272  # LDS bytes of a 256 B row (16 B of padding)
PART = TN * ROWB  # K or V of a tile
STG = 2 * PART
NST = 4  # stages = tiles in flight
LDS = NST * STG  # 69,632: four workgroups a CU
TDM_DW0 = 0x07500000  # pad 16 B after every 256 B


class V(int):
    """a VGPR operand (absolute number, 256 a bank)"""


class Asm:
    """NASM text with the gfx1250 bookkeeping: VGPR banks, VALU -> memory waits, memory -> VALU waits, WMMA nops."""

    def __init__(self):
        self.out = []
        self.mode = 0
        self.slot = 0  # VALU slots, v_nop included
        self.nv = 0  # VALU instructions
        self.wr = {}  # VGPR -> number of the VALU instruction that wrote it last
        self.ac = {}  # VGPR -> number of the VALU instruction that read or wrote it last
        self.rd = {}  # VGPR read by a memory op that may still be reading -> its counter
        self.wm = []  # recent WMMAs: (slot, D, A | B | C)

    def e(self, s=""):
        self.out.append(s)

    def s(self, line):
        self.e("    " + line)

    # ---- banks
    def bank(self, dst=None, s0=None, s1=None, s2=None):
        mask = val = 0
        for sh, r in ((0, s0), (2, s1), (4, s2), (6, dst)):
            if isinstance(r, V):
                mask |= 3 << sh
                val |= (r >> 8) << sh
        if (self.mode & mask) != val:
            new = (self.mode & ~mask) | val
            self.s(f"G1250_S_SET_VGPR_MSB 0x{(self.mode << 8) | new:x}")
            self.mode = new

    def bank0(self):
        if self.mode:
            self.s(f"G1250_S_SET_VGPR_MSB 0x{self.mode << 8:x}")
            self.mode = 0

    def drain(self):
        """no WMMA hazard survives a label or a branch"""
        if self.wm:
            n = max(5 - (self.slot - sl - 1) for sl, _, _ in self.wm)
            for _ in range(n):
                self.s("R4_V_NOP")
                self.slot += 1
        self.wm = []

    def label(self, name):
        self.drain()
        self.bank0()
        self.e(f"{name}:")

    def br(self, ins):
        self.drain()
        self.bank0()
        self.s(ins)

    # ---- VALU
    def valu(self, line, dst, src, ab=None, c=()):
        dst, src = set(dst), set(src)
        need = 0
        for sl, d0, r0 in self.wm:
            age = self.slot - sl - 1
            if ab is not None:
                lim = 5 if d0 & set(ab) else 0
            else:
                lim = 4 if (d0 & (src | dst)) or (r0 & dst) else 0
            need = max(need, lim - age)
        for _ in range(need):
            self.s("R4_V_NOP")
            self.slot += 1
        if any(r in self.rd for r in dst):
            self.s("G1250_S_WAIT_ALU 0xff83")
            self.rd = {}
        self.s(line)
        if ab is not None:
            self.wm.append((self.slot, dst, src))
        self.slot += 1
        self.wm = [w for w in self.wm if self.slot - w[0] - 1 < 5]
        for r in dst:
            self.wr[r] = self.nv
        for r in src | dst:
            self.ac[r] = self.nv
        self.nv += 1

    @staticmethod
    def f(x):
        return f"R_VSRC({x & 255})" if isinstance(x, V) else str(x)

    @staticmethod
    def rng(x, n=1):
        return range(x, x + n) if isinstance(x, V) else ()

    def v1(self, mn, vd, a, n=1):
        vd = V(vd)
        self.bank(vd, a)
        self.valu(f"{mn} {vd & 255}, {self.f(a)}", self.rng(vd, n), self.rng(a, n))

    def v2(self, mn, vd, a, b):
        vd, b = V(vd), V(b)
        self.bank(vd, a, b)
        self.valu(f"{mn} {vd & 255}, {self.f(a)}, {b & 255}", [vd], [*self.rng(a), b])

    def v3(self, mn, vd, a, b, c=None, mods=0, w=1):
        """VOP3 / VOP3P; w = VGPRs an operand"""
        vd = V(vd)
        self.bank(vd, a, b, c)
        tail = "" if c is None and not mods else f", {self.f(c) if c is not None else 'R_IMM(0)'}, {mods}"
        self.valu(
            f"{mn} {vd & 255}, {self.f(a)}, {self.f(b)}{tail}",
            self.rng(vd, w),
            [*self.rng(a, w), *self.rng(b, w), *self.rng(c, w)],
        )

    def cmp(self, mn, a, b):
        b = V(b)
        self.bank(None, a, b)
        self.valu(f"{mn} {self.f(a)}, {b & 255}", [], [*self.rng(a), b])

    def cmp64(self, mn, sd, a, b):
        self.bank(None, a, b)
        self.valu(f"{mn} {sd}, {self.f(a)}, {self.f(b)}", [], [*self.rng(a), *self.rng(b)])

    def rlane(self, sd, v, lane):
        v = V(v)
        self.bank(None, v)
        self.valu(f"G1250_V_READLANE_B32 {sd}, {self.f(v)}, {lane}", [], [v])

    def pk(self, mn, vd, a, b, c=None, bc0=False, bc1=False, neg1=False):
        """packed F32 on VGPR pairs; bc0 / bc1: that operand's low register serves both"""
        m = f"P_OPSEL_HI({7 & ~(1 if bc0 else 0) & ~(2 if bc1 else 0)})"
        if neg1:
            m += " | P_NEG_LO(2) | P_NEG_HI(2)"
        vd = V(vd)
        self.bank(vd, a, b, c)
        src = [*self.rng(a, 1 if bc0 else 2), *self.rng(b, 1 if bc1 else 2), *self.rng(c, 2)]
        self.valu(
            f"{mn} {vd & 255}, {self.f(a)}, {self.f(b)}, {self.f(c) if c is not None else 'R_IMM(0)'}, {m}",
            self.rng(vd, 2),
            src,
        )

    def wmma(self, vd, va, vb, vc):
        vd, va, vb, vc = V(vd), V(va), V(vb), V(vc)
        self.bank(vd, va, vb, vc)
        self.valu(
            f"G1250_V_WMMA_F32_16X16X32_BF16 {vd & 255}, {va & 255}, {vb & 255}, {vc & 255}",
            self.rng(vd, 8),
            [*self.rng(va, 8), *self.rng(vb, 8), *self.rng(vc, 8)],
            ab=[*self.rng(va, 8), *self.rng(vb, 8)],
        )

    # ---- memory
    def _mem(self, src, kind, dst=()):
        """dst: VGPRs a load fills; a queued VALU instruction may still have to read or write them"""
        ages = [self.nv - self.wr[r] - 1 for r in src if r in self.wr]
        ages += [self.nv - self.ac[r] - 1 for r in dst if r in self.ac]
        ages = [k for k in ages if k <= 15]
        if ages:
            k = min(*ages, 14)  # 15 = no wait
            self.s(f"G1250_S_WAIT_ALU 0x{0x0F9F | (k << 12):04x}")
            self.wr = {r: n for r, n in self.wr.items() if self.nv - n - 1 < k}
            self.ac = {r: n for r, n in self.ac.items() if self.nv - n - 1 < k}
        for r in src:
            self.rd[r] = kind

    def ds_load(self, vd, va, off, n=4, tr=False):
        vd, va = V(vd), V(va)
        self.bank(vd, va)
        self._mem([va], "ds", range(vd, vd + n))
        op = {(4, False): 0xFF, (4, True): 0xFC, (2, False): 0x76}[(n, tr)]
        self.s(f"G1250_ENC_VDS 0x{op:x}, {vd & 255}, {va & 255}, 0, 0, {off & 255}, {off >> 8}")

    def ds_store(self, va, vs, off, n=4):
        va, vs = V(va), V(vs)
        self.bank(None, va, vs)
        self._mem([va, *range(vs, vs + n)], "ds")
        self.s(f"G1250_ENC_VDS 0x{ {4: 0xDF, 2: 0x4D}[n]:x}, 0, {va & 255}, {vs & 255}, 0, {off & 255}, {off >> 8}")

    def g_load(self, vd, va, sb, off, n=4):
        vd, va = V(vd), V(va)
        self.bank(vd, va)
        self._mem([va], "load", range(vd, vd + n))
        self.s(f"G1250_GLOBAL_LOAD_B{32 * n} {vd & 255}, {va & 255}, {sb}, {off}")

    def g_store(self, va, vs, sb, off, n=4):
        va, vs = V(va), V(vs)
        self.bank(None, va, vs)
        self._mem([va, *range(vs, vs + n)], "store")
        self.s(f"G1250_GLOBAL_STORE_B{32 * n} {va & 255}, {vs & 255}, {sb}, {off}")

    def wait0(self, what):
        self.s({"load": "R4_S_WAIT_LOADCNT 0", "ds": "R4_S_WAIT_DSCNT 0", "store": "R4_S_WAIT_STORECNT 0"}[what])
        self.rd = {r: k for r, k in self.rd.items() if k != what}

    # ---- scalar helpers
    def lit(self, x):
        return (f"R_IMM({x})", "") if 0 <= x <= 64 else ("S_LIT32", f", {x}")

    def sadd(self, d, a, x):
        o, l = self.lit(x)
        self.s(f"G1250_S_ADD_CO_I32 {d}, {a}, {o}{l}")

    def smov(self, d, x):
        self.s(f"R4_S_MOV_B32 {d}, R_IMM({x})" if 0 <= x <= 64 else f"R4_S_MOV_B32_LIT {d}, 0x{x:x}")

    def write(self, path, head):
        path.write_text(head + "\n".join(self.out) + "\n")


HEAD = """; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; {name}.asm: generated by arch/gfx1250/engines/ergo/gen/gen_dsp_attn_bf16.py; regenerate, do not edit.
{doc}
bits 64
%include "gfx1250_ext.inc"
%macro DSP_V_PK_FMA_F32 5              ; vdst, src0, src1, src2, mods
    G1250_ENC_VOP3P 0x1f, %1, %2, %3, %4, %5, 0
%endmacro
"""


def desc(a, lds, karg, vgprs, code_lines):
    a.s(
        f"G1250_KERNEL_DESC_FULL {lds}, 0, {karg}, 0x{0xC00F0000 | ((vgprs + 15) // 16 - 1):08x}, 0x00000384, "
        f"0x{min(code_lines, 255) << 4:08x}, 0x0408, 0x0000"
    )
    a.s("G1250_S_SETREG_IMM32_B32 HWREG(26, 0, 2), 0x2")
    a.s("G1250_S_SETREG_IMM32_B32 HWREG(26, 2, 1), 0x1")


def tail(a):
    a.s("R4_S_ENDPGM")
    a.s("times 4096 dd 0xBF800000            ; instruction prefetch reads past s_endpgm")


# ====================================================================================================== attention
def gen_attn():
    a = Asm()
    s = a.s
    # ---- VGPRs. bank 0: Q and scratch; bank 1: everything of the tile loop; bank 2: O
    L, C, H = 1, 2, 3  # lane, row in a 16-row block, half
    VST = 4  # lane * 16: output offset
    QA = 5
    T = 6  # 6..15 scratch
    Q_ = [16 + 32 * b for b in range(4)]  # bf16 Q of row block b: 4 k-groups x 8
    KO, VO, KA, VA = 256, 257, 258, 259  # LDS offsets of a lane, and with the stage added
    H8, NINF = 260, 261
    FR = [264 + 8 * i for i in range(6)]  # K / V fragments
    S_ = [312 + 16 * b for b in range(4)]  # S^T of a tile (2 key blocks x 8), then P in the first 8
    NM = [376 + 8 * b for b in range(4)]  # -m, 8 copies: the start value of S
    LA = [440 + 8 * b for b in range(4)]  # l, 8 equal copies (a WMMA result)
    ONES = 472  # bf16 1.0
    MR = [416 + b for b in range(4)]  # m
    TM = [420 + 4 * b for b in range(4)]
    HI = [436 + b for b in range(4)]
    O_ = [528 + 64 * b for b in range(4)]  # O^T: 8 d-blocks x 8 (512..527 stay free: g1250_alu_hazards.py
    VGPRS = 784  # takes 256..261 for 512..517 as well)
    # ---- SGPRs
    TG = 2
    OP, ML, QP, KBLK, VBLK, KR, VR, MAP = 4, 6, 8, 10, 12, 14, 16, 18
    CR, TPS, NBLK, STRIDE = 20, 21, 22, 23
    REQ, KVH, J, N = 24, 25, 26, 27
    LO, HIK, A0, NIT = 28, 29, 30, 31
    IT, R, CAUS, STB = 32, 33, 34, 35
    KB, VB = 36, 38
    D0, D1 = 40, 44
    T0, T1, T2, T3, T4, T5 = 52, 53, 54, 55, 56, 57
    TMASK = 60
    X0, X1 = 62, 63
    C32 = 64
    CM = [66, 67, 68, 69]
    REC = 72  # 72..77: the request's record
    LOR, HIR = 78, 79

    desc(a, LDS, 80, VGPRS, 96)
    s(f"R4_S_MOV_B32 {TG}, S_TTMP9")
    s(f"G1250_S_LOAD_B512 {OP}, 0, 0")
    s(f"R4_S_LOAD_B128 {CR}, 0, 64")
    a.smov(X0, 0x76543210)
    a.smov(X1, 0xFEDCBA98)
    a.smov(C32, 0x42000000)
    # lane offsets
    a.v2("R4_V_AND_B32_E32", L, "R_IMM(31)", 0)
    a.v2("R4_V_AND_B32_E32", C, "R_IMM(15)", L)
    a.v2("R4_V_LSHRREV_B32_E32", H, "R_IMM(4)", L)
    a.v2("R4_V_LSHLREV_B32_E32", VST, "R_IMM(4)", L)
    a.v2("R4_V_LSHLREV_B32_E32", T, "R_IMM(5)", L)  # map record of the lane
    a.v2("R4_V_LSHRREV_B32_E32", T + 1, "R_IMM(3)", C)  # block row & 1
    a.v2("R4_V_AND_B32_E32", T + 2, "R_IMM(7)", C)  # head
    # Q: row (block row * 16 + head) * 512 + 32 half
    a.v2("R4_V_LSHLREV_B32_E32", QA, "R_IMM(4)", T + 1)
    a.v2("R4_V_ADD_NC_U32_E32", QA, V(QA), T + 2)
    a.v2("R4_V_LSHLREV_B32_E32", QA, "R_IMM(9)", QA)
    a.v2("R4_V_LSHLREV_B32_E32", T + 3, "R_IMM(5)", H)
    a.v2("R4_V_ADD_NC_U32_E32", QA, V(QA), T + 3)
    # K: row c, byte 16 half; V (transposing load): row (c & 7) + 8 half, byte 16 (c >> 3)
    a.smov(T0, ROWB)
    a.v3("R4_V_MUL_LO_U32", KO, V(C), T0)
    a.v2("R4_V_LSHLREV_B32_E32", T + 3, "R_IMM(4)", H)
    a.v2("R4_V_ADD_NC_U32_E32", KO, V(KO), T + 3)
    a.v2("R4_V_LSHLREV_B32_E32", H8, "R_IMM(3)", H)
    a.v2("R4_V_ADD_NC_U32_E32", T + 3, V(H8), T + 2)
    a.v3("R4_V_MUL_LO_U32", VO, V(T + 3), T0)
    a.v2("R4_V_LSHLREV_B32_E32", T + 3, "R_IMM(4)", T + 1)
    a.v2("R4_V_ADD_NC_U32_E32", VO, V(VO), T + 3)
    a.smov(T0, PART)
    a.v2("R4_V_ADD_NC_U32_E32", VO, T0, VO)
    s("R4_S_WAIT_KMCNT 0")
    # the request of this workgroup: the last record whose first workgroup is <= the id
    a.g_load(T + 2, T, MAP, 0)
    a.g_load(Q_[0], T, MAP, 16, 2)
    s(f"R4_S_CMP_LT_U32 R_IMM(32), {CR}")
    a.br("R4_S_CBRANCH_SCC0 .map1")
    a.g_load(Q_[0] + 4, T, MAP, 1024)
    a.g_load(Q_[0] + 8, T, MAP, 1040, 2)
    a.wait0("load")
    a.cmp("R4_V_CMP_GE_U32_E32", TG, Q_[0] + 4)
    s(f"G1250_S_BCNT1_I32_B32 {T0}, S_VCC_LO")
    s(f"R4_S_CMP_EQ_U32 {T0}, R_IMM(0)")
    a.br("R4_S_CBRANCH_SCC1 .map1")
    s(f"R4_S_SUB_CO_U32 {T0}, {T0}, R_IMM(1)")
    for i in range(4):
        a.rlane(REC + i, Q_[0] + 4 + i, T0)
    for i in range(2):
        a.rlane(REC + 4 + i, Q_[0] + 8 + i, T0)
    s(f"R4_S_ADD_CO_U32 {REQ}, {T0}, R_IMM(32)")
    a.br("R4_S_BRANCH .map_ok")
    a.label(".map1")
    a.wait0("load")
    a.cmp("R4_V_CMP_GE_U32_E32", TG, T + 2)
    s(f"G1250_S_BCNT1_I32_B32 {T0}, S_VCC_LO")
    s(f"R4_S_SUB_CO_U32 {REQ}, {T0}, R_IMM(1)")
    for i in range(4):
        a.rlane(REC + i, T + 2 + i, REQ)
    for i in range(2):
        a.rlane(REC + 4 + i, Q_[0] + i, REQ)
    a.label(".map_ok")
    # split J of kv head KVH; N splits a kv head
    s(f"R4_S_SUB_CO_U32 {J}, {TG}, {REC}")
    s(f"G1250_S_AND_B32 {T0}, {REC + 1}, S_LIT32, 0xFFFF")  # donor splits
    s(f"R4_S_LSHR_B32 {T1}, {REC + 1}, R_IMM(16)")  # own splits
    s(f"R4_S_ADD_CO_U32 {T2}, {T0}, {T1}")  # index of the block split
    s(f"R4_S_ADD_CO_U32 {N}, {T2}, R_IMM(1)")
    a.smov(KVH, 0)
    s(f"R4_S_CMP_GE_U32 {J}, {N}")
    a.br("R4_S_CBRANCH_SCC0 .kv0")
    a.smov(KVH, 1)
    s(f"R4_S_SUB_CO_U32 {J}, {J}, {N}")
    a.label(".kv0")
    s(f"R4_S_LSHL_B32 {T4}, {KVH}, R_IMM(8)")
    s(f"R4_S_CMP_EQ_U32 {J}, {T2}")
    a.br("R4_S_CBRANCH_SCC0 .ring")
    # the block split: keys 0 .. NBLK - 1 of the request's K_blk / V_blk rows, row m sees 0 .. m
    s(f"R4_S_LSHL_B32 {T5}, {REQ}, R_IMM(12)")
    s(f"R4_S_ADD_CO_U32 {T4}, {T4}, {T5}")
    a.smov(T5, 0)
    s(f"G1250_S_ADD_NC_U64 {KB}, {KBLK}, {T4}")
    s(f"G1250_S_ADD_NC_U64 {VB}, {VBLK}, {T4}")
    a.smov(CAUS, 1)
    a.smov(LO, 0)
    s(f"R4_S_MOV_B32 {HIK}, {NBLK}")
    a.smov(A0, 0)
    a.smov(NIT, 1)
    a.smov(TMASK, 0)
    a.br("R4_S_BRANCH .range_ok")
    a.label(".ring")
    a.smov(CAUS, 0)
    s(f"G1250_S_AND_B32 {T3}, {REC + 2}, S_LIT32, 0xFF")  # own slot
    s(f"R4_S_MOV_B32 {LO}, {REC + 4}")
    s(f"R4_S_MOV_B32 {HIK}, {REC + 5}")
    s(f"R4_S_CMP_LT_U32 {J}, {T0}")
    a.br("R4_S_CBRANCH_SCC1 .donor")
    s(f"R4_S_SUB_CO_U32 {J}, {J}, {T0}")
    a.br("R4_S_BRANCH .slot_ok")
    a.label(".donor")
    s(f"G1250_S_BFE_U32 {T3}, {REC + 2}, S_LIT32, 0x80008")  # donor slot
    s(f"R4_S_MOV_B32 {LO}, {REC + 3}")
    s(f"R4_S_MOV_B32 {HIK}, {REC + 4}")
    a.label(".slot_ok")
    s(f"R4_S_MUL_I32 {T3}, {T3}, {STRIDE}")
    s(f"R4_S_ADD_CO_U32 {T4}, {T4}, {T3}")
    a.smov(T5, 0)
    s(f"G1250_S_ADD_NC_U64 {KB}, {KR}, {T4}")
    s(f"G1250_S_ADD_NC_U64 {VB}, {VR}, {T4}")
    s(f"R4_S_LSHR_B32 {TMASK}, {STRIDE}, R_IMM(14)")  # tiles of a ring - 1
    s(f"R4_S_SUB_CO_U32 {TMASK}, {TMASK}, R_IMM(1)")
    s(f"R4_S_LSHR_B32 {A0}, {LO}, R_IMM(5)")
    s(f"R4_S_MUL_I32 {T0}, {J}, {TPS}")
    s(f"R4_S_ADD_CO_U32 {A0}, {A0}, {T0}")
    a.sadd(T1, HIK, 31)
    s(f"R4_S_LSHR_B32 {T1}, {T1}, R_IMM(5)")  # end tile of the range
    s(f"R4_S_SUB_CO_U32 {NIT}, {T1}, {A0}")
    s(f"G1250_S_MIN_U32 {NIT}, {NIT}, {TPS}")
    a.label(".range_ok")
    a.smov(T0, 0x80000000)
    s(f"R4_S_OR_B32 {KB + 1}, {KB + 1}, {T0}")
    s(f"R4_S_OR_B32 {VB + 1}, {VB + 1}, {T0}")
    # TDM: tile [32 rows, 256 B], rows 512 B apart
    a.smov(D0, 1)
    for i, x in enumerate([TDM_DW0, 256 << 16, TN << 16, 256 << 16, TN, 512, 0, 0]):
        a.smov(D1 + i, x)
    a.smov(IT, 0)
    a.smov(STB, 0)

    def tdm(t_add, val, stb=None):
        """K (val 0) or V (1) of tile IT + t_add into its stage"""
        s(f"R4_S_ADD_CO_U32 {T0}, {A0}, {IT}")
        if t_add:
            a.sadd(T0, T0, t_add)
        s(f"R4_S_AND_B32 {T0}, {T0}, {TMASK}")
        s(f"R4_S_LSHL_B32 {T0}, {T0}, R_IMM(14)")
        a.smov(T1, 0)
        s(f"G1250_S_ADD_NC_U64 {D0 + 2}, {VB if val else KB}, {T0}")
        if stb is None:
            a.sadd(D0 + 1, STB, PART if val else 0)
        else:
            a.smov(D0 + 1, stb + (PART if val else 0))
        s(f"G1250_TENSOR_LOAD_TO_LDS {D0}, {D1}")

    for q in range(NST):
        if q:
            s(f"R4_S_CMP_LT_U32 R_IMM({q}), {NIT}")
            a.br("R4_S_CBRANCH_SCC0 .pro_done")
        tdm(q, 0, q * STG)
        tdm(q, 1, q * STG)
    a.label(".pro_done")
    # Q rows, staged as F32 in O's registers: slot (w, n, g) of lane half h holds dims 32 w + 16 n + 8 h + 4 g + 0..3
    s(f"R4_S_LSHL_B32 {T0}, {REQ}, R_IMM(16)")
    s(f"R4_S_LSHL_B32 {T1}, {KVH}, R_IMM(12)")
    s(f"R4_S_ADD_CO_U32 {T0}, {T0}, {T1}")
    a.smov(T1, 0)
    s(f"G1250_S_ADD_NC_U64 {QP}, {QP}, {T0}")
    nl = 0
    for b in range(4):
        for i in range(16):
            w, n, g = i >> 2, (i >> 1) & 1, i & 1
            if nl == 60:
                s("R4_S_WAIT_LOADCNT 40")
            a.g_load(O_[b] + 4 * i, QA, QP, b * 16384 + 128 * w + 64 * n + 16 * g)
            nl += 1
    a.smov(T0, 0x3E0293EE)  # log2(e) / sqrt(128)
    a.v1("R4_V_MOV_B32_E32", T, T0)
    for b in range(4):
        for r in range(8):
            a.v1("R4_V_MOV_B32_E32", NM[b] + r, "R_IMM(0)")
        for r in range(8):
            a.v1("R4_V_MOV_B32_E32", LA[b] + r, "R_IMM(0)")
        a.v1("R4_V_MOV_B32_E32", MR[b], "R_IMM(0)")
    a.smov(T0, 0x3F803F80)
    for r in range(8):
        a.v1("R4_V_MOV_B32_E32", ONES + r, T0)
    a.wait0("load")
    for b in range(4):
        for i in range(0, 64, 2):
            a.pk("G1250_V_PK_MUL_F32", O_[b] + i, V(T), V(O_[b] + i), bc0=True)
    for b in range(4):
        for i in range(32):
            a.v3("G1250_V_CVT_PK_BF16_F32", Q_[b] + i, V(O_[b] + 2 * i), V(O_[b] + 2 * i + 1))
    for b in range(4):
        for i in range(0, 64, 2):
            a.v1("G1250_V_MOV_B64_E32", O_[b] + i, "R_IMM(0)", 2)

    # ---- one tile a pass
    a.label(".tile")
    s(f"R4_S_SUB_CO_U32 {R}, {NIT}, {IT}")
    s(f"R4_S_SUB_CO_U32 {R}, {R}, R_IMM(1)")  # tiles after this one

    def wait_part(cnt, tag):
        """cnt[r]: TDM operations that may still be on the way when r tiles follow (the last entry also for more)"""
        s(f"G1250_S_WAIT_TENSORCNT {cnt[-1]}")
        for r in range(len(cnt) - 2, -1, -1):
            s(f"R4_S_CMP_LT_U32 R_IMM({r}), {R}")
            a.br(f"R4_S_CBRANCH_SCC1 .in_{tag}")
            s(f"G1250_S_WAIT_TENSORCNT {cnt[r]}")
        a.label(f".in_{tag}")

    V_LEFT = [0, 2, 4, 6, 7]  # once V of this tile has landed
    AH = 4  # fragments loaded ahead

    def feed(n_frag, load, use):
        """n_frag fragments of 2 LDS loads: load(f, reg), use(f, reg)"""
        for f in range(AH):
            load(f, FR[f % 6])
        for f in range(n_frag):
            left = min(f + AH, n_frag) - f - 1  # fragments issued after f
            s(f"R4_S_WAIT_DSCNT {2 * left}")
            use(f, FR[f % 6])
            if f + AH < n_frag:
                load(f + AH, FR[(f + AH) % 6])

    def k_load(f, r):
        w, kt = f >> 1, f & 1
        for n in range(2):
            a.ds_load(r + 4 * n, KA, kt * 16 * ROWB + 64 * w + 32 * n)

    def k_use(f, r):
        w, kt = f >> 1, f & 1
        for b in range(4):
            d = S_[b] + 8 * kt
            a.wmma(d, r, Q_[b] + 8 * w, NM[b] if w == 0 else d)

    wait_part([1, 3, 5, 7], "k")
    a.v2("R4_V_ADD_NC_U32_E32", KA, STB, KO)
    feed(8, k_load, k_use)
    s(f"R4_S_CMP_LT_U32 R_IMM({NST - 1}), {R}")
    a.br("R4_S_CBRANCH_SCC0 .no_k")
    tdm(NST, 0)
    a.label(".no_k")

    # mask: only tiles at the ends of the range, and the block
    s(f"R4_S_ADD_CO_U32 {T0}, {A0}, {IT}")
    s(f"R4_S_LSHL_B32 {T0}, {T0}, R_IMM(5)")
    s(f"R4_S_SUB_CO_U32 {LOR}, {LO}, {T0}")
    s(f"R4_S_SUB_CO_U32 {HIR}, {HIK}, {T0}")
    s(f"R4_S_CMP_EQ_U32 {CAUS}, R_IMM(1)")
    a.br("R4_S_CBRANCH_SCC1 .mask")
    s(f"G1250_S_CMP_GT_I32 {LOR}, R_IMM(0)")
    a.br("R4_S_CBRANCH_SCC1 .mask")
    s(f"G1250_S_CMP_LT_I32 {HIR}, R_IMM(32)")
    a.br("R4_S_CBRANCH_SCC0 .no_mask")
    a.label(".mask")
    # ring entries outside the range may hold anything, and p = 0 does not hide a NaN: their V rows become 0 in LDS
    wait_part(V_LEFT, "z")
    zero, ad, vk, t = FR[0], FR[1], FR[1] + 1, FR[1] + 2
    for i in range(4):
        a.v1("R4_V_MOV_B32_E32", zero + i, "R_IMM(0)")
    a.smov(T2, ROWB)
    a.v3("R4_V_MUL_LO_U32", ad, V(H), T2)
    a.v2("R4_V_LSHLREV_B32_E32", vk, "R_IMM(4)", C)
    a.v2("R4_V_ADD_NC_U32_E32", ad, V(ad), vk)
    a.sadd(T2, STB, PART)
    a.v2("R4_V_ADD_NC_U32_E32", ad, T2, ad)
    s(f"R4_S_SUB_CO_U32 {T2}, R_IMM(0), {LOR}")
    a.v2("R4_V_ADD_NC_U32_E32", vk, T2, H)  # key - first key of the range
    s(f"R4_S_SUB_CO_U32 {T3}, {HIR}, {LOR}")  # keys of the range
    for i in range(TN // 2):  # a store covers two rows
        a.v2("R4_V_ADD_NC_U32_E32", t, f"R_IMM({2 * i})", vk)
        a.cmp("R4_V_CMP_LE_U32_E32", T3, t)
        s("R4_S_MOV_B32 S_EXEC_LO, S_VCC_LO")
        a.ds_store(ad, zero, 2 * i * ROWB)
        s("R4_S_MOV_B32 S_EXEC_LO, R_NEG(1)")
    a.smov(T1, 0xFF800000)
    a.v1("R4_V_MOV_B32_E32", NINF, T1)
    for b in range(4):
        a.v1("R4_V_MOV_B32_E32", HI[b], HIR)
    s(f"R4_S_CMP_EQ_U32 {CAUS}, R_IMM(1)")
    a.br("R4_S_CBRANCH_SCC0 .hi_ok")
    for b in range(4):  # block row m = 2 b + (c >> 3) sees keys 0 .. m
        a.v2("R4_V_LSHRREV_B32_E32", T, "R_IMM(3)", C)
        a.v2("R4_V_ADD_NC_U32_E32", T, f"R_IMM({2 * b + 1})", T)
        a.v2("G1250_V_MIN_U32_E32", HI[b], V(T), HI[b])
    a.label(".hi_ok")
    for i in range(16):
        k = TM[0]
        a.v2("R4_V_ADD_NC_U32_E32", k, f"R_IMM({(i >> 3) * 16 + (i & 7)})", H8)
        a.cmp("G1250_V_CMP_GT_I32_E32", LOR, k)
        for b in range(4):
            a.v2("R4_V_CNDMASK_B32_E32", S_[b] + i, V(S_[b] + i), NINF)
        for b in range(4):
            a.cmp("G1250_V_CMP_GE_I32_E32", V(k), HI[b])
            a.v2("R4_V_CNDMASK_B32_E32", S_[b] + i, V(S_[b] + i), NINF)
    a.label(".no_mask")

    # row maxima of S - m
    def each(*fs):
        for f in fs:
            for b in range(4):
                f(S_[b], TM[b], b)

    m3 = "G1250_V_MAX3_NUM_F32"
    each(
        lambda S, t, b: a.v3(m3, t, V(S), V(S + 1), V(S + 2)),
        lambda S, t, b: a.v3(m3, t + 1, V(S + 3), V(S + 4), V(S + 5)),
        lambda S, t, b: a.v3(m3, t + 2, V(S + 6), V(S + 7), V(S + 8)),
        lambda S, t, b: a.v3(m3, t + 3, V(S + 9), V(S + 10), V(S + 11)),
        lambda S, t, b: a.v3(m3, t, V(t), V(S + 12), V(S + 13)),
        lambda S, t, b: a.v3(m3, t + 1, V(t + 1), V(S + 14), V(S + 15)),
        lambda S, t, b: a.v3(m3, t, V(t), V(t + 1), V(t + 2)),
        lambda S, t, b: a.v2("R4_V_MAX_NUM_F32_E32", t, V(t), t + 3),
        lambda S, t, b: a.v3("G1250_V_PERMLANEX16_B32", t + 1, V(t), X0, X1),
        lambda S, t, b: a.v2("R4_V_MAX_NUM_F32_E32", t, V(t), t + 1),
    )
    for b in range(4):
        a.cmp64("G1250_V_CMP_GT_F32_E64", CM[b], V(TM[b]), C32)
    s(f"R4_S_CMP_EQ_U32 {IT}, R_IMM(0)")
    a.br("R4_S_CBRANCH_SCC1 .first")
    s(f"R4_S_OR_B32 {T0}, {CM[0]}, {CM[1]}")
    s(f"R4_S_OR_B32 {T1}, {CM[2]}, {CM[3]}")
    s(f"R4_S_OR_B32 {T0}, {T0}, {T1}")
    s(f"R4_S_CMP_EQ_U32 {T0}, R_IMM(0)")
    a.br("R4_S_CBRANCH_SCC1 .m_ok")
    # rare: a score more than 32 above m. m rises to it in those rows; l and O follow
    for b in range(4):
        t = TM[b]
        a.v3("G1250_V_CNDMASK_B32_E64", t + 2, "R_IMM(0)", V(t), CM[b])
        a.v2("R4_V_SUB_F32_E32", t + 3, "R_IMM(0)", t + 2)
        a.v1("R4_V_EXP_F32_E32", t, V(t + 3))
        for i in range(0, 8, 2):
            a.pk("G1250_V_PK_MUL_F32", LA[b] + i, V(t), V(LA[b] + i), bc0=True)
        for i in range(0, 64, 2):
            a.pk("G1250_V_PK_MUL_F32", O_[b] + i, V(t), V(O_[b] + i), bc0=True)
    a.br("R4_S_BRANCH .m_set")
    a.label(".first")
    for b in range(4):
        a.v1("R4_V_MOV_B32_E32", TM[b] + 2, V(TM[b]))
    a.label(".m_set")
    for b in range(4):
        t = TM[b]
        a.v2("R4_V_ADD_F32_E32", MR[b], V(MR[b]), t + 2)
        for i in range(0, 16, 2):
            a.pk("G1250_V_PK_ADD_F32", S_[b] + i, V(S_[b] + i), V(t + 2), bc1=True, neg1=True)
        for r in range(8):
            a.v2("R4_V_SUB_F32_E32", NM[b] + r, "R_IMM(0)", MR[b])
    a.label(".m_ok")
    for i in range(16):
        for b in range(4):
            a.v1("R4_V_EXP_F32_E32", S_[b] + i, V(S_[b] + i))
    for i in range(8):
        for b in range(4):
            a.v3("G1250_V_CVT_PK_BF16_F32", S_[b] + i, V(S_[b] + 2 * i), V(S_[b] + 2 * i + 1))
    for b in range(4):
        a.wmma(LA[b], ONES, S_[b], LA[b])

    def v_load(dt, r):
        for n in range(2):
            a.ds_load(r + 4 * n, VA, n * 16 * ROWB + 32 * dt, tr=True)

    def v_use(dt, r):
        for b in range(4):
            a.wmma(O_[b] + 8 * dt, r, S_[b], O_[b] + 8 * dt)

    wait_part(V_LEFT, "v")
    a.v2("R4_V_ADD_NC_U32_E32", VA, STB, VO)
    feed(8, v_load, v_use)
    s(f"R4_S_CMP_LT_U32 R_IMM({NST - 1}), {R}")
    a.br("R4_S_CBRANCH_SCC0 .no_v")
    tdm(NST, 1)
    a.label(".no_v")
    a.sadd(STB, STB, STG)
    s(f"G1250_S_CMP_EQ_U32 {STB}, S_LIT32, {NST * STG}")
    s(f"G1250_S_CSELECT_B32 {STB}, R_IMM(0), {STB}")
    s(f"R4_S_ADD_CO_U32 {IT}, {IT}, R_IMM(1)")
    s(f"R4_S_CMP_LT_U32 {IT}, {NIT}")
    a.br("R4_S_CBRANCH_SCC1 .tile")

    # ---- partial: O as it lies in the registers, [4 row blocks, 8 d-blocks, 2, 32 lanes, 4] F32, and (m, l) [4, 16 rows, 2]
    s(f"R4_S_LSHL_B32 {T0}, {TG}, R_IMM(15)")
    a.smov(T1, 0)
    s(f"G1250_S_ADD_NC_U64 {OP}, {OP}, {T0}")
    s(f"R4_S_LSHL_B32 {T0}, {TG}, R_IMM(9)")
    s(f"G1250_S_ADD_NC_U64 {ML}, {ML}, {T0}")
    for b in range(4):
        if b == 3:
            s("R4_S_WAIT_STORECNT 40")  # 68 stores in all, the counter ends at 63
        for i in range(16):
            a.g_store(VST, O_[b] + 4 * i, OP, b * 8192 + 512 * i)
    for b in range(4):
        a.v1("R4_V_MOV_B32_E32", TM[b], V(MR[b]))
        a.v1("R4_V_MOV_B32_E32", TM[b] + 1, V(LA[b]))
    a.v2("R4_V_LSHLREV_B32_E32", T, "R_IMM(3)", C)
    a.smov("S_EXEC_LO", 0xFFFF)
    for b in range(4):
        a.g_store(T, TM[b], ML, b * 128, 2)
    a.wait0("store")
    a.bank0()
    tail(a)
    return a


# ========================================================================================================== merge
CH = 20  # splits a wave loads at once: 60 loads (the load counter ends at 63)


def gen_merge():
    a = Asm()
    s = a.s
    L, C, H, VO16, VM8 = 1, 2, 3, 4, 5
    T = 6  # 6..15 scratch
    MB = [16 + 2 * q for q in range(CH)]  # (m, l) of a split
    OB = [56 + 8 * q for q in range(CH)]  # its O slice
    ACC, M, LL = 216, 224, 225
    VGPRS = 240
    TG, OUT, OP, ML, MAP, CR, NW = 2, 4, 6, 8, 10, 12, 13
    REC = 14
    SL, RB, DT, REQ, KVH, N, FIRST, W, J, CNT = 20, 21, 22, 23, 24, 25, 26, 27, 28, 29
    OS, MS = 30, 32
    T0, T1, T2, T3 = 34, 35, 36, 37
    WLDS = 1280  # LDS bytes a wave: O slice (2 x 512), (m, l) 256
    desc(a, 8 * WLDS, 48, VGPRS, 40)
    s(f"R4_S_MOV_B32 {TG}, S_TTMP9")
    s(f"R4_S_LOAD_B256 {OUT}, 0, 0")
    s(f"R4_S_LOAD_B64 {CR}, 0, 32")
    s(f"G1250_S_BFE_U32 {W}, S_TTMP(8), S_LIT32, 0x50019")
    # workgroup = (request, kv head, row block, d-block)
    s(f"R4_S_AND_B32 {SL}, {TG}, R_IMM(31)")
    s(f"R4_S_LSHR_B32 {RB}, {SL}, R_IMM(3)")
    s(f"R4_S_AND_B32 {DT}, {SL}, R_IMM(7)")
    s(f"R4_S_LSHR_B32 {REQ}, {TG}, R_IMM(6)")
    s(f"G1250_S_BFE_U32 {KVH}, {TG}, S_LIT32, 0x10005")
    s(f"R4_S_LSHL_B32 {T0}, {REQ}, R_IMM(5)")
    a.smov(T1, 0)
    a.v2("R4_V_AND_B32_E32", L, "R_IMM(31)", 0)
    a.v2("R4_V_AND_B32_E32", C, "R_IMM(15)", L)
    a.v2("R4_V_LSHRREV_B32_E32", H, "R_IMM(4)", L)
    a.v2("R4_V_LSHLREV_B32_E32", VO16, "R_IMM(4)", L)
    a.v2("R4_V_LSHLREV_B32_E32", VM8, "R_IMM(3)", C)
    s("R4_S_WAIT_KMCNT 0")
    s(f"G1250_S_ADD_NC_U64 {T0}, {MAP}, {T0}")
    s(f"R4_S_LOAD_B64 {REC}, {T0}, 0")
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
    s(f"G1250_S_AND_B32 {N}, {REC + 1}, S_LIT32, 0xFFFF")
    s(f"R4_S_LSHR_B32 {T0}, {REC + 1}, R_IMM(16)")
    s(f"R4_S_ADD_CO_U32 {N}, {N}, {T0}")
    s(f"R4_S_ADD_CO_U32 {N}, {N}, R_IMM(1)")
    s(f"R4_S_MUL_I32 {FIRST}, {KVH}, {N}")
    s(f"R4_S_ADD_CO_U32 {FIRST}, {FIRST}, {REC}")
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
        a.v1("R4_V_EXP_F32_E32", al, V(al))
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
            a.v1("R4_V_EXP_F32_E32", w, V(w))
            a.v2("R4_V_FMAC_F32_E32", LL, V(w), MB[q] + 1)
            for i in range(0, 8, 2):
                a.pk("DSP_V_PK_FMA_F32", ACC + i, V(w), V(OB[q] + i), V(ACC + i), bc0=True)
        a.label(f".sum_{tag}")

    # splits W, W + NW, ..: CH at a time
    a.label(".chunk")
    s("G1250_S_WAIT_ALU 0x0f9f")  # VM8 / VO16 written; on the way back: the last chunk read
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
    for q in range(7):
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
    a.v2("R4_V_LSHRREV_B32_E32", T, "R_IMM(3)", C)
    a.v2("R4_V_LSHLREV_B32_E32", T, "R_IMM(12)", T)
    a.v2("R4_V_AND_B32_E32", T + 1, "R_IMM(7)", C)
    a.v2("R4_V_LSHLREV_B32_E32", T + 1, "R_IMM(8)", T + 1)
    a.v2("R4_V_ADD_NC_U32_E32", T, V(T), T + 1)
    a.v2("R4_V_LSHLREV_B32_E32", T + 1, "R_IMM(4)", H)
    a.v2("R4_V_ADD_NC_U32_E32", T, V(T), T + 1)
    s(f"R4_S_LSHL_B32 {T0}, {REQ}, R_IMM(15)")
    s(f"R4_S_LSHL_B32 {T2}, {RB}, R_IMM(13)")
    s(f"R4_S_ADD_CO_U32 {T0}, {T0}, {T2}")
    s(f"R4_S_LSHL_B32 {T2}, {KVH}, R_IMM(11)")
    s(f"R4_S_ADD_CO_U32 {T0}, {T0}, {T2}")
    s(f"R4_S_LSHL_B32 {T2}, {DT}, R_IMM(5)")
    s(f"R4_S_ADD_CO_U32 {T0}, {T0}, {T2}")
    a.smov(T1, 0)
    s(f"G1250_S_ADD_NC_U64 {OUT}, {OUT}, {T0}")
    a.g_store(T, OB[0], OUT, 0)
    a.wait0("store")
    tail(a)
    return a


DOC_ATTN = """; DSpark drafter attention over the context rings, one wave a workgroup (see the generator for math, map and layouts).
; Kernarg (80 B): +0x00 O partials f32 [workgroups, 32 KB], +0x08 (m, l) partials [workgroups, 512 B], +0x10 Q f32 [rows, 16, 128],
;   +0x18 K_blk, +0x20 V_blk bf16 [rows, 2, 128], +0x28 K rings, +0x30 V rings bf16 [slot][pos][2][128], +0x38 work map,
;   +0x40 u32 requests, +0x44 u32 tiles of 32 keys a split, +0x48 u32 live block keys, +0x4C u32 ring stride in bytes
; Launch: block 32, one workgroup a split, LDS and VGPRs from the descriptor."""
DOC_MERGE = """; Merge of the partials of k_dsp_attn_bf16 into bf16 [rows, 2048].
; Kernarg (48 B): +0x00 out, +0x08 O partials, +0x10 (m, l) partials, +0x18 work map, +0x20 u32 requests,
;   +0x24 u32 waves a workgroup NW (1 .. 8; best when every kv head has at most 20 NW splits)
; Launch: block 32 NW, requests * 64 workgroups."""

if __name__ == "__main__":
    out_dir = Path(sys.argv[1])
    for name, gen, doc in (("k_dsp_attn_bf16", gen_attn, DOC_ATTN), ("k_dsp_attn_merge_bf16", gen_merge, DOC_MERGE)):
        gen().write(out_dir / f"{name}.asm", HEAD.format(name=name, doc=doc))
