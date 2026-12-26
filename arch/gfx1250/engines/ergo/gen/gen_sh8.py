#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""gen_sh8.py: the token-parallel shared expert in MXFP8 (gfx1250), three kernels:

k_cb_sh8_up_ergo    y = mxfp8(relu(x W^T)^2),  x MXFP8 [n, 8192], W MXFP8 [8192, 8192]
k_cb_sh8_dn_ergo    y = bf16(x W^T)
k_cb_sh8_conv_ergo  load time: BF16 [8192, 8192] -> the MXFP8 weight layout below

Usage: gen_sh8.py <up|dn|conv|bf16_up|bf16_dn> <out.asm>
bf16_up, bf16_dn (k_cb_sh16_*, --sh8 2): the same method in BF16, with the row-major BF16 weights [8192, 8192], x bf16 [n, 8192] and
y bf16 [n, 8192]; the scale pointers are not used, 768 VGPRs, LDS 221,184. Test: serve/tests/sh8_test.py.

MXFP8: E4M3 elements, one power-of-two scale (E8M0) per 32 elements along the summation dimension, the rule of
k_cb_quant_mxfp8_bf16_ergo: scale = 2^ceil(log2(max / 448)), codes rounded to nearest even.
Activations: codes u8 [n, 8192] and scales u8 [n, 256], row-major (as the experts' input).
Weights, 64 MiB of codes and 2 MiB of scales, in the order the registers want them:
  codes  [512 n16][64 k128][4 h][32 lane][16 b]    n = 16 n16 + lane % 16, k = 128 k128 + 32 h + 16 (lane / 16) + b
  scales [256 n32][16 k512][32 lane][4 q][4 h]     n = 32 n32 + lane,         k = 512 k512 + 128 q + 32 h ..

up / dn: grid 256 ceil(n / 256) workgroups, block 128 (4 waves of 1,024 VGPRs: the whole CU), LDS 319,488. Kernarg, 72 bytes:
  +0x00 u64 y         up: u8 [n, 8192]; dn: bf16 [n, 8192]
  +0x08 u64 y_scale   up: u8 [n, 256]
  +0x10 u64 x, +0x18 u64 x_scale
  +0x20 u64 w, +0x28 u64 w_scale
  +0x30 u64 partials  scratch, 32 MiB a 256 rows
  +0x38 u64 counters  64 x 128 bytes a 256 rows: zero before the first dispatch, then used by nothing else
  +0x40 u32 n
conv: grid 512, block 32, no LDS. Kernarg, 24 bytes: +0 u64 w, +8 u64 w_scale, +0x10 u64 src.

Method: a workgroup owns 256 rows x 128 columns x one of 4 K slices, so each weight is read from memory once. A wave multiplies
64 of the rows. Tensor loads fill a ring of 6 stages of 128 K in LDS (BF16: 4 of 64). A wave stores its F32 sums and counts itself in; the last of
the 4 slices to arrive adds up the partials of its 64 rows as (s, s ^ 1) + (s ^ 2, s ^ 3), so the result does not depend on which
one that is, and writes them. No wave waits for another workgroup: safe beside kernels that do.

SH8_CX=4 or 8 (environment), NOT RUN ON A GPU: CX workgroups with the same rows and K slice, each with its own 128 columns, form a 1D
cluster. Protocol, that of tep4/asm/mcast: wave 0 loads all rows of a step with a multicast tensor load; before it, a cluster barrier
(-3) that wave 0 of every member signals once its workgroup has left the LDS stage. The members issue identical loads.
Checked on an instruction-level emulator against numpy (1 to 511 rows): results, bounds, waits, equal loads, paired barriers. It gives
every member its own copy of a load and cannot show hangs. Dispatch: block 128 | CX << 16 (kfd_mgpu_enqueue), krun "cluster CX".
"""

import os
import subprocess
import sys

KIND, OUT = sys.argv[1], sys.argv[2]
BF = KIND.startswith("bf16_")
NAME = f"k_cb_sh16_{KIND[5:]}_ergo" if BF else f"k_cb_sh8_{KIND}_ergo"
NSTEP, NST = (32, 4) if BF else (16, 6)  # K steps a slice, LDS stages
# Options for experiments, from the environment. No image of the build uses them.
CX = int(os.environ.get("SH8_CX", "1"))  # > 1: clusters of CX workgroups load their common activations once, see above
HINT = {"": ("", ""), "h": (", TDM_FLAG_TH_NT", ", TDM_FLAG_TH_HT")}[
    os.environ.get("SH8_HINT", "")
]  # h: hints, stream W, keep x
ROT = CX == 1 and int(os.environ.get("SH8_ROT", "0"))  # 1: workgroups start at different quarters of their K slice
XSTR = 144
WPART = 128 * XSTR if BF else 8 * 2048
STAGE = WPART + 256 * XSTR
LDS = NST * STAGE

VA = "    G1250_S_WAIT_ALU 0x0f9f"
VS = "    G1250_S_WAIT_ALU 0xff83"

# SGPRs
S_Y, S_YS, S_X, S_XS, S_W, S_WS, S_PART, S_CNT = 4, 6, 8, 10, 12, 14, 16, 18
S_WAVE, S_SL, S_NT, S_MT, S_GRP, S_N = 20, 21, 22, 23, 24, 26
DW0, DW1, DX0, DX1 = 28, 32, 40, 44
S_LW, S_LX, S_R0, S_NR = 52, 53, 54, 55
B0, B1 = 56, 58
S_OLD = 60
T4, T5 = 62, 63
T0, T1, T2, T3 = 72, 73, 74, 75
X16L, X16H = 76, 77
PB = [64, 66, 68]
S_ROT, S_SAVE, S_BX, S_BW = 71, 80, 84, 92  # rotated K order
S_STG, S_NXT, S_IT = 25, 27, 70  # BF16: LDS stages of this step and of the next one, loop counter

# VGPRs: bank 0 addresses, scales and the epilogue; bank 1 sums; bank 2 (and 3) weights, activations
V_R, V_H, V_L16 = 1, 2, 3
V_XSA = 40  # 4: addresses of the activation scales, one a tile row
V_0 = 26
V_AW, V_AX = 8, 16  # LDS addresses, one a slot
XSR, WSR = 64, 128  # 16 a row block / column pair: one a K step
ACC = 256
WB = [512, 640]
if BF:  # 768 VGPRs and 221,184 bytes of LDS: an expert workgroup (256, 105,696) fits beside it on a CU
    VGPRS, XB, SUM = 768, [64, 128], 192
    RED = [[512, 576, 640], [704, 64, 128]] * 2  # partials of 3 slices, 64 registers each, a tile row
else:
    VGPRS, XB, SUM = 1024, [768, 832], 128
    RED = [[512, 576, 640], [704, 768, 832], [896, 960, 64], [512, 576, 640]]
AHEAD = 2 if BF else 3  # tile rows of partials on their way

out = []
cur = 0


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


def lit(s, v):
    e(f"    R4_S_MOV_B32_LIT {s}, {v:#x}" if v > 64 else f"    R4_S_MOV_B32 {s}, R_IMM({v})")


def add64(d, a, b32):
    e(f"    R4_S_ADD_CO_U32 {d}, {a}, {b32}")
    e(f"    R4_S_ADD_CO_CI_U32 {d + 1}, {a + 1}, R_IMM(0)")


def addlit(d, a, v):
    e(f"    G1250_S_ADD_CO_I32 {d}, {a}, S_LIT32, {v}" if v > 64 else f"    R4_S_ADD_CO_U32 {d}, {a}, R_IMM({v})")


def mul64(d, a, k, t):
    """s[d:d+1] = s[a] * k"""
    lit(t, k)
    e(f"    G1250_S_MUL_HI_U32 {d + 1}, {a}, {t}")
    e(f"    R4_S_MUL_I32 {d}, {a}, {t}")


def addr64(d, base):
    """s[d:d+1] += s[base:base+1]"""
    e(f"    R4_S_ADD_CO_U32 {d}, {d}, {base}")
    e(f"    R4_S_ADD_CO_CI_U32 {d + 1}, {d + 1}, {base + 1}")


def pk_mul(d, a, b):
    e(f"    dd 0x{0xCC284000 | d:08x}, 0x{0x1A000000 | (256 + a) | ((256 + b) << 9):08x}")


def pk_bcast_mul(d, s, v):
    e(f"    dd 0x{0xCC284000 | d:08x}, 0x{0x12000000 | (256 + s) | ((256 + v) << 9):08x}")


def pk_add(d, a, b):
    need(d, a, b)
    e(f"    dd 0x{0xCC294000 | lo(d):08x}, 0x{0x1A000000 | (256 + lo(a)) | ((256 + lo(b)) << 9):08x}")


def max3(d, a, b, c):
    e(f"    G1250_V_MAX3_NUM_F32 {d}, R_VSRC({a}), R_VSRC({b}), R_VSRC({c}), V3_ABS(7)")


def maxnum(d, a, b):
    e(f"    dd 0x{0x2C000000 | (d << 17) | (b << 9) | (256 + a):08x}")


def x16(d, a):
    e(f"    dd 0x{0xD65C0000 | d:08x}, 0x{(256 + a) | (X16L << 9) | (X16H << 18):08x}")


def header(lds, vgprs, karg):
    e("; Copyright (C) 2026 Advanced Micro Devices, Inc.")
    e("; SPDX-License-Identifier: MIT")
    e(
        f"; {NAME}.asm: shared expert in MXFP8. Generated: python3 gen/gen_sh8.py {KIND} <this file> (contract and method: see there)."
    )
    e("bits 64")
    # INST_PREF: instructions fetched before a wave starts, in units of 128 bytes: the whole code (at most 255)
    e("; INST_PREF: see gen/gen_sh8.py")
    e(
        "%define INST_PREF (((code_end - code_start + 127) / 128 > 255 ? 255 : (code_end - code_start + 127) / 128) << 4)"
    )
    e('%include "gfx1250_ext.inc"')
    e(
        f"    G1250_KERNEL_DESC_FULL {lds}, 0, {karg}, 0x{0xC00F0000 | (vgprs // 16 - 1):08x}, 0x00000384, INST_PREF, 0x0408, 0x0000"
    )
    e("code_start:")


def quant32(r0, r1, dst):
    """32 columns (this lane: r0 .. r0 + 7, r1 .. r1 + 7; the partner lane has the others) -> codes dst .. dst + 3, scale v33.
    Constants: T0 1/448, T1 mantissa mask, T2 2^127."""
    max3(32, r0, r0 + 1, r0 + 2)
    max3(33, r0 + 3, r0 + 4, r0 + 5)
    max3(34, r0 + 6, r0 + 7, r1)
    max3(35, r1 + 1, r1 + 2, r1 + 3)
    max3(32, 32, r1 + 4, r1 + 5)
    max3(33, 33, r1 + 6, r1 + 7)
    maxnum(32, 32, 34)
    maxnum(33, 33, 35)
    maxnum(32, 32, 33)
    x16(33, 32)
    maxnum(32, 32, 33)
    e(f"    R4_V_MUL_F32_E32 32, {T0}, 32")
    e("    R4_V_LSHRREV_B32_E32 33, R_IMM(23), 32")
    e(f"    R4_V_AND_B32_E32 34, {T1}, 32")
    e("    R4_V_CMP_NE_U32_E32 R_IMM(0), 34")
    e("    R4_V_ADD_NC_U32_E32 34, R_IMM(1), 33")
    e("    R4_V_CNDMASK_B32_E32 33, R_VSRC(33), 34             ; rounded up (max / 448 < 2^120: no overflow)")
    e("    G1250_V_MAX_U32_E32 33, R_IMM(1), 33")
    e("    R4_V_LSHLREV_B32_E32 35, R_IMM(23), 33")
    e(f"    G1250_V_SUB_NC_U32_E32 36, {T2}, 35")
    for r in (r0, r1):
        for v in range(0, 8, 2):
            pk_bcast_mul(r + v, 36, r + v)
    e(f"    G1250_V_CVT_SCALEF32_PK8_FP8_F32 {dst}, R_VSRC({r0}), R_F1, R_IMM(0)")
    e(f"    G1250_V_CVT_SCALEF32_PK8_FP8_F32 {dst + 2}, R_VSRC({r1}), R_F1, R_IMM(0)")


def quant_const():
    e(f"    R4_S_MOV_B32_LIT {X16L}, 0x76543210")
    e(f"    R4_S_MOV_B32_LIT {X16H}, 0xFEDCBA98")
    e(f"    R4_S_MOV_B32_LIT {T0}, 0x3B124925             ; 1 / 448")
    e(f"    R4_S_MOV_B32_LIT {T1}, 0x007FFFFF")
    e(f"    R4_S_MOV_B32_LIT {T2}, 0x7F000000")


def lanes():
    e("    R4_V_AND_B32_E32 0, R_IMM(31), 0")
    e(f"    R4_V_AND_B32_E32 {V_R}, R_IMM(15), 0")
    e(f"    R4_V_LSHRREV_B32_E32 {V_H}, R_IMM(4), 0")
    e(f"    R4_V_LSHLREV_B32_E32 {V_L16}, R_IMM(4), 0")


# ------------------------------------------------------------------------------------------------ weights, load time
def conv():
    header(0, 128, 24)
    e("    R4_S_LOAD_B128 4, 0, 0                       ; s[4:5] codes, s[6:7] scales")
    e("    R4_S_LOAD_B64 14, 0, 16                      ; s[14:15] source")
    e("    R4_S_MOV_B32 2, S_TTMP9                      ; n16")
    e("    R4_S_WAIT_KMCNT 0")
    lanes()
    quant_const()
    mul64(8, 2, 16 * 16384, T3)
    addr64(8, 14)  # source rows
    mul64(10, 2, 64 * 2048, T3)
    addr64(10, 4)  # codes
    e("    R4_S_LSHR_B32 12, 2, R_IMM(1)")
    e("    R4_S_LSHL_B32 12, 12, R_IMM(13)")
    e("    R4_S_AND_B32 13, 2, R_IMM(1)")
    e("    R4_S_LSHL_B32 13, 13, R_IMM(8)")
    e("    R4_S_ADD_CO_U32 12, 12, 13")
    e("    R4_S_ADD_CO_U32 12, 6, 12")
    e("    R4_S_ADD_CO_CI_U32 13, 7, R_IMM(0)           ; scales: n32, 16 lanes a tile")
    e(f"    R4_V_LSHLREV_B32_E32 4, R_IMM(14), {V_R}")
    e(f"    R4_V_LSHLREV_B32_E32 5, R_IMM(5), {V_H}")
    e("    R4_V_ADD_NC_U32_E32 4, R_VSRC(4), 5           ; row, half")
    e(f"    R4_V_LSHLREV_B32_E32 6, R_IMM(4), {V_R}")
    e("    R4_V_CMP_EQ_U32_E32 R_IMM(0), 2")
    e("    R4_S_MOV_B32 20, S_VCC_LO                    ; lanes that write the scales")
    lit(16, 0)
    label(".k")
    e(VA)
    for i in range(8):
        e(f"    G1250_GLOBAL_LOAD_B128 {96 + 4 * i}, 4, 8, {(i // 2) * 64 + (i % 2) * 16}")
    e("    R4_S_WAIT_LOADCNT 0")
    for h in range(4):
        for i in range(8):
            s, d = 96 + 8 * h + i, 64 + 2 * i
            e(f"    G1250_V_LSHLREV_B32_E32 {d}, R_IMM(16), {s}")
            e(f"    G1250_V_AND_B32_E32 {d + 1}, S_LIT32, {s}, 0xffff0000")
        quant32(64, 72, 40 + 4 * h)
        if h == 0:
            e("    R4_V_MOV_B32_E32 30, R_VSRC(33)")
        else:
            e(f"    R4_V_LSHLREV_B32_E32 34, R_IMM({8 * h}), 33")
            e("    R4_V_OR_B32_E32 30, R_VSRC(30), 34")
    e(VA)
    for h in range(4):
        e(f"    G1250_GLOBAL_STORE_B128 {V_L16}, {40 + 4 * h}, 10, {h * 512}")
    e("    R4_S_MOV_B32 S_EXEC_LO, 20")
    e("    G1250_GLOBAL_STORE_B32 6, 30, 12, 0")
    e("    R4_S_MOV_B32 S_EXEC_LO, R_NEG(1)")
    e("    R4_S_WAIT_STORECNT 0")
    e("    G1250_S_WAIT_XCNT 0")
    e("    G1250_S_ADD_NC_U64 8, 8, S_LIT32, 256")
    e("    G1250_S_ADD_NC_U64 10, 10, S_LIT32, 2048")
    # scales: q within 16 bytes, then the next 512-byte block
    e("    R4_S_ADD_CO_U32 16, 16, R_IMM(1)")
    e("    R4_S_AND_B32 17, 16, R_IMM(3)")
    e("    R4_S_CMP_EQ_U32 17, R_IMM(0)")
    e("    G1250_S_CSELECT_B32 17, S_LIT32, R_IMM(4), 500")
    add64(12, 12, 17)
    e("    R4_S_CMP_LT_U32 16, R_IMM(64)")
    br("R4_S_CBRANCH_SCC1 .k")
    e("    R4_S_ENDPGM")


# ------------------------------------------------------------------------------------------------ the GEMMs
nlab = 0


def only0(*lines, other=()):
    """lines for wave 0, other for the other waves"""
    global nlab
    nlab += 1
    mode0()  # (the disassembler forgets the register banks at a branch)
    e(f"    R4_S_CMP_EQ_U32 {S_WAVE}, R_IMM(0)")
    e(f"    R4_S_CBRANCH_SCC0 .w{nlab}")
    for x in lines:
        e(x)
    if other:
        e(f"    R4_S_BRANCH .x{nlab}")
    e(f".w{nlab}:")
    for x in other:
        e(x)
    if other:
        e(f".x{nlab}:")


def tdm_x():
    """the activation part of tdm in a cluster: once all members have left the stage"""
    only0("    G1250_S_BARRIER_WAIT 0xfffd", f"    G1250_TENSOR_LOAD_TO_LDS {DX0}, {DX1}{HINT[1]}")
    e(f"    G1250_S_ADD_NC_U64 {DX0 + 2}, {DX0 + 2}, S_LIT32, 128")


def tdm(t, stage=None, later=False):
    """tensor loads of K step t: this wave's 2 weight tiles and 64 activation rows; stage: SGPR with the LDS offset"""

    def to(d, base):
        if stage:
            e(f"    R4_S_ADD_CO_U32 {d}, {base}, {stage}")
        else:
            addlit(d, base, (t % NST) * STAGE)

    to(DW0 + 1, S_LW)
    e(f"    G1250_TENSOR_LOAD_TO_LDS {DW0}, {DW1}{HINT[0]}")
    to(DX0 + 1, S_LX)  # (kept for tdm_x)
    if CX > 1:
        only0("    G1250_S_BARRIER_SIGNAL 0xC3             ; cluster: this workgroup has left the stage")
        if not later:
            tdm_x()
    else:
        e(f"    G1250_TENSOR_LOAD_TO_LDS {DX0}, {DX1}{HINT[1]}")
    e(f"    G1250_S_ADD_NC_U64 {DW0 + 2}, {DW0 + 2}, S_LIT32, {128 if BF else 2048}")
    if CX == 1:
        e(f"    G1250_S_ADD_NC_U64 {DX0 + 2}, {DX0 + 2}, S_LIT32, 128")
    if ROT and (BF or t % 4 == 3):  # past the end of the slice: go on at its start
        e(f"    R4_S_ADD_CO_U32 {S_ROT}, {S_ROT}, R_IMM({1 if BF else 4})")
        e(f"    R4_S_CMP_EQ_U32 {S_ROT}, R_IMM({NSTEP})")
        e(f"    G1250_S_CSELECT_B32 {S_ROT}, R_IMM(0), {S_ROT}")
        for d, sv in ((DW0 + 2, S_SAVE), (DW0 + 3, S_SAVE + 1), (DX0 + 2, S_SAVE + 2), (DX0 + 3, S_SAVE + 3)):
            e(f"    G1250_S_CSELECT_B32 {d}, {sv}, {d}")


def desc(d0, d1, row, rows, stride, dw0):
    """row bytes, SGPR with the number of rows, stride; the address is in d0 + 2"""
    e(f"    R4_S_MOV_B32 {d0}, R_IMM(1)")
    e(f"    G1250_S_AND_B32 {d0 + 3}, {d0 + 3}, S_LIT32, 0x01ffffff")
    e(f"    G1250_S_BITSET1_B32 {d0 + 3}, R_IMM(31)")
    lit(d1, dw0)
    lit(d1 + 1, row << 16)
    e(f"    R4_S_LSHL_B32 {d1 + 2}, {rows}, R_IMM(16)")
    lit(d1 + 3, row << 16)
    e(f"    R4_S_MOV_B32 {d1 + 4}, {rows}")
    lit(d1 + 5, stride)
    lit(d1 + 6, 0)
    lit(d1 + 7, 0)


def ds_loads(t):
    """LDS loads of step t, in issue order"""
    p, sl, r = t & 1, t & 1 if BF else t % NST, []
    if BF:
        for q in range(4):
            r += [(XB[p] + 16 * i + 4 * q, V_AX + sl, i * 16 * XSTR + 64 * (q >> 1) + 16 * (q & 1)) for i in range(4)]
        for q in range(4):
            r += [(WB[p] + 16 * j + 4 * q, V_AW + sl, j * 16 * XSTR + 64 * (q >> 1) + 16 * (q & 1)) for j in range(8)]
        return r
    for i in range(4):
        r += [(XB[p] + 16 * i + 4 * h, V_AX + sl, i * 16 * XSTR + 32 * h) for h in range(4)]
    for j in range(8):
        r += [(WB[p] + 16 * j + 4 * h, V_AW + sl, j * 2048 + 512 * h) for h in range(4)]
    return r


def ds(x):
    need(x[0], x[1])
    e(f"    R4_DS_LOAD_B128 {lo(x[0])}, {x[1]}, {x[2]}")


def wmma_row(t, i):
    """8 products of row block i in step t, columns in snake order"""
    p = t & 1
    js = range(8) if i % 2 == 0 else range(7, -1, -1)
    if BF:
        for kh in range(2):
            for j in js:
                d, w, x = ACC + 8 * (8 * i + j), WB[p] + 16 * j + 8 * kh, XB[p] + 16 * i + 8 * kh
                need(d, w, x, d)
                e(f"    G1250_V_WMMA_F32_16X16X32_BF16 {lo(d)}, {lo(w)}, {lo(x)}, {lo(d)}")
                yield
        return
    for n, j in enumerate(js):
        d, w, x = ACC + 8 * (8 * i + j), WB[p] + 16 * j, XB[p] + 16 * i
        m = (["WS_A_SCALE_ROW1"] if j & 1 else []) + (["WS_B_REUSE"] if n < 7 else [])
        need(d, w, x, d)
        e(
            f"    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 {lo(d)}, R_VSRC({lo(w)}), R_VSRC({lo(x)}), R_VSRC({lo(d)}), "
            f"R_VSRC({WSR + 16 * (j >> 1) + t}), R_VSRC({XSR + 16 * i + t}), 0, {'|'.join(m) or '0'}"
        )
        yield


def tensorwait(steps):
    """wait until this wave's tensor loads of at most so many steps are on their way"""
    if CX > 1 and steps:
        only0(f"    G1250_S_WAIT_TENSORCNT {2 * steps}", other=(f"    G1250_S_WAIT_TENSORCNT {steps}",))
    else:
        e(f"    G1250_S_WAIT_TENSORCNT {2 * steps}")


def signal(t):
    """this wave is done with step t in LDS and has its part of step t + 1 there"""
    issued = min(NSTEP, t + NST)
    tensorwait(issued - (t + 2))
    e("    G1250_S_BARRIER_SIGNAL R_NEG(1)")


def scales():
    """scales of the whole slice"""
    e(f"    R4_S_SUB_CO_U32 {T0}, {S_NR}, R_IMM(1)")
    for i in range(4):  # only rows < n are read
        e(f"    R4_V_ADD_NC_U32_E32 {V_XSA + i}, R_IMM({16 * i}), {V_R}")
        e(f"    G1250_V_MIN_U32_E32 {V_XSA + i}, {T0}, {V_XSA + i}")
        e(f"    R4_V_LSHLREV_B32_E32 {V_XSA + i}, R_IMM(8), {V_XSA + i}")
    e(f"    R4_S_LSHL_B32 {T0}, {S_R0}, R_IMM(8)")
    e(f"    R4_S_LSHL_B32 {T1}, {S_SL}, R_IMM(6)")
    e(f"    R4_S_ADD_CO_U32 {T0}, {T0}, {T1}")
    add64(B0, S_XS, T0)
    e(f"    R4_S_LSHL_B32 {T0}, {S_NT}, R_IMM(15)")
    e(f"    R4_S_LSHL_B32 {T1}, {S_SL}, R_IMM(11)")
    e(f"    R4_S_ADD_CO_U32 {T0}, {T0}, {T1}")
    add64(B1, S_WS, T0)
    bx, bw = ([(B0, u * 16) for u in range(4)], [(B1, u * 512) for u in range(4)])
    if ROT:
        for u in range(4):
            e(f"    R4_S_ADD_CO_U32 {T0}, {S_IT}, R_IMM({4 * u})")
            e(f"    R4_S_AND_B32 {T0}, {T0}, R_IMM(12)")
            e(f"    R4_S_LSHL_B32 {T1}, {T0}, R_IMM(2)")
            add64(S_BX + 2 * u, B0, T1)
            e(f"    R4_S_LSHL_B32 {T1}, {T0}, R_IMM(7)")
            add64(S_BW + 2 * u, B1, T1)
        bx, bw = ([(S_BX + 2 * u, 0) for u in range(4)], [(S_BW + 2 * u, 0) for u in range(4)])
    e(VA)
    for i in range(4):
        for u in range(4):
            e(f"    G1250_GLOBAL_LOAD_B128 {XSR + 16 * i + 4 * u}, {V_XSA + i}, {bx[u][0]}, {bx[u][1]}")
    for jp in range(4):
        for u in range(4):
            e(f"    G1250_GLOBAL_LOAD_B128 {WSR + 16 * jp + 4 * u}, {V_L16}, {bw[u][0]}, {jp * 8192 + bw[u][1]}")


def write_rows(up, mx, i):
    """tile row i in SUM -> y (and scales); EXEC: the lanes of rows < n. Constants of quant_const, V_0 = 0"""
    if mx:
        for b in range(4):
            r0, r1 = SUM + 16 * b, SUM + 16 * b + 8
            for v in range(16):
                maxnum(r0 + v, r0 + v, V_0)
            for v in range(0, 16, 2):
                pk_mul(r0 + v, r0 + v, r0 + v)
            quant32(r0, r1, 40 + 4 * b)
            if b == 0:
                e("    R4_V_MOV_B32_E32 30, R_VSRC(33)")
            else:
                e(f"    R4_V_LSHLREV_B32_E32 34, R_IMM({8 * b}), 33")
                e("    R4_V_OR_B32_E32 30, R_VSRC(30), 34")
            e(VA)
            e(f"    G1250_GLOBAL_STORE_B64 20, {40 + 4 * b}, {B1}, {i * 131072 + b * 32}, M_SCOPE_DEV")
            e(f"    G1250_GLOBAL_STORE_B64 20, {42 + 4 * b}, {B1}, {i * 131072 + b * 32 + 16}, M_SCOPE_DEV")
        e(f"    R4_S_MOV_B32 {T3}, S_EXEC_LO")
        e(f"    R4_V_CMP_EQ_U32_E32 R_IMM(0), {V_H}")
        e("    R4_S_AND_B32 S_EXEC_LO, S_EXEC_LO, S_VCC_LO")
        e(VA)
        e(f"    G1250_GLOBAL_STORE_B32 24, 30, {S_YS}, {i * 4096}, M_SCOPE_DEV")
        e(f"    R4_S_MOV_B32 S_EXEC_LO, {T3}")
        return
    if up:
        for v in range(SUM, SUM + 64):
            maxnum(v, v, V_0)
        for v in range(SUM, SUM + 64, 2):
            pk_mul(v, v, v)
    for j in range(8):
        r = SUM + 8 * j
        for v in range(4):
            e(f"    G1250_V_CVT_PK_BF16_F32 {32 + 4 * j + v}, R_VSRC({r + 2 * v}), R_VSRC({r + 2 * v + 1})")
    e(VA)
    for j in range(8):
        e(f"    G1250_GLOBAL_STORE_B128 20, {32 + 4 * j}, {B1}, {i * 262144 + j * 32}, M_SCOPE_DEV")


def gemm():
    up = KIND.endswith("up")
    xb = 14 if BF else 13  # log2 of an activation row's bytes
    header(LDS, VGPRS, 72)
    e("    G1250_S_SETREG_IMM32_B32 HWREG(26, 0, 2), 0x2")
    e("    R4_S_MOV_B32 2, S_TTMP9")
    e(f"    R4_S_LOAD_B256 {S_Y}, 0, 0")
    e(f"    R4_S_LOAD_B256 {S_W}, 0, 32")
    e(f"    R4_S_LOAD_B32 {S_N}, 0, 64")
    e(f"    G1250_S_BFE_U32 {S_WAVE}, S_TTMP(8), S_LIT32, 0x50019")
    if CX > 1:  # cluster mt 256 / CX + nt / CX 4 + slice, member nt % CX
        lc = CX.bit_length() - 1
        e(f"    R4_S_LSHR_B32 {S_MT}, 2, R_IMM({8 - lc})")
        e(f"    R4_S_AND_B32 {S_SL}, 2, R_IMM(3)")
        e(f"    R4_S_LSHR_B32 {S_NT}, 2, R_IMM(2)")
        e(f"    R4_S_AND_B32 {S_NT}, {S_NT}, R_IMM({64 // CX - 1})")
        e(f"    R4_S_LSHL_B32 {S_NT}, {S_NT}, R_IMM({lc})")
        e(f"    R4_S_AND_B32 {T0}, S_TTMP(6), R_IMM(15)")
        e(f"    R4_S_ADD_CO_U32 {S_NT}, {S_NT}, {T0}")
        e(f"    R4_S_LSHL_B32 {S_GRP}, {S_MT}, R_IMM(6)")
        e(f"    R4_S_ADD_CO_U32 {S_GRP}, {S_GRP}, {S_NT}")
    else:
        e(f"    R4_S_LSHR_B32 {S_MT}, 2, R_IMM(8)")
        e(f"    R4_S_AND_B32 {S_SL}, 2, R_IMM(3)")
        e(f"    R4_S_LSHR_B32 {S_GRP}, 2, R_IMM(2)")
        e(f"    R4_S_AND_B32 {S_NT}, {S_GRP}, R_IMM(63)")
    e("    R4_S_WAIT_KMCNT 0")
    # rows of this wave: r0, number (1 .. 64; none left: the last row again, unused)
    e(f"    R4_S_LSHL_B32 {S_R0}, {S_MT}, R_IMM(8)")
    e(f"    R4_S_LSHL_B32 {T0}, {S_WAVE}, R_IMM(6)")
    e(f"    R4_S_ADD_CO_U32 {S_R0}, {S_R0}, {T0}")
    e(f"    R4_S_SUB_CO_U32 {T1}, {S_N}, R_IMM(1)")
    e(f"    G1250_S_MIN_U32 {S_R0}, {S_R0}, {T1}")
    e(f"    R4_S_SUB_CO_U32 {S_NR}, {S_N}, {S_R0}")
    e(f"    G1250_S_MIN_U32 {S_NR}, {S_NR}, R_IMM(64)")
    # weights: tiles 8 nt + 2 wave, + 1; K from 2048 slice
    e(f"    R4_S_LSHL_B32 {T0}, {S_NT}, R_IMM({21 if BF else 20})")
    e(f"    R4_S_LSHL_B32 {T1}, {S_WAVE}, R_IMM({19 if BF else 18})")
    e(f"    R4_S_ADD_CO_U32 {T0}, {T0}, {T1}")
    e(f"    R4_S_LSHL_B32 {T1}, {S_SL}, R_IMM({12 if BF else 15})")
    e(f"    R4_S_ADD_CO_U32 {T0}, {T0}, {T1}")
    add64(DW0 + 2, S_W, T0)
    e(f"    R4_S_MOV_B32 {T2}, R_IMM({32 if BF else 2})")
    desc(DW0, DW1, *((128, T2, 16384, 0x07100000) if BF else (2048, T2, 64 * 2048, 0)))
    # activations: rows r0 .., K from 2048 slice
    mul64(DX0 + 2, S_R0, 1 << xb, T0)
    addr64(DX0 + 2, S_X)
    e(f"    R4_S_LSHL_B32 {T1}, {S_SL}, R_IMM({xb - 2})")
    add64(DX0 + 2, DX0 + 2, T1)
    if CX > 1:  # wave 0 loads all the rows of the workgroup, for the whole cluster
        e(f"    R4_S_SUB_CO_U32 {T1}, {S_N}, {S_R0}")
        e(f"    G1250_S_MIN_U32 {T1}, {T1}, S_LIT32, 256")
    desc(DX0, DX1, 128, T1 if CX > 1 else S_NR, 1 << xb, 0x07100000 | ((1 << CX) - 1 if CX > 1 else 0))
    if ROT:  # start in quarter r of the slice: the CUs of an XCD read different columns
        for i, d in enumerate((DW0 + 2, DW0 + 3, DX0 + 2, DX0 + 3)):
            e(f"    R4_S_MOV_B32 {S_SAVE + i}, {d}")
        e(f"    R4_S_LSHR_B32 {T0}, {S_NT}, R_IMM(1)")
        e(f"    R4_S_LSHR_B32 {T1}, {S_NT}, R_IMM(3)")
        e(f"    R4_S_ADD_CO_U32 {T0}, {T0}, {T1}")
        e(f"    R4_S_AND_B32 {S_ROT}, {T0}, R_IMM(3)")
        e(f"    R4_S_LSHL_B32 {S_ROT}, {S_ROT}, R_IMM({3 if BF else 2})")
        if not BF:
            e(f"    R4_S_MOV_B32 {S_IT}, {S_ROT}")  # for the scales
        e(f"    R4_S_LSHL_B32 {T0}, {S_ROT}, R_IMM({7 if BF else 11})")
        add64(DW0 + 2, DW0 + 2, T0)
        e(f"    R4_S_LSHL_B32 {T0}, {S_ROT}, R_IMM(7)")
        add64(DX0 + 2, DX0 + 2, T0)
    e(f"    G1250_S_MUL_I32 {S_LW}, {S_WAVE}, S_LIT32, {WPART // 4}")
    e(f"    G1250_S_MUL_I32 {S_LX}, {S_WAVE}, S_LIT32, {64 * XSTR}")
    addlit(S_LX, S_LX, WPART)
    for t in range(NST):
        tdm(t)
    lanes()
    # LDS addresses
    lit(T0, XSTR)
    e(f"    G1250_V_MUL_LO_U32 5, R_VSRC({V_R}), {T0}")
    e(f"    G1250_V_LSHL_ADD_U32 5, R_VSRC({V_H}), R_IMM({5 if BF else 4}), R_VSRC(5)")
    e(f"    R4_V_MOV_B32_E32 6, R_VSRC({5 if BF else V_L16})")
    e(f"    R4_V_ADD_NC_U32_E32 5, {S_LX}, 5")
    if BF:
        e(f"    R4_V_MOV_B32_E32 {V_AW}, R_VSRC(6)")
        e(f"    R4_V_MOV_B32_E32 {V_AX}, R_VSRC(5)")
        lit(S_STG, 0)
        lit(S_IT, 0)
    for s in range(0 if BF else NST):
        lit(T0, s * STAGE)
        e(f"    R4_V_ADD_NC_U32_E32 {V_AW + s}, {T0}, 6")
        e(f"    R4_V_ADD_NC_U32_E32 {V_AX + s}, {T0}, 5")
    if not BF:
        scales()
    for r in range(256):
        need(ACC + r)
        e(f"    R4_V_MOV_B32_E32 {r}, R_IMM(0)")
    mode0()
    tensorwait(NST - 1)
    e("    G1250_S_BARRIER_SIGNAL R_NEG(1)")
    e("    G1250_S_BARRIER_WAIT 0xffff")
    for x in ds_loads(0):
        ds(x)
    e("    R4_S_WAIT_LOADCNT 0")

    def step(t):
        e(f"    ; K step {t}")
        e("    R4_S_WAIT_DSCNT 0")
        last = t == NSTEP - 1
        if not last:
            signal(t)
            if BF:  # where step t + 1 lies in LDS
                addlit(S_NXT, S_STG, STAGE)
                e(f"    G1250_S_CMP_EQ_U32 {S_NXT}, S_LIT32, {LDS}")
                e(f"    G1250_S_CSELECT_B32 {S_NXT}, R_IMM(0), {S_NXT}")
                mode0()
                e(f"    R4_V_ADD_NC_U32_E32 {V_AW + (t + 1) % 2}, {S_NXT}, 6")
                e(f"    R4_V_ADD_NC_U32_E32 {V_AX + (t + 1) % 2}, {S_NXT}, 5")
        for _ in wmma_row(t, 0):
            pass
        q = []
        if not last:
            e("    G1250_S_BARRIER_WAIT 0xffff")
            if t + NST < NSTEP:
                tdm(t + NST, S_STG if BF else None, later=True)
            q = ds_loads(t + 1)
        for i in range(1, 4):
            for _ in wmma_row(t, i):
                for x in q[:3]:
                    ds(x)
                q = q[3:]
            if CX > 1 and i == 1 and t + NST < NSTEP:
                mode0()
                tdm_x()
        assert not q
        if BF:
            e(f"    R4_S_MOV_B32 {S_STG}, {S_NXT}")

    first = 0
    if BF:  # pairs of steps with tensor loads ahead: a loop, the code stays small
        first = (NSTEP - NST) // 2 * 2
        label(".k")
        step(0)
        step(1)
        e(f"    R4_S_ADD_CO_U32 {S_IT}, {S_IT}, R_IMM(2)")
        e(f"    R4_S_CMP_LT_U32 {S_IT}, R_IMM({first})")
        br("R4_S_CBRANCH_SCC1 .k")
    for t in range(first, NSTEP):
        step(t)
    # ---- partial sums: [group][slice][64 rows of a wave][tile i 8 + j], a tile as its registers lie
    mode0()
    e(f"    R4_S_LSHL_B32 {T0}, {S_GRP}, R_IMM(2)")
    e(f"    R4_S_ADD_CO_U32 {T0}, {T0}, {S_SL}")
    e(f"    R4_S_LSHL_B32 {T0}, {T0}, R_IMM(17)")
    e(f"    R4_S_LSHL_B32 {T1}, {S_WAVE}, R_IMM(15)")
    e(f"    R4_S_ADD_CO_U32 {T0}, {T0}, {T1}")
    add64(B0, S_PART, T0)
    e(VA)
    for k in range(64):
        need(None, V_L16, ACC + 4 * k)
        e(f"    G1250_GLOBAL_STORE_B128 {V_L16}, {4 * k}, {B0}, {k * 512}, M_SCOPE_DEV")
    mode0()
    e("    R4_S_WAIT_STORECNT 0")
    # ---- count in: the last of the 4 slices of these 64 rows and 128 columns adds them up. No wave waits for another one
    e(f"    R4_S_LSHL_B32 {T0}, {S_GRP}, R_IMM(7)")
    e(f"    R4_S_LSHL_B32 {T1}, {S_WAVE}, R_IMM(5)")
    e(f"    R4_S_ADD_CO_U32 {T0}, {T0}, {T1}")
    add64(B1, S_CNT, T0)
    e("    R4_V_MOV_B32_E32 32, R_IMM(1)")
    e("    R4_V_MOV_B32_E32 33, R_IMM(0)")
    e("    R4_S_MOV_B32 S_EXEC_LO, R_IMM(1)")
    e(VA)
    e(f"    G1250_GLOBAL_ATOMIC_ADD_U32 34, 33, 32, {B1}, 0, M_SCOPE_DEV|M_TH(1)")
    e("    R4_S_WAIT_LOADCNT 0")
    e(f"    R4_V_READFIRSTLANE_B32 {S_OLD}, 34")
    e(f"    R4_S_AND_B32 {S_OLD}, {S_OLD}, R_IMM(3)")
    e(f"    R4_S_CMP_EQ_U32 {S_OLD}, R_IMM(3)")
    br("R4_S_CBRANCH_SCC0 .end")
    e(f"    R4_S_LSHL_B32 {T4}, {S_MT}, R_IMM(8)")
    e(f"    R4_S_LSHL_B32 {T5}, {S_WAVE}, R_IMM(6)")
    e(f"    R4_S_ADD_CO_U32 {T4}, {T4}, {T5}               ; first row")
    e(f"    R4_S_CMP_LT_U32 {T4}, {S_N}")
    br("R4_S_CBRANCH_SCC0 .end")
    e("    R4_S_MOV_B32 S_EXEC_LO, R_NEG(1)")
    for q in range(3):  # the other slices: ours ^ 1, ^ 2, ^ 3
        e(f"    R4_S_XOR_B32 {T0}, {S_SL}, R_IMM({q + 1})")
        e(f"    G1250_S_LSHL2_ADD_U32 {T0}, {S_GRP}, {T0}")
        e(f"    R4_S_LSHL_B32 {T0}, {T0}, R_IMM(17)")
        e(f"    R4_S_LSHL_B32 {T1}, {S_WAVE}, R_IMM(15)")
        e(f"    R4_S_ADD_CO_U32 {T0}, {T0}, {T1}")
        add64(PB[q], S_PART, T0)

    def fetch(i):
        """partials of tile row i"""
        for q in range(3):
            for k in range(16):
                need(RED[i][q] + 4 * k, V_L16)
                e(
                    f"    G1250_GLOBAL_LOAD_B128 {lo(RED[i][q] + 4 * k)}, {V_L16}, {PB[q]}, {(16 * i + k) * 512}, M_SCOPE_DEV"
                )
        mode0()

    for i in range(AHEAD):
        fetch(i)
    # output addresses
    e(f"    R4_S_SUB_CO_U32 {T5}, {S_N}, {T4}               ; rows left")
    mx = up and not BF  # MXFP8 output
    mul64(B1, T4, 8192 if mx else 16384, T0)
    addr64(B1, S_Y)
    e(f"    R4_S_LSHL_B32 {T0}, {S_NT}, R_IMM({7 if mx else 8})")
    add64(B1, B1, T0)
    if mx:
        e(f"    R4_V_LSHLREV_B32_E32 20, R_IMM(13), {V_R}")
        e(f"    R4_V_LSHLREV_B32_E32 21, R_IMM(3), {V_H}")
        e("    R4_V_ADD_NC_U32_E32 20, R_VSRC(20), 21")
        e(f"    R4_V_LSHLREV_B32_E32 24, R_IMM(8), {V_R}")
        e(f"    R4_S_LSHL_B32 {T0}, {T4}, R_IMM(8)")
        e(f"    G1250_S_LSHL2_ADD_U32 {T0}, {S_NT}, {T0}")
        add64(S_YS, S_YS, T0)
        quant_const()
    else:
        e(f"    R4_V_LSHLREV_B32_E32 20, R_IMM(14), {V_R}")
        e(f"    R4_V_LSHLREV_B32_E32 21, R_IMM(4), {V_H}")
        e("    R4_V_ADD_NC_U32_E32 20, R_VSRC(20), 21")
    e(f"    R4_V_MOV_B32_E32 {V_0}, R_IMM(0)")
    for i in range(4):
        e(f"    ; rows {16 * i} .. {16 * i + 15}")
        e(
            f"    R4_S_WAIT_LOADCNT {min(62, 48 * (min(4, i + AHEAD) - i - 1))}             ; the later tile rows (the counter ends at 63)"
        )
        for v in range(0, 64, 2):
            a, (r1, r2, r3) = ACC + 64 * i + v, RED[i]
            pk_add(a, a, r1 + v)
            pk_add(r2 + v, r2 + v, r3 + v)
            pk_add(SUM + v, a, r2 + v)
        mode0()
        if i + AHEAD < 4:
            fetch(i + AHEAD)
        e(f"    R4_V_CMP_GT_U32_E32 {T5}, {V_R}               ; lanes of rows < n")
        e("    R4_S_MOV_B32 S_EXEC_LO, S_VCC_LO")
        if i:
            e(VS)
        write_rows(up, mx, i)
        if i < 3:
            e(f"    R4_S_CMP_LT_U32 {T5}, R_IMM(17)")
            br("R4_S_CBRANCH_SCC1 .end")
            e(f"    R4_S_SUB_CO_U32 {T5}, {T5}, R_IMM(16)")
    label(".end")
    e("    R4_S_WAIT_STORECNT 0")
    e("    R4_S_ENDPGM")


conv() if KIND == "conv" else gemm()
e("code_end:")
e("    times 4096 dd 0xBF800000")
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
with open(OUT, "w") as f:
    f.write("\n".join(out) + "\n")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../.."))
subprocess.run(
    [
        sys.executable,
        f"{ROOT}/toolchain/verify/g1250_hazard_fix.py",
        OUT,
        "--",
        "-w-unknown-warning",
        f"-I{ROOT}/toolchain/isa/",
    ],
    check=True,
)
