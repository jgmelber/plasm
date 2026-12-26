#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""gen_moe_fused.py: routed-expert up and down GEMM (64-row tiles) in one dispatch, written to serve/kernels.

Same math as ergo_moe_{up,dn}_m64_n256_k256_df (MXFP4 weights, MXFP8 activations, relu^2 -> MXFP8, BF16 down output).
What is different:
  tasks    a workgroup runs one task: column block c of tile t, first the up pass of all tiles (16 blocks), then the down pass
           (32 blocks). n = tiles, from meta[0]; workgroups past the last task end at once.
  rows     the rows of a tile are packed; a tile with 1, 2 or 3 blocks of 16 rows costs 1/4, 2/4 or 3/4 of the WMMAs:
             4 blocks  every wave 32 rows x 128 columns
             3 blocks  two waves 32 x 128, two waves 16 x 128 (which two: alternates with the column block)
             2 blocks  every wave 16 x 128
             1 block   every wave 16 x 64
           Output rows of empty blocks are not written.
  order    down tasks wait for their tile's up tasks by polling flags that hold the epoch (as gen_moe_df.py): every wave of
           an up task stores the epoch to F[4 * task + wave] behind its device-scope output stores. All up tasks are taken
           before any down task, so waiting cannot deadlock.
Two images are committed: k_cb_moe_fused_m64_ergo (no options) and k_cb_moe_fused_m64_c4_ergo (--inter=2 --mc). Options (the .inc tells
the caller the tile group and the cluster size):
  --inter=N  neighbouring workgroups take the same column block of 2^N consecutive tiles; the grid covers whole groups of tiles.
  --mc       with --inter: dispatch in clusters of 2^N workgroups. Wave 0 loads the weights with a multicast mask of the
             cluster's tiles that hold the same expert, so they share one read. Before each stage it waits on the cluster barrier
             (nobody reads that stage any more), and once more at the end (no load into this LDS is left). Correct, but 5-20 us
             slower than the plain image on every table timed (512 to 2,042 rows).
  --thw=, --thx=  cache hint of the weight and activation loads (TH_NT, TH_HT).
  --wide     two tiles of one expert run as 128 rows x 128 columns (slower than two tasks where measured).
  --claim    workgroups take task after task from a counter in F (not wired).
The caller's rules are those of gen_moe_df.py: the epoch differs from every value left in F, and a full barrier with an
acquire lies between the last reads of the up output (the layer before) and this dispatch.

Launch: block 128, LDS and kernarg size in the .inc, grid G workgroups (3 a CU are resident).
Kernarg: +00 mid +08 mid scales +10 x +18 x scales +20 up W +28 up W scales +30 tile_local_e +38 tile_tok_ids +40 meta
         +48 u32 G +4C u32 rows of x +50 F +58 u32 epoch +60 y +70 mid +78 mid scales +80 down W +88 down W scales"""

import os
import subprocess
import sys

ERGO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.abspath(os.path.join(ERGO, "../../../../toolchain"))
NAME = "moe_fused_m64"
KARG = 144

BM, BN, BK = 64, 256, 256
PK_W = BK // 2 * 16  # bytes of 16 columns x BK
W_BYTES = BN // 16 * PK_W
X_STR, SBK = BK + 16, BK // 32
WS_STR = BK + 16


class Lay:
    """LDS stage of a task of bm rows x bn columns: weights, activations, weight scales, activation scales; a wave loads a quarter."""

    def __init__(self, bm, bn):
        self.pw, self.wsw, self.xw = bn // 64, bn // 128, bm // 4  # rows of 16 columns, of 32 columns, x rows a wave
        self.x = bn // 16 * PK_W
        self.ws = self.x + bm * X_STR
        self.xs = self.ws + bn // 32 * WS_STR - 16
        self.end = self.xs + bm * SBK


NARROW, WIDE = Lay(64, 256), Lay(128, 128)
STAGE = max(NARROW.end, WIDE.end)
CLAIM = "--claim" in sys.argv  # workgroups stay and take task after task from a counter
INTER = next(
    (int(x[8:]) for x in sys.argv if x.startswith("--inter=")), 0
)  # log2 of the tiles whose equal column blocks are neighbours
MC = "--mc" in sys.argv  # clusters of 2^INTER workgroups: tiles of one expert share each weight read
NAME += "" if not MC else f"_c{1 << INTER}"
NAME, PFX = f"k_cb_{NAME}_ergo", NAME.upper()
THW, THX = (
    next((x[6:] for x in sys.argv if x.startswith(f"--{k}=")), "DEFAULT") for k in ("thw", "thx")
)  # cache hints of the loads
BASE = 16 if CLAIM else 0  # LDS word 0: the workgroup's next task
LDS = BASE + 2 * STAGE

W_REG, W2_REG, X_REG, WS_REG, XS_REG, ACC = 16, 192, 80, 112, 116, 128
WS2 = 12  # one-block paths: scales of the second K half
V_W, V_X, V_WS, V_XS = (118, 119), (120, 121), (122, 123), (124, 125)

S_TASK = 2
S_Y, S_YS, S_X, S_XS, S_W, S_WS = 4, 6, 8, 10, 12, 14
S_TILEE, S_TT, S_META, S_STEP, S_NX = 16, 18, 20, 22, 23
S_WAVE, S_WM, S_WN, S_TILE, S_PID, S_EXPT, S_KI, S_N = 24, 25, 26, 27, 28, 29, 30, 31
S_DW0, S_DW1, S_DX0, S_DX1, S_DS0, S_DS1 = 32, 36, 44, 48, 56, 60
S_LW, S_LX, S_PATH, S_LWS = 68, 69, 70, 71
T0, T1, T2, T3 = 72, 73, 74, 75
S_ROWB, S_COLB = 78, 3
S_IDX, S_F, S_EPOCH, S_RB = 80, 96, 98, 99
S_XSN, S_XON, S_CB = 79, 104, 105
S_SH, S_MASK, S_WL = 22, 102, 103  # wave 0 of a cluster that shares reads; workgroups that share mine; I load weights
S_IDX2 = (8, 12, 16, 100)  # wide up tasks: row ids 16..31 of the wave (over used-up pointers)

VA0 = "    G1250_S_WAIT_ALU 0x0f9f"
VM0 = "    G1250_S_WAIT_ALU 0xff83"
out = []


def e(*lines):
    out.extend("    " + x if not x.startswith((" ", ".", ";")) else x for x in lines)


def lit(s, v):
    e(f"R4_S_MOV_B32_LIT {s}, {v}")


def add64(d, a, lo, hi="R_IMM(0)"):
    e(f"R4_S_ADD_CO_U32 {d}, {a}, {lo}", f"R4_S_ADD_CO_CI_U32 {d + 1}, {a + 1}, {hi}")


def mul64_add(d, s, c):
    """s[d:d+1] += s * c"""
    lit(T0, c)
    e(f"G1250_S_MUL_HI_U32 {T1}, {s}, {T0}", f"R4_S_MUL_I32 {T2}, {s}, {T0}")
    add64(d, d, T2, T1)


def desc_base(d, a, off):
    """TDM address descriptor: base s[a:a+1] + s[off]"""
    add64(d + 2, a, off)
    lit(T0, 0x01FFFFFF)
    e(f"R4_S_AND_B32 {d + 3}, {d + 3}, {T0}")
    lit(T0, 0x80000000)
    e(f"R4_S_OR_B32 {d + 3}, {d + 3}, {T0}")


def desc_shape(d, dw0, row, rows, width):
    for i, v in enumerate((dw0, (row << 16) & 0xFFFFFFFF, rows << 16 | row >> 16, width << 16, rows, row, 0, 0)):
        lit(d + i, v)


def cluster_signal():
    e("G1250_S_BARRIER_SIGNAL 0xC3")


def cluster_wait():
    e("G1250_S_BARRIER_WAIT 0xfffd")


def claim(skip):
    """Wave 0, lane 0: v127 = F[counter]++ (not waited for)."""
    e(
        f"R4_S_CMP_EQ_U32 {S_WAVE}, R_IMM(0)",
        f"R4_S_CBRANCH_SCC0 {skip}",
        f"R4_S_ADD_CO_U32 {T2}, {S_F}, {S_STEP}",
        f"R4_S_ADD_CO_CI_U32 {T3}, {S_F + 1}, R_IMM(0)",
        "R4_S_MOV_B32 S_EXEC_LO, R_IMM(1)",
        "R4_V_MOV_B32_E32 126, R_IMM(1)",
        VA0,
        f"G1250_GLOBAL_ATOMIC_ADD_U32 127, 0, 126, {T2}, 0, M_SCOPE_DEV|M_TH(1)",
        "R4_S_MOV_B32 S_EXEC_LO, R_NEG(1)",
    )


def take():
    """All waves: s[S_TASK] = the claimed task, by LDS word 0."""
    e(
        f"R4_S_CMP_EQ_U32 {S_WAVE}, R_IMM(0)",
        "R4_S_CBRANCH_SCC0 .take",
        "R4_S_WAIT_LOADCNT 0",
        "R4_S_MOV_B32 S_EXEC_LO, R_IMM(1)",
        VA0,
        "R4_DS_STORE_B32 0, 127, 0",
        "R4_S_WAIT_DSCNT 0",
        "R4_S_MOV_B32 S_EXEC_LO, R_NEG(1)",
        ".take:",
        "G1250_S_BARRIER_SIGNAL R_NEG(1)",
        "G1250_S_BARRIER_WAIT 0xffff",
        "R4_V_MOV_B32_E32 126, R_IMM(0)",
        VA0,
        "R4_DS_LOAD_B32 127, 126, 0",
        "R4_S_WAIT_DSCNT 0",
        f"R4_V_READFIRSTLANE_B32 {S_TASK}, 127",
    )


class Pass:
    """One direction and tile shape: code from the task's entry to its flags or its last store."""

    def __init__(self, up, lay):
        self.up, self.lay, self.wide = up, lay, lay is WIDE
        self.d = "u" if up else "d"
        self.p = self.d + ("w" if self.wide else "n")
        self.N, self.K = (4096, 8192) if up else (8192, 4096)
        self.NK, self.nb = self.K // BK, self.N // BN

    # ---- loads into LDS stage st: weights and weight scales, then (poll) the activations
    def tdm(self, st, tag, poll=False):
        skip = f".{self.p}_xs{tag}{st}"
        lit(T0, BASE + st * STAGE)
        if tag != "p":  # the last stage's loads have landed: their address registers are free
            e("G1250_S_WAIT_XCNT 0", f"G1250_V_ADD_NC_U64_E32 8, R_IMM({SBK}), 8")
        e(f"R4_V_ADD_NC_U32_E32 11, {T0}, 7")
        if MC:  # nobody in the cluster reads stage st any more
            e(f"R4_S_CMP_EQ_U32 {S_SH}, R_IMM(0)", f"R4_S_CBRANCH_SCC1 .{self.p}_cb{tag}{st}")
            cluster_signal()
            cluster_wait()
            e(
                f".{self.p}_cb{tag}{st}:",
                f"R4_S_CMP_EQ_U32 {S_WL}, R_IMM(0)",
                f"R4_S_CBRANCH_SCC1 .{self.p}_nw{tag}{st}",
            )
        e(f"R4_S_ADD_CO_U32 {S_DW0 + 1}, {S_LW}, {T0}", f"G1250_TENSOR_LOAD_TO_LDS {S_DW0}, {S_DW1}, TDM_FLAG_{THW}")
        lit(T1, PK_W)
        add64(S_DW0 + 2, S_DW0 + 2, T1)
        lit(T1, BK)
        e(f"R4_S_ADD_CO_U32 {S_DS0 + 1}, {S_LWS}, {T0}", f"G1250_TENSOR_LOAD_TO_LDS {S_DS0}, {S_DS1}, TDM_FLAG_{THW}")
        add64(S_DS0 + 2, S_DS0 + 2, T1)
        if MC:
            e(f".{self.p}_nw{tag}{st}:")
            lit(T1, BK)
        if poll:
            self.poll()
        e(f"R4_S_CMP_EQ_U32 {S_XON}, R_IMM(0)", f"R4_S_CBRANCH_SCC1 {skip}")  # no rows for this wave to load
        e(f"R4_S_ADD_CO_U32 {S_DX0 + 1}, {S_LX}, {T0}")
        if self.up:
            idx = (S_IDX, S_IDX + 4, S_IDX + 8, S_IDX + 12) + (S_IDX2 if self.wide else ())
            for k in range(0, len(idx), 2):
                if k:
                    lit(T3, 8 * X_STR)
                    e(f"R4_S_ADD_CO_U32 {S_DX0 + 1}, {S_DX0 + 1}, {T3}")
                e(f"G1250_TENSOR_LOAD_TO_LDS_D4 {S_DX0}, {S_DX1}, {idx[k]}, {idx[k + 1]}, TDM_FLAG_{THX}")
        else:
            e(f"G1250_TENSOR_LOAD_TO_LDS {S_DX0}, {S_DX1}, TDM_FLAG_{THX}")
        add64(S_DX0 + 2, S_DX0 + 2, T1)
        e(f"R4_S_CMP_LT_U32 {S_WAVE}, {S_XSN}", f"R4_S_CBRANCH_SCC0 {skip}")
        e(VA0, "G1250_GLOBAL_LOAD_ASYNC_TO_LDS_B64 11, 8, S_NULL, 0", f"{skip}:")

    def poll(self):
        """Wait until the flags of the task's rows (64 words a tile) hold the epoch."""
        w = 4 if self.wide else 2  # words a lane
        e(
            f"R4_S_LSHL_B32 {T2}, {S_TILE}, R_IMM(8)",
            f"R4_V_LSHLREV_B32_E32 20, R_IMM({w // 2 + 2}), 0",
            f"R4_V_ADD_NC_U32_E32 20, {T2}, 20",
            VA0,
            f".{self.p}_poll:",
            f"G1250_GLOBAL_LOAD_B{32 * w} 16, 20, {S_F}, 0, M_SCOPE_DEV",
            "G1250_S_WAIT_LOADCNT 0",
        )
        for i in range(w):
            e(f"G1250_V_XOR_B32_E32 {16 + i}, {S_EPOCH}, {16 + i}")
        for i in range(1, w):
            e(f"G1250_V_OR_B32_E32 16, R_VSRC(16), {16 + i}")
        e("G1250_V_CMP_NE_U32_E32 R_IMM(0), 16", VA0, f"R4_S_CBRANCH_VCCNZ .{self.p}_poll")

    # ---- entry: s[T0] = task within the pass -> tile, expert; two tiles of one expert at (even, odd) places make a wide pair
    def enter(self, wide_label):
        up, d, nb = self.up, self.d, self.nb
        lnb = nb.bit_length() - 1
        e(
            f".{d}_task:",
            f"R4_S_LSHR_B32 {S_PID}, {T0}, R_IMM({INTER})",
            f"R4_S_AND_B32 {S_PID}, {S_PID}, R_IMM({nb - 1})",
            f"R4_S_LSHR_B32 {S_TILE}, {T0}, R_IMM({lnb + INTER})",
            f"R4_S_LSHL_B32 {S_TILE}, {S_TILE}, R_IMM({INTER})",
            f"R4_S_AND_B32 {T0}, {T0}, R_IMM({(1 << INTER) - 1})",
            *((f"R4_S_MOV_B32 76, {S_TILE}",) if MC else ()),
            f"R4_S_ADD_CO_U32 {S_TILE}, {S_TILE}, {T0}",
        )
        if MC:
            self.cluster()
        e(f"R4_S_CMP_LT_U32 {S_TILE}, {S_N}", f"R4_S_CBRANCH_SCC0 {f'.{d}_idle' if MC else '.next'}")
        if up:  # its flags
            e(f"R4_S_LSHL_B32 {S_TASK}, {S_TILE}, R_IMM({lnb})", f"R4_S_ADD_CO_U32 {S_TASK}, {S_TASK}, {S_PID}")
        e(
            f"R4_S_LOAD_B256 {S_Y}, 0, {0 if up else 0x60}",
            f"R4_S_LOAD_B128 {S_W}, 0, {0x20 if up else 0x80}",
            f"R4_S_LOAD_B128 {S_TILEE}, 0, 0x30",
            "R4_S_WAIT_KMCNT 0",
            f"G1250_S_XOR_B32 {S_PATH}, {S_TILE}, R_IMM(1)",
            f"R4_S_LSHL_B32 {T0}, {S_TILE}, R_IMM(2)",
        )
        add64(T2, S_TILEE, T0)
        e(f"R4_S_LOAD_B32 {S_EXPT}, {T2}, 0", f"R4_S_LSHL_B32 {T0}, {S_PATH}, R_IMM(2)")
        add64(T2, S_TILEE, T0)
        e(f"R4_S_LOAD_B32 76, {T2}, 0", "R4_S_WAIT_KMCNT 0")
        if MC:  # mask of the tiles in the cluster with my expert, 0 if only mine
            e(f"R4_S_MOV_B32 {S_MASK}, R_IMM(0)")
            for j in reversed(range(1 << INTER)):
                e(
                    f"R4_S_LSHL_B32 {S_MASK}, {S_MASK}, R_IMM(1)",
                    f"R4_S_CMP_EQ_U32 {S_IDX + j}, {S_EXPT}",
                    f"R4_S_ADD_CO_CI_U32 {S_MASK}, {S_MASK}, R_IMM(0)",
                )
            e(
                f"R4_S_SUB_CO_U32 {T0}, {S_MASK}, R_IMM(1)",
                f"R4_S_AND_B32 {T0}, {T0}, {S_MASK}",
                f"G1250_S_CSELECT_B32 {S_MASK}, {S_MASK}, R_IMM(0)",
                f"R4_S_CMP_EQ_U32 {S_WAVE}, R_IMM(0)",
                f"G1250_S_CSELECT_B32 {S_WL}, R_IMM(1), R_IMM(0)",
                f"R4_S_CMP_EQ_U32 {S_MASK}, R_IMM(0)",
                f"G1250_S_CSELECT_B32 {S_WL}, R_IMM(1), {S_WL}",
            )
        if wide_label:
            e(
                f"R4_S_CMP_LT_U32 {S_PATH}, {S_N}",
                f"R4_S_CBRANCH_SCC0 .{d}n_setup",
                f"R4_S_CMP_EQ_U32 76, {S_EXPT}",
                f"R4_S_CBRANCH_SCC1 .{d}w_setup",
            )

    def cluster(self):
        """s[S_IDX..] = experts of the cluster's tiles (from tile s76), S_SH != 0 in wave 0 if two of them are equal. A workgroup
        without a tile takes part in the cluster barriers of a cluster that shares reads."""
        C = 1 << INTER
        e(f"R4_S_LOAD_B128 {S_TILEE}, 0, 0x30", "R4_S_WAIT_KMCNT 0", f"R4_S_LSHL_B32 {T0}, 76, R_IMM(2)")
        add64(T2, S_TILEE, T0)
        e(f"R4_S_LOAD_B{32 * C} {S_IDX}, {T2}, 0", "R4_S_WAIT_KMCNT 0", f"R4_S_MOV_B32 {S_SH}, R_IMM(0)")
        for j in range(C):
            e(
                f"R4_S_ADD_CO_U32 {T0}, 76, R_IMM({j})",
                f"R4_S_CMP_LT_U32 {T0}, {S_N}",
                f"G1250_S_CSELECT_B32 {S_IDX + j}, {S_IDX + j}, R_NEG({j + 1})",
            )
        for j in range(1, C):
            for k in range(j):
                e(f"R4_S_CMP_EQ_U32 {S_IDX + j}, {S_IDX + k}", f"R4_S_ADD_CO_CI_U32 {S_SH}, {S_SH}, R_IMM(0)")
        e(f"R4_S_CMP_EQ_U32 {S_WAVE}, R_IMM(0)", f"G1250_S_CSELECT_B32 {S_SH}, {S_SH}, R_IMM(0)")

    def idle(self):
        d = self.d
        e(
            f".{d}_idle:",
            f"R4_S_CMP_EQ_U32 {S_SH}, R_IMM(0)",
            "R4_S_CBRANCH_SCC1 .end",
            f"R4_S_MOV_B32 {S_KI}, R_IMM({self.NK + 1})",
            f".{d}_idle_k:",
        )
        cluster_signal()
        cluster_wait()
        e(
            f"R4_S_SUB_CO_U32 {S_KI}, {S_KI}, R_IMM(1)",
            f"R4_S_CMP_EQ_U32 {S_KI}, R_IMM(0)",
            f"R4_S_CBRANCH_SCC0 .{d}_idle_k",
            "R4_S_BRANCH .end",
        )

    # ---- rows, wave roles, descriptors, LDS addresses
    def setup(self):
        up, p, lay, wide = self.up, self.p, self.lay, self.wide
        e(f".{p}_setup:")
        if wide:  # task -> tile pair and block of 128 columns
            e(
                f"R4_S_AND_B32 {T0}, {S_TILE}, R_IMM(1)",
                f"R4_S_LSHL_B32 {T0}, {T0}, R_IMM({self.nb.bit_length() - 1})",
                f"R4_S_ADD_CO_U32 {S_PID}, {S_PID}, {T0}",
                f"R4_S_AND_B32 {T0}, {S_TILE}, R_IMM(1)",
                f"R4_S_SUB_CO_U32 {S_TILE}, {S_TILE}, {T0}",
            )
        e(f"R4_S_LSHL_B32 {S_CB}, {S_PID}, R_IMM({3 if wide else 4})")  # first block of 16 columns
        e(f"R4_S_LSHL_B32 {T0}, {S_TILE}, R_IMM(8)")
        add64(100, S_TT, T0)  # s[100:101] = the rows' ids
        probe = (76, 77, S_PATH)
        for i, r in enumerate(probe):
            e(f"R4_S_LOAD_B32 {r}, 100, {(256 if wide else 0) + 64 * (i + 1)}")
        if up:
            e(f"R4_S_LSHL_B32 {T0}, {S_WAVE}, R_IMM({7 if wide else 6})")
            add64(T2, 100, T0)
            e(f"R4_S_LOAD_B256 {S_IDX}, {T2}, 0", f"R4_S_LOAD_B256 {S_IDX + 8}, {T2}, 32")
        e("R4_S_WAIT_KMCNT 0", f"R4_S_MOV_B32 {S_RB}, R_IMM({5 if wide else 1})")  # blocks of 16 rows that hold a row
        for r in probe:
            e(f"G1250_S_CMP_GE_I32 {r}, R_IMM(0)", f"R4_S_ADD_CO_CI_U32 {S_RB}, {S_RB}, R_IMM(0)")
        e(
            f"R4_S_ADD_CO_U32 {S_XSN}, {S_RB}, R_IMM(1)",
            f"R4_S_LSHR_B32 {S_XSN}, {S_XSN}, R_IMM(1)",  # ... of 32 rows
            f"R4_S_CMP_LT_U32 {S_WAVE}, {S_XSN if wide else S_RB}",
            f"G1250_S_CSELECT_B32 {S_XON}, R_IMM(1), R_IMM(0)",
        )
        if up:
            self.clamp(range(S_IDX, S_IDX + 16))
        if wide:
            e(
                f"R4_S_ADD_CO_U32 {T0}, {S_WAVE}, {S_PID}",
                f"R4_S_AND_B32 {T0}, {T0}, R_IMM(3)",
                f"R4_S_LSHL_B32 {S_ROWB}, {T0}, R_IMM(1)",
                f"R4_S_MOV_B32 {S_COLB}, R_IMM(0)",
                f"R4_S_MOV_B32 {S_PATH}, R_IMM(0)",
                f"R4_S_ADD_CO_U32 {T0}, {S_ROWB}, R_IMM(1)",
                f"R4_S_CMP_LT_U32 {T0}, {S_RB}",
                f"R4_S_CBRANCH_SCC1 .{p}_roles",
                f"R4_S_MOV_B32 {S_PATH}, R_IMM(1)",
                f"R4_S_CMP_LT_U32 {S_ROWB}, {S_RB}",
                f"R4_S_CBRANCH_SCC1 .{p}_roles",
                f"R4_S_MOV_B32 {S_PATH}, R_IMM(3)",
                f".{p}_roles:",
            )
        else:
            e(
                f"R4_S_LSHR_B32 {S_WM}, {S_WAVE}, R_IMM(1)",
                f"R4_S_AND_B32 {T0}, {S_PID}, R_IMM(1)",
                f"G1250_S_XOR_B32 {S_WM}, {S_WM}, {T0}",
                f"R4_S_AND_B32 {S_WN}, {S_WAVE}, R_IMM(1)",
                f"R4_S_LSHL_B32 {S_COLB}, {S_WN}, R_IMM(3)",
                f"R4_S_LSHL_B32 {S_ROWB}, {S_WM}, R_IMM(1)",
                f"R4_S_MOV_B32 {S_PATH}, R_IMM(0)",
                f"R4_S_CMP_EQ_U32 {S_RB}, R_IMM(4)",
                f"R4_S_CBRANCH_SCC1 .{p}_roles",
                f"R4_S_MOV_B32 {S_PATH}, {S_WM}",
                f"R4_S_CMP_EQ_U32 {S_RB}, R_IMM(3)",
                f"R4_S_CBRANCH_SCC1 .{p}_roles",
                f"R4_S_MOV_B32 {S_PATH}, R_IMM(1)",
                f"R4_S_MOV_B32 {S_ROWB}, {S_WM}",
                f"R4_S_CMP_EQ_U32 {S_RB}, R_IMM(2)",
                f"R4_S_CBRANCH_SCC1 .{p}_roles",
                f"R4_S_MOV_B32 {S_PATH}, R_IMM(2)",
                f"R4_S_MOV_B32 {S_ROWB}, R_IMM(0)",
                f"R4_S_LSHL_B32 {T0}, {S_WM}, R_IMM(2)",
                f"R4_S_ADD_CO_U32 {S_COLB}, {S_COLB}, {T0}",
                f".{p}_roles:",
            )
        mul64_add(S_W, S_EXPT, self.N * self.K // 2)
        mul64_add(S_WS, S_EXPT, self.N * self.K // 32)
        # weights: rows of 16 columns
        lit(T0, lay.pw)
        e(f"R4_S_MUL_I32 {T1}, {S_WAVE}, {T0}", f"R4_S_ADD_CO_U32 {T1}, {T1}, {S_CB}")
        lit(T0, self.K * 8)
        e(f"R4_S_MUL_I32 {T1}, {T1}, {T0}", f"R4_S_MOV_B32 {S_DW0}, R_IMM(1)")
        desc_base(S_DW0, S_W, T1)
        desc_shape(S_DW1, 0, self.K * 8, lay.pw, PK_W)
        lit(T0, lay.pw * PK_W)
        e(f"R4_S_MUL_I32 {S_LW}, {S_WAVE}, {T0}")
        # weight scales: rows of 32 columns
        lit(T0, lay.wsw)
        e(
            f"R4_S_MUL_I32 {T1}, {S_WAVE}, {T0}",
            f"R4_S_LSHR_B32 {T2}, {S_CB}, R_IMM(1)",
            f"R4_S_ADD_CO_U32 {T1}, {T1}, {T2}",
        )
        lit(T0, self.K)
        e(f"R4_S_MUL_I32 {T1}, {T1}, {T0}", f"R4_S_MOV_B32 {S_DS0}, R_IMM(1)")
        desc_base(S_DS0, S_WS, T1)
        desc_shape(S_DS1, 0x07500000, self.K, lay.wsw, BK)
        lit(T0, lay.wsw * WS_STR)
        lit(T1, lay.ws)
        e(f"R4_S_MUL_I32 {S_LWS}, {S_WAVE}, {T0}", f"R4_S_ADD_CO_U32 {S_LWS}, {S_LWS}, {T1}")
        if MC:  # wave 0 loads the whole stage for the workgroups in the mask
            e(
                f"R4_S_CMP_EQ_U32 {S_MASK}, R_IMM(0)",
                f"R4_S_CBRANCH_SCC1 .{p}_own",
                f"R4_S_MOV_B32 {S_DW1}, {S_MASK}",
                f"R4_S_OR_B32 {S_DS1}, {S_DS1}, {S_MASK}",
            )
            for dd, row, rows in ((S_DW1, self.K * 8, 4 * lay.pw), (S_DS1, self.K, 4 * lay.wsw)):
                lit(dd + 2, rows << 16 | row >> 16)
                lit(dd + 4, rows)
            e(f".{p}_own:")
        # activations
        lit(T0, lay.xw * X_STR)
        lit(T1, lay.x)
        e(f"R4_S_MUL_I32 {S_LX}, {S_WAVE}, {T0}", f"R4_S_ADD_CO_U32 {S_LX}, {S_LX}, {T1}")
        if up:
            lit(S_DX0, 0xC0000001)  # gather by row id
            e(f"R4_S_MOV_B32 {T1}, R_IMM(0)")
            desc_base(S_DX0, S_X, T1)
            lit(S_DX1, 0x07500000)
            lit(S_DX1 + 1, self.K << 16)
            e(f"R4_S_LSHL_B32 {S_DX1 + 2}, {S_NX}, R_IMM(16)", f"R4_S_LSHR_B32 {T0}, {S_NX}, R_IMM(16)")
            lit(T1, BK << 16)
            e(f"R4_S_OR_B32 {S_DX1 + 3}, {T0}, {T1}", f"R4_S_MOV_B32 {S_DX1 + 4}, R_IMM(8)")
            lit(S_DX1 + 5, self.K)
            e(f"R4_S_MOV_B32 {S_DX1 + 6}, R_IMM(0)", f"R4_S_MOV_B32 {S_DX1 + 7}, R_IMM(0)")
        else:
            e(f"R4_S_LSHL_B32 {T1}, {S_TILE}, R_IMM(6)")
            lit(T0, lay.xw)
            e(f"R4_S_MUL_I32 {T2}, {S_WAVE}, {T0}", f"R4_S_ADD_CO_U32 {T1}, {T1}, {T2}")
            lit(T0, self.K)
            e(f"R4_S_MUL_I32 {T1}, {T1}, {T0}", f"R4_S_MOV_B32 {S_DX0}, R_IMM(1)")
            desc_base(S_DX0, S_X, T1)
            desc_shape(S_DX1, 0x07500000, self.K, lay.xw, BK)
        # activation scales: v[8:9] = address of row 32 * wave + lane, v7 = its LDS offset in a stage
        e(f"R4_S_CMP_LT_U32 {S_WAVE}, {S_XSN}", f"R4_S_CBRANCH_SCC0 .{p}_xs0")
        if up:
            e(f"R4_S_LSHL_B32 {T0}, {S_WAVE}, R_IMM(7)")
            add64(T2, 100, T0)
            e(
                "R4_V_LSHLREV_B32_E32 10, R_IMM(2), 0",
                VA0,
                f"G1250_GLOBAL_LOAD_B32 10, 10, {T2}, 0",
                "R4_S_WAIT_LOADCNT 0",
                "G1250_V_MAX_I32_E32 10, R_IMM(0), 10",
                "R4_V_LSHLREV_B32_E32 12, R_IMM(8), 10",
                "R4_V_LSHRREV_B32_E32 13, R_IMM(24), 10",
                f"R4_V_MOV_B32_E32 8, {S_XS}",
                f"R4_V_MOV_B32_E32 9, {S_XS + 1}",
                "G1250_V_ADD_NC_U64_E32 8, R_VSRC(8), 12",
            )
        else:
            e(
                f"R4_S_LSHL_B32 {T1}, {S_TILE}, R_IMM(1)",
                f"R4_S_ADD_CO_U32 {T1}, {T1}, {S_WAVE}",
                f"R4_S_LSHL_B32 {T1}, {T1}, R_IMM(12)",
            )
            add64(T2, S_XS, T1)  # 32 rows x K / 32 bytes
            e(
                "R4_V_LSHLREV_B32_E32 12, R_IMM(7), 0",
                "R4_V_MOV_B32_E32 13, R_IMM(0)",
                f"R4_V_MOV_B32_E32 8, {T2}",
                f"R4_V_MOV_B32_E32 9, {T3}",
                "G1250_V_ADD_NC_U64_E32 8, R_VSRC(8), 12",
            )
        e(f"R4_S_LSHL_B32 {T0}, {S_WAVE}, R_IMM(8)")
        lit(T1, lay.xs)
        e(
            f"R4_S_ADD_CO_U32 {T0}, {T0}, {T1}",
            "R4_V_LSHLREV_B32_E32 7, R_IMM(3), 0",
            f"R4_V_ADD_NC_U32_E32 7, {T0}, 7",
            f".{p}_xs0:",
        )
        # LDS read addresses of the wave's blocks, both stages
        lit(T0, PK_W)
        e(
            f"R4_S_MUL_I32 {T0}, {S_COLB}, {T0}",
            "R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0",
            f"R4_V_ADD_NC_U32_E32 3, {T0}, 3",
        )
        lit(T0, 16 * X_STR)
        lit(T1, X_STR)
        lit(T2, lay.x)
        e(
            f"R4_S_MUL_I32 {T0}, {S_ROWB}, {T0}",
            f"R4_S_ADD_CO_U32 {T0}, {T0}, {T2}",
            f"R4_V_MUL_LO_U32 4, R_VSRC(1), {T1}",
            "R4_V_LSHLREV_B32_E32 11, R_IMM(4), 2",
            "R4_V_ADD_NC_U32_E32 4, R_VSRC(4), 11",
            f"R4_V_ADD_NC_U32_E32 4, {T0}, 4",
        )
        lit(T0, WS_STR // 2)
        lit(T1, lay.ws)
        e(
            f"R4_S_MUL_I32 {T0}, {S_COLB}, {T0}",
            f"R4_S_ADD_CO_U32 {T0}, {T0}, {T1}",
            "R4_V_LSHLREV_B32_E32 5, R_IMM(2), 0",
            f"R4_V_ADD_NC_U32_E32 5, {T0}, 5",
        )
        lit(T1, lay.xs)
        e(
            f"R4_S_LSHL_B32 {T0}, {S_ROWB}, R_IMM({(16 * SBK).bit_length() - 1})",
            f"R4_S_ADD_CO_U32 {T0}, {T0}, {T1}",
            "R4_V_LSHLREV_B32_E32 6, R_IMM(3), 1",
            f"R4_V_ADD_NC_U32_E32 6, {T0}, 6",
        )
        for st in range(2):
            lit(T0, BASE + st * STAGE)
            for v, r in ((V_W, 3), (V_X, 4), (V_WS, 5), (V_XS, 6)):
                e(f"R4_V_ADD_NC_U32_E32 {v[st]}, {T0}, {r}")
        for r in range(ACC, ACC + 128):
            e(f"R4_V_MOV_B32_E32 {r}, R_IMM(0)")
        if up and wide:  # row ids 16..31 of the wave
            e(f"R4_S_LSHL_B32 {T0}, {S_WAVE}, R_IMM(7)")
            add64(T2, 100, T0)
            for i, r in enumerate(S_IDX2):
                e(f"R4_S_LOAD_B128 {r}, {T2}, {64 + 16 * i}")
            e("R4_S_WAIT_KMCNT 0")
            self.clamp([r + i for r in S_IDX2 for i in range(4)])
        self.tdm(0, "p", poll=not up)
        e(
            VA0,
            "G1250_S_WAIT_TENSORCNT 0",
            "G1250_S_WAIT_ASYNCCNT 0",
            "G1250_S_BARRIER_SIGNAL R_NEG(1)",
            "G1250_S_BARRIER_WAIT 0xffff",
        )
        paths = [k for k, _, _ in self.paths()]
        e(f"R4_S_MOV_B32 {S_KI}, R_IMM(0)")
        for k in paths[:-1]:
            e(f"R4_S_CMP_EQ_U32 {S_PATH}, R_IMM({k})", f"R4_S_CBRANCH_SCC1 .{p}{k}_k0")
        e(f"R4_S_BRANCH .{p}{paths[-1]}_k0")

    def clamp(self, regs):
        """Empty rows: a row id outside the descriptor's range reads as 0."""
        for r in regs:
            e(f"G1250_S_CMP_LT_I32 {r}, R_IMM(0)", f"G1250_S_CSELECT_B32 {r}, {S_NX}, {r}")

    def paths(self):
        """(path, blocks of 16 rows, blocks of 16 columns) a wave computes; path 3 only loads"""
        return ((0, 2, 8), (1, 1, 8), (3, 0, 0)) if self.wide else ((0, 2, 8), (1, 1, 8), (2, 1, 4))

    # ---- K loop of one path: mi blocks of 16 rows x nj blocks of 16 columns a wave
    def wmma(self, acc, w, x, ws, xs, row1, reuse):
        mods = [m for m, on in (("WS_A_SCALE_ROW1", row1), (f"WS_{reuse}_REUSE", reuse)) if on]
        e(
            f"G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 {acc}, R_VSRC({w}), R_VSRC({x}), R_VSRC({acc}), R_VSRC({ws}), R_VSRC({xs}), "
            f"WMMA_A_FMT(MATRIX_FMT_FP4), {'|'.join(mods) or 0}"
        )

    def ds_w(self, st, j, kh, reg):
        for h in range(2):
            e(f"R4_DS_LOAD_B128 {reg + 8 * j + 4 * h}, {V_W[st]}, {j * PK_W + kh * 1024 + h * 512}")

    def ds_x(self, st, i, kh, reg):
        for h in range(4):
            e(f"R4_DS_LOAD_B128 {reg + 4 * h}, {V_X[st]}, {i * 16 * X_STR + kh * 128 + h * 32}")

    def end_stage(self, path):
        e(
            "dd 0xBFB50000 ; s_setprio 0",
            f"R4_S_ADD_CO_U32 {S_KI}, {S_KI}, R_IMM(1)",
            f"R4_S_CMP_LT_U32 {S_KI}, R_IMM({self.NK})",
            f"R4_S_CBRANCH_SCC0 .{self.p}{path}_out",
            "G1250_S_WAIT_TENSORCNT 0",
            "G1250_S_WAIT_ASYNCCNT 0",
            "G1250_S_BARRIER_SIGNAL R_NEG(1)",
            "G1250_S_BARRIER_WAIT 0xffff",
        )

    def early_claim(self, path):
        """Two stages before the end: ask for the next task (this task is past its poll, so holding one cannot deadlock)."""
        lab = f".{self.p}{path}_cl"
        e(f"R4_S_CMP_EQ_U32 {S_KI}, R_IMM({self.NK - 2})", f"R4_S_CBRANCH_SCC0 {lab}")
        claim(lab)
        e(f"{lab}:")

    def loop(self, path, mi, nj):
        p = f"{self.p}{path}"
        for st in range(2):
            e(
                f".{p}_k{st}:",
                f"R4_S_ADD_CO_U32 {T0}, {S_KI}, R_IMM(1)",
                f"R4_S_CMP_LT_U32 {T0}, R_IMM({self.NK})",
                f"R4_S_CBRANCH_SCC0 .{p}_no{st}",
            )
            self.tdm(1 - st, path)
            if CLAIM and st == 0:
                self.early_claim(path)
            if MC:  # last stage: every load of this workgroup has landed
                e(
                    f"R4_S_BRANCH .{p}_go{st}",
                    f".{p}_no{st}:",
                    f"R4_S_CMP_EQ_U32 {S_SH}, R_IMM(0)",
                    f"R4_S_CBRANCH_SCC1 .{p}_go{st}",
                )
                cluster_signal()
                e(f".{p}_go{st}:")
            else:
                e(f".{p}_no{st}:")
            if mi:
                (self.stage2 if mi == 2 else self.stage1)(st, nj)
            self.end_stage(path)
        e(f"R4_S_BRANCH .{p}_k0")

    def stage2(self, st, nj):
        """32 x 128: the second K half of the weights loads over the first half's registers while those are being used."""
        for kh in range(2):
            for i in range(2):
                self.ds_x(st, i, kh, X_REG + 16 * i)
            for i in range(2):
                e(f"R4_DS_LOAD_B32 {XS_REG + i}, {V_XS[st]}, {i * 16 * SBK + kh * 4}")
            for js in range(nj // 2):
                e(f"R4_DS_LOAD_B32 {WS_REG + js}, {V_WS[st]}, {js * WS_STR + kh * 128}")
            if kh == 0:
                for j in range(nj):
                    self.ds_w(st, j, 0, W_REG)
            else:
                e("R4_S_WAIT_DSCNT 0")
            e("dd 0xBFB50001 ; s_setprio 1")
            for j in range(nj):
                if kh == 0:
                    e(f"R4_S_WAIT_DSCNT {2 * (nj - 1 - j)}")
                self.wmma(ACC + 8 * j, W_REG + 8 * j, X_REG, WS_REG + j // 2, XS_REG, j & 1, "B" if j < nj - 1 else "A")
            for j in range(nj - 1, -1, -1):
                self.wmma(
                    ACC + 8 * (nj + j), W_REG + 8 * j, X_REG + 16, WS_REG + j // 2, XS_REG + 1, j & 1, "B" if j else ""
                )
                if kh == 0 and j + 2 < nj:
                    self.ds_w(st, j + 2, 1, W_REG)
            if kh == 0:
                e("dd 0xBFB50000 ; s_setprio 0")
                self.ds_w(st, 1, 1, W_REG)
                self.ds_w(st, 0, 1, W_REG)

    def stage1(self, st, nj):
        """16 rows: registers for both K halves."""
        for kh in range(2):
            self.ds_x(st, 0, kh, X_REG + 16 * kh)
            e(f"R4_DS_LOAD_B32 {XS_REG + kh}, {V_XS[st]}, {kh * 4}")
            for js in range(nj // 2):
                e(f"R4_DS_LOAD_B32 {(WS2 if kh else WS_REG) + js}, {V_WS[st]}, {js * WS_STR + kh * 128}")
        for kh in range(2):
            for j in range(nj):
                self.ds_w(st, j, kh, W2_REG if kh else W_REG)
        e("dd 0xBFB50001 ; s_setprio 1")
        for kh in range(2):
            for j in range(nj):
                e(f"R4_S_WAIT_DSCNT {2 * (nj * (2 - kh) - 1 - j)}")
                self.wmma(
                    ACC + 8 * j,
                    (W2_REG if kh else W_REG) + 8 * j,
                    X_REG + 16 * kh,
                    (WS2 if kh else WS_REG) + j // 2,
                    XS_REG + kh,
                    j & 1,
                    "B" if j < nj - 1 else "",
                )

    # ---- output
    def out_addr(self, base, row_bytes, col_bytes):
        """s[base] += (tile * 64 + 16 rowb) * row_bytes + (cb + colb) * col_bytes (bytes of 16 columns)"""
        e(f"R4_S_LSHL_B32 {T3}, {S_TILE}, R_IMM(2)", f"R4_S_ADD_CO_U32 {T3}, {T3}, {S_ROWB}")
        mul64_add(base, T3, 16 * row_bytes)
        e(f"R4_S_ADD_CO_U32 {T3}, {S_CB}, {S_COLB}")
        if col_bytes >= 1:
            e(f"R4_S_LSHL_B32 {T3}, {T3}, R_IMM({int(col_bytes).bit_length() - 1})")
        else:
            e(f"R4_S_LSHR_B32 {T3}, {T3}, R_IMM(1)")
        add64(base, base, T3)

    def out_up(self, path, mi, nj):
        """relu^2, then one MXFP8 scale per 32 columns: ceil-pow2(amax / 448)"""
        x16 = (76, 77)
        e(f".{self.p}{path}_out:", VA0)
        if not mi:
            e("R4_S_BRANCH .u_flag")
            return
        lit(x16[0], 0x76543210)
        lit(x16[1], 0xFEDCBA98)
        self.out_addr(S_Y, 4096, 16)
        self.out_addr(S_YS, 128, 0.5)
        e(
            "R4_V_LSHLREV_B32_E32 20, R_IMM(12), 1",
            "R4_V_LSHLREV_B32_E32 21, R_IMM(3), 2",
            "R4_V_ADD_NC_U32_E32 20, R_VSRC(20), 21",
            "R4_V_LSHLREV_B32_E32 24, R_IMM(7), 1",
        )
        if mi == 2:
            lit(T0, 16 * 4096)
            lit(T1, 16 * 128)
            e(f"R4_V_ADD_NC_U32_E32 22, {T0}, 20", f"R4_V_ADD_NC_U32_E32 26, {T1}, 24")
        lit(T0, 0x3B124925)  # 1 / 448
        lit(T1, 0x007FFFFF)
        lit(T2, 0x7F000000)
        e("R4_V_MOV_B32_E32 60, R_IMM(0)")
        for i in range(mi):
            for b in range(nj // 2):
                r0 = ACC + 8 * (i * nj + 2 * b)
                for v in range(r0, r0 + 16):
                    e(f"dd 0x{0x2C000000 | v << 17 | 60 << 9 | 256 + v:08x} ; v_max_num_f32")
                for v in range(r0, r0 + 16, 2):
                    e(f"dd 0x{0xCC284000 | v:08x}, 0x{0x1A000000 | 256 + v | 256 + v << 9:08x} ; v_pk_mul_f32 (square)")
                max3 = lambda d, a, b_, c: e(
                    f"dd 0x{0xD62A0000 | d:08x}, 0x{256 + a | 256 + b_ << 9 | 256 + c << 18:08x} ; v_max3_num_f32"
                )
                mx = lambda d, a, b_: e(f"dd 0x{0x2C000000 | d << 17 | b_ << 9 | 256 + a:08x} ; v_max_num_f32")
                for d, k in zip((32, 33, 34, 35), (0, 3, 6, 9)):
                    max3(d, r0 + k, r0 + k + 1, r0 + k + 2)
                max3(32, 32, r0 + 12, r0 + 13)
                max3(33, 33, r0 + 14, r0 + 15)
                mx(32, 32, 34)
                mx(33, 33, 35)
                mx(32, 32, 33)
                e(f"dd 0x{0xD65C0000 | 33:08x}, 0x{256 + 32 | x16[0] << 9 | x16[1] << 18:08x} ; v_permlanex16_b32")
                mx(32, 32, 33)
                e(f"R4_V_MUL_F32_E32 32, {T0}, 32", "R4_V_LSHRREV_B32_E32 33, R_IMM(23), 32")
                lit(T3, 0xFF)
                e(
                    f"R4_V_AND_B32_E32 33, {T3}, 33",
                    f"R4_V_AND_B32_E32 34, {T1}, 32",
                    "R4_V_CMP_NE_U32_E32 R_IMM(0), 34",
                    "R4_S_MOV_B32 68, S_VCC_LO",
                )
                lit(T3, 254)
                e(
                    f"R4_V_CMP_GT_U32_E32 {T3}, 33",
                    "R4_S_AND_B32 S_VCC_LO, 68, S_VCC_LO",
                    "R4_V_ADD_NC_U32_E32 34, R_IMM(1), 33",
                    "R4_V_CNDMASK_B32_E32 33, R_VSRC(33), 34",
                    "G1250_V_MAX_U32_E32 33, R_IMM(1), 33",
                )
                if b == 0:
                    e("R4_V_MOV_B32_E32 30, R_VSRC(33)")
                else:
                    e(f"R4_V_LSHLREV_B32_E32 34, R_IMM({b * 8}), 33", "R4_V_OR_B32_E32 30, R_VSRC(30), 34")
                e("R4_V_LSHLREV_B32_E32 35, R_IMM(23), 33", f"G1250_V_SUB_NC_U32_E32 36, {T2}, 35")
                for v in range(r0, r0 + 16, 2):
                    e(f"dd 0x{0xCC284000 | v:08x}, 0x{0x12000000 | 256 + 36 | 256 + v << 9:08x} ; v_pk_mul_f32 (scale)")
                d = 40 + (b & 1) * 4
                if b >= 2:
                    e(VM0)
                e(
                    f"G1250_V_CVT_SCALEF32_PK8_FP8_F32 {d}, R_VSRC({r0}), R_F1, R_IMM(0)",
                    f"G1250_V_CVT_SCALEF32_PK8_FP8_F32 {d + 2}, R_VSRC({r0 + 8}), R_F1, R_IMM(0)",
                    VA0,
                    f"G1250_GLOBAL_STORE_B64 {20 + 2 * i}, {d}, {S_Y}, {b * 32}, M_SCOPE_DEV",
                    f"G1250_GLOBAL_STORE_B64 {20 + 2 * i}, {d + 2}, {S_Y}, {b * 32 + 16}, M_SCOPE_DEV",
                )
            e(
                VM0,
                "R4_V_CMP_EQ_U32_E32 R_IMM(0), 2",
                "R4_S_AND_SAVEEXEC_B32 69, S_VCC_LO",
                VA0,
                f"G1250_GLOBAL_STORE_B{4 * nj} {24 + 2 * i}, 30, {S_YS}, 0, M_SCOPE_DEV",
                VM0,
                "R4_S_MOV_B32 S_EXEC_LO, 69",
            )
        e("R4_S_BRANCH .u_flag")

    def flag(self):
        e(
            ".u_flag:",
            "G1250_S_WAIT_STORECNT 0",
            f"R4_S_LSHL_B32 {T0}, {S_TASK}, R_IMM(2)",
            f"R4_S_ADD_CO_U32 {T0}, {T0}, {S_WAVE}",
            f"R4_S_LSHL_B32 {T0}, {T0}, R_IMM(2)",
            "R4_S_MOV_B32 S_EXEC_LO, R_IMM(1)",
            f"R4_V_MOV_B32_E32 16, {S_EPOCH}",
            f"R4_V_MOV_B32_E32 17, {T0}",
            VA0,
            f"G1250_GLOBAL_STORE_B32 17, 16, {S_F}, 0, M_SCOPE_DEV",
            VM0,
            "R4_S_MOV_B32 S_EXEC_LO, R_NEG(1)",
            "R4_S_BRANCH .next",
        )

    def out_dn(self, path, mi, nj):
        e(f".{self.p}{path}_out:", VA0)
        if not mi:
            e("R4_S_BRANCH .next")
            return
        self.out_addr(S_Y, 16384, 32)
        e(
            "R4_V_LSHLREV_B32_E32 10, R_IMM(14), 1",
            "R4_V_LSHLREV_B32_E32 11, R_IMM(4), 2",
            "R4_V_ADD_NC_U32_E32 10, R_VSRC(10), 11",
        )
        if mi == 2:
            lit(T0, 16 * 16384)
            e(f"R4_V_ADD_NC_U32_E32 11, {T0}, 10")
        for i in range(mi):
            for j in range(nj):
                r, d = ACC + 8 * (i * nj + j), 16 + (j & 1) * 4
                if j >= 2 or i:
                    e(VM0)
                for h in range(4):
                    e(f"G1250_V_CVT_PK_BF16_F32 {d + h}, R_VSRC({r + 2 * h}), R_VSRC({r + 2 * h + 1})")
                e(VA0, f"G1250_GLOBAL_STORE_B128 {10 + i}, {d}, {S_Y}, {j * 32}")
        e(VM0, "R4_S_BRANCH .next")

    def emit(self):
        self.setup()
        for path, mi, nj in self.paths():
            self.loop(path, mi, nj)
            (self.out_up if self.up else self.out_dn)(path, mi, nj)


def main():
    head = [
        "; Copyright (C) 2026 Advanced Micro Devices, Inc.",
        "; SPDX-License-Identifier: MIT",
        f"; {NAME}.asm - routed-expert up + down GEMM, 64-row tiles, in one dispatch (A8W4, relu^2 -> MXFP8, BF16 out).",
        "; Written by gen/gen_moe_fused.py, which describes tasks, paths, flags and kernarg.",
    ]
    e(
        "bits 64",
        '%include "gfx1250_ext.inc"',
        f"G1250_KERNEL_DESC_FULL {LDS}, 0, {KARG}, 0xc00f000f, 0x00000384, 0x00000520, 0x0408, 0x0000",
        "G1250_S_SETREG_IMM32_B32 HWREG(26, 0, 2), 0x2",
        "G1250_S_SETREG_IMM32_B32 HWREG(26, 2, 1), 0x1",
        f"R4_S_MOV_B32 {S_TASK}, S_TTMP9",
        f"R4_S_LOAD_B128 {S_META}, 0, 0x40",
        f"R4_S_LOAD_B128 {S_F}, 0, 0x50",
        "R4_S_WAIT_KMCNT 0",
        f"R4_S_LOAD_B32 {S_N}, {S_META}, 0",
        f"G1250_S_BFE_U32 {S_WAVE}, S_TTMP(8), S_LIT32, 0x50019",
        "R4_V_AND_B32_E32 1, R_IMM(15), 0",
        "R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0",
        "R4_V_AND_B32_E32 2, R_IMM(1), 2",
        "R4_V_AND_B32_E32 0, R_IMM(31), 0",
    )
    if CLAIM:  # s99 = offset of the counter that the dispatch after the next one uses
        claim(".first")
        e(".first:", "R4_S_WAIT_KMCNT 0", ".next:")
        take()
        e(
            f"R4_S_OR_B32 {T0}, {S_TASK}, {S_WAVE}",
            f"R4_S_CMP_EQ_U32 {T0}, R_IMM(0)",
            "R4_S_CBRANCH_SCC0 .task",
            "R4_S_MOV_B32 S_EXEC_LO, R_IMM(1)",
            "R4_V_MOV_B32_E32 126, 99",
            "R4_V_MOV_B32_E32 127, R_IMM(0)",
            VA0,
            f"G1250_GLOBAL_STORE_B32 126, 127, {S_F}, 0, M_SCOPE_DEV",
            "R4_S_MOV_B32 S_EXEC_LO, R_NEG(1)",
        )
    if MC:  # ttmp9 = cluster, ttmp6[3:0] = place in it
        e(
            f"G1250_S_BFE_U32 {T0}, S_TTMP(6), S_LIT32, 0x40000",
            f"R4_S_LSHL_B32 {S_TASK}, {S_TASK}, R_IMM({INTER})",
            f"R4_S_ADD_CO_U32 {S_TASK}, {S_TASK}, {T0}",
        )
    e(
        "R4_S_WAIT_KMCNT 0",
        *((f"R4_S_MOV_B32 {S_SH}, R_IMM(0)",) if MC else ()),
        ".task:",
        f"R4_S_ADD_CO_U32 {T1}, {S_N}, R_IMM({(1 << INTER) - 1})",
        f"R4_S_LSHR_B32 {T1}, {T1}, R_IMM({INTER})",
        f"R4_S_LSHL_B32 {T1}, {T1}, R_IMM({4 + INTER})",
        f"R4_S_MOV_B32 {T0}, {S_TASK}",
        f"R4_S_CMP_LT_U32 {S_TASK}, {T1}",
        "R4_S_CBRANCH_SCC1 .u_task",
        f"R4_S_SUB_CO_U32 {T0}, {S_TASK}, {T1}",
        f"R4_S_LSHL_B32 {T1}, {T1}, R_IMM(1)",
        f"R4_S_CMP_LT_U32 {T0}, {T1}",
        "R4_S_CBRANCH_SCC1 .d_task",
        *(() if CLAIM else (".next:",)),
    )
    if MC:  # stay until no workgroup of the cluster loads into this LDS any more
        e(f"R4_S_CMP_EQ_U32 {S_SH}, R_IMM(0)", "R4_S_CBRANCH_SCC1 .end")
        cluster_wait()
        e(".end:")
    e("R4_S_ENDPGM")
    out[0:0] = head
    out[len(head)] = "bits 64"
    out[len(head) + 1] = '%include "gfx1250_ext.inc"'
    wide = "--wide" in sys.argv
    assert not MC or (1 <= INTER <= 3 and not wide and not CLAIM)
    for up in (True, False):
        Pass(up, NARROW).enter(wide)
        Pass(up, NARROW).emit()
        if wide:
            Pass(up, WIDE).emit()
        if up:
            Pass(up, NARROW).flag()
        if MC:
            Pass(up, NARROW).idle()
    e("times 4096 dd 0xBF800000")
    arg = [x for x in sys.argv[1:] if x[0] != "-"]
    p = arg[0] if arg else os.path.join(ERGO, "serve", "kernels", NAME)
    open(p + ".asm", "w").write("\n".join(out) + "\n")  # noqa: SIM115
    open(p + ".inc", "w").write(  # noqa: SIM115
        "\n".join(
            head[:2]
            + [
                f"; {NAME}.inc - launch metadata (gen/gen_moe_fused.py)",
                f"%define {PFX}_BLOCK_X 128",
                f"%define {PFX}_LDS {LDS}",
                f"%define {PFX}_KARG_SIZE {KARG}",
                f"%define {PFX}_TILES_LOG2 {INTER}",
                f"%define {PFX}_CLUSTER {1 << INTER if MC else 1}",
            ]
        )
        + "\n"
    )
    subprocess.run(
        [sys.executable, f"{TOOL}/verify/g1250_hazard_fix.py", p + ".asm", "--", f"-I{TOOL}/isa/"], check=True
    )


main()
