# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gfx1250 BF16 prefill (large-M) GEMM with workgroup clusters, TDM multicast and kernarg preload (plasm asm).

  python3 gen_gemm_pf.py MT_M CX CY MC_A MC_B PRELOAD [NAME]

C[m, n] = sum_k X[m, k] * W[n, k], fp32 out. Grid = (N / 128) x (ceil(M / MT_M)) workgroups of 128 threads;
workgroup (x, y) computes rows [MT_M y, MT_M y + MT_M) x columns [128 x, 128 x + 128). Derived from gen_gemm.py
(the decode GEMM): 4 waves, wave w owns rows [MT_M/4 w, ..) x all 128 columns, 64-deep K steps through a 4-stage
LDS ring (rows 128 B + 8 B pad), one workgroup barrier a step. Differences:

* Wave 0 issues every TDM, one whole tile each (X: MT_M rows, W: 128 rows), so only one wave a workgroup takes
  part in the cluster barrier. The other waves only wait on the workgroup barrier.
* Clusters of CX x CY workgroups (CX along N, CY along M; dispatch with `cluster CX CY`): workgroups in a
  cluster row share X rows, those in a cluster column share W rows. MC_A=1 sets the TDM multicast mask of the X
  loads to the cluster row, MC_B=1 that of the W loads to the cluster column: every workgroup in the mask issues
  the identical load (same address, same LDS offset) and the fabric fetches it once. Before wave 0 issues a
  multicast load into stage s it waits on the cluster barrier (s_barrier_signal/wait -3): every workgroup of the
  cluster has passed its workgroup barrier of that step, so nobody still reads stage s. Every workgroup in a
  cluster runs the same K loop and issues the same number of loads (rendezvous), so grids must be whole
  clusters (N % (128 CX) == 0, M blocks % CY == 0; rows past M are clamped by the TDM bounds, all zero).
* With clusters the workgroup id comes from ttmp9 / ttmp7 (cluster id) and ttmp6 (place in the cluster). ttmp6
  is only defined for clustered dispatches (plain dispatches see stale values), so CX = CY = 1 builds never read it.
* PRELOAD=1: the 40 kernarg bytes arrive in s[2:11] (descriptor kernarg_preload = 10 dwords); the kernarg segment
  must be mapped executable (the CP's fetch unit reads it), as krun does.

Kernargs: +0 C (fp32 [M, N]), +8 X (bf16 [M, K]), +16 W (bf16 [N, K]), +24 M, +28 N, +32 K, +36 unused.
Requires N % 128 == 0, K % 64 == 0, K / 64 >= 3; M * N * 4 < 4 GiB.
"""

import sys
from pathlib import Path

MT_M = int(sys.argv[1]) if len(sys.argv) > 1 else 256
CX = int(sys.argv[2]) if len(sys.argv) > 2 else 1
CY = int(sys.argv[3]) if len(sys.argv) > 3 else 1
MC_A = int(sys.argv[4]) if len(sys.argv) > 4 else 0
MC_B = int(sys.argv[5]) if len(sys.argv) > 5 else 0
PRELOAD = int(sys.argv[6]) if len(sys.argv) > 6 else 0
NAME = (
    sys.argv[7] if len(sys.argv) > 7 and sys.argv[7] else f"ergo_gemm_pf_m{MT_M}_c{CX}x{CY}_mc{MC_A}{MC_B}_p{PRELOAD}"
)
CLUSTER = CX * CY > 1
# timing ablations (garbage results): "notdm" no TDM loads, "nowmma" no WMMA, "tdmonly" no WMMA and no LDS reads
DIAG = __import__("os").environ.get("PF_DIAG", "")
if DIAG:
    NAME += f"_{DIAG}"
assert CX * CY <= 16 and (CLUSTER or not (MC_A or MC_B))
WR = MT_M // 4
MI = WR // 16
NJ = 8
assert WR % 16 == 0
ROWB, PADB = 128, 8
STR = ROWB + PADB
A_BYTES = MT_M * STR
B_BYTES = 128 * STR
STAGE = A_BYTES + B_BYTES
NST = 4
LDS = NST * STAGE
assert LDS <= 327680, LDS
TDM_D1_DW0 = (1 << 20) | (4 << 22) | (1 << 25)  # u8 data, pad every 32 dwords by 2 dwords
MASK_A = ((1 << CX) - 1) if MC_A else 0  # cluster row (shifted by y_in_cluster * CX at run time)
MASK_B = sum(1 << (j * CX) for j in range(CY)) if MC_B else 0  # cluster column (shifted by x_in_cluster)

V_TID, V_LR, V_HALF = 0, 1, 2
V_AL, V_BL = 3, 12
V_A = [4, 5, 6, 7]
V_B = [8, 9, 10, 11]
V_ST = 13
V_T0 = 14
SET = [16, 136]
ACC = 256
assert MI * 8 + 64 <= 120
NACC = MI * NJ * 8
S_C, S_X, S_W = 4, 6, 8
S_M, S_N, S_K = 10, 11, 12
S_WAVE, S_TILE, S_MBLK, S_NK = 14, 15, 16, 17
S_ROWB = 18
S_AD0, S_AD1 = 20, 24
S_BD0, S_BD1 = 32, 40
S_STG = 53
S_KI = 54
S_T0, S_T1 = 56, 57
S_T6, S_CXI, S_CYI = 100, 101, 102

out = []


def e(s=""):
    out.append(s)


mode = 0


def msb(m):
    global mode
    if m != mode:
        e(f"    G1250_S_SET_VGPR_MSB 0x{(mode << 8) | m:x}")
        mode = m


def acc_reg(i, j):
    return ACC + 8 * (i * NJ + j)


def wmma_set(p):
    if DIAG in ("nowmma", "tdmonly"):
        return
    a0, b0 = SET[p], SET[p] + MI * 8
    for i in range(MI):
        for j in range(NJ):
            r = acc_reg(i, j)
            bank = r >> 8
            msb((bank << 4) | (bank << 6))
            e(f"    G1250_V_WMMA_F32_16X16X32_BF16 {r & 255}, {a0 + 8 * i}, {b0 + 8 * j}, {r & 255}")
    msb(0)


WAIT_VA_VDST0 = "    G1250_S_WAIT_ALU 0x0f9f   ; depctr_va_vdst(0)"
WAIT_VA_SDST0 = "    G1250_S_WAIT_ALU 0xf19f   ; depctr_va_sdst(0)"


def ds_set(p, kh, st):
    if DIAG == "tdmonly":
        return
    a0, b0 = SET[p], SET[p] + MI * 8
    for i in range(MI):
        for h in range(2):
            e(f"    R4_DS_LOAD_B128 {a0 + 8 * i + 4 * h}, {V_A[st]}, {i * 16 * STR + kh * 64 + h * 16}")
    for j in range(NJ):
        for h in range(2):
            e(f"    R4_DS_LOAD_B128 {b0 + 8 * j + 4 * h}, {V_B[st]}, {j * 16 * STR + kh * 64 + h * 16}")


NLD = 2 * (MI + NJ)


def cluster_barrier():
    e("    G1250_S_BARRIER_SIGNAL 0xC3   ; s_barrier_signal -3: cluster barrier")
    e("    G1250_S_BARRIER_WAIT 0xfffd   ; s_barrier_wait -3")


def tdm_issue(st, label):
    """Wave 0: (cluster barrier,) X and W tiles of the next step into stage st, advance the addresses by 128 B."""
    e(f"    R4_S_CMP_EQ_U32 {S_WAVE}, R_IMM(0)")
    e(f"    R4_S_CBRANCH_SCC0 {label}")
    if MC_A or MC_B:
        cluster_barrier()
    e(f"    R4_S_MOV_B32_LIT {S_AD0 + 1}, {st * STAGE}")
    if DIAG != "notdm":
        e(f"    G1250_TENSOR_LOAD_TO_LDS {S_AD0}, {S_AD1}")
    e(f"    R4_S_MOV_B32_LIT {S_BD0 + 1}, {st * STAGE + A_BYTES}")
    if DIAG != "notdm":
        e(f"    G1250_TENSOR_LOAD_TO_LDS {S_BD0}, {S_BD1}, TDM_FLAG_TH_NT")
    for d0 in (S_AD0, S_BD0):
        e(f"    R4_S_ADD_CO_U32 {d0 + 2}, {d0 + 2}, {S_T1}")
        e(f"    R4_S_ADD_CO_CI_U32 {d0 + 3}, {d0 + 3}, R_IMM(0)")
    e(f"{label}:")


e(f"; {NAME}.asm - generated by tep4/asm/gen_gemm_pf.py (gfx1250 BF16 prefill GEMM, clusters + TDM multicast)")
e(f"; MT_M={MT_M} cluster {CX}x{CY} multicast X={MC_A} W={MC_B} kernarg preload={PRELOAD}")
e("bits 64")
e('%include "gfx1250_ext.inc"')
e(f"    dd {LDS}  ; group_segment_fixed_size")
e("    dd 0, 40, 0")
e("    dq 256")
e("    times 20 db 0")
e("    dd 0x00000a70  ; compute_pgm_rsrc3")
e("    dd 0xc00f003f  ; compute_pgm_rsrc1: 1024 VGPRs")
e(f"    dd 0x{(0x380 | ((12 if PRELOAD else 2) << 1)):08x}  ; compute_pgm_rsrc2: user SGPRs {12 if PRELOAD else 2}")
e("    dw 0x0408")
e(f"    dw {10 if PRELOAD else 0}  ; kernarg_preload: dwords")
e("    dd 0")
e("    times (256 - 64) db 0")
e("    G1250_S_SETREG_IMM32_B32 0x641, 1   ; hwreg(HW_REG_WAVE_MODE, 25, 1) = 1 (>512 VGPRs)")
if PRELOAD:
    for d in range(9, -1, -1):  # s[2:11] -> s[4:13]: highest first (overlapping move)
        e(f"    R4_S_MOV_B32 {S_C + d}, {2 + d}")
else:
    e(f"    G1250_S_LOAD_B256 {S_C}, 0, 0")
    e(f"    G1250_S_LOAD_B32 {S_K}, 0, 32")
# workgroup id
if CLUSTER:
    e(f"    R4_S_MOV_B32 {S_T6}, 114   ; ttmp6: place in the cluster (clustered dispatch)")
    e(f"    G1250_S_BFE_U32 {S_CXI}, {S_T6}, 255, 0x40000   ; x in cluster")
    e(f"    G1250_S_BFE_U32 {S_CYI}, {S_T6}, 255, 0x40004   ; y in cluster")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {CX}")
    e(f"    R4_S_MUL_I32 {S_TILE}, S_TTMP9, {S_T0}")
    e(f"    R4_S_ADD_CO_U32 {S_TILE}, {S_TILE}, {S_CXI}")
    e(f"    G1250_S_BFE_U32 {S_MBLK}, 115, 255, 0x100000   ; ttmp7[15:0] = cluster id y")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {CY}")
    e(f"    R4_S_MUL_I32 {S_MBLK}, {S_MBLK}, {S_T0}")
    e(f"    R4_S_ADD_CO_U32 {S_MBLK}, {S_MBLK}, {S_CYI}")
else:
    e(f"    R4_S_MOV_B32 {S_TILE}, S_TTMP9")
    e(f"    G1250_S_BFE_U32 {S_MBLK}, 115, 255, 0x100000   ; ttmp7[15:0] = workgroup id y")
if not PRELOAD:
    e("    R4_S_WAIT_KMCNT 0")
e(f"    R4_V_LSHRREV_B32_E32 {V_T0}, R_IMM(5), {V_TID}")
e(f"    R4_V_READFIRSTLANE_B32 {S_WAVE}, {V_T0}")
e(WAIT_VA_SDST0)
e(f"    R4_V_AND_B32_E32 {V_LR}, R_IMM(15), {V_TID}")
e(f"    R4_V_LSHRREV_B32_E32 {V_HALF}, R_IMM(4), {V_TID}")
e(f"    R4_V_AND_B32_E32 {V_HALF}, R_IMM(1), {V_HALF}")
e(f"    R4_S_LSHR_B32 {S_NK}, {S_K}, R_IMM(6)")  # K steps
e(f"    R4_S_LSHL_B32 {S_ROWB}, {S_K}, R_IMM(1)")  # row bytes
# X descriptor: rows [MT_M mblk, +MT_M), tensor_dim1 = clamp(M - row0, 0, MT_M)
e(f"    R4_S_MOV_B32_LIT {S_T0}, {MT_M}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_MBLK}, {S_T0}")  # row0
e(f"    R4_S_MUL_I32 {S_T1}, {S_T0}, {S_ROWB}")
e(f"    G1250_S_MUL_HI_U32 58, {S_T0}, {S_ROWB}")
e(f"    R4_S_ADD_CO_U32 {S_AD0 + 2}, {S_X}, {S_T1}")
e(f"    R4_S_ADD_CO_CI_U32 {S_AD0 + 3}, {S_X + 1}, 58")
e(f"    R4_S_SUB_CO_U32 {S_T1}, {S_M}, {S_T0}")
e(f"    G1250_S_MAX_I32 {S_T1}, {S_T1}, R_IMM(0)")
e(f"    G1250_S_MIN_I32 {S_T1}, {S_T1}, 255, {MT_M}")
e(f"    R4_S_MOV_B32 {S_AD0}, R_IMM(1)")
e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x01FFFFFF")
e(f"    R4_S_AND_B32 {S_AD0 + 3}, {S_AD0 + 3}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x80000000")
e(f"    R4_S_OR_B32 {S_AD0 + 3}, {S_AD0 + 3}, {S_T0}")
if MC_A:
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {CX}")
    e(f"    R4_S_MUL_I32 {S_T0}, {S_CYI}, {S_T0}")
    e(f"    R4_S_MOV_B32_LIT {S_AD1}, {MASK_A}")
    e(f"    R4_S_LSHL_B32 {S_AD1}, {S_AD1}, {S_T0}   ; multicast: my cluster row")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x{TDM_D1_DW0:08x}")
    e(f"    R4_S_OR_B32 {S_AD1}, {S_AD1}, {S_T0}")
else:
    e(f"    R4_S_MOV_B32_LIT {S_AD1}, 0x{TDM_D1_DW0:08x}")
e(f"    R4_S_MOV_B32_LIT {S_AD1 + 1}, {ROWB << 16}")
e(f"    R4_S_LSHL_B32 {S_AD1 + 2}, {S_T1}, R_IMM(16)")
e(f"    R4_S_MOV_B32_LIT {S_AD1 + 3}, {ROWB << 16}")
e(f"    R4_S_MOV_B32_LIT {S_AD1 + 4}, {MT_M}")
e(f"    R4_S_MOV_B32 {S_AD1 + 5}, {S_ROWB}")
e(f"    R4_S_MOV_B32 {S_AD1 + 6}, R_IMM(0)")
e(f"    R4_S_MOV_B32 {S_AD1 + 7}, R_IMM(0)")
# W descriptor: rows [128 tile, +128)
e(f"    R4_S_LSHL_B32 {S_T0}, {S_TILE}, R_IMM(7)")
e(f"    R4_S_MUL_I32 {S_T1}, {S_T0}, {S_ROWB}")
e(f"    G1250_S_MUL_HI_U32 58, {S_T0}, {S_ROWB}")
e(f"    R4_S_ADD_CO_U32 {S_BD0 + 2}, {S_W}, {S_T1}")
e(f"    R4_S_ADD_CO_CI_U32 {S_BD0 + 3}, {S_W + 1}, 58")
e(f"    R4_S_MOV_B32 {S_BD0}, R_IMM(1)")
e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x01FFFFFF")
e(f"    R4_S_AND_B32 {S_BD0 + 3}, {S_BD0 + 3}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x80000000")
e(f"    R4_S_OR_B32 {S_BD0 + 3}, {S_BD0 + 3}, {S_T0}")
if MC_B:
    e(f"    R4_S_MOV_B32_LIT {S_BD1}, {MASK_B}")
    e(f"    R4_S_LSHL_B32 {S_BD1}, {S_BD1}, {S_CXI}   ; multicast: my cluster column")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x{TDM_D1_DW0:08x}")
    e(f"    R4_S_OR_B32 {S_BD1}, {S_BD1}, {S_T0}")
else:
    e(f"    R4_S_MOV_B32_LIT {S_BD1}, 0x{TDM_D1_DW0:08x}")
e(f"    R4_S_MOV_B32_LIT {S_BD1 + 1}, {ROWB << 16}")
e(f"    R4_S_MOV_B32_LIT {S_BD1 + 2}, {128 << 16}")
e(f"    R4_S_MOV_B32_LIT {S_BD1 + 3}, {ROWB << 16}")
e(f"    R4_S_MOV_B32_LIT {S_BD1 + 4}, 128")
e(f"    R4_S_MOV_B32 {S_BD1 + 5}, {S_ROWB}")
e(f"    R4_S_MOV_B32 {S_BD1 + 6}, R_IMM(0)")
e(f"    R4_S_MOV_B32 {S_BD1 + 7}, R_IMM(0)")
e(f"    R4_S_MOV_B32_LIT {S_T1}, {ROWB}")
# lane LDS offsets: A row = WR w + lr, B row = lr; + 32 half
e(f"    R4_S_MOV_B32_LIT {S_T0}, {WR * STR}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_WAVE}, {S_T0}")
e(f"    R4_V_LSHLREV_B32_E32 {V_T0}, R_IMM(5), {V_HALF}")
e(f"    R4_S_MOV_B32_LIT 59, {STR}")
e(f"    R4_V_MUL_LO_U32 {V_BL}, R_VSRC({V_LR}), 59")
e(f"    R4_V_ADD_NC_U32_E32 {V_BL}, R_VSRC({V_BL}), {V_T0}")
e(f"    R4_V_ADD_NC_U32_E32 {V_AL}, {S_T0}, {V_BL}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {A_BYTES}")
e(f"    R4_V_ADD_NC_U32_E32 {V_BL}, {S_T0}, {V_BL}")
for st in range(NST):
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {st * STAGE}")
    e(f"    R4_V_ADD_NC_U32_E32 {V_A[st]}, {S_T0}, {V_AL}")
    e(f"    R4_V_ADD_NC_U32_E32 {V_B[st]}, {S_T0}, {V_BL}")
msb(0)
for r in range(ACC, ACC + NACC):
    msb((r >> 8) << 6)
    e(f"    R4_V_MOV_B32_E32 {r & 255}, R_IMM(0)")
msb(0)
# prologue: steps 0, 1, 2 (wave 0), wait step 0, barrier, set0 <- step 0 kh0
for st in range(3):
    tdm_issue(st, f".pro{st}")
e(WAIT_VA_VDST0)
e("    G1250_S_WAIT_TENSORCNT 4")
e("    R4_S_BARRIER")
ds_set(0, 0, 0)
e(f"    R4_S_MOV_B32 {S_KI}, R_IMM(0)")
e("    R4_S_WAIT_DSCNT 0")
for st in range(NST):
    nx = (st + 1) % NST
    e(f".k{st}:")
    e(WAIT_VA_VDST0)
    ds_set(1, 1, st)
    wmma_set(0)
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM(1)")
    e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
    e("    R4_S_CBRANCH_SCC0 .last")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM(2)")
    e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
    e(f"    R4_S_CBRANCH_SCC0 .w0_{st}")
    e("    G1250_S_WAIT_TENSORCNT 2")
    e(f"    R4_S_BRANCH .wd_{st}")
    e(f".w0_{st}:")
    e("    G1250_S_WAIT_TENSORCNT 0")
    e(f".wd_{st}:")
    e("    R4_S_BARRIER")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM(3)")
    e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
    e(f"    R4_S_CBRANCH_SCC0 .ni_{st}")
    tdm_issue((st + 3) % NST, f".ni_{st}")
    e(WAIT_VA_VDST0)
    ds_set(0, 0, nx)
    e(f"    R4_S_WAIT_DSCNT {NLD}")
    wmma_set(1)
    e("    R4_S_WAIT_DSCNT 0")
    e(f"    R4_S_ADD_CO_U32 {S_KI}, {S_KI}, R_IMM(1)")
e("    R4_S_BRANCH .k0")
e(".last:")
e("    R4_S_WAIT_DSCNT 0")
wmma_set(1)
# epilogue: C[row, col] fp32, row = MT_M mblk + WR w + 16 i + 8 half + v, col = 128 tile + 16 j + lr
e(f"    R4_V_LSHLREV_B32_E32 {V_T0}, R_IMM(3), {V_HALF}")
e(f"    R4_V_MUL_LO_U32 {V_ST}, R_VSRC({V_T0}), {S_N}")
e(f"    R4_S_LSHL_B32 {S_T1}, {S_TILE}, R_IMM(7)")
e(f"    R4_V_ADD_NC_U32_E32 {V_ST}, {S_T1}, {V_ST}")
e(f"    R4_V_ADD_NC_U32_E32 {V_ST}, R_VSRC({V_ST}), {V_LR}")
e(f"    R4_V_LSHLREV_B32_E32 {V_ST}, R_IMM(2), {V_ST}")
e(WAIT_VA_VDST0)
S_LR, S_EX, S_SV = 59, 63, 64
e(f"    R4_S_MOV_B32_LIT {S_T0}, {WR}")
e(f"    R4_S_MUL_I32 {S_LR}, {S_WAVE}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {MT_M}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_MBLK}, {S_T0}")
e(f"    R4_S_ADD_CO_U32 {S_LR}, {S_LR}, {S_T0}")  # global row of this wave's row 0
e(f"    R4_S_MOV_B32 {S_SV}, S_EXEC_LO")
for i in range(MI):
    for v in range(8):
        r0 = 16 * i + v
        e(f"    R4_S_MOV_B32_LIT {S_T0}, {r0}")
        e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_LR}, {S_T0}")
        e(f"    R4_S_MOV_B32 {S_EX}, R_IMM(0)")
        e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_M}")
        e(f"    R4_S_CBRANCH_SCC0 .ex_{i}_{v}")
        e(f"    R4_S_MOV_B32_LIT {S_EX}, 0xFFFF")
        e(f"    R4_S_ADD_CO_U32 {S_T1}, {S_T0}, R_IMM(8)")
        e(f"    R4_S_CMP_LT_U32 {S_T1}, {S_M}")
        e(f"    R4_S_CBRANCH_SCC0 .ex_{i}_{v}")
        e(f"    R4_S_MOV_B32_LIT {S_EX}, 0xFFFFFFFF")
        e(f".ex_{i}_{v}:")
        e(f"    R4_S_MOV_B32 S_EXEC_LO, {S_EX}")
        e(f"    R4_S_MUL_I32 {S_T0}, {S_T0}, {S_N}")
        e(f"    R4_S_LSHL_B32 {S_T0}, {S_T0}, R_IMM(2)")
        e(f"    R4_S_ADD_CO_U32 60, {S_C}, {S_T0}")
        e(f"    R4_S_ADD_CO_CI_U32 61, {S_C + 1}, R_IMM(0)")
        for j in range(NJ):
            r = acc_reg(i, j) + v
            msb((r >> 8) << 2)
            e(f"    R4_GLOBAL_STORE_B32 {V_ST}, {r & 255}, 60, {64 * j}")
        msb(0)
e(f"    R4_S_MOV_B32 S_EXEC_LO, {S_SV}")
e("    R4_S_WAIT_STORECNT 0")
e("    R4_S_ENDPGM")
e("    times 4096 dd 0xBF800000   ; s_nop padding (instruction prefetch past the end; see gen_gemm.py)")
src = "\n".join(out) + "\n"
OUT = Path(sys.argv[8]) if len(sys.argv) > 8 else Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)
(OUT / f"{NAME}.asm").write_text(src)
print(f"{NAME}: MT_M={MT_M} cluster {CX}x{CY} mc X={MC_A} W={MC_B} preload={PRELOAD} LDS={LDS}")
