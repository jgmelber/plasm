# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gfx1250 4-wave (1024-VGPR, 1 wave/SIMD, 2x2 wave layout = 128x128/wave) 256x256x128 BF16 Multicast GEMM.

  python3 gen_gemm_mc4w.py CX CY MC_A MC_B [NAME] [OUT_DIR]

Why 4-wave 256x256x128 beats 8-wave 256x256x128:
  1. 33% fewer LDS reads per stage: 4 waves x 32 ds_load_b128 = 128 loads/kh (256 KB/stage)
     vs 8 waves x 24 = 192 loads/kh (384 KB/stage) -> dramatically lower LDS-vs-TDM contention!
  2. Dedicated VGPR banks with ZERO contention:
       Bank 0 (v16..v143):  SET[0] (A[0..7], B[0..7])
       Bank 1 (v256..v383): SET[1] (A[0..7], B[0..7])
       Bank 2 (v512..v767): ACC i=0..3 (32 tiles)
       Bank 3 (v768..v1023): ACC i=4..7 (32 tiles)
     While v_wmma reads SET[0] (Bank 0), ds_load_b128 writes SET[1] (Bank 1) -> zero bank conflict!
  3. 64 WMMAs/wave/kh (2x longer compute window per kh) + only 4 waves at s_barrier.
  4. Same 256 B TDM bursts (MT_K=128, PADB=16, STR=272 B), 100% TDM-WMMA overlap (EARLY_TDM),
     matrix_a_reuse (VOP3P bit 13), and 2D cluster multicast!
"""

import os
import sys
from pathlib import Path

MT_M = int(sys.argv[1]) if len(sys.argv) > 1 else 256
MT_N = int(sys.argv[2]) if len(sys.argv) > 2 else 256
NST = int(sys.argv[3]) if len(sys.argv) > 3 else 2
CX = int(sys.argv[4]) if len(sys.argv) > 4 else 2
CY = int(sys.argv[5]) if len(sys.argv) > 5 else 2
MC_A = int(sys.argv[6]) if len(sys.argv) > 6 else 1
MC_B = int(sys.argv[7]) if len(sys.argv) > 7 else 1
NAME = sys.argv[8] if len(sys.argv) > 8 and sys.argv[8] else f"mc4w_{MT_M}x{MT_N}x128_s{NST}_c{CX}x{CY}_mc{MC_A}{MC_B}"
OUT = Path(sys.argv[9]) if len(sys.argv) > 9 else Path(".")

DIAG = os.environ.get("PF_DIAG", "")
REUSE = int(os.environ.get("REUSE", "1"))
WM_LEAD = int(os.environ.get("WM_LEAD", "0"))
IL_MODE = int(
    os.environ.get("IL_MODE", "0")
)  # 0=all DS then WMMA; 1=front-half interleave; 2=wmma-lead + front-half interleave; 3=even interleave
TH_A = os.environ.get("TH_A", "TDM_FLAG_TH_HT")
TH_B = os.environ.get("TH_B", "TDM_FLAG_TH_HT")
if DIAG:
    NAME += f"_{DIAG}"

MT_K = 128
CLUSTER = CX * CY > 1
WM, WN = 2, 2
NWAVES = 4
WR, WC = MT_M // WM, MT_N // WN
MI, NJ = WR // 16, WC // 16
KH_PER_ST = 4
ROWB, PADB, STR = 256, 16, 272
TDM_D1_DW0 = 0x07500000
A_BYTES = MT_M * STR
B_BYTES = MT_N * STR
STAGE = A_BYTES + B_BYTES
LDS = NST * STAGE
assert LDS <= 327680, f"LDS {LDS} > 327680"

MASK_A = ((1 << CX) - 1) if MC_A else 0
MASK_B = sum(1 << (j * CX) for j in range(CY)) if MC_B else 0

# VGPR map (1024 VGPRs -> 1 wave/SIMD, 4 waves/CU)
V_TID, V_LR, V_HALF = 0, 1, 2
V_AL, V_BL = 3, 12
V_A = [4, 5, 6]
V_B = [8, 9, 10]
V_ST, V_T0 = 13, 14
SET = [16, 256]  # SET[0] in Bank 0, SET[1] in Bank 1
ACC = 512  # ACC in Banks 2 & 3 (v512..v1023)
NACC = MI * NJ * 8
assert NACC <= 512

# SGPR map
S_C, S_X, S_W = 4, 6, 8
S_M, S_N, S_K = 10, 11, 12
S_WAVE, S_TILE, S_MBLK, S_NK = 14, 15, 16, 17
S_ROWB = 18
S_WM, S_WN = 19, 52
S_AD0, S_AD1 = 20, 24
S_BD0, S_BD1 = 32, 40
S_KI = 54
S_T0, S_T1 = 56, 57
S_T6, S_CXI, S_CYI = 100, 101, 102

WAIT_VA_VDST0 = "    G1250_S_WAIT_ALU 0x0f9f   ; depctr_va_vdst(0)"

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


def ds_loads_list(p, kh, st):
    if DIAG in ("tdmonly", "wmmaonly"):
        return []
    a0 = SET[p] & 255
    b0 = (SET[p] + MI * 8) & 255
    ins = []
    for i in range(MI):
        for h in range(2):
            ins.append(f"    R4_DS_LOAD_B128 {a0 + 8 * i + 4 * h}, {V_A[st]}, {i * 16 * STR + kh * 64 + h * 16}")
    for j in range(NJ):
        for h in range(2):
            ins.append(f"    R4_DS_LOAD_B128 {b0 + 8 * j + 4 * h}, {V_B[st]}, {j * 16 * STR + kh * 64 + h * 16}")
    return ins


def emit_ds_set(p, kh, st):
    dl = ds_loads_list(p, kh, st)
    if not dl:
        return
    msb(0x40 if p == 1 else 0x00)
    for ins in dl:
        e(ins)


def emit_wmma_range(p, i_list):
    if DIAG in ("nowmma", "tdmonly"):
        return
    a0 = SET[p] & 255
    b0 = (SET[p] + MI * 8) & 255
    src01_msb = 0x05 if p == 1 else 0x00
    for i in i_list:
        for j in range(NJ):
            reg = acc_reg(i, j)
            ab = reg >> 8  # 2 or 3
            msb((ab << 6) | (ab << 4) | src01_msb)
            r = reg & 255
            if REUSE and j > 0:
                e(
                    f"    G1250_V_WMMA_F32_16X16X32_BF16_M {r}, R_VSRC({a0 + 8 * i}), R_VSRC({b0 + 8 * j}), R_VSRC({r}), 28"
                )  # matrix_a_reuse + op_sel_hi 3 (LLVM's WMMA encoding)
            else:
                e(f"    G1250_V_WMMA_F32_16X16X32_BF16 {r}, {a0 + 8 * i}, {b0 + 8 * j}, {r}")


def emit_step(p_w, p_d, kh_d, st_d):
    if IL_MODE > 0:
        dl = ds_loads_list(p_d, kh_d, st_d)
        if not dl:
            emit_wmma_range(p_w, range(MI))
            return
        if DIAG in ("nowmma", "tdmonly"):
            emit_ds_set(p_d, kh_d, st_d)
            return
        ds_msb = 0x40 if p_d == 1 else 0x00
        di = 0
        if IL_MODE == 1:
            # Spread all DS loads across first MI//2 rows (leave last MI//2 rows purely WMMA!)
            slots = max(1, MI // 2)
            per = (len(dl) + slots - 1) // slots
            for i in range(MI):
                if di < len(dl):
                    msb(ds_msb)
                    for _ in range(min(per, len(dl) - di)):
                        e(dl[di])
                        di += 1
                emit_wmma_range(p_w, [i])
        elif IL_MODE == 2:
            # Lead with i=0 WMMA first (zero bubble!), then spread DS across i=1..MI//2, finish with pure WMMA!
            emit_wmma_range(p_w, [0])
            slots = max(1, MI // 2)
            per = (len(dl) + slots - 1) // slots
            for i in range(1, MI):
                if di < len(dl):
                    msb(ds_msb)
                    for _ in range(min(per, len(dl) - di)):
                        e(dl[di])
                        di += 1
                emit_wmma_range(p_w, [i])
        elif IL_MODE == 3:
            # Even interleave across all MI rows (small batches, 4 DS per 8 WMMAs)
            per = (len(dl) + MI - 1) // MI
            for i in range(MI):
                if di < len(dl):
                    msb(ds_msb)
                    for _ in range(min(per, len(dl) - di)):
                        e(dl[di])
                        di += 1
                emit_wmma_range(p_w, [i])
        msb(0)
        return
    if WM_LEAD > 0:
        emit_wmma_range(p_w, range(WM_LEAD))
        emit_ds_set(p_d, kh_d, st_d)
        emit_wmma_range(p_w, range(WM_LEAD, MI))
    else:
        emit_ds_set(p_d, kh_d, st_d)
        emit_wmma_range(p_w, range(MI))


def tdm_issue(st, label):
    e(f"    R4_S_CMP_EQ_U32 {S_WAVE}, R_IMM(0)")
    e(f"    R4_S_CBRANCH_SCC0 {label}")
    if MC_A or MC_B:
        e("    G1250_S_BARRIER_SIGNAL 0xC3   ; s_barrier_signal -3")
        e("    G1250_S_BARRIER_WAIT 0xfffd   ; s_barrier_wait -3")
    e(f"    R4_S_MOV_B32_LIT {S_AD0 + 1}, {st * STAGE}")
    if DIAG not in ("notdm", "wmmaonly"):
        if TH_A != "TDM_FLAG_DEFAULT":
            e(f"    G1250_TENSOR_LOAD_TO_LDS {S_AD0}, {S_AD1}, {TH_A}")
        else:
            e(f"    G1250_TENSOR_LOAD_TO_LDS {S_AD0}, {S_AD1}")
    e(f"    R4_S_MOV_B32_LIT {S_BD0 + 1}, {st * STAGE + A_BYTES}")
    if DIAG not in ("notdm", "wmmaonly"):
        if TH_B != "TDM_FLAG_DEFAULT":
            e(f"    G1250_TENSOR_LOAD_TO_LDS {S_BD0}, {S_BD1}, {TH_B}")
        else:
            e(f"    G1250_TENSOR_LOAD_TO_LDS {S_BD0}, {S_BD1}")
    for d0 in (S_AD0, S_BD0):
        e(f"    R4_S_ADD_CO_U32 {d0 + 2}, {d0 + 2}, {S_T1}")
        e(f"    R4_S_ADD_CO_CI_U32 {d0 + 3}, {d0 + 3}, R_IMM(0)")
    e(f"{label}:")


# --- Kernel Descriptor (1024 VGPRs -> rsrc1=0xc00f003f, kernarg_preload=10 dwords) ---
e(f"; {NAME}.asm - 4-wave 1024-VGPR 256x256x128 BF16 Multicast GEMM (C={CX}x{CY} MC={MC_A}{MC_B})")
e("bits 64")
e('%include "gfx1250_ext.inc"')
e(f"    dd {LDS}  ; group_segment_fixed_size")
e("    dd 0, 40, 0")
e("    dq 256")
e("    times 20 db 0")
e("    dd 0x00000a70  ; compute_pgm_rsrc3")
e("    dd 0xc00f003f  ; compute_pgm_rsrc1: 1024 VGPRs (1 wave/SIMD)")
e(f"    dd 0x{(0x380 | (12 << 1)):08x}  ; compute_pgm_rsrc2: 12 user SGPRs (preload)")
e("    dw 0x0408")
e("    dw 10  ; kernarg_preload: 10 dwords")
e("    dd 0")
e("    times (256 - 64) db 0")

for d in range(9, -1, -1):
    e(f"    R4_S_MOV_B32 {S_C + d}, {2 + d}")

if CLUSTER:
    e(f"    R4_S_MOV_B32 {S_T6}, 114   ; ttmp6")
    e(f"    G1250_S_BFE_U32 {S_CXI}, {S_T6}, 255, 0x40000")
    e(f"    G1250_S_BFE_U32 {S_CYI}, {S_T6}, 255, 0x40004")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {CX}")
    e(f"    R4_S_MUL_I32 {S_TILE}, S_TTMP9, {S_T0}")
    e(f"    R4_S_ADD_CO_U32 {S_TILE}, {S_TILE}, {S_CXI}")
    e(f"    G1250_S_BFE_U32 {S_MBLK}, 115, 255, 0x100000")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {CY}")
    e(f"    R4_S_MUL_I32 {S_MBLK}, {S_MBLK}, {S_T0}")
    e(f"    R4_S_ADD_CO_U32 {S_MBLK}, {S_MBLK}, {S_CYI}")
else:
    e(f"    R4_S_MOV_B32 {S_TILE}, S_TTMP9")
    e(f"    G1250_S_BFE_U32 {S_MBLK}, 115, 255, 0x100000")

e(f"    R4_V_LSHRREV_B32_E32 {V_T0}, R_IMM(5), {V_TID}")
e(f"    R4_V_READFIRSTLANE_B32 {S_WAVE}, {V_T0}")
e(f"    R4_S_LSHR_B32 {S_WM}, {S_WAVE}, R_IMM(1)")  # wm = wave >> 1 (0..1)
e(f"    R4_S_AND_B32 {S_WN}, {S_WAVE}, R_IMM(1)")  # wn = wave & 1  (0..1)
e(f"    R4_V_AND_B32_E32 {V_LR}, R_IMM(15), {V_TID}")
e(f"    R4_V_LSHRREV_B32_E32 {V_HALF}, R_IMM(4), {V_TID}")
e(f"    R4_V_AND_B32_E32 {V_HALF}, R_IMM(1), {V_HALF}")

e(f"    R4_S_LSHR_B32 {S_NK}, {S_K}, R_IMM(7)")
e(f"    R4_S_LSHL_B32 {S_ROWB}, {S_K}, R_IMM(1)")

# X TDM descriptor
e(f"    R4_S_MOV_B32_LIT {S_T0}, {MT_M}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_MBLK}, {S_T0}")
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
    e(f"    R4_S_LSHL_B32 {S_AD1}, {S_AD1}, {S_T0}")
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

# W TDM descriptor
e(f"    R4_S_MOV_B32_LIT {S_T0}, {MT_N}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_TILE}, {S_T0}")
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
    e(f"    R4_S_LSHL_B32 {S_BD1}, {S_BD1}, {S_CXI}")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x{TDM_D1_DW0:08x}")
    e(f"    R4_S_OR_B32 {S_BD1}, {S_BD1}, {S_T0}")
else:
    e(f"    R4_S_MOV_B32_LIT {S_BD1}, 0x{TDM_D1_DW0:08x}")
e(f"    R4_S_MOV_B32_LIT {S_BD1 + 1}, {ROWB << 16}")
e(f"    R4_S_MOV_B32_LIT {S_BD1 + 2}, {MT_N << 16}")
e(f"    R4_S_MOV_B32_LIT {S_BD1 + 3}, {ROWB << 16}")
e(f"    R4_S_MOV_B32_LIT {S_BD1 + 4}, {MT_N}")
e(f"    R4_S_MOV_B32 {S_BD1 + 5}, {S_ROWB}")
e(f"    R4_S_MOV_B32 {S_BD1 + 6}, R_IMM(0)")
e(f"    R4_S_MOV_B32 {S_BD1 + 7}, R_IMM(0)")

# Per-lane LDS addresses
e(f"    R4_V_LSHLREV_B32_E32 {V_T0}, R_IMM(5), {V_HALF}")
e(f"    R4_S_MOV_B32_LIT 59, {STR}")
e(f"    R4_V_MUL_LO_U32 {V_BL}, R_VSRC({V_LR}), 59")
e(f"    R4_V_ADD_NC_U32_E32 {V_BL}, R_VSRC({V_BL}), {V_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {WR * STR}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_WM}, {S_T0}")
e(f"    R4_V_ADD_NC_U32_E32 {V_AL}, {S_T0}, {V_BL}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {WC * STR}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_WN}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT 59, {A_BYTES}")
e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, 59")
e(f"    R4_V_ADD_NC_U32_E32 {V_BL}, {S_T0}, {V_BL}")
for st in range(NST):
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {st * STAGE}")
    e(f"    R4_V_ADD_NC_U32_E32 {V_A[st]}, {S_T0}, {V_AL}")
    e(f"    R4_V_ADD_NC_U32_E32 {V_B[st]}, {S_T0}, {V_BL}")

# Precompute V_ST
e(f"    R4_V_LSHLREV_B32_E32 {V_T0}, R_IMM(3), {V_HALF}")
e(f"    R4_V_MUL_LO_U32 {V_ST}, R_VSRC({V_T0}), {S_N}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {MT_N}")
e(f"    R4_S_MUL_I32 {S_T1}, {S_TILE}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {WC}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_WN}, {S_T0}")
e(f"    R4_S_ADD_CO_U32 {S_T1}, {S_T1}, {S_T0}")
e(f"    R4_V_ADD_NC_U32_E32 {V_ST}, {S_T1}, {V_ST}")
e(f"    R4_V_ADD_NC_U32_E32 {V_ST}, R_VSRC({V_ST}), {V_LR}")
e(f"    R4_V_LSHLREV_B32_E32 {V_ST}, R_IMM(2), {V_ST}")
e(f"    R4_S_MOV_B32_LIT {S_T1}, {ROWB}")

# Prologue: issue NST-1 stages, zero accumulators in Banks 2 & 3 while TDM runs!
PRE_STAGES = NST - 1
for st in range(PRE_STAGES):
    tdm_issue(st, f".pro{st}")
msb(0x80)  # dst=2 (v512..v767)
for r in range(min(256, NACC)):
    e(f"    R4_V_MOV_B32_E32 {r}, R_IMM(0)")
if NACC > 256:
    msb(0xC0)  # dst=3 (v768..v1023)
    for r in range(NACC - 256):
        e(f"    R4_V_MOV_B32_E32 {r}, R_IMM(0)")
msb(0)
e(WAIT_VA_VDST0)
e(f"    G1250_S_WAIT_TENSORCNT {(PRE_STAGES - 1) * 2}")
e("    R4_S_BARRIER")
emit_ds_set(0, 0, 0)
e(f"    R4_S_MOV_B32 {S_KI}, R_IMM(0)")
e("    R4_S_WAIT_DSCNT 0")

if NST == 2:
    # Issue stage 1 TDM immediately (100% overlap!)
    e(f"    R4_S_CMP_LT_U32 R_IMM(1), {S_NK}")
    e("    R4_S_CBRANCH_SCC0 .pro_no_st1")
    tdm_issue(1, ".pro_no_st1")
    for st in range(2):
        nx = st ^ 1
        e(f".k{st}:")
        # At .k0 entry (both from prologue and from loop back-edge .k1):
        # ensure hardware vgpr_msb matches `mode` by resetting to 0 at loop back-edge!
        for kh in range(3):
            p_w = kh & 1
            p_d = 1 - p_w
            emit_step(p_w, p_d, kh + 1, st)
            e("    R4_S_WAIT_DSCNT 0")
        e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM(1)")
        e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
        e("    R4_S_CBRANCH_SCC0 .last")
        e("    G1250_S_WAIT_TENSORCNT 0")
        e("    R4_S_BARRIER")
        e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM(2)")
        e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
        e(f"    R4_S_CBRANCH_SCC0 .skip_tdm_{st}")
        tdm_issue(st, f".skip_tdm_{st}")
        emit_step(1, 0, 0, nx)
        e("    R4_S_WAIT_DSCNT 0")
        e(f"    R4_S_ADD_CO_U32 {S_KI}, {S_KI}, R_IMM(1)")
    msb(0)
    e("    R4_S_BRANCH .k0")
else:
    # NST == 3: 2 TDM stages in flight at all times!
    for st in range(3):
        nx = (st + 1) % 3
        rf = (st + 2) % 3
        e(f".k{st}:")
        e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM(2)")
        e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
        e(f"    R4_S_CBRANCH_SCC0 .ni_{st}")
        tdm_issue(rf, f".ni_{st}")
        for kh in range(3):
            p_w = kh & 1
            p_d = 1 - p_w
            emit_step(p_w, p_d, kh + 1, st)
            e("    R4_S_WAIT_DSCNT 0")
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
        emit_step(1, 0, 0, nx)
        e("    R4_S_WAIT_DSCNT 0")
        e(f"    R4_S_ADD_CO_U32 {S_KI}, {S_KI}, R_IMM(1)")
    msb(0)
    e("    R4_S_BRANCH .k0")

e(".last:")
e("    R4_S_WAIT_DSCNT 0")
emit_wmma_range(1, range(MI))
msb(0)

# Epilogue: hoisted fast path + slow masked path
S_LR, S_EX, S_SV = 59, 63, 64
e(WAIT_VA_VDST0)
e(f"    R4_S_MOV_B32_LIT {S_T0}, {WR}")
e(f"    R4_S_MUL_I32 {S_LR}, {S_WM}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {MT_M}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_MBLK}, {S_T0}")
e(f"    R4_S_ADD_CO_U32 {S_LR}, {S_LR}, {S_T0}")
e(f"    R4_S_MOV_B32 {S_SV}, S_EXEC_LO")

e(f"    R4_S_MOV_B32_LIT {S_T0}, {WR}")
e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_LR}, {S_T0}")
e(f"    R4_S_CMP_LT_U32 {S_M}, {S_T0}")
e("    R4_S_CBRANCH_SCC1 .epi_slow")
e(f"    R4_S_LSHL_B32 {S_T1}, {S_N}, R_IMM(2)")
e(f"    R4_S_MUL_I32 {S_T0}, {S_LR}, {S_T1}")
e(f"    G1250_S_MUL_HI_U32 58, {S_LR}, {S_T1}")
e(f"    R4_S_ADD_CO_U32 60, {S_C}, {S_T0}")
e(f"    R4_S_ADD_CO_CI_U32 61, {S_C + 1}, 58")
e(f"    R4_S_LSHL_B32 62, {S_T1}, R_IMM(3)")
e(f"    R4_S_ADD_CO_U32 62, 62, {S_T1}")
for i in range(MI):
    for v in range(8):
        for j in range(NJ):
            reg = acc_reg(i, j) + v
            msb((reg >> 8) << 2)  # src1 (vdata) in bank 2 (0x08) or bank 3 (0x0c)
            e(f"    R4_GLOBAL_STORE_B32 {V_ST}, {reg & 255}, 60, {64 * j}")
        if v < 7:
            e(f"    R4_S_ADD_CO_U32 60, 60, {S_T1}")
            e("    R4_S_ADD_CO_CI_U32 61, 61, R_IMM(0)")
        elif i < MI - 1:
            e("    R4_S_ADD_CO_U32 60, 60, 62")
            e("    R4_S_ADD_CO_CI_U32 61, 61, R_IMM(0)")
msb(0)
e("    R4_S_BRANCH .epi_done")
e(".epi_slow:")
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
            reg = acc_reg(i, j) + v
            msb((reg >> 8) << 2)
            e(f"    R4_GLOBAL_STORE_B32 {V_ST}, {reg & 255}, 60, {64 * j}")
        msb(0)
e(".epi_done:")
e(f"    R4_S_MOV_B32 S_EXEC_LO, {S_SV}")
e("    R4_S_WAIT_STORECNT 0")
e("    R4_S_ENDPGM")
e("    times 4096 dd 0xBF800000")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / f"{NAME}.asm").write_text("\n".join(out) + "\n")
print(f"{NAME}: 4-wave 1024-VGPR 256x256x128 C={CX}x{CY} MC={MC_A}{MC_B} LDS={LDS}")
