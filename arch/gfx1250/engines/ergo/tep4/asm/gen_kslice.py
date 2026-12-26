# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Hand-written gfx1250 BF16 decode GEMM, K split inside the workgroup (no global partials).

Y[m, n] = bf16(sum_k X[m, k] * W[n, k])

Workgroup = 112 rows (7 WMMA m tiles) x 128 columns, all of K; its 4 waves each stream one K quarter through
their own TDM ring (no barriers in the K loop): 32-deep steps of 112 X rows and 128 W rows into 4 private LDS
stages (rows 64 B + 16 B pad: 80 B stride, conflict-free ds_load_b128 of 16 rows), 3 steps in flight, two
fragment sets (step k computes on set k % 2 while set (k+1) % 2 loads). Then the waves' fp32 partials meet in
LDS (column-major, 464 B a column: conflict-free b128 stores), and wave w sums columns 32 w .. 32 w + 31 and
stores bf16. For N tiles a multiple of 8, the 4 m blocks of one N tile run on one XCD (hardware id % 8), so
the W tile is read from HBM once and from that XCD's L2 3 more times.
MI455X 2026-12-17 (GPU 2), exact (bf16 out): wo 21.2 us, l0up 66.6 us: slower than gen_gemm.py's 448-row split-K
(14.4 / 39.0 us with fp32 partials). Both designs move ~50 GB/s into each workgroup (~12.5 TB/s over the GPU),
so the bound is the total L2->CU bytes; this design moves 252 MB for wo against 151 MB. Kept as the reference
for the in-workgroup LDS reduction. Lever not tried: TDM multicast (descriptor group1 [15:0]) of the X tile to
the workgroups of a cluster that share its rows.
Kernargs: +0 Y (bf16 [M, N]), +8 X (bf16 [M, K]), +16 W (bf16 [N, K]), +24 M, +28 N, +32 K.
Grid = 4 * (N / 128) workgroups of 128 threads; M <= 448, N % 1024 == 0, K % 128 == 0, K / 128 >= 4.
"""

import sys
from pathlib import Path

LICENSE_HEADER = "; Copyright (C) 2026 Advanced Micro Devices, Inc.\n; SPDX-License-Identifier: MIT\n\n"

NAME = sys.argv[1] if len(sys.argv) > 1 else "ergo_asm_kslice"
BM, BN, BK = 112, 128, 32
MI, NJ = BM // 16, BN // 16
ROWB, PADB = BK * 2, 16
STR = ROWB + PADB
A_BYTES, B_BYTES = BM * STR, BN * STR
STAGE = A_BYTES + B_BYTES  # one wave's stage
NST = 4
WAVE_LDS = NST * STAGE
PSTR = 464  # partials: bytes a column (112 rows + pad)
P_WAVE = BN * PSTR
LDS = max(4 * WAVE_LDS, 4 * P_WAVE)
assert LDS <= 327680, LDS
TDM_D1_DW0 = (1 << 20) | (3 << 22) | (3 << 25)  # u8, pad every 16 dwords (64 B) by 4 dwords (16 B)

V_TID, V_LR, V_HALF = 0, 1, 2
V_A = [3, 4, 5, 6]  # this wave's lane address of A in stage s
V_B = [7, 8, 9, 10]
V_P, V_Q, V_YO = 11, 12, 13  # partial store address, reduce read address, output lane offset
V_T0 = 14
SET = [16, 136]
ACC = 256
S_Y, S_X, S_W = 4, 6, 8
S_M, S_N, S_K = 10, 11, 12
S_WAVE, S_MB, S_TN, S_NK = 14, 15, 16, 17
S_ROWB = 18
S_AD0, S_AD1, S_BD0, S_BD1 = 20, 24, 32, 40
S_LBASE = 48  # this wave's LDS ring base
S_KI, S_T0, S_T1, S_T2 = 54, 56, 57, 58

out = []


def e(s=""):
    out.append(s)


mode = 0


def msb(m):
    global mode
    if m != mode:
        e(f"    G1250_S_SET_VGPR_MSB 0x{(mode << 8) | m:x}")
        mode = m


WAIT_VA_VDST0 = "    G1250_S_WAIT_ALU 0x0f9f   ; depctr_va_vdst(0)"
WAIT_VA_SDST0 = "    G1250_S_WAIT_ALU 0xf19f   ; depctr_va_sdst(0)"


def acc_reg(i, j):
    return ACC + 8 * (i * NJ + j)


def wmma_set(p):
    a0, b0 = SET[p], SET[p] + MI * 8
    for i in range(MI):
        for j in range(NJ):
            r = acc_reg(i, j)
            bank = r >> 8
            msb((bank << 4) | (bank << 6))
            e(f"    G1250_V_WMMA_F32_16X16X32_BF16 {r & 255}, {a0 + 8 * i}, {b0 + 8 * j}, {r & 255}")
    msb(0)


def ds_set(p, st):
    a0, b0 = SET[p], SET[p] + MI * 8
    for i in range(MI):
        for h in range(2):
            e(f"    R4_DS_LOAD_B128 {a0 + 8 * i + 4 * h}, {V_A[st]}, {i * 16 * STR + h * 16}")
    for j in range(NJ):
        for h in range(2):
            e(f"    R4_DS_LOAD_B128 {b0 + 8 * j + 4 * h}, {V_B[st]}, {j * 16 * STR + h * 16}")


def tdm_issue(st):
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {st * STAGE}")
    e(f"    R4_S_ADD_CO_U32 {S_AD0 + 1}, {S_LBASE}, {S_T0}")
    e(f"    G1250_TENSOR_LOAD_TO_LDS {S_AD0}, {S_AD1}")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {st * STAGE + A_BYTES}")
    e(f"    R4_S_ADD_CO_U32 {S_BD0 + 1}, {S_LBASE}, {S_T0}")
    e(f"    G1250_TENSOR_LOAD_TO_LDS {S_BD0}, {S_BD1}, TDM_FLAG_TH_NT")
    for d0 in (S_AD0, S_BD0):
        e(f"    R4_S_ADD_CO_U32 {d0 + 2}, {d0 + 2}, R_IMM({ROWB})")
        e(f"    R4_S_ADD_CO_CI_U32 {d0 + 3}, {d0 + 3}, R_IMM(0)")


def desc(d0, d1, base, rows_sreg, rows_tile):
    """d0[2:3] = base (already offset), flags; d1 = 2-D tile rows_tile x ROWB bytes, stride K*2."""
    e(f"    R4_S_MOV_B32 {d0}, R_IMM(1)")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x01FFFFFF")
    e(f"    R4_S_AND_B32 {d0 + 3}, {d0 + 3}, {S_T0}")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x80000000")
    e(f"    R4_S_OR_B32 {d0 + 3}, {d0 + 3}, {S_T0}")
    e(f"    R4_S_MOV_B32_LIT {d1}, 0x{TDM_D1_DW0:08x}")
    e(f"    R4_S_MOV_B32_LIT {d1 + 1}, {ROWB << 16}")
    e(f"    R4_S_LSHL_B32 {d1 + 2}, {rows_sreg}, R_IMM(16)")
    e(f"    R4_S_MOV_B32_LIT {d1 + 3}, {ROWB << 16}")
    e(f"    R4_S_MOV_B32_LIT {d1 + 4}, {rows_tile}")
    e(f"    R4_S_MOV_B32 {d1 + 5}, {S_ROWB}")
    e(f"    R4_S_MOV_B32 {d1 + 6}, R_IMM(0)")
    e(f"    R4_S_MOV_B32 {d1 + 7}, R_IMM(0)")


e(f"; {NAME}.asm - generated by gen_kslice.py (hand-written gfx1250 BF16 decode GEMM, in-workgroup K split)")
e("bits 64")
e('%include "gfx1250_ext.inc"')
e(f"    dd {LDS}  ; group_segment_fixed_size")
e("    dd 0, 40, 0")
e("    dq 256")
e("    times 20 db 0")
e("    dd 0x00000a70  ; compute_pgm_rsrc3")
e("    dd 0xc00f003f  ; compute_pgm_rsrc1: 1024 VGPRs")
e("    dd 0x00000384  ; compute_pgm_rsrc2")
e("    dw 0x0408")
e("    dw 0")
e("    dd 0")
e("    times (256 - 64) db 0")
e("    G1250_S_SETREG_IMM32_B32 0x641, 1")
e("    R4_S_MOV_B32 2, S_TTMP9")
e(f"    R4_S_LOAD_B256 {S_Y}, 0, 0")
e(f"    R4_S_LOAD_B32 {S_K}, 0, 32")
e("    R4_S_WAIT_KMCNT 0")
e(f"    R4_V_LSHRREV_B32_E32 {V_T0}, R_IMM(5), {V_TID}")
e(f"    R4_V_READFIRSTLANE_B32 {S_WAVE}, {V_T0}")
e(WAIT_VA_SDST0)
e(f"    R4_V_AND_B32_E32 {V_LR}, R_IMM(15), {V_TID}")
e(f"    R4_V_LSHRREV_B32_E32 {V_HALF}, R_IMM(4), {V_TID}")
e(f"    R4_V_AND_B32_E32 {V_HALF}, R_IMM(1), {V_HALF}")
# hardware id p: XCD p % 8; m block = (p / 8) % 4; N tile = p % 8 + 8 (p / 32)
e(f"    R4_S_LSHR_B32 {S_MB}, 2, R_IMM(3)")
e(f"    R4_S_AND_B32 {S_MB}, {S_MB}, R_IMM(3)")
e(f"    R4_S_AND_B32 {S_TN}, 2, R_IMM(7)")
e(f"    R4_S_LSHR_B32 {S_T0}, 2, R_IMM(5)")
e(f"    R4_S_LSHL_B32 {S_T0}, {S_T0}, R_IMM(3)")
e(f"    R4_S_ADD_CO_U32 {S_TN}, {S_TN}, {S_T0}")
e(f"    R4_S_LSHL_B32 {S_ROWB}, {S_K}, R_IMM(1)")
e(f"    R4_S_LSHR_B32 {S_NK}, {S_K}, R_IMM(7)")  # steps a wave: K / 4 / 32
# k start bytes of this wave: wave * K/4 * 2 = wave * K / 2
e(f"    R4_S_LSHR_B32 {S_T2}, {S_K}, R_IMM(1)")
e(f"    R4_S_MUL_I32 {S_T2}, {S_T2}, {S_WAVE}")
# A: rows 112 mb .. of X
e(f"    R4_S_MOV_B32_LIT {S_T0}, {BM}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_MB}, {S_T0}")
e(f"    R4_S_MUL_I32 {S_T1}, {S_T0}, {S_ROWB}")
e(f"    R4_S_ADD_CO_U32 {S_AD0 + 2}, {S_X}, {S_T1}")
e(f"    R4_S_ADD_CO_CI_U32 {S_AD0 + 3}, {S_X + 1}, R_IMM(0)")
e(f"    R4_S_ADD_CO_U32 {S_AD0 + 2}, {S_AD0 + 2}, {S_T2}")
e(f"    R4_S_ADD_CO_CI_U32 {S_AD0 + 3}, {S_AD0 + 3}, R_IMM(0)")
e(f"    R4_S_SUB_CO_U32 {S_T1}, {S_M}, {S_T0}")  # rows of X left from this block
e(f"    R4_S_MOV_B32_LIT {S_T0}, {BM}")
e(f"    R4_S_CMP_LT_U32 {S_T1}, {S_T0}")
e(f"    G1250_S_CSELECT_B32 {S_T1}, {S_T1}, {S_T0}")
e(f"    R4_S_MOV_B32 59, {S_T1}")
desc(S_AD0, S_AD1, None, 59, BM)
# B: rows 128 tn .. of W
e(f"    R4_S_LSHL_B32 {S_T0}, {S_TN}, R_IMM(7)")
e(f"    R4_S_MUL_I32 {S_T1}, {S_T0}, {S_ROWB}")
e(f"    R4_S_ADD_CO_U32 {S_BD0 + 2}, {S_W}, {S_T1}")
e(f"    R4_S_ADD_CO_CI_U32 {S_BD0 + 3}, {S_W + 1}, R_IMM(0)")
e(f"    R4_S_ADD_CO_U32 {S_BD0 + 2}, {S_BD0 + 2}, {S_T2}")
e(f"    R4_S_ADD_CO_CI_U32 {S_BD0 + 3}, {S_BD0 + 3}, R_IMM(0)")
e(f"    R4_S_MOV_B32_LIT 59, {BN}")
desc(S_BD0, S_BD1, None, 59, BN)
# LDS ring of this wave + lane addresses
e(f"    R4_S_MOV_B32_LIT {S_T0}, {WAVE_LDS}")
e(f"    R4_S_MUL_I32 {S_LBASE}, {S_WAVE}, {S_T0}")
e(f"    R4_V_LSHLREV_B32_E32 {V_T0}, R_IMM(5), {V_HALF}")  # 32 half
e(f"    R4_S_MOV_B32_LIT {S_T0}, {STR}")
e(f"    R4_V_MUL_LO_U32 {V_T0 + 1}, R_VSRC({V_LR}), {S_T0}")
e(f"    R4_V_ADD_NC_U32_E32 {V_T0 + 1}, R_VSRC({V_T0 + 1}), {V_T0}")  # lr * STR + 32 half
e(f"    R4_V_ADD_NC_U32_E32 {V_T0 + 1}, {S_LBASE}, {V_T0 + 1}")
for st in range(NST):
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {st * STAGE}")
    e(f"    R4_V_ADD_NC_U32_E32 {V_A[st]}, {S_T0}, {V_T0 + 1}")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {st * STAGE + A_BYTES}")
    e(f"    R4_V_ADD_NC_U32_E32 {V_B[st]}, {S_T0}, {V_T0 + 1}")
for r in range(ACC, ACC + MI * NJ * 8):
    msb((r >> 8) << 6)
    e(f"    R4_V_MOV_B32_E32 {r & 255}, R_IMM(0)")
msb(0)
# prologue: steps 0, 1, 2; set0 <- step 0
for st in range(3):
    tdm_issue(st)
e(WAIT_VA_VDST0)
e("    G1250_S_WAIT_TENSORCNT 4")
ds_set(0, 0)
e(f"    R4_S_MOV_B32 {S_KI}, R_IMM(0)")
e("    R4_S_WAIT_DSCNT 0")
for st in range(NST):
    p, nx = st % 2, (st + 1) % NST
    e(f".k{st}:")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM(3)")
    e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
    e(f"    R4_S_CBRANCH_SCC0 .ni_{st}")
    tdm_issue((st + 3) % NST)
    e("    G1250_S_WAIT_TENSORCNT 4")  # step k+1 landed (k+2, k+3 in flight)
    e(f"    R4_S_BRANCH .ld_{st}")
    e(f".ni_{st}:")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM(1)")
    e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
    e(f"    R4_S_CBRANCH_SCC0 .nl_{st}")
    e("    G1250_S_WAIT_TENSORCNT 0")  # tail: wait all (at most steps k+1, k+2 outstanding)
    e(f".ld_{st}:")
    e(WAIT_VA_VDST0)  # set (k+1) % 2: last read by the previous step's WMMAs
    ds_set(1 - p, nx)
    e(f".nl_{st}:")
    wmma_set(p)
    e("    R4_S_WAIT_DSCNT 0")
    e(f"    R4_S_ADD_CO_U32 {S_KI}, {S_KI}, R_IMM(1)")
    e(f"    R4_S_CMP_LT_U32 {S_KI}, {S_NK}")
    e("    R4_S_CBRANCH_SCC0 .kdone")
e("    R4_S_BRANCH .k0")
e(".kdone:")
# ---- partials to LDS: P[w][col][row] fp32, column stride PSTR; tile (i, j): col = 16 j + lr, rows 16 i + 8 half + v
e(f"    R4_S_MOV_B32_LIT {S_T0}, {PSTR}")
e(f"    R4_V_MUL_LO_U32 {V_P}, R_VSRC({V_LR}), {S_T0}")
e(f"    R4_V_LSHLREV_B32_E32 {V_T0}, R_IMM(5), {V_HALF}")  # 8 half rows * 4 B
e(f"    R4_V_ADD_NC_U32_E32 {V_P}, R_VSRC({V_P}), {V_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {P_WAVE}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_WAVE}, {S_T0}")
e(f"    R4_V_ADD_NC_U32_E32 {V_P}, {S_T0}, {V_P}")
e(WAIT_VA_VDST0)
e("    R4_S_BARRIER")  # every wave is done with its ring before partials overwrite the LDS
for i in range(MI):
    for j in range(NJ):
        r = acc_reg(i, j)
        for h in range(2):
            rr = r + 4 * h
            msb((rr >> 8) << 2)  # data = src1 slot
            e(f"    R4_DS_STORE_B128 {V_P}, {rr & 255}, {j * 16 * PSTR + i * 64 + h * 16}")
msb(0)
e("    R4_S_WAIT_DSCNT 0")
e("    R4_S_BARRIER")
# ---- reduce: wave w, lane l -> column c = 32 w + l; 4 rows a group, 7 groups a batch
e(f"    R4_V_AND_B32_E32 {V_T0}, R_IMM(31), {V_TID}")
e(f"    R4_S_LSHL_B32 {S_T0}, {S_WAVE}, R_IMM(5)")
e(f"    R4_V_ADD_NC_U32_E32 {V_T0}, {S_T0}, {V_T0}")  # c
e(f"    R4_S_MOV_B32_LIT {S_T0}, {PSTR}")
e(f"    R4_V_MUL_LO_U32 {V_Q}, R_VSRC({V_T0}), {S_T0}")  # c * PSTR
V_QS = [V_Q, 128, 129, 130]  # partial q's column address (DS offsets are 16 bits; P_WAVE > 65535 / 2)
for q in range(1, 4):
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {q * P_WAVE}")
    e(f"    R4_V_ADD_NC_U32_E32 {V_QS[q]}, {S_T0}, {V_Q}")
# output: Y + ((112 mb + row) * N + 128 tn + c) * 2; lane offset = (128 tn + c) * 2, row base in SGPRs
e(f"    R4_S_LSHL_B32 {S_T0}, {S_TN}, R_IMM(7)")
e(f"    R4_V_ADD_NC_U32_E32 {V_YO}, {S_T0}, {V_T0}")
e(f"    R4_V_LSHLREV_B32_E32 {V_YO}, R_IMM(1), {V_YO}")
e(WAIT_VA_VDST0)
e(f"    R4_S_MOV_B32_LIT {S_T0}, {BM}")
e(f"    R4_S_MUL_I32 {S_T2}, {S_MB}, {S_T0}")  # row0 = 112 mb
GR = 7
for b in range(BM // 4 // GR):
    if b:
        e("    G1250_S_WAIT_ALU 0xff83   ; depctr_vm_vsrc(0): the last batch's stores have read their data")
    for g in range(GR):
        r0 = (b * GR + g) * 4
        for q in range(4):
            e(f"    R4_DS_LOAD_B128 {16 + 16 * g + 4 * q}, {V_QS[q]}, {r0 * 4}")
    e("    R4_S_WAIT_DSCNT 0")
    for g in range(GR):
        base = 16 + 16 * g
        for q in range(1, 4):
            for t in range(4):
                e(f"    R4_V_ADD_F32_E32 {base + t}, R_VSRC({base + t}), {base + 4 * q + t}")
        e(f"    G1250_V_CVT_PK_BF16_F32 {base}, R_VSRC({base}), R_VSRC({base + 1})")
        e(f"    G1250_V_CVT_PK_BF16_F32 {base + 1}, R_VSRC({base + 2}), R_VSRC({base + 3})")
    e(WAIT_VA_VDST0)
    for g in range(GR):
        base = 16 + 16 * g
        r0 = (b * GR + g) * 4
        for t in range(4):
            # row = row0 + r0 + t < M ?
            e(f"    R4_S_MOV_B32_LIT {S_T0}, {r0 + t}")
            e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T2}, {S_T0}")
            e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_M}")
            e(f"    R4_S_CBRANCH_SCC0 .skip_{b}_{g}_{t}")
            e(f"    R4_S_MUL_I32 {S_T0}, {S_T0}, {S_N}")
            e(f"    R4_S_LSHL_B32 {S_T0}, {S_T0}, R_IMM(1)")
            e(f"    R4_S_ADD_CO_U32 60, {S_Y}, {S_T0}")
            e(f"    R4_S_ADD_CO_CI_U32 61, {S_Y + 1}, R_IMM(0)")
            op = "G1250_GLOBAL_STORE_B16" if t % 2 == 0 else "G1250_GLOBAL_STORE_D16_HI_B16"
            e(f"    {op} {V_YO}, {base + t // 2}, 60")
            e(f".skip_{b}_{g}_{t}:")
e("    R4_S_WAIT_STORECNT 0")
e("    R4_S_ENDPGM")
# instruction prefetch reads past the end of the code: a dispatch faulted (permission, client TCP) at
# code + 20 KB when krun's allocation (image + 4 KB, page rounded) ended there; pad like s_code_end does
e("    times 4096 dd 0xBF800000   ; s_nop padding (the verifier rejects s_code_end)")
OUT = Path(__file__).resolve().parent
(OUT / f"{NAME}.asm").write_text(LICENSE_HEADER + "\n".join(out) + "\n")
U = NAME.upper()
(OUT / f"{NAME}.inc").write_text(
    LICENSE_HEADER
    + f"%define {U}_BLOCK_X 128\n%define {U}_LDS {LDS}\n%define {U}_KARG_SIZE 40\n%define {U}_VGPRS 1024\n"
    f"%define {U}_KA_Y 0\n%define {U}_KA_X 8\n%define {U}_KA_W 16\n%define {U}_KA_M 24\n%define {U}_KA_N 28\n"
    f"%define {U}_KA_K 32\n"
)
print(f"{NAME}: {BM}x{BN} a workgroup, K split over 4 waves, LDS {LDS} (ring {4 * WAVE_LDS}, partials {4 * P_WAVE})")
