# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Hand-written gfx1250 ASM generator for ergo_ag_consume & ergo_ag_consume_mx.

  python3 gen_ag_consume.py MX CH BLOCK [NAME] [OUT_DIR]

Exact drop-in ABI:
  MX=0 (ergo_ag_consume):    +0 XG, +8 XOut, +16 S (kargs 40 B)
  MX=1 (ergo_ag_consume_mx): +0 XG, +8 XOut, +16 XQ, +24 XS, +32 S (kargs 56 B)

Key optimizations over Gluon:
  1. Zero mid-kernel s_wait_storecnt 0 after reset stores (Gluon stalled ~8 us waiting for
     every reset store before writing XOut/XQ/XS!).
  2. (Kernargs come from s_load; the descriptor preloads none.)
  3. 64-bit SGPR base + 32-bit VGPR byte offset (half the VALU address math & fewer VGPRs).
  4. Zero LDS, zero workgroup barriers: each wave independently polls its own b128 lanes using
     packed 16-bit sentinel check + s_cmp_ne vcc_lo, 0!
  5. Direct hardware scale pass to v_cvt_scalef32_pk8_fp8_f32 (eliminates 4 v_pk_mul_f32/chunk).
  6. Multi-chunk per thread (CH=2048/4096/8192) to saturate 17 TB/s HBM with low dispatch overhead.
"""

import sys
from pathlib import Path

MX = int(sys.argv[1]) if len(sys.argv) > 1 else 1
CH = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
BLOCK = int(sys.argv[3]) if len(sys.argv) > 3 else 256
NAME = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] else f"agy_ag_{'mx_' if MX else ''}ch{CH}_b{BLOCK}"
OUT = Path(sys.argv[5]) if len(sys.argv) > 5 else Path(".")

H = 8192
NC = H // CH
assert H % CH == 0 and (NC & (NC - 1)) == 0
assert CH % (BLOCK * 8) == 0, f"CH={CH} must be multiple of BLOCK*8={BLOCK * 8}"
NVEC = CH // (BLOCK * 8)  # number of b128 (8 bf16) chunks per thread
assert NVEC >= 1 and NVEC <= 4

# VGPR allocation (<= 32 VGPRs for NVEC=1 -> max occupancy!):
# v0 = tid
# v1 = byte_off_bf16 (tid * 16)
# v2 = byte_off_fp8  (tid * 8)
# v3 = byte_off_xs   (tid >> 2)
# v[4:7]   = sentinel (0x80008000 x 4)
# v[8..8+4*NVEC-1] = loaded bf16 data (4 VGPRs per chunk)
# Temporaries for quant / poll: v[24..35]
V_TID = 0
V_OFF16 = 1
V_OFF8 = 2
V_OFFXS = 3
V_SENT = 4  # v[4:7]
V_DATA = 8  # v[8 : 8 + 4*NVEC]
V_F = 24  # v[24:31] = 8 fp32 values for quant (8 VGPRs)
V_T0, V_T1, V_T2, V_T3 = 32, 33, 34, 35
V_Q = 36  # v[36:37] = 8 fp8 packed output
V_MASK = 38  # tid & 3

# SGPR map (preloaded from s[2:11] -> s[4:13])
S_XG = 4  # s[4:5]
S_XO = 6  # s[6:7]
S_XQ = 8  # s[8:9]   (if MX)
S_XS = 10  # s[10:11] (if MX)
S_PID = 14
S_ROW = 15
S_C0 = 16
S_T0, S_T1, S_T2, S_T3 = 18, 19, 20, 21
S_SAV = 22

WAIT_VA_VDST0 = "    G1250_S_WAIT_ALU 0x0f9f   ; depctr_va_vdst(0)"

out = []


def e(s=""):
    out.append(s)


import math

nc_shift = int(math.log2(NC))
ch_shift = int(math.log2(CH))
stride_b16 = BLOCK * 16  # bytes between NVEC iterations in bf16
stride_b8 = BLOCK * 8  # bytes between NVEC iterations in fp8
stride_xs = BLOCK // 4  # bytes between NVEC iterations in xs

# Kernel Descriptor: <= 64 VGPRs (rsrc1 = 0xc00f0003 for 64 VGPRs, max waves/SIMD!)
# 0 LDS, kernarg_preload = 10 dwords (s[2:11])
kargs_sz = 56 if MX else 40
e(f"; {NAME}.asm - hand-written gfx1250 ergo_ag_consume{'_mx' if MX else ''} (CH={CH} BLOCK={BLOCK} NVEC={NVEC})")
e("bits 64")
e('%include "gfx1250_ext.inc"')
e("    dd 0  ; group_segment_fixed_size = 0")
e(f"    dd 0, {kargs_sz}, 0")
e("    dq 256")
e("    times 20 db 0")
e("    dd 0x000000b0  ; compute_pgm_rsrc3")
e("    dd 0xc00f0003  ; compute_pgm_rsrc1: 64 VGPRs (max occupancy)")
e("    dd 0x00000384  ; compute_pgm_rsrc2: 2 user SGPRs (kernarg ptr s[0:1])")
e("    dw 0x0408")
e("    dw 0  ; kernarg_preload: 0")
e("    dd 0")
e("    times (256 - 64) db 0")

# Load kernargs from s[0:1] -> s[4:11]
e(f"    G1250_S_LOAD_B256 {S_XG}, 0, 0, S_NULL")
e("    G1250_S_WAIT_KMCNT 0")

# pid = ttmp9; row = pid >> nc_shift; c0 = (pid & (NC-1)) << ch_shift
e(f"    R4_S_MOV_B32 {S_PID}, S_TTMP9")
if nc_shift > 0:
    e(f"    R4_S_LSHR_B32 {S_ROW}, {S_PID}, R_IMM({nc_shift})")
    e(f"    R4_S_AND_B32 {S_C0}, {S_PID}, R_IMM({NC - 1})")
    e(f"    R4_S_LSHL_B32 {S_C0}, {S_C0}, R_IMM({ch_shift})")
else:
    e(f"    R4_S_MOV_B32 {S_ROW}, {S_PID}")
    e(f"    R4_S_MOV_B32 {S_C0}, R_IMM(0)")

# Base element offset = row * 8192 + c0 (64-bit: row << 13 | c0)
# BF16 byte offset = (row << 14) + (c0 << 1)
e(f"    R4_S_LSHR_B32 {S_T1}, {S_ROW}, R_IMM(18)")  # hi32 of (row << 14)
e(f"    R4_S_LSHL_B32 {S_T0}, {S_ROW}, R_IMM(14)")  # lo32 of (row << 14)
e(f"    R4_S_LSHL_B32 {S_T2}, {S_C0}, R_IMM(1)")
e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, {S_T2}")
e(f"    R4_S_ADD_CO_CI_U32 {S_T1}, {S_T1}, R_IMM(0)")
# Advance S_XG and S_XO by bf16 byte offset
e(f"    R4_S_ADD_CO_U32 {S_XG}, {S_XG}, {S_T0}")
e(f"    R4_S_ADD_CO_CI_U32 {S_XG + 1}, {S_XG + 1}, {S_T1}")
e(f"    R4_S_ADD_CO_U32 {S_XO}, {S_XO}, {S_T0}")
e(f"    R4_S_ADD_CO_CI_U32 {S_XO + 1}, {S_XO + 1}, {S_T1}")

if MX:
    # FP8 byte offset = (row << 13) + c0
    e(f"    R4_S_LSHR_B32 {S_T1}, {S_ROW}, R_IMM(19)")
    e(f"    R4_S_LSHL_B32 {S_T0}, {S_ROW}, R_IMM(13)")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, {S_C0}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_T1}, {S_T1}, R_IMM(0)")
    e(f"    R4_S_ADD_CO_U32 {S_XQ}, {S_XQ}, {S_T0}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_XQ + 1}, {S_XQ + 1}, {S_T1}")
    # XS byte offset = (row << 8) + (c0 >> 5)
    e(f"    R4_S_LSHR_B32 {S_T1}, {S_ROW}, R_IMM(24)")
    e(f"    R4_S_LSHL_B32 {S_T0}, {S_ROW}, R_IMM(8)")
    e(f"    R4_S_LSHR_B32 {S_T2}, {S_C0}, R_IMM(5)")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, {S_T2}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_T1}, {S_T1}, R_IMM(0)")
    e(f"    R4_S_ADD_CO_U32 {S_XS}, {S_XS}, {S_T0}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_XS + 1}, {S_XS + 1}, {S_T1}")

# Per-lane byte offsets & sentinel vector
e(f"    R4_V_LSHLREV_B32_E32 {V_OFF16}, R_IMM(4), {V_TID}")
if MX:
    e(f"    R4_V_LSHLREV_B32_E32 {V_OFF8}, R_IMM(3), {V_TID}")
    e(f"    R4_V_LSHRREV_B32_E32 {V_OFFXS}, R_IMM(2), {V_TID}")
    e(f"    R4_V_AND_B32_E32 {V_MASK}, R_IMM(3), {V_TID}")
e(f"    G1250_V_MOV_B32_E32 {V_SENT}, S_LIT32, 0x80008000")
e(f"    R4_V_MOV_B32_E32 {V_SENT + 1}, R_VSRC({V_SENT})")
e(f"    R4_V_MOV_B32_E32 {V_SENT + 2}, R_VSRC({V_SENT})")
e(f"    R4_V_MOV_B32_E32 {V_SENT + 3}, R_VSRC({V_SENT})")
e(WAIT_VA_VDST0)

# --- Poll loop (per-wave, zero LDS/barrier!) ---
# Load all NVEC b128 chunks with scope:SCOPE_SYS th:TH_LOAD_NT, check if ANY 16-bit half == 0x8000
e(".poll:")
for k in range(NVEC):
    e(f"    G1250_GLOBAL_LOAD_B128 {V_DATA + 4 * k}, {V_OFF16}, {S_XG}, {k * stride_b16}, M_SCOPE_SYS|M_TH(1)")
e("    G1250_S_WAIT_LOADCNT 0")
# Sentinel check: xor with 0x80008000 -> a half is 0x8000 iff its xored 16-bit value is 0.
# Compute min across all 8*NVEC halves; if min == 0 in any lane -> loop!
first = True
for k in range(NVEC):
    for w in range(4):
        vr = V_DATA + 4 * k + w
        e(f"    R4_V_XOR_B32_E32 {V_T0}, R_VSRC({V_SENT}), {vr}")
        e(f"    G1250_V_AND_B32_E32 {V_T1}, S_LIT32, {V_T0}, 0x0000FFFF")
        e(f"    R4_V_LSHRREV_B32_E32 {V_T0}, R_IMM(16), {V_T0}")
        if first:
            e(f"    G1250_V_MIN_U32_E32 {V_T2}, R_VSRC({V_T0}), {V_T1}")
            first = False
        else:
            e(f"    G1250_V_MIN_U32_E32 {V_T2}, R_VSRC({V_T2}), {V_T0}")
            e(f"    G1250_V_MIN_U32_E32 {V_T2}, R_VSRC({V_T2}), {V_T1}")
e(f"    G1250_V_CMP_EQ_U32_E32 R_IMM(0), {V_T2}")
e("    R4_S_CBRANCH_VCCNZ .poll")

# --- Immediately issue ALL reset stores (SCOPE_DEV, NO wait_storecnt!) AND ALL XOut stores! ---
for k in range(NVEC):
    e(f"    G1250_GLOBAL_STORE_B128 {V_OFF16}, {V_SENT}, {S_XG}, {k * stride_b16}, M_SCOPE_DEV")
for k in range(NVEC):
    e(f"    G1250_GLOBAL_STORE_B128 {V_OFF16}, {V_DATA + 4 * k}, {S_XO}, {k * stride_b16}")

# --- MXFP8 quantization (runs 100% overlapped with XG reset & XOut stores!) ---
if MX:
    for k in range(NVEC):
        base = V_DATA + 4 * k
        # Unpack 8 bf16 (4 dwords) -> 8 fp32 in V_F[0..7]
        for w in range(4):
            e(f"    R4_V_LSHLREV_B32_E32 {V_F + 2 * w}, R_IMM(16), {base + w}")
            e(f"    G1250_V_AND_B32_E32 {V_F + 2 * w + 1}, S_LIT32, {base + w}, 0xFFFF0000")
        # Local abs-max across 8 fp32s
        for idx in range(8):
            e(f"    G1250_V_AND_B32_E32 {V_T0 if idx == 0 else V_T1}, S_LIT32, {V_F + idx}, 0x7FFFFFFF")
            if idx > 0:
                e(f"    G1250_V_MAX_NUM_F32_E32 {V_T0}, R_VSRC({V_T0}), {V_T1}")
        # 4-lane block abs-max via DPP xmask(2) and xmask(1)
        e(f"    G1250_V_MOV_B32_DPP {V_T1}, {V_T0}, DPP_ROW_XMASK(2), DPP_ALL_ROWS_BANKS|DPP_BC")
        e(f"    G1250_V_MAX_NUM_F32_E32 {V_T0}, R_VSRC({V_T0}), {V_T1}")
        e(f"    G1250_V_MOV_B32_DPP {V_T1}, {V_T0}, DPP_ROW_XMASK(1), DPP_ALL_ROWS_BANKS|DPP_BC")
        e(f"    G1250_V_MAX_NUM_F32_E32 {V_T0}, R_VSRC({V_T0}), {V_T1}")
        # e = ceil_pow2(amax * (1/448)), clamped to >= 1
        e(f"    G1250_V_MUL_F32_E32 {V_T0}, S_LIT32, {V_T0}, 0x3B124925")  # 1.0/448.0
        e(f"    G1250_V_AND_B32_E32 {V_T1}, S_LIT32, {V_T0}, 0x007FFFFF")
        e(f"    G1250_V_BFE_U32 {V_T0}, R_VSRC({V_T0}), R_IMM(23), R_IMM(8)")
        e(f"    G1250_V_CMP_NE_U32_E32 R_IMM(0), {V_T1}")
        e(f"    G1250_V_CMP_GT_U32_E64 {S_T0}, S_LIT32, R_VSRC({V_T0}), R_IMM(0), 0, 0xFE")
        e(f"    R4_S_AND_B32 S_VCC_LO, S_VCC_LO, {S_T0}")
        e(f"    G1250_V_ADD_CO_CI_U32_E64 {V_T0}, S_NULL, R_IMM(0), R_VSRC({V_T0}), S_VCC_LO")
        e(f"    G1250_V_MAX_U32_E32 {V_T0}, R_IMM(1), {V_T0}")
        # scale = 2^(e - 127) = (e << 23); v_cvt_scalef32_pk8_fp8_f32 divides by scale!
        e(f"    R4_V_LSHLREV_B32_E32 {V_T1}, R_IMM(23), {V_T0}")
        # Convert & scale 8 fp32 -> 8 fp8 in ONE instruction!
        e(f"    G1250_V_CVT_SCALEF32_PK8_FP8_F32 {V_Q}, R_VSRC({V_F}), R_VSRC({V_T1}), R_IMM(0)")
        e(WAIT_VA_VDST0)
        e(f"    G1250_GLOBAL_STORE_B64 {V_OFF8}, {V_Q}, {S_XQ}, {k * stride_b8}")
        # Store 1-byte scale from lane (tid & 3) == 0
        e(f"    R4_S_MOV_B32 {S_SAV}, S_EXEC_LO")
        e(f"    G1250_V_CMPX_EQ_U32_E32 R_IMM(0), {V_MASK}")
        e(f"    G1250_GLOBAL_STORE_B8 {V_OFFXS}, {V_T0}, {S_XS}, {k * stride_xs}")
        e(f"    R4_S_MOV_B32 S_EXEC_LO, {S_SAV}")
        if k + 1 < NVEC:
            e("    G1250_S_WAIT_ALU 0xff83   ; depctr_vm_vsrc(0) before reusing V_T0/V_Q")

e("    G1250_S_WAIT_STORECNT 0")
e("    R4_S_ENDPGM")
e("    times 4096 dd 0xBF800000")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / f"{NAME}.asm").write_text("\n".join(out) + "\n")
print(f"{NAME}: MX={MX} CH={CH} BLOCK={BLOCK} NVEC={NVEC}")
