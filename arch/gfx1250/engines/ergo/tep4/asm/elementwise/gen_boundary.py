# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Hand-written gfx1250 ASM generator for ergo_boundary_attn & ergo_boundary_moe.

  python3 gen_boundary.py HAS_SHARED BLOCK [NAME] [OUT_DIR]

Exact drop-in ABI:
  HAS_SHARED=0 (ergo_boundary_attn, kargs 112 B):
    +0 Inbox, +8 Residual, +16 PostW, +24 BranchC, +32 ResidC, +40 NextW,
    +48 XG0..+72 XG3, +80 R, +84 my_rank, +88 eps
  HAS_SHARED=1 (ergo_boundary_moe, kargs 128 B):
    +0 Inbox, +8 SInbox, +16 Residual, +24 SharedScale, +32 PostW, +40 BranchC,
    +48 ResidC, +56 NextW, +64 XG0..+88 XG3, +96 R, +100 my_rank, +104 eps

Key optimizations over Gluon:
  1. Zero mid-kernel s_wait_storecnt 0 after inbox reset stores (batched SCOPE_DEV resets).
  2. Overlaps PostW / BranchC / ResidC / Residual / NextW HBM loads with branch RMS reduction.
  3. Overlaps Residual global stores with residual RMS reduction.
  4. Zero LDS/barrier during sentinel poll (per-wave poll with packed 16-bit check).
  5. 64-bit SGPR bases + 32-bit VGPR offsets; <= 112 VGPRs for high occupancy.
"""

import sys
from pathlib import Path

HAS_SHARED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
BLOCK = int(sys.argv[2]) if len(sys.argv) > 2 else 512
NAME = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else f"agy_bnd_{'moe_' if HAS_SHARED else 'attn_'}b{BLOCK}"
OUT = Path(sys.argv[4]) if len(sys.argv) > 4 else Path(".")

H = 8192
NWAVES = BLOCK // 32
assert BLOCK in (256, 512)
EPT = H // BLOCK  # 16 for BLOCK=512, 32 for BLOCK=256
NB128_BF16 = EPT // 8  # 2 for BLOCK=512, 4 for BLOCK=256
NB128_F32 = EPT // 4  # 4 for BLOCK=512, 8 for BLOCK=256
LDS = NWAVES * 4  # 64 B or 32 B

# VGPR map (BLOCK=512: EPT=16 -> ~104 VGPRs; BLOCK=256: EPT=32 -> ~184 VGPRs)
V_TID = 0
V_OFF_BF16 = 1  # tid * 16
V_OFF_F32 = 2  # tid * 32
V_WAVE_OFF = 3  # (tid >> 5) * 4
V_SENT = 4  # v[4:7] = 0x80008000 x 4
V_T0, V_T1, V_T2, V_T3 = 8, 9, 10, 11
V_BR = 12  # EPT fp32 branch
V_RES = V_BR + EPT  # EPT fp32 residual (also holds shared during shared pass)
V_W0 = V_RES + EPT  # EPT fp32 (PostW / SharedScale / NextW)
V_W1 = V_W0 + EPT  # EPT fp32 (BranchC)
V_W2 = V_W1 + EPT  # EPT fp32 (ResidC)
V_BUF = V_W2 + EPT  # 4 * NB128_BF16 * 4 dwords? Reuse V_W0..V_W2 during inbox poll
# Wait: during inbox poll, V_W0..V_W2 (3 * EPT = 48 VGPRs for B=512, 96 for B=256) are 100% FREE!
# 4 ranks * NB128_BF16 * 4 dwords = 4 * 2 * 4 = 32 VGPRs (B=512) or 64 VGPRs (B=256) <= 3 * EPT!!
V_INB = V_W0  # 4 * NB128_BF16 * 4 VGPRs (overlaps V_W0..V_W2, free during poll)
assert 4 * NB128_BF16 * 4 <= 3 * EPT
TOTAL_VGPRS = V_W2 + EPT
assert TOTAL_VGPRS <= 256

# SGPR map (all s_load_b256 / s_load_b128 destinations MUST be 4-SGPR aligned!)
S_KARG = 0  # s[0:1]
S_INB0 = 4  # s[4:5]  rank 0 inbox ptr (+ r*16384)
S_INB1 = 6  # s[6:7]  rank 1
S_INB2 = 8  # s[8:9]  rank 2
S_INB3 = 10  # s[10:11] rank 3
S_RES = 12  # s[12:13] Residual + r*32768
S_SINB = 14  # s[14:15] SInbox (base)
S_POSTW = 16  # s[16:23] PostW, BC, RC, NextW (4-aligned for s_load_b256)
S_BC = 18  # s[18:19]
S_RC = 20  # s[20:21]
S_NEXTW = 22  # s[22:23]
S_XG0 = 24  # s[24:31] XG0..XG3 (4-aligned for s_load_b256)
S_XG1 = 26  # s[26:27]
S_XG2 = 28  # s[28:29]
S_XG3 = 30  # s[30:31]
S_SSC = 32  # s[32:33] SharedScale
S_RSTR = 34  # s[34:35] = R * 16384
S_R = 36  # s[36:39] R, my_rank, eps (4-aligned for s_load_b128)
S_RANK = 37  # my_rank
S_EPS = 38  # eps
S_ROW = 40  # r = pid
S_T0, S_T1, S_T2, S_T3 = 42, 43, 44, 45

WAIT_VA_VDST0 = "    G1250_S_WAIT_ALU 0x0f9f   ; depctr_va_vdst(0)"

out = []


def e(s=""):
    out.append(s)


stride_bf16 = BLOCK * 16
stride_f32 = BLOCK * 32


def emit_sanitize_bf16_dword(vreg):
    e(f"    G1250_V_AND_B32_E32 {V_T0}, S_LIT32, {vreg}, 0x0000FFFF")
    e(f"    G1250_V_CMP_EQ_U32_E32 S_LIT32, {V_T0}, 0x00008000")
    e(f"    G1250_V_AND_B32_E32 {V_T1}, S_LIT32, {vreg}, 0xFFFF7FFF")
    e(f"    G1250_V_CNDMASK_B32_E32 {vreg}, R_VSRC({vreg}), {V_T1}")
    e(f"    G1250_V_AND_B32_E32 {V_T0}, S_LIT32, {vreg}, 0xFFFF0000")
    e(f"    G1250_V_CMP_EQ_U32_E32 S_LIT32, {V_T0}, 0x80000000")
    e(f"    G1250_V_AND_B32_E32 {V_T1}, S_LIT32, {vreg}, 0x7FFFFFFF")
    e(f"    G1250_V_CNDMASK_B32_E32 {vreg}, R_VSRC({vreg}), {V_T1}")


def emit_poll_sum4(lbl, dst_f32):
    """Poll 4 ranks at S_INB0..S_INB3, reset them (SCOPE_DEV, no wait), sum 4 bf16 -> bf16 -> fp32 in dst_f32."""
    n_dw = NB128_BF16 * 4  # dwords per rank (8 or 16)
    e(f".poll_{lbl}:")
    for rk in range(4):
        sbase = S_INB0 + 2 * rk
        for j in range(NB128_BF16):
            e(
                f"    G1250_GLOBAL_LOAD_B128 {V_INB + rk * n_dw + 4 * j}, {V_OFF_BF16}, {sbase}, {j * stride_bf16}, M_SCOPE_SYS|M_TH(1)"
            )
    e("    G1250_S_WAIT_LOADCNT 0")
    first = True
    for rk in range(4):
        for w in range(n_dw):
            vr = V_INB + rk * n_dw + w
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
    e(f"    R4_S_CBRANCH_VCCNZ .poll_{lbl}")
    # Immediately issue ALL 4 ranks' SCOPE_DEV reset stores (NO wait_storecnt!)
    for rk in range(4):
        sbase = S_INB0 + 2 * rk
        for j in range(NB128_BF16):
            e(f"    G1250_GLOBAL_STORE_B128 {V_OFF_BF16}, {V_SENT}, {sbase}, {j * stride_bf16}, M_SCOPE_DEV")
    # Sum 4 ranks in fp32 -> round to bf16 -> unpack to fp32 in dst_f32[0..EPT-1]
    for w in range(n_dw):
        f0 = dst_f32 + 2 * w
        f1 = f0 + 1
        # rk = 0
        vr0 = V_INB + w
        e(f"    R4_V_LSHLREV_B32_E32 {f0}, R_IMM(16), {vr0}")
        e(f"    G1250_V_AND_B32_E32 {f1}, S_LIT32, {vr0}, 0xFFFF0000")
        for rk in range(1, 4):
            vr = V_INB + rk * n_dw + w
            e(f"    R4_V_LSHLREV_B32_E32 {V_T0}, R_IMM(16), {vr}")
            e(f"    G1250_V_AND_B32_E32 {V_T1}, S_LIT32, {vr}, 0xFFFF0000")
            e(f"    G1250_V_ADD_F32_E32 {f0}, R_VSRC({f0}), {V_T0}")
            e(f"    G1250_V_ADD_F32_E32 {f1}, R_VSRC({f1}), {V_T1}")
        e(f"    G1250_V_CVT_PK_BF16_F32 {V_T0}, R_VSRC({f0}), R_VSRC({f1})")
        e(f"    R4_V_LSHLREV_B32_E32 {f0}, R_IMM(16), {V_T0}")
        e(f"    G1250_V_AND_B32_E32 {f1}, S_LIT32, {V_T0}, 0xFFFF0000")


def emit_rms_rstd(src_f32, tmp_lds_buf):
    """Compute rstd = rsqrt(mean(src_f32^2) + S_EPS) into V_T0 across all NWAVES waves."""
    e(f"    R4_V_MOV_B32_E32 {V_T0}, R_IMM(0)")
    for i in range(EPT):
        e(f"    G1250_V_FMA_F32 {V_T0}, R_VSRC({src_f32 + i}), R_VSRC({src_f32 + i}), R_VSRC({V_T0})")
    for xm in (1, 2, 4, 8):
        e(f"    G1250_V_MOV_B32_DPP {V_T1}, {V_T0}, DPP_ROW_XMASK({xm}), DPP_ALL_ROWS_BANKS|DPP_BC")
        e(f"    G1250_V_ADD_F32_E32 {V_T0}, R_VSRC({V_T0}), {V_T1}")
    e(f"    R4_V_MOV_B32_E32 {V_T1}, R_VSRC({V_T0})")
    e(f"    G1250_V_PERMLANE16_SWAP_B32_E32 {V_T1}, R_VSRC({V_T0})")
    e(f"    G1250_V_ADD_F32_E32 {V_T0}, R_VSRC({V_T0}), {V_T1}")
    e(WAIT_VA_VDST0)
    e(f"    R4_DS_STORE_B32 {V_WAVE_OFF}, {V_T0}, 0")
    e("    R4_S_WAIT_DSCNT 0")
    e("    R4_S_BARRIER")
    e(f"    R4_V_MOV_B32_E32 {V_T2}, R_IMM(0)")
    e(WAIT_VA_VDST0)
    for w in range(0, NWAVES, 4):
        e(f"    R4_DS_LOAD_B128 {tmp_lds_buf + w}, {V_T2}, {w * 4}")
    e("    R4_S_WAIT_DSCNT 0")
    e(f"    R4_V_MOV_B32_E32 {V_T0}, R_VSRC({tmp_lds_buf})")
    for w in range(1, NWAVES):
        e(f"    G1250_V_ADD_F32_E32 {V_T0}, R_VSRC({V_T0}), {tmp_lds_buf + w}")
    e(f"    G1250_V_MUL_F32_E32 {V_T0}, S_LIT32, {V_T0}, 0x39000000")
    e(f"    G1250_V_ADD_F32_E32 {V_T0}, {S_EPS}, {V_T0}")
    e(f"    G1250_V_RSQ_F32_E32 {V_T0}, R_VSRC({V_T0})")


def emit_load_f32(dst_v, sbase):
    for j in range(NB128_BF16):
        e(f"    G1250_GLOBAL_LOAD_B128 {dst_v + 8 * j},     {V_OFF_F32}, {sbase}, {j * stride_f32}")
        e(f"    G1250_GLOBAL_LOAD_B128 {dst_v + 8 * j + 4}, {V_OFF_F32}, {sbase}, {j * stride_f32 + 16}")


def emit_store_f32(src_v, sbase):
    for j in range(NB128_BF16):
        e(f"    G1250_GLOBAL_STORE_B128 {V_OFF_F32}, {src_v + 8 * j},     {sbase}, {j * stride_f32}")
        e(f"    G1250_GLOBAL_STORE_B128 {V_OFF_F32}, {src_v + 8 * j + 4}, {sbase}, {j * stride_f32 + 16}")


kargs_sz = 128 if HAS_SHARED else 112
vgpr_blocks = (TOTAL_VGPRS + 15) // 16 - 1
rsrc1 = 0xC00F0000 | vgpr_blocks

e(f"; {NAME}.asm - hand-written gfx1250 ergo_boundary_{'moe' if HAS_SHARED else 'attn'} (BLOCK={BLOCK} EPT={EPT})")
e("bits 64")
e('%include "gfx1250_ext.inc"')
e(f"    dd {LDS}  ; group_segment_fixed_size")
e(f"    dd 0, {kargs_sz}, 0")
e("    dq 256")
e("    times 20 db 0")
e("    dd 0x000000b0  ; compute_pgm_rsrc3")
e(f"    dd 0x{rsrc1:08x}  ; compute_pgm_rsrc1 ({(vgpr_blocks + 1) * 16} VGPRs)")
e("    dd 0x00000384  ; compute_pgm_rsrc2 (2 user SGPRs = s[0:1])")
e("    dw 0x0408")
e("    dw 0")
e("    dd 0")
e("    times (256 - 64) db 0")

# Load kernargs
if HAS_SHARED:
    e(f"    G1250_S_LOAD_B64 {S_INB0}, {S_KARG}, 0, S_NULL")
    e(f"    G1250_S_LOAD_B64 {S_SINB}, {S_KARG}, 8, S_NULL")
    e(f"    G1250_S_LOAD_B64 {S_RES},  {S_KARG}, 16, S_NULL")
    e(f"    G1250_S_LOAD_B64 {S_SSC},  {S_KARG}, 24, S_NULL")
    e(f"    G1250_S_LOAD_B256 {S_POSTW}, {S_KARG}, 32, S_NULL")  # PostW, BC, RC, NextW
    e(f"    G1250_S_LOAD_B256 {S_XG0},   {S_KARG}, 64, S_NULL")  # XG0..XG3
    e(f"    G1250_S_LOAD_B128 {S_R},     {S_KARG}, 96, S_NULL")  # R, my_rank, eps
else:
    e(f"    G1250_S_LOAD_B64 {S_INB0},   {S_KARG}, 0, S_NULL")
    e(f"    G1250_S_LOAD_B64 {S_RES},    {S_KARG}, 8, S_NULL")
    e(f"    G1250_S_LOAD_B256 {S_POSTW}, {S_KARG}, 16, S_NULL")  # PostW, BC, RC, NextW
    e(f"    G1250_S_LOAD_B256 {S_XG0},   {S_KARG}, 48, S_NULL")  # XG0..XG3
    e(f"    G1250_S_LOAD_B128 {S_R},     {S_KARG}, 80, S_NULL")  # R, my_rank, eps

e(f"    R4_S_MOV_B32 {S_ROW}, S_TTMP9")
e(f"    R4_V_LSHLREV_B32_E32 {V_OFF_BF16}, R_IMM(4), {V_TID}")
e(f"    R4_V_LSHLREV_B32_E32 {V_OFF_F32}, R_IMM(5), {V_TID}")
e(f"    R4_V_LSHRREV_B32_E32 {V_T0}, R_IMM(5), {V_TID}")
e(f"    R4_V_LSHLREV_B32_E32 {V_WAVE_OFF}, R_IMM(2), {V_T0}")
e(f"    G1250_V_MOV_B32_E32 {V_SENT}, S_LIT32, 0x80008000")
e(f"    R4_V_MOV_B32_E32 {V_SENT + 1}, R_VSRC({V_SENT})")
e(f"    R4_V_MOV_B32_E32 {V_SENT + 2}, R_VSRC({V_SENT})")
e(f"    R4_V_MOV_B32_E32 {V_SENT + 3}, R_VSRC({V_SENT})")
e(WAIT_VA_VDST0)
e("    G1250_S_WAIT_KMCNT 0")

# Setup 4 rank pointers S_INB0..S_INB3 for Inbox: base + (rk * R + r) * 16384
e(f"    R4_S_LSHR_B32 {S_RSTR + 1}, {S_R}, R_IMM(18)")
e(f"    R4_S_LSHL_B32 {S_RSTR}, {S_R}, R_IMM(14)")
e(f"    R4_S_LSHR_B32 {S_T1}, {S_ROW}, R_IMM(18)")
e(f"    R4_S_LSHL_B32 {S_T0}, {S_ROW}, R_IMM(14)")
e(f"    R4_S_ADD_CO_U32 {S_INB0}, {S_INB0}, {S_T0}")
e(f"    R4_S_ADD_CO_CI_U32 {S_INB0 + 1}, {S_INB0 + 1}, {S_T1}")
for rk in range(1, 4):
    e(f"    R4_S_ADD_CO_U32 {S_INB0 + 2 * rk}, {S_INB0 + 2 * (rk - 1)}, {S_RSTR}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_INB0 + 2 * rk + 1}, {S_INB0 + 2 * (rk - 1) + 1}, {S_RSTR + 1}")

# Advance S_RES by r * 32768 (r << 15) and XG0..XG3 by t * 16384 where t = my_rank * R + r
e(f"    R4_S_LSHR_B32 {S_T1}, {S_ROW}, R_IMM(17)")
e(f"    R4_S_LSHL_B32 {S_T0}, {S_ROW}, R_IMM(15)")
e(f"    R4_S_ADD_CO_U32 {S_RES}, {S_RES}, {S_T0}")
e(f"    R4_S_ADD_CO_CI_U32 {S_RES + 1}, {S_RES + 1}, {S_T1}")
e(f"    R4_S_MUL_I32 {S_T2}, {S_RANK}, {S_R}")
e(f"    R4_S_ADD_CO_U32 {S_T2}, {S_T2}, {S_ROW}")  # t = my_rank * R + r
e(f"    R4_S_LSHR_B32 {S_T1}, {S_T2}, R_IMM(18)")
e(f"    R4_S_LSHL_B32 {S_T0}, {S_T2}, R_IMM(14)")
for xg in (S_XG0, S_XG1, S_XG2, S_XG3):
    e(f"    R4_S_ADD_CO_U32 {xg}, {xg}, {S_T0}")
    e(f"    R4_S_ADD_CO_CI_U32 {xg + 1}, {xg + 1}, {S_T1}")

# 1. Poll & sum Inbox -> V_BR[0..EPT-1]
emit_poll_sum4("inb", V_BR)

# 2. If HAS_SHARED: poll & sum SInbox -> V_RES[0..EPT-1], rmsnorm * SharedScale, add to V_BR!
if HAS_SHARED:
    e(f"    R4_S_LSHR_B32 {S_T1}, {S_ROW}, R_IMM(18)")
    e(f"    R4_S_LSHL_B32 {S_T0}, {S_ROW}, R_IMM(14)")
    e(f"    R4_S_ADD_CO_U32 {S_INB0}, {S_SINB}, {S_T0}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_INB0 + 1}, {S_SINB + 1}, {S_T1}")
    for rk in range(1, 4):
        e(f"    R4_S_ADD_CO_U32 {S_INB0 + 2 * rk}, {S_INB0 + 2 * (rk - 1)}, {S_RSTR}")
        e(f"    R4_S_ADD_CO_CI_U32 {S_INB0 + 2 * rk + 1}, {S_INB0 + 2 * (rk - 1) + 1}, {S_RSTR + 1}")
    emit_poll_sum4("sinb", V_RES)
    # Prefetch SharedScale into V_W0 WHILE computing shared RMS reduction!
    emit_load_f32(V_W0, S_SSC)
    emit_rms_rstd(V_RES, V_W1)  # V_W1 is free for LDS read!
    e("    G1250_S_WAIT_LOADCNT 0")
    # shared = bf16(shared * rstd * SharedScale) -> fp32; branch = bf16(branch + shared) -> fp32
    for i in range(0, EPT, 2):
        e(f"    G1250_V_MUL_F32_E32 {V_T1}, R_VSRC({V_RES + i}), {V_T0}")
        e(f"    G1250_V_MUL_F32_E32 {V_T1}, R_VSRC({V_T1}), {V_W0 + i}")
        e(f"    G1250_V_MUL_F32_E32 {V_T2}, R_VSRC({V_RES + i + 1}), {V_T0}")
        e(f"    G1250_V_MUL_F32_E32 {V_T2}, R_VSRC({V_T2}), {V_W0 + i + 1}")
        e(f"    G1250_V_CVT_PK_BF16_F32 {V_T1}, R_VSRC({V_T1}), R_VSRC({V_T2})")
        e(f"    R4_V_LSHLREV_B32_E32 {V_T2}, R_IMM(16), {V_T1}")
        e(f"    G1250_V_AND_B32_E32 {V_T1}, S_LIT32, {V_T1}, 0xFFFF0000")
        e(f"    G1250_V_ADD_F32_E32 {V_BR + i},     R_VSRC({V_BR + i}), {V_T2}")
        e(f"    G1250_V_ADD_F32_E32 {V_BR + i + 1}, R_VSRC({V_BR + i + 1}), {V_T1}")
        e(f"    G1250_V_CVT_PK_BF16_F32 {V_T1}, R_VSRC({V_BR + i}), R_VSRC({V_BR + i + 1})")
        e(f"    R4_V_LSHLREV_B32_E32 {V_BR + i}, R_IMM(16), {V_T1}")
        e(f"    G1250_V_AND_B32_E32 {V_BR + i + 1}, S_LIT32, {V_T1}, 0xFFFF0000")

# 3. Prefetch PostW (V_W0), BranchC (V_W1), ResidC (V_W2), Residual (V_RES) IN PARALLEL with branch RMS reduction!
emit_load_f32(V_W0, S_POSTW)
emit_load_f32(V_W1, S_BC)
emit_load_f32(V_W2, S_RC)
emit_load_f32(V_RES, S_RES)
# Note: use V_W0..V_W2? They are in flight! Use V_INB? V_INB == V_W0!
# Instead, wait ONLY for V_W0? No — we just need 16 VGPRs for LDS read? Wait: we only need 4 VGPRs (load 4 at a time into V_SENT? NO, V_SENT is needed later, or just reload V_SENT!)
# Even cleaner: load 4 floats at a time from LDS into V_T1..V_T3? Better: accumulate directly in 4-float batches using V_SENT[0..3], then restore V_SENT!
e(f"    R4_V_MOV_B32_E32 {V_T0}, R_IMM(0)")
for i in range(EPT):
    e(f"    G1250_V_FMA_F32 {V_T0}, R_VSRC({V_BR + i}), R_VSRC({V_BR + i}), R_VSRC({V_T0})")
for xm in (1, 2, 4, 8):
    e(f"    G1250_V_MOV_B32_DPP {V_T1}, {V_T0}, DPP_ROW_XMASK({xm}), DPP_ALL_ROWS_BANKS|DPP_BC")
    e(f"    G1250_V_ADD_F32_E32 {V_T0}, R_VSRC({V_T0}), {V_T1}")
e(f"    R4_V_MOV_B32_E32 {V_T1}, R_VSRC({V_T0})")
e(f"    G1250_V_PERMLANE16_SWAP_B32_E32 {V_T1}, R_VSRC({V_T0})")
e(f"    G1250_V_ADD_F32_E32 {V_T0}, R_VSRC({V_T0}), {V_T1}")
e(WAIT_VA_VDST0)
e(f"    R4_DS_STORE_B32 {V_WAVE_OFF}, {V_T0}, 0")
e("    R4_S_WAIT_DSCNT 0")
e("    R4_S_BARRIER")
e(f"    R4_V_MOV_B32_E32 {V_T2}, R_IMM(0)")
e(f"    R4_V_MOV_B32_E32 {V_T0}, R_IMM(0)")
e(WAIT_VA_VDST0)
for w in range(0, NWAVES, 4):
    e(f"    R4_DS_LOAD_B128 {V_SENT}, {V_T2}, {w * 4}")
    e("    R4_S_WAIT_DSCNT 0")
    for k in range(4):
        e(f"    G1250_V_ADD_F32_E32 {V_T0}, R_VSRC({V_T0}), {V_SENT + k}")
e(f"    G1250_V_MUL_F32_E32 {V_T0}, S_LIT32, {V_T0}, 0x39000000")
e(f"    G1250_V_ADD_F32_E32 {V_T0}, {S_EPS}, {V_T0}")
e(f"    G1250_V_RSQ_F32_E32 {V_T0}, R_VSRC({V_T0})")

# Wait for PostW, BranchC, ResidC, Residual to land!
e("    G1250_S_WAIT_LOADCNT 0")
# residual = BranchC * (branch * rstd * PostW) + ResidC * Residual
for i in range(EPT):
    e(f"    G1250_V_MUL_F32_E32 {V_BR + i}, R_VSRC({V_BR + i}), {V_T0}")
    e(f"    G1250_V_MUL_F32_E32 {V_BR + i}, R_VSRC({V_BR + i}), {V_W0 + i}")
    e(f"    G1250_V_MUL_F32_E32 {V_RES + i}, R_VSRC({V_RES + i}), {V_W2 + i}")
    e(f"    G1250_V_FMA_F32 {V_RES + i}, R_VSRC({V_W1 + i}), R_VSRC({V_BR + i}), R_VSRC({V_RES + i})")
e(WAIT_VA_VDST0)

# 4. IMMEDIATELY store Residual AND prefetch NextW (V_W0) IN PARALLEL with residual RMS reduction!
emit_store_f32(V_RES, S_RES)
emit_load_f32(V_W0, S_NEXTW)
emit_rms_rstd(V_RES, V_W1)  # V_W1 is now free!
e("    G1250_S_WAIT_LOADCNT 0")

# 5. x = sanitize(bf16(residual * rstd * NextW)) -> pack into V_W2[0..EPT/2-1], burst-store XG0..XG3!
for idx in range(EPT // 2):
    e(f"    G1250_V_MUL_F32_E32 {V_T1}, R_VSRC({V_RES + 2 * idx}), {V_T0}")
    e(f"    G1250_V_MUL_F32_E32 {V_T1}, R_VSRC({V_T1}), {V_W0 + 2 * idx}")
    e(f"    G1250_V_MUL_F32_E32 {V_T2}, R_VSRC({V_RES + 2 * idx + 1}), {V_T0}")
    e(f"    G1250_V_MUL_F32_E32 {V_T2}, R_VSRC({V_T2}), {V_W0 + 2 * idx + 1}")
    e(f"    G1250_V_CVT_PK_BF16_F32 {V_W2 + idx}, R_VSRC({V_T1}), R_VSRC({V_T2})")
for idx in range(EPT // 2):
    emit_sanitize_bf16_dword(V_W2 + idx)
e(WAIT_VA_VDST0)
for xg in (S_XG0, S_XG1, S_XG2, S_XG3):
    for j in range(NB128_BF16):
        e(f"    G1250_GLOBAL_STORE_B128 {V_OFF_BF16}, {V_W2 + 4 * j}, {xg}, {j * stride_bf16}")

e("    G1250_S_WAIT_STORECNT 0")
e("    R4_S_ENDPGM")
e("    times 4096 dd 0xBF800000")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / f"{NAME}.asm").write_text("\n".join(out) + "\n")
print(f"{NAME}: HAS_SHARED={HAS_SHARED} BLOCK={BLOCK} EPT={EPT} VGPRS<={(vgpr_blocks + 1) * 16} LDS={LDS}")
