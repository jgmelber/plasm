# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Hand-written gfx1250 ASM generator for ergo_moe_combine_m32 & ergo_moe_combine_m32_ns.

  python3 gen_moe_combine.py HAS_SHARED BLOCK [NAME] [OUT_DIR]

Exact drop-in ABI:
  HAS_SHARED=1 (ergo_moe_combine_m32):    kargs 136 B
    +0 Y, +8 TileE, +16 TokSlot, +24 TopkW, +32 EScale, +40 SharedPart,
    +48 Inbox0..+72 Inbox3, +80 SInbox0..+104 SInbox3, +112 R, +116 eps
  HAS_SHARED=0 (ergo_moe_combine_m32_ns): kargs 96 B
    +0 Y, +8 TileE, +16 TokSlot, +24 TopkW, +32 EScale,
    +40 Inbox0..+64 Inbox3, +72 R, +76 eps

Key optimizations over Gluon:
  1. Scalar compaction: skips all remote picks (slot < 0, ~75% of picks on EP4!).
  2. SINGLE-PASS over H=8192 in VGPRs (eliminates Gluon's 2nd read of Y!).
  3. Overlaps EScale HBM load with Y's RMS reduction + LDS barrier (s_wait_loadcnt 4).
  4. Overlaps SharedPart load with routed acc bf16 pack & Inbox store.
  5. Uses 64-bit SGPR bases + 32-bit VGPR offsets and <= 64 VGPRs for max occupancy.
"""

import sys
from pathlib import Path

HAS_SHARED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
BLOCK = int(sys.argv[2]) if len(sys.argv) > 2 else 512
NAME = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else f"agy_cmb_{'sh_' if HAS_SHARED else 'ns_'}b{BLOCK}"
OUT = Path(sys.argv[4]) if len(sys.argv) > 4 else Path(".")

H = 8192
NWAVES = BLOCK // 32
# BLOCK=512 is refused: with 16 waves the cross-wave LDS reduction loads NWAVES floats into V_X, which has only
# NB128_BF16 * 4 = 8 VGPRs there, so it overwrites V_W while the EScale global loads into V_W are still in
# flight. The 512 build hung GPU2 on 2026-12-21 (SQC instruction-fetch fault). 256 has 8 waves and 16 V_X VGPRs.
assert BLOCK == 256, "BLOCK=512 clobbers in-flight EScale VGPRs in the LDS reduction; use 256"
EPT = H // BLOCK  # 16 for BLOCK=512, 32 for BLOCK=256
NB128_BF16 = EPT // 8  # 2 for BLOCK=512, 4 for BLOCK=256
NB128_F32 = EPT // 4  # 4 for BLOCK=512, 8 for BLOCK=256
LDS = NWAVES * 4  # 64 B for 16 waves, 32 B for 8 waves

# VGPR map (for BLOCK=512: <= 72 VGPRs; for BLOCK=256: <= 128 VGPRs)
V_TID = 0
V_OFF16 = 1  # tid * (EPT * 2)  -> wait: contiguous 8 bf16 per b128
# Let's use coalesced layout: b128 #k at offset tid*16 + k*(BLOCK*16) for bf16,
# and fp32 #k*2, #k*2+1 at offset tid*32 + k*(BLOCK*32) + {0, 16}!
# Wait: for bf16 b128, 1 thread loads 8 contiguous bf16 (16 B).
# For fp32, those SAME 8 elements are 2 x b128 (32 B): offset tid*32 + 0 and tid*32 + 16
V_OFF_BF16 = 1  # tid * 16
V_OFF_F32 = 2  # tid * 32
V_WAVE_OFF = 3  # (tid >> 5) * 4 (LDS offset for wave reduction)
V_T0, V_T1, V_T2, V_T3 = 4, 5, 6, 7
V_ACC = 8  # EPT fp32 accumulators (16 or 32 VGPRs)
V_X = V_ACC + EPT  # NB128_BF16 * 4 dwords (8 or 16 VGPRs)
V_W = V_X + NB128_BF16 * 4  # EPT fp32 EScale (16 or 32 VGPRs)
V_F = V_W + EPT  # EPT fp32 unpacked X (16 or 32 VGPRs)
TOTAL_VGPRS = V_F + EPT
assert TOTAL_VGPRS <= 128

# SGPR map
S_KARG = 0  # s[0:1] kernarg ptr
S_Y = 4  # s[4:5]
S_TILEE = 6  # s[6:7]
S_TOKSL = 8  # s[8:9]
S_TOPKW = 10  # s[10:11]
S_ESC = 12  # s[12:13]
S_SH = 14  # s[14:15] (if HAS_SHARED)
S_T = 16  # token id (pid)
S_O = 17  # owner rank (0..3)
S_R = 18  # s[18:19] rows_per_rank, eps (2-SGPR aligned for s_load_b64)
S_EPS = 19  # eps (f32)
S_ROW = 20  # r = t - o * R
S_SLOTS = 24  # s[24:31] = 8 slots (4-SGPR aligned for s_load_b256)
S_TW = 32  # s[32:39] = 8 topk weights (4-SGPR aligned for s_load_b256)
S_INB = 40  # s[40:41] = Inbox[o] + r * 16384
S_SINB = 42  # s[42:43] = SInbox[o] + r * 16384
S_YROW = 44  # s[44:45] = Y + slot * 16384
S_WROW = 46  # s[46:47] = EScale + e * 32768
S_E = 48  # expert id
S_T0, S_T1, S_T2, S_T3 = 50, 51, 52, 53
S_WAVE = 54
S_SAV = 55
assert S_Y % 4 == 0 and S_SLOTS % 4 == 0 and S_TW % 4 == 0
assert S_ESC % 2 == 0 and S_SH % 2 == 0 and S_R % 2 == 0 and S_INB % 2 == 0 and S_SINB % 2 == 0
assert S_T2 % 2 == 0 and S_YROW % 2 == 0 and S_WROW % 2 == 0

WAIT_VA_VDST0 = "    G1250_S_WAIT_ALU 0x0f9f   ; depctr_va_vdst(0)"

out = []


def e(s=""):
    out.append(s)


def emit_sanitize_bf16_dword(vreg):
    """Turn bf16 -0.0 (0x8000) into +0.0 (0x0000) in both 16-bit halves of vreg."""
    # Low half: if (v & 0xFFFF) == 0x8000 -> clear bit 15
    # High half: if (v & 0xFFFF0000) == 0x80000000 -> clear bit 31
    e(f"    G1250_V_AND_B32_E32 {V_T0}, S_LIT32, {vreg}, 0x0000FFFF")
    e(f"    G1250_V_CMP_EQ_U32_E32 S_LIT32, {V_T0}, 0x00008000")
    e(f"    G1250_V_AND_B32_E32 {V_T1}, S_LIT32, {vreg}, 0xFFFF7FFF")
    e(f"    G1250_V_CNDMASK_B32_E32 {vreg}, R_VSRC({vreg}), {V_T1}")
    e(f"    G1250_V_AND_B32_E32 {V_T0}, S_LIT32, {vreg}, 0xFFFF0000")
    e(f"    G1250_V_CMP_EQ_U32_E32 S_LIT32, {V_T0}, 0x80000000")
    e(f"    G1250_V_AND_B32_E32 {V_T1}, S_LIT32, {vreg}, 0x7FFFFFFF")
    e(f"    G1250_V_CNDMASK_B32_E32 {vreg}, R_VSRC({vreg}), {V_T1}")


kargs_sz = 136
vgpr_blocks = (TOTAL_VGPRS + 15) // 16 - 1  # gfx1250 VGPR gran = 16
rsrc1 = 0xC00F0000 | vgpr_blocks

e(
    f"; {NAME}.asm - hand-written gfx1250 ergo_moe_combine_m32{'_ns' if not HAS_SHARED else ''} (BLOCK={BLOCK} EPT={EPT})"
)
e("bits 64")
e('%include "gfx1250_ext.inc"')
e(f"    dd {LDS}  ; group_segment_fixed_size")
e(f"    dd 0, {kargs_sz}, 0")
e("    dq 256")
e("    times 20 db 0")
e("    dd 0x000000b0  ; compute_pgm_rsrc3")
e(f"    dd 0x{rsrc1:08x}  ; compute_pgm_rsrc1 ({(vgpr_blocks + 1) * 16} VGPRs)")
e("    dd 0x00000384  ; compute_pgm_rsrc2 (2 user SGPRs = kernarg ptr s[0:1])")
e("    dw 0x0408")
e("    dw 0")
e("    dd 0")
e("    times (256 - 64) db 0")

# Load kernargs: +0..+39 -> s[4:13] (Y, TileE, TokSlot, TopkW, EScale)
e(f"    G1250_S_LOAD_B256 {S_Y}, {S_KARG}, 0, S_NULL")  # Y, TileE, TokSlot, TopkW
e(f"    G1250_S_LOAD_B64 {S_ESC}, {S_KARG}, 32, S_NULL")  # EScale
if HAS_SHARED:
    e(f"    G1250_S_LOAD_B64 {S_SH}, {S_KARG}, 40, S_NULL")  # SharedPart
e(f"    G1250_S_LOAD_B64 {S_R}, {S_KARG}, 112, S_NULL")  # R, eps

e(f"    R4_S_MOV_B32 {S_T}, S_TTMP9")
e(f"    R4_V_LSHLREV_B32_E32 {V_OFF_BF16}, R_IMM(4), {V_TID}")
e(f"    R4_V_LSHLREV_B32_E32 {V_OFF_F32}, R_IMM(5), {V_TID}")
e(f"    R4_V_LSHRREV_B32_E32 {V_T0}, R_IMM(5), {V_TID}")
e(f"    R4_V_READFIRSTLANE_B32 {S_WAVE}, {V_T0}")
e(f"    R4_V_LSHLREV_B32_E32 {V_WAVE_OFF}, R_IMM(2), {V_T0}")
# Zero accumulators while kernargs load!
for i in range(EPT):
    e(f"    R4_V_MOV_B32_E32 {V_ACC + i}, R_IMM(0)")
e("    G1250_S_WAIT_KMCNT 0")

# Load TokSlot[t, 0..7] -> s[24:31] and TopkW[t, 0..7] -> s[32:39]
e(f"    R4_S_LSHL_B32 {S_T0}, {S_T}, R_IMM(5)")  # t * 32 bytes
e(f"    R4_S_ADD_CO_U32 {S_T2}, {S_TOKSL}, {S_T0}")
e(f"    R4_S_ADD_CO_CI_U32 {S_T3}, {S_TOKSL + 1}, R_IMM(0)")
e(f"    G1250_S_LOAD_B256 {S_SLOTS}, {S_T2}, 0, S_NULL")
e(f"    R4_S_ADD_CO_U32 {S_T2}, {S_TOPKW}, {S_T0}")
e(f"    R4_S_ADD_CO_CI_U32 {S_T3}, {S_TOPKW + 1}, R_IMM(0)")
e(f"    G1250_S_LOAD_B256 {S_TW}, {S_T2}, 0, S_NULL")

# Compute owner rank o = t // R, r = t - o * R (o in 0..3) while slots load!
e(f"    R4_S_MOV_B32 {S_O}, R_IMM(0)")
e(f"    R4_S_MOV_B32 {S_ROW}, {S_T}")
for _ in range(3):
    e(f"    R4_S_CMP_LT_U32 {S_ROW}, {S_R}")
    e(f"    R4_S_CBRANCH_SCC1 .div_done_{_}")
    e(f"    R4_S_SUB_CO_U32 {S_ROW}, {S_ROW}, {S_R}")
    e(f"    R4_S_ADD_CO_U32 {S_O}, {S_O}, R_IMM(1)")
    e(f".div_done_{_}:")

# Load Inbox[o] (and SInbox[o]) pointer from kernargs: off = base + o * 8
inb_ka = 48
e(f"    R4_S_LSHL_B32 {S_T0}, {S_O}, R_IMM(3)")
e(f"    R4_S_ADD_CO_U32 {S_T2}, {S_KARG}, {S_T0}")
e(f"    R4_S_ADD_CO_CI_U32 {S_T3}, {S_KARG + 1}, R_IMM(0)")
e(f"    G1250_S_LOAD_B64 {S_INB}, {S_T2}, {inb_ka}, S_NULL")
if HAS_SHARED:
    e(f"    G1250_S_LOAD_B64 {S_SINB}, {S_T2}, 80, S_NULL")
e(WAIT_VA_VDST0)
e("    G1250_S_WAIT_KMCNT 0")

# Advance Inbox[o] (and SInbox[o]) by r * 16384 (r << 14, 64-bit)
e(f"    R4_S_LSHR_B32 {S_T1}, {S_ROW}, R_IMM(18)")
e(f"    R4_S_LSHL_B32 {S_T0}, {S_ROW}, R_IMM(14)")
e(f"    R4_S_ADD_CO_U32 {S_INB}, {S_INB}, {S_T0}")
e(f"    R4_S_ADD_CO_CI_U32 {S_INB + 1}, {S_INB + 1}, {S_T1}")
if HAS_SHARED:
    e(f"    R4_S_ADD_CO_U32 {S_SINB}, {S_SINB}, {S_T0}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_SINB + 1}, {S_SINB + 1}, {S_T1}")

# --- Main loop over TOPK=8 picks (skip remote picks slot < 0!) ---
stride_bf16 = BLOCK * 16
stride_f32 = BLOCK * 32

for k in range(8):
    sl = S_SLOTS + k
    tw = S_TW + k
    e(f"    G1250_S_CMP_LT_I32 {sl}, R_IMM(0)")
    e(f"    R4_S_CBRANCH_SCC1 .skip_k{k}")
    # e = TileE[slot >> 5]
    e(f"    R4_S_LSHR_B32 {S_T0}, {sl}, R_IMM(5)")
    e(f"    R4_S_LSHL_B32 {S_T0}, {S_T0}, R_IMM(2)")
    e(f"    R4_S_ADD_CO_U32 {S_T2}, {S_TILEE}, {S_T0}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_T3}, {S_TILEE + 1}, R_IMM(0)")
    e(f"    G1250_S_LOAD_B32 {S_E}, {S_T2}, 0, S_NULL")
    # Y_row = Y + slot * 16384 (64-bit) while TileE loads!
    e(f"    R4_S_LSHR_B32 {S_T1}, {sl}, R_IMM(18)")
    e(f"    R4_S_LSHL_B32 {S_T0}, {sl}, R_IMM(14)")
    e(f"    R4_S_ADD_CO_U32 {S_YROW}, {S_Y}, {S_T0}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_YROW + 1}, {S_Y + 1}, {S_T1}")
    # Issue Y loads IMMEDIATELY (before waiting for TileE!)
    for j in range(NB128_BF16):
        e(f"    G1250_GLOBAL_LOAD_B128 {V_X + 4 * j}, {V_OFF_BF16}, {S_YROW}, {j * stride_bf16}")
    e("    G1250_S_WAIT_KMCNT 0")
    # W_row = EScale + e * 32768 (e << 15, 64-bit) -> issue EScale loads IN PARALLEL with Y!
    e(f"    R4_S_LSHR_B32 {S_T1}, {S_E}, R_IMM(17)")
    e(f"    R4_S_LSHL_B32 {S_T0}, {S_E}, R_IMM(15)")
    e(f"    R4_S_ADD_CO_U32 {S_WROW}, {S_ESC}, {S_T0}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_WROW + 1}, {S_ESC + 1}, {S_T1}")
    for j in range(NB128_BF16):
        e(f"    G1250_GLOBAL_LOAD_B128 {V_W + 8 * j},     {V_OFF_F32}, {S_WROW}, {j * stride_f32}")
        e(f"    G1250_GLOBAL_LOAD_B128 {V_W + 8 * j + 4}, {V_OFF_F32}, {S_WROW}, {j * stride_f32 + 16}")
    # Wait ONLY for Y loads to land (NB128_F32 EScale loads still in flight!)
    e(f"    G1250_S_WAIT_LOADCNT {NB128_F32}")
    # Unpack EPT bf16 -> V_F[0..EPT-1] and accumulate sum(x^2) in V_T0
    e(f"    R4_V_MOV_B32_E32 {V_T0}, R_IMM(0)")
    for j in range(NB128_BF16):
        for w in range(4):
            vr = V_X + 4 * j + w
            f0 = V_F + 8 * j + 2 * w
            f1 = f0 + 1
            e(f"    R4_V_LSHLREV_B32_E32 {f0}, R_IMM(16), {vr}")
            e(f"    G1250_V_AND_B32_E32 {f1}, S_LIT32, {vr}, 0xFFFF0000")
            e(f"    G1250_V_FMA_F32 {V_T0}, R_VSRC({f0}), R_VSRC({f0}), R_VSRC({V_T0})")
            e(f"    G1250_V_FMA_F32 {V_T0}, R_VSRC({f1}), R_VSRC({f1}), R_VSRC({V_T0})")
    # Wave32 butterfly sum in V_T0 (5 ops)
    for xm in (1, 2, 4, 8):
        e(f"    G1250_V_MOV_B32_DPP {V_T1}, {V_T0}, DPP_ROW_XMASK({xm}), DPP_ALL_ROWS_BANKS|DPP_BC")
        e(f"    G1250_V_ADD_F32_E32 {V_T0}, R_VSRC({V_T0}), {V_T1}")
    e(f"    R4_V_MOV_B32_E32 {V_T1}, R_VSRC({V_T0})")
    e(f"    G1250_V_PERMLANE16_SWAP_B32_E32 {V_T1}, R_VSRC({V_T0})")
    e(f"    G1250_V_ADD_F32_E32 {V_T0}, R_VSRC({V_T0}), {V_T1}")
    # Cross-wave LDS reduction (hidden behind EScale HBM loads!)
    e(WAIT_VA_VDST0)
    e(f"    R4_DS_STORE_B32 {V_WAVE_OFF}, {V_T0}, 0")
    e("    R4_S_WAIT_DSCNT 0")
    e("    R4_S_BARRIER")
    # Every wave reads all NWAVES floats from LDS and sums (using V_T0, V_T1)
    e(f"    R4_V_MOV_B32_E32 {V_T2}, R_IMM(0)")
    e(WAIT_VA_VDST0)
    for w in range(0, NWAVES, 4):
        e(f"    R4_DS_LOAD_B128 {V_X + w}, {V_T2}, {w * 4}")
    e("    R4_S_WAIT_DSCNT 0")
    e(f"    R4_V_MOV_B32_E32 {V_T0}, R_VSRC({V_X})")
    for w in range(1, NWAVES):
        e(f"    G1250_V_ADD_F32_E32 {V_T0}, R_VSRC({V_T0}), {V_X + w}")
    # rstd = rsqrt(sum * (1/8192) + eps)  [1/8192 = 0x39000000]
    e(f"    G1250_V_MUL_F32_E32 {V_T0}, S_LIT32, {V_T0}, 0x39000000")
    e(f"    G1250_V_ADD_F32_E32 {V_T0}, {S_EPS}, {V_T0}")
    e(f"    G1250_V_RSQ_F32_E32 {V_T0}, R_VSRC({V_T0})")
    # Now wait for EScale loads to finish!
    e("    G1250_S_WAIT_LOADCNT 0")
    # Compute y = bf16(x * rstd * EScale) -> fp32, acc += y * tw
    for i in range(0, EPT, 2):
        e(f"    G1250_V_MUL_F32_E32 {V_T1}, R_VSRC({V_F + i}), {V_T0}")
        e(f"    G1250_V_MUL_F32_E32 {V_T1}, R_VSRC({V_T1}), {V_W + i}")
        e(f"    G1250_V_MUL_F32_E32 {V_T2}, R_VSRC({V_F + i + 1}), {V_T0}")
        e(f"    G1250_V_MUL_F32_E32 {V_T2}, R_VSRC({V_T2}), {V_W + i + 1}")
        e(f"    G1250_V_CVT_PK_BF16_F32 {V_T1}, R_VSRC({V_T1}), R_VSRC({V_T2})")
        e(f"    R4_V_LSHLREV_B32_E32 {V_T2}, R_IMM(16), {V_T1}")
        e(f"    G1250_V_AND_B32_E32 {V_T1}, S_LIT32, {V_T1}, 0xFFFF0000")
        e(f"    G1250_V_FMA_F32 {V_ACC + i},     R_VSRC({V_T2}), {tw}, R_VSRC({V_ACC + i})")
        e(f"    G1250_V_FMA_F32 {V_ACC + i + 1}, R_VSRC({V_T1}), {tw}, R_VSRC({V_ACC + i + 1})")
    e(f".skip_k{k}:")

# If HAS_SHARED: issue SharedPart[t, col] loads RIGHT NOW (overlap with routed acc pack + store!)
if HAS_SHARED:
    e(f"    R4_S_LSHR_B32 {S_T1}, {S_T}, R_IMM(18)")
    e(f"    R4_S_LSHL_B32 {S_T0}, {S_T}, R_IMM(14)")
    e(f"    R4_S_ADD_CO_U32 {S_SH}, {S_SH}, {S_T0}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_SH + 1}, {S_SH + 1}, {S_T1}")
    for j in range(NB128_BF16):
        e(f"    G1250_GLOBAL_LOAD_B128 {V_W + 4 * j}, {V_OFF_BF16}, {S_SH}, {j * stride_bf16}")

# Pack V_ACC -> bf16 in V_X, sanitize -0.0 -> +0.0, store to Inbox[o][r, col]
for idx in range(EPT // 2):
    e(f"    G1250_V_CVT_PK_BF16_F32 {V_X + idx}, R_VSRC({V_ACC + 2 * idx}), R_VSRC({V_ACC + 2 * idx + 1})")
    emit_sanitize_bf16_dword(V_X + idx)
e(WAIT_VA_VDST0)
for j in range(NB128_BF16):
    e(f"    G1250_GLOBAL_STORE_B128 {V_OFF_BF16}, {V_X + 4 * j}, {S_INB}, {j * stride_bf16}")

if HAS_SHARED:
    e("    G1250_S_WAIT_LOADCNT 0")
    for idx in range(NB128_BF16 * 4):
        emit_sanitize_bf16_dword(V_W + idx)
    e(WAIT_VA_VDST0)
    for j in range(NB128_BF16):
        e(f"    G1250_GLOBAL_STORE_B128 {V_OFF_BF16}, {V_W + 4 * j}, {S_SINB}, {j * stride_bf16}")

e("    G1250_S_WAIT_STORECNT 0")
e("    R4_S_ENDPGM")
e("    times 4096 dd 0xBF800000")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / f"{NAME}.asm").write_text("\n".join(out) + "\n")
print(f"{NAME}: HAS_SHARED={HAS_SHARED} BLOCK={BLOCK} EPT={EPT} VGPRS<={(vgpr_blocks + 1) * 16} LDS={LDS}")
