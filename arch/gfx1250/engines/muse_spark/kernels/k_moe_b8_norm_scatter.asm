; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_moe_b8_norm_scatter.asm
; Fused Input-Scaled Post-Expert RMSNorm + B=8 MoE Scatter-Accumulate
;
; Fuses active-only input-scaled post_expert_norm directly into the B=8 MoE
; expert scatter-accumulate in a SINGLE HBM4 read pass (ZERO intermediate
; HBM4 write/read — eliminates k_rmsnorm_muse_active and 480 MiB/step!):
;
; For each token b = tgid (0..B-1):
; moe_out[b, d] = sum_{slot=0..num_slots-1, active_ids[slot]>=0, w_table[slot,b]!=0}
; w_table[slot, b] * rms_norm((w_norm + 1.0) * dn[slot, b, :], eps)[d]
;
; Architecture (dim = 4096):
; - block_x = 256 (8 Wave32s/WG), grid_x = B * 256 (1 WG per token b)
; - lds_bytes = 32 (8 floats for 8-wave sum_sq reduction)
; - Each of the 256 threads owns 16 floats (4 x GLOBAL_LOAD_B128 covering all
; 4096 dims) and caches:
; * eff_w[0..15] in v[16:31] (loaded ONCE from w_norm_bf16!)
; * acc[0..15] in v[32:47] (accumulated across all active experts!)
; * z[0..15] in v[48:63] (single-pass read of dn[slot, b, :])
; - Writes moe_out[b, 0..4095] ONCE via 4 x GLOBAL_STORE_B128!
;
; Kernarg (64B):
; +0x00: u64 moe_out (f32[B, 4096])
; +0x08: u64 dn_base (f32[num_slots, B, 4096] raw down_proj outputs)
; +0x10: u64 w_norm_bf16 (bf16[4096] post_expert_norm weights)
; +0x18: u64 active_ids (i32[num_slots]: e if active, -1 if inactive)
; +0x20: u64 w_table (f32[num_slots, B]: routing weight for (slot, b))
; +0x28: u32 dim (4096)
; +0x2C: f32 eps (1e-8f)
; +0x30: u32 B (8)
; +0x34: u32 num_slots (8 or 32)
; +0x38: u32 flags (bit 0: ZERO_CENTER -> w+1.0, bit 1: WEIGHTLESS -> 1.0)
; +0x3C: u32 _pad
; Launch:
; block_x = 256 (8 Wave32s/WG)
; grid_x = B * 256
; lds_bytes = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; Verified via /opt/rocm/llvm/bin/llvm-mc --triple=amdgcn-amd-amdhsa --mcpu=gfx1250 --show-encoding:
; global_store_b128 vaddr, vdata(4), saddr offset:off -> dw0=0xEE074000|saddr, dw1=(vdata<<23), dw2=(off<<8)|vaddr
%macro G1250_GLOBAL_STORE_B128 4    ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 64, 32, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = b = tgid (0..B-1)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=moe_out, s[6:7]=dn_base, s[8:9]=w_norm, s[10:11]=active_ids
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=w_table, s14=dim, s15=eps, s16=B, s17=num_slots, s18=flags, s19=_pad
    R4_S_WAIT_KMCNT      0

    ; Guard b < B
    R4_S_CMP_LT_U32      2, 16
    R4_S_CBRANCH_SCC1    .b_ok
    R4_S_ENDPGM
.b_ok:

    ; Compute strides & advance pointers for token b:
    ; s20 = row_bytes = dim * 4 (16384 for dim=4096)
    ; s21 = e_stride = B * row_bytes (131072 for B=8, dim=4096)
    ; s22 = w_row_bytes = B * 4 (32 for B=8)
    R4_S_LSHL_B32        20, 14, R_IMM(2)           ; s20 = dim * 4
    R4_S_MUL_I32         21, 16, 20                 ; s21 = B * dim * 4
    R4_S_LSHL_B32        22, 16, R_IMM(2)           ; s22 = B * 4

    R4_S_MUL_I32         23, 2, 20                  ; s23 = b * row_bytes
    R4_S_ADD_CO_U32      4, 4, 23
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)             ; s[4:5] = &moe_out[b, 0]
    R4_S_ADD_CO_U32      6, 6, 23
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)             ; s[6:7] = &dn_base[0, b, 0]

    R4_S_LSHL_B32        23, 2, R_IMM(2)            ; s23 = b * 4
    R4_S_ADD_CO_U32      12, 12, 23
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)           ; s[12:13] = &w_table[0, b]

    ; Precompute thread byte offsets & wave reduction helpers
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (F32 b128 offset)
    R4_V_LSHLREV_B32_E32 11, R_IMM(3), 0            ; v11 = tid * 8 (BF16 b64 offset)
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0            ; v12 = wave_id (0..7)
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12           ; v12 = wave_id * 4 (LDS store off)
    R4_V_AND_B32_E32     13, R_IMM(31), 0           ; v13 = lane (0..31)
    R4_V_CVT_F32_U32_E32 14, 14                     ; v14 = (float)dim
    R4_V_RCP_F32_E32     14, R_VSRC(14)             ; v14 = 1.0f / dim
    R4_V_MOV_B32_E32     15, R_IMM(0)               ; v15 = 0 (LDS load base)

    ; Zero 16 F32 accumulators v[32:47]
    %assign _r 32
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; Load & unpack 16 BF16 norm weights ONCE into eff_w = v[16:31]
    R4_S_AND_B32         24, 18, R_IMM(2)           ; flags & WEIGHTLESS
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .load_w_bf16

    ; WEIGHTLESS: eff_w[0..15] = 1.0f
    %assign _r 16
    %rep 16
    R4_V_MOV_B32_E32     _r, R_F1
    %assign _r _r + 1
    %endrep
    R4_S_BRANCH          .w_ready

.load_w_bf16:
    R4_GLOBAL_LOAD_B64   2, 11, 8, 0                ; w[0..3]
    R4_GLOBAL_LOAD_B64   4, 11, 8, 2048             ; w[4..7]
    R4_GLOBAL_LOAD_B64   6, 11, 8, 4096             ; w[8..11]
    R4_GLOBAL_LOAD_B64   8, 11, 8, 6144             ; w[12..15]
    R4_S_MOV_B32_LIT     25, 0xFFFF0000             ; BF16 hi-half mask
    R4_S_WAIT_LOADCNT    0

    ; Unpack 8 x u32 (16 BF16) -> 16 x F32 in v[16:31]
    %assign _g 0
    %rep 8
    R4_V_LSHLREV_B32_E32 (16 + _g * 2),     R_IMM(16), (2 + _g)
    R4_V_AND_B32_E32     (16 + _g * 2 + 1), 25,        (2 + _g)
    %assign _g _g + 1
    %endrep

    ; If ZERO_CENTER (flags & 1): eff_w[j] += 1.0f
    R4_S_AND_B32         24, 18, R_IMM(1)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .w_ready
    %assign _r 16
    %rep 16
    R4_V_ADD_F32_E32     _r, R_F1, _r
    %assign _r _r + 1
    %endrep

.w_ready:
    ; ========================================================================
    ; Loop over slot = 0 .. num_slots - 1
    ; s26 = slot counter
    ; s[10:11] = &active_ids[slot]
    ; s[12:13] = &w_table[slot, b]
    ; s[6:7] = &dn_base[slot, b, 0]
    ; ========================================================================
    R4_S_MOV_B32         26, R_IMM(0)
.slot_lp:
    R4_S_CMP_LT_U32      26, 17
    R4_S_CBRANCH_SCC0    .slot_done

    ; Check active_ids[slot] >= 0
    R4_S_LOAD_B32        27, 10, 0
    R4_S_WAIT_KMCNT      0
    R4_S_LSHR_B32        27, 27, R_IMM(31)
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC0    .slot_next

    ; Load routing weight w_table[slot, b]; skip if == 0.0f
    R4_S_LOAD_B32        28, 12, 0                  ; s28 = route_w (f32)
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .slot_next

    ; Single-pass load of dn[slot, b, 0..4095] into v[48:63] (4 x B128)
    R4_GLOBAL_LOAD_B128  48, 1, 6, 0
    R4_GLOBAL_LOAD_B128  52, 1, 6, 4096
    R4_GLOBAL_LOAD_B128  56, 1, 6, 8192
    R4_GLOBAL_LOAD_B128  60, 1, 6, 12288
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq = 0.0f
    R4_S_WAIT_LOADCNT    0

    ; z[j] = eff_w[j] * dn[j]; sum_sq += z[j]^2
    %assign _j 0
    %rep 16
    R4_V_MUL_F32_E32     (48 + _j), R_VSRC(16 + _j), (48 + _j)
    R4_V_FMAC_F32_E32    2, R_VSRC(48 + _j), (48 + _j)
    %assign _j _j + 1
    %endrep

    ; Reduce sum_sq across 8 Wave32s via 32B LDS
    R4_WAVE32_SUM_F32    2, 3
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st
    R4_DS_STORE_B32      12, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BARRIER

    R4_DS_LOAD_B32       2, 15, 0
    R4_DS_LOAD_B32       3, 15, 4
    R4_DS_LOAD_B32       4, 15, 8
    R4_DS_LOAD_B32       5, 15, 12
    R4_DS_LOAD_B32       6, 15, 16
    R4_DS_LOAD_B32       7, 15, 20
    R4_DS_LOAD_B32       8, 15, 24
    R4_DS_LOAD_B32       9, 15, 28
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER                                    ; ensure all waves read LDS before next slot

    R4_V_ADD_F32_E32     2, R_VSRC(2), 3
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7
    R4_V_ADD_F32_E32     8, R_VSRC(8), 9
    R4_V_ADD_F32_E32     2, R_VSRC(2), 4
    R4_V_ADD_F32_E32     6, R_VSRC(6), 8
    R4_V_ADD_F32_E32     2, R_VSRC(2), 6            ; v2 = total sum_sq

    ; inv_rms = rsqrt(sum_sq / dim + eps); scale = route_w * inv_rms
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 15
    R4_V_RSQ_F32_E32     2, R_VSRC(2)               ; v2 = inv_rms
    R4_V_MUL_F32_E32     2, 28, 2                   ; v2 = route_w * inv_rms

    ; acc[j] += scale * z[j]
    %assign _j 0
    %rep 16
    R4_V_FMAC_F32_E32    (32 + _j), R_VSRC(2), (48 + _j)
    %assign _j _j + 1
    %endrep

.slot_next:
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 22
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      6,  6,  21
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_BRANCH          .slot_lp

.slot_done:
    ; Write final accumulated moe_out[b, 0..4095] ONCE (4 x B128)
    G1250_GLOBAL_STORE_B128 1, 32, 4, 0
    G1250_GLOBAL_STORE_B128 1, 36, 4, 4096
    G1250_GLOBAL_STORE_B128 1, 40, 4, 8192
    G1250_GLOBAL_STORE_B128 1, 44, 4, 12288
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
