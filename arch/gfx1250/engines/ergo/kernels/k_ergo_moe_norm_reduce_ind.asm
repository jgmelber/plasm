; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ergo/kernels/k_ergo_moe_norm_reduce_ind.asm
;   GPU-Indirect Per-Expert RMSNorm + Weighted Reduce Across All 8 Router Slots
;
; 1 WG = 256 threads (8 Wave32s), LDS = 32 bytes:
;   1. Zeros routed_out[8192]
;   2. Loops slot = 0..7:
;      - Reads local_id = router_ids[slot]; if local_id < 0 -> skip
;      - Reads w = router_w[slot]
;      - Computes inv_rms = rsqrt(mean(moe_out[slot]^2) + 1e-12) * w
;      - Accumulates routed_out[i] += moe_out[slot, i] * inv_rms * exp_out_norm[local_id, i]
;
; Replaces k_ergo_zero_f32 + up to 8 k_ergo_expert_norm_accum launches with ONE launch!
;
; Kernarg (40B):
;   +0x00: u64 routed_out   (f32[8192])
;   +0x08: u64 moe_out      (f32[8, 8192])
;   +0x10: u64 exp_out_norm (f32[64, 8192])
;   +0x18: u64 router_ids   (i32[8])
;   +0x20: u64 router_w     (f32[8])
; Launch: block_x = 256, grid_x = 256, lds_bytes = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 40, 32, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out, s[6:7]=moe, s[8:9]=norm, s[10:11]=rids
    R4_S_LOAD_B64        12, 0, 32                  ; s[12:13]=rw
    R4_S_WAIT_KMCNT      0

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_V_AND_B32_E32     18, R_IMM(31), 0           ; lane_in_wave
    R4_V_LSHRREV_B32_E32 19, R_IMM(5), 0            ; wave_id (0..7)
    R4_S_MOV_B32_LIT     14, 4096                   ; 1024 F32s = 4096B/iter
    R4_S_MOV_B32         15, R_IMM(8)               ; 8 iters for 8192

    ; Step 1: Zero routed_out[8192]
    R4_S_MOV_B32         16, 4
    R4_S_MOV_B32         17, 5
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_S_MOV_B32         18, R_IMM(0)
.zero_lp:
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  1, 2, 16, 0
    R4_GLOBAL_STORE_B32  1, 2, 16, 4
    R4_GLOBAL_STORE_B32  1, 2, 16, 8
    R4_GLOBAL_STORE_B32  1, 2, 16, 12
    R4_S_ADD_CO_U32      16, 16, 14
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 15
    R4_S_CBRANCH_SCC1    .zero_lp
    R4_S_WAIT_STORECNT   0

    ; Step 2: Loop slot = s19 = 0..7
    R4_S_MOV_B32         19, R_IMM(0)
.slot_lp:
    R4_S_LSHL_B32        20, 19, R_IMM(2)
    R4_S_ADD_CO_U32      26, 10, 20
    R4_S_ADD_CO_CI_U32   27, 11, R_IMM(0)
    R4_S_LOAD_B32        23, 26, 0                  ; s23 = local_id (s[26:27] even-aligned!)
    R4_S_ADD_CO_U32      26, 12, 20
    R4_S_ADD_CO_CI_U32   27, 13, R_IMM(0)
    R4_S_LOAD_B32        24, 26, 0                  ; s24 = weight_f32 (s[26:27] even-aligned!)
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      23, R_IMM(64)
    R4_S_CBRANCH_SCC0    .slot_next

    ; Compute exp_ptr = moe_out + slot * 32768 -> s[26:27]
    R4_S_LSHL_B32        25, 19, R_IMM(15)
    R4_S_ADD_CO_U32      26, 6, 25
    R4_S_ADD_CO_CI_U32   27, 7, R_IMM(0)

    ; Pass 1: sum_sq(exp_ptr)
    R4_S_MOV_B32         28, 26
    R4_S_MOV_B32         29, 27
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_S_MOV_B32         18, R_IMM(0)
.ss_lp:
    R4_GLOBAL_LOAD_B128  4, 1, 28, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    2, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    2, R_VSRC(5), 5
    R4_V_FMAC_F32_E32    2, R_VSRC(6), 6
    R4_V_FMAC_F32_E32    2, R_VSRC(7), 7
    R4_S_ADD_CO_U32      28, 28, 14
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 15
    R4_S_CBRANCH_SCC1    .ss_lp

    R4_WAVE32_SUM_F32    2, 3
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 18
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .lds_skip
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 19
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_STORE_B32      10, 2, 0
    R4_S_WAIT_DSCNT      0
.lds_skip:
    R4_S_MOV_B32         S_EXEC_LO, 30
    R4_S_BARRIER

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .t0_skip
    R4_V_MOV_B32_E32     10, R_IMM(0)
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_LOAD_B32       2, 10, 0
    R4_DS_LOAD_B32       3, 10, 4
    R4_DS_LOAD_B32       4, 10, 8
    R4_DS_LOAD_B32       5, 10, 12
    R4_DS_LOAD_B32       6, 10, 16
    R4_DS_LOAD_B32       7, 10, 20
    R4_DS_LOAD_B32       8, 10, 24
    R4_DS_LOAD_B32       9, 10, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     2, R_VSRC(2), 3
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7
    R4_V_ADD_F32_E32     8, R_VSRC(8), 9
    R4_V_ADD_F32_E32     2, R_VSRC(2), 4
    R4_V_ADD_F32_E32     6, R_VSRC(6), 8
    R4_V_ADD_F32_E32     2, R_VSRC(2), 6
    R4_V_MUL_F32_LIT     2, 0x39000000, 2           ; / 8192
    R4_V_ADD_F32_LIT     2, 0x2B8CBCCC, 2           ; + 1e-12
    R4_V_RSQ_F32_E32     2, R_VSRC(2)
    R4_V_MUL_F32_E32     2, 24, 2                   ; inv_rms * weight_f32
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_STORE_B32      10, 2, 0
    R4_S_WAIT_DSCNT      0
.t0_skip:
    R4_S_MOV_B32         S_EXEC_LO, 30
    R4_S_BARRIER

    R4_V_MOV_B32_E32     10, R_IMM(0)
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_LOAD_B32       2, 10, 0
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 31, 2                    ; s31 = inv_rms * weight_f32

    ; Pass 2: routed_out += exp_ptr * s31 * exp_out_norm[local_id]
    R4_S_MOV_B32         16, 4                      ; out ptr
    R4_S_MOV_B32         17, 5
    R4_S_LSHL_B32        25, 23, R_IMM(15)          ; local_id * 32768
    R4_S_ADD_CO_U32      28, 8, 25                  ; scale ptr
    R4_S_ADD_CO_CI_U32   29, 9, R_IMM(0)
    R4_S_MOV_B32         18, R_IMM(0)
.acc_lp:
    R4_GLOBAL_LOAD_B128  4,  1, 26, 0               ; exp_out
    R4_GLOBAL_LOAD_B128  8,  1, 28, 0               ; scale
    R4_GLOBAL_LOAD_B128  12, 1, 16, 0               ; routed_out
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     4, 31, 4
    R4_V_MUL_F32_E32     5, 31, 5
    R4_V_MUL_F32_E32     6, 31, 6
    R4_V_MUL_F32_E32     7, 31, 7

    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_FMAC_F32_E32    12, R_VSRC(4), 8
    R4_V_FMAC_F32_E32    13, R_VSRC(5), 9
    R4_V_FMAC_F32_E32    14, R_VSRC(6), 10
    R4_V_FMAC_F32_E32    15, R_VSRC(7), 11

    G1250_S_WAIT_ALU 0x3f9f  ; gfx1250 hazard: va_vdst(3)
    R4_GLOBAL_STORE_B32  1, 12, 16, 0
    G1250_S_WAIT_ALU 0x2f9f  ; gfx1250 hazard: va_vdst(2)
    R4_GLOBAL_STORE_B32  1, 13, 16, 4
    G1250_S_WAIT_ALU 0x1f9f  ; gfx1250 hazard: va_vdst(1)
    R4_GLOBAL_STORE_B32  1, 14, 16, 8
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  1, 15, 16, 12

    R4_S_ADD_CO_U32      16, 16, 14
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, 14
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, 14
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 15
    R4_S_CBRANCH_SCC1    .acc_lp
    R4_S_WAIT_STORECNT   0

.slot_next:
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_CMP_LT_U32      19, 15
    R4_S_CBRANCH_SCC1    .slot_lp

    R4_S_ENDPGM
