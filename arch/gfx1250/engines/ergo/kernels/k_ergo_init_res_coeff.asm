; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ergo/kernels/k_ergo_init_res_coeff.asm - Precompute ErgoResidual (bc, rc)
;
; Matches sglang_ergo.py ErgoResidual.refresh_coefficients() exactly:
;   bc = sigmoid(s) = 1 / (1 + exp(-s))
;   if s < 1.0f:  rc = sqrt(1.0f - bc * bc)
;   else:         rc = bc * sqrt(2.0f * exp(-s) + exp(-2.0f * s))
;
; 1 WG = 64 threads, 1 F32/thread = 64 F32/WG -> 128 WGs for N=8192.
;
; Kernarg (32B):
;   +0x00: u64 bc_out   (f32[N])
;   +0x08: u64 rc_out   (f32[N])
;   +0x10: u64 scale_in (f32[N])
;   +0x18: u32 N        (8192)
;   +0x1C: u32 _pad
; Launch: block_x = 64, grid_x = N, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=bc, s[6:7]=rc, s[8:9]=s, s10=N
    R4_S_WAIT_KMCNT      0

    ; byte_off = (tgid * 64 + tid) * 4 = (tgid << 8) + (tid << 2)
    R4_S_LSHL_B32        12, 2, R_IMM(8)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0
    R4_V_ADD_NC_U32_E32  1, 12, 1

    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B32   2, 1, 8, 0                 ; v2 = s
    R4_S_MOV_B32_LIT     13, 0xBFB8AA3B             ; s13 = -log2(e)
    R4_S_WAIT_LOADCNT    0

    ; e_neg = exp(-s) = exp2(-s * log2(e)) -> v3
    R4_V_MUL_F32_E32     3, 13, 2
    R4_V_EXP_F32_E32     3, R_VSRC(3)               ; v3 = exp(-s)

    ; bc = 1 / (1 + e_neg) -> v4
    R4_V_ADD_F32_E32     4, R_F1, 3
    R4_V_RCP_F32_E32     4, R_VSRC(4)               ; v4 = bc

    ; rc_lo = sqrt(max(1e-30, 1 - bc*bc)) = x * rsqrt(x) -> v5
    R4_V_MUL_F32_E32     5, R_VSRC(4), 4
    R4_V_SUB_F32_E32     5, R_F1, 5                 ; 1.0f - bc^2
    R4_V_MAX_NUM_F32_E32 5, R_IMM(0), 5
    R4_V_ADD_F32_LIT     8, 0x0DA24260, 5           ; x + 1e-30f
    R4_V_RSQ_F32_E32     8, R_VSRC(8)               ; rsqrt(x + 1e-30)
    R4_V_MUL_F32_E32     5, R_VSRC(5), 8            ; v5 = rc_lo

    ; rc_hi = bc * sqrt(2*e_neg + e_neg*e_neg) -> v6
    R4_V_MUL_F32_E32     6, R_VSRC(3), 3            ; e_neg^2
    R4_V_ADD_F32_E32     7, R_VSRC(3), 3            ; 2*e_neg
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7
    R4_V_ADD_F32_LIT     8, 0x0DA24260, 6           ; y + 1e-30f
    R4_V_RSQ_F32_E32     8, R_VSRC(8)
    R4_V_MUL_F32_E32     6, R_VSRC(6), 8            ; sqrt(y)
    R4_V_MUL_F32_E32     6, R_VSRC(4), 6            ; v6 = rc_hi

    ; rc = (s < 1.0f) ? rc_lo : rc_hi  <=>  (1.0f > s) ? v5 : v6
    R4_V_CMP_GT_F32_E32  R_F1, 2                    ; vcc = (1.0f > s)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 5            ; v6 = vcc ? rc_lo : rc_hi

    G1250_S_WAIT_ALU 0xff9f  ; gfx1250 hazard: va_vdst(15)
    R4_GLOBAL_STORE_B32  1, 4, 4, 0                 ; bc_out[i] = bc
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  1, 6, 6, 0                 ; rc_out[i] = rc
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
