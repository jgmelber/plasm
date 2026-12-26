; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1030/engines/dense/k_rmsnorm.asm - RDNA4 (gfx1201) RMSNorm (LDS Tree Reduce)
;
; Computes: out[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i]
; Kernarg (32 bytes):
;   +0x00 : u64 out   (float[dim])
;   +0x08 : u64 x     (float[dim])
;   +0x10 : u64 w     (float[dim])
;   +0x18 : u32 dim
;   +0x1C : f32 eps
; Launch: block_x = 256, grid_x = 256 (1 workgroup), lds_bytes = 1024
; ============================================================================

bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 32, 1024, 16, 0, 0x80
times (256 - 64) db 0

; Entry: s[0:1] = kernarg_ptr, v0 = tid_x (0..255)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=x, s[8:9]=w, s10=dim, s11=eps
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     13, 256                    ; s13 = stride 256
    R4_V_MOV_B32_E32     1, R_IMM(0)                ; v1 = sum_sq = 0.0f
    R4_V_MOV_B32_E32     2, R_VSRC(0)               ; v2 = idx = tid

    ; Pass 1: accumulate sum(x[i]^2)
.p1_loop:
    R4_V_CMP_GT_U32_E32  10, 2                      ; vcc_lo = (dim > v2)
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p1_exit
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 2             ; v3 = idx * 4
    R4_GLOBAL_LOAD_B32   4, 3, 6, 0                 ; v4 = x[idx]
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    1, R_VSRC(4), 4            ; v1 += x[idx]^2
    R4_V_ADD_NC_U32_E32  2, 13, 2                   ; idx += 256
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BRANCH          .p1_loop
.p1_exit:
    R4_S_MOV_B32         S_EXEC_LO, 14

    ; Store partial sum_sq to LDS[tid]
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 0             ; v5 = tid * 4
    R4_DS_STORE_B32      5, 1, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; LDS tree reduction: stride = 128, 64, 32, 16, 8, 4, 2, 1
    R4_S_MOV_B32_LIT     15, 128
.red_loop:
    R4_V_CMP_GT_U32_E32  15, 0                      ; vcc_lo = (tid < stride)
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .red_skip
    R4_V_ADD_NC_U32_E32  6, 15, 0                   ; v6 = tid + stride
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6             ; v6 = (tid + stride) * 4
    R4_DS_LOAD_B32       7, 6, 0
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 7
    R4_DS_STORE_B32      5, 1, 0
    R4_S_WAIT_DSCNT      0
.red_skip:
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BARRIER
    R4_S_LSHR_B32        15, 15, R_IMM(1)
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .red_loop

    ; Load total sum_sq from LDS[0] and compute inv_rms = rsqrt(sum_sq / dim + eps)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_DS_LOAD_B32       7, 6, 0
    R4_S_WAIT_DSCNT      0
    R4_V_CVT_F32_U32_E32 8, 10                      ; v8 = (float)dim
    R4_V_RCP_F32_E32     8, R_VSRC(8)               ; v8 = 1.0f / dim
    R4_V_MUL_F32_E32     7, R_VSRC(7), 8            ; v7 = mean(x^2)
    R4_V_ADD_F32_E32     7, 11, 7                   ; v7 = mean(x^2) + eps
    R4_V_RSQ_F32_E32     7, R_VSRC(7)               ; v7 = inv_rms

    ; Pass 2: out[i] = x[i] * inv_rms * w[i]
    R4_V_MOV_B32_E32     2, R_VSRC(0)               ; v2 = tid
.p2_loop:
    R4_V_CMP_GT_U32_E32  10, 2
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p2_exit
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 2
    R4_GLOBAL_LOAD_B32   4, 3, 6, 0                 ; x[i]
    R4_GLOBAL_LOAD_B32   8, 3, 8, 0                 ; w[i]
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7            ; x[i] * inv_rms
    R4_V_MUL_F32_E32     4, R_VSRC(4), 8            ; * w[i]
    R4_GLOBAL_STORE_B32  3, 4, 4, 0                 ; out[i]
    R4_V_ADD_NC_U32_E32  2, 13, 2
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BRANCH          .p2_loop
.p2_exit:
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_ENDPGM
