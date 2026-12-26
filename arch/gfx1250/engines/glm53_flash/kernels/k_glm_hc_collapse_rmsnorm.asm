; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_hc_collapse_rmsnorm.asm - gfx1250-strict
;   Fused mHC Stream Collapse + Weighted RMSNorm (eliminates 90 dispatches/tok!)
;
; Computes:
;   c[i] = sum_{s=0..3} hc_pre[s] * streams[s, i]   (cached in LDS[0..dim*4-1])
;   y[i] = c[i] * rsqrt(mean(c^2) + eps) * bf16_to_f32(w_bf16[i])
;
; Supports dim = 4096 (or any multiple of 512 <= 4096, e.g. 512 in unit tests).
;
; Kernarg (48B):
;   +0x00: u64 y_out    (f32[dim])
;   +0x08: u64 streams  (f32[4, dim])
;   +0x10: u64 hc_pre   (f32[4])
;   +0x18: u64 w_bf16   (bf16[dim])
;   +0x20: u32 dim      (multiple of 512, <= 4096)
;   +0x24: f32 eps      (1e-5f)
; Launch: block_x = 256, grid_x = 256, lds_bytes = 16416 (16384 + 32)
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 48, 16416, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=y, s[6:7]=streams, s[8:9]=hc_pre, s[10:11]=w
    R4_S_LOAD_B64        12, 0, 32                  ; s12=dim, s13=eps
    R4_S_WAIT_KMCNT      0

    ; Load hc_pre[0..3] -> s[24:27]
    R4_S_LOAD_B128       24, 8, 0
    R4_S_WAIT_KMCNT      0

    ; Stream pointers: s[6:7]=S0, s[28:29]=S1, s[30:31]=S2, s[32:33]=S3
    R4_S_LSHL_B32        14, 12, R_IMM(2)           ; s14 = stream_bytes = dim * 4
    R4_S_ADD_CO_U32      28, 6,  14
    R4_S_ADD_CO_CI_U32   29, 7,  R_IMM(0)
    R4_S_ADD_CO_U32      30, 28, 14
    R4_S_ADD_CO_CI_U32   31, 29, R_IMM(0)
    R4_S_ADD_CO_U32      32, 30, 14
    R4_S_ADD_CO_CI_U32   33, 31, R_IMM(0)

    ; Pass 1: Collapse 4 streams -> LDS[0..dim*4-1] and accumulate sum_sq (512 elems/iter)
    R4_S_LSHR_B32        15, 12, R_IMM(9)           ; n_iters = dim / 512
    R4_S_MOV_B32         16, R_IMM(0)               ; iter = 0
    R4_S_MOV_B32_LIT     17, 2048                   ; 512 * 4 B stride

    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0             ; v1 = tid * 8 (2 F32 global/LDS off)
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq
    R4_V_MOV_B32_E32     3, R_VSRC(1)               ; v3 = lds_off (starts at tid * 8)

.p1_lp:
    R4_GLOBAL_LOAD_B64   4,  1, 6,  0               ; S0
    R4_GLOBAL_LOAD_B64   6,  1, 28, 0               ; S1
    R4_GLOBAL_LOAD_B64   8,  1, 30, 0               ; S2
    R4_GLOBAL_LOAD_B64   10, 1, 32, 0               ; S3
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     12, 24, 4
    R4_V_MUL_F32_E32     13, 24, 5
    R4_V_FMAC_F32_E32    12, 25, 6
    R4_V_FMAC_F32_E32    13, 25, 7
    R4_V_FMAC_F32_E32    12, 26, 8
    R4_V_FMAC_F32_E32    13, 26, 9
    R4_V_FMAC_F32_E32    12, 27, 10
    R4_V_FMAC_F32_E32    13, 27, 11

    R4_DS_STORE_B32      3, 12, 0
    R4_DS_STORE_B32      3, 13, 4
    R4_V_FMAC_F32_E32    2, R_VSRC(12), 12
    R4_V_FMAC_F32_E32    2, R_VSRC(13), 13

    R4_S_ADD_CO_U32      6,  6,  17
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, 17
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, 17
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    R4_S_ADD_CO_U32      32, 32, 17
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_V_ADD_NC_U32_E32  3,  17, 3

    R4_S_ADD_CO_U32      16, 16, R_IMM(1)
    R4_S_CMP_LT_U32      16, 15
    R4_S_CBRANCH_SCC1    .p1_lp
    R4_S_WAIT_DSCNT      0

    ; Wave32 DPP reduction -> LDS[16384 + wave * 4]
    R4_WAVE32_SUM_F32    2, 14
    R4_V_AND_B32_E32     14, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 15, R_IMM(5), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 14
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 15
    R4_DS_STORE_B32      16, 2, 16384
    R4_S_WAIT_DSCNT      0
.skip_st:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BARRIER

    ; Thread 0 reduces 8 waves -> inv_rms -> LDS[16384]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_t0
    R4_V_MOV_B32_E32     16, R_IMM(0)
    R4_DS_LOAD_B32       4, 16, 16384
    R4_DS_LOAD_B32       5, 16, 16388
    R4_DS_LOAD_B32       6, 16, 16392
    R4_DS_LOAD_B32       7, 16, 16396
    R4_DS_LOAD_B32       8, 16, 16400
    R4_DS_LOAD_B32       9, 16, 16404
    R4_DS_LOAD_B32       10, 16, 16408
    R4_DS_LOAD_B32       11, 16, 16412
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7
    R4_V_ADD_F32_E32     8, R_VSRC(8), 9
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     4, R_VSRC(4), 6
    R4_V_ADD_F32_E32     8, R_VSRC(8), 10
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_CVT_F32_U32_E32 5, 12
    R4_V_RCP_F32_E32     5, R_VSRC(5)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     4, 13, 4
    R4_V_RSQ_F32_E32     4, R_VSRC(4)
    R4_DS_STORE_B32      16, 4, 16384
    R4_S_WAIT_DSCNT      0
.skip_t0:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BARRIER

    R4_V_MOV_B32_E32     16, R_IMM(0)
    R4_DS_LOAD_B32       2, 16, 16384
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 21, 2                    ; s21 = inv_rms

    ; Pass 2: Read collapsed c from LDS, multiply by inv_rms * w_bf16 -> store y_out
    R4_V_MOV_B32_E32     3, R_VSRC(1)               ; v3 = lds_off = tid * 8
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 0            ; v14 = tid * 4 (2 bf16 offset)
    R4_S_MOV_B32         16, R_IMM(0)
    R4_S_MOV_B32_LIT     18, 1024                   ; w stride = 512 * 2 B
    R4_S_MOV_B32_LIT     22, 0xFFFF0000

.p2_lp:
    R4_DS_LOAD_B32       4, 3, 0                    ; v4 = c0 from LDS!
    R4_DS_LOAD_B32       5, 3, 4                    ; v5 = c1 from LDS!
    R4_GLOBAL_LOAD_B32   6, 14, 10, 0               ; v6 = {w1, w0} bf16
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 7, R_IMM(16), 6
    R4_V_AND_B32_E32     8, 22, 6
    R4_V_MUL_F32_E32     4, 21, 4
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7
    R4_V_MUL_F32_E32     5, 21, 5
    R4_V_MUL_F32_E32     5, R_VSRC(5), 8
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4

    R4_S_ADD_CO_U32      4,  4,  17
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 18
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_V_ADD_NC_U32_E32  3,  17, 3

    R4_S_ADD_CO_U32      16, 16, R_IMM(1)
    R4_S_CMP_LT_U32      16, 15
    R4_S_CBRANCH_SCC1    .p2_lp

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
