; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_hc_norm.asm - RDNA4 (gfx1201) Grouped RMSNorm + Optional Q8_1
; Kernarg (40B): { u64 out, u64 x, u64 w, u32 dim, f32 eps, u64 out_q8 (0=skip) }
; Launch: block_x = 256, grid_x = n_groups * 256, lds_bytes = 1024
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 40, 1024, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = group c
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=x, s[8:9]=w, s10=dim, s11=eps
    R4_S_LOAD_B64        16, 0, 32                  ; s[16:17]=out_q8 (0 if unused)
    R4_S_WAIT_KMCNT      0

    ; Offset out, x by tgid * dim * 4; offset w by (tgid & 3) * dim * 4 (supports B=1 and B=4!)
    R4_S_LSHL_B32        12, 10, R_IMM(2)
    R4_S_MUL_I32         19, 2, 12                  ; tgid * dim * 4
    R4_S_ADD_CO_U32      4, 4, 19
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 19
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_AND_B32         19, 2, R_IMM(3)            ; c = tgid & 3
    R4_S_MUL_I32         19, 19, 12                 ; c * dim * 4
    R4_S_ADD_CO_U32      8, 8, 19
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Check if out_q8 != 0; if so, offset s[16:17] by c * (dim / 32) * 40
    R4_S_OR_B32          18, 16, 17                 ; s18 != 0 iff out_q8 != 0
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_q8_off
    R4_S_LSHR_B32        12, 10, R_IMM(5)           ; dim / 32
    R4_S_MUL_I32         12, 12, R_IMM(40)          ; bytes per group in Q8_1
    R4_S_MUL_I32         12, 2, 12
    R4_S_ADD_CO_U32      16, 16, 12
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
.no_q8_off:

    R4_S_MOV_B32_LIT     13, 256
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_VSRC(0)

.p1_loop:
    R4_V_CMP_GT_U32_E32  10, 2
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p1_exit
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 2
    R4_GLOBAL_LOAD_B32   4, 3, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    1, R_VSRC(4), 4
    R4_V_ADD_NC_U32_E32  2, 13, 2
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BRANCH          .p1_loop
.p1_exit:
    R4_S_MOV_B32         S_EXEC_LO, 14

    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 0
    R4_DS_STORE_B32      5, 1, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32_LIT     15, 128
.red_loop:
    R4_V_CMP_GT_U32_E32  15, 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .red_skip
    R4_V_ADD_NC_U32_E32  6, 15, 0
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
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

    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_DS_LOAD_B32       7, 6, 0
    R4_S_WAIT_DSCNT      0
    R4_V_CVT_F32_U32_E32 8, 10
    R4_V_RCP_F32_E32     8, R_VSRC(8)
    R4_V_MUL_F32_E32     7, R_VSRC(7), 8
    R4_V_ADD_F32_E32     7, 11, 7
    R4_V_RSQ_F32_E32     7, R_VSRC(7)

    R4_V_MOV_B32_E32     2, R_VSRC(0)
.p2_loop:
    R4_V_CMP_GT_U32_E32  10, 2
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p2_exit
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 2
    R4_GLOBAL_LOAD_B32   4, 3, 6, 0
    R4_GLOBAL_LOAD_B32   8, 3, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7
    R4_V_MUL_F32_E32     4, R_VSRC(4), 8
    R4_GLOBAL_STORE_B32  3, 4, 4, 0

    ; If out_q8 != 0, quantize Wave32 (val=v4, gid=v2) -> out_q8 (s[16:17])!
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_q8
    WAVE32_QUANT_Q8_1    4, 2, 16, 9, 20
.skip_q8:
    R4_V_ADD_NC_U32_E32  2, 13, 2
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BRANCH          .p2_loop
.p2_exit:
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_ENDPGM
