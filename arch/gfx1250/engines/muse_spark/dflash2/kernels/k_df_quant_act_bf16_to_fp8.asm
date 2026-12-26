; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/dflash2/kernels/k_df_quant_act_bf16_to_fp8.asm
; GFX1250 Fast 8-Wave/WG Per-Row Dynamic BF16 -> OCP FP8 E4M3 Activation Quantizer
;
; For each row m in [0 .. M-1] (1 WG = 256 threads = 8 Wave32s):
; amax = max_{k=0..K-1} |A_bf16[m, k]|
; scale_A[m] = (amax == 0) ? 1.0f : (amax / 448.0f)
; inv_scale = (amax == 0) ? 0.0f : (448.0f / amax)
; A_fp8[m, k] = fp8_e4m3(A_bf16[m, k] * inv_scale)
;
; Kernarg (32B):
; +0x00: u64 out_fp8 (u8[M, K], must NOT alias in_bf16!)
; +0x08: u64 out_scale (f32[M])
; +0x10: u64 in_bf16 (bf16[M, K])
; +0x18: u32 M (8 or 16)
; +0x1C: u32 K (multiple of 128, e.g. 1024, 3584, 5120, 8192)
;
; Launch: block_x = 256 (8 Wave32s/WG), grid_x = M * 256, lds_bytes = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define G1250_SCOPE_DEV 0x00080000

%macro G1250_GLOBAL_LOAD_B64_DEV 4
    dd (0xEE054000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B32_DEV 4
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_LO 3
    dd (0xD7690000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_HI 3
    dd (0xD7694000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

GFX1250_KERNEL_DESC 256, 32, 32, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row m (0..M-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_fp8, s[6:7]=out_scale, s[8:9]=in_bf16, s10=M, s11=K
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

    ; Advance row pointers: out_fp8 += m * K, in_bf16 += m * K * 2
    R4_S_MUL_I32         12, 2, 11
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_LSHL_B32        13, 12, R_IMM(1)
    R4_S_ADD_CO_U32      8, 8, 13
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_MOV_B32_LIT     15, 0xFFFF0000
    R4_S_MOV_B32_LIT     16, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     17, 1024                   ; elems/iter (256 threads x 4 elems)

    ; Pass 1: find row amax across K (stride = 1024 elems)
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0             ; v3 = col = tid * 4
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = local amax = 0.0f
    R4_S_MOV_B32         18, R_IMM(0)               ; s18 = base_col = 0

.p1_lp:
    R4_S_CMP_LT_U32      18, 11
    R4_S_CBRANCH_SCC0    .p1_reduce

    R4_V_CMP_GT_U32_E32  11, 3                      ; vcc = (K > col)
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p1_next

    R4_V_LSHLREV_B32_E32 1, R_IMM(1), 3             ; v1 = col * 2 (BF16 byte off)
    G1250_GLOBAL_LOAD_B64_DEV 4, 1, 8, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 6, R_IMM(16), 4
    R4_V_AND_B32_E32     7, 15, 4
    R4_V_LSHLREV_B32_E32 8, R_IMM(16), 5
    R4_V_AND_B32_E32     9, 15, 5

    R4_V_AND_B32_E32     6, 16, 6
    R4_V_AND_B32_E32     7, 16, 7
    R4_V_AND_B32_E32     8, 16, 8
    R4_V_AND_B32_E32     9, 16, 9

    R4_V_MAX_NUM_F32_E32 6, R_VSRC(6), 7
    R4_V_MAX_NUM_F32_E32 8, R_VSRC(8), 9
    R4_V_MAX_NUM_F32_E32 6, R_VSRC(6), 8
    R4_V_MAX_NUM_F32_E32 2, R_VSRC(2), 6

.p1_next:
    R4_S_MOV_B32         S_EXEC_LO, 19
    R4_S_ADD_CO_U32      18, 18, 17
    R4_V_ADD_NC_U32_E32  3, 17, 3
    R4_S_BRANCH          .p1_lp

.p1_reduce:
    ; Wave32 max reduction (5-step XOR ds_bpermute)
    R4_V_AND_B32_E32     12, R_IMM(31), 0           ; v12 = lane (0..31)
    R4_V_LSHRREV_B32_E32 13, R_IMM(5), 0            ; v13 = wave_id (0..7)
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     10, R_IMM(_xor), 12
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 10
    R4_DS_BPERMUTE_B32   11, 10, 2
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 2, R_VSRC(2), 11
    %assign _xor _xor >> 1
    %endrep

    ; Lane 0 of each wave stores to LDS[wave_id * 4]
    R4_V_LSHLREV_B32_E32 13, R_IMM(2), 13
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 12
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st
    R4_DS_STORE_B32      13, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 19
    R4_S_BARRIER

    ; All waves load 8 wave maxes from LDS and reduce
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_DS_LOAD_B32       2,  10, 0
    R4_DS_LOAD_B32       4,  10, 4
    R4_DS_LOAD_B32       5,  10, 8
    R4_DS_LOAD_B32       6,  10, 12
    R4_DS_LOAD_B32       7,  10, 16
    R4_DS_LOAD_B32       8,  10, 20
    R4_DS_LOAD_B32       9,  10, 24
    R4_DS_LOAD_B32       11, 10, 28
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 2,  R_VSRC(2),  4
    R4_V_MAX_NUM_F32_E32 5,  R_VSRC(5),  6
    R4_V_MAX_NUM_F32_E32 7,  R_VSRC(7),  8
    R4_V_MAX_NUM_F32_E32 9,  R_VSRC(9),  11
    R4_V_MAX_NUM_F32_E32 2,  R_VSRC(2),  5
    R4_V_MAX_NUM_F32_E32 7,  R_VSRC(7),  9
    R4_V_MAX_NUM_F32_E32 2,  R_VSRC(2),  7

    R4_V_READFIRSTLANE_B32 22, 2                    ; s22 = amax

    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC0    .nonzero_amax
    R4_S_MOV_B32_LIT     23, 0x3F800000             ; scale = 1.0f
    R4_S_MOV_B32         24, R_IMM(0)               ; inv_scale = 0.0f
    R4_S_BRANCH          .store_scale
.nonzero_amax:
    R4_V_MOV_B32_E32     3, 22
    R4_V_MUL_F32_LIT     4, 0x3B124925, 3           ; scale = amax / 448.0f
    R4_V_RCP_F32_E32     5, R_VSRC(4)               ; inv_scale = 1.0f / scale
    R4_V_READFIRSTLANE_B32 23, 4
    R4_V_READFIRSTLANE_B32 24, 5

.store_scale:
    ; Thread 0 stores out_scale[m]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_sc_st
    R4_S_LSHL_B32        12, 2, R_IMM(2)
    R4_V_MOV_B32_E32     10, 12
    R4_V_MOV_B32_E32     11, 23
    G1250_GLOBAL_STORE_B32_DEV 10, 11, 6, 0
.skip_sc_st:
    R4_S_MOV_B32         S_EXEC_LO, 19

    ; Pass 2: quantize BF16 -> FP8
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0             ; v3 = col = tid * 4
    R4_S_MOV_B32         18, R_IMM(0)

.p2_lp:
    R4_S_CMP_LT_U32      18, 11
    R4_S_CBRANCH_SCC0    .done

    R4_V_CMP_GT_U32_E32  11, 3
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p2_next

    R4_V_LSHLREV_B32_E32 1, R_IMM(1), 3             ; v1 = col * 2 (BF16 byte off)
    G1250_GLOBAL_LOAD_B64_DEV 4, 1, 8, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 6, R_IMM(16), 4
    R4_V_AND_B32_E32     7, 15, 4
    R4_V_LSHLREV_B32_E32 8, R_IMM(16), 5
    R4_V_AND_B32_E32     9, 15, 5

    R4_V_MUL_F32_E32     6, 24, 6
    R4_V_MUL_F32_E32     7, 24, 7
    R4_V_MUL_F32_E32     8, 24, 8
    R4_V_MUL_F32_E32     9, 24, 9

    G1250_V_CVT_PK_FP8_F32_LO 10, 6, 7
    G1250_V_CVT_PK_FP8_F32_HI 10, 8, 9

    G1250_GLOBAL_STORE_B32_DEV 3, 10, 4, 0

.p2_next:
    R4_S_MOV_B32         S_EXEC_LO, 19
    R4_S_ADD_CO_U32      18, 18, 17
    R4_V_ADD_NC_U32_E32  3, 17, 3
    R4_S_BRANCH          .p2_lp

.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
