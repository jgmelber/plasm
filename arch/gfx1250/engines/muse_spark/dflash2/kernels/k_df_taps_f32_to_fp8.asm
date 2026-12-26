; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/dflash2/kernels/k_df_taps_f32_to_fp8.asm
; GFX1250 8-Wave/WG Fused TAPS_CTX F32 Column-Slice -> Dynamic Per-Row FP8 E4M3
; + scale_A + optional bar=0 sig_ptr!
;
; Replaces 8 separate k_f32_to_bf16 dispatches + 1 k_df_quant_act_bf16_to_fp8
; dispatch + 1 bar=1 barrier in Stage 0a of live E2E DFlash2!
;
; For each row m in [0 .. M-1] (1 WG = 256 threads = 8 Wave32s):
; src_row = in_f32 + m * src_stride_bytes + src_col_off_bytes
; amax = max_{k=0..K-1} |src_row[k]|
; out_scale[m] = (amax == 0) ? 1.0f : (amax / 448.0f)
; out_fp8[m, k] = fp8_e4m3(src_row[k] / out_scale[m])
;
; Kernarg (48B):
; +0x00: u64 out_fp8 (u8[M, K] OCP FP8 E4M3)
; +0x08: u64 out_scale (f32[M])
; +0x10: u64 in_f32 (f32[M, DF_FC_IN] base + src_col_off_bytes)
; +0x18: u32 M (8)
; +0x1C: u32 K (fc_k_pg = 5120 in TP8, 10240 in TP4)
; +0x20: u32 src_stride_bytes (DF_FC_IN * 4 = 163840)
; +0x24: u32 _pad
; +0x28: u64 sig_ptr (optional bar=0 wave completion counter; 0 = disabled)
;
; Launch: block_x = 256 (8 Wave32s/WG), grid_x = M * 256, lds_bytes = 32, vgprs = 16
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define G1250_SCOPE_DEV 0x00080000

%macro G1250_GLOBAL_LOAD_B128_DEV 4
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B32_DEV 4
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_ATOMIC_ADD_U32_DEV 3
    dd (0xEE0D4000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((%1) & 0xFF)
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_LO 3
    dd (0xD7690000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_HI 3
    dd (0xD7694000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

GFX1250_KERNEL_DESC 256, 48, 32, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row m (0..M-1)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out_fp8, s[6:7]=out_scale, s[8:9]=in_f32, s10=M, s11=K
    R4_S_LOAD_B128       12, 0, 32                  ; s12=src_stride_bytes, s13=pad, s[14:15]=sig_ptr
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

    ; Advance row pointers: out_fp8 += m * K, in_f32 += m * src_stride_bytes
    R4_S_MUL_I32         20, 2, 11
    R4_S_ADD_CO_U32      4,  4, 20
    R4_S_ADD_CO_CI_U32   5,  5, R_IMM(0)
    R4_S_MUL_I32         21, 2, 12
    R4_S_ADD_CO_U32      8,  8, 21
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)

    R4_S_MOV_B32_LIT     16, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     17, 1024                   ; elems/iter (256 threads x 4 floats)

    ; Pass 1: find row amax across K
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0             ; v3 = col = tid * 4
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = local amax
    R4_S_MOV_B32         18, R_IMM(0)

.p1_lp:
    R4_S_CMP_LT_U32      18, 11
    R4_S_CBRANCH_SCC0    .p1_reduce

    R4_V_CMP_GT_U32_E32  11, 3
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p1_next

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 3             ; v1 = col * 4 (F32 byte off)
    G1250_GLOBAL_LOAD_B128_DEV 4, 1, 8, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_AND_B32_E32     4, 16, 4
    R4_V_AND_B32_E32     5, 16, 5
    R4_V_AND_B32_E32     6, 16, 6
    R4_V_AND_B32_E32     7, 16, 7

    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 5
    R4_V_MAX_NUM_F32_E32 6, R_VSRC(6), 7
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 6
    R4_V_MAX_NUM_F32_E32 2, R_VSRC(2), 4

.p1_next:
    R4_S_MOV_B32         S_EXEC_LO, 19
    R4_S_ADD_CO_U32      18, 18, 17
    R4_V_ADD_NC_U32_E32  3,  17, 3
    R4_S_BRANCH          .p1_lp

.p1_reduce:
    R4_V_AND_B32_E32     12, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 13, R_IMM(5), 0
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     10, R_IMM(_xor), 12
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 10
    R4_DS_BPERMUTE_B32   11, 10, 2
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 2, R_VSRC(2), 11
    %assign _xor _xor >> 1
    %endrep

    R4_V_LSHLREV_B32_E32 13, R_IMM(2), 13
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 12
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st
    R4_DS_STORE_B32      13, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 19
    R4_S_BARRIER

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
    R4_V_READFIRSTLANE_B32 22, 2

    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC0    .nonzero_amax
    R4_S_MOV_B32_LIT     23, 0x3F800000
    R4_S_MOV_B32         24, R_IMM(0)
    R4_S_BRANCH          .store_scale
.nonzero_amax:
    R4_V_MOV_B32_E32     3, 22
    R4_V_MUL_F32_LIT     4, 0x3B124925, 3           ; scale = amax / 448.0f
    R4_V_RCP_F32_E32     5, R_VSRC(4)               ; inv_scale = 1.0f / scale
    R4_V_READFIRSTLANE_B32 23, 4
    R4_V_READFIRSTLANE_B32 24, 5

.store_scale:
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_sc_st
    R4_S_LSHL_B32        20, 2, R_IMM(2)
    R4_V_MOV_B32_E32     10, 20
    R4_V_MOV_B32_E32     11, 23
    G1250_GLOBAL_STORE_B32_DEV 10, 11, 6, 0
.skip_sc_st:
    R4_S_MOV_B32         S_EXEC_LO, 19

    ; Pass 2: quantize F32 -> FP8
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0
    R4_S_MOV_B32         18, R_IMM(0)

.p2_lp:
    R4_S_CMP_LT_U32      18, 11
    R4_S_CBRANCH_SCC0    .done

    R4_V_CMP_GT_U32_E32  11, 3
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p2_next

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 3
    G1250_GLOBAL_LOAD_B128_DEV 4, 1, 8, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     4, 24, 4
    R4_V_MUL_F32_E32     5, 24, 5
    R4_V_MUL_F32_E32     6, 24, 6
    R4_V_MUL_F32_E32     7, 24, 7

    G1250_V_CVT_PK_FP8_F32_LO 10, 4, 5
    G1250_V_CVT_PK_FP8_F32_HI 10, 6, 7

    G1250_GLOBAL_STORE_B32_DEV 3, 10, 4, 0

.p2_next:
    R4_S_MOV_B32         S_EXEC_LO, 19
    R4_S_ADD_CO_U32      18, 18, 17
    R4_V_ADD_NC_U32_E32  3,  17, 3
    R4_S_BRANCH          .p2_lp

.done:
    R4_S_WAIT_STORECNT   0

    ; Optional wave completion signal (M * 8 waves)
    R4_S_OR_B32          20, 14, 15
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_sig
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_MOV_B32_E32     0, R_IMM(0)
    R4_V_MOV_B32_E32     1, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_DEV 0, 1, 14
.no_sig:
    R4_S_ENDPGM
