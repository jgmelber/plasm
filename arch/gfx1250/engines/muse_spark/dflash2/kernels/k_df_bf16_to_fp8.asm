; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/dflash2/kernels/k_df_bf16_to_fp8.asm
; GFX1250 Fast In-Place / Out-of-Place BF16 -> OCP FP8 E4M3 Activation Converter
;
; Converts N BF16 elements (N multiple of 256) to N FP8 E4M3 bytes using hardware
; v_cvt_pk_fp8_f32. Each thread converts 4 BF16s (8B) -> 4 FP8s (4B).
;
; Kernarg (24B):
; +0x00: u64 out_fp8 (u8[N])
; +0x08: u64 in_bf16 (bf16[N])
; +0x10: u32 N (multiple of 256)
; +0x14: u32 _pad
;
; Launch: block_x = 64, grid_x = (N / 256) * 64 = N >> 2, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_V_CVT_PK_FP8_F32_LO 3
    dd (0xD7690000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_HI 3
    dd (0xD7694000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

GFX1250_KERNEL_DESC 256, 24, 0, 12, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=out_fp8, s[6:7]=in_bf16
    R4_S_LOAD_B32        8, 0, 16                   ; s8 = N
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        9, 2, R_IMM(6)             ; tgid * 64
    R4_V_ADD_NC_U32_E32  1, 9, 0                    ; v1 = global_tid (each handles 4 elems)
    R4_S_LSHR_B32        10, 8, R_IMM(2)            ; s10 = N / 4
    R4_V_CMP_GT_U32_E32  10, 1
    R4_S_AND_SAVEEXEC_B32 11, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 2, R_IMM(3), 1             ; v2 = tid * 8 (BF16 byte off)
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1             ; v3 = tid * 4 (FP8 byte off)
    R4_S_MOV_B32_LIT     12, 0xFFFF0000

    R4_GLOBAL_LOAD_B64   4, 2, 6, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 6, R_IMM(16), 4
    R4_V_AND_B32_E32     7, 12, 4
    R4_V_LSHLREV_B32_E32 8, R_IMM(16), 5
    R4_V_AND_B32_E32     9, 12, 5

    R4_S_MOV_B32_LIT     13, 0x43DC0000             ; +440.0f
    R4_S_MOV_B32_LIT     14, 0xC3DC0000             ; -440.0f
    R4_V_MIN_NUM_F32_E32 6, 13, 6
    R4_V_MAX_NUM_F32_E32 6, 14, 6
    R4_V_MIN_NUM_F32_E32 7, 13, 7
    R4_V_MAX_NUM_F32_E32 7, 14, 7
    R4_V_MIN_NUM_F32_E32 8, 13, 8
    R4_V_MAX_NUM_F32_E32 8, 14, 8
    R4_V_MIN_NUM_F32_E32 9, 13, 9
    R4_V_MAX_NUM_F32_E32 9, 14, 9

    G1250_V_CVT_PK_FP8_F32_LO 10, 6, 7
    G1250_V_CVT_PK_FP8_F32_HI 10, 8, 9

    R4_GLOBAL_STORE_B32  3, 10, 4, 0
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
