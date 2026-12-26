; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/dflash2/kernels/k_df_rmsnorm_fp8.asm
; GFX1250 8-Wave/WG Fused RMSNorm (D=8192) -> Per-Row Dynamic FP8 E4M3 + scale_A
; (+ optional F32 output, + optional bar=0 wait_ptr & sig_ptr!)
;
; Eliminates standalone k_df_quant_act_bf16_to_fp8 dispatches after:
; - Stage 0 hidden_norm (DF_WS_AR_LOCAL -> CTX_FP8 + CTX_SCALE_A + CTX_F32)
; - Stage 1 il=0 input_layernorm (X_F32 -> NORM_FP8 + NORM_SCALE_A + NORM_F32)
;
; Kernarg (72B):
; +0x00: u64 y_fp8 (u8[M, 8192] OCP FP8 E4M3)
; +0x08: u64 y_scale (f32[M] per-row scale_A = amax / 448.0f)
; +0x10: u64 y_f32 (optional f32[M, 8192], 0 = skip)
; +0x18: u64 x_f32 (f32[M, 8192] input)
; +0x20: u64 w_bf16 (bf16[8192] RMSNorm weight)
; +0x28: u32 M (8 or 16)
; +0x2C: u32 eps (0x3727C5AC = 1e-5f)
; +0x30: u64 wait_ptr (optional bar=0 atomic wait counter; 0 = disabled)
; +0x38: u32 wait_cnt (target wave count)
; +0x3C: u32 _pad
; +0x40: u64 sig_ptr (optional bar=0 wave completion counter; 0 = disabled)
;
; Launch: block_x = 256 (8 Wave32s/WG), grid_x = M * 256, lds_bytes = 32, vgprs = 64
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define G1250_SCOPE_DEV 0x00080000

%macro G1250_GLOBAL_LOAD_B32_DEV 4
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B128_DEV 4
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_S_SLEEP 1
    dd (0xBF830000 | ((%1) & 0xFFFF))
%endmacro

%macro G1250_GLOBAL_STORE_B32_DEV 4
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_DEV 4
    dd (0xEE074000 | ((%3) & 0x7F))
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

; Pass 2 chunk k (0..7): normalize v[32+k*4..+3] *= inv_rms * w_bf16, store optional y_f32, update amax v28
%macro RMS_NORM_CHUNK 1
    %assign _src   (32 + (%1) * 4)
    %assign _wreg  (12 + (%1) * 2)
    %assign _foff  ((%1) * 4096)

    R4_V_LSHLREV_B32_E32 6,  R_IMM(16), (_wreg+0)
    R4_V_AND_B32_E32     7,  26, (_wreg+0)
    R4_V_LSHLREV_B32_E32 8,  R_IMM(16), (_wreg+1)
    R4_V_AND_B32_E32     9,  26, (_wreg+1)

    R4_V_MUL_F32_E32     (_src+0), R_VSRC(_src+0), 2
    R4_V_MUL_F32_E32     (_src+1), R_VSRC(_src+1), 2
    R4_V_MUL_F32_E32     (_src+2), R_VSRC(_src+2), 2
    R4_V_MUL_F32_E32     (_src+3), R_VSRC(_src+3), 2

    R4_V_MUL_F32_E32     (_src+0), R_VSRC(_src+0), 6
    R4_V_MUL_F32_E32     (_src+1), R_VSRC(_src+1), 7
    R4_V_MUL_F32_E32     (_src+2), R_VSRC(_src+2), 8
    R4_V_MUL_F32_E32     (_src+3), R_VSRC(_src+3), 9

    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_yf32_%1
    G1250_GLOBAL_STORE_B128_DEV 1, _src, 8, _foff
.no_yf32_%1:

    R4_V_AND_B32_E32     6,  36, (_src+0)
    R4_V_AND_B32_E32     7,  36, (_src+1)
    R4_V_AND_B32_E32     8,  36, (_src+2)
    R4_V_AND_B32_E32     9,  36, (_src+3)
    R4_V_MAX_NUM_F32_E32 6,  R_VSRC(6), 7
    R4_V_MAX_NUM_F32_E32 8,  R_VSRC(8), 9
    R4_V_MAX_NUM_F32_E32 6,  R_VSRC(6), 8
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 6
%endmacro

GFX1250_KERNEL_DESC 256, 72, 32, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = t (0..M-1)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=y_fp8, s[6:7]=y_scale, s[8:9]=y_f32, s[10:11]=x_f32
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=w_bf16, s14=M, s15=eps
    R4_S_LOAD_B128       32, 0, 48                  ; s[32:33]=wait_ptr, s34=wait_cnt, s35=pad
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 14
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    ; Optional bar=0 atomic-flag wait (wave 0 polls, then s_barrier)
    R4_S_OR_B32          35, 32, 33
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wait_done
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 35, 1
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .wait_bar
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_S_MOV_B32_LIT     35, 0x04000000
.wait_spin:
    R4_S_MOV_B32         28, S_EXEC_LO
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_LOAD_B32_DEV 1, 2, 32, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_V_READFIRSTLANE_B32 28, 1
    R4_S_CMP_GE_U32      28, 34
    R4_S_CBRANCH_SCC1    .wait_bar
    G1250_S_SLEEP        1
    R4_S_SUB_CO_U32      35, 35, R_IMM(1)
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .wait_spin
.wait_bar:
    R4_S_BARRIER
.wait_done:

    R4_S_OR_B32          20, 8, 9                   ; s20 != 0 -> write y_f32
    R4_S_MOV_B32_LIT     26, 0xFFFF0000

    ; Advance row pointers: y_fp8 += t * 8192, y_f32 += t * 32768, x_f32 += t * 32768
    R4_S_LSHL_B32        28, 2, R_IMM(15)           ; t * 32768
    R4_S_LSHL_B32        29, 2, R_IMM(13)           ; t * 8192
    R4_S_ADD_CO_U32      4,  4,  29
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  28
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 28
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Per-thread offsets: v1 = tid * 16 (F32 B128), v3 = tid * 8 (BF16 B64), v5 = tid * 4 (FP8 B32)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 0

    ; Pass 1: Load all 8 chunks (32 floats) of x_f32[t] into v[32:63] + accumulate sum_sq in v2
    G1250_GLOBAL_LOAD_B128_DEV 32, 1, 10, 0
    G1250_GLOBAL_LOAD_B128_DEV 36, 1, 10, 4096
    G1250_GLOBAL_LOAD_B128_DEV 40, 1, 10, 8192
    G1250_GLOBAL_LOAD_B128_DEV 44, 1, 10, 12288
    G1250_GLOBAL_LOAD_B128_DEV 48, 1, 10, 16384
    G1250_GLOBAL_LOAD_B128_DEV 52, 1, 10, 20480
    G1250_GLOBAL_LOAD_B128_DEV 56, 1, 10, 24576
    G1250_GLOBAL_LOAD_B128_DEV 60, 1, 10, 28672

    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_S_WAIT_LOADCNT    0

    %assign _r 32
    %rep 32
    R4_V_FMAC_F32_E32    2, R_VSRC(_r), _r
    %assign _r _r + 1
    %endrep

    ; Wave32 sum_sq reduction
    R4_V_AND_B32_E32     6, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 7, R_IMM(5), 0
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     8, R_IMM(_xor), 6
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 8
    R4_DS_BPERMUTE_B32   9, 8, 2
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     2, R_VSRC(2), 9
    %assign _xor _xor >> 1
    %endrep

    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 6
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_sq_st
    R4_DS_STORE_B32      7, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_sq_st:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BARRIER

    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_DS_LOAD_B32       2,  10, 0
    R4_DS_LOAD_B32       6,  10, 4
    R4_DS_LOAD_B32       7,  10, 8
    R4_DS_LOAD_B32       8,  10, 12
    R4_DS_LOAD_B32       9,  10, 16
    R4_DS_LOAD_B32       11, 10, 20
    R4_DS_LOAD_B32       28, 10, 24
    R4_DS_LOAD_B32       29, 10, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     2,  R_VSRC(2),  6
    R4_V_ADD_F32_E32     7,  R_VSRC(7),  8
    R4_V_ADD_F32_E32     9,  R_VSRC(9),  11
    R4_V_ADD_F32_E32     28, R_VSRC(28), 29
    R4_V_ADD_F32_E32     2,  R_VSRC(2),  7
    R4_V_ADD_F32_E32     9,  R_VSRC(9),  28
    R4_V_ADD_F32_E32     2,  R_VSRC(2),  9

    ; Overlap all 8 w_bf16 B64 loads into v[12:27] with inv_rms!
    R4_GLOBAL_LOAD_B64   12, 3, 12, 0
    R4_GLOBAL_LOAD_B64   14, 3, 12, 2048
    R4_GLOBAL_LOAD_B64   16, 3, 12, 4096
    R4_GLOBAL_LOAD_B64   18, 3, 12, 6144
    R4_GLOBAL_LOAD_B64   20, 3, 12, 8192
    R4_GLOBAL_LOAD_B64   22, 3, 12, 10240
    R4_GLOBAL_LOAD_B64   24, 3, 12, 12288
    R4_GLOBAL_LOAD_B64   26, 3, 12, 14336

    R4_V_MOV_B32_LIT     6, 0x39000000              ; 1.0f / 8192.0f
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(6), 15
    R4_V_RSQ_F32_E32     2, R_VSRC(2)               ; v2 = inv_rms
    R4_S_MOV_B32_LIT     36, 0x7FFFFFFF
    R4_V_MOV_B32_E32     28, R_IMM(0)               ; v28 = local amax
    R4_S_WAIT_LOADCNT    0

    ; Pass 2: normalize in-register + optional y_f32 store + amax
    RMS_NORM_CHUNK 0
    RMS_NORM_CHUNK 1
    RMS_NORM_CHUNK 2
    RMS_NORM_CHUNK 3
    RMS_NORM_CHUNK 4
    RMS_NORM_CHUNK 5
    RMS_NORM_CHUNK 6
    RMS_NORM_CHUNK 7

    ; Reduce amax across 8 waves
    R4_V_AND_B32_E32     6, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 7, R_IMM(5), 0
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     8, R_IMM(_xor), 6
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 8
    R4_DS_BPERMUTE_B32   9, 8, 28
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 9
    %assign _xor _xor >> 1
    %endrep

    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 6
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_amax_st
    R4_DS_STORE_B32      7, 28, 0
    R4_S_WAIT_DSCNT      0
.skip_amax_st:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BARRIER

    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_DS_LOAD_B32       28, 10, 0
    R4_DS_LOAD_B32       6,  10, 4
    R4_DS_LOAD_B32       7,  10, 8
    R4_DS_LOAD_B32       8,  10, 12
    R4_DS_LOAD_B32       9,  10, 16
    R4_DS_LOAD_B32       11, 10, 20
    R4_DS_LOAD_B32       12, 10, 24
    R4_DS_LOAD_B32       13, 10, 28
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 6
    R4_V_MAX_NUM_F32_E32 7,  R_VSRC(7),  8
    R4_V_MAX_NUM_F32_E32 9,  R_VSRC(9),  11
    R4_V_MAX_NUM_F32_E32 12, R_VSRC(12), 13
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 7
    R4_V_MAX_NUM_F32_E32 9,  R_VSRC(9),  12
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 9
    R4_V_READFIRSTLANE_B32 36, 28

    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC0    .nz_amax
    R4_S_MOV_B32_LIT     36, 0x3F800000
    R4_S_MOV_B32         37, R_IMM(0)
    R4_S_BRANCH          .st_scale
.nz_amax:
    R4_V_MOV_B32_E32     6, 36
    R4_V_MUL_F32_LIT     7, 0x3B124925, 6           ; scale = amax / 448.0f
    R4_V_RCP_F32_E32     8, R_VSRC(7)               ; inv_scale = 1.0f / scale
    R4_V_READFIRSTLANE_B32 36, 7
    R4_V_READFIRSTLANE_B32 37, 8

.st_scale:
    ; Thread 0 stores y_scale[t]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_sc
    R4_S_LSHL_B32        29, 2, R_IMM(2)
    R4_V_MOV_B32_E32     6, 29
    R4_V_MOV_B32_E32     7, 36
    G1250_GLOBAL_STORE_B32_DEV 6, 7, 6, 0
.skip_sc:
    R4_S_MOV_B32         S_EXEC_LO, 28

    ; Pass 3: Scale & pack all 8 chunks in-register -> FP8!
    %assign _k 0
    %rep 8
    %assign _s (32 + _k * 4)
    R4_V_MUL_F32_E32     (_s+0), 37, (_s+0)
    R4_V_MUL_F32_E32     (_s+1), 37, (_s+1)
    R4_V_MUL_F32_E32     (_s+2), 37, (_s+2)
    R4_V_MUL_F32_E32     (_s+3), 37, (_s+3)
    G1250_V_CVT_PK_FP8_F32_LO 28, (_s+0), (_s+1)
    G1250_V_CVT_PK_FP8_F32_HI 28, (_s+2), (_s+3)
    G1250_GLOBAL_STORE_B32_DEV 5, 28, 4, (_k * 1024)
    %assign _k _k + 1
    %endrep

    R4_S_WAIT_STORECNT   0

    ; Optional wave completion signal at kernarg+0x40 (M * 8 waves)
    R4_S_LOAD_B64        4, 0, 64
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          6, 4, 5
    R4_S_CMP_EQ_U32      6, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_sig
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_MOV_B32_E32     0, R_IMM(0)
    R4_V_MOV_B32_E32     1, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_DEV 0, 1, 4
.no_sig:
    R4_S_ENDPGM
