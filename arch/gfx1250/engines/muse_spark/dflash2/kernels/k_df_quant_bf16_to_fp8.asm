; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/dflash2/kernels/k_df_quant_bf16_to_fp8.asm
; GFX1250 Per-Row BF16 -> OCP FP8 E4M3 Weight Quantizer (Hardware v_cvt_pk_fp8_f32)
;
; For each row n in [0 .. N-1]:
; amax = max_{k=0..K-1} |B_bf16[n, k]|
; scale[n] = (amax == 0) ? 1.0f : (amax / 440.0f)
; inv_scale = (amax == 0) ? 0.0f : (440.0f / amax)
; B_fp8[n, k] = fp8_e4m3(B_bf16[n, k] * inv_scale)
;
; Kernarg (32B):
; +0x00: u64 out_fp8 (u8[N, K])
; +0x08: u64 out_scale (f32[N])
; +0x10: u64 in_bf16 (bf16[N, K])
; +0x18: u32 N
; +0x1C: u32 K (multiple of 128)
;
; Launch: block_x = 32 (1 Wave32/row), grid_x = N * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; v_cvt_pk_fp8_f32 vdst, vsrc0, vsrc1 (verified via llvm-mc --mcpu=gfx1250-strict)
%macro G1250_V_CVT_PK_FP8_F32_LO 3 ; vdst, vsrc0, vsrc1
    dd (0xD7690000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_HI 3 ; vdst, vsrc0, vsrc1 (op_sel:[0,0,1])
    dd (0xD7694000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

GFX1250_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row n (0..N-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_fp8, s[6:7]=out_scale, s[8:9]=in_bf16, s10=N, s11=K
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

    ; Compute row base pointers:
    ; out_fp8 += n * K (u8, max ~413 MiB < 4 GiB)
    ; in_bf16 += n * K * 2 (bf16, max ~828 MiB < 4 GiB)
    R4_S_MUL_I32         12, 2, 11                  ; s12 = n * K
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_LSHL_B32        13, 12, R_IMM(1)           ; s13 = n * K * 2
    R4_S_ADD_CO_U32      8, 8, 13
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Constants
    R4_S_MOV_B32_LIT     15, 0xFFFF0000             ; BF16 hi mask
    R4_S_MOV_B32_LIT     16, 0x7FFFFFFF             ; F32 abs mask
    R4_S_LSHR_B32        17, 11, R_IMM(7)           ; s17 = n_iters = K / 128

    ; Pass 1: find row amax across K (32 lanes x 4 BF16s = 128 elems/iter)
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0             ; v1 = lane * 8 (BF16 byte off)
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = local amax = 0.0f
    R4_S_MOV_B32         18, 8                      ; cur in_bf16 lo
    R4_S_MOV_B32         19, 9                      ; cur in_bf16 hi
    R4_S_MOV_B32         20, 17                     ; rem = n_iters
    R4_S_MOV_B32_LIT     21, 256                    ; 128 BF16s = 256 bytes/iter

.p1_lp:
    R4_GLOBAL_LOAD_B64   4, 1, 18, 0                ; v[4:5] = 4 BF16s
    R4_S_ADD_CO_U32      18, 18, 21
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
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

    R4_S_SUB_CO_U32      20, 20, R_IMM(1)
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    .p1_lp

    ; Wave32 max reduction across 32 lanes (5-step XOR ds_bpermute)
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     10, R_IMM(_xor), 0
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 10
    R4_DS_BPERMUTE_B32   11, 10, 2
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 2, R_VSRC(2), 11
    %assign _xor _xor >> 1
    %endrep

    R4_V_READFIRSTLANE_B32 22, 2                    ; s22 = amax (f32)

    ; Compute scale = amax / 440.0f, inv_scale = 440.0f / amax (or scale=1.0, inv=0.0 if amax==0)
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC0    .nonzero_amax
    R4_S_MOV_B32_LIT     23, 0x3F800000             ; scale = 1.0f
    R4_S_MOV_B32         24, R_IMM(0)               ; inv_scale = 0.0f
    R4_S_BRANCH          .store_scale
.nonzero_amax:
    R4_V_MOV_B32_E32     3, 22                      ; v3 = amax
    R4_V_MUL_F32_LIT     4, 0x3B124925, 3           ; v4 = amax * (1.0f / 448.0f) = scale
    R4_V_RCP_F32_E32     5, R_VSRC(4)               ; v5 = inv_scale = 1.0f / scale
    R4_V_READFIRSTLANE_B32 23, 4                    ; s23 = scale
    R4_V_READFIRSTLANE_B32 24, 5                    ; s24 = inv_scale

.store_scale:
    ; Lane 0 stores out_scale[n]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_sc_st
    R4_S_LSHL_B32        12, 2, R_IMM(2)            ; n * 4
    R4_V_MOV_B32_E32     10, 12
    R4_V_MOV_B32_E32     11, 23
    R4_GLOBAL_STORE_B32  10, 11, 6, 0
.skip_sc_st:
    R4_S_MOV_B32         S_EXEC_LO, 25

    ; Pass 2: quantize 4 BF16s -> 4 FP8s (1 dword) per lane per iter
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0             ; v2 = lane * 4 (FP8 byte off)
    R4_S_MOV_B32         18, 8                      ; in_bf16 lo
    R4_S_MOV_B32         19, 9                      ; in_bf16 hi
    R4_S_MOV_B32         20, 17                     ; rem = n_iters
    R4_S_MOV_B32_LIT     25, 128                    ; 128 FP8 bytes/iter

.p2_lp:
    R4_GLOBAL_LOAD_B64   4, 1, 18, 0
    R4_S_ADD_CO_U32      18, 18, 21                 ; in_bf16 += 256
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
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

    R4_GLOBAL_STORE_B32  2, 10, 4, 0
    R4_S_ADD_CO_U32      4, 4, 25                   ; out_fp8 += 128
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_SUB_CO_U32      20, 20, R_IMM(1)
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    .p2_lp

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
