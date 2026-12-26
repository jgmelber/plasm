; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1030/engines/dense/k_gemv_q4k.asm - RDNA4 (gfx1201) Q4_K Matrix-Vector Mul
;
; Computes: y[row] = sum_{j=0..K-1} W_q4k[row, j] * x[j]
; Standard GGML Q4_K super-block (256 elements, 144 bytes):
;   +0..+1   : fp16 d
;   +2..+3   : fp16 dmin
;   +4..+15  : uint8 scales[12] (8 6-bit scales + 8 6-bit mins)
;   +16..+143: uint8 qs[128]    (4 groups of 32 bytes; lo nibble=sub 2g, hi=2g+1)
; Kernarg (32 bytes):
;   +0x00 : u64 y     (float[M])
;   +0x08 : u64 W_q4k (M rows of (K/256)*144 bytes)
;   +0x10 : u64 x     (float[K])
;   +0x18 : u32 M
;   +0x1C : u32 K     (multiple of 256)
; Launch: block_x = 32, grid_x = M * 32 (1 wave32 per output row), lds_bytes = 0
; ============================================================================

bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 32, 0, 24, 0, 0x80
times (256 - 64) db 0

; Helper macro: extract 6-bit (sc, m) for sub-block j (0..7) from s20, s21, s22
; into s24 (sc) and s25 (m), using s26 as scratch.
%macro Q4K_UNPACK_SM 1
%if (%1) < 4
    %assign _sh ((%1) * 8)
    %if _sh == 0
        R4_S_AND_B32     24, 20, R_IMM(63)
        R4_S_AND_B32     25, 21, R_IMM(63)
    %else
        R4_S_LSHR_B32    24, 20, R_IMM(_sh)
        R4_S_AND_B32     24, 24, R_IMM(63)
        R4_S_LSHR_B32    25, 21, R_IMM(_sh)
        R4_S_AND_B32     25, 25, R_IMM(63)
    %endif
%else
    %assign _k ((%1) - 4)
    %assign _sh8 (_k * 8)
    %assign _sh4 (_k * 8 + 4)
    %assign _sh6 (_k * 8 + 6)
    ; sc = (scales[j+4] & 0xF) | (((scales[j-4] >> 6) & 3) << 4)
    %if _sh8 == 0
        R4_S_AND_B32     24, 22, R_IMM(15)
    %else
        R4_S_LSHR_B32    24, 22, R_IMM(_sh8)
        R4_S_AND_B32     24, 24, R_IMM(15)
    %endif
    R4_S_LSHR_B32        26, 20, R_IMM(_sh6)
    R4_S_AND_B32         26, 26, R_IMM(3)
    R4_S_LSHL_B32        26, 26, R_IMM(4)
    R4_S_OR_B32          24, 24, 26
    ; m = ((scales[j+4] >> 4) & 0xF) | (((scales[j] >> 6) & 3) << 4)
    R4_S_LSHR_B32        25, 22, R_IMM(_sh4)
    R4_S_AND_B32         25, 25, R_IMM(15)
    R4_S_LSHR_B32        26, 21, R_IMM(_sh6)
    R4_S_AND_B32         26, 26, R_IMM(3)
    R4_S_LSHL_B32        26, 26, R_IMM(4)
    R4_S_OR_B32          25, 25, 26
%endif
%endmacro

; Helper macro: process group g (0..3) of 64 elements (sub-blocks 2g and 2g+1)
; Assumes v4 = d (f32), v5 = dmin (f32), v0 = lane, v3 = lane*4, v1 = acc
%macro Q4K_GROUP 1
    %assign _g (%1)
    %assign _j0 (_g * 2)
    %assign _j1 (_g * 2 + 1)
    %assign _qoff (16 + _g * 32)
    %assign _xoff0 (_g * 256)
    %assign _xoff1 (_g * 256 + 128)

    R4_GLOBAL_LOAD_U8    6, 0, 6, _qoff             ; v6 = qs[g*32 + lane]
    R4_GLOBAL_LOAD_B32   7, 3, 8, _xoff0            ; v7 = x[g*64 + lane]
    R4_GLOBAL_LOAD_B32   8, 3, 8, _xoff1            ; v8 = x[g*64 + 32 + lane]

    ; Sub-block 2g (lo nibble)
    Q4K_UNPACK_SM _j0                               ; s24=sc0, s25=m0
    R4_V_CVT_F32_U32_E32 9, 24                      ; v9 = float(sc0)
    R4_V_CVT_F32_U32_E32 10, 25                     ; v10 = float(m0)
    R4_V_MUL_F32_E32     9, R_VSRC(4), 9            ; v9 = d * sc0
    R4_V_MUL_F32_E32     10, R_VSRC(5), 10          ; v10 = dmin * m0

    ; Sub-block 2g+1 (hi nibble)
    Q4K_UNPACK_SM _j1                               ; s24=sc1, s25=m1
    R4_V_CVT_F32_U32_E32 11, 24                     ; v11 = float(sc1)
    R4_V_CVT_F32_U32_E32 12, 25                     ; v12 = float(m1)
    R4_V_MUL_F32_E32     11, R_VSRC(4), 11          ; v11 = d * sc1
    R4_V_MUL_F32_E32     12, R_VSRC(5), 12          ; v12 = dmin * m1

    R4_S_WAIT_LOADCNT    0

    ; Dequantize lo nibble: w0 = (d*sc0)*q_lo - dmin*m0
    R4_V_AND_B32_E32     13, R_IMM(15), 6
    R4_V_CVT_F32_U32_E32 13, R_VSRC(13)
    R4_V_MUL_F32_E32     13, R_VSRC(9), 13
    R4_V_SUB_F32_E32     13, R_VSRC(13), 10
    R4_V_FMAC_F32_E32    1, R_VSRC(13), 7           ; acc += w0 * x0

    ; Dequantize hi nibble: w1 = (d*sc1)*q_hi - dmin*m1
    R4_V_LSHRREV_B32_E32 14, R_IMM(4), 6
    R4_V_CVT_F32_U32_E32 14, R_VSRC(14)
    R4_V_MUL_F32_E32     14, R_VSRC(11), 14
    R4_V_SUB_F32_E32     14, R_VSRC(14), 12
    R4_V_FMAC_F32_E32    1, R_VSRC(14), 8           ; acc += w1 * x1
%endmacro

; Entry: s[0:1] = kernarg_ptr, ttmp9 = row (tgid_x), v0 = lane (0..31)
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = workgroup_id_x
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W_q4k, s[8:9]=x, s10=M, s11=K
    R4_S_WAIT_KMCNT      0

    ; n_sblks = K >> 8; row_bytes = n_sblks * 144
    R4_S_LSHR_B32        12, 11, R_IMM(8)           ; s12 = n_sblks
    R4_S_MOV_B32_LIT     16, 144                    ; s16 = 144 bytes per super-block
    R4_S_MOV_B32_LIT     17, 1024                   ; s17 = 256 * 4 bytes per super-block of x
    R4_S_MUL_I32         13, 12, 16                 ; s13 = row_bytes
    R4_S_MUL_I32         14, 2, 13                  ; s14 = row * row_bytes
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MOV_B32         15, R_IMM(0)               ; s15 = sb = 0
    R4_V_MOV_B32_E32     1, R_IMM(0)                ; v1 = acc = 0.0f
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0             ; v3 = lane * 4

.sb_loop:
    ; Load d, dmin (fp16) and scales[0..11] (96 bits)
    R4_GLOBAL_LOAD_U16   4, 2, 6, 0                 ; v4 = d (fp16)
    R4_GLOBAL_LOAD_U16   5, 2, 6, 2                 ; v5 = dmin (fp16)
    R4_S_LOAD_B96        20, 6, 4                   ; s[20:22] = scales[0..11]
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_KMCNT      0

    R4_V_CVT_F32_F16_E32 4, R_VSRC(4)               ; v4 = float(d)
    R4_V_CVT_F32_F16_E32 5, R_VSRC(5)               ; v5 = float(dmin)

    Q4K_GROUP 0
    Q4K_GROUP 1
    Q4K_GROUP 2
    Q4K_GROUP 3

    ; Advance W_ptr += 144, x_ptr += 1024
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC1    .sb_loop

    ; Wave32 butterfly reduction via ds_bpermute_b32
%assign _stride 16
%rep 5
    R4_V_XOR_B32_E32     7, R_IMM(_stride), 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 1
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 8
%assign _stride (_stride >> 1)
%endrep

    ; Lane 0 stores y[row] = v1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        18, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 18
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  2, 1, 4, 0
    R4_S_ENDPGM
