; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_gemv_fp8.asm - gfx1250-strict High-BW Block FP8 GEMV
;
; Computes y_f32[n] = dot(dequant_fp8(W[n,:], S[n/128, k/128]), x_f32[:])
; Optimizations:
;   - Uses native gfx1250 V_CVT_PK_F32_FP8 (1 cycle per 2 OCP E4M3FN bytes,
;     ZERO LDS, ZERO LUT bank conflicts!)
;   - 4 output rows per Wave32 (n0 = tgid_x * 4 .. n0+3): all 4 rows share the
;     EXACT same scale row (n0 / 128) and reuse x_f32!
;   - Main loop (512 K/iter): 4 x GLOBAL_LOAD_B128 (16 FP8/lane) + 1 x scale
;     load (each lane's 16 elements lie in 1 exact 128-element scale block
;     blk + (lane >> 3)!) + 2 sub-chunks of 2 x GLOBAL_LOAD_B128 for x!
;   - Tail loop (128 K/iter): handles any remaining K multiple of 128 (e.g. K=256).
;
; Kernarg (48B, identical ABI — fp8_lut unused):
;   +0x00: u64 y_out    (f32[N])
;   +0x08: u64 x_in     (f32[K])
;   +0x10: u64 W_fp8    (u8[N, K])
;   +0x18: u64 S_f32    (f32[N/128, K/128])
;   +0x20: u64 fp8_lut  (unused)
;   +0x28: u32 N        (multiple of 4)
;   +0x2C: u32 K        (multiple of 128)
; Launch: block_x = 32, grid_x = (N / 4) * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; Native gfx1250 OCP E4M3FN packed convert:
;   v_cvt_pk_f32_fp8_e32 v[vdst:vdst+1], vsrc       (bytes [1:0])
;   v_cvt_pk_f32_fp8_e64 v[vdst:vdst+1], vsrc op_sel:[1,0] (bytes [3:2])
%macro G1250_CVT_PK_F32_FP8_LO 2
    dd (0x7E00DD00 | (((%1) & 0xFF) << 17) | ((%2) & 0xFF))
%endmacro

%macro G1250_CVT_PK_F32_FP8_HI 2
    dd (0xD5EE0800 | ((%1) & 0xFF))
    dd (0x02010100 | ((%2) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 48, 0, 44, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=y, s[6:7]=x, s[8:9]=W, s[10:11]=S
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=lut(unused), s14=N, s15=K
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        2, 2, R_IMM(2)             ; s2 = n0 = tgid * 4
    R4_S_CMP_LT_U32      2, 14
    R4_S_CBRANCH_SCC1    .ok
    R4_S_ENDPGM
.ok:
    ; W0 = W + n0 * K (max 16384 * 4096 = 64 MB < 4 GB)
    R4_S_MUL_I32         16, 2, 15
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    ; W1..W3 = W0 + {1,2,3}*K
    R4_S_ADD_CO_U32      18, 8,  15                 ; s[18:19] = W1
    R4_S_ADD_CO_CI_U32   19, 9,  R_IMM(0)
    R4_S_ADD_CO_U32      20, 18, 15                 ; s[20:21] = W2
    R4_S_ADD_CO_CI_U32   21, 19, R_IMM(0)
    R4_S_ADD_CO_U32      22, 20, 15                 ; s[22:23] = W3
    R4_S_ADD_CO_CI_U32   23, 21, R_IMM(0)

    ; S += (n0 / 128) * (K / 128) * 4 (all 4 rows share same scale row!)
    R4_S_LSHR_B32        17, 15, R_IMM(7)           ; s17 = K / 128 (total scale blocks)
    R4_S_LSHR_B32        16, 2,  R_IMM(7)           ; n0 / 128
    R4_S_MUL_I32         16, 16, 17
    R4_S_LSHL_B32        16, 16, R_IMM(2)
    R4_S_ADD_CO_U32      10, 10, 16
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_V_MOV_B32_E32     4, R_IMM(0)                ; acc0
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; acc1
    R4_V_MOV_B32_E32     6, R_IMM(0)                ; acc2
    R4_V_MOV_B32_E32     7, R_IMM(0)                ; acc3

    ; --- Main 512-K loop: n_512 = K >> 9 ---
    R4_S_LSHR_B32        24, 15, R_IMM(9)           ; s24 = K / 512
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .tail_check

    R4_S_MOV_B32         25, R_IMM(0)               ; iter = 0
    R4_S_MOV_B32_LIT     26, 512                    ; W stride = 512 B
    R4_S_MOV_B32_LIT     27, 2048                   ; x stride = 512 * 4 B

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = lane * 16 (16 FP8 B)
    R4_V_LSHLREV_B32_E32 2, R_IMM(6), 0             ; v2 = lane * 64 (16 F32 B)
    R4_V_LSHRREV_B32_E32 3, R_IMM(3), 0             ; lane >> 3 (0..3)
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 3             ; v3 = (lane >> 3) * 4 (scale byte off)

.k512_lp:
    ; Issue 4 x W B128 + 1 x scale B32 + first 2 x x B128 in parallel!
    R4_GLOBAL_LOAD_B128  16, 1, 8,  0               ; W0 (16 FP8 = 4 dwords)
    R4_GLOBAL_LOAD_B128  20, 1, 18, 0               ; W1
    R4_GLOBAL_LOAD_B128  24, 1, 20, 0               ; W2
    R4_GLOBAL_LOAD_B128  28, 1, 22, 0               ; W3
    R4_GLOBAL_LOAD_B32   32, 3, 10, 0               ; v32 = block scale F32
    R4_GLOBAL_LOAD_B128  8,  2, 6,  0               ; x[0..3]
    R4_GLOBAL_LOAD_B128  12, 2, 6,  16              ; x[4..7]
    R4_S_WAIT_LOADCNT    0

    R4_V_MOV_B32_E32     36, R_IMM(0)               ; bdot0
    R4_V_MOV_B32_E32     37, R_IMM(0)               ; bdot1
    R4_V_MOV_B32_E32     38, R_IMM(0)               ; bdot2
    R4_V_MOV_B32_E32     39, R_IMM(0)               ; bdot3

    ; Macro: dot 2 packed FP8 dwords (8 elements) at v[wreg..wreg+1] with x in v[8..15] into v[bdot]
    %macro DOT_8FP8 2
        G1250_CVT_PK_F32_FP8_LO 34, (%2)
        R4_V_FMAC_F32_E32    %1, R_VSRC(34), 8
        R4_V_FMAC_F32_E32    %1, R_VSRC(35), 9
        G1250_CVT_PK_F32_FP8_HI 34, (%2)
        R4_V_FMAC_F32_E32    %1, R_VSRC(34), 10
        R4_V_FMAC_F32_E32    %1, R_VSRC(35), 11
        G1250_CVT_PK_F32_FP8_LO 34, (%2 + 1)
        R4_V_FMAC_F32_E32    %1, R_VSRC(34), 12
        R4_V_FMAC_F32_E32    %1, R_VSRC(35), 13
        G1250_CVT_PK_F32_FP8_HI 34, (%2 + 1)
        R4_V_FMAC_F32_E32    %1, R_VSRC(34), 14
        R4_V_FMAC_F32_E32    %1, R_VSRC(35), 15
    %endmacro

    ; Sub-chunk 0: elements 0..7
    DOT_8FP8             36, 16
    DOT_8FP8             37, 20
    DOT_8FP8             38, 24
    DOT_8FP8             39, 28

    ; Load x[8..15] for sub-chunk 1
    R4_GLOBAL_LOAD_B128  8,  2, 6,  32              ; x[8..11]
    R4_GLOBAL_LOAD_B128  12, 2, 6,  48              ; x[12..15]
    R4_S_WAIT_LOADCNT    0

    ; Sub-chunk 1: elements 8..15
    DOT_8FP8             36, 18
    DOT_8FP8             37, 22
    DOT_8FP8             38, 26
    DOT_8FP8             39, 30

    ; Apply block scale to all 4 rows
    R4_V_FMAC_F32_E32    4, R_VSRC(36), 32
    R4_V_FMAC_F32_E32    5, R_VSRC(37), 32
    R4_V_FMAC_F32_E32    6, R_VSRC(38), 32
    R4_V_FMAC_F32_E32    7, R_VSRC(39), 32

    ; Advance pointers
    R4_S_ADD_CO_U32      6,  6,  27
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  26
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 26
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, 26
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 26
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, R_IMM(16)          ; 4 scales * 4 B
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_ADD_CO_U32      25, 25, R_IMM(1)
    R4_S_CMP_LT_U32      25, 24
    R4_S_CBRANCH_SCC1    .k512_lp

.tail_check:
    ; Remaining 128-element blocks: (K >> 7) & 3
    R4_S_AND_B32         24, 17, R_IMM(3)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .reduce

    R4_S_MOV_B32         25, R_IMM(0)
    R4_S_MOV_B32_LIT     26, 128
    R4_S_MOV_B32_LIT     27, 512
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; lane * 4 (4 FP8 B)
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0             ; lane * 16 (4 F32 B)

.k128_lp:
    R4_S_LOAD_B32        28, 10, 0                  ; s28 = scale F32
    R4_GLOBAL_LOAD_B32   16, 1, 8,  0
    R4_GLOBAL_LOAD_B32   17, 1, 18, 0
    R4_GLOBAL_LOAD_B32   18, 1, 20, 0
    R4_GLOBAL_LOAD_B32   19, 1, 22, 0
    R4_GLOBAL_LOAD_B128  8,  2, 6,  0
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0

    %macro DOT_4FP8_SC 3
        R4_V_MOV_B32_E32     36, R_IMM(0)
        G1250_CVT_PK_F32_FP8_LO 34, %2
        R4_V_FMAC_F32_E32    36, R_VSRC(34), 8
        R4_V_FMAC_F32_E32    36, R_VSRC(35), 9
        G1250_CVT_PK_F32_FP8_HI 34, %2
        R4_V_FMAC_F32_E32    36, R_VSRC(34), 10
        R4_V_FMAC_F32_E32    36, R_VSRC(35), 11
        R4_V_FMAC_F32_E32    %1, %3, 36
    %endmacro

    DOT_4FP8_SC          4, 16, 28
    DOT_4FP8_SC          5, 17, 28
    DOT_4FP8_SC          6, 18, 28
    DOT_4FP8_SC          7, 19, 28

    R4_S_ADD_CO_U32      6,  6,  27
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  26
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 26
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, 26
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 26
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      25, 25, R_IMM(1)
    R4_S_CMP_LT_U32      25, 24
    R4_S_CBRANCH_SCC1    .k128_lp

.reduce:
    R4_WAVE32_SUM_F32    4, 34
    R4_WAVE32_SUM_F32    5, 34
    R4_WAVE32_SUM_F32    6, 34
    R4_WAVE32_SUM_F32    7, 34

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_LSHL_B32        16, 2, R_IMM(2)
    R4_V_MOV_B32_E32     1, 16
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    R4_GLOBAL_STORE_B32  1, 6, 4, 8
    R4_GLOBAL_STORE_B32  1, 7, 4, 12
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
