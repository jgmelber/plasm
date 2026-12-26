; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; minimax_m31/kernels/k_mlp_gu_swigluoai_mxfp8.asm
; gfx1250 4-Wave/WG Fused OCP MXFP8 Gate + Up + SwiGLU-OAI
;
; Computes out[m] = swigluoai(dot(W_gate[m], x), dot(W_up[m], x)) for m=0..M-1:
;   g = min(gate, 7.0f)
;   u = clamp(up, -7.0f, 7.0f) + 1.0f
;   out[m] = g * sigmoid(1.702f * g) * u
;
; High-occupancy 4-Wave32/WG (block_x = 128, 1024 K-elements/iter):
;   - 4x higher wave occupancy for Shared Expert (M=384 -> 1536 waves)
;   - Hardware native v_cvt_pk_f32_fp8_e32 / _e64 (2x FP8->F32 per op)
;   - Reads x ONCE for both gate & up; only 6 iters for K=6144!
;   - 32-byte LDS epilogue reduction across the 4 waves (ZERO barrier in K-loop)
;
; Kernarg (56B):
;   +0x00: u64 out      (act[M])
;   +0x08: u64 W_gate   (u8[M, K])
;   +0x10: u64 S_gate   (u8[M, K/32])
;   +0x18: u64 W_up     (u8[M, K])
;   +0x20: u64 S_up     (u8[M, K/32])
;   +0x28: u64 x        (act[K])
;   +0x30: u32 M        (1536 or 384)
;   +0x34: u32 K        (6144, multiple of 1024)
; Launch: block_x = 128, grid_x = M * 128, lds_bytes = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "kernels/prefill.inc"

%macro G1250_V_CVT_PK_F32_FP8_LO 2
    dd (0x7E00DC00 | (((%1) & 0xFF) << 17) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_V_CVT_PK_F32_FP8_HI 2
    dd (0xD5EE0800 | ((%1) & 0xFF))
    dd (0x02010000 | ((256 + (%2)) & 0x1FF))
%endmacro

GFX1250_KERNEL_DESC 256, 56, 32, 28, 0, 0x80
times (256 - 64) db 0

    MM_ROW_ID
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out, s[6:7]=Wg, s[8:9]=Sg, s[10:11]=Wu
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=Su, s[14:15]=x
    R4_S_LOAD_B64        16, 0, 48                  ; s16=M, s17=K
    R4_S_WAIT_KMCNT      0
    MM_ADVANCE MM_ROW_BYTES, 4, 14

    R4_S_CMP_LT_U32      2, 16
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

    ; Advance Wg, Wu by m * K; Sg, Su by m * (K/32)
    R4_S_MUL_I32         18, 2, 17
    R4_S_ADD_CO_U32      6,  6,  18
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 18
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_LSHR_B32        19, 17, R_IMM(5)           ; K/32
    R4_S_MUL_I32         18, 2, 19
    R4_S_ADD_CO_U32      8,  8,  18
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 18
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; 4 waves/WG: tid = 0..127 -> each thread owns 8 contiguous K-elements!
    ; W offset = tid * 8 B (1024 B/iter); S offset = tid >> 2 (32 B/iter); x offset = tid * 32 B (4096 B/iter)
    R4_S_LSHR_B32        19, 17, R_IMM(10)          ; n_iters = K / 1024
    R4_S_MOV_B32         20, R_IMM(0)               ; iter = 0
    R4_S_MOV_B32_LIT     21, 1024                   ; W stride = 1024 B
    R4_S_MOV_B32_LIT     22, 32                     ; S stride = 32 B
    R4_S_MOV_B32_LIT     23, 1024*ACT_BYTES

    R4_V_MOV_B32_E32     1,  R_IMM(0)               ; v1 = acc_gate
    R4_V_MOV_B32_E32     24, R_IMM(0)               ; v24 = acc_up
    R4_V_LSHLREV_B32_E32 2,  R_IMM(3), 0            ; v2 = tid * 8 (W B64)
    R4_V_LSHLREV_B32_E32 3,  R_IMM(3+ACT_SHIFT), 0
    R4_V_LSHRREV_B32_E32 4,  R_IMM(2), 0            ; v4 = tid >> 2 (S u8: 0..31)

.k1024_lp:
    R4_GLOBAL_LOAD_B64   6,  2, 6,  0               ; v[6:7] = Wg (8x FP8)
    R4_GLOBAL_LOAD_U8    5,  4, 8,  0               ; v5 = Sg
    R4_GLOBAL_LOAD_B64   16, 2, 10, 0               ; v[16:17] = Wu (8x FP8)
    R4_GLOBAL_LOAD_U8    22, 4, 12, 0               ; v22 = Su
    ACT_LOAD4 8, 3, 14, 0               ; v[8:11] = x[0..3]
    ACT_LOAD4 12, 3, 14, 4*ACT_BYTES              ; v[12:15] = x[4..7]
    R4_S_WAIT_LOADCNT    0
    ACT_WIDEN4 8
    ACT_WIDEN4 12

    R4_V_LSHLREV_B32_E32 5,  R_IMM(23), 5           ; scale_g
    R4_V_LSHLREV_B32_E32 22, R_IMM(23), 22          ; scale_u
    R4_V_MOV_B32_E32     23, R_IMM(0)               ; bdot_g
    R4_V_MOV_B32_E32     25, R_IMM(0)               ; bdot_u

    G1250_V_CVT_PK_F32_FP8_LO 18, 6
    G1250_V_CVT_PK_F32_FP8_HI 20, 6
    R4_V_FMAC_F32_E32    23, R_VSRC(18), 8
    R4_V_FMAC_F32_E32    23, R_VSRC(19), 9
    R4_V_FMAC_F32_E32    23, R_VSRC(20), 10
    R4_V_FMAC_F32_E32    23, R_VSRC(21), 11

    G1250_V_CVT_PK_F32_FP8_LO 18, 7
    G1250_V_CVT_PK_F32_FP8_HI 20, 7
    R4_V_FMAC_F32_E32    23, R_VSRC(18), 12
    R4_V_FMAC_F32_E32    23, R_VSRC(19), 13
    R4_V_FMAC_F32_E32    23, R_VSRC(20), 14
    R4_V_FMAC_F32_E32    23, R_VSRC(21), 15

    G1250_V_CVT_PK_F32_FP8_LO 18, 16
    G1250_V_CVT_PK_F32_FP8_HI 20, 16
    R4_V_FMAC_F32_E32    25, R_VSRC(18), 8
    R4_V_FMAC_F32_E32    25, R_VSRC(19), 9
    R4_V_FMAC_F32_E32    25, R_VSRC(20), 10
    R4_V_FMAC_F32_E32    25, R_VSRC(21), 11

    G1250_V_CVT_PK_F32_FP8_LO 18, 17
    G1250_V_CVT_PK_F32_FP8_HI 20, 17
    R4_V_FMAC_F32_E32    25, R_VSRC(18), 12
    R4_V_FMAC_F32_E32    25, R_VSRC(19), 13
    R4_V_FMAC_F32_E32    25, R_VSRC(20), 14
    R4_V_FMAC_F32_E32    25, R_VSRC(21), 15

    R4_V_FMAC_F32_E32    1,  R_VSRC(23), 5
    R4_V_FMAC_F32_E32    24, R_VSRC(25), 22

    R4_S_ADD_CO_U32      6,  6,  21
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  22
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 22
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 23
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_CMP_LT_U32      20, 19
    R4_S_CBRANCH_SCC1    .k1024_lp

    ; Intra-wave Wave32 sum
    R4_WAVE32_SUM_F32    1,  18
    R4_WAVE32_SUM_F32    24, 18

    ; Lane 0 of each wave writes gate -> LDS[wave*4], up -> LDS[16 + wave*4]
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0             ; wave_id (0..3)
    R4_V_AND_B32_E32     3, R_IMM(31), 0            ; lane (0..31)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 18, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 2
    R4_DS_STORE_B32      2, 1,  0
    R4_DS_STORE_B32      2, 24, 16
    R4_S_WAIT_DSCNT      0
.skip_st:
    R4_S_MOV_B32         S_EXEC_LO, 18
    R4_S_BARRIER

    ; Thread 0 reduces 4 wave partials, applies swigluoai, and stores out[m]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 18, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_DS_LOAD_B32       1,  2, 0
    R4_DS_LOAD_B32       5,  2, 4
    R4_DS_LOAD_B32       6,  2, 8
    R4_DS_LOAD_B32       7,  2, 12
    R4_DS_LOAD_B32       24, 2, 16
    R4_DS_LOAD_B32       8,  2, 20
    R4_DS_LOAD_B32       9,  2, 24
    R4_DS_LOAD_B32       10, 2, 28
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     1,  R_VSRC(1),  5
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  7
    R4_V_ADD_F32_E32     1,  R_VSRC(1),  6          ; v1 = total gate
    R4_V_ADD_F32_E32     24, R_VSRC(24), 8
    R4_V_ADD_F32_E32     9,  R_VSRC(9),  10
    R4_V_ADD_F32_E32     24, R_VSRC(24), 9          ; v24 = total up

    R4_S_MOV_B32_LIT     24, 0x40E00000             ; +7.0f
    R4_S_MOV_B32_LIT     25, 0xC0E00000             ; -7.0f
    R4_S_MOV_B32_LIT     26, 0xC01D265F             ; -1.702 * log2(e)

    R4_V_MIN_NUM_F32_E32 1,  24, 1
    R4_V_MIN_NUM_F32_E32 24, 24, 24
    R4_V_MAX_NUM_F32_E32 24, 25, 24
    R4_V_ADD_F32_E32     24, R_F1, 24
    R4_V_MUL_F32_E32     5,  26, 1
    R4_V_EXP_F32_E32     5,  R_VSRC(5)
    R4_V_ADD_F32_E32     5,  R_F1, 5
    R4_V_RCP_F32_E32     5,  R_VSRC(5)
    R4_V_MUL_F32_E32     1,  R_VSRC(1), 5
    R4_V_MUL_F32_E32     1,  R_VSRC(1), 24

    R4_S_LSHL_B32        19, 2, R_IMM(ACT_SHIFT)
    R4_S_ADD_CO_U32      4, 4, 19
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    ACT_STORE 2, 1, 4, 0
.done:
    R4_S_ENDPGM
