; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/muse_glimmer/kernels/k_df_bf16_mm_i8.asm
; Pure-NASM RDNA4 (gfx1201) 2-Wave Hardware INT8-WMMA BF16 x F32 GEMM
; for DFlash-2 conv_proj (M=1664, K=6656) & selector_hidden (M=256, K=6656)
;
; Shape-optimized BN=32, BM=32, BK=64 INT8 WMMA design:
;   - Exact 32B kernarg ABI of k_df_bf16_mm.asm
;   - M in {256, 1664} -> exact multiples of 32 (8, 52 WGs at B<=32, 0% padding);
;     K = 6656 -> exact multiple of 64 (104 blocks, 0% padding).
;   - At DF_B=24, single BM=32 tile reads W_bf16 once (see PR #172),
;     runs half the K-iterations/barriers/folds (BK=64 vs BK=32), quantizes via
;     v_dual_fmaak_f32 + v_cvt_pk_u8_f32 + xor 0x80 (3.4x faster), and loads W_bf16
;     directly into RDNA4 WMMA B-fragment layout (0 W bpermutes).
;
; Kernarg (32B):
;   +0x00: u64 y        (float[B, M])
;   +0x08: u64 W_bf16   (bf16[M, 6656], stride 13312 B)
;   +0x10: u64 x_f32    (float[B, 6656], stride 26624 B)
;   +0x18: u32 M        (multiple of 32: 256, 1664)
;   +0x1C: u32 B        (1..64)
; Launch: block_x = 64, grid_x = (M / 32) * ceil(B / 32) * 64, lds_bytes = 2304
; VGPRs: 96 (v0..v95)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%macro R4_V_WMMA_I32_16X16X16_I8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_MAX_NUM_F32_DPP 4
    dd (0x2C0000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_STORE_B128 3
    dd (0xDB7C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B64 3
    dd (0xD9D80000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B128 3
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_V_MIN_U32_E32 3
    dd ((0x13 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_DUAL_MUL_F32 6
    dd (0xC8C60000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_FMAC_F32 6
    dd (0xC8000000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_FMAAK_F32 7
    dd (0xC8420000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
    dd (%7)
%endmacro

%macro R4_V_DUAL_MAX_NUM_F32 6
    dd (0xCA940000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_CVT_PK_U8_F32 4
    dd (0xD6260000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | ((R_IMM(%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; Fast 7-instruction symmetric INT8 pack of 4 consecutive floats (f0..f3, f0 even)
; using inv_e (even VGPR), inv_o (odd VGPR), and s25 = 0x80808080.
; Modifies f0..f3 in place, writes packed i8x4 to dst.
%macro Q4_FAST 4                        ; dst, f0(even), inv_e(even), inv_o(odd)
    R4_V_DUAL_FMAAK_F32  (%2),     R_VSRC(%3), (%2),     (%2 + 1), R_VSRC(%4), (%2 + 1), 0x43008000
    R4_V_DUAL_FMAAK_F32  (%2 + 2), R_VSRC(%3), (%2 + 2), (%2 + 3), R_VSRC(%4), (%2 + 3), 0x43008000
    R4_V_CVT_PK_U8_F32   %1, R_VSRC(%2),     0, R_IMM(0)
    R4_V_CVT_PK_U8_F32   %1, R_VSRC(%2 + 1), 1, R_VSRC(%1)
    R4_V_CVT_PK_U8_F32   %1, R_VSRC(%2 + 2), 2, R_VSRC(%1)
    R4_V_CVT_PK_U8_F32   %1, R_VSRC(%2 + 3), 3, R_VSRC(%1)
    R4_V_XOR_B32_E32     %1, 25, %1
%endmacro

RDNA4_KERNEL_DESC 256, 32, 2304, 96, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = bt * n_nb + nb
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x, s10=M, s11=B
    R4_S_WAIT_KMCNT      0

    ; tgid = bt * (M/32) + nb -> bt (s12, 0..1), nb (s13)
    R4_S_LSHR_B32        14, 10, R_IMM(5)           ; n_nb = M / 32
    R4_S_MOV_B32         12, R_IMM(0)
.div_lp:
    R4_S_CMP_LT_U32      2, 14
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      2, 2, 14
    R4_S_ADD_CO_U32      12, 12, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:
    R4_S_MOV_B32         13, 2                      ; s13 = nb

    ; b_base = bt * 32 -> s12; b_cnt = min(32, B - b_base) -> s15
    R4_S_LSHL_B32        12, 12, R_IMM(5)
    R4_S_SUB_CO_U32      15, 11, 12
    R4_S_CMP_LT_U32      15, R_IMM(32)
    R4_S_CBRANCH_SCC1    .bcnt_ok
    R4_S_MOV_B32         15, R_IMM(32)
.bcnt_ok:

    ; wave (s16) = tid >> 5 (0 or 1); n_wave (s17) = nb * 32 + wave * 16
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 16, 2                    ; s16 = wave (0 or 1)
    R4_S_LSHL_B32        17, 13, R_IMM(5)
    R4_S_LSHL_B32        18, 16, R_IMM(4)
    R4_S_ADD_CO_U32      17, 17, 18                 ; s17 = n_wave

    ; Advance W += n_wave * 13312
    R4_S_MOV_B32_LIT     18, 13312
    R4_S_MUL_I32         19, 17, 18
    R4_S_ADD_CO_U32      6, 6, 19
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Advance X += b_base * 26624
    R4_S_MOV_B32_LIT     19, 26624
    R4_S_MUL_I32         20, 12, 19
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Advance y += b_base * (M * 4) + n_wave * 4
    R4_S_LSHL_B32        21, 10, R_IMM(2)           ; s21 = y_stride = M * 4
    R4_S_MUL_I32         20, 12, 21
    R4_S_LSHL_B32        22, 17, R_IMM(2)
    R4_S_ADD_CO_U32      20, 20, 22
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Constants
    R4_S_MOV_B32_LIT     24, 0xFFFF0000             ; hi16 bf16 mask
    R4_S_MOV_B32_LIT     25, 0x80808080             ; u8 -> signed i8 flip
    R4_S_MOV_B32_LIT     26, 0x42FE0000             ; +127.0f
    R4_S_MOV_B32_LIT     28, 0x7FFFFFFF             ; abs mask
    R4_S_MOV_B32_LIT     30, 128                    ; W stride per BK=64 (64 bf16 = 128 B)
    R4_S_MOV_B32_LIT     31, 256                    ; X stride per BK=64 (64 f32 = 256 B)

    ; Per-lane W addressing:
    ;   v2 = col = lane & 15; v3 = half = lane >> 4 (0 or 1)
    ;   half=0 loads k=[0..7],[16..23],[32..39],[48..55] (+0,+32,+64,+96)
    ;   half=1 loads k=[8..15],[24..31],[40..47],[56..63] (+16,+48,+80,+112)
    ;   -> lands directly in RDNA4 WMMA B0..B3 layout without bpermutes.
    R4_V_AND_B32_E32     2, R_IMM(15), 1
    R4_V_LSHRREV_B32_E32 3, R_IMM(4), 1
    R4_V_MUL_LO_U32      4, 18, R_VSRC(2)
    R4_V_LSHLREV_B32_E32 5, R_IMM(4), 3             ; half * 16
    R4_V_ADD_NC_U32_E32  4, R_VSRC(4), 5            ; v4 = W_bf16 offset

    ; Cooperative X_f32 loader (64 threads = 32 rows x 2 threads/row, 32 floats = 8x b128/thread):
    ;   x_row = tid >> 1 (0..31, clamped to b_cnt - 1); x_half = tid & 1 (0 -> k=0..31, 1 -> k=32..63)
    R4_V_LSHRREV_B32_E32 5, R_IMM(1), 0             ; x_row (0..31)
    R4_V_AND_B32_E32     24, R_IMM(1), 0            ; v24 = x_half (0 or 1)
    R4_S_SUB_CO_U32      22, 15, R_IMM(1)           ; b_cnt - 1
    R4_V_MIN_U32_E32     6, 22, 5                   ; clamped x_row
    R4_V_MUL_LO_U32      6, 19, R_VSRC(6)           ; clamped_row * 26624
    R4_V_LSHLREV_B32_E32 7, R_IMM(7), 24            ; x_half * 128
    R4_V_ADD_NC_U32_E32  5, R_VSRC(6), 7            ; v5 = X_f32 global offset

    ; LDS map (2,304 B):
    ;   0    .. 2047 : X_i8[32 rows, 64 B] (v6 = x_row * 64 + x_half * 32)
    ;   2048 .. 2175 : d_x[32] (f32, 128 B; v7 = 2048 + x_row * 4)
    R4_V_LSHRREV_B32_E32 6, R_IMM(1), 0             ; x_row
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 6             ; x_row * 4
    R4_V_MOV_B32_LIT     25, 2048
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 25           ; v7 = LDS d_x store addr
    R4_V_LSHLREV_B32_E32 6, R_IMM(6), 6             ; x_row * 64
    R4_V_LSHLREV_B32_E32 25, R_IMM(5), 24           ; x_half * 32
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 25           ; v6 = LDS X_i8 store addr

    ; WMMA A read addr: v25 = col * 64 + half * 8 (t0..15: +0,+16,+32,+48; t16..31: +1024..)
    R4_V_LSHLREV_B32_E32 25, R_IMM(6), 2
    R4_V_LSHLREV_B32_E32 26, R_IMM(3), 3
    R4_V_ADD_NC_U32_E32  25, R_VSRC(25), 26

    ; d_x broadcast read addr: v26 = 2048 + half * 32 (t0..15: +0,+16; t16..31: +64,+80)
    R4_V_LSHLREV_B32_E32 26, R_IMM(5), 3
    R4_V_MOV_B32_LIT     27, 2048
    R4_V_ADD_NC_U32_E32  26, R_VSRC(26), 27

    ; v27 = (lane ^ 16) * 4 (for amax_w bpermute across half=0 and half=1)
    R4_V_XOR_B32_E32     27, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 27, R_IMM(2), 27

    ; Zero 16 FP32 accumulators v[8:23] (v[8:15] = tokens 0..15, v[16:23] = tokens 16..31)
%assign _r 8
%rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         23, R_IMM(0)               ; blk = 0 .. 103
    R4_S_MOV_B32_LIT     29, 104                    ; 6656 / 64

.k_loop:
    ; 1. Issue X_f32 (8x b128 -> v[64:95]) and W_bf16 (4x b128 -> v[36:51])
    R4_GLOBAL_LOAD_B128  64, 5, 8, 0
    R4_GLOBAL_LOAD_B128  68, 5, 8, 16
    R4_GLOBAL_LOAD_B128  72, 5, 8, 32
    R4_GLOBAL_LOAD_B128  76, 5, 8, 48
    R4_GLOBAL_LOAD_B128  80, 5, 8, 64
    R4_GLOBAL_LOAD_B128  84, 5, 8, 80
    R4_GLOBAL_LOAD_B128  88, 5, 8, 96
    R4_GLOBAL_LOAD_B128  92, 5, 8, 112

    R4_GLOBAL_LOAD_B128  36, 4, 6, 0
    R4_GLOBAL_LOAD_B128  40, 4, 6, 32
    R4_GLOBAL_LOAD_B128  44, 4, 6, 64
    R4_GLOBAL_LOAD_B128  48, 4, 6, 96

    R4_S_ADD_CO_U32      6, 6, 30                   ; W += 128 B
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 31                   ; X += 256 B
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; 2. Wait for X_f32 (4 W loads stay in flight) -> quantize X_f32[32, 64] -> LDS
    R4_S_WAIT_LOADCNT    4
    R4_V_AND_B32_E32     52, 28, 64
    R4_V_AND_B32_E32     53, 28, 65
%assign _k 1
%rep 15
    R4_V_AND_B32_E32     54, 28, (64 + _k * 2)
    R4_V_AND_B32_E32     55, 28, (65 + _k * 2)
    R4_V_DUAL_MAX_NUM_F32 52, R_VSRC(52), 54, 53, R_VSRC(53), 55
%assign _k (_k + 1)
%endrep
    R4_V_MAX_NUM_F32_E32 52, R_VSRC(52), 53
    R4_V_MAX_NUM_F32_DPP 52, 52, 52, 0x00B1         ; xor 1 across x_half=0,1 -> amax_x[x_row]

    R4_V_MUL_F32_LIT     60, 0x3C010204, 52         ; d_x = amax_x / 127.0f
    R4_V_RCP_F32_E32     62, R_VSRC(52)
    R4_V_MUL_F32_E32     62, 26, 62
    R4_V_CMP_LT_F32_E32  R_IMM(0), 52
    R4_V_CNDMASK_B32_E32 62, R_IMM(0), 62           ; inv_dx (even)
    R4_V_MOV_B32_E32     63, R_VSRC(62)             ; inv_dx (odd)

%assign _q 0
%rep 8
    Q4_FAST              (52 + _q), (64 + _q * 4), 62, 63
%assign _q (_q + 1)
%endrep
    R4_DS_STORE_B128     6, 52, 0
    R4_DS_STORE_B128     6, 56, 16

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 24               ; x_half == 0?
    R4_S_AND_SAVEEXEC_B32 22, S_VCC_LO
    R4_DS_STORE_B32      7, 60, 0                   ; d_x -> LDS
    R4_S_MOV_B32         S_EXEC_LO, 22

    ; 3. Wait for W_bf16 (v[36:51]) -> quantize directly to WMMA B0..B3 in v[28:35]
    R4_S_WAIT_LOADCNT    0
    R4_V_MOV_B32_E32     52, R_IMM(0)
    R4_V_MOV_B32_E32     53, R_IMM(0)
%assign _w 0
%rep 16
    R4_V_LSHLREV_B32_E32 54, R_IMM(16), (36 + _w)
    R4_V_AND_B32_E32     55, 24, (36 + _w)
    R4_V_AND_B32_E32     54, 28, 54
    R4_V_AND_B32_E32     55, 28, 55
    R4_V_DUAL_MAX_NUM_F32 52, R_VSRC(52), 54, 53, R_VSRC(53), 55
%assign _w (_w + 1)
%endrep
    R4_V_MAX_NUM_F32_E32 52, R_VSRC(52), 53
    R4_DS_BPERMUTE_B32   53, 27, 52
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 52, R_VSRC(52), 53         ; amax_w[col]

    R4_V_MUL_F32_LIT     60, 0x3C010204, 52         ; v60 = d_w (even)
    R4_V_MOV_B32_E32     61, R_VSRC(60)             ; v61 = d_w (odd)
    R4_V_RCP_F32_E32     62, R_VSRC(52)
    R4_V_MUL_F32_E32     62, 26, 62
    R4_V_CMP_LT_F32_E32  R_IMM(0), 52
    R4_V_CNDMASK_B32_E32 62, R_IMM(0), 62           ; v62 = inv_dw (even)
    R4_V_MOV_B32_E32     63, R_VSRC(62)             ; v63 = inv_dw (odd)

%assign _q 0
%rep 8
    R4_V_LSHLREV_B32_E32 64, R_IMM(16), (36 + _q * 2 + 0)
    R4_V_AND_B32_E32     65, 24, (36 + _q * 2 + 0)
    R4_V_LSHLREV_B32_E32 66, R_IMM(16), (36 + _q * 2 + 1)
    R4_V_AND_B32_E32     67, 24, (36 + _q * 2 + 1)
    Q4_FAST              (28 + _q), 64, 62, 63
%assign _q (_q + 1)
%endrep

    R4_S_BARRIER                                    ; ensure X_i8 + d_x visible in LDS

    ; 4. Tokens 0..15: 4x INT8 WMMA + VOPD scale fold
    R4_DS_LOAD_B64       36, 25, 0
    R4_DS_LOAD_B64       38, 25, 16
    R4_DS_LOAD_B64       40, 25, 32
    R4_DS_LOAD_B64       42, 25, 48
    R4_DS_LOAD_B128      44, 26, 0
    R4_DS_LOAD_B128      48, 26, 16
    R4_S_WAIT_DSCNT      5
    R4_V_WMMA_I32_16X16X16_I8 52, R_VSRC(36), R_VSRC(28), R_IMM(0)
    R4_S_WAIT_DSCNT      4
    R4_V_WMMA_I32_16X16X16_I8 52, R_VSRC(38), R_VSRC(30), R_VSRC(52)
    R4_S_WAIT_DSCNT      3
    R4_V_WMMA_I32_16X16X16_I8 52, R_VSRC(40), R_VSRC(32), R_VSRC(52)
    R4_S_WAIT_DSCNT      2
    R4_V_WMMA_I32_16X16X16_I8 52, R_VSRC(42), R_VSRC(34), R_VSRC(52)

    R4_S_WAIT_DSCNT      0
%assign _t 0
%rep 8
    R4_V_CVT_F32_I32_E32 (52 + _t), R_VSRC(52 + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 4
    R4_V_DUAL_MUL_F32    (44 + _t * 2), R_VSRC(60), (44 + _t * 2), (45 + _t * 2), R_VSRC(61), (45 + _t * 2)
    R4_V_DUAL_FMAC_F32   (8  + _t * 2), R_VSRC(44 + _t * 2), (52 + _t * 2), (9 + _t * 2), R_VSRC(45 + _t * 2), (53 + _t * 2)
%assign _t (_t + 1)
%endrep

    ; 5. Tokens 16..31 (if b_cnt > 16): reuse W_i8 in v[28:35]
    R4_S_CMP_LT_U32      R_IMM(16), 15
    R4_S_CBRANCH_SCC0    .skip_hi16

    R4_DS_LOAD_B64       36, 25, 1024
    R4_DS_LOAD_B64       38, 25, 1040
    R4_DS_LOAD_B64       40, 25, 1056
    R4_DS_LOAD_B64       42, 25, 1072
    R4_DS_LOAD_B128      44, 26, 64
    R4_DS_LOAD_B128      48, 26, 80
    R4_S_WAIT_DSCNT      5
    R4_V_WMMA_I32_16X16X16_I8 52, R_VSRC(36), R_VSRC(28), R_IMM(0)
    R4_S_WAIT_DSCNT      4
    R4_V_WMMA_I32_16X16X16_I8 52, R_VSRC(38), R_VSRC(30), R_VSRC(52)
    R4_S_WAIT_DSCNT      3
    R4_V_WMMA_I32_16X16X16_I8 52, R_VSRC(40), R_VSRC(32), R_VSRC(52)
    R4_S_WAIT_DSCNT      2
    R4_V_WMMA_I32_16X16X16_I8 52, R_VSRC(42), R_VSRC(34), R_VSRC(52)

    R4_S_WAIT_DSCNT      0
%assign _t 0
%rep 8
    R4_V_CVT_F32_I32_E32 (52 + _t), R_VSRC(52 + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 4
    R4_V_DUAL_MUL_F32    (44 + _t * 2), R_VSRC(60), (44 + _t * 2), (45 + _t * 2), R_VSRC(61), (45 + _t * 2)
    R4_V_DUAL_FMAC_F32   (16 + _t * 2), R_VSRC(44 + _t * 2), (52 + _t * 2), (17 + _t * 2), R_VSRC(45 + _t * 2), (53 + _t * 2)
%assign _t (_t + 1)
%endrep

.skip_hi16:
    R4_S_BARRIER
    R4_S_ADD_CO_U32      23, 23, R_IMM(1)
    R4_S_CMP_LT_U32      23, 29
    R4_S_CBRANCH_SCC1    .k_loop

    ; Store y[b_base + half*8 + t, n_wave + col] for tokens 0..15
    R4_V_LSHLREV_B32_E32 32, R_IMM(2), 2            ; col * 4
    R4_V_LSHLREV_B32_E32 33, R_IMM(3), 3            ; m = half * 8
    R4_V_MUL_LO_U32      34, 21, R_VSRC(33)         ; m * y_stride
    R4_V_ADD_NC_U32_E32  34, R_VSRC(34), 32

    R4_S_MOV_B32         30, S_EXEC_LO
%assign _t 0
%rep 8
    R4_V_CMP_GT_U32_E32  15, 33                     ; b_cnt > m?
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .st0_skip_%[_t]
    R4_GLOBAL_STORE_B32  34, (8 + _t), 4, 0
.st0_skip_%[_t]:
    R4_S_MOV_B32         S_EXEC_LO, 30
%if _t < 7
    R4_V_ADD_NC_U32_E32  33, R_IMM(1), 33
    R4_V_ADD_NC_U32_E32  34, 21, 34
%endif
%assign _t (_t + 1)
%endrep

    ; Store y[b_base + 16 + half*8 + t, n_wave + col] if b_cnt > 16
    R4_S_CMP_LT_U32      R_IMM(16), 15
    R4_S_CBRANCH_SCC0    .done
    R4_V_LSHLREV_B32_E32 33, R_IMM(3), 3
    R4_V_ADD_NC_U32_E32  33, R_IMM(16), 33          ; m = 16 + half * 8
    R4_V_MUL_LO_U32      34, 21, R_VSRC(33)
    R4_V_ADD_NC_U32_E32  34, R_VSRC(34), 32

%assign _t 0
%rep 8
    R4_V_CMP_GT_U32_E32  15, 33
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .st1_skip_%[_t]
    R4_GLOBAL_STORE_B32  34, (16 + _t), 4, 0
.st1_skip_%[_t]:
    R4_S_MOV_B32         S_EXEC_LO, 30
%if _t < 7
    R4_V_ADD_NC_U32_E32  33, R_IMM(1), 33
    R4_V_ADD_NC_U32_E32  34, 21, 34
%endif
%assign _t (_t + 1)
%endrep

.done:
    R4_S_ENDPGM
