; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/kernels/k_exl3_k4_b8.asm - RDNA4 (gfx1201) EXL3 K=4 (4-bit)
; Dense Trellis Matvec (B = 1..8 via n_tok, native [K/16, N/16, 64] u16 layout,
; LDS-staged x_h in 128-elem chunks + fused MUL1 decode + fdot2 + FWHT128 + svh)
;
; Kernarg (64B, matches EXL3_KERNEL_ABI.md Section 2):
;   +0x00: u64 y_f32          (f32[B, N], stride y_stride_bytes)
;   +0x08: u64 trellis        (u16[K/16, N/16, 64], native EXL3 tile layout)
;   +0x10: u64 x_h_fp16       (fp16[B, K], stride K*2 bytes)
;   +0x18: u64 svh_fp16       (fp16[N])
;   +0x20: u32 N              (multiple of 128)
;   +0x24: u32 K              (multiple of 128)
;   +0x28: u32 y_stride_bytes (e.g. N*4)
;   +0x2C: u32 n_tok          (1..8)
;
; Launch: block_x = 256, grid_x = (N / 128) * 256, lds_bytes = 4096
; VGPRs: 48 (v0..v47)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "exl3_isa.inc"

RDNA4_KERNEL_DESC 256, 64, 4096, 48, 0, 0x80
times (256 - 64) db 0

; Decode 2 consecutive mul1 codebook weights from 32-bit window `v_u` -> `v_dst` (f16x2)
; Uses: s24 = 0x83DCD12D, v44 = 0x64006400, v45 = 0x1EEE1EEE, v46 = 0xC931C931
; Clobbers: v28, v29
%macro DECODE_PAIR_K4 2             ; v_dst, v_u
    R4_V_LSHRREV_B32_E32 28, R_IMM(16), %2
    R4_V_BFE_U32         29, R_VSRC(%2), R_IMM(12), R_IMM(16)
    R4_V_MUL_LO_U32      28, R_VSRC(28), 24
    R4_V_MUL_LO_U32      29, R_VSRC(29), 24
    R4_V_SAD_U8          28, R_VSRC(28), R_IMM(0), R_VSRC(44)
    R4_V_SAD_HI_U8       %1, R_VSRC(29), R_IMM(0), R_VSRC(28)
    R4_V_PK_FMA_F16      %1, R_VSRC(%1), R_VSRC(45), R_VSRC(46)
%endmacro

%macro DOT_TILE_1TOK 4              ; v_acc0, v_acc1, v_x0, v_x1
    R4_V_DOT2_F32_F16    %1, R_VSRC(24), R_VSRC(%3), R_VSRC(%1)
    R4_V_DOT2_F32_F16    %1, R_VSRC(25), R_VSRC(%4), R_VSRC(%1)
    R4_V_DOT2_F32_F16    %2, R_VSRC(26), R_VSRC(%3), R_VSRC(%2)
    R4_V_DOT2_F32_F16    %2, R_VSRC(27), R_VSRC(%4), R_VSRC(%2)
%endmacro

%macro K_RED4_2 2
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x00B1
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x00B1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x004E
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x004E
%endmacro

%macro FWHT_DPP_STAGE 2             ; dpp_ctrl16, mask_imm
    R4_V_MOV_B32_DPP     12, 4, %1
    R4_V_MOV_B32_DPP     13, 5, %1
    R4_V_MOV_B32_DPP     14, 6, %1
    R4_V_MOV_B32_DPP     15, 7, %1
    R4_V_AND_B32_E32     20, R_IMM(%2), 1
    R4_V_CMP_NE_U32_E32  R_IMM(0), 20
    R4_V_ADD_F32_E32     16, R_VSRC(4),  12
    R4_V_SUB_F32_E32     17, R_VSRC(12), 4
    R4_V_CNDMASK_B32_E32 4,  R_VSRC(16), 17
    R4_V_ADD_F32_E32     16, R_VSRC(5),  13
    R4_V_SUB_F32_E32     17, R_VSRC(13), 5
    R4_V_CNDMASK_B32_E32 5,  R_VSRC(16), 17
    R4_V_ADD_F32_E32     16, R_VSRC(6),  14
    R4_V_SUB_F32_E32     17, R_VSRC(14), 6
    R4_V_CNDMASK_B32_E32 6,  R_VSRC(16), 17
    R4_V_ADD_F32_E32     16, R_VSRC(7),  15
    R4_V_SUB_F32_E32     17, R_VSRC(15), 7
    R4_V_CNDMASK_B32_E32 7,  R_VSRC(16), 17
%endmacro

    ; --- Load kernargs ---
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = nb (0 .. N/128 - 1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=trellis, s[8:9]=xh, s[10:11]=svh
    R4_S_LOAD_B128       12, 0, 32                  ; s12=N, s13=K, s14=y_stride, s15=n_tok
    R4_S_WAIT_KMCNT      0

    ; --- Lane & wave geometry ---
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0            ; v2 = wave (0..7)
    R4_V_READFIRSTLANE_B32 16, 2                    ; s16 = wave (0..7)

    ; Native trellis [K/16, N/16, 64] u16 (128B per 16x16 tile):
    ;   T_ptr(kt=0, nt=nb*8+wave) = trellis + nb*1024 + wave*128
    ;   k_stride_bytes = (N/16)*128 = N*8
    R4_S_LSHL_B32        18, 2,  R_IMM(10)          ; nb * 1024
    R4_S_LSHL_B32        19, 16, R_IMM(7)           ; wave * 128
    R4_S_ADD_CO_U32      18, 18, 19
    R4_S_ADD_CO_U32      6,  6,  18
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)           ; s[6:7] = T_ptr(kt=0)
    R4_S_LSHL_B32        22, 12, R_IMM(3)           ; s22 = k_stride_bytes = N * 8
    R4_S_LSHR_B32        17, 13, R_IMM(7)           ; s17 = K_blocks = K / 128

    ; Advance x_h pointer for THIS wave's cooperative load: xh + wave * (K * 2)
    R4_S_LSHL_B32        20, 13, R_IMM(1)           ; s20 = x_stride = K * 2
    R4_S_MUL_I32         21, 16, 20                 ; wave * K * 2
    R4_S_ADD_CO_U32      8,  8,  21
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)           ; s[8:9] = xh[wave, 0]

    ; Constants for mul1 decode
    R4_S_MOV_B32_LIT     24, 0x83DCD12D
    R4_V_MOV_B32_LIT     44, 0x64006400
    R4_V_MOV_B32_LIT     45, 0x1EEE1EEE
    R4_V_MOV_B32_LIT     46, 0xC931C931

    ; Precompute lane offsets
    R4_V_LSHLREV_B32_E32 3,  R_IMM(2), 1            ; v3 = lane * 4 (trellis word byte off)
    R4_V_ADD_NC_U32_E32  4,  R_IMM(31), 1
    R4_V_AND_B32_E32     4,  R_IMM(31), 4
    R4_V_LSHLREV_B32_E32 4,  R_IMM(2), 4            ; v4 = ((lane + 31) & 31) * 4 (bpermute addr)
    R4_V_LSHLREV_B32_E32 42, R_IMM(3), 1            ; v42 = lane * 8 (xh load off)
    R4_S_LSHL_B32        23, 16, R_IMM(8)           ; wave * 256
    R4_V_ADD_NC_U32_E32  43, 23, 42                 ; v43 = wave * 256 + lane * 8 (LDS xh store addr)
    R4_V_AND_B32_E32     5,  R_IMM(3), 1
    R4_V_LSHLREV_B32_E32 5,  R_IMM(2), 5            ; v5 = (lane & 3) * 4 (base LDS xh read addr)

    ; Zero 16 accumulators: v8..v15 (col0, tok 0..7), v16..v23 (col1, tok 0..7)
%assign _r 8
%rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         26, R_IMM(0)               ; s26 = kb = 0 .. K/128 - 1

    ; ========================================================================
    ; Outer loop over 128-elem K-blocks (kb = 0 .. K/128 - 1)
    ; Stages x_h[0..n_tok-1, kb*128..+127] into 2 KiB LDS once per 8 K-tiles!
    ; ========================================================================
.kb_loop:
    ; Cooperative load: wave t (< n_tok) loads 256B of x_h[t, kb*128..+127] -> LDS[t*256]
    R4_S_CMP_LT_U32      16, 15                     ; wave < n_tok?
    R4_S_CBRANCH_SCC0    .skip_xh_ld
    R4_GLOBAL_LOAD_B64   30, 42, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B64      43, 30, 0
.skip_xh_ld:
    ; Prefetch first trellis tile of this K-block while syncing LDS!
    R4_GLOBAL_LOAD_B32   47, 3, 6, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Advance x_h global ptr by 256 bytes (128 fp16) for next kb
    R4_S_ADD_CO_U32      8,  8,  R_IMM(64)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  R_IMM(64)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  R_IMM(64)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  R_IMM(64)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    ; Inner loop: 8 K-tiles (kt_sub = 0..7)
    R4_S_MOV_B32         27, R_IMM(0)               ; s27 = kt_sub = 0..7
    R4_V_MOV_B32_E32     41, R_VSRC(5)              ; v41 = LDS read addr = (lane&3)*4

.kt_loop:
    ; Wait for current trellis word v47
    R4_S_WAIT_LOADCNT    0

    ; Shuffle w0 = shfl(w1, (lane + 31) & 31)
    R4_DS_BPERMUTE_B32   6, 4, 47                   ; v6 = w0
    ; Load tok 0 x0, x1 from LDS in parallel with bpermute!
    R4_DS_LOAD_B32       30, 41, 0                  ; tok0 x0
    R4_DS_LOAD_B32       31, 41, 16                 ; tok0 x1
    R4_S_WAIT_DSCNT      0

    ; Decode RawTile<8> -> p[0..3] in v24..v27
    R4_V_ALIGNBIT_B32    7, R_VSRC(6), R_VSRC(47), R_IMM(12)
    DECODE_PAIR_K4       24, 7
    R4_V_ALIGNBIT_B32    7, R_VSRC(6), R_VSRC(47), R_IMM(4)
    DECODE_PAIR_K4       25, 7
    R4_V_LSHLREV_B32_E32 7, R_IMM(4),  47
    DECODE_PAIR_K4       26, 7
    R4_V_LSHLREV_B32_E32 7, R_IMM(12), 47
    DECODE_PAIR_K4       27, 7

    ; Advance T_ptr by k_stride_bytes and prefetch next tile if kt_sub < 7
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, R_IMM(8)
    R4_S_CBRANCH_SCC0    .no_tpf
    R4_GLOBAL_LOAD_B32   47, 3, 6, 0
.no_tpf:

    ; Compute tok 0 (always)
    DOT_TILE_1TOK        8, 16, 30, 31

    ; Fast-path exit for n_tok == 1
    R4_S_CMP_EQ_U32      15, R_IMM(1)
    R4_S_CBRANCH_SCC1    .after_dots

    ; Load tok 1..3 from LDS
    R4_DS_LOAD_B32       32, 41, 256
    R4_DS_LOAD_B32       33, 41, 272
    R4_DS_LOAD_B32       34, 41, 512
    R4_DS_LOAD_B32       35, 41, 528
    R4_DS_LOAD_B32       36, 41, 768
    R4_DS_LOAD_B32       37, 41, 784
    R4_S_WAIT_DSCNT      0

    DOT_TILE_1TOK        9,  17, 32, 33
    DOT_TILE_1TOK        10, 18, 34, 35
    DOT_TILE_1TOK        11, 19, 36, 37

    ; Fast-path exit for n_tok <= 4
    R4_S_CMP_LT_U32      R_IMM(4), 15               ; 4 < n_tok?
    R4_S_CBRANCH_SCC0    .after_dots

    ; Load tok 4..7 from LDS
    R4_DS_LOAD_B32       30, 41, 1024
    R4_DS_LOAD_B32       31, 41, 1040
    R4_DS_LOAD_B32       32, 41, 1280
    R4_DS_LOAD_B32       33, 41, 1296
    R4_DS_LOAD_B32       34, 41, 1536
    R4_DS_LOAD_B32       35, 41, 1552
    R4_DS_LOAD_B32       36, 41, 1792
    R4_DS_LOAD_B32       37, 41, 1808
    R4_S_WAIT_DSCNT      0

    DOT_TILE_1TOK        12, 20, 30, 31
    DOT_TILE_1TOK        13, 21, 32, 33
    DOT_TILE_1TOK        14, 22, 34, 35
    DOT_TILE_1TOK        15, 23, 36, 37

.after_dots:
    R4_V_ADD_NC_U32_E32  41, R_IMM(32), 41          ; next 16 fp16 in LDS
    R4_S_CMP_LT_U32      27, R_IMM(8)
    R4_S_CBRANCH_SCC1    .kt_loop

    ; Barrier before next kb overwrites LDS x_h!
    R4_S_BARRIER
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_CMP_LT_U32      26, 17
    R4_S_CBRANCH_SCC1    .kb_loop

    ; ========================================================================
    ; Epilogue 1: 4-lane DPP K-reduction -> 4 KiB LDS transpose [tok][128]
    ; ========================================================================
%assign _t 0
%rep 8
    K_RED4_2             (8 + _t), (16 + _t)
%assign _t (_t + 1)
%endrep

    R4_V_AND_B32_E32     28, R_IMM(3), 1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 28
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .lds_skip

    R4_V_LSHRREV_B32_E32 29, R_IMM(2), 1            ; c0 = lane >> 2 (0..7)
    R4_S_LSHL_B32        23, 16, R_IMM(4)           ; wave * 16
    R4_V_ADD_NC_U32_E32  29, 23, 29
    R4_V_LSHLREV_B32_E32 29, R_IMM(2), 29           ; byte off (0..508)

%assign _t 0
%rep 8
    R4_DS_STORE_B32      29, (8  + _t), (_t * 512 + 0)
    R4_DS_STORE_B32      29, (16 + _t), (_t * 512 + 32)
%assign _t (_t + 1)
%endrep

.lds_skip:
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; ========================================================================
    ; Epilogue 2: wave (0..n_tok-1) = token t -> FWHT128 + svh + store y[t]
    ; ========================================================================
    R4_S_CMP_LT_U32      16, 15                     ; wave < n_tok?
    R4_S_CBRANCH_SCC0    .done

    R4_S_LSHL_B32        23, 16, R_IMM(9)           ; wave * 512
    R4_V_LSHLREV_B32_E32 29, R_IMM(4), 1            ; lane * 16
    R4_V_ADD_NC_U32_E32  29, 23, 29
    R4_DS_LOAD_B32       4, 29, 0
    R4_DS_LOAD_B32       5, 29, 4
    R4_DS_LOAD_B32       6, 29, 8
    R4_DS_LOAD_B32       7, 29, 12
    R4_S_WAIT_DSCNT      0

    ; Local 4-point FWHT butterfly
    R4_V_ADD_F32_E32     8,  R_VSRC(4), 5
    R4_V_SUB_F32_E32     9,  R_VSRC(4), 5
    R4_V_ADD_F32_E32     10, R_VSRC(6), 7
    R4_V_SUB_F32_E32     11, R_VSRC(6), 7
    R4_V_ADD_F32_E32     4,  R_VSRC(8), 10
    R4_V_ADD_F32_E32     5,  R_VSRC(9), 11
    R4_V_SUB_F32_E32     6,  R_VSRC(8), 10
    R4_V_SUB_F32_E32     7,  R_VSRC(9), 11

    ; Cross-lane FWHT stages m = 1, 2, 4, 8
    FWHT_DPP_STAGE       0x00B1, 1
    FWHT_DPP_STAGE       0x004E, 2
    FWHT_DPP_STAGE       0x0164, 4
    FWHT_DPP_STAGE       0x0168, 8

    ; Stage m = 16
    R4_V_XOR_B32_E32     21, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 21, R_IMM(2),  21
    R4_DS_BPERMUTE_B32   12, 21, 4
    R4_DS_BPERMUTE_B32   13, 21, 5
    R4_DS_BPERMUTE_B32   14, 21, 6
    R4_DS_BPERMUTE_B32   15, 21, 7
    R4_S_WAIT_DSCNT      0

    R4_V_AND_B32_E32     20, R_IMM(16), 1
    R4_V_CMP_NE_U32_E32  R_IMM(0), 20
    R4_V_ADD_F32_E32     16, R_VSRC(4),  12
    R4_V_SUB_F32_E32     17, R_VSRC(12), 4
    R4_V_CNDMASK_B32_E32 4,  R_VSRC(16), 17
    R4_V_ADD_F32_E32     16, R_VSRC(5),  13
    R4_V_SUB_F32_E32     17, R_VSRC(13), 5
    R4_V_CNDMASK_B32_E32 5,  R_VSRC(16), 17
    R4_V_ADD_F32_E32     16, R_VSRC(6),  14
    R4_V_SUB_F32_E32     17, R_VSRC(14), 6
    R4_V_CNDMASK_B32_E32 6,  R_VSRC(16), 17
    R4_V_ADD_F32_E32     16, R_VSRC(7),  15
    R4_V_SUB_F32_E32     17, R_VSRC(15), 7
    R4_V_CNDMASK_B32_E32 7,  R_VSRC(16), 17

    ; Load svh[nb*128 + 4*lane + 0..3], scale by kHadScale * svh
    R4_S_LSHL_B32        23, 2, R_IMM(8)            ; nb * 256 bytes
    R4_S_ADD_CO_U32      10, 10, 23
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_V_LSHLREV_B32_E32 22, R_IMM(3), 1            ; lane * 8 bytes
    R4_GLOBAL_LOAD_B64   8, 22, 10, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHRREV_B32_E32 10, R_IMM(16), 8
    R4_V_LSHRREV_B32_E32 11, R_IMM(16), 9
    R4_V_CVT_F32_F16_E32 8,  R_VSRC(8)
    R4_V_CVT_F32_F16_E32 10, R_VSRC(10)
    R4_V_CVT_F32_F16_E32 9,  R_VSRC(9)
    R4_V_CVT_F32_F16_E32 11, R_VSRC(11)

    R4_S_MOV_B32_LIT     24, 0x3DB504F3             ; 1/sqrt(128)
    R4_V_MUL_F32_E32     4,  24, 4
    R4_V_MUL_F32_E32     5,  24, 5
    R4_V_MUL_F32_E32     6,  24, 6
    R4_V_MUL_F32_E32     7,  24, 7
    R4_V_MUL_F32_E32     4,  R_VSRC(8),  4
    R4_V_MUL_F32_E32     5,  R_VSRC(10), 5
    R4_V_MUL_F32_E32     6,  R_VSRC(9),  6
    R4_V_MUL_F32_E32     7,  R_VSRC(11), 7

    ; Store y[t, nb*128 + 4*lane + 0..3] via GLOBAL_STORE_B128
    R4_S_MUL_I32         25, 16, 14                 ; t * y_stride
    R4_S_LSHL_B32        23, 2,  R_IMM(9)           ; nb * 512
    R4_S_ADD_CO_U32      25, 25, 23
    R4_S_ADD_CO_U32      4,  4,  25
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_V_LSHLREV_B32_E32 22, R_IMM(4), 1            ; lane * 16 bytes
    R4_GLOBAL_STORE_B128 22, 4, 4, 0

.done:
    R4_S_ENDPGM
