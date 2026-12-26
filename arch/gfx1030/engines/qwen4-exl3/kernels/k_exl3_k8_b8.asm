; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/kernels/k_exl3_k8_b8.asm - RDNA4 (gfx1201) Fused EXL3 K=8 (8-bit)
; Dense Trellis Matvec (B = 1..8 via n_tok, native [K/16, N/16, 128] u16 layout,
; fused on-the-fly H_128(x * suh) -> LDS + MUL1 decode + fdot2 + FWHT128 + svh
; + adaptive Split-K!)
;
; Kernarg (80B):
;   +0x00: u64 y_f32            (f32[B, N], stride y_stride_bytes)
;   +0x08: u64 trellis          (u16[K/16, N/16, 128], native EXL3 K=8 layout)
;   +0x10: u64 x_f32            (f32[B, K], unrotated, stride K*4 bytes)
;   +0x18: u64 svh_fp16         (fp16[N])
;   +0x20: u32 N                (multiple of 128)
;   +0x24: u32 K                (multiple of 128)
;   +0x28: u32 y_stride_bytes   (e.g. N*4)
;   +0x2C: u32 n_tok            (1..8)
;   +0x30: u32 nb_mask          ((N/128) - 1)
;   +0x34: u32 nb_shift         (log2(N/128))
;   +0x38: u32 kb_per_split     ((K/128) / split_k)
;   +0x3C: u32 split_out_stride (bytes between splits, 0 if split_k==1)
;   +0x40: u64 suh_fp16         (fp16[K])
;   +0x48: u64 reserved
;
; Launch: block_x = 256, grid_x = (N / 128) * split_k * 256, lds_bytes = 4096
; VGPRs: 48 (v0..v47)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "exl3_isa.inc"

RDNA4_KERNEL_DESC 256, 80, 4096, 48, 0, 0x80
times (256 - 64) db 0

; Decode 2 consecutive mul1 codebook weights for K=8 (stride 8 bits -> ubfe(u, 8, 16))
; Uses: s24 = 0x83DCD12D, v43 = 0x64006400, v44 = 0x1EEE1EEE, v45 = 0xC931C931
; Clobbers: v28, v29
%macro DECODE_PAIR_K8 2             ; v_dst, v_u
    R4_V_LSHRREV_B32_E32 28, R_IMM(16), %2
    R4_V_BFE_U32         29, R_VSRC(%2), R_IMM(8), R_IMM(16)
    R4_V_MUL_LO_U32      28, R_VSRC(28), 24
    R4_V_MUL_LO_U32      29, R_VSRC(29), 24
    R4_V_SAD_U8          28, R_VSRC(28), R_IMM(0), R_VSRC(43)
    R4_V_SAD_HI_U8       %1, R_VSRC(29), R_IMM(0), R_VSRC(28)
    R4_V_PK_FMA_F16      %1, R_VSRC(%1), R_VSRC(44), R_VSRC(45)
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

; Scratch-safe FWHT128 on v24..v27 (preserves v8..v23, uses v28..v34 + v39=(lane^16)*4)
%macro FWHT_DPP_SCRATCH 2
    R4_V_MOV_B32_DPP     28, 24, %1
    R4_V_MOV_B32_DPP     29, 25, %1
    R4_V_MOV_B32_DPP     30, 26, %1
    R4_V_MOV_B32_DPP     31, 27, %1
    R4_V_AND_B32_E32     34, R_IMM(%2), 1
    R4_V_CMP_NE_U32_E32  R_IMM(0), 34
    R4_V_ADD_F32_E32     32, R_VSRC(24), 28
    R4_V_SUB_F32_E32     33, R_VSRC(28), 24
    R4_V_CNDMASK_B32_E32 24, R_VSRC(32), 33
    R4_V_ADD_F32_E32     32, R_VSRC(25), 29
    R4_V_SUB_F32_E32     33, R_VSRC(29), 25
    R4_V_CNDMASK_B32_E32 25, R_VSRC(32), 33
    R4_V_ADD_F32_E32     32, R_VSRC(26), 30
    R4_V_SUB_F32_E32     33, R_VSRC(30), 26
    R4_V_CNDMASK_B32_E32 26, R_VSRC(32), 33
    R4_V_ADD_F32_E32     32, R_VSRC(27), 31
    R4_V_SUB_F32_E32     33, R_VSRC(31), 27
    R4_V_CNDMASK_B32_E32 27, R_VSRC(32), 33
%endmacro

%macro FWHT128_V24_27 0
    R4_V_ADD_F32_E32     28, R_VSRC(24), 25
    R4_V_SUB_F32_E32     29, R_VSRC(24), 25
    R4_V_ADD_F32_E32     30, R_VSRC(26), 27
    R4_V_SUB_F32_E32     31, R_VSRC(26), 27
    R4_V_ADD_F32_E32     24, R_VSRC(28), 30
    R4_V_ADD_F32_E32     25, R_VSRC(29), 31
    R4_V_SUB_F32_E32     26, R_VSRC(28), 30
    R4_V_SUB_F32_E32     27, R_VSRC(29), 31
    FWHT_DPP_SCRATCH     0x00B1, 1
    FWHT_DPP_SCRATCH     0x004E, 2
    FWHT_DPP_SCRATCH     0x0164, 4
    FWHT_DPP_SCRATCH     0x0168, 8
    R4_DS_BPERMUTE_B32   28, 39, 24
    R4_DS_BPERMUTE_B32   29, 39, 25
    R4_DS_BPERMUTE_B32   30, 39, 26
    R4_DS_BPERMUTE_B32   31, 39, 27
    R4_S_WAIT_DSCNT      0
    R4_V_AND_B32_E32     34, R_IMM(16), 1
    R4_V_CMP_NE_U32_E32  R_IMM(0), 34
    R4_V_ADD_F32_E32     32, R_VSRC(24), 28
    R4_V_SUB_F32_E32     33, R_VSRC(28), 24
    R4_V_CNDMASK_B32_E32 24, R_VSRC(32), 33
    R4_V_ADD_F32_E32     32, R_VSRC(25), 29
    R4_V_SUB_F32_E32     33, R_VSRC(29), 25
    R4_V_CNDMASK_B32_E32 25, R_VSRC(32), 33
    R4_V_ADD_F32_E32     32, R_VSRC(26), 30
    R4_V_SUB_F32_E32     33, R_VSRC(30), 26
    R4_V_CNDMASK_B32_E32 26, R_VSRC(32), 33
    R4_V_ADD_F32_E32     32, R_VSRC(27), 31
    R4_V_SUB_F32_E32     33, R_VSRC(31), 27
    R4_V_CNDMASK_B32_E32 27, R_VSRC(32), 33
%endmacro

%macro FWHT_DPP_STAGE 2             ; dpp_ctrl16, mask_imm (epilogue on v4..v7)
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

    ; --- Load kernargs (Split-K: tgid_x = split_id * (N/128) + nb) ---
    R4_S_MOV_B32         36, S_TTMP9                ; s36 = tgid_x
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=trellis, s[8:9]=x_f32, s[10:11]=svh
    R4_S_LOAD_B128       12, 0, 32                  ; s12=N, s13=K, s14=y_stride, s15=n_tok
    R4_S_LOAD_B128       32, 0, 48                  ; s32=nb_mask, s33=nb_shift, s34=kb_per_split, s35=split_out_stride
    R4_S_LOAD_B64        38, 0, 64                  ; s[38:39]=suh_fp16
    R4_S_WAIT_KMCNT      0

    R4_S_AND_B32         2,  36, 32                 ; s2  = nb = tgid_x & nb_mask
    R4_S_LSHR_B32        36, 36, 33                 ; s36 = split_id = tgid_x >> nb_shift
    R4_S_MUL_I32         37, 36, 34                 ; s37 = kb_start = split_id * kb_per_split

    ; --- Lane & wave geometry ---
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0            ; v2 = wave (0..7)
    R4_V_READFIRSTLANE_B32 16, 2                    ; s16 = wave (0..7)

    ; Native trellis [K/16, N/16, 128] u16 (256B per 16x16 tile):
    ;   T_ptr(kt=kb_start*8, nt=nb*8+wave) = trellis + (kb_start*8)*k_stride + nb*2048 + wave*256
    ;   k_stride_bytes = (N/16)*256 = N*16
    R4_S_LSHL_B32        22, 12, R_IMM(4)           ; s22 = k_stride_bytes = N * 16
    R4_S_LSHL_B32        18, 37, R_IMM(3)           ; kb_start * 8
    R4_S_MUL_I32         18, 18, 22                 ; (kb_start * 8) * k_stride_bytes
    R4_S_LSHL_B32        19, 2,  R_IMM(11)          ; nb * 2048
    R4_S_ADD_CO_U32      18, 18, 19
    R4_S_LSHL_B32        19, 16, R_IMM(8)           ; wave * 256
    R4_S_ADD_CO_U32      18, 18, 19
    R4_S_ADD_CO_U32      6,  6,  18
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)           ; s[6:7] = T_ptr(kt=kb_start*8)
    R4_S_MOV_B32         17, 34                     ; s17 = kb_per_split

    ; Advance x_f32 pointer: x_f32 + wave * (K * 4) + kb_start * 512
    R4_S_LSHL_B32        20, 13, R_IMM(2)           ; s20 = x_stride = K * 4
    R4_S_MUL_I32         21, 16, 20
    R4_S_LSHL_B32        18, 37, R_IMM(9)           ; kb_start * 512
    R4_S_ADD_CO_U32      21, 21, 18
    R4_S_ADD_CO_U32      8,  8,  21
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)           ; s[8:9] = x_f32[wave, kb_start*128]

    ; Advance suh_fp16 pointer: suh_fp16 + kb_start * 256
    R4_S_LSHL_B32        18, 37, R_IMM(8)           ; kb_start * 256
    R4_S_ADD_CO_U32      38, 38, 18
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)

    ; Constants
    R4_S_MOV_B32_LIT     24, 0x83DCD12D
    R4_S_MOV_B32_LIT     28, 512                    ; x_f32 kb step
    R4_S_MOV_B32_LIT     29, 256                    ; suh_fp16 kb step
    R4_S_MOV_B32_LIT     30, 0x3DB504F3             ; kHadScale = 1/sqrt(128)
    R4_V_MOV_B32_LIT     43, 0x64006400
    R4_V_MOV_B32_LIT     44, 0x1EEE1EEE
    R4_V_MOV_B32_LIT     45, 0xC931C931

    ; Precompute lane offsets
    R4_V_LSHLREV_B32_E32 3,  R_IMM(3), 1            ; v3 = lane * 8 (trellis b64 off AND suh b64 off!)
    R4_V_ADD_NC_U32_E32  4,  R_IMM(31), 1
    R4_V_AND_B32_E32     4,  R_IMM(31), 4
    R4_V_LSHLREV_B32_E32 4,  R_IMM(2), 4            ; v4 = ((lane + 31) & 31) * 4 (bpermute addr)
    R4_S_LSHL_B32        23, 16, R_IMM(8)           ; wave * 256
    R4_V_ADD_NC_U32_E32  42, 23, 3                  ; v42 = wave * 256 + lane * 8 (LDS xh store addr)
    R4_V_AND_B32_E32     5,  R_IMM(3), 1
    R4_V_LSHLREV_B32_E32 5,  R_IMM(2), 5            ; v5 = (lane & 3) * 4 (base LDS xh read addr)
    R4_V_XOR_B32_E32     39, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 39, R_IMM(2), 39           ; v39 = (lane ^ 16) * 4 (FWHT m=16)
    R4_V_LSHLREV_B32_E32 40, R_IMM(4), 1            ; v40 = lane * 16 (x_f32 b128 off)

    ; Zero 16 accumulators: v8..v15 (col0, tok 0..7), v16..v23 (col1, tok 0..7)
%assign _r 8
%rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         26, R_IMM(0)               ; s26 = kb = 0 .. kb_per_split - 1

.kb_loop:
    ; On-the-fly H_128(x_f32[t] * suh_fp16) -> fp16 -> LDS[t*256]
    R4_S_CMP_LT_U32      16, 15
    R4_S_CBRANCH_SCC0    .skip_xh_ld
    R4_GLOBAL_LOAD_B128  24, 40, 8,  0              ; v[24:27] = x_f32[t, kb*128 + 4*lane + 0..3]
    R4_GLOBAL_LOAD_B64   28, 3,  38, 0              ; v[28:29] = suh_fp16[kb*128 + 4*lane + 0..3]
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHRREV_B32_E32 30, R_IMM(16), 28
    R4_V_LSHRREV_B32_E32 31, R_IMM(16), 29
    R4_V_CVT_F32_F16_E32 28, R_VSRC(28)
    R4_V_CVT_F32_F16_E32 30, R_VSRC(30)
    R4_V_CVT_F32_F16_E32 29, R_VSRC(29)
    R4_V_CVT_F32_F16_E32 31, R_VSRC(31)

    R4_V_MUL_F32_E32     24, R_VSRC(28), 24
    R4_V_MUL_F32_E32     25, R_VSRC(30), 25
    R4_V_MUL_F32_E32     26, R_VSRC(29), 26
    R4_V_MUL_F32_E32     27, R_VSRC(31), 27

    FWHT128_V24_27

    R4_V_MUL_F32_E32     24, 30, 24
    R4_V_MUL_F32_E32     25, 30, 25
    R4_V_MUL_F32_E32     26, 30, 26
    R4_V_MUL_F32_E32     27, 30, 27
    R4_V_CVT_PK_RTZ_F16_F32_E32 28, R_VSRC(24), 25
    R4_V_CVT_PK_RTZ_F16_F32_E32 29, R_VSRC(26), 27
    R4_DS_STORE_B64      42, 28, 0
.skip_xh_ld:
    ; Prefetch first K=8 trellis tile (v46=w1, v47=w2) while syncing LDS!
    R4_GLOBAL_LOAD_B64   46, 3, 6, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Advance x_f32 (+512) and suh_fp16 (+256) for next kb
    R4_S_ADD_CO_U32      8,  8,  28
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      38, 38, 29
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)

    R4_S_MOV_B32         27, R_IMM(0)               ; kt_sub = 0..7
    R4_V_MOV_B32_E32     41, R_VSRC(5)              ; v41 = LDS read addr

.kt_loop:
    ; Wait for current trellis words (v46=w1, v47=w2)
    R4_S_WAIT_LOADCNT    0

    ; Shuffle w0 = bpermute(w2, (lane + 31) & 31)
    R4_DS_BPERMUTE_B32   6, 4, 47                   ; v6 = w0
    ; Load tok 0 x0, x1 from LDS in parallel
    R4_DS_LOAD_B32       30, 41, 0
    R4_DS_LOAD_B32       31, 41, 16
    R4_S_WAIT_DSCNT      0

    ; Decode K=8 tile -> p[0..3] in v24..v27
    R4_V_ALIGNBIT_B32    7, R_VSRC(6),  R_VSRC(46), R_IMM(8)
    DECODE_PAIR_K8       24, 7
    R4_V_LSHLREV_B32_E32 7, R_IMM(8),   46
    DECODE_PAIR_K8       25, 7
    R4_V_ALIGNBIT_B32    7, R_VSRC(46), R_VSRC(47), R_IMM(8)
    DECODE_PAIR_K8       26, 7
    R4_V_LSHLREV_B32_E32 7, R_IMM(8),   47
    DECODE_PAIR_K8       27, 7

    ; Advance T_ptr by k_stride_bytes and prefetch next tile if kt_sub < 7
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, R_IMM(8)
    R4_S_CBRANCH_SCC0    .no_tpf
    R4_GLOBAL_LOAD_B64   46, 3, 6, 0
.no_tpf:

    ; Compute tok 0
    DOT_TILE_1TOK        8, 16, 30, 31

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

    R4_S_CMP_LT_U32      R_IMM(4), 15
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
    R4_V_ADD_NC_U32_E32  41, R_IMM(32), 41
    R4_S_CMP_LT_U32      27, R_IMM(8)
    R4_S_CBRANCH_SCC1    .kt_loop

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

    R4_V_LSHRREV_B32_E32 29, R_IMM(2), 1
    R4_S_LSHL_B32        23, 16, R_IMM(4)
    R4_V_ADD_NC_U32_E32  29, 23, 29
    R4_V_LSHLREV_B32_E32 29, R_IMM(2), 29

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
    R4_S_CMP_LT_U32      16, 15
    R4_S_CBRANCH_SCC0    .done

    R4_S_LSHL_B32        23, 16, R_IMM(9)
    R4_V_LSHLREV_B32_E32 29, R_IMM(4), 1
    R4_V_ADD_NC_U32_E32  29, 23, 29
    R4_DS_LOAD_B32       4, 29, 0
    R4_DS_LOAD_B32       5, 29, 4
    R4_DS_LOAD_B32       6, 29, 8
    R4_DS_LOAD_B32       7, 29, 12
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     8,  R_VSRC(4), 5
    R4_V_SUB_F32_E32     9,  R_VSRC(4), 5
    R4_V_ADD_F32_E32     10, R_VSRC(6), 7
    R4_V_SUB_F32_E32     11, R_VSRC(6), 7
    R4_V_ADD_F32_E32     4,  R_VSRC(8), 10
    R4_V_ADD_F32_E32     5,  R_VSRC(9), 11
    R4_V_SUB_F32_E32     6,  R_VSRC(8), 10
    R4_V_SUB_F32_E32     7,  R_VSRC(9), 11

    FWHT_DPP_STAGE       0x00B1, 1
    FWHT_DPP_STAGE       0x004E, 2
    FWHT_DPP_STAGE       0x0164, 4
    FWHT_DPP_STAGE       0x0168, 8

    R4_DS_BPERMUTE_B32   12, 39, 4
    R4_DS_BPERMUTE_B32   13, 39, 5
    R4_DS_BPERMUTE_B32   14, 39, 6
    R4_DS_BPERMUTE_B32   15, 39, 7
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

    R4_S_LSHL_B32        23, 2, R_IMM(8)
    R4_S_ADD_CO_U32      10, 10, 23
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_GLOBAL_LOAD_B64   8, 3, 10, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHRREV_B32_E32 10, R_IMM(16), 8
    R4_V_LSHRREV_B32_E32 11, R_IMM(16), 9
    R4_V_CVT_F32_F16_E32 8,  R_VSRC(8)
    R4_V_CVT_F32_F16_E32 10, R_VSRC(10)
    R4_V_CVT_F32_F16_E32 9,  R_VSRC(9)
    R4_V_CVT_F32_F16_E32 11, R_VSRC(11)

    R4_V_MUL_F32_E32     4,  30, 4
    R4_V_MUL_F32_E32     5,  30, 5
    R4_V_MUL_F32_E32     6,  30, 6
    R4_V_MUL_F32_E32     7,  30, 7
    R4_V_MUL_F32_E32     4,  R_VSRC(8),  4
    R4_V_MUL_F32_E32     5,  R_VSRC(10), 5
    R4_V_MUL_F32_E32     6,  R_VSRC(9),  6
    R4_V_MUL_F32_E32     7,  R_VSRC(11), 7

    R4_S_MUL_I32         25, 16, 14
    R4_S_LSHL_B32        23, 2,  R_IMM(9)
    R4_S_ADD_CO_U32      25, 25, 23
    R4_S_MUL_I32         23, 36, 35                 ; split_id * split_out_stride
    R4_S_ADD_CO_U32      25, 25, 23
    R4_S_ADD_CO_U32      4,  4,  25
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_GLOBAL_STORE_B128 40, 4, 4, 0

.done:
    R4_S_ENDPGM
