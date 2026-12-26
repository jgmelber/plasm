; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/kernels/k_exl3_moe_dn_k5_b8.asm - RDNA4 (gfx1201) Single-Read
; Deduplicated MoE Down-Reduce (EXL3 K=5, Edge Layers 0..3, 36..39, K=512, N=2048)
;
; Kernarg (96B, matches EXL3_KERNEL_ABI.md Section 4):
;   +0x00: u64 out_f32          (f32[B, 2048], stride 8192)
;   +0x08: u64 dn_trellis_base  (expert e at + e * stride_trellis)
;   +0x10: u64 dn_suh_base      (fp16[256, 512], expert e at + e * 1024)
;   +0x18: u64 dn_svh_base      (fp16[256, 2048], expert e at + e * 4096)
;   +0x20: u64 exp_in_f32       (f32[B, 8, 512], stride 16384/tok, 2048/slot)
;   +0x28: u64 topk_w           (f32[B, 8], stride 32/tok, 4/slot)
;   +0x30: u64 uniq_ids         (u32[64], 0xFFFFFFFF unused -> early break)
;   +0x38: u64 uniq_mask        (u32[64])
;   +0x40: u64 uniq_slots       (u32[64])
;   +0x48: u32 stride_trellis   (bytes per expert trellis, e.g. 655360)
;   +0x4C: u32 n_tok            (1..8)
;
; Launch: block_x = 256, grid_x = (2048 / 128) * 256, lds_bytes = 4096
; VGPRs: 64 (v0..v63)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "exl3_isa.inc"

RDNA4_KERNEL_DESC 256, 96, 4096, 64, 0, 0x80
times (256 - 64) db 0

%macro DECODE_PAIR_K5 2
    R4_V_LSHRREV_B32_E32 28, R_IMM(16), %2
    R4_V_BFE_U32         29, R_VSRC(%2), R_IMM(11), R_IMM(16)
    R4_V_MUL_LO_U32      28, R_VSRC(28), 24
    R4_V_MUL_LO_U32      29, R_VSRC(29), 24
    R4_V_SAD_U8          28, R_VSRC(28), R_IMM(0), R_VSRC(44)
    R4_V_SAD_HI_U8       %1, R_VSRC(29), R_IMM(0), R_VSRC(28)
    R4_V_PK_FMA_F16      %1, R_VSRC(%1), R_VSRC(45), R_VSRC(46)
%endmacro

%macro DOT_TILE_1TOK 4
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
    R4_DS_BPERMUTE_B32   28, 42, 24
    R4_DS_BPERMUTE_B32   29, 42, 25
    R4_DS_BPERMUTE_B32   30, 42, 26
    R4_DS_BPERMUTE_B32   31, 42, 27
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

    ; --- Geometry (Split-U: tgid_x = split_id * 16 + nb) ---
    R4_S_MOV_B32         21, S_TTMP9                ; s21 = tgid_x
    R4_S_AND_B32         15, 21, R_IMM(15)          ; s15 = nb (0..15)
    R4_S_LSHR_B32        41, 21, R_IMM(4)           ; s41 = split_id (0..S-1)
    R4_V_AND_B32_E32     1,  R_IMM(31), 0           ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2,  R_IMM(5),  0           ; v2 = wave (0..7)
    R4_V_READFIRSTLANE_B32 16, 2                    ; s16 = wave (0..7)

    R4_S_LOAD_B256       32, 0, 48                  ; ids, mask, slots, stride, n_tok
    R4_S_LOAD_B32        40, 0, 80                  ; s40 = split_u (S >= 1)
    R4_S_WAIT_KMCNT      0

    ; Precompute K=5 word byte offsets (v48..v50) and shifts (v51..v54) + m (v58)
    R4_V_MOV_B32_E32     32, R_IMM(11)
    R4_V_MUL_LO_U32      48, R_VSRC(1), R_IMM(40)
    R4_V_SUB_NC_U32_E32  48, R_VSRC(48), 32
    R4_V_LSHRREV_B32_E32 48, R_IMM(5), 48
    R4_V_MOV_B32_E32     33, R_IMM(39)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_V_CNDMASK_B32_E32 48, R_VSRC(48), 33         ; w0_idx

    R4_V_ADD_NC_U32_E32  49, R_IMM(1), 48
    R4_V_MOV_B32_E32     32, R_IMM(0)
    R4_V_CMP_EQ_U32_E32  R_IMM(39), 48
    R4_V_CNDMASK_B32_E32 49, R_VSRC(49), 32         ; w1_idx

    R4_V_ADD_NC_U32_E32  50, R_IMM(1), 49
    R4_V_CMP_EQ_U32_E32  R_IMM(39), 49
    R4_V_CNDMASK_B32_E32 50, R_VSRC(50), 32         ; w2_idx

    R4_V_LSHLREV_B32_E32 48, R_IMM(2), 48           ; off0
    R4_V_LSHLREV_B32_E32 49, R_IMM(2), 49           ; off1
    R4_V_LSHLREV_B32_E32 50, R_IMM(2), 50           ; off2

    R4_V_AND_B32_E32     58, R_IMM(3), 1            ; m = lane & 3
    R4_V_LSHLREV_B32_E32 32, R_IMM(3), 58           ; m8
    R4_V_SUB_NC_U32_E32  51, R_IMM(11), 32
    R4_V_AND_B32_E32     51, R_IMM(31), 51          ; sh0
    R4_V_SUB_NC_U32_E32  52, R_IMM(1),  32
    R4_V_AND_B32_E32     52, R_IMM(31), 52          ; sh1
    R4_V_SUB_NC_U32_E32  53, R_IMM(23), 32
    R4_V_AND_B32_E32     53, R_IMM(31), 53          ; sh2
    R4_V_SUB_NC_U32_E32  54, R_IMM(13), 32
    R4_V_AND_B32_E32     54, R_IMM(31), 54          ; sh3

    ; Common lane offsets
    R4_V_AND_B32_E32     5,  R_IMM(3), 1
    R4_V_LSHLREV_B32_E32 5,  R_IMM(2), 5
    R4_V_LSHLREV_B32_E32 6,  R_IMM(3), 1
    R4_S_LSHL_B32        21, 16, R_IMM(8)
    R4_V_ADD_NC_U32_E32  7,  21, 6
    R4_V_LSHLREV_B32_E32 40, R_IMM(4), 1
    R4_V_XOR_B32_E32     42, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 42, R_IMM(2),  42

    ; Constants
    R4_S_MOV_B32_LIT     24, 0x83DCD12D
    R4_V_MOV_B32_LIT     44, 0x64006400
    R4_V_MOV_B32_LIT     45, 0x1EEE1EEE
    R4_V_MOV_B32_LIT     46, 0xC931C931

    ; K=5, N=2048 -> 128 tiles/row * 160B = 20480B/row
    R4_S_MOV_B32_LIT     22, 20480
    R4_S_MOV_B32_LIT     23, 0x3DB504F3
    R4_S_MOV_B32_LIT     28, 256
    R4_S_MOV_B32_LIT     29, 512

    ; Precompute nb*1280 + wave*160 in s30
    R4_S_MOV_B32_LIT     21, 1280
    R4_S_MUL_I32         30, 15, 21
    R4_S_MOV_B32_LIT     21, 160
    R4_S_MUL_I32         21, 16, 21
    R4_S_ADD_CO_U32      30, 30, 21

    ; Zero final output accumulators v36..v39
    R4_V_MOV_B32_E32     36, R_IMM(0)
    R4_V_MOV_B32_E32     37, R_IMM(0)
    R4_V_MOV_B32_E32     38, R_IMM(0)
    R4_V_MOV_B32_E32     39, R_IMM(0)

    R4_S_MOV_B32         20, 41                     ; u = split_id, split_id+S, ...

.u_loop:
    R4_S_LSHL_B32        21, 20, R_IMM(2)
    R4_S_ADD_CO_U32      4,  32, 21
    R4_S_ADD_CO_CI_U32   5,  33, R_IMM(0)
    R4_S_LOAD_B32        12, 4,  0                  ; e
    R4_S_ADD_CO_U32      4,  34, 21
    R4_S_ADD_CO_CI_U32   5,  35, R_IMM(0)
    R4_S_LOAD_B32        13, 4,  0                  ; mask
    R4_S_ADD_CO_U32      4,  36, 21
    R4_S_ADD_CO_CI_U32   5,  37, R_IMM(0)
    R4_S_LOAD_B32        14, 4,  0                  ; slots
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     21, 0xFFFFFFFF
    R4_S_CMP_EQ_U32      12, 21
    R4_S_CBRANCH_SCC1    .u_done
    R4_S_CMP_EQ_U32      13, R_IMM(0)
    R4_S_CBRANCH_SCC1    .u_next

    R4_S_LOAD_B64        6,  0, 8
    R4_S_LOAD_B64        8,  0, 16
    R4_S_LOAD_B64        10, 0, 32
    R4_S_WAIT_KMCNT      0

    R4_S_MUL_I32         21, 12, 38
    R4_S_ADD_CO_U32      21, 21, 30
    R4_S_ADD_CO_U32      6,  6,  21
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    R4_S_LSHL_B32        21, 12, R_IMM(10)
    R4_S_ADD_CO_U32      8,  8,  21
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    R4_S_LSHL_B32        21, 16, R_IMM(2)
    R4_S_LSHR_B32        31, 14, 21
    R4_S_AND_B32         31, 31, R_IMM(15)

    R4_S_LSHL_B32        21, 16, R_IMM(14)
    R4_S_LSHL_B32        25, 31, R_IMM(11)
    R4_S_ADD_CO_U32      21, 21, 25
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

%assign _r 8
%rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         26, R_IMM(0)

.kb_loop:
    R4_S_BITCMP1_B32     13, 16
    R4_S_CBRANCH_SCC0    .skip_rot

    R4_GLOBAL_LOAD_B128  24, 40, 10, 0
    R4_GLOBAL_LOAD_B64   28, 6,  8,  0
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

    R4_V_MUL_F32_E32     24, 23, 24
    R4_V_MUL_F32_E32     25, 23, 25
    R4_V_MUL_F32_E32     26, 23, 26
    R4_V_MUL_F32_E32     27, 23, 27
    R4_V_CVT_PK_RTZ_F16_F32_E32 28, R_VSRC(24), 25
    R4_V_CVT_PK_RTZ_F16_F32_E32 29, R_VSRC(26), 27
    R4_DS_STORE_B64      7, 28, 0

.skip_rot:
    R4_GLOBAL_LOAD_B32   55, 48, 6, 0
    R4_GLOBAL_LOAD_B32   56, 49, 6, 0
    R4_GLOBAL_LOAD_B32   57, 50, 6, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_ADD_CO_U32      8,  8,  28
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 29
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_MOV_B32         27, R_IMM(0)
    R4_V_MOV_B32_E32     41, R_VSRC(5)

.kt_loop:
    R4_S_WAIT_LOADCNT    0

    R4_V_ALIGNBIT_B32    33, R_VSRC(55), R_VSRC(56), R_VSRC(51)
    DECODE_PAIR_K5       24, 33

    R4_V_CMP_EQ_U32_E32  R_IMM(1), 58
    R4_V_CNDMASK_B32_E32 32, R_VSRC(55), 56
    R4_V_CNDMASK_B32_E32 34, R_VSRC(56), 57
    R4_V_ALIGNBIT_B32    33, R_VSRC(32), R_VSRC(34), R_VSRC(52)
    DECODE_PAIR_K5       25, 33

    R4_V_CMP_EQ_U32_E32  R_IMM(2), 58
    R4_V_CNDMASK_B32_E32 32, R_VSRC(56), 55
    R4_V_CNDMASK_B32_E32 34, R_VSRC(57), 56
    R4_V_ALIGNBIT_B32    33, R_VSRC(32), R_VSRC(34), R_VSRC(53)
    DECODE_PAIR_K5       26, 33

    R4_V_ALIGNBIT_B32    33, R_VSRC(56), R_VSRC(57), R_VSRC(54)
    DECODE_PAIR_K5       27, 33

    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, R_IMM(8)
    R4_S_CBRANCH_SCC0    .no_tpf
    R4_GLOBAL_LOAD_B32   55, 48, 6, 0
    R4_GLOBAL_LOAD_B32   56, 49, 6, 0
    R4_GLOBAL_LOAD_B32   57, 50, 6, 0
.no_tpf:

%assign _t 0
%rep 8
    R4_S_BITCMP1_B32     13, R_IMM(_t)
    R4_S_CBRANCH_SCC0    .skip_dot_%[_t]
    R4_DS_LOAD_B32       30, 41, (_t * 256 + 0)
    R4_DS_LOAD_B32       31, 41, (_t * 256 + 16)
    R4_S_WAIT_DSCNT      0
    DOT_TILE_1TOK        (8 + _t), (16 + _t), 30, 31
.skip_dot_%[_t]:
%assign _t (_t + 1)
%endrep

    R4_V_ADD_NC_U32_E32  41, R_IMM(32), 41
    R4_S_CMP_LT_U32      27, R_IMM(8)
    R4_S_CBRANCH_SCC1    .kt_loop

    R4_S_BARRIER
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_CMP_LT_U32      26, R_IMM(4)
    R4_S_CBRANCH_SCC1    .kb_loop

    ; ========================================================================
    ; Expert Epilogue
    ; ========================================================================
%assign _t 0
%rep 8
    R4_S_BITCMP1_B32     13, R_IMM(_t)
    R4_S_CBRANCH_SCC0    .skip_red_%[_t]
    K_RED4_2             (8 + _t), (16 + _t)
.skip_red_%[_t]:
%assign _t (_t + 1)
%endrep

    R4_V_AND_B32_E32     28, R_IMM(3), 1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 28
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .lds_skip

    R4_V_LSHRREV_B32_E32 29, R_IMM(2), 1
    R4_S_LSHL_B32        21, 16, R_IMM(4)
    R4_V_ADD_NC_U32_E32  29, 21, 29
    R4_V_LSHLREV_B32_E32 29, R_IMM(2), 29

%assign _t 0
%rep 8
    R4_S_BITCMP1_B32     13, R_IMM(_t)
    R4_S_CBRANCH_SCC0    .skip_st_%[_t]
    R4_DS_STORE_B32      29, (8  + _t), (_t * 512 + 0)
    R4_DS_STORE_B32      29, (16 + _t), (_t * 512 + 32)
.skip_st_%[_t]:
%assign _t (_t + 1)
%endrep

.lds_skip:
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_BITCMP1_B32     13, 16
    R4_S_CBRANCH_SCC0    .u_barrier

    R4_S_LSHL_B32        21, 16, R_IMM(9)
    R4_V_ADD_NC_U32_E32  29, 21, 40
    R4_DS_LOAD_B32       24, 29, 0
    R4_DS_LOAD_B32       25, 29, 4
    R4_DS_LOAD_B32       26, 29, 8
    R4_DS_LOAD_B32       27, 29, 12
    R4_S_WAIT_DSCNT      0

    FWHT128_V24_27

    R4_S_LOAD_B64        4,  0, 24
    R4_S_LOAD_B64        10, 0, 40
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        21, 12, R_IMM(12)
    R4_S_LSHL_B32        25, 15, R_IMM(8)
    R4_S_ADD_CO_U32      21, 21, 25
    R4_S_ADD_CO_U32      4,  4,  21
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_GLOBAL_LOAD_B64   28, 6,  4, 0

    R4_S_LSHL_B32        21, 16, R_IMM(5)
    R4_S_LSHL_B32        25, 31, R_IMM(2)
    R4_S_ADD_CO_U32      21, 21, 25
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LOAD_B32        21, 10, 0
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHRREV_B32_E32 30, R_IMM(16), 28
    R4_V_LSHRREV_B32_E32 31, R_IMM(16), 29
    R4_V_CVT_F32_F16_E32 28, R_VSRC(28)
    R4_V_CVT_F32_F16_E32 30, R_VSRC(30)
    R4_V_CVT_F32_F16_E32 29, R_VSRC(29)
    R4_V_CVT_F32_F16_E32 31, R_VSRC(31)

    R4_V_MOV_B32_E32     32, 23
    R4_V_MUL_F32_E32     32, 21, 32
    R4_V_MUL_F32_E32     28, R_VSRC(32), 28
    R4_V_MUL_F32_E32     30, R_VSRC(32), 30
    R4_V_MUL_F32_E32     29, R_VSRC(32), 29
    R4_V_MUL_F32_E32     31, R_VSRC(32), 31

    R4_V_FMAC_F32_E32    36, R_VSRC(28), 24
    R4_V_FMAC_F32_E32    37, R_VSRC(30), 25
    R4_V_FMAC_F32_E32    38, R_VSRC(29), 26
    R4_V_FMAC_F32_E32    39, R_VSRC(31), 27

.u_barrier:
    R4_S_BARRIER
.u_next:
    R4_S_ADD_CO_U32      20, 20, 40                 ; u += split_u
    R4_S_CMP_LT_U32      20, R_IMM(64)
    R4_S_CBRANCH_SCC1    .u_loop

.u_done:
    R4_S_CMP_LT_U32      16, 39
    R4_S_CBRANCH_SCC0    .exit

    R4_S_LOAD_B64        4, 0, 0
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        21, 16, R_IMM(13)
    R4_S_LSHL_B32        25, 15, R_IMM(9)
    R4_S_ADD_CO_U32      21, 21, 25
    R4_S_LSHL_B32        25, 41, R_IMM(16)          ; split_id * 65536
    R4_S_ADD_CO_U32      21, 21, 25
    R4_S_ADD_CO_U32      4,  4,  21
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_GLOBAL_STORE_B128 40, 36, 4, 0

.exit:
    R4_S_ENDPGM
