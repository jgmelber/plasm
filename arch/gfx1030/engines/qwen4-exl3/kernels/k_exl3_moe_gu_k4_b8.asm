; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/kernels/k_exl3_moe_gu_k4_b8.asm - RDNA4 (gfx1201) Single-Read
; Deduplicated MoE Gate+Up+SwiGLU (EXL3 K=4, Layers 4..35)
;
; Kernarg (96B, matches EXL3_KERNEL_ABI.md Section 3):
;   +0x00: u64 out_f32           (f32[B, 8, 512], stride 16384/tok, 2048/slot)
;   +0x08: u64 gate_trellis_base (expert e at + e * stride_trellis)
;   +0x10: u64 up_trellis_base   (expert e at + e * stride_trellis)
;   +0x18: u64 gate_suh_base     (fp16[256, K], expert e at + e * K * 2)
;   +0x20: u64 gate_svh_base     (fp16[256, 512], expert e at + e * 1024)
;   +0x28: u64 up_suh_base       (fp16[256, K])
;   +0x30: u64 up_svh_base       (fp16[256, 512])
;   +0x38: u64 x_f32_base        (f32[B, K], unrotated ACT_CUR, stride K*4)
;   +0x40: u64 uniq_ids          (u32[64], 0xFFFFFFFF unused)
;   +0x48: u64 uniq_mask         (u32[64], 8-bit active token mask)
;   +0x50: u64 uniq_slots        (u32[64], 8x 4-bit nibbles)
;   +0x58: u32 stride_trellis    (bytes per expert trellis, e.g. 524288)
;   +0x5C: u32 K                 (2048)
;
; Launch: block_x = 256, grid_x = (64 * 4) * 256, lds_bytes = 4096
; VGPRs: 48 (v0..v47)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "exl3_isa.inc"

RDNA4_KERNEL_DESC 256, 96, 4096, 48, 0, 0x80
times (256 - 64) db 0

; Decode 2 consecutive mul1 codebook weights (K=4) from v_u -> v_dst (f16x2)
; Uses: s24 = 0x83DCD12D, v44 = 0x64006400, v45 = 0x1EEE1EEE, v46 = 0xC931C931
; Clobbers: v28, v29
%macro DECODE_PAIR_K4 2
    R4_V_LSHRREV_B32_E32 28, R_IMM(16), %2
    R4_V_BFE_U32         29, R_VSRC(%2), R_IMM(12), R_IMM(16)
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

; Scratch-safe FWHT128 on v24..v27 (uses v28..v35 only, preserves v8..v23 & v36..v39!)
; Requires v1 = lane (0..31), v42 = (lane ^ 16) * 4
%macro FWHT_DPP_SCRATCH 2           ; dpp_ctrl16, mask_imm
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
    ; Local 4-point butterfly
    R4_V_ADD_F32_E32     28, R_VSRC(24), 25
    R4_V_SUB_F32_E32     29, R_VSRC(24), 25
    R4_V_ADD_F32_E32     30, R_VSRC(26), 27
    R4_V_SUB_F32_E32     31, R_VSRC(26), 27
    R4_V_ADD_F32_E32     24, R_VSRC(28), 30
    R4_V_ADD_F32_E32     25, R_VSRC(29), 31
    R4_V_SUB_F32_E32     26, R_VSRC(28), 30
    R4_V_SUB_F32_E32     27, R_VSRC(29), 31
    ; DPP stages m = 1, 2, 4, 8
    FWHT_DPP_SCRATCH     0x00B1, 1
    FWHT_DPP_SCRATCH     0x004E, 2
    FWHT_DPP_SCRATCH     0x0164, 4
    FWHT_DPP_SCRATCH     0x0168, 8
    ; Stage m = 16 via bpermute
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

    ; --- Decode workgroup ID: u = tgid >> 2 (0..63), nb = tgid & 3 (0..3) ---
    R4_S_MOV_B32         2,  S_TTMP9
    R4_S_LSHR_B32        3,  2, R_IMM(2)            ; s3 = u (0..63)
    R4_S_AND_B32         15, 2, R_IMM(3)            ; s15 = nb (0..3)

    ; Load uniq_ids, uniq_mask, uniq_slots pointers (+0x40..+0x57) + stride_trellis, K (+0x58..+0x5F)
    R4_S_LOAD_B256       32, 0, 64                  ; s[32:33]=ids, s[34:35]=mask, s[36:37]=slots, s38=stride, s39=K
    R4_S_WAIT_KMCNT      0

    ; Fetch e = uniq_ids[u], mask = uniq_mask[u], slots = uniq_slots[u]
    R4_S_LSHL_B32        21, 3, R_IMM(2)            ; u * 4
    R4_S_ADD_CO_U32      32, 32, 21
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, 21
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      36, 36, 21
    R4_S_ADD_CO_CI_U32   37, 37, R_IMM(0)
    R4_S_LOAD_B32        12, 32, 0                  ; s12 = e
    R4_S_LOAD_B32        13, 34, 0                  ; s13 = mask
    R4_S_LOAD_B32        14, 36, 0                  ; s14 = slots
    R4_S_WAIT_KMCNT      0

    ; Early exit if e == 0xFFFFFFFF or mask == 0
    R4_S_MOV_B32_LIT     21, 0xFFFFFFFF
    R4_S_CMP_EQ_U32      12, 21
    R4_S_CBRANCH_SCC1    .exit
    R4_S_CMP_EQ_U32      13, R_IMM(0)
    R4_S_CBRANCH_SCC1    .exit

    ; --- Lane & wave geometry ---
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0            ; v2 = wave (0..7)
    R4_V_READFIRSTLANE_B32 16, 2                    ; s16 = wave (0..7)

    R4_S_LSHR_B32        17, 39, R_IMM(7)           ; s17 = K_blocks = K / 128
    R4_S_MOV_B32         18, 38                     ; s18 = stride_trellis
    R4_S_MOV_B32         19, 39                     ; s19 = K

    ; Precompute constant lane offsets
    R4_V_LSHLREV_B32_E32 3,  R_IMM(2), 1            ; v3 = lane * 4 (trellis off)
    R4_V_ADD_NC_U32_E32  4,  R_IMM(31), 1
    R4_V_AND_B32_E32     4,  R_IMM(31), 4
    R4_V_LSHLREV_B32_E32 4,  R_IMM(2), 4            ; v4 = ((lane + 31) & 31) * 4
    R4_V_AND_B32_E32     5,  R_IMM(3), 1
    R4_V_LSHLREV_B32_E32 5,  R_IMM(2), 5            ; v5 = (lane & 3) * 4 (LDS xh read base)
    R4_V_LSHLREV_B32_E32 6,  R_IMM(3), 1            ; v6 = lane * 8 (suh/svh load off)
    R4_S_LSHL_B32        21, 16, R_IMM(8)           ; wave * 256
    R4_V_ADD_NC_U32_E32  7,  21, 6                  ; v7 = wave * 256 + lane * 8 (LDS xh store)
    R4_V_LSHLREV_B32_E32 40, R_IMM(4), 1            ; v40 = lane * 16 (x_f32 / out_f32 off)
    R4_V_XOR_B32_E32     42, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 42, R_IMM(2),  42          ; v42 = (lane ^ 16) * 4 (FWHT m=16)

    ; Constants for mul1 decode
    R4_S_MOV_B32_LIT     24, 0x83DCD12D
    R4_V_MOV_B32_LIT     44, 0x64006400
    R4_V_MOV_B32_LIT     45, 0x1EEE1EEE
    R4_V_MOV_B32_LIT     46, 0xC931C931

    ; Useful scalar constants
    R4_S_MOV_B32_LIT     22, 4096                   ; s22 = k_stride_bytes = 32 * 128 = 4096
    R4_S_MOV_B32_LIT     23, 0x3DB504F3             ; s23 = kHadScale = 1/sqrt(128)
    R4_S_MOV_B32_LIT     28, 256                    ; s28 = 256 (suh kb step)
    R4_S_MOV_B32_LIT     29, 512                    ; s29 = 512 (x_f32 kb step)

    ; Precompute expert byte offsets:
    ;   s30 = e * stride_trellis + nb * 1024 + wave * 128
    ;   s31 = e * K * 2 (suh expert byte offset)
    R4_S_MUL_I32         30, 12, 18                 ; e * stride_trellis
    R4_S_LSHL_B32        21, 15, R_IMM(10)          ; nb * 1024
    R4_S_ADD_CO_U32      30, 30, 21
    R4_S_LSHL_B32        21, 16, R_IMM(7)           ; wave * 128
    R4_S_ADD_CO_U32      30, 30, 21
    R4_S_LSHL_B32        21, 19, R_IMM(1)           ; K * 2
    R4_S_MUL_I32         31, 12, 21                 ; e * K * 2

    R4_S_MOV_B32         20, R_IMM(0)               ; s20 = pass (0 = gate, 1 = up)

    ; ========================================================================
    ; Shared Pass Loop: pass=0 (gate -> SiLU in v36..v39), pass=1 (up * SiLU -> out)
    ; ========================================================================
.pass_start:
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    .load_up_ptrs

    ; Pass 0: load gate_trellis (+0x08), gate_suh (+0x18), x_f32 (+0x38)
    R4_S_LOAD_B64        6,  0, 8
    R4_S_LOAD_B64        8,  0, 24
    R4_S_LOAD_B64        10, 0, 56
    R4_S_BRANCH          .ptrs_ready

.load_up_ptrs:
    ; Pass 1: load up_trellis (+0x10), up_suh (+0x28), x_f32 (+0x38)
    R4_S_LOAD_B64        6,  0, 16
    R4_S_LOAD_B64        8,  0, 40
    R4_S_LOAD_B64        10, 0, 56

.ptrs_ready:
    R4_S_WAIT_KMCNT      0

    ; Advance T_ptr by s30, suh_ptr by s31, x_f32_ptr by wave * K * 4
    R4_S_ADD_CO_U32      6,  6,  30
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  31
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_LSHL_B32        21, 19, R_IMM(2)           ; K * 4
    R4_S_MUL_I32         21, 16, 21                 ; wave * K * 4
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Zero 16 accumulators: v8..v23
%assign _r 8
%rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         26, R_IMM(0)               ; s26 = kb = 0 .. K/128 - 1

    ; ========================================================================
    ; Outer K-block loop: on-the-fly H_128(x[t] * suh) for active tokens -> LDS
    ; ========================================================================
.kb_loop:
    ; If wave t is active in uniq_mask, compute x_h[t, kb*128..+127] -> LDS[t*256]
    R4_S_BITCMP1_B32     13, 16
    R4_S_CBRANCH_SCC0    .skip_rot

    R4_GLOBAL_LOAD_B128  24, 40, 10, 0              ; v[24:27] = x_f32[t, kb*128 + 4*lane + 0..3]
    R4_GLOBAL_LOAD_B64   28, 6,  8,  0              ; v[28:29] = suh[e, kb*128 + 4*lane + 0..3]
    R4_S_WAIT_LOADCNT    0

    ; Unpack suh -> f32 and multiply
    R4_V_LSHRREV_B32_E32 30, R_IMM(16), 28          ; s1
    R4_V_LSHRREV_B32_E32 31, R_IMM(16), 29          ; s3
    R4_V_CVT_F32_F16_E32 28, R_VSRC(28)             ; s0
    R4_V_CVT_F32_F16_E32 30, R_VSRC(30)             ; s1
    R4_V_CVT_F32_F16_E32 29, R_VSRC(29)             ; s2
    R4_V_CVT_F32_F16_E32 31, R_VSRC(31)             ; s3

    R4_V_MUL_F32_E32     24, R_VSRC(28), 24
    R4_V_MUL_F32_E32     25, R_VSRC(30), 25
    R4_V_MUL_F32_E32     26, R_VSRC(29), 26
    R4_V_MUL_F32_E32     27, R_VSRC(31), 27

    ; Register-only FWHT128 on v24..v27 (preserves v8..v23 & v36..v39!)
    FWHT128_V24_27

    ; Scale by kHadScale and pack to fp16x2 -> store to LDS[wave*256 + lane*8]
    R4_V_MUL_F32_E32     24, 23, 24
    R4_V_MUL_F32_E32     25, 23, 25
    R4_V_MUL_F32_E32     26, 23, 26
    R4_V_MUL_F32_E32     27, 23, 27
    R4_V_CVT_PK_RTZ_F16_F32_E32 28, R_VSRC(24), 25
    R4_V_CVT_PK_RTZ_F16_F32_E32 29, R_VSRC(26), 27
    R4_DS_STORE_B64      7, 28, 0

.skip_rot:
    ; Prefetch first 2 trellis tiles (v47=kt0, v43=kt1) while syncing LDS!
    R4_GLOBAL_LOAD_B32   47, 3, 6, 0
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_GLOBAL_LOAD_B32   43, 3, 6, 0
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Advance suh_ptr += 256, x_f32_ptr += 512 for next kb
    R4_S_ADD_CO_U32      8,  8,  28
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 29
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Inner loop: 4 pairs of K-tiles (8 tiles total, double-buffered v47/v43!)
    R4_S_MOV_B32         27, R_IMM(0)
    R4_V_MOV_B32_E32     41, R_VSRC(5)              ; v41 = LDS read addr

.kt_loop:
    ; --- Tile A (v47) ---
    R4_S_WAIT_LOADCNT    1
    R4_DS_BPERMUTE_B32   32, 4, 47                  ; v32 = w0
    R4_S_WAIT_DSCNT      0

    R4_V_ALIGNBIT_B32    33, R_VSRC(32), R_VSRC(47), R_IMM(12)
    DECODE_PAIR_K4       24, 33
    R4_V_ALIGNBIT_B32    33, R_VSRC(32), R_VSRC(47), R_IMM(4)
    DECODE_PAIR_K4       25, 33
    R4_V_LSHLREV_B32_E32 33, R_IMM(4),   47
    DECODE_PAIR_K4       26, 33
    R4_V_LSHLREV_B32_E32 33, R_IMM(12),  47
    DECODE_PAIR_K4       27, 33

    R4_S_CMP_LT_U32      27, R_IMM(3)
    R4_S_CBRANCH_SCC0    .no_tpf_a
    R4_GLOBAL_LOAD_B32   47, 3, 6, 0
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
.no_tpf_a:

%assign _t 0
%rep 8
    R4_S_BITCMP1_B32     13, R_IMM(_t)
    R4_S_CBRANCH_SCC0    .skip_dota_%[_t]
    R4_DS_LOAD_B32       30, 41, (_t * 256 + 0)
    R4_DS_LOAD_B32       31, 41, (_t * 256 + 16)
    R4_S_WAIT_DSCNT      0
    DOT_TILE_1TOK        (8 + _t), (16 + _t), 30, 31
.skip_dota_%[_t]:
%assign _t (_t + 1)
%endrep

    R4_V_ADD_NC_U32_E32  41, R_IMM(32), 41

    ; --- Tile B (v43) ---
    R4_S_CMP_LT_U32      27, R_IMM(3)
    R4_S_CBRANCH_SCC0    .wait_b0
    R4_S_WAIT_LOADCNT    1
    R4_S_BRANCH          .wait_b_ok
.wait_b0:
    R4_S_WAIT_LOADCNT    0
.wait_b_ok:
    R4_DS_BPERMUTE_B32   32, 4, 43                  ; v32 = w0
    R4_S_WAIT_DSCNT      0

    R4_V_ALIGNBIT_B32    33, R_VSRC(32), R_VSRC(43), R_IMM(12)
    DECODE_PAIR_K4       24, 33
    R4_V_ALIGNBIT_B32    33, R_VSRC(32), R_VSRC(43), R_IMM(4)
    DECODE_PAIR_K4       25, 33
    R4_V_LSHLREV_B32_E32 33, R_IMM(4),   43
    DECODE_PAIR_K4       26, 33
    R4_V_LSHLREV_B32_E32 33, R_IMM(12),  43
    DECODE_PAIR_K4       27, 33

    R4_S_CMP_LT_U32      27, R_IMM(3)
    R4_S_CBRANCH_SCC0    .no_tpf_b
    R4_GLOBAL_LOAD_B32   43, 3, 6, 0
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
.no_tpf_b:

%assign _t 0
%rep 8
    R4_S_BITCMP1_B32     13, R_IMM(_t)
    R4_S_CBRANCH_SCC0    .skip_dotb_%[_t]
    R4_DS_LOAD_B32       30, 41, (_t * 256 + 0)
    R4_DS_LOAD_B32       31, 41, (_t * 256 + 16)
    R4_S_WAIT_DSCNT      0
    DOT_TILE_1TOK        (8 + _t), (16 + _t), 30, 31
.skip_dotb_%[_t]:
%assign _t (_t + 1)
%endrep

    R4_V_ADD_NC_U32_E32  41, R_IMM(32), 41
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, R_IMM(4)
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

    ; ========================================================================
    ; Epilogue 2: active wave t -> FWHT128 + kHadScale * svh -> SiLU or store
    ; ========================================================================
    R4_S_BITCMP1_B32     13, 16
    R4_S_CBRANCH_SCC0    .after_epilogue

    ; Load 4 cols for token t = wave into v24..v27
    R4_S_LSHL_B32        21, 16, R_IMM(9)           ; wave * 512
    R4_V_ADD_NC_U32_E32  29, 21, 40                 ; wave * 512 + lane * 16
    R4_DS_LOAD_B32       24, 29, 0
    R4_DS_LOAD_B32       25, 29, 4
    R4_DS_LOAD_B32       26, 29, 8
    R4_DS_LOAD_B32       27, 29, 12
    R4_S_WAIT_DSCNT      0

    FWHT128_V24_27

    ; Load svh_base (gate: +0x20, up: +0x30) + e * 1024 + nb * 256
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ld_up_svh
    R4_S_LOAD_B64        4, 0, 32                   ; gate_svh_base
    R4_S_BRANCH          .svh_loaded
.ld_up_svh:
    R4_S_LOAD_B64        4, 0, 48                   ; up_svh_base
.svh_loaded:
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        21, 12, R_IMM(10)          ; e * 1024
    R4_S_LSHL_B32        25, 15, R_IMM(8)           ; nb * 256
    R4_S_ADD_CO_U32      21, 21, 25
    R4_S_ADD_CO_U32      4,  4,  21
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_GLOBAL_LOAD_B64   28, 6,  4, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHRREV_B32_E32 30, R_IMM(16), 28
    R4_V_LSHRREV_B32_E32 31, R_IMM(16), 29
    R4_V_CVT_F32_F16_E32 28, R_VSRC(28)
    R4_V_CVT_F32_F16_E32 30, R_VSRC(30)
    R4_V_CVT_F32_F16_E32 29, R_VSRC(29)
    R4_V_CVT_F32_F16_E32 31, R_VSRC(31)

    R4_V_MUL_F32_E32     24, 23, 24
    R4_V_MUL_F32_E32     25, 23, 25
    R4_V_MUL_F32_E32     26, 23, 26
    R4_V_MUL_F32_E32     27, 23, 27
    R4_V_MUL_F32_E32     24, R_VSRC(28), 24
    R4_V_MUL_F32_E32     25, R_VSRC(30), 25
    R4_V_MUL_F32_E32     26, R_VSRC(29), 26
    R4_V_MUL_F32_E32     27, R_VSRC(31), 27

    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    .do_up_store

    ; Pass 0: compute SiLU(v24..v27) -> save in v36..v39!
    ; SiLU(g) = g / (1 + 2^(-g * log2(e))), -log2(e) = 0xBFB8AA3B
    R4_S_MOV_B32_LIT     21, 0xBFB8AA3B
%assign _k 0
%rep 4
    R4_V_MUL_F32_E32     32, 21, (24 + _k)
    R4_V_EXP_F32_E32     32, R_VSRC(32)
    R4_V_ADD_F32_E32     32, R_F1, 32
    R4_V_RCP_F32_E32     32, R_VSRC(32)
    R4_V_MUL_F32_E32     (36 + _k), R_VSRC(24 + _k), 32
%assign _k (_k + 1)
%endrep
    R4_S_BRANCH          .after_epilogue

.do_up_store:
    ; Pass 1: out = SiLU(gate) * up -> v24..v27
    R4_V_MUL_F32_E32     24, R_VSRC(36), 24
    R4_V_MUL_F32_E32     25, R_VSRC(37), 25
    R4_V_MUL_F32_E32     26, R_VSRC(38), 26
    R4_V_MUL_F32_E32     27, R_VSRC(39), 27

    ; Load out_f32 (+0x00), compute offset = wave*16384 + slot_wave*2048 + nb*512
    R4_S_LOAD_B64        4, 0, 0
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        21, 16, R_IMM(2)           ; wave * 4
    R4_S_LSHR_B32        21, 14, 21                 ; slots >> (wave * 4)
    R4_S_AND_B32         21, 21, R_IMM(15)          ; slot_wave (0..7)
    R4_S_LSHL_B32        21, 21, R_IMM(11)          ; slot_wave * 2048
    R4_S_LSHL_B32        25, 16, R_IMM(14)          ; wave * 16384
    R4_S_ADD_CO_U32      21, 21, 25
    R4_S_LSHL_B32        25, 15, R_IMM(9)           ; nb * 512
    R4_S_ADD_CO_U32      21, 21, 25
    R4_S_ADD_CO_U32      4,  4,  21
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_GLOBAL_STORE_B128 40, 24, 4, 0

.after_epilogue:
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    .exit
    ; Barrier before Pass 1 reuses LDS!
    R4_S_BARRIER
    R4_S_MOV_B32         20, R_IMM(1)
    R4_S_BRANCH          .pass_start

.exit:
    R4_S_ENDPGM
