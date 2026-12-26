; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/kernels/k_exl3_i8_moe_gu_k4_b16.asm - RDNA4 (gfx1201) Single-Read
; Deduplicated MoE Gate+Up+SwiGLU (EXL3-INT8 K=4, B=1..16 Full-WMMA,
; mul24 = 0x00DCD12D, v_wmma_i32_16x16x16_iu8, all 16 WMMA rows live!)
;
; Kernarg (96B, identical ABI to k_exl3_i8_moe_gu_k4_b8.asm):
;   +0x00: u64 out_f32           (f32[16, 8, 512], stride 16384/tok, 2048/slot)
;   +0x08: u64 gate_trellis_base
;   +0x10: u64 up_trellis_base
;   +0x18: u64 gate_suh_base
;   +0x20: u64 gate_svh_base
;   +0x28: u64 up_suh_base
;   +0x30: u64 up_svh_base
;   +0x38: u64 x_f32_base        (f32[16, K])
;   +0x40: u64 uniq_ids          (u32[128], 0xFFFFFFFF for unused)
;   +0x48: u64 uniq_mask         (u32[128], 16-bit active token mask)
;   +0x50: u64 uniq_slots        (u32[128] slots_lo [tok 0..7] + u32[128] slots_hi [tok 8..15] at +512)
;   +0x58: u32 stride_trellis    (524288)
;   +0x5C: u32 K                 (2048)
;
; Launch: block_x = 256, grid_x = (128 * 4) * 256, lds_bytes = 8192
; VGPRs: 48 (v0..v47)
;   - Pass 0 silu(gate) for tok=wave saved in v36..v39;
;   - Pass 0 silu(gate) for tok=wave+8 saved in v0, v2, v33, v35 (zero extra VGPRs!)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "exl3_isa.inc"

RDNA4_KERNEL_DESC 256, 96, 8192, 48, 0, 0x80
times (256 - 64) db 0

; Decode Quad 0 -> v24 and extract Quad 1 states (v29,v28,v30,v31). After this, v_w0 & v_w1 are dead!
; Uses: s24 = 0x00DCD12D, s40 = 515, s44 = 0x00000400, s45 = 0x05040100, s49 = 0xFFFF
%macro DECODE_K4_HEAD 2             ; v_w0, v_w1
    R4_V_ALIGNBIT_B32    28, R_VSRC(%1), R_VSRC(%2), R_IMM(12)
    R4_V_ALIGNBIT_B32    30, R_VSRC(%1), R_VSRC(%2), R_IMM(4)
    R4_V_LSHRREV_B32_E32 29, R_IMM(16), 28
    R4_V_BFE_U32         28, R_VSRC(28), R_IMM(12), R_IMM(16)
    R4_V_LSHRREV_B32_E32 30, R_IMM(16), 30
    R4_V_LSHRREV_B32_E32 31, R_IMM(16), %2
    R4_V_MUL_U32_U24_E32 29, 24, 29
    R4_V_MUL_U32_U24_E32 28, 24, 28
    R4_V_MUL_U32_U24_E32 30, 24, 30
    R4_V_MUL_U32_U24_E32 31, 24, 31
    R4_V_SAD_U8          29, R_VSRC(29), R_IMM(0), 40
    R4_V_SAD_U8          28, R_VSRC(28), R_IMM(0), 40
    R4_V_SAD_U8          30, R_VSRC(30), R_IMM(0), 40
    R4_V_SAD_U8          31, R_VSRC(31), R_IMM(0), 40
    R4_V_LSHRREV_B32_E32 29, R_IMM(2), 29
    R4_V_LSHRREV_B32_E32 28, R_IMM(2), 28
    R4_V_LSHRREV_B32_E32 30, R_IMM(2), 30
    R4_V_LSHRREV_B32_E32 31, R_IMM(2), 31
    R4_V_PERM_B32        28, R_VSRC(28), R_VSRC(29), 44
    R4_V_PERM_B32        30, R_VSRC(31), R_VSRC(30), 44
    R4_V_PERM_B32        24, R_VSRC(30), R_VSRC(28), 45

    R4_V_BFE_U32         29, R_VSRC(%2), R_IMM(12), R_IMM(16)
    R4_V_BFE_U32         28, R_VSRC(%2), R_IMM(8),  R_IMM(16)
    R4_V_BFE_U32         30, R_VSRC(%2), R_IMM(4),  R_IMM(16)
    R4_V_AND_B32_E32     31, 49, %2
%endmacro

%macro DECODE_K4_TAIL 0
    R4_V_MUL_U32_U24_E32 29, 24, 29
    R4_V_MUL_U32_U24_E32 28, 24, 28
    R4_V_MUL_U32_U24_E32 30, 24, 30
    R4_V_MUL_U32_U24_E32 31, 24, 31
    R4_V_SAD_U8          29, R_VSRC(29), R_IMM(0), 40
    R4_V_SAD_U8          28, R_VSRC(28), R_IMM(0), 40
    R4_V_SAD_U8          30, R_VSRC(30), R_IMM(0), 40
    R4_V_SAD_U8          31, R_VSRC(31), R_IMM(0), 40
    R4_V_LSHRREV_B32_E32 29, R_IMM(2), 29
    R4_V_LSHRREV_B32_E32 28, R_IMM(2), 28
    R4_V_LSHRREV_B32_E32 30, R_IMM(2), 30
    R4_V_LSHRREV_B32_E32 31, R_IMM(2), 31
    R4_V_PERM_B32        28, R_VSRC(28), R_VSRC(29), 44
    R4_V_PERM_B32        30, R_VSRC(31), R_VSRC(30), 44
    R4_V_PERM_B32        25, R_VSRC(30), R_VSRC(28), 45
%endmacro

%macro FWHT_DPP_SCRATCH 2
    R4_V_LSHLREV_B32_E32 34, R_IMM(%2), 1
%if %2 != 31
    R4_V_AND_B32_E32     34, 47, 34
%endif
    R4_V_XOR_B32_E32     28, R_VSRC(34), 24
    R4_V_XOR_B32_E32     29, R_VSRC(34), 25
    R4_V_XOR_B32_E32     30, R_VSRC(34), 26
    R4_V_XOR_B32_E32     31, R_VSRC(34), 27
    R4_V_ADD_F32_DPP     24, 24, 28, %1
    R4_V_ADD_F32_DPP     25, 25, 29, %1
    R4_V_ADD_F32_DPP     26, 26, 30, %1
    R4_V_ADD_F32_DPP     27, 27, 31, %1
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
    FWHT_DPP_SCRATCH     0x00B1, 31
    FWHT_DPP_SCRATCH     0x004E, 30
    FWHT_DPP_SCRATCH     0x0164, 29
    FWHT_DPP_SCRATCH     0x0168, 28
    R4_DS_BPERMUTE_B32   28, 42, 24
    R4_DS_BPERMUTE_B32   29, 42, 25
    R4_DS_BPERMUTE_B32   30, 42, 26
    R4_DS_BPERMUTE_B32   31, 42, 27
    R4_V_LSHLREV_B32_E32 34, R_IMM(27), 1
    R4_V_AND_B32_E32     34, 47, 34
    R4_V_XOR_B32_E32     24, R_VSRC(34), 24
    R4_V_XOR_B32_E32     25, R_VSRC(34), 25
    R4_V_XOR_B32_E32     26, R_VSRC(34), 26
    R4_V_XOR_B32_E32     27, R_VSRC(34), 27
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     24, R_VSRC(28), 24
    R4_V_ADD_F32_E32     25, R_VSRC(29), 25
    R4_V_ADD_F32_E32     26, R_VSRC(30), 26
    R4_V_ADD_F32_E32     27, R_VSRC(31), 27
%endmacro

%macro QUANT_STORE_LDS_MOE 2        ; amax_off, qx_off
    R4_V_AND_B32_E32     28, 41, 24
    R4_V_AND_B32_E32     29, 41, 25
    R4_V_AND_B32_E32     30, 41, 26
    R4_V_AND_B32_E32     31, 41, 27
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 29
    R4_V_MAX_NUM_F32_E32 30, R_VSRC(30), 31
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 30
    R4_V_MAX_NUM_F32_DPP 28, 28, 28, 0x00B1
    R4_V_MAX_NUM_F32_DPP 28, 28, 28, 0x004E
    R4_V_MAX_NUM_F32_DPP 28, 28, 28, 0x0164
    R4_V_MAX_NUM_F32_DPP 28, 28, 28, 0x0168
    R4_DS_BPERMUTE_B32   29, 42, 28
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 29
    R4_V_MAX_NUM_F32_E32 28, 43, 28

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 23, S_VCC_LO
    R4_DS_STORE_B32      44, 28, %1
    R4_S_MOV_B32         S_EXEC_LO, 23

    R4_V_RCP_F32_E32     29, R_VSRC(28)
    R4_V_MUL_F32_E32     29, 42, 29
    R4_V_MUL_F32_E32     24, R_VSRC(29), 24
    R4_V_MUL_F32_E32     25, R_VSRC(29), 25
    R4_V_MUL_F32_E32     26, R_VSRC(29), 26
    R4_V_MUL_F32_E32     27, R_VSRC(29), 27
    R4_V_RNDNE_F32_E32   24, R_VSRC(24)
    R4_V_RNDNE_F32_E32   25, R_VSRC(25)
    R4_V_RNDNE_F32_E32   26, R_VSRC(26)
    R4_V_RNDNE_F32_E32   27, R_VSRC(27)
    R4_V_CVT_I32_F32_E32 24, R_VSRC(24)
    R4_V_CVT_I32_F32_E32 25, R_VSRC(25)
    R4_V_CVT_I32_F32_E32 26, R_VSRC(26)
    R4_V_CVT_I32_F32_E32 27, R_VSRC(27)
    R4_V_PERM_B32        30, R_VSRC(25), R_VSRC(24), 44
    R4_V_PERM_B32        31, R_VSRC(27), R_VSRC(26), 44
    R4_V_PERM_B32        30, R_VSRC(31), R_VSRC(30), 45
    R4_DS_STORE_B32      7,  30, %2
%endmacro

    ; --- Decode workgroup ID: u = tgid >> 2 (0..127), nb = tgid & 3 (0..3) ---
    R4_S_MOV_B32         2,  S_TTMP9
    R4_S_LSHR_B32        3,  2, R_IMM(2)
    R4_S_AND_B32         15, 2, R_IMM(3)

    R4_S_LOAD_B256       32, 0, 64                  ; s[32:33]=u_ids, s[34:35]=u_mask, s[36:37]=u_slots, s38=stride, s39=K
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        21, 3, R_IMM(2)
    R4_S_ADD_CO_U32      32, 32, 21
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, 21
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      36, 36, 21
    R4_S_ADD_CO_CI_U32   37, 37, R_IMM(0)
    R4_S_LOAD_B32        12, 32, 0                  ; s12 = e
    R4_S_LOAD_B32        13, 34, 0                  ; s13 = mask (16-bit!)
    R4_S_LOAD_B32        14, 36, 0                  ; s14 = slots_lo (tok 0..7)
    R4_S_LOAD_B32        52, 36, 512                ; s52 = slots_hi (tok 8..15)
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     21, 0xFFFFFFFF
    R4_S_CMP_EQ_U32      12, 21
    R4_S_CBRANCH_SCC1    .exit
    R4_S_CMP_EQ_U32      13, R_IMM(0)
    R4_S_CBRANCH_SCC1    .exit

    ; --- Lane & wave geometry (v0, v2 freed immediately after this!) ---
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0            ; v2 = wave (0..7)
    R4_V_READFIRSTLANE_B32 16, 2                    ; s16 = wave (0..7)
    R4_S_ADD_CO_U32      50, 16, R_IMM(8)           ; s50 = wave + 8 (8..15)

    R4_S_LSHR_B32        17, 39, R_IMM(7)           ; s17 = K / 128
    R4_S_MOV_B32         18, 38                     ; s18 = stride_trellis
    R4_S_MOV_B32         19, 39                     ; s19 = K

    ; Precompute constant lane offsets
    R4_V_LSHLREV_B32_E32 3,  R_IMM(2), 1            ; v3 = lane * 4
    R4_V_ADD_NC_U32_E32  4,  R_IMM(31), 1
    R4_V_AND_B32_E32     4,  R_IMM(31), 4
    R4_V_LSHLREV_B32_E32 4,  R_IMM(2), 4            ; v4 = ((lane + 31) & 31) * 4

    ; v5 = WMMA A LDS load base: (lane & 15) * 16 + (lane >> 4) * 8 (ALL 16 rows live!)
    R4_V_AND_B32_E32     5,  R_IMM(15), 1
    R4_V_LSHLREV_B32_E32 5,  R_IMM(4), 5
    R4_V_LSHRREV_B32_E32 28, R_IMM(4), 1
    R4_V_LSHLREV_B32_E32 29, R_IMM(3), 28
    R4_V_ADD_NC_U32_E32  5,  R_VSRC(5), 29

    ; v45 = LDS amax load addr: (lane >> 4) * 32 (+ buf via XOR 4096)
    R4_V_LSHLREV_B32_E32 45, R_IMM(5), 28

    R4_V_LSHLREV_B32_E32 6,  R_IMM(3), 1            ; v6 = lane * 8 (suh/svh b64 off)

    ; v7 = LDS qx store addr: (lane >> 2) * 256 + wave * 16 + (lane & 3) * 4
    R4_V_LSHRREV_B32_E32 7,  R_IMM(2), 1
    R4_V_LSHLREV_B32_E32 7,  R_IMM(8), 7
    R4_S_LSHL_B32        21, 16, R_IMM(4)
    R4_V_ADD_NC_U32_E32  7,  21, 7
    R4_V_AND_B32_E32     28, R_IMM(3), 1
    R4_V_LSHLREV_B32_E32 28, R_IMM(2), 28
    R4_V_ADD_NC_U32_E32  7,  R_VSRC(7), 28

    ; v44 = LDS scale store addr: 2048 + wave * 4
    R4_S_LSHL_B32        21, 16, R_IMM(2)
    R4_V_MOV_B32_LIT     28, 2048
    R4_V_ADD_NC_U32_E32  44, 21, 28

    R4_V_LSHLREV_B32_E32 40, R_IMM(4), 1            ; v40 = lane * 16
    R4_V_XOR_B32_E32     42, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 42, R_IMM(2),  42          ; v42 = (lane ^ 16) * 4

    ; Constants
    R4_S_MOV_B32_LIT     24, 0x00DCD12D
    R4_S_MOV_B32_LIT     22, 4096                   ; k_stride_bytes = 32 * 128
    R4_S_MOV_B32_LIT     28, 256                    ; suh kb step
    R4_S_MOV_B32_LIT     29, 512                    ; x_f32 kb step
    R4_S_MOV_B32_LIT     40, 515                    ; 3 + (128 << 2)
    R4_S_MOV_B32_LIT     41, 0x7FFFFFFF             ; abs mask
    R4_S_MOV_B32_LIT     42, 0x42FDFF7D             ; 126.999f
    R4_S_MOV_B32_LIT     43, 0x2B8CBCCC             ; 1e-12f
    R4_S_MOV_B32_LIT     44, 0x00000400             ; perm0
    R4_S_MOV_B32_LIT     45, 0x05040100             ; perm1
    R4_S_MOV_B32_LIT     46, 256                    ; LDS kt_sub stride (256B for B=16!)
    R4_S_MOV_B32_LIT     47, 0x80000000             ; FP32 sign bit mask
    R4_S_MOV_B32_LIT     48, 4096                   ; LDS double-buffer flip mask
    R4_S_MOV_B32_LIT     49, 0xFFFF                 ; 16-bit mask for st7

    R4_S_MUL_I32         30, 12, 18
    R4_S_LSHL_B32        21, 15, R_IMM(10)
    R4_S_ADD_CO_U32      30, 30, 21
    R4_S_LSHL_B32        21, 16, R_IMM(7)
    R4_S_ADD_CO_U32      30, 30, 21
    R4_S_LSHL_B32        21, 19, R_IMM(1)
    R4_S_MUL_I32         31, 12, 21

    R4_S_MOV_B32         20, R_IMM(0)               ; pass = 0 (gate), 1 (up)

.pass_start:
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    .load_up_ptrs

    R4_S_LOAD_B64        6,  0, 8
    R4_S_LOAD_B64        8,  0, 24
    R4_S_LOAD_B64        10, 0, 56
    R4_S_BRANCH          .ptrs_ready

.load_up_ptrs:
    R4_S_LOAD_B64        6,  0, 16
    R4_S_LOAD_B64        8,  0, 40
    R4_S_LOAD_B64        10, 0, 56

.ptrs_ready:
    R4_S_WAIT_KMCNT      0

    R4_S_ADD_CO_U32      6,  6,  30
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  31
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_LSHL_B32        21, 19, R_IMM(2)           ; K * 4
    R4_S_MUL_I32         25, 16, 21
    R4_S_ADD_CO_U32      10, 10, 25                 ; s[10:11] = x_f32[wave]
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LSHL_B32        25, 21, R_IMM(3)           ; 8 * K * 4
    R4_S_ADD_CO_U32      54, 10, 25                 ; s[54:55] = x_f32[wave + 8]
    R4_S_ADD_CO_CI_U32   55, 11, R_IMM(0)

    ; Zero 8 outer FP32 accumulators: v8..v15
%assign _r 8
%rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         26, R_IMM(0)

.kb_loop:
    ; --- Sub-pass 0: tok = wave (0..7) + trellis prefetch (v47=kt0, v43=kt1) ---
    R4_S_BITCMP1_B32     13, 16
    R4_S_CBRANCH_SCC0    .skip_rot_lo

    R4_GLOBAL_LOAD_B128  24, 40, 10, 0
    R4_GLOBAL_LOAD_B64   28, 6,  8,  0
    R4_GLOBAL_LOAD_B32   47, 3,  6,  0
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_GLOBAL_LOAD_B32   43, 3,  6,  0
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_WAIT_LOADCNT    2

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
    QUANT_STORE_LDS_MOE  0, 0
    R4_S_BRANCH          .check_rot_hi

.skip_rot_lo:
    R4_GLOBAL_LOAD_B32   47, 3, 6, 0
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_GLOBAL_LOAD_B32   43, 3, 6, 0
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

.check_rot_hi:
    ; --- Sub-pass 1: tok = wave + 8 (8..15) ---
    R4_S_BITCMP1_B32     13, 50
    R4_S_CBRANCH_SCC0    .after_rot

    R4_GLOBAL_LOAD_B128  24, 40, 54, 0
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
    QUANT_STORE_LDS_MOE  32, 128

.after_rot:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_ADD_CO_U32      8,  8,  28
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 29
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      54, 54, 29
    R4_S_ADD_CO_CI_U32   55, 55, R_IMM(0)

    ; Zero inner INT32 WMMA accumulators v16..v23
%assign _r 16
%rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         27, R_IMM(0)
    R4_V_MOV_B32_E32     41, R_VSRC(5)

.kt_loop:
    ; --- Tile A (v47) ---
    R4_S_WAIT_LOADCNT    1
    R4_DS_BPERMUTE_B32   32, 4, 47
    R4_DS_LOAD_B64       26, 41, 0
    R4_S_WAIT_DSCNT      1

    DECODE_K4_HEAD       32, 47

    R4_S_CMP_LT_U32      27, R_IMM(3)
    R4_S_CBRANCH_SCC0    .no_tpf_a
    R4_GLOBAL_LOAD_B32   47, 3, 6, 0
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
.no_tpf_a:

    DECODE_K4_TAIL
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 16, R_VSRC(26), R_VSRC(24), R_VSRC(16)
    R4_V_ADD_NC_U32_E32  41, 46, 41                 ; v41 += 256

    ; --- Tile B (v43) ---
    R4_S_CMP_LT_U32      27, R_IMM(3)
    R4_S_CBRANCH_SCC0    .wait_b0
    R4_S_WAIT_LOADCNT    1
    R4_S_BRANCH          .wait_b_ok
.wait_b0:
    R4_S_WAIT_LOADCNT    0
.wait_b_ok:
    R4_DS_BPERMUTE_B32   32, 4, 43
    R4_DS_LOAD_B64       26, 41, 0
    R4_S_WAIT_DSCNT      1

    DECODE_K4_HEAD       32, 43

    R4_S_CMP_LT_U32      27, R_IMM(3)
    R4_S_CBRANCH_SCC0    .no_tpf_b
    R4_GLOBAL_LOAD_B32   43, 3, 6, 0
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
.no_tpf_b:

    DECODE_K4_TAIL
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 16, R_VSRC(26), R_VSRC(24), R_VSRC(16)
    R4_V_ADD_NC_U32_E32  41, 46, 41                 ; v41 += 256

    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, R_IMM(4)
    R4_S_CBRANCH_SCC1    .kt_loop

    ; Dequantize & accumulate 128-K int32 WMMA totals into outer FP32 v8..v15
    R4_DS_LOAD_B128      24, 45, 2048
    R4_DS_LOAD_B128      28, 45, 2064
    R4_S_WAIT_DSCNT      0
%assign _t 0
%rep 4
    R4_V_CVT_F32_I32_E32 (16 + _t), R_VSRC(16 + _t)
    R4_V_FMAC_F32_E32    (8 + _t),  R_VSRC(24 + _t), (16 + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 4
    R4_V_CVT_F32_I32_E32 (20 + _t), R_VSRC(20 + _t)
    R4_V_FMAC_F32_E32    (12 + _t), R_VSRC(28 + _t), (20 + _t)
%assign _t (_t + 1)
%endrep

    R4_V_XOR_B32_E32     5,  48, 5
    R4_V_XOR_B32_E32     7,  48, 7
    R4_V_XOR_B32_E32     44, 48, 44
    R4_V_XOR_B32_E32     45, 48, 45
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_CMP_LT_U32      26, 17
    R4_S_CBRANCH_SCC1    .kb_loop

    R4_S_BARRIER

    ; ========================================================================
    ; Epilogue 1: ALL 32 lanes dump v8..v15 -> 8 KiB LDS[tok * 512 + col * 4]
    ; ========================================================================
    R4_V_AND_B32_E32     28, R_IMM(15), 1
    R4_S_LSHL_B32        21, 16, R_IMM(4)
    R4_V_ADD_NC_U32_E32  29, 21, 28
    R4_V_LSHLREV_B32_E32 29, R_IMM(2), 29
    R4_V_LSHRREV_B32_E32 28, R_IMM(4), 1
    R4_V_LSHLREV_B32_E32 28, R_IMM(12), 28
    R4_V_ADD_NC_U32_E32  29, R_VSRC(29), 28

%assign _t 0
%rep 8
    R4_DS_STORE_B32      29, (8 + _t), (_t * 512)
%assign _t (_t + 1)
%endrep

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; ========================================================================
    ; Epilogue 2: active wave w processes tok = w and/or tok = w + 8
    ; ========================================================================
    ; Check if either bit(mask, w) or bit(mask, w+8) is set
    R4_S_LSHR_B32        21, 13, 16
    R4_S_MOV_B32_LIT     25, 0x0101
    R4_S_AND_B32         21, 21, 25
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .after_epilogue

    ; Load svh_fp16 ONCE for both tok = w and tok = w + 8!
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ld_up_svh
    R4_S_LOAD_B64        4, 0, 32
    R4_S_BRANCH          .svh_loaded
.ld_up_svh:
    R4_S_LOAD_B64        4, 0, 48
.svh_loaded:
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        21, 12, R_IMM(10)
    R4_S_LSHL_B32        25, 15, R_IMM(8)
    R4_S_ADD_CO_U32      21, 21, 25
    R4_S_ADD_CO_U32      4,  4,  21
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_GLOBAL_LOAD_B64   16, 6,  4, 0

    R4_S_LSHL_B32        21, 16, R_IMM(9)
    R4_V_ADD_NC_U32_E32  20, 21, 40                 ; v20 = wave*512 + lane*16 (saved for tok w+8)
    R4_S_WAIT_LOADCNT    0

    ; Unpack svh_fp16 * kOutScale (0x35DF7F71) -> v16, v18, v17, v19
    R4_V_LSHRREV_B32_E32 18, R_IMM(16), 16
    R4_V_LSHRREV_B32_E32 19, R_IMM(16), 17
    R4_V_CVT_F32_F16_E32 16, R_VSRC(16)
    R4_V_CVT_F32_F16_E32 18, R_VSRC(18)
    R4_V_CVT_F32_F16_E32 17, R_VSRC(17)
    R4_V_CVT_F32_F16_E32 19, R_VSRC(19)
    R4_S_MOV_B32_LIT     21, 0x35DF7F71
    R4_V_MUL_F32_E32     16, 21, 16
    R4_V_MUL_F32_E32     18, 21, 18
    R4_V_MUL_F32_E32     17, 21, 17
    R4_V_MUL_F32_E32     19, 21, 19

    ; --- Token lo: tok = wave (0..7) ---
    R4_S_BITCMP1_B32     13, 16
    R4_S_CBRANCH_SCC0    .ep_hi

    R4_DS_LOAD_B128      24, 20, 0
    R4_S_WAIT_DSCNT      0
    FWHT128_V24_27

    R4_V_MUL_F32_E32     24, R_VSRC(16), 24
    R4_V_MUL_F32_E32     25, R_VSRC(18), 25
    R4_V_MUL_F32_E32     26, R_VSRC(17), 26
    R4_V_MUL_F32_E32     27, R_VSRC(19), 27

    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    .do_up_store_lo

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
    R4_S_BRANCH          .ep_hi

.do_up_store_lo:
    R4_V_MUL_F32_E32     24, R_VSRC(36), 24
    R4_V_MUL_F32_E32     25, R_VSRC(37), 25
    R4_V_MUL_F32_E32     26, R_VSRC(38), 26
    R4_V_MUL_F32_E32     27, R_VSRC(39), 27

    R4_S_LOAD_B64        4, 0, 0
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        21, 16, R_IMM(2)
    R4_S_LSHR_B32        21, 14, 21
    R4_S_AND_B32         21, 21, R_IMM(15)
    R4_S_LSHL_B32        21, 21, R_IMM(11)
    R4_S_LSHL_B32        25, 16, R_IMM(14)
    R4_S_ADD_CO_U32      21, 21, 25
    R4_S_LSHL_B32        25, 15, R_IMM(9)
    R4_S_ADD_CO_U32      21, 21, 25
    R4_S_ADD_CO_U32      4,  4,  21
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_GLOBAL_STORE_B128 40, 24, 4, 0

.ep_hi:
    ; --- Token hi: tok = wave + 8 (8..15) ---
    R4_S_BITCMP1_B32     13, 50
    R4_S_CBRANCH_SCC0    .after_epilogue

    R4_DS_LOAD_B128      24, 20, 4096
    R4_S_WAIT_DSCNT      0
    FWHT128_V24_27

    R4_V_MUL_F32_E32     24, R_VSRC(16), 24
    R4_V_MUL_F32_E32     25, R_VSRC(18), 25
    R4_V_MUL_F32_E32     26, R_VSRC(17), 26
    R4_V_MUL_F32_E32     27, R_VSRC(19), 27

    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    .do_up_store_hi

    ; Save silu(gate) for tok = wave + 8 into v0, v2, v33, v35!
    R4_S_MOV_B32_LIT     21, 0xBFB8AA3B
    R4_V_MUL_F32_E32     32, 21, 24
    R4_V_EXP_F32_E32     32, R_VSRC(32)
    R4_V_ADD_F32_E32     32, R_F1, 32
    R4_V_RCP_F32_E32     32, R_VSRC(32)
    R4_V_MUL_F32_E32     0,  R_VSRC(24), 32

    R4_V_MUL_F32_E32     32, 21, 25
    R4_V_EXP_F32_E32     32, R_VSRC(32)
    R4_V_ADD_F32_E32     32, R_F1, 32
    R4_V_RCP_F32_E32     32, R_VSRC(32)
    R4_V_MUL_F32_E32     2,  R_VSRC(25), 32

    R4_V_MUL_F32_E32     32, 21, 26
    R4_V_EXP_F32_E32     32, R_VSRC(32)
    R4_V_ADD_F32_E32     32, R_F1, 32
    R4_V_RCP_F32_E32     32, R_VSRC(32)
    R4_V_MUL_F32_E32     33, R_VSRC(26), 32

    R4_V_MUL_F32_E32     32, 21, 27
    R4_V_EXP_F32_E32     32, R_VSRC(32)
    R4_V_ADD_F32_E32     32, R_F1, 32
    R4_V_RCP_F32_E32     32, R_VSRC(32)
    R4_V_MUL_F32_E32     35, R_VSRC(27), 32
    R4_S_BRANCH          .after_epilogue

.do_up_store_hi:
    R4_V_MUL_F32_E32     24, R_VSRC(0),  24
    R4_V_MUL_F32_E32     25, R_VSRC(2),  25
    R4_V_MUL_F32_E32     26, R_VSRC(33), 26
    R4_V_MUL_F32_E32     27, R_VSRC(35), 27

    R4_S_LOAD_B64        4, 0, 0
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        21, 16, R_IMM(2)
    R4_S_LSHR_B32        21, 52, 21                 ; slot_hi = (slots_hi >> (wave*4)) & 15
    R4_S_AND_B32         21, 21, R_IMM(15)
    R4_S_LSHL_B32        21, 21, R_IMM(11)          ; slot_hi * 2048
    R4_S_LSHL_B32        25, 50, R_IMM(14)          ; (wave + 8) * 16384
    R4_S_ADD_CO_U32      21, 21, 25
    R4_S_LSHL_B32        25, 15, R_IMM(9)           ; nb * 512
    R4_S_ADD_CO_U32      21, 21, 25
    R4_S_ADD_CO_U32      4,  4,  21
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_GLOBAL_STORE_B128 40, 24, 4, 0

.after_epilogue:
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    .exit
    R4_S_BARRIER
    R4_S_MOV_B32         20, R_IMM(1)
    R4_S_BRANCH          .pass_start

.exit:
    R4_S_ENDPGM
