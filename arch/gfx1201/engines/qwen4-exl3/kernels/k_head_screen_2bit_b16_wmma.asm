; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/kernels/k_head_screen_2bit_b16_wmma.asm - RDNA4 (gfx1201)
; Hardware INT8 WMMA 2-Bit Lloyd-Max LM Head Screen (B=16 tokens, SINGLE PASS!)
;
; Evaluates ALL 16 tokens in a SINGLE pass over W_2bit (135.1 MB) using
; hardware v_wmma_i32_16x16x16_iu8 (ALL 16 M-rows live: lanes 0..15 hold
; tokens 0..7, lanes 16..31 hold tokens 8..15 -> ZERO extra accumulator VGPRs!):
;   - Exact same 48B kernarg, exact same W_2bit layout (69,632 B/chunk),
;     exact same launch (block_x = 128, grid_x = n_chunks * 128, lds = 2048)!
;   - Writes partials_val[16 * n_chunks] / partials_idx[16 * n_chunks]
;     (stride n_chunks * 4 bytes between tokens).
;   - Processes each 128-elem group as two 64-elem half-groups (codes_lo,
;     codes_hi) so 16-token LDS stays <= 1,216 B (fits in 2,048 B!).
;   - Half-group factored S_half[tok] = -1.5f * (s_x[tok,0] + s_x[tok,1])
;     computed via 1 single DPP xor-1 add in Wave 2 and folded ONCE per half!
;   - Epilogue reduces ALL 16 tokens in parallel across lanes 0..15 (tok 0..7)
;     and lanes 16..31 (tok 8..15) in the exact same 8 iterations + 1 barrier!
;
; Kernarg (48B):
;   +0x00: u64 partials_val  (f32[16 * n_chunks], stride n_chunks*4)
;   +0x08: u64 partials_idx  (u32[16 * n_chunks], stride n_chunks*4)
;   +0x10: u64 W_2bit        (n_chunks * 69632 bytes)
;   +0x18: u64 x_q8_1_base   (16 tokens, stride x_stride = 2560B)
;   +0x20: u32 M             (248320)
;   +0x24: u32 n_chunks      (1940)
;   +0x28: u32 x_stride      (2560)
;   +0x2C: u32 reserved
;
; Launch: block_x = 128, grid_x = n_chunks * 128, lds_bytes = 2048
; VGPRs:  48 (v0..v47)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "exl3_isa.inc"

; DS: ds_store_b128 vaddr, vdata(4), offset16 (verified via llvm-mc --mcpu=gfx1201)
%macro R4_DS_STORE_B128 3
    dd (0xDB7C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

RDNA4_KERNEL_DESC 256, 48, 2048, 48, 0, 0x80
times (256 - 64) db 0

; ----------------------------------------------------------------------------
; One 32-elem block (2 x K=16 WMMA) for one 16-row tile (ALL 16 tokens live!)
;   %1 = hb (0 or 1 within current 64-elem half-group)
;   %2 = v_w_lo (16 elems 0..15), %3 = v_w_hi (16 elems 16..31)
;   %4 = v_scale (FP32), %5 = v_acc_base (8 or 16)
; Uses: v1=sh_lo, v2=sh_hi, v3=lds_ld_a, v26=k_half*32, s17=0x03030303
; Clobbers: v36..v47
; ----------------------------------------------------------------------------
%macro WMMA_2BIT_TILE_B16 5
    ; K=0..15: load A_lo, unpack B_lo, WMMA -> v36..v43
    R4_DS_LOAD_B64       44, 3, ((%1) * 256)
    R4_V_LSHRREV_B32_E32 46, R_VSRC(1), %2
    R4_V_LSHRREV_B32_E32 47, R_VSRC(2), %2
    R4_V_AND_B32_E32     46, 17, 46
    R4_V_AND_B32_E32     47, 17, 47
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 36, R_VSRC(44), R_VSRC(46), R_IMM(0)

    ; K=16..31: load A_hi, unpack B_hi, WMMA accumulate -> v36..v43
    R4_DS_LOAD_B64       44, 3, (512 + (%1) * 256)
    R4_V_LSHRREV_B32_E32 46, R_VSRC(1), %3
    R4_V_LSHRREV_B32_E32 47, R_VSRC(2), %3
    R4_V_AND_B32_E32     46, 17, 46
    R4_V_AND_B32_E32     47, 17, 47
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 36, R_VSRC(44), R_VSRC(46), R_VSRC(36)

    ; Dequantize tokens 0..3 (lanes 0..15) & tokens 8..11 (lanes 16..31) via v26 = k_half*32
    R4_DS_LOAD_B128      44, 26, (1024 + (%1) * 64)
    R4_V_CVT_F32_I32_E32 36, R_VSRC(36)
    R4_V_CVT_F32_I32_E32 37, R_VSRC(37)
    R4_V_CVT_F32_I32_E32 38, R_VSRC(38)
    R4_V_CVT_F32_I32_E32 39, R_VSRC(39)
    R4_S_WAIT_DSCNT      0
    R4_V_MUL_F32_E32     36, R_VSRC(44), 36
    R4_V_MUL_F32_E32     37, R_VSRC(45), 37
    R4_V_MUL_F32_E32     38, R_VSRC(46), 38
    R4_V_MUL_F32_E32     39, R_VSRC(47), 39
    R4_V_FMAC_F32_E32    ((%5) + 0), R_VSRC(%4), 36
    R4_V_FMAC_F32_E32    ((%5) + 1), R_VSRC(%4), 37
    R4_V_FMAC_F32_E32    ((%5) + 2), R_VSRC(%4), 38
    R4_V_FMAC_F32_E32    ((%5) + 3), R_VSRC(%4), 39

    ; Dequantize tokens 4..7 (lanes 0..15) & tokens 12..15 (lanes 16..31)
    R4_DS_LOAD_B128      44, 26, (1024 + (%1) * 64 + 16)
    R4_V_CVT_F32_I32_E32 40, R_VSRC(40)
    R4_V_CVT_F32_I32_E32 41, R_VSRC(41)
    R4_V_CVT_F32_I32_E32 42, R_VSRC(42)
    R4_V_CVT_F32_I32_E32 43, R_VSRC(43)
    R4_S_WAIT_DSCNT      0
    R4_V_MUL_F32_E32     40, R_VSRC(44), 40
    R4_V_MUL_F32_E32     41, R_VSRC(45), 41
    R4_V_MUL_F32_E32     42, R_VSRC(46), 42
    R4_V_MUL_F32_E32     43, R_VSRC(47), 43
    R4_V_FMAC_F32_E32    ((%5) + 4), R_VSRC(%4), 40
    R4_V_FMAC_F32_E32    ((%5) + 5), R_VSRC(%4), 41
    R4_V_FMAC_F32_E32    ((%5) + 6), R_VSRC(%4), 42
    R4_V_FMAC_F32_E32    ((%5) + 7), R_VSRC(%4), 43
%endmacro

; Fold S_half[0..15] from LDS[1152 + k_half*32] into Tile 0 (v8..v15) & Tile 1 (v16..v23)
%macro FOLD_S_HALF_B16 0
    R4_DS_LOAD_B128      44, 26, 1152
    R4_S_WAIT_DSCNT      0
    R4_V_FMAC_F32_E32    8,  R_VSRC(24), 44
    R4_V_FMAC_F32_E32    9,  R_VSRC(24), 45
    R4_V_FMAC_F32_E32    10, R_VSRC(24), 46
    R4_V_FMAC_F32_E32    11, R_VSRC(24), 47
    R4_V_FMAC_F32_E32    16, R_VSRC(25), 44
    R4_V_FMAC_F32_E32    17, R_VSRC(25), 45
    R4_V_FMAC_F32_E32    18, R_VSRC(25), 46
    R4_V_FMAC_F32_E32    19, R_VSRC(25), 47

    R4_DS_LOAD_B128      44, 26, 1168
    R4_S_WAIT_DSCNT      0
    R4_V_FMAC_F32_E32    12, R_VSRC(24), 44
    R4_V_FMAC_F32_E32    13, R_VSRC(24), 45
    R4_V_FMAC_F32_E32    14, R_VSRC(24), 46
    R4_V_FMAC_F32_E32    15, R_VSRC(24), 47
    R4_V_FMAC_F32_E32    20, R_VSRC(25), 44
    R4_V_FMAC_F32_E32    21, R_VSRC(25), 45
    R4_V_FMAC_F32_E32    22, R_VSRC(25), 46
    R4_V_FMAC_F32_E32    23, R_VSRC(25), 47
%endmacro

    ; --- Load kernargs ---
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (chunk id)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=p_val, s[6:7]=p_idx, s[8:9]=W_2bit, s[10:11]=x0
    R4_S_LOAD_B128       12, 0, 32                  ; s12=M, s13=n_chunks, s14=x_stride, s15=res
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        16, 2, R_IMM(7)            ; s16 = row_base = tgid * 128
    R4_S_CMP_GE_U32      16, 12
    R4_S_CBRANCH_SCC1    .done

    ; Advance W_2bit += tgid * 69632
    R4_S_MOV_B32_LIT     22, 69632
    R4_S_MUL_I32         22, 2, 22
    R4_S_ADD_CO_U32      8, 8, 22
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; --- Wave & lane geometry ---
    R4_V_LSHRREV_B32_E32 44, R_IMM(5), 0            ; wave (0..3)
    R4_V_READFIRSTLANE_B32 15, 44                   ; s15 = wave_id (0..3)
    R4_V_AND_B32_E32     45, R_IMM(31), 0           ; v45 = lane (0..31)
    R4_V_AND_B32_E32     46, R_IMM(15), 45          ; v46 = col (0..15)
    R4_V_LSHRREV_B32_E32 47, R_IMM(4), 45           ; v47 = k_half (0 or 1)

    ; v1 = sh_lo = k_half * 4, v2 = sh_hi = k_half * 4 + 2
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 47
    R4_V_ADD_NC_U32_E32  2, R_IMM(2), 1

    ; v3 = v_lds_ld_a = (lane & 15) * 16 + k_half * 8 (ALL 16 tokens live!)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 46
    R4_V_LSHLREV_B32_E32 44, R_IMM(3), 47
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 44

    ; v26 = k_half * 32 (LDS offset for d_x / S_half: 0 for tok 0..7, 32 for tok 8..15)
    R4_V_LSHLREV_B32_E32 26, R_IMM(5), 47

    ; v6 = v_w_s_off = (wave*32 + col) * 2 (Tile 1 uses +32)
    ; v7 = v_w_c_off = (wave*32 + col) * 16 (Tile 1 uses +256)
    R4_S_LSHL_B32        22, 15, R_IMM(5)           ; wave * 32
    R4_V_ADD_NC_U32_E32  44, 22, 46                 ; wave*32 + col
    R4_V_LSHLREV_B32_E32 6, R_IMM(1), 44
    R4_V_LSHLREV_B32_E32 7, R_IMM(4), 44

    ; Cooperative X addressing for 64-elem half-group (16 tokens x 2 blocks):
    ;   Waves 0..1 (tid 0..63): tok_q = tid >> 2 (0..15), hb_q = (tid >> 1) & 1, half_q = tid & 1
    ;   Wave 2 (l 0..31):       tok_d = l >> 1 (0..15),   hb_d = l & 1
    R4_S_CMP_LT_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC0    .setup_w2
    R4_V_LSHRREV_B32_E32 44, R_IMM(2), 0            ; tok_q (0..15)
    R4_V_LSHRREV_B32_E32 45, R_IMM(1), 0
    R4_V_AND_B32_E32     45, R_IMM(1), 45           ; hb_q (0..1)
    R4_V_AND_B32_E32     46, R_IMM(1), 0            ; half_q (0..1)
    R4_V_MUL_LO_U32      4, R_VSRC(44), 14          ; tok_q * x_stride
    R4_V_MUL_LO_U32      47, R_VSRC(45), R_IMM(40)  ; hb_q * 40
    R4_V_ADD_NC_U32_E32  4, R_VSRC(4), 47
    R4_V_LSHLREV_B32_E32 47, R_IMM(4), 46           ; half_q * 16
    R4_V_ADD_NC_U32_E32  47, R_IMM(8), 47           ; + 8
    R4_V_ADD_NC_U32_E32  4, R_VSRC(4), 47
    ; v5 = half_q * 512 + hb_q * 256 + tok_q * 16
    R4_V_LSHLREV_B32_E32 5, R_IMM(9), 46
    R4_V_LSHLREV_B32_E32 47, R_IMM(8), 45
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 47
    R4_V_LSHLREV_B32_E32 47, R_IMM(4), 44
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 47
    R4_S_BRANCH          .setup_x_done
.setup_w2:
    R4_S_CMP_EQ_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC0    .setup_x_done
    R4_V_LSHRREV_B32_E32 44, R_IMM(1), 45           ; tok_d (0..15)
    R4_V_AND_B32_E32     46, R_IMM(1), 45           ; hb_d (0..1)
    R4_V_MUL_LO_U32      4, R_VSRC(44), 14          ; tok_d * x_stride
    R4_V_MUL_LO_U32      47, R_VSRC(46), R_IMM(40)  ; hb_d * 40
    R4_V_ADD_NC_U32_E32  4, R_VSRC(4), 47
    ; v5 = 1024 + hb_d * 64 + tok_d * 4
    R4_V_LSHLREV_B32_E32 5, R_IMM(6), 46
    R4_V_LSHLREV_B32_E32 47, R_IMM(2), 44
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 47
    R4_V_MOV_B32_LIT     46, 1024
    R4_V_ADD_NC_U32_E32  5, R_VSRC(46), 5
    ; v27 = 1152 + tok_d * 4 (S_half store addr)
    R4_V_MOV_B32_LIT     46, 1152
    R4_V_ADD_NC_U32_E32  27, R_VSRC(46), 47
.setup_x_done:

    ; Constants
    R4_S_MOV_B32_LIT     17, 0x03030303             ; 2-bit unpack mask
    R4_S_MOV_B32_LIT     18, 0xBFC00000             ; -1.5f
    R4_S_MOV_B32_LIT     19, 4352                   ; W_2bit group byte stride
    R4_S_MOV_B32_LIT     20, 80                     ; x_q8_1 half-group byte stride (2 * 40)
    R4_S_MOV_B32         21, R_IMM(0)               ; g = 0

    ; Zero 16 outer FP32 accumulators (v8..v15 = Tile 0, v16..v23 = Tile 1)
%assign _r 8
%rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    ; ========================================================================
    ; Main Group Loop: 16 groups of 128 elements (2 x 64-elem half-groups)
    ; ========================================================================
.g_loop:
    ; --- Half-Group 0 (elems 0..63, codes_lo + scales) ---
    R4_S_CMP_LT_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC0    .h0_xld_w2
    R4_GLOBAL_LOAD_B128  44, 4, 10, 0               ; q_x (16B)
    R4_S_BRANCH          .h0_xld_done
.h0_xld_w2:
    R4_S_CMP_EQ_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC0    .h0_xld_done
    R4_GLOBAL_LOAD_B64   44, 4, 10, 0               ; (d_x, s_x) (8B)
.h0_xld_done:

    ; Prefetch W scales + codes_lo (4 loads stay in flight during X store + barrier!)
    R4_GLOBAL_LOAD_U16   24, 6, 8, 0                ; Tile 0 scale (f16)
    R4_GLOBAL_LOAD_U16   25, 6, 8, 32               ; Tile 1 scale (f16)
    R4_GLOBAL_LOAD_B128  28, 7, 8, 256              ; Tile 0 codes_lo
    R4_GLOBAL_LOAD_B128  32, 7, 8, 512              ; Tile 1 codes_lo

    R4_S_WAIT_LOADCNT    4
    R4_S_CMP_LT_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC0    .h0_xst_w2
    R4_DS_STORE_B128     5, 44, 0
    R4_S_BRANCH          .h0_xst_done
.h0_xst_w2:
    R4_S_CMP_EQ_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC0    .h0_xst_done
    R4_DS_STORE_B32      5, 44, 0                   ; d_x[hb, tok]
    R4_V_ADD_F32_DPP     45, 45, 45, 0x00B1         ; s_x[0] + s_x[1] (xor 1)
    R4_V_MUL_F32_E32     45, 18, 45                 ; -1.5f * (s_x[0] + s_x[1])
    R4_DS_STORE_B32      27, 45, 0                  ; S_half[tok]
.h0_xst_done:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_WAIT_LOADCNT    0
    R4_V_CVT_F32_F16_E32 24, R_VSRC(24)             ; scale0 -> f32 (kept for Half-Group 1!)
    R4_V_CVT_F32_F16_E32 25, R_VSRC(25)             ; scale1 -> f32 (kept for Half-Group 1!)
    FOLD_S_HALF_B16

    WMMA_2BIT_TILE_B16   0, 28, 29, 24, 8
    WMMA_2BIT_TILE_B16   0, 32, 33, 25, 16
    WMMA_2BIT_TILE_B16   1, 30, 31, 24, 8
    WMMA_2BIT_TILE_B16   1, 34, 35, 25, 16

    ; Advance x_q8_1_base += 80 and sync before Half-Group 1 overwrites LDS
    R4_S_ADD_CO_U32      10, 10, 20
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_BARRIER

    ; --- Half-Group 1 (elems 64..127, codes_hi; reuses v24, v25 FP32 scales!) ---
    R4_S_CMP_LT_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC0    .h1_xld_w2
    R4_GLOBAL_LOAD_B128  44, 4, 10, 0               ; q_x (16B)
    R4_S_BRANCH          .h1_xld_done
.h1_xld_w2:
    R4_S_CMP_EQ_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC0    .h1_xld_done
    R4_GLOBAL_LOAD_B64   44, 4, 10, 0               ; (d_x, s_x) (8B)
.h1_xld_done:

    ; Prefetch W codes_hi (2 loads stay in flight during X store + barrier!)
    R4_GLOBAL_LOAD_B128  28, 7, 8, 2304             ; Tile 0 codes_hi
    R4_GLOBAL_LOAD_B128  32, 7, 8, 2560             ; Tile 1 codes_hi

    R4_S_WAIT_LOADCNT    2
    R4_S_CMP_LT_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC0    .h1_xst_w2
    R4_DS_STORE_B128     5, 44, 0
    R4_S_BRANCH          .h1_xst_done
.h1_xst_w2:
    R4_S_CMP_EQ_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC0    .h1_xst_done
    R4_DS_STORE_B32      5, 44, 0                   ; d_x[hb, tok]
    R4_V_ADD_F32_DPP     45, 45, 45, 0x00B1         ; s_x[2] + s_x[3] (xor 1)
    R4_V_MUL_F32_E32     45, 18, 45                 ; -1.5f * (s_x[2] + s_x[3])
    R4_DS_STORE_B32      27, 45, 0                  ; S_half[tok]
.h1_xst_done:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_WAIT_LOADCNT    0
    FOLD_S_HALF_B16

    WMMA_2BIT_TILE_B16   0, 28, 29, 24, 8
    WMMA_2BIT_TILE_B16   0, 32, 33, 25, 16
    WMMA_2BIT_TILE_B16   1, 30, 31, 24, 8
    WMMA_2BIT_TILE_B16   1, 34, 35, 25, 16

    ; Advance W_2bit += 4352, x_q8_1_base += 80, sync before next group
    R4_S_ADD_CO_U32      8,  8,  19
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 20
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_BARRIER
    R4_S_ADD_CO_U32      21, 21, R_IMM(1)
    R4_S_CMP_LT_U32      21, R_IMM(16)
    R4_S_CBRANCH_SCC1    .g_loop

    ; ========================================================================
    ; Epilogue: 1-Barrier Parallel 16-Token Argmax!
    ;   Lanes 0..15 reduce tokens 0..7 -> lane 0;
    ;   Lanes 16..31 reduce tokens 8..15 -> lane 16 (IN PARALLEL!).
    ;   LDS layout (512B):
    ;     val[tok * 4 + wave] at tok*16 + wave*4 (0..255)
    ;     idx[tok * 4 + wave] at 256 + tok*16 + wave*4 (256..511)
    ; ========================================================================
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_AND_B32_E32     2, R_IMM(15), 1            ; v2 = col (0..15)
    R4_V_LSHRREV_B32_E32 4, R_IMM(4),  1            ; v4 = k_half (0 or 1)
    R4_S_LSHL_B32        22, 15, R_IMM(5)           ; wave * 32
    R4_S_ADD_CO_U32      22, 16, 22                 ; row_base + wave * 32
    R4_V_ADD_NC_U32_E32  28, 22, 2                  ; v28 = row0 = row_base + wave*32 + col
    R4_V_ADD_NC_U32_E32  29, R_IMM(16), 28          ; v29 = row1 = row0 + 16
    R4_V_MOV_B32_LIT     30, 0xF1000000             ; -inf sentinel for OOB rows

    ; Mask OOB rows (row >= M)
    R4_V_CMP_GT_U32_E32  12, 28
%assign _t 0
%rep 8
    R4_V_CNDMASK_B32_E32 (8 + _t), R_VSRC(30), (8 + _t)
%assign _t (_t + 1)
%endrep

    R4_V_CMP_GT_U32_E32  12, 29
%assign _t 0
%rep 8
    R4_V_CNDMASK_B32_E32 (16 + _t), R_VSRC(30), (16 + _t)
%assign _t (_t + 1)
%endrep

    ; v3 = k_half * 128 + wave * 4 (LDS byte offset for lanes 0 and 16)
    R4_V_LSHLREV_B32_E32 3, R_IMM(7), 4             ; k_half * 128
    R4_S_LSHL_B32        22, 15, R_IMM(2)           ; wave * 4
    R4_V_ADD_NC_U32_E32  3, 22, 3

    ; Precompute 4 ds_bpermute lane-xor addresses (xor 8, 4, 2, 1) in v32..v35
    ; Note: xor 8/4/2/1 keeps lanes 0..15 inside 0..15 and lanes 16..31 inside 16..31!
    R4_V_XOR_B32_E32     32, R_IMM(8), 1
    R4_V_LSHLREV_B32_E32 32, R_IMM(2), 32
    R4_V_XOR_B32_E32     33, R_IMM(4), 1
    R4_V_LSHLREV_B32_E32 33, R_IMM(2), 33
    R4_V_XOR_B32_E32     34, R_IMM(2), 1
    R4_V_LSHLREV_B32_E32 34, R_IMM(2), 34
    R4_V_XOR_B32_E32     35, R_IMM(1), 1
    R4_V_LSHLREV_B32_E32 35, R_IMM(2), 35

    ; Reduce ALL 16 tokens in 8 iterations (lanes 0..15 = tok _t, lanes 16..31 = tok _t+8)
%assign _t 0
%rep 8
    ; Fold Tile 0 vs Tile 1 in-lane -> (v24=val, v25=idx)
    R4_V_CMP_GT_F32_E32  R_VSRC(16 + _t), (8 + _t)
    R4_V_CNDMASK_B32_E32 24, R_VSRC(8 + _t), (16 + _t)
    R4_V_CNDMASK_B32_E32 25, R_VSRC(28), 29
%assign _s 0
%rep 4
    R4_DS_BPERMUTE_B32   26, (32 + _s), 24
    R4_DS_BPERMUTE_B32   27, (32 + _s), 25
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(26), 24
    R4_V_CNDMASK_B32_E32 24, R_VSRC(24), 26
    R4_V_CNDMASK_B32_E32 25, R_VSRC(25), 27
%assign _s (_s + 1)
%endrep
    ; Lane 0 (tok _t) & Lane 16 (tok _t+8) — where col == 0 — store (max_val, max_idx) to LDS
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_DS_STORE_B32      3, 24, (_t * 16)
    R4_DS_STORE_B32      3, 25, (256 + _t * 16)
    R4_S_MOV_B32         S_EXEC_LO, 28
%assign _t (_t + 1)
%endrep

    ; SINGLE barrier across all 4 waves for ALL 16 tokens!
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Lanes 0..15 (1 lane per token for ALL 16 tokens!) reduce the 4 wave winners & store!
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; v3 = tok * 16 (LDS offset)
    R4_DS_LOAD_B32       20, 3, 0                   ; wave 0 val
    R4_DS_LOAD_B32       21, 3, 256                 ; wave 0 idx
    R4_DS_LOAD_B32       22, 3, 4                   ; wave 1 val
    R4_DS_LOAD_B32       23, 3, 260                 ; wave 1 idx
    R4_DS_LOAD_B32       24, 3, 8                   ; wave 2 val
    R4_DS_LOAD_B32       25, 3, 264                 ; wave 2 idx
    R4_DS_LOAD_B32       26, 3, 12                  ; wave 3 val
    R4_DS_LOAD_B32       27, 3, 268                 ; wave 3 idx
    R4_S_WAIT_DSCNT      0

    R4_V_CMP_GT_F32_E32  R_VSRC(22), 20
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 22
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 23

    R4_V_CMP_GT_F32_E32  R_VSRC(26), 24
    R4_V_CNDMASK_B32_E32 24, R_VSRC(24), 26
    R4_V_CNDMASK_B32_E32 25, R_VSRC(25), 27

    R4_V_CMP_GT_F32_E32  R_VSRC(24), 20
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 24
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 25

    ; Global store offset = (tok * n_chunks + tgid) * 4
    R4_V_MUL_LO_U32      22, R_VSRC(0), 13          ; tok * n_chunks
    R4_V_ADD_NC_U32_E32  22, 2, 22                  ; + tgid
    R4_V_LSHLREV_B32_E32 22, R_IMM(2), 22           ; * 4
    R4_GLOBAL_STORE_B32  22, 20, 4, 0
    R4_GLOBAL_STORE_B32  22, 21, 6, 0

.done:
    R4_S_ENDPGM
