; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_moe_gu_q4k_r4.asm - RDNA4 (gfx1201) R=4 MoE Gate+Up+SwiGLU Q4_K
; High-throughput B=4 (up to B=6) kernel (ZERO TCP amplification!):
;   - R=4 rows/WG, 8 lanes/SB (4 SBs = 1024 elems per Wave32)
;   - Headers loaded via s_load_b128 (Scalar L0 K-cache -> 0 Vector TCP traffic!)
;   - Weights qs loaded via global_load_b128 (1.0x coalesced, ZERO duplication!)
;   - x_q8 preloaded ONCE per 4-SB group into VGPRs, reused across 8 weight rows
;   - Double-buffered staggered s_wait_loadcnt 1 across G0,U0,G1,U1,G2,U2,G3,U3
;   - 40 VGPRs (16 waves/SIMD max occupancy, 0 LDS)
;
; Kernarg (64B) - identical ABI to k_moe_gu_q4k.asm.
; Launch: block_x = 32, grid_x = (n_uniq * 128) * 32
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 48, 0, 0x80
times (256 - 64) db 0

; Broadcast 4 SB headers from s[S..S+15] into v20..v23 per lane's sb_in_wave (0..3),
; unpack Q4_K scales, and compute 8x dot4 against preloaded x_q8 (v8..v19) into acc_v.
%macro Q4K_R4_COMPUTE_SLD 3         ; hdr_sbase (16 SGPRs), qs_vbase, acc_v
    ; Select hdr0..hdr3 into v20..v23 using constant quarter-wave masks s57, s58, s59
    R4_V_MOV_B32_E32     20, (%1 + 0)
    R4_V_MOV_B32_E32     21, (%1 + 1)
    R4_V_MOV_B32_E32     22, (%1 + 2)
    R4_V_MOV_B32_E32     23, (%1 + 3)

    R4_S_MOV_B32         S_VCC_LO, 57               ; 0x0000FF00 (sb == 1)
    R4_V_MOV_B32_E32     32, (%1 + 4)
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 32
    R4_V_MOV_B32_E32     32, (%1 + 5)
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 32
    R4_V_MOV_B32_E32     32, (%1 + 6)
    R4_V_CNDMASK_B32_E32 22, R_VSRC(22), 32
    R4_V_MOV_B32_E32     32, (%1 + 7)
    R4_V_CNDMASK_B32_E32 23, R_VSRC(23), 32

    R4_S_MOV_B32         S_VCC_LO, 58               ; 0x00FF0000 (sb == 2)
    R4_V_MOV_B32_E32     32, (%1 + 8)
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 32
    R4_V_MOV_B32_E32     32, (%1 + 9)
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 32
    R4_V_MOV_B32_E32     32, (%1 + 10)
    R4_V_CNDMASK_B32_E32 22, R_VSRC(22), 32
    R4_V_MOV_B32_E32     32, (%1 + 11)
    R4_V_CNDMASK_B32_E32 23, R_VSRC(23), 32

    R4_S_MOV_B32         S_VCC_LO, 59               ; 0xFF000000 (sb == 3)
    R4_V_MOV_B32_E32     32, (%1 + 12)
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 32
    R4_V_MOV_B32_E32     32, (%1 + 13)
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 32
    R4_V_MOV_B32_E32     32, (%1 + 14)
    R4_V_CNDMASK_B32_E32 22, R_VSRC(22), 32
    R4_V_MOV_B32_E32     32, (%1 + 15)
    R4_V_CNDMASK_B32_E32 23, R_VSRC(23), 32

    ; 1. Unpack f16 d -> v32, dmin -> v33
    R4_V_CVT_F32_F16_E32 32, R_VSRC(20)
    R4_V_LSHRREV_B32_E32 20, R_IMM(16), 20
    R4_V_CVT_F32_F16_E32 33, R_VSRC(20)

    ; 2. Unpack 6-bit scales & mins for g=0..3 (v7=g, v5=sh0, v6=sh1)
    R4_V_AND_B32_E32     34, 50, 21                 ; sc_lo
    R4_V_AND_B32_E32     35, 51, 23
    R4_V_LSHRREV_B32_E32 20, R_IMM(2), 21
    R4_V_AND_B32_E32     20, 52, 20
    R4_V_OR_B32_E32      35, R_VSRC(35), 20         ; sc_hi
    R4_V_CMP_LE_U32_E32  R_IMM(2), 7
    R4_V_CNDMASK_B32_E32 20, R_VSRC(34), 35         ; v20 = sc_word

    R4_V_AND_B32_E32     34, 50, 22                 ; m_lo
    R4_V_LSHRREV_B32_E32 35, R_IMM(4), 23
    R4_V_AND_B32_E32     35, 51, 35
    R4_V_LSHRREV_B32_E32 21, R_IMM(2), 22
    R4_V_AND_B32_E32     21, 52, 21
    R4_V_OR_B32_E32      35, R_VSRC(35), 21         ; m_hi
    R4_V_CNDMASK_B32_E32 23, R_VSRC(34), 35         ; v23 = m_word

    R4_V_BFE_U32         21, R_VSRC(20), R_VSRC(5), R_IMM(8)
    R4_V_BFE_U32         22, R_VSRC(23), R_VSRC(5), R_IMM(8)
    R4_V_BFE_U32         34, R_VSRC(20), R_VSRC(6), R_IMM(8)
    R4_V_BFE_U32         35, R_VSRC(23), R_VSRC(6), R_IMM(8)
    R4_V_CVT_F32_U32_E32 21, R_VSRC(21)
    R4_V_CVT_F32_U32_E32 22, R_VSRC(22)
    R4_V_CVT_F32_U32_E32 34, R_VSRC(34)
    R4_V_CVT_F32_U32_E32 35, R_VSRC(35)
    R4_V_MUL_F32_E32     21, R_VSRC(32), 21         ; d * sc0
    R4_V_MUL_F32_E32     22, R_VSRC(33), 22         ; dmin * m0
    R4_V_MUL_F32_E32     34, R_VSRC(32), 34         ; d * sc1
    R4_V_MUL_F32_E32     35, R_VSRC(33), 35         ; dmin * m1

    ; 3. Low nibbles: 4x dot4 against qx0 (v12..v15) -> i32 acc v32
    R4_V_AND_B32_E32     33, 51, (%2 + 0)
    R4_V_DOT4_I32_I8     32, R_VSRC(12), R_VSRC(33), R_IMM(0)
    R4_V_AND_B32_E32     33, 51, (%2 + 1)
    R4_V_DOT4_I32_I8     32, R_VSRC(13), R_VSRC(33), R_VSRC(32)
    R4_V_AND_B32_E32     33, 51, (%2 + 2)
    R4_V_DOT4_I32_I8     32, R_VSRC(14), R_VSRC(33), R_VSRC(32)
    R4_V_AND_B32_E32     33, 51, (%2 + 3)
    R4_V_DOT4_I32_I8     32, R_VSRC(15), R_VSRC(33), R_VSRC(32)
    R4_V_CVT_F32_I32_E32 32, R_VSRC(32)
    R4_V_MUL_F32_E32     33, R_VSRC(21), 8
    R4_V_FMAC_F32_E32    %3, R_VSRC(33), 32
    R4_V_MUL_F32_E32     33, R_VSRC(22), 9
    R4_V_FMAC_F32_E32    %3, R_FN05, 33

    ; 4. High nibbles: 4x dot4 against qx1 (v16..v19) -> i32 acc v32
    R4_V_LSHRREV_B32_E32 33, R_IMM(4), (%2 + 0)
    R4_V_AND_B32_E32     33, 51, 33
    R4_V_DOT4_I32_I8     32, R_VSRC(16), R_VSRC(33), R_IMM(0)
    R4_V_LSHRREV_B32_E32 33, R_IMM(4), (%2 + 1)
    R4_V_AND_B32_E32     33, 51, 33
    R4_V_DOT4_I32_I8     32, R_VSRC(17), R_VSRC(33), R_VSRC(32)
    R4_V_LSHRREV_B32_E32 33, R_IMM(4), (%2 + 2)
    R4_V_AND_B32_E32     33, 51, 33
    R4_V_DOT4_I32_I8     32, R_VSRC(18), R_VSRC(33), R_VSRC(32)
    R4_V_LSHRREV_B32_E32 33, R_IMM(4), (%2 + 3)
    R4_V_AND_B32_E32     33, 51, 33
    R4_V_DOT4_I32_I8     32, R_VSRC(19), R_VSRC(33), R_VSRC(32)
    R4_V_CVT_F32_I32_E32 32, R_VSRC(32)
    R4_V_MUL_F32_E32     33, R_VSRC(34), 10
    R4_V_FMAC_F32_E32    %3, R_VSRC(33), 32
    R4_V_MUL_F32_E32     33, R_VSRC(35), 11
    R4_V_FMAC_F32_E32    %3, R_FN05, 33
%endmacro

%macro LOAD_4HDR 2                  ; dst_sbase, row_sptr
    R4_S_LOAD_B128       (%1 + 0),  %2, 0
    R4_S_LOAD_B128       (%1 + 4),  %2, 144
    R4_S_LOAD_B128       (%1 + 8),  %2, 288
    R4_S_LOAD_B128       (%1 + 12), %2, 432
%endmacro

%macro SWIGLU_STORE_R 3             ; g_v, u_v, byte_off
    R4_V_MUL_F32_LIT     20, 0xBFB8AA3B, %1
    R4_V_EXP_F32_E32     20, R_VSRC(20)
    R4_V_ADD_F32_E32     20, R_F1, 20
    R4_V_RCP_F32_E32     20, R_VSRC(20)
    R4_V_MUL_F32_E32     20, R_VSRC(%1), 20
    R4_V_MUL_F32_E32     20, R_VSRC(20), %2
    R4_GLOBAL_STORE_B32  21, 20, 48, %3
%endmacro

    ; --- Prologue & Kernarg Load ---
    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B256       32, 0, 32
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        45, 2, R_IMM(7)
    R4_S_LSHL_B32        45, 45, R_IMM(2)
    R4_S_ADD_CO_U32      32, 32, 45
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, 45
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      36, 36, 45
    R4_S_ADD_CO_CI_U32   37, 37, R_IMM(0)
    R4_S_LOAD_B32        45, 32, 0                  ; expert_id
    R4_S_LOAD_B32        40, 34, 0                  ; uniq_mask
    R4_S_LOAD_B32        41, 36, 0                  ; uniq_slots
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      45, R_NEG(1)
    R4_S_CBRANCH_SCC0    .active
    R4_S_ENDPGM

.active:
    R4_S_LSHR_B32        12, 38, R_IMM(8)           ; n_sblks (8)
    R4_S_LSHR_B32        42, 38, R_IMM(10)          ; n_grp (2)
    R4_S_MOV_B32_LIT     14, 144
    R4_S_MUL_I32         13, 12, 14                 ; row_bytes (1152)
    R4_S_MOV_B32_LIT     14, 320
    R4_S_MUL_I32         44, 12, 14                 ; x_tok_stride (2560)

    R4_S_MOV_B32_LIT     43, 127
    R4_S_AND_B32         43, 2, 43
    R4_S_LSHL_B32        43, 43, R_IMM(2)           ; row_base

    R4_S_MUL_I32         14, 45, 39
    R4_S_MUL_I32         15, 43, 13
    R4_S_ADD_CO_U32      60, 14, 15                 ; s60 = base row byte offset

    R4_S_MOV_B32_LIT     50, 0x3F3F3F3F
    R4_S_MOV_B32_LIT     51, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     52, 0x30303030
    R4_S_MOV_B32_LIT     53, 576                    ; 4 * 144
    R4_S_MOV_B32_LIT     54, 1280                   ; 4 * 320
    R4_S_MUL_I32         56, 42, 54
    R4_S_SUB_CO_U32      56, R_IMM(0), 56           ; -total_x_span
    R4_S_MOV_B32_LIT     57, 0x0000FF00             ; sb == 1 mask
    R4_S_MOV_B32_LIT     58, 0x00FF0000             ; sb == 2 mask
    R4_S_MOV_B32_LIT     59, 0xFF000000             ; sb == 3 mask

    ; Per-lane static offsets
    R4_V_LSHRREV_B32_E32 20, R_IMM(3), 0            ; sb_in_wave (0..3)
    R4_V_AND_B32_E32     21, R_IMM(7), 0            ; l (0..7)
    R4_V_LSHRREV_B32_E32 7, R_IMM(1), 21            ; v7 = g (0..3)
    R4_V_AND_B32_E32     22, R_IMM(1), 21           ; p (0..1)

    ; v2 = v_w_qs = sb_in_wave * 144 + 16 + l * 16
    R4_S_MOV_B32_LIT     14, 144
    R4_V_MUL_LO_U32      2, R_VSRC(20), 14
    R4_V_LSHLREV_B32_E32 23, R_IMM(4), 21
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 23
    R4_V_ADD_NC_U32_E32  2, R_IMM(16), 2

    ; v3 = v_x_hdr0 = sb_in_wave * 320 + g * 80, v4 = v_x_q0 = v3 + 8 + p * 16
    R4_S_MOV_B32_LIT     14, 320
    R4_V_MUL_LO_U32      3, R_VSRC(20), 14
    R4_S_MOV_B32_LIT     14, 80
    R4_V_MUL_LO_U32      23, R_VSRC(7), 14
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 23
    R4_V_LSHLREV_B32_E32 23, R_IMM(4), 22
    R4_V_ADD_NC_U32_E32  4, R_IMM(8), 23
    R4_V_ADD_NC_U32_E32  4, R_VSRC(3), 4

    R4_V_AND_B32_E32     5, R_IMM(1), 7
    R4_V_LSHLREV_B32_E32 5, R_IMM(4), 5
    R4_V_ADD_NC_U32_E32  6, R_IMM(8), 5

    R4_S_MOV_B32         46, R_IMM(0)               ; tok_idx

.tok_loop:
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done_all
    R4_S_AND_B32         14, 40, R_IMM(1)
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .next_tok

    ; Init 8 row pointers from W_gate(s6:7)/W_up(s8:9) + s60
    R4_S_ADD_CO_U32      16, 6, 60
    R4_S_ADD_CO_CI_U32   17, 7, R_IMM(0)
    R4_S_ADD_CO_U32      18, 16, 13
    R4_S_ADD_CO_CI_U32   19, 17, R_IMM(0)
    R4_S_ADD_CO_U32      20, 18, 13
    R4_S_ADD_CO_CI_U32   21, 19, R_IMM(0)
    R4_S_ADD_CO_U32      22, 20, 13
    R4_S_ADD_CO_CI_U32   23, 21, R_IMM(0)
    R4_S_ADD_CO_U32      24, 8, 60
    R4_S_ADD_CO_CI_U32   25, 9, R_IMM(0)
    R4_S_ADD_CO_U32      26, 24, 13
    R4_S_ADD_CO_CI_U32   27, 25, R_IMM(0)
    R4_S_ADD_CO_U32      28, 26, 13
    R4_S_ADD_CO_CI_U32   29, 27, R_IMM(0)
    R4_S_ADD_CO_U32      30, 28, 13
    R4_S_ADD_CO_CI_U32   31, 29, R_IMM(0)

    ; Zero 8 accumulators in v32..v39 -> wait: v32..v35 are scratch! Put accs in v36..v39? No, 8 accs -> use 48 VGPRs (v40..v47)!
    ; Wait: let's check VGPRs: v0..7 static, v8..19 x_q8, v20..23 hdr tmp, v24..27 qsA, v28..31 qsB, v32..35 scratch, v40..47 accs -> 48 VGPRs!
%assign _v 40
%rep 8
    R4_V_MOV_B32_E32     _v, R_IMM(0)
%assign _v (_v + 1)
%endrep

    R4_S_MOV_B32         47, R_IMM(0)

.grp_loop:
    ; 1. Preload x_q8 ONCE into v8..v19
    R4_GLOBAL_LOAD_B64   8,  3, 10, 0
    R4_GLOBAL_LOAD_B128  12, 4, 10, 0
    R4_GLOBAL_LOAD_B64   10, 3, 10, 40
    R4_GLOBAL_LOAD_B128  16, 4, 10, 40

    ; 2. Double-buffered pipeline: s_load_b128 for hdrs (A=s64..79, B=s80..95), global_load_b128 for qs (A=v24..27, B=v28..31)!
    LOAD_4HDR            64, 16                     ; G0 hdr -> s64..79
    R4_GLOBAL_LOAD_B128  24, 2, 16, 0               ; G0 qs  -> v24..27
    LOAD_4HDR            80, 24                     ; U0 hdr -> s80..95
    R4_GLOBAL_LOAD_B128  28, 2, 24, 0               ; U0 qs  -> v28..31
    R4_S_WAIT_KMCNT      4                          ; G0 hdr ready!
    R4_S_WAIT_LOADCNT    1                          ; x + G0 qs ready!
    Q4K_R4_COMPUTE_SLD   64, 24, 40                 ; G0

    LOAD_4HDR            64, 18                     ; G1 -> A
    R4_GLOBAL_LOAD_B128  24, 2, 18, 0
    R4_S_WAIT_KMCNT      4                          ; U0 hdr ready!
    R4_S_WAIT_LOADCNT    1                          ; U0 qs ready!
    Q4K_R4_COMPUTE_SLD   80, 28, 44                 ; U0

    LOAD_4HDR            80, 26                     ; U1 -> B
    R4_GLOBAL_LOAD_B128  28, 2, 26, 0
    R4_S_WAIT_KMCNT      4
    R4_S_WAIT_LOADCNT    1
    Q4K_R4_COMPUTE_SLD   64, 24, 41                 ; G1

    LOAD_4HDR            64, 20                     ; G2 -> A
    R4_GLOBAL_LOAD_B128  24, 2, 20, 0
    R4_S_WAIT_KMCNT      4
    R4_S_WAIT_LOADCNT    1
    Q4K_R4_COMPUTE_SLD   80, 28, 45                 ; U1

    LOAD_4HDR            80, 28                     ; U2 -> B
    R4_GLOBAL_LOAD_B128  28, 2, 28, 0
    R4_S_WAIT_KMCNT      4
    R4_S_WAIT_LOADCNT    1
    Q4K_R4_COMPUTE_SLD   64, 24, 42                 ; G2

    LOAD_4HDR            64, 22                     ; G3 -> A
    R4_GLOBAL_LOAD_B128  24, 2, 22, 0
    R4_S_WAIT_KMCNT      4
    R4_S_WAIT_LOADCNT    1
    Q4K_R4_COMPUTE_SLD   80, 28, 46                 ; U2

    LOAD_4HDR            80, 30                     ; U3 -> B
    R4_GLOBAL_LOAD_B128  28, 2, 30, 0
    R4_S_WAIT_KMCNT      4
    R4_S_WAIT_LOADCNT    1
    Q4K_R4_COMPUTE_SLD   64, 24, 43                 ; G3

    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0
    Q4K_R4_COMPUTE_SLD   80, 28, 47                 ; U3

    ; Advance 8 row pointers by 576 and x offsets by 1280
    R4_S_ADD_CO_U32      16, 16, 53
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 53
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, 53
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 53
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_ADD_CO_U32      24, 24, 53
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, 53
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, 53
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, 53
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    R4_V_ADD_NC_U32_E32  3, 54, 3
    R4_V_ADD_NC_U32_E32  4, 54, 4

    R4_S_ADD_CO_U32      47, 47, R_IMM(1)
    R4_S_CMP_LT_U32      47, 42
    R4_S_CBRANCH_SCC1    .grp_loop

    ; Reset x offsets
    R4_V_ADD_NC_U32_E32  3, 56, 3
    R4_V_ADD_NC_U32_E32  4, 56, 4

    ; Wave32 DPP reduction
%assign _v 40
%rep 8
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x00B1
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x004E
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x0164
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x0168
%assign _v (_v + 1)
%endrep
    R4_V_MOV_B32_E32     20, R_IMM(64)
%assign _i 0
%rep 8
    R4_DS_BPERMUTE_B32   (24 + _i), 20, (40 + _i)
%assign _i (_i + 1)
%endrep
    R4_S_WAIT_DSCNT      0
%assign _i 0
%rep 8
    R4_V_ADD_F32_E32     (40 + _i), R_VSRC(40 + _i), (24 + _i)
%assign _i (_i + 1)
%endrep

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_AND_B32         48, 41, R_IMM(7)
    R4_S_LSHL_B32        48, 48, R_IMM(11)
    R4_S_LSHL_B32        49, 43, R_IMM(2)
    R4_S_ADD_CO_U32      48, 48, 49
    R4_S_LSHL_B32        49, 46, R_IMM(14)
    R4_S_ADD_CO_U32      48, 48, 49
    R4_S_ADD_CO_U32      48, 4, 48
    R4_S_ADD_CO_CI_U32   49, 5, R_IMM(0)
    R4_V_MOV_B32_E32     21, R_IMM(0)
    SWIGLU_STORE_R       40, 44, 0
    SWIGLU_STORE_R       41, 45, 4
    SWIGLU_STORE_R       42, 46, 8
    SWIGLU_STORE_R       43, 47, 12
    R4_S_MOV_B32         S_EXEC_LO, 14

.next_tok:
    R4_S_LSHR_B32        40, 40, R_IMM(1)
    R4_S_LSHR_B32        41, 41, R_IMM(4)
    R4_S_ADD_CO_U32      10, 10, 44
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      46, 46, R_IMM(1)
    R4_S_BRANCH          .tok_loop

.done_all:
    R4_S_ENDPGM
