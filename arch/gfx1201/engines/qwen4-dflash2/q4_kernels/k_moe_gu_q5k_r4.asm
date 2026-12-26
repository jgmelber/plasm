; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_moe_gu_q5k_r4.asm - RDNA4 (gfx1201) R=4 MoE Gate+Up+SwiGLU Q5_K
; High-throughput B=4 (up to B=6) kernel:
;   - R=4 rows/WG, 8 lanes/SB (4 SBs = 1024 elems per Wave32)
;   - 100% global_load_b128 for Q5_K hdr, qh, qs, and Q8_1 qx
;   - x_q8 preloaded ONCE per 4-SB group into VGPRs, reused across 8 weight rows
;   - Double-buffered staggered s_wait_loadcnt 3 across G0,U0,G1,U1,G2,U2,G3,U3
;   - 64 VGPRs (16 waves/SIMD max occupancy on gfx1201, 0 LDS)
;
; Kernarg (64B) - identical ABI to k_moe_gu_q5k.asm.
; Launch: block_x = 32, grid_x = (n_uniq * 128) * 32
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 64, 0, 0x80
times (256 - 64) db 0

; Compute 1 Q5_K row (4 SBs in wave) from preloaded hdr(H..H+3), qh(QH..QH+3), qs(QS..QS+3)
; against preloaded x_q8: dx0=v12, sx0=v13, dx1=v14, sx1=v15, qx0=v16..19, qx1=v20..23
; Accumulates into acc_v. Clobbers H..H+3 and scratch v48..v52.
%macro Q5K_R4_COMPUTE 4             ; H_vbase, QH_vbase, QS_vbase, acc_v
    ; 1. Unpack f16 d -> v48, dmin -> v49
    R4_V_CVT_F32_F16_E32 48, R_VSRC(%1)
    R4_V_LSHRREV_B32_E32 %1, R_IMM(16), %1
    R4_V_CVT_F32_F16_E32 49, R_VSRC(%1)

    ; 2. Unpack 6-bit scales & mins for g=0..3 (v8=g, v6=sh0, v7=sh1)
    R4_V_AND_B32_E32     50, 50, (%1 + 1)           ; sc_lo
    R4_V_AND_B32_E32     51, 51, (%1 + 3)
    R4_V_LSHRREV_B32_E32 %1, R_IMM(2), (%1 + 1)
    R4_V_AND_B32_E32     %1, 52, %1
    R4_V_OR_B32_E32      51, R_VSRC(51), %1         ; sc_hi
    R4_V_CMP_LE_U32_E32  R_IMM(2), 8                ; vcc = (g >= 2)
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(50), 51         ; H+0 = sc_word

    R4_V_AND_B32_E32     50, 50, (%1 + 2)           ; m_lo
    R4_V_LSHRREV_B32_E32 51, R_IMM(4), (%1 + 3)
    R4_V_AND_B32_E32     51, 51, 51
    R4_V_LSHRREV_B32_E32 (%1 + 1), R_IMM(2), (%1 + 2)
    R4_V_AND_B32_E32     (%1 + 1), 52, (%1 + 1)
    R4_V_OR_B32_E32      51, R_VSRC(51), (%1 + 1)   ; m_hi
    R4_V_CNDMASK_B32_E32 (%1 + 3), R_VSRC(50), 51   ; H+3 = m_word

    R4_V_BFE_U32         (%1 + 1), R_VSRC(%1), R_VSRC(6), R_IMM(8)
    R4_V_BFE_U32         (%1 + 2), R_VSRC(%1 + 3), R_VSRC(6), R_IMM(8)
    R4_V_BFE_U32         50, R_VSRC(%1), R_VSRC(7), R_IMM(8)
    R4_V_BFE_U32         51, R_VSRC(%1 + 3), R_VSRC(7), R_IMM(8)
    R4_V_CVT_F32_U32_E32 (%1 + 1), R_VSRC(%1 + 1)
    R4_V_CVT_F32_U32_E32 (%1 + 2), R_VSRC(%1 + 2)
    R4_V_CVT_F32_U32_E32 50, R_VSRC(50)
    R4_V_CVT_F32_U32_E32 51, R_VSRC(51)
    R4_V_MUL_F32_E32     (%1 + 1), R_VSRC(48), (%1 + 1) ; d * sc0
    R4_V_MUL_F32_E32     (%1 + 2), R_VSRC(49), (%1 + 2) ; dmin * m0
    R4_V_MUL_F32_E32     50, R_VSRC(48), 50         ; d * sc1
    R4_V_MUL_F32_E32     51, R_VSRC(49), 51         ; dmin * m1

    ; 3. Low 5-bit nibbles: 4x dot4 against qx0 (v16..v19) -> v48
%assign _i 0
%rep 4
    R4_V_AND_B32_E32     49, 51, (%3 + _i)
    R4_V_LSHRREV_B32_E32 52, R_VSRC(9), (%2 + _i)   ; qh >> (2*g)
    R4_V_AND_B32_E32     52, 57, 52                 ; & 0x01010101
    R4_V_LSHLREV_B32_E32 52, R_IMM(4), 52
    R4_V_OR_B32_E32      49, R_VSRC(49), 52
    %if _i == 0
        R4_V_DOT4_I32_I8 48, R_VSRC(16 + _i), R_VSRC(49), R_IMM(0)
    %else
        R4_V_DOT4_I32_I8 48, R_VSRC(16 + _i), R_VSRC(49), R_VSRC(48)
    %endif
%assign _i (_i + 1)
%endrep
    R4_V_CVT_F32_I32_E32 48, R_VSRC(48)
    R4_V_MUL_F32_E32     49, R_VSRC(%1 + 1), 12     ; d * sc0 * dx0
    R4_V_FMAC_F32_E32    %4, R_VSRC(49), 48
    R4_V_MUL_F32_E32     49, R_VSRC(%1 + 2), 13     ; dmin * m0 * sx0
    R4_V_FMAC_F32_E32    %4, R_FN05, 49

    ; 4. High 5-bit nibbles: 4x dot4 against qx1 (v20..v23) -> v48
%assign _i 0
%rep 4
    R4_V_LSHRREV_B32_E32 49, R_IMM(4), (%3 + _i)
    R4_V_AND_B32_E32     49, 51, 49
    R4_V_LSHRREV_B32_E32 52, R_VSRC(10), (%2 + _i)  ; qh >> (2*g + 1)
    R4_V_AND_B32_E32     52, 57, 52
    R4_V_LSHLREV_B32_E32 52, R_IMM(4), 52
    R4_V_OR_B32_E32      49, R_VSRC(49), 52
    %if _i == 0
        R4_V_DOT4_I32_I8 48, R_VSRC(20 + _i), R_VSRC(49), R_IMM(0)
    %else
        R4_V_DOT4_I32_I8 48, R_VSRC(20 + _i), R_VSRC(49), R_VSRC(48)
    %endif
%assign _i (_i + 1)
%endrep
    R4_V_CVT_F32_I32_E32 48, R_VSRC(48)
    R4_V_MUL_F32_E32     49, R_VSRC(50), 14         ; d * sc1 * dx1
    R4_V_FMAC_F32_E32    %4, R_VSRC(49), 48
    R4_V_MUL_F32_E32     49, R_VSRC(51), 15         ; dmin * m1 * sx1
    R4_V_FMAC_F32_E32    %4, R_FN05, 49
%endmacro

%macro SWIGLU_STORE_R 3             ; g_v, u_v, byte_off
    R4_V_MUL_F32_LIT     48, 0xBFB8AA3B, %1
    R4_V_EXP_F32_E32     48, R_VSRC(48)
    R4_V_ADD_F32_E32     48, R_F1, 48
    R4_V_RCP_F32_E32     48, R_VSRC(48)
    R4_V_MUL_F32_E32     48, R_VSRC(%1), 48
    R4_V_MUL_F32_E32     48, R_VSRC(48), %2
    R4_GLOBAL_STORE_B32  49, 48, 48, %3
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
    R4_S_LOAD_B32        45, 32, 0                  ; s45 = expert_id
    R4_S_LOAD_B32        40, 34, 0                  ; s40 = uniq_mask
    R4_S_LOAD_B32        41, 36, 0                  ; s41 = uniq_slots
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      45, R_NEG(1)
    R4_S_CBRANCH_SCC0    .active
    R4_S_ENDPGM

.active:
    R4_S_LSHR_B32        12, 38, R_IMM(8)           ; n_sblks (8)
    R4_S_LSHR_B32        42, 38, R_IMM(10)          ; n_grp (2)
    R4_S_MOV_B32_LIT     14, 176
    R4_S_MUL_I32         13, 12, 14                 ; row_bytes (1408)
    R4_S_MOV_B32_LIT     14, 320
    R4_S_MUL_I32         44, 12, 14                 ; x_tok_stride (2560)

    R4_S_MOV_B32_LIT     43, 127
    R4_S_AND_B32         43, 2, 43
    R4_S_LSHL_B32        43, 43, R_IMM(2)           ; row_base

    R4_S_MUL_I32         14, 45, 39
    R4_S_MUL_I32         15, 43, 13
    R4_S_ADD_CO_U32      14, 14, 15

    ; 4 row pointers for W_gate (s[16:23]) and W_up (s[24:31])
    R4_S_ADD_CO_U32      16, 6, 14
    R4_S_ADD_CO_CI_U32   17, 7, R_IMM(0)
    R4_S_ADD_CO_U32      18, 16, 13
    R4_S_ADD_CO_CI_U32   19, 17, R_IMM(0)
    R4_S_ADD_CO_U32      20, 18, 13
    R4_S_ADD_CO_CI_U32   21, 19, R_IMM(0)
    R4_S_ADD_CO_U32      22, 20, 13
    R4_S_ADD_CO_CI_U32   23, 21, R_IMM(0)

    R4_S_ADD_CO_U32      24, 8, 14
    R4_S_ADD_CO_CI_U32   25, 9, R_IMM(0)
    R4_S_ADD_CO_U32      26, 24, 13
    R4_S_ADD_CO_CI_U32   27, 25, R_IMM(0)
    R4_S_ADD_CO_U32      28, 26, 13
    R4_S_ADD_CO_CI_U32   29, 27, R_IMM(0)
    R4_S_ADD_CO_U32      30, 28, 13
    R4_S_ADD_CO_CI_U32   31, 29, R_IMM(0)

    R4_S_MOV_B32_LIT     50, 0x3F3F3F3F
    R4_S_MOV_B32_LIT     51, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     52, 0x30303030
    R4_S_MOV_B32_LIT     57, 0x01010101
    R4_S_MOV_B32_LIT     53, 704                    ; 4 * 176 (W grp stride)
    R4_S_MOV_B32_LIT     54, 1280                   ; 4 * 320 (x grp stride)
    R4_S_MUL_I32         55, 42, 53
    R4_S_SUB_CO_U32      55, R_IMM(0), 55           ; -total_W_span
    R4_S_MUL_I32         56, 42, 54
    R4_S_SUB_CO_U32      56, R_IMM(0), 56           ; -total_x_span

    ; Per-lane static offsets
    R4_V_LSHRREV_B32_E32 48, R_IMM(3), 0            ; sb_in_wave (0..3)
    R4_V_AND_B32_E32     49, R_IMM(7), 0            ; l (0..7)
    R4_V_LSHRREV_B32_E32 8, R_IMM(1), 49            ; v8 = g (0..3)
    R4_V_AND_B32_E32     50, R_IMM(1), 49           ; p (0..1)

    ; v1 = v_w_hdr = sb_in_wave * 176
    R4_S_MOV_B32_LIT     14, 176
    R4_V_MUL_LO_U32      1, R_VSRC(48), 14
    ; v2 = v_w_qs = v1 + 48 + l * 16
    R4_V_LSHLREV_B32_E32 51, R_IMM(4), 49
    R4_V_ADD_NC_U32_E32  2, R_IMM(48), 51
    R4_V_ADD_NC_U32_E32  2, R_VSRC(1), 2
    ; v3 = v_w_qh = v1 + 16 + p * 16
    R4_V_LSHLREV_B32_E32 51, R_IMM(4), 50
    R4_V_ADD_NC_U32_E32  3, R_IMM(16), 51
    R4_V_ADD_NC_U32_E32  3, R_VSRC(1), 3

    ; v4 = v_x_hdr0 = sb_in_wave * 320 + g * 80
    R4_S_MOV_B32_LIT     14, 320
    R4_V_MUL_LO_U32      4, R_VSRC(48), 14
    R4_S_MOV_B32_LIT     14, 80
    R4_V_MUL_LO_U32      51, R_VSRC(8), 14
    R4_V_ADD_NC_U32_E32  4, R_VSRC(4), 51
    ; v5 = v_x_q0 = v4 + 8 + p * 16
    R4_V_LSHLREV_B32_E32 51, R_IMM(4), 50
    R4_V_ADD_NC_U32_E32  5, R_IMM(8), 51
    R4_V_ADD_NC_U32_E32  5, R_VSRC(4), 5

    ; v6 = sh0, v7 = sh1, v9 = 2*g, v10 = 2*g+1
    R4_V_AND_B32_E32     6, R_IMM(1), 8
    R4_V_LSHLREV_B32_E32 6, R_IMM(4), 6
    R4_V_ADD_NC_U32_E32  7, R_IMM(8), 6
    R4_V_LSHLREV_B32_E32 9, R_IMM(1), 8
    R4_V_ADD_NC_U32_E32  10, R_IMM(1), 9

    R4_S_MOV_B32         46, R_IMM(0)               ; tok_idx = 0

.tok_loop:
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done_all
    R4_S_AND_B32         14, 40, R_IMM(1)
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .next_tok

    ; Zero 8 accumulators: v56..v59 (G0..G3), v60..v63 (U0..U3)
%assign _v 56
%rep 8
    R4_V_MOV_B32_E32     _v, R_IMM(0)
%assign _v (_v + 1)
%endrep

    R4_S_MOV_B32         47, R_IMM(0)

.grp_loop:
    ; 1. Preload x_q8 ONCE into v12..v23
    R4_GLOBAL_LOAD_B64   12, 4, 10, 0
    R4_GLOBAL_LOAD_B128  16, 5, 10, 0
    R4_GLOBAL_LOAD_B64   14, 4, 10, 40
    R4_GLOBAL_LOAD_B128  20, 5, 10, 40

    ; 2. Double-buffered pipeline (3 loads/row -> wait_loadcnt 3)
    R4_GLOBAL_LOAD_B128  24, 1, 16, 0               ; G0 hdr -> A
    R4_GLOBAL_LOAD_B128  28, 3, 16, 0               ; G0 qh  -> A
    R4_GLOBAL_LOAD_B128  32, 2, 16, 0               ; G0 qs  -> A
    R4_GLOBAL_LOAD_B128  36, 1, 24, 0               ; U0 hdr -> B
    R4_GLOBAL_LOAD_B128  40, 3, 24, 0               ; U0 qh  -> B
    R4_GLOBAL_LOAD_B128  44, 2, 24, 0               ; U0 qs  -> B
    R4_S_WAIT_LOADCNT    3

    Q5K_R4_COMPUTE       24, 28, 32, 56             ; G0

    R4_GLOBAL_LOAD_B128  24, 1, 18, 0               ; G1 -> A
    R4_GLOBAL_LOAD_B128  28, 3, 18, 0
    R4_GLOBAL_LOAD_B128  32, 2, 18, 0
    R4_S_WAIT_LOADCNT    3

    Q5K_R4_COMPUTE       36, 40, 44, 60             ; U0

    R4_GLOBAL_LOAD_B128  36, 1, 26, 0               ; U1 -> B
    R4_GLOBAL_LOAD_B128  40, 3, 26, 0
    R4_GLOBAL_LOAD_B128  44, 2, 26, 0
    R4_S_WAIT_LOADCNT    3

    Q5K_R4_COMPUTE       24, 28, 32, 57             ; G1

    R4_GLOBAL_LOAD_B128  24, 1, 20, 0               ; G2 -> A
    R4_GLOBAL_LOAD_B128  28, 3, 20, 0
    R4_GLOBAL_LOAD_B128  32, 2, 20, 0
    R4_S_WAIT_LOADCNT    3

    Q5K_R4_COMPUTE       36, 40, 44, 61             ; U1

    R4_GLOBAL_LOAD_B128  36, 1, 28, 0               ; U2 -> B
    R4_GLOBAL_LOAD_B128  40, 3, 28, 0
    R4_GLOBAL_LOAD_B128  44, 2, 28, 0
    R4_S_WAIT_LOADCNT    3

    Q5K_R4_COMPUTE       24, 28, 32, 58             ; G2

    R4_GLOBAL_LOAD_B128  24, 1, 22, 0               ; G3 -> A
    R4_GLOBAL_LOAD_B128  28, 3, 22, 0
    R4_GLOBAL_LOAD_B128  32, 2, 22, 0
    R4_S_WAIT_LOADCNT    3

    Q5K_R4_COMPUTE       36, 40, 44, 62             ; U2

    R4_GLOBAL_LOAD_B128  36, 1, 30, 0               ; U3 -> B
    R4_GLOBAL_LOAD_B128  40, 3, 30, 0
    R4_GLOBAL_LOAD_B128  44, 2, 30, 0
    R4_S_WAIT_LOADCNT    3

    Q5K_R4_COMPUTE       24, 28, 32, 59             ; G3

    R4_S_WAIT_LOADCNT    0

    Q5K_R4_COMPUTE       36, 40, 44, 63             ; U3

    ; Advance offsets
    R4_V_ADD_NC_U32_E32  1, 53, 1
    R4_V_ADD_NC_U32_E32  2, 53, 2
    R4_V_ADD_NC_U32_E32  3, 53, 3
    R4_V_ADD_NC_U32_E32  4, 54, 4
    R4_V_ADD_NC_U32_E32  5, 54, 5
    R4_S_ADD_CO_U32      47, 47, R_IMM(1)
    R4_S_CMP_LT_U32      47, 42
    R4_S_CBRANCH_SCC1    .grp_loop

    ; Reset offsets for next active token if any
    R4_V_ADD_NC_U32_E32  1, 55, 1
    R4_V_ADD_NC_U32_E32  2, 55, 2
    R4_V_ADD_NC_U32_E32  3, 55, 3
    R4_V_ADD_NC_U32_E32  4, 56, 4
    R4_V_ADD_NC_U32_E32  5, 56, 5

    ; Wave32 DPP reduction across v56..v63
%assign _v 56
%rep 8
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x00B1
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x004E
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x0164
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x0168
%assign _v (_v + 1)
%endrep
    R4_V_MOV_B32_E32     48, R_IMM(64)
    R4_DS_BPERMUTE_B32   24, 48, 56
    R4_DS_BPERMUTE_B32   25, 48, 57
    R4_DS_BPERMUTE_B32   26, 48, 58
    R4_DS_BPERMUTE_B32   27, 48, 59
    R4_DS_BPERMUTE_B32   28, 48, 60
    R4_DS_BPERMUTE_B32   29, 48, 61
    R4_DS_BPERMUTE_B32   30, 48, 62
    R4_DS_BPERMUTE_B32   31, 48, 63
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     56, R_VSRC(56), 24
    R4_V_ADD_F32_E32     57, R_VSRC(57), 25
    R4_V_ADD_F32_E32     58, R_VSRC(58), 26
    R4_V_ADD_F32_E32     59, R_VSRC(59), 27
    R4_V_ADD_F32_E32     60, R_VSRC(60), 28
    R4_V_ADD_F32_E32     61, R_VSRC(61), 29
    R4_V_ADD_F32_E32     62, R_VSRC(62), 30
    R4_V_ADD_F32_E32     63, R_VSRC(63), 31

    ; Lane 0 SwiGLU + 4x store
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
    R4_V_MOV_B32_E32     49, R_IMM(0)
    SWIGLU_STORE_R       56, 60, 0
    SWIGLU_STORE_R       57, 61, 4
    SWIGLU_STORE_R       58, 62, 8
    SWIGLU_STORE_R       59, 63, 12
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
