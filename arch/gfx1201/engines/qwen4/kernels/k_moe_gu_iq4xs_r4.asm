; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_moe_gu_iq4xs_r4.asm - RDNA4 (gfx1201) R=4 MoE Gate+Up+SwiGLU IQ4_XS
; High-throughput B=4 (up to B=6) kernel:
;   - R=4 rows/WG, 8 lanes/SB (each lane = 1 full 32-elem sub-block b=0..7!)
;   - 4 SBs (1024 elems) per Wave32 in ONE pass (only 2 iters for K=2048!)
;   - global_load_b128 for IQ4_XS qs and Q8_1 qx_lo/qx_hi; b64 for IQ4_XS hdr
;   - 8x dot4 accumulated into 1 i32 per 32-elem sub-block (1 cvt + 1 fmac!)
;   - Double-buffered staggered s_wait_loadcnt 2 across G0,U0,G1,U1,G2,U2,G3,U3
;   - 48 VGPRs (16 waves/SIMD max occupancy, 0 LDS)
;
; Kernarg (64B) - identical ABI to k_moe_gu_iq4xs.asm.
; Launch: block_x = 32, grid_x = (n_uniq * 128) * 32
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 48, 0, 0x80
times (256 - 64) db 0

; Unpack 4 nibbles from src_v (at bit offset 0 or 4) via LUT v9 -> packed i8x4 in v35,
; then dot4 with qx_v into i32 acc v33 (if first=1, src2=R_IMM(0), else R_VSRC(33)).
%macro IQ4XS_NIBBLE4_DOT 4          ; src_v, hi_shift (0 or 4), qx_v, is_first (0 or 1)
    %if (%2) == 0
        R4_V_AND_B32_E32     39, R_IMM(15), %1
    %else
        R4_V_BFE_U32         39, R_VSRC(%1), R_IMM(4), R_IMM(4)
    %endif
    R4_V_LSHLREV_B32_E32 39, R_IMM(2), 39
    R4_DS_BPERMUTE_B32   35, 39, 9

    R4_V_BFE_U32         39, R_VSRC(%1), R_IMM(8 + (%2)), R_IMM(4)
    R4_V_LSHLREV_B32_E32 39, R_IMM(2), 39
    R4_DS_BPERMUTE_B32   36, 39, 9

    R4_V_BFE_U32         39, R_VSRC(%1), R_IMM(16 + (%2)), R_IMM(4)
    R4_V_LSHLREV_B32_E32 39, R_IMM(2), 39
    R4_DS_BPERMUTE_B32   37, 39, 9

    R4_V_BFE_U32         39, R_VSRC(%1), R_IMM(24 + (%2)), R_IMM(4)
    R4_V_LSHLREV_B32_E32 39, R_IMM(2), 39
    R4_DS_BPERMUTE_B32   38, 39, 9

    R4_S_WAIT_DSCNT      0

    R4_V_LSHLREV_B32_E32 36, R_IMM(8), 36
    R4_V_OR_B32_E32      35, R_VSRC(35), 36
    R4_V_LSHLREV_B32_E32 37, R_IMM(16), 37
    R4_V_OR_B32_E32      35, R_VSRC(35), 37
    R4_V_LSHLREV_B32_E32 38, R_IMM(24), 38
    R4_V_OR_B32_E32      35, R_VSRC(35), 38

    %if (%4) == 1
        R4_V_DOT4_I32_I8 33, R_VSRC(35), R_VSRC(%3), R_IMM(0)
    %else
        R4_V_DOT4_I32_I8 33, R_VSRC(35), R_VSRC(%3), R_VSRC(33)
    %endif
%endmacro

; Compute 1 IQ4_XS row (4 SBs in wave) from hdr(H..H+1) and qs(Q..Q+3)
; against preloaded x_q8: dx=v10, qx_lo=v11..14, qx_hi=v15..18.
; Accumulates into acc_v. Clobbers H..H+1 and v32..v39.
%macro IQ4XS_R4_COMPUTE 3           ; H_vbase, Q_vbase, acc_v
    ; Unpack d and scale dl = d * (ls - 32) -> v32
    R4_V_CVT_F32_F16_E32 32, R_VSRC(%1)             ; d
    R4_V_LSHRREV_B32_E32 %1, R_IMM(16), %1          ; scales_h
    R4_V_LSHRREV_B32_E32 35, R_VSRC(6), (%1 + 1)    ; scales_l >> (4*b)
    R4_V_AND_B32_E32     35, R_IMM(15), 35
    R4_V_LSHRREV_B32_E32 36, R_VSRC(7), %1          ; scales_h >> (2*b)
    R4_V_AND_B32_E32     36, R_IMM(3), 36
    R4_V_LSHLREV_B32_E32 36, R_IMM(4), 36
    R4_V_OR_B32_E32      35, R_VSRC(35), 36         ; ls (0..63)
    R4_V_SUB_NC_U32_E32  35, R_VSRC(35), 8          ; ls - 32
    R4_V_CVT_F32_I32_E32 35, R_VSRC(35)
    R4_V_MUL_F32_E32     32, R_VSRC(32), 35         ; dl = d * (ls - 32)
    R4_V_MUL_F32_E32     32, R_VSRC(32), 10         ; dl * dx

    ; 8x dot4 (4 low nibbles with qx_lo, 4 high nibbles with qx_hi) -> 1 i32 acc v33
    IQ4XS_NIBBLE4_DOT    (%2 + 0), 0, 11, 1
    IQ4XS_NIBBLE4_DOT    (%2 + 1), 0, 12, 0
    IQ4XS_NIBBLE4_DOT    (%2 + 2), 0, 13, 0
    IQ4XS_NIBBLE4_DOT    (%2 + 3), 0, 14, 0
    IQ4XS_NIBBLE4_DOT    (%2 + 0), 4, 15, 0
    IQ4XS_NIBBLE4_DOT    (%2 + 1), 4, 16, 0
    IQ4XS_NIBBLE4_DOT    (%2 + 2), 4, 17, 0
    IQ4XS_NIBBLE4_DOT    (%2 + 3), 4, 18, 0

    R4_V_CVT_F32_I32_E32 33, R_VSRC(33)
    R4_V_FMAC_F32_E32    %3, R_VSRC(32), 33
%endmacro

%macro SWIGLU_STORE_R 3             ; g_v, u_v, byte_off
    R4_V_MUL_F32_LIT     35, 0xBFB8AA3B, %1
    R4_V_EXP_F32_E32     35, R_VSRC(35)
    R4_V_ADD_F32_E32     35, R_F1, 35
    R4_V_RCP_F32_E32     35, R_VSRC(35)
    R4_V_MUL_F32_E32     35, R_VSRC(%1), 35
    R4_V_MUL_F32_E32     35, R_VSRC(35), %2
    R4_GLOBAL_STORE_B32  36, 35, 48, %3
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
    ; Build 16-entry IQ4_NL byte LUT in v9 (lanes 0..15)
    R4_S_MOV_B32_LIT     50, 0xBFAD9881
    R4_S_MOV_B32_LIT     51, 0xF6EADDCF
    R4_S_MOV_B32_LIT     52, 0x26190D01
    R4_S_MOV_B32_LIT     53, 0x71594535
    R4_V_LSHRREV_B32_E32 35, R_IMM(2), 0
    R4_V_MOV_B32_E32     36, 51
    R4_V_MOV_B32_E32     37, 52
    R4_V_MOV_B32_E32     38, 53
    R4_V_MOV_B32_E32     9, 50
    R4_V_CMP_EQ_U32_E32  R_IMM(1), 35
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 36
    R4_V_CMP_EQ_U32_E32  R_IMM(2), 35
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 37
    R4_V_CMP_EQ_U32_E32  R_IMM(3), 35
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 38
    R4_V_AND_B32_E32     35, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 35, R_IMM(3), 35
    R4_V_BFE_U32         9, R_VSRC(9), R_VSRC(35), R_IMM(8)

    R4_S_LSHR_B32        12, 38, R_IMM(8)           ; n_sblks (8)
    R4_S_LSHR_B32        42, 38, R_IMM(10)          ; n_grp (2)
    R4_S_MOV_B32_LIT     14, 136
    R4_S_MUL_I32         13, 12, 14                 ; row_bytes (1088)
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

    R4_S_MOV_B32_LIT     53, 544                    ; 4 * 136 (W grp stride)
    R4_S_MOV_B32_LIT     54, 1280                   ; 4 * 320 (x grp stride)
    R4_S_MUL_I32         55, 42, 53
    R4_S_SUB_CO_U32      55, R_IMM(0), 55           ; -total_W_span
    R4_S_MUL_I32         56, 42, 54
    R4_S_SUB_CO_U32      56, R_IMM(0), 56           ; -total_x_span

    ; Per-lane static offsets: sb_in_wave = lane >> 3 (0..3), b = lane & 7 (0..7)
    R4_V_LSHRREV_B32_E32 35, R_IMM(3), 0            ; sb_in_wave
    R4_V_AND_B32_E32     36, R_IMM(7), 0            ; b

    ; v1 = v_w_hdr = sb_in_wave * 136
    R4_S_MOV_B32_LIT     14, 136
    R4_V_MUL_LO_U32      1, R_VSRC(35), 14
    ; v2 = v_w_qs = v1 + 8 + b * 16
    R4_V_LSHLREV_B32_E32 37, R_IMM(4), 36
    R4_V_ADD_NC_U32_E32  2, R_IMM(8), 37
    R4_V_ADD_NC_U32_E32  2, R_VSRC(1), 2

    ; v3 = v_x_dx = sb_in_wave * 320 + b * 40
    R4_S_MOV_B32_LIT     14, 320
    R4_V_MUL_LO_U32      3, R_VSRC(35), 14
    R4_V_MUL_LO_U32      37, R_VSRC(36), R_IMM(40)
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 37
    R4_V_ADD_NC_U32_E32  4, R_IMM(8), 3             ; v4 = v_x_qlo
    R4_V_ADD_NC_U32_E32  5, R_IMM(24), 3            ; v5 = v_x_qhi

    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 36            ; v6 = 4 * b
    R4_V_LSHLREV_B32_E32 7, R_IMM(1), 36            ; v7 = 2 * b
    R4_V_MOV_B32_E32     8, R_IMM(32)               ; v8 = 32

    R4_S_MOV_B32         46, R_IMM(0)               ; tok_idx = 0

.tok_loop:
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done_all
    R4_S_AND_B32         14, 40, R_IMM(1)
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .next_tok

%assign _v 40
%rep 8
    R4_V_MOV_B32_E32     _v, R_IMM(0)
%assign _v (_v + 1)
%endrep

    R4_S_MOV_B32         47, R_IMM(0)

.grp_loop:
    ; 1. Preload x_q8 ONCE into v10..v18
    R4_GLOBAL_LOAD_B32   10, 3, 10, 0               ; dx
    R4_GLOBAL_LOAD_B128  11, 4, 10, 0               ; qx_lo[0..3]
    R4_GLOBAL_LOAD_B128  15, 5, 10, 0               ; qx_hi[0..3]

    ; 2. Double-buffered pipeline (2 loads/row -> wait_loadcnt 2)
    R4_GLOBAL_LOAD_B64   20, 1, 16, 0               ; G0 hdr -> A
    R4_GLOBAL_LOAD_B128  22, 2, 16, 0               ; G0 qs  -> A
    R4_GLOBAL_LOAD_B64   26, 1, 24, 0               ; U0 hdr -> B
    R4_GLOBAL_LOAD_B128  28, 2, 24, 0               ; U0 qs  -> B
    R4_S_WAIT_LOADCNT    2

    IQ4XS_R4_COMPUTE     20, 22, 40                 ; G0

    R4_GLOBAL_LOAD_B64   20, 1, 18, 0               ; G1 -> A
    R4_GLOBAL_LOAD_B128  22, 2, 18, 0
    R4_S_WAIT_LOADCNT    2

    IQ4XS_R4_COMPUTE     26, 28, 44                 ; U0

    R4_GLOBAL_LOAD_B64   26, 1, 26, 0               ; U1 -> B
    R4_GLOBAL_LOAD_B128  28, 2, 26, 0
    R4_S_WAIT_LOADCNT    2

    IQ4XS_R4_COMPUTE     20, 22, 41                 ; G1

    R4_GLOBAL_LOAD_B64   20, 1, 20, 0               ; G2 -> A
    R4_GLOBAL_LOAD_B128  22, 2, 20, 0
    R4_S_WAIT_LOADCNT    2

    IQ4XS_R4_COMPUTE     26, 28, 45                 ; U1

    R4_GLOBAL_LOAD_B64   26, 1, 28, 0               ; U2 -> B
    R4_GLOBAL_LOAD_B128  28, 2, 28, 0
    R4_S_WAIT_LOADCNT    2

    IQ4XS_R4_COMPUTE     20, 22, 42                 ; G2

    R4_GLOBAL_LOAD_B64   20, 1, 22, 0               ; G3 -> A
    R4_GLOBAL_LOAD_B128  22, 2, 22, 0
    R4_S_WAIT_LOADCNT    2

    IQ4XS_R4_COMPUTE     26, 28, 46                 ; U2

    R4_GLOBAL_LOAD_B64   26, 1, 30, 0               ; U3 -> B
    R4_GLOBAL_LOAD_B128  28, 2, 30, 0
    R4_S_WAIT_LOADCNT    2

    IQ4XS_R4_COMPUTE     20, 22, 43                 ; G3

    R4_S_WAIT_LOADCNT    0

    IQ4XS_R4_COMPUTE     26, 28, 47                 ; U3

    ; Advance offsets
    R4_V_ADD_NC_U32_E32  1, 53, 1
    R4_V_ADD_NC_U32_E32  2, 53, 2
    R4_V_ADD_NC_U32_E32  3, 54, 3
    R4_V_ADD_NC_U32_E32  4, 54, 4
    R4_V_ADD_NC_U32_E32  5, 54, 5
    R4_S_ADD_CO_U32      47, 47, R_IMM(1)
    R4_S_CMP_LT_U32      47, 42
    R4_S_CBRANCH_SCC1    .grp_loop

    ; Reset offsets for next active token if any
    R4_V_ADD_NC_U32_E32  1, 55, 1
    R4_V_ADD_NC_U32_E32  2, 55, 2
    R4_V_ADD_NC_U32_E32  3, 56, 3
    R4_V_ADD_NC_U32_E32  4, 56, 4
    R4_V_ADD_NC_U32_E32  5, 56, 5

    ; Wave32 DPP reduction across v40..v47
%assign _v 40
%rep 8
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x00B1
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x004E
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x0164
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x0168
%assign _v (_v + 1)
%endrep
    R4_V_MOV_B32_E32     35, R_IMM(64)
    R4_DS_BPERMUTE_B32   20, 35, 40
    R4_DS_BPERMUTE_B32   21, 35, 41
    R4_DS_BPERMUTE_B32   22, 35, 42
    R4_DS_BPERMUTE_B32   23, 35, 43
    R4_DS_BPERMUTE_B32   24, 35, 44
    R4_DS_BPERMUTE_B32   25, 35, 45
    R4_DS_BPERMUTE_B32   26, 35, 46
    R4_DS_BPERMUTE_B32   27, 35, 47
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     40, R_VSRC(40), 20
    R4_V_ADD_F32_E32     41, R_VSRC(41), 21
    R4_V_ADD_F32_E32     42, R_VSRC(42), 22
    R4_V_ADD_F32_E32     43, R_VSRC(43), 23
    R4_V_ADD_F32_E32     44, R_VSRC(44), 24
    R4_V_ADD_F32_E32     45, R_VSRC(45), 25
    R4_V_ADD_F32_E32     46, R_VSRC(46), 26
    R4_V_ADD_F32_E32     47, R_VSRC(47), 27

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
    R4_V_MOV_B32_E32     36, R_IMM(0)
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
