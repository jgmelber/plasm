; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/q4_kernels/k_moe_gu_q5k_b8_sr.asm - RDNA4 (gfx1201)
; TRUE Single-Read B=8 MoE Gate+Up+SwiGLU Q5_K (48 VGPRs, 0 B LDS)
;
; Flips .grp_loop OUTSIDE and active tokens (0..7) INSIDE:
;   - Loads Gate and Up Q5_K super-blocks (hdr, qs, qh) ONCE from GDDR6!
;   - Unpacks scales + 5-bit q_lo/q_hi ONCE per super-block (zero per-token unpack!)
;   - Dots against all active tokens in uniq_mask (x_q8 is 20 KiB -> 100% L1/L2 hit!)
;   - Keeps acc_g[0..7] (v32..v39) + acc_u[0..7] (v40..v47) in VGPRs -> 48 VGPRs!
;
; Same 64-byte kernarg ABI as k_moe_gu_q5k_b128.asm.
; Launch: block_x = 32, grid_x = 64 * 512 * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
RDNA4_KERNEL_DESC 256, 64, 0, 48, 0, 0x80
times (256 - 64) db 0

; Unpack Q5_K header (v20..v23), qs (v24..v27), qh (v12..v15) ->
;   v20=d*sc0, v21=dmin*m0, v22=d*sc1, v23=dmin*m1
;   v24..v27 = 5-bit q_lo[0..3], v28..v31 = 5-bit q_hi[0..3]
%macro Q5K_UNPACK_WEIGHTS 0
    R4_V_CVT_F32_F16_E32 28, R_VSRC(20)             ; d
    R4_V_LSHRREV_B32_E32 20, R_IMM(16), 20
    R4_V_CVT_F32_F16_E32 29, R_VSRC(20)             ; dmin

    R4_V_AND_B32_E32     30, 50, 21
    R4_V_AND_B32_E32     31, 51, 23
    R4_V_LSHRREV_B32_E32 20, R_IMM(2), 21
    R4_V_AND_B32_E32     20, 52, 20
    R4_V_OR_B32_E32      31, R_VSRC(31), 20
    R4_V_CMP_LE_U32_E32  R_IMM(2), 7
    R4_V_CNDMASK_B32_E32 20, R_VSRC(30), 31         ; sc_word

    R4_V_AND_B32_E32     30, 50, 22
    R4_V_LSHRREV_B32_E32 31, R_IMM(4), 23
    R4_V_AND_B32_E32     31, 51, 31
    R4_V_LSHRREV_B32_E32 21, R_IMM(2), 22
    R4_V_AND_B32_E32     21, 52, 21
    R4_V_OR_B32_E32      31, R_VSRC(31), 21
    R4_V_CNDMASK_B32_E32 23, R_VSRC(30), 31         ; m_word

    R4_V_BFE_U32         21, R_VSRC(20), R_VSRC(5), R_IMM(8)
    R4_V_BFE_U32         22, R_VSRC(23), R_VSRC(5), R_IMM(8)
    R4_V_BFE_U32         30, R_VSRC(20), R_VSRC(6), R_IMM(8)
    R4_V_BFE_U32         31, R_VSRC(23), R_VSRC(6), R_IMM(8)
    R4_V_CVT_F32_U32_E32 21, R_VSRC(21)
    R4_V_CVT_F32_U32_E32 22, R_VSRC(22)
    R4_V_CVT_F32_U32_E32 30, R_VSRC(30)
    R4_V_CVT_F32_U32_E32 31, R_VSRC(31)
    R4_V_MUL_F32_E32     20, R_VSRC(28), 21         ; d * sc0
    R4_V_MUL_F32_E32     21, R_VSRC(29), 22         ; dmin * m0
    R4_V_MUL_F32_E32     22, R_VSRC(28), 30         ; d * sc1
    R4_V_MUL_F32_E32     23, R_VSRC(29), 31         ; dmin * m1

    ; v8 = 2*g, v9 = 2*g + 1
    R4_V_LSHLREV_B32_E32 8, R_IMM(1), 7
    R4_V_ADD_NC_U32_E32  9, R_IMM(1), 8

    ; Unpack q_hi[0..3] -> v28..v31 (using v10 as temp)
%assign _j 0
%rep 4
    R4_V_LSHRREV_B32_E32 (28 + _j), R_IMM(4), (24 + _j)
    R4_V_AND_B32_E32     (28 + _j), 51, (28 + _j)
    R4_V_LSHRREV_B32_E32 10, R_VSRC(9), (12 + _j)
    R4_V_AND_B32_E32     10, 55, 10
    R4_V_LSHLREV_B32_E32 10, R_IMM(4), 10
    R4_V_OR_B32_E32      (28 + _j), R_VSRC(28 + _j), 10
%assign _j (_j + 1)
%endrep

    ; Unpack q_lo[0..3] -> v24..v27 (in place)
%assign _j 0
%rep 4
    R4_V_AND_B32_E32     (24 + _j), 51, (24 + _j)
    R4_V_LSHRREV_B32_E32 10, R_VSRC(8), (12 + _j)
    R4_V_AND_B32_E32     10, 55, 10
    R4_V_LSHLREV_B32_E32 10, R_IMM(4), 10
    R4_V_OR_B32_E32      (24 + _j), R_VSRC(24 + _j), 10
%assign _j (_j + 1)
%endrep
%endmacro

%macro Q5K_DOT_TOK 2                ; tok_idx (0..7), acc_v
    %if (%1) == 0
        R4_S_AND_B32     14, 40, R_IMM(1)
    %else
        R4_S_LSHR_B32    14, 40, R_IMM(%1)
        R4_S_AND_B32     14, 14, R_IMM(1)
    %endif
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%skip_t

    %if (%1) == 0
        R4_GLOBAL_LOAD_B64   8,  3, 10, 0
        R4_GLOBAL_LOAD_B128  12, 4, 10, 0
        R4_GLOBAL_LOAD_B64   10, 3, 10, 40
        R4_GLOBAL_LOAD_B128  16, 4, 10, 40
    %else
        R4_S_MUL_I32         14, 44, R_IMM(%1)
        R4_S_ADD_CO_U32      56, 10, 14
        R4_S_ADD_CO_CI_U32   57, 11, R_IMM(0)
        R4_GLOBAL_LOAD_B64   8,  3, 56, 0
        R4_GLOBAL_LOAD_B128  12, 4, 56, 0
        R4_GLOBAL_LOAD_B64   10, 3, 56, 40
        R4_GLOBAL_LOAD_B128  16, 4, 56, 40
    %endif
    R4_S_WAIT_LOADCNT    0

    R4_V_DOT4_I32_I8     12, R_VSRC(12), R_VSRC(24), R_IMM(0)
    R4_V_DOT4_I32_I8     12, R_VSRC(13), R_VSRC(25), R_VSRC(12)
    R4_V_DOT4_I32_I8     12, R_VSRC(14), R_VSRC(26), R_VSRC(12)
    R4_V_DOT4_I32_I8     12, R_VSRC(15), R_VSRC(27), R_VSRC(12)
    R4_V_CVT_F32_I32_E32 12, R_VSRC(12)
    R4_V_MUL_F32_E32     13, R_VSRC(20), 8
    R4_V_FMAC_F32_E32    %2, R_VSRC(13), 12
    R4_V_MUL_F32_E32     13, R_VSRC(21), 9
    R4_V_FMAC_F32_E32    %2, R_FN05, 13

    R4_V_DOT4_I32_I8     16, R_VSRC(16), R_VSRC(28), R_IMM(0)
    R4_V_DOT4_I32_I8     16, R_VSRC(17), R_VSRC(29), R_VSRC(16)
    R4_V_DOT4_I32_I8     16, R_VSRC(18), R_VSRC(30), R_VSRC(16)
    R4_V_DOT4_I32_I8     16, R_VSRC(19), R_VSRC(31), R_VSRC(16)
    R4_V_CVT_F32_I32_E32 16, R_VSRC(16)
    R4_V_MUL_F32_E32     17, R_VSRC(22), 10
    R4_V_FMAC_F32_E32    %2, R_VSRC(17), 16
    R4_V_MUL_F32_E32     17, R_VSRC(23), 11
    R4_V_FMAC_F32_E32    %2, R_FN05, 17
%%skip_t:
%endmacro

%macro SWIGLU_STORE_TOK 3           ; tok_idx, acc_g, acc_u
    %if (%1) == 0
        R4_S_AND_B32     14, 40, R_IMM(1)
    %else
        R4_S_LSHR_B32    14, 40, R_IMM(%1)
        R4_S_AND_B32     14, 14, R_IMM(1)
    %endif
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%skip_store

    R4_V_ADD_F32_DPP     %2, %2, %2, 0x00B1
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x00B1
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x004E
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x004E
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x0164
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x0164
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x0168
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x0168
    R4_V_MOV_B32_E32     8, R_IMM(64)
    R4_DS_BPERMUTE_B32   9, 8, %2
    R4_DS_BPERMUTE_B32   10, 8, %3
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     %2, R_VSRC(%2), 9
    R4_V_ADD_F32_E32     %3, R_VSRC(%3), 10

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_V_MUL_F32_LIT     8, 0xBFB8AA3B, %2
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_RCP_F32_E32     8, R_VSRC(8)
    R4_V_MUL_F32_E32     8, R_VSRC(%2), 8
    R4_V_MUL_F32_E32     8, R_VSRC(8), %3

    %if (%1) == 0
        R4_S_AND_B32     48, 41, R_IMM(7)
    %else
        R4_S_LSHR_B32    48, 41, R_IMM((%1) * 4)
        R4_S_AND_B32     48, 48, R_IMM(7)
    %endif
    R4_S_LSHL_B32        48, 48, R_IMM(11)
    R4_S_LSHL_B32        49, 43, R_IMM(2)
    R4_S_ADD_CO_U32      48, 48, 49
    %if (%1) > 0
        R4_S_MOV_B32_LIT 49, ((%1) << 14)
        R4_S_ADD_CO_U32  48, 48, 49
    %endif
    R4_S_ADD_CO_U32      48, 4, 48
    R4_S_ADD_CO_CI_U32   49, 5, R_IMM(0)
    R4_V_MOV_B32_E32     9, R_IMM(0)
    R4_GLOBAL_STORE_B32  9, 8, 48, 0
    R4_S_MOV_B32         S_EXEC_LO, 14
%%skip_store:
%endmacro

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B256       32, 0, 32
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        45, 2, R_IMM(9)            ; u = tgid_x >> 9
    R4_S_LSHL_B32        45, 45, R_IMM(2)
    R4_S_ADD_CO_U32      32, 32, 45
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, 45
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      36, 36, 45
    R4_S_ADD_CO_CI_U32   37, 37, R_IMM(0)
    R4_S_LOAD_B32        45, 32, 0
    R4_S_LOAD_B32        40, 34, 0
    R4_S_LOAD_B32        41, 36, 0
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      45, R_NEG(1)
    R4_S_CBRANCH_SCC0    .active
    R4_S_ENDPGM

.active:
    R4_S_LSHR_B32        12, 38, R_IMM(8)           ; n_sb = K / 256
    R4_S_LSHR_B32        42, 38, R_IMM(10)          ; n_grp = K / 1024 (2 for K=2048)
    R4_S_MOV_B32_LIT     14, 176
    R4_S_MUL_I32         13, 12, 14                 ; row_bytes = n_sb * 176
    R4_S_MOV_B32_LIT     14, 320
    R4_S_MUL_I32         44, 12, 14                 ; tok_x_bytes = n_sb * 320

    R4_S_MOV_B32_LIT     43, 511
    R4_S_AND_B32         43, 2, 43                  ; row = tgid & 511
    R4_S_MUL_I32         14, 45, 39                 ; e * exp_stride
    R4_S_MUL_I32         15, 43, 13                 ; row * row_bytes
    R4_S_ADD_CO_U32      14, 14, 15
    R4_S_ADD_CO_U32      16, 6, 14                  ; s[16:17] = W_gate[e, row]
    R4_S_ADD_CO_CI_U32   17, 7, R_IMM(0)
    R4_S_ADD_CO_U32      24, 8, 14                  ; s[24:25] = W_up[e, row]
    R4_S_ADD_CO_CI_U32   25, 9, R_IMM(0)

    R4_S_MOV_B32_LIT     50, 0x3F3F3F3F
    R4_S_MOV_B32_LIT     51, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     52, 0x30303030
    R4_S_MOV_B32_LIT     55, 0x01010101
    R4_S_MOV_B32_LIT     53, 704                    ; 4 * 176 bytes/grp
    R4_S_MOV_B32_LIT     54, 1280                   ; 4 * 320 bytes/grp

    ; Lane mapping: sb=lane>>3, sub=lane&7, g=sub>>1, h=sub&1
    R4_V_LSHRREV_B32_E32 28, R_IMM(3), 0
    R4_V_AND_B32_E32     29, R_IMM(7), 0
    R4_V_LSHRREV_B32_E32 7, R_IMM(1), 29
    R4_V_AND_B32_E32     30, R_IMM(1), 29
    R4_S_MOV_B32_LIT     14, 176
    R4_V_MUL_LO_U32      1, R_VSRC(28), 14          ; v1 = hdr_off
    R4_V_LSHLREV_B32_E32 31, R_IMM(4), 29
    R4_V_ADD_NC_U32_E32  2, R_IMM(48), 31
    R4_V_ADD_NC_U32_E32  2, R_VSRC(1), 2            ; v2 = qs_off
    R4_S_MOV_B32_LIT     14, 320
    R4_V_MUL_LO_U32      3, R_VSRC(28), 14
    R4_S_MOV_B32_LIT     14, 80
    R4_V_MUL_LO_U32      31, R_VSRC(7), 14
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 31           ; v3 = x_ds_off
    R4_V_LSHLREV_B32_E32 31, R_IMM(4), 30
    R4_V_ADD_NC_U32_E32  4, R_IMM(8), 31
    R4_V_ADD_NC_U32_E32  4, R_VSRC(3), 4            ; v4 = x_q_off
    R4_V_AND_B32_E32     5, R_IMM(1), 7
    R4_V_LSHLREV_B32_E32 5, R_IMM(4), 5             ; v5 = (g & 1) * 16
    R4_V_ADD_NC_U32_E32  6, R_IMM(8), 5             ; v6 = (g & 1) * 16 + 8

    ; Zero acc_g[0..7] (v32..v39) and acc_u[0..7] (v40..v47)
%assign _i 32
%rep 16
    R4_V_MOV_B32_E32     _i, R_IMM(0)
%assign _i (_i + 1)
%endrep

    R4_S_MOV_B32         47, R_IMM(0)
.grp_loop:
    ; Compute qh_off in v8 = v1 + 16 + (lane & 1) * 16
    R4_V_AND_B32_E32     8, R_IMM(1), 0
    R4_V_LSHLREV_B32_E32 8, R_IMM(4), 8
    R4_V_ADD_NC_U32_E32  8, R_IMM(16), 8
    R4_V_ADD_NC_U32_E32  8, R_VSRC(1), 8

    ; --- Load & Unpack GATE ONCE for all active tokens ---
    R4_GLOBAL_LOAD_B128  20, 1, 16, 0               ; gate header
    R4_GLOBAL_LOAD_B128  24, 2, 16, 0               ; gate qs
    R4_GLOBAL_LOAD_B128  12, 8, 16, 0               ; gate qh
    R4_S_WAIT_LOADCNT    0
    Q5K_UNPACK_WEIGHTS
%assign _t 0
%rep 8
    Q5K_DOT_TOK          _t, (32 + _t)
%assign _t (_t + 1)
%endrep

    ; Recompute qh_off in v8
    R4_V_AND_B32_E32     8, R_IMM(1), 0
    R4_V_LSHLREV_B32_E32 8, R_IMM(4), 8
    R4_V_ADD_NC_U32_E32  8, R_IMM(16), 8
    R4_V_ADD_NC_U32_E32  8, R_VSRC(1), 8

    ; --- Load & Unpack UP ONCE for all active tokens ---
    R4_GLOBAL_LOAD_B128  20, 1, 24, 0               ; up header
    R4_GLOBAL_LOAD_B128  24, 2, 24, 0               ; up qs
    R4_GLOBAL_LOAD_B128  12, 8, 24, 0               ; up qh
    R4_S_WAIT_LOADCNT    0
    Q5K_UNPACK_WEIGHTS
%assign _t 0
%rep 8
    Q5K_DOT_TOK          _t, (40 + _t)
%assign _t (_t + 1)
%endrep

    R4_V_ADD_NC_U32_E32  1, 53, 1
    R4_V_ADD_NC_U32_E32  2, 53, 2
    R4_V_ADD_NC_U32_E32  3, 54, 3
    R4_V_ADD_NC_U32_E32  4, 54, 4
    R4_S_ADD_CO_U32      47, 47, R_IMM(1)
    R4_S_CMP_LT_U32      47, 42
    R4_S_CBRANCH_SCC1    .grp_loop

    ; --- Reduce, SwiGLU, and store each active token ---
%assign _t 0
%rep 8
    SWIGLU_STORE_TOK     _t, (32 + _t), (40 + _t)
%assign _t (_t + 1)
%endrep
    R4_S_ENDPGM
