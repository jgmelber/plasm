; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/q4_kernels/k_moe_gu_q4k_b8_sr_q8.asm - RDNA4 (gfx1201)
; TRUE Single-Read B=8 MoE Gate+Up+SwiGLU + Inline Q8_1 Quant (Q4_K)
; 48 VGPRs, 1024 B LDS, block_x = 256 (8 Wave32s x 4 rows = 32 contiguous rows)
;
; Eliminates FP32 ACT_EXP_GATE global writes + 40 k_quant_q8_1 dispatches + 40 barriers!
;   - Each WG owns (u = tgid >> 4, blk = tgid & 15) -> 32 contiguous rows [blk*32..blk*32+31]
;   - 8 Wave32s each compute 4 rows using 100%-coalesced b128 single-read Q4_K loads
;   - Lane 0 of each wave writes SwiGLU(g, u) to LDS[tok * 128 + local_row * 4] (1024 B)
;   - After 1 WG barrier, Wave 0 runs WAVE32_QUANT_Q8_1 per active token directly to ACT_EXP_G_Q8!
;
; Same 64-byte kernarg ABI as k_moe_gu_q4k_b8_sr.asm (arg0 = out_q8_1 instead of out_f32).
; Launch: block_x = 256, grid_x = 64 * 16 * 256, lds_bytes = 1024
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 64, 1024, 48, 0, 0x80
times (256 - 64) db 0

; Unpack Q4_K header (v20..v23) -> v20=d*sc0, v21=dmin*m0, v22=d*sc1, v23=dmin*m1
; Unpack Q4_K qs (v24..v27) -> v24..v27=q_lo, v28..v31=q_hi
%macro Q4K_UNPACK_WEIGHTS 0
    R4_V_CVT_F32_F16_E32 28, R_VSRC(20)
    R4_V_LSHRREV_B32_E32 20, R_IMM(16), 20
    R4_V_CVT_F32_F16_E32 29, R_VSRC(20)

    R4_V_AND_B32_E32     30, 50, 21
    R4_V_AND_B32_E32     31, 51, 23
    R4_V_LSHRREV_B32_E32 20, R_IMM(2), 21
    R4_V_AND_B32_E32     20, 52, 20
    R4_V_OR_B32_E32      31, R_VSRC(31), 20
    R4_V_CMP_LE_U32_E32  R_IMM(2), 7
    R4_V_CNDMASK_B32_E32 20, R_VSRC(30), 31

    R4_V_AND_B32_E32     30, 50, 22
    R4_V_LSHRREV_B32_E32 31, R_IMM(4), 23
    R4_V_AND_B32_E32     31, 51, 31
    R4_V_LSHRREV_B32_E32 21, R_IMM(2), 22
    R4_V_AND_B32_E32     21, 52, 21
    R4_V_OR_B32_E32      31, R_VSRC(31), 21
    R4_V_CNDMASK_B32_E32 23, R_VSRC(30), 31

    R4_V_BFE_U32         21, R_VSRC(20), R_VSRC(5), R_IMM(8)
    R4_V_BFE_U32         22, R_VSRC(23), R_VSRC(5), R_IMM(8)
    R4_V_BFE_U32         30, R_VSRC(20), R_VSRC(6), R_IMM(8)
    R4_V_BFE_U32         31, R_VSRC(23), R_VSRC(6), R_IMM(8)
    R4_V_CVT_F32_U32_E32 21, R_VSRC(21)
    R4_V_CVT_F32_U32_E32 22, R_VSRC(22)
    R4_V_CVT_F32_U32_E32 30, R_VSRC(30)
    R4_V_CVT_F32_U32_E32 31, R_VSRC(31)
    R4_V_MUL_F32_E32     20, R_VSRC(28), 21
    R4_V_MUL_F32_E32     21, R_VSRC(29), 22
    R4_V_MUL_F32_E32     22, R_VSRC(28), 30
    R4_V_MUL_F32_E32     23, R_VSRC(29), 31

    R4_V_LSHRREV_B32_E32 28, R_IMM(4), 24
    R4_V_LSHRREV_B32_E32 29, R_IMM(4), 25
    R4_V_LSHRREV_B32_E32 30, R_IMM(4), 26
    R4_V_LSHRREV_B32_E32 31, R_IMM(4), 27
    R4_V_AND_B32_E32     28, 51, 28
    R4_V_AND_B32_E32     29, 51, 29
    R4_V_AND_B32_E32     30, 51, 30
    R4_V_AND_B32_E32     31, 51, 31
    R4_V_AND_B32_E32     24, 51, 24
    R4_V_AND_B32_E32     25, 51, 25
    R4_V_AND_B32_E32     26, 51, 26
    R4_V_AND_B32_E32     27, 51, 27
%endmacro

%macro Q4K_DOT_TOK 2                ; tok_idx (0..7), acc_v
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

; Reduce acc_g (%2), acc_u (%3), compute SwiGLU, store to LDS[tok*128 + local_row*4]
; s59 = local_row * 4
%macro SWIGLU_LDS_TOK 3             ; tok_idx, acc_g, acc_u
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
    R4_V_MOV_B32_E32     9, 59                      ; v9 = local_row * 4
    R4_DS_STORE_B32      9, 8, ((%1) * 128)
    R4_S_MOV_B32         S_EXEC_LO, 14
%%skip_store:
%endmacro

; Wave 0: load 32 floats from LDS[tok*128 + lane*4], quantize to Q8_1, store to ACT_EXP_G_Q8
; s43 = blk (0..15), s[4:5] = out_q8_base, v1 = lane * 4
%macro QUANT_STORE_TOK 1            ; tok_idx (0..7)
    %if (%1) == 0
        R4_S_AND_B32     14, 40, R_IMM(1)
    %else
        R4_S_LSHR_B32    14, 40, R_IMM(%1)
        R4_S_AND_B32     14, 14, R_IMM(1)
    %endif
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%skip_q

    R4_DS_LOAD_B32       2, 1, ((%1) * 128)
    R4_S_WAIT_DSCNT      0

    ; out_ptr = out_q8_base + (tok * 5120) + (slot_t * 640) + (blk * 40)
    %if (%1) == 0
        R4_S_AND_B32     48, 41, R_IMM(7)
    %else
        R4_S_LSHR_B32    48, 41, R_IMM((%1) * 4)
        R4_S_AND_B32     48, 48, R_IMM(7)
    %endif
    R4_S_MOV_B32_LIT     49, 640
    R4_S_MUL_I32         48, 48, 49
    R4_S_ADD_CO_U32      48, 48, 46                 ; + blk * 40
    %if (%1) > 0
        R4_S_MOV_B32_LIT 49, ((%1) * 5120)
        R4_S_ADD_CO_U32  48, 48, 49
    %endif
    R4_S_ADD_CO_U32      48, 4, 48
    R4_S_ADD_CO_CI_U32   49, 5, R_IMM(0)

    WAVE32_QUANT_Q8_1    2, 0, 48, 8, 50
%%skip_q:
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid_x (0..1023)
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B256       32, 0, 32
    R4_S_WAIT_KMCNT      0

    ; Extract wave_id (0..7) -> s46, lane_id (0..31) -> v0
    R4_V_LSHRREV_B32_E32 28, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 46, 28                   ; s46 = wave_id (0..7)
    R4_V_AND_B32_E32     0, R_IMM(31), 0            ; v0  = lane_id (0..31)

    ; u = tgid_x >> 4 (0..63), blk = tgid_x & 15 (0..15)
    R4_S_LSHR_B32        45, 2, R_IMM(4)
    R4_S_LSHL_B32        45, 45, R_IMM(2)
    R4_S_ADD_CO_U32      32, 32, 45
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, 45
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      36, 36, 45
    R4_S_ADD_CO_CI_U32   37, 37, R_IMM(0)
    R4_S_LOAD_B32        45, 32, 0                  ; expert id e
    R4_S_LOAD_B32        40, 34, 0                  ; uniq_mask (8-bit)
    R4_S_LOAD_B32        41, 36, 0                  ; uniq_slots (8x4-bit)
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      45, R_NEG(1)
    R4_S_CBRANCH_SCC0    .active
    R4_S_ENDPGM

.active:
    R4_S_LSHR_B32        12, 38, R_IMM(8)           ; n_sb = K / 256
    R4_S_LSHR_B32        42, 38, R_IMM(10)          ; n_grp = K / 1024 (2 for K=2048)
    R4_S_MOV_B32_LIT     14, 144
    R4_S_MUL_I32         13, 12, 14                 ; row_bytes = n_sb * 144
    R4_S_MOV_B32_LIT     14, 320
    R4_S_MUL_I32         44, 12, 14                 ; tok_x_bytes = n_sb * 320

    ; blk = tgid & 15; first_local_row = wave_id * 4; row = blk * 32 + first_local_row
    R4_S_AND_B32         43, 2, R_IMM(15)           ; s43 = blk (0..15)
    R4_S_LSHL_B32        59, 46, R_IMM(2)           ; s59 = wave_id * 4 (local_row)
    R4_S_LSHL_B32        14, 43, R_IMM(5)           ; blk * 32
    R4_S_ADD_CO_U32      15, 14, 59                 ; row = blk*32 + wave_id*4
    R4_S_LSHL_B32        59, 59, R_IMM(2)           ; s59 = local_row * 4 (LDS byte offset)

    R4_S_MUL_I32         14, 45, 39                 ; e * exp_stride
    R4_S_MUL_I32         15, 15, 13                 ; row * row_bytes
    R4_S_ADD_CO_U32      14, 14, 15
    R4_S_ADD_CO_U32      16, 6, 14                  ; s[16:17] = W_gate[e, row]
    R4_S_ADD_CO_CI_U32   17, 7, R_IMM(0)
    R4_S_ADD_CO_U32      24, 8, 14                  ; s[24:25] = W_up[e, row]
    R4_S_ADD_CO_CI_U32   25, 9, R_IMM(0)

    R4_S_MOV_B32_LIT     50, 0x3F3F3F3F
    R4_S_MOV_B32_LIT     51, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     52, 0x30303030
    R4_S_MOV_B32_LIT     53, 576                    ; 4 * 144 bytes/grp
    R4_S_MOV_B32_LIT     54, 1280                   ; 4 * 320 bytes/grp
    R4_S_MUL_I32         60, 42, 53                 ; s60 = n_grp * 576
    R4_S_SUB_CO_U32      60, R_IMM(0), 60           ; s60 = -n_grp * 576 (reset delta)
    R4_S_MUL_I32         61, 42, 54                 ; s61 = n_grp * 1280
    R4_S_SUB_CO_U32      61, R_IMM(0), 61           ; s61 = -n_grp * 1280 (reset delta)

    ; Lane mapping: sb=lane>>3, sub=lane&7, g=sub>>1, h=sub&1
    R4_V_LSHRREV_B32_E32 28, R_IMM(3), 0
    R4_V_AND_B32_E32     29, R_IMM(7), 0
    R4_V_LSHRREV_B32_E32 7, R_IMM(1), 29
    R4_V_AND_B32_E32     30, R_IMM(1), 29
    R4_S_MOV_B32_LIT     14, 144
    R4_V_MUL_LO_U32      1, R_VSRC(28), 14          ; v1 = hdr_off
    R4_V_LSHLREV_B32_E32 31, R_IMM(4), 29
    R4_V_ADD_NC_U32_E32  2, R_IMM(16), 31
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

    R4_S_MOV_B32         58, R_IMM(0)               ; row_iter = 0..3
.row_loop:
    ; Zero acc_g[0..7] (v32..v39) and acc_u[0..7] (v40..v47)
%assign _i 32
%rep 16
    R4_V_MOV_B32_E32     _i, R_IMM(0)
%assign _i (_i + 1)
%endrep

    R4_S_MOV_B32         47, R_IMM(0)
.grp_loop:
    R4_GLOBAL_LOAD_B128  20, 1, 16, 0
    R4_GLOBAL_LOAD_B128  24, 2, 16, 0
    R4_S_WAIT_LOADCNT    0
    Q4K_UNPACK_WEIGHTS
%assign _t 0
%rep 8
    Q4K_DOT_TOK          _t, (32 + _t)
%assign _t (_t + 1)
%endrep

    R4_GLOBAL_LOAD_B128  20, 1, 24, 0
    R4_GLOBAL_LOAD_B128  24, 2, 24, 0
    R4_S_WAIT_LOADCNT    0
    Q4K_UNPACK_WEIGHTS
%assign _t 0
%rep 8
    Q4K_DOT_TOK          _t, (40 + _t)
%assign _t (_t + 1)
%endrep

    R4_V_ADD_NC_U32_E32  1, 53, 1
    R4_V_ADD_NC_U32_E32  2, 53, 2
    R4_V_ADD_NC_U32_E32  3, 54, 3
    R4_V_ADD_NC_U32_E32  4, 54, 4
    R4_S_ADD_CO_U32      47, 47, R_IMM(1)
    R4_S_CMP_LT_U32      47, 42
    R4_S_CBRANCH_SCC1    .grp_loop

    ; Reduce, SwiGLU, and store each active token to LDS
%assign _t 0
%rep 8
    SWIGLU_LDS_TOK       _t, (32 + _t), (40 + _t)
%assign _t (_t + 1)
%endrep

    ; Advance to next row (4 rows per wave)
    R4_S_ADD_CO_U32      58, 58, R_IMM(1)
    R4_S_CMP_LT_U32      58, R_IMM(4)
    R4_S_CBRANCH_SCC0    .rows_done
    R4_S_ADD_CO_U32      59, 59, R_IMM(4)           ; local_row * 4 += 4
    R4_S_ADD_CO_U32      16, 16, 13                 ; W_gate += row_bytes
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      24, 24, 13                 ; W_up += row_bytes
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    ; Reset v1..v4 back by -n_grp * stride
    R4_V_ADD_NC_U32_E32  1, 60, 1
    R4_V_ADD_NC_U32_E32  2, 60, 2
    R4_V_ADD_NC_U32_E32  3, 61, 3
    R4_V_ADD_NC_U32_E32  4, 61, 4
    R4_S_BRANCH          .row_loop

.rows_done:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Only Wave 0 quantizes & stores Q8_1 blocks for all active tokens!
    R4_S_CMP_EQ_U32      46, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wave0_quant
    R4_S_ENDPGM

.wave0_quant:
    R4_S_MUL_I32         46, 43, R_IMM(40)          ; s46 = blk * 40
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = lane * 4
%assign _t 0
%rep 8
    QUANT_STORE_TOK      _t
%assign _t (_t + 1)
%endrep
    R4_S_ENDPGM
