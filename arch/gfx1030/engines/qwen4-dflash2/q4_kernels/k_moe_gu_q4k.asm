; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_moe_gu_q4k.asm - RDNA4 (gfx1201) Deduplicated B=4 MoE Q4_K
; Reads W_gate[e,row] & W_up[e,row] ONCE for all tokens t in uniq_mask[u]!
;
; Kernarg (64B):
;   +0x00: u64 out_f32      (ACT_EXP_GATE[4, 8, 512])
;   +0x08: u64 W_gate_base
;   +0x10: u64 W_up_base
;   +0x18: u64 x_q8_1_base  (ACT_CUR_Q8[4, 2048], stride 2560B)
;   +0x20: u64 uniq_ids     (u32[32], 0xFFFFFFFF = unused)
;   +0x28: u64 uniq_mask    (u32[32], 4-bit token mask)
;   +0x30: u64 uniq_slots   (u32[32], 4 packed slot bytes)
;   +0x38: u32 K            (2048)
;   +0x3C: u32 exp_stride
; Launch: block_x = 32, grid_x = (32 * 512) * 32
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 48, 0, 0x80
times (256 - 64) db 0

; Unpack Q4_K scales & mins from s20..s23 into v[%1..%1+3] (d*sc0, dmin*m0, d*sc1, dmin*m1)
%macro Q4K_UNPACK_SCALES 1          ; dst_v_base (4 consecutive VGPRs)
    R4_V_CVT_F32_F16_E32 4, 20
    R4_S_LSHR_B32        20, 20, R_IMM(16)
    R4_V_CVT_F32_F16_E32 5, 20
    R4_S_AND_B32         24, 21, 50
    R4_S_AND_B32         25, 22, 50
    R4_S_AND_B32         26, 23, 51
    R4_S_LSHR_B32        14, 21, R_IMM(2)
    R4_S_AND_B32         14, 14, 52
    R4_S_OR_B32          26, 26, 14
    R4_S_LSHR_B32        27, 23, R_IMM(4)
    R4_S_AND_B32         27, 27, 51
    R4_S_LSHR_B32        14, 22, R_IMM(2)
    R4_S_AND_B32         14, 14, 52
    R4_S_OR_B32          27, 27, 14
    R4_V_MOV_B32_E32     1, 26
    R4_V_MOV_B32_E32     2, 27
    R4_V_CMP_LE_U32_E32  R_IMM(2), 25
    R4_V_CNDMASK_B32_E32 13, 24, 1
    R4_V_CNDMASK_B32_E32 14, 25, 2
    R4_V_BFE_U32         (%1+0), R_VSRC(13), R_VSRC(23), R_IMM(8)
    R4_V_BFE_U32         (%1+1), R_VSRC(14), R_VSRC(23), R_IMM(8)
    R4_V_BFE_U32         (%1+2), R_VSRC(13), R_VSRC(24), R_IMM(8)
    R4_V_BFE_U32         (%1+3), R_VSRC(14), R_VSRC(24), R_IMM(8)
    R4_V_CVT_F32_U32_E32 (%1+0), R_VSRC(%1+0)
    R4_V_CVT_F32_U32_E32 (%1+1), R_VSRC(%1+1)
    R4_V_CVT_F32_U32_E32 (%1+2), R_VSRC(%1+2)
    R4_V_CVT_F32_U32_E32 (%1+3), R_VSRC(%1+3)
    R4_V_MUL_F32_E32     (%1+0), R_VSRC(4), (%1+0)
    R4_V_MUL_F32_E32     (%1+1), R_VSRC(5), (%1+1)
    R4_V_MUL_F32_E32     (%1+2), R_VSRC(4), (%1+2)
    R4_V_MUL_F32_E32     (%1+3), R_VSRC(5), (%1+3)
%endmacro

; Dot pre-unpacked gate (v40/v41, scales v15..18) & up (v42/v43, scales v26..29) against x[t]
%macro Q4K_DEDUP_TOK 4              ; tok_idx (0..5), x_sbase (even), gate_acc_v, up_acc_v
    R4_S_AND_B32         14, 36, R_IMM(1 << (%1))
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%skip_t
    R4_GLOBAL_LOAD_B64   8, 21, %2, 0               ; dx0, sx0
    R4_GLOBAL_LOAD_B32   7, 22, %2, 0               ; qx0
    R4_GLOBAL_LOAD_B64   10, 21, %2, 40             ; dx1, sx1
    R4_GLOBAL_LOAD_B32   12, 22, %2, 40             ; qx1
    R4_S_WAIT_LOADCNT    0

    ; Gate acc (%3)
    R4_V_DOT4_I32_I8     13, R_VSRC(7), R_VSRC(40), R_IMM(0)
    R4_V_CVT_F32_I32_E32 13, R_VSRC(13)
    R4_V_MUL_F32_E32     14, R_VSRC(15), 8
    R4_V_FMAC_F32_E32    %3, R_VSRC(14), 13
    R4_V_MUL_F32_E32     14, R_VSRC(16), 9
    R4_V_FMAC_F32_E32    %3, 53, 14

    R4_V_DOT4_I32_I8     13, R_VSRC(12), R_VSRC(41), R_IMM(0)
    R4_V_CVT_F32_I32_E32 13, R_VSRC(13)
    R4_V_MUL_F32_E32     14, R_VSRC(17), 10
    R4_V_FMAC_F32_E32    %3, R_VSRC(14), 13
    R4_V_MUL_F32_E32     14, R_VSRC(18), 11
    R4_V_FMAC_F32_E32    %3, 53, 14

    ; Up acc (%4)
    R4_V_DOT4_I32_I8     13, R_VSRC(7), R_VSRC(42), R_IMM(0)
    R4_V_CVT_F32_I32_E32 13, R_VSRC(13)
    R4_V_MUL_F32_E32     14, R_VSRC(26), 8
    R4_V_FMAC_F32_E32    %4, R_VSRC(14), 13
    R4_V_MUL_F32_E32     14, R_VSRC(27), 9
    R4_V_FMAC_F32_E32    %4, 53, 14

    R4_V_DOT4_I32_I8     13, R_VSRC(12), R_VSRC(43), R_IMM(0)
    R4_V_CVT_F32_I32_E32 13, R_VSRC(13)
    R4_V_MUL_F32_E32     14, R_VSRC(28), 10
    R4_V_FMAC_F32_E32    %4, R_VSRC(14), 13
    R4_V_MUL_F32_E32     14, R_VSRC(29), 11
    R4_V_FMAC_F32_E32    %4, 53, 14
%%skip_t:
%endmacro

%macro STORE_DEDUP_TOK 3            ; tok_idx (0..5), gate_acc_v, up_acc_v
    R4_S_AND_B32         14, 36, R_IMM(1 << (%1))
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%skip_st
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x00B1
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x004E
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x0164
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x0168
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x00B1
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x004E
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x0164
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x0168
    R4_V_MOV_B32_E32     7, R_IMM(64)
    R4_DS_BPERMUTE_B32   8, 7, %2
    R4_DS_BPERMUTE_B32   9, 7, %3
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(%2), 8
    R4_V_ADD_F32_E32     2, R_VSRC(%3), 9

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_V_MUL_F32_LIT     3, 0xBFB8AA3B, 1
    R4_V_EXP_F32_E32     3, R_VSRC(3)
    R4_V_ADD_F32_E32     3, R_F1, 3
    R4_V_RCP_F32_E32     3, R_VSRC(3)
    R4_V_MUL_F32_E32     1, R_VSRC(1), 3
    R4_V_MUL_F32_E32     1, R_VSRC(1), 2

    ; dst = out_f32 + (tok * 4096 + slot_t * 512 + row) * 4 (4-bit nibble slot!)
    %if (%1) == 0
        R4_S_AND_B32     18, 37, R_IMM(7)
    %else
        R4_S_LSHR_B32    18, 37, R_IMM((%1) * 4)
        R4_S_AND_B32     18, 18, R_IMM(7)
    %endif
    R4_S_LSHL_B32        18, 18, R_IMM(11)          ; slot_t * 2048
    R4_S_LSHL_B32        19, 38, R_IMM(2)           ; row * 4
    R4_S_ADD_CO_U32      18, 18, 19
    %if (%1) > 0
        R4_S_MOV_B32_LIT 19, ((%1) * 16384)
        R4_S_ADD_CO_U32  18, 18, 19
    %endif
    R4_S_ADD_CO_U32      28, 4, 18
    R4_S_ADD_CO_CI_U32   29, 5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 1, 28, 0
    R4_S_MOV_B32         S_EXEC_LO, 14
%%skip_st:
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = u*512 + row
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=W_gate, s[8:9]=W_up, s[10:11]=x0
    R4_S_LOAD_B256       28, 0, 32                  ; s[28:29]=u_ids, s[30:31]=u_mask, s[32:33]=u_slots, s34=K, s35=exp_stride
    R4_S_WAIT_KMCNT      0

    ; Load e = uniq_ids[u]; early-exit in 3 cycles if unused (0xFFFFFFFF)!
    R4_S_LSHR_B32        39, 2, R_IMM(9)            ; s39 = u (0..31)
    R4_S_LSHL_B32        39, 39, R_IMM(2)           ; u * 4
    R4_S_ADD_CO_U32      28, 28, 39
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, 39
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    R4_S_ADD_CO_U32      32, 32, 39
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_LOAD_B32        45, 28, 0                  ; s45 = expert_id
    R4_S_LOAD_B32        36, 30, 0                  ; s36 = uniq_mask
    R4_S_LOAD_B32        37, 32, 0                  ; s37 = uniq_slots
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      45, R_NEG(1)
    R4_S_CBRANCH_SCC0    .active
    R4_S_ENDPGM

.active:
    R4_S_LSHR_B32        12, 34, R_IMM(8)           ; s12 = n_sblks = K >> 8
    R4_S_MOV_B32_LIT     16, 144
    R4_S_MOV_B32_LIT     17, 320
    R4_S_MUL_I32         13, 12, 16                 ; row_bytes
    R4_S_MUL_I32         44, 12, 17                 ; x_tok_stride = 2560

    R4_S_MOV_B32_LIT     38, 511
    R4_S_AND_B32         38, 2, 38                  ; s38 = row (0..511)
    R4_S_MUL_I32         39, 38, 13
    R4_S_MUL_I32         14, 45, 35                 ; expert_id * exp_stride
    R4_S_ADD_CO_U32      14, 14, 39
    R4_S_ADD_CO_U32      6, 6, 14                   ; W_gate_ptr
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 14                   ; W_up_ptr
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; 6 x_q8_1 pointers: s[10:11]=x0, s[54:55]=x1, s[56:57]=x2, s[58:59]=x3, s[60:61]=x4, s[62:63]=x5
    R4_S_ADD_CO_U32      54, 10, 44
    R4_S_ADD_CO_CI_U32   55, 11, R_IMM(0)
    R4_S_ADD_CO_U32      56, 54, 44
    R4_S_ADD_CO_CI_U32   57, 55, R_IMM(0)
    R4_S_ADD_CO_U32      58, 56, 44
    R4_S_ADD_CO_CI_U32   59, 57, R_IMM(0)
    R4_S_ADD_CO_U32      60, 58, 44
    R4_S_ADD_CO_CI_U32   61, 59, R_IMM(0)
    R4_S_ADD_CO_U32      62, 60, 44
    R4_S_ADD_CO_CI_U32   63, 61, R_IMM(0)

    R4_S_MOV_B32_LIT     50, 0x3F3F3F3F
    R4_S_MOV_B32_LIT     51, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     52, 0x30303030
    R4_S_MOV_B32_LIT     53, 0xBE000000

    ; Zero 12 accumulators (v32..v39 for t=0..3, v44..v47 for t=4..5)
%assign _v 32
%rep 8
    R4_V_MOV_B32_E32     _v, R_IMM(0)
%assign _v (_v + 1)
%endrep
    R4_V_MOV_B32_E32     44, R_IMM(0)
    R4_V_MOV_B32_E32     45, R_IMM(0)
    R4_V_MOV_B32_E32     46, R_IMM(0)
    R4_V_MOV_B32_E32     47, R_IMM(0)

    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0             ; v3 = lane * 4
    R4_V_LSHRREV_B32_E32 25, R_IMM(3), 0            ; v25 = g
    R4_S_MOV_B32_LIT     14, 80
    R4_V_MUL_LO_U32      21, R_VSRC(25), 14
    R4_V_AND_B32_E32     22, R_IMM(7), 0
    R4_V_LSHLREV_B32_E32 22, R_IMM(2), 22
    R4_V_ADD_NC_U32_E32  22, R_IMM(8), 22
    R4_V_ADD_NC_U32_E32  22, R_VSRC(21), 22
    R4_V_AND_B32_E32     23, R_IMM(1), 25
    R4_V_LSHLREV_B32_E32 23, R_IMM(4), 23
    R4_V_ADD_NC_U32_E32  24, R_IMM(8), 23

    R4_S_MOV_B32         15, R_IMM(0)

.sb_loop:
    ; Load W_gate & W_up super-blocks ONCE for ALL active tokens!
    R4_S_LOAD_B128       20, 6, 0                   ; gate hdr -> s20..23
    R4_S_LOAD_B128       40, 8, 0                   ; up hdr   -> s40..43
    R4_GLOBAL_LOAD_B32   6, 3, 6, 16                ; v6  = gate qs
    R4_GLOBAL_LOAD_B32   19, 3, 8, 16               ; v19 = up qs
    R4_S_WAIT_KMCNT      0

    Q4K_UNPACK_SCALES    15                         ; v15..18 = gate scales/mins
    R4_S_MOV_B32         20, 40
    R4_S_MOV_B32         21, 41
    R4_S_MOV_B32         22, 42
    R4_S_MOV_B32         23, 43
    Q4K_UNPACK_SCALES    26                         ; v26..29 = up scales/mins

    R4_S_WAIT_LOADCNT    0

    ; Unpack gate (v40/v41) & up (v42/v43) nibbles ONCE!
    R4_V_AND_B32_E32     40, 51, 6
    R4_V_LSHRREV_B32_E32 41, R_IMM(4), 6
    R4_V_AND_B32_E32     41, 51, 41
    R4_V_AND_B32_E32     42, 51, 19
    R4_V_LSHRREV_B32_E32 43, R_IMM(4), 19
    R4_V_AND_B32_E32     43, 51, 43

    ; Reuse W across all active tokens in uniq_mask (s36)!
    Q4K_DEDUP_TOK        0, 10, 32, 36
    Q4K_DEDUP_TOK        1, 54, 33, 37
    Q4K_DEDUP_TOK        2, 56, 34, 38
    Q4K_DEDUP_TOK        3, 58, 35, 39
    Q4K_DEDUP_TOK        4, 60, 44, 45
    Q4K_DEDUP_TOK        5, 62, 46, 47

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 17
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      54, 54, 17
    R4_S_ADD_CO_CI_U32   55, 55, R_IMM(0)
    R4_S_ADD_CO_U32      56, 56, 17
    R4_S_ADD_CO_CI_U32   57, 57, R_IMM(0)
    R4_S_ADD_CO_U32      58, 58, 17
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)
    R4_S_ADD_CO_U32      60, 60, 17
    R4_S_ADD_CO_CI_U32   61, 61, R_IMM(0)
    R4_S_ADD_CO_U32      62, 62, 17
    R4_S_ADD_CO_CI_U32   63, 63, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC1    .sb_loop

    STORE_DEDUP_TOK      0, 32, 36
    STORE_DEDUP_TOK      1, 33, 37
    STORE_DEDUP_TOK      2, 34, 38
    STORE_DEDUP_TOK      3, 35, 39
    STORE_DEDUP_TOK      4, 44, 45
    STORE_DEDUP_TOK      5, 46, 47
    R4_S_ENDPGM
