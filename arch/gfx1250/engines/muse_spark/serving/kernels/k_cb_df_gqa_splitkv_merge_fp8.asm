; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_df_gqa_splitkv_merge_fp8.asm
; FlashDecoding LSE Merge for Batched DFlash2 GQA (d=128, n_q=8/16)
; + Direct Per-Token Dynamic OCP FP8 E4M3 Quantization (or BF16 if out_scale==0)!
; Stage 1b: 16-split Pass-1 scalar bursts + 8-split Pass-2 parallel B128 bursts
; (eliminates 96 serial waits at n_splits=32 -> 10 waits; bit-exact FP32 order).
; Target: gfx1250, Wave32, 256 (TP8) or 512 (TP4) threads/WG = 1 token
;
; Kernarg (48B):
; +0x00: u64 out_ptr (u8[M_df, 1024/2048] if out_scale!=0, else bf16[M_df, 1024/2048])
; +0x08: u64 out_scale (f32[M_df], or 0 for BF16 output)
; +0x10: u64 O_part (f32[c_active * (TP4?2:1) * n_splits, 8, 8, 128])
; +0x18: u64 ml_part (f32[c_active * (TP4?2:1) * n_splits, 8, 8, 2])
; +0x20: u32 M_df (c_active * 8)
; +0x24: u32 n_splits (2..64)
; +0x28: u64 _pad
;
; Launch: block_x = 512 (TP4) / 256 (TP8), grid_x = M_df * block_x,
;         lds_bytes = 64 (TP4) / 32 (TP8), vgprs = 64 (max used v47 -> 48 <= 64)
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_V_CVT_PK_FP8_F32_LO 3
    G1250_S_WAIT_ALU 0xff83   ; gfx1250 hazard: vm_vsrc(0)
    dd (0xD7690000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_HI 3
    dd (0xD7694000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro PACK_2F32_BF16 3 ; vdst, vlo, vhi (scratch v14, v15; s28=0x7FFF, s29=0xFFFF0000)
    R4_V_LSHRREV_B32_E32 14, R_IMM(16), (%2)
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  15, 28, (%2)
    R4_V_ADD_NC_U32_E32  15, R_VSRC(14), 15
    R4_V_LSHRREV_B32_E32 15, R_IMM(16), 15

    R4_V_LSHRREV_B32_E32 14, R_IMM(16), (%3)
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  (%1), 28, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(14), (%1)
    R4_V_AND_B32_E32     (%1), 29, (%1)
    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 15
%endmacro

%ifdef MS_SPX_TP4
GFX1250_KERNEL_DESC 256, 48, 64, 64, 0, 0x80
%else
GFX1250_KERNEL_DESC 256, 48, 32, 64, 0, 0x80
%endif
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok (0..M_df-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=out_scale, s[8:9]=O_part, s[10:11]=ml_part
    R4_S_LOAD_B64        12, 0, 32                  ; s12=M_df, s13=n_splits
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 12
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; req_idx = tok >> 3 (s14), m_in_blk = tok & 7 (s15), h = wave_id (s16)
    R4_S_LSHR_B32        14, 2, R_IMM(3)
    R4_S_AND_B32         15, 2, R_IMM(7)
    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 16, 3                    ; s16 = h (0..7 or 0..15)
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 1             ; v2 = lane * 16 (F32 B128 off within head)

    ; Base tgid = (TP4 ? (req_idx * 2 + kv_h) : req_idx) * n_splits -> s17
%ifdef MS_SPX_TP4
    R4_S_LSHR_B32        18, 16, R_IMM(3)           ; kv_h = h_global >> 3 (0..1)
    R4_S_LSHL_B32        17, 14, R_IMM(1)           ; req_idx * 2
    R4_S_ADD_CO_U32      17, 17, 18                 ; req_idx * 2 + kv_h
    R4_S_MUL_I32         17, 17, 13                 ; * n_splits
    R4_S_AND_B32         30, 16, R_IMM(7)           ; s30 = h_local (0..7)
    ; O_part base = O_part + (tgid_base << 15) + (m_in_blk << 12) + (h_local << 9)
    R4_S_LSHL_B32        18, 17, R_IMM(15)
    R4_S_LSHL_B32        19, 15, R_IMM(12)
    R4_S_ADD_CO_U32      18, 18, 19
    R4_S_LSHL_B32        19, 30, R_IMM(9)
    R4_S_ADD_CO_U32      18, 18, 19
    R4_S_ADD_CO_U32      8,  8,  18
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    ; ml_part base = ml_part + (tgid_base << 9) + (m_in_blk << 6) + (h_local << 3)
    R4_S_LSHL_B32        18, 17, R_IMM(9)
    R4_S_LSHL_B32        19, 15, R_IMM(6)
    R4_S_ADD_CO_U32      18, 18, 19
    R4_S_LSHL_B32        19, 30, R_IMM(3)
    R4_S_ADD_CO_U32      18, 18, 19
    R4_S_ADD_CO_U32      10, 10, 18
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
%else
    R4_S_MUL_I32         17, 14, 13
    ; O_part base = O_part + (tgid_base << 15) + (m_in_blk << 12) + (h << 9)
    R4_S_LSHL_B32        18, 17, R_IMM(15)
    R4_S_LSHL_B32        19, 15, R_IMM(12)
    R4_S_ADD_CO_U32      18, 18, 19
    R4_S_LSHL_B32        19, 16, R_IMM(9)
    R4_S_ADD_CO_U32      18, 18, 19
    R4_S_ADD_CO_U32      8,  8,  18
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    ; ml_part base = ml_part + (tgid_base << 9) + (m_in_blk << 6) + (h << 3)
    R4_S_LSHL_B32        18, 17, R_IMM(9)
    R4_S_LSHL_B32        19, 15, R_IMM(6)
    R4_S_ADD_CO_U32      18, 18, 19
    R4_S_LSHL_B32        19, 16, R_IMM(3)
    R4_S_ADD_CO_U32      18, 18, 19
    R4_S_ADD_CO_U32      10, 10, 18
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
%endif

    R4_S_MOV_B32_LIT     24, 32768                  ; O_part split stride
    R4_S_MOV_B32_LIT     25, 512                    ; ml_part split stride

    ; Pass 1 + Pass 2: 1-burst SGPR + parallel B128 preload for n_splits <= 8
    R4_V_MOV_B32_LIT     3, 0xFF800000
    R4_S_MOV_B32         20, 10
    R4_S_MOV_B32         21, 11
    R4_S_CMP_GE_U32      13, R_IMM(9)
    R4_S_CBRANCH_SCC1    .p1_large

    ; Issue all n_splits (2..8) scalar loads in ONE burst into s[32..47]
    R4_S_LOAD_B64        32, 20, 0
    R4_S_ADD_CO_U32      20, 20, 25
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_LOAD_B64        34, 20, 0
    %assign _k 2
    %rep 6
    R4_S_CMP_LT_U32      R_IMM(_k), 13
    R4_S_CBRANCH_SCC0    .df_ld_done
    R4_S_ADD_CO_U32      20, 20, 25
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_LOAD_B64        (32 + _k * 2), 20, 0
    %assign _k _k + 1
    %endrep
.df_ld_done:
    R4_S_WAIT_KMCNT      0

    ; Pass 1 from cached SGPRs s[32..47]
    R4_V_MOV_B32_E32     10, 32
    R4_V_MAX_NUM_F32_E32 3, R_VSRC(3), 10
    R4_V_MOV_B32_E32     10, 34
    R4_V_MAX_NUM_F32_E32 3, R_VSRC(3), 10
    %assign _k 2
    %rep 6
    R4_S_CMP_LT_U32      R_IMM(_k), 13
    R4_S_CBRANCH_SCC0    .df_p1_done
    R4_V_MOV_B32_E32     10, (32 + _k * 2)
    R4_V_MAX_NUM_F32_E32 3, R_VSRC(3), 10
    %assign _k _k + 1
    %endrep
.df_p1_done:
    ; Pass 2 (n_splits <= 8): issue all non-empty B128 loads in parallel into v[16..47]
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_V_MOV_B32_E32     8, R_IMM(0)
    R4_S_MOV_B32         18, 8
    R4_S_MOV_B32         19, 9
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    %assign _k 0
    %rep 8
    %if _k >= 2
    R4_S_CMP_LT_U32      R_IMM(_k), 13
    R4_S_CBRANCH_SCC0    .df_s_wait
    %endif
    R4_S_CMP_EQ_U32      (33 + _k * 2), R_IMM(0)
    R4_S_CBRANCH_SCC1    .df_s_iss_%[_k]
    R4_GLOBAL_LOAD_B128  (16 + _k * 4), 2, 18, 0
.df_s_iss_%[_k]:
    R4_S_ADD_CO_U32      18, 18, 24
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    %assign _k _k + 1
    %endrep
.df_s_wait:
    R4_S_WAIT_LOADCNT    0

    ; Accumulate all <= 8 splits in exact ascending order
    %assign _k 0
    %rep 8
    %if _k >= 2
    R4_S_CMP_LT_U32      R_IMM(_k), 13
    R4_S_CBRANCH_SCC0    .p2_done
    %endif
    R4_S_CMP_EQ_U32      (33 + _k * 2), R_IMM(0)
    R4_S_CBRANCH_SCC1    .df_s_acc_%[_k]
    R4_V_SUB_F32_E32     10, (32 + _k * 2), 3
    R4_V_EXP_F32_E32     10, R_VSRC(10)
    R4_V_FMAC_F32_E32    8, (33 + _k * 2), 10
    R4_V_FMAC_F32_E32    4, R_VSRC(10), (16 + _k * 4)
    R4_V_FMAC_F32_E32    5, R_VSRC(10), (17 + _k * 4)
    R4_V_FMAC_F32_E32    6, R_VSRC(10), (18 + _k * 4)
    R4_V_FMAC_F32_E32    7, R_VSRC(10), (19 + _k * 4)
.df_s_acc_%[_k]:
    %assign _k _k + 1
    %endrep
    R4_S_BRANCH          .p2_done

    ; ========================================================================
    ; Large n_splits (>= 9, e.g. 9, 16, 32, 64):
    ; Pass 1: 16-split parallel S_LOAD_B64 bursts into s[32..63] + 1-by-1 tail
    ; Pass 2: 8-split parallel S_LOAD_B64 + 8-split parallel B128 into v[16..47]
    ; ========================================================================
.p1_large:
    R4_S_MOV_B32         22, R_IMM(0)
.p1_lp16:
    R4_S_ADD_CO_U32      23, 22, R_IMM(16)
    R4_S_CMP_LT_U32      13, 23                     ; idx + 16 > n_splits?
    R4_S_CBRANCH_SCC1    .p1_lp1
    %assign _k 0
    %rep 16
    R4_S_LOAD_B64        (32 + _k * 2), 20, 0
    R4_S_ADD_CO_U32      20, 20, 25
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    %assign _k _k + 1
    %endrep
    R4_S_WAIT_KMCNT      0
    %assign _k 0
    %rep 16
    R4_V_MOV_B32_E32     10, (32 + _k * 2)
    R4_V_MAX_NUM_F32_E32 3, R_VSRC(3), 10
    %assign _k _k + 1
    %endrep
    R4_S_ADD_CO_U32      22, 22, R_IMM(16)
    R4_S_BRANCH          .p1_lp16

.p1_lp1:
    R4_S_CMP_LT_U32      22, 13
    R4_S_CBRANCH_SCC0    .p1_done
    R4_S_LOAD_B64        26, 20, 0                  ; s26=m_s, s27=l_s
    R4_S_WAIT_KMCNT      0
    R4_V_MOV_B32_E32     10, 26
    R4_V_MAX_NUM_F32_E32 3, R_VSRC(3), 10
    R4_S_ADD_CO_U32      20, 20, 25
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, R_IMM(1)
    R4_S_BRANCH          .p1_lp1
.p1_done:

    ; Pass 2: accumulate O_acc in v[4..7] and l_tot in v8
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_V_MOV_B32_E32     8, R_IMM(0)

    R4_S_MOV_B32         18, 8
    R4_S_MOV_B32         19, 9
    R4_S_MOV_B32         20, 10
    R4_S_MOV_B32         21, 11
    R4_S_MOV_B32         22, R_IMM(0)
.p2_lp8:
    R4_S_ADD_CO_U32      23, 22, R_IMM(8)
    R4_S_CMP_LT_U32      13, 23                     ; idx + 8 > n_splits?
    R4_S_CBRANCH_SCC1    .p2_lp
    %assign _k 0
    %rep 8
    R4_S_LOAD_B64        (32 + _k * 2), 20, 0
    R4_S_ADD_CO_U32      20, 20, 25
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    %assign _k _k + 1
    %endrep
    R4_S_WAIT_KMCNT      0

    ; Issue all non-empty O_part B128 loads in this 8-split block IN PARALLEL!
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    %assign _k 0
    %rep 8
    R4_S_CMP_EQ_U32      (33 + _k * 2), R_IMM(0)
    R4_S_CBRANCH_SCC1    .p2b_iss_%[_k]
    R4_GLOBAL_LOAD_B128  (16 + _k * 4), 2, 18, 0
.p2b_iss_%[_k]:
    R4_S_ADD_CO_U32      18, 18, 24
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    %assign _k _k + 1
    %endrep
    R4_S_WAIT_LOADCNT    0

    ; Accumulate all 8 splits in exact ascending order
    %assign _k 0
    %rep 8
    R4_S_CMP_EQ_U32      (33 + _k * 2), R_IMM(0)
    R4_S_CBRANCH_SCC1    .p2b_acc_%[_k]
    R4_V_SUB_F32_E32     10, (32 + _k * 2), 3
    R4_V_EXP_F32_E32     10, R_VSRC(10)
    R4_V_FMAC_F32_E32    8, (33 + _k * 2), 10
    R4_V_FMAC_F32_E32    4, R_VSRC(10), (16 + _k * 4)
    R4_V_FMAC_F32_E32    5, R_VSRC(10), (17 + _k * 4)
    R4_V_FMAC_F32_E32    6, R_VSRC(10), (18 + _k * 4)
    R4_V_FMAC_F32_E32    7, R_VSRC(10), (19 + _k * 4)
.p2b_acc_%[_k]:
    %assign _k _k + 1
    %endrep
    R4_S_ADD_CO_U32      22, 22, R_IMM(8)
    R4_S_BRANCH          .p2_lp8

.p2_lp:
    R4_S_CMP_LT_U32      22, 13
    R4_S_CBRANCH_SCC0    .p2_done
    R4_S_LOAD_B64        26, 20, 0                  ; s26=m_s, s27=l_s
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p2_next

    G1250_S_WAIT_ALU 0x6f9f   ; gfx1250 hazard: va_vdst(6)
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B128  12, 2, 18, 0
    R4_V_SUB_F32_E32     10, 26, 3
    R4_V_EXP_F32_E32     10, R_VSRC(10)             ; w_s = exp2(m_s - m_max)
    R4_V_FMAC_F32_E32    8, 27, 10                  ; l_tot += w_s * l_s
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    4, R_VSRC(10), 12
    R4_V_FMAC_F32_E32    5, R_VSRC(10), 13
    R4_V_FMAC_F32_E32    6, R_VSRC(10), 14
    R4_V_FMAC_F32_E32    7, R_VSRC(10), 15

.p2_next:
    R4_S_ADD_CO_U32      18, 18, 24
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, 25
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, R_IMM(1)
    R4_S_BRANCH          .p2_lp
.p2_done:

    ; Normalize O_acc *= rcp(l_tot)
    R4_V_RCP_F32_E32     8, R_VSRC(8)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 8
    R4_V_MUL_F32_E32     5, R_VSRC(5), 8
    R4_V_MUL_F32_E32     6, R_VSRC(6), 8
    R4_V_MUL_F32_E32     7, R_VSRC(7), 8

    ; Check if out_scale != 0 -> FP8 output, else BF16 output
    R4_S_OR_B32          23, 6, 7
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .out_bf16

    ; --- Direct FP8 E4M3 Output ---
    R4_S_MOV_B32_LIT     28, 0x7FFFFFFF
    R4_V_AND_B32_E32     9,  28, 4
    R4_V_AND_B32_E32     10, 28, 5
    R4_V_MAX_NUM_F32_E32 9,  R_VSRC(9), 10
    R4_V_AND_B32_E32     10, 28, 6
    R4_V_MAX_NUM_F32_E32 9,  R_VSRC(9), 10
    R4_V_AND_B32_E32     10, 28, 7
    R4_V_MAX_NUM_F32_E32 9,  R_VSRC(9), 10

    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     10, R_IMM(_xor), 1
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 10
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    R4_DS_BPERMUTE_B32   11, 10, 9
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 9, R_VSRC(9), 11
    %assign _xor _xor >> 1
    %endrep

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_lds
    R4_S_LSHL_B32        28, 16, R_IMM(2)
    R4_V_MOV_B32_E32     10, 28
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    R4_DS_STORE_B32      10, 9, 0
    R4_S_WAIT_DSCNT      0
.sk_lds:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BARRIER

    R4_V_MOV_B32_E32     10, R_IMM(0)
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    R4_DS_LOAD_B32       9,  10, 0
    R4_DS_LOAD_B32       11, 10, 4
    R4_DS_LOAD_B32       12, 10, 8
    R4_DS_LOAD_B32       13, 10, 12
    R4_DS_LOAD_B32       14, 10, 16
    R4_DS_LOAD_B32       15, 10, 20
    R4_DS_LOAD_B32       16, 10, 24
    R4_DS_LOAD_B32       17, 10, 28
    R4_S_WAIT_DSCNT      0

    R4_V_MAX_NUM_F32_E32 9,  R_VSRC(9),  11
    R4_V_MAX_NUM_F32_E32 12, R_VSRC(12), 13
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15
    R4_V_MAX_NUM_F32_E32 16, R_VSRC(16), 17
    R4_V_MAX_NUM_F32_E32 9,  R_VSRC(9),  12
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 16
    R4_V_MAX_NUM_F32_E32 9,  R_VSRC(9),  14         ; v9 = amax (waves 0..7)
%ifdef MS_SPX_TP4
    G1250_S_WAIT_ALU 0x6f9f   ; gfx1250 hazard: va_vdst(6)
    R4_DS_LOAD_B32       11, 10, 32
    G1250_S_WAIT_ALU 0x2f9f   ; gfx1250 hazard: va_vdst(2)
    R4_DS_LOAD_B32       12, 10, 36
    R4_DS_LOAD_B32       13, 10, 40
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    R4_DS_LOAD_B32       14, 10, 44
    R4_DS_LOAD_B32       15, 10, 48
    R4_DS_LOAD_B32       16, 10, 52
    R4_DS_LOAD_B32       17, 10, 56
    R4_DS_LOAD_B32       18, 10, 60
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 12
    R4_V_MAX_NUM_F32_E32 13, R_VSRC(13), 14
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(15), 16
    R4_V_MAX_NUM_F32_E32 17, R_VSRC(17), 18
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 13
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(15), 17
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 15
    R4_V_MAX_NUM_F32_E32 9,  R_VSRC(9),  11         ; v9 = amax across all 16 waves
%endif

    R4_S_MOV_B32_LIT     28, 0x43DC0000             ; 440.0f
    R4_S_MOV_B32_LIT     29, 0x3B14F209             ; 1.0f / 440.0f
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 9
    R4_V_MUL_F32_E32     10, 29, 9
    R4_V_MOV_B32_E32     11, R_F1
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 11         ; scale
    R4_V_RCP_F32_E32     12, R_VSRC(9)
    R4_V_MUL_F32_E32     12, 28, 12
    R4_V_CNDMASK_B32_E32 12, R_VSRC(12), 11         ; inv_scale

    ; Thread 0 stores out_scale[tok]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_sc
    R4_S_LSHL_B32        28, 2, R_IMM(2)
    R4_V_MOV_B32_E32     13, 28
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  13, 10, 6, 0
.sk_sc:
    R4_S_MOV_B32         S_EXEC_LO, 29

    ; out_fp8 += tok * (TP4 ? 2048 : 1024); store 4 FP8s at tid * 4
%ifdef MS_SPX_TP4
    R4_S_LSHL_B32        28, 2, R_IMM(11)
%else
    R4_S_LSHL_B32        28, 2, R_IMM(10)
%endif
    R4_S_ADD_CO_U32      4, 4, 28
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 0

    R4_V_MUL_F32_E32     4, R_VSRC(4), 12
    R4_V_MUL_F32_E32     5, R_VSRC(5), 12
    R4_V_MUL_F32_E32     6, R_VSRC(6), 12
    R4_V_MUL_F32_E32     7, R_VSRC(7), 12
    G1250_V_CVT_PK_FP8_F32_LO 13, 4, 5
    G1250_V_CVT_PK_FP8_F32_HI 13, 6, 7
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  14, 13, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.out_bf16:
    ; out_bf16 += tok * (TP4 ? 4096 : 2048); store 4 BF16s (8B) at tid * 8
%ifdef MS_SPX_TP4
    R4_S_LSHL_B32        28, 2, R_IMM(12)
%else
    R4_S_LSHL_B32        28, 2, R_IMM(11)
%endif
    R4_S_ADD_CO_U32      4, 4, 28
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_MOV_B32_LIT     28, 0x00007FFF
    R4_S_MOV_B32_LIT     29, 0xFFFF0000
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 0
    PACK_2F32_BF16       12, 4, 5
    PACK_2F32_BF16       13, 6, 7
    G1250_S_WAIT_ALU 0xbf9f   ; gfx1250 hazard: va_vdst(11)
    R4_GLOBAL_STORE_B32  10, 12, 4, 0
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  10, 13, 4, 4
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
