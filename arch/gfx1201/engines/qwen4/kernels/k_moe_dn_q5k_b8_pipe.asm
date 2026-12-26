; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/q4_kernels/k_moe_dn_q5k_b8_pipe.asm - RDNA4 (gfx1201)
; 2x Double-Buffered Pipelined B=8 MoE Down Q5_K (48 VGPRs, 0 B LDS)
;
; Zero-K-loop b128 (16 lanes/SB x 2 SBs = ALL K=512 in parallel).
; Reuses raw weight registers (v11..v14 hdr, v20..v21 qs, v22..v23 qh)
; IMMEDIATELY after unpacking expert u into (v16..v19 scales, v24..v27 q5)
; to prefetch expert u+1's 3 GDDR6 weight loads at <= 48 VGPRs!
;
; Same 64-byte kernarg ABI as k_moe_dn_q5k_b8.asm.
; Launch: block_x = 32, grid_x = 2048 * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 48, 0, 0x80
times (256 - 64) db 0

; Find lowest set bit (0..7) of non-zero 8-bit mask in s36 -> s45
; Clobbers s14, s15
%macro FIND_FIRST_TOK 0
    R4_S_MOV_B32         45, R_IMM(0)
    R4_S_MOV_B32         15, 36
    R4_S_AND_B32         14, 15, R_IMM(15)
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%lo4
    R4_S_ADD_CO_U32      45, 45, R_IMM(4)
    R4_S_LSHR_B32        15, 15, R_IMM(4)
%%lo4:
    R4_S_AND_B32         14, 15, R_IMM(3)
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%lo2
    R4_S_ADD_CO_U32      45, 45, R_IMM(2)
    R4_S_LSHR_B32        15, 15, R_IMM(2)
%%lo2:
    R4_S_AND_B32         14, 15, R_IMM(1)
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%done
    R4_S_ADD_CO_U32      45, 45, R_IMM(1)
%%done:
%endmacro

; Issue topk_w (s47) + x_q8 (v28..v31 ds, v36..v39 qx) loads for token s45 using s37 (uniq_slots)
%macro ISSUE_TOK_X_LOAD 0
    R4_S_LSHL_B32        14, 45, R_IMM(2)
    R4_S_LSHR_B32        46, 37, 14
    R4_S_AND_B32         46, 46, R_IMM(7)           ; slot_t
    R4_S_LSHL_B32        14, 45, R_IMM(3)
    R4_S_OR_B32          46, 14, 46                 ; linear idx = t*8 + slot_t
    R4_S_LSHL_B32        14, 46, R_IMM(2)
    R4_S_ADD_CO_U32      48, 10, 14
    R4_S_ADD_CO_CI_U32   49, 11, R_IMM(0)
    R4_S_LOAD_B32        47, 48, 0
    R4_S_MOV_B32_LIT     14, 640
    R4_S_MUL_I32         14, 46, 14
    R4_S_ADD_CO_U32      48, 8, 14
    R4_S_ADD_CO_CI_U32   49, 9, R_IMM(0)
    R4_GLOBAL_LOAD_B64   28, 4, 48, 0               ; dx0, sx0
    R4_GLOBAL_LOAD_B64   36, 5, 48, 0               ; qx0[0..1]
    R4_GLOBAL_LOAD_B64   30, 4, 48, 40              ; dx1, sx1
    R4_GLOBAL_LOAD_B64   38, 5, 48, 40              ; qx1[0..1]
%endmacro

; Compute Q5_K dot for token s45 and FMAC into acc[s45] (v32..v35 for 0..3, v44..v47 for 4..7)
%macro Q5K_DOT_AND_ACC 0
    R4_V_DOT4_I32_I8     40, R_VSRC(36), R_VSRC(24), R_IMM(0)
    R4_V_DOT4_I32_I8     40, R_VSRC(37), R_VSRC(25), R_VSRC(40)
    R4_V_CVT_F32_I32_E32 40, R_VSRC(40)
    R4_V_MUL_F32_E32     41, R_VSRC(16), 28
    R4_V_MUL_F32_E32     42, R_VSRC(41), 40
    R4_V_MUL_F32_E32     41, R_VSRC(17), 29
    R4_V_FMAC_F32_E32    42, 53, 41

    R4_V_DOT4_I32_I8     40, R_VSRC(38), R_VSRC(26), R_IMM(0)
    R4_V_DOT4_I32_I8     40, R_VSRC(39), R_VSRC(27), R_VSRC(40)
    R4_V_CVT_F32_I32_E32 40, R_VSRC(40)
    R4_V_MUL_F32_E32     41, R_VSRC(18), 30
    R4_V_FMAC_F32_E32    42, R_VSRC(41), 40
    R4_V_MUL_F32_E32     41, R_VSRC(19), 31
    R4_V_FMAC_F32_E32    42, 53, 41

    R4_S_CMP_LT_U32      45, R_IMM(4)
    R4_S_CBRANCH_SCC0    %%hi4
    R4_S_CMP_LT_U32      45, R_IMM(2)
    R4_S_CBRANCH_SCC0    %%t23
    R4_S_CMP_EQ_U32      45, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%t1
    R4_V_FMAC_F32_E32    32, 47, 42
    R4_S_BRANCH          %%acc_done
%%t1:
    R4_V_FMAC_F32_E32    33, 47, 42
    R4_S_BRANCH          %%acc_done
%%t23:
    R4_S_CMP_EQ_U32      45, R_IMM(2)
    R4_S_CBRANCH_SCC0    %%t3
    R4_V_FMAC_F32_E32    34, 47, 42
    R4_S_BRANCH          %%acc_done
%%t3:
    R4_V_FMAC_F32_E32    35, 47, 42
    R4_S_BRANCH          %%acc_done
%%hi4:
    R4_S_CMP_LT_U32      45, R_IMM(6)
    R4_S_CBRANCH_SCC0    %%t67
    R4_S_CMP_EQ_U32      45, R_IMM(4)
    R4_S_CBRANCH_SCC0    %%t5
    R4_V_FMAC_F32_E32    44, 47, 42
    R4_S_BRANCH          %%acc_done
%%t5:
    R4_V_FMAC_F32_E32    45, 47, 42
    R4_S_BRANCH          %%acc_done
%%t67:
    R4_S_CMP_EQ_U32      45, R_IMM(6)
    R4_S_CBRANCH_SCC0    %%t7
    R4_V_FMAC_F32_E32    46, 47, 42
    R4_S_BRANCH          %%acc_done
%%t7:
    R4_V_FMAC_F32_E32    47, 47, 42
%%acc_done:
%endmacro

%macro DPP_RED 1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x00B1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x004E
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0164
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0168
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row (0..2047)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=W_base, s[8:9]=x_base, s[10:11]=topk_w
    R4_S_LOAD_B256       28, 0, 32                  ; s[28:29]=u_ids, s[30:31]=u_mask, s[32:33]=u_slots, s34=exp_stride
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         40, 6
    R4_S_MOV_B32         41, 7
    R4_S_MOV_B32_LIT     17, 352                    ; 2 * 176 bytes per row
    R4_S_MUL_I32         39, 2, 17                  ; s39 = row * 352

    R4_S_MOV_B32_LIT     50, 0x3F3F3F3F
    R4_S_MOV_B32_LIT     51, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     52, 0x30303030
    R4_S_MOV_B32_LIT     53, 0xBE800000             ; -0.25f
    R4_S_MOV_B32_LIT     54, 0x01010101

    ; Zero 8 token accumulators: v32..v35 (tok 0..3) and v44..v47 (tok 4..7)
    R4_V_MOV_B32_E32     32, R_IMM(0)
    R4_V_MOV_B32_E32     33, R_IMM(0)
    R4_V_MOV_B32_E32     34, R_IMM(0)
    R4_V_MOV_B32_E32     35, R_IMM(0)
    R4_V_MOV_B32_E32     44, R_IMM(0)
    R4_V_MOV_B32_E32     45, R_IMM(0)
    R4_V_MOV_B32_E32     46, R_IMM(0)
    R4_V_MOV_B32_E32     47, R_IMM(0)

    ; Lane mapping (identical to k_moe_dn_q5k_b8.asm)
    R4_V_LSHRREV_B32_E32 40, R_IMM(4), 0
    R4_V_AND_B32_E32     41, R_IMM(15), 0
    R4_V_LSHRREV_B32_E32 8, R_IMM(2), 41
    R4_V_AND_B32_E32     42, R_IMM(3), 41

    R4_S_MOV_B32_LIT     14, 176
    R4_V_MUL_LO_U32      1, R_VSRC(40), 14
    R4_V_LSHLREV_B32_E32 43, R_IMM(3), 41
    R4_V_ADD_NC_U32_E32  2, R_IMM(48), 43
    R4_V_ADD_NC_U32_E32  2, R_VSRC(1), 2
    R4_V_LSHLREV_B32_E32 43, R_IMM(3), 42
    R4_V_ADD_NC_U32_E32  3, R_IMM(16), 43
    R4_V_ADD_NC_U32_E32  3, R_VSRC(1), 3

    R4_S_MOV_B32_LIT     14, 320
    R4_V_MUL_LO_U32      4, R_VSRC(40), 14
    R4_S_MOV_B32_LIT     14, 80
    R4_V_MUL_LO_U32      43, R_VSRC(8), 14
    R4_V_ADD_NC_U32_E32  4, R_VSRC(4), 43
    R4_V_LSHLREV_B32_E32 43, R_IMM(3), 42
    R4_V_ADD_NC_U32_E32  5, R_IMM(8), 43
    R4_V_ADD_NC_U32_E32  5, R_VSRC(4), 5

    R4_V_AND_B32_E32     6, R_IMM(1), 8
    R4_V_LSHLREV_B32_E32 6, R_IMM(4), 6
    R4_V_ADD_NC_U32_E32  7, R_IMM(8), 6
    R4_V_LSHLREV_B32_E32 9, R_IMM(1), 8
    R4_V_ADD_NC_U32_E32  10, R_IMM(1), 9

    ; --- PROLOG: load u=0 metadata & weights, prefetch u=1 metadata ---
    R4_S_LOAD_B32        35, 28, 0
    R4_S_LOAD_B32        36, 30, 0
    R4_S_LOAD_B32        37, 32, 0
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      35, R_NEG(1)
    R4_S_CBRANCH_SCC1    .done_u

    R4_S_MUL_I32         14, 35, 34
    R4_S_ADD_CO_U32      6, 40, 14
    R4_S_ADD_CO_CI_U32   7, 41, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 39
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  11, 1, 6, 0
    R4_GLOBAL_LOAD_B64   20, 2, 6, 0
    R4_GLOBAL_LOAD_B64   22, 3, 6, 0

    R4_S_MOV_B32         38, R_IMM(1)
    R4_S_LOAD_B32        42, 28, 4
    R4_S_LOAD_B32        43, 30, 4
    R4_S_LOAD_B32        44, 32, 4
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_KMCNT      0

.u_loop:
    ; 1. Unpack current expert weights: (v11..v14, v20..v23) -> (v16..v19, v24..v27)
    R4_V_CVT_F32_F16_E32 40, R_VSRC(11)
    R4_V_LSHRREV_B32_E32 11, R_IMM(16), 11
    R4_V_CVT_F32_F16_E32 41, R_VSRC(11)

    R4_V_AND_B32_E32     42, 50, 12
    R4_V_AND_B32_E32     43, 51, 14
    R4_V_LSHRREV_B32_E32 11, R_IMM(2), 12
    R4_V_AND_B32_E32     11, 52, 11
    R4_V_OR_B32_E32      43, R_VSRC(43), 11
    R4_V_CMP_LE_U32_E32  R_IMM(2), 8
    R4_V_CNDMASK_B32_E32 11, R_VSRC(42), 43

    R4_V_AND_B32_E32     42, 50, 13
    R4_V_LSHRREV_B32_E32 43, R_IMM(4), 14
    R4_V_AND_B32_E32     43, 51, 43
    R4_V_LSHRREV_B32_E32 12, R_IMM(2), 13
    R4_V_AND_B32_E32     12, 52, 12
    R4_V_OR_B32_E32      43, R_VSRC(43), 12
    R4_V_CNDMASK_B32_E32 14, R_VSRC(42), 43

    R4_V_BFE_U32         16, R_VSRC(11), R_VSRC(6), R_IMM(8)
    R4_V_BFE_U32         17, R_VSRC(14), R_VSRC(6), R_IMM(8)
    R4_V_BFE_U32         18, R_VSRC(11), R_VSRC(7), R_IMM(8)
    R4_V_BFE_U32         19, R_VSRC(14), R_VSRC(7), R_IMM(8)
    R4_V_CVT_F32_U32_E32 16, R_VSRC(16)
    R4_V_CVT_F32_U32_E32 17, R_VSRC(17)
    R4_V_CVT_F32_U32_E32 18, R_VSRC(18)
    R4_V_CVT_F32_U32_E32 19, R_VSRC(19)
    R4_V_MUL_F32_E32     16, R_VSRC(40), 16
    R4_V_MUL_F32_E32     17, R_VSRC(41), 17
    R4_V_MUL_F32_E32     18, R_VSRC(40), 18
    R4_V_MUL_F32_E32     19, R_VSRC(41), 19

%assign _j 0
%rep 2
    R4_V_AND_B32_E32     (24 + _j), 51, (20 + _j)
    R4_V_LSHRREV_B32_E32 40, R_VSRC(9), (22 + _j)
    R4_V_AND_B32_E32     40, 54, 40
    R4_V_LSHLREV_B32_E32 40, R_IMM(4), 40
    R4_V_OR_B32_E32      (24 + _j), R_VSRC(24 + _j), 40

    R4_V_LSHRREV_B32_E32 (26 + _j), R_IMM(4), (20 + _j)
    R4_V_AND_B32_E32     (26 + _j), 51, (26 + _j)
    R4_V_LSHRREV_B32_E32 40, R_VSRC(10), (22 + _j)
    R4_V_AND_B32_E32     40, 54, 40
    R4_V_LSHLREV_B32_E32 40, R_IMM(4), 40
    R4_V_OR_B32_E32      (26 + _j), R_VSRC(26 + _j), 40
%assign _j (_j + 1)
%endrep

    ; 2. v11..v14 and v20..v23 are NOW FREE!
    ;    Issue first active token x[t0] loads FIRST, then prefetch u+1 weights into v11..v14, v20..v23!
    FIND_FIRST_TOK
    ISSUE_TOK_X_LOAD

    R4_S_CMP_EQ_U32      42, R_NEG(1)
    R4_S_CBRANCH_SCC1    .no_pf
    R4_S_MUL_I32         14, 42, 34
    R4_S_ADD_CO_U32      6, 40, 14
    R4_S_ADD_CO_CI_U32   7, 41, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 39
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  11, 1, 6, 0                ; next hdr
    R4_GLOBAL_LOAD_B64   20, 2, 6, 0                ; next qs
    R4_GLOBAL_LOAD_B64   22, 3, 6, 0                ; next qh

    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    3                          ; wait ONLY for x[t0], keep 3 next-weight loads in flight!
    R4_S_BRANCH          .x_ready
.no_pf:
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0
.x_ready:

    Q5K_DOT_AND_ACC

    ; Clear bit t0; loop if more active tokens
    R4_S_LSHL_B32        14, R_IMM(1), 45
    R4_S_XOR_B32         36, 36, 14
    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC1    .toks_done

.rem_loop:
    FIND_FIRST_TOK
    ISSUE_TOK_X_LOAD
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0
    Q5K_DOT_AND_ACC
    R4_S_LSHL_B32        14, R_IMM(1), 45
    R4_S_XOR_B32         36, 36, 14
    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC0    .rem_loop

.toks_done:
    R4_S_CMP_EQ_U32      42, R_NEG(1)
    R4_S_CBRANCH_SCC1    .done_u

    R4_S_MOV_B32         36, 43
    R4_S_MOV_B32         37, 44

    R4_S_ADD_CO_U32      38, 38, R_IMM(1)
    R4_S_CMP_LT_U32      38, R_IMM(64)
    R4_S_CBRANCH_SCC0    .end_meta
    R4_S_LSHL_B32        14, 38, R_IMM(2)
    R4_S_ADD_CO_U32      48, 28, 14
    R4_S_ADD_CO_CI_U32   49, 29, R_IMM(0)
    R4_S_LOAD_B32        42, 48, 0
    R4_S_ADD_CO_U32      48, 30, 14
    R4_S_ADD_CO_CI_U32   49, 31, R_IMM(0)
    R4_S_LOAD_B32        43, 48, 0
    R4_S_ADD_CO_U32      48, 32, 14
    R4_S_ADD_CO_CI_U32   49, 33, R_IMM(0)
    R4_S_LOAD_B32        44, 48, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_KMCNT      0
    R4_S_BRANCH          .u_loop
.end_meta:
    R4_S_MOV_B32         42, R_NEG(1)
    R4_S_WAIT_LOADCNT    0
    R4_S_BRANCH          .u_loop

.done_u:
    DPP_RED              32
    DPP_RED              33
    DPP_RED              34
    DPP_RED              35
    DPP_RED              44
    DPP_RED              45
    DPP_RED              46
    DPP_RED              47
    R4_V_MOV_B32_E32     40, R_IMM(64)
    R4_DS_BPERMUTE_B32   24, 40, 32
    R4_DS_BPERMUTE_B32   25, 40, 33
    R4_DS_BPERMUTE_B32   26, 40, 34
    R4_DS_BPERMUTE_B32   27, 40, 35
    R4_DS_BPERMUTE_B32   28, 40, 44
    R4_DS_BPERMUTE_B32   29, 40, 45
    R4_DS_BPERMUTE_B32   30, 40, 46
    R4_DS_BPERMUTE_B32   31, 40, 47
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     32, R_VSRC(32), 24
    R4_V_ADD_F32_E32     33, R_VSRC(33), 25
    R4_V_ADD_F32_E32     34, R_VSRC(34), 26
    R4_V_ADD_F32_E32     35, R_VSRC(35), 27
    R4_V_ADD_F32_E32     44, R_VSRC(44), 28
    R4_V_ADD_F32_E32     45, R_VSRC(45), 29
    R4_V_ADD_F32_E32     46, R_VSRC(46), 30
    R4_V_ADD_F32_E32     47, R_VSRC(47), 31

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        18, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 18
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     40, R_IMM(0)
    R4_GLOBAL_STORE_B32  40, 32, 4, 0
    R4_GLOBAL_STORE_B32  40, 33, 4, 8192
    R4_GLOBAL_STORE_B32  40, 34, 4, 16384
    R4_GLOBAL_STORE_B32  40, 35, 4, 24576
    R4_GLOBAL_STORE_B32  40, 44, 4, 32768
    R4_GLOBAL_STORE_B32  40, 45, 4, 40960
    R4_GLOBAL_STORE_B32  40, 46, 4, 49152
    R4_GLOBAL_STORE_B32  40, 47, 4, 57344
    R4_S_ENDPGM
