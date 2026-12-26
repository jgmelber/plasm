; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/q4_kernels/k_moe_dn_q6k_b8_pipe.asm - RDNA4 (gfx1201)
; 2x Double-Buffered Pipelined B=8 MoE Down Q6_K (48 VGPRs, 0 B LDS)
;
; Zero-K-loop b128 (16 lanes/SB x 2 SBs = ALL K=512 in parallel).
; Ping-pongs between Weight Buffer A (v12..15, v16..19, v9, v10) and
; Weight Buffer B (v40..43, v44..47, v26, v27) at <= 48 VGPRs!
;
; For each unique expert u:
;   1. Issue u's first active token x[t0] loads (L1/L2 hit) + topk_w[t0]
;   2. Issue u+1's 4 GDDR6 weight loads into the OTHER buffer
;   3. Unpack u's Q6_K weights (~65 VALU ops) while u+1 weights are in flight
;   4. s_wait_loadcnt 4 (waits ONLY for u's x[t0]; u+1 weights stay in flight!)
;   5. Compute u's DP4A + topk_w FMA while u+1 weights are STILL in flight!
;   6. Handle any additional active tokens (rare), then wait & swap A <-> B.
;
; Same 64-byte kernarg ABI as k_moe_dn_q6k_b8.asm.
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

; Issue topk_w (s47) + x_q8 (v11=dx, v20..v23=qx) loads for token s45 using s37 (uniq_slots)
; Clobbers s14, s46, s48, s49
%macro ISSUE_TOK_X_LOAD 0
    R4_S_LSHL_B32        14, 45, R_IMM(2)           ; t * 4
    R4_S_LSHR_B32        46, 37, 14
    R4_S_AND_B32         46, 46, R_IMM(7)           ; slot_t
    R4_S_LSHL_B32        14, 45, R_IMM(3)           ; t * 8
    R4_S_OR_B32          46, 14, 46                 ; linear idx = t*8 + slot_t
    ; topk_w[idx] -> s47
    R4_S_LSHL_B32        14, 46, R_IMM(2)
    R4_S_ADD_CO_U32      48, 10, 14
    R4_S_ADD_CO_CI_U32   49, 11, R_IMM(0)
    R4_S_LOAD_B32        47, 48, 0
    ; x_ptr = x_base + idx * 640
    R4_S_MOV_B32_LIT     14, 640
    R4_S_MUL_I32         14, 46, 14
    R4_S_ADD_CO_U32      48, 8, 14
    R4_S_ADD_CO_CI_U32   49, 9, R_IMM(0)
    R4_GLOBAL_LOAD_B32   11, 5, 48, 0               ; dx
    R4_GLOBAL_LOAD_B128  20, 8, 48, 0               ; qx[0..3]
%endmacro

; Compute DP4A(ql[0..3], qx[0..3]) * (d*sc * dx * topk_w) -> v24, and add to acc[s45] (v32..v39)
%macro Q6K_DOT_AND_ACC 2                            ; ql_base, dsc_v
    R4_V_DOT4_I32_I8     24, R_VSRC(%1 + 0), R_VSRC(20), R_IMM(0)
    R4_V_DOT4_I32_I8     24, R_VSRC(%1 + 1), R_VSRC(21), R_VSRC(24)
    R4_V_DOT4_I32_I8     24, R_VSRC(%1 + 2), R_VSRC(22), R_VSRC(24)
    R4_V_DOT4_I32_I8     24, R_VSRC(%1 + 3), R_VSRC(23), R_VSRC(24)
    R4_V_CVT_F32_I32_E32 24, R_VSRC(24)
    R4_V_MUL_F32_E32     25, R_VSRC(%2), 11
    R4_V_MUL_F32_E32     25, 47, 25

    ; Binary tree on s45 (0..7) to FMAC into v[32 + s45]
    R4_S_CMP_LT_U32      45, R_IMM(4)
    R4_S_CBRANCH_SCC0    %%hi4
    R4_S_CMP_LT_U32      45, R_IMM(2)
    R4_S_CBRANCH_SCC0    %%t23
    R4_S_CMP_EQ_U32      45, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%t1
    R4_V_FMAC_F32_E32    32, R_VSRC(25), 24
    R4_S_BRANCH          %%acc_done
%%t1:
    R4_V_FMAC_F32_E32    33, R_VSRC(25), 24
    R4_S_BRANCH          %%acc_done
%%t23:
    R4_S_CMP_EQ_U32      45, R_IMM(2)
    R4_S_CBRANCH_SCC0    %%t3
    R4_V_FMAC_F32_E32    34, R_VSRC(25), 24
    R4_S_BRANCH          %%acc_done
%%t3:
    R4_V_FMAC_F32_E32    35, R_VSRC(25), 24
    R4_S_BRANCH          %%acc_done
%%hi4:
    R4_S_CMP_LT_U32      45, R_IMM(6)
    R4_S_CBRANCH_SCC0    %%t67
    R4_S_CMP_EQ_U32      45, R_IMM(4)
    R4_S_CBRANCH_SCC0    %%t5
    R4_V_FMAC_F32_E32    36, R_VSRC(25), 24
    R4_S_BRANCH          %%acc_done
%%t5:
    R4_V_FMAC_F32_E32    37, R_VSRC(25), 24
    R4_S_BRANCH          %%acc_done
%%t67:
    R4_S_CMP_EQ_U32      45, R_IMM(6)
    R4_S_CBRANCH_SCC0    %%t7
    R4_V_FMAC_F32_E32    38, R_VSRC(25), 24
    R4_S_BRANCH          %%acc_done
%%t7:
    R4_V_FMAC_F32_E32    39, R_VSRC(25), 24
%%acc_done:
%endmacro

; Unpack Q6_K weights in-place: (ql_base, qh_base, sc_v, d_v)
; Produces d*sc in sc_v and signed int8x4 in ql_base..ql_base+3
%macro Q6K_UNPACK 4                                 ; ql, qh, sc, d
    R4_V_CVT_F32_F16_E32 %4, R_VSRC(%4)
    R4_V_CVT_F32_I32_E32 %3, R_VSRC(%3)
    R4_V_MUL_F32_E32     %3, R_VSRC(%4), %3
%assign _j 0
%rep 4
    R4_V_LSHRREV_B32_E32 (%1 + _j), R_VSRC(6), (%1 + _j)
    R4_V_AND_B32_E32     (%1 + _j), 50, (%1 + _j)
    R4_V_LSHRREV_B32_E32 24, R_VSRC(7), (%2 + _j)
    R4_V_AND_B32_E32     24, 51, 24
    R4_V_LSHLREV_B32_E32 24, R_IMM(4), 24
    R4_V_OR_B32_E32      (%1 + _j), R_VSRC(%1 + _j), 24

    R4_V_XOR_B32_E32     24, 52, (%1 + _j)
    R4_V_AND_B32_E32     24, 52, 24
    R4_V_LSHLREV_B32_E32 25, R_IMM(1), 24
    R4_V_OR_B32_E32      25, R_VSRC(24), 25
    R4_V_LSHLREV_B32_E32 24, R_IMM(2), 24
    R4_V_OR_B32_E32      24, R_VSRC(25), 24
    R4_V_AND_B32_E32     (%1 + _j), 53, (%1 + _j)
    R4_V_OR_B32_E32      (%1 + _j), R_VSRC(%1 + _j), 24
%assign _j (_j + 1)
%endrep
%endmacro

; One half of the 2x unrolled ping-pong pipeline:
;   Compute current expert in (c_ql, c_qh, c_sc, c_d) while prefetching next expert (s42) into (n_ql, n_qh, n_sc, n_d)
%macro PIPE_PHASE 8                                 ; c_ql, c_qh, c_sc, c_d, n_ql, n_qh, n_sc, n_d
    ; 1. Find first active token t0 -> s45 and issue its x + topk_w loads FIRST!
    FIND_FIRST_TOK
    ISSUE_TOK_X_LOAD

    ; 2. If next expert exists (s42 != -1), issue its 4 GDDR6 weight loads into NEXT buffer!
    R4_S_CMP_EQ_U32      42, R_NEG(1)
    R4_S_CBRANCH_SCC1    %%no_pf
    R4_S_MUL_I32         14, 42, 34
    R4_S_ADD_CO_U32      6, 40, 14
    R4_S_ADD_CO_CI_U32   7, 41, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 39
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  %5, 1, 6, 0                ; next ql
    R4_GLOBAL_LOAD_B128  %6, 2, 6, 0                ; next qh
    R4_GLOBAL_LOAD_I8    %7, 3, 6, 0                ; next sc
    R4_GLOBAL_LOAD_U16   %8, 4, 6, 0                ; next d
%%no_pf:

    ; 3. Unpack CURRENT buffer (~65 VALU ops) while x[t0] AND next weights are in flight!
    Q6K_UNPACK           %1, %2, %3, %4

    ; 4. Wait ONLY for x[t0] (keep next expert's 4 weight loads in flight!)
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_EQ_U32      42, R_NEG(1)
    R4_S_CBRANCH_SCC1    %%wait0
    R4_S_WAIT_LOADCNT    4
    R4_S_BRANCH          %%x_ready
%%wait0:
    R4_S_WAIT_LOADCNT    0
%%x_ready:

    ; 5. Compute t0's DP4A + FMAC while next expert's weights are STILL in flight!
    Q6K_DOT_AND_ACC      %1, %3

    ; Clear bit t0 from s36; check if any remaining active tokens (rare ~20%)
    R4_S_LSHL_B32        14, R_IMM(1), 45
    R4_S_XOR_B32         36, 36, 14
    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%toks_done

%%rem_loop:
    FIND_FIRST_TOK
    ISSUE_TOK_X_LOAD
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0
    Q6K_DOT_AND_ACC      %1, %3
    R4_S_LSHL_B32        14, R_IMM(1), 45
    R4_S_XOR_B32         36, 36, 14
    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%rem_loop

%%toks_done:
    ; If no next expert, we are done!
    R4_S_CMP_EQ_U32      42, R_NEG(1)
    R4_S_CBRANCH_SCC1    .done_u

    ; Advance cur_mask/cur_slots from prefetched metadata
    R4_S_MOV_B32         36, 43
    R4_S_MOV_B32         37, 44

    ; Pre-fetch metadata for u_next + 1 while waiting for next weights to land
    R4_S_ADD_CO_U32      38, 38, R_IMM(1)
    R4_S_CMP_LT_U32      38, R_IMM(64)
    R4_S_CBRANCH_SCC0    %%end_meta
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
    R4_S_BRANCH          %%phase_done
%%end_meta:
    R4_S_MOV_B32         42, R_NEG(1)
    R4_S_WAIT_LOADCNT    0
%%phase_done:
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row (0..2047)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=W_base, s[8:9]=x_base, s[10:11]=topk_w
    R4_S_LOAD_B256       28, 0, 32                  ; s[28:29]=u_ids, s[30:31]=u_mask, s[32:33]=u_slots, s34=exp_stride
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         40, 6
    R4_S_MOV_B32         41, 7
    R4_S_MOV_B32_LIT     17, 420                    ; 2 * 210 bytes per row
    R4_S_MUL_I32         39, 2, 17                  ; s39 = row * 420

    R4_S_MOV_B32_LIT     50, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     51, 0x03030303
    R4_S_MOV_B32_LIT     52, 0x20202020
    R4_S_MOV_B32_LIT     53, 0x1F1F1F1F

    ; Zero 8 token accumulators (v32..v39)
%assign _v 32
%rep 8
    R4_V_MOV_B32_E32     _v, R_IMM(0)
%assign _v (_v + 1)
%endrep

    ; Lane mapping (identical to k_moe_dn_q6k_b8.asm)
    R4_V_LSHRREV_B32_E32 24, R_IMM(4), 0
    R4_V_AND_B32_E32     25, R_IMM(15), 0
    R4_V_LSHRREV_B32_E32 26, R_IMM(3), 25
    R4_V_LSHRREV_B32_E32 27, R_IMM(1), 25
    R4_V_AND_B32_E32     27, R_IMM(3), 27
    R4_V_AND_B32_E32     28, R_IMM(1), 25

    R4_S_MOV_B32_LIT     14, 210
    R4_V_MUL_LO_U32      29, R_VSRC(24), 14

    R4_S_MOV_B32_LIT     14, 208
    R4_V_ADD_NC_U32_E32  4, 14, 29
    R4_S_MOV_B32_LIT     14, 192
    R4_V_ADD_NC_U32_E32  3, 14, 29
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 25
    R4_V_LSHLREV_B32_E32 30, R_IMM(5), 26
    R4_V_LSHLREV_B32_E32 31, R_IMM(4), 28
    R4_S_MOV_B32_LIT     14, 128
    R4_V_ADD_NC_U32_E32  2, 14, 29
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 30
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 31
    R4_V_LSHLREV_B32_E32 1, R_IMM(6), 26
    R4_V_AND_B32_E32     30, R_IMM(1), 27
    R4_V_LSHLREV_B32_E32 30, R_IMM(5), 30
    R4_V_ADD_NC_U32_E32  1, R_VSRC(29), 1
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 30
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 31

    R4_V_LSHRREV_B32_E32 6, R_IMM(1), 27
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_V_LSHLREV_B32_E32 7, R_IMM(1), 27

    R4_S_MOV_B32_LIT     14, 320
    R4_V_MUL_LO_U32      5, R_VSRC(24), 14
    R4_V_LSHLREV_B32_E32 30, R_IMM(2), 26
    R4_V_ADD_NC_U32_E32  30, R_VSRC(30), 27
    R4_V_MUL_LO_U32      30, R_VSRC(30), R_IMM(40)
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 30
    R4_V_ADD_NC_U32_E32  8, R_IMM(8), 31
    R4_V_ADD_NC_U32_E32  8, R_VSRC(5), 8

    ; --- PROLOG: load u=0 metadata & Buffer A weights, prefetch u=1 metadata ---
    R4_S_LOAD_B32        35, 28, 0                  ; uniq_ids[0]
    R4_S_LOAD_B32        36, 30, 0                  ; uniq_mask[0]
    R4_S_LOAD_B32        37, 32, 0                  ; uniq_slots[0]
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      35, R_NEG(1)
    R4_S_CBRANCH_SCC1    .done_u

    R4_S_MUL_I32         14, 35, 34
    R4_S_ADD_CO_U32      6, 40, 14
    R4_S_ADD_CO_CI_U32   7, 41, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 39
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  12, 1, 6, 0                ; Buf A ql
    R4_GLOBAL_LOAD_B128  16, 2, 6, 0                ; Buf A qh
    R4_GLOBAL_LOAD_I8    9,  3, 6, 0                ; Buf A sc
    R4_GLOBAL_LOAD_U16   10, 4, 6, 0                ; Buf A d

    ; Prefetch u=1 metadata while Buf A weights load!
    R4_S_MOV_B32         38, R_IMM(1)
    R4_S_LOAD_B32        42, 28, 4                  ; uniq_ids[1]
    R4_S_LOAD_B32        43, 30, 4                  ; uniq_mask[1]
    R4_S_LOAD_B32        44, 32, 4                  ; uniq_slots[1]
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_KMCNT      0

    ; --- STEADY-STATE 2x PING-PONG LOOP ---
.pipe_loop:
    ; Phase A: compute Buf A (12, 16, 9, 10), prefetch Buf B (40, 44, 26, 27)
    PIPE_PHASE           12, 16, 9, 10, 40, 44, 26, 27
    ; Phase B: compute Buf B (40, 44, 26, 27), prefetch Buf A (12, 16, 9, 10)
    PIPE_PHASE           40, 44, 26, 27, 12, 16, 9, 10
    R4_S_BRANCH          .pipe_loop

.done_u:
%assign _v 32
%rep 8
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x00B1
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x004E
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x0164
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x0168
%assign _v (_v + 1)
%endrep
    R4_V_MOV_B32_E32     24, R_IMM(64)
    R4_DS_BPERMUTE_B32   16, 24, 32
    R4_DS_BPERMUTE_B32   17, 24, 33
    R4_DS_BPERMUTE_B32   18, 24, 34
    R4_DS_BPERMUTE_B32   19, 24, 35
    R4_DS_BPERMUTE_B32   20, 24, 36
    R4_DS_BPERMUTE_B32   21, 24, 37
    R4_DS_BPERMUTE_B32   22, 24, 38
    R4_DS_BPERMUTE_B32   23, 24, 39
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     32, R_VSRC(32), 16
    R4_V_ADD_F32_E32     33, R_VSRC(33), 17
    R4_V_ADD_F32_E32     34, R_VSRC(34), 18
    R4_V_ADD_F32_E32     35, R_VSRC(35), 19
    R4_V_ADD_F32_E32     36, R_VSRC(36), 20
    R4_V_ADD_F32_E32     37, R_VSRC(37), 21
    R4_V_ADD_F32_E32     38, R_VSRC(38), 22
    R4_V_ADD_F32_E32     39, R_VSRC(39), 23

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        18, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 18
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     24, R_IMM(0)
    R4_GLOBAL_STORE_B32  24, 32, 4, 0
    R4_GLOBAL_STORE_B32  24, 33, 4, 8192
    R4_GLOBAL_STORE_B32  24, 34, 4, 16384
    R4_GLOBAL_STORE_B32  24, 35, 4, 24576
    R4_GLOBAL_STORE_B32  24, 36, 4, 32768
    R4_GLOBAL_STORE_B32  24, 37, 4, 40960
    R4_GLOBAL_STORE_B32  24, 38, 4, 49152
    R4_GLOBAL_STORE_B32  24, 39, 4, 57344
    R4_S_ENDPGM
