; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_glimmer/kernels/k_logit_sample.asm - RDNA4 (gfx1201) Exact Top-256..512
; Logit Candidate Extractor for Seeded Stochastic Sampling (100% atomic-free,
; zero pigeonhole risk, mechanically translatable to gfx1151!)
;
; Processes R rows (1..64) in ONE dispatch (1 WG of 256 threads per row):
;   Pass 1: Full-vocab scan -> exact (row_max, row_argmax, row_min) via LDS tree.
;   Pass 2: 4-ary float-key binary search -> exact threshold tau where
;           count(val > tau) in [256..511] (or diff <= 1 on massive float tie).
;   Pass 3a: Count per-thread (val > tau) and (val == tau) + race-free
;            Hillis-Steele LDS prefix sum -> deterministic output offsets.
;   Pass 3b: Coalesced write of all qualifying (val, idx) up to 512 entries
;            into out_val[row, 0..511], out_idx[row, 0..511], and header
;            out_meta[row] = { f32 max_val, u32 argmax_id, u32 count, u32 0 }.
;
; LDS layout (3072 bytes):
;   +0x000: red_a[256]   (1024 B)
;   +0x400: red_b[256]   (1024 B)
;   +0x800: red_c[256]   (1024 B)
;
; Kernarg (40B):
;   +0x00: u64 out_val   (f32[R, 512], stride 2048 B)
;   +0x08: u64 out_idx   (u32[R, 512], stride 2048 B)
;   +0x10: u64 out_meta  ({f32 max, u32 argmax, u32 count, u32 pad}[R], stride 16 B)
;   +0x18: u64 logits    (f32[R, V], stride V * 4 B)
;   +0x20: u32 V         (vocab size, e.g. 202048)
;   +0x24: u32 pad
;
; Launch: block_x = 256, grid_x = R * 256, lds_bytes = 3072
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

; Scalar IEEE-754 float <-> order-preserving u32 key
; Uses s13 scratch; assumes s29 = 0x80000000, s30 = 0xFFFFFFFF
%macro S_F2K 2
    R4_S_AND_B32         13, %2, 29
    R4_S_CBRANCH_SCC0    %%pos
    R4_S_XOR_B32         %1, %2, 30
    R4_S_BRANCH          %%done
%%pos:
    R4_S_XOR_B32         %1, %2, 29
%%done:
%endmacro

%macro S_K2F 2
    R4_S_AND_B32         13, %2, 29
    R4_S_CBRANCH_SCC0    %%neg
    R4_S_XOR_B32         %1, %2, 29
    R4_S_BRANCH          %%done
%%neg:
    R4_S_XOR_B32         %1, %2, 30
%%done:
%endmacro

RDNA4_KERNEL_DESC 256, 40, 3072, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row (0..R-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_val, s[6:7]=out_idx, s[8:9]=out_meta, s[10:11]=logits
    R4_S_LOAD_B64        12, 0, 32                  ; s12 = V, s13 = pad
    R4_S_WAIT_KMCNT      0

    ; Offset out_val/out_idx += row * 2048, out_meta += row * 16, logits += row * V * 4
    R4_S_LSHL_B32        13, 2, R_IMM(11)           ; row * 2048
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_LSHL_B32        13, 2, R_IMM(4)            ; row * 16
    R4_S_ADD_CO_U32      8, 8, 13
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_LSHL_B32        13, 12, R_IMM(2)           ; V * 4
    R4_S_MUL_I32         13, 2, 13                  ; row * V * 4
    R4_S_ADD_CO_U32      10, 10, 13
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Shared constants
    R4_S_MOV_B32_LIT     28, 256
    R4_S_MOV_B32_LIT     29, 0x80000000
    R4_S_MOV_B32_LIT     30, 0xFFFFFFFF
    R4_S_MOV_B32_LIT     35, 512
    R4_S_MOV_B32_LIT     36, 256
    R4_S_MOV_B32_LIT     37, 0x7FFFFFFF
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 0             ; v6 = tid * 4 (constant!)

    ; =========================================================================
    ; PASS 1: Full-vocab scan -> exact (row_max, row_argmax, row_min)
    ; =========================================================================
    R4_V_MOV_B32_LIT     1, 0xF1000000              ; v1 = max_val (-1e30)
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = argmax_id
    R4_V_MOV_B32_LIT     3, 0x71000000              ; v3 = min_val (+1e30)
    R4_V_MOV_B32_E32     11, R_VSRC(0)              ; v11 = idx = tid

.p1_lp:
    R4_V_CMP_GT_U32_E32  12, 11                     ; V > idx
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p1_done
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 11
    R4_GLOBAL_LOAD_B32   5, 4, 10, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_GT_F32_E32  R_VSRC(5), 1               ; v5 > v1?
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 5
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 11
    R4_V_MIN_NUM_F32_E32 3, R_VSRC(3), 5
    R4_V_ADD_NC_U32_E32  11, 28, 11
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_BRANCH          .p1_lp
.p1_done:
    R4_S_MOV_B32         S_EXEC_LO, 17

    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_DS_STORE_B32      6, 3, 2048
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32_LIT     13, 128
.p1_red:
    R4_V_CMP_GT_U32_E32  13, 0
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p1_rskip
    R4_V_ADD_NC_U32_E32  7, 13, 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_DS_LOAD_B32       10, 7, 2048
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(8), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 8
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 9
    R4_V_MIN_NUM_F32_E32 3, R_VSRC(3), 10
    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_DS_STORE_B32      6, 3, 2048
    R4_S_WAIT_DSCNT      0
.p1_rskip:
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_BARRIER
    R4_S_LSHR_B32        13, 13, R_IMM(1)
    R4_S_CMP_EQ_U32      13, R_IMM(0)
    R4_S_CBRANCH_SCC0    .p1_red

    ; Broadcast row_max -> s14, row_argmax -> s15, row_min -> s16
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_DS_LOAD_B32       10, 7, 2048
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 14, 8                    ; s14 = row_max
    R4_V_READFIRSTLANE_B32 15, 9                    ; s15 = row_argmax
    R4_V_READFIRSTLANE_B32 16, 10                   ; s16 = row_min

    ; =========================================================================
    ; PASS 2: 4-ary float-key binary search -> exact threshold tau (s20)
    ; =========================================================================
    S_F2K                18, 16                     ; s18 = lo_key = f2k(row_min)
    S_F2K                19, 14                     ; s19 = hi_key = f2k(row_max)
    R4_S_MOV_B32         20, 16                     ; default s_tau = row_min
    R4_S_MOV_B32         27, R_IMM(0)               ; s27 = bs_iter (0..15)
    R4_S_MOV_B32         38, R_IMM(0)               ; s38 = lo_moved flag (0 => lo still row_min)

.bs_lp:
    R4_S_CMP_GE_U32      18, 19                     ; lo >= hi?
    R4_S_CBRANCH_SCC1    .bs_fallback
    R4_S_SUB_CO_U32      31, 19, 18                 ; s31 = diff = hi - lo
    R4_S_CMP_GE_U32      31, R_IMM(2)               ; diff >= 2?
    R4_S_CBRANCH_SCC0    .bs_fallback

    ; Quarter points q1 (s32), q2 (s33), q3 (s34)
    R4_S_LSHR_B32        13, 31, R_IMM(2)           ; step = diff >> 2
    R4_S_CMP_EQ_U32      13, R_IMM(0)
    R4_S_CBRANCH_SCC0    .bs_step_ok
    R4_S_ADD_CO_U32      32, 18, R_IMM(1)           ; diff in {2,3}: q1=lo+1, q2=lo+1, q3=hi-1
    R4_S_MOV_B32         33, 32
    R4_S_SUB_CO_U32      34, 19, R_IMM(1)
    R4_S_BRANCH          .bs_q_ready
.bs_step_ok:
    R4_S_ADD_CO_U32      32, 18, 13                 ; q1 = lo + step
    R4_S_ADD_CO_U32      33, 32, 13                 ; q2 = lo + 2*step
    R4_S_ADD_CO_U32      34, 33, 13                 ; q3 = lo + 3*step
.bs_q_ready:
    S_K2F                21, 32                     ; s21 = f1
    S_K2F                22, 33                     ; s22 = f2
    S_K2F                23, 34                     ; s23 = f3

    ; Scan vocab counting strictly greater: c1=(val>f1), c2=(val>f2), c3=(val>f3)
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_V_MOV_B32_E32     11, R_VSRC(0)

.bs_scan:
    R4_V_CMP_GT_U32_E32  12, 11
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .bs_scan_done
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 11
    R4_GLOBAL_LOAD_B32   5, 4, 10, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_CMP_LT_F32_E32  21, 5                      ; f1 < val
    R4_V_ADD_NC_U32_E32  7, R_IMM(1), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 7

    R4_V_CMP_LT_F32_E32  22, 5                      ; f2 < val
    R4_V_ADD_NC_U32_E32  7, R_IMM(1), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 7

    R4_V_CMP_LT_F32_E32  23, 5                      ; f3 < val
    R4_V_ADD_NC_U32_E32  7, R_IMM(1), 3
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 7

    R4_V_ADD_NC_U32_E32  11, 28, 11
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_BRANCH          .bs_scan
.bs_scan_done:
    R4_S_MOV_B32         S_EXEC_LO, 17

    ; Reduce (v1, v2, v3) across 256 threads in LDS -> s24=c1, s25=c2, s26=c3
    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_DS_STORE_B32      6, 3, 2048
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32_LIT     13, 128
.bs_red:
    R4_V_CMP_GT_U32_E32  13, 0
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .bs_rskip
    R4_V_ADD_NC_U32_E32  7, 13, 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_DS_LOAD_B32       10, 7, 2048
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 8
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 9
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 10
    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_DS_STORE_B32      6, 3, 2048
    R4_S_WAIT_DSCNT      0
.bs_rskip:
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_BARRIER
    R4_S_LSHR_B32        13, 13, R_IMM(1)
    R4_S_CMP_EQ_U32      13, R_IMM(0)
    R4_S_CBRANCH_SCC0    .bs_red

    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_DS_LOAD_B32       10, 7, 2048
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 24, 8                    ; s24 = c1
    R4_V_READFIRSTLANE_B32 25, 9                    ; s25 = c2
    R4_V_READFIRSTLANE_B32 26, 10                   ; s26 = c3

    ; Check if any of c3, c2, c1 hits target window [256 .. 511] (s36=256, s35=512)
    R4_S_CMP_GE_U32      26, 36
    R4_S_CBRANCH_SCC0    .chk_c2
    R4_S_CMP_LT_U32      26, 35
    R4_S_CBRANCH_SCC0    .go_hi3
    R4_S_MOV_B32         20, 23                     ; tau = f3!
    R4_S_BRANCH          .bs_found
.go_hi3:
    ; c3 >= 512 -> narrow to [q3, hi]
    R4_S_MOV_B32         18, 34
    R4_S_MOV_B32         38, R_IMM(1)
    R4_S_BRANCH          .bs_next

.chk_c2:
    ; c3 < 256; check c2
    R4_S_CMP_GE_U32      25, 36
    R4_S_CBRANCH_SCC0    .chk_c1
    R4_S_CMP_LT_U32      25, 35
    R4_S_CBRANCH_SCC0    .go_q2q3
    R4_S_MOV_B32         20, 22                     ; tau = f2!
    R4_S_BRANCH          .bs_found
.go_q2q3:
    ; c2 >= 512 and c3 < 256 -> narrow to [q2, q3]
    R4_S_MOV_B32         18, 33
    R4_S_MOV_B32         19, 34
    R4_S_MOV_B32         38, R_IMM(1)
    R4_S_BRANCH          .bs_next

.chk_c1:
    ; c2 < 256; check c1
    R4_S_CMP_GE_U32      24, 36
    R4_S_CBRANCH_SCC0    .go_lo1
    R4_S_CMP_LT_U32      24, 35
    R4_S_CBRANCH_SCC0    .go_q1q2
    R4_S_MOV_B32         20, 21                     ; tau = f1!
    R4_S_BRANCH          .bs_found
.go_q1q2:
    ; c1 >= 512 and c2 < 256 -> narrow to [q1, q2]
    R4_S_MOV_B32         18, 32
    R4_S_MOV_B32         19, 33
    R4_S_MOV_B32         38, R_IMM(1)
    R4_S_BRANCH          .bs_next
.go_lo1:
    ; c1 < 256 -> narrow to [lo, q1]
    R4_S_MOV_B32         19, 32

.bs_next:
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, R_IMM(16)
    R4_S_CBRANCH_SCC1    .bs_lp

.bs_fallback:
    ; If lo_moved == 1: count(val > lo_key) >= 512 and hi - lo <= 1 => tau = k2f(hi_key)
    ; If lo_moved == 0: lo is still row_min (massive tie at row_min) => tau = row_min (s16)
    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC1    .bs_fb_min
    S_K2F                20, 19
    R4_S_BRANCH          .bs_found
.bs_fb_min:
    R4_S_MOV_B32         20, 16

.bs_found:
    ; =========================================================================
    ; PASS 3a: Count per-thread (val > tau) and (val == tau), then prefix sum!
    ; =========================================================================
    R4_V_MOV_B32_E32     1, R_IMM(0)                ; v1 = my_gt
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = my_eq
    R4_V_MOV_B32_E32     11, R_VSRC(0)

.p3a_lp:
    R4_V_CMP_GT_U32_E32  12, 11
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p3a_done
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 11
    R4_GLOBAL_LOAD_B32   5, 4, 10, 0
    R4_S_WAIT_LOADCNT    0

    ; gt: tau < val
    R4_V_CMP_LT_F32_E32  20, 5
    R4_V_ADD_NC_U32_E32  7, R_IMM(1), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 7

    ; eq: abs(tau - val) == 0 (handles +-0.0 and rejects NaN!)
    R4_V_SUB_F32_E32     8, 20, 5
    R4_V_AND_B32_E32     8, 37, 8
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 8
    R4_V_ADD_NC_U32_E32  7, R_IMM(1), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 7

    R4_V_ADD_NC_U32_E32  11, 28, 11
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_BRANCH          .p3a_lp
.p3a_done:
    R4_S_MOV_B32         S_EXEC_LO, 17

    ; Race-free 8-step Hillis-Steele inclusive prefix sum in LDS [0..1023]=gt, [1024..2047]=eq
    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32         13, R_IMM(1)               ; step = 1, 2, 4, 8, 16, 32, 64, 128
.scan_lp:
    R4_DS_LOAD_B32       8, 6, 0
    R4_DS_LOAD_B32       9, 6, 1024
    R4_S_WAIT_DSCNT      0
    R4_S_SUB_CO_U32      31, R_IMM(0), 13           ; s31 = -step
    R4_V_CMP_LE_U32_E32  13, 0                      ; step <= tid?
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .scan_sk
    R4_V_ADD_NC_U32_E32  7, 31, 0                   ; tid - step
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       10, 7, 0
    R4_DS_LOAD_B32       11, 7, 1024
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_NC_U32_E32  8, R_VSRC(8), 10
    R4_V_ADD_NC_U32_E32  9, R_VSRC(9), 11
.scan_sk:
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_BARRIER
    R4_DS_STORE_B32      6, 8, 0
    R4_DS_STORE_B32      6, 9, 1024
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_LSHL_B32        13, 13, R_IMM(1)
    R4_S_CMP_LT_U32      13, 28
    R4_S_CBRANCH_SCC1    .scan_lp

    ; Read totals from lds[255]: s24 = tot_gt, s25 = tot_eq
    R4_V_MOV_B32_LIT     7, 255 * 4
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 24, 8                    ; s24 = tot_gt
    R4_V_READFIRSTLANE_B32 25, 9                    ; s25 = tot_eq

    ; Compute exclusive offsets: off_gt = (tid==0 ? 0 : lds_gt[tid-1]) -> v1
    ;                            off_eq = tot_gt + (tid==0 ? 0 : lds_eq[tid-1]) -> v2
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_CMP_LT_U32_E32  R_IMM(0), 0                ; 0 < tid?
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .exc_z
    R4_V_ADD_NC_U32_E32  7, 30, 0                   ; tid + (-1) = tid - 1 (s30 = 0xFFFFFFFF!)
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       1, 7, 0
    R4_DS_LOAD_B32       2, 7, 1024
    R4_S_WAIT_DSCNT      0
.exc_z:
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_V_ADD_NC_U32_E32  2, 24, 2                   ; off_eq = tot_gt + excl_eq

    ; emit_eq_flag (s27) = (tot_gt < 256) ? 1 : 0
    ; tot_out (s26) = emit_eq ? min(512, tot_gt + tot_eq) : min(512, tot_gt)
    R4_S_CMP_LT_U32      24, 36                     ; tot_gt < 256?
    R4_S_CBRANCH_SCC1    .need_eq
    R4_S_MOV_B32         27, R_IMM(0)
    R4_S_MOV_B32         26, 24
    R4_S_BRANCH          .clamp_tot
.need_eq:
    R4_S_MOV_B32         27, R_IMM(1)
    R4_S_ADD_CO_U32      26, 24, 25
.clamp_tot:
    R4_S_CMP_LT_U32      26, 35                     ; tot_out < 512?
    R4_S_CBRANCH_SCC1    .tot_ok
    R4_S_MOV_B32         26, 35
.tot_ok:

    ; =========================================================================
    ; PASS 3b: Write qualifying (val, idx) to out_val / out_idx (<= 512 entries)
    ; =========================================================================
    R4_V_MOV_B32_E32     11, R_VSRC(0)
.p3b_lp:
    R4_V_CMP_GT_U32_E32  12, 11
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p3b_done
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 11
    R4_GLOBAL_LOAD_B32   5, 4, 10, 0
    R4_S_WAIT_LOADCNT    0

    ; Check val > tau && off_gt < 512
    R4_V_CMP_LT_F32_E32  20, 5                      ; tau < val
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_CMP_GT_U32_E32  35, 1                      ; 512 > off_gt
    R4_S_AND_B32         S_VCC_LO, S_VCC_LO, 31
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p3b_no_gt
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 1
    R4_GLOBAL_STORE_B32  7, 5, 4, 0
    R4_GLOBAL_STORE_B32  7, 11, 6, 0
    R4_V_ADD_NC_U32_E32  1, R_IMM(1), 1
.p3b_no_gt:
    R4_S_MOV_B32         S_EXEC_LO, 32

    ; If emit_eq_flag != 0: check val == tau && off_eq < 512
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p3b_next
    R4_V_SUB_F32_E32     8, 20, 5
    R4_V_AND_B32_E32     8, 37, 8
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 8
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_CMP_GT_U32_E32  35, 2                      ; 512 > off_eq
    R4_S_AND_B32         S_VCC_LO, S_VCC_LO, 31
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p3b_no_eq
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 2
    R4_GLOBAL_STORE_B32  7, 5, 4, 0
    R4_GLOBAL_STORE_B32  7, 11, 6, 0
    R4_V_ADD_NC_U32_E32  2, R_IMM(1), 2
.p3b_no_eq:
    R4_S_MOV_B32         S_EXEC_LO, 32

.p3b_next:
    R4_V_ADD_NC_U32_E32  11, 28, 11
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_BRANCH          .p3b_lp
.p3b_done:
    R4_S_MOV_B32         S_EXEC_LO, 17

    ; Thread 0 writes out_meta[row] = { row_max, row_argmax, tot_out, 0 }
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .meta_done
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_V_MOV_B32_E32     8, 14
    R4_V_MOV_B32_E32     9, 15
    R4_V_MOV_B32_E32     10, 26
    R4_V_MOV_B32_E32     11, R_IMM(0)
    R4_GLOBAL_STORE_B32  7, 8, 8, 0
    R4_GLOBAL_STORE_B32  7, 9, 8, 4
    R4_GLOBAL_STORE_B32  7, 10, 8, 8
    R4_GLOBAL_STORE_B32  7, 11, 8, 12
.meta_done:
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_ENDPGM
