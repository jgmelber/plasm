; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ergo/serve/kernels/k_cb_lmhead_sample_topk_ergo.asm
; Ergo LM-head sampling prologue: per-row shard softmax normalizer + top-K
; candidates (temperature-scaled), one 1024-thread workgroup per row.
;
; Ergo has NO final-logit softcap. Each of the 4 GPUs holds a 65536-column
; vocab shard of the F32 logits. This kernel does the per-GPU half of exact
; temperature / top-p sampling; ergo_sample_host.asm merges the 4 shards.
;
; Math (row r, shard columns i = 0..65535, global id = vocab_offset + i):
;   T     = temps[r]
;   s     = (T > 1e-4) ? v_rcp_f32(T) : 1.0        (T <= 1e-4, 0 or NaN -> greedy)
;   y_i   = x_i * s                                (F32 multiply, RNE)
;   m     = max_i y_i
;   Z     = sum_i exp2((y_i - m) * log2(e))        (v_exp_f32; per-thread sums of
;                                                   64 terms, then a tree)
;   cand  = the K largest y_i, in descending order, as {f32 y_i, u32 global id}
; Outputs:
;   out_cand [r][k] (8 B each, row stride K*8) = { f32 y, u32 vocab_offset + i }
;   out_stats[r]    (8 B)                      = { f32 m, f32 Z }
; Greedy rows (s = 1): m = max x, cand[0] = argmax; Z is still written (harmless).
; Ties: equal y values are extracted in an unspecified but deterministic order
; (strict-GT butterflies; lane 0's view is canonical). NaN logits unsupported.
;
; Kernarg (64 B):
;   +0x00 u64 logits      f32 rows; row r at logits + r * row_stride
;   +0x08 u64 temps       f32[R] per-row temperature
;   +0x10 u64 out_cand    {f32,u32}[R][K]
;   +0x18 u64 out_stats   {f32 m, f32 Z}[R]
;   +0x20 u32 row_stride  bytes between logit rows (>= 262144, multiple of 16)
;   +0x24 u32 vocab_local MUST be 65536 (else the WG exits without writing)
;   +0x28 u32 vocab_offset tp_rank * 65536
;   +0x2C u32 R           rows
;   +0x30 u32 K           1..64 (else the WG exits without writing)
;   +0x34 u32 _pad
;   +0x38 u64 _pad
;
; Launch: block_x = 1024 (32 Wave32s), grid_x = R * 1024 work-items,
;         lds_bytes = 1536, vgprs = 96 (8 waves/SIMD -> 128-VGPR cap).
;
; Data layout: thread t (0..1023) holds 64 scaled logits in v[32..95]:
;   register j = 4*c + q (c = 0..15 chunk, q = 0..3) <- column c*4096 + 4*t + q
;   (16 coalesced GLOBAL_LOAD_B128 per thread; the row is read once).
; Candidate "code" = t*64 + j (0..65535) travels through the reductions;
;   column = (j >> 2) * 4096 + 4*t + (j & 3).
;
; Algorithm: K rounds of exact workgroup argmax with knock-out.
;   Each thread keeps (best y, code) of its 64 registers. A round:
;   1. Wave32 XOR-bpermute argmax -> lane 0 writes {y, code} to LDS[slot+wave*8]
;   2. barrier; every wave loads the 32 wave winners (lane l <- wave l) and
;      repeats the butterfly -> readfirstlane gives the round winner (identical
;      in all 32 waves; slots alternate by round parity so 1 barrier/round).
;   3. round 0 only: m = winner; all threads sum exp2((y - m) log2e) over their
;      64 registers; wave sums -> LDS[512 + wave*4]; barrier; wave 0 totals Z.
;   4. wave 0 lane 0 stages {y, global id} in LDS[1024 + k*8].
;   5. the owning wave sets that register to -inf (exec = owner lane only) and
;      rescans its 64 registers.
;   After K rounds wave 0 copies the staged K candidates + {m, Z} to memory.
;
; LDS: [0,256) slot even, [256,512) slot odd, [512,640) wave sums,
;      [1024,1536) staged candidates.
;
; gfx1250 hazards: VALU-written VGPRs feeding DS/VMEM need
; s_wait_alu depctr_va_vdst(0) (VA_WAIT below); VALU-written SGPRs feeding
; memory addresses get depctr_va_sdst(0) too. DS stores are drained
; (s_wait_dscnt 0) before their data VGPRs are rewritten. The image is padded
; with 16 KiB of s_nop after s_endpgm (instruction prefetch reads past the end).
;
; Cost (estimate, not measured): ~1500 cycles/round dominated by two
; 5-step bpermute butterflies + 1 barrier -> ~45 us/row for K = 64; rows run
; on separate CUs. Faster follow-up: DPP/permlane max on sortable keys.
; ============================================================================
bits 64
%include "gfx1250_ext.inc"

%define VA_WAIT         G1250_S_WAIT_ALU 0x019f     ; depctr_va_vdst(0) depctr_va_sdst(0)
%define NEG_INF         0xFF800000
%define LOG2E_F32       0x3FB8AA3B
%define T_MIN_F32       0x38D1B717                  ; 1e-4f

%define V_TID           0
%define V_CODE0         1           ; tid * 64
%define V_BEST          2
%define V_BCODE         3
%define V_PV            4           ; peer value
%define V_PC            5           ; peer code
%define V_XV            6           ; cross-wave value
%define V_XC            7           ; cross-wave code
%define V_T0            8
%define V_T1            9
%define V_BP0           10          ; v10..v14 = ((lane ^ 16,8,4,2,1) << 2)
%define V_LANE4         15          ; lane * 4
%define V_WAVE4         16          ; wave * 4
%define V_LDOFF         20          ; tid * 16
%define V_LANE          22
%define V_WAVE          23
%define V_WAVE8         24
%define V_LANE8         25
%define V_SV            26
%define V_SC            27
%define V_SA            28
%define V_SUM           29
%define V_DATA          32

; Wave32 XOR-bpermute argmax of (value %1, code %2) using precomputed addresses.
%macro BFLY_ARGMAX 2
    %assign _b 0
    %rep 5
    VA_WAIT
    R4_DS_BPERMUTE_B32   V_PV, (V_BP0 + _b), %1
    R4_DS_BPERMUTE_B32   V_PC, (V_BP0 + _b), %2
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(V_PV), %1
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(%1), V_PV
    R4_V_CNDMASK_B32_E32 %2, R_VSRC(%2), V_PC
    %assign _b _b + 1
    %endrep
%endmacro

; Wave32 XOR-bpermute sum of %1 (every lane ends with the total).
%macro BFLY_SUM 1
    %assign _b 0
    %rep 5
    VA_WAIT
    R4_DS_BPERMUTE_B32   V_PV, (V_BP0 + _b), %1
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     %1, R_VSRC(%1), V_PV
    %assign _b _b + 1
    %endrep
%endmacro

; Per-thread argmax over v[32..95] -> (v2 value, v3 code = tid*64 + j); first j wins ties.
%macro RESCAN 0
    R4_V_MOV_B32_E32     V_BEST, R_VSRC(V_DATA)
    R4_V_MOV_B32_E32     V_BCODE, R_VSRC(V_CODE0)
    %assign _j 1
    %rep 63
    R4_V_ADD_NC_U32_E32  V_T1, R_IMM(_j), V_CODE0
    R4_V_CMP_GT_F32_E32  R_VSRC(V_DATA + _j), V_BEST
    R4_V_CNDMASK_B32_E32 V_BEST, R_VSRC(V_BEST), (V_DATA + _j)
    R4_V_CNDMASK_B32_E32 V_BCODE, R_VSRC(V_BCODE), V_T1
    %assign _j _j + 1
    %endrep
%endmacro

; One round's workgroup argmax using LDS slot %1 (0 or 256).
; Result: s24 = winner y, s25 = winner code (uniform in all waves).
%macro ROUND_REDUCE 1
    BFLY_ARGMAX          V_BEST, V_BCODE
    R4_V_CMP_EQ_U32_E32  R_IMM(0), V_LANE
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    VA_WAIT
    R4_DS_STORE_B32      V_WAVE8, V_BEST, (%1)
    R4_DS_STORE_B32      V_WAVE8, V_BCODE, (%1) + 4
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_DS_LOAD_B32       V_XV, V_LANE8, (%1)
    R4_DS_LOAD_B32       V_XC, V_LANE8, (%1) + 4
    R4_S_WAIT_DSCNT      0
    BFLY_ARGMAX          V_XV, V_XC
    R4_V_READFIRSTLANE_B32 24, V_XV
    R4_V_READFIRSTLANE_B32 25, V_XC
    VA_WAIT
%endmacro

; Wave 0 lane 0 stages {s24, global id(s25)} at LDS[1024 + k*8] (k = s23).
%macro STAGE 0
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%skip
    R4_S_LSHR_B32        28, 25, R_IMM(6)           ; t
    R4_S_AND_B32         29, 25, R_IMM(63)          ; j
    R4_S_LSHR_B32        30, 29, R_IMM(2)           ; c = j >> 2
    R4_S_LSHL_B32        30, 30, R_IMM(12)          ; c * 4096
    R4_S_LSHL_B32        28, 28, R_IMM(2)           ; 4 * t
    R4_S_ADD_CO_U32      30, 30, 28
    R4_S_AND_B32         28, 29, R_IMM(3)           ; q
    R4_S_ADD_CO_U32      30, 30, 28                 ; shard column
    R4_S_ADD_CO_U32      30, 30, 14                 ; + vocab_offset
    R4_S_LSHL_B32        28, 23, R_IMM(3)           ; k * 8
    R4_V_MOV_B32_E32     V_SV, 24
    R4_V_MOV_B32_E32     V_SC, 30
    R4_V_MOV_B32_E32     V_SA, 28
    R4_V_CMP_EQ_U32_E32  R_IMM(0), V_LANE
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    VA_WAIT
    R4_DS_STORE_B32      V_SA, V_SV, 1024
    R4_DS_STORE_B32      V_SA, V_SC, 1028
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_DSCNT      0
%%skip:
%endmacro

; Owner-lane knock-out of register j: if (s33 == j) v[32+j] = -inf.
%macro KNOCK1 1
    R4_S_CMP_EQ_U32      33, R_IMM(%1)
    R4_S_CBRANCH_SCC0    %%skip
    R4_V_MOV_B32_E32     (V_DATA + (%1)), R_VSRC(V_T0)
%%skip:
%endmacro

GFX1250_KERNEL_DESC 256, 64, 1536, 96, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row
    R4_S_LOAD_B256       4, 0, 0                    ; s4:5 logits, s6:7 temps, s8:9 out_cand, s10:11 out_stats
    R4_S_LOAD_B256       12, 0, 32                  ; s12 stride, s13 vloc, s14 voff, s15 R, s16 K
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 15
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:
    R4_S_SUB_CO_U32      28, 16, R_IMM(1)
    R4_S_CMP_LT_U32      28, R_IMM(64)              ; 1 <= K <= 64
    R4_S_CBRANCH_SCC1    .k_ok
    R4_S_ENDPGM
.k_ok:
    R4_S_MOV_B32_LIT     28, 65536
    R4_S_CMP_EQ_U32      13, 28
    R4_S_CBRANCH_SCC1    .v_ok
    R4_S_ENDPGM
.v_ok:
    ; temps[row]
    R4_S_LSHL_B32        28, 2, R_IMM(2)
    R4_S_ADD_CO_U32      6, 6, 28
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_LOAD_B32        20, 6, 0                   ; s20 = T

    ; logits += row * row_stride (64-bit product)
    R4_S_MUL_I32         28, 2, 12
    G1250_S_MUL_HI_U32   29, 2, 12
    R4_S_ADD_CO_U32      4, 4, 28
    R4_S_ADD_CO_CI_U32   5, 5, 29
    ; out_cand += row * K * 8 ; out_stats += row * 8
    R4_S_MUL_I32         28, 2, 16
    R4_S_LSHL_B32        28, 28, R_IMM(3)
    R4_S_ADD_CO_U32      8, 8, 28
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_LSHL_B32        28, 2, R_IMM(3)
    R4_S_ADD_CO_U32      10, 10, 28
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Thread geometry
    R4_S_MOV_B32_LIT     28, 0x3FF
    R4_V_AND_B32_E32     V_TID, 28, V_TID           ; tid (x only)
    R4_V_LSHLREV_B32_E32 V_LDOFF, R_IMM(4), V_TID   ; tid * 16
    R4_V_LSHLREV_B32_E32 V_CODE0, R_IMM(6), V_TID   ; tid * 64
    R4_V_AND_B32_E32     V_LANE, R_IMM(31), V_TID
    R4_V_LSHRREV_B32_E32 V_WAVE, R_IMM(5), V_TID
    R4_V_LSHLREV_B32_E32 V_WAVE8, R_IMM(3), V_WAVE
    R4_V_LSHLREV_B32_E32 V_LANE8, R_IMM(3), V_LANE
    R4_V_LSHLREV_B32_E32 V_LANE4, R_IMM(2), V_LANE
    R4_V_LSHLREV_B32_E32 V_WAVE4, R_IMM(2), V_WAVE
    %assign _x 16
    %assign _b 0
    %rep 5
    R4_V_XOR_B32_E32     (V_BP0 + _b), R_IMM(_x), V_LANE
    R4_V_LSHLREV_B32_E32 (V_BP0 + _b), R_IMM(2), (V_BP0 + _b)
    %assign _x _x >> 1
    %assign _b _b + 1
    %endrep
    R4_V_READFIRSTLANE_B32 22, V_WAVE               ; s22 = wave id
    VA_WAIT

    ; Load the 64 logits of this thread (16 x B128, coalesced): chunk c is
    ; columns [c*4096, c*4096 + 4096) = byte offset c * 16384
    %assign _c 0
    %rep 16
    R4_GLOBAL_LOAD_B128  (V_DATA + 4 * _c), V_LDOFF, 4, (_c * 16384)
    %assign _c _c + 1
    %endrep

    ; Scale s = (T > 1e-4) ? rcp(T) : 1.0  -> s21
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     28, T_MIN_F32
    R4_V_MOV_B32_E32     V_T0, 20
    R4_V_RCP_F32_E32     V_T1, R_VSRC(V_T0)
    R4_V_CMP_LT_F32_E32  28, V_T0                   ; vcc = 1e-4 < T
    R4_V_MOV_B32_E32     V_SV, R_F1
    R4_V_CNDMASK_B32_E32 V_SV, R_VSRC(V_SV), V_T1
    R4_V_READFIRSTLANE_B32 21, V_SV
    VA_WAIT

    R4_S_WAIT_LOADCNT    0
    %assign _j 0
    %rep 64
    R4_V_MUL_F32_E32     (V_DATA + _j), 21, (V_DATA + _j)
    %assign _j _j + 1
    %endrep

    RESCAN
    R4_S_MOV_B32         23, R_IMM(0)               ; k = 0
    R4_S_MOV_B32         32, R_IMM(0)               ; Z (wave 0 only)

    ; ======================== even round (slot 0) ===========================
.round_even:
    ROUND_REDUCE         0
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_sum

    ; ---- round 0: m = s24, Z = sum exp2((y - m) * log2e) ----
    R4_S_MOV_B32         27, 24                     ; s27 = m
    R4_S_MOV_B32_LIT     29, LOG2E_F32
    R4_V_MOV_B32_E32     V_T0, 24
    R4_V_MOV_B32_E32     V_SUM, R_IMM(0)
    %assign _j 0
    %rep 64
    R4_V_SUB_F32_E32     V_T1, R_VSRC(V_DATA + _j), V_T0
    R4_V_MUL_F32_E32     V_T1, 29, V_T1
    R4_V_EXP_F32_E32     V_T1, R_VSRC(V_T1)
    R4_V_ADD_F32_E32     V_SUM, R_VSRC(V_SUM), V_T1
    %assign _j _j + 1
    %endrep
    BFLY_SUM             V_SUM
    R4_V_CMP_EQ_U32_E32  R_IMM(0), V_LANE
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    VA_WAIT
    R4_DS_STORE_B32      V_WAVE4, V_SUM, 512
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_sum
    R4_DS_LOAD_B32       V_SUM, V_LANE4, 512
    R4_S_WAIT_DSCNT      0
    BFLY_SUM             V_SUM
    R4_V_READFIRSTLANE_B32 32, V_SUM                ; s32 = Z
    VA_WAIT
.skip_sum:
    STAGE
    R4_S_MOV_B32         26, R_IMM(0)
    R4_S_BRANCH          .knock
.ret_even:
    R4_S_ADD_CO_U32      23, 23, R_IMM(1)
    R4_S_CMP_LT_U32      23, 16
    R4_S_CBRANCH_SCC0    .done

    ; ======================== odd round (slot 256) ==========================
    ROUND_REDUCE         256
    STAGE
    R4_S_MOV_B32         26, R_IMM(1)
    R4_S_BRANCH          .knock
.ret_odd:
    R4_S_ADD_CO_U32      23, 23, R_IMM(1)
    R4_S_CMP_LT_U32      23, 16
    R4_S_CBRANCH_SCC1    .round_even

    ; ======================== write-out (wave 0) ============================
.done:
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wave0_out
    R4_S_ENDPGM
.wave0_out:
    R4_S_WAIT_DSCNT      0
    VA_WAIT                                         ; V_T0/V_T1 last written by VALU (knock-out)
    ; k = lane (< K)
    R4_V_CMP_GT_U32_E32  16, V_LANE                 ; vcc = K > lane
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .out_hi
    R4_DS_LOAD_B32       V_T0, V_LANE8, 1024
    R4_DS_LOAD_B32       V_T1, V_LANE8, 1028
    R4_S_WAIT_DSCNT      0
    R4_GLOBAL_STORE_B32  V_LANE8, V_T0, 8, 0
    R4_GLOBAL_STORE_B32  V_LANE8, V_T1, 8, 4
.out_hi:
    R4_S_MOV_B32         S_EXEC_LO, 31
    ; k = lane + 32 (< K)
    R4_S_WAIT_STORECNT   0
    R4_V_ADD_NC_U32_E32  V_SA, R_IMM(32), V_LANE
    R4_V_CMP_GT_U32_E32  16, V_SA                   ; vcc = K > lane + 32
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .out_stats
    R4_DS_LOAD_B32       V_T0, V_LANE8, 1280
    R4_DS_LOAD_B32       V_T1, V_LANE8, 1284
    R4_S_WAIT_DSCNT      0
    R4_GLOBAL_STORE_B32  V_LANE8, V_T0, 8, 256
    R4_GLOBAL_STORE_B32  V_LANE8, V_T1, 8, 260
.out_stats:
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_STORECNT   0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), V_LANE
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_V_MOV_B32_E32     V_T0, 27                   ; m
    R4_V_MOV_B32_E32     V_T1, 32                   ; Z
    R4_V_MOV_B32_E32     V_SA, R_IMM(0)
    VA_WAIT
    R4_GLOBAL_STORE_B32  V_SA, V_T0, 10, 0
    R4_GLOBAL_STORE_B32  V_SA, V_T1, 10, 4
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; ======================== knock-out + rescan ============================
.knock:
    R4_S_LSHR_B32        35, 25, R_IMM(11)          ; owner wave
    R4_S_CMP_EQ_U32      35, 22
    R4_S_CBRANCH_SCC0    .knock_ret
    R4_S_LSHR_B32        34, 25, R_IMM(6)
    R4_S_AND_B32         34, 34, R_IMM(31)          ; owner lane
    R4_S_AND_B32         33, 25, R_IMM(63)          ; register j
    R4_S_LSHL_B32        28, R_IMM(1), 34
    R4_S_MOV_B32         31, S_EXEC_LO
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_V_MOV_B32_LIT     V_T0, NEG_INF
    %assign _j 0
    %rep 64
    KNOCK1               _j
    %assign _j _j + 1
    %endrep
    R4_S_MOV_B32         S_EXEC_LO, 31
    RESCAN
.knock_ret:
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ret_even
    R4_S_BRANCH          .ret_odd

    ; 16 KiB of s_nop: instruction prefetch reads past s_endpgm
    times 4096 dd 0xBF800000
