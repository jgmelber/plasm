; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_glimmer/kernels/k_df_bf16_mm.asm
; Multi-Row (1 <= B <= 64) BF16 x F32 GEMM for DFlash-2 conv_proj & selector_hidden
;
; Computes Y[b, row] = sum_{j=0..6655} bf16_to_f32(W_bf16[row, j]) * x_f32[b, j]
;   - 1 Wave32 per (8 rows, 8-token chunk): each X load feeds 8 rows and each W load
;     8 tokens (the one-row-per-wave form re-read X from L2 for each of the M rows).
;   - Lane l owns elements 64*it + 2l, 2l+1 (it = 0..103) and accumulates
;     acc += w0*x0; acc += w1*x1 per iteration, then a Wave32 sum: the same FP32 sequence
;     per output as the one-row form, so results are bit-identical.
;   - 4-deep load pipeline: iterations it+1 .. it+3 are in flight while it is consumed.
;   - Token rows b_cnt..7 of a partial chunk read in-bounds stale X (callers' x buffers
;     hold 64 rows) and are not stored.
;
; Kernarg (32B):
;   +0x00: u64 y        (float[B, M])
;   +0x08: u64 W_bf16   (bf16[M, 6656], stride 13312 B)
;   +0x10: u64 x_f32    (float[B, 6656], stride 26624 B; >= 8 * ceil(B / 8) rows)
;   +0x18: u32 M        (multiple of 8)
;   +0x1C: u32 B        (1..64)
; Launch: block_x = 32, grid_x = (M / 8) * ceil(B / 8) * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

; Conservative build (make KDEFS=-DMG_SAFE_LOADCNT): every partial s_wait_loadcnt becomes 0,
; for use if in-order load completion is ever in doubt. Outputs are identical either way.
%ifdef MG_SAFE_LOADCNT
%define SAFE_CNT(n) 0
%else
%define SAFE_CNT(n) (n)
%endif

%define BM_R        8                   ; rows per wave
%define BM_T        8                   ; tokens per chunk
%define BM_D        4                   ; pipeline depth (iterations in flight + 1)
%define BM_NIT      104                 ; 6656 / 64
%define BM_LOADS    (BM_T + BM_R)       ; loads per iteration
%define BM_BUF0     8                   ; buffer k: X v[BUF(k) .. +15] (b64 per token), W v[BUF(k)+16 .. +23]
%define BM_BUFSZ    (2 * BM_T + BM_R)
%define BM_WC       (BM_BUF0 + BM_D * BM_BUFSZ)   ; converted W: w0, w1 per row
%define BM_ACC      (BM_WC + 2 * BM_R)            ; acc[t][r] = v[ACC + t*R + r]
%define BUF_X(k)    (BM_BUF0 + (k) * BM_BUFSZ)
%define BUF_W(k)    (BM_BUF0 + (k) * BM_BUFSZ + 2 * BM_T)

RDNA4_KERNEL_DESC 256, 32, 0, 184, 0, 0x80
times (256 - 64) db 0

%if BM_ACC + BM_T * BM_R > 184
%fatal "k_df_bf16_mm: VGPR budget"
%endif

; ISSUE_IT k: loads of the next iteration (s[6:7] W, s[8:9] X) into buffer k, advance pointers
%macro ISSUE_IT 1
%assign _t 0
%rep BM_T
    R4_GLOBAL_LOAD_B64   (BUF_X(%1) + 2 * _t), 2, 8, (_t * 26624)
%assign _t (_t + 1)
%endrep
%assign _r 0
%rep BM_R
    R4_GLOBAL_LOAD_B32   (BUF_W(%1) + _r), 1, 6, (_r * 13312)
%assign _r (_r + 1)
%endrep
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
%endmacro

; CONSUME_IT k: acc[t][r] += w0[r] * x0[t]; acc[t][r] += w1[r] * x1[t]
%macro CONSUME_IT 1
%assign _r 0
%rep BM_R
    R4_V_AND_B32_E32     (BM_WC + 2 * _r + 1), 20, (BUF_W(%1) + _r)     ; w1 (high bf16 -> f32)
    R4_V_LSHLREV_B32_E32 (BM_WC + 2 * _r), R_IMM(16), (BUF_W(%1) + _r)  ; w0 (low bf16 -> f32)
%assign _r (_r + 1)
%endrep
%assign _t 0
%rep BM_T
%assign _r 0
%rep BM_R
    R4_V_FMAC_F32_E32    (BM_ACC + _t * BM_R + _r), R_VSRC(BM_WC + 2 * _r), (BUF_X(%1) + 2 * _t)
    R4_V_FMAC_F32_E32    (BM_ACC + _t * BM_R + _r), R_VSRC(BM_WC + 2 * _r + 1), (BUF_X(%1) + 2 * _t + 1)
%assign _r (_r + 1)
%endrep
%assign _t (_t + 1)
%endrep
%endmacro

; STEP k: consume buffer k (iteration it = s15) after issuing it + D-1 into buffer (k + D-1) % D
%macro STEP 1
    R4_S_CMP_LT_U32      15, 21
    R4_S_CBRANCH_SCC0    %%last
    ISSUE_IT             (((%1) + BM_D - 1) % BM_D)
    R4_S_WAIT_LOADCNT    SAFE_CNT((BM_D - 1) * BM_LOADS)
    R4_S_BRANCH          %%ready
%%last:
    R4_S_WAIT_LOADCNT    0
%%ready:
    CONSUME_IT           %1
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 24
    R4_S_CBRANCH_SCC0    .k_done
%endmacro

; STORE_TOK t: Wave32 sum of acc[t][0..R-1] (R4_WAVE32_SUM_F32 sequence, interleaved across
; rows) and lane-0 stores of y[b_base + t, row0 .. row0 + R-1]; stops at b_cnt.
%macro STORE_TOK 1
    R4_S_CMP_LT_U32      R_IMM(%1), 11
    R4_S_CBRANCH_SCC0    .done
%assign _c 0
%rep 4
%if _c == 0
    %assign _dpp 0x00B1
%elif _c == 1
    %assign _dpp 0x004E
%elif _c == 2
    %assign _dpp 0x0164
%else
    %assign _dpp 0x0168
%endif
%assign _r 0
%rep BM_R
    R4_V_ADD_F32_DPP     (BM_ACC + (%1) * BM_R + _r), (BM_ACC + (%1) * BM_R + _r), (BM_ACC + (%1) * BM_R + _r), _dpp
%assign _r (_r + 1)
%endrep
%assign _c (_c + 1)
%endrep
%assign _r 0
%rep BM_R
    R4_DS_BPERMUTE_B32   (BM_WC + _r), 4, (BM_ACC + (%1) * BM_R + _r)
%assign _r (_r + 1)
%endrep
    R4_S_WAIT_DSCNT      0
%assign _r 0
%rep BM_R
    R4_V_ADD_F32_E32     (BM_ACC + (%1) * BM_R + _r), R_VSRC(BM_ACC + (%1) * BM_R + _r), (BM_WC + _r)
%assign _r (_r + 1)
%endrep
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
%assign _r 0
%rep BM_R
    R4_GLOBAL_STORE_B32  3, (BM_ACC + (%1) * BM_R + _r), 4, (4 * _r)
%assign _r (_r + 1)
%endrep
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x, s10=M, s11=B
    R4_S_WAIT_KMCNT      0

    ; tgid = chunk * (M / 8) + rg  ->  chunk (s22, 0..7), row0 = rg * 8 (s2)
    R4_S_LSHR_B32        23, 10, R_IMM(3)           ; s23 = n_rg = M / 8
    R4_S_MOV_B32         22, R_IMM(0)
.ch_lp:
    R4_S_CMP_LT_U32      2, 23
    R4_S_CBRANCH_SCC1    .ch_done
    R4_S_SUB_CO_U32      2, 2, 23
    R4_S_ADD_CO_U32      22, 22, R_IMM(1)
    R4_S_BRANCH          .ch_lp
.ch_done:
    R4_S_LSHL_B32        2, 2, R_IMM(3)             ; s2 = row0

    ; b_base = chunk * 8 -> s22; b_cnt = min(8, B - b_base) -> s11
    R4_S_LSHL_B32        22, 22, R_IMM(3)
    R4_S_SUB_CO_U32      11, 11, 22
    R4_S_CMP_LT_U32      11, R_IMM(BM_T)
    R4_S_CBRANCH_SCC1    .bcnt_ok
    R4_S_MOV_B32         11, R_IMM(BM_T)
.bcnt_ok:

    R4_S_LSHL_B32        12, 10, R_IMM(2)           ; s12 = y_stride = M * 4
    R4_S_MOV_B32_LIT     13, 26624                  ; s13 = x_stride = 6656 * 4

    ; W += row0 * 13312
    R4_S_MOV_B32_LIT     14, 13312
    R4_S_MUL_I32         14, 2, 14
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; y += b_base * y_stride + row0 * 4
    R4_S_MUL_I32         14, 22, 12
    R4_S_ADD_CO_U32      4, 4, 14
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_LSHL_B32        14, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 14
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; x += b_base * 26624
    R4_S_MUL_I32         14, 22, 13
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_MOV_B32_LIT     16, 128                    ; W advance per iter (64 * 2 B)
    R4_S_MOV_B32_LIT     17, 256                    ; X advance per iter (64 * 4 B)
    R4_S_MOV_B32_LIT     20, 0xFFFF0000

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = lane * 4 (W b32 offset)
    R4_V_LSHLREV_B32_E32 2, R_IMM(3), 0             ; v2 = lane * 8 (X b64 offset)
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = 0 (store vaddr)

%assign _r BM_ACC
%rep (BM_T * BM_R)
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    ; Prologue: iterations 0 .. D-2 -> buffers 0 .. D-2
%assign _k 0
%rep (BM_D - 1)
    ISSUE_IT             _k
%assign _k (_k + 1)
%endrep

    R4_S_MOV_B32         15, R_IMM(0)               ; it = 0 .. NIT-1
    R4_S_MOV_B32_LIT     21, (BM_NIT - BM_D + 1)    ; it < this -> issue it + D-1
    R4_S_MOV_B32_LIT     24, BM_NIT

.k_loop:
%assign _k 0
%rep BM_D
    STEP                 _k
%assign _k (_k + 1)
%endrep
    R4_S_BRANCH          .k_loop
.k_done:

    ; Epilogue
    R4_V_MOV_B32_E32     4, R_IMM(64)               ; bpermute address: lane 16 * 4
%assign _t 0
%rep BM_T
    STORE_TOK            _t
%assign _t (_t + 1)
%endrep

.done:
    R4_S_ENDPGM
