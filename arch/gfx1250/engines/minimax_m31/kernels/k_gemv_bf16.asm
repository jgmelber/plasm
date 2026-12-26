; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; minimax_m31/kernels/k_gemv_bf16.asm - gfx1250 Fast BF16 GEMV (for lm_head)
;
; Computes y[m] = dot(bf16_to_f32(W[m, :]), x[:]) for m = 0..M-1.
; 1 Wave32 per row m = tgid_x, 256 K-elements/iter (8 BF16s via B128 + 8 activations).
; Optional 128-K tail if K & 128.
;
; Kernarg (32B):
;   +0x00: u64 y_out  (f32[M])
;   +0x08: u64 W_bf16 (bf16[M, K])
;   +0x10: u64 x      (act[K])
;   +0x18: u32 M (25008)
;   +0x1C: u32 K (6144, multiple of 128)
; Launch: block_x = 32, grid_x = M * 32, lds_bytes = 0
; ============================================================================
bits 64
%ifdef MM_T4_PAGED
%include "kernels/chunk_attention.inc"
%else
%include "gfx1250_strict.inc"
%endif
%include "kernels/prefill.inc"

%ifdef MM_T4_PAGED
; T4 compacted LM-head gather extension (48 B):
;   +0x20: u64 head_gather (T4HeadGatherEntry[n_head], 16 B/entry; batch_row at +0)
;   +0x28: u32 n_head
;   +0x2C: u32 _pad
; Launch: block_x = 32, grid_x = M * n_head * 32 (tgid = m * n_head + h_idx)
GFX1250_KERNEL_DESC 256, 48, 0, 24, 0, 0x80
%elifdef MM_PREFILL
GFX1250_KERNEL_DESC 256, 32, 0, 56, 0, 0x80
%else
GFX1250_KERNEL_DESC 256, 32, 0, 24, 0, 0x80
%endif
times (256 - 64) db 0

%ifdef MM_T4_PAGED
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x, s10=M, s11=K
    R4_S_LOAD_B128       24, 0, 32                  ; s[24:25]=head_gather, s26=n_head (4-aligned!)
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC0    .t4_has_head
    R4_S_ENDPGM
.t4_has_head:
    CHUNK_UDIV_MOD       2, 26, 28, 3, 27, 2, 3     ; s28 = m, s3 = h_idx
    R4_S_MOV_B32         2, 28
    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .t4_row_ok
    R4_S_ENDPGM
.t4_row_ok:
    ; Load src_row = head_gather[h_idx].batch_row
    R4_S_LSHL_B32        28, 3, R_IMM(4)
    R4_S_ADD_CO_U32      28, 24, 28
    R4_S_ADD_CO_CI_U32   29, 25, R_IMM(0)
    R4_S_LOAD_B32        30, 28, 0
    R4_S_WAIT_KMCNT      0
    ; Advance x += src_row * MM_ROW_BYTES, y_out += h_idx * (M * 4)
    R4_S_MOV_B32_LIT     27, MM_ROW_BYTES
    CHUNK_ADD_MUL_U64    8, 30, 27, 28, 29
    R4_S_LSHL_B32        27, 10, R_IMM(2)
    CHUNK_ADD_MUL_U64    4, 3, 27, 28, 29
%else
    MM_ROW_ID
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x, s10=M, s11=K
    R4_S_WAIT_KMCNT      0
%ifdef MM_PREFILL
    MM_ADVANCE MM_ROW_BYTES, 8
    R4_S_LSHL_B32        48, 10, R_IMM(2)           ; M * 4 bytes/row
    R4_S_MUL_I32         48, 3, 48
    R4_S_ADD_CO_U32      4, 4, 48
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
%endif

    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:
%endif

    ; Advance W by m * K * 2 (max 25008 * 12288 = 307 MB < 4 GB)
    R4_S_LSHL_B32        12, 11, R_IMM(1)           ; K * 2
    R4_S_MUL_I32         13, 2, 12
    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MOV_B32_LIT     19, 0xFFFF0000
    R4_V_MOV_B32_E32     1, R_IMM(0)                ; acc0
    R4_V_MOV_B32_E32     20, R_IMM(0)               ; acc1 (dual accumulator ILP)

    ; Main loop: 256 K-elements/iter (s15 = K >> 8)
    R4_S_LSHR_B32        15, 11, R_IMM(8)
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC1    .check_tail

    R4_S_MOV_B32         16, R_IMM(0)
    R4_S_MOV_B32_LIT     17, 512                    ; W stride = 256 * 2 B
    R4_S_MOV_B32_LIT     18, 256*ACT_BYTES

    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0             ; lane * 16 (W B128 offset)
    R4_V_LSHLREV_B32_E32 3, R_IMM(3+ACT_SHIFT), 0

.k256_lp:
    R4_GLOBAL_LOAD_B128  4,  2, 6, 0                ; v[4:7] = 8 x BF16
    ACT_LOAD4 8, 3, 8, 0                ; v[8:11] = x[0..3]
    ACT_LOAD4 12, 3, 8, 4*ACT_BYTES               ; v[12:15] = x[4..7]
    R4_S_WAIT_LOADCNT    0
    ACT_WIDEN4 8
    ACT_WIDEN4 12

    R4_V_LSHLREV_B32_E32 16, R_IMM(16), 4
    R4_V_AND_B32_E32     17, 19, 4
    R4_V_LSHLREV_B32_E32 18, R_IMM(16), 5
    R4_V_AND_B32_E32     19, 19, 5
    R4_V_FMAC_F32_E32    1,  R_VSRC(16), 8
    R4_V_FMAC_F32_E32    20, R_VSRC(17), 9
    R4_V_FMAC_F32_E32    1,  R_VSRC(18), 10
    R4_V_FMAC_F32_E32    20, R_VSRC(19), 11

    R4_V_LSHLREV_B32_E32 16, R_IMM(16), 6
    R4_V_AND_B32_E32     17, 19, 6
    R4_V_LSHLREV_B32_E32 18, R_IMM(16), 7
    R4_V_AND_B32_E32     19, 19, 7
    R4_V_FMAC_F32_E32    1,  R_VSRC(16), 12
    R4_V_FMAC_F32_E32    20, R_VSRC(17), 13
    R4_V_FMAC_F32_E32    1,  R_VSRC(18), 14
    R4_V_FMAC_F32_E32    20, R_VSRC(19), 15

    R4_S_ADD_CO_U32      6, 6, 17
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 18
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, R_IMM(1)
    R4_S_CMP_LT_U32      16, 15
    R4_S_CBRANCH_SCC1    .k256_lp

.check_tail:
    R4_V_ADD_F32_E32     1, R_VSRC(1), 20
    R4_S_MOV_B32_LIT     17, 128
    R4_S_AND_B32         17, 11, 17
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .reduce

    R4_V_LSHLREV_B32_E32 2, R_IMM(3), 0             ; lane * 8 (W B64)
    R4_V_LSHLREV_B32_E32 3, R_IMM(2+ACT_SHIFT), 0
    R4_GLOBAL_LOAD_B64   4, 2, 6, 0
    ACT_LOAD4 8, 3, 8, 0
    R4_S_WAIT_LOADCNT    0
    ACT_WIDEN4 8
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), 4
    R4_V_AND_B32_E32     17, 19, 4
    R4_V_LSHLREV_B32_E32 18, R_IMM(16), 5
    R4_V_AND_B32_E32     19, 19, 5
    R4_V_FMAC_F32_E32    1, R_VSRC(16), 8
    R4_V_FMAC_F32_E32    1, R_VSRC(17), 9
    R4_V_FMAC_F32_E32    1, R_VSRC(18), 10
    R4_V_FMAC_F32_E32    1, R_VSRC(19), 11

.reduce:
    R4_WAVE32_SUM_F32    1, 12

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_LSHL_B32        21, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 21
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_GLOBAL_STORE_B32  2, 1, 4, 0
.done:
    R4_S_ENDPGM
