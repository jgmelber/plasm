; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; minimax_m31/kernels/k_gemv_f32.asm - gfx1250 Fast F32 GEMV (for MoE Router Gate)
;
; Computes y[row, e] = dot(W[e, :], x[row, :]) for e = 0..M_exp-1 (FP32 weights).
; Under MM_BF16_ACT (SPX): 8-wave (256-thread) split-K shared-weight kernel
; parameterized for M=1 (TILE_ROWS=1), M=8 (TILE_ROWS=8), and M=64/256/1024
; (MM_BATCH, TILE_ROWS=8). Reads the 3 MiB FP32 router weights ONCE per 8 rows,
; pipelines B128 weight loads across K=2048 steps, and uses an identical
; 2-accumulator FMA + 8-split balanced tree reduction so outputs are
; bit-identical across 1, 8, and 64/256/1024 rows.
;
; Kernarg (32B):
;   +0x00: u64 y_out (f32[rows, M_exp], stride MM_LOGIT_BYTES = 512)
;   +0x08: u64 W_f32 (f32[M_exp, K])
;   +0x10: u64 x     (act[rows, K], stride MM_ROW_BYTES = 12288)
;   +0x18: u32 M_exp (128)
;   +0x1C: u32 K     (6144, multiple of 2048 under MM_BF16_ACT)
; Launch (MM_BF16_ACT): block_x = 256, lds_bytes = 256,
;   grid_x = M_exp * 256 (M=1, M=8) or M_exp * (MM_ROWS/8) * 256 (MM_BATCH).
; ============================================================================
bits 64
%ifdef MM_T4_PAGED
%include "kernels/chunk_attention.inc"
%else
%include "gfx1250_strict.inc"
%endif
%include "kernels/prefill.inc"

%ifdef MM_BF16_ACT

%ifdef MM_BATCH
    %define TILE_ROWS 8
    %define R_TILE_BITS (MM_ROW_BITS - 3)
    %define VGPR_COUNT 80
%elifdef MM_PREFILL
    %define TILE_ROWS MM_ROWS
    %define VGPR_COUNT 80
%else
    %define TILE_ROWS 1
    %define VGPR_COUNT 80
%endif

%define SPLIT 8
%define STEP  (256 * SPLIT)     ; 2048 elements per iteration across 8 waves

%macro R_ADD64 2
    R4_S_ADD_CO_U32    %1, %1, %2
    R4_S_ADD_CO_CI_U32 %1+1, %1+1, R_IMM(0)
%endmacro

; Issue 2x B128 FP32 weight loads for stage (%1 = 0 -> v[4:11], 1 -> v[12:19])
; and advance W base pointer s[6:7] by STEP * 4 (8192 B).
%macro ISSUE_W 1
    %assign _rw_buf (4 + 8*(%1))
    R4_GLOBAL_LOAD_B128 _rw_buf,     2, 6, 0
    R4_GLOBAL_LOAD_B128 (_rw_buf+4), 2, 6, 16
    R_ADD64 6, 17
%endmacro

; Issue TILE_ROWS x B128 BF16 activation loads into v[36 .. 36 + 4*TILE_ROWS - 1]
; and advance x base pointer s[8:9] by STEP * 2 (4096 B).
%macro ISSUE_X 0
    %assign _rx_r 0
    %rep TILE_ROWS
        R4_GLOBAL_LOAD_B128 (36 + 4*_rx_r), 3, 8, (_rx_r * MM_ROW_BYTES)
        %assign _rx_r _rx_r + 1
    %endrep
    R_ADD64 8, 18
%endmacro

; Compute one K=2048 stage (%1 = 0 or 1), optionally prefetching next stage (%2 = 0 or 1).
; Entry FIFO: [cur W (2 loads)], [cur X (TILE_ROWS loads)].
; Exit FIFO (when %2==1): [nxt W (2 loads)], [nxt X (TILE_ROWS loads)].
%macro COMPUTE_R 2
    %assign _rc_buf (4 + 8*(%1))
    %assign _rc_tail (2 * (%2))
    R4_S_WAIT_LOADCNT TILE_ROWS
%if %2
    ISSUE_W (1 - (%1))
%endif
    %assign _rc_r 0
    %rep TILE_ROWS
        R4_S_WAIT_LOADCNT (_rc_tail + (TILE_ROWS - 1 - _rc_r))
        %assign _rc_k 0
        %rep 4
            R4_V_LSHLREV_B32_E32 (68 + 2*_rc_k),     R_IMM(16), (36 + 4*_rc_r + _rc_k)
            R4_V_AND_B32_E32     (68 + 2*_rc_k + 1), 25,        (36 + 4*_rc_r + _rc_k)
            %assign _rc_k _rc_k + 1
        %endrep
        R4_V_FMAC_F32_E32 (20 + _rc_r), R_VSRC(_rc_buf + 0), 68
        R4_V_FMAC_F32_E32 (28 + _rc_r), R_VSRC(_rc_buf + 1), 69
        R4_V_FMAC_F32_E32 (20 + _rc_r), R_VSRC(_rc_buf + 2), 70
        R4_V_FMAC_F32_E32 (28 + _rc_r), R_VSRC(_rc_buf + 3), 71
        R4_V_FMAC_F32_E32 (20 + _rc_r), R_VSRC(_rc_buf + 4), 72
        R4_V_FMAC_F32_E32 (28 + _rc_r), R_VSRC(_rc_buf + 5), 73
        R4_V_FMAC_F32_E32 (20 + _rc_r), R_VSRC(_rc_buf + 6), 74
        R4_V_FMAC_F32_E32 (28 + _rc_r), R_VSRC(_rc_buf + 7), 75
        %assign _rc_r _rc_r + 1
    %endrep
%if %2
    ISSUE_X
%endif
%endmacro

%ifdef MM_T4_PAGED
GFX1250_KERNEL_DESC 256, 40, 256, VGPR_COUNT, 0, 0x80
%else
GFX1250_KERNEL_DESC 256, 32, 256, VGPR_COUNT, 0, 0x80
%endif
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x, s10=M_exp, s11=K
%ifdef MM_T4_PAGED
    R4_S_LOAD_B32        26, 0, 32                  ; s26 = M_pad (multiple of 8)
%endif
    R4_S_WAIT_KMCNT      0

%ifdef MM_T4_PAGED
    R4_S_LSHR_B32        26, 26, R_IMM(3)           ; s26 = n_r_tiles = M_pad / 8
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC0    .have_rtiles
    R4_S_ENDPGM
.have_rtiles:
    CHUNK_UDIV_MOD       2, 26, 27, 3, 28, 2, 3     ; s27 = expert, s3 = r_tile
    R4_S_MOV_B32         2, 27
    R4_S_LSHL_B32        3, 3, R_IMM(3)             ; s3 = row_base = r_tile * 8
%elifdef MM_BATCH
    R4_S_MOV_B32_LIT     24, (1 << R_TILE_BITS) - 1
    R4_S_AND_B32         3, 2, 24                   ; r_tile
    R4_S_LSHL_B32        3, 3, R_IMM(3)             ; s3 = row_base = r_tile * 8
    R4_S_LSHR_B32        2, 2, R_IMM(R_TILE_BITS)   ; s2 = expert
%else
    R4_S_MOV_B32         3, R_IMM(0)                ; s3 = row_base = 0
%endif

    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .exp_ok
    R4_S_ENDPGM
.exp_ok:

    ; Wave (s20 = 0..7) and lane (v1 = 0..31)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 20, 1                    ; s20 = wave (0..7)
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)

    ; Advance y_out (s[4:5]) += row_base * MM_LOGIT_BYTES + expert * 4
    R4_S_LSHL_B32        12, 3, R_IMM(9)            ; row_base * 512
    R4_S_LSHL_B32        13, 2, R_IMM(2)            ; expert * 4
    R4_S_ADD_CO_U32      12, 12, 13
    R_ADD64 4, 12

    ; Advance W (s[6:7]) += (expert * K + wave * 256) * 4
    R4_S_LSHL_B32        12, 11, R_IMM(2)           ; K * 4
    R4_S_MUL_I32         13, 2, 12                  ; expert * K * 4
    R4_S_LSHL_B32        14, 20, R_IMM(10)          ; wave * 1024
    R4_S_ADD_CO_U32      13, 13, 14
    R_ADD64 6, 13

    ; Advance x (s[8:9]) += row_base * MM_ROW_BYTES + wave * 512
    R4_S_MOV_B32_LIT     12, MM_ROW_BYTES
    R4_S_MUL_I32         13, 3, 12
    R4_S_LSHL_B32        14, 20, R_IMM(9)           ; wave * 512
    R4_S_ADD_CO_U32      13, 13, 14
    R_ADD64 8, 13

    ; Constants & lane offsets
    R4_S_MOV_B32_LIT     17, STEP * 4               ; 8192 B per W step
    R4_S_MOV_B32_LIT     18, STEP * 2               ; 4096 B per x step
    R4_S_MOV_B32_LIT     25, 0xFFFF0000             ; BF16 hi-half mask
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 1             ; v2 = lane * 32 (8 FP32)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1             ; v3 = lane * 16 (8 BF16)

    ; Zero accumulators acc0[0..TILE_ROWS-1] in v[20..] and acc1 in v[28..]
    %assign _r 0
    %rep TILE_ROWS
        R4_V_MOV_B32_E32 (20 + _r), R_IMM(0)
        R4_V_MOV_B32_E32 (28 + _r), R_IMM(0)
        %assign _r _r + 1
    %endrep

    ; n_iters (s30) = K >> 11 (>= 1)
    R4_S_LSHR_B32        30, 11, R_IMM(11)
    ISSUE_W 0
    ISSUE_X
    R4_S_CMP_EQ_U32      30, R_IMM(1)
    R4_S_CBRANCH_SCC1    .fin0
.lp:
    COMPUTE_R 0, 1
    R4_S_SUB_CO_U32      30, 30, R_IMM(1)
    R4_S_CMP_EQ_U32      30, R_IMM(1)
    R4_S_CBRANCH_SCC1    .fin1
    COMPUTE_R 1, 1
    R4_S_SUB_CO_U32      30, 30, R_IMM(1)
    R4_S_CMP_EQ_U32      30, R_IMM(1)
    R4_S_CBRANCH_SCC1    .fin0
    R4_S_BRANCH          .lp
.fin0:
    COMPUTE_R 0, 0
    R4_S_BRANCH          .reduce
.fin1:
    COMPUTE_R 1, 0

.reduce:
    ; Combine acc0 + acc1 and wave32 sum for each row in this tile
    %assign _r 0
    %rep TILE_ROWS
        R4_V_ADD_F32_E32  (20 + _r), R_VSRC(20 + _r), (28 + _r)
        R4_WAVE32_SUM_F32 (20 + _r), 36
        %assign _r _r + 1
    %endrep

    ; Wave leaders (lane 0) store TILE_ROWS partials to LDS[wave * 32 + r * 4]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 22, S_VCC_LO
    R4_S_LSHL_B32        21, 20, R_IMM(5)           ; wave * 32
    R4_V_MOV_B32_E32     2, 21
    %assign _r 0
    %rep TILE_ROWS
        R4_DS_STORE_B32  2, (20 + _r), (4 * _r)
        %assign _r _r + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 22
    R4_S_BARRIER

    ; Wave 0, lanes 0..TILE_ROWS-1 reduce the 8 wave splits in a fixed balanced tree
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    .done
    R4_V_CMP_GT_U32_E32  R_IMM(TILE_ROWS), 1
    R4_S_MOV_B32         S_EXEC_LO, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; lane * 4
    %assign _w 0
    %rep 8
        R4_DS_LOAD_B32   (4 + _w), 2, (32 * _w)
        %assign _w _w + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    %assign _i 0
    %rep 4
        R4_V_ADD_F32_E32 (4 + _i), R_VSRC(4 + _i), (8 + _i)
        %assign _i _i + 1
    %endrep
    R4_V_ADD_F32_E32     4, R_VSRC(4), 6
    R4_V_ADD_F32_E32     5, R_VSRC(5), 7
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_LSHLREV_B32_E32 2, R_IMM(9), 1             ; lane * MM_LOGIT_BYTES (512)
    R4_GLOBAL_STORE_B32  2, 4, 4, 0
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM

%else
; Legacy FP32 activation fallback (DPX / BF16_ACT=0 builds)
GFX1250_KERNEL_DESC 256, 32, 0, 24, 0, 0x80
times (256 - 64) db 0

    MM_ROW_ID
    R4_S_LOAD_B256       4, 0, 0
    R4_S_WAIT_KMCNT      0
    MM_ADVANCE MM_LOGIT_BYTES, 4
    MM_ADVANCE MM_ROW_BYTES, 8

    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

    R4_S_LSHL_B32        12, 11, R_IMM(2)
    R4_S_MUL_I32         13, 2, 12
    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     20, R_IMM(0)

    R4_S_LSHR_B32        15, 11, R_IMM(8)
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC1    .check_tail

    R4_S_MOV_B32         16, R_IMM(0)
    R4_S_MOV_B32_LIT     17, 1024
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 0

.k256_lp:
    R4_GLOBAL_LOAD_B128  4,  2, 6, 0
    R4_GLOBAL_LOAD_B128  8,  2, 6, 16
    R4_GLOBAL_LOAD_B128  12, 2, 8, 0
    R4_GLOBAL_LOAD_B128  16, 2, 8, 16
    R4_S_WAIT_LOADCNT    0

    R4_V_FMAC_F32_E32    1,  R_VSRC(4), 12
    R4_V_FMAC_F32_E32    20, R_VSRC(5), 13
    R4_V_FMAC_F32_E32    1,  R_VSRC(6), 14
    R4_V_FMAC_F32_E32    20, R_VSRC(7), 15
    R4_V_FMAC_F32_E32    1,  R_VSRC(8), 16
    R4_V_FMAC_F32_E32    20, R_VSRC(9), 17
    R4_V_FMAC_F32_E32    1,  R_VSRC(10), 18
    R4_V_FMAC_F32_E32    20, R_VSRC(11), 19

    R4_S_ADD_CO_U32      6, 6, 17
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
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

    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0
    R4_GLOBAL_LOAD_B128  4, 2, 6, 0
    R4_GLOBAL_LOAD_B128  8, 2, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    1, R_VSRC(4), 8
    R4_V_FMAC_F32_E32    1, R_VSRC(5), 9
    R4_V_FMAC_F32_E32    1, R_VSRC(6), 10
    R4_V_FMAC_F32_E32    1, R_VSRC(7), 11

.reduce:
    R4_WAVE32_SUM_F32    1, 12

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 18, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_LSHL_B32        19, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 19
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_GLOBAL_STORE_B32  2, 1, 4, 0
.done:
    R4_S_ENDPGM
%endif
