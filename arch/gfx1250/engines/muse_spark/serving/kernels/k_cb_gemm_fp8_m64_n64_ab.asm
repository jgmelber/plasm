; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; P5 FP8 A[M,K] x B[N,K]^T. Same 64-byte ABI as k_cb_gemm_fp8_m64_n64_tdm.
; Wave32 owns M64 x N64. Three 18 KiB stages each hold A and B in LDS.
; Launch ceil(M/64)*ceil(N/64)*split_k workgroups. Positive M,N,K.
; K must be divisible by 128*split_k; split_k must be a power of two.
; F32 split planes. BF16 only for scale_A != NULL, flags & 1, split_k == 1.
bits 64
%include "gfx1250_strict.inc"

%macro G1250_GLOBAL_STORE_B16 4 ; vaddr, vdata, saddr, offset
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%define PANEL_BYTES (64 * 144)
%define LDS_BYTES   (6 * PANEL_BYTES)
%define ACC         80      ; v16:47 = A, v48:79 = B, v80:207 = 16 accumulators

; D0 contains the panel pointer, D1 describes 64 rows of 128 bytes,
; with 16 bytes of padding per LDS row. Clip both heights at tile edges.
%macro DESC 3 ; descriptor, shape, ptr
    R4_S_MOV_B32       %1, R_IMM(1)
    R4_S_MOV_B32       (%1+2), %3
    R4_S_AND_B32       (%1+3), (%3+1), 51
    R4_S_OR_B32        (%1+3), (%1+3), 52
    R4_S_MOV_B32_LIT   %2, 0x07100000
    R4_S_MOV_B32_LIT   (%2+1), (128 << 16)
    R4_S_MOV_B32_LIT   (%2+2), (64 << 16)
    R4_S_MOV_B32_LIT   (%2+3), (128 << 16)
    R4_S_MOV_B32_LIT   (%2+4), 64
    R4_S_MOV_B32       (%2+5), 19
    R4_S_MOV_B32       (%2+6), R_IMM(0)
    R4_S_MOV_B32       (%2+7), R_IMM(0)
%endmacro

; s56:s61 contain the three pairs of LDS addresses.
%macro PREFETCH 1
    R4_S_MOV_B32        33, (56 + 2 * %1)
    R4_S_MOV_B32        37, (57 + 2 * %1)
    G1250_TENSOR_LOAD_TO_LDS 32,40
    G1250_TENSOR_LOAD_TO_LDS 36,64
    R4_S_ADD_CO_U32      34, 34, 51
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      38, 38, 51
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)
%endmacro

; Each K=128 stage consists of two 16x16x64 WMMA rounds.
; Read all four A fragments first. Each B fragment is reused four times.
%macro DOT 1
    R4_V_ADD_NC_U32_E32 0, (56+2*%1), 4
    %assign half 0
    %rep 2
        %assign row 0
        %rep 8
            R4_DS_LOAD_B128 (16 + 8 * row), 0, (row * 2304 + half*64)
            R4_DS_LOAD_B128 (20 + 8 * row), 0, (row * 2304 + half*64 + 16)
            %assign row row+1
        %endrep
        %assign col 0
        %rep 4
            R4_S_WAIT_DSCNT (2 * (4 - col - 1))
            %assign row 0
            %rep 4
                %assign dest (ACC + 8 * (row * (4) + col))
                G1250_V_WMMA_F32_16X16X64_FP8 dest, (16+8*row), (16+32+8*col), dest
                %assign row row+1
            %endrep
            %assign col col+1
        %endrep
        %assign half half+1
    %endrep
%endmacro

GFX1250_KERNEL_DESC 256, 64, LDS_BYTES, 208, 0, 0x80
times (256 - 64) db 0
    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=C, s[6:7]=A, s[8:9]=B, s10=M, s11=N
    R4_S_LOAD_B128       12, 0, 32                  ; s12=K, s13=split_k, s14=flags, s15=_pad
    R4_S_WAIT_KMCNT      0
    ; Compute split_k_shift = log2(split_k) into s26
    R4_S_MOV_B32         26, R_IMM(0)
    R4_S_MOV_B32         27, 13
.sk_log_lp:
    R4_S_CMP_GE_U32      27, R_IMM(2)
    R4_S_CBRANCH_SCC0    .sk_log_done
    R4_S_LSHR_B32        27, 27, R_IMM(1)
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_BRANCH          .sk_log_lp
.sk_log_done:
    R4_S_SUB_CO_U32      27, 13, R_IMM(1)
    R4_S_AND_B32         28, 2, 27                  ; s28 = k_slice
    R4_S_LSHR_B32        16, 2, 26                  ; s16 = mn_wg

    ; wg_tiles_m = (M + 63) >> 6 (N-major WG order: all M-tiles for same N-tile hit L2!)
    R4_S_ADD_CO_U32      14, 10, R_IMM(63)
    R4_S_LSHR_B32        14, 14, R_IMM(6)

    ; Decompose mn_wg (s16) -> (wg_n = s15, tile_m = s16)
    R4_S_MOV_B32         15, R_IMM(0)
.div_lp:
    R4_S_CMP_LT_U32      16, 14
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      16, 16, 14
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_LSHL_B32        17, 16, R_IMM(6)           ; s17 = m_base = tile_m * 64
    R4_S_LSHL_B32        18, 15, R_IMM(6)           ; n_base
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; lane row
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0             ; lane half

    ; Advance C_out to slice k_slice (only when k_slice > 0, always F32 for split_k > 1)
    R4_S_MUL_I32         20, 10, 11
    R4_S_LSHL_B32        20, 20, R_IMM(2)
    R4_S_MUL_I32         20, 20, 28
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_MOV_B32         19, 12                     ; FP8 row stride in bytes
    R4_S_LSHR_B32        23, 12, R_IMM(7)
    R4_S_LSHR_B32        23, 23, 26                 ; s23 = n_ktiles
    R4_S_MUL_I32         24, 28, 23
    R4_S_LSHL_B32        24, 24, R_IMM(7)           ; s24 = k_start_bytes

    ; Advance A to (m_base, k_start) and B to (n_base, k_start)
    R4_S_MUL_I32         20, 17, 19
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 24
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MUL_I32         20, 18, 19
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 24
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)


    R4_S_MOV_B32         56, R_IMM(0)
    R4_S_MOV_B32_LIT     57, PANEL_BYTES
    R4_S_MOV_B32_LIT     58, (2 * PANEL_BYTES)
    R4_S_MOV_B32_LIT     59, (3 * PANEL_BYTES)
    R4_S_MOV_B32_LIT     60, (4 * PANEL_BYTES)
    R4_S_MOV_B32_LIT     61, (5 * PANEL_BYTES)
    R4_S_MOV_B32_LIT     51, 0x01ffffff
    R4_S_MOV_B32_LIT     52, 0x80000000
    DESC 32, 40, 6
    DESC 36, 64, 8
    R4_S_SUB_CO_U32      22, 10, 17                 ; rows from m_base to M
    R4_S_CMP_GE_U32      22, R_IMM(64)
    R4_S_CBRANCH_SCC1    .full
    R4_S_LSHL_B32        42, 22, R_IMM(16)
    R4_S_MOV_B32         44, 22
.full:
    R4_S_SUB_CO_U32 22, 11, 18                      ; columns from n_base to N
    R4_S_CMP_GE_U32 22, R_IMM(64)
    R4_S_CBRANCH_SCC1 .b_full
    R4_S_LSHL_B32 66, 22, R_IMM(16)
    R4_S_MOV_B32 68, 22
.b_full:
    R4_S_MOV_B32_LIT 51, 128
    R4_S_MOV_B32_LIT 52, 144
    R4_V_LSHLREV_B32_E32 8, R_IMM(5), 2
    R4_V_MUL_LO_U32 4, R_VSRC(1), 52
    R4_V_ADD_NC_U32_E32 4, R_VSRC(4), 8
    PREFETCH 0
    %assign reg ACC
    %rep 128
        R4_V_MOV_B32_E32 reg, R_IMM(0)
        %assign reg reg+1
    %endrep
    R4_S_CMP_EQ_U32 23, R_IMM(1)
    R4_S_CBRANCH_SCC0 .multi
    G1250_S_WAIT_TENSORCNT 0
    DOT 0
    R4_S_BRANCH .done
.multi:
    PREFETCH 1
    ; The two oldest panels are ready once only four TDM loads remain.
    R4_S_SUB_CO_U32 23, 23, R_IMM(2)
.loop:
    R4_S_CMP_GE_U32 23, R_IMM(3)
    R4_S_CBRANCH_SCC0 .tail
    PREFETCH 2
    G1250_S_WAIT_TENSORCNT 4
    DOT 0
    PREFETCH 0
    G1250_S_WAIT_TENSORCNT 4
    DOT 1
    PREFETCH 1
    G1250_S_WAIT_TENSORCNT 4
    DOT 2
    R4_S_SUB_CO_U32 23, 23, R_IMM(3)
    R4_S_BRANCH .loop
.tail:
    R4_S_CMP_EQ_U32 23, R_IMM(0)
    R4_S_CBRANCH_SCC1 .last2
    PREFETCH 2
    G1250_S_WAIT_TENSORCNT 4
    DOT 0
    R4_S_CMP_EQ_U32 23, R_IMM(1)
    R4_S_CBRANCH_SCC1 .last3
    PREFETCH 0
    G1250_S_WAIT_TENSORCNT 4
    DOT 1
    G1250_S_WAIT_TENSORCNT 2
    DOT 2
    G1250_S_WAIT_TENSORCNT 0
    DOT 0
    R4_S_BRANCH .done
.last3:
    G1250_S_WAIT_TENSORCNT 2
    DOT 1
    G1250_S_WAIT_TENSORCNT 0
    DOT 2
    R4_S_BRANCH .done
.last2:
    G1250_S_WAIT_TENSORCNT 2
    DOT 0
    G1250_S_WAIT_TENSORCNT 0
    DOT 1
.done:
    ; All TDM and LDS traffic drained. Reuse source registers for scales.
    R4_S_LOAD_B32 55, 0, 40
    R4_S_LOAD_B128 56, 0, 48               ; scale_B, scale_A
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2
    R4_V_ADD_NC_U32_E32 10, 17, 10         ; first output row
    R4_V_ADD_NC_U32_E32 11, 18, 1          ; first output column
    R4_V_MUL_LO_U32 13, R_VSRC(10), 11
    R4_V_ADD_NC_U32_E32 13, R_VSRC(13), 11 ; first output element index
    R4_S_MOV_B32 37, S_EXEC_LO
    R4_S_WAIT_KMCNT 0
    R4_S_OR_B32 54, 58, 59

    ; Keep one column mask per fragment for the output. No out-of-range loads.
    %assign col 0
    %rep 4
        R4_V_ADD_NC_U32_E32 12, R_IMM(16*col), 11
        R4_V_LSHLREV_B32_E32 14, R_IMM(2), 12
        R4_V_CMP_GT_U32_E32 11, 12
        R4_S_MOV_B32 (40+col), S_VCC_LO
        R4_S_MOV_B32 S_EXEC_LO, (40+col)
        R4_GLOBAL_LOAD_B32 (16+col), 14, 56, 0
        R4_S_MOV_B32 S_EXEC_LO, 37
        %assign col col+1
    %endrep
    R4_S_CMP_EQ_U32 54, R_IMM(0)
    R4_S_CBRANCH_SCC1 .b_only

    ; v24:55 = one scale_A per output row of this lane, shared by four columns.
    %assign row 0
    %rep 4
        %assign i 0
        %rep 8
            R4_V_ADD_NC_U32_E32 12, R_IMM(16*row+i), 10
            R4_V_LSHLREV_B32_E32 14, R_IMM(2), 12
            R4_V_CMP_GT_U32_E32 10, 12
            R4_S_MOV_B32 S_EXEC_LO, S_VCC_LO
            R4_GLOBAL_LOAD_B32 (24+8*row+i), 14, 58, 0
            R4_S_MOV_B32 S_EXEC_LO, 37
            %assign i i+1
        %endrep
        %assign row row+1
    %endrep

; Preserve stock's two F32 rounding points. Inactive tail elements are discarded.
%macro SCALE_TILE 1
    R4_S_WAIT_LOADCNT 0
    %assign row 0
    %rep 4
        %assign i 0
        %rep 8
            %assign col 0
            %rep 4
                %assign dst (ACC + 8*(4*row+col) + i)
                %if %1
                    R4_V_MUL_F32_E32 (20+col), R_VSRC(16+col), (24+8*row+i)
                    R4_V_MUL_F32_E32 dst, R_VSRC(dst), (20+col)
                %else
                    R4_V_MUL_F32_E32 dst, R_VSRC(dst), (16+col)
                %endif
                %assign col col+1
            %endrep
            %assign i i+1
        %endrep
        %assign row row+1
    %endrep
%endmacro

    SCALE_TILE 1
    R4_S_CMP_EQ_U32 13, R_IMM(1)
    R4_S_CBRANCH_SCC0 .store_f32
    R4_S_AND_B32 55, 55, R_IMM(1)
    R4_S_CBRANCH_SCC1 .store_bf16
    R4_S_BRANCH .store_f32
.b_only:
    SCALE_TILE 0

; Byte shift 2 for FP32 or 1 for BF16. Column offsets are 16 elements apart.
%macro STORE_TILE 1
    R4_V_LSHLREV_B32_E32 13, R_IMM(%1), 13
    R4_S_LSHL_B32 36, 11, R_IMM(%1)
    R4_S_MUL_I32 38, 36, R_IMM(9)
    %assign row 0
    %rep 4
        %assign i 0
        %rep 8
            R4_V_CMP_GT_U32_E32 10, 10
            R4_S_MOV_B32 44, S_VCC_LO
            %assign col 0
            %rep 4
                %assign dst (ACC + 8*(4*row+col) + i)
                R4_S_AND_B32 S_EXEC_LO, 44, (40+col)
                %if %1 == 1
                    R4_V_LSHRREV_B32_E32 14, R_IMM(16), dst
                    R4_V_AND_B32_E32 14, R_IMM(1), 14
                    R4_V_ADD_NC_U32_E32 15, 39, dst
                    R4_V_ADD_NC_U32_E32 15, R_VSRC(14), 15
                    R4_V_LSHRREV_B32_E32 15, R_IMM(16), 15
                    G1250_GLOBAL_STORE_B16 13, 15, 4, (32*col)
                %else
                    R4_GLOBAL_STORE_B32 13, dst, 4, (64*col)
                %endif
                %assign col col+1
            %endrep
            R4_S_MOV_B32 S_EXEC_LO, 37
            %if i == 7
                R4_V_ADD_NC_U32_E32 10, R_IMM(9), 10
                R4_V_ADD_NC_U32_E32 13, 38, 13
            %else
                R4_V_ADD_NC_U32_E32 10, R_IMM(1), 10
                R4_V_ADD_NC_U32_E32 13, 36, 13
            %endif
            %assign i i+1
        %endrep
        %assign row row+1
    %endrep
    R4_S_WAIT_STORECNT 0
    R4_S_ENDPGM
%endmacro

.store_f32:
    STORE_TILE 2
.store_bf16:
    R4_S_MOV_B32_LIT 39, 0x7fff
    STORE_TILE 1
