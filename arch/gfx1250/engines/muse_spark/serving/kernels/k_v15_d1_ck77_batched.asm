; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_gemm_fp8_m16_n64_ab_sk.asm
; Single-Pass Self-Reducing Atomic Split-K Small-M FP8 GEMM (gfx1250)
; One Wave32 owns a 16 x 64 tile, with three wave-private 11.25 KiB LDS stages
; (34,560 B LDS, 96 VGPRs).
;
; Eliminates the separate k_cb_reduce_splitk dispatch and AQL barrier when
; split_k > 1:
; - Each K-slice stores raw (unscaled) F32 partials with scope:SCOPE_DEV,
;   waits storecnt 0, and Lane 0 executes global_atomic_add_u32_rtn(+1, SCOPE_DEV)
;   on tile_done[mn_wg].
; - Only the last K-slice (old == split_k - 1) resets tile_done[mn_wg] = 0,
;   runs CU-scope global_inv, reduces the remaining (split_k - 1) peer slices
;   from L2 into its live accumulators, applies scale_B (* scale_A) ONCE, and
;   writes final F32 or RNE BF16 directly to C_out.
;
; Kernarg (80B):
; +0x00: u64 C_out (final F32 or BF16 output [M, N])
; +0x08: u64 A     (fp8[M, K])
; +0x10: u64 B     (fp8[N, K])
; +0x18: u32 M
; +0x1C: u32 N     (arbitrary multiple of 16; non-64 tail guarded via col masks)
; +0x20: u32 K     (multiple of 128 * split_k)
; +0x24: u32 split_k (power of 2: 1, 2, 4, 8, 16)
; +0x28: u32 flags (bit0: 0=F32 out, 1=RNE BF16 out when scale_A != NULL)
; +0x2C: u32 _pad
; +0x30: u64 scale_B (f32[N])
; +0x38: u64 scale_A (f32[M], or 0 for B-only scaling)
; +0x40: u64 sk_partials (f32[split_k, M, N], unused when split_k == 1)
; +0x48: u64 tile_done   (u32[ceil(M/16)*ceil(N/64)], zeroed once at init)
;
; Launch: ceil(M / 16) * ceil(N / 64) * split_k WGs of 32 threads, 34560 B LDS.
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define G1250_SCOPE_DEV 0x00080000

%macro G1250_GLOBAL_STORE_B16 4 ; vaddr, vdata, saddr, offset
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B32_DEV 4 ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B32_DEV 4 ; vdst, vaddr, saddr, offset
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 5 ; vdst, vaddr, vdata, saddr, offset
    dd (0xEE0D4000 | ((%4) & 0x7F))
    dd (0x00180000 | (((%3) & 0xFF) << 23) | ((%1) & 0xFF))
    dd ((((%5) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_INV_DEV 0
    dd 0xEE0AC07C
    dd 0x00080000
    dd 0x00000000
%endmacro

%define A_PANEL_BYTES (16 * 144)                      ; 2304 B
%define B_PANEL_BYTES (64 * 144)                      ; 9216 B
%define STAGE_BYTES   (A_PANEL_BYTES + B_PANEL_BYTES) ; 11520 B
%define LDS_BYTES     (3 * STAGE_BYTES)               ; 34560 B
%define ACC           56                              ; v56..v87 = 4x8 accumulators

%macro DESC 4 ; descriptor, shape, ptr, rows
    R4_S_MOV_B32       %1, R_IMM(1)
    R4_S_MOV_B32       (%1+2), %3
    R4_S_AND_B32       (%1+3), (%3+1), 51
    R4_S_OR_B32        (%1+3), (%1+3), 52
    R4_S_MOV_B32_LIT   %2, 0x07100000
    R4_S_MOV_B32_LIT   (%2+1), (128 << 16)
    R4_S_MOV_B32_LIT   (%2+2), ((%4) << 16)
    R4_S_MOV_B32_LIT   (%2+3), (128 << 16)
    R4_S_MOV_B32_LIT   (%2+4), (%4)
    R4_S_MOV_B32       (%2+5), 19
    R4_S_MOV_B32       (%2+6), R_IMM(0)
    R4_S_MOV_B32       (%2+7), R_IMM(0)
%endmacro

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

%macro DOT 1
    R4_V_ADD_NC_U32_E32 0, (56 + 2 * %1), 4
    %assign half 0
    %rep 2
        %assign row 0
        %rep 5
            R4_DS_LOAD_B128 (16 + 8 * row), 0, (row * 2304 + half * 64)
            R4_DS_LOAD_B128 (20 + 8 * row), 0, (row * 2304 + half * 64 + 16)
            %assign row row+1
        %endrep
        %assign col 0
        %rep 4
            R4_S_WAIT_DSCNT (2 * (4 - col - 1))
            %assign dest (ACC + 8 * col)
            G1250_V_WMMA_F32_16X16X64_FP8 dest, 16, (24 + 8 * col), dest
            %assign col col+1
        %endrep
        %assign half half+1
    %endrep
%endmacro

; D1 5-layer batched wrapper: 320 WGs x 32, LDS=34560 B, kernarg=640 B (5 x 128 B).
; w >= 320 -> s_endpgm; layer = w >> 6 (0..4); s[0:1] += layer * 128 (with carry);
; local_wg = w & 63 (0..63). All arithmetic, atomics, resets, and scaling verbatim.
    dd LDS_BYTES                                    ; +0x00: group_segment_fixed_size (LDS)
    dd 0                                            ; +0x04: private_segment_fixed_size
    dd 640                                          ; +0x08: kernarg_size
    dd 0                                            ; +0x0C: reserved
    dq 256                                          ; +0x10: kernel_code_entry_byte_offset
    times 20 db 0                                   ; +0x18..+0x2B: reserved
    dd ((((_code_end - _code_start) + 127) / 128) << 4) ; +0x2C: compute_pgm_rsrc3 (inst_pref_size)
    dd (0xE00F0000 | ((96 - 1) / 16))              ; +0x30: compute_pgm_rsrc1 (gfx1250 gran=16)
    dd (0x00000004 | 0x80)                          ; +0x34: compute_pgm_rsrc2
    dw 0x0408                                       ; +0x38: kernel_code_properties (kernarg+wave32)
    times 6 db 0                                    ; +0x3A..+0x3F: reserved
times (256 - 64) db 0
_code_start:
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = w (global tgid_x in 0..319)
    R4_S_MOV_B32_LIT     3, 320
    R4_S_CMP_LT_U32      2, 3
    R4_S_CBRANCH_SCC1    .d1_wg_ok
    R4_S_ENDPGM
.d1_wg_ok:
    R4_S_LSHR_B32        3, 2, R_IMM(6)             ; s3 = layer = w >> 6 (0..4)
    R4_S_LSHL_B32        3, 3, R_IMM(7)             ; s3 = layer * 128
    R4_S_ADD_CO_U32      0, 0, 3                    ; rebase s[0:1] += layer * 128 (carry)
    R4_S_ADD_CO_CI_U32   1, 1, R_IMM(0)
    R4_S_AND_B32         2, 2, R_IMM(63)            ; s2 = local_wg = w & 63 (0..63)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=C_out, s[6:7]=A, s[8:9]=B, s10=M, s11=N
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
    R4_S_SUB_CO_U32      27, 13, R_IMM(1)           ; s27 = split_k - 1 (preserved)
    R4_S_AND_B32         28, 2, 27                  ; s28 = k_slice (preserved)
    R4_S_LSHR_B32        16, 2, 26                  ; s16 = mn_wg
    R4_S_MOV_B32         50, 16                     ; s50 = mn_wg (preserved)

    ; wg_tiles_m = (M + 15) >> 4 (guard M==0 || N==0 || split_k==0 against infinite loop!)
    R4_S_CMP_EQ_U32      10, R_IMM(0)
    R4_S_CBRANCH_SCC1    .bad_dims
    R4_S_CMP_EQ_U32      11, R_IMM(0)
    R4_S_CBRANCH_SCC1    .bad_dims
    R4_S_CMP_EQ_U32      13, R_IMM(0)
    R4_S_CBRANCH_SCC0    .dims_ok
.bad_dims:
    R4_S_ENDPGM
.dims_ok:
    R4_S_ADD_CO_U32      14, 10, R_IMM(15)
    R4_S_LSHR_B32        14, 14, R_IMM(4)

    R4_S_CMP_EQ_U32      14, R_IMM(1)
    R4_S_CBRANCH_SCC0    .div_m
    R4_S_MOV_B32         15, 16
    R4_S_MOV_B32         16, R_IMM(0)
    R4_S_BRANCH          .div_done
.div_m:
    R4_S_MOV_B32         15, R_IMM(0)
.div_lp:
    R4_S_CMP_LT_U32      16, 14
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      16, 16, 14
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_LSHL_B32        17, 16, R_IMM(4)           ; s17 = m_base = tile_m * 16
    R4_S_LSHL_B32        18, 15, R_IMM(6)           ; s18 = n_base = wg_n * 64
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; lane row
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0             ; lane half

    ; Save slice_bytes = M * N * 4 in s53 (C_out in s[4:5] stays unshifted!)
    R4_S_MUL_I32         53, 10, 11
    R4_S_LSHL_B32        53, 53, R_IMM(2)

    R4_S_MOV_B32         19, 12                     ; FP8 row stride in bytes
    R4_S_LSHR_B32        23, 12, R_IMM(7)
    R4_S_LSHR_B32        23, 23, 26                 ; s23 = n_ktiles
    R4_S_MUL_I32         24, 28, 23
    R4_S_LSHL_B32        24, 24, R_IMM(7)           ; s24 = k_start_bytes

    ; Advance A and B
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
    R4_S_MOV_B32_LIT     57, A_PANEL_BYTES
    R4_S_MOV_B32_LIT     58, STAGE_BYTES
    R4_S_MOV_B32_LIT     59, (STAGE_BYTES + A_PANEL_BYTES)
    R4_S_MOV_B32_LIT     60, (2 * STAGE_BYTES)
    R4_S_MOV_B32_LIT     61, (2 * STAGE_BYTES + A_PANEL_BYTES)
    R4_S_MOV_B32_LIT     51, 0x01ffffff
    R4_S_MOV_B32_LIT     52, 0x80000000
    DESC 32, 40, 6, 16
    DESC 36, 64, 8, 64
    R4_S_SUB_CO_U32      22, 10, 17                 ; rows from m_base to M
    R4_S_CMP_GE_U32      22, R_IMM(16)
    R4_S_CBRANCH_SCC1    .full
    R4_S_LSHL_B32        42, 22, R_IMM(16)
    R4_S_MOV_B32         44, 22
.full:
    R4_S_SUB_CO_U32      22, 11, 18                 ; cols from n_base to N
    R4_S_CMP_GE_U32      22, R_IMM(64)
    R4_S_CBRANCH_SCC1    .b_full
    R4_S_LSHL_B32        66, 22, R_IMM(16)
    R4_S_MOV_B32         68, 22
.b_full:
    R4_S_MOV_B32_LIT     51, 128
    R4_S_MOV_B32_LIT     52, 144
    R4_V_LSHLREV_B32_E32 8, R_IMM(5), 2
    R4_V_MUL_LO_U32      4, R_VSRC(1), 52
    R4_V_ADD_NC_U32_E32  4, R_VSRC(4), 8

    PREFETCH 0
    %assign reg ACC
    %rep 32
        R4_V_MOV_B32_E32 reg, R_IMM(0)
        %assign reg reg+1
    %endrep

    R4_S_CMP_EQ_U32      23, R_IMM(1)
    R4_S_CBRANCH_SCC0    .multi
    G1250_S_WAIT_TENSORCNT 0
    DOT 0
    R4_S_BRANCH          .done
.multi:
    PREFETCH 1
    R4_S_SUB_CO_U32      23, 23, R_IMM(2)
.loop:
    R4_S_CMP_GE_U32      23, R_IMM(3)
    R4_S_CBRANCH_SCC0    .tail
    PREFETCH 2
    G1250_S_WAIT_TENSORCNT 4
    DOT 0
    PREFETCH 0
    G1250_S_WAIT_TENSORCNT 4
    DOT 1
    PREFETCH 1
    G1250_S_WAIT_TENSORCNT 4
    DOT 2
    R4_S_SUB_CO_U32      23, 23, R_IMM(3)
    R4_S_BRANCH          .loop
.tail:
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .last2
    PREFETCH 2
    G1250_S_WAIT_TENSORCNT 4
    DOT 0
    R4_S_CMP_EQ_U32      23, R_IMM(1)
    R4_S_CBRANCH_SCC1    .last3
    PREFETCH 0
    G1250_S_WAIT_TENSORCNT 4
    DOT 1
    G1250_S_WAIT_TENSORCNT 2
    DOT 2
    G1250_S_WAIT_TENSORCNT 0
    DOT 0
    R4_S_BRANCH          .done
.last3:
    G1250_S_WAIT_TENSORCNT 2
    DOT 1
    G1250_S_WAIT_TENSORCNT 0
    DOT 2
    R4_S_BRANCH          .done
.last2:
    G1250_S_WAIT_TENSORCNT 2
    DOT 0
    G1250_S_WAIT_TENSORCNT 0
    DOT 1

.done:
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2
    R4_V_ADD_NC_U32_E32  10, 17, 10                 ; v10 = first output row
    R4_V_ADD_NC_U32_E32  11, 18, 1                  ; v11 = first output col
    R4_V_MUL_LO_U32      13, R_VSRC(10), 11
    R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 11         ; v13 = first output elem idx
    R4_S_MOV_B32         37, S_EXEC_LO

    ; Compute column guard masks s[40..43] for non-64 N tails
    %assign col 0
    %rep 4
        R4_V_ADD_NC_U32_E32 12, R_IMM(16 * col), 11
        R4_V_CMP_GT_U32_E32 11, 12
        R4_S_MOV_B32        (40 + col), S_VCC_LO
        %assign col col+1
    %endrep

    ; Fast path: split_k == 1 -> scale & write directly to C_out
    R4_S_CMP_EQ_U32      13, R_IMM(1)
    R4_S_CBRANCH_SCC1    .scale_and_store

    ; --- Single-Pass Atomic Split-K Reduction (raw unscaled F32 partials) ---
    R4_S_LOAD_B128       72, 0, 64                  ; s[72:73]=sk_partials, s[74:75]=tile_done
    R4_S_WAIT_KMCNT      0

    ; 1. Store this K-slice's unscaled F32 partials with SCOPE_DEV
    R4_S_MUL_I32         76, 28, 53
    R4_S_ADD_CO_U32      78, 72, 76
    R4_S_ADD_CO_CI_U32   79, 73, R_IMM(0)

    R4_V_MOV_B32_E32     20, R_VSRC(10)
    R4_V_LSHLREV_B32_E32 21, R_IMM(2), 13
    R4_S_LSHL_B32        36, 11, R_IMM(2)
    R4_S_CMP_EQ_U32 10,R_IMM(8)
    R4_S_CBRANCH_SCC0 .generic_partial
    R4_S_AND_B32 76,11,R_IMM(63)
    R4_S_CBRANCH_SCC1 .generic_partial
    R4_S_MOV_B32_LIT S_EXEC_LO,0xffff
    G1250_GLOBAL_STORE_B32_DEV 21,56,78,0
    G1250_GLOBAL_STORE_B32_DEV 21,64,78,64
    G1250_GLOBAL_STORE_B32_DEV 21,72,78,128
    G1250_GLOBAL_STORE_B32_DEV 21,80,78,192
    R4_V_ADD_NC_U32_E32 21,36,21
    G1250_GLOBAL_STORE_B32_DEV 21,57,78,0
    G1250_GLOBAL_STORE_B32_DEV 21,65,78,64
    G1250_GLOBAL_STORE_B32_DEV 21,73,78,128
    G1250_GLOBAL_STORE_B32_DEV 21,81,78,192
    R4_V_ADD_NC_U32_E32 21,36,21
    G1250_GLOBAL_STORE_B32_DEV 21,58,78,0
    G1250_GLOBAL_STORE_B32_DEV 21,66,78,64
    G1250_GLOBAL_STORE_B32_DEV 21,74,78,128
    G1250_GLOBAL_STORE_B32_DEV 21,82,78,192
    R4_V_ADD_NC_U32_E32 21,36,21
    G1250_GLOBAL_STORE_B32_DEV 21,59,78,0
    G1250_GLOBAL_STORE_B32_DEV 21,67,78,64
    G1250_GLOBAL_STORE_B32_DEV 21,75,78,128
    G1250_GLOBAL_STORE_B32_DEV 21,83,78,192
    R4_V_ADD_NC_U32_E32 21,36,21
    G1250_GLOBAL_STORE_B32_DEV 21,60,78,0
    G1250_GLOBAL_STORE_B32_DEV 21,68,78,64
    G1250_GLOBAL_STORE_B32_DEV 21,76,78,128
    G1250_GLOBAL_STORE_B32_DEV 21,84,78,192
    R4_V_ADD_NC_U32_E32 21,36,21
    G1250_GLOBAL_STORE_B32_DEV 21,61,78,0
    G1250_GLOBAL_STORE_B32_DEV 21,69,78,64
    G1250_GLOBAL_STORE_B32_DEV 21,77,78,128
    G1250_GLOBAL_STORE_B32_DEV 21,85,78,192
    R4_V_ADD_NC_U32_E32 21,36,21
    G1250_GLOBAL_STORE_B32_DEV 21,62,78,0
    G1250_GLOBAL_STORE_B32_DEV 21,70,78,64
    G1250_GLOBAL_STORE_B32_DEV 21,78,78,128
    G1250_GLOBAL_STORE_B32_DEV 21,86,78,192
    R4_V_ADD_NC_U32_E32 21,36,21
    G1250_GLOBAL_STORE_B32_DEV 21,63,78,0
    G1250_GLOBAL_STORE_B32_DEV 21,71,78,64
    G1250_GLOBAL_STORE_B32_DEV 21,79,78,128
    G1250_GLOBAL_STORE_B32_DEV 21,87,78,192
    R4_S_MOV_B32 S_EXEC_LO,37
    R4_S_BRANCH .partial_drain
    .generic_partial:
    %assign i 0
    %rep 8
        R4_V_CMP_GT_U32_E32 10, 20
        R4_S_MOV_B32        44, S_VCC_LO
        %assign col 0
        %rep 4
            R4_S_AND_B32    S_EXEC_LO, 44, (40 + col)
            G1250_GLOBAL_STORE_B32_DEV 21, (ACC + 8 * col + i), 78, (64 * col)
            %assign col col+1
        %endrep
        R4_S_MOV_B32        S_EXEC_LO, 37
        %if i < 7
            R4_V_ADD_NC_U32_E32 20, R_IMM(1), 20
            R4_V_ADD_NC_U32_E32 21, 36, 21
        %endif
        %assign i i+1
    %endrep
.partial_drain:
    R4_S_WAIT_STORECNT   0

    ; 2. Lane 0 atomically increments tile_done[mn_wg] (+1, SCOPE_DEV)
    R4_S_LSHL_B32        76, 50, R_IMM(2)
    R4_V_MOV_B32_E32     6, 76
    R4_V_MOV_B32_E32     7, R_IMM(1)
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 8, 6, 7, 74, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 37
    R4_V_READFIRSTLANE_B32 76, 8

    R4_S_CMP_EQ_U32      76, 27
    R4_S_CBRANCH_SCC1    .last_slice
    R4_S_ENDPGM

.last_slice:
    ; 3. Self-reset tile_done[mn_wg] = 0
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_STORE_B32_DEV 6, 7, 74, 0
    R4_S_WAIT_STORECNT   0
    R4_S_MOV_B32         S_EXEC_LO, 37

    G1250_GLOBAL_INV_DEV
    R4_S_WAIT_LOADCNT    0

    ; For full M8 x N64 tiles, use 32 lanes x 4 rows x 4 adjacent columns.
    ; All split stores, the atomic, reset and invalidation above are unchanged.
    R4_S_CMP_LT_U32      10, R_IMM(9)
    R4_S_CBRANCH_SCC0    .generic_reduce
    R4_S_AND_B32         76, 11, R_IMM(63)
    R4_S_CBRANCH_SCC1    .generic_reduce
    R4_S_CMP_EQ_U32      13, R_IMM(4)
    R4_S_CBRANCH_SCC1    .m8_scales
    R4_S_CMP_EQ_U32      13, R_IMM(8)
    R4_S_CBRANCH_SCC0    .generic_reduce
.m8_scales:
    R4_S_LOAD_B32        55, 0, 40
    R4_S_LOAD_B128       56, 0, 48
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          54, 58, 59
    R4_S_CBRANCH_SCC0    .generic_reduce

%macro M8_LOAD4_DEV 3
    dd (0xEE05C000 | (%3))
    dd (G1250_SCOPE_DEV | (%1))
    dd (%2)
%endmacro
%macro M8_STORE 3
    dd ((%1) | 4)
    dd ((%3) << 23)
    dd (%2)
%endmacro

    ; v1 and v2 still hold lane & 15 and lane >> 4, respectively.
    R4_V_ADD_NC_U32_E32 0,R_IMM(0),2
    R4_V_CMP_GT_U32_E32 10,0
    R4_S_MOV_B32 80,S_VCC_LO
    R4_V_ADD_NC_U32_E32 0,R_IMM(2),2
    R4_V_CMP_GT_U32_E32 10,0
    R4_S_MOV_B32 81,S_VCC_LO
    R4_V_ADD_NC_U32_E32 0,R_IMM(4),2
    R4_V_CMP_GT_U32_E32 10,0
    R4_S_MOV_B32 82,S_VCC_LO
    R4_V_ADD_NC_U32_E32 0,R_IMM(6),2
    R4_V_CMP_GT_U32_E32 10,0
    R4_S_MOV_B32 83,S_VCC_LO
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 1
    R4_V_ADD_NC_U32_E32  1, 18, 1
    R4_V_MUL_LO_U32      3, R_VSRC(2), 11
    R4_V_ADD_NC_U32_E32  3, R_VSRC(1), 3
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 3
    R4_S_LSHL_B32        76, 11, R_IMM(3)
    R4_V_ADD_NC_U32_E32  9, 76, 8
    R4_V_ADD_NC_U32_E32  10, 76, 9
    R4_V_ADD_NC_U32_E32  11, 76, 10
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 1
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 2
    R4_GLOBAL_LOAD_B128  4, 1, 56, 0
    R4_S_MOV_B32 S_EXEC_LO,80
    R4_GLOBAL_LOAD_B32   12, 2, 58, 0
    R4_S_MOV_B32 S_EXEC_LO,81
    R4_GLOBAL_LOAD_B32   13, 2, 58, 8
    R4_S_MOV_B32 S_EXEC_LO,82
    R4_GLOBAL_LOAD_B32   14, 2, 58, 16
    R4_S_MOV_B32 S_EXEC_LO,83
    R4_GLOBAL_LOAD_B32   15, 2, 58, 24
    R4_S_MOV_B32 S_EXEC_LO,37
    R4_S_MOV_B32         78, 72
    R4_S_MOV_B32         79, 73
    R4_S_MOV_B32         77, R_IMM(0)
.m8_group:
    ; v32..95 receive four partitions. The prior group remains in v16..31.
    %assign part 0
    %rep 4
        %assign row 0
        %rep 4
    R4_S_MOV_B32 S_EXEC_LO,(80+row)
            M8_LOAD4_DEV (32 + 16*part + 4*row), (8+row), 78
            %assign row row+1
        %endrep
        R4_S_ADD_CO_U32      78, 78, 53
        R4_S_ADD_CO_CI_U32   79, 79, R_IMM(0)
        %assign part part+1
    %endrep
    R4_S_MOV_B32 S_EXEC_LO,37
    R4_S_WAIT_LOADCNT    0
    R4_S_CMP_EQ_U32      77, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m8_next4
    %assign j 0
    %rep 16
        R4_V_MOV_B32_E32 (16+j), R_VSRC(32+j)
        %assign j j+1
    %endrep
    R4_S_BRANCH          .m8_fold
.m8_next4:
    %assign j 0
    %rep 16
        %if (j & 1)==0
            dd 0xcc294000 | (16+j), 0x1a000000 | (256+(16+j)) | ((256+(32+j))<<9)
        %endif
        %assign j j+1
    %endrep
.m8_fold:
    %assign part 1
    %rep 3
        %assign j 0
        %rep 16
            %if (j & 1)==0
            dd 0xcc294000 | (16+j), 0x1a000000 | (256+(16+j)) | ((256+(32+16*part+j))<<9)
        %endif
            %assign j j+1
        %endrep
        %assign part part+1
    %endrep
    R4_S_ADD_CO_U32      77, 77, R_IMM(4)
    R4_S_CMP_LT_U32      77, 13
    R4_S_CBRANCH_SCC1    .m8_group

    ; Match the original FP32 operand order: sum * (scale_B * scale_A).
    %assign j 0
    %rep 16
        R4_V_MUL_F32_E32 (32+j), R_VSRC(4+(j & 3)), (12+(j/4))
        %assign j j+1
    %endrep
    %assign j 0
    %rep 16
        %if (j & 1)==0
            dd 0xcc284000 | (16+j), 0x1a000000 | (256+(16+j)) | ((256+(32+j))<<9)
        %endif
        %assign j j+1
    %endrep
    R4_S_AND_B32         55, 55, R_IMM(1)
    R4_S_CBRANCH_SCC1    .m8_bf16
    %assign row 0
    %rep 4
    R4_S_MOV_B32 S_EXEC_LO,(80+row)
        M8_STORE 0xEE074000, (8+row), (16+4*row)
        %assign row row+1
    %endrep
    R4_S_MOV_B32 S_EXEC_LO,37
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.m8_bf16:
    ; Integer RNE exactly as in STORE_TILE. Keep the high half in place for odd columns.
    R4_S_MOV_B32_LIT     39, 0x00007fff
    R4_S_MOV_B32_LIT 38,0x07060302
    R4_V_BFE_U32 32, R_VSRC(16),R_IMM(16),R_IMM(1)
    R4_V_BFE_U32 33, R_VSRC(17),R_IMM(16),R_IMM(1)
    R4_V_BFE_U32 34, R_VSRC(18),R_IMM(16),R_IMM(1)
    R4_V_BFE_U32 35, R_VSRC(19),R_IMM(16),R_IMM(1)
    R4_V_BFE_U32 36, R_VSRC(20),R_IMM(16),R_IMM(1)
    R4_V_BFE_U32 37, R_VSRC(21),R_IMM(16),R_IMM(1)
    R4_V_BFE_U32 38, R_VSRC(22),R_IMM(16),R_IMM(1)
    R4_V_BFE_U32 39, R_VSRC(23),R_IMM(16),R_IMM(1)
    R4_V_BFE_U32 40, R_VSRC(24),R_IMM(16),R_IMM(1)
    R4_V_BFE_U32 41, R_VSRC(25),R_IMM(16),R_IMM(1)
    R4_V_BFE_U32 42, R_VSRC(26),R_IMM(16),R_IMM(1)
    R4_V_BFE_U32 43, R_VSRC(27),R_IMM(16),R_IMM(1)
    R4_V_BFE_U32 44, R_VSRC(28),R_IMM(16),R_IMM(1)
    R4_V_BFE_U32 45, R_VSRC(29),R_IMM(16),R_IMM(1)
    R4_V_BFE_U32 46, R_VSRC(30),R_IMM(16),R_IMM(1)
    R4_V_BFE_U32 47, R_VSRC(31),R_IMM(16),R_IMM(1)
    dd 0xd6550030, 0x9e4110
    dd 0xd6550031, 0x9e4311
    dd 0xd6550032, 0x9e4512
    dd 0xd6550033, 0x9e4713
    dd 0xd6550034, 0x9e4914
    dd 0xd6550035, 0x9e4b15
    dd 0xd6550036, 0x9e4d16
    dd 0xd6550037, 0x9e4f17
    dd 0xd6550038, 0x9e5118
    dd 0xd6550039, 0x9e5319
    dd 0xd655003a, 0x9e551a
    dd 0xd655003b, 0x9e571b
    dd 0xd655003c, 0x9e591c
    dd 0xd655003d, 0x9e5b1d
    dd 0xd655003e, 0x9e5d1e
    dd 0xd655003f, 0x9e5f1f
    R4_V_PERM_B32 64,R_VSRC(49),R_VSRC(48),38
    R4_V_PERM_B32 65,R_VSRC(51),R_VSRC(50),38
    R4_V_PERM_B32 66,R_VSRC(53),R_VSRC(52),38
    R4_V_PERM_B32 67,R_VSRC(55),R_VSRC(54),38
    R4_V_PERM_B32 68,R_VSRC(57),R_VSRC(56),38
    R4_V_PERM_B32 69,R_VSRC(59),R_VSRC(58),38
    R4_V_PERM_B32 70,R_VSRC(61),R_VSRC(60),38
    R4_V_PERM_B32 71,R_VSRC(63),R_VSRC(62),38
    %assign row 0
    %rep 4
    R4_S_MOV_B32 S_EXEC_LO,37
        R4_V_LSHRREV_B32_E32 (8+row), R_IMM(1), (8+row)
    R4_S_MOV_B32 S_EXEC_LO,(80+row)
        M8_STORE 0xEE06C000, (8+row), (64+2*row)
        %assign row row+1
    %endrep
    R4_S_MOV_B32 S_EXEC_LO,37
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.generic_reduce:

    ; 4. Batched deterministic 0..(split_k-1) unscaled reduction (1 wait/slice, fixed order!)
    ; Slice 0 loads directly into ACC (v56..v87); slices 1..split_k-1 burst-load into v24..v55!
    R4_S_MOV_B32         77, R_IMM(0)
.red_sl_lp:
    R4_S_CMP_LT_U32      77, 13
    R4_S_CBRANCH_SCC0    .scale_and_store

    R4_S_MUL_I32         76, 77, 53
    R4_S_ADD_CO_U32      78, 72, 76
    R4_S_ADD_CO_CI_U32   79, 73, R_IMM(0)

    R4_S_CMP_EQ_U32      77, R_IMM(0)
    R4_S_CBRANCH_SCC0    .red_sl_add

    ; Slice 0: issue all 32 loads directly into ACC (v56..v87), then 1 wait!
    R4_V_MOV_B32_E32     20, R_VSRC(10)
    R4_V_LSHLREV_B32_E32 21, R_IMM(2), 13
    %assign i 0
    %rep 8
        R4_V_CMP_GT_U32_E32 10, 20
        R4_S_MOV_B32        44, S_VCC_LO
        %assign col 0
        %rep 4
            R4_S_AND_B32    S_EXEC_LO, 44, (40 + col)
            G1250_GLOBAL_LOAD_B32_DEV (ACC + 8 * col + i), 21, 78, (64 * col)
            %assign col col+1
        %endrep
        R4_S_MOV_B32        S_EXEC_LO, 37
        %if i < 7
            R4_V_ADD_NC_U32_E32 20, R_IMM(1), 20
            R4_V_ADD_NC_U32_E32 21, 36, 21
        %endif
        %assign i i+1
    %endrep
    R4_S_WAIT_LOADCNT    0
    R4_S_BRANCH          .red_sl_next

.red_sl_add:
    ; Slices 1..split_k-1: issue all 32 loads into v[24..55], 1 wait, then 32 F32 adds!
    R4_V_MOV_B32_E32     20, R_VSRC(10)
    R4_V_LSHLREV_B32_E32 21, R_IMM(2), 13
    %assign i 0
    %rep 8
        R4_V_CMP_GT_U32_E32 10, 20
        R4_S_MOV_B32        44, S_VCC_LO
        %assign col 0
        %rep 4
            R4_S_AND_B32    S_EXEC_LO, 44, (40 + col)
            G1250_GLOBAL_LOAD_B32_DEV (24 + 8 * col + i), 21, 78, (64 * col)
            %assign col col+1
        %endrep
        R4_S_MOV_B32        S_EXEC_LO, 37
        %if i < 7
            R4_V_ADD_NC_U32_E32 20, R_IMM(1), 20
            R4_V_ADD_NC_U32_E32 21, 36, 21
        %endif
        %assign i i+1
    %endrep
    R4_S_WAIT_LOADCNT    0

    R4_V_MOV_B32_E32     20, R_VSRC(10)
    %assign i 0
    %rep 8
        R4_V_CMP_GT_U32_E32 10, 20
        R4_S_MOV_B32        44, S_VCC_LO
        %assign col 0
        %rep 4
            R4_S_AND_B32    S_EXEC_LO, 44, (40 + col)
            %assign dst (ACC + 8 * col + i)
            %assign tmp (24 + 8 * col + i)
            R4_V_ADD_F32_E32 dst, R_VSRC(dst), tmp
            %assign col col+1
        %endrep
        R4_S_MOV_B32        S_EXEC_LO, 37
        %if i < 7
            R4_V_ADD_NC_U32_E32 20, R_IMM(1), 20
        %endif
        %assign i i+1
    %endrep

.red_sl_next:
    R4_S_ADD_CO_U32      77, 77, R_IMM(1)
    R4_S_BRANCH          .red_sl_lp

.scale_and_store:
    R4_S_LOAD_B32        55, 0, 40                  ; flags
    R4_S_LOAD_B128       56, 0, 48                  ; s[56:57]=scale_B, s[58:59]=scale_A
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          54, 58, 59

    ; Load scale_B[n_base + lane_row + 16*col] into v[16..19]
    %assign col 0
    %rep 4
        R4_V_ADD_NC_U32_E32 12, R_IMM(16 * col), 11
        R4_V_LSHLREV_B32_E32 14, R_IMM(2), 12
        R4_S_MOV_B32        S_EXEC_LO, (40 + col)
        R4_GLOBAL_LOAD_B32  (16 + col), 14, 56, 0
        R4_S_MOV_B32        S_EXEC_LO, 37
        %assign col col+1
    %endrep
    R4_S_CMP_EQ_U32      54, R_IMM(0)
    R4_S_CBRANCH_SCC1    .b_only

    ; Load scale_A[row0 + 0..7] into v[24..31]
    %assign i 0
    %rep 8
        R4_V_ADD_NC_U32_E32 12, R_IMM(i), 10
        R4_V_LSHLREV_B32_E32 14, R_IMM(2), 12
        R4_V_CMP_GT_U32_E32 10, 12
        R4_S_MOV_B32        S_EXEC_LO, S_VCC_LO
        R4_GLOBAL_LOAD_B32  (24 + i), 14, 58, 0
        R4_S_MOV_B32        S_EXEC_LO, 37
        %assign i i+1
    %endrep

%macro SCALE_TILE 1
    R4_S_WAIT_LOADCNT 0
    %assign i 0
    %rep 8
        %assign col 0
        %rep 4
            %assign dst (ACC + 8 * col + i)
            %if %1
                R4_V_MUL_F32_E32 (20 + col), R_VSRC(16 + col), (24 + i)
                R4_V_MUL_F32_E32 dst, R_VSRC(dst), (20 + col)
            %else
                R4_V_MUL_F32_E32 dst, R_VSRC(dst), (16 + col)
            %endif
            %assign col col+1
        %endrep
        %assign i i+1
    %endrep
%endmacro

    SCALE_TILE 1
    R4_S_AND_B32         55, 55, R_IMM(1)
    R4_S_CBRANCH_SCC1    .store_bf16
    R4_S_BRANCH          .store_f32
.b_only:
    SCALE_TILE 0

%macro STORE_TILE 1
    R4_V_LSHLREV_B32_E32 13, R_IMM(%1), 13
    R4_S_LSHL_B32        36, 11, R_IMM(%1)
    %assign i 0
    %rep 8
        R4_V_CMP_GT_U32_E32 10, 10
        R4_S_MOV_B32        44, S_VCC_LO
        %assign col 0
        %rep 4
            %assign dst (ACC + 8 * col + i)
            R4_S_AND_B32    S_EXEC_LO, 44, (40 + col)
            %if %1 == 1
                R4_V_LSHRREV_B32_E32 14, R_IMM(16), dst
                R4_V_AND_B32_E32     14, R_IMM(1), 14
                R4_V_ADD_NC_U32_E32  15, 39, dst
                R4_V_ADD_NC_U32_E32  15, R_VSRC(14), 15
                R4_V_LSHRREV_B32_E32 15, R_IMM(16), 15
                G1250_GLOBAL_STORE_B16 13, 15, 4, (32 * col)
            %else
                R4_GLOBAL_STORE_B32 13, dst, 4, (64 * col)
            %endif
            %assign col col+1
        %endrep
        R4_S_MOV_B32        S_EXEC_LO, 37
        %if i < 7
            R4_V_ADD_NC_U32_E32 10, R_IMM(1), 10
            R4_V_ADD_NC_U32_E32 13, 36, 13
        %endif
        %assign i i+1
    %endrep
    R4_S_WAIT_STORECNT 0
    R4_S_ENDPGM
%endmacro

.store_f32:
    STORE_TILE 2
.store_bf16:
    R4_S_MOV_B32_LIT     39, 0x00007FFF
    STORE_TILE 1
_code_end:
