; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_gemm_bf16_m16_n64_ab_sk.asm
; Single-Pass Self-Reducing Atomic Split-K Small-M BF16 GEMM (gfx1250)
; One Wave32 owns a 16 x 64 tile, with three wave-private 11.25 KiB LDS stages
; (34,560 B LDS, 192 VGPRs for 4-in-flight bit-exact split-K reduction).
;
; Eliminates the separate k_cb_reduce_splitk dispatch and AQL barrier when
; split_k > 1:
; - Each K-slice stores F32 partials with scope:SCOPE_DEV, waits storecnt 0,
;   and Lane 0 executes global_atomic_add_u32_rtn(+1, SCOPE_DEV) on
;   tile_done[mn_wg].
; - Only the last K-slice (old == split_k - 1) resets tile_done[mn_wg] = 0,
;   runs CU-scope global_inv, reduces the remaining (split_k - 1) peer slices
;   from L2 into its live VGPR accumulators, and writes final F32 or RNE BF16
;   directly to C_out.
; - Self-resetting tile_done[] requires only one-time zeroing at init.
;
; Kernarg (64B):
; +0x00: u64 C_out (final F32 or BF16 output [M, N])
; +0x08: u64 A     (bf16[M, K])
; +0x10: u64 B     (bf16[N, K])
; +0x18: u32 M
; +0x1C: u32 N     (multiple of 64)
; +0x20: u32 K     (multiple of 64 * split_k, K / split_k >= 128)
; +0x24: u32 split_k (power of 2: 1, 2, 4, 8, 16)
; +0x28: u32 flags (bit0: 0=F32 out, 1=RNE BF16 out)
; +0x2C: u32 _pad
; +0x30: u64 sk_partials (f32[split_k, M, N], unused when split_k == 1)
; +0x38: u64 tile_done   (u32[ceil(M/16)*(N/64)], zeroed once at init)
;
; Launch: ceil(M / 16) * (N / 64) * split_k WGs of 32 threads, 34560 B LDS.
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define G1250_SCOPE_DEV 0x00080000

%macro G1250_GLOBAL_STORE_B16 4 ; vaddr, vdata, saddr, offset
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_DEV 4 ; vaddr, vdata, saddr, offset
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B128_DEV 4 ; vdst, vaddr, saddr, offset
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B32_DEV 4 ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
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
            G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
            R4_DS_LOAD_B128 (16 + 8 * row), 0, (row * 2304 + half * 64)
            R4_DS_LOAD_B128 (20 + 8 * row), 0, (row * 2304 + half * 64 + 16)
            %assign row row+1
        %endrep
        %assign col 0
        %rep 4
            R4_S_WAIT_DSCNT (2 * (4 - col - 1))
            %assign dest (ACC + 8 * col)
            G1250_V_WMMA_F32_16X16X32_BF16 dest, 16, (24 + 8 * col), dest
            %assign col col+1
        %endrep
        %assign half half+1
    %endrep
%endmacro

%macro LOAD_SLICE_B128 2 ; dst_vbase, slice_byte_off (0, 4096, 8192, 12288)
    %assign q 0
    %rep 8
        G1250_GLOBAL_LOAD_B128_DEV ((%1) + 4 * q), 21, 78, ((%2) + 512 * q)
        %assign q q+1
    %endrep
%endmacro

%macro ADD_SLICE_32 1 ; src_vbase
    %assign k 0
    %rep 32
        R4_V_ADD_F32_E32 (ACC + k), R_VSRC(ACC + k), ((%1) + k)
        %assign k k+1
    %endrep
%endmacro

GFX1250_KERNEL_DESC 256, 64, LDS_BYTES, 192, 0, 0x80
times (256 - 64) db 0
    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=C_out, s[6:7]=A, s[8:9]=B, s10=M, s11=N
    R4_S_LOAD_B128       12, 0, 32                  ; s12=K, s13=split_k, s14=flags, s15=_pad
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32         54, 14                     ; s54 = flags (preserved)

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
    R4_S_MOV_B32         55, 16                     ; s55 = mn_wg (preserved)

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
    R4_S_MOV_B32         15, 16                     ; wg_n = mn_wg
    R4_S_MOV_B32         16, R_IMM(0)               ; tile_m = 0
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
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; lane row (0..15)
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0             ; lane half (0..1)

    ; Save slice_bytes = M * N * 4 in s53 (C_out in s[4:5] stays unshifted!)
    R4_S_MUL_I32         53, 10, 11
    R4_S_LSHL_B32        53, 53, R_IMM(2)

    R4_S_LSHL_B32        19, 12, R_IMM(1)           ; s19 = K * 2 (row bytes)
    R4_S_LSHR_B32        23, 12, R_IMM(6)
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
    R4_V_ADD_NC_U32_E32  10, 17, 10                 ; v10 = m_base + lane_half * 8
    R4_V_ADD_NC_U32_E32  11, 18, 1                  ; v11 = n_base + lane_row
    R4_V_MUL_LO_U32      13, R_VSRC(10), 11
    R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 11         ; v13 = elem_idx

    ; Fast path: split_k == 1 -> direct store to C_out (zero atomic overhead)
    R4_S_CMP_EQ_U32      13, R_IMM(1)
    R4_S_CBRANCH_SCC1    .store_final

    ; --- Single-Pass Atomic Split-K Reduction (split_k > 1) ---
    R4_S_LOAD_B128       72, 0, 48                  ; s[72:73]=sk_partials, s[74:75]=tile_done
    R4_S_WAIT_KMCNT      0

    ; 1. Store this K-slice's F32 partials with SCOPE_DEV into private lane-contiguous
    ;    [mn_wg][slice][quad 0..7][lane 0..31][4 F32] layout (4096B/slice, 8x coalesced b128 stores!).
    ;    Reconstruct lane_id * 16 = (v2 << 8) + (v1 << 4) in v21.
    R4_V_LSHLREV_B32_E32 20, R_IMM(8), 2            ; v20 = lane_half * 256
    R4_V_LSHLREV_B32_E32 21, R_IMM(4), 1            ; v21 = lane_row * 16
    R4_V_ADD_NC_U32_E32  21, R_VSRC(20), 21         ; v21 = lane_id * 16 (0..496)

    R4_S_LSHL_B32        76, 55, 26                 ; s76 = mn_wg * split_k
    R4_S_LSHL_B32        76, 76, R_IMM(12)          ; s76 = mn_wg * split_k * 4096
    R4_S_ADD_CO_U32      72, 72, 76
    R4_S_ADD_CO_CI_U32   73, 73, R_IMM(0)           ; s[72:73] = &sk_partials[mn_wg][0]

    R4_S_LSHL_B32        76, 28, R_IMM(12)          ; k_slice * 4096
    R4_S_ADD_CO_U32      78, 72, 76
    R4_S_ADD_CO_CI_U32   79, 73, R_IMM(0)           ; s[78:79] = &sk_partials[mn_wg][k_slice]
    %assign q 0
    %rep 8
        G1250_GLOBAL_STORE_B128_DEV 21, (ACC + 4 * q), 78, (512 * q)
        %assign q q+1
    %endrep
    R4_S_WAIT_STORECNT   0

    ; 2. Lane 0 atomically increments tile_done[mn_wg] (+1, SCOPE_DEV)
    R4_S_LSHL_B32        76, 55, R_IMM(2)           ; s76 = mn_wg * 4
    R4_V_MOV_B32_E32     6, 76                      ; v6 = byte offset into tile_done
    R4_V_MOV_B32_E32     7, R_IMM(1)                ; v7 = 1
    R4_S_MOV_B32         38, S_EXEC_LO
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)        ; Lane 0 only
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 8, 6, 7, 74, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 38
    R4_V_READFIRSTLANE_B32 76, 8                    ; s76 = old count

    ; Only the last arriving slice (old == split_k - 1) reduces & writes C_out!
    R4_S_CMP_EQ_U32      76, 27
    R4_S_CBRANCH_SCC1    .last_slice
    R4_S_ENDPGM

.last_slice:
    ; 3. Self-reset tile_done[mn_wg] = 0 (race-free: all split_k slices done!)
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_S_MOV_B32         38, S_EXEC_LO
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_STORE_B32_DEV 6, 7, 74, 0
    R4_S_WAIT_STORECNT   0
    R4_S_MOV_B32         S_EXEC_LO, 38

    ; Agent-scope acquire invalidate so peer SCOPE_DEV partials are visible across all XCDs
    G1250_GLOBAL_INV_DEV
    R4_S_WAIT_LOADCNT    0

    ; 4. Batched deterministic 0..(split_k-1) reduction (P1 b128: 4 slices = 32 loads << 63 LOADCNT,
    ;    1 wait per 4 slices, EXACT fixed 0, 1, 2, ... F32 add order -> 100% bit-exact!)
    ;    Staging VGPRs: slice0/s+0 -> ACC (v56..v87) or v24..v55; s+1 -> v88..v119;
    ;                   s+2 -> v120..v151; s+3 -> v152..v183.
    R4_S_MOV_B32         77, R_IMM(0)               ; s77 = slice index s (0..split_k-1)
.red_sl_lp4:
    R4_S_ADD_CO_U32      76, 77, R_IMM(4)
    R4_S_CMP_GE_U32      13, 76                     ; split_k >= s + 4 ?
    R4_S_CBRANCH_SCC0    .red_sl_rem

    R4_S_LSHL_B32        76, 77, R_IMM(12)          ; s * 4096
    R4_S_ADD_CO_U32      78, 72, 76
    R4_S_ADD_CO_CI_U32   79, 73, R_IMM(0)           ; s[78:79] = &sk_partials[mn_wg][s]

    R4_S_CMP_EQ_U32      77, R_IMM(0)
    R4_S_CBRANCH_SCC0    .red_sl4_add

    ; First 4 slices (0..3): issue all 32 SCOPE_DEV b128 loads (<< 63 LOADCNT), 1 wait, add 1, 2, 3!
    LOAD_SLICE_B128      ACC, 0
    LOAD_SLICE_B128      88,  4096
    LOAD_SLICE_B128      120, 8192
    LOAD_SLICE_B128      152, 12288
    R4_S_WAIT_LOADCNT    0
    ADD_SLICE_32         88
    ADD_SLICE_32         120
    ADD_SLICE_32         152
    R4_S_ADD_CO_U32      77, 77, R_IMM(4)
    R4_S_BRANCH          .red_sl_lp4

.red_sl4_add:
    ; Subsequent 4-slice groups (4..7, 8..11, 12..15): 32 b128 loads, 1 wait, add s+0..s+3 in order!
    LOAD_SLICE_B128      24,  0
    LOAD_SLICE_B128      88,  4096
    LOAD_SLICE_B128      120, 8192
    LOAD_SLICE_B128      152, 12288
    R4_S_WAIT_LOADCNT    0
    ADD_SLICE_32         24
    ADD_SLICE_32         88
    ADD_SLICE_32         120
    ADD_SLICE_32         152
    R4_S_ADD_CO_U32      77, 77, R_IMM(4)
    R4_S_BRANCH          .red_sl_lp4

.red_sl_rem:
    ; Remainder (< 4 slices left): fast 2-in-flight path for split_k == 2, else 1-slice tail
    R4_S_CMP_LT_U32      77, 13
    R4_S_CBRANCH_SCC0    .store_final
    R4_S_CMP_EQ_U32      77, R_IMM(0)
    R4_S_CBRANCH_SCC0    .red_sl_tail
    R4_S_CMP_EQ_U32      13, R_IMM(2)
    R4_S_CBRANCH_SCC0    .red_sl_tail

    ; split_k == 2: load slices 0 and 1 in flight (16 b128 loads), 1 wait, add slice 1!
    R4_S_MOV_B32         78, 72
    R4_S_MOV_B32         79, 73
    LOAD_SLICE_B128      ACC, 0
    LOAD_SLICE_B128      88,  4096
    R4_S_WAIT_LOADCNT    0
    ADD_SLICE_32         88
    R4_S_BRANCH          .store_final

.red_sl_tail:
    R4_S_CMP_LT_U32      77, 13
    R4_S_CBRANCH_SCC0    .store_final
    R4_S_LSHL_B32        76, 77, R_IMM(12)
    R4_S_ADD_CO_U32      78, 72, 76
    R4_S_ADD_CO_CI_U32   79, 73, R_IMM(0)
    R4_S_CMP_EQ_U32      77, R_IMM(0)
    R4_S_CBRANCH_SCC0    .red_sl_tail_add
    LOAD_SLICE_B128      ACC, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_ADD_CO_U32      77, 77, R_IMM(1)
    R4_S_BRANCH          .red_sl_tail
.red_sl_tail_add:
    LOAD_SLICE_B128      24, 0
    R4_S_WAIT_LOADCNT    0
    ADD_SLICE_32         24
    R4_S_ADD_CO_U32      77, 77, R_IMM(1)
    R4_S_BRANCH          .red_sl_tail

.store_final:
    R4_S_AND_B32         54, 54, R_IMM(1)
    R4_S_CBRANCH_SCC1    .store_bf16

.store_f32:
    R4_V_LSHLREV_B32_E32 13, R_IMM(2), 13
    R4_S_LSHL_B32        36, 11, R_IMM(2)
    %assign i 0
    %rep 8
        R4_V_CMP_GT_U32_E32   10, 10
        R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
        %assign col 0
        %rep 4
            G1250_S_WAIT_ALU 0x1f9f  ; gfx1250 hazard: va_vdst(1)
            R4_GLOBAL_STORE_B32 13, (ACC + 8 * col + i), 4, (64 * col)
            %assign col col+1
        %endrep
        R4_S_MOV_B32          S_EXEC_LO, 38
        %if i < 7
            R4_V_ADD_NC_U32_E32 10, R_IMM(1), 10
            G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
            R4_V_ADD_NC_U32_E32 13, 36, 13
        %endif
        %assign i i+1
    %endrep
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.store_bf16:
    R4_V_LSHLREV_B32_E32 13, R_IMM(1), 13
    R4_S_LSHL_B32        36, 11, R_IMM(1)
    R4_S_MOV_B32_LIT     39, 0x00007FFF
    %assign i 0
    %rep 8
        R4_V_CMP_GT_U32_E32   10, 10
        R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
        %assign col 0
        %rep 4
            %assign dst (ACC + 8 * col + i)
            R4_V_LSHRREV_B32_E32 14, R_IMM(16), dst
            R4_V_AND_B32_E32     14, R_IMM(1), 14
            G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
            R4_V_ADD_NC_U32_E32  15, 39, dst
            R4_V_ADD_NC_U32_E32  15, R_VSRC(14), 15
            R4_V_LSHRREV_B32_E32 15, R_IMM(16), 15
            G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
            G1250_GLOBAL_STORE_B16 13, 15, 4, (32 * col)
            %assign col col+1
        %endrep
        R4_S_MOV_B32          S_EXEC_LO, 38
        %if i < 7
            R4_V_ADD_NC_U32_E32 10, R_IMM(1), 10
            G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
            R4_V_ADD_NC_U32_E32 13, 36, 13
        %endif
        %assign i i+1
    %endrep
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
