; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ck77_epi_fast.asm (Arm 1 — 100% BIT-EXACT vs gem9_fast.bin b7263232d3)
; Single-Pass Self-Reducing Atomic Split-K Small-M FP8 GEMM (gfx1250)
; One Wave32 owns a 16 x 64 tile, with three wave-private 11.25 KiB LDS stages
; (34,560 B LDS, 96 VGPRs, unchanged 80B Ck77KA ABI).
;
; Identical K-loop and exact sequential 0..(split_k-1) FP32 reduction + scaling
; + integer RNE BF16 rounding as gem9_fast.bin (100% bit-exact C_out AND
; sk_partials AND tile_done=0), while eliminating 4 of the 5 serialized
; SCOPE_DEV L2 round-trips in the Split-K epilogue:
;   1. LDS-transpose own slice (8x64 F32 = 2 KiB in free wave-private LDS)
;      and emit ceil(M/2) coalesced 32-lane global_store_b128_dev (4 stores
;      for M=8, 2 for M=4) instead of 32 half-wave global_store_b32_dev.
;   2. Hoist flags/scale_B/scale_A kernarg s_loads to .done (overlapped with
;      LDS transpose — zero kmcnt stall inside .last_slice).
;   3. Issue tile_done[mn_wg] = 0 store NON-BLOCKING (overlapped with peer
;      loads, reduction, scaling, and C_out stores; drained once at final
;      s_wait_storecnt 0 before s_endpgm). Uses v0=mn_wg*4 and v2=(lane>>4)*4
;      (== 0 on Lane 0, never overwritten afterward -> zero WAR hazard).
;   4. Drop redundant G1250_GLOBAL_INV_DEV + s_wait_loadcnt 0: all partial
;      stores and loads already use scope:SCOPE_DEV, which bypasses CU L0/L1
;      and reads directly from device-coherent L2 (verified against ROCm 10.3
;      clang -mcpu=gfx1250 memory model codegen).
;   5. Skip reloading the winning wave's own slice (s == k_slice) from L2:
;      read it directly from wave-private LDS[0..2047] via 4x ds_load_b128
;      overlapped with peer M8_LOAD4_DEV loads (-25% L2 loads for sk=4,
;      -12.5% for sk=8) while preserving exact s=0..sk-1 FP32 addition order.
;   6. Short-circuit empty rows (M < 8) via s_cbranch_execz in partial stores,
;      scale_A loads, peer M8_LOAD4_DEV loads, and C_out stores.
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

%macro M8_LOAD4_DEV 3 ; vdst, vaddr, saddr
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((%2) & 0xFF)
%endmacro

%macro M8_STORE4_DEV 3 ; vaddr, vdata, saddr
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((%1) & 0xFF)
%endmacro

%macro M8_STORE 3 ; op_base, vaddr, vdata (saddr = s[4:5] = C_out)
    dd ((%1) | 4)
    dd (((%3) & 0xFF) << 23)
    dd ((%2) & 0xFF)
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

GFX1250_KERNEL_DESC 256, 80, LDS_BYTES, 96, 0, 0x80
times (256 - 64) db 0
    R4_S_MOV_B32         2, S_TTMP9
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

    ; wg_tiles_m = (M + 15) >> 4 (guard M==0 || N==0 || split_k==0)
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
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane & 15
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0             ; v2 = lane >> 4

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

; ============================================================================
; Epilogue — Low-Barrier Self-Reducing Split-K (100% Bit-Exact)
; ============================================================================
.done:
    R4_S_MOV_B32         37, S_EXEC_LO

    ; split_k == 1 -> generic scale & direct C_out write
    R4_S_CMP_EQ_U32      13, R_IMM(1)
    R4_S_CBRANCH_SCC1    .generic_entry

    ; Hoist ALL epilogue kernarg loads right here (overlapped with LDS transpose!)
    R4_S_LOAD_B32        55, 0, 40                  ; s55 = flags
    R4_S_LOAD_B128       56, 0, 48                  ; s[56:57]=scale_B, s[58:59]=scale_A
    R4_S_LOAD_B128       72, 0, 64                  ; s[72:73]=sk_partials, s[74:75]=tile_done

    ; Fast path eligibility: M <= 8 && (N & 63) == 0 && (split_k == 4 || split_k == 8)
    R4_S_CMP_LT_U32      10, R_IMM(9)
    R4_S_CBRANCH_SCC0    .generic_wait_km
    R4_S_AND_B32         76, 11, R_IMM(63)
    R4_S_CBRANCH_SCC1    .generic_wait_km
    R4_S_CMP_EQ_U32      13, R_IMM(4)
    R4_S_CBRANCH_SCC1    .fast_sk_ok
    R4_S_CMP_EQ_U32      13, R_IMM(8)
    R4_S_CBRANCH_SCC0    .generic_wait_km

.fast_sk_ok:
    ; Transpose our own 8x64 F32 slice into wave-private LDS[0..2047] (row-major, 256B/row).
    ; ACC (v56..v87) and v1/v2 remain intact in case scale_A == NULL triggers fallback!
    R4_V_LSHLREV_B32_E32 0, R_IMM(2), 1             ; v0 = (lane & 15) * 4
    R4_S_MOV_B32_LIT     S_EXEC_LO, 0x0000ffff      ; lanes 0..15 hold rows 0..7
    %assign _r 0
    %rep 8
        %assign _c 0
        %rep 4
            R4_DS_STORE_B32 0, (ACC + 8 * _c + _r), (_r * 256 + _c * 64)
            %assign _c _c + 1
        %endrep
        %assign _r _r + 1
    %endrep
    R4_S_MOV_B32         S_EXEC_LO, 37

    ; Wait for kernargs (hidden behind LDS stores) and verify scale_A != NULL
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          54, 58, 59
    R4_S_CBRANCH_SCC0    .generic_sk_loaded

    ; v3 = LDS read byte addr = (lane >> 4)*256 + (lane & 15)*16 (PRESERVED for .m8_group!)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1
    R4_V_LSHLREV_B32_E32 0, R_IMM(8), 2
    R4_V_OR_B32_E32      3, R_VSRC(0), 3

    ; Row masks s80..s83 for rows (0+v2, 2+v2, 4+v2, 6+v2) < M
    R4_V_ADD_NC_U32_E32  0, R_IMM(0), 2
    R4_V_CMP_GT_U32_E32  10, 0
    R4_S_MOV_B32         80, S_VCC_LO
    R4_V_ADD_NC_U32_E32  0, R_IMM(2), 2
    R4_V_CMP_GT_U32_E32  10, 0
    R4_S_MOV_B32         81, S_VCC_LO
    R4_V_ADD_NC_U32_E32  0, R_IMM(4), 2
    R4_V_CMP_GT_U32_E32  10, 0
    R4_S_MOV_B32         82, S_VCC_LO
    R4_V_ADD_NC_U32_E32  0, R_IMM(6), 2
    R4_V_CMP_GT_U32_E32  10, 0
    R4_S_MOV_B32         83, S_VCC_LO

    ; Load transposed own slice into v16..v31 (32-lane M8 layout)
    R4_S_WAIT_DSCNT      0
    R4_DS_LOAD_B128      16, 3, 0
    R4_DS_LOAD_B128      20, 3, 512
    R4_DS_LOAD_B128      24, 3, 1024
    R4_DS_LOAD_B128      28, 3, 1536

    ; Overlap global address calculations with the 4 ds_load_b128 ops
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 1             ; 4 * (lane & 15)
    R4_V_ADD_NC_U32_E32  1, 18, 1                   ; col = n_base + 4*(lane & 15)
    R4_V_MUL_LO_U32      8, R_VSRC(2), 11           ; (lane >> 4) * N
    R4_V_ADD_NC_U32_E32  8, R_VSRC(1), 8            ; elem = (lane >> 4)*N + col
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 8             ; v8 = row (0+v2) byte offset
    R4_S_LSHL_B32        76, 11, R_IMM(3)           ; s76 = 2 * N * 4
    R4_V_ADD_NC_U32_E32  9, 76, 8                   ; v9 = row (2+v2) byte offset
    R4_V_ADD_NC_U32_E32  10, 76, 9                  ; v10 = row (4+v2) byte offset
    R4_V_ADD_NC_U32_E32  11, 76, 10                 ; v11 = row (6+v2) byte offset
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 1             ; v1 = scale_B byte off = col * 4
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 2             ; v2 = scale_A byte off = (lane>>4)*4 (== 0 on lane 0!)

    ; s[78:79] = sk_partials + k_slice * slice_bytes
    R4_S_MUL_I32         76, 28, 53
    R4_S_ADD_CO_U32      78, 72, 76
    R4_S_ADD_CO_CI_U32   79, 73, R_IMM(0)

    ; v0 = mn_wg * 4 (PRESERVED for non-blocking tile_done=0 store!), v7 = 1
    R4_S_LSHL_B32        76, 50, R_IMM(2)
    R4_V_MOV_B32_E32     0, 76
    R4_V_MOV_B32_E32     7, R_IMM(1)

    R4_S_WAIT_DSCNT      0

    ; 1. Coalesced 32-lane global_store_b128_dev partial writes (4 stores for M=8, 2 for M=4)
    R4_S_MOV_B32         S_EXEC_LO, 80
    M8_STORE4_DEV        8, 16, 78
    R4_S_MOV_B32         S_EXEC_LO, 81
    R4_S_CBRANCH_EXECZ   .fast_st_done
    M8_STORE4_DEV        9, 20, 78
    R4_S_MOV_B32         S_EXEC_LO, 82
    R4_S_CBRANCH_EXECZ   .fast_st_done
    M8_STORE4_DEV        10, 24, 78
    R4_S_MOV_B32         S_EXEC_LO, 83
    R4_S_CBRANCH_EXECZ   .fast_st_done
    M8_STORE4_DEV        11, 28, 78
.fast_st_done:
    R4_S_MOV_B32         S_EXEC_LO, 37
    R4_S_WAIT_STORECNT   0

    ; 2. Lane 0 atomic_add_u32_rtn(+1, SCOPE_DEV) on tile_done[mn_wg] -> old count in v4
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 4, 0, 7, 74, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 37
    R4_V_READFIRSTLANE_B32 76, 4

    R4_S_CMP_EQ_U32      76, 27
    R4_S_CBRANCH_SCC1    .fast_last_slice
    R4_S_ENDPGM

.fast_last_slice:
    ; 3. Non-blocking self-reset tile_done[mn_wg] = 0 (SCOPE_DEV):
    ;    v0 = mn_wg*4, v2 = 0 on Lane 0 (neither written again -> zero WAR hazard).
    ;    Overlapped with peer loads + reduction + C_out; drained before s_endpgm!
    ;    NO G1250_GLOBAL_INV_DEV (all peer partial loads use SCOPE_DEV -> bypasses L0/L1).
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_STORE_B32_DEV 0, 2, 74, 0
    R4_S_MOV_B32         S_EXEC_LO, 37

    ; 4. Issue scale_B (v4..v7) and active scale_A (v12..v15) loads overlapped with Group 0!
    R4_GLOBAL_LOAD_B128  4, 1, 56, 0
    R4_S_MOV_B32         S_EXEC_LO, 80
    R4_GLOBAL_LOAD_B32   12, 2, 58, 0
    R4_S_MOV_B32         S_EXEC_LO, 81
    R4_S_CBRANCH_EXECZ   .fast_sca_done
    R4_GLOBAL_LOAD_B32   13, 2, 58, 8
    R4_S_MOV_B32         S_EXEC_LO, 82
    R4_S_CBRANCH_EXECZ   .fast_sca_done
    R4_GLOBAL_LOAD_B32   14, 2, 58, 16
    R4_S_MOV_B32         S_EXEC_LO, 83
    R4_S_CBRANCH_EXECZ   .fast_sca_done
    R4_GLOBAL_LOAD_B32   15, 2, 58, 24
.fast_sca_done:
    R4_S_MOV_B32         S_EXEC_LO, 37

    ; 5. Reduction over groups of 4 slices (1 group for sk=4, 2 groups for sk=8).
    ;    Own slice (s77 + part == k_slice) reads wave-private LDS[0..2047] (ZERO L2 read!).
    R4_S_MOV_B32         78, 72
    R4_S_MOV_B32         79, 73
    R4_S_MOV_B32         77, R_IMM(0)
.m8_group:
    %assign part 0
    %rep 4
        %if part == 0
            R4_S_CMP_EQ_U32  77, 28
        %else
            R4_S_ADD_CO_U32  76, 77, R_IMM(part)
            R4_S_CMP_EQ_U32  76, 28
        %endif
        R4_S_CBRANCH_SCC1    .m8_self_ %+ part
        R4_S_MOV_B32         S_EXEC_LO, 80
        M8_LOAD4_DEV         (32 + 16*part + 0), 8, 78
        R4_S_MOV_B32         S_EXEC_LO, 81
        R4_S_CBRANCH_EXECZ   .m8_ld_done_ %+ part
        M8_LOAD4_DEV         (32 + 16*part + 4), 9, 78
        R4_S_MOV_B32         S_EXEC_LO, 82
        R4_S_CBRANCH_EXECZ   .m8_ld_done_ %+ part
        M8_LOAD4_DEV         (32 + 16*part + 8), 10, 78
        R4_S_MOV_B32         S_EXEC_LO, 83
        R4_S_CBRANCH_EXECZ   .m8_ld_done_ %+ part
        M8_LOAD4_DEV         (32 + 16*part + 12), 11, 78
        R4_S_BRANCH          .m8_ld_done_ %+ part
.m8_self_ %+ part:
        R4_S_MOV_B32         S_EXEC_LO, 37
        R4_DS_LOAD_B128      (32 + 16*part + 0),  3, 0
        R4_DS_LOAD_B128      (32 + 16*part + 4),  3, 512
        R4_DS_LOAD_B128      (32 + 16*part + 8),  3, 1024
        R4_DS_LOAD_B128      (32 + 16*part + 12), 3, 1536
.m8_ld_done_ %+ part:
        R4_S_ADD_CO_U32      78, 78, 53
        R4_S_ADD_CO_CI_U32   79, 79, R_IMM(0)
        %assign part part+1
    %endrep
    R4_S_MOV_B32         S_EXEC_LO, 37
    R4_S_WAIT_LOADCNT_DSCNT 0

    ; Exact sequential 0..sk-1 FP32 fold into v16..v31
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

    ; Exact FP32 scaling order: sum * (scale_B * scale_A)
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

    ; F32 C_out stores (skip empty rows when M < 8)
    R4_S_MOV_B32         S_EXEC_LO, 80
    M8_STORE             0xEE074000, 8, 16
    R4_S_MOV_B32         S_EXEC_LO, 81
    R4_S_CBRANCH_EXECZ   .m8_f32_done
    M8_STORE             0xEE074000, 9, 20
    R4_S_MOV_B32         S_EXEC_LO, 82
    R4_S_CBRANCH_EXECZ   .m8_f32_done
    M8_STORE             0xEE074000, 10, 24
    R4_S_MOV_B32         S_EXEC_LO, 83
    R4_S_CBRANCH_EXECZ   .m8_f32_done
    M8_STORE             0xEE074000, 11, 28
.m8_f32_done:
    R4_S_MOV_B32         S_EXEC_LO, 37
    R4_S_WAIT_STORECNT   0                          ; drains BOTH tile_done=0 AND C_out!
    R4_S_ENDPGM

.m8_bf16:
    ; Exact integer RNE BF16 conversion + packed b64 stores
    R4_S_MOV_B32_LIT     39, 0x00007fff
    R4_S_MOV_B32_LIT     38, 0x07060302
    %assign j 0
    %rep 16
        R4_V_BFE_U32     (32+j), R_VSRC(16+j), R_IMM(16), R_IMM(1)
        %assign j j+1
    %endrep
    %assign j 0
    %rep 16
        dd (0xd6550000 | (48+j)), ((39 << 18) | ((256+32+j) << 9) | (256+16+j))
        %assign j j+1
    %endrep
    %assign j 0
    %rep 8
        R4_V_PERM_B32    (64+j), R_VSRC(49+2*j), R_VSRC(48+2*j), 38
        %assign j j+1
    %endrep
    R4_V_LSHRREV_B32_E32 8,  R_IMM(1), 8
    R4_V_LSHRREV_B32_E32 9,  R_IMM(1), 9
    R4_V_LSHRREV_B32_E32 10, R_IMM(1), 10
    R4_V_LSHRREV_B32_E32 11, R_IMM(1), 11
    R4_S_MOV_B32         S_EXEC_LO, 80
    M8_STORE             0xEE06C000, 8, 64
    R4_S_MOV_B32         S_EXEC_LO, 81
    R4_S_CBRANCH_EXECZ   .m8_bf16_done
    M8_STORE             0xEE06C000, 9, 66
    R4_S_MOV_B32         S_EXEC_LO, 82
    R4_S_CBRANCH_EXECZ   .m8_bf16_done
    M8_STORE             0xEE06C000, 10, 68
    R4_S_MOV_B32         S_EXEC_LO, 83
    R4_S_CBRANCH_EXECZ   .m8_bf16_done
    M8_STORE             0xEE06C000, 11, 70
.m8_bf16_done:
    R4_S_MOV_B32         S_EXEC_LO, 37
    R4_S_WAIT_STORECNT   0                          ; drains BOTH tile_done=0 AND C_out!
    R4_S_ENDPGM

; ============================================================================
; Generic Fallback Path (M > 8, N%64 != 0, sk in {1,2,16}, or scale_A == NULL)
; ============================================================================
.generic_entry:
    ; split_k == 1 entry: compute generic addresses & jump straight to scale_and_store
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2
    R4_V_ADD_NC_U32_E32  10, 17, 10                 ; v10 = first output row
    R4_V_ADD_NC_U32_E32  11, 18, 1                  ; v11 = first output col
    R4_V_MUL_LO_U32      13, R_VSRC(10), 11
    R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 11         ; v13 = first output elem idx
    %assign col 0
    %rep 4
        R4_V_ADD_NC_U32_E32 12, R_IMM(16 * col), 11
        R4_V_CMP_GT_U32_E32 11, 12
        R4_S_MOV_B32        (40 + col), S_VCC_LO
        %assign col col+1
    %endrep
    R4_S_BRANCH          .scale_and_store

.generic_wait_km:
    R4_S_WAIT_KMCNT      0

.generic_sk_loaded:
    ; v1, v2, ACC (v56..v87), s[72:75], s55, s[56:59] are all valid here!
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2
    R4_V_ADD_NC_U32_E32  10, 17, 10                 ; v10 = first output row
    R4_V_ADD_NC_U32_E32  11, 18, 1                  ; v11 = first output col
    R4_V_MUL_LO_U32      13, R_VSRC(10), 11
    R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 11         ; v13 = first output elem idx
    %assign col 0
    %rep 4
        R4_V_ADD_NC_U32_E32 12, R_IMM(16 * col), 11
        R4_V_CMP_GT_U32_E32 11, 12
        R4_S_MOV_B32        (40 + col), S_VCC_LO
        %assign col col+1
    %endrep

    ; 1. Store this K-slice's unscaled F32 partials with SCOPE_DEV
    R4_S_MUL_I32         76, 28, 53
    R4_S_ADD_CO_U32      78, 72, 76
    R4_S_ADD_CO_CI_U32   79, 73, R_IMM(0)
    R4_V_MOV_B32_E32     20, R_VSRC(10)
    R4_V_LSHLREV_B32_E32 21, R_IMM(2), 13
    R4_S_LSHL_B32        36, 11, R_IMM(2)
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
    R4_S_WAIT_STORECNT   0

    ; 2. Lane 0 atomic_add_u32_rtn(+1, SCOPE_DEV) on tile_done[mn_wg]
    R4_S_LSHL_B32        76, 50, R_IMM(2)
    R4_V_MOV_B32_E32     6, 76
    R4_V_MOV_B32_E32     7, R_IMM(1)
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 8, 6, 7, 74, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 37
    R4_V_READFIRSTLANE_B32 76, 8

    R4_S_CMP_EQ_U32      76, 27
    R4_S_CBRANCH_SCC1    .generic_last_slice
    R4_S_ENDPGM

.generic_last_slice:
    ; 3. Non-blocking self-reset tile_done[mn_wg] = 0 (v6, v7 untouched below!)
    ;    NO middle wait_storecnt 0, NO redundant GLOBAL_INV_DEV!
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_STORE_B32_DEV 6, 7, 74, 0
    R4_S_MOV_B32         S_EXEC_LO, 37

    ; 4. Batched deterministic 0..(split_k-1) unscaled reduction
    R4_S_MOV_B32         77, R_IMM(0)
.red_sl_lp:
    R4_S_CMP_LT_U32      77, 13
    R4_S_CBRANCH_SCC0    .scale_and_store

    R4_S_MUL_I32         76, 77, 53
    R4_S_ADD_CO_U32      78, 72, 76
    R4_S_ADD_CO_CI_U32   79, 73, R_IMM(0)

    R4_S_CMP_EQ_U32      77, R_IMM(0)
    R4_S_CBRANCH_SCC0    .red_sl_add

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
