; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_reduce_splitk.asm - Fast Split-K F32 Reduction
;
; Sums `split_k` contiguous F32 partial buffers into `C_out`:
; C_out[i] = sum_{k=0..split_k-1} partials[k * total_elems + i]
;
; 1 WG = 64 threads (2 Wave32s), each thread processes 4 F32s via
; vectorized GLOBAL_LOAD_B128 (= 256 F32s/WG). 4x-unrolled slice loop keeps
; 4 GLOBAL_LOAD_B128s in flight to saturate HBM4 bandwidth, with a 1x tail
; loop for arbitrary split_k >= 1. Per-thread bounds check handles arbitrary
; total_elems divisible by 4 (including LM head 8 * 25256 = 202,048).
;
; Kernarg (32B):
; +0x00: u64 C_out (f32[total_elems])
; +0x08: u64 partials (f32[split_k, total_elems])
; +0x10: u32 total_elems (M * N, multiple of 4)
; +0x14: u32 split_k (>= 1, e.g. 2, 4, 8, 16)
; +0x18: u64 _pad
; Launch: block_x = 64, grid_x = ((total_elems + 255) / 256) * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=C_out, s[6:7]=partials, s8=total_elems, s9=split_k
    R4_S_WAIT_KMCNT      0

    ; elem_idx = (tgid * 64 + tid) * 4 = (tgid << 8) + (tid << 2)
    R4_S_LSHL_B32        10, 2, R_IMM(8)            ; s10 = tgid * 256
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0             ; v2 = tid * 4
    R4_V_ADD_NC_U32_E32  2, 10, 2                   ; v2 = elem_idx

    ; Per-thread bounds check: elem_idx < total_elems
    R4_V_CMP_GT_U32_E32  8, 2                       ; vcc = (total_elems > elem_idx)
    R4_S_AND_SAVEEXEC_B32 18, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    ; byte_off = elem_idx * 4
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 2             ; v1 = byte_off

    ; slice_bytes = total_elems * 4
    R4_S_LSHL_B32        10, 8, R_IMM(2)            ; s10 = slice_bytes
    R4_S_MOV_B32         11, 9                      ; s11 = rem = split_k

    ; Zero accumulators v[4:7]
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)

    ; 4x-unrolled loop (4 in-flight GLOBAL_LOAD_B128s per iteration)
.lp4:
    R4_S_CMP_GE_U32      11, R_IMM(4)
    R4_S_CBRANCH_SCC0    .lp1

    ; Compute pointers for slices +1, +2, +3
    R4_S_ADD_CO_U32      12, 6, 10
    R4_S_ADD_CO_CI_U32   13, 7, R_IMM(0)            ; s[12:13] = p + 1*slice_bytes
    R4_S_ADD_CO_U32      14, 12, 10
    R4_S_ADD_CO_CI_U32   15, 13, R_IMM(0)           ; s[14:15] = p + 2*slice_bytes
    R4_S_ADD_CO_U32      16, 14, 10
    R4_S_ADD_CO_CI_U32   17, 15, R_IMM(0)           ; s[16:17] = p + 3*slice_bytes

    R4_GLOBAL_LOAD_B128  8,  1, 6,  0               ; v[8:11] = slice +0
    R4_GLOBAL_LOAD_B128  12, 1, 12, 0               ; v[12:15] = slice +1
    R4_GLOBAL_LOAD_B128  16, 1, 14, 0               ; v[16:19] = slice +2
    R4_GLOBAL_LOAD_B128  20, 1, 16, 0               ; v[20:23] = slice +3

    ; Advance p = p + 4*slice_bytes while loads are in flight
    R4_S_ADD_CO_U32      6, 16, 10
    R4_S_ADD_CO_CI_U32   7, 17, R_IMM(0)
    R4_S_SUB_CO_U32      11, 11, R_IMM(4)

    R4_S_WAIT_LOADCNT    0

    ; Tree-reduce 4 slices and accumulate into v[4:7]
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  12
    R4_V_ADD_F32_E32     9,  R_VSRC(9),  13
    R4_V_ADD_F32_E32     10, R_VSRC(10), 14
    R4_V_ADD_F32_E32     11, R_VSRC(11), 15

    R4_V_ADD_F32_E32     16, R_VSRC(16), 20
    R4_V_ADD_F32_E32     17, R_VSRC(17), 21
    R4_V_ADD_F32_E32     18, R_VSRC(18), 22
    R4_V_ADD_F32_E32     19, R_VSRC(19), 23

    R4_V_ADD_F32_E32     8,  R_VSRC(8),  16
    R4_V_ADD_F32_E32     9,  R_VSRC(9),  17
    R4_V_ADD_F32_E32     10, R_VSRC(10), 18
    R4_V_ADD_F32_E32     11, R_VSRC(11), 19

    R4_V_ADD_F32_E32     4,  R_VSRC(4),  8
    R4_V_ADD_F32_E32     5,  R_VSRC(5),  9
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  10
    R4_V_ADD_F32_E32     7,  R_VSRC(7),  11

    R4_S_BRANCH          .lp4

    ; 1x tail loop for remaining slices (0..3)
.lp1:
    R4_S_CMP_EQ_U32      11, R_IMM(0)
    R4_S_CBRANCH_SCC1    .store

    R4_GLOBAL_LOAD_B128  8, 1, 6, 0
    R4_S_ADD_CO_U32      6, 6, 10
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_SUB_CO_U32      11, 11, R_IMM(1)

    R4_S_WAIT_LOADCNT    0

    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11

    R4_S_BRANCH          .lp1

.store:
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    R4_GLOBAL_STORE_B32  1, 6, 4, 8
    R4_GLOBAL_STORE_B32  1, 7, 4, 12

.done:
    R4_S_ENDPGM
