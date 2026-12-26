; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/dflash2/kernels/k_df_reduce_splitk_w8g.asm
; GFX1250 Small-Grid (8 WGs) Split-K F32 Reduction
;
; Shrinks grid from ceil(total_elems/256) WGs (64-256 WGs) -> 8 WGs!
; 1 WG = 512 threads (16 Wave32s), 4 F32s/thread (GLOBAL_LOAD_B128),
; 8 WGs = 16384 F32s/iter (64 KiB/iter). Grid-stride loop handles arbitrary
; total_elems divisible by 4. 4x-unrolled tree reduction matches k_reduce_splitk
; bit-for-bit!
;
; Kernarg (32B, exact same ABI as k_reduce_splitk.asm):
; +0x00: u64 C_out (f32[total_elems])
; +0x08: u64 partials (f32[split_k, total_elems])
; +0x10: u32 total_elems (M * N, multiple of 4)
; +0x14: u32 split_k (>= 1)
; +0x18: u64 _pad
; Launch: block_x = 512, grid_x = 8 * 512 = 4096 (8 WGs), lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0..7)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=C_out, s[6:7]=partials, s8=total_elems, s9=split_k
    R4_S_WAIT_KMCNT      0

    ; slice_bytes = total_elems * 4
    R4_S_LSHL_B32        10, 8, R_IMM(2)            ; s10 = slice_bytes
    R4_S_MOV_B32_LIT     22, 16384                  ; s22 = elem stride (8 WGs * 512 threads * 4 F32s)

    ; Initial WG base elem = tgid * 2048; thread elem_idx = tgid*2048 + tid*4
    R4_S_LSHL_B32        19, 2, R_IMM(11)           ; s19 = tgid * 2048
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0             ; v2 = tid * 4
    R4_V_ADD_NC_U32_E32  2, 19, 2                   ; v2 = elem_idx

.chunk_lp:
    ; Whole-WG exit when min elem_idx (s19) >= total_elems (s8)
    R4_S_CMP_LT_U32      19, 8
    R4_S_CBRANCH_SCC0    .all_done

    ; Per-lane bounds check: elem_idx < total_elems
    R4_V_CMP_GT_U32_E32  8, 2
    R4_S_AND_SAVEEXEC_B32 18, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .next_chunk

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 2             ; v1 = byte_off

    ; Copy partials base & split_k
    R4_S_MOV_B32         20, 6
    R4_S_MOV_B32         21, 7
    R4_S_MOV_B32         11, 9                      ; s11 = rem = split_k

    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)

.lp4:
    R4_S_CMP_GE_U32      11, R_IMM(4)
    R4_S_CBRANCH_SCC0    .lp1

    R4_S_ADD_CO_U32      12, 20, 10
    R4_S_ADD_CO_CI_U32   13, 21, R_IMM(0)
    R4_S_ADD_CO_U32      14, 12, 10
    R4_S_ADD_CO_CI_U32   15, 13, R_IMM(0)
    R4_S_ADD_CO_U32      16, 14, 10
    R4_S_ADD_CO_CI_U32   17, 15, R_IMM(0)

    R4_GLOBAL_LOAD_B128  8,  1, 20, 0
    R4_GLOBAL_LOAD_B128  12, 1, 12, 0
    R4_GLOBAL_LOAD_B128  16, 1, 14, 0
    R4_GLOBAL_LOAD_B128  20, 1, 16, 0

    R4_S_ADD_CO_U32      20, 16, 10
    R4_S_ADD_CO_CI_U32   21, 17, R_IMM(0)
    R4_S_SUB_CO_U32      11, 11, R_IMM(4)

    R4_S_WAIT_LOADCNT    0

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

.lp1:
    R4_S_CMP_EQ_U32      11, R_IMM(0)
    R4_S_CBRANCH_SCC1    .store

    R4_GLOBAL_LOAD_B128  8, 1, 20, 0
    R4_S_ADD_CO_U32      20, 20, 10
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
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

.next_chunk:
    R4_S_MOV_B32         S_EXEC_LO, 18
    R4_S_ADD_CO_U32      19, 19, 22
    R4_V_ADD_NC_U32_E32  2, 22, 2
    R4_S_BRANCH          .chunk_lp

.all_done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
