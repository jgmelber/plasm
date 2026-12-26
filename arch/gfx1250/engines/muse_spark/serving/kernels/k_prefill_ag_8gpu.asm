; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_prefill_ag_8gpu.asm
; 8-GPU XGMI P2P AllGather (F32, 128 threads/WG)
; - Flat RS+AG mode (col_shift = 0xFF): 2048 F32s/WG (4x in-flight B128 loads!)
; - Row-strided col-split AG mode:
; col_shift = 0 (col_slice = 512): 1 row = 512 F32s/WG
; col_shift = 1 (col_slice = 1024): 1 row = 1024 F32s/WG (2x in-flight B128!)
;
; Kernarg (96B):
; +0x00..+0x3F: u64 p2p_in[0..7]
; +0x40: u64 dst_out
; +0x48: u32 M
; +0x4C: u32 col_slice (multiple of 512)
; +0x50: u32 col_shift (0=512, 1=1024, 0xFF=flat 2048/WG)
; +0x54..+0x5F: u32 _pad[3]
; Launch:
; mode 0 (512): grid_x = 8 * M * 128
; mode 1 (1024): grid_x = 8 * M * 128
; flat (0xFF): grid_x = 8 * ((col_slice + 2047) / 2048) * 128
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 96, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B128       20, 0, 64                  ; s[20:21]=dst_out, s22=M, s23=col_slice
    R4_S_LOAD_B32        24, 0, 80                  ; s24 = col_shift
    R4_S_WAIT_KMCNT      0

    ; peer = tgid & 7, rem = tgid >> 3
    R4_S_AND_B32         25, 2, R_IMM(7)            ; s25 = peer (0..7)
    R4_S_LSHR_B32        26, 2, R_IMM(3)            ; s26 = rem

    ; Load p2p_in[peer] from kernarg + peer * 8
    R4_S_LSHL_B32        27, 25, R_IMM(3)
    R4_S_ADD_CO_U32      28, 0, 27
    R4_S_ADD_CO_CI_U32   29, 1, R_IMM(0)
    R4_S_LOAD_B64        4, 28, 0                   ; s[4:5] = p2p_in[peer]
    R4_S_WAIT_KMCNT      0

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (0..2032)

    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .mode_512
    R4_S_CMP_EQ_U32      24, R_IMM(1)
    R4_S_CBRANCH_SCC1    .mode_1024

    ; --- Flat mode: up to 4 x 512 F32s = 2048 F32s/WG (8 KiB/WG) ---
    R4_S_LSHL_B32        28, 26, R_IMM(11)          ; c_base = rem * 2048
    R4_S_CMP_LT_U32      28, 23
    R4_S_CBRANCH_SCC1    .flat_ok
    R4_S_ENDPGM
.flat_ok:
    R4_S_LSHL_B32        29, 28, R_IMM(2)           ; src_off = c_base * 4
    R4_S_MUL_I32         30, 25, 23
    R4_S_ADD_CO_U32      30, 30, 28
    R4_S_LSHL_B32        30, 30, R_IMM(2)           ; dst_off = (peer * col_slice + c_base) * 4
    R4_S_ADD_CO_U32      4,  4,  29
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, 30
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)

    ; Check if full 2048 F32s fit (c_base + 2048 <= col_slice)
    R4_S_MOV_B32_LIT     31, 2048
    R4_S_ADD_CO_U32      31, 28, 31
    R4_S_CMP_LT_U32      23, 31
    R4_S_CBRANCH_SCC1    .flat_tail

    ; Fast 4x unrolled (4 in-flight GLOBAL_LOAD_B128 = 8 KiB/WG!)
    R4_GLOBAL_LOAD_B128  4,  1, 4, 0
    R4_GLOBAL_LOAD_B128  8,  1, 4, 2048
    R4_GLOBAL_LOAD_B128  12, 1, 4, 4096
    R4_GLOBAL_LOAD_B128  16, 1, 4, 6144
    R4_S_WAIT_LOADCNT    0
    %assign _u 0
    %rep 4
    R4_GLOBAL_STORE_B32  1, (4 + _u*4 + 0), 20, (_u * 2048 + 0)
    R4_GLOBAL_STORE_B32  1, (4 + _u*4 + 1), 20, (_u * 2048 + 4)
    R4_GLOBAL_STORE_B32  1, (4 + _u*4 + 2), 20, (_u * 2048 + 8)
    R4_GLOBAL_STORE_B32  1, (4 + _u*4 + 3), 20, (_u * 2048 + 12)
    %assign _u _u + 1
    %endrep
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.flat_tail:
    ; Loop 512 F32s at a time until c_base >= col_slice
    R4_S_MOV_B32_LIT     31, 2048
.ft_lp:
    R4_S_CMP_LT_U32      28, 23
    R4_S_CBRANCH_SCC0    .ft_done
    R4_GLOBAL_LOAD_B128  4, 1, 4, 0
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B32  1, 4, 20, 0
    R4_GLOBAL_STORE_B32  1, 5, 20, 4
    R4_GLOBAL_STORE_B32  1, 6, 20, 8
    R4_GLOBAL_STORE_B32  1, 7, 20, 12
    R4_S_ADD_CO_U32      4,  4,  31
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, 31
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_MOV_B32_LIT     27, 512
    R4_S_ADD_CO_U32      28, 28, 27
    R4_S_BRANCH          .ft_lp
.ft_done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.mode_512:
    R4_S_CMP_LT_U32      26, 22
    R4_S_CBRANCH_SCC1    .m512_ok
    R4_S_ENDPGM
.m512_ok:
    R4_S_LSHL_B32        29, 26, R_IMM(11)
    R4_S_LSHL_B32        30, 26, R_IMM(14)
    R4_S_LSHL_B32        31, 25, R_IMM(11)
    R4_S_ADD_CO_U32      30, 30, 31
    R4_S_ADD_CO_U32      4,  4,  29
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, 30
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_GLOBAL_LOAD_B128  4, 1, 4, 0
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B32  1, 4, 20, 0
    R4_GLOBAL_STORE_B32  1, 5, 20, 4
    R4_GLOBAL_STORE_B32  1, 6, 20, 8
    R4_GLOBAL_STORE_B32  1, 7, 20, 12
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.mode_1024:
    ; 1 WG = full 1024 F32s (4 KiB, 2x in-flight B128 loads!)
    R4_S_CMP_LT_U32      26, 22
    R4_S_CBRANCH_SCC1    .m1024_ok
    R4_S_ENDPGM
.m1024_ok:
    R4_S_LSHL_B32        29, 26, R_IMM(12)          ; src_off = m * 4096
    R4_S_LSHL_B32        30, 26, R_IMM(15)          ; dst_off = m * 32768 + peer * 4096
    R4_S_LSHL_B32        31, 25, R_IMM(12)
    R4_S_ADD_CO_U32      30, 30, 31
    R4_S_ADD_CO_U32      4,  4,  29
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, 30
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_GLOBAL_LOAD_B128  4, 1, 4, 0
    R4_GLOBAL_LOAD_B128  8, 1, 4, 2048
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B32  1, 4, 20, 0
    R4_GLOBAL_STORE_B32  1, 5, 20, 4
    R4_GLOBAL_STORE_B32  1, 6, 20, 8
    R4_GLOBAL_STORE_B32  1, 7, 20, 12
    R4_GLOBAL_STORE_B32  1, 8, 20, 2048
    R4_GLOBAL_STORE_B32  1, 9, 20, 2052
    R4_GLOBAL_STORE_B32  1, 10, 20, 2056
    R4_GLOBAL_STORE_B32  1, 11, 20, 2060
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
