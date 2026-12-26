; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_rs_bf16_8gpu.asm
; Row-Strided 8-GPU XGMI P2P BF16 Reduce-Scatter (64 threads/WG = 512 BF16s)
;
; Each GPU `rank` sums columns [rank*col_slice .. (rank+1)*col_slice - 1]
; of every row m = 0..M-1 across all 8 peers' p2p_in[0..7] (bf16[M, 8*col_slice])
; in deterministic order 0..7 in F32, RNE-packs to BF16, and writes contiguous
; p2p_out[m, 0..col_slice-1] (bf16[M, col_slice]) via B128 store!
;
; Kernarg (96B):
; +0x00..+0x3F: u64 p2p_in[0..7] (bf16[M, 8*col_slice])
; +0x40: u64 p2p_out (bf16[M, col_slice])
; +0x48: u32 rank (0..7)
; +0x4C: u32 M (1..1024)
; +0x50: u32 col_shift (0 = col_slice 512 / D=4096; 1 = col_slice 1024 / D=8192)
; +0x54..+0x5F: u32 _pad[3]
;
; Launch: block_x = 64, grid_x = (M << col_shift) * 64, lds_bytes = 0, vgprs = 40
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_GLOBAL_STORE_B128 4 ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; RNE pack 2 F32s (vlo, vhi) -> BF16 dword (vdst). Uses v32, v33 as scratch.
; s30 = 0x7FFF, s31 = 0xFFFF0000
%macro PACK_2F32_BF16 3 ; vdst, vlo, vhi
    R4_V_LSHRREV_B32_E32 32, R_IMM(16), (%2)
    R4_V_AND_B32_E32     32, R_IMM(1), 32
    R4_V_ADD_NC_U32_E32  33, 30, (%2)
    R4_V_ADD_NC_U32_E32  33, R_VSRC(32), 33
    R4_V_LSHRREV_B32_E32 33, R_IMM(16), 33

    R4_V_LSHRREV_B32_E32 32, R_IMM(16), (%3)
    R4_V_AND_B32_E32     32, R_IMM(1), 32
    R4_V_ADD_NC_U32_E32  (%1), 30, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(32), (%1)
    R4_V_AND_B32_E32     (%1), 31, (%1)
    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 33
%endmacro

; Unpack 4 packed BF16 dwords at vsrc..vsrc+3 and add into F32 acc v[4..11]
; s31 = 0xFFFF0000; uses v32, v33 as scratch
%macro UNPACK_ADD8_BF16 1 ; vsrc_base
    %assign _j 0
    %rep 4
    R4_V_LSHLREV_B32_E32 32, R_IMM(16), ((%1) + _j)
    R4_V_AND_B32_E32     33, 31, ((%1) + _j)
    R4_V_ADD_F32_E32     (4 + _j*2 + 0), R_VSRC(4 + _j*2 + 0), 32
    R4_V_ADD_F32_E32     (4 + _j*2 + 1), R_VSRC(4 + _j*2 + 1), 33
    %assign _j _j + 1
    %endrep
%endmacro

GFX1250_KERNEL_DESC 256, 96, 0, 40, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:11] = p2p_in[0..3]
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:19] = p2p_in[4..7]
    R4_S_LOAD_B128       20, 0, 64                  ; s[20:21] = p2p_out, s22 = rank, s23 = M
    R4_S_LOAD_B32        24, 0, 80                  ; s24 = col_shift (0 or 1)
    R4_S_WAIT_KMCNT      0

    ; m = tgid >> col_shift, c = tgid & col_shift
    R4_S_LSHR_B32        25, 2, 24                  ; s25 = m
    R4_S_AND_B32         26, 2, 24                  ; s26 = c (0 or 1)
    R4_S_CMP_LT_U32      25, 23
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; out_byte_off = (m * col_slice + c * 512) * 2 = ((m << col_shift) + c) * 1024 = tgid << 10
    R4_S_LSHL_B32        27, 2, R_IMM(10)
    R4_S_ADD_CO_U32      20, 20, 27
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)

    ; in_byte_off = (m * (8*col_slice) + rank * col_slice + c * 512) * 2
    ; = ((m << 3) + rank) * (1024 << col_shift) + (c << 10)
    R4_S_LSHL_B32        28, 25, R_IMM(3)           ; m * 8
    R4_S_ADD_CO_U32      28, 28, 22                 ; m * 8 + rank
    R4_S_LSHL_B32        28, 28, 24                 ; * (1 << col_shift)
    R4_S_ADD_CO_U32      28, 28, 26                 ; + c
    R4_S_LSHL_B32        28, 28, R_IMM(10)          ; * 1024 bytes

    ; Advance all 8 peer pointers by s28
    %assign _p 0
    %rep 8
    R4_S_ADD_CO_U32      (4 + _p*2), (4 + _p*2), 28
    R4_S_ADD_CO_CI_U32   (5 + _p*2), (5 + _p*2), R_IMM(0)
    %assign _p _p + 1
    %endrep

    R4_S_MOV_B32_LIT     30, 0x00007FFF
    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (0..1008)

    ; Load peers 0, 1, 2, 3 (each B128 = 8 BF16s)
    R4_GLOBAL_LOAD_B128  12, 1, 4,  0               ; peer 0 -> v[12:15]
    R4_GLOBAL_LOAD_B128  16, 1, 6,  0               ; peer 1 -> v[16:19]
    R4_GLOBAL_LOAD_B128  20, 1, 8,  0               ; peer 2 -> v[20:23]
    R4_GLOBAL_LOAD_B128  24, 1, 10, 0               ; peer 3 -> v[24:27]
    R4_S_WAIT_LOADCNT    0

    ; Initialize acc v[4..11] from peer 0
    %assign _j 0
    %rep 4
    R4_V_LSHLREV_B32_E32 (4 + _j*2 + 0), R_IMM(16), (12 + _j)
    R4_V_AND_B32_E32     (4 + _j*2 + 1), 31, (12 + _j)
    %assign _j _j + 1
    %endrep

    ; Add peers 1, 2, 3 in deterministic order
    UNPACK_ADD8_BF16 16
    UNPACK_ADD8_BF16 20
    UNPACK_ADD8_BF16 24

    ; Load peers 4, 5, 6, 7
    R4_GLOBAL_LOAD_B128  12, 1, 12, 0               ; peer 4 -> v[12:15]
    R4_GLOBAL_LOAD_B128  16, 1, 14, 0               ; peer 5 -> v[16:19]
    R4_GLOBAL_LOAD_B128  20, 1, 16, 0               ; peer 6 -> v[20:23]
    R4_GLOBAL_LOAD_B128  24, 1, 18, 0               ; peer 7 -> v[24:27]
    R4_S_WAIT_LOADCNT    0

    ; Add peers 4, 5, 6, 7 in deterministic order
    UNPACK_ADD8_BF16 12
    UNPACK_ADD8_BF16 16
    UNPACK_ADD8_BF16 20
    UNPACK_ADD8_BF16 24

    ; RNE-pack v[4..11] -> v[12..15] and store 16B
    PACK_2F32_BF16 12, 4,  5
    PACK_2F32_BF16 13, 6,  7
    PACK_2F32_BF16 14, 8,  9
    PACK_2F32_BF16 15, 10, 11
    G1250_GLOBAL_STORE_B128 1, 12, 20, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
