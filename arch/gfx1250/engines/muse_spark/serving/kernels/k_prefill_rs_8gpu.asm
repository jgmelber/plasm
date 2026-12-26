; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_prefill_rs_8gpu.asm
; 8-GPU XGMI P2P Reduce-Scatter (F32, 128 threads/WG = 512 F32s/WG)
;
; Each GPU `rank` sums slice [rank*slice_elems .. (rank+1)*slice_elems - 1]
; across all 8 peers' p2p_in[0..7] in deterministic order 0..7 -> p2p_out[0..slice_elems-1].
;
; Kernarg (96B):
; +0x00..+0x3F: u64 p2p_in[0..7]
; +0x40: u64 p2p_out (this GPU's reduced slice output)
; +0x48: u32 rank (0..7)
; +0x4C: u32 slice_elems (multiple of 512, e.g. M*512 or M*1024)
; +0x50..+0x5F: u32 _pad[4]
; Launch: block_x = 128, grid_x = (slice_elems / 512) * 128, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 96, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:11] = p2p_in[0..3]
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:19] = p2p_in[4..7]
    R4_S_LOAD_B128       20, 0, 64                  ; s[20:21] = p2p_out, s22 = rank, s23 = slice_elems
    R4_S_WAIT_KMCNT      0

    ; local_base_elems = tgid * 512; bounds check < slice_elems
    R4_S_LSHL_B32        24, 2, R_IMM(9)            ; s24 = tgid * 512
    R4_S_CMP_LT_U32      24, 23
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; out_byte_off = (tgid * 512 + tid * 4) * 4 = tgid * 2048 + tid * 16
    R4_S_LSHL_B32        25, 24, R_IMM(2)           ; s25 = local_base_bytes
    R4_S_ADD_CO_U32      20, 20, 25
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)

    ; in_byte_off = (rank * slice_elems + local_base_elems) * 4
    R4_S_MUL_I32         26, 22, 23                 ; rank * slice_elems
    R4_S_LSHL_B32        26, 26, R_IMM(2)           ; * 4
    R4_S_ADD_CO_U32      26, 26, 25                 ; + local_base_bytes

    ; Advance all 8 peer pointers by s26
    %assign _p 0
    %rep 8
    R4_S_ADD_CO_U32      (4 + _p*2), (4 + _p*2), 26
    R4_S_ADD_CO_CI_U32   (5 + _p*2), (5 + _p*2), R_IMM(0)
    %assign _p _p + 1
    %endrep

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16

    ; Issue loads from peers 0, 1, 2, 3
    R4_GLOBAL_LOAD_B128  4,  1, 4,  0               ; peer 0 -> v[4:7]
    R4_GLOBAL_LOAD_B128  8,  1, 6,  0               ; peer 1 -> v[8:11]
    R4_GLOBAL_LOAD_B128  12, 1, 8,  0               ; peer 2 -> v[12:15]
    R4_GLOBAL_LOAD_B128  16, 1, 10, 0               ; peer 3 -> v[16:19]
    R4_S_WAIT_LOADCNT    0

    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11

    R4_V_ADD_F32_E32     4, R_VSRC(4), 12
    R4_V_ADD_F32_E32     5, R_VSRC(5), 13
    R4_V_ADD_F32_E32     6, R_VSRC(6), 14
    R4_V_ADD_F32_E32     7, R_VSRC(7), 15

    R4_V_ADD_F32_E32     4, R_VSRC(4), 16
    R4_V_ADD_F32_E32     5, R_VSRC(5), 17
    R4_V_ADD_F32_E32     6, R_VSRC(6), 18
    R4_V_ADD_F32_E32     7, R_VSRC(7), 19

    ; Issue loads from peers 4, 5, 6, 7
    R4_GLOBAL_LOAD_B128  8,  1, 12, 0               ; peer 4 -> v[8:11]
    R4_GLOBAL_LOAD_B128  12, 1, 14, 0               ; peer 5 -> v[12:15]
    R4_GLOBAL_LOAD_B128  16, 1, 16, 0               ; peer 6 -> v[16:19]
    R4_GLOBAL_LOAD_B128  20, 1, 18, 0               ; peer 7 -> v[20:23]
    R4_S_WAIT_LOADCNT    0

    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11

    R4_V_ADD_F32_E32     4, R_VSRC(4), 12
    R4_V_ADD_F32_E32     5, R_VSRC(5), 13
    R4_V_ADD_F32_E32     6, R_VSRC(6), 14
    R4_V_ADD_F32_E32     7, R_VSRC(7), 15

    R4_V_ADD_F32_E32     4, R_VSRC(4), 16
    R4_V_ADD_F32_E32     5, R_VSRC(5), 17
    R4_V_ADD_F32_E32     6, R_VSRC(6), 18
    R4_V_ADD_F32_E32     7, R_VSRC(7), 19

    R4_V_ADD_F32_E32     4, R_VSRC(4), 20
    R4_V_ADD_F32_E32     5, R_VSRC(5), 21
    R4_V_ADD_F32_E32     6, R_VSRC(6), 22
    R4_V_ADD_F32_E32     7, R_VSRC(7), 23

    R4_GLOBAL_STORE_B32  1, 4, 20, 0
    R4_GLOBAL_STORE_B32  1, 5, 20, 4
    R4_GLOBAL_STORE_B32  1, 6, 20, 8
    R4_GLOBAL_STORE_B32  1, 7, 20, 12
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
