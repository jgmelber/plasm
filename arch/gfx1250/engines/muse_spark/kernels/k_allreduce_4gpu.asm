; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_allreduce_4gpu.asm - Zero-RCCL 4-GPU F32 AllReduce
;
; Sums 4 partial buffers (in shared coherent GTT or XGMI peer HBM4) into `out`:
; out[i] = p0[i] + p1[i] + p2[i] + p3[i]
;
; Works on BOTH PCIe/host-memory gfx1250 nodes (like h21-18, where RCCL P2P
; fails) and XGMI P2P nodes with zero RCCL / HIP overhead!
; 1 WG = 64 threads, each thread processes 4 F32s (GLOBAL_LOAD_B128 = 256 F32/WG).
; For hidden=8192 (B=1): 32 WGs -> single-digit microsecond AllReduce!
;
; Kernarg (48B):
; +0x00: u64 out_ptr (f32[N])
; +0x08: u64 p0_ptr (f32[N])
; +0x10: u64 p1_ptr (f32[N])
; +0x18: u64 p2_ptr (f32[N])
; +0x20: u64 p3_ptr (f32[N])
; +0x28: u32 N (multiple of 256, e.g. 8192 or B*8192)
; Launch: block_x = 64, grid_x = (N / 256) * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 48, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=p0, s[8:9]=p1, s[10:11]=p2
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=p3, s14=N
    R4_S_WAIT_KMCNT      0

    ; byte_off = (tgid * 64 + tid) * 16 = (tgid << 10) + (tid << 4)
    R4_S_LSHL_B32        16, 2, R_IMM(10)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    R4_V_ADD_NC_U32_E32  1, 16, 1                   ; v1 = byte offset

    R4_GLOBAL_LOAD_B128  4, 1, 6, 0                 ; v[4:7] = p0
    R4_GLOBAL_LOAD_B128  8, 1, 8, 0                 ; v[8:11] = p1
    R4_GLOBAL_LOAD_B128  12, 1, 10, 0               ; v[12:15] = p2
    R4_GLOBAL_LOAD_B128  16, 1, 12, 0               ; v[16:19] = p3
    R4_S_WAIT_LOADCNT    0

    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11

    R4_V_ADD_F32_E32     12, R_VSRC(12), 16
    R4_V_ADD_F32_E32     13, R_VSRC(13), 17
    R4_V_ADD_F32_E32     14, R_VSRC(14), 18
    R4_V_ADD_F32_E32     15, R_VSRC(15), 19

    R4_V_ADD_F32_E32     4, R_VSRC(4), 12
    R4_V_ADD_F32_E32     5, R_VSRC(5), 13
    R4_V_ADD_F32_E32     6, R_VSRC(6), 14
    R4_V_ADD_F32_E32     7, R_VSRC(7), 15

    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    R4_GLOBAL_STORE_B32  1, 6, 4, 8
    R4_GLOBAL_STORE_B32  1, 7, 4, 12
    R4_S_ENDPGM
