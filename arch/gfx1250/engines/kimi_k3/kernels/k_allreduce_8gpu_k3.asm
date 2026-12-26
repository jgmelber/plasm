; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; kimi_k3/kernels/k_allreduce_8gpu_k3.asm - gfx1250-strict 8-GPU XGMI AllReduce
;
; Sums 8 peer F32 buffers over XGMI P2P:
;   dst[i] = src0[i] + src1[i] + ... + src7[i]   for i = 0..N-1
;
; Kernarg (80B):
;   +0x00: u64 dst (f32[N])
;   +0x08..+0x40: u64 src[0..7] (f32[N])
;   +0x48: u32 N
;   +0x4C: u32 _pad
; Launch: block_x = 256, grid_x = ceil(N/256) * 256, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 80, 0, 12, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=dst, s[6:7]=src0, s[8:9]=src1, s[10:11]=src2
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=src3, s[14:15]=src4, s[16:17]=src5, s[18:19]=src6
    R4_S_LOAD_B128       20, 0, 64                  ; s[20:21]=src7, s22=N
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        24, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 24, 0                   ; v1 = gid
    R4_V_CMP_GT_U32_E32  22, 1
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; gid * 4
    R4_GLOBAL_LOAD_B32   3, 2, 6, 0
    R4_GLOBAL_LOAD_B32   4, 2, 8, 0
    R4_GLOBAL_LOAD_B32   5, 2, 10, 0
    R4_GLOBAL_LOAD_B32   6, 2, 12, 0
    R4_GLOBAL_LOAD_B32   7, 2, 14, 0
    R4_GLOBAL_LOAD_B32   8, 2, 16, 0
    R4_GLOBAL_LOAD_B32   9, 2, 18, 0
    R4_GLOBAL_LOAD_B32   10, 2, 20, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_ADD_F32_E32     3, R_VSRC(3), 4
    R4_V_ADD_F32_E32     5, R_VSRC(5), 6
    R4_V_ADD_F32_E32     7, R_VSRC(7), 8
    R4_V_ADD_F32_E32     9, R_VSRC(9), 10
    R4_V_ADD_F32_E32     3, R_VSRC(3), 5
    R4_V_ADD_F32_E32     7, R_VSRC(7), 9
    R4_V_ADD_F32_E32     3, R_VSRC(3), 7
    R4_GLOBAL_STORE_B32  2, 3, 4, 0
.done:
    R4_S_ENDPGM
