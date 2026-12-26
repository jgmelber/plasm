; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/kernels/k_exl3_had128_suh.asm - RDNA4 (gfx1201) EXL3 Input
; Pre-Rotation: x_h[t, k] = fp16(H_128(x[t] * suh)[k]) with 1/sqrt(128) scale
;
; Kernarg (32B):
;   +0x00: u64 x_h_fp16       (fp16[B, K], contiguous stride K*2 bytes)
;   +0x08: u64 x_f32          (f32[B, K], stride x_stride_bytes)
;   +0x10: u64 suh_fp16       (fp16[K], signs/scales in FP16)
;   +0x18: u32 K              (multiple of 128: 512, 2048, 4096, ...)
;   +0x1C: u32 x_stride_bytes (e.g. K*4, or 0 for B=1)
;
; Launch: block_x = 128, grid_x = B * (K / 128) * 128, lds_bytes = 0
;   tgid = t * (K / 128) + blk
;   Wave 0 (32 lanes x 4 elems/lane = 128 elems) runs register-only FWHT128
;   with zero LDS and zero barriers; waves 1..3 exit immediately.
; VGPRs: 24 (v0..v23)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "exl3_isa.inc"

RDNA4_KERNEL_DESC 256, 32, 0, 24, 0, 0x80
times (256 - 64) db 0

; FWHT cross-lane butterfly stage using DPP ctrl16 and lane_mask bit
; Operates on v4, v5, v6, v7; uses v12..v15 as partner temps, v16..v17 as sum/diff
%macro FWHT_DPP_STAGE 2             ; dpp_ctrl16, mask_imm
    R4_V_MOV_B32_DPP     12, 4, %1
    R4_V_MOV_B32_DPP     13, 5, %1
    R4_V_MOV_B32_DPP     14, 6, %1
    R4_V_MOV_B32_DPP     15, 7, %1
    R4_V_AND_B32_E32     20, R_IMM(%2), 0           ; lane & mask
    R4_V_CMP_NE_U32_E32  R_IMM(0), 20               ; vcc = ((lane & mask) != 0)
    R4_V_ADD_F32_E32     16, R_VSRC(4),  12
    R4_V_SUB_F32_E32     17, R_VSRC(12), 4
    R4_V_CNDMASK_B32_E32 4,  R_VSRC(16), 17
    R4_V_ADD_F32_E32     16, R_VSRC(5),  13
    R4_V_SUB_F32_E32     17, R_VSRC(13), 5
    R4_V_CNDMASK_B32_E32 5,  R_VSRC(16), 17
    R4_V_ADD_F32_E32     16, R_VSRC(6),  14
    R4_V_SUB_F32_E32     17, R_VSRC(14), 6
    R4_V_CNDMASK_B32_E32 6,  R_VSRC(16), 17
    R4_V_ADD_F32_E32     16, R_VSRC(7),  15
    R4_V_SUB_F32_E32     17, R_VSRC(15), 7
    R4_V_CNDMASK_B32_E32 7,  R_VSRC(16), 17
%endmacro

    ; Only Wave 0 (tid 0..31) participates; waves 1..3 exit immediately
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 16, 1
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .exit

    ; Load kernargs (32B)
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = t * n_blk + blk
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=x_h, s[6:7]=x_f32, s[8:9]=suh, s10=K, s11=x_stride
    R4_S_WAIT_KMCNT      0

    ; Compute t = tgid / n_blk, blk = tgid % n_blk (n_blk = K >> 7)
    R4_S_LSHR_B32        12, 10, R_IMM(7)           ; s12 = n_blk
    R4_S_MOV_B32         13, R_IMM(0)               ; s13 = t = 0
    R4_S_MOV_B32         14, 2                      ; s14 = blk = tgid
.div_lp:
    R4_S_CMP_LT_U32      14, 12
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      14, 14, 12
    R4_S_ADD_CO_U32      13, 13, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    ; x_f32 ptr += t * x_stride + blk * 512
    R4_S_MUL_I32         15, 13, 11                 ; t * x_stride
    R4_S_LSHL_B32        17, 14, R_IMM(9)           ; blk * 512
    R4_S_ADD_CO_U32      15, 15, 17
    R4_S_ADD_CO_U32      6,  6,  15
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    ; suh_fp16 ptr += blk * 256
    R4_S_LSHL_B32        18, 14, R_IMM(8)           ; blk * 256
    R4_S_ADD_CO_U32      8,  8,  18
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    ; x_h_fp16 ptr += t * (K * 2) + blk * 256
    R4_S_LSHL_B32        19, 10, R_IMM(1)           ; K * 2
    R4_S_MUL_I32         19, 13, 19                 ; t * K * 2
    R4_S_ADD_CO_U32      19, 19, 18                 ; + blk * 256
    R4_S_ADD_CO_U32      4,  4,  19
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    ; Load 4 f32 from x_f32 and 4 f16 from suh_fp16 (lane = v0 = 0..31)
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0             ; v2 = lane * 16
    R4_V_LSHLREV_B32_E32 3, R_IMM(3), 0             ; v3 = lane * 8
    R4_GLOBAL_LOAD_B128  4, 2, 6, 0                 ; v[4:7] = x[4*lane + 0..3]
    R4_GLOBAL_LOAD_B64   8, 3, 8, 0                 ; v8=(s0,s1), v9=(s2,s3)
    R4_S_WAIT_LOADCNT    0

    ; Unpack suh -> f32 and multiply x * suh
    R4_V_LSHRREV_B32_E32 10, R_IMM(16), 8           ; s1
    R4_V_LSHRREV_B32_E32 11, R_IMM(16), 9           ; s3
    R4_V_CVT_F32_F16_E32 8,  R_VSRC(8)              ; s0
    R4_V_CVT_F32_F16_E32 10, R_VSRC(10)             ; s1
    R4_V_CVT_F32_F16_E32 9,  R_VSRC(9)              ; s2
    R4_V_CVT_F32_F16_E32 11, R_VSRC(11)             ; s3

    R4_V_MUL_F32_E32     4, R_VSRC(8),  4
    R4_V_MUL_F32_E32     5, R_VSRC(10), 5
    R4_V_MUL_F32_E32     6, R_VSRC(9),  6
    R4_V_MUL_F32_E32     7, R_VSRC(11), 7

    ; Local 4-point FWHT butterfly on (v4, v5, v6, v7)
    R4_V_ADD_F32_E32     8,  R_VSRC(4), 5
    R4_V_SUB_F32_E32     9,  R_VSRC(4), 5
    R4_V_ADD_F32_E32     10, R_VSRC(6), 7
    R4_V_SUB_F32_E32     11, R_VSRC(6), 7
    R4_V_ADD_F32_E32     4,  R_VSRC(8), 10
    R4_V_ADD_F32_E32     5,  R_VSRC(9), 11
    R4_V_SUB_F32_E32     6,  R_VSRC(8), 10
    R4_V_SUB_F32_E32     7,  R_VSRC(9), 11

    ; Cross-lane FWHT stages m = 1, 2, 4, 8 (DPP)
    FWHT_DPP_STAGE       0x00B1, 1
    FWHT_DPP_STAGE       0x004E, 2
    FWHT_DPP_STAGE       0x0164, 4
    FWHT_DPP_STAGE       0x0168, 8

    ; Stage m = 16 via ds_bpermute_b32((lane ^ 16) * 4)
    R4_V_XOR_B32_E32     21, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 21, R_IMM(2),  21
    R4_DS_BPERMUTE_B32   12, 21, 4
    R4_DS_BPERMUTE_B32   13, 21, 5
    R4_DS_BPERMUTE_B32   14, 21, 6
    R4_DS_BPERMUTE_B32   15, 21, 7
    R4_S_WAIT_DSCNT      0

    R4_V_AND_B32_E32     20, R_IMM(16), 0
    R4_V_CMP_NE_U32_E32  R_IMM(0), 20
    R4_V_ADD_F32_E32     16, R_VSRC(4),  12
    R4_V_SUB_F32_E32     17, R_VSRC(12), 4
    R4_V_CNDMASK_B32_E32 4,  R_VSRC(16), 17
    R4_V_ADD_F32_E32     16, R_VSRC(5),  13
    R4_V_SUB_F32_E32     17, R_VSRC(13), 5
    R4_V_CNDMASK_B32_E32 5,  R_VSRC(16), 17
    R4_V_ADD_F32_E32     16, R_VSRC(6),  14
    R4_V_SUB_F32_E32     17, R_VSRC(14), 6
    R4_V_CNDMASK_B32_E32 6,  R_VSRC(16), 17
    R4_V_ADD_F32_E32     16, R_VSRC(7),  15
    R4_V_SUB_F32_E32     17, R_VSRC(15), 7
    R4_V_CNDMASK_B32_E32 7,  R_VSRC(16), 17

    ; Scale by kHadScale = 1/sqrt(128) = 0x3DB504F3 and pack to fp16x2
    R4_S_MOV_B32_LIT     20, 0x3DB504F3
    R4_V_MUL_F32_E32     4, 20, 4
    R4_V_MUL_F32_E32     5, 20, 5
    R4_V_MUL_F32_E32     6, 20, 6
    R4_V_MUL_F32_E32     7, 20, 7

    R4_V_CVT_PK_RTZ_F16_F32_E32 8, R_VSRC(4), 5
    R4_V_CVT_PK_RTZ_F16_F32_E32 9, R_VSRC(6), 7

    ; Store 4 fp16 (8B) to x_h_fp16[t, blk*128 + 4*lane + 0..3]
    R4_GLOBAL_STORE_B64  3, 8, 4, 0

.exit:
    R4_S_ENDPGM
