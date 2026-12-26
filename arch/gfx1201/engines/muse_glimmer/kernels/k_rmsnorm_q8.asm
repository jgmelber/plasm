; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_glimmer/kernels/k_rmsnorm_q8.asm - RMSNorm(D=6656) + inline Q8_1
;
; Computes for each token tok = 0..B-1:
;   y[tok, i] = (x[tok, i] / sqrt(mean(x[tok]^2) + eps)) * w[i]
;   and quantizes y[tok] directly into out_q8[tok] (208 Q8_1 blocks of 40B).
;
; Shape: D = 6656 = 26 * 256 (8 waves x 26 blocks/wave = 208 Q8_1 blocks, 0 pad)
; Kernarg (40B):
;   +0x00: u64 out_q8    (Q8_1[B, 208], stride 8320 B; 0 => skip Q8_1)
;   +0x08: u64 x_in      (float[B, 6656], stride 26624 B)
;   +0x10: u64 w_norm    (float[6656])
;   +0x18: f32 eps       (1e-5f = 0x3727C5AC)
;   +0x1C: u32 pad
;   +0x20: u64 out_f32   (optional float[B, 6656], stride 26624 B; 0 => skip F32)
; Launch: block_x = 256, grid_x = B * 256, lds_bytes = 32
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 40, 32, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok (0..B-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_q8, s[6:7]=x_in, s[8:9]=w_norm, s10=eps
    R4_S_LOAD_B64        26, 0, 32                  ; s[26:27]=out_f32 (optional)
    R4_S_WAIT_KMCNT      0

    R4_S_OR_B32          28, 26, 27                 ; s28 != 0 iff out_f32 != 0
    R4_S_OR_B32          29, 4, 5                   ; s29 != 0 iff out_q8 != 0

    ; Offset out_q8 += tok * 8320, x_in += tok * 26624, out_f32 += tok * 26624
    R4_S_MOV_B32_LIT     12, 8320
    R4_S_MUL_I32         12, 2, 12
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_MOV_B32_LIT     12, 26624
    R4_S_MUL_I32         12, 2, 12
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, 12
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)

    ; v1 = tid * 4, v2 = wave_id = tid >> 5, v3 = lane = tid & 31
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0
    R4_V_AND_B32_E32     3, R_IMM(31), 0

    ; Pass 1: sum of squares over j = 0..25 (stride 256 floats = 1024 bytes)
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = ss
    R4_S_MOV_B32         12, R_IMM(0)               ; s12 = j
    R4_S_MOV_B32         14, 6                      ; s[14:15] = running x ptr
    R4_S_MOV_B32         15, 7
    R4_S_MOV_B32_LIT     16, 1024
.ss_loop:
    R4_GLOBAL_LOAD_B32   5, 1, 14, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    4, R_VSRC(5), 5
    R4_S_ADD_CO_U32      14, 14, 16
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, R_IMM(1)
    R4_S_CMP_LT_U32      12, R_IMM(26)
    R4_S_CBRANCH_SCC1    .ss_loop

    ; Wave32 reduce -> lane 0 of each wave writes lds[wave_id * 4]
    R4_WAVE32_SUM_F32    4, 5
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 2             ; v5 = wave_id * 4
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 18, S_VCC_LO
    R4_DS_STORE_B32      5, 4, 0
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 18
    R4_S_BARRIER

    ; Sum all 8 wave partials from LDS[0..28]
    R4_V_MOV_B32_E32     6, R_IMM(0)                ; zero addr
    R4_DS_LOAD_B32       4, 6, 0
    R4_DS_LOAD_B32       5, 6, 4
    R4_DS_LOAD_B32       7, 6, 8
    R4_DS_LOAD_B32       8, 6, 12
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     7, R_VSRC(7), 8
    R4_V_ADD_F32_E32     4, R_VSRC(4), 7
    R4_DS_LOAD_B32       5, 6, 16
    R4_DS_LOAD_B32       7, 6, 20
    R4_DS_LOAD_B32       8, 6, 24
    R4_DS_LOAD_B32       9, 6, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     5, R_VSRC(5), 7
    R4_V_ADD_F32_E32     8, R_VSRC(8), 9
    R4_V_ADD_F32_E32     5, R_VSRC(5), 8
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5            ; v4 = total ss

    ; rstd = rsq(ss * (1/6656) + eps) -> v6
    R4_V_MUL_F32_LIT     6, 0x391D89D9, 4           ; ss / 6656.0f
    R4_V_ADD_F32_E32     6, 10, 6                   ; + eps
    R4_V_RSQ_F32_E32     6, R_VSRC(6)               ; v6 = rstd

    ; Pass 2: normalize and inline Q8_1 quantize over j = 0..25
    R4_S_MOV_B32         12, R_IMM(0)               ; j = 0
    R4_S_MOV_B32         14, 6                      ; running x_in ptr
    R4_S_MOV_B32         15, 7
    R4_S_MOV_B32         18, 8                      ; running w_norm ptr
    R4_S_MOV_B32         19, 9
    R4_V_MOV_B32_E32     7, R_VSRC(0)               ; v7 = gid = j*256 + tid
.norm_loop:
    R4_GLOBAL_LOAD_B32   8, 1, 14, 0                ; x[gid]
    R4_GLOBAL_LOAD_B32   9, 1, 18, 0                ; w[gid]
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     8, R_VSRC(8), 6            ; x * rstd
    R4_V_MUL_F32_E32     8, R_VSRC(8), 9            ; * w

    ; Optional F32 output
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_f32
    R4_GLOBAL_STORE_B32  1, 8, 26, 0
    R4_S_ADD_CO_U32      26, 26, 16
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
.skip_f32:
    ; Optional Q8_1 output
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_q8
    WAVE32_QUANT_Q8_1    8, 7, 4, 10, 20
.skip_q8:

    R4_V_ADD_NC_U32_E32  7, R_IMM(64), 7
    R4_V_ADD_NC_U32_E32  7, R_IMM(64), 7
    R4_V_ADD_NC_U32_E32  7, R_IMM(64), 7
    R4_V_ADD_NC_U32_E32  7, R_IMM(64), 7            ; gid += 256
    R4_S_ADD_CO_U32      14, 14, 16
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 16
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, R_IMM(1)
    R4_S_CMP_LT_U32      12, R_IMM(26)
    R4_S_CBRANCH_SCC1    .norm_loop

    R4_S_ENDPGM
