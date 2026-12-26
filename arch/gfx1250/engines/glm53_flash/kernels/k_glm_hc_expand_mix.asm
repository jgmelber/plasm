; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_hc_expand_mix.asm - gfx1250-strict mHC Post-Mix
;
; In-place update of 4 residual streams:
;   streams[i, d] = post[i] * blk_out[d] + sum_{j=0..3} comb[j, i] * streams[j, d]
; Note: comb^T @ residual, so column i of comb dots with residual[0..3, d]!
;
; Kernarg (40B):
;   +0x00: u64 streams_f32  (f32[4, 4096], updated in-place)
;   +0x08: u64 blk_out_f32  (f32[4096])
;   +0x10: u64 post_f32     (f32[4])
;   +0x18: u64 comb_f32     (f32[16], row-major comb[j, i] = comb[4*j + i])
;   +0x20: u32 dim          (4096)
;   +0x24: u32 _pad
; Launch: block_x = 256, grid_x = 4096, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 40, 0, 20, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=streams, s[6:7]=blk, s[8:9]=post, s[10:11]=comb
    R4_S_LOAD_B32        12, 0, 32                  ; s12=dim
    R4_S_WAIT_KMCNT      0

    R4_S_LOAD_B128       16, 8,  0                  ; s[16:19] = post[0..3] (4-aligned)
    R4_S_LOAD_B128       20, 10, 0                  ; s[20:23] = comb[0..3] (4-aligned)
    R4_S_LOAD_B128       24, 10, 16                 ; s[24:27] = comb[4..7]
    R4_S_LOAD_B128       28, 10, 32                 ; s[28:31] = comb[8..11]
    R4_S_LOAD_B128       32, 10, 48                 ; s[32:35] = comb[12..15]
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        13, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 13, 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = d * 4
    R4_S_LSHL_B32        14, 12, R_IMM(2)           ; s14 = dim * 4 = 16384

    ; Load blk_out[d] -> v3 and old streams[0..3, d] -> v[4..7]
    R4_GLOBAL_LOAD_B32   3, 2, 6, 0
    R4_S_MOV_B32         36, 4
    R4_S_MOV_B32         37, 5
    R4_GLOBAL_LOAD_B32   4, 2, 36, 0
    R4_S_ADD_CO_U32      36, 36, 14
    R4_S_ADD_CO_CI_U32   37, 37, R_IMM(0)
    R4_GLOBAL_LOAD_B32   5, 2, 36, 0
    R4_S_ADD_CO_U32      36, 36, 14
    R4_S_ADD_CO_CI_U32   37, 37, R_IMM(0)
    R4_GLOBAL_LOAD_B32   6, 2, 36, 0
    R4_S_ADD_CO_U32      36, 36, 14
    R4_S_ADD_CO_CI_U32   37, 37, R_IMM(0)
    R4_GLOBAL_LOAD_B32   7, 2, 36, 0
    R4_S_WAIT_LOADCNT    0

    ; Compute new streams[i, d] in v[8..11]
    %assign _i 0
    %rep 4
    R4_V_MUL_F32_E32     (8 + _i), (16 + _i), 3
    R4_V_FMAC_F32_E32    (8 + _i), (20 + _i), 4     ; comb[0, i] * r0
    R4_V_FMAC_F32_E32    (8 + _i), (24 + _i), 5     ; comb[1, i] * r1
    R4_V_FMAC_F32_E32    (8 + _i), (28 + _i), 6     ; comb[2, i] * r2
    R4_V_FMAC_F32_E32    (8 + _i), (32 + _i), 7     ; comb[3, i] * r3
    %assign _i _i + 1
    %endrep

    ; Store back in-place
    R4_GLOBAL_STORE_B32  2, 8,  4, 0
    R4_S_ADD_CO_U32      4, 4, 14
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  2, 9,  4, 0
    R4_S_ADD_CO_U32      4, 4, 14
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  2, 10, 4, 0
    R4_S_ADD_CO_U32      4, 4, 14
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  2, 11, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
