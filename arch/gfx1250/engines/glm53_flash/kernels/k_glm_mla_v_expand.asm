; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_mla_v_expand.asm - gfx1250-strict High-BW V Expansion
;
; Computes attn_v[h, d] = sum_{r=0..511} W_V[h, d, r] * o_lat[h, r]
; where W_V[h] is rows (512*h + 256 .. 512*h + 511) of kv_b_proj (BF16 [32768, 512]).
; Fully unrolled 2 x GLOBAL_LOAD_B128 (16 BF16/lane = all 512 r-elems in 1 pass,
; ZERO loop, 6 x B128 loads in flight!).
;
; Kernarg (24B):
;   +0x00: u64 attn_v_out  (f32[64, 256])
;   +0x08: u64 o_lat_in    (f32[64, 512])
;   +0x10: u64 kvb_bf16    (bf16[32768, 512])
; Launch: block_x = 32, grid_x = 16384 * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 24, 0, 28, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = h*256 + d
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=attn_v, s[6:7]=o_lat, s[8:9]=kvb
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        10, 2, R_IMM(8)            ; s10 = h (0..63)
    R4_S_MOV_B32_LIT     13, 255
    R4_S_AND_B32         11, 2, 13                  ; s11 = d (0..255)

    ; o_lat += h * 512 * 4 = h << 11
    R4_S_LSHL_B32        12, 10, R_IMM(11)
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; kvb_row = h * 512 + 256 + d; byte_off = kvb_row << 10
    R4_S_MOV_B32_LIT     13, 256
    R4_S_LSHL_B32        12, 10, R_IMM(9)
    R4_S_ADD_CO_U32      12, 12, 13
    R4_S_ADD_CO_U32      12, 12, 11
    R4_S_LSHL_B32        12, 12, R_IMM(10)
    R4_S_ADD_CO_U32      8, 8, 12
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_MOV_B32_LIT     18, 0xFFFF0000
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; lane * 16 (8 BF16)
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 0             ; lane * 32 (8 F32)
    R4_V_MOV_B32_E32     3, R_IMM(0)

    ; Issue ALL 6 x B128 loads for r=0..511 simultaneously!
    R4_GLOBAL_LOAD_B128  4,  1, 8, 0                ; W[0..255]
    R4_GLOBAL_LOAD_B128  8,  2, 6, 0                ; o[0..127]
    R4_GLOBAL_LOAD_B128  12, 2, 6, 16               ; o[128..255]
    R4_GLOBAL_LOAD_B128  16, 1, 8, 512              ; W[256..511]
    R4_GLOBAL_LOAD_B128  20, 2, 6, 1024             ; o[256..383]
    R4_GLOBAL_LOAD_B128  24, 2, 6, 1040             ; o[384..511]

    R4_S_WAIT_LOADCNT    0
    %assign _j 0
    %rep 4
    R4_V_LSHLREV_B32_E32 26, R_IMM(16), (4 + _j)
    R4_V_AND_B32_E32     27, 18, (4 + _j)
    R4_V_FMAC_F32_E32    3, R_VSRC(26), (8 + _j * 2)
    R4_V_FMAC_F32_E32    3, R_VSRC(27), (9 + _j * 2)
    %assign _j _j + 1
    %endrep

    %assign _j 0
    %rep 4
    R4_V_LSHLREV_B32_E32 26, R_IMM(16), (16 + _j)
    R4_V_AND_B32_E32     27, 18, (16 + _j)
    R4_V_FMAC_F32_E32    3, R_VSRC(26), (20 + _j * 2)
    R4_V_FMAC_F32_E32    3, R_VSRC(27), (21 + _j * 2)
    %assign _j _j + 1
    %endrep

    R4_WAVE32_SUM_F32    3, 26
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_LSHL_B32        12, 2, R_IMM(2)
    R4_V_MOV_B32_E32     1, 12
    R4_GLOBAL_STORE_B32  1, 3, 4, 0
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
