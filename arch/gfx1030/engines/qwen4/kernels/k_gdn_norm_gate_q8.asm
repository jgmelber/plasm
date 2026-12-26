; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_gdn_norm_gate_q8.asm - RDNA4 (gfx1201) 128-WG Epilogue for k_delta128_b4_fast
;
; Reads pre-norm out[t, hv, 0..127] written in-place by k_delta128_b4_fast into
; qkv_conv_base + t*32768 + 16384 + hv*512, applies:
;   y[j] = RMSNorm(out, ssm_norm)[j] * sigmoid(z[t, hv, j])
; and quantizes 4x32 floats -> Q8_1 at gdn_out_q8_base + t*5120!
;
; Exact same 96B kernarg ABI as k_delta128_b4.asm & k_delta128_b4_fast.asm!
; Launch: block_x = 32, grid_x = 128 * 32 (4096), lds_bytes = 0
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 96, 0, 32, 0, 0x80
times (256 - 64) db 0

    ; tgid = t * 32 + hv (0..127)
    R4_S_AND_B32         3, S_TTMP9, R_IMM(31)      ; s3 = hv (0..31)
    R4_S_LSHR_B32        2, S_TTMP9, R_IMM(5)       ; s2 = t (0..3)

    ; Load kernarg pointers
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_q8, s[6:7]=qkv, s[8:9]=z
    R4_S_LOAD_B64        18, 0, 56                  ; s[18:19]=ssm_norm
    R4_S_WAIT_KMCNT      0

    ; Advance gdn_out_q8_base += t * 5120
    R4_S_MOV_B32_LIT     20, 5120
    R4_S_MUL_I32         20, 2, 20
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Advance qkv_conv_base += t * 32768 + 16384 + hv * 512
    R4_S_LSHL_B32        20, 2, R_IMM(15)           ; t * 32768
    R4_S_MOV_B32_LIT     21, 16384
    R4_S_ADD_CO_U32      20, 20, 21
    R4_S_LSHL_B32        22, 3, R_IMM(9)            ; hv * 512
    R4_S_ADD_CO_U32      20, 20, 22
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Advance z_base += t * 49152 + hv * 512
    R4_S_MOV_B32_LIT     20, 49152
    R4_S_MUL_I32         20, 2, 20
    R4_S_ADD_CO_U32      20, 20, 22
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; v1 = lane * 4
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0

    ; Load out[0..3] (v2..v5), ssm_norm[0..3] (v6..v9), z[0..3] (v10..v13)
    R4_GLOBAL_LOAD_B32   2, 1, 6, 0
    R4_GLOBAL_LOAD_B32   3, 1, 6, 128
    R4_GLOBAL_LOAD_B32   4, 1, 6, 256
    R4_GLOBAL_LOAD_B32   5, 1, 6, 384
    R4_GLOBAL_LOAD_B32   6, 1, 18, 0
    R4_GLOBAL_LOAD_B32   7, 1, 18, 128
    R4_GLOBAL_LOAD_B32   8, 1, 18, 256
    R4_GLOBAL_LOAD_B32   9, 1, 18, 384
    R4_GLOBAL_LOAD_B32   10, 1, 8, 0
    R4_GLOBAL_LOAD_B32   11, 1, 8, 128
    R4_GLOBAL_LOAD_B32   12, 1, 8, 256
    R4_GLOBAL_LOAD_B32   13, 1, 8, 384
    R4_S_WAIT_LOADCNT    0

    ; RMSNorm across all 128 V-dims of head hv (pure Wave32 DPP, 0 LDS!)
    R4_V_MUL_F32_E32     14, R_VSRC(2), 2
    R4_V_FMAC_F32_E32    14, R_VSRC(3), 3
    R4_V_FMAC_F32_E32    14, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    14, R_VSRC(5), 5
    R4_WAVE32_SUM_F32    14, 15
    R4_V_READFIRSTLANE_B32 31, 14
    R4_V_MOV_B32_E32     14, 31
    R4_V_MUL_F32_LIT     14, 0x3C000000, 14         ; * (1/128.0f)
    R4_V_ADD_F32_LIT     14, 0x358637BD, 14         ; + 1e-6f
    R4_V_RSQ_F32_E32     14, R_VSRC(14)

    ; y[c] = out[c] * rsq * ssm_norm[c] * sigmoid(z[c])
%assign _c 0
%rep 4
    R4_V_MUL_F32_E32     (2+_c), R_VSRC(2+_c), 14
    R4_V_MUL_F32_E32     (2+_c), R_VSRC(2+_c), (6+_c)
    R4_V_MUL_F32_LIT     (10+_c), 0xBFB8AA3B, (10+_c)
    R4_V_EXP_F32_E32     (10+_c), R_VSRC(10+_c)
    R4_V_ADD_F32_E32     (10+_c), R_F1, (10+_c)
    R4_V_RCP_F32_E32     (10+_c), R_VSRC(10+_c)
    R4_V_MUL_F32_E32     (2+_c), R_VSRC(2+_c), (10+_c)
%assign _c (_c + 1)
%endrep

    ; Inline Q8_1 quantization of all 4 blocks (j = 0..31, 32..63, 64..95, 96..127)
    R4_S_LSHL_B32        36, 3, R_IMM(7)            ; s36 = hv * 128
    R4_V_ADD_NC_U32_E32  15, 36, 0                  ; gid = hv*128 + lane
    WAVE32_QUANT_Q8_1    2, 15, 4, 16, 38
    R4_V_ADD_NC_U32_E32  15, R_IMM(32), 15
    WAVE32_QUANT_Q8_1    3, 15, 4, 16, 38
    R4_V_ADD_NC_U32_E32  15, R_IMM(32), 15
    WAVE32_QUANT_Q8_1    4, 15, 4, 16, 38
    R4_V_ADD_NC_U32_E32  15, R_IMM(32), 15
    WAVE32_QUANT_Q8_1    5, 15, 4, 16, 38

    R4_S_ENDPGM
