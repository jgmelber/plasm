; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_delta128_b6.asm - RDNA4 (gfx1201) VGPR-Resident 4/5/6-Token GDN
;
; Keeps each thread j's ENTIRE 128-float column S[0..127, j] in VGPRs v32..v159!
;   - Loads S_in ONCE from VRAM (60 MiB total)
;   - Runs n_tok (4, 5, or 6) tokens purely in VGPRs + LDS, storing S_out[t]
;     once per token for 0.000ms O(1) checkpoint rollback on ANY k in 0..5!
;
; Kernarg (128B):
;   +0x00: u64 gdn_out_q8_base (stride 5120B per token)
;   +0x08: u64 qkv_conv_base   (stride 32768B per token)
;   +0x10: u64 z_base          (stride 49152B per token: ACT_QKVZ + 32768)
;   +0x18: u64 ba_base         (stride 256B per token)
;   +0x20: u64 S_in            (float[32, 128, 128] in cur_slot)
;   +0x28: u64 dt_bias         (float[32])
;   +0x30: u64 ssm_a           (float[32])
;   +0x38: u64 ssm_norm        (float[128])
;   +0x40: u64 S_out[0]
;   +0x48: u64 S_out[1]
;   +0x50: u64 S_out[2]
;   +0x58: u64 S_out[3]
;   +0x60: u64 S_out[4]
;   +0x68: u64 S_out[5]
;   +0x70: u32 n_tok           (4, 5, or 6)
; Launch: block_x = 128, grid_x = 32 * 128, lds_bytes = 2048
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 128, 2048, 168, 0, 0x80
times (256 - 64) db 0

%macro LDS_SUM_128 2
    R4_V_MOV_B32_E32     22, R_VSRC(%1)
    R4_DS_STORE_B32      20, 22, 0x400
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_MOV_B32         20, R_IMM(64)
%%rlp:
    R4_V_CMP_GT_U32_E32  20, 0
    R4_S_AND_SAVEEXEC_B32 21, S_VCC_LO
    R4_S_CBRANCH_EXECZ   %%rskip
    R4_V_ADD_NC_U32_E32  21, 20, 0
    R4_V_LSHLREV_B32_E32 21, R_IMM(2), 21
    R4_DS_LOAD_B32       23, 21, 0x400
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     22, R_VSRC(22), 23
    R4_DS_STORE_B32      20, 22, 0x400
    R4_S_WAIT_DSCNT      0
%%rskip:
    R4_S_MOV_B32         S_EXEC_LO, 21
    R4_S_BARRIER
    R4_S_LSHR_B32        20, 20, R_IMM(1)
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%rlp
    R4_V_MOV_B32_E32     21, R_IMM(0)
    R4_DS_LOAD_B32       %2, 21, 0x400
    R4_S_WAIT_DSCNT      0
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = hv (0..31)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_q8, s[6:7]=qkv, s[8:9]=z, s[10:11]=ba
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=S_in, s[14:15]=dt_bias, s[16:17]=ssm_a, s[18:19]=ssm_norm
    R4_S_LOAD_B256       52, 0, 64                  ; s[52:59] = S_out[0..3]
    R4_S_LOAD_B128       60, 0, 96                  ; s[60:63] = S_out[4..5]
    R4_S_LOAD_B32        46, 0, 112                 ; s46 = n_tok (4, 5, or 6)
    R4_S_WAIT_KMCNT      0

    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 0            ; v20 = j * 4

    ; Advance S_in and S_out[0..5] to head hv: += hv * 65536
    R4_S_LSHL_B32        32, 2, R_IMM(16)
    R4_S_ADD_CO_U32      12, 12, 32
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      52, 52, 32
    R4_S_ADD_CO_CI_U32   53, 53, R_IMM(0)
    R4_S_ADD_CO_U32      54, 54, 32
    R4_S_ADD_CO_CI_U32   55, 55, R_IMM(0)
    R4_S_ADD_CO_U32      56, 56, 32
    R4_S_ADD_CO_CI_U32   57, 57, R_IMM(0)
    R4_S_ADD_CO_U32      58, 58, 32
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)
    R4_S_ADD_CO_U32      60, 60, 32
    R4_S_ADD_CO_CI_U32   61, 61, R_IMM(0)
    R4_S_ADD_CO_U32      62, 62, 32
    R4_S_ADD_CO_CI_U32   63, 63, R_IMM(0)
    R4_S_MOV_B32         44, 52                     ; s[44:45] = current S_out
    R4_S_MOV_B32         45, 53

    ; Load per-head dt_bias[hv] (s29) and ssm_a[hv] (s30) once
    R4_S_LSHL_B32        26, 2, R_IMM(2)
    R4_S_ADD_CO_U32      14, 14, 26
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 26
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_LOAD_B32        29, 14, 0
    R4_S_LOAD_B32        30, 16, 0
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LSHL_B32        23, 2, R_IMM(9)
    R4_S_ADD_CO_U32      8, 8, 23
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_AND_B32         22, 2, R_IMM(15)
    R4_S_LSHL_B32        50, 22, R_IMM(9)
    R4_S_WAIT_KMCNT      0

    ; Load ssm_norm[j] -> v28 AND load ENTIRE column S_in[0..127, j] -> v32..v159 ONCE!
    R4_GLOBAL_LOAD_B32   28, 20, 18, 0
%assign _i 0
%rep 128
    R4_GLOBAL_LOAD_B32   (32 + _i), 20, 12, (_i * 512)
%assign _i (_i + 1)
%endrep
    R4_S_WAIT_LOADCNT    0

    R4_S_MOV_B32         47, R_IMM(0)               ; t = 0..n_tok-1

.tok_loop:
    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 0            ; v20 = j * 4
    R4_V_MOV_B32_E32     9, R_IMM(0)                ; v9  = 0 (LDS base)

    ; 1. Load q[hk, j] and k[hk, j]
    R4_S_ADD_CO_U32      24, 6, 50
    R4_S_ADD_CO_CI_U32   25, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   1, 20, 24, 0
    R4_GLOBAL_LOAD_B32   2, 20, 24, 8192
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     3, R_VSRC(1), 1
    LDS_SUM_128          3, 4
    R4_V_ADD_F32_LIT     4, 0x358637BD, 4
    R4_V_RSQ_F32_E32     4, R_VSRC(4)
    R4_V_MUL_F32_LIT     4, 0x3DB504F3, 4
    R4_V_MUL_F32_E32     1, R_VSRC(1), 4
    R4_DS_STORE_B32      20, 1, 0x000

    R4_V_MUL_F32_E32     3, R_VSRC(2), 2
    LDS_SUM_128          3, 4
    R4_V_ADD_F32_LIT     4, 0x358637BD, 4
    R4_V_RSQ_F32_E32     4, R_VSRC(4)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 4
    R4_DS_STORE_B32      20, 2, 0x200
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 2. Compute g (v5), b (v6), load v[hv, j] (v7)
    R4_S_LOAD_B32        27, 10, 0
    R4_S_LOAD_B32        28, 10, 128
    R4_S_WAIT_KMCNT      0

    R4_V_MOV_B32_E32     6, 27
    R4_V_MUL_F32_LIT     6, 0xBFB8AA3B, 6
    R4_V_EXP_F32_E32     6, R_VSRC(6)
    R4_V_ADD_F32_E32     6, R_F1, 6
    R4_V_RCP_F32_E32     6, R_VSRC(6)

    R4_V_MOV_B32_E32     5, 28
    R4_V_ADD_F32_E32     5, 29, 5
    R4_V_MUL_F32_LIT     7, 0x3FB8AA3B, 5
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_LOG_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_LIT     7, 0x3F317218, 7
    R4_S_MOV_B32_LIT     31, 0x41A00000
    R4_V_CMP_LT_F32_E32  31, 5
    R4_V_CNDMASK_B32_E32 5, R_VSRC(7), 5
    R4_V_MUL_F32_E32     5, 30, 5
    R4_V_MUL_F32_LIT     5, 0x3FB8AA3B, 5
    R4_V_EXP_F32_E32     5, R_VSRC(5)

    R4_S_MOV_B32_LIT     31, 16384
    R4_S_ADD_CO_U32      31, 31, 23
    R4_S_ADD_CO_U32      24, 6, 31
    R4_S_ADD_CO_CI_U32   25, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   7, 20, 24, 0
    R4_S_WAIT_LOADCNT    0

    ; 3. Pass A (100% VGPR + LDS, ZERO VRAM!): S[i] *= g; kv_mem += S[i] * k_norm[i]
    R4_V_MOV_B32_E32     8, R_IMM(0)
%assign _i 0
%rep 32
    R4_DS_LOAD_B32       10, 9, (0x200 + (_i*4 + 0)*4)
    R4_DS_LOAD_B32       13, 9, (0x200 + (_i*4 + 1)*4)
    R4_DS_LOAD_B32       14, 9, (0x200 + (_i*4 + 2)*4)
    R4_DS_LOAD_B32       15, 9, (0x200 + (_i*4 + 3)*4)
    R4_S_WAIT_DSCNT      0
    R4_V_MUL_F32_E32     (32 + _i*4 + 0), R_VSRC(32 + _i*4 + 0), 5
    R4_V_FMAC_F32_E32    8, R_VSRC(32 + _i*4 + 0), 10
    R4_V_MUL_F32_E32     (32 + _i*4 + 1), R_VSRC(32 + _i*4 + 1), 5
    R4_V_FMAC_F32_E32    8, R_VSRC(32 + _i*4 + 1), 13
    R4_V_MUL_F32_E32     (32 + _i*4 + 2), R_VSRC(32 + _i*4 + 2), 5
    R4_V_FMAC_F32_E32    8, R_VSRC(32 + _i*4 + 2), 14
    R4_V_MUL_F32_E32     (32 + _i*4 + 3), R_VSRC(32 + _i*4 + 3), 5
    R4_V_FMAC_F32_E32    8, R_VSRC(32 + _i*4 + 3), 15
%assign _i (_i + 1)
%endrep

    ; delta = (v[j] - kv_mem) * b in v8
    R4_V_SUB_F32_E32     8, R_VSRC(7), 8
    R4_V_MUL_F32_E32     8, R_VSRC(8), 6

    ; 4. Pass B (100% VGPR + LDS + 1 store to S_out[t], ZERO VRAM reads!)
    R4_V_MOV_B32_E32     12, R_IMM(0)
%assign _i 0
%rep 32
    R4_DS_LOAD_B32       10, 9, (0x200 + (_i*4 + 0)*4)
    R4_DS_LOAD_B32       13, 9, (0x200 + (_i*4 + 1)*4)
    R4_DS_LOAD_B32       14, 9, (0x200 + (_i*4 + 2)*4)
    R4_DS_LOAD_B32       15, 9, (0x200 + (_i*4 + 3)*4)
    R4_DS_LOAD_B32       24, 9, (0x000 + (_i*4 + 0)*4)
    R4_DS_LOAD_B32       25, 9, (0x000 + (_i*4 + 1)*4)
    R4_DS_LOAD_B32       26, 9, (0x000 + (_i*4 + 2)*4)
    R4_DS_LOAD_B32       27, 9, (0x000 + (_i*4 + 3)*4)
    R4_S_WAIT_DSCNT      0

    R4_V_FMAC_F32_E32    (32 + _i*4 + 0), R_VSRC(10), 8
    R4_GLOBAL_STORE_B32  20, (32 + _i*4 + 0), 44, ((_i*4 + 0)*512)
    R4_V_FMAC_F32_E32    12, R_VSRC(32 + _i*4 + 0), 24

    R4_V_FMAC_F32_E32    (32 + _i*4 + 1), R_VSRC(13), 8
    R4_GLOBAL_STORE_B32  20, (32 + _i*4 + 1), 44, ((_i*4 + 1)*512)
    R4_V_FMAC_F32_E32    12, R_VSRC(32 + _i*4 + 1), 25

    R4_V_FMAC_F32_E32    (32 + _i*4 + 2), R_VSRC(14), 8
    R4_GLOBAL_STORE_B32  20, (32 + _i*4 + 2), 44, ((_i*4 + 2)*512)
    R4_V_FMAC_F32_E32    12, R_VSRC(32 + _i*4 + 2), 26

    R4_V_FMAC_F32_E32    (32 + _i*4 + 3), R_VSRC(15), 8
    R4_GLOBAL_STORE_B32  20, (32 + _i*4 + 3), 44, ((_i*4 + 3)*512)
    R4_V_FMAC_F32_E32    12, R_VSRC(32 + _i*4 + 3), 27
%assign _i (_i + 1)
%endrep

    ; 5. RMSNorm(out, ssm_norm) * sigmoid(z[hv, j]) -> fused Q8_1!
    R4_V_MUL_F32_E32     3, R_VSRC(12), 12
    LDS_SUM_128          3, 4
    R4_V_MUL_F32_LIT     4, 0x3C000000, 4
    R4_V_ADD_F32_LIT     4, 0x358637BD, 4
    R4_V_RSQ_F32_E32     4, R_VSRC(4)

    R4_GLOBAL_LOAD_B32   15, 20, 8, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     12, R_VSRC(12), 4
    R4_V_MUL_F32_E32     12, R_VSRC(12), 28

    R4_V_MUL_F32_LIT     15, 0xBFB8AA3B, 15
    R4_V_EXP_F32_E32     15, R_VSRC(15)
    R4_V_ADD_F32_E32     15, R_F1, 15
    R4_V_RCP_F32_E32     15, R_VSRC(15)
    R4_V_MUL_F32_E32     12, R_VSRC(12), 15

    R4_S_LSHL_B32        36, 2, R_IMM(7)
    R4_V_ADD_NC_U32_E32  1, 36, 0
    WAVE32_QUANT_Q8_1    12, 1, 4, 16, 38

    ; Rotate S_out[0..5] and advance token pointers
    R4_S_MOV_B32         44, 54
    R4_S_MOV_B32         45, 55
    R4_S_MOV_B32         54, 56
    R4_S_MOV_B32         55, 57
    R4_S_MOV_B32         56, 58
    R4_S_MOV_B32         57, 59
    R4_S_MOV_B32         58, 60
    R4_S_MOV_B32         59, 61
    R4_S_MOV_B32         60, 62
    R4_S_MOV_B32         61, 63
    R4_S_MOV_B32_LIT     31, 5120
    R4_S_ADD_CO_U32      4, 4, 31
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_MOV_B32_LIT     31, 32768
    R4_S_ADD_CO_U32      6, 6, 31
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_MOV_B32_LIT     31, 49152
    R4_S_ADD_CO_U32      8, 8, 31
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_MOV_B32_LIT     31, 256
    R4_S_ADD_CO_U32      10, 10, 31
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_ADD_CO_U32      47, 47, R_IMM(1)
    R4_S_CMP_LT_U32      47, 46
    R4_S_CBRANCH_SCC1    .tok_loop
    R4_S_ENDPGM
