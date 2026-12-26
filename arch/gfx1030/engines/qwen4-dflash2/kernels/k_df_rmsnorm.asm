; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/kernels/k_df_rmsnorm.asm - RDNA4 (gfx1201) Batched RMSNorm (D=2048)
; Computes y[b, c] = x[b, c] * rsqrt(mean(x[b]^2) + 1e-6) * w[c]
; Optional fused Q8_1 quantization to out_q8 (if out_q8 != 0, writes BOTH F32 & Q8_1).
;
; Kernarg (40B):
;   +0x00: u64 out_f32    (float[B, 2048])
;   +0x08: u64 in_f32     (float[B, 2048])
;   +0x10: u64 weight     (float[2048])
;   +0x18: u64 out_q8     (optional Q8_1[B, 2048], 0 = skip)
;   +0x20: u32 B
;   +0x24: u32 eps_f32    (0x358637BD = 1e-6f)
; Launch: block_x = 256, grid_x = B * 256, lds_bytes = 32 (8 waves x 4B)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 40, 32, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row b (0..B-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_f32, s[6:7]=in_f32, s[8:9]=weight, s[10:11]=out_q8
    R4_S_LOAD_B64        12, 0, 32                  ; s12=B, s13=eps
    R4_S_WAIT_KMCNT      0

    ; Row byte offset for F32 = b * 8192 (b << 13)
    R4_S_LSHL_B32        14, 2, R_IMM(13)
    R4_S_ADD_CO_U32      4, 4, 14
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Row base element index for Q8_1 = b * 2048 (b << 11)
    R4_S_LSHL_B32        15, 2, R_IMM(11)

    ; Load 8 floats per thread (tid + k*256 for k=0..7) into v[2..9], accumulate sum-of-squares in v1
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 0            ; v10 = tid * 4
    R4_GLOBAL_LOAD_B32   2, 10, 6, 0
    R4_GLOBAL_LOAD_B32   3, 10, 6, 1024
    R4_GLOBAL_LOAD_B32   4, 10, 6, 2048
    R4_GLOBAL_LOAD_B32   5, 10, 6, 3072
    R4_GLOBAL_LOAD_B32   6, 10, 6, 4096
    R4_GLOBAL_LOAD_B32   7, 10, 6, 5120
    R4_GLOBAL_LOAD_B32   8, 10, 6, 6144
    R4_GLOBAL_LOAD_B32   9, 10, 6, 7168
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     1, R_VSRC(2), 2
    R4_V_FMAC_F32_E32    1, R_VSRC(3), 3
    R4_V_FMAC_F32_E32    1, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    1, R_VSRC(5), 5
    R4_V_FMAC_F32_E32    1, R_VSRC(6), 6
    R4_V_FMAC_F32_E32    1, R_VSRC(7), 7
    R4_V_FMAC_F32_E32    1, R_VSRC(8), 8
    R4_V_FMAC_F32_E32    1, R_VSRC(9), 9

    ; Wave32 reduction of v1
    R4_V_ADD_F32_DPP     1, 1, 1, 0x00B1
    R4_V_ADD_F32_DPP     1, 1, 1, 0x004E
    R4_V_ADD_F32_DPP     1, 1, 1, 0x0164
    R4_V_ADD_F32_DPP     1, 1, 1, 0x0168
    R4_V_MOV_B32_E32     11, R_IMM(64)
    R4_DS_BPERMUTE_B32   12, 11, 1
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 12

    ; Lane 0 of each wave writes partial sum to LDS[wave_id * 4]
    R4_V_LSHRREV_B32_E32 11, R_IMM(5), 0            ; wave_id (0..7)
    R4_V_LSHLREV_B32_E32 11, R_IMM(2), 11           ; wave_id * 4
    R4_V_AND_B32_E32     12, R_IMM(31), 0           ; lane
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 12
    R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
    R4_DS_STORE_B32      11, 1, 0
    R4_S_MOV_B32         S_EXEC_LO, 16
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; All threads read all 8 LDS partials and sum -> v1 = total sum-of-squares
    R4_V_MOV_B32_E32     11, R_IMM(0)
    R4_DS_LOAD_B32       1, 11, 0
    R4_DS_LOAD_B32       12, 11, 4
    R4_DS_LOAD_B32       13, 11, 8
    R4_DS_LOAD_B32       14, 11, 12
    R4_DS_LOAD_B32       15, 11, 16
    R4_DS_LOAD_B32       16, 11, 20
    R4_DS_LOAD_B32       17, 11, 24
    R4_DS_LOAD_B32       18, 11, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 12
    R4_V_ADD_F32_E32     13, R_VSRC(13), 14
    R4_V_ADD_F32_E32     15, R_VSRC(15), 16
    R4_V_ADD_F32_E32     17, R_VSRC(17), 18
    R4_V_ADD_F32_E32     1, R_VSRC(1), 13
    R4_V_ADD_F32_E32     15, R_VSRC(15), 17
    R4_V_ADD_F32_E32     1, R_VSRC(1), 15

    ; inv_rms = rsqrt(sum * (1/2048.0f) + eps) -> v1
    R4_V_MUL_F32_LIT     1, 0x3A000000, 1           ; * 1/2048.0f
    R4_V_ADD_F32_E32     1, 13, 1                   ; + eps
    R4_V_RSQ_F32_E32     1, R_VSRC(1)               ; v1 = inv_rms

    ; Check if out_q8 != 0
    R4_S_OR_B32          17, 10, 11                 ; s17 = out_q8_lo | out_q8_hi

    ; Process 8 chunks (k = 0..7): load weight, scale, store F32, optionally quantize Q8_1
%assign _k 0
%rep 8
    R4_GLOBAL_LOAD_B32   12, 10, 8, (_k * 1024)
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     (2 + _k), R_VSRC(2 + _k), 1
    R4_V_MUL_F32_E32     (2 + _k), R_VSRC(2 + _k), 12
    R4_GLOBAL_STORE_B32  10, (2 + _k), 4, (_k * 1024)
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_q8_%[_k]
    R4_S_MOV_B32_LIT     18, (_k * 256)
    R4_S_ADD_CO_U32      18, 15, 18                 ; b*2048 + k*256
    R4_V_ADD_NC_U32_E32  13, 18, 0                  ; gid = b*2048 + k*256 + tid
    WAVE32_QUANT_Q8_1    (2 + _k), 13, 10, 14, 20
.skip_q8_%[_k]:
%assign _k (_k + 1)
%endrep

    R4_S_ENDPGM
