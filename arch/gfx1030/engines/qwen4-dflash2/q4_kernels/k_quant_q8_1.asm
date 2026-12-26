; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_quant_q8_1.asm - RDNA4 (gfx1201) FP32 -> Q8_1 Quantizer
;
; Output block layout (40 bytes / 32 elements, 8-byte aligned):
;   +0x00: float d          (amax / 127.0f)
;   +0x04: float s          (d * sum(q[0..31]) for Q4_K/Q5_K min correction)
;   +0x08: int8  qs[32]     (8 packed dwords)
;
; Kernarg (24B): { u64 out_q8_1, u64 in_f32, u32 K } (K % 32 == 0)
; Launch: block_x = 32, grid_x = K (1 Wave32 per 32-element block)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 24, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = block index (0 .. K/32 - 1)
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=out_q8_1, s[6:7]=in_f32
    R4_S_WAIT_KMCNT      0

    ; in_ptr = in_f32 + blk * 128
    R4_S_LSHL_B32        10, 2, R_IMM(7)
    R4_S_ADD_CO_U32      6, 6, 10
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; out_ptr = out_q8_1 + blk * 40
    R4_S_MUL_I32         10, 2, R_IMM(40)
    R4_S_ADD_CO_U32      4, 4, 10
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Load x[lane]
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0             ; v3 = lane * 4
    R4_GLOBAL_LOAD_B32   1, 3, 6, 0                 ; v1 = x[lane]
    R4_S_WAIT_LOADCNT    0

    ; amax = max_lane(|x[lane]|)
    R4_S_MOV_B32_LIT     12, 0x7FFFFFFF
    R4_V_AND_B32_E32     2, 12, 1                   ; v2 = |x[lane]|
%assign _stride 16
%rep 5
    R4_V_XOR_B32_E32     8, R_IMM(_stride), 0
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 8
    R4_DS_BPERMUTE_B32   9, 8, 2
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 2, R_VSRC(2), 9
%assign _stride (_stride >> 1)
%endrep

    ; d = amax / 127.0f; inv_d = (amax > 0) ? (127.0f / amax) : 0.0f
    R4_V_MUL_F32_LIT     16, 0x3C010204, 2          ; v16 = d = amax * (1/127)
    R4_V_RCP_F32_E32     4, R_VSRC(2)               ; 1 / amax
    R4_V_MUL_F32_LIT     4, 0x42FE0000, 4           ; 127.0f / amax
    R4_V_CMP_LT_F32_E32  R_IMM(0), 2                ; 0.0f < amax
    R4_V_CNDMASK_B32_E32 4, R_IMM(0), 4             ; v4 = inv_d

    ; q = clamp(rndne(x * inv_d), -127, 127)
    R4_V_MUL_F32_E32     5, R_VSRC(1), 4
    R4_V_RNDNE_F32_E32   5, R_VSRC(5)
    R4_S_MOV_B32_LIT     13, 0x42FE0000             ; +127.0f
    R4_S_MOV_B32_LIT     14, 0xC2FE0000             ; -127.0f
    R4_V_MIN_NUM_F32_E32 5, 13, 5
    R4_V_MAX_NUM_F32_E32 5, 14, 5
    R4_V_CVT_I32_F32_E32 6, R_VSRC(5)               ; v6 = q_i (int32 in [-127, 127])

    ; s = d * sum(q_i)
    R4_V_MOV_B32_E32     7, R_VSRC(5)               ; v7 = float(q_i)
%assign _stride 16
%rep 5
    R4_V_XOR_B32_E32     8, R_IMM(_stride), 0
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 8
    R4_DS_BPERMUTE_B32   9, 8, 7
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     7, R_VSRC(7), 9
%assign _stride (_stride >> 1)
%endrep
    R4_V_MUL_F32_E32     17, R_VSRC(16), 7          ; v17 = s = d * sum(q)

    ; Pack 4 bytes per dword into lanes 0..7 via ds_bpermute_b32
    R4_S_MOV_B32_LIT     15, 0xFF
    R4_V_AND_B32_E32     6, 15, 6                   ; v6 = q_i & 0xFF
    R4_V_LSHLREV_B32_E32 8, R_IMM(4), 0             ; (lane*4 + 0) * 4
    R4_V_ADD_NC_U32_E32  9, R_IMM(4), 8             ; (lane*4 + 1) * 4
    R4_V_ADD_NC_U32_E32  10, R_IMM(8), 8            ; (lane*4 + 2) * 4
    R4_V_ADD_NC_U32_E32  11, R_IMM(12), 8           ; (lane*4 + 3) * 4
    R4_DS_BPERMUTE_B32   12, 8, 6
    R4_DS_BPERMUTE_B32   13, 9, 6
    R4_DS_BPERMUTE_B32   14, 10, 6
    R4_DS_BPERMUTE_B32   15, 11, 6
    R4_S_WAIT_DSCNT      0

    R4_V_LSHLREV_B32_E32 13, R_IMM(8), 13
    R4_V_OR_B32_E32      12, R_VSRC(12), 13
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 14
    R4_V_OR_B32_E32      12, R_VSRC(12), 14
    R4_V_LSHLREV_B32_E32 15, R_IMM(24), 15
    R4_V_OR_B32_E32      12, R_VSRC(12), 15         ; v12 = packed 4 int8 bytes

    ; Lanes 0..7 store qs[0..31] at +8; lane 0 stores d (+0) and s (+4)
    R4_V_CMP_GT_U32_E32  R_IMM(8), 0                ; lane < 8
    R4_S_AND_SAVEEXEC_B32 18, S_VCC_LO
    R4_GLOBAL_STORE_B32  3, 12, 4, 8                ; out[8 + lane*4] = packed4

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0                ; lane == 0
    R4_S_AND_SAVEEXEC_B32 18, S_VCC_LO
    R4_GLOBAL_STORE_B32  3, 16, 4, 0                ; out[0] = d
    R4_GLOBAL_STORE_B32  3, 17, 4, 4                ; out[4] = s
    R4_S_ENDPGM
