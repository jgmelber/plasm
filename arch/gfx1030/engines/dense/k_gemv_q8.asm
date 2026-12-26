; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1030/engines/dense/k_gemv_q8.asm - RDNA4 (gfx1201) Q8_0 Matrix-Vector Mul
;
; Computes: y[row] = sum_{j=0..K-1} W_q8[row, j] * x[j]
; Kernarg (32 bytes):
;   +0x00 : u64 y     (float[M])
;   +0x08 : u64 W_q8  (M rows of (K/32)*34 bytes)
;   +0x10 : u64 x     (float[K])
;   +0x18 : u32 M
;   +0x1C : u32 K     (multiple of 32)
; Launch: block_x = 32, grid_x = M * 32 (1 wave32 per output row), lds_bytes = 0
; ============================================================================

bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

; Entry: s[0:1] = kernarg_ptr, ttmp9 = row (tgid_x), v0 = lane (0..31)
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = workgroup_id_x
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W_q8, s[8:9]=x, s10=M, s11=K
    R4_S_WAIT_KMCNT      0

    ; n_blocks = K >> 5; row_bytes = n_blocks * 34; W_row = W_q8 + row * row_bytes
    R4_S_LSHR_B32        12, 11, R_IMM(5)           ; s12 = n_blocks
    R4_S_MUL_I32         13, 12, R_IMM(34)          ; s13 = row_bytes
    R4_S_MUL_I32         14, 2, 13                  ; s14 = row * row_bytes
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MOV_B32         15, R_IMM(0)               ; s15 = block idx b = 0
    R4_S_MOV_B32_LIT     16, 128                    ; s16 = 32 * 4 bytes per block of x
    R4_V_MOV_B32_E32     1, R_IMM(0)                ; v1 = acc = 0.0f
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = 0 (offset for d)
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0             ; v3 = lane * 4 (offset in x block)

.blk_loop:
    R4_GLOBAL_LOAD_U16   4, 2, 6, 0                 ; v4 = d (fp16)
    R4_GLOBAL_LOAD_I8    5, 0, 6, 2                 ; v5 = qs[lane] (i8)
    R4_GLOBAL_LOAD_B32   6, 3, 8, 0                 ; v6 = x[b*32 + lane]
    R4_S_WAIT_LOADCNT    0

    R4_V_CVT_F32_F16_E32 4, R_VSRC(4)               ; v4 = float(d)
    R4_V_CVT_F32_I32_E32 5, R_VSRC(5)               ; v5 = float(q)
    R4_V_MUL_F32_E32     5, R_VSRC(5), 4            ; v5 = q * d
    R4_V_FMAC_F32_E32    1, R_VSRC(5), 6            ; v1 += (q * d) * x

    ; Advance W_ptr += 34, x_ptr += 128
    R4_S_ADD_CO_U32      6, 6, R_IMM(34)
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC1    .blk_loop

    ; Wave32 butterfly reduction via ds_bpermute_b32 (stride = 16, 8, 4, 2, 1)
%assign _stride 16
%rep 5
    R4_V_XOR_B32_E32     7, R_IMM(_stride), 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 1
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 8
%assign _stride (_stride >> 1)
%endrep

    ; Lane 0 stores y[row] = v1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        17, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  2, 1, 4, 0
    R4_S_ENDPGM
