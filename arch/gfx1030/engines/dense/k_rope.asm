; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1030/engines/dense/k_rope.asm - RDNA4 (gfx1201) Rotary Position Embedding
;
; NeoX half-split RoPE for x[n_heads, head_dim] at position `pos`:
;   angle = pos * exp2((-i / half) * log2_theta),  turns = angle / (2*pi)
;   y[h, i]        = x[h, i]*cos(turns) - x[h, i+half]*sin(turns)
;   y[h, i + half] = x[h, i]*sin(turns) + x[h, i+half]*cos(turns)
; Kernarg (32 bytes):
;   +0x00 : u64 y          (float[n_heads * head_dim])
;   +0x08 : u64 x          (float[n_heads * head_dim])
;   +0x10 : u32 pos
;   +0x14 : u32 head_dim   (even)
;   +0x18 : f32 log2_theta (e.g. log2(10000.0) or log2(500000.0))
;   +0x1C : u32 n_heads
; Launch: block_x = 64, grid_x = n_heads * 64 (1 workgroup per head), lds = 0
; ============================================================================

bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

; Entry: s[0:1] = kernarg_ptr, ttmp9 = h (tgid_x), v0 = tid_x (0..63)
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = workgroup_id_x
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=x, s8=pos, s9=head_dim, s10=log2_theta, s11=n_heads
    R4_S_WAIT_KMCNT      0

    ; half = head_dim >> 1; half_bytes = half << 2; head_bytes = head_dim << 2
    R4_S_LSHR_B32        12, 9, R_IMM(1)            ; s12 = half
    R4_S_LSHL_B32        13, 12, R_IMM(2)           ; s13 = half_bytes
    R4_S_LSHL_B32        14, 9, R_IMM(2)            ; s14 = head_bytes
    R4_S_MUL_I32         15, 2, 14                  ; s15 = h * head_bytes

    ; Advance y and x to head h
    R4_S_ADD_CO_U32      4, 4, 15
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 15
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Precompute inv_half = 1.0f / float(half) in v11, float(pos) in v12
    R4_V_CVT_F32_U32_E32 11, 12
    R4_V_RCP_F32_E32     11, R_VSRC(11)
    R4_V_CVT_F32_U32_E32 12, 8

    R4_V_MOV_B32_E32     2, R_VSRC(0)               ; v2 = i = tid_x
.loop:
    R4_V_CMP_GT_U32_E32  12, 2                      ; vcc_lo = (half > i)
    R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    ; Byte offsets: v1 = i*4, v13 = (i + half)*4
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 2
    R4_V_ADD_NC_U32_E32  13, 13, 1

    ; Load x0 = x[h, i], x1 = x[h, i+half]
    R4_GLOBAL_LOAD_B32   7, 1, 6, 0
    R4_GLOBAL_LOAD_B32   8, 13, 6, 0

    ; turns = (pos * exp2((-float(i)/half) * log2_theta)) * (1/(2*pi))
    R4_V_CVT_F32_U32_E32 3, R_VSRC(2)
    R4_V_MUL_F32_E32     3, R_VSRC(3), 11           ; i / half
    R4_V_MUL_F32_E32     3, R_FN1, 3                ; -i / half
    R4_V_MUL_F32_E32     3, 10, 3                   ; (-i / half) * log2_theta
    R4_V_EXP_F32_E32     3, R_VSRC(3)               ; theta^(-i / half)
    R4_V_MUL_F32_E32     3, R_VSRC(3), 12           ; angle (radians)
    R4_V_MUL_F32_E32     3, R_INV2PI, 3             ; turns = angle / (2*pi)
    R4_V_COS_F32_E32     5, R_VSRC(3)               ; v5 = cos
    R4_V_SIN_F32_E32     6, R_VSRC(3)               ; v6 = sin

    R4_S_WAIT_LOADCNT    0

    ; y0 = x0*cos - x1*sin
    R4_V_MUL_F32_E32     9, R_VSRC(7), 5
    R4_V_MUL_F32_E32     10, R_VSRC(8), 6
    R4_V_SUB_F32_E32     9, R_VSRC(9), 10

    ; y1 = x0*sin + x1*cos
    R4_V_MUL_F32_E32     10, R_VSRC(7), 6
    R4_V_FMAC_F32_E32    10, R_VSRC(8), 5

    R4_GLOBAL_STORE_B32  1, 9, 4, 0
    R4_GLOBAL_STORE_B32  13, 10, 4, 0

    R4_V_ADD_NC_U32_E32  2, R_IMM(64), 2            ; i += 64
    R4_S_MOV_B32         S_EXEC_LO, 16
    R4_S_BRANCH          .loop
.done:
    R4_S_MOV_B32         S_EXEC_LO, 16
    R4_S_ENDPGM
