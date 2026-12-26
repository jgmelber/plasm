; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; minimax_m31/kernels/k_moe_dn_accum_mxfp4.asm
; gfx1250 GPU-Indirect EP4/EP8 Routed Experts Down + Weighted Accumulate (OCP MXFP4)
;
; For each output row m = tgid_x (0..6143):
;   Loops slot = 0..3:
;     e = local_ids[slot]; if e >= MM_EXPERTS_PER_GPU (unsigned, rejects -1): skip
;     total += local_w[slot] * dot(dequant_mxfp4(W_down[e, m]), h_in[slot, :])
;   If any local expert was active: y_io[m] += total (RMW into shared expert partial).
;   If zero local experts active on this GPU: exits immediately without touching y_io!
;
; Kernarg (48B):
;   +0x00: u64 y_io      (act[6144], read-modify-write += routed experts)
;   +0x08: u64 W_down    (u8[experts, 6144, 1536])
;   +0x10: u64 S_down    (u8[experts, 6144, 96])
;   +0x18: u64 h_in      (act[4, 3072])
;   +0x20: u64 local_ids (i32[4])
;   +0x28: u64 local_w   (f32[4])
; Launch: block_x = 32, grid_x = 6144 * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "kernels/prefill.inc"
%include "minimax_parallel.inc"

%define MX_BITS 4
%include "kernels/mx_dot.inc"
GFX1250_KERNEL_DESC 256, 48, 0, MX_VGPRS, 0, 0x80
times (256 - 64) db 0

    MM_ROW_ID
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B128       12, 0, 32
    R4_S_WAIT_KMCNT      0
    MM_ADVANCE MM_ROW_BYTES, 4
    MM_ADVANCE MM_MOE_BYTES, 10
    MM_ADVANCE MM_ROUTE_BYTES, 12, 14

    R4_S_MOV_B32_LIT     16, 6144
    R4_S_CMP_LT_U32      2, 16
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

    ; Read all four slot IDs and the corresponding routing weights once.
    R4_S_LOAD_B128       32, 12, 0
    R4_S_LOAD_B128       36, 14, 0
    R4_S_WAIT_KMCNT      0
    R4_V_MOV_B32_E32     13, R_IMM(0)     ; weighted sum across active slots
    R4_S_MOV_B32         40, R_IMM(0)     ; number of local experts
    R4_S_MOV_B32_LIT     28, 0x900000     ; bytes per expert (packed weights)
    R4_S_MOV_B32_LIT     29, 0x090000     ; bytes per expert (scales)
    R4_S_MOV_B32_LIT     30, 3072*ACT_BYTES       ; bytes per activation slot
    R4_S_MOV_B32_LIT     16, 1536
    R4_S_MUL_I32         16, 2, 16
    R4_S_ADD_CO_U32      42, 6, 16
    R4_S_ADD_CO_CI_U32   43, 7, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 96
    R4_S_MUL_I32         16, 2, 16
    R4_S_ADD_CO_U32      44, 8, 16
    R4_S_ADD_CO_CI_U32   45, 9, R_IMM(0)

    ; MX_DOT takes s[6:11] as advancing weight, scale and input pointers.
    ; Preserve the row bases and next activation slot across iterations.
    R4_S_MOV_B32         46, 10
    R4_S_MOV_B32         47, 11
    R4_S_MOV_B32         31, R_IMM(4)
.slot_lp:
    R4_S_CMP_LT_U32      32, R_IMM(MM_EXPERTS_PER_GPU)
    R4_S_CBRANCH_SCC0    .slot_next
    R4_S_MUL_I32         17, 32, 28
    R4_S_ADD_CO_U32      6, 42, 17
    R4_S_ADD_CO_CI_U32   7, 43, R_IMM(0)
    R4_S_MUL_I32         17, 32, 29
    R4_S_ADD_CO_U32      8, 44, 17
    R4_S_ADD_CO_CI_U32   9, 45, R_IMM(0)
    R4_S_MOV_B32         10, 46
    R4_S_MOV_B32         11, 47
    R4_S_MOV_B32_LIT     13, 3072
    MX_DOT
    R4_V_FMAC_F32_E32    13, 36, 1
    R4_S_ADD_CO_U32      40, 40, R_IMM(1)
.slot_next:
    %assign i 0
    %rep 3
        R4_S_MOV_B32 32+i, 33+i
        R4_S_MOV_B32 36+i, 37+i
        %assign i i+1
    %endrep
    R4_S_ADD_CO_U32      46, 46, 30
    R4_S_ADD_CO_CI_U32   47, 47, R_IMM(0)
    R4_S_SUB_CO_U32      31, 31, R_IMM(1)
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC0    .slot_lp
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_LSHL_B32        18, 2, R_IMM(ACT_SHIFT)
    R4_S_ADD_CO_U32      4, 4, 18
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    ACT_LOAD 3, 2, 4, 0
    R4_S_WAIT_LOADCNT 0
    ACT_WIDEN 3
    R4_V_ADD_F32_E32     1, R_VSRC(13), 3
    ACT_STORE 2, 1, 4, 0
.done:
    R4_S_ENDPGM
