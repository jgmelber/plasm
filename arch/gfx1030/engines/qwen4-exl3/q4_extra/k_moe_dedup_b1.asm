; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/q4_extra/k_moe_dedup_b1.asm - RDNA4 (gfx1201) B=1 MoE Dedup (1 Wave32)
;
; Copies topk_ids[0..7] -> uniq_ids[0..7], sets uniq_mask[0..7] = 1,
; uniq_slots[0..7] = 0..7, and fills uniq_ids[8..63] = 0xFFFFFFFF!
;
; Kernarg (32B): { u64 topk_ids, u64 uniq_ids, u64 uniq_mask, u64 uniq_slots }
; Launch: block_x = 32, grid_x = 32, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=topk_ids, s[6:7]=u_ids, s[8:9]=u_mask, s[10:11]=u_slots
    R4_S_WAIT_KMCNT      0

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = lane * 4
    R4_V_MOV_B32_E32     2, R_NEG(1)                ; v2 = 0xFFFFFFFF (sentinel)
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = 0 (mask)
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = 0 (slots)

    ; Store upper 32 entries (32..63) as sentinel/zero
    R4_GLOBAL_STORE_B32  1, 2, 6, 128
    R4_GLOBAL_STORE_B32  1, 3, 8, 128
    R4_GLOBAL_STORE_B32  1, 4, 10, 128

    ; Lanes 0..7 load topk_ids[lane] and set mask=1, slot=lane
    R4_V_CMP_GT_U32_E32  R_IMM(8), 0                ; vcc = (lane < 8)
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_GLOBAL_LOAD_B32   2, 1, 4, 0
    R4_V_MOV_B32_E32     3, R_IMM(1)
    R4_V_MOV_B32_E32     4, R_VSRC(0)
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 14

    ; Store lower 32 entries (0..31)
    R4_GLOBAL_STORE_B32  1, 2, 6, 0
    R4_GLOBAL_STORE_B32  1, 3, 8, 0
    R4_GLOBAL_STORE_B32  1, 4, 10, 0
    R4_S_ENDPGM
