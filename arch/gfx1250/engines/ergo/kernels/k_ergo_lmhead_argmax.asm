; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ergo/kernels/k_ergo_lmhead_argmax.asm - Ergo Raw FP32 Local Argmax (No Softcap)
;
; Computes Wave32 argmax over TP4-sharded vocab (65536 F32 logits/GPU, exact
; multiple of 128) using B128 loads (128 logits/iter, 512 iters -> ~2 us).
;
; Kernarg (32B):
;   +0x00: u64 out_val      (f32[B])
;   +0x08: u64 out_idx      (u32[B]: global token ID = vocab_offset + local_idx)
;   +0x10: u64 logits_in    (f32[B, vocab_local])
;   +0x18: u32 vocab_local  (65536, multiple of 128)
;   +0x1C: u32 vocab_offset (tp_rank * 65536)
; Launch: block_x = 32, grid_x = B * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_val, s[6:7]=out_idx, s[8:9]=logits, s10=vloc, s11=voff
    R4_S_WAIT_KMCNT      0

    ; Advance logits_in by tok * vocab_local * 4
    R4_S_MUL_I32         12, 2, 10
    R4_S_LSHL_B32        12, 12, R_IMM(2)
    R4_S_ADD_CO_U32      8, 8, 12
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_LSHR_B32        13, 10, R_IMM(7)           ; n_chunks = vocab_local / 128
    R4_S_MOV_B32_LIT     14, 512                    ; 128 * 4B
    R4_S_MOV_B32_LIT     15, 128

    R4_V_MOV_B32_LIT     2, 0xF149F2CA              ; best_val = -1e30f
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; best_idx = 0
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = lane * 4 (base idx)
    R4_V_LSHLREV_B32_E32 8, R_IMM(4), 0             ; v8 = lane * 16 (B128 byte off)

.chunk_lp:
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B128  4, 8, 8, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_CMP_GT_F32_E32  R_VSRC(4), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 4
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 1

    R4_V_ADD_NC_U32_E32  9, R_IMM(1), 1
    R4_V_CMP_GT_F32_E32  R_VSRC(5), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 5
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 9

    R4_V_ADD_NC_U32_E32  9, R_IMM(2), 1
    R4_V_CMP_GT_F32_E32  R_VSRC(6), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 6
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 9

    R4_V_ADD_NC_U32_E32  9, R_IMM(3), 1
    R4_V_CMP_GT_F32_E32  R_VSRC(7), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 7
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 9

    R4_V_ADD_NC_U32_E32  1, 15, 1
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_SUB_CO_U32      13, 13, R_IMM(1)
    R4_S_CMP_EQ_U32      13, R_IMM(0)
    R4_S_CBRANCH_SCC0    .chunk_lp

    ; Wave32 XOR bpermute argmax
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     10, R_IMM(_xor), 0
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 10
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_BPERMUTE_B32   11, 10, 2                  ; peer_val
    R4_DS_BPERMUTE_B32   12, 10, 3                  ; peer_idx
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(11), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 11
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 12
    %assign _xor _xor >> 1
    %endrep

    ; Lane 0 stores (best_val, vocab_offset + best_idx)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_ADD_NC_U32_E32  3, 11, 3                   ; global_idx = vocab_offset + best_idx
    R4_S_LSHL_B32        12, 2, R_IMM(2)            ; tok * 4
    R4_V_MOV_B32_E32     1, 12
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  1, 2, 4, 0
    R4_GLOBAL_STORE_B32  1, 3, 6, 0
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
