; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_argmax.asm - gfx1250-strict Exact F32 Argmax
;
; Finds argmax over logits_f32[0..N-1] (N = 154880) in 1 WG of 256 threads.
; Writes winning token ID (u32) to tok_out[0].
;
; Kernarg (24B):
;   +0x00: u64 tok_out     (u32[1])
;   +0x08: u64 logits_in   (f32[N])
;   +0x10: u32 N           (154880)
;   +0x14: u32 _pad
; Launch: block_x = 256, grid_x = 256, lds_bytes = 64
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 24, 64, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=tok_out, s[6:7]=logits, s8=N
    R4_S_WAIT_KMCNT      0

    R4_V_MOV_B32_LIT     1, 0xFF7FFFFF              ; v1 = best_val = -FLT_MAX
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = best_idx = 0
    R4_V_MOV_B32_E32     3, R_VSRC(0)               ; v3 = idx = tid
    R4_S_MOV_B32_LIT     10, 256

.lp:
    R4_V_CMP_GT_U32_E32  8, 3                       ; N > idx
    R4_S_AND_SAVEEXEC_B32 11, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .lp_end
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 3
    R4_GLOBAL_LOAD_B32   5, 4, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_GT_F32_E32  R_VSRC(5), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 5
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 3
    R4_V_ADD_NC_U32_E32  3, 10, 3
    R4_S_MOV_B32         S_EXEC_LO, 11
    R4_S_BRANCH          .lp
.lp_end:
    R4_S_MOV_B32         S_EXEC_LO, 11

    ; Wave32 XOR bpermute argmax
    R4_V_AND_B32_E32     6, R_IMM(31), 0            ; lane_in_wave
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     7, R_IMM(_xor), 6
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 1
    R4_DS_BPERMUTE_B32   9, 7, 2
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(8), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 8
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 9
    %assign _xor _xor / 2
    %endrep

    ; Store 8 wave winners to LDS[0..31] (val) and LDS[32..63] (idx)
    R4_V_LSHRREV_B32_E32 7, R_IMM(5), 0             ; wave_id (0..7)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 6
    R4_S_AND_SAVEEXEC_B32 11, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 7
    R4_DS_STORE_B32      8, 1, 0
    R4_DS_STORE_B32      8, 2, 32
    R4_S_WAIT_DSCNT      0
.skip_st:
    R4_S_MOV_B32         S_EXEC_LO, 11
    R4_S_BARRIER

    ; Thread 0 reduces 8 waves -> store tok_out[0]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 11, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_MOV_B32_E32     8, R_IMM(0)
    R4_DS_LOAD_B32       1, 8, 0
    R4_DS_LOAD_B32       2, 8, 32
    R4_S_WAIT_DSCNT      0
    %assign _w 1
    %rep 7
    R4_DS_LOAD_B32       3, 8, (_w * 4)
    R4_DS_LOAD_B32       4, 8, (32 + _w * 4)
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(3), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 3
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 4
    %assign _w _w + 1
    %endrep
    R4_GLOBAL_STORE_B32  8, 2, 4, 0
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
