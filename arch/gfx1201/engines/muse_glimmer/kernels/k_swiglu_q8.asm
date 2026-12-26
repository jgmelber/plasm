; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_glimmer/kernels/k_swiglu_q8.asm - Fused SwiGLU(19968) + inline Q8_1
;
; V2 Exact-78-WG 8-Wave Layout (block_x = 256, grid_x = B * 78 * 256):
;   - 624 Q8_1 blocks / 8 waves = 78 exact WGs/token (ZERO empty WGs!)
;   - 13.1x fewer WGs than 1-wave layout (eliminates 872M 1-wave WGs @ 16K!)
;   - Exact 3-insn division by 78 for all B = 1..512: q = ((tgid >> 1) * 26887) >> 20
;
; For each token tok = 0..B-1 and block blk = 0..623 (624 * 32 = 19968):
;   val = silu(ffn_gu[tok, blk*32 + lane]) * ffn_gu[tok, 19968 + blk*32 + lane]
;   quantizes val directly into out_q8[tok, blk * 40] (40B Q8_1 block).
;
; Kernarg (16B):
;   +0x00: u64 out_q8    (Q8_1[B, 624], stride 24960 B)
;   +0x08: u64 ffn_gu    (float[B, 39936], gate at +0, up at +79872, stride 159744 B)
; Launch: block_x = 256, grid_x = B * 78 * 256, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"
%include "mg_tp.inc"

RDNA4_KERNEL_DESC 256, 16, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0 .. B*78 - 1)
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=out_q8, s[6:7]=ffn_gu

    ; Exact div/mod by 78 for tgid < 39936 (B <= 512): tok = ((tgid >> 1) * 26887) >> 20
%if MG_L_FF_SB == 78
    R4_S_LSHR_B32        10, 2, R_IMM(1)
    R4_S_MOV_B32_LIT     12, 26887
    R4_S_MUL_I32         10, 10, 12
%else
    ; tok = (tgid * ceil(2^20 / F)) >> 20, exact for tgid < 512 * F (F = 10, 20, 39)
    R4_S_MOV_B32_LIT     12, ((1 << 20) + MG_L_FF_SB - 1) / MG_L_FF_SB
    R4_S_MUL_I32         10, 2, 12
%endif
    R4_S_LSHR_B32        10, 10, R_IMM(20)          ; s10 = tok (0..B-1)
    R4_S_MOV_B32_LIT     12, MG_L_FF_SB
    R4_S_MUL_I32         12, 10, 12
    R4_S_SUB_CO_U32      11, 2, 12                  ; s11 = blk_grp (0..77)

    ; blk = blk_grp * 8 + wave_id -> s11 (0..623)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 13, 1                    ; s13 = wave_id (0..7)
    R4_S_LSHL_B32        11, 11, R_IMM(3)
    R4_S_ADD_CO_U32      11, 11, 13                 ; s11 = blk (0..623)

    R4_S_WAIT_KMCNT      0

    ; Offset out_q8 += tok * 24960
    R4_S_MOV_B32_LIT     12, MG_L_FF / 32 * 40
    R4_S_MUL_I32         12, 10, 12
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Offset gate = ffn_gu + tok * 159744 + blk * 128; up = gate + 79872
    R4_S_MOV_B32_LIT     12, MG_L_FF * 8
    R4_S_MUL_I32         12, 10, 12
    R4_S_LSHL_B32        13, 11, R_IMM(7)           ; blk * 128
    R4_S_ADD_CO_U32      12, 12, 13
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)             ; s[6:7] = gate_ptr
    R4_S_MOV_B32_LIT     12, MG_L_FF * 4            ; 19968 * 4
    R4_S_ADD_CO_U32      8, 6, 12
    R4_S_ADD_CO_CI_U32   9, 7, R_IMM(0)             ; s[8:9] = up_ptr

    R4_V_AND_B32_E32     5, R_IMM(31), 0            ; v5 = lane (0..31)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 5             ; v1 = lane * 4
    R4_GLOBAL_LOAD_B32   2, 1, 6, 0                 ; v2 = gate
    R4_GLOBAL_LOAD_B32   3, 1, 8, 0                 ; v3 = up
    R4_S_WAIT_LOADCNT    0

    ; val = (gate * sigmoid(gate)) * up
    R4_V_MUL_F32_LIT     4, 0xBFB8AA3B, 2           ; -gate * log2(e)
    R4_V_EXP_F32_E32     4, R_VSRC(4)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_RCP_F32_E32     4, R_VSRC(4)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 4            ; silu(gate)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 3            ; * up

    ; gid = blk * 32 + lane -> v5
    R4_S_LSHL_B32        12, 11, R_IMM(5)
    R4_V_ADD_NC_U32_E32  5, 12, 5
    ; Uses v6..v17, s14..s19
    WAVE32_QUANT_Q8_1    2, 5, 4, 6, 14

    R4_S_ENDPGM
