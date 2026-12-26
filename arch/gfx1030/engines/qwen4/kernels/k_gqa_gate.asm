; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_gqa_gate.asm - RDNA4 (gfx1201) GQA Decode + Sigmoid Output Gate
;
; 16 workgroups (h = 0..15, kvh = h >> 3), 32 threads/wg (lane = 0..31).
; Online-softmax GQA over t = 0..seq_len-1 (head_dim = 256, n_kv_heads = 2,
; scale = 0.0625f), then multiplies output by sigmoid(gate[h, d]).
;
; Kernarg (56B):
;   +0x00: u64 out      (float[B, 16, 256])
;   +0x08: u64 Q        (float[B, 16, 256])
;   +0x10: u64 K_cache  (float[max_seq, 2, 256])
;   +0x18: u64 V_cache  (float[max_seq, 2, 256])
;   +0x20: u64 gate     (float[B, 16, 256])
;   +0x28: u32 seq_len
;   +0x2C: f32 scale    (0.0625f = 0x3D800000)
;   +0x30: u64 out_q8   (0 => store F32 to out; non-zero => quantize inline to Q8_1!)
; Launch: block_x = 32, grid_x = B * 16 * 32, lds_bytes = 1024
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 56, 1024, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (tok*16 + h)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=Q, s[8:9]=K, s[10:11]=V
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=gate, s14=seq_len, s15=scale
    R4_S_LOAD_B64        24, 0, 48                  ; s[24:25]=out_q8
    R4_S_WAIT_KMCNT      0

    ; Check optional out_q8 != 0 -> s16; if set, offset out_q8 by tgid * 320 (8 Q8_1 blks/head)
    R4_S_OR_B32          16, 24, 25
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_q8_off
    R4_S_MOV_B32_LIT     17, 320
    R4_S_MUL_I32         17, 2, 17
    R4_S_ADD_CO_U32      24, 24, 17
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
.no_q8_off:

    ; Support B=1 (grid=16*32) and B=4 (grid=64*32): tok = tgid >> 4, h = tgid & 15
    ; out, Q, gate are contiguous [4, 16, 256] -> tgid * 1024 already indexes [tok, h]!
    R4_S_LSHR_B32        20, 2, R_IMM(4)            ; tok (0..3)
    R4_S_ADD_CO_U32      14, 14, 20                 ; causal seq_len = base_seq_len + tok!

    ; head_bytes = 256 * 4 = 1024; kv_stride = 2 * 1024 = 2048
    R4_S_MOV_B32_LIT     18, 2048
    R4_S_LSHL_B32        19, 2, R_IMM(10)           ; tgid * 1024
    R4_S_ADD_CO_U32      4, 4, 19
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 19
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 19
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; kvh = (tgid & 15) >> 3 (0 or 1); offset K and V by kvh * 1024
    R4_S_LSHR_B32        20, 2, R_IMM(3)
    R4_S_AND_B32         20, 20, R_IMM(1)
    R4_S_LSHL_B32        20, 20, R_IMM(10)
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 20
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Zero LDS output accumulator lds_o[0..255]
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_S_MOV_B32         21, R_IMM(0)
    R4_S_MOV_B32_LIT     23, 256
.zero_o:
    R4_V_ADD_NC_U32_E32  4, 21, 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_DS_STORE_B32      4, 3, 0
    R4_S_ADD_CO_U32      21, 21, R_IMM(32)
    R4_S_CMP_LT_U32      21, 23
    R4_S_CBRANCH_SCC1    .zero_o
    R4_S_WAIT_DSCNT      0

    R4_V_MOV_B32_LIT     1, 0xF1000000              ; m = -2^99
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; l = 0.0f
    R4_S_MOV_B32         22, R_IMM(0)               ; t = 0

.t_loop:
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_S_MOV_B32         21, R_IMM(0)
.dot_loop:
    R4_V_ADD_NC_U32_E32  4, 21, 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_GLOBAL_LOAD_B32   6, 4, 6, 0
    R4_GLOBAL_LOAD_B32   7, 4, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    5, R_VSRC(6), 7
    R4_S_ADD_CO_U32      21, 21, R_IMM(32)
    R4_S_CMP_LT_U32      21, 23
    R4_S_CBRANCH_SCC1    .dot_loop

%assign _stride 16
%rep 5
    R4_V_XOR_B32_E32     8, R_IMM(_stride), 0
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 8
    R4_DS_BPERMUTE_B32   9, 8, 5
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
%assign _stride (_stride >> 1)
%endrep

    R4_V_MUL_F32_E32     5, 15, 5                   ; score = dot * scale
    R4_V_MAX_NUM_F32_E32 6, R_VSRC(1), 5            ; new_m
    R4_V_SUB_F32_E32     7, R_VSRC(1), 6
    R4_V_MUL_F32_LIT     7, 0x3FB8AA3B, 7
    R4_V_EXP_F32_E32     7, R_VSRC(7)               ; alpha
    R4_V_SUB_F32_E32     8, R_VSRC(5), 6
    R4_V_MUL_F32_LIT     8, 0x3FB8AA3B, 8
    R4_V_EXP_F32_E32     8, R_VSRC(8)               ; p
    R4_V_MUL_F32_E32     2, R_VSRC(2), 7
    R4_V_ADD_F32_E32     2, R_VSRC(2), 8
    R4_V_MOV_B32_E32     1, R_VSRC(6)

    R4_S_MOV_B32         21, R_IMM(0)
.v_loop:
    R4_V_ADD_NC_U32_E32  4, 21, 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_DS_LOAD_B32       9, 4, 0
    R4_GLOBAL_LOAD_B32   10, 4, 10, 0
    R4_S_WAIT_LOADCNT_DSCNT 0
    R4_V_MUL_F32_E32     9, R_VSRC(9), 7
    R4_V_FMAC_F32_E32    9, R_VSRC(8), 10
    R4_DS_STORE_B32      4, 9, 0
    R4_S_WAIT_DSCNT      0
    R4_S_ADD_CO_U32      21, 21, R_IMM(32)
    R4_S_CMP_LT_U32      21, 23
    R4_S_CBRANCH_SCC1    .v_loop

    R4_S_ADD_CO_U32      8, 8, 18
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 18
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, R_IMM(1)
    R4_S_CMP_LT_U32      22, 14
    R4_S_CBRANCH_SCC1    .t_loop

    ; Normalize and apply sigmoid(gate[h, d])
    R4_V_RCP_F32_E32     2, R_VSRC(2)               ; 1.0f / l
    R4_S_MOV_B32         21, R_IMM(0)
.out_loop:
    R4_V_ADD_NC_U32_E32  11, 21, 0                  ; v11 = d (0..255)
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 11
    R4_DS_LOAD_B32       9, 4, 0
    R4_GLOBAL_LOAD_B32   10, 4, 12, 0               ; gate[h, d]
    R4_S_WAIT_LOADCNT_DSCNT 0
    R4_V_MUL_F32_E32     9, R_VSRC(9), 2            ; attn_out
    R4_V_MUL_F32_LIT     10, 0xBFB8AA3B, 10
    R4_V_EXP_F32_E32     10, R_VSRC(10)
    R4_V_ADD_F32_E32     10, R_F1, 10
    R4_V_RCP_F32_E32     10, R_VSRC(10)             ; sigmoid(gate)
    R4_V_MUL_F32_E32     9, R_VSRC(9), 10
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .out_q8
    R4_GLOBAL_STORE_B32  4, 9, 4, 0
    R4_S_BRANCH          .out_next
.out_q8:
    WAVE32_QUANT_Q8_1    9, 11, 24, 12, 26
.out_next:
    R4_S_ADD_CO_U32      21, 21, R_IMM(32)
    R4_S_CMP_LT_U32      21, 23
    R4_S_CBRANCH_SCC1    .out_loop

    R4_S_ENDPGM
