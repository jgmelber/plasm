; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1030/engines/dense/k_attn.asm - RDNA4 (gfx1201) Single-Token GQA Decode
;
; Online-softmax GQA attention decode (1 wave32 per query head, LDS output acc):
;   Out[h, :] = softmax_t( (Q[h] . K[t, kv_h]) * scale ) @ V[:, kv_h, :]
;   where kv_h = h >> gqa_shift.
; Kernarg (56 bytes):
;   +0x00 : u64 out        (float[n_heads * head_dim])
;   +0x08 : u64 Q          (float[n_heads * head_dim])
;   +0x10 : u64 K_cache    (float[seq_len * n_kv_heads * head_dim])
;   +0x18 : u64 V_cache    (float[seq_len * n_kv_heads * head_dim])
;   +0x20 : u32 seq_len
;   +0x24 : u32 n_kv_heads
;   +0x28 : u32 head_dim   (multiple of 32)
;   +0x2C : u32 gqa_shift  (log2(n_heads / n_kv_heads))
;   +0x30 : f32 scale      (1.0 / sqrt(head_dim))
; Launch: block_x = 32, grid_x = n_heads * 32, lds_bytes = head_dim * 4
; ============================================================================

bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 56, 1024, 24, 0, 0x80
times (256 - 64) db 0

; Entry: s[0:1] = kernarg_ptr, ttmp9 = h (tgid_x), v0 = lane (0..31)
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = workgroup_id_x
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=Q, s[8:9]=K, s[10:11]=V
    R4_S_LOAD_B128       12, 0, 32                  ; s12=seq_len, s13=n_kv_heads, s14=head_dim, s15=gqa_shift
    R4_S_LOAD_B32        16, 0, 48                  ; s16=scale (f32)
    R4_S_WAIT_KMCNT      0

    ; head_bytes = head_dim << 2; kv_stride = n_kv_heads * head_bytes
    R4_S_LSHL_B32        17, 14, R_IMM(2)           ; s17 = head_bytes
    R4_S_MUL_I32         18, 13, 17                 ; s18 = kv_stride (bytes per token)

    ; Advance out and Q to head h
    R4_S_MUL_I32         19, 2, 17
    R4_S_ADD_CO_U32      4, 4, 19
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 19
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; kv_h = h >> gqa_shift; advance K and V to kv_h
    R4_S_LSHR_B32        20, 2, 15
    R4_S_MUL_I32         20, 20, 17
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 20
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Zero LDS output accumulator lds_o[0..head_dim-1]
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = 0.0f
    R4_S_MOV_B32         21, R_IMM(0)               ; s21 = d_base = 0
.zero_o:
    R4_V_ADD_NC_U32_E32  4, 21, 0                   ; d = d_base + lane
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; d * 4
    R4_DS_STORE_B32      4, 3, 0
    R4_S_ADD_CO_U32      21, 21, R_IMM(32)
    R4_S_CMP_LT_U32      21, 14
    R4_S_CBRANCH_SCC1    .zero_o
    R4_S_WAIT_DSCNT      0

    ; Online softmax state: v1 = m = -2^99 (0xF1000000), v2 = l = 0.0f
    R4_V_MOV_B32_LIT     1, 0xF1000000
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_S_MOV_B32         22, R_IMM(0)               ; s22 = t = 0

.t_loop:
    ; 1. Compute dot = sum_d Q[h, d] * K[t, kv_h, d]
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; v5 = partial dot
    R4_S_MOV_B32         21, R_IMM(0)               ; d_base = 0
.dot_loop:
    R4_V_ADD_NC_U32_E32  4, 21, 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; d * 4
    R4_GLOBAL_LOAD_B32   6, 4, 6, 0                 ; Q[h, d]
    R4_GLOBAL_LOAD_B32   7, 4, 8, 0                 ; K[t, kv_h, d]
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    5, R_VSRC(6), 7
    R4_S_ADD_CO_U32      21, 21, R_IMM(32)
    R4_S_CMP_LT_U32      21, 14
    R4_S_CBRANCH_SCC1    .dot_loop

    ; Wave32 butterfly reduction of dot in v5
%assign _stride 16
%rep 5
    R4_V_XOR_B32_E32     8, R_IMM(_stride), 0
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 8
    R4_DS_BPERMUTE_B32   9, 8, 5
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
%assign _stride (_stride >> 1)
%endrep

    ; 2. Online softmax update
    R4_V_MUL_F32_E32     5, 16, 5                   ; v5 = score = dot * scale
    R4_V_MAX_NUM_F32_E32 6, R_VSRC(1), 5            ; v6 = new_m = max(m, score)
    R4_V_SUB_F32_E32     7, R_VSRC(1), 6            ; v7 = m - new_m
    R4_V_MUL_F32_LIT     7, 0x3FB8AA3B, 7           ; * log2(e)
    R4_V_EXP_F32_E32     7, R_VSRC(7)               ; v7 = alpha = exp(m - new_m)
    R4_V_SUB_F32_E32     8, R_VSRC(5), 6            ; v8 = score - new_m
    R4_V_MUL_F32_LIT     8, 0x3FB8AA3B, 8           ; * log2(e)
    R4_V_EXP_F32_E32     8, R_VSRC(8)               ; v8 = p = exp(score - new_m)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 7            ; l = l * alpha
    R4_V_ADD_F32_E32     2, R_VSRC(2), 8            ; l += p
    R4_V_MOV_B32_E32     1, R_VSRC(6)               ; m = new_m

    ; 3. Update LDS output accumulator: lds_o[d] = lds_o[d]*alpha + p*V[t, kv_h, d]
    R4_S_MOV_B32         21, R_IMM(0)
.v_loop:
    R4_V_ADD_NC_U32_E32  4, 21, 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_DS_LOAD_B32       9, 4, 0                    ; v9 = lds_o[d]
    R4_GLOBAL_LOAD_B32   10, 4, 10, 0               ; v10 = V[t, kv_h, d]
    R4_S_WAIT_LOADCNT_DSCNT 0
    R4_V_MUL_F32_E32     9, R_VSRC(9), 7            ; lds_o[d] * alpha
    R4_V_FMAC_F32_E32    9, R_VSRC(8), 10           ; + p * V
    R4_DS_STORE_B32      4, 9, 0
    R4_S_WAIT_DSCNT      0
    R4_S_ADD_CO_U32      21, 21, R_IMM(32)
    R4_S_CMP_LT_U32      21, 14
    R4_S_CBRANCH_SCC1    .v_loop

    ; Advance K_ptr and V_ptr by kv_stride
    R4_S_ADD_CO_U32      8, 8, 18
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 18
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_ADD_CO_U32      22, 22, R_IMM(1)
    R4_S_CMP_LT_U32      22, 12
    R4_S_CBRANCH_SCC1    .t_loop

    ; Normalize and write Out[h, d] = lds_o[d] / l
    R4_V_RCP_F32_E32     2, R_VSRC(2)               ; v2 = 1.0f / l
    R4_S_MOV_B32         21, R_IMM(0)
.out_loop:
    R4_V_ADD_NC_U32_E32  4, 21, 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_DS_LOAD_B32       9, 4, 0
    R4_S_WAIT_DSCNT      0
    R4_V_MUL_F32_E32     9, R_VSRC(9), 2
    R4_GLOBAL_STORE_B32  4, 9, 4, 0
    R4_S_ADD_CO_U32      21, 21, R_IMM(32)
    R4_S_CMP_LT_U32      21, 14
    R4_S_CBRANCH_SCC1    .out_loop

    R4_S_ENDPGM
