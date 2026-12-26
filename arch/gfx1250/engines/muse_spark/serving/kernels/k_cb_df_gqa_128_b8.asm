; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_df_gqa_128_b8.asm
; 8-Token-Per-Wave32 Double-Buffered Batched DFlash2 Non-Causal Block GQA (d=128)
; Target: gfx1250, Wave32, TP8: n_q=8, n_kv=1, d=128
;
; 1 Wave32 (block_x = 32) computes ALL 8 draft tokens of 1 (req_idx, q_h),
; cutting HBM4 K/V ring traffic by 8x (64x with L2 across 8 Q heads!) and
; hiding K/V load latency via double-buffering across the 8 token updates!
; 100% bit-exact FP order vs k_cb_df_gqa_128.asm!
;
; Identical 80B kernarg ABI to k_cb_df_gqa_128.asm:
; +0x00: u64 out_bf16 (bf16[M_df, n_q, 128])
; +0x08: u64 Q (f32[M_df, n_q, 128])
; +0x10: u64 K_blk (f32[M_df, n_kv, 128])
; +0x18: u64 V_blk (f32[M_df, n_kv, 128])
; +0x20: u64 K_rings_base (f32[MAX_REQS, 2048, n_kv, 128])
; +0x28: u64 V_rings_base (f32[MAX_REQS, 2048, n_kv, 128])
; +0x30: u64 req_slots_ptr (u32[c_active])
; +0x38: u64 req_base_pos_ptr (u32[c_active])
; +0x40: u32 c_active (1..64)
; +0x44: u32 n_q (8 in TP8)
; +0x48: u32 ring_stride_b (0x100000 in TP8)
; +0x4C: u32 _pad
;
; Launch: block_x = 32, grid_x = c_active * 8 * 32, lds_bytes = 0, vgprs = 96
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; Update all 8 tokens b=0..7 using K in v[%1..%1+3] and V in v[%2..%2+3]
; Q[b] = v[2 + b*4 .. 5 + b*4], O[b] = v[34 + b*4 .. 37 + b*4]
; m[b] = s[48 + b], l[b] = s[56 + b]
%macro CB_DF_STEP_KEY_B8 2 ; k_vgpr, v_vgpr
    %assign _b 0
    %rep 8
        %assign _q (2  + _b * 4)
        %assign _o (34 + _b * 4)
        %assign _m (48 + _b)
        %assign _l (56 + _b)

        R4_V_MUL_F32_E32     82, R_VSRC(_q + 0), (%1) + 0
        R4_V_FMAC_F32_E32    82, R_VSRC(_q + 1), (%1) + 1
        R4_V_FMAC_F32_E32    82, R_VSRC(_q + 2), (%1) + 2
        R4_V_FMAC_F32_E32    82, R_VSRC(_q + 3), (%1) + 3
        R4_WAVE32_SUM_F32    82, 83
        R4_V_READFIRSTLANE_B32 40, 82               ; s40 = score_log2

        R4_V_MOV_B32_E32     82, 40
        R4_V_MAX_NUM_F32_E32 83, _m, 82             ; m_new
        R4_V_SUB_F32_E32     84, _m, 83             ; m - m_new
        R4_V_EXP_F32_E32     84, R_VSRC(84)         ; alpha
        R4_V_SUB_F32_E32     85, 40, 83             ; score - m_new
        R4_V_EXP_F32_E32     85, R_VSRC(85)         ; p
        R4_V_FMA_F32         86, _l, R_VSRC(84), R_VSRC(85) ; l_new
        R4_V_READFIRSTLANE_B32 _m, 83
        R4_V_READFIRSTLANE_B32 _l, 86

        R4_V_MUL_F32_E32     (_o + 0), R_VSRC(_o + 0), 84
        R4_V_FMAC_F32_E32    (_o + 0), R_VSRC(85), (%2) + 0
        R4_V_MUL_F32_E32     (_o + 1), R_VSRC(_o + 1), 84
        R4_V_FMAC_F32_E32    (_o + 1), R_VSRC(85), (%2) + 1
        R4_V_MUL_F32_E32     (_o + 2), R_VSRC(_o + 2), 84
        R4_V_FMAC_F32_E32    (_o + 2), R_VSRC(85), (%2) + 2
        R4_V_MUL_F32_E32     (_o + 3), R_VSRC(_o + 3), 84
        R4_V_FMAC_F32_E32    (_o + 3), R_VSRC(85), (%2) + 3
        %assign _b _b + 1
    %endrep
%endmacro

%macro ISSUE_RING_KV 3 ; k_vdst, v_vdst, lbl
    R4_S_ADD_CO_U32      29, 32, 35                 ; k_pos = ring_begin + k_idx
    R4_S_AND_B32         36, 29, 34                 ; k_pos & 2047
    R4_S_LSHL_B32        36, 36, R_IMM(9)           ; * 512
    R4_S_CMP_LT_U32      29, 24                     ; k_pos < prefix_len?
    R4_S_CBRANCH_SCC1    .rd_%3
    R4_S_ADD_CO_U32      42, 12, 36
    R4_S_ADD_CO_CI_U32   43, 13, R_IMM(0)
    R4_S_ADD_CO_U32      44, 14, 36
    R4_S_ADD_CO_CI_U32   45, 15, R_IMM(0)
    R4_S_BRANCH          .rl_%3
.rd_%3:
    R4_S_ADD_CO_U32      42, 16, 36
    R4_S_ADD_CO_CI_U32   43, 17, R_IMM(0)
    R4_S_ADD_CO_U32      44, 18, 36
    R4_S_ADD_CO_CI_U32   45, 19, R_IMM(0)
.rl_%3:
    R4_GLOBAL_LOAD_B128  (%1), 1, 42, 0
    R4_GLOBAL_LOAD_B128  (%2), 1, 44, 0
    R4_S_ADD_CO_U32      35, 35, R_IMM(1)
%endmacro

GFX1250_KERNEL_DESC 256, 80, 0, 96, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = req_idx * 8 + h
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out, s[6:7]=Q, s[8:9]=K_blk, s[10:11]=V_blk
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=K_rings, s[14:15]=V_rings, s[16:17]=req_slots, s[18:19]=req_base_pos
    R4_S_LOAD_B128       20, 0, 64                  ; s20=c_active, s21=n_q, s22=ring_stride_b
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        26, 2, R_IMM(3)            ; s26 = req_idx
    R4_S_AND_B32         25, 2, R_IMM(7)            ; s25 = h (0..7)
    R4_S_CMP_LT_U32      26, 20
    R4_S_CBRANCH_SCC1    .ok
    R4_S_ENDPGM
.ok:
    ; Load req_slot (s27) and ring_end (s28)
    R4_S_LSHL_B32        29, 26, R_IMM(2)
    R4_S_ADD_CO_U32      16, 16, 29
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 29
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_LOAD_B32        27, 16, 0
    R4_S_LOAD_B32        28, 18, 0
    R4_S_WAIT_KMCNT      0
    R4_S_LSHR_B32        23, 28, R_IMM(16)          ; s23 = req_ring_begin
    R4_S_MOV_B32_LIT     29, 0xFFFF
    R4_S_AND_B32         28, 28, 29                 ; s28 = ring_end

    ; Unpack req_slot (s37), donor_slot (s20), prefix_len (s24)
    R4_S_MOV_B32_LIT     29, 0xFF
    R4_S_AND_B32         37, 27, 29                 ; s37 = req_slot
    R4_S_LSHR_B32        20, 27, R_IMM(8)
    R4_S_AND_B32         20, 20, 29                 ; s20 = donor_slot
    R4_S_LSHR_B32        24, 27, R_IMM(16)          ; s24 = prefix_len

    ; Donor ring pointers -> s[16:17], s[18:19]
    R4_S_MUL_I32         29, 20, 22
    R4_S_ADD_CO_U32      16, 12, 29
    R4_S_ADD_CO_CI_U32   17, 13, R_IMM(0)
    R4_S_ADD_CO_U32      18, 14, 29
    R4_S_ADD_CO_CI_U32   19, 15, R_IMM(0)

    ; Own ring pointers -> s[12:13], s[14:15]
    R4_S_MUL_I32         29, 37, 22
    R4_S_ADD_CO_U32      12, 12, 29
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 29
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    ; Advance K_blk & V_blk to blk_base = req_idx * 8: += req_idx << 12
    R4_S_LSHL_B32        29, 26, R_IMM(12)
    R4_S_ADD_CO_U32      8,  8,  29
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 29
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Load all 8 Q[req_idx*8 + b, h, :] -> v[2..33]
    ; Q base = Q + req_idx * 8 * 8 * 512 + h * 512 = Q + (req_idx << 15) + (h << 9)
    ; Stride between tokens b and b+1 for same head h = 8 * 512 = 4096 B!
    R4_S_LSHL_B32        29, 26, R_IMM(15)
    R4_S_LSHL_B32        30, 25, R_IMM(9)
    R4_S_ADD_CO_U32      29, 29, 30
    R4_S_ADD_CO_U32      6,  6,  29
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    %assign _b 0
    %rep 8
    R4_GLOBAL_LOAD_B128  (2 + _b * 4), 1, 6, (_b * 4096)
    %assign _b _b + 1
    %endrep
    R4_S_WAIT_LOADCNT    0

    R4_S_MOV_B32_LIT     30, 0x3E0293EE             ; (1/sqrt(128)) * log2(e)
    %assign _r 2
    %rep 32
    R4_V_MUL_F32_E32     _r, 30, _r
    %assign _r _r + 1
    %endrep

    ; Init online softmax state: m[0..7] = s[48..55] = -1e30, l[0..7] = s[56..63] = 0, O = v[34..65] = 0
    %assign _b 0
    %rep 8
    R4_S_MOV_B32_LIT     (48 + _b), 0xF1800000
    R4_S_MOV_B32         (56 + _b), R_IMM(0)
    %assign _b _b + 1
    %endrep
    %assign _r 34
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; Ring bounds
    R4_S_MOV_B32_LIT     31, 2048
    R4_S_MOV_B32         32, R_IMM(0)
    R4_S_CMP_GE_U32      28, 31
    R4_S_CBRANCH_SCC0    .rb_win_ok
    R4_S_SUB_CO_U32      32, 28, 31
.rb_win_ok:
    R4_S_CMP_LT_U32      32, 23
    R4_S_CBRANCH_SCC0    .rb_ok
    R4_S_MOV_B32         32, 23
.rb_ok:
    R4_S_MOV_B32         33, R_IMM(0)
    R4_S_CMP_LT_U32      32, 28
    R4_S_CBRANCH_SCC0    .rb_len_ok
    R4_S_SUB_CO_U32      33, 28, 32                 ; s33 = n_ring
.rb_len_ok:
    R4_S_MOV_B32_LIT     34, 2047
    R4_S_MOV_B32         35, R_IMM(0)               ; k_idx = 0

    ; Double-buffered ring loop!
    R4_S_CMP_EQ_U32      33, R_IMM(0)
    R4_S_CBRANCH_SCC1    .blk_keys

    ISSUE_RING_KV        66, 70, prime

.ring_lp:
    R4_S_CMP_LT_U32      35, 33
    R4_S_CBRANCH_SCC0    .ring_drain_a

    ISSUE_RING_KV        74, 78, b
    R4_S_WAIT_LOADCNT    2
    CB_DF_STEP_KEY_B8    66, 70

    R4_S_CMP_LT_U32      35, 33
    R4_S_CBRANCH_SCC0    .ring_drain_b

    ISSUE_RING_KV        66, 70, a
    R4_S_WAIT_LOADCNT    2
    CB_DF_STEP_KEY_B8    74, 78
    R4_S_BRANCH          .ring_lp

.ring_drain_a:
    R4_S_WAIT_LOADCNT    0
    CB_DF_STEP_KEY_B8    66, 70
    R4_S_BRANCH          .blk_keys

.ring_drain_b:
    R4_S_WAIT_LOADCNT    0
    CB_DF_STEP_KEY_B8    74, 78

.blk_keys:
    ; Double-buffered 8 block keys (non-causal!)
    R4_GLOBAL_LOAD_B128  66, 1, 8,  0
    R4_GLOBAL_LOAD_B128  70, 1, 10, 0
    %assign _k 0
    %rep 7
        %if (_k & 1) == 0
            R4_GLOBAL_LOAD_B128  74, 1, 8,  ((_k + 1) * 512)
            R4_GLOBAL_LOAD_B128  78, 1, 10, ((_k + 1) * 512)
            R4_S_WAIT_LOADCNT    2
            CB_DF_STEP_KEY_B8    66, 70
        %else
            R4_GLOBAL_LOAD_B128  66, 1, 8,  ((_k + 1) * 512)
            R4_GLOBAL_LOAD_B128  70, 1, 10, ((_k + 1) * 512)
            R4_S_WAIT_LOADCNT    2
            CB_DF_STEP_KEY_B8    74, 78
        %endif
        %assign _k _k + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    CB_DF_STEP_KEY_B8    74, 78

    ; Normalize O[0..7] *= rcp(l[0..7]) and pack -> BF16 out_bf16
    ; out_bf16 base = out + req_idx * 8 * 8 * 256 + h * 256 = out + (req_idx << 14) + (h << 8)
    ; Stride between tokens b and b+1 for same head h = 8 * 256 = 2048 B!
    R4_S_LSHL_B32        29, 26, R_IMM(14)
    R4_S_LSHL_B32        30, 25, R_IMM(8)
    R4_S_ADD_CO_U32      29, 29, 30
    R4_S_ADD_CO_U32      4,  4,  29
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0             ; v1 = tid * 8
    R4_S_MOV_B32_LIT     36, 0x00007FFF
    R4_S_MOV_B32_LIT     37, 0xFFFF0000

    %assign _b 0
    %rep 8
        %assign _o (34 + _b * 4)
        %assign _l (56 + _b)
        R4_V_MOV_B32_E32     82, _l
        R4_V_RCP_F32_E32     82, R_VSRC(82)
        R4_V_MUL_F32_E32     (_o + 0), R_VSRC(_o + 0), 82
        R4_V_MUL_F32_E32     (_o + 1), R_VSRC(_o + 1), 82
        R4_V_MUL_F32_E32     (_o + 2), R_VSRC(_o + 2), 82
        R4_V_MUL_F32_E32     (_o + 3), R_VSRC(_o + 3), 82

        %assign _p 0
        %rep 2
        R4_V_LSHRREV_B32_E32 84, R_IMM(16), (_o + _p*2)
        R4_V_AND_B32_E32     84, R_IMM(1), 84
        R4_V_ADD_NC_U32_E32  85, 36, (_o + _p*2)
        R4_V_ADD_NC_U32_E32  85, R_VSRC(84), 85
        R4_V_LSHRREV_B32_E32 85, R_IMM(16), 85
        R4_V_LSHRREV_B32_E32 84, R_IMM(16), (_o + _p*2 + 1)
        R4_V_AND_B32_E32     84, R_IMM(1), 84
        R4_V_ADD_NC_U32_E32  86, 36, (_o + _p*2 + 1)
        R4_V_ADD_NC_U32_E32  86, R_VSRC(84), 86
        R4_V_AND_B32_E32     86, 37, 86
        R4_V_OR_B32_E32      (87 + _p), R_VSRC(85), 86
        %assign _p _p + 1
        %endrep

        R4_GLOBAL_STORE_B32  1, 87, 4, (_b * 2048)
        R4_GLOBAL_STORE_B32  1, 88, 4, (_b * 2048 + 4)
        %assign _b _b + 1
    %endrep

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
