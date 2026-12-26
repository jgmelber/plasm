; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_df_gqa_128.asm
; Batched DFlash2 Non-Causal 8-Token Block GQA (d=128) with Per-Request KV Rings!
; Target: gfx1250, Wave32, TP8: n_q=8, n_kv=1, d=128
;
; For M_df = c_active * 8 tokens:
; - 1 Wave32 (block_x = 32) per (tok, q_h) -> grid_x = M_df * n_q * 32
; - req_idx = tok >> 3
; - blk_base = req_idx << 3
; - req_slot = req_slots[req_idx] & 0xFF
; - donor_slot = (req_slots[req_idx] >> 8) & 0xFF
; - prefix_len = req_slots[req_idx] >> 16 (0 = own ring only; >0 = read [0..prefix_len-1] from donor_slot!)
; - ring_end = req_base_pos[req_idx] & 0xFFFF
; - req_ring_begin = req_base_pos[req_idx] >> 16
; - ring_begin = max(req_ring_begin, (ring_end > 2048) ? (ring_end - 2048) : 0)
; - Attends to K_ring[donor_or_own, ring_begin..ring_end-1] + K_blk[blk_base..blk_base+7]
; - Outputs RNE BF16 to out_bf16[tok, q_h, 0..127]!
; Zero LDS, zero barriers!
;
; Kernarg (80B):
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
; Launch: block_x = 32, grid_x = c_active * 8 * n_q * 32, lds_bytes = 0, vgprs = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro CB_DF_STEP_KEY 2 ; k_vgpr, v_vgpr
    R4_V_MUL_F32_E32     18, R_VSRC(2), (%1)+0
    R4_V_FMAC_F32_E32    18, R_VSRC(3), (%1)+1
    R4_V_FMAC_F32_E32    18, R_VSRC(4), (%1)+2
    R4_V_FMAC_F32_E32    18, R_VSRC(5), (%1)+3
    R4_WAVE32_SUM_F32    18, 19
    R4_V_READFIRSTLANE_B32 40, 18                   ; s40 = score_log2

    R4_V_MOV_B32_E32     18, 40
    R4_V_MAX_NUM_F32_E32 19, 38, 18                 ; m_new
    R4_V_SUB_F32_E32     20, 38, 19                 ; m - m_new
    R4_V_EXP_F32_E32     20, R_VSRC(20)             ; alpha
    R4_V_SUB_F32_E32     21, 40, 19                 ; score - m_new
    R4_V_EXP_F32_E32     21, R_VSRC(21)             ; p
    R4_V_FMA_F32         22, 39, R_VSRC(20), R_VSRC(21) ; l_new
    R4_V_READFIRSTLANE_B32 38, 19
    R4_V_READFIRSTLANE_B32 39, 22

    R4_V_MUL_F32_E32     6,  R_VSRC(6),  20
    R4_V_FMAC_F32_E32    6,  R_VSRC(21), (%2)+0
    R4_V_MUL_F32_E32     7,  R_VSRC(7),  20
    R4_V_FMAC_F32_E32    7,  R_VSRC(21), (%2)+1
    R4_V_MUL_F32_E32     8,  R_VSRC(8),  20
    R4_V_FMAC_F32_E32    8,  R_VSRC(21), (%2)+2
    R4_V_MUL_F32_E32     9,  R_VSRC(9),  20
    R4_V_FMAC_F32_E32    9,  R_VSRC(21), (%2)+3
%endmacro

GFX1250_KERNEL_DESC 256, 80, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = tok * n_q + h (n_q=8 -> tok=tgid>>3, h=tgid&7!)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out, s[6:7]=Q, s[8:9]=K_blk, s[10:11]=V_blk
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=K_rings, s[14:15]=V_rings, s[16:17]=req_slots, s[18:19]=req_base_pos
    R4_S_LOAD_B128       20, 0, 64                  ; s20=c_active, s21=n_q, s22=ring_stride_b
    R4_S_WAIT_KMCNT      0

%ifdef MS_SPX_TP4
    ; TP4: n_q = 16, n_kv = 2 -> tok = tgid >> 4, h = tgid & 15, kv_h = h >> 3 -> s21 (BF16 head byte off = kv_h << 8)
    R4_S_LSHR_B32        24, 2,  R_IMM(4)           ; s24 = tok
    R4_S_AND_B32         25, 2,  R_IMM(15)          ; s25 = h (0..15)
    R4_S_LSHR_B32        21, 25, R_IMM(3)           ; s21 = kv_h (0..1)
    R4_S_LSHL_B32        21, 21, R_IMM(8)           ; s21 = kv_h * 256 (BF16 head byte offset)
%else
    ; TP8: n_q = 8 -> tok = tgid >> 3, h = tgid & 7, req_idx = tok >> 3
    R4_S_LSHR_B32        24, 2,  R_IMM(3)           ; s24 = tok
    R4_S_AND_B32         25, 2,  R_IMM(7)           ; s25 = h
%endif
    R4_S_LSHR_B32        26, 24, R_IMM(3)           ; s26 = req_idx
    R4_S_CMP_LT_U32      26, 20
    R4_S_CBRANCH_SCC1    .ok
    R4_S_ENDPGM
.ok:
    ; Load req_slots[req_idx] and req_base_pos[req_idx]
%ifdef MS_SPX_TP4
    ; TP4 64-bit metadata (supports 1M+ seq_pos):
    ; req_slots[req]    = {lo32=(donor_slot<<8)|req_slot, hi32=prefix_len}
    ; req_base_pos[req] = {lo32=ring_end, hi32=req_ring_begin}
    R4_S_LSHL_B32        29, 26, R_IMM(3)
    R4_S_ADD_CO_U32      16, 16, 29
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 29
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_LOAD_B64        30, 16, 0                  ; s30 = lo32(slots), s31 = hi32(prefix_len)
    R4_S_LOAD_B64        28, 18, 0                  ; s28 = lo32(ring_end), s29 = hi32(req_ring_begin)
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32         23, 29                     ; s23 = req_ring_begin
    R4_S_MOV_B32         24, 31                     ; s24 = prefix_len
    R4_S_MOV_B32_LIT     29, 0xFF
    R4_S_AND_B32         25, 30, 29                 ; s25 = req_slot (0..63)
    R4_S_LSHR_B32        20, 30, R_IMM(8)
    R4_S_AND_B32         20, 20, 29                 ; s20 = donor_slot (0..63)
%else
    R4_S_LSHL_B32        29, 26, R_IMM(2)
    R4_S_ADD_CO_U32      16, 16, 29
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 29
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_LOAD_B32        27, 16, 0                  ; s27 = req_slot
    R4_S_LOAD_B32        28, 18, 0                  ; s28 = (req_ring_begin << 16) | ring_end
    R4_S_WAIT_KMCNT      0
    R4_S_LSHR_B32        23, 28, R_IMM(16)          ; s23 = req_ring_begin (skip_toks on warm Radix hit, else 0)
    R4_S_MOV_B32_LIT     29, 0xFFFF
    R4_S_AND_B32         28, 28, 29                 ; s28 = ring_end

    ; Unpack req_slot (s25), donor_slot (s20), prefix_len (s24) from s27
    R4_S_MOV_B32_LIT     29, 0xFF
    R4_S_AND_B32         25, 27, 29                 ; s25 = req_slot (0..63)
    R4_S_LSHR_B32        20, 27, R_IMM(8)
    R4_S_AND_B32         20, 20, 29                 ; s20 = donor_slot (0..63)
    R4_S_LSHR_B32        24, 27, R_IMM(16)          ; s24 = prefix_len (0 if own-only)
%endif

    ; Donor ring pointers: s[16:17] = K_rings + donor_slot*stride (+ kv_h*512 in TP4), s[18:19] = V_rings + ...
    R4_S_MUL_I32         29, 20, 22
%ifdef MS_SPX_TP4
    R4_S_ADD_CO_U32      29, 29, 21
%endif
    R4_S_ADD_CO_U32      16, 12, 29
    R4_S_ADD_CO_CI_U32   17, 13, R_IMM(0)
    R4_S_ADD_CO_U32      18, 14, 29
    R4_S_ADD_CO_CI_U32   19, 15, R_IMM(0)

    ; Advance own K_rings_base & V_rings_base: += req_slot * ring_stride_b (+ kv_h*512 in TP4)
    R4_S_MUL_I32         29, 25, 22
%ifdef MS_SPX_TP4
    R4_S_ADD_CO_U32      29, 29, 21
%endif
    R4_S_ADD_CO_U32      12, 12, 29
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 29
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    ; Advance K_blk & V_blk to blk_base = req_idx * 8: += (req_idx << 12) + kv_h*256 (TP4 BF16) | req_idx << 12 (TP8)
%ifdef MS_SPX_TP4
    R4_S_LSHL_B32        29, 26, R_IMM(12)
    R4_S_ADD_CO_U32      29, 29, 21
%else
    R4_S_LSHL_B32        29, 26, R_IMM(12)
%endif
    R4_S_ADD_CO_U32      8,  8,  29
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 29
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Load Q[tok, h, 4*tid..4*tid+3] -> v[2:5] and premultiply by (1/sqrt(128)) * log2(e) = 0x3E02A858
    R4_S_LSHL_B32        29, 2, R_IMM(9)            ; tgid * 512
    R4_S_ADD_CO_U32      6, 6, 29
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_GLOBAL_LOAD_B128  2, 1, 6, 0
    R4_S_WAIT_LOADCNT    0
%ifdef MS_SPX_TP4
    ; BF16 K/V loads use 4 BF16s = 8 bytes per lane (v1 = tid * 8) and s46 = 0xFFFF0000
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0
    R4_S_MOV_B32_LIT     46, 0xFFFF0000
%endif

    R4_S_MOV_B32_LIT     30, 0x3E0293EE             ; exact (1/sqrt(128)) * log2(e) = 0.12751743f
    R4_V_MUL_F32_E32     2, 30, 2
    R4_V_MUL_F32_E32     3, 30, 3
    R4_V_MUL_F32_E32     4, 30, 4
    R4_V_MUL_F32_E32     5, 30, 5

    ; Init online softmax state: m = -1e30 (s38), l = 0.0f (s39), acc = v[6:9] = 0
    R4_S_MOV_B32_LIT     38, 0xF1800000             ; -1e30f
    R4_S_MOV_B32         39, R_IMM(0)
    R4_V_MOV_B32_E32     6,  R_IMM(0)
    R4_V_MOV_B32_E32     7,  R_IMM(0)
    R4_V_MOV_B32_E32     8,  R_IMM(0)
    R4_V_MOV_B32_E32     9,  R_IMM(0)

    ; Ring bounds: ring_begin = max(req_ring_begin, ring_end - 2048), n_ring = max(0, ring_end - ring_begin)
    R4_S_MOV_B32_LIT     31, 2048
    R4_S_MOV_B32         32, R_IMM(0)               ; ring_begin = 0
    R4_S_CMP_GE_U32      28, 31
    R4_S_CBRANCH_SCC0    .rb_win_ok
    R4_S_SUB_CO_U32      32, 28, 31
.rb_win_ok:
    R4_S_CMP_LT_U32      32, 23                     ; ring_begin < req_ring_begin?
    R4_S_CBRANCH_SCC0    .rb_ok
    R4_S_MOV_B32         32, 23                     ; clamp to req_ring_begin (skip_toks)
.rb_ok:
    R4_S_MOV_B32         33, R_IMM(0)               ; n_ring = 0
    R4_S_CMP_LT_U32      32, 28
    R4_S_CBRANCH_SCC0    .rb_len_ok
    R4_S_SUB_CO_U32      33, 28, 32                 ; s33 = n_ring = ring_end - ring_begin
.rb_len_ok:
    R4_S_MOV_B32_LIT     34, 2047                   ; ring mask
    R4_S_MOV_B32         35, R_IMM(0)               ; k_idx = 0

    ; Loop over ring keys (reads donor ring for k_pos < prefix_len, own ring otherwise!)
.ring_lp:
    R4_S_CMP_LT_U32      35, 33
    R4_S_CBRANCH_SCC0    .blk_keys
    R4_S_ADD_CO_U32      29, 32, 35                 ; s29 = k_pos = ring_begin + k_idx
    R4_S_AND_B32         36, 29, 34                 ; s36 = k_pos & 2047
    R4_S_LSHL_B32        36, 36, R_IMM(9)           ; TP4 BF16: 2*256=512B; TP8 F32: 1*512=512B
    R4_S_CMP_LT_U32      29, 24                     ; k_pos < prefix_len?
    R4_S_CBRANCH_SCC1    .ring_donor
    R4_S_ADD_CO_U32      42, 12, 36
    R4_S_ADD_CO_CI_U32   43, 13, R_IMM(0)
    R4_S_ADD_CO_U32      44, 14, 36
    R4_S_ADD_CO_CI_U32   45, 15, R_IMM(0)
    R4_S_BRANCH          .ring_ld
.ring_donor:
    R4_S_ADD_CO_U32      42, 16, 36
    R4_S_ADD_CO_CI_U32   43, 17, R_IMM(0)
    R4_S_ADD_CO_U32      44, 18, 36
    R4_S_ADD_CO_CI_U32   45, 19, R_IMM(0)
.ring_ld:
%ifdef MS_SPX_TP4
    R4_GLOBAL_LOAD_B64   10, 1, 42, 0
    R4_GLOBAL_LOAD_B64   14, 1, 44, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_AND_B32_E32     13, 46, 11
    R4_V_LSHLREV_B32_E32 12, R_IMM(16), 11
    R4_V_AND_B32_E32     11, 46, 10
    R4_V_LSHLREV_B32_E32 10, R_IMM(16), 10
    R4_V_AND_B32_E32     17, 46, 15
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), 15
    R4_V_AND_B32_E32     15, 46, 14
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 14
%else
    R4_GLOBAL_LOAD_B128  10, 1, 42, 0
    R4_GLOBAL_LOAD_B128  14, 1, 44, 0
    R4_S_WAIT_LOADCNT    0
%endif
    CB_DF_STEP_KEY       10, 14
    R4_S_ADD_CO_U32      35, 35, R_IMM(1)
    R4_S_BRANCH          .ring_lp

.blk_keys:
    ; Loop over all 8 block keys (non-causal!)
    R4_S_MOV_B32         35, R_IMM(0)
.blk_lp:
    R4_S_LSHL_B32        36, 35, R_IMM(9)           ; TP4 BF16: 512B; TP8 F32: 512B
    R4_S_ADD_CO_U32      42, 8,  36
    R4_S_ADD_CO_CI_U32   43, 9,  R_IMM(0)
    R4_S_ADD_CO_U32      44, 10, 36
    R4_S_ADD_CO_CI_U32   45, 11, R_IMM(0)
%ifdef MS_SPX_TP4
    R4_GLOBAL_LOAD_B64   10, 1, 42, 0
    R4_GLOBAL_LOAD_B64   14, 1, 44, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_AND_B32_E32     13, 46, 11
    R4_V_LSHLREV_B32_E32 12, R_IMM(16), 11
    R4_V_AND_B32_E32     11, 46, 10
    R4_V_LSHLREV_B32_E32 10, R_IMM(16), 10
    R4_V_AND_B32_E32     17, 46, 15
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), 15
    R4_V_AND_B32_E32     15, 46, 14
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 14
%else
    R4_GLOBAL_LOAD_B128  10, 1, 42, 0
    R4_GLOBAL_LOAD_B128  14, 1, 44, 0
    R4_S_WAIT_LOADCNT    0
%endif
    CB_DF_STEP_KEY       10, 14
    R4_S_ADD_CO_U32      35, 35, R_IMM(1)
    R4_S_CMP_LT_U32      35, R_IMM(8)
    R4_S_CBRANCH_SCC1    .blk_lp

    ; Normalize acc *= rcp(l) and pack 4 F32s -> 2 u32 (4 RNE BF16s) -> out_bf16[tgid * 256]
    R4_V_MOV_B32_E32     20, 39
    R4_V_RCP_F32_E32     20, R_VSRC(20)
    R4_V_MUL_F32_E32     6, R_VSRC(6), 20
    R4_V_MUL_F32_E32     7, R_VSRC(7), 20
    R4_V_MUL_F32_E32     8, R_VSRC(8), 20
    R4_V_MUL_F32_E32     9, R_VSRC(9), 20

    R4_S_MOV_B32_LIT     36, 0x00007FFF
    R4_S_MOV_B32_LIT     37, 0xFFFF0000
    %assign _p 0
    %rep 2
    R4_V_LSHRREV_B32_E32 22, R_IMM(16), (6 + _p*2)
    R4_V_AND_B32_E32     22, R_IMM(1), 22
    R4_V_ADD_NC_U32_E32  23, 36, (6 + _p*2)
    R4_V_ADD_NC_U32_E32  23, R_VSRC(22), 23
    R4_V_LSHRREV_B32_E32 23, R_IMM(16), 23
    R4_V_LSHRREV_B32_E32 22, R_IMM(16), (7 + _p*2)
    R4_V_AND_B32_E32     22, R_IMM(1), 22
    R4_V_ADD_NC_U32_E32  24, 36, (7 + _p*2)
    R4_V_ADD_NC_U32_E32  24, R_VSRC(22), 24
    R4_V_AND_B32_E32     24, 37, 24
    R4_V_OR_B32_E32      (10 + _p), R_VSRC(23), 24
    %assign _p _p + 1
    %endrep

    R4_S_LSHL_B32        29, 2, R_IMM(8)            ; tgid * 256 (128 BF16s)
    R4_S_ADD_CO_U32      4, 4, 29
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0             ; tid * 8
    R4_GLOBAL_STORE_B32  1, 10, 4, 0
    R4_GLOBAL_STORE_B32  1, 11, 4, 4
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
