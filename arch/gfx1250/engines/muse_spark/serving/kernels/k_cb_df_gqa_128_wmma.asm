; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_df_gqa_128_wmma.asm
; WMMA 16x16x32 BF16 FlashAttention for Batched DFlash2 Non-Causal Block GQA (d=128)
; Target: gfx1250, Wave32, 8 Wave32s/WG = 1 req_idx, all 8 Q heads share K/V!
;
; - 64x less HBM4 K/V traffic vs k_cb_df_gqa_128.asm (all 8 tokens x 8 Q heads share 1 K/V load!)
; - 16 keys/tile via native v_wmma_f32_16x16x32_bf16 (zero per-key WAVE32_SUM stalls!)
; - Cuts DFlash2 GQA at c=64 from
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
; Launch: block_x = 256, grid_x = c_active * 256, lds_bytes = 12800, vgprs = 128
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define KV_ROW_STRIDE   272                         ; 128 BF16 (256B) + 16B pad
%define K_LDS_BASE      0
%define V_LDS_BASE      4352                        ; 16 * 272
%define P_LDS_BASE      8704                        ; 2 * 4352 (8 waves x 512B = 4096B)
%define LDS_TOTAL_BYTES 12800                       ; 8704 + 4096

%macro G1250_GLOBAL_STORE_B16 4 ; vaddr, vdata, saddr, offset
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; Pack 2 F32s (vlo, vhi) -> 1 u32 (2 RNE BF16s) in vdst; scratch v14, v15; s36=0x7FFF, s37=0xFFFF0000
%macro PACK_2F32_BF16 3 ; vdst, vlo, vhi
    R4_V_LSHRREV_B32_E32 14, R_IMM(16), (%2)
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  15, 36, (%2)
    R4_V_ADD_NC_U32_E32  15, R_VSRC(14), 15
    R4_V_LSHRREV_B32_E32 15, R_IMM(16), 15

    R4_V_LSHRREV_B32_E32 14, R_IMM(16), (%3)
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  (%1), 36, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(14), (%1)
    R4_V_AND_B32_E32     (%1), 37, (%1)
    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 15
%endmacro

GFX1250_KERNEL_DESC 256, 80, LDS_TOTAL_BYTES, 128, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = req_idx (0..c_active-1)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out, s[6:7]=Q, s[8:9]=K_blk, s[10:11]=V_blk
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=K_rings, s[14:15]=V_rings, s[16:17]=req_slots, s[18:19]=req_base_pos
    R4_S_LOAD_B128       20, 0, 64                  ; s20=c_active, s21=n_q, s22=ring_stride_b
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 20
    R4_S_CBRANCH_SCC1    .ok
    R4_S_ENDPGM
.ok:
    ; Load req_slot (s27) and ring_end (s28)
    R4_S_LSHL_B32        29, 2, R_IMM(2)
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

    ; Unpack req_slot (s25), donor_slot (s20), prefix_len (s24)
    R4_S_MOV_B32_LIT     29, 0xFF
    R4_S_AND_B32         25, 27, 29                 ; s25 = req_slot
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
    R4_S_MUL_I32         29, 25, 22
    R4_S_ADD_CO_U32      12, 12, 29
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 29
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    ; Advance K_blk & V_blk to blk_base = req_idx * 8: += req_idx << 12
    R4_S_LSHL_B32        29, 2, R_IMM(12)
    R4_S_ADD_CO_U32      8,  8,  29
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 29
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Thread & wave coordinates
    R4_V_LSHRREV_B32_E32 9, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 26, 9                    ; s26 = wave_id = h (0..7)
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row (0..15)
    R4_V_AND_B32_E32     2, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half (0..1)
    R4_V_LSHRREV_B32_E32 3, R_IMM(4), 0             ; v3 = k_row (0..15)
    R4_V_AND_B32_E32     4, R_IMM(15), 0            ; v4 = k_col_grp (0..15)

    ; kv_lds_off (v5) = k_row * 272 + k_col_grp * 16
    R4_S_MOV_B32_LIT     29, KV_ROW_STRIDE
    R4_V_MUL_LO_U32      5, R_VSRC(3), 29
    R4_V_LSHLREV_B32_E32 9, R_IMM(4), 4
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 9

    ; k_lds_rd_off (v6) = lane_row * 272 + lane_half * 32
    R4_V_MUL_LO_U32      6, R_VSRC(1), 29
    R4_V_LSHLREV_B32_E32 9, R_IMM(5), 2
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 9

    ; lane_perm (v7) = (lane_row & 1) ? 0x07060302 : 0x05040100
    R4_V_AND_B32_E32     9, R_IMM(1), 1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 9
    R4_V_MOV_B32_LIT     7, 0x07060302
    R4_V_MOV_B32_LIT     9, 0x05040100
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 9

    ; v_lds_rd_off (v8) = V_LDS_BASE + (lane_row >> 1) * 4
    R4_V_LSHRREV_B32_E32 8, R_IMM(1), 1
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 8
    R4_S_MOV_B32_LIT     29, V_LDS_BASE
    R4_V_ADD_NC_U32_E32  8, 29, 8

    ; p_lds_base (s38) = P_LDS_BASE + wave_id * 512
    R4_S_LSHL_B32        38, 26, R_IMM(9)
    R4_S_MOV_B32_LIT     29, P_LDS_BASE
    R4_S_ADD_CO_U32      38, 38, 29

    R4_S_MOV_B32_LIT     36, 0x00007FFF
    R4_S_MOV_B32_LIT     37, 0xFFFF0000

    ; ========================================================================
    ; Preload Q[req_idx*8 + 0..7, h, 0..127] -> BF16 WMMA A-layout in v[16..47]
    ; Q base = Q + (req_idx << 15) + (h << 9); row stride = 4096 B
    ; ========================================================================
    R4_S_LSHL_B32        29, 2,  R_IMM(15)
    R4_S_LSHL_B32        30, 26, R_IMM(9)
    R4_S_ADD_CO_U32      29, 29, 30
    R4_S_ADD_CO_U32      6,  6,  29
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    ; Zero v[16..47] first (for lanes 8..15 which are padded zeros)
    %assign _r 16
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_S_MOV_B32_LIT     30, 0x3E0293EE             ; (1/sqrt(128)) * log2(e)
    R4_V_CMP_GT_U32_E32  R_IMM(8), 1                ; vcc = (lane_row < 8)
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .q_ld_done

    ; q_off (v9) = lane_row * 4096 + lane_half * 64
    R4_V_LSHLREV_B32_E32 9,  R_IMM(12), 1
    R4_V_LSHLREV_B32_E32 10, R_IMM(6),  2
    R4_V_ADD_NC_U32_E32  9,  R_VSRC(9), 10

    %assign _kc 0
    %rep 4
        R4_GLOBAL_LOAD_B128  48, 9, 6, (_kc * 128 + 0)
        R4_GLOBAL_LOAD_B128  52, 9, 6, (_kc * 128 + 16)
        R4_GLOBAL_LOAD_B128  56, 9, 6, (_kc * 128 + 32)
        R4_GLOBAL_LOAD_B128  60, 9, 6, (_kc * 128 + 48)
        R4_S_WAIT_LOADCNT    0
        %assign _j 0
        %rep 16
        R4_V_MUL_F32_E32     (48 + _j), 30, (48 + _j)
        %assign _j _j + 1
        %endrep
        %assign _p 0
        %rep 8
        PACK_2F32_BF16       (16 + _kc * 8 + _p), (48 + _p * 2), (48 + _p * 2 + 1)
        %assign _p _p + 1
        %endrep
        %assign _kc _kc + 1
    %endrep
.q_ld_done:
    R4_S_MOV_B32         S_EXEC_LO, 45

    ; ========================================================================
    ; Ring bounds & Online Softmax Init
    ; m[0..7] = s[48..55] = -1e30f, l[0..7] = s[56..63] = 0.0f, O = v[64..127] = 0
    ; ========================================================================
    R4_S_MOV_B32_LIT     31, 2048
    R4_S_MOV_B32         32, R_IMM(0)               ; s32 = ring_begin
    R4_S_CMP_GE_U32      28, 31
    R4_S_CBRANCH_SCC0    .rb_win_ok
    R4_S_SUB_CO_U32      32, 28, 31
.rb_win_ok:
    R4_S_CMP_LT_U32      32, 23
    R4_S_CBRANCH_SCC0    .rb_ok
    R4_S_MOV_B32         32, 23
.rb_ok:
    R4_S_MOV_B32         33, R_IMM(0)               ; s33 = n_ring
    R4_S_CMP_LT_U32      32, 28
    R4_S_CBRANCH_SCC0    .rb_len_ok
    R4_S_SUB_CO_U32      33, 28, 32
.rb_len_ok:
    R4_S_ADD_CO_U32      34, 33, R_IMM(8)           ; s34 = total_keys = n_ring + 8
    R4_S_MOV_B32         35, R_IMM(0)               ; s35 = k_base = 0

    %assign _m 0
    %rep 8
    R4_S_MOV_B32_LIT     (48 + _m), 0xF1800000
    R4_S_MOV_B32         (56 + _m), R_IMM(0)
    %assign _m _m + 1
    %endrep
    %assign _r 64
    %rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; ========================================================================
    ; Main 16-Key Tile Loop (k_base = 0, 16, 32, ... < total_keys)
    ; ========================================================================
.tile_lp:
    R4_S_CMP_LT_U32      35, 34
    R4_S_CBRANCH_SCC0    .tiles_done

    ; --- Step 1: Cooperatively load 16 keys of K & V -> BF16 in K_lds & V_lds ---
    ; Each thread handles (k_row = v3, k_col_grp = v4): 8 F32s at k_col_grp * 32
    R4_V_ADD_NC_U32_E32  9, 35, 3                   ; v9 = k_idx = k_base + k_row
    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 4            ; v10 = k_col_grp * 32

    ; Default zero K (v[48..55]) and V (v[56..63]) for out-of-bounds keys
    %assign _r 48
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; Case A: k_idx < n_ring (ring keys)
    R4_V_CMP_GT_U32_E32  33, 9                      ; vcc = (n_ring > k_idx)
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .kv_ring_done

    R4_V_ADD_NC_U32_E32  11, 32, 9                  ; v11 = k_pos = ring_begin + k_idx
    R4_S_MOV_B32_LIT     29, 2047
    R4_V_AND_B32_E32     12, 29, 11                 ; v12 = k_pos & 2047
    R4_V_LSHLREV_B32_E32 12, R_IMM(9), 12           ; * 512
    R4_V_ADD_NC_U32_E32  12, R_VSRC(12), 10         ; + k_col_grp * 32

    ; Subcase A1: k_pos < prefix_len (donor ring)
    R4_V_CMP_GT_U32_E32  24, 11                     ; vcc = (prefix_len > k_pos)
    R4_S_AND_SAVEEXEC_B32 46, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .kv_ring_own
    R4_GLOBAL_LOAD_B128  48, 12, 16, 0
    R4_GLOBAL_LOAD_B128  52, 12, 16, 16
    R4_GLOBAL_LOAD_B128  56, 12, 18, 0
    R4_GLOBAL_LOAD_B128  60, 12, 18, 16
.kv_ring_own:
    R4_S_XOR_B32         S_EXEC_LO, 46, S_EXEC_LO   ; remaining active lanes: own ring
    R4_S_CBRANCH_EXECZ   .kv_ring_done
    R4_GLOBAL_LOAD_B128  48, 12, 12, 0
    R4_GLOBAL_LOAD_B128  52, 12, 12, 16
    R4_GLOBAL_LOAD_B128  56, 12, 14, 0
    R4_GLOBAL_LOAD_B128  60, 12, 14, 16
.kv_ring_done:
    R4_S_MOV_B32         S_EXEC_LO, 45

.kv_try_blk:
    ; Case B: n_ring <= k_idx < total_keys (block keys)
    R4_V_CMP_LE_U32_E32  33, 9                      ; k_idx >= n_ring
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_V_CMP_GT_U32_E32  34, 9                      ; k_idx < total_keys
    R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .kv_ld_wait

    R4_S_SUB_CO_U32      29, R_IMM(0), 33           ; s29 = -n_ring
    R4_V_ADD_NC_U32_E32  11, 29, 9                  ; v11 = k_idx - n_ring (0..7)
    R4_V_LSHLREV_B32_E32 12, R_IMM(9), 11           ; * 512
    R4_V_ADD_NC_U32_E32  12, R_VSRC(12), 10
    R4_GLOBAL_LOAD_B128  48, 12, 8,  0
    R4_GLOBAL_LOAD_B128  52, 12, 8,  16
    R4_GLOBAL_LOAD_B128  56, 12, 10, 0
    R4_GLOBAL_LOAD_B128  60, 12, 10, 16
.kv_ld_wait:
    R4_S_MOV_B32         S_EXEC_LO, 45
    R4_S_WAIT_LOADCNT    0

    ; Pack 8 F32 K (v[48..55]) -> 4 u32 BF16 (v[48..51]) and 8 F32 V (v[56..63]) -> 4 u32 BF16 (v[56..59])
    %assign _p 0
    %rep 4
    PACK_2F32_BF16       (48 + _p), (48 + _p * 2), (48 + _p * 2 + 1)
    PACK_2F32_BF16       (56 + _p), (56 + _p * 2), (56 + _p * 2 + 1)
    %assign _p _p + 1
    %endrep

    R4_DS_STORE_B128     5, 48, K_LDS_BASE
    R4_DS_STORE_B128     5, 56, V_LDS_BASE
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; --- Step 2: S = Q[8, 128] * K_lds[16, 128]^T -> v[48..55] (4 WMMAs!) ---
    %assign _r 48
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    %assign _kc 0
    %rep 4
    R4_DS_LOAD_B128      56, 6, (_kc * 64 + 0)
    R4_DS_LOAD_B128      60, 6, (_kc * 64 + 16)
    R4_S_WAIT_DSCNT      0
    G1250_V_WMMA_F32_16X16X32_BF16 48, (16 + _kc * 8), 56, 48
    %assign _kc _kc + 1
    %endrep

    ; --- Step 3: Online Softmax over 16 keys (lane_half==0 holds S[m=0..7, k=lane_row]) ---
    ; Mask out k_base + lane_row >= total_keys with -1e30f (wait for WMMA write to v[48:55]!)
    R4_V_ADD_NC_U32_E32  9, 35, 1                   ; v9 = k_base + lane_row
    R4_V_CMP_LE_U32_E32  34, 9                      ; vcc = (k_base + lane_row >= total_keys)
    R4_V_MOV_B32_LIT     10, 0xF1800000             ; -1e30f
    times 1 dd 0x7e000000    ; v_nop. Fourth VALU slot before the mask reads WMMA result v48.
    R4_S_NOP             12
    %assign _m 0
    %rep 8
    R4_V_CNDMASK_B32_E32 (48 + _m), R_VSRC(48 + _m), 10
    %assign _m _m + 1
    %endrep

    ; For each token m = 0..7: max over 16 keys, exp2, sum, rescale O[m,:], store P to P_lds!
    R4_V_LSHLREV_B32_E32 11, R_IMM(2), 1            ; v11 = lane_row * 4 (P_lds col off)
    R4_V_ADD_NC_U32_E32  11, 38, 11                 ; v11 = p_lds_base + lane_row * 4

    %assign _m 0
    %rep 8
        ; 4-step XOR max over lanes 0..15
        R4_V_MOV_B32_E32     12, R_VSRC(48 + _m)
        %assign _xor 8
        %rep 4
        R4_V_XOR_B32_E32     13, R_IMM(_xor), 1
        R4_V_LSHLREV_B32_E32 13, R_IMM(2), 13
        R4_DS_BPERMUTE_B32   14, 13, 12
        R4_S_WAIT_DSCNT      0
        R4_V_MAX_NUM_F32_E32 12, R_VSRC(12), 14
        %assign _xor _xor >> 1
        %endrep
        R4_V_READFIRSTLANE_B32 40, 12               ; s40 = m_tile

        ; m_new = max(m_old[m], m_tile) -> v13, alpha = exp2(m_old[m] - m_new) -> v14 / s42
        R4_V_MOV_B32_E32     12, (48 + _m)
        R4_V_MAX_NUM_F32_E32 13, 40, 12             ; v13 = m_new
        R4_V_SUB_F32_E32     15, (48 + _m), 13      ; m_old - m_new
        R4_V_EXP_F32_E32     15, R_VSRC(15)         ; v15 = alpha (kept in v15 across bpermute!)
        R4_V_READFIRSTLANE_B32 (48 + _m), 13        ; m_old[m] = m_new
        R4_V_READFIRSTLANE_B32 42, 15               ; s42 = alpha

        ; P[m, k] = exp2(S[m, k] - m_new) -> v[48 + _m]
        R4_V_SUB_F32_E32     12, R_VSRC(48 + _m), 13
        R4_V_EXP_F32_E32     (48 + _m), R_VSRC(12)

        ; 4-step XOR sum of P[m, 0..15] -> l_tile in v12
        R4_V_MOV_B32_E32     12, R_VSRC(48 + _m)
        %assign _xor 8
        %rep 4
        R4_V_XOR_B32_E32     13, R_IMM(_xor), 1
        R4_V_LSHLREV_B32_E32 13, R_IMM(2), 13
        R4_DS_BPERMUTE_B32   14, 13, 12
        R4_S_WAIT_DSCNT      0
        R4_V_ADD_F32_E32     12, R_VSRC(12), 14
        %assign _xor _xor >> 1
        %endrep
        R4_V_FMA_F32         12, (56 + _m), R_VSRC(15), R_VSRC(12) ; l_new = l_old * alpha + l_tile
        R4_V_READFIRSTLANE_B32 (56 + _m), 12        ; l_old[m] = l_new

        ; Rescale O[m, 0..127] *= alpha across all 8 N-tiles!
        %assign _dt 0
        %rep 8
        R4_V_MUL_F32_E32     (64 + _dt * 8 + _m), 42, (64 + _dt * 8 + _m)
        %assign _dt _dt + 1
        %endrep

        ; Store P[m, k] (lane_half == 0) to P_lds[wave_id][m * 64 + k * 4]
        R4_V_CMP_EQ_U32_E32  R_IMM(0), 2
        R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
        R4_DS_STORE_B32      11, (48 + _m), (_m * 64)
        R4_S_MOV_B32         S_EXEC_LO, 45

        %assign _m _m + 1
    %endrep
    R4_S_WAIT_DSCNT      0

    ; --- Step 4: Load P[0..7, 0..15] from P_lds into WMMA A-layout (v[48..55]) ---
    %assign _r 48
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2                ; lane_half == 0
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_V_CMP_GT_U32_E32  R_IMM(8), 1                ; lane_row < 8
    R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p_a_done

    R4_V_LSHLREV_B32_E32 11, R_IMM(6), 1            ; lane_row * 64
    R4_V_ADD_NC_U32_E32  11, 38, 11                 ; p_lds_base + lane_row * 64
    R4_DS_LOAD_B128      56, 11, 0
    R4_DS_LOAD_B128      60, 11, 16
    R4_S_WAIT_DSCNT      0
    PACK_2F32_BF16       48, 56, 57
    PACK_2F32_BF16       49, 58, 59
    PACK_2F32_BF16       50, 60, 61
    PACK_2F32_BF16       51, 62, 63

    R4_DS_LOAD_B128      56, 11, 32
    R4_DS_LOAD_B128      60, 11, 48
    R4_S_WAIT_DSCNT      0
    PACK_2F32_BF16       52, 56, 57
    PACK_2F32_BF16       53, 58, 59
    PACK_2F32_BF16       54, 60, 61
    PACK_2F32_BF16       55, 62, 63
.p_a_done:
    R4_S_MOV_B32         S_EXEC_LO, 45

    ; --- Step 5: O += P[8, 16] * V_lds[16, 128] (8 WMMAs across dt = 0..7) ---
    %assign _dt 0
    %rep 8
        ; Zero v[56..63] for lane_half == 1
        %assign _r 56
        %rep 8
        R4_V_MOV_B32_E32     _r, R_IMM(0)
        %assign _r _r + 1
        %endrep

        R4_V_CMP_EQ_U32_E32  R_IMM(0), 2            ; lane_half == 0 loads V^T[d, k=0..15]
        R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
        %assign _k 0
        %rep 8
        R4_DS_LOAD_B32       (56 + _k), 8, (_k * KV_ROW_STRIDE + _dt * 32)
        %assign _k _k + 1
        %endrep
        R4_S_WAIT_DSCNT      0
        R4_V_PERM_B32        56, R_VSRC(57), R_VSRC(56), R_VSRC(7)
        R4_V_PERM_B32        57, R_VSRC(59), R_VSRC(58), R_VSRC(7)
        R4_V_PERM_B32        58, R_VSRC(61), R_VSRC(60), R_VSRC(7)
        R4_V_PERM_B32        59, R_VSRC(63), R_VSRC(62), R_VSRC(7)

        R4_DS_LOAD_B32       60, 8, (8  * KV_ROW_STRIDE + _dt * 32)
        R4_DS_LOAD_B32       61, 8, (9  * KV_ROW_STRIDE + _dt * 32)
        R4_DS_LOAD_B32       62, 8, (10 * KV_ROW_STRIDE + _dt * 32)
        R4_DS_LOAD_B32       63, 8, (11 * KV_ROW_STRIDE + _dt * 32)
        R4_DS_LOAD_B32       12, 8, (12 * KV_ROW_STRIDE + _dt * 32)
        R4_DS_LOAD_B32       13, 8, (13 * KV_ROW_STRIDE + _dt * 32)
        R4_DS_LOAD_B32       14, 8, (14 * KV_ROW_STRIDE + _dt * 32)
        R4_DS_LOAD_B32       15, 8, (15 * KV_ROW_STRIDE + _dt * 32)
        R4_S_WAIT_DSCNT      0
        R4_V_PERM_B32        60, R_VSRC(61), R_VSRC(60), R_VSRC(7)
        R4_V_PERM_B32        61, R_VSRC(63), R_VSRC(62), R_VSRC(7)
        R4_V_PERM_B32        62, R_VSRC(13), R_VSRC(12), R_VSRC(7)
        R4_V_PERM_B32        63, R_VSRC(15), R_VSRC(14), R_VSRC(7)
        R4_S_MOV_B32         S_EXEC_LO, 45

        G1250_V_WMMA_F32_16X16X32_BF16 (64 + _dt * 8), 48, 56, (64 + _dt * 8)
        %if _dt < 7
            times 4 dd 0x7e000000    ; v_nop. Protect v56 before the next V tile.
        %else
            times 2 dd 0x7e000000    ; v_nop. Two more VALU slots precede v48 reuse on the loop edge.
        %endif
        %assign _dt _dt + 1
    %endrep

    R4_S_BARRIER                                    ; ensure all waves finished reading K/V_lds
    R4_S_ADD_CO_U32      35, 35, R_IMM(16)
    R4_S_BRANCH          .tile_lp

.tiles_done:
    ; ========================================================================
    ; Final Normalize O[0..7, 0..127] *= rcp(l[0..7]) & Store BF16 -> out_bf16
    ; out_bf16 base = out + (req_idx << 14) + (h << 8); token stride = 2048 B
    ; ========================================================================
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2                ; only lane_half == 0 holds rows 0..7!
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .exit

    R4_S_LSHL_B32        29, 2,  R_IMM(14)
    R4_S_LSHL_B32        30, 26, R_IMM(8)
    R4_S_ADD_CO_U32      29, 29, 30
    R4_S_ADD_CO_U32      4,  4,  29
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_V_LSHLREV_B32_E32 10, R_IMM(1), 1            ; v10 = lane_row * 2

    %assign _m 0
    %rep 8
        R4_V_MOV_B32_E32     12, (56 + _m)
        R4_V_RCP_F32_E32     12, R_VSRC(12)
        %assign _dt 0
        %rep 8
            R4_V_MUL_F32_E32     13, R_VSRC(64 + _dt * 8 + _m), 12
            R4_V_LSHRREV_B32_E32 14, R_IMM(16), 13
            R4_V_AND_B32_E32     14, R_IMM(1), 14
            R4_V_ADD_NC_U32_E32  15, 36, 13
            R4_V_ADD_NC_U32_E32  15, R_VSRC(14), 15
            R4_V_LSHRREV_B32_E32 15, R_IMM(16), 15
            G1250_GLOBAL_STORE_B16 10, 15, 4, (_m * 2048 + _dt * 32)
            %assign _dt _dt + 1
        %endrep
        %assign _m _m + 1
    %endrep

    R4_S_WAIT_STORECNT   0
.exit:
    R4_S_ENDPGM
