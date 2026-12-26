; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/kernels/k_df_causal_gqa_splitkv.asm
; RDNA4 (gfx1201) GQA-8 Grouped Split-KV Causal Sliding-Window Attention
;
; Replaces single-wave sequential k_df_causal_gqa.asm:
;   - GQA-8 Grouped: 1 WG (block_x = 64 = 2 Wave32s) handles ALL 8 Q heads of
;     a (tok, kvh) group simultaneously (Wave 0: Q heads kvh*8+0..3,
;     Wave 1: Q heads kvh*8+4..7), sharing K/V loads in L0/L1 (8x less KV BW!).
;   - 128-bit coalesced vector loads: each lane (0..31) owns 4 contiguous dims
;     (d = lane*4 .. lane*4+3) -> 1 GLOBAL_LOAD_B128 for K and 1 for V!
;   - ZERO LDS and ZERO s_barrier in the entire kernel! Wave32 dot reductions
;     use 4 single-cycle DPP ops + 1 ds_bpermute_b32(lane ^ 16).
;   - Split-KV across n_splits = (1 << split_shift) WGs per (tok, kvh) saturates
;     all 64 CUs on Navi 48 even at L_ctx = 512..2048!
;
; Outputs partial (acc[128], m, l) per (tok, h, sp) to feed k_df_gqa_reduce.asm:
;   partial_acc[ ((tok*16 + h) * n_splits + sp) * 128 + d ]  (float)
;   partial_ml [ ((tok*16 + h) * n_splits + sp) * 2 + {0:m, 1:l} ] (float)
;
; Kernarg (64B):
;   +0x00: u64 partial_acc (float[B * 16 * n_splits * 128])
;   +0x08: u64 partial_ml  (float[B * 16 * n_splits * 2])
;   +0x10: u64 Q           (float[B, 16, 128])
;   +0x18: u64 K_blk       (float[B, 2, 128])
;   +0x20: u64 V_blk       (float[B, 2, 128])
;   +0x28: u64 K_ring      (float[2048, 2, 128])
;   +0x30: u64 V_ring      (float[2048, 2, 128])
;   +0x38: u32 ring_begin
;   +0x3C: u32 ring_end
;   +0x40: u32 split_shift (log2(n_splits), e.g. 0..5 -> 1..32 splits)
;   +0x44: u32 reserved
;
; Launch: block_x = 64, grid_x = (B * 2 * (1 << split_shift)) * 64, lds_bytes = 0
; VGPRs: 60 (v0..v59)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 80, 0, 60, 0, 0x80
times (256 - 64) db 0

; 4-way interleaved Wave32 sum reduction (v50..v53) -> ALL 32 lanes hold exact full sum!
; Uses v54 = (lane ^ 16) * 4, clobbers v55..v58. ZERO LDS, ZERO barriers!
%macro WAVE32_RED4_ALL 0
    R4_V_ADD_F32_DPP     50, 50, 50, 0x00B1
    R4_V_ADD_F32_DPP     51, 51, 51, 0x00B1
    R4_V_ADD_F32_DPP     52, 52, 52, 0x00B1
    R4_V_ADD_F32_DPP     53, 53, 53, 0x00B1
    R4_V_ADD_F32_DPP     50, 50, 50, 0x004E
    R4_V_ADD_F32_DPP     51, 51, 51, 0x004E
    R4_V_ADD_F32_DPP     52, 52, 52, 0x004E
    R4_V_ADD_F32_DPP     53, 53, 53, 0x004E
    R4_V_ADD_F32_DPP     50, 50, 50, 0x0164
    R4_V_ADD_F32_DPP     51, 51, 51, 0x0164
    R4_V_ADD_F32_DPP     52, 52, 52, 0x0164
    R4_V_ADD_F32_DPP     53, 53, 53, 0x0164
    R4_V_ADD_F32_DPP     50, 50, 50, 0x0168
    R4_V_ADD_F32_DPP     51, 51, 51, 0x0168
    R4_V_ADD_F32_DPP     52, 52, 52, 0x0168
    R4_V_ADD_F32_DPP     53, 53, 53, 0x0168

    R4_DS_BPERMUTE_B32   55, 54, 50
    R4_DS_BPERMUTE_B32   56, 54, 51
    R4_DS_BPERMUTE_B32   57, 54, 52
    R4_DS_BPERMUTE_B32   58, 54, 53
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     50, R_VSRC(50), 55
    R4_V_ADD_F32_E32     51, R_VSRC(51), 56
    R4_V_ADD_F32_E32     52, R_VSRC(52), 57
    R4_V_ADD_F32_E32     53, R_VSRC(53), 58
%endmacro

; Online softmax update for one Q head:
; %1 = dot_v (50..53), %2 = m_v (34..37), %3 = l_v (38..41), %4 = acc_base_v (18,22,26,30)
; Uses v46..v49 = v[0..3], clobbers v55, v56, v57.
%macro ONLINE_SOFTMAX_HEAD 4
    R4_V_MUL_F32_LIT     %1, 0x3DB504F3, %1         ; score = dot * (1/sqrt(128))
    R4_V_MAX_NUM_F32_E32 55, R_VSRC(%2), %1         ; v55 = m_new = max(m, score)
    R4_V_SUB_F32_E32     56, R_VSRC(%2), 55         ; m - m_new
    R4_V_MUL_F32_LIT     56, 0x3FB8AA3B, 56         ; * log2(e)
    R4_V_EXP_F32_E32     56, R_VSRC(56)             ; v56 = alpha
    R4_V_SUB_F32_E32     57, R_VSRC(%1), 55         ; score - m_new
    R4_V_MUL_F32_LIT     57, 0x3FB8AA3B, 57
    R4_V_EXP_F32_E32     57, R_VSRC(57)             ; v57 = p

    R4_V_MUL_F32_E32     %3, R_VSRC(%3), 56         ; l = l * alpha + p
    R4_V_ADD_F32_E32     %3, R_VSRC(%3), 57
    R4_V_MOV_B32_E32     %2, R_VSRC(55)             ; m = m_new

    R4_V_MUL_F32_E32     (%4 + 0), R_VSRC(%4 + 0), 56
    R4_V_MUL_F32_E32     (%4 + 1), R_VSRC(%4 + 1), 56
    R4_V_MUL_F32_E32     (%4 + 2), R_VSRC(%4 + 2), 56
    R4_V_MUL_F32_E32     (%4 + 3), R_VSRC(%4 + 3), 56
    R4_V_FMAC_F32_E32    (%4 + 0), R_VSRC(57), 46
    R4_V_FMAC_F32_E32    (%4 + 1), R_VSRC(57), 47
    R4_V_FMAC_F32_E32    (%4 + 2), R_VSRC(57), 48
    R4_V_FMAC_F32_E32    (%4 + 3), R_VSRC(57), 49
%endmacro

    ; --- Load kernargs ---
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = grp * n_splits + sp
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=p_acc, s[6:7]=p_ml, s[8:9]=Q, s[10:11]=K_blk
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=V_blk, s[14:15]=K_ring, s[16:17]=V_ring, s18=ring_begin, s19=ring_end
    R4_S_LOAD_B64        20, 0, 64                  ; s20=split_shift, s21=res
    R4_S_WAIT_KMCNT      0

    ; n_splits = 1 << split_shift -> s21; mask = n_splits - 1 -> s22
    R4_S_MOV_B32         21, R_IMM(1)
    R4_S_LSHL_B32        21, 21, 20                 ; s21 = n_splits
    R4_S_SUB_CO_U32      22, 21, R_IMM(1)           ; s22 = n_splits - 1
    R4_S_LSHR_B32        23, 2, 20                  ; s23 = grp = tok * 2 + kvh
    R4_S_AND_B32         24, 2, 22                  ; s24 = sp (0..n_splits-1)
    R4_S_LSHR_B32        25, 23, R_IMM(1)           ; s25 = tok (0..B-1)
    R4_S_AND_B32         26, 23, R_IMM(1)           ; s26 = kvh (0 or 1)

    ; Compute sliding window: first = clamp(max(ring_begin, ring_end + tok - 2047), 0, ring_end)
    R4_S_ADD_CO_U32      27, 19, 25                 ; ring_end + tok
    R4_S_MOV_B32_LIT     28, 2047
    R4_S_CMP_LT_U32      28, 27
    R4_S_CBRANCH_SCC1    .win_sub
    R4_S_MOV_B32         27, R_IMM(0)
    R4_S_BRANCH          .win_max
.win_sub:
    R4_S_SUB_CO_U32      27, 27, 28
.win_max:
    R4_S_CMP_LT_U32      27, 18
    R4_S_CBRANCH_SCC0    .win_min
    R4_S_MOV_B32         27, 18
.win_min:
    R4_S_CMP_LT_U32      19, 27
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_MOV_B32         27, 19
.win_done:
    ; s27 = first, s28 = n_ctx = ring_end - first, s29 = total_keys = n_ctx + tok + 1
    R4_S_SUB_CO_U32      28, 19, 27
    R4_S_ADD_CO_U32      29, 28, 25
    R4_S_ADD_CO_U32      29, 29, R_IMM(1)

    ; Split range: chunk = (total_keys + n_splits - 1) >> split_shift
    R4_S_ADD_CO_U32      30, 29, 22
    R4_S_LSHR_B32        30, 30, 20                 ; s30 = chunk
    R4_S_MUL_I32         31, 24, 30                 ; s31 = k_start = sp * chunk
    R4_S_ADD_CO_U32      32, 31, 30                 ; s32 = k_end = k_start + chunk
    R4_S_CMP_LT_U32      29, 32
    R4_S_CBRANCH_SCC0    .kend_ok
    R4_S_MOV_B32         32, 29
.kend_ok:

    ; Precompute lane offsets:
    ; v1  = (tid & 31) * 16  (byte offset for 128-bit load/store of 4 contiguous dims!)
    ; v54 = ((tid & 31) ^ 16) * 4  (bpermute peer addr for Wave32 sum)
    ; v59 = (tid >> 5)       (wave_id: 0 or 1)
    R4_V_AND_B32_E32     1,  R_IMM(31), 0
    R4_V_XOR_B32_E32     54, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 54, R_IMM(2),  54
    R4_V_LSHLREV_B32_E32 1,  R_IMM(4),  1
    R4_V_LSHRREV_B32_E32 59, R_IMM(5),  0

    ; Initialize online softmax state for 4 Q heads: m=-inf, l=0, acc=0
    R4_V_MOV_B32_LIT     34, 0xFF800000
    R4_V_MOV_B32_LIT     35, 0xFF800000
    R4_V_MOV_B32_LIT     36, 0xFF800000
    R4_V_MOV_B32_LIT     37, 0xFF800000
    R4_V_MOV_B32_E32     38, R_IMM(0)
    R4_V_MOV_B32_E32     39, R_IMM(0)
    R4_V_MOV_B32_E32     40, R_IMM(0)
    R4_V_MOV_B32_E32     41, R_IMM(0)
%assign _r 18
%rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    ; Early exit to store empty split (m=-inf, l=0) if k_start >= k_end
    R4_S_CMP_LT_U32      31, 32
    R4_S_CBRANCH_SCC0    .write_partials

    ; Load 4 Q heads for this wave:
    ; base_h = grp * 8 + wave_id * 4 -> byte off = grp * 4096 + wave_id * 2048 + lane*16
    R4_S_LSHL_B32        33, 23, R_IMM(12)          ; grp * 4096
    R4_S_ADD_CO_U32      8,  8,  33
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_V_LSHLREV_B32_E32 55, R_IMM(11), 59          ; wave_id * 2048
    R4_V_ADD_NC_U32_E32  55, R_VSRC(55), 1          ; + lane * 16

    R4_GLOBAL_LOAD_B128  2,  55, 8, 0               ; q0[0..3]
    R4_GLOBAL_LOAD_B128  6,  55, 8, 512             ; q1[0..3]
    R4_GLOBAL_LOAD_B128  10, 55, 8, 1024            ; q2[0..3]
    R4_GLOBAL_LOAD_B128  14, 55, 8, 1536            ; q3[0..3]

    ; Advance K_blk, V_blk, K_ring, V_ring by kvh * 512
    R4_S_LSHL_B32        33, 26, R_IMM(9)
    R4_S_ADD_CO_U32      10, 10, 33
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 33
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 33
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 33
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)

    R4_S_MOV_B32_LIT     33, 2047                   ; ring mask

    ; ========================================================================
    ; Main Split-KV Loop: k_idx = s31 .. s32-1 (ZERO BARRIERS, 128-bit K/V!)
    ; ========================================================================
.kv_loop:
    R4_S_CMP_LT_U32      31, 28                     ; k_idx < n_ctx?
    R4_S_CBRANCH_SCC0    .use_blk

    ; Ring slot = (first + k_idx) & 2047; byte off = slot << 10
    R4_S_ADD_CO_U32      34, 27, 31
    R4_S_AND_B32         34, 34, 33
    R4_S_LSHL_B32        34, 34, R_IMM(10)
    R4_S_ADD_CO_U32      36, 14, 34
    R4_S_ADD_CO_CI_U32   37, 15, R_IMM(0)
    R4_GLOBAL_LOAD_B128  42, 1, 36, 0               ; k[0..3]
    R4_S_ADD_CO_U32      36, 16, 34
    R4_S_ADD_CO_CI_U32   37, 17, R_IMM(0)
    R4_GLOBAL_LOAD_B128  46, 1, 36, 0               ; v[0..3]
    R4_S_BRANCH          .do_dot

.use_blk:
    R4_S_SUB_CO_U32      34, 31, 28
    R4_S_LSHL_B32        34, 34, R_IMM(10)
    R4_S_ADD_CO_U32      36, 10, 34
    R4_S_ADD_CO_CI_U32   37, 11, R_IMM(0)
    R4_GLOBAL_LOAD_B128  42, 1, 36, 0               ; k[0..3]
    R4_S_ADD_CO_U32      36, 12, 34
    R4_S_ADD_CO_CI_U32   37, 13, R_IMM(0)
    R4_GLOBAL_LOAD_B128  46, 1, 36, 0               ; v[0..3]

.do_dot:
    R4_S_WAIT_LOADCNT    0

    ; 4-head partial dot products (4 dims/lane)
    R4_V_MUL_F32_E32     50, R_VSRC(2),  42
    R4_V_MUL_F32_E32     51, R_VSRC(6),  42
    R4_V_MUL_F32_E32     52, R_VSRC(10), 42
    R4_V_MUL_F32_E32     53, R_VSRC(14), 42
    R4_V_FMAC_F32_E32    50, R_VSRC(3),  43
    R4_V_FMAC_F32_E32    51, R_VSRC(7),  43
    R4_V_FMAC_F32_E32    52, R_VSRC(11), 43
    R4_V_FMAC_F32_E32    53, R_VSRC(15), 43
    R4_V_FMAC_F32_E32    50, R_VSRC(4),  44
    R4_V_FMAC_F32_E32    51, R_VSRC(8),  44
    R4_V_FMAC_F32_E32    52, R_VSRC(12), 44
    R4_V_FMAC_F32_E32    53, R_VSRC(16), 44
    R4_V_FMAC_F32_E32    50, R_VSRC(5),  45
    R4_V_FMAC_F32_E32    51, R_VSRC(9),  45
    R4_V_FMAC_F32_E32    52, R_VSRC(13), 45
    R4_V_FMAC_F32_E32    53, R_VSRC(17), 45

    ; Wave32 DPP + bpermute reduction (ZERO BARRIERS!)
    WAVE32_RED4_ALL

    ; Online softmax update for all 4 heads in this wave
    ONLINE_SOFTMAX_HEAD  50, 34, 38, 18
    ONLINE_SOFTMAX_HEAD  51, 35, 39, 22
    ONLINE_SOFTMAX_HEAD  52, 36, 40, 26
    ONLINE_SOFTMAX_HEAD  53, 37, 41, 30

    R4_S_ADD_CO_U32      31, 31, R_IMM(1)
    R4_S_CMP_LT_U32      31, 32
    R4_S_CBRANCH_SCC1    .kv_loop

    ; ========================================================================
    ; Store partial_acc[tok, h, sp, 128] & partial_ml[tok, h, sp, 2]
    ; ========================================================================
.write_partials:
    ; Head stride in partial_acc = n_splits * 512 bytes (s34)
    ; Head stride in partial_ml  = n_splits * 8 bytes   (s35)
    ; Base head for grp = grp * 8 -> s33
    R4_S_LSHL_B32        33, 23, R_IMM(3)           ; grp * 8
    R4_S_LSHL_B32        34, 21, R_IMM(9)           ; n_splits * 512
    R4_S_LSHL_B32        35, 21, R_IMM(3)           ; n_splits * 8

    ; Advance p_acc (s[4:5]) by (grp*8 * n_splits + sp) * 512
    R4_S_MUL_I32         36, 33, 21                 ; grp*8 * n_splits
    R4_S_ADD_CO_U32      36, 36, 24                 ; + sp
    R4_S_LSHL_B32        37, 36, R_IMM(9)           ; * 512
    R4_S_ADD_CO_U32      4,  4,  37
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    ; Advance p_ml (s[6:7]) by (grp*8 * n_splits + sp) * 8
    R4_S_LSHL_B32        37, 36, R_IMM(3)           ; * 8
    R4_S_ADD_CO_U32      6,  6,  37
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    ; Wave offset: wave_id * 4 * head_stride
    ; v55 = wave_id * 4 * (n_splits * 512) + lane*16
    R4_S_LSHL_B32        38, 34, R_IMM(2)           ; 4 * acc_head_stride
    R4_V_MUL_LO_U32      55, R_VSRC(59), 38
    R4_V_ADD_NC_U32_E32  55, R_VSRC(55), 1          ; + lane*16

    R4_GLOBAL_STORE_B32  55, 18, 4, 0
    R4_GLOBAL_STORE_B32  55, 19, 4, 4
    R4_GLOBAL_STORE_B32  55, 20, 4, 8
    R4_GLOBAL_STORE_B32  55, 21, 4, 12
    R4_V_ADD_NC_U32_E32  55, 34, 55
    R4_GLOBAL_STORE_B32  55, 22, 4, 0
    R4_GLOBAL_STORE_B32  55, 23, 4, 4
    R4_GLOBAL_STORE_B32  55, 24, 4, 8
    R4_GLOBAL_STORE_B32  55, 25, 4, 12
    R4_V_ADD_NC_U32_E32  55, 34, 55
    R4_GLOBAL_STORE_B32  55, 26, 4, 0
    R4_GLOBAL_STORE_B32  55, 27, 4, 4
    R4_GLOBAL_STORE_B32  55, 28, 4, 8
    R4_GLOBAL_STORE_B32  55, 29, 4, 12
    R4_V_ADD_NC_U32_E32  55, 34, 55
    R4_GLOBAL_STORE_B32  55, 30, 4, 0
    R4_GLOBAL_STORE_B32  55, 31, 4, 4
    R4_GLOBAL_STORE_B32  55, 32, 4, 8
    R4_GLOBAL_STORE_B32  55, 33, 4, 12

    ; Lane 0 of each wave writes (m, l) for its 4 heads
    R4_V_AND_B32_E32     56, R_IMM(31), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 56
    R4_S_AND_SAVEEXEC_B32 39, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_S_LSHL_B32        38, 35, R_IMM(2)           ; 4 * ml_head_stride
    R4_V_MUL_LO_U32      55, R_VSRC(59), 38
    R4_GLOBAL_STORE_B32  55, 34, 6, 0               ; m0
    R4_GLOBAL_STORE_B32  55, 38, 6, 4               ; l0
    R4_V_ADD_NC_U32_E32  55, 35, 55
    R4_GLOBAL_STORE_B32  55, 35, 6, 0               ; m1
    R4_GLOBAL_STORE_B32  55, 39, 6, 4               ; l1
    R4_V_ADD_NC_U32_E32  55, 35, 55
    R4_GLOBAL_STORE_B32  55, 36, 6, 0               ; m2
    R4_GLOBAL_STORE_B32  55, 40, 6, 4               ; l2
    R4_V_ADD_NC_U32_E32  55, 35, 55
    R4_GLOBAL_STORE_B32  55, 37, 6, 0               ; m3
    R4_GLOBAL_STORE_B32  55, 41, 6, 4               ; l3

.done:
    R4_S_ENDPGM
