; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_gqa_verify_fused_w64g_bf16.asm
; Fused 1-Pass 64-WG (2Q-per-Wave x 8 or 16 splits/WG) Verify GQA +
; 2-Stage Parallel LDS Tree Merge + Weightless O-Norm + Sigmoid Gate -> RNE BF16
; Target: gfx1250, Wave32
;
; Key optimizations:
; 1. 64-WG 2Q-per-Wave register-shared KV (B=8 TP8 -> 64 WGs, B=16 TP8 -> 128 WGs):
; - Each Wave32 holds 2 Q heads sharing 1 kv_h -> 2x fewer KV global loads
; and 2x fewer BF16 unpacks, balancing L2/TCP bandwidth and CU compute!
; - ZERO inner-loop S_BARRIERs; 2-bank software-pipelined 4-token KV prefetch!
; - Overlaps Head 0 DS_BPERMUTE latency with Head 1 dot+DPP compute!
; 2. 1-Pass Fused 2-Stage Parallel LDS Tree Merge (4.5 KiB @ sp8, 8.75 KiB @ sp16):
; - Stage 1: Waves 0..7 merge 2 heads x 4 groups in parallel!
; - Stage 2: Waves 0..1 finalize both heads (O-Norm + sigmoid + RNE BF16) in parallel!
; 3. Completely DELETES #4 k_gqa_splitkv_merge_bf16_w8g, ws.sk_partials traffic, and
; 62 AQL bar=1 dispatches/step!
;
; Build variants (default SPLITS=16, override with -DSPLITS=8):
; SPLITS=8: block_x = 256, grid_x = (B * (q_heads_pg / 2)) * 256, lds_bytes = 4608
; SPLITS=16: block_x = 512, grid_x = (B * (q_heads_pg / 2)) * 512, lds_bytes = 8960
;
; Kernarg (80B):
; +0x00: u64 out_bf16 (bf16[B, q_heads_pg, 64] = ws.x_bf16)
; +0x08: u64 qkv_in (f32[B, q_heads_pg, 64])
; +0x10: u64 k_cache (bf16[max_seq, kv_heads_pg, 64], 128B/head)
; +0x18: u64 v_cache (bf16[max_seq, kv_heads_pg, 64], 128B/head)
; +0x20: u64 attn_gate (f32[B, q_heads_pg, 64])
; +0x28: u32 base_pos
; +0x2C: u32 B
; +0x30: u32 is_full_attn (0 = SWA window 2048, 1 = Full causal)
; +0x34: u32 q_heads_pg (16 in TP8, 32 in TP4)
; +0x38: u32 kv_heads_pg (2 in TP8, 4 in TP4)
; +0x3C: u32 _pad
; +0x40: u64 out_f32 (optional f32[B, q_heads_pg, 64]; 0 = BF16 only)
; +0x48: u64 _pad2
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifndef SPLITS
%define SPLITS 16
%endif

%if SPLITS == 8
  %define SPLIT_SHIFT 3
  %define SPLIT_ROUND 7
  %define GROUP_SZ    2
  %define LDS_BYTES   4608
%elif SPLITS == 16
  %define SPLIT_SHIFT 4
  %define SPLIT_ROUND 15
  %define GROUP_SZ    4
  %define LDS_BYTES   8960
%elif SPLITS == 32
  %define SPLIT_SHIFT 5
  %define SPLIT_ROUND 31
  %define GROUP_SZ    8
  %define LDS_BYTES   17408
%else
  %error "SPLITS must be 8, 16, or 32"
%endif

%define SLOT_STRIDE     272
%define GROUP_STRIDE    (GROUP_SZ * SLOT_STRIDE)
%define HEAD_LDS_STRIDE (SPLITS * SLOT_STRIDE)

; Issue 4x K + 4x V BF16 global loads into (k_base..+3, v_base..+3) and advance k_ptr, v_ptr
; Uses v[14:17] = lane*4 + {0,1,2,3}*kv_stride, s[8:9]=k_ptr, s[10:11]=v_ptr, s27=4*kv_stride
%macro LOAD_KV4 2 ; k_base, v_base
    R4_GLOBAL_LOAD_B32   (%1)+0, 14, 8,  0
    R4_GLOBAL_LOAD_B32   (%1)+1, 15, 8,  0
    R4_GLOBAL_LOAD_B32   (%1)+2, 16, 8,  0
    R4_GLOBAL_LOAD_B32   (%1)+3, 17, 8,  0
    R4_GLOBAL_LOAD_B32   (%2)+0, 14, 10, 0
    R4_GLOBAL_LOAD_B32   (%2)+1, 15, 10, 0
    R4_GLOBAL_LOAD_B32   (%2)+2, 16, 10, 0
    R4_GLOBAL_LOAD_B32   (%2)+3, 17, 10, 0
    R4_S_ADD_CO_U32      8,  8,  27
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 27
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
%endmacro

; Full 4-token step across BOTH Q heads sharing unpacked K0..K3 and V0..V3,
; overlapping Head 0 DS_BPERMUTE with Head 1 dot+DPP!
%macro KV_BATCH4_2Q 2 ; k_base, v_base
    ; 1. Unpack K0..K3 ONCE into v[35:42]
    R4_V_LSHLREV_B32_E32 35, R_IMM(16), (%1)+0
    R4_V_AND_B32_E32     36, 31, (%1)+0
    R4_V_LSHLREV_B32_E32 37, R_IMM(16), (%1)+1
    R4_V_AND_B32_E32     38, 31, (%1)+1
    R4_V_LSHLREV_B32_E32 39, R_IMM(16), (%1)+2
    R4_V_AND_B32_E32     40, 31, (%1)+2
    R4_V_LSHLREV_B32_E32 41, R_IMM(16), (%1)+3
    R4_V_AND_B32_E32     42, 31, (%1)+3

    ; 2. Head 0 dot + 4-way DPP -> v[43:46], then issue 4x DS_BPERMUTE -> v[47:50]
    R4_V_MUL_F32_E32     43, R_VSRC(2), 35
    R4_V_FMAC_F32_E32    43, R_VSRC(3), 36
    R4_V_MUL_F32_E32     44, R_VSRC(2), 37
    R4_V_FMAC_F32_E32    44, R_VSRC(3), 38
    R4_V_MUL_F32_E32     45, R_VSRC(2), 39
    R4_V_FMAC_F32_E32    45, R_VSRC(3), 40
    R4_V_MUL_F32_E32     46, R_VSRC(2), 41
    R4_V_FMAC_F32_E32    46, R_VSRC(3), 42

    R4_V_ADD_F32_DPP     43, 43, 43, 0x00B1
    R4_V_ADD_F32_DPP     44, 44, 44, 0x00B1
    R4_V_ADD_F32_DPP     45, 45, 45, 0x00B1
    R4_V_ADD_F32_DPP     46, 46, 46, 0x00B1
    R4_V_ADD_F32_DPP     43, 43, 43, 0x004E
    R4_V_ADD_F32_DPP     44, 44, 44, 0x004E
    R4_V_ADD_F32_DPP     45, 45, 45, 0x004E
    R4_V_ADD_F32_DPP     46, 46, 46, 0x004E
    R4_V_ADD_F32_DPP     43, 43, 43, 0x0164
    R4_V_ADD_F32_DPP     44, 44, 44, 0x0164
    R4_V_ADD_F32_DPP     45, 45, 45, 0x0164
    R4_V_ADD_F32_DPP     46, 46, 46, 0x0164
    R4_V_ADD_F32_DPP     43, 43, 43, 0x0168
    R4_V_ADD_F32_DPP     44, 44, 44, 0x0168
    R4_V_ADD_F32_DPP     45, 45, 45, 0x0168
    R4_V_ADD_F32_DPP     46, 46, 46, 0x0168

    R4_DS_BPERMUTE_B32   47, 18, 43
    R4_DS_BPERMUTE_B32   48, 18, 44
    R4_DS_BPERMUTE_B32   49, 18, 45
    R4_DS_BPERMUTE_B32   50, 18, 46

    ; 3. Head 1 dot + 4-way DPP -> v[51:54] (COMPLETELY hides Head 0 DS_BPERMUTE latency!)
    R4_V_MUL_F32_E32     51, R_VSRC(8), 35
    R4_V_FMAC_F32_E32    51, R_VSRC(9), 36
    R4_V_MUL_F32_E32     52, R_VSRC(8), 37
    R4_V_FMAC_F32_E32    52, R_VSRC(9), 38
    R4_V_MUL_F32_E32     53, R_VSRC(8), 39
    R4_V_FMAC_F32_E32    53, R_VSRC(9), 40
    R4_V_MUL_F32_E32     54, R_VSRC(8), 41
    R4_V_FMAC_F32_E32    54, R_VSRC(9), 42

    R4_V_ADD_F32_DPP     51, 51, 51, 0x00B1
    R4_V_ADD_F32_DPP     52, 52, 52, 0x00B1
    R4_V_ADD_F32_DPP     53, 53, 53, 0x00B1
    R4_V_ADD_F32_DPP     54, 54, 54, 0x00B1
    R4_V_ADD_F32_DPP     51, 51, 51, 0x004E
    R4_V_ADD_F32_DPP     52, 52, 52, 0x004E
    R4_V_ADD_F32_DPP     53, 53, 53, 0x004E
    R4_V_ADD_F32_DPP     54, 54, 54, 0x004E
    R4_V_ADD_F32_DPP     51, 51, 51, 0x0164
    R4_V_ADD_F32_DPP     52, 52, 52, 0x0164
    R4_V_ADD_F32_DPP     53, 53, 53, 0x0164
    R4_V_ADD_F32_DPP     54, 54, 54, 0x0164
    R4_V_ADD_F32_DPP     51, 51, 51, 0x0168
    R4_V_ADD_F32_DPP     52, 52, 52, 0x0168
    R4_V_ADD_F32_DPP     53, 53, 53, 0x0168
    R4_V_ADD_F32_DPP     54, 54, 54, 0x0168

    ; Finish Head 0 scores (bpermutes already ready!)
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     43, R_VSRC(43), 47
    R4_V_ADD_F32_E32     44, R_VSRC(44), 48
    R4_V_ADD_F32_E32     45, R_VSRC(45), 49
    R4_V_ADD_F32_E32     46, R_VSRC(46), 50
    R4_V_READFIRSTLANE_B32 40, 43
    R4_V_READFIRSTLANE_B32 41, 44
    R4_V_READFIRSTLANE_B32 42, 45
    R4_V_READFIRSTLANE_B32 43, 46

    ; Issue Head 1 DS_BPERMUTE -> v[47:50]
    R4_DS_BPERMUTE_B32   47, 18, 51
    R4_DS_BPERMUTE_B32   48, 18, 52
    R4_DS_BPERMUTE_B32   49, 18, 53
    R4_DS_BPERMUTE_B32   50, 18, 54

    ; 4. Head 0 m_new + 5x V_SUB + 5x V_EXP_F32 INTERLEAVED with V0..V3 unpack!
    ; (Simultaneously hides Head 1 DS_BPERMUTE latency AND Head 0 V_EXP_F32 trans latency!)
    R4_V_MAX_NUM_F32_E32 43, 40, 6
    R4_V_MAX_NUM_F32_E32 43, 41, 43
    R4_V_MAX_NUM_F32_E32 43, 42, 43
    R4_V_MAX_NUM_F32_E32 43, 43, 43

    R4_V_SUB_F32_E32     44, R_VSRC(6), 43
    R4_V_SUB_F32_E32     45, 40, 43
    R4_V_SUB_F32_E32     46, 41, 43
    R4_V_EXP_F32_E32     44, R_VSRC(44)             ; alpha0
    R4_V_LSHLREV_B32_E32 35, R_IMM(16), (%2)+0
    R4_V_AND_B32_E32     36, 31, (%2)+0
    R4_V_EXP_F32_E32     45, R_VSRC(45)             ; p0_0
    R4_V_LSHLREV_B32_E32 37, R_IMM(16), (%2)+1
    R4_V_AND_B32_E32     38, 31, (%2)+1
    R4_V_EXP_F32_E32     46, R_VSRC(46)             ; p0_1
    R4_V_LSHLREV_B32_E32 39, R_IMM(16), (%2)+2
    R4_V_AND_B32_E32     40, 31, (%2)+2

    ; Wait for Head 1 DS_BPERMUTE (already ready!) and finish Head 1 scores -> s[44:47]
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     51, R_VSRC(51), 47
    R4_V_ADD_F32_E32     52, R_VSRC(52), 48
    R4_V_ADD_F32_E32     53, R_VSRC(53), 49
    R4_V_ADD_F32_E32     54, R_VSRC(54), 50
    R4_V_READFIRSTLANE_B32 44, 51
    R4_V_READFIRSTLANE_B32 45, 52
    R4_V_READFIRSTLANE_B32 46, 53
    R4_V_READFIRSTLANE_B32 47, 54

    ; Finish Head 0 p0_2, p0_3 exps interleaved with V3 unpack & Head 1 m_new
    R4_V_SUB_F32_E32     47, 42, 43
    R4_V_SUB_F32_E32     48, 43, 43
    R4_V_EXP_F32_E32     47, R_VSRC(47)             ; p0_2
    R4_V_LSHLREV_B32_E32 41, R_IMM(16), (%2)+3
    R4_V_AND_B32_E32     42, 31, (%2)+3
    R4_V_EXP_F32_E32     48, R_VSRC(48)             ; p0_3

    ; 5. Head 1 m_new + subs + 5x V_EXP_F32 interleaved with Head 0 rescale + V-FMA!
    R4_V_MAX_NUM_F32_E32 51, 44, 12
    R4_V_MAX_NUM_F32_E32 51, 45, 51
    R4_V_MAX_NUM_F32_E32 51, 46, 51
    R4_V_MAX_NUM_F32_E32 51, 47, 51

    R4_V_SUB_F32_E32     52, R_VSRC(12), 51
    R4_V_SUB_F32_E32     53, 44, 51
    R4_V_SUB_F32_E32     54, 45, 51

    R4_V_EXP_F32_E32     52, R_VSRC(52)             ; alpha1
    R4_V_ADD_F32_E32     49, R_VSRC(45), 46
    R4_V_ADD_F32_E32     50, R_VSRC(47), 48
    R4_V_EXP_F32_E32     53, R_VSRC(53)             ; p1_0
    R4_V_ADD_F32_E32     49, R_VSRC(49), 50
    R4_V_FMA_F32         7,  R_VSRC(7), R_VSRC(44), R_VSRC(49)
    R4_V_EXP_F32_E32     54, R_VSRC(54)             ; p1_1
    R4_V_MUL_F32_E32     4,  R_VSRC(4), 44
    R4_V_MUL_F32_E32     5,  R_VSRC(5), 44
    R4_V_MOV_B32_E32     6,  R_VSRC(43)

    R4_V_SUB_F32_E32     43, 46, 51
    R4_V_SUB_F32_E32     44, 47, 51
    R4_V_EXP_F32_E32     43, R_VSRC(43)             ; p1_2
    R4_V_FMAC_F32_E32    4,  R_VSRC(45), 35
    R4_V_FMAC_F32_E32    5,  R_VSRC(45), 36
    R4_V_FMAC_F32_E32    4,  R_VSRC(46), 37
    R4_V_FMAC_F32_E32    5,  R_VSRC(46), 38
    R4_V_EXP_F32_E32     44, R_VSRC(44)             ; p1_3
    R4_V_FMAC_F32_E32    4,  R_VSRC(47), 39
    R4_V_FMAC_F32_E32    5,  R_VSRC(47), 40
    R4_V_FMAC_F32_E32    4,  R_VSRC(48), 41
    R4_V_FMAC_F32_E32    5,  R_VSRC(48), 42

    ; Finish Head 1 rescale + V-FMA
    R4_V_ADD_F32_E32     49, R_VSRC(53), 54
    R4_V_ADD_F32_E32     50, R_VSRC(43), 44
    R4_V_ADD_F32_E32     49, R_VSRC(49), 50
    R4_V_FMA_F32         13, R_VSRC(13), R_VSRC(52), R_VSRC(49)
    R4_V_MUL_F32_E32     10, R_VSRC(10), 52
    R4_V_MUL_F32_E32     11, R_VSRC(11), 52
    R4_V_MOV_B32_E32     12, R_VSRC(51)

    R4_V_FMAC_F32_E32    10, R_VSRC(53), 35
    R4_V_FMAC_F32_E32    11, R_VSRC(53), 36
    R4_V_FMAC_F32_E32    10, R_VSRC(54), 37
    R4_V_FMAC_F32_E32    11, R_VSRC(54), 38
    R4_V_FMAC_F32_E32    10, R_VSRC(43), 39
    R4_V_FMAC_F32_E32    11, R_VSRC(43), 40
    R4_V_FMAC_F32_E32    10, R_VSRC(44), 41
    R4_V_FMAC_F32_E32    11, R_VSRC(44), 42
%endmacro

%macro STEP1_ONE_HEAD 1 ; head_vbase
    R4_V_MUL_F32_E32     43, R_VSRC((%1)+0), 35
    R4_V_FMAC_F32_E32    43, R_VSRC((%1)+1), 36
    R4_WAVE32_SUM_F32    43, 44
    R4_V_READFIRSTLANE_B32 40, 43

    R4_V_MAX_NUM_F32_E32 43, 40, (%1)+4
    R4_V_SUB_F32_E32     44, R_VSRC((%1)+4), 43
    R4_V_EXP_F32_E32     44, R_VSRC(44)
    R4_V_SUB_F32_E32     45, 40, 43
    R4_V_EXP_F32_E32     45, R_VSRC(45)
    R4_V_FMA_F32         (%1)+5, R_VSRC((%1)+5), R_VSRC(44), R_VSRC(45)
    R4_V_MUL_F32_E32     (%1)+2, R_VSRC((%1)+2), 44
    R4_V_FMAC_F32_E32    (%1)+2, R_VSRC(45), 37
    R4_V_MUL_F32_E32     (%1)+3, R_VSRC((%1)+3), 44
    R4_V_FMAC_F32_E32    (%1)+3, R_VSRC(45), 38
    R4_V_MOV_B32_E32     (%1)+4, R_VSRC(43)
%endmacro

GFX1250_KERNEL_DESC 256, 80, LDS_BYTES, 56, 0, 0x80
times (256 - 64) db 0

    ; s2 = tgid (1 WG = 2 Q heads), s3 = wave_id = split_id (0..SPLITS-1), v0 = lane_id
    R4_S_MOV_B32         2, S_TTMP9
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 3, 1
    R4_V_AND_B32_E32     0, R_IMM(31), 0

    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_WAIT_KMCNT      0

    ; head_idx0 = tgid * 2; decompose -> (tok = s20, q_h0 = s21)
    R4_S_LSHL_B32        28, 2, R_IMM(1)            ; s28 = head_idx0 (preserved!)
    R4_S_MOV_B32         20, R_IMM(0)
    R4_S_MOV_B32         21, 28
.div_lp:
    R4_S_CMP_LT_U32      21, 17
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      21, 21, 17
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_CMP_LT_U32      20, 15
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_BARRIER
    R4_S_BARRIER
    R4_S_ENDPGM
.tok_ok:

    R4_S_LSHR_B32        22, 21, R_IMM(3)           ; s22 = kv_h (shared by both Q heads!)
    R4_S_LSHL_B32        19, 18, R_IMM(7)           ; s19 = kv_stride
    R4_S_LSHL_B32        27, 18, R_IMM(9)           ; s27 = 4 * kv_stride

    R4_V_LSHLREV_B32_E32 1,  R_IMM(3), 0            ; v1 = lane * 8
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 0            ; v14 = lane * 4

    ; Issue 2x Q loads early -> v[2:3], v[8:9]
    R4_S_LSHL_B32        29, 28, R_IMM(8)           ; head_idx0 * 256
    R4_S_ADD_CO_U32      6,  6, 29
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B64   2,  1, 6, 0
    R4_GLOBAL_LOAD_B64   8,  1, 6, 256

    ; Causal & sliding window bounds: [t_start = s24, t_end = s23)
    R4_S_ADD_CO_U32      23, 14, 20
    R4_S_ADD_CO_U32      23, 23, R_IMM(1)
    R4_S_MOV_B32         24, R_IMM(0)
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_MOV_B32_LIT     25, 2048
    R4_S_CMP_LT_U32      25, 23
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_SUB_CO_U32      24, 23, 25
.win_done:

    ; Compute split range [split_start = s24, split_end = s23)
    R4_S_SUB_CO_U32      25, 23, 24
    R4_S_ADD_CO_U32      33, 25, R_IMM(SPLIT_ROUND)
    R4_S_LSHR_B32        33, 33, R_IMM(SPLIT_SHIFT)
    R4_S_MUL_I32         29, 3,  33
    R4_S_ADD_CO_U32      24, 24, 29

    R4_V_MOV_B32_E32     4,  R_IMM(0)
    R4_V_MOV_B32_E32     5,  R_IMM(0)
    R4_V_MOV_B32_LIT     6,  0xFF800000
    R4_V_MOV_B32_E32     7,  R_IMM(0)

    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_V_MOV_B32_E32     11, R_IMM(0)
    R4_V_MOV_B32_LIT     12, 0xFF800000
    R4_V_MOV_B32_E32     13, R_IMM(0)

    R4_S_CMP_LT_U32      24, 23
    R4_S_CBRANCH_SCC1    .split_nonempty
    R4_S_WAIT_LOADCNT    0
    R4_S_BRANCH          .split_store

.split_nonempty:
    R4_S_ADD_CO_U32      29, 24, 33
    R4_S_CMP_LT_U32      29, 23
    R4_S_CBRANCH_SCC0    .end_clamped
    R4_S_MOV_B32         23, 29
.end_clamped:

    ; Advance k_cache and v_cache to ((split_start * kv_heads_pg) + kv_h) * 128
    R4_S_MUL_I32         29, 24, 18
    R4_S_ADD_CO_U32      29, 29, 22
    R4_S_LSHL_B32        29, 29, R_IMM(7)
    R4_S_ADD_CO_U32      8,  8,  29
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 29
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Precompute 4-token VGPR offsets v[14:17] = lane*4 + {0,1,2,3}*kv_stride
    R4_V_ADD_NC_U32_E32  15, 19, 14
    R4_V_ADD_NC_U32_E32  16, 19, 15
    R4_V_ADD_NC_U32_E32  17, 19, 16
    R4_V_MOV_B32_E32     18, R_IMM(64)              ; v18 = 64 for DS_BPERMUTE

    R4_S_SUB_CO_U32      29, 23, 24
    R4_S_LSHR_B32        25, 29, R_IMM(2)
    R4_S_AND_B32         26, 29, R_IMM(3)

    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    R4_S_MOV_B32_LIT     33, 0x3E38AA3B
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     2,  33, 2
    R4_V_MUL_F32_E32     3,  33, 3
    R4_V_MUL_F32_E32     8,  33, 8
    R4_V_MUL_F32_E32     9,  33, 9

    ; --- Software-Pipelined 2-Bank 4-Token KV Loop (2 Q heads share 1 KV load!) ---
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .tail

    LOAD_KV4             19, 23                     ; Prologue -> Bank A

.lp4_A:
    R4_S_WAIT_LOADCNT    0
    R4_S_SUB_CO_U32      25, 25, R_IMM(1)
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .last_A

    LOAD_KV4             27, 31                     ; Prefetch -> Bank B
    KV_BATCH4_2Q         19, 23                     ; Compute Bank A

    R4_S_WAIT_LOADCNT    0
    R4_S_SUB_CO_U32      25, 25, R_IMM(1)
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .last_B

    LOAD_KV4             19, 23                     ; Prefetch -> Bank A
    KV_BATCH4_2Q         27, 31                     ; Compute Bank B
    R4_S_BRANCH          .lp4_A

.last_A:
    KV_BATCH4_2Q         19, 23
    R4_S_BRANCH          .tail

.last_B:
    KV_BATCH4_2Q         27, 31

.tail:
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .split_store

.tail_lp:
    R4_GLOBAL_LOAD_B32   19, 14, 8,  0
    R4_GLOBAL_LOAD_B32   23, 14, 10, 0
    R4_S_ADD_CO_U32      8,  8,  19
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 19
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 35, R_IMM(16), 19
    R4_V_AND_B32_E32     36, 31, 19
    R4_V_LSHLREV_B32_E32 37, R_IMM(16), 23
    R4_V_AND_B32_E32     38, 31, 23

    STEP1_ONE_HEAD       2
    STEP1_ONE_HEAD       8

    R4_S_SUB_CO_U32      26, 26, R_IMM(1)
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tail_lp

    ; ========================================================================
    ; Fused 2-Stage Parallel LDS Tree Merge (BOTH Q heads in parallel!)
    ; ========================================================================
.split_store:
    R4_S_MOV_B32_LIT     33, SLOT_STRIDE
    R4_S_MUL_I32         29, 3, 33                  ; wave_id * 272
    R4_V_ADD_NC_U32_E32  43, 29, 1

    R4_DS_STORE_B32      43, 4,  (0 * HEAD_LDS_STRIDE + 0)
    R4_DS_STORE_B32      43, 5,  (0 * HEAD_LDS_STRIDE + 4)
    R4_DS_STORE_B32      43, 10, (1 * HEAD_LDS_STRIDE + 0)
    R4_DS_STORE_B32      43, 11, (1 * HEAD_LDS_STRIDE + 4)

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_ml_st1
    R4_V_MOV_B32_E32     44, 29
    R4_DS_STORE_B32      44, 6,  (0 * HEAD_LDS_STRIDE + 256)
    R4_DS_STORE_B32      44, 7,  (0 * HEAD_LDS_STRIDE + 260)
    R4_DS_STORE_B32      44, 12, (1 * HEAD_LDS_STRIDE + 256)
    R4_DS_STORE_B32      44, 13, (1 * HEAD_LDS_STRIDE + 260)
.skip_ml_st1:
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Stage 1: Waves 0..7 merge 2 heads x 4 groups in parallel!
    R4_S_CMP_LT_U32      3, R_IMM(8)
    R4_S_CBRANCH_SCC0    .stage2_bar

    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_LIT     6, 0xFF800000
    R4_V_MOV_B32_E32     7, R_IMM(0)

    R4_S_LSHR_B32        30, 3, R_IMM(2)            ; h (0..1)
    R4_S_AND_B32         32, 3, R_IMM(3)            ; g (0..3)
    R4_S_MOV_B32_LIT     34, HEAD_LDS_STRIDE
    R4_S_MUL_I32         29, 30, 34
    R4_S_MOV_B32_LIT     35, GROUP_STRIDE
    R4_S_MUL_I32         32, 32, 35
    R4_S_ADD_CO_U32      29, 29, 32

    R4_V_MOV_B32_E32     16, 29
    R4_V_ADD_NC_U32_E32  17, 29, 1
    R4_S_MOV_B32         37, R_IMM(0)

.merge1_lp:
    R4_DS_LOAD_B32       18, 16, 256
    R4_DS_LOAD_B32       19, 16, 260
    R4_DS_LOAD_B32       10, 17, 0
    R4_DS_LOAD_B32       11, 17, 4
    R4_V_ADD_NC_U32_E32  16, 33, 16
    R4_V_ADD_NC_U32_E32  17, 33, 17
    R4_S_WAIT_DSCNT      0

    R4_V_READFIRSTLANE_B32 35, 19
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC1    .merge1_next

    R4_V_READFIRSTLANE_B32 34, 18
    R4_V_MAX_NUM_F32_E32 13, 34, 6
    R4_V_SUB_F32_E32     14, R_VSRC(6), 13
    R4_V_EXP_F32_E32     14, R_VSRC(14)
    R4_V_SUB_F32_E32     15, 34, 13
    R4_V_EXP_F32_E32     15, R_VSRC(15)

    R4_V_MUL_F32_E32     7, R_VSRC(7), 14
    R4_V_FMAC_F32_E32    7, 35, 15
    R4_V_MUL_F32_E32     4, R_VSRC(4), 14
    R4_V_FMAC_F32_E32    4, R_VSRC(15), 10
    R4_V_MUL_F32_E32     5, R_VSRC(5), 14
    R4_V_FMAC_F32_E32    5, R_VSRC(15), 11
    R4_V_MOV_B32_E32     6, R_VSRC(13)

.merge1_next:
    R4_S_ADD_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_LT_U32      37, R_IMM(GROUP_SZ)
    R4_S_CBRANCH_SCC1    .merge1_lp

    ; Waves with g==0 (wave 0 for h=0, wave 4 for h=1) keep group 0 in (v4,v5,v6,v7)!
    ; Only waves with g!=0 store to LDS!
    R4_S_AND_B32         32, 3, R_IMM(3)
    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC1    .stage2_bar

    R4_V_ADD_NC_U32_E32  10, 29, 1
    R4_DS_STORE_B32      10, 4, 0
    R4_DS_STORE_B32      10, 5, 4
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_ml_st2
    R4_V_MOV_B32_E32     11, 29
    R4_DS_STORE_B32      11, 6, 256
    R4_DS_STORE_B32      11, 7, 260
.skip_ml_st2:
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_S_WAIT_DSCNT      0

.stage2_bar:
    R4_S_BARRIER
    ; Stage 2: Wave 0 (h=0) and Wave 4 (h=1) finalize both heads in parallel!
    ; They already hold g=0 in (v4, v5, v6, v7), so only merge g=1, 2, 3!
    R4_S_CMP_LT_U32      3, R_IMM(8)
    R4_S_CBRANCH_SCC0    .exit_early
    R4_S_AND_B32         32, 3, R_IMM(3)
    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC1    .do_merge2
.exit_early:
    R4_S_ENDPGM

.do_merge2:
    R4_S_LSHR_B32        30, 3, R_IMM(2)            ; s30 = h (0 or 1)
    R4_S_ADD_CO_U32      28, 28, 30                 ; head_idx = head_idx0 + h

    ; Prefetch attn_gate[head_idx] early
    R4_S_LSHL_B32        29, 28, R_IMM(8)
    R4_S_ADD_CO_U32      12, 12, 29
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_GLOBAL_LOAD_B64   8,  1, 12, 0

    R4_S_MOV_B32_LIT     34, HEAD_LDS_STRIDE
    R4_S_MUL_I32         29, 30, 34                 ; h * HEAD_LDS_STRIDE
    R4_S_MOV_B32_LIT     33, GROUP_STRIDE
    R4_S_ADD_CO_U32      29, 29, 33                 ; start at g = 1!
    R4_V_MOV_B32_E32     16, 29
    R4_V_ADD_NC_U32_E32  17, 29, 1
    R4_S_MOV_B32         37, R_IMM(1)

.merge2_lp:
    R4_DS_LOAD_B32       18, 16, 256
    R4_DS_LOAD_B32       19, 16, 260
    R4_DS_LOAD_B32       10, 17, 0
    R4_DS_LOAD_B32       11, 17, 4
    R4_V_ADD_NC_U32_E32  16, 33, 16
    R4_V_ADD_NC_U32_E32  17, 33, 17
    R4_S_WAIT_DSCNT      0

    R4_V_READFIRSTLANE_B32 35, 19
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC1    .merge2_next

    R4_V_READFIRSTLANE_B32 34, 18
    R4_V_MAX_NUM_F32_E32 13, 34, 6
    R4_V_SUB_F32_E32     14, R_VSRC(6), 13
    R4_V_EXP_F32_E32     14, R_VSRC(14)
    R4_V_SUB_F32_E32     15, 34, 13
    R4_V_EXP_F32_E32     15, R_VSRC(15)

    R4_V_MUL_F32_E32     7, R_VSRC(7), 14
    R4_V_FMAC_F32_E32    7, 35, 15
    R4_V_MUL_F32_E32     4, R_VSRC(4), 14
    R4_V_FMAC_F32_E32    4, R_VSRC(15), 10
    R4_V_MUL_F32_E32     5, R_VSRC(5), 14
    R4_V_FMAC_F32_E32    5, R_VSRC(15), 11
    R4_V_MOV_B32_E32     6, R_VSRC(13)

.merge2_next:
    R4_S_ADD_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_LT_U32      37, R_IMM(4)
    R4_S_CBRANCH_SCC1    .merge2_lp

    ; Fused Epilogue
    R4_S_LOAD_B64        12, 0, 64

    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7
    R4_V_MUL_F32_E32     5, R_VSRC(5), 7

    R4_V_MUL_F32_E32     12, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    12, R_VSRC(5), 5
    R4_WAVE32_SUM_F32    12, 13
    R4_V_READFIRSTLANE_B32 29, 12
    R4_V_MOV_B32_E32     12, 29
    R4_V_MUL_F32_LIT     12, 0x3C800000, 12
    R4_V_ADD_F32_LIT     12, 0x3727C5AC, 12
    R4_V_RSQ_F32_E32     12, R_VSRC(12)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 12
    R4_V_MUL_F32_E32     5, R_VSRC(5), 12

    R4_S_MOV_B32_LIT     25, 0xBFB8AA3B
    R4_S_MOV_B32_LIT     29, 0x00007FFF
    R4_S_MOV_B32_LIT     31, 0xFFFF0000

    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     8, 25, 8
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_RCP_F32_E32     8, R_VSRC(8)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 8

    R4_V_MUL_F32_E32     9, 25, 9
    R4_V_EXP_F32_E32     9, R_VSRC(9)
    R4_V_ADD_F32_E32     9, R_F1, 9
    R4_V_RCP_F32_E32     9, R_VSRC(9)
    R4_V_MUL_F32_E32     5, R_VSRC(5), 9

    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          16, 12, 13
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pack_bf16
    R4_S_LSHL_B32        16, 28, R_IMM(8)
    R4_S_ADD_CO_U32      12, 12, 16
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_GLOBAL_STORE_B32  1, 4, 12, 0
    R4_GLOBAL_STORE_B32  1, 5, 12, 4

.pack_bf16:
    R4_V_LSHRREV_B32_E32 14, R_IMM(16), 4
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  4, 29, 4
    R4_V_ADD_NC_U32_E32  4, R_VSRC(14), 4
    R4_V_LSHRREV_B32_E32 4, R_IMM(16), 4

    R4_V_LSHRREV_B32_E32 15, R_IMM(16), 5
    R4_V_AND_B32_E32     15, R_IMM(1), 15
    R4_V_ADD_NC_U32_E32  5, 29, 5
    R4_V_ADD_NC_U32_E32  5, R_VSRC(15), 5
    R4_V_AND_B32_E32     5, 31, 5

    R4_V_OR_B32_E32      4, R_VSRC(4), 5

    R4_S_LSHL_B32        16, 28, R_IMM(7)
    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 0
    R4_GLOBAL_STORE_B32  16, 4, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
