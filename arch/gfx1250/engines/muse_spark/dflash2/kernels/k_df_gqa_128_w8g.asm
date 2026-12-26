; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/dflash2/kernels/k_df_gqa_128_w8g.asm
; GFX1250 64-WG (1 head/WG x 32 splits/head, block_x=1024) Fused Split-KV GQA (d=128)
;
; Widens grid from 16 WGs (4 heads/WG x 8 splits) -> 64 WGs at B=8 TP8 (128 WGs at B=16),
; dedicating 1 full WG (32 Wave32s, 16.5 KiB LDS) per head with 2-stage parallel LDS tree
; merge (4 waves merge 8 splits each -> wave 0 merges 4 results -> RNE BF16 store).
; Slashes ctx=1024 from
;
; Kernarg (88B — 100% ABI-compatible with dflash2_runner.asm bar=0 pipelining):
; +0x00: u64 out_bf16 (bf16[B * n_q_heads, 128])
; +0x08: u64 Q (float[B, n_q_heads, 128])
; +0x10: u64 K_blk (float[B, n_kv_heads, 128])
; +0x18: u64 V_blk (float[B, n_kv_heads, 128])
; +0x20: u64 K_ring (float[2048, n_kv_heads, 128])
; +0x28: u64 V_ring (float[2048, n_kv_heads, 128])
; +0x30: u32 ring_begin
; +0x34: u32 ring_end
; +0x38: u32 B_flags (bits[29:0] = B)
; +0x3C: u32 n_q_heads (8 in TP8, 16 in TP4)
; +0x40: u64 done_flag_ptr (optional bar=0 wait on Q||K||V)
; +0x48: u32 target_cnt
; +0x4C: u32 _pad
; +0x50: u64 sig_ptr (optional bar=0 head-completion signal for o_proj)
;
; Launch: block_x = 1024, grid_x = (B * n_q_heads) * 1024 (64 WGs at B=8 TP8), lds_bytes = 16896
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define G1250_SCOPE_DEV 0x00080000

%macro G1250_GLOBAL_LOAD_B32_DEV 4
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B128_DEV 4
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_S_SLEEP 1
    dd (0xBF830000 | ((%1) & 0xFFFF))
%endmacro

%macro GQA_STEP_KEY 2 ; k_vgpr, v_vgpr
    R4_V_MUL_F32_E32     18, R_VSRC(2), (%1)+0
    R4_V_FMAC_F32_E32    18, R_VSRC(3), (%1)+1
    R4_V_FMAC_F32_E32    18, R_VSRC(4), (%1)+2
    R4_V_FMAC_F32_E32    18, R_VSRC(5), (%1)+3
    R4_WAVE32_SUM_F32    18, 19
    R4_V_READFIRSTLANE_B32 40, 18

    R4_V_MOV_B32_E32     18, 40
    R4_V_MAX_NUM_F32_E32 19, 38, 18
    R4_V_SUB_F32_E32     20, 38, 19
    R4_V_EXP_F32_E32     20, R_VSRC(20)
    R4_V_SUB_F32_E32     21, 40, 19
    R4_V_EXP_F32_E32     21, R_VSRC(21)
    R4_V_FMA_F32         22, 39, R_VSRC(20), R_VSRC(21)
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

%macro GQA_LOAD_RING_KV 3 ; delta, k_vgpr, v_vgpr
    R4_S_ADD_CO_U32      29, 24, 27
%if (%1) > 0
    R4_S_ADD_CO_U32      29, 29, R_IMM(%1)
%endif
    R4_S_AND_B32         29, 29, 28
    R4_S_MUL_I32         29, 29, 26
    R4_S_ADD_CO_U32      30, 12, 29
    R4_S_ADD_CO_CI_U32   31, 13, R_IMM(0)
    R4_GLOBAL_LOAD_B128  (%2), 1, 30, 0
    R4_S_ADD_CO_U32      32, 14, 29
    R4_S_ADD_CO_CI_U32   33, 15, R_IMM(0)
    R4_GLOBAL_LOAD_B128  (%3), 1, 32, 0
%endmacro

%macro G1250_GLOBAL_STORE_B32_DEV 4
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_ATOMIC_ADD_U32_DEV 3
    dd (0xEE0D4000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((%1) & 0xFF)
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_LO 3
    dd (0xD7690000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_HI 3
    dd (0xD7694000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

GFX1250_KERNEL_DESC 256, 88, 16896, 56, 0, 0x80
times (256 - 64) db 0

    ; Map (tgid, wave_id) -> s2 = head_idx = tgid, s43 = s47 = split_id = wave_id (0..31), v0 = lane_id (0..31)
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = head_idx = tgid
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0             ; v1 = wave_id (0..31)
    R4_V_READFIRSTLANE_B32 47, 1                    ; s47 = wave_id (uniform, preserved for LDS!)
    R4_S_MOV_B32         43, 47                     ; s43 = split_id (0..31)
    R4_V_AND_B32_E32     0, R_IMM(31), 0            ; v0 = lane_id (0..31)

    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B128       48, 0, 64                  ; s[48:49]=done_flag_ptr, s50=target_cnt, s51=pad (4-aligned!)
    R4_S_WAIT_KMCNT      0

    ; Optional bar=0 atomic-flag wait on Block Q||K||V norm+RoPE completion!
    R4_S_OR_B32          51, 48, 49
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC1    .gqa_pipe_done
    R4_S_CMP_EQ_U32      47, R_IMM(0)               ; Wave 0 polls
    R4_S_CBRANCH_SCC0    .gqa_pipe_bar
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_S_MOV_B32_LIT     51, 0x04000000
.gqa_pipe_spin:
    R4_S_MOV_B32         52, S_EXEC_LO
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_LOAD_B32_DEV 1, 2, 48, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 52
    R4_V_READFIRSTLANE_B32 52, 1
    R4_S_CMP_GE_U32      52, 50
    R4_S_CBRANCH_SCC1    .gqa_pipe_bar
    G1250_S_SLEEP        1
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .gqa_pipe_spin
.gqa_pipe_bar:
    R4_S_BARRIER
.gqa_pipe_done:

    ; Preserve out_fp8 flag (bit 30 of B_flags) in s44!
    R4_S_LSHR_B32        44, 18, R_IMM(30)
    R4_S_AND_B32         44, 44, R_IMM(1)           ; s44 = out_fp8 (0 or 1)
    R4_S_MOV_B32_LIT     37, 0x3FFFFFFF
    R4_S_AND_B32         18, 18, 37                 ; s18 = B

    ; Decompose s2 -> (tok = s20, h = s21)
    R4_S_MOV_B32         20, R_IMM(0)
    R4_S_MOV_B32         21, 2
.div_lp:
    R4_S_CMP_LT_U32      21, 19
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      21, 21, 19
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_CMP_LT_U32      20, 18
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_BARRIER
    R4_S_BARRIER
    R4_S_ENDPGM
.tok_ok:

    R4_S_LSHR_B32        22, 21, R_IMM(3)           ; s22 = kvh
    R4_S_LSHR_B32        26, 19, R_IMM(3)           ; s26 = n_kv
    R4_S_LSHL_B32        26, 26, R_IMM(9)           ; s26 = kv_row_bytes

    ; Load Q[tok, h, 4*lane..+3] -> v[2:5] (SCOPE_DEV for bar=0 QKV->GQA coherence!)
    R4_S_LSHL_B32        23, 2, R_IMM(9)
    R4_S_ADD_CO_U32      6, 6, 23
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = lane_id * 16
    G1250_GLOBAL_LOAD_B128_DEV 2, 1, 6, 0
    R4_S_MOV_B32_LIT     34, 0x3E0293EE

    ; Sliding window [first .. ring_end)
    R4_S_ADD_CO_U32      24, 17, 18
    R4_S_MOV_B32_LIT     25, 2048
    R4_S_CMP_LT_U32      25, 24
    R4_S_CBRANCH_SCC1    .win_sub
    R4_S_MOV_B32         24, R_IMM(0)
    R4_S_BRANCH          .win_max
.win_sub:
    R4_S_SUB_CO_U32      24, 24, 25
.win_max:
    R4_S_CMP_LT_U32      24, 16
    R4_S_CBRANCH_SCC0    .win_min
    R4_S_MOV_B32         24, 16
.win_min:
    R4_S_CMP_LT_U32      17, 24
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_MOV_B32         24, 17
.win_done:
    R4_S_SUB_CO_U32      25, 17, 24                 ; s25 = n_ctx

    R4_S_LSHL_B32        27, 22, R_IMM(9)
    R4_S_ADD_CO_U32      8,  8,  27
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 27
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 27
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 27
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     2, 34, 2
    R4_V_MUL_F32_E32     3, 34, 3
    R4_V_MUL_F32_E32     4, 34, 4
    R4_V_MUL_F32_E32     5, 34, 5

    R4_S_MOV_B32_LIT     38, 0xFF800000
    R4_S_MOV_B32         39, R_IMM(0)
    R4_V_MOV_B32_E32     6,  R_IMM(0)
    R4_V_MOV_B32_E32     7,  R_IMM(0)
    R4_V_MOV_B32_E32     8,  R_IMM(0)
    R4_V_MOV_B32_E32     9,  R_IMM(0)

    ; 32-way Split-KV range [k_start .. k_end) for split_id in 0..31
    R4_S_ADD_CO_U32      46, 25, R_IMM(31)
    R4_S_LSHR_B32        46, 46, R_IMM(5)           ; chunk = ceil(n_ctx / 32)
    R4_S_MUL_I32         27, 43, 46                 ; k_start = split_id * chunk
    R4_S_ADD_CO_U32      45, 27, 46                 ; k_end = k_start + chunk
    R4_S_CMP_LT_U32      25, 27
    R4_S_CBRANCH_SCC0    .ks_ok
    R4_S_MOV_B32         27, 25
.ks_ok:
    R4_S_CMP_LT_U32      25, 45
    R4_S_CBRANCH_SCC0    .ke_ok
    R4_S_MOV_B32         45, 25
.ke_ok:
    R4_S_MOV_B32_LIT     28, 2047
    R4_S_SUB_CO_U32      46, 45, 27
    R4_S_CMP_LT_U32      46, R_IMM(4)
    R4_S_CBRANCH_SCC1    .ctx_tail_chk
    R4_S_SUB_CO_U32      41, 45, R_IMM(3)

.ctx_lp4:
    GQA_LOAD_RING_KV     0, 10, 14
    GQA_LOAD_RING_KV     1, 24, 28
    GQA_LOAD_RING_KV     2, 32, 36
    GQA_LOAD_RING_KV     3, 40, 44

    R4_S_WAIT_LOADCNT    6
    GQA_STEP_KEY         10, 14
    R4_S_WAIT_LOADCNT    4
    GQA_STEP_KEY         24, 28
    R4_S_WAIT_LOADCNT    2
    GQA_STEP_KEY         32, 36
    R4_S_WAIT_LOADCNT    0
    GQA_STEP_KEY         40, 44

    R4_S_ADD_CO_U32      27, 27, R_IMM(4)
    R4_S_CMP_LT_U32      27, 41
    R4_S_CBRANCH_SCC1    .ctx_lp4

.ctx_tail_chk:
    R4_S_CMP_LT_U32      27, 45
    R4_S_CBRANCH_SCC0    .blk_chk
.ctx_lp1:
    GQA_LOAD_RING_KV     0, 10, 14
    R4_S_WAIT_LOADCNT    0
    GQA_STEP_KEY         10, 14
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, 45
    R4_S_CBRANCH_SCC1    .ctx_lp1

    ; Loop 2: Block KV (only split_id == 31 runs this!)
.blk_chk:
    R4_S_CMP_EQ_U32      43, R_IMM(31)
    R4_S_CBRANCH_SCC0    .split_store
    R4_S_MOV_B32         27, R_IMM(0)
.blk_lp4:
    G1250_GLOBAL_LOAD_B128_DEV 10, 1, 8,  0
    G1250_GLOBAL_LOAD_B128_DEV 14, 1, 10, 0
    R4_S_ADD_CO_U32      8,  8,  26
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    G1250_GLOBAL_LOAD_B128_DEV 24, 1, 8,  0
    G1250_GLOBAL_LOAD_B128_DEV 28, 1, 10, 0
    R4_S_ADD_CO_U32      8,  8,  26
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    G1250_GLOBAL_LOAD_B128_DEV 32, 1, 8,  0
    G1250_GLOBAL_LOAD_B128_DEV 36, 1, 10, 0
    R4_S_ADD_CO_U32      8,  8,  26
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    G1250_GLOBAL_LOAD_B128_DEV 40, 1, 8,  0
    G1250_GLOBAL_LOAD_B128_DEV 44, 1, 10, 0
    R4_S_ADD_CO_U32      8,  8,  26
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_WAIT_LOADCNT    6
    GQA_STEP_KEY         10, 14
    R4_S_WAIT_LOADCNT    4
    GQA_STEP_KEY         24, 28
    R4_S_WAIT_LOADCNT    2
    GQA_STEP_KEY         32, 36
    R4_S_WAIT_LOADCNT    0
    GQA_STEP_KEY         40, 44

    R4_S_ADD_CO_U32      27, 27, R_IMM(4)
    R4_S_CMP_LT_U32      27, 18
    R4_S_CBRANCH_SCC1    .blk_lp4

.split_store:
    ; Fused 16.5 KiB LDS 32-Way Split-KV 2-Stage Tree Merge
    ; Each wave_id (s47 = 0..31) owns 528B LDS slot: [0..511]=acc[0..127], +512=m, +516=l
    R4_S_MOV_B32_LIT     27, 528
    R4_S_MUL_I32         28, 47, 27                 ; s28 = wave_id * 528
    R4_V_ADD_NC_U32_E32  10, 28, 1                  ; v10 = wave_id * 528 + lane * 16
    R4_DS_STORE_B32      10, 6, 0
    R4_DS_STORE_B32      10, 7, 4
    R4_DS_STORE_B32      10, 8, 8
    R4_DS_STORE_B32      10, 9, 12
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_ml_st
    R4_V_MOV_B32_E32     11, 28
    R4_V_MOV_B32_E32     12, 38                     ; m
    R4_V_MOV_B32_E32     13, 39                     ; l
    R4_DS_STORE_B32      11, 12, 512
    R4_DS_STORE_B32      11, 13, 516
.skip_ml_st:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Stage 1: waves 0..3 each merge 8 splits (s = w*8 .. w*8+7) -> write back to slot w*8
    R4_S_CMP_LT_U32      43, R_IMM(4)
    R4_S_CBRANCH_SCC0    .stage2_bar

    R4_S_MOV_B32_LIT     38, 0xFF800000             ; m_tot = -inf
    R4_S_MOV_B32         39, R_IMM(0)               ; l_tot = 0.0f
    R4_V_MOV_B32_E32     6,  R_IMM(0)
    R4_V_MOV_B32_E32     7,  R_IMM(0)
    R4_V_MOV_B32_E32     8,  R_IMM(0)
    R4_V_MOV_B32_E32     9,  R_IMM(0)
    R4_S_MOV_B32         30, R_IMM(0)
    R4_S_LSHL_B32        28, 43, R_IMM(3)           ; w * 8
    R4_S_MUL_I32         28, 28, 27                 ; w * 8 * 528
    R4_V_MOV_B32_E32     16, 28                     ; v16 = slot_base (for +512/+516 m/l)
    R4_V_ADD_NC_U32_E32  17, 28, 1                  ; v17 = slot_base + lane * 16

.merge1_lp:
    R4_DS_LOAD_B32       18, 16, 512
    R4_DS_LOAD_B32       19, 16, 516
    R4_DS_LOAD_B32       10, 17, 0
    R4_DS_LOAD_B32       11, 17, 4
    R4_DS_LOAD_B32       12, 17, 8
    R4_DS_LOAD_B32       13, 17, 12
    R4_V_ADD_NC_U32_E32  16, 27, 16
    R4_V_ADD_NC_U32_E32  17, 27, 17
    R4_S_WAIT_DSCNT      0

    R4_V_READFIRSTLANE_B32 31, 19
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .merge1_next

    R4_V_READFIRSTLANE_B32 32, 18
    R4_V_MAX_NUM_F32_E32 20, 38, 18
    R4_V_SUB_F32_E32     21, 38, 20
    R4_V_EXP_F32_E32     21, R_VSRC(21)
    R4_V_SUB_F32_E32     22, 32, 20
    R4_V_EXP_F32_E32     22, R_VSRC(22)

    R4_V_MUL_F32_E32     23, 39, 21
    R4_V_FMAC_F32_E32    23, 31, 22
    R4_V_READFIRSTLANE_B32 38, 20
    R4_V_READFIRSTLANE_B32 39, 23

    R4_V_MUL_F32_E32     6,  R_VSRC(6),  21
    R4_V_FMAC_F32_E32    6,  R_VSRC(22), 10
    R4_V_MUL_F32_E32     7,  R_VSRC(7),  21
    R4_V_FMAC_F32_E32    7,  R_VSRC(22), 11
    R4_V_MUL_F32_E32     8,  R_VSRC(8),  21
    R4_V_FMAC_F32_E32    8,  R_VSRC(22), 12
    R4_V_MUL_F32_E32     9,  R_VSRC(9),  21
    R4_V_FMAC_F32_E32    9,  R_VSRC(22), 13

.merge1_next:
    R4_S_ADD_CO_U32      30, 30, R_IMM(1)
    R4_S_CMP_LT_U32      30, R_IMM(8)
    R4_S_CBRANCH_SCC1    .merge1_lp

    ; Store reduced result into slot w*8 (s28 = w * 8 * 528)
    R4_V_ADD_NC_U32_E32  10, 28, 1
    R4_DS_STORE_B32      10, 6, 0
    R4_DS_STORE_B32      10, 7, 4
    R4_DS_STORE_B32      10, 8, 8
    R4_DS_STORE_B32      10, 9, 12
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_ml_st2
    R4_V_MOV_B32_E32     11, 28
    R4_V_MOV_B32_E32     12, 38
    R4_V_MOV_B32_E32     13, 39
    R4_DS_STORE_B32      11, 12, 512
    R4_DS_STORE_B32      11, 13, 516
.skip_ml_st2:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_WAIT_DSCNT      0

.stage2_bar:
    R4_S_BARRIER
    R4_S_CMP_EQ_U32      43, R_IMM(0)
    R4_S_CBRANCH_SCC1    .do_merge2
    R4_S_ENDPGM

.do_merge2:
    ; Wave 0 already has slot 0 in (v[6:9], s38, s39); merge slots 1, 2, 3 (+4224, +8448, +12672)
    R4_S_MOV_B32_LIT     27, 4224
    R4_S_MOV_B32         30, R_IMM(1)
    R4_V_MOV_B32_E32     16, 27
    R4_V_ADD_NC_U32_E32  17, 27, 1

.merge2_lp:
    R4_DS_LOAD_B32       18, 16, 512
    R4_DS_LOAD_B32       19, 16, 516
    R4_DS_LOAD_B32       10, 17, 0
    R4_DS_LOAD_B32       11, 17, 4
    R4_DS_LOAD_B32       12, 17, 8
    R4_DS_LOAD_B32       13, 17, 12
    R4_V_ADD_NC_U32_E32  16, 27, 16
    R4_V_ADD_NC_U32_E32  17, 27, 17
    R4_S_WAIT_DSCNT      0

    R4_V_READFIRSTLANE_B32 31, 19
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .merge2_next

    R4_V_READFIRSTLANE_B32 32, 18
    R4_V_MAX_NUM_F32_E32 20, 38, 18
    R4_V_SUB_F32_E32     21, 38, 20
    R4_V_EXP_F32_E32     21, R_VSRC(21)
    R4_V_SUB_F32_E32     22, 32, 20
    R4_V_EXP_F32_E32     22, R_VSRC(22)

    R4_V_MUL_F32_E32     23, 39, 21
    R4_V_FMAC_F32_E32    23, 31, 22
    R4_V_READFIRSTLANE_B32 38, 20
    R4_V_READFIRSTLANE_B32 39, 23

    R4_V_MUL_F32_E32     6,  R_VSRC(6),  21
    R4_V_FMAC_F32_E32    6,  R_VSRC(22), 10
    R4_V_MUL_F32_E32     7,  R_VSRC(7),  21
    R4_V_FMAC_F32_E32    7,  R_VSRC(22), 11
    R4_V_MUL_F32_E32     8,  R_VSRC(8),  21
    R4_V_FMAC_F32_E32    8,  R_VSRC(22), 12
    R4_V_MUL_F32_E32     9,  R_VSRC(9),  21
    R4_V_FMAC_F32_E32    9,  R_VSRC(22), 13

.merge2_next:
    R4_S_ADD_CO_U32      30, 30, R_IMM(1)
    R4_S_CMP_LT_U32      30, R_IMM(4)
    R4_S_CBRANCH_SCC1    .merge2_lp

    ; Normalize acc[0..3] /= l_tot and store FP8 (if s44!=0) or RNE-packed BF16!
    R4_V_MOV_B32_E32     20, 39
    R4_V_RCP_F32_E32     20, R_VSRC(20)
    R4_V_MUL_F32_E32     6,  R_VSRC(6), 20
    R4_V_MUL_F32_E32     7,  R_VSRC(7), 20
    R4_V_MUL_F32_E32     8,  R_VSRC(8), 20
    R4_V_MUL_F32_E32     9,  R_VSRC(9), 20

    R4_S_CMP_EQ_U32      44, R_IMM(0)
    R4_S_CBRANCH_SCC1    .store_bf16_out
    R4_S_MOV_B32_LIT     35, 0x43DC0000             ; +440.0f
    R4_S_MOV_B32_LIT     37, 0xC3DC0000             ; -440.0f
    R4_V_MIN_NUM_F32_E32 6, 35, 6
    R4_V_MAX_NUM_F32_E32 6, 37, 6
    R4_V_MIN_NUM_F32_E32 7, 35, 7
    R4_V_MAX_NUM_F32_E32 7, 37, 7
    R4_V_MIN_NUM_F32_E32 8, 35, 8
    R4_V_MAX_NUM_F32_E32 8, 37, 8
    R4_V_MIN_NUM_F32_E32 9, 35, 9
    R4_V_MAX_NUM_F32_E32 9, 37, 9
    G1250_V_CVT_PK_FP8_F32_LO 6, 6, 7
    G1250_V_CVT_PK_FP8_F32_HI 6, 8, 9
    R4_S_LSHL_B32        23, 2, R_IMM(7)            ; head_idx * 128 (FP8 row bytes)
    R4_S_ADD_CO_U32      4, 4, 23
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_LSHLREV_B32_E32 23, R_IMM(2), 0            ; lane * 4
    G1250_GLOBAL_STORE_B32_DEV 23, 6, 4, 0
    R4_S_BRANCH          .store_done

.store_bf16_out:
    R4_S_MOV_B32_LIT     35, 0x00007FFF
    R4_S_MOV_B32_LIT     37, 0xFFFF0000

    R4_V_LSHRREV_B32_E32 10, R_IMM(16), 6
    R4_V_AND_B32_E32     10, R_IMM(1), 10
    R4_V_ADD_NC_U32_E32  6,  35, 6
    R4_V_ADD_NC_U32_E32  6,  R_VSRC(10), 6
    R4_V_LSHRREV_B32_E32 6,  R_IMM(16), 6

    R4_V_LSHRREV_B32_E32 11, R_IMM(16), 7
    R4_V_AND_B32_E32     11, R_IMM(1), 11
    R4_V_ADD_NC_U32_E32  7,  35, 7
    R4_V_ADD_NC_U32_E32  7,  R_VSRC(11), 7
    R4_V_AND_B32_E32     7,  37, 7
    R4_V_OR_B32_E32      6,  R_VSRC(6), 7

    R4_V_LSHRREV_B32_E32 10, R_IMM(16), 8
    R4_V_AND_B32_E32     10, R_IMM(1), 10
    R4_V_ADD_NC_U32_E32  8,  35, 8
    R4_V_ADD_NC_U32_E32  8,  R_VSRC(10), 8
    R4_V_LSHRREV_B32_E32 8,  R_IMM(16), 8

    R4_V_LSHRREV_B32_E32 11, R_IMM(16), 9
    R4_V_AND_B32_E32     11, R_IMM(1), 11
    R4_V_ADD_NC_U32_E32  9,  35, 9
    R4_V_ADD_NC_U32_E32  9,  R_VSRC(11), 9
    R4_V_AND_B32_E32     9,  37, 9
    R4_V_OR_B32_E32      8,  R_VSRC(8), 9

    R4_S_LSHL_B32        23, 2, R_IMM(8)            ; head_idx * 256 (BF16 row bytes)
    R4_S_ADD_CO_U32      4, 4, 23
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_LSHLREV_B32_E32 23, R_IMM(3), 0            ; lane * 8
    G1250_GLOBAL_STORE_B32_DEV 23, 6, 4, 0
    G1250_GLOBAL_STORE_B32_DEV 23, 8, 4, 4
.store_done:
    R4_S_WAIT_STORECNT   0
    ; Optional head-completion signal at kernarg+0x50 (1 split0-wave/WG = total_heads signals!)
    R4_S_LOAD_B64        4, 0, 80
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          6, 4, 5
    R4_S_CMP_EQ_U32      6, R_IMM(0)
    R4_S_CBRANCH_SCC1    .gqa_no_sig
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_MOV_B32_E32     0, R_IMM(0)
    R4_V_MOV_B32_E32     1, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_DEV 0, 1, 4
.gqa_no_sig:
    R4_S_ENDPGM
