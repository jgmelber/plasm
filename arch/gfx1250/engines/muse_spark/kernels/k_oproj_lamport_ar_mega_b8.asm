; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_oproj_lamport_ar_mega_b8.asm
; True Single-Kernel Dense BF16 GEMM (#5 o_proj) + 2-Level DPX+UALINK
; Lamport AR Super-Fused Attention Tail (#6 attn_tail) Mega-Kernel!
; Target: gfx1250, Wave32
;
; Architecture (8-Wave/WG, N_TILE=64, block_x=256, lds_bytes=27648, VGPR=72):
; Launch: grid_x = ((M+15)/16) * ((N+63)/64) * split_k * 256
; (M=8, N=8192, K=2048: sk=1 -> 128 WGs, sk=2 -> 256 WGs)
; block_x = 256 (8 Wave32s/WG — 4-wave n64_tdm3 Phase 1 + 8-wave Phase 2!)
; lds_bytes = 27648 (27 KiB = 4 waves x 6912 B 3-stage TDM ring -> 8 WGs/CU!)
; Phase 1 (Waves 0..3 of ALL WGs, 0 barriers in Phase 1, gfx1250 TDM-safe):
; - Waves 4..7: for tgid >= B immediately s_endpgm (zero VGPR/LDS/CU waste);
; for tgid < B jump directly to Phase 2 poll (0 barriers before TDM drains)
; - Waves 0..3: exact 4-wave n64_tdm3 (N_TILE=64, K_TILE=64, 16 cols/wave)
; - Store F32 partials to in_local_f32 with SCOPE_DEV, s_wait_storecnt 0
; - Lane 0 of each wave 0..3 executes global_atomic_add_u32(+1, SCOPE_DEV) on done_flag
; - WGs tgid >= B immediately s_endpgm!
; Phase 2 (ONLY WGs tgid < B, i.e. 8 WGs x 8 waves = 64 waves = 256 threads/token):
; - All 8 waves poll *done_flag_ptr >= target_cnt (target = gen * 4 * total_wgs),
; R4_S_BARRIER (after TDM 100% drained), CU-scope global_inv + s_wait_loadcnt 0
; - Exact 8-wave k_lamport_ar_attn_tail_b8 (ZERO sequential half doubling!):
; Optional split-K reduce + 2-level DPX+UALINK Lamport AR +
; weightless post_attn_norm + res_gate_attn + zero-centered pre_ffn_norm
; + clear 5 used half-slots!
;
; Kernarg (192B, 16B-aligned):
; +0x00: u64 in_local_f32 (f32[split_k, M, N])
; +0x08: u64 A_bf16 (bf16[M, K])
; +0x10: u64 B_bf16 (bf16[N, K])
; +0x18: u32 M (batch size B, e.g. 8)
; +0x1C: u32 N (8192)
; +0x20: u32 K (2048)
; +0x24: u32 split_k (1 or 2)
; +0x28: u64 done_flag_ptr (u32* monotonic Phase-1 wave completion counter)
; +0x30: u32 target_cnt (step_gen * 4 * total_wgs)
; +0x34: u32 my_rank (0..7)
; +0x38: u32 cur_slot_bytes
; +0x3C: u32 clr_slot_bytes
; +0x40: u64 x_hidden (f32[B, 8192])
; +0x48: u64 out_bf16 (bf16[B, 8192])
; +0x50: u64 out_f32 (optional f32[B, 8192]; 0 to skip)
; +0x58: u64 res_gate_w (bf16[8192])
; +0x60: u64 pre_ffn_w (bf16[8192])
; +0x68: f32 eps_post
; +0x6C: f32 eps_pre
; +0x70: f32 inv_temp
; +0x74: u32 _pad0
; +0x78: u64 _pad1
; +0x80..+0xBF: u64 inbox[8]
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifndef TDM_FLAGS
%define TDM_FLAGS           TDM_FLAG_TH_NT
%endif
%ifndef LAMP_MEM_MOD
%define LAMP_MEM_MOD        0x003C0000
%endif

%define PHASE1_WAVES        4
%define ROWS_PER_WAVE       16
%define WAVE_ROW_SHIFT      4
%define N_TILE              64
%define N_TILE_SHIFT        6
%define VGPR_COUNT          72

%define W_LDS_ROW_STRIDE    144
%define B_STAGE_BYTES       (ROWS_PER_WAVE * W_LDS_ROW_STRIDE)  ; 2304 B
%define WAVE_LDS_BYTES      (3 * B_STAGE_BYTES)                 ; 6912 B
%define LDS_TOTAL_BYTES     (PHASE1_WAVES * WAVE_LDS_BYTES)     ; 27648 B (27 KiB -> 8 WGs/CU!)

%define TDM_B_D1_DW0        0x07100000
%define G1250_SCOPE_DEV     0x00080000

; ============================================================================
; GFX1250 Memory & Synchronization Macros
; ============================================================================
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

%macro G1250_GLOBAL_LOAD_B128_SYS 4
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_INV_CU 0
    dd 0xEE0AC07C
    dd 0x00000000
    dd 0x00000000
%endmacro

%macro G1250_S_SLEEP 1
    dd (0xBF830000 | ((%1) & 0xFFFF))
%endmacro

; ============================================================================
; Phase 1 GEMM Helper Macros
; ============================================================================
%macro ISSUE_TDM_STAGE 1
    R4_S_MOV_B32         33, (48 + (%1))
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS
    R4_S_ADD_CO_U32      34, 34, 51
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
%endmacro

%macro PREFETCH_A_KH0 0
    R4_GLOBAL_LOAD_B128  8,  3, 6, 0
    R4_GLOBAL_LOAD_B128  12, 3, 6, 16
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
%endmacro

%macro CONSUME_TDM_STAGE 1
    R4_V_ADD_NC_U32_E32  6, (48 + (%1)), 4
    R4_DS_LOAD_B128      16, 6, 0
    R4_DS_LOAD_B128      20, 6, 16
    R4_GLOBAL_LOAD_B128  40, 3, 6, 0
    R4_GLOBAL_LOAD_B128  44, 3, 6, 16
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_DS_LOAD_B128      24, 6, 64
    R4_DS_LOAD_B128      28, 6, 80
    R4_S_WAIT_LOADCNT    2
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 32, 8, 16, 32
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      0
    G1250_V_WMMA_F32_16X16X32_BF16 32, 40, 24, 32
%endmacro

; ============================================================================
; Phase 2 Tail Helper Macros (exact 8-wave k_lamport_ar_attn_tail_b8)
; ============================================================================
%macro G1250_PACK_2F32_TO_BF16_SANITIZED 9
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %2
    R4_V_AND_B32_E32     %4, R_IMM(1), %4
    R4_V_ADD_NC_U32_E32  %2, %6, %2
    R4_V_ADD_NC_U32_E32  %2, R_VSRC(%4), %2
    R4_V_LSHRREV_B32_E32 %2, R_IMM(16), %2
    R4_V_CMP_NE_U32_E32  %8, %2
    R4_V_CNDMASK_B32_E32 %2, R_IMM(0), %2

    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %3
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %3, %6, %3
    R4_V_ADD_NC_U32_E32  %3, R_VSRC(%5), %3
    R4_V_AND_B32_E32     %3, %7, %3
    R4_V_CMP_NE_U32_E32  %9, %3
    R4_V_CNDMASK_B32_E32 %3, R_IMM(0), %3

    R4_V_OR_B32_E32      %1, R_VSRC(%2), %3
%endmacro

%macro G1250_PACK_2F32_TO_BF16_SANITIZED_RO 10
    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %2
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %4, %7, %2
    R4_V_ADD_NC_U32_E32  %4, R_VSRC(%5), %4
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %4
    R4_V_CMP_NE_U32_E32  %9, %4
    R4_V_CNDMASK_B32_E32 %4, R_IMM(0), %4

    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %3
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %6, %7, %3
    R4_V_ADD_NC_U32_E32  %6, R_VSRC(%5), %6
    R4_V_AND_B32_E32     %6, %8, %6
    R4_V_CMP_NE_U32_E32  %10, %6
    R4_V_CNDMASK_B32_E32 %6, R_IMM(0), %6

    R4_V_OR_B32_E32      %1, R_VSRC(%4), %6
%endmacro

%macro G1250_PACK_2F32_TO_BF16_RO 8
    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %2
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %4, %7, %2
    R4_V_ADD_NC_U32_E32  %4, R_VSRC(%5), %4
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %4

    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %3
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %6, %7, %3
    R4_V_ADD_NC_U32_E32  %6, R_VSRC(%5), %6
    R4_V_AND_B32_E32     %6, %8, %6

    R4_V_OR_B32_E32      %1, R_VSRC(%4), %6
%endmacro

%macro G1250_AR8K_2LEVEL 5
    ; --- Step 1: Intra-package DPX exchange ---
    %assign _p 0
    %rep 8
    G1250_PACK_2F32_TO_BF16_SANITIZED (16 + _p), (%3 + _p * 2), (%3 + _p * 2 + 1), 2, 4, 28, 29, 30, 31
    %assign _p _p + 1
    %endrep

    G1250_GLOBAL_STORE_B128_SYS 3, 16, 32, (%5)
    G1250_GLOBAL_STORE_B128_SYS 3, 20, 32, (%5 + 4096)

    R4_S_MUL_I32         24, 40, 50
    R4_S_ADD_CO_U32      24, 18, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
.s1_spin_%1:
    G1250_GLOBAL_LOAD_B128_SYS 64, 9, 48, (%4)
    G1250_GLOBAL_LOAD_B128_SYS 68, 9, 48, (%4 + 4096)
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 2, R_IMM(16), (64 + _d)
    R4_V_CMP_EQ_U32_E32  31, 2
    R4_S_CBRANCH_VCCNZ   .s1_delay_%1
    R4_V_AND_B32_E32     2, 29, (64 + _d)
    R4_V_CMP_EQ_U32_E32  31, 2
    R4_S_CBRANCH_VCCNZ   .s1_delay_%1
    %assign _d _d + 1
    %endrep
    R4_S_BRANCH          .s1_got_%1

.s1_delay_%1:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s1_spin_%1
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.s1_got_%1:
    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 2, R_IMM(16), (64 + _d)
    R4_V_ADD_F32_E32     (%2 + _d * 2),     R_VSRC(%2 + _d * 2),     2
    R4_V_AND_B32_E32     2, 29, (64 + _d)
    R4_V_ADD_F32_E32     (%2 + _d * 2 + 1), R_VSRC(%2 + _d * 2 + 1), 2
    %assign _d _d + 1
    %endrep

    ; --- Step 2: Inter-package 4-way UALINK AllReduce ---
    %assign _p 0
    %rep 8
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO (24 + _p), (%2 + _p * 2), (%2 + _p * 2 + 1), 2, 4, 5, 28, 29, 30, 31
    %assign _p _p + 1
    %endrep

    G1250_GLOBAL_STORE_B128_SYS 3, 24, 34, (%4)
    G1250_GLOBAL_STORE_B128_SYS 3, 28, 34, (%4 + 4096)
    G1250_GLOBAL_STORE_B128_SYS 3, 24, 36, (%4)
    G1250_GLOBAL_STORE_B128_SYS 3, 28, 36, (%4 + 4096)
    G1250_GLOBAL_STORE_B128_SYS 3, 24, 38, (%4)
    G1250_GLOBAL_STORE_B128_SYS 3, 28, 38, (%4 + 4096)

    R4_S_MOV_B32         26, 41
    R4_S_MOV_B32         52, R_IMM(3)
.s2_peer_lp_%1:
    R4_S_MUL_I32         24, 26, 50
    R4_S_ADD_CO_U32      24, 18, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
.s2_spin_%1:
    G1250_GLOBAL_LOAD_B128_SYS 64, 9, 48, (%4)
    G1250_GLOBAL_LOAD_B128_SYS 68, 9, 48, (%4 + 4096)
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 2, R_IMM(16), (64 + _d)
    R4_V_CMP_EQ_U32_E32  31, 2
    R4_S_CBRANCH_VCCNZ   .s2_delay_%1
    R4_V_AND_B32_E32     2, 29, (64 + _d)
    R4_V_CMP_EQ_U32_E32  31, 2
    R4_S_CBRANCH_VCCNZ   .s2_delay_%1
    %assign _d _d + 1
    %endrep
    R4_S_BRANCH          .s2_got_%1

.s2_delay_%1:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s2_spin_%1
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.s2_got_%1:
    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 2, R_IMM(16), (64 + _d)
    R4_V_ADD_F32_E32     (%2 + _d * 2),     R_VSRC(%2 + _d * 2),     2
    R4_V_AND_B32_E32     2, 29, (64 + _d)
    R4_V_ADD_F32_E32     (%2 + _d * 2 + 1), R_VSRC(%2 + _d * 2 + 1), 2
    %assign _d _d + 1
    %endrep
    R4_S_ADD_CO_U32      26, 26, R_IMM(2)
    R4_S_AND_B32         26, 26, R_IMM(7)
    R4_S_SUB_CO_U32      52, 52, R_IMM(1)
    R4_S_CMP_EQ_U32      52, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s2_peer_lp_%1

    ; --- Step 3: Intra-package DPX broadcast ---
    R4_S_WAIT_STORECNT   0

    %assign _p 0
    %rep 8
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO (16 + _p), (%2 + _p * 2), (%2 + _p * 2 + 1), 2, 4, 5, 28, 29, 30, 31
    %assign _p _p + 1
    %endrep

    R4_S_MUL_I32         24, 40, 50
    R4_S_ADD_CO_U32      24, 18, 24
    R4_V_ADD_NC_U32_E32  3,  24, 10
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 32, (%4)
    G1250_GLOBAL_STORE_B128_SYS 3, 20, 32, (%4 + 4096)

    R4_S_MUL_I32         24, 17, 50
    R4_S_ADD_CO_U32      24, 18, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
.s3_spin_%1:
    G1250_GLOBAL_LOAD_B128_SYS 64, 9, 48, (%5)
    G1250_GLOBAL_LOAD_B128_SYS 68, 9, 48, (%5 + 4096)
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 2, R_IMM(16), (64 + _d)
    R4_V_CMP_EQ_U32_E32  31, 2
    R4_S_CBRANCH_VCCNZ   .s3_delay_%1
    R4_V_AND_B32_E32     2, 29, (64 + _d)
    R4_V_CMP_EQ_U32_E32  31, 2
    R4_S_CBRANCH_VCCNZ   .s3_delay_%1
    %assign _d _d + 1
    %endrep
    R4_S_BRANCH          .s3_got_%1

.s3_delay_%1:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s3_spin_%1
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.s3_got_%1:
    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 (%3 + _d * 2),     R_IMM(16), (64 + _d)
    R4_V_AND_B32_E32     (%3 + _d * 2 + 1), 29,        (64 + _d)
    %assign _d _d + 1
    %endrep
%endmacro

%macro G1250_RES_GATE_ELEM 2            ; v_x_old, v_y_inout
    R4_V_MUL_F32_E32     20, 22, 20
    R4_V_MUL_F32_E32     20, 53, 20
    R4_V_EXP_F32_E32     20, R_VSRC(20)
    R4_V_ADD_F32_E32     20, R_F1, 20
    R4_V_RCP_F32_E32     20, R_VSRC(20)

    R4_V_MUL_F32_E32     21, R_VSRC(20), 20
    R4_V_SUB_F32_E32     21, R_F1, 21
    R4_V_MAX_NUM_F32_E32 21, 55, 21
    R4_V_RSQ_F32_E32     22, R_VSRC(21)
    R4_V_MUL_F32_E32     21, R_VSRC(21), 22

    R4_V_MUL_F32_E32     21, R_VSRC(21), %1
    R4_V_FMAC_F32_E32    21, R_VSRC(20), %2
    R4_V_MOV_B32_E32     %2, R_VSRC(21)
    R4_V_FMAC_F32_E32    2,  R_VSRC(21), 21
%endmacro

; ============================================================================
; Kernel Descriptor & Entry
; ============================================================================
GFX1250_KERNEL_DESC 256, 192, LDS_TOTAL_BYTES, VGPR_COUNT, 0, 0x80
times (256 - 64) db 0

    ; ========================================================================
    ; PHASE 1: #5 o_proj BF16 WMMA (N_TILE=64, 4-wave n64_tdm3, 27 KiB LDS, 0 Barriers)
    ; Preserves s[0:1] (kernarg), s2 (tgid), s10 (M=B), s13 (split_k), v0 (tid 0..255)
    ; ========================================================================
    R4_S_MOV_B32         2, S_TTMP9
    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 29, 3                    ; s29 = wave_id (0..7)

    ; Waves 4..7: fast-path exit before full kernarg load!
    ; tgid >= M -> s_endpgm immediately (zero VGPR/LDS/CU waste!)
    ; tgid < M -> jump directly to Phase 2 poll (0 barriers before TDM drains!)
    R4_S_CMP_LT_U32      29, R_IMM(4)
    R4_S_CBRANCH_SCC1    .p1_gemm
    R4_S_LOAD_B32        10, 0, 0x18                ; s10 = M (B)
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .phase2_poll_entry
    R4_S_ENDPGM

.p1_gemm:
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B64        12, 0, 32
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         26, R_IMM(0)
    R4_S_MOV_B32         27, 13
.sk_log_lp:
    R4_S_CMP_GE_U32      27, R_IMM(2)
    R4_S_CBRANCH_SCC0    .sk_log_done
    R4_S_LSHR_B32        27, 27, R_IMM(1)
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_BRANCH          .sk_log_lp
.sk_log_done:
    R4_S_SUB_CO_U32      27, 13, R_IMM(1)
    R4_S_AND_B32         28, 2, 27
    R4_S_LSHR_B32        16, 2, 26

    R4_S_MOV_B32_LIT     14, (N_TILE - 1)
    R4_S_ADD_CO_U32      14, 11, 14
    R4_S_LSHR_B32        14, 14, R_IMM(N_TILE_SHIFT)

    R4_S_MOV_B32         15, R_IMM(0)
.div_lp:
    R4_S_CMP_LT_U32      16, 14
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      16, 16, 14
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_LSHL_B32        17, 15, R_IMM(4)
    R4_S_LSHL_B32        20, 16, R_IMM(N_TILE_SHIFT)

    R4_S_CMP_LT_U32      17, 10
    R4_S_CBRANCH_SCC1    .m_ok
    R4_S_BRANCH          .sig_wave
.m_ok:

    R4_V_AND_B32_E32     1, R_IMM(15), 0
    R4_V_AND_B32_E32     2, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2

    R4_S_LSHL_B32        18, 29, R_IMM(WAVE_ROW_SHIFT)
    R4_S_ADD_CO_U32      18, 20, 18
    R4_S_CMP_LT_U32      18, 11
    R4_S_CBRANCH_SCC1    .nbase_ok
    R4_S_BRANCH          .sig_wave
.nbase_ok:

    R4_S_SUB_CO_U32      30, 11, 18
    R4_S_CMP_LT_U32      30, R_IMM(ROWS_PER_WAVE)
    R4_S_CBRANCH_SCC1    .remn_ok
    R4_S_MOV_B32         30, R_IMM(ROWS_PER_WAVE)
.remn_ok:

    R4_S_MUL_I32         20, 10, 11
    R4_S_LSHL_B32        20, 20, R_IMM(2)
    R4_S_MUL_I32         20, 20, 28
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_LSHL_B32        19, 12, R_IMM(1)
    R4_S_LSHR_B32        23, 12, R_IMM(6)
    R4_S_LSHR_B32        23, 23, 26
    R4_S_MUL_I32         24, 28, 23
    R4_S_LSHL_B32        24, 24, R_IMM(7)

    R4_S_MUL_I32         20, 17, 19
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 24
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MUL_I32         20, 18, 19
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 24
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_MOV_B32_LIT     51, WAVE_LDS_BYTES
    R4_S_MUL_I32         48, 29, 51
    R4_S_MOV_B32_LIT     51, B_STAGE_BYTES
    R4_S_ADD_CO_U32      49, 48, 51
    R4_S_ADD_CO_U32      50, 49, 51

    R4_S_MOV_B32_LIT     51, 0x01FFFFFF
    R4_S_MOV_B32_LIT     52, 0x80000000
    R4_S_MOV_B32         32, R_IMM(1)
    R4_S_MOV_B32         33, 48
    R4_S_MOV_B32         34, 8
    R4_S_AND_B32         35, 9, 51
    R4_S_OR_B32          35, 35, 52

    R4_S_MOV_B32_LIT     40, TDM_B_D1_DW0
    R4_S_MOV_B32_LIT     41, (128 << 16)
    R4_S_LSHL_B32        42, 30, R_IMM(16)
    R4_S_MOV_B32_LIT     43, (128 << 16)
    R4_S_MOV_B32         44, 30
    R4_S_MOV_B32         45, 19
    R4_S_MOV_B32         46, R_IMM(0)
    R4_S_MOV_B32         47, R_IMM(0)

    R4_S_SUB_CO_U32      51, 10, 17
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_V_MOV_B32_E32     5, 51
    R4_V_CMP_LT_U32_E32  51, 1
    R4_V_CNDMASK_B32_E32 5, R_VSRC(1), 5

    R4_V_LSHLREV_B32_E32 7, R_IMM(5), 2
    R4_V_MUL_LO_U32      3, R_VSRC(5), 19
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 7

    R4_S_MOV_B32_LIT     51, W_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      4, R_VSRC(1), 51
    R4_V_ADD_NC_U32_E32  4, R_VSRC(4), 7
    R4_S_MOV_B32_LIT     51, 128

    %assign _r 32
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_done
    R4_S_CMP_EQ_U32      23, R_IMM(1)
    R4_S_CBRANCH_SCC0    .k_multi
    ISSUE_TDM_STAGE      0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    0
    R4_S_BRANCH          .k_done

.k_multi:
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    R4_S_SUB_CO_U32      23, 23, R_IMM(2)

.k_lp3:
    R4_S_CMP_GE_U32      23, R_IMM(3)
    R4_S_CBRANCH_SCC0    .k_tail3
    ISSUE_TDM_STAGE      2
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    0
    ISSUE_TDM_STAGE      0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    1
    ISSUE_TDM_STAGE      1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    2
    R4_S_SUB_CO_U32      23, 23, R_IMM(3)
    R4_S_BRANCH          .k_lp3

.k_tail3:
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_tail3_0
    R4_S_CMP_EQ_U32      23, R_IMM(1)
    R4_S_CBRANCH_SCC1    .k_tail3_1

    ISSUE_TDM_STAGE      2
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    0
    ISSUE_TDM_STAGE      0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE    2
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    0
    R4_S_BRANCH          .k_done

.k_tail3_1:
    ISSUE_TDM_STAGE      2
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE    1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    2
    R4_S_BRANCH          .k_done

.k_tail3_0:
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE    0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    1

.k_done:
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2
    R4_V_ADD_NC_U32_E32  10, 17, 10
    R4_S_LSHL_B32        36, 11, R_IMM(2)

    R4_V_ADD_NC_U32_E32  11, 18, 1
    R4_V_MOV_B32_E32     12, R_VSRC(10)
    R4_V_MUL_LO_U32      13, R_VSRC(12), 11
    R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 11
    R4_V_LSHLREV_B32_E32 13, R_IMM(2), 13

    R4_V_CMP_GT_U32_E32  11, 11
    R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_sub

    %assign _i 0
    %rep 8
        R4_V_CMP_GT_U32_E32  10, 12
        R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
        R4_S_CBRANCH_EXECZ   .skip_st_%[_i]
        G1250_GLOBAL_STORE_B32_DEV 13, (32 + _i), 4, 0
.skip_st_%[_i]:
        R4_S_MOV_B32         S_EXEC_LO, 38
        R4_V_ADD_NC_U32_E32  12, R_IMM(1), 12
        R4_V_ADD_NC_U32_E32  13, 36, 13
        %assign _i _i + 1
    %endrep

.skip_sub:
    R4_S_MOV_B32         S_EXEC_LO, 37
    R4_S_WAIT_STORECNT   0

.sig_wave:
    ; TDM is 100% drained AND all SCOPE_DEV stores drained!
    R4_S_LOAD_B128       24, 0, 0x28                ; s[24:25]=done_flag_ptr, s26=target_cnt, s27=my_rank
    R4_S_CMP_LT_U32      2, 10                      ; tgid < B?
    R4_S_CBRANCH_SCC1    .sig_p2_wg

    ; tgid >= B (Waves 4..7 already exited via s_endpgm):
    ; Barrier Waves 0..3 -> ONLY Wave 0 Lane 0 signals +4 (4x fewer L2 atomics!)
    R4_S_BARRIER
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC0    .sig_done_exit
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_V_MOV_B32_E32     11, R_IMM(4)
    G1250_GLOBAL_ATOMIC_ADD_U32_DEV 10, 11, 24
.sig_done_exit:
    R4_S_ENDPGM

.sig_p2_wg:
    ; tgid < B (only 8 WGs): each Wave 0..3 signals +1 without touching WG barrier!
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32         28, S_EXEC_LO
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_V_MOV_B32_E32     11, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_DEV 10, 11, 24
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BRANCH          .phase2_poll

    ; ========================================================================
    ; PHASE 2: Native 8-Wave #6 2-Level Lamport AR + Attn Tail (tgid < B)
    ; ========================================================================
.phase2_poll_entry:
    ; Waves 4..7 of WGs tgid < B enter here directly (0 barriers before TDM drains!)
    R4_S_LOAD_B32        13, 0, 0x24                ; s13 = split_k
    R4_S_LOAD_B128       24, 0, 0x28                ; s[24:25]=done_flag_ptr, s26=target_cnt, s27=my_rank
    R4_S_WAIT_KMCNT      0
    R4_V_MOV_B32_E32     10, R_IMM(0)

.phase2_poll:
    ; All 8 waves poll *done_flag_ptr >= target_cnt (target = gen * 4 * total_wgs),
    ; then synchronize with R4_S_BARRIER + CU-scope global_inv once TDM is 100% drained!
    R4_S_MOV_B32_LIT     30, 0x04000000
.p2_spin:
    R4_S_MOV_B32         28, S_EXEC_LO
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_LOAD_B32_DEV 11, 10, 24, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_V_READFIRSTLANE_B32 28, 11
    R4_S_CMP_GE_U32      28, 26
    R4_S_CBRANCH_SCC1    .p2_bar
    G1250_S_SLEEP        1
    R4_S_SUB_CO_U32      30, 30, R_IMM(1)
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC0    .p2_spin
.p2_bar:
    ; All Phase-1 stores & Phase-2 in_local_f32 loads use SCOPE_DEV (L2-coherent, L1-bypass)
    ; and all 8 waves independently verified *done_flag >= target_cnt -> 0 barrier, 0 L1 inv!

    ; Load Phase 2 kernargs (exact register map of k_lamport_ar_attn_tail_b8!)
    R4_S_MOV_B32         16, 10                     ; s16 = B
    R4_S_MOV_B32         23, 13                     ; s23 = split_k
    R4_S_MOV_B32         17, 27                     ; s17 = my_rank
    R4_S_LOAD_B64        6,  0, 0x00                ; s[6:7] = in_local_f32
    R4_S_LOAD_B32        18, 0, 0x38                ; s18 = cur_slot_bytes
    R4_S_LOAD_B32        19, 0, 0x3C                ; s19 = clr_slot_bytes
    R4_S_LOAD_B64        4,  0, 0x40                ; s[4:5] = x_hidden
    R4_S_LOAD_B256       8,  0, 0x48                ; s[8:9]=out_bf16, s[10:11]=out_f32, s[12:13]=res_gate_w, s[14:15]=pre_ffn_w
    R4_S_LOAD_B32        20, 0, 0x68                ; s20 = eps_post
    R4_S_LOAD_B32        21, 0, 0x6C                ; s21 = eps_pre
    R4_S_LOAD_B32        22, 0, 0x70                ; s22 = inv_temp
    R4_S_WAIT_KMCNT      0

    R4_S_OR_B32          54, 10, 11                 ; out_f32 != 0 flag

    R4_S_XOR_B32         40, 17, R_IMM(1)
    R4_S_ADD_CO_U32      41, 17, R_IMM(2)
    R4_S_AND_B32         41, 41, R_IMM(7)
    R4_S_ADD_CO_U32      42, 17, R_IMM(4)
    R4_S_AND_B32         42, 42, R_IMM(7)
    R4_S_ADD_CO_U32      43, 17, R_IMM(6)
    R4_S_AND_B32         43, 43, R_IMM(7)

    R4_S_MOV_B32_LIT     24, 0x80
    R4_S_ADD_CO_U32      44, 0, 24
    R4_S_ADD_CO_CI_U32   45, 1, R_IMM(0)

    %assign _k 0
    %rep 4
    R4_S_LSHL_B32        24, (40 + _k), R_IMM(3)
    R4_S_ADD_CO_U32      26, 44, 24
    R4_S_ADD_CO_CI_U32   27, 45, R_IMM(0)
    R4_S_LOAD_B64        (32 + _k * 2), 26, 0
    %assign _k _k + 1
    %endrep

    R4_S_LSHL_B32        24, 17, R_IMM(3)
    R4_S_ADD_CO_U32      26, 44, 24
    R4_S_ADD_CO_CI_U32   27, 45, R_IMM(0)
    R4_S_LOAD_B64        48, 26, 0

    R4_S_LSHL_B32        24, 2, R_IMM(15)
    R4_S_LSHL_B32        25, 2, R_IMM(14)
    R4_S_ADD_CO_U32      4,  4,  24
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_ADD_CO_U32      6,  6,  24
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  25
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 24
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1,  R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 0
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12
    R4_V_AND_B32_E32     13, R_IMM(31), 0
    R4_V_MOV_B32_LIT     14, 0x39000000
    R4_V_MOV_B32_E32     15, R_IMM(0)

    ; Load 32 local F32 partials (SCOPE_DEV)
    G1250_GLOBAL_LOAD_B128_DEV 32, 1, 6, 0
    G1250_GLOBAL_LOAD_B128_DEV 36, 1, 6, 16
    G1250_GLOBAL_LOAD_B128_DEV 40, 1, 6, 8192
    G1250_GLOBAL_LOAD_B128_DEV 44, 1, 6, 8208
    G1250_GLOBAL_LOAD_B128_DEV 48, 1, 6, 16384
    G1250_GLOBAL_LOAD_B128_DEV 52, 1, 6, 16400
    G1250_GLOBAL_LOAD_B128_DEV 56, 1, 6, 24576
    G1250_GLOBAL_LOAD_B128_DEV 60, 1, 6, 24592

    R4_S_LSHL_B32        50, 16, R_IMM(14)
    R4_V_ADD_NC_U32_E32  10, 25, 11
    R4_S_MUL_I32         24, 17, 50
    R4_S_ADD_CO_U32      24, 18, 24
    R4_V_ADD_NC_U32_E32  3,  24, 10

    R4_S_MOV_B32_LIT     28, 0x00007FFF
    R4_S_MOV_B32_LIT     29, 0xFFFF0000
    R4_S_MOV_B32_LIT     30, 0x00008000
    R4_S_MOV_B32_LIT     31, 0x80000000
    R4_S_MOV_B32_LIT     53, 0xBFB8AA3B
    R4_S_MOV_B32_LIT     55, 0x3A83126F

    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32_LIT     51, 0x04000000

    ; Optional fused Split-K reduction when split_k >= 2
    R4_S_CMP_GE_U32      23, R_IMM(2)
    R4_S_CBRANCH_SCC0    .p2_sk_done

    R4_S_LSHL_B32        25, 16, R_IMM(15)
    R4_S_SUB_CO_U32      23, 23, R_IMM(1)
.p2_sk_lp:
    R4_S_ADD_CO_U32      6,  6,  25
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    G1250_GLOBAL_LOAD_B128_DEV 16, 1,  6, 0
    G1250_GLOBAL_LOAD_B128_DEV 20, 1,  6, 16
    G1250_GLOBAL_LOAD_B128_DEV 24, 1,  6, 8192
    G1250_GLOBAL_LOAD_B128_DEV 28, 1,  6, 8208
    G1250_GLOBAL_LOAD_B128_DEV 64, 1,  6, 16384
    G1250_GLOBAL_LOAD_B128_DEV 68, 1,  6, 16400
    R4_S_WAIT_LOADCNT    2

    %assign _j 0
    %rep 16
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (16 + _j)
    %assign _j _j + 1
    %endrep

    G1250_GLOBAL_LOAD_B128_DEV 16, 1,  6, 24576
    G1250_GLOBAL_LOAD_B128_DEV 20, 1,  6, 24592
    R4_S_SUB_CO_U32      23, 23, R_IMM(1)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (48 + _j), R_VSRC(48 + _j), (64 + _j)
    R4_V_ADD_F32_E32     (56 + _j), R_VSRC(56 + _j), (16 + _j)
    %assign _j _j + 1
    %endrep

    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC0    .p2_sk_lp
.p2_sk_done:

    ; 2-Level DPX+UALINK Split-Half Lamport AllReduce
    R4_S_AND_B32         24, 17, R_IMM(1)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ar_odd

    G1250_AR8K_2LEVEL    even, 32, 48, 0, 8192
    R4_S_BRANCH          .ar_done
.ar_odd:
    G1250_AR8K_2LEVEL    odd,  48, 32, 8192, 0
.ar_done:

    ; Phase 2c: Weightless post_attn_norm
    R4_V_MOV_B32_E32     2, R_IMM(0)
    %assign _j 0
    %rep 32
    R4_V_FMAC_F32_E32    2, R_VSRC(32 + _j), (32 + _j)
    %assign _j _j + 1
    %endrep

    R4_WAVE32_SUM_F32    2, 64
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st1
    R4_DS_STORE_B32      12, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st1:
    R4_S_MOV_B32         S_EXEC_LO, 24
    R4_S_BARRIER

    R4_DS_LOAD_B32       64, 15, 0
    R4_DS_LOAD_B32       65, 15, 4
    R4_DS_LOAD_B32       66, 15, 8
    R4_DS_LOAD_B32       67, 15, 12
    R4_DS_LOAD_B32       68, 15, 16
    R4_DS_LOAD_B32       69, 15, 20
    R4_DS_LOAD_B32       70, 15, 24
    R4_DS_LOAD_B32       71, 15, 28
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_ADD_F32_E32     64, R_VSRC(64), 65
    R4_V_ADD_F32_E32     66, R_VSRC(66), 67
    R4_V_ADD_F32_E32     68, R_VSRC(68), 69
    R4_V_ADD_F32_E32     70, R_VSRC(70), 71
    R4_V_ADD_F32_E32     64, R_VSRC(64), 66
    R4_V_ADD_F32_E32     68, R_VSRC(68), 70
    R4_V_ADD_F32_E32     2,  R_VSRC(64), 68

    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 20
    R4_V_RSQ_F32_E32     2, R_VSRC(2)
    %assign _j 0
    %rep 32
    R4_V_MUL_F32_E32     (32 + _j), R_VSRC(32 + _j), 2
    %assign _j _j + 1
    %endrep

    ; Phase 2d: res_gate_attn
    R4_V_MOV_B32_E32     2, R_IMM(0)

    %assign _c 0
    %rep 4
    R4_GLOBAL_LOAD_B128  64, 1,  4,  (_c * 8192)
    R4_GLOBAL_LOAD_B128  68, 1,  4,  (_c * 8192 + 16)
    R4_GLOBAL_LOAD_B128  16, 11, 12, (_c * 4096)
    R4_S_WAIT_LOADCNT    0

    %assign _p 0
    %rep 4
    R4_V_LSHLREV_B32_E32 20, R_IMM(16), (16 + _p)
    G1250_RES_GATE_ELEM  (64 + _p * 2),     (32 + _c * 8 + _p * 2)
    R4_V_AND_B32_E32     20, 29, (16 + _p)
    G1250_RES_GATE_ELEM  (64 + _p * 2 + 1), (32 + _c * 8 + _p * 2 + 1)
    %assign _p _p + 1
    %endrep

    G1250_GLOBAL_STORE_B128 1, (32 + _c * 8),     4, (_c * 8192)
    G1250_GLOBAL_STORE_B128 1, (32 + _c * 8 + 4), 4, (_c * 8192 + 16)
    %assign _c _c + 1
    %endrep

    ; Phase 2e: pre_ffn_norm -> out_bf16 + optional out_f32
    R4_WAVE32_SUM_F32    2, 64
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st2
    R4_DS_STORE_B32      12, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st2:
    R4_S_MOV_B32         S_EXEC_LO, 24
    R4_S_BARRIER

    R4_DS_LOAD_B32       64, 15, 0
    R4_DS_LOAD_B32       65, 15, 4
    R4_DS_LOAD_B32       66, 15, 8
    R4_DS_LOAD_B32       67, 15, 12
    R4_DS_LOAD_B32       68, 15, 16
    R4_DS_LOAD_B32       69, 15, 20
    R4_DS_LOAD_B32       70, 15, 24
    R4_DS_LOAD_B32       71, 15, 28
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     64, R_VSRC(64), 65
    R4_V_ADD_F32_E32     66, R_VSRC(66), 67
    R4_V_ADD_F32_E32     68, R_VSRC(68), 69
    R4_V_ADD_F32_E32     70, R_VSRC(70), 71
    R4_V_ADD_F32_E32     64, R_VSRC(64), 66
    R4_V_ADD_F32_E32     68, R_VSRC(68), 70
    R4_V_ADD_F32_E32     2,  R_VSRC(64), 68

    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 21
    R4_V_RSQ_F32_E32     2, R_VSRC(2)

    R4_GLOBAL_LOAD_B128  64, 11, 14, 0
    R4_GLOBAL_LOAD_B128  68, 11, 14, 4096
    R4_GLOBAL_LOAD_B128  16, 11, 14, 8192
    R4_GLOBAL_LOAD_B128  20, 11, 14, 12288

    R4_S_WAIT_STORECNT   0
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 4, R_IMM(16), (64 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (32 + _d * 2),     R_VSRC(32 + _d * 2),     4
    R4_V_MUL_F32_E32     (32 + _d * 2),     R_VSRC(32 + _d * 2),     2
    R4_V_AND_B32_E32     4, 29, (64 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (32 + _d * 2 + 1), R_VSRC(32 + _d * 2 + 1), 4
    R4_V_MUL_F32_E32     (32 + _d * 2 + 1), R_VSRC(32 + _d * 2 + 1), 2
    %assign _d _d + 1
    %endrep
    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 4, R_IMM(16), (16 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (48 + _d * 2),     R_VSRC(48 + _d * 2),     4
    R4_V_MUL_F32_E32     (48 + _d * 2),     R_VSRC(48 + _d * 2),     2
    R4_V_AND_B32_E32     4, 29, (16 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (48 + _d * 2 + 1), R_VSRC(48 + _d * 2 + 1), 4
    R4_V_MUL_F32_E32     (48 + _d * 2 + 1), R_VSRC(48 + _d * 2 + 1), 2
    %assign _d _d + 1
    %endrep

    R4_S_CMP_EQ_U32      54, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_out_f32
    G1250_GLOBAL_STORE_B128 1, 32, 10, 0
    G1250_GLOBAL_STORE_B128 1, 36, 10, 16
    G1250_GLOBAL_STORE_B128 1, 40, 10, 8192
    G1250_GLOBAL_STORE_B128 1, 44, 10, 8208
    G1250_GLOBAL_STORE_B128 1, 48, 10, 16384
    G1250_GLOBAL_STORE_B128 1, 52, 10, 16400
    G1250_GLOBAL_STORE_B128 1, 56, 10, 24576
    G1250_GLOBAL_STORE_B128 1, 60, 10, 24592
.skip_out_f32:

    %assign _p 0
    %rep 8
    G1250_PACK_2F32_TO_BF16_RO (64 + _p), (32 + _p * 2), (32 + _p * 2 + 1), 4, 5, 6, 28, 29
    %assign _p _p + 1
    %endrep
    %assign _p 0
    %rep 8
    G1250_PACK_2F32_TO_BF16_RO (16 + _p), (48 + _p * 2), (48 + _p * 2 + 1), 4, 5, 6, 28, 29
    %assign _p _p + 1
    %endrep

    G1250_GLOBAL_STORE_B128 11, 64, 8, 0
    G1250_GLOBAL_STORE_B128 11, 68, 8, 4096
    G1250_GLOBAL_STORE_B128 11, 16, 8, 8192
    G1250_GLOBAL_STORE_B128 11, 20, 8, 12288

    ; Phase 2f: Clear 5 used half-slots in own inbox's clr_slot
    R4_V_MOV_B32_LIT     28, 0x80008000
    R4_V_MOV_B32_LIT     29, 0x80008000
    R4_V_MOV_B32_LIT     30, 0x80008000
    R4_V_MOV_B32_LIT     31, 0x80008000

    R4_S_AND_B32         24, 17, R_IMM(1)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .clr_odd

    %assign _s 40
    %rep 4
    R4_S_MUL_I32         24, _s, 50
    R4_S_ADD_CO_U32      24, 19, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
    G1250_GLOBAL_STORE_B128_SYS 9, 28, 48, 0
    G1250_GLOBAL_STORE_B128_SYS 9, 28, 48, 4096
    %assign _s _s + 1
    %endrep

    R4_S_MUL_I32         24, 17, 50
    R4_S_ADD_CO_U32      24, 19, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
    G1250_GLOBAL_STORE_B128_SYS 9, 28, 48, 8192
    G1250_GLOBAL_STORE_B128_SYS 9, 28, 48, 12288
    R4_S_BRANCH          .clr_done

.clr_odd:
    %assign _s 40
    %rep 4
    R4_S_MUL_I32         24, _s, 50
    R4_S_ADD_CO_U32      24, 19, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
    G1250_GLOBAL_STORE_B128_SYS 9, 28, 48, 8192
    G1250_GLOBAL_STORE_B128_SYS 9, 28, 48, 12288
    %assign _s _s + 1
    %endrep

    R4_S_MUL_I32         24, 17, 50
    R4_S_ADD_CO_U32      24, 19, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
    G1250_GLOBAL_STORE_B128_SYS 9, 28, 48, 0
    G1250_GLOBAL_STORE_B128_SYS 9, 28, 48, 4096

.clr_done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
