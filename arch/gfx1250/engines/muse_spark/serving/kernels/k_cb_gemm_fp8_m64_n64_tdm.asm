; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_gemm_fp8_m64_n128_tdm.asm
;   GFX1250 Native FP8 WMMA (v_wmma_f32_16x16x64_fp8_fp8) + 3-Stage TDM
;   High-AI Wide-M/N (M_TILE=64, N_TILE=128, K_TILE=128 FP8 = 128 B/row)
;   Split-K GEMM Kernel (4-Wave/WG, 54 KiB LDS, 128 VGPRs, ZERO Barriers!)
;
;   Used by Target & DFlash2 LM Head at M=1..1024 (2x less HBM4 + 2x WMMA K!).
;
; Kernarg (64B):
;   +0x00: u64 C_out         (f32[split_k, M, N])
;   +0x08: u64 A_fp8         (u8[M, K] OCP FP8 E4M3)
;   +0x10: u64 B_fp8         (u8[N, K] OCP FP8 E4M3)
;   +0x18: u32 M             (1..inf)
;   +0x1C: u32 N             (1..inf)
;   +0x20: u32 K             (multiple of 128 * split_k)
;   +0x24: u32 split_k       (power of 2: 1, 2, 4, 8, 16)
;   +0x28: u32 flags         (0 = F32 output, 1 = BF16 output when split_k == 1 && scale_A != 0)
;   +0x2C: u32 _pad          (0)
;   +0x30: u64 scale_B       (f32[N] per-row weight dequant scale)
;   +0x38: u64 scale_A       (optional f32[M] per-row activation scale; 0 = 1.0f)
;
; Launch:
;   block_x   = 128 (4 Wave32s/WG)
;   grid_x    = ((M + 63) / 64) * ((N + 127) / 128) * split_k * 128
;   lds_bytes = 55296 (54 KiB), vgprs = 128
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifndef TDM_FLAGS
%define TDM_FLAGS       TDM_FLAG_DEFAULT
%endif

%define WAVES_PER_WG    2
%define ROWS_PER_WAVE   32
%define WAVE_ROW_SHIFT  5
%define N_TILE          64
%define N_TILE_SHIFT    6
%define VGPR_COUNT      128
%ifdef FP8_SA                                       ; split-A (Agent C): 1 = exact kernel (VGPR 128), bin k_cb_gemm_fp8_m64_sa_tdm.bin
%if FP8_SA != 1
%error "FP8_SA must be 1 (exact split-A)"
%endif
%ifdef FP8_MSUB
%error "FP8_SA needs the default M64 build (no FP8_MSUB)"
%endif
%define FP8_SA_X
%endif

%define B_LDS_ROW_STRIDE    144
%define B_SUBTILE_BYTES     (16 * B_LDS_ROW_STRIDE)             ; 2304 B
%define B_STAGE_BYTES       (ROWS_PER_WAVE * B_LDS_ROW_STRIDE)  ; 4608 B
%define WAVE_LDS_BYTES      (3 * B_STAGE_BYTES)                 ; 13824 B
%define LDS_TOTAL_BYTES     (WAVES_PER_WG * WAVE_LDS_BYTES)     ; 55296 B
%ifdef FP8_SA_X                                     ; + 3 A slots after both waves' B rings (see FP8_SA below)
%define SA_A_BASE           (WAVES_PER_WG * WAVE_LDS_BYTES)     ; 27648 B
%define SA_A_ROW            144                                 ; 128 B of K + 16 B pad per A row (as B: conflict-free b128)
%define SA_SUB_BYTES        (16 * SA_A_ROW)                     ; 2304 B per 16-row M-subtile
%define SA_SLOT_BYTES       (64 * SA_A_ROW)                     ; 9216 B per K-tile slot
%undef LDS_TOTAL_BYTES
%define LDS_TOTAL_BYTES     (SA_A_BASE + 3 * SA_SLOT_BYTES)     ; 55296 B
%endif
%define TDM_B_D1_DW0        0x07100000

%macro G1250_GLOBAL_STORE_B16 4 ; vaddr, vdata, saddr, offset
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro ISSUE_TDM_STAGE 1 ; stage_idx
    R4_S_MOV_B32         33, (48 + (%1))
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS
    R4_S_ADD_CO_U32      34, 34, 51
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
%endmacro

%ifdef FP8_MSUB
; ----------------------------------------------------------------------------------------------------------------------
; FP8_MSUB = 1 | 2 (Agent C, lever 4 B1; bins k_cb_gemm_fp8_m16_tdm.bin / k_cb_gemm_fp8_m32_tdm.bin, drafter M_df <= 16 / 32).
; Bit-identical to the default M64 build for M <= 16 * FP8_MSUB: same grid, split-K slice, K order, WMMA, LDS, epilogue.
;  (1) only the FP8_MSUB live 16-row M-subtiles issue A loads and WMMAs. Rows >= M are never read by either build (A rows
;      are clamped to M-1) and never stored (epilogue row mask, unchanged); subtiles >= FP8_MSUB keep zero accumulators
;      whose rows the epilogue masks out.
;  (2) A-operand prefetch: the second K-half's A (sub0 -> v40..47, sub1 -> v48..55, the registers subtiles 2/3 used)
;      is issued at the top of CONSUME, before the first half's WMMAs, instead of after them. Same addresses (s[6:7]
;      sequence unchanged), same bytes into the same WMMAs. The first-half wait stays a full s_wait_loadcnt 0 (no reliance
;      on in-order VMEM returns; the partial 2 * FP8_MSUB wait was dropped after the in-situ determinism study).
;  (3) Hazard guard: 8 x v_nop at .k_done. gfx1250 does not interlock a VALU that overwrites an in-flight WMMA's A/B or
;      reads its D (LLVM checkWMMACoexecutionHazards); the epilogue's first VALUs write v10/v11/v14 (A v8..15) and v16/v17
;      (B v16..23) only 2-5 VALU slots after the last WMMA here (fewer WMMAs than M64). 8 = WMMA_HZ in
;      k_cb_df_gqa_128_wmma_splitkv.asm, the largest VALU wait-state count of the rule. Timing-only, no arithmetic change.
;  (4) FP8_APF (Agent C, item 6d-A; candidate, not in the default bins): A software-pipelined by one K step. Step t's A
;      (both K-halves, all live subtiles) is issued at step t-1, right after step t-1's s_wait_loadcnt 0, into the other
;      of two A buffers (buffer 0 = v8..15/v32..39/v40..47/v48..55 as above, buffer 1 = v96..103/v104..111/v112..119/
;      v120..127 = the dead subtile-2/3 accumulators, not zeroed). Step t starts with s_wait_loadcnt 0 (only A_t can be
;      outstanding), then issues A_t+1, then its WMMAs on A_t. The last step issues nothing (no read past the K slice).
;      Same s[6:7] sequence (+64 per K-half), same bytes into the same WMMAs in the same order, same TDM issue/wait
;      sequence, same accumulator chain: bit-identical for M <= 16 * FP8_MSUB. Loop unrolled to 6 steps (3 TDM stages x 2
;      A buffers) plus a 3-step remainder and the stock 2..4-step tails for each starting buffer. No VGPR/LDS change.
;      WAR: A_t+1 overwrites the buffer step t-1's WMMAs read; >= 11 instructions and the TDM wait separate them, and the
;      VMEM return is hundreds of cycles later (the default M64 build reloads v8..v55 4-8 instructions after the WMMAs
;      that read them). FP8_APF implies FP8_EPI: otherwise the dead-subtile epilogue would read the never-zeroed
;      buffer-1 registers (masked out, but dbu_fix UNDEF-ALL).
;  (5) FP8_EPI (with FP8_MSUB): the epilogues visit only the FP8_MSUB live subtiles. Rows of subtiles >= FP8_MSUB are
;      >= 16 * FP8_MSUB >= M and were never stored (row mask), so the output bytes are unchanged; this only drops the
;      masked-out row loops (and the masked scale_A loads) of the dead subtiles. As for the stock bins, the engine
;      selects m16/m32 only for M <= 16/32 (muse_batch_816b.asm .fp8_m_big).
; ----------------------------------------------------------------------------------------------------------------------
%if FP8_MSUB != 1 && FP8_MSUB != 2
%error "FP8_MSUB must be 1 or 2"
%endif
%define WMMA_GUARD                                  ; (3)
%macro PREFETCH_A_KH0 0
    R4_GLOBAL_LOAD_B128  8,  3, 6, 0
    R4_GLOBAL_LOAD_B128  12, 3, 6, 16
%if FP8_MSUB == 2
    R4_GLOBAL_LOAD_B128  32, 5, 6, 0
    R4_GLOBAL_LOAD_B128  36, 5, 6, 16
%endif
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
%endmacro

%macro CONSUME_TDM_STAGE 1 ; stage_idx
    R4_V_ADD_NC_U32_E32  0, (48 + (%1)), 4

    ; second K-half A, issued before the first half's WMMAs (was issued after them)
    R4_GLOBAL_LOAD_B128  40, 3, 6, 0
    R4_GLOBAL_LOAD_B128  44, 3, 6, 16
%if FP8_MSUB == 2
    R4_GLOBAL_LOAD_B128  48, 5, 6, 0
    R4_GLOBAL_LOAD_B128  52, 5, 6, 16
%endif
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)

    R4_DS_LOAD_B128      16, 0, 0
    R4_DS_LOAD_B128      20, 0, 16
    R4_DS_LOAD_B128      24, 0, B_SUBTILE_BYTES
    R4_DS_LOAD_B128      28, 0, (B_SUBTILE_BYTES + 16)

    R4_S_WAIT_LOADCNT    0                          ; full wait (see (2)): both K-halves' A landed
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X64_FP8 64,  8,  16, 64
%if FP8_MSUB == 2
    G1250_V_WMMA_F32_16X16X64_FP8 80,  32, 16, 80
%endif

    R4_DS_LOAD_B128      16, 0, 64
    R4_DS_LOAD_B128      20, 0, 80

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X64_FP8 72,  8,  24, 72
%if FP8_MSUB == 2
    G1250_V_WMMA_F32_16X16X64_FP8 88,  32, 24, 88
%endif

    R4_DS_LOAD_B128      24, 0, (B_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      28, 0, (B_SUBTILE_BYTES + 80)

    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X64_FP8 64,  40, 16, 64
%if FP8_MSUB == 2
    G1250_V_WMMA_F32_16X16X64_FP8 80,  48, 16, 80
%endif

    R4_S_WAIT_DSCNT      0
    G1250_V_WMMA_F32_16X16X64_FP8 72,  40, 24, 72
%if FP8_MSUB == 2
    G1250_V_WMMA_F32_16X16X64_FP8 88,  48, 24, 88
%endif
%endmacro

%ifdef FP8_APF
; A buffer b (0/1): first VGPR of K-half h, live subtile s (see (4))
%define APF_R00(b)  (8  + (b) * 88)                 ; kh0 sub0: v8  | v96
%define APF_R01(b)  (32 + (b) * 72)                 ; kh0 sub1: v32 | v104
%define APF_R10(b)  (40 + (b) * 72)                 ; kh1 sub0: v40 | v112
%define APF_R11(b)  (48 + (b) * 72)                 ; kh1 sub1: v48 | v120

%macro APF_ISSUE_A 1 ; buf: one K step of A (both K-halves), same s[6:7] sequence as PREFETCH_A_KH0 + CONSUME's KH1
    R4_GLOBAL_LOAD_B128  APF_R00(%1),       3, 6, 0
    R4_GLOBAL_LOAD_B128  (APF_R00(%1) + 4), 3, 6, 16
%if FP8_MSUB == 2
    R4_GLOBAL_LOAD_B128  APF_R01(%1),       5, 6, 0
    R4_GLOBAL_LOAD_B128  (APF_R01(%1) + 4), 5, 6, 16
%endif
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  APF_R10(%1),       3, 6, 0
    R4_GLOBAL_LOAD_B128  (APF_R10(%1) + 4), 3, 6, 16
%if FP8_MSUB == 2
    R4_GLOBAL_LOAD_B128  APF_R11(%1),       5, 6, 0
    R4_GLOBAL_LOAD_B128  (APF_R11(%1) + 4), 5, 6, 16
%endif
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
%endmacro

%macro CONSUME_APF 3 ; stage_idx, A buffer of this step, 1 = issue the next step's A into the other buffer
    R4_V_ADD_NC_U32_E32  0, (48 + (%1)), 4

    R4_DS_LOAD_B128      16, 0, 0
    R4_DS_LOAD_B128      20, 0, 16
    R4_DS_LOAD_B128      24, 0, B_SUBTILE_BYTES
    R4_DS_LOAD_B128      28, 0, (B_SUBTILE_BYTES + 16)

    R4_S_WAIT_LOADCNT    0                          ; this step's A (issued one step earlier) landed; nothing else in flight
%if %3
    APF_ISSUE_A          (1 - (%2))
%endif
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X64_FP8 64,  APF_R00(%2), 16, 64
%if FP8_MSUB == 2
    G1250_V_WMMA_F32_16X16X64_FP8 80,  APF_R01(%2), 16, 80
%endif

    R4_DS_LOAD_B128      16, 0, 64
    R4_DS_LOAD_B128      20, 0, 80

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X64_FP8 72,  APF_R00(%2), 24, 72
%if FP8_MSUB == 2
    G1250_V_WMMA_F32_16X16X64_FP8 88,  APF_R01(%2), 24, 88
%endif

    R4_DS_LOAD_B128      24, 0, (B_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      28, 0, (B_SUBTILE_BYTES + 80)

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X64_FP8 64,  APF_R10(%2), 16, 64
%if FP8_MSUB == 2
    G1250_V_WMMA_F32_16X16X64_FP8 80,  APF_R11(%2), 16, 80
%endif

    R4_S_WAIT_DSCNT      0
    G1250_V_WMMA_F32_16X16X64_FP8 72,  APF_R10(%2), 24, 72
%if FP8_MSUB == 2
    G1250_V_WMMA_F32_16X16X64_FP8 88,  APF_R11(%2), 24, 88
%endif
%endmacro

; one K step: [issue TDM stage] wait TDM, consume (stage, buf, prefetch)
%macro APF_STEP 5 ; issue_stage (-1 = none), tensorcnt wait, consume stage, buf, prefetch
%if (%1) >= 0
    ISSUE_TDM_STAGE      %1
%endif
    G1250_S_WAIT_TENSORCNT %2
    CONSUME_APF          %3, %4, %5
%endmacro

; stock tails (.k_tail3 / _1 / _0 order) starting at A buffer %1; the last step prefetches nothing
%macro APF_TAILS 1 ; first buf
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ka_t0_b%1
    R4_S_CMP_EQ_U32      23, R_IMM(1)
    R4_S_CBRANCH_SCC1    .ka_t1_b%1
    APF_STEP             2, 2, 0, %1, 1
    APF_STEP             0, 2, 1, (1 - (%1)), 1
    APF_STEP             -1, 1, 2, %1, 1
    APF_STEP             -1, 0, 0, (1 - (%1)), 0
    R4_S_BRANCH          .k_done
.ka_t1_b%1:
    APF_STEP             2, 2, 0, %1, 1
    APF_STEP             -1, 1, 1, (1 - (%1)), 1
    APF_STEP             -1, 0, 2, %1, 0
    R4_S_BRANCH          .k_done
.ka_t0_b%1:
    APF_STEP             -1, 1, 0, %1, 1
    APF_STEP             -1, 0, 1, (1 - (%1)), 0
    R4_S_BRANCH          .k_done
%endmacro
%endif ; FP8_APF

%else ; default M64 build (unchanged)
%ifdef FP8_APF
%error "FP8_APF needs FP8_MSUB"
%endif
%ifdef FP8_EPI
%error "FP8_EPI needs FP8_MSUB"
%endif
%macro PREFETCH_A_KH0 0
    R4_GLOBAL_LOAD_B128  8,  3, 6, 0
    R4_GLOBAL_LOAD_B128  12, 3, 6, 16
    R4_GLOBAL_LOAD_B128  32, 5, 6, 0
    R4_GLOBAL_LOAD_B128  36, 5, 6, 16
    R4_GLOBAL_LOAD_B128  40, 6, 6, 0
    R4_GLOBAL_LOAD_B128  44, 6, 6, 16
    R4_GLOBAL_LOAD_B128  48, 7, 6, 0
    R4_GLOBAL_LOAD_B128  52, 7, 6, 16
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
%endmacro

%macro CONSUME_TDM_STAGE 1 ; stage_idx
    R4_V_ADD_NC_U32_E32  0, (48 + (%1)), 4

    R4_DS_LOAD_B128      16, 0, 0
    R4_DS_LOAD_B128      20, 0, 16
    R4_DS_LOAD_B128      24, 0, B_SUBTILE_BYTES
    R4_DS_LOAD_B128      28, 0, (B_SUBTILE_BYTES + 16)

    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X64_FP8 64,  8,  16, 64
    G1250_V_WMMA_F32_16X16X64_FP8 80,  32, 16, 80
    G1250_V_WMMA_F32_16X16X64_FP8 96,  40, 16, 96
    G1250_V_WMMA_F32_16X16X64_FP8 112, 48, 16, 112

    R4_DS_LOAD_B128      16, 0, 64
    R4_DS_LOAD_B128      20, 0, 80

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X64_FP8 72,  8,  24, 72
    G1250_V_WMMA_F32_16X16X64_FP8 88,  32, 24, 88
    G1250_V_WMMA_F32_16X16X64_FP8 104, 40, 24, 104
    G1250_V_WMMA_F32_16X16X64_FP8 120, 48, 24, 120

    R4_GLOBAL_LOAD_B128  8,  3, 6, 0
    R4_GLOBAL_LOAD_B128  12, 3, 6, 16
    R4_GLOBAL_LOAD_B128  32, 5, 6, 0
    R4_GLOBAL_LOAD_B128  36, 5, 6, 16
    R4_GLOBAL_LOAD_B128  40, 6, 6, 0
    R4_GLOBAL_LOAD_B128  44, 6, 6, 16
    R4_GLOBAL_LOAD_B128  48, 7, 6, 0
    R4_GLOBAL_LOAD_B128  52, 7, 6, 16
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)

    R4_DS_LOAD_B128      24, 0, (B_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      28, 0, (B_SUBTILE_BYTES + 80)

    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X64_FP8 64,  8,  16, 64
    G1250_V_WMMA_F32_16X16X64_FP8 80,  32, 16, 80
    G1250_V_WMMA_F32_16X16X64_FP8 96,  40, 16, 96
    G1250_V_WMMA_F32_16X16X64_FP8 112, 48, 16, 112

    R4_S_WAIT_DSCNT      0
    G1250_V_WMMA_F32_16X16X64_FP8 72,  8,  24, 72
    G1250_V_WMMA_F32_16X16X64_FP8 88,  32, 24, 88
    G1250_V_WMMA_F32_16X16X64_FP8 104, 40, 24, 104
    G1250_V_WMMA_F32_16X16X64_FP8 120, 48, 24, 120
%endmacro

%ifdef FP8_SA_X
; ----------------------------------------------------------------------------------------------------------------------
; FP8_SA = 1 (Agent C, split-A for the drafter FP8 GEMM, M_df 33..256; a separate bin, never the stock m64 bin). Plan +
; rules: itl/SPLITA_DRAFTER_PROPOSAL.md, itl/T0_SA_PLAN.md. S's lever 5 split-A scheme (k_sa_m32.asm) for this 2-wave WG.
; Stock: both waves load the whole 64-row A tile (4 subtiles x 2 K-halves x 2 planes, 16 global_load_b128 per lane per
; K-tile) into v8..15 / v32..55 with wave-independent addresses (v3/v5/v6/v7 + s[6:7]): A is 2x redundant per WG.
; Split-A: wave w async-loads only subtiles 2w, 2w+1 (both K-halves, both planes: 8 global_load_async_to_lds_b128 per
; lane per K-tile, the stock addresses) into an LDS A slot; after a WG barrier every wave ds_loads all 4 subtiles into
; the stock registers in the stock order. Same bytes, same WMMAs, same accumulator chains, same TDM B ring, split-K
; slice, epilogue -> output byte-identical by construction (checked offline by itl/t41_satrace.py, on node by T0-b).
;  - LDS: B rings 0..27647 unchanged; A slots at SA_A_BASE + slot * 9216 (slot = K-tile % 3 = the TDM stage), a row-major
;    mirror of the 64 x 128 B A tile with a 144 B row stride: row r (= 16 sub + lane_row), K byte c at r * 144 + c. A lane's
;    async LDS address and global address then differ by a per-lane constant, so the instruction offset (applied to both;
;    LDS = vLDS + offset, global = s[6:7] + vOff + offset) carries K-half and plane (0 / 16 / 64 / 80), as the stock
;    s[6:7] + imm sequence. s[6:7] advances 128 per K-tile (stock: 64 + 64).
;  - VGPRs (v56..62 were free in the stock K loop, VGPR_COUNT stays 128): v56 + 2 slot + j = async LDS address of own
;    subtile j (slot 0..2, j 0..1); v62 = A read base (SA_A_BASE + lane_row * 144 + 32 lane_half); wave 1 copies v6/v7 into
;    v3/v5 at setup (the epilogue reads none of v3/v5/v6/v7/v56..63).
;  - Split barrier (s_barrier_signal / s_barrier_wait -1), A prefetch distance 2 tiles as B: step t = [TDM issue t+2]
;    wait tensorcnt, s_barrier_wait (phase t), consume t from slot t % 3; if t+1 < n: s_wait_asynccnt 0 (own half of
;    A(t+1); A(t+2) not issued yet -> no in-order assumption), s_barrier_signal (phase t+1); if t+2 < n: async-issue A(t+2)
;    into slot (t+2) % 3. RAW: phase t needs both waves' asynccnt 0 on A(t). WAR: slot (t+2) % 3 last held A(t-1); this
;    wave issues after its wait for phase t, which both waves signal only after consume(t-1) ended with s_wait_dscnt 0.
;  - WGs without the partner wave (wg_n * 64 + 32 >= N: wave 1 exits at .nbase_ok) take the stock loop (.k_legacy),
;    no barrier, no LDS A. Every drafter N is a multiple of 64 (none of these).
;  - 8 x v_nop WMMA guard at .k_done as the other variant builds.
; ----------------------------------------------------------------------------------------------------------------------
%define WMMA_GUARD
%define SA_VLDS(slot, j)    (56 + 2 * (slot) + (j))
%define SA_RD               62
; global_load_async_to_lds_b128 vLDS, vOff, s[sbase:sbase+1] offset (encoding as S's SA_AS_LD_B128 / k_cb_gqa_extend_fp8)
%macro SA_AS_LD_B128 4                              ; vLDS, vOff, sbase, offset
    dd (0xEE188000 | ((%3) & 0x7F))
    dd ((%1) & 0xFF)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro
%macro SA_BAR_SIGNAL 0
    dd 0xBE804EC1                                   ; s_barrier_signal -1
%endmacro
%macro SA_BAR_WAIT 0
    dd 0xBF94FFFF                                   ; s_barrier_wait -1
%endmacro
%macro SA_WAIT_ASYNC0 0
    dd 0xBFCA0000                                   ; s_wait_asynccnt 0
%endmacro

; this wave's A half (own subtiles j = 0 / 1 via v3 / v5) of the next unissued K-tile -> A slot %1; s[6:7] += 128 (s51)
%macro SA_A_ISSUE 1 ; slot
    SA_AS_LD_B128        SA_VLDS(%1, 0), 3, 6, 0
    SA_AS_LD_B128        SA_VLDS(%1, 0), 3, 6, 16
    SA_AS_LD_B128        SA_VLDS(%1, 1), 5, 6, 0
    SA_AS_LD_B128        SA_VLDS(%1, 1), 5, 6, 16
    SA_AS_LD_B128        SA_VLDS(%1, 0), 3, 6, 64
    SA_AS_LD_B128        SA_VLDS(%1, 0), 3, 6, 80
    SA_AS_LD_B128        SA_VLDS(%1, 1), 5, 6, 64
    SA_AS_LD_B128        SA_VLDS(%1, 1), 5, 6, 80
    R4_S_ADD_CO_U32      6,  6, 51
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
%endmacro

; A of subtile %2, K-half %3 from slot %1 into the stock registers %4 (plane 0) / %4 + 4 (plane 1)
%macro SA_A_READ 4 ; slot, subtile, K-half, first VGPR
    R4_DS_LOAD_B128      (%4),       SA_RD, ((%1) * SA_SLOT_BYTES + (%2) * SA_SUB_BYTES + (%3) * 64)
    R4_DS_LOAD_B128      ((%4) + 4), SA_RD, ((%1) * SA_SLOT_BYTES + (%2) * SA_SUB_BYTES + (%3) * 64 + 16)
%endmacro

; CONSUME_TDM_STAGE with A from LDS slot %1 instead of global: the stock registers, WMMAs and WMMA order
%macro CONSUME_SA 1 ; stage_idx == A slot
    R4_V_ADD_NC_U32_E32  0, (48 + (%1)), 4

    SA_A_READ            %1, 0, 0, 8
    SA_A_READ            %1, 1, 0, 32
    SA_A_READ            %1, 2, 0, 40
    SA_A_READ            %1, 3, 0, 48
    R4_DS_LOAD_B128      16, 0, 0
    R4_DS_LOAD_B128      20, 0, 16
    R4_DS_LOAD_B128      24, 0, B_SUBTILE_BYTES
    R4_DS_LOAD_B128      28, 0, (B_SUBTILE_BYTES + 16)

    R4_S_WAIT_DSCNT      2                          ; A KH0 (8) + B n0 KH0 (2) landed (DS returns in order, as stock)
    G1250_V_WMMA_F32_16X16X64_FP8 64,  8,  16, 64
    G1250_V_WMMA_F32_16X16X64_FP8 80,  32, 16, 80
    G1250_V_WMMA_F32_16X16X64_FP8 96,  40, 16, 96
    G1250_V_WMMA_F32_16X16X64_FP8 112, 48, 16, 112

    R4_DS_LOAD_B128      16, 0, 64
    R4_DS_LOAD_B128      20, 0, 80

    R4_S_WAIT_DSCNT      2                          ; B n1 KH0 landed
    G1250_V_WMMA_F32_16X16X64_FP8 72,  8,  24, 72
    G1250_V_WMMA_F32_16X16X64_FP8 88,  32, 24, 88
    G1250_V_WMMA_F32_16X16X64_FP8 104, 40, 24, 104
    G1250_V_WMMA_F32_16X16X64_FP8 120, 48, 24, 120

    SA_A_READ            %1, 0, 1, 8
    SA_A_READ            %1, 1, 1, 32
    SA_A_READ            %1, 2, 1, 40
    SA_A_READ            %1, 3, 1, 48
    R4_DS_LOAD_B128      24, 0, (B_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      28, 0, (B_SUBTILE_BYTES + 80)

    R4_S_WAIT_DSCNT      2                          ; B n0 KH1 + A KH1 (8) landed
    G1250_V_WMMA_F32_16X16X64_FP8 64,  8,  16, 64
    G1250_V_WMMA_F32_16X16X64_FP8 80,  32, 16, 80
    G1250_V_WMMA_F32_16X16X64_FP8 96,  40, 16, 96
    G1250_V_WMMA_F32_16X16X64_FP8 112, 48, 16, 112

    R4_S_WAIT_DSCNT      0                          ; all DS reads of this B stage and A slot done
    G1250_V_WMMA_F32_16X16X64_FP8 72,  8,  24, 72
    G1250_V_WMMA_F32_16X16X64_FP8 88,  32, 24, 88
    G1250_V_WMMA_F32_16X16X64_FP8 104, 40, 24, 104
    G1250_V_WMMA_F32_16X16X64_FP8 120, 48, 24, 120
%endmacro

; one split-A K step: TDM stage to issue (-1 none), tensorcnt, consume stage, signal (0/1), A slot to issue (-1 none)
%macro SA_STEP 5
%if (%5) >= 0 && (%4) == 0
%error "SA_STEP: an A issue goes after this step's signal (its asynccnt 0 then waits for A(t+1) only)"
%endif
%if (%1) >= 0
    ISSUE_TDM_STAGE      %1
%endif
    G1250_S_WAIT_TENSORCNT %2
    SA_BAR_WAIT
    CONSUME_SA           %3
%if (%4)
    SA_WAIT_ASYNC0
    SA_BAR_SIGNAL
%endif
%if (%5) >= 0
    SA_A_ISSUE           %5
%endif
%endmacro
%endif ; FP8_SA_X
%endif ; FP8_MSUB

; epilogue subtile count: the FP8_MSUB live subtiles with FP8_EPI or FP8_APF (see (4), (5)), else all 4 (default and
; stock MSUB bins)
%ifdef FP8_APF
%assign EPI_NSUB FP8_MSUB
%elifdef FP8_EPI
%assign EPI_NSUB FP8_MSUB
%else
%assign EPI_NSUB 4
%endif

GFX1250_KERNEL_DESC 256, 64, LDS_TOTAL_BYTES, VGPR_COUNT, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=C, s[6:7]=A, s[8:9]=B, s10=M, s11=N
    R4_S_LOAD_B64        12, 0, 32                  ; s12=K, s13=split_k
    R4_S_WAIT_KMCNT      0

    ; Compute split_k_shift = log2(split_k) into s26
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
    R4_S_AND_B32         28, 2, 27                  ; s28 = k_slice
    R4_S_LSHR_B32        16, 2, 26                  ; s16 = mn_wg

    ; wg_tiles_m = (M + 63) >> 6 (N-major WG order: all M-tiles for same N-tile hit L2!)
    R4_S_ADD_CO_U32      14, 10, R_IMM(63)
    R4_S_LSHR_B32        14, 14, R_IMM(6)

    ; Decompose mn_wg (s16) -> (wg_n = s15, tile_m = s16)
    R4_S_MOV_B32         15, R_IMM(0)
.div_lp:
    R4_S_CMP_LT_U32      16, 14
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      16, 16, 14
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_LSHL_B32        17, 16, R_IMM(6)           ; s17 = m_base = tile_m * 64
    R4_S_LSHL_B32        20, 15, R_IMM(N_TILE_SHIFT) ; s20 = wg_n_base = wg_n * 64

    R4_S_CMP_LT_U32      17, 10
    R4_S_CBRANCH_SCC1    .m_ok
    R4_S_ENDPGM
.m_ok:

    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 29, 3                    ; s29 = wave_id (0..3)
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row (0..15)
    R4_V_AND_B32_E32     2, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half (0..1)

    ; n_base = wg_n * 128 + wave_id * 32
    R4_S_LSHL_B32        18, 29, R_IMM(WAVE_ROW_SHIFT)
    R4_S_ADD_CO_U32      18, 20, 18
    R4_S_CMP_LT_U32      18, 11
    R4_S_CBRANCH_SCC1    .nbase_ok
    R4_S_ENDPGM
.nbase_ok:

    ; rem_n = min(32, N - n_base) -> s30
    R4_S_SUB_CO_U32      30, 11, 18
    R4_S_CMP_LT_U32      30, R_IMM(ROWS_PER_WAVE)
    R4_S_CBRANCH_SCC1    .remn_ok
    R4_S_MOV_B32         30, R_IMM(ROWS_PER_WAVE)
.remn_ok:

    ; Advance C_out to slice k_slice
    R4_S_MUL_I32         20, 10, 11
    R4_S_LSHL_B32        20, 20, R_IMM(2)
    R4_S_MUL_I32         20, 20, 28
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_MOV_B32         19, 12                     ; s19 = K (FP8 row bytes)
    R4_S_LSHR_B32        23, 12, R_IMM(7)
    R4_S_LSHR_B32        23, 23, 26                 ; s23 = n_ktiles (K_TILE = 128)
    R4_S_MUL_I32         24, 28, 23
    R4_S_LSHL_B32        24, 24, R_IMM(7)           ; s24 = k_start_bytes

    ; Advance A and B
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

    ; 3-Stage LDS Base Addresses
    R4_S_MOV_B32_LIT     51, WAVE_LDS_BYTES
    R4_S_MUL_I32         48, 29, 51
    R4_S_MOV_B32_LIT     51, B_STAGE_BYTES
    R4_S_ADD_CO_U32      49, 48, 51
    R4_S_ADD_CO_U32      50, 49, 51

    ; Build 2D TDM Descriptor for B_fp8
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

    ; Per-lane A gmem offsets for m0 (v3), m1 (v5), m2 (v6), m3 (v7)
    R4_S_SUB_CO_U32      51, 10, 17
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_V_LSHLREV_B32_E32 8, R_IMM(5), 2             ; v8 = lane_half * 32

    R4_V_MOV_B32_E32     9, 51
    R4_V_CMP_LT_U32_E32  51, 1
    R4_V_CNDMASK_B32_E32 9, R_VSRC(1), 9
    R4_V_MUL_LO_U32      3, R_VSRC(9), 19
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 8

    R4_V_ADD_NC_U32_E32  5, R_IMM(16), 1
    R4_V_MOV_B32_E32     9, 51
    R4_V_CMP_LT_U32_E32  51, 5
    R4_V_CNDMASK_B32_E32 9, R_VSRC(5), 9
    R4_V_MUL_LO_U32      5, R_VSRC(9), 19
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 8

    R4_V_ADD_NC_U32_E32  6, R_IMM(32), 1
    R4_V_MOV_B32_E32     9, 51
    R4_V_CMP_LT_U32_E32  51, 6
    R4_V_CNDMASK_B32_E32 9, R_VSRC(6), 9
    R4_V_MUL_LO_U32      6, R_VSRC(9), 19
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 8

    R4_V_ADD_NC_U32_E32  7, R_IMM(48), 1
    R4_V_MOV_B32_E32     9, 51
    R4_V_CMP_LT_U32_E32  51, 7
    R4_V_CNDMASK_B32_E32 9, R_VSRC(7), 9
    R4_V_MUL_LO_U32      7, R_VSRC(9), 19
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 8

    ; B LDS offset -> v4
    R4_S_MOV_B32_LIT     51, B_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      4, R_VSRC(1), 51
    R4_V_ADD_NC_U32_E32  4, R_VSRC(4), 8
    R4_S_MOV_B32_LIT     51, 128

%ifdef FP8_APF
    ; Zero 32 F32 accumulators v[64..95]; v[96..127] (dead subtiles 2/3) are A buffer 1 (see (4))
    %assign _r 64
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; ========================================================================
    ; 3-Stage TDM K-Loop, A pipelined one step ahead in 2 buffers (see (4))
    ; ========================================================================
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_done

    R4_S_CMP_EQ_U32      23, R_IMM(1)
    R4_S_CBRANCH_SCC0    .ka_multi
    ISSUE_TDM_STAGE      0
    APF_ISSUE_A          0
    APF_STEP             -1, 0, 0, 0, 0
    R4_S_BRANCH          .k_done

.ka_multi:
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    APF_ISSUE_A          0
    R4_S_SUB_CO_U32      23, 23, R_IMM(2)           ; s23 = steps beyond the first 2 (= further TDM issues)

.ka_lp6:                                            ; 6 steps: TDM stages 0,1,2,0,1,2 x A buffers 0,1,0,1,0,1
    R4_S_CMP_GE_U32      23, R_IMM(6)
    R4_S_CBRANCH_SCC0    .ka_rem
    APF_STEP             2, 2, 0, 0, 1
    APF_STEP             0, 2, 1, 1, 1
    APF_STEP             1, 2, 2, 0, 1
    APF_STEP             2, 2, 0, 1, 1
    APF_STEP             0, 2, 1, 0, 1
    APF_STEP             1, 2, 2, 1, 1
    R4_S_SUB_CO_U32      23, 23, R_IMM(6)
    R4_S_BRANCH          .ka_lp6

.ka_rem:                                            ; s23 in 0..5; next step: TDM stage 0, A buffer 0
    R4_S_CMP_LT_U32      23, R_IMM(3)
    R4_S_CBRANCH_SCC1    .ka_tails_b0
    APF_STEP             2, 2, 0, 0, 1
    APF_STEP             0, 2, 1, 1, 1
    APF_STEP             1, 2, 2, 0, 1
    R4_S_SUB_CO_U32      23, 23, R_IMM(3)           ; s23 in 0..2; next step: TDM stage 0, A buffer 1
    APF_TAILS            1
.ka_tails_b0:
    APF_TAILS            0
%else
    ; Zero 64 F32 accumulators: v[64..127]
    %assign _r 64
    %rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; ========================================================================
    ; 3-Stage TDM K-Loop
    ; ========================================================================
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_done
%ifdef FP8_SA_X
    ; ---- split-A K loop (see FP8_SA above); WGs without the partner wave take the stock loop ----
    R4_S_OR_B32          22, 18, R_IMM(32)          ; s22 = wg_n * 64 + 32 on both waves (s18 = wg_n * 64 + 32 * wave_id)
    R4_S_CMP_LT_U32      22, 11
    R4_S_CBRANCH_SCC0    .k_legacy                  ; wave 1 absent (exited at .nbase_ok): no barrier, no LDS A
    R4_S_MOV_B32_LIT     22, SA_A_ROW
    R4_V_MUL_LO_U32      62, R_VSRC(1), 22          ; lane_row * 144
    R4_V_LSHLREV_B32_E32 63, R_IMM(5), 2            ; 32 * lane_half
    R4_V_ADD_NC_U32_E32  62, R_VSRC(62), 63
    R4_S_MOV_B32_LIT     22, SA_A_BASE
    R4_V_ADD_NC_U32_E32  62, 22, 62                 ; v62 = A read base
    R4_S_MOV_B32_LIT     21, (2 * SA_SUB_BYTES)
    R4_S_MUL_I32         22, 29, 21                 ; own subtiles start at row 32 * wave_id
    R4_V_ADD_NC_U32_E32  SA_VLDS(0, 0), 22, 62
    R4_S_MOV_B32_LIT     21, SA_SUB_BYTES
    R4_V_ADD_NC_U32_E32  SA_VLDS(0, 1), 21, SA_VLDS(0, 0)
    R4_S_MOV_B32_LIT     21, SA_SLOT_BYTES
    R4_V_ADD_NC_U32_E32  SA_VLDS(1, 0), 21, SA_VLDS(0, 0)
    R4_V_ADD_NC_U32_E32  SA_VLDS(1, 1), 21, SA_VLDS(0, 1)
    R4_V_ADD_NC_U32_E32  SA_VLDS(2, 0), 21, SA_VLDS(1, 0)
    R4_V_ADD_NC_U32_E32  SA_VLDS(2, 1), 21, SA_VLDS(1, 1)
    R4_S_CMP_EQ_U32      29, R_IMM(0)               ; own A global offsets: wave 0 = subtiles 0/1 (v3/v5 as is),
    R4_S_CBRANCH_SCC1    .sa_w0                     ; wave 1 = subtiles 2/3 (v6/v7 -> v3/v5)
    R4_V_MOV_B32_E32     3, R_VSRC(6)
    R4_V_MOV_B32_E32     5, R_VSRC(7)
.sa_w0:

    R4_S_CMP_EQ_U32      23, R_IMM(1)
    R4_S_CBRANCH_SCC0    .sa_multi
    SA_A_ISSUE           0
    ISSUE_TDM_STAGE      0
    SA_WAIT_ASYNC0
    SA_BAR_SIGNAL                                   ; phase 0
    SA_STEP              -1, 0, 0, 0, -1
    R4_S_BRANCH          .k_done

.sa_multi:
    SA_A_ISSUE           0
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    SA_WAIT_ASYNC0
    SA_BAR_SIGNAL                                   ; phase 0
    SA_A_ISSUE           1                          ; after the signal: step 0's asynccnt 0 covers A(1) only
    R4_S_SUB_CO_U32      23, 23, R_IMM(2)

.sa_lp3:
    R4_S_CMP_GE_U32      23, R_IMM(3)
    R4_S_CBRANCH_SCC0    .sa_tail3
    SA_STEP              2, 2, 0, 1, 2
    SA_STEP              0, 2, 1, 1, 0
    SA_STEP              1, 2, 2, 1, 1
    R4_S_SUB_CO_U32      23, 23, R_IMM(3)
    R4_S_BRANCH          .sa_lp3

.sa_tail3:
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sa_tail3_0
    R4_S_CMP_EQ_U32      23, R_IMM(1)
    R4_S_CBRANCH_SCC1    .sa_tail3_1
    SA_STEP              2, 2, 0, 1, 2
    SA_STEP              0, 2, 1, 1, 0
    SA_STEP              -1, 1, 2, 1, -1
    SA_STEP              -1, 0, 0, 0, -1
    R4_S_BRANCH          .k_done

.sa_tail3_1:
    SA_STEP              2, 2, 0, 1, 2
    SA_STEP              -1, 1, 1, 1, -1
    SA_STEP              -1, 0, 2, 0, -1
    R4_S_BRANCH          .k_done

.sa_tail3_0:
    SA_STEP              -1, 1, 0, 1, -1
    SA_STEP              -1, 0, 1, 0, -1
    R4_S_BRANCH          .k_done

.k_legacy:
%endif ; FP8_SA_X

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
%endif ; FP8_APF

.k_done:
%ifdef WMMA_GUARD
    ; (3) WMMA co-execution guard before the epilogue's first VALUs (they overwrite A v10/v11/v14 and B v16/v17)
    %rep 8
    dd 0x7E000000                                   ; v_nop
    %endrep
%endif
    ; ========================================================================
    ; Store Epilogue: multiply by scale_B[col] (and optional scale_A[row]) -> F32 or BF16
    ; ========================================================================
    R4_S_LOAD_B32        55, 0, 40                  ; s55 = flags (bit 0 = out_bf16 when sk==1)
    R4_S_LOAD_B128       56, 0, 48                  ; s[56:57]=scale_B, s[58:59]=scale_A
    R4_S_WAIT_KMCNT      0

    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2            ; v10 = 8 * lane_half
    R4_V_ADD_NC_U32_E32  10, 17, 10                 ; v10 = row0_m0 = m_base + 8 * lane_half
    R4_S_LSHL_B32        36, 11, R_IMM(2)           ; s36 = N * 4
    R4_S_OR_B32          54, 58, 59                 ; s54 != 0 -> has scale_A

    ; Preload scale_B[sub0] -> v16, scale_B[sub1] -> v17
    R4_V_ADD_NC_U32_E32  11, 18, 1                  ; col_sub0
    R4_V_MOV_B32_LIT     16, 0x3F800000
    R4_V_CMP_GT_U32_E32  11, 11
    R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_sb0
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 11
    R4_GLOBAL_LOAD_B32   16, 14, 56, 0
.sk_sb0:
    R4_S_MOV_B32         S_EXEC_LO, 37

    R4_V_ADD_NC_U32_E32  11, R_IMM(16), 11          ; col_sub1
    R4_V_MOV_B32_LIT     17, 0x3F800000
    R4_V_CMP_GT_U32_E32  11, 11
    R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_sb1
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 11
    R4_GLOBAL_LOAD_B32   17, 14, 56, 0
.sk_sb1:
    R4_S_MOV_B32         S_EXEC_LO, 37
    R4_S_WAIT_LOADCNT    0

    ; Fast path when scale_A == NULL (LM head argmax is scale-invariant per row!)
    R4_S_CMP_EQ_U32      54, R_IMM(0)
    R4_S_CBRANCH_SCC0    .epilogue_with_sa

    %assign _m 0
    %rep EPI_NSUB
        %assign _acc_base (64 + _m * 16)
        %assign _s 0
        %rep 2
            %if _s == 0
                R4_V_ADD_NC_U32_E32 11, 18, 1
            %else
                R4_V_ADD_NC_U32_E32 11, R_IMM(16), 11
            %endif
            %if _m == 0
                R4_V_MOV_B32_E32     12, R_VSRC(10)
            %else
                R4_V_ADD_NC_U32_E32  12, R_IMM(_m * 16), 10
            %endif
            R4_V_MUL_LO_U32      13, R_VSRC(12), 11
            R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 11
            R4_V_LSHLREV_B32_E32 13, R_IMM(2), 13

            R4_V_CMP_GT_U32_E32  11, 11
            R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_nosa_%[_m]_%[_s]

            %assign _i 0
            %rep 8
                R4_V_CMP_GT_U32_E32  10, 12
                R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
                R4_S_CBRANCH_EXECZ   .skip_st_%[_m]_%[_s]_%[_i]
                R4_V_MUL_F32_E32     (_acc_base + 8 * _s + _i), R_VSRC(_acc_base + 8 * _s + _i), (16 + _s)
                R4_GLOBAL_STORE_B32  13, (_acc_base + 8 * _s + _i), 4, 0
.skip_st_%[_m]_%[_s]_%[_i]:
                R4_S_MOV_B32         S_EXEC_LO, 38
                R4_V_ADD_NC_U32_E32  12, R_IMM(1), 12
                R4_V_ADD_NC_U32_E32  13, 36, 13
                %assign _i _i + 1
            %endrep
.skip_nosa_%[_m]_%[_s]:
            R4_S_MOV_B32         S_EXEC_LO, 37
            %assign _s _s + 1
        %endrep
        %assign _m _m + 1
    %endrep
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.epilogue_with_sa:
    R4_S_CMP_EQ_U32      13, R_IMM(1)
    R4_S_CBRANCH_SCC0    .epilogue_with_sa_f32
    R4_S_AND_B32         55, 55, R_IMM(1)
    R4_S_CMP_EQ_U32      55, R_IMM(1)
    R4_S_CBRANCH_SCC1    .epilogue_with_sa_bf16

.epilogue_with_sa_f32:
    %assign _m 0
    %rep EPI_NSUB
        %assign _acc_base (64 + _m * 16)
        ; Load scale_A[row0 + _m*16 + 0..7] -> v[24..31]
        %if _m == 0
            R4_V_MOV_B32_E32     12, R_VSRC(10)
        %else
            R4_V_ADD_NC_U32_E32  12, R_IMM(_m * 16), 10
        %endif
        %assign _i 0
        %rep 8
            R4_V_MOV_B32_LIT     (24 + _i), 0x3F800000
            R4_V_CMP_GT_U32_E32  10, 12
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .sk_sa_%[_m]_%[_i]
            R4_V_LSHLREV_B32_E32 14, R_IMM(2), 12
            R4_GLOBAL_LOAD_B32   (24 + _i), 14, 58, 0
.sk_sa_%[_m]_%[_i]:
            R4_S_MOV_B32         S_EXEC_LO, 38
            R4_V_ADD_NC_U32_E32  12, R_IMM(1), 12
            %assign _i _i + 1
        %endrep
        R4_S_WAIT_LOADCNT    0

        %assign _s 0
        %rep 2
            %if _s == 0
                R4_V_ADD_NC_U32_E32 11, 18, 1
            %else
                R4_V_ADD_NC_U32_E32 11, R_IMM(16), 11
            %endif
            %if _m == 0
                R4_V_MOV_B32_E32     12, R_VSRC(10)
            %else
                R4_V_ADD_NC_U32_E32  12, R_IMM(_m * 16), 10
            %endif
            R4_V_MUL_LO_U32      13, R_VSRC(12), 11
            R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 11
            R4_V_LSHLREV_B32_E32 13, R_IMM(2), 13

            R4_V_CMP_GT_U32_E32  11, 11
            R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_sa_%[_m]_%[_s]

            %assign _i 0
            %rep 8
                R4_V_CMP_GT_U32_E32  10, 12
                R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
                R4_S_CBRANCH_EXECZ   .skip_stsa_%[_m]_%[_s]_%[_i]
                R4_V_MUL_F32_E32     14, R_VSRC(16 + _s), (24 + _i)
                R4_V_MUL_F32_E32     (_acc_base + 8 * _s + _i), R_VSRC(_acc_base + 8 * _s + _i), 14
                R4_GLOBAL_STORE_B32  13, (_acc_base + 8 * _s + _i), 4, 0
.skip_stsa_%[_m]_%[_s]_%[_i]:
                R4_S_MOV_B32         S_EXEC_LO, 38
                R4_V_ADD_NC_U32_E32  12, R_IMM(1), 12
                R4_V_ADD_NC_U32_E32  13, 36, 13
                %assign _i _i + 1
            %endrep
.skip_sa_%[_m]_%[_s]:
            R4_S_MOV_B32         S_EXEC_LO, 37
            %assign _s _s + 1
        %endrep
        %assign _m _m + 1
    %endrep
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.epilogue_with_sa_bf16:
    R4_S_LSHL_B32        36, 11, R_IMM(1)           ; s36 = N * 2
    R4_S_MOV_B32_LIT     39, 0x00007FFF
    %assign _m 0
    %rep EPI_NSUB
        %assign _acc_base (64 + _m * 16)
        %if _m == 0
            R4_V_MOV_B32_E32     12, R_VSRC(10)
        %else
            R4_V_ADD_NC_U32_E32  12, R_IMM(_m * 16), 10
        %endif
        %assign _i 0
        %rep 8
            R4_V_MOV_B32_LIT     (24 + _i), 0x3F800000
            R4_V_CMP_GT_U32_E32  10, 12
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .sk_sab_%[_m]_%[_i]
            R4_V_LSHLREV_B32_E32 14, R_IMM(2), 12
            R4_GLOBAL_LOAD_B32   (24 + _i), 14, 58, 0
.sk_sab_%[_m]_%[_i]:
            R4_S_MOV_B32         S_EXEC_LO, 38
            R4_V_ADD_NC_U32_E32  12, R_IMM(1), 12
            %assign _i _i + 1
        %endrep
        R4_S_WAIT_LOADCNT    0

        %assign _s 0
        %rep 2
            %if _s == 0
                R4_V_ADD_NC_U32_E32 11, 18, 1
            %else
                R4_V_ADD_NC_U32_E32 11, R_IMM(16), 11
            %endif
            %if _m == 0
                R4_V_MOV_B32_E32     12, R_VSRC(10)
            %else
                R4_V_ADD_NC_U32_E32  12, R_IMM(_m * 16), 10
            %endif
            R4_V_MUL_LO_U32      13, R_VSRC(12), 11
            R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 11
            R4_V_LSHLREV_B32_E32 13, R_IMM(1), 13

            R4_V_CMP_GT_U32_E32  11, 11
            R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_sab_%[_m]_%[_s]

            %assign _i 0
            %rep 8
                R4_V_CMP_GT_U32_E32  10, 12
                R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
                R4_S_CBRANCH_EXECZ   .skip_stsab_%[_m]_%[_s]_%[_i]
                R4_V_MUL_F32_E32     14, R_VSRC(16 + _s), (24 + _i)
                R4_V_MUL_F32_E32     15, R_VSRC(_acc_base + 8 * _s + _i), 14
                R4_V_LSHRREV_B32_E32 14, R_IMM(16), 15
                R4_V_AND_B32_E32     14, R_IMM(1), 14
                R4_V_ADD_NC_U32_E32  15, 39, 15
                R4_V_ADD_NC_U32_E32  15, R_VSRC(14), 15
                R4_V_LSHRREV_B32_E32 15, R_IMM(16), 15
                G1250_GLOBAL_STORE_B16 13, 15, 4, 0
.skip_stsab_%[_m]_%[_s]_%[_i]:
                R4_S_MOV_B32         S_EXEC_LO, 38
                R4_V_ADD_NC_U32_E32  12, R_IMM(1), 12
                R4_V_ADD_NC_U32_E32  13, 36, 13
                %assign _i _i + 1
            %endrep
.skip_sab_%[_m]_%[_s]:
            R4_S_MOV_B32         S_EXEC_LO, 37
            %assign _s _s + 1
        %endrep
        %assign _m _m + 1
    %endrep
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
