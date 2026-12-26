; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_gemm_bf16_n128_sa_tdm.asm
;   GFX1250 TDM Async DMA Wide-Tile (M_TILE=16, N_TILE=128, K_TILE=64 BF16) Split-K
;   BF16 Dense WMMA Kernel (4-Wave/WG, 3-Stage TDM B ring, split-A LDS ring)
;
; CB-only split-A copy of kernels/k_gemm_bf16_wmma_n128_tdm.asm (the production n128, which muse_main c=1 and
; dflash2_runner also load and which stays untouched). 
;
; Split-A (same scheme as k_cb_gemm_bf16_m32_n128_tdm.asm, 1abebe9; full-N WGs only):
;   Before: every wave loaded the WG's whole A tile (16 rows x 64 K bf16 = 2 KiB/tile) straight into its WMMA A
;   registers (kh0 -> v[8:15], kh1 -> v[48:55]), 4x redundant per WG. Now wave w async-loads one 512 B piece of the
;   tile: chunk c = w >> 1 (= kh) and plane p = w & 1 (bytes 0-15 / 16-31 of a lane's 32 B), the same per-lane bytes
;   the old loop loaded into v[8+4p : 11+4p] (c = 0) or v[48+4p : 51+4p] (c = 1). After a WG barrier every wave
;   ds_loads all 4 pieces into the SAME registers. Same bytes, same WMMAs (32,8,16) (40,8,24) (32,48,16) (40,48,24)
;   in the same order on the same accumulators -> partials are byte-identical to the production n128.
;   - A slots: 3 x 2 KiB after the B ring (LDS 55296 + 6144 = 61440; still 5 WGs/CU); slot = tile % 3 = the B stage.
;     Within a slot: piece (c, p) at c * 1024 + p * 512 = w * 512, lane l at + l * 16.
;     The descriptor carries 61440; kfd_mgpu_enqueue uses max(lds_bytes arg, descriptor).
;   - global_load_async_to_lds_b128 vLDS, vOff, s[6:7] (LDS = vLDS + imm, global = s[6:7] + vOff + imm), imm 0.
;   - Split barrier, prefetch distance 2 tiles (B) / A one tile ahead of its barrier (SA_STEP, as in m32 sA):
;       tile t: [TDM issue t+2] wait tensorcnt, s_barrier_wait (phase t), consume t from LDS,
;               if t+1 < n: s_wait_asynccnt 0 (own piece of A(t+1) landed; A(t+2) not yet issued),
;               s_barrier_signal (phase t+1); if t+2 < n: async-issue A(t+2) into slot (t+2) % 3.
;     WAR: slot (t+2) % 3 last held tile t-1; the issue follows this wave's wait for phase t, which every wave signals
;     only after its consume(t-1) ended with s_wait_dscnt 0.
;   - Partial-N WGs (wg_n * 128 + 128 > N; some waves exit early, so no barrier/shared A) keep the production
;     barrier-free loop verbatim. Engine decode shapes (N 2304, 8192, 768, 1024) have none.
;   - 8 x v_nop at .k_done (gfx1250 WMMA co-execution guard, as a5d25c4 / m32 sA): timing-only.
;   - VGPRs stay 64: v56..v58 async LDS address per slot, v59 this wave's A gmem offset, v60 A read base.
;
; Kernarg (48B, identical to the production n128):
;   +0x00: u64 C_out    (f32[split_k, M, N] partials; or f32[M, N] when split_k=1)
;   +0x08: u64 A_bf16   (bf16[M, K])
;   +0x10: u64 B_bf16   (bf16[N, K])
;   +0x18: u32 M        (1..inf)
;   +0x1C: u32 N        (1..inf)
;   +0x20: u32 K        (multiple of 64 * split_k)
;   +0x24: u32 split_k  (power of 2: 1, 2, 4, 8, 16, ...)
; Launch:
;   block_x   = 128 (4 Wave32s/WG)
;   grid_x    = ((M + 15) / 16) * ((N + 127) / 128) * split_k * 128
;   lds_bytes = 61440 (60 KiB, from the descriptor), vgprs = 64
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifndef TDM_FLAGS
%define TDM_FLAGS       TDM_FLAG_TH_NT
%endif

%define WAVES_PER_WG    4
%define SUBTILES        2               ; 32 cols/wave (2x 16x16 N-subtiles)
%define ROWS_PER_WAVE   32
%define WAVE_ROW_SHIFT  5
%define N_TILE          128
%define N_TILE_SHIFT    7
%define VGPR_COUNT      64

%define B_LDS_ROW_STRIDE    144
%define B_SUBTILE_BYTES     (16 * B_LDS_ROW_STRIDE)             ; 2304 B
%define B_STAGE_BYTES       (ROWS_PER_WAVE * B_LDS_ROW_STRIDE)  ; 4608 B
%define WAVE_LDS_BYTES      (3 * B_STAGE_BYTES)                 ; 13824 B
%define LDS_TOTAL_BYTES     (WAVES_PER_WG * WAVE_LDS_BYTES)     ; 55296 B
%define TDM_B_D1_DW0        0x07100000
%define SA_A_BASE           LDS_TOTAL_BYTES                     ; A slots after the B ring
%define SA_SLOT_BYTES       2048                                ; 16 rows x 128 B
%define SA_LDS_BYTES        (SA_A_BASE + 3 * SA_SLOT_BYTES)     ; 61440 B
%if SA_LDS_BYTES != 61440
%error "SA_LDS_BYTES"
%endif

; ============================================================================
; Production n128 macros (verbatim; used by the partial-N legacy loop)
; ============================================================================
%macro ISSUE_TDM_STAGE 1 ; stage_idx
    R4_S_MOV_B32         33, (48 + (%1))            ; D0_B[1] = stage_base[stage]
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS      ; B (rem_n x 128 B -> LDS)
    R4_S_ADD_CO_U32      34, 34, 51                 ; B_ptr_lo += 128
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
%endmacro

%macro PREFETCH_A_KH0 0
    R4_GLOBAL_LOAD_B128  8,  3, 6, 0
    R4_GLOBAL_LOAD_B128  12, 3, 6, 16
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
%endmacro

%macro CONSUME_TDM_STAGE 1 ; stage_idx
    R4_V_ADD_NC_U32_E32  6, (48 + (%1)), 4          ; v6 = stage_base + v_B_lds_base

    R4_DS_LOAD_B128      16, 6, 0
    R4_DS_LOAD_B128      20, 6, 16

    R4_GLOBAL_LOAD_B128  48, 3, 6, 0
    R4_GLOBAL_LOAD_B128  52, 3, 6, 16
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)

    R4_DS_LOAD_B128      24, 6, B_SUBTILE_BYTES
    R4_DS_LOAD_B128      28, 6, (B_SUBTILE_BYTES + 16)

    R4_S_WAIT_LOADCNT    2
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 32, 8, 16, 32

    R4_DS_LOAD_B128      16, 6, 64
    R4_DS_LOAD_B128      20, 6, 80

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 40, 8, 24, 40

    R4_DS_LOAD_B128      24, 6, (B_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      28, 6, (B_SUBTILE_BYTES + 80)

    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 32, 48, 16, 32

    R4_S_WAIT_DSCNT      0
    G1250_V_WMMA_F32_16X16X32_BF16 40, 48, 24, 40
%endmacro

; ---------------------------------------------------------------------------------------------- sA macros
; global_load_async_to_lds_b128 vLDS, vOff, s[sbase:sbase+1] offset (encoding as in k_cb_gemm_bf16_m32_n128_tdm.asm)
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

; This wave's A piece of the next unissued tile -> A slot %1; s[6:7] += 128 (s51 == 128 from the setup on)
%macro SA_A_ISSUE 1 ; slot
    SA_AS_LD_B128        (56 + (%1)), 59, 6, 0
    R4_S_ADD_CO_U32      6,  6, 51
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
%endmacro

; CONSUME_TDM_STAGE with A from LDS slot %1 instead of global: identical registers, WMMAs and WMMA order.
; A kh1 has its own registers (v[48:55]), so it is read up front with kh0; DS returns in order.
%macro CONSUME_SA 1 ; stage_idx == A slot
    R4_V_ADD_NC_U32_E32  6, (48 + (%1)), 4          ; v6 = stage_base + v_B_lds_base

    ; A kh0 (pieces 0, 1) -> v[8..15]
    R4_DS_LOAD_B128      8,  60, ((%1) * SA_SLOT_BYTES + 0)
    R4_DS_LOAD_B128      12, 60, ((%1) * SA_SLOT_BYTES + 512)
    ; B[sub=0, kh=0] -> v[16..23]
    R4_DS_LOAD_B128      16, 6, 0
    R4_DS_LOAD_B128      20, 6, 16
    ; B[sub=1, kh=0] -> v[24..31]
    R4_DS_LOAD_B128      24, 6, B_SUBTILE_BYTES
    R4_DS_LOAD_B128      28, 6, (B_SUBTILE_BYTES + 16)
    ; A kh1 (pieces 2, 3) -> v[48..55]
    R4_DS_LOAD_B128      48, 60, ((%1) * SA_SLOT_BYTES + 1024)
    R4_DS_LOAD_B128      52, 60, ((%1) * SA_SLOT_BYTES + 1536)

    ; A kh0 + B[sub=0, kh=0] landed (4 newer loads pending)
    R4_S_WAIT_DSCNT      4
    G1250_V_WMMA_F32_16X16X32_BF16 32, 8, 16, 32

    ; B[sub=0, kh=1] -> v[16..23]
    R4_DS_LOAD_B128      16, 6, 64
    R4_DS_LOAD_B128      20, 6, 80

    ; B[sub=1, kh=0] landed (A kh1 + B[sub=0, kh=1] = 4 newer loads pending)
    R4_S_WAIT_DSCNT      4
    G1250_V_WMMA_F32_16X16X32_BF16 40, 8, 24, 40

    ; B[sub=1, kh=1] -> v[24..31]
    R4_DS_LOAD_B128      24, 6, (B_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      28, 6, (B_SUBTILE_BYTES + 80)

    ; A kh1 + B[sub=0, kh=1] landed (2 newer loads of B[sub=1, kh=1] pending)
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 32, 48, 16, 32

    ; 0 DS loads left -> B stage and A slot free for this wave
    R4_S_WAIT_DSCNT      0
    G1250_V_WMMA_F32_16X16X32_BF16 40, 48, 24, 40
%endmacro

; One sA tile step: tdm_stage (-1 none), tensorcnt, consume stage, signal (0/1), A slot to issue after the signal (-1 none)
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

; ============================================================================
; Kernel Descriptor & Entry
; ============================================================================
GFX1250_KERNEL_DESC 256, 48, SA_LDS_BYTES, VGPR_COUNT, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (workgroup id)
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
    R4_S_AND_B32         28, 2, 27                  ; s28 = k_slice = tgid & (split_k - 1)
    R4_S_LSHR_B32        16, 2, 26                  ; s16 = mn_wg = tgid >> split_k_shift

    ; wg_tiles_n = (N + 127) >> 7
    R4_S_MOV_B32_LIT     14, (N_TILE - 1)
    R4_S_ADD_CO_U32      14, 11, 14
    R4_S_LSHR_B32        14, 14, R_IMM(N_TILE_SHIFT)

    ; Decompose mn_wg -> (tile_m = s15, wg_n = s16)
    R4_S_MOV_B32         15, R_IMM(0)
.div_lp:
    R4_S_CMP_LT_U32      16, 14
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      16, 16, 14
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_LSHL_B32        17, 15, R_IMM(4)           ; s17 = m_base = tile_m * 16
    R4_S_LSHL_B32        20, 16, R_IMM(N_TILE_SHIFT) ; s20 = wg_n_base = wg_n * 128
    R4_S_MOV_B32_LIT     21, N_TILE
    R4_S_ADD_CO_U32      21, 20, 21                 ; sA: s21 = wg_n_base + 128 (N < s21 -> partial-N WG, legacy loop)

    R4_S_CMP_LT_U32      17, 10
    R4_S_CBRANCH_SCC1    .m_ok
    R4_S_ENDPGM
.m_ok:

    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0             ; v3 = wave_id (0..3)
    R4_V_READFIRSTLANE_B32 29, 3                    ; s29 = wave_id (0..3, uniform per wave)
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row  = tid & 15 (0..15)
    R4_V_AND_B32_E32     2, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half (0..1)

    ; n_base = wg_n * 128 + wave_id * 32; OOB waves exit (partial-N WGs only -> legacy loop, no barriers)
    R4_S_LSHL_B32        18, 29, R_IMM(WAVE_ROW_SHIFT)
    R4_S_ADD_CO_U32      18, 20, 18
    R4_S_CMP_LT_U32      18, 11
    R4_S_CBRANCH_SCC1    .nbase_ok
    R4_S_ENDPGM
.nbase_ok:

    ; rem_n = min(32, N - n_base) in s30
    R4_S_SUB_CO_U32      30, 11, 18
    R4_S_CMP_LT_U32      30, R_IMM(ROWS_PER_WAVE)
    R4_S_CBRANCH_SCC1    .remn_ok
    R4_S_MOV_B32         30, R_IMM(ROWS_PER_WAVE)
.remn_ok:

    ; Advance C_out (partials) pointer to slice k_slice: C_out += k_slice * M * N * 4
    R4_S_MUL_I32         20, 10, 11
    R4_S_LSHL_B32        20, 20, R_IMM(2)
    R4_S_MUL_I32         20, 20, 28
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_LSHL_B32        19, 12, R_IMM(1)           ; s19 = d_row_bytes = K * 2
    R4_S_LSHR_B32        23, 12, R_IMM(6)
    R4_S_LSHR_B32        23, 23, 26                 ; s23 = n_ktiles per slice
    R4_S_MUL_I32         24, 28, 23
    R4_S_LSHL_B32        24, 24, R_IMM(7)           ; s24 = k_start_bytes

    ; Advance A base pointer to (m_base, k_start)
    R4_S_MUL_I32         20, 17, 19
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 24
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Advance B base pointer to (n_base, k_start)
    R4_S_MUL_I32         20, 18, 19
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 24
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Per-Wave 3-Stage LDS Base Addresses: s[48:50] = stage_base[0..2]
    R4_S_MOV_B32_LIT     51, WAVE_LDS_BYTES
    R4_S_MUL_I32         48, 29, 51
    R4_S_MOV_B32_LIT     51, B_STAGE_BYTES
    R4_S_ADD_CO_U32      49, 48, 51
    R4_S_ADD_CO_U32      50, 49, 51

    ; Build GFX1250 2D TDM Descriptor for B_bf16: D0_B = s[32:35], D1_B = s[40:47]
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

    ; Per-lane A gmem offset (clamped row) and B LDS offset
    R4_S_SUB_CO_U32      51, 10, 17
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)           ; s51 = M - m_base - 1
    R4_V_MOV_B32_E32     5, 51
    R4_V_CMP_LT_U32_E32  51, 1                      ; vcc = (M - m_base - 1 < lane_row)
    R4_V_CNDMASK_B32_E32 5, R_VSRC(1), 5            ; v5 = clamped m_local

    R4_V_LSHLREV_B32_E32 7, R_IMM(5), 2             ; v7 = lane_half * 32
    R4_V_MUL_LO_U32      3, R_VSRC(5), 19
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 7            ; v3 = A gmem byte offset

    R4_S_MOV_B32_LIT     51, B_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      4, R_VSRC(1), 51
    R4_V_ADD_NC_U32_E32  4, R_VSRC(4), 7            ; v4 = lane_row * 144 + lane_half * 32

    R4_S_MOV_B32_LIT     51, 128                    ; s51 = 128 B/stage pointer advance (TDM B and sA A)

    ; Zero 16 F32 accumulators: sub0 = v[32:39], sub1 = v[40:47]
    %assign _r 32
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; ========================================================================
    ; 3-Stage TDM K-Loop
    ; ========================================================================
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_done
    R4_S_CMP_LT_U32      11, 21
    R4_S_CBRANCH_SCC1    .k_legacy                  ; partial-N WG: production barrier-free loop

    ; ---- sA setup (full WG: all 4 waves live) ----
    R4_V_AND_B32_E32     60, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 60, R_IMM(4), 60           ; lane * 16
    R4_S_MOV_B32_LIT     22, SA_A_BASE
    R4_V_ADD_NC_U32_E32  60, 22, 60                 ; v60 = A read base = SA_A_BASE + lane * 16
    R4_S_LSHL_B32        22, 29, R_IMM(9)
    R4_V_ADD_NC_U32_E32  56, 22, 60                 ; v56 = slot 0 = v60 + wave_id * 512 (piece c*1024 + p*512)
    R4_S_MOV_B32_LIT     22, SA_SLOT_BYTES
    R4_V_ADD_NC_U32_E32  57, 22, 56                 ; v57 = slot 1
    R4_S_MOV_B32_LIT     22, (2 * SA_SLOT_BYTES)
    R4_V_ADD_NC_U32_E32  58, 22, 56                 ; v58 = slot 2
    R4_S_AND_B32         22, 29, R_IMM(2)
    R4_S_LSHL_B32        22, 22, R_IMM(5)           ; c = wave_id >> 1 -> c * 64 B
    R4_S_AND_B32         25, 29, R_IMM(1)
    R4_S_LSHL_B32        25, 25, R_IMM(4)           ; p = wave_id & 1 -> p * 16 B
    R4_S_ADD_CO_U32      22, 22, 25
    R4_V_ADD_NC_U32_E32  59, 22, 3                  ; v59 = this wave's A piece gmem offset = v3 + c * 64 + p * 16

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
    SA_A_ISSUE           1
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    SA_WAIT_ASYNC0
    SA_BAR_SIGNAL                                   ; phase 0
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

    ; ---- production barrier-free K-loop, verbatim (partial-N WGs) ----
.k_legacy:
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
    %rep 8
    dd 0x7E000000                                   ; v_nop: WMMA co-execution guard before the epilogue VALUs
    %endrep
    ; ========================================================================
    ; Store 2 x (16x16) F32 tiles to partials[k_slice, row, col] (production epilogue, verbatim)
    ;   col = n_base + 16*sub + lane_row, row = m_base + 8*lane_half + i
    ; ========================================================================
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2            ; v10 = 8 * lane_half
    R4_V_ADD_NC_U32_E32  10, 17, 10                 ; v10 = row0 = m_base + 8 * lane_half
    R4_S_LSHL_B32        36, 11, R_IMM(2)           ; s36 = N * 4 (1-row byte stride)

    %assign _s 0
    %rep 2
        %if _s == 0
            R4_V_ADD_NC_U32_E32 11, 18, 1           ; v11 = col = n_base + lane_row
        %else
            R4_V_ADD_NC_U32_E32 11, R_IMM(16), 11   ; v11 = col += 16
        %endif

        R4_V_MOV_B32_E32     12, R_VSRC(10)         ; v12 = row = row0
        R4_V_MUL_LO_U32      13, R_VSRC(12), 11
        R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 11
        R4_V_LSHLREV_B32_E32 13, R_IMM(2), 13       ; v13 = byte offset of C[row0, col]

        R4_V_CMP_GT_U32_E32  11, 11                 ; vcc = (N > col)
        R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
        R4_S_CBRANCH_EXECZ   .skip_sub_%[_s]

        %assign _i 0
        %rep 8
            R4_V_CMP_GT_U32_E32  10, 12             ; vcc = (M > row)
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_st_%[_s]_%[_i]
            R4_GLOBAL_STORE_B32  13, (32 + 8 * _s + _i), 4, 0
.skip_st_%[_s]_%[_i]:
            R4_S_MOV_B32         S_EXEC_LO, 38
            R4_V_ADD_NC_U32_E32  12, R_IMM(1), 12
            R4_V_ADD_NC_U32_E32  13, 36, 13
            %assign _i _i + 1
        %endrep

.skip_sub_%[_s]:
        R4_S_MOV_B32         S_EXEC_LO, 37
        %assign _s _s + 1
    %endrep

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
