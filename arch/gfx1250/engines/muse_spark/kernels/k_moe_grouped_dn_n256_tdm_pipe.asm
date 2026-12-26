; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_moe_grouped_dn_n256_tdm_pipe.asm
; Pipelined (Zero-S_BARRIER, Per-Slot Poll) GFX1250 TDM Async DMA Wide-Tile
; (N_TILE=128/256, K_TILE=256) Grouped MoE MXFP4 down_proj WMMA Kernel
;
; Identical compute, LDS layout, and F32/BF16 epilogue to
; k_moe_grouped_dn_n256_tdm.asm, PLUS 2 extra kernarg fields at +0x50:
; +0x50: u64 slot_done_flags (u32[num_slots] in VRAM; 0 = disabled / no poll)
; +0x58: u32 gen_target (monotonic target = step_gen * (K / 32), e.g. step_gen * 128)
; +0x5C: u32 reserved (0)
;
; Designed to be launched immediately after k_moe_grouped_gu_highbw_pipe.asm
; via kfd_mgpu_enqueue_nobar (AQL bar=0, acq=NONE, rel=AGENT):
; - Eliminates the 3-XCC bar=1 EOP drain between #10 and #11!
; - Overlaps #11 down_proj of already-finished experts with #10 gate+up of
; remaining experts!
; - ZERO R4_S_BARRIER: each wave independently polls slot_done_flags[slot]
; using global_load_b32 scope:SCOPE_DEV + s_sleep 1 until val >= gen_target,
; then executes global_inv scope:SCOPE_DEV to invalidate stale CU L0/L1
; cache lines before reading fresh A/As from #10!
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifndef WAVES_PER_WG
%define WAVES_PER_WG    4               ; 4 (N_TILE=128, fastest) or 8 (N_TILE=256)
%endif

%ifndef TDM_FLAGS
%define TDM_FLAGS       TDM_FLAG_TH_NT
%endif

%ifndef POLL_SLEEP
%define POLL_SLEEP      16
%endif

%ifndef POLL_BEFORE_TDM
%define POLL_BEFORE_TDM 0
%endif

%define SUBTILES        2               ; 32 cols/wave (2x 16x16 N-subtiles)
%define ROWS_PER_WAVE   32
%define WAVE_ROW_SHIFT  5
%define N_TILE          (WAVES_PER_WG * ROWS_PER_WAVE)
%define VGPR_COUNT      64

%if N_TILE == 256
%define N_TILE_SHIFT    8
%elif N_TILE == 128
%define N_TILE_SHIFT    7
%else
%error "WAVES_PER_WG must be 4 (N_TILE=128) or 8 (N_TILE=256)"
%endif

; LDS layout per wave (3 stages, K_TILE=256):
%define W_LDS_ROW_STRIDE    144
%define W_SUBTILE_BYTES     (16 * W_LDS_ROW_STRIDE)             ; 2304 B
%define W_STAGE_BYTES       (ROWS_PER_WAVE * W_LDS_ROW_STRIDE)  ; 4608 B
%define WS_SUBTILE_BYTES    (16 * 8)                            ; 128 B
%define WS_STAGE_BYTES      (ROWS_PER_WAVE * 8)                 ; 256 B
%define WAVE_LDS_BYTES      (3 * (W_STAGE_BYTES + WS_STAGE_BYTES)) ; 14592 B
%define LDS_TOTAL_BYTES     (WAVES_PER_WG * WAVE_LDS_BYTES)     ; 58368 B (4w) / 116736 B (8w)

; TDM D1[0]: data_size=0 (u8), pad_en=1, interval=128B (enc=4), pad=16B (enc=3)
%define TDM_W_D1_DW0        0x07100000
%define TDM_WS_D1_DW0       0x00000000

; GFX1250 16-bit global store
%macro G1250_GLOBAL_STORE_B16 4 ; vaddr, vdata, saddr, offset
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; Verified via /opt/rocm/llvm/bin/llvm-mc --triple=amdgcn-amd-amdhsa --mcpu=gfx1250 --show-encoding:
; global_load_b32 vdst, vaddr, saddr scope:SCOPE_DEV
%macro G1250_GLOBAL_LOAD_B32_DEV 4 ; vdst, vaddr, saddr, offset
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (0x00080000 | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

; global_inv (CU scope: invalidates CU L0/vL1 only, zero L2 stall!)
%macro G1250_GLOBAL_INV_CU 0
    dd 0xEE0AC07C
    dd 0x00000000
    dd 0x00000000
%endmacro

; s_sleep imm16
%macro G1250_S_SLEEP 1
    dd (0xBF830000 | ((%1) & 0xFFFF))
%endmacro

; ============================================================================
; Helper Macros
; ============================================================================

; Issue 1 K_TILE=256 TDM stage (W + Ws) into stage %1 (0, 1, or 2)
%macro ISSUE_TDM_STAGE 1 ; stage_idx
    R4_S_MOV_B32         33, (56 + (%1))            ; D0_W[1] = lds_W_base[stage]
    R4_S_MOV_B32         37, (59 + (%1))            ; D0_Ws[1] = lds_Ws_base[stage]
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS      ; W (32 x 128 B -> LDS)
    G1250_TENSOR_LOAD_TO_LDS 36, 48, TDM_FLAG_DEFAULT ; Ws (32 x 8 B -> LDS)
    R4_S_ADD_CO_U32      34, 34, 62                 ; W_ptr_lo += 128
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      38, 38, R_IMM(8)           ; Ws_ptr_lo += 8
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)
%endmacro

; Issue A[kh=0] + As[kh=0] into A-Bank 0 (v[10:17], v9) BEFORE s_wait_tensorcnt
%macro PREFETCH_A_KH0 0
    R4_GLOBAL_LOAD_B128  10, 3, 6, 0
    R4_GLOBAL_LOAD_B128  14, 3, 6, 16
    R4_GLOBAL_LOAD_B32   9,  4, 8, 0
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8, R_IMM(4)
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)
%endmacro

; Consume 1 K_TILE=256 stage %1 from LDS
%macro CONSUME_TDM_STAGE 1 ; stage_idx
    R4_V_ADD_NC_U32_E32  7, (56 + (%1)), 5          ; v7 = stage_W_base + v_W_lds_base
    R4_V_ADD_NC_U32_E32  8, (59 + (%1)), 6          ; v8 = stage_Ws_base + v_Ws_lds_base

    ; Preload W[sub=0, kh=0] + Ws[sub=0, kh=0] into W-Bank 0 (v[18:25], v34)
    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16
    R4_DS_LOAD_B32       34, 8, 0

    ; Issue A[kh=1] + As[kh=1] into A-Bank 1 (v[52:59], v60) in parallel with kh=0!
    R4_GLOBAL_LOAD_B128  52, 3, 6, 0
    R4_GLOBAL_LOAD_B128  56, 3, 6, 16
    R4_GLOBAL_LOAD_B32   60, 4, 8, 0
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8, R_IMM(4)
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)

    ; Prefetch W[sub=1, kh=0] into W-Bank 1 (v[26:33], v35)
    R4_DS_LOAD_B128      26, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 16)
    R4_DS_LOAD_B32       35, 8, WS_SUBTILE_BYTES

    ; Wait for A[kh=0] (3 loads left) and W[sub=0, kh=0] (3 DS loads left)
    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  23
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 10, 18, 36, 9, 34

    ; Prefetch W[sub=0, kh=1] into W-Bank 0 (v[18:25], v34)
    R4_DS_LOAD_B128      18, 7, 64
    R4_DS_LOAD_B128      22, 7, 80
    R4_DS_LOAD_B32       34, 8, 4

    ; Consume W[sub=1, kh=0]
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 10, 26, 44, 9, 35

    ; Prefetch W[sub=1, kh=1] into W-Bank 1 (v[26:33], v35)
    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 80)
    R4_DS_LOAD_B32       35, 8, (WS_SUBTILE_BYTES + 4)

    ; Wait for A[kh=1] (0 loads left) and W[sub=0, kh=1] (3 DS loads left)
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 23
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 52, 18, 36, 60, 34

    ; Wait for W[sub=1, kh=1] (0 DS loads left -> stage LDS now 100% free!)
    R4_S_WAIT_DSCNT      0
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 52, 26, 44, 60, 35
%endmacro

; ============================================================================
; Kernel Descriptor & Entry (96B kernarg: +0x50=slot_done_flags, +0x58=gen_target)
; ============================================================================
GFX1250_KERNEL_DESC 256, 96, LDS_TOTAL_BYTES, VGPR_COUNT, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B128       20, 0, 64
    R4_S_WAIT_KMCNT      0

    ; wg_tiles_n = N >> N_TILE_SHIFT
    R4_S_LSHR_B32        24, 17, R_IMM(N_TILE_SHIFT)

    ; Decompose tgid -> (slot = s25, wg_n = s26)
    R4_S_MOV_B32         25, R_IMM(0)
    R4_S_MOV_B32         26, 2
.div_lp:
    R4_S_CMP_LT_U32      26, 24
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      26, 26, 24
    R4_S_ADD_CO_U32      25, 25, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_CMP_LT_U32      25, R_IMM(32)
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:

    R4_S_LSHL_B32        27, 25, R_IMM(2)
    R4_S_ADD_CO_U32      14, 14, 27
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B32        28, 14, 0
    R4_S_WAIT_KMCNT      0

    ; Active-expert early exit if e_local < 0
    R4_S_LSHR_B32        29, 28, R_IMM(31)
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .local_ok
    R4_S_ENDPGM
.local_ok:
    ; Extract bit 31 of w_table_off (s23) -> s3 = bf16_out (0=F32, 1=BF16)
    R4_S_LSHR_B32        3, 23, R_IMM(31)           ; s3 = bf16_out (survives K-loop)
    R4_S_MOV_B32_LIT     40, 0x7FFFFFFF
    R4_S_AND_B32         23, 23, 40                 ; s23 = w_table_off & 0x7FFFFFFF

    ; Build active-token bitmask in s14
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC0    .load_act_mask
    R4_S_MOV_B32_LIT     14, 0xFFFFFFFF
    R4_S_BRANCH          .act_mask_done
.load_act_mask:
    R4_S_SUB_CO_U32      32, 16, R_IMM(1)           ; M - 1
    R4_S_LSHL_B32        32, 32, R_IMM(2)           ; (M - 1) * 4
    R4_S_MUL_I32         32, 32, 25                 ; slot * (M - 1) * 4
    R4_S_ADD_CO_U32      32, 32, 23                 ; w_table_off + slot * (M - 1) * 4
    R4_S_ADD_CO_U32      14, 14, 32
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B256       32, 14, 0                  ; s[32:39] = w_table[slot, 0..7]
    R4_S_CMP_GE_U32      16, R_IMM(9)               ; M > 8 ?
    R4_S_CBRANCH_SCC0    .act_wait_lo
    R4_S_LOAD_B256       48, 14, 32                 ; s[48:55] = w_table[slot, 8..15]
.act_wait_lo:
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     14, 0xFFFFFF00             ; bits 8..31 = 1 (active for M <= 8)
    R4_S_MOV_B32_LIT     40, 0x7FFFFFFF             ; abs mask
    R4_S_MOV_B32         42, R_IMM(1)               ; bit = 1 << _b
    %assign _b 0
    %rep 8
    R4_S_AND_B32         41, (32 + _b), 40
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .act_skip_%[_b]
    R4_S_OR_B32          14, 14, 42
.act_skip_%[_b]:
    R4_S_LSHL_B32        42, 42, R_IMM(1)
    %assign _b _b + 1
    %endrep
    R4_S_CMP_GE_U32      16, R_IMM(9)               ; M > 8 ?
    R4_S_CBRANCH_SCC0    .act_mask_done
    R4_S_MOV_B32_LIT     41, 0xFFFF00FF
    R4_S_AND_B32         14, 14, 41
    %assign _b 8
    %rep 8
    R4_S_AND_B32         41, (40 + _b), 40          ; s[48..55]
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .act_skip_%[_b]
    R4_S_OR_B32          14, 14, 42
.act_skip_%[_b]:
    %if _b < 15
    R4_S_LSHL_B32        42, 42, R_IMM(1)
    %endif
    %assign _b _b + 1
    %endrep
.act_mask_done:

    R4_S_LSHL_B32        27, 26, R_IMM(N_TILE_SHIFT)
    R4_S_CMP_LT_U32      27, 17
    R4_S_CBRANCH_SCC1    .wgn_ok
    R4_S_ENDPGM
.wgn_ok:

    ; Wave & lane decomposition
    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 29, 3
    R4_V_AND_B32_E32     1, R_IMM(15), 0
    R4_V_AND_B32_E32     2, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2

    R4_S_LSHL_B32        30, 29, R_IMM(WAVE_ROW_SHIFT)
    R4_S_ADD_CO_U32      27, 27, 30

    ; Advance C_ptr += slot * M * N * (bf16_out ? 2 : 4)
    R4_S_MUL_I32         30, 16, 17
    R4_S_SUB_CO_U32      31, R_IMM(2), 3            ; s31 = 2 (F32) or 1 (BF16)
    R4_S_LSHL_B32        30, 30, 31                 ; s30 = M * N * elem_bytes
    R4_S_MUL_I32         30, 30, 25
    R4_S_ADD_CO_U32      4, 4, 30
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Advance A_ptr, As_ptr
    R4_S_MUL_I32         30, 25, 19
    R4_S_ADD_CO_U32      6, 6, 30
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MUL_I32         30, 25, 20
    R4_S_ADD_CO_U32      8, 8, 30
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Row strides: s30 = K/2, s31 = K/32
    R4_S_LSHR_B32        30, 18, R_IMM(1)
    R4_S_LSHR_B32        31, 18, R_IMM(5)

    ; Advance W_ptr, Ws_ptr
    R4_S_MUL_I32         32, 28, 21
    R4_S_ADD_CO_U32      10, 10, 32
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_MUL_I32         32, 27, 30
    R4_S_ADD_CO_U32      10, 10, 32
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_MUL_I32         32, 28, 22
    R4_S_ADD_CO_U32      12, 12, 32
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_MUL_I32         32, 27, 31
    R4_S_ADD_CO_U32      12, 12, 32
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; Per-Wave 3-Stage LDS Base Addresses (s56..s58 = W[0..2], s59..s61 = Ws[0..2])
    R4_S_MOV_B32_LIT     62, WAVE_LDS_BYTES
    R4_S_MUL_I32         56, 29, 62                 ; s56 = W_stage0
    R4_S_MOV_B32_LIT     62, W_STAGE_BYTES
    R4_S_ADD_CO_U32      57, 56, 62                 ; s57 = W_stage1
    R4_S_ADD_CO_U32      58, 57, 62                 ; s58 = W_stage2
    R4_S_ADD_CO_U32      59, 58, 62                 ; s59 = Ws_stage0
    R4_S_MOV_B32_LIT     62, WS_STAGE_BYTES
    R4_S_ADD_CO_U32      60, 59, 62                 ; s60 = Ws_stage1
    R4_S_ADD_CO_U32      61, 60, 62                 ; s61 = Ws_stage2

    ; Build GFX1250 2D TDM Descriptors
    R4_S_MOV_B32_LIT     62, 0x01FFFFFF
    R4_S_MOV_B32_LIT     63, 0x80000000

    R4_S_MOV_B32         32, R_IMM(1)
    R4_S_MOV_B32         33, 56
    R4_S_MOV_B32         34, 10
    R4_S_AND_B32         35, 11, 62
    R4_S_OR_B32          35, 35, 63

    R4_S_MOV_B32         36, R_IMM(1)
    R4_S_MOV_B32         37, 59
    R4_S_MOV_B32         38, 12
    R4_S_AND_B32         39, 13, 62
    R4_S_OR_B32          39, 39, 63

    R4_S_MOV_B32_LIT     40, TDM_W_D1_DW0
    R4_S_MOV_B32_LIT     41, (128 << 16)
    R4_S_MOV_B32_LIT     42, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32_LIT     43, (128 << 16)
    R4_S_MOV_B32_LIT     44, ROWS_PER_WAVE
    R4_S_MOV_B32         45, 30
    R4_S_MOV_B32         46, R_IMM(0)
    R4_S_MOV_B32         47, R_IMM(0)

    R4_S_MOV_B32_LIT     48, TDM_WS_D1_DW0
    R4_S_MOV_B32_LIT     49, (8 << 16)
    R4_S_MOV_B32_LIT     50, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32_LIT     51, (8 << 16)
    R4_S_MOV_B32_LIT     52, ROWS_PER_WAVE
    R4_S_MOV_B32         53, 31
    R4_S_MOV_B32         54, R_IMM(0)
    R4_S_MOV_B32         55, R_IMM(0)

    ; Per-lane offsets
    R4_S_SUB_CO_U32      62, 16, R_IMM(1)
    R4_V_MOV_B32_E32     9, 62
    R4_V_CMP_LT_U32_E32  62, 1
    R4_V_CNDMASK_B32_E32 9, R_VSRC(1), 9

    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 2
    R4_V_MUL_LO_U32      3, R_VSRC(9), 30
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 10
    R4_V_MUL_LO_U32      4, R_VSRC(9), 31

    R4_S_MOV_B32_LIT     62, W_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      5, R_VSRC(1), 62
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 10
    R4_V_LSHLREV_B32_E32 6, R_IMM(3), 1

    R4_S_MOV_B32_LIT     62, 128
    R4_S_MOV_B32_LIT     23, 0x03010200

    ; Zero 16 F32 accumulators v[36:51]
    %assign _r 36
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; ========================================================================
    ; 3-Stage TDM Async DMA K-Loop (n_ktiles = K >> 8, K_TILE = 256)
    ; ========================================================================
%if POLL_BEFORE_TDM != 0
    ; Per-Wave Zero-Barrier Slot-Done Poll BEFORE issuing TDM (zero HBM4 contention with #10)
    R4_S_LOAD_B128       64, 0, 0x50                ; s[64:65]=slot_done_flags, s66=gen_target
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          67, 64, 65
    R4_S_CMP_EQ_U32      67, R_IMM(0)
    R4_S_CBRANCH_SCC1    .poll_done

    R4_S_LSHL_B32        67, 25, R_IMM(2)           ; s67 = slot * 4
    R4_V_MOV_B32_E32     7, 67                      ; v7 = byte offset = slot * 4
.poll_lp:
    G1250_GLOBAL_LOAD_B32_DEV 8, 7, 64, 0           ; v8 = slot_done_flags[slot] (SCOPE_DEV)
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 67, 8                    ; s67 = flag_val
    R4_S_CMP_GE_U32      67, 66                     ; flag_val >= gen_target ?
    R4_S_CBRANCH_SCC1    .poll_inv
    G1250_S_SLEEP        POLL_SLEEP
    R4_S_BRANCH          .poll_lp
.poll_inv:
    G1250_GLOBAL_INV_CU                             ; invalidate CU L0/vL1 only (zero L2 stall!)
    R4_S_WAIT_LOADCNT    0
.poll_done:
%endif

    R4_S_LSHR_B32        24, 18, R_IMM(8)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_done

    R4_S_CMP_EQ_U32      24, R_IMM(1)
    R4_S_CBRANCH_SCC0    .k_multi
    ISSUE_TDM_STAGE      0
%if POLL_BEFORE_TDM == 0
    R4_S_LOAD_B128       64, 0, 0x50
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          67, 64, 65
    R4_S_CMP_EQ_U32      67, R_IMM(0)
    R4_S_CBRANCH_SCC1    .poll1_done
    R4_S_LSHL_B32        67, 25, R_IMM(2)
    R4_V_MOV_B32_E32     7, 67
.poll1_lp:
    G1250_GLOBAL_LOAD_B32_DEV 8, 7, 64, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 67, 8
    R4_S_CMP_GE_U32      67, 66
    R4_S_CBRANCH_SCC1    .poll1_inv
    G1250_S_SLEEP        POLL_SLEEP
    R4_S_BRANCH          .poll1_lp
.poll1_inv:
    G1250_GLOBAL_INV_CU
    R4_S_WAIT_LOADCNT    0
.poll1_done:
%endif
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    0
    R4_S_BRANCH          .k_done

.k_multi:
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    R4_S_SUB_CO_U32      24, 24, R_IMM(2)

%if POLL_BEFORE_TDM == 0
    ; Per-Wave Zero-Barrier Slot-Done Poll (overlapped with TDM stages 0 & 1!)
    R4_S_LOAD_B128       64, 0, 0x50                ; s[64:65]=slot_done_flags, s66=gen_target
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          67, 64, 65
    R4_S_CMP_EQ_U32      67, R_IMM(0)
    R4_S_CBRANCH_SCC1    .poll_done

    R4_S_LSHL_B32        67, 25, R_IMM(2)           ; s67 = slot * 4
    R4_V_MOV_B32_E32     7, 67                      ; v7 = byte offset = slot * 4
.poll_lp:
    G1250_GLOBAL_LOAD_B32_DEV 8, 7, 64, 0           ; v8 = slot_done_flags[slot] (SCOPE_DEV)
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 67, 8                    ; s67 = flag_val
    R4_S_CMP_GE_U32      67, 66                     ; flag_val >= gen_target ?
    R4_S_CBRANCH_SCC1    .poll_inv
    G1250_S_SLEEP        POLL_SLEEP
    R4_S_BRANCH          .poll_lp
.poll_inv:
    G1250_GLOBAL_INV_CU                             ; invalidate CU L0/vL1 only (zero L2 stall!)
    R4_S_WAIT_LOADCNT    0
.poll_done:
%endif

.k_lp3:
    R4_S_CMP_GE_U32      24, R_IMM(3)
    R4_S_CBRANCH_SCC0    .k_tail3

    ISSUE_TDM_STAGE      2
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 4
    CONSUME_TDM_STAGE    0

    ISSUE_TDM_STAGE      0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 4
    CONSUME_TDM_STAGE    1

    ISSUE_TDM_STAGE      1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 4
    CONSUME_TDM_STAGE    2

    R4_S_SUB_CO_U32      24, 24, R_IMM(3)
    R4_S_BRANCH          .k_lp3

.k_tail3:
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_tail3_0
    R4_S_CMP_EQ_U32      24, R_IMM(1)
    R4_S_CBRANCH_SCC1    .k_tail3_1

    ISSUE_TDM_STAGE      2
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 4
    CONSUME_TDM_STAGE    0
    ISSUE_TDM_STAGE      0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 4
    CONSUME_TDM_STAGE    1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    2
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    0
    R4_S_BRANCH          .k_done

.k_tail3_1:
    ISSUE_TDM_STAGE      2
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 4
    CONSUME_TDM_STAGE    0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    2
    R4_S_BRANCH          .k_done

.k_tail3_0:
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    1

.k_done:
    ; ========================================================================
    ; Store 2 x (16x16) tiles to C_ptr[row, col] (F32 when s3==0, BF16 when s3==1)
    ; ========================================================================
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2
    R4_V_MOV_B32_E32     14, 14                     ; v14 = s14 = active-token bitmask
    R4_S_CMP_EQ_U32      3, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ep_bf16

    R4_S_LSHL_B32        36, 17, R_IMM(2)

    %assign _s 0
    %rep 2
        %if _s == 0
            R4_V_ADD_NC_U32_E32 11, 27, 1
        %else
            R4_V_ADD_NC_U32_E32 11, R_IMM(16), 11
        %endif

        R4_V_MOV_B32_E32     12, R_VSRC(10)
        R4_V_MUL_LO_U32      13, R_VSRC(12), 17
        R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 11
        R4_V_LSHLREV_B32_E32 13, R_IMM(2), 13

        R4_V_CMP_GT_U32_E32  17, 11
        R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
        R4_S_CBRANCH_EXECZ   .skip_sub_%[_s]

        %assign _i 0
        %rep 8
            R4_V_CMP_GT_U32_E32  16, 12
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_st_%[_s]_%[_i]
            R4_V_LSHRREV_B32_E32 15, R_VSRC(12), 14
            R4_V_AND_B32_E32     15, R_IMM(1), 15
            R4_V_CMP_NE_U32_E32  R_IMM(0), 15
            R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_st_%[_s]_%[_i]
            R4_GLOBAL_STORE_B32  13, (36 + 8 * _s + _i), 4, 0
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
    R4_S_BRANCH          .ep_done

.ep_bf16:
    ; Zero-atomic RNE-rounded BF16 epilogue: C_bf16[slot, row, col] via GLOBAL_STORE_B16
    R4_S_LSHL_B32        36, 17, R_IMM(1)           ; s36 = N * 2 (BF16 row stride in bytes)
    R4_S_MOV_B32_LIT     39, 0x00007FFF             ; s39 = RNE rounding bias

    %assign _s 0
    %rep 2
        %if _s == 0
            R4_V_ADD_NC_U32_E32 11, 27, 1
        %else
            R4_V_ADD_NC_U32_E32 11, R_IMM(16), 11
        %endif

        R4_V_MOV_B32_E32     12, R_VSRC(10)
        R4_V_MUL_LO_U32      13, R_VSRC(12), 17
        R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 11
        R4_V_LSHLREV_B32_E32 13, R_IMM(1), 13       ; byte off = (row * N + col) * 2

        R4_V_CMP_GT_U32_E32  17, 11
        R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
        R4_S_CBRANCH_EXECZ   .skip_sub_bf16_%[_s]

        %assign _i 0
        %rep 8
            R4_V_CMP_GT_U32_E32  16, 12
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_st_bf16_%[_s]_%[_i]
            R4_V_LSHRREV_B32_E32 15, R_VSRC(12), 14
            R4_V_AND_B32_E32     15, R_IMM(1), 15
            R4_V_CMP_NE_U32_E32  R_IMM(0), 15
            R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_st_bf16_%[_s]_%[_i]
            R4_V_LSHRREV_B32_E32 15, R_IMM(16), (36 + 8 * _s + _i)
            R4_V_AND_B32_E32     15, R_IMM(1), 15
            R4_V_ADD_NC_U32_E32  (36 + 8 * _s + _i), 39, (36 + 8 * _s + _i)
            R4_V_ADD_NC_U32_E32  (36 + 8 * _s + _i), R_VSRC(15), (36 + 8 * _s + _i)
            R4_V_LSHRREV_B32_E32 (36 + 8 * _s + _i), R_IMM(16), (36 + 8 * _s + _i)
            G1250_GLOBAL_STORE_B16 13, (36 + 8 * _s + _i), 4, 0
.skip_st_bf16_%[_s]_%[_i]:
            R4_S_MOV_B32         S_EXEC_LO, 38
            R4_V_ADD_NC_U32_E32  12, R_IMM(1), 12
            R4_V_ADD_NC_U32_E32  13, 36, 13
            %assign _i _i + 1
        %endrep

.skip_sub_bf16_%[_s]:
        R4_S_MOV_B32         S_EXEC_LO, 37
        %assign _s _s + 1
    %endrep

.ep_done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
