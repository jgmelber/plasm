; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_moe_grouped_gu_dn_mega.asm
; True Single-Kernel Persistent MoE Gate+Up+SwiGLU+MXFP4Quant + Down-Proj
; Mega-Kernel (GFX1250 / gfx1250, ZERO R4_S_BARRIER, ZERO 2nd AQL Dispatch!)
;
; Architecture:
; - Eliminates the 3-XCC bar=1 EOP drain + 2nd CP launch/prolog!
; - Zero CU spin-contention: ALL PERSIST_WGS WGs execute Phase 1 (GU) FIRST,
; and ONLY AFTER a WG finishes its assigned Phase 1 GU tiles does it enter
; Phase 2 (DN) — overlapping DN of already-finished slots with remaining GU!
; - Private Per-Wave Non-Overlapping LDS Partitioning (ZERO S_BARRIER!):
; Each wave w owns [w * 19456 .. w * 19456 + 19455]:
; Phase 1 (GU): 2-stage TDM (2 * 9728 B = 19,456 B/wave)
; Phase 2 (DN): 3-stage TDM (3 * 4864 B = 14,592 B/wave <= 19,456 B!)
; For WAVES_PER_WG=4 (block_x=128): LDS = 77,824 B (76 KiB -> 4 WGs/CU = 384 WGs)
; For WAVES_PER_WG=2 (block_x=64) : LDS = 38,912 B (38 KiB -> 8 WGs/CU = 768 WGs)
; - Phase 1 (GU):
; Persistent loop over (slot, wg_n). Computes Wg + Wu + SwiGLU + OCP MXFP4
; quantization, stores out_fp4 + out_scale with scope:SCOPE_DEV, waits
; storecnt 0, then Lane 0 of EVERY wave executes global_atomic_add_u32(+1)
; with scope:SCOPE_DEV on slot_done_flags[slot] (N_gu/32 = 128 increments/slot).
; - Phase 2 (DN — in the EXACT SAME kernel!):
; Persistent loop over (slot, wg_n). Issues TDM stages 0 & 1 (Wd + Wds)
; BEFORE polling, then each wave independently polls
; gu_done[slot] >= gen_target (gen_target = N_gu/32 = 128, CONSTANT forever!),
; executes CU-scope global_inv (dw1=0x00000000, zero L2 penalty!), and
; runs the 3-stage TDM down_proj K-loop writing F32 or BF16 to C_base.
; After s_wait_storecnt 0, Lane 0 of EVERY DN wave executes
; old = global_atomic_add_u32_rtn(+1, SCOPE_DEV) on dn_done[slot]
; (= slot_done_flags + (slot + num_slots) * 4). ONLY the single wave
; that gets old == (N_dn/32 - 1) zeros BOTH dn_done[slot] and
; gu_done[slot] with SCOPE_DEV -> ZERO CPU PCIe BAR writes, 100%
; --ib-replay compatible, works with arbitrary varying n_active!
;
; Kernarg ABI (144 B = 0x90, 16-byte aligned):
; +0x00: u64 mid_fp4 (Phase 1 out_fp4, Phase 2 A_base)
; +0x08: u64 mid_scale (Phase 1 out_scale, Phase 2 As_base)
; +0x10: u64 A_base (Phase 1 input FP4 activations)
; +0x18: u64 As_base (Phase 1 input E8M0 scales)
; +0x20: u64 Wg_base (gate weights)
; +0x28: u64 Wgs_base (gate scales)
; +0x30: u64 Wu_base (up weights)
; +0x38: u64 Wus_base (up scales)
; +0x40: u64 C_base (Phase 2 output F32 or BF16)
; +0x48: u64 Wd_base (down weights)
; +0x50: u64 Wds_base (down scales)
; +0x58: u64 local_ids (int32_t[num_slots]; w_table at +w_table_off)
; +0x60: u64 slot_done_flags (u32[2*num_slots] in VRAM: gu_done[0..num_slots-1],
; dn_done[0..num_slots-1] at +num_slots*4; zeroed once at startup!)
; +0x68: u32 M (batch size, e.g. 8)
; +0x6C: u32 N_gu (intermediate dim: GU N = DN K, e.g. 4096)
; +0x70: u32 K_gu (hidden dim: GU K = DN N, e.g. 4096)
; +0x74: u32 W_gu_exp_stride (Wg/Wu expert byte stride)
; +0x78: u32 Ws_gu_exp_stride (Wgs/Wus expert byte stride)
; +0x7C: u32 W_dn_exp_stride (Wd expert byte stride)
; +0x80: u32 Ws_dn_exp_stride (Wds expert byte stride)
; +0x84: u32 w_table_off (bit31=bf16_out, bits30:0=byte off from local_ids)
; +0x88: u32 gen_target (CONSTANT N_gu / 32 = 128 forever; self-reset to 0 in Phase 2!)
; +0x8C: u32 num_slots (e.g. 16 or 32; 0 defaults to 32)
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifndef TDM_FLAGS
%define TDM_FLAGS       TDM_FLAG_TH_NT
%endif

%ifndef WAVES_PER_WG
%define WAVES_PER_WG    2               ; 2 (N_TILE=64, 38 KiB LDS, fastest) or 4 (N_TILE=128, 76 KiB LDS)
%endif

%ifndef PERSIST_WGS
%define PERSIST_WGS     288             ; 3 WGs/CU x 96 CUs = 288 (unanimous #1 across n_act=6,8,10,12!)
%endif

%ifndef POLL_SLEEP
%define POLL_SLEEP      4
%endif

%ifndef PHASE2_REV
%define PHASE2_REV      1               ; 1 = reverse WG order in Phase 2 to balance GU+DN tail waves!
%endif

%if WAVES_PER_WG == 2
    %define N_TILE          64
    %define N_TILE_SHIFT    6
%elif WAVES_PER_WG == 4
    %define N_TILE          128
    %define N_TILE_SHIFT    7
%else
    %error "WAVES_PER_WG must be 2 or 4"
%endif

%define SUBTILES        2               ; 32 cols/wave = 1 exact MXFP4 g=32 block
%define ROWS_PER_WAVE   32
%define WAVE_ROW_SHIFT  5
%define VGPR_COUNT      80

; Per-wave private LDS partition (19,456 B/wave — reused safely across Phase 1 & Phase 2):
; Phase 1 (GU, 2 stages x 9728 B = 19,456 B/wave):
; +0 : Wg (32 rows x 144 B = 4608 B; 128 B data + 16 B HW pad)
; +4608 : Wu (32 rows x 144 B = 4608 B; 128 B data + 16 B HW pad)
; +9216 : Wgs (32 rows x 8 B = 256 B)
; +9472 : Wus (32 rows x 8 B = 256 B)
; Phase 2 (DN, 3 stages x 4864 B = 14,592 B/wave <= 19,456 B):
; W[0..2] at +0, +4608, +9216 (3 x 4608 B = 13824 B)
; Ws[0..2] at +13824, +14080, +14336 (3 x 256 B = 768 B)
%define W_LDS_ROW_STRIDE    144
%define W_SUBTILE_BYTES     (16 * W_LDS_ROW_STRIDE)             ; 2304 B
%define W_STAGE_BYTES       (ROWS_PER_WAVE * W_LDS_ROW_STRIDE)  ; 4608 B
%define WS_SUBTILE_BYTES    (16 * 8)                            ; 128 B
%define WS_STAGE_BYTES      (ROWS_PER_WAVE * 8)                 ; 256 B
%define W_U_OFF             W_STAGE_BYTES                       ; 4608 B
%define WS_G_OFF            (2 * W_STAGE_BYTES)                 ; 9216 B
%define WS_U_OFF            (WS_G_OFF + WS_STAGE_BYTES)         ; 9472 B
%define STAGE_BYTES_GU      (WS_U_OFF + WS_STAGE_BYTES)         ; 9728 B
%define WAVE_LDS_BYTES      (2 * STAGE_BYTES_GU)                ; 19456 B
%define LDS_TOTAL_BYTES     (WAVES_PER_WG * WAVE_LDS_BYTES)     ; 77824 B (w=4) / 38912 B (w=2)

; TDM D1[0]: data_size=0 (u8), pad_en=1, interval=128B (enc=4), pad=16B (enc=3)
%define TDM_W_D1_DW0        0x07100000
%define TDM_WS_D1_DW0       0x00000000

; ============================================================================
; Verified GFX1250 Coherent Global / Atomic / Sleep / BF16 Store Encodings
; ============================================================================
%macro G1250_GLOBAL_STORE_B8_DEV 4      ; vaddr, vdata, saddr, offset
    dd (0xEE060000 | ((%3) & 0x7F))
    dd (0x00080000 | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B16 4         ; vaddr, vdata, saddr, offset
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B32_DEV 4     ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (0x00080000 | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_ATOMIC_ADD_U32_DEV 4 ; vaddr, vdata, saddr, offset
    dd (0xEE0D4000 | ((%3) & 0x7F))
    dd (0x00080000 | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 5 ; vdst, vaddr, vdata, saddr, offset
    dd (0xEE0D4000 | ((%4) & 0x7F))
    dd (0x00180000 | (((%3) & 0xFF) << 23) | ((%1) & 0xFF))
    dd ((((%5) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B32_DEV 4      ; vdst, vaddr, saddr, offset
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (0x00080000 | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

; CU-scope global_inv (invalidates CU L0/vL1 only, zero L2 stall!)
%macro G1250_GLOBAL_INV_CU 0
    dd 0xEE0AC07C
    dd 0x00000000
    dd 0x00000000
%endmacro

%macro G1250_S_SLEEP 1
    dd (0xBF830000 | ((%1) & 0xFFFF))
%endmacro

; ============================================================================
; Phase 1 (GU) Helper Macros
; ============================================================================
%macro ISSUE_TDM_WG 1 ; stage_idx
    R4_S_MOV_B32         33, (68 + (%1))            ; D0_Wg[1] = stage_base
    R4_S_ADD_CO_U32      37, (68 + (%1)), 65        ; D0_Wgs[1] = stage_base + 9216
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS      ; Wg (32 x 128 B -> LDS, TH_NT)
    G1250_TENSOR_LOAD_TO_LDS 36, 48, TDM_FLAG_DEFAULT ; Wgs (32 x 8 B -> LDS, L2-cached)
    R4_S_ADD_CO_U32      34, 34, 67                 ; Wg_ptr_lo += 128
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      38, 38, R_IMM(8)           ; Wgs_ptr_lo += 8
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)
%endmacro

%macro ISSUE_TDM_WU 1 ; stage_idx
    R4_S_ADD_CO_U32      57, (68 + (%1)), 64        ; D0_Wu[1] = stage_base + 4608
    R4_S_ADD_CO_U32      61, (68 + (%1)), 66        ; D0_Wus[1] = stage_base + 9472
    G1250_TENSOR_LOAD_TO_LDS 56, 40, TDM_FLAGS      ; Wu (32 x 128 B -> LDS, TH_NT)
    G1250_TENSOR_LOAD_TO_LDS 60, 48, TDM_FLAG_DEFAULT ; Wus (32 x 8 B -> LDS, L2-cached)
    R4_S_ADD_CO_U32      58, 58, 67                 ; Wu_ptr_lo += 128
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)
    R4_S_ADD_CO_U32      62, 62, R_IMM(8)           ; Wus_ptr_lo += 8
    R4_S_ADD_CO_CI_U32   63, 63, R_IMM(0)
%endmacro

%macro ISSUE_TDM_GU_STAGE 1 ; stage_idx
    ISSUE_TDM_WG %1
    ISSUE_TDM_WU %1
%endmacro

%macro PREFETCH_A_GU_KH0 0
    R4_GLOBAL_LOAD_B128  10, 3, 8,  0
    R4_GLOBAL_LOAD_B128  14, 3, 8,  16
    R4_GLOBAL_LOAD_B32   9,  4, 10, 0
    R4_S_ADD_CO_U32      8,  8,  R_IMM(64)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
%endmacro

%macro CONSUME_TDM_GU_STAGE 3 ; stage_idx, wu_wait_cnt, reissue_flag
    R4_V_ADD_NC_U32_E32  7, (68 + (%1)), 5          ; v7 = stage_base + v_W_lds_base
    R4_V_ADD_NC_U32_E32  8, (68 + (%1)), 6          ; v8 = stage_base + v_Ws_lds_base

    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16
    R4_DS_LOAD_B32       34, 8, WS_G_OFF

    R4_GLOBAL_LOAD_B128  36, 3, 8,  0
    R4_GLOBAL_LOAD_B128  40, 3, 8,  16
    R4_GLOBAL_LOAD_B32   44, 4, 10, 0
    R4_S_ADD_CO_U32      8,  8,  R_IMM(64)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    G1250_S_WAIT_TENSORCNT (%2)

    R4_DS_LOAD_B128      26, 7, W_U_OFF
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 16)
    R4_DS_LOAD_B32       35, 8, WS_U_OFF

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  28
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 10, 18, 48, 9, 34

    R4_DS_LOAD_B128      18, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 16)
    R4_DS_LOAD_B32       34, 8, (WS_G_OFF + WS_SUBTILE_BYTES)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 10, 26, 56, 9, 35

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 16)
    R4_DS_LOAD_B32       35, 8, (WS_U_OFF + WS_SUBTILE_BYTES)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 10, 18, 64, 9, 34

    R4_DS_LOAD_B128      18, 7, 64
    R4_DS_LOAD_B128      22, 7, 80
    R4_DS_LOAD_B32       34, 8, (WS_G_OFF + 4)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 10, 26, 72, 9, 35

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + 64)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 80)
    R4_DS_LOAD_B32       35, 8, (WS_U_OFF + 4)

    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        44, R_VSRC(44), R_VSRC(44), 28
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 36, 18, 48, 44, 34

    R4_DS_LOAD_B128      18, 7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 80)
    R4_DS_LOAD_B32       34, 8, (WS_G_OFF + WS_SUBTILE_BYTES + 4)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 36, 26, 56, 44, 35

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 80)
    R4_DS_LOAD_B32       35, 8, (WS_U_OFF + WS_SUBTILE_BYTES + 4)

    R4_S_WAIT_DSCNT      3
%if (%3) != 0
    ISSUE_TDM_WG         %1
%endif
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 36, 18, 64, 44, 34

    R4_S_WAIT_DSCNT      0
%if (%3) != 0
    ISSUE_TDM_WU         %1
%endif
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 36, 26, 72, 44, 35
%endmacro

; ============================================================================
; Phase 2 (DN) Helper Macros
; ============================================================================
%macro ISSUE_TDM_DN_STAGE 1 ; stage_idx (0, 1, or 2)
    R4_S_MOV_B32         33, (56 + (%1))            ; D0_W[1] = lds_W_base[stage]
    R4_S_MOV_B32         37, (59 + (%1))            ; D0_Ws[1] = lds_Ws_base[stage]
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS      ; Wd (32 x 128 B -> LDS)
    G1250_TENSOR_LOAD_TO_LDS 36, 48, TDM_FLAG_DEFAULT ; Wds (32 x 8 B -> LDS)
    R4_S_ADD_CO_U32      34, 34, 62                 ; W_ptr_lo += 128
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      38, 38, R_IMM(8)           ; Ws_ptr_lo += 8
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)
%endmacro

%macro PREFETCH_A_DN_KH0 0
    R4_GLOBAL_LOAD_B128  10, 3, 6, 0
    R4_GLOBAL_LOAD_B128  14, 3, 6, 16
    R4_GLOBAL_LOAD_B32   9,  4, 8, 0
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8, R_IMM(4)
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)
%endmacro

%macro CONSUME_TDM_DN_STAGE 1 ; stage_idx
    R4_V_ADD_NC_U32_E32  7, (56 + (%1)), 5          ; v7 = stage_W_base + v_W_lds_base
    R4_V_ADD_NC_U32_E32  8, (59 + (%1)), 6          ; v8 = stage_Ws_base + v_Ws_lds_base

    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16
    R4_DS_LOAD_B32       34, 8, 0

    R4_GLOBAL_LOAD_B128  52, 3, 6, 0
    R4_GLOBAL_LOAD_B128  56, 3, 6, 16
    R4_GLOBAL_LOAD_B32   60, 4, 8, 0
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8, R_IMM(4)
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)

    R4_DS_LOAD_B128      26, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 16)
    R4_DS_LOAD_B32       35, 8, WS_SUBTILE_BYTES

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  23
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 10, 18, 36, 9, 34

    R4_DS_LOAD_B128      18, 7, 64
    R4_DS_LOAD_B128      22, 7, 80
    R4_DS_LOAD_B32       34, 8, 4

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 10, 26, 44, 9, 35

    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 80)
    R4_DS_LOAD_B32       35, 8, (WS_SUBTILE_BYTES + 4)

    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 23
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 52, 18, 36, 60, 34

    R4_S_WAIT_DSCNT      0
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 52, 26, 44, 60, 35
%endmacro

; ============================================================================
; Kernel Descriptor & Entry (144 B kernarg, ZERO R4_S_BARRIER!)
; ============================================================================
GFX1250_KERNEL_DESC 256, 144, LDS_TOTAL_BYTES, VGPR_COUNT, 0, 0x80
times (256 - 64) db 0

    ; Save tgid in s73 and num_slots in s74 (survive BOTH Phase 1 and Phase 2)
    R4_S_MOV_B32         73, S_TTMP9                ; s73 = tgid
    R4_S_LOAD_B32        74, 0, 0x8C                ; s74 = num_slots
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_EQ_U32      74, R_IMM(0)
    R4_S_CBRANCH_SCC0    .num_slots_ok
    R4_S_MOV_B32         74, R_IMM(32)              ; default num_slots = 32
.num_slots_ok:

    ; ========================================================================
    ; PHASE 1: Persistent Gate + Up + SwiGLU + OCP MXFP4 Quantization
    ; ========================================================================
    R4_S_MOV_B32         2, 73                      ; s2 = task_id = tgid
.p1_persist_lp:
    R4_S_LOAD_B256       4,  0, 0x00                ; s[4:5]=mid_fp4, s[6:7]=mid_scale, s[8:9]=A, s[10:11]=As
    R4_S_LOAD_B256       12, 0, 0x20                ; s[12:13]=Wg, s[14:15]=Wgs, s[16:17]=Wu, s[18:19]=Wus
    R4_S_LOAD_B64        20, 0, 0x58                ; s[20:21]=local_ids
    R4_S_LOAD_B64        22, 0, 0x68                ; s22=M, s23=N_gu
    R4_S_LOAD_B64        24, 0, 0x70                ; s24=K_gu, s25=W_gu_exp_stride
    R4_S_LOAD_B32        26, 0, 0x78                ; s26=Ws_gu_exp_stride
    R4_S_LOAD_B32        27, 0, 0x84                ; s27=w_table_off
    R4_S_WAIT_KMCNT      0

    ; Strip bit 31 (bf16_out flag for Phase 2) from w_table_off
    R4_S_MOV_B32_LIT     28, 0x7FFFFFFF
    R4_S_AND_B32         27, 27, 28

    ; wg_tiles_n = N_gu >> N_TILE_SHIFT
    R4_S_LSHR_B32        28, 23, R_IMM(N_TILE_SHIFT)

    ; Decompose task_id (s2) -> (slot = s29, wg_n = s30)
    R4_S_MOV_B32         29, R_IMM(0)
    R4_S_MOV_B32         30, 2
.p1_div_lp:
    R4_S_CMP_LT_U32      30, 28
    R4_S_CBRANCH_SCC1    .p1_div_done
    R4_S_SUB_CO_U32      30, 30, 28
    R4_S_ADD_CO_U32      29, 29, R_IMM(1)
    R4_S_BRANCH          .p1_div_lp
.p1_div_done:

    ; Done with Phase 1 once slot >= num_slots -> immediately enter Phase 2!
    R4_S_CMP_LT_U32      29, 74
    R4_S_CBRANCH_SCC0    .phase2_start

    ; Load e_local = local_ids[slot] (s31)
    R4_S_LSHL_B32        31, 29, R_IMM(2)
    R4_S_ADD_CO_U32      20, 20, 31
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_LOAD_B32        31, 20, 0
    R4_S_WAIT_KMCNT      0

    ; Skip dead slot (e_local < 0) — supports BOTH compacted and sparse local_ids!
    R4_S_LSHR_B32        28, 31, R_IMM(31)
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC0    .p1_next_task

    ; Preserve slot index in s72 for post-epilogue atomic signal
    R4_S_MOV_B32         72, 29

    ; Build active-token bitmask in s20
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC0    .p1_load_act_mask
    R4_S_MOV_B32_LIT     20, 0xFFFFFFFF
    R4_S_BRANCH          .p1_act_mask_done
.p1_load_act_mask:
    R4_S_SUB_CO_U32      32, 22, R_IMM(1)
    R4_S_LSHL_B32        32, 32, R_IMM(2)
    R4_S_MUL_I32         32, 32, 29
    R4_S_ADD_CO_U32      32, 32, 27
    R4_S_ADD_CO_U32      20, 20, 32
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_LOAD_B256       32, 20, 0
    R4_S_CMP_GE_U32      22, R_IMM(9)
    R4_S_CBRANCH_SCC0    .p1_act_wait_lo
    R4_S_LOAD_B256       48, 20, 32
.p1_act_wait_lo:
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     20, 0xFFFFFF00
    R4_S_MOV_B32_LIT     40, 0x7FFFFFFF
    R4_S_MOV_B32         42, R_IMM(1)
    %assign _b 0
    %rep 8
    R4_S_AND_B32         41, (32 + _b), 40
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p1_act_skip_%[_b]
    R4_S_OR_B32          20, 20, 42
.p1_act_skip_%[_b]:
    R4_S_LSHL_B32        42, 42, R_IMM(1)
    %assign _b _b + 1
    %endrep
    R4_S_CMP_GE_U32      22, R_IMM(9)
    R4_S_CBRANCH_SCC0    .p1_act_mask_done
    R4_S_MOV_B32_LIT     41, 0xFFFF00FF
    R4_S_AND_B32         20, 20, 41
    %assign _b 8
    %rep 8
    R4_S_AND_B32         41, (40 + _b), 40
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p1_act_skip_%[_b]
    R4_S_OR_B32          20, 20, 42
.p1_act_skip_%[_b]:
    %if _b < 15
    R4_S_LSHL_B32        42, 42, R_IMM(1)
    %endif
    %assign _b _b + 1
    %endrep
.p1_act_mask_done:

    ; Wave & lane decomposition from v0 = tid
    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0             ; v3 = wave_id
    R4_V_READFIRSTLANE_B32 28, 3                    ; s28 = wave_id
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row
    R4_V_AND_B32_E32     2, R_IMM(31), 0            ; v2 = lane_id
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half

    ; Per-wave column base: n_base = wg_n * N_TILE + wave_id * 32
    R4_S_LSHL_B32        27, 30, R_IMM(N_TILE_SHIFT)
    R4_S_LSHL_B32        32, 28, R_IMM(WAVE_ROW_SHIFT)
    R4_S_ADD_CO_U32      27, 27, 32
    R4_S_CMP_LT_U32      27, 23
    R4_S_CBRANCH_SCC0    .p1_next_task

    ; Advance out_fp4 += slot * M * (N_gu/2) + n_base / 2
    R4_S_LSHR_B32        64, 23, R_IMM(1)
    R4_S_MUL_I32         65, 22, 64
    R4_S_MUL_I32         65, 65, 29
    R4_S_LSHR_B32        66, 27, R_IMM(1)
    R4_S_ADD_CO_U32      4, 4, 65
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      4, 4, 66
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Advance out_scale += slot * M * (N_gu/32) + n_base / 32
    R4_S_LSHR_B32        65, 23, R_IMM(5)
    R4_S_MUL_I32         66, 22, 65
    R4_S_MUL_I32         66, 66, 29
    R4_S_LSHR_B32        67, 27, R_IMM(5)
    R4_S_ADD_CO_U32      6, 6, 66
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 67
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Row strides for K_gu: s30 = K_gu/2, s29 = K_gu/32
    R4_S_LSHR_B32        30, 24, R_IMM(1)
    R4_S_LSHR_B32        29, 24, R_IMM(5)

    ; Advance Wg_ptr & Wu_ptr
    R4_S_MUL_I32         66, 31, 25
    R4_S_MUL_I32         67, 27, 30
    R4_S_ADD_CO_U32      12, 12, 66
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 67
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 66
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 67
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)

    ; Advance Wgs_ptr & Wus_ptr
    R4_S_MUL_I32         66, 31, 26
    R4_S_MUL_I32         67, 27, 29
    R4_S_ADD_CO_U32      14, 14, 66
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 67
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 66
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 67
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)

    ; Save fp4_row_bytes (s25) and sc_row_bytes (s26) for epilogue
    R4_S_MOV_B32         25, 64
    R4_S_MOV_B32         26, 65

    ; Per-Wave 2-Stage LDS Base Addresses: s[68:69]
    R4_S_MOV_B32_LIT     67, WAVE_LDS_BYTES
    R4_S_MUL_I32         68, 28, 67                 ; s68 = wave_id * 19456
    R4_S_MOV_B32_LIT     67, STAGE_BYTES_GU
    R4_S_ADD_CO_U32      69, 68, 67                 ; s69 = s68 + 9728

    ; Build GFX1250 2D TDM Descriptors for Phase 1
    R4_S_MOV_B32_LIT     66, 0x01FFFFFF
    R4_S_MOV_B32_LIT     67, 0x80000000

    R4_S_MOV_B32         32, R_IMM(1)
    R4_S_MOV_B32         33, 68
    R4_S_MOV_B32         34, 12
    R4_S_AND_B32         35, 13, 66
    R4_S_OR_B32          35, 35, 67

    R4_S_MOV_B32         36, R_IMM(1)
    R4_S_MOV_B32         37, 68
    R4_S_MOV_B32         38, 14
    R4_S_AND_B32         39, 15, 66
    R4_S_OR_B32          39, 39, 67

    R4_S_MOV_B32         56, R_IMM(1)
    R4_S_MOV_B32         57, 68
    R4_S_MOV_B32         58, 16
    R4_S_AND_B32         59, 17, 66
    R4_S_OR_B32          59, 59, 67

    R4_S_MOV_B32         60, R_IMM(1)
    R4_S_MOV_B32         61, 68
    R4_S_MOV_B32         62, 18
    R4_S_AND_B32         63, 19, 66
    R4_S_OR_B32          63, 63, 67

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
    R4_S_MOV_B32         53, 29
    R4_S_MOV_B32         54, R_IMM(0)
    R4_S_MOV_B32         55, R_IMM(0)

    ; Per-lane A/As gmem offsets & W/Ws LDS offsets
    R4_S_SUB_CO_U32      67, 22, R_IMM(1)
    R4_V_MOV_B32_E32     9, 67
    R4_V_CMP_LT_U32_E32  67, 1
    R4_V_CNDMASK_B32_E32 9, R_VSRC(1), 9

    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 2
    R4_V_MUL_LO_U32      3, R_VSRC(9), 30
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 10
    R4_V_MUL_LO_U32      4, R_VSRC(9), 29

    R4_S_MOV_B32_LIT     67, W_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      5, R_VSRC(1), 67
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 10
    R4_V_LSHLREV_B32_E32 6, R_IMM(3), 1

    ; Constants for Phase 1 K-loop
    R4_S_MOV_B32_LIT     64, W_U_OFF
    R4_S_MOV_B32_LIT     65, WS_G_OFF
    R4_S_MOV_B32_LIT     66, WS_U_OFF
    R4_S_MOV_B32_LIT     67, 128
    R4_S_MOV_B32_LIT     28, 0x03010200

    ; Zero 32 F32 accumulators: v[48:79]
    %assign _r 48
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; Phase 1 2-Stage TDM K-Loop
    R4_S_LSHR_B32        27, 24, R_IMM(8)
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p1_k_done

    R4_S_CMP_EQ_U32      27, R_IMM(1)
    R4_S_CBRANCH_SCC0    .p1_k_multi
    ISSUE_TDM_GU_STAGE   0
    PREFETCH_A_GU_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_GU_STAGE 0, 0, 0
    R4_S_BRANCH          .p1_k_done

.p1_k_multi:
    ISSUE_TDM_GU_STAGE   0
    ISSUE_TDM_GU_STAGE   1
    R4_S_SUB_CO_U32      27, 27, R_IMM(2)

.p1_k_lp2:
    R4_S_CMP_GE_U32      27, R_IMM(2)
    R4_S_CBRANCH_SCC0    .p1_k_tail2

    PREFETCH_A_GU_KH0
    G1250_S_WAIT_TENSORCNT 6
    CONSUME_TDM_GU_STAGE 0, 4, 1

    PREFETCH_A_GU_KH0
    G1250_S_WAIT_TENSORCNT 6
    CONSUME_TDM_GU_STAGE 1, 4, 1

    R4_S_SUB_CO_U32      27, 27, R_IMM(2)
    R4_S_BRANCH          .p1_k_lp2

.p1_k_tail2:
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p1_k_tail2_0

    PREFETCH_A_GU_KH0
    G1250_S_WAIT_TENSORCNT 6
    CONSUME_TDM_GU_STAGE 0, 4, 1
    PREFETCH_A_GU_KH0
    G1250_S_WAIT_TENSORCNT 6
    CONSUME_TDM_GU_STAGE 1, 4, 0
    PREFETCH_A_GU_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_GU_STAGE 0, 0, 0
    R4_S_BRANCH          .p1_k_done

.p1_k_tail2_0:
    PREFETCH_A_GU_KH0
    G1250_S_WAIT_TENSORCNT 6
    CONSUME_TDM_GU_STAGE 0, 4, 0
    PREFETCH_A_GU_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_GU_STAGE 1, 0, 0

.p1_k_done:
    ; In-Register SwiGLU
    R4_S_MOV_B32_LIT     28, 0xBFB8AA3B             ; -log2(e)
    %assign _i 0
    %rep 8
    R4_V_MUL_F32_E32     7, 28, (48 + _i)
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     7, R_VSRC(48 + _i), 7
    R4_V_MUL_F32_E32     (48 + _i), R_VSRC(7), (56 + _i)

    R4_V_MUL_F32_E32     7, 28, (64 + _i)
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     7, R_VSRC(64 + _i), 7
    R4_V_MUL_F32_E32     (64 + _i), R_VSRC(7), (72 + _i)
    %assign _i _i + 1
    %endrep

    ; Per-Wave Zero-Barrier OCP MXFP4 Quantization (wave private [s68 .. s68+2047])
    R4_V_LSHLREV_B32_E32 16, R_IMM(10), 2
    R4_V_LSHLREV_B32_E32 17, R_IMM(2), 1
    R4_V_ADD_NC_U32_E32  16, R_VSRC(16), 17
    R4_V_ADD_NC_U32_E32  16, 68, 16

    %assign _r 0
    %rep 8
    R4_DS_STORE_B32      16, (48 + _r), (_r * 128)
    R4_DS_STORE_B32      16, (64 + _r), (_r * 128 + 64)
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_DSCNT      0

    R4_V_AND_B32_E32     17, R_IMM(31), 0           ; v17 = lane_id (0..31)
    R4_V_LSHLREV_B32_E32 19, R_IMM(2), 17
    R4_V_ADD_NC_U32_E32  19, 68, 19
    R4_V_LSHRREV_B32_E32 18, R_IMM(3), 17
    R4_V_LSHLREV_B32_E32 18, R_IMM(2), 18

    R4_S_MOV_B32_LIT     29, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     30, 254
    R4_S_MOV_B32         31, R_IMM(0)
    R4_S_MOV_B32_LIT     64, 128

.p1_ep_row_lp:
    R4_S_CMP_LT_U32      31, 22
    R4_S_CBRANCH_SCC0    .p1_tile_done

    R4_S_LSHR_B32        65, 20, 31
    R4_S_AND_B32         65, 65, R_IMM(1)
    R4_S_CMP_EQ_U32      65, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p1_ep_next_row

    R4_DS_LOAD_B32       3, 19, 0
    R4_S_WAIT_DSCNT      0

    R4_V_AND_B32_E32     4, 29, 3

    ; 5-step Wave32 XOR bpermute max-abs reduction
    R4_V_XOR_B32_E32     7, R_IMM(1), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    R4_V_XOR_B32_E32     7, R_IMM(2), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    R4_V_XOR_B32_E32     7, R_IMM(4), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    R4_V_XOR_B32_E32     7, R_IMM(8), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    R4_V_XOR_B32_E32     7, R_IMM(16), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    ; OCP MXFP4 E8M0 shared exponent
    R4_V_LSHRREV_B32_E32 10, R_IMM(23), 4
    R4_V_MOV_B32_E32     7, R_IMM(3)
    R4_V_CMP_LT_U32_E32  R_IMM(2), 10
    R4_V_CNDMASK_B32_E32 10, R_VSRC(7), 10
    R4_V_MOV_B32_E32     7, R_IMM(2)
    R4_V_SUB_NC_U32_E32  10, R_VSRC(10), 7

    R4_V_SUB_NC_U32_E32  11, 30, 10
    R4_V_LSHLREV_B32_E32 11, R_IMM(23), 11
    R4_V_MUL_F32_E32     3, R_VSRC(11), 3

    R4_V_LSHRREV_B32_E32 5, R_IMM(28), 3
    R4_V_AND_B32_E32     5, R_IMM(8), 5
    R4_V_AND_B32_E32     4, 29, 3

    R4_V_MOV_B32_E32     6, R_IMM(0)

    R4_S_MOV_B32_LIT     65, 0x3E800000             ; 0.25f
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(1)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x3F400000             ; 0.75f
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(2)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x3FA00000             ; 1.25f
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(3)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x3FE00000             ; 1.75f
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(4)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x40200000             ; 2.50f
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(5)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x40600000             ; 3.50f
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(6)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x40A00000             ; 5.00f
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(7)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_V_OR_B32_E32      6, R_VSRC(5), 6

    ; Pack 8 consecutive lanes' nibbles -> 1 u32 in lanes 0, 8, 16, 24
    R4_V_XOR_B32_E32     7, R_IMM(1), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 6
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 8, R_IMM(4), 8
    R4_V_OR_B32_E32      6, R_VSRC(6), 8

    R4_V_XOR_B32_E32     7, R_IMM(2), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 6
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 8, R_IMM(8), 8
    R4_V_OR_B32_E32      6, R_VSRC(6), 8

    R4_V_XOR_B32_E32     7, R_IMM(4), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 6
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 8, R_IMM(16), 8
    R4_V_OR_B32_E32      6, R_VSRC(6), 8

    ; Lanes 0, 8, 16, 24 store 16B packed FP4 with scope:SCOPE_DEV
    R4_V_AND_B32_E32     7, R_IMM(7), 17
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_S_AND_SAVEEXEC_B32 66, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p1_ep_skip_fp4
    R4_S_MUL_I32         67, 31, 25
    R4_V_ADD_NC_U32_E32  7, 67, 18
    G1250_GLOBAL_STORE_B32_DEV 7, 6, 4, 0
.p1_ep_skip_fp4:
    R4_S_MOV_B32         S_EXEC_LO, 66

    ; Lane 0 stores 1B e8m0 scale with scope:SCOPE_DEV
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 17
    R4_S_AND_SAVEEXEC_B32 66, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p1_ep_skip_sc
    R4_S_MUL_I32         67, 31, 26
    R4_V_MOV_B32_E32     7, 67
    G1250_GLOBAL_STORE_B8_DEV 7, 10, 6, 0
.p1_ep_skip_sc:
    R4_S_MOV_B32         S_EXEC_LO, 66

.p1_ep_next_row:
    R4_V_ADD_NC_U32_E32  19, 64, 19
    R4_S_ADD_CO_U32      31, 31, R_IMM(1)
    R4_S_BRANCH          .p1_ep_row_lp

.p1_tile_done:
    ; Ensure all SCOPE_DEV stores from this wave are globally visible at L2 before signaling!
    R4_S_WAIT_STORECNT   0

    ; Lane 0 of EVERY wave executes global_atomic_add_u32(+1, SCOPE_DEV) on slot_done_flags[slot]
    R4_S_LOAD_B64        70, 0, 0x60                ; s[70:71] = slot_done_flags
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          64, 70, 71
    R4_S_CMP_EQ_U32      64, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p1_next_task

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 17               ; Lane 0 only (v17 = lane_id)
    R4_S_AND_SAVEEXEC_B32 66, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p1_skip_flag_exec
    R4_S_LSHL_B32        67, 72, R_IMM(2)           ; s67 = slot * 4
    R4_V_MOV_B32_E32     7, 67
    R4_V_MOV_B32_E32     8, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_DEV 7, 8, 70, 0
    R4_S_WAIT_STORECNT   0
.p1_skip_flag_exec:
    R4_S_MOV_B32         S_EXEC_LO, 66

.p1_next_task:
    R4_S_MOV_B32_LIT     4, PERSIST_WGS
    R4_S_ADD_CO_U32      2, 2, 4
    R4_S_BRANCH          .p1_persist_lp

    ; ========================================================================
    ; PHASE 2: Persistent Down-Proj (3-Stage TDM, Zero-Barrier Per-Wave Poll!)
    ; Reuses each wave's OWN private 19,456 B LDS slice -> ZERO S_BARRIER!
    ; ========================================================================
.phase2_start:
%if PHASE2_REV != 0
    R4_S_MOV_B32_LIT     2, (PERSIST_WGS - 1)
    R4_S_SUB_CO_U32      2, 2, 73                   ; s2 = (PERSIST_WGS - 1) - tgid (balances GU+DN tail!)
%else
    R4_S_MOV_B32         2, 73                      ; s2 = task_id = tgid
%endif

.p2_persist_lp:
    R4_S_LOAD_B64        4,  0, 0x40                ; s[4:5]=C_base
    R4_S_LOAD_B64        6,  0, 0x00                ; s[6:7]=A_base (=mid_fp4)
    R4_S_LOAD_B64        8,  0, 0x08                ; s[8:9]=As_base (=mid_scale)
    R4_S_LOAD_B64        10, 0, 0x48                ; s[10:11]=Wd_base
    R4_S_LOAD_B64        12, 0, 0x50                ; s[12:13]=Wds_base
    R4_S_LOAD_B64        14, 0, 0x58                ; s[14:15]=local_ids
    R4_S_LOAD_B32        16, 0, 0x68                ; s16=M
    R4_S_LOAD_B32        18, 0, 0x6C                ; s18=K_dn (=N_gu)
    R4_S_LOAD_B32        17, 0, 0x70                ; s17=N_dn (=K_gu)
    R4_S_LOAD_B32        21, 0, 0x7C                ; s21=W_dn_exp_stride
    R4_S_LOAD_B64        22, 0, 0x80                ; s22=Ws_dn_exp_stride, s23=w_table_off
    R4_S_WAIT_KMCNT      0

    ; Compute A_exp_stride = M * (K_dn / 2) in s19, As_exp_stride = M * (K_dn / 32) in s20
    R4_S_LSHR_B32        19, 18, R_IMM(1)
    R4_S_MUL_I32         19, 16, 19
    R4_S_LSHR_B32        20, 18, R_IMM(5)
    R4_S_MUL_I32         20, 16, 20

    ; wg_tiles_n = N_dn >> N_TILE_SHIFT
    R4_S_LSHR_B32        24, 17, R_IMM(N_TILE_SHIFT)

    ; Decompose task_id (s2) -> (slot = s25, wg_n = s26)
    R4_S_MOV_B32         25, R_IMM(0)
    R4_S_MOV_B32         26, 2
.p2_div_lp:
    R4_S_CMP_LT_U32      26, 24
    R4_S_CBRANCH_SCC1    .p2_div_done
    R4_S_SUB_CO_U32      26, 26, 24
    R4_S_ADD_CO_U32      25, 25, R_IMM(1)
    R4_S_BRANCH          .p2_div_lp
.p2_div_done:

    ; Done with Phase 2 once slot >= num_slots!
    R4_S_CMP_LT_U32      25, 74
    R4_S_CBRANCH_SCC0    .mega_exit

    ; Load e_local = local_ids[slot] (s28)
    R4_S_LSHL_B32        27, 25, R_IMM(2)
    R4_S_ADD_CO_U32      14, 14, 27
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B32        28, 14, 0
    R4_S_WAIT_KMCNT      0

    ; Skip dead slot (e_local < 0)
    R4_S_LSHR_B32        29, 28, R_IMM(31)
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC0    .p2_next_task

    ; Extract bit 31 of w_table_off (s23) -> s3 = bf16_out (0=F32, 1=BF16)
    R4_S_LSHR_B32        3, 23, R_IMM(31)
    R4_S_MOV_B32_LIT     40, 0x7FFFFFFF
    R4_S_AND_B32         23, 23, 40

    ; Build active-token bitmask in s14
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC0    .p2_load_act_mask
    R4_S_MOV_B32_LIT     14, 0xFFFFFFFF
    R4_S_BRANCH          .p2_act_mask_done
.p2_load_act_mask:
    R4_S_SUB_CO_U32      32, 16, R_IMM(1)
    R4_S_LSHL_B32        32, 32, R_IMM(2)
    R4_S_MUL_I32         32, 32, 25
    R4_S_ADD_CO_U32      32, 32, 23
    R4_S_ADD_CO_U32      14, 14, 32
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B256       32, 14, 0
    R4_S_CMP_GE_U32      16, R_IMM(9)
    R4_S_CBRANCH_SCC0    .p2_act_wait_lo
    R4_S_LOAD_B256       48, 14, 32
.p2_act_wait_lo:
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     14, 0xFFFFFF00
    R4_S_MOV_B32_LIT     40, 0x7FFFFFFF
    R4_S_MOV_B32         42, R_IMM(1)
    %assign _b 0
    %rep 8
    R4_S_AND_B32         41, (32 + _b), 40
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p2_act_skip_%[_b]
    R4_S_OR_B32          14, 14, 42
.p2_act_skip_%[_b]:
    R4_S_LSHL_B32        42, 42, R_IMM(1)
    %assign _b _b + 1
    %endrep
    R4_S_CMP_GE_U32      16, R_IMM(9)
    R4_S_CBRANCH_SCC0    .p2_act_mask_done
    R4_S_MOV_B32_LIT     41, 0xFFFF00FF
    R4_S_AND_B32         14, 14, 41
    %assign _b 8
    %rep 8
    R4_S_AND_B32         41, (40 + _b), 40
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p2_act_skip_%[_b]
    R4_S_OR_B32          14, 14, 42
.p2_act_skip_%[_b]:
    %if _b < 15
    R4_S_LSHL_B32        42, 42, R_IMM(1)
    %endif
    %assign _b _b + 1
    %endrep
.p2_act_mask_done:

    R4_S_LSHL_B32        27, 26, R_IMM(N_TILE_SHIFT)
    R4_S_CMP_LT_U32      27, 17
    R4_S_CBRANCH_SCC0    .p2_next_task

    ; Wave & lane decomposition
    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 29, 3                    ; s29 = wave_id
    R4_V_AND_B32_E32     1, R_IMM(15), 0
    R4_V_AND_B32_E32     2, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2

    R4_S_LSHL_B32        30, 29, R_IMM(WAVE_ROW_SHIFT)
    R4_S_ADD_CO_U32      27, 27, 30                 ; s27 = n_base
    R4_S_CMP_LT_U32      27, 17
    R4_S_CBRANCH_SCC0    .p2_next_task

    ; Advance C_ptr += slot * M * N_dn * (bf16_out ? 2 : 4)
    R4_S_MUL_I32         30, 16, 17
    R4_S_SUB_CO_U32      31, R_IMM(2), 3
    R4_S_LSHL_B32        30, 30, 31
    R4_S_MUL_I32         30, 30, 25
    R4_S_ADD_CO_U32      4, 4, 30
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Advance A_ptr, As_ptr by slot * stride
    R4_S_MUL_I32         30, 25, 19
    R4_S_ADD_CO_U32      6, 6, 30
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MUL_I32         30, 25, 20
    R4_S_ADD_CO_U32      8, 8, 30
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Row strides: s30 = K_dn/2, s31 = K_dn/32
    R4_S_LSHR_B32        30, 18, R_IMM(1)
    R4_S_LSHR_B32        31, 18, R_IMM(5)

    ; Advance Wd_ptr, Wds_ptr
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

    ; Per-Wave 3-Stage LDS Base Addresses INSIDE wave's OWN private 19,456 B slice!
    ; (ZERO cross-wave LDS aliasing -> ZERO S_BARRIER between Phase 1 & Phase 2!)
    R4_S_MOV_B32_LIT     62, WAVE_LDS_BYTES
    R4_S_MUL_I32         56, 29, 62                 ; s56 = W_stage0 (wave_id * 19456)
    R4_S_MOV_B32_LIT     62, W_STAGE_BYTES
    R4_S_ADD_CO_U32      57, 56, 62                 ; s57 = W_stage1 (+4608)
    R4_S_ADD_CO_U32      58, 57, 62                 ; s58 = W_stage2 (+9216)
    R4_S_ADD_CO_U32      59, 58, 62                 ; s59 = Ws_stage0 (+13824)
    R4_S_MOV_B32_LIT     62, WS_STAGE_BYTES
    R4_S_ADD_CO_U32      60, 59, 62                 ; s60 = Ws_stage1 (+14080)
    R4_S_ADD_CO_U32      61, 60, 62                 ; s61 = Ws_stage2 (+14336)

    ; Build GFX1250 2D TDM Descriptors for Phase 2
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

    ; Phase 2 3-Stage TDM K-Loop (n_ktiles = K_dn >> 8)
    R4_S_LSHR_B32        24, 18, R_IMM(8)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p2_k_done

    R4_S_CMP_EQ_U32      24, R_IMM(1)
    R4_S_CBRANCH_SCC0    .p2_k_multi
    ISSUE_TDM_DN_STAGE   0
    ; Poll slot_done_flags[slot] >= gen_target (overlapped with TDM stage 0!)
    R4_S_LOAD_B64        64, 0, 0x60
    R4_S_LOAD_B32        66, 0, 0x88
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          67, 64, 65
    R4_S_CMP_EQ_U32      67, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p2_poll1_done
    R4_S_LSHL_B32        67, 25, R_IMM(2)
    R4_V_MOV_B32_E32     7, 67
.p2_poll1_lp:
    G1250_GLOBAL_LOAD_B32_DEV 8, 7, 64, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 67, 8
    R4_S_CMP_GE_U32      67, 66
    R4_S_CBRANCH_SCC1    .p2_poll1_inv
    G1250_S_SLEEP        POLL_SLEEP
    R4_S_BRANCH          .p2_poll1_lp
.p2_poll1_inv:
    G1250_GLOBAL_INV_CU
    R4_S_WAIT_LOADCNT    0
.p2_poll1_done:
    PREFETCH_A_DN_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_DN_STAGE 0
    R4_S_BRANCH          .p2_k_done

.p2_k_multi:
    ; Issue TDM stages 0 & 1 (Wd + Wds) BEFORE polling!
    ISSUE_TDM_DN_STAGE   0
    ISSUE_TDM_DN_STAGE   1
    R4_S_SUB_CO_U32      24, 24, R_IMM(2)

    ; Per-Wave Zero-Barrier Slot-Done Poll (overlapped with TDM stages 0 & 1!)
    R4_S_LOAD_B64        64, 0, 0x60                ; s[64:65]=slot_done_flags
    R4_S_LOAD_B32        66, 0, 0x88                ; s66=gen_target
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          67, 64, 65
    R4_S_CMP_EQ_U32      67, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p2_poll_done

    R4_S_LSHL_B32        67, 25, R_IMM(2)           ; s67 = slot * 4
    R4_V_MOV_B32_E32     7, 67
.p2_poll_lp:
    G1250_GLOBAL_LOAD_B32_DEV 8, 7, 64, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 67, 8
    R4_S_CMP_GE_U32      67, 66
    R4_S_CBRANCH_SCC1    .p2_poll_inv
    G1250_S_SLEEP        POLL_SLEEP
    R4_S_BRANCH          .p2_poll_lp
.p2_poll_inv:
    G1250_GLOBAL_INV_CU                             ; CU L0/vL1 inv only
    R4_S_WAIT_LOADCNT    0
.p2_poll_done:

.p2_k_lp3:
    R4_S_CMP_GE_U32      24, R_IMM(3)
    R4_S_CBRANCH_SCC0    .p2_k_tail3

    ISSUE_TDM_DN_STAGE   2
    PREFETCH_A_DN_KH0
    G1250_S_WAIT_TENSORCNT 4
    CONSUME_TDM_DN_STAGE 0

    ISSUE_TDM_DN_STAGE   0
    PREFETCH_A_DN_KH0
    G1250_S_WAIT_TENSORCNT 4
    CONSUME_TDM_DN_STAGE 1

    ISSUE_TDM_DN_STAGE   1
    PREFETCH_A_DN_KH0
    G1250_S_WAIT_TENSORCNT 4
    CONSUME_TDM_DN_STAGE 2

    R4_S_SUB_CO_U32      24, 24, R_IMM(3)
    R4_S_BRANCH          .p2_k_lp3

.p2_k_tail3:
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p2_k_tail3_0
    R4_S_CMP_EQ_U32      24, R_IMM(1)
    R4_S_CBRANCH_SCC1    .p2_k_tail3_1

    ISSUE_TDM_DN_STAGE   2
    PREFETCH_A_DN_KH0
    G1250_S_WAIT_TENSORCNT 4
    CONSUME_TDM_DN_STAGE 0
    ISSUE_TDM_DN_STAGE   0
    PREFETCH_A_DN_KH0
    G1250_S_WAIT_TENSORCNT 4
    CONSUME_TDM_DN_STAGE 1
    PREFETCH_A_DN_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_DN_STAGE 2
    PREFETCH_A_DN_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_DN_STAGE 0
    R4_S_BRANCH          .p2_k_done

.p2_k_tail3_1:
    ISSUE_TDM_DN_STAGE   2
    PREFETCH_A_DN_KH0
    G1250_S_WAIT_TENSORCNT 4
    CONSUME_TDM_DN_STAGE 0
    PREFETCH_A_DN_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_DN_STAGE 1
    PREFETCH_A_DN_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_DN_STAGE 2
    R4_S_BRANCH          .p2_k_done

.p2_k_tail3_0:
    PREFETCH_A_DN_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_DN_STAGE 0
    PREFETCH_A_DN_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_DN_STAGE 1

.p2_k_done:
    ; Store 2 x (16x16) tiles to C_ptr[row, col] (F32 when s3==0, BF16 when s3==1)
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2
    R4_V_MOV_B32_E32     14, 14                     ; v14 = s14 = active-token bitmask
    R4_S_CMP_EQ_U32      3, R_IMM(0)
    R4_S_CBRANCH_SCC0    .p2_ep_bf16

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
        R4_S_CBRANCH_EXECZ   .p2_skip_sub_%[_s]

        %assign _i 0
        %rep 8
            R4_V_CMP_GT_U32_E32  16, 12
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .p2_skip_st_%[_s]_%[_i]
            R4_V_LSHRREV_B32_E32 15, R_VSRC(12), 14
            R4_V_AND_B32_E32     15, R_IMM(1), 15
            R4_V_CMP_NE_U32_E32  R_IMM(0), 15
            R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .p2_skip_st_%[_s]_%[_i]
            R4_GLOBAL_STORE_B32  13, (36 + 8 * _s + _i), 4, 0
.p2_skip_st_%[_s]_%[_i]:
            R4_S_MOV_B32         S_EXEC_LO, 38
            R4_V_ADD_NC_U32_E32  12, R_IMM(1), 12
            R4_V_ADD_NC_U32_E32  13, 36, 13
            %assign _i _i + 1
        %endrep

.p2_skip_sub_%[_s]:
        R4_S_MOV_B32         S_EXEC_LO, 37
        %assign _s _s + 1
    %endrep
    R4_S_BRANCH          .p2_ep_done

.p2_ep_bf16:
    ; Zero-atomic RNE-rounded BF16 epilogue
    R4_S_LSHL_B32        36, 17, R_IMM(1)
    R4_S_MOV_B32_LIT     39, 0x00007FFF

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
        R4_V_LSHLREV_B32_E32 13, R_IMM(1), 13

        R4_V_CMP_GT_U32_E32  17, 11
        R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
        R4_S_CBRANCH_EXECZ   .p2_skip_sub_bf16_%[_s]

        %assign _i 0
        %rep 8
            R4_V_CMP_GT_U32_E32  16, 12
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .p2_skip_st_bf16_%[_s]_%[_i]
            R4_V_LSHRREV_B32_E32 15, R_VSRC(12), 14
            R4_V_AND_B32_E32     15, R_IMM(1), 15
            R4_V_CMP_NE_U32_E32  R_IMM(0), 15
            R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .p2_skip_st_bf16_%[_s]_%[_i]
            R4_V_LSHRREV_B32_E32 15, R_IMM(16), (36 + 8 * _s + _i)
            R4_V_AND_B32_E32     15, R_IMM(1), 15
            R4_V_ADD_NC_U32_E32  (36 + 8 * _s + _i), 39, (36 + 8 * _s + _i)
            R4_V_ADD_NC_U32_E32  (36 + 8 * _s + _i), R_VSRC(15), (36 + 8 * _s + _i)
            R4_V_LSHRREV_B32_E32 (36 + 8 * _s + _i), R_IMM(16), (36 + 8 * _s + _i)
            G1250_GLOBAL_STORE_B16 13, (36 + 8 * _s + _i), 4, 0
.p2_skip_st_bf16_%[_s]_%[_i]:
            R4_S_MOV_B32         S_EXEC_LO, 38
            R4_V_ADD_NC_U32_E32  12, R_IMM(1), 12
            R4_V_ADD_NC_U32_E32  13, 36, 13
            %assign _i _i + 1
        %endrep

.p2_skip_sub_bf16_%[_s]:
        R4_S_MOV_B32         S_EXEC_LO, 37
        %assign _s _s + 1
    %endrep

.p2_ep_done:
    R4_S_WAIT_STORECNT   0

    ; Race-free in-kernel Phase-2 self-reset (ZERO R4_S_BARRIER, ZERO CPU BAR writes!):
    ; Lane 0 of EVERY DN wave executes old = global_atomic_add_u32_rtn(+1, SCOPE_DEV)
    ; on dn_done[slot] (= slot_done_flags + (slot + num_slots) * 4).
    ; ONLY the single wave that gets old == (N_dn/32 - 1) zeros BOTH dn_done[slot]
    ; and gu_done[slot] (= slot_done_flags + slot * 4) with SCOPE_DEV!
    R4_S_LOAD_B64        64, 0, 0x60                ; s[64:65] = slot_done_flags
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          67, 64, 65
    R4_S_CMP_EQ_U32      67, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p2_next_task

    R4_V_AND_B32_E32     7, R_IMM(31), 0            ; v7 = lane_id (0..31)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7                ; Lane 0 only
    R4_S_AND_SAVEEXEC_B32 66, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p2_skip_self_reset

    R4_S_LSHL_B32        67, 25, R_IMM(2)           ; s67 = slot * 4 (gu_done offset)
    R4_S_ADD_CO_U32      68, 25, 74                 ; s68 = slot + num_slots
    R4_S_LSHL_B32        68, 68, R_IMM(2)           ; s68 = (slot + num_slots) * 4 (dn_done offset)
    R4_V_MOV_B32_E32     10, 67                     ; v10 = gu_done[slot] byte offset
    R4_V_MOV_B32_E32     7, 68                      ; v7 = dn_done[slot] byte offset
    R4_V_MOV_B32_E32     8, R_IMM(1)                ; v8 = 1
    G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 9, 7, 8, 64, 0
    R4_S_WAIT_LOADCNT    0                          ; wait for returning atomic old value in v9

    R4_V_READFIRSTLANE_B32 67, 9                    ; s67 = old
    R4_S_LSHR_B32        68, 17, R_IMM(5)           ; s68 = N_dn / 32 (e.g. 128)
    R4_S_SUB_CO_U32      68, 68, R_IMM(1)           ; s68 = (N_dn / 32) - 1 (e.g. 127)
    R4_S_CMP_EQ_U32      67, 68
    R4_S_CBRANCH_SCC0    .p2_skip_self_reset

    ; Last DN wave for this slot: zero BOTH dn_done[slot] and gu_done[slot] at L2!
    R4_V_MOV_B32_E32     8, R_IMM(0)
    G1250_GLOBAL_STORE_B32_DEV 7, 8, 64, 0          ; dn_done[slot] = 0
    G1250_GLOBAL_STORE_B32_DEV 10, 8, 64, 0         ; gu_done[slot] = 0
    R4_S_WAIT_STORECNT   0
.p2_skip_self_reset:
    R4_S_MOV_B32         S_EXEC_LO, 66

.p2_next_task:
    R4_S_MOV_B32_LIT     4, PERSIST_WGS
    R4_S_ADD_CO_U32      2, 2, 4
    R4_S_BRANCH          .p2_persist_lp

.mega_exit:
    R4_S_ENDPGM
