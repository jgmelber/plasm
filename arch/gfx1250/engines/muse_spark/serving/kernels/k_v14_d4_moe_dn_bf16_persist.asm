; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; d4_moe_dn_bf16_persist.asm
; D4: GFX1250 Persistent 1-Wave N_TILE=32 TILE_K=128 BF16 MoE Decode
; down_proj Kernel (F32 or Direct RNE BF16 Output, L0 & L61)
;
; 100% BIT-EXACT parity with k_prefill_moe_dn_bf16.asm:
;   - Identical sequential FP32 K-accumulation order (K=32 BF16 WMMAs)
;   - Identical F32 output (flags bit 31 == 0) AND 5-insn RNE BF16 output
;     (flags bit 31 == 1)
;   - Identical active-token masking (w_table_off = flags bits [30:0])
;   - Zero workgroup barriers (1 Wave32/WG, block_x = 32)
;
; Key D4 optimizations over k_prefill_moe_dn_bf16 (4w, N128, K64, 54 KiB LDS):
;   1. Active-only persistent grid (PERSIST_WGS=2304 = 9 WGs/CU * 256 CUs,
;      grid_x = 2304 * 32 = 73,728 threads vs 278,528 baseline): eliminates
;      ~75-85% dead-slot WG launches & launch/tail skew!
;   2. N_TILE=32 (128 tasks/slot): exact 5.0 WGs/CU at L61 (S=10) and
;      8.0 WGs/CU at L0 (S=16) -> ZERO wave quantization imbalance!
;   3. TILE_K=128 BF16 (256 B/row TDM via 0x07500000, W_LDS_ROW_STRIDE=272 B,
;      0 LDS bank conflicts) with 3-STAGE TDM pipeline:
;      LDS = 3 * 32 * 272 = 26,112 B (25.5 KiB <= 64 KiB -> 12 WGs/CU in 320 KiB!)
;      Keeps 3 full 8 KiB TDM transfers (24 KiB/wave) in flight simultaneously!
;   4. Hoisted initial TDM loads (Stages 0 & 1 fired before C/A/lane setup)
;      + native gfx1250 s_add_nc_u64 pointer advances.
;   5. Active-row-trimmed epilogue (EXEC=0xFFFF fast path for S_VALID_M <= 8
;      with immediate scalar break at _i==S_VALID_M, plus packed valid_rows
;      support in local_ids[slot] bits [15:8]).
;
; Kernarg (64 B — EXACT SAME 64 B ABI as k_prefill_moe_dn_bf16, using +0x38!):
;   +0x00: u64 C_base         (f32 or bf16[num_slots, M, N] per +0x34 bit 31)
;   +0x08: u64 A_base         (bf16[num_slots, M, K] or bf16[M, K] if A_stride==0)
;   +0x10: u64 W_base         (bf16[E_local, N, K])
;   +0x18: u64 local_ids      (i32[num_slots]; < 0 -> skip; optional valid<<8 | e_local)
;   +0x20: u32 M              (1..16)
;   +0x24: u32 N              (<= 4096, production 4096)
;   +0x28: u32 K              (multiple of 128, production 4096)
;   +0x2C: u32 A_exp_stride   (M * K * 2 or 0)
;   +0x30: u32 W_exp_stride   (N * K * 2 = 33554432 bytes/expert)
;   +0x34: u32 flags_w_off    (bit 31 = BF16 output; bits [30:0] = w_table_off)
;   +0x38: u64 meta_ptr       (ptr to u32 active_slots = meta[0])
;
; Launch:
;   block_x   = 32 (1 Wave32/WG)
;   grid_x    = PERSIST_WGS * 32 (default 2304 * 32 = 73728)
;   lds_bytes = 26112 (25.5 KiB -> 12 WGs/CU in 320 KiB LDS)
;   vgprs     = 64 (gran=3 under g16)
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifndef TDM_FLAGS
%define TDM_FLAGS           TDM_FLAG_TH_NT
%endif

%ifndef PERSIST_WGS
%define PERSIST_WGS         2304            ; 9 WGs/CU * 256 CUs (18 slots/pass, 100% resident!)
%endif

%define WAVES_PER_WG        1
%define SUBTILES            2               ; 32 cols/wave (2x 16x16 N-subtiles)
%define ROWS_PER_WAVE       32
%define N_TILE              32
%define N_TILE_SHIFT        5
%define VGPR_COUNT          64
%define MAX_SAFE_SLOTS      4096

; TILE_K = 128 BF16 = 256 B/row, 3 stages:
; TDM D1[0]: data_size=0 (u8), pad_en=1, interval=256B (enc=5), pad=16B (enc=3)
; -> B_LDS_ROW_STRIDE = 272 B (0 LDS bank conflicts!)
; B_STAGE_BYTES   = 32 * 272 = 8704 B
; LDS_TOTAL_BYTES = 3 * 8704 = 26112 B (25.5 KiB)
%define K_STAGE_W_BYTES     256
%define K_STAGE_SHIFT       7               ; 128 BF16 elements per stage
%define B_LDS_ROW_STRIDE    272
%define B_SUBTILE_BYTES     (16 * B_LDS_ROW_STRIDE)             ; 4352 B
%define B_STAGE_BYTES       (ROWS_PER_WAVE * B_LDS_ROW_STRIDE)  ; 8704 B
%define LDS_TOTAL_BYTES     (3 * B_STAGE_BYTES)                 ; 26112 B
%define TDM_B_D1_DW0        0x07500000

; High SGPRs preserved across K-loop & epilogue
%define S_WTAB_OFF          80
%define S_VALID_M           81
%define S_N_ACT             88              ; persistent across .persist_reload!

; GFX1250 16-bit global store (VFLAT op=0x19: 0xEE064000)
%macro G1250_GLOBAL_STORE_B16 4 ; vaddr, vdata, saddr, offset
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; Native GFX1250 SOP2 s_add_nc_u64 (op=0x53 -> 0xA9800000)
%macro G1250_S_ADD_NC_U64 3 ; sdst_even, ssrc0_even, ssrc1
    dd (0xA9800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; ============================================================================
; Helper Macros
; ============================================================================

; Issue 1 TILE_K=128 BF16 (256 B/row) TDM stage into stage %1 (0, 1, or 2)
; D0_B = s[32:35], D1_B = s[40:47], s[48:50] = stage_base[0..2], s[52:53] = {256, 0}
%macro ISSUE_TDM_STAGE 1 ; stage_idx
    R4_S_MOV_B32         33, (48 + (%1))            ; D0_B[1] = stage_base[stage]
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS      ; W (rem_n x 256 B -> LDS)
    G1250_S_ADD_NC_U64   34, 34, 52                 ; W_ptr += 256 (preserves bit 63)
%endmacro

; Prefetch 32 BF16 (64 B/row) of A into Bank 0 (v[8:15]) or Bank 1 (v[48:55])
%macro PREFETCH_A_KH0 0
    R4_GLOBAL_LOAD_B128  8,  3, 6, 0
    R4_GLOBAL_LOAD_B128  12, 3, 6, 16
    G1250_S_ADD_NC_U64   6,  6, R_IMM(64)
%endmacro

%macro PREFETCH_A_KH1 0
    R4_GLOBAL_LOAD_B128  48, 3, 6, 0
    R4_GLOBAL_LOAD_B128  52, 3, 6, 16
    G1250_S_ADD_NC_U64   6,  6, R_IMM(64)
%endmacro

; Consume 1 TILE_K=128 BF16 (4 x K=32 BF16 WMMAs per subtile = 8 WMMAs) stage %1.
; On entry: A[kh=0] already in flight in Bank 0 (v[8:15], loadcnt=2).
; Double-buffers A between Bank 0 (v[8:15]) and Bank 1 (v[48:55]).
; Accumulators: sub0 = v[32:39], sub1 = v[40:47].
%macro CONSUME_TDM_STAGE 1 ; stage_idx
    R4_V_ADD_NC_U32_E32  6, (48 + (%1)), 4          ; v6 = stage_base + v_B_lds_base

    ; --- kh = 0 (bytes 0..63), A in Bank 0 (v[8:15]) ---
    R4_DS_LOAD_B128      16, 6, 0
    R4_DS_LOAD_B128      20, 6, 16

    PREFETCH_A_KH1                                  ; A[kh=1] -> Bank 1 (loadcnt=4)

    R4_DS_LOAD_B128      24, 6, B_SUBTILE_BYTES
    R4_DS_LOAD_B128      28, 6, (B_SUBTILE_BYTES + 16)

    R4_S_WAIT_LOADCNT    2
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 32, 8, 16, 32

    R4_DS_LOAD_B128      16, 6, 64
    R4_DS_LOAD_B128      20, 6, 80

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 40, 8, 24, 40

    ; --- kh = 1 (bytes 64..127), A in Bank 1 (v[48:55]) ---
    R4_DS_LOAD_B128      24, 6, (B_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      28, 6, (B_SUBTILE_BYTES + 80)

    PREFETCH_A_KH0                                  ; A[kh=2] -> Bank 0 (loadcnt=4)

    R4_S_WAIT_LOADCNT    2
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 32, 48, 16, 32

    R4_DS_LOAD_B128      16, 6, 128
    R4_DS_LOAD_B128      20, 6, 144

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 40, 48, 24, 40

    ; --- kh = 2 (bytes 128..191), A in Bank 0 (v[8:15]) ---
    R4_DS_LOAD_B128      24, 6, (B_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      28, 6, (B_SUBTILE_BYTES + 144)

    PREFETCH_A_KH1                                  ; A[kh=3] -> Bank 1 (loadcnt=4)

    R4_S_WAIT_LOADCNT    2
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 32, 8, 16, 32

    R4_DS_LOAD_B128      16, 6, 192
    R4_DS_LOAD_B128      20, 6, 208

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 40, 8, 24, 40

    ; --- kh = 3 (bytes 192..255), A in Bank 1 (v[48:55]) ---
    R4_DS_LOAD_B128      24, 6, (B_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      28, 6, (B_SUBTILE_BYTES + 208)

    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 32, 48, 16, 32

    ; Wait for W[sub=1, kh=3] -> stage LDS 100% free!
    R4_S_WAIT_DSCNT      0
    G1250_V_WMMA_F32_16X16X32_BF16 40, 48, 24, 40
%endmacro

; Exact 5-insn RNE F32->BF16 (bit-exact with k_prefill_moe_dn_bf16)
; Uses v61 scratch, s39 = 0x7FFF. Overwrites vreg with BF16 u16!
%macro RNE_F32_TO_BF16 1 ; vreg
    R4_V_LSHRREV_B32_E32 61, R_IMM(16), (%1)
    R4_V_AND_B32_E32     61, R_IMM(1), 61
    R4_V_ADD_NC_U32_E32  (%1), 39, (%1)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(61), (%1)
    R4_V_LSHRREV_B32_E32 (%1), R_IMM(16), (%1)
%endmacro

; ============================================================================
; Kernel Descriptor & Entry
; ============================================================================
    dd LDS_TOTAL_BYTES                              ; +0x00: group_segment_fixed_size (LDS)
    dd 0                                            ; +0x04: private_segment_fixed_size
    dd 64                                           ; +0x08: kernarg_size
    dd 0                                            ; +0x0C: reserved
    dq 256                                          ; +0x10: kernel_code_entry_byte_offset
    times 20 db 0                                   ; +0x18..+0x2B: reserved
    dd ((((_code_end - _code_start) + 127) / 128) << 4) ; +0x2C: compute_pgm_rsrc3 (inst_pref_size)
    dd (0xE00F0000 | (((VGPR_COUNT) - 1) / 16))     ; +0x30: compute_pgm_rsrc1 (gfx1250 gran=16)
    dd (0x00000004 | 0x80)                          ; +0x34: compute_pgm_rsrc2
    dw 0x0408                                       ; +0x38: kernel_code_properties (kernarg+wave32)
    times 6 db 0                                    ; +0x3A..+0x3F: reserved
times (256 - 64) db 0
_code_start:

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = task_id = tgid
    ; Load all 64B kernargs ONCE at entry
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=C, s[6:7]=A, s[8:9]=W, s[10:11]=local_ids
    R4_S_LOAD_B256       12, 0, 32                  ; s12=M, s13=N, s14=K, s15=A_str, s16=W_str, s17=flags, s[18:19]=meta_ptr
    R4_S_WAIT_KMCNT      0

    ; Guard null meta_ptr -> exit cleanly
    R4_S_OR_B32          25, 18, 19
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC0    .meta_ptr_ok
    R4_S_ENDPGM
.meta_ptr_ok:
    R4_S_LOAD_B32        S_N_ACT, 18, 0             ; S_N_ACT = meta[0]
    R4_S_WAIT_KMCNT      0

    ; Clamp S_N_ACT <= MAX_SAFE_SLOTS (guarantees strictly bounded persistent loop)
    R4_S_MOV_B32_LIT     25, MAX_SAFE_SLOTS
    R4_S_CMP_LT_U32      S_N_ACT, 25
    R4_S_CBRANCH_SCC1    .nact_clamped
    R4_S_MOV_B32         S_N_ACT, 25
.nact_clamped:

    ; Lane decomposition ONCE at entry (v0 = tid 0..31; v1, v2 preserved across persist loop)
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row = tid & 15 (0..15)
    R4_V_AND_B32_E32     2, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half = (tid & 31) >> 4 (0..1)
    R4_S_BRANCH          .persist_iter

.persist_reload:
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_WAIT_KMCNT      0

.persist_iter:
    ; Decompose task_id -> (slot = s20, n_tile = s22) for 128 tasks/slot (N <= 4096)
    R4_S_LSHR_B32        20, 2, R_IMM(7)            ; s20 = slot = task_id >> 7
    R4_S_MOV_B32_LIT     25, 127
    R4_S_AND_B32         22, 2, 25                  ; s22 = n_tile = task_id & 127

    ; Active-only exit BEFORE reading local_ids[slot] (zero OOB reads even when n_act==0!)
    R4_S_CMP_LT_U32      20, S_N_ACT
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:

    ; Compute n_base = n_tile * 32; if n_base >= N -> skip to next persistent task
    R4_S_LSHL_B32        22, 22, R_IMM(N_TILE_SHIFT) ; s22 = n_base
    R4_S_CMP_LT_U32      22, 13
    R4_S_CBRANCH_SCC1    .nbase_ok
    R4_S_BRANCH          .persist_next
.nbase_ok:

    ; Load raw_e = local_ids[slot]
    R4_S_LSHL_B32        54, 20, R_IMM(2)
    R4_S_MOV_B32         55, R_IMM(0)               ; s55 = 0 (kept 0 across prologue u64 adds!)
    G1250_S_ADD_NC_U64   10, 10, 54
    R4_S_LOAD_B32        21, 10, 0                  ; s21 = raw_e
    R4_S_WAIT_KMCNT      0

    ; Skip slot if raw_e < 0
    R4_S_LSHR_B32        25, 21, R_IMM(31)
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .local_ok
    R4_S_BRANCH          .persist_next
.local_ok:

    ; Unpack optional valid_rows (bits [15:8]) and local_e (bits [7:0])
    R4_S_LSHR_B32        S_VALID_M, 21, R_IMM(8)
    R4_S_MOV_B32_LIT     25, 0xFF
    R4_S_AND_B32         S_VALID_M, S_VALID_M, 25
    R4_S_AND_B32         21, 21, 25                 ; s21 = e_local (0..255)
    R4_S_CMP_EQ_U32      S_VALID_M, R_IMM(0)
    R4_S_CBRANCH_SCC0    .has_packed_valid
    R4_S_MOV_B32         S_VALID_M, 12              ; default S_VALID_M = M
    R4_S_BRANCH          .valid_m_ok
.has_packed_valid:
    R4_S_CMP_LT_U32      12, S_VALID_M
    R4_S_CBRANCH_SCC0    .valid_m_ok
    R4_S_MOV_B32         S_VALID_M, 12
.valid_m_ok:

    ; Guard M > 0
    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m_nonzero
    R4_S_BRANCH          .persist_next
.m_nonzero:

    ; Extract bit 31 (bf16_out) -> s3, bits [30:0] (w_table_off) -> S_WTAB_OFF
    R4_S_LSHR_B32        3, 17, R_IMM(31)           ; s3 = 1 iff BF16 output
    R4_S_MOV_B32_LIT     25, 0x7FFFFFFF
    R4_S_AND_B32         S_WTAB_OFF, 17, 25

    ; Fire ASYNC w_table load into s[64:71] (+ s[72:79] if M>8) with ZERO wait!
    R4_S_CMP_EQ_U32      S_WTAB_OFF, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wtab_async_done
    R4_S_SUB_CO_U32      54, 12, R_IMM(1)
    R4_S_LSHL_B32        54, 54, R_IMM(2)
    R4_S_MUL_I32         54, 54, 20
    R4_S_ADD_CO_U32      54, 54, S_WTAB_OFF
    G1250_S_ADD_NC_U64   10, 10, 54                 ; s55 == 0!
    R4_S_LOAD_B256       64, 10, 0
    R4_S_CMP_GE_U32      12, R_IMM(9)
    R4_S_CBRANCH_SCC0    .wtab_async_done
    R4_S_LOAD_B256       72, 10, 32
.wtab_async_done:

    ; rem_n = min(32, N - n_base) in s30 (1..32, guarantees zero OOB W reads)
    R4_S_SUB_CO_U32      30, 13, 22
    R4_S_CMP_LT_U32      30, R_IMM(ROWS_PER_WAVE)
    R4_S_CBRANCH_SCC1    .remn_ok
    R4_S_MOV_B32         30, R_IMM(ROWS_PER_WAVE)
.remn_ok:

    ; Row stride in bytes: d_row_bytes = K * 2 (BF16)
    R4_S_LSHL_B32        24, 14, R_IMM(1)           ; s24 = K * 2

    ; Advance W_ptr += e_local * W_exp_stride + n_base * d_row_bytes (s55 == 0)
    R4_S_MUL_I32         54, 21, 16
    G1250_S_ADD_NC_U64   8, 8, 54
    R4_S_MUL_I32         54, 22, 24
    G1250_S_ADD_NC_U64   8, 8, 54

    ; 1-wave 3-stage LDS base addresses: 0, 8704, 17408
    R4_S_MOV_B32         48, R_IMM(0)
    R4_S_MOV_B32_LIT     49, B_STAGE_BYTES
    R4_S_MOV_B32_LIT     50, (2 * B_STAGE_BYTES)
    R4_S_MOV_B32_LIT     52, K_STAGE_W_BYTES        ; s52 = 256 B
    R4_S_MOV_B32         53, R_IMM(0)               ; s[52:53] = {256, 0}

    ; Build GFX1250 2D TDM Descriptor: D0_B = s[32:35], D1_B = s[40:47]
    R4_S_MOV_B32_LIT     25, 0x01FFFFFF
    R4_S_MOV_B32_LIT     26, 0x80000000

    R4_S_MOV_B32         32, R_IMM(1)
    R4_S_MOV_B32         33, 48
    R4_S_MOV_B32         34, 8
    R4_S_AND_B32         35, 9, 25
    R4_S_OR_B32          35, 35, 26

    R4_S_MOV_B32_LIT     40, TDM_B_D1_DW0
    R4_S_MOV_B32_LIT     41, (K_STAGE_W_BYTES << 16) ; tensor_dim0 = 256 B (128 BF16)
    R4_S_LSHL_B32        42, 30, R_IMM(16)           ; tensor_dim1 = rem_n (1..32)
    R4_S_MOV_B32_LIT     43, (K_STAGE_W_BYTES << 16) ; tile_dim0 = 256 B
    R4_S_MOV_B32         44, 30                      ; tile_dim1 = rem_n (1..32)
    R4_S_MOV_B32         45, 24                      ; stride = K * 2
    R4_S_MOV_B32         46, R_IMM(0)
    R4_S_MOV_B32         47, R_IMM(0)

    ; HOISTED TDM: If n_ktiles >= 2, fire Stages 0 & 1 IMMEDIATELY before C/A/lane setup!
    R4_S_LSHR_B32        23, 14, R_IMM(K_STAGE_SHIFT) ; s23 = n_ktiles = K / 128
    R4_S_CMP_GE_U32      23, R_IMM(2)
    R4_S_CBRANCH_SCC0    .no_hoist_tdm
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
.no_hoist_tdm:

    ; Advance C_ptr += slot * M * N * (bf16_out ? 2 : 4) (s55 == 0)
    R4_S_MUL_I32         54, 12, 13
    R4_S_SUB_CO_U32      25, R_IMM(2), 3            ; s25 = 2 (F32) or 1 (BF16)
    R4_S_LSHL_B32        54, 54, 25
    R4_S_MUL_I32         54, 54, 20
    G1250_S_ADD_NC_U64   4, 4, 54

    ; Advance A_ptr += slot * A_exp_stride (s55 == 0)
    R4_S_MUL_I32         54, 20, 15
    G1250_S_ADD_NC_U64   6, 6, 54

    ; Per-lane A gmem offset (m clamped to S_VALID_M - 1) and W LDS offset
    R4_S_SUB_CO_U32      25, S_VALID_M, R_IMM(1)
    R4_V_MOV_B32_E32     5, 25
    R4_V_CMP_LT_U32_E32  25, 1                      ; vcc = (S_VALID_M - 1 < lane_row)
    R4_V_CNDMASK_B32_E32 5, R_VSRC(1), 5            ; v5 = min(lane_row, S_VALID_M - 1)

    R4_V_LSHLREV_B32_E32 7, R_IMM(5), 2             ; v7 = lane_half * 32
    R4_V_MUL_LO_U32      3, R_VSRC(5), 24
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 7            ; v3 = A gmem byte offset

    R4_S_MOV_B32_LIT     25, B_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      4, R_VSRC(1), 25
    R4_V_ADD_NC_U32_E32  4, R_VSRC(4), 7            ; v4 = lane_row * 272 + lane_half * 32

    ; Zero 16 F32 accumulators (sub0 = v[32:39], sub1 = v[40:47]) while Stages 0 & 1 arrive!
    %assign _r 32
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; ========================================================================
    ; 3-Stage TDM Async DMA K-Loop (TILE_K=128 BF16, 256 B/row, ZERO barriers)
    ; ========================================================================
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
    ; Stages 0 & 1 already in flight (tensorcnt = 2)!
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

    ; rem == 2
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
    ; rem == 1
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
    ; rem == 0 (production K=4096 -> 32 = 2 + 10*3 + 0 hits this path!)
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE    0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    1

.k_done:
    ; ========================================================================
    ; Epilogue Setup: 4 VALU ops on non-WMMA v[56:63] clear ALL WMMA hazards!
    ; ========================================================================
    R4_V_LSHLREV_B32_E32 56, R_IMM(3), 2            ; v56 = row0 = 8 * lane_half
    R4_V_ADD_NC_U32_E32  57, 22, 1                  ; v57 = col0 = n_base + lane_row
    R4_V_LSHLREV_B32_E32 59, R_IMM(2), 57           ; v59 = col0 * 4 (for F32 fast path)
    R4_V_LSHLREV_B32_E32 58, R_IMM(1), 57           ; v58 = col0 * 2 (for BF16 fast path)

    ; Build active-token bitmask in s10 from already-arrived async s[64:71] (+ s[72:79])
    R4_S_CMP_EQ_U32      S_WTAB_OFF, R_IMM(0)
    R4_S_CBRANCH_SCC0    .build_act_mask
    R4_S_MOV_B32_LIT     10, 0xFFFFFFFF
    R4_S_BRANCH          .act_mask_done
.build_act_mask:
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     10, 0xFFFFFF00
    R4_S_MOV_B32_LIT     25, 0x7FFFFFFF
    R4_S_MOV_B32         27, R_IMM(1)
    %assign _b 0
    %rep 8
    R4_S_AND_B32         26, (64 + _b), 25
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .act_skip_%[_b]
    R4_S_OR_B32          10, 10, 27
.act_skip_%[_b]:
    R4_S_LSHL_B32        27, 27, R_IMM(1)
    %assign _b _b + 1
    %endrep
    R4_S_CMP_GE_U32      12, R_IMM(9)
    R4_S_CBRANCH_SCC0    .act_mask_done
    R4_S_MOV_B32_LIT     26, 0xFFFF00FF
    R4_S_AND_B32         10, 10, 26
    %assign _b 8
    %rep 8
    R4_S_AND_B32         26, (64 + _b), 25
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .act_skip_%[_b]
    R4_S_OR_B32          10, 10, 27
.act_skip_%[_b]:
    %if _b < 15
    R4_S_LSHL_B32        27, 27, R_IMM(1)
    %endif
    %assign _b _b + 1
    %endrep
.act_mask_done:

    R4_S_CMP_EQ_U32      3, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ep_bf16

    ; ========================================================================
    ; F32 Epilogue (s3 == 0)
    ; ========================================================================
    R4_S_LSHL_B32        36, 13, R_IMM(2)           ; s36 = N * 4 (F32 row stride)

    ; Fast Decode F32 Path (S_VALID_M <= 8 AND n_base + 32 <= N)
    R4_S_CMP_LT_U32      S_VALID_M, R_IMM(9)
    R4_S_CBRANCH_SCC0    .ep_f32_gen
    R4_S_ADD_CO_U32      25, 22, R_IMM(32)
    R4_S_CMP_GE_U32      13, 25
    R4_S_CBRANCH_SCC0    .ep_f32_gen

    R4_S_MOV_B32_LIT     38, 0x0000FFFF
    R4_S_AND_SAVEEXEC_B32 37, 38

    %assign _i 0
    %rep 8
        R4_S_CMP_LT_U32      R_IMM(_i), S_VALID_M
        R4_S_CBRANCH_SCC0    .ep_f32_fast8_done
        R4_S_LSHR_B32        25, 10, R_IMM(_i)
        R4_S_AND_B32         25, 25, R_IMM(1)
        R4_S_CMP_EQ_U32      25, R_IMM(0)
        R4_S_CBRANCH_SCC1    .ep_f32_fast8_next_%[_i]
        R4_GLOBAL_STORE_B32  59, (32 + _i), 4, 0
        R4_GLOBAL_STORE_B32  59, (40 + _i), 4, 64
.ep_f32_fast8_next_%[_i]:
        %if _i < 7
        R4_V_ADD_NC_U32_E32  59, 36, 59
        %endif
        %assign _i _i + 1
    %endrep

.ep_f32_fast8_done:
    R4_S_MOV_B32         S_EXEC_LO, 37
    R4_S_BRANCH          .ep_done

.ep_f32_gen:
    R4_V_MOV_B32_E32     60, 10                     ; v60 = act_mask
    %assign _s 0
    %rep 2
        %if _s == 1
            R4_V_ADD_NC_U32_E32 57, R_IMM(16), 57
        %endif

        R4_V_MOV_B32_E32     58, R_VSRC(56)         ; v58 = row = row0
        R4_V_MUL_LO_U32      59, R_VSRC(58), 13     ; row0 * N
        R4_V_ADD_NC_U32_E32  59, R_VSRC(59), 57     ; row0 * N + col
        R4_V_LSHLREV_B32_E32 59, R_IMM(2), 59       ; byte offset

        R4_V_CMP_GT_U32_E32  13, 57                 ; N > col
        R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
        R4_S_CBRANCH_EXECZ   .skip_f32_sub_%[_s]

        %assign _i 0
        %rep 8
            R4_V_CMP_GT_U32_E32  S_VALID_M, 58
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_f32_sub_%[_s]
            R4_V_LSHRREV_B32_E32 61, R_VSRC(58), 60
            R4_V_AND_B32_E32     61, R_IMM(1), 61
            R4_V_CMP_NE_U32_E32  R_IMM(0), 61
            R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_f32_st_%[_s]_%[_i]
            R4_GLOBAL_STORE_B32  59, (32 + 8 * _s + _i), 4, 0
.skip_f32_st_%[_s]_%[_i]:
            R4_S_MOV_B32         S_EXEC_LO, 38
            R4_V_ADD_NC_U32_E32  58, R_IMM(1), 58
            R4_V_ADD_NC_U32_E32  59, 36, 59
            %assign _i _i + 1
        %endrep

.skip_f32_sub_%[_s]:
        R4_S_MOV_B32         S_EXEC_LO, 37
        %assign _s _s + 1
    %endrep
    R4_S_BRANCH          .ep_done

.ep_bf16:
    ; ========================================================================
    ; Direct RNE BF16 Epilogue (s3 == 1)
    ; ========================================================================
    R4_S_LSHL_B32        36, 13, R_IMM(1)           ; s36 = N * 2 (BF16 row stride)
    R4_S_MOV_B32_LIT     39, 0x00007FFF             ; s39 = RNE rounding bias

    ; Fast Decode BF16 Path (S_VALID_M <= 8 AND n_base + 32 <= N)
    R4_S_CMP_LT_U32      S_VALID_M, R_IMM(9)
    R4_S_CBRANCH_SCC0    .ep_bf16_gen
    R4_S_ADD_CO_U32      25, 22, R_IMM(32)
    R4_S_CMP_GE_U32      13, 25
    R4_S_CBRANCH_SCC0    .ep_bf16_gen

    R4_S_MOV_B32_LIT     38, 0x0000FFFF
    R4_S_AND_SAVEEXEC_B32 37, 38

    %assign _i 0
    %rep 8
        R4_S_CMP_LT_U32      R_IMM(_i), S_VALID_M
        R4_S_CBRANCH_SCC0    .ep_bf16_fast8_done
        R4_S_LSHR_B32        25, 10, R_IMM(_i)
        R4_S_AND_B32         25, 25, R_IMM(1)
        R4_S_CMP_EQ_U32      25, R_IMM(0)
        R4_S_CBRANCH_SCC1    .ep_bf16_fast8_next_%[_i]
        RNE_F32_TO_BF16      (32 + _i)
        G1250_GLOBAL_STORE_B16 58, (32 + _i), 4, 0
        RNE_F32_TO_BF16      (40 + _i)
        G1250_GLOBAL_STORE_B16 58, (40 + _i), 4, 32
.ep_bf16_fast8_next_%[_i]:
        %if _i < 7
        R4_V_ADD_NC_U32_E32  58, 36, 58
        %endif
        %assign _i _i + 1
    %endrep

.ep_bf16_fast8_done:
    R4_S_MOV_B32         S_EXEC_LO, 37
    R4_S_BRANCH          .ep_done

.ep_bf16_gen:
    R4_V_MOV_B32_E32     60, 10
    %assign _s 0
    %rep 2
        %if _s == 1
            R4_V_ADD_NC_U32_E32 57, R_IMM(16), 57
        %endif

        R4_V_MOV_B32_E32     58, R_VSRC(56)
        R4_V_MUL_LO_U32      59, R_VSRC(58), 13
        R4_V_ADD_NC_U32_E32  59, R_VSRC(59), 57
        R4_V_LSHLREV_B32_E32 59, R_IMM(1), 59

        R4_V_CMP_GT_U32_E32  13, 57
        R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
        R4_S_CBRANCH_EXECZ   .skip_bf16_sub_%[_s]

        %assign _i 0
        %rep 8
            R4_V_CMP_GT_U32_E32  S_VALID_M, 58
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_bf16_sub_%[_s]
            R4_V_LSHRREV_B32_E32 61, R_VSRC(58), 60
            R4_V_AND_B32_E32     61, R_IMM(1), 61
            R4_V_CMP_NE_U32_E32  R_IMM(0), 61
            R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_bf16_st_%[_s]_%[_i]
            RNE_F32_TO_BF16      (32 + 8 * _s + _i)
            G1250_GLOBAL_STORE_B16 59, (32 + 8 * _s + _i), 4, 0
.skip_bf16_st_%[_s]_%[_i]:
            R4_S_MOV_B32         S_EXEC_LO, 38
            R4_V_ADD_NC_U32_E32  58, R_IMM(1), 58
            R4_V_ADD_NC_U32_E32  59, 36, 59
            %assign _i _i + 1
        %endrep

.skip_bf16_sub_%[_s]:
        R4_S_MOV_B32         S_EXEC_LO, 37
        %assign _s _s + 1
    %endrep

.ep_done:
    R4_S_WAIT_STORECNT   0
.persist_next:
    R4_S_MOV_B32_LIT     4, PERSIST_WGS
    R4_S_ADD_CO_U32      2, 2, 4
    R4_S_LSHR_B32        4, 2, R_IMM(7)             ; next_slot = task_id >> 7
    R4_S_CMP_LT_U32      4, S_N_ACT
    R4_S_CBRANCH_SCC1    .persist_reload
    R4_S_ENDPGM
_code_end:
