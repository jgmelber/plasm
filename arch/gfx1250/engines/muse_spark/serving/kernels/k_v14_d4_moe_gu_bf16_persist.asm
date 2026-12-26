; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; d4_moe_gu_bf16_persist.asm
; D4: GFX1250 Persistent 1-Wave N_TILE=32 TILE_K=128 BF16 MoE Decode
; Fused gate_proj + up_proj + In-Register SwiGLU -> RNE BF16 Output (L0 & L61)
;
; 100% BIT-EXACT parity with k_prefill_moe_gu_bf16.asm (and with
; k_cb_moe_gather_persist + k_prefill_moe_gu_bf16 when tile_tok_ids != 0):
;   - Identical sequential FP32 K-accumulation order (K=32 BF16 WMMAs)
;   - Identical 6-insn in-register SwiGLU: silu(gate) * up
;   - Identical 5-insn RNE F32 -> BF16 rounding
;   - Zero workgroup barriers (1 Wave32/WG, block_x = 32)
;
; Key D4 optimizations over k_prefill_moe_gu_bf16 (4w, N128, K64, 72 KiB LDS):
;   1. Active-only persistent grid (PERSIST_WGS=2304 = 9 WGs/CU * 256 CUs,
;      grid_x = 2304 * 32 = 73,728 threads vs 278,528 baseline): eliminates
;      ~75-85% dead-slot WG launches & launch/tail skew!
;   2. N_TILE=32 (128 tasks/slot): exact 5.0 WGs/CU at L61 (S=10) and
;      8.0 WGs/CU at L0 (S=16) -> ZERO wave quantization imbalance!
;   3. TILE_K=128 BF16 (256 B/row TDM via 0x07500000, W_LDS_ROW_STRIDE=272 B,
;      0 LDS bank conflicts): 2x wider TDM transfers, 2x fewer K-stages (32
;      vs 64), 34,816 B LDS/WG (34 KiB <= 64 KiB -> 9 WGs/CU = 2,304 resident).
;   4. Hoisted initial TDM loads (Wg0+Wu0+Wg1 before lane offset setup, Wu1
;      before acc zeroing) + native gfx1250 s_add_nc_u64 pointer advances.
;   5. Optional direct indirect-gather (tile_tok_ids != 0) eliminating
;      k_cb_moe_gather_persist (~10.9 us + 2 barriers across L0+L61).
;   6. Active-row-trimmed zero-LDS SwiGLU + RNE BF16 epilogue (EXEC=0xFFFF
;      fast path for S_VALID_M <= 8 with immediate early break at _i==S_VALID_M,
;      plus packed valid_rows support in local_ids[slot] bits [15:8]).
;
; Kernarg (80 B — strict superset of 64 B k_prefill_moe_gu_bf16 ABI):
;   +0x00: u64 out_bf16       (bf16[num_slots, M, N])
;   +0x08: u64 A_base         (bf16[num_slots, M, K] or bf16[M_total, K] if tile_tok_ids!=0)
;   +0x10: u64 Wg_base        (bf16[E_local, N, K])
;   +0x18: u64 Wu_base        (bf16[E_local, N, K])
;   +0x20: u64 local_ids      (i32[num_slots]; < 0 -> skip; optional valid<<8 | e_local)
;   +0x28: u32 M              (1..16)
;   +0x2C: u32 N              (<= 4096, production 4096)
;   +0x30: u32 K              (multiple of 128, production 4096)
;   +0x34: u32 A_exp_stride   (M * K * 2 for contiguous A, ignored when tile_tok_ids!=0)
;   +0x38: u32 W_exp_stride   (N * K * 2 = 33554432 bytes/expert)
;   +0x3C: u32 w_table_off    (0 or byte offset from local_ids to compact_w f32[slots, M])
;   +0x40: u64 meta_ptr       (ptr to u32 active_slots = meta[0])
;   +0x48: u64 tile_tok_ids   (0 = contiguous A_base; non-zero = indirect i32[slots*M])
;
; Launch:
;   block_x   = 32 (1 Wave32/WG)
;   grid_x    = PERSIST_WGS * 32 (default 2304 * 32 = 73728)
;   lds_bytes = 34816 (34 KiB -> 9 WGs/CU in 320 KiB LDS)
;   vgprs     = 80 (gran=4 under g16)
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
%define VGPR_COUNT          80
%define MAX_SAFE_SLOTS      4096

; TILE_K = 128 BF16 = 256 B/row, 2 stages, Wg + Wu:
; TDM D1[0]: data_size=0 (u8), pad_en=1, interval=256B (enc=5), pad=16B (enc=3)
; -> W_LDS_ROW_STRIDE = 272 B (0 LDS bank conflicts!)
; W_STAGE_BYTES = 32 * 272 = 8704 B
; STAGE_BYTES   = 2 * 8704 = 17408 B (Wg + Wu)
; LDS_TOTAL     = 2 * 17408 = 34816 B (34 KiB)
%define K_STAGE_W_BYTES     256
%define K_STAGE_SHIFT       7               ; 128 BF16 elements per stage
%define W_LDS_ROW_STRIDE    272
%define W_SUBTILE_BYTES     (16 * W_LDS_ROW_STRIDE)             ; 4352 B
%define W_STAGE_BYTES       (ROWS_PER_WAVE * W_LDS_ROW_STRIDE)  ; 8704 B
%define W_U_OFF             W_STAGE_BYTES                       ; 8704 B
%define STAGE_BYTES         (2 * W_STAGE_BYTES)                 ; 17408 B
%define LDS_TOTAL_BYTES     (2 * STAGE_BYTES)                   ; 34816 B
%define TDM_W_D1_DW0        0x07500000

; High SGPRs preserved across K-loop & epilogue (and persistent loop where noted)
%define S_WTAB_OFF          80
%define S_VALID_M           81
%define S_PACKED_VALID      82
%define S_TOK_VALID_MASK    83
%define S_TOK_SLOT_LO       84
%define S_TOK_SLOT_HI       85
%define S_N_ACT             88              ; persistent across .persist_reload!
%define S_TOK_LO            90              ; persistent across .persist_reload!
%define S_TOK_HI            91              ; persistent across .persist_reload!
%define S_HAS_TOK           92              ; persistent across .persist_reload!

; GFX1250 16-bit global store (VFLAT op=0x19: 0xEE064000)
%macro G1250_GLOBAL_STORE_B16 4 ; vaddr, vdata, saddr, offset
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; Native GFX1250 SOP2 s_add_nc_u64 (op=0x53 -> 0xA9800000)
; Even-aligned SGPR pairs for 64-bit operands; inline imm 0..64 zero-extends.
%macro G1250_S_ADD_NC_U64 3 ; sdst_even, ssrc0_even, ssrc1 (even SGPR pair or inline imm)
    dd (0xA9800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; ============================================================================
; Helper Macros
; ============================================================================

; Split TDM issue macros:
; D0_Wg = s[32:35], D0_Wu = s[36:39], D1_W = s[40:47],
; s[48:49] = stage_base[0..1], s50 = W_U_OFF (8704), s[52:53] = {256, 0}
%macro ISSUE_TDM_WG 1 ; stage_idx (0 or 1)
    R4_S_MOV_B32         33, (48 + (%1))            ; D0_Wg[1] = stage_base
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS      ; Wg (rem_n x 256 B -> LDS)
    G1250_S_ADD_NC_U64   34, 34, 52                 ; Wg_ptr += 256 (preserves bit 63)
%endmacro

%macro ISSUE_TDM_WU 1 ; stage_idx (0 or 1)
    R4_S_ADD_CO_U32      37, (48 + (%1)), 50        ; D0_Wu[1] = stage_base + 8704
    G1250_TENSOR_LOAD_TO_LDS 36, 40, TDM_FLAGS      ; Wu (rem_n x 256 B -> LDS)
    G1250_S_ADD_NC_U64   38, 38, 52                 ; Wu_ptr += 256 (preserves bit 63)
%endmacro

%macro ISSUE_TDM_STAGE 1 ; stage_idx
    ISSUE_TDM_WG %1
    ISSUE_TDM_WU %1
%endmacro

; Prefetch 32 BF16 (64 B/row) of A into Bank 0 (v[8:15]) or Bank 1 (v[32:39])
%macro PREFETCH_A_KH0 0
    R4_GLOBAL_LOAD_B128  8,  3, 6, 0
    R4_GLOBAL_LOAD_B128  12, 3, 6, 16
    G1250_S_ADD_NC_U64   6,  6, R_IMM(64)
%endmacro

%macro PREFETCH_A_KH1 0
    R4_GLOBAL_LOAD_B128  32, 3, 6, 0
    R4_GLOBAL_LOAD_B128  36, 3, 6, 16
    G1250_S_ADD_NC_U64   6,  6, R_IMM(64)
%endmacro

; Consume 1 TILE_K=128 BF16 (4 x K=32 BF16 WMMAs per subtile/matrix = 16 WMMAs) stage %1.
; On entry: A[kh=0] is in flight in Bank 0 (loadcnt=2), Wg[%1] has arrived, Wu[%1] needs
; s_wait_tensorcnt %2. If %3 != 0, reissues Wg[%1] and Wu[%1] as soon as each LDS half frees.
; Accumulators: gate_sub0 = v[48:55], up_sub0 = v[56:63],
;               gate_sub1 = v[64:71], up_sub1 = v[72:79].
%macro CONSUME_TDM_STAGE 3 ; stage_idx, wu_wait_cnt, reissue_flag
    R4_V_ADD_NC_U32_E32  6, (48 + (%1)), 4          ; v6 = stage_base + v_W_lds_base

    ; --- kh = 0 (bytes 0..63), A in Bank 0 (v[8:15]) ---
    R4_DS_LOAD_B128      16, 6, 0
    R4_DS_LOAD_B128      20, 6, 16

    PREFETCH_A_KH1                                  ; A[kh=1] -> Bank 1 (loadcnt=4)

    G1250_S_WAIT_TENSORCNT (%2)                     ; wait for Wu of this stage

    R4_DS_LOAD_B128      24, 6, W_U_OFF
    R4_DS_LOAD_B128      28, 6, (W_U_OFF + 16)

    R4_S_WAIT_LOADCNT    2
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 48, 8, 16, 48

    R4_DS_LOAD_B128      16, 6, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      20, 6, (W_SUBTILE_BYTES + 16)

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 56, 8, 24, 56

    R4_DS_LOAD_B128      24, 6, (W_U_OFF + W_SUBTILE_BYTES)
    R4_DS_LOAD_B128      28, 6, (W_U_OFF + W_SUBTILE_BYTES + 16)

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 64, 8, 16, 64

    R4_DS_LOAD_B128      16, 6, 64
    R4_DS_LOAD_B128      20, 6, 80

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 72, 8, 24, 72

    ; --- kh = 1 (bytes 64..127), A in Bank 1 (v[32:39]) ---
    R4_DS_LOAD_B128      24, 6, (W_U_OFF + 64)
    R4_DS_LOAD_B128      28, 6, (W_U_OFF + 80)

    PREFETCH_A_KH0                                  ; A[kh=2] -> Bank 0 (loadcnt=4)

    R4_S_WAIT_LOADCNT    2
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 48, 32, 16, 48

    R4_DS_LOAD_B128      16, 6, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      20, 6, (W_SUBTILE_BYTES + 80)

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 56, 32, 24, 56

    R4_DS_LOAD_B128      24, 6, (W_U_OFF + W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      28, 6, (W_U_OFF + W_SUBTILE_BYTES + 80)

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 64, 32, 16, 64

    R4_DS_LOAD_B128      16, 6, 128
    R4_DS_LOAD_B128      20, 6, 144

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 72, 32, 24, 72

    ; --- kh = 2 (bytes 128..191), A in Bank 0 (v[8:15]) ---
    R4_DS_LOAD_B128      24, 6, (W_U_OFF + 128)
    R4_DS_LOAD_B128      28, 6, (W_U_OFF + 144)

    PREFETCH_A_KH1                                  ; A[kh=3] -> Bank 1 (loadcnt=4)

    R4_S_WAIT_LOADCNT    2
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 48, 8, 16, 48

    R4_DS_LOAD_B128      16, 6, (W_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      20, 6, (W_SUBTILE_BYTES + 144)

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 56, 8, 24, 56

    R4_DS_LOAD_B128      24, 6, (W_U_OFF + W_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      28, 6, (W_U_OFF + W_SUBTILE_BYTES + 144)

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 64, 8, 16, 64

    R4_DS_LOAD_B128      16, 6, 192
    R4_DS_LOAD_B128      20, 6, 208

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 72, 8, 24, 72

    ; --- kh = 3 (bytes 192..255), A in Bank 1 (v[32:39]) ---
    R4_DS_LOAD_B128      24, 6, (W_U_OFF + 192)
    R4_DS_LOAD_B128      28, 6, (W_U_OFF + 208)

    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 48, 32, 16, 48

    R4_DS_LOAD_B128      16, 6, (W_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      20, 6, (W_SUBTILE_BYTES + 208)

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 56, 32, 24, 56

    R4_DS_LOAD_B128      24, 6, (W_U_OFF + W_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      28, 6, (W_U_OFF + W_SUBTILE_BYTES + 208)

    ; After S_WAIT_DSCNT 2, Wg in stage %1 is 100% FREE!
    R4_S_WAIT_DSCNT      2
%if (%3) != 0
    ISSUE_TDM_WG         %1
%endif
    G1250_V_WMMA_F32_16X16X32_BF16 64, 32, 16, 64

    ; After S_WAIT_DSCNT 0, Wu in stage %1 is 100% FREE!
    R4_S_WAIT_DSCNT      0
%if (%3) != 0
    ISSUE_TDM_WU         %1
%endif
    G1250_V_WMMA_F32_16X16X32_BF16 72, 32, 24, 72
%endmacro

; Exact 6-insn SwiGLU + 5-insn RNE F32->BF16 (bit-exact with k_prefill_moe_gu_bf16)
; Uses v7 and v46 as scratch, s28 = -log2(e), s39 = 0x7FFF. Overwrites gate_vreg with BF16 u16!
%macro SWIGLU_RNE_BF16 2 ; gate_vreg, up_vreg
    R4_V_MUL_F32_E32     7,  28, (%1)
    R4_V_EXP_F32_E32     7,  R_VSRC(7)
    R4_V_ADD_F32_E32     7,  R_F1, 7
    R4_V_RCP_F32_E32     7,  R_VSRC(7)
    R4_V_MUL_F32_E32     7,  R_VSRC(%1), 7
    R4_V_MUL_F32_E32     (%1), R_VSRC(7), (%2)
    R4_V_LSHRREV_B32_E32 46, R_IMM(16), (%1)
    R4_V_AND_B32_E32     46, R_IMM(1), 46
    R4_V_ADD_NC_U32_E32  (%1), 39, (%1)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(46), (%1)
    R4_V_LSHRREV_B32_E32 (%1), R_IMM(16), (%1)
%endmacro

; ============================================================================
; Kernel Descriptor & Entry
; ============================================================================
    dd LDS_TOTAL_BYTES                              ; +0x00: group_segment_fixed_size (LDS)
    dd 0                                            ; +0x04: private_segment_fixed_size
    dd 80                                           ; +0x08: kernarg_size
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
    ; Load all 80B kernargs ONCE at entry
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out, s[6:7]=A, s[8:9]=Wg, s[10:11]=Wu
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=local_ids, s14=M, s15=N, s16=K, s17=A_str, s18=W_str, s19=wtab_off
    R4_S_LOAD_B128       20, 0, 64                  ; s[20:21]=meta_ptr, s[22:23]=tile_tok_ids
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         S_TOK_LO, 22
    R4_S_MOV_B32         S_TOK_HI, 23
    R4_S_OR_B32          S_HAS_TOK, S_TOK_LO, S_TOK_HI

    ; Guard null meta_ptr -> exit cleanly
    R4_S_OR_B32          25, 20, 21
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC0    .meta_ptr_ok
    R4_S_ENDPGM
.meta_ptr_ok:
    R4_S_LOAD_B32        S_N_ACT, 20, 0             ; S_N_ACT = meta[0]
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
    ; Decompose task_id -> (slot = s21, n_tile = s22) for 128 tasks/slot (N <= 4096)
    R4_S_LSHR_B32        21, 2, R_IMM(7)            ; s21 = slot = task_id >> 7
    R4_S_MOV_B32_LIT     25, 127
    R4_S_AND_B32         22, 2, 25                  ; s22 = n_tile = task_id & 127

    ; Active-only exit BEFORE reading local_ids[slot] (zero OOB reads even when n_act==0!)
    R4_S_CMP_LT_U32      21, S_N_ACT
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:

    ; Compute n_base = n_tile * 32; if n_base >= N -> skip to next persistent task
    R4_S_LSHL_B32        22, 22, R_IMM(N_TILE_SHIFT) ; s22 = n_base
    R4_S_CMP_LT_U32      22, 15
    R4_S_CBRANCH_SCC1    .nbase_ok
    R4_S_BRANCH          .persist_next
.nbase_ok:

    ; Load raw_e = local_ids[slot]
    R4_S_LSHL_B32        54, 21, R_IMM(2)
    R4_S_MOV_B32         55, R_IMM(0)               ; s55 = 0 (kept 0 across prologue u64 adds!)
    G1250_S_ADD_NC_U64   12, 12, 54
    R4_S_LOAD_B32        23, 12, 0                  ; s23 = raw_e
    R4_S_WAIT_KMCNT      0

    ; Skip slot if raw_e < 0
    R4_S_LSHR_B32        25, 23, R_IMM(31)
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .local_ok
    R4_S_BRANCH          .persist_next
.local_ok:

    ; Unpack optional valid_rows (bits [15:8]) and local_e (bits [7:0])
    R4_S_LSHR_B32        S_VALID_M, 23, R_IMM(8)
    R4_S_MOV_B32_LIT     25, 0xFF
    R4_S_AND_B32         S_VALID_M, S_VALID_M, 25
    R4_S_AND_B32         23, 23, 25                 ; s23 = e_local (0..255)
    R4_S_CMP_EQ_U32      S_VALID_M, R_IMM(0)
    R4_S_CBRANCH_SCC0    .has_packed_valid
    R4_S_MOV_B32         S_PACKED_VALID, R_IMM(0)
    R4_S_MOV_B32         S_VALID_M, 14              ; default S_VALID_M = M
    R4_S_BRANCH          .valid_m_ok
.has_packed_valid:
    R4_S_MOV_B32         S_PACKED_VALID, R_IMM(1)
    ; Clamp S_VALID_M <= M
    R4_S_CMP_LT_U32      14, S_VALID_M
    R4_S_CBRANCH_SCC0    .valid_m_ok
    R4_S_MOV_B32         S_VALID_M, 14
.valid_m_ok:

    ; Guard M > 0
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m_nonzero
    R4_S_BRANCH          .persist_next
.m_nonzero:

    ; Fire ASYNC w_table load into s[64:71] (+ s[72:79] if M>8) with ZERO wait!
    R4_S_MOV_B32         S_WTAB_OFF, 19
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wtab_async_done
    R4_S_SUB_CO_U32      54, 14, R_IMM(1)           ; M - 1
    R4_S_LSHL_B32        54, 54, R_IMM(2)           ; (M - 1) * 4
    R4_S_MUL_I32         54, 54, 21                 ; slot * (M - 1) * 4
    R4_S_ADD_CO_U32      54, 54, 19                 ; w_table_off + slot * (M - 1) * 4
    G1250_S_ADD_NC_U64   12, 12, 54                 ; s55 == 0!
    R4_S_LOAD_B256       64, 12, 0
    R4_S_CMP_GE_U32      14, R_IMM(9)
    R4_S_CBRANCH_SCC0    .wtab_async_done
    R4_S_LOAD_B256       72, 12, 32
.wtab_async_done:

    ; rem_n = min(32, N - n_base) in s30 (1..32, guarantees zero OOB W reads)
    R4_S_SUB_CO_U32      30, 15, 22
    R4_S_CMP_LT_U32      30, R_IMM(ROWS_PER_WAVE)
    R4_S_CBRANCH_SCC1    .remn_ok
    R4_S_MOV_B32         30, R_IMM(ROWS_PER_WAVE)
.remn_ok:

    ; Row stride in bytes: d_row_bytes = K * 2 (BF16)
    R4_S_LSHL_B32        24, 16, R_IMM(1)           ; s24 = K * 2

    ; Advance Wg_ptr & Wu_ptr += e_local * W_exp_stride + n_base * d_row_bytes (s55 == 0)
    R4_S_MUL_I32         54, 23, 18                 ; e_local * W_exp_stride
    G1250_S_ADD_NC_U64   8,  8,  54
    G1250_S_ADD_NC_U64   10, 10, 54
    R4_S_MUL_I32         54, 22, 24                 ; n_base * K * 2
    G1250_S_ADD_NC_U64   8,  8,  54
    G1250_S_ADD_NC_U64   10, 10, 54

    ; 1-wave LDS stage bases: stage 0 = 0, stage 1 = STAGE_BYTES (17408)
    R4_S_MOV_B32         48, R_IMM(0)
    R4_S_MOV_B32_LIT     49, STAGE_BYTES
    R4_S_MOV_B32_LIT     50, W_U_OFF                ; s50 = 8704 B
    R4_S_MOV_B32_LIT     52, K_STAGE_W_BYTES        ; s52 = 256 B
    R4_S_MOV_B32         53, R_IMM(0)               ; s[52:53] = {256, 0}

    ; Build GFX1250 2D TDM Descriptors: D0_Wg=s[32:35], D0_Wu=s[36:39], D1_W=s[40:47]
    R4_S_MOV_B32_LIT     25, 0x01FFFFFF
    R4_S_MOV_B32_LIT     26, 0x80000000

    R4_S_MOV_B32         32, R_IMM(1)
    R4_S_MOV_B32         33, 48
    R4_S_MOV_B32         34, 8
    R4_S_AND_B32         35, 9, 25
    R4_S_OR_B32          35, 35, 26

    R4_S_MOV_B32         36, R_IMM(1)
    R4_S_MOV_B32         37, 48
    R4_S_MOV_B32         38, 10
    R4_S_AND_B32         39, 11, 25
    R4_S_OR_B32          39, 39, 26

    R4_S_MOV_B32_LIT     40, TDM_W_D1_DW0
    R4_S_MOV_B32_LIT     41, (K_STAGE_W_BYTES << 16) ; tensor_dim0 = 256 B (128 BF16)
    R4_S_LSHL_B32        42, 30, R_IMM(16)           ; tensor_dim1 = rem_n (1..32)
    R4_S_MOV_B32_LIT     43, (K_STAGE_W_BYTES << 16) ; tile_dim0 = 256 B
    R4_S_MOV_B32         44, 30                      ; tile_dim1 = rem_n (1..32)
    R4_S_MOV_B32         45, 24                      ; stride = K * 2
    R4_S_MOV_B32         46, R_IMM(0)
    R4_S_MOV_B32         47, R_IMM(0)

    ; Kick indirect tile_tok_ids load early (if S_HAS_TOK != 0) & check n_ktiles = K >> 7
    R4_S_LSHR_B32        23, 16, R_IMM(K_STAGE_SHIFT) ; s23 = n_ktiles = K / 128
    R4_S_CMP_GE_U32      23, R_IMM(2)
    R4_S_CBRANCH_SCC0    .no_hoist_tdm
    ; HOISTED TDM: Fire Wg0 + Wu0 + Wg1 (tensorcnt=3 == HW cap!) BEFORE out/A/lane setup!
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_WG         1
.no_hoist_tdm:

    ; Advance out_bf16 += slot * M * N * 2 (s55 == 0)
    R4_S_MUL_I32         54, 14, 15
    R4_S_LSHL_B32        54, 54, R_IMM(1)
    R4_S_MUL_I32         54, 54, 21
    G1250_S_ADD_NC_U64   4, 4, 54

    ; Per-lane A row index: either contiguous (clamped to S_VALID_M-1) or indirect via tile_tok_ids
    R4_S_CMP_EQ_U32      S_HAS_TOK, R_IMM(0)
    R4_S_CBRANCH_SCC0    .a_indirect

    ; Contiguous A: A_ptr += slot * A_exp_stride
    R4_S_MUL_I32         54, 21, 17
    G1250_S_ADD_NC_U64   6, 6, 54
    R4_S_SUB_CO_U32      25, S_VALID_M, R_IMM(1)
    R4_V_MOV_B32_E32     5, 25
    R4_V_CMP_LT_U32_E32  25, 1                      ; vcc = (S_VALID_M - 1 < lane_row)
    R4_V_CNDMASK_B32_E32 5, R_VSRC(1), 5            ; v5 = min(lane_row, S_VALID_M - 1)
    R4_S_MOV_B32_LIT     S_TOK_VALID_MASK, 0xFFFFFFFF
    R4_S_BRANCH          .a_row_ready

.a_indirect:
    ; Indirect gather: load tile_tok_ids[slot * M + min(lane_row, M - 1)]
    R4_S_MUL_I32         54, 21, 14
    R4_S_LSHL_B32        54, 54, R_IMM(2)
    G1250_S_ADD_NC_U64   S_TOK_SLOT_LO, S_TOK_LO, 54
    R4_S_SUB_CO_U32      25, 14, R_IMM(1)
    R4_V_MOV_B32_E32     5, 25
    R4_V_CMP_LT_U32_E32  25, 1
    R4_V_CNDMASK_B32_E32 5, R_VSRC(1), 5            ; v5 = min(lane_row, M - 1)
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 5             ; v5 = clamped_row * 4
    R4_GLOBAL_LOAD_B32   5, 5, S_TOK_SLOT_LO, 0
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_S_MOV_B32_LIT     25, 0x7FFFFFFF
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_LT_U32_E32  25, 5                      ; vcc_lo bit r = 1 iff tok_id[r] < 0
    R4_S_MOV_B32_LIT     25, 0xFFFFFFFF
    R4_S_XOR_B32         S_TOK_VALID_MASK, S_VCC_LO, 25 ; bit r = 1 iff tok_id[r] >= 0
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 7            ; v5 = (tok_id < 0) ? 0 : tok_id

.a_row_ready:
    R4_V_LSHLREV_B32_E32 7, R_IMM(5), 2             ; v7 = lane_half * 32
    R4_V_MUL_LO_U32      3, R_VSRC(5), 24
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 7            ; v3 = A gmem byte offset

    R4_S_MOV_B32_LIT     25, W_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      4, R_VSRC(1), 25
    R4_V_ADD_NC_U32_E32  4, R_VSRC(4), 7            ; v4 = lane_row * 272 + lane_half * 32

    ; Issue 4th TDM (Wu1) if n_ktiles >= 2, overlapped with zeroing 32 F32 accumulators!
    R4_S_CMP_GE_U32      23, R_IMM(2)
    R4_S_CBRANCH_SCC0    .zero_accs_small
    ISSUE_TDM_WU         1                          ; Wu1 -> tensorcnt = 4
.zero_accs_small:
    %assign _r 48
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; ========================================================================
    ; 2-Stage TDM Async DMA K-Loop (TILE_K=128 BF16, 256 B/row, ZERO barriers)
    ; ========================================================================
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_done

    R4_S_CMP_EQ_U32      23, R_IMM(1)
    R4_S_CBRANCH_SCC0    .k_multi
    ISSUE_TDM_STAGE      0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE    0, 0, 0
    R4_S_BRANCH          .k_done

.k_multi:
    ; Stages 0 & 1 already in flight (tensorcnt = 4)!
    R4_S_SUB_CO_U32      23, 23, R_IMM(2)

.k_lp2:
    R4_S_CMP_GE_U32      23, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_tail2

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 3
    CONSUME_TDM_STAGE    0, 2, 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 3
    CONSUME_TDM_STAGE    1, 2, 1

    R4_S_SUB_CO_U32      23, 23, R_IMM(2)
    R4_S_BRANCH          .k_lp2

.k_tail2:
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_tail2_0

    ; rem == 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 3
    CONSUME_TDM_STAGE    0, 2, 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 3
    CONSUME_TDM_STAGE    1, 2, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE    0, 0, 0
    R4_S_BRANCH          .k_done

.k_tail2_0:
    ; rem == 0 (production K=4096 -> 32 stages hits this path!)
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 3
    CONSUME_TDM_STAGE    0, 2, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE    1, 0, 0

.k_done:
    ; ========================================================================
    ; Epilogue Setup: 4+ VALU ops on non-WMMA v[40:47] clear ALL WMMA hazards!
    ; ========================================================================
    R4_V_LSHLREV_B32_E32 40, R_IMM(3), 2            ; v40 = row0 = 8 * lane_half
    R4_V_ADD_NC_U32_E32  41, 22, 1                  ; v41 = col0 = n_base + lane_row
    R4_V_MOV_B32_E32     45, S_TOK_VALID_MASK       ; v45 = tok_valid_mask
    R4_V_MOV_B32_E32     47, R_IMM(0)               ; v47 = 0 (zero constant for -1 pad)

    ; Build active-token bitmask in s12 from already-arrived async s[64:71] (+ s[72:79])
    R4_S_CMP_EQ_U32      S_WTAB_OFF, R_IMM(0)
    R4_S_CBRANCH_SCC0    .build_act_mask
    R4_S_MOV_B32_LIT     12, 0xFFFFFFFF
    R4_S_BRANCH          .act_mask_done
.build_act_mask:
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     12, 0xFFFFFF00
    R4_S_MOV_B32_LIT     25, 0x7FFFFFFF
    R4_S_MOV_B32         27, R_IMM(1)
    %assign _b 0
    %rep 8
    R4_S_AND_B32         26, (64 + _b), 25
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .act_skip_%[_b]
    R4_S_OR_B32          12, 12, 27
.act_skip_%[_b]:
    R4_S_LSHL_B32        27, 27, R_IMM(1)
    %assign _b _b + 1
    %endrep
    R4_S_CMP_GE_U32      14, R_IMM(9)
    R4_S_CBRANCH_SCC0    .act_mask_done
    R4_S_MOV_B32_LIT     26, 0xFFFF00FF
    R4_S_AND_B32         12, 12, 26
    %assign _b 8
    %rep 8
    R4_S_AND_B32         26, (64 + _b), 25
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .act_skip_%[_b]
    R4_S_OR_B32          12, 12, 27
.act_skip_%[_b]:
    %if _b < 15
    R4_S_LSHL_B32        27, 27, R_IMM(1)
    %endif
    %assign _b _b + 1
    %endrep
.act_mask_done:

    R4_S_MOV_B32_LIT     28, 0xBFB8AA3B             ; s28 = -log2(e) = -1.44269504f
    R4_S_MOV_B32_LIT     39, 0x00007FFF             ; s39 = RNE rounding bias
    R4_S_LSHL_B32        36, 15, R_IMM(1)           ; s36 = N * 2 (BF16 row stride in bytes)

    ; ========================================================================
    ; Fast Decode Epilogue (S_VALID_M <= 8 AND n_base + 32 <= N):
    ; Masks EXEC to 0x0000FFFF (lane_half==0 -> row == _i), computes SwiGLU +
    ; RNE BF16 ONLY for active rows 0..S_VALID_M-1, early-breaks immediately!
    ; ========================================================================
    R4_S_CMP_LT_U32      S_VALID_M, R_IMM(9)
    R4_S_CBRANCH_SCC0    .ep_general
    R4_S_ADD_CO_U32      25, 22, R_IMM(32)
    R4_S_CMP_GE_U32      15, 25                     ; N >= n_base + 32?
    R4_S_CBRANCH_SCC0    .ep_general

    R4_S_MOV_B32_LIT     38, 0x0000FFFF             ; lanes 0..15 only (row0 = 0)
    R4_S_AND_SAVEEXEC_B32 37, 38
    R4_V_LSHLREV_B32_E32 43, R_IMM(1), 41           ; v43 = (n_base + lane_row) * 2

    %assign _i 0
    %rep 8
        R4_S_CMP_LT_U32      R_IMM(_i), S_VALID_M
        R4_S_CBRANCH_SCC0    .ep_fast8_done
        R4_S_LSHR_B32        25, 12, R_IMM(_i)
        R4_S_AND_B32         25, 25, R_IMM(1)
        R4_S_CMP_EQ_U32      25, R_IMM(0)
        R4_S_CBRANCH_SCC1    .ep_fast8_next_%[_i]

        ; If indirect gather without packed valid_rows, zero-store rows with tok_id < 0
        R4_S_LSHR_B32        25, S_TOK_VALID_MASK, R_IMM(_i)
        R4_S_AND_B32         25, 25, R_IMM(1)
        R4_S_CMP_EQ_U32      25, R_IMM(0)
        R4_S_CBRANCH_SCC0    .ep_fast8_comp_%[_i]
        G1250_GLOBAL_STORE_B16 43, 47, 4, 0
        G1250_GLOBAL_STORE_B16 43, 47, 4, 32
        R4_S_BRANCH          .ep_fast8_next_%[_i]

.ep_fast8_comp_%[_i]:
        SWIGLU_RNE_BF16      (48 + _i), (56 + _i)
        G1250_GLOBAL_STORE_B16 43, (48 + _i), 4, 0
        SWIGLU_RNE_BF16      (64 + _i), (72 + _i)
        G1250_GLOBAL_STORE_B16 43, (64 + _i), 4, 32

.ep_fast8_next_%[_i]:
        %if _i < 7
        R4_V_ADD_NC_U32_E32  43, 36, 43
        %endif
        %assign _i _i + 1
    %endrep

.ep_fast8_done:
    R4_S_MOV_B32         S_EXEC_LO, 37
    R4_S_BRANCH          .done

.ep_general:
    ; ========================================================================
    ; General Epilogue (S_VALID_M in 9..16 OR tail N < n_base + 32):
    ; Full 16x32 SwiGLU + RNE BF16 store with active-row & col<N guards.
    ; ========================================================================
    R4_V_MOV_B32_E32     44, 12                     ; v44 = act_mask

    %assign _s 0
    %rep 2
        %if _s == 0
            %assign _gbase 48
            %assign _ubase 56
        %else
            R4_V_ADD_NC_U32_E32 41, R_IMM(16), 41   ; v41 = col += 16
            %assign _gbase 64
            %assign _ubase 72
        %endif

        R4_V_MOV_B32_E32     42, R_VSRC(40)         ; v42 = row = row0
        R4_V_MUL_LO_U32      43, R_VSRC(42), 15     ; v43 = row0 * N
        R4_V_ADD_NC_U32_E32  43, R_VSRC(43), 41     ; v43 = row0 * N + col
        R4_V_LSHLREV_B32_E32 43, R_IMM(1), 43       ; v43 = byte offset

        R4_V_CMP_GT_U32_E32  15, 41                 ; vcc = (N > col)
        R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
        R4_S_CBRANCH_EXECZ   .skip_sub_%[_s]

        %assign _i 0
        %rep 8
            R4_V_CMP_GT_U32_E32  S_VALID_M, 42      ; vcc = (S_VALID_M > row)
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_sub_%[_s]    ; monotonic row -> break!
            R4_V_LSHRREV_B32_E32 46, R_VSRC(42), 44 ; act_mask >> row
            R4_V_AND_B32_E32     46, R_IMM(1), 46
            R4_V_CMP_NE_U32_E32  R_IMM(0), 46
            R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_st_%[_s]_%[_i]

            SWIGLU_RNE_BF16      (_gbase + _i), (_ubase + _i)
            ; Zero-mask lanes whose tok_id < 0 (when S_HAS_TOK!=0 && !S_PACKED_VALID)
            R4_V_LSHRREV_B32_E32 46, R_VSRC(42), 45
            R4_V_AND_B32_E32     46, R_IMM(1), 46
            R4_V_CMP_NE_U32_E32  R_IMM(0), 46
            R4_V_CNDMASK_B32_E32 (_gbase + _i), R_VSRC(47), (_gbase + _i)
            G1250_GLOBAL_STORE_B16 43, (_gbase + _i), 4, 0
.skip_st_%[_s]_%[_i]:
            R4_S_MOV_B32         S_EXEC_LO, 38
            R4_V_ADD_NC_U32_E32  42, R_IMM(1), 42
            R4_V_ADD_NC_U32_E32  43, 36, 43
            %assign _i _i + 1
        %endrep

.skip_sub_%[_s]:
        R4_S_MOV_B32         S_EXEC_LO, 37
        %assign _s _s + 1
    %endrep

.done:
    R4_S_WAIT_STORECNT   0
.persist_next:
    R4_S_MOV_B32_LIT     4, PERSIST_WGS
    R4_S_ADD_CO_U32      2, 2, 4
    R4_S_LSHR_B32        4, 2, R_IMM(7)             ; next_slot = task_id >> 7
    R4_S_CMP_LT_U32      4, S_N_ACT
    R4_S_CBRANCH_SCC1    .persist_reload
    R4_S_ENDPGM
_code_end:
