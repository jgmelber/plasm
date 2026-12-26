; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ergo/serve/kernels/k_cb_moe_dn_mxfp4_persist_tk512_ergo.asm
; Ergo expert down projection (EP4, 64 experts/GPU): K = 4096 (expert intermediate),
; N = 8192 (hidden). Fork of muse_spark/serving/kernels/k_cb_moe_dn_mxfp4_persist_tk512.asm
; (Muse: K = 4096, N = 4096). Only the task decomposition changes: N / N_TILE =
; 8192 / 64 = 128 tasks per slot (slot = task >> 7, n_tile = task & 127, also in the
; persistent-loop exit test). K loop, scale preload, epilogue: verbatim Muse.
;
; Kernarg (96 B used of the 128 B Muse allocates) - Muse ABI, Ergo values:
; +0x00: u64 out        f32[n_slots, M_TILE, N] (bf16 when bit 31 of +0x4C set)
; +0x08: u64 A_q4       MXFP4 e2m1 [n_slots, M_TILE, K/2]   (= up kernel out_fp4)
; +0x10: u64 A_sc       e8m0      [n_slots, M_TILE, K/32]  (= up kernel out_scale)
; +0x18: u64 W          [E_local, N=8192, K/2=2048] raw checkpoint
; +0x20: u64 Ws         [E_local, 8192, 128] e8m0
; +0x28: u64 tile_local_e u32[slots]: bits 0..7 local expert, 8..15 valid rows (0 = 16),
;                        bit 31 = skip
; +0x30: u32 M_TILE     16
; +0x34: u32 N          8192
; +0x38: u32 K          4096 (enforced)
; +0x3C: u32 A slot stride bytes  16 * K/2  = 32768
; +0x40: u32 As slot stride bytes 16 * K/32 = 2048
; +0x44: u32 W expert stride  N * K/2  = 16777216
; +0x48: u32 Ws expert stride N * K/32 = 1048576
; +0x4C: u32 w_table_off | (bf16_out << 31)  (0 = no routing-weight scaling, f32 out)
; +0x50: u64 meta_ptr   meta[0] = number of active slots
; Launch: block_x = 64 (2 waves), grid = 1024 persistent workgroups (Muse: 1024*64
;         threads), lds_bytes = 43008, vgprs = 64. Task t (t += 1024): slot t>>7, n_tile t&127.
; Math: out[slot, m, n] = sum_k dequant(A)[slot, m, k] * dequant(W)[e, n, k]
;       (MXFP4: value = e2m1 * 2^(e8m0 - 127), 32-element K blocks; m < valid rows)
; ============================================================================
bits 64
%include "gfx1250_strict.inc"


%macro G1250_V_WMMA_SCALE_F32_16X16X128_FP4_AREUSE 6 ; vdst, vsrcA, vsrcB, vsrcC, vscaleA, vscaleB
    dd 0xCC352000
    dd (0x02020000 | (((256 + (%6)) & 0x1FF) << 9) | ((256 + (%5)) & 0x1FF))
    dd (0xCC336000 | ((%1) & 0xFF))
    dd (0x04000000 | (((256 + (%4)) & 0x1FF) << 18) | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%define WAVES_PER_WG    2
%define STAGES          2
%define TILE_K          512
%define SCALE_MODE      2
%define WS_PAD          0
%define TDM_FLAGS       TDM_FLAG_TH_NT
%define TDM_SCALE_FLAGS TDM_FLAG_DEFAULT
%define PERSIST_WGS     1024
%define TILE_ORDER      0
%define N_TILE          64
%define N_TILE_SHIFT    6
%define K_STAGE_W_BYTES 256
%define K_STAGE_SHIFT   9
%define W_LDS_ROW_STRIDE 272
; TDM D1[0]: data_size=0 (u8), pad_en=1, interval=256B (enc=5), pad=16B (enc=3) -> 272B row stride (0 bank conflicts!)
%define TDM_W_D1_DW0    0x07500000

%define SUBTILES        2               ; 32 cols/wave (2x 16x16 N-subtiles)
%define ROWS_PER_WAVE   32
%define WAVE_ROW_SHIFT  5
%define VGPR_COUNT      64

%define W_SUBTILE_BYTES     (16 * W_LDS_ROW_STRIDE)
%define W_STAGE_BYTES       (ROWS_PER_WAVE * W_LDS_ROW_STRIDE)
%define WS_SUBTILE_BYTES    (16 * 8)                            ; 128 B
%define WS_STAGE_BYTES      (ROWS_PER_WAVE * 8)                 ; 256 B

%define TDM_WS_D1_DW0       0x00000000

    %define WS_PRELOAD_OFF  (STAGES * W_STAGE_BYTES)
        %define WS_PRE_ROW_STRIDE   128
        %define WS_PRE_SUB_BYTES    (16 * 128)                  ; 2048 B
        %define WS_PRE_MAT_BYTES    (ROWS_PER_WAVE * 128)       ; 4096 B
        %define WS_PRE_D1_DW0       TDM_WS_D1_DW0
    %define WAVE_LDS_BYTES  (WS_PRELOAD_OFF + WS_PRE_MAT_BYTES)
    %define OPS_PER_STAGE   1

%define LDS_TOTAL_BYTES     (WAVES_PER_WG * WAVE_LDS_BYTES)

; Async w_table & persistent compaction SGPRs (all < 96, untouched by K-loop!)
; s[64:71] = async w_table[slot, 0..7]
; s[72:79] = async w_table[slot, 8..15]
%define S_ACT_LO            80
%define S_ACT_HI            81
%define S_N_ACT             82
%define S_WTAB_OFF          83
%define S_VALID_M           84

%macro G1250_GLOBAL_STORE_B16 4 ; vaddr, vdata, saddr, offset
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; ============================================================================
; Helper Macros
; ============================================================================

%macro ISSUE_TDM_STAGE 1 ; stage_idx
    R4_S_MOV_B32         33, (56 + (%1))
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS
    R4_S_ADD_CO_U32      34, 34, 62
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
%endmacro

%macro PREFETCH_A_KH0 0
    R4_GLOBAL_LOAD_B128  10, 3, 6, 0
    R4_GLOBAL_LOAD_B128  14, 3, 6, 16
    R4_GLOBAL_LOAD_B32   9,  4, 8, 0
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8, R_IMM(4)
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)
%endmacro

%macro PREFETCH_A_KH1 0
    R4_GLOBAL_LOAD_B128  52, 3, 6, 0
    R4_GLOBAL_LOAD_B128  56, 3, 6, 16
    R4_GLOBAL_LOAD_B32   60, 4, 8, 0
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8, R_IMM(4)
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)
%endmacro

%macro CONSUME_TDM_STAGE 2 ; stage_idx, reissue_flag
    R4_V_ADD_NC_U32_E32  7, (56 + (%1)), 5
    G1250_S_WAIT_ALU     0x0f9f                     ; gfx1250 hazard fix: VALU v7/v8 -> DS addr
    %define _WS0         0
    %define _WS1         WS_PRE_SUB_BYTES

    ; --- kh = 0 (bytes 0..63, scale +0) using Bank 0 (v[10..17], v9) ---
    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16
    R4_DS_LOAD_B32       34, 8, _WS0

    PREFETCH_A_KH1

    R4_DS_LOAD_B128      26, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 16)
    R4_DS_LOAD_B32       35, 8, _WS1

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  23
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4_AREUSE 36, 10, 18, 36, 9, 34
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)

    R4_DS_LOAD_B128      18, 7, 64
    R4_DS_LOAD_B128      22, 7, 80
    R4_DS_LOAD_B32       34, 8, (_WS0 + 4)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 10, 26, 44, 9, 35
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)

    ; --- kh = 1 (bytes 64..127, scale +4) using Bank 1 (v[52..59], v60) ---
    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 80)
    R4_DS_LOAD_B32       35, 8, (_WS1 + 4)

    PREFETCH_A_KH0

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 23
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4_AREUSE 36, 52, 18, 36, 60, 34
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)

    R4_DS_LOAD_B128      18, 7, 128
    R4_DS_LOAD_B128      22, 7, 144
    R4_DS_LOAD_B32       34, 8, (_WS0 + 8)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 52, 26, 44, 60, 35
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)

    ; --- kh = 2 (bytes 128..191, scale +8) using Bank 0 (v[10..17], v9) ---
    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 128)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 144)
    R4_DS_LOAD_B32       35, 8, (_WS1 + 8)

    PREFETCH_A_KH1

    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  23
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4_AREUSE 36, 10, 18, 36, 9, 34
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)

    R4_DS_LOAD_B128      18, 7, 192
    R4_DS_LOAD_B128      22, 7, 208
    R4_DS_LOAD_B32       34, 8, (_WS0 + 12)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 10, 26, 44, 9, 35
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)

    ; --- kh = 3 (bytes 192..255, scale +12) using Bank 1 (v[52..59], v60) ---
    R4_DS_LOAD_B128      26, 7, (W_SUBTILE_BYTES + 192)
    R4_DS_LOAD_B128      30, 7, (W_SUBTILE_BYTES + 208)
    R4_DS_LOAD_B32       35, 8, (_WS1 + 12)

    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 23
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4_AREUSE 36, 52, 18, 36, 60, 34

    R4_S_WAIT_DSCNT      0
%if (%2) != 0
    ISSUE_TDM_STAGE      %1
%endif
    R4_V_ADD_NC_U32_E32  8, R_IMM(16), 8
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 44, 52, 26, 44, 60, 35
%endmacro

; ============================================================================
; Kernel Descriptor & Entry
; ============================================================================
GFX1250_KERNEL_DESC 256, 96, LDS_TOTAL_BYTES, VGPR_COUNT, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = task_id = tgid
    ; Load meta_ptr (+0x50) -> S_N_ACT = meta[0] ONCE at entry!
    ; Private TP4 M16 only. Every launch must supply a valid, padded
    ; tile_local_e array for all initial slots, including n_act=0.
    R4_S_LOAD_B64        32, 0, 80
    ; Load all 80B kernargs ONCE at entry
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B128       20, 0, 64
    R4_S_WAIT_KMCNT      0

    R4_S_LOAD_B32        S_N_ACT, 32, 0
    R4_S_BRANCH          .persist_iter

.persist_reload:
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B128       20, 0, 64
    R4_S_WAIT_KMCNT      0
.persist_iter:
    R4_S_MOV_B32_LIT     25, 4096
    R4_S_CMP_EQ_U32      18, 25
    R4_S_CBRANCH_SCC0    .invalid_shape
    R4_S_LSHR_B32        25, 23, R_IMM(31)
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fixed_shape
.invalid_shape:
    R4_S_WAIT_KMCNT      0
    R4_S_ENDPGM
.fixed_shape:

    ; O(1) decompose for N=8192, N_TILE=64 -> n_tiles_N=128 (Ergo)
    R4_S_LSHR_B32        25, 2, R_IMM(7)            ; s25 = slot (0..S_N_ACT-1)
    R4_S_MOV_B32_LIT     26, 127
    R4_S_AND_B32         26, 2, 26                  ; s26 = n_tile (0..127)


    R4_S_LSHL_B32        27, 25, R_IMM(2)
    R4_S_ADD_CO_U32      14, 14, 27
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B32        28, 14, 0
    R4_S_WAIT_KMCNT      0
    ; Inactive slots exit without consuming the load or issuing token/weight reads.
    R4_S_CMP_LT_U32      25, S_N_ACT
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:

    R4_S_LSHR_B32        29, 28, R_IMM(31)
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .local_ok
    R4_S_ENDPGM
.local_ok:
    ; Unpack optional valid_rows (bits 8..15) and local_e (bits 0..7); default valid=M_TILE (16) if 0!
    R4_S_LSHR_B32        S_VALID_M, 28, R_IMM(8)
    R4_S_CMP_EQ_U32      S_VALID_M, R_IMM(0)
    R4_S_CBRANCH_SCC0    .valid_m_ok
    R4_S_MOV_B32         S_VALID_M, 16
.valid_m_ok:
    R4_S_MOV_B32_LIT     29, 0xFF
    R4_S_AND_B32         28, 28, 29
    ; Extract bf16_out (s3) and fire ASYNC w_table load into s[64:71] (+ s[72:79]) with ZERO wait!
    R4_S_LSHR_B32        3, 23, R_IMM(31)
    R4_S_MOV_B32_LIT     40, 0x7FFFFFFF
    R4_S_AND_B32         S_WTAB_OFF, 23, 40
    R4_S_CMP_EQ_U32      S_WTAB_OFF, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wtab_async_done
    R4_S_SUB_CO_U32      32, 16, R_IMM(1)
    R4_S_LSHL_B32        32, 32, R_IMM(2)
    R4_S_MUL_I32         32, 32, 25
    R4_S_ADD_CO_U32      32, 32, S_WTAB_OFF
    R4_S_ADD_CO_U32      14, 14, 32
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B256       64, 14, 0
    R4_S_CMP_GE_U32      16, R_IMM(9)
    R4_S_CBRANCH_SCC0    .wtab_async_done
    R4_S_LOAD_B256       72, 14, 32
.wtab_async_done:

    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 29, 3                    ; s29 = wave_id
    G1250_S_WAIT_ALU     0xf19f                     ; gfx1250 hazard fix: v_readfirstlane -> SALU s29
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row
    R4_V_AND_B32_E32     2, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half

    R4_S_LSHL_B32        27, 26, R_IMM(N_TILE_SHIFT)
    R4_S_LSHL_B32        30, 29, R_IMM(WAVE_ROW_SHIFT)
    R4_S_ADD_CO_U32      27, 27, 30                 ; s27 = n_base
    R4_S_CMP_LT_U32      27, 17
    R4_S_CBRANCH_SCC1    .nbase_ok
    R4_S_ENDPGM
.nbase_ok:

    R4_S_MUL_I32         30, 16, 17
    R4_S_SUB_CO_U32      31, R_IMM(2), 3
    R4_S_LSHL_B32        30, 30, 31
    R4_S_MUL_I32         30, 30, 25
    R4_S_ADD_CO_U32      4, 4, 30
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_MUL_I32         30, 25, 19
    R4_S_ADD_CO_U32      6, 6, 30
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MUL_I32         30, 25, 20
    R4_S_ADD_CO_U32      8, 8, 30
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_LSHR_B32        30, 18, R_IMM(1)
    R4_S_LSHR_B32        31, 18, R_IMM(5)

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

    R4_S_MOV_B32_LIT     62, WAVE_LDS_BYTES
    R4_S_MUL_I32         56, 29, 62
    R4_S_MOV_B32_LIT     62, W_STAGE_BYTES
    R4_S_ADD_CO_U32      57, 56, 62

    R4_S_MOV_B32_LIT     62, 0x01FFFFFF
    R4_S_MOV_B32_LIT     63, 0x80000000

    R4_S_MOV_B32         32, R_IMM(1)
    R4_S_MOV_B32         33, 56
    R4_S_MOV_B32         34, 10
    R4_S_AND_B32         35, 11, 62
    R4_S_OR_B32          35, 35, 63

    R4_S_MOV_B32         36, R_IMM(1)
    R4_S_MOV_B32         37, 56
    R4_S_MOV_B32         38, 12
    R4_S_AND_B32         39, 13, 62
    R4_S_OR_B32          39, 39, 63

    R4_S_MOV_B32_LIT     40, TDM_W_D1_DW0
    R4_S_MOV_B32_LIT     41, (K_STAGE_W_BYTES << 16)
    R4_S_MOV_B32_LIT     42, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32_LIT     43, (K_STAGE_W_BYTES << 16)
    R4_S_MOV_B32_LIT     44, ROWS_PER_WAVE
    R4_S_MOV_B32         45, 30
    R4_S_MOV_B32         46, R_IMM(0)
    R4_S_MOV_B32         47, R_IMM(0)

    R4_S_MOV_B32_LIT     48, WS_PRE_D1_DW0
    R4_S_LSHL_B32        49, 31, R_IMM(16)
    R4_S_MOV_B32_LIT     50, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32         51, 49
    R4_S_MOV_B32_LIT     52, ROWS_PER_WAVE
    R4_S_MOV_B32         53, 31
    R4_S_MOV_B32         54, R_IMM(0)
    R4_S_MOV_B32         55, R_IMM(0)

    R4_S_MOV_B32_LIT     62, WS_PRELOAD_OFF
    R4_S_ADD_CO_U32      37, 56, 62
    G1250_TENSOR_LOAD_TO_LDS 36, 48, TDM_SCALE_FLAGS

    R4_S_SUB_CO_U32      62, S_VALID_M, R_IMM(1)
    R4_V_MOV_B32_E32     9, 62
    R4_V_CMP_LT_U32_E32  62, 1
    R4_V_CNDMASK_B32_E32 9, R_VSRC(1), 9

    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 2
    R4_V_MUL_LO_U32      3, R_VSRC(9), 30
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 10
    R4_V_MUL_LO_U32      4, R_VSRC(9), 31

    R4_S_MOV_B32_LIT     62, W_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      5, R_VSRC(1), 62
    R4_V_LSHLREV_B32_E32 8, R_IMM(7), 1
    R4_V_ADD_NC_U32_E32  8, 37, 8
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 10

    R4_S_MOV_B32_LIT     62, K_STAGE_W_BYTES
    R4_S_MOV_B32_LIT     23, 0x03010200

    ; ========================================================================
    ; 2-, 3-, or 4-Stage TDM Async DMA K-Loop (issue TDM BEFORE zeroing accs!)
    ; ========================================================================
    ; Serving dispatch fixes K=4096 (16 stages at TILE_K=256, 8 stages at TILE_K=512).
    R4_S_LSHR_B32        24, 18, R_IMM(K_STAGE_SHIFT)
    ; === STAGES == 2 (TILE_K=512, K=4096 -> 8 = 2 + 3*2 + 0) ===
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    R4_S_SUB_CO_U32      24, 24, R_IMM(2)
    %assign _r 36
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep
    G1250_S_WAIT_ALU     0x0f9f                     ; gfx1250 hazard fix: VALU v3/v4/v5/v8 -> VMEM/DS

.k_lp2:
    R4_S_CMP_GE_U32      24, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_tail2_0

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
    CONSUME_TDM_STAGE    0, 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
    CONSUME_TDM_STAGE    1, 1

    R4_S_SUB_CO_U32      24, 24, R_IMM(2)
    R4_S_BRANCH          .k_lp2

.k_tail2_0:
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT OPS_PER_STAGE
    CONSUME_TDM_STAGE    0, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    1, 0


.k_done:
    ; Build active-token bitmask in s14 from already-arrived s[64:71] (+ s[72:79])!
    R4_S_CMP_EQ_U32      S_WTAB_OFF, R_IMM(0)
    R4_S_CBRANCH_SCC0    .build_act_mask
    R4_S_MOV_B32_LIT     14, 0xFFFFFFFF
    R4_S_BRANCH          .act_mask_done
.build_act_mask:
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     14, 0xFFFFFF00
    R4_S_MOV_B32_LIT     40, 0x7FFFFFFF
    R4_S_MOV_B32         42, R_IMM(1)
    %assign _b 0
    %rep 8
    R4_S_AND_B32         41, (64 + _b), 40
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .act_skip_%[_b]
    R4_S_OR_B32          14, 14, 42
.act_skip_%[_b]:
    R4_S_LSHL_B32        42, 42, R_IMM(1)
    %assign _b _b + 1
    %endrep
    R4_S_CMP_GE_U32      16, R_IMM(9)
    R4_S_CBRANCH_SCC0    .act_mask_done
    R4_S_MOV_B32_LIT     41, 0xFFFF00FF
    R4_S_AND_B32         14, 14, 41
    %assign _b 8
    %rep 8
    R4_S_AND_B32         41, (64 + _b), 40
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

    ; ========================================================================
    ; Store 2 x (16x16) tiles to C_ptr[row, col] (F32 when s3==0)
    ; ========================================================================
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2
    R4_V_MOV_B32_E32     14, 14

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
            R4_V_CMP_GT_U32_E32  S_VALID_M, 12
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_st_%[_s]_%[_i]
            R4_V_LSHRREV_B32_E32 15, R_VSRC(12), 14
            R4_V_AND_B32_E32     15, R_IMM(1), 15
            R4_V_CMP_NE_U32_E32  R_IMM(0), 15
            R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_st_%[_s]_%[_i]
            G1250_S_WAIT_ALU     0x0f9f             ; gfx1250 hazard fix: VALU v13/acc -> VMEM store
            R4_GLOBAL_STORE_B32  13, (36 + 8 * _s + _i), 4, 0
            G1250_S_WAIT_ALU     0xff83             ; gfx1250 hazard fix: store read v13 before increment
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
.ep_done:
    R4_S_WAIT_STORECNT   0
    R4_S_MOV_B32_LIT     4, PERSIST_WGS
    R4_S_ADD_CO_U32      2, 2, 4
    ; Use the same slot divisor as .persist_iter (8192 / N_TILE tasks per slot).
    R4_S_LSHR_B32        4, 2, R_IMM(7)
    R4_S_CMP_LT_U32      4, S_N_ACT
    R4_S_CBRANCH_SCC1    .persist_reload
    R4_S_ENDPGM

    ; Instruction-prefetch guard: 16 KB of s_nop past the end of code.
    times 4096 dd 0xBF800000
