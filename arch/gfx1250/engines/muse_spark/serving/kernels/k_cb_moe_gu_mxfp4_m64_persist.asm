; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_moe_gu_mxfp4_m64_persist.asm  (persistent M_TILE=64 MXFP4 gate+up projection)
;   M_TILE=64 (Agent C item 3: 4 M-subtiles/wave above 32 valid rows; m32/m16 paths unchanged) Persistent Active-Only High-BW Grouped MoE MXFP4
;   Gate+Up+SwiGLU + In-Epilogue OCP MXFP4 Quant Kernel
;   (2x MXFP4 weight reuse per tile -> ~34% less HBM4 weight traffic at c=32/64!)
;   Target: gfx1250 ( Wave32, 2 waves/WG, N_TILE=64, SCALE_MODE=2, STAGES=2)
;   100% identical 112B kernarg ABI to k_cb_moe_gu_mxfp4_persist.asm!
;   [atdm] A via TDM into a WG-shared LDS ring (one s_barrier per K stage + one per item), ds_load A fragments
;   Launch: block_x = 64, grid_x = 384 * 64, lds_bytes = 79872, vgprs = 256
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; One group of eight normalized values becomes one dword, low column first.
; Scratch v40:47 = magnitudes, v48:55 = codes, v56:63 = shifted signs.
; s29 = abs mask, s40 = .25, s41 = .75, s42 = -0x3ee00001, v11 = inverse scale.
; FP32 magnitudes 1.25, 1.75, 2.5, 3.5, 5 have encodings 0x00400000 apart.
; Add the bias modulo 2^32, then shift and clamp. Each tie keeps the lower
; code. Ordered compares resolve the bottom two intervals and NaNs.
%macro GU_PACK_FP4_8 2                    ; dst, first input VGPR (consumed)
    %assign %%j 0
    %rep 8
        R4_V_MUL_F32_E32     (%2 + %%j), R_VSRC(11), (%2 + %%j)
        %assign %%j %%j + 1
    %endrep
    %assign %%j 0
    %rep 8
        R4_V_AND_B32_E32     (40 + %%j), 29, (%2 + %%j)
        R4_V_LSHRREV_B32_E32 (56 + %%j), R_IMM(28), (%2 + %%j)
        %assign %%j %%j + 1
    %endrep
    %assign %%j 0
    %rep 8
        R4_V_ADD_NC_U32_E32  (48 + %%j), 42, (40 + %%j)
        %assign %%j %%j + 1
    %endrep
    %assign %%j 0
    %rep 8
        R4_V_LSHRREV_B32_E32 (48 + %%j), R_IMM(22), (48 + %%j)
        %assign %%j %%j + 1
    %endrep
    %assign %%j 0
    %rep 8
        ; v_med3_u32 code, 2, 7, code
        dd (0xD6210000 | (48 + %%j))
        dd ((R_VSRC(48 + %%j) << 18) | (R_IMM(7) << 9) | R_IMM(2))
        %assign %%j %%j + 1
    %endrep
    %assign %%j 0
    %rep 8
        R4_V_CMP_LT_F32_E32  41, (40 + %%j)
        R4_V_CNDMASK_B32_E32 (48 + %%j), R_IMM(1), (48 + %%j)
        R4_V_CMP_LT_F32_E32  40, (40 + %%j)
        R4_V_CNDMASK_B32_E32 (48 + %%j), R_IMM(0), (48 + %%j)
        %assign %%j %%j + 1
    %endrep
    %assign %%j 0
    %rep 8
        ; v_and_or_b32 code, sign, 8, code
        dd (0xD6570000 | (48 + %%j))
        dd ((R_VSRC(48 + %%j) << 18) | (R_IMM(8) << 9) | R_VSRC(56 + %%j))
        %assign %%j %%j + 1
    %endrep

    ; Combine adjacent nibbles, then bytes, then halves.
    %assign %%width 1
    %rep 3
        %assign %%j 0
        %rep (4 / %%width)
            %if %%width == 4
                %assign %%dest %1
            %else
                %assign %%dest (48 + %%j)
            %endif
            ; v_lshl_or_b32 dest, higher, shift, lower
            dd (0xD6560000 | %%dest)
            dd ((R_VSRC(48 + %%j) << 18) | (R_IMM(4 * %%width) << 9) | R_VSRC(48 + %%j + %%width))
            %assign %%j (%%j + 2 * %%width)
        %endrep
        %assign %%width (%%width * 2)
    %endrep
%endmacro

%define TDM_FLAGS           TDM_FLAG_DEFAULT
%define TDM_SCALE_FLAGS     TDM_FLAG_DEFAULT
%define WAVES_PER_WG        2
%define STAGES              2
%define PERSIST_WGS         384             ; [atdm] 4 WG/CU at LDS 79872 (was 576)

%define N_TILE              64
%define N_TILE_SHIFT        6
%define SUBTILES            2               ; 32 cols/wave = 1 exact MXFP4 g=32 block
%define ROWS_PER_WAVE       32
%define WAVE_ROW_SHIFT      5
%define VGPR_COUNT          256

%define W_LDS_ROW_STRIDE    144
%define W_SUBTILE_BYTES     (16 * W_LDS_ROW_STRIDE)             ; 2304 B
%define W_STAGE_BYTES       (ROWS_PER_WAVE * W_LDS_ROW_STRIDE)  ; 4608 B
%define W_U_OFF             W_STAGE_BYTES                       ; 4608 B

%define STAGE_BYTES         (2 * W_STAGE_BYTES)                 ; 9216 B
%define WS_PRELOAD_OFF      (STAGES * STAGE_BYTES)              ; 18432 B
%define WS_PRE_SUB_BYTES    (16 * 128)                          ; 2048 B
%define WS_PRE_MAT_BYTES    (ROWS_PER_WAVE * 128)               ; 4096 B
%define WAVE_LDS_BYTES      (WS_PRELOAD_OFF + 2 * WS_PRE_MAT_BYTES) ; 26624 B
%define A_LDS_OFF           (WAVES_PER_WG * WAVE_LDS_BYTES)     ; [atdm] 53248: WG-shared A ring, 2 x 64 rows x 144 B
%define A_BUF_BYTES         (64 * W_LDS_ROW_STRIDE)             ; [atdm] 9216
%define A_BUF_OFF(b)        ((b) * A_BUF_BYTES)
%define AS_LDS_OFF          (A_LDS_OFF + 2 * A_BUF_BYTES)       ; [atdm] 71680: A scales, 64 rows x 128 B (K = 4096)
%define LDS_TOTAL_BYTES     (AS_LDS_OFF + 64 * 128)             ; [atdm] 79872 B
%define OPS_PER_STAGE       2
%define OPS_HALF_STAGE      1

%define TDM_W_D1_DW0        0x07100000
%define TDM_WS_D1_DW0       0x00000000

%define S_N_ACT             90
%define S_WTAB_OFF          91

%macro G1250_GLOBAL_STORE_B8 4      ; vaddr, vdata, saddr, offset
    dd (0xEE060000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro


%define EP_RS               144

; The preceding matrix stage has consumed v36:43. Run eight independent
; SwiGLU chains in parallel while keeping each lane's FP32 operation order.
; %1 is the first gate register. The corresponding up values start at %1 + 8.
%macro GU_SWIGLU_8 1
    %assign %%i 0
    %rep 8
        R4_V_MUL_F32_E32     (36 + %%i), 28, (%1 + %%i)
        %assign %%i %%i + 1
    %endrep
    %assign %%i 0
    %rep 8
        R4_V_EXP_F32_E32     (36 + %%i), R_VSRC(36 + %%i)
        %assign %%i %%i + 1
    %endrep
    %assign %%i 0
    %rep 8
        R4_V_ADD_F32_E32     (36 + %%i), R_F1, (36 + %%i)
        %assign %%i %%i + 1
    %endrep
    %assign %%i 0
    %rep 8
        R4_V_RCP_F32_E32     (36 + %%i), R_VSRC(36 + %%i)
        %assign %%i %%i + 1
    %endrep
    %assign %%i 0
    %rep 8
        R4_V_MUL_F32_E32     (36 + %%i), R_VSRC(%1 + %%i), (36 + %%i)
        %assign %%i %%i + 1
    %endrep
    %assign %%i 0
    %rep 8
        R4_V_MUL_F32_E32     (%1 + %%i), R_VSRC(36 + %%i), (%1 + 8 + %%i)
        %assign %%i %%i + 1
    %endrep
%endmacro

; EP2_ROWS_PASS row0 : lane l quantizes row (row0 + l) of the 32-col wave tile (if < valid_rows) from the LDS buffer at s68.
;   Same ops as the old per-row loop: amax via v_max_num over |x|; e = max(amax_exp,3) - 2; x * 2^(127-e); FP4 code = #thresholds < |x|
%macro EP2_ROWS_PASS 1
    R4_S_WAIT_DSCNT      0
    R4_V_AND_B32_E32     17, R_IMM(31), 0
%if (%1) != 0
    R4_V_ADD_NC_U32_E32  17, R_IMM(%1), 17
%endif
    R4_V_CMP_GT_U32_E32  S_WTAB_OFF, 17             ; vcc = row < valid_rows
    R4_S_AND_SAVEEXEC_B32 66, S_VCC_LO
    R4_S_CBRANCH_EXECZ   %%skip
    R4_S_MOV_B32_LIT     29, EP_RS
    R4_V_MUL_LO_U32      19, R_VSRC(17), 29
    R4_V_ADD_NC_U32_E32  19, 68, 19
    %assign _j 0
    %rep 8
    R4_DS_LOAD_B128      (64 + 4 * _j), 19, (_j * 16)
    %assign _j _j + 1
    %endrep
    R4_S_MOV_B32_LIT     29, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     30, 254
    R4_S_MOV_B32_LIT     40, 0x3E800000
    R4_S_MOV_B32_LIT     41, 0x3F400000
    R4_S_MOV_B32_LIT     42, 0xC11FFFFF
    R4_V_MUL_LO_U32      20, R_VSRC(17), 25         ; row * N/2
    R4_V_MUL_LO_U32      21, R_VSRC(17), 26         ; row * N/32
    R4_S_WAIT_DSCNT      0
    R4_V_AND_B32_E32     96, 29, 64
    %assign _j 1
    %rep 31
    R4_V_AND_B32_E32     97, 29, (64 + _j)
    R4_V_MAX_NUM_F32_E32 96, R_VSRC(96), 97
    %assign _j _j + 1
    %endrep
    R4_V_LSHRREV_B32_E32 10, R_IMM(23), 96
    R4_V_MOV_B32_E32     7, R_IMM(3)
    R4_V_CMP_LT_U32_E32  R_IMM(2), 10
    R4_V_CNDMASK_B32_E32 10, R_VSRC(7), 10
    R4_V_MOV_B32_E32     7, R_IMM(2)
    R4_V_SUB_NC_U32_E32  10, R_VSRC(10), 7
    R4_V_SUB_NC_U32_E32  11, 30, 10
    R4_V_LSHLREV_B32_E32 11, R_IMM(23), 11
    GU_PACK_FP4_8        108, 64
    GU_PACK_FP4_8        109, 72
    GU_PACK_FP4_8        110, 80
    GU_PACK_FP4_8        111, 88
    R4_GLOBAL_STORE_B32  20, 108, 4, 0
    R4_GLOBAL_STORE_B32  20, 109, 4, 4
    R4_GLOBAL_STORE_B32  20, 110, 4, 8
    R4_GLOBAL_STORE_B32  20, 111, 4, 12
    G1250_GLOBAL_STORE_B8 21, 10, 6, 0
%%skip:
    R4_S_MOV_B32         S_EXEC_LO, 66
%endmacro

%macro ISSUE_TDM_WG 1 ; stage_idx
    R4_S_MOV_B32         33, (68 + (%1))
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS
    R4_S_ADD_CO_U32      34, 34, 67
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
%endmacro

%macro ISSUE_TDM_WU 1 ; stage_idx
    R4_S_ADD_CO_U32      57, (68 + (%1)), 64
    G1250_TENSOR_LOAD_TO_LDS 56, 40, TDM_FLAGS
    R4_S_ADD_CO_U32      58, 58, 67
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)
%endmacro

; [atdm] A stage -> WG-shared ring buffer %1: this wave's R rows (s96 = R, s99 = R << 16), D0 in s92:95, dest s97/s98.
;   Reuses the weight D1 (s40..47: 128 B rows, 144 B LDS pitch, row stride K/2 = the A row stride) with rows = R.
%macro ISSUE_A 1
    R4_S_MOV_B32         93, (97 + (%1))
    R4_S_MOV_B32         42, 99
    R4_S_MOV_B32         44, 96
    G1250_TENSOR_LOAD_TO_LDS 92, 40, TDM_FLAGS
    R4_S_MOV_B32_LIT     42, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32         44, R_IMM(ROWS_PER_WAVE)
    R4_S_ADD_CO_U32      94, 94, 67
    R4_S_ADD_CO_CI_U32   95, 95, R_IMM(0)
%endmacro

; [atdm] start of every consume: own A stage t complete (<= 2 pending = the next weight stage; 0 at the last stage), barrier
;   (all waves' rows of A stage t are in LDS and every wave is done with stage t-1: each consume ends with s_wait_dscnt 0),
;   then A stage t+1 goes into the other buffer.
%macro A_SYNC 2 ; stage_idx, wu_wait_cnt
    G1250_S_WAIT_TENSORCNT (((%2) != 0) * 2)
    R4_S_BARRIER
%if (%2) != 0
    ISSUE_A (1 - (%1))
%endif
%endmacro

%macro ISSUE_TDM_STAGE 1 ; stage_idx
    ISSUE_TDM_WG %1
    ISSUE_TDM_WU %1
%endmacro

; Fast M0-only prefetch (when valid_rows <= 16: only 3 global loads, 2x less A traffic!)
%macro PREFETCH_A_KH0_M0 0   ; [atdm] A kh0 is ds_loaded inside the consume macro now
%endmacro

%macro CONSUME_TDM_STAGE_M0 3 ; stage_idx, wu_wait_cnt, reissue_flag
    A_SYNC               %1, %2
    R4_DS_LOAD_B128      10, 3, (A_BUF_OFF(%1) + 0)   ; [atdm] A q4 kh0
    R4_DS_LOAD_B128      14, 3, (A_BUF_OFF(%1) + 16)   ; [atdm] A q4 kh0
    R4_DS_LOAD_B32       9, 4, 0   ; [atdm] A scales kh0
    R4_V_ADD_NC_U32_E32  7, (68 + (%1)), 5

    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16
    R4_DS_LOAD_B32       34, 8, 0

    R4_DS_LOAD_B128      48, 3, (A_BUF_OFF(%1) + 64)   ; [atdm] A q4 kh1
    R4_DS_LOAD_B128      52, 3, (A_BUF_OFF(%1) + 80)   ; [atdm] A q4 kh1
    R4_DS_LOAD_B32       46, 4, 4   ; [atdm] A scales kh1

    G1250_S_WAIT_TENSORCNT ((%2) + ((%2) != 0))   ; [atdm] +1: A stage t+1 was issued after weight stage t+1

    R4_DS_LOAD_B128      26, 7, W_U_OFF
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 16)
    R4_DS_LOAD_B32       35, 8, WS_PRE_MAT_BYTES

    R4_S_WAIT_DSCNT      6   ; [atdm] A kh0 + W(kh0) done; A kh1 (3) + W u (3) may pend
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  28
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 10, 18, 64, 9,  34

    R4_DS_LOAD_B128      18, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 16)
    R4_DS_LOAD_B32       34, 8, WS_PRE_SUB_BYTES

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 10, 26, 72, 9,  35

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 16)
    R4_DS_LOAD_B32       35, 8, (WS_PRE_MAT_BYTES + WS_PRE_SUB_BYTES)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 80, 10, 18, 80, 9,  34

    R4_DS_LOAD_B128      18, 7, 64
    R4_DS_LOAD_B128      22, 7, 80
    R4_DS_LOAD_B32       34, 8, 4

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 88, 10, 26, 88, 9,  35

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + 64)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 80)
    R4_DS_LOAD_B32       35, 8, (WS_PRE_MAT_BYTES + 4)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        46, R_VSRC(46), R_VSRC(46), 28
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 48, 18, 64, 46, 34

    R4_DS_LOAD_B128      18, 7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 80)
    R4_DS_LOAD_B32       34, 8, (WS_PRE_SUB_BYTES + 4)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 48, 26, 72, 46, 35

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 80)
    R4_DS_LOAD_B32       35, 8, (WS_PRE_MAT_BYTES + WS_PRE_SUB_BYTES + 4)

    R4_S_WAIT_DSCNT      3
%if (%3) != 0
    ISSUE_TDM_WG         %1
%endif
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 80, 48, 18, 80, 46, 34

    R4_S_WAIT_DSCNT      0
%if (%3) != 0
    ISSUE_TDM_WU         %1
%endif
    R4_V_ADD_NC_U32_E32  8, R_IMM(8), 8
    R4_V_ADD_NC_U32_E32  4, R_IMM(8), 4   ; [atdm] A-scale LDS address += 8 (2 kh)
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 88, 48, 26, 88, 46, 35
%endmacro

; Prefetch kh=0 A for all 4 M-subtiles (12 global loads)
%macro PREFETCH_A_KH0_4 0   ; [atdm] A kh0 is ds_loaded inside the consume macro now
%endmacro

; Consume 1 TDM stage across 4 M-subtiles: each LDS weight fragment feeds 4 WMMAs
%macro CONSUME_TDM_STAGE_4 3 ; stage_idx, wu_wait_cnt, reissue_flag
    A_SYNC               %1, %2
    R4_DS_LOAD_B128      10, 3, (A_BUF_OFF(%1) + 0)   ; [atdm] A q4 kh0
    R4_DS_LOAD_B128      14, 3, (A_BUF_OFF(%1) + 16)   ; [atdm] A q4 kh0
    R4_DS_LOAD_B32       9, 4, 0   ; [atdm] A scales kh0
    R4_DS_LOAD_B128      36, 6, (A_BUF_OFF(%1) + 0)   ; [atdm] A q4 kh0
    R4_DS_LOAD_B128      40, 6, (A_BUF_OFF(%1) + 16)   ; [atdm] A q4 kh0
    R4_DS_LOAD_B32       44, 45, 0   ; [atdm] A scales kh0
    R4_DS_LOAD_B128      64, 100, (A_BUF_OFF(%1) + 0)   ; [atdm] A q4 kh0
    R4_DS_LOAD_B128      68, 100, (A_BUF_OFF(%1) + 16)   ; [atdm] A q4 kh0
    R4_DS_LOAD_B32       96, 101, 0   ; [atdm] A scales kh0
    R4_DS_LOAD_B128      72, 102, (A_BUF_OFF(%1) + 0)   ; [atdm] A q4 kh0
    R4_DS_LOAD_B128      76, 102, (A_BUF_OFF(%1) + 16)   ; [atdm] A q4 kh0
    R4_DS_LOAD_B32       97, 103, 0   ; [atdm] A scales kh0
    R4_V_ADD_NC_U32_E32  7, (68 + (%1)), 5
    R4_DS_LOAD_B128      18, 7, (0 + 0)
    R4_DS_LOAD_B128      22, 7, ((0 + 0) + 16)
    R4_DS_LOAD_B32       34, 8, (0 + 0)
    R4_DS_LOAD_B128      48, 3, (A_BUF_OFF(%1) + 64)   ; [atdm] A q4 kh1
    R4_DS_LOAD_B128      52, 3, (A_BUF_OFF(%1) + 80)   ; [atdm] A q4 kh1
    R4_DS_LOAD_B32       46, 4, 4   ; [atdm] A scales kh1
    R4_DS_LOAD_B128      56, 6, (A_BUF_OFF(%1) + 64)   ; [atdm] A q4 kh1
    R4_DS_LOAD_B128      60, 6, (A_BUF_OFF(%1) + 80)   ; [atdm] A q4 kh1
    R4_DS_LOAD_B32       47, 45, 4   ; [atdm] A scales kh1
    R4_DS_LOAD_B128      80, 100, (A_BUF_OFF(%1) + 64)   ; [atdm] A q4 kh1
    R4_DS_LOAD_B128      84, 100, (A_BUF_OFF(%1) + 80)   ; [atdm] A q4 kh1
    R4_DS_LOAD_B32       98, 101, 4   ; [atdm] A scales kh1
    R4_DS_LOAD_B128      88, 102, (A_BUF_OFF(%1) + 64)   ; [atdm] A q4 kh1
    R4_DS_LOAD_B128      92, 102, (A_BUF_OFF(%1) + 80)   ; [atdm] A q4 kh1
    R4_DS_LOAD_B32       99, 103, 4   ; [atdm] A scales kh1
    G1250_S_WAIT_TENSORCNT ((%2) + ((%2) != 0))   ; [atdm] +1: A stage t+1 was issued after weight stage t+1
    R4_DS_LOAD_B128      26, 7, (W_U_OFF + 0)
    R4_DS_LOAD_B128      30, 7, ((W_U_OFF + 0) + 16)
    R4_DS_LOAD_B32       35, 8, (WS_PRE_MAT_BYTES + 0)
    R4_S_WAIT_DSCNT      15   ; [atdm] A kh0 + W(kh0) done; A kh1 (12) + W u (3) may pend
    R4_V_PERM_B32        9, R_VSRC(9), R_VSRC(9), 28
    R4_V_PERM_B32        44, R_VSRC(44), R_VSRC(44), 28
    R4_V_PERM_B32        96, R_VSRC(96), R_VSRC(96), 28
    R4_V_PERM_B32        97, R_VSRC(97), R_VSRC(97), 28
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 128, 10, 18, 128, 9, 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 160, 36, 18, 160, 44, 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 192, 64, 18, 192, 96, 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 224, 72, 18, 224, 97, 34
    R4_DS_LOAD_B128      18, 7, (W_SUBTILE_BYTES + 0)
    R4_DS_LOAD_B128      22, 7, ((W_SUBTILE_BYTES + 0) + 16)
    R4_DS_LOAD_B32       34, 8, (WS_PRE_SUB_BYTES + 0)
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 136, 10, 26, 136, 9, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 168, 36, 26, 168, 44, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 200, 64, 26, 200, 96, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 232, 72, 26, 232, 97, 35
    R4_DS_LOAD_B128      26, 7, ((W_U_OFF + W_SUBTILE_BYTES) + 0)
    R4_DS_LOAD_B128      30, 7, (((W_U_OFF + W_SUBTILE_BYTES) + 0) + 16)
    R4_DS_LOAD_B32       35, 8, ((WS_PRE_MAT_BYTES + WS_PRE_SUB_BYTES) + 0)
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 144, 10, 18, 144, 9, 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 176, 36, 18, 176, 44, 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 208, 64, 18, 208, 96, 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 240, 72, 18, 240, 97, 34
    R4_DS_LOAD_B128      18, 7, (0 + 64)
    R4_DS_LOAD_B128      22, 7, ((0 + 64) + 16)
    R4_DS_LOAD_B32       34, 8, (0 + 4)
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 152, 10, 26, 152, 9, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 184, 36, 26, 184, 44, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 216, 64, 26, 216, 96, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 248, 72, 26, 248, 97, 35
    R4_DS_LOAD_B128      26, 7, (W_U_OFF + 64)
    R4_DS_LOAD_B128      30, 7, ((W_U_OFF + 64) + 16)
    R4_DS_LOAD_B32       35, 8, (WS_PRE_MAT_BYTES + 4)
    R4_V_PERM_B32        46, R_VSRC(46), R_VSRC(46), 28
    R4_V_PERM_B32        47, R_VSRC(47), R_VSRC(47), 28
    R4_V_PERM_B32        98, R_VSRC(98), R_VSRC(98), 28
    R4_V_PERM_B32        99, R_VSRC(99), R_VSRC(99), 28
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 128, 48, 18, 128, 46, 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 160, 56, 18, 160, 47, 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 192, 80, 18, 192, 98, 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 224, 88, 18, 224, 99, 34
    R4_DS_LOAD_B128      18, 7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      22, 7, ((W_SUBTILE_BYTES + 64) + 16)
    R4_DS_LOAD_B32       34, 8, (WS_PRE_SUB_BYTES + 4)
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 136, 48, 26, 136, 46, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 168, 56, 26, 168, 47, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 200, 80, 26, 200, 98, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 232, 88, 26, 232, 99, 35
    R4_DS_LOAD_B128      26, 7, ((W_U_OFF + W_SUBTILE_BYTES) + 64)
    R4_DS_LOAD_B128      30, 7, (((W_U_OFF + W_SUBTILE_BYTES) + 64) + 16)
    R4_DS_LOAD_B32       35, 8, ((WS_PRE_MAT_BYTES + WS_PRE_SUB_BYTES) + 4)
    R4_S_WAIT_DSCNT      3
%if (%3) != 0
    ISSUE_TDM_WG         %1
%endif
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 144, 48, 18, 144, 46, 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 176, 56, 18, 176, 47, 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 208, 80, 18, 208, 98, 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 240, 88, 18, 240, 99, 34
    R4_S_WAIT_DSCNT      0
%if (%3) != 0
    ISSUE_TDM_WU         %1
%endif
    R4_V_ADD_NC_U32_E32  8, R_IMM(8), 8
    R4_V_ADD_NC_U32_E32  4, R_IMM(8), 4   ; [atdm] A-scale LDS address += 8 (2 kh)
    R4_V_ADD_NC_U32_E32  45, R_IMM(8), 45   ; [atdm] A-scale LDS address += 8 (2 kh)
    R4_V_ADD_NC_U32_E32  101, R_IMM(8), 101   ; [atdm] A-scale LDS address += 8 (2 kh)
    R4_V_ADD_NC_U32_E32  103, R_IMM(8), 103   ; [atdm] A-scale LDS address += 8 (2 kh)
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 152, 48, 26, 152, 46, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 184, 56, 26, 184, 47, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 216, 80, 26, 216, 98, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 248, 88, 26, 248, 99, 35
%endmacro

; Prefetch M0 (v[10..17], v9) and M1 (v[36..43], v44) for kh=0 (6 global loads)
%macro PREFETCH_A_KH0 0   ; [atdm] A kh0 is ds_loaded inside the consume macro now
%endmacro

; Consume 1 TDM stage (256 K-elements = kh=0 + kh=1) across BOTH M0 and M1!
; Accumulators:
;   M0: g0=v[64..71], u0=v[72..79], g1=v[80..87], u1=v[88..95]
;   M1: g0=v[96..103], u0=v[104..111], g1=v[112..119], u1=v[120..127]
%macro CONSUME_TDM_STAGE 3 ; stage_idx, wu_wait_cnt, reissue_flag
    A_SYNC               %1, %2
    R4_DS_LOAD_B128      10, 3, (A_BUF_OFF(%1) + 0)   ; [atdm] A q4 kh0
    R4_DS_LOAD_B128      14, 3, (A_BUF_OFF(%1) + 16)   ; [atdm] A q4 kh0
    R4_DS_LOAD_B32       9, 4, 0   ; [atdm] A scales kh0
    R4_DS_LOAD_B128      36, 6, (A_BUF_OFF(%1) + 0)   ; [atdm] A q4 kh0
    R4_DS_LOAD_B128      40, 6, (A_BUF_OFF(%1) + 16)   ; [atdm] A q4 kh0
    R4_DS_LOAD_B32       44, 45, 0   ; [atdm] A scales kh0
    R4_V_ADD_NC_U32_E32  7, (68 + (%1)), 5          ; v7 = stage_base + v_W_lds_base

    ; Load Wg0(kh=0) from LDS
    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16
    R4_DS_LOAD_B32       34, 8, 0

    ; Prefetch kh=1 A0 (v[48..55], v46) & A1 (v[56..63], v47) (6 global loads)
    R4_DS_LOAD_B128      48, 3, (A_BUF_OFF(%1) + 64)   ; [atdm] A q4 kh1
    R4_DS_LOAD_B128      52, 3, (A_BUF_OFF(%1) + 80)   ; [atdm] A q4 kh1
    R4_DS_LOAD_B32       46, 4, 4   ; [atdm] A scales kh1
    R4_DS_LOAD_B128      56, 6, (A_BUF_OFF(%1) + 64)   ; [atdm] A q4 kh1
    R4_DS_LOAD_B128      60, 6, (A_BUF_OFF(%1) + 80)   ; [atdm] A q4 kh1
    R4_DS_LOAD_B32       47, 45, 4   ; [atdm] A scales kh1

    G1250_S_WAIT_TENSORCNT ((%2) + ((%2) != 0))   ; [atdm] +1: A stage t+1 was issued after weight stage t+1

    R4_DS_LOAD_B128      26, 7, W_U_OFF
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 16)
    R4_DS_LOAD_B32       35, 8, WS_PRE_MAT_BYTES

    R4_S_WAIT_DSCNT      9   ; [atdm] A kh0 + W(kh0) done; A kh1 (6) + W u (3) may pend
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  28
    R4_V_PERM_B32        44, R_VSRC(44), R_VSRC(44), 28
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 10, 18, 64, 9,  34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 96, 36, 18, 96, 44, 34

    R4_DS_LOAD_B128      18, 7, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 16)
    R4_DS_LOAD_B32       34, 8, WS_PRE_SUB_BYTES

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72,  10, 26, 72,  9,  35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 104, 36, 26, 104, 44, 35

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 16)
    R4_DS_LOAD_B32       35, 8, (WS_PRE_MAT_BYTES + WS_PRE_SUB_BYTES)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 80,  10, 18, 80,  9,  34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 112, 36, 18, 112, 44, 34

    R4_DS_LOAD_B128      18, 7, 64
    R4_DS_LOAD_B128      22, 7, 80
    R4_DS_LOAD_B32       34, 8, 4

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 88,  10, 26, 88,  9,  35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 120, 36, 26, 120, 44, 35

    ; --- Second half: kh = 1 (A0 in v[48..55], v46; A1 in v[56..63], v47) ---
    R4_DS_LOAD_B128      26, 7, (W_U_OFF + 64)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 80)
    R4_DS_LOAD_B32       35, 8, (WS_PRE_MAT_BYTES + 4)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        46, R_VSRC(46), R_VSRC(46), 28
    R4_V_PERM_B32        47, R_VSRC(47), R_VSRC(47), 28
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 48, 18, 64, 46, 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 96, 56, 18, 96, 47, 34

    R4_DS_LOAD_B128      18, 7, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      22, 7, (W_SUBTILE_BYTES + 80)
    R4_DS_LOAD_B32       34, 8, (WS_PRE_SUB_BYTES + 4)

    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72,  48, 26, 72,  46, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 104, 56, 26, 104, 47, 35

    R4_DS_LOAD_B128      26, 7, (W_U_OFF + W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + W_SUBTILE_BYTES + 80)
    R4_DS_LOAD_B32       35, 8, (WS_PRE_MAT_BYTES + WS_PRE_SUB_BYTES + 4)

    R4_S_WAIT_DSCNT      3
%if (%3) != 0
    ISSUE_TDM_WG         %1
%endif
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 80,  48, 18, 80,  46, 34
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 112, 56, 18, 112, 47, 34

    R4_S_WAIT_DSCNT      0
%if (%3) != 0
    ISSUE_TDM_WU         %1
%endif
    R4_V_ADD_NC_U32_E32  8, R_IMM(8), 8
    R4_V_ADD_NC_U32_E32  4, R_IMM(8), 4   ; [atdm] A-scale LDS address += 8 (2 kh)
    R4_V_ADD_NC_U32_E32  45, R_IMM(8), 45   ; [atdm] A-scale LDS address += 8 (2 kh)
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 88,  48, 26, 88,  46, 35
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 120, 56, 26, 120, 47, 35
%endmacro

; ============================================================================
; Kernel Descriptor & Entry
; ============================================================================
GFX1250_KERNEL_DESC 256, 112, LDS_TOTAL_BYTES, VGPR_COUNT, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = task_id = tgid
    R4_S_LOAD_B64        28, 0, 96
    R4_S_WAIT_KMCNT      0
    R4_S_LOAD_B32        S_N_ACT, 28, 0
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B256       20, 0, 64
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      S_N_ACT, R_IMM(0)
    R4_S_CBRANCH_SCC0    .persist_iter
    R4_S_ENDPGM

.persist_reload:
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B256       20, 0, 64
    R4_S_WAIT_KMCNT      0
.persist_iter:

    ; O(1) decompose for N=4096, N_TILE=64 -> n_tiles_N=64
    R4_S_LSHR_B32        29, 2, R_IMM(6)            ; s29 = slot (0..S_N_ACT-1)
    R4_S_AND_B32         30, 2, R_IMM(63)           ; s30 = n_tile (0..63)

    R4_S_CMP_LT_U32      29, S_N_ACT
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:

    R4_S_LSHL_B32        31, 29, R_IMM(2)
    R4_S_ADD_CO_U32      20, 20, 31
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_LOAD_B32        31, 20, 0                  ; s31 = e_local
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        28, 31, R_IMM(31)
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .local_ok
    R4_S_ENDPGM
.local_ok:
    ; Unpack valid_rows (bits [15:8]) -> S_WTAB_OFF (s91) and e_local (bits [7:0]) -> s31
    R4_S_LSHR_B32        S_WTAB_OFF, 31, R_IMM(8)
    R4_S_MOV_B32_LIT     28, 0xFF
    R4_S_AND_B32         31, 31, 28
    R4_S_AND_B32         S_WTAB_OFF, S_WTAB_OFF, 28
    R4_S_CMP_EQ_U32      S_WTAB_OFF, R_IMM(0)
    R4_S_CBRANCH_SCC0    .vr_ok
    R4_S_MOV_B32         S_WTAB_OFF, 22
.vr_ok:

    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 28, 3                    ; s28 = wave_id
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row (0..15)
    R4_V_AND_B32_E32     2, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half (0..1)

    R4_S_LSHL_B32        27, 30, R_IMM(N_TILE_SHIFT)
    R4_S_LSHL_B32        32, 28, R_IMM(WAVE_ROW_SHIFT)
    R4_S_ADD_CO_U32      27, 27, 32                 ; s27 = n_base
    R4_S_CMP_LT_U32      27, 23
    R4_S_CBRANCH_SCC1    .nbase_ok
    R4_S_ENDPGM
.nbase_ok:

    ; Advance out_fp4 += slot * M * (N/2) + n_base / 2
    R4_S_LSHR_B32        64, 23, R_IMM(1)
    R4_S_MUL_I32         65, 22, 64
    R4_S_MUL_I32         65, 65, 29
    R4_S_LSHR_B32        66, 27, R_IMM(1)
    R4_S_ADD_CO_U32      4, 4, 65
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      4, 4, 66
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Advance out_scale += slot * M * (N/32) + n_base / 32
    R4_S_LSHR_B32        65, 23, R_IMM(5)
    R4_S_MUL_I32         66, 22, 65
    R4_S_MUL_I32         66, 66, 29
    R4_S_LSHR_B32        67, 27, R_IMM(5)
    R4_S_ADD_CO_U32      6, 6, 66
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 67
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Advance A_base & As_base += slot * M * (K/2 | K/32)
    R4_S_LSHR_B32        65, 24, R_IMM(1)
    R4_S_MUL_I32         66, 22, 65
    R4_S_MUL_I32         66, 66, 29
    R4_S_ADD_CO_U32      8,  8,  66
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_LSHR_B32        65, 24, R_IMM(5)
    R4_S_MUL_I32         66, 22, 65
    R4_S_MUL_I32         66, 66, 29
    R4_S_ADD_CO_U32      10, 10, 66
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Row strides for K: s30 = K/2, s29 = K/32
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

    R4_S_MOV_B32         25, 64                     ; s25 = N/2
    R4_S_MOV_B32         26, 65                     ; s26 = N/32

    ; Per-Wave LDS Stage Base Addresses: s68, s69, s70
    R4_S_MOV_B32_LIT     67, WAVE_LDS_BYTES
    R4_S_MUL_I32         68, 28, 67                 ; s68 = stage_base[0]
    R4_S_MOV_B32_LIT     67, STAGE_BYTES
    R4_S_ADD_CO_U32      69, 68, 67                 ; s69 = stage_base[1]
    R4_S_ADD_CO_U32      70, 69, 67                 ; s70 = stage_base[2]

    ; Build GFX1250 2D TDM Descriptors
    R4_S_MOV_B32_LIT     66, 0x01FFFFFF
    R4_S_MOV_B32_LIT     67, 0x80000000

    R4_S_MOV_B32         32, R_IMM(1)
    R4_S_MOV_B32         33, 68
    R4_S_MOV_B32         34, 12
    R4_S_AND_B32         35, 13, 66
    R4_S_OR_B32          35, 35, 67

    R4_S_MOV_B32         56, R_IMM(1)
    R4_S_MOV_B32         57, 68
    R4_S_MOV_B32         58, 16
    R4_S_AND_B32         59, 17, 66
    R4_S_OR_B32          59, 59, 67

    R4_S_MOV_B32         36, R_IMM(1)
    R4_S_MOV_B32         37, 68
    R4_S_MOV_B32         38, 14
    R4_S_AND_B32         39, 15, 66
    R4_S_OR_B32          39, 39, 67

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
    R4_S_LSHL_B32        49, 29, R_IMM(16)
    R4_S_MOV_B32_LIT     50, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32         51, 49
    R4_S_MOV_B32_LIT     52, ROWS_PER_WAVE
    R4_S_MOV_B32         53, 29
    R4_S_MOV_B32         54, R_IMM(0)
    R4_S_MOV_B32         55, R_IMM(0)

    ; Upfront Wgs + Wus preload
    R4_S_MOV_B32_LIT     65, WS_PRELOAD_OFF
    R4_S_ADD_CO_U32      37, 68, 65
    R4_S_MOV_B32_LIT     64, WS_PRE_MAT_BYTES
    R4_S_ADD_CO_U32      61, 37, 64
    G1250_TENSOR_LOAD_TO_LDS 36, 48, TDM_SCALE_FLAGS
    G1250_TENSOR_LOAD_TO_LDS 60, 48, TDM_SCALE_FLAGS

    ; Per-lane A0/As0 (v3, v4) and A1/As1 (v6, v45) gmem offsets
    R4_S_SUB_CO_U32      67, 22, R_IMM(1)           ; s67 = M - 1
    R4_S_MOV_B32_LIT     104, W_LDS_ROW_STRIDE           ; [atdm] A LDS row pitch 144
    R4_S_MOV_B32_LIT     105, 128                        ; [atdm] A-scale LDS row pitch
    R4_S_MOV_B32_LIT     100, A_LDS_OFF
    R4_S_MOV_B32_LIT     101, AS_LDS_OFF
    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 2            ; v10 = lane_half * 32

    R4_V_MOV_B32_E32     9, 67
    R4_V_CMP_LT_U32_E32  67, 1
    R4_V_CNDMASK_B32_E32 9, R_VSRC(1), 9
    R4_V_MUL_LO_U32      3, R_VSRC(9), 104
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 10           ; v3 = A0_off
    R4_V_ADD_NC_U32_E32  3, 100, 3             ; [atdm] + A_LDS_OFF
    R4_V_MUL_LO_U32      4, R_VSRC(9), 105           ; v4 = As0_off   ; [atdm] LDS row * 128
    R4_V_ADD_NC_U32_E32  4, 101, 4             ; [atdm] + AS_LDS_OFF

    R4_V_ADD_NC_U32_E32  6, R_IMM(16), 1            ; lane_row + 16
    R4_V_MOV_B32_E32     45, 67
    R4_V_CMP_LT_U32_E32  67, 6
    R4_V_CNDMASK_B32_E32 45, R_VSRC(6), 45
    R4_V_MUL_LO_U32      6, R_VSRC(45), 104
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 10           ; v6 = A1_off
    R4_V_ADD_NC_U32_E32  6, 100, 6             ; [atdm] + A_LDS_OFF
    R4_V_MUL_LO_U32      45, R_VSRC(45), 105         ; v45 = As1_off   ; [atdm] LDS row * 128
    R4_V_ADD_NC_U32_E32  45, 101, 45             ; [atdm] + AS_LDS_OFF

    R4_V_ADD_NC_U32_E32  100, R_IMM(32), 1
    R4_V_MOV_B32_E32     101, 67
    R4_V_CMP_LT_U32_E32  67, 100
    R4_V_CNDMASK_B32_E32 101, R_VSRC(100), 101
    R4_V_MUL_LO_U32      100, R_VSRC(101), 104
    R4_V_ADD_NC_U32_E32  100, R_VSRC(100), 10
    R4_V_ADD_NC_U32_E32  100, 100, 100             ; [atdm] + A_LDS_OFF
    R4_V_MUL_LO_U32      101, R_VSRC(101), 105   ; [atdm] LDS row * 128
    R4_V_ADD_NC_U32_E32  101, 101, 101             ; [atdm] + AS_LDS_OFF
    R4_V_ADD_NC_U32_E32  102, R_IMM(48), 1
    R4_V_MOV_B32_E32     103, 67
    R4_V_CMP_LT_U32_E32  67, 102
    R4_V_CNDMASK_B32_E32 103, R_VSRC(102), 103
    R4_V_MUL_LO_U32      102, R_VSRC(103), 104
    R4_V_ADD_NC_U32_E32  102, R_VSRC(102), 10
    R4_V_ADD_NC_U32_E32  102, 100, 102             ; [atdm] + A_LDS_OFF
    R4_V_MUL_LO_U32      103, R_VSRC(103), 105   ; [atdm] LDS row * 128
    R4_V_ADD_NC_U32_E32  103, 101, 103             ; [atdm] + AS_LDS_OFF
    R4_S_MOV_B32_LIT     67, W_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      5, R_VSRC(1), 67
    R4_V_LSHLREV_B32_E32 8, R_IMM(7), 1
    R4_V_ADD_NC_U32_E32  8, 37, 8
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 10

    R4_S_MOV_B32_LIT     64, W_U_OFF
    R4_S_MOV_B32_LIT     67, 128
    R4_S_MOV_B32_LIT     28, 0x03010200

    ; ========================================================================
    ; 2-Stage TDM Async DMA K-Loop (K = 4096 -> 16 stages of 256)
    ; Branch to fast M0-only K-loop when valid_rows <= 16!
    ; ========================================================================
    R4_S_LSHR_B32        27, 24, R_IMM(8)
    ISSUE_TDM_STAGE      0
    ; [atdm] A rows per wave R by path (m64: 32, m32: 16, M0: 8); wave w TDMs rows w*R .. w*R+R-1 of every A stage
    R4_V_READFIRSTLANE_B32 100, 0
    R4_S_LSHR_B32        100, 100, R_IMM(5)         ; s100 = wave
    R4_S_MOV_B32         96, R_IMM(8)
    R4_S_CMP_GE_U32      S_WTAB_OFF, R_IMM(17)
    R4_S_CBRANCH_SCC0    .a_r_ok
    R4_S_MOV_B32         96, R_IMM(16)
    R4_S_CMP_GE_U32      S_WTAB_OFF, R_IMM(33)
    R4_S_CBRANCH_SCC0    .a_r_ok
    R4_S_MOV_B32         96, R_IMM(32)
.a_r_ok:
    R4_S_LSHL_B32        99, 96, R_IMM(16)
    R4_S_MUL_I32         101, 100, 96               ; s101 = first row of this wave
    R4_S_MOV_B32_LIT     104, W_LDS_ROW_STRIDE
    R4_S_MUL_I32         104, 101, 104
    R4_S_MOV_B32_LIT     105, A_LDS_OFF
    R4_S_ADD_CO_U32      97, 104, 105               ; s97 = A buf 0 dest
    R4_S_MOV_B32_LIT     105, A_BUF_BYTES
    R4_S_ADD_CO_U32      98, 97, 105                ; s98 = A buf 1 dest
    R4_S_MOV_B32_LIT     104, 0x01FFFFFF
    R4_S_MOV_B32_LIT     105, 0x80000000
    R4_S_MUL_I32         102, 101, 30               ; rows * K/2
    R4_S_ADD_CO_U32      94, 8, 102
    R4_S_ADD_CO_CI_U32   95, 9, R_IMM(0)
    R4_S_AND_B32         95, 95, 104
    R4_S_OR_B32          95, 95, 105
    R4_S_MOV_B32         92, R_IMM(1)
    R4_S_MUL_I32         102, 101, 29               ; rows * K/32
    R4_S_ADD_CO_U32      102, 10, 102
    R4_S_ADD_CO_CI_U32   103, 11, R_IMM(0)
    R4_S_AND_B32         103, 103, 104
    R4_S_OR_B32          103, 103, 105
    R4_S_LSHL_B32        101, 101, R_IMM(7)         ; rows * 128
    R4_S_MOV_B32_LIT     105, AS_LDS_OFF
    R4_S_ADD_CO_U32      101, 101, 105
    R4_S_MOV_B32         100, R_IMM(1)
    R4_S_BARRIER                                    ; [atdm] item start: every wave is done with the previous item's A / A scales
    R4_S_MOV_B32         50, 99
    R4_S_MOV_B32         52, 96
    G1250_TENSOR_LOAD_TO_LDS 100, 48, TDM_SCALE_FLAGS
    R4_S_MOV_B32_LIT     50, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32         52, R_IMM(ROWS_PER_WAVE)
    ISSUE_A              0
    ISSUE_TDM_STAGE      1
    R4_S_SUB_CO_U32      27, 27, R_IMM(2)

    R4_S_CMP_GE_U32      S_WTAB_OFF, R_IMM(33)
    R4_S_CBRANCH_SCC1    .k_m64_start
    R4_S_CMP_GE_U32      S_WTAB_OFF, R_IMM(17)
    R4_S_CBRANCH_SCC1    .k_m32_start

    ; --- Fast M0-only path (valid_rows <= 16: zero A1 loads, 2x fewer WMMAs!) ---
    %assign _r 64
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

.k_lp2_m0:
    R4_S_CMP_GE_U32      27, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_tail2_m0

    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE_M0 0, OPS_PER_STAGE, 1

    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE_M0 1, OPS_PER_STAGE, 1

    R4_S_SUB_CO_U32      27, 27, R_IMM(2)
    R4_S_BRANCH          .k_lp2_m0

.k_tail2_m0:
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE_M0 0, OPS_PER_STAGE, 0
    G1250_S_WAIT_TENSORCNT OPS_HALF_STAGE
    CONSUME_TDM_STAGE_M0 1, 0, 0
    R4_S_BRANCH          .k_done

.k_m32_start:
    ; Zero 64 F32 accumulators v[64..127] while Stages 0 & 1 TDM are in flight
    %assign _r 64
    %rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

.k_lp2:
    R4_S_CMP_GE_U32      27, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_tail2

    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    0, OPS_PER_STAGE, 1

    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    1, OPS_PER_STAGE, 1

    R4_S_SUB_CO_U32      27, 27, R_IMM(2)
    R4_S_BRANCH          .k_lp2

.k_tail2:
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_tail2_0

    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    0, OPS_PER_STAGE, 1
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    1, OPS_PER_STAGE, 0
    G1250_S_WAIT_TENSORCNT OPS_HALF_STAGE
    CONSUME_TDM_STAGE    0, 0, 0
    R4_S_BRANCH          .k_done

.k_tail2_0:
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE    0, OPS_PER_STAGE, 0
    G1250_S_WAIT_TENSORCNT OPS_HALF_STAGE
    CONSUME_TDM_STAGE    1, 0, 0

    R4_S_BRANCH          .k_done                ; m32 path must not fall through into the m64 block

.k_m64_start:
    R4_V_MOV_B32_E32     128, R_IMM(0)
    R4_V_MOV_B32_E32     129, R_IMM(0)
    R4_V_MOV_B32_E32     130, R_IMM(0)
    R4_V_MOV_B32_E32     131, R_IMM(0)
    R4_V_MOV_B32_E32     132, R_IMM(0)
    R4_V_MOV_B32_E32     133, R_IMM(0)
    R4_V_MOV_B32_E32     134, R_IMM(0)
    R4_V_MOV_B32_E32     135, R_IMM(0)
    R4_V_MOV_B32_E32     136, R_IMM(0)
    R4_V_MOV_B32_E32     137, R_IMM(0)
    R4_V_MOV_B32_E32     138, R_IMM(0)
    R4_V_MOV_B32_E32     139, R_IMM(0)
    R4_V_MOV_B32_E32     140, R_IMM(0)
    R4_V_MOV_B32_E32     141, R_IMM(0)
    R4_V_MOV_B32_E32     142, R_IMM(0)
    R4_V_MOV_B32_E32     143, R_IMM(0)
    R4_V_MOV_B32_E32     144, R_IMM(0)
    R4_V_MOV_B32_E32     145, R_IMM(0)
    R4_V_MOV_B32_E32     146, R_IMM(0)
    R4_V_MOV_B32_E32     147, R_IMM(0)
    R4_V_MOV_B32_E32     148, R_IMM(0)
    R4_V_MOV_B32_E32     149, R_IMM(0)
    R4_V_MOV_B32_E32     150, R_IMM(0)
    R4_V_MOV_B32_E32     151, R_IMM(0)
    R4_V_MOV_B32_E32     152, R_IMM(0)
    R4_V_MOV_B32_E32     153, R_IMM(0)
    R4_V_MOV_B32_E32     154, R_IMM(0)
    R4_V_MOV_B32_E32     155, R_IMM(0)
    R4_V_MOV_B32_E32     156, R_IMM(0)
    R4_V_MOV_B32_E32     157, R_IMM(0)
    R4_V_MOV_B32_E32     158, R_IMM(0)
    R4_V_MOV_B32_E32     159, R_IMM(0)
    R4_V_MOV_B32_E32     160, R_IMM(0)
    R4_V_MOV_B32_E32     161, R_IMM(0)
    R4_V_MOV_B32_E32     162, R_IMM(0)
    R4_V_MOV_B32_E32     163, R_IMM(0)
    R4_V_MOV_B32_E32     164, R_IMM(0)
    R4_V_MOV_B32_E32     165, R_IMM(0)
    R4_V_MOV_B32_E32     166, R_IMM(0)
    R4_V_MOV_B32_E32     167, R_IMM(0)
    R4_V_MOV_B32_E32     168, R_IMM(0)
    R4_V_MOV_B32_E32     169, R_IMM(0)
    R4_V_MOV_B32_E32     170, R_IMM(0)
    R4_V_MOV_B32_E32     171, R_IMM(0)
    R4_V_MOV_B32_E32     172, R_IMM(0)
    R4_V_MOV_B32_E32     173, R_IMM(0)
    R4_V_MOV_B32_E32     174, R_IMM(0)
    R4_V_MOV_B32_E32     175, R_IMM(0)
    R4_V_MOV_B32_E32     176, R_IMM(0)
    R4_V_MOV_B32_E32     177, R_IMM(0)
    R4_V_MOV_B32_E32     178, R_IMM(0)
    R4_V_MOV_B32_E32     179, R_IMM(0)
    R4_V_MOV_B32_E32     180, R_IMM(0)
    R4_V_MOV_B32_E32     181, R_IMM(0)
    R4_V_MOV_B32_E32     182, R_IMM(0)
    R4_V_MOV_B32_E32     183, R_IMM(0)
    R4_V_MOV_B32_E32     184, R_IMM(0)
    R4_V_MOV_B32_E32     185, R_IMM(0)
    R4_V_MOV_B32_E32     186, R_IMM(0)
    R4_V_MOV_B32_E32     187, R_IMM(0)
    R4_V_MOV_B32_E32     188, R_IMM(0)
    R4_V_MOV_B32_E32     189, R_IMM(0)
    R4_V_MOV_B32_E32     190, R_IMM(0)
    R4_V_MOV_B32_E32     191, R_IMM(0)
    R4_V_MOV_B32_E32     192, R_IMM(0)
    R4_V_MOV_B32_E32     193, R_IMM(0)
    R4_V_MOV_B32_E32     194, R_IMM(0)
    R4_V_MOV_B32_E32     195, R_IMM(0)
    R4_V_MOV_B32_E32     196, R_IMM(0)
    R4_V_MOV_B32_E32     197, R_IMM(0)
    R4_V_MOV_B32_E32     198, R_IMM(0)
    R4_V_MOV_B32_E32     199, R_IMM(0)
    R4_V_MOV_B32_E32     200, R_IMM(0)
    R4_V_MOV_B32_E32     201, R_IMM(0)
    R4_V_MOV_B32_E32     202, R_IMM(0)
    R4_V_MOV_B32_E32     203, R_IMM(0)
    R4_V_MOV_B32_E32     204, R_IMM(0)
    R4_V_MOV_B32_E32     205, R_IMM(0)
    R4_V_MOV_B32_E32     206, R_IMM(0)
    R4_V_MOV_B32_E32     207, R_IMM(0)
    R4_V_MOV_B32_E32     208, R_IMM(0)
    R4_V_MOV_B32_E32     209, R_IMM(0)
    R4_V_MOV_B32_E32     210, R_IMM(0)
    R4_V_MOV_B32_E32     211, R_IMM(0)
    R4_V_MOV_B32_E32     212, R_IMM(0)
    R4_V_MOV_B32_E32     213, R_IMM(0)
    R4_V_MOV_B32_E32     214, R_IMM(0)
    R4_V_MOV_B32_E32     215, R_IMM(0)
    R4_V_MOV_B32_E32     216, R_IMM(0)
    R4_V_MOV_B32_E32     217, R_IMM(0)
    R4_V_MOV_B32_E32     218, R_IMM(0)
    R4_V_MOV_B32_E32     219, R_IMM(0)
    R4_V_MOV_B32_E32     220, R_IMM(0)
    R4_V_MOV_B32_E32     221, R_IMM(0)
    R4_V_MOV_B32_E32     222, R_IMM(0)
    R4_V_MOV_B32_E32     223, R_IMM(0)
    R4_V_MOV_B32_E32     224, R_IMM(0)
    R4_V_MOV_B32_E32     225, R_IMM(0)
    R4_V_MOV_B32_E32     226, R_IMM(0)
    R4_V_MOV_B32_E32     227, R_IMM(0)
    R4_V_MOV_B32_E32     228, R_IMM(0)
    R4_V_MOV_B32_E32     229, R_IMM(0)
    R4_V_MOV_B32_E32     230, R_IMM(0)
    R4_V_MOV_B32_E32     231, R_IMM(0)
    R4_V_MOV_B32_E32     232, R_IMM(0)
    R4_V_MOV_B32_E32     233, R_IMM(0)
    R4_V_MOV_B32_E32     234, R_IMM(0)
    R4_V_MOV_B32_E32     235, R_IMM(0)
    R4_V_MOV_B32_E32     236, R_IMM(0)
    R4_V_MOV_B32_E32     237, R_IMM(0)
    R4_V_MOV_B32_E32     238, R_IMM(0)
    R4_V_MOV_B32_E32     239, R_IMM(0)
    R4_V_MOV_B32_E32     240, R_IMM(0)
    R4_V_MOV_B32_E32     241, R_IMM(0)
    R4_V_MOV_B32_E32     242, R_IMM(0)
    R4_V_MOV_B32_E32     243, R_IMM(0)
    R4_V_MOV_B32_E32     244, R_IMM(0)
    R4_V_MOV_B32_E32     245, R_IMM(0)
    R4_V_MOV_B32_E32     246, R_IMM(0)
    R4_V_MOV_B32_E32     247, R_IMM(0)
    R4_V_MOV_B32_E32     248, R_IMM(0)
    R4_V_MOV_B32_E32     249, R_IMM(0)
    R4_V_MOV_B32_E32     250, R_IMM(0)
    R4_V_MOV_B32_E32     251, R_IMM(0)
    R4_V_MOV_B32_E32     252, R_IMM(0)
    R4_V_MOV_B32_E32     253, R_IMM(0)
    R4_V_MOV_B32_E32     254, R_IMM(0)
    R4_V_MOV_B32_E32     255, R_IMM(0)

.k_lp2_64:
    R4_S_CMP_GE_U32      27, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_tail2_64
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE_4  0, OPS_PER_STAGE, 1
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE_4  1, OPS_PER_STAGE, 1
    R4_S_SUB_CO_U32      27, 27, R_IMM(2)
    R4_S_BRANCH          .k_lp2_64
.k_tail2_64:
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_tail2_64_0
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE_4  0, OPS_PER_STAGE, 1
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE_4  1, OPS_PER_STAGE, 0
    G1250_S_WAIT_TENSORCNT OPS_HALF_STAGE
    CONSUME_TDM_STAGE_4  0, 0, 0
    R4_S_BRANCH          .k_done64
.k_tail2_64_0:
    G1250_S_WAIT_TENSORCNT (OPS_PER_STAGE + OPS_HALF_STAGE)
    CONSUME_TDM_STAGE_4  0, OPS_PER_STAGE, 0
    G1250_S_WAIT_TENSORCNT OPS_HALF_STAGE
    CONSUME_TDM_STAGE_4  1, 0, 0
.k_done64:
    R4_S_MOV_B32_LIT     28, 0xBFB8AA3B
    GU_SWIGLU_8          128
    GU_SWIGLU_8          144
    GU_SWIGLU_8          160
    GU_SWIGLU_8          176
    GU_SWIGLU_8          192
    GU_SWIGLU_8          208
    GU_SWIGLU_8          224
    GU_SWIGLU_8          240

    R4_S_MOV_B32_LIT     29, (8 * EP_RS)
    R4_V_MUL_LO_U32      16, R_VSRC(2), 29
    R4_V_LSHLREV_B32_E32 17, R_IMM(2), 1
    R4_V_ADD_NC_U32_E32  16, R_VSRC(16), 17
    R4_V_ADD_NC_U32_E32  16, 68, 16
    R4_DS_STORE_B32      16, 128, (0 * EP_RS + 0 * EP_RS)
    R4_DS_STORE_B32      16, 144, (0 * EP_RS + 0 * EP_RS + 64)
    R4_DS_STORE_B32      16, 129, (0 * EP_RS + 1 * EP_RS)
    R4_DS_STORE_B32      16, 145, (0 * EP_RS + 1 * EP_RS + 64)
    R4_DS_STORE_B32      16, 130, (0 * EP_RS + 2 * EP_RS)
    R4_DS_STORE_B32      16, 146, (0 * EP_RS + 2 * EP_RS + 64)
    R4_DS_STORE_B32      16, 131, (0 * EP_RS + 3 * EP_RS)
    R4_DS_STORE_B32      16, 147, (0 * EP_RS + 3 * EP_RS + 64)
    R4_DS_STORE_B32      16, 132, (0 * EP_RS + 4 * EP_RS)
    R4_DS_STORE_B32      16, 148, (0 * EP_RS + 4 * EP_RS + 64)
    R4_DS_STORE_B32      16, 133, (0 * EP_RS + 5 * EP_RS)
    R4_DS_STORE_B32      16, 149, (0 * EP_RS + 5 * EP_RS + 64)
    R4_DS_STORE_B32      16, 134, (0 * EP_RS + 6 * EP_RS)
    R4_DS_STORE_B32      16, 150, (0 * EP_RS + 6 * EP_RS + 64)
    R4_DS_STORE_B32      16, 135, (0 * EP_RS + 7 * EP_RS)
    R4_DS_STORE_B32      16, 151, (0 * EP_RS + 7 * EP_RS + 64)
    R4_DS_STORE_B32      16, 160, (16 * EP_RS + 0 * EP_RS)
    R4_DS_STORE_B32      16, 176, (16 * EP_RS + 0 * EP_RS + 64)
    R4_DS_STORE_B32      16, 161, (16 * EP_RS + 1 * EP_RS)
    R4_DS_STORE_B32      16, 177, (16 * EP_RS + 1 * EP_RS + 64)
    R4_DS_STORE_B32      16, 162, (16 * EP_RS + 2 * EP_RS)
    R4_DS_STORE_B32      16, 178, (16 * EP_RS + 2 * EP_RS + 64)
    R4_DS_STORE_B32      16, 163, (16 * EP_RS + 3 * EP_RS)
    R4_DS_STORE_B32      16, 179, (16 * EP_RS + 3 * EP_RS + 64)
    R4_DS_STORE_B32      16, 164, (16 * EP_RS + 4 * EP_RS)
    R4_DS_STORE_B32      16, 180, (16 * EP_RS + 4 * EP_RS + 64)
    R4_DS_STORE_B32      16, 165, (16 * EP_RS + 5 * EP_RS)
    R4_DS_STORE_B32      16, 181, (16 * EP_RS + 5 * EP_RS + 64)
    R4_DS_STORE_B32      16, 166, (16 * EP_RS + 6 * EP_RS)
    R4_DS_STORE_B32      16, 182, (16 * EP_RS + 6 * EP_RS + 64)
    R4_DS_STORE_B32      16, 167, (16 * EP_RS + 7 * EP_RS)
    R4_DS_STORE_B32      16, 183, (16 * EP_RS + 7 * EP_RS + 64)
    R4_DS_STORE_B32      16, 192, (32 * EP_RS + 0 * EP_RS)
    R4_DS_STORE_B32      16, 208, (32 * EP_RS + 0 * EP_RS + 64)
    R4_DS_STORE_B32      16, 193, (32 * EP_RS + 1 * EP_RS)
    R4_DS_STORE_B32      16, 209, (32 * EP_RS + 1 * EP_RS + 64)
    R4_DS_STORE_B32      16, 194, (32 * EP_RS + 2 * EP_RS)
    R4_DS_STORE_B32      16, 210, (32 * EP_RS + 2 * EP_RS + 64)
    R4_DS_STORE_B32      16, 195, (32 * EP_RS + 3 * EP_RS)
    R4_DS_STORE_B32      16, 211, (32 * EP_RS + 3 * EP_RS + 64)
    R4_DS_STORE_B32      16, 196, (32 * EP_RS + 4 * EP_RS)
    R4_DS_STORE_B32      16, 212, (32 * EP_RS + 4 * EP_RS + 64)
    R4_DS_STORE_B32      16, 197, (32 * EP_RS + 5 * EP_RS)
    R4_DS_STORE_B32      16, 213, (32 * EP_RS + 5 * EP_RS + 64)
    R4_DS_STORE_B32      16, 198, (32 * EP_RS + 6 * EP_RS)
    R4_DS_STORE_B32      16, 214, (32 * EP_RS + 6 * EP_RS + 64)
    R4_DS_STORE_B32      16, 199, (32 * EP_RS + 7 * EP_RS)
    R4_DS_STORE_B32      16, 215, (32 * EP_RS + 7 * EP_RS + 64)
    R4_DS_STORE_B32      16, 224, (48 * EP_RS + 0 * EP_RS)
    R4_DS_STORE_B32      16, 240, (48 * EP_RS + 0 * EP_RS + 64)
    R4_DS_STORE_B32      16, 225, (48 * EP_RS + 1 * EP_RS)
    R4_DS_STORE_B32      16, 241, (48 * EP_RS + 1 * EP_RS + 64)
    R4_DS_STORE_B32      16, 226, (48 * EP_RS + 2 * EP_RS)
    R4_DS_STORE_B32      16, 242, (48 * EP_RS + 2 * EP_RS + 64)
    R4_DS_STORE_B32      16, 227, (48 * EP_RS + 3 * EP_RS)
    R4_DS_STORE_B32      16, 243, (48 * EP_RS + 3 * EP_RS + 64)
    R4_DS_STORE_B32      16, 228, (48 * EP_RS + 4 * EP_RS)
    R4_DS_STORE_B32      16, 244, (48 * EP_RS + 4 * EP_RS + 64)
    R4_DS_STORE_B32      16, 229, (48 * EP_RS + 5 * EP_RS)
    R4_DS_STORE_B32      16, 245, (48 * EP_RS + 5 * EP_RS + 64)
    R4_DS_STORE_B32      16, 230, (48 * EP_RS + 6 * EP_RS)
    R4_DS_STORE_B32      16, 246, (48 * EP_RS + 6 * EP_RS + 64)
    R4_DS_STORE_B32      16, 231, (48 * EP_RS + 7 * EP_RS)
    R4_DS_STORE_B32      16, 247, (48 * EP_RS + 7 * EP_RS + 64)
    R4_S_BRANCH          .ep_common

.k_done:
    ; ========================================================================
    ; In-Register SwiGLU for M0 (always) & M1 (only if valid_rows > 16!)
    R4_S_MOV_B32_LIT     28, 0xBFB8AA3B
    GU_SWIGLU_8          64
    GU_SWIGLU_8          80

    ; ---- EP2 (Agent C 12-16): row-per-lane MXFP4 quant epilogue, bit-identical math to the per-row loop ----
    ; LDS transpose buffer at s68: row stride EP_RS=144 B (bank-spread for per-lane row reads)
    R4_S_MOV_B32_LIT     29, (8 * EP_RS)
    R4_V_MUL_LO_U32      16, R_VSRC(2), 29          ; lane_half * 8 rows
    R4_V_LSHLREV_B32_E32 17, R_IMM(2), 1
    R4_V_ADD_NC_U32_E32  16, R_VSRC(16), 17
    R4_V_ADD_NC_U32_E32  16, 68, 16

    %assign _r 0
    %rep 8
    R4_DS_STORE_B32      16, (64 + _r),  (_r * EP_RS)
    R4_DS_STORE_B32      16, (80 + _r),  (_r * EP_RS + 64)
    %assign _r _r + 1
    %endrep

    R4_S_CMP_GE_U32      S_WTAB_OFF, R_IMM(17)
    R4_S_CBRANCH_SCC0    .m1_ep_skip

    GU_SWIGLU_8          96
    GU_SWIGLU_8          112

    %assign _r 0
    %rep 8
    R4_DS_STORE_B32      16, (96 + _r),  (16 * EP_RS + _r * EP_RS)
    R4_DS_STORE_B32      16, (112 + _r), (16 * EP_RS + _r * EP_RS + 64)
    %assign _r _r + 1
    %endrep

.m1_ep_skip:
.ep_common:
    R4_S_CMP_GE_U32      S_WTAB_OFF, R_IMM(12)
    R4_S_CBRANCH_SCC1    .ep2_go
    R4_S_WAIT_DSCNT      0
    R4_V_AND_B32_E32     17, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 19, R_IMM(2), 17
    R4_V_ADD_NC_U32_E32  19, 68, 19
    R4_V_LSHRREV_B32_E32 18, R_IMM(3), 17
    R4_V_LSHLREV_B32_E32 18, R_IMM(2), 18

    R4_S_MOV_B32_LIT     29, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     30, 254
    R4_S_MOV_B32         31, R_IMM(0)
    R4_S_MOV_B32_LIT     64, EP_RS

.ep_row_lp_old:
    R4_S_CMP_LT_U32      31, S_WTAB_OFF
    R4_S_CBRANCH_SCC0    .done

    R4_DS_LOAD_B32       3, 19, 0
    R4_S_WAIT_DSCNT      0

    R4_V_AND_B32_E32     4, 29, 3

    %assign _xor 1
    %rep 5
    R4_V_XOR_B32_E32     7, R_IMM(_xor), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8
    %assign _xor (_xor * 2)
    %endrep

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

    R4_S_MOV_B32_LIT     65, 0x3E800000
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(1)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x3F400000
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(2)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x3FA00000
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(3)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x3FE00000
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(4)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x40200000
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(5)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x40600000
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(6)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x40A00000
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(7)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_V_OR_B32_E32      6, R_VSRC(5), 6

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

    R4_V_AND_B32_E32     7, R_IMM(7), 17
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_S_AND_SAVEEXEC_B32 66, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ep_skip_fp4_old
    R4_S_MUL_I32         67, 31, 25
    R4_V_ADD_NC_U32_E32  7, 67, 18
    R4_GLOBAL_STORE_B32  7, 6, 4, 0
.ep_skip_fp4_old:
    R4_S_MOV_B32         S_EXEC_LO, 66

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 17
    R4_S_AND_SAVEEXEC_B32 66, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ep_skip_sc_old
    R4_S_MUL_I32         67, 31, 26
    R4_V_MOV_B32_E32     7, 67
    G1250_GLOBAL_STORE_B8 7, 10, 6, 0
.ep_skip_sc_old:
    R4_S_MOV_B32         S_EXEC_LO, 66

    R4_V_ADD_NC_U32_E32  19, 64, 19
    R4_S_ADD_CO_U32      31, 31, R_IMM(1)
    R4_S_BRANCH          .ep_row_lp_old

.ep2_go:
    EP2_ROWS_PASS 0
    R4_S_CMP_GE_U32      S_WTAB_OFF, R_IMM(33)
    R4_S_CBRANCH_SCC0    .done
    EP2_ROWS_PASS 32
.done:
    R4_S_WAIT_STORECNT   0
    R4_S_MOV_B32_LIT     4, PERSIST_WGS
    R4_S_ADD_CO_U32      2, 2, 4
    R4_S_BRANCH          .persist_reload
