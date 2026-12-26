; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/q4_kernels/k_hc_up_mix_b8.asm - RDNA4 (gfx1201) Fused Scale-SiLU
;   + HC Up (8192x256 Q8_0) + HC Pre-Mix + Parallel 8-Wave Inline Q8_1 (B=8!)
;
; Eliminates 81x KSLOT_SCALE_SILU + 81x KSLOT_HC_PRE_MIX = 162 dispatches + 162 barriers/step!
; 64 workgroups of 1024 threads (32 Wave32s/WG = 32 cols = 1 Q8_1 block!):
;   - Phase 0: 32 waves quantize all 64 blocks (8 toks x 8 blks) of silu(hc_lo_inj*0.25)
;              directly into LDS[0..2303] (36B/blk: f32 d + 32x i8 qs, no s needed!).
;   - Phase 1: Each Wave32 owns 1 col = tgid*32 + wave_id across ALL 4 streams & ALL 8 tokens!
;              Reads W_up ONCE (b128) and lo_q8 from LDS (0 global loads for lo_q8!).
;              3-step DPP -> sigmoid*xn -> sum 4 streams -> stores cur[0..7] to global + LDS[2304..3327].
;   - Phase 2: Waves 0..7 quantize ALL 8 tokens IN PARALLEL -> ACT_CUR_Q8!
;   - 48 VGPRs (max occupancy!), 3328 bytes LDS (2 barriers total).
;
; Kernarg (48B):
;   +0x00: u64 cur, +0x08: u64 cur_q8, +0x10: u64 W_up_q8_0, +0x18: u64 hc_lo_inj, +0x20: u64 xn
; Launch: block_x = 1024, grid_x = 64 * 1024, lds_bytes = 3328
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 48, 3328, 48, 0, 0x80
times (256 - 64) db 0

; Quantize 1 Wave32 of silu(val_v * 0.25f) into LDS at (s_lds_base + off_imm):
;   Stores f32 d at +0 and 8x u32 packed int8 qs at +4..+32 (36 bytes total!).
;   Uses v3 (lane 0..31), temp VGPRs v20..v31, temp SGPRs s20..s23.
%macro QUANT_SILU_TO_LDS 3          ; val_v, s_lds_base, off_imm
    ; silu(val * 0.25f)
    R4_V_MUL_F32_LIT     %1, 0x3E800000, %1
    R4_V_MUL_F32_LIT     20, 0xBFB8AA3B, %1
    R4_V_EXP_F32_E32     20, R_VSRC(20)
    R4_V_ADD_F32_E32     20, R_F1, 20
    R4_V_RCP_F32_E32     20, R_VSRC(20)
    R4_V_MUL_F32_E32     %1, R_VSRC(%1), 20

    ; amax = max_lane(|val|) -> v21
    R4_S_MOV_B32_LIT     20, 0x7FFFFFFF
    R4_V_AND_B32_E32     21, 20, %1
%assign _qst 16
%rep 5
    R4_V_XOR_B32_E32     22, R_IMM(_qst), 3
    R4_V_LSHLREV_B32_E32 22, R_IMM(2), 22
    R4_DS_BPERMUTE_B32   23, 22, 21
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 21, R_VSRC(21), 23
%assign _qst (_qst >> 1)
%endrep

    ; d = amax / 127 -> v24; inv_d = amax > 0 ? 127/amax : 0 -> v22
    R4_V_MUL_F32_LIT     24, 0x3C010204, 21
    R4_V_RCP_F32_E32     22, R_VSRC(21)
    R4_V_MUL_F32_LIT     22, 0x42FE0000, 22
    R4_V_CMP_LT_F32_E32  R_IMM(0), 21
    R4_V_CNDMASK_B32_E32 22, R_IMM(0), 22

    ; q_i = clamp(rndne(val * inv_d), -127, 127) & 0xFF -> v25
    R4_V_MUL_F32_E32     23, R_VSRC(%1), 22
    R4_V_RNDNE_F32_E32   23, R_VSRC(23)
    R4_S_MOV_B32_LIT     20, 0x42FE0000
    R4_S_MOV_B32_LIT     21, 0xC2FE0000
    R4_V_MIN_NUM_F32_E32 23, 20, 23
    R4_V_MAX_NUM_F32_E32 23, 21, 23
    R4_V_CVT_I32_F32_E32 25, R_VSRC(23)
    R4_S_MOV_B32_LIT     20, 0xFF
    R4_V_AND_B32_E32     25, 20, 25

    ; Pack 4 bytes into lanes 0..7 -> v28
    R4_V_LSHLREV_B32_E32 22, R_IMM(4), 3
    R4_V_ADD_NC_U32_E32  23, R_IMM(4), 22
    R4_V_ADD_NC_U32_E32  26, R_IMM(8), 22
    R4_V_ADD_NC_U32_E32  27, R_IMM(12), 22
    R4_DS_BPERMUTE_B32   28, 22, 25
    R4_DS_BPERMUTE_B32   29, 23, 25
    R4_DS_BPERMUTE_B32   30, 26, 25
    R4_DS_BPERMUTE_B32   31, 27, 25
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 29, R_IMM(8), 29
    R4_V_OR_B32_E32      28, R_VSRC(28), 29
    R4_V_LSHLREV_B32_E32 30, R_IMM(16), 30
    R4_V_OR_B32_E32      28, R_VSRC(28), 30
    R4_V_LSHLREV_B32_E32 31, R_IMM(24), 31
    R4_V_OR_B32_E32      28, R_VSRC(28), 31

    ; Store qs[0..7] at +(4 + lane*4) from lanes 0..7 and d at +0 from lane 0
    R4_V_LSHLREV_B32_E32 22, R_IMM(2), 3
    R4_V_ADD_NC_U32_E32  22, %2, 22
    R4_V_CMP_GT_U32_E32  R_IMM(8), 3
    R4_S_AND_SAVEEXEC_B32 22, S_VCC_LO
    R4_DS_STORE_B32      22, 28, (%3 + 4)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 23, S_VCC_LO
    R4_DS_STORE_B32      22, 24, (%3)
    R4_S_MOV_B32         S_EXEC_LO, 22
%endmacro

%macro LOAD_LDS_LO_TOK 4            ; dx_v, qxlo_base, qxhi_base, tok_lds_off
    R4_DS_LOAD_B32       %1, 10, (%4 + 0)
    R4_DS_LOAD_B32       (%2 + 0), 10, (%4 + 4)
    R4_DS_LOAD_B32       (%2 + 1), 10, (%4 + 8)
    R4_DS_LOAD_B32       (%2 + 2), 10, (%4 + 12)
    R4_DS_LOAD_B32       (%2 + 3), 10, (%4 + 16)
    R4_DS_LOAD_B32       (%3 + 0), 10, (%4 + 20)
    R4_DS_LOAD_B32       (%3 + 1), 10, (%4 + 24)
    R4_DS_LOAD_B32       (%3 + 2), 10, (%4 + 28)
    R4_DS_LOAD_B32       (%3 + 3), 10, (%4 + 32)
%endmacro

%macro Q8_B128_1PASS_TOK 4          ; dst_v, dx_v, qxlo_base, qxhi_base
    R4_V_DOT4_I32_I8     44, R_VSRC(16), R_VSRC(%3 + 0), R_IMM(0)
    R4_V_DOT4_I32_I8     44, R_VSRC(17), R_VSRC(%3 + 1), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(18), R_VSRC(%3 + 2), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(19), R_VSRC(%3 + 3), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(20), R_VSRC(%4 + 0), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(21), R_VSRC(%4 + 1), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(22), R_VSRC(%4 + 2), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(23), R_VSRC(%4 + 3), R_VSRC(44)
    R4_V_CVT_F32_I32_E32 44, R_VSRC(44)
    R4_V_MUL_F32_E32     45, R_VSRC(14), %2
    R4_V_MUL_F32_E32     %1, R_VSRC(45), 44
%endmacro

%macro DPP_RED4_8LANE 4
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x00B1
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x00B1
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x00B1
    R4_V_ADD_F32_DPP     %4, %4, %4, 0x00B1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x004E
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x004E
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x004E
    R4_V_ADD_F32_DPP     %4, %4, %4, 0x004E
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0164
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x0164
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x0164
    R4_V_ADD_F32_DPP     %4, %4, %4, 0x0164
%endmacro

%macro SIG_MUL_XN 2                 ; gate_v (in/out), xn_v
    R4_V_MUL_F32_LIT     44, 0xBFB8AA3B, %1
    R4_V_EXP_F32_E32     44, R_VSRC(44)
    R4_V_ADD_F32_E32     44, R_F1, 44
    R4_V_RCP_F32_E32     44, R_VSRC(44)
    R4_V_MUL_F32_E32     %1, R_VSRC(%2), 44
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = blk (0..63)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=cur, s[6:7]=cur_q8, s[8:9]=W_up, s[10:11]=hc_lo_inj
    R4_S_LOAD_B64        12, 0, 32                  ; s[12:13]=xn
    R4_S_WAIT_KMCNT      0

    ; wave_id = tid >> 5 (0..31), lane = tid & 31 (v3)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 14, 1                    ; s14 = wave_id (0..31)
    R4_V_AND_B32_E32     3, R_IMM(31), 0            ; v3  = lane (0..31)

    ; === PHASE 0: Fused scale_silu + Q8_1 into LDS[0..2303] (32 waves x 2 blocks = 64 blocks!) ===
    ; tok = wave_id >> 2 (0..7), pair = wave_id & 3 (0..3)
    ; in_off = tok * 2048 + pair * 256; lds_base = wave_id * 72 (2 blocks x 36B!)
    R4_S_LSHR_B32        16, 14, R_IMM(2)           ; tok (0..7)
    R4_S_AND_B32         17, 14, R_IMM(3)           ; pair (0..3)
    R4_S_LSHL_B32        16, 16, R_IMM(11)          ; tok * 2048
    R4_S_LSHL_B32        17, 17, R_IMM(8)           ; pair * 256
    R4_S_ADD_CO_U32      16, 16, 17
    R4_S_ADD_CO_U32      10, 10, 16
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 3            ; lane * 4
    R4_GLOBAL_LOAD_B32   1, 10, 10, 0               ; blk0 = pair*2
    R4_GLOBAL_LOAD_B32   2, 10, 10, 128             ; blk1 = pair*2 + 1

    ; While hc_lo_inj loads, compute W_up & xn addresses and PREFETCH W_up!
    R4_S_LSHL_B32        15, 2, R_IMM(5)            ; blk * 32
    R4_S_ADD_CO_U32      15, 15, 14                 ; s15 = col (0..2047)
    R4_S_MOV_B32_LIT     16, 272
    R4_S_MUL_I32         16, 15, 16
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_LSHL_B32        16, 15, R_IMM(2)           ; col * 4
    R4_S_ADD_CO_U32      12, 12, 16
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; c = lane >> 3 (0..3), blk_k = lane & 7 (0..7)
    R4_V_LSHRREV_B32_E32 13, R_IMM(3), 3            ; v13 = c (0..3)
    R4_V_AND_B32_E32     11, R_IMM(7), 3            ; v11 = blk_k (0..7)
    R4_S_MOV_B32_LIT     16, 557056                 ; 2048 * 272
    R4_V_MUL_LO_U32      12, 16, R_VSRC(13)
    R4_V_MUL_LO_U32      15, R_VSRC(11), R_IMM(34)
    R4_V_ADD_NC_U32_E32  12, R_VSRC(12), 15

    ; Prefetch d_w + qw_lo while hc_lo_inj loads (doesn't touch v20..v31 used by Phase 0!)
    R4_GLOBAL_LOAD_U16   14, 12, 8, 0               ; d_w
    R4_GLOBAL_LOAD_B128  16, 12, 8, 2               ; qw_lo
    R4_S_WAIT_LOADCNT    0

    R4_S_MOV_B32_LIT     18, 72
    R4_S_MUL_I32         18, 14, 18                 ; s18 = wave_id * 72 (LDS base for 2 blocks)
    QUANT_SILU_TO_LDS    1, 18, 0
    QUANT_SILU_TO_LDS    2, 18, 36
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; === PHASE 1: HC Up GEMV reading W_up (b128) + lo_q8 from LDS[0..2303] ===
    R4_V_MUL_LO_U32      10, R_VSRC(11), R_IMM(36)  ; v10 = blk_k * 36 (LDS offset within tok)
    R4_GLOBAL_LOAD_B128  20, 12, 8, 18              ; qw_hi (already L0/L1 cached from prefetch!)
    LOAD_LDS_LO_TOK      24, 26, 30, 0              ; tok 0 from LDS
    LOAD_LDS_LO_TOK      34, 36, 40, 288            ; tok 1 from LDS
    R4_S_WAIT_LOADCNT_DSCNT 0

    R4_V_CVT_F32_F16_E32 14, R_VSRC(14)

    Q8_B128_1PASS_TOK    1, 24, 26, 30
    LOAD_LDS_LO_TOK      24, 26, 30, 576            ; tok 2
    Q8_B128_1PASS_TOK    2, 34, 36, 40
    LOAD_LDS_LO_TOK      34, 36, 40, 864            ; tok 3
    R4_S_WAIT_DSCNT      0

    Q8_B128_1PASS_TOK    4, 24, 26, 30
    LOAD_LDS_LO_TOK      24, 26, 30, 1152           ; tok 4
    Q8_B128_1PASS_TOK    5, 34, 36, 40
    LOAD_LDS_LO_TOK      34, 36, 40, 1440           ; tok 5
    R4_S_WAIT_DSCNT      0

    Q8_B128_1PASS_TOK    6, 24, 26, 30
    LOAD_LDS_LO_TOK      24, 26, 30, 1728           ; tok 6
    Q8_B128_1PASS_TOK    7, 34, 36, 40
    LOAD_LDS_LO_TOK      34, 36, 40, 2016           ; tok 7
    R4_S_WAIT_DSCNT      0

    Q8_B128_1PASS_TOK    8, 24, 26, 30
    Q8_B128_1PASS_TOK    9, 34, 36, 40

    ; Prefetch xn[0..7, c, col] in parallel with 3-step DPP!
    R4_V_LSHLREV_B32_E32 10, R_IMM(13), 13          ; v10 = c * 8192
    R4_GLOBAL_LOAD_B32   20, 10, 12, 0
    R4_GLOBAL_LOAD_B32   21, 10, 12, 32768
    R4_GLOBAL_LOAD_B32   22, 10, 12, 65536
    R4_GLOBAL_LOAD_B32   23, 10, 12, 98304
    R4_GLOBAL_LOAD_B32   24, 10, 12, 131072
    R4_GLOBAL_LOAD_B32   25, 10, 12, 163840
    R4_GLOBAL_LOAD_B32   26, 10, 12, 196608
    R4_GLOBAL_LOAD_B32   27, 10, 12, 229376

    DPP_RED4_8LANE       1, 2, 4, 5
    DPP_RED4_8LANE       6, 7, 8, 9
    R4_S_WAIT_LOADCNT    0

    SIG_MUL_XN           1, 20
    SIG_MUL_XN           2, 21
    SIG_MUL_XN           4, 22
    SIG_MUL_XN           5, 23
    SIG_MUL_XN           6, 24
    SIG_MUL_XN           7, 25
    SIG_MUL_XN           8, 26
    SIG_MUL_XN           9, 27

    ; Sum 4 streams (lanes 0, 8, 16, 24) into lane 0
    R4_V_MOV_B32_E32     10, R_IMM(32)
    R4_V_MOV_B32_E32     11, R_IMM(64)
    R4_S_MOV_B32_LIT     16, 96
    R4_V_MOV_B32_E32     12, 16

    R4_DS_BPERMUTE_B32   20, 10, 1
    R4_DS_BPERMUTE_B32   21, 11, 1
    R4_DS_BPERMUTE_B32   22, 12, 1
    R4_DS_BPERMUTE_B32   23, 10, 2
    R4_DS_BPERMUTE_B32   24, 11, 2
    R4_DS_BPERMUTE_B32   25, 12, 2
    R4_DS_BPERMUTE_B32   26, 10, 4
    R4_DS_BPERMUTE_B32   27, 11, 4
    R4_DS_BPERMUTE_B32   28, 12, 4
    R4_DS_BPERMUTE_B32   29, 10, 5
    R4_DS_BPERMUTE_B32   30, 11, 5
    R4_DS_BPERMUTE_B32   31, 12, 5
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 20
    R4_V_ADD_F32_E32     21, R_VSRC(21), 22
    R4_V_ADD_F32_E32     1, R_VSRC(1), 21
    R4_V_ADD_F32_E32     2, R_VSRC(2), 23
    R4_V_ADD_F32_E32     24, R_VSRC(24), 25
    R4_V_ADD_F32_E32     2, R_VSRC(2), 24
    R4_V_ADD_F32_E32     4, R_VSRC(4), 26
    R4_V_ADD_F32_E32     27, R_VSRC(27), 28
    R4_V_ADD_F32_E32     4, R_VSRC(4), 27
    R4_V_ADD_F32_E32     5, R_VSRC(5), 29
    R4_V_ADD_F32_E32     30, R_VSRC(30), 31
    R4_V_ADD_F32_E32     5, R_VSRC(5), 30

    R4_DS_BPERMUTE_B32   20, 10, 6
    R4_DS_BPERMUTE_B32   21, 11, 6
    R4_DS_BPERMUTE_B32   22, 12, 6
    R4_DS_BPERMUTE_B32   23, 10, 7
    R4_DS_BPERMUTE_B32   24, 11, 7
    R4_DS_BPERMUTE_B32   25, 12, 7
    R4_DS_BPERMUTE_B32   26, 10, 8
    R4_DS_BPERMUTE_B32   27, 11, 8
    R4_DS_BPERMUTE_B32   28, 12, 8
    R4_DS_BPERMUTE_B32   29, 10, 9
    R4_DS_BPERMUTE_B32   30, 11, 9
    R4_DS_BPERMUTE_B32   31, 12, 9
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     6, R_VSRC(6), 20
    R4_V_ADD_F32_E32     21, R_VSRC(21), 22
    R4_V_ADD_F32_E32     6, R_VSRC(6), 21
    R4_V_ADD_F32_E32     7, R_VSRC(7), 23
    R4_V_ADD_F32_E32     24, R_VSRC(24), 25
    R4_V_ADD_F32_E32     7, R_VSRC(7), 24
    R4_V_ADD_F32_E32     8, R_VSRC(8), 26
    R4_V_ADD_F32_E32     27, R_VSRC(27), 28
    R4_V_ADD_F32_E32     8, R_VSRC(8), 27
    R4_V_ADD_F32_E32     9, R_VSRC(9), 29
    R4_V_ADD_F32_E32     30, R_VSRC(30), 31
    R4_V_ADD_F32_E32     9, R_VSRC(9), 30

    ; Lane 0 stores 0.25*cur[0..7, col] to ACT_CUR AND LDS[2304 + t*128 + wave_id*4]!
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 18, S_VCC_LO
    R4_V_MUL_F32_LIT     1, 0x3E800000, 1
    R4_V_MUL_F32_LIT     2, 0x3E800000, 2
    R4_V_MUL_F32_LIT     4, 0x3E800000, 4
    R4_V_MUL_F32_LIT     5, 0x3E800000, 5
    R4_V_MUL_F32_LIT     6, 0x3E800000, 6
    R4_V_MUL_F32_LIT     7, 0x3E800000, 7
    R4_V_MUL_F32_LIT     8, 0x3E800000, 8
    R4_V_MUL_F32_LIT     9, 0x3E800000, 9

    R4_S_LSHL_B32        16, 15, R_IMM(2)           ; col * 4
    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 1, 4, 0
    R4_GLOBAL_STORE_B32  10, 2, 4, 8192
    R4_GLOBAL_STORE_B32  10, 4, 4, 16384
    R4_GLOBAL_STORE_B32  10, 5, 4, 24576
    R4_GLOBAL_STORE_B32  10, 6, 4, 32768
    R4_GLOBAL_STORE_B32  10, 7, 4, 40960
    R4_GLOBAL_STORE_B32  10, 8, 4, 49152
    R4_GLOBAL_STORE_B32  10, 9, 4, 57344

    R4_S_LSHL_B32        17, 14, R_IMM(2)           ; wave_id * 4
    R4_V_MOV_B32_E32     11, 17
    R4_DS_STORE_B32      11, 1, 2304
    R4_DS_STORE_B32      11, 2, 2432
    R4_DS_STORE_B32      11, 4, 2560
    R4_DS_STORE_B32      11, 5, 2688
    R4_DS_STORE_B32      11, 6, 2816
    R4_DS_STORE_B32      11, 7, 2944
    R4_DS_STORE_B32      11, 8, 3072
    R4_DS_STORE_B32      11, 9, 3200
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 18
    R4_S_BARRIER

    ; === PHASE 2: Waves 0..7 quantize ALL 8 tokens IN PARALLEL -> ACT_CUR_Q8! ===
    R4_S_CMP_LT_U32      14, R_IMM(8)
    R4_S_CBRANCH_SCC0    .done

    R4_S_LSHL_B32        16, 14, R_IMM(7)           ; t * 128
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 3            ; lane * 4
    R4_V_ADD_NC_U32_E32  10, 16, 10
    R4_DS_LOAD_B32       1, 10, 2304
    R4_S_WAIT_DSCNT      0

    R4_S_MOV_B32_LIT     16, 2560
    R4_S_MUL_I32         16, 14, 16
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_LSHL_B32        16, 2, R_IMM(5)
    R4_V_ADD_NC_U32_E32  2, 16, 3

    WAVE32_QUANT_Q8_1    1, 2, 6, 10, 20
.done:
    R4_S_ENDPGM
