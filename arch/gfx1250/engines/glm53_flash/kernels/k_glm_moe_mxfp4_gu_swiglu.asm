; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_moe_mxfp4_gu_swiglu.asm - gfx1250-strict
;   High-BW B128 Quark MXFP4 Gate+Up+Clamped-SwiGLU (limit = 10.0f)
;
; Optimizations:
;   - 16-entry SIGNED E2M1 LUT in LDS[0..60] (ZERO sign-bit VALU ops!)
;   - GLOBAL_LOAD_B128 for W_gate and W_up (16 B/lane = 32 FP4 nibbles =
;     1 exact MXFP4 scale block per lane = 1024 K-elements/iter -> 4 iters!)
;   - Batched 8 x DS_LOAD_B32 per S_WAIT_DSCNT 0 (4x fewer LDS stalls!)
;
; Kernarg (64B, identical ABI):
;   +0x00: u64 out_mid     (f32[n_slots, 2048])
;   +0x08: u64 x_in        (f32[4096])
;   +0x10: u64 local_ids   (i32[n_slots])
;   +0x18: u64 W_gate      (u8[n_exp, 2048, 2048])
;   +0x20: u64 S_gate      (u8[n_exp, 2048, 128])
;   +0x28: u64 W_up        (u8[n_exp, 2048, 2048])
;   +0x30: u64 S_up        (u8[n_exp, 2048, 128])
;   +0x38: u32 n_slots     (8 or 1)
;   +0x3C: u32 _pad
; Launch: block_x = 32, grid_x = n_slots * 2048 * 32, lds_bytes = 64
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 64, 64, 40, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = s*2048 + m
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out, s[6:7]=x, s[8:9]=ids, s[10:11]=Wg
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=Sg, s[14:15]=Wu, s[16:17]=Su, s18=n_slots
    R4_S_WAIT_KMCNT      0

    ; s19 = s = tgid >> 11, s20 = m = tgid & 2047
    R4_S_LSHR_B32        19, 2, R_IMM(11)
    R4_S_MOV_B32_LIT     21, 2047
    R4_S_AND_B32         20, 2, 21

    ; Load e = local_ids[s]
    R4_S_LSHL_B32        21, 19, R_IMM(2)
    R4_S_ADD_CO_U32      8, 8, 21
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_LOAD_B32        22, 8, 0
    R4_S_WAIT_KMCNT      0

    ; Early exit if e < 0
    R4_S_MOV_B32_LIT     21, 0x80000000
    R4_S_CMP_GE_U32      22, 21
    R4_S_CBRANCH_SCC0    .active
    R4_S_ENDPGM
.active:

    ; Init 16-entry SIGNED E2M1 LUT in LDS[0..60] (lane 0 only, 1x at start)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 23, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .lut_ok
    R4_V_MOV_B32_E32     1, R_IMM(0)
    %macro LUT_ST 2
        R4_V_MOV_B32_LIT 2, %2
        R4_DS_STORE_B32  1, 2, (%1 * 4)
    %endmacro
    LUT_ST 0,  0x00000000                           ; +0.0
    LUT_ST 1,  0x3F000000                           ; +0.5
    LUT_ST 2,  0x3F800000                           ; +1.0
    LUT_ST 3,  0x3FC00000                           ; +1.5
    LUT_ST 4,  0x40000000                           ; +2.0
    LUT_ST 5,  0x40400000                           ; +3.0
    LUT_ST 6,  0x40800000                           ; +4.0
    LUT_ST 7,  0x40C00000                           ; +6.0
    LUT_ST 8,  0x80000000                           ; -0.0
    LUT_ST 9,  0xBF000000                           ; -0.5
    LUT_ST 10, 0xBF800000                           ; -1.0
    LUT_ST 11, 0xBFC00000                           ; -1.5
    LUT_ST 12, 0xC0000000                           ; -2.0
    LUT_ST 13, 0xC0400000                           ; -3.0
    LUT_ST 14, 0xC0800000                           ; -4.0
    LUT_ST 15, 0xC0C00000                           ; -6.0
    R4_S_WAIT_DSCNT      0
.lut_ok:
    R4_S_MOV_B32         S_EXEC_LO, 23

    ; Global row index = e * 2048 + m
    R4_S_LSHL_B32        24, 22, R_IMM(11)
    R4_S_ADD_CO_U32      24, 24, 20

    ; W byte offset = g_row * 2048 (64-bit)
    R4_S_LSHL_B32        25, 24, R_IMM(11)
    R4_S_LSHR_B32        26, 24, R_IMM(21)
    R4_S_ADD_CO_U32      10, 10, 25
    R4_S_ADD_CO_CI_U32   11, 11, 26
    R4_S_ADD_CO_U32      14, 14, 25
    R4_S_ADD_CO_CI_U32   15, 15, 26

    ; S byte offset = g_row * 128
    R4_S_LSHL_B32        25, 24, R_IMM(7)
    R4_S_ADD_CO_U32      12, 12, 25
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 25
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)

    ; Loop K=4096 in 4 iters of 1024 K-elems (1 exact 32-elem block per lane!)
    R4_S_MOV_B32         27, R_IMM(0)               ; iter = 0
    R4_S_MOV_B32         28, R_IMM(4)               ; 4096 / 1024 = 4
    R4_S_MOV_B32_LIT     29, 512                    ; W stride = 1024 / 2 = 512 B
    R4_S_MOV_B32_LIT     30, 4096                   ; x stride = 1024 * 4 = 4096 B

    R4_V_MOV_B32_E32     1, R_IMM(0)                ; v1 = acc_gate
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = acc_up
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; v3 = lane * 16  (W B128 offset)
    R4_V_LSHLREV_B32_E32 4, R_IMM(7), 0             ; v4 = lane * 128 (x 32-F32 offset)
    ; v0 = lane (0..31) is ALREADY the exact S u8 offset!

.k_lp:
    ; Load 32 gate nibbles, 32 up nibbles, 1 gate scale, 1 up scale per lane!
    R4_GLOBAL_LOAD_B128  16, 3, 10, 0               ; v[16:19] = W_gate (32 FP4)
    R4_GLOBAL_LOAD_B128  20, 3, 14, 0               ; v[20:23] = W_up   (32 FP4)
    R4_GLOBAL_LOAD_U8    24, 0, 12, 0               ; v24 = S_gate e8m0
    R4_GLOBAL_LOAD_U8    25, 0, 16, 0               ; v25 = S_up   e8m0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 24, R_IMM(23), 24          ; gate scale f32
    R4_V_LSHLREV_B32_E32 25, R_IMM(23), 25          ; up scale f32
    R4_V_MOV_B32_E32     6, R_IMM(0)                ; gate block dot
    R4_V_MOV_B32_E32     7, R_IMM(0)                ; up block dot

    ; Process 4 dwords (8 elements each = 32 elements total)
    %assign _d 0
    %rep 4
        ; Load 8 x-elements for this dword (2 x B128)
        R4_GLOBAL_LOAD_B128  8,  4, 6, (_d * 32)
        R4_GLOBAL_LOAD_B128  12, 4, 6, (_d * 32 + 16)

        ; Sub-group 0: nibbles 0..3 -> issue 8 DS_LOAD_B32 in flight while x loads!
        %assign _n 0
        %rep 4
            %if _n == 0
                R4_V_AND_B32_E32     26, R_IMM(15), (16 + _d)
                R4_V_AND_B32_E32     27, R_IMM(15), (20 + _d)
            %else
                R4_V_LSHRREV_B32_E32 26, R_IMM(_n * 4), (16 + _d)
                R4_V_AND_B32_E32     26, R_IMM(15), 26
                R4_V_LSHRREV_B32_E32 27, R_IMM(_n * 4), (20 + _d)
                R4_V_AND_B32_E32     27, R_IMM(15), 27
            %endif
            R4_V_LSHLREV_B32_E32 26, R_IMM(2), 26
            R4_V_LSHLREV_B32_E32 27, R_IMM(2), 27
            R4_DS_LOAD_B32       (28 + _n), 26, 0
            R4_DS_LOAD_B32       (32 + _n), 27, 0
            %assign _n _n + 1
        %endrep
        R4_S_WAIT_LOADCNT    0
        R4_S_WAIT_DSCNT      0
        %assign _n 0
        %rep 4
            R4_V_FMAC_F32_E32    6, R_VSRC(28 + _n), (8 + _n)
            R4_V_FMAC_F32_E32    7, R_VSRC(32 + _n), (8 + _n)
            %assign _n _n + 1
        %endrep

        ; Sub-group 1: nibbles 4..7 -> issue 8 DS_LOAD_B32 in flight!
        %assign _n 0
        %rep 4
            R4_V_LSHRREV_B32_E32 26, R_IMM(16 + _n * 4), (16 + _d)
            R4_V_LSHRREV_B32_E32 27, R_IMM(16 + _n * 4), (20 + _d)
            %if _n < 3
                R4_V_AND_B32_E32 26, R_IMM(15), 26
                R4_V_AND_B32_E32 27, R_IMM(15), 27
            %endif
            R4_V_LSHLREV_B32_E32 26, R_IMM(2), 26
            R4_V_LSHLREV_B32_E32 27, R_IMM(2), 27
            R4_DS_LOAD_B32       (28 + _n), 26, 0
            R4_DS_LOAD_B32       (32 + _n), 27, 0
            %assign _n _n + 1
        %endrep
        R4_S_WAIT_DSCNT      0
        %assign _n 0
        %rep 4
            R4_V_FMAC_F32_E32    6, R_VSRC(28 + _n), (12 + _n)
            R4_V_FMAC_F32_E32    7, R_VSRC(32 + _n), (12 + _n)
            %assign _n _n + 1
        %endrep
        %assign _d _d + 1
    %endrep

    R4_V_FMAC_F32_E32    1, R_VSRC(6), 24
    R4_V_FMAC_F32_E32    2, R_VSRC(7), 25

    R4_S_ADD_CO_U32      6,  6,  30
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 29
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, R_IMM(32)
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 29
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, R_IMM(32)
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, 28
    R4_S_CBRANCH_SCC1    .k_lp

    R4_WAVE32_SUM_F32    1, 6
    R4_WAVE32_SUM_F32    2, 6

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 23, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    ; Clamped SwiGLU (limit = 10.0f)
    R4_S_MOV_B32_LIT     31, 0x41200000             ; +10.0f
    R4_S_MOV_B32_LIT     32, 0xC1200000             ; -10.0f
    R4_S_MOV_B32_LIT     33, 0xBFB8AA3B             ; -log2(e)
    R4_V_MIN_NUM_F32_E32 1, 31, 1                   ; min(g, 10)
    R4_V_MAX_NUM_F32_E32 2, 32, 2                   ; max(u, -10)
    R4_V_MIN_NUM_F32_E32 2, 31, 2                   ; min(u, 10)
    R4_V_MUL_F32_E32     6, 33, 1
    R4_V_EXP_F32_E32     6, R_VSRC(6)
    R4_V_ADD_F32_E32     6, R_F1, 6
    R4_V_RCP_F32_E32     6, R_VSRC(6)
    R4_V_MUL_F32_E32     1, R_VSRC(1), 6
    R4_V_MUL_F32_E32     1, R_VSRC(1), 2

    R4_S_LSHL_B32        25, 2, R_IMM(2)
    R4_V_MOV_B32_E32     3, 25
    R4_GLOBAL_STORE_B32  3, 1, 4, 0
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
