; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_moe_mxfp4_dn_accum.asm - gfx1250-strict
;   High-BW B128 Quark MXFP4 Down-Proj + Weighted Accumulation
;
; Optimizations:
;   - 16-entry SIGNED E2M1 LUT in LDS[0..60] (ZERO sign-bit VALU ops!)
;   - GLOBAL_LOAD_B128 for W_dn (16 B/lane = 32 FP4 nibbles = 1 exact scale
;     block per lane = 1024 K-elems/iter -> ONLY 2 iterations for K=2048!)
;   - Batched 8 x DS_LOAD_B32 per S_WAIT_DSCNT 0!
;
; Kernarg (56B, identical ABI):
;   +0x00: u64 y_out       (f32[4096])
;   +0x08: u64 mid_in      (f32[n_slots, 2048])
;   +0x10: u64 local_ids   (i32[n_slots])
;   +0x18: u64 local_w     (f32[n_slots])
;   +0x20: u64 W_dn        (u8[n_exp, 4096, 1024])
;   +0x28: u64 S_dn        (u8[n_exp, 4096, 64])
;   +0x30: u32 n_slots     (8 or 1)
;   +0x34: u32 _pad
; Launch: block_x = 32, grid_x = 4096 * 32, lds_bytes = 64
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 56, 64, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row m (0..4095)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=y, s[6:7]=mid, s[8:9]=ids, s[10:11]=w
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=Wdn, s[14:15]=Sdn, s16=n_slots
    R4_S_WAIT_KMCNT      0

    ; Init 16-entry SIGNED E2M1 LUT in LDS[0..60]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .lut_ok
    R4_V_MOV_B32_E32     1, R_IMM(0)
    %macro LUT_ST 2
        R4_V_MOV_B32_LIT 2, %2
        R4_DS_STORE_B32  1, 2, (%1 * 4)
    %endmacro
    LUT_ST 0,  0x00000000
    LUT_ST 1,  0x3F000000
    LUT_ST 2,  0x3F800000
    LUT_ST 3,  0x3FC00000
    LUT_ST 4,  0x40000000
    LUT_ST 5,  0x40400000
    LUT_ST 6,  0x40800000
    LUT_ST 7,  0x40C00000
    LUT_ST 8,  0x80000000
    LUT_ST 9,  0xBF000000
    LUT_ST 10, 0xBF800000
    LUT_ST 11, 0xBFC00000
    LUT_ST 12, 0xC0000000
    LUT_ST 13, 0xC0400000
    LUT_ST 14, 0xC0800000
    LUT_ST 15, 0xC0C00000
    R4_S_WAIT_DSCNT      0
.lut_ok:
    R4_S_MOV_B32         S_EXEC_LO, 17

    R4_V_MOV_B32_E32     1, R_IMM(0)                ; v1 = total weighted acc
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0             ; v2 = lane * 16  (W B128)
    R4_V_LSHLREV_B32_E32 3, R_IMM(7), 0             ; v3 = lane * 128 (mid 32-F32)

    R4_S_MOV_B32         18, R_IMM(0)               ; slot s = 0
    R4_S_MOV_B32_LIT     30, 512                    ; W stride = 512 B
    R4_S_MOV_B32_LIT     31, 4096                   ; mid stride = 4096 B

.slot_lp:
    R4_S_LSHL_B32        19, 18, R_IMM(2)
    R4_S_ADD_CO_U32      20, 8, 19
    R4_S_ADD_CO_CI_U32   21, 9, R_IMM(0)
    R4_S_LOAD_B32        22, 20, 0                  ; s22 = e
    R4_S_ADD_CO_U32      32, 10, 19
    R4_S_ADD_CO_CI_U32   33, 11, R_IMM(0)
    R4_S_LOAD_B32        23, 32, 0                  ; s23 = ws (f32)
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     19, 0x80000000
    R4_S_CMP_GE_U32      22, 19
    R4_S_CBRANCH_SCC1    .next_slot

    ; mid_ptr = mid_in + s * 8192
    R4_S_LSHL_B32        19, 18, R_IMM(13)
    R4_S_ADD_CO_U32      20, 6, 19
    R4_S_ADD_CO_CI_U32   21, 7, R_IMM(0)

    ; g_row = e * 4096 + m
    R4_S_LSHL_B32        24, 22, R_IMM(12)
    R4_S_ADD_CO_U32      24, 24, 2

    ; W_ptr = W_dn + g_row * 1024 (64-bit)
    R4_S_LSHL_B32        25, 24, R_IMM(10)
    R4_S_LSHR_B32        26, 24, R_IMM(22)
    R4_S_ADD_CO_U32      24, 12, 25
    R4_S_ADD_CO_CI_U32   25, 13, 26

    ; S_ptr = S_dn + (e * 4096 + m) * 64
    R4_S_LSHL_B32        26, 22, R_IMM(12)
    R4_S_ADD_CO_U32      26, 26, 2
    R4_S_LSHL_B32        26, 26, R_IMM(6)
    R4_S_ADD_CO_U32      26, 14, 26
    R4_S_ADD_CO_CI_U32   27, 15, R_IMM(0)

    ; Loop K=2048 -> 2 iters of 1024 K-elems
    R4_S_MOV_B32         28, R_IMM(0)
    R4_S_MOV_B32         29, R_IMM(2)
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; v5 = expert_acc

.k_lp:
    R4_GLOBAL_LOAD_B128  16, 2, 24, 0               ; v[16:19] = 32 FP4 nibbles
    R4_GLOBAL_LOAD_U8    6,  0, 26, 0               ; v6 = e8m0 scale
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 6, R_IMM(23), 6            ; scale f32
    R4_V_MOV_B32_E32     7, R_IMM(0)                ; block_dot

    %assign _d 0
    %rep 4
        R4_GLOBAL_LOAD_B128  8,  3, 20, (_d * 32)
        R4_GLOBAL_LOAD_B128  12, 3, 20, (_d * 32 + 16)

        ; Issue ALL 8 DS_LOAD_B32 for this dword in parallel while mid loads!
        %assign _n 0
        %rep 8
            %if _n == 0
                R4_V_AND_B32_E32     20, R_IMM(15), (16 + _d)
            %elif _n == 7
                R4_V_LSHRREV_B32_E32 20, R_IMM(28), (16 + _d)
            %else
                R4_V_LSHRREV_B32_E32 20, R_IMM(_n * 4), (16 + _d)
                R4_V_AND_B32_E32     20, R_IMM(15), 20
            %endif
            R4_V_LSHLREV_B32_E32 20, R_IMM(2), 20
            R4_DS_LOAD_B32       (22 + _n), 20, 0
            %assign _n _n + 1
        %endrep
        R4_S_WAIT_LOADCNT    0
        R4_S_WAIT_DSCNT      0
        %assign _n 0
        %rep 8
            R4_V_FMAC_F32_E32    7, R_VSRC(22 + _n), (8 + _n)
            %assign _n _n + 1
        %endrep
        %assign _d _d + 1
    %endrep

    R4_V_FMAC_F32_E32    5, R_VSRC(7), 6

    R4_S_ADD_CO_U32      20, 20, 31
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      24, 24, 30
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, R_IMM(32)
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, R_IMM(1)
    R4_S_CMP_LT_U32      28, 29
    R4_S_CBRANCH_SCC1    .k_lp

    R4_V_FMAC_F32_E32    1, 23, 5

.next_slot:
    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 16
    R4_S_CBRANCH_SCC1    .slot_lp

    R4_WAVE32_SUM_F32    1, 7

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_LSHL_B32        19, 2, R_IMM(2)
    R4_V_MOV_B32_E32     2, 19
    R4_GLOBAL_STORE_B32  2, 1, 4, 0
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
