; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_moe_q4k.asm - RDNA4 (gfx1201) DP4A Batched 8-Expert Q4_K GEMV
; Uses hardware V_DOT4_I32_IU8 (Q4_K x Q8_1): processes ENTIRE 256-elem
; super-block in ONE pass of 32 lanes (1 coalesced B32 load of qs[128])!
;
; Kernarg (56B):
;   +0x00: u64 y
;   +0x08: u64 W_base
;   +0x10: u64 x_q8_1     (Q8_1 blocks, 40 bytes / 32 elements)
;   +0x18: u64 topk_ids   (u32[8])
;   +0x20: u64 topk_w     (0 => batched gate/up [8*M]; non-zero => fused down-reduce [M])
;   +0x28: u32 M          (512 for gate/up, 2048 for down)
;   +0x2C: u32 K          (multiple of 256)
;   +0x30: u32 n_experts  (8)
;   +0x34: u32 exp_stride (bytes per expert)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 56, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid_x
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W_base, s[8:9]=x_q8_1, s[10:11]=topk_ids
    R4_S_LOAD_B128       28, 0, 32                  ; s[28:29]=topk_w, s30=M, s31=K
    R4_S_LOAD_B64        32, 0, 48                  ; s32=n_experts, s33=exp_stride
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         40, 6
    R4_S_MOV_B32         41, 7
    R4_S_MOV_B32         42, 8
    R4_S_MOV_B32         43, 9

    ; Common constants
    R4_S_LSHR_B32        12, 31, R_IMM(8)           ; s12 = n_sblks = K >> 8
    R4_S_MOV_B32_LIT     16, 144                    ; Q4_K super-block bytes
    R4_S_MOV_B32_LIT     17, 320                    ; 8 * 40 bytes per super-block in Q8_1
    R4_S_MUL_I32         13, 12, 16                 ; s13 = row_bytes
    R4_S_MUL_I32         44, 12, 17                 ; s44 = x_q8_1 stride per expert (n_sblks * 320)

    ; Precompute SWAR masks in SGPRs
    R4_S_MOV_B32_LIT     50, 0x3F3F3F3F
    R4_S_MOV_B32_LIT     51, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     52, 0x30303030
    R4_S_MOV_B32_LIT     53, 0xBE000000             ; -0.125f (1/8 for 8 lanes per sub-block)

    ; Per-lane offsets (g = lane >> 3 in 0..3, l = lane & 7 in 0..7):
    ;   v3  = lane * 4                 (qs[128] coalesced B32 offset!)
    ;   v21 = g * 80                   (dx0, sx0 B64 offset in x_q8_1)
    ;   v22 = g * 80 + 8 + l * 4       (qx0 B32 offset in x_q8_1)
    ;   v23 = (g & 1) * 16             (bit offset for sc[2g] / m[2g])
    ;   v24 = (g & 1) * 16 + 8         (bit offset for sc[2g+1] / m[2g+1])
    ;   v25 = g                        (for g >= 2 select)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0             ; v3 = lane * 4
    R4_V_LSHRREV_B32_E32 25, R_IMM(3), 0            ; v25 = g (0..3)
    R4_S_MOV_B32_LIT     14, 80
    R4_V_MUL_LO_U32      21, R_VSRC(25), 14         ; v21 = g * 80
    R4_V_AND_B32_E32     22, R_IMM(7), 0            ; l = 0..7
    R4_V_LSHLREV_B32_E32 22, R_IMM(2), 22           ; l * 4
    R4_V_ADD_NC_U32_E32  22, R_IMM(8), 22           ; l * 4 + 8
    R4_V_ADD_NC_U32_E32  22, R_VSRC(21), 22         ; v22 = g * 80 + 8 + l * 4
    R4_V_AND_B32_E32     23, R_IMM(1), 25           ; g & 1
    R4_V_LSHLREV_B32_E32 23, R_IMM(4), 23           ; (g & 1) * 16
    R4_V_ADD_NC_U32_E32  24, R_IMM(8), 23           ; (g & 1) * 16 + 8
    R4_V_MOV_B32_E32     20, R_IMM(0)               ; v20 = total_acc

    R4_S_OR_B32          36, 28, 29
    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC0    .mode_down

    ; Mode A: Gate/Up (B=1 or B=4): tok = tgid >> 12, slot = (tgid >> 9) & 7, row = tgid & 511
    R4_S_LSHR_B32        47, 2, R_IMM(12)           ; s47 = tok (0..3)
    R4_S_LSHL_B32        14, 47, R_IMM(5)           ; tok * 32
    R4_S_ADD_CO_U32      10, 10, 14
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_MUL_I32         14, 47, 44                 ; tok * (n_sblks * 320) = tok * 2560
    R4_S_ADD_CO_U32      42, 42, 14
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)
    R4_S_LSHR_B32        34, 2, R_IMM(9)
    R4_S_AND_B32         34, 34, R_IMM(7)           ; s34 = slot (0..7)
    R4_S_MOV_B32_LIT     38, 511
    R4_S_AND_B32         38, 2, 38                  ; s38 = row (0..511)
    R4_S_MUL_I32         39, 38, 13
    R4_S_ADD_CO_U32      45, 34, R_IMM(1)
    R4_S_MOV_B32         46, R_IMM(0)
    R4_S_BRANCH          .exp_loop

.mode_down:
    ; Mode B: Down-Reduce (B=1 or B=4): tok = tgid >> 11, row = tgid & 2047
    R4_S_LSHR_B32        47, 2, R_IMM(11)           ; s47 = tok (0..3)
    R4_S_LSHL_B32        14, 47, R_IMM(5)           ; tok * 32
    R4_S_ADD_CO_U32      10, 10, 14
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, 14
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_LSHL_B32        14, 44, R_IMM(3)           ; 8 * 640 = 5120
    R4_S_MUL_I32         14, 47, 14                 ; tok * 5120
    R4_S_ADD_CO_U32      42, 42, 14
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)
    R4_S_MOV_B32_LIT     38, 2047
    R4_S_AND_B32         38, 2, 38                  ; row = tgid & 2047
    R4_S_MOV_B32         34, R_IMM(0)
    R4_S_MUL_I32         39, 38, 13
    R4_S_MOV_B32         45, 32
    R4_S_MOV_B32         46, R_IMM(1)

.exp_loop:
    R4_S_LSHL_B32        36, 34, R_IMM(2)
    R4_S_ADD_CO_U32      48, 10, 36
    R4_S_ADD_CO_CI_U32   49, 11, R_IMM(0)
    R4_S_LOAD_B32        35, 48, 0

    R4_S_CMP_EQ_U32      46, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_w_load
    R4_S_ADD_CO_U32      48, 28, 36
    R4_S_ADD_CO_CI_U32   49, 29, R_IMM(0)
    R4_S_LOAD_B32        37, 48, 0
.no_w_load:
    R4_S_WAIT_KMCNT      0

    R4_S_MUL_I32         14, 35, 33
    R4_S_ADD_CO_U32      6, 40, 14
    R4_S_ADD_CO_CI_U32   7, 41, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 39
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MOV_B32         8, 42
    R4_S_MOV_B32         9, 43
    R4_S_CMP_EQ_U32      46, R_IMM(0)
    R4_S_CBRANCH_SCC1    .x_ready
    R4_S_MUL_I32         14, 34, 44
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
.x_ready:

    R4_S_MOV_B32         15, R_IMM(0)
    R4_V_MOV_B32_E32     1, R_IMM(0)

.sb_loop:
    ; Issue ALL loads for entire 256-elem super-block at once!
    R4_S_LOAD_B128       20, 6, 0                   ; s20={dmin,d}, s21..s23=scales[12]
    R4_GLOBAL_LOAD_B32   6, 3, 6, 16                ; v6 = qs[lane*4 .. +3] (ALL 128B!)
    R4_GLOBAL_LOAD_B64   8, 21, 8, 0                ; v8=dx0, v9=sx0
    R4_GLOBAL_LOAD_B32   7, 22, 8, 0                ; v7=qx0 (4 x i8)
    R4_GLOBAL_LOAD_B64   10, 21, 8, 40              ; v10=dx1, v11=sx1
    R4_GLOBAL_LOAD_B32   12, 22, 8, 40              ; v12=qx1 (4 x i8)
    R4_S_WAIT_KMCNT      0

    ; SWAR unpack all 8 scales & 8 mins while VMEM loads are in flight!
    R4_V_CVT_F32_F16_E32 4, 20                      ; v4 = float(d)
    R4_S_LSHR_B32        20, 20, R_IMM(16)
    R4_V_CVT_F32_F16_E32 5, 20                      ; v5 = float(dmin)

    R4_S_AND_B32         24, 21, 50                 ; s24 = sc[0..3]
    R4_S_AND_B32         25, 22, 50                 ; s25 = m[0..3]
    R4_S_AND_B32         26, 23, 51                 ; scales[8..11] & 0x0F
    R4_S_LSHR_B32        14, 21, R_IMM(2)
    R4_S_AND_B32         14, 14, 52                 ; (scales[0..3]>>2) & 0x30
    R4_S_OR_B32          26, 26, 14                 ; s26 = sc[4..7]
    R4_S_LSHR_B32        27, 23, R_IMM(4)
    R4_S_AND_B32         27, 27, 51                 ; (scales[8..11]>>4) & 0x0F
    R4_S_LSHR_B32        14, 22, R_IMM(2)
    R4_S_AND_B32         14, 14, 52                 ; (scales[4..7]>>2) & 0x30
    R4_S_OR_B32          27, 27, 14                 ; s27 = m[4..7]

    ; Select sc_word (v13) and m_word (v14) based on g >= 2
    R4_V_MOV_B32_E32     15, 26
    R4_V_MOV_B32_E32     16, 27
    R4_V_CMP_LE_U32_E32  R_IMM(2), 25               ; vcc = (2 <= g)
    R4_V_CNDMASK_B32_E32 13, 24, 15                 ; v13 = g<2 ? sc[0..3] : sc[4..7]
    R4_V_CNDMASK_B32_E32 14, 25, 16                 ; v14 = g<2 ? m[0..3]  : m[4..7]

    ; Extract sc0, m0 (for 2g) and sc1, m1 (for 2g+1)
    R4_V_BFE_U32         15, R_VSRC(13), R_VSRC(23), R_IMM(8) ; sc0
    R4_V_BFE_U32         16, R_VSRC(14), R_VSRC(23), R_IMM(8) ; m0
    R4_V_BFE_U32         17, R_VSRC(13), R_VSRC(24), R_IMM(8) ; sc1
    R4_V_BFE_U32         18, R_VSRC(14), R_VSRC(24), R_IMM(8) ; m1
    R4_V_CVT_F32_U32_E32 15, R_VSRC(15)
    R4_V_CVT_F32_U32_E32 16, R_VSRC(16)
    R4_V_CVT_F32_U32_E32 17, R_VSRC(17)
    R4_V_CVT_F32_U32_E32 18, R_VSRC(18)
    R4_V_MUL_F32_E32     15, R_VSRC(4), 15          ; d * sc0
    R4_V_MUL_F32_E32     16, R_VSRC(5), 16          ; dmin * m0
    R4_V_MUL_F32_E32     17, R_VSRC(4), 17          ; d * sc1
    R4_V_MUL_F32_E32     18, R_VSRC(5), 18          ; dmin * m1

    R4_S_WAIT_LOADCNT    0

    ; DP4A low nibbles (4 MACs, values 0..15 fit in signed i8!) + min correction
    R4_V_AND_B32_E32     13, 51, 6                  ; q_lo = qs & 0x0F0F0F0F
    R4_V_DOT4_I32_I8     13, R_VSRC(7), R_VSRC(13), R_IMM(0)
    R4_V_CVT_F32_I32_E32 13, R_VSRC(13)
    R4_V_MUL_F32_E32     15, R_VSRC(15), 8          ; d * sc0 * dx0
    R4_V_FMAC_F32_E32    1, R_VSRC(15), 13
    R4_V_MUL_F32_E32     16, R_VSRC(16), 9          ; dmin * m0 * sx0
    R4_V_FMAC_F32_E32    1, 53, 16                  ; acc -= 0.125 * dmin * m0 * sx0

    ; DP4A high nibbles (4 MACs) + min correction
    R4_V_LSHRREV_B32_E32 14, R_IMM(4), 6
    R4_V_AND_B32_E32     14, 51, 14                 ; q_hi = (qs>>4) & 0x0F0F0F0F
    R4_V_DOT4_I32_I8     14, R_VSRC(12), R_VSRC(14), R_IMM(0)
    R4_V_CVT_F32_I32_E32 14, R_VSRC(14)
    R4_V_MUL_F32_E32     17, R_VSRC(17), 10         ; d * sc1 * dx1
    R4_V_FMAC_F32_E32    1, R_VSRC(17), 14
    R4_V_MUL_F32_E32     18, R_VSRC(18), 11         ; dmin * m1 * sx1
    R4_V_FMAC_F32_E32    1, 53, 18                  ; acc -= 0.125 * dmin * m1 * sx1

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC1    .sb_loop

    R4_S_CMP_EQ_U32      46, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done_exps
    R4_V_FMAC_F32_E32    20, 37, 1

    R4_S_ADD_CO_U32      34, 34, R_IMM(1)
    R4_S_CMP_LT_U32      34, 45
    R4_S_CBRANCH_SCC1    .exp_loop

    R4_V_MOV_B32_E32     1, R_VSRC(20)

.done_exps:
    R4_WAVE32_SUM_F32    1, 7

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        18, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 18
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  2, 1, 4, 0
    R4_S_ENDPGM
