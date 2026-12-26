; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ergo_moe_dn_m32_n256_k256_df.asm - ergo_moe_dn_m32_n256_k256_b3.asm for a down pass that starts without a barrier:
; waits for its expert tile's flags. Written by gen/gen_moe_df.py, which describes the protocol.
%include "gfx1250_ext.inc"

    G1250_KERNEL_DESC_FULL 131680, 0, 88, 0xc00f000f, 0x00000384, 0x00000220, 0x0408, 0x0000  ; lds, private, kernarg, rsrc1, rsrc2, rsrc3, code_props, preload

code_start:
    G1250_S_SETREG_IMM32_B32 HWREG(1, 25, 1), 0x1                              ; 00000: s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1
    G1250_S_MOV_B64 64, R_IMM(0)                                               ; 00008: s_mov_b64 s[64:65], 0
    G1250_V_NOP                                                                ; 0000c: v_nop
    G1250_GLOBAL_PREFETCH_B8 0, 0, 64, 0, M_SCOPE_SE                           ; 00010: global_prefetch_b8 v0, s[64:65] scope:SCOPE_SE
    G1250_S_SETREG_IMM32_B32 HWREG(26, 0, 2), 0x2                              ; 0001c: s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2
    G1250_S_LOAD_B128 96, 0, 72, S_NULL
    G1250_S_LOAD_B32 101, 0, 64, S_NULL
    G1250_S_LOAD_B64 102, 0, 56, S_NULL
    G1250_S_WAIT_KMCNT 0
    G1250_S_LSHR_B32 104, S_TTMP(9), R_IMM(5)
    G1250_S_AND_B32 105, S_TTMP(9), R_IMM(31)
    G1250_S_MUL_I32 100, 105, 101
    R4_S_ADD_CO_U32 100, 100, 104
    G1250_S_LOAD_B32 105, 102, 0, S_NULL
    G1250_S_ABS_I32 2, 100                                               ; 00024: s_abs_i32 s2, ttmp9
    G1250_S_MOV_B32 3, R_IMM(0)                                                ; 00028: s_mov_b32 s3, 0
    G1250_S_MOV_B32 28, R_IMM(1)                                               ; 0002c: s_mov_b32 s28, 1
    G1250_S_LOAD_B96 4, 0, 56, S_NULL, M_NV                                    ; 00030: s_load_b96 s[4:6], s[0:1], 0x38 nv
    G1250_S_WAIT_KMCNT 0x0                                                     ; 00038: s_wait_kmcnt 0x0
    G1250_S_ABS_I32 7, 6                                                       ; 0003c: s_abs_i32 s7, s6
    G1250_S_XOR_B32 8, 100, 6                                            ; 00040: s_xor_b32 s8, ttmp9, s6
    G1250_S_CVT_F32_U32 9, 7                                                   ; 00044: s_cvt_f32_u32 s9, s7
    G1250_S_ASHR_I32 8, 8, R_IMM(31)                                           ; 00048: s_ashr_i32 s8, s8, 31
    G1250_S_SUB_CO_I32 10, R_IMM(0), 7                                         ; 0004c: s_sub_co_i32 s10, 0, s7
    G1250_S_LOAD_B32 4, 4, 0                                                   ; 00050: s_load_b32 s4, s[4:5], 0x0
    G1250_S_WAIT_XCNT 0x0                                                      ; 00058: s_wait_xcnt 0x0
    G1250_V_S_RCP_F32 5, 9, R_IMM(0), R_IMM(0)                                 ; 0005c: v_s_rcp_f32 s5, s9
    G1250_S_DELAY_ALU 0x595                                                    ; 00064: s_delay_alu instid0(TRANS32_DEP_1) | instskip(NEXT) | instid1(SALU_CYCLE_3)
    G1250_S_MUL_F32 5, 5, S_LIT32, 0x4f7ffffe                                  ; 00068: s_mul_f32 s5, s5, 0x4f7ffffe
    G1250_S_CVT_U32_F32 5, 5                                                   ; 00070: s_cvt_u32_f32 s5, s5
    G1250_S_DELAY_ALU 0x49b                                                    ; 00074: s_delay_alu instid0(SALU_CYCLE_3) | instskip(NEXT) | instid1(SALU_CYCLE_1)
    G1250_S_MUL_I32 10, 10, 5                                                  ; 00078: s_mul_i32 s10, s10, s5
    G1250_S_MUL_HI_U32 9, 5, 10                                                ; 0007c: s_mul_hi_u32 s9, s5, s10
    G1250_S_DELAY_ALU 0x499                                                    ; 00080: s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
    G1250_S_ADD_CO_I32 5, 5, 9                                                 ; 00084: s_add_co_i32 s5, s5, s9
    G1250_S_MUL_HI_U32 5, 2, 5                                                 ; 00088: s_mul_hi_u32 s5, s2, s5
    G1250_S_DELAY_ALU 0x4b9                                                    ; 0008c: s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_2) | instid1(SALU_CYCLE_1)
    G1250_S_MUL_I32 9, 5, 7                                                    ; 00090: s_mul_i32 s9, s5, s7
    G1250_S_ADD_CO_I32 10, 5, R_IMM(1)                                         ; 00094: s_add_co_i32 s10, s5, 1
    G1250_S_SUB_CO_I32 2, 2, 9                                                 ; 00098: s_sub_co_i32 s2, s2, s9
    G1250_S_SUB_CO_I32 9, 2, 7                                                 ; 0009c: s_sub_co_i32 s9, s2, s7
    G1250_S_CMP_GE_U32 2, 7                                                    ; 000a0: s_cmp_ge_u32 s2, s7
    G1250_S_CSELECT_B32 5, 10, 5                                               ; 000a4: s_cselect_b32 s5, s10, s5
    G1250_S_CSELECT_B32 2, 9, 2                                                ; 000a8: s_cselect_b32 s2, s9, s2
    G1250_S_ADD_CO_I32 9, 5, R_IMM(1)                                          ; 000ac: s_add_co_i32 s9, s5, 1
    G1250_S_CMP_GE_U32 2, 7                                                    ; 000b0: s_cmp_ge_u32 s2, s7
    G1250_S_CSELECT_B32 2, 9, 5                                                ; 000b4: s_cselect_b32 s2, s9, s5
    G1250_S_DELAY_ALU 0x499                                                    ; 000b8: s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
    G1250_S_XOR_B32 2, 2, 8                                                    ; 000bc: s_xor_b32 s2, s2, s8
    G1250_S_SUB_CO_I32 33, 2, 8                                                ; 000c0: s_sub_co_i32 s33, s2, s8
    G1250_S_DELAY_ALU 0x499                                                    ; 000c4: s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
    G1250_S_MUL_I32 2, 33, 6                                                   ; 000c8: s_mul_i32 s2, s33, s6
    G1250_S_SUB_CO_I32 12, 100, 2                                        ; 000cc: s_sub_co_i32 s12, ttmp9, s2
    G1250_S_WAIT_KMCNT 0x0                                                     ; 000d0: s_wait_kmcnt 0x0
    G1250_S_CMP_LT_I32 12, 4                                                   ; 000d4: s_cmp_lt_i32 s12, s4
    G1250_S_CBRANCH_SCC0 L_010b8                                               ; 000d8: s_cbranch_scc0 1015
    G1250_S_LSHL_B32 34, 12, R_IMM(5)                                          ; 000dc: s_lshl_b32 s34, s12, 5
    G1250_S_BFE_U32 60, S_TTMP(8), S_LIT32, 0x50019                            ; 000e0: s_bfe_u32 s60, ttmp8, 0x50019
    G1250_S_ASHR_I32 13, 12, R_IMM(31)                                         ; 000e8: s_ashr_i32 s13, s12, 31
    G1250_S_BREV_B32 5, R_IMM(1)                                               ; 000ec: s_brev_b32 s5, 1
    G1250_S_LSHL_B32 22, 6, R_IMM(21)                                          ; 000f0: s_lshl_b32 s22, s6, 21
    G1250_S_LSHR_B32 23, 6, R_IMM(11)                                          ; 000f4: s_lshr_b32 s23, s6, 11
    G1250_S_MOV_B32 8, R_IMM(4)                                                ; 000f8: s_mov_b32 s8, 4
    G1250_S_LSHL_B32 6, 33, R_IMM(4)                                           ; 000fc: s_lshl_b32 s6, s33, 4
    G1250_S_LSHL_B32 14, 33, R_IMM(3)                                          ; 00100: s_lshl_b32 s14, s33, 3
    G1250_S_MOV_B32 9, S_LIT32, 0x8000                                         ; 00104: s_mov_b32 s9, 0x8000
    G1250_S_MOV_B32 4, 3                                                       ; 0010c: s_mov_b32 s4, s3
    G1250_S_MOV_B32 10, 3                                                      ; 00110: s_mov_b32 s10, s3
    G1250_S_MOV_B32 11, 3                                                      ; 00114: s_mov_b32 s11, s3
    G1250_S_LSHL_B64 30, 12, R_IMM(2)                                          ; 00118: s_lshl_b64 s[30:31], s[12:13], 2
    G1250_S_ASHR_I32 7, 6, R_IMM(31)                                           ; 0011c: s_ashr_i32 s7, s6, 31
    G1250_S_SUB_CO_I32 2, S_LIT32, 6, 0x200                                    ; 00120: s_sub_co_i32 s2, 0x200, s6
    G1250_S_LSHL_B64 44, 6, R_IMM(15)                                          ; 00128: s_lshl_b64 s[44:45], s[6:7], 15
    G1250_S_MAX_I32 2, 2, R_IMM(0)                                             ; 0012c: s_max_i32 s2, s2, 0
    G1250_S_MOV_B32 16, R_IMM(2)                                               ; 00130: s_mov_b32 s16, 2
    G1250_S_MOV_B32 47, 3                                                      ; 00134: s_mov_b32 s47, s3
    G1250_S_MOVK_I32 25, 0x1000                                                ; 00138: s_movk_i32 s25, 0x1000
    G1250_S_MOV_B32 24, R_IMM(8)                                               ; 0013c: s_mov_b32 s24, 8
    G1250_S_BREV_B32 21, R_IMM(8)                                              ; 00140: s_brev_b32 s21, 8
    G1250_S_MOV_B32 20, S_LIT32, 0x7500000                                     ; 00144: s_mov_b32 s20, 0x7500000
    G1250_V_AND_B32_E32 3, R_IMM(31), 0                                        ; 0014c: v_and_b32_e32 v3, 31, v0
    G1250_S_MOV_B32 26, 3                                                      ; 00150: s_mov_b32 s26, s3
    G1250_S_MOV_B32 27, 3                                                      ; 00154: s_mov_b32 s27, s3
    G1250_V_LSHLREV_B32_E32 4, R_IMM(8), 0                                     ; 00158: v_lshlrev_b32_e32 v4, 8, v0
    G1250_S_MOV_B32 49, 3                                                      ; 0015c: s_mov_b32 s49, s3
    G1250_V_OR_B32_E32 2, 34, 3                                                ; 00160: v_or_b32_e32 v2, s34, v3
    G1250_V_DUAL3 VOPD3_MOV_B32, 122, R_IMM(0), 0, 0, VOPD3_BITOP2_B32, 1, R_IMM(16), 0, 64 ; 00164: v_dual_mov_b32 v122, 0 :: v_dual_bitop2_b32 v1, 16, v0 bitop3:0x40
    G1250_V_LSHL_OR_B32 138, 60, R_IMM(5), R_VSRC(3)                           ; 00170: v_lshl_or_b32 v138, s60, 5, v3
    G1250_S_DELAY_ALU 0x243                                                    ; 00178: s_delay_alu instid0(VALU_DEP_3) | instskip(SKIP_3) | instid1(VALU_DEP_4)
    G1250_V_DUAL3 VOPD3_LSHLREV_B32, 139, R_IMM(3), 3, 0, VOPD3_LSHLREV_B32, 2, R_IMM(7), 2, 0 ; 0017c: v_dual_lshlrev_b32 v139, 3, v3 :: v_dual_lshlrev_b32 v2, 7, v2
    G1250_V_LSHLREV_B32_E32 140, R_IMM(4), 3                                   ; 00188: v_lshlrev_b32_e32 v140, 4, v3
    G1250_V_AND_B32_E32 141, S_LIT32, 4, 0xf00                                 ; 0018c: v_and_b32_e32 v141, 0xf00, v4
    G1250_V_DUAL VOPD_MOV_B32, 123, R_VSRC(122), 0, VOPD_MOV_B32, 124, R_VSRC(122), 0 ; 00194: v_dual_mov_b32 v123, v122 :: v_dual_mov_b32 v124, v122
    G1250_V_DUAL3 VOPD3_ASHRREV_I32, 3, R_IMM(31), 2, 0, VOPD3_MOV_B32, 125, R_VSRC(122), 0, 0 ; 0019c: v_dual_ashrrev_i32 v3, 31, v2 :: v_dual_mov_b32 v125, v122
    G1250_S_MOV_B32 18, 3                                                      ; 001a8: s_mov_b32 s18, s3
    G1250_S_MOV_B32 19, 3                                                      ; 001ac: s_mov_b32 s19, s3
    G1250_S_MOV_B32 56, 3                                                      ; 001b0: s_mov_b32 s56, s3
    G1250_S_MOV_B32 12, 20                                                     ; 001b4: s_mov_b32 s12, s20
    G1250_S_MOV_B32 13, 21                                                     ; 001b8: s_mov_b32 s13, s21
    G1250_S_MOV_B32 17, 25                                                     ; 001bc: s_mov_b32 s17, s25
    G1250_S_MOV_B32 57, 16                                                     ; 001c0: s_mov_b32 s57, s16
    G1250_V_DUAL VOPD_MOV_B32, 126, R_VSRC(122), 0, VOPD_MOV_B32, 127, R_VSRC(122), 0 ; 001c4: v_dual_mov_b32 v126, v122 :: v_dual_mov_b32 v127, v122
    G1250_V_DUAL VOPD_MOV_B32, 128, R_VSRC(122), 0, VOPD_MOV_B32, 129, R_VSRC(122), 0 ; 001cc: v_dual_mov_b32 v128, v122 :: v_dual_mov_b32 v129, v122
    G1250_V_DUAL VOPD_MOV_B32, 114, R_VSRC(122), 0, VOPD_MOV_B32, 115, R_VSRC(122), 0 ; 001d4: v_dual_mov_b32 v114, v122 :: v_dual_mov_b32 v115, v122
    G1250_V_DUAL VOPD_MOV_B32, 116, R_VSRC(122), 0, VOPD_MOV_B32, 117, R_VSRC(122), 0 ; 001dc: v_dual_mov_b32 v116, v122 :: v_dual_mov_b32 v117, v122
    G1250_V_DUAL VOPD_MOV_B32, 118, R_VSRC(122), 0, VOPD_MOV_B32, 119, R_VSRC(122), 0 ; 001e4: v_dual_mov_b32 v118, v122 :: v_dual_mov_b32 v119, v122
    G1250_V_DUAL VOPD_MOV_B32, 120, R_VSRC(122), 0, VOPD_MOV_B32, 121, R_VSRC(122), 0 ; 001ec: v_dual_mov_b32 v120, v122 :: v_dual_mov_b32 v121, v122
    G1250_V_DUAL VOPD_MOV_B32, 106, R_VSRC(122), 0, VOPD_MOV_B32, 107, R_VSRC(122), 0 ; 001f4: v_dual_mov_b32 v106, v122 :: v_dual_mov_b32 v107, v122
    G1250_V_DUAL VOPD_MOV_B32, 108, R_VSRC(122), 0, VOPD_MOV_B32, 109, R_VSRC(122), 0 ; 001fc: v_dual_mov_b32 v108, v122 :: v_dual_mov_b32 v109, v122
    G1250_V_DUAL VOPD_MOV_B32, 110, R_VSRC(122), 0, VOPD_MOV_B32, 111, R_VSRC(122), 0 ; 00204: v_dual_mov_b32 v110, v122 :: v_dual_mov_b32 v111, v122
    G1250_V_DUAL VOPD_MOV_B32, 112, R_VSRC(122), 0, VOPD_MOV_B32, 113, R_VSRC(122), 0 ; 0020c: v_dual_mov_b32 v112, v122 :: v_dual_mov_b32 v113, v122
    G1250_V_DUAL VOPD_MOV_B32, 66, R_VSRC(122), 0, VOPD_MOV_B32, 67, R_VSRC(122), 0 ; 00214: v_dual_mov_b32 v66, v122 :: v_dual_mov_b32 v67, v122
    G1250_V_DUAL VOPD_MOV_B32, 68, R_VSRC(122), 0, VOPD_MOV_B32, 69, R_VSRC(122), 0 ; 0021c: v_dual_mov_b32 v68, v122 :: v_dual_mov_b32 v69, v122
    G1250_V_DUAL VOPD_MOV_B32, 70, R_VSRC(122), 0, VOPD_MOV_B32, 71, R_VSRC(122), 0 ; 00224: v_dual_mov_b32 v70, v122 :: v_dual_mov_b32 v71, v122
    G1250_V_DUAL VOPD_MOV_B32, 72, R_VSRC(122), 0, VOPD_MOV_B32, 73, R_VSRC(122), 0 ; 0022c: v_dual_mov_b32 v72, v122 :: v_dual_mov_b32 v73, v122
    G1250_V_DUAL VOPD_MOV_B32, 74, R_VSRC(122), 0, VOPD_MOV_B32, 75, R_VSRC(122), 0 ; 00234: v_dual_mov_b32 v74, v122 :: v_dual_mov_b32 v75, v122
    G1250_V_DUAL VOPD_MOV_B32, 76, R_VSRC(122), 0, VOPD_MOV_B32, 77, R_VSRC(122), 0 ; 0023c: v_dual_mov_b32 v76, v122 :: v_dual_mov_b32 v77, v122
    G1250_V_DUAL VOPD_MOV_B32, 78, R_VSRC(122), 0, VOPD_MOV_B32, 79, R_VSRC(122), 0 ; 00244: v_dual_mov_b32 v78, v122 :: v_dual_mov_b32 v79, v122
    G1250_V_DUAL VOPD_MOV_B32, 80, R_VSRC(122), 0, VOPD_MOV_B32, 81, R_VSRC(122), 0 ; 0024c: v_dual_mov_b32 v80, v122 :: v_dual_mov_b32 v81, v122
    G1250_V_DUAL VOPD_MOV_B32, 82, R_VSRC(122), 0, VOPD_MOV_B32, 83, R_VSRC(122), 0 ; 00254: v_dual_mov_b32 v82, v122 :: v_dual_mov_b32 v83, v122
    G1250_V_DUAL VOPD_MOV_B32, 84, R_VSRC(122), 0, VOPD_MOV_B32, 85, R_VSRC(122), 0 ; 0025c: v_dual_mov_b32 v84, v122 :: v_dual_mov_b32 v85, v122
    G1250_V_DUAL VOPD_MOV_B32, 86, R_VSRC(122), 0, VOPD_MOV_B32, 87, R_VSRC(122), 0 ; 00264: v_dual_mov_b32 v86, v122 :: v_dual_mov_b32 v87, v122
    G1250_V_DUAL VOPD_MOV_B32, 88, R_VSRC(122), 0, VOPD_MOV_B32, 89, R_VSRC(122), 0 ; 0026c: v_dual_mov_b32 v88, v122 :: v_dual_mov_b32 v89, v122
    G1250_V_DUAL VOPD_MOV_B32, 90, R_VSRC(122), 0, VOPD_MOV_B32, 91, R_VSRC(122), 0 ; 00274: v_dual_mov_b32 v90, v122 :: v_dual_mov_b32 v91, v122
    G1250_V_DUAL VOPD_MOV_B32, 92, R_VSRC(122), 0, VOPD_MOV_B32, 93, R_VSRC(122), 0 ; 0027c: v_dual_mov_b32 v92, v122 :: v_dual_mov_b32 v93, v122
    G1250_V_DUAL VOPD_MOV_B32, 94, R_VSRC(122), 0, VOPD_MOV_B32, 95, R_VSRC(122), 0 ; 00284: v_dual_mov_b32 v94, v122 :: v_dual_mov_b32 v95, v122
    G1250_V_DUAL VOPD_MOV_B32, 96, R_VSRC(122), 0, VOPD_MOV_B32, 97, R_VSRC(122), 0 ; 0028c: v_dual_mov_b32 v96, v122 :: v_dual_mov_b32 v97, v122
    G1250_V_DUAL VOPD_MOV_B32, 98, R_VSRC(122), 0, VOPD_MOV_B32, 99, R_VSRC(122), 0 ; 00294: v_dual_mov_b32 v98, v122 :: v_dual_mov_b32 v99, v122
    G1250_V_DUAL VOPD_MOV_B32, 100, R_VSRC(122), 0, VOPD_MOV_B32, 101, R_VSRC(122), 0 ; 0029c: v_dual_mov_b32 v100, v122 :: v_dual_mov_b32 v101, v122
    G1250_V_DUAL VOPD_MOV_B32, 102, R_VSRC(122), 0, VOPD_MOV_B32, 103, R_VSRC(122), 0 ; 002a4: v_dual_mov_b32 v102, v122 :: v_dual_mov_b32 v103, v122
    G1250_V_DUAL VOPD_MOV_B32, 104, R_VSRC(122), 0, VOPD_MOV_B32, 105, R_VSRC(122), 0 ; 002ac: v_dual_mov_b32 v104, v122 :: v_dual_mov_b32 v105, v122
    G1250_V_ADD3_U32 142, S_LIT32, R_IMM(0), R_VSRC(139), 0, 0x1ff60           ; 002b4: v_add3_u32 v142, 0x1ff60, 0, v139
    G1250_V_ADD3_U32 8, S_LIT32, R_IMM(0), R_VSRC(139), 0, 0x20060             ; 002c0: v_add3_u32 v8, 0x20060, 0, v139
    G1250_V_DUAL3 VOPD3_LSHRREV_B32, 143, R_IMM(4), 141, 0, VOPD3_LSHLREV_B32, 9, R_IMM(2), 138, 0 ; 002cc: v_dual_lshrrev_b32 v143, 4, v141 :: v_dual_lshlrev_b32 v9, 2, v138
    G1250_S_CLAUSE 0x1                                                         ; 002d8: s_clause 0x1
    G1250_S_LOAD_B256 36, 0, 0, S_NULL, M_NV                                   ; 002dc: s_load_b256 s[36:43], s[0:1], 0x0 nv
    G1250_S_LOAD_B128 52, 0, 32, S_NULL, M_NV                                  ; 002e4: s_load_b128 s[52:55], s[0:1], 0x20 nv
    G1250_S_WAIT_KMCNT 0x0                                                     ; 002ec: s_wait_kmcnt 0x0
    G1250_V_ADD_NC_U64_E32 4, 40, 2                                            ; 002f0: v_add_nc_u64_e32 v[4:5], s[40:41], v[2:3]
    G1250_S_DELAY_ALU 0x1                                                      ; 002f4: s_delay_alu instid0(VALU_DEP_1)
    G1250_V_ADD_NC_U64_E32 6, R_IMM(8), 4                                      ; 002f8: v_add_nc_u64_e32 v[6:7], 8, v[4:5]
    G1250_V_ADD_NC_U64_E32 130, R_IMM(16), 4                                   ; 002fc: v_add_nc_u64_e32 v[130:131], 16, v[4:5]
    G1250_S_ADD_NC_U64 0, 54, 30                                               ; 00300: s_add_nc_u64 s[0:1], s[54:55], s[30:31]
    G1250_S_BITSET1_B32 39, R_IMM(31)                                          ; 00304: s_bitset1_b32 s39, 31
    G1250_S_LOAD_B32 30, 0, 0                                                  ; 00308: s_load_b32 s30, s[0:1], 0x0
    G1250_S_ADD_NC_U64 54, 38, S_LIT32, 0x100                                  ; 00310: s_add_nc_u64 s[54:55], s[38:39], 0x100
    G1250_S_WAIT_XCNT 0x0                                                      ; 00318: s_wait_xcnt 0x0
    G1250_S_ADD_NC_U64 0, 54, S_LIT32, 0x100                                   ; 0031c: s_add_nc_u64 s[0:1], s[54:55], 0x100
    G1250_S_WAIT_KMCNT 0x0                                                     ; 00324: s_wait_kmcnt 0x0
    G1250_S_ASHR_I32 31, 30, R_IMM(31)                                         ; 00328: s_ashr_i32 s31, s30, 31
    G1250_S_DELAY_ALU 0x9                                                      ; 0032c: s_delay_alu instid0(SALU_CYCLE_1)
    G1250_S_LSHL_B64 50, 30, R_IMM(24)                                         ; 00330: s_lshl_b64 s[50:51], s[30:31], 24
    G1250_S_LSHL_B64 30, 30, R_IMM(20)                                         ; 00334: s_lshl_b64 s[30:31], s[30:31], 20
    G1250_S_ADD_NC_U64 62, 42, 50                                              ; 00338: s_add_nc_u64 s[62:63], s[42:43], s[50:51]
    G1250_S_ADD_NC_U64 50, 52, 30                                              ; 0033c: s_add_nc_u64 s[50:51], s[52:53], s[30:31]
    G1250_S_BITSET1_B32 63, R_IMM(31)                                          ; 00340: s_bitset1_b32 s63, 31
    G1250_S_BITSET1_B32 51, R_IMM(31)                                          ; 00344: s_bitset1_b32 s51, 31
    G1250_S_CMP_GT_I32 6, R_NEG(1)                                             ; 00348: s_cmp_gt_i32 s6, -1
    G1250_S_ADD_NC_U64 6, 62, 44                                               ; 0034c: s_add_nc_u64 s[6:7], s[62:63], s[44:45]
    G1250_S_CSELECT_B32 15, 2, R_IMM(0)                                        ; 00350: s_cselect_b32 s15, s2, 0
    G1250_S_AND_B32 61, 60, R_IMM(3)                                           ; 00354: s_and_b32 s61, s60, 3
    G1250_S_ASHR_I32 35, 34, R_IMM(31)                                         ; 00358: s_ashr_i32 s35, s34, 31
    G1250_S_LSHL_B32 29, 61, R_IMM(2)                                          ; 0035c: s_lshl_b32 s29, s61, 2
    G1250_S_LSHL_B32 2, 61, R_IMM(17)                                          ; 00360: s_lshl_b32 s2, s61, 17
    G1250_S_LSHL_B32 48, 61, R_IMM(13)                                         ; 00364: s_lshl_b32 s48, s61, 13
    G1250_S_SUB_CO_I32 15, 15, 29                                              ; 00368: s_sub_co_i32 s15, s15, s29
    G1250_S_ADD_NC_U64 30, 6, 2                                                ; 0036c: s_add_nc_u64 s[30:31], s[6:7], s[2:3]
    G1250_S_MAX_I32 7, 15, R_IMM(0)                                            ; 00370: s_max_i32 s7, s15, 0
    G1250_S_MOV_B32 29, 48                                                     ; 00374: s_mov_b32 s29, s48
    G1250_S_LSHL_B32 6, 7, R_IMM(16)                                           ; 00378: s_lshl_b32 s6, s7, 16
    G1250_S_LSHR_B32 7, 7, R_IMM(16)                                           ; 0037c: s_lshr_b32 s7, s7, 16
    G1250_S_LSHL_B64 42, 34, R_IMM(12)                                         ; 00380: s_lshl_b64 s[42:43], s[34:35], 12
    G1250_S_BITSET1_B32 7, R_IMM(27)                                           ; 00384: s_bitset1_b32 s7, 27
    G1250_S_ADD_NC_U64 38, 42, 38                                              ; 00388: s_add_nc_u64 s[38:39], s[42:43], s[38:39]
    G1250_TENSOR_LOAD_TO_LDS 28, 4                                             ; 0038c: tensor_load_to_lds s[28:31], s[4:11]
    G1250_S_LSHR_B64 22, 22, R_IMM(16)                                         ; 00398: s_lshr_b64 s[22:23], s[22:23], 16
    G1250_S_MUL_I32 58, 61, S_LIT32, 0x880                                     ; 0039c: s_mul_i32 s58, s61, 0x880
    G1250_S_SUB_CO_I32 15, 22, 34                                              ; 003a4: s_sub_co_i32 s15, s22, s34
    G1250_S_MUL_I32 59, 61, S_LIT32, 0x220                                     ; 003a8: s_mul_i32 s59, s61, 0x220
    G1250_S_MAX_I32 15, 15, R_IMM(0)                                           ; 003b0: s_max_i32 s15, s15, 0
    G1250_S_CMP_GT_I32 34, R_NEG(1)                                            ; 003b4: s_cmp_gt_i32 s34, -1
    G1250_S_ADD_NC_U64 52, 62, S_LIT32, 0x800                                  ; 003b8: s_add_nc_u64 s[52:53], s[62:63], 0x800
    G1250_S_CSELECT_B32 15, 15, R_IMM(0)                                       ; 003c0: s_cselect_b32 s15, s15, 0
    G1250_S_LSHL_B32 22, 61, R_IMM(3)                                          ; 003c4: s_lshl_b32 s22, s61, 3
    G1250_S_LSHL_B32 46, 61, R_IMM(15)                                         ; 003c8: s_lshl_b32 s46, s61, 15
    G1250_S_ADD_CO_I32 29, 58, S_LIT32, 0x18000                                ; 003cc: s_add_co_i32 s29, s58, 0x18000
    G1250_S_SUB_CO_I32 15, 15, 22                                              ; 003d4: s_sub_co_i32 s15, s15, s22
    G1250_S_ADD_NC_U64 30, 38, 46                                              ; 003d8: s_add_nc_u64 s[30:31], s[38:39], s[46:47]
    G1250_S_MAX_I32 23, 15, R_IMM(0)                                           ; 003dc: s_max_i32 s23, s15, 0
    G1250_S_ASHR_I32 15, 14, R_IMM(31)                                         ; 003e0: s_ashr_i32 s15, s14, 31
    G1250_S_LSHL_B32 22, 23, R_IMM(16)                                         ; 003e4: s_lshl_b32 s22, s23, 16
    G1250_S_LSHR_B32 23, 23, R_IMM(16)                                         ; 003e8: s_lshr_b32 s23, s23, 16
    G1250_S_LSHL_B64 38, 14, R_IMM(12)                                         ; 003ec: s_lshl_b64 s[38:39], s[14:15], 12
    G1250_S_BITSET1_B32 23, R_IMM(24)                                          ; 003f0: s_bitset1_b32 s23, 24
    G1250_S_SUB_CO_I32 15, S_LIT32, 14, 0x100                                  ; 003f4: s_sub_co_i32 s15, 0x100, s14
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 003fc: s_wait_tensorcnt 0xa
    G1250_S_MOV_B32 101, S_VCC_LO
    G1250_S_WAIT_KMCNT 0
    G1250_S_CMP_LT_U32 104, 105
    G1250_S_CBRANCH_SCC0 .df_go
    G1250_V_MBCNT_LO_U32_B32 154, R_NEG(1), R_IMM(0)
    G1250_V_LSHLREV_B32_E32 154, R_IMM(3), 154
    G1250_S_LSHL_B32 104, 104, R_IMM(8)
    G1250_V_ADD_NC_U32_E32 154, 104, 154
    G1250_S_WAIT_ALU 0x0f9f
.df_poll:
    G1250_GLOBAL_LOAD_B64 150, 154, 96, 0, M_SCOPE_DEV
    G1250_S_WAIT_LOADCNT 0
    G1250_V_XOR_B32_E32 150, 98, 150
    G1250_V_XOR_B32_E32 151, 98, 151
    G1250_V_OR_B32_E32 150, R_VSRC(150), 151
    G1250_V_CMP_NE_U32_E32 R_IMM(0), 150
    G1250_S_WAIT_ALU 0x0f9f
    R4_S_CBRANCH_VCCNZ .df_poll
    G1250_S_MOV_B32 S_VCC_LO, 101
    G1250_S_WAIT_ALU 0x0000
.df_go:
    G1250_TENSOR_LOAD_TO_LDS 28, 20                                            ; 00400: tensor_load_to_lds s[28:31], s[20:27]
    G1250_S_MAX_I32 29, 15, R_IMM(0)                                           ; 0040c: s_max_i32 s29, s15, 0
    G1250_S_CMP_GT_I32 14, R_NEG(1)                                            ; 00410: s_cmp_gt_i32 s14, -1
    G1250_S_ADD_NC_U64 14, 50, 38                                              ; 00414: s_add_nc_u64 s[14:15], s[50:51], s[38:39]
    G1250_S_CSELECT_B32 30, 29, R_IMM(0)                                       ; 00418: s_cselect_b32 s30, s29, 0
    G1250_S_LSHL_B32 31, 61, R_IMM(1)                                          ; 0041c: s_lshl_b32 s31, s61, 1
    G1250_S_ADD_CO_I32 29, 59, S_LIT32, 0x1e5f0                                ; 00420: s_add_co_i32 s29, s59, 0x1e5f0
    G1250_S_SUB_CO_I32 62, 30, 31                                              ; 00428: s_sub_co_i32 s62, s30, s31
    G1250_S_ADD_NC_U64 30, 14, 48                                              ; 0042c: s_add_nc_u64 s[30:31], s[14:15], s[48:49]
    G1250_S_MAX_I32 15, 62, R_IMM(0)                                           ; 00430: s_max_i32 s15, s62, 0
    G1250_S_ADD_NC_U64 62, 50, S_LIT32, 0x100                                  ; 00434: s_add_nc_u64 s[62:63], s[50:51], 0x100
    G1250_S_LSHL_B32 14, 15, R_IMM(16)                                         ; 0043c: s_lshl_b32 s14, s15, 16
    G1250_S_LSHR_B32 15, 15, R_IMM(16)                                         ; 00440: s_lshr_b32 s15, s15, 16
    G1250_S_ADD_NC_U64 64, 52, 44                                              ; 00444: s_add_nc_u64 s[64:65], s[52:53], s[44:45]
    G1250_S_BITSET1_B32 15, R_IMM(24)                                          ; 00448: s_bitset1_b32 s15, 24
    G1250_S_CMP_EQ_U32 61, R_IMM(0)                                            ; 0044c: s_cmp_eq_u32 s61, 0
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 00450: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS 28, 12                                            ; 00454: tensor_load_to_lds s[28:31], s[12:19]
    G1250_S_CSELECT_B32 S_VCC_LO, R_NEG(1), R_IMM(0)                           ; 00460: s_cselect_b32 vcc_lo, -1, 0
    G1250_S_ADD_NC_U64 50, 52, S_LIT32, 0x800                                  ; 00464: s_add_nc_u64 s[50:51], s[52:53], 0x800
    G1250_S_ADD_NC_U64 52, 62, S_LIT32, 0x100                                  ; 0046c: s_add_nc_u64 s[52:53], s[62:63], 0x100
    G1250_S_ADD_NC_U64 66, 42, 54                                              ; 00474: s_add_nc_u64 s[66:67], s[42:43], s[54:55]
    G1250_S_ADD_NC_U64 62, 62, 38                                              ; 00478: s_add_nc_u64 s[62:63], s[62:63], s[38:39]
    G1250_S_ADD_NC_U64 30, 64, 2                                               ; 0047c: s_add_nc_u64 s[30:31], s[64:65], s[2:3]
    G1250_V_DUAL VOPD_CNDMASK_B32, 3, S_LIT32, 142, VOPD_CNDMASK_B32, 4, S_LIT32, 8, 0x7fffffff ; 00480: v_dual_cndmask_b32 v3, 0x7fffffff, v142 :: v_dual_cndmask_b32 v4, 0x7fffffff, v8
    G1250_S_LSHL_B32 54, 60, R_IMM(11)                                         ; 0048c: s_lshl_b32 s54, s60, 11
    G1250_S_ADD_CO_I32 29, 48, S_LIT32, 0x8000                                 ; 00490: s_add_co_i32 s29, s48, 0x8000
    G1250_S_AND_B32 54, 54, S_LIT32, 0x1800                                    ; 00498: s_and_b32 s54, s54, 0x1800
    G1250_S_LSHL_B32 55, 60, R_IMM(6)                                          ; 004a0: s_lshl_b32 s55, s60, 6
    G1250_V_ADD3_U32 144, R_IMM(0), 54, R_VSRC(140)                            ; 004a4: v_add3_u32 v144, 0, s54, v140
    G1250_S_WAIT_ALU 0xf9f                                                     ; 004ac: s_wait_alu depctr_va_vdst(0)
    G1250_GLOBAL_LOAD_ASYNC_TO_LDS_B64 3, 2, 40                                ; 004b0: global_load_async_to_lds_b64 v3, v2, s[40:41]
    G1250_S_WAIT_XCNT 0x0                                                      ; plasm: xcnt WAR fix
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 004bc: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS 28, 4                                             ; 004c0: tensor_load_to_lds s[28:31], s[4:11]
    G1250_S_AND_B32 30, 55, R_IMM(64)                                          ; 004cc: s_and_b32 s30, s55, 64
    G1250_S_ADD_CO_I32 29, 58, S_LIT32, 0x1a200                                ; 004d0: s_add_co_i32 s29, s58, 0x1a200
    G1250_S_WAIT_ALU 0xff83                                                    ; 004d8: s_wait_alu depctr_vm_vsrc(0)
    G1250_V_LSHL_OR_B32 2, R_VSRC(1), R_IMM(5), 30                             ; 004dc: v_lshl_or_b32 v2, v1, 5, s30
    G1250_S_DELAY_ALU 0xa1                                                     ; 004e4: s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)
    G1250_V_AND_OR_B32 145, S_LIT32, R_VSRC(9), R_VSRC(2), 0, 0x13c            ; 004e8: v_and_or_b32 v145, 0x13c, v9, v2
    G1250_S_ADD_NC_U64 30, 66, 46                                              ; 004f4: s_add_nc_u64 s[30:31], s[66:67], s[46:47]
    G1250_V_LSHRREV_B32_E32 2, R_IMM(4), 145                                   ; 004f8: v_lshrrev_b32_e32 v2, 4, v145
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 004fc: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS 28, 20                                            ; 00500: tensor_load_to_lds s[28:31], s[20:27]
    G1250_S_DELAY_ALU 0x1                                                      ; 0050c: s_delay_alu instid0(VALU_DEP_1)
    G1250_V_AND_B32_E32 146, R_IMM(48), 2                                      ; 00510: v_and_b32_e32 v146, 48, v2
    G1250_S_ADD_CO_I32 29, 59, S_LIT32, 0x1ee70                                ; 00514: s_add_co_i32 s29, s59, 0x1ee70
    G1250_S_ADD_NC_U64 30, 62, 48                                              ; 0051c: s_add_nc_u64 s[30:31], s[62:63], s[48:49]
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 00520: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS 28, 12                                            ; 00524: tensor_load_to_lds s[28:31], s[12:19]
    G1250_GLOBAL_LOAD_ASYNC_TO_LDS_B64 4, 6, S_NULL                            ; 00530: global_load_async_to_lds_b64 v4, v[6:7], off
    G1250_S_WAIT_XCNT 0x0                                                      ; plasm: xcnt WAR fix
L_0053c:
    G1250_S_ADD_NC_U64 30, 50, 44                                              ; 0053c: s_add_nc_u64 s[30:31], s[50:51], s[44:45]
    G1250_S_MUL_HI_U32 29, 57, S_LIT32, 0xaaaaaaab                             ; 00540: s_mul_hi_u32 s29, s57, 0xaaaaaaab
    G1250_S_ADD_NC_U64 30, 30, 2                                               ; 00548: s_add_nc_u64 s[30:31], s[30:31], s[2:3]
    G1250_S_LSHR_B32 29, 29, R_IMM(1)                                          ; 0054c: s_lshr_b32 s29, s29, 1
    G1250_S_ADD_NC_U64 40, 0, 42                                               ; 00550: s_add_nc_u64 s[40:41], s[0:1], s[42:43]
    G1250_S_MUL_I32 29, 29, R_IMM(3)                                           ; 00554: s_mul_i32 s29, s29, 3
    G1250_S_ADD_NC_U64 60, 52, 38                                              ; 00558: s_add_nc_u64 s[60:61], s[52:53], s[38:39]
    G1250_S_SUB_CO_I32 55, 57, 29                                              ; 0055c: s_sub_co_i32 s55, s57, s29
    G1250_S_MUL_HI_U32 62, 56, S_LIT32, 0xaaaaaaab                             ; 00560: s_mul_hi_u32 s62, s56, 0xaaaaaaab
    G1250_S_LSHL_B32 29, 55, R_IMM(15)                                         ; 00568: s_lshl_b32 s29, s55, 15
    G1250_S_LSHL_B32 63, 55, R_IMM(13)                                         ; 0056c: s_lshl_b32 s63, s55, 13
    G1250_S_ADD_CO_I32 29, 48, 29                                              ; 00570: s_add_co_i32 s29, s48, s29
    G1250_S_LSHL_B32 64, 55, R_IMM(9)                                          ; 00574: s_lshl_b32 s64, s55, 9
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 00578: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS 28, 4                                             ; 0057c: tensor_load_to_lds s[28:31], s[4:11]
    G1250_V_NOP                                                                ; 00588: v_nop
    G1250_V_NOP                                                                ; 0058c: v_nop
    G1250_V_NOP                                                                ; 00590: v_nop
    G1250_V_NOP                                                                ; plasm: WMMA hazard fix
    G1250_V_LSHL_ADD_U32 2, 55, R_IMM(8), R_VSRC(142)                          ; 00594: v_lshl_add_u32 v2, s55, 8, v142
    G1250_S_DELAY_ALU 0x1                                                      ; 0059c: s_delay_alu instid0(VALU_DEP_1)
    G1250_V_CNDMASK_B32_E32 2, S_LIT32, 2, 0x7fffffff                          ; 005a0: v_cndmask_b32_e32 v2, 0x7fffffff, v2, vcc_lo
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 005a8: s_barrier_signal -1
    G1250_S_ADD_CO_I32 29, 63, S_LIT32, 0x18000                                ; 005ac: s_add_co_i32 s29, s63, 0x18000
    G1250_S_ADD_NC_U64 30, 40, 46                                              ; 005b4: s_add_nc_u64 s[30:31], s[40:41], s[46:47]
    G1250_S_ADD_CO_I32 29, 29, 64                                              ; 005b8: s_add_co_i32 s29, s29, s64
    G1250_S_LSHL_B32 40, 55, R_IMM(11)                                         ; 005bc: s_lshl_b32 s40, s55, 11
    G1250_S_ADD_CO_I32 29, 29, 58                                              ; 005c0: s_add_co_i32 s29, s29, s58
    G1250_S_LSHL_B32 41, 55, R_IMM(7)                                          ; 005c4: s_lshl_b32 s41, s55, 7
    G1250_S_ADD_CO_I32 40, 40, S_LIT32, 0x1e5f0                                ; 005c8: s_add_co_i32 s40, s40, 0x1e5f0
    G1250_S_LSHR_B32 55, 62, R_IMM(1)                                          ; 005d0: s_lshr_b32 s55, s62, 1
    G1250_S_ADD_CO_I32 40, 40, 41                                              ; 005d4: s_add_co_i32 s40, s40, s41
    G1250_S_MUL_I32 55, 55, R_IMM(3)                                           ; 005d8: s_mul_i32 s55, s55, 3
    G1250_S_ADD_NC_U64 50, 50, S_LIT32, 0x800                                  ; 005dc: s_add_nc_u64 s[50:51], s[50:51], 0x800
    G1250_S_SUB_CO_I32 41, 56, 55                                              ; 005e4: s_sub_co_i32 s41, s56, s55
    G1250_S_ADD_NC_U64 0, 0, S_LIT32, 0x100                                    ; 005e8: s_add_nc_u64 s[0:1], s[0:1], 0x100
    G1250_S_LSHL_B32 55, 41, R_IMM(13)                                         ; 005f0: s_lshl_b32 s55, s41, 13
    G1250_S_LSHL_B32 62, 41, R_IMM(9)                                          ; 005f4: s_lshl_b32 s62, s41, 9
    G1250_S_ADD_CO_I32 55, 55, S_LIT32, 0x18000                                ; 005f8: s_add_co_i32 s55, s55, 0x18000
    G1250_S_LSHL_B32 63, 41, R_IMM(11)                                         ; 00600: s_lshl_b32 s63, s41, 11
    G1250_S_LSHL_B32 64, 41, R_IMM(7)                                          ; 00604: s_lshl_b32 s64, s41, 7
    G1250_S_ADD_CO_I32 63, 63, S_LIT32, 0x1e5f0                                ; 00608: s_add_co_i32 s63, s63, 0x1e5f0
    G1250_S_ADD_NC_U64 52, 52, S_LIT32, 0x100                                  ; 00610: s_add_nc_u64 s[52:53], s[52:53], 0x100
    G1250_V_LSHL_ADD_U32 3, 41, R_IMM(15), R_VSRC(144)                         ; 00618: v_lshl_add_u32 v3, s41, 15, v144
    G1250_S_WAIT_ALU 0xff83                                                    ; 00620: s_wait_alu depctr_vm_vsrc(0)
    G1250_V_LSHL_ADD_U32 4, 41, R_IMM(8), R_VSRC(142)                          ; 00624: v_lshl_add_u32 v4, s41, 8, v142
    G1250_V_ADD3_U32 5, 55, 62, R_VSRC(1)                                      ; 0062c: v_add3_u32 v5, s55, s62, v1
    G1250_S_DELAY_ALU 0x1                                                      ; 00634: s_delay_alu instid0(VALU_DEP_1)
    G1250_V_ADD3_U32 14, R_VSRC(5), R_VSRC(141), R_VSRC(143)                   ; 00638: v_add3_u32 v14, v5, v141, v143
    G1250_S_ADD_CO_I32 63, 63, 64                                              ; 00640: s_add_co_i32 s63, s63, s64
    G1250_S_ADD_CO_I32 57, 57, R_IMM(1)                                        ; 00644: s_add_co_i32 s57, s57, 1
    G1250_S_ADD_CO_I32 56, 56, R_IMM(1)                                        ; 00648: s_add_co_i32 s56, s56, 1
    G1250_S_BARRIER_WAIT 0xffff                                                ; 0064c: s_barrier_wait 0xffff
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 00650: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS 28, 20                                            ; 00654: tensor_load_to_lds s[28:31], s[20:27]
    G1250_V_ADD3_U32 5, 63, R_VSRC(145), R_VSRC(146)                           ; 00660: v_add3_u32 v5, s63, v145, v146
    G1250_S_DELAY_ALU 0x1                                                      ; 00668: s_delay_alu instid0(VALU_DEP_1)
    G1250_V_ADD_NC_U32_E32 6, S_LIT32, 5, 0x400                                ; 0066c: v_add_nc_u32_e32 v6, 0x400, v5
    G1250_S_ADD_CO_I32 29, 40, 59                                              ; 00674: s_add_co_i32 s29, s40, s59
    G1250_S_ADD_NC_U64 30, 60, 48                                              ; 00678: s_add_nc_u64 s[30:31], s[60:61], s[48:49]
    G1250_S_CMP_LG_U32 56, R_IMM(14)                                           ; 0067c: s_cmp_lg_u32 s56, 14
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 00680: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS 28, 12                                            ; 00684: tensor_load_to_lds s[28:31], s[12:19]
    G1250_S_WAIT_ALU 0x6f9f                                                    ; 00690: s_wait_alu depctr_va_vdst(6)
    G1250_GLOBAL_LOAD_ASYNC_TO_LDS_B64 2, 130, S_NULL                          ; 00694: global_load_async_to_lds_b64 v2, v[130:131], off
    G1250_S_WAIT_XCNT 0x0                                                      ; plasm: xcnt WAR fix
    G1250_S_WAIT_ALU 0xff83                                                    ; 006a0: s_wait_alu depctr_vm_vsrc(0)
    G1250_V_ADD_NC_U64_E32 130, R_IMM(8), 130                                  ; 006a4: v_add_nc_u64_e32 v[130:131], 8, v[130:131]
    G1250_S_WAIT_TENSORCNT 0x8                                                 ; 006a8: s_wait_tensorcnt 0x8
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 006ac: s_barrier_signal -1
    G1250_S_BARRIER_WAIT 0xffff                                                ; 006b0: s_barrier_wait 0xffff
    G1250_S_WAIT_ALU 0x6f9f                                                    ; 006b4: s_wait_alu depctr_va_vdst(6)
    G1250_DS_LOAD_B128 148, 3                                                  ; 006b8: ds_load_b128 v[148:151], v3
    G1250_DS_LOAD_B128 152, 3, 512                                             ; 006c0: ds_load_b128 v[152:155], v3 offset:512
    G1250_DS_LOAD_B128 156, 3, 1024                                            ; 006c8: ds_load_b128 v[156:159], v3 offset:1024
    G1250_DS_LOAD_B128 160, 3, 1536                                            ; 006d0: ds_load_b128 v[160:163], v3 offset:1536
    G1250_DS_LOAD_B128 164, 3, 8192                                            ; 006d8: ds_load_b128 v[164:167], v3 offset:8192
    G1250_DS_LOAD_B128 168, 3, 8704                                            ; 006e0: ds_load_b128 v[168:171], v3 offset:8704
    G1250_DS_LOAD_B128 172, 3, 9216                                            ; 006e8: ds_load_b128 v[172:175], v3 offset:9216
    G1250_DS_LOAD_B128 176, 3, 9728                                            ; 006f0: ds_load_b128 v[176:179], v3 offset:9728
    G1250_DS_LOAD_B128 180, 3, 16384                                           ; 006f8: ds_load_b128 v[180:183], v3 offset:16384
    G1250_DS_LOAD_B128 184, 3, 16896                                           ; 00700: ds_load_b128 v[184:187], v3 offset:16896
    G1250_DS_LOAD_B128 188, 3, 17408                                           ; 00708: ds_load_b128 v[188:191], v3 offset:17408
    G1250_DS_LOAD_B128 192, 3, 17920                                           ; 00710: ds_load_b128 v[192:195], v3 offset:17920
    G1250_DS_LOAD_B128 196, 3, 24576                                           ; 00718: ds_load_b128 v[196:199], v3 offset:24576
    G1250_DS_LOAD_B128 200, 3, 25088                                           ; 00720: ds_load_b128 v[200:203], v3 offset:25088
    G1250_DS_LOAD_B128 204, 3, 25600                                           ; 00728: ds_load_b128 v[204:207], v3 offset:25600
    G1250_DS_LOAD_B128 208, 3, 26112                                           ; 00730: ds_load_b128 v[208:211], v3 offset:26112
    G1250_S_WAIT_TENSORCNT 0x6                                                 ; 00738: s_wait_tensorcnt 0x6
    G1250_S_WAIT_ASYNCCNT 0x0                                                  ; 0073c: s_wait_asynccnt 0x0
    G1250_S_WAIT_DSCNT 0x0                                                     ; 00740: s_wait_dscnt 0x0
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 00744: s_barrier_signal -1
    G1250_S_BARRIER_WAIT 0xffff                                                ; 00748: s_barrier_wait 0xffff
    G1250_S_WAIT_ALU 0x3f9f                                                    ; 0074c: s_wait_alu depctr_va_vdst(3)
    G1250_DS_LOAD_B128 34, 14                                                  ; 00750: ds_load_b128 v[34:37], v14
    G1250_DS_LOAD_B128 38, 14, 32                                              ; 00758: ds_load_b128 v[38:41], v14 offset:32
    G1250_DS_LOAD_B128 42, 14, 64                                              ; 00760: ds_load_b128 v[42:45], v14 offset:64
    G1250_DS_LOAD_B128 46, 14, 96                                              ; 00768: ds_load_b128 v[46:49], v14 offset:96
    G1250_S_WAIT_ALU 0x2f9f                                                    ; 00770: s_wait_alu depctr_va_vdst(2)
    G1250_DS_LOAD_2ADDR_B32 136, 5, 0, 32                                      ; 00774: ds_load_2addr_b32 v[136:137], v5 offset1:32
    G1250_DS_LOAD_B64 132, 4                                                   ; 0077c: ds_load_b64 v[132:133], v4
    G1250_S_WAIT_ALU 0x1f9f                                                    ; 00784: s_wait_alu depctr_va_vdst(1)
    G1250_DS_LOAD_2ADDR_B32 134, 6, 16, 48                                     ; 00788: ds_load_2addr_b32 v[134:135], v6 offset0:16 offset1:48
    G1250_DS_LOAD_B128 50, 14, 4352                                            ; 00790: ds_load_b128 v[50:53], v14 offset:4352
    G1250_DS_LOAD_B128 54, 14, 4384                                            ; 00798: ds_load_b128 v[54:57], v14 offset:4384
    G1250_DS_LOAD_B128 58, 14, 4416                                            ; 007a0: ds_load_b128 v[58:61], v14 offset:4416
    G1250_DS_LOAD_B128 62, 14, 4448                                            ; 007a8: ds_load_b128 v[62:65], v14 offset:4448
    G1250_DS_LOAD_B128 18, 14, 128                                             ; 007b0: ds_load_b128 v[18:21], v14 offset:128
    G1250_DS_LOAD_B128 22, 14, 160                                             ; 007b8: ds_load_b128 v[22:25], v14 offset:160
    G1250_DS_LOAD_B128 26, 14, 192                                             ; 007c0: ds_load_b128 v[26:29], v14 offset:192
    G1250_DS_LOAD_B128 30, 14, 224                                             ; 007c8: ds_load_b128 v[30:33], v14 offset:224
    G1250_S_WAIT_ALU 0xff9b                                                    ; 007d0: s_wait_alu depctr_vm_vsrc(6)
    G1250_DS_LOAD_B128 2, 14, 4480                                             ; 007d4: ds_load_b128 v[2:5], v14 offset:4480
    G1250_DS_LOAD_B128 6, 14, 4512                                             ; 007dc: ds_load_b128 v[6:9], v14 offset:4512
    G1250_DS_LOAD_B128 10, 14, 4544                                            ; 007e4: ds_load_b128 v[10:13], v14 offset:4544
    G1250_S_WAIT_ALU 0xff83                                                    ; 007ec: s_wait_alu depctr_vm_vsrc(0)
    G1250_DS_LOAD_B128 14, 14, 4576                                            ; 007f0: ds_load_b128 v[14:17], v14 offset:4576
    G1250_S_WAIT_DSCNT 0xd                                                     ; 007f8: s_wait_dscnt 0xd
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 122, R_VSRC(148), R_VSRC(34), R_VSRC(122), R_VSRC(136), R_VSRC(132), WMMA_A_FMT(MATRIX_FMT_FP4) ; 007fc: v_wmma_scale_f32_16x16x128_f8f6f4 v[122:129], v[148:155], v[34:49], v[122:129], v136, v132 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 114, R_VSRC(164), R_VSRC(34), R_VSRC(114), R_VSRC(136), R_VSRC(132), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 0080c: v_wmma_scale_f32_16x16x128_f8f6f4 v[114:121], v[164:171], v[34:49], v[114:121], v136, v132 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_DSCNT 0xc                                                     ; 0081c: s_wait_dscnt 0xc
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 106, R_VSRC(180), R_VSRC(34), R_VSRC(106), R_VSRC(134), R_VSRC(132), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00820: v_wmma_scale_f32_16x16x128_f8f6f4 v[106:113], v[180:187], v[34:49], v[106:113], v134, v132 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 66, R_VSRC(196), R_VSRC(34), R_VSRC(66), R_VSRC(134), R_VSRC(132), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00830: v_wmma_scale_f32_16x16x128_f8f6f4 v[66:73], v[196:203], v[34:49], v[66:73], v134, v132 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_DSCNT 0x8                                                     ; 00840: s_wait_dscnt 0x8
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 74, R_VSRC(148), R_VSRC(50), R_VSRC(74), R_VSRC(136), R_VSRC(132), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 00844: v_wmma_scale_f32_16x16x128_f8f6f4 v[74:81], v[148:155], v[50:65], v[74:81], v136, v132 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 82, R_VSRC(164), R_VSRC(50), R_VSRC(82), R_VSRC(136), R_VSRC(132), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 00854: v_wmma_scale_f32_16x16x128_f8f6f4 v[82:89], v[164:171], v[50:65], v[82:89], v136, v132 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 90, R_VSRC(180), R_VSRC(50), R_VSRC(90), R_VSRC(134), R_VSRC(132), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 00864: v_wmma_scale_f32_16x16x128_f8f6f4 v[90:97], v[180:187], v[50:65], v[90:97], v134, v132 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 98, R_VSRC(196), R_VSRC(50), R_VSRC(98), R_VSRC(134), R_VSRC(132), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 00874: v_wmma_scale_f32_16x16x128_f8f6f4 v[98:105], v[196:203], v[50:65], v[98:105], v134, v132 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_DSCNT 0x4                                                     ; 00884: s_wait_dscnt 0x4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 122, R_VSRC(156), R_VSRC(18), R_VSRC(122), R_VSRC(137), R_VSRC(133), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00888: v_wmma_scale_f32_16x16x128_f8f6f4 v[122:129], v[156:163], v[18:33], v[122:129], v137, v133 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 114, R_VSRC(172), R_VSRC(18), R_VSRC(114), R_VSRC(137), R_VSRC(133), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00898: v_wmma_scale_f32_16x16x128_f8f6f4 v[114:121], v[172:179], v[18:33], v[114:121], v137, v133 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 106, R_VSRC(188), R_VSRC(18), R_VSRC(106), R_VSRC(135), R_VSRC(133), WMMA_A_FMT(MATRIX_FMT_FP4) ; 008a8: v_wmma_scale_f32_16x16x128_f8f6f4 v[106:113], v[188:195], v[18:33], v[106:113], v135, v133 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 66, R_VSRC(204), R_VSRC(18), R_VSRC(66), R_VSRC(135), R_VSRC(133), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 008b8: v_wmma_scale_f32_16x16x128_f8f6f4 v[66:73], v[204:211], v[18:33], v[66:73], v135, v133 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_DSCNT 0x0                                                     ; 008c8: s_wait_dscnt 0x0
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 74, R_VSRC(156), R_VSRC(2), R_VSRC(74), R_VSRC(137), R_VSRC(133), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 008cc: v_wmma_scale_f32_16x16x128_f8f6f4 v[74:81], v[156:163], v[2:17], v[74:81], v137, v133 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 82, R_VSRC(172), R_VSRC(2), R_VSRC(82), R_VSRC(137), R_VSRC(133), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 008dc: v_wmma_scale_f32_16x16x128_f8f6f4 v[82:89], v[172:179], v[2:17], v[82:89], v137, v133 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 90, R_VSRC(188), R_VSRC(2), R_VSRC(90), R_VSRC(135), R_VSRC(133), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 008ec: v_wmma_scale_f32_16x16x128_f8f6f4 v[90:97], v[188:195], v[2:17], v[90:97], v135, v133 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 98, R_VSRC(204), R_VSRC(2), R_VSRC(98), R_VSRC(135), R_VSRC(133), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 008fc: v_wmma_scale_f32_16x16x128_f8f6f4 v[98:105], v[204:211], v[2:17], v[98:105], v135, v133 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_S_CBRANCH_SCC1 L_0053c                                               ; 0090c: s_cbranch_scc1 65291
    G1250_S_WAIT_TENSORCNT 0x5                                                 ; 00910: s_wait_tensorcnt 0x5
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 00914: s_barrier_signal -1
    G1250_V_NOP                                                                ; 00918: v_nop
    G1250_V_NOP                                                                ; 0091c: v_nop
    G1250_V_NOP                                                                ; 00920: v_nop
    G1250_V_NOP                                                                ; 00924: v_nop
    G1250_V_OR_B32_E32 2, 54, 140                                              ; 00928: v_or_b32_e32 v2, s54, v140
    G1250_V_AND_B32_E32 0, R_IMM(15), 0                                        ; 0092c: v_and_b32_e32 v0, 15, v0
    G1250_V_ADD3_U32 3, R_VSRC(146), R_VSRC(145), R_IMM(0)                     ; 00930: v_add3_u32 v3, v146, v145, 0
    G1250_V_DUAL3 VOPD3_ADD_NC_U32, 4, R_IMM(0), 139, 0, VOPD3_LSHRREV_B32, 5, R_IMM(1), 138, 0 ; 00938: v_dual_add_nc_u32 v4, 0, v139 :: v_dual_lshrrev_b32 v5, 1, v138
    G1250_S_DELAY_ALU 0x214                                                    ; 00944: s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
    G1250_V_ADD_NC_U32_E32 222, R_IMM(0), 2                                    ; 00948: v_add_nc_u32_e32 v222, 0, v2
    G1250_V_LSHL_OR_B32 1, R_VSRC(0), R_IMM(8), R_VSRC(1)                      ; 0094c: v_lshl_or_b32 v1, v0, 8, v1
    G1250_V_LSHLREV_B32_E32 2, R_IMM(4), 0                                     ; 00954: v_lshlrev_b32_e32 v2, 4, v0
    G1250_V_ADD_NC_U32_E32 6, S_LIT32, 3, 0x1f6f0                              ; 00958: v_add_nc_u32_e32 v6, 0x1f6f0, v3
    G1250_V_ADD_NC_U32_E32 7, S_LIT32, 4, 0x20160                              ; 00960: v_add_nc_u32_e32 v7, 0x20160, v4
    G1250_V_ADD_NC_U32_E32 8, S_LIT32, 222, 0x10000                            ; 00968: v_add_nc_u32_e32 v8, 0x10000, v222
    G1250_V_ADD_NC_U32_E32 230, S_LIT32, 3, 0x1e5f0                            ; 00970: v_add_nc_u32_e32 v230, 0x1e5f0, v3
    G1250_V_ADD3_U32 1, R_VSRC(1), R_VSRC(2), R_IMM(0)                         ; 00978: v_add3_u32 v1, v1, v2, 0
    G1250_V_ADD_NC_U32_E32 231, S_LIT32, 4, 0x1ff60                            ; 00980: v_add_nc_u32_e32 v231, 0x1ff60, v4
    G1250_V_DUAL3 VOPD3_LSHLREV_B32, 0, R_IMM(13), 0, 0, VOPD3_BITOP2_B32, 2, R_IMM(56), 5, 64 ; 00988: v_dual_lshlrev_b32 v0, 13, v0 :: v_dual_bitop2_b32 v2, 56, v5 bitop3:0x40
    G1250_V_ADD_NC_U32_E32 3, S_LIT32, 6, 0x400                                ; 00994: v_add_nc_u32_e32 v3, 0x400, v6
    G1250_S_WAIT_ALU 0xff83                                                    ; 0099c: s_wait_alu depctr_vm_vsrc(0)
    G1250_V_ADD_NC_U32_E32 14, S_LIT32, 1, 0x1c400                             ; 009a0: v_add_nc_u32_e32 v14, 0x1c400, v1
    G1250_V_ADD_NC_U32_E32 232, S_LIT32, 1, 0x18000                            ; 009a8: v_add_nc_u32_e32 v232, 0x18000, v1
    G1250_V_ADD_NC_U32_E32 233, S_LIT32, 230, 0x400                            ; 009b0: v_add_nc_u32_e32 v233, 0x400, v230
    G1250_V_OR_B32_E32 1, R_VSRC(2), 0                                         ; 009b8: v_or_b32_e32 v1, v2, v0
    G1250_V_OR_B32_E32 4, R_IMM(64), 2                                         ; 009bc: v_or_b32_e32 v4, 64, v2
    G1250_V_OR_B32_E32 5, S_LIT32, 2, 0x80                                     ; 009c0: v_or_b32_e32 v5, 0x80, v2
    G1250_V_OR_B32_E32 9, S_LIT32, 2, 0xc0                                     ; 009c8: v_or_b32_e32 v9, 0xc0, v2
    G1250_V_OR_B32_E32 10, S_LIT32, 0, 0x20000                                 ; 009d0: v_or_b32_e32 v10, 0x20000, v0
    G1250_S_DELAY_ALU 0x214                                                    ; 009d8: s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
    G1250_V_DUAL3 VOPD3_LSHLREV_B32, 234, R_IMM(1), 1, 0, VOPD3_BITOP2_B32, 1, R_VSRC(4), 0, 84 ; 009dc: v_dual_lshlrev_b32 v234, 1, v1 :: v_dual_bitop2_b32 v1, v4, v0 bitop3:0x54
    G1250_V_OR_B32_E32 11, R_VSRC(5), 0                                        ; 009e8: v_or_b32_e32 v11, v5, v0
    G1250_S_DELAY_ALU 0x214                                                    ; 009ec: s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
    G1250_V_OR_B32_E32 0, R_VSRC(9), 0                                         ; 009f0: v_or_b32_e32 v0, v9, v0
    G1250_V_OR_B32_E32 2, R_VSRC(2), 10                                        ; 009f4: v_or_b32_e32 v2, v2, v10
    G1250_V_OR_B32_E32 4, R_VSRC(4), 10                                        ; 009f8: v_or_b32_e32 v4, v4, v10
    G1250_V_OR_B32_E32 5, R_VSRC(5), 10                                        ; 009fc: v_or_b32_e32 v5, v5, v10
    G1250_V_DUAL3 VOPD3_LSHLREV_B32, 235, R_IMM(1), 1, 0, VOPD3_BITOP2_B32, 9, R_VSRC(9), 10, 84 ; 00a00: v_dual_lshlrev_b32 v235, 1, v1 :: v_dual_bitop2_b32 v9, v9, v10 bitop3:0x54
    G1250_S_BARRIER_WAIT 0xffff                                                ; 00a0c: s_barrier_wait 0xffff
    G1250_S_WAIT_ALU 0xef9f                                                    ; 00a10: s_wait_alu depctr_va_vdst(14)
    G1250_DS_LOAD_B128 130, 8                                                  ; 00a14: ds_load_b128 v[130:133], v8
    G1250_DS_LOAD_B128 134, 8, 512                                             ; 00a1c: ds_load_b128 v[134:137], v8 offset:512
    G1250_DS_LOAD_B128 138, 8, 1024                                            ; 00a24: ds_load_b128 v[138:141], v8 offset:1024
    G1250_DS_LOAD_B128 142, 8, 1536                                            ; 00a2c: ds_load_b128 v[142:145], v8 offset:1536
    G1250_DS_LOAD_B128 146, 8, 8192                                            ; 00a34: ds_load_b128 v[146:149], v8 offset:8192
    G1250_DS_LOAD_B128 150, 8, 8704                                            ; 00a3c: ds_load_b128 v[150:153], v8 offset:8704
    G1250_DS_LOAD_B128 154, 8, 9216                                            ; 00a44: ds_load_b128 v[154:157], v8 offset:9216
    G1250_DS_LOAD_B128 158, 8, 9728                                            ; 00a4c: ds_load_b128 v[158:161], v8 offset:9728
    G1250_DS_LOAD_B128 162, 8, 16384                                           ; 00a54: ds_load_b128 v[162:165], v8 offset:16384
    G1250_DS_LOAD_B128 166, 8, 16896                                           ; 00a5c: ds_load_b128 v[166:169], v8 offset:16896
    G1250_DS_LOAD_B128 170, 8, 17408                                           ; 00a64: ds_load_b128 v[170:173], v8 offset:17408
    G1250_DS_LOAD_B128 174, 8, 17920                                           ; 00a6c: ds_load_b128 v[174:177], v8 offset:17920
    G1250_DS_LOAD_B128 178, 8, 24576                                           ; 00a74: ds_load_b128 v[178:181], v8 offset:24576
    G1250_DS_LOAD_B128 182, 8, 25088                                           ; 00a7c: ds_load_b128 v[182:185], v8 offset:25088
    G1250_DS_LOAD_B128 186, 8, 25600                                           ; 00a84: ds_load_b128 v[186:189], v8 offset:25600
    G1250_DS_LOAD_B128 190, 8, 26112                                           ; 00a8c: ds_load_b128 v[190:193], v8 offset:26112
    G1250_V_DUAL3 VOPD3_LSHLREV_B32, 236, R_IMM(1), 11, 0, VOPD3_LSHLREV_B32, 237, R_IMM(1), 0, 0 ; 00a94: v_dual_lshlrev_b32 v236, 1, v11 :: v_dual_lshlrev_b32 v237, 1, v0
    G1250_V_DUAL3 VOPD3_LSHLREV_B32, 238, R_IMM(1), 2, 0, VOPD3_LSHLREV_B32, 239, R_IMM(1), 4, 0 ; 00aa0: v_dual_lshlrev_b32 v238, 1, v2 :: v_dual_lshlrev_b32 v239, 1, v4
    G1250_V_LSHLREV_B32_E32 240, R_IMM(1), 5                                   ; 00aac: v_lshlrev_b32_e32 v240, 1, v5
    G1250_V_LSHLREV_B32_E32 241, R_IMM(1), 9                                   ; 00ab0: v_lshlrev_b32_e32 v241, 1, v9
    G1250_S_MOV_B32 3, R_IMM(0)                                                ; 00ab4: s_mov_b32 s3, 0
    G1250_S_LSHL_B32 0, 33, R_IMM(8)                                           ; 00ab8: s_lshl_b32 s0, s33, 8
    G1250_S_LSHL_B64 4, 34, R_IMM(14)                                          ; 00abc: s_lshl_b64 s[4:5], s[34:35], 14
    G1250_S_MOV_B32 2, S_LIT32, 0xffffff                                       ; 00ac0: s_mov_b32 s2, 0xffffff
    G1250_S_ASHR_I32 1, 0, R_IMM(31)                                           ; 00ac8: s_ashr_i32 s1, s0, 31
    G1250_S_ADD_NC_U64 4, 36, 4                                                ; 00acc: s_add_nc_u64 s[4:5], s[36:37], s[4:5]
    G1250_S_LSHL_B64 0, 0, R_IMM(1)                                            ; 00ad0: s_lshl_b64 s[0:1], s[0:1], 1
    G1250_S_DELAY_ALU 0x499                                                    ; 00ad4: s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
    G1250_S_ADD_NC_U64 0, 4, 0                                                 ; 00ad8: s_add_nc_u64 s[0:1], s[4:5], s[0:1]
    G1250_S_OR_B64 0, 0, S_LIT64, 0xfc00000000000000                           ; 00adc: s_or_b64 s[0:1], s[0:1], 0xfc00000000000000
    G1250_S_WAIT_TENSORCNT 0x3                                                 ; 00ae8: s_wait_tensorcnt 0x3
    G1250_S_WAIT_ASYNCCNT 0x0                                                  ; 00aec: s_wait_asynccnt 0x0
    G1250_S_WAIT_DSCNT 0x0                                                     ; 00af0: s_wait_dscnt 0x0
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 00af4: s_barrier_signal -1
    G1250_S_BARRIER_WAIT 0xffff                                                ; 00af8: s_barrier_wait 0xffff
    G1250_DS_LOAD_B128 50, 14                                                  ; 00afc: ds_load_b128 v[50:53], v14
    G1250_DS_LOAD_B128 54, 14, 32                                              ; 00b04: ds_load_b128 v[54:57], v14 offset:32
    G1250_DS_LOAD_B128 58, 14, 64                                              ; 00b0c: ds_load_b128 v[58:61], v14 offset:64
    G1250_DS_LOAD_B128 62, 14, 96                                              ; 00b14: ds_load_b128 v[62:65], v14 offset:96
    G1250_S_WAIT_ALU 0x3f9f                                                    ; 00b1c: s_wait_alu depctr_va_vdst(3)
    G1250_DS_LOAD_2ADDR_B32 0, 6, 0, 32                                        ; 00b20: ds_load_2addr_b32 v[0:1], v6 offset1:32
    G1250_DS_LOAD_B64 226, 7                                                   ; 00b28: ds_load_b64 v[226:227], v7
    G1250_DS_LOAD_2ADDR_B32 228, 3, 16, 48                                     ; 00b30: ds_load_2addr_b32 v[228:229], v3 offset0:16 offset1:48
    G1250_DS_LOAD_B128 18, 14, 4352                                            ; 00b38: ds_load_b128 v[18:21], v14 offset:4352
    G1250_DS_LOAD_B128 22, 14, 4384                                            ; 00b40: ds_load_b128 v[22:25], v14 offset:4384
    G1250_DS_LOAD_B128 26, 14, 4416                                            ; 00b48: ds_load_b128 v[26:29], v14 offset:4416
    G1250_DS_LOAD_B128 30, 14, 4448                                            ; 00b50: ds_load_b128 v[30:33], v14 offset:4448
    G1250_DS_LOAD_B128 34, 14, 128                                             ; 00b58: ds_load_b128 v[34:37], v14 offset:128
    G1250_DS_LOAD_B128 38, 14, 160                                             ; 00b60: ds_load_b128 v[38:41], v14 offset:160
    G1250_DS_LOAD_B128 42, 14, 192                                             ; 00b68: ds_load_b128 v[42:45], v14 offset:192
    G1250_DS_LOAD_B128 46, 14, 224                                             ; 00b70: ds_load_b128 v[46:49], v14 offset:224
    G1250_S_WAIT_ALU 0x1f9b                                                    ; 00b78: s_wait_alu depctr_va_vdst(1) depctr_vm_vsrc(6)
    G1250_DS_LOAD_B128 2, 14, 4480                                             ; 00b7c: ds_load_b128 v[2:5], v14 offset:4480
    G1250_S_WAIT_ALU 0xf9f                                                     ; 00b84: s_wait_alu depctr_va_vdst(0)
    G1250_DS_LOAD_B128 6, 14, 4512                                             ; 00b88: ds_load_b128 v[6:9], v14 offset:4512
    G1250_DS_LOAD_B128 10, 14, 4544                                            ; 00b90: ds_load_b128 v[10:13], v14 offset:4544
    G1250_S_WAIT_ALU 0xff83                                                    ; 00b98: s_wait_alu depctr_vm_vsrc(0)
    G1250_DS_LOAD_B128 14, 14, 4576                                            ; 00b9c: ds_load_b128 v[14:17], v14 offset:4576
    G1250_S_WAIT_DSCNT 0xd                                                     ; 00ba4: s_wait_dscnt 0xd
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 122, R_VSRC(130), R_VSRC(50), R_VSRC(122), R_VSRC(0), R_VSRC(226), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00ba8: v_wmma_scale_f32_16x16x128_f8f6f4 v[122:129], v[130:137], v[50:65], v[122:129], v0, v226 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 114, R_VSRC(146), R_VSRC(50), R_VSRC(114), R_VSRC(0), R_VSRC(226), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00bb8: v_wmma_scale_f32_16x16x128_f8f6f4 v[114:121], v[146:153], v[50:65], v[114:121], v0, v226 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_TENSORCNT 0x2                                                 ; 00bc8: s_wait_tensorcnt 0x2
    G1250_S_WAIT_DSCNT 0x0                                                     ; 00bcc: s_wait_dscnt 0x0
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 00bd0: s_barrier_signal -1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 106, R_VSRC(162), R_VSRC(50), R_VSRC(106), R_VSRC(228), R_VSRC(226), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00bd4: v_wmma_scale_f32_16x16x128_f8f6f4 v[106:113], v[162:169], v[50:65], v[106:113], v228, v226 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 66, R_VSRC(178), R_VSRC(50), R_VSRC(66), R_VSRC(228), R_VSRC(226), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00be4: v_wmma_scale_f32_16x16x128_f8f6f4 v[66:73], v[178:185], v[50:65], v[66:73], v228, v226 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 74, R_VSRC(130), R_VSRC(18), R_VSRC(74), R_VSRC(0), R_VSRC(226), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 00bf4: v_wmma_scale_f32_16x16x128_f8f6f4 v[74:81], v[130:137], v[18:33], v[74:81], v0, v226 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 82, R_VSRC(146), R_VSRC(18), R_VSRC(82), R_VSRC(0), R_VSRC(226), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 00c04: v_wmma_scale_f32_16x16x128_f8f6f4 v[82:89], v[146:153], v[18:33], v[82:89], v0, v226 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 90, R_VSRC(162), R_VSRC(18), R_VSRC(90), R_VSRC(228), R_VSRC(226), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 00c14: v_wmma_scale_f32_16x16x128_f8f6f4 v[90:97], v[162:169], v[18:33], v[90:97], v228, v226 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_S_BARRIER_WAIT 0xffff                                                ; 00c24: s_barrier_wait 0xffff
    G1250_S_WAIT_ALU 0x4f9f                                                    ; 00c28: s_wait_alu depctr_va_vdst(4)
    G1250_DS_LOAD_B128 130, 222                                                ; 00c2c: ds_load_b128 v[130:133], v222
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 98, R_VSRC(178), R_VSRC(18), R_VSRC(98), R_VSRC(228), R_VSRC(226), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 00c34: v_wmma_scale_f32_16x16x128_f8f6f4 v[98:105], v[178:185], v[18:33], v[98:105], v228, v226 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_DS_LOAD_B128 134, 222, 512                                           ; 00c44: ds_load_b128 v[134:137], v222 offset:512
    G1250_S_WAIT_ALU 0x4f9f                                                    ; 00c4c: s_wait_alu depctr_va_vdst(4)
    G1250_DS_LOAD_B128 146, 222, 1024                                          ; 00c50: ds_load_b128 v[146:149], v222 offset:1024
    G1250_DS_LOAD_B128 150, 222, 1536                                          ; 00c58: ds_load_b128 v[150:153], v222 offset:1536
    G1250_S_WAIT_ALU 0x2f9f                                                    ; 00c60: s_wait_alu depctr_va_vdst(2)
    G1250_DS_LOAD_B128 162, 222, 8192                                          ; 00c64: ds_load_b128 v[162:165], v222 offset:8192
    G1250_DS_LOAD_B128 166, 222, 8704                                          ; 00c6c: ds_load_b128 v[166:169], v222 offset:8704
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 122, R_VSRC(138), R_VSRC(34), R_VSRC(122), R_VSRC(1), R_VSRC(227), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00c74: v_wmma_scale_f32_16x16x128_f8f6f4 v[122:129], v[138:145], v[34:49], v[122:129], v1, v227 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_S_WAIT_ALU 0x2f9f                                                    ; 00c84: s_wait_alu depctr_va_vdst(2)
    G1250_DS_LOAD_B128 178, 222, 9216                                          ; 00c88: ds_load_b128 v[178:181], v222 offset:9216
    G1250_DS_LOAD_B128 182, 222, 9728                                          ; 00c90: ds_load_b128 v[182:185], v222 offset:9728
    G1250_DS_LOAD_B128 194, 222, 16384                                         ; 00c98: ds_load_b128 v[194:197], v222 offset:16384
    G1250_DS_LOAD_B128 198, 222, 16896                                         ; 00ca0: ds_load_b128 v[198:201], v222 offset:16896
    G1250_DS_LOAD_B128 202, 222, 17408                                         ; 00ca8: ds_load_b128 v[202:205], v222 offset:17408
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 114, R_VSRC(154), R_VSRC(34), R_VSRC(114), R_VSRC(1), R_VSRC(227), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00cb0: v_wmma_scale_f32_16x16x128_f8f6f4 v[114:121], v[154:161], v[34:49], v[114:121], v1, v227 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_DS_LOAD_B128 206, 222, 17920                                         ; 00cc0: ds_load_b128 v[206:209], v222 offset:17920
    G1250_DS_LOAD_B128 210, 222, 24576                                         ; 00cc8: ds_load_b128 v[210:213], v222 offset:24576
    G1250_DS_LOAD_B128 214, 222, 25088                                         ; 00cd0: ds_load_b128 v[214:217], v222 offset:25088
    G1250_DS_LOAD_B128 218, 222, 25600                                         ; 00cd8: ds_load_b128 v[218:221], v222 offset:25600
    G1250_S_WAIT_ALU 0xff83                                                    ; 00ce0: s_wait_alu depctr_vm_vsrc(0)
    G1250_DS_LOAD_B128 222, 222, 26112                                         ; 00ce4: ds_load_b128 v[222:225], v222 offset:26112
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 106, R_VSRC(170), R_VSRC(34), R_VSRC(106), R_VSRC(229), R_VSRC(227), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00cec: v_wmma_scale_f32_16x16x128_f8f6f4 v[106:113], v[170:177], v[34:49], v[106:113], v229, v227 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 66, R_VSRC(186), R_VSRC(34), R_VSRC(66), R_VSRC(229), R_VSRC(227), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00cfc: v_wmma_scale_f32_16x16x128_f8f6f4 v[66:73], v[186:193], v[34:49], v[66:73], v229, v227 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 74, R_VSRC(138), R_VSRC(2), R_VSRC(74), R_VSRC(1), R_VSRC(227), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 00d0c: v_wmma_scale_f32_16x16x128_f8f6f4 v[74:81], v[138:145], v[2:17], v[74:81], v1, v227 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 82, R_VSRC(154), R_VSRC(2), R_VSRC(82), R_VSRC(1), R_VSRC(227), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 00d1c: v_wmma_scale_f32_16x16x128_f8f6f4 v[82:89], v[154:161], v[2:17], v[82:89], v1, v227 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 90, R_VSRC(170), R_VSRC(2), R_VSRC(90), R_VSRC(229), R_VSRC(227), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 00d2c: v_wmma_scale_f32_16x16x128_f8f6f4 v[90:97], v[170:177], v[2:17], v[90:97], v229, v227 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 98, R_VSRC(186), R_VSRC(2), R_VSRC(98), R_VSRC(229), R_VSRC(227), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 00d3c: v_wmma_scale_f32_16x16x128_f8f6f4 v[98:105], v[186:193], v[2:17], v[98:105], v229, v227 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_TENSORCNT 0x0                                                 ; 00d4c: s_wait_tensorcnt 0x0
    G1250_S_WAIT_ASYNCCNT 0x0                                                  ; 00d50: s_wait_asynccnt 0x0
    G1250_S_WAIT_DSCNT 0x0                                                     ; 00d54: s_wait_dscnt 0x0
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 00d58: s_barrier_signal -1
    G1250_S_BARRIER_WAIT 0xffff                                                ; 00d5c: s_barrier_wait 0xffff
    G1250_S_WAIT_ALU 0x8f9f                                                    ; 00d60: s_wait_alu depctr_va_vdst(8)
    G1250_DS_LOAD_B128 34, 232                                                 ; 00d64: ds_load_b128 v[34:37], v232
    G1250_DS_LOAD_B128 38, 232, 32                                             ; 00d6c: ds_load_b128 v[38:41], v232 offset:32
    G1250_DS_LOAD_B128 42, 232, 64                                             ; 00d74: ds_load_b128 v[42:45], v232 offset:64
    G1250_DS_LOAD_B128 46, 232, 96                                             ; 00d7c: ds_load_b128 v[46:49], v232 offset:96
    G1250_S_WAIT_ALU 0xf9f                                                     ; 00d84: s_wait_alu depctr_va_vdst(0)
    G1250_DS_LOAD_2ADDR_B32 16, 230, 0, 32                                     ; 00d88: ds_load_2addr_b32 v[16:17], v230 offset1:32
    G1250_DS_LOAD_B64 138, 231                                                 ; 00d90: ds_load_b64 v[138:139], v231
    G1250_DS_LOAD_B128 0, 232, 128                                             ; 00d98: ds_load_b128 v[0:3], v232 offset:128
    G1250_DS_LOAD_B128 4, 232, 160                                             ; 00da0: ds_load_b128 v[4:7], v232 offset:160
    G1250_DS_LOAD_B128 8, 232, 192                                             ; 00da8: ds_load_b128 v[8:11], v232 offset:192
    G1250_DS_LOAD_B128 12, 232, 224                                            ; 00db0: ds_load_b128 v[12:15], v232 offset:224
    G1250_DS_LOAD_2ADDR_B32 140, 233, 16, 48                                   ; 00db8: ds_load_2addr_b32 v[140:141], v233 offset0:16 offset1:48
    G1250_DS_LOAD_B128 50, 232, 4352                                           ; 00dc0: ds_load_b128 v[50:53], v232 offset:4352
    G1250_DS_LOAD_B128 54, 232, 4384                                           ; 00dc8: ds_load_b128 v[54:57], v232 offset:4384
    G1250_DS_LOAD_B128 58, 232, 4416                                           ; 00dd0: ds_load_b128 v[58:61], v232 offset:4416
    G1250_DS_LOAD_B128 62, 232, 4448                                           ; 00dd8: ds_load_b128 v[62:65], v232 offset:4448
    G1250_DS_LOAD_B128 18, 232, 4480                                           ; 00de0: ds_load_b128 v[18:21], v232 offset:4480
    G1250_DS_LOAD_B128 22, 232, 4512                                           ; 00de8: ds_load_b128 v[22:25], v232 offset:4512
    G1250_DS_LOAD_B128 26, 232, 4544                                           ; 00df0: ds_load_b128 v[26:29], v232 offset:4544
    G1250_DS_LOAD_B128 30, 232, 4576                                           ; 00df8: ds_load_b128 v[30:33], v232 offset:4576
    G1250_S_WAIT_DSCNT 0xd                                                     ; 00e00: s_wait_dscnt 0xd
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 122, R_VSRC(130), R_VSRC(34), R_VSRC(122), R_VSRC(16), R_VSRC(138), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00e04: v_wmma_scale_f32_16x16x128_f8f6f4 v[122:129], v[130:137], v[34:49], v[122:129], v16, v138 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 114, R_VSRC(162), R_VSRC(34), R_VSRC(114), R_VSRC(16), R_VSRC(138), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00e14: v_wmma_scale_f32_16x16x128_f8f6f4 v[114:121], v[162:169], v[34:49], v[114:121], v16, v138 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_DSCNT 0x8                                                     ; 00e24: s_wait_dscnt 0x8
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 106, R_VSRC(194), R_VSRC(34), R_VSRC(106), R_VSRC(140), R_VSRC(138), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00e28: v_wmma_scale_f32_16x16x128_f8f6f4 v[106:113], v[194:201], v[34:49], v[106:113], v140, v138 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 66, R_VSRC(210), R_VSRC(34), R_VSRC(66), R_VSRC(140), R_VSRC(138), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00e38: v_wmma_scale_f32_16x16x128_f8f6f4 v[66:73], v[210:217], v[34:49], v[66:73], v140, v138 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_DSCNT 0x4                                                     ; 00e48: s_wait_dscnt 0x4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 74, R_VSRC(130), R_VSRC(50), R_VSRC(74), R_VSRC(16), R_VSRC(138), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 00e4c: v_wmma_scale_f32_16x16x128_f8f6f4 v[74:81], v[130:137], v[50:65], v[74:81], v16, v138 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 82, R_VSRC(162), R_VSRC(50), R_VSRC(82), R_VSRC(16), R_VSRC(138), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 00e5c: v_wmma_scale_f32_16x16x128_f8f6f4 v[82:89], v[162:169], v[50:65], v[82:89], v16, v138 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 90, R_VSRC(194), R_VSRC(50), R_VSRC(90), R_VSRC(140), R_VSRC(138), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 00e6c: v_wmma_scale_f32_16x16x128_f8f6f4 v[90:97], v[194:201], v[50:65], v[90:97], v140, v138 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 98, R_VSRC(210), R_VSRC(50), R_VSRC(98), R_VSRC(140), R_VSRC(138), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 00e7c: v_wmma_scale_f32_16x16x128_f8f6f4 v[98:105], v[210:217], v[50:65], v[98:105], v140, v138 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 122, R_VSRC(146), R_VSRC(0), R_VSRC(122), R_VSRC(17), R_VSRC(139), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00e8c: v_wmma_scale_f32_16x16x128_f8f6f4 v[122:129], v[146:153], v[0:15], v[122:129], v17, v139 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 114, R_VSRC(178), R_VSRC(0), R_VSRC(114), R_VSRC(17), R_VSRC(139), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00e9c: v_wmma_scale_f32_16x16x128_f8f6f4 v[114:121], v[178:185], v[0:15], v[114:121], v17, v139 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_V_NOP                                                                ; 00eac: v_nop
    G1250_V_NOP                                                                ; 00eb0: v_nop
    G1250_V_NOP                                                                ; 00eb4: v_nop
    G1250_S_DELAY_ALU 0x316                                                    ; 00eb8: s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
    G1250_V_CVT_PK_BF16_F32 34, R_VSRC(122), R_VSRC(123), R_IMM(0)             ; 00ebc: v_cvt_pk_bf16_f32 v34, v122, v123
    G1250_V_CVT_PK_BF16_F32 35, R_VSRC(124), R_VSRC(125), R_IMM(0)             ; 00ec4: v_cvt_pk_bf16_f32 v35, v124, v125
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 106, R_VSRC(202), R_VSRC(0), R_VSRC(106), R_VSRC(141), R_VSRC(139), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00ecc: v_wmma_scale_f32_16x16x128_f8f6f4 v[106:113], v[202:209], v[0:15], v[106:113], v141, v139 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_CVT_PK_BF16_F32 36, R_VSRC(126), R_VSRC(127), R_IMM(0)             ; 00edc: v_cvt_pk_bf16_f32 v36, v126, v127
    G1250_V_CVT_PK_BF16_F32 37, R_VSRC(128), R_VSRC(129), R_IMM(0)             ; 00ee4: v_cvt_pk_bf16_f32 v37, v128, v129
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 66, R_VSRC(218), R_VSRC(0), R_VSRC(66), R_VSRC(141), R_VSRC(139), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00eec: v_wmma_scale_f32_16x16x128_f8f6f4 v[66:73], v[218:225], v[0:15], v[66:73], v141, v139 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_V_NOP                                                                ; 00efc: v_nop
    G1250_V_NOP                                                                ; 00f00: v_nop
    G1250_V_NOP                                                                ; 00f04: v_nop
    G1250_V_NOP                                                                ; 00f08: v_nop
    G1250_V_CVT_PK_BF16_F32 0, R_VSRC(114), R_VSRC(115), R_IMM(0)              ; 00f0c: v_cvt_pk_bf16_f32 v0, v114, v115
    G1250_V_CVT_PK_BF16_F32 1, R_VSRC(116), R_VSRC(117), R_IMM(0)              ; 00f14: v_cvt_pk_bf16_f32 v1, v116, v117
    G1250_S_WAIT_DSCNT 0x0                                                     ; 00f1c: s_wait_dscnt 0x0
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 74, R_VSRC(146), R_VSRC(18), R_VSRC(74), R_VSRC(17), R_VSRC(139), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 00f20: v_wmma_scale_f32_16x16x128_f8f6f4 v[74:81], v[146:153], v[18:33], v[74:81], v17, v139 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_CVT_PK_BF16_F32 2, R_VSRC(118), R_VSRC(119), R_IMM(0)              ; 00f30: v_cvt_pk_bf16_f32 v2, v118, v119
    G1250_V_CVT_PK_BF16_F32 3, R_VSRC(120), R_VSRC(121), R_IMM(0)              ; 00f38: v_cvt_pk_bf16_f32 v3, v120, v121
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 82, R_VSRC(178), R_VSRC(18), R_VSRC(82), R_VSRC(17), R_VSRC(139), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 00f40: v_wmma_scale_f32_16x16x128_f8f6f4 v[82:89], v[178:185], v[18:33], v[82:89], v17, v139 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_CVT_PK_BF16_F32 4, R_VSRC(106), R_VSRC(107), R_IMM(0)              ; 00f50: v_cvt_pk_bf16_f32 v4, v106, v107
    G1250_V_CVT_PK_BF16_F32 5, R_VSRC(108), R_VSRC(109), R_IMM(0)              ; 00f58: v_cvt_pk_bf16_f32 v5, v108, v109
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 90, R_VSRC(202), R_VSRC(18), R_VSRC(90), R_VSRC(141), R_VSRC(139), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 00f60: v_wmma_scale_f32_16x16x128_f8f6f4 v[90:97], v[202:209], v[18:33], v[90:97], v141, v139 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_CVT_PK_BF16_F32 6, R_VSRC(110), R_VSRC(111), R_IMM(0)              ; 00f70: v_cvt_pk_bf16_f32 v6, v110, v111
    G1250_S_WAIT_ALU 0xdf9f                                                    ; 00f78: s_wait_alu depctr_va_vdst(13)
    G1250_S_WAIT_ALU 0x0f9f
    G1250_BUFFER_STORE_B128 34, 234, 0, S_NULL, 0, M_OFFEN|M_FMT(1)            ; 00f7c: buffer_store_b128 v[34:37], v234, s[0:3], null offen
    G1250_V_CVT_PK_BF16_F32 7, R_VSRC(112), R_VSRC(113), R_IMM(0)              ; 00f88: v_cvt_pk_bf16_f32 v7, v112, v113
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 98, R_VSRC(218), R_VSRC(18), R_VSRC(98), R_VSRC(141), R_VSRC(139), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 00f90: v_wmma_scale_f32_16x16x128_f8f6f4 v[98:105], v[218:225], v[18:33], v[98:105], v141, v139 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_CVT_PK_BF16_F32 8, R_VSRC(66), R_VSRC(67), R_IMM(0)                ; 00fa0: v_cvt_pk_bf16_f32 v8, v66, v67
    G1250_V_CVT_PK_BF16_F32 9, R_VSRC(68), R_VSRC(69), R_IMM(0)                ; 00fa8: v_cvt_pk_bf16_f32 v9, v68, v69
    G1250_V_CVT_PK_BF16_F32 10, R_VSRC(70), R_VSRC(71), R_IMM(0)               ; 00fb0: v_cvt_pk_bf16_f32 v10, v70, v71
    G1250_S_WAIT_ALU 0xbf9f                                                    ; 00fb8: s_wait_alu depctr_va_vdst(11)
    G1250_S_WAIT_ALU 0x0f9f
    G1250_BUFFER_STORE_B128 0, 235, 0, S_NULL, 0, M_OFFEN|M_FMT(1)             ; 00fbc: buffer_store_b128 v[0:3], v235, s[0:3], null offen
    G1250_V_CVT_PK_BF16_F32 11, R_VSRC(72), R_VSRC(73), R_IMM(0)               ; 00fc8: v_cvt_pk_bf16_f32 v11, v72, v73
    G1250_S_WAIT_XCNT 0x0                                                      ; 00fd0: s_wait_xcnt 0x0
    G1250_S_WAIT_ALU 0xff83                                                    ; 00fd4: s_wait_alu depctr_vm_vsrc(0)
    G1250_V_CVT_PK_BF16_F32 0, R_VSRC(74), R_VSRC(75), R_IMM(0)                ; 00fd8: v_cvt_pk_bf16_f32 v0, v74, v75
    G1250_V_CVT_PK_BF16_F32 1, R_VSRC(76), R_VSRC(77), R_IMM(0)                ; 00fe0: v_cvt_pk_bf16_f32 v1, v76, v77
    G1250_V_CVT_PK_BF16_F32 2, R_VSRC(78), R_VSRC(79), R_IMM(0)                ; 00fe8: v_cvt_pk_bf16_f32 v2, v78, v79
    G1250_V_CVT_PK_BF16_F32 3, R_VSRC(80), R_VSRC(81), R_IMM(0)                ; 00ff0: v_cvt_pk_bf16_f32 v3, v80, v81
    G1250_V_CVT_PK_BF16_F32 12, R_VSRC(82), R_VSRC(83), R_IMM(0)               ; 00ff8: v_cvt_pk_bf16_f32 v12, v82, v83
    G1250_V_CVT_PK_BF16_F32 13, R_VSRC(84), R_VSRC(85), R_IMM(0)               ; 01000: v_cvt_pk_bf16_f32 v13, v84, v85
    G1250_V_CVT_PK_BF16_F32 14, R_VSRC(86), R_VSRC(87), R_IMM(0)               ; 01008: v_cvt_pk_bf16_f32 v14, v86, v87
    G1250_V_CVT_PK_BF16_F32 15, R_VSRC(88), R_VSRC(89), R_IMM(0)               ; 01010: v_cvt_pk_bf16_f32 v15, v88, v89
    G1250_V_CVT_PK_BF16_F32 16, R_VSRC(90), R_VSRC(91), R_IMM(0)               ; 01018: v_cvt_pk_bf16_f32 v16, v90, v91
    G1250_V_CVT_PK_BF16_F32 17, R_VSRC(92), R_VSRC(93), R_IMM(0)               ; 01020: v_cvt_pk_bf16_f32 v17, v92, v93
    G1250_V_CVT_PK_BF16_F32 18, R_VSRC(94), R_VSRC(95), R_IMM(0)               ; 01028: v_cvt_pk_bf16_f32 v18, v94, v95
    G1250_V_CVT_PK_BF16_F32 19, R_VSRC(96), R_VSRC(97), R_IMM(0)               ; 01030: v_cvt_pk_bf16_f32 v19, v96, v97
    G1250_V_CVT_PK_BF16_F32 20, R_VSRC(98), R_VSRC(99), R_IMM(0)               ; 01038: v_cvt_pk_bf16_f32 v20, v98, v99
    G1250_S_WAIT_ALU 0xef9f                                                    ; 01040: s_wait_alu depctr_va_vdst(14)
    G1250_BUFFER_STORE_B128 4, 236, 0, S_NULL, 0, M_OFFEN|M_FMT(1)             ; 01044: buffer_store_b128 v[4:7], v236, s[0:3], null offen
    G1250_V_CVT_PK_BF16_F32 21, R_VSRC(100), R_VSRC(101), R_IMM(0)             ; 01050: v_cvt_pk_bf16_f32 v21, v100, v101
    G1250_S_WAIT_ALU 0xef9f                                                    ; 01058: s_wait_alu depctr_va_vdst(14)
    G1250_BUFFER_STORE_B128 8, 237, 0, S_NULL, 0, M_OFFEN|M_FMT(1)             ; 0105c: buffer_store_b128 v[8:11], v237, s[0:3], null offen
    G1250_V_CVT_PK_BF16_F32 22, R_VSRC(102), R_VSRC(103), R_IMM(0)             ; 01068: v_cvt_pk_bf16_f32 v22, v102, v103
    G1250_V_CVT_PK_BF16_F32 23, R_VSRC(104), R_VSRC(105), R_IMM(0)             ; 01070: v_cvt_pk_bf16_f32 v23, v104, v105
    G1250_S_WAIT_ALU 0xcf9f                                                    ; 01078: s_wait_alu depctr_va_vdst(12)
    G1250_BUFFER_STORE_B128 0, 238, 0, S_NULL, 0, M_OFFEN|M_FMT(1)             ; 0107c: buffer_store_b128 v[0:3], v238, s[0:3], null offen
    G1250_S_WAIT_ALU 0x8f9f                                                    ; 01088: s_wait_alu depctr_va_vdst(8)
    G1250_BUFFER_STORE_B128 12, 239, 0, S_NULL, 0, M_OFFEN|M_FMT(1)            ; 0108c: buffer_store_b128 v[12:15], v239, s[0:3], null offen
    G1250_S_WAIT_ALU 0x4f9f                                                    ; 01098: s_wait_alu depctr_va_vdst(4)
    G1250_BUFFER_STORE_B128 16, 240, 0, S_NULL, 0, M_OFFEN|M_FMT(1)            ; 0109c: buffer_store_b128 v[16:19], v240, s[0:3], null offen
    G1250_S_WAIT_ALU 0xf9f                                                     ; 010a8: s_wait_alu depctr_va_vdst(0)
    G1250_BUFFER_STORE_B128 20, 241, 0, S_NULL, 0, M_OFFEN|M_FMT(1)            ; 010ac: buffer_store_b128 v[20:23], v241, s[0:3], null offen
L_010b8:
    G1250_S_SENDMSG 0x3                                                        ; 010b8: s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
    G1250_S_ENDPGM                                                             ; 010bc: s_endpgm
