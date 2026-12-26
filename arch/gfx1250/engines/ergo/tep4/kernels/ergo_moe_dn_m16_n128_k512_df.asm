; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ergo_moe_dn_m16_n128_k512_df.asm - ergo_moe_dn_m16_n128_k512_b2.asm for a down pass that starts without a barrier:
; waits for its expert tile's flags. Written by gen/gen_moe_df.py, which describes the protocol.
%include "gfx1250_ext.inc"

    G1250_KERNEL_DESC_FULL 87264, 0, 88, 0xc00f000a, 0x00000384, 0x00000140, 0x0408, 0x0000  ; lds, private, kernarg, rsrc1, rsrc2, rsrc3, code_props, preload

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
    G1250_S_LSHR_B32 104, S_TTMP(9), R_IMM(6)
    G1250_S_AND_B32 105, S_TTMP(9), R_IMM(63)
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
    G1250_S_MUL_I32 52, 33, 6                                                  ; 000c8: s_mul_i32 s52, s33, s6
    G1250_S_SUB_CO_I32 12, 100, 52                                       ; 000cc: s_sub_co_i32 s12, ttmp9, s52
    G1250_S_WAIT_KMCNT 0x0                                                     ; 000d0: s_wait_kmcnt 0x0
    G1250_S_CMP_LT_I32 12, 4                                                   ; 000d4: s_cmp_lt_i32 s12, s4
    G1250_S_CBRANCH_SCC0 L_009f4                                               ; 000d8: s_cbranch_scc0 582
    G1250_S_BFE_U32 54, S_TTMP(8), S_LIT32, 0x50019                            ; 000dc: s_bfe_u32 s54, ttmp8, 0x50019
    G1250_S_ASHR_I32 13, 12, R_IMM(31)                                         ; 000e4: s_ashr_i32 s13, s12, 31
    G1250_S_MOV_B32 8, R_IMM(2)                                                ; 000e8: s_mov_b32 s8, 2
    G1250_S_LSHL_B32 34, 12, R_IMM(4)                                          ; 000ec: s_lshl_b32 s34, s12, 4
    G1250_S_BREV_B32 5, R_IMM(1)                                               ; 000f0: s_brev_b32 s5, 1
    G1250_S_LSHL_B32 14, 6, R_IMM(20)                                          ; 000f4: s_lshl_b32 s14, s6, 20
    G1250_S_LSHR_B32 15, 6, R_IMM(12)                                          ; 000f8: s_lshr_b32 s15, s6, 12
    G1250_S_LSHL_B32 6, 33, R_IMM(3)                                           ; 000fc: s_lshl_b32 s6, s33, 3
    G1250_S_LSHL_B32 22, 33, R_IMM(2)                                          ; 00100: s_lshl_b32 s22, s33, 2
    G1250_S_MOV_B32 9, S_LIT32, 0x8000                                         ; 00104: s_mov_b32 s9, 0x8000
    G1250_S_MOV_B32 4, 3                                                       ; 0010c: s_mov_b32 s4, s3
    G1250_S_MOV_B32 10, 3                                                      ; 00110: s_mov_b32 s10, s3
    G1250_S_MOV_B32 11, 3                                                      ; 00114: s_mov_b32 s11, s3
    G1250_S_LSHL_B64 30, 12, R_IMM(2)                                          ; 00118: s_lshl_b64 s[30:31], s[12:13], 2
    G1250_S_ASHR_I32 7, 6, R_IMM(31)                                           ; 0011c: s_ashr_i32 s7, s6, 31
    G1250_S_SUB_CO_I32 2, S_LIT32, 6, 0x200                                    ; 00120: s_sub_co_i32 s2, 0x200, s6
    G1250_S_LSHL_B64 48, 6, R_IMM(15)                                          ; 00128: s_lshl_b64 s[48:49], s[6:7], 15
    G1250_S_MAX_I32 2, 2, R_IMM(0)                                             ; 0012c: s_max_i32 s2, s2, 0
    G1250_S_MOV_B32 16, R_IMM(4)                                               ; 00130: s_mov_b32 s16, 4
    G1250_S_BREV_B32 13, R_IMM(8)                                              ; 00134: s_brev_b32 s13, 8
    G1250_S_MOV_B32 51, 3                                                      ; 00138: s_mov_b32 s51, s3
    G1250_S_MOVK_I32 17, 0x1000                                                ; 0013c: s_movk_i32 s17, 0x1000
    G1250_S_MOV_B32 12, S_LIT32, 0x7900000                                     ; 00140: s_mov_b32 s12, 0x7900000
    G1250_S_MOV_B32 18, 3                                                      ; 00148: s_mov_b32 s18, s3
    G1250_S_MOV_B32 19, 3                                                      ; 0014c: s_mov_b32 s19, s3
    G1250_S_MOV_B32 53, 3                                                      ; 00150: s_mov_b32 s53, s3
    G1250_S_MOV_B32 20, S_LIT32, 0x7500000                                     ; 00154: s_mov_b32 s20, 0x7500000
    G1250_S_MOV_B32 24, 28                                                     ; 0015c: s_mov_b32 s24, s28
    G1250_S_MOV_B32 26, 3                                                      ; 00160: s_mov_b32 s26, s3
    G1250_S_MOV_B32 27, 3                                                      ; 00164: s_mov_b32 s27, s3
    G1250_S_MOV_B32 55, R_IMM(1)                                               ; 00168: s_mov_b32 s55, 1
    G1250_S_MOV_B32 21, 13                                                     ; 0016c: s_mov_b32 s21, s13
    G1250_S_MOV_B32 25, 17                                                     ; 00170: s_mov_b32 s25, s17
    G1250_V_AND_B32_E32 83, R_IMM(15), 0                                       ; 00174: v_and_b32_e32 v83, 15, v0
    G1250_V_AND_B32_E32 82, R_IMM(16), 0                                       ; 00178: v_and_b32_e32 v82, 16, v0
    G1250_V_DUAL3 VOPD3_LSHLREV_B32, 0, R_IMM(4), 0, 0, VOPD3_MOV_B32, 64, R_IMM(0), 0, 0 ; 0017c: v_dual_lshlrev_b32 v0, 4, v0 :: v_dual_mov_b32 v64, 0
    G1250_S_LOAD_B128 44, 0, 32, S_NULL, M_NV                                  ; 00188: s_load_b128 s[44:47], s[0:1], 0x20 nv
    G1250_S_DELAY_ALU 0x1a3                                                    ; 00190: s_delay_alu instid0(VALU_DEP_3) | instskip(SKIP_1) | instid1(VALU_DEP_3)
    G1250_V_LSHL_OR_B32 1, 100, R_IMM(4), R_VSRC(83)                     ; 00194: v_lshl_or_b32 v1, ttmp9, 4, v83
    G1250_V_DUAL3 VOPD3_LSHLREV_B32, 84, R_IMM(4), 83, 0, VOPD3_BITOP2_B32, 2, 34, 83, 84 ; 0019c: v_dual_lshlrev_b32 v84, 4, v83 :: v_dual_bitop2_b32 v2, s34, v83 bitop3:0x54
    G1250_V_AND_B32_E32 3, S_LIT32, 0, 0x1f0                                   ; 001a8: v_and_b32_e32 v3, 0x1f0, v0
    G1250_V_DUAL3 VOPD3_LSHLREV_B32, 86, R_IMM(9), 83, 0, VOPD3_LSHLREV_B32, 85, R_IMM(2), 83, 0 ; 001b0: v_dual_lshlrev_b32 v86, 9, v83 :: v_dual_lshlrev_b32 v85, 2, v83
    G1250_V_AND_OR_B32 4, 54, R_IMM(1), R_VSRC(82)                             ; 001bc: v_and_or_b32 v4, s54, 1, v82
    G1250_V_DUAL VOPD_MOV_B32, 65, R_VSRC(64), 0, VOPD_MOV_B32, 66, R_VSRC(64), 0 ; 001c4: v_dual_mov_b32 v65, v64 :: v_dual_mov_b32 v66, v64
    G1250_V_DUAL VOPD_MOV_B32, 67, R_VSRC(64), 0, VOPD_MOV_B32, 68, R_VSRC(64), 0 ; 001cc: v_dual_mov_b32 v67, v64 :: v_dual_mov_b32 v68, v64
    G1250_V_DUAL VOPD_MOV_B32, 69, R_VSRC(64), 0, VOPD_MOV_B32, 70, R_VSRC(64), 0 ; 001d4: v_dual_mov_b32 v69, v64 :: v_dual_mov_b32 v70, v64
    G1250_V_DUAL VOPD_MOV_B32, 71, R_VSRC(64), 0, VOPD_MOV_B32, 72, R_VSRC(64), 0 ; 001dc: v_dual_mov_b32 v71, v64 :: v_dual_mov_b32 v72, v64
    G1250_V_DUAL VOPD_MOV_B32, 73, R_VSRC(64), 0, VOPD_MOV_B32, 74, R_VSRC(64), 0 ; 001e4: v_dual_mov_b32 v73, v64 :: v_dual_mov_b32 v74, v64
    G1250_V_DUAL VOPD_MOV_B32, 75, R_VSRC(64), 0, VOPD_MOV_B32, 76, R_VSRC(64), 0 ; 001ec: v_dual_mov_b32 v75, v64 :: v_dual_mov_b32 v76, v64
    G1250_S_WAIT_KMCNT 0x0                                                     ; 001f4: s_wait_kmcnt 0x0
    G1250_S_ADD_NC_U64 30, 46, 30                                              ; 001f8: s_add_nc_u64 s[30:31], s[46:47], s[30:31]
    G1250_V_DUAL VOPD_MOV_B32, 77, R_VSRC(64), 0, VOPD_MOV_B32, 78, R_VSRC(64), 0 ; 001fc: v_dual_mov_b32 v77, v64 :: v_dual_mov_b32 v78, v64
    G1250_V_DUAL VOPD_MOV_B32, 79, R_VSRC(64), 0, VOPD_LSHLREV_B32, 2, R_IMM(7), 2 ; 00204: v_dual_mov_b32 v79, v64 :: v_dual_lshlrev_b32 v2, 7, v2
    G1250_V_ADD3_U32 87, S_LIT32, R_IMM(0), R_VSRC(84), 0, 0x152e0             ; 0020c: v_add3_u32 v87, 0x152e0, 0, v84
    G1250_S_LOAD_B256 36, 0, 0, S_NULL, M_NV                                   ; 00218: s_load_b256 s[36:43], s[0:1], 0x0 nv
    G1250_S_LOAD_B32 46, 30, 0                                                 ; 00220: s_load_b32 s46, s[30:31], 0x0
    G1250_S_WAIT_KMCNT 0x0                                                     ; 00228: s_wait_kmcnt 0x0
    G1250_S_BITSET1_B32 39, R_IMM(31)                                          ; 0022c: s_bitset1_b32 s39, 31
    G1250_S_ASHR_I32 47, 46, R_IMM(31)                                         ; 00230: s_ashr_i32 s47, s46, 31
    G1250_S_ADD_NC_U64 0, 38, S_LIT32, 0x200                                   ; 00234: s_add_nc_u64 s[0:1], s[38:39], 0x200
    G1250_S_LSHL_B64 30, 46, R_IMM(24)                                         ; 0023c: s_lshl_b64 s[30:31], s[46:47], 24
    G1250_S_LSHL_B64 56, 46, R_IMM(20)                                         ; 00240: s_lshl_b64 s[56:57], s[46:47], 20
    G1250_S_ADD_NC_U64 46, 42, 30                                              ; 00244: s_add_nc_u64 s[46:47], s[42:43], s[30:31]
    G1250_S_ADD_NC_U64 44, 44, 56                                              ; 00248: s_add_nc_u64 s[44:45], s[44:45], s[56:57]
    G1250_S_BITSET1_B32 47, R_IMM(31)                                          ; 0024c: s_bitset1_b32 s47, 31
    G1250_S_BITSET1_B32 45, R_IMM(31)                                          ; 00250: s_bitset1_b32 s45, 31
    G1250_S_CMP_GT_I32 6, R_NEG(1)                                             ; 00254: s_cmp_gt_i32 s6, -1
    G1250_S_ADD_NC_U64 6, 46, 48                                               ; 00258: s_add_nc_u64 s[6:7], s[46:47], s[48:49]
    G1250_S_CSELECT_B32 23, 2, R_IMM(0)                                        ; 0025c: s_cselect_b32 s23, s2, 0
    G1250_S_AND_B32 59, 54, R_IMM(3)                                           ; 00260: s_and_b32 s59, s54, 3
    G1250_S_ASHR_I32 35, 34, R_IMM(31)                                         ; 00264: s_ashr_i32 s35, s34, 31
    G1250_S_LSHL_B32 29, 59, R_IMM(1)                                          ; 00268: s_lshl_b32 s29, s59, 1
    G1250_S_LSHL_B32 2, 59, R_IMM(16)                                          ; 0026c: s_lshl_b32 s2, s59, 16
    G1250_S_LSHL_B32 56, 59, R_IMM(13)                                         ; 00270: s_lshl_b32 s56, s59, 13
    G1250_S_SUB_CO_I32 23, 23, 29                                              ; 00274: s_sub_co_i32 s23, s23, s29
    G1250_S_ADD_NC_U64 30, 6, 2                                                ; 00278: s_add_nc_u64 s[30:31], s[6:7], s[2:3]
    G1250_S_MAX_I32 7, 23, R_IMM(0)                                            ; 0027c: s_max_i32 s7, s23, 0
    G1250_S_MOV_B32 29, 56                                                     ; 00280: s_mov_b32 s29, s56
    G1250_S_LSHL_B32 6, 7, R_IMM(16)                                           ; 00284: s_lshl_b32 s6, s7, 16
    G1250_S_LSHR_B32 7, 7, R_IMM(16)                                           ; 00288: s_lshr_b32 s7, s7, 16
    G1250_S_LSHL_B64 42, 34, R_IMM(12)                                         ; 0028c: s_lshl_b64 s[42:43], s[34:35], 12
    G1250_S_BITSET1_B32 7, R_IMM(28)                                           ; 00290: s_bitset1_b32 s7, 28
    G1250_S_LSHR_B64 14, 14, R_IMM(16)                                         ; 00294: s_lshr_b64 s[14:15], s[14:15], 16
    G1250_TENSOR_LOAD_TO_LDS 28, 4                                             ; 00298: tensor_load_to_lds s[28:31], s[4:11]
    G1250_V_OR_B32_E32 0, 59, 82                                               ; 002a4: v_or_b32_e32 v0, s59, v82
    G1250_S_DELAY_ALU 0x1                                                      ; 002a8: s_delay_alu instid0(VALU_DEP_1)
    G1250_V_CMP_EQ_U32_E32 R_IMM(0), 0                                         ; 002ac: v_cmp_eq_u32_e32 vcc_lo, 0, v0
    G1250_V_CNDMASK_B32_E32 5, S_LIT32, 87, 0x7fffffff                         ; 002b0: v_cndmask_b32_e32 v5, 0x7fffffff, v87, vcc_lo
    G1250_S_SUB_CO_I32 14, 14, 34                                              ; 002b8: s_sub_co_i32 s14, s14, s34
    G1250_S_MUL_I32 57, 59, S_LIT32, 0x840                                     ; 002bc: s_mul_i32 s57, s59, 0x840
    G1250_S_MAX_I32 14, 14, R_IMM(0)                                           ; 002c4: s_max_i32 s14, s14, 0
    G1250_S_CMP_GT_I32 34, R_NEG(1)                                            ; 002c8: s_cmp_gt_i32 s34, -1
    G1250_S_ADD_NC_U64 30, 42, 38                                              ; 002cc: s_add_nc_u64 s[30:31], s[42:43], s[38:39]
    G1250_S_CSELECT_B32 14, 14, R_IMM(0)                                       ; 002d0: s_cselect_b32 s14, s14, 0
    G1250_S_LSHL_B32 15, 59, R_IMM(2)                                          ; 002d4: s_lshl_b32 s15, s59, 2
    G1250_S_LSHL_B32 50, 59, R_IMM(14)                                         ; 002d8: s_lshl_b32 s50, s59, 14
    G1250_S_ADD_CO_I32 29, 57, S_LIT32, 0x10000                                ; 002dc: s_add_co_i32 s29, s57, 0x10000
    G1250_S_SUB_CO_I32 14, 14, 15                                              ; 002e4: s_sub_co_i32 s14, s14, s15
    G1250_S_ASHR_I32 23, 22, R_IMM(31)                                         ; 002e8: s_ashr_i32 s23, s22, 31
    G1250_S_MAX_I32 15, 14, R_IMM(0)                                           ; 002ec: s_max_i32 s15, s14, 0
    G1250_S_LSHL_B64 38, 22, R_IMM(12)                                         ; 002f0: s_lshl_b64 s[38:39], s[22:23], 12
    G1250_S_LSHL_B32 14, 15, R_IMM(16)                                         ; 002f4: s_lshl_b32 s14, s15, 16
    G1250_S_LSHR_B32 15, 15, R_IMM(16)                                         ; 002f8: s_lshr_b32 s15, s15, 16
    G1250_S_SUB_CO_I32 23, S_LIT32, 22, 0x100                                  ; 002fc: s_sub_co_i32 s23, 0x100, s22
    G1250_S_BITSET1_B32 15, R_IMM(25)                                          ; 00304: s_bitset1_b32 s15, 25
    G1250_S_MAX_I32 23, 23, R_IMM(0)                                           ; 00308: s_max_i32 s23, s23, 0
    G1250_S_CMP_GT_I32 22, R_NEG(1)                                            ; 0030c: s_cmp_gt_i32 s22, -1
    G1250_S_ADD_NC_U64 30, 30, 50                                              ; 00310: s_add_nc_u64 s[30:31], s[30:31], s[50:51]
    G1250_S_CSELECT_B32 60, 23, R_IMM(0)                                       ; 00314: s_cselect_b32 s60, s23, 0
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 00318: s_wait_tensorcnt 0xa
    G1250_S_MOV_B32 101, S_VCC_LO
    G1250_S_WAIT_KMCNT 0
    G1250_S_CMP_LT_U32 104, 105
    G1250_S_CBRANCH_SCC0 .df_go
    G1250_V_MBCNT_LO_U32_B32 104, R_NEG(1), R_IMM(0)
    G1250_V_LSHLREV_B32_E32 104, R_IMM(4), 104
    G1250_S_LSHL_B32 104, 104, R_IMM(9)
    G1250_V_ADD_NC_U32_E32 104, 104, 104
    G1250_S_WAIT_ALU 0x0f9f
.df_poll:
    G1250_GLOBAL_LOAD_B128 100, 104, 96, 0, M_SCOPE_DEV
    G1250_S_WAIT_LOADCNT 0
    G1250_V_XOR_B32_E32 100, 98, 100
    G1250_V_XOR_B32_E32 101, 98, 101
    G1250_V_XOR_B32_E32 102, 98, 102
    G1250_V_XOR_B32_E32 103, 98, 103
    G1250_V_OR3_B32 100, R_VSRC(100), R_VSRC(101), R_VSRC(102)
    G1250_V_OR_B32_E32 100, R_VSRC(100), 103
    G1250_V_CMP_NE_U32_E32 R_IMM(0), 100
    G1250_S_WAIT_ALU 0x0f9f
    R4_S_CBRANCH_VCCNZ .df_poll
    G1250_S_MOV_B32 S_VCC_LO, 101
    G1250_S_WAIT_ALU 0x0000
.df_go:
    G1250_TENSOR_LOAD_TO_LDS 28, 12                                            ; 0031c: tensor_load_to_lds s[28:31], s[12:19]
    G1250_S_LSHL_B32 61, 52, R_IMM(4)                                          ; 00328: s_lshl_b32 s61, s52, 4
    G1250_S_ADD_NC_U64 22, 44, 38                                              ; 0032c: s_add_nc_u64 s[22:23], s[44:45], s[38:39]
    G1250_S_LSHL_B32 52, 59, R_IMM(12)                                         ; 00330: s_lshl_b32 s52, s59, 12
    G1250_S_MUL_I32 58, 59, S_LIT32, 0x220                                     ; 00334: s_mul_i32 s58, s59, 0x220
    G1250_S_SUB_CO_I32 30, 60, 59                                              ; 0033c: s_sub_co_i32 s30, s60, s59
    G1250_S_ADD_CO_I32 29, 58, S_LIT32, 0x141f0                                ; 00340: s_add_co_i32 s29, s58, 0x141f0
    G1250_S_MAX_I32 59, 30, R_IMM(0)                                           ; 00348: s_max_i32 s59, s30, 0
    G1250_S_ADD_NC_U64 30, 22, 52                                              ; 0034c: s_add_nc_u64 s[30:31], s[22:23], s[52:53]
    G1250_V_SUBREV_NC_U32_E32 0, 61, 1                                         ; 00350: v_subrev_nc_u32_e32 v0, s61, v1
    G1250_S_DELAY_ALU 0xb1                                                     ; 00354: s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_2) | instid1(VALU_DEP_1)
    G1250_V_LSHLREV_B32_E32 0, R_IMM(7), 0                                     ; 00358: v_lshlrev_b32_e32 v0, 7, v0
    G1250_S_LSHL_B32 23, 54, R_IMM(12)                                         ; 0035c: s_lshl_b32 s23, s54, 12
    G1250_S_LSHL_B32 22, 59, R_IMM(16)                                         ; 00360: s_lshl_b32 s22, s59, 16
    G1250_V_ASHRREV_I32_E32 1, R_IMM(31), 0                                    ; 00364: v_ashrrev_i32_e32 v1, 31, v0
    G1250_S_AND_B32 23, 23, S_LIT32, 0x3000                                    ; 00368: s_and_b32 s23, s23, 0x3000
    G1250_S_LSHL_B32 60, 54, R_IMM(8)                                          ; 00370: s_lshl_b32 s60, s54, 8
    G1250_V_ADD3_U32 88, R_IMM(0), 23, R_VSRC(3)                               ; 00374: v_add3_u32 v88, 0, s23, v3
    G1250_S_DELAY_ALU 0x92                                                     ; 0037c: s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)
    G1250_V_ADD_NC_U64_E32 0, 40, 0                                            ; 00380: v_add_nc_u64_e32 v[0:1], s[40:41], v[0:1]
    G1250_V_ADD_NC_U64_E32 80, R_IMM(16), 0                                    ; 00384: v_add_nc_u64_e32 v[80:81], 16, v[0:1]
    G1250_S_AND_B32 23, 60, S_LIT32, 0x200                                     ; 00388: s_and_b32 s23, s60, 0x200
    G1250_S_LSHR_B32 59, 59, R_IMM(16)                                         ; 00390: s_lshr_b32 s59, s59, 16
    G1250_V_LSHL_OR_B32 90, R_VSRC(4), R_IMM(6), 23                            ; 00394: v_lshl_or_b32 v90, v4, 6, s23
    G1250_S_DELAY_ALU 0xa1                                                     ; 0039c: s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)
    G1250_V_LSHRREV_B32_E32 0, R_IMM(4), 90                                    ; 003a0: v_lshrrev_b32_e32 v0, 4, v90
    G1250_S_OR_B32 23, 59, S_LIT32, 0x2000000                                  ; 003a4: s_or_b32 s23, s59, 0x2000000
    G1250_V_AND_B32_E32 89, S_LIT32, 0, 0x60                                   ; 003ac: v_and_b32_e32 v89, 0x60, v0
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 003b4: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS 28, 20                                            ; 003b8: tensor_load_to_lds s[28:31], s[20:27]
    G1250_S_WAIT_ALU 0xf9f                                                     ; 003c4: s_wait_alu depctr_va_vdst(0)
    G1250_GLOBAL_LOAD_ASYNC_TO_LDS_B128 5, 2, 40                               ; 003c8: global_load_async_to_lds_b128 v5, v2, s[40:41]
    G1250_S_WAIT_XCNT 0x0                                                      ; plasm: xcnt WAR fix
    G1250_S_ADD_NC_U64 40, 46, S_LIT32, 0x1000                                 ; 003d4: s_add_nc_u64 s[40:41], s[46:47], 0x1000
    G1250_S_ADD_NC_U64 44, 44, S_LIT32, 0x200                                  ; 003dc: s_add_nc_u64 s[44:45], s[44:45], 0x200
L_003e4:
    G1250_S_ADD_NC_U64 30, 40, 48                                              ; 003e4: s_add_nc_u64 s[30:31], s[40:41], s[48:49]
    G1250_S_AND_B32 59, 55, R_IMM(1)                                           ; 003e8: s_and_b32 s59, s55, 1
    G1250_S_ADD_NC_U64 30, 30, 2                                               ; 003ec: s_add_nc_u64 s[30:31], s[30:31], s[2:3]
    G1250_S_LSHL_B32 29, 59, R_IMM(15)                                         ; 003f0: s_lshl_b32 s29, s59, 15
    G1250_S_ADD_NC_U64 46, 0, 42                                               ; 003f4: s_add_nc_u64 s[46:47], s[0:1], s[42:43]
    G1250_S_ADD_CO_I32 29, 56, 29                                              ; 003f8: s_add_co_i32 s29, s56, s29
    G1250_S_ADD_NC_U64 60, 44, 38                                              ; 003fc: s_add_nc_u64 s[60:61], s[44:45], s[38:39]
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 00400: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS 28, 4                                             ; 00404: tensor_load_to_lds s[28:31], s[4:11]
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 00410: s_barrier_signal -1
    G1250_S_LSHL_B32 62, 59, R_IMM(8)                                          ; 00414: s_lshl_b32 s62, s59, 8
    G1250_S_LSHL_B32 29, 59, R_IMM(13)                                         ; 00418: s_lshl_b32 s29, s59, 13
    G1250_S_ADD_NC_U64 30, 46, 50                                              ; 0041c: s_add_nc_u64 s[30:31], s[46:47], s[50:51]
    G1250_S_ADD_CO_I32 29, 29, S_LIT32, 0x10000                                ; 00420: s_add_co_i32 s29, s29, 0x10000
    G1250_S_LSHL_B32 46, 59, R_IMM(11)                                         ; 00428: s_lshl_b32 s46, s59, 11
    G1250_S_ADD_CO_I32 29, 29, 62                                              ; 0042c: s_add_co_i32 s29, s29, s62
    G1250_S_LSHL_B32 47, 59, R_IMM(7)                                          ; 00430: s_lshl_b32 s47, s59, 7
    G1250_S_ADD_CO_I32 29, 29, 57                                              ; 00434: s_add_co_i32 s29, s29, s57
    G1250_S_ADD_CO_I32 46, 46, S_LIT32, 0x141f0                                ; 00438: s_add_co_i32 s46, s46, 0x141f0
    G1250_S_ADD_CO_I32 59, 55, R_NEG(1)                                        ; 00440: s_add_co_i32 s59, s55, -1
    G1250_S_ADD_CO_I32 46, 46, 47                                              ; 00444: s_add_co_i32 s46, s46, s47
    G1250_S_AND_B32 47, 59, R_IMM(1)                                           ; 00448: s_and_b32 s47, s59, 1
    G1250_V_NOP                                                                ; 0044c: v_nop
    G1250_V_NOP                                                                ; 00450: v_nop
    G1250_V_NOP                                                                ; 00454: v_nop
    G1250_V_NOP                                                                ; plasm: WMMA hazard fix
    G1250_V_ADD_NC_U32_E32 0, 62, 87                                           ; 00458: v_add_nc_u32_e32 v0, s62, v87
    G1250_V_LSHL_ADD_U32 1, 47, R_IMM(15), R_VSRC(88)                          ; 0045c: v_lshl_add_u32 v1, s47, 15, v88
    G1250_S_DELAY_ALU 0x2                                                      ; 00464: s_delay_alu instid0(VALU_DEP_2)
    G1250_V_CNDMASK_B32_E32 0, S_LIT32, 0, 0x7fffffff                          ; 00468: v_cndmask_b32_e32 v0, 0x7fffffff, v0, vcc_lo
    G1250_S_LSHL_B32 59, 47, R_IMM(8)                                          ; 00470: s_lshl_b32 s59, s47, 8
    G1250_S_LSHL_B32 62, 47, R_IMM(13)                                         ; 00474: s_lshl_b32 s62, s47, 13
    G1250_S_LSHL_B32 63, 47, R_IMM(11)                                         ; 00478: s_lshl_b32 s63, s47, 11
    G1250_S_WAIT_ALU 0xff83                                                    ; 0047c: s_wait_alu depctr_vm_vsrc(0)
    G1250_V_ADD_NC_U32_E32 2, 59, 87                                           ; 00480: v_add_nc_u32_e32 v2, s59, v87
    G1250_S_BARRIER_WAIT 0xffff                                                ; 00484: s_barrier_wait 0xffff
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 00488: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS 28, 12                                            ; 0048c: tensor_load_to_lds s[28:31], s[12:19]
    G1250_S_ADD_CO_I32 29, 46, 58                                              ; 00498: s_add_co_i32 s29, s46, s58
    G1250_S_ADD_NC_U64 30, 60, 52                                              ; 0049c: s_add_nc_u64 s[30:31], s[60:61], s[52:53]
    G1250_S_ADD_CO_I32 46, 62, S_LIT32, 0x10000                                ; 004a0: s_add_co_i32 s46, s62, 0x10000
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 004a8: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS 28, 20                                            ; 004ac: tensor_load_to_lds s[28:31], s[20:27]
    G1250_S_WAIT_ALU 0x1f9f                                                    ; 004b8: s_wait_alu depctr_va_vdst(1)
    G1250_GLOBAL_LOAD_ASYNC_TO_LDS_B128 0, 80, S_NULL                          ; 004bc: global_load_async_to_lds_b128 v0, v[80:81], off
    G1250_S_WAIT_XCNT 0x0                                                      ; plasm: xcnt WAR fix
    G1250_S_WAIT_ALU 0xff83                                                    ; 004c8: s_wait_alu depctr_vm_vsrc(0)
    G1250_V_ADD_NC_U64_E32 80, R_IMM(16), 80                                   ; 004cc: v_add_nc_u64_e32 v[80:81], 16, v[80:81]
    G1250_V_ADD3_U32 0, 46, 59, R_VSRC(86)                                     ; 004d0: v_add3_u32 v0, s46, s59, v86
    G1250_S_DELAY_ALU 0x1                                                      ; 004d8: s_delay_alu instid0(VALU_DEP_1)
    G1250_V_ADD3_U32 12, R_VSRC(0), R_VSRC(82), R_VSRC(84)                     ; 004dc: v_add3_u32 v12, v0, v82, v84
    G1250_S_WAIT_TENSORCNT 0x5                                                 ; 004e4: s_wait_tensorcnt 0x5
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 004e8: s_barrier_signal -1
    G1250_S_LSHL_B32 29, 47, R_IMM(7)                                          ; 004ec: s_lshl_b32 s29, s47, 7
    G1250_S_ADD_CO_I32 30, 63, S_LIT32, 0x141f0                                ; 004f0: s_add_co_i32 s30, s63, 0x141f0
    G1250_S_ADD_NC_U64 40, 40, S_LIT32, 0x1000                                 ; 004f8: s_add_nc_u64 s[40:41], s[40:41], 0x1000
    G1250_S_ADD_NC_U64 0, 0, S_LIT32, 0x200                                    ; 00500: s_add_nc_u64 s[0:1], s[0:1], 0x200
    G1250_S_ADD_NC_U64 44, 44, S_LIT32, 0x200                                  ; 00508: s_add_nc_u64 s[44:45], s[44:45], 0x200
    G1250_V_ADD3_U32 0, 30, 29, R_VSRC(90)                                     ; 00510: v_add3_u32 v0, s30, s29, v90
    G1250_S_DELAY_ALU 0x4a1                                                    ; 00518: s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)
    G1250_V_ADD3_U32 91, R_VSRC(0), R_VSRC(85), R_VSRC(89)                     ; 0051c: v_add3_u32 v91, v0, v85, v89
    G1250_S_ADD_CO_I32 55, 55, R_IMM(1)                                        ; 00524: s_add_co_i32 s55, s55, 1
    G1250_S_CMP_LG_U32 55, R_IMM(8)                                            ; 00528: s_cmp_lg_u32 s55, 8
    G1250_S_BARRIER_WAIT 0xffff                                                ; 0052c: s_barrier_wait 0xffff
    G1250_DS_LOAD_B128 92, 1                                                   ; 00530: ds_load_b128 v[92:95], v1
    G1250_DS_LOAD_B128 96, 1, 512                                              ; 00538: ds_load_b128 v[96:99], v1 offset:512
    G1250_DS_LOAD_B128 100, 1, 1024                                            ; 00540: ds_load_b128 v[100:103], v1 offset:1024
    G1250_DS_LOAD_B128 104, 1, 1536                                            ; 00548: ds_load_b128 v[104:107], v1 offset:1536
    G1250_DS_LOAD_B128 108, 1, 2048                                            ; 00550: ds_load_b128 v[108:111], v1 offset:2048
    G1250_DS_LOAD_B128 112, 1, 2560                                            ; 00558: ds_load_b128 v[112:115], v1 offset:2560
    G1250_DS_LOAD_B128 116, 1, 3072                                            ; 00560: ds_load_b128 v[116:119], v1 offset:3072
    G1250_DS_LOAD_B128 120, 1, 3584                                            ; 00568: ds_load_b128 v[120:123], v1 offset:3584
    G1250_DS_LOAD_B128 124, 1, 16384                                           ; 00570: ds_load_b128 v[124:127], v1 offset:16384
    G1250_DS_LOAD_B128 128, 1, 16896                                           ; 00578: ds_load_b128 v[128:131], v1 offset:16896
    G1250_DS_LOAD_B128 132, 1, 17408                                           ; 00580: ds_load_b128 v[132:135], v1 offset:17408
    G1250_DS_LOAD_B128 136, 1, 17920                                           ; 00588: ds_load_b128 v[136:139], v1 offset:17920
    G1250_DS_LOAD_B128 140, 1, 18432                                           ; 00590: ds_load_b128 v[140:143], v1 offset:18432
    G1250_DS_LOAD_B128 144, 1, 18944                                           ; 00598: ds_load_b128 v[144:147], v1 offset:18944
    G1250_DS_LOAD_B128 148, 1, 19456                                           ; 005a0: ds_load_b128 v[148:151], v1 offset:19456
    G1250_DS_LOAD_B128 152, 1, 19968                                           ; 005a8: ds_load_b128 v[152:155], v1 offset:19968
    G1250_S_WAIT_TENSORCNT 0x3                                                 ; 005b0: s_wait_tensorcnt 0x3
    G1250_S_WAIT_ASYNCCNT 0x0                                                  ; 005b4: s_wait_asynccnt 0x0
    G1250_S_WAIT_DSCNT 0x0                                                     ; 005b8: s_wait_dscnt 0x0
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 005bc: s_barrier_signal -1
    G1250_S_BARRIER_WAIT 0xffff                                                ; 005c0: s_barrier_wait 0xffff
    G1250_S_WAIT_ALU 0x2f9f                                                    ; 005c4: s_wait_alu depctr_va_vdst(2)
    G1250_DS_LOAD_B128 48, 12                                                  ; 005c8: ds_load_b128 v[48:51], v12
    G1250_DS_LOAD_B128 52, 12, 32                                              ; 005d0: ds_load_b128 v[52:55], v12 offset:32
    G1250_DS_LOAD_B128 56, 12, 64                                              ; 005d8: ds_load_b128 v[56:59], v12 offset:64
    G1250_DS_LOAD_B128 60, 12, 96                                              ; 005e0: ds_load_b128 v[60:63], v12 offset:96
    G1250_S_WAIT_ALU 0xf9f                                                     ; 005e8: s_wait_alu depctr_va_vdst(0)
    G1250_DS_LOAD_2ADDR_B32 160, 91, 0, 32                                     ; 005ec: ds_load_2addr_b32 v[160:161], v91 offset1:32
    G1250_DS_LOAD_B128 156, 2                                                  ; 005f4: ds_load_b128 v[156:159], v2
    G1250_DS_LOAD_B128 32, 12, 128                                             ; 005fc: ds_load_b128 v[32:35], v12 offset:128
    G1250_DS_LOAD_B128 36, 12, 160                                             ; 00604: ds_load_b128 v[36:39], v12 offset:160
    G1250_DS_LOAD_B128 40, 12, 192                                             ; 0060c: ds_load_b128 v[40:43], v12 offset:192
    G1250_DS_LOAD_B128 44, 12, 224                                             ; 00614: ds_load_b128 v[44:47], v12 offset:224
    G1250_DS_LOAD_B128 16, 12, 256                                             ; 0061c: ds_load_b128 v[16:19], v12 offset:256
    G1250_DS_LOAD_B128 20, 12, 288                                             ; 00624: ds_load_b128 v[20:23], v12 offset:288
    G1250_DS_LOAD_B128 24, 12, 320                                             ; 0062c: ds_load_b128 v[24:27], v12 offset:320
    G1250_DS_LOAD_B128 28, 12, 352                                             ; 00634: ds_load_b128 v[28:31], v12 offset:352
    G1250_S_WAIT_ALU 0xff9b                                                    ; 0063c: s_wait_alu depctr_vm_vsrc(6)
    G1250_DS_LOAD_B128 0, 12, 384                                              ; 00640: ds_load_b128 v[0:3], v12 offset:384
    G1250_DS_LOAD_B128 4, 12, 416                                              ; 00648: ds_load_b128 v[4:7], v12 offset:416
    G1250_DS_LOAD_B128 8, 12, 448                                              ; 00650: ds_load_b128 v[8:11], v12 offset:448
    G1250_S_WAIT_ALU 0xff83                                                    ; 00658: s_wait_alu depctr_vm_vsrc(0)
    G1250_DS_LOAD_B128 12, 12, 480                                             ; 0065c: ds_load_b128 v[12:15], v12 offset:480
    G1250_DS_LOAD_2ADDR_B32 162, 91, 68, 100                                   ; 00664: ds_load_2addr_b32 v[162:163], v91 offset0:68 offset1:100
    G1250_S_WAIT_DSCNT 0xd                                                     ; 0066c: s_wait_dscnt 0xd
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 64, R_VSRC(92), R_VSRC(48), R_VSRC(64), R_VSRC(160), R_VSRC(156), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00670: v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[92:99], v[48:63], v[64:71], v160, v156 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 72, R_VSRC(124), R_VSRC(48), R_VSRC(72), R_VSRC(160), R_VSRC(156), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00680: v_wmma_scale_f32_16x16x128_f8f6f4 v[72:79], v[124:131], v[48:63], v[72:79], v160, v156 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_DSCNT 0x9                                                     ; 00690: s_wait_dscnt 0x9
    G1250_S_DELAY_ALU 0x316                                                    ; 00694: s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 64, R_VSRC(100), R_VSRC(32), R_VSRC(64), R_VSRC(161), R_VSRC(157), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00698: v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[100:107], v[32:47], v[64:71], v161, v157 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 72, R_VSRC(132), R_VSRC(32), R_VSRC(72), R_VSRC(161), R_VSRC(157), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 006a8: v_wmma_scale_f32_16x16x128_f8f6f4 v[72:79], v[132:139], v[32:47], v[72:79], v161, v157 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_DSCNT 0x0                                                     ; 006b8: s_wait_dscnt 0x0
    G1250_S_DELAY_ALU 0x316                                                    ; 006bc: s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 64, R_VSRC(108), R_VSRC(16), R_VSRC(64), R_VSRC(162), R_VSRC(158), WMMA_A_FMT(MATRIX_FMT_FP4) ; 006c0: v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[108:115], v[16:31], v[64:71], v162, v158 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 72, R_VSRC(140), R_VSRC(16), R_VSRC(72), R_VSRC(162), R_VSRC(158), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 006d0: v_wmma_scale_f32_16x16x128_f8f6f4 v[72:79], v[140:147], v[16:31], v[72:79], v162, v158 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_DELAY_ALU 0x316                                                    ; 006e0: s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 64, R_VSRC(116), R_VSRC(0), R_VSRC(64), R_VSRC(163), R_VSRC(159), WMMA_A_FMT(MATRIX_FMT_FP4) ; 006e4: v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[116:123], v[0:15], v[64:71], v163, v159 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 72, R_VSRC(148), R_VSRC(0), R_VSRC(72), R_VSRC(163), R_VSRC(159), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 006f4: v_wmma_scale_f32_16x16x128_f8f6f4 v[72:79], v[148:155], v[0:15], v[72:79], v163, v159 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_CBRANCH_SCC1 L_003e4                                               ; 00704: s_cbranch_scc1 65335
    G1250_S_WAIT_TENSORCNT 0x2                                                 ; 00708: s_wait_tensorcnt 0x2
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 0070c: s_barrier_signal -1
    G1250_V_NOP                                                                ; 00710: v_nop
    G1250_V_NOP                                                                ; 00714: v_nop
    G1250_V_NOP                                                                ; 00718: v_nop
    G1250_V_NOP                                                                ; 0071c: v_nop
    G1250_V_ADD3_U32 0, S_LIT32, R_IMM(0), R_VSRC(86), 0, 0x12100              ; 00720: v_add3_u32 v0, 0x12100, 0, v86
    G1250_V_ADD3_U32 1, S_LIT32, R_IMM(0), R_VSRC(90), 0, 0x14a70              ; 0072c: v_add3_u32 v1, 0x14a70, 0, v90
    G1250_V_ADD3_U32 2, R_IMM(0), R_VSRC(84), S_LIT32, 0, 0x153e0              ; 00738: v_add3_u32 v2, 0, v84, 0x153e0
    G1250_V_LSHLREV_B32_E32 3, R_IMM(14), 83                                   ; 00744: v_lshlrev_b32_e32 v3, 14, v83
    G1250_S_LSHL_B32 0, 54, R_IMM(5)                                           ; 00748: s_lshl_b32 s0, s54, 5
    G1250_S_WAIT_ALU 0xff87                                                    ; 0074c: s_wait_alu depctr_vm_vsrc(1)
    G1250_V_ADD3_U32 12, R_VSRC(0), R_VSRC(82), R_VSRC(84)                     ; 00750: v_add3_u32 v12, v0, v82, v84
    G1250_S_AND_B32 0, 0, S_LIT32, 0x60                                        ; 00758: s_and_b32 s0, s0, 0x60
    G1250_V_ADD3_U32 150, R_VSRC(1), R_VSRC(85), R_VSRC(89)                    ; 00760: v_add3_u32 v150, v1, v85, v89
    G1250_V_OR3_B32 152, R_VSRC(82), 0, R_VSRC(3)                              ; 00768: v_or3_b32 v152, v82, s0, v3
    G1250_S_MOV_B32 3, R_IMM(0)                                                ; 00770: s_mov_b32 s3, 0
    G1250_S_LSHL_B32 0, 33, R_IMM(7)                                           ; 00774: s_lshl_b32 s0, s33, 7
    G1250_S_LSHL_B64 4, 34, R_IMM(14)                                          ; 00778: s_lshl_b64 s[4:5], s[34:35], 14
    G1250_S_MOV_B32 2, S_LIT32, 0xffffff                                       ; 0077c: s_mov_b32 s2, 0xffffff
    G1250_S_ASHR_I32 1, 0, R_IMM(31)                                           ; 00784: s_ashr_i32 s1, s0, 31
    G1250_S_ADD_NC_U64 4, 36, 4                                                ; 00788: s_add_nc_u64 s[4:5], s[36:37], s[4:5]
    G1250_S_LSHL_B64 0, 0, R_IMM(1)                                            ; 0078c: s_lshl_b64 s[0:1], s[0:1], 1
    G1250_S_DELAY_ALU 0x499                                                    ; 00790: s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
    G1250_S_ADD_NC_U64 0, 4, 0                                                 ; 00794: s_add_nc_u64 s[0:1], s[4:5], s[0:1]
    G1250_S_OR_B64 0, 0, S_LIT64, 0xfc00000000000000                           ; 00798: s_or_b64 s[0:1], s[0:1], 0xfc00000000000000
    G1250_S_BARRIER_WAIT 0xffff                                                ; 007a4: s_barrier_wait 0xffff
    G1250_S_WAIT_ALU 0xf9f                                                     ; 007a8: s_wait_alu depctr_va_vdst(0)
    G1250_DS_LOAD_B128 80, 88, 32768                                           ; 007ac: ds_load_b128 v[80:83], v88 offset:32768
    G1250_DS_LOAD_B128 84, 88, 33280                                           ; 007b4: ds_load_b128 v[84:87], v88 offset:33280
    G1250_S_WAIT_ALU 0xff8b                                                    ; 007bc: s_wait_alu depctr_vm_vsrc(2)
    G1250_DS_LOAD_B128 90, 88, 33792                                           ; 007c0: ds_load_b128 v[90:93], v88 offset:33792
    G1250_DS_LOAD_B128 94, 88, 34304                                           ; 007c8: ds_load_b128 v[94:97], v88 offset:34304
    G1250_DS_LOAD_B128 98, 88, 34816                                           ; 007d0: ds_load_b128 v[98:101], v88 offset:34816
    G1250_DS_LOAD_B128 102, 88, 35328                                          ; 007d8: ds_load_b128 v[102:105], v88 offset:35328
    G1250_DS_LOAD_B128 106, 88, 35840                                          ; 007e0: ds_load_b128 v[106:109], v88 offset:35840
    G1250_DS_LOAD_B128 110, 88, 36352                                          ; 007e8: ds_load_b128 v[110:113], v88 offset:36352
    G1250_DS_LOAD_B128 114, 88, 49152                                          ; 007f0: ds_load_b128 v[114:117], v88 offset:49152
    G1250_DS_LOAD_B128 118, 88, 49664                                          ; 007f8: ds_load_b128 v[118:121], v88 offset:49664
    G1250_DS_LOAD_B128 122, 88, 50176                                          ; 00800: ds_load_b128 v[122:125], v88 offset:50176
    G1250_DS_LOAD_B128 126, 88, 50688                                          ; 00808: ds_load_b128 v[126:129], v88 offset:50688
    G1250_DS_LOAD_B128 130, 88, 51200                                          ; 00810: ds_load_b128 v[130:133], v88 offset:51200
    G1250_DS_LOAD_B128 134, 88, 51712                                          ; 00818: ds_load_b128 v[134:137], v88 offset:51712
    G1250_DS_LOAD_B128 138, 88, 52224                                          ; 00820: ds_load_b128 v[138:141], v88 offset:52224
    G1250_DS_LOAD_B128 142, 88, 52736                                          ; 00828: ds_load_b128 v[142:145], v88 offset:52736
    G1250_S_WAIT_TENSORCNT 0x0                                                 ; 00830: s_wait_tensorcnt 0x0
    G1250_S_WAIT_ASYNCCNT 0x0                                                  ; 00834: s_wait_asynccnt 0x0
    G1250_S_WAIT_DSCNT 0x0                                                     ; 00838: s_wait_dscnt 0x0
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 0083c: s_barrier_signal -1
    G1250_S_BARRIER_WAIT 0xffff                                                ; 00840: s_barrier_wait 0xffff
    G1250_DS_LOAD_B128 48, 12                                                  ; 00844: ds_load_b128 v[48:51], v12
    G1250_DS_LOAD_B128 52, 12, 32                                              ; 0084c: ds_load_b128 v[52:55], v12 offset:32
    G1250_DS_LOAD_B128 56, 12, 64                                              ; 00854: ds_load_b128 v[56:59], v12 offset:64
    G1250_DS_LOAD_B128 60, 12, 96                                              ; 0085c: ds_load_b128 v[60:63], v12 offset:96
    G1250_S_WAIT_ALU 0xff93                                                    ; 00864: s_wait_alu depctr_vm_vsrc(4)
    G1250_DS_LOAD_2ADDR_B32 88, 150, 0, 32                                     ; 00868: ds_load_2addr_b32 v[88:89], v150 offset1:32
    G1250_DS_LOAD_B128 146, 2                                                  ; 00870: ds_load_b128 v[146:149], v2
    G1250_DS_LOAD_B128 32, 12, 128                                             ; 00878: ds_load_b128 v[32:35], v12 offset:128
    G1250_DS_LOAD_B128 36, 12, 160                                             ; 00880: ds_load_b128 v[36:39], v12 offset:160
    G1250_DS_LOAD_B128 40, 12, 192                                             ; 00888: ds_load_b128 v[40:43], v12 offset:192
    G1250_DS_LOAD_B128 44, 12, 224                                             ; 00890: ds_load_b128 v[44:47], v12 offset:224
    G1250_DS_LOAD_B128 16, 12, 256                                             ; 00898: ds_load_b128 v[16:19], v12 offset:256
    G1250_DS_LOAD_B128 20, 12, 288                                             ; 008a0: ds_load_b128 v[20:23], v12 offset:288
    G1250_DS_LOAD_B128 24, 12, 320                                             ; 008a8: ds_load_b128 v[24:27], v12 offset:320
    G1250_DS_LOAD_B128 28, 12, 352                                             ; 008b0: ds_load_b128 v[28:31], v12 offset:352
    G1250_S_WAIT_ALU 0xff9b                                                    ; 008b8: s_wait_alu depctr_vm_vsrc(6)
    G1250_DS_LOAD_B128 0, 12, 384                                              ; 008bc: ds_load_b128 v[0:3], v12 offset:384
    G1250_DS_LOAD_B128 4, 12, 416                                              ; 008c4: ds_load_b128 v[4:7], v12 offset:416
    G1250_DS_LOAD_B128 8, 12, 448                                              ; 008cc: ds_load_b128 v[8:11], v12 offset:448
    G1250_S_WAIT_ALU 0xff83                                                    ; 008d4: s_wait_alu depctr_vm_vsrc(0)
    G1250_DS_LOAD_B128 12, 12, 480                                             ; 008d8: ds_load_b128 v[12:15], v12 offset:480
    G1250_DS_LOAD_2ADDR_B32 150, 150, 68, 100                                  ; 008e0: ds_load_2addr_b32 v[150:151], v150 offset0:68 offset1:100
    G1250_S_WAIT_DSCNT 0xd                                                     ; 008e8: s_wait_dscnt 0xd
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 64, R_VSRC(80), R_VSRC(48), R_VSRC(64), R_VSRC(88), R_VSRC(146), WMMA_A_FMT(MATRIX_FMT_FP4) ; 008ec: v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[80:87], v[48:63], v[64:71], v88, v146 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 72, R_VSRC(114), R_VSRC(48), R_VSRC(72), R_VSRC(88), R_VSRC(146), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 008fc: v_wmma_scale_f32_16x16x128_f8f6f4 v[72:79], v[114:121], v[48:63], v[72:79], v88, v146 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_DSCNT 0x9                                                     ; 0090c: s_wait_dscnt 0x9
    G1250_S_DELAY_ALU 0x316                                                    ; 00910: s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 64, R_VSRC(90), R_VSRC(32), R_VSRC(64), R_VSRC(89), R_VSRC(147), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00914: v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[90:97], v[32:47], v[64:71], v89, v147 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 72, R_VSRC(122), R_VSRC(32), R_VSRC(72), R_VSRC(89), R_VSRC(147), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00924: v_wmma_scale_f32_16x16x128_f8f6f4 v[72:79], v[122:129], v[32:47], v[72:79], v89, v147 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_DSCNT 0x0                                                     ; 00934: s_wait_dscnt 0x0
    G1250_S_DELAY_ALU 0x316                                                    ; 00938: s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 64, R_VSRC(98), R_VSRC(16), R_VSRC(64), R_VSRC(150), R_VSRC(148), WMMA_A_FMT(MATRIX_FMT_FP4) ; 0093c: v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[98:105], v[16:31], v[64:71], v150, v148 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 72, R_VSRC(130), R_VSRC(16), R_VSRC(72), R_VSRC(150), R_VSRC(148), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 0094c: v_wmma_scale_f32_16x16x128_f8f6f4 v[72:79], v[130:137], v[16:31], v[72:79], v150, v148 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_DELAY_ALU 0x316                                                    ; 0095c: s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 64, R_VSRC(106), R_VSRC(0), R_VSRC(64), R_VSRC(151), R_VSRC(149), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00960: v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[106:113], v[0:15], v[64:71], v151, v149 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 72, R_VSRC(138), R_VSRC(0), R_VSRC(72), R_VSRC(151), R_VSRC(149), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00970: v_wmma_scale_f32_16x16x128_f8f6f4 v[72:79], v[138:145], v[0:15], v[72:79], v151, v149 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_V_NOP                                                                ; 00980: v_nop
    G1250_V_NOP                                                                ; 00984: v_nop
    G1250_V_NOP                                                                ; 00988: v_nop
    G1250_V_NOP                                                                ; 0098c: v_nop
    G1250_S_DELAY_ALU 0x316                                                    ; 00990: s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
    G1250_V_CVT_PK_BF16_F32 0, R_VSRC(64), R_VSRC(65), R_IMM(0)                ; 00994: v_cvt_pk_bf16_f32 v0, v64, v65
    G1250_V_CVT_PK_BF16_F32 1, R_VSRC(66), R_VSRC(67), R_IMM(0)                ; 0099c: v_cvt_pk_bf16_f32 v1, v66, v67
    G1250_V_CVT_PK_BF16_F32 2, R_VSRC(68), R_VSRC(69), R_IMM(0)                ; 009a4: v_cvt_pk_bf16_f32 v2, v68, v69
    G1250_V_CVT_PK_BF16_F32 3, R_VSRC(70), R_VSRC(71), R_IMM(0)                ; 009ac: v_cvt_pk_bf16_f32 v3, v70, v71
    G1250_V_CVT_PK_BF16_F32 4, R_VSRC(72), R_VSRC(73), R_IMM(0)                ; 009b4: v_cvt_pk_bf16_f32 v4, v72, v73
    G1250_V_CVT_PK_BF16_F32 5, R_VSRC(74), R_VSRC(75), R_IMM(0)                ; 009bc: v_cvt_pk_bf16_f32 v5, v74, v75
    G1250_V_CVT_PK_BF16_F32 6, R_VSRC(76), R_VSRC(77), R_IMM(0)                ; 009c4: v_cvt_pk_bf16_f32 v6, v76, v77
    G1250_V_CVT_PK_BF16_F32 7, R_VSRC(78), R_VSRC(79), R_IMM(0)                ; 009cc: v_cvt_pk_bf16_f32 v7, v78, v79
    G1250_S_WAIT_ALU 0x4f9f                                                    ; 009d4: s_wait_alu depctr_va_vdst(4)
    G1250_BUFFER_STORE_B128 0, 152, 0, S_NULL, 0, M_OFFEN|M_FMT(1)             ; 009d8: buffer_store_b128 v[0:3], v152, s[0:3], null offen
    G1250_S_WAIT_ALU 0xf9f                                                     ; 009e4: s_wait_alu depctr_va_vdst(0)
    G1250_BUFFER_STORE_B128 4, 152, 0, S_NULL, 128, M_OFFEN|M_FMT(1)           ; 009e8: buffer_store_b128 v[4:7], v152, s[0:3], null offen offset:128
L_009f4:
    G1250_S_SENDMSG 0x3                                                        ; 009f4: s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
    G1250_S_ENDPGM                                                             ; 009f8: s_endpgm
