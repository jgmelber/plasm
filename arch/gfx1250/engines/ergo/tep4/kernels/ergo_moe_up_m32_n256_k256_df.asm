; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ergo_moe_up_m32_n256_k256_df.asm - ergo_moe_up_m32_n256_k256_b3.asm for a down pass that starts without a barrier:
; device-scope output stores (16), a flag a wave. Written by gen/gen_moe_df.py, which describes the protocol.
%include "gfx1250_ext.inc"

    G1250_KERNEL_DESC_FULL 131680, 0, 96, 0xc00f000f, 0x00000384, 0x00000370, 0x0408, 0x0000  ; lds, private, kernarg, rsrc1, rsrc2, rsrc3, code_props, preload

code_start:
    G1250_S_SETREG_IMM32_B32 HWREG(1, 25, 1), 0x1                              ; 00000: s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1
    G1250_S_MOV_B64 64, R_IMM(0)                                               ; 00008: s_mov_b64 s[64:65], 0
    G1250_V_NOP                                                                ; 0000c: v_nop
    G1250_GLOBAL_PREFETCH_B8 0, 0, 64, 0, M_SCOPE_SE                           ; 00010: global_prefetch_b8 v0, s[64:65] scope:SCOPE_SE
    G1250_S_SETREG_IMM32_B32 HWREG(26, 0, 2), 0x2                              ; 0001c: s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2
    G1250_S_LOAD_B128 96, 0, 80, S_NULL
    G1250_S_LOAD_B32 101, 0, 72, S_NULL
    G1250_S_WAIT_KMCNT 0
    G1250_S_LSHR_B32 104, S_TTMP(9), R_IMM(4)
    G1250_S_AND_B32 105, S_TTMP(9), R_IMM(15)
    G1250_S_MUL_I32 100, 105, 101
    R4_S_ADD_CO_U32 100, 100, 104
    G1250_V_MOV_B32_E32 88, R_IMM(0)                                           ; 00024: v_mov_b32_e32 v88, 0
    G1250_S_LOAD_B128 4, 0, 64, S_NULL, M_NV                                   ; 00028: s_load_b128 s[4:7], s[0:1], 0x40 nv
    G1250_S_MOV_B32 52, R_IMM(1)                                               ; 00030: s_mov_b32 s52, 1
    G1250_S_SETREG_IMM32_B32 HWREG(1, 23, 1), 0x1                              ; 00034: s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 23, 1), 1
    G1250_S_WAIT_KMCNT 0x0                                                     ; 0003c: s_wait_kmcnt 0x0
    G1250_S_ABS_I32 2, 6                                                       ; 00040: s_abs_i32 s2, s6
    G1250_S_XOR_B32 3, 100, 6                                            ; 00044: s_xor_b32 s3, ttmp9, s6
    G1250_S_CVT_F32_U32 8, 2                                                   ; 00048: s_cvt_f32_u32 s8, s2
    G1250_S_ABS_I32 9, 100                                               ; 0004c: s_abs_i32 s9, ttmp9
    G1250_S_ASHR_I32 3, 3, R_IMM(31)                                           ; 00050: s_ashr_i32 s3, s3, 31
    G1250_S_SUB_CO_I32 10, R_IMM(0), 2                                         ; 00054: s_sub_co_i32 s10, 0, s2
    G1250_V_S_RCP_F32 8, 8, R_IMM(0), R_IMM(0)                                 ; 00058: v_s_rcp_f32 s8, s8
    G1250_S_WAIT_ALU 0xf9f                                                     ; 00060: s_wait_alu depctr_va_vdst(0)
    G1250_GLOBAL_LOAD_B32 1, 88, 4                                             ; 00064: global_load_b32 v1, v88, s[4:5]
    G1250_S_WAIT_XCNT 0x0                                                      ; 00070: s_wait_xcnt 0x0
    G1250_S_MUL_F32 4, 8, S_LIT32, 0x4f7ffffe                                  ; 00074: s_mul_f32 s4, s8, 0x4f7ffffe
    G1250_S_MOV_B32 57, R_IMM(0)                                               ; 0007c: s_mov_b32 s57, 0
    G1250_S_DELAY_ALU 0x59a                                                    ; 00080: s_delay_alu instid0(SALU_CYCLE_2) | instskip(NEXT) | instid1(SALU_CYCLE_3)
    G1250_S_CVT_U32_F32 4, 4                                                   ; 00084: s_cvt_u32_f32 s4, s4
    G1250_S_MUL_I32 10, 10, 4                                                  ; 00088: s_mul_i32 s10, s10, s4
    G1250_S_DELAY_ALU 0x499                                                    ; 0008c: s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
    G1250_S_MUL_HI_U32 5, 4, 10                                                ; 00090: s_mul_hi_u32 s5, s4, s10
    G1250_S_ADD_CO_I32 4, 4, 5                                                 ; 00094: s_add_co_i32 s4, s4, s5
    G1250_S_DELAY_ALU 0x499                                                    ; 00098: s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
    G1250_S_MUL_HI_U32 4, 9, 4                                                 ; 0009c: s_mul_hi_u32 s4, s9, s4
    G1250_S_MUL_I32 5, 4, 2                                                    ; 000a0: s_mul_i32 s5, s4, s2
    G1250_S_ADD_CO_I32 8, 4, R_IMM(1)                                          ; 000a4: s_add_co_i32 s8, s4, 1
    G1250_S_SUB_CO_I32 5, 9, 5                                                 ; 000a8: s_sub_co_i32 s5, s9, s5
    G1250_S_DELAY_ALU 0x9                                                      ; 000ac: s_delay_alu instid0(SALU_CYCLE_1)
    G1250_S_SUB_CO_I32 9, 5, 2                                                 ; 000b0: s_sub_co_i32 s9, s5, s2
    G1250_S_CMP_GE_U32 5, 2                                                    ; 000b4: s_cmp_ge_u32 s5, s2
    G1250_S_CSELECT_B32 4, 8, 4                                                ; 000b8: s_cselect_b32 s4, s8, s4
    G1250_S_CSELECT_B32 5, 9, 5                                                ; 000bc: s_cselect_b32 s5, s9, s5
    G1250_S_ADD_CO_I32 8, 4, R_IMM(1)                                          ; 000c0: s_add_co_i32 s8, s4, 1
    G1250_S_CMP_GE_U32 5, 2                                                    ; 000c4: s_cmp_ge_u32 s5, s2
    G1250_S_CSELECT_B32 2, 8, 4                                                ; 000c8: s_cselect_b32 s2, s8, s4
    G1250_S_DELAY_ALU 0x499                                                    ; 000cc: s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
    G1250_S_XOR_B32 2, 2, 3                                                    ; 000d0: s_xor_b32 s2, s2, s3
    G1250_S_SUB_CO_I32 33, 2, 3                                                ; 000d4: s_sub_co_i32 s33, s2, s3
    G1250_S_DELAY_ALU 0x499                                                    ; 000d8: s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
    G1250_S_MUL_I32 2, 33, 6                                                   ; 000dc: s_mul_i32 s2, s33, s6
    G1250_S_SUB_CO_I32 2, 100, 2                                         ; 000e0: s_sub_co_i32 s2, ttmp9, s2
    G1250_S_WAIT_LOADCNT 0x0                                                   ; 000e4: s_wait_loadcnt 0x0
    G1250_V_CMP_LT_I32_E32 2, 1                                                ; 000e8: v_cmp_lt_i32_e32 vcc_lo, s2, v1
    G1250_S_CBRANCH_VCCZ L_01b64                                               ; 000ec: s_cbranch_vccz 1693
    G1250_V_DUAL3 VOPD3_MOV_B32, 2, 2, 0, 0, VOPD3_BITOP2_B32, 1, R_IMM(31), 0, 64 ; 000f0: v_dual_mov_b32 v2, s2 :: v_dual_bitop2_b32 v1, 31, v0 bitop3:0x40
    G1250_V_DUAL3 VOPD3_LSHLREV_B32, 3, R_IMM(8), 0, 0, VOPD3_BITOP2_B32, 73, R_IMM(16), 0, 64 ; 000fc: v_dual_lshlrev_b32 v3, 8, v0 :: v_dual_bitop2_b32 v73, 16, v0 bitop3:0x40
    G1250_V_DUAL VOPD_MOV_B32, 89, R_VSRC(88), 0, VOPD_MOV_B32, 90, R_VSRC(88), 0 ; 00108: v_dual_mov_b32 v89, v88 :: v_dual_mov_b32 v90, v88
    G1250_V_DUAL VOPD_MOV_B32, 91, R_VSRC(88), 0, VOPD_MOV_B32, 92, R_VSRC(88), 0 ; 00110: v_dual_mov_b32 v91, v88 :: v_dual_mov_b32 v92, v88
    G1250_V_DUAL VOPD_MOV_B32, 93, R_VSRC(88), 0, VOPD_MOV_B32, 94, R_VSRC(88), 0 ; 00118: v_dual_mov_b32 v93, v88 :: v_dual_mov_b32 v94, v88
    G1250_S_LSHL_B32 34, 2, R_IMM(5)                                           ; 00120: s_lshl_b32 s34, s2, 5
    G1250_V_MOV_B32_E32 95, R_VSRC(88)                                         ; 00124: v_mov_b32_e32 v95, v88
    G1250_S_BFE_U32 75, S_TTMP(8), S_LIT32, 0x50019                            ; 00128: s_bfe_u32 s75, ttmp8, 0x50019
    G1250_V_DUAL3 VOPD3_MOV_B32, 128, R_VSRC(88), 0, 0, VOPD3_BITOP2_B32, 4, 34, 1, 84 ; 00130: v_dual_mov_b32 v128, v88 :: v_dual_bitop2_b32 v4, s34, v1 bitop3:0x54
    G1250_V_DUAL VOPD_MOV_B32, 129, R_VSRC(88), 0, VOPD_MOV_B32, 130, R_VSRC(88), 0 ; 0013c: v_dual_mov_b32 v129, v88 :: v_dual_mov_b32 v130, v88
    G1250_V_DUAL VOPD_MOV_B32, 131, R_VSRC(88), 0, VOPD_MOV_B32, 132, R_VSRC(88), 0 ; 00144: v_dual_mov_b32 v131, v88 :: v_dual_mov_b32 v132, v88
    G1250_V_DUAL VOPD_MOV_B32, 133, R_VSRC(88), 0, VOPD_MOV_B32, 134, R_VSRC(88), 0 ; 0014c: v_dual_mov_b32 v133, v88 :: v_dual_mov_b32 v134, v88
    G1250_V_MOV_B32_E32 135, R_VSRC(88)                                        ; 00154: v_mov_b32_e32 v135, v88
    G1250_S_MOV_B32 28, R_IMM(4)                                               ; 00158: s_mov_b32 s28, 4
    G1250_S_LSHL_B32 26, 33, R_IMM(4)                                          ; 0015c: s_lshl_b32 s26, s33, 4
    G1250_S_LSHL_B32 60, 33, R_IMM(3)                                          ; 00160: s_lshl_b32 s60, s33, 3
    G1250_S_MOV_B32 63, 57                                                     ; 00164: s_mov_b32 s63, s57
    G1250_S_MOV_B32 29, S_LIT32, 0x10000                                       ; 00168: s_mov_b32 s29, 0x10000
    G1250_S_MOV_B32 24, 57                                                     ; 00170: s_mov_b32 s24, s57
    G1250_S_MOV_B32 25, 57                                                     ; 00174: s_mov_b32 s25, s57
    G1250_S_MOV_B32 30, 57                                                     ; 00178: s_mov_b32 s30, s57
    G1250_S_MOV_B32 31, 57                                                     ; 0017c: s_mov_b32 s31, s57
    G1250_V_MOV_B32_E32 120, R_VSRC(88)                                        ; 00180: v_mov_b32_e32 v120, v88
    G1250_S_LSHL_B32 74, 75, R_IMM(5)                                          ; 00184: s_lshl_b32 s74, s75, 5
    G1250_V_MOV_B32_E32 121, R_VSRC(88)                                        ; 00188: v_mov_b32_e32 v121, v88
    G1250_S_ASHR_I32 35, 34, R_IMM(31)                                         ; 0018c: s_ashr_i32 s35, s34, 31
    G1250_V_MOV_B32_E32 122, R_VSRC(88)                                        ; 00190: v_mov_b32_e32 v122, v88
    G1250_S_LSHL_B64 2, 34, R_IMM(2)                                           ; 00194: s_lshl_b64 s[2:3], s[34:35], 2
    G1250_V_MOV_B32_E32 123, R_VSRC(88)                                        ; 00198: v_mov_b32_e32 v123, v88
    G1250_S_AND_B32 70, 74, S_LIT32, 0x60                                      ; 0019c: s_and_b32 s70, s74, 0x60
    G1250_V_MOV_B32_E32 124, R_VSRC(88)                                        ; 001a4: v_mov_b32_e32 v124, v88
    G1250_S_ASHR_I32 27, 26, R_IMM(31)                                         ; 001a8: s_ashr_i32 s27, s26, 31
    G1250_V_MOV_B32_E32 6, 70                                                  ; 001ac: v_mov_b32_e32 v6, s70
    G1250_S_LSHL_B64 64, 26, R_IMM(16)                                         ; 001b0: s_lshl_b64 s[64:65], s[26:27], 16
    G1250_V_MOV_B32_E32 125, R_VSRC(88)                                        ; 001b4: v_mov_b32_e32 v125, v88
    G1250_S_SUB_CO_I32 4, S_LIT32, 26, 0x100                                   ; 001b8: s_sub_co_i32 s4, 0x100, s26
    G1250_V_MOV_B32_E32 126, R_VSRC(88)                                        ; 001c0: v_mov_b32_e32 v126, v88
    G1250_S_MAX_I32 27, 4, R_IMM(0)                                            ; 001c4: s_max_i32 s27, s4, 0
    G1250_V_MOV_B32_E32 127, R_VSRC(88)                                        ; 001c8: v_mov_b32_e32 v127, v88
    G1250_S_MOV_B32 56, S_LIT32, 0xc0000001                                    ; 001cc: s_mov_b32 s56, 0xc0000001
    G1250_V_MOV_B32_E32 136, R_VSRC(88)                                        ; 001d4: v_mov_b32_e32 v136, v88
    G1250_S_MOV_B32 40, R_IMM(2)                                               ; 001d8: s_mov_b32 s40, 2
    G1250_V_MOV_B32_E32 137, R_VSRC(88)                                        ; 001dc: v_mov_b32_e32 v137, v88
    G1250_S_MOV_B32 48, R_IMM(8)                                               ; 001e0: s_mov_b32 s48, 8
    G1250_V_MOV_B32_E32 138, R_VSRC(88)                                        ; 001e4: v_mov_b32_e32 v138, v88
    G1250_S_MOVK_I32 49, 0x2000                                                ; 001e8: s_movk_i32 s49, 0x2000
    G1250_V_MOV_B32_E32 139, R_VSRC(88)                                        ; 001ec: v_mov_b32_e32 v139, v88
    G1250_S_BREV_B32 45, R_IMM(4)                                              ; 001f0: s_brev_b32 s45, 4
    G1250_V_MOV_B32_E32 140, R_VSRC(88)                                        ; 001f4: v_mov_b32_e32 v140, v88
    G1250_S_MOV_B32 44, S_LIT32, 0x7500000                                     ; 001f8: s_mov_b32 s44, 0x7500000
    G1250_V_MOV_B32_E32 141, R_VSRC(88)                                        ; 00200: v_mov_b32_e32 v141, v88
    G1250_S_MOV_B32 50, 57                                                     ; 00204: s_mov_b32 s50, s57
    G1250_V_MOV_B32_E32 142, R_VSRC(88)                                        ; 00208: v_mov_b32_e32 v142, v88
    G1250_S_MOV_B32 51, 57                                                     ; 0020c: s_mov_b32 s51, s57
    G1250_V_MOV_B32_E32 143, R_VSRC(88)                                        ; 00210: v_mov_b32_e32 v143, v88
    G1250_S_MOV_B32 67, 57                                                     ; 00214: s_mov_b32 s67, s57
    G1250_V_MOV_B32_E32 80, R_VSRC(88)                                         ; 00218: v_mov_b32_e32 v80, v88
    G1250_S_MOV_B32 42, 57                                                     ; 0021c: s_mov_b32 s42, s57
    G1250_V_MOV_B32_E32 81, R_VSRC(88)                                         ; 00220: v_mov_b32_e32 v81, v88
    G1250_S_MOV_B32 43, 57                                                     ; 00224: s_mov_b32 s43, s57
    G1250_V_MOV_B32_E32 82, R_VSRC(88)                                         ; 00228: v_mov_b32_e32 v82, v88
    G1250_S_MOV_B32 76, 57                                                     ; 0022c: s_mov_b32 s76, s57
    G1250_V_MOV_B32_E32 83, R_VSRC(88)                                         ; 00230: v_mov_b32_e32 v83, v88
    G1250_S_MOV_B32 36, 44                                                     ; 00234: s_mov_b32 s36, s44
    G1250_V_MOV_B32_E32 84, R_VSRC(88)                                         ; 00238: v_mov_b32_e32 v84, v88
    G1250_S_MOV_B32 37, 45                                                     ; 0023c: s_mov_b32 s37, s45
    G1250_V_MOV_B32_E32 85, R_VSRC(88)                                         ; 00240: v_mov_b32_e32 v85, v88
    G1250_S_MOV_B32 41, 49                                                     ; 00244: s_mov_b32 s41, s49
    G1250_V_MOV_B32_E32 86, R_VSRC(88)                                         ; 00248: v_mov_b32_e32 v86, v88
    G1250_S_MOV_B32 77, 40                                                     ; 0024c: s_mov_b32 s77, s40
    G1250_V_DUAL VOPD_MOV_B32, 87, R_VSRC(88), 0, VOPD_MOV_B32, 96, R_VSRC(88), 0 ; 00250: v_dual_mov_b32 v87, v88 :: v_dual_mov_b32 v96, v88
    G1250_V_DUAL VOPD_MOV_B32, 97, R_VSRC(88), 0, VOPD_MOV_B32, 98, R_VSRC(88), 0 ; 00258: v_dual_mov_b32 v97, v88 :: v_dual_mov_b32 v98, v88
    G1250_V_DUAL VOPD_MOV_B32, 99, R_VSRC(88), 0, VOPD_MOV_B32, 100, R_VSRC(88), 0 ; 00260: v_dual_mov_b32 v99, v88 :: v_dual_mov_b32 v100, v88
    G1250_V_DUAL VOPD_MOV_B32, 101, R_VSRC(88), 0, VOPD_MOV_B32, 102, R_VSRC(88), 0 ; 00268: v_dual_mov_b32 v101, v88 :: v_dual_mov_b32 v102, v88
    G1250_V_DUAL VOPD_MOV_B32, 103, R_VSRC(88), 0, VOPD_MOV_B32, 104, R_VSRC(88), 0 ; 00270: v_dual_mov_b32 v103, v88 :: v_dual_mov_b32 v104, v88
    G1250_V_DUAL VOPD_MOV_B32, 105, R_VSRC(88), 0, VOPD_MOV_B32, 106, R_VSRC(88), 0 ; 00278: v_dual_mov_b32 v105, v88 :: v_dual_mov_b32 v106, v88
    G1250_V_DUAL VOPD_MOV_B32, 107, R_VSRC(88), 0, VOPD_MOV_B32, 108, R_VSRC(88), 0 ; 00280: v_dual_mov_b32 v107, v88 :: v_dual_mov_b32 v108, v88
    G1250_V_DUAL VOPD_MOV_B32, 109, R_VSRC(88), 0, VOPD_MOV_B32, 110, R_VSRC(88), 0 ; 00288: v_dual_mov_b32 v109, v88 :: v_dual_mov_b32 v110, v88
    G1250_V_DUAL VOPD_MOV_B32, 111, R_VSRC(88), 0, VOPD_MOV_B32, 112, R_VSRC(88), 0 ; 00290: v_dual_mov_b32 v111, v88 :: v_dual_mov_b32 v112, v88
    G1250_V_DUAL VOPD_MOV_B32, 113, R_VSRC(88), 0, VOPD_MOV_B32, 114, R_VSRC(88), 0 ; 00298: v_dual_mov_b32 v113, v88 :: v_dual_mov_b32 v114, v88
    G1250_V_DUAL VOPD_MOV_B32, 115, R_VSRC(88), 0, VOPD_MOV_B32, 116, R_VSRC(88), 0 ; 002a0: v_dual_mov_b32 v115, v88 :: v_dual_mov_b32 v116, v88
    G1250_V_DUAL VOPD_MOV_B32, 117, R_VSRC(88), 0, VOPD_MOV_B32, 118, R_VSRC(88), 0 ; 002a8: v_dual_mov_b32 v117, v88 :: v_dual_mov_b32 v118, v88
    G1250_V_DUAL3 VOPD3_MOV_B32, 119, R_VSRC(88), 0, 0, VOPD3_BITOP2_B32, 149, 74, 1, 84 ; 002b0: v_dual_mov_b32 v119, v88 :: v_dual_bitop2_b32 v149, s74, v1 bitop3:0x54
    G1250_V_DUAL3 VOPD3_LSHLREV_B32, 5, R_IMM(3), 1, 0, VOPD3_LSHLREV_B32, 12, R_IMM(4), 1, 0 ; 002bc: v_dual_lshlrev_b32 v5, 3, v1 :: v_dual_lshlrev_b32 v12, 4, v1
    G1250_V_AND_B32_E32 151, S_LIT32, 3, 0xf00                                 ; 002c8: v_and_b32_e32 v151, 0xf00, v3
    G1250_V_LSHLREV_B32_E32 148, R_IMM(5), 73                                  ; 002d0: v_lshlrev_b32_e32 v148, 5, v73
    G1250_S_DELAY_ALU 0x214                                                    ; 002d4: s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
    G1250_V_LSHLREV_B32_E32 1, R_IMM(2), 149                                   ; 002d8: v_lshlrev_b32_e32 v1, 2, v149
    G1250_V_ADD3_U32 147, S_LIT32, R_IMM(0), R_VSRC(5), 0, 0x1ff60             ; 002dc: v_add3_u32 v147, 0x1ff60, 0, v5
    G1250_V_ADD3_U32 146, S_LIT32, R_IMM(0), R_VSRC(5), 0, 0x20060             ; 002e8: v_add3_u32 v146, 0x20060, 0, v5
    G1250_V_LSHRREV_B32_E32 152, R_IMM(4), 151                                 ; 002f4: v_lshrrev_b32_e32 v152, 4, v151
    G1250_S_LOAD_B512 8, 0, 0, S_NULL, M_NV                                    ; 002f8: s_load_b512 s[8:23], s[0:1], 0x0 nv
    G1250_V_AND_B32_E32 150, S_LIT32, 1, 0x13c                                 ; 00300: v_and_b32_e32 v150, 0x13c, v1
    G1250_S_WAIT_KMCNT 0x0                                                     ; 00308: s_wait_kmcnt 0x0
    G1250_S_ADD_NC_U64 0, 22, 2                                                ; 0030c: s_add_nc_u64 s[0:1], s[22:23], s[2:3]
    G1250_S_BITSET1_B32 13, R_IMM(31)                                          ; 00310: s_bitset1_b32 s13, 31
    G1250_S_MOV_B32 58, 12                                                     ; 00314: s_mov_b32 s58, s12
    G1250_S_ADD_NC_U64 72, 12, S_LIT32, 0x100                                  ; 00318: s_add_nc_u64 s[72:73], s[12:13], 0x100
    G1250_S_WAIT_ALU 0xf9f                                                     ; 00320: s_wait_alu depctr_va_vdst(0)
    G1250_GLOBAL_LOAD_B32 1, 4, 22, 0, M_SCALE_OFFSET                          ; 00324: global_load_b32 v1, v4, s[22:23] scale_offset
    G1250_S_ADD_NC_U64 68, 72, S_LIT32, 0x100                                  ; 00330: s_add_nc_u64 s[68:69], s[72:73], 0x100
    G1250_GLOBAL_LOAD_B32 10, 2, 20, 0, M_SCALE_OFFSET                         ; 00338: global_load_b32 v10, v2, s[20:21] scale_offset
    G1250_S_WAIT_ALU 0xff83                                                    ; 00344: s_wait_alu depctr_vm_vsrc(0)
    G1250_GLOBAL_LOAD_B128 2, 6, 0, 16                                         ; 00348: global_load_b128 v[2:5], v6, s[0:1] offset:16
    G1250_S_WAIT_ALU 0xff83                                                    ; 00354: s_wait_alu depctr_vm_vsrc(0)
    G1250_GLOBAL_LOAD_B128 6, 6, 0                                             ; 00358: global_load_b128 v[6:9], v6, s[0:1]
    G1250_S_WAIT_LOADCNT 0x3                                                   ; 00364: s_wait_loadcnt 0x3
    G1250_V_MAX_I32_E32 1, R_IMM(0), 1                                         ; 00368: v_max_i32_e32 v1, 0, v1
    G1250_S_WAIT_LOADCNT 0x2                                                   ; 0036c: s_wait_loadcnt 0x2
    G1250_V_READFIRSTLANE_B32 38, R_VSRC(10)                                   ; 00370: v_readfirstlane_b32 s38, v10
    G1250_S_WAIT_LOADCNT 0x1                                                   ; 00374: s_wait_loadcnt 0x1
    G1250_V_CMP_GT_I32_E32 R_IMM(0), 2                                         ; 00378: v_cmp_gt_i32_e32 vcc_lo, 0, v2
    G1250_S_WAIT_LOADCNT 0x0                                                   ; 0037c: s_wait_loadcnt 0x0
    G1250_V_CMP_GT_I32_E64 0, R_IMM(0), R_VSRC(6), R_IMM(0)                    ; 00380: v_cmp_gt_i32_e64 s0, 0, v6
    G1250_V_LSHLREV_B32_E32 10, R_IMM(8), 1                                    ; 00388: v_lshlrev_b32_e32 v10, 8, v1
    G1250_V_CMP_GT_I32_E64 1, R_IMM(0), R_VSRC(7), R_IMM(0)                    ; 0038c: v_cmp_gt_i32_e64 s1, 0, v7
    G1250_V_CMP_GT_I32_E64 2, R_IMM(0), R_VSRC(8), R_IMM(0)                    ; 00394: v_cmp_gt_i32_e64 s2, 0, v8
    G1250_V_CMP_GT_I32_E64 3, R_IMM(0), R_VSRC(9), R_IMM(0)                    ; 0039c: v_cmp_gt_i32_e64 s3, 0, v9
    G1250_V_CMP_GT_I32_E64 4, R_IMM(0), R_VSRC(3), R_IMM(0)                    ; 003a4: v_cmp_gt_i32_e64 s4, 0, v3
    G1250_V_ASHRREV_I32_E32 11, R_IMM(31), 10                                  ; 003ac: v_ashrrev_i32_e32 v11, 31, v10
    G1250_V_CMP_GT_I32_E64 5, R_IMM(0), R_VSRC(4), R_IMM(0)                    ; 003b0: v_cmp_gt_i32_e64 s5, 0, v4
    G1250_V_CMP_GT_I32_E64 6, R_IMM(0), R_VSRC(5), R_IMM(0)                    ; 003b8: v_cmp_gt_i32_e64 s6, 0, v5
    G1250_V_CNDMASK_B32_E64 66, R_VSRC(6), 7, 0                                ; 003c0: v_cndmask_b32_e64 v66, v6, s7, s0
    G1250_V_CNDMASK_B32_E64 1, R_VSRC(7), 7, 1                                 ; 003c8: v_cndmask_b32_e64 v1, v7, s7, s1
    G1250_S_WAIT_ALU 0xff83                                                    ; 003d0: s_wait_alu depctr_vm_vsrc(0)
    G1250_V_ADD_NC_U64_E32 6, 14, 10                                           ; 003d4: v_add_nc_u64_e32 v[6:7], s[14:15], v[10:11]
    G1250_V_CNDMASK_B32_E64 68, R_VSRC(8), 7, 2                                ; 003d8: v_cndmask_b32_e64 v68, v8, s7, s2
    G1250_V_CNDMASK_B32_E64 67, R_VSRC(9), 7, 3                                ; 003e0: v_cndmask_b32_e64 v67, v9, s7, s3
    G1250_V_CNDMASK_B32_E64 70, R_VSRC(2), 7, S_VCC_LO                         ; 003e8: v_cndmask_b32_e64 v70, v2, s7, vcc_lo
    G1250_V_CNDMASK_B32_E64 69, R_VSRC(3), 7, 4                                ; 003f0: v_cndmask_b32_e64 v69, v3, s7, s4
    G1250_V_ADD_NC_U64_E32 2, R_IMM(8), 6                                      ; 003f8: v_add_nc_u64_e32 v[2:3], 8, v[6:7]
    G1250_V_ADD_NC_U64_E32 74, R_IMM(16), 6                                    ; 003fc: v_add_nc_u64_e32 v[74:75], 16, v[6:7]
    G1250_V_CNDMASK_B32_E64 72, R_VSRC(4), 7, 5                                ; 00400: v_cndmask_b32_e64 v72, v4, s7, s5
    G1250_V_CNDMASK_B32_E64 71, R_VSRC(5), 7, 6                                ; 00408: v_cndmask_b32_e64 v71, v5, s7, s6
    G1250_V_READFIRSTLANE_B32 0, R_VSRC(66)                                    ; 00410: v_readfirstlane_b32 s0, v66
    G1250_V_READFIRSTLANE_B32 1, R_VSRC(1)                                     ; 00414: v_readfirstlane_b32 s1, v1
    G1250_V_READFIRSTLANE_B32 2, R_VSRC(68)                                    ; 00418: v_readfirstlane_b32 s2, v68
    G1250_V_READFIRSTLANE_B32 3, R_VSRC(67)                                    ; 0041c: v_readfirstlane_b32 s3, v67
    G1250_V_READFIRSTLANE_B32 20, R_VSRC(70)                                   ; 00420: v_readfirstlane_b32 s20, v70
    G1250_V_READFIRSTLANE_B32 21, R_VSRC(69)                                   ; 00424: v_readfirstlane_b32 s21, v69
    G1250_V_READFIRSTLANE_B32 22, R_VSRC(72)                                   ; 00428: v_readfirstlane_b32 s22, v72
    G1250_V_READFIRSTLANE_B32 23, R_VSRC(71)                                   ; 0042c: v_readfirstlane_b32 s23, v71
    G1250_S_ASHR_I32 39, 38, R_IMM(31)                                         ; 00430: s_ashr_i32 s39, s38, 31
    G1250_S_DELAY_ALU 0x9                                                      ; 00434: s_delay_alu instid0(SALU_CYCLE_1)
    G1250_S_LSHL_B64 4, 38, R_IMM(24)                                          ; 00438: s_lshl_b64 s[4:5], s[38:39], 24
    G1250_S_LSHL_B64 46, 38, R_IMM(20)                                         ; 0043c: s_lshl_b64 s[46:47], s[38:39], 20
    G1250_S_ADD_NC_U64 38, 16, 4                                               ; 00440: s_add_nc_u64 s[38:39], s[16:17], s[4:5]
    G1250_S_ADD_NC_U64 4, 18, 46                                               ; 00444: s_add_nc_u64 s[4:5], s[18:19], s[46:47]
    G1250_S_BITSET1_B32 39, R_IMM(31)                                          ; 00448: s_bitset1_b32 s39, 31
    G1250_S_BITSET1_B32 5, R_IMM(31)                                           ; 0044c: s_bitset1_b32 s5, 31
    G1250_S_CMP_GT_I32 26, R_NEG(1)                                            ; 00450: s_cmp_gt_i32 s26, -1
    G1250_S_ADD_NC_U64 16, 38, 64                                              ; 00454: s_add_nc_u64 s[16:17], s[38:39], s[64:65]
    G1250_S_CSELECT_B32 6, 27, R_IMM(0)                                        ; 00458: s_cselect_b32 s6, s27, 0
    G1250_S_AND_B32 12, 75, R_IMM(3)                                           ; 0045c: s_and_b32 s12, s75, 3
    G1250_S_AND_B32 59, 13, S_LIT32, 0xc1ffffff                                ; 00460: s_and_b32 s59, s13, 0xc1ffffff
    G1250_S_LSHL_B32 13, 12, R_IMM(2)                                          ; 00468: s_lshl_b32 s13, s12, 2
    G1250_S_LSHL_B32 62, 12, R_IMM(18)                                         ; 0046c: s_lshl_b32 s62, s12, 18
    G1250_S_LSHL_B32 78, 12, R_IMM(13)                                         ; 00470: s_lshl_b32 s78, s12, 13
    G1250_S_SUB_CO_I32 6, 6, 13                                                ; 00474: s_sub_co_i32 s6, s6, s13
    G1250_S_ADD_NC_U64 54, 16, 62                                              ; 00478: s_add_nc_u64 s[54:55], s[16:17], s[62:63]
    G1250_S_MAX_I32 6, 6, R_IMM(0)                                             ; 0047c: s_max_i32 s6, s6, 0
    G1250_S_MOV_B32 53, 78                                                     ; 00480: s_mov_b32 s53, s78
    G1250_S_LSHL_B32 13, 6, R_IMM(16)                                          ; 00484: s_lshl_b32 s13, s6, 16
    G1250_S_LSHR_B32 6, 6, R_IMM(16)                                           ; 00488: s_lshr_b32 s6, s6, 16
    G1250_S_OR_B32 26, 13, R_IMM(1)                                            ; 0048c: s_or_b32 s26, s13, 1
    G1250_S_OR_B32 27, 6, S_LIT32, 0x8000000                                   ; 00490: s_or_b32 s27, s6, 0x8000000
    G1250_S_MOV_B64 16, 56                                                     ; 00498: s_mov_b64 s[16:17], s[56:57]
    G1250_S_MOV_B64 18, 58                                                     ; 0049c: s_mov_b64 s[18:19], s[58:59]
    G1250_TENSOR_LOAD_TO_LDS 52, 24                                            ; 004a0: tensor_load_to_lds s[52:55], s[24:31]
    G1250_S_LSHL_B32 46, 7, R_IMM(16)                                          ; 004ac: s_lshl_b32 s46, s7, 16
    G1250_S_LSHR_B32 6, 7, R_IMM(16)                                           ; 004b0: s_lshr_b32 s6, s7, 16
    G1250_S_MUL_I32 79, 12, S_LIT32, 0x880                                     ; 004b4: s_mul_i32 s79, s12, 0x880
    G1250_S_OR_B32 47, 6, S_LIT32, 0x1000000                                   ; 004bc: s_or_b32 s47, s6, 0x1000000
    G1250_S_ADD_CO_I32 17, 79, S_LIT32, 0x18000                                ; 004c4: s_add_co_i32 s17, s79, 0x18000
    G1250_S_ASHR_I32 61, 60, R_IMM(31)                                         ; 004cc: s_ashr_i32 s61, s60, 31
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 004d0: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS_D4 16, 44, 0, 20                                  ; 004d4: tensor_load_to_lds s[16:19], s[44:51], s[0:3], s[20:23]
    G1250_S_LSHL_B64 16, 60, R_IMM(13)                                         ; 004e0: s_lshl_b64 s[16:17], s[60:61], 13
    G1250_S_SUB_CO_I32 6, S_LIT32, 60, 0x80                                    ; 004e4: s_sub_co_i32 s6, 0x80, s60
    G1250_S_MUL_I32 80, 12, S_LIT32, 0x220                                     ; 004ec: s_mul_i32 s80, s12, 0x220
    G1250_S_MAX_I32 13, 6, R_IMM(0)                                            ; 004f4: s_max_i32 s13, s6, 0
    G1250_S_CMP_GT_I32 60, R_NEG(1)                                            ; 004f8: s_cmp_gt_i32 s60, -1
    G1250_S_ADD_NC_U64 6, 4, 16                                                ; 004fc: s_add_nc_u64 s[6:7], s[4:5], s[16:17]
    G1250_S_CSELECT_B32 13, 13, R_IMM(0)                                       ; 00500: s_cselect_b32 s13, s13, 0
    G1250_S_LSHL_B32 18, 12, R_IMM(1)                                          ; 00504: s_lshl_b32 s18, s12, 1
    G1250_S_LSHL_B32 66, 12, R_IMM(14)                                         ; 00508: s_lshl_b32 s66, s12, 14
    G1250_S_ADD_CO_I32 53, 80, S_LIT32, 0x1e5f0                                ; 0050c: s_add_co_i32 s53, s80, 0x1e5f0
    G1250_S_SUB_CO_I32 13, 13, 18                                              ; 00514: s_sub_co_i32 s13, s13, s18
    G1250_S_ADD_NC_U64 54, 6, 66                                               ; 00518: s_add_nc_u64 s[54:55], s[6:7], s[66:67]
    G1250_S_MAX_I32 13, 13, R_IMM(0)                                           ; 0051c: s_max_i32 s13, s13, 0
    G1250_S_ADD_NC_U64 6, 38, S_LIT32, 0x800                                   ; 00520: s_add_nc_u64 s[6:7], s[38:39], 0x800
    G1250_S_LSHL_B32 38, 13, R_IMM(16)                                         ; 00528: s_lshl_b32 s38, s13, 16
    G1250_S_LSHR_B32 13, 13, R_IMM(16)                                         ; 0052c: s_lshr_b32 s13, s13, 16
    G1250_S_ADD_NC_U64 4, 4, S_LIT32, 0x100                                    ; 00530: s_add_nc_u64 s[4:5], s[4:5], 0x100
    G1250_S_OR_B32 39, 13, S_LIT32, 0x1000000                                  ; 00538: s_or_b32 s39, s13, 0x1000000
    G1250_S_CMP_EQ_U32 12, R_IMM(0)                                            ; 00540: s_cmp_eq_u32 s12, 0
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 00544: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS 52, 36                                            ; 00548: tensor_load_to_lds s[52:55], s[36:43]
    G1250_S_CSELECT_B32 S_VCC_LO, R_NEG(1), R_IMM(0)                           ; 00554: s_cselect_b32 vcc_lo, -1, 0
    G1250_S_LSHL_B32 53, 70, R_IMM(6)                                          ; 00558: s_lshl_b32 s53, s70, 6
    G1250_S_ADD_NC_U64 12, 6, 64                                               ; 0055c: s_add_nc_u64 s[12:13], s[6:7], s[64:65]
    G1250_S_ADD_NC_U64 18, 6, S_LIT32, 0x800                                   ; 00560: s_add_nc_u64 s[18:19], s[6:7], 0x800
    G1250_S_ADD_NC_U64 70, 4, S_LIT32, 0x100                                   ; 00568: s_add_nc_u64 s[70:71], s[4:5], 0x100
    G1250_V_DUAL VOPD_CNDMASK_B32, 4, S_LIT32, 147, VOPD_CNDMASK_B32, 5, S_LIT32, 146, 0x7fffffff ; 00570: v_dual_cndmask_b32 v4, 0x7fffffff, v147 :: v_dual_cndmask_b32 v5, 0x7fffffff, v146
    G1250_V_ADD3_U32 153, R_IMM(0), 53, R_VSRC(12)                             ; 0057c: v_add3_u32 v153, 0, s53, v12
    G1250_S_LSHL_B32 6, 75, R_IMM(6)                                           ; 00584: s_lshl_b32 s6, s75, 6
    G1250_S_MOV_B32 58, 72                                                     ; 00588: s_mov_b32 s58, s72
    G1250_S_AND_B32 72, 6, R_IMM(64)                                           ; 0058c: s_and_b32 s72, s6, 64
    G1250_S_ADD_NC_U64 82, 4, 16                                               ; 00590: s_add_nc_u64 s[82:83], s[4:5], s[16:17]
    G1250_V_OR3_B32 154, R_VSRC(148), 72, R_VSRC(150)                          ; 00594: v_or3_b32 v154, v148, s72, v150
    G1250_S_WAIT_ALU 0x2f9f                                                    ; 0059c: s_wait_alu depctr_va_vdst(2)
    G1250_GLOBAL_LOAD_ASYNC_TO_LDS_B64 4, 10, 14                               ; 005a0: global_load_async_to_lds_b64 v4, v10, s[14:15]
    G1250_S_WAIT_XCNT 0x0                                                      ; plasm: xcnt WAR fix
    G1250_S_WAIT_ALU 0xff83                                                    ; 005ac: s_wait_alu depctr_vm_vsrc(0)
    G1250_V_LSHRREV_B32_E32 4, R_IMM(4), 154                                   ; 005b0: v_lshrrev_b32_e32 v4, 4, v154
    G1250_S_ADD_NC_U64 54, 12, 62                                              ; 005b4: s_add_nc_u64 s[54:55], s[12:13], s[62:63]
    G1250_S_DELAY_ALU 0x1                                                      ; 005b8: s_delay_alu instid0(VALU_DEP_1)
    G1250_V_AND_B32_E32 155, R_IMM(48), 4                                      ; 005bc: v_and_b32_e32 v155, 48, v4
    G1250_S_ADD_CO_I32 53, 78, S_LIT32, 0x8000                                 ; 005c0: s_add_co_i32 s53, s78, 0x8000
    G1250_S_AND_B32 59, 73, S_LIT32, 0xc1ffffff                                ; 005c8: s_and_b32 s59, s73, 0xc1ffffff
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 005d0: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS 52, 24                                            ; 005d4: tensor_load_to_lds s[52:55], s[24:31]
    G1250_S_MOV_B64 4, 56                                                      ; 005e0: s_mov_b64 s[4:5], s[56:57]
    G1250_S_MOV_B64 6, 58                                                      ; 005e4: s_mov_b64 s[6:7], s[58:59]
    G1250_S_MOV_B64 58, 68                                                     ; 005e8: s_mov_b64 s[58:59], s[68:69]
    G1250_S_ADD_CO_I32 53, 80, S_LIT32, 0x1ee70                                ; 005ec: s_add_co_i32 s53, s80, 0x1ee70
    G1250_S_ADD_NC_U64 54, 82, 66                                              ; 005f4: s_add_nc_u64 s[54:55], s[82:83], s[66:67]
    G1250_S_ADD_CO_I32 5, 79, S_LIT32, 0x1a200                                 ; 005f8: s_add_co_i32 s5, s79, 0x1a200
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 00600: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS_D4 4, 44, 0, 20                                   ; 00604: tensor_load_to_lds s[4:7], s[44:51], s[0:3], s[20:23]
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 00610: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS 52, 36                                            ; 00614: tensor_load_to_lds s[52:55], s[36:43]
    G1250_GLOBAL_LOAD_ASYNC_TO_LDS_B64 5, 2, S_NULL                            ; 00620: global_load_async_to_lds_b64 v5, v[2:3], off
    G1250_S_WAIT_XCNT 0x0                                                      ; plasm: xcnt WAR fix
L_0062c:
    G1250_S_ADD_NC_U64 0, 18, 64                                               ; 0062c: s_add_nc_u64 s[0:1], s[18:19], s[64:65]
    G1250_S_MUL_HI_U32 2, 77, S_LIT32, 0xaaaaaaab                              ; 00630: s_mul_hi_u32 s2, s77, 0xaaaaaaab
    G1250_S_ADD_NC_U64 54, 0, 62                                               ; 00638: s_add_nc_u64 s[54:55], s[0:1], s[62:63]
    G1250_S_LSHR_B32 0, 2, R_IMM(1)                                            ; 0063c: s_lshr_b32 s0, s2, 1
    G1250_S_ADD_NC_U64 20, 70, 16                                              ; 00640: s_add_nc_u64 s[20:21], s[70:71], s[16:17]
    G1250_S_MUL_I32 0, 0, R_IMM(3)                                             ; 00644: s_mul_i32 s0, s0, 3
    G1250_S_AND_B32 59, 69, S_LIT32, 0xc1ffffff                                ; 00648: s_and_b32 s59, s69, 0xc1ffffff
    G1250_S_SUB_CO_I32 22, 77, 0                                               ; 00650: s_sub_co_i32 s22, s77, s0
    G1250_S_MOV_B64 0, 56                                                      ; 00654: s_mov_b64 s[0:1], s[56:57]
    G1250_S_MOV_B64 2, 58                                                      ; 00658: s_mov_b64 s[2:3], s[58:59]
    G1250_S_LSHL_B32 4, 22, R_IMM(15)                                          ; 0065c: s_lshl_b32 s4, s22, 15
    G1250_S_LSHL_B32 23, 22, R_IMM(13)                                         ; 00660: s_lshl_b32 s23, s22, 13
    G1250_S_ADD_CO_I32 53, 78, 4                                               ; 00664: s_add_co_i32 s53, s78, s4
    G1250_S_LSHL_B32 59, 22, R_IMM(9)                                          ; 00668: s_lshl_b32 s59, s22, 9
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 0066c: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS 52, 24                                            ; 00670: tensor_load_to_lds s[52:55], s[24:31]
    G1250_V_READFIRSTLANE_B32 4, R_VSRC(66)                                    ; 0067c: v_readfirstlane_b32 s4, v66
    G1250_V_READFIRSTLANE_B32 5, R_VSRC(1)                                     ; 00680: v_readfirstlane_b32 s5, v1
    G1250_V_READFIRSTLANE_B32 6, R_VSRC(68)                                    ; 00684: v_readfirstlane_b32 s6, v68
    G1250_V_READFIRSTLANE_B32 7, R_VSRC(67)                                    ; 00688: v_readfirstlane_b32 s7, v67
    G1250_V_READFIRSTLANE_B32 12, R_VSRC(70)                                   ; 0068c: v_readfirstlane_b32 s12, v70
    G1250_V_READFIRSTLANE_B32 13, R_VSRC(69)                                   ; 00690: v_readfirstlane_b32 s13, v69
    G1250_V_READFIRSTLANE_B32 14, R_VSRC(72)                                   ; 00694: v_readfirstlane_b32 s14, v72
    G1250_V_READFIRSTLANE_B32 15, R_VSRC(71)                                   ; 00698: v_readfirstlane_b32 s15, v71
    G1250_S_WAIT_ALU 0xff83                                                    ; 0069c: s_wait_alu depctr_vm_vsrc(0)
    G1250_V_LSHL_ADD_U32 2, 22, R_IMM(8), R_VSRC(147)                          ; 006a0: v_lshl_add_u32 v2, s22, 8, v147
    G1250_S_DELAY_ALU 0x1                                                      ; 006a8: s_delay_alu instid0(VALU_DEP_1)
    G1250_V_CNDMASK_B32_E32 2, S_LIT32, 2, 0x7fffffff                          ; 006ac: v_cndmask_b32_e32 v2, 0x7fffffff, v2, vcc_lo
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 006b4: s_barrier_signal -1
    G1250_S_ADD_CO_I32 23, 23, S_LIT32, 0x18000                                ; 006b8: s_add_co_i32 s23, s23, 0x18000
    G1250_S_LSHL_B32 53, 22, R_IMM(11)                                         ; 006c0: s_lshl_b32 s53, s22, 11
    G1250_S_ADD_CO_I32 23, 23, 59                                              ; 006c4: s_add_co_i32 s23, s23, s59
    G1250_S_LSHL_B32 22, 22, R_IMM(7)                                          ; 006c8: s_lshl_b32 s22, s22, 7
    G1250_S_ADD_CO_I32 53, 53, S_LIT32, 0x1e5f0                                ; 006cc: s_add_co_i32 s53, s53, 0x1e5f0
    G1250_S_ADD_NC_U64 54, 20, 66                                              ; 006d4: s_add_nc_u64 s[54:55], s[20:21], s[66:67]
    G1250_S_ADD_CO_I32 20, 53, 22                                              ; 006d8: s_add_co_i32 s20, s53, s22
    G1250_S_MUL_HI_U32 21, 76, S_LIT32, 0xaaaaaaab                             ; 006dc: s_mul_hi_u32 s21, s76, 0xaaaaaaab
    G1250_S_ADD_CO_I32 53, 20, 80                                              ; 006e4: s_add_co_i32 s53, s20, s80
    G1250_S_LSHR_B32 20, 21, R_IMM(1)                                          ; 006e8: s_lshr_b32 s20, s21, 1
    G1250_S_ADD_NC_U64 18, 18, S_LIT32, 0x800                                  ; 006ec: s_add_nc_u64 s[18:19], s[18:19], 0x800
    G1250_S_MUL_I32 20, 20, R_IMM(3)                                           ; 006f4: s_mul_i32 s20, s20, 3
    G1250_S_ADD_NC_U64 70, 70, S_LIT32, 0x100                                  ; 006f8: s_add_nc_u64 s[70:71], s[70:71], 0x100
    G1250_S_SUB_CO_I32 20, 76, 20                                              ; 00700: s_sub_co_i32 s20, s76, s20
    G1250_S_MOV_B32 59, 69                                                     ; 00704: s_mov_b32 s59, s69
    G1250_S_LSHL_B32 21, 20, R_IMM(13)                                         ; 00708: s_lshl_b32 s21, s20, 13
    G1250_S_LSHL_B32 22, 20, R_IMM(9)                                          ; 0070c: s_lshl_b32 s22, s20, 9
    G1250_S_ADD_CO_I32 21, 21, S_LIT32, 0x18000                                ; 00710: s_add_co_i32 s21, s21, 0x18000
    G1250_S_LSHL_B32 68, 20, R_IMM(11)                                         ; 00718: s_lshl_b32 s68, s20, 11
    G1250_S_LSHL_B32 73, 20, R_IMM(7)                                          ; 0071c: s_lshl_b32 s73, s20, 7
    G1250_S_ADD_CO_I32 81, 68, S_LIT32, 0x1e5f0                                ; 00720: s_add_co_i32 s81, s68, 0x1e5f0
    G1250_S_ADD_NC_U64 68, 58, S_LIT32, 0x100                                  ; 00728: s_add_nc_u64 s[68:69], s[58:59], 0x100
    G1250_V_LSHL_ADD_U32 3, 20, R_IMM(15), R_VSRC(153)                         ; 00730: v_lshl_add_u32 v3, s20, 15, v153
    G1250_V_LSHL_ADD_U32 4, 20, R_IMM(8), R_VSRC(147)                          ; 00738: v_lshl_add_u32 v4, s20, 8, v147
    G1250_V_ADD3_U32 5, 21, 22, R_VSRC(73)                                     ; 00740: v_add3_u32 v5, s21, s22, v73
    G1250_S_DELAY_ALU 0x1                                                      ; 00748: s_delay_alu instid0(VALU_DEP_1)
    G1250_V_ADD3_U32 14, R_VSRC(5), R_VSRC(151), R_VSRC(152)                   ; 0074c: v_add3_u32 v14, v5, v151, v152
    G1250_S_ADD_CO_I32 81, 81, 73                                              ; 00754: s_add_co_i32 s81, s81, s73
    G1250_S_BARRIER_WAIT 0xffff                                                ; 00758: s_barrier_wait 0xffff
    G1250_S_ADD_CO_I32 77, 77, R_IMM(1)                                        ; 0075c: s_add_co_i32 s77, s77, 1
    G1250_S_ADD_CO_I32 76, 76, R_IMM(1)                                        ; 00760: s_add_co_i32 s76, s76, 1
    G1250_S_MOV_B64 58, 68                                                     ; 00764: s_mov_b64 s[58:59], s[68:69]
    G1250_V_ADD3_U32 5, 81, R_VSRC(154), R_VSRC(155)                           ; 00768: v_add3_u32 v5, s81, v154, v155
    G1250_S_DELAY_ALU 0x1                                                      ; 00770: s_delay_alu instid0(VALU_DEP_1)
    G1250_V_ADD_NC_U32_E32 6, S_LIT32, 5, 0x400                                ; 00774: v_add_nc_u32_e32 v6, 0x400, v5
    G1250_S_ADD_CO_I32 1, 23, 79                                               ; 0077c: s_add_co_i32 s1, s23, s79
    G1250_S_CMP_LG_U32 76, R_IMM(30)                                           ; 00780: s_cmp_lg_u32 s76, 30
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 00784: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS_D4 0, 44, 4, 12                                   ; 00788: tensor_load_to_lds s[0:3], s[44:51], s[4:7], s[12:15]
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 00794: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS 52, 36                                            ; 00798: tensor_load_to_lds s[52:55], s[36:43]
    G1250_S_WAIT_ALU 0x6f9f                                                    ; 007a4: s_wait_alu depctr_va_vdst(6)
    G1250_GLOBAL_LOAD_ASYNC_TO_LDS_B64 2, 74, S_NULL                           ; 007a8: global_load_async_to_lds_b64 v2, v[74:75], off
    G1250_S_WAIT_XCNT 0x0                                                      ; plasm: xcnt WAR fix
    G1250_S_WAIT_ALU 0xff83                                                    ; 007b4: s_wait_alu depctr_vm_vsrc(0)
    G1250_V_ADD_NC_U64_E32 74, R_IMM(8), 74                                    ; 007b8: v_add_nc_u64_e32 v[74:75], 8, v[74:75]
    G1250_S_WAIT_TENSORCNT 0x8                                                 ; 007bc: s_wait_tensorcnt 0x8
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 007c0: s_barrier_signal -1
    G1250_S_BARRIER_WAIT 0xffff                                                ; 007c4: s_barrier_wait 0xffff
    G1250_S_WAIT_ALU 0x6f9f                                                    ; 007c8: s_wait_alu depctr_va_vdst(6)
    G1250_DS_LOAD_B128 156, 3                                                  ; 007cc: ds_load_b128 v[156:159], v3
    G1250_DS_LOAD_B128 160, 3, 512                                             ; 007d4: ds_load_b128 v[160:163], v3 offset:512
    G1250_DS_LOAD_B128 164, 3, 1024                                            ; 007dc: ds_load_b128 v[164:167], v3 offset:1024
    G1250_DS_LOAD_B128 168, 3, 1536                                            ; 007e4: ds_load_b128 v[168:171], v3 offset:1536
    G1250_DS_LOAD_B128 172, 3, 8192                                            ; 007ec: ds_load_b128 v[172:175], v3 offset:8192
    G1250_DS_LOAD_B128 176, 3, 8704                                            ; 007f4: ds_load_b128 v[176:179], v3 offset:8704
    G1250_DS_LOAD_B128 180, 3, 9216                                            ; 007fc: ds_load_b128 v[180:183], v3 offset:9216
    G1250_DS_LOAD_B128 184, 3, 9728                                            ; 00804: ds_load_b128 v[184:187], v3 offset:9728
    G1250_DS_LOAD_B128 188, 3, 16384                                           ; 0080c: ds_load_b128 v[188:191], v3 offset:16384
    G1250_DS_LOAD_B128 192, 3, 16896                                           ; 00814: ds_load_b128 v[192:195], v3 offset:16896
    G1250_DS_LOAD_B128 196, 3, 17408                                           ; 0081c: ds_load_b128 v[196:199], v3 offset:17408
    G1250_DS_LOAD_B128 200, 3, 17920                                           ; 00824: ds_load_b128 v[200:203], v3 offset:17920
    G1250_DS_LOAD_B128 204, 3, 24576                                           ; 0082c: ds_load_b128 v[204:207], v3 offset:24576
    G1250_DS_LOAD_B128 208, 3, 25088                                           ; 00834: ds_load_b128 v[208:211], v3 offset:25088
    G1250_DS_LOAD_B128 212, 3, 25600                                           ; 0083c: ds_load_b128 v[212:215], v3 offset:25600
    G1250_DS_LOAD_B128 216, 3, 26112                                           ; 00844: ds_load_b128 v[216:219], v3 offset:26112
    G1250_S_WAIT_TENSORCNT 0x6                                                 ; 0084c: s_wait_tensorcnt 0x6
    G1250_S_WAIT_ASYNCCNT 0x0                                                  ; 00850: s_wait_asynccnt 0x0
    G1250_S_WAIT_DSCNT 0x0                                                     ; 00854: s_wait_dscnt 0x0
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 00858: s_barrier_signal -1
    G1250_S_BARRIER_WAIT 0xffff                                                ; 0085c: s_barrier_wait 0xffff
    G1250_S_WAIT_ALU 0x3f9f                                                    ; 00860: s_wait_alu depctr_va_vdst(3)
    G1250_DS_LOAD_B128 34, 14                                                  ; 00864: ds_load_b128 v[34:37], v14
    G1250_DS_LOAD_B128 38, 14, 32                                              ; 0086c: ds_load_b128 v[38:41], v14 offset:32
    G1250_DS_LOAD_B128 42, 14, 64                                              ; 00874: ds_load_b128 v[42:45], v14 offset:64
    G1250_DS_LOAD_B128 46, 14, 96                                              ; 0087c: ds_load_b128 v[46:49], v14 offset:96
    G1250_S_WAIT_ALU 0x2f9f                                                    ; 00884: s_wait_alu depctr_va_vdst(2)
    G1250_DS_LOAD_2ADDR_B32 144, 5, 0, 32                                      ; 00888: ds_load_2addr_b32 v[144:145], v5 offset1:32
    G1250_DS_LOAD_B64 76, 4                                                    ; 00890: ds_load_b64 v[76:77], v4
    G1250_S_WAIT_ALU 0x1f9f                                                    ; 00898: s_wait_alu depctr_va_vdst(1)
    G1250_DS_LOAD_2ADDR_B32 78, 6, 16, 48                                      ; 0089c: ds_load_2addr_b32 v[78:79], v6 offset0:16 offset1:48
    G1250_DS_LOAD_B128 50, 14, 4352                                            ; 008a4: ds_load_b128 v[50:53], v14 offset:4352
    G1250_DS_LOAD_B128 54, 14, 4384                                            ; 008ac: ds_load_b128 v[54:57], v14 offset:4384
    G1250_DS_LOAD_B128 58, 14, 4416                                            ; 008b4: ds_load_b128 v[58:61], v14 offset:4416
    G1250_DS_LOAD_B128 62, 14, 4448                                            ; 008bc: ds_load_b128 v[62:65], v14 offset:4448
    G1250_DS_LOAD_B128 18, 14, 128                                             ; 008c4: ds_load_b128 v[18:21], v14 offset:128
    G1250_DS_LOAD_B128 22, 14, 160                                             ; 008cc: ds_load_b128 v[22:25], v14 offset:160
    G1250_DS_LOAD_B128 26, 14, 192                                             ; 008d4: ds_load_b128 v[26:29], v14 offset:192
    G1250_DS_LOAD_B128 30, 14, 224                                             ; 008dc: ds_load_b128 v[30:33], v14 offset:224
    G1250_S_WAIT_ALU 0xff9b                                                    ; 008e4: s_wait_alu depctr_vm_vsrc(6)
    G1250_DS_LOAD_B128 2, 14, 4480                                             ; 008e8: ds_load_b128 v[2:5], v14 offset:4480
    G1250_DS_LOAD_B128 6, 14, 4512                                             ; 008f0: ds_load_b128 v[6:9], v14 offset:4512
    G1250_DS_LOAD_B128 10, 14, 4544                                            ; 008f8: ds_load_b128 v[10:13], v14 offset:4544
    G1250_S_WAIT_ALU 0xff83                                                    ; 00900: s_wait_alu depctr_vm_vsrc(0)
    G1250_DS_LOAD_B128 14, 14, 4576                                            ; 00904: ds_load_b128 v[14:17], v14 offset:4576
    G1250_S_WAIT_DSCNT 0xd                                                     ; 0090c: s_wait_dscnt 0xd
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 88, R_VSRC(156), R_VSRC(34), R_VSRC(88), R_VSRC(144), R_VSRC(76), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00910: v_wmma_scale_f32_16x16x128_f8f6f4 v[88:95], v[156:163], v[34:49], v[88:95], v144, v76 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 128, R_VSRC(172), R_VSRC(34), R_VSRC(128), R_VSRC(144), R_VSRC(76), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00920: v_wmma_scale_f32_16x16x128_f8f6f4 v[128:135], v[172:179], v[34:49], v[128:135], v144, v76 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_DSCNT 0xc                                                     ; 00930: s_wait_dscnt 0xc
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 120, R_VSRC(188), R_VSRC(34), R_VSRC(120), R_VSRC(78), R_VSRC(76), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00934: v_wmma_scale_f32_16x16x128_f8f6f4 v[120:127], v[188:195], v[34:49], v[120:127], v78, v76 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 136, R_VSRC(204), R_VSRC(34), R_VSRC(136), R_VSRC(78), R_VSRC(76), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00944: v_wmma_scale_f32_16x16x128_f8f6f4 v[136:143], v[204:211], v[34:49], v[136:143], v78, v76 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_DSCNT 0x8                                                     ; 00954: s_wait_dscnt 0x8
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 80, R_VSRC(156), R_VSRC(50), R_VSRC(80), R_VSRC(144), R_VSRC(76), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 00958: v_wmma_scale_f32_16x16x128_f8f6f4 v[80:87], v[156:163], v[50:65], v[80:87], v144, v76 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 96, R_VSRC(172), R_VSRC(50), R_VSRC(96), R_VSRC(144), R_VSRC(76), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 00968: v_wmma_scale_f32_16x16x128_f8f6f4 v[96:103], v[172:179], v[50:65], v[96:103], v144, v76 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 104, R_VSRC(188), R_VSRC(50), R_VSRC(104), R_VSRC(78), R_VSRC(76), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 00978: v_wmma_scale_f32_16x16x128_f8f6f4 v[104:111], v[188:195], v[50:65], v[104:111], v78, v76 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 112, R_VSRC(204), R_VSRC(50), R_VSRC(112), R_VSRC(78), R_VSRC(76), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 00988: v_wmma_scale_f32_16x16x128_f8f6f4 v[112:119], v[204:211], v[50:65], v[112:119], v78, v76 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_DSCNT 0x4                                                     ; 00998: s_wait_dscnt 0x4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 88, R_VSRC(164), R_VSRC(18), R_VSRC(88), R_VSRC(145), R_VSRC(77), WMMA_A_FMT(MATRIX_FMT_FP4) ; 0099c: v_wmma_scale_f32_16x16x128_f8f6f4 v[88:95], v[164:171], v[18:33], v[88:95], v145, v77 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 128, R_VSRC(180), R_VSRC(18), R_VSRC(128), R_VSRC(145), R_VSRC(77), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 009ac: v_wmma_scale_f32_16x16x128_f8f6f4 v[128:135], v[180:187], v[18:33], v[128:135], v145, v77 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 120, R_VSRC(196), R_VSRC(18), R_VSRC(120), R_VSRC(79), R_VSRC(77), WMMA_A_FMT(MATRIX_FMT_FP4) ; 009bc: v_wmma_scale_f32_16x16x128_f8f6f4 v[120:127], v[196:203], v[18:33], v[120:127], v79, v77 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 136, R_VSRC(212), R_VSRC(18), R_VSRC(136), R_VSRC(79), R_VSRC(77), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 009cc: v_wmma_scale_f32_16x16x128_f8f6f4 v[136:143], v[212:219], v[18:33], v[136:143], v79, v77 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_DSCNT 0x0                                                     ; 009dc: s_wait_dscnt 0x0
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 80, R_VSRC(164), R_VSRC(2), R_VSRC(80), R_VSRC(145), R_VSRC(77), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 009e0: v_wmma_scale_f32_16x16x128_f8f6f4 v[80:87], v[164:171], v[2:17], v[80:87], v145, v77 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 96, R_VSRC(180), R_VSRC(2), R_VSRC(96), R_VSRC(145), R_VSRC(77), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 009f0: v_wmma_scale_f32_16x16x128_f8f6f4 v[96:103], v[180:187], v[2:17], v[96:103], v145, v77 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 104, R_VSRC(196), R_VSRC(2), R_VSRC(104), R_VSRC(79), R_VSRC(77), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 00a00: v_wmma_scale_f32_16x16x128_f8f6f4 v[104:111], v[196:203], v[2:17], v[104:111], v79, v77 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 112, R_VSRC(212), R_VSRC(2), R_VSRC(112), R_VSRC(79), R_VSRC(77), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 00a10: v_wmma_scale_f32_16x16x128_f8f6f4 v[112:119], v[212:219], v[2:17], v[112:119], v79, v77 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_S_CBRANCH_SCC1 L_0062c                                               ; 00a20: s_cbranch_scc1 65282
    G1250_S_WAIT_TENSORCNT 0x5                                                 ; 00a24: s_wait_tensorcnt 0x5
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 00a28: s_barrier_signal -1
    G1250_V_AND_B32_E32 0, R_IMM(15), 0                                        ; 00a2c: v_and_b32_e32 v0, 15, v0
    G1250_V_OR3_B32 1, 72, R_VSRC(150), R_VSRC(148)                            ; 00a30: v_or3_b32 v1, s72, v150, v148
    G1250_V_NOP                                                                ; 00a38: v_nop
    G1250_V_NOP                                                                ; 00a3c: v_nop
    G1250_V_DUAL3 VOPD3_LSHLREV_B32, 2, R_IMM(4), 149, 0, VOPD3_LSHRREV_B32, 3, R_IMM(1), 149, 0 ; 00a40: v_dual_lshlrev_b32 v2, 4, v149 :: v_dual_lshrrev_b32 v3, 1, v149
    G1250_V_AND_OR_B32 4, 75, R_IMM(1), R_VSRC(73)                             ; 00a4c: v_and_or_b32 v4, s75, 1, v73
    G1250_V_LSHL_OR_B32 5, R_VSRC(0), R_IMM(8), R_VSRC(73)                     ; 00a54: v_lshl_or_b32 v5, v0, 8, v73
    G1250_V_DUAL3 VOPD3_LSHLREV_B32, 6, R_IMM(4), 0, 0, VOPD3_LSHRREV_B32, 7, R_IMM(4), 1, 0 ; 00a5c: v_dual_lshlrev_b32 v6, 4, v0 :: v_dual_lshrrev_b32 v7, 4, v1
    G1250_S_DELAY_ALU 0x1a4                                                    ; 00a68: s_delay_alu instid0(VALU_DEP_4) | instskip(SKIP_1) | instid1(VALU_DEP_3)
    G1250_V_AND_B32_E32 2, S_LIT32, 2, 0x2f0                                   ; 00a6c: v_and_b32_e32 v2, 0x2f0, v2
    G1250_V_DUAL3 VOPD3_LSHLREV_B32, 8, R_IMM(12), 0, 0, VOPD3_BITOP2_B32, 3, R_IMM(56), 3, 64 ; 00a74: v_dual_lshlrev_b32 v8, 12, v0 :: v_dual_bitop2_b32 v3, 56, v3 bitop3:0x40
    G1250_V_ADD3_U32 5, R_VSRC(5), R_VSRC(6), R_IMM(0)                         ; 00a80: v_add3_u32 v5, v5, v6, 0
    G1250_S_DELAY_ALU 0x224                                                    ; 00a88: s_delay_alu instid0(VALU_DEP_4) | instskip(SKIP_1) | instid1(VALU_DEP_4)
    G1250_V_DUAL3 VOPD3_ADD_NC_U32, 6, R_IMM(0), 6, 0, VOPD3_BITOP2_B32, 7, R_IMM(48), 7, 64 ; 00a8c: v_dual_add_nc_u32 v6, 0, v6 :: v_dual_bitop2_b32 v7, 48, v7 bitop3:0x40
    G1250_V_OR_B32_E32 9, R_IMM(16), 0                                         ; 00a98: v_or_b32_e32 v9, 16, v0
    G1250_V_OR_B32_E32 152, R_VSRC(3), 8                                       ; 00a9c: v_or_b32_e32 v152, v3, v8
    G1250_S_DELAY_ALU 0x214                                                    ; 00aa0: s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
    G1250_V_ADD_NC_U32_E32 12, S_LIT32, 5, 0x18000                             ; 00aa4: v_add_nc_u32_e32 v12, 0x18000, v5
    G1250_V_ADD3_U32 1, R_VSRC(7), R_VSRC(1), R_IMM(0)                         ; 00aac: v_add3_u32 v1, v7, v1, 0
    G1250_V_ADD_NC_U32_E32 226, S_LIT32, 5, 0x1a200                            ; 00ab4: v_add_nc_u32_e32 v226, 0x1a200, v5
    G1250_V_LSHLREV_B32_E32 0, R_IMM(7), 0                                     ; 00abc: v_lshlrev_b32_e32 v0, 7, v0
    G1250_V_CMP_EQ_U32_E32 R_IMM(0), 4                                         ; 00ac0: v_cmp_eq_u32_e32 vcc_lo, 0, v4
    G1250_V_OR_B32_E32 4, R_IMM(64), 3                                         ; 00ac4: v_or_b32_e32 v4, 64, v3
    G1250_V_ADD_NC_U32_E32 5, S_LIT32, 1, 0x1e5f0                              ; 00ac8: v_add_nc_u32_e32 v5, 0x1e5f0, v1
    G1250_V_ADD_NC_U32_E32 227, S_LIT32, 1, 0x1ee70                            ; 00ad0: v_add_nc_u32_e32 v227, 0x1ee70, v1
    G1250_V_OR_B32_E32 1, S_LIT32, 3, 0x80                                     ; 00ad8: v_or_b32_e32 v1, 0x80, v3
    G1250_V_OR_B32_E32 7, S_LIT32, 3, 0xc0                                     ; 00ae0: v_or_b32_e32 v7, 0xc0, v3
    G1250_V_LSHLREV_B32_E32 10, R_IMM(12), 9                                   ; 00ae8: v_lshlrev_b32_e32 v10, 12, v9
    G1250_V_ADD_NC_U32_E32 11, S_LIT32, 5, 0x400                               ; 00aec: v_add_nc_u32_e32 v11, 0x400, v5
    G1250_V_ADD_NC_U32_E32 228, S_LIT32, 227, 0x400                            ; 00af4: v_add_nc_u32_e32 v228, 0x400, v227
    G1250_V_DUAL3 VOPD3_LSHLREV_B32, 9, R_IMM(7), 9, 0, VOPD3_BITOP2_B32, 229, R_VSRC(4), 8, 84 ; 00afc: v_dual_lshlrev_b32 v9, 7, v9 :: v_dual_bitop2_b32 v229, v4, v8 bitop3:0x54
    G1250_V_OR_B32_E32 230, R_VSRC(1), 8                                       ; 00b08: v_or_b32_e32 v230, v1, v8
    G1250_V_OR_B32_E32 231, R_VSRC(7), 8                                       ; 00b0c: v_or_b32_e32 v231, v7, v8
    G1250_V_OR_B32_E32 232, R_VSRC(3), 10                                      ; 00b10: v_or_b32_e32 v232, v3, v10
    G1250_V_OR_B32_E32 233, R_VSRC(4), 10                                      ; 00b14: v_or_b32_e32 v233, v4, v10
    G1250_V_OR_B32_E32 234, R_VSRC(1), 10                                      ; 00b18: v_or_b32_e32 v234, v1, v10
    G1250_V_OR_B32_E32 235, R_VSRC(7), 10                                      ; 00b1c: v_or_b32_e32 v235, v7, v10
    G1250_S_BARRIER_WAIT 0xffff                                                ; 00b20: s_barrier_wait 0xffff
    G1250_S_WAIT_ALU 0xef9f                                                    ; 00b24: s_wait_alu depctr_va_vdst(14)
    G1250_DS_LOAD_B128 32, 153                                                 ; 00b28: ds_load_b128 v[32:35], v153
    G1250_DS_LOAD_B128 36, 153, 512                                            ; 00b30: ds_load_b128 v[36:39], v153 offset:512
    G1250_DS_LOAD_B128 40, 153, 1024                                           ; 00b38: ds_load_b128 v[40:43], v153 offset:1024
    G1250_DS_LOAD_B128 44, 153, 1536                                           ; 00b40: ds_load_b128 v[44:47], v153 offset:1536
    G1250_DS_LOAD_B128 154, 153, 8192                                          ; 00b48: ds_load_b128 v[154:157], v153 offset:8192
    G1250_DS_LOAD_B128 158, 153, 8704                                          ; 00b50: ds_load_b128 v[158:161], v153 offset:8704
    G1250_DS_LOAD_B128 162, 153, 9216                                          ; 00b58: ds_load_b128 v[162:165], v153 offset:9216
    G1250_DS_LOAD_B128 166, 153, 9728                                          ; 00b60: ds_load_b128 v[166:169], v153 offset:9728
    G1250_DS_LOAD_B128 170, 153, 16384                                         ; 00b68: ds_load_b128 v[170:173], v153 offset:16384
    G1250_DS_LOAD_B128 174, 153, 16896                                         ; 00b70: ds_load_b128 v[174:177], v153 offset:16896
    G1250_DS_LOAD_B128 178, 153, 17408                                         ; 00b78: ds_load_b128 v[178:181], v153 offset:17408
    G1250_DS_LOAD_B128 182, 153, 17920                                         ; 00b80: ds_load_b128 v[182:185], v153 offset:17920
    G1250_DS_LOAD_B128 186, 153, 24576                                         ; 00b88: ds_load_b128 v[186:189], v153 offset:24576
    G1250_DS_LOAD_B128 190, 153, 25088                                         ; 00b90: ds_load_b128 v[190:193], v153 offset:25088
    G1250_DS_LOAD_B128 194, 153, 25600                                         ; 00b98: ds_load_b128 v[194:197], v153 offset:25600
    G1250_DS_LOAD_B128 198, 153, 26112                                         ; 00ba0: ds_load_b128 v[198:201], v153 offset:26112
    G1250_S_AND_B32 0, 74, R_IMM(64)                                           ; 00ba8: s_and_b32 s0, s74, 64
    G1250_S_MOV_B32 7, S_LIT32, 0x76543210                                     ; 00bac: s_mov_b32 s7, 0x76543210
    G1250_S_LSHL_B32 0, 0, R_IMM(2)                                            ; 00bb4: s_lshl_b32 s0, s0, 2
    G1250_S_BFE_U32 1, 74, S_LIT32, 0x10006                                    ; 00bb8: s_bfe_u32 s1, s74, 0x10006
    G1250_V_ADD3_U32 236, 0, R_IMM(0), R_VSRC(2)                               ; 00bc0: v_add3_u32 v236, s0, 0, v2
    G1250_V_ADD3_U32 237, R_VSRC(6), R_VSRC(148), 0                            ; 00bc8: v_add3_u32 v237, v6, v148, s0
    G1250_V_OR_B32_E32 1, 1, 0                                                 ; 00bd0: v_or_b32_e32 v1, s1, v0
    G1250_V_OR_B32_E32 2, 1, 9                                                 ; 00bd4: v_or_b32_e32 v2, s1, v9
    G1250_S_DELAY_ALU 0x1                                                      ; 00bd8: s_delay_alu instid0(VALU_DEP_1)
    G1250_V_DUAL VOPD_CNDMASK_B32, 238, S_LIT32, 1, VOPD_CNDMASK_B32, 239, S_LIT32, 2, 0x80000000 ; 00bdc: v_dual_cndmask_b32 v238, 0x80000000, v1 :: v_dual_cndmask_b32 v239, 0x80000000, v2
    G1250_S_OR_B32 0, 1, R_IMM(2)                                              ; 00be8: s_or_b32 s0, s1, 2
    G1250_S_OR_B32 2, 1, R_IMM(4)                                              ; 00bec: s_or_b32 s2, s1, 4
    G1250_V_OR_B32_E32 1, 0, 0                                                 ; 00bf0: v_or_b32_e32 v1, s0, v0
    G1250_V_OR_B32_E32 2, 2, 0                                                 ; 00bf4: v_or_b32_e32 v2, s2, v0
    G1250_V_OR_B32_E32 3, 0, 9                                                 ; 00bf8: v_or_b32_e32 v3, s0, v9
    G1250_V_OR_B32_E32 4, 2, 9                                                 ; 00bfc: v_or_b32_e32 v4, s2, v9
    G1250_S_DELAY_ALU 0x113                                                    ; 00c00: s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)
    G1250_V_DUAL VOPD_CNDMASK_B32, 240, S_LIT32, 1, VOPD_CNDMASK_B32, 241, S_LIT32, 2, 0x80000000 ; 00c04: v_dual_cndmask_b32 v240, 0x80000000, v1 :: v_dual_cndmask_b32 v241, 0x80000000, v2
    G1250_V_DUAL VOPD_CNDMASK_B32, 242, S_LIT32, 3, VOPD_CNDMASK_B32, 243, S_LIT32, 4, 0x80000000 ; 00c10: v_dual_cndmask_b32 v242, 0x80000000, v3 :: v_dual_cndmask_b32 v243, 0x80000000, v4
    G1250_S_OR_B32 1, 1, R_IMM(6)                                              ; 00c1c: s_or_b32 s1, s1, 6
    G1250_S_MOV_B32 15, R_IMM(0)                                               ; 00c20: s_mov_b32 s15, 0
    G1250_V_OR_B32_E32 0, 1, 0                                                 ; 00c24: v_or_b32_e32 v0, s1, v0
    G1250_V_OR_B32_E32 1, 1, 9                                                 ; 00c28: v_or_b32_e32 v1, s1, v9
    G1250_S_DELAY_ALU 0x1                                                      ; 00c2c: s_delay_alu instid0(VALU_DEP_1)
    G1250_V_DUAL VOPD_CNDMASK_B32, 244, S_LIT32, 0, VOPD_CNDMASK_B32, 245, S_LIT32, 1, 0x80000000 ; 00c30: v_dual_cndmask_b32 v244, 0x80000000, v0 :: v_dual_cndmask_b32 v245, 0x80000000, v1
    G1250_S_LSHL_B32 0, 33, R_IMM(8)                                           ; 00c3c: s_lshl_b32 s0, s33, 8
    G1250_S_LSHL_B64 2, 34, R_IMM(12)                                          ; 00c40: s_lshl_b64 s[2:3], s[34:35], 12
    G1250_S_WAIT_TENSORCNT 0x3                                                 ; 00c44: s_wait_tensorcnt 0x3
    G1250_S_WAIT_ASYNCCNT 0x0                                                  ; 00c48: s_wait_asynccnt 0x0
    G1250_S_WAIT_DSCNT 0x0                                                     ; 00c4c: s_wait_dscnt 0x0
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 00c50: s_barrier_signal -1
    G1250_S_MOV_B32 14, S_LIT32, 0xffffff                                      ; 00c54: s_mov_b32 s14, 0xffffff
    G1250_S_ASHR_I32 1, 0, R_IMM(31)                                           ; 00c5c: s_ashr_i32 s1, s0, 31
    G1250_S_ADD_NC_U64 2, 8, 2                                                 ; 00c60: s_add_nc_u64 s[2:3], s[8:9], s[2:3]
    G1250_S_LSHL_B64 4, 34, R_IMM(7)                                           ; 00c64: s_lshl_b64 s[4:5], s[34:35], 7
    G1250_S_ADD_NC_U64 12, 2, 0                                                ; 00c68: s_add_nc_u64 s[12:13], s[2:3], s[0:1]
    G1250_S_ADD_NC_U64 0, 10, 4                                                ; 00c6c: s_add_nc_u64 s[0:1], s[10:11], s[4:5]
    G1250_S_OR_B32 13, 13, S_LIT32, 0xfc000000                                 ; 00c70: s_or_b32 s13, s13, 0xfc000000
    G1250_S_ADD_NC_U64 8, 0, 60                                                ; 00c78: s_add_nc_u64 s[8:9], s[0:1], s[60:61]
    G1250_S_BARRIER_WAIT 0xffff                                                ; 00c7c: s_barrier_wait 0xffff
    G1250_DS_LOAD_B128 64, 12                                                  ; 00c80: ds_load_b128 v[64:67], v12
    G1250_DS_LOAD_B128 68, 12, 32                                              ; 00c88: ds_load_b128 v[68:71], v12 offset:32
    G1250_DS_LOAD_B128 72, 12, 64                                              ; 00c90: ds_load_b128 v[72:75], v12 offset:64
    G1250_DS_LOAD_B128 76, 12, 96                                              ; 00c98: ds_load_b128 v[76:79], v12 offset:96
    G1250_S_WAIT_ALU 0xef9f                                                    ; 00ca0: s_wait_alu depctr_va_vdst(14)
    G1250_DS_LOAD_2ADDR_B32 144, 5, 0, 32                                      ; 00ca4: ds_load_2addr_b32 v[144:145], v5 offset1:32
    G1250_S_WAIT_ALU 0xcf9f                                                    ; 00cac: s_wait_alu depctr_va_vdst(12)
    G1250_DS_LOAD_B64 148, 147                                                 ; 00cb0: ds_load_b64 v[148:149], v147
    G1250_DS_LOAD_2ADDR_B32 150, 11, 16, 48                                    ; 00cb8: ds_load_2addr_b32 v[150:151], v11 offset0:16 offset1:48
    G1250_DS_LOAD_B128 16, 12, 4352                                            ; 00cc0: ds_load_b128 v[16:19], v12 offset:4352
    G1250_DS_LOAD_B128 20, 12, 4384                                            ; 00cc8: ds_load_b128 v[20:23], v12 offset:4384
    G1250_DS_LOAD_B128 24, 12, 4416                                            ; 00cd0: ds_load_b128 v[24:27], v12 offset:4416
    G1250_DS_LOAD_B128 28, 12, 4448                                            ; 00cd8: ds_load_b128 v[28:31], v12 offset:4448
    G1250_DS_LOAD_B128 48, 12, 128                                             ; 00ce0: ds_load_b128 v[48:51], v12 offset:128
    G1250_DS_LOAD_B128 52, 12, 160                                             ; 00ce8: ds_load_b128 v[52:55], v12 offset:160
    G1250_DS_LOAD_B128 56, 12, 192                                             ; 00cf0: ds_load_b128 v[56:59], v12 offset:192
    G1250_DS_LOAD_B128 60, 12, 224                                             ; 00cf8: ds_load_b128 v[60:63], v12 offset:224
    G1250_S_WAIT_ALU 0xf9f                                                     ; 00d00: s_wait_alu depctr_va_vdst(0)
    G1250_DS_LOAD_B128 0, 12, 4480                                             ; 00d04: ds_load_b128 v[0:3], v12 offset:4480
    G1250_S_WAIT_ALU 0xff9b                                                    ; 00d0c: s_wait_alu depctr_vm_vsrc(6)
    G1250_DS_LOAD_B128 4, 12, 4512                                             ; 00d10: ds_load_b128 v[4:7], v12 offset:4512
    G1250_DS_LOAD_B128 8, 12, 4544                                             ; 00d18: ds_load_b128 v[8:11], v12 offset:4544
    G1250_S_WAIT_ALU 0xff83                                                    ; 00d20: s_wait_alu depctr_vm_vsrc(0)
    G1250_DS_LOAD_B128 12, 12, 4576                                            ; 00d24: ds_load_b128 v[12:15], v12 offset:4576
    G1250_S_WAIT_DSCNT 0xd                                                     ; 00d2c: s_wait_dscnt 0xd
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 88, R_VSRC(32), R_VSRC(64), R_VSRC(88), R_VSRC(144), R_VSRC(148), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00d30: v_wmma_scale_f32_16x16x128_f8f6f4 v[88:95], v[32:39], v[64:79], v[88:95], v144, v148 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 128, R_VSRC(154), R_VSRC(64), R_VSRC(128), R_VSRC(144), R_VSRC(148), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00d40: v_wmma_scale_f32_16x16x128_f8f6f4 v[128:135], v[154:161], v[64:79], v[128:135], v144, v148 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_TENSORCNT 0x2                                                 ; 00d50: s_wait_tensorcnt 0x2
    G1250_S_WAIT_DSCNT 0x0                                                     ; 00d54: s_wait_dscnt 0x0
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 00d58: s_barrier_signal -1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 120, R_VSRC(170), R_VSRC(64), R_VSRC(120), R_VSRC(150), R_VSRC(148), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00d5c: v_wmma_scale_f32_16x16x128_f8f6f4 v[120:127], v[170:177], v[64:79], v[120:127], v150, v148 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 136, R_VSRC(186), R_VSRC(64), R_VSRC(136), R_VSRC(150), R_VSRC(148), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00d6c: v_wmma_scale_f32_16x16x128_f8f6f4 v[136:143], v[186:193], v[64:79], v[136:143], v150, v148 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 80, R_VSRC(32), R_VSRC(16), R_VSRC(80), R_VSRC(144), R_VSRC(148), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 00d7c: v_wmma_scale_f32_16x16x128_f8f6f4 v[80:87], v[32:39], v[16:31], v[80:87], v144, v148 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 96, R_VSRC(154), R_VSRC(16), R_VSRC(96), R_VSRC(144), R_VSRC(148), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 00d8c: v_wmma_scale_f32_16x16x128_f8f6f4 v[96:103], v[154:161], v[16:31], v[96:103], v144, v148 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 104, R_VSRC(170), R_VSRC(16), R_VSRC(104), R_VSRC(150), R_VSRC(148), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 00d9c: v_wmma_scale_f32_16x16x128_f8f6f4 v[104:111], v[170:177], v[16:31], v[104:111], v150, v148 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_S_BARRIER_WAIT 0xffff                                                ; 00dac: s_barrier_wait 0xffff
    G1250_S_WAIT_ALU 0x6f9f                                                    ; 00db0: s_wait_alu depctr_va_vdst(6)
    G1250_DS_LOAD_B128 64, 153, 32768                                          ; 00db4: ds_load_b128 v[64:67], v153 offset:32768
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 112, R_VSRC(186), R_VSRC(16), R_VSRC(112), R_VSRC(150), R_VSRC(148), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 00dbc: v_wmma_scale_f32_16x16x128_f8f6f4 v[112:119], v[186:193], v[16:31], v[112:119], v150, v148 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_DS_LOAD_B128 68, 153, 33280                                          ; 00dcc: ds_load_b128 v[68:71], v153 offset:33280
    G1250_DS_LOAD_B128 72, 153, 33792                                          ; 00dd4: ds_load_b128 v[72:75], v153 offset:33792
    G1250_DS_LOAD_B128 76, 153, 34304                                          ; 00ddc: ds_load_b128 v[76:79], v153 offset:34304
    G1250_S_WAIT_ALU 0x4f9f                                                    ; 00de4: s_wait_alu depctr_va_vdst(4)
    G1250_DS_LOAD_B128 154, 153, 40960                                         ; 00de8: ds_load_b128 v[154:157], v153 offset:40960
    G1250_DS_LOAD_B128 158, 153, 41472                                         ; 00df0: ds_load_b128 v[158:161], v153 offset:41472
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 88, R_VSRC(40), R_VSRC(48), R_VSRC(88), R_VSRC(145), R_VSRC(149), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00df8: v_wmma_scale_f32_16x16x128_f8f6f4 v[88:95], v[40:47], v[48:63], v[88:95], v145, v149 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_S_WAIT_ALU 0x4f9f                                                    ; 00e08: s_wait_alu depctr_va_vdst(4)
    G1250_DS_LOAD_B128 170, 153, 41984                                         ; 00e0c: ds_load_b128 v[170:173], v153 offset:41984
    G1250_DS_LOAD_B128 174, 153, 42496                                         ; 00e14: ds_load_b128 v[174:177], v153 offset:42496
    G1250_S_WAIT_ALU 0x2f9f                                                    ; 00e1c: s_wait_alu depctr_va_vdst(2)
    G1250_DS_LOAD_B128 186, 153, 49152                                         ; 00e20: ds_load_b128 v[186:189], v153 offset:49152
    G1250_DS_LOAD_B128 190, 153, 49664                                         ; 00e28: ds_load_b128 v[190:193], v153 offset:49664
    G1250_DS_LOAD_B128 202, 153, 50176                                         ; 00e30: ds_load_b128 v[202:205], v153 offset:50176
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 128, R_VSRC(162), R_VSRC(48), R_VSRC(128), R_VSRC(145), R_VSRC(149), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00e38: v_wmma_scale_f32_16x16x128_f8f6f4 v[128:135], v[162:169], v[48:63], v[128:135], v145, v149 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_DS_LOAD_B128 206, 153, 50688                                         ; 00e48: ds_load_b128 v[206:209], v153 offset:50688
    G1250_DS_LOAD_B128 210, 153, 57344                                         ; 00e50: ds_load_b128 v[210:213], v153 offset:57344
    G1250_DS_LOAD_B128 214, 153, 57856                                         ; 00e58: ds_load_b128 v[214:217], v153 offset:57856
    G1250_DS_LOAD_B128 218, 153, 58368                                         ; 00e60: ds_load_b128 v[218:221], v153 offset:58368
    G1250_DS_LOAD_B128 222, 153, 58880                                         ; 00e68: ds_load_b128 v[222:225], v153 offset:58880
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 120, R_VSRC(178), R_VSRC(48), R_VSRC(120), R_VSRC(151), R_VSRC(149), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00e70: v_wmma_scale_f32_16x16x128_f8f6f4 v[120:127], v[178:185], v[48:63], v[120:127], v151, v149 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 136, R_VSRC(194), R_VSRC(48), R_VSRC(136), R_VSRC(151), R_VSRC(149), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00e80: v_wmma_scale_f32_16x16x128_f8f6f4 v[136:143], v[194:201], v[48:63], v[136:143], v151, v149 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 80, R_VSRC(40), R_VSRC(0), R_VSRC(80), R_VSRC(145), R_VSRC(149), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 00e90: v_wmma_scale_f32_16x16x128_f8f6f4 v[80:87], v[40:47], v[0:15], v[80:87], v145, v149 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 96, R_VSRC(162), R_VSRC(0), R_VSRC(96), R_VSRC(145), R_VSRC(149), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 00ea0: v_wmma_scale_f32_16x16x128_f8f6f4 v[96:103], v[162:169], v[0:15], v[96:103], v145, v149 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 104, R_VSRC(178), R_VSRC(0), R_VSRC(104), R_VSRC(151), R_VSRC(149), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 00eb0: v_wmma_scale_f32_16x16x128_f8f6f4 v[104:111], v[178:185], v[0:15], v[104:111], v151, v149 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 112, R_VSRC(194), R_VSRC(0), R_VSRC(112), R_VSRC(151), R_VSRC(149), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 00ec0: v_wmma_scale_f32_16x16x128_f8f6f4 v[112:119], v[194:201], v[0:15], v[112:119], v151, v149 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_TENSORCNT 0x0                                                 ; 00ed0: s_wait_tensorcnt 0x0
    G1250_S_WAIT_ASYNCCNT 0x0                                                  ; 00ed4: s_wait_asynccnt 0x0
    G1250_S_WAIT_DSCNT 0x0                                                     ; 00ed8: s_wait_dscnt 0x0
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 00edc: s_barrier_signal -1
    G1250_S_BARRIER_WAIT 0xffff                                                ; 00ee0: s_barrier_wait 0xffff
    G1250_S_WAIT_ALU 0x8f9f                                                    ; 00ee4: s_wait_alu depctr_va_vdst(8)
    G1250_DS_LOAD_B128 48, 226                                                 ; 00ee8: ds_load_b128 v[48:51], v226
    G1250_DS_LOAD_B128 52, 226, 32                                             ; 00ef0: ds_load_b128 v[52:55], v226 offset:32
    G1250_DS_LOAD_B128 56, 226, 64                                             ; 00ef8: ds_load_b128 v[56:59], v226 offset:64
    G1250_DS_LOAD_B128 60, 226, 96                                             ; 00f00: ds_load_b128 v[60:63], v226 offset:96
    G1250_S_WAIT_ALU 0x4f9f                                                    ; 00f08: s_wait_alu depctr_va_vdst(4)
    G1250_DS_LOAD_2ADDR_B32 144, 227, 0, 32                                    ; 00f0c: ds_load_2addr_b32 v[144:145], v227 offset1:32
    G1250_DS_LOAD_B64 146, 146                                                 ; 00f14: ds_load_b64 v[146:147], v146
    G1250_S_WAIT_ALU 0xf9f                                                     ; 00f1c: s_wait_alu depctr_va_vdst(0)
    G1250_DS_LOAD_2ADDR_B32 148, 228, 16, 48                                   ; 00f20: ds_load_2addr_b32 v[148:149], v228 offset0:16 offset1:48
    G1250_DS_LOAD_B128 32, 226, 4352                                           ; 00f28: ds_load_b128 v[32:35], v226 offset:4352
    G1250_DS_LOAD_B128 36, 226, 4384                                           ; 00f30: ds_load_b128 v[36:39], v226 offset:4384
    G1250_DS_LOAD_B128 40, 226, 4416                                           ; 00f38: ds_load_b128 v[40:43], v226 offset:4416
    G1250_DS_LOAD_B128 44, 226, 4448                                           ; 00f40: ds_load_b128 v[44:47], v226 offset:4448
    G1250_DS_LOAD_B128 0, 226, 128                                             ; 00f48: ds_load_b128 v[0:3], v226 offset:128
    G1250_DS_LOAD_B128 4, 226, 160                                             ; 00f50: ds_load_b128 v[4:7], v226 offset:160
    G1250_DS_LOAD_B128 8, 226, 192                                             ; 00f58: ds_load_b128 v[8:11], v226 offset:192
    G1250_S_WAIT_ALU 0xff9b                                                    ; 00f60: s_wait_alu depctr_vm_vsrc(6)
    G1250_DS_LOAD_B128 12, 226, 224                                            ; 00f64: ds_load_b128 v[12:15], v226 offset:224
    G1250_DS_LOAD_B128 16, 226, 4480                                           ; 00f6c: ds_load_b128 v[16:19], v226 offset:4480
    G1250_DS_LOAD_B128 20, 226, 4512                                           ; 00f74: ds_load_b128 v[20:23], v226 offset:4512
    G1250_DS_LOAD_B128 24, 226, 4544                                           ; 00f7c: ds_load_b128 v[24:27], v226 offset:4544
    G1250_DS_LOAD_B128 28, 226, 4576                                           ; 00f84: ds_load_b128 v[28:31], v226 offset:4576
    G1250_S_WAIT_DSCNT 0xd                                                     ; 00f8c: s_wait_dscnt 0xd
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 88, R_VSRC(64), R_VSRC(48), R_VSRC(88), R_VSRC(144), R_VSRC(146), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00f90: v_wmma_scale_f32_16x16x128_f8f6f4 v[88:95], v[64:71], v[48:63], v[88:95], v144, v146 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 128, R_VSRC(154), R_VSRC(48), R_VSRC(128), R_VSRC(144), R_VSRC(146), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00fa0: v_wmma_scale_f32_16x16x128_f8f6f4 v[128:135], v[154:161], v[48:63], v[128:135], v144, v146 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_DSCNT 0xc                                                     ; 00fb0: s_wait_dscnt 0xc
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 120, R_VSRC(186), R_VSRC(48), R_VSRC(120), R_VSRC(148), R_VSRC(146), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00fb4: v_wmma_scale_f32_16x16x128_f8f6f4 v[120:127], v[186:193], v[48:63], v[120:127], v148, v146 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 136, R_VSRC(210), R_VSRC(48), R_VSRC(136), R_VSRC(148), R_VSRC(146), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00fc4: v_wmma_scale_f32_16x16x128_f8f6f4 v[136:143], v[210:217], v[48:63], v[136:143], v148, v146 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_DSCNT 0x4                                                     ; 00fd4: s_wait_dscnt 0x4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 88, R_VSRC(72), R_VSRC(0), R_VSRC(88), R_VSRC(145), R_VSRC(147), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00fd8: v_wmma_scale_f32_16x16x128_f8f6f4 v[88:95], v[72:79], v[0:15], v[88:95], v145, v147 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 128, R_VSRC(170), R_VSRC(0), R_VSRC(128), R_VSRC(145), R_VSRC(147), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00fe8: v_wmma_scale_f32_16x16x128_f8f6f4 v[128:135], v[170:177], v[0:15], v[128:135], v145, v147 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_V_NOP                                                                ; 00ff8: v_nop
    G1250_V_NOP                                                                ; 00ffc: v_nop
    G1250_V_NOP                                                                ; 01000: v_nop
    G1250_S_DELAY_ALU 0x3a6                                                    ; 01004: s_delay_alu instid0(TRANS32_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_3)
    G1250_V_DUAL VOPD_MAX_NUM_F32, 48, R_VSRC(88), 88, VOPD_MAX_NUM_F32, 49, R_VSRC(89), 89 ; 01008: v_dual_max_num_f32 v48, v88, v88 :: v_dual_max_num_f32 v49, v89, v89
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 120, R_VSRC(202), R_VSRC(0), R_VSRC(120), R_VSRC(149), R_VSRC(147), WMMA_A_FMT(MATRIX_FMT_FP4) ; 01010: v_wmma_scale_f32_16x16x128_f8f6f4 v[120:127], v[202:209], v[0:15], v[120:127], v149, v147 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_DUAL VOPD_MAX_NUM_F32, 50, R_VSRC(90), 90, VOPD_MAX_NUM_F32, 51, R_VSRC(91), 91 ; 01020: v_dual_max_num_f32 v50, v90, v90 :: v_dual_max_num_f32 v51, v91, v91
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 136, R_VSRC(218), R_VSRC(0), R_VSRC(136), R_VSRC(149), R_VSRC(147), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 01028: v_wmma_scale_f32_16x16x128_f8f6f4 v[136:143], v[218:225], v[0:15], v[136:143], v149, v147 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_V_NOP                                                                ; 01038: v_nop
    G1250_V_NOP                                                                ; 0103c: v_nop
    G1250_V_NOP                                                                ; 01040: v_nop
    G1250_V_NOP                                                                ; 01044: v_nop
    G1250_V_DUAL VOPD_MAX_NUM_F32, 4, R_VSRC(92), 92, VOPD_MAX_NUM_F32, 5, R_VSRC(93), 93 ; 01048: v_dual_max_num_f32 v4, v92, v92 :: v_dual_max_num_f32 v5, v93, v93
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 80, R_VSRC(64), R_VSRC(32), R_VSRC(80), R_VSRC(144), R_VSRC(146), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 01050: v_wmma_scale_f32_16x16x128_f8f6f4 v[80:87], v[64:71], v[32:47], v[80:87], v144, v146 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_DUAL VOPD_MAX_NUM_F32, 6, R_VSRC(94), 94, VOPD_MAX_NUM_F32, 7, R_VSRC(95), 95 ; 01060: v_dual_max_num_f32 v6, v94, v94 :: v_dual_max_num_f32 v7, v95, v95
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 96, R_VSRC(154), R_VSRC(32), R_VSRC(96), R_VSRC(144), R_VSRC(146), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 01068: v_wmma_scale_f32_16x16x128_f8f6f4 v[96:103], v[154:161], v[32:47], v[96:103], v144, v146 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_DUAL VOPD_MAX_NUM_F32, 8, R_VSRC(128), 128, VOPD_MAX_NUM_F32, 9, R_VSRC(129), 129 ; 01078: v_dual_max_num_f32 v8, v128, v128 :: v_dual_max_num_f32 v9, v129, v129
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 104, R_VSRC(186), R_VSRC(32), R_VSRC(104), R_VSRC(148), R_VSRC(146), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 01080: v_wmma_scale_f32_16x16x128_f8f6f4 v[104:111], v[186:193], v[32:47], v[104:111], v148, v146 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_DUAL VOPD_MAX_NUM_F32, 10, R_VSRC(130), 130, VOPD_MAX_NUM_F32, 11, R_VSRC(131), 131 ; 01090: v_dual_max_num_f32 v10, v130, v130 :: v_dual_max_num_f32 v11, v131, v131
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 112, R_VSRC(210), R_VSRC(32), R_VSRC(112), R_VSRC(148), R_VSRC(146), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 01098: v_wmma_scale_f32_16x16x128_f8f6f4 v[112:119], v[210:217], v[32:47], v[112:119], v148, v146 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_DUAL VOPD_MAX_NUM_F32, 12, R_VSRC(132), 132, VOPD_MAX_NUM_F32, 13, R_VSRC(133), 133 ; 010a8: v_dual_max_num_f32 v12, v132, v132 :: v_dual_max_num_f32 v13, v133, v133
    G1250_S_WAIT_DSCNT 0x0                                                     ; 010b0: s_wait_dscnt 0x0
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 80, R_VSRC(72), R_VSRC(16), R_VSRC(80), R_VSRC(145), R_VSRC(147), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 010b4: v_wmma_scale_f32_16x16x128_f8f6f4 v[80:87], v[72:79], v[16:31], v[80:87], v145, v147 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_DUAL VOPD_MAX_NUM_F32, 14, R_VSRC(134), 134, VOPD_MAX_NUM_F32, 15, R_VSRC(135), 135 ; 010c4: v_dual_max_num_f32 v14, v134, v134 :: v_dual_max_num_f32 v15, v135, v135
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 96, R_VSRC(170), R_VSRC(16), R_VSRC(96), R_VSRC(145), R_VSRC(147), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 010cc: v_wmma_scale_f32_16x16x128_f8f6f4 v[96:103], v[170:177], v[16:31], v[96:103], v145, v147 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_DUAL VOPD_MAX_NUM_F32, 32, R_VSRC(120), 120, VOPD_MAX_NUM_F32, 33, R_VSRC(121), 121 ; 010dc: v_dual_max_num_f32 v32, v120, v120 :: v_dual_max_num_f32 v33, v121, v121
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 104, R_VSRC(202), R_VSRC(16), R_VSRC(104), R_VSRC(149), R_VSRC(147), WMMA_A_FMT(MATRIX_FMT_FP4), WS_B_SCALE_ROW1 ; 010e4: v_wmma_scale_f32_16x16x128_f8f6f4 v[104:111], v[202:209], v[16:31], v[104:111], v149, v147 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_DUAL VOPD_MAX_NUM_F32, 34, R_VSRC(122), 122, VOPD_MAX_NUM_F32, 35, R_VSRC(123), 123 ; 010f4: v_dual_max_num_f32 v34, v122, v122 :: v_dual_max_num_f32 v35, v123, v123
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 112, R_VSRC(218), R_VSRC(16), R_VSRC(112), R_VSRC(149), R_VSRC(147), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1|WS_B_SCALE_ROW1 ; 010fc: v_wmma_scale_f32_16x16x128_f8f6f4 v[112:119], v[218:225], v[16:31], v[112:119], v149, v147 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1 matrix_b_scale:MATRIX_SCALE_ROW1
    G1250_V_NOP                                                                ; 0110c: v_nop
    G1250_V_NOP                                                                ; 01110: v_nop
    G1250_V_NOP                                                                ; 01114: v_nop
    G1250_V_NOP                                                                ; 01118: v_nop
    G1250_V_DUAL VOPD_MAX_NUM_F32, 20, R_VSRC(124), 124, VOPD_MAX_NUM_F32, 21, R_VSRC(125), 125 ; 0111c: v_dual_max_num_f32 v20, v124, v124 :: v_dual_max_num_f32 v21, v125, v125
    G1250_V_DUAL VOPD_MAX_NUM_F32, 22, R_VSRC(126), 126, VOPD_MAX_NUM_F32, 23, R_VSRC(127), 127 ; 01124: v_dual_max_num_f32 v22, v126, v126 :: v_dual_max_num_f32 v23, v127, v127
    G1250_V_DUAL VOPD_MAX_NUM_F32, 24, R_VSRC(136), 136, VOPD_MAX_NUM_F32, 25, R_VSRC(137), 137 ; 0112c: v_dual_max_num_f32 v24, v136, v136 :: v_dual_max_num_f32 v25, v137, v137
    G1250_V_DUAL VOPD_MAX_NUM_F32, 26, R_VSRC(138), 138, VOPD_MAX_NUM_F32, 27, R_VSRC(139), 139 ; 01134: v_dual_max_num_f32 v26, v138, v138 :: v_dual_max_num_f32 v27, v139, v139
    G1250_V_DUAL VOPD_MAX_NUM_F32, 28, R_VSRC(140), 140, VOPD_MAX_NUM_F32, 29, R_VSRC(141), 141 ; 0113c: v_dual_max_num_f32 v28, v140, v140 :: v_dual_max_num_f32 v29, v141, v141
    G1250_V_DUAL VOPD_MAX_NUM_F32, 30, R_VSRC(142), 142, VOPD_MAX_NUM_F32, 31, R_VSRC(143), 143 ; 01144: v_dual_max_num_f32 v30, v142, v142 :: v_dual_max_num_f32 v31, v143, v143
    G1250_V_DUAL VOPD_MAX_NUM_F32, 0, R_IMM(0), 48, VOPD_MAX_NUM_F32, 1, R_IMM(0), 49 ; 0114c: v_dual_max_num_f32 v0, 0, v48 :: v_dual_max_num_f32 v1, 0, v49
    G1250_V_DUAL VOPD_MAX_NUM_F32, 2, R_IMM(0), 50, VOPD_MAX_NUM_F32, 3, R_IMM(0), 51 ; 01154: v_dual_max_num_f32 v2, 0, v50 :: v_dual_max_num_f32 v3, 0, v51
    G1250_V_DUAL VOPD_MAX_NUM_F32, 4, R_IMM(0), 4, VOPD_MAX_NUM_F32, 5, R_IMM(0), 5 ; 0115c: v_dual_max_num_f32 v4, 0, v4 :: v_dual_max_num_f32 v5, 0, v5
    G1250_V_DUAL VOPD_MAX_NUM_F32, 6, R_IMM(0), 6, VOPD_MAX_NUM_F32, 7, R_IMM(0), 7 ; 01164: v_dual_max_num_f32 v6, 0, v6 :: v_dual_max_num_f32 v7, 0, v7
    G1250_V_DUAL VOPD_MAX_NUM_F32, 8, R_IMM(0), 8, VOPD_MAX_NUM_F32, 9, R_IMM(0), 9 ; 0116c: v_dual_max_num_f32 v8, 0, v8 :: v_dual_max_num_f32 v9, 0, v9
    G1250_V_DUAL VOPD_MAX_NUM_F32, 10, R_IMM(0), 10, VOPD_MAX_NUM_F32, 11, R_IMM(0), 11 ; 01174: v_dual_max_num_f32 v10, 0, v10 :: v_dual_max_num_f32 v11, 0, v11
    G1250_V_DUAL VOPD_MAX_NUM_F32, 12, R_IMM(0), 12, VOPD_MAX_NUM_F32, 13, R_IMM(0), 13 ; 0117c: v_dual_max_num_f32 v12, 0, v12 :: v_dual_max_num_f32 v13, 0, v13
    G1250_V_DUAL VOPD_MAX_NUM_F32, 14, R_IMM(0), 14, VOPD_MAX_NUM_F32, 15, R_IMM(0), 15 ; 01184: v_dual_max_num_f32 v14, 0, v14 :: v_dual_max_num_f32 v15, 0, v15
    G1250_V_DUAL VOPD_MAX_NUM_F32, 16, R_IMM(0), 32, VOPD_MAX_NUM_F32, 17, R_IMM(0), 33 ; 0118c: v_dual_max_num_f32 v16, 0, v32 :: v_dual_max_num_f32 v17, 0, v33
    G1250_V_DUAL VOPD_MAX_NUM_F32, 18, R_IMM(0), 34, VOPD_MAX_NUM_F32, 19, R_IMM(0), 35 ; 01194: v_dual_max_num_f32 v18, 0, v34 :: v_dual_max_num_f32 v19, 0, v35
    G1250_V_DUAL VOPD_MAX_NUM_F32, 20, R_IMM(0), 20, VOPD_MAX_NUM_F32, 21, R_IMM(0), 21 ; 0119c: v_dual_max_num_f32 v20, 0, v20 :: v_dual_max_num_f32 v21, 0, v21
    G1250_V_DUAL VOPD_MAX_NUM_F32, 22, R_IMM(0), 22, VOPD_MAX_NUM_F32, 23, R_IMM(0), 23 ; 011a4: v_dual_max_num_f32 v22, 0, v22 :: v_dual_max_num_f32 v23, 0, v23
    G1250_V_DUAL VOPD_MAX_NUM_F32, 24, R_IMM(0), 24, VOPD_MAX_NUM_F32, 25, R_IMM(0), 25 ; 011ac: v_dual_max_num_f32 v24, 0, v24 :: v_dual_max_num_f32 v25, 0, v25
    G1250_V_DUAL VOPD_MAX_NUM_F32, 26, R_IMM(0), 26, VOPD_MAX_NUM_F32, 27, R_IMM(0), 27 ; 011b4: v_dual_max_num_f32 v26, 0, v26 :: v_dual_max_num_f32 v27, 0, v27
    G1250_V_DUAL VOPD_MAX_NUM_F32, 28, R_IMM(0), 28, VOPD_MAX_NUM_F32, 29, R_IMM(0), 29 ; 011bc: v_dual_max_num_f32 v28, 0, v28 :: v_dual_max_num_f32 v29, 0, v29
    G1250_V_DUAL VOPD_MAX_NUM_F32, 30, R_IMM(0), 30, VOPD_MAX_NUM_F32, 31, R_IMM(0), 31 ; 011c4: v_dual_max_num_f32 v30, 0, v30 :: v_dual_max_num_f32 v31, 0, v31
    G1250_V_PK_MUL_F32 32, R_VSRC(0), R_VSRC(0), R_IMM(0), P_OPSEL_HI(7)       ; 011cc: v_pk_mul_f32 v[32:33], v[0:1], v[0:1]
    G1250_V_PK_MUL_F32 34, R_VSRC(2), R_VSRC(2), R_IMM(0), P_OPSEL_HI(7)       ; 011d4: v_pk_mul_f32 v[34:35], v[2:3], v[2:3]
    G1250_V_PK_MUL_F32 36, R_VSRC(4), R_VSRC(4), R_IMM(0), P_OPSEL_HI(7)       ; 011dc: v_pk_mul_f32 v[36:37], v[4:5], v[4:5]
    G1250_V_PK_MUL_F32 38, R_VSRC(6), R_VSRC(6), R_IMM(0), P_OPSEL_HI(7)       ; 011e4: v_pk_mul_f32 v[38:39], v[6:7], v[6:7]
    G1250_V_PK_MUL_F32 8, R_VSRC(8), R_VSRC(8), R_IMM(0), P_OPSEL_HI(7)        ; 011ec: v_pk_mul_f32 v[8:9], v[8:9], v[8:9]
    G1250_V_PK_MUL_F32 10, R_VSRC(10), R_VSRC(10), R_IMM(0), P_OPSEL_HI(7)     ; 011f4: v_pk_mul_f32 v[10:11], v[10:11], v[10:11]
    G1250_V_PK_MUL_F32 12, R_VSRC(12), R_VSRC(12), R_IMM(0), P_OPSEL_HI(7)     ; 011fc: v_pk_mul_f32 v[12:13], v[12:13], v[12:13]
    G1250_V_PK_MUL_F32 14, R_VSRC(14), R_VSRC(14), R_IMM(0), P_OPSEL_HI(7)     ; 01204: v_pk_mul_f32 v[14:15], v[14:15], v[14:15]
    G1250_V_PK_MUL_F32 16, R_VSRC(16), R_VSRC(16), R_IMM(0), P_OPSEL_HI(7)     ; 0120c: v_pk_mul_f32 v[16:17], v[16:17], v[16:17]
    G1250_V_PK_MUL_F32 18, R_VSRC(18), R_VSRC(18), R_IMM(0), P_OPSEL_HI(7)     ; 01214: v_pk_mul_f32 v[18:19], v[18:19], v[18:19]
    G1250_V_PK_MUL_F32 20, R_VSRC(20), R_VSRC(20), R_IMM(0), P_OPSEL_HI(7)     ; 0121c: v_pk_mul_f32 v[20:21], v[20:21], v[20:21]
    G1250_V_PK_MUL_F32 22, R_VSRC(22), R_VSRC(22), R_IMM(0), P_OPSEL_HI(7)     ; 01224: v_pk_mul_f32 v[22:23], v[22:23], v[22:23]
    G1250_V_PK_MUL_F32 24, R_VSRC(24), R_VSRC(24), R_IMM(0), P_OPSEL_HI(7)     ; 0122c: v_pk_mul_f32 v[24:25], v[24:25], v[24:25]
    G1250_V_PK_MUL_F32 26, R_VSRC(26), R_VSRC(26), R_IMM(0), P_OPSEL_HI(7)     ; 01234: v_pk_mul_f32 v[26:27], v[26:27], v[26:27]
    G1250_V_PK_MUL_F32 28, R_VSRC(28), R_VSRC(28), R_IMM(0), P_OPSEL_HI(7)     ; 0123c: v_pk_mul_f32 v[28:29], v[28:29], v[28:29]
    G1250_V_PK_MUL_F32 30, R_VSRC(30), R_VSRC(30), R_IMM(0), P_OPSEL_HI(7)     ; 01244: v_pk_mul_f32 v[30:31], v[30:31], v[30:31]
    G1250_V_MAX3_NUM_F32 0, R_VSRC(8), R_VSRC(9), R_VSRC(10)                   ; 0124c: v_max3_num_f32 v0, v8, v9, v10
    G1250_V_MAX3_NUM_F32 1, R_VSRC(32), R_VSRC(33), R_VSRC(34)                 ; 01254: v_max3_num_f32 v1, v32, v33, v34
    G1250_V_MAX_NUM_F32_E32 2, R_VSRC(11), 12                                  ; 0125c: v_max_num_f32_e32 v2, v11, v12
    G1250_V_MAX_NUM_F32_E32 3, R_VSRC(35), 36                                  ; 01260: v_max_num_f32_e32 v3, v35, v36
    G1250_V_MAX3_NUM_F32 4, R_VSRC(24), R_VSRC(25), R_VSRC(26)                 ; 01264: v_max3_num_f32 v4, v24, v25, v26
    G1250_V_MAX3_NUM_F32 5, R_VSRC(16), R_VSRC(17), R_VSRC(18)                 ; 0126c: v_max3_num_f32 v5, v16, v17, v18
    G1250_V_MAX_NUM_F32_E32 6, R_VSRC(27), 28                                  ; 01274: v_max_num_f32_e32 v6, v27, v28
    G1250_V_MAX3_NUM_F32 0, R_VSRC(0), R_VSRC(2), R_VSRC(13)                   ; 01278: v_max3_num_f32 v0, v0, v2, v13
    G1250_V_MAX3_NUM_F32 1, R_VSRC(1), R_VSRC(3), R_VSRC(37)                   ; 01280: v_max3_num_f32 v1, v1, v3, v37
    G1250_V_MAX_NUM_F32_E32 2, R_VSRC(19), 20                                  ; 01288: v_max_num_f32_e32 v2, v19, v20
    G1250_V_MAX_NUM_F32_E32 7, R_VSRC(80), 80                                  ; 0128c: v_max_num_f32_e32 v7, v80, v80
    G1250_V_MAX3_NUM_F32 3, R_VSRC(4), R_VSRC(6), R_VSRC(29)                   ; 01290: v_max3_num_f32 v3, v4, v6, v29
    G1250_V_MAX3_NUM_F32 0, R_VSRC(0), R_VSRC(14), R_VSRC(15)                  ; 01298: v_max3_num_f32 v0, v0, v14, v15
    G1250_V_MAX3_NUM_F32 4, R_VSRC(1), R_VSRC(38), R_VSRC(39)                  ; 012a0: v_max3_num_f32 v4, v1, v38, v39
    G1250_V_MAX3_NUM_F32 1, R_VSRC(5), R_VSRC(2), R_VSRC(21)                   ; 012a8: v_max3_num_f32 v1, v5, v2, v21
    G1250_V_MAX_NUM_F32_E32 5, R_VSRC(81), 81                                  ; 012b0: v_max_num_f32_e32 v5, v81, v81
    G1250_V_MAX3_NUM_F32 2, R_VSRC(3), R_VSRC(30), R_VSRC(31)                  ; 012b4: v_max3_num_f32 v2, v3, v30, v31
    G1250_V_PERMLANEX16_B32 3, R_VSRC(0), 7, S_LIT32, V3_OPSEL(1), 0xfedcba98  ; 012bc: v_permlanex16_b32 v3, v0, s7, 0xfedcba98 op_sel:[1,0]
    G1250_V_PERMLANEX16_B32 6, R_VSRC(4), 7, S_LIT32, V3_OPSEL(1), 0xfedcba98  ; 012c8: v_permlanex16_b32 v6, v4, s7, 0xfedcba98 op_sel:[1,0]
    G1250_V_MAX3_NUM_F32 40, R_VSRC(1), R_VSRC(22), R_VSRC(23)                 ; 012d4: v_max3_num_f32 v40, v1, v22, v23
    G1250_V_MAX_NUM_F32_E32 41, R_VSRC(82), 82                                 ; 012dc: v_max_num_f32_e32 v41, v82, v82
    G1250_V_PERMLANEX16_B32 1, R_VSRC(2), 7, S_LIT32, V3_OPSEL(1), 0xfedcba98  ; 012e0: v_permlanex16_b32 v1, v2, s7, 0xfedcba98 op_sel:[1,0]
    G1250_S_DELAY_ALU 0x214                                                    ; 012ec: s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
    G1250_V_DUAL VOPD_MAX_NUM_F32, 3, R_VSRC(3), 3, VOPD_MAX_NUM_F32, 6, R_VSRC(6), 6 ; 012f0: v_dual_max_num_f32 v3, v3, v3 :: v_dual_max_num_f32 v6, v6, v6
    G1250_V_PERMLANEX16_B32 42, R_VSRC(40), 7, S_LIT32, V3_OPSEL(1), 0xfedcba98 ; 012f8: v_permlanex16_b32 v42, v40, s7, 0xfedcba98 op_sel:[1,0]
    G1250_S_DELAY_ALU 0x193                                                    ; 01304: s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)
    G1250_V_DUAL VOPD_MAX_NUM_F32, 43, R_VSRC(83), 83, VOPD_MAX_NUM_F32, 44, R_VSRC(1), 1 ; 01308: v_dual_max_num_f32 v43, v83, v83 :: v_dual_max_num_f32 v44, v1, v1
    G1250_V_MAX_NUM_F32_E32 1, R_VSRC(0), 3                                    ; 01310: v_max_num_f32_e32 v1, v0, v3
    G1250_S_DELAY_ALU 0x214                                                    ; 01314: s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
    G1250_V_MAX_NUM_F32_E32 0, R_VSRC(4), 6                                    ; 01318: v_max_num_f32_e32 v0, v4, v6
    G1250_V_DUAL3 VOPD3_MAX_NUM_F32, 4, R_VSRC(42), 42, 0, VOPD3_MAX_NUM_F32, 42, R_VSRC(84), 84, 0 ; 0131c: v_dual_max_num_f32 v4, v42, v42 :: v_dual_max_num_f32 v42, v84, v84
    G1250_S_DELAY_ALU 0x114                                                    ; 01328: s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_2)
    G1250_V_DUAL VOPD_MAX_NUM_F32, 3, R_VSRC(2), 44, VOPD_MAX_NUM_F32, 44, R_VSRC(85), 85 ; 0132c: v_dual_max_num_f32 v3, v2, v44 :: v_dual_max_num_f32 v44, v85, v85
    G1250_V_DUAL VOPD_MAX_NUM_F32, 45, R_VSRC(86), 86, VOPD_MAX_NUM_F32, 2, R_VSRC(40), 4 ; 01334: v_dual_max_num_f32 v45, v86, v86 :: v_dual_max_num_f32 v2, v40, v4
    G1250_V_DUAL VOPD_MAX_NUM_F32, 46, R_VSRC(87), 87, VOPD_MAX_NUM_F32, 47, R_VSRC(96), 96 ; 0133c: v_dual_max_num_f32 v46, v87, v87 :: v_dual_max_num_f32 v47, v96, v96
    G1250_V_DUAL VOPD_MAX_NUM_F32, 48, R_VSRC(97), 97, VOPD_MAX_NUM_F32, 49, R_VSRC(98), 98 ; 01344: v_dual_max_num_f32 v48, v97, v97 :: v_dual_max_num_f32 v49, v98, v98
    G1250_V_DUAL VOPD_MAX_NUM_F32, 50, R_VSRC(99), 99, VOPD_MAX_NUM_F32, 51, R_VSRC(100), 100 ; 0134c: v_dual_max_num_f32 v50, v99, v99 :: v_dual_max_num_f32 v51, v100, v100
    G1250_V_DUAL VOPD_MAX_NUM_F32, 52, R_VSRC(101), 101, VOPD_MAX_NUM_F32, 53, R_VSRC(102), 102 ; 01354: v_dual_max_num_f32 v52, v101, v101 :: v_dual_max_num_f32 v53, v102, v102
    G1250_V_DUAL VOPD_MAX_NUM_F32, 54, R_VSRC(103), 103, VOPD_MAX_NUM_F32, 55, R_VSRC(104), 104 ; 0135c: v_dual_max_num_f32 v54, v103, v103 :: v_dual_max_num_f32 v55, v104, v104
    G1250_V_DUAL VOPD_MAX_NUM_F32, 56, R_VSRC(105), 105, VOPD_MAX_NUM_F32, 57, R_VSRC(106), 106 ; 01364: v_dual_max_num_f32 v56, v105, v105 :: v_dual_max_num_f32 v57, v106, v106
    G1250_V_DUAL VOPD_MAX_NUM_F32, 58, R_VSRC(107), 107, VOPD_MAX_NUM_F32, 59, R_VSRC(108), 108 ; 0136c: v_dual_max_num_f32 v58, v107, v107 :: v_dual_max_num_f32 v59, v108, v108
    G1250_V_DUAL VOPD_MAX_NUM_F32, 60, R_VSRC(109), 109, VOPD_MAX_NUM_F32, 61, R_VSRC(110), 110 ; 01374: v_dual_max_num_f32 v60, v109, v109 :: v_dual_max_num_f32 v61, v110, v110
    G1250_V_DUAL VOPD_MAX_NUM_F32, 62, R_VSRC(111), 111, VOPD_MAX_NUM_F32, 63, R_VSRC(112), 112 ; 0137c: v_dual_max_num_f32 v62, v111, v111 :: v_dual_max_num_f32 v63, v112, v112
    G1250_V_DUAL VOPD_MAX_NUM_F32, 64, R_VSRC(113), 113, VOPD_MAX_NUM_F32, 65, R_VSRC(114), 114 ; 01384: v_dual_max_num_f32 v64, v113, v113 :: v_dual_max_num_f32 v65, v114, v114
    G1250_V_DUAL VOPD_MAX_NUM_F32, 66, R_VSRC(115), 115, VOPD_MAX_NUM_F32, 67, R_VSRC(116), 116 ; 0138c: v_dual_max_num_f32 v66, v115, v115 :: v_dual_max_num_f32 v67, v116, v116
    G1250_V_DUAL VOPD_MAX_NUM_F32, 68, R_VSRC(117), 117, VOPD_MAX_NUM_F32, 69, R_VSRC(118), 118 ; 01394: v_dual_max_num_f32 v68, v117, v117 :: v_dual_max_num_f32 v69, v118, v118
    G1250_V_MAX_NUM_F32_E32 70, R_VSRC(119), 119                               ; 0139c: v_max_num_f32_e32 v70, v119, v119
    G1250_V_DUAL VOPD_MAX_NUM_F32, 4, R_IMM(0), 7, VOPD_MAX_NUM_F32, 5, R_IMM(0), 5 ; 013a0: v_dual_max_num_f32 v4, 0, v7 :: v_dual_max_num_f32 v5, 0, v5
    G1250_V_DUAL VOPD_MAX_NUM_F32, 6, R_IMM(0), 41, VOPD_MAX_NUM_F32, 7, R_IMM(0), 43 ; 013a8: v_dual_max_num_f32 v6, 0, v41 :: v_dual_max_num_f32 v7, 0, v43
    G1250_V_DUAL VOPD_MAX_NUM_F32, 40, R_IMM(0), 42, VOPD_MAX_NUM_F32, 41, R_IMM(0), 44 ; 013b0: v_dual_max_num_f32 v40, 0, v42 :: v_dual_max_num_f32 v41, 0, v44
    G1250_V_DUAL VOPD_MAX_NUM_F32, 42, R_IMM(0), 45, VOPD_MAX_NUM_F32, 43, R_IMM(0), 46 ; 013b8: v_dual_max_num_f32 v42, 0, v45 :: v_dual_max_num_f32 v43, 0, v46
    G1250_V_DUAL VOPD_MAX_NUM_F32, 44, R_IMM(0), 47, VOPD_MAX_NUM_F32, 45, R_IMM(0), 48 ; 013c0: v_dual_max_num_f32 v44, 0, v47 :: v_dual_max_num_f32 v45, 0, v48
    G1250_V_DUAL VOPD_MAX_NUM_F32, 46, R_IMM(0), 49, VOPD_MAX_NUM_F32, 47, R_IMM(0), 50 ; 013c8: v_dual_max_num_f32 v46, 0, v49 :: v_dual_max_num_f32 v47, 0, v50
    G1250_V_DUAL VOPD_MAX_NUM_F32, 48, R_IMM(0), 51, VOPD_MAX_NUM_F32, 49, R_IMM(0), 52 ; 013d0: v_dual_max_num_f32 v48, 0, v51 :: v_dual_max_num_f32 v49, 0, v52
    G1250_V_DUAL VOPD_MAX_NUM_F32, 50, R_IMM(0), 53, VOPD_MAX_NUM_F32, 51, R_IMM(0), 54 ; 013d8: v_dual_max_num_f32 v50, 0, v53 :: v_dual_max_num_f32 v51, 0, v54
    G1250_V_DUAL VOPD_MAX_NUM_F32, 52, R_IMM(0), 55, VOPD_MAX_NUM_F32, 53, R_IMM(0), 56 ; 013e0: v_dual_max_num_f32 v52, 0, v55 :: v_dual_max_num_f32 v53, 0, v56
    G1250_V_DUAL VOPD_MAX_NUM_F32, 54, R_IMM(0), 57, VOPD_MAX_NUM_F32, 55, R_IMM(0), 58 ; 013e8: v_dual_max_num_f32 v54, 0, v57 :: v_dual_max_num_f32 v55, 0, v58
    G1250_V_DUAL VOPD_MAX_NUM_F32, 56, R_IMM(0), 59, VOPD_MAX_NUM_F32, 57, R_IMM(0), 60 ; 013f0: v_dual_max_num_f32 v56, 0, v59 :: v_dual_max_num_f32 v57, 0, v60
    G1250_V_DUAL VOPD_MAX_NUM_F32, 58, R_IMM(0), 61, VOPD_MAX_NUM_F32, 59, R_IMM(0), 62 ; 013f8: v_dual_max_num_f32 v58, 0, v61 :: v_dual_max_num_f32 v59, 0, v62
    G1250_V_DUAL VOPD_MAX_NUM_F32, 60, R_IMM(0), 63, VOPD_MAX_NUM_F32, 61, R_IMM(0), 64 ; 01400: v_dual_max_num_f32 v60, 0, v63 :: v_dual_max_num_f32 v61, 0, v64
    G1250_V_DUAL VOPD_MAX_NUM_F32, 62, R_IMM(0), 65, VOPD_MAX_NUM_F32, 63, R_IMM(0), 66 ; 01408: v_dual_max_num_f32 v62, 0, v65 :: v_dual_max_num_f32 v63, 0, v66
    G1250_V_DUAL VOPD_MAX_NUM_F32, 64, R_IMM(0), 67, VOPD_MAX_NUM_F32, 65, R_IMM(0), 68 ; 01410: v_dual_max_num_f32 v64, 0, v67 :: v_dual_max_num_f32 v65, 0, v68
    G1250_V_DUAL VOPD_MAX_NUM_F32, 66, R_IMM(0), 69, VOPD_MAX_NUM_F32, 67, R_IMM(0), 70 ; 01418: v_dual_max_num_f32 v66, 0, v69 :: v_dual_max_num_f32 v67, 0, v70
    G1250_V_PK_MUL_F32 68, R_VSRC(4), R_VSRC(4), R_IMM(0), P_OPSEL_HI(7)       ; 01420: v_pk_mul_f32 v[68:69], v[4:5], v[4:5]
    G1250_V_PK_MUL_F32 70, R_VSRC(6), R_VSRC(6), R_IMM(0), P_OPSEL_HI(7)       ; 01428: v_pk_mul_f32 v[70:71], v[6:7], v[6:7]
    G1250_V_PK_MUL_F32 40, R_VSRC(40), R_VSRC(40), R_IMM(0), P_OPSEL_HI(7)     ; 01430: v_pk_mul_f32 v[40:41], v[40:41], v[40:41]
    G1250_V_PK_MUL_F32 42, R_VSRC(42), R_VSRC(42), R_IMM(0), P_OPSEL_HI(7)     ; 01438: v_pk_mul_f32 v[42:43], v[42:43], v[42:43]
    G1250_V_PK_MUL_F32 44, R_VSRC(44), R_VSRC(44), R_IMM(0), P_OPSEL_HI(7)     ; 01440: v_pk_mul_f32 v[44:45], v[44:45], v[44:45]
    G1250_V_PK_MUL_F32 46, R_VSRC(46), R_VSRC(46), R_IMM(0), P_OPSEL_HI(7)     ; 01448: v_pk_mul_f32 v[46:47], v[46:47], v[46:47]
    G1250_V_PK_MUL_F32 48, R_VSRC(48), R_VSRC(48), R_IMM(0), P_OPSEL_HI(7)     ; 01450: v_pk_mul_f32 v[48:49], v[48:49], v[48:49]
    G1250_V_PK_MUL_F32 50, R_VSRC(50), R_VSRC(50), R_IMM(0), P_OPSEL_HI(7)     ; 01458: v_pk_mul_f32 v[50:51], v[50:51], v[50:51]
    G1250_V_PK_MUL_F32 52, R_VSRC(52), R_VSRC(52), R_IMM(0), P_OPSEL_HI(7)     ; 01460: v_pk_mul_f32 v[52:53], v[52:53], v[52:53]
    G1250_V_PK_MUL_F32 54, R_VSRC(54), R_VSRC(54), R_IMM(0), P_OPSEL_HI(7)     ; 01468: v_pk_mul_f32 v[54:55], v[54:55], v[54:55]
    G1250_V_PK_MUL_F32 56, R_VSRC(56), R_VSRC(56), R_IMM(0), P_OPSEL_HI(7)     ; 01470: v_pk_mul_f32 v[56:57], v[56:57], v[56:57]
    G1250_V_PK_MUL_F32 58, R_VSRC(58), R_VSRC(58), R_IMM(0), P_OPSEL_HI(7)     ; 01478: v_pk_mul_f32 v[58:59], v[58:59], v[58:59]
    G1250_V_PK_MUL_F32 60, R_VSRC(60), R_VSRC(60), R_IMM(0), P_OPSEL_HI(7)     ; 01480: v_pk_mul_f32 v[60:61], v[60:61], v[60:61]
    G1250_V_PK_MUL_F32 62, R_VSRC(62), R_VSRC(62), R_IMM(0), P_OPSEL_HI(7)     ; 01488: v_pk_mul_f32 v[62:63], v[62:63], v[62:63]
    G1250_V_PK_MUL_F32 64, R_VSRC(64), R_VSRC(64), R_IMM(0), P_OPSEL_HI(7)     ; 01490: v_pk_mul_f32 v[64:65], v[64:65], v[64:65]
    G1250_V_PK_MUL_F32 66, R_VSRC(66), R_VSRC(66), R_IMM(0), P_OPSEL_HI(7)     ; 01498: v_pk_mul_f32 v[66:67], v[66:67], v[66:67]
    G1250_V_MAX3_NUM_F32 4, R_VSRC(44), R_VSRC(45), R_VSRC(46)                 ; 014a0: v_max3_num_f32 v4, v44, v45, v46
    G1250_V_MAX3_NUM_F32 5, R_VSRC(68), R_VSRC(69), R_VSRC(70)                 ; 014a8: v_max3_num_f32 v5, v68, v69, v70
    G1250_V_MAX_NUM_F32_E32 6, R_VSRC(47), 48                                  ; 014b0: v_max_num_f32_e32 v6, v47, v48
    G1250_V_MAX_NUM_F32_E32 7, R_VSRC(71), 40                                  ; 014b4: v_max_num_f32_e32 v7, v71, v40
    G1250_V_MAX3_NUM_F32 72, R_VSRC(60), R_VSRC(61), R_VSRC(62)                ; 014b8: v_max3_num_f32 v72, v60, v61, v62
    G1250_V_MAX3_NUM_F32 73, R_VSRC(52), R_VSRC(53), R_VSRC(54)                ; 014c0: v_max3_num_f32 v73, v52, v53, v54
    G1250_V_MAX_NUM_F32_E32 74, R_VSRC(63), 64                                 ; 014c8: v_max_num_f32_e32 v74, v63, v64
    G1250_V_MAX_NUM_F32_E32 75, R_VSRC(55), 56                                 ; 014cc: v_max_num_f32_e32 v75, v55, v56
    G1250_V_MAX3_NUM_F32 5, R_VSRC(5), R_VSRC(7), R_VSRC(41)                   ; 014d0: v_max3_num_f32 v5, v5, v7, v41
    G1250_V_MAX3_NUM_F32 4, R_VSRC(4), R_VSRC(6), R_VSRC(49)                   ; 014d8: v_max3_num_f32 v4, v4, v6, v49
    G1250_S_WAIT_ALU 0xef9f                                                    ; 014e0: s_wait_alu depctr_va_vdst(14)
    G1250_DS_STORE_B128 236, 0                                                 ; 014e4: ds_store_b128 v236, v[0:3]
    G1250_S_WAIT_ALU 0xff83                                                    ; 014ec: s_wait_alu depctr_vm_vsrc(0)
    G1250_V_MAX3_NUM_F32 0, R_VSRC(72), R_VSRC(74), R_VSRC(65)                 ; 014f0: v_max3_num_f32 v0, v72, v74, v65
    G1250_V_MAX3_NUM_F32 1, R_VSRC(73), R_VSRC(75), R_VSRC(57)                 ; 014f8: v_max3_num_f32 v1, v73, v75, v57
    G1250_V_MAX3_NUM_F32 2, R_VSRC(5), R_VSRC(42), R_VSRC(43)                  ; 01500: v_max3_num_f32 v2, v5, v42, v43
    G1250_V_MAX3_NUM_F32 3, R_VSRC(4), R_VSRC(50), R_VSRC(51)                  ; 01508: v_max3_num_f32 v3, v4, v50, v51
    G1250_S_DELAY_ALU 0x214                                                    ; 01510: s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
    G1250_V_MAX3_NUM_F32 4, R_VSRC(0), R_VSRC(66), R_VSRC(67)                  ; 01514: v_max3_num_f32 v4, v0, v66, v67
    G1250_V_MAX3_NUM_F32 5, R_VSRC(1), R_VSRC(58), R_VSRC(59)                  ; 0151c: v_max3_num_f32 v5, v1, v58, v59
    G1250_S_DELAY_ALU 0x214                                                    ; 01524: s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
    G1250_V_PERMLANEX16_B32 0, R_VSRC(2), 7, S_LIT32, V3_OPSEL(1), 0xfedcba98  ; 01528: v_permlanex16_b32 v0, v2, s7, 0xfedcba98 op_sel:[1,0]
    G1250_V_PERMLANEX16_B32 1, R_VSRC(3), 7, S_LIT32, V3_OPSEL(1), 0xfedcba98  ; 01534: v_permlanex16_b32 v1, v3, s7, 0xfedcba98 op_sel:[1,0]
    G1250_S_DELAY_ALU 0x214                                                    ; 01540: s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
    G1250_V_PERMLANEX16_B32 6, R_VSRC(4), 7, S_LIT32, V3_OPSEL(1), 0xfedcba98  ; 01544: v_permlanex16_b32 v6, v4, s7, 0xfedcba98 op_sel:[1,0]
    G1250_V_PERMLANEX16_B32 7, R_VSRC(5), 7, S_LIT32, V3_OPSEL(1), 0xfedcba98  ; 01550: v_permlanex16_b32 v7, v5, s7, 0xfedcba98 op_sel:[1,0]
    G1250_S_DELAY_ALU 0x113                                                    ; 0155c: s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)
    G1250_V_DUAL VOPD_MAX_NUM_F32, 0, R_VSRC(0), 0, VOPD_MAX_NUM_F32, 1, R_VSRC(1), 1 ; 01560: v_dual_max_num_f32 v0, v0, v0 :: v_dual_max_num_f32 v1, v1, v1
    G1250_V_DUAL VOPD_MAX_NUM_F32, 6, R_VSRC(6), 6, VOPD_MAX_NUM_F32, 7, R_VSRC(7), 7 ; 01568: v_dual_max_num_f32 v6, v6, v6 :: v_dual_max_num_f32 v7, v7, v7
    G1250_S_DELAY_ALU 0x112                                                    ; 01570: s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
    G1250_V_DUAL VOPD_MAX_NUM_F32, 0, R_VSRC(2), 0, VOPD_MAX_NUM_F32, 1, R_VSRC(3), 1 ; 01574: v_dual_max_num_f32 v0, v2, v0 :: v_dual_max_num_f32 v1, v3, v1
    G1250_V_DUAL VOPD_MAX_NUM_F32, 3, R_VSRC(4), 6, VOPD_MAX_NUM_F32, 2, R_VSRC(5), 7 ; 0157c: v_dual_max_num_f32 v3, v4, v6 :: v_dual_max_num_f32 v2, v5, v7
    G1250_S_WAIT_DSCNT 0x0                                                     ; 01584: s_wait_dscnt 0x0
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 01588: s_barrier_signal -1
    G1250_S_BARRIER_WAIT 0xffff                                                ; 0158c: s_barrier_wait 0xffff
    G1250_S_WAIT_ALU 0xf9f                                                     ; 01590: s_wait_alu depctr_va_vdst(0)
    G1250_DS_LOAD_B128 4, 237                                                  ; 01594: ds_load_b128 v[4:7], v237
    G1250_S_WAIT_DSCNT 0x0                                                     ; 0159c: s_wait_dscnt 0x0
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 015a0: s_barrier_signal -1
    G1250_V_PERMLANEX16_B32 72, R_VSRC(4), 7, S_LIT32, V3_OPSEL(1), 0xfedcba98 ; 015a4: v_permlanex16_b32 v72, v4, s7, 0xfedcba98 op_sel:[1,0]
    G1250_V_PERMLANEX16_B32 73, R_VSRC(5), 7, S_LIT32, V3_OPSEL(1), 0xfedcba98 ; 015b0: v_permlanex16_b32 v73, v5, s7, 0xfedcba98 op_sel:[1,0]
    G1250_V_DUAL VOPD_MAX_NUM_F32, 5, R_VSRC(5), 5, VOPD_MAX_NUM_F32, 4, R_VSRC(4), 4 ; 015bc: v_dual_max_num_f32 v5, v5, v5 :: v_dual_max_num_f32 v4, v4, v4
    G1250_V_PERMLANEX16_B32 74, R_VSRC(6), 7, S_LIT32, V3_OPSEL(1), 0xfedcba98 ; 015c4: v_permlanex16_b32 v74, v6, s7, 0xfedcba98 op_sel:[1,0]
    G1250_S_DELAY_ALU 0x1b3                                                    ; 015d0: s_delay_alu instid0(VALU_DEP_3) | instskip(SKIP_2) | instid1(VALU_DEP_3)
    G1250_V_DUAL VOPD_MAX_NUM_F32, 72, R_VSRC(72), 72, VOPD_MAX_NUM_F32, 73, R_VSRC(73), 73 ; 015d4: v_dual_max_num_f32 v72, v72, v72 :: v_dual_max_num_f32 v73, v73, v73
    G1250_V_PERMLANEX16_B32 75, R_VSRC(7), 7, S_LIT32, V3_OPSEL(1), 0xfedcba98 ; 015dc: v_permlanex16_b32 v75, v7, s7, 0xfedcba98 op_sel:[1,0]
    G1250_V_DUAL VOPD_MAX_NUM_F32, 7, R_VSRC(7), 7, VOPD_MAX_NUM_F32, 6, R_VSRC(6), 6 ; 015e8: v_dual_max_num_f32 v7, v7, v7 :: v_dual_max_num_f32 v6, v6, v6
    G1250_V_DUAL VOPD_MAX_NUM_F32, 4, R_VSRC(4), 72, VOPD_MAX_NUM_F32, 5, R_VSRC(5), 73 ; 015f0: v_dual_max_num_f32 v4, v4, v72 :: v_dual_max_num_f32 v5, v5, v73
    G1250_S_DELAY_ALU 0x113                                                    ; 015f8: s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)
    G1250_V_DUAL VOPD_MAX_NUM_F32, 72, R_VSRC(75), 75, VOPD_MAX_NUM_F32, 73, R_VSRC(74), 74 ; 015fc: v_dual_max_num_f32 v72, v75, v75 :: v_dual_max_num_f32 v73, v74, v74
    G1250_V_PK_MUL_F32 4, S_LIT32, R_VSRC(4), R_IMM(0), P_OPSEL_HI(6), 0x3b124925 ; 01604: v_pk_mul_f32 v[4:5], 0x3b124925, v[4:5] op_sel_hi:[0,1]
    G1250_S_DELAY_ALU 0x112                                                    ; 01610: s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
    G1250_V_DUAL VOPD_MAX_NUM_F32, 7, R_VSRC(7), 72, VOPD_MAX_NUM_F32, 6, R_VSRC(6), 73 ; 01614: v_dual_max_num_f32 v7, v7, v72 :: v_dual_max_num_f32 v6, v6, v73
    G1250_V_BFE_U32 72, R_VSRC(4), R_IMM(23), R_IMM(8)                         ; 0161c: v_bfe_u32 v72, v4, 23, 8
    G1250_V_AND_B32_E32 4, S_LIT32, 4, 0x7fffff                                ; 01624: v_and_b32_e32 v4, 0x7fffff, v4
    G1250_S_DELAY_ALU 0x3                                                      ; 0162c: s_delay_alu instid0(VALU_DEP_3)
    G1250_V_PK_MUL_F32 6, S_LIT32, R_VSRC(6), R_IMM(0), P_OPSEL_HI(6), 0x3b124925 ; 01630: v_pk_mul_f32 v[6:7], 0x3b124925, v[6:7] op_sel_hi:[0,1]
    G1250_V_BFE_U32 73, R_VSRC(5), R_IMM(23), R_IMM(8)                         ; 0163c: v_bfe_u32 v73, v5, 23, 8
    G1250_V_AND_B32_E32 5, S_LIT32, 5, 0x7fffff                                ; 01644: v_and_b32_e32 v5, 0x7fffff, v5
    G1250_V_CMP_GT_U32_E32 S_LIT32, 72, 0xfe                                   ; 0164c: v_cmp_gt_u32_e32 vcc_lo, 0xfe, v72
    G1250_V_CMP_NE_U32_E64 0, R_IMM(0), R_VSRC(4), R_IMM(0)                    ; 01654: v_cmp_ne_u32_e64 s0, 0, v4
    G1250_V_BFE_U32 4, R_VSRC(6), R_IMM(23), R_IMM(8)                          ; 0165c: v_bfe_u32 v4, v6, 23, 8
    G1250_V_CMP_GT_U32_E64 1, S_LIT32, R_VSRC(73), R_IMM(0), 0, 0xfe           ; 01664: v_cmp_gt_u32_e64 s1, 0xfe, v73
    G1250_V_CMP_NE_U32_E64 2, R_IMM(0), R_VSRC(5), R_IMM(0)                    ; 01670: v_cmp_ne_u32_e64 s2, 0, v5
    G1250_V_AND_B32_E32 5, S_LIT32, 6, 0x7fffff                                ; 01678: v_and_b32_e32 v5, 0x7fffff, v6
    G1250_V_BFE_U32 74, R_VSRC(7), R_IMM(23), R_IMM(8)                         ; 01680: v_bfe_u32 v74, v7, 23, 8
    G1250_V_CMP_GT_U32_E64 3, S_LIT32, R_VSRC(4), R_IMM(0), 0, 0xfe            ; 01688: v_cmp_gt_u32_e64 s3, 0xfe, v4
    G1250_V_AND_B32_E32 6, S_LIT32, 7, 0x7fffff                                ; 01694: v_and_b32_e32 v6, 0x7fffff, v7
    G1250_S_DELAY_ALU 0x214                                                    ; 0169c: s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
    G1250_V_CMP_NE_U32_E64 4, R_IMM(0), R_VSRC(5), R_IMM(0)                    ; 016a0: v_cmp_ne_u32_e64 s4, 0, v5
    G1250_V_CMP_GT_U32_E64 5, S_LIT32, R_VSRC(74), R_IMM(0), 0, 0xfe           ; 016a8: v_cmp_gt_u32_e64 s5, 0xfe, v74
    G1250_S_DELAY_ALU 0x3                                                      ; 016b4: s_delay_alu instid0(VALU_DEP_3)
    G1250_V_CMP_NE_U32_E64 6, R_IMM(0), R_VSRC(6), R_IMM(0)                    ; 016b8: v_cmp_ne_u32_e64 s6, 0, v6
    G1250_S_BARRIER_WAIT 0xffff                                                ; 016c0: s_barrier_wait 0xffff
    G1250_DS_STORE_B128 236, 0                                                 ; 016c4: ds_store_b128 v236, v[0:3]
    G1250_S_AND_B32 S_VCC_LO, 0, S_VCC_LO                                      ; 016cc: s_and_b32 vcc_lo, s0, vcc_lo
    G1250_S_AND_B32 0, 2, 1                                                    ; 016d0: s_and_b32 s0, s2, s1
    G1250_S_WAIT_ALU 0xff83                                                    ; 016d4: s_wait_alu depctr_vm_vsrc(0)
    G1250_V_ADD_CO_CI_U32_E64 0, S_NULL, R_IMM(0), R_VSRC(72), S_VCC_LO        ; 016d8: v_add_co_ci_u32_e64 v0, null, 0, v72, vcc_lo
    G1250_V_ADD_CO_CI_U32_E64 1, S_NULL, R_IMM(0), R_VSRC(73), 0               ; 016e0: v_add_co_ci_u32_e64 v1, null, 0, v73, s0
    G1250_S_DELAY_ALU 0x112                                                    ; 016e8: s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
    G1250_V_MAX_U32_E32 73, R_IMM(1), 0                                        ; 016ec: v_max_u32_e32 v73, 1, v0
    G1250_V_MAX_U32_E32 75, R_IMM(1), 1                                        ; 016f0: v_max_u32_e32 v75, 1, v1
    G1250_S_DELAY_ALU 0x122                                                    ; 016f4: s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)
    G1250_V_LSHLREV_B32_E32 0, R_IMM(23), 73                                   ; 016f8: v_lshlrev_b32_e32 v0, 23, v73
    G1250_S_AND_B32 S_VCC_LO, 4, 3                                             ; 016fc: s_and_b32 vcc_lo, s4, s3
    G1250_V_LSHLREV_B32_E32 1, R_IMM(23), 75                                   ; 01700: v_lshlrev_b32_e32 v1, 23, v75
    G1250_V_ADD_CO_CI_U32_E64 2, S_NULL, R_IMM(0), R_VSRC(4), S_VCC_LO         ; 01704: v_add_co_ci_u32_e64 v2, null, 0, v4, vcc_lo
    G1250_S_DELAY_ALU 0x193                                                    ; 0170c: s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)
    G1250_V_SUB_NC_U32_E32 6, S_LIT32, 0, 0x7f000000                           ; 01710: v_sub_nc_u32_e32 v6, 0x7f000000, v0
    G1250_V_SUB_NC_U32_E32 72, S_LIT32, 1, 0x7f000000                          ; 01718: v_sub_nc_u32_e32 v72, 0x7f000000, v1
    G1250_S_DELAY_ALU 0x193                                                    ; 01720: s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)
    G1250_V_MAX_U32_E32 76, R_IMM(1), 2                                        ; 01724: v_max_u32_e32 v76, 1, v2
    G1250_V_PK_MUL_F32 0, R_VSRC(32), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 01728: v_pk_mul_f32 v[0:1], v[32:33], v[6:7] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 2, R_VSRC(34), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 01730: v_pk_mul_f32 v[2:3], v[34:35], v[6:7] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 4, R_VSRC(36), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 01738: v_pk_mul_f32 v[4:5], v[36:37], v[6:7] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 6, R_VSRC(38), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 01740: v_pk_mul_f32 v[6:7], v[38:39], v[6:7] op_sel_hi:[1,0]
    G1250_V_LSHLREV_B32_E32 34, R_IMM(23), 76                                  ; 01748: v_lshlrev_b32_e32 v34, 23, v76
    G1250_V_PK_MUL_F32 8, R_VSRC(8), R_VSRC(72), R_IMM(0), P_OPSEL_HI(5)       ; 0174c: v_pk_mul_f32 v[8:9], v[8:9], v[72:73] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 10, R_VSRC(10), R_VSRC(72), R_IMM(0), P_OPSEL_HI(5)     ; 01754: v_pk_mul_f32 v[10:11], v[10:11], v[72:73] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 12, R_VSRC(12), R_VSRC(72), R_IMM(0), P_OPSEL_HI(5)     ; 0175c: v_pk_mul_f32 v[12:13], v[12:13], v[72:73] op_sel_hi:[1,0]
    G1250_V_CVT_SCALEF32_PK8_FP8_F32 32, R_VSRC(0), R_F1, R_IMM(0)             ; 01764: v_cvt_scalef32_pk8_fp8_f32 v[32:33], v[0:7], 1.0
    G1250_S_AND_B32 S_VCC_LO, 6, 5                                             ; 0176c: s_and_b32 vcc_lo, s6, s5
    G1250_S_DELAY_ALU 0x1b9                                                    ; 01770: s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_2) | instid1(VALU_DEP_3)
    G1250_V_ADD_CO_CI_U32_E64 0, S_NULL, R_IMM(0), R_VSRC(74), S_VCC_LO        ; 01774: v_add_co_ci_u32_e64 v0, null, 0, v74, vcc_lo
    G1250_V_PK_MUL_F32 14, R_VSRC(14), R_VSRC(72), R_IMM(0), P_OPSEL_HI(5)     ; 0177c: v_pk_mul_f32 v[14:15], v[14:15], v[72:73] op_sel_hi:[1,0]
    G1250_V_SUB_NC_U32_E32 6, S_LIT32, 34, 0x7f000000                          ; 01784: v_sub_nc_u32_e32 v6, 0x7f000000, v34
    G1250_V_MAX_U32_E32 36, R_IMM(1), 0                                        ; 0178c: v_max_u32_e32 v36, 1, v0
    G1250_S_DELAY_ALU 0x193                                                    ; 01790: s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)
    G1250_V_CVT_SCALEF32_PK8_FP8_F32 34, R_VSRC(8), R_F1, R_IMM(0)             ; 01794: v_cvt_scalef32_pk8_fp8_f32 v[34:35], v[8:15], 1.0
    G1250_V_PK_MUL_F32 0, R_VSRC(16), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 0179c: v_pk_mul_f32 v[0:1], v[16:17], v[6:7] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 2, R_VSRC(18), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 017a4: v_pk_mul_f32 v[2:3], v[18:19], v[6:7] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 4, R_VSRC(20), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 017ac: v_pk_mul_f32 v[4:5], v[20:21], v[6:7] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 6, R_VSRC(22), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 017b4: v_pk_mul_f32 v[6:7], v[22:23], v[6:7] op_sel_hi:[1,0]
    G1250_V_LSHLREV_B32_E32 10, R_IMM(23), 36                                  ; 017bc: v_lshlrev_b32_e32 v10, 23, v36
    G1250_S_DELAY_ALU 0x112                                                    ; 017c0: s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
    G1250_V_CVT_SCALEF32_PK8_FP8_F32 8, R_VSRC(0), R_F1, R_IMM(0)              ; 017c4: v_cvt_scalef32_pk8_fp8_f32 v[8:9], v[0:7], 1.0
    G1250_V_SUB_NC_U32_E32 6, S_LIT32, 10, 0x7f000000                          ; 017cc: v_sub_nc_u32_e32 v6, 0x7f000000, v10
    G1250_S_WAIT_DSCNT 0x0                                                     ; 017d4: s_wait_dscnt 0x0
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 017d8: s_barrier_signal -1
    G1250_S_DELAY_ALU 0xc1                                                     ; 017dc: s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_3) | instid1(VALU_DEP_1)
    G1250_V_PK_MUL_F32 0, R_VSRC(24), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 017e0: v_pk_mul_f32 v[0:1], v[24:25], v[6:7] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 2, R_VSRC(26), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 017e8: v_pk_mul_f32 v[2:3], v[26:27], v[6:7] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 4, R_VSRC(28), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 017f0: v_pk_mul_f32 v[4:5], v[28:29], v[6:7] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 6, R_VSRC(30), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 017f8: v_pk_mul_f32 v[6:7], v[30:31], v[6:7] op_sel_hi:[1,0]
    G1250_V_CVT_SCALEF32_PK8_FP8_F32 10, R_VSRC(0), R_F1, R_IMM(0)             ; 01800: v_cvt_scalef32_pk8_fp8_f32 v[10:11], v[0:7], 1.0
    G1250_S_BARRIER_WAIT 0xffff                                                ; 01808: s_barrier_wait 0xffff
    G1250_S_WAIT_ALU 0xef9f                                                    ; 0180c: s_wait_alu depctr_va_vdst(14)
    G1250_BUFFER_STORE_B64 32, 152, 12, S_NULL, 0, M_OFFEN|M_FMT(1)|M_SCOPE_DEV
    G1250_S_WAIT_ALU 0xcf9f                                                    ; 0181c: s_wait_alu depctr_va_vdst(12)
    G1250_BUFFER_STORE_B64 34, 229, 12, S_NULL, 0, M_OFFEN|M_FMT(1)|M_SCOPE_DEV
    G1250_S_WAIT_ALU 0x6f9f                                                    ; 0182c: s_wait_alu depctr_va_vdst(6)
    G1250_BUFFER_STORE_B64 8, 230, 12, S_NULL, 0, M_OFFEN|M_FMT(1)|M_SCOPE_DEV
    G1250_S_WAIT_ALU 0xf9f                                                     ; 0183c: s_wait_alu depctr_va_vdst(0)
    G1250_BUFFER_STORE_B64 10, 231, 12, S_NULL, 0, M_OFFEN|M_FMT(1)|M_SCOPE_DEV
    G1250_DS_LOAD_B128 0, 237                                                  ; 0184c: ds_load_b128 v[0:3], v237
    G1250_S_WAIT_DSCNT 0x0                                                     ; 01854: s_wait_dscnt 0x0
    G1250_V_PERMLANEX16_B32 4, R_VSRC(0), 7, S_LIT32, V3_OPSEL(1), 0xfedcba98  ; 01858: v_permlanex16_b32 v4, v0, s7, 0xfedcba98 op_sel:[1,0]
    G1250_V_PERMLANEX16_B32 5, R_VSRC(1), 7, S_LIT32, V3_OPSEL(1), 0xfedcba98  ; 01864: v_permlanex16_b32 v5, v1, s7, 0xfedcba98 op_sel:[1,0]
    G1250_V_DUAL VOPD_MAX_NUM_F32, 1, R_VSRC(1), 1, VOPD_MAX_NUM_F32, 0, R_VSRC(0), 0 ; 01870: v_dual_max_num_f32 v1, v1, v1 :: v_dual_max_num_f32 v0, v0, v0
    G1250_V_PERMLANEX16_B32 6, R_VSRC(2), 7, S_LIT32, V3_OPSEL(1), 0xfedcba98  ; 01878: v_permlanex16_b32 v6, v2, s7, 0xfedcba98 op_sel:[1,0]
    G1250_S_DELAY_ALU 0x1b3                                                    ; 01884: s_delay_alu instid0(VALU_DEP_3) | instskip(SKIP_2) | instid1(VALU_DEP_3)
    G1250_V_DUAL VOPD_MAX_NUM_F32, 4, R_VSRC(4), 4, VOPD_MAX_NUM_F32, 5, R_VSRC(5), 5 ; 01888: v_dual_max_num_f32 v4, v4, v4 :: v_dual_max_num_f32 v5, v5, v5
    G1250_V_PERMLANEX16_B32 7, R_VSRC(3), 7, S_LIT32, V3_OPSEL(1), 0xfedcba98  ; 01890: v_permlanex16_b32 v7, v3, s7, 0xfedcba98 op_sel:[1,0]
    G1250_V_DUAL VOPD_MAX_NUM_F32, 3, R_VSRC(3), 3, VOPD_MAX_NUM_F32, 2, R_VSRC(2), 2 ; 0189c: v_dual_max_num_f32 v3, v3, v3 :: v_dual_max_num_f32 v2, v2, v2
    G1250_V_DUAL VOPD_MAX_NUM_F32, 0, R_VSRC(0), 4, VOPD_MAX_NUM_F32, 1, R_VSRC(1), 5 ; 018a4: v_dual_max_num_f32 v0, v0, v4 :: v_dual_max_num_f32 v1, v1, v5
    G1250_S_DELAY_ALU 0x113                                                    ; 018ac: s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)
    G1250_V_DUAL VOPD_MAX_NUM_F32, 4, R_VSRC(7), 7, VOPD_MAX_NUM_F32, 5, R_VSRC(6), 6 ; 018b0: v_dual_max_num_f32 v4, v7, v7 :: v_dual_max_num_f32 v5, v6, v6
    G1250_V_PK_MUL_F32 0, S_LIT32, R_VSRC(0), R_IMM(0), P_OPSEL_HI(6), 0x3b124925 ; 018b8: v_pk_mul_f32 v[0:1], 0x3b124925, v[0:1] op_sel_hi:[0,1]
    G1250_S_DELAY_ALU 0x112                                                    ; 018c4: s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
    G1250_V_DUAL VOPD_MAX_NUM_F32, 3, R_VSRC(3), 4, VOPD_MAX_NUM_F32, 2, R_VSRC(2), 5 ; 018c8: v_dual_max_num_f32 v3, v3, v4 :: v_dual_max_num_f32 v2, v2, v5
    G1250_V_BFE_U32 4, R_VSRC(0), R_IMM(23), R_IMM(8)                          ; 018d0: v_bfe_u32 v4, v0, 23, 8
    G1250_V_AND_B32_E32 0, S_LIT32, 0, 0x7fffff                                ; 018d8: v_and_b32_e32 v0, 0x7fffff, v0
    G1250_S_DELAY_ALU 0x3                                                      ; 018e0: s_delay_alu instid0(VALU_DEP_3)
    G1250_V_PK_MUL_F32 2, S_LIT32, R_VSRC(2), R_IMM(0), P_OPSEL_HI(6), 0x3b124925 ; 018e4: v_pk_mul_f32 v[2:3], 0x3b124925, v[2:3] op_sel_hi:[0,1]
    G1250_V_BFE_U32 5, R_VSRC(1), R_IMM(23), R_IMM(8)                          ; 018f0: v_bfe_u32 v5, v1, 23, 8
    G1250_V_AND_B32_E32 1, S_LIT32, 1, 0x7fffff                                ; 018f8: v_and_b32_e32 v1, 0x7fffff, v1
    G1250_V_CMP_GT_U32_E32 S_LIT32, 4, 0xfe                                    ; 01900: v_cmp_gt_u32_e32 vcc_lo, 0xfe, v4
    G1250_V_CMP_NE_U32_E64 0, R_IMM(0), R_VSRC(0), R_IMM(0)                    ; 01908: v_cmp_ne_u32_e64 s0, 0, v0
    G1250_V_BFE_U32 0, R_VSRC(2), R_IMM(23), R_IMM(8)                          ; 01910: v_bfe_u32 v0, v2, 23, 8
    G1250_V_CMP_GT_U32_E64 1, S_LIT32, R_VSRC(5), R_IMM(0), 0, 0xfe            ; 01918: v_cmp_gt_u32_e64 s1, 0xfe, v5
    G1250_V_CMP_NE_U32_E64 2, R_IMM(0), R_VSRC(1), R_IMM(0)                    ; 01924: v_cmp_ne_u32_e64 s2, 0, v1
    G1250_V_AND_B32_E32 1, S_LIT32, 2, 0x7fffff                                ; 0192c: v_and_b32_e32 v1, 0x7fffff, v2
    G1250_V_BFE_U32 15, R_VSRC(3), R_IMM(23), R_IMM(8)                         ; 01934: v_bfe_u32 v15, v3, 23, 8
    G1250_V_CMP_GT_U32_E64 3, S_LIT32, R_VSRC(0), R_IMM(0), 0, 0xfe            ; 0193c: v_cmp_gt_u32_e64 s3, 0xfe, v0
    G1250_V_AND_B32_E32 2, S_LIT32, 3, 0x7fffff                                ; 01948: v_and_b32_e32 v2, 0x7fffff, v3
    G1250_S_DELAY_ALU 0x214                                                    ; 01950: s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
    G1250_V_CMP_NE_U32_E64 4, R_IMM(0), R_VSRC(1), R_IMM(0)                    ; 01954: v_cmp_ne_u32_e64 s4, 0, v1
    G1250_V_CMP_GT_U32_E64 5, S_LIT32, R_VSRC(15), R_IMM(0), 0, 0xfe           ; 0195c: v_cmp_gt_u32_e64 s5, 0xfe, v15
    G1250_S_DELAY_ALU 0x3                                                      ; 01968: s_delay_alu instid0(VALU_DEP_3)
    G1250_V_CMP_NE_U32_E64 6, R_IMM(0), R_VSRC(2), R_IMM(0)                    ; 0196c: v_cmp_ne_u32_e64 s6, 0, v2
    G1250_S_AND_B32 S_VCC_LO, 0, S_VCC_LO                                      ; 01974: s_and_b32 vcc_lo, s0, vcc_lo
    G1250_S_AND_B32 0, 2, 1                                                    ; 01978: s_and_b32 s0, s2, s1
    G1250_S_WAIT_XCNT 0x0                                                      ; 0197c: s_wait_xcnt 0x0
    G1250_V_ADD_CO_CI_U32_E64 1, S_NULL, R_IMM(0), R_VSRC(4), S_VCC_LO         ; 01980: v_add_co_ci_u32_e64 v1, null, 0, v4, vcc_lo
    G1250_V_ADD_CO_CI_U32_E64 2, S_NULL, R_IMM(0), R_VSRC(5), 0                ; 01988: v_add_co_ci_u32_e64 v2, null, 0, v5, s0
    G1250_S_DELAY_ALU 0x112                                                    ; 01990: s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
    G1250_V_MAX_U32_E32 20, R_IMM(1), 1                                        ; 01994: v_max_u32_e32 v20, 1, v1
    G1250_V_MAX_U32_E32 21, R_IMM(1), 2                                        ; 01998: v_max_u32_e32 v21, 1, v2
    G1250_S_DELAY_ALU 0x122                                                    ; 0199c: s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)
    G1250_V_LSHLREV_B32_E32 1, R_IMM(23), 20                                   ; 019a0: v_lshlrev_b32_e32 v1, 23, v20
    G1250_S_AND_B32 S_VCC_LO, 4, 3                                             ; 019a4: s_and_b32 vcc_lo, s4, s3
    G1250_V_LSHLREV_B32_E32 2, R_IMM(23), 21                                   ; 019a8: v_lshlrev_b32_e32 v2, 23, v21
    G1250_V_ADD_CO_CI_U32_E64 0, S_NULL, R_IMM(0), R_VSRC(0), S_VCC_LO         ; 019ac: v_add_co_ci_u32_e64 v0, null, 0, v0, vcc_lo
    G1250_S_DELAY_ALU 0x193                                                    ; 019b4: s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)
    G1250_V_SUB_NC_U32_E32 6, S_LIT32, 1, 0x7f000000                           ; 019b8: v_sub_nc_u32_e32 v6, 0x7f000000, v1
    G1250_V_SUB_NC_U32_E32 14, S_LIT32, 2, 0x7f000000                          ; 019c0: v_sub_nc_u32_e32 v14, 0x7f000000, v2
    G1250_S_DELAY_ALU 0x193                                                    ; 019c8: s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)
    G1250_V_MAX_U32_E32 22, R_IMM(1), 0                                        ; 019cc: v_max_u32_e32 v22, 1, v0
    G1250_V_PK_MUL_F32 0, R_VSRC(68), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 019d0: v_pk_mul_f32 v[0:1], v[68:69], v[6:7] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 2, R_VSRC(70), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 019d8: v_pk_mul_f32 v[2:3], v[70:71], v[6:7] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 4, R_VSRC(40), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 019e0: v_pk_mul_f32 v[4:5], v[40:41], v[6:7] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 6, R_VSRC(42), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 019e8: v_pk_mul_f32 v[6:7], v[42:43], v[6:7] op_sel_hi:[1,0]
    G1250_V_LSHLREV_B32_E32 18, R_IMM(23), 22                                  ; 019f0: v_lshlrev_b32_e32 v18, 23, v22
    G1250_S_WAIT_ALU 0xff83                                                    ; 019f4: s_wait_alu depctr_vm_vsrc(0)
    G1250_V_PK_MUL_F32 8, R_VSRC(44), R_VSRC(14), R_IMM(0), P_OPSEL_HI(5)      ; 019f8: v_pk_mul_f32 v[8:9], v[44:45], v[14:15] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 10, R_VSRC(46), R_VSRC(14), R_IMM(0), P_OPSEL_HI(5)     ; 01a00: v_pk_mul_f32 v[10:11], v[46:47], v[14:15] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 12, R_VSRC(48), R_VSRC(14), R_IMM(0), P_OPSEL_HI(5)     ; 01a08: v_pk_mul_f32 v[12:13], v[48:49], v[14:15] op_sel_hi:[1,0]
    G1250_V_CVT_SCALEF32_PK8_FP8_F32 16, R_VSRC(0), R_F1, R_IMM(0)             ; 01a10: v_cvt_scalef32_pk8_fp8_f32 v[16:17], v[0:7], 1.0
    G1250_S_AND_B32 S_VCC_LO, 6, 5                                             ; 01a18: s_and_b32 vcc_lo, s6, s5
    G1250_S_DELAY_ALU 0x1b9                                                    ; 01a1c: s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_2) | instid1(VALU_DEP_3)
    G1250_V_ADD_CO_CI_U32_E64 0, S_NULL, R_IMM(0), R_VSRC(15), S_VCC_LO        ; 01a20: v_add_co_ci_u32_e64 v0, null, 0, v15, vcc_lo
    G1250_V_PK_MUL_F32 14, R_VSRC(50), R_VSRC(14), R_IMM(0), P_OPSEL_HI(5)     ; 01a28: v_pk_mul_f32 v[14:15], v[50:51], v[14:15] op_sel_hi:[1,0]
    G1250_V_SUB_NC_U32_E32 6, S_LIT32, 18, 0x7f000000                          ; 01a30: v_sub_nc_u32_e32 v6, 0x7f000000, v18
    G1250_V_MAX_U32_E32 23, R_IMM(1), 0                                        ; 01a38: v_max_u32_e32 v23, 1, v0
    G1250_S_DELAY_ALU 0x193                                                    ; 01a3c: s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)
    G1250_V_CVT_SCALEF32_PK8_FP8_F32 18, R_VSRC(8), R_F1, R_IMM(0)             ; 01a40: v_cvt_scalef32_pk8_fp8_f32 v[18:19], v[8:15], 1.0
    G1250_V_PK_MUL_F32 0, R_VSRC(52), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 01a48: v_pk_mul_f32 v[0:1], v[52:53], v[6:7] op_sel_hi:[1,0]
    G1250_S_WAIT_ALU 0x6f9f                                                    ; 01a50: s_wait_alu depctr_va_vdst(6)
    G1250_BUFFER_STORE_B64 16, 232, 12, S_NULL, 0, M_OFFEN|M_FMT(1)|M_SCOPE_DEV
    G1250_V_PK_MUL_F32 2, R_VSRC(54), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 01a60: v_pk_mul_f32 v[2:3], v[54:55], v[6:7] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 4, R_VSRC(56), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 01a68: v_pk_mul_f32 v[4:5], v[56:57], v[6:7] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 6, R_VSRC(58), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 01a70: v_pk_mul_f32 v[6:7], v[58:59], v[6:7] op_sel_hi:[1,0]
    G1250_V_LSHLREV_B32_E32 10, R_IMM(23), 23                                  ; 01a78: v_lshlrev_b32_e32 v10, 23, v23
    G1250_S_DELAY_ALU 0xc2                                                     ; 01a7c: s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_3) | instid1(VALU_DEP_1)
    G1250_V_CVT_SCALEF32_PK8_FP8_F32 8, R_VSRC(0), R_F1, R_IMM(0)              ; 01a80: v_cvt_scalef32_pk8_fp8_f32 v[8:9], v[0:7], 1.0
    G1250_S_WAIT_ALU 0x6f9f                                                    ; 01a88: s_wait_alu depctr_va_vdst(6)
    G1250_BUFFER_STORE_B64 18, 233, 12, S_NULL, 0, M_OFFEN|M_FMT(1)|M_SCOPE_DEV
    G1250_V_SUB_NC_U32_E32 6, S_LIT32, 10, 0x7f000000                          ; 01a98: v_sub_nc_u32_e32 v6, 0x7f000000, v10
    G1250_V_PK_MUL_F32 0, R_VSRC(60), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 01aa0: v_pk_mul_f32 v[0:1], v[60:61], v[6:7] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 2, R_VSRC(62), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 01aa8: v_pk_mul_f32 v[2:3], v[62:63], v[6:7] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 4, R_VSRC(64), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 01ab0: v_pk_mul_f32 v[4:5], v[64:65], v[6:7] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 6, R_VSRC(66), R_VSRC(6), R_IMM(0), P_OPSEL_HI(5)       ; 01ab8: v_pk_mul_f32 v[6:7], v[66:67], v[6:7] op_sel_hi:[1,0]
    G1250_S_WAIT_ALU 0x5f9f                                                    ; 01ac0: s_wait_alu depctr_va_vdst(5)
    G1250_BUFFER_STORE_B64 8, 234, 12, S_NULL, 0, M_OFFEN|M_FMT(1)|M_SCOPE_DEV
    G1250_S_WAIT_XCNT 0x0                                                      ; 01ad0: s_wait_xcnt 0x0
    G1250_S_WAIT_ALU 0xff83                                                    ; 01ad4: s_wait_alu depctr_vm_vsrc(0)
    G1250_V_CVT_SCALEF32_PK8_FP8_F32 8, R_VSRC(0), R_F1, R_IMM(0)              ; 01ad8: v_cvt_scalef32_pk8_fp8_f32 v[8:9], v[0:7], 1.0
    G1250_S_WAIT_ALU 0xf9f                                                     ; 01ae0: s_wait_alu depctr_va_vdst(0)
    G1250_BUFFER_STORE_B64 8, 235, 12, S_NULL, 0, M_OFFEN|M_FMT(1)|M_SCOPE_DEV
    G1250_S_WAIT_XCNT 0x0                                                      ; 01af0: s_wait_xcnt 0x0
    G1250_S_OR_B64 12, 8, S_LIT64, 0xfc00000000000000                          ; 01af4: s_or_b64 s[12:13], s[8:9], 0xfc00000000000000
    G1250_S_CLAUSE 0x7                                                         ; 01b00: s_clause 0x7
    G1250_BUFFER_STORE_B8 73, 238, 12, S_NULL, 0, M_OFFEN|M_FMT(1)|M_SCOPE_DEV
    G1250_BUFFER_STORE_B8 75, 240, 12, S_NULL, 0, M_OFFEN|M_FMT(1)|M_SCOPE_DEV
    G1250_BUFFER_STORE_B8 76, 241, 12, S_NULL, 0, M_OFFEN|M_FMT(1)|M_SCOPE_DEV
    G1250_BUFFER_STORE_B8 36, 244, 12, S_NULL, 0, M_OFFEN|M_FMT(1)|M_SCOPE_DEV
    G1250_BUFFER_STORE_B8 20, 239, 12, S_NULL, 0, M_OFFEN|M_FMT(1)|M_SCOPE_DEV
    G1250_BUFFER_STORE_B8 21, 242, 12, S_NULL, 0, M_OFFEN|M_FMT(1)|M_SCOPE_DEV
    G1250_BUFFER_STORE_B8 22, 243, 12, S_NULL, 0, M_OFFEN|M_FMT(1)|M_SCOPE_DEV
    G1250_BUFFER_STORE_B8 23, 245, 12, S_NULL, 0, M_OFFEN|M_FMT(1)|M_SCOPE_DEV
    G1250_S_WAIT_STORECNT 0
    G1250_S_BFE_U32 104, S_TTMP(8), S_LIT32, 0x50019
    G1250_S_LSHL_B32 105, S_TTMP(9), R_IMM(2)
    R4_S_ADD_CO_U32 104, 104, 105
    G1250_S_LSHL_B32 104, 104, R_IMM(2)
    G1250_S_MOV_B32 S_EXEC_LO, R_IMM(1)
    G1250_V_MOV_B32_E32 0, 98
    G1250_V_MOV_B32_E32 1, 104
    G1250_S_WAIT_ALU 0x0f9f
    G1250_GLOBAL_STORE_B32 1, 0, 96, 0, M_SCOPE_DEV
L_01b64:
    G1250_S_SENDMSG 0x3                                                        ; 01b64: s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
    G1250_S_ENDPGM                                                             ; 01b68: s_endpgm
