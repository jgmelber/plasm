; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ergo_moe_up_m16_n128_k512_df.asm - ergo_moe_up_m16_n128_k512_b2.asm for a down pass that starts without a barrier:
; device-scope output stores (4), a flag a wave. Written by gen/gen_moe_df.py, which describes the protocol.
%include "gfx1250_ext.inc"

    G1250_KERNEL_DESC_FULL 87264, 0, 96, 0xc00f000a, 0x00000384, 0x000001d0, 0x0408, 0x0000  ; lds, private, kernarg, rsrc1, rsrc2, rsrc3, code_props, preload

code_start:
    G1250_S_SETREG_IMM32_B32 HWREG(1, 25, 1), 0x1                              ; 00000: s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1
    G1250_S_MOV_B64 64, R_IMM(0)                                               ; 00008: s_mov_b64 s[64:65], 0
    G1250_V_NOP                                                                ; 0000c: v_nop
    G1250_GLOBAL_PREFETCH_B8 0, 0, 64, 0, M_SCOPE_SE                           ; 00010: global_prefetch_b8 v0, s[64:65] scope:SCOPE_SE
    G1250_S_SETREG_IMM32_B32 HWREG(26, 0, 2), 0x2                              ; 0001c: s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2
    G1250_S_LOAD_B128 96, 0, 80, S_NULL
    G1250_S_LOAD_B32 101, 0, 72, S_NULL
    G1250_S_WAIT_KMCNT 0
    G1250_S_LSHR_B32 104, S_TTMP(9), R_IMM(5)
    G1250_S_AND_B32 105, S_TTMP(9), R_IMM(31)
    G1250_S_MUL_I32 100, 105, 101
    R4_S_ADD_CO_U32 100, 100, 104
    G1250_V_MOV_B32_E32 64, R_IMM(0)                                           ; 00024: v_mov_b32_e32 v64, 0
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
    G1250_GLOBAL_LOAD_B32 1, 64, 4                                             ; 00064: global_load_b32 v1, v64, s[4:5]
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
    G1250_S_CBRANCH_VCCZ L_00e18                                               ; 000ec: s_cbranch_vccz 842
    G1250_S_LSHL_B32 34, 2, R_IMM(4)                                           ; 000f0: s_lshl_b32 s34, s2, 4
    G1250_S_BFE_U32 46, S_TTMP(8), S_LIT32, 0x50019                            ; 000f4: s_bfe_u32 s46, ttmp8, 0x50019
    G1250_S_MOV_B32 28, R_IMM(2)                                               ; 000fc: s_mov_b32 s28, 2
    G1250_S_LSHL_B32 26, 33, R_IMM(3)                                          ; 00100: s_lshl_b32 s26, s33, 3
    G1250_S_LSHL_B32 60, 33, R_IMM(2)                                          ; 00104: s_lshl_b32 s60, s33, 2
    G1250_S_MOV_B32 63, 57                                                     ; 00108: s_mov_b32 s63, s57
    G1250_S_MOV_B32 29, S_LIT32, 0x10000                                       ; 0010c: s_mov_b32 s29, 0x10000
    G1250_S_MOV_B32 24, 57                                                     ; 00114: s_mov_b32 s24, s57
    G1250_S_MOV_B32 25, 57                                                     ; 00118: s_mov_b32 s25, s57
    G1250_S_MOV_B32 30, 57                                                     ; 0011c: s_mov_b32 s30, s57
    G1250_S_MOV_B32 31, 57                                                     ; 00120: s_mov_b32 s31, s57
    G1250_S_LSHL_B32 76, 46, R_IMM(5)                                          ; 00124: s_lshl_b32 s76, s46, 5
    G1250_S_ASHR_I32 35, 34, R_IMM(31)                                         ; 00128: s_ashr_i32 s35, s34, 31
    G1250_S_AND_B32 3, 76, R_IMM(32)                                           ; 0012c: s_and_b32 s3, s76, 32
    G1250_S_LSHL_B64 4, 34, R_IMM(2)                                           ; 00130: s_lshl_b64 s[4:5], s[34:35], 2
    G1250_S_ASHR_I32 27, 26, R_IMM(31)                                         ; 00134: s_ashr_i32 s27, s26, 31
    G1250_S_SUB_CO_I32 6, S_LIT32, 26, 0x100                                   ; 00138: s_sub_co_i32 s6, 0x100, s26
    G1250_S_LSHL_B64 64, 26, R_IMM(16)                                         ; 00140: s_lshl_b64 s[64:65], s[26:27], 16
    G1250_S_MAX_I32 27, 6, R_IMM(0)                                            ; 00144: s_max_i32 s27, s6, 0
    G1250_S_MOV_B32 40, R_IMM(8)                                               ; 00148: s_mov_b32 s40, 8
    G1250_S_MOVK_I32 41, 0x2000                                                ; 0014c: s_movk_i32 s41, 0x2000
    G1250_S_BREV_B32 37, R_IMM(4)                                              ; 00150: s_brev_b32 s37, 4
    G1250_S_MOV_B32 36, S_LIT32, 0x7900000                                     ; 00154: s_mov_b32 s36, 0x7900000
    G1250_S_MOV_B32 42, 57                                                     ; 0015c: s_mov_b32 s42, s57
    G1250_S_MOV_B32 43, 57                                                     ; 00160: s_mov_b32 s43, s57
    G1250_S_MOV_B32 67, 57                                                     ; 00164: s_mov_b32 s67, s57
    G1250_S_MOV_B32 44, S_LIT32, 0x7500000                                     ; 00168: s_mov_b32 s44, 0x7500000
    G1250_S_MOV_B32 48, 52                                                     ; 00170: s_mov_b32 s48, s52
    G1250_V_AND_B32_E32 90, R_IMM(15), 0                                       ; 00174: v_and_b32_e32 v90, 15, v0
    G1250_S_MOV_B32 50, 57                                                     ; 00178: s_mov_b32 s50, s57
    G1250_V_MOV_B32_E32 1, 2                                                   ; 0017c: v_mov_b32_e32 v1, s2
    G1250_S_MOV_B32 51, 57                                                     ; 00180: s_mov_b32 s51, s57
    G1250_V_MOV_B32_E32 8, 3                                                   ; 00184: v_mov_b32_e32 v8, s3
    G1250_S_MOV_B32 77, R_IMM(1)                                               ; 00188: s_mov_b32 s77, 1
    G1250_V_OR_B32_E32 2, 34, 90                                               ; 0018c: v_or_b32_e32 v2, s34, v90
    G1250_V_AND_B32_E32 93, R_IMM(31), 0                                       ; 00190: v_and_b32_e32 v93, 31, v0
    G1250_V_DUAL3 VOPD3_MOV_B32, 65, R_VSRC(64), 0, 0, VOPD3_BITOP2_B32, 91, R_IMM(16), 0, 64 ; 00194: v_dual_mov_b32 v65, v64 :: v_dual_bitop2_b32 v91, 16, v0 bitop3:0x40
    G1250_V_DUAL VOPD_MOV_B32, 66, R_VSRC(64), 0, VOPD_MOV_B32, 67, R_VSRC(64), 0 ; 001a0: v_dual_mov_b32 v66, v64 :: v_dual_mov_b32 v67, v64
    G1250_V_DUAL VOPD_MOV_B32, 68, R_VSRC(64), 0, VOPD_MOV_B32, 69, R_VSRC(64), 0 ; 001a8: v_dual_mov_b32 v68, v64 :: v_dual_mov_b32 v69, v64
    G1250_V_MOV_B32_E32 70, R_VSRC(64)                                         ; 001b0: v_mov_b32_e32 v70, v64
    G1250_S_MOV_B32 45, 37                                                     ; 001b4: s_mov_b32 s45, s37
    G1250_S_MOV_B32 49, 41                                                     ; 001b8: s_mov_b32 s49, s41
    G1250_V_DUAL VOPD_MOV_B32, 71, R_VSRC(64), 0, VOPD_MOV_B32, 72, R_VSRC(64), 0 ; 001bc: v_dual_mov_b32 v71, v64 :: v_dual_mov_b32 v72, v64
    G1250_V_DUAL VOPD_MOV_B32, 73, R_VSRC(64), 0, VOPD_MOV_B32, 74, R_VSRC(64), 0 ; 001c4: v_dual_mov_b32 v73, v64 :: v_dual_mov_b32 v74, v64
    G1250_V_DUAL VOPD_MOV_B32, 75, R_VSRC(64), 0, VOPD_MOV_B32, 76, R_VSRC(64), 0 ; 001cc: v_dual_mov_b32 v75, v64 :: v_dual_mov_b32 v76, v64
    G1250_V_DUAL VOPD_MOV_B32, 77, R_VSRC(64), 0, VOPD_MOV_B32, 78, R_VSRC(64), 0 ; 001d4: v_dual_mov_b32 v77, v64 :: v_dual_mov_b32 v78, v64
    G1250_V_DUAL3 VOPD3_MOV_B32, 79, R_VSRC(64), 0, 0, VOPD3_LSHLREV_B32, 95, R_IMM(4), 90, 0 ; 001dc: v_dual_mov_b32 v79, v64 :: v_dual_lshlrev_b32 v95, 4, v90
    G1250_V_DUAL3 VOPD3_LSHLREV_B32, 10, R_IMM(4), 93, 0, VOPD3_LSHLREV_B32, 96, R_IMM(9), 90, 0 ; 001e8: v_dual_lshlrev_b32 v10, 4, v93 :: v_dual_lshlrev_b32 v96, 9, v90
    G1250_V_DUAL3 VOPD3_LSHLREV_B32, 92, R_IMM(2), 90, 0, VOPD3_LSHLREV_B32, 0, R_IMM(6), 91, 0 ; 001f4: v_dual_lshlrev_b32 v92, 2, v90 :: v_dual_lshlrev_b32 v0, 6, v91
    G1250_S_DELAY_ALU 0x123                                                    ; 00200: s_delay_alu instid0(VALU_DEP_3) | instskip(SKIP_1) | instid1(VALU_DEP_2)
    G1250_V_ADD3_U32 97, S_LIT32, R_IMM(0), R_VSRC(95), 0, 0x152e0             ; 00204: v_add3_u32 v97, 0x152e0, 0, v95
    G1250_S_LOAD_B512 8, 0, 0, S_NULL, M_NV                                    ; 00210: s_load_b512 s[8:23], s[0:1], 0x0 nv
    G1250_V_LSHL_OR_B32 94, 3, R_IMM(1), R_VSRC(0)                             ; 00218: v_lshl_or_b32 v94, s3, 1, v0
    G1250_S_WAIT_KMCNT 0x0                                                     ; 00220: s_wait_kmcnt 0x0
    G1250_S_ADD_NC_U64 0, 22, 4                                                ; 00224: s_add_nc_u64 s[0:1], s[22:23], s[4:5]
    G1250_S_BITSET1_B32 13, R_IMM(31)                                          ; 00228: s_bitset1_b32 s13, 31
    G1250_S_MOV_B32 58, 12                                                     ; 0022c: s_mov_b32 s58, s12
    G1250_S_ADD_NC_U64 68, 12, S_LIT32, 0x200                                  ; 00230: s_add_nc_u64 s[68:69], s[12:13], 0x200
    G1250_S_WAIT_ALU 0xef9f                                                    ; 00238: s_wait_alu depctr_va_vdst(14)
    G1250_GLOBAL_LOAD_B32 9, 2, 22, 0, M_SCALE_OFFSET                          ; 0023c: global_load_b32 v9, v2, s[22:23] scale_offset
    G1250_GLOBAL_LOAD_B32 11, 1, 20, 0, M_SCALE_OFFSET                         ; 00248: global_load_b32 v11, v1, s[20:21] scale_offset
    G1250_S_WAIT_ALU 0xf83                                                     ; 00254: s_wait_alu depctr_va_vdst(0) depctr_vm_vsrc(0)
    G1250_S_CLAUSE 0x1                                                         ; 00258: s_clause 0x1
    G1250_GLOBAL_LOAD_B128 0, 8, 0, 16                                         ; 0025c: global_load_b128 v[0:3], v8, s[0:1] offset:16
    G1250_GLOBAL_LOAD_B128 4, 8, 0                                             ; 00268: global_load_b128 v[4:7], v8, s[0:1]
    G1250_S_WAIT_LOADCNT 0x3                                                   ; 00274: s_wait_loadcnt 0x3
    G1250_S_WAIT_XCNT 0x0                                                      ; 00278: s_wait_xcnt 0x0
    G1250_S_WAIT_ALU 0xff83                                                    ; 0027c: s_wait_alu depctr_vm_vsrc(0)
    G1250_V_MAX_I32_E32 8, R_IMM(0), 9                                         ; 00280: v_max_i32_e32 v8, 0, v9
    G1250_S_WAIT_LOADCNT 0x2                                                   ; 00284: s_wait_loadcnt 0x2
    G1250_V_READFIRSTLANE_B32 38, R_VSRC(11)                                   ; 00288: v_readfirstlane_b32 s38, v11
    G1250_S_WAIT_LOADCNT 0x1                                                   ; 0028c: s_wait_loadcnt 0x1
    G1250_V_CMP_GT_I32_E32 R_IMM(0), 0                                         ; 00290: v_cmp_gt_i32_e32 vcc_lo, 0, v0
    G1250_S_WAIT_LOADCNT 0x0                                                   ; 00294: s_wait_loadcnt 0x0
    G1250_V_CMP_GT_I32_E64 0, R_IMM(0), R_VSRC(4), R_IMM(0)                    ; 00298: v_cmp_gt_i32_e64 s0, 0, v4
    G1250_V_CMP_GT_I32_E64 1, R_IMM(0), R_VSRC(5), R_IMM(0)                    ; 002a0: v_cmp_gt_i32_e64 s1, 0, v5
    G1250_V_LSHLREV_B32_E32 8, R_IMM(8), 8                                     ; 002a8: v_lshlrev_b32_e32 v8, 8, v8
    G1250_V_CMP_GT_I32_E64 2, R_IMM(0), R_VSRC(6), R_IMM(0)                    ; 002ac: v_cmp_gt_i32_e64 s2, 0, v6
    G1250_V_CMP_GT_I32_E64 3, R_IMM(0), R_VSRC(7), R_IMM(0)                    ; 002b4: v_cmp_gt_i32_e64 s3, 0, v7
    G1250_V_CMP_GT_I32_E64 4, R_IMM(0), R_VSRC(1), R_IMM(0)                    ; 002bc: v_cmp_gt_i32_e64 s4, 0, v1
    G1250_V_CMP_GT_I32_E64 5, R_IMM(0), R_VSRC(2), R_IMM(0)                    ; 002c4: v_cmp_gt_i32_e64 s5, 0, v2
    G1250_V_ASHRREV_I32_E32 9, R_IMM(31), 8                                    ; 002cc: v_ashrrev_i32_e32 v9, 31, v8
    G1250_V_CMP_GT_I32_E64 6, R_IMM(0), R_VSRC(3), R_IMM(0)                    ; 002d0: v_cmp_gt_i32_e64 s6, 0, v3
    G1250_V_CNDMASK_B32_E64 80, R_VSRC(4), 7, 0                                ; 002d8: v_cndmask_b32_e64 v80, v4, s7, s0
    G1250_V_CNDMASK_B32_E64 81, R_VSRC(5), 7, 1                                ; 002e0: v_cndmask_b32_e64 v81, v5, s7, s1
    G1250_V_CNDMASK_B32_E64 82, R_VSRC(6), 7, 2                                ; 002e8: v_cndmask_b32_e64 v82, v6, s7, s2
    G1250_V_ADD_NC_U64_E32 4, 14, 8                                            ; 002f0: v_add_nc_u64_e32 v[4:5], s[14:15], v[8:9]
    G1250_V_CNDMASK_B32_E64 83, R_VSRC(7), 7, 3                                ; 002f4: v_cndmask_b32_e64 v83, v7, s7, s3
    G1250_V_CNDMASK_B32_E64 84, R_VSRC(0), 7, S_VCC_LO                         ; 002fc: v_cndmask_b32_e64 v84, v0, s7, vcc_lo
    G1250_V_CNDMASK_B32_E64 85, R_VSRC(1), 7, 4                                ; 00304: v_cndmask_b32_e64 v85, v1, s7, s4
    G1250_V_CNDMASK_B32_E64 86, R_VSRC(2), 7, 5                                ; 0030c: v_cndmask_b32_e64 v86, v2, s7, s5
    G1250_V_ADD_NC_U64_E32 88, R_IMM(16), 4                                    ; 00314: v_add_nc_u64_e32 v[88:89], 16, v[4:5]
    G1250_V_CNDMASK_B32_E64 87, R_VSRC(3), 7, 6                                ; 00318: v_cndmask_b32_e64 v87, v3, s7, s6
    G1250_V_READFIRSTLANE_B32 0, R_VSRC(80)                                    ; 00320: v_readfirstlane_b32 s0, v80
    G1250_V_READFIRSTLANE_B32 1, R_VSRC(81)                                    ; 00324: v_readfirstlane_b32 s1, v81
    G1250_V_READFIRSTLANE_B32 2, R_VSRC(82)                                    ; 00328: v_readfirstlane_b32 s2, v82
    G1250_V_READFIRSTLANE_B32 3, R_VSRC(83)                                    ; 0032c: v_readfirstlane_b32 s3, v83
    G1250_V_READFIRSTLANE_B32 20, R_VSRC(84)                                   ; 00330: v_readfirstlane_b32 s20, v84
    G1250_V_READFIRSTLANE_B32 21, R_VSRC(85)                                   ; 00334: v_readfirstlane_b32 s21, v85
    G1250_V_READFIRSTLANE_B32 22, R_VSRC(86)                                   ; 00338: v_readfirstlane_b32 s22, v86
    G1250_V_READFIRSTLANE_B32 23, R_VSRC(87)                                   ; 0033c: v_readfirstlane_b32 s23, v87
    G1250_S_ASHR_I32 39, 38, R_IMM(31)                                         ; 00340: s_ashr_i32 s39, s38, 31
    G1250_S_DELAY_ALU 0x9                                                      ; 00344: s_delay_alu instid0(SALU_CYCLE_1)
    G1250_S_LSHL_B64 4, 38, R_IMM(24)                                          ; 00348: s_lshl_b64 s[4:5], s[38:39], 24
    G1250_S_LSHL_B64 38, 38, R_IMM(20)                                         ; 0034c: s_lshl_b64 s[38:39], s[38:39], 20
    G1250_S_ADD_NC_U64 16, 16, 4                                               ; 00350: s_add_nc_u64 s[16:17], s[16:17], s[4:5]
    G1250_S_ADD_NC_U64 4, 18, 38                                               ; 00354: s_add_nc_u64 s[4:5], s[18:19], s[38:39]
    G1250_S_BITSET1_B32 17, R_IMM(31)                                          ; 00358: s_bitset1_b32 s17, 31
    G1250_S_BITSET1_B32 5, R_IMM(31)                                           ; 0035c: s_bitset1_b32 s5, 31
    G1250_S_CMP_GT_I32 26, R_NEG(1)                                            ; 00360: s_cmp_gt_i32 s26, -1
    G1250_S_ADD_NC_U64 18, 16, 64                                              ; 00364: s_add_nc_u64 s[18:19], s[16:17], s[64:65]
    G1250_S_CSELECT_B32 6, 27, R_IMM(0)                                        ; 00368: s_cselect_b32 s6, s27, 0
    G1250_S_AND_B32 12, 46, R_IMM(3)                                           ; 0036c: s_and_b32 s12, s46, 3
    G1250_S_ADD_NC_U64 70, 16, S_LIT32, 0x1000                                 ; 00370: s_add_nc_u64 s[70:71], s[16:17], 0x1000
    G1250_S_LSHL_B32 16, 12, R_IMM(1)                                          ; 00378: s_lshl_b32 s16, s12, 1
    G1250_S_LSHL_B32 62, 12, R_IMM(17)                                         ; 0037c: s_lshl_b32 s62, s12, 17
    G1250_S_LSHL_B32 66, 12, R_IMM(13)                                         ; 00380: s_lshl_b32 s66, s12, 13
    G1250_S_SUB_CO_I32 6, 6, 16                                                ; 00384: s_sub_co_i32 s6, s6, s16
    G1250_S_ADD_NC_U64 54, 18, 62                                              ; 00388: s_add_nc_u64 s[54:55], s[18:19], s[62:63]
    G1250_S_MAX_I32 6, 6, R_IMM(0)                                             ; 0038c: s_max_i32 s6, s6, 0
    G1250_S_MOV_B32 53, 66                                                     ; 00390: s_mov_b32 s53, s66
    G1250_S_LSHL_B32 16, 6, R_IMM(16)                                          ; 00394: s_lshl_b32 s16, s6, 16
    G1250_S_LSHR_B32 6, 6, R_IMM(16)                                           ; 00398: s_lshr_b32 s6, s6, 16
    G1250_S_OR_B32 26, 16, R_IMM(1)                                            ; 0039c: s_or_b32 s26, s16, 1
    G1250_S_OR_B32 27, 6, S_LIT32, 0x10000000                                  ; 003a0: s_or_b32 s27, s6, 0x10000000
    G1250_S_BITCMP0_B32 46, R_IMM(1)                                           ; 003a8: s_bitcmp0_b32 s46, 1
    G1250_TENSOR_LOAD_TO_LDS 52, 24                                            ; 003ac: tensor_load_to_lds s[52:55], s[24:31]
    G1250_V_OR_B32_E32 0, 12, 91                                               ; 003b8: v_or_b32_e32 v0, s12, v91
    G1250_S_DELAY_ALU 0x1                                                      ; 003bc: s_delay_alu instid0(VALU_DEP_1)
    G1250_V_CMP_EQ_U32_E32 R_IMM(0), 0                                         ; 003c0: v_cmp_eq_u32_e32 vcc_lo, 0, v0
    G1250_V_CNDMASK_B32_E32 0, S_LIT32, 97, 0x7fffffff                         ; 003c4: v_cndmask_b32_e32 v0, 0x7fffffff, v97, vcc_lo
    G1250_S_CSELECT_B32 79, R_NEG(1), R_IMM(0)                                 ; 003cc: s_cselect_b32 s79, -1, 0
    G1250_S_BFE_U32 6, 46, S_LIT32, 0x10001                                    ; 003d0: s_bfe_u32 s6, s46, 0x10001
    G1250_S_AND_B32 59, 13, S_LIT32, 0xc1ffffff                                ; 003d8: s_and_b32 s59, s13, 0xc1ffffff
    G1250_S_XOR_B32 56, 6, S_LIT32, 0xc0000001                                 ; 003e0: s_xor_b32 s56, s6, 0xc0000001
    G1250_S_AND_B32 78, 46, R_IMM(1)                                           ; 003e8: s_and_b32 s78, s46, 1
    G1250_S_MOV_B64 16, 56                                                     ; 003ec: s_mov_b64 s[16:17], s[56:57]
    G1250_S_MOV_B64 18, 58                                                     ; 003f0: s_mov_b64 s[18:19], s[58:59]
    G1250_S_LSHL_B32 38, 7, R_IMM(16)                                          ; 003f4: s_lshl_b32 s38, s7, 16
    G1250_S_LSHR_B32 6, 7, R_IMM(16)                                           ; 003f8: s_lshr_b32 s6, s7, 16
    G1250_S_MUL_I32 80, 78, S_LIT32, 0x1080                                    ; 003fc: s_mul_i32 s80, s78, 0x1080
    G1250_S_OR_B32 39, 6, S_LIT32, 0x2000000                                   ; 00404: s_or_b32 s39, s6, 0x2000000
    G1250_S_ASHR_I32 61, 60, R_IMM(31)                                         ; 0040c: s_ashr_i32 s61, s60, 31
    G1250_S_SUB_CO_I32 6, S_LIT32, 60, 0x80                                    ; 00410: s_sub_co_i32 s6, 0x80, s60
    G1250_S_LSHL_B64 72, 60, R_IMM(13)                                         ; 00418: s_lshl_b64 s[72:73], s[60:61], 13
    G1250_S_MAX_I32 6, 6, R_IMM(0)                                             ; 0041c: s_max_i32 s6, s6, 0
    G1250_S_ADD_NC_U64 74, 4, S_LIT32, 0x200                                   ; 00420: s_add_nc_u64 s[74:75], s[4:5], 0x200
    G1250_S_MUL_I32 81, 12, S_LIT32, 0x220                                     ; 00428: s_mul_i32 s81, s12, 0x220
    G1250_S_ADD_NC_U64 4, 4, 72                                                ; 00430: s_add_nc_u64 s[4:5], s[4:5], s[72:73]
    G1250_S_MOV_B64 58, 68                                                     ; 00434: s_mov_b64 s[58:59], s[68:69]
    G1250_S_ADD_NC_U64 54, 4, 66                                               ; 00438: s_add_nc_u64 s[54:55], s[4:5], s[66:67]
    G1250_S_ADD_CO_I32 17, 80, S_LIT32, 0x10000                                ; 0043c: s_add_co_i32 s17, s80, 0x10000
    G1250_S_CMP_GT_I32 60, R_NEG(1)                                            ; 00444: s_cmp_gt_i32 s60, -1
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 00448: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS_D4 16, 36, 0, 20                                  ; 0044c: tensor_load_to_lds s[16:19], s[36:43], s[0:3], s[20:23]
    G1250_S_CSELECT_B32 0, 6, R_IMM(0)                                         ; 00458: s_cselect_b32 s0, s6, 0
    G1250_S_LSHL_B32 1, 46, R_IMM(8)                                           ; 0045c: s_lshl_b32 s1, s46, 8
    G1250_S_ADD_CO_I32 53, 81, S_LIT32, 0x141f0                                ; 00460: s_add_co_i32 s53, s81, 0x141f0
    G1250_V_AND_OR_B32 99, S_LIT32, 1, R_VSRC(94), 0, 0x200                    ; 00468: v_and_or_b32 v99, 0x200, s1, v94
    G1250_S_DELAY_ALU 0xa1                                                     ; 00474: s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)
    G1250_V_LSHRREV_B32_E32 1, R_IMM(4), 99                                    ; 00478: v_lshrrev_b32_e32 v1, 4, v99
    G1250_S_LSHL_B32 1, 46, R_IMM(12)                                          ; 0047c: s_lshl_b32 s1, s46, 12
    G1250_V_AND_B32_E32 100, S_LIT32, 1, 0x60                                  ; 00480: v_and_b32_e32 v100, 0x60, v1
    G1250_S_AND_B32 1, 1, S_LIT32, 0x3000                                      ; 00488: s_and_b32 s1, s1, 0x3000
    G1250_S_SUB_CO_I32 0, 0, 12                                                ; 00490: s_sub_co_i32 s0, s0, s12
    G1250_V_ADD3_U32 98, R_IMM(0), 1, R_VSRC(10)                               ; 00494: v_add3_u32 v98, 0, s1, v10
    G1250_S_MAX_I32 0, 0, R_IMM(0)                                             ; 0049c: s_max_i32 s0, s0, 0
    G1250_S_DELAY_ALU 0x4a9                                                    ; 004a0: s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)
    G1250_S_LSHL_B32 46, 0, R_IMM(16)                                          ; 004a4: s_lshl_b32 s46, s0, 16
    G1250_S_LSHR_B32 0, 0, R_IMM(16)                                           ; 004a8: s_lshr_b32 s0, s0, 16
    G1250_S_OR_B32 47, 0, S_LIT32, 0x2000000                                   ; 004ac: s_or_b32 s47, s0, 0x2000000
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 004b4: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS 52, 44                                            ; 004b8: tensor_load_to_lds s[52:55], s[44:51]
    G1250_S_WAIT_ALU 0x4f9f                                                    ; 004c4: s_wait_alu depctr_va_vdst(4)
    G1250_GLOBAL_LOAD_ASYNC_TO_LDS_B128 0, 8, 14                               ; 004c8: global_load_async_to_lds_b128 v0, v8, s[14:15]
    G1250_S_WAIT_XCNT 0x0                                                      ; plasm: xcnt WAR fix
L_004d4:
    G1250_S_ADD_NC_U64 0, 70, 64                                               ; 004d4: s_add_nc_u64 s[0:1], s[70:71], s[64:65]
    G1250_S_AND_B32 16, 77, R_IMM(1)                                           ; 004d8: s_and_b32 s16, s77, 1
    G1250_S_ADD_NC_U64 54, 0, 62                                               ; 004dc: s_add_nc_u64 s[54:55], s[0:1], s[62:63]
    G1250_S_LSHL_B32 0, 16, R_IMM(15)                                          ; 004e0: s_lshl_b32 s0, s16, 15
    G1250_S_ADD_NC_U64 12, 74, 72                                              ; 004e4: s_add_nc_u64 s[12:13], s[74:75], s[72:73]
    G1250_S_ADD_CO_I32 53, 66, 0                                               ; 004e8: s_add_co_i32 s53, s66, s0
    G1250_S_ADD_CO_I32 17, 77, R_NEG(1)                                        ; 004ec: s_add_co_i32 s17, s77, -1
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 004f0: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS 52, 24                                            ; 004f4: tensor_load_to_lds s[52:55], s[24:31]
    G1250_V_READFIRSTLANE_B32 0, R_VSRC(80)                                    ; 00500: v_readfirstlane_b32 s0, v80
    G1250_V_READFIRSTLANE_B32 1, R_VSRC(81)                                    ; 00504: v_readfirstlane_b32 s1, v81
    G1250_V_READFIRSTLANE_B32 2, R_VSRC(82)                                    ; 00508: v_readfirstlane_b32 s2, v82
    G1250_V_READFIRSTLANE_B32 3, R_VSRC(83)                                    ; 0050c: v_readfirstlane_b32 s3, v83
    G1250_V_READFIRSTLANE_B32 4, R_VSRC(84)                                    ; 00510: v_readfirstlane_b32 s4, v84
    G1250_V_READFIRSTLANE_B32 5, R_VSRC(85)                                    ; 00514: v_readfirstlane_b32 s5, v85
    G1250_V_READFIRSTLANE_B32 6, R_VSRC(86)                                    ; 00518: v_readfirstlane_b32 s6, v86
    G1250_V_READFIRSTLANE_B32 7, R_VSRC(87)                                    ; 0051c: v_readfirstlane_b32 s7, v87
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 00520: s_barrier_signal -1
    G1250_S_LSHL_B32 18, 16, R_IMM(8)                                          ; 00524: s_lshl_b32 s18, s16, 8
    G1250_S_LSHL_B32 14, 16, R_IMM(13)                                         ; 00528: s_lshl_b32 s14, s16, 13
    G1250_S_ADD_NC_U64 54, 12, 66                                              ; 0052c: s_add_nc_u64 s[54:55], s[12:13], s[66:67]
    G1250_S_ADD_CO_I32 12, 14, S_LIT32, 0x10000                                ; 00530: s_add_co_i32 s12, s14, 0x10000
    G1250_S_ADD_NC_U64 70, 70, S_LIT32, 0x1000                                 ; 00538: s_add_nc_u64 s[70:71], s[70:71], 0x1000
    G1250_S_ADD_CO_I32 19, 12, 18                                              ; 00540: s_add_co_i32 s19, s12, s18
    G1250_S_AND_B32 12, 79, S_EXEC_LO                                          ; 00544: s_and_b32 s12, s79, exec_lo
    G1250_S_CSELECT_B32 56, S_LIT32, R_FN2, 0xc0000001                         ; 00548: s_cselect_b32 s56, 0xc0000001, -2.0
    G1250_S_AND_B32 59, 69, S_LIT32, 0xc1ffffff                                ; 00550: s_and_b32 s59, s69, 0xc1ffffff
    G1250_S_LSHL_B32 20, 16, R_IMM(11)                                         ; 00558: s_lshl_b32 s20, s16, 11
    G1250_S_MOV_B64 12, 56                                                     ; 0055c: s_mov_b64 s[12:13], s[56:57]
    G1250_S_MOV_B64 14, 58                                                     ; 00560: s_mov_b64 s[14:15], s[58:59]
    G1250_S_LSHL_B32 16, 16, R_IMM(7)                                          ; 00564: s_lshl_b32 s16, s16, 7
    G1250_S_ADD_CO_I32 20, 20, S_LIT32, 0x141f0                                ; 00568: s_add_co_i32 s20, s20, 0x141f0
    G1250_S_AND_B32 17, 17, R_IMM(1)                                           ; 00570: s_and_b32 s17, s17, 1
    G1250_S_ADD_CO_I32 16, 20, 16                                              ; 00574: s_add_co_i32 s16, s20, s16
    G1250_S_LSHL_B32 20, 17, R_IMM(13)                                         ; 00578: s_lshl_b32 s20, s17, 13
    G1250_S_WAIT_ALU 0xff83                                                    ; 0057c: s_wait_alu depctr_vm_vsrc(0)
    G1250_V_ADD_NC_U32_E32 0, 18, 97                                           ; 00580: v_add_nc_u32_e32 v0, s18, v97
    G1250_V_LSHL_ADD_U32 1, 17, R_IMM(15), R_VSRC(98)                          ; 00584: v_lshl_add_u32 v1, s17, 15, v98
    G1250_S_DELAY_ALU 0x2                                                      ; 0058c: s_delay_alu instid0(VALU_DEP_2)
    G1250_V_CNDMASK_B32_E32 0, S_LIT32, 0, 0x7fffffff                          ; 00590: v_cndmask_b32_e32 v0, 0x7fffffff, v0, vcc_lo
    G1250_S_ADD_CO_I32 53, 16, 81                                              ; 00598: s_add_co_i32 s53, s16, s81
    G1250_S_LSHL_B32 16, 17, R_IMM(8)                                          ; 0059c: s_lshl_b32 s16, s17, 8
    G1250_S_ADD_CO_I32 18, 20, S_LIT32, 0x10000                                ; 005a0: s_add_co_i32 s18, s20, 0x10000
    G1250_S_BARRIER_WAIT 0xffff                                                ; 005a8: s_barrier_wait 0xffff
    G1250_S_LSHL_B32 20, 17, R_IMM(11)                                         ; 005ac: s_lshl_b32 s20, s17, 11
    G1250_S_LSHL_B32 17, 17, R_IMM(7)                                          ; 005b0: s_lshl_b32 s17, s17, 7
    G1250_S_ADD_CO_I32 20, 20, S_LIT32, 0x141f0                                ; 005b4: s_add_co_i32 s20, s20, 0x141f0
    G1250_S_ADD_NC_U64 74, 74, S_LIT32, 0x200                                  ; 005bc: s_add_nc_u64 s[74:75], s[74:75], 0x200
    G1250_S_ADD_CO_I32 77, 77, R_IMM(1)                                        ; 005c4: s_add_co_i32 s77, s77, 1
    G1250_S_MOV_B32 59, 69                                                     ; 005c8: s_mov_b32 s59, s69
    G1250_V_ADD_NC_U32_E32 2, 16, 97                                           ; 005cc: v_add_nc_u32_e32 v2, s16, v97
    G1250_V_ADD3_U32 3, 18, 16, R_VSRC(96)                                     ; 005d0: v_add3_u32 v3, s18, s16, v96
    G1250_V_ADD3_U32 4, 20, 17, R_VSRC(99)                                     ; 005d8: v_add3_u32 v4, s20, s17, v99
    G1250_S_DELAY_ALU 0x112                                                    ; 005e0: s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
    G1250_V_ADD3_U32 12, R_VSRC(3), R_VSRC(91), R_VSRC(95)                     ; 005e4: v_add3_u32 v12, v3, v91, v95
    G1250_V_ADD3_U32 101, R_VSRC(4), R_VSRC(92), R_VSRC(100)                   ; 005ec: v_add3_u32 v101, v4, v92, v100
    G1250_S_ADD_CO_I32 13, 19, 80                                              ; 005f4: s_add_co_i32 s13, s19, s80
    G1250_S_ADD_NC_U64 68, 58, S_LIT32, 0x200                                  ; 005f8: s_add_nc_u64 s[68:69], s[58:59], 0x200
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 00600: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS_D4 12, 36, 0, 4                                   ; 00604: tensor_load_to_lds s[12:15], s[36:43], s[0:3], s[4:7]
    G1250_S_WAIT_TENSORCNT 0xa                                                 ; 00610: s_wait_tensorcnt 0xa
    G1250_TENSOR_LOAD_TO_LDS 52, 44                                            ; 00614: tensor_load_to_lds s[52:55], s[44:51]
    G1250_S_WAIT_ALU 0x5f9f                                                    ; 00620: s_wait_alu depctr_va_vdst(5)
    G1250_GLOBAL_LOAD_ASYNC_TO_LDS_B128 0, 88, S_NULL                          ; 00624: global_load_async_to_lds_b128 v0, v[88:89], off
    G1250_S_WAIT_XCNT 0x0                                                      ; plasm: xcnt WAR fix
    G1250_S_WAIT_ALU 0xff83                                                    ; 00630: s_wait_alu depctr_vm_vsrc(0)
    G1250_V_ADD_NC_U64_E32 88, R_IMM(16), 88                                   ; 00634: v_add_nc_u64_e32 v[88:89], 16, v[88:89]
    G1250_S_WAIT_TENSORCNT 0x5                                                 ; 00638: s_wait_tensorcnt 0x5
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 0063c: s_barrier_signal -1
    G1250_S_MOV_B64 58, 68                                                     ; 00640: s_mov_b64 s[58:59], s[68:69]
    G1250_S_CMP_LG_U32 77, R_IMM(16)                                           ; 00644: s_cmp_lg_u32 s77, 16
    G1250_S_BARRIER_WAIT 0xffff                                                ; 00648: s_barrier_wait 0xffff
    G1250_DS_LOAD_B128 102, 1                                                  ; 0064c: ds_load_b128 v[102:105], v1
    G1250_DS_LOAD_B128 106, 1, 512                                             ; 00654: ds_load_b128 v[106:109], v1 offset:512
    G1250_DS_LOAD_B128 110, 1, 1024                                            ; 0065c: ds_load_b128 v[110:113], v1 offset:1024
    G1250_DS_LOAD_B128 114, 1, 1536                                            ; 00664: ds_load_b128 v[114:117], v1 offset:1536
    G1250_DS_LOAD_B128 118, 1, 2048                                            ; 0066c: ds_load_b128 v[118:121], v1 offset:2048
    G1250_DS_LOAD_B128 122, 1, 2560                                            ; 00674: ds_load_b128 v[122:125], v1 offset:2560
    G1250_DS_LOAD_B128 126, 1, 3072                                            ; 0067c: ds_load_b128 v[126:129], v1 offset:3072
    G1250_DS_LOAD_B128 130, 1, 3584                                            ; 00684: ds_load_b128 v[130:133], v1 offset:3584
    G1250_DS_LOAD_B128 134, 1, 16384                                           ; 0068c: ds_load_b128 v[134:137], v1 offset:16384
    G1250_DS_LOAD_B128 138, 1, 16896                                           ; 00694: ds_load_b128 v[138:141], v1 offset:16896
    G1250_DS_LOAD_B128 142, 1, 17408                                           ; 0069c: ds_load_b128 v[142:145], v1 offset:17408
    G1250_DS_LOAD_B128 146, 1, 17920                                           ; 006a4: ds_load_b128 v[146:149], v1 offset:17920
    G1250_DS_LOAD_B128 150, 1, 18432                                           ; 006ac: ds_load_b128 v[150:153], v1 offset:18432
    G1250_DS_LOAD_B128 154, 1, 18944                                           ; 006b4: ds_load_b128 v[154:157], v1 offset:18944
    G1250_DS_LOAD_B128 158, 1, 19456                                           ; 006bc: ds_load_b128 v[158:161], v1 offset:19456
    G1250_DS_LOAD_B128 162, 1, 19968                                           ; 006c4: ds_load_b128 v[162:165], v1 offset:19968
    G1250_S_WAIT_TENSORCNT 0x3                                                 ; 006cc: s_wait_tensorcnt 0x3
    G1250_S_WAIT_ASYNCCNT 0x0                                                  ; 006d0: s_wait_asynccnt 0x0
    G1250_S_WAIT_DSCNT 0x0                                                     ; 006d4: s_wait_dscnt 0x0
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 006d8: s_barrier_signal -1
    G1250_S_BARRIER_WAIT 0xffff                                                ; 006dc: s_barrier_wait 0xffff
    G1250_S_WAIT_ALU 0x2f9f                                                    ; 006e0: s_wait_alu depctr_va_vdst(2)
    G1250_DS_LOAD_B128 48, 12                                                  ; 006e4: ds_load_b128 v[48:51], v12
    G1250_DS_LOAD_B128 52, 12, 32                                              ; 006ec: ds_load_b128 v[52:55], v12 offset:32
    G1250_DS_LOAD_B128 56, 12, 64                                              ; 006f4: ds_load_b128 v[56:59], v12 offset:64
    G1250_DS_LOAD_B128 60, 12, 96                                              ; 006fc: ds_load_b128 v[60:63], v12 offset:96
    G1250_S_WAIT_ALU 0x1f9f                                                    ; 00704: s_wait_alu depctr_va_vdst(1)
    G1250_DS_LOAD_2ADDR_B32 170, 101, 0, 32                                    ; 00708: ds_load_2addr_b32 v[170:171], v101 offset1:32
    G1250_DS_LOAD_B128 166, 2                                                  ; 00710: ds_load_b128 v[166:169], v2
    G1250_DS_LOAD_B128 32, 12, 128                                             ; 00718: ds_load_b128 v[32:35], v12 offset:128
    G1250_DS_LOAD_B128 36, 12, 160                                             ; 00720: ds_load_b128 v[36:39], v12 offset:160
    G1250_DS_LOAD_B128 40, 12, 192                                             ; 00728: ds_load_b128 v[40:43], v12 offset:192
    G1250_DS_LOAD_B128 44, 12, 224                                             ; 00730: ds_load_b128 v[44:47], v12 offset:224
    G1250_DS_LOAD_B128 16, 12, 256                                             ; 00738: ds_load_b128 v[16:19], v12 offset:256
    G1250_DS_LOAD_B128 20, 12, 288                                             ; 00740: ds_load_b128 v[20:23], v12 offset:288
    G1250_DS_LOAD_B128 24, 12, 320                                             ; 00748: ds_load_b128 v[24:27], v12 offset:320
    G1250_DS_LOAD_B128 28, 12, 352                                             ; 00750: ds_load_b128 v[28:31], v12 offset:352
    G1250_S_WAIT_ALU 0xff9b                                                    ; 00758: s_wait_alu depctr_vm_vsrc(6)
    G1250_DS_LOAD_B128 0, 12, 384                                              ; 0075c: ds_load_b128 v[0:3], v12 offset:384
    G1250_DS_LOAD_B128 4, 12, 416                                              ; 00764: ds_load_b128 v[4:7], v12 offset:416
    G1250_DS_LOAD_B128 8, 12, 448                                              ; 0076c: ds_load_b128 v[8:11], v12 offset:448
    G1250_S_WAIT_ALU 0xff83                                                    ; 00774: s_wait_alu depctr_vm_vsrc(0)
    G1250_DS_LOAD_B128 12, 12, 480                                             ; 00778: ds_load_b128 v[12:15], v12 offset:480
    G1250_DS_LOAD_2ADDR_B32 172, 101, 68, 100                                  ; 00780: ds_load_2addr_b32 v[172:173], v101 offset0:68 offset1:100
    G1250_S_WAIT_DSCNT 0xd                                                     ; 00788: s_wait_dscnt 0xd
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 64, R_VSRC(102), R_VSRC(48), R_VSRC(64), R_VSRC(170), R_VSRC(166), WMMA_A_FMT(MATRIX_FMT_FP4) ; 0078c: v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[102:109], v[48:63], v[64:71], v170, v166 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 72, R_VSRC(134), R_VSRC(48), R_VSRC(72), R_VSRC(170), R_VSRC(166), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 0079c: v_wmma_scale_f32_16x16x128_f8f6f4 v[72:79], v[134:141], v[48:63], v[72:79], v170, v166 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_DSCNT 0x9                                                     ; 007ac: s_wait_dscnt 0x9
    G1250_S_DELAY_ALU 0x316                                                    ; 007b0: s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 64, R_VSRC(110), R_VSRC(32), R_VSRC(64), R_VSRC(171), R_VSRC(167), WMMA_A_FMT(MATRIX_FMT_FP4) ; 007b4: v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[110:117], v[32:47], v[64:71], v171, v167 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 72, R_VSRC(142), R_VSRC(32), R_VSRC(72), R_VSRC(171), R_VSRC(167), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 007c4: v_wmma_scale_f32_16x16x128_f8f6f4 v[72:79], v[142:149], v[32:47], v[72:79], v171, v167 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_DSCNT 0x0                                                     ; 007d4: s_wait_dscnt 0x0
    G1250_S_DELAY_ALU 0x316                                                    ; 007d8: s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 64, R_VSRC(118), R_VSRC(16), R_VSRC(64), R_VSRC(172), R_VSRC(168), WMMA_A_FMT(MATRIX_FMT_FP4) ; 007dc: v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[118:125], v[16:31], v[64:71], v172, v168 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 72, R_VSRC(150), R_VSRC(16), R_VSRC(72), R_VSRC(172), R_VSRC(168), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 007ec: v_wmma_scale_f32_16x16x128_f8f6f4 v[72:79], v[150:157], v[16:31], v[72:79], v172, v168 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_DELAY_ALU 0x316                                                    ; 007fc: s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 64, R_VSRC(126), R_VSRC(0), R_VSRC(64), R_VSRC(173), R_VSRC(169), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00800: v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[126:133], v[0:15], v[64:71], v173, v169 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 72, R_VSRC(158), R_VSRC(0), R_VSRC(72), R_VSRC(173), R_VSRC(169), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00810: v_wmma_scale_f32_16x16x128_f8f6f4 v[72:79], v[158:165], v[0:15], v[72:79], v173, v169 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_CBRANCH_SCC1 L_004d4                                               ; 00820: s_cbranch_scc1 65324
    G1250_S_WAIT_TENSORCNT 0x2                                                 ; 00824: s_wait_tensorcnt 0x2
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 00828: s_barrier_signal -1
    G1250_V_NOP                                                                ; 0082c: v_nop
    G1250_V_NOP                                                                ; 00830: v_nop
    G1250_V_NOP                                                                ; 00834: v_nop
    G1250_V_NOP                                                                ; 00838: v_nop
    G1250_V_ADD3_U32 0, S_LIT32, R_IMM(0), R_VSRC(96), 0, 0x12100              ; 0083c: v_add3_u32 v0, 0x12100, 0, v96
    G1250_V_ADD3_U32 1, R_IMM(0), R_VSRC(95), S_LIT32, 0, 0x153e0              ; 00848: v_add3_u32 v1, 0, v95, 0x153e0
    G1250_V_DUAL3 VOPD3_LSHLREV_B32, 2, R_IMM(3), 90, 0, VOPD3_LSHLREV_B32, 3, R_IMM(3), 93, 0 ; 00854: v_dual_lshlrev_b32 v2, 3, v90 :: v_dual_lshlrev_b32 v3, 3, v93
    G1250_V_OR_B32_E32 4, 76, 93                                               ; 00860: v_or_b32_e32 v4, s76, v93
    G1250_S_WAIT_ALU 0xff87                                                    ; 00864: s_wait_alu depctr_vm_vsrc(1)
    G1250_V_ADD3_U32 12, R_VSRC(0), R_VSRC(91), R_VSRC(95)                     ; 00868: v_add3_u32 v12, v0, v91, v95
    G1250_V_DUAL3 VOPD3_LSHLREV_B32, 0, R_IMM(12), 90, 0, VOPD3_LSHLREV_B32, 5, R_IMM(7), 90, 0 ; 00870: v_dual_lshlrev_b32 v0, 12, v90 :: v_dual_lshlrev_b32 v5, 7, v90
    G1250_S_DELAY_ALU 0x93                                                     ; 0087c: s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_1)
    G1250_V_DUAL3 VOPD3_LSHRREV_B32, 4, R_IMM(1), 4, 0, VOPD3_BITOP2_B32, 6, 78, 91, 84 ; 00880: v_dual_lshrrev_b32 v4, 1, v4 :: v_dual_bitop2_b32 v6, s78, v91 bitop3:0x54
    G1250_V_CMP_EQ_U32_E32 R_IMM(0), 6                                         ; 0088c: v_cmp_eq_u32_e32 vcc_lo, 0, v6
    G1250_S_DELAY_ALU 0xc2                                                     ; 00890: s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_3) | instid1(VALU_DEP_1)
    G1250_V_AND_OR_B32 152, R_VSRC(4), R_IMM(56), R_VSRC(0)                    ; 00894: v_and_or_b32 v152, v4, 56, v0
    G1250_S_AND_B32 0, 76, R_IMM(64)                                           ; 0089c: s_and_b32 s0, s76, 64
    G1250_S_AND_B32 1, 76, S_LIT32, 0x60                                       ; 008a0: s_and_b32 s1, s76, 0x60
    G1250_V_LSHL_OR_B32 0, 0, R_IMM(3), R_VSRC(94)                             ; 008a8: v_lshl_or_b32 v0, s0, 3, v94
    G1250_V_LSHRREV_B32_E32 4, R_IMM(4), 0                                     ; 008b0: v_lshrrev_b32_e32 v4, 4, v0
    G1250_V_ADD3_U32 0, S_LIT32, R_IMM(0), R_VSRC(0), 0, 0x14a70               ; 008b4: v_add3_u32 v0, 0x14a70, 0, v0
    G1250_S_BARRIER_WAIT 0xffff                                                ; 008c0: s_barrier_wait 0xffff
    G1250_S_DELAY_ALU 0x2                                                      ; 008c4: s_delay_alu instid0(VALU_DEP_2)
    G1250_V_AND_B32_E32 4, S_LIT32, 4, 0x60                                    ; 008c8: v_and_b32_e32 v4, 0x60, v4
    G1250_S_WAIT_ALU 0xef9f                                                    ; 008d0: s_wait_alu depctr_va_vdst(14)
    G1250_DS_LOAD_B128 80, 98, 32768                                           ; 008d4: ds_load_b128 v[80:83], v98 offset:32768
    G1250_DS_LOAD_B128 84, 98, 33280                                           ; 008dc: ds_load_b128 v[84:87], v98 offset:33280
    G1250_S_WAIT_ALU 0xff8b                                                    ; 008e4: s_wait_alu depctr_vm_vsrc(2)
    G1250_DS_LOAD_B128 100, 98, 33792                                          ; 008e8: ds_load_b128 v[100:103], v98 offset:33792
    G1250_DS_LOAD_B128 104, 98, 34304                                          ; 008f0: ds_load_b128 v[104:107], v98 offset:34304
    G1250_V_ADD3_U32 150, R_VSRC(0), R_VSRC(92), R_VSRC(4)                     ; 008f8: v_add3_u32 v150, v0, v92, v4
    G1250_S_WAIT_ALU 0x7f9f                                                    ; 00900: s_wait_alu depctr_va_vdst(7)
    G1250_DS_LOAD_B128 88, 98, 34816                                           ; 00904: ds_load_b128 v[88:91], v98 offset:34816
    G1250_S_WAIT_ALU 0xf9f                                                     ; 0090c: s_wait_alu depctr_va_vdst(0)
    G1250_DS_LOAD_B128 92, 98, 35328                                           ; 00910: ds_load_b128 v[92:95], v98 offset:35328
    G1250_DS_LOAD_B128 108, 98, 35840                                          ; 00918: ds_load_b128 v[108:111], v98 offset:35840
    G1250_DS_LOAD_B128 112, 98, 36352                                          ; 00920: ds_load_b128 v[112:115], v98 offset:36352
    G1250_DS_LOAD_B128 116, 98, 49152                                          ; 00928: ds_load_b128 v[116:119], v98 offset:49152
    G1250_DS_LOAD_B128 120, 98, 49664                                          ; 00930: ds_load_b128 v[120:123], v98 offset:49664
    G1250_DS_LOAD_B128 124, 98, 50176                                          ; 00938: ds_load_b128 v[124:127], v98 offset:50176
    G1250_DS_LOAD_B128 128, 98, 50688                                          ; 00940: ds_load_b128 v[128:131], v98 offset:50688
    G1250_DS_LOAD_B128 132, 98, 51200                                          ; 00948: ds_load_b128 v[132:135], v98 offset:51200
    G1250_DS_LOAD_B128 136, 98, 51712                                          ; 00950: ds_load_b128 v[136:139], v98 offset:51712
    G1250_DS_LOAD_B128 140, 98, 52224                                          ; 00958: ds_load_b128 v[140:143], v98 offset:52224
    G1250_DS_LOAD_B128 144, 98, 52736                                          ; 00960: ds_load_b128 v[144:147], v98 offset:52736
    G1250_S_LSHL_B32 1, 1, R_IMM(2)                                            ; 00968: s_lshl_b32 s1, s1, 2
    G1250_S_LSHL_B32 0, 0, R_IMM(2)                                            ; 0096c: s_lshl_b32 s0, s0, 2
    G1250_V_ADD3_U32 153, 1, R_IMM(0), R_VSRC(2)                               ; 00970: v_add3_u32 v153, s1, 0, v2
    G1250_V_ADD3_U32 154, 0, R_IMM(0), R_VSRC(3)                               ; 00978: v_add3_u32 v154, s0, 0, v3
    G1250_S_MOV_B32 0, S_LIT32, 0x76543210                                     ; 00980: s_mov_b32 s0, 0x76543210
    G1250_S_LSHR_B32 1, 76, R_IMM(6)                                           ; 00988: s_lshr_b32 s1, s76, 6
    G1250_S_MOV_B32 7, R_IMM(0)                                                ; 0098c: s_mov_b32 s7, 0
    G1250_V_AND_OR_B32 0, 1, R_IMM(1), R_VSRC(5)                               ; 00990: v_and_or_b32 v0, s1, 1, v5
    G1250_S_DELAY_ALU 0x91                                                     ; 00998: s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
    G1250_V_OR_B32_E32 2, R_IMM(2), 0                                          ; 0099c: v_or_b32_e32 v2, 2, v0
    G1250_V_DUAL VOPD_CNDMASK_B32, 155, S_LIT32, 0, VOPD_CNDMASK_B32, 156, S_LIT32, 2, 0x80000000 ; 009a0: v_dual_cndmask_b32 v155, 0x80000000, v0 :: v_dual_cndmask_b32 v156, 0x80000000, v2
    G1250_S_LSHL_B32 2, 33, R_IMM(7)                                           ; 009ac: s_lshl_b32 s2, s33, 7
    G1250_S_LSHL_B64 4, 34, R_IMM(12)                                          ; 009b0: s_lshl_b64 s[4:5], s[34:35], 12
    G1250_S_MOV_B32 6, S_LIT32, 0xffffff                                       ; 009b4: s_mov_b32 s6, 0xffffff
    G1250_S_ASHR_I32 3, 2, R_IMM(31)                                           ; 009bc: s_ashr_i32 s3, s2, 31
    G1250_S_ADD_NC_U64 4, 8, 4                                                 ; 009c0: s_add_nc_u64 s[4:5], s[8:9], s[4:5]
    G1250_S_LSHL_B64 8, 34, R_IMM(7)                                           ; 009c4: s_lshl_b64 s[8:9], s[34:35], 7
    G1250_S_ADD_NC_U64 4, 4, 2                                                 ; 009c8: s_add_nc_u64 s[4:5], s[4:5], s[2:3]
    G1250_S_ADD_NC_U64 2, 10, 8                                                ; 009cc: s_add_nc_u64 s[2:3], s[10:11], s[8:9]
    G1250_S_OR_B32 5, 5, S_LIT32, 0xfc000000                                   ; 009d0: s_or_b32 s5, s5, 0xfc000000
    G1250_S_ADD_NC_U64 8, 2, 60                                                ; 009d8: s_add_nc_u64 s[8:9], s[2:3], s[60:61]
    G1250_S_WAIT_TENSORCNT 0x0                                                 ; 009dc: s_wait_tensorcnt 0x0
    G1250_S_WAIT_ASYNCCNT 0x0                                                  ; 009e0: s_wait_asynccnt 0x0
    G1250_S_WAIT_DSCNT 0x0                                                     ; 009e4: s_wait_dscnt 0x0
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 009e8: s_barrier_signal -1
    G1250_S_BARRIER_WAIT 0xffff                                                ; 009ec: s_barrier_wait 0xffff
    G1250_DS_LOAD_B128 48, 12                                                  ; 009f0: ds_load_b128 v[48:51], v12
    G1250_DS_LOAD_B128 52, 12, 32                                              ; 009f8: ds_load_b128 v[52:55], v12 offset:32
    G1250_DS_LOAD_B128 56, 12, 64                                              ; 00a00: ds_load_b128 v[56:59], v12 offset:64
    G1250_DS_LOAD_B128 60, 12, 96                                              ; 00a08: ds_load_b128 v[60:63], v12 offset:96
    G1250_DS_LOAD_2ADDR_B32 148, 150, 0, 32                                    ; 00a10: ds_load_2addr_b32 v[148:149], v150 offset1:32
    G1250_S_WAIT_ALU 0xff97                                                    ; 00a18: s_wait_alu depctr_vm_vsrc(5)
    G1250_DS_LOAD_B128 96, 1                                                   ; 00a1c: ds_load_b128 v[96:99], v1
    G1250_DS_LOAD_B128 32, 12, 128                                             ; 00a24: ds_load_b128 v[32:35], v12 offset:128
    G1250_DS_LOAD_B128 36, 12, 160                                             ; 00a2c: ds_load_b128 v[36:39], v12 offset:160
    G1250_DS_LOAD_B128 40, 12, 192                                             ; 00a34: ds_load_b128 v[40:43], v12 offset:192
    G1250_DS_LOAD_B128 44, 12, 224                                             ; 00a3c: ds_load_b128 v[44:47], v12 offset:224
    G1250_DS_LOAD_B128 16, 12, 256                                             ; 00a44: ds_load_b128 v[16:19], v12 offset:256
    G1250_DS_LOAD_B128 20, 12, 288                                             ; 00a4c: ds_load_b128 v[20:23], v12 offset:288
    G1250_DS_LOAD_B128 24, 12, 320                                             ; 00a54: ds_load_b128 v[24:27], v12 offset:320
    G1250_DS_LOAD_B128 28, 12, 352                                             ; 00a5c: ds_load_b128 v[28:31], v12 offset:352
    G1250_S_WAIT_ALU 0xf9b                                                     ; 00a64: s_wait_alu depctr_va_vdst(0) depctr_vm_vsrc(6)
    G1250_DS_LOAD_B128 0, 12, 384                                              ; 00a68: ds_load_b128 v[0:3], v12 offset:384
    G1250_DS_LOAD_B128 4, 12, 416                                              ; 00a70: ds_load_b128 v[4:7], v12 offset:416
    G1250_DS_LOAD_B128 8, 12, 448                                              ; 00a78: ds_load_b128 v[8:11], v12 offset:448
    G1250_S_WAIT_ALU 0xff83                                                    ; 00a80: s_wait_alu depctr_vm_vsrc(0)
    G1250_DS_LOAD_B128 12, 12, 480                                             ; 00a84: ds_load_b128 v[12:15], v12 offset:480
    G1250_DS_LOAD_2ADDR_B32 150, 150, 68, 100                                  ; 00a8c: ds_load_2addr_b32 v[150:151], v150 offset0:68 offset1:100
    G1250_S_WAIT_DSCNT 0xd                                                     ; 00a94: s_wait_dscnt 0xd
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 64, R_VSRC(80), R_VSRC(48), R_VSRC(64), R_VSRC(148), R_VSRC(96), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00a98: v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[80:87], v[48:63], v[64:71], v148, v96 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 72, R_VSRC(116), R_VSRC(48), R_VSRC(72), R_VSRC(148), R_VSRC(96), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00aa8: v_wmma_scale_f32_16x16x128_f8f6f4 v[72:79], v[116:123], v[48:63], v[72:79], v148, v96 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_DSCNT 0x9                                                     ; 00ab8: s_wait_dscnt 0x9
    G1250_S_DELAY_ALU 0x316                                                    ; 00abc: s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 64, R_VSRC(100), R_VSRC(32), R_VSRC(64), R_VSRC(149), R_VSRC(97), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00ac0: v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[100:107], v[32:47], v[64:71], v149, v97 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 72, R_VSRC(124), R_VSRC(32), R_VSRC(72), R_VSRC(149), R_VSRC(97), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00ad0: v_wmma_scale_f32_16x16x128_f8f6f4 v[72:79], v[124:131], v[32:47], v[72:79], v149, v97 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_WAIT_DSCNT 0x0                                                     ; 00ae0: s_wait_dscnt 0x0
    G1250_S_DELAY_ALU 0x316                                                    ; 00ae4: s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 64, R_VSRC(88), R_VSRC(16), R_VSRC(64), R_VSRC(150), R_VSRC(98), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00ae8: v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[88:95], v[16:31], v[64:71], v150, v98 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 72, R_VSRC(132), R_VSRC(16), R_VSRC(72), R_VSRC(150), R_VSRC(98), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00af8: v_wmma_scale_f32_16x16x128_f8f6f4 v[72:79], v[132:139], v[16:31], v[72:79], v150, v98 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_S_DELAY_ALU 0x316                                                    ; 00b08: s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 64, R_VSRC(108), R_VSRC(0), R_VSRC(64), R_VSRC(151), R_VSRC(99), WMMA_A_FMT(MATRIX_FMT_FP4) ; 00b0c: v_wmma_scale_f32_16x16x128_f8f6f4 v[64:71], v[108:115], v[0:15], v[64:71], v151, v99 matrix_a_fmt:MATRIX_FMT_FP4
    G1250_V_WMMA_SCALE_F32_16X16X128_F8F6F4 72, R_VSRC(140), R_VSRC(0), R_VSRC(72), R_VSRC(151), R_VSRC(99), WMMA_A_FMT(MATRIX_FMT_FP4), WS_A_SCALE_ROW1 ; 00b1c: v_wmma_scale_f32_16x16x128_f8f6f4 v[72:79], v[140:147], v[0:15], v[72:79], v151, v99 matrix_a_fmt:MATRIX_FMT_FP4 matrix_a_scale:MATRIX_SCALE_ROW1
    G1250_V_NOP                                                                ; 00b2c: v_nop
    G1250_V_NOP                                                                ; 00b30: v_nop
    G1250_V_NOP                                                                ; 00b34: v_nop
    G1250_V_NOP                                                                ; 00b38: v_nop
    G1250_S_DELAY_ALU 0x316                                                    ; 00b3c: s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(TRANS32_DEP_2)
    G1250_V_DUAL VOPD_MAX_NUM_F32, 0, R_VSRC(64), 64, VOPD_MAX_NUM_F32, 1, R_VSRC(65), 65 ; 00b40: v_dual_max_num_f32 v0, v64, v64 :: v_dual_max_num_f32 v1, v65, v65
    G1250_V_DUAL VOPD_MAX_NUM_F32, 2, R_VSRC(66), 66, VOPD_MAX_NUM_F32, 3, R_VSRC(67), 67 ; 00b48: v_dual_max_num_f32 v2, v66, v66 :: v_dual_max_num_f32 v3, v67, v67
    G1250_V_DUAL VOPD_MAX_NUM_F32, 4, R_VSRC(68), 68, VOPD_MAX_NUM_F32, 5, R_VSRC(69), 69 ; 00b50: v_dual_max_num_f32 v4, v68, v68 :: v_dual_max_num_f32 v5, v69, v69
    G1250_V_DUAL VOPD_MAX_NUM_F32, 6, R_VSRC(70), 70, VOPD_MAX_NUM_F32, 7, R_VSRC(71), 71 ; 00b58: v_dual_max_num_f32 v6, v70, v70 :: v_dual_max_num_f32 v7, v71, v71
    G1250_V_DUAL VOPD_MAX_NUM_F32, 8, R_VSRC(72), 72, VOPD_MAX_NUM_F32, 9, R_VSRC(73), 73 ; 00b60: v_dual_max_num_f32 v8, v72, v72 :: v_dual_max_num_f32 v9, v73, v73
    G1250_V_DUAL VOPD_MAX_NUM_F32, 10, R_VSRC(74), 74, VOPD_MAX_NUM_F32, 11, R_VSRC(75), 75 ; 00b68: v_dual_max_num_f32 v10, v74, v74 :: v_dual_max_num_f32 v11, v75, v75
    G1250_S_WAIT_ALU 0xff87                                                    ; 00b70: s_wait_alu depctr_vm_vsrc(1)
    G1250_V_DUAL VOPD_MAX_NUM_F32, 12, R_VSRC(76), 76, VOPD_MAX_NUM_F32, 13, R_VSRC(77), 77 ; 00b74: v_dual_max_num_f32 v12, v76, v76 :: v_dual_max_num_f32 v13, v77, v77
    G1250_V_DUAL VOPD_MAX_NUM_F32, 14, R_VSRC(78), 78, VOPD_MAX_NUM_F32, 15, R_VSRC(79), 79 ; 00b7c: v_dual_max_num_f32 v14, v78, v78 :: v_dual_max_num_f32 v15, v79, v79
    G1250_V_DUAL VOPD_MAX_NUM_F32, 0, R_IMM(0), 0, VOPD_MAX_NUM_F32, 1, R_IMM(0), 1 ; 00b84: v_dual_max_num_f32 v0, 0, v0 :: v_dual_max_num_f32 v1, 0, v1
    G1250_V_DUAL VOPD_MAX_NUM_F32, 2, R_IMM(0), 2, VOPD_MAX_NUM_F32, 3, R_IMM(0), 3 ; 00b8c: v_dual_max_num_f32 v2, 0, v2 :: v_dual_max_num_f32 v3, 0, v3
    G1250_V_DUAL VOPD_MAX_NUM_F32, 4, R_IMM(0), 4, VOPD_MAX_NUM_F32, 5, R_IMM(0), 5 ; 00b94: v_dual_max_num_f32 v4, 0, v4 :: v_dual_max_num_f32 v5, 0, v5
    G1250_V_DUAL VOPD_MAX_NUM_F32, 6, R_IMM(0), 6, VOPD_MAX_NUM_F32, 7, R_IMM(0), 7 ; 00b9c: v_dual_max_num_f32 v6, 0, v6 :: v_dual_max_num_f32 v7, 0, v7
    G1250_V_DUAL VOPD_MAX_NUM_F32, 8, R_IMM(0), 8, VOPD_MAX_NUM_F32, 9, R_IMM(0), 9 ; 00ba4: v_dual_max_num_f32 v8, 0, v8 :: v_dual_max_num_f32 v9, 0, v9
    G1250_V_DUAL VOPD_MAX_NUM_F32, 10, R_IMM(0), 10, VOPD_MAX_NUM_F32, 11, R_IMM(0), 11 ; 00bac: v_dual_max_num_f32 v10, 0, v10 :: v_dual_max_num_f32 v11, 0, v11
    G1250_V_DUAL VOPD_MAX_NUM_F32, 12, R_IMM(0), 12, VOPD_MAX_NUM_F32, 13, R_IMM(0), 13 ; 00bb4: v_dual_max_num_f32 v12, 0, v12 :: v_dual_max_num_f32 v13, 0, v13
    G1250_V_DUAL VOPD_MAX_NUM_F32, 14, R_IMM(0), 14, VOPD_MAX_NUM_F32, 15, R_IMM(0), 15 ; 00bbc: v_dual_max_num_f32 v14, 0, v14 :: v_dual_max_num_f32 v15, 0, v15
    G1250_V_PK_MUL_F32 0, R_VSRC(0), R_VSRC(0), R_IMM(0), P_OPSEL_HI(7)        ; 00bc4: v_pk_mul_f32 v[0:1], v[0:1], v[0:1]
    G1250_V_PK_MUL_F32 2, R_VSRC(2), R_VSRC(2), R_IMM(0), P_OPSEL_HI(7)        ; 00bcc: v_pk_mul_f32 v[2:3], v[2:3], v[2:3]
    G1250_V_PK_MUL_F32 4, R_VSRC(4), R_VSRC(4), R_IMM(0), P_OPSEL_HI(7)        ; 00bd4: v_pk_mul_f32 v[4:5], v[4:5], v[4:5]
    G1250_V_PK_MUL_F32 6, R_VSRC(6), R_VSRC(6), R_IMM(0), P_OPSEL_HI(7)        ; 00bdc: v_pk_mul_f32 v[6:7], v[6:7], v[6:7]
    G1250_V_PK_MUL_F32 8, R_VSRC(8), R_VSRC(8), R_IMM(0), P_OPSEL_HI(7)        ; 00be4: v_pk_mul_f32 v[8:9], v[8:9], v[8:9]
    G1250_V_PK_MUL_F32 10, R_VSRC(10), R_VSRC(10), R_IMM(0), P_OPSEL_HI(7)     ; 00bec: v_pk_mul_f32 v[10:11], v[10:11], v[10:11]
    G1250_V_PK_MUL_F32 12, R_VSRC(12), R_VSRC(12), R_IMM(0), P_OPSEL_HI(7)     ; 00bf4: v_pk_mul_f32 v[12:13], v[12:13], v[12:13]
    G1250_V_PK_MUL_F32 14, R_VSRC(14), R_VSRC(14), R_IMM(0), P_OPSEL_HI(7)     ; 00bfc: v_pk_mul_f32 v[14:15], v[14:15], v[14:15]
    G1250_V_MAX3_NUM_F32 16, R_VSRC(0), R_VSRC(1), R_VSRC(2)                   ; 00c04: v_max3_num_f32 v16, v0, v1, v2
    G1250_V_MAX_NUM_F32_E32 17, R_VSRC(3), 4                                   ; 00c0c: v_max_num_f32_e32 v17, v3, v4
    G1250_V_MAX3_NUM_F32 18, R_VSRC(8), R_VSRC(9), R_VSRC(10)                  ; 00c10: v_max3_num_f32 v18, v8, v9, v10
    G1250_V_MAX_NUM_F32_E32 19, R_VSRC(11), 12                                 ; 00c18: v_max_num_f32_e32 v19, v11, v12
    G1250_S_DELAY_ALU 0x113                                                    ; 00c1c: s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)
    G1250_V_MAX3_NUM_F32 16, R_VSRC(16), R_VSRC(17), R_VSRC(5)                 ; 00c20: v_max3_num_f32 v16, v16, v17, v5
    G1250_V_MAX3_NUM_F32 17, R_VSRC(18), R_VSRC(19), R_VSRC(13)                ; 00c28: v_max3_num_f32 v17, v18, v19, v13
    G1250_S_DELAY_ALU 0x112                                                    ; 00c30: s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
    G1250_V_MAX3_NUM_F32 16, R_VSRC(16), R_VSRC(6), R_VSRC(7)                  ; 00c34: v_max3_num_f32 v16, v16, v6, v7
    G1250_V_MAX3_NUM_F32 17, R_VSRC(17), R_VSRC(14), R_VSRC(15)                ; 00c3c: v_max3_num_f32 v17, v17, v14, v15
    G1250_S_DELAY_ALU 0x112                                                    ; 00c44: s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)
    G1250_V_PERMLANEX16_B32 18, R_VSRC(16), 0, S_LIT32, V3_OPSEL(1), 0xfedcba98 ; 00c48: v_permlanex16_b32 v18, v16, s0, 0xfedcba98 op_sel:[1,0]
    G1250_V_PERMLANEX16_B32 19, R_VSRC(17), 0, S_LIT32, V3_OPSEL(1), 0xfedcba98 ; 00c54: v_permlanex16_b32 v19, v17, s0, 0xfedcba98 op_sel:[1,0]
    G1250_S_DELAY_ALU 0x91                                                     ; 00c60: s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
    G1250_V_DUAL VOPD_MAX_NUM_F32, 18, R_VSRC(18), 18, VOPD_MAX_NUM_F32, 19, R_VSRC(19), 19 ; 00c64: v_dual_max_num_f32 v18, v18, v18 :: v_dual_max_num_f32 v19, v19, v19
    G1250_V_DUAL VOPD_MAX_NUM_F32, 16, R_VSRC(16), 18, VOPD_MAX_NUM_F32, 17, R_VSRC(17), 19 ; 00c6c: v_dual_max_num_f32 v16, v16, v18 :: v_dual_max_num_f32 v17, v17, v19
    G1250_S_WAIT_ALU 0xf9f                                                     ; 00c74: s_wait_alu depctr_va_vdst(0)
    G1250_DS_STORE_B64 153, 16                                                 ; 00c78: ds_store_b64 v153, v[16:17]
    G1250_S_WAIT_DSCNT 0x0                                                     ; 00c80: s_wait_dscnt 0x0
    G1250_S_BARRIER_SIGNAL R_NEG(1)                                            ; 00c84: s_barrier_signal -1
    G1250_S_BARRIER_WAIT 0xffff                                                ; 00c88: s_barrier_wait 0xffff
    G1250_DS_LOAD_B64 16, 154                                                  ; 00c8c: ds_load_b64 v[16:17], v154
    G1250_S_WAIT_DSCNT 0x0                                                     ; 00c94: s_wait_dscnt 0x0
    G1250_V_PERMLANEX16_B32 18, R_VSRC(16), 0, S_LIT32, V3_OPSEL(1), 0xfedcba98 ; 00c98: v_permlanex16_b32 v18, v16, s0, 0xfedcba98 op_sel:[1,0]
    G1250_V_PERMLANEX16_B32 19, R_VSRC(17), 0, S_LIT32, V3_OPSEL(1), 0xfedcba98 ; 00ca4: v_permlanex16_b32 v19, v17, s0, 0xfedcba98 op_sel:[1,0]
    G1250_S_WAIT_ALU 0xff87                                                    ; 00cb0: s_wait_alu depctr_vm_vsrc(1)
    G1250_V_DUAL VOPD_MAX_NUM_F32, 17, R_VSRC(17), 17, VOPD_MAX_NUM_F32, 16, R_VSRC(16), 16 ; 00cb4: v_dual_max_num_f32 v17, v17, v17 :: v_dual_max_num_f32 v16, v16, v16
    G1250_S_DELAY_ALU 0x92                                                     ; 00cbc: s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)
    G1250_V_DUAL VOPD_MAX_NUM_F32, 18, R_VSRC(18), 18, VOPD_MAX_NUM_F32, 19, R_VSRC(19), 19 ; 00cc0: v_dual_max_num_f32 v18, v18, v18 :: v_dual_max_num_f32 v19, v19, v19
    G1250_V_DUAL VOPD_MAX_NUM_F32, 16, R_VSRC(16), 18, VOPD_MAX_NUM_F32, 17, R_VSRC(17), 19 ; 00cc8: v_dual_max_num_f32 v16, v16, v18 :: v_dual_max_num_f32 v17, v17, v19
    G1250_S_DELAY_ALU 0x91                                                     ; 00cd0: s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
    G1250_V_PK_MUL_F32 16, S_LIT32, R_VSRC(16), R_IMM(0), P_OPSEL_HI(6), 0x3b124925 ; 00cd4: v_pk_mul_f32 v[16:17], 0x3b124925, v[16:17] op_sel_hi:[0,1]
    G1250_V_BFE_U32 18, R_VSRC(16), R_IMM(23), R_IMM(8)                        ; 00ce0: v_bfe_u32 v18, v16, 23, 8
    G1250_V_AND_B32_E32 16, S_LIT32, 16, 0x7fffff                              ; 00ce8: v_and_b32_e32 v16, 0x7fffff, v16
    G1250_S_DELAY_ALU 0x223                                                    ; 00cf0: s_delay_alu instid0(VALU_DEP_3) | instskip(SKIP_1) | instid1(VALU_DEP_4)
    G1250_V_BFE_U32 19, R_VSRC(17), R_IMM(23), R_IMM(8)                        ; 00cf4: v_bfe_u32 v19, v17, 23, 8
    G1250_V_AND_B32_E32 17, S_LIT32, 17, 0x7fffff                              ; 00cfc: v_and_b32_e32 v17, 0x7fffff, v17
    G1250_V_CMP_GT_U32_E32 S_LIT32, 18, 0xfe                                   ; 00d04: v_cmp_gt_u32_e32 vcc_lo, 0xfe, v18
    G1250_S_DELAY_ALU 0x214                                                    ; 00d0c: s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)
    G1250_V_CMP_NE_U32_E64 0, R_IMM(0), R_VSRC(16), R_IMM(0)                   ; 00d10: v_cmp_ne_u32_e64 s0, 0, v16
    G1250_V_CMP_GT_U32_E64 1, S_LIT32, R_VSRC(19), R_IMM(0), 0, 0xfe           ; 00d18: v_cmp_gt_u32_e64 s1, 0xfe, v19
    G1250_S_DELAY_ALU 0x154                                                    ; 00d24: s_delay_alu instid0(VALU_DEP_4) | instskip(SKIP_4) | instid1(VALU_DEP_2)
    G1250_V_CMP_NE_U32_E64 2, R_IMM(0), R_VSRC(17), R_IMM(0)                   ; 00d28: v_cmp_ne_u32_e64 s2, 0, v17
    G1250_S_AND_B32 S_VCC_LO, 0, S_VCC_LO                                      ; 00d30: s_and_b32 vcc_lo, s0, vcc_lo
    G1250_S_AND_B32 0, 2, 1                                                    ; 00d34: s_and_b32 s0, s2, s1
    G1250_V_ADD_CO_CI_U32_E64 16, S_NULL, R_IMM(0), R_VSRC(18), S_VCC_LO       ; 00d38: v_add_co_ci_u32_e64 v16, null, 0, v18, vcc_lo
    G1250_V_ADD_CO_CI_U32_E64 17, S_NULL, R_IMM(0), R_VSRC(19), 0              ; 00d40: v_add_co_ci_u32_e64 v17, null, 0, v19, s0
    G1250_V_MAX_U32_E32 19, R_IMM(1), 16                                       ; 00d48: v_max_u32_e32 v19, 1, v16
    G1250_S_DELAY_ALU 0x92                                                     ; 00d4c: s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)
    G1250_V_MAX_U32_E32 20, R_IMM(1), 17                                       ; 00d50: v_max_u32_e32 v20, 1, v17
    G1250_V_DUAL3 VOPD3_LSHLREV_B32, 16, R_IMM(23), 19, 0, VOPD3_LSHLREV_B32, 17, R_IMM(23), 20, 0 ; 00d54: v_dual_lshlrev_b32 v16, 23, v19 :: v_dual_lshlrev_b32 v17, 23, v20
    G1250_S_DELAY_ALU 0x111                                                    ; 00d60: s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_2)
    G1250_V_SUB_NC_U32_E32 16, S_LIT32, 16, 0x7f000000                         ; 00d64: v_sub_nc_u32_e32 v16, 0x7f000000, v16
    G1250_V_SUB_NC_U32_E32 18, S_LIT32, 17, 0x7f000000                         ; 00d6c: v_sub_nc_u32_e32 v18, 0x7f000000, v17
    G1250_S_DELAY_ALU 0x2                                                      ; 00d74: s_delay_alu instid0(VALU_DEP_2)
    G1250_V_PK_MUL_F32 0, R_VSRC(0), R_VSRC(16), R_IMM(0), P_OPSEL_HI(5)       ; 00d78: v_pk_mul_f32 v[0:1], v[0:1], v[16:17] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 2, R_VSRC(2), R_VSRC(16), R_IMM(0), P_OPSEL_HI(5)       ; 00d80: v_pk_mul_f32 v[2:3], v[2:3], v[16:17] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 4, R_VSRC(4), R_VSRC(16), R_IMM(0), P_OPSEL_HI(5)       ; 00d88: v_pk_mul_f32 v[4:5], v[4:5], v[16:17] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 6, R_VSRC(6), R_VSRC(16), R_IMM(0), P_OPSEL_HI(5)       ; 00d90: v_pk_mul_f32 v[6:7], v[6:7], v[16:17] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 8, R_VSRC(8), R_VSRC(18), R_IMM(0), P_OPSEL_HI(5)       ; 00d98: v_pk_mul_f32 v[8:9], v[8:9], v[18:19] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 10, R_VSRC(10), R_VSRC(18), R_IMM(0), P_OPSEL_HI(5)     ; 00da0: v_pk_mul_f32 v[10:11], v[10:11], v[18:19] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 12, R_VSRC(12), R_VSRC(18), R_IMM(0), P_OPSEL_HI(5)     ; 00da8: v_pk_mul_f32 v[12:13], v[12:13], v[18:19] op_sel_hi:[1,0]
    G1250_V_PK_MUL_F32 14, R_VSRC(14), R_VSRC(18), R_IMM(0), P_OPSEL_HI(5)     ; 00db0: v_pk_mul_f32 v[14:15], v[14:15], v[18:19] op_sel_hi:[1,0]
    G1250_V_CVT_SCALEF32_PK8_FP8_F32 16, R_VSRC(0), R_F1, R_IMM(0)             ; 00db8: v_cvt_scalef32_pk8_fp8_f32 v[16:17], v[0:7], 1.0
    G1250_S_DELAY_ALU 0x2                                                      ; 00dc0: s_delay_alu instid0(VALU_DEP_2)
    G1250_V_CVT_SCALEF32_PK8_FP8_F32 0, R_VSRC(8), R_F1, R_IMM(0)              ; 00dc4: v_cvt_scalef32_pk8_fp8_f32 v[0:1], v[8:15], 1.0
    G1250_S_WAIT_ALU 0x1f9f                                                    ; 00dcc: s_wait_alu depctr_va_vdst(1)
    G1250_BUFFER_STORE_B64 16, 152, 4, S_NULL, 0, M_OFFEN|M_FMT(1)|M_SCOPE_DEV
    G1250_S_WAIT_ALU 0xf9f                                                     ; 00ddc: s_wait_alu depctr_va_vdst(0)
    G1250_BUFFER_STORE_B64 0, 152, 4, S_NULL, 64, M_OFFEN|M_FMT(1)|M_SCOPE_DEV
    G1250_S_WAIT_XCNT 0x0                                                      ; 00dec: s_wait_xcnt 0x0
    G1250_S_OR_B64 4, 8, S_LIT64, 0xfc00000000000000                           ; 00df0: s_or_b64 s[4:5], s[8:9], 0xfc00000000000000
    G1250_S_CLAUSE 0x1                                                         ; 00dfc: s_clause 0x1
    G1250_BUFFER_STORE_B8 19, 155, 4, S_NULL, 0, M_OFFEN|M_FMT(1)|M_SCOPE_DEV
    G1250_BUFFER_STORE_B8 20, 156, 4, S_NULL, 0, M_OFFEN|M_FMT(1)|M_SCOPE_DEV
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
L_00e18:
    G1250_S_SENDMSG 0x3                                                        ; 00e18: s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
    G1250_S_ENDPGM                                                             ; 00e1c: s_endpgm
