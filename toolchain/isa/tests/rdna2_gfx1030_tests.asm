; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Wave32 R4_ API vs llvm-mc -mcpu=gfx1030 (toolchain/verify/cdna4_verify.py).
; ;= instructions in one expansion, ;~ LLVM descriptor, ;! expected error.
%include "../../../arch/gfx1030/engines/qwen4-exl3/kernels/exl3_isa.inc"

RDNA4_KERNEL_DESC 256, 12, 0, 2, 0, 0x80        ;~ vgpr=2 sgpr=0 kernarg=12 lds=0 tgid=1
RDNA4_KERNEL_DESC 256, 32, 1024, 8, 16, 0       ;~ vgpr=8 sgpr=16 kernarg=32 lds=1024 tgid=1
RDNA4_KERNEL_DESC 256, 64, 4096, 9, 31, 0x80    ;~ vgpr=9 sgpr=31 kernarg=64 lds=4096 tgid=1
RDNA4_KERNEL_DESC 256, 96, 65536, 256, 100, 0   ;~ vgpr=256 sgpr=100 kernarg=96 lds=65536 tgid=1

R4_S_NOP 7                                      ;= s_nop 7
R4_S_ENDPGM                                     ;= s_endpgm
R4_S_BARRIER                                    ;= s_barrier
R4_S_WAIT_LOADCNT 0                             ;= s_waitcnt vmcnt(0)
R4_S_WAIT_LOADCNT 37                            ;= s_waitcnt vmcnt(37)
R4_S_WAIT_LOADCNT 63                            ;= s_waitcnt vmcnt(63)
R4_S_WAIT_STORECNT 0                            ;= s_waitcnt_vscnt null, 0
R4_S_WAIT_STORECNT 63                           ;= s_waitcnt_vscnt null, 63
R4_S_WAIT_DSCNT 0                               ;= s_waitcnt lgkmcnt(0)
R4_S_WAIT_DSCNT 1                               ;= s_waitcnt lgkmcnt(1)
R4_S_WAIT_DSCNT 63                              ;= s_waitcnt lgkmcnt(63)
R4_S_WAIT_KMCNT 0                               ;= s_waitcnt lgkmcnt(0)
R4_S_WAIT_KMCNT 4                               ;= s_waitcnt lgkmcnt(0)
R4_S_WAIT_KMCNT 31                              ;= s_waitcnt lgkmcnt(0)
R4_S_WAIT_LOADCNT_DSCNT 0                       ;= s_waitcnt vmcnt(0) lgkmcnt(0)
R4_S_WAIT_LOADCNT_DSCNT 0x1503                  ;= s_waitcnt vmcnt(21) lgkmcnt(3)
R4_S_WAIT_LOADCNT_DSCNT 17, 43                  ;= s_waitcnt vmcnt(17) lgkmcnt(43)
R4_S_WAIT_LOADCNT -1                            ;! load count out of range
R4_S_WAIT_LOADCNT 64                            ;! load count out of range
R4_S_WAIT_STORECNT -1                           ;! store count out of range
R4_S_WAIT_STORECNT 64                           ;! store count out of range
R4_S_WAIT_DSCNT -1                              ;! DS count out of range
R4_S_WAIT_DSCNT 64                              ;! DS count out of range
R4_S_WAIT_KMCNT -1                              ;! KM count out of range
R4_S_WAIT_KMCNT 32                              ;! KM count out of range
R4_S_WAIT_LOADCNT_DSCNT 0x4000                  ;! load count out of range
R4_S_WAIT_LOADCNT_DSCNT 0x40                    ;! DS count out of range
R4_S_WAIT_LOADCNT_DSCNT 64, 1                   ;! load count out of range
R4_S_WAIT_LOADCNT_DSCNT 0, 64                   ;! DS count out of range

R4_S_BRANCH t_next                              ;= s_branch 0
R4_S_BRANCH $                                   ;= s_branch -1
R4_S_CBRANCH_SCC0 t_next                        ;= s_cbranch_scc0 0
R4_S_CBRANCH_SCC1 t_next+16                     ;= s_cbranch_scc1 4
R4_S_CBRANCH_VCCZ t_next                        ;= s_cbranch_vccz 0
R4_S_CBRANCH_VCCNZ t_next                       ;= s_cbranch_vccnz 0
R4_S_CBRANCH_EXECZ t_next                       ;= s_cbranch_execz 0
R4_S_CBRANCH_EXECNZ t_next                      ;= s_cbranch_execnz 0
R4_S_MOV_B32 2, S_TTMP9                         ;= s_mov_b32 s2, s2
R4_S_MOV_B32 36, S_TTMP9                        ;= s_mov_b32 s36, s2
R4_S_MOV_B32 S_M0, S_NULL                       ;= s_mov_b32 m0, null
R4_S_MOV_B32 S_EXEC_LO, 14                      ;= s_mov_b32 exec_lo, s14
R4_S_MOV_B32 S_VCC_HI, R_NEG(16)                ;= s_mov_b32 vcc_hi, -16
R4_S_MOV_B32_LIT 102, 0xdeadbeef                ;= s_mov_b32 s102, 0xdeadbeef
R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO              ;= s_and_saveexec_b32 s14, vcc_lo
R4_S_ADD_CO_U32 6, 6, 14                        ;= s_add_u32 s6, s6, s14
R4_S_ADD_CO_U32 48, 0, R_IMM(64)                ;= s_add_u32 s48, s0, 64
R4_S_SUB_CO_U32 6, 9, 14                        ;= s_sub_u32 s6, s9, s14
R4_S_ADD_CO_CI_U32 7, 7, R_IMM(0)               ;= s_addc_u32 s7, s7, 0
R4_S_LSHL_B32 3, 2, R_IMM(8)                    ;= s_lshl_b32 s3, s2, 8
R4_S_LSHR_B32 2, S_TTMP9, R_IMM(3)              ;= s_lshr_b32 s2, s2, 3
R4_S_AND_B32 3, S_TTMP9, R_IMM(7)               ;= s_and_b32 s3, s2, 7
R4_S_OR_B32 24, 24, 26                          ;= s_or_b32 s24, s24, s26
R4_S_XOR_B32 54, 46, 58                         ;= s_xor_b32 s54, s46, s58
R4_S_AND_NOT1_B32 S_EXEC_LO, S_EXEC_LO, S_VCC_LO ;= s_andn2_b32 exec_lo, exec_lo, vcc_lo
R4_S_MUL_I32 13, 12, R_IMM(34)                  ;= s_mul_i32 s13, s12, 34
R4_S_CMP_EQ_U32 15, R_IMM(0)                    ;= s_cmp_eq_u32 s15, 0
R4_S_CMP_GE_U32 41, 37                          ;= s_cmp_ge_u32 s41, s37
R4_S_CMP_LT_U32 15, 12                          ;= s_cmp_lt_u32 s15, s12

R4_S_LOAD_B32 101, 98, 0xfffff                  ;= s_load_dword s101, s[98:99], 0xfffff
R4_S_LOAD_B32 7, 0, -1048576                    ;= s_load_dword s7, s[0:1], -0x100000
R4_S_LOAD_B64 4, 2, -8                          ;= s_load_dwordx2 s[4:5], s[2:3], -8
R4_S_LOAD_B96 20, 6, 4                          ;= s_load_dwordx2 s[20:21], s[6:7], 4
                                                ;= s_load_dword s22, s[6:7], 12
R4_S_LOAD_B96 0, 0, 0                           ;= s_load_dword s2, s[0:1], 8
                                                ;= s_load_dwordx2 s[0:1], s[0:1], 0
R4_S_LOAD_B96 8, 10, -8                         ;= s_load_dwordx2 s[8:9], s[10:11], -8
                                                ;= s_load_dword s10, s[10:11], 0
R4_S_LOAD_B128 4, 0, 0                          ;= s_load_dwordx4 s[4:7], s[0:1], 0
R4_S_LOAD_B256 8, 4, 0x20                       ;= s_load_dwordx8 s[8:15], s[4:5], 0x20
R4_S_LOAD_B96 5, 0, 0                           ;! R4_S_LOAD_B96: destination must be even
R4_S_LOAD_B32 2, 0, 0x100000                    ;! SMEM offset out of signed 21-bit range
R4_S_LOAD_B64 4, 0, -1048577                    ;! SMEM offset out of signed 21-bit range
R4_S_LOAD_B96 4, 0, 0xffff8                     ;! SMEM offset out of signed 21-bit range
R4_S_LOAD_B128 4, 0, 0x100000                   ;! SMEM offset out of signed 21-bit range
R4_S_LOAD_B256 8, 0, -1048577                   ;! SMEM offset out of signed 21-bit range

R4_V_MOV_B32_E32 255, R_VSRC(250)               ;= v_mov_b32_e32 v255, v250
R4_V_MOV_B32_E32 20, 105                        ;= v_mov_b32_e32 v20, s105
R4_V_MOV_B32_E32 3, R_IMM(0)                    ;= v_mov_b32_e32 v3, 0
R4_V_MOV_B32_LIT 4, 0xff800000                  ;= v_mov_b32_e32 v4, 0xff800000
R4_V_READFIRSTLANE_B32 53, 254                  ;= v_readfirstlane_b32 s53, v254
R4_V_CVT_F32_I32_E32 3, R_VSRC(3)               ;= v_cvt_f32_i32_e32 v3, v3
R4_V_CVT_F32_U32_E32 8, 10                      ;= v_cvt_f32_u32_e32 v8, s10
R4_V_CVT_I32_F32_E32 4, R_VSRC(9)               ;= v_cvt_i32_f32_e32 v4, v9
R4_V_CVT_F32_F16_E32 2, R_VSRC(127)             ;= v_cvt_f32_f16_e32 v2, v127
R4_V_RNDNE_F32_E32 2, R_VSRC(7)                 ;= v_rndne_f32_e32 v2, v7
R4_V_EXP_F32_E32 5, R_VSRC(5)                   ;= v_exp_f32_e32 v5, v5
R4_V_LOG_F32_E32 5, R_VSRC(6)                   ;= v_log_f32_e32 v5, v6
R4_V_RCP_F32_E32 5, R_VSRC(255)                 ;= v_rcp_f32_e32 v5, v255
R4_V_RSQ_F32_E32 7, R_VSRC(7)                   ;= v_rsq_f32_e32 v7, v7
R4_V_SIN_F32_E32 6, R_VSRC(3)                   ;= v_sin_f32_e32 v6, v3
R4_V_COS_F32_E32 5, R_VSRC(3)                   ;= v_cos_f32_e32 v5, v3
R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 5            ;= v_cndmask_b32_e32 v1, v1, v5, vcc_lo
R4_V_ADD_F32_E32 5, R_F1, 5                     ;= v_add_f32_e32 v5, 1.0, v5
R4_V_ADD_F32_E32 7, 11, 7                       ;= v_add_f32_e32 v7, s11, v7
R4_V_ADD_F32_LIT 1, 0x3f000001, 2               ;= v_add_f32_e32 v1, 0x3f000001, v2
R4_V_SUB_F32_E32 9, R_VSRC(9), 10               ;= v_sub_f32_e32 v9, v9, v10
R4_V_SUBREV_F32_E32 9, R_VSRC(9), 10            ;= v_subrev_f32_e32 v9, v9, v10
R4_V_MUL_F32_E32 3, R_INV2PI, 3                 ;= v_mul_f32_e32 v3, 0.15915494, v3
R4_V_MUL_F32_E32 3, R_FN1, 3                    ;= v_mul_f32_e32 v3, -1.0, v3
R4_V_MUL_F32_LIT 5, 0xbfb8aa3b, 3               ;= v_mul_f32_e32 v5, 0xbfb8aa3b, v3
R4_V_MIN_NUM_F32_E32 6, R_VSRC(1), 5            ;= v_min_f32_e32 v6, v1, v5
R4_V_MAX_NUM_F32_E32 6, R_VSRC(1), 5            ;= v_max_f32_e32 v6, v1, v5
R4_V_LSHLREV_B32_E32 9, 4, 200                  ;= v_lshlrev_b32_e32 v9, s4, v200
R4_V_LSHRREV_B32_E32 14, R_IMM(4), 6            ;= v_lshrrev_b32_e32 v14, 4, v6
R4_V_ASHRREV_I32_E32 14, R_IMM(4), 6            ;= v_ashrrev_i32_e32 v14, 4, v6
R4_V_AND_B32_E32 13, R_IMM(15), 6               ;= v_and_b32_e32 v13, 15, v6
R4_V_OR_B32_E32 13, R_VSRC(1), 6                ;= v_or_b32_e32 v13, v1, v6
R4_V_XOR_B32_E32 7, R_IMM(32), 0                ;= v_xor_b32_e32 v7, 32, v0
R4_V_ADD_NC_U32_E32 2, 3, 0                     ;= v_add_nc_u32_e32 v2, s3, v0
R4_V_SUB_NC_U32_E32 7, 3, 0                     ;= v_sub_nc_u32_e32 v7, s3, v0
R4_V_FMAC_F32_E32 1, R_VSRC(5), 6               ;= v_fmac_f32_e32 v1, v5, v6

R4_V_CMP_LT_F32_E32 R_VSRC(5), 1                ;= v_cmp_lt_f32_e32 vcc_lo, v5, v1
R4_V_CMP_GT_F32_E32 R_F05, 1                    ;= v_cmp_gt_f32_e32 vcc_lo, 0.5, v1
R4_V_CMP_LT_U32_E32 10, 2                       ;= v_cmp_lt_u32_e32 vcc_lo, s10, v2
R4_V_CMP_EQ_U32_E32 R_IMM(0), 0                 ;= v_cmp_eq_u32_e32 vcc_lo, 0, v0
R4_V_CMP_LE_U32_E32 10, 2                       ;= v_cmp_le_u32_e32 vcc_lo, s10, v2
R4_V_CMP_GT_U32_E32 10, 1                       ;= v_cmp_gt_u32_e32 vcc_lo, s10, v1
R4_V_CMP_NE_U32_E32 R_IMM(0), 3                 ;= v_cmp_ne_u32_e32 vcc_lo, 0, v3
R4_V_CMP_GE_U32_E32 R_VSRC(255), 201            ;= v_cmp_ge_u32_e32 vcc_lo, v255, v201
R4_V_MAD_U32_U24 1, R_VSRC(0), R_IMM(3), 2      ;= v_mad_u32_u24 v1, v0, 3, s2
R4_V_BFE_U32 1, R_VSRC(2), R_IMM(8), R_IMM(4)   ;= v_bfe_u32 v1, v2, 8, 4
R4_V_BFE_I32 1, R_VSRC(2), R_IMM(8), R_IMM(4)   ;= v_bfe_i32 v1, v2, 8, 4
R4_V_FMA_F32 1, R_VSRC(2), 3, R_VSRC(4)         ;= v_fma_f32 v1, v2, s3, v4
R4_V_MUL_LO_U32 10, R_VSRC(3), R_IMM(40)        ;= v_mul_lo_u32 v10, v3, 40
R4_V_PERM_B32 251, R_VSRC(202), R_VSRC(3), 99   ;= v_perm_b32 v251, v202, v3, s99
R4_V_DOT4_I32_I8 22, R_VSRC(18), R_VSRC(16), R_IMM(0) ;= v_dot4_i32_i8 v22, v18, v16, 0
R4_V_DOT4_I32_I8 22, R_VSRC(19), R_VSRC(17), R_VSRC(22) ;= v_dot4_i32_i8 v22, v19, v17, v22
R4_V_DOT4_I32_IU8 22, R_VSRC(19), R_VSRC(17), R_VSRC(22) ;= v_dot4_u32_u8 v22, v19, v17, v22

R4_DS_STORE_B32 6, 1, 0                         ;= ds_write_b32 v6, v1
R4_DS_STORE_B32 6, 2, 1024                      ;= ds_write_b32 v6, v2 offset:1024
R4_DS_LOAD_B32 8, 7, 65532                      ;= ds_read_b32 v8, v7 offset:65532
R4_DS_BPERMUTE_B32 8, 7, 1                      ;= ds_bpermute_b32 v8, v7, v1
R4_V_ADD_F32_DPP 2, 1, 3, 0x164                 ;= v_add_f32_dpp v2, v1, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
R4_WAVE32_SUM_F32 7, 12                         ;= v_add_f32_dpp v7, v7, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
                                                ;= v_add_f32_dpp v7, v7, v7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
                                                ;= v_add_f32_dpp v7, v7, v7 row_xmask:4 row_mask:0xf bank_mask:0xf
                                                ;= v_add_f32_dpp v7, v7, v7 row_xmask:8 row_mask:0xf bank_mask:0xf
                                                ;= v_mov_b32_e32 v12, 64
                                                ;= ds_bpermute_b32 v12, v12, v7
                                                ;= s_waitcnt lgkmcnt(0)
                                                ;= v_add_f32_e32 v7, v7, v12
R4_ROUTER_BROADCAST_MASK_WINNER 7, 8, 13, 14, 0, 6, 9, 2, 12 ;= v_readfirstlane_b32 s13, v7
                                                ;= v_readfirstlane_b32 s14, v8
                                                ;= v_mov_b32_e32 v7, s13
                                                ;= v_mov_b32_e32 v8, s14
                                                ;= v_mov_b32_e32 v6, v0
                                                ;= v_cmp_eq_u32_e32 vcc_lo, s13, v6
                                                ;= v_cndmask_b32_e32 v9, v9, v12, vcc_lo
                                                ;= v_add_nc_u32_e32 v6, 32, v6
                                                ;= v_cmp_eq_u32_e32 vcc_lo, s13, v6
                                                ;= v_cndmask_b32_e32 v10, v10, v12, vcc_lo

R4_GLOBAL_LOAD_U8 6, 0, 6, 16                   ;= global_load_ubyte v6, v0, s[6:7] offset:16
R4_GLOBAL_LOAD_I8 3, 0, 6, 2                    ;= global_load_sbyte v3, v0, s[6:7] offset:2
R4_GLOBAL_LOAD_U16 2, 1, 6, -2                  ;= global_load_ushort v2, v1, s[6:7] offset:-2
R4_GLOBAL_LOAD_B32 1, 2, 4, 0                   ;= global_load_dword v1, v2, s[4:5]
R4_GLOBAL_LOAD_B64 16, 11, 8, -2048             ;= global_load_dwordx2 v[16:17], v11, s[8:9] offset:-2048
R4_GLOBAL_LOAD_B128 8, 1, 2, 2047               ;= global_load_dwordx4 v[8:11], v1, s[2:3] offset:2047
R4_GLOBAL_LOAD_B128 1, 5, S_NULL, 0             ;= global_load_dwordx4 v[1:4], v[5:6], off
R4_GLOBAL_STORE_B32 3, 7, 4, 1024               ;= global_store_dword v3, v7, s[4:5] offset:1024
R4_GLOBAL_STORE_B32 4, 4, S_NULL, -4            ;= global_store_dword v[4:5], v4, off offset:-4
R4_GLOBAL_LOAD_B32 1, 2, 4, 2048                ;= v_add_nc_u32_e32 v2, 2048, v2
                                                ;= global_load_dword v1, v2, s[4:5]
                                                ;= v_sub_nc_u32_e64 v2, v2, 2048
R4_GLOBAL_LOAD_B64 12, 10, 6, -2049             ;= v_add_nc_u32_e32 v10, -2048, v10
                                                ;= global_load_dwordx2 v[12:13], v10, s[6:7] offset:-1
                                                ;= v_sub_nc_u32_e64 v10, v10, -2048
R4_GLOBAL_STORE_B32 250, 12, 94, (3*4096+16)   ;= v_add_nc_u32_e32 v250, 12288, v250
                                                ;= global_store_dword v250, v12, s[94:95] offset:16
                                                ;= v_sub_nc_u32_e64 v250, v250, 12288
R4_GLOBAL_LOAD_U8 2, 2, 6, 4097                 ;= v_add_nc_u32_e32 v2, 4096, v2
                                                ;= global_load_ubyte v2, v2, s[6:7] offset:1
R4_GLOBAL_LOAD_B128 8, 11, 2, 8192              ;= v_add_nc_u32_e32 v11, 8192, v11
                                                ;= global_load_dwordx4 v[8:11], v11, s[2:3]
R4_GLOBAL_STORE_B32 6, 6, 0, 2048               ;! folded global store: vaddr overlaps vdata
R4_GLOBAL_LOAD_B32 1, 2, S_NULL, 2048           ;! 64-bit vaddr requires carry
R4_GLOBAL_STORE_B32 2, 1, S_NULL, -2049         ;! 64-bit vaddr requires carry

; Wide stores and DPP moves used by the fast kernels and EXL3.
R4_GLOBAL_STORE_B64 9, 21, 6, -1024             ;= global_store_dwordx2 v9, v[21:22], s[6:7] offset:-1024
R4_GLOBAL_STORE_B64 2, 20, S_NULL, 16           ;= global_store_dwordx2 v[2:3], v[20:21], off offset:16
R4_GLOBAL_STORE_B64 22, 21, 6, 2048             ;! folded global store: vaddr overlaps vdata
R4_GLOBAL_STORE_B128 3, 20, 4, 512              ;= global_store_dwordx4 v3, v[20:23], s[4:5] offset:512
R4_GLOBAL_STORE_B128 1, 92, 44, (15*512)        ;= v_add_nc_u32_e32 v1, 6144, v1
                                                ;= global_store_dwordx4 v1, v[92:95], s[44:45] offset:1536
                                                ;= v_sub_nc_u32_e64 v1, v1, 6144
R4_GLOBAL_STORE_B128 95, 92, 44, 4096           ;! folded global store: vaddr overlaps vdata
R4_GLOBAL_STORE_B128 4, 8, S_NULL, -4096        ;! 64-bit vaddr requires carry
R4_V_MOV_B32_DPP 8, 16, 0                      ;= v_mov_b32_dpp v8, v16 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf
R4_V_MOV_B32_DPP 9, 13, 0xff                   ;= v_mov_b32_dpp v9, v13 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf
R4_V_MOV_B32_DPP 10, 17, 0x168                 ;= v_mov_b32_dpp v10, v17 row_xmask:8 row_mask:0xf bank_mask:0xf

; VOPD reads both old destinations before either write.
R4_V_DUAL_MUL_F32 32, R_VSRC(5), 32, 33, R_VSRC(5), 33 ;= v_mul_f32_e32 v32, v5, v32
                                                ;= v_mul_f32_e32 v33, v5, v33
R4_V_DUAL_FMAC_F32 24, R_VSRC(8), 32, 25, R_VSRC(8), 33 ;= v_fmac_f32_e32 v24, v8, v32
                                                ;= v_fmac_f32_e32 v25, v8, v33
R4_V_DUAL_MUL_F32 4, R_VSRC(9), 8, 5, R_VSRC(4), 11 ;= v_mul_f32_e32 v5, v4, v11
                                                ;= v_mul_f32_e32 v4, v9, v8
R4_V_DUAL_FMAC_F32 4, R_VSRC(9), 10, 5, R_VSRC(8), 4 ;= v_fmac_f32_e32 v5, v8, v4
                                                ;= v_fmac_f32_e32 v4, v9, v10
R4_V_DUAL_MUL_F32 4, R_VSRC(5), 8, 5, R_VSRC(7), 11 ;= v_mul_f32_e32 v4, v5, v8
                                                ;= v_mul_f32_e32 v5, v7, v11
R4_V_DUAL_MUL_F32 4, R_VSRC(1), 8, 4, R_VSRC(7), 11 ;! split VOPD: destinations overlap
R4_V_DUAL_FMAC_F32 4, R_VSRC(5), 8, 5, R_VSRC(4), 11 ;! split VOPD: dependency cycle

; EXL3-only encodings.
R4_V_ALIGNBIT_B32 12, R_VSRC(9), R_VSRC(11), R_IMM(30) ;= v_alignbit_b32 v12, v9, v11, 30
R4_V_SAD_U8 29, R_VSRC(29), R_IMM(0), 42       ;= v_sad_u8 v29, v29, 0, s42
R4_V_SAD_HI_U8 7, R_VSRC(29), R_IMM(0), R_VSRC(28) ;= v_sad_hi_u8 v7, v29, 0, v28
R4_V_PK_FMA_F16 21, R_VSRC(22), R_VSRC(23), R_VSRC(24) ;= v_pk_fma_f16 v21, v22, v23, v24
R4_V_DOT2_F32_F16 32, R_VSRC(23), R_VSRC(24), R_VSRC(32) ;= v_dot2_f32_f16 v32, v23, v24, v32
R4_V_CVT_F16_F32_E32 30, R_VSRC(140)           ;= v_cvt_f16_f32_e32 v30, v140
R4_V_CVT_PK_RTZ_F16_F32_E32 11, R_VSRC(15), 18 ;= v_cvt_pkrtz_f16_f32_e32 v11, v15, v18
R4_DS_STORE_B64 4, 14, 512                     ;= ds_write_b64 v4, v[14:15] offset:512
R4_DS_LOAD_B64 8, 6, 32                        ;= ds_read_b64 v[8:9], v6 offset:32
R4_S_MUL_HI_U32 6, 7, 8                        ;= s_mul_hi_u32 s6, s7, s8
R4_S_BITCMP1_B32 43, R_IMM(31)                 ;= s_bitcmp1_b32 s43, 31
R4_S_CTZ_I32_B32 4, 22                         ;= s_ff1_i32_b32 s4, s22
R4_V_MUL_U32_U24_E32 96, R_IMM(16), 12         ;= v_mul_u32_u24_e32 v96, 16, v12
R4_V_LSHL_OR_B32 1, R_VSRC(2), R_IMM(16), R_VSRC(4) ;= v_lshl_or_b32 v1, v2, 16, v4
R4_V_PK_ADD_F16 21, R_VSRC(24), R_VSRC(25)     ;= v_pk_add_f16 v21, v24, v25
R4_DS_LOAD_B128 16, 20, 0x800                  ;= ds_read_b128 v[16:19], v20 offset:2048
R4_V_MAX_NUM_F32_DPP 28, 28, 28, 0x164         ;= v_max_f32_dpp v28, v28, v28 row_xmask:4 row_mask:0xf bank_mask:0xf
R4_V_WMMA_I32_16X16X16_I8 16, R_VSRC(26), R_VSRC(24), R_VSRC(16) ;! R4_V_WMMA_I32_16X16X16_I8: not available on gfx1030
