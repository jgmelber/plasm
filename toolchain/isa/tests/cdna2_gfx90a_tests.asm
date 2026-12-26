; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; CDNA2 encoders and emulations. Run with cdna4_verify.py --mcpu gfx90a
; --tests toolchain/isa/tests/cdna2_gfx90a_tests.asm (plus the shared suite).
CDNA4_KERNEL_DESC 256, 16, 65536, 64, 16, 0x80, 64 ;~ vgpr=64 agpr=64 sgpr=16 kernarg=16 lds=65536 tgid=1
CDNA4_KERNEL_DESC 256, 32, 0, 256, 96, 0x80, 256   ;~ vgpr=256 agpr=256 sgpr=96 kernarg=32 lds=0 tgid=1
CDNA4_KERNEL_DESC 256, 16, 65537, 64, 16, 0x80     ;! 0..65536 bytes LDS
CDNA4_KERNEL_DESC 256, 16, -1, 64, 16, 0x80        ;! 0..65536 bytes LDS
CDNA4_KERNEL_DESC 256, 16, 0, 256, 16, 0x80, 257   ;! accum_offset + agprs exceeds 512

; Unsupported instructions and kernel-local aliases.
C4_V_PERMLANE16_SWAP_B32 1, 2                      ;! C4_PERMLANE16_SWAP_X
C4_V_PERMLANE32_SWAP_B32 1, 2                      ;! C4_PERMLANE32_SWAP_X
C4_V_DOT2C_F32_BF16 7, 20, 8                       ;! C4_DOT2C_F32_BF16_X
C4_V_CVT_PK_BF16_F32 1, R_VSRC(2), R_VSRC(3)       ;! C4_CVT_PK_BF16_F32_X
C4_V_MFMA_F32_16X16X32_BF16 0, R_VSRC(4), R_VSRC(8), R_IMM(0) ;! C4_MFMA_F32_16X16X32_BF16_X
C4_V_MFMA_I32_16X16X32_I8 0, R_VSRC(8), R_VSRC(10), R_VSRC(4) ;! C4_MFMA_I32_16X16X32_I8_X
MFMA_I32_16X16X32_I8 0, R_VSRC(8), R_VSRC(10), R_IMM(0)       ;! C4_MFMA_I32_16X16X32_I8_X
C4_V_MFMA_I32_32X32X16_I8 0, R_VSRC(16), R_VSRC(18), R_IMM(0) ;! no 32x32x16 i8 MFMA
C4_V_MFMA_F32_16X16X8_XF32 0, R_VSRC(4), R_VSRC(6), R_IMM(0)  ;! no XF32 MFMA
C4_V_MFMA_F32_32X32X4_XF32 0, R_VSRC(16), R_VSRC(18), R_IMM(0) ;! no XF32 MFMA
C4_V_MOV_B64 0, R_VSRC(2)                         ;! use two C4_V_MOV_B32
C4_V_LSHL_ADD_U64 0, R_VSRC(2), R_IMM(2), R_VSRC(4) ;! no v_lshl_add_u64
C4_S_GETREG_XCC_ID 4                              ;! no hardware register
C4_DS_PK_ADD_F16 1, 2, 0                          ;! no ds_pk_add
C4_DS_PK_ADD_BF16 1, 2, 0                         ;! no ds_pk_add
C4_DS_PK_ADD_RTN_F16 3, 1, 2, 0                   ;! no ds_pk_add
C4_DS_PK_ADD_RTN_BF16 3, 1, 2, 0                  ;! no ds_pk_add
C4_GLOBAL_ATOMIC_PK_ADD_BF16 1, 2, 4, 0, 0        ;! no global_atomic_pk_add_bf16
C4_GLOBAL_LOAD_LDS_UBYTE 7, 4, 0, 0               ;! no global_load_lds
C4_GLOBAL_LOAD_LDS_SBYTE 7, 4, 0, 0               ;! no global_load_lds
C4_GLOBAL_LOAD_LDS_USHORT 7, 4, 0, 0              ;! no global_load_lds
C4_GLOBAL_LOAD_LDS_SSHORT 7, 4, 0, 0              ;! no global_load_lds
C4_GLOBAL_LOAD_LDS_DWORD 7, 4, 16, CPOL_SYS       ;! no global_load_lds
C4_GLOBAL_LOAD_LDS_DWORDX4 8, 14, 0, 0            ;! no global_load_lds
GLOBAL_LOAD_LDS_DWORDX4 8, 14, 0                  ;! no global_load_lds
GLD_LDS_X4 8, 14                                  ;! no global_load_lds
C4_BUFFER_INV CPOL_SYS                            ;! C4_SYSTEM_ACQUIRE
C4_BUFFER_INV_L1                                  ;! C4_AGENT_ACQUIRE
C4_BUFFER_INV_SC1                                 ;! C4_AGENT_ACQUIRE
C4_BUFFER_WBL2_SC1                                ;! C4_AGENT_RELEASE
C4_BUFFER_WBL2 CPOL_SYS                           ;! C4_SYSTEM_RELEASE

C4_V_CVT_PK_FP8_F32 7, R_VSRC(4), R_VSRC(1), 0    ;! gfx90a (CDNA2) has no FP8
C4_V_CVT_PK_FP8_F32 7, R_VSRC(4), R_VSRC(1), 1    ;! gfx90a (CDNA2) has no FP8
C4_V_CVT_F32_FP8 4, R_VSRC(3)                     ;! gfx90a (CDNA2) has no FP8
C4_V_CVT_PK_BF8_F32 7, R_VSRC(4), R_VSRC(1), 0    ;! gfx90a (CDNA2) has no FP8
C4_V_CVT_F32_BF8 4, R_VSRC(3)                     ;! gfx90a (CDNA2) has no FP8
C4_V_CVT_PK_F32_FP8 4, R_VSRC(3)                  ;! gfx90a (CDNA2) has no FP8
C4_V_CVT_PK_F32_BF8 4, R_VSRC(3)                  ;! gfx90a (CDNA2) has no FP8
C4_V_CVT_SR_FP8_F32 4, R_VSRC(3), R_VSRC(2)       ;! gfx90a (CDNA2) has no FP8
C4_V_CVT_SR_BF8_F32 4, R_VSRC(3), R_VSRC(2)       ;! gfx90a (CDNA2) has no FP8
C4_V_MFMA_F32_16X16X32_FP8_FP8 0, R_VSRC(8), R_VSRC(10), R_VSRC(4) ;! gfx90a (CDNA2) has no FP8
C4_V_MFMA_F32_16X16X32_FP8_BF8 0, R_VSRC(8), R_VSRC(10), R_VSRC(4) ;! gfx90a (CDNA2) has no FP8
C4_V_MFMA_F32_16X16X32_BF8_FP8 0, R_VSRC(8), R_VSRC(10), R_VSRC(4) ;! gfx90a (CDNA2) has no FP8
C4_V_MFMA_F32_16X16X32_BF8_BF8 0, R_VSRC(8), R_VSRC(10), R_VSRC(4) ;! gfx90a (CDNA2) has no FP8
C4_V_MFMA_F32_32X32X16_FP8_FP8 0, R_VSRC(16), R_VSRC(18), R_IMM(0) ;! gfx90a (CDNA2) has no FP8
C4_V_MFMA_F32_32X32X16_FP8_BF8 0, R_VSRC(16), R_VSRC(18), R_IMM(0) ;! gfx90a (CDNA2) has no FP8
C4_V_MFMA_F32_32X32X16_BF8_FP8 0, R_VSRC(16), R_VSRC(18), R_IMM(0) ;! gfx90a (CDNA2) has no FP8
C4_V_MFMA_F32_32X32X16_BF8_BF8 0, R_VSRC(16), R_VSRC(18), R_IMM(0) ;! gfx90a (CDNA2) has no FP8
C4_V_MFMA_F32_16X16X32_FP8 0, R_VSRC(8), R_VSRC(10), R_IMM(0) ;! gfx90a (CDNA2) has no FP8
C4_V_MFMA_F32_16X16X128_FP8 0, 4, 12, R_IMM(0)    ;! gfx90a (CDNA2) has no FP8
C4_MFMA_F32_16X16X128_FP8_X 8, 16, 32, R_IMM(0)   ;! gfx90a (CDNA2) has no FP8
C4_SPLIT_MFMA 8, 16, 32, R_IMM(0), 8              ;! gfx90a (CDNA2) has no FP8

; Low-level forms also used by extension macros.
C4_MFMA 0xAE, 0, R_VSRC(8), R_VSRC(10), R_VSRC(0) ;! gfx90a (CDNA2) has no FP8
C4_MFMA 0xB5, 0, R_VSRC(4), R_VSRC(8), R_IMM(0)   ;! C4_MFMA_F32_16X16X32_BF16_X
C4_MFMA 0xD6, 0, R_VSRC(4), R_VSRC(6), R_IMM(0)   ;! unsupported MFMA opcode
C4_MFMA 0xD7, 0, R_VSRC(4), R_VSRC(6), R_IMM(0)   ;! C4_MFMA_I32_16X16X32_I8_X
C4_MFMA 0xE1, 0, R_VSRC(4), R_VSRC(6), R_IMM(0)   ;! _1k
C4_MFMA 0xF3, 0, R_VSRC(4), R_VSRC(6), R_IMM(0)   ;! gfx90a (CDNA2) has no FP8
C4_VOP1 0x54, 1, R_VSRC(2)                        ;! gfx90a (CDNA2) has no FP8
C4_VOP1 0x38, 0, R_VSRC(2)                        ;! use two C4_V_MOV_B32
C4_VOP1_DPP 0x59, 0, 2, 0x140, 15, 15, 0         ;! C4_PERMLANE16_SWAP_X
C4_VOP2 0x16, 1, R_VSRC(2), 3                     ;! C4_DOT2C_F32_BF16_X
C4_VOP3 0x178, 0, R_VSRC(2), 0, 0                 ;! use two C4_V_MOV_B32
C4_VOP3 0x208, 0, R_VSRC(2), R_IMM(2), R_VSRC(4)  ;! no v_lshl_add_u64
C4_VOP3 0x2A2, 1, R_VSRC(2), R_VSRC(3), 0         ;! gfx90a (CDNA2) has no FP8
C4_VOP3 0x3F3, 0, R_VSRC(8), R_VSRC(10), R_VSRC(0) ;! use C4_VOP3P or C4_MFMA
C4_VOP3P 0x2D, 0, R_VSRC(8), R_VSRC(10), R_VSRC(0), 0 ;! gfx90a (CDNA2) has no FP8
C4_VOP3P 0x57, 0, R_VSRC(8), R_VSRC(10), R_VSRC(0), 0 ;! C4_MFMA_I32_16X16X32_I8_X
C4_VOP3P 0x73, 0, R_VSRC(8), R_VSRC(10), R_VSRC(0), 0 ;! gfx90a (CDNA2) has no FP8
C4_GLOBAL 0x2A, 0, 1, 0, 4, 0, 0                 ;! no global_load_lds
C4_GLOBAL 0x52, 0, 1, 2, 4, 0, 0                 ;! global_atomic_pk_add_bf16
C4_DS 0x18, 0, 1, 2, 0, 0                        ;! no ds_pk_add

; Recheck the shared cache-policy cases with gfx90a operands, plus SC1
; without SC0, non-temporal stores, and returning vs no-return atomics.
C4_GLOBAL_LOAD_DWORDX2 2, 0, 6, 8, CPOL_SC0        ;= global_load_dwordx2 v[2:3], v0, s[6:7] offset:8 glc
C4_GLOBAL_LOAD_DWORDX4 0, 4, 0, 16, CPOL_SC0|CPOL_NT|CPOL_SC1 ;= global_load_dwordx4 v[0:3], v4, s[0:1] offset:16 glc slc
C4_GLOBAL_LOAD_DWORDX4 8, 1, 2, -16, CPOL_NT       ;= global_load_dwordx4 v[8:11], v1, s[2:3] offset:-16 slc
C4_GLOBAL_STORE_DWORD 0, 1, 4, 0, CPOL_SYS         ;= global_store_dword v0, v1, s[4:5] glc
C4_GLOBAL_STORE_DWORD 3, 7, 4, 4092, CPOL_SC1      ;= global_store_dword v3, v7, s[4:5] offset:4092 glc
C4_GLOBAL_LOAD_DWORD 12, 3, 4, -4096, CPOL_SC1     ;= global_load_dword v12, v3, s[4:5] offset:-4096 glc
C4_GLOBAL_LOAD_UBYTE 6, 0, 127, 0, CPOL_SYS        ;= global_load_ubyte v6, v[0:1], off glc
C4_GLOBAL_LOAD_SBYTE 3, 0, 6, 2, CPOL_SC1|CPOL_NT  ;= global_load_sbyte v3, v0, s[6:7] offset:2 glc slc
C4_GLOBAL_LOAD_USHORT 2, 1, 6, 0, CPOL_NT          ;= global_load_ushort v2, v1, s[6:7] slc
C4_GLOBAL_STORE_DWORDX2 1, 4, 2, 0, CPOL_SC0       ;= global_store_dwordx2 v1, v[4:5], s[2:3] glc
C4_GLOBAL_STORE_DWORDX4 1, 4, 2, 16, CPOL_SC1|CPOL_NT ;= global_store_dwordx4 v1, v[4:7], s[2:3] offset:16 glc slc
C4_GLOBAL 0x18, 0, 3, 5, 4, 1, CPOL_NT            ;= global_store_byte v3, v5, s[4:5] offset:1 slc
C4_GLOBAL 0x1B, 0, 3, 5, 4, 2, CPOL_SYS           ;= global_store_short_d16_hi v3, v5, s[4:5] offset:2 glc
C4_GLOBAL 0x4B, 3, 1, 2, 4, 0, CPOL_SC0|CPOL_SC1  ;= global_atomic_inc v3, v1, v2, s[4:5] glc
C4_GLOBAL 0x4B, 3, 1, 2, 4, 0, CPOL_SC1           ;= global_atomic_inc v1, v2, s[4:5]
C4_GLOBAL 0x42, 5, 1, 6, 18, 0, CPOL_SC0          ;= global_atomic_add v5, v1, v6, s[18:19] glc
C4_GLOBAL 0x42, 5, 1, 6, 18, 0, CPOL_SC1|CPOL_NT  ;= global_atomic_add v1, v6, s[18:19] slc
C4_GLOBAL 0x42, 5, 1, 6, 18, 0, CPOL_SYS|CPOL_NT  ;= global_atomic_add v5, v1, v6, s[18:19] glc slc
C4_GLOBAL 0x4D, 0, 1, 2, 4, 0, 0                  ;= global_atomic_add_f32 v1, v2, s[4:5]
C4_GLOBAL 0x4D, 7, 1, 2, 4, 4, CPOL_SYS           ;= global_atomic_add_f32 v7, v1, v2, s[4:5] offset:4 glc
C4_GLOBAL 0x4E, 0, 1, 2, 4, 0, CPOL_SC1           ;= global_atomic_pk_add_f16 v1, v2, s[4:5]
C4_GLOBAL 0x41, 3, 1, 2, 4, 0, CPOL_SYS           ;= global_atomic_cmpswap v3, v1, v[2:3], s[4:5] glc
C4_GLOBAL 0x62, 4, 1, 2, 4, 0, CPOL_SC1           ;= global_atomic_add_x2 v1, v[2:3], s[4:5]
C4_BUFFER_WBINVL1_VOL                             ;= buffer_wbinvl1_vol
C4_BUFFER_INVL2                                   ;= buffer_invl2
C4_BUFFER_WBL2                                    ;= buffer_wbl2
C4_AGENT_RELEASE                                  ;= s_waitcnt vmcnt(0)
C4_AGENT_ACQUIRE                                  ;= buffer_wbinvl1_vol
C4_SYSTEM_RELEASE                                 ;= buffer_wbl2
                                                  ;= s_waitcnt vmcnt(0)
C4_SYSTEM_ACQUIRE                                 ;= buffer_invl2
                                                  ;= buffer_wbinvl1_vol

; Scalar paths, high registers, negative branch displacements, split vmcnt.
C4_S_NOP 2                                        ;= s_nop 2
C4_S_ENDPGM                                       ;= s_endpgm
C4_S_BARRIER                                      ;= s_barrier
C4_SOPP 0x0E, 1                                   ;= s_sleep 1
C4_S_WAITCNT 49, 13                               ;= s_waitcnt vmcnt(49) lgkmcnt(13)
C4_S_WAITCNT_VMCNT 32                             ;= s_waitcnt vmcnt(32)
C4_S_WAITCNT_LGKMCNT 14                           ;= s_waitcnt lgkmcnt(14)
C4_S_BRANCH t_next-4                              ;= s_branch -1
C4_S_CBRANCH_SCC0 t_next-8                        ;= s_cbranch_scc0 -2
C4_S_CBRANCH_SCC1 t_next+8                        ;= s_cbranch_scc1 2
C4_S_CBRANCH_VCCZ t_next-12                       ;= s_cbranch_vccz -3
C4_S_CBRANCH_VCCNZ t_next+12                      ;= s_cbranch_vccnz 3
C4_S_CBRANCH_EXECZ t_next-16                      ;= s_cbranch_execz -4
C4_S_CBRANCH_EXECNZ t_next+16                     ;= s_cbranch_execnz 4
C4_S_LOAD_DWORD 101, 2, 0x100                     ;= s_load_dword s101, s[2:3], 0x100
C4_S_LOAD_DWORDX2 100, 0, 0x38                    ;= s_load_dwordx2 s[100:101], s[0:1], 0x38
C4_S_LOAD_DWORDX4 92, 0, 0x70                     ;= s_load_dwordx4 s[92:95], s[0:1], 0x70
C4_S_LOAD_DWORDX8 88, 0, 0x80                     ;= s_load_dwordx8 s[88:95], s[0:1], 0x80
C4_S_LOAD_DWORDX16 80, 0, 0xC0                    ;= s_load_dwordx16 s[80:95], s[0:1], 0xc0
C4_S_MOV_B32 101, R_IMM(64)                       ;= s_mov_b32 s101, 64
C4_S_MOV_B32_LIT 100, 0xFFFF0000                  ;= s_mov_b32 s100, 0xffff0000
C4_S_AND_SAVEEXEC_B64 96, 100                     ;= s_and_saveexec_b64 s[96:97], s[100:101]
C4_S_ADD_U32 101, 101, R_NEG(1)                   ;= s_add_u32 s101, s101, -1
C4_S_ADD_U32_LIT 100, 2, 4096                     ;= s_add_u32 s100, s2, 0x1000
C4_S_SUB_U32 100, 2, R_IMM(64)                    ;= s_sub_u32 s100, s2, 64
C4_S_ADDC_U32 101, 101, R_IMM(0)                  ;= s_addc_u32 s101, s101, 0
C4_S_AND_B32 14, 100, R_IMM(15)                   ;= s_and_b32 s14, s100, 15
C4_S_AND_B64 96, S_EXEC, S_VCC                    ;= s_and_b64 s[96:97], exec, vcc
C4_S_ANDN2_B64 96, S_EXEC, 100                    ;= s_andn2_b64 s[96:97], exec, s[100:101]
C4_S_OR_B32 101, 101, R_IMM(1)                    ;= s_or_b32 s101, s101, 1
C4_S_OR_B64 S_EXEC, 96, S_VCC                     ;= s_or_b64 exec, s[96:97], vcc
C4_S_XOR_B32 100, 6, R_NEG(1)                     ;= s_xor_b32 s100, s6, -1
C4_S_LSHR_B32 12, 101, R_IMM(31)                  ;= s_lshr_b32 s12, s101, 31
C4_S_LSHL_B32 20, 2, R_IMM(6)                     ;= s_lshl_b32 s20, s2, 6
C4_S_MUL_I32 20, 2, R_IMM(64)                     ;= s_mul_i32 s20, s2, 64
C4_S_MUL_I32_LIT 30, 2, 2048                      ;= s_mul_i32 s30, s2, 0x800
C4_S_MIN_U32 40, 41, R_IMM(32)                    ;= s_min_u32 s40, s41, 32
C4_S_MAX_U32 40, 41, R_IMM(32)                    ;= s_max_u32 s40, s41, 32
C4_S_CSELECT_B32 40, R_NEG(1), R_IMM(0)           ;= s_cselect_b32 s40, -1, 0
C4_S_BFE_U32_LIT 44, 2, 0x20010                   ;= s_bfe_u32 s44, s2, 0x20010
C4_S_CMP_EQ_U32 101, R_NEG(1)                     ;= s_cmp_eq_u32 s101, -1
C4_S_CMP_LG_U32 101, R_IMM(0)                     ;= s_cmp_lg_u32 s101, 0
C4_S_CMP_GT_U32 101, R_IMM(32)                    ;= s_cmp_gt_u32 s101, 32
C4_S_CMP_GE_U32 101, R_IMM(64)                    ;= s_cmp_ge_u32 s101, 64
C4_S_CMP_LT_U32 101, R_IMM(16)                    ;= s_cmp_lt_u32 s101, 16
C4_S_CMP_LE_U32 101, R_IMM(8)                     ;= s_cmp_le_u32 s101, 8
C4_SOP1 0x0D, 40, S_VCC                           ;= s_bcnt1_i32_b64 s40, vcc
C4_SOP1 0x11, 42, 98                              ;= s_ff1_i32_b64 s42, s[98:99]
C4_SOP2 0x2C, 100, 2, 5                           ;= s_mul_hi_u32 s100, s2, s5

; VALU sources at the inline / SGPR / VGPR field boundaries.
C4_V_MOV_B32 255, R_VSRC(0)                       ;= v_mov_b32_e32 v255, v0
C4_V_MOV_B32_LIT 255, 0x7FC00000                  ;= v_mov_b32_e32 v255, 0x7fc00000
C4_V_READFIRSTLANE_B32 101, R_VSRC(255)           ;= v_readfirstlane_b32 s101, v255
C4_V_READLANE_B32 101, 255, 8                     ;= v_readlane_b32 s101, v255, s8
C4_V_CVT_F32_I32 255, R_VSRC(254)                 ;= v_cvt_f32_i32_e32 v255, v254
C4_V_CVT_F32_U32 253, R_VSRC(255)                 ;= v_cvt_f32_u32_e32 v253, v255
C4_V_CVT_I32_F32 254, R_VSRC(252)                 ;= v_cvt_i32_f32_e32 v254, v252
C4_V_CVT_F32_F16 252, R_VSRC(255)                 ;= v_cvt_f32_f16_e32 v252, v255
C4_V_CVT_F16_F32 255, R_VSRC(255)                 ;= v_cvt_f16_f32_e32 v255, v255
C4_V_RNDNE_F32 255, R_VSRC(253)                   ;= v_rndne_f32_e32 v255, v253
C4_V_EXP_F32 150, R_VSRC(151)                     ;= v_exp_f32_e32 v150, v151
C4_V_LOG_F32 150, R_VSRC(151)                     ;= v_log_f32_e32 v150, v151
C4_V_RCP_F32 150, R_VSRC(151)                     ;= v_rcp_f32_e32 v150, v151
C4_V_RSQ_F32 150, R_VSRC(151)                     ;= v_rsq_f32_e32 v150, v151
C4_V_SQRT_F32 150, R_VSRC(151)                    ;= v_sqrt_f32_e32 v150, v151
C4_V_SIN_F32 150, R_VSRC(151)                     ;= v_sin_f32_e32 v150, v151
C4_V_COS_F32 150, R_VSRC(151)                     ;= v_cos_f32_e32 v150, v151
C4_V_FREXP_MANT_F32 150, R_VSRC(151)              ;= v_frexp_mant_f32_e32 v150, v151
C4_V_CNDMASK_B32 254, R_IMM(0), 255               ;= v_cndmask_b32_e32 v254, 0, v255, vcc
C4_V_ADD_F32 253, R_FN05, 255                     ;= v_add_f32_e32 v253, -0.5, v255
C4_V_ADD_F32_LIT 254, 0x447A0000, 255             ;= v_add_f32_e32 v254, 0x447a0000, v255
C4_V_SUB_F32 253, R_F05, 255                      ;= v_sub_f32_e32 v253, 0.5, v255
C4_V_SUBREV_F32 253, R_F1, 255                    ;= v_subrev_f32_e32 v253, 1.0, v255
C4_V_MUL_F32 253, R_F2, 255                       ;= v_mul_f32_e32 v253, 2.0, v255
C4_V_MUL_F32_LIT 253, 0xC1000000, 255             ;= v_mul_f32_e32 v253, 0xc1000000, v255
C4_V_MIN_F32 253, R_F4, 255                       ;= v_min_f32_e32 v253, 4.0, v255
C4_V_MAX_F32 253, R_FN4, 255                      ;= v_max_f32_e32 v253, -4.0, v255
C4_V_FMAC_F32 253, R_FN2, 255                     ;= v_fmac_f32_e32 v253, -2.0, v255
C4_V_LSHRREV_B32 252, R_IMM(31), 255              ;= v_lshrrev_b32_e32 v252, 31, v255
C4_V_ASHRREV_I32 252, R_IMM(31), 255              ;= v_ashrrev_i32_e32 v252, 31, v255
C4_V_LSHLREV_B32 252, R_IMM(16), 255              ;= v_lshlrev_b32_e32 v252, 16, v255
C4_V_AND_B32 252, R_IMM(63), 255                  ;= v_and_b32_e32 v252, 63, v255
C4_V_OR_B32 252, 101, 255                         ;= v_or_b32_e32 v252, s101, v255
C4_V_XOR_B32 252, R_NEG(1), 255                   ;= v_xor_b32_e32 v252, -1, v255
C4_V_ADD_U32 252, R_IMM(64), 255                  ;= v_add_u32_e32 v252, 64, v255
C4_V_SUB_U32 252, R_NEG(16), 255                  ;= v_sub_u32_e32 v252, -16, v255
C4_V_CMP_LT_F32 R_F05, 255                        ;= v_cmp_lt_f32_e32 vcc, 0.5, v255
C4_V_CMP_GT_F32 R_FN1, 255                        ;= v_cmp_gt_f32_e32 vcc, -1.0, v255
C4_V_CMP_LT_U32 R_IMM(64), 255                    ;= v_cmp_lt_u32_e32 vcc, 64, v255
C4_V_CMP_EQ_U32 101, 255                          ;= v_cmp_eq_u32_e32 vcc, s101, v255
C4_V_CMP_LE_U32 R_VSRC(254), 255                  ;= v_cmp_le_u32_e32 vcc, v254, v255
C4_V_CMP_GT_U32 R_IMM(0), 255                     ;= v_cmp_gt_u32_e32 vcc, 0, v255
C4_V_CMP_NE_U32 R_NEG(1), 255                     ;= v_cmp_ne_u32_e32 vcc, -1, v255
C4_V_CMP_GE_U32 R_VSRC(255), 254                  ;= v_cmp_ge_u32_e32 vcc, v255, v254
C4_V_CMP_E64 C4_OP_CMP_EQ_U32, 100, R_VSRC(255), R_IMM(0) ;= v_cmp_eq_u32_e64 s[100:101], v255, 0
C4_V_BFE_U32 253, R_VSRC(255), R_IMM(16), R_IMM(1) ;= v_bfe_u32 v253, v255, 16, 1
C4_V_BFE_I32 253, R_VSRC(255), R_IMM(24), R_IMM(8) ;= v_bfe_i32 v253, v255, 24, 8
C4_V_MAD_U32_U24 255, 101, R_VSRC(253), R_VSRC(254) ;= v_mad_u32_u24 v255, s101, v253, v254
C4_V_FMA_F32 255, R_VSRC(253), R_F05, R_VSRC(255) ;= v_fma_f32 v255, v253, 0.5, v255
C4_V_MAX3_F32 255, R_VSRC(252), R_VSRC(253), R_VSRC(254) ;= v_max3_f32 v255, v252, v253, v254
C4_V_PERM_B32 255, R_VSRC(254), R_VSRC(253), 101  ;= v_perm_b32 v255, v254, v253, s101
C4_V_LSHL_ADD_U32 255, R_VSRC(255), R_IMM(4), 101 ;= v_lshl_add_u32 v255, v255, 4, s101
C4_V_ADD3_U32 255, R_VSRC(253), 101, R_VSRC(254)  ;= v_add3_u32 v255, v253, s101, v254
C4_V_MUL_LO_U32 255, R_VSRC(254), 101             ;= v_mul_lo_u32 v255, v254, s101
C4_V_MUL_HI_U32 255, R_VSRC(254), 101             ;= v_mul_hi_u32 v255, v254, s101
C4_V_LDEXP_F32 252, R_VSRC(255), R_NEG(3)         ;= v_ldexp_f32 v252, v255, -3
C4_V_CVT_PKRTZ_F16_F32 255, R_VSRC(252), R_VSRC(253) ;= v_cvt_pkrtz_f16_f32 v255, v252, v253
C4_V_DOT4_I32_I8 255, R_VSRC(252), R_VSRC(253), R_VSRC(255) ;= v_dot4_i32_i8 v255, v252, v253, v255
C4_VOP1 0x1B, 4, R_VSRC(7)                        ;= v_fract_f32_e32 v4, v7
C4_VOP2 0x19, 1, R_VSRC(9), 3                     ;= v_add_co_u32_e32 v1, vcc, v9, v3
C4_VOP2 0x1C, 2, R_IMM(0), 4                      ;= v_addc_co_u32_e32 v2, vcc, 0, v4, vcc
C4_VOPC 0x42, R_VSRC(1), 2                        ;= v_cmp_eq_f32_e32 vcc, v1, v2
C4_VOP3 0x28A, 7, 12, R_IMM(63), 0                ;= v_writelane_b32 v7, s12, 63
C4_VOP3 0x28B, 1, R_VSRC(2), R_IMM(0), 0          ;= v_bcnt_u32_b32 v1, v2, 0
C4_VOP3P 0x30, 8, R_VSRC(2), 4, R_VSRC(6), 5     ;= v_pk_fma_f32 v[8:9], v[2:3], s[4:5], v[6:7] op_sel_hi:[1,0,1]
C4_VOP3P 0x55, 0, R_VSRC(8), R_VSRC(10), R_VSRC(0), 0 ;= v_mfma_i32_16x16x16i8 v[0:3], v8, v10, v[0:3]

C4_DS_WRITE_B8 255, 254, 65535                    ;= ds_write_b8 v255, v254 offset:65535
C4_DS_WRITE_B32 255, 254, 65532                   ;= ds_write_b32 v255, v254 offset:65532
C4_DS_WRITE_B64 0, 254, 65528                     ;= ds_write_b64 v0, v[254:255] offset:65528
C4_DS_WRITE_B128 0, 252, 65520                    ;= ds_write_b128 v0, v[252:255] offset:65520
C4_DS_READ_B32 255, 0, 65532                      ;= ds_read_b32 v255, v0 offset:65532
C4_DS_READ_B64 254, 0, 65528                      ;= ds_read_b64 v[254:255], v0 offset:65528
C4_DS_READ_B128 252, 0, 65520                     ;= ds_read_b128 v[252:255], v0 offset:65520
C4_DS 0x00, 0, 1, 2, 0, 128                       ;= ds_add_u32 v1, v2 offset:128
C4_DS 0x20, 4, 1, 2, 0, 256                       ;= ds_add_rtn_u32 v4, v1, v2 offset:256
C4_DS_SWIZZLE_B32 13, 17, C4_SWIZZLE_XOR(16)       ;= ds_swizzle_b32 v13, v17 offset:swizzle(SWAP,16)
C4_DS_PERMUTE_B32 4, 254, 0                        ;= ds_permute_b32 v4, v254, v0
C4_DS_BPERMUTE_B32 11, 3, 100                      ;= ds_bpermute_b32 v11, v3, v100
C4_V_MBCNT_LO_U32_B32 9, R_NEG(1), R_IMM(0)        ;= v_mbcnt_lo_u32_b32 v9, -1, 0
C4_V_MBCNT_HI_U32_B32 9, R_NEG(1), R_VSRC(9)       ;= v_mbcnt_hi_u32_b32 v9, -1, v9
C4_S_MOV_B64 24, R_NEG(1)                          ;= s_mov_b64 s[24:25], -1
C4_V_CNDMASK_B32_E64 1, R_VSRC(1), R_VSRC(3), 10  ;= v_cndmask_b32_e64 v1, v1, v3, s[10:11]

C4_VOP1_DPP 0x01, 1, 2, DPP_ROW_BCAST15, 0xA, 0xF, 0 ;= v_mov_b32_dpp v1, v2 row_bcast:15 row_mask:0xa bank_mask:0xf
C4_VOP2_DPP 0x00, 1, 2, 3, DPP_ROW_SHR(1), 15, 15, 0 ;= v_cndmask_b32_dpp v1, v2, v3, vcc row_shr:1 row_mask:0xf bank_mask:0xf
C4_V_MOV_B32_DPP 200, 201, DPP_ROW_MIRROR         ;= v_mov_b32_dpp v200, v201 row_mirror row_mask:0xf bank_mask:0xf
C4_V_ADD_F32_DPP 255, 255, 255, DPP_ROW_SHR(8)    ;= v_add_f32_dpp v255, v255, v255 row_shr:8 row_mask:0xf bank_mask:0xf
C4_V_MAX_F32_DPP 10, 11, 12, DPP_ROW_HALF_MIRROR  ;= v_max_f32_dpp v10, v11, v12 row_half_mirror row_mask:0xf bank_mask:0xf
C4_HAZ_TRANS                                      ;= s_nop 0
C4_HAZ_VALU_SGPR                                  ;= s_nop 1
C4_HAZ_VALU_SGPR_VMEM                             ;= s_nop 4
C4_HAZ_VALU_SGPR_LANESEL                          ;= s_nop 3
C4_HAZ_STORE_DATA                                 ;= s_nop 1
C4_HAZ_DOT                                        ;= s_nop 2
C4_HAZ_DPP                                        ;= s_nop 1
C4_HAZ_EXEC_DPP                                   ;= s_nop 4
C4_HAZ_READLANE                                   ;= s_nop 0
C4_HAZ_MFMA16                                     ;= s_nop 7
                                                  ;= s_nop 2

C4_XOR_SHUF_X 5, 5, 31, 7                         ;= ds_swizzle_b32 v5, v5 offset:0x7c1f
                                                   ;= s_waitcnt lgkmcnt(0)
C4_XOR_SHUF_X 5, 5, 63, 7                         ;= v_mbcnt_lo_u32_b32 v7, -1, 0
                                                   ;= v_mbcnt_hi_u32_b32 v7, -1, v7
                                                   ;= v_xor_b32_e32 v7, 63, v7
                                                   ;= v_lshlrev_b32_e32 v7, 2, v7
                                                   ;= ds_bpermute_b32 v5, v7, v5
                                                   ;= s_waitcnt lgkmcnt(0)
C4_XOR_SHUF_X 5, 5, 0, 7                          ;! m must be 1..63
C4_XOR_SHUF_X 5, 5, 64, 7                         ;! m must be 1..63
C4_XOR_SHUF_X 5, 7, 32, 7                         ;! vT must not alias vS
C4_PERMLANE16_SWAP_X 1, 2, 3, 4, 9                ;! even scratch SGPR pair
C4_PERMLANE32_SWAP_X 1, 2, 3, 2, 10               ;! distinct VGPRs
C4_PERMLANE16_SWAP_X 1, 2, 3, 4, 10               ;= ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,16)
                                                   ;= ds_swizzle_b32 v4, v1 offset:swizzle(SWAP,16)
                                                   ;= s_mov_b32 s10, 0xffff0000
                                                   ;= s_mov_b32 s11, s10
                                                   ;= s_waitcnt lgkmcnt(0)
                                                   ;= v_cndmask_b32_e64 v1, v1, v3, s[10:11]
                                                   ;= v_cndmask_b32_e64 v2, v4, v2, s[10:11]
C4_PERMLANE32_SWAP_X 1, 2, 3, 4, 10               ;= v_mbcnt_lo_u32_b32 v4, -1, 0
                                                   ;= v_mbcnt_hi_u32_b32 v4, -1, v4
                                                   ;= v_xor_b32_e32 v4, 32, v4
                                                   ;= v_lshlrev_b32_e32 v4, 2, v4
                                                   ;= ds_bpermute_b32 v3, v4, v2
                                                   ;= ds_bpermute_b32 v4, v4, v1
                                                   ;= s_mov_b32 s10, 0
                                                   ;= s_mov_b32 s11, -1
                                                   ;= s_waitcnt lgkmcnt(0)
                                                   ;= v_cndmask_b32_e64 v1, v1, v3, s[10:11]
                                                   ;= v_cndmask_b32_e64 v2, v4, v2, s[10:11]

C4_RED_PL16 C4_RED_ADD_F32, 1, 2                  ;= ds_swizzle_b32 v2, v1 offset:swizzle(SWAP,16)
                                                   ;= s_waitcnt lgkmcnt(0)
                                                   ;= s_nop 1
                                                   ;= v_add_f32_dpp v1, v1, v2 quad_perm:[0,1,2,3] row_mask:0x5 bank_mask:0xf
                                                   ;= s_nop 1
                                                   ;= v_add_f32_dpp v1, v2, v1 quad_perm:[0,1,2,3] row_mask:0xa bank_mask:0xf
C4_RED_PL32 C4_RED_MAX_F32, 8, 11                 ;= v_mbcnt_lo_u32_b32 v11, -1, 0
                                                   ;= v_mbcnt_hi_u32_b32 v11, -1, v11
                                                   ;= v_xor_b32_e32 v11, 32, v11
                                                   ;= v_lshlrev_b32_e32 v11, 2, v11
                                                   ;= ds_bpermute_b32 v11, v11, v8
                                                   ;= s_waitcnt lgkmcnt(0)
                                                   ;= s_nop 1
                                                   ;= v_max_f32_dpp v8, v8, v11 quad_perm:[0,1,2,3] row_mask:0x3 bank_mask:0xf
                                                   ;= s_nop 1
                                                   ;= v_max_f32_dpp v8, v11, v8 quad_perm:[0,1,2,3] row_mask:0xc bank_mask:0xf

C4_V_ACCVGPR_READ_B32 4, 19                          ;= v_accvgpr_read_b32 v4, a19
C4_V_ACCVGPR_WRITE_B32 20, R_VSRC(11)                ;= v_accvgpr_write_b32 a20, v11
C4_V_ACCVGPR_WRITE_B32 20, R_IMM(0)                  ;= v_accvgpr_write_b32 a20, 0
C4_V_ACCVGPR_MOV_B32 7, 20                           ;= v_accvgpr_mov_b32 a7, a20
C4_V_PK_FMA_F32 0, R_VSRC(2), R_VSRC(4), R_VSRC(6)   ;= v_pk_fma_f32 v[0:1], v[2:3], v[4:5], v[6:7]
C4_V_PK_FMA_F32 0, R_VSRC(2), R_VSRC(4), R_VSRC(6), 6 ;= v_pk_fma_f32 v[0:1], v[2:3], v[4:5], v[6:7] op_sel_hi:[0,1,1]
C4_V_PK_MUL_F32 8, R_VSRC(2), R_VSRC(4)              ;= v_pk_mul_f32 v[8:9], v[2:3], v[4:5]
C4_V_PK_ADD_F32 0, R_VSRC(2), R_VSRC(4)              ;= v_pk_add_f32 v[0:1], v[2:3], v[4:5]

C4_V_MFMA_F32_4X4X1_F32     4, R_VSRC(1), R_VSRC(2), R_VSRC(4) ;= v_mfma_f32_4x4x1f32 v[4:7], v1, v2, v[4:7]
C4_V_MFMA_F32_16X16X4_F32   0, R_VSRC(8), R_VSRC(9), R_IMM(0)  ;= v_mfma_f32_16x16x4f32 v[0:3], v8, v9, 0
C4_V_MFMA_F32_16X16X16_BF16 0, R_VSRC(8), R_VSRC(10), R_VSRC(4) ;= v_mfma_f32_16x16x16bf16_1k v[0:3], v[8:9], v[10:11], v[4:7]
C4_V_MFMA_F32_16X16X16_F16  0, R_VSRC(8), R_VSRC(10), R_VSRC(4) ;= v_mfma_f32_16x16x16f16 v[0:3], v[8:9], v[10:11], v[4:7]
C4_V_MFMA_F32_32X32X8_BF16  0, R_VSRC(16), R_VSRC(18), R_IMM(0) ;= v_mfma_f32_32x32x8bf16_1k v[0:15], v[16:17], v[18:19], 0
C4_V_MFMA_F32_32X32X8_F16   0, R_VSRC(16), R_VSRC(18), R_IMM(0) ;= v_mfma_f32_32x32x8f16 v[0:15], v[16:17], v[18:19], 0
C4_V_MFMA_I32_16X16X16_I8   0, R_VSRC(8), R_VSRC(10), R_VSRC(4) ;= v_mfma_i32_16x16x16i8 v[0:3], v8, v10, v[4:7]
C4_V_MFMA_I32_16X16X16_I8 R_ASRC(0), R_ASRC(9), R_VSRC(11), R_ASRC(4) ;= v_mfma_i32_16x16x16i8 a[0:3], a9, v11, a[4:7]
C4_V_MFMA_F32_16X16X16_BF16 0, R_VSRC(8), R_ASRC(10), R_IMM(0) ;= v_mfma_f32_16x16x16bf16_1k v[0:3], v[8:9], a[10:11], 0
C4_V_MFMA_F32_32X32X8_BF16 R_ASRC(0), R_VSRC(16), R_VSRC(18), R_ASRC(0) ;= v_mfma_f32_32x32x8bf16_1k a[0:15], v[16:17], v[18:19], a[0:15]
C4_V_MFMA_F32_16X16X16_BF16 0, R_VSRC(8), R_VSRC(10), R_ASRC(4) ;! same register bank

C4_MFMA_F32_16X16X32_BF16_X 176, R_VSRC(112), R_VSRC(128), R_VSRC(176) ;= s_nop 1
    ;= v_mfma_f32_16x16x16bf16_1k v[176:179], v[112:113], v[128:129], v[176:179]
    ;= v_mfma_f32_16x16x16bf16_1k v[176:179], v[114:115], v[130:131], v[176:179]
    ;= s_nop 7
    ;= s_nop 2
C4_SPLIT_MFMA 0, 4, 8, R_IMM(0), 4 ;= s_nop 1
    ;= v_mfma_f32_16x16x16bf16_1k v[0:3], v[4:5], v[8:9], 0
    ;= v_mfma_f32_16x16x16bf16_1k v[0:3], v[6:7], v[10:11], v[0:3]
    ;= s_nop 7
    ;= s_nop 2
C4_MFMA_F32_16X16X32_BF16_X 0, R_VSRC(2), R_VSRC(8), R_IMM(0) ;! D must not overlap A/B
C4_MFMA_F32_16X16X32_BF16_X 0, 4, 8, R_IMM(0)                 ;! even, in-range VGPR tuples
C4_MFMA_F32_16X16X32_BF16_X 0, R_VSRC(4), R_VSRC(8), R_VSRC(5) ;! register C must be an even VGPR tuple

C4_MFMA_I32_16X16X32_I8_X 0, R_VSRC(8), R_VSRC(10), R_VSRC(4) ;= s_nop 1
    ;= v_mfma_i32_16x16x16i8 v[0:3], v8, v10, v[4:7]
    ;= v_mfma_i32_16x16x16i8 v[0:3], v9, v11, v[0:3]
    ;= s_nop 7
    ;= s_nop 2
C4_MFMA_I32_16X16X32_I8_X 248+4, R_VSRC(248), R_VSRC(250), R_IMM(0) ;= s_nop 1
    ;= v_mfma_i32_16x16x16i8 v[252:255], v248, v250, 0
    ;= v_mfma_i32_16x16x16i8 v[252:255], v249, v251, v[252:255]
    ;= s_nop 7
    ;= s_nop 2
C4_MFMA_I32_16X16X32_I8_X R_ASRC(0), R_ASRC(8), R_VSRC(0), R_ASRC(4) ;= s_nop 1
    ;= v_mfma_i32_16x16x16i8 a[0:3], a8, v0, a[4:7]
    ;= v_mfma_i32_16x16x16i8 a[0:3], a9, v1, a[0:3]
    ;= s_nop 7
    ;= s_nop 2
C4_MFMA_I32_16X16X32_I8_X 4, R_VSRC(254), R_ASRC(254), R_VSRC(4) ;= s_nop 1
    ;= v_mfma_i32_16x16x16i8 v[4:7], v254, a254, v[4:7]
    ;= v_mfma_i32_16x16x16i8 v[4:7], v255, a255, v[4:7]
    ;= s_nop 7
    ;= s_nop 2
C4_MFMA_I32_16X16X32_I8_X 0, R_VSRC(2), R_VSRC(8), R_IMM(0)    ;! D must not overlap A/B
C4_MFMA_I32_16X16X32_I8_X 0, R_VSRC(4), R_VSRC(9), R_IMM(0)    ;! even, in-range R_VSRC or R_ASRC pairs
C4_MFMA_I32_16X16X32_I8_X 254, R_VSRC(4), R_VSRC(8), R_IMM(0)  ;! even, in-range register tuple
C4_MFMA_I32_16X16X32_I8_X 0, 4, 8, R_IMM(0)                    ;! R_VSRC or R_ASRC pairs
C4_MFMA_I32_16X16X32_I8_X 0, R_VSRC(4), R_VSRC(8), R_VSRC(254) ;! register C must be an even, in-range tuple
C4_MFMA_I32_16X16X32_I8_X 0, R_VSRC(4), R_VSRC(8), R_ASRC(4)   ;! same register bank

C4_CVT_PK_BF16_F32_X 2, R_VSRC(2), R_VSRC(3), 4, 5 ;= v_bfe_u32 v4, v2, 16, 1
    ;= v_add_u32_e32 v4, 0x7fff, v4
    ;= v_add_u32_e32 v4, v2, v4
    ;= v_bfe_u32 v5, v2, 0, 31
    ;= v_sub_u32_e32 v5, 0x7f800000, v5
    ;= v_ashrrev_i32_e32 v5, 31, v5
    ;= v_bfi_b32 v4, v5, v2, v4
    ;= v_and_b32_e32 v5, 0x400000, v5
    ;= v_or_b32_e32 v4, v5, v4
    ;= v_bfe_u32 v5, v3, 16, 1
    ;= v_add_u32_e32 v5, 0x7fff, v5
    ;= v_add_u32_e32 v5, v3, v5
    ;= v_bfe_u32 v2, v3, 0, 31
    ;= v_sub_u32_e32 v2, 0x7f800000, v2
    ;= v_ashrrev_i32_e32 v2, 31, v2
    ;= v_bfi_b32 v5, v2, v3, v5
    ;= v_and_b32_e32 v2, 0x400000, v2
    ;= v_or_b32_e32 v5, v2, v5
    ;= v_mov_b32_e32 v2, 0x07060302
    ;= v_perm_b32 v2, v5, v4, v2
C4_CVT_PK_BF16_F32_X 2, 21, R_VSRC(2), 4, 5 ;= v_bfe_u32 v5, v2, 16, 1
    ;= v_add_u32_e32 v5, 0x7fff, v5
    ;= v_add_u32_e32 v5, v2, v5
    ;= v_bfe_u32 v4, v2, 0, 31
    ;= v_sub_u32_e32 v4, 0x7f800000, v4
    ;= v_ashrrev_i32_e32 v4, 31, v4
    ;= v_bfi_b32 v5, v4, v2, v5
    ;= v_and_b32_e32 v4, 0x400000, v4
    ;= v_or_b32_e32 v5, v4, v5
    ;= v_bfe_u32 v4, s21, 16, 1
    ;= v_add_u32_e32 v4, 0x7fff, v4
    ;= v_add_u32_e32 v4, s21, v4
    ;= v_bfe_u32 v2, s21, 0, 31
    ;= v_sub_u32_e32 v2, 0x7f800000, v2
    ;= v_ashrrev_i32_e32 v2, 31, v2
    ;= v_bfi_b32 v4, v2, s21, v4
    ;= v_and_b32_e32 v2, 0x400000, v2
    ;= v_or_b32_e32 v4, v2, v4
    ;= v_mov_b32_e32 v2, 0x07060302
    ;= v_perm_b32 v2, v5, v4, v2
C4_CVT_PK_BF16_F32_X 8, R_VSRC(8), R_VSRC(8), 4, 5 ;= v_bfe_u32 v4, v8, 16, 1
    ;= v_add_u32_e32 v4, 0x7fff, v4
    ;= v_add_u32_e32 v4, v8, v4
    ;= v_bfe_u32 v5, v8, 0, 31
    ;= v_sub_u32_e32 v5, 0x7f800000, v5
    ;= v_ashrrev_i32_e32 v5, 31, v5
    ;= v_bfi_b32 v4, v5, v8, v4
    ;= v_and_b32_e32 v5, 0x400000, v5
    ;= v_or_b32_e32 v4, v5, v4
    ;= v_mov_b32_e32 v8, 0x03020302
    ;= v_perm_b32 v8, v4, v4, v8
C4_DOT2C_F32_BF16_X 2, R_VSRC(2), 3, 4, 5 ;= v_lshlrev_b32_e32 v4, 16, v2
    ;= v_lshlrev_b32_e32 v5, 16, v3
    ;= v_fma_f32 v5, v4, v5, v2
    ;= v_and_b32_e32 v4, 0xffff0000, v2
    ;= v_and_b32_e32 v2, 0xffff0000, v3
    ;= v_fma_f32 v2, v4, v2, v5
C4_DOT2C_F32_BF16_X 7, 20, 8, 4, 5 ;= v_lshlrev_b32_e64 v4, 16, s20
    ;= v_lshlrev_b32_e32 v5, 16, v8
    ;= v_fma_f32 v5, v4, v5, v7
    ;= v_mov_b32_e32 v4, s20
    ;= v_and_b32_e32 v4, 0xffff0000, v4
    ;= v_and_b32_e32 v7, 0xffff0000, v8
    ;= v_fma_f32 v7, v4, v7, v5
C4_CVT_PK_BF16_F32_X 1, R_VSRC(2), R_VSRC(3), 4, 1 ;! distinct scratch VGPRs
C4_DOT2C_F32_BF16_X 1, R_VSRC(2), 3, 4, 3          ;! distinct scratch VGPRs

; Reductions: row tree, then ordered low/high row and half pairs.
C4_ROW16_SUM_F32 5, 13 ;= s_nop 1
    ;= v_add_f32_dpp v5, v5, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_add_f32_dpp v5, v5, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_add_f32_dpp v5, v5, v5 row_half_mirror row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_add_f32_dpp v5, v5, v5 row_mirror row_mask:0xf bank_mask:0xf
C4_ROW16_MAX_F32 8, 13 ;= s_nop 1
    ;= v_max_f32_dpp v8, v8, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_max_f32_dpp v8, v8, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_max_f32_dpp v8, v8, v8 row_half_mirror row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_max_f32_dpp v8, v8, v8 row_mirror row_mask:0xf bank_mask:0xf
C4_ROW16_RED C4_RED_ADD_U32, 14, 15 ;= s_nop 1
    ;= v_add_u32_dpp v14, v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_add_u32_dpp v14, v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_add_u32_dpp v14, v14, v14 row_half_mirror row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_add_u32_dpp v14, v14, v14 row_mirror row_mask:0xf bank_mask:0xf
C4_HALF32_SUM_F32 5, 13 ;= s_nop 1
    ;= v_add_f32_dpp v5, v5, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_add_f32_dpp v5, v5, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_add_f32_dpp v5, v5, v5 row_half_mirror row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_add_f32_dpp v5, v5, v5 row_mirror row_mask:0xf bank_mask:0xf
    ;= ds_swizzle_b32 v13, v5 offset:swizzle(SWAP,16)
    ;= s_waitcnt lgkmcnt(0)
    ;= s_nop 1
    ;= v_add_f32_dpp v5, v5, v13 quad_perm:[0,1,2,3] row_mask:0x5 bank_mask:0xf
    ;= s_nop 1
    ;= v_add_f32_dpp v5, v13, v5 quad_perm:[0,1,2,3] row_mask:0xa bank_mask:0xf
C4_HALF32_MAX_F32 8, 13 ;= s_nop 1
    ;= v_max_f32_dpp v8, v8, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_max_f32_dpp v8, v8, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_max_f32_dpp v8, v8, v8 row_half_mirror row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_max_f32_dpp v8, v8, v8 row_mirror row_mask:0xf bank_mask:0xf
    ;= ds_swizzle_b32 v13, v8 offset:swizzle(SWAP,16)
    ;= s_waitcnt lgkmcnt(0)
    ;= s_nop 1
    ;= v_max_f32_dpp v8, v8, v13 quad_perm:[0,1,2,3] row_mask:0x5 bank_mask:0xf
    ;= s_nop 1
    ;= v_max_f32_dpp v8, v13, v8 quad_perm:[0,1,2,3] row_mask:0xa bank_mask:0xf
C4_HALF32_RED C4_RED_MIN_F32, 14, 15 ;= s_nop 1
    ;= v_min_f32_dpp v14, v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_min_f32_dpp v14, v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_min_f32_dpp v14, v14, v14 row_half_mirror row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_min_f32_dpp v14, v14, v14 row_mirror row_mask:0xf bank_mask:0xf
    ;= ds_swizzle_b32 v15, v14 offset:swizzle(SWAP,16)
    ;= s_waitcnt lgkmcnt(0)
    ;= s_nop 1
    ;= v_min_f32_dpp v14, v14, v15 quad_perm:[0,1,2,3] row_mask:0x5 bank_mask:0xf
    ;= s_nop 1
    ;= v_min_f32_dpp v14, v15, v14 quad_perm:[0,1,2,3] row_mask:0xa bank_mask:0xf
C4_WAVE64_SUM_F32 5, 13 ;= s_nop 1
    ;= v_add_f32_dpp v5, v5, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_add_f32_dpp v5, v5, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_add_f32_dpp v5, v5, v5 row_half_mirror row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_add_f32_dpp v5, v5, v5 row_mirror row_mask:0xf bank_mask:0xf
    ;= ds_swizzle_b32 v13, v5 offset:swizzle(SWAP,16)
    ;= s_waitcnt lgkmcnt(0)
    ;= s_nop 1
    ;= v_add_f32_dpp v5, v5, v13 quad_perm:[0,1,2,3] row_mask:0x5 bank_mask:0xf
    ;= s_nop 1
    ;= v_add_f32_dpp v5, v13, v5 quad_perm:[0,1,2,3] row_mask:0xa bank_mask:0xf
    ;= v_mbcnt_lo_u32_b32 v13, -1, 0
    ;= v_mbcnt_hi_u32_b32 v13, -1, v13
    ;= v_xor_b32_e32 v13, 32, v13
    ;= v_lshlrev_b32_e32 v13, 2, v13
    ;= ds_bpermute_b32 v13, v13, v5
    ;= s_waitcnt lgkmcnt(0)
    ;= s_nop 1
    ;= v_add_f32_dpp v5, v5, v13 quad_perm:[0,1,2,3] row_mask:0x3 bank_mask:0xf
    ;= s_nop 1
    ;= v_add_f32_dpp v5, v13, v5 quad_perm:[0,1,2,3] row_mask:0xc bank_mask:0xf
C4_WAVE64_MAX_F32 8, 13 ;= s_nop 1
    ;= v_max_f32_dpp v8, v8, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_max_f32_dpp v8, v8, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_max_f32_dpp v8, v8, v8 row_half_mirror row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_max_f32_dpp v8, v8, v8 row_mirror row_mask:0xf bank_mask:0xf
    ;= ds_swizzle_b32 v13, v8 offset:swizzle(SWAP,16)
    ;= s_waitcnt lgkmcnt(0)
    ;= s_nop 1
    ;= v_max_f32_dpp v8, v8, v13 quad_perm:[0,1,2,3] row_mask:0x5 bank_mask:0xf
    ;= s_nop 1
    ;= v_max_f32_dpp v8, v13, v8 quad_perm:[0,1,2,3] row_mask:0xa bank_mask:0xf
    ;= v_mbcnt_lo_u32_b32 v13, -1, 0
    ;= v_mbcnt_hi_u32_b32 v13, -1, v13
    ;= v_xor_b32_e32 v13, 32, v13
    ;= v_lshlrev_b32_e32 v13, 2, v13
    ;= ds_bpermute_b32 v13, v13, v8
    ;= s_waitcnt lgkmcnt(0)
    ;= s_nop 1
    ;= v_max_f32_dpp v8, v8, v13 quad_perm:[0,1,2,3] row_mask:0x3 bank_mask:0xf
    ;= s_nop 1
    ;= v_max_f32_dpp v8, v13, v8 quad_perm:[0,1,2,3] row_mask:0xc bank_mask:0xf
C4_WAVE64_RED 0x0E, 14, 15 ;= s_nop 1
    ;= v_min_u32_dpp v14, v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_min_u32_dpp v14, v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_min_u32_dpp v14, v14, v14 row_half_mirror row_mask:0xf bank_mask:0xf
    ;= s_nop 1
    ;= v_min_u32_dpp v14, v14, v14 row_mirror row_mask:0xf bank_mask:0xf
    ;= ds_swizzle_b32 v15, v14 offset:swizzle(SWAP,16)
    ;= s_waitcnt lgkmcnt(0)
    ;= s_nop 1
    ;= v_min_u32_dpp v14, v14, v15 quad_perm:[0,1,2,3] row_mask:0x5 bank_mask:0xf
    ;= s_nop 1
    ;= v_min_u32_dpp v14, v15, v14 quad_perm:[0,1,2,3] row_mask:0xa bank_mask:0xf
    ;= v_mbcnt_lo_u32_b32 v15, -1, 0
    ;= v_mbcnt_hi_u32_b32 v15, -1, v15
    ;= v_xor_b32_e32 v15, 32, v15
    ;= v_lshlrev_b32_e32 v15, 2, v15
    ;= ds_bpermute_b32 v15, v15, v14
    ;= s_waitcnt lgkmcnt(0)
    ;= s_nop 1
    ;= v_min_u32_dpp v14, v14, v15 quad_perm:[0,1,2,3] row_mask:0x3 bank_mask:0xf
    ;= s_nop 1
    ;= v_min_u32_dpp v14, v15, v14 quad_perm:[0,1,2,3] row_mask:0xc bank_mask:0xf

C4_ROUTER_BROADCAST_MASK_WINNER 13, 14, 16, 17, 0, 15, 8, 4, 19 ;= s_nop 0
    ;= v_readfirstlane_b32 s16, v13
    ;= v_readfirstlane_b32 s17, v14
    ;= s_nop 1
    ;= v_mov_b32_e32 v13, s16
    ;= v_mov_b32_e32 v14, s17
    ;= v_mov_b32_e32 v15, v0
    ;= v_cmp_eq_u32_e32 vcc, s16, v15
    ;= v_cndmask_b32_e32 v8, v8, v19, vcc
    ;= v_add_u32_e32 v15, 64, v15
    ;= v_cmp_eq_u32_e32 vcc, s16, v15
    ;= v_cndmask_b32_e32 v9, v9, v19, vcc
    ;= v_add_u32_e32 v15, 64, v15
    ;= v_cmp_eq_u32_e32 vcc, s16, v15
    ;= v_cndmask_b32_e32 v10, v10, v19, vcc
    ;= v_add_u32_e32 v15, 64, v15
    ;= v_cmp_eq_u32_e32 vcc, s16, v15
    ;= v_cndmask_b32_e32 v11, v11, v19, vcc
