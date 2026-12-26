#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""ISA census of Plasm kernels from nasm_lite.py traces (offline, no LLVM).

usage: python3 -I census_src.py <trace_dir> <isa-census.tsv> <isa-map.tsv> LIST...
  trace_dir holds <engine>.<kernel>.tsv files written by nasm_lite.py --trace.

Every leaf macro call in the trace is one gfx12 instruction (R4_S_BARRIER is two). The
macro's evaluated arguments give operands, offsets, registers and VOPD parities, so the
census applies the same rules as plasm_isa.py (translator) without disassembling.
It counts source TRANS sites, not inserted waits: only the translator sees the final
CFG after instruction expansion. Its report.json includes those waits in extra_insns.
"""

import collections
import os
import sys
from pathlib import Path

# operand kinds: vd/vdN = VGPR dst (N regs), v/vN = VGPR src, s9 = 9-bit src (VGPR>=256),
# ss = 8-bit scalar src, sd/sdN = SGPR dst, sb = SGPR pair base, sa = saddr (124 = off),
# va = vaddr (1 VGPR with saddr, 2 without), i = immediate, l = label
SIG = {
    "R4_S_NOP": ("s_nop", "i"),
    "R4_S_ENDPGM": ("s_endpgm", ""),
    "R4_S_WAIT_LOADCNT": ("s_wait_loadcnt", "i"),
    "R4_S_WAIT_STORECNT": ("s_wait_storecnt", "i"),
    "R4_S_WAIT_DSCNT": ("s_wait_dscnt", "i"),
    "R4_S_WAIT_KMCNT": ("s_wait_kmcnt", "i"),
    "R4_S_WAIT_LOADCNT_DSCNT": ("s_wait_loadcnt_dscnt", "i"),
    "R4_S_BARRIER": ("s_barrier_signal -1 ; s_barrier_wait -1", ""),
    "R4_S_BRANCH": ("s_branch", "l"),
    "R4_S_CBRANCH_SCC0": ("s_cbranch_scc0", "l"),
    "R4_S_CBRANCH_SCC1": ("s_cbranch_scc1", "l"),
    "R4_S_CBRANCH_VCCZ": ("s_cbranch_vccz", "l"),
    "R4_S_CBRANCH_VCCNZ": ("s_cbranch_vccnz", "l"),
    "R4_S_CBRANCH_EXECZ": ("s_cbranch_execz", "l"),
    "R4_S_CBRANCH_EXECNZ": ("s_cbranch_execnz", "l"),
    "R4_S_MOV_B32": ("s_mov_b32", "sd ss"),
    "R4_S_MOV_B32_LIT": ("s_mov_b32", "sd i"),
    "R4_S_AND_SAVEEXEC_B32": ("s_and_saveexec_b32", "sd ss"),
    "R4_S_CTZ_I32_B32": ("s_ctz_i32_b32", "sd ss"),
    "R4_S_ADD_CO_U32": ("s_add_co_u32", "sd ss ss"),
    "R4_S_SUB_CO_U32": ("s_sub_co_u32", "sd ss ss"),
    "R4_S_ADD_CO_CI_U32": ("s_add_co_ci_u32", "sd ss ss"),
    "R4_S_LSHL_B32": ("s_lshl_b32", "sd ss ss"),
    "R4_S_LSHR_B32": ("s_lshr_b32", "sd ss ss"),
    "R4_S_AND_B32": ("s_and_b32", "sd ss ss"),
    "R4_S_OR_B32": ("s_or_b32", "sd ss ss"),
    "R4_S_XOR_B32": ("s_xor_b32", "sd ss ss"),
    "R4_S_AND_NOT1_B32": ("s_and_not1_b32", "sd ss ss"),
    "R4_S_MUL_I32": ("s_mul_i32", "sd ss ss"),
    "R4_S_MUL_HI_U32": ("s_mul_hi_u32", "sd ss ss"),
    "R4_S_CMP_EQ_U32": ("s_cmp_eq_u32", "ss ss"),
    "R4_S_CMP_GE_U32": ("s_cmp_ge_u32", "ss ss"),
    "R4_S_CMP_LT_U32": ("s_cmp_lt_u32", "ss ss"),
    "R4_S_BITCMP1_B32": ("s_bitcmp1_b32", "ss ss"),
    "R4_S_LOAD_B32": ("s_load_b32", "sd1 sb i"),
    "R4_S_LOAD_B64": ("s_load_b64", "sd2 sb i"),
    "R4_S_LOAD_B96": ("s_load_b96", "sd3 sb i"),
    "R4_S_LOAD_B128": ("s_load_b128", "sd4 sb i"),
    "R4_S_LOAD_B256": ("s_load_b256", "sd8 sb i"),
    "R4_V_MOV_B32_E32": ("v_mov_b32", "vd s9"),
    "R4_V_MOV_B32_LIT": ("v_mov_b32", "vd i"),
    "R4_V_READFIRSTLANE_B32": ("v_readfirstlane_b32", "sd v"),
    "R4_V_CVT_F32_I32_E32": ("v_cvt_f32_i32", "vd s9"),
    "R4_V_CVT_F32_U32_E32": ("v_cvt_f32_u32", "vd s9"),
    "R4_V_CVT_F32_F16_E32": ("v_cvt_f32_f16", "vd s9"),
    "R4_V_CVT_F16_F32_E32": ("v_cvt_f16_f32", "vd s9"),
    "R4_V_CVT_I32_F32_E32": ("v_cvt_i32_f32", "vd s9"),
    "R4_V_RNDNE_F32_E32": ("v_rndne_f32", "vd s9"),
    "R4_V_EXP_F32_E32": ("v_exp_f32", "vd s9"),
    "R4_V_LOG_F32_E32": ("v_log_f32", "vd s9"),
    "R4_V_RCP_F32_E32": ("v_rcp_f32", "vd s9"),
    "R4_V_RSQ_F32_E32": ("v_rsq_f32", "vd s9"),
    "R4_V_SIN_F32_E32": ("v_sin_f32", "vd s9"),
    "R4_V_COS_F32_E32": ("v_cos_f32", "vd s9"),
    "R4_V_CNDMASK_B32_E32": ("v_cndmask_b32", "vd s9 v"),
    "R4_V_ADD_F32_E32": ("v_add_f32", "vd s9 v"),
    "R4_V_ADD_F32_LIT": ("v_add_f32", "vd i v"),
    "R4_V_SUB_F32_E32": ("v_sub_f32", "vd s9 v"),
    "R4_V_SUBREV_F32_E32": ("v_subrev_f32", "vd s9 v"),
    "R4_V_MUL_F32_E32": ("v_mul_f32", "vd s9 v"),
    "R4_V_MUL_F32_LIT": ("v_mul_f32", "vd i v"),
    "R4_V_MIN_NUM_F32_E32": ("v_min_num_f32", "vd s9 v"),
    "R4_V_MAX_NUM_F32_E32": ("v_max_num_f32", "vd s9 v"),
    "R4_V_LSHLREV_B32_E32": ("v_lshlrev_b32", "vd s9 v"),
    "R4_V_LSHRREV_B32_E32": ("v_lshrrev_b32", "vd s9 v"),
    "R4_V_ASHRREV_I32_E32": ("v_ashrrev_i32", "vd s9 v"),
    "R4_V_AND_B32_E32": ("v_and_b32", "vd s9 v"),
    "R4_V_OR_B32_E32": ("v_or_b32", "vd s9 v"),
    "R4_V_XOR_B32_E32": ("v_xor_b32", "vd s9 v"),
    "R4_V_ADD_NC_U32_E32": ("v_add_nc_u32", "vd s9 v"),
    "R4_V_SUB_NC_U32_E32": ("v_sub_nc_u32", "vd s9 v"),
    "R4_V_FMAC_F32_E32": ("v_fmac_f32", "vd s9 v"),
    "R4_V_MUL_U32_U24_E32": ("v_mul_u32_u24", "vd s9 v"),
    "R4_V_CVT_PK_RTZ_F16_F32_E32": ("v_cvt_pk_rtz_f16_f32", "vd s9 v"),
    "R4_V_CMP_LT_F32_E32": ("v_cmp_lt_f32", "s9 v"),
    "R4_V_CMP_GT_F32_E32": ("v_cmp_gt_f32", "s9 v"),
    "R4_V_CMP_LT_U32_E32": ("v_cmp_lt_u32", "s9 v"),
    "R4_V_CMP_EQ_U32_E32": ("v_cmp_eq_u32", "s9 v"),
    "R4_V_CMP_LE_U32_E32": ("v_cmp_le_u32", "s9 v"),
    "R4_V_CMP_GT_U32_E32": ("v_cmp_gt_u32", "s9 v"),
    "R4_V_CMP_NE_U32_E32": ("v_cmp_ne_u32", "s9 v"),
    "R4_V_CMP_GE_U32_E32": ("v_cmp_ge_u32", "s9 v"),
    "R4_V_MAD_U32_U24": ("v_mad_u32_u24", "vd s9 s9 s9"),
    "R4_V_BFE_U32": ("v_bfe_u32", "vd s9 s9 s9"),
    "R4_V_BFE_I32": ("v_bfe_i32", "vd s9 s9 s9"),
    "R4_V_FMA_F32": ("v_fma_f32", "vd s9 s9 s9"),
    "R4_V_PERM_B32": ("v_perm_b32", "vd s9 s9 s9"),
    "R4_V_ALIGNBIT_B32": ("v_alignbit_b32", "vd s9 s9 s9"),
    "R4_V_AND_OR_B32": ("v_and_or_b32", "vd s9 s9 s9"),
    "R4_V_LSHL_OR_B32": ("v_lshl_or_b32", "vd s9 s9 s9"),
    "R4_V_SAD_U8": ("v_sad_u8", "vd s9 s9 s9"),
    "R4_V_SAD_HI_U8": ("v_sad_hi_u8", "vd s9 s9 s9"),
    "R4_V_MUL_LO_U32": ("v_mul_lo_u32", "vd s9 s9"),
    "R4_V_DOT4_I32_I8": ("v_dot4_i32_iu8 neg_lo:[1,1,0]", "vd s9 s9 s9"),
    "R4_V_DOT4_I32_IU8": ("v_dot4_i32_iu8 neg_lo:[1,0,0]", "vd s9 s9 s9"),
    "R4_V_DOT2_F32_F16": ("v_dot2_f32_f16", "vd s9 s9 s9"),
    "R4_V_PK_FMA_F16": ("v_pk_fma_f16", "vd s9 s9 s9"),
    "R4_V_PK_ADD_F16": ("v_pk_add_f16", "vd s9 s9"),
    "R4_V_WMMA_I32_16X16X16_I8": ("v_wmma_i32_16x16x16_iu8 (w32)", "vd8 s9_2 s9_2 s9_8"),
    "R4_V_WMMA_F32_16X16X16_FP8_FP8": ("v_wmma_f32_16x16x16_fp8_fp8 (w32)", "vd8 s9_2 s9_2 s9_8"),
    "R4_V_CVT_PK_FP8_F32_LO": ("v_cvt_pk_fp8_f32", "vd s9 s9"),
    "R4_V_CVT_PK_FP8_F32_HI": ("v_cvt_pk_fp8_f32 op_sel:[0,0,1]", "vd s9 s9"),
    "R4_V_ADD_F32_DPP": ("v_add_f32_dpp", "vd v v i"),
    "R4_V_MAX_NUM_F32_DPP": ("v_max_num_f32_dpp", "vd v v i"),
    "R4_V_MOV_B32_DPP": ("v_mov_b32_dpp", "vd v i"),
    "R4_V_DUAL_FMAC_F32": ("v_dual_fmac_f32", "vd s9 v vd s9 v"),
    "R4_V_DUAL_MUL_F32": ("v_dual_mul_f32", "vd s9 v vd s9 v"),
    "R4_DS_STORE_B32": ("ds_store_b32", "v v i"),
    "R4_DS_STORE_B64": ("ds_store_b64", "v v2 i"),
    "R4_DS_STORE_B128": ("ds_store_b128", "v v4 i"),
    "R4_DS_LOAD_B32": ("ds_load_b32", "vd v i"),
    "R4_DS_LOAD_B64": ("ds_load_b64", "vd2 v i"),
    "R4_DS_LOAD_B128": ("ds_load_b128", "vd4 v i"),
    "R4_DS_BPERMUTE_B32": ("ds_bpermute_b32", "vd v v"),
    "R4_GLOBAL_LOAD_U8": ("global_load_u8", "vd va sa i"),
    "R4_GLOBAL_LOAD_I8": ("global_load_i8", "vd va sa i"),
    "R4_GLOBAL_LOAD_U16": ("global_load_u16", "vd va sa i"),
    "R4_GLOBAL_LOAD_B32": ("global_load_b32", "vd va sa i"),
    "R4_GLOBAL_LOAD_B64": ("global_load_b64", "vd2 va sa i"),
    "R4_GLOBAL_LOAD_B128": ("global_load_b128", "vd4 va sa i"),
    "R4_GLOBAL_STORE_B32": ("global_store_b32", "va v sa i"),
    "R4_GLOBAL_STORE_B64": ("global_store_b64", "va v2 sa i"),
    "R4_GLOBAL_STORE_B128": ("global_store_b128", "va v4 sa i"),
}

# rule id -> (gfx12 form, gfx11.0 form or rewrite, class, handled, citations)
L = "ref/llvm/llvm/lib/Target/AMDGPU/"
RULES = collections.OrderedDict(
    [
        (
            "wait_loadcnt",
            (
                "s_wait_loadcnt N (SOPP 0x40)",
                "s_waitcnt vmcnt(N)",
                "mechanical",
                "yes",
                L
                + 'SOPInstructions.td:3059 (gfx12 0x040), :3268 (S_WAITCNT gfx11 0x009); Utils/AMDGPUBaseInfo.cpp:67-75 (gfx11 vmcnt [15:10], 6 bits) and :103-105 (loadcnt 6 bits). Equal: gfx11 vmcnt counts VMEM loads/atomics-with-return only (stores in vscnt, FeatureVscnt GCNFeatures.td:1956), same set and order as loadcnt. RDNA3 ISA guide sec. "Data Dependency Resolution" / s_waitcnt',
            ),
        ),
        (
            "wait_storecnt",
            (
                "s_wait_storecnt N (SOPP 0x41)",
                "s_waitcnt_vscnt null, N",
                "mechanical",
                "yes",
                L
                + "SOPInstructions.td:3068, :2812 (S_WAITCNT_VSCNT gfx11 SOPK 0x018); AMDGPUBaseInfo.cpp:126-128 (storecnt/vscnt 6 bits). Same counter, renamed.",
            ),
        ),
        (
            "wait_dscnt",
            (
                "s_wait_dscnt N (SOPP 0x46)",
                "s_waitcnt lgkmcnt(N)",
                "mechanical",
                "yes",
                L
                + "SOPInstructions.td:3071; AMDGPUBaseInfo.cpp:85-92 (gfx11 lgkmcnt [9:4], 6 bits). At least as strict: lgkmcnt = DS + SMEM (+msg) outstanding, so lgkmcnt<=N implies DS<=N; DS ops still return in order among themselves. Slower when SMEM is in flight.",
            ),
        ),
        (
            "wait_kmcnt",
            (
                "s_wait_kmcnt N (SOPP 0x47)",
                "s_waitcnt lgkmcnt(0) for every N (N>0 tightened to 0)",
                "mechanical",
                "yes",
                L
                + "SOPInstructions.td:3072; AMDGPUBaseInfo.cpp:131-133 (kmcnt 5 bits); SIInsertWaitcnts.cpp:1673 (SMEM returns out of order: any N>0 is unordered on both chips). N>0 (26 uses: k_moe_gu_q4k_r4 in qwen4-unlisted and dflash2, k_head_screen_2bit_b8 in exl3; none in the MTP=3 set) is tightened to 0.",
            ),
        ),
        (
            "wait_loadcnt_dscnt",
            (
                "s_wait_loadcnt_dscnt imm (loadcnt imm[13:8], dscnt imm[5:0])",
                "s_waitcnt vmcnt(A) lgkmcnt(B)",
                "mechanical",
                "yes",
                L
                + "SOPInstructions.td:3073; AMDGPUBaseInfo.cpp:122-123,146-148 (dscnt shift 0, loadcnt shift 8 in combined waits)",
            ),
        ),
        (
            "barrier",
            (
                "s_barrier_signal -1 ; s_barrier_wait -1 (SOP1 0x4e + SOPP 0x14)",
                "s_barrier (SOPP 0x3d)",
                "mechanical",
                "yes",
                L
                + "SOPInstructions.td:2387 (S_BARRIER_SIGNAL_IMM gfx12 0x04e), :3008 (S_BARRIER_WAIT gfx12 0x014), :3045 (S_BARRIER gfx11 0x03d). Both chips have FeatureBackOffBarrier (GCNFeatures.td:2356-2360, ISAVersion12): memory ordering across the barrier still needs the explicit waits Plasm already emits. Translator requires the pair to be adjacent and not split by a branch target.",
            ),
        ),
        (
            "ttmp9",
            (
                "ttmp9 as SGPR source (workgroup id X, architected SGPRs)",
                "TGID_X_EN=1; after the system SGPR prologue use s2 directly, or copy s2 at entry to a never-referenced SGPR",
                "mechanical",
                "yes",
                L
                + 'GCNFeatures.td:2544 (FeatureArchitectedSGPRs in ISAVersion12, absent from ISAVersion11_0 :2406-2432,2451-2473); ref/extra/AMDGPUUsage.md:7811-7845 (USER_SGPR_COUNT, ENABLE_SGPR_WORKGROUP_ID_X); AMDGPUUsage "Initial Kernel Execution State" (system SGPRs follow user SGPRs)',
            ),
        ),
        (
            "salu_rename",
            (
                "s_add_co_u32 / s_sub_co_u32 / s_add_co_ci_u32",
                "s_add_u32 / s_sub_u32 / s_addc_u32 (same opcodes 0x00/0x01/0x04)",
                "mechanical",
                "yes",
                L + "SOPInstructions.td:2729-2733 (SOP2_Real_..._gfx11_Renamed_gfx12: same encoding, gfx12 name)",
            ),
        ),
        (
            "valu_minmax",
            (
                "v_min_num_f32 / v_max_num_f32 (VOP2 0x15/0x16, also _dpp)",
                "v_min_f32 / v_max_f32 (VOP2 0x0f/0x10) with IEEE_MODE=0",
                "mechanical",
                "yes",
                L
                + 'VOP2Instructions.td:1962-1963 (gfx12 0x015/0x016 renamed from V_MIN_F32/V_MAX_F32), :2635-2636 (gfx11 0x00f/0x010); ref/extra/AMDGPUUsage.md:7683-7700 (IEEE_MODE). gfx12 min_num = IEEE 754-2019 minimumNumber (a NaN input returns the other operand); gfx11 with IEEE_MODE=0 also returns the non-NaN operand for qNaN and sNaN. With IEEE_MODE=1 an sNaN input gives qNaN: so RSRC1.IEEE_MODE must be 0. RDNA3 ISA guide V_MIN_F32/V_MAX_F32 and sec. "IEEE mode"; RDNA4 ISA guide V_MIN_NUM_F32.',
            ),
        ),
        (
            "global_off13",
            (
                "global_load/store_* v, v, s[n:n+1] offset:O, -4096<=O<=4095, th=0 scope=0",
                "same text (re-encoded as 64-bit gfx11 FLAT-global)",
                "mechanical",
                "yes",
                L
                + "FLATInstructions.td:175-176 (gfx11 Inst{12-0} offset), :235 (gfx12 Inst{95-72}); Utils/AMDGPUBaseInfo.cpp:3415-3421 (13 bits unless FlatOffsetBits24); :3345-3358 (gfx11 global opcodes) vs :3550-3563 (gfx12). Plasm sets no th/scope bits (census of all 30 local macros and the library).",
            ),
        ),
        (
            "global_bigoff",
            (
                "global_* with offset outside [-4096, 4095] (24-bit gfx12 offset)",
                "v_add_nc_u32 vT, O, vaddr ; global_* vT, saddr offset:0 (vT = first VGPR above every VGPR the kernel references; descriptor VGPR count raised if needed)",
                "mechanical",
                "yes",
                L
                + "GCNFeatures.td:1952 (FeatureFlatOffsetBits24 only in FeatureGFX12); Utils/AMDGPUBaseInfo.cpp:3415-3421. Assumes vaddr+O < 2^32 (every Plasm buffer < 4 GiB).",
            ),
        ),
        (
            "global_vaddr64_bigoff",
            (
                "global_* with 64-bit vaddr (saddr off) and offset outside 13 bits",
                "no rule (needs a 64-bit add with carry)",
                "rewrite",
                "no",
                "census: 0 uses expected",
            ),
        ),
        (
            "smem",
            (
                "s_load_b32/b64/b128/b256 sdst, s[base], imm (24-bit signed)",
                "same text; offset must fit 21-bit signed",
                "mechanical",
                "yes",
                L
                + "SMInstructions.td:1245 (gfx11 Inst{52-32}=offset{20-0}), :1493 (gfx12 Inst{55-32}); :1449-1453 (gfx11 s_load_b32..b512); Utils/AMDGPUBaseInfo.cpp:3351-3361 (isInt<21> on gfx11, s_buffer_load offset >= 0)",
            ),
        ),
        (
            "smem_b96",
            (
                "s_load_b96",
                "s_load_b64 s[a:a+1], base, O ; s_load_b32 s[a+2], base, O+8",
                "mechanical",
                "yes",
                L
                + "SMInstructions.td:1539 (S_LOAD_B96 gfx12 only; no gfx11 real); kmcnt waits with N>0 in the same kernel become lgkmcnt(0)",
            ),
        ),
        (
            "vopd_ok",
            (
                "v_dual_fmac_f32 / v_dual_mul_f32 pair meeting gfx11 parity rule",
                "same VOPD text",
                "mechanical",
                "yes",
                L
                + "VOPDInstructions.td:13-29,181; Utils/AMDGPUBaseInfo.h:718-725 (VOPD_GFX11_VGPR_BANK_MASKS {1,1,1,1}); Utils/AMDGPUBaseInfo.cpp:1088-1110; GCNFeatures.td:1333-1337,2455 (VOPDInterlockHazard)",
            ),
        ),
        (
            "vopd_split",
            (
                "VOPD pair with same-parity X/Y src0 or src1",
                "two VOP2 (v_fmac_f32_e32 / v_mul_f32_e32), ordered so neither reads the other result",
                "mechanical",
                "yes",
                L
                + "Utils/AMDGPUBaseInfo.h:718-725; AsmParser/AMDGPUAsmParser.cpp:3824-3851. Check gfx11 parity regardless of the assembler's bank checks",
            ),
        ),
        (
            "dpp",
            (
                "v_add_f32_dpp / v_mov_b32_dpp (quad_perm, row_xmask, row_shr, row_bcast-free DPP16), row_mask=bank_mask=0xf, bound_ctrl=0",
                "same",
                "mechanical",
                "yes",
                L
                + "GCNFeatures.td:1893-1926 (FeatureDPP, FeatureGFX10Insts in GFX11). row_xmask/row_share are GFX10+; DPP controls in census.",
            ),
        ),
        (
            "dpp_max",
            (
                "v_max_num_f32_dpp",
                "v_max_f32_dpp (IEEE_MODE=0)",
                "mechanical",
                "yes",
                L + "VOP2Instructions.td:1962-1963, :2635-2636",
            ),
        ),
        (
            "dot4",
            (
                "v_dot4_i32_iu8 neg_lo:[1,1,0] (signed x signed) / neg_lo:[1,0,0]",
                "same (VOP3P 0x16 on both)",
                "mechanical",
                "yes",
                L
                + "VOP3PInstructions.td:3038 (V_DOT4_I32_IU8 gfx11_gfx12 0x16); GCNFeatures.td:2356-2366 (Dot8Insts in ISAVersion11_Common). op_sel stays default: GCNSubtarget.h:634 (hasDOTOpSelHazard on GFX11)",
            ),
        ),
        (
            "dot2",
            (
                "v_dot2_f32_f16",
                "same (VOP3P 0x13)",
                "mechanical",
                "yes",
                L + "VOP3PInstructions.td:3477; GCNSubtarget.h:634",
            ),
        ),
        ("pk_f16", ("v_pk_fma_f16 / v_pk_add_f16", "same", "mechanical", "yes", L + "VOP3PInstructions.td:3465-3466")),
        (
            "wmma_iu8",
            (
                "v_wmma_i32_16x16x16_iu8 (gfx12 w32: A,B = 2 VGPRs, C/D = 8)",
                "hand rewrite: gfx11 w32 form exists but A and B are 4 VGPRs (16 elements per lane, the 16x16 tile duplicated in both half-waves), C/D 8 VGPRs; change loads/LDS staging and VGPR budget; v_nop between dependent WMMAs",
                "rewrite",
                "no",
                L
                + 'VOP3PInstructions.td:2796 (gfx12 0x044), :3072 (gfx11 0x044); GCNFeatures.td:1022-1024 (WMMA256bInsts "A and B matrices have duplicated data"), :2459; GCNHazardRecognizer.cpp:2692-2744 (WMMA D -> next A/B needs one VALU on gfx11)',
            ),
        ),
        (
            "wmma_fp8",
            (
                "v_wmma_f32_16x16x16_fp8_fp8",
                "redesign: no FP8 WMMA on gfx11; decode FP8/FP4 to f16 (or i8 with scales) and use v_wmma_f32_16x16x16_f16 with gfx11 layout",
                "redesign",
                "no",
                L
                + "VOP3PInstructions.td:2390,2798 (WMMAInstGFX12 only); GCNFeatures.td:2557 (FP8ConversionInsts in ISAVersion12, absent from 11_0)",
            ),
        ),
        (
            "cvt_fp8",
            (
                "v_cvt_pk_fp8_f32",
                "redesign: no FP8 convert on gfx11; software pack (about 10-15 VALU per pair) or keep f16",
                "redesign",
                "no",
                L + "GCNFeatures.td:976-991 (FP8 conversion features), :2557; ISAVersion11_0 lacks them",
            ),
        ),
        (
            "same_salu",
            (
                "other SALU/SOPC/SOPP (s_mov_b32, s_lshl_b32, s_mul_i32, s_cmp_*, s_bitcmp1_b32, s_and_saveexec_b32, s_mul_hi_u32, s_ctz_i32_b32, s_nop, s_endpgm, branches)",
                "same",
                "mechanical",
                "yes",
                L
                + "SOPInstructions.td:2318,2342,2623-2624,3435,3438 (gfx11_gfx12 reals). Branch offsets are recomputed by llvm-mc from labels.",
            ),
        ),
        (
            "same_valu",
            (
                "other VOP1/VOP2/VOP3/VOPC (v_mov, v_cvt_*, v_exp/log/rcp/rsq/sin/cos, v_add/mul/fmac_f32, v_*_b32 logic and shifts, v_bfe, v_perm, v_sad_*, v_alignbit, v_and_or, v_lshl_or, v_mul_lo_u32, v_cmp_*)",
                "same",
                "mechanical",
                "yes",
                L
                + "VOP1Instructions.td:1357,1561,1584-1588; VOP2Instructions.td:2442,2459,2633,2113,2131; VOP3Instructions.td:2554-2610,2651; VOPCInstructions.td:1976",
            ),
        ),
        (
            "ds",
            (
                "ds_load_b32/b64/b128, ds_store_b32/b64/b128, ds_bpermute_b32",
                "same",
                "mechanical",
                "yes",
                L + "DSInstructions.td:1627,1635,1731 (gfx11_gfx12 reals)",
            ),
        ),
    ]
)


U = "ref/extra/AMDGPUUsage.md:"
H = L + "GCNHazardRecognizer.cpp:"
EXTRA_ROWS = [
    # gfx1100/1101/1102 wave32 hazards (GCNFeatures.td:2451-2473)
    (
        "hz_vopd_interlock",
        "hazard: VOPD X/Y src0/src1 with same VGPR parity (or same VGPR)",
        "split the pair (vopd_split row)",
        "mechanical",
        "yes",
        L
        + "GCNFeatures.td:1333-1337,2455; Utils/AMDGPUBaseInfo.h:718-725. Hit in k_delta128_b4_fast (all 134 pairs: src0X == src0Y)",
        "vopd_split",
    ),
    (
        "hz_wmma_chain",
        "hazard: WMMA D overlapping next WMMA A/B",
        "one VALU or v_nop between them",
        "rewrite",
        "no (WMMA kernels are hand rewrites)",
        H + "2692-2744. Census: no back-to-back dependent WMMA in the current kernels; the rewrite must keep it so",
        None,
    ),
    (
        "hz_vcmpx_permlane",
        "hazard: v_cmpx then v_permlane*",
        "v_mov between",
        "mechanical",
        "yes (fails if seen)",
        L
        + "GCNFeatures.td:2425 (VcmpxPermlaneHazard in ISAVersion11_Common); "
        + H
        + "1980-2013. Neither instruction in the translated set: not hit",
        None,
    ),
    (
        "hz_valu_mask_write",
        "hazard: VALU reads SGPR as lane mask, SALU writes it, VALU reads",
        "s_waitcnt_depctr sa_sdst(0)",
        "n/a",
        "n/a",
        L + "GCNSubtarget.h:677; " + H + "4133 (wave64 only). Plasm is wave32: not hit",
        None,
    ),
    (
        "hz_valu_partial_fwd",
        "hazard: VALU partial forwarding",
        "s_waitcnt_depctr va_vdst(0)",
        "n/a",
        "n/a",
        L + "GCNSubtarget.h:651; " + H + "2370 (wave64 only): not hit",
        None,
    ),
    (
        "hz_valu_trans_use",
        "TRANS VGPR used by VALU with <=5 VALUs and <=1 TRANS between on any path (counts source TRANS sites)",
        "s_waitcnt_depctr depctr_va_vdst(0) before consumer; VMEM, DS, EXP or va_vdst=0 expires the hazard",
        "mechanical",
        "yes",
        L
        + "GCNFeatures.td:1339-1342,2454; VOP1Instructions.td:356-378,549-556; GCNHazardRecognizer.cpp:2525-2609; Utils/AMDGPUBaseInfo.cpp:167-171. Wait counts in report.json",
        "trans",
    ),
    (
        "hz_lds_direct",
        "hazard: lds_direct/lds_param_load vs VALU/VMEM",
        "va_vdst/vm_vsrc waits",
        "n/a",
        "n/a",
        H + "2290-2374. Plasm has no LDS-direct or interpolation: not hit",
        None,
    ),
    (
        "hz_export_prio",
        "hazard: RequiredExportPriority",
        "s_setprio around exports",
        "n/a",
        "n/a",
        L + "GCNFeatures.td:2451-2460 (absent from 11_0_Common). No exports in Plasm",
        None,
    ),
    (
        "hz_dot_opsel",
        "restriction: op_sel on v_dot*",
        "keep default op_sel",
        "mechanical",
        "yes (fails if seen)",
        L + "GCNSubtarget.h:634 (hasDOTOpSelHazard for GFX11). Plasm dot macros use default op_sel/op_sel_hi: not hit",
        None,
    ),
    (
        "hz_data_dep",
        "VALU/SALU/SMEM/VMEM data-dependency wait states (gfx9-style nops)",
        "none: interlocked",
        "n/a",
        "n/a",
        L
        + 'GCNFeatures.td:1316-1319 (NoDataDepHazard "Does not need SW waitstates"), :1959 (in FeatureGFX11); '
        + H
        + "574,734 (checks skipped)",
        None,
    ),
    (
        "hz_gfx10_bugs",
        "VMEMtoScalarWrite, SMEMtoVectorWrite, VcmpxExecWAR, LdsBranchVmemWAR, NSAtoVMEM, InstFwdPrefetch",
        "none",
        "n/a",
        "n/a",
        L + "GCNFeatures.td:2341-2350 (gfx10.1 only): not on gfx11.0",
        None,
    ),
    (
        "hz_gfx110_bugs",
        "remaining gfx11.0 bugs: PrivEnabledTrap2Nop, MSAALoadDstSel",
        "none: no traps or MSAA loads; see separate MAD64 and SGPR rules",
        "n/a",
        "n/a",
        L + "GCNFeatures.td:431-440,2451-2460",
        "trap_msaa",
    ),
    (
        "hz_mad_intra_fwd",
        "v_mad_co_u64_u32 / v_mad_co_i64_i32",
        "v_mad_u64_u32 / v_mad_i64_i32; fail on destination/source overlap including either half of a pair",
        "mechanical",
        "yes",
        L + "GCNFeatures.td:425-429,2456; VOP3Instructions.td:469-475 (earlyclobber),2441-2442,2637-2638",
        "mad64",
    ),
    (
        "lift_vopd",
        "v_dual_{fmac,mul}_f32 pair with src0X == src0Y (VGPR)",
        "re-encode both gfx12 words from parsed operands, check byte equality, then vopd_split",
        "mechanical",
        "yes",
        L
        + "VOPDInstructions.td:13-29,181; arch/gfx1201/engines/qwen4/kernels/k_delta128_b4_fast.asm:45-54. LLVM 22 rejects the shared src0",
        "shared_src0",
    ),
    (
        "lift_smov_literal",
        "s_mov_b32 sN, inline-encodable integer in a literal word",
        "re-encode both gfx12 words from parsed operands, check byte equality; gfx11 may inline",
        "mechanical",
        "yes",
        L + "SOPInstructions.td:2304; toolchain/isa/rdna4_gfx12.inc:135-138. LLVM 22 folds lit() on SOP1",
        "mov_literal",
    ),
    (
        "hz_scratch_svs",
        "FlatScratchSVSSwizzleBug",
        "none",
        "n/a",
        "n/a",
        L + "GCNSubtarget.h:701. No scratch in Plasm: not hit",
        None,
    ),
    (
        "hz_gfx12_valu_sgpr",
        "gfx12 VALUReadSGPRHazard (s_wait_alu)",
        "no such hazard on gfx11; preserve explicit waits as s_waitcnt_depctr",
        "mechanical",
        "yes",
        L + "GCNSubtarget.h:679-681 (GFX12 only); SOPInstructions.td:3267",
        "wait_alu",
    ),
    (
        "perf_delay_alu",
        "gfx11 s_delay_alu scheduling hint",
        "not inserted (correct without it; dependent VALU chains stall the wave)",
        "perf",
        "no",
        "AMDGPUInsertDelayAlu (gfx11+); RDNA3 ISA guide S_DELAY_ALU",
        None,
    ),
    # kernel descriptor
    (
        "kd_rsrc1_vgpr",
        "RSRC1[5:0] = (vgprs-1)/8",
        "same formula (wave32 encoding granule 8); VGPR count raised when offset temps lie above the allocation",
        "mechanical",
        "yes",
        U
        + "7551-7570; "
        + L
        + "Utils/AMDGPUBaseInfo.cpp:1378-1413 (wave32 encoding granule 8; allocation granule 24 on gfx1100/1101, 16 on gfx1102 for occupancy only)",
        None,
    ),
    (
        "kd_rsrc1_float",
        "RSRC1[19:12] = 0xF0 (RNE, fp32 and fp16/64 denormals kept)",
        "same",
        "mechanical",
        "yes",
        U + "7615-7640",
        None,
    ),
    (
        "kd_rsrc1_dx10_ieee",
        "RSRC1 bit21 = WG_RR_EN, bit23 reserved (both 0)",
        "bit21 DX10_CLAMP = 0, bit23 IEEE_MODE = 0",
        "mechanical",
        "yes",
        U
        + "7655-7700. IEEE_MODE=0 makes v_min_f32/v_max_f32 return the non-NaN operand for qNaN and sNaN, as gfx12 min_num/max_num do. DX10_CLAMP only acts with the clamp modifier; no Plasm instruction sets clamp (VOP3 dw0 bit 15 = 0 in every macro), so 0 keeps gfx12 behaviour",
        None,
    ),
    (
        "kd_rsrc1_modes",
        "RSRC1 bits 31:29 FWD_PROGRESS, MEM_ORDERED, WGP_MODE = 1",
        "same meaning on GFX10-GFX12",
        "mechanical",
        "yes",
        U + "7749-7783",
        None,
    ),
    (
        "kd_rsrc2",
        "RSRC2 = USER_SGPR_COUNT 2 (+TGID_X_EN in some kernels)",
        "preserve system enables, enable TGID_X when ttmp9 is read, pad user inputs; kfd_enqueue fills LDS_SIZE at dispatch in 512 B units",
        "mechanical",
        "yes",
        U + "7811-7845, :7886-7900",
        "kernels",
    ),
    (
        "kd_user_sgpr_init16",
        "USER_SGPR_COUNT 2 (kernarg pointer)",
        "16 minus enabled TGID_X/Y/Z and TG_SIZE; reserve unused user slots without changing kernel_code_properties (0x0408)",
        "mechanical",
        "yes",
        L + "GCNFeatures.td:294-297,2462-2473 (gfx1100/1102); GCNSubtarget.h:583-585; SIISelLowering.cpp:3369-3389",
        "kernels",
    ),
    (
        "kd_system_sgpr_copy",
        "body expects system SGPRs starting at s2",
        "copy enabled system SGPRs down at entry before any other instruction (X only: s_mov_b32 s2, s15)",
        "mechanical",
        "yes",
        L + "SIISelLowering.cpp:3381-3402 (system SGPRs follow user SGPRs); " + U + "7811-7845",
        "system_moves",
    ),
    (
        "kd_rsrc3",
        "RSRC3 = 0x10 (INST_PREF_SIZE[11:4] = 1)",
        "0x10 (gfx11 INST_PREF_SIZE[9:4] = 1, 128 B); the Plasm host does not write COMPUTE_PGM_RSRC3 today",
        "mechanical",
        "yes",
        U + "7993-8020, :8064",
        None,
    ),
    (
        "kd_kcp",
        "kernel_code_properties 0x0408",
        "same (kernarg segment ptr + wave32)",
        "mechanical",
        "yes",
        U + "7476, :7496",
        None,
    ),
    (
        "kd_tail",
        "code ends at s_endpgm",
        "code + s_code_end padding to a 128 B boundary + 128 B (instruction prefetch)",
        "mechanical",
        "yes",
        L + "SOPInstructions.td (S_CODE_END gfx10+)",
        None,
    ),
]


def classify(op):
    if op in ("R4_S_WAIT_LOADCNT",):
        return "wait_loadcnt"
    return None


def sval(x):
    return x if x < 0x800000 else x - 0x1000000


def analyze(path):
    with open(path) as fh:
        rows = [line.rstrip("\n").split("\t") for line in fh if line.strip()]
    k = collections.Counter()
    vg, sg = set(), set()
    info = {
        "insns": 0,
        "vgprs_desc": None,
        "rsrc2x": None,
        "lds": 0,
        "kmcnt_nz": 0,
        "b96": 0,
        "bigoff": 0,
        "bigoff_vaddr64": 0,
        "max_off": 0,
        "smem_bad": 0,
        "vopd": 0,
        "vopd_split": 0,
        "shared_src0": 0,
        "mov_literal": 0,
        "trans": 0,
        "ttmp9": 0,
        "s2_written_before_last_ttmp9": False,
        "dpp_ctrls": set(),
        "wmma": 0,
        "wmma_chain": 0,
        "fp8": 0,
        "unknown": set(),
        "hand": [],
        "s2mov": False,
    }
    last_wmma_dst = None
    events = []
    cache = []  # (vaddr, hi) of live offset temps, LRU last, pool of 2 (plasm_isa.py)
    info["offset_adds"] = 0
    for r in rows:
        addr, op, args = int(r[0]), r[1], r[2]
        if op == ".LABEL":
            cache = []
            continue
        vals = [int(a) if a not in ("",) else None for a in args.split(",")] if args else []
        if op == "RDNA4_KERNEL_DESC":
            info["vgprs_desc"] = vals[3]
            info["rsrc2x"] = vals[5]
            info["lds"] = vals[2]
            continue
        if op not in SIG:
            info["unknown"].add(op)
            continue
        mn, sig = SIG[op]
        if mn in ("v_exp_f32", "v_log_f32", "v_rcp_f32", "v_rsq_f32", "v_sin_f32", "v_cos_f32"):
            info["trans"] += 1
        if op == "R4_S_MOV_B32_LIT" and (vals[1] <= 64 or vals[1] >= 0xFFFFFFF0):
            info["mov_literal"] += 1
        kinds = sig.split()
        n = 2 if op == "R4_S_BARRIER" else 1
        info["insns"] += n
        saddr_null = False
        if "sa" in kinds:
            saddr_null = vals[kinds.index("sa")] == 124
        reads_ttmp9 = False
        writes_s2 = False
        for kd, v in zip(kinds, vals):
            if v is None:
                continue
            if kd.startswith("vd") or kd in ("v", "v2", "v4"):
                cnt = int(kd[2:]) if kd.startswith("vd") and len(kd) > 2 else (int(kd[1:]) if kd in ("v2", "v4") else 1)
                for j in range(cnt):
                    vg.add(v + j)
            elif kd == "va":
                for j in range(2 if saddr_null else 1):
                    vg.add(v + j)
            elif kd.startswith("s9") or kd == "ss":
                cnt = int(kd.split("_")[1]) if "_" in kd else 1
                if v >= 256:
                    for j in range(cnt):
                        vg.add(v - 256 + j)
                elif v < 106:
                    sg.add(v)
                elif v == 117:
                    reads_ttmp9 = True
                elif v in (108, 109, 110, 111, 112, 113, 114, 115, 116, 118, 119, 120, 121, 122, 123):
                    info["unknown"].add("ttmp/special %d" % v)
            elif kd.startswith("sd"):
                cnt = int(kd[2:]) if len(kd) > 2 else 1
                for j in range(cnt):
                    sg.add(v + j)
                    if v + j == 2:
                        writes_s2 = True
            elif kd == "sb" or kd == "sa" and v != 124:
                sg.add(v)
                sg.add(v + 1)
        events.append((reads_ttmp9, writes_s2, op))
        if op == "R4_S_MOV_B32" and vals[:2] == [2, 117]:
            info["s2mov"] = True
        # rule classification
        if op.startswith("R4_S_WAIT_"):
            rid = {
                "R4_S_WAIT_LOADCNT": "wait_loadcnt",
                "R4_S_WAIT_STORECNT": "wait_storecnt",
                "R4_S_WAIT_DSCNT": "wait_dscnt",
                "R4_S_WAIT_KMCNT": "wait_kmcnt",
                "R4_S_WAIT_LOADCNT_DSCNT": "wait_loadcnt_dscnt",
            }[op]
            if op == "R4_S_WAIT_KMCNT" and vals[0]:
                info["kmcnt_nz"] += 1
        elif op == "R4_S_BARRIER":
            rid = "barrier"
        elif op in ("R4_S_ADD_CO_U32", "R4_S_SUB_CO_U32", "R4_S_ADD_CO_CI_U32"):
            rid = "salu_rename"
        elif op in ("R4_V_MIN_NUM_F32_E32", "R4_V_MAX_NUM_F32_E32"):
            rid = "valu_minmax"
        elif op.startswith("R4_GLOBAL_"):
            off = sval(vals[3] & 0xFFFFFF)
            info["max_off"] = max(info["max_off"], abs(off))
            if -4096 <= off <= 4095:
                rid = "global_off13"
            elif saddr_null:
                rid = "global_vaddr64_bigoff"
                info["bigoff_vaddr64"] += 1
                info["hand"].append("%s offset %d with 64-bit vaddr" % (mn, off))
            else:
                rid = "global_bigoff"
                info["bigoff"] += 1
                va = vals[0] if "STORE" in op else vals[1]
                lo = ((off + 4096) % 8192) - 4096
                key = (va, off - lo)
                if key in cache:
                    cache.remove(key)
                else:
                    info["offset_adds"] += 1
                    if len(cache) == 2:
                        cache.pop(0)
                cache.append(key)
        elif op.startswith("R4_S_LOAD_"):
            off = sval(vals[2] & 0xFFFFFF)
            if not (-(1 << 20) <= off < (1 << 20)):
                info["smem_bad"] += 1
            if op == "R4_S_LOAD_B96":
                rid = "smem_b96"
                info["b96"] += 1
            else:
                rid = "smem"
        elif op.startswith("R4_V_DUAL_"):
            info["vopd"] += 1
            vx, sx0, sx1, vy, sy0, sy1 = vals
            if sx0 == sy0 and sx0 >= 256:
                info["shared_src0"] += 1
            vy = (vy >> 1) << 1 | (0 if vx & 1 else 1)  # encoded vdstY drops bit 0
            bad = False
            if sx0 >= 256 and sy0 >= 256 and ((sx0 - 256) & 1) == ((sy0 - 256) & 1):
                bad = True
            if (sx1 & 1) == (sy1 & 1):
                bad = True
            if bad:
                rid = "vopd_split"
                info["vopd_split"] += 1
                xdst_in_y = vx in (sy0 - 256, sy1)
                ydst_in_x = vy in (sx0 - 256, sx1)
                if xdst_in_y and ydst_in_x:
                    info["hand"].append("VOPD @%d: X and Y read each other" % addr)
            else:
                rid = "vopd_ok"
        elif op in ("R4_V_ADD_F32_DPP", "R4_V_MOV_B32_DPP"):
            rid = "dpp"
            info["dpp_ctrls"].add(vals[-1])
        elif op == "R4_V_MAX_NUM_F32_DPP":
            rid = "dpp_max"
            info["dpp_ctrls"].add(vals[-1])
        elif op in ("R4_V_DOT4_I32_I8", "R4_V_DOT4_I32_IU8"):
            rid = "dot4"
        elif op == "R4_V_DOT2_F32_F16":
            rid = "dot2"
        elif op in ("R4_V_PK_FMA_F16", "R4_V_PK_ADD_F16"):
            rid = "pk_f16"
        elif op == "R4_V_WMMA_I32_16X16X16_I8":
            rid = "wmma_iu8"
            info["wmma"] += 1
        elif op == "R4_V_WMMA_F32_16X16X16_FP8_FP8":
            rid = "wmma_fp8"
            info["fp8"] += 1
        elif op.startswith("R4_V_CVT_PK_FP8"):
            rid = "cvt_fp8"
            info["fp8"] += 1
        elif op.startswith("R4_DS_"):
            rid = "ds"
        elif op.startswith("R4_S_"):
            rid = "same_salu"
        else:
            rid = "same_valu"
        if cache:
            dsts = set()
            for kd, v in zip(kinds, vals):
                if v is not None and kd.startswith("vd"):
                    c = int(kd[2:]) if len(kd) > 2 else 1
                    dsts.update(range(v, v + c))
            if op.startswith("R4_V_DUAL_"):
                dsts.add(vals[0])
                dsts.add((vals[3] >> 1) << 1 | (0 if vals[0] & 1 else 1))
            exec_w = op == "R4_S_AND_SAVEEXEC_B32" or (
                kinds and kinds[0].startswith("sd") and vals and vals[0] in (126, 127)
            )
            if exec_w:
                cache = []
            else:
                cache = [c for c in cache if c[0] not in dsts]
        if reads_ttmp9:
            info["ttmp9"] += 1
        # WMMA D -> next WMMA A/B with no VALU between (gfx11 needs one VALU/v_nop)
        if "WMMA" in op:
            if last_wmma_dst is not None:
                a, b = vals[1] - 256, vals[2] - 256
                if set(range(a, a + 2)) & last_wmma_dst or set(range(b, b + 2)) & last_wmma_dst:
                    info["wmma_chain"] += 1
            last_wmma_dst = set(range(vals[0], vals[0] + 8))
        elif op.startswith("R4_V_"):
            last_wmma_dst = None
        k[rid] += n
    # tgid: is s2 written before the last ttmp9 read?
    lastr = max([i for i, e in enumerate(events) if e[0]] or [-1])
    for i, e in enumerate(events[:lastr]):
        if e[1] and e[2] != "R4_S_MOV_B32" or e[1] and e[2] == "R4_S_MOV_B32" and not e[0]:
            info["s2_written_before_last_ttmp9"] = True
    branches_before = any(e[2].startswith("R4_S_BRANCH") or e[2].startswith("R4_S_CBRANCH") for e in events[:lastr])
    info["tgid_copy"] = info["ttmp9"] > 0 and (info["s2_written_before_last_ttmp9"] or branches_before)
    info["vmax"] = max(vg) if vg else -1
    info["vset"] = vg
    info["sgprs"] = sg
    info["free_sgpr"] = max([s for s in range(3, 106) if s not in sg] or [None]) if True else None
    return k, info


def dpp_name(c):
    if c < 0x100:
        return "quad_perm"
    if 0x101 <= c <= 0x10F:
        return "row_shl"
    if 0x111 <= c <= 0x11F:
        return "row_shr"
    if 0x121 <= c <= 0x12F:
        return "row_ror"
    if c == 0x140:
        return "row_mirror"
    if c == 0x141:
        return "row_half_mirror"
    if 0x150 <= c <= 0x15F:
        return "row_share"
    if 0x160 <= c <= 0x16F:
        return "row_xmask"
    return "other(0x%x)" % c


def main(argv):
    tdir, out_census, out_map = argv[1], argv[2], argv[3]
    lists = argv[4:]
    mtp = set()
    entries = []
    for lp in lists:
        with open(lp) as fh:
            for line in fh:
                if not line.strip():
                    continue
                eng, rel = line.rstrip("\n").split("\t")
                kname = os.path.basename(rel)[:-4]
                entries.append((eng, rel, kname, os.path.basename(lp)))
                if os.path.basename(lp) == "qwen4_mtp3.txt":
                    mtp.add(kname)
    engine_col = {
        "qwen4_mtp3.txt": "qwen4_mtp3",
        "qwen4_other.txt": "qwen4_other",
        "qwen4_unlisted.txt": "qwen4_unlisted",
        "dflash2.txt": "dflash2",
        "exl3.txt": "exl3",
    }
    counts = collections.defaultdict(collections.Counter)
    hdr = [
        "engine",
        "kernel_file",
        "in_qwen4_mtp3",
        "instructions",
        "mechanical",
        "rewrite",
        "redesign",
        "translator_share",
        "extra_insns_est",
        "waits",
        "barriers_pairs",
        "ttmp9_reads",
        "tgid",
        "global_mem",
        "global_bigoff_split",
        "smem",
        "s_load_b96_split",
        "vopd",
        "vopd_split",
        "dpp",
        "dpp_ctrls",
        "minmax_num",
        "dot4_dot2",
        "wmma",
        "fp8",
        "vgprs_desc",
        "vgpr_max_ref",
        "vgprs_out",
        "lds_B",
        "hand_rewrite",
        "hazards_hit",
    ]
    out = ["\t".join(hdr)]
    tot = collections.defaultdict(collections.Counter)
    for eng, rel, kname, lp in entries:
        col = engine_col[lp]
        tp = os.path.join(tdir, "%s.%s.tsv" % (eng, kname))
        k, info = analyze(tp)
        counts[col].update(k)
        counts[col]["kernels"] += 1
        system = ((info["rsrc2x"] >> 7) & 15) | bool(info["ttmp9"])
        counts[col]["system_moves"] += system.bit_count()
        for key in ("trans", "shared_src0", "mov_literal"):
            counts[col][key] += info[key]
        counts[col]["ttmp9"] += info["ttmp9"]  # operand rule: overlaps instruction rows
        mech = sum(v for r, v in k.items() if RULES[r][2] == "mechanical")
        rew = sum(v for r, v in k.items() if RULES[r][2] == "rewrite")
        red = sum(v for r, v in k.items() if RULES[r][2] == "redesign")
        n = info["insns"]
        assert mech + rew + red == n, (kname, mech, rew, red, n)
        share = mech / n if n else 0
        hand = list(info["hand"])
        if info["wmma"]:
            hand.append(
                "WMMA iu8 x%d: gfx11 A/B layout (4 VGPRs each, duplicated halves) + v_nop on D->A/B chains"
                % info["wmma"]
            )
        if info["fp8"]:
            hand.append("FP8 x%d: no gfx11 FP8 WMMA/convert; redesign to f16 or i8" % info["fp8"])
        if info["unknown"]:
            hand.append("unknown macros: " + ",".join(sorted(info["unknown"])))
        if info["smem_bad"]:
            hand.append("SMEM offset beyond 21 bits x%d" % info["smem_bad"])
        hz = []
        if info["trans"]:
            hz.append("VALUTransUse: %d TRANS sites (see translator for waits)" % info["trans"])
        if k["vopd_split"]:
            hz.append("VOPDInterlock(parity) x%d -> split" % k["vopd_split"])
        if info["wmma_chain"]:
            hz.append("WMMA D->A/B x%d -> v_nop" % info["wmma_chain"])
        tg = (
            "-"
            if not info["ttmp9"]
            else ("copy s2->s%d at entry" % info["free_sgpr"] if info["tgid_copy"] else "s2 direct")
        )
        vout = info["vgprs_desc"]
        ntmp = min(2, info["offset_adds"])
        holes = [v for v in range(info["vgprs_desc"]) if v not in info["vset"]]
        if ntmp > len(holes):
            vout = max(vout, ((info["vmax"] + 1 + ntmp - len(holes) + 7) // 8) * 8)
        dpp = ",".join(sorted({dpp_name(c) for c in info["dpp_ctrls"]})) or "-"
        wt = sum(k[r] for r in ("wait_loadcnt", "wait_storecnt", "wait_dscnt", "wait_kmcnt", "wait_loadcnt_dscnt"))
        extra = (
            system.bit_count()
            + info["offset_adds"]
            + k["smem_b96"]
            + k["vopd_split"]
            - k["barrier"] // 2
            + (1 if info["tgid_copy"] else 0)
            - (1 if info["ttmp9"] and not info["tgid_copy"] and info["s2mov"] else 0)
        )
        row = [
            col,
            rel,
            "y" if (col == "qwen4_mtp3") else "n",
            n,
            mech,
            rew,
            red,
            "%.4f" % share,
            extra,
            wt,
            k["barrier"] // 2,
            info["ttmp9"],
            tg,
            k["global_off13"] + k["global_bigoff"] + k["global_vaddr64_bigoff"],
            k["global_bigoff"],
            k["smem"] + k["smem_b96"],
            k["smem_b96"],
            k["vopd_ok"] + k["vopd_split"],
            k["vopd_split"],
            k["dpp"] + k["dpp_max"],
            dpp,
            k["valu_minmax"] + k["dpp_max"],
            k["dot4"] + k["dot2"],
            k["wmma_iu8"],
            k["wmma_fp8"] + k["cvt_fp8"],
            info["vgprs_desc"],
            info["vmax"] + 1,
            vout,
            info["lds"],
            "; ".join(hand) or "-",
            "; ".join(hz) or "-",
        ]
        out.append("\t".join(str(x) for x in row))
        tot[col]["extra"] += extra
        tot[col]["adds"] += info["offset_adds"]
        tot[col]["n"] += n
        tot[col]["mech"] += mech
        tot[col]["rew"] += rew
        tot[col]["red"] += red
        tot[col]["kernels"] += 1
        tot[col]["full"] += 1 if (rew + red == 0 and not info["hand"]) else 0
    Path(out_census).write_text("\n".join(out) + "\n")
    cols = ["qwen4_mtp3", "qwen4_other", "qwen4_unlisted", "dflash2", "exl3"]
    mh = ["rule", "gfx12_form", "gfx1100_form_or_rewrite", "class", "handled_by_translator", "citations"] + [
        "uses_" + c for c in cols
    ]
    mo = ["\t".join(mh)]
    for rid, (g12, g11, cls, hd, cite) in RULES.items():
        mo.append("\t".join([rid, g12, g11, cls, hd, cite] + [str(counts[c][rid]) for c in cols]))
    for rid, g12, g11, cls, hd, cite, key in EXTRA_ROWS:
        vals = [str(counts[c][key]) if key else "-" for c in cols]
        mo.append("\t".join([rid, g12, g11, cls, hd, cite] + vals))
    Path(out_map).write_text("\n".join(mo) + "\n")
    for c in cols:
        t = tot[c]
        if t["n"]:
            print(
                "%-15s kernels %3d fully-translatable %3d insns %6d mech %6d (%.2f%%) rewrite %d redesign %d extra %+d (offset adds %d)"
                % (
                    c,
                    t["kernels"],
                    t["full"],
                    t["n"],
                    t["mech"],
                    100.0 * t["mech"] / t["n"],
                    t["rew"],
                    t["red"],
                    t["extra"],
                    t["adds"],
                )
            )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
