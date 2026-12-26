; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; toolchain/isa/cdna2_gfx90a.inc - Pure NASM AMD CDNA2 (gfx90a, MI250 / MI210) ISA
;
; C4_ and CDNA4_KERNEL_DESC retain the wave64 kernel API, not the gfx950 ISA.
; Check shared and target-specific encodings with cdna4_verify.py --mcpu gfx90a
; --inc toolchain/isa/cdna2_gfx90a.inc [--tests toolchain/isa/tests/cdna2_gfx90a_tests.asm].
; Lane ops: C4_DS_{SWIZZLE,PERMUTE,BPERMUTE}_B32, C4_V_MBCNT_{LO,HI}_U32_B32.
; Portable: C4_XOR_SHUF_X, C4_PERMLANE{16,32}_SWAP_X, C4_RED_PL{16,32}.
; Matrix: C4_V_MFMA_F32_{16X16X16,32X32X8}_{BF16,F16},
; C4_V_MFMA_I32_16X16X16_I8, C4_V_ACCVGPR_{READ,WRITE,MOV}_B32.
; Split K: C4_MFMA_F32_16X16X32_BF16_X, C4_MFMA_I32_16X16X32_I8_X.
; BF16: C4_CVT_PK_BF16_F32_X (RNE), C4_DOT2C_F32_BF16_X (two FMAs).
; Packed: C4_V_PK_{FMA,MUL,ADD}_F32. No FP8/BF8 instructions on CDNA2.
;
; GFX9 encodings differ from the gfx1201 (GFX12) ones in rdna4_gfx12.inc:
;   * wave64 only: EXEC and VCC are 64-bit SGPR pairs.
;   * s_waitcnt (one counter word) instead of s_wait_loadcnt/kmcnt/...
;   * SMEM, VOP3, FLAT/GLOBAL have the GFX9 layouts and opcode numbers.
;   * GLOBAL cache controls are glc / slc, not scope bits.
; ============================================================================

; --- Operand encodings (GFX9: 9-bit src, 8-bit vdst, 7-bit sdst) ---
; SGPRs s0..s101 = 0..101; flat_scratch 102/103, xnack_mask 104/105,
; vcc 106/107, ttmp0..15 = 108..123, m0 = 124, exec 126/127.
; Inline ints: 0..64 = 128..192, -1..-16 = 193..208.
; Inline floats: 0.5=240 -0.5=241 1.0=242 -1.0=243 2.0=244 -2.0=245
;                4.0=246 -4.0=247 1/(2*pi)=248. Literal: 255.
; VGPR as a 9-bit source: 256 + vN.  AGPR as a 9-bit source (VOP3P): 256 + aN
; with the acc bit set in the instruction (see the MFMA macros).

%define S_FLAT_SCR_LO   102
%define S_VCC_LO        106
%define S_VCC_HI        107
%define S_VCC           106             ; 64-bit pair base
%define S_TTMP(n)       (108 + (n))
%define S_M0            124
%define S_EXEC_LO       126
%define S_EXEC_HI       127
%define S_EXEC          126             ; 64-bit pair base
%define S_SCC           253
%define S_LIT32         255

%define R_IMM(n)        (128 + (n))     ; inline int constant 0..64
%define R_NEG(n)        (192 + (n))     ; inline neg int constant -1..-16 (pass 1..16)
%define R_F05           240
%define R_FN05          241
%define R_F1            242
%define R_FN1           243
%define R_F2            244
%define R_FN2           245
%define R_F4            246
%define R_FN4           247
%define R_INV2PI        248
%define R_VSRC(v)       (256 + (v))     ; VGPR as 9-bit VOP src operand
%define R_ASRC(a)       (512 + R_VSRC(a)) ; AGPR for MFMA, bit 9 selects bank

; Keep the C4 caller flags. On gfx90a, SC0 or SC1 requests glc (bit 16)
; for loads/stores; NT requests slc (bit 17). Never encode scc (bit 25).
; Atomics already bypass L1: only SC0 requests a return value via glc.
; SYS alone is not a system fence; see C4_SYSTEM_RELEASE / ACQUIRE.
%define CPOL_SC0        1
%define CPOL_NT         2
%define CPOL_SC1        4
%define CPOL_SYS        (CPOL_SC0 | CPOL_SC1)
%define C4_ATOMIC_CPOL_BITS(c) (((c) & (CPOL_SC0 | CPOL_NT)) << 16)
%define C4_CPOL_BITS(c) (C4_ATOMIC_CPOL_BITS(c) | (((c) & CPOL_SC1) << 14))

; ============================================================================
; 64-byte HSA kernel_descriptor_t (gfx90a / wave64, code object v5 layout)
; CDNA4_KERNEL_DESC entry_off, kernarg_sz, lds_bytes, vgprs, sgprs, rsrc2_extra [, agprs]
;   entry_off   : descriptor -> code byte offset (256: COMPUTE_PGM is 256 B aligned)
;   kernarg_sz  : kernel argument bytes
;   lds_bytes   : group_segment_fixed_size (the AQL packet also gives LDS bytes)
;   vgprs       : arch VGPR count (v0..v[vgprs-1]); accum_offset = ALIGN(vgprs, 4)
;   sgprs       : SGPR count used by the code (s0..s[sgprs-1])
;   rsrc2_extra : extra COMPUTE_PGM_RSRC2 bits (TGID_X_EN = 0x80 -> SGPR after
;                 the 2 user SGPRs = workgroup_id_x, i.e. s2)
;   agprs       : AGPR count (a0..a[agprs-1]) for MFMA accumulators, default 0
; rsrc1: VGPR blocks = ceil((accum_offset + agprs) / 8) - 1 (unified 512-entry
;        file, granule 8); SGPR blocks = ceil((sgprs + 6) / 8) - 1 (as LLVM:
;        vcc + xnack reserve); float denorm 32 and 16/64 = 3 (keep denormals);
;        dx10_clamp = 0, ieee_mode = 0 (same numerics as the gfx1201 kernels).
; rsrc3: accum_offset field = accum_offset / 4 - 1, tg_split = 0.
; kernel_code_properties: kernarg_segment_ptr only (s[0:1]); wave64.
; ============================================================================
%macro CDNA4_KERNEL_DESC 6-7 0
%if (%3) < 0 || (%3) > 65536
%error "CDNA4_KERNEL_DESC: gfx90a requires 0..65536 bytes LDS per workgroup"
%endif
%assign %%acc   (((%4) + 3) & ~3)
%if %%acc < 4
%assign %%acc 4
%endif
%assign %%tot   (%%acc + (%7))
%assign %%vblk  (((%%tot) + 7) / 8 - 1)
%assign %%sblk  ((((%5) + 6) + 7) / 8 - 1)
%if %%sblk > 15
%assign %%sblk 15
%endif
%if %%tot > 512
%error "CDNA4_KERNEL_DESC: accum_offset + agprs exceeds 512"
%endif
    dd (%3)                                 ; +0x00 group_segment_fixed_size
    dd 0                                    ; +0x04 private_segment_fixed_size
    dd (%2)                                 ; +0x08 kernarg_size
    dd 0                                    ; +0x0C reserved
    dq (%1)                                 ; +0x10 kernel_code_entry_byte_offset
    times 20 db 0                           ; +0x18 reserved
    dd ((%%acc / 4 - 1) & 0x3F)             ; +0x2C compute_pgm_rsrc3
    dd (0x000F0000 | (%%sblk << 6) | %%vblk) ; +0x30 compute_pgm_rsrc1
    dd (0x00000004 | (%6))                  ; +0x34 compute_pgm_rsrc2 (2 user SGPRs)
    dw 0x0008                               ; +0x38 kernel_code_properties
    times 6 db 0                            ; +0x3A reserved
%endmacro

; ============================================================================
; SOPP (0xBF800000 | op << 16 | simm16)
; ============================================================================
%macro C4_SOPP 2                        ; op, simm16
    dd (0xBF800000 | (((%1) & 0x7F) << 16) | ((%2) & 0xFFFF))
%endmacro
%macro C4_S_NOP 1
    C4_SOPP 0x00, (%1)
%endmacro
%macro C4_S_ENDPGM 0
    C4_SOPP 0x01, 0
%endmacro
%macro C4_S_BARRIER 0
    C4_SOPP 0x0A, 0
%endmacro

; s_waitcnt: vmcnt (6 bit: [3:0] + [15:14]), expcnt [6:4], lgkmcnt [11:8].
; vm 63 / exp 7 / lgkm 15 = do not wait on that counter.
%define C4_WAITCNT_IMM(vm, exp, lgkm) (((vm) & 0xF) | ((((vm) >> 4) & 3) << 14) | (((exp) & 7) << 4) | (((lgkm) & 0xF) << 8))
%macro C4_S_WAITCNT 2                   ; vmcnt, lgkmcnt
    C4_SOPP 0x0C, C4_WAITCNT_IMM((%1), 7, (%2))
%endmacro
%macro C4_S_WAITCNT_VMCNT 1
    C4_SOPP 0x0C, C4_WAITCNT_IMM((%1), 7, 15)
%endmacro
%macro C4_S_WAITCNT_LGKMCNT 1
    C4_SOPP 0x0C, C4_WAITCNT_IMM(63, 7, (%1))
%endmacro

; Relative branches: simm16 = (target - (here + 4)) / 4
%macro C4_SOPP_BR 2                     ; op, target label
    dd (0xBF800000 | (((%1) & 0x7F) << 16) | ((((%2) - ($ + 4)) / 4) & 0xFFFF))
%endmacro
%macro C4_S_BRANCH 1
    C4_SOPP_BR 0x02, %1
%endmacro
%macro C4_S_CBRANCH_SCC0 1
    C4_SOPP_BR 0x04, %1
%endmacro
%macro C4_S_CBRANCH_SCC1 1
    C4_SOPP_BR 0x05, %1
%endmacro
%macro C4_S_CBRANCH_VCCZ 1
    C4_SOPP_BR 0x06, %1
%endmacro
%macro C4_S_CBRANCH_VCCNZ 1
    C4_SOPP_BR 0x07, %1
%endmacro
%macro C4_S_CBRANCH_EXECZ 1
    C4_SOPP_BR 0x08, %1
%endmacro
%macro C4_S_CBRANCH_EXECNZ 1
    C4_SOPP_BR 0x09, %1
%endmacro

; ============================================================================
; SOP2 (0x80000000 | op << 23 | sdst << 16 | ssrc1 << 8 | ssrc0)
; ============================================================================
%macro C4_SOP2 4                        ; op, sdst, ssrc0, ssrc1
    dd (0x80000000 | (((%1) & 0x7F) << 23) | (((%2) & 0x7F) << 16) | (((%4) & 0xFF) << 8) | ((%3) & 0xFF))
%endmacro
%macro C4_S_LSHL_B32 3
    C4_SOP2 0x1C, %1, %2, %3
%endmacro

; ============================================================================
; SOP1 (0xBE800000 | sdst << 16 | op << 8 | ssrc0); ssrc0 255 = literal
; ============================================================================
%macro C4_SOP1 3                        ; op, sdst, ssrc0
    dd (0xBE800000 | (((%2) & 0x7F) << 16) | (((%1) & 0xFF) << 8) | ((%3) & 0xFF))
%endmacro
%macro C4_S_MOV_B32 2                   ; sdst, ssrc0
    C4_SOP1 0x00, %1, %2
%endmacro
%macro C4_S_MOV_B32_LIT 2               ; sdst, imm32
    C4_SOP1 0x00, %1, S_LIT32
    dd (%2)
%endmacro
%macro C4_S_MOV_B64 2                   ; sdst pair, ssrc0 pair
    C4_SOP1 0x01, %1, %2
%endmacro
%macro C4_S_AND_SAVEEXEC_B64 2          ; sdst pair, ssrc0 pair (exec &= src, sdst = old exec)
    C4_SOP1 0x20, %1, %2
%endmacro

; --- more SOP2 (ops above C4_SOP2's definition use it at expansion time) ---
%macro C4_S_ADD_U32 3
    C4_SOP2 0x00, %1, %2, %3
%endmacro
%macro C4_S_SUB_U32 3
    C4_SOP2 0x01, %1, %2, %3
%endmacro
%macro C4_S_ADDC_U32 3
    C4_SOP2 0x04, %1, %2, %3
%endmacro
%macro C4_S_AND_B32 3
    C4_SOP2 0x0C, %1, %2, %3
%endmacro
%macro C4_S_AND_B64 3
    C4_SOP2 0x0D, %1, %2, %3
%endmacro
%macro C4_S_OR_B32 3
    C4_SOP2 0x0E, %1, %2, %3
%endmacro
%macro C4_S_XOR_B32 3
    C4_SOP2 0x10, %1, %2, %3
%endmacro
%macro C4_S_LSHR_B32 3
    C4_SOP2 0x1E, %1, %2, %3
%endmacro
%macro C4_S_MUL_I32 3
    C4_SOP2 0x24, %1, %2, %3
%endmacro
%macro C4_S_MUL_I32_LIT 3               ; sdst, ssrc0, imm32
    C4_SOP2 0x24, %1, %2, S_LIT32
    dd (%3)
%endmacro

; ============================================================================
; SOPC (0xBF000000 | op << 16 | ssrc1 << 8 | ssrc0) -> SCC
; ============================================================================
%macro C4_SOPC 3                        ; op, ssrc0, ssrc1
    dd (0xBF000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro
%macro C4_S_CMP_EQ_U32 2
    C4_SOPC 0x06, %1, %2
%endmacro
%macro C4_S_CMP_LG_U32 2
    C4_SOPC 0x07, %1, %2
%endmacro
%macro C4_S_CMP_GT_U32 2
    C4_SOPC 0x08, %1, %2
%endmacro
%macro C4_S_CMP_GE_U32 2
    C4_SOPC 0x09, %1, %2
%endmacro
%macro C4_S_CMP_LT_U32 2
    C4_SOPC 0x0A, %1, %2
%endmacro
%macro C4_S_CMP_LE_U32 2
    C4_SOPC 0x0B, %1, %2
%endmacro

; ============================================================================
; SMEM (GFX9, 64-bit): dw0 = 0xC0000000 | op << 18 | imm << 17 | glc << 16
;                      | sdata << 6 | sbase >> 1 ; dw1 = offset (21-bit, imm)
; ============================================================================
%macro C4_SMEM_LOAD 4                   ; op, sdata, sbase (even), byte offset
    dd (0xC0000000 | (((%1) & 0xFF) << 18) | (1 << 17) | (((%2) & 0x7F) << 6) | (((%3) >> 1) & 0x3F))
    dd ((%4) & 0x1FFFFF)
%endmacro
%macro C4_S_LOAD_DWORD 3
    C4_SMEM_LOAD 0, %1, %2, %3
%endmacro
%macro C4_S_LOAD_DWORDX2 3
    C4_SMEM_LOAD 1, %1, %2, %3
%endmacro
%macro C4_S_LOAD_DWORDX4 3
    C4_SMEM_LOAD 2, %1, %2, %3
%endmacro
%macro C4_S_LOAD_DWORDX8 3
    C4_SMEM_LOAD 3, %1, %2, %3
%endmacro
%macro C4_S_LOAD_DWORDX16 3
    C4_SMEM_LOAD 4, %1, %2, %3
%endmacro

; ============================================================================
; VOP1 (0x7E000000 | vdst << 17 | op << 9 | src0)
; ============================================================================
%macro C4_VOP1 3                        ; op, vdst, src0
%if (%1) >= 0x54 && (%1) <= 0x57
    C4_NO_FP8
%elif (%1) == 0x38
    C4_V_MOV_B64 %2, %3
%elif (%1) == 0x59 || (%1) == 0x5A
%error "gfx90a: use C4_PERMLANE16_SWAP_X or C4_PERMLANE32_SWAP_X"
%endif
    dd (0x7E000000 | (((%2) & 0xFF) << 17) | (((%1) & 0xFF) << 9) | ((%3) & 0x1FF))
%endmacro
%macro C4_V_MOV_B32 2
    C4_VOP1 0x01, %1, %2
%endmacro
%macro C4_V_MOV_B32_LIT 2               ; vdst, imm32
    C4_VOP1 0x01, %1, S_LIT32
    dd (%2)
%endmacro
%macro C4_V_READFIRSTLANE_B32 2
    C4_VOP1 0x02, %1, %2
%endmacro
%macro C4_V_CVT_F32_I32 2
    C4_VOP1 0x05, %1, %2
%endmacro
%macro C4_V_CVT_F32_U32 2
    C4_VOP1 0x06, %1, %2
%endmacro
%macro C4_V_CVT_I32_F32 2
    C4_VOP1 0x08, %1, %2
%endmacro
%macro C4_V_CVT_F32_F16 2
    C4_VOP1 0x0B, %1, %2
%endmacro
%macro C4_V_RNDNE_F32 2
    C4_VOP1 0x1E, %1, %2
%endmacro
%macro C4_V_EXP_F32 2
    C4_VOP1 0x20, %1, %2
%endmacro
%macro C4_V_LOG_F32 2
    C4_VOP1 0x21, %1, %2
%endmacro
%macro C4_V_RCP_F32 2
    C4_VOP1 0x22, %1, %2
%endmacro
%macro C4_V_RSQ_F32 2
    C4_VOP1 0x24, %1, %2
%endmacro
%macro C4_V_SIN_F32 2
    C4_VOP1 0x29, %1, %2
%endmacro
%macro C4_V_COS_F32 2
    C4_VOP1 0x2A, %1, %2
%endmacro

; ============================================================================
; VOP2 (op << 25 | vdst << 17 | vsrc1 << 9 | src0)
; ============================================================================
%macro C4_VOP2 4                        ; op, vdst, src0, vsrc1 (VGPR index)
%if (%1) == 0x16
%error "gfx90a has no v_dot2c_f32_bf16; use C4_DOT2C_F32_BF16_X"
%endif
    dd ((((%1) & 0x3F) << 25) | (((%2) & 0xFF) << 17) | (((%4) & 0xFF) << 9) | ((%3) & 0x1FF))
%endmacro
%macro C4_V_LSHLREV_B32 3               ; vdst, src0 (shift), vsrc1
    C4_VOP2 0x12, %1, %2, %3
%endmacro
%macro C4_V_ADD_U32 3                   ; vdst, src0, vsrc1 (no carry out)
    C4_VOP2 0x34, %1, %2, %3
%endmacro
; vdst, src0, vsrc1. V_CNDMASK: vdst = vcc ? vsrc1 : src0. V_FMAC: vdst += src0 * vsrc1
%macro C4_V_CNDMASK_B32 3
    C4_VOP2 0x00, %1, %2, %3
%endmacro
%macro C4_V_ADD_F32 3
    C4_VOP2 0x01, %1, %2, %3
%endmacro
%macro C4_V_SUB_F32 3
    C4_VOP2 0x02, %1, %2, %3
%endmacro
%macro C4_V_SUBREV_F32 3
    C4_VOP2 0x03, %1, %2, %3
%endmacro
%macro C4_V_MUL_F32 3
    C4_VOP2 0x05, %1, %2, %3
%endmacro
%macro C4_V_MIN_F32 3
    C4_VOP2 0x0A, %1, %2, %3
%endmacro
%macro C4_V_MAX_F32 3
    C4_VOP2 0x0B, %1, %2, %3
%endmacro
%macro C4_V_LSHRREV_B32 3
    C4_VOP2 0x10, %1, %2, %3
%endmacro
%macro C4_V_ASHRREV_I32 3
    C4_VOP2 0x11, %1, %2, %3
%endmacro
%macro C4_V_AND_B32 3
    C4_VOP2 0x13, %1, %2, %3
%endmacro
%macro C4_V_OR_B32 3
    C4_VOP2 0x14, %1, %2, %3
%endmacro
%macro C4_V_XOR_B32 3
    C4_VOP2 0x15, %1, %2, %3
%endmacro
%macro C4_V_SUB_U32 3
    C4_VOP2 0x35, %1, %2, %3
%endmacro
%macro C4_V_FMAC_F32 3
    C4_VOP2 0x3B, %1, %2, %3
%endmacro
%macro C4_V_MUL_F32_LIT 3               ; vdst, imm32, vsrc1
    C4_VOP2 0x05, %1, S_LIT32, %3
    dd (%2)
%endmacro

; ============================================================================
; VOPC (0x7C000000 | op << 17 | vsrc1 << 9 | src0) -> VCC (64-bit)
; A VALU that writes VCC/SGPRs, then a VALU that reads them: C4_HAZ_VALU_SGPR.
; ============================================================================
%macro C4_VOPC 3                        ; op, src0, vsrc1 (VGPR index)
    dd (0x7C000000 | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro C4_V_CMP_LT_F32 2
    C4_VOPC 0x41, %1, %2
%endmacro
%macro C4_V_CMP_GT_F32 2
    C4_VOPC 0x44, %1, %2
%endmacro
%macro C4_V_CMP_LT_U32 2
    C4_VOPC 0xC9, %1, %2
%endmacro
%macro C4_V_CMP_EQ_U32 2
    C4_VOPC 0xCA, %1, %2
%endmacro
%macro C4_V_CMP_LE_U32 2
    C4_VOPC 0xCB, %1, %2
%endmacro
%macro C4_V_CMP_GT_U32 2
    C4_VOPC 0xCC, %1, %2
%endmacro
%macro C4_V_CMP_NE_U32 2
    C4_VOPC 0xCD, %1, %2
%endmacro
%macro C4_V_CMP_GE_U32 2
    C4_VOPC 0xCE, %1, %2
%endmacro

; ============================================================================
; VOP3 (GFX9, 64-bit): dw0 = 0xD0000000 | op << 16 | clamp << 15 | vdst
;                      dw1 = src2 << 18 | src1 << 9 | src0
; ============================================================================
%macro C4_VOP3 5                        ; op, vdst, src0, src1, src2
%if (%1) < 0 || (%1) >= 0x380
%error "C4_VOP3: opcode outside VOP3 range; use C4_VOP3P or C4_MFMA"
%elif ((%1) >= 0x194 && (%1) <= 0x197) || ((%1) >= 0x2A2 && (%1) <= 0x2A5)
    C4_NO_FP8
%elif (%1) == 0x178
    C4_V_MOV_B64 %2, %3
%elif (%1) == 0x199 || (%1) == 0x19A
%error "gfx90a: use C4_PERMLANE16_SWAP_X or C4_PERMLANE32_SWAP_X"
%elif (%1) == 0x208
    C4_V_LSHL_ADD_U64 %2, %3, %4, %5
%elif (%1) == 0x268
    C4_V_CVT_PK_BF16_F32 %2, %3, %4
%elif (%1) == 0x116
    C4_V_DOT2C_F32_BF16 %2, %3, %4
%endif
    dd (0xD0000000 | (((%1) & 0x3FF) << 16) | ((%2) & 0xFF))
    dd ((((%5) & 0x1FF) << 18) | (((%4) & 0x1FF) << 9) | ((%3) & 0x1FF))
%endmacro
%macro C4_V_MAD_U32_U24 4               ; vdst, src0, src1, src2
    C4_VOP3 0x1C3, %1, %2, %3, %4
%endmacro

; ============================================================================
; GLOBAL (GFX9 FLAT seg = 2, 64-bit):
;   dw0 = 0xDC000000 | op << 18 | slc << 17 | glc << 16 | 2 << 14
;         | offset[12:0] (signed)
;   dw1 = vdst << 24 | saddr << 16 | data << 8 | vaddr   (saddr 0x7F = off)
; ============================================================================
%macro C4_GLOBAL 7                      ; op, vdst, vaddr, vdata, saddr, offset, cpol
%assign %%dst (%2)
%if (%1) >= 0x10 && (%1) <= 0x25
%assign %%policy C4_CPOL_BITS(%7)
%elif ((%1) >= 0x40 && (%1) <= 0x51) || ((%1) >= 0x60 && (%1) <= 0x6C)
%assign %%policy C4_ATOMIC_CPOL_BITS(%7)
%if ((%7) & CPOL_SC0) == 0
%assign %%dst 0                         ; no-return form has no VDST operand
%endif
%else
%error "gfx90a: unsupported GLOBAL opcode (no global_load_lds or global_atomic_pk_add_bf16)"
%exitmacro
%endif
    dd (0xDC000000 | ((%1) << 18) | (2 << 14) | ((%6) & 0x1FFF) | %%policy)
    dd (((%%dst & 0xFF) << 24) | (((%5) & 0x7F) << 16) | (((%4) & 0xFF) << 8) | ((%3) & 0xFF))
%endmacro
; Loads: vdst, vaddr, saddr, offset, cpol
%macro C4_GLOBAL_LOAD_DWORD 5
    C4_GLOBAL 0x14, %1, %2, 0, %3, %4, %5
%endmacro
%macro C4_GLOBAL_LOAD_DWORDX2 5
    C4_GLOBAL 0x15, %1, %2, 0, %3, %4, %5
%endmacro
%macro C4_GLOBAL_LOAD_DWORDX4 5
    C4_GLOBAL 0x17, %1, %2, 0, %3, %4, %5
%endmacro
; Stores: vaddr, vdata, saddr, offset, cpol
%macro C4_GLOBAL_STORE_DWORD 5
    C4_GLOBAL 0x1C, 0, %1, %2, %3, %4, %5
%endmacro
%macro C4_GLOBAL_LOAD_UBYTE 5
    C4_GLOBAL 0x10, %1, %2, 0, %3, %4, %5
%endmacro
%macro C4_GLOBAL_LOAD_SBYTE 5
    C4_GLOBAL 0x11, %1, %2, 0, %3, %4, %5
%endmacro
%macro C4_GLOBAL_LOAD_USHORT 5
    C4_GLOBAL 0x12, %1, %2, 0, %3, %4, %5
%endmacro

; Cache maintenance for global memory (LLVM SIGfx6CacheControl). Each
; agent has one L2 and write-through L1s. Release before publishing; for
; acquire, first wait for the synchronizing load/atomic to complete.
%macro C4_BUFFER_WBINVL1_VOL 0
    dd 0xE0FC0000, 0
%endmacro
%macro C4_BUFFER_INVL2 0
    dd 0xE0A40000, 0
%endmacro
%macro C4_BUFFER_WBL2 0-1
%if %0
%error "gfx90a: buffer_wbl2 takes no scope bits; use C4_AGENT_RELEASE or C4_SYSTEM_RELEASE"
%else
    dd 0xE0A00000, 0
%endif
%endmacro
%macro C4_AGENT_RELEASE 0
    C4_S_WAITCNT_VMCNT 0
%endmacro
%macro C4_AGENT_ACQUIRE 0
    C4_BUFFER_WBINVL1_VOL
%endmacro
%macro C4_SYSTEM_RELEASE 0
    C4_BUFFER_WBL2
    C4_S_WAITCNT_VMCNT 0
%endmacro
%macro C4_SYSTEM_ACQUIRE 0
    C4_BUFFER_INVL2
    C4_BUFFER_WBINVL1_VOL
%endmacro

; ============================================================================
; DS (GFX9, 64-bit): dw0 = 0xD8000000 | op << 17 | offset[15:0]
;                    dw1 = vdst << 24 | data1 << 16 | data0 << 8 | addr
; ============================================================================
%macro C4_DS 6                          ; op, vdst, addr, data0, data1, offset
%if (%1) == 0x17 || (%1) == 0x18 || (%1) == 0xB7 || (%1) == 0xB8
%error "gfx90a: no ds_pk_add instructions"
%endif
    dd (0xD8000000 | (((%1) & 0xFF) << 17) | ((%6) & 0xFFFF))
    dd ((((%2) & 0xFF) << 24) | (((%5) & 0xFF) << 16) | (((%4) & 0xFF) << 8) | ((%3) & 0xFF))
%endmacro
%macro C4_DS_WRITE_B32 3                ; addr, data, offset
    C4_DS 0x0D, 0, %1, %2, 0, %3
%endmacro
%macro C4_DS_READ_B32 3                 ; vdst, addr, offset
    C4_DS 0x36, %1, %2, 0, 0, %3
%endmacro
%macro C4_DS_SWIZZLE_B32 3              ; vdst, vsrc, offset (swizzle control)
    C4_DS 0x3D, %1, %2, 0, 0, %3
%endmacro
%macro C4_DS_PERMUTE_B32 3              ; vdst, addr (lane*4), data
    C4_DS 0x3E, %1, %2, %3, 0, 0
%endmacro
%macro C4_DS_BPERMUTE_B32 3             ; vdst, addr (lane*4), data
    C4_DS 0x3F, %1, %2, %3, 0, 0
%endmacro

; ============================================================================
; CDNA2 software wait states. Keep the conservative one-state TRANS and
; READLANE pads for source compatibility; gfx90a does not require them.
; ============================================================================
%macro C4_HAZ_TRANS 0
    C4_S_NOP 0
%endmacro
%macro C4_HAZ_VALU_SGPR 0               ; VALU writes SGPR/VCC -> VALU reads it: 2
    C4_S_NOP 1
%endmacro
%macro C4_HAZ_VALU_SGPR_VMEM 0          ; VALU writes SGPR/VCC (readlane, readfirstlane, cmp) -> VMEM/SMEM uses it as address: 5
    C4_S_NOP 4
%endmacro
%macro C4_HAZ_VALU_SGPR_LANESEL 0       ; VALU writes SGPR/VCC -> v_readlane/v_writelane lane select: 4
    C4_S_NOP 3
%endmacro
%macro C4_HAZ_STORE_DATA 0              ; VMEM store of > 8 bytes -> VALU overwrites its data VGPRs: 2
    C4_S_NOP 1
%endmacro
; v_dot* writes a VGPR, then a different VALU op (or a dot reading it as
; src0/src1) reads it: 3 (LLVM DotWriteDifferentVALURead). dot -> same dot
; srcC (accumulate chain) needs none.
%macro C4_HAZ_DOT 0
    C4_S_NOP 2
%endmacro

; ============================================================================
; More VOP1 / VOP2 / VOP3 / SOP2 / GLOBAL / DS encoders (qwen4 port)
; ============================================================================
%macro C4_V_CVT_F16_F32 2
    C4_VOP1 0x0A, %1, %2
%endmacro
%macro C4_V_SQRT_F32 2
    C4_VOP1 0x27, %1, %2
%endmacro
%macro C4_V_FREXP_MANT_F32 2
    C4_VOP1 0x34, %1, %2
%endmacro
%macro C4_V_ADD_F32_LIT 3               ; vdst, imm32, vsrc1
    C4_VOP2 0x01, %1, S_LIT32, %3
    dd (%2)
%endmacro
; 3-source VOP3 ops: vdst, src0, src1, src2 (no literals in VOP3 on GFX9)
%macro C4_V_BFE_U32 4
    C4_VOP3 0x1C8, %1, %2, %3, %4
%endmacro
%macro C4_V_BFE_I32 4
    C4_VOP3 0x1C9, %1, %2, %3, %4
%endmacro
%macro C4_V_FMA_F32 4
    C4_VOP3 0x1CB, %1, %2, %3, %4
%endmacro
%macro C4_V_MAX3_F32 4
    C4_VOP3 0x1D3, %1, %2, %3, %4
%endmacro
%macro C4_V_PERM_B32 4
    C4_VOP3 0x1ED, %1, %2, %3, %4
%endmacro
%macro C4_V_LSHL_ADD_U32 4
    C4_VOP3 0x1FD, %1, %2, %3, %4
%endmacro
%macro C4_V_ADD3_U32 4
    C4_VOP3 0x1FF, %1, %2, %3, %4
%endmacro
; 2-source VOP3 ops: vdst, src0, src1
%macro C4_V_MUL_LO_U32 3
    C4_VOP3 0x285, %1, %2, %3, 0
%endmacro
%macro C4_V_MUL_HI_U32 3
    C4_VOP3 0x286, %1, %2, %3, 0
%endmacro
%macro C4_V_LDEXP_F32 3
    C4_VOP3 0x288, %1, %2, %3, 0
%endmacro
%macro C4_V_CVT_PKRTZ_F16_F32 3
    C4_VOP3 0x296, %1, %2, %3, 0
%endmacro
%macro C4_V_READLANE_B32 3              ; sdst, vsrc (VGPR index), lane (SGPR or inline const)
    C4_VOP3 0x289, %1, R_VSRC(%2), %3, 0
%endmacro
%macro C4_V_MBCNT_LO_U32_B32 3          ; vdst, src0 (mask), src1 (add)
    C4_VOP3 0x28C, %1, %2, %3, 0
%endmacro
%macro C4_V_MBCNT_HI_U32_B32 3
    C4_VOP3 0x28D, %1, %2, %3, 0
%endmacro
; VOPC as VOP3 (e64): result to any SGPR pair. op = the VOPC opcode (C4_V_CMP_* table)
%macro C4_V_CMP_E64 4                   ; vopc_op, sdst pair, src0, src1
    C4_VOP3 (%1), %2, %3, %4, 0
%endmacro
%define C4_OP_CMP_LT_F32    0x41
%define C4_OP_CMP_GT_F32    0x44
%define C4_OP_CMP_LT_U32    0xC9
%define C4_OP_CMP_EQ_U32    0xCA
%define C4_OP_CMP_LE_U32    0xCB
%define C4_OP_CMP_GT_U32    0xCC
%define C4_OP_CMP_NE_U32    0xCD
%define C4_OP_CMP_GE_U32    0xCE
%macro C4_V_CNDMASK_B32_E64 4           ; vdst, src0 (mask 0), src1 (mask 1), sgpr pair mask
    C4_VOP3 0x100, %1, %2, %3, %4
%endmacro

; v_dot4_i32_i8 (VOP3P, signed x signed): vdst = src2 + sum_i src0.i8[i] * src1.i8[i]
; Replaces gfx1201 v_dot4_i32_iu8 with neg_lo = signed/signed (R4_V_DOT4_I32_I8).
; Unsigned 4/5/6-bit weights (0..63) are also valid signed int8 values.
%macro C4_V_DOT4_I32_I8 4               ; vdst, src0, src1, src2
    dd (0xD3A84000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; VOP3P has a 7-bit opcode. Outside packed math, dot and accumulator
; transfers, check the full MAI opcode byte just as in C4_MFMA.
; Packed FP32: bare vdst pair, 9-bit sources, optional op_sel_hi.
; Bit i clear broadcasts the low word of source i to the high result.
%macro C4_VOP3P 6                       ; op, vdst, src0, src1, src2, op_sel_hi
%if !(((%1) >= 0 && (%1) <= 0x12) || ((%1) >= 0x20 && (%1) <= 0x23) || \
      ((%1) >= 0x26 && (%1) <= 0x2B) || ((%1) >= 0x30 && (%1) <= 0x33) || \
      (%1) == 0x58 || (%1) == 0x59)
    C4_CHECK_MFMA_OP 0x80 + (%1)
%endif
    dd (0xD3800000 | (((%1) & 0x7F) << 16) | ((((%6) >> 2) & 1) << 14) | ((%2) & 0xFF))
    dd ((((%6) & 3) << 27) | (((%5) & 0x1FF) << 18) | (((%4) & 0x1FF) << 9) | ((%3) & 0x1FF))
%endmacro
%macro C4_V_PK_FMA_F32 4-5 7
    C4_VOP3P 0x30, %1, %2, %3, %4, %5
%endmacro
%macro C4_V_PK_MUL_F32 3-4 3
    C4_VOP3P 0x31, %1, %2, %3, 0, ((%4) | 4)
%endmacro
%macro C4_V_PK_ADD_F32 3-4 3
    C4_VOP3P 0x32, %1, %2, %3, 0, ((%4) | 4)
%endmacro

; Accumulator transfers. Bare AGPR/VGPR indices, except WRITE's 9-bit src0.
%macro C4_V_ACCVGPR_READ_B32 2          ; vdst, asrc
    C4_VOP3P 0x58, %1, R_VSRC(%2), 0, 0, 7
%endmacro
%macro C4_V_ACCVGPR_WRITE_B32 2         ; adst, src0
    C4_VOP3P 0x59, %1, %2, 0, 0, 7
%endmacro
%macro C4_V_ACCVGPR_MOV_B32 2           ; adst, asrc
    C4_VOP1 0x52, %1, R_VSRC(%2)
%endmacro

; Native MAI: D (bare VGPR), A/B/C (9-bit fields). R_ASRC(a) selects
; AGPRs on any operand, with D and register C always in the same bank.
; No implicit waits. For the 4x4 / 16x16 / 32x32 ops below, allow 5 / 11 / 19
; states before reading D or overwriting it with a VALU, 1 / 7 / 15 before
; a VALU overwrites C. MFMA srcC can forward the full result immediately;
; a partial overlap needs 2 / 8 / 16 states. Wait 2 from a VALU input write
; and 4 from a VALU write to EXEC (LLVM checkMAIHazards90A, checkMAIVALUHazards).
%macro C4_CHECK_MFMA_OP 1
%assign %%op (%1)
%if %%op == 0xD7
    C4_NO_I8X32
%elif (%%op >= 0xF0 && %%op <= 0xFF) || %%op == 0xAD || %%op == 0xAE
    C4_NO_FP8
%elif %%op == 0xE0 || %%op == 0xE1
%error "gfx90a: use the BF16 _1k MFMA encodings"
%elif %%op == 0xB5
%error "gfx90a: use C4_MFMA_F32_16X16X32_BF16_X"
%elif !((%%op >= 0xC0 && %%op <= 0xC2) || %%op == 0xC4 || %%op == 0xC5 || \
        (%%op >= 0xC8 && %%op <= 0xCA) || %%op == 0xCC || %%op == 0xCD || \
        (%%op >= 0xD0 && %%op <= 0xD2) || %%op == 0xD4 || %%op == 0xD5 || \
        (%%op >= 0xE3 && %%op <= 0xEF && %%op != 0xEA))
%error "gfx90a: unsupported MFMA opcode"
%endif
%endmacro
%macro C4_MFMA 5                        ; opcode byte, D, A, B, C
    C4_CHECK_MFMA_OP %1
%if (%5) >= 256 && (((%2) ^ (%5)) & 0x200)
%error "C4_MFMA: D and C must use the same register bank"
%endif
    dd (0xD3000000 | ((%1) << 16) | (((%2) & 0x200) << 6) | ((%2) & 0xFF))
    dd ((((%4) & 0x200) << 19) | (((%3) & 0x200) << 18) | (((%5) & 0x1FF) << 18) | (((%4) & 0x1FF) << 9) | ((%3) & 0x1FF))
%endmacro
%define C4_V_MFMA_F32_4X4X1_F32         C4_MFMA 0xC2,
%define C4_V_MFMA_F32_16X16X4_F32       C4_MFMA 0xC5,
%define C4_V_MFMA_F32_16X16X16_BF16     C4_MFMA 0xE7,
%define C4_V_MFMA_F32_32X32X8_BF16      C4_MFMA 0xE6,
%define C4_V_MFMA_F32_16X16X16_F16      C4_MFMA 0xCD,
%define C4_V_MFMA_F32_32X32X8_F16       C4_MFMA 0xCC,
%define C4_V_MFMA_I32_16X16X16_I8       C4_MFMA 0xD5,

; Both split operations write only D[0:3]. Full EXEC required; caller waits
; for memory and earlier MFMA inputs, and for any VALU write to EXEC.
; Cover 2 states from ordinary VALU inputs, 0 between the two identical
; MFMAs (full D -> C forwarding) and 8 passes + 3 states before any use of D.
%macro C4_HAZ_MFMA16 0
    C4_S_NOP 7
    C4_S_NOP 2
%endmacro

; BF16: use the same K permutation for A and B. Each step consumes two
; VGPRs per input and rounds its FP32 accumulator independently.
%macro C4_SPLIT_MFMA 5                  ; D, A, B (indices), C (9-bit), A/B width
%if (%5) != 4
%error "gfx90a (CDNA2) has no FP8/BF8 instructions; C4_SPLIT_MFMA is BF16 only"
%endif
%if ((%1) | (%2) | (%3)) & 1 || (%1) < 0 || (%1) > 252 || (%2) < 0 || (%2) > 252 || (%3) < 0 || (%3) > 252
%error "C4_SPLIT_MFMA: D/A/B must be even, in-range VGPR tuples"
%endif
%if ((%1) < (%2)+4 && (%2) < (%1)+4) || ((%1) < (%3)+4 && (%3) < (%1)+4)
%error "C4_SPLIT_MFMA: D must not overlap A/B"
%endif
%if (%4) >= 256 && (((%4) & 1) || (%4) > R_VSRC(252))
%error "C4_SPLIT_MFMA: register C must be an even VGPR tuple"
%endif
    C4_S_NOP 1
    C4_V_MFMA_F32_16X16X16_BF16 %1, R_VSRC(%2), R_VSRC(%3), %4
    C4_V_MFMA_F32_16X16X16_BF16 %1, R_VSRC((%2)+2), R_VSRC((%3)+2), R_VSRC(%1)
    C4_HAZ_MFMA16
%endmacro
%macro C4_MFMA_F32_16X16X32_BF16_X 4   ; D, R_VSRC(A), R_VSRC(B), C
    C4_SPLIT_MFMA %1, (%2)-256, (%3)-256, %4, 4
%endmacro

; Same operands as v_mfma_i32_16x16x32_i8. Low then high dwords take
; the same permutation of K in A and B. All 32 signed byte products and
; C are summed modulo 2^32, so regrouping is bit-identical, even on wrap.
; D must not clobber the high inputs. Preserve AGPR bank bits when D is C.
%define C4_MFMA_TUPLE(src, n) (!((src) & 1) && ((src) & ~0x200) >= R_VSRC(0) && ((src) & ~0x200) <= R_VSRC(256-(n)))
%macro C4_MFMA_I32_16X16X32_I8_X 4     ; D, A pair, B pair, C (as C4_MFMA)
%assign %%acc ((%1) | 0x100)
%if !C4_MFMA_TUPLE(%%acc, 4) || ((%1) > 252 && (%1) < R_ASRC(0))
%error "i8 split: D must be an even, in-range register tuple"
%endif
%if !C4_MFMA_TUPLE(%2, 2) || !C4_MFMA_TUPLE(%3, 2)
%error "i8 split: A/B must be even, in-range R_VSRC or R_ASRC pairs"
%endif
%if (%4) >= 256 && !C4_MFMA_TUPLE(%4, 4)
%error "i8 split: register C must be an even, in-range tuple"
%endif
%if (%%acc < (%2)+2 && (%2) < %%acc+4) || (%%acc < (%3)+2 && (%3) < %%acc+4)
%error "i8 split: D must not overlap A/B"
%endif
    C4_S_NOP 1
    C4_V_MFMA_I32_16X16X16_I8 %1, %2, %3, %4
    C4_V_MFMA_I32_16X16X16_I8 %1, (%2)+1, (%3)+1, %%acc
    C4_HAZ_MFMA16
%endmacro

; Both BF16 macros write only D, T0 and T1. No EXEC/VCC/SCC changes or
; internal wait states (ordinary VALU dependencies). Caller waits for loads,
; MFMA and dot inputs and observes normal VALU output hazards.
%macro C4_BF16_CHECK 5                 ; D, src0, src1 (9-bit), T0, T1
%if (%1) < 0 || (%1) > 255 || (%4) < 0 || (%4) > 255 || (%5) < 0 || (%5) > 255
%error "BF16: D/T0/T1 must be VGPR indices"
%endif
%if (%4) == (%5) || (%1) == (%4) || (%1) == (%5) || (%2) == R_VSRC(%4) || (%2) == R_VSRC(%5) || (%3) == R_VSRC(%4) || (%3) == R_VSRC(%5)
%error "BF16: two distinct scratch VGPRs required, not overlapping D or sources"
%endif
%endmacro

; Upper 16 bits of T = BF16 RNE. Bias = 0x7fff + least retained bit.
; Signed (infinity - abs(bits)) is negative only for NaNs. Select their
; original sign/payload and force the quiet bit, even for e.g. 0x7f800001.
%macro C4_BF16_RNE_HI 3               ; T, src (9-bit), scratch
    C4_V_BFE_U32     %1, %2, R_IMM(16), R_IMM(1)
    C4_V_ADD_U32     %1, S_LIT32, %1
    dd 0x7FFF
    C4_V_ADD_U32     %1, %2, %1
    C4_V_BFE_U32     %3, %2, R_IMM(0), R_IMM(31)
    C4_V_SUB_U32     %3, S_LIT32, %3
    dd 0x7F800000
    C4_V_ASHRREV_I32 %3, R_IMM(31), %3
    C4_VOP3 0x1CA, %1, R_VSRC(%3), %2, R_VSRC(%1) ; v_bfi_b32
    C4_V_AND_B32     %3, S_LIT32, %3
    dd 0x00400000
    C4_V_OR_B32      %1, R_VSRC(%3), %1
%endmacro

; D = bf16(src0) | bf16(src1)<<16. Convert an aliased source first so D
; can be borrowed as scratch on the second conversion. Same inputs need one.
%macro C4_CVT_PK_BF16_F32_X 5          ; D, src0, src1, T0, T1
    C4_BF16_CHECK %1, %2, %3, %4, %5
%if (%2) == (%3)
    C4_BF16_RNE_HI %4, %2, %5
    C4_V_MOV_B32_LIT %1, 0x03020302
    C4_V_PERM_B32 %1, R_VSRC(%4), R_VSRC(%4), R_VSRC(%1)
%else
%if (%3) == R_VSRC(%1)
    C4_BF16_RNE_HI %5, %3, %4
    C4_BF16_RNE_HI %4, %2, %1
%else
    C4_BF16_RNE_HI %4, %2, %5
    C4_BF16_RNE_HI %5, %3, %1
%endif
    C4_V_MOV_B32_LIT %1, 0x07060302
    C4_V_PERM_B32 %1, R_VSRC(%5), R_VSRC(%4), R_VSRC(%1)
%endif
%endmacro

; D = fma(A.hi, B.hi, fma(A.lo, B.lo, D)). The low FMA rounds to FP32.
; Retain D until both high halves have been read, even when D aliases A/B.
%macro C4_DOT2C_F32_BF16_X 5           ; D, src0 (9-bit), vsrc1, T0, T1
    C4_BF16_CHECK %1, %2, R_VSRC(%3), %4, %5
%if (%2) < 256
    C4_VOP3 0x112, %4, R_IMM(16), %2, 0 ; v_lshlrev_b32_e64
%else
    C4_V_LSHLREV_B32 %4, R_IMM(16), (%2)-256
%endif
    C4_V_LSHLREV_B32 %5, R_IMM(16), %3
    C4_V_FMA_F32 %5, R_VSRC(%4), R_VSRC(%5), R_VSRC(%1)
%if (%2) < 256
    C4_V_MOV_B32 %4, %2
    C4_V_AND_B32 %4, S_LIT32, %4
%else
    C4_V_AND_B32 %4, S_LIT32, (%2)-256
%endif
    dd 0xFFFF0000
    C4_V_AND_B32 %1, S_LIT32, %3
    dd 0xFFFF0000
    C4_V_FMA_F32 %1, R_VSRC(%4), R_VSRC(%1), R_VSRC(%5)
%endmacro

; Unsupported encoders. Single-line aliases also intercept kernel-local
; multi-line macros that would otherwise emit raw words for newer ISAs.
%macro C4_NO_FP8 0-*
%error "gfx90a (CDNA2) has no FP8/BF8 instructions"
%endmacro
%define C4_V_CVT_PK_FP8_F32              C4_NO_FP8
%define C4_V_CVT_F32_FP8                 C4_NO_FP8
%define C4_V_CVT_PK_BF8_F32              C4_NO_FP8
%define C4_V_CVT_F32_BF8                 C4_NO_FP8
%define C4_V_CVT_PK_F32_FP8              C4_NO_FP8
%define C4_V_CVT_PK_F32_BF8              C4_NO_FP8
%define C4_V_CVT_SR_FP8_F32              C4_NO_FP8
%define C4_V_CVT_SR_BF8_F32              C4_NO_FP8
%define C4_V_MFMA_F32_16X16X32_BF8_BF8   C4_NO_FP8
%define C4_V_MFMA_F32_16X16X32_BF8_FP8   C4_NO_FP8
%define C4_V_MFMA_F32_16X16X32_FP8_BF8   C4_NO_FP8
%define C4_V_MFMA_F32_16X16X32_FP8_FP8   C4_NO_FP8
%define C4_V_MFMA_F32_32X32X16_BF8_BF8   C4_NO_FP8
%define C4_V_MFMA_F32_32X32X16_BF8_FP8   C4_NO_FP8
%define C4_V_MFMA_F32_32X32X16_FP8_BF8   C4_NO_FP8
%define C4_V_MFMA_F32_32X32X16_FP8_FP8   C4_NO_FP8
%define C4_V_MFMA_F32_16X16X32_FP8       C4_NO_FP8
%define C4_V_MFMA_F32_16X16X128_FP8      C4_NO_FP8
%define C4_MFMA_F32_16X16X128_FP8_X      C4_NO_FP8

%macro C4_NO_I8X32 0-4
%error "gfx90a: use C4_MFMA_I32_16X16X32_I8_X"
%endmacro
%define C4_V_MFMA_I32_16X16X32_I8 C4_NO_I8X32
%define MFMA_I32_16X16X32_I8      C4_NO_I8X32
%macro C4_V_MFMA_I32_32X32X16_I8 4
%error "gfx90a: no 32x32x16 i8 MFMA"
%endmacro
%macro C4_V_MFMA_F32_16X16X8_XF32 4
%error "gfx90a: no XF32 MFMA"
%endmacro
%define C4_V_MFMA_F32_32X32X4_XF32 C4_V_MFMA_F32_16X16X8_XF32
%macro C4_V_MOV_B64 2
%error "gfx90a: use two C4_V_MOV_B32 instructions"
%endmacro
%macro C4_V_LSHL_ADD_U64 4
%error "gfx90a: no v_lshl_add_u64"
%endmacro
%macro C4_S_GETREG_XCC_ID 1
%error "gfx90a: no hardware register for this ID"
%endmacro
%macro C4_DS_PK_ADD_F16 2-4
%error "gfx90a: no ds_pk_add instructions"
%endmacro
%define C4_DS_PK_ADD_BF16     C4_DS_PK_ADD_F16
%define C4_DS_PK_ADD_RTN_F16  C4_DS_PK_ADD_F16
%define C4_DS_PK_ADD_RTN_BF16 C4_DS_PK_ADD_F16
%macro C4_GLOBAL_ATOMIC_PK_ADD_BF16 5-6
%error "gfx90a: no global_atomic_pk_add_bf16"
%endmacro
%macro C4_V_PERMLANE16_SWAP_B32 2
%error "gfx90a: use C4_PERMLANE16_SWAP_X or C4_RED_PL16"
%endmacro
%macro C4_V_PERMLANE32_SWAP_B32 2
%error "gfx90a: use C4_PERMLANE32_SWAP_X or C4_RED_PL32"
%endmacro
%macro C4_V_DOT2C_F32_BF16 3
%error "gfx90a: use C4_DOT2C_F32_BF16_X"
%endmacro
%macro C4_V_CVT_PK_BF16_F32 3
%error "gfx90a: use C4_CVT_PK_BF16_F32_X"
%endmacro
%macro C4_V_MFMA_F32_16X16X32_BF16 4
%error "gfx90a: use C4_MFMA_F32_16X16X32_BF16_X"
%endmacro
%macro C4_BUFFER_INV 0-1
%error "gfx90a: no buffer_inv; use C4_AGENT_ACQUIRE or C4_SYSTEM_ACQUIRE"
%endmacro
%define C4_BUFFER_INV_SC1  C4_BUFFER_INV CPOL_SC1
%define C4_BUFFER_INV_L1   C4_BUFFER_INV
%define C4_BUFFER_WBL2_SC1 C4_BUFFER_WBL2 CPOL_SC1
%macro C4_GLOBAL_LOAD_LDS_DWORD 2-4
%error "gfx90a: no global_load_lds; use VGPR loads + LDS stores"
%endmacro
%define C4_GLOBAL_LOAD_LDS_UBYTE   C4_GLOBAL_LOAD_LDS_DWORD
%define C4_GLOBAL_LOAD_LDS_SBYTE   C4_GLOBAL_LOAD_LDS_DWORD
%define C4_GLOBAL_LOAD_LDS_USHORT  C4_GLOBAL_LOAD_LDS_DWORD
%define C4_GLOBAL_LOAD_LDS_SSHORT  C4_GLOBAL_LOAD_LDS_DWORD
%define C4_GLOBAL_LOAD_LDS_DWORDX4 C4_GLOBAL_LOAD_LDS_DWORD
%define GLOBAL_LOAD_LDS_DWORDX4    C4_GLOBAL_LOAD_LDS_DWORD
%define GLD_LDS_X4                 C4_GLOBAL_LOAD_LDS_DWORD

; SOP2 extras
%macro C4_S_MIN_U32 3
    C4_SOP2 0x07, %1, %2, %3
%endmacro
%macro C4_S_MAX_U32 3
    C4_SOP2 0x09, %1, %2, %3
%endmacro
%macro C4_S_CSELECT_B32 3
    C4_SOP2 0x0A, %1, %2, %3
%endmacro
%macro C4_S_OR_B64 3
    C4_SOP2 0x0F, %1, %2, %3
%endmacro
%macro C4_S_ANDN2_B64 3
    C4_SOP2 0x13, %1, %2, %3
%endmacro
%macro C4_S_BFE_U32_LIT 3               ; sdst, ssrc0, (width << 16) | offset
    C4_SOP2 0x25, %1, %2, S_LIT32
    dd (%3)
%endmacro
%macro C4_S_ADD_U32_LIT 3               ; sdst, ssrc0, imm32
    C4_SOP2 0x00, %1, %2, S_LIT32
    dd (%3)
%endmacro

; GLOBAL stores (vaddr, vdata, saddr, offset, cpol)
%macro C4_GLOBAL_STORE_DWORDX2 5
    C4_GLOBAL 0x1D, 0, %1, %2, %3, %4, %5
%endmacro
%macro C4_GLOBAL_STORE_DWORDX4 5
    C4_GLOBAL 0x1F, 0, %1, %2, %3, %4, %5
%endmacro

; DS wide ops
%macro C4_DS_READ_B64 3                 ; vdst, addr, offset
    C4_DS 0x76, %1, %2, 0, 0, %3
%endmacro
%macro C4_DS_READ_B128 3
    C4_DS 0xFF, %1, %2, 0, 0, %3
%endmacro
%macro C4_DS_WRITE_B8 3                 ; addr, data (low byte), offset
    C4_DS 0x1E, 0, %1, %2, 0, %3
%endmacro
%macro C4_DS_WRITE_B64 3                ; addr, data, offset
    C4_DS 0x4D, 0, %1, %2, 0, %3
%endmacro
%macro C4_DS_WRITE_B128 3
    C4_DS 0xDF, 0, %1, %2, 0, %3
%endmacro

; ============================================================================
; DPP (GFX9 VOP_DPP): src0 field = 0xFA, then
;   dw1 = row_mask << 28 | bank_mask << 24 | bound_ctrl << 19 | ctrl << 8 | vsrc0
; GFX9 has no row_xmask / row_share (GFX10+). Hazard: a VALU that writes the
; DPP source VGPR needs 2 wait states before the DPP op (C4_HAZ_DPP); a write
; of EXEC needs 5 (C4_HAZ_EXEC_DPP).
; ============================================================================
%define DPP_QUAD_PERM(a,b,c,d)  ((a) | ((b) << 2) | ((c) << 4) | ((d) << 6))
%define DPP_ROW_SHL(n)          (0x100 + (n))
%define DPP_ROW_SHR(n)          (0x110 + (n))
%define DPP_ROW_ROR(n)          (0x120 + (n))
%define DPP_WAVE_SHL1           0x130
%define DPP_WAVE_ROL1           0x134
%define DPP_WAVE_SHR1           0x138
%define DPP_WAVE_ROR1           0x13C
%define DPP_ROW_MIRROR          0x140
%define DPP_ROW_HALF_MIRROR     0x141
%define DPP_ROW_BCAST15         0x142
%define DPP_ROW_BCAST31         0x143
%macro C4_VOP2_DPP 8                    ; op, vdst, vsrc0, vsrc1, ctrl, row_mask, bank_mask, bound_ctrl
    C4_VOP2 %1, %2, 0xFA, %4
    dd ((((%6) & 0xF) << 28) | (((%7) & 0xF) << 24) | (((%8) & 1) << 19) | (((%5) & 0x1FF) << 8) | ((%3) & 0xFF))
%endmacro
%macro C4_VOP1_DPP 7                    ; op, vdst, vsrc0, ctrl, row_mask, bank_mask, bound_ctrl
    C4_VOP1 %1, %2, 0xFA
    dd ((((%5) & 0xF) << 28) | (((%6) & 0xF) << 24) | (((%7) & 1) << 19) | (((%4) & 0x1FF) << 8) | ((%3) & 0xFF))
%endmacro
%macro C4_V_ADD_F32_DPP 4               ; vdst, vsrc0 (permuted), vsrc1, ctrl (all rows/banks)
    C4_VOP2_DPP 0x01, %1, %2, %3, %4, 0xF, 0xF, 0
%endmacro
%macro C4_V_MAX_F32_DPP 4
    C4_VOP2_DPP 0x0B, %1, %2, %3, %4, 0xF, 0xF, 0
%endmacro
%macro C4_V_MOV_B32_DPP 3               ; vdst, vsrc0, ctrl (all rows/banks)
    C4_VOP1_DPP 0x01, %1, %2, %3, 0xF, 0xF, 0
%endmacro
%macro C4_HAZ_DPP 0                     ; VALU writes VGPR -> DPP reads it: 2
    C4_S_NOP 1
%endmacro
%macro C4_HAZ_EXEC_DPP 0                ; EXEC write -> DPP: 5
    C4_S_NOP 4
%endmacro
%macro C4_HAZ_READLANE 0
    C4_S_NOP 0
%endmacro

; ============================================================================
; Cross-lane exchange. Full EXEC; inputs and scratch must be ready (including
; MFMA/VMEM hazards). No LDS allocation, EXEC, VCC or SCC changes. All DS
; results are waited for internally. Observe DPP waits on VALU outputs.
; ============================================================================
%define C4_SWIZZLE_XOR(m) (0x1F | ((m) << 10))   ; AND=31, OR=0, XOR=m
%macro C4_XOR_ADDR 2                    ; vT = (wave lane ^ m) * 4
    C4_V_MBCNT_LO_U32_B32 %1, R_NEG(1), R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 %1, R_NEG(1), R_VSRC(%1)
    C4_V_XOR_B32          %1, R_IMM(%2), %1
    C4_V_LSHLREV_B32      %1, R_IMM(2), %1
%endmacro
; vD[lane] = vS[lane ^ m]. vD may equal vS; vT clobbered only for m >= 32.
%macro C4_XOR_SHUF_X 4                  ; vD, vS, m, vT
%if (%3) < 1 || (%3) > 63
%error "C4_XOR_SHUF_X: m must be 1..63"
%elif (%3) < 32
    C4_DS_SWIZZLE_B32 %1, %2, C4_SWIZZLE_XOR(%3)
%else
%if (%4) == (%2)
%error "C4_XOR_SHUF_X: vT must not alias vS"
%endif
    C4_XOR_ADDR %4, %3
    C4_DS_BPERMUTE_B32 %1, %4, %2
%endif
    C4_S_WAITCNT_LGKMCNT 0
%endmacro

; Exchange odd groups of A with even groups of B (group width 16 or 32).
; Writes A, B, vT0, vT1 and s[M:M+1] only. Gather both partners before
; replacing either input; the second bpermute can overwrite its own address.
%macro C4_PERMLANE_SWAP_X 6             ; vA, vB, vT0, vT1, sM, width
%if ((%5) & 1) || (%5) < 0 || (%5) > 100
%error "C4_PERMLANE_SWAP_X: sM must be an even scratch SGPR pair base"
%endif
%if (%1) == (%2) || (%1) == (%3) || (%1) == (%4) || (%2) == (%3) || (%2) == (%4) || (%3) == (%4)
%error "C4_PERMLANE_SWAP_X: A, B, T0 and T1 must be distinct VGPRs"
%endif
%if (%6) == 16
    C4_DS_SWIZZLE_B32  %3, %2, C4_SWIZZLE_XOR(16)
    C4_DS_SWIZZLE_B32  %4, %1, C4_SWIZZLE_XOR(16)
    C4_S_MOV_B32_LIT   %5, 0xFFFF0000
    C4_S_MOV_B32       (%5)+1, %5
%else
    C4_XOR_ADDR        %4, 32
    C4_DS_BPERMUTE_B32 %3, %4, %2
    C4_DS_BPERMUTE_B32 %4, %4, %1
    C4_S_MOV_B32       %5, R_IMM(0)
    C4_S_MOV_B32       (%5)+1, R_NEG(1)
%endif
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CNDMASK_B32_E64 %1, R_VSRC(%1), R_VSRC(%3), %5
    C4_V_CNDMASK_B32_E64 %2, R_VSRC(%4), R_VSRC(%2), %5
%endmacro
%macro C4_PERMLANE16_SWAP_X 5
    C4_PERMLANE_SWAP_X %1, %2, %3, %4, %5, 16
%endmacro
%macro C4_PERMLANE32_SWAP_X 5
    C4_PERMLANE_SWAP_X %1, %2, %3, %4, %5, 32
%endmacro

; ============================================================================
; Wave64 reductions.
; %1 = VOP2 opcode (C4_RED_ADD_F32 / C4_RED_MAX_F32 / C4_RED_MIN_F32 /
; C4_RED_ADD_U32), %2 = value VGPR (in/out), %3 = temp VGPR (clobbered).
; Full EXEC required. The result is in every lane of the group. Wait for
; memory/MFMA inputs and EXEC -> DPP before entry. DPP and DS waits inside.
;   C4_ROW16_RED   : 16-lane rows        (lanes 16r .. 16r+15)
;   C4_HALF32_RED  : 32-lane halves      (lanes 0..31, 32..63)
;   C4_WAVE64_RED  : all 64 lanes
; ============================================================================
%define C4_RED_ADD_F32  0x01
%define C4_RED_MIN_F32  0x0A
%define C4_RED_MAX_F32  0x0B
%define C4_RED_ADD_U32  0x34
%macro C4_ROW16_RED 3
    C4_HAZ_DPP
    C4_VOP2_DPP %1, %2, %2, %2, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP %1, %2, %2, %2, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP %1, %2, %2, %2, DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP %1, %2, %2, %2, DPP_ROW_MIRROR, 0xF, 0xF, 0
%endmacro
; gfx950's swap of tmp=v with v always presents (low, high) as (src0, src1).
; Do not reverse that order in half the lanes: NaN payloads can differ. The
; two identity DPP operations update disjoint rows without borrowing SGPRs.
%macro C4_RED_PAIR 4                    ; op, v, tmp = partner, low row mask
    C4_HAZ_DPP
    C4_VOP2_DPP %1, %2, %2, %3, DPP_QUAD_PERM(0,1,2,3), %4, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP %1, %2, %3, %2, DPP_QUAD_PERM(0,1,2,3), (0xF ^ (%4)), 0xF, 0
%endmacro
%macro C4_RED_PL16 3                    ; rows (0,1) and (2,3) combined
    C4_XOR_SHUF_X %3, %2, 16, %3
    C4_RED_PAIR %1, %2, %3, 0x5
%endmacro
%macro C4_RED_PL32 3                    ; halves combined
    C4_XOR_SHUF_X %3, %2, 32, %3
    C4_RED_PAIR %1, %2, %3, 0x3
%endmacro
%macro C4_HALF32_RED 3
    C4_ROW16_RED %1, %2, %3
    C4_RED_PL16 %1, %2, %3
%endmacro
%macro C4_WAVE64_RED 3
    C4_ROW16_RED %1, %2, %3
    C4_RED_PL16 %1, %2, %3
    C4_RED_PL32 %1, %2, %3
%endmacro
; Short names for the common cases.
%macro C4_WAVE64_SUM_F32 2
    C4_WAVE64_RED C4_RED_ADD_F32, %1, %2
%endmacro
%macro C4_WAVE64_MAX_F32 2
    C4_WAVE64_RED C4_RED_MAX_F32, %1, %2
%endmacro
%macro C4_HALF32_SUM_F32 2
    C4_HALF32_RED C4_RED_ADD_F32, %1, %2
%endmacro
%macro C4_HALF32_MAX_F32 2
    C4_HALF32_RED C4_RED_MAX_F32, %1, %2
%endmacro
%macro C4_ROW16_SUM_F32 2
    C4_ROW16_RED C4_RED_ADD_F32, %1, %2
%endmacro
%macro C4_ROW16_MAX_F32 2
    C4_ROW16_RED C4_RED_MAX_F32, %1, %2
%endmacro

; ============================================================================
; Shared Wave64 Router Helper: Broadcast Canonical Lane-0 Winner & Mask Slot
; ============================================================================
; Under exact selection-score ties across lanes, strict-GT XOR bpermute
; reductions leave different lanes holding different winning expert IDs and
; unbiased scores. Broadcast lane 0's canonical (win_id, win_score) across
; the Wave64 and mask only that single slot to neg_inf.
;
; Args: v_win_id, v_win_score, s_win_id, s_win_score, v_lane, v_slot_tmp,
;       v_sel_base, n_slots, v_neg_inf
; Effects:
;   - s_win_id    <- lane-0 v_win_id
;   - s_win_score <- lane-0 v_win_score
;   - v_win_id    <- s_win_id (uniform across all 64 lanes)
;   - v_win_score <- s_win_score (uniform across all 64 lanes)
;   - v[v_sel_base + j] <- v_neg_inf where (v_lane + 64 * j) == s_win_id
%macro C4_ROUTER_BROADCAST_MASK_WINNER 9
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32  %3, R_VSRC(%1)
    C4_V_READFIRSTLANE_B32  %4, R_VSRC(%2)
    C4_HAZ_VALU_SGPR
    C4_V_MOV_B32            %1, %3
    C4_V_MOV_B32            %2, %4
    C4_V_MOV_B32            %6, R_VSRC(%5)
    %assign _cbmw_j 0
    %rep %8
    %if _cbmw_j > 0
    C4_V_ADD_U32            %6, R_IMM(64), %6
    %endif
    C4_V_CMP_EQ_U32         %3, %6
    C4_V_CNDMASK_B32        (%7 + _cbmw_j), R_VSRC(%7 + _cbmw_j), %9
    %assign _cbmw_j _cbmw_j + 1
    %endrep
%endmacro
