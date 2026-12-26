; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; toolchain/isa/rdna2_gfx1030.inc - Pure NASM AMD RDNA2 (gfx1030 / GFX10.3) ISA
;
; R4_ and RDNA4_KERNEL_DESC retain the wave32 kernel API, not the GFX12 ISA.
; Check the encodings with toolchain/verify/cdna4_verify.py --mcpu gfx1030.
;   * Kernarg is the only user SGPR pair (s[0:1]). TGID_X_EN puts the group
;     id in s2: read S_TTMP9 before repurposing s2, including in the same op.
;   * Use IEEE_MODE=0 for min/max_num. The two dot4 forms are i8.i8 and u8.u8.
;   * Waits use VM, VS and shared LGKM counters. SMEM B96 is two loads.
;   * Large global offsets fold a multiple of 2048 into the 32-bit vaddr.
;     vaddr + that high part must stay in [0, 2^32); no carry or borrow is
;     propagated to the scalar base. Offsets must be preprocessor constants.
; ============================================================================

; --- Register operand encodings (GFX10 9-bit src / 8-bit vdst / 7-bit sdst) ---
; SGPRs: s0..s105 = 0..105; vcc_lo = 106, vcc_hi = 107, m0 = 124, null = 125, exec_lo = 126
; Inline integer constants: 0..64 = 128..192; -1..-16 = 193..208
; Inline float constants: 0.5=240, -0.5=241, 1.0=242, -1.0=243, 2.0=244, -2.0=245,
;                         4.0=246, -4.0=247, 1/(2*pi)=248
; Literal 32-bit constant: 255
; VGPRs (in 9-bit VOP3/VOP2/VOP1/VOPC src0): 256 + vN

%define S_VCC_LO        106
%define S_VCC_HI        107
%define S_TTMP9         2               ; workgroup_id_x follows the two user SGPRs
%define S_NULL          125
%define S_M0            124
%define S_EXEC_LO       126
%define S_LIT32         255

%define R_IMM(n)        (128 + (n))     ; inline int constant 0..64
%define R_NEG(n)        (192 + (n))     ; inline neg int constant -1..-16 (pass 1..16)
%define R_F05           240             ; 0.5f
%define R_FN05          241             ; -0.5f
%define R_F1            242             ; 1.0f
%define R_FN1           243             ; -1.0f
%define R_F2            244             ; 2.0f
%define R_FN2           245             ; -2.0f
%define R_F4            246             ; 4.0f
%define R_FN4           247             ; -4.0f
%define R_INV2PI        248             ; 1.0 / (2*pi) = 0.15915494f
%define R_VSRC(v)       (256 + (v))     ; VGPR as 9-bit VOP src operand

; --- 64-byte HSA kernel_descriptor_t (gfx1030 / Wave32) ---
; RDNA4_KERNEL_DESC entry_off, kernarg_sz, lds_bytes, vgprs, sgprs, rsrc2_extra
;   entry_off   : byte offset from descriptor to code (256 required for alignment)
;   kernarg_sz  : bytes of kernel arguments
;   lds_bytes   : group_segment_fixed_size (LDS bytes)
;   vgprs       : VGPR count (granulated in blocks of 8 on gfx10 wave32 -> (vgprs-1)/8)
;   sgprs       : SGPR count (ignored on gfx10, always 0 in rsrc1)
;   rsrc2_extra : extra bits for COMPUTE_PGM_RSRC2 (TGID_X_EN always set)
%macro RDNA4_KERNEL_DESC 6
    dd (%3)                                 ; +0x00: group_segment_fixed_size (LDS)
    dd 0                                    ; +0x04: private_segment_fixed_size
    dd (%2)                                 ; +0x08: kernarg_size
    dd 0                                    ; +0x0C: reserved
    dq (%1)                                 ; +0x10: kernel_code_entry_byte_offset
    times 20 db 0                           ; +0x18..+0x2B: reserved
    dd 0                                    ; +0x2C: compute_pgm_rsrc3
    dd (0xE00F0000 | (((%4) - 1) / 8))      ; +0x30: compute_pgm_rsrc1
    dd (0x00000084 | (%6))                  ; +0x34: compute_pgm_rsrc2 (s[0:1], tgid_x)
    dw 0x0408                               ; +0x38: kernel_code_properties (kernarg+wave32)
    times 6 db 0                            ; +0x3A..+0x3F: reserved
%endmacro

; ============================================================================
; SOPP — Scalar Operations & Relative Branches (32-bit, prefix 0xBF800000)
; ============================================================================
%macro R4_S_NOP 1
    dd (0xBF800000 | ((%1) & 0xFFFF))
%endmacro

%macro R4_S_ENDPGM 0
    dd 0xBF810000
%endmacro

; Accept the original packed (load << 8) | ds immediate or two counts.
; VM_CNT[5:4] is in [15:14], LGKM_CNT in [13:8], EXP_CNT stays at 7.
%macro R4_S_WAIT_LOADCNT_DSCNT 1-2
%if %0 == 1
    %assign %%vm ((%1) >> 8)
    %assign %%lgkm ((%1) & 0xFF)
%else
    %assign %%vm (%1)
    %assign %%lgkm (%2)
%endif
%if %%vm < 0 || %%vm > 63
    %error "R4_S_WAIT: load count out of range (0..63)"
%endif
%if %%lgkm < 0 || %%lgkm > 63
    %error "R4_S_WAIT: DS count out of range (0..63)"
%endif
    dd (0xBF8C0070 | ((%%vm & 0x30) << 10) | (%%lgkm << 8) | (%%vm & 15))
%endmacro

%macro R4_S_WAIT_LOADCNT 1
    R4_S_WAIT_LOADCNT_DSCNT %1, 63
%endmacro

%macro R4_S_WAIT_STORECNT 1
%if (%1) < 0 || (%1) > 63
    %error "R4_S_WAIT_STORECNT: store count out of range (0..63)"
%endif
    dd (0xBB800000 | (S_NULL << 16) | (%1))
%endmacro

; LDS completes in order; any SMEM still in LGKM only strengthens this wait.
%macro R4_S_WAIT_DSCNT 1
    R4_S_WAIT_LOADCNT_DSCNT 63, %1
%endmacro

; SMEM can return out of order: drain LGKM even for a nonzero GFX12 KMCNT.
%macro R4_S_WAIT_KMCNT 1
%if (%1) < 0 || (%1) > 31
    %error "R4_S_WAIT_KMCNT: KM count out of range (0..31)"
%endif
    R4_S_WAIT_DSCNT 0
%endmacro

; LLVM AMDGPU.td: GFX10 has FeatureBackOffBarrier, so SIInsertWaitcnts
; needs no unconditional pre-barrier wait. Keep the callers' memory waits.
%macro R4_S_BARRIER 0
    dd 0xBF8A0000
%endmacro

; Relative branches to NASM labels: offset = (target - ($ + 4)) >> 2
%macro R4_S_BRANCH 1
    dd (0xBF820000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro

%macro R4_S_CBRANCH_SCC0 1
    dd (0xBF840000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro

%macro R4_S_CBRANCH_SCC1 1
    dd (0xBF850000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro

%macro R4_S_CBRANCH_VCCZ 1
    dd (0xBF860000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro

%macro R4_S_CBRANCH_VCCNZ 1
    dd (0xBF870000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro

%macro R4_S_CBRANCH_EXECZ 1
    dd (0xBF880000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro

%macro R4_S_CBRANCH_EXECNZ 1
    dd (0xBF890000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro

; ============================================================================
; SOP1 — Scalar 1-Operand (32-bit, prefix 0xBE800000)
;   [22:16]=sdst, [15:8]=op, [7:0]=ssrc0
; ============================================================================
%macro R4_S_MOV_B32 2               ; sdst, ssrc0
    dd (0xBE800300 | (((%1) & 0x7F) << 16) | ((%2) & 0xFF))
%endmacro

%macro R4_S_MOV_B32_LIT 2           ; sdst, imm32
    dd (0xBE8003FF | (((%1) & 0x7F) << 16))
    dd (%2)
%endmacro

%macro R4_S_AND_SAVEEXEC_B32 2      ; sdst, ssrc0
    dd (0xBE803C00 | (((%1) & 0x7F) << 16) | ((%2) & 0xFF))
%endmacro

; ============================================================================
; SOP2 — Scalar 2-Operand (32-bit, [31:30]=10, [29:23]=op, [22:16]=sdst, [15:8]=ssrc1, [7:0]=ssrc0)
; ============================================================================
%macro R4_S_ADD_CO_U32 3            ; sdst, ssrc0, ssrc1 (op=0x00)
    dd (0x80000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_SUB_CO_U32 3            ; sdst, ssrc0, ssrc1 (op=0x01)
    dd (0x80800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_ADD_CO_CI_U32 3         ; sdst, ssrc0, ssrc1 (op=0x04)
    dd (0x82000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_LSHL_B32 3              ; sdst, ssrc0, ssrc1 (op=0x1E)
    dd (0x8F000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_LSHR_B32 3              ; sdst, ssrc0, ssrc1 (op=0x20)
    dd (0x90000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_AND_B32 3               ; sdst, ssrc0, ssrc1 (op=0x0E)
    dd (0x87000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_OR_B32 3                ; sdst, ssrc0, ssrc1 (op=0x10)
    dd (0x88000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_XOR_B32 3               ; sdst, ssrc0, ssrc1 (op=0x12)
    dd (0x89000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_AND_NOT1_B32 3          ; sdst, ssrc0, ssrc1 (s_andn2_b32, op=0x14)
    dd (0x8A000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_MUL_I32 3               ; sdst, ssrc0, ssrc1 (op=0x26)
    dd (0x93000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; ============================================================================
; SOPC — Scalar Compare (32-bit, prefix 0xBF000000, [22:16]=op, [15:8]=ssrc1, [7:0]=ssrc0)
; ============================================================================
%macro R4_S_CMP_EQ_U32 2            ; ssrc0, ssrc1 (op=0x06)
    dd (0xBF060000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_S_CMP_GE_U32 2            ; ssrc0, ssrc1 (op=0x09)
    dd (0xBF090000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_S_CMP_LT_U32 2            ; ssrc0, ssrc1 (op=0x0A)
    dd (0xBF0A0000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

; ============================================================================
; SMEM — Scalar Memory Loads (64-bit, GFX10 encoding)
;   dw0: [31:26]=0x3D (0xF4), [25:18]=op, [12:6]=sdata, [5:0]=sbase/2
;   dw1: [31:25]=soffset (0x7D=S_NULL), [20:0]=ioffset (signed byte offset)
; ============================================================================
%macro _GFX1030_S_LOAD 4            ; op, sdata, sbase (even), ioffset
%if (%4) < -0x100000 || (%4) > 0xFFFFF
    %error "SMEM offset out of signed 21-bit range"
%endif
    dd (0xF4000000 | ((%1) << 18) | (((%2) & 0x7F) << 6) | (((%3) >> 1) & 0x3F))
    dd ((S_NULL << 25) | ((%4) & 0x1FFFFF))
%endmacro

%macro R4_S_LOAD_B32 3              ; sdata, sbase (even), ioffset
    _GFX1030_S_LOAD 0, %1, %2, %3
%endmacro

%macro R4_S_LOAD_B64 3              ; sdata, sbase (even), ioffset
    _GFX1030_S_LOAD 1, %1, %2, %3
%endmacro

%macro R4_S_LOAD_B96 3              ; sdata, sbase (even), ioffset
%if (%1) & 1
    %error "R4_S_LOAD_B96: destination must be even"
%endif
; Read both addresses before overwriting sbase (the smoke kernel uses d=b).
%if (%1) == (%2)
    R4_S_LOAD_B32 (%1)+2, %2, (%3)+8
    R4_S_LOAD_B64 %1, %2, %3
%else
    R4_S_LOAD_B64 %1, %2, %3
    R4_S_LOAD_B32 (%1)+2, %2, (%3)+8
%endif
%endmacro

%macro R4_S_LOAD_B128 3             ; sdata, sbase (even), ioffset
    _GFX1030_S_LOAD 2, %1, %2, %3
%endmacro

%macro R4_S_LOAD_B256 3             ; sdata, sbase (even), ioffset
    _GFX1030_S_LOAD 3, %1, %2, %3
%endmacro

; ============================================================================
; VOP1 — 32-bit Vector 1-Operand ([31:25]=0x3F (0x7E), [24:17]=vdst, [16:9]=op, [8:0]=src0)
; ============================================================================
%macro R4_V_MOV_B32_E32 2           ; vdst, src0 (9-bit)
    dd (0x7E000200 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_MOV_B32_LIT 2           ; vdst, imm32
    dd (0x7E0002FF | (((%1) & 0xFF) << 17))
    dd (%2)
%endmacro

%macro R4_V_READFIRSTLANE_B32 2     ; sdst (7-bit), vsrc0 (8-bit VGPR)
    dd (0x7E000500 | (((%1) & 0x7F) << 17) | ((%2) & 0xFF))
%endmacro

%macro R4_V_CVT_F32_I32_E32 2       ; vdst, src0 (op=0x05)
    dd (0x7E000A00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_F32_U32_E32 2       ; vdst, src0 (op=0x06)
    dd (0x7E000C00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_F32_F16_E32 2       ; vdst, src0 (op=0x0B)
    dd (0x7E001600 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_EXP_F32_E32 2           ; vdst, src0 (op=0x25, computes 2^x)
    dd (0x7E004A00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_LOG_F32_E32 2           ; vdst, src0 (op=0x27, computes log2(x))
    dd (0x7E004E00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_RCP_F32_E32 2           ; vdst, src0 (op=0x2A)
    dd (0x7E005400 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_RSQ_F32_E32 2           ; vdst, src0 (op=0x2E)
    dd (0x7E005C00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_SIN_F32_E32 2           ; vdst, src0 in TURNS = rad/(2*pi) (op=0x35)
    dd (0x7E006A00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_COS_F32_E32 2           ; vdst, src0 in TURNS = rad/(2*pi) (op=0x36)
    dd (0x7E006C00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

; ============================================================================
; VOP2 — 32-bit Vector 2-Operand ([31]=0, [30:25]=op, [24:17]=vdst, [16:9]=vsrc1, [8:0]=src0)
; ============================================================================
%macro R4_V_CNDMASK_B32_E32 3       ; vdst, src0 (false), vsrc1 (true), implicit vcc_lo (op=0x01)
    dd ((0x01 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_ADD_F32_E32 3           ; vdst, src0, vsrc1 (op=0x03)
    dd ((0x03 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_ADD_F32_LIT 3           ; vdst, imm32, vsrc1
    dd ((0x03 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | 0xFF)
    dd (%2)
%endmacro

%macro R4_V_SUB_F32_E32 3           ; vdst, src0, vsrc1 -> src0 - vsrc1 (op=0x04)
    dd ((0x04 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_SUBREV_F32_E32 3        ; vdst, src0, vsrc1 -> vsrc1 - src0 (op=0x05)
    dd ((0x05 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_MUL_F32_E32 3           ; vdst, src0, vsrc1 (op=0x08)
    dd ((0x08 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_MUL_F32_LIT 3           ; vdst, imm32, vsrc1
    dd ((0x08 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | 0xFF)
    dd (%2)
%endmacro

%macro R4_V_MIN_NUM_F32_E32 3       ; vdst, src0, vsrc1 (op=0x0F)
    dd ((0x0F << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_MAX_NUM_F32_E32 3       ; vdst, src0, vsrc1 (op=0x10)
    dd ((0x10 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_LSHLREV_B32_E32 3       ; vdst, src0 (shift), vsrc1 (op=0x1A)
    dd ((0x1A << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_LSHRREV_B32_E32 3       ; vdst, src0 (shift), vsrc1 (op=0x16)
    dd ((0x16 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_ASHRREV_I32_E32 3       ; vdst, src0 (shift), vsrc1 (op=0x18)
    dd ((0x18 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_AND_B32_E32 3           ; vdst, src0, vsrc1 (op=0x1B)
    dd ((0x1B << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_OR_B32_E32 3            ; vdst, src0, vsrc1 (op=0x1C)
    dd ((0x1C << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_XOR_B32_E32 3           ; vdst, src0, vsrc1 (op=0x1D)
    dd ((0x1D << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_ADD_NC_U32_E32 3        ; vdst, src0, vsrc1 (op=0x25)
    dd ((0x25 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_SUB_NC_U32_E32 3        ; vdst, src0, vsrc1 (op=0x26)
    dd ((0x26 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_FMAC_F32_E32 3          ; vdst += src0 * vsrc1 (op=0x2B)
    dd ((0x2B << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

; VOPD reads both halves before either writes. Issue Y first if it reads X.
%macro _GFX1030_VOPD 7              ; op, vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1
%if (%2) == (%5)
    %error "split VOPD: destinations overlap"
%elif (%6) == R_VSRC(%2) || (%7) == (%2)
    %if (%3) == R_VSRC(%5) || (%4) == (%5)
        %error "split VOPD: dependency cycle needs a temporary"
    %endif
    %1 %5, %6, %7
    %1 %2, %3, %4
%else
    %1 %2, %3, %4
    %1 %5, %6, %7
%endif
%endmacro

%macro R4_V_DUAL_FMAC_F32 6
    _GFX1030_VOPD R4_V_FMAC_F32_E32, %1, %2, %3, %4, %5, %6
%endmacro

%macro R4_V_DUAL_MUL_F32 6
    _GFX1030_VOPD R4_V_MUL_F32_E32, %1, %2, %3, %4, %5, %6
%endmacro

; ============================================================================
; VOPC — 32-bit Vector Compare -> vcc_lo ([31:25]=0x3E (0x7C), [24:17]=op, [16:9]=vsrc1, [8:0]=src0)
;   NOTE: src0 is 9-bit (SGPR/imm/VGPR), vsrc1 is 8-bit VGPR!
; ============================================================================
%macro R4_V_CMP_LT_F32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 < vsrc1)
    dd (0x7C020000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_GT_F32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 > vsrc1)
    dd (0x7C080000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_LT_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 < vsrc1)
    dd (0x7D820000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_EQ_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 == vsrc1)
    dd (0x7D840000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_LE_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 <= vsrc1)
    dd (0x7D860000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_GT_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 > vsrc1)
    dd (0x7D880000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_NE_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 != vsrc1)
    dd (0x7D8A0000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_GE_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 >= vsrc1)
    dd (0x7D8C0000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

; ============================================================================
; VOP3 — 64-bit Vector 3-Operand
;   dw0: [31:26]=0x35 (0xD4..0xD7), [25:16]=op, [7:0]=vdst
;   dw1: [26:18]=src2, [17:9]=src1, [8:0]=src0
; ============================================================================
%macro R4_V_MAD_U32_U24 4           ; vdst, src0, src1, src2 (op=0x143)
    dd (0xD5430000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_BFE_U32 4               ; vdst, src0, offset, width (op=0x148)
    dd (0xD5480000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_BFE_I32 4               ; vdst, src0, offset, width (op=0x149)
    dd (0xD5490000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_FMA_F32 4               ; vdst, src0, src1, src2 (op=0x14B)
    dd (0xD54B0000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_MUL_LO_U32 3            ; vdst, src0, src1 (op=0x169)
    dd (0xD5690000 | ((%1) & 0xFF))
    dd ((((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; ============================================================================
; DS — 64-bit Local Data Share (LDS) & Cross-Lane Permute
; ============================================================================
%macro R4_DS_STORE_B32 3            ; vaddr, vdata, offset16
    dd (0xD8340000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B32 3             ; vdst, vaddr, offset16
    dd (0xD8D80000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_BPERMUTE_B32 3         ; vdst, vaddr (lane*4), vdata
    dd 0xDACC0000
    dd ((((%1) & 0xFF) << 24) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; ============================================================================
; VOP3P DP4A & Packing (GFX10.3 has separate signed and unsigned opcodes)
; ============================================================================
%macro R4_V_DOT4_I32_I8 4           ; vdst, src0(i8x4), src1(i8x4), src2(i32)
    dd (0xCC164000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; GFX12 IU8 without neg_lo treats BOTH inputs as unsigned. No clamp.
%macro R4_V_DOT4_I32_IU8 4          ; vdst, src0(u8x4), src1(u8x4), src2(i32)
    dd (0xCC174000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_I32_F32_E32 2       ; vdst, src0
    dd (0x7E001100 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_RNDNE_F32_E32 2         ; vdst, src0
    dd (0x7E004700 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_PERM_B32 4              ; vdst, src0, src1, src2
    dd (0xD7440000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; ============================================================================
; DPP — Wave32 Cross-Lane Moves and Reductions (verified via llvm-mc gfx1030)
; ============================================================================
%macro R4_V_MOV_B32_DPP 3           ; vdst, vsrc0, dpp_ctrl16
    dd (0x7E0002FA | (((%1) & 0xFF) << 17))
    dd (0xFF000000 | (((%3) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_V_ADD_F32_DPP 4           ; vdst, vsrc0, vsrc1, dpp_ctrl16
    dd (0x060000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

; R4_WAVE32_SUM_F32 vdst, vtmp — reduces vdst across all 32 lanes into lane 0!
; Uses 4 single-cycle DPP ops (xor 1, 2, 4, 8) + 1 bpermute from lane 16 (1 wait!).
%macro R4_WAVE32_SUM_F32 2          ; vdst, vtmp
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x00B1         ; quad_perm:[1,0,3,2] (xor 1)
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x004E         ; quad_perm:[2,3,0,1] (xor 2)
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0164         ; row_xmask:4         (xor 4)
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0168         ; row_xmask:8         (xor 8)
    R4_V_MOV_B32_E32     %2, R_IMM(64)              ; lane 16 * 4 = 64
    R4_DS_BPERMUTE_B32   %2, %2, %1                 ; lane 0 reads lane 16
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     %1, R_VSRC(%1), %2
%endmacro

; ============================================================================
; FLAT / GLOBAL — 64-bit GFX10 global memory instructions
;   dw0: op_base | signed 12-bit offset
;   dw1: [31:24] vdst, [22:16] saddr (even SGPR pair, or S_NULL for 64-bit
;        vaddr), [15:8] vdata, [7:0] vaddr
; ============================================================================
%macro _GFX1030_GLOBAL 7            ; op_base, width, store, vdst/vdata, vaddr, saddr, offset
    %assign %%hi 0
%if (%7) < -2048 || (%7) > 2047
    %if (%6) == S_NULL
        %error "global offset out of range: 64-bit vaddr requires carry"
    %endif
    %if %3 && (%5) >= (%4) && (%5) < (%4) + (%2)
        %error "folded global store: vaddr overlaps vdata"
    %endif
    %assign %%hi ((%7) // 2048) * 2048
    R4_V_ADD_NC_U32_E32 %5, S_LIT32, %5
    dd %%hi
%endif
    dd ((%1) | (((%7) - %%hi) & 0xFFF))
%if %3
    dd ((((%6) & 0x7F) << 16) | (((%4) & 0xFF) << 8) | ((%5) & 0xFF))
%else
    dd ((((%4) & 0xFF) << 24) | (((%6) & 0x7F) << 16) | ((%5) & 0xFF))
%endif
; Do not race a returning load that replaces vaddr. Neither VALU touches SCC/VCC.
%if %%hi && ((%5) < (%4) || (%5) >= (%4) + (%2))
    dd (0xD5260000 | ((%5) & 0xFF))         ; v_sub_nc_u32_e64 vaddr, vaddr, hi
    dd ((S_LIT32 << 9) | R_VSRC(%5))
    dd %%hi
%endif
%endmacro

%macro R4_GLOBAL_LOAD_U8 4          ; vdst, vaddr, saddr, offset
    _GFX1030_GLOBAL 0xDC208000, 1, 0, %1, %2, %3, %4
%endmacro

%macro R4_GLOBAL_LOAD_I8 4          ; vdst, vaddr, saddr, offset
    _GFX1030_GLOBAL 0xDC248000, 1, 0, %1, %2, %3, %4
%endmacro

%macro R4_GLOBAL_LOAD_U16 4         ; vdst, vaddr, saddr, offset
    _GFX1030_GLOBAL 0xDC288000, 1, 0, %1, %2, %3, %4
%endmacro

%macro R4_GLOBAL_LOAD_B32 4         ; vdst, vaddr, saddr, offset
    _GFX1030_GLOBAL 0xDC308000, 1, 0, %1, %2, %3, %4
%endmacro

%macro R4_GLOBAL_LOAD_B64 4         ; vdst (2 regs), vaddr, saddr, offset
    _GFX1030_GLOBAL 0xDC348000, 2, 0, %1, %2, %3, %4
%endmacro

%macro R4_GLOBAL_LOAD_B128 4        ; vdst (4 regs), vaddr, saddr, offset
    _GFX1030_GLOBAL 0xDC388000, 4, 0, %1, %2, %3, %4
%endmacro

%macro R4_GLOBAL_STORE_B32 4        ; vaddr, vdata, saddr, offset
    _GFX1030_GLOBAL 0xDC708000, 1, 1, %2, %1, %3, %4
%endmacro

%macro R4_GLOBAL_STORE_B128 4       ; vaddr, vdata (4 regs), saddr, offset
    _GFX1030_GLOBAL 0xDC788000, 4, 1, %2, %1, %3, %4
%endmacro

; ============================================================================
; Shared Wave32 Router Helper: Broadcast Canonical Lane-0 Winner & Mask Slot
; ============================================================================
; Under exact selection-score ties across lanes, strict-GT XOR bpermute
; reductions leave different lanes holding different winning expert IDs and
; unbiased scores. Broadcast lane 0's canonical (win_id, win_score) across
; the Wave32 and mask only that single slot to neg_inf.
;
; Args: v_win_id, v_win_score, s_win_id, s_win_score, v_lane, v_slot_tmp,
;       v_sel_base, n_slots, v_neg_inf
; Effects:
;   - s_win_id    <- lane-0 v_win_id
;   - s_win_score <- lane-0 v_win_score
;   - v_win_id    <- s_win_id (uniform across all 32 lanes)
;   - v_win_score <- s_win_score (uniform across all 32 lanes)
;   - v[v_sel_base + j] <- v_neg_inf where (v_lane + 32 * j) == s_win_id
%macro R4_ROUTER_BROADCAST_MASK_WINNER 9
    R4_V_READFIRSTLANE_B32  %3, %1
    R4_V_READFIRSTLANE_B32  %4, %2
    R4_V_MOV_B32_E32        %1, %3
    R4_V_MOV_B32_E32        %2, %4
    R4_V_MOV_B32_E32        %6, R_VSRC(%5)
    %assign _rbmw_j 0
    %rep %8
    %if _rbmw_j > 0
    R4_V_ADD_NC_U32_E32     %6, R_IMM(32), %6
    %endif
    R4_V_CMP_EQ_U32_E32     %3, %6
    R4_V_CNDMASK_B32_E32    (%7 + _rbmw_j), R_VSRC(%7 + _rbmw_j), %9
    %assign _rbmw_j _rbmw_j + 1
    %endrep
%endmacro
