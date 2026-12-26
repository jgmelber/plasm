; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; toolchain/isa/rdna4_gfx12.inc - Pure NASM AMD RDNA4 (gfx1201) ISA
;
; Hand-assembled RDNA4 (GFX12 / Navi 48) instruction encoders & 64-byte HSA
; kernel_descriptor_t builder. Every encoding is verified against
; `/opt/rocm/llvm/bin/llvm-mc --triple=amdgcn-amd-amdhsa --mcpu=gfx1201`
; and `/opt/rocm/llvm/bin/llvm-objdump -d --mcpu=gfx1201` via amdgpu.py.
; ============================================================================

; --- Register operand encodings (GFX12 9-bit src / 8-bit vdst / 7-bit sdst) ---
; SGPRs: s0..s105 = 0..105; vcc_lo = 106, vcc_hi = 107, null = 124, m0 = 125, exec_lo = 126
; Inline integer constants: 0..64 = 128..192; -1..-16 = 193..208
; Inline float constants: 0.5=240, -0.5=241, 1.0=242, -1.0=243, 2.0=244, -2.0=245,
;                         4.0=246, -4.0=247, 1/(2*pi)=248
; Literal 32-bit constant: 255
; VGPRs (in 9-bit VOP3/VOP2/VOP1/VOPC src0): 256 + vN

%define S_VCC_LO        106
%define S_VCC_HI        107
%define S_TTMP9         117             ; GFX12 architected workgroup_id_x (tgid_x)
%define S_NULL          124
%define S_M0            125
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

; --- 64-byte HSA kernel_descriptor_t (gfx1201 / Wave32) ---
; RDNA4_KERNEL_DESC entry_off, kernarg_sz, lds_bytes, vgprs, sgprs, rsrc2_extra
;   entry_off   : byte offset from descriptor to code (256 required for alignment)
;   kernarg_sz  : bytes of kernel arguments
;   lds_bytes   : group_segment_fixed_size (LDS bytes)
;   vgprs       : VGPR count (granulated in blocks of 8 on gfx12 wave32 -> (vgprs-1)/8)
;   sgprs       : SGPR count (ignored on gfx12, always 0 in rsrc1)
;   rsrc2_extra : extra bits for COMPUTE_PGM_RSRC2 (TGID_X_EN = 0x80 -> s2 = tgid_x)
%macro RDNA4_KERNEL_DESC 6
    dd (%3)                                 ; +0x00: group_segment_fixed_size (LDS)
    dd 0                                    ; +0x04: private_segment_fixed_size
    dd (%2)                                 ; +0x08: kernarg_size
    dd 0                                    ; +0x0C: reserved
    dq (%1)                                 ; +0x10: kernel_code_entry_byte_offset
    times 20 db 0                           ; +0x18..+0x2B: reserved
    dd 0x00000010                           ; +0x2C: compute_pgm_rsrc3 (gfx12 default)
    dd (0xE00F0000 | (((%4) - 1) / 8))      ; +0x30: compute_pgm_rsrc1
    dd (0x00000004 | (%6))                  ; +0x34: compute_pgm_rsrc2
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
    dd 0xBFB00000
%endmacro

%macro R4_S_WAIT_LOADCNT 1
    dd (0xBFC00000 | ((%1) & 0xFFFF))
%endmacro

%macro R4_S_WAIT_STORECNT 1
    dd (0xBFC10000 | ((%1) & 0xFFFF))
%endmacro

%macro R4_S_WAIT_DSCNT 1
    dd (0xBFC60000 | ((%1) & 0xFFFF))
%endmacro

%macro R4_S_WAIT_KMCNT 1
    dd (0xBFC70000 | ((%1) & 0xFFFF))
%endmacro

%macro R4_S_WAIT_LOADCNT_DSCNT 1
    dd (0xBFC80000 | ((%1) & 0xFFFF))
%endmacro

; Workgroup barrier on GFX12: s_barrier_signal -1 (SOP1) + s_barrier_wait -1 (SOPP)
%macro R4_S_BARRIER 0
    dd 0xBE804EC1                           ; s_barrier_signal -1
    dd 0xBF94FFFF                           ; s_barrier_wait -1
%endmacro

; Relative branches to NASM labels: offset = (target - ($ + 4)) >> 2
%macro R4_S_BRANCH 1
    dd (0xBFA00000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro

%macro R4_S_CBRANCH_SCC0 1
    dd (0xBFA10000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro

%macro R4_S_CBRANCH_SCC1 1
    dd (0xBFA20000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro

%macro R4_S_CBRANCH_VCCZ 1
    dd (0xBFA30000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro

%macro R4_S_CBRANCH_VCCNZ 1
    dd (0xBFA40000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro

%macro R4_S_CBRANCH_EXECZ 1
    dd (0xBFA50000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro

%macro R4_S_CBRANCH_EXECNZ 1
    dd (0xBFA60000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro

; ============================================================================
; SOP1 — Scalar 1-Operand (32-bit, prefix 0xBE800000)
;   [22:16]=sdst, [15:8]=op, [7:0]=ssrc0
; ============================================================================
%macro R4_S_MOV_B32 2               ; sdst, ssrc0
    dd (0xBE800000 | (((%1) & 0x7F) << 16) | ((%2) & 0xFF))
%endmacro

%macro R4_S_MOV_B32_LIT 2           ; sdst, imm32
    dd (0xBE8000FF | (((%1) & 0x7F) << 16))
    dd (%2)
%endmacro

%macro R4_S_AND_SAVEEXEC_B32 2      ; sdst, ssrc0
    dd (0xBE802000 | (((%1) & 0x7F) << 16) | ((%2) & 0xFF))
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

%macro R4_S_LSHL_B32 3              ; sdst, ssrc0, ssrc1 (op=0x08)
    dd (0x84000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_LSHR_B32 3              ; sdst, ssrc0, ssrc1 (op=0x0A)
    dd (0x85000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_AND_B32 3               ; sdst, ssrc0, ssrc1 (op=0x16)
    dd (0x8B000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_OR_B32 3                ; sdst, ssrc0, ssrc1 (op=0x18)
    dd (0x8C000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_XOR_B32 3               ; sdst, ssrc0, ssrc1 (op=0x1A)
    dd (0x8D000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_AND_NOT1_B32 3          ; sdst, ssrc0, ssrc1 (op=0x22)
    dd (0x91000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_MUL_I32 3               ; sdst, ssrc0, ssrc1 (op=0x2C)
    dd (0x96000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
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
; SMEM — Scalar Memory Loads (64-bit, GFX12 encoding)
;   dw0: [31:26]=0x3D (0xF4), [20:13]=op, [12:6]=sdata, [5:0]=sbase/2
;   dw1: [31:25]=soffset (0x7C=S_NULL), [23:0]=ioffset (signed 24-bit)
; ============================================================================
%macro R4_S_LOAD_B32 3              ; sdata, sbase (even), ioffset
    dd (0xF4000000 | (((%1) & 0x7F) << 6) | (((%2) >> 1) & 0x3F))
    dd ((S_NULL << 25) | ((%3) & 0x00FFFFFF))
%endmacro

%macro R4_S_LOAD_B64 3              ; sdata, sbase (even), ioffset
    dd (0xF4002000 | (((%1) & 0x7F) << 6) | (((%2) >> 1) & 0x3F))
    dd ((S_NULL << 25) | ((%3) & 0x00FFFFFF))
%endmacro

%macro R4_S_LOAD_B96 3              ; sdata, sbase (even), ioffset
    dd (0xF400A000 | (((%1) & 0x7F) << 6) | (((%2) >> 1) & 0x3F))
    dd ((S_NULL << 25) | ((%3) & 0x00FFFFFF))
%endmacro

%macro R4_S_LOAD_B128 3             ; sdata, sbase (even), ioffset
    dd (0xF4004000 | (((%1) & 0x7F) << 6) | (((%2) >> 1) & 0x3F))
    dd ((S_NULL << 25) | ((%3) & 0x00FFFFFF))
%endmacro

%macro R4_S_LOAD_B256 3             ; sdata, sbase (even), ioffset
    dd (0xF4006000 | (((%1) & 0x7F) << 6) | (((%2) >> 1) & 0x3F))
    dd ((S_NULL << 25) | ((%3) & 0x00FFFFFF))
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

%macro R4_V_MIN_NUM_F32_E32 3       ; vdst, src0, vsrc1 (op=0x15)
    dd ((0x15 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_MAX_NUM_F32_E32 3       ; vdst, src0, vsrc1 (op=0x16)
    dd ((0x16 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_LSHLREV_B32_E32 3       ; vdst, src0 (shift), vsrc1 (op=0x18)
    dd ((0x18 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_LSHRREV_B32_E32 3       ; vdst, src0 (shift), vsrc1 (op=0x19)
    dd ((0x19 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_ASHRREV_I32_E32 3       ; vdst, src0 (shift), vsrc1 (op=0x1A)
    dd ((0x1A << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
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

; ============================================================================
; VOPC — 32-bit Vector Compare -> vcc_lo ([31:25]=0x3E (0x7C), [24:17]=op, [16:9]=vsrc1, [8:0]=src0)
;   NOTE: src0 is 9-bit (SGPR/imm/VGPR), vsrc1 is 8-bit VGPR!
; ============================================================================
%macro R4_V_CMP_LT_F32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 < vsrc1)
    dd (0x7C220000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_GT_F32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 > vsrc1)
    dd (0x7C280000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_LT_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 < vsrc1)
    dd (0x7C920000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_EQ_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 == vsrc1)
    dd (0x7C940000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_LE_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 <= vsrc1)
    dd (0x7C960000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_GT_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 > vsrc1)
    dd (0x7C980000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_NE_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 != vsrc1)
    dd (0x7C9A0000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_GE_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 >= vsrc1)
    dd (0x7C9C0000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

; ============================================================================
; VOP3 — 64-bit Vector 3-Operand
;   dw0: [31:26]=0x35 (0xD4..0xD7), [25:16]=op, [7:0]=vdst
;   dw1: [26:18]=src2, [17:9]=src1, [8:0]=src0
; ============================================================================
%macro R4_V_MAD_U32_U24 4           ; vdst, src0, src1, src2 (op=0x20B)
    dd (0xD60B0000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_BFE_U32 4               ; vdst, src0, offset, width (op=0x210)
    dd (0xD6100000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_BFE_I32 4               ; vdst, src0, offset, width (op=0x211)
    dd (0xD6110000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_FMA_F32 4               ; vdst, src0, src1, src2 (op=0x213)
    dd (0xD6130000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_MUL_LO_U32 3            ; vdst, src0, src1 (op=0x32C)
    dd (0xD72C0000 | ((%1) & 0xFF))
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
; VOP3P DP4A & Packing (GFX12 / RDNA4 — verified via llvm-mc --mcpu=gfx1201)
; ============================================================================
%macro R4_V_DOT4_I32_I8 4           ; vdst, src0(i8x4), src1(i8x4), src2(i32)
    dd (0xCC164000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_DOT4_I32_IU8 4          ; vdst, src0(i8x4), src1(u8x4), src2(i32)
    dd (0xCC164000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_I32_F32_E32 2       ; vdst, src0
    dd (0x7E001100 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_RNDNE_F32_E32 2         ; vdst, src0
    dd (0x7E004700 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_PERM_B32 4              ; vdst, src0, src1, src2
    dd (0xD6440000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; ============================================================================
; VOP2 DPP — Zero-LDS Wave32 Cross-Lane Reductions (verified via llvm-mc gfx1201)
; ============================================================================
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
; VFLAT / GLOBAL — 96-bit GFX12 Global Memory Instructions (3 dwords!)
;   dw0: op_base | (saddr & 0x7F)    (saddr=even SGPR pair, or S_NULL for 64-bit vaddr)
;   dw1: load -> vdst in [7:0]; store -> vdata in [30:23]
;   dw2: ((offset & 0xFFFFFF) << 8) | (vaddr & 0xFF)
; ============================================================================
%macro R4_GLOBAL_LOAD_U8 4          ; vdst, vaddr, saddr, offset
    dd (0xEE040000 | ((%3) & 0x7F))
    dd ((%1) & 0xFF)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_GLOBAL_LOAD_I8 4          ; vdst, vaddr, saddr, offset
    dd (0xEE044000 | ((%3) & 0x7F))
    dd ((%1) & 0xFF)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_GLOBAL_LOAD_U16 4         ; vdst, vaddr, saddr, offset
    dd (0xEE048000 | ((%3) & 0x7F))
    dd ((%1) & 0xFF)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_GLOBAL_LOAD_B32 4         ; vdst, vaddr, saddr, offset
    dd (0xEE050000 | ((%3) & 0x7F))
    dd ((%1) & 0xFF)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_GLOBAL_LOAD_B64 4         ; vdst (2 regs), vaddr, saddr, offset
    dd (0xEE054000 | ((%3) & 0x7F))
    dd ((%1) & 0xFF)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_GLOBAL_LOAD_B128 4        ; vdst (4 regs), vaddr, saddr, offset
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd ((%1) & 0xFF)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_GLOBAL_STORE_B32 4        ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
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

; ============================================================================
; Collectives — Wave32 polling and system-scope memory operations
; ============================================================================
%macro R4_COLL_S_SLEEP 1
    dd (0xBF830000 | ((%1) & 0xF))
%endmacro

%macro R4_COLL_S_GET_REALTIME 1
    dd (0xBE804D83 | (((%1) & 0x7F) << 16))
%endmacro

%macro R4_COLL_S_MUL_HI_U32_LIT 3
    dd (0x9680FF00 | (((%1) & 0x7F) << 16) | ((%2) & 0xFF))
    dd (%3)
%endmacro

%macro R4_COLL_S_SUB_CO_CI_U32 3
    dd (0x82800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_COLL_S_BITCMP1_B32 2
    dd (0xBF0D0000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_COLL_S_BITSET0_B32 2
    dd (0xBE801000 | (((%1) & 0x7F) << 16) | ((%2) & 0xFF))
%endmacro

%macro R4_COLL_S_CTZ_I32_B32 2
    dd (0xBE800800 | (((%1) & 0x7F) << 16) | ((%2) & 0xFF))
%endmacro

%define R4_COLL_SYS_BYPASS 0x003C0000

%macro R4_COLL_GLOBAL_LOAD_B32_SYS 4
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (R4_COLL_SYS_BYPASS | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_COLL_GLOBAL_LOAD_B64_SYS 4
    dd (0xEE054000 | ((%3) & 0x7F))
    dd (R4_COLL_SYS_BYPASS | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_COLL_GLOBAL_LOAD_B128_SYS 4
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (R4_COLL_SYS_BYPASS | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_COLL_GLOBAL_STORE_B32_SYS 4
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (R4_COLL_SYS_BYPASS | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_COLL_GLOBAL_STORE_B64 4-5 0
    dd (0xEE06C000 | ((%3) & 0x7F))
    dd ((%5) | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_COLL_GLOBAL_STORE_B128 4-5 0
    dd (0xEE074000 | ((%3) & 0x7F))
    dd ((%5) | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_COLL_GLOBAL_ATOMIC_CMPSWAP_B32_SYS 5
    dd (0xEE0D0000 | ((%4) & 0x7F))
    dd (0x001C0000 | (((%3) & 0xFF) << 23) | ((%1) & 0xFF))
    dd ((((%5) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_COLL_GLOBAL_INV_SYS 0
    dd 0xEE0AC07C, 0x000C0000, 0
%endmacro

%macro R4_COLL_GLOBAL_WB_SYS 0
    dd 0xEE0B007C, 0x000C0000, 0
%endmacro

%macro R4_COLL_GLOBAL_WBINV_SYS 0
    dd 0xEE13C07C, 0x000C0000, 0
%endmacro

; --- collectives: vector LDS spill and octet max ---
%macro R4_COLL_DS_STORE_B128 3      ; vaddr, vdata, offset16
    dd (0xDB7C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_COLL_V_MAX_NUM_F32_DPP 4  ; vdst, vsrc0, vsrc1, dpp_ctrl16
    dd (0x2C0000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro
