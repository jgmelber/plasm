; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/dsv41_flash/kernels/dsv41_w4a8_isa.inc
; Local gfx1250 W4A8 (MXFP8 x MXFP4) ISA Macros & Kernel Descriptor Helpers
;
; Self-contained under dsv41_flash/kernels/ (ZERO edits to toolchain/isa/).
; Every instruction encoding is verified byte-for-byte against:
;   /opt/rocm/llvm/bin/llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1250
;   /opt/rocm/llvm/bin/llvm-objdump -d --mcpu=gfx1250
; ============================================================================

%ifndef DSV41_W4A8_ISA_INC
%define DSV41_W4A8_ISA_INC

%include "gfx1250_strict.inc"

; ============================================================================
; 256-Byte AMDHSA Kernel Descriptor for gfx1250 (Wave32, 16-VGPR Granule)
;
; DSV41_GFX1250_KDESC kernarg_sz, lds_bytes, vgprs, code_start, code_end
;   - entry_off = 256 (aligned kernel entry immediately follows header)
;   - INST_PREF_SIZE = ceil((code_end - code_start) / 128) << 4 at +0x2C
;   - GRANULATED_WORKITEM_VGPR_COUNT = ((vgprs + 15) / 16) - 1 at +0x30[5:0]
;     (gfx1250 Wave32 allocates VGPRs in 16-VGPR granules!)
;   - GRANULATED_WAVEFRONT_SGPR_COUNT = 0 (ignored on gfx1250)
;   - COMPUTE_PGM_RSRC2 = 0x84 (USER_SGPR_COUNT=2, TGID_X_EN=1, USE_FLAT_SCRATCH=0)
;   - KERNEL_CODE_PROPERTIES = 0x0408 (KERNARG_SEGMENT_PTR=1, WAVEFRONT_SIZE32=1)
; ============================================================================
%macro DSV41_GFX1250_KDESC 5 ; kernarg_sz, lds_bytes, vgprs, code_start, code_end
    %if (%3) < 1 || (%3) > 256
        %error "DSV41_GFX1250_KDESC: vgprs must be in 1..256"
    %endif
    dd (%2)                                         ; +0x00: group_segment_fixed_size (LDS)
    dd 0                                            ; +0x04: private_segment_fixed_size (0 = no scratch)
    dd (%1)                                         ; +0x08: kernarg_size
    dd 0                                            ; +0x0C: reserved
    dq 256                                          ; +0x10: kernel_code_entry_byte_offset
    times 20 db 0                                   ; +0x18..+0x2B: reserved
    dd (((((%5) - (%4)) + 127) / 128) << 4)         ; +0x2C: compute_pgm_rsrc3 (INST_PREF_SIZE)
    dd (0xE00F0000 | ((((%3) + 15) / 16) - 1))      ; +0x30: compute_pgm_rsrc1 (16-VGPR granule)
    dd 0x00000084                                   ; +0x34: compute_pgm_rsrc2 (user_sgpr=2, tgid_x=1)
    dw 0x0408                                       ; +0x38: kernel_code_properties (kernarg+wave32)
    times 6 db 0                                    ; +0x3A..+0x3F: reserved
    times (256 - 64) db 0                           ; +0x40..+0xFF: pad descriptor to 256 bytes
%endmacro

; ============================================================================
; Native gfx1250 Mixed-Precision Scaled WMMA (v_wmma_scale_f32_16x16x128_f8f6f4)
;
; Matches cdx-dsv4-workspace/isa/mixed.inc and llvm-mc -mcpu=gfx1250:
;   - FP8 x FP8 (matrix_a_fmt=0 [FP8, 16 VGPRs], matrix_b_fmt=0 [FP8, 16 VGPRs]):
;       fmt_bits = 0x0000
;   - FP8 x FP4 (matrix_a_fmt=0 [FP8, 16 VGPRs], matrix_b_fmt=4 [FP4, 8 VGPRs]):
;       fmt_bits = 0x4000
;   - FP4 x FP8 (matrix_a_fmt=4 [FP4, 8 VGPRs], matrix_b_fmt=0 [FP8, 16 VGPRs]):
;       fmt_bits = 0x2000
;   - Both scales are 1 VGPR containing 4 UE8M0 bytes (scale_sel = 0).
;   - Accumulator D/C is 8 F32 VGPRs.
;   - Category-0 WMMA (latency 8): requires >= 4 VALU before dependent VALU
;     and >= 5 VALU before dependent WMMA (D0 -> A1/B1); 0 for D0 == C1 chain.
; ============================================================================
%macro G1250_MIXED_WMMA 7 ; vdst, vsrcA, vsrcB, vsrcC, vscaleA, vscaleB, fmt_bits
    %if (%1) < 0 || (%1) > 248 || (%4) < 0 || (%4) > 248 || (%5) < 0 || (%5) > 255 || (%6) < 0 || (%6) > 255
        %error "G1250_MIXED_WMMA: Invalid accumulator or scale VGPR"
    %endif
    %if (%2) < 0 || (%3) < 0 || ((%7) == 0x0000 && ((%2) > 240 || (%3) > 240)) || ((%7) == 0x4000 && ((%2) > 240 || (%3) > 248)) || ((%7) == 0x2000 && ((%2) > 248 || (%3) > 240))
        %error "G1250_MIXED_WMMA: Invalid A/B VGPR span"
    %endif
    dd 0xCC350000
    dd (0x02020100 | (((%6) & 0xFF) << 9) | ((%5) & 0xFF))
    dd (0xCC330000 | (%7) | ((%1) & 0xFF))
    dd (0x04020100 | (((%4) & 0xFF) << 18) | (((%3) & 0xFF) << 9) | ((%2) & 0xFF))
%endmacro

%macro G1250_WMMA_F8F8_16x16x128 6 ; vdst(8), vsrcA_fp8(16), vsrcB_fp8(16), vsrcC(8), vscaleA, vscaleB
    G1250_MIXED_WMMA %1, %2, %3, %4, %5, %6, 0x0000
%endmacro

%macro G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 6 ; vdst, vsrcA_fp8(16), vsrcB_fp4(8), vsrcC(8), vscaleA, vscaleB
    G1250_MIXED_WMMA %1, %2, %3, %4, %5, %6, 0x4000
%endmacro

%macro G1250_V_WMMA_SCALE_F32_16X16X128_FP4_FP8 6 ; vdst, vsrcA_fp4(8), vsrcB_fp8(16), vsrcC(8), vscaleA, vscaleB
    G1250_MIXED_WMMA %1, %2, %3, %4, %5, %6, 0x2000
%endmacro

; Category-0 (latency 8) spacing helpers for mixed f8f6f4 WMMA (gfx1250_strict.inc)
%macro G1250_WMMA_WAIT_VALU_MIXED 0
    G1250_WMMA_WAIT_VNOP 4
%endmacro

%macro G1250_WMMA_WAIT_WMMA_MIXED 0
    G1250_WMMA_WAIT_VNOP 5
%endmacro

; ============================================================================
; Additional Scalar & Memory Instructions Verified on gfx1250
; ============================================================================

; gfx1250 HSA kernel entry sequence (LLVM 24 `k_dsv41_index_h32.s` / `select.s`):
;   s_mov_b64 s[p:p+1], 0
;   v_nop
;   global_prefetch_b8 v0, s[p:p+1] scope:SCOPE_SE
; Verified via llvm-mc -mcpu=gfx1250 -show-encoding.
%macro G1250_S_MOV_B64_ZERO 1 ; sdst (even)
    dd (0xBE800180 | (((%1) & 0x7F) << 16))
%endmacro

%macro G1250_GLOBAL_PREFETCH_B8_SE 2 ; vaddr, saddr (even)
    dd (0xEE174000 | ((%2) & 0x7F))
    dd 0x00040000
    dd ((%1) & 0xFF)
%endmacro

%macro G1250_ENTRY_PREFETCH_SE 1 ; scratch_even_sgpr_pair (untouched by kernel)
    G1250_S_MOV_B64_ZERO       %1
    R4_V_NOP
    G1250_GLOBAL_PREFETCH_B8_SE 0, %1
%endmacro

; s_wait_xcnt N (32-bit SOPP: waits until <= N VMEM instructions still have
; unread vaddr/saddr/vdata/EXEC operands; gfx1250 `wait-xcnt` WAR barrier)
; Verified via llvm-mc -mcpu=gfx1250: s_wait_xcnt 0x0 -> 0xBFC50000
%macro G1250_S_WAIT_XCNT 1 ; cnt
    dd (0xBFC50000 | ((%1) & 0xFFFF))
%endmacro

; s_sendmsg sendmsg(MSG_DEALLOC_VGPRS) (32-bit SOPP: 0xBFB60003)
%macro G1250_S_SENDMSG_DEALLOC_VGPRS 0
    dd 0xBFB60003
%endmacro

; gfx1250 split workgroup barrier signal / wait (verified via llvm-mc -mcpu=gfx1250):
;   s_barrier_signal -1 -> 0xBE804EC1 (SOP1 op=0x4E, ssrc0=R_NEG(1)=0xC1)
;   s_barrier_wait   -1 -> 0xBF94FFFF (SOPP op=0x14, simm16=0xFFFF)
%macro G1250_S_BARRIER_SIGNAL 1 ; imm (-1 for WG barrier)
    %if (%1) < 0
        dd (0xBE804E00 | ((192 - (%1)) & 0xFF))
    %else
        dd (0xBE804E00 | ((128 + (%1)) & 0xFF))
    %endif
%endmacro

%macro G1250_S_BARRIER_WAIT 1 ; simm16 (-1 for WG barrier)
    dd (0xBF940000 | ((%1) & 0xFFFF))
%endmacro

; 128-bit LDS store / load aliases (verified via llvm-mc -mcpu=gfx1250)
%macro DS_STORE_B128 3 ; vaddr, vdata[0:3], offset16
    R4_DS_STORE_B128 %1, %2, %3
%endmacro

%macro DS_LOAD_B128 3 ; vdst[0:3], vaddr, offset16
    R4_DS_LOAD_B128 %1, %2, %3
%endmacro

; s_cmp_eq_u64 s[a:a+1], 0 (32-bit SOPC: op=0x10, ssrc1=R_IMM(0)=0x80)
%macro G1250_S_CMP_EQ_U64_ZERO 1 ; sbase (even)
    dd (0xBF108000 | ((%1) & 0x7F))
%endmacro

; s_load_b32 sdata, sbase(even), ioffset scope:SCOPE_DEV (device-coherent L2 read)
%macro G1250_S_LOAD_B32_DEV 3 ; sdata, sbase (even), ioffset
    dd (0xF4400000 | (((%1) & 0x7F) << 6) | (((%2) >> 1) & 0x3F))
    dd ((S_NULL << 25) | ((%3) & 0x00FFFFFF))
%endmacro

; s_mul_hi_u32 sdst, ssrc0, ssrc1 (SOP2 op=0x2D -> 0x96800000)
%macro G1250_S_MUL_HI_U32 3 ; sdst, ssrc0, ssrc1
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; s_cselect_b32 sdst, ssrc0, ssrc1 (SOP2 op=0x30 -> 0x98000000; scc ? ssrc0 : ssrc1)
; Verified via llvm-mc -mcpu=gfx1250: s_cselect_b32 s48, 1.0, 0 -> 0x983080F2
%macro G1250_S_CSELECT_B32 3 ; sdst, ssrc0, ssrc1
    dd (0x98000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; s_load_b512 sdata[0:15], sbase(even), ioffset
%macro G1250_S_LOAD_B512 3 ; sdata, sbase, ioffset
    dd (0xF4008000 | (((%1) & 0x7F) << 6) | (((%2) >> 1) & 0x3F))
    dd ((S_NULL << 25) | ((%3) & 0x00FFFFFF))
%endmacro

; Non-temporal global loads (th:TH_LOAD_NT -> bit 20 = 0x00100000 in dw1; 0 when DSV41_MOE_CACHED=1)
%ifndef DSV41_MOE_CACHED
%define DSV41_MOE_CACHED 0
%endif
%if DSV41_MOE_CACHED != 0
%define G1250_TH_WT_BITS 0x00000000
%else
%define G1250_TH_WT_BITS 0x00100000
%endif

%macro G1250_GLOBAL_LOAD_U16_NT 4 ; vdst, vaddr, saddr, offset
    dd (0xEE048000 | ((%3) & 0x7F))
    dd (G1250_TH_WT_BITS | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B32_NT 4 ; vdst, vaddr, saddr, offset
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (G1250_TH_WT_BITS | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B128_NT 4 ; vdst(4 regs), vaddr, saddr, offset
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (G1250_TH_WT_BITS | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

; Global stores (b8, b16, b64, b128) & atomic f32 add
%macro G1250_GLOBAL_STORE_B8 4 ; vaddr, vdata, saddr, offset
    dd (0xEE060000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B16 4 ; vaddr, vdata, saddr, offset
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B64 4 ; vaddr, vdata(2 regs), saddr, offset
    dd (0xEE06C000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128 4 ; vaddr, vdata(4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_ATOMIC_ADD_F32 4 ; vaddr, vdata, saddr, offset
    dd (0xEE158000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; Device-coherent atomic F32 add (scope:SCOPE_DEV -> bit 19 = 0x00080000 in dw1)
%macro G1250_GLOBAL_ATOMIC_ADD_F32_DEV 4 ; vaddr, vdata, saddr, offset
    dd (0xEE158000 | ((%3) & 0x7F))
    dd (0x00080000 | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; Device-coherent returning atomic U32 add (th:TH_ATOMIC_RETURN scope:SCOPE_DEV)
; Verified via llvm-mc -mcpu=gfx1250:
;   global_atomic_add_u32 vdst, vaddr, vdata, saddr [offset:off] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
%macro G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 5 ; vdst, vaddr, vdata, saddr, offset
    dd (0xEE0D4000 | ((%4) & 0x7F))
    dd (0x00180000 | (((%3) & 0xFF) << 23) | ((%1) & 0xFF))
    dd ((((%5) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

; Device-coherent global cache writeback / invalidate (gfx1250 release / acquire)
; Verified via llvm-mc -mcpu=gfx1250:
;   global_wb  scope:SCOPE_DEV -> 0xEE0B007C, 0x00080000, 0x00000000
;   global_inv scope:SCOPE_DEV -> 0xEE0AC07C, 0x00080000, 0x00000000
%macro G1250_GLOBAL_WB_DEV 0
    dd 0xEE0B007C
    dd 0x00080000
    dd 0x00000000
%endmacro

%macro G1250_GLOBAL_INV_DEV 0
    dd 0xEE0AC07C
    dd 0x00080000
    dd 0x00000000
%endmacro

; Device-scope & system-scope 32-bit global stores (counter reset / Lamport push / sticky err)
; Verified via llvm-mc -mcpu=gfx1250:
;   global_store_b32 vaddr, vdata, saddr [offset:off] scope:SCOPE_DEV -> dw1[19:18] = 0b10 (0x00080000)
;   global_store_b32 vaddr, vdata, saddr [offset:off] scope:SCOPE_SYS -> dw1[19:18] = 0b11 (0x000C0000)
%macro G1250_GLOBAL_STORE_B32_DEV 4 ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (0x00080000 | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B32_SYS 4 ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (0x000C0000 | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; ============================================================================
; Native gfx1250 FP8 Conversion & Wave32 DPP Max Reduction
; ============================================================================

; v_cvt_pk_fp8_f32 vdst, vsrc0, vsrc1 (lo16 = {fp8(vsrc0), fp8(vsrc1)})
%macro G1250_V_CVT_PK_FP8_F32_LO 3 ; vdst, vsrc0, vsrc1
    dd (0xD7690000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; v_cvt_pk_fp8_f32 vdst, vsrc0, vsrc1 op_sel:[0,0,1] (hi16 = {fp8(vsrc0), fp8(vsrc1)})
%macro G1250_V_CVT_PK_FP8_F32_HI 3 ; vdst, vsrc0, vsrc1
    dd (0xD7694000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; v_max_num_f32_dpp vdst, vsrc0, vsrc1 dpp_ctrl16 row_mask:0xf bank_mask:0xf
%macro G1250_V_MAX_NUM_F32_DPP 4 ; vdst, vsrc0, vsrc1, dpp_ctrl16
    dd (0x2C0000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

; Wave32 all-reduce max of F32 in vdst; broadcasts final max to ALL 32 lanes!
; v_tid holds lane id 0..31; vtmp is scratch VGPR.
%macro G1250_WAVE32_MAX_F32 3 ; vdst, vtmp, v_tid
    G1250_V_MAX_NUM_F32_DPP %1, %1, %1, 0x00B1      ; quad_perm:[1,0,3,2] (xor 1)
    G1250_V_MAX_NUM_F32_DPP %1, %1, %1, 0x004E      ; quad_perm:[2,3,0,1] (xor 2)
    G1250_V_MAX_NUM_F32_DPP %1, %1, %1, 0x0164      ; row_xmask:4         (xor 4)
    G1250_V_MAX_NUM_F32_DPP %1, %1, %1, 0x0168      ; row_xmask:8         (xor 8)
    R4_V_XOR_B32_E32        %2, R_IMM(16), %3       ; partner = lane ^ 16
    R4_V_LSHLREV_B32_E32    %2, R_IMM(2), %2        ; byte addr = partner * 4
    R4_DS_BPERMUTE_B32      %2, %2, %1              ; exchange halves 0..15 <-> 16..31
    R4_S_WAIT_DSCNT         0
    R4_V_MAX_NUM_F32_E32    %1, R_VSRC(%1), %2      ; all 32 lanes hold exact wave max
%endmacro

; ============================================================================
; DeepSeek-V4.1-Flash Exact Clamped SwiGLU + Route Weight + BF16 RNE Helper
;
; Computes:
;   g = min(v_gate, +10.0f)
;   u = max(min(v_up, +10.0f), -10.0f)
;   y = bf16_rne((g * rcp(1.0f + exp2(g * (-log2(e))))) * u * v_weight)
; Result written back into v_gate (as F32 with lower 16 bits zeroed = exact BF16).
;
; Args: v_gate, v_up, v_w, v_tmp, s_lim_pos(+10.0), s_lim_neg(-10.0),
;       s_nlog2e(0xBFB8AA3B), s_bf16_rnd(0x7FFF), s_bf16_mask(0xFFFF0000)
; ============================================================================
%macro DSV41_CLAMPED_SWIGLU_WEIGHT_BF16 9
    R4_V_MIN_NUM_F32_E32    %1, %5, %1              ; g = min(gate, +10.0f)
    R4_V_MIN_NUM_F32_E32    %2, %5, %2              ; u = min(up, +10.0f)
    R4_V_MAX_NUM_F32_E32    %2, %6, %2              ; u = max(u, -10.0f)
    R4_V_MUL_F32_E32        %4, %7, %1              ; tmp = g * (-log2(e))
    R4_V_EXP_F32_E32        %4, R_VSRC(%4)          ; tmp = exp(-g)
    R4_V_ADD_F32_E32        %4, R_F1, %4            ; tmp = 1.0 + exp(-g)
    R4_V_RCP_F32_E32        %4, R_VSRC(%4)          ; tmp = sigmoid(g)
    R4_V_MUL_F32_E32        %1, R_VSRC(%1), %4      ; g = g * sigmoid(g) = silu(g)
    R4_V_MUL_F32_E32        %1, R_VSRC(%1), %2      ; g = silu(g) * u
    R4_V_MUL_F32_E32        %1, R_VSRC(%1), %3      ; g = silu(g) * u * route_weight
    ; Exact IEEE-754 Round-to-Nearest-Even BF16 boundary:
    ;   out = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    R4_V_LSHRREV_B32_E32    %4, R_IMM(16), %1
    R4_V_AND_B32_E32        %4, R_IMM(1), %4
    R4_V_ADD_NC_U32_E32     %1, %8, %1
    R4_V_ADD_NC_U32_E32     %1, R_VSRC(%4), %1
    R4_V_AND_B32_E32        %1, %9, %1
%endmacro

; ============================================================================
; DeepSeek-V4.1-Flash Exact UE8M0 Power-of-2 MXFP8 Scale Helper (g=32, max=448)
;
; Matches E1 golden_math.py (mode='window'):
;   v = max(amax, 1e-4f) * (1.0f / 448.0f)
;   code = clamp(ceil(log2(v)) + 127, 1, 254)
;        = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0 ? 1 : 0)
;   inv_scale = (254 - code) << 23   (exact 2^(127 - code) in IEEE-754 F32)
;
; Args: v_amax, v_code, v_inv_scale, v_tmp, s_floor(1e-4f), s_inv448(1/448f),
;       s_mant_mask(0x7FFFFF), s_254(254)
; ============================================================================
%macro DSV41_MXFP8_QUANT_SCALE 8
    R4_V_MAX_NUM_F32_E32    %4, %5, %1              ; tmp = max(amax, 1e-4f)
    R4_V_MUL_F32_E32        %4, %6, %4              ; tmp = max(amax, 1e-4f) * (1/448.0f)
    R4_V_LSHRREV_B32_E32    %2, R_IMM(23), %4       ; code = (bits >> 23)
    R4_V_AND_B32_E32        %4, %7, %4              ; tmp = bits & 0x7FFFFF (mantissa)
    R4_V_CMP_NE_U32_E32     R_IMM(0), %4            ; vcc = (mantissa != 0)
    R4_V_ADD_NC_U32_E32     %4, R_IMM(1), %2        ; tmp = code + 1
    R4_V_CNDMASK_B32_E32    %2, R_VSRC(%2), %4      ; code = (mantissa != 0) ? code+1 : code
    ; Clamp code to [1, 254]
    R4_V_MOV_B32_E32        %4, R_IMM(1)
    R4_V_CMP_LT_U32_E32     R_IMM(1), %2            ; vcc = (1 < code)
    R4_V_CNDMASK_B32_E32    %2, R_VSRC(%4), %2      ; code = max(code, 1)
    R4_V_MOV_B32_E32        %4, %8                  ; 254
    R4_V_CMP_LT_U32_E32     %8, %2                  ; vcc = (254 < code)
    R4_V_CNDMASK_B32_E32    %2, R_VSRC(%2), %4      ; code = min(code, 254)
    ; inv_scale = (254 - code) << 23  (exact F32 2^(127 - code))
    R4_V_SUB_NC_U32_E32     %3, %8, %2
    R4_V_LSHLREV_B32_E32    %3, R_IMM(23), %3
%endmacro

%endif ; DSV41_W4A8_ISA_INC
