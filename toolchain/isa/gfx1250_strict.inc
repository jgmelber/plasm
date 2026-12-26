; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; toolchain/isa/gfx1250_strict.inc - Pure NASM gfx1250-strict ISA
;
; Layered on top of rdna4_gfx12.inc (scalar, vector, waitcnt, DS, and VFLAT
; encodings are binary-compatible on gfx1250-strict; verified against ROCm 10.2
; `/opt/rocm/llvm/bin/llvm-mc --triple=amdgcn-amd-amdhsa --mcpu=gfx1250-strict`).
;
; Adds native gfx1250 matrix & quantization encodings:
; - v_wmma_scale_f32_16x16x128_f8f6f4 (128-bit, MXFP4 e8m0 & NVFP4 e4m3)
; - v_wmma_f32_16x16x32_bf16 (64-bit, BF16 attention / dense / LM head)
; - v_wmma_f32_16x16x64_fp8_fp8 (64-bit, FP8 attention / KV)
; ============================================================================

%ifndef GFX1250_STRICT
%define GFX1250_STRICT 0
%endif

%include "rdna4_gfx12.inc"

; gfx1250 override of rdna4_gfx12.inc R4_WAVE32_SUM_F32: the bpermute address VGPR is written by the
; VALU right before it, which gfx1250 does not interlock (G1250_S_WAIT_ALU va_vdst(0) before the DS op).
%unmacro R4_WAVE32_SUM_F32 2
%macro R4_WAVE32_SUM_F32 2          ; vdst, vtmp
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x00B1         ; quad_perm:[1,0,3,2] (xor 1)
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x004E         ; quad_perm:[2,3,0,1] (xor 2)
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0164         ; row_xmask:4         (xor 4)
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0168         ; row_xmask:8         (xor 8)
    R4_V_MOV_B32_E32     %2, R_IMM(64)              ; lane 16 * 4 = 64
    G1250_S_WAIT_ALU     0x0f9f                     ; va_vdst(0): %1 and %2 are VALU results
    R4_DS_BPERMUTE_B32   %2, %2, %1                 ; lane 0 reads lane 16
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     %1, R_VSRC(%1), %2
%endmacro

; --- 64-byte HSA kernel_descriptor_t (gfx1250-strict / Wave32) ---
; Same layout as RDNA4_KERNEL_DESC (entry_off=256, Wave32, 320 KiB max LDS), except
; COMPUTE_PGM_RSRC1[5:0]: gfx1250 allocates VGPRs in blocks of 16 (llvm-mc
; --mcpu=gfx1250 encodes 96 -> 5, 256 -> 15, 1024 -> 63), not gfx12's 8. Encoding
; (vgprs-1)/8 here reserved twice the VGPRs: half the occupancy, and 1024-thread
; workgroups that could never be scheduled.
%macro GFX1250_KERNEL_DESC 6
    dd (%3)                                 ; +0x00: group_segment_fixed_size (LDS)
    dd 0                                    ; +0x04: private_segment_fixed_size
    dd (%2)                                 ; +0x08: kernarg_size
    dd 0                                    ; +0x0C: reserved
    dq (%1)                                 ; +0x10: kernel_code_entry_byte_offset
    times 20 db 0                           ; +0x18..+0x2B: reserved
    dd 0x00000010                           ; +0x2C: compute_pgm_rsrc3
    dd (0xE00F0000 | (((%4) - 1) / 16))     ; +0x30: compute_pgm_rsrc1 (VGPR granule 16)
    dd (0x00000004 | (%6))                  ; +0x34: compute_pgm_rsrc2
    dw 0x0408                               ; +0x38: kernel_code_properties (kernarg+wave32)
    times 6 db 0                            ; +0x3A..+0x3F: reserved
%endmacro

; ============================================================================
; Native GFX1250-STRICT Matrix Instructions (Wave32)
; Verified via ROCm 10.2 llvm-mc --mcpu=gfx1250-strict --show-encoding
; ============================================================================

; v_wmma_f32_16x16x32_bf16 vdst[0:7], src0(A)[0:7], src1(B)[0:7], src2(C)[0:7]
; Verified: v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[16:23], v[0:7]
; Encoding: [0x00,0x00,0x62,0xcc, 0x08,0x21,0x02,0x1c]
; dw0 = 0xCC620000 | (vdst & 0xFF)
; dw1 = 0x1C000000 | ((src2 & 0x1FF) << 18) | ((src1 & 0x1FF) << 9) | (src0 & 0x1FF)
%macro G1250_V_WMMA_F32_16X16X32_BF16 4 ; vdst, vsrcA, vsrcB, vsrcC
    dd (0xCC620000 | ((%1) & 0xFF))
    dd (0x1C000000 | (((256 + (%4)) & 0x1FF) << 18) | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; v_wmma_f32_16x16x64_fp8_fp8 vdst[0:7], src0(A)[0:7], src1(B)[0:7], src2(C)[0:7]
; Verified: v_wmma_f32_16x16x64_fp8_fp8 v[0:7], v[8:15], v[16:23], v[0:7]
; Encoding: [0x00,0x00,0x6a,0xcc, 0x08,0x21,0x02,0x1c]
%macro G1250_V_WMMA_F32_16X16X64_FP8 4  ; vdst, vsrcA, vsrcB, vsrcC
    dd (0xCC6A0000 | ((%1) & 0xFF))
    dd (0x1C000000 | (((256 + (%4)) & 0x1FF) << 18) | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; v_wmma_scale_f32_16x16x128_f8f6f4 (FP4 x FP4, E8M0 MXFP4 / E4M3 NVFP4)
; Verified: v_wmma_scale_f32_16x16x128_f8f6f4 v[0:7], v[8:15], v[16:23], v[0:7], v24, v25
; matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_fmt:MATRIX_FMT_FP4
; Encoding: [0x00,0x00,0x35,0xcc, 0x18,0x33,0x02,0x02,
; 0x00,0x60,0x33,0xcc, 0x08,0x21,0x02,0x04]
; Prefix (VOP3PX2 scale word):
; dw0 = 0xCC350000 | (scale_flags & 0xFFFF)
; dw1 = 0x02000000 | (((256 + vscaleB) & 0x1FF) << 9) | ((256 + vscaleA) & 0x1FF)
; Payload (WMMA word, matrix_a_fmt=FP4=4, matrix_b_fmt=FP4=4 -> 0x6000 in dw2):
; dw2 = 0xCC336000 | (vdst & 0xFF)
; dw3 = 0x04000000 | (((256 + vsrcC) & 0x1FF) << 18) | (((256 + vsrcB) & 0x1FF) << 9) | ((256 + vsrcA) & 0x1FF)
%macro G1250_V_WMMA_SCALE_F32_16X16X128_FP4 6 ; vdst, vsrcA, vsrcB, vsrcC, vscaleA, vscaleB
    dd 0xCC350000
    dd (0x02020000 | (((256 + (%6)) & 0x1FF) << 9) | ((256 + (%5)) & 0x1FF))
    dd (0xCC336000 | ((%1) & 0xFF))
    dd (0x04000000 | (((256 + (%4)) & 0x1FF) << 18) | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; ============================================================================
; GFX1250 WMMA Co-Execution Hazard Spacing Macros
;
; Source: llvm/lib/Target/AMDGPU/GCNHazardRecognizer.cpp (commit 110ee549001e,
; L1208-1238 & L2734-2953), verified with ROCm 10.3 clang (ROCm/llvm-project
; commit 2792f8ceeb5aa6e188c1ce2b735923b2406a8e59).
;
; ONLY VALU instructions (v_*, including v_nop = 0x7E000000) count as wait
; states. SALU, s_nop, SMEM, VMEM, DS, TDM, and barriers count as 0.
;   - Category 0 (latency 8): bf16, f16, 16x16x128 fp8/bf8, mixed f8f6f4
;       WMMA -> dependent VALU (RAW D0, or WAR/WAW A0/B0/C0/D0): 4
;       WMMA -> dependent WMMA (D0 -> A1/B1):                     5
;   - Category 6 (latency 4): 16x16x64 fp8/bf8, FP4xFP4 scale f8f6f4
;       WMMA -> dependent VALU:                                   1
;       WMMA -> dependent WMMA (D0 -> A1/B1):                     2
;   - Same-accumulator chain (WMMA D0 -> C1 with D0 == C1):       0
; ============================================================================
%ifndef G1250_WMMA_WAIT_VNOP_DEFINED
%define G1250_WMMA_WAIT_VNOP_DEFINED 1
%macro R4_V_NOP 0
    dd 0x7E000000
%endmacro
%macro G1250_WMMA_WAIT_VNOP 1 ; count
    times (%1) dd 0x7E000000
%endmacro
%macro G1250_WMMA_WAIT_VALU_BF16 0
    G1250_WMMA_WAIT_VNOP 4
%endmacro
%macro G1250_WMMA_WAIT_WMMA_BF16 0
    G1250_WMMA_WAIT_VNOP 5
%endmacro
%macro G1250_WMMA_WAIT_VALU_FP4 0
    G1250_WMMA_WAIT_VNOP 1
%endmacro
%macro G1250_WMMA_WAIT_WMMA_FP4 0
    G1250_WMMA_WAIT_VNOP 2
%endmacro
%macro G1250_WMMA_WAIT_VALU_FP8_64 0
    G1250_WMMA_WAIT_VNOP 1
%endmacro
%macro G1250_WMMA_WAIT_WMMA_FP8_64 0
    G1250_WMMA_WAIT_VNOP 2
%endmacro
%endif

; ============================================================================
; Native GFX1250 TDM (Tensor Data Mover) Async Global->LDS DMA & Wide DS Ops
; Verified via ROCm llvm-mc --triple=amdgcn-amd-amdhsa --mcpu=gfx1250 --show-encoding
; and opus_gemm_gfx1250_4wave_*.co disassembly on gfx1250.
; ============================================================================

; TDM modifier flags for dw1[23:16] (can be OR'd):
%define TDM_FLAG_DEFAULT    0x00            ; CU scope, default cache policy
%define TDM_FLAG_SCOPE_DEV  0x08            ; scope:SCOPE_DEV
%define TDM_FLAG_TH_NT      0x10            ; th:TH_LOAD_NT (non-temporal / streaming)
%define TDM_FLAG_TH_HT      0x20            ; th:TH_LOAD_HT (high-temporal)

; TDM Group1 dword0 data_size[17:16] = log2(elem_bytes):
%define TDM_DSIZE_B8        0               ; 1-byte element (u8 / packed 2x FP4)
%define TDM_DSIZE_B16       1               ; 2-byte element (bf16 / f16)
%define TDM_DSIZE_B32       2               ; 4-byte element (u32 / f32)
%define TDM_DSIZE_B64       3               ; 8-byte element (u64)

; 2D TDM Descriptor SGPR layout (D0 = 4 SGPRs, D1 = 8 SGPRs):
; D0[0] = 0x00000001 (count=1 valid tensor)
; D0[1] = lds_byte_addr (32-bit LDS byte offset)
; D0[2] = global_addr_lo (bits [31:0])
; D0[3] = 0x80000000 | (global_addr_hi & 0x01FFFFFF) (type=2 image | bits [56:32])
; D1[0] = wg_mask[15:0] | (data_size[1:0] << 16) | pad_fields
; D1[1] = (tensor_dim0 & 0xFFFF) << 16
; D1[2] = ((tensor_dim0 >> 16) & 0xFFFF) | ((tensor_dim1 & 0xFFFF) << 16)
; D1[3] = ((tensor_dim1 >> 16) & 0xFFFF) | ((tile_dim0 & 0xFFFF) << 16)
; D1[4] = (tile_dim1 & 0xFFFF) | ((tile_dim2 & 0xFFFF) << 16)
; D1[5] = tensor_dim0_stride_lo (row stride in elements, [31:0])
; D1[6] = ((tensor_dim0_stride >> 32) & 0xFFFF) | ((tensor_dim1_stride & 0xFFFF) << 16)
; D1[7] = (tensor_dim1_stride >> 16)

; tensor_load_to_lds s[d0:d0+3], s[d1:d1+7] [flags]
; Verified: tensor_load_to_lds s[0:3], s[16:23] -> [0x01,0x00,0x71,0xd0, 0x00,0x00,0x00,0x7c, 0x00,0x10,0x7c,0x7c]
; Verified: ... scope:SCOPE_DEV -> dw1 = 0x7C080000
%macro G1250_TENSOR_LOAD_TO_LDS 2-3 TDM_FLAG_DEFAULT ; d0_sgpr, d1_sgpr [, flags]
    dd 0xD0710001
    dd (0x7C000000 | (((%3) & 0xFF) << 16))
    dd (0x7C7C0000 | (((%2) & 0x7F) << 8) | ((%1) & 0x7F))
%endmacro

; tensor_load_to_lds s[d0:d0+3], s[d1:d1+7], s[d2:d2+3], s[d3:d3+3] [flags]
; Verified: tensor_load_to_lds s[0:3], s[16:23], s[32:35], s[36:39] -> dw2 = 0x24201000
%macro G1250_TENSOR_LOAD_TO_LDS_D4 4-5 TDM_FLAG_DEFAULT ; d0, d1, d2, d3 [, flags]
    dd 0xD0710001
    dd (0x7C000000 | (((%5) & 0xFF) << 16))
    dd ((((%4) & 0x7F) << 24) | (((%3) & 0x7F) << 16) | (((%2) & 0x7F) << 8) | ((%1) & 0x7F))
%endmacro

; s_wait_tensorcnt N (32-bit SOPP)
; Verified: s_wait_tensorcnt 0x0 -> 0xBFCB0000, 0xf -> 0xBFCB000F
%macro G1250_S_WAIT_TENSORCNT 1 ; cnt
    dd (0xBFCB0000 | ((%1) & 0xFFFF))
%endmacro

; s_wait_alu simm16 (SOPP op 0x8). gfx1250 does not interlock VGPRs between the VALU and the memory
; pipes: 0x0f9f | (k << 12) = depctr_va_vdst(k) before a VMEM/DS op reading a VGPR a VALU wrote
; (k = VALU instructions issued after the writer); 0xff83 = depctr_vm_vsrc(0) before a VALU that
; overwrites a VGPR an in-flight memory op reads. See toolchain/verify/g1250_alu_hazards.py.
%macro G1250_S_WAIT_ALU 1 ; simm16
    dd (0xBF880000 | ((%1) & 0xFFFF))
%endmacro

; ds_load_b64 vdst[0:1], vaddr, offset16
; Verified: ds_load_b64 v[8:9], v0 offset:32 -> [0x20,0x00,0xd8,0xd9, 0x00,0x00,0x00,0x08]
%macro R4_DS_LOAD_B64 3 ; vdst, vaddr, offset16
    dd (0xD9D80000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

; ds_load_b128 vdst[0:3], vaddr, offset16
; Verified: ds_load_b128 v[8:11], v0 offset:64 -> [0x40,0x00,0xfc,0xdb, 0x00,0x00,0x00,0x08]
%macro R4_DS_LOAD_B128 3 ; vdst, vaddr, offset16
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

; ds_store_b128 vaddr, vdata[0:3], offset16
; Verified: ds_store_b128 v0, v[8:11] offset:64 -> [0x40,0x00,0x7c,0xdb, 0x00,0x08,0x00,0x00]
%macro R4_DS_STORE_B128 3 ; vaddr, vdata, offset16
    dd (0xDB7C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro
