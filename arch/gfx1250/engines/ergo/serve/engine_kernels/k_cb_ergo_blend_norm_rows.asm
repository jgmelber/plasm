; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_cb_ergo_blend_norm_rows.asm
; Tuned & hazard-fixed gfx1250 row-batched Ergo sub-layer tail (dim = 8192):
;   1. br_n = RMSNorm(br_in[row], post_w, 1e-12)
;   2. res_io[row] = bc * br_n + rc * res_io[row]          (in place)
;   3. out_f32[row] = RMSNorm(res_io[row], next_w, 1e-12)
;   4. out_bf16[row] = bf16_rne(out_f32[row])
;
; Changes from baseline (static analysis):
;   - CRITICAL FIX: Added 16 KB s_nop instruction-prefetch guard at end of image.
;   - CRITICAL FIX: Added gfx1250 s_wait_alu depctr_va_vdst(0) / depctr_va_sdst(0)
;     before all VMEM/DS ops reading VALU-written VGPRs/SGPRs.
;   - PERF (3-pass -> 1-pass in-register): Each thread holds all 32 floats of br_in
;     (v[16:47]) and res_io (v[48:79]) across the 8 chunks (VGPRs=96, full occupancy).
;     Eliminates Pass 2 re-read of br_in, Pass 3 re-read of res_new, and the
;     mid-kernel s_wait_storecnt 0 stall! All 8 global_load_b128 per tensor issue
;     in parallel to hide HBM latency.
;   - PERF (2 barriers -> 1 barrier per reduction): All waves load the 8 wave sums
;     from LDS and reduce locally (eliminates thread-0 bottleneck + 2nd barrier).
;   - PERF: Replaced 24-op manual BF16 RNE bit-packing with G1250_V_CVT_PK_BF16_F32
;     and replaced 4x B32 / 2x B32 stores with G1250_GLOBAL_STORE_B128 / B64.
;
; Kernarg (64B, unchanged ABI):
;   +0x00: u64 res_io    (f32[M, 8192])
;   +0x08: u64 br_in     (f32[M, 8192])
;   +0x10: u64 post_w    (f32[8192])
;   +0x18: u64 bc_ptr    (f32[8192])
;   +0x20: u64 rc_ptr    (f32[8192])
;   +0x28: u64 next_w    (f32[8192])
;   +0x30: u64 out_f32   (f32[M, 8192]; NULL = not written)
;   +0x38: u64 out_bf16  (bf16[M, 8192])
; Launch: block_x = 256, grid_x = M * 256, lds_bytes = 64 (2x 32B slots), vgprs = 96
; ============================================================================
bits 64
%include "gfx1250_ext.inc"

%define WAIT_VA_VDST    G1250_S_WAIT_ALU 0x0f9f
%define WAIT_VA_SDST    G1250_S_WAIT_ALU 0xf19f

; Proper gfx1250 16-VGPR granularity: 112 VGPRs -> (7-1)=6 -> rsrc1=0xc00f0006 (4 WGs/CU!)
; Note: G1250_KERNEL_DESC_FULL already emits the full 256-byte descriptor!
G1250_KERNEL_DESC_FULL 64, 0, 64, 0xe00f0006, 0x00000084, 0x00000010, 0x0408, 0x0000

    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=res, s[6:7]=br, s[8:9]=post_w, s[10:11]=bc
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=rc, s[14:15]=next_w, s[16:17]=out_f32, s[18:19]=out_bf16
    R4_S_WAIT_KMCNT      0

    R4_S_OR_B32          30, 16, 17                 ; s30 != 0: write out_f32 (tested before the row offset)
    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LSHL_B32        3, 2, R_IMM(15)            ; row * 32768 (f32)
    R4_S_ADD_CO_U32      4, 4, 3
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 3
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 3
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_LSHL_B32        3, 2, R_IMM(14)            ; row * 16384 (bf16)
    R4_S_ADD_CO_U32      18, 18, 3
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (f32 b128 off)
    R4_V_LSHLREV_B32_E32 2, R_IMM(3), 0             ; v2 = tid * 8  (bf16 b64 off)
    R4_V_AND_B32_E32     3, R_IMM(31), 0            ; v3 = lane
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12           ; v12 = wave_id * 4
    R4_V_MOV_B32_E32     13, R_IMM(0)               ; v13 = 0
    WAIT_VA_VDST

    ; === Parallel load ALL 8 chunks of br_in (v[16:47]) and res_io (v[48:79]) ===
    %assign _i 0
    %rep 8
    R4_GLOBAL_LOAD_B128  (16 + 4*_i), 1, 6, (4096 * _i)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 8
    R4_GLOBAL_LOAD_B128  (48 + 4*_i), 1, 4, (4096 * _i)
    %assign _i _i + 1
    %endrep

    ; Wait for br_in (8 res_io loads remain in flight while we reduce br_in!)
    R4_S_WAIT_LOADCNT    8
    R4_V_MOV_B32_E32     4, R_IMM(0)
    %assign _j 0
    %rep 32
    R4_V_FMAC_F32_E32    4, R_VSRC(16 + _j), (16 + _j)
    %assign _j _j + 1
    %endrep

    ; 1-barrier reduction -> inv_rms_br in s28 (LDS slot 0)
    R4_WAVE32_SUM_F32    4, 5
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p1_st_sk
    WAIT_VA_VDST
    R4_DS_STORE_B32      12, 4, 0
    R4_S_WAIT_DSCNT      0
.p1_st_sk:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BARRIER
    G1250_S_WAIT_ALU 0x1f9f   ; gfx1250 hazard: va_vdst(1)
    R4_DS_LOAD_B32       4,  13, 0
    R4_DS_LOAD_B32       5,  13, 4
    R4_DS_LOAD_B32       6,  13, 8
    R4_DS_LOAD_B32       7,  13, 12
    R4_DS_LOAD_B32       8,  13, 16
    R4_DS_LOAD_B32       9,  13, 20
    R4_DS_LOAD_B32       10, 13, 24
    R4_DS_LOAD_B32       11, 13, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  5
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  7
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  9
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  6
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  10
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  8
    R4_V_MUL_F32_LIT     4,  0x39000000, 4          ; / 8192
    R4_V_ADD_F32_LIT     4,  0x2B8CBCCC, 4          ; + 1e-12
    R4_V_RSQ_F32_E32     4,  R_VSRC(4)
    R4_V_READFIRSTLANE_B32 28, 4                    ; s28 = inv_rms_br
    WAIT_VA_SDST

    ; === Blend res_new in registers v[48:79], store res_new, accumulate sum_sq(res_new) in v14 ===
    ; Double-buffer (post_w, bc, rc) across chunks _i and _i+1 using v[80:91] and v[92:103]
    ; so all 8 chunks overlap L2/HBM loads with VALU blend & B128 stores!
    R4_V_MOV_B32_E32     14, R_IMM(0)
    R4_GLOBAL_LOAD_B128  80, 1, 8,  0               ; chunk 0: post_w
    R4_GLOBAL_LOAD_B128  84, 1, 10, 0               ; chunk 0: bc
    R4_GLOBAL_LOAD_B128  88, 1, 12, 0               ; chunk 0: rc
    %assign _i 0
    %rep 8
    %assign _cur (80 + 12 * (_i & 1))
    %assign _nxt (80 + 12 * ((_i + 1) & 1))
    %if _i < 7
    R4_GLOBAL_LOAD_B128  (_nxt + 0), 1, 8,  (4096 * (_i + 1))
    R4_GLOBAL_LOAD_B128  (_nxt + 4), 1, 10, (4096 * (_i + 1))
    R4_GLOBAL_LOAD_B128  (_nxt + 8), 1, 12, (4096 * (_i + 1))
    R4_S_WAIT_LOADCNT    3
    %else
    R4_S_WAIT_LOADCNT    0
    %endif
    %assign _j 0
    %rep 4
    R4_V_MUL_F32_E32     (16 + 4*_i + _j), 28, (16 + 4*_i + _j)
    R4_V_MUL_F32_E32     (16 + 4*_i + _j), R_VSRC(16 + 4*_i + _j), (_cur + _j)
    R4_V_MUL_F32_E32     (48 + 4*_i + _j), R_VSRC(48 + 4*_i + _j), (_cur + 8 + _j)
    R4_V_FMAC_F32_E32    (48 + 4*_i + _j), R_VSRC(16 + 4*_i + _j), (_cur + 4 + _j)
    R4_V_FMAC_F32_E32    14, R_VSRC(48 + 4*_i + _j), (48 + 4*_i + _j)
    %assign _j _j + 1
    %endrep
    WAIT_VA_VDST
    G1250_GLOBAL_STORE_B128 1, (48 + 4*_i), 4, (4096 * _i)
    %assign _i _i + 1
    %endrep

    ; 1-barrier reduction -> inv_rms_res in s28 (LDS slot 32: no 2nd barrier needed vs slot 0!)
    R4_WAVE32_SUM_F32    14, 5
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p2_st_sk
    WAIT_VA_VDST
    R4_DS_STORE_B32      12, 14, 32
    R4_S_WAIT_DSCNT      0
.p2_st_sk:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BARRIER
    R4_DS_LOAD_B32       4,  13, 32
    G1250_S_WAIT_ALU 0x1f9f   ; gfx1250 hazard: va_vdst(1)
    R4_DS_LOAD_B32       5,  13, 36
    R4_DS_LOAD_B32       6,  13, 40
    R4_DS_LOAD_B32       7,  13, 44
    R4_DS_LOAD_B32       8,  13, 48
    R4_DS_LOAD_B32       9,  13, 52
    R4_DS_LOAD_B32       10, 13, 56
    R4_DS_LOAD_B32       11, 13, 60
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  5
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  7
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  9
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  6
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  10
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  8
    R4_V_MUL_F32_LIT     4,  0x39000000, 4
    R4_V_ADD_F32_LIT     4,  0x2B8CBCCC, 4
    R4_V_RSQ_F32_E32     4,  R_VSRC(4)
    R4_V_READFIRSTLANE_B32 28, 4                    ; s28 = inv_rms_res
    WAIT_VA_SDST

    ; === Load all 8 chunks of next_w in parallel into v[16:47] (free!) ===
    %assign _i 0
    %rep 8
    R4_GLOBAL_LOAD_B128  (16 + 4*_i), 1, 14, (4096 * _i)
    %assign _i _i + 1
    %endrep
    R4_S_WAIT_LOADCNT    0

    ; Ensure prior res_io stores have read v[48:79] before we overwrite them!
    G1250_S_WAIT_ALU     0xff83                     ; depctr_vm_vsrc(0)

    ; === Compute out_f32 (in v[48:79]) & out_bf16 (in v[16:31]) and store B128 + B64 ===
    %assign _i 0
    %rep 8
    %assign _j 0
    %rep 4
    R4_V_MUL_F32_E32     (48 + 4*_i + _j), 28, (48 + 4*_i + _j)
    R4_V_MUL_F32_E32     (48 + 4*_i + _j), R_VSRC(48 + 4*_i + _j), (16 + 4*_i + _j)
    %assign _j _j + 1
    %endrep
    G1250_V_CVT_PK_BF16_F32 (16 + 2*_i),     R_VSRC(48 + 4*_i),     R_VSRC(49 + 4*_i)
    G1250_V_CVT_PK_BF16_F32 (16 + 2*_i + 1), R_VSRC(50 + 4*_i),     R_VSRC(51 + 4*_i)
    %assign _i _i + 1
    %endrep
    WAIT_VA_VDST
    %assign _i 0
    %rep 8
    G1250_GLOBAL_STORE_B64  2, (16 + 2*_i), 18, (2048 * _i)
    %assign _i _i + 1
    %endrep
    ; out_f32 == NULL: no F32 copy (the engine's TEP4 path reads only out_bf16; 32 of 144 KiB a row)
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_f32
    %assign _i 0
    %rep 8
    G1250_GLOBAL_STORE_B128 1, (48 + 4*_i), 16, (4096 * _i)
    %assign _i _i + 1
    %endrep
.no_f32:

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; 16 KB instruction-prefetch guard
    times 4096 dd 0xBF800000
