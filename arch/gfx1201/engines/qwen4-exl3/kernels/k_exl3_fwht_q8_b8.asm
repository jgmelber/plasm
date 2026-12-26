; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/kernels/k_exl3_fwht_q8_b8.asm - RDNA4 (gfx1201) Batched Pre-Transform
;   FWHT128(x_f32 * suh_fp16) -> INT8 WMMA A-fragment Layout + FP32 amax!
;
; Supports 1, 2, or 3 suh projections sharing the same x_f32[8, K] in ONE dispatch!
; Eliminates 16x-64x redundant FWHT128 + amax + INT8 quantization across dense
; EXL3-INT8 K=4/K=6 workgroups AND eliminates all inner-loop s_barriers!
;
; Output layout (L2-resident, 16-48 KiB total):
;   out_q8   + tgid * 1024 + (lane>>2)*128 + wave*16 + (lane&3)*4  (packed i8x4)
;   out_q8   + 0x20000 + tgid * 32 + wave * 4                      (f32 amax)
;
; Kernarg (64B):
;   +0x00: u64 x_f32      (float[8, K], stride K*4)
;   +0x08: u64 suh0       (fp16[K])
;   +0x10: u64 suh1       (fp16[K], or 0)
;   +0x18: u64 suh2       (fp16[K], or 0)
;   +0x20: u64 out_q8     (128 KiB q8 buffer followed by amax at +0x20000)
;   +0x28: u32 K          (2048 or 4096)
;   +0x2C: u32 kb_shift   (4 for K=2048, 5 for K=4096)
;   +0x30: u32 kb_mask    (15 for K=2048, 31 for K=4096)
;   +0x34: u32 n_tok      (8)
;   +0x38: u64 reserved
;
; Launch: block_x = 256, grid_x = (n_suh * (K/128)) * 256, lds_bytes = 0
; VGPRs: 40 (v0..v39)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "exl3_isa.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 40, 0, 0x80
times (256 - 64) db 0

%macro FWHT_DPP_SCRATCH 2
    R4_V_LSHLREV_B32_E32 34, R_IMM(%2), 1
%if %2 != 31
    R4_V_AND_B32_E32     34, 24, 34
%endif
    R4_V_XOR_B32_E32     28, R_VSRC(34), 24
    R4_V_XOR_B32_E32     29, R_VSRC(34), 25
    R4_V_XOR_B32_E32     30, R_VSRC(34), 26
    R4_V_XOR_B32_E32     31, R_VSRC(34), 27
    R4_V_ADD_F32_DPP     24, 24, 28, %1
    R4_V_ADD_F32_DPP     25, 25, 29, %1
    R4_V_ADD_F32_DPP     26, 26, 30, %1
    R4_V_ADD_F32_DPP     27, 27, 31, %1
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=x, s[6:7]=suh0, s[8:9]=suh1, s[10:11]=suh2
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=out_q8, s14=K, s15=kb_shift, s16=kb_mask, s17=n_tok
    R4_S_WAIT_KMCNT      0

    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0            ; v2 = wave (0..7)
    R4_V_READFIRSTLANE_B32 18, 2                    ; s18 = wave (0..7)

    R4_S_CMP_LT_U32      18, 17
    R4_S_CBRANCH_SCC0    .done

    ; proj = tgid >> kb_shift (0, 1, 2), kb = tgid & kb_mask
    R4_S_LSHR_B32        19, 2, 15                  ; s19 = proj
    R4_S_AND_B32         20, 2, 16                  ; s20 = kb

    ; Select suh[proj] -> s[6:7]
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC1    .suh_sel_ok
    R4_S_CMP_EQ_U32      19, R_IMM(1)
    R4_S_CBRANCH_SCC0    .use_suh2
    R4_S_MOV_B32         6, 8
    R4_S_MOV_B32         7, 9
    R4_S_BRANCH          .suh_sel_ok
.use_suh2:
    R4_S_MOV_B32         6, 10
    R4_S_MOV_B32         7, 11
.suh_sel_ok:

    ; Advance x_f32: x + wave * (K * 4) + kb * 512
    R4_S_LSHL_B32        21, 14, R_IMM(2)           ; K * 4
    R4_S_MUL_I32         21, 18, 21                 ; wave * K * 4
    R4_S_LSHL_B32        22, 20, R_IMM(9)           ; kb * 512
    R4_S_ADD_CO_U32      21, 21, 22
    R4_S_ADD_CO_U32      4, 4, 21
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Advance suh_fp16: suh + kb * 256
    R4_S_LSHL_B32        22, 20, R_IMM(8)           ; kb * 256
    R4_S_ADD_CO_U32      6, 6, 22
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Load x_f32 (16B/lane) and suh_fp16 (8B/lane)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1             ; v3 = lane * 16
    R4_V_LSHLREV_B32_E32 4, R_IMM(3), 1             ; v4 = lane * 8
    R4_GLOBAL_LOAD_B128  24, 3, 4, 0
    R4_GLOBAL_LOAD_B64   28, 4, 6, 0

    ; Precompute constants & output addresses while loads are in flight!
    R4_S_MOV_B32_LIT     24, 0x80000000             ; FP32 sign bit
    R4_S_MOV_B32_LIT     25, 0x7FFFFFFF             ; abs mask
    R4_S_MOV_B32_LIT     26, 0x42FDFF7D             ; 126.999f
    R4_S_MOV_B32_LIT     27, 0x2B8CBCCC             ; 1e-12f
    R4_S_MOV_B32_LIT     28, 0x00000400             ; perm0
    R4_S_MOV_B32_LIT     29, 0x05040100             ; perm1

    R4_V_XOR_B32_E32     35, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 35, R_IMM(2), 35           ; v35 = (lane ^ 16) * 4

    ; out_q8 base for this tgid: out_q8 + tgid * 1024 -> s[14:15]
    R4_S_LSHL_B32        21, 2, R_IMM(10)
    R4_S_ADD_CO_U32      14, 12, 21
    R4_S_ADD_CO_CI_U32   15, 13, R_IMM(0)

    ; out_amax base for this tgid: out_q8 + 0x20000 + tgid * 32 + wave * 4 -> s[12:13]
    R4_S_MOV_B32_LIT     21, 0x20000
    R4_S_LSHL_B32        22, 2, R_IMM(5)            ; tgid * 32
    R4_S_ADD_CO_U32      21, 21, 22
    R4_S_LSHL_B32        22, 18, R_IMM(2)           ; wave * 4
    R4_S_ADD_CO_U32      21, 21, 22
    R4_S_ADD_CO_U32      12, 12, 21
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; v36 = q8 byte offset inside 1024B block: (lane >> 2) * 128 + wave * 16 + (lane & 3) * 4
    R4_V_LSHRREV_B32_E32 36, R_IMM(2), 1
    R4_V_LSHLREV_B32_E32 36, R_IMM(7), 36
    R4_S_LSHL_B32        22, 18, R_IMM(4)           ; wave * 16
    R4_V_ADD_NC_U32_E32  36, 22, 36
    R4_V_AND_B32_E32     37, R_IMM(3), 1
    R4_V_LSHLREV_B32_E32 37, R_IMM(2), 37
    R4_V_ADD_NC_U32_E32  36, R_VSRC(36), 37

    R4_S_WAIT_LOADCNT    0

    ; Unpack 4x fp16 suh & multiply x * suh
    R4_V_LSHRREV_B32_E32 30, R_IMM(16), 28
    R4_V_LSHRREV_B32_E32 31, R_IMM(16), 29
    R4_V_CVT_F32_F16_E32 28, R_VSRC(28)
    R4_V_CVT_F32_F16_E32 30, R_VSRC(30)
    R4_V_CVT_F32_F16_E32 29, R_VSRC(29)
    R4_V_CVT_F32_F16_E32 31, R_VSRC(31)

    R4_V_MUL_F32_E32     24, R_VSRC(28), 24
    R4_V_MUL_F32_E32     25, R_VSRC(30), 25
    R4_V_MUL_F32_E32     26, R_VSRC(29), 26
    R4_V_MUL_F32_E32     27, R_VSRC(31), 27

    ; FWHT128 on v24..v27
    R4_V_ADD_F32_E32     28, R_VSRC(24), 25
    R4_V_SUB_F32_E32     29, R_VSRC(24), 25
    R4_V_ADD_F32_E32     30, R_VSRC(26), 27
    R4_V_SUB_F32_E32     31, R_VSRC(26), 27
    R4_V_ADD_F32_E32     24, R_VSRC(28), 30
    R4_V_ADD_F32_E32     25, R_VSRC(29), 31
    R4_V_SUB_F32_E32     26, R_VSRC(28), 30
    R4_V_SUB_F32_E32     27, R_VSRC(29), 31
    FWHT_DPP_SCRATCH     0x00B1, 31
    FWHT_DPP_SCRATCH     0x004E, 30
    FWHT_DPP_SCRATCH     0x0164, 29
    FWHT_DPP_SCRATCH     0x0168, 28
    R4_DS_BPERMUTE_B32   28, 35, 24
    R4_DS_BPERMUTE_B32   29, 35, 25
    R4_DS_BPERMUTE_B32   30, 35, 26
    R4_DS_BPERMUTE_B32   31, 35, 27
    R4_V_LSHLREV_B32_E32 34, R_IMM(27), 1
    R4_V_AND_B32_E32     34, 24, 34
    R4_V_XOR_B32_E32     24, R_VSRC(34), 24
    R4_V_XOR_B32_E32     25, R_VSRC(34), 25
    R4_V_XOR_B32_E32     26, R_VSRC(34), 26
    R4_V_XOR_B32_E32     27, R_VSRC(34), 27
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     24, R_VSRC(28), 24
    R4_V_ADD_F32_E32     25, R_VSRC(29), 25
    R4_V_ADD_F32_E32     26, R_VSRC(30), 26
    R4_V_ADD_F32_E32     27, R_VSRC(31), 27

    ; Wave-wide amax = max(1e-12f, max_{k=0..127} |x_h[k]|)
    R4_V_AND_B32_E32     28, 25, 24
    R4_V_AND_B32_E32     29, 25, 25
    R4_V_AND_B32_E32     30, 25, 26
    R4_V_AND_B32_E32     31, 25, 27
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 29
    R4_V_MAX_NUM_F32_E32 30, R_VSRC(30), 31
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 30
    R4_V_MAX_NUM_F32_DPP 28, 28, 28, 0x00B1
    R4_V_MAX_NUM_F32_DPP 28, 28, 28, 0x004E
    R4_V_MAX_NUM_F32_DPP 28, 28, 28, 0x0164
    R4_V_MAX_NUM_F32_DPP 28, 28, 28, 0x0168
    R4_DS_BPERMUTE_B32   29, 35, 28
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 29
    R4_V_MAX_NUM_F32_E32 28, 27, 28

    ; Lane 0 stores amax -> out_amax[tgid, wave]
    R4_V_MOV_B32_E32     37, R_IMM(0)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 23, S_VCC_LO
    R4_GLOBAL_STORE_B32  37, 28, 12, 0
    R4_S_MOV_B32         S_EXEC_LO, 23

    ; Quantize -> packed i8x4 -> global_store_b32 to out_q8
    R4_V_RCP_F32_E32     29, R_VSRC(28)
    R4_V_MUL_F32_E32     29, 26, 29
    R4_V_MUL_F32_E32     24, R_VSRC(29), 24
    R4_V_MUL_F32_E32     25, R_VSRC(29), 25
    R4_V_MUL_F32_E32     26, R_VSRC(29), 26
    R4_V_MUL_F32_E32     27, R_VSRC(29), 27
    R4_V_RNDNE_F32_E32   24, R_VSRC(24)
    R4_V_RNDNE_F32_E32   25, R_VSRC(25)
    R4_V_RNDNE_F32_E32   26, R_VSRC(26)
    R4_V_RNDNE_F32_E32   27, R_VSRC(27)
    R4_V_CVT_I32_F32_E32 24, R_VSRC(24)
    R4_V_CVT_I32_F32_E32 25, R_VSRC(25)
    R4_V_CVT_I32_F32_E32 26, R_VSRC(26)
    R4_V_CVT_I32_F32_E32 27, R_VSRC(27)
    R4_V_PERM_B32        30, R_VSRC(25), R_VSRC(24), 28
    R4_V_PERM_B32        31, R_VSRC(27), R_VSRC(26), 28
    R4_V_PERM_B32        30, R_VSRC(31), R_VSRC(30), 29
    R4_GLOBAL_STORE_B32  36, 30, 14, 0

.done:
    R4_S_ENDPGM
