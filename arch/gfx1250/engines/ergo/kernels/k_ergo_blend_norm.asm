; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ergo/kernels/k_ergo_blend_norm.asm - 4-in-1 Fused Ergo Sub-Layer Tail
;
; Performs ALL 4 operations in ONE single kernel launch (1 WG = 256 threads,
; LDS = 32 bytes, dim = 8192):
;   1. br_n = RMSNorm(br_in, post_w, 1e-12)
;   2. res_io[i] = bc[i] * br_n[i] + rc[i] * res_io[i]   (updated in-place!)
;   3. out_f32[i] = RMSNorm(res_io, next_w, 1e-12)
;   4. out_bf16[i] = bf16_rne(out_f32[i])
;
; Replaces 4 serialized launches (rmsnorm + res_blend + rmsnorm + f32_to_bf16)
; with 1 launch! (Saves 384 launches/token across 64 layers!)
;
; Kernarg (64B):
;   +0x00: u64 res_io    (f32[8192], in/out FP32 residual stream)
;   +0x08: u64 br_in     (f32[8192], branch output after AllReduce)
;   +0x10: u64 post_w    (f32[8192], post_attention_norm or post_ffn_norm)
;   +0x18: u64 bc_ptr    (f32[8192])
;   +0x20: u64 rc_ptr    (f32[8192])
;   +0x28: u64 next_w    (f32[8192], ffn_norm or next attention_norm or final_norm)
;   +0x30: u64 out_f32   (f32[8192])
;   +0x38: u64 out_bf16  (bf16[8192])
; Launch: block_x = 256, grid_x = 256, lds_bytes = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 64, 32, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=res, s[6:7]=br, s[8:9]=post_w, s[10:11]=bc
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=rc, s[14:15]=next_w, s[16:17]=out_f32, s[18:19]=out_bf16
    R4_S_WAIT_KMCNT      0

    ; Save base pointers that we advance in Pass 1 & 2
    R4_S_MOV_B32         24, 4                      ; res_lo
    R4_S_MOV_B32         25, 5                      ; res_hi
    R4_S_MOV_B32         26, 6                      ; br_lo
    R4_S_MOV_B32         27, 7                      ; br_hi

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (F32 B128 off)
    R4_V_LSHLREV_B32_E32 20, R_IMM(3), 0            ; v20 = tid * 8 (BF16 B64 off)
    R4_S_MOV_B32_LIT     20, 4096                   ; 1024 F32s = 4096B/iter
    R4_S_MOV_B32_LIT     21, 2048                   ; 1024 BF16s = 2048B/iter
    R4_S_MOV_B32         22, R_IMM(8)               ; 8 iters for dim=8192

    ; === Pass 1: sum_sq(br_in) ===
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_S_MOV_B32         23, R_IMM(0)
.p1_lp:
    G1250_S_WAIT_ALU 0x2f9f  ; gfx1250 hazard: va_vdst(2)
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    2, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    2, R_VSRC(5), 5
    R4_V_FMAC_F32_E32    2, R_VSRC(6), 6
    R4_V_FMAC_F32_E32    2, R_VSRC(7), 7
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      23, 23, R_IMM(1)
    R4_S_CMP_LT_U32      23, 22
    R4_S_CBRANCH_SCC1    .p1_lp

    ; Reduce 8 waves -> inv_rms_br in s28
    R4_WAVE32_SUM_F32    2, 3
    R4_V_AND_B32_E32     21, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 22, R_IMM(5), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 21
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p1_lds_skip
    R4_V_LSHLREV_B32_E32 23, R_IMM(2), 22
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_STORE_B32      23, 2, 0
    R4_S_WAIT_DSCNT      0
.p1_lds_skip:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BARRIER

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p1_t0_skip
    R4_V_MOV_B32_E32     23, R_IMM(0)
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_LOAD_B32       2, 23, 0
    R4_DS_LOAD_B32       3, 23, 4
    R4_DS_LOAD_B32       4, 23, 8
    R4_DS_LOAD_B32       5, 23, 12
    R4_DS_LOAD_B32       6, 23, 16
    R4_DS_LOAD_B32       7, 23, 20
    R4_DS_LOAD_B32       8, 23, 24
    R4_DS_LOAD_B32       9, 23, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     2, R_VSRC(2), 3
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7
    R4_V_ADD_F32_E32     8, R_VSRC(8), 9
    R4_V_ADD_F32_E32     2, R_VSRC(2), 4
    R4_V_ADD_F32_E32     6, R_VSRC(6), 8
    R4_V_ADD_F32_E32     2, R_VSRC(2), 6
    R4_V_MUL_F32_LIT     2, 0x39000000, 2           ; * (1 / 8192.0f)
    R4_V_ADD_F32_LIT     2, 0x2B8CBCCC, 2           ; + 1e-12f
    R4_V_RSQ_F32_E32     2, R_VSRC(2)
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_STORE_B32      23, 2, 0
    R4_S_WAIT_DSCNT      0
.p1_t0_skip:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BARRIER
    R4_V_MOV_B32_E32     23, R_IMM(0)
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_LOAD_B32       2, 23, 0
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 28, 2                    ; s28 = inv_rms_br

    ; === Pass 2: res_new = bc * (br * inv_rms_br * post_w) + rc * res; store res_new; accumulate sum_sq(res_new) ===
    R4_S_MOV_B32         6, 26
    R4_S_MOV_B32         7, 27
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq(res_new)
    R4_S_MOV_B32         23, R_IMM(0)
.p2_lp:
    R4_GLOBAL_LOAD_B128  4,  1, 6,  0               ; br
    R4_GLOBAL_LOAD_B128  8,  1, 8,  0               ; post_w
    R4_GLOBAL_LOAD_B128  12, 1, 10, 0               ; bc
    R4_GLOBAL_LOAD_B128  16, 1, 12, 0               ; rc
    R4_GLOBAL_LOAD_B128  24, 1, 4,  0               ; res
    R4_S_WAIT_LOADCNT    0

    ; br_n = br * inv_rms_br * post_w; res = rc * res + bc * br_n
    %assign _j 0
    %rep 4
    R4_V_MUL_F32_E32     (4 + _j), 28, (4 + _j)
    R4_V_MUL_F32_E32     (4 + _j), R_VSRC(4 + _j), (8 + _j)
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_MUL_F32_E32     (24 + _j), R_VSRC(24 + _j), (16 + _j)
    R4_V_FMAC_F32_E32    (24 + _j), R_VSRC(4 + _j), (12 + _j)
    R4_V_FMAC_F32_E32    2, R_VSRC(24 + _j), (24 + _j)
    %assign _j _j + 1
    %endrep

    R4_GLOBAL_STORE_B32  1, 24, 4, 0
    G1250_S_WAIT_ALU 0xbf9f  ; gfx1250 hazard: va_vdst(11)
    R4_GLOBAL_STORE_B32  1, 25, 4, 4
    G1250_S_WAIT_ALU 0x6f9f  ; gfx1250 hazard: va_vdst(6)
    R4_GLOBAL_STORE_B32  1, 26, 4, 8
    G1250_S_WAIT_ALU 0x1f9f  ; gfx1250 hazard: va_vdst(1)
    R4_GLOBAL_STORE_B32  1, 27, 4, 12

    R4_S_ADD_CO_U32      4,  4,  20
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_ADD_CO_U32      6,  6,  20
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  20
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 20
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 20
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      23, 23, R_IMM(1)
    R4_S_CMP_LT_U32      23, 22
    R4_S_CBRANCH_SCC1    .p2_lp

    ; Reduce 8 waves -> inv_rms_res in s28
    R4_WAVE32_SUM_F32    2, 3
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 21
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p2_lds_skip
    R4_V_LSHLREV_B32_E32 23, R_IMM(2), 22
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_STORE_B32      23, 2, 0
    R4_S_WAIT_DSCNT      0
.p2_lds_skip:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BARRIER

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p2_t0_skip
    R4_V_MOV_B32_E32     23, R_IMM(0)
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_LOAD_B32       2, 23, 0
    R4_DS_LOAD_B32       3, 23, 4
    R4_DS_LOAD_B32       4, 23, 8
    R4_DS_LOAD_B32       5, 23, 12
    R4_DS_LOAD_B32       6, 23, 16
    R4_DS_LOAD_B32       7, 23, 20
    R4_DS_LOAD_B32       8, 23, 24
    R4_DS_LOAD_B32       9, 23, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     2, R_VSRC(2), 3
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7
    R4_V_ADD_F32_E32     8, R_VSRC(8), 9
    R4_V_ADD_F32_E32     2, R_VSRC(2), 4
    R4_V_ADD_F32_E32     6, R_VSRC(6), 8
    R4_V_ADD_F32_E32     2, R_VSRC(2), 6
    R4_V_MUL_F32_LIT     2, 0x39000000, 2
    R4_V_ADD_F32_LIT     2, 0x2B8CBCCC, 2
    R4_V_RSQ_F32_E32     2, R_VSRC(2)
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_STORE_B32      23, 2, 0
    R4_S_WAIT_DSCNT      0
.p2_t0_skip:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BARRIER
    R4_V_MOV_B32_E32     23, R_IMM(0)
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_LOAD_B32       2, 23, 0
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 28, 2                    ; s28 = inv_rms_res

    ; === Pass 3: out_f32 = res * inv_rms_res * next_w; out_bf16 = bf16_rne(out_f32) ===
    R4_S_WAIT_STORECNT   0                          ; ensure res_io stores visible
    R4_S_MOV_B32         4, 24
    R4_S_MOV_B32         5, 25
    R4_S_MOV_B32_LIT     30, 0x00007FFF
    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    R4_S_MOV_B32         23, R_IMM(0)
.p3_lp:
    R4_GLOBAL_LOAD_B128  4, 1, 4,  0                ; res
    R4_GLOBAL_LOAD_B128  8, 1, 14, 0                ; next_w
    R4_S_WAIT_LOADCNT    0

    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_MUL_F32_E32     4, 28, 4
    R4_V_MUL_F32_E32     5, 28, 5
    R4_V_MUL_F32_E32     6, 28, 6
    R4_V_MUL_F32_E32     7, 28, 7

    R4_V_MUL_F32_E32     4, R_VSRC(4), 8
    R4_V_MUL_F32_E32     5, R_VSRC(5), 9
    R4_V_MUL_F32_E32     6, R_VSRC(6), 10
    R4_V_MUL_F32_E32     7, R_VSRC(7), 11

    G1250_S_WAIT_ALU 0x3f9f  ; gfx1250 hazard: va_vdst(3)
    R4_GLOBAL_STORE_B32  1, 4, 16, 0
    G1250_S_WAIT_ALU 0x2f9f  ; gfx1250 hazard: va_vdst(2)
    R4_GLOBAL_STORE_B32  1, 5, 16, 4
    G1250_S_WAIT_ALU 0x1f9f  ; gfx1250 hazard: va_vdst(1)
    R4_GLOBAL_STORE_B32  1, 6, 16, 8
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  1, 7, 16, 12

    ; RNE pack (v4,v5) -> v12 and (v6,v7) -> v13 -> store to out_bf16
    R4_V_LSHRREV_B32_E32 14, R_IMM(16), 4
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  12, 30, 4
    R4_V_ADD_NC_U32_E32  12, R_VSRC(14), 12
    R4_V_LSHRREV_B32_E32 12, R_IMM(16), 12

    R4_V_LSHRREV_B32_E32 14, R_IMM(16), 5
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  15, 30, 5
    R4_V_ADD_NC_U32_E32  15, R_VSRC(14), 15
    R4_V_AND_B32_E32     15, 31, 15
    R4_V_OR_B32_E32      12, R_VSRC(12), 15

    R4_V_LSHRREV_B32_E32 14, R_IMM(16), 6
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  13, 30, 6
    R4_V_ADD_NC_U32_E32  13, R_VSRC(14), 13
    R4_V_LSHRREV_B32_E32 13, R_IMM(16), 13

    R4_V_LSHRREV_B32_E32 14, R_IMM(16), 7
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  15, 30, 7
    R4_V_ADD_NC_U32_E32  15, R_VSRC(14), 15
    R4_V_AND_B32_E32     15, 31, 15
    R4_V_OR_B32_E32      13, R_VSRC(13), 15

    G1250_S_WAIT_ALU 0xbf9f  ; gfx1250 hazard: va_vdst(11)
    R4_GLOBAL_STORE_B32  20, 12, 18, 0
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  20, 13, 18, 4

    R4_S_ADD_CO_U32      4,  4,  20
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 20
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 20
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 21
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      23, 23, R_IMM(1)
    R4_S_CMP_LT_U32      23, 22
    R4_S_CBRANCH_SCC1    .p3_lp

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
