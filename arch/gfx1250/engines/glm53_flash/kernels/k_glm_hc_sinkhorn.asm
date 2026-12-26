; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_hc_sinkhorn.asm - gfx1250-strict mHC Sinkhorn-Knopp
;
; Exact Glm5NextTextHyperConnection post-projection math (hc_mult=4, 20 iters):
;   - proj[0..23] = fn @ rmsnorm(streams)
;   - pre[i]  = sigmoid(proj[i] * scale[0] + base[i]) + 1e-6f         (i=0..3)
;   - post[i] = 2.0f * sigmoid(proj[4+i] * scale[1] + base[4+i])      (i=0..3)
;   - comb[r,c] = softmax_c(proj[8+4r+c] * scale[2] + base[8+4r+c]) + 1e-6f
;   - Sinkhorn-Knopp (20 iters):
;       comb[r,c] /= (sum_r comb[r,c] + 1e-6f)
;       repeat 19:
;         comb[r,c] /= (sum_c comb[r,c] + 1e-6f)
;         comb[r,c] /= (sum_r comb[r,c] + 1e-6f)
;
; Runs on 1 Wave32 (only lane 0 active; 16-element matrix takes <1 us!).
;
; Kernarg (48B):
;   +0x00: u64 pre_out    (f32[4])
;   +0x08: u64 post_out   (f32[4])
;   +0x10: u64 comb_out   (f32[16])
;   +0x18: u64 proj_in    (f32[24])
;   +0x20: u64 base_in    (f32[24])
;   +0x28: u64 scale_in   (f32[3])
; Launch: block_x = 32, grid_x = 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 48, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=pre, s[6:7]=post, s[8:9]=comb, s[10:11]=proj
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=base, s[14:15]=scale
    R4_S_WAIT_KMCNT      0

    ; Only lane 0 executes (single 4x4 matrix, ultra-clean & exact!)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    ; Load scale[0..2] into 4-aligned s[20:23] (s20=pre_s, s21=post_s, s22=comb_s)
    R4_S_LOAD_B128       20, 14, 0
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     24, 0xBFB8AA3B             ; -log2(e)
    R4_S_MOV_B32_LIT     25, 0x3FB8AA3B             ; +log2(e)
    R4_S_MOV_B32_LIT     26, 0x358637BD             ; hc_eps = 1e-6f
    R4_V_MOV_B32_E32     1, R_IMM(0)                ; v1 = 0 byte offset

    ; --- pre[0..3] = sigmoid(proj[i]*s20 + base[i]) + 1e-6f ---
    R4_GLOBAL_LOAD_B128  4, 1, 10, 0                ; v[4:7] = proj[0..3]
    R4_GLOBAL_LOAD_B128  8, 1, 12, 0                ; v[8:11] = base[0..3]
    R4_S_WAIT_LOADCNT    0
    %assign _i 0
    %rep 4
    R4_V_MUL_F32_E32     (4 + _i), 20, (4 + _i)
    R4_V_ADD_F32_E32     (4 + _i), R_VSRC(4 + _i), (8 + _i)
    R4_V_MUL_F32_E32     (4 + _i), 24, (4 + _i)
    R4_V_EXP_F32_E32     (4 + _i), R_VSRC(4 + _i)
    R4_V_ADD_F32_E32     (4 + _i), R_F1, (4 + _i)
    R4_V_RCP_F32_E32     (4 + _i), R_VSRC(4 + _i)
    R4_V_ADD_F32_E32     (4 + _i), 26, (4 + _i)
    %assign _i _i + 1
    %endrep
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    R4_GLOBAL_STORE_B32  1, 6, 4, 8
    R4_GLOBAL_STORE_B32  1, 7, 4, 12

    ; --- post[0..3] = 2.0f * sigmoid(proj[4+i]*s21 + base[4+i]) ---
    R4_GLOBAL_LOAD_B128  4, 1, 10, 16               ; v[4:7] = proj[4..7]
    R4_GLOBAL_LOAD_B128  8, 1, 12, 16               ; v[8:11] = base[4..7]
    R4_S_WAIT_LOADCNT    0
    %assign _i 0
    %rep 4
    R4_V_MUL_F32_E32     (4 + _i), 21, (4 + _i)
    R4_V_ADD_F32_E32     (4 + _i), R_VSRC(4 + _i), (8 + _i)
    R4_V_MUL_F32_E32     (4 + _i), 24, (4 + _i)
    R4_V_EXP_F32_E32     (4 + _i), R_VSRC(4 + _i)
    R4_V_ADD_F32_E32     (4 + _i), R_F1, (4 + _i)
    R4_V_RCP_F32_E32     (4 + _i), R_VSRC(4 + _i)
    R4_V_ADD_F32_E32     (4 + _i), R_VSRC(4 + _i), (4 + _i) ; * 2.0f
    %assign _i _i + 1
    %endrep
    R4_GLOBAL_STORE_B32  1, 4, 6, 0
    R4_GLOBAL_STORE_B32  1, 5, 6, 4
    R4_GLOBAL_STORE_B32  1, 6, 6, 8
    R4_GLOBAL_STORE_B32  1, 7, 6, 12

    ; --- comb[4x4] in v[12..27] (row r = v[12+4r .. 15+4r]) ---
    R4_GLOBAL_LOAD_B128  12, 1, 10, 32
    R4_GLOBAL_LOAD_B128  16, 1, 10, 48
    R4_GLOBAL_LOAD_B128  20, 1, 10, 64
    R4_GLOBAL_LOAD_B128  24, 1, 10, 80
    R4_S_WAIT_LOADCNT    0

    ; Row-by-row: x = proj*s22 + base, row softmax + 1e-6f
    %assign _r 0
    %rep 4
    R4_GLOBAL_LOAD_B128  4, 1, 12, (32 + _r * 16)
    R4_S_WAIT_LOADCNT    0
    %assign _c 0
    %rep 4
    R4_V_MUL_F32_E32     (12 + _r*4 + _c), 22, (12 + _r*4 + _c)
    R4_V_ADD_F32_E32     (12 + _r*4 + _c), R_VSRC(12 + _r*4 + _c), (4 + _c)
    %assign _c _c + 1
    %endrep
    ; Row max -> v2
    R4_V_MAX_NUM_F32_E32 2, R_VSRC(12 + _r*4 + 0), (12 + _r*4 + 1)
    R4_V_MAX_NUM_F32_E32 3, R_VSRC(12 + _r*4 + 2), (12 + _r*4 + 3)
    R4_V_MAX_NUM_F32_E32 2, R_VSRC(2), 3
    ; exp(x - max)
    %assign _c 0
    %rep 4
    R4_V_SUB_F32_E32     (12 + _r*4 + _c), R_VSRC(12 + _r*4 + _c), 2
    R4_V_MUL_F32_E32     (12 + _r*4 + _c), 25, (12 + _r*4 + _c)
    R4_V_EXP_F32_E32     (12 + _r*4 + _c), R_VSRC(12 + _r*4 + _c)
    %assign _c _c + 1
    %endrep
    ; inv_sum -> v2
    R4_V_ADD_F32_E32     2, R_VSRC(12 + _r*4 + 0), (12 + _r*4 + 1)
    R4_V_ADD_F32_E32     3, R_VSRC(12 + _r*4 + 2), (12 + _r*4 + 3)
    R4_V_ADD_F32_E32     2, R_VSRC(2), 3
    R4_V_RCP_F32_E32     2, R_VSRC(2)
    %assign _c 0
    %rep 4
    R4_V_MUL_F32_E32     (12 + _r*4 + _c), R_VSRC(12 + _r*4 + _c), 2
    R4_V_ADD_F32_E32     (12 + _r*4 + _c), 26, (12 + _r*4 + _c)
    %assign _c _c + 1
    %endrep
    %assign _r _r + 1
    %endrep

    ; Initial column normalization (dim=-2)
    %assign _c 0
    %rep 4
    R4_V_ADD_F32_E32     2, R_VSRC(12 + _c), (16 + _c)
    R4_V_ADD_F32_E32     3, R_VSRC(20 + _c), (24 + _c)
    R4_V_ADD_F32_E32     2, R_VSRC(2), 3
    R4_V_ADD_F32_E32     2, 26, 2
    R4_V_RCP_F32_E32     2, R_VSRC(2)
    R4_V_MUL_F32_E32     (12 + _c), R_VSRC(12 + _c), 2
    R4_V_MUL_F32_E32     (16 + _c), R_VSRC(16 + _c), 2
    R4_V_MUL_F32_E32     (20 + _c), R_VSRC(20 + _c), 2
    R4_V_MUL_F32_E32     (24 + _c), R_VSRC(24 + _c), 2
    %assign _c _c + 1
    %endrep

    ; 19 Sinkhorn-Knopp iterations (row norm then col norm)
    R4_S_MOV_B32         28, R_IMM(0)
    R4_S_MOV_B32         29, R_IMM(19)
.sk_lp:
    ; Row norm (dim=-1)
    %assign _r 0
    %rep 4
    R4_V_ADD_F32_E32     2, R_VSRC(12 + _r*4 + 0), (12 + _r*4 + 1)
    R4_V_ADD_F32_E32     3, R_VSRC(12 + _r*4 + 2), (12 + _r*4 + 3)
    R4_V_ADD_F32_E32     2, R_VSRC(2), 3
    R4_V_ADD_F32_E32     2, 26, 2
    R4_V_RCP_F32_E32     2, R_VSRC(2)
    R4_V_MUL_F32_E32     (12 + _r*4 + 0), R_VSRC(12 + _r*4 + 0), 2
    R4_V_MUL_F32_E32     (12 + _r*4 + 1), R_VSRC(12 + _r*4 + 1), 2
    R4_V_MUL_F32_E32     (12 + _r*4 + 2), R_VSRC(12 + _r*4 + 2), 2
    R4_V_MUL_F32_E32     (12 + _r*4 + 3), R_VSRC(12 + _r*4 + 3), 2
    %assign _r _r + 1
    %endrep

    ; Col norm (dim=-2)
    %assign _c 0
    %rep 4
    R4_V_ADD_F32_E32     2, R_VSRC(12 + _c), (16 + _c)
    R4_V_ADD_F32_E32     3, R_VSRC(20 + _c), (24 + _c)
    R4_V_ADD_F32_E32     2, R_VSRC(2), 3
    R4_V_ADD_F32_E32     2, 26, 2
    R4_V_RCP_F32_E32     2, R_VSRC(2)
    R4_V_MUL_F32_E32     (12 + _c), R_VSRC(12 + _c), 2
    R4_V_MUL_F32_E32     (16 + _c), R_VSRC(16 + _c), 2
    R4_V_MUL_F32_E32     (20 + _c), R_VSRC(20 + _c), 2
    R4_V_MUL_F32_E32     (24 + _c), R_VSRC(24 + _c), 2
    %assign _c _c + 1
    %endrep

    R4_S_ADD_CO_U32      28, 28, R_IMM(1)
    R4_S_CMP_LT_U32      28, 29
    R4_S_CBRANCH_SCC1    .sk_lp

    ; Store comb[0..15]
    %assign _s 0
    %rep 16
    R4_GLOBAL_STORE_B32  1, (12 + _s), 8, (_s * 4)
    %assign _s _s + 1
    %endrep
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
