; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_gemv_bf16.asm - gfx1250-strict High-BW BF16 GEMV
;
; Computes y_f32[n] = dot(bf16_to_f32(W_bf16[n, :]), x_f32[:]) for n = 0..N-1.
; 4 output rows per Wave32 (n0 = tgid_x * 4 .. n0 + 3):
;   - Reuses x_f32 across 4 rows (x loaded once per 4 rows)
;   - K >= 256 (multiple of 256): 4 x GLOBAL_LOAD_B128 (8 BF16/lane = 256 K/iter)
;     + 2 x GLOBAL_LOAD_B128 for x -> 6 x B128 loads in flight with overlapped
;     S_WAIT_LOADCNT 3/2/1/0
;   - K == 128: 1-shot 4 x GLOBAL_LOAD_B64 + 1 x GLOBAL_LOAD_B128 (zero loop)
;
; Kernarg (32B):
;   +0x00: u64 y_out    (f32[N])
;   +0x08: u64 x_in     (f32[K])
;   +0x10: u64 W_bf16   (bf16[N, K])
;   +0x18: u32 N        (multiple of 4)
;   +0x1C: u32 K        (128 or multiple of 256)
; Launch: block_x = 32, grid_x = (N / 4) * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 36, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (row group)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=x, s[8:9]=W, s10=N, s11=K
    R4_S_WAIT_KMCNT      0

    ; s2 = n0 = tgid * 4
    R4_S_LSHL_B32        2, 2, R_IMM(2)
    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .ok
    R4_S_ENDPGM
.ok:
    ; row_bytes = K * 2 (s12)
    R4_S_LSHL_B32        12, 11, R_IMM(1)
    ; W0 = W + n0 * row_bytes (max 154880 * 4096 * 2 = 1.27 GB < 4 GB)
    R4_S_MUL_I32         13, 2, 12
    R4_S_ADD_CO_U32      8, 8, 13
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; W1 = W0 + row_bytes -> s[14:15]
    R4_S_ADD_CO_U32      14, 8, 12
    R4_S_ADD_CO_CI_U32   15, 9, R_IMM(0)
    ; W2 = W1 + row_bytes -> s[16:17]
    R4_S_ADD_CO_U32      16, 14, 12
    R4_S_ADD_CO_CI_U32   17, 15, R_IMM(0)
    ; W3 = W2 + row_bytes -> s[18:19]
    R4_S_ADD_CO_U32      18, 16, 12
    R4_S_ADD_CO_CI_U32   19, 17, R_IMM(0)

    R4_S_MOV_B32_LIT     23, 0xFFFF0000
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; acc0
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; acc1
    R4_V_MOV_B32_E32     6, R_IMM(0)                ; acc2
    R4_V_MOV_B32_E32     7, R_IMM(0)                ; acc3

    ; Fast 1-shot path for K == 128
    R4_S_MOV_B32_LIT     20, 128
    R4_S_CMP_EQ_U32      11, 20
    R4_S_CBRANCH_SCC1    .k128

    ; --- Main K >= 256 loop: 256 K-elements per iteration ---
    R4_S_LSHR_B32        20, 11, R_IMM(8)           ; n_iters = K / 256
    R4_S_MOV_B32         21, R_IMM(0)               ; iter = 0
    R4_S_MOV_B32_LIT     22, 512                    ; W stride = 256 * 2 B
    R4_S_MOV_B32_LIT     24, 1024                   ; x stride = 256 * 4 B

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = lane * 16 (8 BF16 = 16 B)
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 0             ; v2 = lane * 32 (8 F32 = 32 B)

.k256_lp:
    ; Issue 6 x GLOBAL_LOAD_B128 in parallel
    R4_GLOBAL_LOAD_B128  8,  2, 6,  0               ; v[8:11]  = x[0..3]
    R4_GLOBAL_LOAD_B128  12, 2, 6,  16              ; v[12:15] = x[4..7]
    R4_GLOBAL_LOAD_B128  16, 1, 8,  0               ; v[16:19] = W0 (8 BF16)
    R4_GLOBAL_LOAD_B128  20, 1, 14, 0               ; v[20:23] = W1 (8 BF16)
    R4_GLOBAL_LOAD_B128  24, 1, 16, 0               ; v[24:27] = W2 (8 BF16)
    R4_GLOBAL_LOAD_B128  28, 1, 18, 0               ; v[28:31] = W3 (8 BF16)

    ; Macro: accumulate 4 packed BF16 dwords at v[wbase..wbase+3] with x in v[8..15] into v[acc]
    %macro ACC_8BF16 2
        %assign _j 0
        %rep 4
        R4_V_LSHLREV_B32_E32 32, R_IMM(16), (%2 + _j)
        R4_V_AND_B32_E32     33, 23, (%2 + _j)
        R4_V_FMAC_F32_E32    %1, R_VSRC(32), (8 + _j * 2)
        R4_V_FMAC_F32_E32    %1, R_VSRC(33), (9 + _j * 2)
        %assign _j _j + 1
        %endrep
    %endmacro

    R4_S_WAIT_LOADCNT    0                          ; all 6 B128 loads ready (out-of-order safe)
    ACC_8BF16            4, 16
    ACC_8BF16            5, 20
    ACC_8BF16            6, 24
    ACC_8BF16            7, 28

    ; Advance pointers
    R4_S_ADD_CO_U32      6,  6,  24
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  22
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 22
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 22
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 22
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)

    R4_S_ADD_CO_U32      21, 21, R_IMM(1)
    R4_S_CMP_LT_U32      21, 20
    R4_S_CBRANCH_SCC1    .k256_lp
    R4_S_BRANCH          .reduce

.k128:
    ; 1-shot K == 128: 4 BF16/lane = 8 B (B64) for W, 4 F32/lane = 16 B (B128) for x
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0             ; v1 = lane * 8 (4 BF16)
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0             ; v2 = lane * 16 (4 F32)
    R4_GLOBAL_LOAD_B128  8,  2, 6,  0               ; v[8:11] = x[0..3]
    R4_GLOBAL_LOAD_B64   16, 1, 8,  0               ; W0
    R4_GLOBAL_LOAD_B64   18, 1, 14, 0               ; W1
    R4_GLOBAL_LOAD_B64   20, 1, 16, 0               ; W2
    R4_GLOBAL_LOAD_B64   22, 1, 18, 0               ; W3

    %macro ACC_4BF16 2
        R4_V_LSHLREV_B32_E32 32, R_IMM(16), (%2)
        R4_V_AND_B32_E32     33, 23, (%2)
        R4_V_FMAC_F32_E32    %1, R_VSRC(32), 8
        R4_V_FMAC_F32_E32    %1, R_VSRC(33), 9
        R4_V_LSHLREV_B32_E32 32, R_IMM(16), (%2 + 1)
        R4_V_AND_B32_E32     33, 23, (%2 + 1)
        R4_V_FMAC_F32_E32    %1, R_VSRC(32), 10
        R4_V_FMAC_F32_E32    %1, R_VSRC(33), 11
    %endmacro

    R4_S_WAIT_LOADCNT    0
    ACC_4BF16            4, 16
    ACC_4BF16            5, 18
    ACC_4BF16            6, 20
    ACC_4BF16            7, 22

.reduce:
    R4_WAVE32_SUM_F32    4, 32
    R4_WAVE32_SUM_F32    5, 32
    R4_WAVE32_SUM_F32    6, 32
    R4_WAVE32_SUM_F32    7, 32

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_LSHL_B32        13, 2, R_IMM(2)            ; n0 * 4
    R4_V_MOV_B32_E32     1, 13
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    R4_GLOBAL_STORE_B32  1, 6, 4, 8
    R4_GLOBAL_STORE_B32  1, 7, 4, 12
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
