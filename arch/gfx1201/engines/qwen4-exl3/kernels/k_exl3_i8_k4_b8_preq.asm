; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/kernels/k_exl3_i8_k4_b8_preq.asm - RDNA4 (gfx1201) Pre-Quantized
;   EXL3-INT8 K=4 Dense Trellis Matvec (ZERO FWHT128, ZERO inner-loop barriers!)
;
; Consumes pre-transformed L2-resident x_q8 + x_amax from k_exl3_fwht_q8_b8.asm:
;   - ZERO FWHT128 / amax / INT8 quantize in the 128-256 dense WGs!
;   - ZERO LDS writes & ZERO s_barrier inside .kb_loop!
;   - Scalar s_load_b256 for amax[0..7] + L1$-broadcast global_load_b64 for x_q8!
;
; Kernarg (80B, identical layout to k_exl3_i8_k4_b8.asm):
;   +0x00: u64 y_f32            (f32[B, N], stride y_stride_bytes)
;   +0x08: u64 trellis          (u16[K/16, N/16, 64], EXL3-INT8 K=4 layout)
;   +0x10: u64 x_q8             (int8[K/128, 1024], WMMA A-fragment layout)
;   +0x18: u64 svh_fp16         (fp16[N])
;   +0x20: u32 N                (multiple of 128)
;   +0x24: u32 K                (multiple of 128)
;   +0x28: u32 y_stride_bytes   (e.g. N*4)
;   +0x2C: u32 n_tok            (1..8)
;   +0x30: u32 nb_mask          ((N/128) - 1)
;   +0x34: u32 nb_shift         (log2(N/128))
;   +0x38: u32 kb_per_split     ((K/128) / split_k)
;   +0x3C: u32 split_out_stride (bytes between splits, 0 if split_k==1)
;   +0x40: u64 x_amax           (float[K/128, 8], stride 32B/kb)
;   +0x48: u64 reserved
;
; Launch: block_x = 256, grid_x = (N / 128) * split_k * 256, lds_bytes = 4096
; VGPRs: 48 (v0..v47)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "exl3_isa.inc"

RDNA4_KERNEL_DESC 256, 80, 4096, 48, 0, 0x80
times (256 - 64) db 0

%macro DECODE_K4_HEAD 2
    R4_V_ALIGNBIT_B32    28, R_VSRC(%1), R_VSRC(%2), R_IMM(12)
    R4_V_ALIGNBIT_B32    30, R_VSRC(%1), R_VSRC(%2), R_IMM(4)
    R4_V_LSHRREV_B32_E32 29, R_IMM(16), 28
    R4_V_BFE_U32         28, R_VSRC(28), R_IMM(12), R_IMM(16)
    R4_V_LSHRREV_B32_E32 30, R_IMM(16), 30
    R4_V_LSHRREV_B32_E32 31, R_IMM(16), %2
    R4_V_MUL_U32_U24_E32 29, 24, 29
    R4_V_MUL_U32_U24_E32 28, 24, 28
    R4_V_MUL_U32_U24_E32 30, 24, 30
    R4_V_MUL_U32_U24_E32 31, 24, 31
    R4_V_SAD_U8          29, R_VSRC(29), R_IMM(0), 25
    R4_V_SAD_U8          28, R_VSRC(28), R_IMM(0), 25
    R4_V_SAD_U8          30, R_VSRC(30), R_IMM(0), 25
    R4_V_SAD_U8          31, R_VSRC(31), R_IMM(0), 25
    R4_V_LSHRREV_B32_E32 29, R_IMM(2), 29
    R4_V_LSHRREV_B32_E32 28, R_IMM(2), 28
    R4_V_LSHRREV_B32_E32 30, R_IMM(2), 30
    R4_V_LSHRREV_B32_E32 31, R_IMM(2), 31
    R4_V_PERM_B32        28, R_VSRC(28), R_VSRC(29), 41
    R4_V_PERM_B32        30, R_VSRC(31), R_VSRC(30), 41
    R4_V_PERM_B32        24, R_VSRC(30), R_VSRC(28), 42

    R4_V_BFE_U32         29, R_VSRC(%2), R_IMM(12), R_IMM(16)
    R4_V_BFE_U32         28, R_VSRC(%2), R_IMM(8),  R_IMM(16)
    R4_V_BFE_U32         30, R_VSRC(%2), R_IMM(4),  R_IMM(16)
    R4_V_AND_B32_E32     31, 46, %2
%endmacro

%macro DECODE_K4_TAIL 0
    R4_V_MUL_U32_U24_E32 29, 24, 29
    R4_V_MUL_U32_U24_E32 28, 24, 28
    R4_V_MUL_U32_U24_E32 30, 24, 30
    R4_V_MUL_U32_U24_E32 31, 24, 31
    R4_V_SAD_U8          29, R_VSRC(29), R_IMM(0), 25
    R4_V_SAD_U8          28, R_VSRC(28), R_IMM(0), 25
    R4_V_SAD_U8          30, R_VSRC(30), R_IMM(0), 25
    R4_V_SAD_U8          31, R_VSRC(31), R_IMM(0), 25
    R4_V_LSHRREV_B32_E32 29, R_IMM(2), 29
    R4_V_LSHRREV_B32_E32 28, R_IMM(2), 28
    R4_V_LSHRREV_B32_E32 30, R_IMM(2), 30
    R4_V_LSHRREV_B32_E32 31, R_IMM(2), 31
    R4_V_PERM_B32        28, R_VSRC(28), R_VSRC(29), 41
    R4_V_PERM_B32        30, R_VSRC(31), R_VSRC(30), 41
    R4_V_PERM_B32        25, R_VSRC(30), R_VSRC(28), 42
%endmacro

%macro FWHT_DPP_SCRATCH 2
    R4_V_LSHLREV_B32_E32 34, R_IMM(%2), 1
%if %2 != 31
    R4_V_AND_B32_E32     34, 44, 34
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

%macro FWHT128_V24_27 0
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
    R4_DS_BPERMUTE_B32   28, 39, 24
    R4_DS_BPERMUTE_B32   29, 39, 25
    R4_DS_BPERMUTE_B32   30, 39, 26
    R4_DS_BPERMUTE_B32   31, 39, 27
    R4_V_LSHLREV_B32_E32 34, R_IMM(27), 1
    R4_V_AND_B32_E32     34, 44, 34
    R4_V_XOR_B32_E32     24, R_VSRC(34), 24
    R4_V_XOR_B32_E32     25, R_VSRC(34), 25
    R4_V_XOR_B32_E32     26, R_VSRC(34), 26
    R4_V_XOR_B32_E32     27, R_VSRC(34), 27
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     24, R_VSRC(28), 24
    R4_V_ADD_F32_E32     25, R_VSRC(29), 25
    R4_V_ADD_F32_E32     26, R_VSRC(30), 26
    R4_V_ADD_F32_E32     27, R_VSRC(31), 27
%endmacro

    ; --- Load kernargs ---
    R4_S_MOV_B32         36, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=trellis, s[8:9]=x_q8, s[10:11]=svh
    R4_S_LOAD_B128       12, 0, 32                  ; s12=N, s13=K, s14=y_stride, s15=n_tok
    R4_S_LOAD_B128       32, 0, 48                  ; s32=nb_mask, s33=nb_shift, s34=kb_per_split, s35=split_out_stride
    R4_S_LOAD_B64        38, 0, 64                  ; s[38:39]=x_amax
    R4_S_WAIT_KMCNT      0

    R4_S_AND_B32         2,  36, 32                 ; s2  = nb
    R4_S_LSHR_B32        36, 36, 33                 ; s36 = split_id
    R4_S_MUL_I32         37, 36, 34                 ; s37 = kb_start

    ; --- Lane & wave geometry ---
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0            ; v2 = wave (0..7)
    R4_V_READFIRSTLANE_B32 16, 2                    ; s16 = wave (0..7)

    ; Advance trellis pointer: (kb_start*8)*k_stride + nb*1024 + wave*128
    R4_S_LSHL_B32        22, 12, R_IMM(3)           ; s22 = k_stride_bytes = N * 8
    R4_S_LSHL_B32        18, 37, R_IMM(3)
    R4_S_MUL_I32         18, 18, 22
    R4_S_LSHL_B32        19, 2,  R_IMM(10)
    R4_S_ADD_CO_U32      18, 18, 19
    R4_S_LSHL_B32        19, 16, R_IMM(7)
    R4_S_ADD_CO_U32      18, 18, 19
    R4_S_ADD_CO_U32      6,  6,  18
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_MOV_B32         17, 34                     ; s17 = kb_per_split

    ; Advance x_q8 pointer: x_q8 + kb_start * 1024
    R4_S_LSHL_B32        18, 37, R_IMM(10)
    R4_S_ADD_CO_U32      8,  8,  18
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    ; Advance x_amax pointer: x_amax + kb_start * 32
    R4_S_LSHL_B32        18, 37, R_IMM(5)
    R4_S_ADD_CO_U32      38, 38, 18
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)

    ; Constants
    R4_S_MOV_B32_LIT     24, 0x00DCD12D             ; EXL3-INT8 mul24
    R4_S_MOV_B32_LIT     25, 515                    ; 3 + (128 << 2)
    R4_S_MOV_B32_LIT     41, 0x00000400             ; perm0
    R4_S_MOV_B32_LIT     42, 0x05040100             ; perm1
    R4_S_MOV_B32_LIT     43, 128                    ; x_q8 kt_sub stride
    R4_S_MOV_B32_LIT     44, 0x80000000             ; FP32 sign bit mask
    R4_S_MOV_B32_LIT     46, 0xFFFF                 ; 16-bit mask

    ; Precompute lane offsets
    R4_V_LSHLREV_B32_E32 3,  R_IMM(2), 1            ; v3 = lane * 4 (trellis b32 off)
    R4_V_LSHLREV_B32_E32 43, R_IMM(3), 1            ; v43 = lane * 8 (svh b64 off)
    R4_V_ADD_NC_U32_E32  4,  R_IMM(31), 1
    R4_V_AND_B32_E32     4,  R_IMM(31), 4
    R4_V_LSHLREV_B32_E32 4,  R_IMM(2), 4            ; v4 = ((lane + 31) & 31) * 4

    ; v5 = WMMA A x_q8 load offset: (lane & 7) * 16 + (lane >> 4) * 8
    R4_V_AND_B32_E32     5,  R_IMM(7), 1
    R4_V_LSHLREV_B32_E32 5,  R_IMM(4), 5
    R4_V_LSHRREV_B32_E32 28, R_IMM(4), 1
    R4_V_LSHLREV_B32_E32 28, R_IMM(3), 28
    R4_V_ADD_NC_U32_E32  5,  R_VSRC(5), 28

    R4_V_XOR_B32_E32     39, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 39, R_IMM(2), 39           ; v39 = (lane ^ 16) * 4
    R4_V_LSHLREV_B32_E32 40, R_IMM(4), 1            ; v40 = lane * 16

    ; Zero 8 outer FP32 accumulators: v8..v15
%assign _r 8
%rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    ; Continuous cross-kb double-buffered prefetch: prime first 2 trellis tiles + Tile 0 bpermute/x_q8!
    R4_GLOBAL_LOAD_B32   47, 3, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   46, 3, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B64   26, 5, 8, 0                ; prime x_q8_0 into v26..v27
    R4_S_ADD_CO_U32      8,  8, 43
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)
    R4_S_WAIT_LOADCNT    2                          ; v47 ready (v46 & x_q8_0 in flight)
    R4_DS_BPERMUTE_B32   6,  4, 47                  ; prime bpermute(v47)

    R4_S_LSHL_B32        29, 17, R_IMM(2)           ; s29 = rem_pairs = kb_per_split * 4
    R4_S_MOV_B32         26, R_IMM(0)

.kb_loop:
    ; Prefetch amax[0..7] into s[48:55] (trellis tiles v47, v46 & x_q8_A ALREADY in flight!)
    R4_S_LOAD_B256       48, 38, 0
    R4_S_ADD_CO_U32      38, 38, R_IMM(32)
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)

    ; Zero inner INT32 WMMA accumulators v16..v23
%assign _r 16
%rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         27, R_IMM(0)               ; kt_pair = 0..3 (8 tiles)

.kt_loop:
    ; --- Tile A (v47, bpermute + x_q8_A ALREADY overlapped with previous WMMA B!) ---
    R4_S_WAIT_DSCNT      0

    DECODE_K4_HEAD       6, 47

    R4_S_CMP_EQ_U32      29, R_IMM(1)
    R4_S_CBRANCH_SCC1    .no_tpf_a
    R4_GLOBAL_LOAD_B32   47, 3, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    DECODE_K4_TAIL
    R4_S_WAIT_LOADCNT    1                          ; v46 & x_q8_A ready! (only next v47 in flight)
    R4_S_BRANCH          .wmma_a
.no_tpf_a:
    DECODE_K4_TAIL
    R4_S_WAIT_LOADCNT    0                          ; v46 & x_q8_A ready!
.wmma_a:
    ; Overlap Tile B's DS_BPERMUTE + x_q8_B load with WMMA A (v46 is ALREADY ready!)
    R4_DS_BPERMUTE_B32   6,  4, 46
    R4_GLOBAL_LOAD_B64   34, 5, 8, 0                ; load x_q8_B into v34..v35
    R4_S_ADD_CO_U32      8,  8, 43
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 16, R_VSRC(26), R_VSRC(24), R_VSRC(16)

    ; --- Tile B (v46, bpermute + x_q8_B overlapped with WMMA A!) ---
    R4_S_WAIT_DSCNT      0

    DECODE_K4_HEAD       6, 46

    R4_S_CMP_EQ_U32      29, R_IMM(1)
    R4_S_CBRANCH_SCC1    .no_tpf_b
    R4_GLOBAL_LOAD_B32   46, 3, 6, 0
    R4_S_ADD_CO_U32      6,  6, 22
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    DECODE_K4_TAIL
    R4_S_WAIT_LOADCNT    1                          ; next v47 & x_q8_B ready!
    ; Overlap next Tile A's DS_BPERMUTE + x_q8_A load with WMMA B!
    R4_DS_BPERMUTE_B32   6,  4, 47
    R4_GLOBAL_LOAD_B64   26, 5, 8, 0                ; load next x_q8_A into v26..v27
    R4_S_ADD_CO_U32      8,  8, 43
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)
    R4_S_BRANCH          .wmma_b
.no_tpf_b:
    DECODE_K4_TAIL
    R4_S_WAIT_LOADCNT    0                          ; x_q8_B ready!
.wmma_b:
    R4_V_WMMA_I32_16X16X16_I8 16, R_VSRC(34), R_VSRC(24), R_VSRC(16)

    R4_S_SUB_CO_U32      29, 29, R_IMM(1)
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, R_IMM(4)
    R4_S_CBRANCH_SCC1    .kt_loop

    ; Dequantize & accumulate 128-K int32 WMMA totals using scalar amax s[48:55]!
    R4_S_WAIT_KMCNT      0
%assign _t 0
%rep 8
    R4_V_CVT_F32_I32_E32 (16 + _t), R_VSRC(16 + _t)
    R4_V_FMAC_F32_E32    (8 + _t),  (48 + _t), (16 + _t)
%assign _t (_t + 1)
%endrep

    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_CMP_LT_U32      26, 17
    R4_S_CBRANCH_SCC1    .kb_loop

    ; ========================================================================
    ; Epilogue 1: Lanes 0..15 hold full K-reduced tok 0..7 in v8..v15 -> 4 KiB LDS
    ; ========================================================================
    R4_V_CMP_GT_U32_E32  R_IMM(16), 1
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .lds_skip

    R4_S_LSHL_B32        23, 16, R_IMM(4)
    R4_V_ADD_NC_U32_E32  29, 23, 1
    R4_V_LSHLREV_B32_E32 29, R_IMM(2), 29

%assign _t 0
%rep 8
    R4_DS_STORE_B32      29, (8 + _t), (_t * 512)
%assign _t (_t + 1)
%endrep

.lds_skip:
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; ========================================================================
    ; Epilogue 2: wave (0..n_tok-1) -> FWHT128 + kOutScale * svh -> y[t]
    ; ========================================================================
    R4_S_CMP_LT_U32      16, 15
    R4_S_CBRANCH_SCC0    .done

    R4_S_LSHL_B32        23, 16, R_IMM(9)
    R4_V_ADD_NC_U32_E32  29, 23, 40
    R4_DS_LOAD_B128      24, 29, 0

    R4_S_LSHL_B32        23, 2, R_IMM(8)
    R4_S_ADD_CO_U32      10, 10, 23
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_GLOBAL_LOAD_B64   16, 43, 10, 0

    R4_S_WAIT_DSCNT      0
    FWHT128_V24_27
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHRREV_B32_E32 18, R_IMM(16), 16
    R4_V_LSHRREV_B32_E32 19, R_IMM(16), 17
    R4_V_CVT_F32_F16_E32 16, R_VSRC(16)
    R4_V_CVT_F32_F16_E32 18, R_VSRC(18)
    R4_V_CVT_F32_F16_E32 17, R_VSRC(17)
    R4_V_CVT_F32_F16_E32 19, R_VSRC(19)

    R4_S_MOV_B32_LIT     30, 0x35DF7F71
    R4_V_MUL_F32_E32     24, 30, 24
    R4_V_MUL_F32_E32     25, 30, 25
    R4_V_MUL_F32_E32     26, 30, 26
    R4_V_MUL_F32_E32     27, 30, 27
    R4_V_MUL_F32_E32     24, R_VSRC(16), 24
    R4_V_MUL_F32_E32     25, R_VSRC(18), 25
    R4_V_MUL_F32_E32     26, R_VSRC(17), 26
    R4_V_MUL_F32_E32     27, R_VSRC(19), 27

    R4_S_MUL_I32         25, 16, 14
    R4_S_LSHL_B32        23, 2,  R_IMM(9)
    R4_S_ADD_CO_U32      25, 25, 23
    R4_S_MUL_I32         23, 36, 35
    R4_S_ADD_CO_U32      25, 25, 23
    R4_S_ADD_CO_U32      4,  4,  25
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_GLOBAL_STORE_B128 40, 24, 4, 0

.done:
    R4_S_ENDPGM
