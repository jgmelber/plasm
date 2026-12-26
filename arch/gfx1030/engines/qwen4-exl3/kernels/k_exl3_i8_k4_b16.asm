; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/kernels/k_exl3_i8_k4_b16.asm - RDNA4 (gfx1201) Fused EXL3-INT8 K=4
; Full-WMMA Dense Trellis Matvec (B = 1..16 via n_tok, ALL 16 rows of
; v_wmma_i32_16x16x16_iu8 live!, mul24 = 0x00DCD12D, fused on-the-fly
; H_128(x * suh) -> INT8 8 KiB double-buffered LDS + FWHT128 + svh + Split-K!)
;
; Key B=16 Full-WMMA layout (zero extra accumulator VGPRs vs B=8!):
;   - v_wmma_i32_16x16x16_iu8 maps C[0..7, col] -> lanes 0..15 (v16..v23)
;     and C[8..15, col] -> lanes 16..31 (v16..v23)!
;   - Each of the 8 waves (w = 0..7) quantizes tok = w and tok = w + 8 into
;     8 KiB double-buffered LDS (buf = 0 or 4096):
;       buf + 0..2047:    qx[kt=0..7][tok=0..15][k=0..15] (256B per kt)
;       buf + 2048..2111: amax[tok=0..15] (64B)
;   - Epilogue 1: all 32 lanes dump v8..v15 -> 8 KiB LDS[16][128] (no EXEC mask!)
;   - Epilogue 2: wave w runs FWHT128 + kOutScale*svh for tok = w and tok = w+8!
;
; Kernarg (80B, identical ABI to k_exl3_i8_k4_b8.asm):
;   +0x00: u64 y_f32            (f32[B, N], stride y_stride_bytes)
;   +0x08: u64 trellis          (u16[K/16, N/16, 64], EXL3-INT8 K=4 layout)
;   +0x10: u64 x_f32            (f32[B, K], unrotated, stride K*4 bytes)
;   +0x18: u64 svh_fp16         (fp16[N])
;   +0x20: u32 N                (multiple of 128)
;   +0x24: u32 K                (multiple of 128)
;   +0x28: u32 y_stride_bytes   (e.g. N*4)
;   +0x2C: u32 n_tok            (1..16)
;   +0x30: u32 nb_mask          ((N/128) - 1)
;   +0x34: u32 nb_shift         (log2(N/128))
;   +0x38: u32 kb_per_split     ((K/128) / split_k)
;   +0x3C: u32 split_out_stride (bytes between splits, 0 if split_k==1)
;   +0x40: u64 suh_fp16         (fp16[K])
;   +0x48: u64 reserved
;
; Launch: block_x = 256, grid_x = (N / 128) * split_k * 256, lds_bytes = 8192
; VGPRs: 48 (v0..v47)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "exl3_isa.inc"

RDNA4_KERNEL_DESC 256, 80, 8192, 48, 0, 0x80
times (256 - 64) db 0

; Decode Quad 0 -> v24 and extract Quad 1 states (v29,v28,v30,v31). After this, v_w0 & v_w1 are dead!
; Uses: s24 = 0x00DCD12D, s25 = 515, s41 = 0x00000400, s42 = 0x05040100, s46 = 0xFFFF
%macro DECODE_K4_HEAD 2             ; v_w0, v_w1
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

; Fast scratch-safe FWHT128 on v24..v27 using v_xor_b32 + v_add_f32_dpp (s44 = 0x80000000)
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

; Quantize v24..v27 (already FWHT128-rotated) -> amax to LDS[v44 + %1], i8x4 to LDS[v42 + %2]
%macro QUANT_STORE_LDS 2            ; amax_off, qx_off
    R4_V_AND_B32_E32     28, 30, 24
    R4_V_AND_B32_E32     29, 30, 25
    R4_V_AND_B32_E32     30, 30, 26
    R4_V_AND_B32_E32     31, 30, 27
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 29
    R4_V_MAX_NUM_F32_E32 30, R_VSRC(30), 31
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 30
    R4_V_MAX_NUM_F32_DPP 28, 28, 28, 0x00B1
    R4_V_MAX_NUM_F32_DPP 28, 28, 28, 0x004E
    R4_V_MAX_NUM_F32_DPP 28, 28, 28, 0x0164
    R4_V_MAX_NUM_F32_DPP 28, 28, 28, 0x0168
    R4_DS_BPERMUTE_B32   29, 39, 28
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 29
    R4_V_MAX_NUM_F32_E32 28, 40, 28                 ; clamp >= 1e-12f

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 23, S_VCC_LO
    R4_DS_STORE_B32      44, 28, %1
    R4_S_MOV_B32         S_EXEC_LO, 23

    R4_V_RCP_F32_E32     29, R_VSRC(28)
    R4_V_MUL_F32_E32     29, 31, 29                 ; inv_scale = 126.999f / amax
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
    R4_V_PERM_B32        30, R_VSRC(25), R_VSRC(24), 41
    R4_V_PERM_B32        31, R_VSRC(27), R_VSRC(26), 41
    R4_V_PERM_B32        30, R_VSRC(31), R_VSRC(30), 42
    R4_DS_STORE_B32      42, 30, %2
%endmacro

    ; --- Load kernargs (Split-K: tgid_x = split_id * (N/128) + nb) ---
    R4_S_MOV_B32         36, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=trellis, s[8:9]=x_f32, s[10:11]=svh
    R4_S_LOAD_B128       12, 0, 32                  ; s12=N, s13=K, s14=y_stride, s15=n_tok
    R4_S_LOAD_B128       32, 0, 48                  ; s32=nb_mask, s33=nb_shift, s34=kb_per_split, s35=split_out_stride
    R4_S_LOAD_B64        38, 0, 64                  ; s[38:39]=suh_fp16
    R4_S_WAIT_KMCNT      0

    R4_S_AND_B32         2,  36, 32                 ; s2  = nb
    R4_S_LSHR_B32        36, 36, 33                 ; s36 = split_id
    R4_S_MUL_I32         37, 36, 34                 ; s37 = kb_start

    ; --- Lane & wave geometry ---
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0            ; v2 = wave (0..7)
    R4_V_READFIRSTLANE_B32 16, 2                    ; s16 = wave (0..7)
    R4_S_ADD_CO_U32      47, 16, R_IMM(8)           ; s47 = wave + 8 (8..15)

    ; Native K=4 trellis [K/16, N/16, 64] u16 (128B per 16x16 tile):
    ;   k_stride_bytes = (N/16)*128 = N*8
    R4_S_LSHL_B32        22, 12, R_IMM(3)           ; s22 = k_stride_bytes = N * 8
    R4_S_LSHL_B32        18, 37, R_IMM(3)           ; kb_start * 8
    R4_S_MUL_I32         18, 18, 22
    R4_S_LSHL_B32        19, 2,  R_IMM(10)          ; nb * 1024
    R4_S_ADD_CO_U32      18, 18, 19
    R4_S_LSHL_B32        19, 16, R_IMM(7)           ; wave * 128
    R4_S_ADD_CO_U32      18, 18, 19
    R4_S_ADD_CO_U32      6,  6,  18
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_MOV_B32         17, 34                     ; s17 = kb_per_split

    ; Advance x_f32 pointers:
    ;   s[8:9]   = x_f32 + wave     * (K * 4) + kb_start * 512
    ;   s[48:49] = x_f32 + (wave+8) * (K * 4) + kb_start * 512
    R4_S_LSHL_B32        20, 13, R_IMM(2)           ; s20 = K * 4
    R4_S_MUL_I32         21, 16, 20
    R4_S_LSHL_B32        18, 37, R_IMM(9)
    R4_S_ADD_CO_U32      21, 21, 18
    R4_S_ADD_CO_U32      8,  8,  21
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_LSHL_B32        21, 20, R_IMM(3)           ; 8 * K * 4
    R4_S_ADD_CO_U32      48, 8,  21
    R4_S_ADD_CO_CI_U32   49, 9,  R_IMM(0)

    ; Advance suh_fp16 pointer: suh_fp16 + kb_start * 256
    R4_S_LSHL_B32        18, 37, R_IMM(8)
    R4_S_ADD_CO_U32      38, 38, 18
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)

    ; Constants (SGPRs)
    R4_S_MOV_B32_LIT     24, 0x00DCD12D             ; EXL3-INT8 mul24
    R4_S_MOV_B32_LIT     25, 515                    ; 3 + (128 << 2) -> direct i8 in low byte!
    R4_S_MOV_B32_LIT     28, 512                    ; x_f32 kb step
    R4_S_MOV_B32_LIT     29, 256                    ; suh_fp16 kb step
    R4_S_MOV_B32_LIT     30, 0x7FFFFFFF             ; abs mask
    R4_S_MOV_B32_LIT     31, 0x42FDFF7D             ; 126.999f
    R4_S_MOV_B32_LIT     40, 0x2B8CBCCC             ; 1e-12f amax clamp
    R4_S_MOV_B32_LIT     41, 0x00000400             ; perm0: [0,0,b0(s0),b0(s1)]
    R4_S_MOV_B32_LIT     42, 0x05040100             ; perm1: [b1(s0),b0(s0),b1(s1),b0(s1)]
    R4_S_MOV_B32_LIT     43, 256                    ; LDS kt_sub stride (16 tok * 16B = 256B!)
    R4_S_MOV_B32_LIT     44, 0x80000000             ; FP32 sign bit mask
    R4_S_MOV_B32_LIT     45, 4096                   ; LDS double-buffer flip mask (0 <-> 4096)
    R4_S_MOV_B32_LIT     46, 0xFFFF                 ; 16-bit mask for st7

    ; Precompute lane offsets
    R4_V_LSHLREV_B32_E32 3,  R_IMM(2), 1            ; v3 = lane * 4 (trellis b32 off)
    R4_V_LSHLREV_B32_E32 43, R_IMM(3), 1            ; v43 = lane * 8 (suh/svh b64 off)
    R4_V_ADD_NC_U32_E32  4,  R_IMM(31), 1
    R4_V_AND_B32_E32     4,  R_IMM(31), 4
    R4_V_LSHLREV_B32_E32 4,  R_IMM(2), 4            ; v4 = ((lane + 31) & 31) * 4 (bpermute w0)

    ; v5 = WMMA A LDS load base: (lane & 15) * 16 + (lane >> 4) * 8 (ALL 16 rows live!)
    R4_V_AND_B32_E32     5,  R_IMM(15), 1
    R4_V_LSHLREV_B32_E32 5,  R_IMM(4), 5            ; (lane & 15) * 16
    R4_V_LSHRREV_B32_E32 28, R_IMM(4), 1            ; k_half (0 or 1)
    R4_V_LSHLREV_B32_E32 29, R_IMM(3), 28           ; k_half * 8
    R4_V_ADD_NC_U32_E32  5,  R_VSRC(5), 29

    ; v45 = LDS amax load addr: k_half * 32 (+ buf via XOR 4096; + 2048/2064 in ds_load)
    R4_V_LSHLREV_B32_E32 45, R_IMM(5), 28           ; 0 for lanes 0..15, 32 for lanes 16..31

    ; v42 = LDS qx store addr (tok = wave): (lane >> 2) * 256 + wave * 16 + (lane & 3) * 4
    ; (tok = wave + 8 uses offset16 = 128!)
    R4_V_LSHRREV_B32_E32 42, R_IMM(2), 1
    R4_V_LSHLREV_B32_E32 42, R_IMM(8), 42           ; (lane >> 2) * 256
    R4_S_LSHL_B32        23, 16, R_IMM(4)           ; wave * 16
    R4_V_ADD_NC_U32_E32  42, 23, 42
    R4_V_AND_B32_E32     28, R_IMM(3), 1
    R4_V_LSHLREV_B32_E32 28, R_IMM(2), 28           ; (lane & 3) * 4
    R4_V_ADD_NC_U32_E32  42, R_VSRC(42), 28

    ; v44 = LDS scale store addr (tok = wave): 2048 + wave * 4
    ; (tok = wave + 8 uses offset16 = 32!)
    R4_S_LSHL_B32        23, 16, R_IMM(2)
    R4_V_MOV_B32_LIT     28, 2048
    R4_V_ADD_NC_U32_E32  44, 23, 28

    R4_V_XOR_B32_E32     39, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 39, R_IMM(2), 39           ; v39 = (lane ^ 16) * 4 (FWHT m=16 & amax red)
    R4_V_LSHLREV_B32_E32 40, R_IMM(4), 1            ; v40 = lane * 16 (x_f32 / y_f32 b128 off)

    ; Zero 8 outer FP32 accumulators: v8..v15 (tok 0..7 in lanes 0..15, tok 8..15 in lanes 16..31)
%assign _r 8
%rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         26, R_IMM(0)

.kb_loop:
    ; Issue first 2 trellis tile prefetches (v47=kt0, v46=kt1) overlapped with 2x FWHT128+quant!
    R4_S_CMP_LT_U32      16, 15
    R4_S_CBRANCH_SCC0    .skip_xh_ld

    ; --- Sub-pass 0: tok = wave (0..7) ---
    R4_GLOBAL_LOAD_B128  24, 40, 8,  0
    R4_GLOBAL_LOAD_B64   28, 43, 38, 0
    R4_GLOBAL_LOAD_B32   47, 3,  6,  0
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_GLOBAL_LOAD_B32   46, 3,  6,  0
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_WAIT_LOADCNT    2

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

    FWHT128_V24_27
    QUANT_STORE_LDS      0, 0

    ; --- Sub-pass 1: tok = wave + 8 (8..15) if wave + 8 < n_tok ---
    R4_S_CMP_LT_U32      47, 15
    R4_S_CBRANCH_SCC0    .after_xh_ld
    R4_GLOBAL_LOAD_B128  24, 40, 48, 0
    R4_GLOBAL_LOAD_B64   28, 43, 38, 0              ; L1 cache hit!
    R4_S_WAIT_LOADCNT    0                          ; wait for x_hi + suh (trellis also ready!)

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

    FWHT128_V24_27
    QUANT_STORE_LDS      32, 128
    R4_S_BRANCH          .after_xh_ld

.skip_xh_ld:
    ; Inactive wave: prefetch first 2 K=4 trellis tiles (v47=kt0, v46=kt1)
    R4_GLOBAL_LOAD_B32   47, 3, 6, 0
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_GLOBAL_LOAD_B32   46, 3, 6, 0
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

.after_xh_ld:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_ADD_CO_U32      8,  8,  28
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      48, 48, 28
    R4_S_ADD_CO_CI_U32   49, 49, R_IMM(0)
    R4_S_ADD_CO_U32      38, 38, 29
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)

    ; Zero inner INT32 WMMA accumulators v16..v23
%assign _r 16
%rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         27, R_IMM(0)               ; kt_pair = 0..3 (2 tiles/iter = 8 tiles)
    R4_V_MOV_B32_E32     41, R_VSRC(5)              ; v41 = WMMA A LDS load addr

.kt_loop:
    ; --- Tile A (v47) ---
    R4_S_WAIT_LOADCNT    1
    R4_DS_BPERMUTE_B32   6, 4, 47
    R4_DS_LOAD_B64       26, 41, 0                  ; load A[tok 0..15, kt_A] in parallel!
    R4_S_WAIT_DSCNT      1

    DECODE_K4_HEAD       6, 47

    R4_S_CMP_LT_U32      27, R_IMM(3)
    R4_S_CBRANCH_SCC0    .no_tpf_a
    R4_GLOBAL_LOAD_B32   47, 3, 6, 0
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
.no_tpf_a:

    DECODE_K4_TAIL
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 16, R_VSRC(26), R_VSRC(24), R_VSRC(16)
    R4_V_ADD_NC_U32_E32  41, 43, 41                 ; v41 += 256

    ; --- Tile B (v46) ---
    R4_S_CMP_LT_U32      27, R_IMM(3)
    R4_S_CBRANCH_SCC0    .wait_b0
    R4_S_WAIT_LOADCNT    1
    R4_S_BRANCH          .wait_b_ok
.wait_b0:
    R4_S_WAIT_LOADCNT    0
.wait_b_ok:
    R4_DS_BPERMUTE_B32   6, 4, 46
    R4_DS_LOAD_B64       26, 41, 0                  ; load A[tok 0..15, kt_B] in parallel!
    R4_S_WAIT_DSCNT      1

    DECODE_K4_HEAD       6, 46

    R4_S_CMP_LT_U32      27, R_IMM(3)
    R4_S_CBRANCH_SCC0    .no_tpf_b
    R4_GLOBAL_LOAD_B32   46, 3, 6, 0
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
.no_tpf_b:

    DECODE_K4_TAIL
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_I8 16, R_VSRC(26), R_VSRC(24), R_VSRC(16)
    R4_V_ADD_NC_U32_E32  41, 43, 41                 ; v41 += 256

    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, R_IMM(4)
    R4_S_CBRANCH_SCC1    .kt_loop

    ; Dequantize & accumulate 128-K int32 WMMA totals into outer FP32 v8..v15
    ; Lanes 0..15 load amax[0..7], lanes 16..31 load amax[8..15] via v45 = buf + k_half*32!
    R4_DS_LOAD_B128      24, 45, 2048
    R4_DS_LOAD_B128      28, 45, 2064
    R4_S_WAIT_DSCNT      0
%assign _t 0
%rep 4
    R4_V_CVT_F32_I32_E32 (16 + _t), R_VSRC(16 + _t)
    R4_V_FMAC_F32_E32    (8 + _t),  R_VSRC(24 + _t), (16 + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 4
    R4_V_CVT_F32_I32_E32 (20 + _t), R_VSRC(20 + _t)
    R4_V_FMAC_F32_E32    (12 + _t), R_VSRC(28 + _t), (20 + _t)
%assign _t (_t + 1)
%endrep

    ; Flip LDS double-buffer (0 <-> 4096)
    R4_V_XOR_B32_E32     5,  45, 5
    R4_V_XOR_B32_E32     42, 45, 42
    R4_V_XOR_B32_E32     44, 45, 44
    R4_V_XOR_B32_E32     45, 45, 45
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_CMP_LT_U32      26, 17
    R4_S_CBRANCH_SCC1    .kb_loop

    R4_S_BARRIER

    ; ========================================================================
    ; Epilogue 1: ALL 32 lanes dump v8..v15 -> 8 KiB LDS[tok * 512 + col * 4]!
    ;   lanes 0..15  -> tok 0..7  (base = 0)
    ;   lanes 16..31 -> tok 8..15 (base = 4096)
    ; ========================================================================
    R4_V_AND_B32_E32     28, R_IMM(15), 1           ; col_in_wave (0..15)
    R4_S_LSHL_B32        23, 16, R_IMM(4)           ; wave * 16
    R4_V_ADD_NC_U32_E32  29, 23, 28                 ; col (0..127)
    R4_V_LSHLREV_B32_E32 29, R_IMM(2), 29           ; col * 4 (0..508)
    R4_V_LSHRREV_B32_E32 28, R_IMM(4), 1            ; tok_half (0 or 1)
    R4_V_LSHLREV_B32_E32 28, R_IMM(12), 28          ; tok_half * 4096
    R4_V_ADD_NC_U32_E32  29, R_VSRC(29), 28

%assign _t 0
%rep 8
    R4_DS_STORE_B32      29, (8 + _t), (_t * 512)
%assign _t (_t + 1)
%endrep

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; ========================================================================
    ; Epilogue 2: wave w (0..7) processes tok = w and tok = w + 8!
    ;   Prefetches svh_fp16 ONCE and reuses scaled svh across both tokens!
    ; ========================================================================
    R4_S_CMP_LT_U32      16, 15
    R4_S_CBRANCH_SCC0    .done

    R4_S_LSHL_B32        23, 16, R_IMM(9)
    R4_V_ADD_NC_U32_E32  20, 23, 40                 ; v20 = wave * 512 + lane * 16 (saved for tok w+8!)
    R4_DS_LOAD_B128      24, 20, 0

    ; Prefetch svh_fp16 BEFORE FWHT128!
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

    ; Premultiply svh by kOutScale = ((1/128) * (4 * 887 / 131072)) / 126.999 = 0x35DF7F71
    R4_S_MOV_B32_LIT     30, 0x35DF7F71
    R4_V_MUL_F32_E32     16, 30, 16
    R4_V_MUL_F32_E32     18, 30, 18
    R4_V_MUL_F32_E32     17, 30, 17
    R4_V_MUL_F32_E32     19, 30, 19

    R4_V_MUL_F32_E32     24, R_VSRC(16), 24
    R4_V_MUL_F32_E32     25, R_VSRC(18), 25
    R4_V_MUL_F32_E32     26, R_VSRC(17), 26
    R4_V_MUL_F32_E32     27, R_VSRC(19), 27

    ; Store y[wave]
    R4_S_MUL_I32         25, 16, 14
    R4_S_LSHL_B32        23, 2,  R_IMM(9)
    R4_S_ADD_CO_U32      25, 25, 23
    R4_S_MUL_I32         23, 36, 35
    R4_S_ADD_CO_U32      25, 25, 23
    R4_S_ADD_CO_U32      4,  4,  25
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_GLOBAL_STORE_B128 40, 24, 4, 0

    ; Second token: tok = wave + 8 (if wave + 8 < n_tok)
    R4_S_CMP_LT_U32      47, 15
    R4_S_CBRANCH_SCC0    .done

    R4_DS_LOAD_B128      24, 20, 4096               ; LDS[(wave+8)*512 + lane*16]
    R4_S_WAIT_DSCNT      0
    FWHT128_V24_27

    R4_V_MUL_F32_E32     24, R_VSRC(16), 24
    R4_V_MUL_F32_E32     25, R_VSRC(18), 25
    R4_V_MUL_F32_E32     26, R_VSRC(17), 26
    R4_V_MUL_F32_E32     27, R_VSRC(19), 27

    ; Advance y pointer by 8 * y_stride
    R4_S_LSHL_B32        23, 14, R_IMM(3)
    R4_S_ADD_CO_U32      4,  4,  23
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_GLOBAL_STORE_B128 40, 24, 4, 0

.done:
    R4_S_ENDPGM
