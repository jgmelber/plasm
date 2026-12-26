; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/kernels/k_df_wmma_fp4_b8.asm
; Pure-NASM RDNA4 (gfx1201) Wave32 FP4(g16) -> FP8 E4M3 WMMA GEMM Kernel
;
; Computes Y[B, N] = X[B, K] @ W[N, K]^T for B in 1..16 (optimized for B=8, 16)
; using hardware v_wmma_f32_16x16x16_fp8_fp8 and branchless v_perm_b32 E2M1->FP8
; unpacking on K64-tiled FP4(g16) weights produced by pack_dflash2_fp4.py.
;
; Kernarg (48B):
;   +0x00: u64 Y_f32        (float[B, N], row stride = y_stride bytes)
;   +0x08: u64 W_fp4_k64    (FP4(g16) K64-tiled [N/16, K/64] * 640B)
;   +0x10: u64 X_ptr        (float[B, K] if flags&1==0, uint8 FP8 E4M3 if flags&1==1)
;   +0x18: u32 N            (output cols, multiple of 64)
;   +0x1C: u32 K            (input dims, multiple of 64)
;   +0x20: u32 B            (batch size 1..16, e.g. 8 or 16)
;   +0x24: u32 y_stride     (bytes between Y rows, e.g. N * 4)
;   +0x28: u32 x_stride     (bytes between X rows, e.g. K * 4 for FP32 or K for FP8)
;   +0x2C: u32 flags        (bit 0: 0 = X is FP32 -> on-the-fly v_cvt_pk_fp8_f32,
;                                   1 = X is pre-packed FP8 E4M3 uint8)
;
; Launch:
;   block_x   = 128 (4 Wave32s = 64 output cols / WG)
;   grid_x    = (N / 64) * 128
;   lds_bytes = 1024 (smem_A[16][64] FP8 E4M3)
;   VGPRs     = 56 (v0..v55)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

; --- Additional GFX12 (RDNA4) instruction macros (verified via llvm-mc --mcpu=gfx1201) ---
%macro R4_V_WMMA_F32_16X16X16_FP8_FP8 4     ; vdst, src0, src1, src2
    dd (0xCC464000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_PK_FP8_F32_LO 3             ; vdst[15:0], src0, src1
    dd (0xD7690000 | ((%1) & 0xFF))
    dd (0x02000000 | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_PK_FP8_F32_HI 3             ; vdst[31:16], src0, src1
    dd (0xD7694000 | ((%1) & 0xFF))
    dd (0x02000000 | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_AND_OR_B32 4                    ; vdst, src0, src1, src2
    dd (0xD6570000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_DS_STORE_B64 3                    ; vaddr, vdata(2), offset16
    dd (0xD9340000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B64 3                     ; vdst(2), vaddr, offset16
    dd (0xD9D80000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

; Unpack 8 E2M1 FP4 nibbles in v_w -> 8 FP8 E4M3 bytes in v[26:27] (b_frag[0:1])
; Uses preloaded constants: v34=LUT_HI, v35=LUT_LO, v36=0x07070707, v37=0x80808080,
;                           v38=0x05010400, v39=0x07030602. Clobbers v50..v53.
%macro UNPACK8_FP4_TO_FP8 1                 ; %1 = source VGPR holding 8 nibbles
    R4_V_LSHRREV_B32_E32 50, R_IMM(4), %1                       ; v50 = w >> 4
    ; Low 4 nibbles -> b_frag[0] (v26)
    R4_V_PERM_B32        51, R_VSRC(50), R_VSRC(%1), R_VSRC(38) ; v51 = spread_lo
    R4_V_AND_B32_E32     52, R_VSRC(36), 51                     ; v52 = sel_lo (mags 0..7)
    R4_V_PERM_B32        53, R_VSRC(34), R_VSRC(35), R_VSRC(52) ; v53 = mag_lo
    R4_V_LSHLREV_B32_E32 51, R_IMM(4), 51                       ; v51 = sign bits at bit 7
    R4_V_AND_OR_B32      26, R_VSRC(51), R_VSRC(37), R_VSRC(53) ; v26 = mag_lo | sgn_lo
    ; High 4 nibbles -> b_frag[1] (v27)
    R4_V_PERM_B32        51, R_VSRC(50), R_VSRC(%1), R_VSRC(39) ; v51 = spread_hi
    R4_V_AND_B32_E32     52, R_VSRC(36), 51                     ; v52 = sel_hi
    R4_V_PERM_B32        53, R_VSRC(34), R_VSRC(35), R_VSRC(52) ; v53 = mag_hi
    R4_V_LSHLREV_B32_E32 51, R_IMM(4), 51
    R4_V_AND_OR_B32      27, R_VSRC(51), R_VSRC(37), R_VSRC(53) ; v27 = mag_hi | sgn_hi
%endmacro

; One K=16 WMMA step: loads a_frag from LDS (offset %2), unpacks w (%1), scales by %3/%4
; %1 = w VGPR (28..31), %2 = LDS byte offset (0,16,32,48), %3 = scale VGPR (32 or 33), %4 = hi_half (0 or 1)
%macro WMMA_K16_STEP 4
    R4_DS_LOAD_B64       24, 2, %2                              ; v[24:25] = a_frag[0:1]
    UNPACK8_FP4_TO_FP8   %1                                     ; v[26:27] = b_frag[0:1]
%if %4 == 0
    R4_V_CVT_F32_F16_E32 54, R_VSRC(%3)                         ; v54 = low fp16 scale
%else
    R4_V_LSHRREV_B32_E32 55, R_IMM(16), %3
    R4_V_CVT_F32_F16_E32 54, R_VSRC(55)                         ; v54 = high fp16 scale
%endif
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_F32_16X16X16_FP8_FP8 16, R_VSRC(24), R_VSRC(26), R_IMM(0)
    R4_V_FMAC_F32_E32    8,  R_VSRC(54), 16
    R4_V_FMAC_F32_E32    9,  R_VSRC(54), 17
    R4_V_FMAC_F32_E32    10, R_VSRC(54), 18
    R4_V_FMAC_F32_E32    11, R_VSRC(54), 19
    R4_V_FMAC_F32_E32    12, R_VSRC(54), 20
    R4_V_FMAC_F32_E32    13, R_VSRC(54), 21
    R4_V_FMAC_F32_E32    14, R_VSRC(54), 22
    R4_V_FMAC_F32_E32    15, R_VSRC(54), 23
%endmacro

; 64-byte HSA Kernel Descriptor: entry=256, kernarg=48, lds=1024, vgprs=56, rsrc2=0x80
RDNA4_KERNEL_DESC 256, 48, 1024, 56, 0, 0x80
times (256 - 64) db 0

    ; --- Load kernargs ---
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid_x
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=Y, s[6:7]=W, s[8:9]=X, s10=N, s11=K
    R4_S_LOAD_B128       12, 0, 32                  ; s12=B, s13=y_stride, s14=x_stride, s15=flags
    R4_S_WAIT_KMCNT      0

    ; --- Compute wave_id (0..3) and n_blk = tgid_x * 4 + wave_id ---
    R4_V_LSHRREV_B32_E32 55, R_IMM(5), 0            ; v55 = tid >> 5 (wave 0..3)
    R4_V_READFIRSTLANE_B32 16, 55                   ; s16 = wave_id
    R4_S_LSHL_B32        17, 2, R_IMM(2)            ; s17 = tgid_x * 4
    R4_S_ADD_CO_U32      17, 17, 16                 ; s17 = n_blk (each n_blk = 16 cols)
    R4_S_LSHL_B32        18, 17, R_IMM(4)           ; s18 = n_base = n_blk * 16

    ; --- Advance W_ptr += n_blk * (K / 64) * 640 ---
    R4_S_LSHR_B32        19, 11, R_IMM(6)           ; s19 = k_blks = K / 64
    R4_S_MUL_I32         20, 17, 19                 ; s20 = n_blk * k_blks
    R4_S_MOV_B32_LIT     21, 640                    ; 640 bytes per [16, 64] tile
    R4_S_MUL_I32         20, 20, 21                 ; s20 = byte offset lo (up to 4GB)
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; --- Precompute per-lane addressing ---
    ; v1 = v_lds_st = tid * 8
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0
    ; v50 = lane = tid & 31, v51 = col = lane & 15, v52 = k_half = lane >> 4
    R4_V_AND_B32_E32     50, R_IMM(31), 0
    R4_V_AND_B32_E32     51, R_IMM(15), 50
    R4_V_LSHRREV_B32_E32 52, R_IMM(4), 50
    ; v2 = v_lds_ld = col * 64 + k_half * 8
    R4_V_LSHLREV_B32_E32 2, R_IMM(6), 51
    R4_V_LSHLREV_B32_E32 53, R_IMM(3), 52
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 53
    ; v3 = v_w_off = lane * 16
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 50
    ; v4 = v_s_off = 512 + col * 8
    R4_V_LSHLREV_B32_E32 4, R_IMM(3), 51
    R4_V_MOV_B32_LIT     55, 512
    R4_V_ADD_NC_U32_E32  4, R_VSRC(55), 4
    ; v6 = r_ld = tid >> 3 (0..15), v55 = c_ld = tid & 7 (0..7)
    R4_V_LSHRREV_B32_E32 6, R_IMM(3), 0
    R4_V_AND_B32_E32     55, R_IMM(7), 0
    ; v5 = v_x_off = r_ld * x_stride + c_ld * (32 if FP32 else 8)
    R4_V_MUL_LO_U32      5, R_VSRC(6), 14
    R4_S_AND_B32         22, 15, R_IMM(1)           ; s22 = flags & 1 (0=FP32, 1=FP8)
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC0    .x_off_fp8
    R4_V_LSHLREV_B32_E32 55, R_IMM(5), 55           ; c_ld * 32 (FP32)
    R4_S_MOV_B32_LIT     23, 256                    ; s23 = x_k64_step = 64 * 4 = 256B
    R4_S_BRANCH          .x_off_done
.x_off_fp8:
    R4_V_LSHLREV_B32_E32 55, R_IMM(3), 55           ; c_ld * 8 (FP8)
    R4_S_MOV_B32         23, R_IMM(64)              ; s23 = x_k64_step = 64B
.x_off_done:
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 55

    ; --- Preload FP4->FP8 unpack constants into v34..v39 ---
    R4_V_MOV_B32_LIT     34, 0x4C484440             ; LUT_HI
    R4_V_MOV_B32_LIT     35, 0x3C383000             ; LUT_LO
    R4_V_MOV_B32_LIT     36, 0x07070707             ; mag mask
    R4_V_MOV_B32_LIT     37, 0x80808080             ; sign mask
    R4_V_MOV_B32_LIT     38, 0x05010400             ; perm sel lo 4 nibbles
    R4_V_MOV_B32_LIT     39, 0x07030602             ; perm sel hi 4 nibbles

    ; --- Zero 8 FP32 accumulators v[8:15] ---
    R4_V_MOV_B32_E32     8,  R_IMM(0)
    R4_V_MOV_B32_E32     9,  R_IMM(0)
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_V_MOV_B32_E32     11, R_IMM(0)
    R4_V_MOV_B32_E32     12, R_IMM(0)
    R4_V_MOV_B32_E32     13, R_IMM(0)
    R4_V_MOV_B32_E32     14, R_IMM(0)
    R4_V_MOV_B32_E32     15, R_IMM(0)

    ; --- K loop: s24 = 0 .. k_blks - 1 (s19) ---
    R4_S_MOV_B32         24, R_IMM(0)

.k_loop:
    ; 1. Issue coalesced weight & scale loads for this [16, 64] tile
    R4_GLOBAL_LOAD_B128  28, 3, 6, 0                ; v[28:31] = W_fp4[lane, 0..3]
    R4_GLOBAL_LOAD_B64   32, 4, 6, 0                ; v[32:33] = S_w[col, 0..3]

    ; 2. Cooperative load of X[0..B-1, k0..k0+63] -> LDS smem_A[16][64] FP8
    R4_V_MOV_B32_E32     48, R_IMM(0)
    R4_V_MOV_B32_E32     49, R_IMM(0)
    R4_V_CMP_GT_U32_E32  12, 6                      ; vcc_lo = (B > r_ld) i.e. (r_ld < B)
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .x_load_done

    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC0    .load_x_fp8

    ; FP32 path: load 8 floats (2 x B128) and convert to 8 FP8 E4M3 bytes
    R4_GLOBAL_LOAD_B128  40, 5, 8, 0
    R4_GLOBAL_LOAD_B128  44, 5, 8, 16
    R4_S_WAIT_LOADCNT    0
    R4_V_CVT_PK_FP8_F32_LO 48, R_VSRC(40), R_VSRC(41)
    R4_V_CVT_PK_FP8_F32_HI 48, R_VSRC(42), R_VSRC(43)
    R4_V_CVT_PK_FP8_F32_LO 49, R_VSRC(44), R_VSRC(45)
    R4_V_CVT_PK_FP8_F32_HI 49, R_VSRC(46), R_VSRC(47)
    R4_S_BRANCH          .x_load_done

.load_x_fp8:
    R4_GLOBAL_LOAD_B64   48, 5, 8, 0
    R4_S_WAIT_LOADCNT    0

.x_load_done:
    R4_S_MOV_B32         S_EXEC_LO, 25              ; restore full wave exec
    R4_DS_STORE_B64      1, 48, 0                   ; smem_A[r_ld][c_ld] = v[48:49]
    R4_S_WAIT_LOADCNT    0                          ; ensure W & S loads finished (for waves where exec was 0)
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 3. Four K=16 WMMA steps
    WMMA_K16_STEP        28, 0,  32, 0              ; ks = 0
    WMMA_K16_STEP        29, 16, 32, 1              ; ks = 1
    WMMA_K16_STEP        30, 32, 33, 0              ; ks = 2
    WMMA_K16_STEP        31, 48, 33, 1              ; ks = 3

    R4_S_BARRIER

    ; 4. Advance W_ptr += 640, X_ptr += x_k64_step
    R4_S_ADD_CO_U32      6, 6, 21
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 23
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_ADD_CO_U32      24, 24, R_IMM(1)
    R4_S_CMP_LT_U32      24, 19
    R4_S_CBRANCH_SCC1    .k_loop

    ; --- Epilogue: store C_out[row_base + r, n_col] for row_base + r < B ---
    ; n_col = s18 + (lane & 15), row_base = (lane >> 4) * 8
    R4_V_AND_B32_E32     50, R_IMM(31), 0
    R4_V_AND_B32_E32     51, R_IMM(15), 50          ; col = 0..15
    R4_V_LSHRREV_B32_E32 52, R_IMM(4), 50           ; k_half = 0 or 1
    R4_V_LSHLREV_B32_E32 52, R_IMM(3), 52           ; v52 = row_base = 0 or 8

    ; Y_base_wave = Y + n_base * 4
    R4_S_LSHL_B32        26, 18, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 26
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; v7 = row_base * y_stride + col * 4
    R4_V_MUL_LO_U32      7, R_VSRC(52), 13
    R4_V_LSHLREV_B32_E32 51, R_IMM(2), 51
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 51

%assign _r 0
%rep 8
    R4_V_CMP_GT_U32_E32  12, 52                     ; vcc_lo = (B > row)
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st_%[_r]
    R4_GLOBAL_STORE_B32  7, (8 + _r), 4, 0
.skip_st_%[_r]:
    R4_S_MOV_B32         S_EXEC_LO, 25
%if _r < 7
    R4_V_ADD_NC_U32_E32  52, R_IMM(1), 52           ; row += 1
    R4_V_ADD_NC_U32_E32  7, 13, 7                   ; v7 += y_stride
%endif
%assign _r _r + 1
%endrep

    R4_S_ENDPGM
