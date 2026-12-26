; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_gemm_mxfp8_bf16.asm - Large-Chunk (M=1..1024) OCP MXFP8 W8A16 GEMM
;
; Builds two <4096 B binaries from one source:
;   1. k_gemm_mxfp8_bf16.bin  (default): Linear single or grouped Q/K/V/IQ/IK, O, down
;   2. k_gemm_mxfp8_swiglu.bin (-DSWIGLU): Fused Gate + Up + SwiGLU-OAI (dense/shared MLP)
;
;   - OCP MXFP8 weights: W F8_E4M3 [N, K], S U8 E8M0 [N, K/32]
;   - Input x: BF16 [M, K], FP32 WMMA accumulation (v_wmma_f32_16x16x32_bf16), BF16 output
;   - Unpacks 8 FP8 weights at a time via v_cvt_scale_pk8_bf16_fp8 with scale_sel:0
;     and replicated [s,s,s,s] scale byte (v_perm_b32). Lanes L and L+16 share column L
;     (same 32-element scale block, scale_sel:0).
;   - Tiling: block_x = 128 (2x2 waves -> M_TILE=64, N_TILE=64, K_STEP=32), lds = 6400 B.
;     Reads each 64x32 weight tile ONCE from HBM per 64 rows; tail rows (>= M) zero-padded.
;
; Linear Kernarg (48 B):
;   ProjDesc (32 B): {u64 y, u64 W, u64 S, u32 N, u32 y_stride_bytes}
;   +0x00: u64 projs, +0x08: u64 x
;   +0x10: u32 M, +0x14: u32 K, +0x18: u32 x_stride_bytes, +0x1C: u32 n_projs
;   +0x20: u32 total_n_tiles, +0x24: u32 flags (0=BF16 store), +0x28: u64 pad
;   Grid: block_x = 128, lds = 6400, grid_x = ceil(M / 64) * total_n_tiles * 128
;
; SwiGLU Kernarg (-DSWIGLU, 72 B, desc 80 B):
;   +0x00: u64 out, +0x08: u64 W_gate, +0x10: u64 S_gate
;   +0x18: u64 W_up, +0x20: u64 S_up, +0x28: u64 x
;   +0x30: u32 M, +0x34: u32 N, +0x38: u32 K
;   +0x3C: u32 out_stride_bytes, +0x40: u32 x_stride_bytes, +0x44: u32 pad
;   Grid: block_x = 128, lds = 6400, grid_x = ceil(M / 64) * (N / 64) * 128
; ============================================================================
bits 64
%include "kernels/chunk_attention.inc"

; v_cvt_scale_pk8_bf16_fp8 vdst[0:3], vsrc_fp8[0:1], v_scale_rep scale_sel:0
; Verified via llvm-mc -mcpu=gfx1250: [0x50,0x00,0xa9,0xd6, 0x20,0x31,0x02,0x02]
%macro UNPACK8_FP8 3 ; vdst, vsrc_pair, vscale_rep
    dd (0xD6A90000 | ((%1) & 0xFF))
    dd (0x02020100 | ((%2) & 0xFF) | (((%3) & 0xFF) << 9))
%endmacro

; Cooperatively load 64x32 FP8 W tile + 64 E8M0 scales into LDS [4096..6399],
; then each wave loads its two 16x32 FP8 subtiles, unpacks to BF16, and runs 4 WMMAs.
; Uses v[104:113] for staging (disjoint from A v[72:87] and accumulators v[8:71]).
%macro LOAD_W_AND_WMMA4 3 ; s_W_pair, s_S_pair, c_base (8 for linear/gate, 40 for up)
    ; 128 threads load 64 cols x 32 FP8 = 2048 B (16 B/thread) into v[104:107]
    R4_GLOBAL_LOAD_B128  104, 6, %1, 0
    ; Threads 0..63 load 64 E8M0 scale bytes into v108
    R4_V_CMP_GT_U32_E32  R_IMM(64), 0
    R4_S_AND_SAVEEXEC_B32 46, S_VCC_LO
    R4_GLOBAL_LOAD_U8    108, 117, %2, 0
    R4_S_MOV_B32         S_EXEC_LO, 46
    R4_S_WAIT_LOADCNT    0

    ; Store W tile to LDS[4096..6143]
    R4_DS_STORE_B128     115, 104, 4096
    ; Replicate scale byte [s,s,s,s] and store as u32 to LDS[6144 + tid*4]
    R4_V_CMP_GT_U32_E32  R_IMM(64), 0
    R4_S_AND_SAVEEXEC_B32 46, S_VCC_LO
    R4_V_PERM_B32        108, R_VSRC(108), R_VSRC(108), R_IMM(0)
    R4_DS_STORE_B32      116, 108, 6144
    R4_S_MOV_B32         S_EXEC_LO, 46
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Each wave loads its two 16x32 FP8 subtiles + replicated scales from LDS:
    ;   n_sub=0 -> W_raw0 v[104:107], S_rep0 v112
    ;   n_sub=1 -> W_raw1 v[108:111], S_rep1 v113
    R4_DS_LOAD_B128      104, 4, 4096
    R4_DS_LOAD_B128      108, 4, (4096 + 512)
    R4_DS_LOAD_B32       112, 5, 6144
    R4_DS_LOAD_B32       113, 5, (6144 + 64)
    R4_S_WAIT_DSCNT      0

    ; Unpack 16 FP8 -> 16 BF16 per lane (lanes L and L+16 share column L's scale!)
    UNPACK8_FP8          88,  104, 112
    UNPACK8_FP8          92,  106, 112
    UNPACK8_FP8          96,  108, 113
    UNPACK8_FP8          100, 110, 113

    ; 4 independent WMMAs: (A0, A1) x (B0, B1)
    G1250_V_WMMA_F32_16X16X32_BF16 (%3),      72, 88, (%3)
    G1250_V_WMMA_F32_16X16X32_BF16 ((%3)+8),  72, 96, ((%3)+8)
    G1250_V_WMMA_F32_16X16X32_BF16 ((%3)+16), 80, 88, ((%3)+16)
    G1250_V_WMMA_F32_16X16X32_BF16 ((%3)+24), 80, 96, ((%3)+24)
    G1250_WMMA_WAIT_VNOP 1
    R4_S_BARRIER
%endmacro

%ifdef SWIGLU
GFX1250_KERNEL_DESC 256, 80, 6400, 120, 0, 0x80
%else
GFX1250_KERNEL_DESC 256, 48, 6400, 120, 0, 0x80
%endif
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid

%ifdef SWIGLU
    ; SwiGLU kernarg (72 B):
    ;   s[4:5]=out, s[6:7]=Wg, s[8:9]=Sg, s[10:11]=Wu, s[12:13]=Su, s[14:15]=x
    ;   s16=M, s17=N, s18=K, s19=out_stride_b, s20=x_stride_b
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B64        20, 0, 64
    R4_S_WAIT_KMCNT      0
    R4_S_LSHR_B32        22, 17, R_IMM(6)           ; s22 = total_n_tiles = N / 64
    ; n_mtiles (s23) = ceil(M / 64)
    R4_S_ADD_CO_U32      23, 16, R_IMM(63)
    R4_S_LSHR_B32        23, 23, R_IMM(6)
    CHUNK_UDIV_MOD         2, 23, 24, 25, 26, 2, 3    ; s24 = n_tile, s25 = m_tile
    R4_S_CMP_LT_U32      24, 22
    R4_S_CBRANCH_SCC1    .tile_ok
    R4_S_ENDPGM
.tile_ok:
    R4_S_LSHL_B32        26, 25, R_IMM(6)           ; s26 = m_base = m_tile * 64
    R4_S_LSHL_B32        27, 24, R_IMM(6)           ; s27 = n_base = n_tile * 64
    ; Advance Wg/Wu by n_base * K; Sg/Su by n_base * (K/32)
    CHUNK_ADD_MUL_U64      6,  27, 18, 28, 29
    CHUNK_ADD_MUL_U64      10, 27, 18, 28, 29
    R4_S_LSHR_B32        30, 18, R_IMM(5)           ; s30 = K / 32 (scale row stride)
    CHUNK_ADD_MUL_U64      8,  27, 30, 28, 29
    CHUNK_ADD_MUL_U64      12, 27, 30, 28, 29
    ; Unified aliases: s[4:5]=y, s[6:7]=W, s[8:9]=S, s[14:15]=x, s16=M, s18=K, s19=y_stride, s20=x_stride
%else
    ; Linear kernarg (48 B):
    ;   s[4:5]=projs, s[6:7]=x, s8=M, s9=K, s10=x_stride_b, s11=n_projs, s12=total_n_tiles, s13=flags
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B128       12, 0, 32
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         14, 6                      ; s[14:15] = x
    R4_S_MOV_B32         15, 7
    R4_S_MOV_B32         16, 8                      ; s16 = M
    R4_S_MOV_B32         18, 9                      ; s18 = K
    R4_S_MOV_B32         20, 10                     ; s20 = x_stride_b

    ; n_mtiles (s23) = ceil(M / 64)
    R4_S_ADD_CO_U32      23, 16, R_IMM(63)
    R4_S_LSHR_B32        23, 23, R_IMM(6)
    CHUNK_UDIV_MOD         2, 23, 24, 25, 26, 2, 3    ; s24 = global_n_tile, s25 = m_tile
    R4_S_CMP_LT_U32      24, 12
    R4_S_CBRANCH_SCC1    .tile_ok
    R4_S_ENDPGM
.tile_ok:
    ; Walk ProjDesc[0..n_projs-1] (32 B each: {u64 y, W, S; u32 N, y_stride})
    R4_S_MOV_B32         28, 4                      ; s[28:29] = cur ProjDesc ptr
    R4_S_MOV_B32         29, 5
    R4_S_MOV_B32         31, 11                     ; s31 = remaining projs
    R4_V_MOV_B32_E32     2, R_IMM(0)
.proj_lp:
    R4_GLOBAL_LOAD_B128  4, 2, 28, 0                ; y_lo, y_hi, W_lo, W_hi
    R4_GLOBAL_LOAD_B128  8, 2, 28, 16               ; S_lo, S_hi, N, y_stride
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 17, 10                   ; s17 = N
    R4_S_LSHR_B32        22, 17, R_IMM(6)           ; s22 = N / 64
    R4_S_CMP_LT_U32      24, 22
    R4_S_CBRANCH_SCC1    .proj_found
    R4_S_SUB_CO_U32      24, 24, 22
    R4_S_ADD_CO_U32      28, 28, R_IMM(32)
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_SUB_CO_U32      31, 31, R_IMM(1)
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC0    .proj_lp
    R4_S_ENDPGM
.proj_found:
    R4_V_READFIRSTLANE_B32 4,  4                    ; s[4:5] = y
    R4_V_READFIRSTLANE_B32 5,  5
    R4_V_READFIRSTLANE_B32 6,  6                    ; s[6:7] = W
    R4_V_READFIRSTLANE_B32 7,  7
    R4_V_READFIRSTLANE_B32 8,  8                    ; s[8:9] = S
    R4_V_READFIRSTLANE_B32 9,  9
    R4_V_READFIRSTLANE_B32 19, 11                   ; s19 = y_stride_bytes

    R4_S_LSHL_B32        26, 25, R_IMM(6)           ; s26 = m_base = m_tile * 64
    R4_S_LSHL_B32        27, 24, R_IMM(6)           ; s27 = n_base = local_n_tile * 64
    CHUNK_ADD_MUL_U64      6,  27, 18, 28, 29         ; W += n_base * K
    R4_S_LSHR_B32        30, 18, R_IMM(5)           ; s30 = K / 32
    CHUNK_ADD_MUL_U64      8,  27, 30, 28, 29         ; S += n_base * (K / 32)
%endif

    ; Advance x (s[14:15]) += (u64)m_base * x_stride_b
    CHUNK_ADD_MUL_U64      14, 26, 20, 28, 29

    ; Precompute thread/wave coordinates:
    ;   v0 = tid (0..127)
    ;   s32 = wave (0..3), s33 = wave_m (0..1), s34 = wave_n (0..1)
    ;   v1 = l_col = tid & 15, v2 = l_half = (tid >> 4) & 1
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 32, 1                    ; s32 = wave
    R4_S_LSHR_B32        33, 32, R_IMM(1)           ; s33 = wave_m (0 or 1)
    R4_S_AND_B32         34, 32, R_IMM(1)           ; s34 = wave_n (0 or 1)
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = l_col (0..15)
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0
    R4_V_AND_B32_E32     2, R_IMM(1), 2             ; v2 = l_half (0 or 1)

    ; Cooperative LDS store offsets:
    ;   v114 = tid * 32 (A_lds: 128 x 32 B = 4096 B)
    ;   v115 = tid * 16 (W_lds: 128 x 16 B = 2048 B)
    ;   v116 = tid * 4  (S_lds:  64 x 4 B  =  256 B)
    R4_V_LSHLREV_B32_E32 114, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 115, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 116, R_IMM(2), 0

    ; Cooperative A global load offset (v7) and row index (v118):
    ;   a_row_in_tile = tid >> 1 (0..63), a_half = tid & 1 (0..1)
    ;   v7 = a_row_in_tile * x_stride_b + a_half * 32
    ;   v118 = m_base + a_row_in_tile
    R4_V_LSHRREV_B32_E32 7, R_IMM(1), 0
    R4_V_ADD_NC_U32_E32  118, 26, 7                 ; v118 = a_row
    R4_V_MUL_LO_U32      7, R_VSRC(7), 20
    R4_V_AND_B32_E32     3, R_IMM(1), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 3
    R4_V_ADD_NC_U32_E32  7, R_VSRC(3), 7            ; v7 = A global load byte offset

    ; Cooperative W global load offset (v6) and S global load offset (v117):
    ;   w_col_in_tile = tid >> 1 (0..63), w_half = tid & 1 (0..1)
    ;   v6 = w_col_in_tile * K + w_half * 16
    ;   v117 = tid * (K / 32)  (for threads 0..63)
    R4_V_LSHRREV_B32_E32 6, R_IMM(1), 0
    R4_V_MUL_LO_U32      6, R_VSRC(6), 18
    R4_V_AND_B32_E32     3, R_IMM(1), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 3
    R4_V_ADD_NC_U32_E32  6, R_VSRC(3), 6            ; v6 = W global load byte offset
    R4_V_MUL_LO_U32      117, R_VSRC(0), 30         ; v117 = S global load byte offset

    ; Per-wave LDS read offsets:
    ;   v3 = A_lds read offset for m_sub=0: (wave_m*32 + l_col) * 64 + l_half * 32
    ;        (m_sub=1 is at +1024 B)
    ;   v4 = W_lds read offset for n_sub=0: (wave_n*32 + l_col) * 32 + l_half * 16
    ;        (n_sub=1 is at +512 B)
    ;   v5 = S_lds read offset for n_sub=0: (wave_n*32 + l_col) * 4
    ;        (n_sub=1 is at +64 B)
    R4_S_LSHL_B32        35, 33, R_IMM(5)           ; wave_m * 32
    R4_V_ADD_NC_U32_E32  3, 35, 1                   ; wave_m*32 + l_col
    R4_V_LSHLREV_B32_E32 3, R_IMM(6), 3             ; * 64
    R4_V_LSHLREV_B32_E32 104, R_IMM(5), 2           ; l_half * 32
    R4_V_ADD_NC_U32_E32  3, R_VSRC(104), 3          ; v3 = A_lds off

    R4_S_LSHL_B32        35, 34, R_IMM(5)           ; wave_n * 32
    R4_V_ADD_NC_U32_E32  4, 35, 1                   ; wave_n*32 + l_col
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 4             ; v5 = S_lds off (* 4)
    R4_V_LSHLREV_B32_E32 4, R_IMM(5), 4             ; * 32
    R4_V_LSHLREV_B32_E32 104, R_IMM(4), 2           ; l_half * 16
    R4_V_ADD_NC_U32_E32  4, R_VSRC(104), 4          ; v4 = W_lds off

    ; Zero accumulators: v[8:39] (linear/gate), plus v[40:71] (up if SWIGLU)
%ifdef SWIGLU
    %assign N_ACC 64
%else
    %assign N_ACC 32
%endif
    %assign i 0
    %rep N_ACC
        R4_V_MOV_B32_E32 8+i, R_IMM(0)
        %assign i i+1
    %endrep

    ; K-loop: K / 32 iterations (s36 = remaining K tiles)
    R4_S_LSHR_B32        36, 18, R_IMM(5)

.k_lp:
    ; --- 1. Cooperatively load A (64x32 BF16 = 4096 B) into LDS[0..4095], zeroing tail rows >= M ---
    %assign i 0
    %rep 8
        R4_V_MOV_B32_E32 104+i, R_IMM(0)
        %assign i i+1
    %endrep
    R4_V_CMP_GT_U32_E32  16, 118                    ; VCC = (M > a_row)
    R4_S_AND_SAVEEXEC_B32 46, S_VCC_LO
    R4_GLOBAL_LOAD_B128  104, 7, 14, 0
    R4_GLOBAL_LOAD_B128  108, 7, 14, 16
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 46
    R4_DS_STORE_B128     114, 104, 0
    R4_DS_STORE_B128     114, 108, 16
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Each wave loads A_sub0 -> v[72:79] and A_sub1 -> v[80:87] from LDS
    R4_DS_LOAD_B128      72, 3, 0
    R4_DS_LOAD_B128      76, 3, 16
    R4_DS_LOAD_B128      80, 3, 1024
    R4_DS_LOAD_B128      84, 3, (1024 + 16)
    R4_S_WAIT_DSCNT      0

    ; --- 2. Load W (and gate W) + scales -> LDS -> unpack -> 4 WMMAs ---
    LOAD_W_AND_WMMA4     6, 8, 8

%ifdef SWIGLU
    ; --- 3. Reuse W+S LDS slot for W_up + S_up -> unpack -> 4 WMMAs into v[40:71] ---
    LOAD_W_AND_WMMA4     10, 12, 40
%endif

    ; Advance global pointers for next K_STEP = 32:
    ;   x += 64 B, W += 32 B, S += 1 B
    CHUNK_ADD_U64_U32      14, R_IMM(64)
    CHUNK_ADD_U64_U32      6,  R_IMM(32)
    CHUNK_ADD_U64_U32      8,  R_IMM(1)
%ifdef SWIGLU
    CHUNK_ADD_U64_U32      10, R_IMM(32)
    CHUNK_ADD_U64_U32      12, R_IMM(1)
%endif

    R4_S_SUB_CO_U32      36, 36, R_IMM(1)
    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC0    .k_lp

    ; Explicit BF16 WMMA->VALU hazard separation (4x v_nop) before epilogue
    G1250_WMMA_WAIT_VALU_BF16

    ; --- Epilogue: store 32x32 wave tile directly to y[row, col] (BF16) ---
    ; Advance y (s[4:5]) += (u64)m_base * y_stride + (n_base + wave_n * 32) * 2
    CHUNK_ADD_MUL_U64      4, 26, 19, 28, 29
    R4_S_LSHL_B32        35, 34, R_IMM(5)           ; wave_n * 32
    R4_S_ADD_CO_U32      35, 27, 35                 ; n_base + wave_n * 32
    R4_S_LSHL_B32        35, 35, R_IMM(1)           ; * 2 bytes
    CHUNK_ADD_U64_U32      4, 35

    ; Base row inside 64-row tile for m_sub=0: v104 = wave_m*32 + l_half*8
    ; Global row for bounds check:             v105 = m_base + v104
    ; Byte offset for (m_sub=0, n_sub=0, i=0): v106 = v104 * y_stride + l_col * 2
    R4_S_LSHL_B32        35, 33, R_IMM(5)           ; wave_m * 32
    R4_V_LSHLREV_B32_E32 104, R_IMM(3), 2           ; l_half * 8
    R4_V_ADD_NC_U32_E32  104, 35, 104               ; v104 = row_in_tile (m_sub=0, i=0)
    R4_V_ADD_NC_U32_E32  105, 26, 104               ; v105 = global_row (m_sub=0, i=0)
    R4_V_MUL_LO_U32      106, R_VSRC(104), 19
    R4_V_LSHLREV_B32_E32 107, R_IMM(1), 1           ; l_col * 2
    R4_V_ADD_NC_U32_E32  106, R_VSRC(107), 106      ; v106 = byte offset (m_sub=0, n_sub=0, i=0)

%ifdef SWIGLU
    ; SwiGLU-OAI constants: s40 = +7.0f, s41 = -7.0f, s42 = -1.702 * log2(e)
    R4_S_MOV_B32_LIT     40, 0x40E00000
    R4_S_MOV_B32_LIT     41, 0xC0E00000
    R4_S_MOV_B32_LIT     42, 0xC01D265F
%endif

    ; Helper macro: one SwiGLU-OAI + BF16 store (or linear BF16 store)
%macro EMIT_STORE_ELEM 3 ; c_gate_reg, c_up_reg, n_sub_bytes (0 or 32)
%ifdef SWIGLU
    R4_V_MIN_NUM_F32_E32 110, 40, (%1)
    R4_V_MIN_NUM_F32_E32 111, 40, (%2)
    R4_V_MAX_NUM_F32_E32 111, 41, 111
    R4_V_ADD_F32_E32     111, R_F1, 111
    R4_V_MUL_F32_E32     112, 42, 110
    R4_V_EXP_F32_E32     112, R_VSRC(112)
    R4_V_ADD_F32_E32     112, R_F1, 112
    R4_V_RCP_F32_E32     112, R_VSRC(112)
    R4_V_MUL_F32_E32     110, R_VSRC(110), 112
    R4_V_MUL_F32_E32     110, R_VSRC(110), 111
    BF16_STORE1          109, 110, 4, (%3)
%else
    BF16_STORE1          109, (%1), 4, (%3)
%endif
%endmacro

    ; Store 8 rows for both n_sub=0 (+0 B) and n_sub=1 (+32 B) sharing one row bounds check
%macro STORE_M_PAIR 5 ; cg0, cu0, cg1, cu1, m_sub_rows (0 or 16)
    R4_V_ADD_NC_U32_E32  108, R_IMM(%5), 105        ; v108 = row = global_row + m_sub*16
%if (%5) == 0
    R4_V_MOV_B32_E32     109, R_VSRC(106)
%else
    R4_S_LSHL_B32        37, 19, R_IMM(4)           ; 16 * y_stride
    R4_V_ADD_NC_U32_E32  109, 37, 106
%endif
    %assign %%i 0
    %rep 8
        R4_V_CMP_GT_U32_E32  16, 108                ; VCC = (M > row)
        R4_S_AND_SAVEEXEC_B32 46, S_VCC_LO
        EMIT_STORE_ELEM      ((%1)+%%i), ((%2)+%%i), 0
        EMIT_STORE_ELEM      ((%3)+%%i), ((%4)+%%i), 32
        R4_S_MOV_B32         S_EXEC_LO, 46
        R4_V_ADD_NC_U32_E32  108, R_IMM(1), 108
        R4_V_ADD_NC_U32_E32  109, 19, 109
        %assign %%i %%i+1
    %endrep
%endmacro

    STORE_M_PAIR         8,  40, 16, 48, 0
    STORE_M_PAIR         24, 56, 32, 64, 16

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
