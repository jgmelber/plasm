; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; drivers/amd_gfx12/rdna4_decode_gfx12.inc - Tuned Bare-Metal RDNA4 Decode
;
; Hand-assembled RDNA4 (gfx1201) Wave32 kernels for ASML v2 Qwen3-0.6B Q8_0:
;   - r4_k_embed_asml       : ASML v2 planar Q8_0 embedding lookup
;   - r4_k_rmsnorm          : Full-vector & per-head RMSNorm (1024B LDS)
;   - r4_k_gemv_q8_asml_4r  : 4-row-per-Wave32 vectorized Q8_0 GEMV
;                             (GLOBAL_LOAD_B128 x, 4x GLOBAL_LOAD_B32 W,
;                              4x S_LOAD_B64 scales, v_bfe_i32 unpack)
;   - r4_k_rope_tbl         : NeoX RoPE via FP64->FP32 cos/sin tables
;   - r4_k_copy_v           : V-cache store
;   - r4_k_attn             : Online-softmax GQA decode attention (1024B LDS)
;   - r4_k_swiglu           : SwiGLU activation
;   - r4_k_argmax_p1 / p2   : 2-stage parallel vocab argmax (128x256 -> 1x128)
; ============================================================================

%include "rdna4_gfx12.inc"

; Local GFX12 GLOBAL_LOAD_B128 macro (verified via llvm-mc --mcpu=gfx1201)
%macro R4_DEC_GLOBAL_LOAD_B128 4    ; vdst, vaddr, saddr, offset
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd ((%1) & 0xFF)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

align 256, db 0
r4_kernels_start:

; ============================================================================
; 1. r4_k_embed_asml - ASML v2 Planar Q8_0 Embedding Lookup -> buf_x
; Kernarg (32B): +0: out, +8: emb, +16: state_ptr ([+0]=tok_id), +24: dim, +28: row_stride
; Launch: grid_x = dim / 32, block_x = 32, RSRC1=0xE00F0000, RSRC2=0x00000084
; ============================================================================
align 256, db 0
r4_k_embed_asml:
    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=emb, s[8:9]=state, s10=dim, s11=stride
    R4_S_WAIT_KMCNT      0
    R4_S_LOAD_B32        12, 8, 0                   ; s12 = tok_id
    R4_S_WAIT_KMCNT      0

    R4_S_MUL_I32         13, 12, 11
    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_LSHL_B32        16, 2, R_IMM(1)
    R4_S_ADD_CO_U32      16, 16, 10
    R4_S_ADD_CO_U32      14, 6, 16
    R4_S_ADD_CO_CI_U32   15, 7, R_IMM(0)

    R4_S_LSHL_B32        17, 2, R_IMM(5)
    R4_S_ADD_CO_U32      6, 6, 17
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_GLOBAL_LOAD_U16   2, 1, 14, 0
    R4_GLOBAL_LOAD_I8    3, 0, 6, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_CVT_F32_F16_E32 2, R_VSRC(2)
    R4_V_CVT_F32_I32_E32 3, R_VSRC(3)
    R4_V_MUL_F32_E32     4, R_VSRC(2), 3

    R4_S_LSHL_B32        18, 2, R_IMM(7)
    R4_S_ADD_CO_U32      4, 4, 18
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 0
    R4_GLOBAL_STORE_B32  5, 4, 4, 0
    R4_S_ENDPGM

; ============================================================================
; 2. r4_k_rmsnorm - Multi-Head / Full-Vector RMSNorm (LDS Tree Reduce)
; Kernarg (32B): +0: out, +8: x, +16: w, +24: dim, +28: eps
; Launch: grid_x = n_heads, block_x = 256, RSRC1=0xE00F0001, RSRC2=0x00010084 (1024B LDS)
; ============================================================================
align 256, db 0
r4_k_rmsnorm:
    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=x, s[8:9]=w, s10=dim, s11=eps
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        12, 10, R_IMM(2)
    R4_S_MUL_I32         12, 2, 12
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MOV_B32_LIT     13, 256
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_VSRC(0)

.p1_loop:
    R4_V_CMP_GT_U32_E32  10, 2
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p1_exit
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 2
    R4_GLOBAL_LOAD_B32   4, 3, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    1, R_VSRC(4), 4
    R4_V_ADD_NC_U32_E32  2, 13, 2
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BRANCH          .p1_loop
.p1_exit:
    R4_S_MOV_B32         S_EXEC_LO, 14

    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 0
    R4_DS_STORE_B32      5, 1, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32_LIT     15, 128
.red_loop:
    R4_V_CMP_GT_U32_E32  15, 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .red_skip
    R4_V_ADD_NC_U32_E32  6, 15, 0
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_DS_LOAD_B32       7, 6, 0
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 7
    R4_DS_STORE_B32      5, 1, 0
    R4_S_WAIT_DSCNT      0
.red_skip:
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BARRIER
    R4_S_LSHR_B32        15, 15, R_IMM(1)
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .red_loop

    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_DS_LOAD_B32       7, 6, 0
    R4_S_WAIT_DSCNT      0
    R4_V_CVT_F32_U32_E32 8, 10
    R4_V_RCP_F32_E32     8, R_VSRC(8)
    R4_V_MUL_F32_E32     7, R_VSRC(7), 8
    R4_V_ADD_F32_E32     7, 11, 7
    R4_V_RSQ_F32_E32     7, R_VSRC(7)

    R4_V_MOV_B32_E32     2, R_VSRC(0)
.p2_loop:
    R4_V_CMP_GT_U32_E32  10, 2
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p2_exit
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 2
    R4_GLOBAL_LOAD_B32   4, 3, 6, 0
    R4_GLOBAL_LOAD_B32   8, 3, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7
    R4_V_MUL_F32_E32     4, R_VSRC(4), 8
    R4_GLOBAL_STORE_B32  3, 4, 4, 0
    R4_V_ADD_NC_U32_E32  2, 13, 2
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BRANCH          .p2_loop
.p2_exit:
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_ENDPGM

; ============================================================================
; 3. r4_k_gemv_q8_asml_4r - Vectorized 4-Row-Per-Wave32 ASML v2 Q8_0 GEMV
; Computes 4 rows per Wave32: y[row0+r] = dot(W[row0+r], x) + (add_res ? y : 0)
;   - 1 x GLOBAL_LOAD_B128 for x (reused across all 4 rows!)
;   - 4 x GLOBAL_LOAD_B32  for W (128B full-cacheline coalesced per row!)
;   - 4 x S_LOAD_B64       for fp16 scales (4 blocks = 128 elems per iter!)
; Kernarg (40B): +0: y, +8: W, +16: x, +24: M, +28: K (mult of 128), +32: stride, +36: add_res
; Launch: grid_x = M / 4, block_x = 32, RSRC1=0xE00F0003 (32 VGPRs), RSRC2=0x00000084
; ============================================================================
align 256, db 0
r4_k_gemv_q8_asml_4r:
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = wg_id (0..M/4-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x, s10=M, s11=K
    R4_S_LOAD_B64        12, 0, 32                  ; s12=row_stride, s13=add_res
    R4_S_WAIT_KMCNT      0

    ; row0 = wg_id << 2; q_ptr0 = W + row0 * row_stride
    R4_S_LSHL_B32        14, 2, R_IMM(2)            ; s14 = row0
    R4_S_MUL_I32         15, 14, 12                 ; row0 * row_stride
    R4_S_ADD_CO_U32      16, 6, 15
    R4_S_ADD_CO_CI_U32   17, 7, R_IMM(0)            ; s[16:17] = q_ptr0
    R4_S_ADD_CO_U32      18, 16, 12
    R4_S_ADD_CO_CI_U32   19, 17, R_IMM(0)           ; s[18:19] = q_ptr1
    R4_S_ADD_CO_U32      20, 18, 12
    R4_S_ADD_CO_CI_U32   21, 19, R_IMM(0)           ; s[20:21] = q_ptr2
    R4_S_ADD_CO_U32      22, 20, 12
    R4_S_ADD_CO_CI_U32   23, 21, R_IMM(0)           ; s[22:23] = q_ptr3

    ; sc_ptr0..3 = q_ptr0..3 + K
    R4_S_ADD_CO_U32      24, 16, 11
    R4_S_ADD_CO_CI_U32   25, 17, R_IMM(0)           ; s[24:25] = sc_ptr0
    R4_S_ADD_CO_U32      26, 18, 11
    R4_S_ADD_CO_CI_U32   27, 19, R_IMM(0)           ; s[26:27] = sc_ptr1
    R4_S_ADD_CO_U32      28, 20, 11
    R4_S_ADD_CO_CI_U32   29, 21, R_IMM(0)           ; s[28:29] = sc_ptr2
    R4_S_ADD_CO_U32      30, 22, 11
    R4_S_ADD_CO_CI_U32   31, 23, R_IMM(0)           ; s[30:31] = sc_ptr3

    R4_S_LSHR_B32        32, 11, R_IMM(7)           ; s32 = n_chunks = K >> 7
    R4_S_MOV_B32         33, R_IMM(0)               ; s33 = chunk_idx = 0
    R4_S_MOV_B32_LIT     34, 128                    ; W chunk stride (128B)
    R4_S_MOV_B32_LIT     35, 512                    ; x chunk stride (512B)
    R4_S_MOV_B32_LIT     44, 0xFFFF0000             ; lane>=16 mask for sc_hi select

    ; Precompute lane offsets: v1 = lane*4 (W), v2 = lane*16 (x), v3 = (lane&8)<<1 (0 or 16)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0
    R4_V_AND_B32_E32     3, R_IMM(8), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(1), 3

    ; Zero 4 row accumulators v4..v7
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)

.chunk_lp:
    ; Issue 4 scalar scale loads (64-bit = 4 fp16 scales each) + 1x128b x + 4x32b W in flight!
    R4_S_LOAD_B64        36, 24, 0                  ; s[36:37] = sc0
    R4_S_LOAD_B64        38, 26, 0                  ; s[38:39] = sc1
    R4_S_LOAD_B64        40, 28, 0                  ; s[40:41] = sc2
    R4_S_LOAD_B64        42, 30, 0                  ; s[42:43] = sc3
    R4_DEC_GLOBAL_LOAD_B128 8,  2, 8,  0            ; v[8:11] = x[0..3]
    R4_GLOBAL_LOAD_B32   12, 1, 16, 0               ; v12 = W0 int8x4
    R4_GLOBAL_LOAD_B32   13, 1, 18, 0               ; v13 = W1 int8x4
    R4_GLOBAL_LOAD_B32   14, 1, 20, 0               ; v14 = W2 int8x4
    R4_GLOBAL_LOAD_B32   15, 1, 22, 0               ; v15 = W3 int8x4
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0

    ; Unpack & accumulate all 4 rows reusing v[8:11] (x0..x3)
    R4_S_MOV_B32         S_VCC_LO, 44               ; vcc_lo = 0xFFFF0000 (lanes 16..31)

%assign _r 0
%rep 4
    ; Select per-lane fp16 scale for row _r: s[36+_r*2] (lanes 0..15) / s[37+_r*2] (lanes 16..31)
    R4_V_MOV_B32_E32     21, (37 + _r*2)
    R4_V_CNDMASK_B32_E32 20, (36 + _r*2), 21
    R4_V_LSHRREV_B32_E32 20, R_VSRC(3), 20
    R4_V_CVT_F32_F16_E32 20, R_VSRC(20)

    ; dot4 = q0*x0 + q1*x1 + q2*x2 + q3*x3
    R4_V_BFE_I32         16, R_VSRC(12 + _r), R_IMM(0),  R_IMM(8)
    R4_V_CVT_F32_I32_E32 16, R_VSRC(16)
    R4_V_MUL_F32_E32     17, R_VSRC(16), 8

    R4_V_BFE_I32         16, R_VSRC(12 + _r), R_IMM(8),  R_IMM(8)
    R4_V_CVT_F32_I32_E32 16, R_VSRC(16)
    R4_V_FMAC_F32_E32    17, R_VSRC(16), 9

    R4_V_BFE_I32         16, R_VSRC(12 + _r), R_IMM(16), R_IMM(8)
    R4_V_CVT_F32_I32_E32 16, R_VSRC(16)
    R4_V_FMAC_F32_E32    17, R_VSRC(16), 10

    R4_V_BFE_I32         16, R_VSRC(12 + _r), R_IMM(24), R_IMM(8)
    R4_V_CVT_F32_I32_E32 16, R_VSRC(16)
    R4_V_FMAC_F32_E32    17, R_VSRC(16), 11

    ; acc[_r] += scale * dot4
    R4_V_FMAC_F32_E32    (4 + _r), R_VSRC(20), 17
%assign _r (_r + 1)
%endrep

    ; Advance pointers: q_ptr0..3 += 128, sc_ptr0..3 += 8, x += 512
    R4_S_ADD_CO_U32      16, 16, 34
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 34
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, 34
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 34
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)

    R4_S_ADD_CO_U32      24, 24, R_IMM(8)
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, R_IMM(8)
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, R_IMM(8)
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, R_IMM(8)
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)

    R4_S_ADD_CO_U32      8,  8,  35
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    R4_S_ADD_CO_U32      33, 33, R_IMM(1)
    R4_S_CMP_LT_U32      33, 32
    R4_S_CBRANCH_SCC1    .chunk_lp

    ; Wave32 butterfly reduction for all 4 accumulators v4..v7 (5 stages)
%assign _stride 16
%rep 5
    R4_V_XOR_B32_E32     18, R_IMM(_stride), 0
    R4_V_LSHLREV_B32_E32 18, R_IMM(2), 18
    R4_DS_BPERMUTE_B32   19, 18, 4
    R4_DS_BPERMUTE_B32   20, 18, 5
    R4_DS_BPERMUTE_B32   21, 18, 6
    R4_DS_BPERMUTE_B32   22, 18, 7
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 19
    R4_V_ADD_F32_E32     5, R_VSRC(5), 20
    R4_V_ADD_F32_E32     6, R_VSRC(6), 21
    R4_V_ADD_F32_E32     7, R_VSRC(7), 22
%assign _stride (_stride >> 1)
%endrep

    ; Lane 0 stores y[row0 + 0..3] (optionally adding existing y[row0 + 0..3])
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 15, S_VCC_LO
    R4_S_LSHL_B32        14, 14, R_IMM(2)           ; row0 * 4
    R4_S_ADD_CO_U32      4, 4, 14
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     18, R_IMM(0)
    R4_S_CMP_EQ_U32      13, R_IMM(0)
    R4_S_CBRANCH_SCC1    .store_only
    R4_DEC_GLOBAL_LOAD_B128 19, 18, 4, 0            ; v[19:22] = y[row0..row0+3]
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 19
    R4_V_ADD_F32_E32     5, R_VSRC(5), 20
    R4_V_ADD_F32_E32     6, R_VSRC(6), 21
    R4_V_ADD_F32_E32     7, R_VSRC(7), 22
.store_only:
    R4_GLOBAL_STORE_B32  18, 4, 4, 0
    R4_GLOBAL_STORE_B32  18, 5, 4, 4
    R4_GLOBAL_STORE_B32  18, 6, 4, 8
    R4_GLOBAL_STORE_B32  18, 7, 4, 12
    R4_S_ENDPGM

; ============================================================================
; 4. r4_k_rope_tbl - NeoX Half-Split RoPE via Precomputed FP64->FP32 cos/sin
; Kernarg (52B): +0: dst, +8: src, +16: cos_tbl, +24: sin_tbl, +32: state_ptr,
;                +40: head_dim, +44: n_heads, +48: write_kv
; Launch: grid_x = n_heads, block_x = 64, RSRC1=0xE00F0001, RSRC2=0x00000084
; ============================================================================
align 256, db 0
r4_k_rope_tbl:
    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B128       12, 0, 32
    R4_S_LOAD_B32        16, 0, 48
    R4_S_WAIT_KMCNT      0
    R4_S_LOAD_B32        17, 12, 4                  ; s17 = pos
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        18, 14, R_IMM(1)
    R4_S_LSHL_B32        19, 18, R_IMM(2)
    R4_S_LSHL_B32        20, 14, R_IMM(2)

    R4_S_MUL_I32         21, 17, 19
    R4_S_ADD_CO_U32      8, 8, 21
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_kv_off
    R4_S_MUL_I32         22, 15, 20
    R4_S_MUL_I32         22, 17, 22
    R4_S_ADD_CO_U32      4, 4, 22
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
.no_kv_off:

    R4_S_MUL_I32         23, 2, 20
    R4_S_ADD_CO_U32      4, 4, 23
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 23
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0
    R4_V_ADD_NC_U32_E32  2, 19, 1

    R4_GLOBAL_LOAD_B32   3, 1, 6, 0
    R4_GLOBAL_LOAD_B32   4, 2, 6, 0
    R4_GLOBAL_LOAD_B32   5, 1, 8, 0
    R4_GLOBAL_LOAD_B32   6, 1, 10, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     7, R_VSRC(3), 5
    R4_V_MUL_F32_E32     8, R_VSRC(4), 6
    R4_V_SUB_F32_E32     7, R_VSRC(7), 8

    R4_V_MUL_F32_E32     8, R_VSRC(3), 6
    R4_V_FMAC_F32_E32    8, R_VSRC(4), 5

    R4_GLOBAL_STORE_B32  1, 7, 4, 0
    R4_GLOBAL_STORE_B32  2, 8, 4, 0
    R4_S_ENDPGM

; ============================================================================
; 5. r4_k_copy_v - Copy V vector into Token-Major V Cache at [state+4] (pos)
; Kernarg (32B): +0: v_cache, +8: v_src, +16: state_ptr, +24: kv_dim
; Launch: grid_x = kv_dim / 256, block_x = 256, RSRC1=0xE00F0000, RSRC2=0x00000084
; ============================================================================
align 256, db 0
r4_k_copy_v:
    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0
    R4_S_WAIT_KMCNT      0
    R4_S_LOAD_B32        11, 8, 4
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        12, 10, R_IMM(2)
    R4_S_MUL_I32         12, 11, 12
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_LSHL_B32        13, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 13, 0
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 1
    R4_GLOBAL_LOAD_B32   2, 1, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B32  1, 2, 4, 0
    R4_S_ENDPGM

; ============================================================================
; 6. r4_k_attn - Online-Softmax GQA Decode Attention (reads pos from state[+4])
; Kernarg (56B): +0: out, +8: Q, +16: K_cache, +24: V_cache, +32: state_ptr,
;                +40: n_kv_heads, +44: head_dim, +48: gqa_shift, +52: scale
; Launch: grid_x = n_heads (16), block_x = 32, RSRC1=0xE00F0002, RSRC2=0x00010084 (1024B LDS)
; ============================================================================
align 256, db 0
r4_k_attn:
    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B128       12, 0, 32
    R4_S_LOAD_B64        16, 0, 48
    R4_S_WAIT_KMCNT      0
    R4_S_LOAD_B32        12, 12, 4
    R4_S_WAIT_KMCNT      0
    R4_S_ADD_CO_U32      12, 12, R_IMM(1)

    R4_S_LSHL_B32        18, 15, R_IMM(2)
    R4_S_MUL_I32         19, 14, 18

    R4_S_MUL_I32         20, 2, 18
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_LSHR_B32        21, 2, 16
    R4_S_MUL_I32         21, 21, 18
    R4_S_ADD_CO_U32      8, 8, 21
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_S_MOV_B32         22, R_IMM(0)
.zero_o:
    R4_V_ADD_NC_U32_E32  4, 22, 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_DS_STORE_B32      4, 3, 0
    R4_S_ADD_CO_U32      22, 22, R_IMM(32)
    R4_S_CMP_LT_U32      22, 15
    R4_S_CBRANCH_SCC1    .zero_o
    R4_S_WAIT_DSCNT      0

    R4_V_MOV_B32_LIT     1, 0xF1000000
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_S_MOV_B32         23, R_IMM(0)

.t_loop:
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_S_MOV_B32         22, R_IMM(0)
.dot_loop:
    R4_V_ADD_NC_U32_E32  4, 22, 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_GLOBAL_LOAD_B32   6, 4, 6, 0
    R4_GLOBAL_LOAD_B32   7, 4, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    5, R_VSRC(6), 7
    R4_S_ADD_CO_U32      22, 22, R_IMM(32)
    R4_S_CMP_LT_U32      22, 15
    R4_S_CBRANCH_SCC1    .dot_loop

%assign _stride 16
%rep 5
    R4_V_XOR_B32_E32     8, R_IMM(_stride), 0
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 8
    R4_DS_BPERMUTE_B32   9, 8, 5
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
%assign _stride (_stride >> 1)
%endrep

    R4_V_MUL_F32_E32     5, 17, 5
    R4_V_MAX_NUM_F32_E32 6, R_VSRC(1), 5
    R4_V_SUB_F32_E32     7, R_VSRC(1), 6
    R4_V_MUL_F32_LIT     7, 0x3FB8AA3B, 7
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_SUB_F32_E32     8, R_VSRC(5), 6
    R4_V_MUL_F32_LIT     8, 0x3FB8AA3B, 8
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 7
    R4_V_ADD_F32_E32     2, R_VSRC(2), 8
    R4_V_MOV_B32_E32     1, R_VSRC(6)

    R4_S_MOV_B32         22, R_IMM(0)
.v_loop:
    R4_V_ADD_NC_U32_E32  4, 22, 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_DS_LOAD_B32       9, 4, 0
    R4_GLOBAL_LOAD_B32   10, 4, 10, 0
    R4_S_WAIT_LOADCNT_DSCNT 0
    R4_V_MUL_F32_E32     9, R_VSRC(9), 7
    R4_V_FMAC_F32_E32    9, R_VSRC(8), 10
    R4_DS_STORE_B32      4, 9, 0
    R4_S_WAIT_DSCNT      0
    R4_S_ADD_CO_U32      22, 22, R_IMM(32)
    R4_S_CMP_LT_U32      22, 15
    R4_S_CBRANCH_SCC1    .v_loop

    R4_S_ADD_CO_U32      8, 8, 19
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 19
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_ADD_CO_U32      23, 23, R_IMM(1)
    R4_S_CMP_LT_U32      23, 12
    R4_S_CBRANCH_SCC1    .t_loop

    R4_V_RCP_F32_E32     2, R_VSRC(2)
    R4_S_MOV_B32         22, R_IMM(0)
.out_loop:
    R4_V_ADD_NC_U32_E32  4, 22, 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_DS_LOAD_B32       9, 4, 0
    R4_S_WAIT_DSCNT      0
    R4_V_MUL_F32_E32     9, R_VSRC(9), 2
    R4_GLOBAL_STORE_B32  4, 9, 4, 0
    R4_S_ADD_CO_U32      22, 22, R_IMM(32)
    R4_S_CMP_LT_U32      22, 15
    R4_S_CBRANCH_SCC1    .out_loop
    R4_S_ENDPGM

; ============================================================================
; 7. r4_k_swiglu - SwiGLU Activation: out[i] = silu(gate[i]) * up[i]
; Kernarg (32B): +0: out, +8: gate, +16: up, +24: N
; Launch: grid_x = (N+255)/256, block_x = 256, RSRC1=0xE00F0000, RSRC2=0x00000084
; ============================================================================
align 256, db 0
r4_k_swiglu:
    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        12, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 12, 0
    R4_V_CMP_GT_U32_E32  10, 1
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1
    R4_GLOBAL_LOAD_B32   3, 2, 6, 0
    R4_GLOBAL_LOAD_B32   4, 2, 8, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_LIT     5, 0xBFB8AA3B, 3
    R4_V_EXP_F32_E32     5, R_VSRC(5)
    R4_V_ADD_F32_E32     5, R_F1, 5
    R4_V_RCP_F32_E32     5, R_VSRC(5)
    R4_V_MUL_F32_E32     3, R_VSRC(3), 5
    R4_V_MUL_F32_E32     3, R_VSRC(3), 4
    R4_GLOBAL_STORE_B32  2, 3, 4, 0
.done:
    R4_S_ENDPGM

; ============================================================================
; 8a. r4_k_argmax_p1 - Stage 1 Parallel Vocab Argmax (128 workgroups x 256)
; Kernarg (24B): +0: scratch (128 x {f32 val, u32 idx}), +8: logits, +16: V
; Launch: grid_x = 128, block_x = 256, RSRC1=0xE00F0001, RSRC2=0x00020084 (2048B LDS)
; ============================================================================
align 256, db 0
r4_k_argmax_p1:
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = wg_id (0..127)
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=scratch, s[6:7]=logits
    R4_S_LOAD_B32        8, 0, 16                   ; s8=V
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     13, 32768                  ; stride = 128 * 256
    R4_S_LSHL_B32        12, 2, R_IMM(8)            ; wg_id * 256
    R4_V_MOV_B32_LIT     1, 0xF1000000
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_ADD_NC_U32_E32  3, 12, 0                   ; idx = wg_id * 256 + tid

.scan_loop:
    R4_V_CMP_GT_U32_E32  8, 3
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .scan_exit
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 3
    R4_GLOBAL_LOAD_B32   5, 4, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_GT_F32_E32  R_VSRC(5), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 5
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 3
    R4_V_ADD_NC_U32_E32  3, 13, 3
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BRANCH          .scan_loop
.scan_exit:
    R4_S_MOV_B32         S_EXEC_LO, 14

    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 0
    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32_LIT     15, 128
.red_loop:
    R4_V_CMP_GT_U32_E32  15, 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .red_skip
    R4_V_ADD_NC_U32_E32  7, 15, 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(8), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 8
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 9
    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_S_WAIT_DSCNT      0
.red_skip:
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BARRIER
    R4_S_LSHR_B32        15, 15, R_IMM(1)
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .red_loop

    ; Thread 0 writes scratch[wg_id * 8 + {0, 4}] = {best_val, best_idx}
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        16, 2, R_IMM(3)            ; wg_id * 8
    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_GLOBAL_STORE_B32  7, 1, 4, 0
    R4_GLOBAL_STORE_B32  7, 2, 4, 4
    R4_S_ENDPGM

; ============================================================================
; 8b. r4_k_argmax_p2 - Stage 2 Final Reduction (1 workgroup x 128) -> state[+8]
; Kernarg (16B): +0: state_ptr, +8: scratch (128 x {f32 val, u32 idx})
; Launch: grid_x = 1, block_x = 128, RSRC1=0xE00F0001, RSRC2=0x00010084 (1024B LDS)
; ============================================================================
align 256, db 0
r4_k_argmax_p2:
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=state_ptr, s[6:7]=scratch
    R4_S_WAIT_KMCNT      0

    R4_V_LSHLREV_B32_E32 3, R_IMM(3), 0             ; tid * 8
    R4_GLOBAL_LOAD_B32   1, 3, 6, 0                 ; v1 = val[tid]
    R4_GLOBAL_LOAD_B32   2, 3, 6, 4                 ; v2 = idx[tid]
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 0             ; tid * 4
    R4_DS_STORE_B32      6, 1, 0                    ; LDS[0..511] = vals
    R4_DS_STORE_B32      6, 2, 512                  ; LDS[512..1023] = idxs
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32_LIT     15, 64
.red_loop:
    R4_V_CMP_GT_U32_E32  15, 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .red_skip
    R4_V_ADD_NC_U32_E32  7, 15, 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 512
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(8), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 8
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 9
    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 512
    R4_S_WAIT_DSCNT      0
.red_skip:
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BARRIER
    R4_S_LSHR_B32        15, 15, R_IMM(1)
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .red_loop

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_V_MOV_B32_E32     7, R_IMM(8)                ; offset +8 in state_ptr
    R4_GLOBAL_STORE_B32  7, 2, 4, 0
    R4_S_ENDPGM

align 256, db 0
r4_kernels_end:
R4_KERNELS_SIZE equ (r4_kernels_end - r4_kernels_start)
