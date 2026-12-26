; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; P7S DECODE KERNEL v2: k_cb_gqa_extend_fp8.asm (Agent T's P7X with VT + DPPB + PK, 7e2ce34) built
; with T=1 and without K64 — one 8-token tile per WG, 4 waves (2 q heads x 8 tokens each) share every 32-key K/V chunk
; (+ scales) through a double-buffered LDS tile. Agent T's VT (V^T built once per WG by the loader -> 2x ds_load_b128 per
; d-tile instead of 16x ds_load_b32 + 12 v_perm + 4 ds_bpermute), DPPB (row broadcasts by DPP instead of readlanes) and PK
; (packed FP32 VALU) are bit-exact vs P7X -> same O_part/ml_part bits as the v1 shkv kernel (P7X T=1) and P7F at equal
; n_splits / kps. T=1 loader: every thread is a K-row loader (16 B) AND a V^T loader (4 keys x 4 d, v120..123; v124 V^T
; LDS slot, v125 = 4g, v126 = 4j, v127 V^T address); waves 0 / 1 also load k_scale / v_scale. 128 VGPRs.
; Engine (P7S): block 128, grid n_tiles*kv*n_splits*128, LDS 27680, kernarg = P7F/P7X ABI (unchanged from v1).
%define P7X_NO_K64
;
; Loader skeleton trims (bit-exact: identical addresses -> identical loaded bytes):
;  P7X_FA (default on; -DP7X_NO_FA to disable): fast address path for full 32-key chunks (t + 32 <= U_end: the U_end clamp cannot fire;
;    t is 16-aligned, so key row = chunk offset & 15 and page select = offset >= 16 are thread-invariant). ~-50 VALU per chunk per wave
;    (4 of 5 v_mul_lo gone). T0 (pp4): -13..-18% on c16 shapes, 24/24 shapes bit-identical to the previous kernel, 10/10 deterministic.
;  P7X_PF (default on; -DP7X_NO_PF to disable): prefetch the next chunk's two block-table entries into s78/s79 (NOT s106/s107: those are
;    VCC_LO/HI) at the end of COOP_ISSUE; the next COOP_ISSUE only waits and moves them. T0 (pp5): PFFA2 -9.7..-19.8% (+1.5..3 points over FA alone),
;    24/24 shapes bit-identical, 10/10 deterministic, no GPU faults.
%ifndef P7X_NO_FA
%define P7X_FA
%endif
%ifndef P7X_NO_PF
%define P7X_PF
%endif
%define P7X_T 1
%ifndef P7X_NO_K64
%define P7X_K64
%endif
%ifdef P7X_K64
%define P7X_T 4                                     ; K64 (Agent T): 64-key softmax steps, waves 8-15 load keys 32-63
%endif
%ifndef P7X_T
%define P7X_T 4                                     ; Agent T (PK4): 4 tiles per WG (block 512, LDS 80000); bit-exact vs T=2
%endif
; Default: VTD = P7X_VT + P7X_DPPB (bit-exact vs the pre-VT kernel; x2 T0 -17.5..-18% at
; 2048-row chunks over 16K-200K prefixes). Opt out with -DP7X_NO_VT / -DP7X_NO_DPPB for A/B.
%ifndef P7X_NO_VT
%define P7X_VT
%endif
%ifndef P7X_NO_DPPB
%define P7X_DPPB
%endif
; Agent T (PK4) default: P7X_PK = packed-FP32 VALU (v_pk_mul/add/fma_f32) + QK WMMA C=inline 0; bit-exact (p1: 56/56 EXACT,
; -18% with T=4 at chunk 2048 x 32K-160K). Opt out with -DP7X_NO_PK; -DP7X_T=2 for the 2-tile layout (dispatch must match).
%ifndef P7X_NO_PK
%define P7X_PK
%endif
; P7X_VT: V is stored TRANSPOSED in the shared LDS chunk tile (V^T[d][key], 32 B per d row), built
; once per WG by the cooperative loader (4 keys x 4 d per thread, 4x4 byte transpose with v_perm). Each wave's P.V
; B operand is then 2x ds_load_b128 per d-tile instead of 16x ds_load_b32 + 12 v_perm + 4 ds_bpermute. Same WMMA
; operand bytes in lanes 0-15 (lanes 16-31 meet A = 0), same per-element FMAC order -> bit-exact with P7X.
; ============================================================================
; serving/p7r/k_p7x.asm — P7X: FP8-KV extend attention, {T} prefill tiles per WG share each K/V chunk (Agent P)
;   For full-attention layers. One WG = T consecutive 8-token tiles of ONE request x 1 kv head x 1 split slot;
;   wave w: tile (w >> 2), q-head pair (w & 3) exactly as P7F. Each 32-key chunk (K, V, k/v scales) is loaded
;   from global once per WG into a double-buffered LDS tile (1 barrier per chunk) instead of once per wave.
;   Each wave keeps HEAD's own split range [my_t_start, my_t_end) (per-tile partition) and computes only the
;   chunks inside it, with HEAD's per-lane arithmetic (P7F SWAP+SKIP path). Keys of a shared chunk beyond the
;   group's last token are clamped like HEAD; keys beyond a wave's own t_max_end are causally masked (p = 0).
;   Kernarg = HEAD FP8 ABI + 0x68 kps (P7S) + 0x6C tile_base. Requires is_full_attn = 1.
;   Launch: block_x = T*128, grid_x = ceil(n_x_tiles / T) * kv_heads_pg * n_splits * T*128, lds = LDS_BYTES
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro R4_S_CSELECT_B32 3           ; sdst, ssrc0 (SCC==1), ssrc1 (SCC==0) (op=0x30)
    dd (0x98000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro
; ---- begin inlined p7r_isa.inc ----
; p7r_isa.inc — gfx1250 encodings used by the P7R CB attention prototypes (Agent P).
; All derived from llvm-mc -mcpu=gfx1250 -show-encoding (llvm-mc -mcpu=gfx1250 -show-encoding).
; Operands: plain register numbers (VGPR n -> 256+n in 9-bit src fields; SGPR n -> n).

; v_wmma_f32_16x16x32_bf16 vD, vA, vB, 0   (C = inline constant 0)
;   ref: v[0:7],v[8:15],v[16:23],0 -> 00 00 62 cc 08 21 02 1a
%macro P7_WMMA_BF16_C0 3 ; vdst, vA, vB
    dd (0xCC620000 | ((%1) & 0xFF))
    dd (0x18000000 | (128 << 18) | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; v_max3_num_f32 vD, vS0, vS1, vS2   ref: v0,v1,v2,v3 -> 00 00 2a d6 01 05 0e 04
%macro P7_V_MAX3_NUM_F32 4
    dd (0xD62A0000 | ((%1) & 0xFF))
    dd ((((256 + (%4)) & 0x1FF) << 18) | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; v_pk_mul_f32 v[D:D+1], v[S0:S0+1], s[S1:S1+1]   ref (vgpr src1): 00 40 28 cc 02 09 02 1a
%macro P7_V_PK_MUL_F32_VS 3 ; vdst, vsrc0, ssrc1 (even SGPR)
    dd (0xCC284000 | ((%1) & 0xFF))
    dd (0x18000000 | (128 << 18) | (((%3) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; v_pk_fma_f32 v[D:D+1], v[S0..], v[S1..], v[S2..]   ref: 00 40 1f cc 02 09 1a 1c
%macro P7_V_PK_FMA_F32 4
    dd (0xCC1F4000 | ((%1) & 0xFF))
    dd (0x18000000 | (((256 + (%4)) & 0x1FF) << 18) | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; v_permlane16_swap_b32 vD, vS   (VOP1, swaps row1 of vD with row0 of vS)   ref: v0,v1 -> 01 93 00 7e
%macro P7_V_PERMLANE16_SWAP 2
    dd (0x7E000000 | (((%1) & 0xFF) << 17) | (0x49 << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; v_mov_b32_e32 vD, vS   (VOP1 op 0x01)
%macro P7_V_MOV 2
    dd (0x7E000000 | (((%1) & 0xFF) << 17) | (0x01 << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; v_readlane_b32 sD, vS, lane_imm
%macro P7_READLANE_IMM 3
    dd (0xD7600000 | ((%1) & 0x7F))
    dd (0x02000000 | (((128 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; v_max_num_f32_dpp vD, vS0 (dpp), vS1, ctrl   (VOP2 op 0x16)
%macro P7_V_MAX_DPP 4
    dd (0x2C0000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

; ---- end inlined p7r_isa.inc ----
; P7F_SWAP removed: non-exact on prefill (F_p7f_SW pf1024 s2 t592 h6/7)
%define P7F_SKIP
%ifdef P7X_K64
%ifndef P7X_PK
%error "P7X_K64 needs P7X_PK"
%endif
%ifndef P7X_VT
%error "P7X_K64 needs P7X_VT"
%endif
%ifndef P7X_DPPB
%error "P7X_K64 needs P7X_DPPB (s68-s70 are K64 role/offset SGPRs; the readlane path uses s70+)"
%endif
%endif
%ifndef P7X_T
%define P7X_T 4
%endif
%if P7X_T == 1
%define P7X_LOG2T 0
%elif P7X_T == 4
%define P7X_LOG2T 2
%elif P7X_T == 2
%define P7X_LOG2T 1
%elif P7X_T == 8
%define P7X_LOG2T 3
%endif
%define P7X_NW (P7X_T * 4)
%define V_ROW_STRIDE    68                          ; 64B FP8 + 4B bank-pad
%define V_WAVE_STRIDE   (32 * V_ROW_STRIDE)         ; 2176 B/wave (>= 2112 B epilogue!)
%define WAVE_LDS        (2 * V_WAVE_STRIDE)         ; 4352 B/wave: V staging; epilogue head A | head B
%define LDS_BYTES       (4 * WAVE_LDS)              ; 17408 B total (zero barriers!)

%macro G1250_V_READLANE_B32_IMM 3 ; sdst, vsrc, lane_imm (0..31)
    dd (0xD7600000 | ((%1) & 0x7F))
    dd (0x02000000 | (((128 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_LO 3
    dd (0xD7690000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_HI 3
    dd (0xD7694000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro PV_LOAD_DT 1 ; d_off (0, 16, 32, or 48)
    %assign _k 0
    %rep 8
    R4_DS_LOAD_B32       (88 + _k), 6, ((%1) + _k * V_ROW_STRIDE)
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep 8
    R4_DS_LOAD_B32       (96 + _k), 6, ((%1) + (8 + _k) * V_ROW_STRIDE)
    %assign _k _k + 1
    %endrep
%endmacro

%macro PV_PERM_WMMA 0
    ; Pack 16 keys (v[88..103]) -> 4 FP8 dwords (v[80..83]) using v7 & s28=0x05040100
    R4_V_PERM_B32        14, R_VSRC(89), R_VSRC(88), R_VSRC(7)
    R4_V_PERM_B32        15, R_VSRC(91), R_VSRC(90), R_VSRC(7)
    R4_V_PERM_B32        80, R_VSRC(15), R_VSRC(14), 28

    R4_V_PERM_B32        14, R_VSRC(93), R_VSRC(92), R_VSRC(7)
    R4_V_PERM_B32        15, R_VSRC(95), R_VSRC(94), R_VSRC(7)
    R4_V_PERM_B32        81, R_VSRC(15), R_VSRC(14), 28

    R4_V_PERM_B32        14, R_VSRC(97), R_VSRC(96), R_VSRC(7)
    R4_V_PERM_B32        15, R_VSRC(99), R_VSRC(98), R_VSRC(7)
    R4_V_PERM_B32        82, R_VSRC(15), R_VSRC(14), 28

    R4_V_PERM_B32        14, R_VSRC(101), R_VSRC(100), R_VSRC(7)
    R4_V_PERM_B32        15, R_VSRC(103), R_VSRC(102), R_VSRC(7)
    R4_V_PERM_B32        83, R_VSRC(15),  R_VSRC(14),  28

    ; Pull k=16..31 from lane_half=1 into v[84:87] of lane_half=0
%ifdef P7F_SWAP
    ; v[84+i].row0 = v[80+i].row1 ; row1 of v80..87 stays finite V data (B rows k = 32..63 meet A zeros)
    %assign _i 0
    %rep 4
    P7_V_MOV             (84 + _i), (80 + _i)
    P7_V_PERMLANE16_SWAP (80 + _i), (84 + _i)
    %assign _i _i + 1
    %endrep
%else
    R4_DS_BPERMUTE_B32   84, 1, 80
    R4_DS_BPERMUTE_B32   85, 1, 81
    R4_DS_BPERMUTE_B32   86, 1, 82
    R4_DS_BPERMUTE_B32   87, 1, 83
%endif

    ; Zero temporary O_tile (v[72:79]) while bpermute is in flight
    %assign _r 72
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

%ifndef P7F_SWAP
    R4_S_WAIT_DSCNT      0
%endif
    G1250_V_WMMA_F32_16X16X64_FP8 72, 64, 80, 72
    ; WMMA -> dependent VALU guard (Agent P, p7s10): every PV_ACC reads v72..79 right after this WMMA with no VALU in
    ; between (only DS/SALU). LLVM (clang -mcpu=gfx1250) inserts one v_nop between v_wmma_f32_16x16x64_fp8 and a
    ; dependent VALU; SALU s_nop wait states are not equivalent (intermittent wrong O dims 48-63 with 2x s_nop 15:
    ; 9/300 runs vs 0/300 with v_nop). Timing-only, no arithmetic change.
    dd 0x7E000000                                   ; v_nop
%endmacro

; v_wmma_f32_16x16x64_fp8_fp8 vD, vA, vB, 0 (C = inline 0; same encoding rule as P7_WMMA_BF16_C0)
%macro P7_WMMA_FP8_C0 3 ; vdst, vA, vB
    dd (0xCC6A0000 | ((%1) & 0xFF))
    dd (0x18000000 | (128 << 18) | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; P7X_DPPB: per-row broadcast of a row statistic (v_src: lane n<16 = row n, lanes 16-31 = same values) into
; v[dst+q] = row q (lanes 0-15, head A) | row 8+q (lanes 16-31, head B), with DPP instead of 16 readlanes + 16 VALU.
;   v_mov_b32_dpp vD, vS row_ror:8 row_mask:0x2   then   v_mov_b32_dpp vD+q, vT row_share:q   (encodings: llvm-mc gfx1250)
%macro P7_V_MOV_DPP 4 ; vdst, vsrc, dpp_ctrl, row_mask
    dd (0x7E0002FA | (((%1) & 0xFF) << 17))
    dd ((((%4) & 0xF) << 28) | (0xF << 24) | (((%3) & 0x1FF) << 8) | ((%2) & 0xFF))
%endmacro
%macro ROW_BCAST8 3 ; vdst_base, vsrc, vtmp
    P7_V_MOV             (%3), (%2)
    R4_S_NOP             1
    P7_V_MOV_DPP         (%3), (%2), 0x128, 0x2
    R4_S_NOP             1
    %assign _q 0
    %rep 8
    P7_V_MOV_DPP         ((%1) + _q), (%3), (0x150 + _q), 0xF
    %assign _q _q + 1
    %endrep
%endmacro

%macro PV_ACC_T 2 ; o_vbase, O_tile base
    %assign _q 0
    %rep 8
    R4_V_FMAC_F32_E32    ((%1) + _q), R_VSRC(104 + _q), ((%2) + _q)
    %assign _q _q + 1
    %endrep
%endmacro


; ---- P7X_PK (Agent T): packed-FP32 VALU (v_pk_mul/add/fma_f32, VOP3P; per-lane IEEE results identical to the scalar
; VOP2 ops they replace -> bit-exact). Register pairs must be even-aligned (llvm-mc gfx1250). Encodings verified with
; llvm-mc -mcpu=gfx1250: v_pk_mul_f32 v[64:65], v[64:65], v[80:81] = cc284040 1a02a140.
; PK_MUL dst, s0, s1, ohi  (ohi bit0: src0 hi lane uses its hi half; bit1: same for src1; 0 = replicate the lo reg)
%macro PK_MUL 4
    dd (0xCC284000 | ((%1) & 0xFF))
    dd ((((%4) & 3) << 27) | (128 << 18) | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro
; PK_SUBB dst, s0, pair: dst = s0 - v[pair+1] (both lanes; v_pk_add_f32 op_sel:[0,1] op_sel_hi:[1,1] neg_lo/hi:[0,1])
%macro PK_SUBB 3
    dd (0xCC295200 | ((%1) & 0xFF))
    dd (0x58000000 | (128 << 18) | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro
; PK_FMA dst, a, b, c: dst = a * b + c (fused, both lanes)
%macro PK_FMA 4
    dd (0xCC1F4000 | ((%1) & 0xFF))
    dd (0x18000000 | (((256 + (%4)) & 0x1FF) << 18) | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro
%macro PV_ACC_PK 2 ; o_vbase, O_tile base: O[o+q] += p_scale[104+q] * T[t+q]
    %assign _q 0
    %rep 4
    PK_FMA               ((%1) + _q), (104 + _q), ((%2) + _q), ((%1) + _q)
    %assign _q _q + 2
    %endrep
%endmacro

%macro PV_ACC 1 ; o_vbase (32, 40, 48, or 56)
    ; O_acc[o_vbase + q] += p_scale[q] * O_tile[72 + q] (s[32:39] = p_scale[0..7])
    %assign _q 0
    %rep 8
    R4_V_FMAC_F32_E32    ((%1) + _q), R_VSRC(104 + _q), (72 + _q)
    %assign _q _q + 1
    %endrep
%endmacro

; Lookup (p0_byte_off=s44, p1_byte_off=s45, p0_scale_off=s46, p1_scale_off=s50)
; and compute paged K0(v2), K1(v3), V(v4), scale(v25) offsets for 32-tok tile
; starting at t_cur (s24), clamped to my_t_end (s49).
%undef LDS_BYTES
%define EPI_BYTES  (P7X_NW * WAVE_LDS)
%define KVB        EPI_BYTES                        ; KV double buffer base
%ifdef P7X_K64
%define KVBUF      9728                             ; K 64x80 | V^T 64x64 @5120 | KS 64x4 @9216 | VS 64x4 @9472
%define VOFF       5120
%define KSOFF      9216
%define VSOFF      9472
%define VTS        64                               ; V^T row stride (keys per chunk)
%define CHK        64
%define CHK_L2     6
%else
%define KVBUF      5120                             ; K 32x80 | V 32x68 @2560 | KS 32x4 @4736 | VS 32x4 @4864
%define VOFF       2560
%define KSOFF      4736
%define VSOFF      4864
%define VTS        32
%define CHK        32
%define CHK_L2     5
%endif
%define RNG        (KVB + 2 * KVBUF)                ; per-wave (start, end) for the WG chunk range
%define LDS_BYTES  (RNG + P7X_NW * 8)

%macro EPI_HEAD 1
    R4_S_MUL_I32         34, 62, 60
    R4_S_ADD_CO_U32      34, 34, 20
    R4_S_MUL_I32         34, 34, 17
    R4_S_ADD_CO_U32      34, 34, 22
    R4_S_ADD_CO_U32      34, 34, R_IMM(%1)
    R4_S_LSHL_B32        30, 34, R_IMM(8)
    R4_S_ADD_CO_U32      4,  80, 30
    R4_S_ADD_CO_CI_U32   5,  81, R_IMM(0)
    R4_S_LSHL_B32        33, 34, R_IMM(3)
    R4_S_ADD_CO_U32      12, 82, 33
    R4_S_ADD_CO_CI_U32   13, 83, R_IMM(0)
    R4_S_MOV_B32_LIT     30, ((%1) * V_WAVE_STRIDE)
    R4_S_ADD_CO_U32      84, 31, 30
    R4_V_ADD_NC_U32_E32  17, 84, 1
    R4_V_MOV_B32_E32     18, 84
    R4_S_MOV_B32         37, R_IMM(0)
.ep_lp_%1:
    R4_S_CMP_LT_U32      37, 23
    R4_S_CBRANCH_SCC0    .ep_done_%1
    R4_DS_LOAD_B64       4, 17, 0
    R4_DS_LOAD_B32       6, 18, 2080
    R4_DS_LOAD_B32       7, 18, 2048
    R4_S_WAIT_DSCNT      0
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_ml_%1
    R4_GLOBAL_STORE_B32  16, 6, 12, 0
    R4_GLOBAL_STORE_B32  16, 7, 12, 4
.sk_ml_%1:
    R4_S_MOV_B32         S_EXEC_LO, 38
    R4_V_ADD_NC_U32_E32  17, 32, 17
    R4_V_ADD_NC_U32_E32  18, R_IMM(4), 18
    R4_S_ADD_CO_U32      4,  4,  35
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 36
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      37, 37, R_IMM(1)
    R4_S_BRANCH          .ep_lp_%1
.ep_done_%1:
%endmacro

; Cooperative chunk load (issue). All waves run the scalar page lookup. Waves 0-3: K rows (16 B per thread),
; waves 4-7: V rows; waves 0 / 1 additionally load k_scale / v_scale of key (t + lane). -> v112..115, v116
%macro COOP_ISSUE 1
%ifdef P7X_PF
%ifnidn %1, pro
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32         44, 78                    ; page entries of this chunk, prefetched by the previous COOP_ISSUE
    R4_S_MOV_B32         45, 79
    R4_S_BRANCH          .ci_p_%1
%endif
%endif
%ifdef P7X_K64
    R4_S_MOV_B32         69, 24                     ; save t
    R4_S_ADD_CO_U32      24, 24, 68                 ; t' = t + key offset
    R4_S_CMP_LT_U32      100, 24
    R4_S_CBRANCH_SCC0    .ci_t_ok_%1
    R4_S_MOV_B32_LIT     30, 0xFFFFFFF0
    R4_S_AND_B32         24, 100, 30                ; t' > U_end-1: page of the last key (all rows masked causally)
.ci_t_ok_%1:
%endif
    R4_S_LSHR_B32        30, 24, R_IMM(4)
    R4_S_AND_B32         31, 30, 19
    R4_S_LSHL_B32        31, 31, R_IMM(2)
    R4_S_ADD_CO_U32      52, 42, 31
    R4_S_ADD_CO_CI_U32   53, 43, R_IMM(0)
    R4_S_LOAD_B32        44, 52, 0
    R4_S_ADD_CO_U32      50, 24, R_IMM(16)
    R4_S_CMP_LT_U32      50, 91
    R4_S_CBRANCH_SCC0    .ci_no_p1_%1
    R4_S_ADD_CO_U32      31, 30, R_IMM(1)
    R4_S_AND_B32         31, 31, 19
    R4_S_LSHL_B32        31, 31, R_IMM(2)
    R4_S_ADD_CO_U32      54, 42, 31
    R4_S_ADD_CO_CI_U32   55, 43, R_IMM(0)
    R4_S_LOAD_B32        45, 54, 0
    R4_S_WAIT_KMCNT      0
    R4_S_BRANCH          .ci_p_%1
.ci_no_p1_%1:
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32         45, 44
.ci_p_%1:
    R4_S_CMP_GE_U32      101, R_IMM(4)
    R4_S_CBRANCH_SCC1    .ci_done_%1
    ; Clamp RADIX_NULL (0xFFFFFFFF) -> 0 before page_id * stride / XOR 0x80000000
    R4_S_CMP_EQ_U32      44, R_NEG(1)
    R4_S_CSELECT_B32     44, R_IMM(0), 44
    R4_S_CMP_EQ_U32      45, R_NEG(1)
    R4_S_CSELECT_B32     45, R_IMM(0), 45
    R4_S_MUL_I32         46, 44, 25                 ; scale page offsets
    R4_S_MUL_I32         50, 45, 25
    R4_S_MUL_I32         44, 44, 41                 ; KV page byte offsets
    R4_S_MUL_I32         45, 45, 41
    ; Bias-cancel bit 31 for signed 32-bit GLOBAL_LOAD vaddr (paired with +0x80000000 on k_pool/v_pool)
    R4_S_MOV_B32_LIT     30, 0x80000000
    R4_S_XOR_B32         44, 44, 30
    R4_S_XOR_B32         45, 45, 30
    R4_S_ADD_CO_U32      30, 24, R_IMM(16)
%ifdef P7X_FA
%if P7X_T == 1
    ; fast path (whole 32-key chunk inside the range: no U_end clamp; t is 16-aligned so key row = (offset in chunk) & 15,
    ; page = (offset >= 16)): same addresses as the clamped path, per-thread offsets from v27/v28 (K) and v125/v126 (V^T)
    R4_S_ADD_CO_U32      31, 24, R_IMM(32)
    R4_S_CMP_LT_U32      91, 31
    R4_S_CBRANCH_SCC1    .ci_slow_%1
    R4_V_CMP_LE_U32_E32  R_IMM(16), 27
    R4_V_AND_B32_E32     26, R_IMM(15), 27
    R4_V_MUL_LO_U32      26, R_VSRC(26), 25
    R4_V_MOV_B32_E32     14, 44
    R4_V_MOV_B32_E32     15, 45
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 26
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 28
    R4_GLOBAL_LOAD_B128  112, 14, 8, 0
    R4_V_CMP_LE_U32_E32  R_IMM(16), 125
    R4_V_AND_B32_E32     26, R_IMM(15), 125
    R4_V_MUL_LO_U32      26, R_VSRC(26), 25
    R4_V_MOV_B32_E32     127, 44
    R4_V_MOV_B32_E32     15, 45
    R4_V_CNDMASK_B32_E32 127, R_VSRC(127), 15
    R4_V_ADD_NC_U32_E32  127, R_VSRC(127), 26
    R4_V_ADD_NC_U32_E32  127, R_VSRC(127), 126
    %assign _i 0
    %rep 4
    R4_GLOBAL_LOAD_B32   (120 + _i), 127, 10, 0
    %if _i < 3
    R4_V_ADD_NC_U32_E32  127, 25, 127                ; next key row (+ kv_stride)
    %endif
    %assign _i _i + 1
    %endrep
    R4_S_BRANCH          .ci_kv_done_%1
.ci_slow_%1:
%endif
%endif
%ifdef P7X_VT
    R4_S_CMP_EQ_U32      101, R_IMM(1)
    R4_S_CBRANCH_SCC1    .ci_vt_%1
%endif
    ; K / V row: key = t + kc, clamped to U_end - 1 (HEAD's clamp)
    R4_V_ADD_NC_U32_E32  26, 24, 27
    R4_V_CMP_LT_U32_E32  100, 26
    R4_V_MOV_B32_E32     25, 100
    R4_V_CNDMASK_B32_E32 26, R_VSRC(26), 25
    R4_V_CMP_LE_U32_E32  30, 26                     ; vcc = keyc >= t + 16 -> page p1
    R4_V_AND_B32_E32     26, R_IMM(15), 26
    R4_V_MOV_B32_E32     14, 44
    R4_V_MOV_B32_E32     15, 45
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_V_MUL_LO_U32      26, R_VSRC(26), 25         ; row * kv_stride
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 26
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 28         ; + 16 B column
    R4_S_CMP_EQ_U32      101, R_IMM(1)
    R4_S_CBRANCH_SCC1    .ci_v_%1
    R4_GLOBAL_LOAD_B128  112, 14, 8, 0
%if P7X_T == 1
    ; T=1: the same thread also loads V^T: v[120+i] = V[clamp(t + 4g + i)][4j .. 4j+3] (v125 = 4g, v126 = 4j;
    ; address in v127, temps v25 / v26 / v15 — Agent T's VT row path with the T=1 registers)
    %assign _i 0
    %rep 4
    R4_V_ADD_NC_U32_E32  26, 24, 125
    %if _i > 0
    R4_V_ADD_NC_U32_E32  26, R_IMM(_i), 26
    %endif
    R4_V_CMP_LT_U32_E32  100, 26
    R4_V_MOV_B32_E32     25, 100
    R4_V_CNDMASK_B32_E32 26, R_VSRC(26), 25
    R4_V_CMP_LE_U32_E32  30, 26
    R4_V_AND_B32_E32     26, R_IMM(15), 26
    R4_V_MOV_B32_E32     127, 44
    R4_V_MOV_B32_E32     15, 45
    R4_V_CNDMASK_B32_E32 127, R_VSRC(127), 15
    R4_V_MUL_LO_U32      26, R_VSRC(26), 25
    R4_V_ADD_NC_U32_E32  127, R_VSRC(127), 26
    R4_V_ADD_NC_U32_E32  127, R_VSRC(127), 126
    R4_GLOBAL_LOAD_B32   (120 + _i), 127, 10, 0
    %assign _i _i + 1
    %endrep
%endif
    R4_S_BRANCH          .ci_kv_done_%1
.ci_v_%1:
    R4_GLOBAL_LOAD_B128  112, 14, 10, 0
%ifdef P7X_VT
    R4_S_BRANCH          .ci_kv_done_%1
.ci_vt_%1:
    ; V^T: v[112+i] = V[clamp(t + 4g + i)][4j .. 4j+3]  (same clamp / page select as the row path)
    %assign _i 0
    %rep 4
    R4_V_ADD_NC_U32_E32  26, 24, 27
    %if _i > 0
    R4_V_ADD_NC_U32_E32  26, R_IMM(_i), 26
    %endif
    R4_V_CMP_LT_U32_E32  100, 26
    R4_V_MOV_B32_E32     25, 100
    R4_V_CNDMASK_B32_E32 26, R_VSRC(26), 25
    R4_V_CMP_LE_U32_E32  30, 26
    R4_V_AND_B32_E32     26, R_IMM(15), 26
    R4_V_MOV_B32_E32     14, 44
    R4_V_MOV_B32_E32     15, 45
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_V_MUL_LO_U32      26, R_VSRC(26), 25
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 26
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 28
    R4_GLOBAL_LOAD_B32   (112 + _i), 14, 10, 0
    %assign _i _i + 1
    %endrep
%endif
.ci_kv_done_%1:
    R4_S_CMP_LT_U32      RW, R_IMM(2)
    R4_S_CBRANCH_SCC0    .ci_done_%1
%ifdef P7X_FA
%if P7X_T == 1
    R4_S_ADD_CO_U32      31, 24, R_IMM(32)
    R4_S_CMP_LT_U32      91, 31
    R4_S_CBRANCH_SCC1    .ci_sslow_%1
    R4_V_CMP_LE_U32_E32  R_IMM(16), 0
    R4_V_AND_B32_E32     26, R_IMM(15), 0
    R4_V_LSHLREV_B32_E32 26, R_IMM(2), 26
    R4_V_MOV_B32_E32     14, 46
    R4_V_MOV_B32_E32     15, 50
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 26
    R4_S_BRANCH          .ci_sc_tail_%1
.ci_sslow_%1:
%endif
%endif
    ; scale of key t + lane (clamped)
    R4_V_ADD_NC_U32_E32  26, 24, 0
    R4_V_CMP_LT_U32_E32  100, 26
    R4_V_MOV_B32_E32     25, 100
    R4_V_CNDMASK_B32_E32 26, R_VSRC(26), 25
    R4_V_CMP_LE_U32_E32  30, 26
    R4_V_AND_B32_E32     26, R_IMM(15), 26
    R4_V_MOV_B32_E32     14, 46
    R4_V_MOV_B32_E32     15, 50
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_V_LSHLREV_B32_E32 26, R_IMM(2), 26
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 26
.ci_sc_tail_%1:
    R4_S_CMP_EQ_U32      RW, R_IMM(1)
    R4_S_CBRANCH_SCC1    .ci_vs_%1
    R4_GLOBAL_LOAD_B32   116, 14, 64, 0
    R4_S_BRANCH          .ci_done_%1
.ci_vs_%1:
    R4_GLOBAL_LOAD_B32   116, 14, 66, 0
.ci_done_%1:
%ifdef P7X_K64
    R4_S_MOV_B32         24, 69                     ; restore t
%endif
%ifdef P7X_PF
    ; prefetch the two page-table entries of the next chunk (t + 32): consumed by the next COOP_ISSUE (hides the s_load latency)
    R4_S_ADD_CO_U32      30, 24, R_IMM(32)
    R4_S_LSHR_B32        30, 30, R_IMM(4)
    R4_S_AND_B32         31, 30, 19
    R4_S_LSHL_B32        31, 31, R_IMM(2)
    R4_S_ADD_CO_U32      52, 42, 31
    R4_S_ADD_CO_CI_U32   53, 43, R_IMM(0)
    R4_S_LOAD_B32        78, 52, 0
    R4_S_ADD_CO_U32      31, 30, R_IMM(1)
    R4_S_AND_B32         31, 31, 19
    R4_S_LSHL_B32        31, 31, R_IMM(2)
    R4_S_ADD_CO_U32      54, 42, 31
    R4_S_ADD_CO_CI_U32   55, 43, R_IMM(0)
    R4_S_LOAD_B32        79, 54, 0
%endif
%endmacro

%if P7X_T == 1
GFX1250_KERNEL_DESC 256, 112, LDS_BYTES, 128, 0, 0x80   ; T=1: v120..127 = V^T loader registers
%elifdef P7X_K64
GFX1250_KERNEL_DESC 256, 112, LDS_BYTES, 128, 0, 0x80
%else
GFX1250_KERNEL_DESC 256, 112, LDS_BYTES, 120, 0, 0x80
%endif
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 3, 1                     ; s3 = wave 0 .. 4T-1
    R4_V_AND_B32_E32     0, R_IMM(31), 0

    ; Load kernargs (112B)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=O_part, s[6:7]=q_rot, s[8:9]=k_pool, s[10:11]=v_pool
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=ml_part, s14=max_pages_req, s15=n_tiles,
                                                    ; s16=is_full_attn, s17=q_heads_pg, s18=kv_heads_pg, s19=page_idx_mask
    R4_S_LOAD_B64        60, 0, 64                  ; s60=M_total, s61=n_splits
    R4_S_LOAD_B64        42, 0, 72                  ; s[42:43] = block_table_ptr
    R4_S_LOAD_B64        52, 0, 80                  ; s[52:53] = attn_tiles_ptr
    R4_S_LOAD_B128       64, 0, 88                  ; s[64:65]=k_scale_pool, s[66:67]=v_scale_pool
    R4_S_LOAD_B64        86, 0, 104                 ; s86 = kps (+0x68), s87 = tile_base (+0x6C, first tile of this dispatch)
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32         98, 52
    R4_S_MOV_B32         99, 53                     ; s[98:99] = attn_tiles_ptr (kept)

    ; Decompose tgid (s2) -> (split_idx = s62, kv_h = s21, group = s20)
    R4_S_MOV_B32         21, R_IMM(0)
    R4_S_MOV_B32         62, 2
.div_sp_lp:
    R4_S_CMP_LT_U32      62, 61
    R4_S_CBRANCH_SCC1    .div_sp_done
    R4_S_SUB_CO_U32      62, 62, 61
    R4_S_ADD_CO_U32      21, 21, R_IMM(1)
    R4_S_BRANCH          .div_sp_lp
.div_sp_done:
    R4_S_MOV_B32         20, R_IMM(0)
.div_lp:
    R4_S_CMP_LT_U32      21, 18
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      21, 21, 18
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    ; group's first tile s96 = tile_base + group * T; my tile = s96 + (wave >> 2); head pair s95 = wave & 3
    R4_S_LSHL_B32        96, 20, R_IMM(P7X_LOG2T)
    R4_S_ADD_CO_U32      96, 96, 87
    R4_S_LSHR_B32        30, 3, R_IMM(2)
    R4_S_ADD_CO_U32      94, 96, 30                 ; s94 = my tile index
    R4_S_AND_B32         95, 3, R_IMM(3)

    ; group block-table row (all tiles of a group belong to one request)
    R4_S_LSHL_B32        30, 96, R_IMM(4)
    R4_S_ADD_CO_U32      52, 98, 30
    R4_S_ADD_CO_CI_U32   53, 99, R_IMM(0)
    R4_S_LOAD_B128       56, 52, 0
    R4_S_WAIT_KMCNT      0
    R4_S_MUL_I32         30, 58, 14
    R4_S_LSHL_B32        30, 30, R_IMM(2)
    R4_S_ADD_CO_U32      42, 42, 30
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)

    ; FP8 KV strides & constants
    R4_S_LSHL_B32        25, 18, R_IMM(6)           ; s25 = kv_stride = kv_heads_pg * 64 (also scale_page_stride!)
    R4_S_LSHL_B32        41, 18, R_IMM(10)          ; s41 = page_bytes = 16 * kv_stride (2048B for TP8)
    R4_S_MOV_B32_LIT     26, 0x43DC0000             ; 440.0f
    R4_S_MOV_B32_LIT     27, 0x3B14F209             ; 1.0f / 440.0f
    R4_S_MOV_B32_LIT     28, 0x05040100             ; perm sel: combine two u16 pairs
    R4_S_MOV_B32_LIT     29, 0xFF800000             ; -inf
    R4_S_MOV_B32_LIT     63, 0x7FFFFFFF             ; abs mask

    R4_V_AND_B32_E32     12, R_IMM(15), 0           ; v12 = lane_row (0..15)
    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0            ; v13 = lane_half (0..1)
    R4_V_XOR_B32_E32     1,  R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 1,  R_IMM(2), 1            ; v1  = (lane ^ 16) * 4
    R4_V_LSHLREV_B32_E32 28, R_IMM(5), 13           ; v28 = lane_half * 32 (bperm base for k/v scales)

    ; advance pools by kv_h * 64 (all waves: cooperative loads)
    R4_S_LSHL_B32        30, 21, R_IMM(6)
    R4_S_ADD_CO_U32      8,  8,  30
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 30
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      64, 64, 30
    R4_S_ADD_CO_CI_U32   65, 65, R_IMM(0)
    R4_S_ADD_CO_U32      66, 66, 30
    R4_S_ADD_CO_CI_U32   67, 67, R_IMM(0)
    ; Bias k_pool/v_pool by +2 GiB so signed 32-bit vaddr XOR 0x80000000 covers [0..4 GiB)
    R4_S_MOV_B32_LIT     30, 0x80000000
    R4_S_ADD_CO_U32      8,  8,  30
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 30
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; ---- per-wave tile ----
    R4_S_MOV_B32         97, R_IMM(1)                ; active
    R4_S_CMP_LT_U32      94, 15
    R4_S_CBRANCH_SCC1    .my_tile_ok
    R4_S_MOV_B32         97, R_IMM(0)
    R4_S_BRANCH          .range_ready
.my_tile_ok:
    R4_S_LSHL_B32        30, 94, R_IMM(4)
    R4_S_ADD_CO_U32      52, 98, 30
    R4_S_ADD_CO_CI_U32   53, 99, R_IMM(0)
    R4_S_LOAD_B128       56, 52, 0
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32         20, 56                     ; tok_base
    R4_S_MOV_B32         23, 59                     ; tile_m
    R4_S_MOV_B32         47, 57                     ; q_pos_min
    R4_S_ADD_CO_U32      49, 47, 23                 ; t_max_end
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tile_m_ok
    R4_S_MOV_B32         97, R_IMM(0)
    R4_S_BRANCH          .range_ready
.tile_m_ok:
    ; qh = s22 = kv_h * 8 + wave_id * 2 (head A; head B = s22 + 1)
    R4_S_LSHL_B32        22, 21, R_IMM(3)
    R4_S_LSHL_B32        30, 95, R_IMM(1)
    R4_S_ADD_CO_U32      22, 22, 30
    R4_S_MOV_B32_LIT     93, 0xFFFF0000             ; lanes 16..31

    ; SWA window=2048 lower bounds
    R4_S_MOV_B32         48, R_IMM(0)
    R4_S_MOV_B32         51, R_IMM(0)
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_MOV_B32_LIT     30, 2048
    R4_S_ADD_CO_U32      31, 47, R_IMM(1)
    R4_S_CMP_LT_U32      30, 31
    R4_S_CBRANCH_SCC0    .chk_max_sw
    R4_S_SUB_CO_U32      48, 31, 30
.chk_max_sw:
    R4_S_CMP_LT_U32      30, 49
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_SUB_CO_U32      51, 49, 30
.win_done:
    R4_S_MOV_B32_LIT     30, 0xFFFFFFF0
    R4_S_AND_B32         24, 48, 30                 ; s24 = t_start_all

    ; Partition [t_start_all, t_max_end) across n_splits (s61) in 32-token chunks
    R4_S_SUB_CO_U32      30, 49, 24
    R4_S_ADD_CO_U32      30, 30, R_IMM(CHK - 1)
    R4_S_LSHR_B32        30, 30, R_IMM(CHK_L2)      ; s30 = n_chunks
    ; P7S: per-tile split count n_t = min(n_splits, ceil(n_chunks / kps)) when kps != 0, else n_splits
    R4_S_MOV_B32         85, 61
    R4_S_CMP_EQ_U32      86, R_IMM(0)
    R4_S_CBRANCH_SCC1    .nt_done
    R4_S_MOV_B32         85, R_IMM(0)
    R4_S_ADD_CO_U32      89, 30, 86
    R4_S_SUB_CO_U32      89, 89, R_IMM(1)
.nt_lp:
    R4_S_CMP_LT_U32      89, 86
    R4_S_CBRANCH_SCC1    .nt_cap
    R4_S_SUB_CO_U32      89, 89, 86
    R4_S_ADD_CO_U32      85, 85, R_IMM(1)
    R4_S_BRANCH          .nt_lp
.nt_cap:
    R4_S_CMP_LT_U32      61, 85
    R4_S_CBRANCH_SCC0    .nt_done
    R4_S_MOV_B32         85, 61
.nt_done:
    R4_S_ADD_CO_U32      30, 30, 85
    R4_S_SUB_CO_U32      30, 30, R_IMM(1)
    R4_S_MOV_B32         31, R_IMM(0)
.div_ch_lp:
    R4_S_CMP_LT_U32      30, 85
    R4_S_CBRANCH_SCC1    .div_ch_done
    R4_S_SUB_CO_U32      30, 30, 85
    R4_S_ADD_CO_U32      31, 31, R_IMM(1)
    R4_S_BRANCH          .div_ch_lp
.div_ch_done:
    R4_S_MUL_I32         30, 62, 31
    R4_S_LSHL_B32        30, 30, R_IMM(CHK_L2)
    R4_S_ADD_CO_U32      24, 24, 30                 ; s24 = my_t_start
    R4_S_CMP_LT_U32      24, 49
    R4_S_CBRANCH_SCC1    .split_nonempty

    ; Empty split: store m = -inf, l = 0.0f for q = 0..tile_m-1 and exit
    R4_S_MUL_I32         34, 62, 60
    R4_S_ADD_CO_U32      34, 34, 20
    R4_S_MUL_I32         34, 34, 17
    R4_S_ADD_CO_U32      34, 34, 22
    R4_S_LSHL_B32        30, 34, R_IMM(3)
    R4_S_ADD_CO_U32      12, 12, 30
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LSHL_B32        35, 17, R_IMM(3)
    R4_V_CMP_GT_U32_E32  R_IMM(2), 0                ; lanes 0, 1 -> qh, qh + 1
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .empty_done
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0
    R4_V_MOV_B32_E32     4, 29                      ; -inf
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; 0.0f
    R4_S_MOV_B32         37, R_IMM(0)
.empty_lp:
    R4_S_CMP_LT_U32      37, 23
    R4_S_CBRANCH_SCC0    .empty_done
    R4_GLOBAL_STORE_B32  1, 4, 12, 0
    R4_GLOBAL_STORE_B32  1, 5, 12, 4
    R4_S_ADD_CO_U32      12, 12, 35
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      37, 37, R_IMM(1)
    R4_S_BRANCH          .empty_lp
.empty_done:
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_S_MOV_B32         97, R_IMM(0)                ; empty split: inactive, stays for barriers
    R4_S_BRANCH          .range_ready

.split_nonempty:
    R4_S_LSHL_B32        31, 31, R_IMM(CHK_L2)
    R4_S_ADD_CO_U32      31, 24, 31
    R4_S_CMP_LT_U32      31, 49
    R4_S_CBRANCH_SCC0    .split_end_ok
    R4_S_MOV_B32         49, 31                     ; s49 = my_t_end
.split_end_ok:

    R4_S_MOV_B32         92, 24                     ; s92 = my_t_start (s24 becomes the loop chunk)
.range_ready:
    ; publish (start, end) of this wave; inactive = (0xFFFFFFFF, 0)
    R4_S_CMP_EQ_U32      97, R_IMM(0)
    R4_S_CBRANCH_SCC0    .rng_act
    R4_S_MOV_B32_LIT     92, 0xFFFFFFFF
    R4_S_MOV_B32         49, R_IMM(0)
.rng_act:
    R4_V_MOV_B32_E32     25, 92
    R4_V_MOV_B32_E32     26, 49
    R4_V_MOV_B32_LIT     14, RNG
    R4_S_LSHL_B32        30, 3, R_IMM(3)
    R4_V_ADD_NC_U32_E32  14, 30, 14
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_DS_STORE_B32      14, 25, 0
    R4_DS_STORE_B32      14, 26, 4
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_V_LSHLREV_B32_E32 14, R_IMM(3), 0
    R4_V_ADD_NC_U32_E32  14, R_IMM(0), 14
    R4_S_MOV_B32_LIT     30, RNG
    R4_V_ADD_NC_U32_E32  14, 30, 14
    R4_V_CMP_GT_U32_E32  R_IMM(P7X_NW), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_DS_LOAD_B32       25, 14, 0                  ; (U_start, U_end) of wave = lane: two b32 loads, not
    R4_DS_LOAD_B32       26, 14, 4                  ; ds_load_b64 v[25:26] (gfx1250 needs even-aligned 64-bit VGPRs)
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32_LIT     90, 0xFFFFFFFF             ; U_start
    R4_S_MOV_B32         91, R_IMM(0)               ; U_end
    %assign _w 0
    %rep P7X_NW
    G1250_V_READLANE_B32_IMM 30, 25, _w
    G1250_V_READLANE_B32_IMM 31, 26, _w
    R4_S_CMP_LT_U32      30, 90
    R4_S_CBRANCH_SCC0    .rs_%[_w]
    R4_S_MOV_B32         90, 30
.rs_%[_w]:
    R4_S_CMP_LT_U32      91, 31
    R4_S_CBRANCH_SCC0    .re_%[_w]
    R4_S_MOV_B32         91, 31
.re_%[_w]:
    %assign _w _w + 1
    %endrep
    R4_S_CMP_LT_U32      90, 91
    R4_S_CBRANCH_SCC1    .have_work
    R4_S_ENDPGM                                     ; whole WG idle (all waves take this branch)
.have_work:
    R4_S_SUB_CO_U32      100, 91, R_IMM(1)          ; U_end - 1 (clamp)

    ; ---- cooperative-load roles (s101: 0 K, 1 V, 4 none), LDS store offsets v5 (K/V row), v30 (scale) ----
    R4_S_MOV_B32         101, R_IMM(4)
%ifdef P7X_K64
    R4_S_AND_B32         70, 3, R_IMM(7)            ; s70 = role wave (waves w and w+8 share a role)
    R4_S_LSHR_B32        68, 3, R_IMM(3)
    R4_S_LSHL_B32        68, 68, R_IMM(5)           ; s68 = key offset 32 * (wave >> 3)
%define RW 70
%else
    R4_S_CMP_LT_U32      3, R_IMM(8)
    R4_S_CBRANCH_SCC0    .role_done
%define RW 3
%endif
    R4_S_AND_B32         30, 3, R_IMM(3)
    R4_S_LSHL_B32        30, 30, R_IMM(5)
    R4_V_ADD_NC_U32_E32  25, 30, 0                  ; tid within role (0..127)
    R4_V_LSHRREV_B32_E32 27, R_IMM(2), 25           ; kc
    R4_V_AND_B32_E32     28, R_IMM(3), 25
    R4_V_LSHLREV_B32_E32 28, R_IMM(4), 28           ; col * 16
    R4_V_LSHLREV_B32_E32 30, R_IMM(2), 0            ; scale slot = lane * 4
    R4_S_MOV_B32_LIT     30, (KVB + KSOFF)
    R4_S_CMP_EQ_U32      RW, R_IMM(1)
    R4_S_CBRANCH_SCC0    .role_ks
    R4_S_MOV_B32_LIT     30, (KVB + VSOFF)
.role_ks:
    R4_V_ADD_NC_U32_E32  30, 30, 30
%ifdef P7X_K64
    R4_S_LSHL_B32        31, 68, R_IMM(2)
    R4_V_ADD_NC_U32_E32  30, 31, 30                 ; + 4 * key offset (scale slot)
%endif
    R4_S_MOV_B32         101, R_IMM(0)
    R4_S_CMP_LT_U32      RW, R_IMM(4)
    R4_S_CBRANCH_SCC1    .role_k
    R4_S_MOV_B32         101, R_IMM(1)
%ifdef P7X_VT
    ; V^T role: tid -> key group g = tid & 7 (keys 4g..4g+3), d group j = tid >> 3 (d 4j..4j+3)
    R4_V_AND_B32_E32     27, R_IMM(7), 25
    R4_V_LSHLREV_B32_E32 27, R_IMM(2), 27           ; v27 = 4g
    R4_V_LSHRREV_B32_E32 28, R_IMM(3), 25
    R4_V_LSHLREV_B32_E32 28, R_IMM(2), 28           ; v28 = 4j (d byte in the V row)
    R4_V_LSHLREV_B32_E32 5, R_IMM(CHK_L2), 28       ; 4j * VT_STRIDE (VTS == CHK)
    R4_V_ADD_NC_U32_E32  5, R_VSRC(27), 5           ; + 4g
%ifdef P7X_K64
    R4_V_ADD_NC_U32_E32  5, 68, 5                   ; + key offset (V^T column)
%endif
%else
    R4_S_MOV_B32_LIT     30, V_ROW_STRIDE
    R4_V_MUL_LO_U32      5, R_VSRC(27), 30
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 28
%endif
    R4_S_MOV_B32_LIT     30, (KVB + VOFF)
    R4_V_ADD_NC_U32_E32  5, 30, 5
    R4_S_BRANCH          .role_done
.role_k:
    R4_S_MOV_B32_LIT     30, 80
    R4_V_MUL_LO_U32      5, R_VSRC(27), 30
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 28
    R4_S_MOV_B32_LIT     30, KVB
    R4_V_ADD_NC_U32_E32  5, 30, 5
%ifdef P7X_K64
    R4_S_MOV_B32_LIT     31, 80
    R4_S_MUL_I32         31, 68, 31
    R4_V_ADD_NC_U32_E32  5, 31, 5                   ; + key offset * 80 (K row)
%endif
.role_done:
%if P7X_T == 1
    ; T=1 V^T loader slot of tid (v25): key group g = tid & 7, d group j = tid >> 3 (as Agent T's V^T role)
    R4_V_AND_B32_E32     125, R_IMM(7), 25
    R4_V_LSHLREV_B32_E32 125, R_IMM(2), 125         ; v125 = 4g
    R4_V_LSHRREV_B32_E32 126, R_IMM(3), 25
    R4_V_LSHLREV_B32_E32 126, R_IMM(2), 126         ; v126 = 4j
    R4_V_LSHLREV_B32_E32 124, R_IMM(CHK_L2), 126    ; 4j * VTS
    R4_V_ADD_NC_U32_E32  124, R_VSRC(125), 124      ; + 4g
    R4_S_MOV_B32_LIT     30, (KVB + VOFF)
    R4_V_ADD_NC_U32_E32  124, 30, 124
%endif

%ifdef P7X_VT
    R4_S_MOV_B32_LIT     105, 0x05010400            ; V^T transpose selectors (s28 = 0x05040100 is the 4th)
    R4_V_MOV_B32_LIT     118, 0x07030602
    R4_V_MOV_B32_LIT     119, 0x07060302
%endif
    ; first chunk load in flight before the per-wave Q prologue
    R4_S_MOV_B32         24, 90
    COOP_ISSUE           pro

    R4_S_CMP_EQ_U32      97, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wave_init_done
    ; Initialize per-wave softmax & O accumulators (m = -1e30f for NaN-free empty-row safety!)
    R4_V_MOV_B32_LIT     8, 0xF149F2CA              ; m = -1e30f
    R4_V_MOV_B32_E32     9, R_IMM(0)                ; l = 0.0f
    %assign _r 32
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; Load Q[tok_base + min(lane_row & 7, n_valid_toks - 1), qh, lane_half*32 + 0..31]
    R4_S_LSHL_B32        30, 22, R_IMM(8)
    R4_S_ADD_CO_U32      6,  6,  30   ; (q_rot advanced per wave)
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    R4_S_ADD_CO_U32      31, 20, 23
    R4_S_SUB_CO_U32      31, 31, R_IMM(1)
    R4_V_AND_B32_E32     14, R_IMM(7), 12
    R4_V_ADD_NC_U32_E32  14, 20, 14
    R4_V_MOV_B32_E32     15, 31
    R4_V_CMP_LT_U32_E32  31, 14
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_S_LSHL_B32        30, 17, R_IMM(8)
    R4_V_MUL_LO_U32      14, R_VSRC(14), 30
    R4_V_LSHLREV_B32_E32 15, R_IMM(7), 13           ; lane_half * 128 (32 F32s)
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 15
    R4_V_LSHRREV_B32_E32 15, R_IMM(3), 12           ; head select = lane_row >> 3
    R4_V_LSHLREV_B32_E32 15, R_IMM(8), 15           ; * 256 B (64 F32)
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 15

    R4_GLOBAL_LOAD_B128  64, 14, 6, 0
    R4_GLOBAL_LOAD_B128  68, 14, 6, 16
    R4_GLOBAL_LOAD_B128  72, 14, 6, 32
    R4_GLOBAL_LOAD_B128  76, 14, 6, 48
    R4_GLOBAL_LOAD_B128  80, 14, 6, 64
    R4_GLOBAL_LOAD_B128  84, 14, 6, 80
    R4_GLOBAL_LOAD_B128  88, 14, 6, 96
    R4_GLOBAL_LOAD_B128  92, 14, 6, 112

    ; per-wave LDS read bases (buffer 0): v2 = K (lane_row*80 + lane_half*32), v3 = k/v scales (lane_half*32),
    ; v29 = V operand (HEAD's per-wave layout: lane_half*16*68 + (lane_row & 12))
    R4_S_MOV_B32_LIT     30, 80
    R4_V_MUL_LO_U32      2, R_VSRC(12), 30
    R4_V_LSHLREV_B32_E32 15, R_IMM(5), 13
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 15
    R4_S_MOV_B32_LIT     30, KVB
    R4_V_ADD_NC_U32_E32  2, 30, 2
    R4_S_MOV_B32_LIT     30, (KVB + KSOFF)
    R4_V_ADD_NC_U32_E32  3, 30, 15
%ifdef P7X_VT
%ifdef P7X_K64
    R4_V_LSHLREV_B32_E32 29, R_IMM(6), 12           ; V^T row d = lane_row: lane_row * 64
    R4_V_ADD_NC_U32_E32  29, R_VSRC(29), 15         ; + lane_half * 32 (keys 32-63 for lanes 16-31)
%else
    R4_V_LSHLREV_B32_E32 29, R_IMM(5), 12           ; V^T row d = lane_row: lane_row * 32 (both lane halves)
%endif
%else
    R4_S_MOV_B32_LIT     31, (16 * V_ROW_STRIDE)
    R4_V_MUL_LO_U32      29, R_VSRC(13), 31
    R4_V_AND_B32_E32     15, R_IMM(12), 12
    R4_V_ADD_NC_U32_E32  29, R_VSRC(29), 15
%endif
    R4_S_MOV_B32_LIT     30, (KVB + VOFF)
    R4_V_ADD_NC_U32_E32  29, 30, 29
    ; v7 = perm_sel_lo = 0x00000400 + (lane_row & 3) * 0x00000101
    R4_V_AND_B32_E32     7, R_IMM(3), 12
    R4_S_MOV_B32_LIT     31, 0x00000101
    R4_V_MUL_LO_U32      7, R_VSRC(7), 31
    R4_S_MOV_B32_LIT     31, 0x00000400
    R4_V_ADD_NC_U32_E32  7, 31, 7

    R4_S_MOV_B32_LIT     40, 0x3E38AA3B             ; (1/sqrt(64)) * log2(e)
    R4_S_WAIT_LOADCNT    0

    ; Scale Q by log2(e)/sqrt(64) and compute per-row amax across all 64 dims
    R4_V_MOV_B32_E32     14, R_IMM(0)
    %assign _qi 64
    %rep 32
    R4_V_MUL_F32_E32     _qi, 40, _qi
    R4_V_AND_B32_E32     15, 63, _qi
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15
    %assign _qi _qi + 1
    %endrep

%ifdef P7F_SWAP
    P7_V_MOV             15, 14
    P7_V_PERMLANE16_SWAP 14, 15                     ; v14 = row0, v15 = row1 (max is symmetric)
%else
    R4_DS_BPERMUTE_B32   15, 1, 14
    R4_S_WAIT_DSCNT      0
%endif
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15         ; v14 = q_amax

    ; v24 = q_scale = (q_amax == 0) ? 1.0f : q_amax / 440.0f
    ; v15 = inv_q_scale = (q_amax == 0) ? 1.0f : 440.0f / q_amax
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 14
    R4_V_MUL_F32_E32     24, 27, 14
    R4_V_MOV_B32_E32     11, R_F1
    R4_V_CNDMASK_B32_E32 24, R_VSRC(24), 11         ; v24 = q_scale
    R4_V_RCP_F32_E32     15, R_VSRC(14)
    R4_V_MUL_F32_E32     15, 26, 15
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 11         ; v15 = inv_q_scale

    ; Quantize Q -> FP8 E4M3 in v[16:23] (8 VGPRs!)
    %assign _p 0
    %rep 8
    R4_V_MUL_F32_E32     (64 + 4*_p + 0), R_VSRC(64 + 4*_p + 0), 15
    R4_V_MUL_F32_E32     (64 + 4*_p + 1), R_VSRC(64 + 4*_p + 1), 15
    R4_V_MUL_F32_E32     (64 + 4*_p + 2), R_VSRC(64 + 4*_p + 2), 15
    R4_V_MUL_F32_E32     (64 + 4*_p + 3), R_VSRC(64 + 4*_p + 3), 15
    G1250_V_CVT_PK_FP8_F32_LO (16 + _p), (64 + 4*_p + 0), (64 + 4*_p + 1)
    G1250_V_CVT_PK_FP8_F32_HI (16 + _p), (64 + 4*_p + 2), (64 + 4*_p + 3)
    %assign _p _p + 1
    %endrep

.wave_init_done:

    ; ========================================================================
    ; Chunk loop over the WG range [U_start, U_end): store -> barrier -> prefetch next -> compute own chunks
    ; ========================================================================
    R4_S_MOV_B32         102, R_IMM(0)              ; current buffer offset
.chunk_lp:
    R4_S_WAIT_LOADCNT    0
    R4_S_CMP_GE_U32      101, R_IMM(4)
    R4_S_CBRANCH_SCC1    .st_done
    R4_V_ADD_NC_U32_E32  14, 102, 5
%ifdef P7X_VT
    R4_S_CMP_EQ_U32      101, R_IMM(1)
    R4_S_CBRANCH_SCC0    .st_k
    ; 4x4 byte transpose: in v[112+i] = keys 4g+i, bytes d 4j..4j+3 -> out v[112+c] = d 4j+c, bytes keys 4g..4g+3
    R4_V_PERM_B32        10, R_VSRC(113), R_VSRC(112), 105          ; [a0.b0 a1.b0 a0.b1 a1.b1]
    R4_V_PERM_B32        11, R_VSRC(113), R_VSRC(112), R_VSRC(118)  ; [a0.b2 a1.b2 a0.b3 a1.b3]
    R4_V_PERM_B32        25, R_VSRC(115), R_VSRC(114), 105
    R4_V_PERM_B32        26, R_VSRC(115), R_VSRC(114), R_VSRC(118)
    R4_V_PERM_B32        112, R_VSRC(25), R_VSRC(10), 28            ; d+0
    R4_V_PERM_B32        113, R_VSRC(25), R_VSRC(10), R_VSRC(119)   ; d+1
    R4_V_PERM_B32        114, R_VSRC(26), R_VSRC(11), 28            ; d+2
    R4_V_PERM_B32        115, R_VSRC(26), R_VSRC(11), R_VSRC(119)   ; d+3
    R4_DS_STORE_B32      14, 112, 0
    R4_DS_STORE_B32      14, 113, VTS
    R4_DS_STORE_B32      14, 114, (2 * VTS)
    R4_DS_STORE_B32      14, 115, (3 * VTS)
    R4_S_BRANCH          .st_done
.st_k:
%endif
    R4_DS_STORE_B128     14, 112, 0
%if P7X_T == 1
    ; T=1: V^T of this thread (v120..123) -> 4x4 byte transpose (Agent T's VT store) -> own address VGPR v127
    R4_V_ADD_NC_U32_E32  127, 102, 124
    R4_V_PERM_B32        10, R_VSRC(121), R_VSRC(120), 105
    R4_V_PERM_B32        11, R_VSRC(121), R_VSRC(120), R_VSRC(118)
    R4_V_PERM_B32        25, R_VSRC(123), R_VSRC(122), 105
    R4_V_PERM_B32        26, R_VSRC(123), R_VSRC(122), R_VSRC(118)
    R4_V_PERM_B32        120, R_VSRC(25), R_VSRC(10), 28
    R4_V_PERM_B32        121, R_VSRC(25), R_VSRC(10), R_VSRC(119)
    R4_V_PERM_B32        122, R_VSRC(26), R_VSRC(11), 28
    R4_V_PERM_B32        123, R_VSRC(26), R_VSRC(11), R_VSRC(119)
    R4_DS_STORE_B32      127, 120, 0
    R4_DS_STORE_B32      127, 121, VTS
    R4_DS_STORE_B32      127, 122, (2 * VTS)
    R4_DS_STORE_B32      127, 123, (3 * VTS)
%endif
    R4_S_CMP_LT_U32      RW, R_IMM(2)
    R4_S_CBRANCH_SCC0    .st_done
    R4_V_ADD_NC_U32_E32  14, 102, 30
    R4_DS_STORE_B32      14, 116, 0
.st_done:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_MOV_B32         103, 24                    ; chunk to compute
    R4_S_ADD_CO_U32      24, 24, R_IMM(CHK)
    R4_S_CMP_LT_U32      24, 91
    R4_S_CBRANCH_SCC0    .no_pf
    COOP_ISSUE           nxt
.no_pf:
    R4_S_MOV_B32         104, 24                    ; next chunk
    R4_S_MOV_B32         24, 103                    ; s24 = t_cur for the HEAD compute body
    ; own chunk?  active && my_t_start <= t_cur < my_t_end
    R4_S_CMP_EQ_U32      97, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_chunk
    R4_S_CMP_LT_U32      24, 92
    R4_S_CBRANCH_SCC1    .skip_chunk
    R4_S_CMP_LT_U32      24, 49
    R4_S_CBRANCH_SCC0    .skip_chunk

%ifdef P7X_K64
    ; ===================== K64 compute: one online-softmax step over 64 keys (Agent T) =====================
    ; S tiles (rows = keys, lanes = q rows): S0 v64 (keys 0-15), S1 v88 (16-31), S2 v120 (32-47), S3 v96 (48-63).
    ; 128-VGPR map (16 waves x 4/SIMD -> <= 128): K / k-scale / v-scale operands of S3 and the PV B operand of
    ; d-tile 3 reuse v72 / v80 right after the instruction that last reads them (DS-load-after-WMMA-source pattern
    ; as in the non-K64 path: WMMA 88<-80 then ds_load 80).
    R4_V_ADD_NC_U32_E32  4, 102, 2                  ; K read base
    R4_V_ADD_NC_U32_E32  117, 102, 3                ; scales read base (KS; VS at +256)
    R4_V_ADD_NC_U32_E32  6, 102, 29                 ; V^T read base
    R4_DS_LOAD_B128      72, 4, 0                   ; K keys 0-15  -> v72
    R4_DS_LOAD_B128      76, 4, 16
    R4_DS_LOAD_B128      80, 4, (16 * 80)           ; K keys 16-31 -> v80
    R4_DS_LOAD_B128      84, 4, (16 * 80 + 16)
    R4_DS_LOAD_B128      104, 4, (32 * 80)          ; K keys 32-47 -> v104
    R4_DS_LOAD_B128      108, 4, (32 * 80 + 16)
    R4_S_WAIT_DSCNT      4
    P7_WMMA_FP8_C0       64, 72, 16                 ; S0 (last read of K0 in v72)
    R4_DS_LOAD_B128      72, 4, (48 * 80)           ; K keys 48-63 -> v72
    R4_DS_LOAD_B128      76, 4, (48 * 80 + 16)
    R4_S_WAIT_DSCNT      4
    P7_WMMA_FP8_C0       88, 80, 16                 ; S1
    R4_S_WAIT_DSCNT      2
    P7_WMMA_FP8_C0       120, 104, 16               ; S2
    R4_S_WAIT_DSCNT      0
    P7_WMMA_FP8_C0       96, 72, 16                 ; S3
    ; k_scale of keys 16g + 8h + j -> v72 / v80 / v104, then v72 again for S3 (K operands are consumed)
    R4_DS_LOAD_B128      72, 117, 0
    R4_DS_LOAD_B128      76, 117, 16
    R4_DS_LOAD_B128      80, 117, 64
    R4_DS_LOAD_B128      84, 117, 80
    R4_DS_LOAD_B128      104, 117, 128
    R4_DS_LOAD_B128      108, 117, 144
%macro K64_KSC 2 ; S base, kscale base: ks *= q_scale (v24); S *= ks  (same per-element ops as HEAD)
    %assign _r 0
    %rep 4
    PK_MUL               ((%2) + _r), 24, ((%2) + _r), 2
    PK_MUL               ((%1) + _r), ((%1) + _r), ((%2) + _r), 3
    %assign _r _r + 2
    %endrep
%endmacro
    R4_S_WAIT_DSCNT      4
    K64_KSC              64, 72                     ; last read of ks0 in v72
    R4_DS_LOAD_B128      72, 117, 192               ; ks keys 48-63 -> v72
    R4_DS_LOAD_B128      76, 117, 208
    R4_S_WAIT_DSCNT      4
    K64_KSC              88, 80
    R4_S_WAIT_DSCNT      2
    K64_KSC              120, 104
    R4_S_WAIT_DSCNT      0
    K64_KSC              96, 72

    ; interior chunk (no causal / window mask) iff t_cur >= t_max_start_true AND t_cur + 64 <= q_pos_min + 1
    R4_S_CMP_LT_U32      24, 51
    R4_S_CBRANCH_SCC1    .k64_do_mask
    R4_S_ADD_CO_U32      30, 24, R_IMM(64)
    R4_S_ADD_CO_U32      31, 47, R_IMM(1)
    R4_S_CMP_LT_U32      31, 30
    R4_S_CBRANCH_SCC0    .k64_no_mask
.k64_do_mask:
    R4_V_AND_B32_E32     10, R_IMM(7), 0
    R4_V_ADD_NC_U32_E32  10, 47, 10                 ; v10 = q_pos
    R4_V_MOV_B32_E32     11, R_IMM(0)               ; v11 = t_start (full attn)
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .k64_mask_prep
    R4_S_MOV_B32_LIT     30, 2048
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 10
    R4_V_MOV_B32_E32     15, 30
    R4_V_SUB_NC_U32_E32  15, R_VSRC(14), 15
    R4_V_CMP_LT_U32_E32  30, 14
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 15
.k64_mask_prep:
    R4_V_LSHLREV_B32_E32 14, R_IMM(3), 13
    R4_V_ADD_NC_U32_E32  14, 24, 14                 ; v14 = k_pos of S0 row j=0 (t + 8 * lane_half)
    R4_V_MOV_B32_E32     15, 29                     ; -inf
%macro K64_MASK 1
    %assign _j 0
    %rep 8
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    R4_V_CNDMASK_B32_E32 ((%1) + _j), R_VSRC((%1) + _j), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    R4_V_CNDMASK_B32_E32 ((%1) + _j), R_VSRC((%1) + _j), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    %assign _j _j + 1
    %endrep
%endmacro
    K64_MASK             64
    R4_V_ADD_NC_U32_E32  14, R_IMM(8), 14
    K64_MASK             88
    R4_V_ADD_NC_U32_E32  14, R_IMM(8), 14
    K64_MASK             120
    R4_V_ADD_NC_U32_E32  14, R_IMM(8), 14
    K64_MASK             96
.k64_no_mask:

%macro K64_ROWMAX 0 ; v11 = max over the 32 S values of this lane (S0..S3), temps v72-v82
    P7_V_MAX3_NUM_F32    72, 64, 65, 66
    P7_V_MAX3_NUM_F32    73, 67, 68, 69
    P7_V_MAX3_NUM_F32    74, 70, 71, 88
    P7_V_MAX3_NUM_F32    75, 89, 90, 91
    P7_V_MAX3_NUM_F32    76, 92, 93, 94
    P7_V_MAX3_NUM_F32    77, 95, 120, 121
    P7_V_MAX3_NUM_F32    78, 122, 123, 124
    P7_V_MAX3_NUM_F32    79, 125, 126, 127
    P7_V_MAX3_NUM_F32    80, 96, 97, 98
    P7_V_MAX3_NUM_F32    81, 99, 100, 101
    R4_V_MAX_NUM_F32_E32 82, R_VSRC(102), 103
    P7_V_MAX3_NUM_F32    72, 72, 73, 74
    P7_V_MAX3_NUM_F32    75, 75, 76, 77
    P7_V_MAX3_NUM_F32    78, 78, 79, 80
    R4_V_MAX_NUM_F32_E32 81, R_VSRC(81), 82
    P7_V_MAX3_NUM_F32    72, 72, 75, 78
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(72), 81
    P7_V_MOV             14, 11
    P7_V_PERMLANE16_SWAP 11, 14                     ; v14 = other lane half (same q row)
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14
%endmacro
    K64_ROWMAX
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(8), 11          ; v11 = m_new
    R4_V_SUB_F32_E32     10, R_VSRC(8), 11
    R4_V_EXP_F32_E32     10, R_VSRC(10)             ; v10 = alpha
    R4_V_MOV_B32_E32     8,  R_VSRC(11)             ; m = m_new
%macro K64_ALLPAIRS 1 ; %1 = macro taking a pair base
    %assign _b 0
    %rep 4
    %1 (64 + _b)
    %1 (88 + _b)
    %1 (120 + _b)
    %1 (96 + _b)
    %assign _b _b + 2
    %endrep
%endmacro
%macro K64_SUBM 1
    PK_SUBB              %1, %1, 10
%endmacro
%macro K64_EXP2 1
    R4_V_EXP_F32_E32     %1, R_VSRC(%1)
    R4_V_EXP_F32_E32     ((%1) + 1), R_VSRC((%1) + 1)
%endmacro
    K64_ALLPAIRS         K64_SUBM
    K64_ALLPAIRS         K64_EXP2
    R4_V_CMP_NE_U32_E32  R_F1, 10                   ; vcc = (alpha bits != 1.0f)
    R4_S_CBRANCH_VCCZ    .k64_resc_done
    ROW_BCAST8           80, 10, 15
    %assign _q 0
    %rep 4
    PK_MUL               (32 + _q), (80 + _q), (32 + _q), 3
    PK_MUL               (40 + _q), (80 + _q), (40 + _q), 3
    PK_MUL               (48 + _q), (80 + _q), (48 + _q), 3
    PK_MUL               (56 + _q), (80 + _q), (56 + _q), 3
    %assign _q _q + 2
    %endrep
.k64_resc_done:
    ; row sum of P (packed pair tree) -> l = l * alpha + sum
%macro PK_ADD 3 ; dst, a, b (pairs)
    dd (0xCC294000 | ((%1) & 0xFF))
    dd (0x18000000 | (128 << 18) | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro
    PK_ADD               72, 64, 66
    PK_ADD               74, 68, 70
    PK_ADD               76, 88, 90
    PK_ADD               78, 92, 94
    PK_ADD               80, 120, 122
    PK_ADD               82, 124, 126
    PK_ADD               84, 96, 98
    PK_ADD               86, 100, 102
    PK_ADD               72, 72, 74
    PK_ADD               76, 76, 78
    PK_ADD               80, 80, 82
    PK_ADD               84, 84, 86
    PK_ADD               72, 72, 76
    PK_ADD               80, 80, 84
    PK_ADD               72, 72, 80
    R4_V_ADD_F32_E32     11, R_VSRC(72), 73
    P7_V_MOV             15, 11
    P7_V_PERMLANE16_SWAP 11, 15
    R4_V_ADD_F32_E32     11, R_VSRC(11), 15
    R4_V_FMA_F32         9,  R_VSRC(9), R_VSRC(10), R_VSRC(11)

    ; v_scale of the 64 keys (VS = KS + 256) -> P *= vs
    R4_DS_LOAD_B128      72, 117, 256
    R4_DS_LOAD_B128      76, 117, 272
    R4_DS_LOAD_B128      80, 117, 320
    R4_DS_LOAD_B128      84, 117, 336
    R4_DS_LOAD_B128      104, 117, 384
    R4_DS_LOAD_B128      108, 117, 400
%macro K64_VSC 2
    %assign _r 0
    %rep 4
    PK_MUL               ((%1) + _r), ((%1) + _r), ((%2) + _r), 3
    %assign _r _r + 2
    %endrep
%endmacro
    R4_S_WAIT_DSCNT      4
    K64_VSC              64, 72                     ; last read of vs0 in v72
    R4_DS_LOAD_B128      72, 117, 448               ; vs keys 48-63 -> v72
    R4_DS_LOAD_B128      76, 117, 464
    R4_S_WAIT_DSCNT      4
    K64_VSC              88, 80
    R4_S_WAIT_DSCNT      2
    K64_VSC              120, 104
    R4_S_WAIT_DSCNT      0
    K64_VSC              96, 72

    ; per-row pv_max over the 64 keys -> FP8 P scale (p_scale in v104-111 via DPP broadcast, inv in v14)
    K64_ROWMAX
    ; pv_max < 2^-118 (bits <u 0x04800000; pv_max >= 0, incl. 0 and denormals) -> p_scale = inv_p = 1 (Agent T, pvden).
    ; inv_p = 440*rcp(pv_max) overflows f32 for pv_max < 440/FLT_MAX ~ 1.29e-36 -> inf, 0*inf = NaN in Pv -> O NaN.
    R4_V_CMP_GT_U32_E32  0xFF, 11                   ; vcc = 0x04800000 >u bits(pv_max)
    dd 0x04800000
    R4_V_MUL_F32_E32     10, 27, 11
    R4_V_MOV_B32_E32     15, R_F1
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 15         ; v10 = p_scale
    R4_V_RCP_F32_E32     14, R_VSRC(11)
    R4_V_MUL_F32_E32     14, 26, 14
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15         ; v14 = inv_p_scale
    ROW_BCAST8           104, 10, 15
%macro K64_INVP 1
    PK_MUL               %1, %1, 14, 1
%endmacro
    K64_ALLPAIRS         K64_INVP

    ; quantize -> FP8; S0|S2 and S1|S3 are paired so one permlane16 swap per VGPR pair yields the K=64 A operand:
    ; lanes 0-15 hold keys 0-31, lanes 16-31 keys 32-63 (v64..v71 = key bytes 0-3, 4-7, ..., 28-31 of each half)
    G1250_V_CVT_PK_FP8_F32_LO 64, 64, 65
    G1250_V_CVT_PK_FP8_F32_HI 64, 66, 67
    G1250_V_CVT_PK_FP8_F32_LO 65, 68, 69
    G1250_V_CVT_PK_FP8_F32_HI 65, 70, 71
    G1250_V_CVT_PK_FP8_F32_LO 66, 120, 121
    G1250_V_CVT_PK_FP8_F32_HI 66, 122, 123
    G1250_V_CVT_PK_FP8_F32_LO 67, 124, 125
    G1250_V_CVT_PK_FP8_F32_HI 67, 126, 127
    G1250_V_CVT_PK_FP8_F32_LO 68, 88, 89
    G1250_V_CVT_PK_FP8_F32_HI 68, 90, 91
    G1250_V_CVT_PK_FP8_F32_LO 69, 92, 93
    G1250_V_CVT_PK_FP8_F32_HI 69, 94, 95
    G1250_V_CVT_PK_FP8_F32_LO 70, 96, 97
    G1250_V_CVT_PK_FP8_F32_HI 70, 98, 99
    G1250_V_CVT_PK_FP8_F32_LO 71, 100, 101
    G1250_V_CVT_PK_FP8_F32_HI 71, 102, 103
    P7_V_PERMLANE16_SWAP 64, 66
    P7_V_PERMLANE16_SWAP 65, 67
    P7_V_PERMLANE16_SWAP 68, 70
    P7_V_PERMLANE16_SWAP 69, 71

    ; PV: d-tile dt B operand = V^T rows dt*16 + lane_row, keys 32*lane_half .. +31 (2x ds_load_b128); one K=64 WMMA each
    ; B of d-tiles 0 / 1 / 2 -> v80 / v88 / v120 (S1, S2 f32 are dead after the FP8 conversion); d-tile 3 -> v80
    ; once the d-tile-0 WMMA has read it. O tiles -> v72 / v96 (S3 f32 dead after the conversion).
    R4_DS_LOAD_B128      80, 6, 0
    R4_DS_LOAD_B128      84, 6, 16
    R4_DS_LOAD_B128      88, 6, 1024
    R4_DS_LOAD_B128      92, 6, 1040
    R4_DS_LOAD_B128      120, 6, 2048
    R4_DS_LOAD_B128      124, 6, 2064
    R4_S_WAIT_DSCNT      2
    P7_WMMA_FP8_C0       72, 64, 80                 ; d-tile 0 (last read of B0 in v80)
    P7_WMMA_FP8_C0       96, 64, 88                 ; d-tile 1
    R4_DS_LOAD_B128      80, 6, 3072                ; B of d-tile 3 -> v80
    R4_DS_LOAD_B128      84, 6, 3088
    dd 0x7E000000                                   ; v_nop: WMMA -> dependent VALU guard
    PV_ACC_PK            32, 72
    PV_ACC_PK            40, 96
    R4_S_WAIT_DSCNT      0
    P7_WMMA_FP8_C0       72, 64, 120
    P7_WMMA_FP8_C0       96, 64, 80
    dd 0x7E000000                                   ; v_nop: WMMA -> dependent VALU guard
    PV_ACC_PK            48, 72
    PV_ACC_PK            56, 96
%else
    R4_V_ADD_NC_U32_E32  4, 102, 2                  ; K read base
    R4_V_ADD_NC_U32_E32  117, 102, 3                  ; scales read base (v117: v1 stays the bpermute addr)
%ifdef P7X_PK
    ; ZC: QK WMMAs with C = inline 0 instead of 16 v_mov zeroes (+0 either way: bit-exact)
    R4_DS_LOAD_B128      72, 4, 0
    R4_DS_LOAD_B128      76, 4, 16
    R4_DS_LOAD_B128      80, 4, (16 * 80)
    R4_DS_LOAD_B128      84, 4, (16 * 80 + 16)
    R4_S_WAIT_DSCNT      0
    P7_WMMA_FP8_C0       64, 72, 16
    P7_WMMA_FP8_C0       88, 80, 16
%else
    %assign _r 64
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    R4_V_MOV_B32_E32     (_r + 24), R_IMM(0)
    %assign _r _r + 1
    %endrep
    R4_DS_LOAD_B128      72, 4, 0
    R4_DS_LOAD_B128      76, 4, 16
    R4_DS_LOAD_B128      80, 4, (16 * 80)
    R4_DS_LOAD_B128      84, 4, (16 * 80 + 16)
    R4_S_WAIT_DSCNT      0
    G1250_V_WMMA_F32_16X16X64_FP8 64, 72, 16, 64
    G1250_V_WMMA_F32_16X16X64_FP8 88, 80, 16, 88
%endif
    R4_V_ADD_NC_U32_E32  6, 102, 29                 ; V operand base (also 1-VALU WMMA WAR gap)
    ; k_scale keys 8h..8h+7 -> S0 (HEAD: bpermute of k_scale[lane]; same values)
    R4_DS_LOAD_B128      80, 117, 0
    R4_DS_LOAD_B128      84, 117, 16
    R4_S_WAIT_DSCNT      0
%ifdef P7X_PK
    %assign _r 0
    %rep 4
    PK_MUL               (80 + _r), 24, (80 + _r), 2
    PK_MUL               (64 + _r), (64 + _r), (80 + _r), 3
    %assign _r _r + 2
    %endrep
%else
    %assign _r 0
    %rep 8
    R4_V_MUL_F32_E32     (80 + _r), R_VSRC(24), (80 + _r)
    R4_V_MUL_F32_E32     (64 + _r), R_VSRC(64 + _r), (80 + _r)
    %assign _r _r + 1
    %endrep
%endif
    R4_DS_LOAD_B128      80, 117, 64
    R4_DS_LOAD_B128      84, 117, 80
    R4_S_WAIT_DSCNT      0
%ifdef P7X_PK
    %assign _r 0
    %rep 4
    PK_MUL               (80 + _r), 24, (80 + _r), 2
    PK_MUL               (88 + _r), (88 + _r), (80 + _r), 3
    %assign _r _r + 2
    %endrep
%else
    %assign _r 0
    %rep 8
    R4_V_MUL_F32_E32     (80 + _r), R_VSRC(24), (80 + _r)
    R4_V_MUL_F32_E32     (88 + _r), R_VSRC(88 + _r), (80 + _r)
    %assign _r _r + 1
    %endrep
%endif

    ; Fast interior tile check: skip mask iff t_cur >= t_max_start_true AND t_cur + 32 <= q_pos_min + 1
    R4_S_CMP_LT_U32      24, 51
    R4_S_CBRANCH_SCC1    .do_mask
    R4_S_ADD_CO_U32      30, 24, R_IMM(32)
    R4_S_ADD_CO_U32      31, 47, R_IMM(1)
    R4_S_CMP_LT_U32      31, 30
    R4_S_CBRANCH_SCC0    .no_mask

.do_mask:
    R4_V_AND_B32_E32     10, R_IMM(7), 0
    R4_V_ADD_NC_U32_E32  10, 47, 10                 ; v10 = v_qpos
    R4_V_MOV_B32_E32     11, R_IMM(0)               ; v11 = v_tstart = 0
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .mask_lp_prep
    R4_S_MOV_B32_LIT     30, 2048
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 10
    R4_V_MOV_B32_E32     15, 30
    R4_V_SUB_NC_U32_E32  15, R_VSRC(14), 15
    R4_V_CMP_LT_U32_E32  30, 14
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 15

.mask_lp_prep:
    ; S0 (v[64..71]) has k_pos = t_cur + 8*lane_half + 0..7
    R4_V_LSHLREV_B32_E32 14, R_IMM(3), 13
    R4_V_ADD_NC_U32_E32  14, 24, 14                 ; v14 = k_pos0
    R4_V_MOV_B32_E32     15, 29                     ; -inf
    %assign _j 0
    %rep 8
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    R4_V_CNDMASK_B32_E32 (64 + _j), R_VSRC(64 + _j), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    R4_V_CNDMASK_B32_E32 (64 + _j), R_VSRC(64 + _j), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    %assign _j _j + 1
    %endrep
    ; S1 (v[88..95]) has k_pos = t_cur + 16 + 8*lane_half + 0..7
    R4_V_ADD_NC_U32_E32  14, R_IMM(8), 14           ; v14 = k_pos0 + 16
    %assign _j 0
    %rep 8
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    R4_V_CNDMASK_B32_E32 (88 + _j), R_VSRC(88 + _j), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    R4_V_CNDMASK_B32_E32 (88 + _j), R_VSRC(88 + _j), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    %assign _j _j + 1
    %endrep
.no_mask:

    ; Online Softmax across all 32 keys (S0 in v[64..71], S1 in v[88..95])
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(64), 65
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(66), 67
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(68), 69
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(70), 71
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(15), 10
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 15

    R4_V_MAX_NUM_F32_E32 14, R_VSRC(88), 89
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(90), 91
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(92), 93
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(94), 95
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 15
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 10
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14

%ifdef P7F_SWAP
    P7_V_MOV             14, 11
    P7_V_PERMLANE16_SWAP 11, 14
%else
    R4_DS_BPERMUTE_B32   14, 1, 11
    R4_S_WAIT_DSCNT      0
%endif
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(8), 11          ; v11 = m_new

    R4_V_SUB_F32_E32     10, R_VSRC(8), 11
    R4_V_EXP_F32_E32     10, R_VSRC(10)             ; v10 = alpha
    R4_V_MOV_B32_E32     8,  R_VSRC(11)             ; m = m_new

%ifdef P7X_PK
    %assign _j 0
    %rep 4
    PK_SUBB              (64 + _j), (64 + _j), 10
    PK_SUBB              (88 + _j), (88 + _j), 10
    %assign _j _j + 2
    %endrep
%else
    %assign _j 0
    %rep 8
    R4_V_SUB_F32_E32     (64 + _j), R_VSRC(64 + _j), 11
    R4_V_SUB_F32_E32     (88 + _j), R_VSRC(88 + _j), 11
    %assign _j _j + 1
    %endrep
%endif

    ; Read alpha[0..7] -> s[32:39] and rescale O_acc interleaved with exp2
%ifdef P7F_SKIP
    %assign _q 0
    %rep 8
    R4_V_EXP_F32_E32     (64 + _q), R_VSRC(64 + _q)
    R4_V_EXP_F32_E32     (88 + _q), R_VSRC(88 + _q)
    %assign _q _q + 1
    %endrep
    R4_V_CMP_NE_U32_E32  R_F1, 10                   ; vcc = (alpha bits != 1.0f)
    R4_S_CBRANCH_VCCZ    .resc_done
%ifdef P7X_DPPB
    ROW_BCAST8           80, 10, 15
%else
    %assign _q 0
    %rep 8
    G1250_V_READLANE_B32_IMM (32 + _q), 10, _q
    G1250_V_READLANE_B32_IMM (70 + _q), 10, (8 + _q)
    %assign _q _q + 1
    %endrep
    R4_S_MOV_B32         S_VCC_LO, 93
    %assign _q 0
    %rep 8
    R4_V_MOV_B32_E32     (80 + _q), (70 + _q)
    R4_V_CNDMASK_B32_E32 (80 + _q), (32 + _q), (80 + _q)
    %assign _q _q + 1
    %endrep
%endif
%ifdef P7X_PK
    %assign _q 0
    %rep 4
    PK_MUL               (32 + _q), (80 + _q), (32 + _q), 3
    PK_MUL               (40 + _q), (80 + _q), (40 + _q), 3
    PK_MUL               (48 + _q), (80 + _q), (48 + _q), 3
    PK_MUL               (56 + _q), (80 + _q), (56 + _q), 3
    %assign _q _q + 2
    %endrep
%else
    %assign _q 0
    %rep 8
    R4_V_MUL_F32_E32     (32 + _q), R_VSRC(80 + _q), (32 + _q)
    R4_V_MUL_F32_E32     (40 + _q), R_VSRC(80 + _q), (40 + _q)
    R4_V_MUL_F32_E32     (48 + _q), R_VSRC(80 + _q), (48 + _q)
    R4_V_MUL_F32_E32     (56 + _q), R_VSRC(80 + _q), (56 + _q)
    %assign _q _q + 1
    %endrep
%endif
.resc_done:
%else
    ; alpha rows: s[32+q] = alpha(lane q) (head A), s[70+q] = alpha(lane 8+q) (head B)
    %assign _q 0
    %rep 8
    G1250_V_READLANE_B32_IMM (32 + _q), 10, _q
    G1250_V_READLANE_B32_IMM (70 + _q), 10, (8 + _q)
    %assign _q _q + 1
    %endrep
    R4_S_MOV_B32         S_VCC_LO, 93
    %assign _q 0
    %rep 8
    R4_V_MOV_B32_E32     (80 + _q), (70 + _q)
    R4_V_CNDMASK_B32_E32 (80 + _q), (32 + _q), (80 + _q)   ; lanes 0-15: A row q, 16-31: B row q
    %assign _q _q + 1
    %endrep

    %assign _q 0
    %rep 8
    R4_V_EXP_F32_E32     (64 + _q), R_VSRC(64 + _q)
    R4_V_MUL_F32_E32     (32 + _q), R_VSRC(80 + _q), (32 + _q)
    R4_V_MUL_F32_E32     (40 + _q), R_VSRC(80 + _q), (40 + _q)
    R4_V_EXP_F32_E32     (88 + _q), R_VSRC(88 + _q)
    R4_V_MUL_F32_E32     (48 + _q), R_VSRC(80 + _q), (48 + _q)
    R4_V_MUL_F32_E32     (56 + _q), R_VSRC(80 + _q), (56 + _q)
    %assign _q _q + 1
    %endrep
%endif

    ; Sum P (unscaled!) -> update l = l * alpha + l_tile
    R4_V_ADD_F32_E32     14, R_VSRC(64), 65
    R4_V_ADD_F32_E32     15, R_VSRC(66), 67
    R4_V_ADD_F32_E32     11, R_VSRC(68), 69
    R4_V_ADD_F32_E32     14, R_VSRC(14), 15
    R4_V_ADD_F32_E32     15, R_VSRC(70), 71
    R4_V_ADD_F32_E32     11, R_VSRC(11), 15
    R4_V_ADD_F32_E32     14, R_VSRC(14), 11

    R4_V_ADD_F32_E32     15, R_VSRC(88), 89
    R4_V_ADD_F32_E32     11, R_VSRC(90), 91
    R4_V_ADD_F32_E32     15, R_VSRC(15), 11
    R4_V_ADD_F32_E32     11, R_VSRC(92), 93
    R4_V_ADD_F32_E32     15, R_VSRC(15), 11
    R4_V_ADD_F32_E32     11, R_VSRC(94), 95
    R4_V_ADD_F32_E32     15, R_VSRC(15), 11
    R4_V_ADD_F32_E32     11, R_VSRC(14), 15

%ifdef P7F_SWAP
    P7_V_MOV             15, 11
    P7_V_PERMLANE16_SWAP 11, 15
%else
    R4_DS_BPERMUTE_B32   15, 1, 11
    R4_S_WAIT_DSCNT      0
%endif
    R4_V_ADD_F32_E32     11, R_VSRC(11), 15
    R4_V_FMA_F32         9,  R_VSRC(9), R_VSRC(10), R_VSRC(11)

    ; v_scale for keys 8h..8h+7 (S0) and 16+8h.. (S1) straight from the shared LDS tile (== HEAD's bpermute values)
    R4_DS_LOAD_B128      80, 117, 128
    R4_DS_LOAD_B128      84, 117, 144
    R4_S_WAIT_DSCNT      0
%ifdef P7X_PK
    %assign _r 0
    %rep 4
    PK_MUL               (64 + _r), (64 + _r), (80 + _r), 3
    %assign _r _r + 2
    %endrep
%else
    %assign _r 0
    %rep 8
    R4_V_MUL_F32_E32     (64 + _r), R_VSRC(64 + _r), (80 + _r)
    %assign _r _r + 1
    %endrep
%endif
    R4_DS_LOAD_B128      80, 117, 192
    R4_DS_LOAD_B128      84, 117, 208
    R4_S_WAIT_DSCNT      0
%ifdef P7X_PK
    %assign _r 0
    %rep 4
    PK_MUL               (88 + _r), (88 + _r), (80 + _r), 3
    %assign _r _r + 2
    %endrep
%else
    %assign _r 0
    %rep 8
    R4_V_MUL_F32_E32     (88 + _r), R_VSRC(88 + _r), (80 + _r)
    %assign _r _r + 1
    %endrep
%endif


    ; Compute per-row pv_max across all 32 keys (Pv >= 0 always!) -> p_scale[0..7] in s[32:39]
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(64), 65
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(66), 67
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(68), 69
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(70), 71
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(15), 10
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 15

    R4_V_MAX_NUM_F32_E32 14, R_VSRC(88), 89
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(90), 91
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(92), 93
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(94), 95
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 15
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 10
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14

%ifdef P7F_SWAP
    P7_V_MOV             14, 11
    P7_V_PERMLANE16_SWAP 11, 14
%else
    R4_DS_BPERMUTE_B32   14, 1, 11
    R4_S_WAIT_DSCNT      0
%endif
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14         ; v11 = pv_max

    ; pv_max < 2^-118 (bits <u 0x04800000; pv_max >= 0, incl. 0 and denormals) -> p_scale = inv_p = 1 (Agent T, pvden).
    ; inv_p = 440*rcp(pv_max) overflows f32 for pv_max < 440/FLT_MAX ~ 1.29e-36 -> inf, 0*inf = NaN in Pv -> O NaN.
    R4_V_CMP_GT_U32_E32  0xFF, 11                   ; vcc = 0x04800000 >u bits(pv_max)
    dd 0x04800000
    R4_V_MUL_F32_E32     10, 27, 11
    R4_V_MOV_B32_E32     15, R_F1
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 15         ; v10 = p_scale
    R4_V_RCP_F32_E32     14, R_VSRC(11)
    R4_V_MUL_F32_E32     14, 26, 14
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15         ; v14 = inv_p_scale

%ifdef P7X_DPPB
    ROW_BCAST8           104, 10, 15                ; v15 (1.0f) is free after inv_p_scale
%else
    %assign _q 0
    %rep 8
    G1250_V_READLANE_B32_IMM (32 + _q), 10, _q      ; p_scale head A row q
    G1250_V_READLANE_B32_IMM (70 + _q), 10, (8 + _q) ; p_scale head B row q
    %assign _q _q + 1
    %endrep
    R4_S_MOV_B32         S_VCC_LO, 93
    %assign _q 0
    %rep 8
    R4_V_MOV_B32_E32     (104 + _q), (70 + _q)
    R4_V_CNDMASK_B32_E32 (104 + _q), (32 + _q), (104 + _q) ; v[104+q] = per-lane-half p_scale row q
    %assign _q _q + 1
    %endrep
%endif

    ; Quantize Pv -> FP8 E4M3 in v[64:71] (lane_half=0 holds all 32 keys, lane_half=1 zeroed!)
%ifdef P7X_PK
    %assign _r 0
    %rep 4
    PK_MUL               (64 + _r), (64 + _r), 14, 1
    PK_MUL               (88 + _r), (88 + _r), 14, 1
    %assign _r _r + 2
    %endrep
%else
    %assign _r 0
    %rep 8
    R4_V_MUL_F32_E32     (64 + _r), R_VSRC(64 + _r), 14
    R4_V_MUL_F32_E32     (88 + _r), R_VSRC(88 + _r), 14
    %assign _r _r + 1
    %endrep
%endif

    G1250_V_CVT_PK_FP8_F32_LO 64, 64, 65
    G1250_V_CVT_PK_FP8_F32_HI 64, 66, 67
    G1250_V_CVT_PK_FP8_F32_LO 65, 68, 69
    G1250_V_CVT_PK_FP8_F32_HI 65, 70, 71

    G1250_V_CVT_PK_FP8_F32_LO 68, 88, 89
    G1250_V_CVT_PK_FP8_F32_HI 68, 90, 91
    G1250_V_CVT_PK_FP8_F32_LO 69, 92, 93
    G1250_V_CVT_PK_FP8_F32_HI 69, 94, 95

%ifdef P7F_SWAP
    P7_V_PERMLANE16_SWAP 64, 66                     ; v66.row0 = v64.row1 (row1s zeroed below)
    P7_V_PERMLANE16_SWAP 65, 67
    P7_V_PERMLANE16_SWAP 68, 70
    P7_V_PERMLANE16_SWAP 69, 71
%else
    R4_DS_BPERMUTE_B32   66, 1, 64                  ; k=8..11 into lane_half=0
    R4_DS_BPERMUTE_B32   67, 1, 65                  ; k=12..15
    R4_DS_BPERMUTE_B32   70, 1, 68                  ; k=24..27
    R4_DS_BPERMUTE_B32   71, 1, 69                  ; k=28..31
    R4_S_WAIT_DSCNT      0
%endif

    ; Zero v[64:71] in lane_half=1 (K=32..63 of 16x16x64 FP8 WMMA = 0)
    R4_V_CMP_LT_U32_E32  R_IMM(15), 0               ; vcc = (lane >= 16)
    R4_V_MOV_B32_E32     15, R_IMM(0)
    %assign _r 64
    %rep 8
    R4_V_CNDMASK_B32_E32 _r, R_VSRC(_r), 15
    %assign _r _r + 1
    %endrep

%ifdef P7X_VT
    ; V^T: B operand of d-tile dt = V^T rows dt + lane_row, keys 0-15 | 16-31 (2x ds_load_b128). Two d-tiles per
    ; round into O tiles v72 / v96. WMMA -> dependent VALU guard: one v_nop (a VALU, as LLVM emits) after the WMMA pair;
    ; SALU s_nop wait states are not equivalent (Agent P p7s10/p7s11: 2x s_nop 15 gave intermittent wrong O dims, v_nop
    ; 0/1200). Timing-only, no arithmetic change.
    R4_DS_LOAD_B128      80, 6, 0
    R4_DS_LOAD_B128      84, 6, 16
    R4_DS_LOAD_B128      88, 6, 512
    R4_DS_LOAD_B128      92, 6, 528
    R4_S_WAIT_DSCNT      0
    P7_WMMA_FP8_C0       72, 64, 80
    P7_WMMA_FP8_C0       96, 64, 88
    dd 0x7E000000                                   ; v_nop: WMMA -> dependent VALU guard (see below)
%ifdef P7X_PK
    PV_ACC_PK            32, 72
%else
    PV_ACC_T             32, 72
%endif
%ifdef P7X_PK
    PV_ACC_PK            40, 96
%else
    PV_ACC_T             40, 96
%endif
    R4_DS_LOAD_B128      80, 6, 1024
    R4_DS_LOAD_B128      84, 6, 1040
    R4_DS_LOAD_B128      88, 6, 1536
    R4_DS_LOAD_B128      92, 6, 1552
    R4_S_WAIT_DSCNT      0
    P7_WMMA_FP8_C0       72, 64, 80
    P7_WMMA_FP8_C0       96, 64, 88
    dd 0x7E000000                                   ; v_nop: WMMA -> dependent VALU guard (see below)
%ifdef P7X_PK
    PV_ACC_PK            48, 72
%else
    PV_ACC_T             48, 72
%endif
%ifdef P7X_PK
    PV_ACC_PK            56, 96
%else
    PV_ACC_T             56, 96
%endif
%else
    ; Pipelined 4 d-tiles: overlap next PV_LOAD_DT between WMMA and FMAC (hides WMMA RAW + LDS latency!)
    PV_LOAD_DT           0
    R4_S_WAIT_DSCNT      0
    PV_PERM_WMMA
    PV_LOAD_DT           16
    PV_ACC               32

    R4_S_WAIT_DSCNT      0
    PV_PERM_WMMA
    PV_LOAD_DT           32
    PV_ACC               40

    R4_S_WAIT_DSCNT      0
    PV_PERM_WMMA
    PV_LOAD_DT           48
    PV_ACC               48

    R4_S_WAIT_DSCNT      0
    PV_PERM_WMMA
    ; (WMMA -> VALU guard: v_nop at the end of PV_PERM_WMMA replaces the former 2x s_nop 15 here)
    PV_ACC               56
%endif

%endif ; P7X_K64
.skip_chunk:
    R4_S_MOV_B32         24, 104
    R4_S_XOR_B32         102, 102, R_IMM(0)
    R4_S_MOV_B32_LIT     30, KVBUF
    R4_S_XOR_B32         102, 102, 30
    R4_S_CMP_LT_U32      24, 91
    R4_S_CBRANCH_SCC1    .chunk_lp

    R4_S_CMP_EQ_U32      97, R_IMM(0)
    R4_S_CBRANCH_SCC0    .loop_done
    R4_S_ENDPGM
.loop_done:
    ; ========================================================================
    ; Epilogue: O rows of head A in lanes 0-15, head B in lanes 16-31 -> wave LDS (A at +0, B at +2176)
    ; ========================================================================
    R4_S_MOV_B32_LIT     30, WAVE_LDS
    R4_S_MUL_I32         31, 3, 30                  ; s31 = lds_wave_base
    R4_S_MOV_B32_LIT     30, V_WAVE_STRIDE
    R4_V_MUL_LO_U32      15, R_VSRC(13), 30         ; lane_half * 2176
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 12           ; lane_row * 4
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 15
    R4_V_ADD_NC_U32_E32  14, 31, 14
    R4_S_MOV_B32_LIT     32, 256
    %assign _q 0
    %rep 8
    R4_DS_STORE_B32      14, (32 + _q), 0
    R4_DS_STORE_B32      14, (40 + _q), 64
    R4_DS_STORE_B32      14, (48 + _q), 128
    R4_DS_STORE_B32      14, (56 + _q), 192
    %if _q < 7
    R4_V_ADD_NC_U32_E32  14, 32, 14
    %endif
    %assign _q _q + 1
    %endrep

    ; m, l: lane n < 16 holds (head n >> 3, token n & 7)
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_l_st
    R4_V_LSHRREV_B32_E32 15, R_IMM(3), 0
    R4_S_MOV_B32_LIT     30, V_WAVE_STRIDE
    R4_V_MUL_LO_U32      15, R_VSRC(15), 30
    R4_V_AND_B32_E32     14, R_IMM(7), 0
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 14
    R4_V_ADD_NC_U32_E32  15, R_VSRC(15), 14
    R4_V_ADD_NC_U32_E32  15, 31, 15
    R4_DS_STORE_B32      15, 9, 2048                ; l at +2048
    R4_DS_STORE_B32      15, 8, 2080                ; m at +2080
.skip_l_st:
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_S_WAIT_DSCNT      0

    R4_S_MOV_B32         80, 4
    R4_S_MOV_B32         81, 5
    R4_S_MOV_B32         82, 12
    R4_S_MOV_B32         83, 13
    R4_S_LSHL_B32        35, 17, R_IMM(8)           ; o_tok_stride = q_heads_pg * 256
    R4_S_LSHL_B32        36, 17, R_IMM(3)           ; ml_tok_stride = q_heads_pg * 8
    R4_V_LSHLREV_B32_E32 1,  R_IMM(3), 0            ; v1 = lane * 8
    R4_V_MOV_B32_E32     16, R_IMM(0)
    EPI_HEAD             0
    EPI_HEAD             1
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

