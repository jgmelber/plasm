; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; LANDING CANDIDATE: P7X T=2 — FP8-KV extend attention for full-attn layers.
; Standalone copy of serving/p7r/k_p7x.asm (-DP7X_T=2, p7r_isa.inc inlined); byte-identical to the t0c-tested
; k_p7x2g.bin. Bit-exact vs k_cb_gqa_mixed_splitkv_fp8 on the tiles it covers (O_part/ml_part bits identical).
; Engine: one dispatch per multi-tile extend run (all tiles = one request), attn_tiles_ptr offset to the run's
; first tile, n_tiles = run length, +0x6C tile_base = 0; block 256, grid ceil(n/2)*kv*n_splits*256, LDS 45120.
; Agent T (PK4): default is now T=4 -> block 512, grid ceil(n/4)*kv*n_splits*512, LDS 80000 (muse_batch_816b.asm).
; Agent T (K64, user-approved 64-key FP8 P-scale block): default = 64-key softmax steps (LDS 89216).
; -DP7X_NO_K64 builds the bit-exact PK4 kernel (32-key steps, LDS 80000) = serving/build/k_cb_gqa_extend_pk4_fp8.bin;
; the engine loads it instead when PLASM_CB_P7X_K64=0 (muse_batch_816b.asm). Same block 512 / grid ceil(n/4).
%ifndef P7X_NO_K64
%define P7X_K64
%endif
%ifdef P7X_K64
%define P7X_T 4                                     ; K64 (Agent T): 64-key softmax steps, waves 8-15 load keys 32-63
; Agent T (extend 2x, step 1) K64 default = O^T PV (P7X_OT) + bit-exact reschedule (P7X_RS) + s_delay_alu hints (P7X_DA):
; bit-exact vs the first K64 landing (4b1965c3); y2 T0 -15% at 2048-row chunks over 16K-160K. -DP7X_K64_V1 builds the
; first K64 landing (A/B); P7X_OT / P7X_RS / P7X_DA can then be added one by one.
%ifndef P7X_K64_V1
%define P7X_OT
%define P7X_RS
%define P7X_DA
; Agent T (extend 2x, step 2) K64 default = P7X_M2 (8 waves x two 16-row M-tiles, 256 VGPRs) + P7X_BAL (balanced loader: each
; wave loads 1/8 of every chunk from one KV page; page id prefetched a chunk ahead) + P7X_VP (V^T LDS rows padded to 80 B) +
; P7X_OOL (partial-chunk loader / causal mask / O rescale out of line): bit-exact vs step 1 (e1e9078, b2dd8f40); T0 @2048-row
; chunks -23% (8K) .. -28% (160K).
; Agent T (extend 2x, step 3) + P7X_AS (K / V / scales global -> LDS with global_load_async_to_lds into a 4-buffer ring, prefetch
; distance 2, split barrier; V row-major in LDS, V^T WMMA operand via ds_load_tr8_b64) + P7X_AS_HP (rows of keys 32-63 at +128 B)
; + P7X_RC (single-compare own-chunk / interior checks) + P7X_LS (lean per-step loader SALU): bit-exact vs step 1 and step 2;
; T0 @2048-row chunks a further -10% (8K) .. -11% (160K) vs step 2.
; Launch: block 256, grid ceil(n/4) * kv_heads_pg * n_splits * 256, LDS 113792 (step 2 with -DP7X_NO_AS: LDS 91264; step 4 LS2: 135296; -DP7X_FOLD opt-in experimental, NOT default).
; -DP7X_NO_M2 builds the step-1 kernel (block 512, LDS 89216) for A/B.
%ifndef P7X_NO_M2
%define P7X_M2
%define P7X_BAL
%define P7X_VP
%define P7X_OOL
%ifndef P7X_NO_AS
%define P7X_AS
%define P7X_AS_HP
%define P7X_RC
%define P7X_LS
; Agent T (extend 2x, step 4) P7X_LS2 (fewer loader SALU per wave-step: ring offsets by add+and with KVBUF padded to 16384, issue chunk
; kept in s103, u64 adds via s[54:55]): BIT-EXACT vs step 3, T0 -0.9..-1.6%; LDS 135296. -DP7X_NO_LS2 builds step 3 (LDS 113792).
%ifndef P7X_NO_LS2
%define P7X_LS2
%endif
%endif
; Agent T (extend 2x, step 4) P7X_FOLD (EQUIV-class, NOT bit-exact): q_scale moves from the per-key S*(ks*qs) multiplies into the exp
; argument (S*ks fused with qs and -m_new in one v_pk_fma), m_chunk = qs*max(S*ks): -32 v_pk_mul +2 v_mul per wave-step. EQUIV gate:
; FP64 REF p99/max/relL2 ratio 1.00000 vs LS2 over 36 cells, BUT e2e CB-path NLL (nlx4, 840 cuts / 20 docs) +0.57 % [CI95 -0.35, +1.83] with 360/840
; per-cut logprobs changed (max |dlp| 1.59): EQUIV item 4 FAIL (|delta| > 0.2 %). OPT-IN ONLY (-DP7X_FOLD), not a default.
%endif
%endif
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
%ifdef P7X_RS
%ifndef P7X_OT
%error "P7X_RS needs P7X_OT"
%endif
%endif
%ifdef P7X_OT
%ifndef P7X_K64
%error "P7X_OT needs P7X_K64 (the PK path accumulates O, not O^T)"
%endif
%endif
%ifdef P7X_DA
%ifndef P7X_RS
%error "P7X_DA hints were placed for the P7X_OT + P7X_RS instruction stream"
%endif
%endif
%ifdef P7X_M2
%ifndef P7X_DA
%error "P7X_M2 is built on the K64 OT + RS + DA kernel"
%endif
%endif
; P7X_DA (Agent T): s_delay_alu instid0(VALU_DEP_n = 1-4 / TRANS32_DEP_k = 5-7) before VALU instructions that read a result
; of one of the previous 4 VALU (3 transcendental) instructions. Without it a dependent VALU stalls the whole SIMD; with it
; the SQ issues other waves meanwhile (u4: dependent chains of 4 waves/SIMD 2.0-2.1x faster). Hint only: the hardware
; interlock still orders the data, so results are bit-identical. Placed with ext/tools/place_da.py (delay_alu.py model).
%macro P7_DA 1
%ifdef P7X_DA
    dd (0xBF870000 | (%1))
%endif
%endmacro
; P7_DA2: s_delay_alu hints placed for the P7X_M2 instruction stream only (place_da.py --macro P7_DA2)
%macro P7_DA2 1
%ifdef P7X_M2
    dd (0xBF870000 | (%1))
%endif
%endmacro
; P7_DAP: s_delay_alu hints for the PK4 / T2 instruction stream (-DP7X_DAP; identical hints for T=4 and T=2; placed with place_da.py --macro P7_DAP on the LPT build,
; conflict sites (hints differ per expansion) use per-site counters _DAC<line>). Hint only: the hardware interlock still orders the data.
%macro P7_DAP 1
%ifdef P7X_DAP
    dd (0xBF870000 | (%1))
%endif
%endmacro
%ifndef P7X_T
%define P7X_T 4
%endif
%if P7X_T == 4
%define P7X_LOG2T 2
%elif P7X_T == 2
%define P7X_LOG2T 1
%elif P7X_T == 8
%define P7X_LOG2T 3
%endif
%define P7X_NW (P7X_T * 4)
; P7X_NWV = waves per WG (P7X_NW = 16-row M-tiles per WG = epilogue LDS regions)
%ifdef P7X_M2
%define P7X_NWV (P7X_T * 2)
%else
%define P7X_NWV P7X_NW
%endif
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
    P7_DAP 1
    P7_V_MOV_DPP         (%3), (%2), 0x128, 0x2
    R4_S_NOP             1
    %assign _q 0
    %rep 8
    ; [E2(i)-b] manual DA hint placement (place_da conflict site: hints differ per expansion; per-site counter)
%ifdef P7X_DAP
%ifndef _DAC311
%assign _DAC311 0
%endif
%if _DAC311 == 0
    P7_DAP 1
%endif
%if _DAC311 == 8
    P7_DAP 1
%endif
%assign _DAC311 _DAC311 + 1
%endif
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
; PK_FMA_QM dst, a, q, mpair (P7X_FOLD): dst = a * v[q] - v[mpair+1] (fused, both lanes; v_pk_fma_f32 op_sel:[0,0,1]
; op_sel_hi:[1,0,1] neg_lo/hi:[0,0,1]; llvm-mc gfx1250: v[64:65], v[64:65], v[24:25], v[10:11] = cc1f6440 8c2a3140)
%macro PK_FMA_QM 4
    dd (0xCC1F6400 | ((%1) & 0xFF))
    dd (0x88000000 | (((256 + (%4)) & 0x1FF) << 18) | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro
%macro PK_FMA 4
    dd (0xCC1F4000 | ((%1) & 0xFF))
    dd (0x18000000 | (((256 + (%4)) & 0x1FF) << 18) | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro
; P7X_OT (Agent T): PV as O^T = V^T . P^T (WMMA A = V^T d-tile, B = P). Lane = q row (as in S^T), VGPR j = d j / j+8,
; so per-row alpha / p_scale (v10, per lane) apply without the two ROW_BCAST8 DPP broadcasts. Same products, same K order.
; PK_FMA_R0 dst, a, b, c: dst = a.lo * b + c (src0 replicated to both lanes: op_sel_hi src0 = 0)
%macro PK_FMA_R0 4
    dd (0xCC1F4000 | ((%1) & 0xFF))
    dd (0x10000000 | (((256 + (%4)) & 0x1FF) << 18) | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro
%macro PV_ACC_OT 2 ; o_vbase, O^T tile base: O[o+q] += p_scale(v10) * T[t+q]
    %assign _q 0
    %rep 4
    PK_FMA_R0            ((%1) + _q), 10, ((%2) + _q), ((%1) + _q)
    %assign _q _q + 2
    %endrep
%endmacro
%macro PV_ACC_PK 2 ; o_vbase, O_tile base: O[o+q] += p_scale[104+q] * T[t+q]
    %assign _q 0
    %rep 4
    ; [E2(i)-b] manual DA hint placement (place_da conflict site: hints differ per expansion; per-site counter)
%ifdef P7X_DAP
%ifndef _DAC366
%assign _DAC366 0
%endif
%if _DAC366 == 0
    P7_DAP 3
%endif
%if _DAC366 == 8
    P7_DAP 3
%endif
%assign _DAC366 _DAC366 + 1
%endif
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
%ifdef P7X_AS
%ifndef P7X_BAL
%error P7X_AS needs P7X_BAL (and P7X_M2 / P7X_VP / P7X_OOL)
%endif
%ifdef P7X_AS_HP
%define AS_HP      128                              ; K / V rows of keys 32-63 at +128 B (tr8 lane halves on other banks)
%else
%define AS_HP      0
%endif
%define VOFF       (5120 + AS_HP)                   ; K 64x80 | V 64x80 row-major (key rows) | KS 64x4 | VS 64x4 (P7X_AS)
%define KSOFF      (2 * VOFF)
%define VSOFF      (2 * VOFF + 256)
%ifdef P7X_LS2
%define KVBUF      16384                            ; padded: ring offsets by add + and, issue buffer by xor
%else
%define KVBUF      (2 * VOFF + 512)
%endif
%define VTS        80
%define VRS        80                               ; V row stride (64 d + 16 B pad)
%define AS_NB      4                                ; LDS ring buffers (prefetch distance 2)
%define AS_HPK     AS_HP
%define AS_TC      24                               ; chunk SGPR of AS_ISSUE_SLOW / AS_PF64 (P7X_LS2 loop: 103)
%define AS_W(o, n) (n)
%elifdef P7X_VP
%ifndef P7X_M2
%error P7X_VP is implemented for P7X_M2 builds only
%endif
%define KVBUF      10752                            ; K 64x80 | V^T 64x80 @5120 | KS 64x4 @10240 | VS 64x4 @10496 (P7X_VP)
%define VOFF       5120
%define KSOFF      10240
%define VSOFF      10496
%define VTS        80                               ; V^T row stride: 64 keys + 16 B bank pad (P7X_VP)
%else
%define KVBUF      9728                             ; K 64x80 | V^T 64x64 @5120 | KS 64x4 @9216 | VS 64x4 @9472
%define VOFF       5120
%define KSOFF      9216
%define VSOFF      9472
%define VTS        64                               ; V^T row stride (keys per chunk)
%endif
%define VT_DT      (16 * VTS)                       ; V^T d-tile (16 rows)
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
%ifdef P7X_AS
%define RNG        (KVB + AS_NB * KVBUF)            ; per-wave (start, end) for the WG chunk range
%else
%define RNG        (KVB + 2 * KVBUF)                ; per-wave (start, end) for the WG chunk range
%endif
%define LDS_BYTES  (RNG + P7X_NW * 8)
%ifndef P7X_AS
%define AS_HPK     0
%define AS_W(o, n) (o)
%endif

%macro EPI_HEAD 2 ; head (0 / 1), label suffix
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
    ; [E2(i)-b] manual DA hint placement (place_da conflict site: hints differ per expansion; per-site counter)
%ifdef P7X_DAP
%ifndef _DAC463
%assign _DAC463 0
%endif
%if _DAC463 == 0
    P7_DAP 2
%endif
%assign _DAC463 _DAC463 + 1
%endif
    R4_V_ADD_NC_U32_E32  17, 84, 1
    R4_V_MOV_B32_E32     18, 84
    R4_S_MOV_B32         37, R_IMM(0)
.ep_lp_%2:
    R4_S_CMP_LT_U32      37, 23
    R4_S_CBRANCH_SCC0    .ep_done_%2
    R4_DS_LOAD_B64       4, 17, 0
    R4_DS_LOAD_B32       6, 18, 2080
    R4_DS_LOAD_B32       7, 18, 2048
    R4_S_WAIT_DSCNT      0
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_ml_%2
    R4_GLOBAL_STORE_B32  16, 6, 12, 0
    R4_GLOBAL_STORE_B32  16, 7, 12, 4
.sk_ml_%2:
    R4_S_MOV_B32         S_EXEC_LO, 38
    R4_V_ADD_NC_U32_E32  17, 32, 17
    R4_V_ADD_NC_U32_E32  18, R_IMM(4), 18
    R4_S_ADD_CO_U32      4,  4,  35
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 36
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      37, 37, R_IMM(1)
    R4_S_BRANCH          .ep_lp_%2
.ep_done_%2:
%endmacro

; Cooperative chunk load (issue). All waves run the scalar page lookup. Waves 0-3: K rows (16 B per thread),
; waves 4-7: V rows; waves 0 / 1 additionally load k_scale / v_scale of key (t + lane). -> v112..115, v116
; COOP_ISSUE label, K/V staging base (4 VGPRs), scale staging VGPR, key offset operand (s68; P7X_M2: 2nd half = 32)
%macro COOP_ISSUE 4
%ifdef P7X_K64
    R4_S_MOV_B32         69, 24                     ; save t
    R4_S_ADD_CO_U32      24, 24, %4                 ; t' = t + key offset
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
    R4_S_MUL_I32         46, 44, 25                 ; scale page offsets
    R4_S_MUL_I32         50, 45, 25
    R4_S_MUL_I32         44, 44, 41                 ; KV page byte offsets
    R4_S_MUL_I32         45, 45, 41
    R4_S_ADD_CO_U32      30, 24, R_IMM(16)
%ifdef P7X_VT
    R4_S_CMP_EQ_U32      101, R_IMM(1)
    R4_S_CBRANCH_SCC1    .ci_vt_%1
%endif
    ; K / V row: key = t + kc, clamped to U_end - 1 (HEAD's clamp)
    R4_V_ADD_NC_U32_E32  26, 24, 27
    P7_DA 1
    P7_DAP 1
    R4_V_CMP_LT_U32_E32  100, 26
    R4_V_MOV_B32_E32     25, 100
    P7_DA 1
    P7_DAP 1
    R4_V_CNDMASK_B32_E32 26, R_VSRC(26), 25
    P7_DA 1
    P7_DAP 1
    R4_V_CMP_LE_U32_E32  30, 26                     ; vcc = keyc >= t + 16 -> page p1
    R4_V_AND_B32_E32     26, R_IMM(15), 26
    R4_V_MOV_B32_E32     14, 44
    R4_V_MOV_B32_E32     15, 45
    P7_DA 1
    P7_DAP 1
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_V_MUL_LO_U32      26, R_VSRC(26), 25         ; row * kv_stride
    P7_DA 1
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 26
    P7_DA 1
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 28         ; + 16 B column
    R4_S_CMP_EQ_U32      101, R_IMM(1)
    R4_S_CBRANCH_SCC1    .ci_v_%1
    R4_GLOBAL_LOAD_B128  %2, 14, 8, 0
    R4_S_BRANCH          .ci_kv_done_%1
.ci_v_%1:
    R4_GLOBAL_LOAD_B128  %2, 14, 10, 0
%ifdef P7X_VT
    R4_S_BRANCH          .ci_kv_done_%1
.ci_vt_%1:
    ; V^T: v[112+i] = V[clamp(t + 4g + i)][4j .. 4j+3]  (same clamp / page select as the row path)
    %assign _i 0
    %rep 4
    R4_V_ADD_NC_U32_E32  26, 24, 27
    %if _i > 0
    P7_DA 1
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  26, R_IMM(_i), 26
    %endif
    P7_DA 1
    P7_DAP 1
    R4_V_CMP_LT_U32_E32  100, 26
    R4_V_MOV_B32_E32     25, 100
    P7_DA 1
    P7_DAP 1
    R4_V_CNDMASK_B32_E32 26, R_VSRC(26), 25
    P7_DA 1
    P7_DAP 1
    R4_V_CMP_LE_U32_E32  30, 26
    R4_V_AND_B32_E32     26, R_IMM(15), 26
    R4_V_MOV_B32_E32     14, 44
    R4_V_MOV_B32_E32     15, 45
    P7_DA 1
    P7_DAP 1
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_V_MUL_LO_U32      26, R_VSRC(26), 25
    P7_DA 1
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 26
    P7_DA 1
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 28
    R4_GLOBAL_LOAD_B32   ((%2) + _i), 14, 10, 0
    %assign _i _i + 1
    %endrep
%endif
.ci_kv_done_%1:
    R4_S_CMP_LT_U32      RW, R_IMM(2)
    R4_S_CBRANCH_SCC0    .ci_done_%1
    ; scale of key t + lane (clamped)
    R4_V_ADD_NC_U32_E32  26, 24, 0
    P7_DA 1
    P7_DAP 1
    R4_V_CMP_LT_U32_E32  100, 26
    R4_V_MOV_B32_E32     25, 100
    P7_DA 1
    P7_DAP 1
    R4_V_CNDMASK_B32_E32 26, R_VSRC(26), 25
    P7_DA 1
    P7_DAP 1
    R4_V_CMP_LE_U32_E32  30, 26
    R4_V_AND_B32_E32     26, R_IMM(15), 26
    R4_V_MOV_B32_E32     14, 46
    R4_V_MOV_B32_E32     15, 50
    P7_DA 1
    P7_DAP 1
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_V_LSHLREV_B32_E32 26, R_IMM(2), 26
    P7_DA 1
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 26
    R4_S_CMP_EQ_U32      RW, R_IMM(1)
    R4_S_CBRANCH_SCC1    .ci_vs_%1
    R4_GLOBAL_LOAD_B32   %3, 14, 64, 0
    R4_S_BRANCH          .ci_done_%1
.ci_vs_%1:
    R4_GLOBAL_LOAD_B32   %3, 14, 66, 0
.ci_done_%1:
%ifdef P7X_K64
    R4_S_MOV_B32         24, 69                     ; restore t
%endif
%endmacro


%ifdef P7X_BAL
%ifndef P7X_M2
%error P7X_BAL needs P7X_M2
%endif
%ifdef P7X_M2_MID
%error P7X_BAL issues the whole chunk at the step start (no P7X_M2_MID)
%endif
%ifdef P7X_LL
%error P7X_BAL replaces P7X_LL
%endif
; s88 = page slot (w >> 1); s72 = page id of the slot for the chunk being issued (valid iff s71 = 1, after s_wait_kmcnt)
%macro BAL_PF 2                                     ; label, chunk offset (0 | 64): prefetch the slot's page id of chunk s24 + %2
    R4_S_MOV_B32         71, R_IMM(0)
    R4_S_MOV_B32_LIT     31, (%2 + 64)
    R4_S_ADD_CO_U32      30, 24, 31                 ; t_pf + 64
    R4_S_CMP_LT_U32      91, 30
    R4_S_CBRANCH_SCC1    .bpf_no_%1                 ; partial chunk -> slow path
    R4_S_LSHR_B32        31, 24, R_IMM(4)
    R4_S_ADD_CO_U32      31, 31, 88                 ; + slot
%if %2 != 0
    R4_S_ADD_CO_U32      31, 31, R_IMM(%2 / 16)
%endif
    R4_S_AND_B32         31, 31, 19
    R4_S_LSHL_B32        31, 31, R_IMM(2)
    R4_S_ADD_CO_U32      44, 42, 31
    R4_S_ADD_CO_CI_U32   45, 43, R_IMM(0)
    R4_S_LOAD_B32        72, 44, 0
    R4_S_MOV_B32         71, R_IMM(1)
.bpf_no_%1:
%endmacro

%macro BAL_LOADS 6                                  ; K voff, V^T voff rows 0-3, scale voff (VGPRs); bases from s72
    R4_S_MUL_I32         30, 72, 41                 ; page byte offset
    R4_S_ADD_CO_U32      76, 8, 30
    R4_S_ADD_CO_CI_U32   77, 9, R_IMM(0)
    R4_S_ADD_CO_U32      78, 10, 30
    R4_S_ADD_CO_CI_U32   79, 11, R_IMM(0)
    R4_S_MUL_I32         31, 72, 25                 ; scale page offset
    R4_S_ADD_CO_U32      52, 64, 31
    R4_S_ADD_CO_CI_U32   53, 65, R_IMM(0)
    R4_GLOBAL_LOAD_B128  112, %1, 76, 0
    R4_GLOBAL_LOAD_B32   156, %2, 78, 0
    R4_GLOBAL_LOAD_B32   157, %3, 78, 0
    R4_GLOBAL_LOAD_B32   158, %4, 78, 0
    R4_GLOBAL_LOAD_B32   159, %5, 78, 0
    R4_S_MOV_B32_LIT     S_EXEC_LO, 0x0000FFFF
    R4_GLOBAL_LOAD_B32   116, %6, 52, 0
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
%endmacro

%macro BAL_CLAMP 1                                  ; v%1 = min(v%1, U_end - 1) (v156 = U_end - 1)
    R4_V_CMP_LT_U32_E32  100, %1
    P7_DA 1
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(%1), 156
%endmacro

%macro BAL_ISSUE_FAST 1
    R4_S_CMP_EQ_U32      71, R_IMM(0)
    R4_S_CBRANCH_SCC1    .bi_slow_%1
    R4_S_WAIT_KMCNT      0
    BAL_LOADS            154, 155, 140, 141, 31, 27
%endmacro
%macro BAL_ISSUE 1                                  ; label: issue chunk s24 (K / V^T / scale share of this wave)
    BAL_ISSUE_FAST       %1
    R4_S_BRANCH          .bi_done_%1
    BAL_ISSUE_SLOW       %1
.bi_done_%1:
%endmacro
%macro BAL_ISSUE_O 1                                ; P7X_OOL: fast path only; BAL_ISSUE_OOL %1 after s_endpgm
    BAL_ISSUE_FAST       %1
.bi_done_%1:
%endmacro
%macro BAL_ISSUE_OOL 1
    BAL_ISSUE_SLOW       %1
    R4_S_BRANCH          .bi_done_%1
%endmacro
%macro BAL_ISSUE_SLOW 1
.bi_slow_%1:
    ; t'h = t + 32h (h = w >> 2), clamped like COOP_ISSUE (K64): t'h > U_end - 1 -> (U_end - 1) & ~15
    R4_S_LSHR_B32        30, 3, R_IMM(2)
    R4_S_LSHL_B32        30, 30, R_IMM(5)
    R4_S_ADD_CO_U32      30, 24, 30
    R4_S_CMP_LT_U32      100, 30
    R4_S_CBRANCH_SCC0    .bi_th_%1
    R4_S_MOV_B32_LIT     31, 0xFFFFFFF0
    R4_S_AND_B32         30, 100, 31
.bi_th_%1:
    R4_S_AND_B32         69, 88, R_IMM(1)
    R4_S_LSHL_B32        69, 69, R_IMM(4)
    R4_S_ADD_CO_U32      69, 30, 69                 ; s69 = t'h + 16q (q = slot & 1): first key of the slot page
    R4_S_MOV_B32         31, 69
    R4_S_CMP_LT_U32      100, 31
    R4_S_CBRANCH_SCC0    .bi_pk_%1
    R4_S_MOV_B32         31, 100                    ; whole slot past U_end - 1: every key clamps to U_end - 1
.bi_pk_%1:
    R4_S_LSHR_B32        31, 31, R_IMM(4)
    R4_S_AND_B32         31, 31, 19
    R4_S_LSHL_B32        31, 31, R_IMM(2)
    R4_S_ADD_CO_U32      44, 42, 31
    R4_S_ADD_CO_CI_U32   45, 43, R_IMM(0)
    R4_S_LOAD_B32        72, 44, 0
    R4_V_MOV_B32_E32     156, 100                   ; U_end - 1
    ; K: key t'h + 8 (w & 3) + (lane >> 2) -> v26 = (keyc & 15) * kv_stride + 16 (lane & 3)
    R4_S_AND_B32         31, 3, R_IMM(3)
    R4_S_LSHL_B32        31, 31, R_IMM(3)
    R4_S_ADD_CO_U32      31, 30, 31
    R4_V_LSHRREV_B32_E32 26, R_IMM(2), 0
    P7_DA 1
    R4_V_ADD_NC_U32_E32  26, 31, 26
    P7_DA 1
    BAL_CLAMP            26
    P7_DA 1
    R4_V_AND_B32_E32     26, R_IMM(15), 26
    R4_V_AND_B32_E32     157, R_IMM(3), 0
    P7_DA 2
    R4_V_MUL_LO_U32      26, R_VSRC(26), 25
    R4_V_LSHLREV_B32_E32 157, R_IMM(4), 157
    P7_DA 1
    R4_V_ADD_NC_U32_E32  26, R_VSRC(26), 157
    ; V^T: keys s69 + 4 (lane & 3) + i, d byte 4j = 4 (8 (w & 1) + (lane >> 2))
    R4_V_AND_B32_E32     157, R_IMM(3), 0
    R4_S_AND_B32         31, 3, R_IMM(1)
    R4_S_LSHL_B32        31, 31, R_IMM(3)
    R4_V_LSHRREV_B32_E32 158, R_IMM(2), 0
    P7_DA 2
    R4_V_LSHLREV_B32_E32 157, R_IMM(2), 157         ; 4g'
    R4_V_ADD_NC_U32_E32  158, 31, 158               ; j
    P7_DA 2
    R4_V_ADD_NC_U32_E32  157, 69, 157               ; key of row 0
    R4_V_LSHLREV_B32_E32 158, R_IMM(2), 158         ; 4j
    %assign _i 0
    %rep 4
    %if _i == 0
    %define _VT 10
    %elif _i == 1
    %define _VT 11
    %elif _i == 2
    %define _VT 14
    %else
    %define _VT 15
    %endif
    R4_V_ADD_NC_U32_E32  _VT, R_IMM(_i), 157
    P7_DA 1
    BAL_CLAMP            _VT
    P7_DA 1
    R4_V_AND_B32_E32     _VT, R_IMM(15), _VT
    P7_DA 1
    R4_V_MUL_LO_U32      _VT, R_VSRC(_VT), 25
    P7_DA 1
    R4_V_ADD_NC_U32_E32  _VT, R_VSRC(_VT), 158
    %undef _VT
    %assign _i _i + 1
    %endrep
    ; scale (lanes 0-15): key s69 + lane -> (keyc & 15) * 4
    R4_V_ADD_NC_U32_E32  25, 69, 0
    P7_DA 1
    BAL_CLAMP            25
    P7_DA 1
    R4_V_AND_B32_E32     25, R_IMM(15), 25
    P7_DA 1
    R4_V_LSHLREV_B32_E32 25, R_IMM(2), 25
    R4_S_WAIT_KMCNT      0
    BAL_LOADS            26, 10, 11, 14, 15, 25
%endmacro

%ifdef P7X_AS
; ---- P7X_AS (Agent T): async global->LDS issue of this wave's share of chunk s24 into LDS buffer s73 ----
; global_load_async_to_lds_b128 / b32 vLDS, vOff, s[base] offset: LDS = vLDS + offset, global = s[base] + vOff + offset
%macro AS_S_CSELECT_B32 3                           ; sdst, ssrc0 (SCC = 1), ssrc1 (SCC = 0)
    dd (0x98000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro
%macro AS_LD_B128 4                                 ; vLDS, vOff, sbase, offset
    dd (0xEE188000 | ((%3) & 0x7F))
    dd ((%1) & 0xFF)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro
%macro AS_LD_B32 4
    dd (0xEE180000 | ((%3) & 0x7F))
    dd ((%1) & 0xFF)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro
%macro AS_TR8 2                                     ; V^T operand regs %1..%1+7 of d-tile %2 via 4 ds_load_tr8_b64
    %assign _j 0
    %rep 4
    dd (0xDBF40000 | ((8 * _j * VRS + 16 * (%2)) & 0xFFFF))
    dd (0x00000006 | ((((%1) + 2 * _j) & 0xFF) << 24))
    %assign _j _j + 1
    %endrep
%endmacro
%macro AS_S_ADD_NC_U64 3                           ; sdst pair, ssrc0 pair, ssrc1 pair
    dd (0xA9800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro
%macro AS_LOADS 2                                   ; K / V voff, scale voff (VGPRs); page id s72, buffer s73
%ifdef P7X_LS2
    R4_S_MUL_I32         54, 72, 41                 ; page byte offset (s55 = 0)
    R4_V_ADD_NC_U32_E32  158, 73, 5                 ; K / V row slot in buffer s73
    R4_V_ADD_NC_U32_E32  159, 73, 153               ; scale slot
    AS_S_ADD_NC_U64      76, 8, 54
    AS_S_ADD_NC_U64      78, 74, 54                 ; s[74:75] = V pool - VOFF
    R4_S_MUL_I32         54, 72, 25                 ; scale page offset
    AS_S_ADD_NC_U64      52, 64, 54
    AS_LD_B128           158, %1, 76, 0
    AS_LD_B128           158, %1, 78, VOFF
    AS_LD_B32            159, %2, 52, 0             ; lanes 16-31 repeat lanes 0-15 (same address, same data)
%elifdef P7X_LS
    R4_S_MUL_I32         30, 72, 41                 ; page byte offset
    R4_S_MOV_B32         31, R_IMM(0)
    R4_V_ADD_NC_U32_E32  158, 73, 5                 ; K / V row slot in buffer s73
    R4_V_ADD_NC_U32_E32  159, 73, 153               ; scale slot
    AS_S_ADD_NC_U64      76, 8, 30
    AS_S_ADD_NC_U64      78, 74, 30                 ; s[74:75] = V pool - VOFF
    R4_S_MUL_I32         30, 72, 25                 ; scale page offset
    AS_S_ADD_NC_U64      52, 64, 30
    AS_LD_B128           158, %1, 76, 0
    AS_LD_B128           158, %1, 78, VOFF
    AS_LD_B32            159, %2, 52, 0             ; lanes 16-31 repeat lanes 0-15 (same address, same data)
%else
    R4_S_MUL_I32         30, 72, 41                 ; page byte offset
    R4_S_ADD_CO_U32      76, 8, 30
    R4_S_ADD_CO_CI_U32   77, 9, R_IMM(0)
    R4_S_ADD_CO_U32      78, 74, 30                 ; s[74:75] = V pool - VOFF
    R4_S_ADD_CO_CI_U32   79, 75, R_IMM(0)
    R4_S_MUL_I32         31, 72, 25                 ; scale page offset
    R4_S_ADD_CO_U32      52, 64, 31
    R4_S_ADD_CO_CI_U32   53, 65, R_IMM(0)
    R4_V_ADD_NC_U32_E32  158, 73, 5                 ; K / V row slot in buffer s73
    R4_V_ADD_NC_U32_E32  159, 73, 153               ; scale slot
    P7_DA 2
    AS_LD_B128           158, %1, 76, 0
    AS_LD_B128           158, %1, 78, VOFF
    R4_S_MOV_B32_LIT     S_EXEC_LO, 0x0000FFFF
    AS_LD_B32            159, %2, 52, 0
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
%endif
%endmacro
%macro AS_PF 1
%ifdef P7X_LS
    AS_PF64              %1
%else
    BAL_PF               %1, 64
%endif
%endmacro
%macro AS_PF64 1                                    ; label: prefetch the slot's page id of chunk s24 + 64 (P7X_LS)
    R4_S_CMP_LT_U32      AS_TC, 46                  ; t + 128 <= U_end  <=>  t < max(U_end - 127, 0)
    AS_S_CSELECT_B32     71, R_IMM(1), R_IMM(0)
    R4_S_CBRANCH_SCC0    .apf_no_%1
%ifdef P7X_LS2
    R4_S_LSHR_B32        54, AS_TC, R_IMM(4)
    R4_S_ADD_CO_U32      54, 54, 50                 ; + slot + 4
    R4_S_AND_B32         54, 54, 19
    R4_S_LSHL_B32        54, 54, R_IMM(2)
    AS_S_ADD_NC_U64      44, 42, 54
%else
    R4_S_LSHR_B32        30, AS_TC, R_IMM(4)
    R4_S_ADD_CO_U32      30, 30, 50                 ; + slot + 4
    R4_S_AND_B32         30, 30, 19
    R4_S_LSHL_B32        30, 30, R_IMM(2)
    R4_S_MOV_B32         31, R_IMM(0)
    AS_S_ADD_NC_U64      44, 42, 30
%endif
    R4_S_LOAD_B32        72, 44, 0
.apf_no_%1:
%endmacro
%macro AS_ISSUE_FAST 1
    R4_S_CMP_EQ_U32      71, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ai_slow_%1
    R4_S_WAIT_KMCNT      0
    AS_LOADS             154, 27
%endmacro
%macro AS_ISSUE 1
    AS_ISSUE_FAST        %1
    R4_S_BRANCH          .ai_done_%1
    AS_ISSUE_SLOW        %1
.ai_done_%1:
%endmacro
%macro AS_ISSUE_O 1
    AS_ISSUE_FAST        %1
.ai_done_%1:
%endmacro
%macro AS_ISSUE_OOL 1
    AS_ISSUE_SLOW        %1
    R4_S_BRANCH          .ai_done_%1
%endmacro
%macro AS_ISSUE_SLOW 1
.ai_slow_%1:
    ; t'h = t + 32h (h = w >> 2), clamped like COOP_ISSUE (K64): t'h > U_end - 1 -> (U_end - 1) & ~15
    R4_S_LSHR_B32        30, 3, R_IMM(2)
    R4_S_LSHL_B32        30, 30, R_IMM(5)
    R4_S_ADD_CO_U32      30, AS_TC, 30
    R4_S_CMP_LT_U32      100, 30
    R4_S_CBRANCH_SCC0    .ai_th_%1
    R4_S_MOV_B32_LIT     31, 0xFFFFFFF0
    R4_S_AND_B32         30, 100, 31
.ai_th_%1:
    R4_S_AND_B32         69, 88, R_IMM(1)
    R4_S_LSHL_B32        69, 69, R_IMM(4)
    R4_S_ADD_CO_U32      69, 30, 69                 ; s69 = t'h + 16q (q = slot & 1): first key of the slot page
    R4_S_MOV_B32         31, 69
    R4_S_CMP_LT_U32      100, 31
    R4_S_CBRANCH_SCC0    .ai_pk_%1
    R4_S_MOV_B32         31, 100                    ; whole slot past U_end - 1: every key clamps to U_end - 1
.ai_pk_%1:
    R4_S_LSHR_B32        31, 31, R_IMM(4)
    R4_S_AND_B32         31, 31, 19
    R4_S_LSHL_B32        31, 31, R_IMM(2)
    R4_S_ADD_CO_U32      44, 42, 31
    R4_S_ADD_CO_CI_U32   45, 43, R_IMM(0)
    R4_S_LOAD_B32        72, 44, 0
    R4_V_MOV_B32_E32     156, 100                   ; U_end - 1
    ; K / V rows: key t'h + 8 (w & 3) + (lane >> 2) -> v26 = (keyc & 15) * kv_stride + 16 (lane & 3)
    R4_S_AND_B32         31, 3, R_IMM(3)
    R4_S_LSHL_B32        31, 31, R_IMM(3)
    R4_S_ADD_CO_U32      31, 30, 31
    R4_V_LSHRREV_B32_E32 26, R_IMM(2), 0
    P7_DA 1
    R4_V_ADD_NC_U32_E32  26, 31, 26
    P7_DA 1
    BAL_CLAMP            26
    P7_DA 1
    R4_V_AND_B32_E32     26, R_IMM(15), 26
    R4_V_AND_B32_E32     157, R_IMM(3), 0
    P7_DA 2
    R4_V_MUL_LO_U32      26, R_VSRC(26), 25
    R4_V_LSHLREV_B32_E32 157, R_IMM(4), 157
    P7_DA 1
    R4_V_ADD_NC_U32_E32  26, R_VSRC(26), 157
    ; scale (lanes 0-15): key s69 + lane -> (keyc & 15) * 4
%ifdef P7X_LS
    R4_V_ADD_NC_U32_E32  25, 69, 12                 ; key s69 + (lane & 15): lanes 16-31 repeat lanes 0-15
%else
    R4_V_ADD_NC_U32_E32  25, 69, 0
%endif
    P7_DA 1
    BAL_CLAMP            25
    P7_DA 1
    R4_V_AND_B32_E32     25, R_IMM(15), 25
    P7_DA 1
    R4_V_LSHLREV_B32_E32 25, R_IMM(2), 25
    R4_S_WAIT_KMCNT      0
    AS_LOADS             26, 25
%endmacro
%endif
%endif
%ifdef P7X_LL
; ---- P7X_LL (Agent T): lean loader. s71 = 1 <=> s[72:75] (after s_wait_kmcnt) = page ids of pages 0-3 of the chunk being issued.
%macro LL_PF 2                                      ; label, chunk offset (0 | 64): prefetch page ids of chunk s24 + %2
    R4_S_MOV_B32         71, R_IMM(0)
    R4_S_MOV_B32_LIT     31, (%2 + 64)
    R4_S_ADD_CO_U32      30, 24, 31                 ; t_pf + 64
    R4_S_CMP_LT_U32      91, 30
    R4_S_CBRANCH_SCC1    .llpf_no_%1                ; partial chunk -> clamped slow path
    R4_S_ADD_CO_U32      30, 19, R_IMM(1)
    R4_S_AND_B32         30, 30, 19
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC0    .llpf_no_%1                ; page_idx_mask not 2^k - 1
%if %2 == 0
    R4_S_LSHR_B32        31, 24, R_IMM(4)
%else
    R4_S_ADD_CO_U32      31, 24, R_IMM(%2)
    R4_S_LSHR_B32        31, 31, R_IMM(4)
%endif
    R4_S_AND_B32         31, 31, 19                 ; idx0
    R4_S_ADD_CO_U32      30, 31, R_IMM(3)
    R4_S_CMP_LT_U32      19, 30
    R4_S_CBRANCH_SCC1    .llpf_no_%1                ; idx0 + 3 wraps the mask
    R4_S_LSHL_B32        31, 31, R_IMM(2)
    R4_S_ADD_CO_U32      44, 42, 31
    R4_S_ADD_CO_CI_U32   45, 43, R_IMM(0)
    R4_S_LOAD_B128       72, 44, 0
%ifdef P7X_LL_NOPF
    R4_S_WAIT_KMCNT      0
%endif
    R4_S_MOV_B32         71, R_IMM(1)
.llpf_no_%1:
%endmacro

%macro COOP_LL 5                                    ; label, staging, scale staging, key half (0 | 1), COOP_ISSUE key offset
    R4_S_CMP_EQ_U32      71, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ll_slow_%1
    R4_S_WAIT_KMCNT      0                          ; page ids (prefetched one chunk ahead)
    R4_S_CMP_GE_U32      101, R_IMM(4)
    R4_S_CBRANCH_SCC1    .ll_done_%1
    R4_S_CMP_EQ_U32      101, R_IMM(1)
    R4_S_CBRANCH_SCC1    .ll_vt_%1
    ; K rows: waves 0, 1 = keys 0-15 of the half (page 2h), waves 2, 3 = keys 16-31 (page 2h + 1); s88 = wave page select
    R4_S_SUB_CO_U32      76, (73 + 2 * %4), (72 + 2 * %4)
    R4_S_MUL_I32         76, 76, 88
    R4_S_ADD_CO_U32      76, 76, (72 + 2 * %4)
    R4_S_MUL_I32         76, 76, 41
    R4_S_ADD_CO_U32      76, 8, 76
    R4_S_ADD_CO_CI_U32   77, 9, R_IMM(0)
    R4_GLOBAL_LOAD_B128  %2, 154, 76, 0
    R4_S_CMP_LT_U32      RW, R_IMM(2)
    R4_S_CBRANCH_SCC0    .ll_done_%1
    ; scales of keys t' + lane (s[64:65] = K or V scale base of this wave): lanes 0-15 page 2h, 16-31 page 2h + 1
    R4_S_MUL_I32         30, (72 + 2 * %4), 25
    R4_S_MUL_I32         31, (73 + 2 * %4), 25
    R4_S_ADD_CO_U32      78, 64, 30
    R4_S_ADD_CO_CI_U32   79, 65, R_IMM(0)
    R4_S_ADD_CO_U32      52, 64, 31
    R4_S_ADD_CO_CI_U32   53, 65, R_IMM(0)
    R4_S_MOV_B32_LIT     S_EXEC_LO, 0x0000FFFF
    R4_GLOBAL_LOAD_B32   %3, 155, 78, 0
    R4_S_MOV_B32_LIT     S_EXEC_LO, 0xFFFF0000
    R4_GLOBAL_LOAD_B32   %3, 155, 52, 0
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_BRANCH          .ll_done_%1
.ll_vt_%1:
    ; V^T: lane key group g = lane & 7 -> page 2h + (g >> 2); rows 4 (g & 3) + i -> v154 / v155 / v140 / v141
    R4_S_MUL_I32         76, (72 + 2 * %4), 41
    R4_S_MUL_I32         78, (73 + 2 * %4), 41
    R4_S_ADD_CO_U32      76, 10, 76
    R4_S_ADD_CO_CI_U32   77, 11, R_IMM(0)
    R4_S_ADD_CO_U32      78, 10, 78
    R4_S_ADD_CO_CI_U32   79, 11, R_IMM(0)
    R4_S_MOV_B32_LIT     S_EXEC_LO, 0x0F0F0F0F
    R4_GLOBAL_LOAD_B32   ((%2) + 0), 154, 76, 0
    R4_GLOBAL_LOAD_B32   ((%2) + 1), 155, 76, 0
    R4_GLOBAL_LOAD_B32   ((%2) + 2), 140, 76, 0
    R4_GLOBAL_LOAD_B32   ((%2) + 3), 141, 76, 0
    R4_S_MOV_B32_LIT     S_EXEC_LO, 0xF0F0F0F0
    R4_GLOBAL_LOAD_B32   ((%2) + 0), 154, 78, 0
    R4_GLOBAL_LOAD_B32   ((%2) + 1), 155, 78, 0
    R4_GLOBAL_LOAD_B32   ((%2) + 2), 140, 78, 0
    R4_GLOBAL_LOAD_B32   ((%2) + 3), 141, 78, 0
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_BRANCH          .ll_done_%1
.ll_slow_%1:
    COOP_ISSUE           %{1}_s, %2, %3, %5
.ll_done_%1:
%if %4 == 1
    LL_PF                %1, 64                     ; after the last use of s[74:75]: page ids of the next chunk
%endif
%endmacro
%endif

%ifdef P7X_M2
GFX1250_KERNEL_DESC 256, 112, LDS_BYTES, 256, 0, 0x80
%elifdef P7X_K64
GFX1250_KERNEL_DESC 256, 112, LDS_BYTES, 128, 0, 0x80
%else
GFX1250_KERNEL_DESC 256, 112, LDS_BYTES, 120, 0, 0x80
%endif
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    P7_DA 1
    P7_DAP 1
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
%ifdef P7X_LPT
    ; [E2(i)-a] longest-first: causal work grows with the group index, so give the CP the heaviest groups first.
    ; group' = n_groups - 1 - group with n_groups = ceil((n_tiles - tile_base) / T): a bijection on [0, n_groups).
    R4_S_SUB_CO_U32      30, 15, 87                 ; tiles in this dispatch
    R4_S_ADD_CO_U32      30, 30, R_IMM(P7X_T - 1)
    R4_S_LSHR_B32        30, 30, R_IMM(P7X_LOG2T)   ; s30 = n_groups
    R4_S_CMP_LT_U32      20, 30
    R4_S_CBRANCH_SCC0    .lpt_keep
    R4_S_SUB_CO_U32      20, 30, 20
    R4_S_SUB_CO_U32      20, 20, R_IMM(1)           ; s20 = n_groups - 1 - group
.lpt_keep:
%endif

    ; group's first tile s96 = tile_base + group * T; my tile = s96 + (wave >> 2); head pair s95 = wave & 3
    R4_S_LSHL_B32        96, 20, R_IMM(P7X_LOG2T)
    R4_S_ADD_CO_U32      96, 96, 87
%ifdef P7X_M2
    R4_S_LSHR_B32        30, 3, R_IMM(1)            ; M2: tile = wave >> 1, head quad = wave & 1
    R4_S_ADD_CO_U32      94, 96, 30
    R4_S_AND_B32         95, 3, R_IMM(1)
%else
    R4_S_LSHR_B32        30, 3, R_IMM(2)
    R4_S_ADD_CO_U32      94, 96, 30                 ; s94 = my tile index
    R4_S_AND_B32         95, 3, R_IMM(3)
%endif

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
    P7_DA 1
    P7_DAP 1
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
%ifdef P7X_M2
    R4_S_LSHL_B32        30, 95, R_IMM(2)           ; M2: qh = kv_h * 8 + 4 * (wave & 1)
%else
    R4_S_LSHL_B32        30, 95, R_IMM(1)
%endif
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
%ifdef P7X_M2
    R4_V_CMP_GT_U32_E32  R_IMM(4), 0                ; M2: lanes 0-3 -> qh .. qh + 3
%else
    R4_V_CMP_GT_U32_E32  R_IMM(2), 0                ; lanes 0, 1 -> qh, qh + 1
%endif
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
%ifdef P7X_RC
%ifndef P7X_OOL
%error P7X_RC needs P7X_OOL
%endif
    R4_S_SUB_CO_U32      39, 49, 92                 ; own length = my_t_end - my_t_start (borrow -> 0)
    AS_S_CSELECT_B32     39, R_IMM(0), 39
    R4_S_SUB_CO_U32      30, 47, R_IMM(62)          ; q_pos_min - 62 (borrow -> 0)
    AS_S_CSELECT_B32     30, R_IMM(0), 30
    R4_S_SUB_CO_U32      68, 30, 51                 ; interior length = q_pos_min - 62 - t_max_start_true (borrow -> 0)
    AS_S_CSELECT_B32     68, R_IMM(0), 68
%endif
    R4_V_MOV_B32_E32     25, 92
    R4_V_MOV_B32_E32     26, 49
    R4_V_MOV_B32_LIT     14, RNG
    R4_S_LSHL_B32        30, 3, R_IMM(3)
    P7_DA 1
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  14, 30, 14
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_DS_STORE_B32      14, 25, 0
    R4_DS_STORE_B32      14, 26, 4
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_V_LSHLREV_B32_E32 14, R_IMM(3), 0
    P7_DA 1
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  14, R_IMM(0), 14
    R4_S_MOV_B32_LIT     30, RNG
    P7_DA 1
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  14, 30, 14
    R4_V_CMP_GT_U32_E32  R_IMM(P7X_NWV), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_DS_LOAD_B32       25, 14, 0                  ; (U_start, U_end) of wave = lane: two b32 loads, not
    R4_DS_LOAD_B32       26, 14, 4                  ; ds_load_b64 v[25:26] (gfx1250 needs even-aligned 64-bit VGPRs)
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32_LIT     90, 0xFFFFFFFF             ; U_start
    R4_S_MOV_B32         91, R_IMM(0)               ; U_end
    %assign _w 0
    %rep P7X_NWV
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

%ifdef P7X_BAL
    ; ---- P7X_BAL per-thread loader constants (wave w = s3, lane = v0); s88 = page slot w >> 1 ----
    R4_S_MOV_B32         101, R_IMM(0)
    R4_S_AND_B32         70, 3, R_IMM(7)
%define RW 70
    R4_S_LSHR_B32        88, 3, R_IMM(1)
    ; K: kc = 8w + (lane >> 2), col = 16 (lane & 3); LDS v5 = KVB + kc * 80 + col; global v154 = (kc & 15) * kv_stride + col
    R4_V_LSHRREV_B32_E32 25, R_IMM(2), 0
    R4_S_LSHL_B32        30, 3, R_IMM(3)
    P7_DA 1
    R4_V_ADD_NC_U32_E32  25, 30, 25
    R4_V_AND_B32_E32     26, R_IMM(3), 0
    P7_DA 1
    R4_V_LSHLREV_B32_E32 26, R_IMM(4), 26
    R4_S_MOV_B32_LIT     30, 80
    R4_V_MUL_LO_U32      5, R_VSRC(25), 30
    R4_V_AND_B32_E32     154, R_IMM(15), 25
    P7_DA 2
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 26
    R4_V_MUL_LO_U32      154, R_VSRC(154), 25
    R4_S_MOV_B32_LIT     30, KVB
    P7_DA 2
    R4_V_ADD_NC_U32_E32  5, 30, 5
    R4_V_ADD_NC_U32_E32  154, R_VSRC(154), 26
%ifdef P7X_AS
    ; V rows go to the same row slot as K (+ VOFF via the async imm offset): s[74:75] = V pool - VOFF
    R4_S_MOV_B32_LIT     30, (0x100000000 - VOFF)
    R4_S_ADD_CO_U32      74, 10, 30
    R4_S_ADD_CO_CI_U32   75, 11, R_NEG(1)
%if AS_HP
    R4_S_CMP_LT_U32      3, R_IMM(4)
    R4_S_CBRANCH_SCC1    .as_hp_lo
    R4_S_MOV_B32_LIT     30, AS_HP
    R4_V_ADD_NC_U32_E32  5, 30, 5                   ; keys 32-63 (waves 4-7): rows at +AS_HP
.as_hp_lo:
%endif
%else
    ; V^T: g' = lane & 3, j = 8 (w & 1) + (lane >> 2); global rows i: (4g' + i) * kv_stride + 4j -> v155 / v140 / v141 / v31;
    ; LDS v30 = KVB + VOFF + 4j * VTS + 16 slot + 4g'
    R4_V_AND_B32_E32     27, R_IMM(3), 0
    R4_S_AND_B32         30, 3, R_IMM(1)
    R4_S_LSHL_B32        30, 30, R_IMM(3)
    R4_V_LSHRREV_B32_E32 28, R_IMM(2), 0
    P7_DA 2
    R4_V_LSHLREV_B32_E32 27, R_IMM(2), 27           ; 4g'
    R4_V_ADD_NC_U32_E32  28, 30, 28                 ; j
    P7_DA 1
    R4_V_LSHLREV_B32_E32 28, R_IMM(2), 28           ; 4j
    R4_V_MUL_LO_U32      155, R_VSRC(27), 25
    P7_DA 1
    R4_V_ADD_NC_U32_E32  155, R_VSRC(155), 28
    P7_DA 1
    R4_V_ADD_NC_U32_E32  140, 25, 155
    P7_DA 1
    R4_V_ADD_NC_U32_E32  141, 25, 140
    P7_DA 1
    R4_V_ADD_NC_U32_E32  31, 25, 141
    R4_S_MOV_B32_LIT     30, VTS
    R4_V_MUL_LO_U32      30, R_VSRC(28), 30
    R4_S_LSHL_B32        31, 88, R_IMM(4)
    R4_S_MOV_B32_LIT     30, (KVB + VOFF)
    R4_S_ADD_CO_U32      30, 30, 31
    P7_DA 1
    R4_V_ADD_NC_U32_E32  30, R_VSRC(30), 27
    P7_DA 1
    R4_V_ADD_NC_U32_E32  30, 30, 30
%endif ; P7X_AS
    ; scales (lanes 0-15): global v27 = (lane & 15) * 4; LDS v153 = KVB + (KSOFF | VSOFF) + 4 (16 slot + lane)
    R4_V_AND_B32_E32     27, R_IMM(15), 0
    P7_DA 1
    R4_V_LSHLREV_B32_E32 27, R_IMM(2), 27
    R4_S_LSHL_B32        31, 88, R_IMM(6)           ; 64 slot
    R4_S_MOV_B32_LIT     30, (KVB + KSOFF)
    R4_S_AND_B32         69, 3, R_IMM(1)
    R4_S_CMP_EQ_U32      69, R_IMM(0)
    R4_S_CBRANCH_SCC1    .bal_ks
    R4_S_MOV_B32_LIT     30, (KVB + VSOFF)
    R4_S_MOV_B32         64, 66                     ; odd waves load V scales: s[64:65] = v_scale_pool
    R4_S_MOV_B32         65, 67
.bal_ks:
    R4_S_ADD_CO_U32      30, 30, 31
    R4_V_ADD_NC_U32_E32  153, 30, 27
%else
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
    P7_DA 1
    P7_DAP 1
    R4_V_LSHRREV_B32_E32 27, R_IMM(2), 25           ; kc
    R4_V_AND_B32_E32     28, R_IMM(3), 25
    P7_DA 1
    P7_DAP 1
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
    P7_DA 1
    R4_V_ADD_NC_U32_E32  30, 31, 30                 ; + 4 * key offset (scale slot)
%endif
    R4_S_MOV_B32         101, R_IMM(0)
    R4_S_CMP_LT_U32      RW, R_IMM(4)
    R4_S_CBRANCH_SCC1    .role_k
    R4_S_MOV_B32         101, R_IMM(1)
%ifdef P7X_VT
    ; V^T role: tid -> key group g = tid & 7 (keys 4g..4g+3), d group j = tid >> 3 (d 4j..4j+3)
    R4_V_AND_B32_E32     27, R_IMM(7), 25
    P7_DA 1
    P7_DAP 1
    R4_V_LSHLREV_B32_E32 27, R_IMM(2), 27           ; v27 = 4g
    R4_V_LSHRREV_B32_E32 28, R_IMM(3), 25
    P7_DA 1
    P7_DAP 1
    R4_V_LSHLREV_B32_E32 28, R_IMM(2), 28           ; v28 = 4j (d byte in the V row)
    P7_DA 1
%ifdef P7X_VP
    R4_S_MOV_B32_LIT     31, VTS
    R4_V_MUL_LO_U32      5, R_VSRC(28), 31          ; 4j * VTS
%else
    P7_DAP 1
    R4_V_LSHLREV_B32_E32 5, R_IMM(CHK_L2), 28       ; 4j * VT_STRIDE (VTS == CHK)
%endif
    P7_DA 1
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  5, R_VSRC(27), 5           ; + 4g
%ifdef P7X_K64
    P7_DA 1
    R4_V_ADD_NC_U32_E32  5, 68, 5                   ; + key offset (V^T column)
%endif
%else
    R4_S_MOV_B32_LIT     30, V_ROW_STRIDE
    R4_V_MUL_LO_U32      5, R_VSRC(27), 30
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 28
%endif
    R4_S_MOV_B32_LIT     30, (KVB + VOFF)
    P7_DA 1
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  5, 30, 5
    R4_S_BRANCH          .role_done
.role_k:
    R4_S_MOV_B32_LIT     30, 80
    R4_V_MUL_LO_U32      5, R_VSRC(27), 30
    P7_DA 1
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 28
    R4_S_MOV_B32_LIT     30, KVB
    P7_DA 1
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  5, 30, 5
%ifdef P7X_K64
    R4_S_MOV_B32_LIT     31, 80
    R4_S_MUL_I32         31, 68, 31
    P7_DA 1
    R4_V_ADD_NC_U32_E32  5, 31, 5                   ; + key offset * 80 (K row)
%endif
.role_done:

%ifdef P7X_LL
    ; lean-loader per-thread offsets (K: v154 row/col, v155 scale; V^T: v154 / v155 / v140 / v141 = rows 4 (g & 3) + 0..3)
    R4_S_CMP_EQ_U32      101, R_IMM(1)
    R4_S_CBRANCH_SCC1    .ll_set_vt
    R4_V_AND_B32_E32     154, R_IMM(15), 27         ; kc & 15
    P7_DA 1
    R4_V_MUL_LO_U32      154, R_VSRC(154), 25       ; * kv_stride
    P7_DA 1
    R4_V_ADD_NC_U32_E32  154, R_VSRC(154), 28       ; + 16 B column
    R4_V_AND_B32_E32     155, R_IMM(15), 0
    P7_DA 1
    R4_V_LSHLREV_B32_E32 155, R_IMM(2), 155         ; scale: (lane & 15) * 4
    R4_S_LSHR_B32        88, 3, R_IMM(1)
    R4_S_AND_B32         88, 88, R_IMM(1)           ; K page select = (wave >> 1) & 1
    R4_S_CMP_EQ_U32      RW, R_IMM(1)
    R4_S_CBRANCH_SCC0    .ll_set_done
    R4_S_MOV_B32         64, 66                     ; wave 1 loads V scales: s[64:65] = v_scale_pool (COOP_ISSUE keeps using 66)
    R4_S_MOV_B32         65, 67
    R4_S_BRANCH          .ll_set_done
.ll_set_vt:
    R4_V_AND_B32_E32     154, R_IMM(15), 27         ; 4g & 15
    P7_DA 1
    R4_V_MUL_LO_U32      154, R_VSRC(154), 25
    P7_DA 1
    R4_V_ADD_NC_U32_E32  154, R_VSRC(154), 28       ; + 4j
    P7_DA 1
    R4_V_ADD_NC_U32_E32  155, 25, 154
    P7_DA 1
    R4_V_ADD_NC_U32_E32  140, 25, 155
    P7_DA 1
    R4_V_ADD_NC_U32_E32  141, 25, 140
.ll_set_done:
%endif
%endif ; P7X_BAL

%ifdef P7X_VT
    R4_S_MOV_B32_LIT     105, 0x05010400            ; V^T transpose selectors (s28 = 0x05040100 is the 4th)
    R4_V_MOV_B32_LIT     118, 0x07030602
    R4_V_MOV_B32_LIT     119, 0x07060302
%endif
    ; first chunk load in flight before the per-wave Q prologue
    R4_S_MOV_B32         24, 90
%ifdef P7X_AS
%ifdef P7X_LS
    R4_S_MOV_B32_LIT     30, 127
    R4_S_SUB_CO_U32      46, 91, 30
    AS_S_CSELECT_B32     46, R_IMM(0), 46            ; borrow (U_end < 127) -> 0: never a fast prefetch
    R4_S_ADD_CO_U32      50, 88, R_IMM(4)
%ifdef P7X_LS2
    R4_S_MOV_B32         55, R_IMM(0)
    R4_S_MOV_B32_LIT     70, KVBUF
    R4_S_MOV_B32_LIT     101, 0xFFFF
    R4_S_MOV_B32_LIT     104, 0x8000
%endif
%endif
    R4_S_MOV_B32         73, R_IMM(0)
    BAL_PF               pro0, 0
    AS_ISSUE             pro
    AS_PF                pro1
    R4_S_ADD_CO_U32      24, 24, R_IMM(CHK)
    R4_S_CMP_LT_U32      24, 91
    R4_S_CBRANCH_SCC0    .as_pro_one
    R4_S_MOV_B32_LIT     73, KVBUF
    AS_ISSUE             pro2
    AS_PF                pro3
.as_pro_one:
    R4_S_MOV_B32         24, 90
%ifdef P7X_LS2
    R4_S_ADD_CO_U32      103, 90, R_IMM(CHK)        ; issue chunk - 64 (the step top adds 64 first)
%define AS_TC      103
%endif
%elifdef P7X_BAL
    BAL_PF               pro0, 0
    BAL_ISSUE            pro
    BAL_PF               pro1, 64
%elifdef P7X_LL
    LL_PF                pro0, 0
    COOP_LL              pro, 112, 116, 0, 68
    COOP_LL              pro2, 156, 153, 1, R_IMM(32)
%else
    COOP_ISSUE           pro, 112, 116, 68
%ifdef P7X_M2
    COOP_ISSUE           pro2, 156, 153, R_IMM(32)   ; keys 32-63 (16-wave K64: waves 8-15)
%endif
%endif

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
%ifdef P7X_M2
    R4_V_MOV_B32_LIT     136, 0xF149F2CA            ; tile b: m, l, O^T (v160-191)
    R4_V_MOV_B32_E32     137, R_IMM(0)
    %assign _r 160
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep
%endif

    ; Load Q[tok_base + min(lane_row & 7, n_valid_toks - 1), qh, lane_half*32 + 0..31]
    R4_S_LSHL_B32        30, 22, R_IMM(8)
    R4_S_ADD_CO_U32      6,  6,  30   ; (q_rot advanced per wave)
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    R4_S_ADD_CO_U32      31, 20, 23
    R4_S_SUB_CO_U32      31, 31, R_IMM(1)
    R4_V_AND_B32_E32     14, R_IMM(7), 12
    P7_DA 1
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  14, 20, 14
    R4_V_MOV_B32_E32     15, 31
    P7_DA 2
    P7_DAP 2
    R4_V_CMP_LT_U32_E32  31, 14
    P7_DA 1
    P7_DAP 1
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_S_LSHL_B32        30, 17, R_IMM(8)
    P7_DA 1
    P7_DAP 1
    R4_V_MUL_LO_U32      14, R_VSRC(14), 30
    R4_V_LSHLREV_B32_E32 15, R_IMM(7), 13           ; lane_half * 128 (32 F32s)
    P7_DA 1
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 15
    R4_V_LSHRREV_B32_E32 15, R_IMM(3), 12           ; head select = lane_row >> 3
    P7_DA 1
    P7_DAP 1
    R4_V_LSHLREV_B32_E32 15, R_IMM(8), 15           ; * 256 B (64 F32)
    P7_DA 1
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 15

    R4_GLOBAL_LOAD_B128  64, 14, 6, 0
    R4_GLOBAL_LOAD_B128  68, 14, 6, 16
    R4_GLOBAL_LOAD_B128  72, 14, 6, 32
    R4_GLOBAL_LOAD_B128  76, 14, 6, 48
    R4_GLOBAL_LOAD_B128  80, 14, 6, 64
    R4_GLOBAL_LOAD_B128  84, 14, 6, 80
    R4_GLOBAL_LOAD_B128  88, 14, 6, 96
    R4_GLOBAL_LOAD_B128  92, 14, 6, 112
%ifdef P7X_M2
    %assign _i 0
    %rep 8
    R4_GLOBAL_LOAD_B128  (192 + 4 * _i), 14, 6, (512 + 16 * _i)   ; tile b: heads qh+2, qh+3 -> v192-223
    %assign _i _i + 1
    %endrep
%endif

    ; per-wave LDS read bases (buffer 0): v2 = K (lane_row*80 + lane_half*32), v3 = k/v scales (lane_half*32),
    ; v29 = V operand (HEAD's per-wave layout: lane_half*16*68 + (lane_row & 12))
    R4_S_MOV_B32_LIT     30, 80
    R4_V_MUL_LO_U32      2, R_VSRC(12), 30
    R4_V_LSHLREV_B32_E32 15, R_IMM(5), 13
    P7_DA 1
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 15
    R4_S_MOV_B32_LIT     30, KVB
    P7_DA 1
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  2, 30, 2
    R4_S_MOV_B32_LIT     30, (KVB + KSOFF)
    R4_V_ADD_NC_U32_E32  3, 30, 15
%ifdef P7X_VT
%ifdef P7X_K64
%ifdef P7X_AS
    ; tr8 lane address (q = lane_row, h = lane_half): V row 32h + 4 (q >> 3) + (q & 3), column 8 ((q >> 2) & 1)
    ; -> tr8 #j of d-tile dt (offset 8j * VRS + 16 dt) gives lane l: d = 16 dt + q, keys 32h + 8j .. 32h + 8j + 7.
    ; The common "+ v15" (= 32h) below is pre-subtracted: v29 = row(q) * VRS + col(q) + h * (32 VRS + AS_HP - 32).
    R4_V_AND_B32_E32     29, R_IMM(3), 12
    R4_V_AND_B32_E32     140, R_IMM(8), 12
    R4_V_AND_B32_E32     141, R_IMM(4), 12
    P7_DA 2
    R4_V_LSHRREV_B32_E32 140, R_IMM(1), 140         ; 4 (q >> 3)
    P7_DA 2
    R4_V_LSHLREV_B32_E32 141, R_IMM(1), 141         ; 8 ((q >> 2) & 1)
    P7_DA 2
    R4_V_ADD_NC_U32_E32  29, R_VSRC(29), 140
    R4_S_MOV_B32_LIT     31, VRS
    P7_DA 1
    R4_V_MUL_LO_U32      29, R_VSRC(29), 31
    R4_V_LSHRREV_B32_E32 140, R_IMM(5), 15          ; h
    R4_S_MOV_B32_LIT     31, (32 * VRS + AS_HP - 32)
    P7_DA 1
    R4_V_MUL_LO_U32      140, R_VSRC(140), 31
    R4_V_ADD_NC_U32_E32  29, R_VSRC(29), 141
    P7_DA 1
    R4_V_ADD_NC_U32_E32  29, R_VSRC(29), 140
%elifdef P7X_VP
    R4_S_MOV_B32_LIT     31, VTS
    R4_V_MUL_LO_U32      29, R_VSRC(12), 31         ; V^T row d = lane_row: lane_row * VTS
%else
    R4_V_LSHLREV_B32_E32 29, R_IMM(6), 12           ; V^T row d = lane_row: lane_row * 64
%endif
    P7_DA 1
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
    P7_DA 1
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  29, 30, 29
    ; v7 = perm_sel_lo = 0x00000400 + (lane_row & 3) * 0x00000101
    R4_V_AND_B32_E32     7, R_IMM(3), 12
    R4_S_MOV_B32_LIT     31, 0x00000101
    P7_DA 1
    P7_DAP 1
    R4_V_MUL_LO_U32      7, R_VSRC(7), 31
    R4_S_MOV_B32_LIT     31, 0x00000400
    P7_DA 1
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  7, 31, 7

    R4_S_MOV_B32_LIT     40, 0x3E38AA3B             ; (1/sqrt(64)) * log2(e)
    R4_S_WAIT_LOADCNT    0

    ; Scale Q by log2(e)/sqrt(64) and compute per-row amax across all 64 dims
    R4_V_MOV_B32_E32     14, R_IMM(0)
    %assign _qi 64
    %rep 32
    R4_V_MUL_F32_E32     _qi, 40, _qi
    P7_DA 1
    P7_DAP 1
    R4_V_AND_B32_E32     15, 63, _qi
    P7_DA 1
    P7_DAP 1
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
    P7_DA 1
    P7_DAP 1
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15         ; v14 = q_amax

    ; v24 = q_scale = (q_amax == 0) ? 1.0f : q_amax / 440.0f
    ; v15 = inv_q_scale = (q_amax == 0) ? 1.0f : 440.0f / q_amax
    P7_DA 1
    P7_DAP 1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 14
    R4_V_MUL_F32_E32     24, 27, 14
    R4_V_MOV_B32_E32     11, R_F1
    P7_DA 1
    P7_DAP 1
    R4_V_CNDMASK_B32_E32 24, R_VSRC(24), 11         ; v24 = q_scale
    R4_V_RCP_F32_E32     15, R_VSRC(14)
    P7_DA 5
    P7_DAP 5
    R4_V_MUL_F32_E32     15, 26, 15
    P7_DA 1
    P7_DAP 1
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 11         ; v15 = inv_q_scale

    ; Quantize Q -> FP8 E4M3 in v[16:23] (8 VGPRs!)
    P7_DA 1
    %assign _p 0
    %rep 8
    ; [E2(i)-b] manual DA hint placement (place_da conflict site: hints differ per expansion; per-site counter)
%ifdef P7X_DAP
%ifndef _DAC1793
%assign _DAC1793 0
%endif
%if _DAC1793 == 0
    P7_DAP 1
%endif
%assign _DAC1793 _DAC1793 + 1
%endif
    R4_V_MUL_F32_E32     (64 + 4*_p + 0), R_VSRC(64 + 4*_p + 0), 15
    R4_V_MUL_F32_E32     (64 + 4*_p + 1), R_VSRC(64 + 4*_p + 1), 15
    R4_V_MUL_F32_E32     (64 + 4*_p + 2), R_VSRC(64 + 4*_p + 2), 15
    R4_V_MUL_F32_E32     (64 + 4*_p + 3), R_VSRC(64 + 4*_p + 3), 15
    P7_DA 3
    P7_DAP 3
    G1250_V_CVT_PK_FP8_F32_LO (16 + _p), (64 + 4*_p + 0), (64 + 4*_p + 1)
    P7_DA 2
    P7_DAP 2
    G1250_V_CVT_PK_FP8_F32_HI (16 + _p), (64 + 4*_p + 2), (64 + 4*_p + 3)
    %assign _p _p + 1
    %endrep
%ifdef P7X_M2
    ; M2 tile b: same Q prologue ops on v192-223 -> q_scale v152, inv v143, FP8 Q v144-151
    R4_V_MOV_B32_E32     142, R_IMM(0)
    R4_V_MUL_F32_E32     192, 40, 192
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 192
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     193, 40, 193
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 193
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     194, 40, 194
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 194
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     195, 40, 195
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 195
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     196, 40, 196
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 196
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     197, 40, 197
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 197
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     198, 40, 198
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 198
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     199, 40, 199
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 199
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     200, 40, 200
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 200
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     201, 40, 201
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 201
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     202, 40, 202
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 202
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     203, 40, 203
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 203
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     204, 40, 204
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 204
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     205, 40, 205
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 205
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     206, 40, 206
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 206
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     207, 40, 207
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 207
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     208, 40, 208
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 208
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     209, 40, 209
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 209
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     210, 40, 210
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 210
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     211, 40, 211
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 211
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     212, 40, 212
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 212
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     213, 40, 213
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 213
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     214, 40, 214
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 214
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     215, 40, 215
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 215
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     216, 40, 216
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 216
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     217, 40, 217
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 217
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     218, 40, 218
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 218
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     219, 40, 219
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 219
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     220, 40, 220
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 220
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     221, 40, 221
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 221
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     222, 40, 222
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 222
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_V_MUL_F32_E32     223, 40, 223
    P7_DA2 1
    R4_V_AND_B32_E32     143, 63, 223
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    R4_DS_BPERMUTE_B32   143, 1, 142
    R4_S_WAIT_DSCNT      0
    P7_DA2 1
    R4_V_MAX_NUM_F32_E32 142, R_VSRC(142), 143
    P7_DA2 1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 142
    R4_V_MUL_F32_E32     152, 27, 142
    R4_V_MOV_B32_E32     139, R_F1
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 152, R_VSRC(152), 139
    R4_V_RCP_F32_E32     143, R_VSRC(142)
    P7_DA2 5
    R4_V_MUL_F32_E32     143, 26, 143
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 143, R_VSRC(143), 139
    P7_DA2 1
    R4_V_MUL_F32_E32     192, R_VSRC(192), 143
    R4_V_MUL_F32_E32     193, R_VSRC(193), 143
    R4_V_MUL_F32_E32     194, R_VSRC(194), 143
    R4_V_MUL_F32_E32     195, R_VSRC(195), 143
    P7_DA2 3
    G1250_V_CVT_PK_FP8_F32_LO 144, 192, 193
    P7_DA2 2
    G1250_V_CVT_PK_FP8_F32_HI 144, 194, 195
    R4_V_MUL_F32_E32     196, R_VSRC(196), 143
    R4_V_MUL_F32_E32     197, R_VSRC(197), 143
    R4_V_MUL_F32_E32     198, R_VSRC(198), 143
    R4_V_MUL_F32_E32     199, R_VSRC(199), 143
    P7_DA2 3
    G1250_V_CVT_PK_FP8_F32_LO 145, 196, 197
    P7_DA2 2
    G1250_V_CVT_PK_FP8_F32_HI 145, 198, 199
    R4_V_MUL_F32_E32     200, R_VSRC(200), 143
    R4_V_MUL_F32_E32     201, R_VSRC(201), 143
    R4_V_MUL_F32_E32     202, R_VSRC(202), 143
    R4_V_MUL_F32_E32     203, R_VSRC(203), 143
    P7_DA2 3
    G1250_V_CVT_PK_FP8_F32_LO 146, 200, 201
    P7_DA2 2
    G1250_V_CVT_PK_FP8_F32_HI 146, 202, 203
    R4_V_MUL_F32_E32     204, R_VSRC(204), 143
    R4_V_MUL_F32_E32     205, R_VSRC(205), 143
    R4_V_MUL_F32_E32     206, R_VSRC(206), 143
    R4_V_MUL_F32_E32     207, R_VSRC(207), 143
    P7_DA2 3
    G1250_V_CVT_PK_FP8_F32_LO 147, 204, 205
    P7_DA2 2
    G1250_V_CVT_PK_FP8_F32_HI 147, 206, 207
    R4_V_MUL_F32_E32     208, R_VSRC(208), 143
    R4_V_MUL_F32_E32     209, R_VSRC(209), 143
    R4_V_MUL_F32_E32     210, R_VSRC(210), 143
    R4_V_MUL_F32_E32     211, R_VSRC(211), 143
    P7_DA2 3
    G1250_V_CVT_PK_FP8_F32_LO 148, 208, 209
    P7_DA2 2
    G1250_V_CVT_PK_FP8_F32_HI 148, 210, 211
    R4_V_MUL_F32_E32     212, R_VSRC(212), 143
    R4_V_MUL_F32_E32     213, R_VSRC(213), 143
    R4_V_MUL_F32_E32     214, R_VSRC(214), 143
    R4_V_MUL_F32_E32     215, R_VSRC(215), 143
    P7_DA2 3
    G1250_V_CVT_PK_FP8_F32_LO 149, 212, 213
    P7_DA2 2
    G1250_V_CVT_PK_FP8_F32_HI 149, 214, 215
    R4_V_MUL_F32_E32     216, R_VSRC(216), 143
    R4_V_MUL_F32_E32     217, R_VSRC(217), 143
    R4_V_MUL_F32_E32     218, R_VSRC(218), 143
    R4_V_MUL_F32_E32     219, R_VSRC(219), 143
    P7_DA2 3
    G1250_V_CVT_PK_FP8_F32_LO 150, 216, 217
    P7_DA2 2
    G1250_V_CVT_PK_FP8_F32_HI 150, 218, 219
    R4_V_MUL_F32_E32     220, R_VSRC(220), 143
    R4_V_MUL_F32_E32     221, R_VSRC(221), 143
    R4_V_MUL_F32_E32     222, R_VSRC(222), 143
    R4_V_MUL_F32_E32     223, R_VSRC(223), 143
    P7_DA2 3
    G1250_V_CVT_PK_FP8_F32_LO 151, 220, 221
    P7_DA2 2
    G1250_V_CVT_PK_FP8_F32_HI 151, 222, 223
%endif

.wave_init_done:

    ; ========================================================================
    ; Chunk loop over the WG range [U_start, U_end): store -> barrier -> prefetch next -> compute own chunks
    ; ========================================================================
%ifdef P7X_AS
    dd 0xBFCA0000                                   ; s_wait_asynccnt 0
    dd 0xBE804EC1                                   ; s_barrier_signal -1 (phase 0)
%endif
    R4_S_MOV_B32         102, R_IMM(0)              ; current buffer offset
.chunk_lp:
%ifdef P7X_AS
    ; step p (s24 = chunk p, buffer s102): phase p = every wave's chunk p is in LDS and every wave finished step p - 2
    dd 0xBF94FFFF                                   ; s_barrier_wait -1 (phase p)
    dd 0xBFCA0000                                   ; s_wait_asynccnt 0: own share of chunk p + 1 landed
    dd 0xBE804EC1                                   ; s_barrier_signal -1 (phase p + 1)
%ifdef P7X_LS2
    R4_S_ADD_CO_U32      103, 103, R_IMM(CHK)       ; issue chunk p + 2
    R4_S_CMP_LT_U32      103, 91
    R4_S_CBRANCH_SCC0    .no_pf
    R4_S_XOR_B32         73, 102, 104               ; buffer of chunk p + 2 = buffer of chunk p - 2
    AS_ISSUE_O           nxt
    AS_PF                nxt
.no_pf:
%else
    R4_S_MOV_B32         103, 24                    ; chunk to compute
    R4_S_ADD_CO_U32      104, 24, R_IMM(CHK)        ; next chunk
    R4_S_MOV_B32_LIT     30, (2 * CHK)
    R4_S_ADD_CO_U32      24, 24, 30                 ; chunk p + 2 -> buffer (p + 2) mod 4 (held chunk p - 2)
    R4_S_CMP_LT_U32      24, 91
    R4_S_CBRANCH_SCC0    .no_pf
    R4_S_MOV_B32_LIT     30, (2 * KVBUF)
    R4_S_ADD_CO_U32      73, 102, 30
    R4_S_SUB_CO_U32      31, 102, 30
    AS_S_CSELECT_B32     73, 73, 31                 ; borrow (s102 < 2 KVBUF) -> s102 + 2 KVBUF, else s102 - 2 KVBUF
    AS_ISSUE_O           nxt
    AS_PF                nxt
.no_pf:
    R4_S_MOV_B32         24, 103                    ; s24 = t_cur for the compute body
%endif ; P7X_LS2
%else
    R4_S_WAIT_LOADCNT    0
%ifdef P7X_BAL
    ; K row, V^T 4x4 byte transpose + 4 rows, scale (lanes 0-15)
    R4_V_PERM_B32        10, R_VSRC(157), R_VSRC(156), 105
    R4_V_PERM_B32        11, R_VSRC(157), R_VSRC(156), R_VSRC(118)
    R4_V_PERM_B32        25, R_VSRC(159), R_VSRC(158), 105
    R4_V_PERM_B32        26, R_VSRC(159), R_VSRC(158), R_VSRC(118)
    R4_V_ADD_NC_U32_E32  14, 102, 5
    P7_DA2 3
    R4_V_PERM_B32        156, R_VSRC(25), R_VSRC(10), 28
    R4_V_PERM_B32        157, R_VSRC(25), R_VSRC(10), R_VSRC(119)
    R4_V_ADD_NC_U32_E32  15, 102, 30
    R4_DS_STORE_B128     14, 112, 0
    R4_V_PERM_B32        158, R_VSRC(26), R_VSRC(11), 28
    R4_V_PERM_B32        159, R_VSRC(26), R_VSRC(11), R_VSRC(119)
    R4_DS_STORE_B32      15, 156, 0
    R4_DS_STORE_B32      15, 157, VTS
    R4_DS_STORE_B32      15, 158, (2 * VTS)
    R4_DS_STORE_B32      15, 159, (3 * VTS)
    R4_S_MOV_B32_LIT     S_EXEC_LO, 0x0000FFFF
    R4_V_ADD_NC_U32_E32  14, 102, 153
    R4_DS_STORE_B32      14, 116, 0
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
%ifndef P7X_OOL
    R4_S_BRANCH          .st_done
%endif
%endif
%ifndef P7X_OOL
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
    P7_DA 2
    P7_DAP 2
    R4_V_PERM_B32        112, R_VSRC(25), R_VSRC(10), 28            ; d+0
    R4_V_PERM_B32        113, R_VSRC(25), R_VSRC(10), R_VSRC(119)   ; d+1
    P7_DA 3
    P7_DAP 3
    R4_V_PERM_B32        114, R_VSRC(26), R_VSRC(11), 28            ; d+2
    R4_V_PERM_B32        115, R_VSRC(26), R_VSRC(11), R_VSRC(119)   ; d+3
    R4_DS_STORE_B32      14, 112, 0
    R4_DS_STORE_B32      14, 113, VTS
    R4_DS_STORE_B32      14, 114, (2 * VTS)
    R4_DS_STORE_B32      14, 115, (3 * VTS)
%ifdef P7X_M2
    R4_V_PERM_B32        10, R_VSRC(157), R_VSRC(156), 105
    R4_V_PERM_B32        11, R_VSRC(157), R_VSRC(156), R_VSRC(118)
    R4_V_PERM_B32        25, R_VSRC(159), R_VSRC(158), 105
    R4_V_PERM_B32        26, R_VSRC(159), R_VSRC(158), R_VSRC(118)
    P7_DA2 2
    R4_V_PERM_B32        156, R_VSRC(25), R_VSRC(10), 28
    R4_V_PERM_B32        157, R_VSRC(25), R_VSRC(10), R_VSRC(119)
    P7_DA2 3
    R4_V_PERM_B32        158, R_VSRC(26), R_VSRC(11), 28
    R4_V_PERM_B32        159, R_VSRC(26), R_VSRC(11), R_VSRC(119)
    R4_DS_STORE_B32      14, 156, 32                 ; V^T columns 32-63
    R4_DS_STORE_B32      14, 157, (VTS + 32)
    R4_DS_STORE_B32      14, 158, (2 * VTS + 32)
    R4_DS_STORE_B32      14, 159, (3 * VTS + 32)
%endif
    R4_S_BRANCH          .st_done
.st_k:
%endif
    R4_DS_STORE_B128     14, 112, 0
%ifdef P7X_M2
    R4_DS_STORE_B128     14, 156, (32 * 80)           ; K rows 32-63
%endif
    R4_S_CMP_LT_U32      RW, R_IMM(2)
    R4_S_CBRANCH_SCC0    .st_done
    R4_V_ADD_NC_U32_E32  14, 102, 30
    R4_DS_STORE_B32      14, 116, 0
%ifdef P7X_M2
    R4_DS_STORE_B32      14, 153, 128                ; scales of keys 32-63
%endif
%endif ; P7X_OOL
.st_done:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_MOV_B32         103, 24                    ; chunk to compute
    R4_S_ADD_CO_U32      24, 24, R_IMM(CHK)
%ifdef P7X_M2_MID
    R4_S_MOV_B32         39, R_IMM(0)               ; s39 = key half 1 of the next chunk still to issue
%endif
    R4_S_CMP_LT_U32      24, 91
    R4_S_CBRANCH_SCC0    .no_pf
%ifdef P7X_BAL
%ifdef P7X_OOL
    BAL_ISSUE_O          nxt
%else
    BAL_ISSUE            nxt
%endif
    BAL_PF               nxt, 64
%elifdef P7X_LL
    COOP_LL              nxt, 112, 116, 0, 68
%else
    COOP_ISSUE           nxt, 112, 116, 68
%endif
%ifdef P7X_M2
%ifdef P7X_BAL
%elifdef P7X_M2_MID
    R4_S_MOV_B32         39, R_IMM(1)
%else
%ifdef P7X_LL
    COOP_LL              nxt2, 156, 153, 1, R_IMM(32)
%else
    COOP_ISSUE           nxt2, 156, 153, R_IMM(32)
%endif
%endif
%endif
.no_pf:
    R4_S_MOV_B32         104, 24                    ; next chunk
    R4_S_MOV_B32         24, 103                    ; s24 = t_cur for the HEAD compute body
%endif ; P7X_AS
    ; own chunk?  active && my_t_start <= t_cur < my_t_end
%ifdef P7X_RC
    R4_S_SUB_CO_U32      30, 24, 92
    R4_S_CMP_LT_U32      30, 39
    R4_S_CBRANCH_SCC0    .skip_chunk
%else
    R4_S_CMP_EQ_U32      97, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_chunk
    R4_S_CMP_LT_U32      24, 92
    R4_S_CBRANCH_SCC1    .skip_chunk
    R4_S_CMP_LT_U32      24, 49
    R4_S_CBRANCH_SCC0    .skip_chunk
%endif

%ifdef P7X_K64
%ifdef P7X_M2
; ===================== P7X_M2 compute (Agent T, generated by gen_m2.py): 64 keys x two 16-row M-tiles =====================
    R4_V_ADD_NC_U32_E32  4, 102, 2                  ; K read base
    R4_V_ADD_NC_U32_E32  117, 102, 3                ; scales read base (KS; VS at +256)
    R4_V_ADD_NC_U32_E32  6, 102, 29                 ; V^T read base
    R4_DS_LOAD_B128      72, 4, 0
    R4_DS_LOAD_B128      76, 4, 16
    R4_DS_LOAD_B128      80, 4, 1280
    R4_DS_LOAD_B128      84, 4, 1296
    R4_DS_LOAD_B128      104, 4, (2560 + AS_HPK)
    R4_DS_LOAD_B128      108, 4, (2576 + AS_HPK)
    R4_DS_LOAD_B128      232, 4, (3840 + AS_HPK)
    R4_DS_LOAD_B128      236, 4, (3856 + AS_HPK)
    R4_DS_LOAD_B128      200, 117, 0
    R4_DS_LOAD_B128      204, 117, 16
    R4_DS_LOAD_B128      208, 117, 64
    R4_DS_LOAD_B128      212, 117, 80
    R4_DS_LOAD_B128      240, 117, 128
    R4_DS_LOAD_B128      244, 117, 144
    R4_DS_LOAD_B128      128, 117, 192
    R4_DS_LOAD_B128      132, 117, 208
    R4_S_WAIT_DSCNT      14
    P7_WMMA_FP8_C0       64, 72, 16
    P7_WMMA_FP8_C0       192, 72, 144
    R4_S_WAIT_DSCNT      12
    P7_WMMA_FP8_C0       88, 80, 16
    P7_WMMA_FP8_C0       216, 80, 144
    R4_S_WAIT_DSCNT      10
    P7_WMMA_FP8_C0       120, 104, 16
    P7_WMMA_FP8_C0       248, 104, 144
    R4_DS_LOAD_B128      104, 117, 256
    R4_DS_LOAD_B128      108, 117, 272
    R4_S_WAIT_DSCNT      10
    P7_WMMA_FP8_C0       96, 232, 16
    P7_WMMA_FP8_C0       224, 232, 144
    R4_DS_LOAD_B128      232, 117, 320
    R4_DS_LOAD_B128      236, 117, 336
    R4_S_WAIT_DSCNT      10
%ifdef P7X_FOLD
    PK_MUL               64, 64, 200, 3
    PK_MUL               66, 66, 202, 3
    PK_MUL               68, 68, 204, 3
    PK_MUL               70, 70, 206, 3
    PK_MUL               192, 192, 200, 3
    PK_MUL               194, 194, 202, 3
    PK_MUL               196, 196, 204, 3
    PK_MUL               198, 198, 206, 3
%else
    PK_MUL               10, 24, 200, 2
    PK_MUL               14, 24, 202, 2
    PK_MUL               138, 24, 204, 2
    PK_MUL               142, 24, 206, 2
    PK_MUL               200, 152, 200, 2
    PK_MUL               202, 152, 202, 2
    PK_MUL               204, 152, 204, 2
    PK_MUL               206, 152, 206, 2
    PK_MUL               64, 64, 10, 3
    PK_MUL               66, 66, 14, 3
    PK_MUL               68, 68, 138, 3
    PK_MUL               70, 70, 142, 3
    PK_MUL               192, 192, 200, 3
    PK_MUL               194, 194, 202, 3
    PK_MUL               196, 196, 204, 3
    PK_MUL               198, 198, 206, 3
%endif
    R4_S_WAIT_DSCNT      8
%ifdef P7X_FOLD
    PK_MUL               88, 88, 208, 3
    PK_MUL               90, 90, 210, 3
    PK_MUL               92, 92, 212, 3
    PK_MUL               94, 94, 214, 3
    PK_MUL               216, 216, 208, 3
    PK_MUL               218, 218, 210, 3
    PK_MUL               220, 220, 212, 3
    PK_MUL               222, 222, 214, 3
%else
    PK_MUL               10, 24, 208, 2
    PK_MUL               14, 24, 210, 2
    PK_MUL               138, 24, 212, 2
    PK_MUL               142, 24, 214, 2
    PK_MUL               208, 152, 208, 2
    PK_MUL               210, 152, 210, 2
    PK_MUL               212, 152, 212, 2
    PK_MUL               214, 152, 214, 2
    PK_MUL               88, 88, 10, 3
    PK_MUL               90, 90, 14, 3
    PK_MUL               92, 92, 138, 3
    PK_MUL               94, 94, 142, 3
    PK_MUL               216, 216, 208, 3
    PK_MUL               218, 218, 210, 3
    PK_MUL               220, 220, 212, 3
    PK_MUL               222, 222, 214, 3
%endif
    R4_S_WAIT_DSCNT      6
%ifdef P7X_FOLD
    PK_MUL               120, 120, 240, 3
    PK_MUL               122, 122, 242, 3
    PK_MUL               124, 124, 244, 3
    PK_MUL               126, 126, 246, 3
    PK_MUL               248, 248, 240, 3
    PK_MUL               250, 250, 242, 3
    PK_MUL               252, 252, 244, 3
    PK_MUL               254, 254, 246, 3
%else
    PK_MUL               10, 24, 240, 2
    PK_MUL               14, 24, 242, 2
    PK_MUL               138, 24, 244, 2
    PK_MUL               142, 24, 246, 2
    PK_MUL               240, 152, 240, 2
    PK_MUL               242, 152, 242, 2
    PK_MUL               244, 152, 244, 2
    PK_MUL               246, 152, 246, 2
    PK_MUL               120, 120, 10, 3
    PK_MUL               122, 122, 14, 3
    PK_MUL               124, 124, 138, 3
    PK_MUL               126, 126, 142, 3
    PK_MUL               248, 248, 240, 3
    PK_MUL               250, 250, 242, 3
    PK_MUL               252, 252, 244, 3
    PK_MUL               254, 254, 246, 3
%endif
    R4_DS_LOAD_B128      240, 117, 384
    R4_DS_LOAD_B128      244, 117, 400
    R4_S_WAIT_DSCNT      6
%ifdef P7X_FOLD
    PK_MUL               96, 96, 128, 3
    PK_MUL               98, 98, 130, 3
    PK_MUL               100, 100, 132, 3
    PK_MUL               102, 102, 134, 3
    PK_MUL               224, 224, 128, 3
    PK_MUL               226, 226, 130, 3
    PK_MUL               228, 228, 132, 3
    PK_MUL               230, 230, 134, 3
%else
    PK_MUL               10, 24, 128, 2
    PK_MUL               14, 24, 130, 2
    PK_MUL               138, 24, 132, 2
    PK_MUL               142, 24, 134, 2
    PK_MUL               128, 152, 128, 2
    PK_MUL               130, 152, 130, 2
    PK_MUL               132, 152, 132, 2
    PK_MUL               134, 152, 134, 2
    PK_MUL               96, 96, 10, 3
    PK_MUL               98, 98, 14, 3
    PK_MUL               100, 100, 138, 3
    PK_MUL               102, 102, 142, 3
    PK_MUL               224, 224, 128, 3
    PK_MUL               226, 226, 130, 3
    PK_MUL               228, 228, 132, 3
    PK_MUL               230, 230, 134, 3
%endif
    R4_DS_LOAD_B128      128, 117, 448
    R4_DS_LOAD_B128      132, 117, 464
%ifdef P7X_M2_MID
    R4_S_CMP_EQ_U32      39, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m2_mid_done
    R4_S_MOV_B32         24, 104                    ; t = next chunk
%ifdef P7X_LL
    COOP_LL              mid2, 156, 153, 1, R_IMM(32)
%else
    COOP_ISSUE           mid2, 156, 153, R_IMM(32)
%endif
    R4_S_MOV_B32         24, 103
    R4_S_MOV_B32         39, R_IMM(0)
.m2_mid_done:
%endif
%ifdef P7X_RC
    R4_S_SUB_CO_U32      30, 24, 51
    R4_S_CMP_LT_U32      30, 68
    R4_S_CBRANCH_SCC0    .m2_do_mask
%else
    R4_S_CMP_LT_U32      24, 51
    R4_S_CBRANCH_SCC1    .m2_do_mask
    R4_S_ADD_CO_U32      30, 24, R_IMM(64)
    R4_S_ADD_CO_U32      31, 47, R_IMM(1)
    R4_S_CMP_LT_U32      31, 30
%endif
%macro M2_MASK_BLOCK 0
.m2_do_mask:
    R4_V_AND_B32_E32     10, R_IMM(7), 0
    P7_DA2 1
    R4_V_ADD_NC_U32_E32  10, 47, 10                 ; v10 = q_pos
    R4_V_MOV_B32_E32     11, R_IMM(0)               ; v11 = t_start (full attn)
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m2_mask_prep
    R4_S_MOV_B32_LIT     30, 2048
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 10
    R4_V_MOV_B32_E32     15, 30
    P7_DA2 1
    R4_V_SUB_NC_U32_E32  15, R_VSRC(14), 15
    R4_V_CMP_LT_U32_E32  30, 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 15
.m2_mask_prep:
    R4_V_LSHLREV_B32_E32 14, R_IMM(3), 13
    P7_DA2 1
    R4_V_ADD_NC_U32_E32  14, 24, 14                 ; v14 = k_pos of S0 row j=0 (t + 8 * lane_half)
    R4_V_MOV_B32_E32     15, 29                     ; -inf
    P7_DA2 2
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 64, R_VSRC(64), 15
    R4_V_CNDMASK_B32_E32 192, R_VSRC(192), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 64, R_VSRC(64), 15
    R4_V_CNDMASK_B32_E32 192, R_VSRC(192), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 65, R_VSRC(65), 15
    R4_V_CNDMASK_B32_E32 193, R_VSRC(193), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 65, R_VSRC(65), 15
    R4_V_CNDMASK_B32_E32 193, R_VSRC(193), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 66, R_VSRC(66), 15
    R4_V_CNDMASK_B32_E32 194, R_VSRC(194), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 66, R_VSRC(66), 15
    R4_V_CNDMASK_B32_E32 194, R_VSRC(194), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 67, R_VSRC(67), 15
    R4_V_CNDMASK_B32_E32 195, R_VSRC(195), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 67, R_VSRC(67), 15
    R4_V_CNDMASK_B32_E32 195, R_VSRC(195), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 68, R_VSRC(68), 15
    R4_V_CNDMASK_B32_E32 196, R_VSRC(196), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 68, R_VSRC(68), 15
    R4_V_CNDMASK_B32_E32 196, R_VSRC(196), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 69, R_VSRC(69), 15
    R4_V_CNDMASK_B32_E32 197, R_VSRC(197), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 69, R_VSRC(69), 15
    R4_V_CNDMASK_B32_E32 197, R_VSRC(197), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 70, R_VSRC(70), 15
    R4_V_CNDMASK_B32_E32 198, R_VSRC(198), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 70, R_VSRC(70), 15
    R4_V_CNDMASK_B32_E32 198, R_VSRC(198), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 71, R_VSRC(71), 15
    R4_V_CNDMASK_B32_E32 199, R_VSRC(199), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 71, R_VSRC(71), 15
    R4_V_CNDMASK_B32_E32 199, R_VSRC(199), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_ADD_NC_U32_E32  14, R_IMM(8), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 88, R_VSRC(88), 15
    R4_V_CNDMASK_B32_E32 216, R_VSRC(216), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 88, R_VSRC(88), 15
    R4_V_CNDMASK_B32_E32 216, R_VSRC(216), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 89, R_VSRC(89), 15
    R4_V_CNDMASK_B32_E32 217, R_VSRC(217), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 89, R_VSRC(89), 15
    R4_V_CNDMASK_B32_E32 217, R_VSRC(217), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 90, R_VSRC(90), 15
    R4_V_CNDMASK_B32_E32 218, R_VSRC(218), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 90, R_VSRC(90), 15
    R4_V_CNDMASK_B32_E32 218, R_VSRC(218), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 91, R_VSRC(91), 15
    R4_V_CNDMASK_B32_E32 219, R_VSRC(219), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 91, R_VSRC(91), 15
    R4_V_CNDMASK_B32_E32 219, R_VSRC(219), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 92, R_VSRC(92), 15
    R4_V_CNDMASK_B32_E32 220, R_VSRC(220), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 92, R_VSRC(92), 15
    R4_V_CNDMASK_B32_E32 220, R_VSRC(220), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 93, R_VSRC(93), 15
    R4_V_CNDMASK_B32_E32 221, R_VSRC(221), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 93, R_VSRC(93), 15
    R4_V_CNDMASK_B32_E32 221, R_VSRC(221), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 94, R_VSRC(94), 15
    R4_V_CNDMASK_B32_E32 222, R_VSRC(222), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 94, R_VSRC(94), 15
    R4_V_CNDMASK_B32_E32 222, R_VSRC(222), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 95, R_VSRC(95), 15
    R4_V_CNDMASK_B32_E32 223, R_VSRC(223), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 95, R_VSRC(95), 15
    R4_V_CNDMASK_B32_E32 223, R_VSRC(223), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_ADD_NC_U32_E32  14, R_IMM(8), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 120, R_VSRC(120), 15
    R4_V_CNDMASK_B32_E32 248, R_VSRC(248), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 120, R_VSRC(120), 15
    R4_V_CNDMASK_B32_E32 248, R_VSRC(248), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 121, R_VSRC(121), 15
    R4_V_CNDMASK_B32_E32 249, R_VSRC(249), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 121, R_VSRC(121), 15
    R4_V_CNDMASK_B32_E32 249, R_VSRC(249), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 122, R_VSRC(122), 15
    R4_V_CNDMASK_B32_E32 250, R_VSRC(250), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 122, R_VSRC(122), 15
    R4_V_CNDMASK_B32_E32 250, R_VSRC(250), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 123, R_VSRC(123), 15
    R4_V_CNDMASK_B32_E32 251, R_VSRC(251), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 123, R_VSRC(123), 15
    R4_V_CNDMASK_B32_E32 251, R_VSRC(251), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 124, R_VSRC(124), 15
    R4_V_CNDMASK_B32_E32 252, R_VSRC(252), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 124, R_VSRC(124), 15
    R4_V_CNDMASK_B32_E32 252, R_VSRC(252), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 125, R_VSRC(125), 15
    R4_V_CNDMASK_B32_E32 253, R_VSRC(253), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 125, R_VSRC(125), 15
    R4_V_CNDMASK_B32_E32 253, R_VSRC(253), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 126, R_VSRC(126), 15
    R4_V_CNDMASK_B32_E32 254, R_VSRC(254), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 126, R_VSRC(126), 15
    R4_V_CNDMASK_B32_E32 254, R_VSRC(254), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 127, R_VSRC(127), 15
    R4_V_CNDMASK_B32_E32 255, R_VSRC(255), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 127, R_VSRC(127), 15
    R4_V_CNDMASK_B32_E32 255, R_VSRC(255), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_ADD_NC_U32_E32  14, R_IMM(8), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 96, R_VSRC(96), 15
    R4_V_CNDMASK_B32_E32 224, R_VSRC(224), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 96, R_VSRC(96), 15
    R4_V_CNDMASK_B32_E32 224, R_VSRC(224), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 97, R_VSRC(97), 15
    R4_V_CNDMASK_B32_E32 225, R_VSRC(225), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 97, R_VSRC(97), 15
    R4_V_CNDMASK_B32_E32 225, R_VSRC(225), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 98, R_VSRC(98), 15
    R4_V_CNDMASK_B32_E32 226, R_VSRC(226), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 98, R_VSRC(98), 15
    R4_V_CNDMASK_B32_E32 226, R_VSRC(226), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 99, R_VSRC(99), 15
    R4_V_CNDMASK_B32_E32 227, R_VSRC(227), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 99, R_VSRC(99), 15
    R4_V_CNDMASK_B32_E32 227, R_VSRC(227), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 100, R_VSRC(100), 15
    R4_V_CNDMASK_B32_E32 228, R_VSRC(228), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 100, R_VSRC(100), 15
    R4_V_CNDMASK_B32_E32 228, R_VSRC(228), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 101, R_VSRC(101), 15
    R4_V_CNDMASK_B32_E32 229, R_VSRC(229), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 101, R_VSRC(101), 15
    R4_V_CNDMASK_B32_E32 229, R_VSRC(229), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 102, R_VSRC(102), 15
    R4_V_CNDMASK_B32_E32 230, R_VSRC(230), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 102, R_VSRC(102), 15
    R4_V_CNDMASK_B32_E32 230, R_VSRC(230), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    P7_DA2 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 103, R_VSRC(103), 15
    R4_V_CNDMASK_B32_E32 231, R_VSRC(231), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 103, R_VSRC(103), 15
    R4_V_CNDMASK_B32_E32 231, R_VSRC(231), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
%endmacro
%ifdef P7X_RC
%elifdef P7X_OOL
    R4_S_CBRANCH_SCC1    .m2_do_mask
%else
    R4_S_CBRANCH_SCC0    .m2_no_mask
    M2_MASK_BLOCK
%endif
.m2_no_mask:
    P7_V_MAX3_NUM_F32    72, 64, 65, 66
    P7_V_MAX3_NUM_F32    200, 192, 193, 194
    P7_V_MAX3_NUM_F32    73, 67, 68, 69
    P7_V_MAX3_NUM_F32    201, 195, 196, 197
    P7_V_MAX3_NUM_F32    74, 70, 71, 88
    P7_V_MAX3_NUM_F32    202, 198, 199, 216
    P7_V_MAX3_NUM_F32    75, 89, 90, 91
    P7_V_MAX3_NUM_F32    203, 217, 218, 219
    P7_V_MAX3_NUM_F32    76, 92, 93, 94
    P7_V_MAX3_NUM_F32    204, 220, 221, 222
    P7_V_MAX3_NUM_F32    77, 95, 120, 121
    P7_V_MAX3_NUM_F32    205, 223, 248, 249
    P7_V_MAX3_NUM_F32    78, 122, 123, 124
    P7_V_MAX3_NUM_F32    206, 250, 251, 252
    P7_V_MAX3_NUM_F32    79, 125, 126, 127
    P7_V_MAX3_NUM_F32    207, 253, 254, 255
    P7_V_MAX3_NUM_F32    80, 96, 97, 98
    P7_V_MAX3_NUM_F32    208, 224, 225, 226
    P7_V_MAX3_NUM_F32    81, 99, 100, 101
    P7_V_MAX3_NUM_F32    209, 227, 228, 229
    R4_V_MAX_NUM_F32_E32 82, R_VSRC(102), 103
    R4_V_MAX_NUM_F32_E32 210, R_VSRC(230), 231
    P7_V_MAX3_NUM_F32    72, 72, 73, 74
    P7_V_MAX3_NUM_F32    200, 200, 201, 202
    P7_V_MAX3_NUM_F32    75, 75, 76, 77
    P7_V_MAX3_NUM_F32    203, 203, 204, 205
    P7_V_MAX3_NUM_F32    78, 78, 79, 80
    P7_V_MAX3_NUM_F32    206, 206, 207, 208
    R4_V_MAX_NUM_F32_E32 81, R_VSRC(81), 82
    R4_V_MAX_NUM_F32_E32 209, R_VSRC(209), 210
    P7_DA2 4
    P7_V_MAX3_NUM_F32    72, 72, 75, 78
    P7_DA2 4
    P7_V_MAX3_NUM_F32    200, 200, 203, 206
    P7_DA2 2
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(72), 81
    P7_DA2 2
    R4_V_MAX_NUM_F32_E32 139, R_VSRC(200), 209
    P7_DA2 2
    P7_V_MOV             14, 11
    P7_DA2 2
    P7_V_MOV             142, 139
    P7_DA2 2
    P7_V_PERMLANE16_SWAP 11, 14
    P7_DA2 2
    P7_V_PERMLANE16_SWAP 139, 142
    P7_DA2 2
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14
    P7_DA2 2
    R4_V_MAX_NUM_F32_E32 139, R_VSRC(139), 142
%ifdef P7X_FOLD
    P7_DA2 2
    R4_V_MUL_F32_E32     11, R_VSRC(24), 11         ; m_chunk (tile 0) = qs * max(S * ks)
    P7_DA2 2
    R4_V_MUL_F32_E32     139, R_VSRC(152), 139      ; tile 1
%endif
    P7_DA2 2
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(8), 11
    P7_DA2 2
    R4_V_MAX_NUM_F32_E32 139, R_VSRC(136), 139
    P7_DA2 2
    R4_V_SUB_F32_E32     14, R_VSRC(8), 11
    P7_DA2 2
    R4_V_SUB_F32_E32     142, R_VSRC(136), 139
%ifdef P7X_FOLD
    PK_FMA_QM            64, 64, 24, 10
%else
    PK_SUBB              64, 64, 10
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            192, 192, 152, 138
%else
    PK_SUBB              192, 192, 138
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            88, 88, 24, 10
%else
    PK_SUBB              88, 88, 10
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            216, 216, 152, 138
%else
    PK_SUBB              216, 216, 138
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            120, 120, 24, 10
%else
    PK_SUBB              120, 120, 10
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            248, 248, 152, 138
%else
    PK_SUBB              248, 248, 138
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            96, 96, 24, 10
%else
    PK_SUBB              96, 96, 10
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            224, 224, 152, 138
%else
    PK_SUBB              224, 224, 138
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            66, 66, 24, 10
%else
    PK_SUBB              66, 66, 10
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            194, 194, 152, 138
%else
    PK_SUBB              194, 194, 138
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            90, 90, 24, 10
%else
    PK_SUBB              90, 90, 10
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            218, 218, 152, 138
%else
    PK_SUBB              218, 218, 138
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            122, 122, 24, 10
%else
    PK_SUBB              122, 122, 10
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            250, 250, 152, 138
%else
    PK_SUBB              250, 250, 138
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            98, 98, 24, 10
%else
    PK_SUBB              98, 98, 10
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            226, 226, 152, 138
%else
    PK_SUBB              226, 226, 138
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            68, 68, 24, 10
%else
    PK_SUBB              68, 68, 10
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            196, 196, 152, 138
%else
    PK_SUBB              196, 196, 138
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            92, 92, 24, 10
%else
    PK_SUBB              92, 92, 10
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            220, 220, 152, 138
%else
    PK_SUBB              220, 220, 138
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            124, 124, 24, 10
%else
    PK_SUBB              124, 124, 10
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            252, 252, 152, 138
%else
    PK_SUBB              252, 252, 138
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            100, 100, 24, 10
%else
    PK_SUBB              100, 100, 10
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            228, 228, 152, 138
%else
    PK_SUBB              228, 228, 138
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            70, 70, 24, 10
%else
    PK_SUBB              70, 70, 10
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            198, 198, 152, 138
%else
    PK_SUBB              198, 198, 138
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            94, 94, 24, 10
%else
    PK_SUBB              94, 94, 10
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            222, 222, 152, 138
%else
    PK_SUBB              222, 222, 138
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            126, 126, 24, 10
%else
    PK_SUBB              126, 126, 10
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            254, 254, 152, 138
%else
    PK_SUBB              254, 254, 138
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            102, 102, 24, 10
%else
    PK_SUBB              102, 102, 10
%endif
%ifdef P7X_FOLD
    PK_FMA_QM            230, 230, 152, 138
%else
    PK_SUBB              230, 230, 138
%endif
    R4_V_EXP_F32_E32     10, R_VSRC(14)
    R4_V_EXP_F32_E32     138, R_VSRC(142)
    R4_V_MOV_B32_E32     8,  R_VSRC(11)
    R4_V_MOV_B32_E32     136,  R_VSRC(139)
    R4_V_EXP_F32_E32     64, R_VSRC(64)
    R4_V_EXP_F32_E32     192, R_VSRC(192)
    R4_V_EXP_F32_E32     65, R_VSRC(65)
    R4_V_EXP_F32_E32     193, R_VSRC(193)
    R4_V_EXP_F32_E32     88, R_VSRC(88)
    R4_V_EXP_F32_E32     216, R_VSRC(216)
    R4_V_EXP_F32_E32     89, R_VSRC(89)
    R4_V_EXP_F32_E32     217, R_VSRC(217)
    R4_V_EXP_F32_E32     120, R_VSRC(120)
    R4_V_EXP_F32_E32     248, R_VSRC(248)
    R4_V_EXP_F32_E32     121, R_VSRC(121)
    R4_V_EXP_F32_E32     249, R_VSRC(249)
    R4_V_EXP_F32_E32     96, R_VSRC(96)
    R4_V_EXP_F32_E32     224, R_VSRC(224)
    R4_V_EXP_F32_E32     97, R_VSRC(97)
    R4_V_EXP_F32_E32     225, R_VSRC(225)
    R4_V_EXP_F32_E32     66, R_VSRC(66)
    R4_V_EXP_F32_E32     194, R_VSRC(194)
    R4_V_EXP_F32_E32     67, R_VSRC(67)
    R4_V_EXP_F32_E32     195, R_VSRC(195)
    R4_V_EXP_F32_E32     90, R_VSRC(90)
    R4_V_EXP_F32_E32     218, R_VSRC(218)
    R4_V_EXP_F32_E32     91, R_VSRC(91)
    R4_V_EXP_F32_E32     219, R_VSRC(219)
    R4_V_EXP_F32_E32     122, R_VSRC(122)
    R4_V_EXP_F32_E32     250, R_VSRC(250)
    R4_V_EXP_F32_E32     123, R_VSRC(123)
    R4_V_EXP_F32_E32     251, R_VSRC(251)
    R4_V_EXP_F32_E32     98, R_VSRC(98)
    R4_V_EXP_F32_E32     226, R_VSRC(226)
    R4_V_EXP_F32_E32     99, R_VSRC(99)
    R4_V_EXP_F32_E32     227, R_VSRC(227)
    R4_V_EXP_F32_E32     68, R_VSRC(68)
    R4_V_EXP_F32_E32     196, R_VSRC(196)
    R4_V_EXP_F32_E32     69, R_VSRC(69)
    R4_V_EXP_F32_E32     197, R_VSRC(197)
    R4_V_EXP_F32_E32     92, R_VSRC(92)
    R4_V_EXP_F32_E32     220, R_VSRC(220)
    R4_V_EXP_F32_E32     93, R_VSRC(93)
    R4_V_EXP_F32_E32     221, R_VSRC(221)
    R4_V_EXP_F32_E32     124, R_VSRC(124)
    R4_V_EXP_F32_E32     252, R_VSRC(252)
    R4_V_EXP_F32_E32     125, R_VSRC(125)
    R4_V_EXP_F32_E32     253, R_VSRC(253)
    R4_V_EXP_F32_E32     100, R_VSRC(100)
    R4_V_EXP_F32_E32     228, R_VSRC(228)
    R4_V_EXP_F32_E32     101, R_VSRC(101)
    R4_V_EXP_F32_E32     229, R_VSRC(229)
    R4_V_EXP_F32_E32     70, R_VSRC(70)
    R4_V_EXP_F32_E32     198, R_VSRC(198)
    R4_V_EXP_F32_E32     71, R_VSRC(71)
    R4_V_EXP_F32_E32     199, R_VSRC(199)
    R4_V_EXP_F32_E32     94, R_VSRC(94)
    R4_V_EXP_F32_E32     222, R_VSRC(222)
    R4_V_EXP_F32_E32     95, R_VSRC(95)
    R4_V_EXP_F32_E32     223, R_VSRC(223)
    R4_V_EXP_F32_E32     126, R_VSRC(126)
    R4_V_EXP_F32_E32     254, R_VSRC(254)
    R4_V_EXP_F32_E32     127, R_VSRC(127)
    R4_V_EXP_F32_E32     255, R_VSRC(255)
    R4_V_EXP_F32_E32     102, R_VSRC(102)
    R4_V_EXP_F32_E32     230, R_VSRC(230)
    R4_V_EXP_F32_E32     103, R_VSRC(103)
    R4_V_EXP_F32_E32     231, R_VSRC(231)
%macro PK_ADD 3 ; dst, a, b (pairs)
        dd (0xCC294000 | ((%1) & 0xFF))
        dd (0x18000000 | (128 << 18) | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro
    PK_ADD               72, 64, 66
    PK_ADD               200, 192, 194
    PK_ADD               74, 68, 70
    PK_ADD               202, 196, 198
    PK_ADD               76, 88, 90
    PK_ADD               204, 216, 218
    PK_ADD               78, 92, 94
    PK_ADD               206, 220, 222
    PK_ADD               80, 120, 122
    PK_ADD               208, 248, 250
    PK_ADD               82, 124, 126
    PK_ADD               210, 252, 254
    PK_ADD               84, 96, 98
    PK_ADD               212, 224, 226
    PK_ADD               86, 100, 102
    PK_ADD               214, 228, 230
    PK_ADD               72, 72, 74
    PK_ADD               200, 200, 202
    PK_ADD               76, 76, 78
    PK_ADD               204, 204, 206
    PK_ADD               80, 80, 82
    PK_ADD               208, 208, 210
    PK_ADD               84, 84, 86
    PK_ADD               212, 212, 214
    PK_ADD               72, 72, 76
    PK_ADD               200, 200, 204
    P7_DA2 4
    PK_ADD               80, 80, 84
    P7_DA2 4
    PK_ADD               208, 208, 212
    P7_DA2 2
    PK_ADD               72, 72, 80
    P7_DA2 2
    PK_ADD               200, 200, 208
    P7_DA2 2
    R4_V_ADD_F32_E32     11, R_VSRC(72), 73
    P7_DA2 2
    R4_V_ADD_F32_E32     139, R_VSRC(200), 201
    P7_DA2 2
    P7_V_MOV             15, 11
    P7_DA2 2
    P7_V_MOV             143, 139
    P7_DA2 2
    P7_V_PERMLANE16_SWAP 11, 15
    P7_DA2 2
    P7_V_PERMLANE16_SWAP 139, 143
    P7_DA2 2
    R4_V_ADD_F32_E32     11, R_VSRC(11), 15
    P7_DA2 2
    R4_V_ADD_F32_E32     139, R_VSRC(139), 143
    P7_DA2 2
    R4_V_FMA_F32         9,  R_VSRC(9), R_VSRC(10), R_VSRC(11)
    P7_DA2 2
    R4_V_FMA_F32         137,  R_VSRC(137), R_VSRC(138), R_VSRC(139)
%macro M2_RESC_A 0
    PK_MUL               32, 10, 32, 2
    PK_MUL               34, 10, 34, 2
    PK_MUL               36, 10, 36, 2
    PK_MUL               38, 10, 38, 2
    PK_MUL               40, 10, 40, 2
    PK_MUL               42, 10, 42, 2
    PK_MUL               44, 10, 44, 2
    PK_MUL               46, 10, 46, 2
    PK_MUL               48, 10, 48, 2
    PK_MUL               50, 10, 50, 2
    PK_MUL               52, 10, 52, 2
    PK_MUL               54, 10, 54, 2
    PK_MUL               56, 10, 56, 2
    PK_MUL               58, 10, 58, 2
    PK_MUL               60, 10, 60, 2
    PK_MUL               62, 10, 62, 2
%endmacro
    R4_V_CMP_NE_U32_E32  R_F1, 10
%ifdef P7X_OOL
    R4_S_CBRANCH_VCCNZ   .m2_resc_a_do
%else
    R4_S_CBRANCH_VCCZ    .m2_resc_a
    M2_RESC_A
%endif
.m2_resc_a:
%macro M2_RESC_B 0
    PK_MUL               160, 138, 160, 2
    PK_MUL               162, 138, 162, 2
    PK_MUL               164, 138, 164, 2
    PK_MUL               166, 138, 166, 2
    PK_MUL               168, 138, 168, 2
    PK_MUL               170, 138, 170, 2
    PK_MUL               172, 138, 172, 2
    PK_MUL               174, 138, 174, 2
    PK_MUL               176, 138, 176, 2
    PK_MUL               178, 138, 178, 2
    PK_MUL               180, 138, 180, 2
    PK_MUL               182, 138, 182, 2
    PK_MUL               184, 138, 184, 2
    PK_MUL               186, 138, 186, 2
    PK_MUL               188, 138, 188, 2
    PK_MUL               190, 138, 190, 2
%endmacro
    R4_V_CMP_NE_U32_E32  R_F1, 138
%ifdef P7X_OOL
    R4_S_CBRANCH_VCCNZ   .m2_resc_b_do
%else
    R4_S_CBRANCH_VCCZ    .m2_resc_b
    M2_RESC_B
%endif
.m2_resc_b:
    R4_S_WAIT_DSCNT      6
    PK_MUL               64, 64, 104, 3
    PK_MUL               192, 192, 104, 3
    PK_MUL               66, 66, 106, 3
    PK_MUL               194, 194, 106, 3
    PK_MUL               68, 68, 108, 3
    PK_MUL               196, 196, 108, 3
    PK_MUL               70, 70, 110, 3
    PK_MUL               198, 198, 110, 3
%ifdef P7X_AS
    AS_TR8               104, 0
%else
    R4_DS_LOAD_B128      104, 6, (VT_DT * 0 + 0)
    R4_DS_LOAD_B128      108, 6, (VT_DT * 0 + 16)
%endif
    R4_S_WAIT_DSCNT      AS_W(6, 8)
    PK_MUL               88, 88, 232, 3
    PK_MUL               216, 216, 232, 3
    PK_MUL               90, 90, 234, 3
    PK_MUL               218, 218, 234, 3
    PK_MUL               92, 92, 236, 3
    PK_MUL               220, 220, 236, 3
    PK_MUL               94, 94, 238, 3
    PK_MUL               222, 222, 238, 3
%ifdef P7X_AS
    AS_TR8               232, 1
%else
    R4_DS_LOAD_B128      232, 6, (VT_DT * 1 + 0)
    R4_DS_LOAD_B128      236, 6, (VT_DT * 1 + 16)
%endif
    R4_S_WAIT_DSCNT      AS_W(6, 10)
    PK_MUL               120, 120, 240, 3
    PK_MUL               248, 248, 240, 3
    PK_MUL               122, 122, 242, 3
    PK_MUL               250, 250, 242, 3
    PK_MUL               124, 124, 244, 3
    PK_MUL               252, 252, 244, 3
    PK_MUL               126, 126, 246, 3
    PK_MUL               254, 254, 246, 3
%ifdef P7X_AS
    AS_TR8               240, 2
%else
    R4_DS_LOAD_B128      240, 6, (VT_DT * 2 + 0)
    R4_DS_LOAD_B128      244, 6, (VT_DT * 2 + 16)
%endif
    R4_S_WAIT_DSCNT      AS_W(6, 12)
    PK_MUL               96, 96, 128, 3
    PK_MUL               224, 224, 128, 3
    PK_MUL               98, 98, 130, 3
    PK_MUL               226, 226, 130, 3
    PK_MUL               100, 100, 132, 3
    PK_MUL               228, 228, 132, 3
    PK_MUL               102, 102, 134, 3
    PK_MUL               230, 230, 134, 3
%ifdef P7X_AS
    AS_TR8               128, 3
%else
    R4_DS_LOAD_B128      128, 6, (VT_DT * 3 + 0)
    R4_DS_LOAD_B128      132, 6, (VT_DT * 3 + 16)
%endif
    P7_V_MAX3_NUM_F32    72, 64, 65, 66
    P7_V_MAX3_NUM_F32    200, 192, 193, 194
    P7_V_MAX3_NUM_F32    73, 67, 68, 69
    P7_V_MAX3_NUM_F32    201, 195, 196, 197
    P7_V_MAX3_NUM_F32    74, 70, 71, 88
    P7_V_MAX3_NUM_F32    202, 198, 199, 216
    P7_V_MAX3_NUM_F32    75, 89, 90, 91
    P7_V_MAX3_NUM_F32    203, 217, 218, 219
    P7_V_MAX3_NUM_F32    76, 92, 93, 94
    P7_V_MAX3_NUM_F32    204, 220, 221, 222
    P7_V_MAX3_NUM_F32    77, 95, 120, 121
    P7_V_MAX3_NUM_F32    205, 223, 248, 249
    P7_V_MAX3_NUM_F32    78, 122, 123, 124
    P7_V_MAX3_NUM_F32    206, 250, 251, 252
    P7_V_MAX3_NUM_F32    79, 125, 126, 127
    P7_V_MAX3_NUM_F32    207, 253, 254, 255
    P7_V_MAX3_NUM_F32    80, 96, 97, 98
    P7_V_MAX3_NUM_F32    208, 224, 225, 226
    P7_V_MAX3_NUM_F32    81, 99, 100, 101
    P7_V_MAX3_NUM_F32    209, 227, 228, 229
    R4_V_MAX_NUM_F32_E32 82, R_VSRC(102), 103
    R4_V_MAX_NUM_F32_E32 210, R_VSRC(230), 231
    P7_V_MAX3_NUM_F32    72, 72, 73, 74
    P7_V_MAX3_NUM_F32    200, 200, 201, 202
    P7_V_MAX3_NUM_F32    75, 75, 76, 77
    P7_V_MAX3_NUM_F32    203, 203, 204, 205
    P7_V_MAX3_NUM_F32    78, 78, 79, 80
    P7_V_MAX3_NUM_F32    206, 206, 207, 208
    R4_V_MAX_NUM_F32_E32 81, R_VSRC(81), 82
    R4_V_MAX_NUM_F32_E32 209, R_VSRC(209), 210
    P7_DA2 4
    P7_V_MAX3_NUM_F32    72, 72, 75, 78
    P7_DA2 4
    P7_V_MAX3_NUM_F32    200, 200, 203, 206
    P7_DA2 2
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(72), 81
    P7_DA2 2
    R4_V_MAX_NUM_F32_E32 139, R_VSRC(200), 209
    P7_DA2 2
    P7_V_MOV             14, 11
    P7_DA2 2
    P7_V_MOV             142, 139
    P7_DA2 2
    P7_V_PERMLANE16_SWAP 11, 14
    P7_DA2 2
    P7_V_PERMLANE16_SWAP 139, 142
    P7_DA2 2
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14
    P7_DA2 2
    R4_V_MAX_NUM_F32_E32 139, R_VSRC(139), 142
    P7_DA2 2
    R4_V_RCP_F32_E32     14, R_VSRC(11)
    P7_DA2 2
    R4_V_RCP_F32_E32     142, R_VSRC(139)
    R4_V_CMP_GT_U32_E32  0xFF, 11
    dd 0x04800000
    R4_V_MUL_F32_E32     10, 27, 11
    R4_V_MOV_B32_E32     15, R_F1
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 15
    R4_V_MUL_F32_E32     14, 26, 14
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_V_CMP_GT_U32_E32  0xFF, 139
    dd 0x04800000
    R4_V_MUL_F32_E32     138, 27, 139
    R4_V_MOV_B32_E32     143, R_F1
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 138, R_VSRC(138), 143
    R4_V_MUL_F32_E32     142, 26, 142
    P7_DA2 1
    R4_V_CNDMASK_B32_E32 142, R_VSRC(142), 143
    PK_MUL               64, 64, 14, 1
    P7_DA2 2
    PK_MUL               192, 192, 142, 1
    PK_MUL               88, 88, 14, 1
    PK_MUL               216, 216, 142, 1
    PK_MUL               120, 120, 14, 1
    PK_MUL               248, 248, 142, 1
    PK_MUL               96, 96, 14, 1
    PK_MUL               224, 224, 142, 1
    PK_MUL               66, 66, 14, 1
    PK_MUL               194, 194, 142, 1
    PK_MUL               90, 90, 14, 1
    PK_MUL               218, 218, 142, 1
    PK_MUL               122, 122, 14, 1
    PK_MUL               250, 250, 142, 1
    PK_MUL               98, 98, 14, 1
    PK_MUL               226, 226, 142, 1
    PK_MUL               68, 68, 14, 1
    PK_MUL               196, 196, 142, 1
    PK_MUL               92, 92, 14, 1
    PK_MUL               220, 220, 142, 1
    PK_MUL               124, 124, 14, 1
    PK_MUL               252, 252, 142, 1
    PK_MUL               100, 100, 14, 1
    PK_MUL               228, 228, 142, 1
    PK_MUL               70, 70, 14, 1
    PK_MUL               198, 198, 142, 1
    PK_MUL               94, 94, 14, 1
    PK_MUL               222, 222, 142, 1
    PK_MUL               126, 126, 14, 1
    PK_MUL               254, 254, 142, 1
    PK_MUL               102, 102, 14, 1
    PK_MUL               230, 230, 142, 1
    G1250_V_CVT_PK_FP8_F32_LO 64, 64, 65
    G1250_V_CVT_PK_FP8_F32_LO 192, 192, 193
    G1250_V_CVT_PK_FP8_F32_LO 65, 68, 69
    G1250_V_CVT_PK_FP8_F32_LO 193, 196, 197
    G1250_V_CVT_PK_FP8_F32_HI 64, 66, 67
    G1250_V_CVT_PK_FP8_F32_HI 192, 194, 195
    G1250_V_CVT_PK_FP8_F32_HI 65, 70, 71
    G1250_V_CVT_PK_FP8_F32_HI 193, 198, 199
    G1250_V_CVT_PK_FP8_F32_LO 66, 120, 121
    G1250_V_CVT_PK_FP8_F32_LO 194, 248, 249
    G1250_V_CVT_PK_FP8_F32_LO 67, 124, 125
    G1250_V_CVT_PK_FP8_F32_LO 195, 252, 253
    G1250_V_CVT_PK_FP8_F32_LO 68, 88, 89
    G1250_V_CVT_PK_FP8_F32_LO 196, 216, 217
    G1250_V_CVT_PK_FP8_F32_LO 69, 92, 93
    G1250_V_CVT_PK_FP8_F32_LO 197, 220, 221
    G1250_V_CVT_PK_FP8_F32_LO 70, 96, 97
    G1250_V_CVT_PK_FP8_F32_LO 198, 224, 225
    G1250_V_CVT_PK_FP8_F32_LO 71, 100, 101
    G1250_V_CVT_PK_FP8_F32_LO 199, 228, 229
    G1250_V_CVT_PK_FP8_F32_HI 66, 122, 123
    G1250_V_CVT_PK_FP8_F32_HI 194, 250, 251
    G1250_V_CVT_PK_FP8_F32_HI 67, 126, 127
    G1250_V_CVT_PK_FP8_F32_HI 195, 254, 255
    G1250_V_CVT_PK_FP8_F32_HI 68, 90, 91
    G1250_V_CVT_PK_FP8_F32_HI 196, 218, 219
    G1250_V_CVT_PK_FP8_F32_HI 69, 94, 95
    G1250_V_CVT_PK_FP8_F32_HI 197, 222, 223
    G1250_V_CVT_PK_FP8_F32_HI 70, 98, 99
    G1250_V_CVT_PK_FP8_F32_HI 198, 226, 227
    G1250_V_CVT_PK_FP8_F32_HI 71, 102, 103
    G1250_V_CVT_PK_FP8_F32_HI 199, 230, 231
    P7_V_PERMLANE16_SWAP 64, 66
    P7_V_PERMLANE16_SWAP 192, 194
    P7_V_PERMLANE16_SWAP 65, 67
    P7_V_PERMLANE16_SWAP 193, 195
    P7_V_PERMLANE16_SWAP 68, 70
    P7_V_PERMLANE16_SWAP 196, 198
    P7_V_PERMLANE16_SWAP 69, 71
    P7_V_PERMLANE16_SWAP 197, 199
    R4_S_WAIT_DSCNT      AS_W(6, 12)
    P7_DA2 2
    P7_WMMA_FP8_C0       72, 104, 64
    P7_DA2 2
    P7_WMMA_FP8_C0       200, 104, 192
    R4_S_WAIT_DSCNT      AS_W(4, 8)
    P7_WMMA_FP8_C0       80, 232, 64
    P7_WMMA_FP8_C0       208, 232, 192
    R4_S_WAIT_DSCNT      AS_W(2, 4)
    P7_WMMA_FP8_C0       88, 240, 64
    P7_WMMA_FP8_C0       216, 240, 192
    R4_S_WAIT_DSCNT      0
    P7_WMMA_FP8_C0       96, 128, 64
    P7_WMMA_FP8_C0       224, 128, 192
    dd 0x7E000000                                   ; v_nop: WMMA -> dependent VALU guard
    PK_FMA_R0            32, 10, 72, 32
    PK_FMA_R0            34, 10, 74, 34
    PK_FMA_R0            36, 10, 76, 36
    PK_FMA_R0            38, 10, 78, 38
    PK_FMA_R0            160, 138, 200, 160
    PK_FMA_R0            162, 138, 202, 162
    PK_FMA_R0            164, 138, 204, 164
    PK_FMA_R0            166, 138, 206, 166
    PK_FMA_R0            40, 10, 80, 40
    PK_FMA_R0            42, 10, 82, 42
    PK_FMA_R0            44, 10, 84, 44
    PK_FMA_R0            46, 10, 86, 46
    PK_FMA_R0            168, 138, 208, 168
    PK_FMA_R0            170, 138, 210, 170
    PK_FMA_R0            172, 138, 212, 172
    PK_FMA_R0            174, 138, 214, 174
    PK_FMA_R0            48, 10, 88, 48
    PK_FMA_R0            50, 10, 90, 50
    PK_FMA_R0            52, 10, 92, 52
    PK_FMA_R0            54, 10, 94, 54
    PK_FMA_R0            176, 138, 216, 176
    PK_FMA_R0            178, 138, 218, 178
    PK_FMA_R0            180, 138, 220, 180
    PK_FMA_R0            182, 138, 222, 182
    PK_FMA_R0            56, 10, 96, 56
    PK_FMA_R0            58, 10, 98, 58
    PK_FMA_R0            60, 10, 100, 60
    PK_FMA_R0            62, 10, 102, 62
    PK_FMA_R0            184, 138, 224, 184
    PK_FMA_R0            186, 138, 226, 186
    PK_FMA_R0            188, 138, 228, 188
    PK_FMA_R0            190, 138, 230, 190
%else ; P7X_M2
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
%ifdef P7X_RS
    ; P7X_RS (Agent T): same 8 ops, the 4 independent ks*qs first so each S*ks is 4 VALU ops after its producer
    %assign _r 0
    %rep 4
    PK_MUL               ((%2) + _r), 24, ((%2) + _r), 2
    %assign _r _r + 2
    %endrep
    %assign _r 0
    %rep 4
    P7_DA 4
    PK_MUL               ((%1) + _r), ((%1) + _r), ((%2) + _r), 3
    %assign _r _r + 2
    %endrep
%else
    %assign _r 0
    %rep 4
    PK_MUL               ((%2) + _r), 24, ((%2) + _r), 2
    PK_MUL               ((%1) + _r), ((%1) + _r), ((%2) + _r), 3
    %assign _r _r + 2
    %endrep
%endif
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
    P7_DA 1
    R4_V_ADD_NC_U32_E32  10, 47, 10                 ; v10 = q_pos
    R4_V_MOV_B32_E32     11, R_IMM(0)               ; v11 = t_start (full attn)
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .k64_mask_prep
    R4_S_MOV_B32_LIT     30, 2048
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 10
    R4_V_MOV_B32_E32     15, 30
    P7_DA 1
    R4_V_SUB_NC_U32_E32  15, R_VSRC(14), 15
    R4_V_CMP_LT_U32_E32  30, 14
    P7_DA 1
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 15
.k64_mask_prep:
    R4_V_LSHLREV_B32_E32 14, R_IMM(3), 13
    P7_DA 1
    R4_V_ADD_NC_U32_E32  14, 24, 14                 ; v14 = k_pos of S0 row j=0 (t + 8 * lane_half)
    R4_V_MOV_B32_E32     15, 29                     ; -inf
%macro K64_MASK 1
    %assign _j 0
    %rep 8
    P7_DA 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DA 1
    R4_V_CNDMASK_B32_E32 ((%1) + _j), R_VSRC((%1) + _j), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DA 1
    R4_V_CNDMASK_B32_E32 ((%1) + _j), R_VSRC((%1) + _j), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    %assign _j _j + 1
    %endrep
%endmacro
    K64_MASK             64
    P7_DA 1
    R4_V_ADD_NC_U32_E32  14, R_IMM(8), 14
    K64_MASK             88
    P7_DA 1
    R4_V_ADD_NC_U32_E32  14, R_IMM(8), 14
    K64_MASK             120
    P7_DA 1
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
    P7_DA 4
    R4_V_MAX_NUM_F32_E32 81, R_VSRC(81), 82
    P7_DA 2
    P7_V_MAX3_NUM_F32    72, 72, 75, 78
    P7_DA 1
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(72), 81
    P7_DA 1
    P7_V_MOV             14, 11
    P7_DA 1
    P7_V_PERMLANE16_SWAP 11, 14                     ; v14 = other lane half (same q row)
    P7_DA 1
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14
%endmacro
    K64_ROWMAX
    P7_DA 1
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(8), 11          ; v11 = m_new
%ifdef P7X_RS
    ; P7X_RS: m_old - m_new into v14 (dead after ROWMAX); alpha = exp after the 16 S -= m_new, which read the pair
    ; v[10:11] (hi only): v10 is then not a just-written register (it held alpha's exp result -> trans stall on all 16)
    P7_DA 1
    R4_V_SUB_F32_E32     14, R_VSRC(8), 11
%else
    R4_V_SUB_F32_E32     10, R_VSRC(8), 11
    R4_V_EXP_F32_E32     10, R_VSRC(10)             ; v10 = alpha
    R4_V_MOV_B32_E32     8,  R_VSRC(11)             ; m = m_new
%endif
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
%ifdef P7X_RS
    R4_V_EXP_F32_E32     10, R_VSRC(14)             ; v10 = alpha
    R4_V_MOV_B32_E32     8,  R_VSRC(11)             ; m = m_new
%endif
    K64_ALLPAIRS         K64_EXP2
    R4_V_CMP_NE_U32_E32  R_F1, 10                   ; vcc = (alpha bits != 1.0f)
    R4_S_CBRANCH_VCCZ    .k64_resc_done
%ifdef P7X_OT
    %assign _q 0
    %rep 16
    PK_MUL               (32 + _q), 10, (32 + _q), 2   ; O^T: alpha (v10) is per lane = per q row
    %assign _q _q + 2
    %endrep
%else
    ROW_BCAST8           80, 10, 15
    %assign _q 0
    %rep 4
    PK_MUL               (32 + _q), (80 + _q), (32 + _q), 3
    PK_MUL               (40 + _q), (80 + _q), (40 + _q), 3
    PK_MUL               (48 + _q), (80 + _q), (48 + _q), 3
    PK_MUL               (56 + _q), (80 + _q), (56 + _q), 3
    %assign _q _q + 2
    %endrep
%endif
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
    P7_DA 4
    PK_ADD               84, 84, 86
    P7_DA 3
    PK_ADD               72, 72, 76
    P7_DA 2
    PK_ADD               80, 80, 84
    P7_DA 1
    PK_ADD               72, 72, 80
    P7_DA 1
    R4_V_ADD_F32_E32     11, R_VSRC(72), 73
    P7_DA 1
    P7_V_MOV             15, 11
    P7_DA 1
    P7_V_PERMLANE16_SWAP 11, 15
    P7_DA 1
    R4_V_ADD_F32_E32     11, R_VSRC(11), 15
    P7_DA 1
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
%ifdef P7X_RS
    P7_DA 1
    R4_V_RCP_F32_E32     14, R_VSRC(11)             ; P7X_RS: the transcendental first, same ops
%endif
    R4_V_CMP_GT_U32_E32  0xFF, 11                   ; vcc = 0x04800000 >u bits(pv_max)
    dd 0x04800000
    R4_V_MUL_F32_E32     10, 27, 11
    R4_V_MOV_B32_E32     15, R_F1
    P7_DA 1
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 15         ; v10 = p_scale
%ifndef P7X_RS
    R4_V_RCP_F32_E32     14, R_VSRC(11)
%endif
    R4_V_MUL_F32_E32     14, 26, 14
    P7_DA 1
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15         ; v14 = inv_p_scale
%ifndef P7X_OT
    ROW_BCAST8           104, 10, 15
%endif
%macro K64_INVP 1
    PK_MUL               %1, %1, 14, 1
%endmacro
    P7_DA 1
    K64_ALLPAIRS         K64_INVP

    ; quantize -> FP8; S0|S2 and S1|S3 are paired so one permlane16 swap per VGPR pair yields the K=64 A operand:
    ; lanes 0-15 hold keys 0-31, lanes 16-31 keys 32-63 (v64..v71 = key bytes 0-3, 4-7, ..., 28-31 of each half)
%ifdef P7X_RS
    ; P7X_RS: same 16 converts; each hi half 2-6 ops after its lo half (was 1); every source is read before its
    ; register is reused as a destination
    G1250_V_CVT_PK_FP8_F32_LO 64, 64, 65
    G1250_V_CVT_PK_FP8_F32_LO 65, 68, 69
    G1250_V_CVT_PK_FP8_F32_HI 64, 66, 67
    G1250_V_CVT_PK_FP8_F32_HI 65, 70, 71
    G1250_V_CVT_PK_FP8_F32_LO 66, 120, 121
    G1250_V_CVT_PK_FP8_F32_LO 67, 124, 125
    G1250_V_CVT_PK_FP8_F32_LO 68, 88, 89
    G1250_V_CVT_PK_FP8_F32_LO 69, 92, 93
    G1250_V_CVT_PK_FP8_F32_LO 70, 96, 97
    G1250_V_CVT_PK_FP8_F32_LO 71, 100, 101
    G1250_V_CVT_PK_FP8_F32_HI 66, 122, 123
    G1250_V_CVT_PK_FP8_F32_HI 67, 126, 127
    G1250_V_CVT_PK_FP8_F32_HI 68, 90, 91
    G1250_V_CVT_PK_FP8_F32_HI 69, 94, 95
    G1250_V_CVT_PK_FP8_F32_HI 70, 98, 99
    G1250_V_CVT_PK_FP8_F32_HI 71, 102, 103
%else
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
%endif
    P7_V_PERMLANE16_SWAP 64, 66
    P7_V_PERMLANE16_SWAP 65, 67
    P7_DA 4
    P7_V_PERMLANE16_SWAP 68, 70
    P7_DA 4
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
%ifdef P7X_RS
    P7_DA 1
    P7_WMMA_FP8_C0       72, 80, 64                 ; O^T d-tile 0 (A = V^T, B = P)
    P7_WMMA_FP8_C0       96, 88, 64                 ; O^T d-tile 1
    R4_DS_LOAD_B128      80, 6, 3072                ; V^T of d-tile 3 -> v80
    R4_DS_LOAD_B128      84, 6, 3088
    R4_S_WAIT_DSCNT      2
    P7_WMMA_FP8_C0       104, 120, 64               ; P7X_RS: d-tile 2 -> v104 (free under O^T) before the d0/d1 accumulate
    dd 0x7E000000                                   ; v_nop: WMMA -> dependent VALU guard
    P7_DA 4
    PV_ACC_OT            32, 72
    PV_ACC_OT            40, 96
    R4_S_WAIT_DSCNT      0
    P7_WMMA_FP8_C0       72, 80, 64                 ; d-tile 3
    dd 0x7E000000                                   ; v_nop: WMMA -> dependent VALU guard
    PV_ACC_OT            48, 104
    PV_ACC_OT            56, 72
%elifdef P7X_OT
    P7_WMMA_FP8_C0       72, 80, 64                 ; O^T d-tile 0 (A = V^T, B = P)
    P7_WMMA_FP8_C0       96, 88, 64                 ; O^T d-tile 1
    R4_DS_LOAD_B128      80, 6, 3072                ; V^T of d-tile 3 -> v80
    R4_DS_LOAD_B128      84, 6, 3088
    dd 0x7E000000                                   ; v_nop: WMMA -> dependent VALU guard
    PV_ACC_OT            32, 72
    PV_ACC_OT            40, 96
    R4_S_WAIT_DSCNT      0
    P7_WMMA_FP8_C0       72, 120, 64
    P7_WMMA_FP8_C0       96, 80, 64
    dd 0x7E000000                                   ; v_nop: WMMA -> dependent VALU guard
    PV_ACC_OT            48, 72
    PV_ACC_OT            56, 96
%else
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
%endif
%endif ; P7X_M2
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
    R4_V_ADD_NC_U32_E32  6, 102, 29                 ; V operand base (also 1-VALU WMMA WAR gap)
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
    P7_DAP 1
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
    P7_DAP 1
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
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  10, 47, 10                 ; v10 = v_qpos
    R4_V_MOV_B32_E32     11, R_IMM(0)               ; v11 = v_tstart = 0
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .mask_lp_prep
    R4_S_MOV_B32_LIT     30, 2048
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 10
    R4_V_MOV_B32_E32     15, 30
    P7_DAP 1
    R4_V_SUB_NC_U32_E32  15, R_VSRC(14), 15
    R4_V_CMP_LT_U32_E32  30, 14
    P7_DAP 1
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 15

.mask_lp_prep:
    ; S0 (v[64..71]) has k_pos = t_cur + 8*lane_half + 0..7
    R4_V_LSHLREV_B32_E32 14, R_IMM(3), 13
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  14, 24, 14                 ; v14 = k_pos0
    R4_V_MOV_B32_E32     15, 29                     ; -inf
    %assign _j 0
    %rep 8
    ; [E2(i)-b] manual DA hint placement (place_da conflict site: hints differ per expansion; per-site counter)
%ifdef P7X_DAP
%ifndef _DAC3898
%assign _DAC3898 0
%endif
%if _DAC3898 == 0
    P7_DAP 2
%endif
%if _DAC3898 == 1
    P7_DAP 1
%endif
%if _DAC3898 == 2
    P7_DAP 1
%endif
%if _DAC3898 == 3
    P7_DAP 1
%endif
%if _DAC3898 == 4
    P7_DAP 1
%endif
%if _DAC3898 == 5
    P7_DAP 1
%endif
%if _DAC3898 == 6
    P7_DAP 1
%endif
%if _DAC3898 == 7
    P7_DAP 1
%endif
%assign _DAC3898 _DAC3898 + 1
%endif
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DAP 1
    R4_V_CNDMASK_B32_E32 (64 + _j), R_VSRC(64 + _j), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DAP 1
    R4_V_CNDMASK_B32_E32 (64 + _j), R_VSRC(64 + _j), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    %assign _j _j + 1
    %endrep
    ; S1 (v[88..95]) has k_pos = t_cur + 16 + 8*lane_half + 0..7
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  14, R_IMM(8), 14           ; v14 = k_pos0 + 16
    %assign _j 0
    %rep 8
    P7_DAP 1
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    P7_DAP 1
    R4_V_CNDMASK_B32_E32 (88 + _j), R_VSRC(88 + _j), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    P7_DAP 1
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
    P7_DAP 3
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14
    P7_DAP 2
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(15), 10
    P7_DAP 1
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 15

    R4_V_MAX_NUM_F32_E32 14, R_VSRC(88), 89
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(90), 91
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(92), 93
    P7_DAP 2
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(94), 95
    P7_DAP 1
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 15
    P7_DAP 1
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 10
    P7_DAP 1
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14

%ifdef P7F_SWAP
    P7_V_MOV             14, 11
    P7_V_PERMLANE16_SWAP 11, 14
%else
    R4_DS_BPERMUTE_B32   14, 1, 11
    R4_S_WAIT_DSCNT      0
%endif
    P7_DAP 1
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14
    P7_DAP 1
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(8), 11          ; v11 = m_new

    P7_DAP 1
    R4_V_SUB_F32_E32     10, R_VSRC(8), 11
    P7_DAP 1
    R4_V_EXP_F32_E32     10, R_VSRC(10)             ; v10 = alpha
    R4_V_MOV_B32_E32     8,  R_VSRC(11)             ; m = m_new

%ifdef P7X_PK
    %assign _j 0
    %rep 4
    ; [E2(i)-b] manual DA hint placement (place_da conflict site: hints differ per expansion; per-site counter)
%ifdef P7X_DAP
%ifndef _DAC3953
%assign _DAC3953 0
%endif
%if _DAC3953 == 0
    P7_DAP 5
%endif
%assign _DAC3953 _DAC3953 + 1
%endif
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
    P7_DAP 2
    R4_V_ADD_F32_E32     14, R_VSRC(14), 15
    R4_V_ADD_F32_E32     15, R_VSRC(70), 71
    P7_DAP 1
    R4_V_ADD_F32_E32     11, R_VSRC(11), 15
    P7_DAP 1
    R4_V_ADD_F32_E32     14, R_VSRC(14), 11

    R4_V_ADD_F32_E32     15, R_VSRC(88), 89
    R4_V_ADD_F32_E32     11, R_VSRC(90), 91
    P7_DAP 1
    R4_V_ADD_F32_E32     15, R_VSRC(15), 11
    R4_V_ADD_F32_E32     11, R_VSRC(92), 93
    P7_DAP 1
    R4_V_ADD_F32_E32     15, R_VSRC(15), 11
    R4_V_ADD_F32_E32     11, R_VSRC(94), 95
    P7_DAP 1
    R4_V_ADD_F32_E32     15, R_VSRC(15), 11
    P7_DAP 1
    R4_V_ADD_F32_E32     11, R_VSRC(14), 15

%ifdef P7F_SWAP
    P7_V_MOV             15, 11
    P7_V_PERMLANE16_SWAP 11, 15
%else
    R4_DS_BPERMUTE_B32   15, 1, 11
    R4_S_WAIT_DSCNT      0
%endif
    P7_DAP 1
    R4_V_ADD_F32_E32     11, R_VSRC(11), 15
    P7_DAP 1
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
    P7_DAP 3
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14
    P7_DAP 2
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(15), 10
    P7_DAP 1
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 15

    R4_V_MAX_NUM_F32_E32 14, R_VSRC(88), 89
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(90), 91
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(92), 93
    P7_DAP 2
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(94), 95
    P7_DAP 1
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 15
    P7_DAP 1
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 10
    P7_DAP 1
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14

%ifdef P7F_SWAP
    P7_V_MOV             14, 11
    P7_V_PERMLANE16_SWAP 11, 14
%else
    R4_DS_BPERMUTE_B32   14, 1, 11
    R4_S_WAIT_DSCNT      0
%endif
    P7_DAP 1
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14         ; v11 = pv_max

    ; pv_max < 2^-118 (bits <u 0x04800000; pv_max >= 0, incl. 0 and denormals) -> p_scale = inv_p = 1 (Agent T, pvden).
    ; inv_p = 440*rcp(pv_max) overflows f32 for pv_max < 440/FLT_MAX ~ 1.29e-36 -> inf, 0*inf = NaN in Pv -> O NaN.
    ; [E2(i)-b] manual DA hint (literal-carrying instruction)
    P7_DAP 1
    R4_V_CMP_GT_U32_E32  0xFF, 11                   ; vcc = 0x04800000 >u bits(pv_max)
    dd 0x04800000
    R4_V_MUL_F32_E32     10, 27, 11
    R4_V_MOV_B32_E32     15, R_F1
    P7_DAP 1
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 15         ; v10 = p_scale
    R4_V_RCP_F32_E32     14, R_VSRC(11)
    P7_DAP 5
    R4_V_MUL_F32_E32     14, 26, 14
    P7_DAP 1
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
    ; [E2(i)-b] manual DA hint placement (place_da conflict site: hints differ per expansion; per-site counter)
%ifdef P7X_DAP
%ifndef _DAC4205
%assign _DAC4205 0
%endif
%if _DAC4205 == 0
    P7_DAP 1
%endif
%assign _DAC4205 _DAC4205 + 1
%endif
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
    P7_DAP 1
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
%ifdef P7X_LS2
    R4_S_ADD_CO_U32      24, 24, R_IMM(CHK)
%else
    R4_S_MOV_B32         24, 104
%endif
%ifdef P7X_M2_MID
    R4_S_CMP_EQ_U32      39, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk_mid_done
%ifdef P7X_LL
    COOP_LL              sk2, 156, 153, 1, R_IMM(32)
%else
    COOP_ISSUE           sk2, 156, 153, R_IMM(32)
%endif
.sk_mid_done:
%endif
%ifdef P7X_LS2
    R4_S_ADD_CO_U32      102, 102, 70
    R4_S_AND_B32         102, 102, 101              ; 4 x 16384 ring
%elifdef P7X_AS
    R4_S_MOV_B32_LIT     30, KVBUF
    R4_S_ADD_CO_U32      102, 102, 30
    R4_S_MOV_B32_LIT     30, (AS_NB * KVBUF)
    R4_S_CMP_EQ_U32      102, 30
    AS_S_CSELECT_B32     102, R_IMM(0), 102
%else
    R4_S_XOR_B32         102, 102, R_IMM(0)
    R4_S_MOV_B32_LIT     30, KVBUF
    R4_S_XOR_B32         102, 102, 30
%endif
    R4_S_CMP_LT_U32      24, 91
    R4_S_CBRANCH_SCC1    .chunk_lp
%ifdef P7X_AS
    dd 0xBF94FFFF                                   ; s_barrier_wait -1: balances the last step's signal
%endif

    R4_S_CMP_EQ_U32      97, R_IMM(0)
    R4_S_CBRANCH_SCC0    .loop_done
    R4_S_ENDPGM
.loop_done:
    ; ========================================================================
    ; Epilogue: O rows of head A in lanes 0-15, head B in lanes 16-31 -> wave LDS (A at +0, B at +2176)
    ; ========================================================================
%ifdef P7X_M2
    R4_S_MOV_B32_LIT     30, (2 * WAVE_LDS)         ; M2: regions 2w (tile a) and 2w+1 (tile b)
%else
    R4_S_MOV_B32_LIT     30, WAVE_LDS
%endif
    R4_S_MUL_I32         31, 3, 30                  ; s31 = lds_wave_base
%ifdef P7X_OT
    ; s32 = per-token LDS stride (256 B) read by EPI_HEAD (v17 += s32). The non-OT path sets it with its O stores; the OT
    ; path must set it too (Agent T fix, 2026-12-16: without it s32 was never written in P7X_OT builds -> EPI_HEAD used a
    ; stale SGPR left by an earlier wave in that slot -> intermittent wrong / NaN output, d3/d4).
    R4_S_MOV_B32_LIT     32, 256
    ; O^T: VGPR 32 + 8 dt + j, lane l -> q row l & 15 (head (l >> 3) & 1, token l & 7), d = 16 dt + j + 8 (l >> 4)
    ; -> LDS wave_base + head * 2176 + token * 256 + 4 d   (same LDS image as the O path)
    R4_V_LSHRREV_B32_E32 15, R_IMM(3), 12           ; head = lane_row >> 3
    R4_S_MOV_B32_LIT     30, V_WAVE_STRIDE
    P7_DA 1
    R4_V_MUL_LO_U32      15, R_VSRC(15), 30
    R4_V_AND_B32_E32     14, R_IMM(7), 12
    P7_DA 1
    R4_V_LSHLREV_B32_E32 14, R_IMM(8), 14           ; token * 256
    P7_DA 1
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 15
    R4_V_LSHLREV_B32_E32 15, R_IMM(5), 13           ; lane_half * 32 (d + 8)
    P7_DA 1
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 15
    P7_DA 1
    R4_V_ADD_NC_U32_E32  14, 31, 14
    %assign _dt 0
    %rep 4
    %assign _j 0
    %rep 8
    R4_DS_STORE_B32      14, (32 + 8 * _dt + _j), (4 * (16 * _dt + _j))
%ifdef P7X_M2
    R4_DS_STORE_B32      14, (160 + 8 * _dt + _j), (WAVE_LDS + 4 * (16 * _dt + _j))
%endif
    %assign _j _j + 1
    %endrep
    %assign _dt _dt + 1
    %endrep
%else
    R4_S_MOV_B32_LIT     30, V_WAVE_STRIDE
    R4_V_MUL_LO_U32      15, R_VSRC(13), 30         ; lane_half * 2176
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 12           ; lane_row * 4
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 15
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  14, 31, 14
    R4_S_MOV_B32_LIT     32, 256
    %assign _q 0
    %rep 8
    R4_DS_STORE_B32      14, (32 + _q), 0
    R4_DS_STORE_B32      14, (40 + _q), 64
    R4_DS_STORE_B32      14, (48 + _q), 128
    R4_DS_STORE_B32      14, (56 + _q), 192
    %if _q < 7
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  14, 32, 14
    %endif
    %assign _q _q + 1
    %endrep
%endif

    ; m, l: lane n < 16 holds (head n >> 3, token n & 7)
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_l_st
    R4_V_LSHRREV_B32_E32 15, R_IMM(3), 0
    R4_S_MOV_B32_LIT     30, V_WAVE_STRIDE
    P7_DA 1
    P7_DAP 1
    R4_V_MUL_LO_U32      15, R_VSRC(15), 30
    R4_V_AND_B32_E32     14, R_IMM(7), 0
    P7_DA 1
    P7_DAP 1
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 14
    P7_DA 1
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  15, R_VSRC(15), 14
    P7_DA 1
    P7_DAP 1
    R4_V_ADD_NC_U32_E32  15, 31, 15
    R4_DS_STORE_B32      15, 9, 2048                ; l at +2048
    R4_DS_STORE_B32      15, 8, 2080                ; m at +2080
%ifdef P7X_M2
    R4_DS_STORE_B32      15, 137, (WAVE_LDS + 2048)
    R4_DS_STORE_B32      15, 136, (WAVE_LDS + 2080)
%endif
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
    EPI_HEAD             0, 0
    EPI_HEAD             1, 1
%ifdef P7X_M2
    ; M-tile b: heads qh+2, qh+3 from LDS region 2w+1
    R4_S_MOV_B32_LIT     30, WAVE_LDS
    R4_S_ADD_CO_U32      31, 31, 30
    R4_S_ADD_CO_U32      22, 22, R_IMM(2)
    EPI_HEAD             0, 2
    EPI_HEAD             1, 3
%endif
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
%ifdef P7X_OOL
%ifndef P7X_BAL
%error P7X_OOL needs P7X_BAL
%endif
; ---- out-of-line cold paths (P7X_OOL) ----
%ifdef P7X_AS
    AS_ISSUE_OOL         nxt
%else
    BAL_ISSUE_OOL        nxt
%endif
    M2_MASK_BLOCK
    R4_S_BRANCH          .m2_no_mask
.m2_resc_a_do:
    M2_RESC_A
    R4_S_BRANCH          .m2_resc_a
.m2_resc_b_do:
    M2_RESC_B
    R4_S_BRANCH          .m2_resc_b
%endif

