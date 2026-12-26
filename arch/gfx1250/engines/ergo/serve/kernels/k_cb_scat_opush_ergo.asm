; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; ergo/serve/kernels/k_cb_scat_opush_ergo.asm
; Expert scatter + addition of the shared expert's normed output, pushed to the owners of the all-reduce (large steps):
;
;   part[m] = bf16( sum_k w[m, k] * RMSNorm(y[s_k]) * exp_norm[e_k]                 routes k on this GPU (slot s_k >= 0)
;                   + RMSNorm(x_sh[m - r0]) * sh_norm )                            rows r0 .. r0 + n - 1 (token-parallel
;                                                                                   shared expert: this GPU's rows)
;
; Replaces k_cb_ergo_moe_norm_scatter_y16_ergo + k_cb_ergo_norm_add_bf16_rows and the first hop of the all-reduce: quarter
; q of part[m] goes straight to the reduce-scatter inbox of GPU q, for k_cb_ar2p_tail_tp4_ergo right behind it. (The
; separate kernels round the routed sum to BF16 before the shared rows are added; here the sum is rounded once.)
;
; One workgroup of 8 waves a row; wave k has columns 1024 k .. + 1023, lane l of it 256 j + 8 l .. + 7 (j = 0..3), so a
; store instruction writes 512 contiguous bytes and a wave writes to one GPU. The shared row is one more route with
; weight 1. All tile rows and norm vectors of a pass (up to NRT routes) are loaded at once; the norms' sums of squares
; meet in LDS. A row with more than NRT routes takes another pass.
; It waits for nothing on another GPU.
;
; Kernarg (112 B; -DPROF: +0x70 u64 stamps):
; +0x00 u64 rs_inbox[0..3]  (the own one + 8 MiB: OWN_OFF of k_cb_ar2p_tail_tp4_ergo)
; +0x20 u64 tile_y bf16[tiles * BM, 8192], tok_tile_slot i32[M, 8], topk_weights f32[M, 8], exp_norm f32[64, 8192]
; +0x40 u64 tile_local_e i32[tiles], x_sh bf16[n, 8192], sh_norm f32[8192]
; +0x58 u32 rank, M
; +0x60 u32 rs_slot_off, tile_shift (log2 BM), r0, n (0: no shared rows)
; Launch: block_x = 256, grid_x = M * 256, lds 128
; ============================================================================
bits 64
%include "gfx1250_ext.inc"

%define WAIT_VA_VDST    G1250_S_WAIT_ALU 0x0f9f
%define SYS_NT          (M_SCOPE_SYS | M_TH(3))
%define NRT             4                           ; routes a pass
%define SH_ROUTE        0x7FFFFFFF                  ; "slot" of the shared row

%macro VOP3P2 4 ; op, vdst, src0, src1
    dd (0xCC004000 | ((%1) << 16) | ((%2) & 0xFF))
    dd (0x1A000000 | (((%4) & 0x1FF) << 9) | ((%3) & 0x1FF))
%endmacro
%macro PK_SAN_BF16 2 ; vdst, vsrc: x + 0.0
    VOP3P2 0x23, (%1), R_VSRC(%2), R_IMM(0)
%endmacro
%macro PK_MUL_F32 3 ; v[d:d+1] = v[a:a+1] * v[b:b+1]
    VOP3P2 0x28, (%1), R_VSRC(%2), R_VSRC(%3)
%endmacro
%macro PK_FMA_F32 4 ; v[d:d+1] = a * b + c
    dd (0xCC1F4000 | ((%1) & 0xFF))
    dd (0x18000000 | ((R_VSRC(%4) & 0x1FF) << 18) | ((R_VSRC(%3) & 0x1FF) << 9) | (R_VSRC(%2) & 0x1FF))
%endmacro
%macro X16 2 ; vdst = v%2 of the same lane in the other 16-lane half (v_permlanex16_b32, identity selectors)
    dd (0xD65C0000 | ((%1) & 0xFF))
    dd (R_VSRC(%2) | (S_XLO << 9) | (S_XHI << 18))
%endmacro
%macro S_MOVRELD 2 ; s[%1 + m0] = s%2
    dd (0xBE804200 | ((%1) << 16) | (%2))
%endmacro
%macro SADD64 3 ; dst (even), src (even), u32 sgpr
    R4_S_ADD_CO_U32      (%1), (%2), (%3)
    R4_S_ADD_CO_CI_U32   ((%1) + 1), ((%2) + 1), R_IMM(0)
%endmacro
%macro IF_ROUTE 2 ; i, label: skip to label unless this pass has a route i
    R4_S_CMP_LT_U32      R_IMM(%1), 9
    R4_S_CBRANCH_SCC0    %2
%endmacro
%macro STAMP 1 ; -DPROF: shader cycle counter -> s[93 + n], stored at the end to [tgid * 8 + wave][16]
%ifdef PROF
    dd (0xBE800600 | (70 << 16))                    ; s_get_shader_cycles_u64 s[70:71]
    R4_S_MOV_B32         (93 + (%1)), 70
%endif
%endmacro
%ifdef PROF
%define AR_KARG 128
%else
%define AR_KARG 112
%endif

; ---- registers ---------------------------------------------------------------
; s[0:1] kernarg, s2 row m, s3 wave k, s[4:5] byte offset of the wave's columns in a BF16 / F32 row
; s8 routes left, s9 routes of this pass, s[16:23] inboxes, s[24:32] slots, s[36:39] rs_slot, tile_shift, r0, n
; s40 m - r0, s41 SH_ROUTE, s[42:45] scratch, s[48:63] pointers, rank, M; s[72:75] experts, s[80:88] weights
%define S_XLO   10
%define S_XHI   15
%define S_HI    12
; v0 tid, v1 = 16 lane (BF16), v2 = 32 lane (F32), v3 = 16 (lane & 7): LDS record
%define VT      4                                   ; v[4:11] scratch
%define VF      12                                  ; v[12:15] sums of squares, then factors
%define VY(i)   (16 + 16 * (i))                     ; tile row of route i (16)
%define VE(i)   (80 + 32 * (i))                     ; norm vector of route i (32)
%define VAC     208                                 ; the row's sum (32)

; sums over groups of lanes of v[VF .. VF + NRT - 1]: %1 = steps (3: xor 1, 2, 4; 5: the whole wave)
%macro RED_F 1
    %assign _c 0
    %rep %1
    %assign _k 0
    %rep NRT
    %if _c < 4
    %assign _dpp (_c == 0) * 0x00B1 + (_c == 1) * 0x004E + (_c == 2) * 0x0164 + (_c == 3) * 0x0168
    R4_V_ADD_F32_DPP     (VF + _k), (VF + _k), (VF + _k), _dpp
    %else
    X16                  (VT + _k), (VF + _k)
    %endif
    %assign _k _k + 1
    %endrep
    %assign _c _c + 1
    %endrep
    %if %1 == 5
    %assign _k 0
    %rep NRT
    R4_V_ADD_F32_E32     (VF + _k), R_VSRC(VF + _k), (VT + _k)
    %assign _k _k + 1
    %endrep
    %endif
%endmacro

; ---- code --------------------------------------------------------------------
; 240 VGPRs: 2 rows a CU
G1250_KERNEL_DESC_FULL 128, 0, AR_KARG, 0xe00f000e, 0x00000084, 0x000003F0, 0x0408, 0x0000

    R4_S_MOV_B32         2, S_TTMP9
    STAMP 0
    G1250_S_BFE_U32      3, S_TTMP(8), S_LIT32, 0x00050019  ; wave of the workgroup
    R4_S_LOAD_B256       16, 0, 0x00                ; rs_inbox[0..3]
    R4_S_LOAD_B256       48, 0, 0x20                ; tile_y, tok_tile_slot, topk_weights, exp_norm
    R4_S_LOAD_B256       56, 0, 0x40                ; tile_local_e, x_sh, sh_norm, rank, M
    R4_S_LOAD_B128       36, 0, 0x60                ; rs_slot, tile_shift, r0, n
    R4_V_AND_B32_E32     1, R_IMM(31), 0
    R4_V_AND_B32_E32     3, R_IMM(7), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 1             ; 32 lane
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 1             ; 16 lane
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 3
    %assign _i 0
    %rep 32
    R4_V_MOV_B32_E32     (VAC + _i), R_IMM(0)
    %assign _i _i + 1
    %endrep
    R4_S_MOV_B32_LIT     S_HI,   0xFFFF0000
    R4_S_MOV_B32_LIT     S_XLO,  0x76543210
    R4_S_MOV_B32_LIT     S_XHI,  0xFEDCBA98
    R4_S_LSHL_B32        4, 3, R_IMM(11)            ; 2 KiB k
    R4_S_LSHL_B32        5, 3, R_IMM(12)            ; 4 KiB k
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_LT_U32      2, 63
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:
    R4_S_LSHL_B32        40, 2, R_IMM(5)
    SADD64               50, 50, 40
    SADD64               52, 52, 40
    R4_S_LOAD_B256       24, 50, 0                  ; tok_tile_slot[m, 0..7]
    R4_S_LOAD_B256       80, 52, 0                  ; topk_weights[m, 0..7]
    R4_S_WAIT_KMCNT      0
    ; the routes on this GPU (slot >= 0) to the front of the lists; s8 = their number
    R4_S_MOV_B32         8, R_IMM(0)
    %assign _p 0
    %rep 8
    G1250_S_CMP_GE_I32   (24 + _p), R_IMM(0)
    R4_S_CBRANCH_SCC0    .no_c_%[_p]
    R4_S_MOV_B32         125, 8                     ; m0
    S_MOVRELD            24, (24 + _p)
    S_MOVRELD            80, (80 + _p)
    R4_S_ADD_CO_U32      8, 8, R_IMM(1)
.no_c_%[_p]:
    %assign _p _p + 1
    %endrep
    R4_S_MOV_B32_LIT     41, SH_ROUTE
    R4_S_SUB_CO_U32      40, 2, 38                  ; m - r0 (wraps below r0)
    R4_S_CMP_LT_U32      40, 39
    R4_S_CBRANCH_SCC0    .no_sh
    R4_S_MOV_B32         125, 8
    R4_S_MOV_B32_LIT     42, 0x3F800000
    S_MOVRELD            24, 41
    S_MOVRELD            80, 42
    R4_S_ADD_CO_U32      8, 8, R_IMM(1)
.no_sh:
    STAMP 1
    R4_S_CMP_EQ_U32      8, R_IMM(0)
    R4_S_CBRANCH_SCC1    .put                       ; none: the partial is 0
.pass:
    R4_S_MOV_B32         9, 8
    R4_S_CMP_LT_U32      9, R_IMM(NRT)
    R4_S_CBRANCH_SCC1    .n_ok
    R4_S_MOV_B32         9, R_IMM(NRT)
.n_ok:
    %assign _p 0
    %rep NRT
    IF_ROUTE             _p, .no_e_%[_p]
    R4_S_CMP_EQ_U32      (24 + _p), 41
    R4_S_CBRANCH_SCC1    .no_e_%[_p]
    R4_S_LSHR_B32        42, (24 + _p), 37          ; tile = slot >> tile_shift
    R4_S_LSHL_B32        42, 42, R_IMM(2)
    SADD64               44, 56, 42
    R4_S_LOAD_B32        (72 + _p), 44, 0
.no_e_%[_p]:
    %assign _p _p + 1
    %endrep
    WAIT_VA_VDST                                    ; v1..v3; a second pass: VY / VE still read by the first one's sums
    %assign _p 0
    %rep NRT
    IF_ROUTE             _p, .no_y_%[_p]
    R4_S_CMP_EQ_U32      (24 + _p), 41
    R4_S_CBRANCH_SCC1    .sh_y_%[_p]
    R4_S_LSHL_B32        42, (24 + _p), R_IMM(14)   ; slot * 16 KiB
    R4_S_LSHR_B32        43, (24 + _p), R_IMM(18)
    R4_S_ADD_CO_U32      44, 48, 42
    R4_S_ADD_CO_CI_U32   45, 49, 43
    R4_S_BRANCH          .go_y_%[_p]
.sh_y_%[_p]:
    R4_S_LSHL_B32        42, 40, R_IMM(14)          ; (m - r0) * 16 KiB
    SADD64               44, 58, 42
.go_y_%[_p]:
    SADD64               44, 44, 4
    %assign _j 0
    %rep 4
    R4_GLOBAL_LOAD_B128  (VY(_p) + 4 * _j), 1, 44, (512 * _j)
    %assign _j _j + 1
    %endrep
.no_y_%[_p]:
    %assign _p _p + 1
    %endrep
    R4_S_WAIT_KMCNT      0
    %assign _p 0
    %rep NRT
    IF_ROUTE             _p, .no_n_%[_p]
    R4_S_CMP_EQ_U32      (24 + _p), 41
    R4_S_CBRANCH_SCC1    .sh_n_%[_p]
    R4_S_AND_B32         42, (72 + _p), R_IMM(63)
    R4_S_LSHL_B32        42, 42, R_IMM(15)          ; expert * 32 KiB
    SADD64               44, 54, 42
    R4_S_BRANCH          .go_n_%[_p]
.sh_n_%[_p]:
    R4_S_MOV_B32         44, 60
    R4_S_MOV_B32         45, 61
.go_n_%[_p]:
    SADD64               44, 44, 5
    %assign _j 0
    %rep 4
    R4_GLOBAL_LOAD_B128  (VE(_p) + 8 * _j),     2, 44, (1024 * _j)
    R4_GLOBAL_LOAD_B128  (VE(_p) + 8 * _j + 4), 2, 44, (1024 * _j + 16)
    %assign _j _j + 1
    %endrep
.no_n_%[_p]:
    %assign _p _p + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    STAMP 2
    ; the routes' sums of squares: my columns, my wave, the row
    %assign _p 0
    %rep NRT
    R4_V_MOV_B32_E32     (VF + _p), R_IMM(0)
    IF_ROUTE             _p, .no_q_%[_p]
    %assign _i 0
    %rep 16
    %assign _t VT + 2 * (_i & 1)
    R4_V_LSHLREV_B32_E32 _t, R_IMM(16), (VY(_p) + _i)
    R4_V_AND_B32_E32     (_t + 1), S_HI, (VY(_p) + _i)
    %if _i < 2
    PK_MUL_F32           (VT + 4 + 2 * _i), _t, _t
    %else
    PK_FMA_F32           (VT + 4 + 2 * (_i & 1)), _t, _t, (VT + 4 + 2 * (_i & 1))
    %endif
    %assign _i _i + 1
    %endrep
    R4_V_ADD_F32_E32     (VT + 4), R_VSRC(VT + 4), (VT + 5)
    R4_V_ADD_F32_E32     (VT + 6), R_VSRC(VT + 6), (VT + 7)
    R4_V_ADD_F32_E32     (VF + _p), R_VSRC(VT + 4), (VT + 6)
.no_q_%[_p]:
    %assign _p _p + 1
    %endrep
    RED_F                5
    R4_V_LSHRREV_B32_E32 (VT + 4), R_IMM(1), 0      ; lane 0: tid / 2 = 16 k
    WAIT_VA_VDST
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_DS_STORE_B128     (VT + 4), VF, 0
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    WAIT_VA_VDST
    R4_DS_LOAD_B128      VF, 3, 0                   ; lane l: the record of wave l & 7
    R4_S_WAIT_DSCNT      0
    RED_F                3
    %assign _p 0
    %rep NRT
    R4_V_MUL_F32_LIT     (VF + _p), 0x39000000, (VF + _p)       ; / 8192
    %assign _p _p + 1
    %endrep
    %assign _p 0
    %rep NRT
    R4_V_ADD_F32_LIT     (VF + _p), 0x2B8CBCCC, (VF + _p)       ; + 1e-12
    %assign _p _p + 1
    %endrep
    %assign _p 0
    %rep NRT
    R4_V_RSQ_F32_E32     (VF + _p), R_VSRC(VF + _p)
    %assign _p _p + 1
    %endrep
    STAMP 3
    %assign _p 0
    %rep NRT
    IF_ROUTE             _p, .no_a_%[_p]
    R4_V_MUL_F32_E32     (VT + 4), (80 + _p), (VF + _p)         ; * topk weight
    R4_V_MOV_B32_E32     (VT + 5), R_VSRC(VT + 4)
    %assign _i 0                                    ; sum += (y * norm vector) * factor
    %rep 16
    %assign _t VT + 2 * (_i & 1)
    R4_V_LSHLREV_B32_E32 _t, R_IMM(16), (VY(_p) + _i)
    R4_V_AND_B32_E32     (_t + 1), S_HI, (VY(_p) + _i)
    PK_MUL_F32           _t, _t, (VE(_p) + 2 * _i)
    PK_FMA_F32           (VAC + 2 * _i), _t, (VT + 4), (VAC + 2 * _i)
    %assign _i _i + 1
    %endrep
.no_a_%[_p]:
    %assign _p _p + 1
    %endrep
    R4_S_SUB_CO_U32      8, 8, 9
    R4_S_CMP_EQ_U32      8, R_IMM(0)
    R4_S_CBRANCH_SCC1    .put
    R4_S_BARRIER                                    ; every wave has read this pass's records
    %assign _p 0
    %rep (9 - NRT)                                  ; the next routes to the front
    R4_S_MOV_B32         (24 + _p), (24 + NRT + _p)
    R4_S_MOV_B32         (80 + _p), (80 + NRT + _p)
    %assign _p _p + 1
    %endrep
    R4_S_BRANCH          .pass
.put:
    ; round, -0.0 -> +0.0, push the wave's 1,024 columns to GPU k / 2
    %assign _i 0
    %rep 16
    G1250_V_CVT_PK_BF16_F32 (VY(0) + _i), R_VSRC(VAC + 2 * _i), R_VSRC(VAC + 2 * _i + 1)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 16
    PK_SAN_BF16          (VY(0) + _i), (VY(0) + _i)
    %assign _i _i + 1
    %endrep
    R4_S_LSHL_B32        42, 62, R_IMM(24)
    R4_S_ADD_CO_U32      42, 42, 36
    R4_S_LSHL_B32        43, 2, R_IMM(12)
    R4_S_ADD_CO_U32      42, 42, 43                 ; rs_slot + (rank << 24) + m * 4 KiB
    R4_S_AND_B32         43, 3, R_IMM(1)
    R4_S_LSHL_B32        43, 43, R_IMM(11)
    R4_S_ADD_CO_U32      42, 42, 43                 ; + the half of the quarter
    R4_S_AND_B32         125, 3, R_IMM(6)           ; m0 = 2 * (k / 2)
    dd (0xBE804100 | (44 << 16) | 16)               ; s_movrels_b64 s[44:45], s[16:17]
    SADD64               44, 44, 42
    WAIT_VA_VDST
    %assign _j 0
    %rep 4
    G1250_GLOBAL_STORE_B128 1, (VY(0) + 4 * _j), 44, (512 * _j), SYS_NT
    %assign _j _j + 1
    %endrep
    STAMP 4
%ifdef PROF
    R4_S_WAIT_STORECNT   0
    STAMP 5
    R4_S_LOAD_B64        104, 0, 0x70
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        42, 2, R_IMM(3)
    R4_S_ADD_CO_U32      42, 42, 3
    R4_S_LSHL_B32        42, 42, R_IMM(6)
    SADD64               104, 104, 42
    %assign _i 0
    %rep 8
    R4_V_MOV_B32_E32     (VE(0) + _i), (93 + _i)
    %assign _i _i + 1
    %endrep
    R4_V_MOV_B32_E32     VT, R_IMM(0)
    WAIT_VA_VDST
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_STORE_B128 VT, VE(0), 104, 0
    G1250_GLOBAL_STORE_B128 VT, (VE(0) + 4), 104, 16
    R4_S_WAIT_STORECNT   0
%endif
    R4_S_ENDPGM

    times 256 dd 0xBF800000
