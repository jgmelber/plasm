; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; One-hop 4-GPU all-reduce + sub-layer tail whose partials the PRODUCER pushes (small steps, dim 8192).
; Same job as k_cb_ar_tail_tp4_ergo:
;
;   br       = addend[m] (optional: normed shared-expert rows) + the BF16 partials of ranks 0..3
;                                                        (F32, in this order: the same bits on every GPU)
;   res[m]   = rc * res[m] + inv * pb * br               (in place; pb = post_w * bc, inv = 1 / rms(br))
;   out[m]   = bf16_rne(res[m] / rms(res[m]) * next_w)
;
; Builds: default    the producer (a k_cb_dense_*_push GEMM) stores its BF16 output into the inbox of all four GPUs; this kernel
;                    is dispatched behind it WITHOUT a barrier and takes the partials as they land
;         -DSCAT     k_cb_scat_ar1p_tail_tp4_ergo: the producer (k_cb_ergo_moe_norm_scatter_y16_ergo) is fused in, 2 M scatter
;                    workgroups (2 m + p: columns 4096 p .. + 4095 of row m) before the M tails. A scatter waits for nothing, and
;                    tails alone never fill the CUs (M < 192), so their polling cannot keep a scatter from running
;         -DAR_NORM  k_cb_ar1p_norm_tp4_ergo: res[m] = br / rms(br) * post_w in F32 only (the shared expert, small steps)
;
; One workgroup of 32 waves a row, wave j owns columns 256 j .. + 255. Sums over the row go through LDS records that every wave
; reduces, so all waves of all GPUs get the same bits. Both norms come from one exchange, with rr = rc * res and q = pb * br:
;   S0 = sum br^2, S1 = sum rr^2, S2 = sum rr * q, S3 = sum q^2,
;   inv = rsqrt(S0 / 8192 + 1e-12),  |res|^2 = S1 + 2 inv S2 + inv^2 S3,  inv2 = rsqrt(|res|^2 / 8192 + 1e-12).
; Inbox: [slot << 26][rank << 24][row], rows of 16 KiB (M <= 1024), 0x8000 = not arrived; restored as soon as a partial is taken.
; Slot reuse: a producer starts after the tail before it (barrier bit), and a tail ends only when all four partials have arrived.
; So when a producer of collective n + 3 runs anywhere, every GPU has finished its tail n, the only reader of that slot.
;
; Kernarg (160 B; SCAT 224 B; -DPROF: +0xA0 u64 stamps):
; +0x00 u64 inbox[0..3]
; +0x48 u64 res_io    f32[M, 8192]
; +0x50 u32 rank, M, slot_off, -
; +0x60 u64 lamp_err (lamp_err.inc; ids 12 / SCAT 13 / AR_NORM 14, the low 16 bits hold the row)
; +0x68 u32 -, spin limit (0 = 0x04000000)
; +0x70 u64 post_w, bc, rc, next_w  f32[8192]
; +0x90 u64 out_bf16  bf16[M, 8192]
; +0x98 u64 addend    f32[M, 8192] or NULL
; SCAT: +0xB0 u64 tile_y bf16[tiles * BM, 8192], tok_tile_slot i32[M, 8], topk_weights f32[M, 8], exp_norm f32[64, 8192]
;       +0xD0 u64 tile_local_e i32[tiles]   +0xD8 u32 tile_shift (log2 BM), -
; Launch: block_x = 1024, grid_x = M * 1024, lds 512. SCAT: grid_x = 3 * M * 1024, lds 200000 (one workgroup a CU: a tail's loads
; queue behind the remote stores of a scatter beside it), except for 86..102 rows: 1024 (tails beside tails).
; ============================================================================
bits 64
%include "gfx1250_ext.inc"
%include "../../muse_spark/serving/kernels/lamp_err.inc"

%ifdef SCAT
%define AR_ERR_ID 13
%define AR_KARG 224
%define AR_LDS 1024
%define INST_PREF 0x300
%else
%ifdef AR_NORM
%define AR_ERR_ID 14
%else
%define AR_ERR_ID 12
%endif
%define AR_KARG 176
%define AR_LDS 512
%define INST_PREF 0x180
%endif

; 64 VGPRs: a CU has 64 wave slots and 4,096 VGPRs per lane, so two of these workgroups run on it at once (measured), or
; one tail beside a GEMM workgroup of up to 512 VGPRs a wave
%define N_VGPR_BLK 3
%define WAIT_VA_VDST    G1250_S_WAIT_ALU 0x0f9f
%define WAIT_VM_VSRC    G1250_S_WAIT_ALU 0xff83
%define LAMP_MEM_MOD    0x003C0000

%macro LD128S 4 ; vdst, vaddr, saddr, offset (scope SYS)
    G1250_S_WAIT_ALU 0x5f9f   ; gfx1250 hazard: va_vdst(5)
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro
%macro ST128S 4 ; vaddr, vdata, saddr, offset (scope SYS)
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro
%macro VOP3P2 4 ; op, vdst, src0, src1
    dd (0xCC004000 | ((%1) << 16) | ((%2) & 0xFF))
    dd (0x1A000000 | (((%4) & 0x1FF) << 9) | ((%3) & 0x1FF))
%endmacro
%macro PK_MIN_I16 3 ; vdst, va, vb
    VOP3P2 0x08, (%1), R_VSRC(%2), R_VSRC(%3)
%endmacro
%macro PK_SAN_BF16 2 ; vdst, vsrc: x + 0.0
    VOP3P2 0x23, (%1), R_VSRC(%2), R_IMM(0)
%endmacro
%macro PK_MUL_F32 3 ; v[d:d+1] = v[a:a+1] * v[b:b+1]
    VOP3P2 0x28, (%1), R_VSRC(%2), R_VSRC(%3)
%endmacro
%macro PK_ADD_F32 3
    VOP3P2 0x29, (%1), R_VSRC(%2), R_VSRC(%3)
%endmacro
%macro PK_FMA_F32 4 ; v[d:d+1] = a * b + c
    dd (0xCC1F4000 | ((%1) & 0xFF))
    dd (0x18000000 | ((R_VSRC(%4) & 0x1FF) << 18) | ((R_VSRC(%3) & 0x1FF) << 9) | (R_VSRC(%2) & 0x1FF))
%endmacro
%macro ADDH 4 ; vdst = vacc + f32(bf16 half %3 of v%2)
    dd (0xCC3D0000 | ((%3) << 11) | ((%1) & 0xFF))
    dd (0x08000000 | ((R_VSRC(%4) & 0x1FF) << 18) | (242 << 9) | (R_VSRC(%2) & 0x1FF))
%endmacro
%macro X16 2 ; vdst = v%2 of the same lane in the other 16-lane half (v_permlanex16_b32, identity selectors)
    dd (0xD65C0000 | ((%1) & 0xFF))
    dd (R_VSRC(%2) | (S_XLO << 9) | (S_XHI << 18))
%endmacro
%macro SADD64 3 ; dst (even), src (even), u32 sgpr
    R4_S_ADD_CO_U32      (%1), (%2), (%3)
    R4_S_ADD_CO_CI_U32   ((%1) + 1), ((%2) + 1), R_IMM(0)
%endmacro
%macro IF_SELF 2 ; r, label: skip to label unless r is me
    R4_S_CMP_EQ_U32      36, R_IMM(%1)
    R4_S_CBRANCH_SCC0    %2
%endmacro
%macro IF_PEER 2 ; r, label: skip to label if r is me
    R4_S_CMP_EQ_U32      36, R_IMM(%1)
    R4_S_CBRANCH_SCC1    %2
%endmacro
%macro STAMP 1 ; -DPROF: shader cycle counter -> s[92 + n], stored at the end to kernarg +0xA0 [tgid * 32 + wave][16]
%ifdef PROF
    dd (0xBE800600 | (70 << 16))                    ; s_get_shader_cycles_u64 s[70:71]
    R4_S_MOV_B32         (92 + (%1)), 70
%endif
%endmacro

; ---- registers ---------------------------------------------------------------
; s[0:1] kernarg, s2 row m, s3 wave j, s5 addend given, s10 / s15 permlanex16 selectors, s11 0x80000000, s12 0xFFFF0000
; s[16+2r] inbox of GPU r, s[24+2r] the row's partial of rank r in my inbox, s[34:35] res row, s36 rank, s37 M
; s38 slot, s41 spin limit, s[42:43] my inbox + slot, s[44+r] lanes whose partial of rank r is missing
; s57 spin counter, s58..s61 scratch, s[64:65] lamp_err, s68 / s69 (lamp_err), s[72:79] post_w, bc, rc, next_w
; s[80:81] out row, s[82:83] addend row
; SCAT, scatter workgroups: s[4:6] tile_local_e, tile_shift; s[24:31] slots, s[48:55] tile_y, slots, weights,
; exp_norm; s[72:79] experts, s[84:91] weights
%define S_XLO   10
%define S_XHI   15
%define S_SIGN  11
%define S_HI    12
; v0 tid, v1 = 16 tid (BF16 columns), v2 = 32 tid (F32 columns), v3 = 16 lane
%define VT      4           ; v[4:11] scratch; v[8:11] = 0x8000 sentinels while polling
%define VS      (VT + 4)
%define VV      12          ; v[12:27] first post_w' factor bc (8) and next_w (8), then the partials of ranks 0..3 (4 each),
                            ; then inv (2), inv2 (2)
%define VR      28          ; residual -> rr = rc * res -> new residual (8)
%define VPB     36          ; post_w -> pb = post_w * bc -> q = pb * br (8)
%define VNW     44          ; rc, then next_w (8)
%define VB      52          ; addend (or 0) -> br (8) -> normed output
%define VSM     60          ; v[60:63] S0..S3
%define VI      VV

%macro LD_COL8 2 ; vdst, saddr: 8 floats at v2
    R4_GLOBAL_LOAD_B128  (%1),       2, (%2), 0
    R4_GLOBAL_LOAD_B128  ((%1) + 4), 2, (%2), 16
%endmacro
; sum over the wave's 32 lanes, in every lane, of each of v[%1 .. %1 + %2 - 1]. Scratch v[%3 .. %3 + %2 - 1]
%macro RED 3
    %assign _k 0
    %rep %2
    R4_V_ADD_F32_DPP     ((%1) + _k), ((%1) + _k), ((%1) + _k), 0x00B1    ; xor 1
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep %2
    R4_V_ADD_F32_DPP     ((%1) + _k), ((%1) + _k), ((%1) + _k), 0x004E    ; xor 2
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep %2
    R4_V_ADD_F32_DPP     ((%1) + _k), ((%1) + _k), ((%1) + _k), 0x0164    ; xor 4
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep %2
    R4_V_ADD_F32_DPP     ((%1) + _k), ((%1) + _k), ((%1) + _k), 0x0168    ; xor 8
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep %2
    X16                  ((%3) + _k), ((%1) + _k)
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep %2
    R4_V_ADD_F32_E32     ((%1) + _k), R_VSRC((%1) + _k), ((%3) + _k)
    %assign _k _k + 1
    %endrep
%endmacro

; ---- code --------------------------------------------------------------------
G1250_KERNEL_DESC_FULL AR_LDS, 0, AR_KARG, (0xe00f0000 | N_VGPR_BLK), 0x00000084, INST_PREF, 0x0408, 0x0000

    R4_S_MOV_B32         2, S_TTMP9
    STAMP 0
    G1250_S_BFE_U32      3, S_TTMP(8), S_LIT32, 0x00050019  ; wave of the workgroup
    R4_S_LOAD_B256       16, 0, 0x00                ; inbox[0..3]
    R4_S_LOAD_B64        34, 0, 0x48                ; res_io
    R4_S_LOAD_B128       36, 0, 0x50                ; rank, M, slot, -
    LAMP_ERR_LOAD_PTR    0x60
    R4_S_LOAD_B64        40, 0, 0x68                ; -, spin
    R4_S_LOAD_B128       80, 0, 0x90                ; out_bf16, addend
%ifdef SCAT
    R4_S_LOAD_B256       48, 0, 0xB0                ; tile_y, tok_tile_slot, topk_weights, exp_norm
    R4_S_LOAD_B128       4, 0, 0xD0                 ; tile_local_e, tile_shift, -
%endif
    R4_S_LOAD_B256       72, 0, 0x70                ; post_w, bc, rc, next_w
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; 16 tid
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 0             ; 32 tid
    R4_V_AND_B32_E32     3, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 3             ; 16 lane
    R4_S_MOV_B32_LIT     S_SIGN, 0x80000000
    R4_S_MOV_B32_LIT     S_HI,   0xFFFF0000
    R4_S_MOV_B32_LIT     S_XLO,  0x76543210
    R4_S_MOV_B32_LIT     S_XHI,  0xFEDCBA98
    R4_S_WAIT_KMCNT      0
    STAMP 1
%ifdef PROF
    R4_S_MOV_B32         66, 2                      ; the workgroup (stamps)
%endif
%ifndef SCAT
    R4_S_CMP_LT_U32      2, 37
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:
%endif
    WAIT_VA_VDST                                    ; v1 / v2 (column addresses)

%ifdef SCAT
; ============================================================================
; Workgroups 0 .. 2 M - 1, the scatter: part p of row m, columns 4096 p .. + 4095. Both parts load the whole tile rows
; and form the routes' norms themselves: no exchange between them.
; ============================================================================
%define VAC       12                                ; the row's sum (4)
%define VYO(i)    (16 + 2 * (i))                    ; tile row of route i: the 4 columns this lane puts out
%define VYN(i)    (28 + 2 * (i))                    ; ... 4 columns of the other half, for the norm
%define VSQ       28                                ; v[28:33] norm sums, then factors (over VYN once that is consumed)
%define VEN(i)    (40 + 4 * (i))                    ; exp_norm of route i in the lane's columns (4)
%define NRT       6                                 ; routes a pass
%define N_CU        256
%define PAIR_MIN_M  86                              ; 3 M > N_CU
%define PAIR_MAX_M  102                             ; 3 M - N_CU <= N_CU - 2 M: every tail past N_CU meets a tail
%macro S_MOVRELD 2 ; s[%1 + m0] = s%2
    dd (0xBE804200 | ((%1) << 16) | (%2))
%endmacro
%macro IF_ROUTE 2 ; i, label: skip to label unless this pass has a route i
    R4_S_CMP_LT_U32      R_IMM(%1), 9
    R4_S_CBRANCH_SCC0    %2
%endmacro
    R4_S_LSHL_B32        58, 37, R_IMM(1)           ; 2 M
    R4_S_MOV_B32_LIT     61, PAIR_MIN_M
    R4_S_SUB_CO_U32      59, 37, 61
    R4_S_CMP_LT_U32      59, R_IMM(PAIR_MAX_M - PAIR_MIN_M + 1)
    R4_S_CBRANCH_SCC0    .in_order
    ; The workgroups past the number of CUs, all of them tails, land beside the first ones: F = N_CU - 2 M tails go in
    ; front of the scatters so that these are tails as well
    R4_S_MOV_B32_LIT     61, N_CU
    R4_S_SUB_CO_U32      59, 61, 58                 ; F
    R4_S_CMP_LT_U32      2, 59
    R4_S_CBRANCH_SCC1    .tail                      ; rows 0 .. F - 1
    R4_S_CMP_LT_U32      2, 61
    R4_S_CBRANCH_SCC0    .row
    R4_S_SUB_CO_U32      2, 2, 59
    R4_S_BRANCH          .scatter
.in_order:
    R4_S_CMP_LT_U32      2, 58
    R4_S_CBRANCH_SCC1    .scatter
.row:
    R4_S_SUB_CO_U32      2, 2, 58                   ; the tail of row m
    R4_S_BRANCH          .tail
.scatter:
    R4_S_MOV_B32_LIT     57, 0x2000                 ; half a row
    R4_S_AND_B32         59, 2, R_IMM(1)            ; part p
    R4_S_LSHR_B32        2, 2, R_IMM(1)             ; row m
    R4_S_LSHL_B32        58, 59, R_IMM(13)
    R4_V_LSHLREV_B32_E32 2, R_IMM(3), 0
    R4_V_ADD_NC_U32_E32  2, 58, 2                   ; BF16 byte offset of the lane's 4 columns: 8 tid + 8 KiB p
    R4_S_LSHL_B32        58, 59, R_IMM(14)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0
    R4_V_ADD_NC_U32_E32  3, 58, 3                   ; the same in F32
    R4_V_XOR_B32_E32     1, 57, 2                   ; ... and of 4 columns in the other half of the row (norm only)
    R4_S_LSHL_B32        58, 2, R_IMM(5)
    SADD64               50, 50, 58
    SADD64               52, 52, 58
    R4_S_LOAD_B256       24, 50, 0                  ; tok_tile_slot[m, 0..7]
    R4_S_LOAD_B256       84, 52, 0                  ; topk_weights[m, 0..7]
    %assign _p 0
    %rep 4
    R4_V_MOV_B32_E32     (VAC + _p), R_IMM(0)
    %assign _p _p + 1
    %endrep
    R4_S_WAIT_KMCNT      0
    ; the routes on this GPU (slot >= 0) to the front of the lists; s8 = their number
    R4_S_MOV_B32         8, R_IMM(0)
    %assign _p 0
    %rep 8
    G1250_S_CMP_GE_I32   (24 + _p), R_IMM(0)
    R4_S_CBRANCH_SCC0    .no_c_%[_p]
    R4_S_MOV_B32         125, 8                     ; m0
    S_MOVRELD            24, (24 + _p)
    S_MOVRELD            84, (84 + _p)
    R4_S_ADD_CO_U32      8, 8, R_IMM(1)
.no_c_%[_p]:
    %assign _p _p + 1
    %endrep
    R4_S_CMP_EQ_U32      8, R_IMM(0)
    R4_S_CBRANCH_SCC1    .put                       ; none: the partial is 0
.pass:                                              ; up to NRT of them (a second pass is rare: 7 or 8 of 8 on one GPU)
    R4_S_MOV_B32         9, 8
    R4_S_CMP_LT_U32      9, R_IMM(NRT)
    R4_S_CBRANCH_SCC1    .n_ok
    R4_S_MOV_B32         9, R_IMM(NRT)
.n_ok:
    %assign _p 0
    %rep NRT
    IF_ROUTE             _p, .no_e_%[_p]
    R4_S_LSHR_B32        58, (24 + _p), 6           ; tile = slot >> tile_shift
    R4_S_LSHL_B32        58, 58, R_IMM(2)
    SADD64               60, 4, 58
    R4_S_LOAD_B32        (72 + _p), 60, 0
.no_e_%[_p]:
    %assign _p _p + 1
    %endrep
    WAIT_VA_VDST                                    ; v1..v3
    %assign _p 0
    %rep NRT
    IF_ROUTE             _p, .no_y_%[_p]
    R4_S_LSHL_B32        58, (24 + _p), R_IMM(14)   ; slot * 16 KiB
    R4_S_LSHR_B32        59, (24 + _p), R_IMM(18)
    R4_S_ADD_CO_U32      60, 48, 58
    R4_S_ADD_CO_CI_U32   61, 49, 59
    G1250_GLOBAL_LOAD_B64 VYO(_p), 2, 60, 0
    G1250_GLOBAL_LOAD_B64 VYN(_p), 1, 60, 0
.no_y_%[_p]:
    %assign _p _p + 1
    %endrep
    R4_S_WAIT_KMCNT      0
    %assign _p 0
    %rep NRT
    IF_ROUTE             _p, .no_n_%[_p]
    R4_S_AND_B32         58, (72 + _p), R_IMM(63)
    R4_S_LSHL_B32        58, 58, R_IMM(15)          ; expert * 32 KiB
    SADD64               60, 54, 58
    R4_GLOBAL_LOAD_B128  VEN(_p), 3, 60, 0
.no_n_%[_p]:
    %assign _p _p + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    STAMP 8
    %assign _p 0
    %rep NRT
    IF_ROUTE             _p, .no_q_%[_p]
    %assign _i 0                                    ; the 8 BF16 as F32
    %rep 2
    R4_V_LSHLREV_B32_E32 (VT + 2 * _i), R_IMM(16), (VYO(_p) + _i)
    R4_V_AND_B32_E32     (VT + 2 * _i + 1), S_HI, (VYO(_p) + _i)
    R4_V_LSHLREV_B32_E32 (VT + 2 * _i + 4), R_IMM(16), (VYN(_p) + _i)
    R4_V_AND_B32_E32     (VT + 2 * _i + 5), S_HI, (VYN(_p) + _i)
    %assign _i _i + 1
    %endrep
    PK_MUL_F32           VT, VT, VT
    PK_FMA_F32           VT, (VT + 2), (VT + 2), VT
    PK_FMA_F32           VT, (VT + 4), (VT + 4), VT
    PK_FMA_F32           VT, (VT + 6), (VT + 6), VT
    R4_V_ADD_F32_E32     (VSQ + _p), R_VSRC(VT), (VT + 1)   ; (VYN of later routes lies further up)
.no_q_%[_p]:
    %assign _p _p + 1
    %endrep
    RED                  VSQ, NRT, VT
    R4_V_AND_B32_E32     (VT + 1), R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 (VT + 1), R_IMM(5), (VT + 1)   ; 32 lane
    WAIT_VA_VDST
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_DS_STORE_B128     0, VSQ, 0                  ; lane 0: tid = 32 j = byte offset of the wave's record
    R4_DS_STORE_B128     0, (VSQ + 4), 16
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_DS_LOAD_B128      VSQ, (VT + 1), 0
    R4_DS_LOAD_B128      (VSQ + 4), (VT + 1), 16
    R4_S_WAIT_DSCNT      0
    RED                  VSQ, NRT, VT
    %assign _p 0
    %rep NRT
    R4_V_MUL_F32_LIT     (VSQ + _p), 0x39000000, (VSQ + _p)     ; / 8192
    %assign _p _p + 1
    %endrep
    %assign _p 0
    %rep NRT
    R4_V_ADD_F32_LIT     (VSQ + _p), 0x2B8CBCCC, (VSQ + _p)     ; + 1e-12
    %assign _p _p + 1
    %endrep
    %assign _p 0
    %rep NRT
    R4_V_RSQ_F32_E32     (VSQ + _p), R_VSRC(VSQ + _p)
    %assign _p _p + 1
    %endrep
    %assign _p 0
    %rep NRT
    R4_V_MUL_F32_E32     (VSQ + _p), (84 + _p), (VSQ + _p)      ; * topk weight
    %assign _p _p + 1
    %endrep
    STAMP 9
    %assign _p 0
    %rep NRT
    IF_ROUTE             _p, .no_a_%[_p]
    R4_V_MOV_B32_E32     (VT + 4), R_VSRC(VSQ + _p)
    R4_V_MOV_B32_E32     (VT + 5), R_VSRC(VSQ + _p)
    %assign _i 0                                    ; sum += (y * exp_norm) * factor
    %rep 2
    R4_V_LSHLREV_B32_E32 (VT + 2 * _i), R_IMM(16), (VYO(_p) + _i)
    R4_V_AND_B32_E32     (VT + 2 * _i + 1), S_HI, (VYO(_p) + _i)
    PK_MUL_F32           (VT + 2 * _i), (VT + 2 * _i), (VEN(_p) + 2 * _i)
    PK_FMA_F32           (VAC + 2 * _i), (VT + 2 * _i), (VT + 4), (VAC + 2 * _i)
    %assign _i _i + 1
    %endrep
.no_a_%[_p]:
    %assign _p _p + 1
    %endrep
    R4_S_SUB_CO_U32      8, 8, 9
    R4_S_CMP_EQ_U32      8, R_IMM(0)
    R4_S_CBRANCH_SCC1    .put
    R4_S_BARRIER                                    ; every wave has read the first pass's records
    R4_S_MOV_B32         24, (24 + NRT)             ; routes 6 and 7
    R4_S_MOV_B32         25, (25 + NRT)
    R4_S_MOV_B32         84, (84 + NRT)
    R4_S_MOV_B32         85, (85 + NRT)
    R4_S_BRANCH          .pass
.put:
    ; round, -0.0 -> +0.0, push to all four inboxes
    G1250_V_CVT_PK_BF16_F32 (VT + 0), R_VSRC(VAC + 0), R_VSRC(VAC + 1)
    G1250_V_CVT_PK_BF16_F32 (VT + 1), R_VSRC(VAC + 2), R_VSRC(VAC + 3)
    PK_SAN_BF16          (VT + 0), (VT + 0)
    PK_SAN_BF16          (VT + 1), (VT + 1)
    R4_S_LSHL_B32        58, 36, R_IMM(24)
    R4_S_ADD_CO_U32      58, 58, 38
    R4_S_LSHL_B32        60, 2, R_IMM(14)
    R4_S_ADD_CO_U32      58, 58, 60                 ; slot + (rank << 24) + m * 16 KiB
    WAIT_VA_VDST
    %assign _r 0
    %rep 4
    SADD64               (24 + 2 * _r), (16 + 2 * _r), 58
    G1250_GLOBAL_STORE_B64 2, VT, (24 + 2 * _r), 0, (M_SCOPE_SYS | M_TH(3))
    %assign _r _r + 1
    %endrep
    STAMP 7
    R4_S_BRANCH          .finish
.tail:
%endif

    R4_S_LSHL_B32        60, 2, R_IMM(14)           ; m * 16 KiB
    R4_S_LSHL_B32        61, 2, R_IMM(15)           ; m * 32 KiB
    SADD64               34, 34, 61                 ; res row
    SADD64               80, 80, 60                 ; out row
    ; the norm vectors, the residual and the addend: nothing of it depends on the partials
    LD_COL8              VPB, 72                    ; post_w
%ifdef AR_NORM
    %assign _i 0
    %rep 8
    R4_V_MOV_B32_E32     (VB + _i), R_IMM(0)
    %assign _i _i + 1
    %endrep
%else
    LD_COL8              VV, 74                     ; bc
    LD_COL8              VR, 34
    LD_COL8              VNW, 76                    ; rc
    LD_COL8              (VV + 8), 78               ; next_w
    R4_S_OR_B32          5, 82, 83                  ; addend given?
    SADD64               82, 82, 61
    R4_S_CMP_EQ_U32      5, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_add
    LD_COL8              VB, 82
    R4_S_BRANCH          .ld_ok
.no_add:
    %assign _i 0
    %rep 8
    R4_V_MOV_B32_E32     (VB + _i), R_IMM(0)
    %assign _i _i + 1
    %endrep
.ld_ok:
%endif

; ============================================================================
; The all-reduce and the tail
; ============================================================================
    %assign _i 0
    %rep 4
    R4_V_MOV_B32_LIT     (VS + _i), 0x80008000
    %assign _i _i + 1
    %endrep
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC0    .spin_ok
    R4_S_MOV_B32_LIT     41, 0x04000000
.spin_ok:
    %assign _r 0                                    ; my inbox = inbox[rank]
    %rep 4
    IF_SELF              _r, .own_%[_r]
    R4_S_MOV_B32         42, (16 + 2 * _r)
    R4_S_MOV_B32         43, (17 + 2 * _r)
.own_%[_r]:
    %assign _r _r + 1
    %endrep
    SADD64               42, 42, 38                 ; + slot
    %assign _r 0
    %rep 4
    R4_S_MOV_B32_LIT     59, (_r << 24)
    R4_S_ADD_CO_U32      59, 59, 60
    SADD64               (24 + 2 * _r), 42, 59
    R4_S_MOV_B32         (44 + _r), R_NEG(1)
    %assign _r _r + 1
    %endrep
    R4_S_MOV_B32         57, 41

    R4_S_WAIT_LOADCNT    0
    STAMP 2
%ifndef AR_NORM
    %assign _i 0
    %rep 4
    PK_MUL_F32           (VPB + 2 * _i), (VPB + 2 * _i), (VV + 2 * _i)      ; pb = post_w * bc
    PK_MUL_F32           (VR + 2 * _i), (VR + 2 * _i), (VNW + 2 * _i)       ; rr = rc * res
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 8
    R4_V_MOV_B32_E32     (VNW + _i), R_VSRC(VV + 8 + _i)
    %assign _i _i + 1
    %endrep
%endif
    ; While the producer runs: one lane of the wave looks at one dword of each partial (little traffic) until the
    ; first one shows up
.spin_p:
    WAIT_VA_VDST                                    ; also: no load may overwrite a VGPR that a queued VALU still reads
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    %assign _r 0
    %rep 4
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_LOAD_B32 (VT + _r), 1, (24 + 2 * _r), 0, (M_SCOPE_SYS | M_TH(3))
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    %assign _r 0
    %rep 4
    R4_V_XOR_B32_E32     (VT + _r), R_VSRC(VS), (VT + _r)
    %assign _r _r + 1
    %endrep
    R4_V_OR_B32_E32      (VT + 0), R_VSRC(VT + 0), (VT + 1)
    R4_V_OR_B32_E32      (VT + 2), R_VSRC(VT + 2), (VT + 3)
    R4_V_OR_B32_E32      (VT + 0), R_VSRC(VT + 0), (VT + 2)
    R4_V_CMP_NE_U32_E32  R_IMM(0), (VT + 0)
    R4_S_AND_B32         58, S_VCC_LO, R_IMM(1)
    R4_S_CMP_EQ_U32      58, R_IMM(0)
    R4_S_CBRANCH_SCC0    .seen
    R4_S_NOP             15
    R4_S_SUB_CO_U32      57, 57, R_IMM(1)
    LAMP_POLL_TAIL       57, .spin_p
.seen:
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    STAMP 3

.spin_a:                                            ; (the first poll returns after the norm vectors)
    WAIT_VA_VDST                                    ; (as in .spin_p)
    %assign _r 0
    %rep 4
    R4_S_CMP_EQ_U32      (44 + _r), R_IMM(0)
    R4_S_CBRANCH_SCC1    .pl_%[_r]
    R4_S_MOV_B32         S_EXEC_LO, (44 + _r)       ; only the lanes that still miss it
    LD128S               (VV + 4 * _r), 1, (24 + 2 * _r), 0
.pl_%[_r]:
    %assign _r _r + 1
    %endrep
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_WAIT_LOADCNT    0
    %assign _r 0
    %rep 4
    R4_S_CMP_EQ_U32      (44 + _r), R_IMM(0)
    R4_S_CBRANCH_SCC1    .ck_%[_r]
    PK_MIN_I16           (VT + 0), (VV + 4 * _r), (VV + 4 * _r + 1)
    PK_MIN_I16           (VT + 1), (VV + 4 * _r + 2), (VV + 4 * _r + 3)
    PK_MIN_I16           (VT + 0), (VT + 0), (VT + 1)
    R4_V_LSHLREV_B32_E32 (VT + 1), R_IMM(16), (VT + 0)
    R4_V_AND_B32_E32     (VT + 2), S_HI, (VT + 0)
    R4_V_CMP_EQ_U32_E32  S_SIGN, (VT + 1)
    R4_S_MOV_B32         58, S_VCC_LO
    R4_V_CMP_EQ_U32_E32  S_SIGN, (VT + 2)
    R4_S_OR_B32          (44 + _r), 58, S_VCC_LO
    R4_S_CMP_EQ_U32      (44 + _r), R_IMM(0)
    R4_S_CBRANCH_SCC0    .ck_%[_r]
    ST128S               1, VS, (24 + 2 * _r), 0    ; complete: "not arrived" again for the slot's next round
.ck_%[_r]:
    %assign _r _r + 1
    %endrep
    R4_S_OR_B32          58, 44, 45
    R4_S_OR_B32          59, 46, 47
    R4_S_OR_B32          58, 58, 59
    R4_S_CMP_EQ_U32      58, R_IMM(0)
    R4_S_CBRANCH_SCC1    .arrived_a
    R4_S_NOP             3
    R4_S_SUB_CO_U32      57, 57, R_IMM(1)
    LAMP_POLL_TAIL       57, .spin_a
.arrived_a:
    STAMP 4
    WAIT_VM_VSRC                                    ; the sentinel stores have read VS
    ; br = (((addend + V0) + V1) + V2) + V3 in F32
    %assign _r 0
    %rep 4
    %assign _i 0
    %rep 4
    ADDH                 (VB + 2 * _i),     (VV + 4 * _r + _i), 0, (VB + 2 * _i)
    ADDH                 (VB + 2 * _i + 1), (VV + 4 * _r + _i), 1, (VB + 2 * _i + 1)
    %assign _i _i + 1
    %endrep
    %assign _r _r + 1
    %endrep
%ifdef AR_NORM
    PK_MUL_F32           VT, VB, VB                 ; S0 only
    %assign _i 1
    %rep 3
    PK_FMA_F32           VT, (VB + 2 * _i), (VB + 2 * _i), VT
    %assign _i _i + 1
    %endrep
    R4_V_ADD_F32_E32     VSM, R_VSRC(VT), (VT + 1)
    RED                  VSM, 1, VT
    R4_V_LSHRREV_B32_E32 (VT + 4), R_IMM(1), 0      ; lane 0: tid / 2 = 16 j
    WAIT_VA_VDST
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_DS_STORE_B32      (VT + 4), VSM, 0
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    STAMP 5
    G1250_S_WAIT_ALU 0x0f9f                         ; v3 and VSM
    R4_DS_LOAD_B32       VSM, 3, 0
    R4_S_WAIT_DSCNT      0
    RED                  VSM, 1, VT
    STAMP 6
    R4_V_MUL_F32_LIT     VI, 0x39000000, VSM        ; / 8192
    R4_V_ADD_F32_LIT     VI, 0x2B8CBCCC, VI         ; + 1e-12
    R4_V_RSQ_F32_E32     VI, R_VSRC(VI)
    R4_V_MOV_B32_E32     (VI + 1), R_VSRC(VI)
    %assign _i 0
    %rep 4
    PK_MUL_F32           (VB + 2 * _i), (VB + 2 * _i), VI
    PK_MUL_F32           (VB + 2 * _i), (VB + 2 * _i), (VPB + 2 * _i)
    %assign _i _i + 1
    %endrep
    WAIT_VA_VDST
    G1250_GLOBAL_STORE_B128 2, VB, 34, 0
    G1250_GLOBAL_STORE_B128 2, (VB + 4), 34, 16
%else
    %assign _i 0
    %rep 4
    PK_MUL_F32           (VPB + 2 * _i), (VPB + 2 * _i), (VB + 2 * _i)      ; q = pb * br
    %assign _i _i + 1
    %endrep

    ; the row's four sums: my 8 columns, my wave, the 32 waves
    PK_MUL_F32           (VT + 0), VB, VB
    PK_MUL_F32           (VT + 2), VR, VR
    PK_MUL_F32           (VT + 4), VR, VPB
    PK_MUL_F32           (VT + 6), VPB, VPB
    %assign _i 1
    %rep 3
    PK_FMA_F32           (VT + 0), (VB + 2 * _i), (VB + 2 * _i), (VT + 0)
    PK_FMA_F32           (VT + 2), (VR + 2 * _i), (VR + 2 * _i), (VT + 2)
    PK_FMA_F32           (VT + 4), (VR + 2 * _i), (VPB + 2 * _i), (VT + 4)
    PK_FMA_F32           (VT + 6), (VPB + 2 * _i), (VPB + 2 * _i), (VT + 6)
    %assign _i _i + 1
    %endrep
    %assign _k 0
    %rep 4
    R4_V_ADD_F32_E32     (VSM + _k), R_VSRC(VT + 2 * _k), (VT + 2 * _k + 1)
    %assign _k _k + 1
    %endrep
    RED                  VSM, 4, VT
    R4_V_LSHRREV_B32_E32 (VT + 4), R_IMM(1), 0      ; lane 0: tid / 2 = 16 j
    WAIT_VA_VDST
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_DS_STORE_B128     (VT + 4), VSM, 0
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    STAMP 5
    R4_DS_LOAD_B128      VSM, 3, 0
    R4_S_WAIT_DSCNT      0
    RED                  VSM, 4, VT
    STAMP 6
    R4_V_MUL_F32_LIT     VI, 0x39000000, VSM        ; / 8192
    R4_V_ADD_F32_LIT     VI, 0x2B8CBCCC, VI         ; + 1e-12
    R4_V_RSQ_F32_E32     VI, R_VSRC(VI)
    ; |res|^2 = S1 + inv * (2 S2 + inv * S3)
    R4_V_ADD_F32_E32     (VSM + 2), R_VSRC(VSM + 2), (VSM + 2)
    R4_V_MOV_B32_E32     (VI + 1), R_VSRC(VI)
    R4_V_MUL_F32_E32     (VT + 0), R_VSRC(VI), (VSM + 3)
    R4_V_ADD_F32_E32     (VT + 0), R_VSRC(VT + 0), (VSM + 2)
    R4_V_MUL_F32_E32     (VT + 0), R_VSRC(VT + 0), VI
    R4_V_ADD_F32_E32     (VT + 0), R_VSRC(VT + 0), (VSM + 1)
    G1250_V_MAXIMUM_F32  (VT + 0), R_IMM(0), R_VSRC(VT + 0), R_IMM(0)    ; rounding can leave it below 0 when the terms cancel
    R4_V_MUL_F32_LIT     (VT + 0), 0x39000000, (VT + 0)
    R4_V_ADD_F32_LIT     (VT + 0), 0x2B8CBCCC, (VT + 0)
    R4_V_RSQ_F32_E32     (VI + 2), R_VSRC(VT + 0)
    R4_V_MOV_B32_E32     (VI + 3), R_VSRC(VI + 2)
    %assign _i 0
    %rep 4
    PK_FMA_F32           (VR + 2 * _i), (VPB + 2 * _i), VI, (VR + 2 * _i)    ; res = rr + inv * q
    %assign _i _i + 1
    %endrep
    WAIT_VA_VDST
    G1250_GLOBAL_STORE_B128 2, VR, 34, 0
    G1250_GLOBAL_STORE_B128 2, (VR + 4), 34, 16
    %assign _i 0
    %rep 4
    PK_MUL_F32           (VB + 2 * _i), (VR + 2 * _i), (VI + 2)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 4
    PK_MUL_F32           (VB + 2 * _i), (VB + 2 * _i), (VNW + 2 * _i)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 4
    G1250_V_CVT_PK_BF16_F32 (VT + _i), R_VSRC(VB + 2 * _i), R_VSRC(VB + 2 * _i + 1)
    %assign _i _i + 1
    %endrep
    WAIT_VA_VDST
    G1250_GLOBAL_STORE_B128 1, VT, 80, 0
%endif
    STAMP 7
.finish:
%ifdef PROF
    R4_S_WAIT_STORECNT   0
    STAMP 10
    R4_S_LOAD_B64        104, 0, 0xA0
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        58, 66, R_IMM(5)
    R4_S_ADD_CO_U32      58, 58, 3
    R4_S_LSHL_B32        58, 58, R_IMM(6)
    SADD64               104, 104, 58
    WAIT_VM_VSRC
    %assign _i 0
    %rep 12
    R4_V_MOV_B32_E32     (VV + _i), (92 + _i)
    %assign _i _i + 1
    %endrep
    R4_V_MOV_B32_E32     VT, R_IMM(0)
    WAIT_VA_VDST
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    %assign _i 0
    %rep 3
    G1250_GLOBAL_STORE_B128 VT, (VV + 4 * _i), 104, (16 * _i)
    %assign _i _i + 1
    %endrep
    R4_S_WAIT_STORECNT   0
%endif
    R4_S_ENDPGM

    LAMP_ERR_EXITS       AR_ERR_ID, 36, 2, 40, 41

    times 256 dd 0xBF800000
