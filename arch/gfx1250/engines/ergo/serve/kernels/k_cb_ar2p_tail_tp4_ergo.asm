; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; ergo/serve/kernels/k_cb_ar2p_tail_tp4_ergo.asm
; Two-hop 4-GPU all-reduce + sub-layer tail whose reduce-scatter hop the PRODUCER has done (large steps, dim 8192).
; Same job as k_cb_ar_tail_tp4_ergo with two hops:
;
;   br       = bf16(V0 + V1 + V2 + V3)                   (F32 sum in rank order, rounded once: the all-gather's format)
;   res[m]   = rc * res[m] + inv * pb * br               (in place; pb = post_w * bc, inv = 1 / rms(br))
;   out[m]   = bf16_rne(res[m] / rms(res[m]) * next_w)
;
; The producer (a k_cb_dense_*_opush GEMM or k_cb_scat_opush_ergo) stores quarter r of its BF16 partial, -0.0 as +0.0,
; into the reduce-scatter inbox of GPU r (r = the own one too). This kernel is dispatched right behind it WITHOUT a
; barrier. One dispatch, two kinds of 4-wave workgroups:
;
;   0 .. nr - 1 (nr = ceil(M / 4)), "reduce": wave j has row m = 4 w + j. It waits for the four partials of my quarter
;       of row m, adds them, and stores the BF16 sum into the all-gather inboxes of all four GPUs. No LDS, no barrier.
;   nr .. nr + M - 1, "tail": wave q has quarter q of row m = w - nr. It loads the norm vectors and the residual, waits
;       for the sum of quarter q from GPU q, and exchanges four partial sums with the three other waves over LDS:
;         S0 = sum br^2, S1 = sum rr^2, S2 = sum rr * q, S3 = sum q^2     (rr = rc * res, q = pb * br)
;         inv = rsqrt(S0 / 8192 + 1e-12),  |res|^2 = S1 + 2 inv S2 + inv^2 S3,  inv2 = rsqrt(|res|^2 / 8192 + 1e-12)
;       All GPUs compute this from the same BF16 sums in the same order: they get the same bits.
;
; In both kinds lane l of a wave has columns 256 j + 8 l .. + 7 (j = 0..7) of its quarter: every load and store
; instruction moves 512 contiguous bytes of BF16.
;
; Inboxes as in k_cb_ar_tail_tp4_ergo: [slot << 26][rank << 24][row], rows of 4 KiB, 0x8000 = not arrived; but the own
; partial of the first hop lies at [slot << 26][rank << 24] + OWN_OFF: k_cb_ar1w_tail_tp4_ergo leaves its exchange records at the
; start of the own rank's range of the reduce-scatter inbox and does not clear them. Hence M <= 2048.

; No deadlock, for any M: producers wait for nothing, reduce waves for producers, tails for reduce waves. A queue hands out the
; workgroups of a dispatch, and of successive dispatches, in this order, so when a tail holds a slot, everything it waits for
; on its GPU has had one. On another GPU the producer has the barrier bit: it starts when the collective before it is complete,
; with no polling wave around. Work on the second queue (the shared expert) is waited for in front of a producer only, never by a
; polling wave.

; Slot reuse: each inbox slot has one reader, this dispatch on the GPU that owns it, and it puts 0x8000 back as soon as it
; has the data. A producer starts after the previous collective of its GPU (barrier bit), and a tail ends only when the
; reduce waves of all four GPUs have run. So when the producer of collective n + 2 runs anywhere, every GPU has started
; collective n + 1, hence has finished n: a slot written by n + 3 was restored one whole collective earlier.

; Kernarg (160 B, the layout of k_cb_ar_tail_tp4_ergo; -DPROF: +0xA0 u64 stamps):
; +0x00 u64 rs_inbox[0..3]      +0x20 u64 ag_inbox[0..3]
; +0x40 u64 -
; +0x48 u64 res_io    f32[M, 8192]
; +0x50 u32 rank, M (<= 2048), rs_slot_off, ag_slot_off
; +0x60 u64 lamp_err (lamp_err.inc, id 15; the low 16 bits hold the row)
; +0x68 u32 -, spin limit (0 = 0x04000000)
; +0x70 u64 post_w, bc, rc, next_w  f32[8192]
; +0x90 u64 out_bf16  bf16[M, 8192]
; Launch: block_x = 128, grid_x = (ceil(M / 4) + M) * 128, lds 64
; ============================================================================
bits 64
%include "gfx1250_ext.inc"
%include "../../muse_spark/serving/kernels/lamp_err.inc"

%define AR_ERR_ID       15
%define OWN_OFF         (8 << 20)
%define WAIT_VA_VDST    G1250_S_WAIT_ALU 0x0f9f
%define WAIT_VM_VSRC    G1250_S_WAIT_ALU 0xff83
%define SYS_NT          (M_SCOPE_SYS | M_TH(3))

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
%macro STAMP 1 ; -DPROF: shader cycle counter -> s[92 + n], stored at the end to kernarg +0xA0 [tgid * 4 + wave][16]
%ifdef PROF
    dd (0xBE800600 | (70 << 16))                    ; s_get_shader_cycles_u64 s[70:71]
    R4_S_MOV_B32         (92 + (%1)), 70
%endif
%endmacro
%macro STAMP_OUT 0
%ifdef PROF
    R4_S_WAIT_STORECNT   0
    STAMP 10
    R4_S_LOAD_B64        104, 0, 0xA0
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        58, 66, R_IMM(2)
    R4_S_ADD_CO_U32      58, 58, 3
    R4_S_LSHL_B32        58, 58, R_IMM(6)
    SADD64               104, 104, 58
    WAIT_VM_VSRC
    %assign _i 0
    %rep 12
    R4_V_MOV_B32_E32     (16 + _i), (92 + _i)
    %assign _i _i + 1
    %endrep
    R4_V_MOV_B32_E32     8, R_IMM(0)
    WAIT_VA_VDST
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    %assign _i 0
    %rep 3
    G1250_GLOBAL_STORE_B128 8, (16 + 4 * _i), 104, (16 * _i)
    %assign _i _i + 1
    %endrep
    R4_S_WAIT_STORECNT   0
%endif
%endmacro

%ifdef PROF
%define AR_KARG 176
%else
%define AR_KARG 160
%endif

; ---- registers (names: see the kernarg above) ----------------------------------
; s[0:1] kernarg, s2 workgroup, then row m; s3 wave, s10 / s15 permlanex16 selectors, s11 0x80000000, s12 0xFFFF0000
; reduce: s[16+2r] reduce-scatter inbox of GPU r (loaded only), s[24+2p] AG inbox of GPU p -> its line of my row
; tail: s[34:35] res, s[80:81] out, s[72:79] vectors, all at the wave's quarter
; s[42:43] the inbox polled, s[84+2r] reduce: the row's partial of rank r, s36 rank, s37 M, s38 rs_slot, s39 ag_slot
; s41 spin limit, s[44+r] lanes that miss the partial of rank r, s57 spin counter, s58..s61 scratch, s[64:65] lamp_err
%define S_XLO   10
%define S_XHI   15
%define S_SIGN  11
%define S_HI    12
; v0 tid, v1 = 16 lane (BF16), v2 = 32 lane (F32), v3 = LDS address
%define VS      4           ; v[4:7] 0x8000 sentinels
%define VT      8           ; v[8:15] scratch
%define VP      16          ; reduce: v[16:143] partials, VP + 32 r + 4 j; VP + 4 j .. becomes the BF16 sum
%define VA      16          ; tail: v[16:47] BF16 sum of the quarter (then the normed output)
%define VR      48          ; tail: v[48:111] rr = rc * res -> new residual
%define VPB     112         ; tail: v[112:175] pb -> q = pb * br
%define VNW     176         ; tail: v[176:239] (bc, rc, then) next_w
%define VSM     240         ; tail: v[240:247] S0..S3 in pairs, then single; v[248:251] inv, inv2 in pairs
%define VI      248

%macro LD_Q32 2 ; vdst, saddr: the wave's 64 F32 columns a lane
    %assign _j 0
    %rep 8
    R4_GLOBAL_LOAD_B128  ((%1) + 8 * _j),     2, (%2), (1024 * _j)
    R4_GLOBAL_LOAD_B128  ((%1) + 8 * _j + 4), 2, (%2), (1024 * _j + 16)
    %assign _j _j + 1
    %endrep
%endmacro
%macro LD_INBOX 2 ; vdst, saddr: 8 x 16 B a lane, uncached
    %assign _j 0
    %rep 8
    G1250_GLOBAL_LOAD_B128 ((%1) + 4 * _j), 1, (%2), (512 * _j), SYS_NT
    %assign _j _j + 1
    %endrep
%endmacro
%macro RESTORE_INBOX 1 ; saddr: "not arrived" again for the slot's next round
    %assign _j 0
    %rep 8
    G1250_GLOBAL_STORE_B128 1, VS, (%1), (512 * _j), SYS_NT
    %assign _j _j + 1
    %endrep
%endmacro
; s[%2] = lanes where one of the 32 dwords at v%1 still holds 0x8000. Scratch v[8:12], vcc, s58
%macro CHK32 2
    %assign _d 0
    %rep 4
    PK_MIN_I16           (VT + _d), ((%1) + _d), ((%1) + 4 + _d)
    %assign _d _d + 1
    %endrep
    %assign _d 8
    %rep 24
    PK_MIN_I16           (VT + (_d & 3)), (VT + (_d & 3)), ((%1) + _d)
    %assign _d _d + 1
    %endrep
    PK_MIN_I16           (VT + 0), (VT + 0), (VT + 1)
    PK_MIN_I16           (VT + 2), (VT + 2), (VT + 3)
    PK_MIN_I16           (VT + 0), (VT + 0), (VT + 2)
    R4_V_LSHLREV_B32_E32 (VT + 1), R_IMM(16), (VT + 0)
    R4_V_AND_B32_E32     (VT + 2), S_HI, (VT + 0)
    R4_V_CMP_EQ_U32_E32  S_SIGN, (VT + 1)
    R4_S_MOV_B32         58, S_VCC_LO
    R4_V_CMP_EQ_U32_E32  S_SIGN, (VT + 2)
    R4_S_OR_B32          (%2), 58, S_VCC_LO
%endmacro
; sum over the wave's 32 lanes, in every lane, of each of v[%1 .. %1 + 3]. Scratch v[8:11]
%macro RED4 1
    %assign _c 0
    %rep 4
    %assign _dpp (_c == 0) * 0x00B1 + (_c == 1) * 0x004E + (_c == 2) * 0x0164 + (_c == 3) * 0x0168    ; xor 1, 2, 4, 8
    %assign _k 0
    %rep 4
    R4_V_ADD_F32_DPP     ((%1) + _k), ((%1) + _k), ((%1) + _k), _dpp
    %assign _k _k + 1
    %endrep
    %assign _c _c + 1
    %endrep
    %assign _k 0
    %rep 4
    X16                  (VT + _k), ((%1) + _k)
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep 4
    R4_V_ADD_F32_E32     ((%1) + _k), R_VSRC((%1) + _k), (VT + _k)
    %assign _k _k + 1
    %endrep
%endmacro

; ---- code --------------------------------------------------------------------
; 256 VGPRs: 16 waves a CU
G1250_KERNEL_DESC_FULL 64, 0, AR_KARG, 0xe00f000f, 0x00000084, 0x000003F0, 0x0408, 0x0000

    R4_S_MOV_B32         2, S_TTMP9
    STAMP 0
    G1250_S_BFE_U32      3, S_TTMP(8), S_LIT32, 0x00050019  ; wave of the workgroup
    R4_S_LOAD_B256       16, 0, 0x00                ; rs_inbox[0..3]
    R4_S_LOAD_B256       24, 0, 0x20                ; ag_inbox[0..3]
    R4_S_LOAD_B64        34, 0, 0x48                ; res_io
    R4_S_LOAD_B128       36, 0, 0x50                ; rank, M, rs_slot, ag_slot
    LAMP_ERR_LOAD_PTR    0x60
    R4_S_LOAD_B64        40, 0, 0x68                ; -, spin
    R4_S_LOAD_B256       72, 0, 0x70                ; post_w, bc, rc, next_w
    R4_S_LOAD_B64        80, 0, 0x90                ; out_bf16
    R4_V_AND_B32_E32     1, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 1             ; 32 lane
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 1             ; 16 lane
    %assign _i 0
    %rep 4
    R4_V_MOV_B32_LIT     (VS + _i), 0x80008000
    %assign _i _i + 1
    %endrep
    R4_S_MOV_B32_LIT     S_SIGN, 0x80000000
    R4_S_MOV_B32_LIT     S_HI,   0xFFFF0000
    R4_S_MOV_B32_LIT     S_XLO,  0x76543210
    R4_S_MOV_B32_LIT     S_XHI,  0xFEDCBA98
    R4_S_WAIT_KMCNT      0
    STAMP 1
%ifdef PROF
    R4_S_MOV_B32         66, 2                      ; the workgroup (stamps)
%endif
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC0    .spin_ok
    R4_S_MOV_B32_LIT     41, 0x04000000
.spin_ok:
    R4_S_MOV_B32         57, 41
    R4_S_ADD_CO_U32      58, 37, R_IMM(3)
    R4_S_LSHR_B32        58, 58, R_IMM(2)           ; nr
    R4_S_CMP_LT_U32      2, 58
    R4_S_CBRANCH_SCC0    .tail

; ============================================================================
; Reduce: row m = 4 w + j, my quarter
; ============================================================================
    R4_S_LSHL_B32        2, 2, R_IMM(2)
    R4_S_ADD_CO_U32      2, 2, 3
    R4_S_CMP_LT_U32      2, 37
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:
    R4_S_LSHL_B32        60, 2, R_IMM(12)           ; m * 4 KiB
    %assign _r 0                                    ; my reduce-scatter inbox
    %rep 4
    IF_SELF              _r, .own_%[_r]
    R4_S_MOV_B32         42, (16 + 2 * _r)
    R4_S_MOV_B32         43, (17 + 2 * _r)
.own_%[_r]:
    %assign _r _r + 1
    %endrep
    R4_S_ADD_CO_U32      59, 38, 60                 ; rs_slot + row (< 2^28)
    SADD64               42, 42, 59
    R4_S_LSHL_B32        58, 36, R_IMM(24)
    R4_S_ADD_CO_U32      58, 58, 39
    R4_S_ADD_CO_U32      58, 58, 60                 ; ag_slot + (rank << 24) + row
    %assign _r 0
    %rep 4
    R4_S_MOV_B32_LIT     59, (_r << 24)
    IF_SELF              _r, .off_%[_r]
    R4_S_MOV_B32_LIT     59, ((_r << 24) + OWN_OFF)
.off_%[_r]:
    SADD64               (84 + 2 * _r), 42, 59
    SADD64               (24 + 2 * _r), (24 + 2 * _r), 58
    R4_S_MOV_B32         (44 + _r), R_NEG(1)
    %assign _r _r + 1
    %endrep
    ; While the producer runs: one lane looks at one dword of each partial (little traffic) until all four have begun
    WAIT_VA_VDST
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
.spin_p:
    WAIT_VA_VDST
    %assign _r 0
    %rep 4
    G1250_GLOBAL_LOAD_B32 (VT + _r), 1, (84 + 2 * _r), 0, SYS_NT
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         58, R_IMM(1)
    %assign _r 0
    %rep 4
    R4_V_CMP_NE_U32_E32  R_VSRC(VS), (VT + _r)
    R4_S_AND_B32         58, 58, S_VCC_LO
    %assign _r _r + 1
    %endrep
    R4_S_CMP_EQ_U32      58, R_IMM(0)
    R4_S_CBRANCH_SCC0    .seen
    R4_S_NOP             15
    R4_S_SUB_CO_U32      57, 57, R_IMM(1)
    LAMP_POLL_TAIL       57, .spin_p
.seen:
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    STAMP 2
.spin_a:
    WAIT_VA_VDST
    %assign _r 0
    %rep 4
    R4_S_CMP_EQ_U32      (44 + _r), R_IMM(0)
    R4_S_CBRANCH_SCC1    .pl_%[_r]
    R4_S_MOV_B32         S_EXEC_LO, (44 + _r)       ; only the lanes that still miss something
    LD_INBOX             (VP + 32 * _r), (84 + 2 * _r)
.pl_%[_r]:
    %assign _r _r + 1
    %endrep
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_WAIT_LOADCNT    0
    %assign _r 0
    %rep 4
    R4_S_CMP_EQ_U32      (44 + _r), R_IMM(0)
    R4_S_CBRANCH_SCC1    .ck_%[_r]
    CHK32                (VP + 32 * _r), (44 + _r)
    R4_S_CMP_EQ_U32      (44 + _r), R_IMM(0)
    R4_S_CBRANCH_SCC0    .ck_%[_r]
    RESTORE_INBOX        (84 + 2 * _r)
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
    STAMP 3
    ; ((V0 + V1) + V2) + V3 in F32, rounded to BF16, -0.0 -> +0.0; 4 dwords (8 columns) at a time in v[8:15]
    %assign _j 0
    %rep 8
    %assign _b VP + 4 * _j
    %assign _i 0
    %rep 4
    R4_V_LSHLREV_B32_E32 (VT + 2 * _i), R_IMM(16), (_b + _i)
    R4_V_AND_B32_E32     (VT + 2 * _i + 1), S_HI, (_b + _i)
    %assign _i _i + 1
    %endrep
    %assign _r 1
    %rep 3
    %assign _i 0
    %rep 4
    ADDH                 (VT + 2 * _i),     (_b + 32 * _r + _i), 0, (VT + 2 * _i)
    ADDH                 (VT + 2 * _i + 1), (_b + 32 * _r + _i), 1, (VT + 2 * _i + 1)
    %assign _i _i + 1
    %endrep
    %assign _r _r + 1
    %endrep
    %assign _i 0
    %rep 4
    G1250_V_CVT_PK_BF16_F32 (_b + _i), R_VSRC(VT + 2 * _i), R_VSRC(VT + 2 * _i + 1)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 4
    PK_SAN_BF16          (_b + _i), (_b + _i)
    %assign _i _i + 1
    %endrep
    WAIT_VA_VDST
    %assign _p 0
    %rep 4
    G1250_GLOBAL_STORE_B128 1, _b, (24 + 2 * _p), (512 * _j), SYS_NT
    %assign _p _p + 1
    %endrep
    %assign _j _j + 1
    %endrep
    STAMP 4
    STAMP_OUT
    R4_S_ENDPGM

; ============================================================================
; Tail: row m, quarter q = wave
; ============================================================================
.tail:
    R4_S_SUB_CO_U32      2, 2, 58                   ; row m
    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 3             ; 16 q
    R4_S_LSHL_B32        59, 3, R_IMM(13)           ; q * 8 KiB: the quarter in F32
    %assign _i 0
    %rep 4
    SADD64               (72 + 2 * _i), (72 + 2 * _i), 59
    %assign _i _i + 1
    %endrep
    R4_S_LSHL_B32        58, 2, R_IMM(15)
    R4_S_ADD_CO_U32      58, 58, 59
    SADD64               34, 34, 58                 ; res[m], quarter q
    R4_S_LSHR_B32        58, 58, R_IMM(1)
    SADD64               80, 80, 58                 ; out[m], quarter q
    %assign _r 0                                    ; my all-gather inbox
    %rep 4
    IF_SELF              _r, .town_%[_r]
    R4_S_MOV_B32         42, (24 + 2 * _r)
    R4_S_MOV_B32         43, (25 + 2 * _r)
.town_%[_r]:
    %assign _r _r + 1
    %endrep
    R4_S_LSHL_B32        59, 3, R_IMM(24)           ; the sum of quarter q comes from GPU q
    R4_S_LSHL_B32        60, 2, R_IMM(12)
    R4_S_ADD_CO_U32      59, 59, 60
    R4_S_ADD_CO_U32      59, 59, 39
    SADD64               42, 42, 59
    WAIT_VA_VDST
    LD_Q32               VPB, 72                    ; post_w
    LD_Q32               VNW, 74                    ; bc
    LD_Q32               VR, 34
    R4_S_WAIT_LOADCNT    0
    %assign _i 0
    %rep 32
    PK_MUL_F32           (VPB + 2 * _i), (VPB + 2 * _i), (VNW + 2 * _i)      ; pb
    %assign _i _i + 1
    %endrep
    WAIT_VA_VDST
    LD_Q32               VNW, 76                    ; rc
    R4_S_WAIT_LOADCNT    0
    %assign _i 0
    %rep 32
    PK_MUL_F32           (VR + 2 * _i), (VR + 2 * _i), (VNW + 2 * _i)        ; rr
    %assign _i _i + 1
    %endrep
    WAIT_VA_VDST
    LD_Q32               VNW, 78                    ; next_w
    PK_MUL_F32           (VSM + 2), VR, VR          ; S1
    %assign _i 1
    %rep 31
    PK_FMA_F32           (VSM + 2), (VR + 2 * _i), (VR + 2 * _i), (VSM + 2)
    %assign _i _i + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    STAMP 2
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
.spin_q:
    WAIT_VA_VDST
    G1250_GLOBAL_LOAD_B32 VT, 1, 42, 0, SYS_NT
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_NE_U32_E32  R_VSRC(VS), VT
    R4_S_AND_B32         58, S_VCC_LO, R_IMM(1)
    R4_S_CMP_EQ_U32      58, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tseen
    R4_S_NOP             15
    R4_S_SUB_CO_U32      57, 57, R_IMM(1)
    LAMP_POLL_TAIL       57, .spin_q
.tseen:
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    STAMP 3
    R4_S_MOV_B32         44, R_NEG(1)
.spin_b:
    WAIT_VA_VDST
    R4_S_MOV_B32         S_EXEC_LO, 44
    LD_INBOX             VA, 42
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_WAIT_LOADCNT    0
    CHK32                VA, 44
    R4_S_CMP_EQ_U32      44, R_IMM(0)
    R4_S_CBRANCH_SCC1    .arrived_b
    R4_S_NOP             3
    R4_S_SUB_CO_U32      57, 57, R_IMM(1)
    LAMP_POLL_TAIL       57, .spin_b
.arrived_b:
    STAMP 4
    RESTORE_INBOX        42
    ; q = pb * br and the partial sums, two columns a step
    %assign _i 0
    %rep 32
    %assign _t VT + 2 * (_i & 3)
    R4_V_LSHLREV_B32_E32 _t, R_IMM(16), (VA + _i)
    R4_V_AND_B32_E32     (_t + 1), S_HI, (VA + _i)
    PK_MUL_F32           (VPB + 2 * _i), (VPB + 2 * _i), _t
    %if _i == 0
    PK_MUL_F32           (VSM + 0), _t, _t
    PK_MUL_F32           (VSM + 4), VR, VPB
    PK_MUL_F32           (VSM + 6), VPB, VPB
    %else
    PK_FMA_F32           (VSM + 0), _t, _t, (VSM + 0)
    PK_FMA_F32           (VSM + 4), (VR + 2 * _i), (VPB + 2 * _i), (VSM + 4)
    PK_FMA_F32           (VSM + 6), (VPB + 2 * _i), (VPB + 2 * _i), (VSM + 6)
    %endif
    %assign _i _i + 1
    %endrep
    %assign _k 0
    %rep 4
    R4_V_ADD_F32_E32     (VSM + _k), R_VSRC(VSM + 2 * _k), (VSM + 2 * _k + 1)
    %assign _k _k + 1
    %endrep
    RED4                 VSM
    WAIT_VA_VDST
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_DS_STORE_B128     3, VSM, 0
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    STAMP 5
    WAIT_VM_VSRC
    R4_V_MOV_B32_E32     3, R_IMM(0)
    WAIT_VA_VDST
    %assign _k 0
    %rep 4
    R4_DS_LOAD_B128      (VA + 4 * _k), 3, (16 * _k)
    %assign _k _k + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    %assign _k 0
    %rep 4
    R4_V_ADD_F32_E32     (VSM + _k), R_VSRC(VA + _k), (VA + 4 + _k)
    R4_V_ADD_F32_E32     (VT + _k), R_VSRC(VA + 8 + _k), (VA + 12 + _k)
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep 4
    R4_V_ADD_F32_E32     (VSM + _k), R_VSRC(VSM + _k), (VT + _k)
    %assign _k _k + 1
    %endrep
    R4_V_MUL_F32_LIT     VI, 0x39000000, VSM        ; / 8192
    R4_V_ADD_F32_LIT     VI, 0x2B8CBCCC, VI         ; + 1e-12
    R4_V_RSQ_F32_E32     VI, R_VSRC(VI)
    ; |res|^2 = S1 + inv * (2 S2 + inv * S3)
    R4_V_ADD_F32_E32     (VSM + 2), R_VSRC(VSM + 2), (VSM + 2)
    R4_V_MOV_B32_E32     (VI + 1), R_VSRC(VI)
    R4_V_MUL_F32_E32     VT, R_VSRC(VI), (VSM + 3)
    R4_V_ADD_F32_E32     VT, R_VSRC(VT), (VSM + 2)
    R4_V_MUL_F32_E32     VT, R_VSRC(VT), VI
    R4_V_ADD_F32_E32     VT, R_VSRC(VT), (VSM + 1)
    R4_V_MUL_F32_LIT     VT, 0x39000000, VT
    R4_V_ADD_F32_LIT     VT, 0x2B8CBCCC, VT
    R4_V_RSQ_F32_E32     (VI + 2), R_VSRC(VT)
    R4_V_MOV_B32_E32     (VI + 3), R_VSRC(VI + 2)
    %assign _i 0
    %rep 32
    PK_FMA_F32           (VR + 2 * _i), (VPB + 2 * _i), VI, (VR + 2 * _i)    ; res = rr + inv * q
    %assign _i _i + 1
    %endrep
    WAIT_VA_VDST
    %assign _j 0
    %rep 8
    G1250_GLOBAL_STORE_B128 2, (VR + 8 * _j),     34, (1024 * _j)
    G1250_GLOBAL_STORE_B128 2, (VR + 8 * _j + 4), 34, (1024 * _j + 16)
    %assign _j _j + 1
    %endrep
    %assign _i 0
    %rep 32
    PK_MUL_F32           (VPB + 2 * _i), (VR + 2 * _i), (VI + 2)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 32
    PK_MUL_F32           (VPB + 2 * _i), (VPB + 2 * _i), (VNW + 2 * _i)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 32
    G1250_V_CVT_PK_BF16_F32 (VA + _i), R_VSRC(VPB + 2 * _i), R_VSRC(VPB + 2 * _i + 1)
    %assign _i _i + 1
    %endrep
    WAIT_VA_VDST
    %assign _j 0
    %rep 8
    G1250_GLOBAL_STORE_B128 1, (VA + 4 * _j), 80, (512 * _j)
    %assign _j _j + 1
    %endrep
    STAMP 6
    STAMP_OUT
    R4_S_ENDPGM

    LAMP_ERR_EXITS       AR_ERR_ID, 36, 2, 40, 41

    times 256 dd 0xBF800000
