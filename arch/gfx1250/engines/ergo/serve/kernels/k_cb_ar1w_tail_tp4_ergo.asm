; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ergo/serve/kernels/k_cb_ar1w_tail_tp4_ergo.asm
; One-hop 4-GPU all-reduce + sub-layer tail for small steps, 32 independent waves a row (dim 8192).
; Same job and kernarg as k_cb_ar_tail_tp4_ergo with AR_HOPS=1:
;
;   br       = sum over ranks 0..3 of the BF16 partials  (F32, rank order, same value on every GPU)
;   br      += addend[m]                                 (optional: normed shared-expert rows)
;   res[m]   = rc * res[m] + inv * pb * br               (in place; pb = post_w * bc, inv = 1 / rms(br))
;   out[m]   = bf16_rne(res[m] / rms(res[m]) * next_w)
;
; Why: with one workgroup a row a 42-row step ran on 42 of the 256 CUs, and a CU loads only ~33 B a clock:
; the 5 norm / residual vectors of a row (160 KB) and the peers' partials (48 KB) took most of the time.
; Here a wave owns 256 columns of one row, so the loads spread over the whole GPU. No LDS, no barrier.
;
; Both norms need sums over the row. They come from one exchange: every wave forms, over its columns,
;   S0 = sum br^2,  S1 = sum rr^2,  S2 = sum rr * q,  S3 = sum q^2      (rr = rc * res, q = pb * br)
; writes them to its slot of the row and reads all 32 slots of the row. Then
;   inv = rsqrt(S0 / 8192 + 1e-12),  |res|^2 = S1 + 2 inv S2 + inv^2 S3,  inv2 = rsqrt(|res|^2 / 8192 + 1e-12)
; The reduction order is fixed, so all waves of all GPUs get the same bits.
;
; Exchange slots: own RS inbox, [slot][own rank << 24] (nobody pushes there), row m at m * 1 KiB, wave j at
; j * 32: (S0, tag) (S1, tag) (S2, tag) (S3, tag), tag = the dispatch's epoch (kernarg). Every 8-byte piece
; carries the tag, so a reader never mixes old and new values. Slots are not cleared: 32 waves read each.
; Inbox protocol (0x8000 sentinel, self-clearing) as in k_cb_ar_tail_tp4_ergo.
;
; AR_NORM build: res_io[m] (f32) = br / rms(br) * post_w only (the shared expert's output norm).
;
; Kernarg (160 B): as k_cb_ar_tail_tp4_ergo; +0x5C = epoch (a new non-zero u32 every dispatch), +0x68 unused.
; Launch: block_x = 32, grid_x = M * 32 * 32, lds 0
; ============================================================================
bits 64
%include "gfx1250_ext.inc"
%include "../../muse_spark/serving/kernels/lamp_err.inc"

%ifdef AR_NORM
%define AR_ERR_ID 11
%else
%define AR_ERR_ID 10
%endif

%define WAIT_VA_VDST    G1250_S_WAIT_ALU 0x0f9f
%define WAIT_VM_VSRC    G1250_S_WAIT_ALU 0xff83
%define LAMP_MEM_MOD    0x003C0000

%macro LD128S 4 ; vdst, vaddr, saddr, offset (scope SYS)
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
%macro IF_PEER 2 ; r, label: skip to label if r is me
    R4_S_CMP_EQ_U32      36, R_IMM(%1)
    R4_S_CBRANCH_SCC1    %2
%endmacro
%macro IF_SELF 2 ; r, label: skip to label unless r is me
    R4_S_CMP_EQ_U32      36, R_IMM(%1)
    R4_S_CBRANCH_SCC0    %2
%endmacro
%macro STAMP 1 ; -DPROF: shader cycle counter -> s[88 + n], stored at the end to kernarg +0xA0 [tgid][16]
%ifdef PROF
    dd (0xBE800600 | (70 << 16))                    ; s_get_shader_cycles_u64 s[70:71]
    R4_S_MOV_B32         (88 + (%1)), 70
%endif
%endmacro
%ifdef PROF
%define AR_KARG 176
%else
%define AR_KARG 160
%endif

; ---- registers (names: see the kernarg above) ----------------------------------
; s[0:1] kernarg, s2 tgid, s3 wave j, s4 row m, s5 addend given, s10 / s15 permlanex16 selectors
; s11 0x80000000, s12 0xFFFF0000
; s[16+2r] push base of peer r's inbox row, s[24+2r] base of the row's partial of rank r in my inbox
; s[32:33] local row, s[34:35] res row, s36 rank, s37 M, s38 rs_slot, s39 epoch, s41 spin, s[42:43] my inbox
; s[46:47] exchange slots of the row, s57 spin counter, s58 / s59 scratch, s[60:61] scratch, s[64:65] lamp_err
; s68 / s69 (lamp_err), s[72:79] post_w, bc, rc, next_w, s[80:81] out row, s[82:83] addend row
%define S_XLO   10
%define S_XHI   15
%define S_SIGN  11
%define S_HI    12
; v0 lane, v1 = 512 j + 16 lane (BF16 columns), v2 = 1024 j + 32 lane (F32 columns), v3 = 32 lane
%define VS      4           ; v[4:7] sentinel
%define VT      8           ; v[8:15] scratch
%define VV      16          ; v[16:31] partials of ranks 0..3 (4 each)
%define VB      32          ; br (8)
%define VR      40          ; residual -> rr = rc * res (8)
%define VPB     48          ; post_w -> pb (8)
%define VRC     56          ; rc (8)
%define VNW     64          ; next_w (8)
%define VAD     72          ; addend (8)
%define VQ      80          ; q = pb * br (8)
%define VSM     88          ; v[88:95] exchange record: S0, tag, S1, tag, S2, tag, S3, tag
%define VI      96          ; v[96:97] inv, v[98:99] inv2
%define VO      100         ; own partial (4)

%macro LD_COL8 2 ; vdst, saddr: 8 floats at v2
    R4_GLOBAL_LOAD_B128  (%1),       2, (%2), 0
    R4_GLOBAL_LOAD_B128  ((%1) + 4), 2, (%2), 16
%endmacro
; sum over the wave's lanes, in every lane, of the four values v[%1], v[%1 + 2], v[%1 + 4], v[%1 + 6]
%macro RED4 1
    %assign _k 0
    %rep 4
    R4_V_ADD_F32_DPP     ((%1) + 2 * _k), ((%1) + 2 * _k), ((%1) + 2 * _k), 0x00B1    ; xor 1
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep 4
    R4_V_ADD_F32_DPP     ((%1) + 2 * _k), ((%1) + 2 * _k), ((%1) + 2 * _k), 0x004E    ; xor 2
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep 4
    R4_V_ADD_F32_DPP     ((%1) + 2 * _k), ((%1) + 2 * _k), ((%1) + 2 * _k), 0x0164    ; xor 4
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep 4
    R4_V_ADD_F32_DPP     ((%1) + 2 * _k), ((%1) + 2 * _k), ((%1) + 2 * _k), 0x0168    ; xor 8
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep 4
    X16                  (VT + _k), ((%1) + 2 * _k)
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep 4
    R4_V_ADD_F32_E32     ((%1) + 2 * _k), R_VSRC((%1) + 2 * _k), (VT + _k)
    %assign _k _k + 1
    %endrep
%endmacro
; v%1 = sum over the 8 columns of v[%2 ..] * v[%3 ..] (scratch pair v%1, v%1 + 1)
%macro DOT8 3
    PK_MUL_F32           (%1), (%2), (%3)
    PK_FMA_F32           (%1), ((%2) + 2), ((%3) + 2), (%1)
    PK_FMA_F32           (%1), ((%2) + 4), ((%3) + 4), (%1)
    PK_FMA_F32           (%1), ((%2) + 6), ((%3) + 6), (%1)
    R4_V_ADD_F32_E32     (%1), R_VSRC(%1), ((%1) + 1)
%endmacro

; ---- code --------------------------------------------------------------------
G1250_KERNEL_DESC_FULL 0, 0, AR_KARG, 0xe00f0007, 0x00000084, 0x00000100, 0x0408, 0x0000

    R4_S_MOV_B32         2, S_TTMP9
    STAMP 0
    R4_S_LOAD_B256       16, 0, 0x00                ; rs_inbox[0..3]
    R4_S_LOAD_B128       32, 0, 0x40                ; local_in, res_io
    R4_S_LOAD_B128       36, 0, 0x50                ; rank, M, rs_slot, epoch
    LAMP_ERR_LOAD_PTR    0x60
    R4_S_LOAD_B64        40, 0, 0x68                ; -, spin
    R4_S_LOAD_B256       72, 0, 0x70                ; post_w, bc, rc, next_w
    R4_S_LOAD_B128       80, 0, 0x90                ; out_bf16, addend
    R4_S_LSHR_B32        4, 2, R_IMM(5)             ; row m
    R4_S_AND_B32         3, 2, R_IMM(31)            ; wave j
    R4_V_AND_B32_E32     0, R_IMM(31), 0
    R4_S_LSHL_B32        58, 3, R_IMM(9)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    R4_V_ADD_NC_U32_E32  1, 58, 1                   ; 512 j + 16 lane
    R4_S_LSHL_B32        58, 3, R_IMM(10)
    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 0             ; 32 lane
    R4_V_ADD_NC_U32_E32  2, 58, 3                   ; 1024 j + 32 lane
    %assign _i 0
    %rep 4
    R4_V_MOV_B32_LIT     (VS + _i), 0x80008000
    %assign _i _i + 1
    %endrep
    R4_S_MOV_B32_LIT     S_SIGN, 0x80000000
    R4_S_MOV_B32_LIT     S_HI,   0xFFFF0000
    R4_S_MOV_B32_LIT     S_XLO,  0x76543210
    R4_S_MOV_B32_LIT     S_XHI,  0xFEDCBA98
    R4_S_LSHL_B32        60, 4, R_IMM(14)           ; m * 16 KiB
    R4_S_LSHL_B32        61, 4, R_IMM(15)           ; m * 32 KiB
    R4_S_WAIT_KMCNT      0
    STAMP 1

    R4_S_CMP_LT_U32      4, 37
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:
    SADD64               32, 32, 60                 ; my partial of the row
    WAIT_VA_VDST                                    ; v1 / v2 (column addresses)
    R4_GLOBAL_LOAD_B128  VO, 1, 32, 0
    ; the norm weights and the residual, all independent of the wire
    LD_COL8              VPB, 72                    ; post_w
    SADD64               34, 34, 61                 ; res row
%ifndef AR_NORM
    LD_COL8              VQ, 74                     ; bc
    LD_COL8              VRC, 76
    LD_COL8              VNW, 78
    LD_COL8              VR, 34
    R4_S_OR_B32          5, 82, 83                  ; addend given?
    SADD64               82, 82, 61
    R4_S_CMP_EQ_U32      5, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ld_ok
    LD_COL8              VAD, 82
.ld_ok:
    SADD64               80, 80, 60                 ; out row
%endif
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC0    .spin_ok
    R4_S_MOV_B32_LIT     41, 0x04000000
.spin_ok:
    ; my inbox = rs_inbox[rank]: row bases of the four ranks' slots
    %assign _r 0
    %rep 4
    IF_SELF              _r, .own_%[_r]
    R4_S_MOV_B32         42, (16 + 2 * _r)
    R4_S_MOV_B32         43, (17 + 2 * _r)
.own_%[_r]:
    %assign _r _r + 1
    %endrep
    R4_S_ADD_CO_U32      58, 60, 38                 ; rs_slot + m * 16 KiB
    SADD64               42, 42, 38                 ; my inbox + slot
    %assign _r 0
    %rep 4
    R4_S_MOV_B32_LIT     59, (_r << 24)
    R4_S_ADD_CO_U32      59, 59, 60
    SADD64               (24 + 2 * _r), 42, 59
    %assign _r _r + 1
    %endrep
    R4_S_LSHL_B32        59, 36, R_IMM(24)
    R4_S_ADD_CO_U32      58, 58, 59                 ; + (rank << 24)
    %assign _r 0
    %rep 4
    SADD64               (16 + 2 * _r), (16 + 2 * _r), 58
    %assign _r _r + 1
    %endrep
    R4_S_LSHL_B32        58, 4, R_IMM(10)
    R4_S_ADD_CO_U32      58, 58, 59
    SADD64               46, 42, 58                 ; exchange record of (row, wave 0)

    ; ---- push my columns to the three peers (as soon as my partial is here)
%ifdef AR_NORM
    R4_S_WAIT_LOADCNT    2
%else
    R4_S_WAIT_LOADCNT    10                         ; loads return in order: my partial was the first
%endif
    %assign _i 0
    %rep 4
    PK_SAN_BF16          (VO + _i), (VO + _i)
    %assign _i _i + 1
    %endrep
    WAIT_VA_VDST
    %assign _p 0
    %rep 4
    IF_PEER              _p, .psh_%[_p]
    ST128S               1, VO, (16 + 2 * _p), 0
.psh_%[_p]:
    %assign _p _p + 1
    %endrep
    STAMP 2

    R4_S_WAIT_LOADCNT    0
%ifndef AR_NORM
    %assign _i 0
    %rep 4
    PK_MUL_F32           (VPB + 2 * _i), (VPB + 2 * _i), (VQ + 2 * _i)      ; pb = post_w * bc
    PK_MUL_F32           (VR + 2 * _i), (VR + 2 * _i), (VRC + 2 * _i)       ; rr = rc * res
    %assign _i _i + 1
    %endrep
%endif
    %assign _r 0
    %rep 4
    IF_SELF              _r, .cp_%[_r]
    %assign _i 0
    %rep 4
    R4_V_MOV_B32_E32     (VV + 4 * _r + _i), R_VSRC(VO + _i)
    %assign _i _i + 1
    %endrep
.cp_%[_r]:
    %assign _r _r + 1
    %endrep
    STAMP 3

    ; ---- the peers' columns
    R4_S_MOV_B32         57, 41
.spin_a:
    WAIT_VA_VDST
    %assign _r 0
    %rep 4
    IF_PEER              _r, .pl_%[_r]
    LD128S               (VV + 4 * _r), 1, (24 + 2 * _r), 0
.pl_%[_r]:
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    %assign _i 0
    %rep 4
    PK_MIN_I16           (VT + _i), (VV + _i), (VV + 4 + _i)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 4
    PK_MIN_I16           (VT + 4 + _i), (VV + 8 + _i), (VV + 12 + _i)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 4
    PK_MIN_I16           (VT + _i), (VT + _i), (VT + 4 + _i)
    %assign _i _i + 1
    %endrep
    PK_MIN_I16           (VT + 0), (VT + 0), (VT + 1)
    PK_MIN_I16           (VT + 2), (VT + 2), (VT + 3)
    PK_MIN_I16           (VT + 0), (VT + 0), (VT + 2)
    R4_V_LSHLREV_B32_E32 (VT + 1), R_IMM(16), (VT + 0)
    R4_V_CMP_EQ_U32_E32  S_SIGN, (VT + 1)
    R4_S_MOV_B32         59, S_VCC_LO
    R4_V_AND_B32_E32     (VT + 1), S_HI, (VT + 0)
    R4_V_CMP_EQ_U32_E32  S_SIGN, (VT + 1)
    R4_S_OR_B32          59, 59, S_VCC_LO
    R4_S_CMP_EQ_U32      59, R_IMM(0)
    R4_S_CBRANCH_SCC1    .arrived_a
    R4_S_NOP             7
    R4_S_SUB_CO_U32      57, 57, R_IMM(1)
    LAMP_POLL_TAIL       57, .spin_a
.arrived_a:
    STAMP 4
    %assign _r 0
    %rep 4
    IF_PEER              _r, .cl_%[_r]
    ST128S               1, VS, (24 + 2 * _r), 0
.cl_%[_r]:
    %assign _r _r + 1
    %endrep

    ; br = ((V0 + V1) + V2) + V3 in F32
    %assign _i 0
    %rep 4
    R4_V_LSHLREV_B32_E32 (VB + 2 * _i), R_IMM(16), (VV + _i)
    R4_V_AND_B32_E32     (VB + 2 * _i + 1), S_HI, (VV + _i)
    %assign _i _i + 1
    %endrep
    %assign _r 1
    %rep 3
    %assign _i 0
    %rep 4
    ADDH                 (VB + 2 * _i),     (VV + 4 * _r + _i), 0, (VB + 2 * _i)
    ADDH                 (VB + 2 * _i + 1), (VV + 4 * _r + _i), 1, (VB + 2 * _i + 1)
    %assign _i _i + 1
    %endrep
    %assign _r _r + 1
    %endrep
%ifndef AR_NORM
    R4_S_CMP_EQ_U32      5, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_add
    %assign _i 0
    %rep 4
    PK_ADD_F32           (VB + 2 * _i), (VB + 2 * _i), (VAD + 2 * _i)
    %assign _i _i + 1
    %endrep
.no_add:
    %assign _i 0
    %rep 4
    PK_MUL_F32           (VQ + 2 * _i), (VPB + 2 * _i), (VB + 2 * _i)       ; q = pb * br
    %assign _i _i + 1
    %endrep
%endif

    ; ---- the row's sums: my columns, then the exchange
    DOT8                 (VSM + 0), VB, VB
%ifdef AR_NORM
    R4_V_MOV_B32_E32     (VSM + 2), R_IMM(0)
    R4_V_MOV_B32_E32     (VSM + 4), R_IMM(0)
    R4_V_MOV_B32_E32     (VSM + 6), R_IMM(0)
%else
    DOT8                 (VSM + 2), VR, VR
    DOT8                 (VSM + 4), VR, VQ
    DOT8                 (VSM + 6), VQ, VQ
%endif
    RED4                 VSM
    %assign _k 0
    %rep 4
    R4_V_MOV_B32_E32     (VSM + 2 * _k + 1), 39     ; tag
    %assign _k _k + 1
    %endrep
    R4_S_LSHL_B32        58, 3, R_IMM(5)
    R4_V_MOV_B32_E32     (VT + 4), 58               ; 32 j
    WAIT_VA_VDST
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    ST128S               (VT + 4), VSM, 46, 0
    ST128S               (VT + 4), (VSM + 4), 46, 16
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    WAIT_VM_VSRC
    STAMP 5
    R4_S_MOV_B32         57, 41
.spin_s:
    G1250_S_WAIT_ALU 0x4f9f  ; gfx1250 hazard: va_vdst(4): the check of the poll before
    LD128S               VSM, 3, 46, 0
    LD128S               (VSM + 4), 3, 46, 16
    R4_S_WAIT_LOADCNT    0
    %assign _k 0
    %rep 4
    R4_V_XOR_B32_E32     (VT + _k), 39, (VSM + 2 * _k + 1)
    %assign _k _k + 1
    %endrep
    R4_V_OR_B32_E32      (VT + 0), R_VSRC(VT + 0), (VT + 1)
    R4_V_OR_B32_E32      (VT + 2), R_VSRC(VT + 2), (VT + 3)
    R4_V_OR_B32_E32      (VT + 0), R_VSRC(VT + 0), (VT + 2)
    R4_V_CMP_NE_U32_E32  R_IMM(0), (VT + 0)
    R4_S_CMP_EQ_U32      S_VCC_LO, R_IMM(0)
    R4_S_CBRANCH_SCC1    .arrived_s
    R4_S_NOP             3
    R4_S_SUB_CO_U32      57, 57, R_IMM(1)
    LAMP_POLL_TAIL       57, .spin_s
.arrived_s:
    STAMP 6
    RED4                 VSM
    R4_V_MUL_F32_LIT     VI, 0x39000000, VSM        ; / 8192
    R4_V_ADD_F32_LIT     VI, 0x2B8CBCCC, VI         ; + 1e-12
    R4_V_RSQ_F32_E32     VI, R_VSRC(VI)
    R4_V_MOV_B32_E32     (VI + 1), R_VSRC(VI)
%ifdef AR_NORM
    %assign _i 0
    %rep 4
    PK_MUL_F32           (VB + 2 * _i), (VB + 2 * _i), VI
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 4
    PK_MUL_F32           (VB + 2 * _i), (VB + 2 * _i), (VPB + 2 * _i)
    %assign _i _i + 1
    %endrep
    WAIT_VA_VDST
    G1250_GLOBAL_STORE_B128 2, VB, 34, 0
    G1250_GLOBAL_STORE_B128 2, (VB + 4), 34, 16
%else
    ; |res|^2 = S1 + inv * (2 S2 + inv * S3)
    R4_V_ADD_F32_E32     (VSM + 4), R_VSRC(VSM + 4), (VSM + 4)
    R4_V_MUL_F32_E32     (VT + 0), R_VSRC(VI), (VSM + 6)
    R4_V_ADD_F32_E32     (VT + 0), R_VSRC(VT + 0), (VSM + 4)
    R4_V_MUL_F32_E32     (VT + 0), R_VSRC(VT + 0), VI
    R4_V_ADD_F32_E32     (VT + 0), R_VSRC(VT + 0), (VSM + 2)
    G1250_V_MAXIMUM_F32  (VT + 0), R_IMM(0), R_VSRC(VT + 0), R_IMM(0)    ; rounding can leave it below 0 when the terms cancel
    R4_V_MUL_F32_LIT     (VT + 0), 0x39000000, (VT + 0)
    R4_V_ADD_F32_LIT     (VT + 0), 0x2B8CBCCC, (VT + 0)
    R4_V_RSQ_F32_E32     (VI + 2), R_VSRC(VT + 0)
    R4_V_MOV_B32_E32     (VI + 3), R_VSRC(VI + 2)
    %assign _i 0
    %rep 4
    PK_FMA_F32           (VR + 2 * _i), (VQ + 2 * _i), VI, (VR + 2 * _i)    ; res = rr + inv * q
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
    R4_S_WAIT_STORECNT   0
    STAMP 8
%ifdef PROF
    R4_S_LOAD_B64        104, 0, 0xA0
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        58, 2, R_IMM(6)
    SADD64               104, 104, 58
    WAIT_VM_VSRC
    %assign _i 0
    %rep 12
    R4_V_MOV_B32_E32     (VV + _i), (88 + _i)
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

    times 64 dd 0xBF800000
