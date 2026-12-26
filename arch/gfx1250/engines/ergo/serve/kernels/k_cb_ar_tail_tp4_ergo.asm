; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; ergo/serve/kernels/k_cb_ar_tail_tp4_ergo.asm
; 4-GPU Lamport all-reduce fused with the sub-layer tail that always follows it (dim 8192):
;
;   br       = sum over ranks 0..3 of the BF16 partials  (F32, rank order, same value on every GPU)
;   br      += addend[m]                                 (optional: normed shared-expert rows)
;   res[m]   = bc * post_w * RMSNorm(br) + rc * res[m]   (in place, F32)
;   out[m]   = bf16_rne(RMSNorm(res[m]) * next_w)
;
; Replaces k_cb_lamp_ar1hop_8k_f32_fused_tp4 / k_cb_lamp_ar2_fused_tp4_ergo + k_cb_ergo_norm_accum_rows
; + k_cb_ergo_blend_norm_rows: a workgroup already owns whole rows, so the sums and both row norms stay
; in registers (no F32 sum written and read back, no extra dispatches).
;
; Builds (Makefile): AR_HOPS=1            k_cb_ar1_tail_tp4_ergo   one hop, small steps (one row a workgroup)
;                    AR_HOPS=2            k_cb_ar2_tail_tp4_ergo   two hops (reduce-scatter + all-gather)
;                    AR_HOPS=1|2, AR_NORM k_cb_ar{1,2}_norm_tp4_ergo  out f32 = RMSNorm(br) * post_w only
;
; 256 threads a workgroup; thread t owns columns q * 2048 + 8 t .. + 7 of each quarter q (16 B of BF16).
; Two-hop: workgroup w owns rows w, w + nwg, .. on every GPU, pushes all of them before it polls, and
; waits only for workgroup w of the peers: no cross-workgroup dependency. nwg <= 256 (one a CU).
; The own quarter of the all-gather goes through the GPU's own inbox like the peers' (rank slot of its
; own inbox, otherwise unused).
; Inboxes, slots and the 0x8000 sentinel as in the separate kernels: [slot << 26][rank << 24][row], rows
; of 4 KiB (two-hop) or 16 KiB (one-hop, M <= 1024). A packed signed-16 minimum finds the sentinel
; (0x8000 is the smallest i16); x + 0.0 turns -0.0 into +0.0 so data never equals it.
;
; Kernarg (160 B):
; +0x00 u64 rs_inbox[0..3]      +0x20 u64 ag_inbox[0..3] (two-hop)
; +0x40 u64 local_in  bf16[M, 8192]
; +0x48 u64 res_io    f32[M, 8192]   (AR_NORM: the output)
; +0x50 u32 rank, M, rs_slot_off, ag_slot_off
; +0x60 u64 lamp_err (lamp_err.inc)
; +0x68 u32 nwg, spin limit (0 = 0x04000000)
; +0x70 u64 post_w, bc, rc, next_w  f32[8192]
; +0x90 u64 out_bf16  bf16[M, 8192]
; +0x98 u64 addend    f32[M, 8192] or NULL
; Launch: block_x = 256, grid_x = nwg * 256, lds 128
; ============================================================================
bits 64
%include "gfx1250_ext.inc"
%include "../../muse_spark/serving/kernels/lamp_err.inc"

%ifndef AR_HOPS
%define AR_HOPS 2
%endif
%ifdef AR_NORM
%define AR_ERR_ID (5 + AR_HOPS + 2)
%else
%define AR_ERR_ID (5 + AR_HOPS)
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
%macro ADDH 4 ; vdst = vacc + f32(bf16 half %3 of v%2)      (v_fma_mix_f32_bf16 half * 1.0 + acc)
    dd (0xCC3D0000 | ((%3) << 11) | ((%1) & 0xFF))
    dd (0x08000000 | ((R_VSRC(%4) & 0x1FF) << 18) | (242 << 9) | (R_VSRC(%2) & 0x1FF))
%endmacro
%macro SADD64 3 ; dst (even), src (even), u32 sgpr
    R4_S_ADD_CO_U32      (%1), (%2), (%3)
    R4_S_ADD_CO_CI_U32   ((%1) + 1), ((%2) + 1), R_IMM(0)
%endmacro
%macro IF_PEER 2 ; r, label
    R4_S_CMP_EQ_U32      36, R_IMM(%1)
    R4_S_CBRANCH_SCC1    %2
%endmacro
%macro IF_SELF 2 ; r, label
    R4_S_CMP_EQ_U32      36, R_IMM(%1)
    R4_S_CBRANCH_SCC0    %2
%endmacro

%ifdef PROF
%define AR_KARG 176
%else
%define AR_KARG 160
%endif

; ---- registers (names: see the kernarg above) ----------------------------------
; s[0:1] kernarg, s2 tgid, s9 exec save, s11 0x80000000, s12 0xFFFF0000, s13 0x00010001
; s[16+2r] RS push base of peer r, s[24+2r] AG push base, s[32:33] local_in, s[34:35] res_io
; s36 rank, s37 M, s38 rs_slot, s39 ag_slot, s40 nwg, s41 spin, s[42:43] own RS, s[46:47] own AG
; s[48:49] local row, s[50:51] res row, s[52:53] own RS row, s[54:55] own AG row
; s56 m, s57 spin counter, s58 scratch, s59 not-arrived, s60/61 scratch, s[64:65] lamp_err, s68/69 (lamp_err)
; s[72:79] post_w, bc, rc, next_w, s[80:83] out_bf16, addend, s[84:85] out row, s[86:87] addend row
%define S_SIGN  11
%define S_HI    12
%define S_L016  13
; v0 tid, v1 tid * 16, v2 tid * 32, v3 inbox row + tid * 16, v[4+r] (r << 24) + tid * 16
%define VS      8           ; v[8:11] sentinel
%define VG16    12          ; (tid >> 4) * 4: LDS word of the 16-lane group
%define VZ      13          ; 0
%define VA      16          ; v[16:23] accumulators / scratch
%define VV      24          ; inbox data: one-hop V[r][q] = 24 + 16 r + 4 q, two-hop V[r] = 24 + 4 r
%define VSUM    40          ; two-hop: F32 sum of my reduce-scatter columns (8)
%define VP      48          ; two-hop: its BF16 (4)
%define VADD2   52          ; two-hop: addend (32)
%define VR      88          ; residual (32)
%define VPB     120         ; post_w * bc (32)
%define VRC     152         ; rc (32)
%define VNW     184         ; next_w (32)
%define VB      216         ; br (32): VB + 8 q + j = column q * 2048 + 8 t + j

; 32 floats of an f32[.., 8192] row (offset q * 8 KiB + tid * 32) -> v[%1 .. %1 + 31]
%macro LD_ROW32 2 ; vdst, saddr
    %assign _q 0
    %rep 4
    R4_GLOBAL_LOAD_B128  ((%1) + 8 * _q),     2, (%2), (_q * 8192)
    R4_GLOBAL_LOAD_B128  ((%1) + 8 * _q + 4), 2, (%2), (_q * 8192 + 16)
    %assign _q _q + 1
    %endrep
%endmacro
%macro ST_ROW32 2 ; vsrc, saddr
    %assign _q 0
    %rep 4
    G1250_GLOBAL_STORE_B128 2, ((%1) + 8 * _q),     (%2), (_q * 8192)
    G1250_GLOBAL_STORE_B128 2, ((%1) + 8 * _q + 4), (%2), (_q * 8192 + 16)
    %assign _q _q + 1
    %endrep
%endmacro

; s59 = lanes where one of the %2 dwords at v%1 holds the 0x8000 sentinel. Scratch v[16:19].
%macro CHK_SENT 2 ; vbase, ndwords (multiple of 4)
    %assign _d 0
    %rep 4
    PK_MIN_I16           (VA + _d), ((%1) + _d), ((%1) + 4 + _d)
    %assign _d _d + 1
    %endrep
    %assign _d 8
    %rep ((%2) - 8)
    PK_MIN_I16           (VA + (_d & 3)), (VA + (_d & 3)), ((%1) + _d)
    %assign _d _d + 1
    %endrep
    PK_MIN_I16           (VA + 0), (VA + 0), (VA + 1)
    PK_MIN_I16           (VA + 2), (VA + 2), (VA + 3)
    PK_MIN_I16           (VA + 0), (VA + 0), (VA + 2)
    R4_V_LSHLREV_B32_E32 (VA + 1), R_IMM(16), (VA + 0)
    R4_V_CMP_EQ_U32_E32  S_SIGN, (VA + 1)
    R4_S_MOV_B32         59, S_VCC_LO
    R4_V_AND_B32_E32     (VA + 1), S_HI, (VA + 0)
    R4_V_CMP_EQ_U32_E32  S_SIGN, (VA + 1)
    R4_S_OR_B32          59, 59, S_VCC_LO
%endmacro

; v[16:17] = sum of squares of the 32 floats at v%1 (this lane)
%macro SSQ32 1
    %assign _i 0
    %rep 4
    PK_MUL_F32           (VA + 2 * _i), ((%1) + 2 * _i), ((%1) + 2 * _i)
    %assign _i _i + 1
    %endrep
    %rep 12
    PK_FMA_F32           (VA + 2 * (_i & 3)), ((%1) + 2 * _i), ((%1) + 2 * _i), (VA + 2 * (_i & 3))
    %assign _i _i + 1
    %endrep
    PK_ADD_F32           (VA + 0), (VA + 0), (VA + 2)
    PK_ADD_F32           (VA + 4), (VA + 4), (VA + 6)
    PK_ADD_F32           (VA + 0), (VA + 0), (VA + 4)
%endmacro

; row reduction of v[16:17] -> v[24:25] = rsqrt(sum / 8192 + 1e-12), the same bits in every lane.
; %1 = LDS slot (0 / 64; alternating slots need no second barrier). Clobbers v[16:17], v[24:39].
%macro ROW_RSQ 1
    R4_V_ADD_F32_E32     VA, R_VSRC(VA), (VA + 1)
    R4_V_ADD_F32_DPP     VA, VA, VA, 0x00B1         ; xor 1
    R4_V_ADD_F32_DPP     VA, VA, VA, 0x004E         ; xor 2
    R4_V_ADD_F32_DPP     VA, VA, VA, 0x0164         ; xor 4
    R4_V_ADD_F32_DPP     VA, VA, VA, 0x0168         ; xor 8
    R4_S_MOV_B32         9, S_EXEC_LO
    WAIT_VA_VDST
    R4_S_MOV_B32         S_EXEC_LO, S_L016          ; lanes 0 and 16 publish their 16-lane sums
    R4_DS_STORE_B32      VG16, VA, (%1)
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 9
    R4_S_BARRIER
    %assign _i 0
    %rep 4
    R4_DS_LOAD_B128      (24 + 4 * _i), VZ, ((%1) + 16 * _i)
    %assign _i _i + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    %assign _i 0
    %rep 4
    PK_ADD_F32           (24 + 2 * _i), (24 + 2 * _i), (32 + 2 * _i)
    %assign _i _i + 1
    %endrep
    PK_ADD_F32           24, 24, 28
    PK_ADD_F32           26, 26, 30
    PK_ADD_F32           24, 24, 26
    R4_V_ADD_F32_E32     24, R_VSRC(24), 25
    R4_V_MUL_F32_LIT     24, 0x39000000, 24         ; / 8192
    R4_V_ADD_F32_LIT     24, 0x2B8CBCCC, 24         ; + 1e-12
    R4_V_RSQ_F32_E32     24, R_VSRC(24)
    R4_V_MOV_B32_E32     25, R_VSRC(24)
%endmacro

; the tail of one row: br in v[VB ..], residual loads issued before; writes res row s[50:51], out row s[84:85]
%macro ROW_TAIL 0
    STAMP 5
    SSQ32                VB
    ROW_RSQ              0
    STAMP 6
%ifdef AR_NORM
    %assign _i 0
    %rep 16
    PK_MUL_F32           (VB + 2 * _i), (VB + 2 * _i), 24
    PK_MUL_F32           (VB + 2 * _i), (VB + 2 * _i), (VPB + 2 * _i)
    %assign _i _i + 1
    %endrep
    WAIT_VA_VDST
    ST_ROW32             VB, 50
%else
    %assign _i 0
    %rep 16
    PK_MUL_F32           (VB + 2 * _i), (VB + 2 * _i), 24
    PK_MUL_F32           (VR + 2 * _i), (VR + 2 * _i), (VRC + 2 * _i)
    PK_FMA_F32           (VR + 2 * _i), (VB + 2 * _i), (VPB + 2 * _i), (VR + 2 * _i)
    %assign _i _i + 1
    %endrep
    WAIT_VA_VDST
    ST_ROW32             VR, 50
    STAMP 7
    SSQ32                VR
    ROW_RSQ              64
    STAMP 8
%if AR_HOPS == 1
    R4_S_WAIT_LOADCNT    0                          ; next_w: loaded after the addend, no poll since
%endif
    %assign _i 0
    %rep 16
    PK_MUL_F32           (VB + 2 * _i), (VR + 2 * _i), 24
    PK_MUL_F32           (VB + 2 * _i), (VB + 2 * _i), (VNW + 2 * _i)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 16
    G1250_V_CVT_PK_BF16_F32 (VB + _i), R_VSRC(VB + 2 * _i), R_VSRC(VB + 2 * _i + 1)
    %assign _i _i + 1
    %endrep
    WAIT_VA_VDST
    %assign _q 0
    %rep 4
    G1250_GLOBAL_STORE_B128 1, (VB + 4 * _q), 84, (_q * 4096)
    %assign _q _q + 1
    %endrep
%endif
%endmacro

%macro STAMP 1 ; -DPROF: shader cycle counter -> s[88 + n], stored at the end to kernarg +0xA0 [tgid][16]
%ifdef PROF
    dd (0xBE800600 | (70 << 16))                    ; s_get_shader_cycles_u64 s[70:71]
    R4_S_MOV_B32         (88 + (%1)), 70
%endif
%endmacro

; ---- code --------------------------------------------------------------------
%ifdef AR_NORM
G1250_KERNEL_DESC_FULL 128, 0, AR_KARG, 0xe00f000f, 0x00000084, 0x00000200, 0x0408, 0x0000
%else
G1250_KERNEL_DESC_FULL 128, 0, AR_KARG, 0xe00f000f, 0x00000084, 0x00000300, 0x0408, 0x0000
%endif

    R4_S_MOV_B32         2, S_TTMP9
    STAMP 0
    R4_S_LOAD_B256       16, 0, 0x00                ; rs_inbox[0..3]
%if AR_HOPS == 2
    R4_S_LOAD_B256       24, 0, 0x20                ; ag_inbox[0..3]
%endif
    R4_S_LOAD_B128       32, 0, 0x40                ; local_in, res_io
    R4_S_LOAD_B128       36, 0, 0x50                ; rank, M, rs_slot, ag_slot
    LAMP_ERR_LOAD_PTR    0x60
    R4_S_LOAD_B64        40, 0, 0x68                ; nwg, spin
    R4_S_LOAD_B256       72, 0, 0x70                ; post_w, bc, rc, next_w
    R4_S_LOAD_B128       80, 0, 0x90                ; out_bf16, addend
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 0             ; v2 = tid * 32
    R4_V_LSHRREV_B32_E32 VG16, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 VG16, R_IMM(2), VG16       ; (tid >> 4) * 4
    R4_V_MOV_B32_E32     VZ, R_IMM(0)
    %assign _i 0
    %rep 4
    R4_V_MOV_B32_LIT     (VS + _i), 0x80008000
    %assign _i _i + 1
    %endrep
    R4_S_MOV_B32_LIT     S_SIGN, 0x80000000
    R4_S_MOV_B32_LIT     S_HI,   0xFFFF0000
    R4_S_MOV_B32_LIT     S_L016, 0x00010001
    R4_S_WAIT_KMCNT      0
    STAMP 1

    R4_S_CMP_LT_U32      2, 37
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC0    .spin_ok
    R4_S_MOV_B32_LIT     41, 0x04000000
.spin_ok:
    R4_S_LSHL_B32        58, 36, R_IMM(3)
    SADD64               44, 0, 58
    R4_S_LOAD_B64        42, 44, 0x00               ; own RS inbox
%if AR_HOPS == 2
    R4_S_LOAD_B64        46, 44, 0x20               ; own AG inbox
%endif
    R4_S_LSHL_B32        60, 36, R_IMM(24)
%if AR_HOPS == 2
    R4_S_ADD_CO_U32      61, 60, 39                 ; ag_slot + (rank << 24)
%endif
    R4_S_ADD_CO_U32      60, 60, 38                 ; rs_slot + (rank << 24)
    %assign _r 0
    %rep 4
    SADD64               (16 + 2 * _r), (16 + 2 * _r), 60
%if AR_HOPS == 2
    SADD64               (24 + 2 * _r), (24 + 2 * _r), 61
%endif
    R4_S_MOV_B32_LIT     58, (_r << 24)
    R4_V_ADD_NC_U32_E32  (4 + _r), 58, 1            ; v[4+r] = (r << 24) + tid * 16
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_KMCNT      0
    R4_S_ADD_CO_U32      42, 42, 38
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)
%if AR_HOPS == 2
    R4_S_ADD_CO_U32      46, 46, 39
    R4_S_ADD_CO_CI_U32   47, 47, R_IMM(0)
%endif

%if AR_HOPS == 1
; ============================================================================
; One hop: row m = tgid. Push my whole partial to the 3 peers, sum the 4 partials here.
; ============================================================================
    R4_S_LSHL_B32        58, 2, R_IMM(14)
    SADD64               48, 32, 58                 ; local_in + m * 16K
    SADD64               52, 42, 58                 ; own RS + m * 16K
    R4_V_ADD_NC_U32_E32  3, 58, 1                   ; m * 16K + tid * 16
    SADD64               84, 80, 58                 ; out row
    R4_S_LSHL_B32        58, 2, R_IMM(15)
    SADD64               50, 34, 58                 ; res row
    SADD64               86, 82, 58                 ; addend row
    WAIT_VA_VDST
    %assign _r 0
    %rep 4
    IF_SELF              _r, .own_sk_%[_r]
    %assign _q 0
    %rep 4
    R4_GLOBAL_LOAD_B128  (VV + 16 * _r + 4 * _q), 1, 48, (_q * 4096)
    %assign _q _q + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    %assign _i 0
    %rep 16
    PK_SAN_BF16          (VV + 16 * _r + _i), (VV + 16 * _r + _i)
    %assign _i _i + 1
    %endrep
    WAIT_VA_VDST
    %assign _p 0
    %rep 4
    %if _p != _r
    %assign _q 0
    %rep 4
    ST128S               3, (VV + 16 * _r + 4 * _q), (16 + 2 * _p), (_q * 4096)
    %assign _q _q + 1
    %endrep
    %endif
    %assign _p _p + 1
    %endrep
.own_sk_%[_r]:
    %assign _r _r + 1
    %endrep

    STAMP 2
    ; the norm weights and the residual row arrive while the partials are on the wire
    LD_ROW32             VPB, 72                    ; post_w
%ifndef AR_NORM
    LD_ROW32             VB, 74                     ; bc (scratch: br is formed after the poll)
    LD_ROW32             VRC, 76
    LD_ROW32             VR, 50
    R4_S_OR_B32          58, 82, 83
    R4_S_CMP_EQ_U32      58, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ld_nw
    LD_ROW32             VNW, 86                    ; addend first, next_w after the sum
    R4_S_BRANCH          .ld_done
.ld_nw:
    LD_ROW32             VNW, 78
.ld_done:
    R4_S_WAIT_LOADCNT    0
    %assign _i 0
    %rep 16
    PK_MUL_F32           (VPB + 2 * _i), (VPB + 2 * _i), (VB + 2 * _i)
    %assign _i _i + 1
    %endrep
%endif

    STAMP 3
    R4_S_MOV_B32         57, 41
.spin_a:
    WAIT_VA_VDST                                    ; the check of the poll before still reads these VGPRs
    %assign _r 0
    %rep 4
    IF_PEER              _r, .pl_sk_%[_r]
    %assign _q 0
    %rep 4
    LD128S               (VV + 16 * _r + 4 * _q), (4 + _r), 52, (_q * 4096)
    %assign _q _q + 1
    %endrep
.pl_sk_%[_r]:
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    CHK_SENT             VV, 64
    R4_S_CMP_EQ_U32      59, R_IMM(0)
    R4_S_CBRANCH_SCC1    .arrived_a
    R4_S_NOP             15
    R4_S_SUB_CO_U32      57, 57, R_IMM(1)
    LAMP_POLL_TAIL       57, .spin_a
.arrived_a:
    STAMP 4
    %assign _r 0
    %rep 4
    IF_PEER              _r, .cl_sk_%[_r]
    %assign _q 0
    %rep 4
    ST128S               (4 + _r), VS, 52, (_q * 4096)
    %assign _q _q + 1
    %endrep
.cl_sk_%[_r]:
    %assign _r _r + 1
    %endrep

    ; br = ((V0 + V1) + V2) + V3 in F32
    %assign _i 0
    %rep 16
    R4_V_LSHLREV_B32_E32 (VB + 2 * _i), R_IMM(16), (VV + _i)
    R4_V_AND_B32_E32     (VB + 2 * _i + 1), S_HI, (VV + _i)
    %assign _i _i + 1
    %endrep
    %assign _r 1
    %rep 3
    %assign _i 0
    %rep 16
    ADDH                 (VB + 2 * _i),     (VV + 16 * _r + _i), 0, (VB + 2 * _i)
    ADDH                 (VB + 2 * _i + 1), (VV + 16 * _r + _i), 1, (VB + 2 * _i + 1)
    %assign _i _i + 1
    %endrep
    %assign _r _r + 1
    %endrep
%ifndef AR_NORM
    R4_S_OR_B32          58, 82, 83
    R4_S_CMP_EQ_U32      58, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_add
    %assign _i 0
    %rep 16
    PK_ADD_F32           (VB + 2 * _i), (VB + 2 * _i), (VNW + 2 * _i)
    %assign _i _i + 1
    %endrep
    WAIT_VA_VDST
    LD_ROW32             VNW, 78                    ; used after the second reduction
.no_add:
%endif
    ROW_TAIL

%else
; ============================================================================
; Two hops: rows w, w + nwg, ..: push every row's quarters, reduce mine and push the sums, gather + tail
; ============================================================================
%macro ROW_BASES 0
    R4_S_LSHL_B32        58, 56, R_IMM(14)
    SADD64               48, 32, 58                 ; local_in + m * 16K
    SADD64               84, 80, 58                 ; out row
    R4_S_LSHL_B32        58, 56, R_IMM(15)
    SADD64               50, 34, 58                 ; res row
    SADD64               86, 82, 58                 ; addend row
    R4_S_LSHL_B32        58, 56, R_IMM(12)
    SADD64               52, 42, 58                 ; own RS + m * 4K
    SADD64               54, 46, 58                 ; own AG + m * 4K
    WAIT_VM_VSRC                                    ; earlier stores have read v3
    R4_V_ADD_NC_U32_E32  3, 58, 1                   ; m * 4K + tid * 16
    WAIT_VA_VDST
%endmacro
%macro NEXT_ROW 1
    R4_S_ADD_CO_U32      56, 56, 40
    R4_S_CMP_LT_U32      56, 37
    R4_S_CBRANCH_SCC1    %1
%endmacro

    ; ---- A: push quarter r of my partial to peer r
    R4_S_MOV_B32         56, 2
.a_row:
    ROW_BASES
    %assign _r 0
    %rep 4
    IF_PEER              _r, .a_ld_sk_%[_r]
    R4_GLOBAL_LOAD_B128  (VV + 4 * _r), 1, 48, (_r * 4096)
.a_ld_sk_%[_r]:
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    %assign _i 0
    %rep 16
    PK_SAN_BF16          (VV + _i), (VV + _i)
    %assign _i _i + 1
    %endrep
    WAIT_VA_VDST
    %assign _r 0
    %rep 4
    IF_PEER              _r, .a_st_sk_%[_r]
    ST128S               3, (VV + 4 * _r), (16 + 2 * _r), 0
.a_st_sk_%[_r]:
    %assign _r _r + 1
    %endrep
    WAIT_VM_VSRC
    NEXT_ROW             .a_row

    STAMP 2
    ; norm weights, while the first hop is on the wire (kept for all rows)
    LD_ROW32             VPB, 72                    ; post_w
%ifndef AR_NORM
    LD_ROW32             VNW, 74                    ; bc (scratch)
%endif

    ; ---- B: reduce my quarter in rank order, round to BF16, push it to every AG inbox (mine too)
    R4_S_MOV_B32         56, 2
.b_row:
    ROW_BASES
    R4_S_MOV_B32         57, 41
.spin_b:
    G1250_S_WAIT_ALU 0x7f9f  ; gfx1250 hazard: va_vdst(7): VALU of the row before still reads these VGPRs
    %assign _r 0
    %rep 4
    IF_PEER              _r, .b_own_%[_r]
    LD128S               (VV + 4 * _r), (4 + _r), 52, 0
    R4_S_BRANCH          .b_nx_%[_r]
.b_own_%[_r]:
    R4_GLOBAL_LOAD_B128  (VV + 4 * _r), 1, 48, (_r * 4096)
.b_nx_%[_r]:
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    %assign _r 0                                    ; my own partial may hold -0.0: sanitize before the check
    %rep 4
    IF_SELF              _r, .b_sn_%[_r]
    %assign _i 0
    %rep 4
    PK_SAN_BF16          (VV + 4 * _r + _i), (VV + 4 * _r + _i)
    %assign _i _i + 1
    %endrep
.b_sn_%[_r]:
    %assign _r _r + 1
    %endrep
    CHK_SENT             VV, 16
    R4_S_CMP_EQ_U32      59, R_IMM(0)
    R4_S_CBRANCH_SCC1    .arrived_b
    R4_S_NOP             15
    R4_S_SUB_CO_U32      57, 57, R_IMM(1)
    LAMP_POLL_TAIL       57, .spin_b
.arrived_b:
    STAMP 3
    %assign _r 0
    %rep 4
    IF_PEER              _r, .b_cl_%[_r]
    ST128S               (4 + _r), VS, 52, 0
.b_cl_%[_r]:
    %assign _r _r + 1
    %endrep
    %assign _i 0
    %rep 4
    R4_V_LSHLREV_B32_E32 (VSUM + 2 * _i), R_IMM(16), (VV + _i)
    R4_V_AND_B32_E32     (VSUM + 2 * _i + 1), S_HI, (VV + _i)
    %assign _i _i + 1
    %endrep
    %assign _r 1
    %rep 3
    %assign _i 0
    %rep 4
    ADDH                 (VSUM + 2 * _i),     (VV + 4 * _r + _i), 0, (VSUM + 2 * _i)
    ADDH                 (VSUM + 2 * _i + 1), (VV + 4 * _r + _i), 1, (VSUM + 2 * _i + 1)
    %assign _i _i + 1
    %endrep
    %assign _r _r + 1
    %endrep
    %assign _i 0
    %rep 4
    G1250_V_CVT_PK_BF16_F32 (VP + _i), R_VSRC(VSUM + 2 * _i), R_VSRC(VSUM + 2 * _i + 1)
    PK_SAN_BF16          (VP + _i), (VP + _i)
    %assign _i _i + 1
    %endrep
    WAIT_VA_VDST
    %assign _r 0
    %rep 4
    ST128S               3, VP, (24 + 2 * _r), 0
    %assign _r _r + 1
    %endrep
    WAIT_VM_VSRC
    NEXT_ROW             .b_row

%ifndef AR_NORM
    %assign _i 0                                    ; post_w * bc, then next_w and rc
    %rep 16
    PK_MUL_F32           (VPB + 2 * _i), (VPB + 2 * _i), (VNW + 2 * _i)
    %assign _i _i + 1
    %endrep
    WAIT_VA_VDST
    LD_ROW32             VRC, 76
    LD_ROW32             VNW, 78
%endif

    ; ---- C: gather the 4 quarters of the sum, then the row's tail
    R4_S_MOV_B32         56, 2
.c_row:
    ROW_BASES
%ifndef AR_NORM
    LD_ROW32             VR, 50
    R4_S_OR_B32          58, 82, 83
    R4_S_CMP_EQ_U32      58, R_IMM(0)
    R4_S_CBRANCH_SCC1    .c_ld_ok
    LD_ROW32             VADD2, 86
.c_ld_ok:
%endif
    R4_S_MOV_B32         57, 41
.spin_c:
    G1250_S_WAIT_ALU 0x7f9f  ; gfx1250 hazard: va_vdst(7): VALU of the row before still reads these VGPRs
    %assign _r 0
    %rep 4
    LD128S               (VV + 4 * _r), (4 + _r), 54, 0
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    CHK_SENT             VV, 16
    R4_S_CMP_EQ_U32      59, R_IMM(0)
    R4_S_CBRANCH_SCC1    .arrived_c
    R4_S_NOP             15
    R4_S_SUB_CO_U32      57, 57, R_IMM(1)
    LAMP_POLL_TAIL       57, .spin_c
.arrived_c:
    STAMP 4
    %assign _r 0
    %rep 4
    ST128S               (4 + _r), VS, 54, 0
    %assign _r _r + 1
    %endrep
    WAIT_VM_VSRC                                    ; the last row's out stores have read v[VB ..]
    %assign _i 0
    %rep 16
    R4_V_LSHLREV_B32_E32 (VB + 2 * _i), R_IMM(16), (VV + _i)
    R4_V_AND_B32_E32     (VB + 2 * _i + 1), S_HI, (VV + _i)
    %assign _i _i + 1
    %endrep
%ifndef AR_NORM
    R4_S_OR_B32          58, 82, 83
    R4_S_CMP_EQ_U32      58, R_IMM(0)
    R4_S_CBRANCH_SCC1    .c_no_add
    %assign _i 0
    %rep 16
    PK_ADD_F32           (VB + 2 * _i), (VB + 2 * _i), (VADD2 + 2 * _i)
    %assign _i _i + 1
    %endrep
.c_no_add:
%endif
    ROW_TAIL
    WAIT_VM_VSRC
%ifdef AR_NORM
    R4_S_BARRIER                                    ; one LDS slot only: every wave has read it before the next row's sums
%endif
    NEXT_ROW             .c_row
%endif

    STAMP 9
    R4_S_WAIT_STORECNT   0
    STAMP 10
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
    WAIT_VA_VDST
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_CBRANCH_VCCZ    .prof_end
    %assign _i 0
    %rep 3
    G1250_GLOBAL_STORE_B128 VZ, (VV + 4 * _i), 104, (16 * _i)
    %assign _i _i + 1
    %endrep
    R4_S_WAIT_STORECNT   0
.prof_end:
%endif
    R4_S_ENDPGM

    LAMP_ERR_EXITS       AR_ERR_ID, 36, 2, 40, 41

    times 256 dd 0xBF800000
