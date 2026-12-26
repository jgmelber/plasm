; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; [T pf a+c] post-FFN tail, _pf + a+c build. Generated from k_cb_lamp_ag_postffn_tail_bf16_pf.asm by tailvar_pf/gen_pf.py (Agent T) and built with -DGATE_TAB -DFAST_POLL.
;   a = per-layer gate tables (g60/g61 f32[8192], built once per layer by k_cb_lamp_gate_tables_bf16) replace the per-element res-gate sigmoid/rsq chain;
;       the tables are loaded in 4-element groups (2 groups prefetched before the poll into v96..111, the rest two groups ahead into v96..111 / v8..15), pointers at
;       kernarg +0x50/+0x58 (attn) or +0x58/+0x60 (post-FFN): +0x48 / +0x50 stay the lever-2b ltb flag of the _pf kernel.
;   c = fast sentinel scan (same predicate: any 16-bit half == 0x8000).  Bit-identical outputs and inbox post-state to the _pf tail (T0 harness).
;   Host uses it only where the _pf tail is selected (M <= LTPF_MAX_M). VGPR 128 (unchanged).
%ifndef GATE_TAB
%error "build with -DGATE_TAB -DFAST_POLL"
%endif
%ifndef FAST_POLL
%error "build with -DGATE_TAB -DFAST_POLL"
%endif
; ============================================================================
; serving/kernels/k_cb_lamp_ag_postffn_tail_bf16_pf.asm  [lever 2a: peer-independent loads (post_ffn_w, x_hidden, res_gate_w) issued before the
;   Lamport poll; next_inorm_w issued right after the post-norm; mid-kernel storecnt wait removed. Same values, same math order.
;   VGPR 128: v64..95 x_hidden, v96..111 res_gate_w, v112..127 post_ffn_w then next_inorm_w]
;   Zero-Barrier Lamport 8-GPU BF16 AllGather (1024 -> 8192) + Self-Clear
;     + post_ffn_norm (ZC_INSCALED, eps=1e-8)
;     + ffn_res_gate (in-place x_hidden)
;     + OPTIONAL next-layer input_layernorm (ZC, eps=1e-5) -> out_bf16
;
; Kernarg (96B):
;   +0x00: u64 own_ag_inbox  (ag_inbox[my_rank])
;   +0x08: u64 local_in      (cb_p2p_a[my_rank], bf16[M, 1024])
;   +0x10: u64 x_hidden      (f32[M, 8192], updated in-place)
;   +0x18: u64 out_bf16      (bf16[M, 8192], next layer's ws.x_bf16)
;   +0x20: u64 post_ffn_w    (bf16[8192], ZC_INSCALED)
;   +0x28: u64 res_gate_w    (bf16[8192])
;   +0x30: u64 next_inorm_w  (bf16[8192] or 0 to skip next-layer input_layernorm)
;   +0x38: u32 M             (1..1024)
;   +0x3C: f32 eps_post      (1e-8f)
;   +0x40: f32 eps_next      (1e-5f)
;   +0x44: f32 inv_temp      (1.0 / 0.3 = 3.3333333f)
;   +0x48: u32 my_rank       (0..7)
;   +0x4C: u32 ag_slot_off   (ag_slot << 24)
;   +0x50..+0x5F: u32 _pad[4]
;
; Launch: block_x = 256, grid_x = M * 256, lds_bytes = 32, vgprs = 64
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "kernels/lamp_dbg.inc"

%define LAMP_MEM_MOD 0x003C0000

%macro G1250_GLOBAL_LOAD_B128_SYS 4
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B64 4 ; vaddr, vdata (2 regs), saddr, offset
    dd (0xEE06C000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro PK_MIN_U16 3    ; vdst, vsrc0, vsrc1 : v_pk_min_u16 (VOP3P)
    dd (0xCC0D4000 | ((%1) & 0xFF))
    dd (0x1A000000 | ((256 + (%3)) << 9) | (256 + (%2)))
%endmacro

%macro PACK_2F32_BF16 3 ; vdst, vlo, vhi
    R4_V_LSHRREV_B32_E32 60, R_IMM(16), (%2)
    R4_V_AND_B32_E32     60, R_IMM(1), 60
    R4_V_ADD_NC_U32_E32  61, 30, (%2)
    R4_V_ADD_NC_U32_E32  61, R_VSRC(60), 61
    R4_V_LSHRREV_B32_E32 61, R_IMM(16), 61

    R4_V_LSHRREV_B32_E32 60, R_IMM(16), (%3)
    R4_V_AND_B32_E32     60, R_IMM(1), 60
    R4_V_ADD_NC_U32_E32  (%1), 30, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(60), (%1)
    R4_V_AND_B32_E32     (%1), 31, (%1)
    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 61
%endmacro

%macro WG_REDUCE_SUM_V4 1 ; label_suffix
    R4_WAVE32_SUM_F32    4, 6
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_st_%1
    R4_V_MOV_B32_E32     6, 24
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_DS_STORE_B32      6, 4, 0
    R4_S_WAIT_DSCNT      0
.sk_st_%1:
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_S_BARRIER
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_DS_LOAD_B32       4,  6, 0
    R4_DS_LOAD_B32       7,  6, 4
    R4_DS_LOAD_B32       8,  6, 8
    R4_DS_LOAD_B32       9,  6, 12
    R4_DS_LOAD_B32       10, 6, 16
    R4_DS_LOAD_B32       11, 6, 20
    R4_DS_LOAD_B32       12, 6, 24
    R4_DS_LOAD_B32       13, 6, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  7
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  9
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     12, R_VSRC(12), 13
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  8
    R4_V_ADD_F32_E32     10, R_VSRC(10), 12
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  10
%endmacro

%ifdef GATE_TAB
GFX1250_KERNEL_DESC 256, 112, 32, 128, 0, 0x80
%else
GFX1250_KERNEL_DESC 256, 96, 32, 128, 0, 0x80
%endif
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = m
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=own_ag, s[6:7]=local_in, s[8:9]=x_hidden, s[10:11]=out_bf16
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=post_ffn_w, s[14:15]=res_gate_w, s[16:17]=next_inorm_w, s18=M, s19=eps_post
    R4_S_LOAD_B128       20, 0, 64                  ; s20=eps_next, s21=inv_temp, s22=my_rank, s23=ag_slot_off
    R4_S_LOAD_B32        40, 0, 80                  ; s40 = ltb (lever 2b: own slice arrives via own inbox slot)
%ifdef GATE_TAB
    R4_S_LOAD_B128       52, 0, 88                  ; s[52:53] = g60 table, s[54:55] = g61 table (f32[8192] each; +0x58..+0x67; +0x50 stays the ltb flag)
%endif
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 18
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    R4_V_LSHRREV_B32_E32 6, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 24, 6                    ; s24 = p (0..7)
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 1             ; v2 = lane * 16 (BF16)
    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 1             ; v3 = lane * 32 (F32)

    R4_S_OR_B32          28, 16, 17                 ; s28 = has_next_inorm

    ; Advance pointers
    R4_S_LSHL_B32        25, 2,  R_IMM(11)          ; m * 2048
    R4_S_ADD_CO_U32      6,  6,  25                 ; local_in += m * 2048
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    R4_S_LSHL_B32        26, 2,  R_IMM(15)          ; m * 32768
    R4_S_LSHL_B32        27, 24, R_IMM(12)          ; p * 4096
    R4_S_ADD_CO_U32      26, 26, 27
    R4_S_ADD_CO_U32      8,  8,  26
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    R4_S_LSHL_B32        26, 2,  R_IMM(14)          ; m * 16384
    R4_S_LSHL_B32        27, 24, R_IMM(11)          ; p * 2048
    R4_S_ADD_CO_U32      26, 26, 27
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_ADD_CO_U32      12, 12, 27
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 27
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 27
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)

    R4_S_MOV_B32_LIT     30, 0x00007FFF
    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    R4_S_MOV_B32_LIT     32, 0x39000000             ; 1/8192
    R4_S_MOV_B32_LIT     33, 0xBFB8AA3B             ; -log2(e)
    R4_S_MOV_B32_LIT     34, 0x3A83126F             ; 0.001f
%ifdef FAST_POLL
    R4_S_MOV_B32_LIT     57, 0x80008000
    R4_S_MOV_B32_LIT     58, 0x0000FFFF
%endif
%ifdef GATE_TAB
    R4_S_LSHL_B32        56, 24, R_IMM(12)          ; p * 4096 bytes of f32 table
    R4_S_ADD_CO_U32      52, 52, 56
    R4_S_ADD_CO_CI_U32   53, 53, R_IMM(0)
    R4_S_ADD_CO_U32      54, 54, 56
    R4_S_ADD_CO_CI_U32   55, 55, R_IMM(0)
%endif

    ; --- Prefetch: everything that does not depend on peer data ---
    %assign _c 0
    %rep 4
    R4_GLOBAL_LOAD_B128  (112 + _c*4), 2, 12, (_c * 512)
    R4_GLOBAL_LOAD_B128  (64 + _c*8), 3, 8,  (_c * 1024 + 0)
    R4_GLOBAL_LOAD_B128  (68 + _c*8), 3, 8,  (_c * 1024 + 16)
%ifndef GATE_TAB
    R4_GLOBAL_LOAD_B128  (96 + _c*4), 2, 14, (_c * 512)
%endif
    %assign _c _c + 1
    %endrep
%ifdef GATE_TAB
    ; [pf a] table groups 0,1 prefetched pre-poll into v96..111 (g60[4 el] -> v(base), g61 -> v(base+4))
    R4_GLOBAL_LOAD_B128  96,  3, 52, 0
    R4_GLOBAL_LOAD_B128  100, 3, 54, 0
    R4_GLOBAL_LOAD_B128  104, 3, 52, 16
    R4_GLOBAL_LOAD_B128  108, 3, 54, 16
%endif

    ; --- Phase 1: Load 4x B128 BF16 (local_in or poll own_ag_inbox + self-clear) ---
    R4_S_CMP_EQ_U32      24, 22
    R4_S_CBRANCH_SCC0    .poll_remote
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC0    .poll_remote             ; ltb != 0: poll own slot like a remote peer

    R4_GLOBAL_LOAD_B128  16, 2, 6, 0
    R4_GLOBAL_LOAD_B128  20, 2, 6, 512
    R4_GLOBAL_LOAD_B128  24, 2, 6, 1024
    R4_GLOBAL_LOAD_B128  28, 2, 6, 1536
    R4_S_WAIT_LOADCNT    0
    R4_S_BRANCH          .do_post_norm

.poll_remote:
    R4_S_LSHL_B32        26, 24, R_IMM(22)
    R4_S_ADD_CO_U32      26, 26, 23
    R4_S_ADD_CO_U32      26, 26, 25
    R4_S_ADD_CO_U32      4,  4,  26
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_S_MOV_B32_LIT     35, 0x80000000
    R4_S_MOV_B32_LIT     37, LAMP_SPIN_BOUND

.spin:
    G1250_GLOBAL_LOAD_B128_SYS 16, 2, 4, 0
    G1250_GLOBAL_LOAD_B128_SYS 20, 2, 4, 512
    G1250_GLOBAL_LOAD_B128_SYS 24, 2, 4, 1024
    G1250_GLOBAL_LOAD_B128_SYS 28, 2, 4, 1536
    R4_S_WAIT_LOADCNT    0

%ifdef FAST_POLL
    R4_S_MOV_B32         38, R_IMM(0)
    ; fast scan: t_d = x_d ^ 0x80008000; per-16-bit-lane unsigned min over the 16 dwords; any lane-half == 0 <=> some half was the sentinel 0x8000
    R4_V_XOR_B32_E32     61, 57, 16
    %assign _d 1
    %rep 15
    R4_V_XOR_B32_E32     60, 57, (16 + _d)
    PK_MIN_U16           61, 61, 60
    %assign _d _d + 1
    %endrep
    R4_V_AND_B32_E32     60, 58, 61
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 60
    R4_S_OR_B32          38, 38, S_VCC_LO
    R4_V_LSHRREV_B32_E32 60, R_IMM(16), 61
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 60
    R4_S_OR_B32          38, 38, S_VCC_LO
%else
    R4_S_MOV_B32         38, R_IMM(0)
    %assign _d 0
    %rep 16
    R4_V_LSHLREV_B32_E32 60, R_IMM(16), (16 + _d)
    R4_V_CMP_EQ_U32_E32  35, 60
    R4_S_OR_B32          38, 38, S_VCC_LO
    R4_V_AND_B32_E32     60, 31, (16 + _d)
    R4_V_CMP_EQ_U32_E32  35, 60
    R4_S_OR_B32          38, 38, S_VCC_LO
    %assign _d _d + 1
    %endrep
%endif
    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC0    .delay

    R4_V_MOV_B32_LIT     56, 0x80008000
    R4_V_MOV_B32_LIT     57, 0x80008000
    R4_V_MOV_B32_LIT     58, 0x80008000
    R4_V_MOV_B32_LIT     59, 0x80008000
    G1250_GLOBAL_STORE_B128_SYS 2, 56, 4, 0
    G1250_GLOBAL_STORE_B128_SYS 2, 56, 4, 512
    G1250_GLOBAL_STORE_B128_SYS 2, 56, 4, 1024
    G1250_GLOBAL_STORE_B128_SYS 2, 56, 4, 1536
    R4_S_BRANCH          .do_post_norm

.delay:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_EQ_U32      37, R_IMM(0)
    R4_S_CBRANCH_SCC0    .spin
    LAMP_DBG_TIMEOUT 92, 88, 24, 23, 2, 4
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.do_post_norm:
    ; Unpack 16 dwords v[16..31] backwards -> 32 F32s in v[16..47]
    %assign _d 15
    %rep 16
    R4_V_AND_B32_E32     (16 + _d*2 + 1), 31, (16 + _d)
    R4_V_LSHLREV_B32_E32 (16 + _d*2 + 0), R_IMM(16), (16 + _d)
    %assign _d _d - 1
    %endrep

    ; Multiply by (1 + post_ffn_w) and compute sum_sq_post into v4 (2x batched B128 loads!)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    %assign _b 0
    %rep 2
    %assign _k 0
    %rep 2
    %assign _c (_b * 2 + _k)
    %assign _j 0
    %rep 8
    %assign _vz (16 + _c*8 + _j)
    %assign _vw (112 + _c*4 + (_j / 2))
    %if (_j & 1) == 0
    R4_V_LSHLREV_B32_E32 60, R_IMM(16), _vw
    %else
    R4_V_AND_B32_E32     60, 31, _vw
    %endif
    R4_V_ADD_F32_E32     60, R_F1, 60
    R4_V_MUL_F32_E32     _vz, R_VSRC(_vz), 60
    R4_V_FMAC_F32_E32    4, R_VSRC(_vz), _vz
    %assign _j _j + 1
    %endrep
    %assign _k _k + 1
    %endrep
    %assign _b _b + 1
    %endrep

    WG_REDUCE_SUM_V4     post
    R4_V_MUL_F32_E32     5, 32, 4
    R4_V_ADD_F32_E32     5, 19, 5
    R4_V_RSQ_F32_E32     5, R_VSRC(5)

    ; next_inorm_w into v112..127 (post_ffn_w regs are dead now); skipped when next_inorm_w == 0
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_nw
    %assign _c 0
    %rep 4
    R4_GLOBAL_LOAD_B128  (112 + _c*4), 2, 16, (_c * 512)
    %assign _c _c + 1
    %endrep
.no_nw:

    ; --- Phase 2: ffn_res_gate + store x_hidden + sum_sq_next ---
    R4_V_MOV_B32_E32     4, R_IMM(0)

    %assign _c 0
    %rep 4

    %assign _j 0
    %rep 8
    %assign _vz (16 + _c*8 + _j)
    %assign _vx (64 + _c*8 + _j)
%ifdef GATE_TAB
    %if (_j == 0) || (_j == 4)
    %assign _kk (_c * 2 + (_j / 4))
    %if _kk >= 2
    %if _kk < 7
    R4_S_WAIT_LOADCNT    2
    %else
    R4_S_WAIT_LOADCNT    0
    %endif
    %endif
    %assign _kn (_kk + 2)
    %if _kn <= 7
    %assign _kb (_kn - 3 * (_kn / 3))
    %assign _kc (_kn / 2)
    %assign _kh (_kn - 2 * (_kn / 2))
    %if _kb == 0
    %assign _d60 96
    %assign _d61 100
    %elif _kb == 1
    %assign _d60 104
    %assign _d61 108
    %else
    %assign _d60 8
    %assign _d61 12
    %endif
    R4_GLOBAL_LOAD_B128  _d60, 3, 52, (_kc * 1024 + _kh * 16)
    R4_GLOBAL_LOAD_B128  _d61, 3, 54, (_kc * 1024 + _kh * 16)
    %endif
    %endif
    %assign _kk (_c * 2 + (_j / 4))
    %assign _kb (_kk - 3 * (_kk / 3))
    %if _kb == 0
    %assign _g60 (96 + (_j & 3))
    %assign _g61 (100 + (_j & 3))
    %elif _kb == 1
    %assign _g60 (104 + (_j & 3))
    %assign _g61 (108 + (_j & 3))
    %else
    %assign _g60 (8 + (_j & 3))
    %assign _g61 (12 + (_j & 3))
    %endif
    R4_V_MUL_F32_E32     _vz, R_VSRC(_vz), 5
    R4_V_MUL_F32_E32     _vx, R_VSRC(_g61), _vx
    R4_V_FMAC_F32_E32    _vx, R_VSRC(_g60), _vz
%else
    %assign _vw (96 + _c*4 + (_j / 2))
    %if (_j & 1) == 0
    R4_V_LSHLREV_B32_E32 60, R_IMM(16), _vw
    %else
    R4_V_AND_B32_E32     60, 31, _vw
    %endif
    R4_V_MUL_F32_E32     60, 21, 60
    R4_V_MUL_F32_E32     60, 33, 60
    R4_V_EXP_F32_E32     60, R_VSRC(60)
    R4_V_ADD_F32_E32     60, R_F1, 60
    R4_V_RCP_F32_E32     60, R_VSRC(60)
    R4_V_MUL_F32_E32     61, R_VSRC(60), 60
    R4_V_SUB_F32_E32     61, R_F1, 61
    R4_V_MAX_NUM_F32_E32 61, 34, 61
    R4_V_RSQ_F32_E32     62, R_VSRC(61)
    R4_V_MUL_F32_E32     61, R_VSRC(61), 62
    R4_V_MUL_F32_E32     _vz, R_VSRC(_vz), 5
    R4_V_MUL_F32_E32     _vx, R_VSRC(61), _vx
    R4_V_FMAC_F32_E32    _vx, R_VSRC(60), _vz
%endif
    R4_V_MOV_B32_E32     _vz, R_VSRC(_vx)
    R4_V_FMAC_F32_E32    4, R_VSRC(_vz), _vz
    %assign _j _j + 1
    %endrep

    G1250_GLOBAL_STORE_B128 3, (16 + _c*8 + 0), 8, (_c * 1024 + 0)
    G1250_GLOBAL_STORE_B128 3, (16 + _c*8 + 4), 8, (_c * 1024 + 16)
    %assign _c _c + 1
    %endrep

    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    R4_S_BARRIER
    WG_REDUCE_SUM_V4     next
    R4_V_MUL_F32_E32     5, 32, 4
    R4_V_ADD_F32_E32     5, 20, 5
    R4_V_RSQ_F32_E32     5, R_VSRC(5)

    R4_S_WAIT_LOADCNT    0
    %assign _b 0
    %rep 2
    %assign _k 0
    %rep 2
    %assign _c (_b * 2 + _k)
    %assign _j 0
    %rep 8
    %assign _vx (16 + _c*8 + _j)
    %assign _vw (112 + _c*4 + (_j / 2))
    %if (_j & 1) == 0
    R4_V_LSHLREV_B32_E32 60, R_IMM(16), _vw
    %else
    R4_V_AND_B32_E32     60, 31, _vw
    %endif
    R4_V_ADD_F32_E32     60, R_F1, 60
    R4_V_MUL_F32_E32     _vx, R_VSRC(_vx), 5
    R4_V_MUL_F32_E32     _vx, R_VSRC(_vx), 60
    %assign _j _j + 1
    %endrep

    PACK_2F32_BF16 48, (16 + _c*8 + 0), (16 + _c*8 + 1)
    PACK_2F32_BF16 49, (16 + _c*8 + 2), (16 + _c*8 + 3)
    PACK_2F32_BF16 50, (16 + _c*8 + 4), (16 + _c*8 + 5)
    PACK_2F32_BF16 51, (16 + _c*8 + 6), (16 + _c*8 + 7)
    ; [A-store] the next dense GEMM's A as two b64 per lane: each instruction writes half of every 128-B line, the pair the whole
    G1250_GLOBAL_STORE_B64 2, 48, 10, (_c * 512)
    G1250_GLOBAL_STORE_B64 2, 50, 10, (_c * 512 + 8)
    %assign _k _k + 1
    %endrep
    %assign _b _b + 1
    %endrep

.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
