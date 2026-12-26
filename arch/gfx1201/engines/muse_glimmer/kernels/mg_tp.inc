; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_glimmer/kernels/mg_tp.inc - per-rank geometry for tensor-parallel builds
;
; Default (no MG_TP): the single-GPU Muse Glimmer shapes (32 Q heads, 2 KV
; heads, FFN 19968). With -DMG_TP=2/4/8 each rank holds 32/TP Q heads, one KV
; head (duplicated at TP4/TP8) and ceil(78/TP) FFN superblocks (zero padded):
;   qkvg row = [Q (NQ*128) | K 128 | V 128 | Gate (NQ*128)] F32
; ============================================================================
%ifdef MG_TP
%if MG_TP == 1
%define MG_LNQ          32
%define MG_LNKV         2
%define MG_L_FF_SB      78
%elif MG_TP == 2
%define MG_LNQ          16
%define MG_LNKV         1
%define MG_L_FF_SB      39
%elif MG_TP == 4
%define MG_LNQ          8
%define MG_LNKV         1
%define MG_L_FF_SB      20
%elif MG_TP == 8
%define MG_LNQ          4
%define MG_LNKV         1
%define MG_L_FF_SB      10
%else
%fatal "MG_TP must be 1, 2, 4 or 8"
%endif
%else
%define MG_LNQ          32
%define MG_LNKV         2
%define MG_L_FF_SB      78
%endif

%if MG_LNQ == 32
%define MG_L_QSH        5               ; log2(local Q heads)
%define MG_L_QKR_SH     6               ; log2(WG slots per row) in k_qk_norm_rope_kv
%elif MG_LNQ == 16
%define MG_L_QSH        4
%define MG_L_QKR_SH     5
%elif MG_LNQ == 8
%define MG_L_QSH        3
%define MG_L_QKR_SH     4
%else
%define MG_L_QSH        2
%define MG_L_QKR_SH     3
%endif

%if MG_LNKV == 2
%define MG_L_KV_SH      9               ; log2(F16 KV bytes per position)
%else
%define MG_L_KV_SH      8
%endif

%define MG_L_QKVG_STRIDE    ((2 * MG_LNQ * 128 + MG_LNKV * 256) * 4)
%define MG_L_K_OFF          (MG_LNQ * 512)
%define MG_L_V_REL          (MG_LNKV * 512)
%define MG_L_G_OFF          ((MG_LNQ * 128 + MG_LNKV * 256) * 4)
%define MG_L_ATTN_Q8_STRIDE (MG_LNQ * 160)
%define MG_L_FF             (MG_L_FF_SB * 256)
