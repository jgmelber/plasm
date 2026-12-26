; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_split_rtr_router_push_ag_bf16.asm
; MEGA-FUSED B5+B6:
; - Waves 0..1 (tid 0..63): Pack preexp[m, 256..767] -> local cb_p2p_a[m]
; + Direct 7-Peer Lamport AG Push (B128_SYS)!
; - Wave 2 (tid 64..95): 100% IN PARALLEL computes exact Muse Spark 256-Expert
; Top-8 Router + Optional Profile-Guided EP8 Remap directly from rp_in[m, 0..255]
; -> topk_ids[m, 0..7] + topk_weights[m, 0..7]!
; Eliminates standalone B6 (k_moe_router_muse_remap, -62 dispatches/step),
; eliminates router_logits HBM4 round-trip (-124 MiB/step), and lets B7+B8
; start immediately after B5!
;
; Kernarg (144B, 16B-aligned):
; +0x00..+0x3F: u64 ag_inbox[0..7]
; +0x40: u64 preexp_bf16 (bf16[M, 512], local cb_p2p_a[my_rank])
; +0x48: u64 rp_in (f32[M, 768])
; +0x50: u64 local_ids_out (i32[M, 8])
; +0x58: u64 local_w_out (f32[M, 8])
; +0x60: u64 router_bias (f32[256] or 0)
; +0x68: u64 ep_remap_layer (u8[256] or 0)
; +0x70: u32 my_rank (0..7)
; +0x74: u32 M (1..1024)
; +0x78: u32 ag_slot_off (ag_slot << 24)
; +0x7C: f32 out_mult (0x3E3504F3 = 1/sqrt(32))
; +0x80: u32 experts_per_gpu (32)
; +0x84..+0x8F: u32 _pad[3]
;
; Launch: block_x = 96 (3 Wave32s), grid_x = M * 96, lds_bytes = 0, vgprs = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define LAMP_MEM_MOD 0x003C0000

%macro G1250_GLOBAL_STORE_B128 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro PACK_2F32_BF16_SAN 3 ; vdst, vlo, vhi (scratch v20, v21)
    R4_V_LSHRREV_B32_E32 20, R_IMM(16), (%2)
    R4_V_AND_B32_E32     20, R_IMM(1), 20
    R4_V_ADD_NC_U32_E32  21, 28, (%2)
    R4_V_ADD_NC_U32_E32  21, R_VSRC(20), 21
    R4_V_LSHRREV_B32_E32 21, R_IMM(16), 21
    R4_V_CMP_NE_U32_E32  30, 21
    R4_V_CNDMASK_B32_E32 21, R_IMM(0), 21

    R4_V_LSHRREV_B32_E32 20, R_IMM(16), (%3)
    R4_V_AND_B32_E32     20, R_IMM(1), 20
    R4_V_ADD_NC_U32_E32  (%1), 28, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(20), (%1)
    R4_V_AND_B32_E32     (%1), 29, (%1)
    R4_V_CMP_NE_U32_E32  31, (%1)
    R4_V_CNDMASK_B32_E32 (%1), R_IMM(0), (%1)

    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 21
%endmacro

GFX1250_KERNEL_DESC 256, 144, 0, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok (0..M-1)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 3, 1                     ; s3 = wave_id (0, 1, or 2)

    R4_S_CMP_EQ_U32      3, R_IMM(2)
    R4_S_CBRANCH_SCC1    .wave2_router

    ; ========================================================================
    ; Waves 0..1 (tid 0..63): PreExp BF16 Pack + Local Store + 7-Peer AG Push
    ; ========================================================================
    R4_S_LOAD_B64        18, 0, 64                  ; s[18:19]=preexp_bf16
    R4_S_LOAD_B64        20, 0, 72                  ; s[20:21]=rp_in
    R4_S_LOAD_B64        22, 0, 112                 ; s22=my_rank, s23=M
    R4_S_LOAD_B64        24, 0, 120                 ; s24=ag_slot_off, s25=out_mult
%ifdef MS_SPX_TP4
    R4_S_LOAD_B32        52, 0, 132                 ; s52=split_k (0/1=single-slice, >1=fused Split-K)
%endif
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 23
    R4_S_CBRANCH_SCC1    .ag_ok
    R4_S_ENDPGM
.ag_ok:

%ifdef MS_SPX_TP4
    ; Compute 3 bijective remote peer ranks in s[56:58]
    R4_S_XOR_B32         56, 22, R_IMM(1)
    R4_S_ADD_CO_U32      57, 22, R_IMM(2)
    R4_S_AND_B32         57, 57, R_IMM(3)
    R4_S_ADD_CO_U32      58, 56, R_IMM(2)
    R4_S_AND_B32         58, 58, R_IMM(3)

    %assign _k 0
    %rep 3
    R4_S_LSHL_B32        46, (56 + _k), R_IMM(3)
    R4_S_ADD_CO_U32      48, 0, 46
    R4_S_ADD_CO_CI_U32   49, 1, R_IMM(0)
    R4_S_LOAD_B64        (32 + _k * 2), 48, 0
    %assign _k _k + 1
    %endrep

    ; preexp_bf16 += tok * 2048; rp_in += tok * 5120 (1280 * 4)
    R4_S_LSHL_B32        46, 2, R_IMM(11)
    R4_S_ADD_CO_U32      18, 18, 46
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)

    R4_S_LSHL_B32        46, 2, R_IMM(10)
    R4_S_LSHL_B32        47, 2, R_IMM(12)
    R4_S_ADD_CO_U32      48, 46, 47                 ; tok * 5120
    R4_S_ADD_CO_U32      20, 20, 48
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)

    ; ag_dst_off = ag_slot_off + (my_rank << 24) + (tok << 12)
    R4_S_LSHL_B32        50, 22, R_IMM(24)
    R4_S_ADD_CO_U32      50, 50, 24
    R4_S_ADD_CO_U32      50, 50, 47

    R4_S_MOV_B32_LIT     28, 0x00007FFF
    R4_S_MOV_B32_LIT     29, 0xFFFF0000
    R4_S_MOV_B32_LIT     30, 0x00008000
    R4_S_MOV_B32_LIT     31, 0x80000000

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 0             ; v2 = tid * 32
    R4_V_ADD_NC_U32_E32  3, 50, 1

    ; Half 0 (dims 256..767 -> local +0, ag +0)
    R4_GLOBAL_LOAD_B128  8,  2, 20, 1024
    R4_GLOBAL_LOAD_B128  12, 2, 20, 1040
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0

    R4_S_CMP_GE_U32      52, R_IMM(2)
    R4_S_CBRANCH_SCC0    .tp4_h0_sk_done
    R4_S_LSHL_B32        53, 23, R_IMM(12)
    R4_S_LSHL_B32        59, 23, R_IMM(10)
    R4_S_ADD_CO_U32      53, 53, 59                 ; s53 = M * 5120 (slice stride bytes)
    R4_S_MOV_B32         54, 20
    R4_S_MOV_B32         55, 21
    R4_S_MOV_B32         60, R_IMM(1)
.tp4_h0_sk_b3:
    ; Burst 3 slices at once (s, s+1, s+2) into v[22..45] behind ONE s_wait_loadcnt 0!
    R4_S_ADD_CO_U32      61, 60, R_IMM(2)
    R4_S_CMP_LT_U32      61, 52
    R4_S_CBRANCH_SCC0    .tp4_h0_sk_lp
    %assign _bi 0
    %rep 3
    R4_S_ADD_CO_U32      54, 54, 53
    R4_S_ADD_CO_CI_U32   55, 55, R_IMM(0)
    R4_GLOBAL_LOAD_B128  (22 + _bi * 8),     2, 54, 1024
    R4_GLOBAL_LOAD_B128  (22 + _bi * 8 + 4), 2, 54, 1040
    %assign _bi _bi + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    %assign _bi 0
    %rep 3
    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (8 + _j), R_VSRC(8 + _j), (22 + _bi * 8 + _j)
    %assign _j _j + 1
    %endrep
    %assign _bi _bi + 1
    %endrep
    R4_S_ADD_CO_U32      60, 60, R_IMM(3)
    R4_S_CMP_LT_U32      60, 52
    R4_S_CBRANCH_SCC1    .tp4_h0_sk_b3
    R4_S_BRANCH          .tp4_h0_sk_done
.tp4_h0_sk_lp:
    R4_S_ADD_CO_U32      54, 54, 53
    R4_S_ADD_CO_CI_U32   55, 55, R_IMM(0)
    R4_GLOBAL_LOAD_B128  22, 2, 54, 1024
    R4_GLOBAL_LOAD_B128  26, 2, 54, 1040
    R4_S_WAIT_LOADCNT    0
    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (8 + _j), R_VSRC(8 + _j), (22 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_ADD_CO_U32      60, 60, R_IMM(1)
    R4_S_CMP_LT_U32      60, 52
    R4_S_CBRANCH_SCC1    .tp4_h0_sk_lp
.tp4_h0_sk_done:

    PACK_2F32_BF16_SAN   16, 8,  9
    PACK_2F32_BF16_SAN   17, 10, 11
    PACK_2F32_BF16_SAN   18, 12, 13
    PACK_2F32_BF16_SAN   19, 14, 15

    G1250_GLOBAL_STORE_B128 1, 16, 18, 0
    %assign _k 0
    %rep 3
    G1250_GLOBAL_STORE_B128_SYS 3, 16, (32 + _k * 2), 0
    %assign _k _k + 1
    %endrep

    ; Half 1 (dims 768..1279 -> local +1024, ag +1024)
    R4_GLOBAL_LOAD_B128  8,  2, 20, 3072
    R4_GLOBAL_LOAD_B128  12, 2, 20, 3088
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_STORECNT   0

    R4_S_CMP_GE_U32      52, R_IMM(2)
    R4_S_CBRANCH_SCC0    .tp4_h1_sk_done
    R4_S_MOV_B32         54, 20
    R4_S_MOV_B32         55, 21
    R4_S_MOV_B32         60, R_IMM(1)
.tp4_h1_sk_b3:
    R4_S_ADD_CO_U32      61, 60, R_IMM(2)
    R4_S_CMP_LT_U32      61, 52
    R4_S_CBRANCH_SCC0    .tp4_h1_sk_lp
    %assign _bi 0
    %rep 3
    R4_S_ADD_CO_U32      54, 54, 53
    R4_S_ADD_CO_CI_U32   55, 55, R_IMM(0)
    R4_GLOBAL_LOAD_B128  (22 + _bi * 8),     2, 54, 3072
    R4_GLOBAL_LOAD_B128  (22 + _bi * 8 + 4), 2, 54, 3088
    %assign _bi _bi + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    %assign _bi 0
    %rep 3
    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (8 + _j), R_VSRC(8 + _j), (22 + _bi * 8 + _j)
    %assign _j _j + 1
    %endrep
    %assign _bi _bi + 1
    %endrep
    R4_S_ADD_CO_U32      60, 60, R_IMM(3)
    R4_S_CMP_LT_U32      60, 52
    R4_S_CBRANCH_SCC1    .tp4_h1_sk_b3
    R4_S_BRANCH          .tp4_h1_sk_done
.tp4_h1_sk_lp:
    R4_S_ADD_CO_U32      54, 54, 53
    R4_S_ADD_CO_CI_U32   55, 55, R_IMM(0)
    R4_GLOBAL_LOAD_B128  22, 2, 54, 3072
    R4_GLOBAL_LOAD_B128  26, 2, 54, 3088
    R4_S_WAIT_LOADCNT    0
    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (8 + _j), R_VSRC(8 + _j), (22 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_ADD_CO_U32      60, 60, R_IMM(1)
    R4_S_CMP_LT_U32      60, 52
    R4_S_CBRANCH_SCC1    .tp4_h1_sk_lp
.tp4_h1_sk_done:

    PACK_2F32_BF16_SAN   16, 8,  9
    PACK_2F32_BF16_SAN   17, 10, 11
    PACK_2F32_BF16_SAN   18, 12, 13
    PACK_2F32_BF16_SAN   19, 14, 15

    G1250_GLOBAL_STORE_B128 1, 16, 18, 1024
    %assign _k 0
    %rep 3
    G1250_GLOBAL_STORE_B128_SYS 3, 16, (32 + _k * 2), 1024
    %assign _k _k + 1
    %endrep
%else
    ; Compute 7 bijective remote peer ranks in s[56:62]
    R4_S_XOR_B32         56, 22, R_IMM(1)
    R4_S_ADD_CO_U32      57, 22, R_IMM(2)
    R4_S_AND_B32         57, 57, R_IMM(7)
    R4_S_ADD_CO_U32      58, 22, R_IMM(4)
    R4_S_AND_B32         58, 58, R_IMM(7)
    R4_S_ADD_CO_U32      59, 22, R_IMM(6)
    R4_S_AND_B32         59, 59, R_IMM(7)
    R4_S_ADD_CO_U32      60, 56, R_IMM(2)
    R4_S_AND_B32         60, 60, R_IMM(7)
    R4_S_ADD_CO_U32      61, 56, R_IMM(4)
    R4_S_AND_B32         61, 61, R_IMM(7)
    R4_S_ADD_CO_U32      62, 56, R_IMM(6)
    R4_S_AND_B32         62, 62, R_IMM(7)

    %assign _k 0
    %rep 7
    R4_S_LSHL_B32        46, (56 + _k), R_IMM(3)
    R4_S_ADD_CO_U32      48, 0, 46
    R4_S_ADD_CO_CI_U32   49, 1, R_IMM(0)
    R4_S_LOAD_B64        (32 + _k * 2), 48, 0
    %assign _k _k + 1
    %endrep

    R4_S_LSHL_B32        46, 2, R_IMM(10)
    R4_S_ADD_CO_U32      18, 18, 46
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)

    R4_S_LSHL_B32        47, 2, R_IMM(11)
    R4_S_ADD_CO_U32      48, 46, 47                 ; tok * 3072
    R4_S_ADD_CO_U32      20, 20, 48
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)

    R4_S_LSHL_B32        50, 22, R_IMM(22)
    R4_S_ADD_CO_U32      50, 50, 24
    R4_S_ADD_CO_U32      50, 50, 47

    R4_S_MOV_B32_LIT     28, 0x00007FFF
    R4_S_MOV_B32_LIT     29, 0xFFFF0000
    R4_S_MOV_B32_LIT     30, 0x00008000
    R4_S_MOV_B32_LIT     31, 0x80000000

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 0             ; v2 = tid * 32
    R4_V_ADD_NC_U32_E32  3, 50, 1

    R4_GLOBAL_LOAD_B128  8,  2, 20, 1024
    R4_GLOBAL_LOAD_B128  12, 2, 20, 1040
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0

    PACK_2F32_BF16_SAN   16, 8,  9
    PACK_2F32_BF16_SAN   17, 10, 11
    PACK_2F32_BF16_SAN   18, 12, 13
    PACK_2F32_BF16_SAN   19, 14, 15

    G1250_GLOBAL_STORE_B128 1, 16, 18, 0
    %assign _k 0
    %rep 7
    G1250_GLOBAL_STORE_B128_SYS 3, 16, (32 + _k * 2), 0
    %assign _k _k + 1
    %endrep
%endif

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; ========================================================================
    ; Wave 2 (tid 64..95 -> lane 0..31): Exact 256-Expert Top-8 Router + EP8 Remap
    ; ========================================================================
.wave2_router:
    R4_V_AND_B32_E32     0, R_IMM(31), 0            ; v0 = lane (0..31)
    R4_S_LOAD_B64        8,  0, 72                  ; s[8:9] = rp_in
    R4_S_LOAD_B128       4,  0, 80                  ; s[4:5]=ids, s[6:7]=w
    R4_S_LOAD_B64        24, 0, 96                  ; s[24:25]=router_bias
    R4_S_LOAD_B64        28, 0, 104                 ; s[28:29]=ep_remap_layer
    R4_S_LOAD_B128       32, 0, 112                 ; s32=rank, s33=M, s34=ag_slot, s35=out_mult
    R4_S_LOAD_B32        11, 0, 128                 ; s11=epg
%ifdef MS_SPX_TP4
    R4_S_LOAD_B32        17, 0, 132                 ; s17=split_k
%endif
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32         10, 32                     ; s10 = rank
    R4_S_MOV_B32         12, 35                     ; s12 = out_mult
    R4_S_MOV_B32         13, 33                     ; s13 = M

    R4_S_CMP_LT_U32      2, 13
    R4_S_CBRANCH_SCC1    .rtr_ok
    R4_S_ENDPGM
.rtr_ok:

    ; rp_in += tok * (TP4 ? 5120 : 3072); ids, w += tok * 32
    R4_S_LSHL_B32        14, 2, R_IMM(10)
%ifdef MS_SPX_TP4
    R4_S_LSHL_B32        15, 2, R_IMM(12)
%else
    R4_S_LSHL_B32        15, 2, R_IMM(11)
%endif
    R4_S_ADD_CO_U32      14, 14, 15
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_LSHL_B32        14, 2, R_IMM(5)
    R4_S_ADD_CO_U32      4, 4, 14
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MUL_I32         14, 10, 11
    R4_S_ADD_CO_U32      15, 14, 11

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0
    R4_GLOBAL_LOAD_B32   8,  1, 8, 0
    R4_GLOBAL_LOAD_B32   9,  1, 8, 128
    R4_GLOBAL_LOAD_B32   10, 1, 8, 256
    R4_GLOBAL_LOAD_B32   11, 1, 8, 384
    R4_GLOBAL_LOAD_B32   12, 1, 8, 512
    R4_GLOBAL_LOAD_B32   13, 1, 8, 640
    R4_GLOBAL_LOAD_B32   14, 1, 8, 768
    R4_GLOBAL_LOAD_B32   15, 1, 8, 896
    R4_S_MOV_B32_LIT     16, 0xBFB8AA3B
    R4_S_WAIT_LOADCNT    0
%ifdef MS_SPX_TP4
    R4_S_CMP_GE_U32      17, R_IMM(2)
    R4_S_CBRANCH_SCC0    .rtr_sk_done
    R4_S_LSHL_B32        18, 13, R_IMM(12)
    R4_S_LSHL_B32        19, 13, R_IMM(10)
    R4_S_ADD_CO_U32      18, 18, 19                 ; s18 = M * 5120 (slice stride bytes)
    R4_S_MOV_B32         19, R_IMM(1)
.rtr_sk_b3:
    R4_S_ADD_CO_U32      20, 19, R_IMM(2)
    R4_S_CMP_LT_U32      20, 17
    R4_S_CBRANCH_SCC0    .rtr_sk_lp
    %assign _bi 0
    %rep 3
    R4_S_ADD_CO_U32      8, 8, 18
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    %assign _j 0
    %rep 8
    R4_GLOBAL_LOAD_B32   (16 + _bi * 8 + _j), 1, 8, (_j * 128)
    %assign _j _j + 1
    %endrep
    %assign _bi _bi + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    %assign _bi 0
    %rep 3
    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (8 + _j), R_VSRC(8 + _j), (16 + _bi * 8 + _j)
    %assign _j _j + 1
    %endrep
    %assign _bi _bi + 1
    %endrep
    R4_S_ADD_CO_U32      19, 19, R_IMM(3)
    R4_S_CMP_LT_U32      19, 17
    R4_S_CBRANCH_SCC1    .rtr_sk_b3
    R4_S_BRANCH          .rtr_sk_done
.rtr_sk_lp:
    R4_S_ADD_CO_U32      8, 8, 18
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_GLOBAL_LOAD_B32   16, 1, 8, 0
    R4_GLOBAL_LOAD_B32   17, 1, 8, 128
    R4_GLOBAL_LOAD_B32   18, 1, 8, 256
    R4_GLOBAL_LOAD_B32   19, 1, 8, 384
    R4_GLOBAL_LOAD_B32   20, 1, 8, 512
    R4_GLOBAL_LOAD_B32   21, 1, 8, 640
    R4_GLOBAL_LOAD_B32   22, 1, 8, 768
    R4_GLOBAL_LOAD_B32   23, 1, 8, 896
    R4_S_WAIT_LOADCNT    0
    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (8 + _j), R_VSRC(8 + _j), (16 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_CMP_LT_U32      19, 17
    R4_S_CBRANCH_SCC1    .rtr_sk_lp
.rtr_sk_done:
%endif

    %assign _j 0
    %rep 8
    R4_V_MUL_F32_E32     (8 + _j), 12, (8 + _j)
    R4_V_MUL_F32_E32     (8 + _j), 16, (8 + _j)
    R4_V_EXP_F32_E32     (8 + _j), R_VSRC(8 + _j)
    R4_V_ADD_F32_E32     (8 + _j), R_F1, (8 + _j)
    R4_V_RCP_F32_E32     (8 + _j), R_VSRC(8 + _j)
    %assign _j _j + 1
    %endrep

    R4_S_OR_B32          26, 24, 25
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_bias

    R4_GLOBAL_LOAD_B32   24, 1, 24, 0
    R4_GLOBAL_LOAD_B32   25, 1, 24, 128
    R4_GLOBAL_LOAD_B32   26, 1, 24, 256
    R4_GLOBAL_LOAD_B32   27, 1, 24, 384
    R4_GLOBAL_LOAD_B32   28, 1, 24, 512
    R4_GLOBAL_LOAD_B32   29, 1, 24, 640
    R4_GLOBAL_LOAD_B32   30, 1, 24, 768
    R4_GLOBAL_LOAD_B32   31, 1, 24, 896
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (24 + _j), R_VSRC(8 + _j), (24 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_BRANCH          .bias_done

.no_bias:
    %assign _j 0
    %rep 8
    R4_V_MOV_B32_E32     (24 + _j), R_VSRC(8 + _j)
    %assign _j _j + 1
    %endrep

.bias_done:
    R4_S_MOV_B32         18, R_IMM(0)
    R4_S_MOV_B32         19, R_IMM(8)
    R4_V_MOV_B32_LIT     19, 0xFF7FFFFF
    R4_V_MOV_B32_LIT     20, 0xFFFFFFFF
    R4_V_MOV_B32_E32     21, R_IMM(0)
    R4_V_MOV_B32_E32     22, R_IMM(0)
.top8_lp:
    R4_V_MOV_B32_E32     4, R_VSRC(24)
    R4_V_MOV_B32_E32     5, R_VSRC(0)
    R4_V_MOV_B32_E32     6, R_VSRC(8)
    R4_V_MOV_B32_E32     16, R_VSRC(0)

    %assign _j 1
    %rep 7
    R4_V_ADD_NC_U32_E32  16, R_IMM(32), 16
    R4_V_CMP_GT_F32_E32  R_VSRC(24 + _j), 4
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), (24 + _j)
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 16
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), (8 + _j)
    %assign _j _j + 1
    %endrep

    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     16, R_IMM(_xor), 0
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 16
    R4_DS_BPERMUTE_B32   17, 16, 4
    R4_DS_BPERMUTE_B32   18, 16, 5
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(17), 4
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 17
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 18
    %assign _xor _xor >> 1
    %endrep

    ; Broadcast single winning ID (s20) and fetch its unbiased weight (v6) from lane (s20 & 31)
    ; BEFORE deleting from candidates (prevents deleting 2 tied experts + saves 32 bpermutes/tok!)
    R4_V_READFIRSTLANE_B32 20, 5
    R4_S_AND_B32         24, 20, R_IMM(31)
    R4_S_LSHL_B32        24, 24, R_IMM(2)
    R4_V_MOV_B32_E32     16, 24
    R4_DS_BPERMUTE_B32   6,  16, 6
    R4_V_MOV_B32_E32     17, 20

    R4_V_MOV_B32_E32     16, R_VSRC(0)
    %assign _j 0
    %rep 8
    R4_V_CMP_EQ_U32_E32  R_VSRC(16), 17
    R4_V_CNDMASK_B32_E32 (24 + _j), R_VSRC(24 + _j), 19
    %if _j < 7
    R4_V_ADD_NC_U32_E32  16, R_IMM(32), 16
    %endif
    %assign _j _j + 1
    %endrep

    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     22, R_VSRC(22), 6

    R4_S_MOV_B32_LIT     21, 0xFFFFFFFF
    R4_V_MOV_B32_E32     7, R_IMM(0)

    R4_S_OR_B32          26, 28, 29
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .contig_ep

    R4_S_LSHR_B32        26, 20, R_IMM(2)
    R4_S_LSHL_B32        26, 26, R_IMM(2)
    R4_S_ADD_CO_U32      24, 28, 26
    R4_S_ADD_CO_CI_U32   25, 29, R_IMM(0)
    R4_S_LOAD_B32        26, 24, 0
    R4_S_AND_B32         24, 20, R_IMM(3)
    R4_S_LSHL_B32        24, 24, R_IMM(3)
    R4_S_WAIT_KMCNT      0
    R4_S_LSHR_B32        26, 26, 24
    R4_S_LSHR_B32        24, 26, R_IMM(5)
    R4_S_AND_B32         24, 24, R_IMM(7)
    R4_S_CMP_EQ_U32      24, 10
    R4_S_CBRANCH_SCC0    .record_slot
    R4_S_AND_B32         21, 26, R_IMM(31)
    R4_V_MOV_B32_E32     7, R_VSRC(6)
    R4_S_BRANCH          .record_slot

.contig_ep:
    R4_S_CMP_GE_U32      20, 14
    R4_S_CBRANCH_SCC0    .record_slot
    R4_S_CMP_LT_U32      20, 15
    R4_S_CBRANCH_SCC0    .record_slot
    R4_S_SUB_CO_U32      21, 20, 14
    R4_V_MOV_B32_E32     7, R_VSRC(6)

.record_slot:
    R4_V_MOV_B32_E32     23, 21
    R4_V_CMP_EQ_U32_E32  18, 0
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 23
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 7

    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 19
    R4_S_CBRANCH_SCC1    .top8_lp

    R4_V_ADD_F32_LIT     22, 0x26901D7D, 22
    R4_V_RCP_F32_E32     22, R_VSRC(22)
    R4_V_MUL_F32_E32     21, R_VSRC(21), 22

    R4_V_CMP_GT_U32_E32  R_IMM(8), 0
    R4_S_AND_SAVEEXEC_B32 22, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .rtr_done
    R4_GLOBAL_STORE_B32  1, 20, 4, 0
    R4_GLOBAL_STORE_B32  1, 21, 6, 0
.rtr_done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
