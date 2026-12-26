; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_lamport_ag_postffn_tail_32wg_b8.asm
; 32-WG (4 WGs/token) 1-Hop Direct 7-Peer Lamport 5-in-1 Post-Expert Tail (#14):
; Split-K Reduction (sk=8, post_expert_proj slice [sub*256..+255])
; + 1-Hop Zero-Barrier 8-GPU Lamport B128 BF16 AllGather (1024 -> 8192, 1 RTT!)
; + Input-Scaled Zero-Centered post_ffn_norm (32B LDS + 4-WG Lamport sum_sq)
; + 4-Way Interleaved res_gate_ffn (in-place x_hidden update)
; + Optional Next-Layer input_layernorm (32B LDS + 4-WG Lamport sum_sq -> out_bf16)
; Target: 8x gfx1250, Wave32, 1-hop full-mesh UALoE+DPX
;
; Why 32-WG Single-Kernel Wins vs 8-WG 1-Hop:
; - 4 WGs/token (32 WGs at B=8) unlocks 4x UALoE injection concurrency:
; each WG sub=0..3 reduces/pushes 256 cols (Wave 0, 32x B128_SYS) to all 7 peers
; + self simultaneously from 32 CUs!
; - Each WG sub=0..3 owns 2048 contiguous dims = 2 peer slices (2*sub, 2*sub+1):
; each thread owns 8 elements = 1x B128_SYS poll, 1x B128_SYS clr_slot clear,
; 1x B128 weight prefetch (post_ffn_w, res_gate_w, next_inorm_w) -> 64 VGPRs!
; - Hidden clr_slot clears + post_ffn_w/res_gate_w prefetches overlap 1-hop XGMI RTT;
; zero-atomic G1250_EXCHANGE_4WG_SSQ in local ssq_scratch (hidden clr_ssq clear,
; 1x S_NOP 15 spin delay, trailing S_BARRIER); 1 single final S_WAIT_STORECNT 0.
;
; Kernarg (160B, 16B-aligned):
; +0x00: u64 x_hidden (f32[B, 8192], updated in-place by res_gate_ffn)
; +0x08: u64 sk_partials (f32[split_k, B, 1024], post_expert_proj partials)
; +0x10: u64 out_bf16 (optional bf16[B, 8192] -> ws.x_bf16; ignored if next_inorm_w == 0)
; +0x18: u64 post_ffn_w (bf16[8192], post_ffn_norm weights, ZC + input-scaled)
; +0x20: u64 res_gate_w (bf16[8192], res_gate_ffn weights)
; +0x28: u64 next_inorm_w (optional bf16[8192], next-layer input_layernorm; 0 to skip)
; +0x30: u32 B (batch size, 1..16)
; +0x34: u32 split_k (>= 1, e.g. 8)
; +0x38: u32 my_rank (0..7)
; +0x3C: u32 cur_slot_bytes ((call_idx % 3) * 8 * (B * 1024 * 2))
; +0x40: u32 clr_slot_bytes (((call_idx + 2) % 3) * 8 * (B * 1024 * 2))
; +0x44: f32 eps_post (post_ffn_norm eps, 1e-8f = 0x322BCC77)
; +0x48: f32 eps_next (next input_layernorm eps, 1e-5f = 0x3727C5AC)
; +0x4C: f32 inv_temp (1.0 / 0.3 = 3.3333333f = 0x40555555)
; +0x50..+0x88: u64 inbox_p0..inbox_p7 (g_lamp_ag1024_inboxes[0..7])
; +0x90: u64 ssq_scratch (local VRAM 3-slot buffer: 3 * 16 * 32B = 1536B, init 0x80000000)
; +0x98: u32 cur_ssq_off ((call_idx % 3) * 512)
; +0x9C: u32 clr_ssq_off (((call_idx + 2) % 3) * 512)
;
; Launch:
; block_x = 256 (8 Wave32s/WG)
; grid_x = B * 1024 (4 WGs/token = 32 WGs at B=8)
; lds_bytes = 32
; vgprs = 64
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifndef LAMP_MEM_MOD
%define LAMP_MEM_MOD 0x003C0000

; GFX1250 device-coherent L2 global load/store (3-XCC coherent, hits L2 instead of bypassing to HBM4/GMI!):
; dw1[21:20] = TH_DEFAULT (0), dw1[19:18] = SCOPE_DEV (2) -> 0x00080000
%define SSQ_DEV_MOD 0x00080000

%macro G1250_GLOBAL_STORE_B32_DEV 4     ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (SSQ_DEV_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B32_DEV 4      ; vdst, vaddr, saddr, offset
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (SSQ_DEV_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 5 ; vdst, vaddr, vdata, saddr, offset
    dd (0xEE0D4000 | ((%4) & 0x7F))
    dd (0x00180000 | (((%3) & 0xFF) << 23) | ((%1) & 0xFF))
    dd ((((%5) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_INV_CU 0
    dd 0xEE0AC07C
    dd 0x00000000
    dd 0x00000000
%endmacro

%macro G1250_S_SLEEP 1
    dd (0xBF830000 | ((%1) & 0xFFFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B128_DEV 4     ; vdst (4 regs), vaddr, saddr, offset
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (SSQ_DEV_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro
%endif

%macro G1250_GLOBAL_STORE_B32_SYS 4     ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B128_SYS 4     ; vdst (4 regs), vaddr, saddr, offset
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4    ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128 4        ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_PACK_2F32_TO_BF16_SANITIZED 9
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %2
    R4_V_AND_B32_E32     %4, R_IMM(1), %4
    R4_V_ADD_NC_U32_E32  %2, %6, %2
    R4_V_ADD_NC_U32_E32  %2, R_VSRC(%4), %2
    R4_V_LSHRREV_B32_E32 %2, R_IMM(16), %2
    R4_V_CMP_NE_U32_E32  %8, %2
    R4_V_CNDMASK_B32_E32 %2, R_IMM(0), %2

    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %3
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %3, %6, %3
    R4_V_ADD_NC_U32_E32  %3, R_VSRC(%5), %3
    R4_V_AND_B32_E32     %3, %7, %3
    R4_V_CMP_NE_U32_E32  %9, %3
    R4_V_CNDMASK_B32_E32 %3, R_IMM(0), %3

    R4_V_OR_B32_E32      %1, R_VSRC(%2), %3
%endmacro

%macro G1250_PACK_2F32_TO_BF16_RO 8
    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %2
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %4, %7, %2
    R4_V_ADD_NC_U32_E32  %4, R_VSRC(%5), %4
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %4

    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %3
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %6, %7, %3
    R4_V_ADD_NC_U32_E32  %6, R_VSRC(%5), %6
    R4_V_AND_B32_E32     %6, %8, %6

    R4_V_OR_B32_E32      %1, R_VSRC(%4), %6
%endmacro

; 4-WG Lock-Free Lamport sum_sq Exchange via ssq_scratch (ZERO atomics!):
; Input: v2 = per-thread partial sum_sq; v25 = 0x80000000 (pre-loaded)
; Output: v2 = total sum_sq across all 4 quarters (sub=0..3) of token b
; Args: %1 = sub_off (0 for post_ffn_norm, 16 for next_inorm)
; %2 = 1 to emit trailing S_BARRIER (always 1 to keep LDS reuse safe)
; Uses: v[40:47], v6 (clr_ssq_my_off), v7 (cur_ssq_my_off), v8 (cur_ssq_base_off),
; v12 (wave_id*4), v13 (lane), v15 (0), v24 (publish tmp), v25 (0x80000000),
; s[56:57] (ssq_scratch), s31 (0x80000000), s44 (saved EXEC), s47 (0x7FFFFFFF), s51 (timeout)
%macro G1250_EXCHANGE_4WG_SSQ 2
    R4_WAVE32_SUM_F32    2, 40
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 44, S_VCC_LO
    R4_S_CBRANCH_EXECZ   %%skip_lds_st
    R4_DS_STORE_B32      12, 2, 0
    R4_S_WAIT_DSCNT      0
%%skip_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 44
    R4_S_BARRIER

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 44, S_VCC_LO
    R4_S_CBRANCH_EXECZ   %%skip_ssq_exch

    R4_DS_LOAD_B32       40, 15, 0
    R4_DS_LOAD_B32       41, 15, 4
    R4_DS_LOAD_B32       42, 15, 8
    R4_DS_LOAD_B32       43, 15, 12
    R4_DS_LOAD_B32       44, 15, 16
    R4_DS_LOAD_B32       45, 15, 20
    R4_DS_LOAD_B32       46, 15, 24
    R4_DS_LOAD_B32       47, 15, 28
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     40, R_VSRC(40), 41
    R4_V_ADD_F32_E32     42, R_VSRC(42), 43
    R4_V_ADD_F32_E32     44, R_VSRC(44), 45
    R4_V_ADD_F32_E32     46, R_VSRC(46), 47
    R4_V_ADD_F32_E32     40, R_VSRC(40), 42
    R4_V_ADD_F32_E32     44, R_VSRC(44), 46
    R4_V_ADD_F32_E32     40, R_VSRC(40), 44

    R4_V_AND_B32_E32     24, 47, 40

    G1250_GLOBAL_STORE_B32_DEV 7, 24, 56, (%1)
    G1250_GLOBAL_STORE_B32_DEV 6, 25, 56, (%1)

%%ssq_spin:
    G1250_GLOBAL_LOAD_B128_DEV 40, 8, 56, (%1)
    R4_S_WAIT_LOADCNT    0

    R4_V_CMP_EQ_U32_E32  31, 40
    R4_S_CBRANCH_VCCNZ   %%ssq_delay
    R4_V_CMP_EQ_U32_E32  31, 41
    R4_S_CBRANCH_VCCNZ   %%ssq_delay
    R4_V_CMP_EQ_U32_E32  31, 42
    R4_S_CBRANCH_VCCNZ   %%ssq_delay
    R4_V_CMP_EQ_U32_E32  31, 43
    R4_S_CBRANCH_VCCNZ   %%ssq_delay
    R4_S_BRANCH          %%ssq_got

%%ssq_delay:
    R4_S_NOP             7
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%ssq_spin
    R4_V_MOV_B32_E32     40, R_IMM(0)
    R4_S_BRANCH          %%ssq_bcast

%%ssq_got:
    R4_V_ADD_F32_E32     40, R_VSRC(40), 41
    R4_V_ADD_F32_E32     42, R_VSRC(42), 43
    R4_V_ADD_F32_E32     40, R_VSRC(40), 42

%%ssq_bcast:
    R4_DS_STORE_B32      15, 40, 32
    R4_S_WAIT_DSCNT      0

%%skip_ssq_exch:
    R4_S_MOV_B32         S_EXEC_LO, 44
    R4_S_BARRIER

    R4_DS_LOAD_B32       2, 15, 32
    R4_S_WAIT_DSCNT      0
%if %2 != 0
    R4_S_BARRIER
%endif
%endmacro

; 4-way interleaved Muse Spark residual gate (4x V_EXP, 4x V_RCP, 4x V_RSQ):
; x_new[i] = alpha[i] * x_old[i] + beta[i] * y[i]; v2 += x_new[i]^2; y[i] = x_new[i]
; Args: %1=vw0 (bf16[0..1]), %2=vw1 (bf16[2..3]), %3=vx_base, %4=vy_base
; Uses: v[48:51] (beta), v[52:55] (alpha), v4/v5/v26/v27 (rsq) — s23=inv_temp, s53=-log2(e), s55=0.001f
%macro G1250_RES_GATE_4ELEM 4
    R4_V_LSHLREV_B32_E32 48, R_IMM(16), %1
    R4_V_AND_B32_E32     49, 29, %1
    R4_V_LSHLREV_B32_E32 50, R_IMM(16), %2
    R4_V_AND_B32_E32     51, 29, %2

    R4_V_MUL_F32_E32     48, 23, 48
    R4_V_MUL_F32_E32     49, 23, 49
    R4_V_MUL_F32_E32     50, 23, 50
    R4_V_MUL_F32_E32     51, 23, 51

    R4_V_MUL_F32_E32     48, 53, 48
    R4_V_MUL_F32_E32     49, 53, 49
    R4_V_MUL_F32_E32     50, 53, 50
    R4_V_MUL_F32_E32     51, 53, 51

    R4_V_EXP_F32_E32     48, R_VSRC(48)
    R4_V_EXP_F32_E32     49, R_VSRC(49)
    R4_V_EXP_F32_E32     50, R_VSRC(50)
    R4_V_EXP_F32_E32     51, R_VSRC(51)

    R4_V_ADD_F32_E32     48, R_F1, 48
    R4_V_ADD_F32_E32     49, R_F1, 49
    R4_V_ADD_F32_E32     50, R_F1, 50
    R4_V_ADD_F32_E32     51, R_F1, 51

    R4_V_RCP_F32_E32     48, R_VSRC(48)
    R4_V_RCP_F32_E32     49, R_VSRC(49)
    R4_V_RCP_F32_E32     50, R_VSRC(50)
    R4_V_RCP_F32_E32     51, R_VSRC(51)

    R4_V_MUL_F32_E32     52, R_VSRC(48), 48
    R4_V_MUL_F32_E32     53, R_VSRC(49), 49
    R4_V_MUL_F32_E32     54, R_VSRC(50), 50
    R4_V_MUL_F32_E32     55, R_VSRC(51), 51

    R4_V_SUB_F32_E32     52, R_F1, 52
    R4_V_SUB_F32_E32     53, R_F1, 53
    R4_V_SUB_F32_E32     54, R_F1, 54
    R4_V_SUB_F32_E32     55, R_F1, 55

    R4_V_MAX_NUM_F32_E32 52, 55, 52
    R4_V_MAX_NUM_F32_E32 53, 55, 53
    R4_V_MAX_NUM_F32_E32 54, 55, 54
    R4_V_MAX_NUM_F32_E32 55, 55, 55

    R4_V_RSQ_F32_E32     4,  R_VSRC(52)
    R4_V_RSQ_F32_E32     5,  R_VSRC(53)
    R4_V_RSQ_F32_E32     26, R_VSRC(54)
    R4_V_RSQ_F32_E32     27, R_VSRC(55)

    R4_V_MUL_F32_E32     52, R_VSRC(52), 4
    R4_V_MUL_F32_E32     53, R_VSRC(53), 5
    R4_V_MUL_F32_E32     54, R_VSRC(54), 26
    R4_V_MUL_F32_E32     55, R_VSRC(55), 27

    R4_V_MUL_F32_E32     52, R_VSRC(52), (%3 + 0)
    R4_V_MUL_F32_E32     53, R_VSRC(53), (%3 + 1)
    R4_V_MUL_F32_E32     54, R_VSRC(54), (%3 + 2)
    R4_V_MUL_F32_E32     55, R_VSRC(55), (%3 + 3)

    R4_V_FMAC_F32_E32    52, R_VSRC(48), (%4 + 0)
    R4_V_FMAC_F32_E32    53, R_VSRC(49), (%4 + 1)
    R4_V_FMAC_F32_E32    54, R_VSRC(50), (%4 + 2)
    R4_V_FMAC_F32_E32    55, R_VSRC(51), (%4 + 3)

    R4_V_MOV_B32_E32     (%4 + 0), R_VSRC(52)
    R4_V_MOV_B32_E32     (%4 + 1), R_VSRC(53)
    R4_V_MOV_B32_E32     (%4 + 2), R_VSRC(54)
    R4_V_MOV_B32_E32     (%4 + 3), R_VSRC(55)

    R4_V_FMAC_F32_E32    2, R_VSRC(52), 52
    R4_V_FMAC_F32_E32    2, R_VSRC(53), 53
    R4_V_FMAC_F32_E32    2, R_VSRC(54), 54
    R4_V_FMAC_F32_E32    2, R_VSRC(55), 55
%endmacro

GFX1250_KERNEL_DESC 256, 192, 64, 64, 0, 0x80
times (256 - 64) db 0

    ; Decompose tgid = b * 4 + sub: s2 = b (0..B-1), s3 = sub (0..3)
    R4_S_LSHR_B32        2, S_TTMP9, R_IMM(2)       ; s2 = b
    R4_S_AND_B32         3, S_TTMP9, R_IMM(3)       ; s3 = sub (0..3)

    ; Load kernargs (+0x00..+0x4F and +0x90..+0x9F)
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B128       20, 0, 64
    R4_S_LOAD_B128       56, 0, 0x90
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 16
    R4_S_CBRANCH_SCC1    .b_ok
    R4_S_ENDPGM
.b_ok:
    ; Optional bar=0 self-resetting producer wait (+0xB0: ptr, +0xB8: target, +0xBC: n_wgs)
    R4_S_LOAD_B128       28, 0, 0xB0
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          24, 28, 29
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wait_done
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .wait_bar
    R4_V_MOV_B32_E32     1, R_IMM(0)
.wait_poll:
    G1250_GLOBAL_LOAD_B32_DEV 2, 1, 28, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 25, 2
    R4_S_CMP_GE_U32      25, 30
    R4_S_CBRANCH_SCC1    .wait_got
    G1250_S_SLEEP        1
    R4_S_BRANCH          .wait_poll
.wait_got:
    R4_V_MOV_B32_E32     2, R_IMM(4)
    R4_V_MOV_B32_E32     3, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 2, 2, 3, 28, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 25, 2
    R4_S_SUB_CO_U32      31, 31, R_IMM(1)
    R4_S_CMP_EQ_U32      25, 31
    R4_S_CBRANCH_SCC0    .wait_bar
    R4_V_MOV_B32_E32     2, R_IMM(4)
    R4_V_MOV_B32_E32     3, R_IMM(0)
    G1250_GLOBAL_STORE_B32_DEV 1, 3, 28, 0
    G1250_GLOBAL_STORE_B32_DEV 2, 3, 28, 0
    R4_S_WAIT_STORECNT   0
.wait_bar:
    R4_S_MOV_B32         S_EXEC_LO, 24
    R4_S_BARRIER
    G1250_GLOBAL_INV_CU
    R4_S_WAIT_LOADCNT    0
.wait_done:

    R4_S_OR_B32          54, 14, 15                 ; s54 = (next_inorm_w != 0)
    R4_S_AND_B32         61, 14, R_IMM(1)           ; s61 = bit0 (1 = STANDARD norm for L61 final_norm, 0 = ZC)
    R4_S_MOV_B32_LIT     24, 0xFFFFFFFE
    R4_S_AND_B32         14, 14, 24                 ; clear bit0 of next_inorm_w

    ; Load own inbox pointer into s[48:49]
    R4_S_MOV_B32_LIT     25, 0x50
    R4_S_LSHL_B32        24, 18, R_IMM(3)
    R4_S_ADD_CO_U32      24, 24, 25
    R4_S_ADD_CO_U32      26, 0, 24
    R4_S_ADD_CO_CI_U32   27, 1, R_IMM(0)
    R4_S_LOAD_B64        48, 26, 0                  ; s[48:49] = inbox[my_rank]

    ; Advance per-(b, sub) pointers:
    ; x_hidden += b * 32768 + sub * 8192
    ; out_bf16 += b * 16384 + sub * 4096
    ; post_ffn_w += sub * 4096
    ; res_gate_w += sub * 4096
    ; next_inorm_w+= sub * 4096
    ; sk_partials += b * 4096 + sub * 1024
    R4_S_LSHL_B32        24, 2, R_IMM(15)           ; b * 32768
    R4_S_LSHL_B32        26, 3, R_IMM(13)           ; sub * 8192
    R4_S_ADD_CO_U32      24, 24, 26
    R4_S_ADD_CO_U32      4,  4,  24
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_S_LSHL_B32        25, 2, R_IMM(14)           ; b * 16384
    R4_S_LSHL_B32        26, 3, R_IMM(12)           ; sub * 4096
    R4_S_ADD_CO_U32      25, 25, 26
    R4_S_ADD_CO_U32      8,  8,  25
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 26
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 26
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    R4_S_LSHL_B32        24, 2, R_IMM(12)           ; b * 4096
    R4_S_LSHL_B32        25, 3, R_IMM(10)           ; sub * 1024
    R4_S_ADD_CO_U32      24, 24, 25
    R4_S_ADD_CO_U32      6,  6,  24
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    R4_S_LSHL_B32        50, 16, R_IMM(11)          ; s50 = msg_bytes = B * 2048
    R4_S_LSHL_B32        60, 16, R_IMM(12)          ; s60 = sk_slice_bytes = B * 4096
    R4_S_MOV_B32_LIT     28, 0x00007FFF
    R4_S_MOV_B32_LIT     29, 0xFFFF0000
    R4_S_MOV_B32_LIT     30, 0x00008000
    R4_S_MOV_B32_LIT     31, 0x80000000
    R4_S_MOV_B32_LIT     53, 0xBFB8AA3B             ; -log2(e)
    R4_S_MOV_B32_LIT     55, 0x3A83126F             ; 0.001f

    R4_V_LSHLREV_B32_E32 1,  R_IMM(5), 0            ; v1 = tid * 32
    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 0            ; v11 = tid * 16
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0            ; v12 = wave_id (0..7)
    R4_V_READFIRSTLANE_B32 52, 12                   ; s52 = wave_id (0..7)
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12           ; v12 = wave_id * 4
    R4_V_AND_B32_E32     13, R_IMM(31), 0           ; v13 = lane (0..31)
    R4_V_MOV_B32_LIT     14, 0x39000000             ; v14 = 1.0f / 8192.0f
    R4_V_MOV_B32_E32     15, R_IMM(0)               ; v15 = 0

    ; Precompute ssq_scratch byte offsets (32B per token: +0..+15 post, +16..+31 next):
    R4_S_LSHL_B32        24, 2, R_IMM(5)            ; b * 32
    R4_S_LSHL_B32        26, 3, R_IMM(2)            ; sub * 4
    R4_S_ADD_CO_U32      27, 58, 24                 ; cur_ssq_off + b * 32
    R4_V_MOV_B32_E32     8,  27                     ; v8 = cur_ssq_base_off
    R4_S_ADD_CO_U32      27, 27, 26                 ; cur_ssq_off + b * 32 + sub * 4
    R4_V_MOV_B32_E32     7,  27                     ; v7 = cur_ssq_my_off
    R4_S_ADD_CO_U32      27, 59, 24                 ; clr_ssq_off + b * 32
    R4_S_ADD_CO_U32      27, 27, 26                 ; clr_ssq_off + b * 32 + sub * 4
    R4_V_MOV_B32_E32     6,  27                     ; v6 = clr_ssq_my_off

    ; ========================================================================
    ; Phase 1: Split-K Reduce (sk) + 1-Hop Direct 7-Peer + Self Push (Wave 0 only)
    ; 32 lanes x 8 floats = 256 cols = [sub*256 .. +255] -> 4x UALoE concurrency!
    ; ========================================================================
    R4_S_CMP_EQ_U32      52, R_IMM(0)
    R4_S_CBRANCH_SCC0    .phase2

    %assign _r 32
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_S_MOV_B32         24, 17                     ; s24 = rem = split_k

.sk_lp4:
    R4_S_CMP_GE_U32      24, R_IMM(4)
    R4_S_CBRANCH_SCC0    .sk_lp2

    ; Issue 4 slices (8x GLOBAL_LOAD_B128) in flight into v[40:63] + v[16:23]!
    R4_GLOBAL_LOAD_B128  40, 1, 6, 0
    R4_GLOBAL_LOAD_B128  44, 1, 6, 16
    R4_S_ADD_CO_U32      6,  6, 60
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  48, 1, 6, 0
    R4_GLOBAL_LOAD_B128  52, 1, 6, 16
    R4_S_ADD_CO_U32      6,  6, 60
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  56, 1, 6, 0
    R4_GLOBAL_LOAD_B128  60, 1, 6, 16
    R4_S_ADD_CO_U32      6,  6, 60
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  16, 1, 6, 0
    R4_GLOBAL_LOAD_B128  20, 1, 6, 16
    R4_S_ADD_CO_U32      6,  6, 60
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_SUB_CO_U32      24, 24, R_IMM(4)

    R4_S_WAIT_LOADCNT    4
    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (40 + _j), R_VSRC(40 + _j), (48 + _j)
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (40 + _j)
    %assign _j _j + 1
    %endrep

    R4_S_WAIT_LOADCNT    0
    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (56 + _j), R_VSRC(56 + _j), (16 + _j)
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (56 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_BRANCH          .sk_lp4

.sk_lp2:
    R4_S_CMP_GE_U32      24, R_IMM(2)
    R4_S_CBRANCH_SCC0    .sk_lp1

    R4_S_ADD_CO_U32      26, 6, 60
    R4_S_ADD_CO_CI_U32   27, 7, R_IMM(0)

    R4_GLOBAL_LOAD_B128  40, 1, 6,  0
    R4_GLOBAL_LOAD_B128  44, 1, 6,  16
    R4_GLOBAL_LOAD_B128  48, 1, 26, 0
    R4_GLOBAL_LOAD_B128  52, 1, 26, 16

    R4_S_ADD_CO_U32      6, 26, 60
    R4_S_ADD_CO_CI_U32   7, 27, R_IMM(0)
    R4_S_SUB_CO_U32      24, 24, R_IMM(2)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (40 + _j), R_VSRC(40 + _j), (48 + _j)
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (40 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_BRANCH          .sk_lp2

.sk_lp1:
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk_done

    R4_GLOBAL_LOAD_B128  40, 1, 6, 0
    R4_GLOBAL_LOAD_B128  44, 1, 6, 16
    R4_S_ADD_CO_U32      6, 6, 60
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_SUB_CO_U32      24, 24, R_IMM(1)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (40 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_BRANCH          .sk_lp1

.sk_done:
    ; Load ALL 7 remote peer inbox pointers in bijective rotated order into s[32:45]
    R4_S_MOV_B32_LIT     24, 0x50
    R4_S_ADD_CO_U32      46, 0, 24
    R4_S_ADD_CO_CI_U32   47, 1, R_IMM(0)            ; s[46:47] = &kernarg.inbox_p0

    R4_S_XOR_B32         25, 18, R_IMM(1)           ; s25 = twin = my_rank ^ 1

    R4_S_LSHL_B32        24, 25, R_IMM(3)
    R4_S_ADD_CO_U32      26, 46, 24
    R4_S_ADD_CO_CI_U32   27, 47, R_IMM(0)
    R4_S_LOAD_B64        32, 26, 0                  ; inbox[twin]

    %assign _k 0
    %rep 3
    R4_S_ADD_CO_U32      24, 18, R_IMM((_k + 1) * 2)
    R4_S_AND_B32         24, 24, R_IMM(7)
    R4_S_LSHL_B32        24, 24, R_IMM(3)
    R4_S_ADD_CO_U32      26, 46, 24
    R4_S_ADD_CO_CI_U32   27, 47, R_IMM(0)
    R4_S_LOAD_B64        (34 + _k * 2), 26, 0
    %assign _k _k + 1
    %endrep

    %assign _k 0
    %rep 3
    R4_S_ADD_CO_U32      24, 25, R_IMM((_k + 1) * 2)
    R4_S_AND_B32         24, 24, R_IMM(7)
    R4_S_LSHL_B32        24, 24, R_IMM(3)
    R4_S_ADD_CO_U32      26, 46, 24
    R4_S_ADD_CO_CI_U32   27, 47, R_IMM(0)
    R4_S_LOAD_B64        (40 + _k * 2), 26, 0
    %assign _k _k + 1
    %endrep

    ; Pack 8 reduced F32s -> 4 sanitized BF16 dwords (v[16:19], RESERVED!)
    G1250_PACK_2F32_TO_BF16_SANITIZED 16, 32, 33, 4, 5, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 17, 34, 35, 4, 5, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 18, 36, 37, 4, 5, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 19, 38, 39, 4, 5, 28, 29, 30, 31

    ; Push offset: cur_slot_bytes + my_rank * msg_bytes + b * 2048 + sub * 512 + tid * 16
    R4_S_MUL_I32         24, 18, 50
    R4_S_ADD_CO_U32      24, 19, 24
    R4_S_LSHL_B32        25, 2, R_IMM(11)           ; b * 2048
    R4_S_ADD_CO_U32      24, 24, 25
    R4_S_LSHL_B32        25, 3, R_IMM(9)            ; sub * 512
    R4_S_ADD_CO_U32      24, 24, 25
    R4_V_ADD_NC_U32_E32  3,  24, 11                 ; v3 = push_byte_off

    R4_S_WAIT_KMCNT      0

    ; 1-Hop Direct Push to ALL 7 remote peers + self (8 x B128_SYS in parallel!)
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 32, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 34, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 36, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 38, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 40, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 42, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 44, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 48, 0

    ; ========================================================================
    ; Phase 2: Hidden clr_slot Clear + Weight Prefetches + Single-RTT AG Spin
    ; Each WG sub owns ranks {2*sub (Waves 0..3), 2*sub+1 (Waves 4..7)}!
    ; Each thread polls 1x B128_SYS (8 BF16s) and clears 1x B128_SYS in clr_slot!
    ; ========================================================================
.phase2:
    R4_S_WAIT_KMCNT      0

    ; Set s47 = 0x7FFFFFFF (for G1250_EXCHANGE_4WG_SSQ) & v25 = 0x80000000 (for clr_ssq)
    R4_S_MOV_B32_LIT     47, 0x7FFFFFFF
    R4_V_MOV_B32_E32     25, 31

    ; r = (sub << 1) | (wave_id >> 2)
    R4_S_LSHR_B32        24, 52, R_IMM(2)           ; wave_half (0 or 1)
    R4_S_LSHL_B32        25, 3,  R_IMM(1)           ; 2 * sub
    R4_S_OR_B32          24, 25, 24                 ; s24 = r (0..7)

    R4_S_MUL_I32         24, 24, 50                 ; r * msg_bytes
    R4_S_LSHL_B32        25, 2,  R_IMM(11)          ; b * 2048
    R4_S_ADD_CO_U32      24, 24, 25
    R4_S_MOV_B32_LIT     25, 127
    R4_V_AND_B32_E32     5,  25, 0                  ; tid & 127
    R4_V_LSHLREV_B32_E32 5,  R_IMM(4), 5            ; (tid & 127) * 16
    R4_V_ADD_NC_U32_E32  10, 24, 5                  ; v10 = base_rank_off

    ; OPT 1: Issue 1x clr_slot B128_SYS clear NOW (disjoint v[28:31], overlaps XGMI RTT!)
    R4_V_ADD_NC_U32_E32  9,  20, 10
    R4_V_MOV_B32_LIT     28, 0x80008000
    R4_V_MOV_B32_LIT     29, 0x80008000
    R4_V_MOV_B32_LIT     30, 0x80008000
    R4_V_MOV_B32_LIT     31, 0x80008000
    G1250_GLOBAL_STORE_B128_SYS 9, 28, 48, 0

    ; OPT 2: Prefetch post_ffn_w (v[20:23]) & res_gate_w (v[56:59]) during XGMI RTT!
    R4_GLOBAL_LOAD_B128  20, 11, 10, 0              ; post_ffn_w[sub*2048 + tid*8 .. +7]
    R4_GLOBAL_LOAD_B128  56, 11, 12, 0              ; res_gate_w[sub*2048 + tid*8 .. +7]

    R4_V_ADD_NC_U32_E32  9,  19, 10                 ; v9 = cur_slot_bytes + base_rank_off
    R4_S_MOV_B32_LIT     51, 0x04000000

.ag_spin:
    G1250_GLOBAL_LOAD_B128_SYS 40, 9, 48, 0         ; 8 BF16s from own inbox
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 4
    R4_V_LSHLREV_B32_E32 (32 + _d * 2),     R_IMM(16), (40 + _d)
    R4_V_CMP_EQ_U32_E32  31, (32 + _d * 2)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay
    R4_V_AND_B32_E32     (32 + _d * 2 + 1), 29, (40 + _d)
    R4_V_CMP_EQ_U32_E32  31, (32 + _d * 2 + 1)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay
    %assign _d _d + 1
    %endrep
    R4_S_BRANCH          .ag_got

.ag_spin_delay:
    R4_S_NOP             7
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ag_spin
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.ag_got:
    ; ========================================================================
    ; Phase 3a: Input-Scaled Zero-Centered post_ffn_norm (4-WG Lamport sum_sq)
    ; post_ffn_w ALREADY in v[20:23] (zero load wait!)
    ; ========================================================================
    R4_V_MOV_B32_E32     2, R_IMM(0)

    %assign _d 0
    %rep 4
    R4_V_LSHLREV_B32_E32 4, R_IMM(16), (20 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (32 + _d * 2),     R_VSRC(32 + _d * 2),     4
    R4_V_FMAC_F32_E32    2, R_VSRC(32 + _d * 2),     (32 + _d * 2)
    R4_V_AND_B32_E32     4, 29, (20 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (32 + _d * 2 + 1), R_VSRC(32 + _d * 2 + 1), 4
    R4_V_FMAC_F32_E32    2, R_VSRC(32 + _d * 2 + 1), (32 + _d * 2 + 1)
    %assign _d _d + 1
    %endrep

    G1250_EXCHANGE_4WG_SSQ 0, 0

    ; Prefetch x_hidden[0..7] -> v[40:47] while computing inv_rms_post & scaling v[32:39]!
    R4_GLOBAL_LOAD_B128  40, 1, 4, 0
    R4_GLOBAL_LOAD_B128  44, 1, 4, 16

    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 21
    R4_V_RSQ_F32_E32     2, R_VSRC(2)
    %assign _j 0
    %rep 8
    R4_V_MUL_F32_E32     (32 + _j), R_VSRC(32 + _j), 2
    %assign _j _j + 1
    %endrep

    ; ========================================================================
    ; Phase 3b: Double-Buffered x_hidden + 4-Way Interleaved res_gate_ffn
    ; res_gate_w ALREADY in v[56:59], x_hidden ALREADY in-flight -> v[40:47]!
    ; ========================================================================
    R4_V_MOV_B32_E32     2, R_IMM(0)

    R4_S_WAIT_LOADCNT    1
    G1250_RES_GATE_4ELEM 56, 57, 40, 32
    G1250_GLOBAL_STORE_B128 1, 32, 4, 0

    R4_S_WAIT_LOADCNT    0
    G1250_RES_GATE_4ELEM 58, 59, 44, 36
    G1250_GLOBAL_STORE_B128 1, 36, 4, 16

    ; Optional fused DFlash2 tap copy (when tap_dst != 0 at kernarg +0xA0 and b < 8)
    ; taps_ctx layout: [8, 5, 8192] F32; caller passes taps_ctx + tap_idx * 32768
    R4_S_LOAD_B64        40, 0, 0xA0
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          42, 40, 41
    R4_S_CMP_EQ_U32      42, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_tap_copy
    R4_S_CMP_LT_U32      2, R_IMM(8)
    R4_S_CBRANCH_SCC0    .skip_tap_copy
    R4_S_MOV_B32_LIT     42, (5 * 32768)
    R4_S_MUL_I32         42, 2, 42                  ; b * 5 * 32768
    R4_S_LSHL_B32        43, 3, R_IMM(13)           ; sub * 8192
    R4_S_ADD_CO_U32      42, 42, 43
    R4_S_ADD_CO_U32      40, 40, 42
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)
    G1250_GLOBAL_STORE_B128 1, 32, 40, 0
    G1250_GLOBAL_STORE_B128 1, 36, 40, 16
.skip_tap_copy:

    ; ========================================================================
    ; Phase 3c: Optional Next-Layer input_layernorm (4-WG Lamport sum_sq -> out_bf16)
    ; Overlap next_inorm_w load with 4-WG ssq exchange; non-destructive pack!
    ; ========================================================================
    R4_S_CMP_EQ_U32      54, R_IMM(0)
    R4_S_CBRANCH_SCC0    .do_next_inorm
    ; Clear clr_ssq+16 on L61 so next step's L1 sees clean 0x80000000 sentinel!
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 44, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_l61_clr
    G1250_GLOBAL_STORE_B32_DEV 6, 25, 56, 16
.skip_l61_clr:
    R4_S_MOV_B32         S_EXEC_LO, 44
    R4_S_BRANCH          .done
.do_next_inorm:

    R4_GLOBAL_LOAD_B128  60, 11, 14, 0              ; next_inorm_w[sub*2048 + tid*8 .. +7]

    G1250_EXCHANGE_4WG_SSQ 16, 0

    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 22
    R4_V_RSQ_F32_E32     2, R_VSRC(2)

    ; s44 = 1.0f for ZC input_layernorm, 0.0f for STANDARD L61 final_norm
    R4_S_MOV_B32_LIT     44, 0x3F800000
    R4_S_CMP_EQ_U32      61, R_IMM(0)
    R4_S_CBRANCH_SCC1    .zc_add_ok
    R4_S_MOV_B32         44, R_IMM(0)
.zc_add_ok:

    R4_S_WAIT_LOADCNT    0

    ; Non-destructive compute + RNE pack -> v[48:51] (does NOT touch v[32:39]!)
    %assign _d 0
    %rep 4
    R4_V_LSHLREV_B32_E32 4, R_IMM(16), (60 + _d)
    R4_V_ADD_F32_E32     4, 44, 4
    R4_V_MUL_F32_E32     40, R_VSRC(32 + _d * 2), 4
    R4_V_MUL_F32_E32     40, R_VSRC(40), 2

    R4_V_AND_B32_E32     4, 29, (60 + _d)
    R4_V_ADD_F32_E32     4, 44, 4
    R4_V_MUL_F32_E32     41, R_VSRC(32 + _d * 2 + 1), 4
    R4_V_MUL_F32_E32     41, R_VSRC(41), 2

    G1250_PACK_2F32_TO_BF16_RO (48 + _d), 40, 41, 4, 5, 26, 28, 29
    %assign _d _d + 1
    %endrep

    G1250_GLOBAL_STORE_B128 11, 48, 8, 0

.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
