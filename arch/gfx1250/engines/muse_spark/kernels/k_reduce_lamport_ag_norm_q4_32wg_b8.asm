; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_reduce_lamport_ag_norm_q4_32wg_b8.asm
; 32-WG (4 WGs/token) 1-Hop Direct 7-Peer Lamport 4-in-1 Pre-Expert Tail (#9):
; Split-K Reduction (sk, pre_expert_proj slice [col_offset + sub*128 .. +127])
; + 1-Hop Zero-Barrier 8-GPU Lamport B64 BF16 AllGather (512 -> 4096, 1 RTT!)
; + Zero-Centered pre_expert_norm (RMSNorm dim=4096, eps=1e-5, 32B LDS + 4-WG ssq)
; + Dynamic OCP MXFP4 Quant (out_fp4 + out_scale, L1..60, 4 exact g=32 blocks/wave!)
; AND/OR Optional RNE BF16 Output (out_bf16, L0/L61)
; Target: 8x gfx1250, Wave32, 1-hop full-mesh UALoE+DPX
;
; Why 32-WG Single-Kernel Wins vs 8-WG 1-Hop:
; - 4 WGs/token (32 WGs at B=8) unlocks 4x UALoE injection concurrency:
; each WG sub=0..3 reduces/pushes 128 cols (Wave 0, 32x B64_SYS) to all 7 peers
; + self simultaneously from 32 CUs!
; - Each WG sub=0..3 owns 1024 contiguous cols = 2 peer slices (2*sub, 2*sub+1)
; = 32 exact MXFP4 g=32 blocks (4 blocks/Wave32, ZERO cross-WG quant dependency!).
; - Each thread owns 4 elements = 1x B64_SYS poll, 1x B64_SYS hidden clr_slot clear,
; 1x B64 hidden pre_norm_w prefetch, 64 VGPRs, 1 single final S_WAIT_STORECNT 0.
;
; Kernarg (160B, 16B-aligned):
; +0x00: u64 out_fp4 (u8[B, 2048] ws.expert_fp4; 0 to skip MXFP4 quant)
; +0x08: u64 out_scale (u8[B, 128] ws.expert_scale; ignored if out_fp4 == 0)
; +0x10: u64 out_bf16 (bf16[B, 4096] ws.x_bf16; 0 to skip BF16 store)
; +0x18: u64 sk_partials (f32[split_k, B, row_stride] ws.sk_partials)
; +0x20: u64 pre_norm_w (bf16[4096] pre_expert_norm.weight; 0 to skip norm)
; +0x28: u32 B (batch size, 1..16)
; +0x2C: u32 split_k (>= 1, e.g. 8)
; +0x30: u32 row_stride (768 for fused Router[256]||PreExp[512])
; +0x34: u32 col_offset (256 for fused Router[256]||PreExp[512])
; +0x38: u32 my_rank (0..7)
; +0x3C: u32 cur_slot_bytes ((call_idx % 3) * 8 * (B * 512 * 2))
; +0x40: u32 clr_slot_bytes (((call_idx + 2) % 3) * 8 * (B * 512 * 2))
; +0x44: f32 eps (pre_expert_norm eps, 1e-5f = 0x3727C5AC)
; +0x48: u64 _pad
; +0x50..+0x88: u64 inbox_p0..inbox_p7 (g_lamp_ag512_inboxes[0..7])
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
%endif

%macro G1250_GLOBAL_STORE_B32_SYS 4     ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B64_SYS 4      ; vdst (2 regs), vaddr, saddr, offset
    dd (0xEE054000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B64_SYS 4     ; vaddr, vdata (2 regs), saddr, offset
    dd (0xEE06C000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B64 4         ; vaddr, vdata (2 regs), saddr, offset
    dd (0xEE06C000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B128_SYS 4     ; vdst (4 regs), vaddr, saddr, offset
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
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
; Args: %1 = sub_off (0), %2 = 1 (keep trailing S_BARRIER)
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

    G1250_GLOBAL_STORE_B32_SYS 7, 24, 56, (%1)
    G1250_GLOBAL_STORE_B32_SYS 6, 25, 56, (%1)

%%ssq_spin:
    G1250_GLOBAL_LOAD_B128_SYS 40, 8, 56, (%1)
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
    R4_S_NOP             15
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
    R4_DS_STORE_B32      15, 40, 0
    R4_S_WAIT_DSCNT      0

%%skip_ssq_exch:
    R4_S_MOV_B32         S_EXEC_LO, 44
    R4_S_BARRIER

    R4_DS_LOAD_B32       2, 15, 0
    R4_S_WAIT_DSCNT      0
%if %2 != 0
    R4_S_BARRIER
%endif
%endmacro

; Nearest-E2M1 quantize & pack 1 F32 (v_in) into v_acc at shift_bits
; Uses v37 = inv_scale, s22 = 0x7FFFFFFF, s57..s63 = thresholds, v56..v62 = 1..7
%macro G1250_QUANT_E2M1_PACK 3          ; v_in, v_acc, shift_bits
    R4_V_MUL_F32_E32     5, R_VSRC(37), %1
    R4_V_LSHRREV_B32_E32 6, R_IMM(28), 5
    R4_V_AND_B32_E32     6, R_IMM(8), 6
    R4_V_AND_B32_E32     7, 22, 5
    R4_V_MOV_B32_E32     8, R_IMM(0)

    R4_V_CMP_LT_F32_E32  57, 7
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 56
    R4_V_CMP_LT_F32_E32  58, 7
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 57
    R4_V_CMP_LT_F32_E32  59, 7
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 58
    R4_V_CMP_LT_F32_E32  60, 7
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 59
    R4_V_CMP_LT_F32_E32  61, 7
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 60
    R4_V_CMP_LT_F32_E32  62, 7
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 61
    R4_V_CMP_LT_F32_E32  63, 7
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 62

    R4_V_OR_B32_E32      8, R_VSRC(6), 8
%if %3 == 0
    R4_V_MOV_B32_E32     %2, R_VSRC(8)
%else
    R4_V_LSHLREV_B32_E32 8, R_IMM(%3), 8
    R4_V_OR_B32_E32      %2, R_VSRC(%2), 8
%endif
%endmacro

GFX1250_KERNEL_DESC 256, 160, 32, 64, 0, 0x80
times (256 - 64) db 0

    ; Decompose tgid = b * 4 + sub: s2 = b (0..B-1), s3 = sub (0..3)
    R4_S_LSHR_B32        2, S_TTMP9, R_IMM(2)
    R4_S_AND_B32         3, S_TTMP9, R_IMM(3)

    ; Load kernargs (+0x00..+0x47 and +0x90..+0x9F)
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B64        20, 0, 64
    R4_S_LOAD_B128       56, 0, 0x90
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 14
    R4_S_CBRANCH_SCC1    .b_ok
    R4_S_ENDPGM
.b_ok:

    R4_S_OR_B32          54, 12, 13                 ; s54 = (pre_norm_w != 0)
    R4_S_OR_B32          55, 8,  9                  ; s55 = (out_bf16 != 0)
    R4_S_OR_B32          60, 4,  5                  ; s60 = (out_fp4 != 0)

    ; Load own inbox pointer into s[48:49]
    R4_S_MOV_B32_LIT     25, 0x50
    R4_S_LSHL_B32        24, 18, R_IMM(3)
    R4_S_ADD_CO_U32      24, 24, 25
    R4_S_ADD_CO_U32      26, 0, 24
    R4_S_ADD_CO_CI_U32   27, 1, R_IMM(0)
    R4_S_LOAD_B64        48, 26, 0                  ; s[48:49] = inbox[my_rank]

    ; Advance per-(b, sub) pointers:
    ; out_fp4 += b * 2048 + sub * 512
    ; out_scale += b * 128 + sub * 32
    ; out_bf16 += b * 8192 + sub * 2048
    ; pre_norm_w += sub * 2048
    ; sk_partials+= (b * row_stride + col_offset + sub * 128) * 4
    R4_S_LSHL_B32        24, 2, R_IMM(11)           ; b * 2048
    R4_S_LSHL_B32        25, 3, R_IMM(9)            ; sub * 512
    R4_S_ADD_CO_U32      24, 24, 25
    R4_S_ADD_CO_U32      4,  4,  24
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_S_LSHL_B32        24, 2, R_IMM(7)            ; b * 128
    R4_S_LSHL_B32        25, 3, R_IMM(5)            ; sub * 32
    R4_S_ADD_CO_U32      24, 24, 25
    R4_S_ADD_CO_U32      6,  6,  24
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    R4_S_LSHL_B32        24, 2, R_IMM(13)           ; b * 8192
    R4_S_LSHL_B32        25, 3, R_IMM(11)           ; sub * 2048
    R4_S_ADD_CO_U32      24, 24, 25
    R4_S_ADD_CO_U32      8,  8,  24
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    R4_S_ADD_CO_U32      12, 12, 25                 ; pre_norm_w += sub * 2048
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_S_MUL_I32         24, 2, 16                  ; b * row_stride
    R4_S_ADD_CO_U32      24, 24, 17                 ; + col_offset
    R4_S_LSHL_B32        25, 3, R_IMM(7)            ; sub * 128
    R4_S_ADD_CO_U32      24, 24, 25
    R4_S_LSHL_B32        24, 24, R_IMM(2)           ; * 4 bytes
    R4_S_ADD_CO_U32      10, 10, 24
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_LSHL_B32        50, 14, R_IMM(10)          ; s50 = msg_bytes = B * 1024
    R4_S_MUL_I32         53, 14, 16
    R4_S_LSHL_B32        53, 53, R_IMM(2)           ; s53 = sk_slice_bytes = B * row_stride * 4

    R4_S_MOV_B32_LIT     28, 0x00007FFF
    R4_S_MOV_B32_LIT     29, 0xFFFF0000
    R4_S_MOV_B32_LIT     30, 0x00008000
    R4_S_MOV_B32_LIT     31, 0x80000000

    R4_V_LSHLREV_B32_E32 1,  R_IMM(4), 0            ; v1 = tid * 16 (4 F32s = 16B)
    R4_V_LSHLREV_B32_E32 11, R_IMM(3), 0            ; v11 = tid * 8 (4 BF16s = 8B)
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0            ; v12 = wave_id (0..7)
    R4_V_READFIRSTLANE_B32 52, 12                   ; s52 = wave_id (0..7)
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12           ; v12 = wave_id * 4
    R4_V_AND_B32_E32     13, R_IMM(31), 0           ; v13 = lane (0..31)
    R4_V_MOV_B32_LIT     14, 0x39800000             ; v14 = 1.0f / 4096.0f
    R4_V_MOV_B32_E32     15, R_IMM(0)               ; v15 = 0

    ; Precompute ssq_scratch byte offsets (32B per token, +0..+15):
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
    ; 32 lanes x 4 floats = 128 cols = [col_offset + sub*128 .. +127] -> 4x UALoE!
    ; ========================================================================
    R4_S_CMP_EQ_U32      52, R_IMM(0)
    R4_S_CBRANCH_SCC0    .phase2

    R4_V_MOV_B32_E32     32, R_IMM(0)
    R4_V_MOV_B32_E32     33, R_IMM(0)
    R4_V_MOV_B32_E32     34, R_IMM(0)
    R4_V_MOV_B32_E32     35, R_IMM(0)

    R4_S_MOV_B32         24, 15                     ; s24 = rem = split_k

.sk_lp2:
    R4_S_CMP_GE_U32      24, R_IMM(2)
    R4_S_CBRANCH_SCC0    .sk_lp1

    R4_S_ADD_CO_U32      26, 10, 53
    R4_S_ADD_CO_CI_U32   27, 11, R_IMM(0)

    R4_GLOBAL_LOAD_B128  48, 1, 10, 0
    R4_GLOBAL_LOAD_B128  52, 1, 26, 0

    R4_S_ADD_CO_U32      10, 26, 53
    R4_S_ADD_CO_CI_U32   11, 27, R_IMM(0)
    R4_S_SUB_CO_U32      24, 24, R_IMM(2)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 4
    R4_V_ADD_F32_E32     (48 + _j), R_VSRC(48 + _j), (52 + _j)
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (48 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_BRANCH          .sk_lp2

.sk_lp1:
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk_done

    R4_GLOBAL_LOAD_B128  48, 1, 10, 0
    R4_S_ADD_CO_U32      10, 10, 53
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_SUB_CO_U32      24, 24, R_IMM(1)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 4
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (48 + _j)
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

    ; Pack 4 reduced F32s -> 2 sanitized BF16 dwords (v[16:17], RESERVED!)
    G1250_PACK_2F32_TO_BF16_SANITIZED 16, 32, 33, 4, 5, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 17, 34, 35, 4, 5, 28, 29, 30, 31

    ; Push offset: cur_slot_bytes + my_rank * msg_bytes + b * 1024 + sub * 256 + tid * 8
    R4_S_MUL_I32         24, 18, 50
    R4_S_ADD_CO_U32      24, 19, 24
    R4_S_LSHL_B32        25, 2, R_IMM(10)           ; b * 1024
    R4_S_ADD_CO_U32      24, 24, 25
    R4_S_LSHL_B32        25, 3, R_IMM(8)            ; sub * 256
    R4_S_ADD_CO_U32      24, 24, 25
    R4_V_ADD_NC_U32_E32  3,  24, 11                 ; v3 = push_byte_off

    R4_S_WAIT_KMCNT      0

    ; 1-Hop Direct Push to ALL 7 remote peers + self (8 x B64_SYS in parallel!)
    G1250_GLOBAL_STORE_B64_SYS 3, 16, 32, 0
    G1250_GLOBAL_STORE_B64_SYS 3, 16, 34, 0
    G1250_GLOBAL_STORE_B64_SYS 3, 16, 36, 0
    G1250_GLOBAL_STORE_B64_SYS 3, 16, 38, 0
    G1250_GLOBAL_STORE_B64_SYS 3, 16, 40, 0
    G1250_GLOBAL_STORE_B64_SYS 3, 16, 42, 0
    G1250_GLOBAL_STORE_B64_SYS 3, 16, 44, 0
    G1250_GLOBAL_STORE_B64_SYS 3, 16, 48, 0

    ; ========================================================================
    ; Phase 2: Hidden clr_slot Clear + pre_norm_w Prefetch + Single-RTT AG Spin
    ; Each WG sub owns ranks {2*sub (Waves 0..3), 2*sub+1 (Waves 4..7)}!
    ; ========================================================================
.phase2:
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     47, 0x7FFFFFFF             ; s47 for G1250_EXCHANGE_4WG_SSQ
    R4_V_MOV_B32_E32     25, 31                     ; v25 = 0x80000000 for clr_ssq

    ; r = (sub << 1) | (wave_id >> 2)
    R4_S_LSHR_B32        24, 52, R_IMM(2)           ; wave_half (0 or 1)
    R4_S_LSHL_B32        25, 3,  R_IMM(1)           ; 2 * sub
    R4_S_OR_B32          24, 25, 24                 ; s24 = r (0..7)

    R4_S_MUL_I32         24, 24, 50                 ; r * msg_bytes
    R4_S_LSHL_B32        25, 2,  R_IMM(10)          ; b * 1024
    R4_S_ADD_CO_U32      24, 24, 25
    R4_S_MOV_B32_LIT     25, 127
    R4_V_AND_B32_E32     5,  25, 0                  ; tid & 127
    R4_V_LSHLREV_B32_E32 5,  R_IMM(3), 5            ; (tid & 127) * 8
    R4_V_ADD_NC_U32_E32  10, 24, 5                  ; v10 = base_rank_off

    ; OPT 1: Issue 1x clr_slot B64_SYS clear NOW (disjoint v[20:21], overlaps XGMI RTT!)
    R4_V_ADD_NC_U32_E32  9,  20, 10
    R4_V_MOV_B32_LIT     20, 0x80008000
    R4_V_MOV_B32_LIT     21, 0x80008000
    G1250_GLOBAL_STORE_B64_SYS 9, 20, 48, 0

    ; OPT 2: Prefetch pre_norm_w (v[26:27]) during XGMI RTT if pre_norm_w != 0!
    R4_S_CMP_EQ_U32      54, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_w_prefetch
    R4_GLOBAL_LOAD_B64   26, 11, 12, 0
.skip_w_prefetch:

    R4_V_ADD_NC_U32_E32  9,  19, 10                 ; v9 = cur_slot_bytes + base_rank_off
    R4_S_MOV_B32_LIT     51, 0x04000000

.ag_spin:
    G1250_GLOBAL_LOAD_B64_SYS 48, 9, 48, 0          ; 4 BF16s from own inbox
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 2
    R4_V_LSHLREV_B32_E32 (32 + _d * 2),     R_IMM(16), (48 + _d)
    R4_V_CMP_EQ_U32_E32  31, (32 + _d * 2)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay
    R4_V_AND_B32_E32     (32 + _d * 2 + 1), 29, (48 + _d)
    R4_V_CMP_EQ_U32_E32  31, (32 + _d * 2 + 1)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay
    %assign _d _d + 1
    %endrep
    R4_S_BRANCH          .ag_got

.ag_spin_delay:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ag_spin
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.ag_got:
    ; ========================================================================
    ; Phase 3a: Zero-Centered pre_expert_norm (dim=4096, eps=s21, 4-WG ssq)
    ; pre_norm_w ALREADY in v[26:27] (zero load wait!)
    ; ========================================================================
    R4_S_CMP_EQ_U32      54, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_norm

    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_FMAC_F32_E32    2, R_VSRC(32), 32
    R4_V_FMAC_F32_E32    2, R_VSRC(33), 33
    R4_V_FMAC_F32_E32    2, R_VSRC(34), 34
    R4_V_FMAC_F32_E32    2, R_VSRC(35), 35

    G1250_EXCHANGE_4WG_SSQ 0, 1

    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 21
    R4_V_RSQ_F32_E32     2, R_VSRC(2)

    %assign _d 0
    %rep 2
    R4_V_LSHLREV_B32_E32 4, R_IMM(16), (26 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (32 + _d * 2),     R_VSRC(32 + _d * 2),     4
    R4_V_MUL_F32_E32     (32 + _d * 2),     R_VSRC(32 + _d * 2),     2
    R4_V_AND_B32_E32     4, 29, (26 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (32 + _d * 2 + 1), R_VSRC(32 + _d * 2 + 1), 4
    R4_V_MUL_F32_E32     (32 + _d * 2 + 1), R_VSRC(32 + _d * 2 + 1), 2
    %assign _d _d + 1
    %endrep

.skip_norm:
    ; ========================================================================
    ; Phase 3b: Optional BF16 Store (out_bf16 != 0, L0/L61)
    ; ========================================================================
    R4_S_CMP_EQ_U32      55, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_bf16

    G1250_PACK_2F32_TO_BF16_RO 48, 32, 33, 4, 5, 6, 28, 29
    G1250_PACK_2F32_TO_BF16_RO 49, 34, 35, 4, 5, 6, 28, 29

    G1250_GLOBAL_STORE_B64 11, 48, 8, 0

.skip_bf16:
    ; ========================================================================
    ; Phase 3c: Optional OCP MXFP4 Quant + Store (out_fp4 != 0, L1..60)
    ; 8 consecutive threads (lanes 0..7, 8..15, 16..23, 24..31) = 32 elems = 1 block!
    ; ========================================================================
    R4_S_CMP_EQ_U32      60, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    R4_S_MOV_B32_LIT     22, 0x7FFFFFFF

    R4_V_AND_B32_E32     4, 22, 32
    R4_V_AND_B32_E32     5, 22, 33
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 5
    R4_V_AND_B32_E32     5, 22, 34
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 5
    R4_V_AND_B32_E32     5, 22, 35
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 5

    ; 3-step intra-wave max_abs across 8 lanes (lane ^ 1, ^ 2, ^ 4)
    R4_V_XOR_B32_E32     5, R_IMM(1), 13
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 5
    R4_DS_BPERMUTE_B32   6, 5, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 6

    R4_V_XOR_B32_E32     5, R_IMM(2), 13
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 5
    R4_DS_BPERMUTE_B32   6, 5, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 6

    R4_V_XOR_B32_E32     5, R_IMM(4), 13
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 5
    R4_DS_BPERMUTE_B32   6, 5, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 6

    ; Exact OCP E8M0 scale -> v36; inv_scale -> v37
    R4_V_LSHRREV_B32_E32 36, R_IMM(23), 4
    R4_V_MOV_B32_E32     5, R_IMM(3)
    R4_V_CMP_LT_U32_E32  R_IMM(2), 36
    R4_V_CNDMASK_B32_E32 36, R_VSRC(5), 36
    R4_V_MOV_B32_E32     5, R_IMM(2)
    R4_V_SUB_NC_U32_E32  36, R_VSRC(36), 5

    R4_S_MOV_B32_LIT     23, 254
    R4_V_SUB_NC_U32_E32  37, 23, 36
    R4_V_LSHLREV_B32_E32 37, R_IMM(23), 37

    R4_S_MOV_B32_LIT     57, 0x3E800000
    R4_S_MOV_B32_LIT     58, 0x3F400000
    R4_S_MOV_B32_LIT     59, 0x3FA00000
    R4_S_MOV_B32_LIT     60, 0x3FE00000
    R4_S_MOV_B32_LIT     61, 0x40200000
    R4_S_MOV_B32_LIT     62, 0x40600000
    R4_S_MOV_B32_LIT     63, 0x40A00000
    R4_V_MOV_B32_E32     56, R_IMM(1)
    R4_V_MOV_B32_E32     57, R_IMM(2)
    R4_V_MOV_B32_E32     58, R_IMM(3)
    R4_V_MOV_B32_E32     59, R_IMM(4)
    R4_V_MOV_B32_E32     60, R_IMM(5)
    R4_V_MOV_B32_E32     61, R_IMM(6)
    R4_V_MOV_B32_E32     62, R_IMM(7)

    ; Quantize 4 elements -> 16-bit packed nibbles in v38
    G1250_QUANT_E2M1_PACK 32, 38, 0
    G1250_QUANT_E2M1_PACK 33, 38, 4
    G1250_QUANT_E2M1_PACK 34, 38, 8
    G1250_QUANT_E2M1_PACK 35, 38, 12

    ; Pair even/odd lanes (lane ^ 1) -> 32-bit coalesced store on even lanes!
    R4_V_XOR_B32_E32     5, R_IMM(1), 13
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 5
    R4_DS_BPERMUTE_B32   39, 5, 38
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 39, R_IMM(16), 39
    R4_V_OR_B32_E32      38, R_VSRC(38), 39

    R4_V_AND_B32_E32     5, R_IMM(1), 13
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 5
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_fp4_st
    R4_V_LSHLREV_B32_E32 5, R_IMM(1), 0             ; tid * 2 (4B per even lane)
    R4_GLOBAL_STORE_B32  5, 38, 4, 0
.skip_fp4_st:
    R4_S_MOV_B32         S_EXEC_LO, 24

    ; Pack 4 E8M0 scale bytes per Wave32 into lane 0 (lane ^ 8, lane ^ 16) -> 1x B32 store!
    R4_V_XOR_B32_E32     5, R_IMM(8), 13
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 5
    R4_DS_BPERMUTE_B32   6, 5, 36
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 6, R_IMM(8), 6
    R4_V_OR_B32_E32      36, R_VSRC(36), 6

    R4_V_XOR_B32_E32     5, R_IMM(16), 13
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 5
    R4_DS_BPERMUTE_B32   6, 5, 36
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 6, R_IMM(16), 6
    R4_V_OR_B32_E32      36, R_VSRC(36), 6

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_scale_st
    R4_GLOBAL_STORE_B32  12, 36, 6, 0               ; v12 = wave_id * 4
.skip_scale_st:
    R4_S_MOV_B32         S_EXEC_LO, 24

.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
