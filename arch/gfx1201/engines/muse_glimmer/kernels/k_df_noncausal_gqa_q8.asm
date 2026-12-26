; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; muse_glimmer/kernels/k_df_noncausal_gqa_q8.asm
; Cooperative 8-Wave LDS-Tiled DFlash-2 Non-Causal SWA-2048 GQA SDPA + Q8_1!
;
; Eliminates 8x of the 64x KV read amplification + replaces scalar u16 loads
; with coalesced b32 loads into 8 KiB LDS (16 KV positions/tile, 8 waves/WG):
;   - 64 WGs total for B=16: 8 KV heads x 8 row-pairs (1 WG/CU on R9700!)
;   - Each WG has 8 waves (block_x=256): 2 rows x 4 Q-heads sharing 1 KV head
;   - 100% bit-exact FP32 dot/softmax/O math & 100% auto-translates to gfx1151!
;
; Kernarg (72B): +0x00 out_q8, +0x08 Q_buf, +0x10 K_buf, +0x18 V_buf,
;   +0x20 K_cache, +0x28 V_cache (4 MiB/slot, 2048x8x128 fp16),
;   +0x30 base_pos, +0x34 slot_id (solo), +0x38 K,
;   +0x3C rp_per_slot (0 = solo; (K+1)>>1 = batched), +0x40 row_meta.
; Launch: block_x = 256, grid_x = M * ((K + 1) >> 1) * 8 * 256, lds_bytes = 8192
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 72, 8192, 40, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out_q8, s[6:7]=Q, s[8:9]=K_buf, s[10:11]=V_buf
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=Kc, s[14:15]=Vc, s16=base_pos, s17=slot, s18=K, s19=rp_per_slot
    R4_S_WAIT_KMCNT      0

    ; WG decomposition: kvh = tgid & 7 (0..7), rp_global = tgid >> 3
    R4_S_AND_B32         22, 2, R_IMM(7)            ; s22 = kvh (0..7)
    R4_S_LSHR_B32        23, 2, R_IMM(3)            ; s23 = rp_global
    R4_S_MOV_B32         34, R_IMM(0)               ; s34 = slot_row0 = 0 (solo default)
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC1    .solo_rp

    ; Batched mode: m = rp_global / rp_per_slot, local_rp = rp_global % rp_per_slot
    R4_S_MOV_B32         24, R_IMM(0)
.div_rp_lp:
    R4_S_CMP_LT_U32      23, 19
    R4_S_CBRANCH_SCC1    .div_rp_done
    R4_S_SUB_CO_U32      23, 23, 19
    R4_S_ADD_CO_U32      24, 24, R_IMM(1)
    R4_S_BRANCH          .div_rp_lp
.div_rp_done:
    R4_S_MUL_I32         34, 24, 18                 ; s34 = slot_row0 = m * K
    R4_S_LOAD_B64        26, 0, 64                  ; s[26:27] = row_meta
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        25, 34, R_IMM(3)
    R4_S_ADD_CO_U32      26, 26, 25
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_LOAD_B64        16, 26, 0                  ; s16 = base_pos, s17 = slot_id
    R4_S_WAIT_KMCNT      0

.solo_rp:
    R4_S_LSHL_B32        19, 23, R_IMM(1)           ; s19 = local_row0 = local_rp * 2

    ; Wave decomposition: wave_id = tid >> 5 (0..7), lane = tid & 31
    R4_V_LSHRREV_B32_E32 28, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 23, 28                   ; s23 = wave_id (0..7)
    R4_S_LSHR_B32        20, 23, R_IMM(2)           ; r_off (0 or 1)
    R4_S_ADD_CO_U32      20, 19, 20                 ; s20 = local_row = local_row0 + r_off (0..K-1)
    R4_S_AND_B32         21, 23, R_IMM(3)           ; q_sub (0..3)
    R4_S_LSHL_B32        24, 22, R_IMM(2)           ; kvh * 4
    R4_S_ADD_CO_U32      21, 24, 21                 ; s21 = h = kvh*4 + q_sub (0..31)
    R4_S_ADD_CO_U32      25, 34, 20                 ; s25 = global_row = slot_row0 + local_row

    ; out_q8 += global_row * 5120
    R4_S_MOV_B32_LIT     23, 5120
    R4_S_MUL_I32         23, 25, 23
    R4_S_ADD_CO_U32      4, 4, 23
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Q_ptr = Q_buf + global_row * 16384 + h * 512
    R4_S_LSHL_B32        23, 25, R_IMM(14)
    R4_S_LSHL_B32        24, 21, R_IMM(9)
    R4_S_ADD_CO_U32      23, 23, 24
    R4_S_ADD_CO_U32      6, 6, 23
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; K_buf/V_buf += slot_row0 * 4096 + kvh * 512 (F32)
    R4_S_LSHL_B32        23, 34, R_IMM(12)
    R4_S_LSHL_B32        24, 22, R_IMM(9)
    R4_S_ADD_CO_U32      23, 23, 24
    R4_S_ADD_CO_U32      8, 8, 23
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 23
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; K_cache/V_cache += slot_id * 4 MiB + kvh * 256 (F16)
    R4_S_LSHL_B32        23, 17, R_IMM(22)
    R4_S_LSHL_B32        24, 22, R_IMM(8)
    R4_S_ADD_CO_U32      23, 23, 24
    R4_S_ADD_CO_U32      12, 12, 23
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 23
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    ; Per-lane addressing
    R4_V_AND_B32_E32     29, R_IMM(31), 0           ; v29 = lane (0..31)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 29            ; v1  = lane * 4 (F32)

    ; v24 = (lane & ~1) * 2 (4B-aligned LDS read base for F16 pairs); v30 = (lane & 1) * 16
    R4_S_MOV_B32_LIT     23, 0xFFFFFFFE
    R4_V_AND_B32_E32     24, 23, 29
    R4_V_LSHLREV_B32_E32 24, R_IMM(1), 24           ; v24 = (lane & ~1) * 2
    R4_V_AND_B32_E32     30, R_IMM(1), 29
    R4_V_LSHLREV_B32_E32 30, R_IMM(4), 30           ; v30 = (lane & 1) * 16

    ; Cooperative 16-pos KV tile load addressing (256 threads = 16 pos x 16 d_chunks x 16B)
    R4_V_LSHRREV_B32_E32 31, R_IMM(4), 0            ; v31 = t_sub (0..15)
    R4_V_AND_B32_E32     26, R_IMM(15), 0           ; d_sub (0..15)
    R4_V_LSHLREV_B32_E32 26, R_IMM(4), 26           ; v26 = d_sub * 16 (0..240)
    R4_V_LSHLREV_B32_E32 27, R_IMM(8), 31           ; t_sub * 256
    R4_V_ADD_NC_U32_E32  27, R_VSRC(27), 26         ; v27 = LDS store offset (0..4080)

    ; Load Q[row, h] -> v10..v13 (guarded if row < B)
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_V_MOV_B32_E32     11, R_IMM(0)
    R4_V_MOV_B32_E32     12, R_IMM(0)
    R4_V_MOV_B32_E32     13, R_IMM(0)
    R4_S_CMP_LT_U32      20, 18
    R4_S_CBRANCH_SCC0    .q_loaded
    R4_GLOBAL_LOAD_B32   10, 1, 6, 0
    R4_GLOBAL_LOAD_B32   11, 1, 6, 128
    R4_GLOBAL_LOAD_B32   12, 1, 6, 256
    R4_GLOBAL_LOAD_B32   13, 1, 6, 384
.q_loaded:

    ; Init O[0..3]=0 (v14..v17), m=-2^99 (v18), l_sum=0 (v19)
    R4_V_MOV_B32_E32     14, R_IMM(0)
    R4_V_MOV_B32_E32     15, R_IMM(0)
    R4_V_MOV_B32_E32     16, R_IMM(0)
    R4_V_MOV_B32_E32     17, R_IMM(0)
    R4_V_MOV_B32_LIT     18, 0xF1000000
    R4_V_MOV_B32_E32     19, R_IMM(0)
    R4_S_WAIT_LOADCNT    0

    ; --- Loop 1: Cooperative LDS-tiled F16 KV context [t_min .. base_pos - 1] ---
    ; t_min (s26, uniform) = max(0, base_pos + row0 - 2047)
    ; my_t_start (s27)     = max(0, base_pos + row  - 2047)
    R4_S_MOV_B32_LIT     25, 2047
    R4_S_ADD_CO_U32      23, 16, 19                 ; base_pos + row0
    R4_S_MOV_B32         26, R_IMM(0)
    R4_S_CMP_LT_U32      25, 23
    R4_S_CBRANCH_SCC0    .tmin_ok
    R4_S_SUB_CO_U32      26, 23, 25
.tmin_ok:
    R4_S_ADD_CO_U32      23, 16, 20                 ; base_pos + row
    R4_S_MOV_B32         27, R_IMM(0)
    R4_S_CMP_LT_U32      25, 23
    R4_S_CBRANCH_SCC0    .myt_ok
    R4_S_SUB_CO_U32      27, 23, 25
.myt_ok:
    R4_S_CMP_LT_U32      26, 16                     ; t_min < base_pos?
    R4_S_CBRANCH_SCC0    .ctx_done

.tile_loop:
    ; Cooperatively load 16 KV positions [t_blk .. t_blk+15] into LDS (0..4095 K, 4096..8191 V)
    R4_V_ADD_NC_U32_E32  25, 26, 31                 ; v25 = t_pos = t_blk + t_sub
    R4_V_AND_B32_E32     28, 25, 25                 ; ring_pos = t_pos & 2047
    R4_V_LSHLREV_B32_E32 28, R_IMM(11), 28          ; ring_pos * 2048
    R4_V_ADD_NC_U32_E32  28, R_VSRC(28), 26         ; v28 = global byte offset!

    R4_V_CMP_GT_U32_E32  16, 25                     ; base_pos > t_pos?
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_GLOBAL_LOAD_B32   2, 28, 12, 0
    R4_GLOBAL_LOAD_B32   3, 28, 12, 4
    R4_GLOBAL_LOAD_B32   4, 28, 12, 8
    R4_GLOBAL_LOAD_B32   5, 28, 12, 12
    R4_GLOBAL_LOAD_B32   6, 28, 14, 0
    R4_GLOBAL_LOAD_B32   7, 28, 14, 4
    R4_GLOBAL_LOAD_B32   8, 28, 14, 8
    R4_GLOBAL_LOAD_B32   9, 28, 14, 12
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_WAIT_LOADCNT    0

    R4_DS_STORE_B32      27, 2, 0
    R4_DS_STORE_B32      27, 3, 4
    R4_DS_STORE_B32      27, 4, 8
    R4_DS_STORE_B32      27, 5, 12
    R4_DS_STORE_B32      27, 6, 4096
    R4_DS_STORE_B32      27, 7, 4100
    R4_DS_STORE_B32      27, 8, 4104
    R4_DS_STORE_B32      27, 9, 4108
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Inner loop j = 0..15 (t = t_blk + j) from LDS!
    R4_S_MOV_B32         29, R_IMM(0)               ; s29 = j (0..15)
    R4_V_MOV_B32_E32     25, R_VSRC(24)             ; v25 = running LDS read addr
    R4_S_MOV_B32_LIT     33, 256
.j_loop:
    R4_S_ADD_CO_U32      30, 26, 29                 ; s30 = t = t_blk + j
    R4_S_CMP_LT_U32      30, 16                     ; t < base_pos?
    R4_S_CBRANCH_SCC0    .j_done
    R4_S_CMP_LT_U32      30, 27                     ; t < my_t_start?
    R4_S_CBRANCH_SCC1    .j_next

    R4_DS_LOAD_B32       2, 25, 0
    R4_DS_LOAD_B32       3, 25, 64
    R4_DS_LOAD_B32       4, 25, 128
    R4_DS_LOAD_B32       5, 25, 192
    R4_DS_LOAD_B32       6, 25, 4096
    R4_DS_LOAD_B32       7, 25, 4160
    R4_DS_LOAD_B32       8, 25, 4224
    R4_DS_LOAD_B32       9, 25, 4288
    R4_S_WAIT_DSCNT      0

    R4_V_LSHRREV_B32_E32 2, R_VSRC(30), 2
    R4_V_LSHRREV_B32_E32 3, R_VSRC(30), 3
    R4_V_LSHRREV_B32_E32 4, R_VSRC(30), 4
    R4_V_LSHRREV_B32_E32 5, R_VSRC(30), 5
    R4_V_LSHRREV_B32_E32 6, R_VSRC(30), 6
    R4_V_LSHRREV_B32_E32 7, R_VSRC(30), 7
    R4_V_LSHRREV_B32_E32 8, R_VSRC(30), 8
    R4_V_LSHRREV_B32_E32 9, R_VSRC(30), 9

    R4_V_CVT_F32_F16_E32 2, R_VSRC(2)
    R4_V_CVT_F32_F16_E32 3, R_VSRC(3)
    R4_V_CVT_F32_F16_E32 4, R_VSRC(4)
    R4_V_CVT_F32_F16_E32 5, R_VSRC(5)
    R4_V_CVT_F32_F16_E32 6, R_VSRC(6)
    R4_V_CVT_F32_F16_E32 7, R_VSRC(7)
    R4_V_CVT_F32_F16_E32 8, R_VSRC(8)
    R4_V_CVT_F32_F16_E32 9, R_VSRC(9)

    R4_V_MUL_F32_E32     20, R_VSRC(10), 2
    R4_V_FMAC_F32_E32    20, R_VSRC(11), 3
    R4_V_FMAC_F32_E32    20, R_VSRC(12), 4
    R4_V_FMAC_F32_E32    20, R_VSRC(13), 5
    R4_WAVE32_SUM_F32    20, 21
    R4_V_READFIRSTLANE_B32 32, 20
    R4_V_MOV_B32_E32     20, 32
    R4_V_MUL_F32_LIT     20, 0x3DB504F3, 20

    R4_V_MAX_NUM_F32_E32 21, R_VSRC(18), 20
    R4_V_SUB_F32_E32     22, R_VSRC(18), 21
    R4_V_MUL_F32_LIT     22, 0x3FB8AA3B, 22
    R4_V_EXP_F32_E32     22, R_VSRC(22)
    R4_V_SUB_F32_E32     23, R_VSRC(20), 21
    R4_V_MUL_F32_LIT     23, 0x3FB8AA3B, 23
    R4_V_EXP_F32_E32     23, R_VSRC(23)
    R4_V_MUL_F32_E32     19, R_VSRC(19), 22
    R4_V_ADD_F32_E32     19, R_VSRC(19), 23
    R4_V_MOV_B32_E32     18, R_VSRC(21)

    R4_V_MUL_F32_E32     14, R_VSRC(14), 22
    R4_V_FMAC_F32_E32    14, R_VSRC(23), 6
    R4_V_MUL_F32_E32     15, R_VSRC(15), 22
    R4_V_FMAC_F32_E32    15, R_VSRC(23), 7
    R4_V_MUL_F32_E32     16, R_VSRC(16), 22
    R4_V_FMAC_F32_E32    16, R_VSRC(23), 8
    R4_V_MUL_F32_E32     17, R_VSRC(17), 22
    R4_V_FMAC_F32_E32    17, R_VSRC(23), 9

.j_next:
    R4_V_ADD_NC_U32_E32  25, 33, 25
    R4_S_ADD_CO_U32      29, 29, R_IMM(1)
    R4_S_CMP_LT_U32      29, R_IMM(16)
    R4_S_CBRANCH_SCC1    .j_loop
.j_done:
    R4_S_BARRIER
    R4_S_ADD_CO_U32      26, 26, R_IMM(16)
    R4_S_CMP_LT_U32      26, 16
    R4_S_CBRANCH_SCC1    .tile_loop

.ctx_done:
    ; Guard inactive waves when B is odd (row >= B)
    R4_S_CMP_LT_U32      20, 18
    R4_S_CBRANCH_SCC0    .done

    ; --- Loop 2: All B draft tokens [0..B-1] (F32 K_buf/V_buf, non-causal!) ---
    R4_S_MOV_B32         26, R_IMM(0)               ; d = 0..B-1
    R4_S_MOV_B32_LIT     27, 4096                   ; stride per token in K_buf/V_buf
.dft_loop:
    R4_GLOBAL_LOAD_B32   2, 1, 8,  0
    R4_GLOBAL_LOAD_B32   3, 1, 8,  128
    R4_GLOBAL_LOAD_B32   4, 1, 8,  256
    R4_GLOBAL_LOAD_B32   5, 1, 8,  384
    R4_GLOBAL_LOAD_B32   6, 1, 10, 0
    R4_GLOBAL_LOAD_B32   7, 1, 10, 128
    R4_GLOBAL_LOAD_B32   8, 1, 10, 256
    R4_GLOBAL_LOAD_B32   9, 1, 10, 384
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     20, R_VSRC(10), 2
    R4_V_FMAC_F32_E32    20, R_VSRC(11), 3
    R4_V_FMAC_F32_E32    20, R_VSRC(12), 4
    R4_V_FMAC_F32_E32    20, R_VSRC(13), 5
    R4_WAVE32_SUM_F32    20, 21
    R4_V_READFIRSTLANE_B32 32, 20
    R4_V_MOV_B32_E32     20, 32
    R4_V_MUL_F32_LIT     20, 0x3DB504F3, 20

    R4_V_MAX_NUM_F32_E32 21, R_VSRC(18), 20
    R4_V_SUB_F32_E32     22, R_VSRC(18), 21
    R4_V_MUL_F32_LIT     22, 0x3FB8AA3B, 22
    R4_V_EXP_F32_E32     22, R_VSRC(22)
    R4_V_SUB_F32_E32     23, R_VSRC(20), 21
    R4_V_MUL_F32_LIT     23, 0x3FB8AA3B, 23
    R4_V_EXP_F32_E32     23, R_VSRC(23)
    R4_V_MUL_F32_E32     19, R_VSRC(19), 22
    R4_V_ADD_F32_E32     19, R_VSRC(19), 23
    R4_V_MOV_B32_E32     18, R_VSRC(21)

    R4_V_MUL_F32_E32     14, R_VSRC(14), 22
    R4_V_FMAC_F32_E32    14, R_VSRC(23), 6
    R4_V_MUL_F32_E32     15, R_VSRC(15), 22
    R4_V_FMAC_F32_E32    15, R_VSRC(23), 7
    R4_V_MUL_F32_E32     16, R_VSRC(16), 22
    R4_V_FMAC_F32_E32    16, R_VSRC(23), 8
    R4_V_MUL_F32_E32     17, R_VSRC(17), 22
    R4_V_FMAC_F32_E32    17, R_VSRC(23), 9

    R4_S_ADD_CO_U32      8,  8,  27
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 27
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_CMP_LT_U32      26, 18
    R4_S_CBRANCH_SCC1    .dft_loop

    ; Normalize O[0..3] /= l_sum and inline Q8_1 quantize! (use v29=lane, NOT v0!)
    R4_V_RCP_F32_E32     19, R_VSRC(19)
    R4_S_LSHL_B32        23, 21, R_IMM(7)           ; h * 128
    R4_V_ADD_NC_U32_E32  6, 23, 29                  ; gid = h*128 + lane

    R4_V_MUL_F32_E32     14, R_VSRC(14), 19
    WAVE32_QUANT_Q8_1    14, 6, 4, 20, 24
    R4_V_ADD_NC_U32_E32  6, R_IMM(32), 6
    R4_V_MUL_F32_E32     15, R_VSRC(15), 19
    WAVE32_QUANT_Q8_1    15, 6, 4, 20, 24
    R4_V_ADD_NC_U32_E32  6, R_IMM(32), 6
    R4_V_MUL_F32_E32     16, R_VSRC(16), 19
    WAVE32_QUANT_Q8_1    16, 6, 4, 20, 24
    R4_V_ADD_NC_U32_E32  6, R_IMM(32), 6
    R4_V_MUL_F32_E32     17, R_VSRC(17), 19
    WAVE32_QUANT_Q8_1    17, 6, 4, 20, 24

.done:
    R4_S_ENDPGM
