; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/dflash2/kernels/k_df_dyn_conv.asm - GFX1250 Small-Grid (B WGs)
; Dynamic 2-Tap Grouped Conv + Vectorized B128 LDS-Cached Split-K Reduce!
;
; 1 WG = 512 threads (16 Wave32s) = 1 token t = tgid (0..B-1).
; When side_flags & 4 (save_dyn_to_res, used for side=0 with split_k >= 4):
; - Phase 0 (ONCE per WG): All 512 threads collaboratively 4-way-tree-reduce
; all 2048 dyn[t, 2, 2, 512] floats via coalesced GLOBAL_LOAD_B128 (4 floats/thread!):
; * tid < 256 (side=0, 4 KiB) -> stored to 4 KiB LDS (ZERO global store!)
; * tid >= 256 (side=1, 4 KiB) -> stored to DF_WS_CONV_DYN (res ptr) via B128!
; Eliminates ALL 10 k_df_reduce_splitk_w8g dispatches + 10 barriers/draft!
; - Phase 1 (8 iters): reads side=0 dyn from 4 KiB LDS (ZERO global dyn loads!).
; 100% BIT-EXACT with k_df_reduce_splitk_w8g + k_df_dyn_conv!
;
; Kernarg (48B, unchanged):
; +0x00: u64 out (float[B, 8192] if !(side_flags & 2), else bf16[B, 8192])
; +0x08: u64 x (float[B, 8192])
; +0x10: u64 dyn (float[B, 2048] or float[split_k, B, 2048] partials)
; +0x18: u64 base_bf16 (bf16[2, 2, 8192])
; +0x20: u64 res (float[B, 8192] residual, OR DF_WS_CONV_DYN if side_flags & 4)
; +0x28: u32 side_flags (bit 0: side; bit 1: out_bf16; bit 2: save_dyn_to_res; bits[15:8]: split_k)
; +0x2C: u32 B (8 or 16)
; Launch: block_x = 512, grid_x = B * 512 (B WGs), lds_bytes = 4096 (if bit 2) else 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define G1250_SCOPE_DEV 0x00080000

%macro G1250_GLOBAL_LOAD_B32_DEV 4
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B128_DEV 4
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_S_SLEEP 1
    dd (0xBF830000 | ((%1) & 0xFFFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128 4        ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B16_DEV 4
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B32_DEV 4
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_LO 3
    dd (0xD7690000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_GLOBAL_ATOMIC_ADD_U32_DEV 3
    dd (0xEE0D4000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((%1) & 0xFF)
%endmacro

GFX1250_KERNEL_DESC 256, 72, 4096, 48, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         16, S_TTMP9                ; s16 = t = tgid (0..B-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=x, s[8:9]=dyn, s[10:11]=base_bf16
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=res, s14=side_flags, s15=B
    R4_S_LOAD_B128       48, 0, 48                  ; s[48:49]=done_flag_ptr, s50=target_cnt, s51=pad (4-aligned!)
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      16, 15
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    R4_S_AND_B32         24, 14, R_IMM(1)           ; s24 = side (0 or 1)
    R4_S_AND_B32         25, 14, R_IMM(2)           ; s25 = out_bf16 (0 or 2)
    R4_S_AND_B32         38, 14, R_IMM(4)           ; s38 = save_dyn_to_res (0 or 4)
    R4_S_AND_B32         46, 14, R_IMM(8)           ; s46 = out_fp8 (0 or 8)
    R4_S_OR_B32          26, 12, 13                 ; s26 = (res != 0)
    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC1    .res_flg_ok
    R4_S_MOV_B32         26, R_IMM(0)               ; res is DF_WS_CONV_DYN, not residual
.res_flg_ok:
    R4_S_MOV_B32_LIT     27, 0xFFFF0000
    R4_S_LSHR_B32        28, 14, R_IMM(8)           ; s28 = split_k
    R4_S_LSHL_B32        29, 15, R_IMM(13)          ; s29 = B * 2048 * 4 (dyn split-K stride)
    R4_S_MOV_B32_LIT     34, 0x00007FFF
    R4_S_MOV_B32_LIT     35, 4096                   ; F32 iter byte stride
    R4_S_MOV_B32_LIT     36, 2048                   ; BF16 iter byte stride
    R4_S_MOV_B32_LIT     37, 256                    ; dyn group iter byte stride

    R4_S_LSHL_B32        18, 16, R_IMM(15)          ; s18 = t * 32768

    ; Advance base_bf16 by side * 32768
    R4_S_LSHL_B32        19, 24, R_IMM(15)
    R4_S_ADD_CO_U32      10, 10, 19
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Advance dyn by (t << 13) + (side << 12)
    R4_S_LSHL_B32        19, 16, R_IMM(13)
    R4_S_LSHL_B32        20, 24, R_IMM(12)
    R4_S_ADD_CO_U32      19, 19, 20
    R4_S_ADD_CO_U32      8,  8,  19
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    ; x_t ptr -> s[20:21], x_{t-1} ptr -> s[22:23]
    R4_S_ADD_CO_U32      20, 6, 18
    R4_S_ADD_CO_CI_U32   21, 7, R_IMM(0)

    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC1    .prep_res
    R4_S_SUB_CO_U32      19, 16, R_IMM(1)
    R4_S_LSHL_B32        19, 19, R_IMM(15)
    R4_S_ADD_CO_U32      22, 6, 19
    R4_S_ADD_CO_CI_U32   23, 7, R_IMM(0)

.prep_res:
    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC1    .prep_res_norm
    R4_S_LSHL_B32        19, 16, R_IMM(13)          ; t * 8192 (DF_WS_CONV_DYN row)
    R4_S_ADD_CO_U32      12, 12, 19
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_BRANCH          .prep_out
.prep_res_norm:
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .prep_out
    R4_S_ADD_CO_U32      12, 12, 18
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

.prep_out:
    R4_S_CMP_EQ_U32      46, R_IMM(0)
    R4_S_CBRANCH_SCC1    .chk_out_bf16
    R4_S_LSHR_B32        19, 18, R_IMM(2)           ; t * 8192 (FP8 row bytes!)
    R4_S_ADD_CO_U32      4, 4, 19
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_BRANCH          .phase0_chk
.chk_out_bf16:
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .out_f32_off
    R4_S_LSHR_B32        19, 18, R_IMM(1)
    R4_S_ADD_CO_U32      4, 4, 19
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_BRANCH          .phase0_chk
.out_f32_off:
    R4_S_ADD_CO_U32      4, 4, 18
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; ========================================================================
    ; Phase 0 (when save_dyn_to_res != 0): Vectorized B128 4-way Tree Split-K
    ; 512 threads x 4 floats = all 2048 dyn[t, :] floats in 1 single pass!
    ; tid < 256 (side=0) -> LDS[0..4095], tid >= 256 (side=1) -> DF_WS_CONV_DYN!
    ; ========================================================================
.phase0_chk:
    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC1    .init_vec

    ; Optional bar=0 atomic-flag wait before reading dyn sk_partials (if done_flag_ptr != 0)
    R4_S_OR_B32          51, 48, 49
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p0_go
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 51, 1
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .p0_pipe_bar
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_S_MOV_B32_LIT     51, 0x04000000
.p0_pipe_spin:
    R4_S_MOV_B32         39, S_EXEC_LO
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_LOAD_B32_DEV 1, 2, 48, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 39
    R4_V_READFIRSTLANE_B32 39, 1
    R4_S_CMP_GE_U32      39, 50
    R4_S_CBRANCH_SCC1    .p0_pipe_bar
    G1250_S_SLEEP        1
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .p0_pipe_spin
.p0_pipe_bar:
    R4_S_BARRIER
.p0_go:

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (0..8176)
    R4_V_MOV_B32_E32     20, R_IMM(0)
    R4_V_MOV_B32_E32     21, R_IMM(0)
    R4_V_MOV_B32_E32     22, R_IMM(0)
    R4_V_MOV_B32_E32     23, R_IMM(0)
    R4_S_MOV_B32         32, 8                      ; slice base ptr
    R4_S_MOV_B32         33, 9
    R4_S_MOV_B32         30, 28                     ; rem = split_k
.p0_lp4:
    R4_S_CMP_GE_U32      30, R_IMM(4)
    R4_S_CBRANCH_SCC0    .p0_store
    R4_S_ADD_CO_U32      40, 32, 29
    R4_S_ADD_CO_CI_U32   41, 33, R_IMM(0)
    R4_S_ADD_CO_U32      42, 40, 29
    R4_S_ADD_CO_CI_U32   43, 41, R_IMM(0)
    R4_S_ADD_CO_U32      44, 42, 29
    R4_S_ADD_CO_CI_U32   45, 43, R_IMM(0)

    G1250_GLOBAL_LOAD_B128_DEV 4,  1, 32, 0
    G1250_GLOBAL_LOAD_B128_DEV 8,  1, 40, 0
    G1250_GLOBAL_LOAD_B128_DEV 12, 1, 42, 0
    G1250_GLOBAL_LOAD_B128_DEV 16, 1, 44, 0

    R4_S_ADD_CO_U32      32, 44, 29
    R4_S_ADD_CO_CI_U32   33, 45, R_IMM(0)
    R4_S_SUB_CO_U32      30, 30, R_IMM(4)
    R4_S_WAIT_LOADCNT    0

    R4_V_ADD_F32_E32     4,  R_VSRC(4),  8
    R4_V_ADD_F32_E32     5,  R_VSRC(5),  9
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  10
    R4_V_ADD_F32_E32     7,  R_VSRC(7),  11
    R4_V_ADD_F32_E32     12, R_VSRC(12), 16
    R4_V_ADD_F32_E32     13, R_VSRC(13), 17
    R4_V_ADD_F32_E32     14, R_VSRC(14), 18
    R4_V_ADD_F32_E32     15, R_VSRC(15), 19
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  12
    R4_V_ADD_F32_E32     5,  R_VSRC(5),  13
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  14
    R4_V_ADD_F32_E32     7,  R_VSRC(7),  15
    R4_V_ADD_F32_E32     20, R_VSRC(20), 4
    R4_V_ADD_F32_E32     21, R_VSRC(21), 5
    R4_V_ADD_F32_E32     22, R_VSRC(22), 6
    R4_V_ADD_F32_E32     23, R_VSRC(23), 7
    R4_S_BRANCH          .p0_lp4

.p0_store:
    ; tid < 256 (v1 < 4096): store side=0 -> LDS[v1]; tid >= 256: store side=1 -> DF_WS_CONV_DYN!
    R4_V_CMP_GT_U32_E32  35, 1                      ; vcc = (4096 > v1) -> tid < 256
    R4_S_AND_SAVEEXEC_B32 39, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p0_st_s1
    R4_DS_STORE_B32      1, 20, 0
    R4_DS_STORE_B32      1, 21, 4
    R4_DS_STORE_B32      1, 22, 8
    R4_DS_STORE_B32      1, 23, 12
    R4_S_WAIT_DSCNT      0
.p0_st_s1:
    R4_S_XOR_B32         S_EXEC_LO, 39, S_EXEC_LO
    R4_S_CBRANCH_EXECZ   .p0_bar
    G1250_GLOBAL_STORE_B128 1, 20, 12, 0
.p0_bar:
    R4_S_MOV_B32         S_EXEC_LO, 39
    R4_S_BARRIER

.init_vec:
    R4_V_LSHLREV_B32_E32 2, R_IMM(3), 0             ; v2 = pair * 8 (F32 byte off)
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0             ; v3 = pair * 4 (BF16 byte off)
    R4_V_LSHLREV_B32_E32 5, R_IMM(1), 0             ; v5 = pair * 2 (FP8 byte off)
    R4_V_LSHRREV_B32_E32 4, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; v4 = g * 4 (0..252)
    R4_S_MOV_B32_LIT     47, 1024                   ; s47 = FP8 iter byte stride
    R4_S_MOV_B32_LIT     52, 0x7FFFFFFF             ; s52 = F32 abs mask

    ; Fast unrolled 8-iter path with fused per-row dynamic FP8 quantization when s46 != 0!
    R4_S_CMP_EQ_U32      46, R_IMM(0)
    R4_S_CBRANCH_SCC1    .bf16_loop_start

    R4_V_MOV_B32_E32     34, R_IMM(0)               ; v34 = local amax = 0.0f
    %assign _it 0
    %rep 8
    R4_GLOBAL_LOAD_B64   6, 2, 20, 0
    R4_GLOBAL_LOAD_B32   8, 3, 10, 0
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fp8_ld_dyn_%[_it]
    R4_GLOBAL_LOAD_B64   10, 2, 22, 0
    R4_GLOBAL_LOAD_B32   12, 3, 10, 16384
.fp8_ld_dyn_%[_it]:
    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fp8_dyn_g_%[_it]
    R4_DS_LOAD_B32       9, 4, 0
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fp8_wlds_%[_it]
    R4_DS_LOAD_B32       13, 4, 2048
.fp8_wlds_%[_it]:
    R4_S_WAIT_DSCNT      0
    R4_S_BRANCH          .fp8_wld_%[_it]
.fp8_dyn_g_%[_it]:
    R4_GLOBAL_LOAD_B32   9, 4, 8, 0
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fp8_wld_%[_it]
    R4_GLOBAL_LOAD_B32   13, 4, 8, 2048
.fp8_wld_%[_it]:
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), 8
    R4_V_AND_B32_E32     17, 27, 8
    R4_V_ADD_F32_E32     16, R_VSRC(16), 9
    R4_V_ADD_F32_E32     17, R_VSRC(17), 9
    R4_V_MUL_F32_E32     (18 + _it*2 + 0), R_VSRC(6), 16
    R4_V_MUL_F32_E32     (18 + _it*2 + 1), R_VSRC(7), 17
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fp8_amax_%[_it]
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), 12
    R4_V_AND_B32_E32     17, 27, 12
    R4_V_ADD_F32_E32     16, R_VSRC(16), 13
    R4_V_ADD_F32_E32     17, R_VSRC(17), 13
    R4_V_FMAC_F32_E32    (18 + _it*2 + 0), R_VSRC(10), 16
    R4_V_FMAC_F32_E32    (18 + _it*2 + 1), R_VSRC(11), 17
.fp8_amax_%[_it]:
    R4_V_AND_B32_E32     16, 52, (18 + _it*2 + 0)
    R4_V_AND_B32_E32     17, 52, (18 + _it*2 + 1)
    R4_V_MAX_NUM_F32_E32 16, R_VSRC(16), 17
    R4_V_MAX_NUM_F32_E32 34, R_VSRC(34), 16
    R4_V_ADD_NC_U32_E32  2, 35, 2
    R4_V_ADD_NC_U32_E32  3, 36, 3
    R4_V_ADD_NC_U32_E32  4, 37, 4
    %assign _it _it + 1
    %endrep

    ; Barrier before reusing LDS[0..63] for 16-wave amax reduction!
    R4_S_BARRIER
    R4_V_AND_B32_E32     6, R_IMM(31), 0            ; v6 = lane
    R4_V_LSHRREV_B32_E32 7, R_IMM(5), 0             ; v7 = wave_id (0..15)
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     8, R_IMM(_xor), 6
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 8
    R4_DS_BPERMUTE_B32   9, 8, 34
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 34, R_VSRC(34), 9
    %assign _xor _xor >> 1
    %endrep

    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7             ; wave_id * 4
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 6
    R4_S_AND_SAVEEXEC_B32 39, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .dc_skip_amax_st
    R4_DS_STORE_B32      7, 34, 0
    R4_S_WAIT_DSCNT      0
.dc_skip_amax_st:
    R4_S_MOV_B32         S_EXEC_LO, 39
    R4_S_BARRIER

    ; All waves reduce 16 wave maxes from LDS[0..60] in 2 pipelined batches of 8!
    R4_V_MOV_B32_E32     8, R_IMM(0)
    R4_DS_LOAD_B32       34, 8, 0
    R4_DS_LOAD_B32       9,  8, 4
    R4_DS_LOAD_B32       10, 8, 8
    R4_DS_LOAD_B32       11, 8, 12
    R4_DS_LOAD_B32       12, 8, 16
    R4_DS_LOAD_B32       13, 8, 20
    R4_DS_LOAD_B32       14, 8, 24
    R4_DS_LOAD_B32       15, 8, 28
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 34, R_VSRC(34), 9
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 11
    R4_V_MAX_NUM_F32_E32 12, R_VSRC(12), 13
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15
    R4_V_MAX_NUM_F32_E32 34, R_VSRC(34), 10
    R4_V_MAX_NUM_F32_E32 12, R_VSRC(12), 14
    R4_V_MAX_NUM_F32_E32 34, R_VSRC(34), 12

    R4_DS_LOAD_B32       9,  8, 32
    R4_DS_LOAD_B32       10, 8, 36
    R4_DS_LOAD_B32       11, 8, 40
    R4_DS_LOAD_B32       12, 8, 44
    R4_DS_LOAD_B32       13, 8, 48
    R4_DS_LOAD_B32       14, 8, 52
    R4_DS_LOAD_B32       15, 8, 56
    R4_DS_LOAD_B32       16, 8, 60
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 9,  R_VSRC(9),  10
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 12
    R4_V_MAX_NUM_F32_E32 13, R_VSRC(13), 14
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(15), 16
    R4_V_MAX_NUM_F32_E32 9,  R_VSRC(9),  11
    R4_V_MAX_NUM_F32_E32 13, R_VSRC(13), 15
    R4_V_MAX_NUM_F32_E32 9,  R_VSRC(9),  13
    R4_V_MAX_NUM_F32_E32 34, R_VSRC(34), 9
    R4_V_READFIRSTLANE_B32 52, 34                   ; s52 = amax

    R4_S_CMP_EQ_U32      52, R_IMM(0)
    R4_S_CBRANCH_SCC0    .dc_nz_amax
    R4_S_MOV_B32_LIT     52, 0x3F800000             ; scale = 1.0f
    R4_S_MOV_B32         53, R_IMM(0)               ; inv_scale = 0.0f
    R4_S_BRANCH          .dc_st_sc
.dc_nz_amax:
    R4_V_MOV_B32_E32     6, 52
    R4_V_MUL_F32_LIT     7, 0x3B124925, 6           ; scale = amax / 448.0f
    R4_V_RCP_F32_E32     8, R_VSRC(7)               ; inv_scale = 1.0f / scale
    R4_V_READFIRSTLANE_B32 52, 7
    R4_V_READFIRSTLANE_B32 53, 8

.dc_st_sc:
    ; Thread 0 stores scale_A[t] at (out_base + 0x20000 + t*4)
    R4_S_LOAD_B64        40, 0, 0                   ; reload out_base
    R4_S_WAIT_KMCNT      0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 39, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .dc_skip_sc
    R4_S_MOV_B32_LIT     42, 0x20000
    R4_S_ADD_CO_U32      40, 40, 42
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)
    R4_S_LSHL_B32        42, 16, R_IMM(2)           ; t * 4
    R4_V_MOV_B32_E32     6, 42
    R4_V_MOV_B32_E32     7, 52
    G1250_GLOBAL_STORE_B32_DEV 6, 7, 40, 0
.dc_skip_sc:
    R4_S_MOV_B32         S_EXEC_LO, 39

    ; Scale & pack all 8 pairs (16 floats in v[18:33]) -> FP8!
    %assign _it 0
    %rep 8
    R4_V_MUL_F32_E32     6, 53, (18 + _it*2 + 0)
    R4_V_MUL_F32_E32     7, 53, (18 + _it*2 + 1)
    G1250_V_CVT_PK_FP8_F32_LO 6, 6, 7
    G1250_GLOBAL_STORE_B16_DEV 5, 6, 4, (_it * 1024)
    %assign _it _it + 1
    %endrep
    R4_S_BRANCH          .all_stores_done

.bf16_loop_start:
    R4_S_MOV_B32         31, R_IMM(0)               ; iter = 0..7

.iter_lp:
    R4_GLOBAL_LOAD_B64   6, 2, 20, 0
    R4_GLOBAL_LOAD_B32   8, 3, 10, 0

    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC1    .issue_res
    R4_GLOBAL_LOAD_B64   10, 2, 22, 0
    R4_GLOBAL_LOAD_B32   12, 3, 10, 16384

.issue_res:
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .load_dyn
    R4_GLOBAL_LOAD_B64   14, 2, 12, 0

.load_dyn:
    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC1    .dyn_global
    ; Fast LDS path (Phase 0 already reduced side=0 into LDS!)
    R4_DS_LOAD_B32       9, 4, 0
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wait_lds
    R4_DS_LOAD_B32       13, 4, 2048
.wait_lds:
    R4_S_WAIT_DSCNT      0
    R4_S_BRANCH          .wait_loads

.dyn_global:
    R4_GLOBAL_LOAD_B32   9, 4, 8, 0
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wait_loads
    R4_GLOBAL_LOAD_B32   13, 4, 8, 2048

.wait_loads:
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 16, R_IMM(16), 8
    R4_V_AND_B32_E32     17, 27, 8
    R4_V_ADD_F32_E32     16, R_VSRC(16), 9
    R4_V_ADD_F32_E32     17, R_VSRC(17), 9
    R4_V_MUL_F32_E32     6,  R_VSRC(6),  16
    R4_V_MUL_F32_E32     7,  R_VSRC(7),  17

    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC1    .chk_res
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), 12
    R4_V_AND_B32_E32     17, 27, 12
    R4_V_ADD_F32_E32     16, R_VSRC(16), 13
    R4_V_ADD_F32_E32     17, R_VSRC(17), 13
    R4_V_FMAC_F32_E32    6,  R_VSRC(10), 16
    R4_V_FMAC_F32_E32    7,  R_VSRC(11), 17

.chk_res:
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .do_store
    R4_V_ADD_F32_E32     6, R_VSRC(6), 14
    R4_V_ADD_F32_E32     7, R_VSRC(7), 15

.do_store:
    R4_S_CMP_EQ_U32      46, R_IMM(0)
    R4_S_CBRANCH_SCC0    .store_fp8
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC0    .store_bf16

    R4_GLOBAL_STORE_B32  2, 6, 4, 0
    R4_GLOBAL_STORE_B32  2, 7, 4, 4
    R4_S_BRANCH          .next_iter

.store_fp8:
    R4_V_MIN_NUM_F32_E32 6, 52, 6
    R4_V_MAX_NUM_F32_E32 6, 53, 6
    R4_V_MIN_NUM_F32_E32 7, 52, 7
    R4_V_MAX_NUM_F32_E32 7, 53, 7
    G1250_V_CVT_PK_FP8_F32_LO 6, 6, 7
    G1250_GLOBAL_STORE_B16_DEV 5, 6, 4, 0
    R4_S_BRANCH          .next_iter

.store_bf16:
    R4_V_LSHRREV_B32_E32 16, R_IMM(16), 6
    R4_V_AND_B32_E32     16, R_IMM(1), 16
    R4_V_ADD_NC_U32_E32  6,  34, 6
    R4_V_ADD_NC_U32_E32  6,  R_VSRC(16), 6
    R4_V_LSHRREV_B32_E32 6,  R_IMM(16), 6

    R4_V_LSHRREV_B32_E32 17, R_IMM(16), 7
    R4_V_AND_B32_E32     17, R_IMM(1), 17
    R4_V_ADD_NC_U32_E32  7,  34, 7
    R4_V_ADD_NC_U32_E32  7,  R_VSRC(17), 7
    R4_V_AND_B32_E32     7,  27, 7

    R4_V_OR_B32_E32      6, R_VSRC(6), 7
    G1250_GLOBAL_STORE_B32_DEV 3, 6, 4, 0

.next_iter:
    R4_V_ADD_NC_U32_E32  2, 35, 2
    R4_V_ADD_NC_U32_E32  3, 36, 3
    R4_V_ADD_NC_U32_E32  5, 47, 5
    R4_V_ADD_NC_U32_E32  4, 37, 4
    R4_S_ADD_CO_U32      31, 31, R_IMM(1)
    R4_S_CMP_LT_U32      31, R_IMM(8)
    R4_S_CBRANCH_SCC1    .iter_lp

.all_stores_done:
    R4_S_WAIT_STORECNT   0
    ; Optional wave completion signal at kernarg+0x40 (for bar=0 pipelined QKV / gate_up GEMMs!)
    R4_S_LOAD_B64        4, 0, 64
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          6, 4, 5
    R4_S_CMP_EQ_U32      6, R_IMM(0)
    R4_S_CBRANCH_SCC1    .dc_no_sig
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_MOV_B32_E32     0, R_IMM(0)
    R4_V_MOV_B32_E32     1, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_DEV 0, 1, 4
.dc_no_sig:
    R4_S_ENDPGM
