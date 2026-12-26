; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_glimmer/kernels/k_postnorm_res_prenorm_q8.asm
; Fused Post-Norm (eps=1e-8) + Residual Add (+ optional tap save)
;     + Next Pre-Norm (eps=1e-5) + inline Q8_1 quantize!
;
; Register-cached V3 (160 VGPRs; one WG per token, so occupancy is irrelevant):
;   - Caches all 26 per-thread elements in v[32..57] (sub_in -> x_new in-place!)
;   - sub_in, x, post_w and pre_w (26 each) are loaded back to back into
;     v[32..57], v[64..89], v[96..121], v[128..153]: three load waits per kernel
;     instead of 21, same FP32 operation order (bit-exact with V2).
;   - Immediate offsets up to 25600 B (gfx1201 global offset field).
;
; For each token tok = 0..B-1 (D = 6656 = 26 * 256):
;   1. rstd_post = rsqrt(mean(sub_in[tok]^2) + 1e-8)
;   2. x_new[i]  = x_inout[tok, i] + (sub_in[tok, i] * rstd_post) * post_w[i]
;      x_inout[tok, i] = x_new[i]
;      if (tap_out != 0) tap_out[tok, i] = x_new[i]
;   3. rstd_pre  = rsqrt(mean(x_new^2) + 1e-5)
;   4. out_q8[tok] = quant_q8_1(x_new[i] * rstd_pre * pre_w[i])
;
; Kernarg (48B):
;   +0x00: u64 x_inout   (float[B, 6656])
;   +0x08: u64 sub_in    (float[B, 6656])
;   +0x10: u64 post_w    (float[6656])
;   +0x18: u64 pre_w     (float[6656])
;   +0x20: u64 out_q8    (Q8_1[B, 208], stride 8320 B)
;   +0x28: u64 tap_out   (0 => none; else float[B, 6656])
;   +0x30: u32 n_parts   (sub_in = sum of n_parts split-K partials, added in part order; 0/1 = one)
;   +0x34: u32 part_stride (bytes between partials)
; Launch: block_x = 256, grid_x = B * 256, lds_bytes = 32
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

; Conservative build (make KDEFS=-DMG_SAFE_LOADCNT): every partial s_wait_loadcnt becomes 0,
; for use if in-order load completion is ever in doubt. Outputs are identical either way.
%ifdef MG_SAFE_LOADCNT
%define SAFE_CNT(n) 0
%else
%define SAFE_CNT(n) (n)
%endif

RDNA4_KERNEL_DESC 256, 56, 32, 192, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=x_inout, s[6:7]=sub_in, s[8:9]=post_w, s[10:11]=pre_w
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=out_q8, s[14:15]=tap_out
    R4_S_LOAD_B64        36, 0, 48                  ; s36 = n_parts, s37 = part_stride
    R4_S_WAIT_KMCNT      0

    ; Offset x_inout, sub_in, tap_out by tok * 26624; out_q8 by tok * 8320
    R4_S_MOV_B32_LIT     16, 26624
    R4_S_MUL_I32         16, 2, 16
    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_OR_B32          30, 14, 15                 ; s30 != 0 iff tap_out != 0
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_tap_off
    R4_S_ADD_CO_U32      14, 14, 16
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
.no_tap_off:

    R4_S_MOV_B32_LIT     16, 8320
    R4_S_MUL_I32         16, 2, 16
    R4_S_ADD_CO_U32      12, 12, 16
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0             ; v2 = wave_id
    R4_V_AND_B32_E32     3, R_IMM(31), 0            ; v3 = lane
    R4_S_MOV_B32_LIT     16, 4096                   ; 4 * 256 floats stride

    ; --- Issue the sub_in, x and post_w loads up front (pre_w after Pass 1's wait; loadcnt is 6 bits) ---
    R4_GLOBAL_LOAD_B32   32, 1, 6, 0
    R4_GLOBAL_LOAD_B32   33, 1, 6, 1024
    R4_GLOBAL_LOAD_B32   34, 1, 6, 2048
    R4_GLOBAL_LOAD_B32   35, 1, 6, 3072
    R4_GLOBAL_LOAD_B32   36, 1, 6, 4096
    R4_GLOBAL_LOAD_B32   37, 1, 6, 5120
    R4_GLOBAL_LOAD_B32   38, 1, 6, 6144
    R4_GLOBAL_LOAD_B32   39, 1, 6, 7168
    R4_GLOBAL_LOAD_B32   40, 1, 6, 8192
    R4_GLOBAL_LOAD_B32   41, 1, 6, 9216
    R4_GLOBAL_LOAD_B32   42, 1, 6, 10240
    R4_GLOBAL_LOAD_B32   43, 1, 6, 11264
    R4_GLOBAL_LOAD_B32   44, 1, 6, 12288
    R4_GLOBAL_LOAD_B32   45, 1, 6, 13312
    R4_GLOBAL_LOAD_B32   46, 1, 6, 14336
    R4_GLOBAL_LOAD_B32   47, 1, 6, 15360
    R4_GLOBAL_LOAD_B32   48, 1, 6, 16384
    R4_GLOBAL_LOAD_B32   49, 1, 6, 17408
    R4_GLOBAL_LOAD_B32   50, 1, 6, 18432
    R4_GLOBAL_LOAD_B32   51, 1, 6, 19456
    R4_GLOBAL_LOAD_B32   52, 1, 6, 20480
    R4_GLOBAL_LOAD_B32   53, 1, 6, 21504
    R4_GLOBAL_LOAD_B32   54, 1, 6, 22528
    R4_GLOBAL_LOAD_B32   55, 1, 6, 23552
    R4_GLOBAL_LOAD_B32   56, 1, 6, 24576
    R4_GLOBAL_LOAD_B32   57, 1, 6, 25600
    ; sub_in += split-K partials 1..n_parts-1 (part order)
    R4_S_CMP_LT_U32      36, R_IMM(2)
    R4_S_CBRANCH_SCC1    .parts_done
    R4_S_MOV_B32         38, 6
    R4_S_MOV_B32         39, 7
    R4_S_MOV_B32         40, R_IMM(1)
.parts_lp:
    R4_S_ADD_CO_U32      38, 38, 37
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)
    R4_GLOBAL_LOAD_B32   160, 1, 38, 0
    R4_GLOBAL_LOAD_B32   161, 1, 38, 1024
    R4_GLOBAL_LOAD_B32   162, 1, 38, 2048
    R4_GLOBAL_LOAD_B32   163, 1, 38, 3072
    R4_GLOBAL_LOAD_B32   164, 1, 38, 4096
    R4_GLOBAL_LOAD_B32   165, 1, 38, 5120
    R4_GLOBAL_LOAD_B32   166, 1, 38, 6144
    R4_GLOBAL_LOAD_B32   167, 1, 38, 7168
    R4_GLOBAL_LOAD_B32   168, 1, 38, 8192
    R4_GLOBAL_LOAD_B32   169, 1, 38, 9216
    R4_GLOBAL_LOAD_B32   170, 1, 38, 10240
    R4_GLOBAL_LOAD_B32   171, 1, 38, 11264
    R4_GLOBAL_LOAD_B32   172, 1, 38, 12288
    R4_GLOBAL_LOAD_B32   173, 1, 38, 13312
    R4_GLOBAL_LOAD_B32   174, 1, 38, 14336
    R4_GLOBAL_LOAD_B32   175, 1, 38, 15360
    R4_GLOBAL_LOAD_B32   176, 1, 38, 16384
    R4_GLOBAL_LOAD_B32   177, 1, 38, 17408
    R4_GLOBAL_LOAD_B32   178, 1, 38, 18432
    R4_GLOBAL_LOAD_B32   179, 1, 38, 19456
    R4_GLOBAL_LOAD_B32   180, 1, 38, 20480
    R4_GLOBAL_LOAD_B32   181, 1, 38, 21504
    R4_GLOBAL_LOAD_B32   182, 1, 38, 22528
    R4_GLOBAL_LOAD_B32   183, 1, 38, 23552
    R4_GLOBAL_LOAD_B32   184, 1, 38, 24576
    R4_GLOBAL_LOAD_B32   185, 1, 38, 25600
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     32, R_VSRC(32), 160
    R4_V_ADD_F32_E32     33, R_VSRC(33), 161
    R4_V_ADD_F32_E32     34, R_VSRC(34), 162
    R4_V_ADD_F32_E32     35, R_VSRC(35), 163
    R4_V_ADD_F32_E32     36, R_VSRC(36), 164
    R4_V_ADD_F32_E32     37, R_VSRC(37), 165
    R4_V_ADD_F32_E32     38, R_VSRC(38), 166
    R4_V_ADD_F32_E32     39, R_VSRC(39), 167
    R4_V_ADD_F32_E32     40, R_VSRC(40), 168
    R4_V_ADD_F32_E32     41, R_VSRC(41), 169
    R4_V_ADD_F32_E32     42, R_VSRC(42), 170
    R4_V_ADD_F32_E32     43, R_VSRC(43), 171
    R4_V_ADD_F32_E32     44, R_VSRC(44), 172
    R4_V_ADD_F32_E32     45, R_VSRC(45), 173
    R4_V_ADD_F32_E32     46, R_VSRC(46), 174
    R4_V_ADD_F32_E32     47, R_VSRC(47), 175
    R4_V_ADD_F32_E32     48, R_VSRC(48), 176
    R4_V_ADD_F32_E32     49, R_VSRC(49), 177
    R4_V_ADD_F32_E32     50, R_VSRC(50), 178
    R4_V_ADD_F32_E32     51, R_VSRC(51), 179
    R4_V_ADD_F32_E32     52, R_VSRC(52), 180
    R4_V_ADD_F32_E32     53, R_VSRC(53), 181
    R4_V_ADD_F32_E32     54, R_VSRC(54), 182
    R4_V_ADD_F32_E32     55, R_VSRC(55), 183
    R4_V_ADD_F32_E32     56, R_VSRC(56), 184
    R4_V_ADD_F32_E32     57, R_VSRC(57), 185
    R4_S_ADD_CO_U32      40, 40, R_IMM(1)
    R4_S_CMP_LT_U32      40, 36
    R4_S_CBRANCH_SCC1    .parts_lp
.parts_done:

    R4_GLOBAL_LOAD_B32   64, 1, 4, 0
    R4_GLOBAL_LOAD_B32   65, 1, 4, 1024
    R4_GLOBAL_LOAD_B32   66, 1, 4, 2048
    R4_GLOBAL_LOAD_B32   67, 1, 4, 3072
    R4_GLOBAL_LOAD_B32   68, 1, 4, 4096
    R4_GLOBAL_LOAD_B32   69, 1, 4, 5120
    R4_GLOBAL_LOAD_B32   70, 1, 4, 6144
    R4_GLOBAL_LOAD_B32   71, 1, 4, 7168
    R4_GLOBAL_LOAD_B32   72, 1, 4, 8192
    R4_GLOBAL_LOAD_B32   73, 1, 4, 9216
    R4_GLOBAL_LOAD_B32   74, 1, 4, 10240
    R4_GLOBAL_LOAD_B32   75, 1, 4, 11264
    R4_GLOBAL_LOAD_B32   76, 1, 4, 12288
    R4_GLOBAL_LOAD_B32   77, 1, 4, 13312
    R4_GLOBAL_LOAD_B32   78, 1, 4, 14336
    R4_GLOBAL_LOAD_B32   79, 1, 4, 15360
    R4_GLOBAL_LOAD_B32   80, 1, 4, 16384
    R4_GLOBAL_LOAD_B32   81, 1, 4, 17408
    R4_GLOBAL_LOAD_B32   82, 1, 4, 18432
    R4_GLOBAL_LOAD_B32   83, 1, 4, 19456
    R4_GLOBAL_LOAD_B32   84, 1, 4, 20480
    R4_GLOBAL_LOAD_B32   85, 1, 4, 21504
    R4_GLOBAL_LOAD_B32   86, 1, 4, 22528
    R4_GLOBAL_LOAD_B32   87, 1, 4, 23552
    R4_GLOBAL_LOAD_B32   88, 1, 4, 24576
    R4_GLOBAL_LOAD_B32   89, 1, 4, 25600
    R4_GLOBAL_LOAD_B32   96, 1, 8, 0
    R4_GLOBAL_LOAD_B32   97, 1, 8, 1024
    R4_GLOBAL_LOAD_B32   98, 1, 8, 2048
    R4_GLOBAL_LOAD_B32   99, 1, 8, 3072
    R4_GLOBAL_LOAD_B32   100, 1, 8, 4096
    R4_GLOBAL_LOAD_B32   101, 1, 8, 5120
    R4_GLOBAL_LOAD_B32   102, 1, 8, 6144
    R4_GLOBAL_LOAD_B32   103, 1, 8, 7168
    R4_GLOBAL_LOAD_B32   104, 1, 8, 8192
    R4_GLOBAL_LOAD_B32   105, 1, 8, 9216
    R4_GLOBAL_LOAD_B32   106, 1, 8, 10240
    R4_GLOBAL_LOAD_B32   107, 1, 8, 11264
    R4_GLOBAL_LOAD_B32   108, 1, 8, 12288
    R4_GLOBAL_LOAD_B32   109, 1, 8, 13312
    R4_GLOBAL_LOAD_B32   110, 1, 8, 14336
    R4_GLOBAL_LOAD_B32   111, 1, 8, 15360
    R4_GLOBAL_LOAD_B32   112, 1, 8, 16384
    R4_GLOBAL_LOAD_B32   113, 1, 8, 17408
    R4_GLOBAL_LOAD_B32   114, 1, 8, 18432
    R4_GLOBAL_LOAD_B32   115, 1, 8, 19456
    R4_GLOBAL_LOAD_B32   116, 1, 8, 20480
    R4_GLOBAL_LOAD_B32   117, 1, 8, 21504
    R4_GLOBAL_LOAD_B32   118, 1, 8, 22528
    R4_GLOBAL_LOAD_B32   119, 1, 8, 23552
    R4_GLOBAL_LOAD_B32   120, 1, 8, 24576
    R4_GLOBAL_LOAD_B32   121, 1, 8, 25600

    ; --- Pass 1: ss1 = sum(sub_in^2) over the cached v[32..57] (same order as before) ---
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_S_WAIT_LOADCNT    SAFE_CNT(52)               ; sub_in landed (x, post_w in flight)
    R4_GLOBAL_LOAD_B32   128, 1, 10, 0
    R4_GLOBAL_LOAD_B32   129, 1, 10, 1024
    R4_GLOBAL_LOAD_B32   130, 1, 10, 2048
    R4_GLOBAL_LOAD_B32   131, 1, 10, 3072
    R4_GLOBAL_LOAD_B32   132, 1, 10, 4096
    R4_GLOBAL_LOAD_B32   133, 1, 10, 5120
    R4_GLOBAL_LOAD_B32   134, 1, 10, 6144
    R4_GLOBAL_LOAD_B32   135, 1, 10, 7168
    R4_GLOBAL_LOAD_B32   136, 1, 10, 8192
    R4_GLOBAL_LOAD_B32   137, 1, 10, 9216
    R4_GLOBAL_LOAD_B32   138, 1, 10, 10240
    R4_GLOBAL_LOAD_B32   139, 1, 10, 11264
    R4_GLOBAL_LOAD_B32   140, 1, 10, 12288
    R4_GLOBAL_LOAD_B32   141, 1, 10, 13312
    R4_GLOBAL_LOAD_B32   142, 1, 10, 14336
    R4_GLOBAL_LOAD_B32   143, 1, 10, 15360
    R4_GLOBAL_LOAD_B32   144, 1, 10, 16384
    R4_GLOBAL_LOAD_B32   145, 1, 10, 17408
    R4_GLOBAL_LOAD_B32   146, 1, 10, 18432
    R4_GLOBAL_LOAD_B32   147, 1, 10, 19456
    R4_GLOBAL_LOAD_B32   148, 1, 10, 20480
    R4_GLOBAL_LOAD_B32   149, 1, 10, 21504
    R4_GLOBAL_LOAD_B32   150, 1, 10, 22528
    R4_GLOBAL_LOAD_B32   151, 1, 10, 23552
    R4_GLOBAL_LOAD_B32   152, 1, 10, 24576
    R4_GLOBAL_LOAD_B32   153, 1, 10, 25600                                                    ; pre_w (loadcnt <= 63 outstanding)
    R4_V_FMAC_F32_E32    4, R_VSRC(32), 32
    R4_V_FMAC_F32_E32    4, R_VSRC(33), 33
    R4_V_FMAC_F32_E32    4, R_VSRC(34), 34
    R4_V_FMAC_F32_E32    4, R_VSRC(35), 35
    R4_V_FMAC_F32_E32    4, R_VSRC(36), 36
    R4_V_FMAC_F32_E32    4, R_VSRC(37), 37
    R4_V_FMAC_F32_E32    4, R_VSRC(38), 38
    R4_V_FMAC_F32_E32    4, R_VSRC(39), 39
    R4_V_FMAC_F32_E32    4, R_VSRC(40), 40
    R4_V_FMAC_F32_E32    4, R_VSRC(41), 41
    R4_V_FMAC_F32_E32    4, R_VSRC(42), 42
    R4_V_FMAC_F32_E32    4, R_VSRC(43), 43
    R4_V_FMAC_F32_E32    4, R_VSRC(44), 44
    R4_V_FMAC_F32_E32    4, R_VSRC(45), 45
    R4_V_FMAC_F32_E32    4, R_VSRC(46), 46
    R4_V_FMAC_F32_E32    4, R_VSRC(47), 47
    R4_V_FMAC_F32_E32    4, R_VSRC(48), 48
    R4_V_FMAC_F32_E32    4, R_VSRC(49), 49
    R4_V_FMAC_F32_E32    4, R_VSRC(50), 50
    R4_V_FMAC_F32_E32    4, R_VSRC(51), 51
    R4_V_FMAC_F32_E32    4, R_VSRC(52), 52
    R4_V_FMAC_F32_E32    4, R_VSRC(53), 53
    R4_V_FMAC_F32_E32    4, R_VSRC(54), 54
    R4_V_FMAC_F32_E32    4, R_VSRC(55), 55
    R4_V_FMAC_F32_E32    4, R_VSRC(56), 56
    R4_V_FMAC_F32_E32    4, R_VSRC(57), 57

    R4_WAVE32_SUM_F32    4, 5
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 2
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_DS_STORE_B32      5, 4, 0
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BARRIER

    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_DS_LOAD_B32       4, 6, 0
    R4_DS_LOAD_B32       5, 6, 4
    R4_DS_LOAD_B32       7, 6, 8
    R4_DS_LOAD_B32       8, 6, 12
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     7, R_VSRC(7), 8
    R4_V_ADD_F32_E32     4, R_VSRC(4), 7
    R4_DS_LOAD_B32       5, 6, 16
    R4_DS_LOAD_B32       7, 6, 20
    R4_DS_LOAD_B32       8, 6, 24
    R4_DS_LOAD_B32       9, 6, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     5, R_VSRC(5), 7
    R4_V_ADD_F32_E32     8, R_VSRC(8), 9
    R4_V_ADD_F32_E32     5, R_VSRC(5), 8
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_S_BARRIER                                    ; ensure LDS read done before Pass 2 reuses LDS

    ; rstd_post = rsq(ss1 / 6656 + 1e-8) -> v6
    R4_V_MUL_F32_LIT     6, 0x391D89D9, 4
    R4_V_ADD_F32_LIT     6, 0x322BCC77, 6           ; + 1e-8f
    R4_V_RSQ_F32_E32     6, R_VSRC(6)

    ; --- Pass 2: x_new = x + sub * rstd_post * post_w -> v[32..57], store x_inout (+ tap_out), ss2 ---
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = ss2
    R4_S_WAIT_LOADCNT    SAFE_CNT(26)
    R4_V_MUL_F32_E32     32, R_VSRC(32), 6
    R4_V_FMAC_F32_E32    64, R_VSRC(32), 96
    R4_V_MOV_B32_E32     32, R_VSRC(64)
    R4_GLOBAL_STORE_B32  1, 32, 4, 0
    R4_V_MUL_F32_E32     33, R_VSRC(33), 6
    R4_V_FMAC_F32_E32    65, R_VSRC(33), 97
    R4_V_MOV_B32_E32     33, R_VSRC(65)
    R4_GLOBAL_STORE_B32  1, 33, 4, 1024
    R4_V_MUL_F32_E32     34, R_VSRC(34), 6
    R4_V_FMAC_F32_E32    66, R_VSRC(34), 98
    R4_V_MOV_B32_E32     34, R_VSRC(66)
    R4_GLOBAL_STORE_B32  1, 34, 4, 2048
    R4_V_MUL_F32_E32     35, R_VSRC(35), 6
    R4_V_FMAC_F32_E32    67, R_VSRC(35), 99
    R4_V_MOV_B32_E32     35, R_VSRC(67)
    R4_GLOBAL_STORE_B32  1, 35, 4, 3072
    R4_V_MUL_F32_E32     36, R_VSRC(36), 6
    R4_V_FMAC_F32_E32    68, R_VSRC(36), 100
    R4_V_MOV_B32_E32     36, R_VSRC(68)
    R4_GLOBAL_STORE_B32  1, 36, 4, 4096
    R4_V_MUL_F32_E32     37, R_VSRC(37), 6
    R4_V_FMAC_F32_E32    69, R_VSRC(37), 101
    R4_V_MOV_B32_E32     37, R_VSRC(69)
    R4_GLOBAL_STORE_B32  1, 37, 4, 5120
    R4_V_MUL_F32_E32     38, R_VSRC(38), 6
    R4_V_FMAC_F32_E32    70, R_VSRC(38), 102
    R4_V_MOV_B32_E32     38, R_VSRC(70)
    R4_GLOBAL_STORE_B32  1, 38, 4, 6144
    R4_V_MUL_F32_E32     39, R_VSRC(39), 6
    R4_V_FMAC_F32_E32    71, R_VSRC(39), 103
    R4_V_MOV_B32_E32     39, R_VSRC(71)
    R4_GLOBAL_STORE_B32  1, 39, 4, 7168
    R4_V_MUL_F32_E32     40, R_VSRC(40), 6
    R4_V_FMAC_F32_E32    72, R_VSRC(40), 104
    R4_V_MOV_B32_E32     40, R_VSRC(72)
    R4_GLOBAL_STORE_B32  1, 40, 4, 8192
    R4_V_MUL_F32_E32     41, R_VSRC(41), 6
    R4_V_FMAC_F32_E32    73, R_VSRC(41), 105
    R4_V_MOV_B32_E32     41, R_VSRC(73)
    R4_GLOBAL_STORE_B32  1, 41, 4, 9216
    R4_V_MUL_F32_E32     42, R_VSRC(42), 6
    R4_V_FMAC_F32_E32    74, R_VSRC(42), 106
    R4_V_MOV_B32_E32     42, R_VSRC(74)
    R4_GLOBAL_STORE_B32  1, 42, 4, 10240
    R4_V_MUL_F32_E32     43, R_VSRC(43), 6
    R4_V_FMAC_F32_E32    75, R_VSRC(43), 107
    R4_V_MOV_B32_E32     43, R_VSRC(75)
    R4_GLOBAL_STORE_B32  1, 43, 4, 11264
    R4_V_MUL_F32_E32     44, R_VSRC(44), 6
    R4_V_FMAC_F32_E32    76, R_VSRC(44), 108
    R4_V_MOV_B32_E32     44, R_VSRC(76)
    R4_GLOBAL_STORE_B32  1, 44, 4, 12288
    R4_V_MUL_F32_E32     45, R_VSRC(45), 6
    R4_V_FMAC_F32_E32    77, R_VSRC(45), 109
    R4_V_MOV_B32_E32     45, R_VSRC(77)
    R4_GLOBAL_STORE_B32  1, 45, 4, 13312
    R4_V_MUL_F32_E32     46, R_VSRC(46), 6
    R4_V_FMAC_F32_E32    78, R_VSRC(46), 110
    R4_V_MOV_B32_E32     46, R_VSRC(78)
    R4_GLOBAL_STORE_B32  1, 46, 4, 14336
    R4_V_MUL_F32_E32     47, R_VSRC(47), 6
    R4_V_FMAC_F32_E32    79, R_VSRC(47), 111
    R4_V_MOV_B32_E32     47, R_VSRC(79)
    R4_GLOBAL_STORE_B32  1, 47, 4, 15360
    R4_V_MUL_F32_E32     48, R_VSRC(48), 6
    R4_V_FMAC_F32_E32    80, R_VSRC(48), 112
    R4_V_MOV_B32_E32     48, R_VSRC(80)
    R4_GLOBAL_STORE_B32  1, 48, 4, 16384
    R4_V_MUL_F32_E32     49, R_VSRC(49), 6
    R4_V_FMAC_F32_E32    81, R_VSRC(49), 113
    R4_V_MOV_B32_E32     49, R_VSRC(81)
    R4_GLOBAL_STORE_B32  1, 49, 4, 17408
    R4_V_MUL_F32_E32     50, R_VSRC(50), 6
    R4_V_FMAC_F32_E32    82, R_VSRC(50), 114
    R4_V_MOV_B32_E32     50, R_VSRC(82)
    R4_GLOBAL_STORE_B32  1, 50, 4, 18432
    R4_V_MUL_F32_E32     51, R_VSRC(51), 6
    R4_V_FMAC_F32_E32    83, R_VSRC(51), 115
    R4_V_MOV_B32_E32     51, R_VSRC(83)
    R4_GLOBAL_STORE_B32  1, 51, 4, 19456
    R4_V_MUL_F32_E32     52, R_VSRC(52), 6
    R4_V_FMAC_F32_E32    84, R_VSRC(52), 116
    R4_V_MOV_B32_E32     52, R_VSRC(84)
    R4_GLOBAL_STORE_B32  1, 52, 4, 20480
    R4_V_MUL_F32_E32     53, R_VSRC(53), 6
    R4_V_FMAC_F32_E32    85, R_VSRC(53), 117
    R4_V_MOV_B32_E32     53, R_VSRC(85)
    R4_GLOBAL_STORE_B32  1, 53, 4, 21504
    R4_V_MUL_F32_E32     54, R_VSRC(54), 6
    R4_V_FMAC_F32_E32    86, R_VSRC(54), 118
    R4_V_MOV_B32_E32     54, R_VSRC(86)
    R4_GLOBAL_STORE_B32  1, 54, 4, 22528
    R4_V_MUL_F32_E32     55, R_VSRC(55), 6
    R4_V_FMAC_F32_E32    87, R_VSRC(55), 119
    R4_V_MOV_B32_E32     55, R_VSRC(87)
    R4_GLOBAL_STORE_B32  1, 55, 4, 23552
    R4_V_MUL_F32_E32     56, R_VSRC(56), 6
    R4_V_FMAC_F32_E32    88, R_VSRC(56), 120
    R4_V_MOV_B32_E32     56, R_VSRC(88)
    R4_GLOBAL_STORE_B32  1, 56, 4, 24576
    R4_V_MUL_F32_E32     57, R_VSRC(57), 6
    R4_V_FMAC_F32_E32    89, R_VSRC(57), 121
    R4_V_MOV_B32_E32     57, R_VSRC(89)
    R4_GLOBAL_STORE_B32  1, 57, 4, 25600
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_tap_st
    R4_GLOBAL_STORE_B32  1, 32, 14, 0
    R4_GLOBAL_STORE_B32  1, 33, 14, 1024
    R4_GLOBAL_STORE_B32  1, 34, 14, 2048
    R4_GLOBAL_STORE_B32  1, 35, 14, 3072
    R4_GLOBAL_STORE_B32  1, 36, 14, 4096
    R4_GLOBAL_STORE_B32  1, 37, 14, 5120
    R4_GLOBAL_STORE_B32  1, 38, 14, 6144
    R4_GLOBAL_STORE_B32  1, 39, 14, 7168
    R4_GLOBAL_STORE_B32  1, 40, 14, 8192
    R4_GLOBAL_STORE_B32  1, 41, 14, 9216
    R4_GLOBAL_STORE_B32  1, 42, 14, 10240
    R4_GLOBAL_STORE_B32  1, 43, 14, 11264
    R4_GLOBAL_STORE_B32  1, 44, 14, 12288
    R4_GLOBAL_STORE_B32  1, 45, 14, 13312
    R4_GLOBAL_STORE_B32  1, 46, 14, 14336
    R4_GLOBAL_STORE_B32  1, 47, 14, 15360
    R4_GLOBAL_STORE_B32  1, 48, 14, 16384
    R4_GLOBAL_STORE_B32  1, 49, 14, 17408
    R4_GLOBAL_STORE_B32  1, 50, 14, 18432
    R4_GLOBAL_STORE_B32  1, 51, 14, 19456
    R4_GLOBAL_STORE_B32  1, 52, 14, 20480
    R4_GLOBAL_STORE_B32  1, 53, 14, 21504
    R4_GLOBAL_STORE_B32  1, 54, 14, 22528
    R4_GLOBAL_STORE_B32  1, 55, 14, 23552
    R4_GLOBAL_STORE_B32  1, 56, 14, 24576
    R4_GLOBAL_STORE_B32  1, 57, 14, 25600
.no_tap_st:
    R4_V_FMAC_F32_E32    4, R_VSRC(32), 32
    R4_V_FMAC_F32_E32    4, R_VSRC(33), 33
    R4_V_FMAC_F32_E32    4, R_VSRC(34), 34
    R4_V_FMAC_F32_E32    4, R_VSRC(35), 35
    R4_V_FMAC_F32_E32    4, R_VSRC(36), 36
    R4_V_FMAC_F32_E32    4, R_VSRC(37), 37
    R4_V_FMAC_F32_E32    4, R_VSRC(38), 38
    R4_V_FMAC_F32_E32    4, R_VSRC(39), 39
    R4_V_FMAC_F32_E32    4, R_VSRC(40), 40
    R4_V_FMAC_F32_E32    4, R_VSRC(41), 41
    R4_V_FMAC_F32_E32    4, R_VSRC(42), 42
    R4_V_FMAC_F32_E32    4, R_VSRC(43), 43
    R4_V_FMAC_F32_E32    4, R_VSRC(44), 44
    R4_V_FMAC_F32_E32    4, R_VSRC(45), 45
    R4_V_FMAC_F32_E32    4, R_VSRC(46), 46
    R4_V_FMAC_F32_E32    4, R_VSRC(47), 47
    R4_V_FMAC_F32_E32    4, R_VSRC(48), 48
    R4_V_FMAC_F32_E32    4, R_VSRC(49), 49
    R4_V_FMAC_F32_E32    4, R_VSRC(50), 50
    R4_V_FMAC_F32_E32    4, R_VSRC(51), 51
    R4_V_FMAC_F32_E32    4, R_VSRC(52), 52
    R4_V_FMAC_F32_E32    4, R_VSRC(53), 53
    R4_V_FMAC_F32_E32    4, R_VSRC(54), 54
    R4_V_FMAC_F32_E32    4, R_VSRC(55), 55
    R4_V_FMAC_F32_E32    4, R_VSRC(56), 56
    R4_V_FMAC_F32_E32    4, R_VSRC(57), 57

    ; Reduce ss2 across 8 waves
    R4_WAVE32_SUM_F32    4, 5
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 2
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_DS_STORE_B32      5, 4, 0
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BARRIER

    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_DS_LOAD_B32       4, 6, 0
    R4_DS_LOAD_B32       5, 6, 4
    R4_DS_LOAD_B32       7, 6, 8
    R4_DS_LOAD_B32       8, 6, 12
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     7, R_VSRC(7), 8
    R4_V_ADD_F32_E32     4, R_VSRC(4), 7
    R4_DS_LOAD_B32       5, 6, 16
    R4_DS_LOAD_B32       7, 6, 20
    R4_DS_LOAD_B32       8, 6, 24
    R4_DS_LOAD_B32       9, 6, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     5, R_VSRC(5), 7
    R4_V_ADD_F32_E32     8, R_VSRC(8), 9
    R4_V_ADD_F32_E32     5, R_VSRC(5), 8
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5

    ; rstd_pre = rsq(ss2 / 6656 + 1e-5) -> v6
    R4_V_MUL_F32_LIT     6, 0x391D89D9, 4
    R4_V_ADD_F32_LIT     6, 0x3727C5AC, 6           ; + 1e-5f
    R4_V_RSQ_F32_E32     6, R_VSRC(6)

    ; --- Pass 3: x_new * rstd_pre * pre_w -> Q8_1 ---
    R4_S_MOV_B32_LIT     29, 256                    ; gid stride
    R4_V_MOV_B32_E32     7, R_VSRC(0)               ; gid = tid
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     8, R_VSRC(32), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 128
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(33), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 129
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(34), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 130
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(35), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 131
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(36), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 132
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(37), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 133
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(38), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 134
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(39), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 135
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(40), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 136
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(41), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 137
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(42), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 138
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(43), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 139
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(44), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 140
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(45), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 141
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(46), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 142
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(47), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 143
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(48), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 144
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(49), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 145
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(50), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 146
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(51), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 147
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(52), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 148
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(53), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 149
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(54), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 150
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(55), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 151
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(56), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 152
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_V_MUL_F32_E32     8, R_VSRC(57), 6
    R4_V_MUL_F32_E32     8, R_VSRC(8), 153
    WAVE32_QUANT_Q8_1    8, 7, 12, 10, 22

    R4_S_ENDPGM
