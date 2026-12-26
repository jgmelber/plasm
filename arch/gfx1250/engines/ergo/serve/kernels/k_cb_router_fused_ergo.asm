; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; serve/kernels/k_cb_router_fused_ergo.asm - router GEMM + top-8 + expert buckets, one dispatch
;
; Replaces k_cb_dense_router_* -> k_ergo_router -> k_cb_moe_bucket_fast (16-row tiles) or
; k_cb_moe_bucket_m32_ergo (32-row tiles) for M <= 224.
; Same outputs: ids, weights, tile_local_e, tile_tok_ids, tok_tile_slot, meta[0], in the same order.
;
; Launch: block 32 (one wave a workgroup), NT = ceil(M / 48), grid = NT * 256 + 1 workgroups.
;   A  units g < NT * 256: 48 rows x 32 experts x 256 inputs. g = tile * 256 + n * 32 + s:
;      inputs s * 256 .. + 255, experts x + 32 j with x = 4n .. 4n + 3, j = 0..7.
;      Partial logits go to part[row][s][x][j].
;   B  unit g < M, after its part of A: adds the 32 partials of row g in a fixed order (all
;      ranks get the same bits), sigmoid, + bias, top-8, ids and weights, one mail entry.
;   C  the last workgroup: waits for the mail of all rows, builds the tile tables.
; Hand-over: a word of part or mail that has not been written yet is 0xFFFFFFFF; a reader polls until
; no word has that value. A partial logit cannot have it (a WMMA NaN is not all ones). The host fills
; mail and two part buffers once and swaps the two every dispatch: each unit cleans its share of the
; one used by the previous dispatch (M_prev rows, 0 = clean), C cleans the mail. Polls are bounded;
; the exit is that of lamp_err.inc (kernel id 10).
; Ties: the winner has the smallest (bitrev5(e & 31), e >> 5), as in k_ergo_router.
;
; Kernarg (144 B):
;   +0x00 x bf16[M, 8192]     +0x08 gate bf16[256, 8192]   +0x10 bias f32[256]
;   +0x18 part 32 KiB a row   +0x20 mail 16 B a row (both 128 B aligned, 0xFF, no other user)
;   +0x28 ids i32[M, 8]       +0x30 weights f32[M, 8]
;   +0x38 tile_local_e        +0x40 tile_tok_ids           +0x48 tok_tile_slot      +0x50 meta
;   +0x58 u32 M   +0x5C u32 max_tiles   +0x60 u32 rank   +0x64 f32 scale   +0x68 lamp_err
;   +0x70 logits f32[M, 256] or NULL    +0x78 u32 poll limit (0 = default)  +0x7C u32 NT
;   +0x80 part_prev                     +0x88 u32 M_prev                +0x8C u32 log2 of the rows a tile (4, 5)
; ============================================================================
bits 64
%include "gfx1250_ext.inc"
%include "../../muse_spark/serving/kernels/lamp_err.inc"

%define MAXCH       7                       ; 32-row chunks (224 rows)
%define TBL_STRIDE  528                     ; LDS: 65 entries {first slot, row mask} a chunk
%define LE_OFF      4096                    ; LDS image of tile_local_e
%define IMG_OFF     5184                    ; LDS image of tile_tok_ids; the word before it takes the -1 slots
%define LDS_BYTES   20992                   ; tile_tok_ids: at most 236 x 16 entries (224 rows, 32-row tiles)
%define IMG_LOADS   30                      ; ... = 30 loads of 8 x 16
%define SPIN_LIMIT  0x00200000

%define S_X      4
%define S_W      6
%define S_BIAS   8
%define S_PART   10
%define S_MAIL   12
%define S_IDS    14
%define S_WT     16
%define S_TLE    18
%define S_TTOK   20
%define S_SLOT   22
%define S_META   24
%define S_M      26
%define S_MAXT   27
%define S_RANK   28
%define S_SCALE  29
%define S_LOGITS 32
%define S_SPIN   34
%define S_NT     35
%define S_G      36
%define S_CNT    60
%define S_BM1    57                          ; C: rows a tile - 1
%define S_BSH    63                          ; C: log2 of the rows a tile

%assign _msb 0
%macro MSB 1                                ; VGPR banks: src0 | src1 << 2 | src2 << 4 | dst << 6
%if (%1) != _msb
    G1250_S_SET_VGPR_MSB ((_msb << 8) | (%1))
    %assign _msb (%1)
%endif
%endmacro
%macro WMMA0 3                              ; first WMMA of a chain: accumulator input 0
    dd (0xCC620000 | (%1)), (0x1A000000 | ((256 + (%3)) << 9) | (256 + (%2)))
%endmacro
%macro WMMA_WAIT 0                          ; last WMMA -> store of its result
    %rep 4
    R4_V_NOP
    %endrep
    G1250_S_WAIT_ALU     0x0f9f
%endmacro
%macro PKADD 3                              ; v_pk_add_f32 on VGPR pairs
    dd (0xCC294000 | (%1)), (0x1A000000 | ((256 + (%3)) << 9) | (256 + (%2)))
%endmacro
%macro VGT_U64 3                            ; sdst = pair a > pair b
    G1250_ENC_VOP3 0x05c, %1, R_VSRC(%2), R_VSRC(%3), R_IMM(0), 0, 0
%endmacro
%macro VMAX3_U32 4
    G1250_ENC_VOP3 0x21e, %1, R_VSRC(%2), R_VSRC(%3), R_VSRC(%4), 0, 0
%endmacro
%macro VLSHLREV_B64 3                       ; vdst pair, shift VGPR, source pair
    dd (0x3E000000 | ((%1) << 17) | ((%3) << 9) | (256 + (%2)))
%endmacro
%macro VBCNT 3                              ; popcount(src0) + src1
    G1250_ENC_VOP3 0x31e, %1, R_VSRC(%2), R_VSRC(%3), R_IMM(0), 0, 0
%endmacro
%macro VUNORD 3                             ; sdst = a or b is NaN
    G1250_ENC_VOP3 0x018, %1, R_VSRC(%2), R_VSRC(%3), R_IMM(0), 0, 0
%endmacro
%macro SBFM_LO 2                            ; sdst = (1 << ssrc[4:0]) - 1
    G1250_ENC_SOP2 0x2a, %1, %2, R_IMM(0), 0
%endmacro
%macro ADDR64 3                             ; sdst pair = base pair + u32
    R4_S_ADD_CO_U32      %1, %2, %3
    R4_S_ADD_CO_CI_U32   (%1 + 1), (%2 + 1), R_IMM(0)
%endmacro
; one layer of compare-exchanges on the pairs K0..K7: CEL a, b, ... puts the larger key of each two
; slots in the first. KT0..KT3 are free pairs. (v_max_u64 / v_min_u64 take 32 cycles, this about 7.)
%macro CEL 2-8
    %assign _c 0
    %rep %0 / 2
    VGT_U64 (76 + _c), K%2, K%1
    %rotate 2
    %assign _c _c + 1
    %endrep
    %assign _c 0
    %rep %0 / 2
    G1250_V_CNDMASK_B32_E64 KT%[_c], R_VSRC(K%1), R_VSRC(K%2), (76 + _c)
    G1250_V_CNDMASK_B32_E64 (KT%[_c] + 1), R_VSRC(K%1 + 1), R_VSRC(K%2 + 1), (76 + _c)
    G1250_V_CNDMASK_B32_E64 K%2, R_VSRC(K%2), R_VSRC(K%1), (76 + _c)
    G1250_V_CNDMASK_B32_E64 (K%2 + 1), R_VSRC(K%2 + 1), R_VSRC(K%1 + 1), (76 + _c)
    %assign _t K%1
    %assign K%1 KT%[_c]
    %assign KT%[_c] _t
    %rotate 2
    %assign _c _c + 1
    %endrep
%endmacro

    G1250_KERNEL_DESC_FULL LDS_BYTES, 0, 144, (0xE00F0000 | ((512 - 1) / 16)), 0x84, (PREF_UNITS << 4), 0x0408, 0
_code:
    G1250_S_MOV_B64      64, R_IMM(0)
    G1250_V_NOP
    G1250_GLOBAL_PREFETCH_B8 0, 0, 64, 0, M_SCOPE_SE
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B256       20, 0, 64
    R4_S_LOAD_B256       28, 0, 96
    R4_S_LOAD_B128       80, 0, 128                 ; s[80:81] = part_prev, s82 = M_prev, s83 = log2 of the rows a tile
    R4_S_MOV_B32         S_G, S_TTMP9
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; i = lane & 15
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0             ; h = lane >> 4
    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 0            ; lane * 32
    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 0            ; lane * 16
    R4_V_LSHLREV_B32_E32 12, R_IMM(5), 2            ; h * 32
    R4_V_AND_B32_E32     3, R_IMM(7), 1
    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 3
    R4_V_LSHRREV_B32_E32 4, R_IMM(3), 1
    R4_V_ADD_NC_U32_E32  3, R_VSRC(4), 3            ; 32 * (i & 7) + (i >> 3)
    R4_S_WAIT_KMCNT      0
    G1250_S_MOV_B64      64, 30                     ; lamp_err
    R4_S_CMP_EQ_U32      S_SPIN, R_IMM(0)
    R4_S_MOV_B32_LIT     S_CNT, SPIN_LIMIT
    G1250_S_CSELECT_B32  S_CNT, S_CNT, S_SPIN
    R4_S_LSHL_B32        41, S_NT, R_IMM(8)
    R4_S_CMP_LT_U32      S_G, 41
    R4_S_CBRANCH_SCC0    .tables
    R4_S_LSHR_B32        37, S_G, R_IMM(8)          ; t = row tile
    R4_S_LSHR_B32        40, S_G, R_IMM(5)
    R4_S_AND_B32         40, 40, R_IMM(7)           ; n
    R4_S_AND_B32         39, S_G, R_IMM(31)         ; s
    R4_S_LSHL_B32        41, 40, R_IMM(2)           ; 4n
    R4_V_ADD_NC_U32_E32  3, 41, 3                   ; expert of W row i (first W tile)
    G1250_V_LSHL_OR_B32  4, R_VSRC(3), R_IMM(14), R_VSRC(12)
    R4_V_ADD_NC_U32_E32  3, R_IMM(2), 3
    G1250_V_LSHL_OR_B32  5, R_VSRC(3), R_IMM(14), R_VSRC(12)
    R4_S_MUL_I32         48, 37, R_IMM(48)          ; first row of the tile
    R4_V_ADD_NC_U32_E32  6, 48, 1                   ; row
    R4_V_ADD_NC_U32_E32  7, R_IMM(16), 6
    R4_V_ADD_NC_U32_E32  8, R_IMM(32), 6
    R4_V_ADD_NC_U32_E32  9, 41, 2                   ; x = 4n + h
    R4_V_LSHLREV_B32_E32 9, R_IMM(5), 9
    G1250_V_LSHL_ADD_U32 9, R_VSRC(6), R_IMM(15), R_VSRC(9) ; partial offset of the first X tile
    R4_S_LSHL_B32        49, 39, R_IMM(9)           ; s * 512
    R4_S_LSHL_B32        51, 39, R_IMM(10)          ; s * 1024

; --- A: partial logits of 48 rows x 32 experts x 256 inputs ------------------
    ADDR64               42, S_W, 49
    ADDR64               44, S_X, 49
    ADDR64               46, S_PART, 51
    ADDR64               80, 80, 51
    R4_S_SUB_CO_U32      50, S_M, 48                ; rows left from the tile's first (> 0)
    R4_S_SUB_CO_U32      52, S_M, R_IMM(1)
    G1250_V_MIN_U32_E32  6, 52, 6                   ; rows past the end load the last row
    G1250_V_MIN_U32_E32  7, 52, 7
    G1250_V_MIN_U32_E32  8, 52, 8
    G1250_V_LSHL_OR_B32  6, R_VSRC(6), R_IMM(14), R_VSRC(12)
    G1250_V_LSHL_OR_B32  7, R_VSRC(7), R_IMM(14), R_VSRC(12)
    G1250_V_LSHL_OR_B32  8, R_VSRC(8), R_IMM(14), R_VSRC(12)
    G1250_S_WAIT_ALU     0x0f9f
%macro XLOAD 1                              ; X tile: v[256 + 64 mu ..], K = 32 q + 16 h + 0..15
    MSB 0x40
    %assign _q 0
    %rep 8
    G1250_GLOBAL_LOAD_B128 (64 * %1 + 8 * _q), (6 + %1), 44, (64 * _q)
    G1250_GLOBAL_LOAD_B128 (64 * %1 + 8 * _q + 4), (6 + %1), 44, (64 * _q + 16)
    %assign _q _q + 1
    %endrep
    MSB 0
%endmacro
    %assign _w 0
    %rep 2
    %assign _q 0
    %rep 8
    G1250_GLOBAL_LOAD_B128 (16 + 64 * _w + 8 * _q), (4 + _w), 42, (64 * _q)
    G1250_GLOBAL_LOAD_B128 (16 + 64 * _w + 8 * _q + 4), (4 + _w), 42, (64 * _q + 16)
    %assign _q _q + 1
    %endrep
    %assign _w _w + 1
    %endrep
    XLOAD 0
    R4_S_CMP_LT_U32      R_IMM(16), 50
    R4_S_CBRANCH_SCC0    .x_done
    XLOAD 1
    R4_S_CMP_LT_U32      R_IMM(32), 50
    R4_S_CBRANCH_SCC0    .x_done
    XLOAD 2
.x_done:
    R4_S_CMP_LT_U32      S_G, S_M
    R4_S_CBRANCH_SCC0    .bias_done
    R4_V_LSHLREV_B32_E32 13, R_IMM(2), 0
    G1250_S_WAIT_ALU     0x0f9f
    %assign _j 0
    %rep 8
    R4_GLOBAL_LOAD_B32   (224 + _j), 13, S_BIAS, (128 * _j)
    %assign _j _j + 1
    %endrep
.bias_done:
    R4_S_WAIT_LOADCNT    0

%macro GEMM 1                               ; %1 X tiles; accumulators v[144 + 8 (w + 2 mu) ..]
    MSB 0x04
    %assign _q 0
    %rep 8
    %assign _mu 0
    %rep %1
    %assign _w 0
    %rep 2
    %if _q == 0
    WMMA0 (144 + 8 * (_w + 2 * _mu)), (16 + 64 * _w), (64 * _mu)
    %else
    G1250_V_WMMA_F32_16X16X32_BF16 (144 + 8 * (_w + 2 * _mu)), (16 + 64 * _w + 8 * _q), (64 * _mu + 8 * _q), (144 + 8 * (_w + 2 * _mu))
    %endif
    %assign _w _w + 1
    %endrep
    %assign _mu _mu + 1
    %endrep
    %assign _q _q + 1
    %endrep
    MSB 0
%endmacro
%macro PSTORE 1                             ; partials of X tile %1, rows below M
    R4_S_SUB_CO_U32      53, 50, R_IMM(16 * %1)
    R4_V_CMP_GT_U32_E32  53, 1
    R4_S_MOV_B32         S_EXEC_LO, S_VCC_LO
    %assign _w 0
    %rep 2
    G1250_GLOBAL_STORE_B128 9, (144 + 8 * (_w + 2 * %1)), 46, (0x80000 * %1 + 64 * _w), M_SCOPE_DEV
    G1250_GLOBAL_STORE_B128 9, (144 + 8 * (_w + 2 * %1) + 4), 46, (0x80000 * %1 + 64 * _w + 16), M_SCOPE_DEV
    %assign _w _w + 1
    %endrep
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
%endmacro
%macro CLEAN 0                              ; rows t * 48 .. + 47 (and + NT tiles ..) of part_prev, below M_prev
    %assign _j 0
    %rep 4
    R4_V_MOV_B32_E32     (216 + _j), R_NEG(1)
    %assign _j _j + 1
    %endrep
    R4_S_MUL_I32         83, 37, R_IMM(48)          ; first row
    R4_S_MUL_I32         84, S_NT, R_IMM(48)
    R4_S_LSHL_B32        85, 84, R_IMM(15)
%%next:
    %assign _mu 0
    %rep 3
    R4_S_ADD_CO_U32      53, 83, R_IMM(16 * _mu)
    R4_S_CMP_LT_U32      53, 82
    R4_S_CBRANCH_SCC0    %%done
    R4_S_SUB_CO_U32      53, 82, 53
    R4_V_CMP_GT_U32_E32  53, 1
    R4_S_MOV_B32         S_EXEC_LO, S_VCC_LO
    G1250_S_WAIT_ALU     0x0f9f
    %assign _w 0
    %rep 2
    G1250_GLOBAL_STORE_B128 9, 216, 80, (0x80000 * _mu + 64 * _w), M_SCOPE_DEV
    G1250_GLOBAL_STORE_B128 9, 216, 80, (0x80000 * _mu + 64 * _w + 16), M_SCOPE_DEV
    %assign _w _w + 1
    %endrep
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    %assign _mu _mu + 1
    %endrep
    R4_S_ADD_CO_U32      83, 83, 84
    G1250_S_WAIT_XCNT    0                          ; the stores may still need s[80:81]
    ADDR64               80, 80, 85
    R4_S_BRANCH          %%next
%%done:
%endmacro
    R4_S_CMP_LT_U32      R_IMM(16), 50
    R4_S_CBRANCH_SCC0    .gemm1
    R4_S_CMP_LT_U32      R_IMM(32), 50
    R4_S_CBRANCH_SCC0    .gemm2
    GEMM 3
    WMMA_WAIT
    PSTORE 0
    PSTORE 1
    PSTORE 2
    R4_S_BRANCH          .a_done
.gemm2:
    GEMM 2
    WMMA_WAIT
    PSTORE 0
    PSTORE 1
    R4_S_BRANCH          .a_done
.gemm1:
    GEMM 1
    WMMA_WAIT
    PSTORE 0
.a_done:
    R4_S_CMP_LT_U32      S_G, S_M
    R4_S_CBRANCH_SCC1    .row
.end:
    CLEAN
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

; --- B: one row: sum of the partials, top-8, mail ----------------------------
; v[256 + 8 s + j] = partial s of expert lane + 32 j. Eight groups of four partials {q, q + 8, q + 16,
; q + 24} are polled in turn, all in flight: a group is checked when its loads are back and loaded
; again at once, so a late partial costs one round trip. s76 = groups that are complete.
%macro GLOAD 1
    MSB 0x40
    %assign _s %1
    %rep 4
    G1250_S_WAIT_ALU 0xdf9f   ; gfx1250 hazard: va_vdst(13)
    G1250_GLOBAL_LOAD_B128 (8 * _s), 10, 48, (1024 * _s), M_SCOPE_DEV
    G1250_S_WAIT_ALU 0x3f9f   ; gfx1250 hazard: va_vdst(3)
    G1250_GLOBAL_LOAD_B128 (8 * _s + 4), 10, 48, (1024 * _s + 16), M_SCOPE_DEV
    %assign _s _s + 8
    %endrep
    MSB 0
%endmacro
.row:
    R4_S_MUL_I32         70, S_M, R_IMM(5)          ; early polls only slow the writers down: sleep
    R4_S_LSHR_B32        70, 70, R_IMM(4)           ; 8 + 5 M / 16 units of 64 clocks (tuned)
    R4_S_ADD_CO_U32      70, 70, R_IMM(8)
    dd 0xBE805800 | 70                              ; s_sleep_var s70
    R4_S_LSHL_B32        48, S_G, R_IMM(15)
    ADDR64               48, S_PART, 48
    R4_S_MOV_B32         76, R_IMM(0)
    R4_S_MOV_B32_LIT     77, 255
    %assign _g 0
    %rep 8
    GLOAD _g
    %assign _g _g + 1
    %endrep
    G1250_S_WAIT_ALU     0xff83                     ; the stores of A have read v[144..191]
.row_poll:
    %assign _g 0
    %rep 8
    R4_S_WAIT_LOADCNT    56                         ; the seven other groups may be in flight
    MSB 0x05
    %assign _j 0
    %rep 4
    PKADD (16 + 8 * _g + 2 * _j), (8 * _g + 2 * _j), (8 * (_g + 16) + 2 * _j)
    PKADD (80 + 8 * _g + 2 * _j), (8 * (_g + 8) + 2 * _j), (8 * (_g + 24) + 2 * _j)
    %assign _j _j + 1
    %endrep
    MSB 0
    %assign _j 0
    %rep 4
    PKADD (144 + 8 * _g + 2 * _j), (16 + 8 * _g + 2 * _j), (80 + 8 * _g + 2 * _j)
    %assign _j _j + 1
    %endrep
    VUNORD 70, (144 + 8 * _g), (145 + 8 * _g)
    VUNORD 71, (146 + 8 * _g), (147 + 8 * _g)
    VUNORD 72, (148 + 8 * _g), (149 + 8 * _g)
    VUNORD 73, (150 + 8 * _g), (151 + 8 * _g)
    R4_S_OR_B32          70, 70, 71
    R4_S_OR_B32          72, 72, 73
    R4_S_OR_B32          70, 70, 72
    R4_S_CMP_EQ_U32      70, R_IMM(0)
    R4_S_CBRANCH_SCC1    .in %+ _g
    ; a NaN: a partial that has not arrived, or real NaN data (no word is the empty value)
    %assign _k 0
    %rep 4
    R4_V_MOV_B32_E32     (24 + _k), R_IMM(0)
    %assign _k _k + 1
    %endrep
    MSB 0x05
    %assign _k 0
    %rep 16
    VMAX3_U32 (24 + (_k & 3)), (8 * _g + 64 * (_k & 3) + 2 * (_k >> 2)), (8 * _g + 64 * (_k & 3) + 2 * (_k >> 2) + 1), (24 + (_k & 3))
    %assign _k _k + 1
    %endrep
    MSB 0
    VMAX3_U32 24, 24, 25, 26
    G1250_V_MAX_U32_E32  24, R_VSRC(24), 27
    R4_V_CMP_EQ_U32_E32  R_NEG(1), 24
    R4_S_CMP_EQ_U32      S_VCC_LO, R_IMM(0)
    R4_S_CBRANCH_SCC0    .again %+ _g
.in %+ _g:
    %if _g < 7
    R4_S_OR_B32          76, 76, R_IMM(1 << _g)
    %else
    R4_S_MOV_B32_LIT     70, 128
    R4_S_OR_B32          76, 76, 70
    %endif
    R4_S_CMP_EQ_U32      76, 77
    R4_S_CBRANCH_SCC1    .row_in
.again %+ _g:
    G1250_S_WAIT_ALU     0x0f9f                     ; the sums have read the registers the loads overwrite
    GLOAD _g
    %assign _g _g + 1
    %endrep
    R4_S_SUB_CO_U32      S_CNT, S_CNT, R_IMM(1)
    R4_S_MOV_B32_LIT     69, 0x000003FF
    R4_S_AND_B32         68, S_CNT, 69
    R4_S_CMP_EQ_U32      68, R_IMM(0)
    R4_S_CBRANCH_SCC0    .row_more
    R4_S_WAIT_LOADCNT    0                          ; both exits below: no loads in flight
.row_more:
    LAMP_POLL_TAIL       S_CNT, .row_poll

.row_in:
    ; rest of the sum: the 8 groups, pairwise
    %assign _s 0
    %rep 4
    %assign _j 0
    %rep 4
    PKADD (48 + 8 * _s + 2 * _j), (144 + 8 * _s + 2 * _j), (176 + 8 * _s + 2 * _j)
    %assign _j _j + 1
    %endrep
    %assign _s _s + 1
    %endrep
    %assign _s 0
    %rep 2
    %assign _j 0
    %rep 4
    PKADD (32 + 8 * _s + 2 * _j), (48 + 8 * _s + 2 * _j), (64 + 8 * _s + 2 * _j)
    %assign _j _j + 1
    %endrep
    %assign _s _s + 1
    %endrep
    %assign _j 0
    %rep 4
    PKADD (16 + 2 * _j), (32 + 2 * _j), (40 + 2 * _j)
    %assign _j _j + 1
    %endrep
.row_go:
    R4_S_OR_B32          70, S_LOGITS, S_LOGITS + 1
    R4_S_CMP_EQ_U32      70, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_logits
    R4_S_LSHL_B32        70, S_G, R_IMM(10)
    ADDR64               70, S_LOGITS, 70
    R4_V_LSHLREV_B32_E32 13, R_IMM(2), 0
    G1250_S_WAIT_ALU     0x0f9f
    %assign _j 0
    %rep 8
    G1250_GLOBAL_STORE_B32 13, (16 + _j), 70, (128 * _j)
    %assign _j _j + 1
    %endrep
.no_logits:
    R4_S_MOV_B32_LIT     51, 0xBFB8AA3B             ; -log2(e)
    R4_S_MOV_B32_LIT     52, 0x80000000
    R4_S_MOV_B32_LIT     53, -224
    R4_S_MOV_B32_LIT     54, 255
    ; score v[24..31] = sigmoid(logit)
    %assign _j 0
    %rep 8
    R4_V_MUL_F32_E32     (24 + _j), 51, (16 + _j)
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 8
    R4_V_EXP_F32_E32     (24 + _j), R_VSRC(24 + _j)
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (24 + _j), R_F1, (24 + _j)
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 8
    R4_V_RCP_F32_E32     (24 + _j), R_VSRC(24 + _j)
    %assign _j _j + 1
    %endrep
    ; 64-bit keys v[40 + 2j]: high word orders score + bias, low word the ties; id in bits 7:0
    G1250_V_BFREV_B32_E32 14, R_VSRC(0)
    R4_V_LSHRREV_B32_E32 14, R_IMM(27), 14
    R4_V_LSHLREV_B32_E32 14, R_IMM(3), 14
    R4_V_SUB_NC_U32_E32  14, 54, 14
    G1250_V_LSHL_OR_B32  40, R_VSRC(14), R_IMM(8), R_VSRC(0)
    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(24 + _j), (224 + _j)
    %assign _j _j + 1
    %endrep
    G1250_S_WAIT_ALU     0x0f9f
    R4_DS_STORE_B128     10, 24, 0                  ; scores for the winners' lookup
    R4_DS_STORE_B128     10, 28, 16
    %assign _j 0
    %rep 8
    R4_V_ASHRREV_I32_E32 (56 + _j), R_IMM(31), (32 + _j)
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 8
    R4_V_OR_B32_E32      (56 + _j), 52, (56 + _j)
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 8
    R4_V_XOR_B32_E32     (41 + 2 * _j), R_VSRC(56 + _j), (32 + _j)
    %if _j
    R4_V_ADD_NC_U32_E32  (40 + 2 * _j), 53, (38 + 2 * _j)
    %endif
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 8
    %assign K%[_j] (40 + 2 * _j)
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 4
    %assign KT%[_j] (56 + 2 * _j)
    %assign _j _j + 1
    %endrep
    ; each lane sorts its 8 keys (descending)
    CEL 0, 2, 1, 3, 4, 6, 5, 7
    CEL 0, 4, 1, 5, 2, 6, 3, 7
    CEL 0, 1, 2, 3, 4, 5, 6, 7
    CEL 2, 4, 3, 5
    CEL 1, 4, 3, 6
    CEL 1, 2, 3, 4, 5, 6
    ; merge with the partner lane: the 8 largest of 16, five times
    R4_S_MOV_B32_LIT     55, 0x76543210
    R4_S_MOV_B32_LIT     56, 0xFEDCBA98
    %assign _x 16
    %rep 5
    %assign _j 0
    %rep 8
    %if _x == 16
    G1250_V_PERMLANEX16_B32 (64 + 2 * _j), R_VSRC(K%[_j]), 55, 56
    G1250_V_PERMLANEX16_B32 (65 + 2 * _j), R_VSRC(K%[_j] + 1), 55, 56
    %else
    G1250_V_MOV_B32_DPP  (64 + 2 * _j), (K%[_j]), DPP_ROW_XMASK(_x), DPP_ALL_ROWS_BANKS
    G1250_V_MOV_B32_DPP  (65 + 2 * _j), (K%[_j] + 1), DPP_ROW_XMASK(_x), DPP_ALL_ROWS_BANKS
    %endif
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 8
    VGT_U64 (72 + _j), (64 + 2 * (7 - _j)), K%[_j]
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 8
    G1250_V_CNDMASK_B32_E64 K%[_j], R_VSRC(K%[_j]), R_VSRC(64 + 2 * (7 - _j)), (72 + _j)
    G1250_V_CNDMASK_B32_E64 (K%[_j] + 1), R_VSRC(K%[_j] + 1), R_VSRC(65 + 2 * (7 - _j)), (72 + _j)
    %assign _j _j + 1
    %endrep
    CEL 0, 4, 1, 5, 2, 6, 3, 7
    CEL 0, 2, 1, 3, 4, 6, 5, 7
    CEL 0, 1, 2, 3, 4, 5, 6, 7
    %assign _x _x >> 1
    %endrep
    ; lane 0 finishes the row: v[80 + k] = id, v[96 + k] = score
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    %assign _j 0
    %rep 8
    R4_V_AND_B32_E32     (80 + _j), 54, K%[_j]
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 8
    R4_V_LSHRREV_B32_E32 (88 + _j), R_IMM(5), (80 + _j)
    R4_V_AND_B32_E32     (96 + _j), R_IMM(31), (80 + _j)
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 8
    R4_V_LSHLREV_B32_E32 (88 + _j), R_IMM(2), (88 + _j)
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 8
    G1250_V_LSHL_OR_B32  (88 + _j), R_VSRC(96 + _j), R_IMM(5), R_VSRC(88 + _j)
    %assign _j _j + 1
    %endrep
    G1250_S_WAIT_ALU     0x0f9f
    %assign _j 0
    %rep 8
    R4_DS_LOAD_B32       (96 + _j), (88 + _j), 0
    %assign _j _j + 1
    %endrep
    R4_S_LSHL_B32        57, S_RANK, R_IMM(6)
    R4_S_LSHL_B32        70, S_G, R_IMM(5)
    ADDR64               74, S_WT, 70
    ADDR64               72, S_IDS, 70
    R4_S_LSHL_B32        70, S_G, R_IMM(4)
    ADDR64               70, S_MAIL, 70
    R4_V_MOV_B32_E32     15, R_IMM(0)
    R4_V_MOV_B32_E32     120, R_IMM(0)              ; mail: 64-bit mask of local experts, 8 codes
    R4_V_MOV_B32_E32     121, R_IMM(0)
    R4_V_MOV_B32_E32     125, R_IMM(0)
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     14, R_VSRC(96), 15         ; sum in winner order, from 0.0
    %assign _j 1
    %rep 7
    R4_V_ADD_F32_E32     14, R_VSRC(96 + _j), 14
    %assign _j _j + 1
    %endrep
    R4_V_ADD_F32_LIT     14, 0x1E3CE508, 14         ; + 1e-20
    R4_V_RCP_F32_E32     14, R_VSRC(14)
    R4_V_MUL_F32_E32     14, S_SCALE, 14
    %assign _j 0
    %rep 8
    R4_V_XOR_B32_E32     (80 + _j), 57, (80 + _j)   ; local id if below 64
    R4_V_MUL_F32_E32     (96 + _j), R_VSRC(96 + _j), 14
    R4_V_CMP_GT_U32_E32  R_IMM(64), (80 + _j)
    G1250_V_CNDMASK_B32_E64 (104 + _j), R_NEG(1), R_VSRC(80 + _j), S_VCC_LO
    G1250_V_CNDMASK_B32_E64 (112 + _j), R_IMM(0), R_VSRC(96 + _j), S_VCC_LO
    G1250_V_CNDMASK_B32_E64 124, R_IMM(0), R_IMM(1), S_VCC_LO
    VLSHLREV_B64         126, (80 + _j), 124
    R4_V_OR_B32_E32      120, R_VSRC(126), 120
    R4_V_OR_B32_E32      121, R_VSRC(127), 121
    G1250_V_MIN_U32_E32  (88 + _j), R_IMM(64), (80 + _j)
    %assign _j _j + 1
    %endrep
    G1250_V_LSHL_OR_B32  122, R_VSRC(91), R_IMM(8), R_VSRC(90)
    G1250_V_LSHL_OR_B32  123, R_VSRC(95), R_IMM(8), R_VSRC(94)
    G1250_V_LSHL_OR_B32  122, R_VSRC(122), R_IMM(8), R_VSRC(89)
    G1250_V_LSHL_OR_B32  123, R_VSRC(123), R_IMM(8), R_VSRC(93)
    G1250_V_LSHL_OR_B32  122, R_VSRC(122), R_IMM(8), R_VSRC(88)
    G1250_V_LSHL_OR_B32  123, R_VSRC(123), R_IMM(8), R_VSRC(92)
    G1250_S_WAIT_ALU     0x0f9f
    G1250_GLOBAL_STORE_B128 15, 120, 70, 0, M_SCOPE_DEV
    G1250_GLOBAL_STORE_B128 15, 104, 72, 0
    G1250_GLOBAL_STORE_B128 15, 108, 72, 16
    G1250_GLOBAL_STORE_B128 15, 112, 74, 0
    G1250_GLOBAL_STORE_B128 15, 116, 74, 16
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    CLEAN
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

; --- C: tile tables ----------------------------------------------------------
; chunk c = rows 32 c + lane. v[32 + 4c ..] = mail {mask_lo, mask_hi, codes 0-3, codes 4-7}
.tables:
    R4_S_MOV_B32         S_BSH, 83
    SBFM_LO              S_BM1, 83
    %assign _j 0
    %rep 4
    R4_V_MOV_B32_E32     (4 + _j), R_NEG(1)
    %assign _j _j + 1
    %endrep
    G1250_V_LSHL_ADD_U32 18, R_VSRC(0), R_IMM(9), R_VSRC(11) ; lane * TBL_STRIDE
    R4_V_MOV_B32_E32     20, R_NEG(1)
    R4_V_MOV_B32_E32     21, R_IMM(0)
    G1250_S_WAIT_ALU     0x0f9f
    %assign _j 0
    %rep (LDS_BYTES - LE_OFF) / 512
    R4_DS_STORE_B128     11, 4, (LE_OFF + 512 * _j)
    %assign _j _j + 1
    %endrep
    R4_S_MOV_B32_LIT     S_EXEC_LO, (1 << MAXCH) - 1
    G1250_DS_STORE_B64   18, 20, 512                ; entry 64 of every chunk: slot -1
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    ; bit-matrix transpose: own-bits mask and rotation for the exchange with lane ^ k
    R4_S_MOV_B32_LIT     80, 0x0000FFFF
    R4_S_MOV_B32_LIT     81, 0x00FF00FF
    R4_S_MOV_B32_LIT     82, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     83, 0x33333333
    R4_S_MOV_B32_LIT     84, 0x55555555
    R4_S_MOV_B32_LIT     85, 0xFFFF0000
    R4_S_MOV_B32_LIT     86, 0xFF00FF00
    R4_S_MOV_B32_LIT     87, 0xF0F0F0F0
    R4_S_MOV_B32_LIT     88, 0xCCCCCCCC
    R4_S_MOV_B32_LIT     89, 0xAAAAAAAA
    %assign _j 0
    %rep 5
    G1250_V_CNDMASK_B32_E64 (240 + _j), R_IMM(32 - (16 >> _j)), R_IMM(16 >> _j), (85 + _j)
    G1250_V_CNDMASK_B32_E64 (245 + _j), (80 + _j), (85 + _j), (85 + _j)
    %assign _j _j + 1
    %endrep
    G1250_ENC_VOP3       0x31d, 2, R_VSRC(0), R_IMM(0), R_IMM(0), 0, 0 ; v2 = (1 << lane) - 1
    R4_S_MOV_B32_LIT     58, 0x40404040
    ; s[90 + c] = lanes with a row; the others keep {0, 0, 64 x 8}
    R4_S_MOV_B32         70, S_M
    %assign _c 0
    %rep MAXCH
    R4_V_MOV_B32_E32     (32 + 4 * _c), R_IMM(0)
    R4_V_MOV_B32_E32     (33 + 4 * _c), R_IMM(0)
    R4_V_MOV_B32_E32     (34 + 4 * _c), 58
    R4_V_MOV_B32_E32     (35 + 4 * _c), 58
    SBFM_LO              (90 + _c), 70
    R4_S_SUB_CO_U32      71, 70, R_IMM(32)
    R4_S_CMP_GE_U32      70, R_IMM(32)
    G1250_S_CSELECT_B32  (90 + _c), R_NEG(1), (90 + _c)
    G1250_S_CSELECT_B32  70, 71, R_IMM(0)
    %assign _c _c + 1
    %endrep
    R4_S_ADD_CO_U32      59, S_M, R_IMM(31)
    R4_S_LSHR_B32        59, 59, R_IMM(5)           ; chunks in use
.mail_poll:
    G1250_S_WAIT_ALU     0x0f9f                     ; the last check has read the registers the loads overwrite
    %assign _c 0
    %rep MAXCH
    R4_S_MOV_B32         S_EXEC_LO, (90 + _c)
    G1250_S_WAIT_ALU 0x4f9f   ; gfx1250 hazard: va_vdst(4)
    G1250_GLOBAL_LOAD_B128 (32 + 4 * _c), 11, S_MAIL, (512 * _c), M_SCOPE_DEV
    %assign _c _c + 1
    %endrep
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_WAIT_LOADCNT    0
    %assign _c 0
    %rep MAXCH
    G1250_V_MAX_U32_E32  (18 + _c), R_VSRC(32 + 4 * _c), (33 + 4 * _c)
    %assign _c _c + 1
    %endrep
    %assign _c 0
    %rep MAXCH
    VMAX3_U32            (18 + _c), (34 + 4 * _c), (35 + 4 * _c), (18 + _c)
    %assign _c _c + 1
    %endrep
    VMAX3_U32            18, 18, 19, 20
    VMAX3_U32            21, 21, 22, 23
    VMAX3_U32            18, 18, 21, 24
    R4_V_CMP_EQ_U32_E32  R_NEG(1), 18
    R4_S_CMP_EQ_U32      S_VCC_LO, R_IMM(0)
    R4_S_CBRANCH_SCC1    .mail_in
    R4_S_SUB_CO_U32      S_CNT, S_CNT, R_IMM(1)
    LAMP_POLL_TAIL       S_CNT, .mail_poll

.mail_in:
    ; row masks by expert: v[32 + 4c] (experts 0-31), v[33 + 4c] (32-63), lane = expert
    R4_S_MOV_B32_LIT     55, 0x76543210
    R4_S_MOV_B32_LIT     56, 0xFEDCBA98
    R4_V_MOV_B32_E32     80, R_IMM(0)               ; rows so far
    R4_V_MOV_B32_E32     81, R_IMM(0)
    %assign _c 0
    %rep MAXCH
    %if _c
    R4_S_CMP_LT_U32      R_IMM(_c), 59
    R4_S_CBRANCH_SCC0    .counted
    %endif
    %assign _j 0
    %rep 5
    %if _j == 0
    G1250_V_PERMLANEX16_B32 18, R_VSRC(32 + 4 * _c), 55, 56
    G1250_V_PERMLANEX16_B32 19, R_VSRC(33 + 4 * _c), 55, 56
    %else
    G1250_V_MOV_B32_DPP  18, (32 + 4 * _c), DPP_ROW_XMASK(16 >> _j), DPP_ALL_ROWS_BANKS
    G1250_V_MOV_B32_DPP  19, (33 + 4 * _c), DPP_ROW_XMASK(16 >> _j), DPP_ALL_ROWS_BANKS
    %endif
    G1250_ENC_VOP3       0x216, 18, R_VSRC(18), R_VSRC(18), R_VSRC(240 + _j), 0, 0 ; rotate right
    G1250_ENC_VOP3       0x216, 19, R_VSRC(19), R_VSRC(19), R_VSRC(240 + _j), 0, 0
    G1250_ENC_VOP3       0x212, (32 + 4 * _c), R_VSRC(245 + _j), R_VSRC(32 + 4 * _c), R_VSRC(18), 0, 0
    G1250_ENC_VOP3       0x212, (33 + 4 * _c), R_VSRC(245 + _j), R_VSRC(33 + 4 * _c), R_VSRC(19), 0, 0
    %assign _j _j + 1
    %endrep
    R4_V_MOV_B32_E32     (64 + 2 * _c), R_VSRC(80)
    R4_V_MOV_B32_E32     (65 + 2 * _c), R_VSRC(81)
    VBCNT                80, (32 + 4 * _c), 80
    VBCNT                81, (33 + 4 * _c), 81
    %assign _c _c + 1
    %endrep
.counted:
    ; tiles an expert, first tile (exclusive sum over the 64 experts)
    R4_V_ADD_NC_U32_E32  82, S_BM1, 80
    R4_V_ADD_NC_U32_E32  83, S_BM1, 81
    R4_V_LSHRREV_B32_E32 82, S_BSH, 82
    R4_V_LSHRREV_B32_E32 83, S_BSH, 83
    R4_V_MOV_B32_E32     84, R_VSRC(82)
    R4_V_MOV_B32_E32     85, R_VSRC(83)
    %assign _x 1
    %rep 4
    G1250_V_ADD_NC_U32_DPP 84, 84, 84, DPP_ROW_SHR(_x), DPP_ALL_ROWS_BANKS
    G1250_V_ADD_NC_U32_DPP 85, 85, 85, DPP_ROW_SHR(_x), DPP_ALL_ROWS_BANKS
    %assign _x _x << 1
    %endrep
    G1250_V_READLANE_B32 70, R_VSRC(84), R_IMM(15)
    G1250_V_READLANE_B32 71, R_VSRC(85), R_IMM(15)
    G1250_V_READLANE_B32 72, R_VSRC(84), R_IMM(31)
    G1250_V_READLANE_B32 73, R_VSRC(85), R_IMM(31)
    R4_S_ADD_CO_U32      72, 72, 70                 ; tiles of experts 0-31
    R4_S_ADD_CO_U32      61, 73, 71
    R4_S_ADD_CO_U32      61, 61, 72                 ; all tiles
    R4_S_MOV_B32         S_EXEC_LO, 85              ; lanes 16-31
    R4_V_ADD_NC_U32_E32  84, 70, 84
    R4_V_ADD_NC_U32_E32  85, 71, 85
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_V_ADD_NC_U32_E32  85, 72, 85
    R4_V_SUB_NC_U32_E32  86, R_VSRC(84), 82         ; first tile
    R4_V_SUB_NC_U32_E32  87, R_VSRC(85), 83
    R4_V_LSHLREV_B32_E32 88, S_BSH, 86              ; first slot
    R4_V_LSHLREV_B32_E32 89, S_BSH, 87
    R4_V_LSHLREV_B32_E32 3, R_IMM(3), 0             ; table offset of expert lane
    R4_S_MOV_B32_LIT     62, 0x7F8
    ; table entries {slot of the chunk's first row, row mask}, then the slots of every row
    %assign _c 0
    %rep MAXCH
    %if _c
    R4_S_CMP_LT_U32      R_IMM(_c), 59
    R4_S_CBRANCH_SCC0    .looked
    %endif
    R4_V_ADD_NC_U32_E32  (152 + 4 * _c), R_VSRC(88), (64 + 2 * _c)
    R4_V_MOV_B32_E32     (153 + 4 * _c), R_VSRC(32 + 4 * _c)
    R4_V_ADD_NC_U32_E32  (154 + 4 * _c), R_VSRC(89), (65 + 2 * _c)
    R4_V_MOV_B32_E32     (155 + 4 * _c), R_VSRC(33 + 4 * _c)
    %assign _k 0
    %rep 8
    %if (_k & 3) == 0
    R4_V_LSHLREV_B32_E32 (184 + 8 * _c + _k), R_IMM(3), (34 + 4 * _c + (_k >> 2))
    %else
    R4_V_LSHRREV_B32_E32 (184 + 8 * _c + _k), R_IMM(8 * (_k & 3) - 3), (34 + 4 * _c + (_k >> 2))
    %endif
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep 8
    R4_V_AND_B32_E32     (184 + 8 * _c + _k), 62, (184 + 8 * _c + _k)
    %assign _k _k + 1
    %endrep
    G1250_S_WAIT_ALU     0x0f9f
    G1250_DS_STORE_B64   3, (152 + 4 * _c), (TBL_STRIDE * _c)
    G1250_DS_STORE_B64   3, (154 + 4 * _c), (TBL_STRIDE * _c + 256)
    MSB 0x40
    %assign _k 0
    %rep 8
    R4_DS_LOAD_B64       (16 * _c + 2 * _k), (184 + 8 * _c + _k), (TBL_STRIDE * _c)
    %assign _k _k + 1
    %endrep
    MSB 0
    %assign _c _c + 1
    %endrep
.looked:
    R4_S_WAIT_DSCNT      0
    R4_V_MOV_B32_E32     26, R_VSRC(0)              ; row
    %assign _c 0
    %rep MAXCH
    %if _c
    R4_S_CMP_LT_U32      R_IMM(_c), 59
    R4_S_CBRANCH_SCC0    .placed
    R4_V_ADD_NC_U32_E32  (26 + (_c & 1)), R_IMM(32), (26 + ((_c + 1) & 1))
    %endif
    MSB 0x01
    %assign _k 0
    %rep 8
    R4_V_AND_B32_E32     (184 + 8 * _c + _k), R_VSRC(16 * _c + 2 * _k + 1), 2
    %assign _k _k + 1
    %endrep
    MSB 0x04
    %assign _k 0
    %rep 8
    VBCNT                (96 + 8 * _c + _k), (184 + 8 * _c + _k), (16 * _c + 2 * _k)
    %assign _k _k + 1
    %endrep
    MSB 0
    %assign _k 0
    %rep 8
    G1250_V_LSHL_ADD_U32 (184 + 8 * _c + _k), R_VSRC(96 + 8 * _c + _k), R_IMM(2), R_IMM(4)
    %assign _k _k + 1
    %endrep
    G1250_S_WAIT_ALU     0x0f9f
    %assign _k 0
    %rep 8
    R4_DS_STORE_B32      (184 + 8 * _c + _k), (26 + (_c & 1)), (IMG_OFF - 4)
    %assign _k _k + 1
    %endrep
    R4_S_MOV_B32         S_EXEC_LO, (90 + _c)
    G1250_GLOBAL_STORE_B128 10, (96 + 8 * _c), S_SLOT, (1024 * _c)
    G1250_GLOBAL_STORE_B128 10, (100 + 8 * _c), S_SLOT, (1024 * _c + 16)
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    G1250_GLOBAL_STORE_B128 11, 4, S_MAIL, (512 * _c), M_SCOPE_DEV ; mail empty again
    G1250_S_WAIT_ALU     0xff83
    %assign _c _c + 1
    %endrep
.placed:
    ; expert of every tile
    R4_V_LSHLREV_B32_E32 28, R_IMM(2), 86
    R4_V_LSHLREV_B32_E32 29, R_IMM(2), 87
    R4_V_ADD_NC_U32_E32  30, R_IMM(32), 0
    R4_S_ADD_CO_U32      71, S_M, S_BM1
    R4_S_LSHR_B32        71, 71, S_BSH              ; most tiles an expert can have
    R4_S_MOV_B32         70, R_IMM(0)
.te_loop:
    R4_V_CMP_LT_U32_E32  70, 82
    R4_S_MOV_B32         S_EXEC_LO, S_VCC_LO
    G1250_S_WAIT_ALU     0x0f9f
    R4_DS_STORE_B32      28, 0, LE_OFF
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_V_CMP_LT_U32_E32  70, 83
    R4_S_MOV_B32         S_EXEC_LO, S_VCC_LO
    G1250_S_WAIT_ALU     0x0f9f
    R4_DS_STORE_B32      29, 30, LE_OFF
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    G1250_S_WAIT_ALU     0xff83
    R4_V_ADD_NC_U32_E32  28, R_IMM(4), 28
    R4_V_ADD_NC_U32_E32  29, R_IMM(4), 29
    R4_S_ADD_CO_U32      70, 70, R_IMM(1)
    R4_S_CMP_LT_U32      70, 71
    R4_S_CBRANCH_SCC1    .te_loop

    ; LDS images to memory: 32 experts a load, 8 x 16 tile rows a load
    R4_S_SUB_CO_U32      73, S_BSH, R_IMM(4)
    R4_S_LSHL_B32        73, 61, 73                 ; 16-row pieces
    R4_V_LSHLREV_B32_E32 13, R_IMM(2), 0
    R4_V_MOV_B32_E32     14, 61
    R4_V_MOV_B32_E32     15, R_IMM(0)
    G1250_S_WAIT_ALU     0x0f9f
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_STORE_B32 15, 14, S_META, 0
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    %assign _j 0
    %rep 6
    R4_DS_LOAD_B32       (248 + _j), 13, (LE_OFF + 128 * _j)
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep IMG_LOADS
    %if _j
    R4_S_MOV_B32_LIT     70, (8 * _j)
    R4_S_CMP_LT_U32      70, 73
    R4_S_CBRANCH_SCC0    .img_loaded
    %endif
    R4_DS_LOAD_B128      (128 + 4 * _j), 11, (IMG_OFF + 512 * _j)
    %assign _j _j + 1
    %endrep
.img_loaded:
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         70, S_MAXT
    %assign _j 0
    %rep 6
    R4_S_CMP_EQ_U32      70, R_IMM(0)
    R4_S_CBRANCH_SCC1    .te_stored
    SBFM_LO              72, 70
    R4_S_SUB_CO_U32      71, 70, R_IMM(32)
    R4_S_CMP_GE_U32      70, R_IMM(32)
    G1250_S_CSELECT_B32  S_EXEC_LO, R_NEG(1), 72
    G1250_S_CSELECT_B32  70, 71, R_IMM(0)
    G1250_GLOBAL_STORE_B32 13, (248 + _j), S_TLE, (128 * _j)
    %assign _j _j + 1
    %endrep
.te_stored:
    R4_S_LSHL_B32        70, 73, R_IMM(2)           ; 16 B pieces
    %assign _j 0
    %rep IMG_LOADS
    R4_S_CMP_EQ_U32      70, R_IMM(0)
    R4_S_CBRANCH_SCC1    .img_stored
    SBFM_LO              72, 70
    R4_S_SUB_CO_U32      71, 70, R_IMM(32)
    R4_S_CMP_GE_U32      70, R_IMM(32)
    G1250_S_CSELECT_B32  S_EXEC_LO, R_NEG(1), 72
    G1250_S_CSELECT_B32  70, 71, R_IMM(0)
    G1250_GLOBAL_STORE_B128 11, (128 + 4 * _j), S_TTOK, (512 * _j)
    %assign _j _j + 1
    %endrep
.img_stored:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    LAMP_ERR_EXITS       10, S_RANK, S_G, 4, 5
_code_end:
PREF_UNITS equ ((_code_end - _code + 127) / 128)
    times 1024 dd 0xBF800000
