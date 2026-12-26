; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; serve/kernels/k_cb_router_big_ergo.asm - router GEMM + top-8 + expert buckets, one dispatch, large steps
;
; k_cb_router_fused_ergo for up to 2,048 rows: replaces the router GEMM, the split-K reduction, k_ergo_router and
; k_cb_moe_bucket_{fast,m32,m64,m128}. Same outputs: ids, weights, tile_local_e, tile_tok_ids, tok_tile_slot, meta[0], in
; the same order.
;
; Launch: block 128 (4 waves; WAVES 1: block 32), one unit a wave. NT = 2 ceil(M / 128) tiles of 64 rows, NC = ceil(M / (32 TC)),
; grid = NT * 64 + NC + 3 units in whole workgroups.
;   A  units g < NT * 64: 64 rows x 64 experts x 512 inputs. A workgroup owns 128 rows x 128 experts x 512 inputs; its waves
;      share the X and W panels in LDS (tensor loads, one barrier a stage of 64 inputs).
;      Partial logits go to part[row][s][expert], s = inputs / 512.
;   B  unit g < M, after its part of A: adds the 16 partials of row g in a fixed order (all
;      ranks get the same bits), sigmoid, + bias, top-8, ids and weights, one mail entry.
;      Row g belongs to the 128 rows of unit g's workgroup, so B waits only for the 128 units launched with it.
;   C  units NT * 64 + 0 .. NC + 2 wait for the mail of all rows and count all of them; NC write the slots of
;      32 TC rows each, two the padding, one the tile list.
; Hand-over: a word of part or mail that has not been written yet is 0xFFFFFFFF; a reader polls until
; no word has that value. A partial logit cannot have it (a WMMA NaN is not all ones). The host fills
; two scratch buffers once and swaps them every dispatch: each unit cleans its share of the
; one used by the previous dispatch (M_prev rows, 0 = clean). Polls are bounded;
; the exit is that of lamp_err.inc (kernel id 15).
; Ties: the winner has the smallest (bitrev5(e & 31), e >> 5), as in k_ergo_router.
;
; Kernarg (144 B):
;   +0x00 x bf16[M, 8192]     +0x08 gate bf16[256, 8192]   +0x10 bias f32[256]
;   +0x18 scratch: partials 2,048 x 16 KiB, then mail 2,048 x 16 B (128 B aligned, 0xFF, no other user)
;   +0x20 0
;   +0x28 ids i32[M, 8]       +0x30 weights f32[M, 8]
;   +0x38 tile_local_e        +0x40 tile_tok_ids           +0x48 tok_tile_slot      +0x50 meta
;   +0x58 u32 M   +0x5C u32 max_tiles   +0x60 u32 rank   +0x64 f32 scale   +0x68 lamp_err
;   +0x70 logits f32[M, 256] or NULL    +0x78 u32 poll limit (0 = default)  +0x7C u32 NT
;   +0x80 scratch of the previous dispatch +0x88 u32 M_prev         +0x8C u32 log2 of the rows a tile (4 .. 7)
; ============================================================================
bits 64
%include "gfx1250_ext.inc"
%include "../../muse_spark/serving/kernels/lamp_err.inc"

%define MAXM        2048
%define MAIL_OFF    (MAXM * 16384)
%define TBL_STRIDE  528                     ; LDS: 65 entries {first slot, row mask} a chunk of 32 rows
%define LDS_BYTES   (STAGES * PANELS * 64 * 144)    ; panels: 64 rows of 64 inputs, 128 + 16 B
%define SPIN_LIMIT  0x00200000
%ifndef SLEEP_B
%define SLEEP_B     16
%endif
%ifndef WAVES
%define WAVES       4                       ; waves a workgroup. 4: 128 rows x 128 experts, the waves share the LDS panels
%endif
%ifndef STAGES
%define STAGES      (3 + (WAVES == 4))      ; LDS slots of the GEMM, 9 KiB a panel of 64 rows
%endif
%define PANELS      (2 + 2 * (WAVES == 4))
%ifndef TLOG
%define TLOG        1                       ; log2 of the chunks of 32 rows a table unit writes (1: 64 rows)
%endif
%define TC          (1 << TLOG)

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
%define S_U      37                          ; C: unit 0 .. NC - 1
%define S_NC     38
%define S_WV     66                          ; wave of the workgroup
%define S_LB     67                          ; A: LDS offset of the panel this wave loads; B, C: of its own area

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
%macro TESTBIT 2                            ; SCC = bit %2 of s%1 (s70 clobbered)
    R4_S_LSHR_B32        70, %1, R_IMM(%2)
    R4_S_AND_B32         70, 70, R_IMM(1)
%endmacro
%macro SETBIT 2
    R4_S_MOV_B32         70, R_IMM(1)
    R4_S_LSHL_B32        70, 70, R_IMM(%2)
    R4_S_OR_B32          %1, %1, 70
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
    R4_S_LOAD_B128       80, 0, 128                 ; s[80:81] = scratch_prev, s82 = M_prev, s83 = log2 of the rows a tile
%if WAVES == 4
    G1250_V_READLANE_B32 S_WV, R_VSRC(0), R_IMM(0)
    G1250_S_WAIT_ALU     0xff83                     ; v0 was the prefetch's address
    R4_V_AND_B32_E32     0, R_IMM(31), 0
    R4_S_LSHR_B32        S_WV, S_WV, R_IMM(5)
    R4_S_LSHL_B32        S_G, S_TTMP9, R_IMM(2)
    R4_S_OR_B32          S_G, S_G, S_WV             ; unit = wave
%else
    R4_S_MOV_B32         S_G, S_TTMP9
    R4_S_MOV_B32         S_WV, R_IMM(0)
%endif
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; i = lane & 15
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0             ; h = lane >> 4
    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 0            ; lane * 16
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1
    G1250_V_LSHL_ADD_U32 4, R_VSRC(3), R_IMM(3), R_VSRC(3) ; i * 144
    G1250_V_LSHL_ADD_U32 4, R_VSRC(2), R_IMM(5), R_VSRC(4) ; + h * 32: LDS offset of a fragment row
    R4_V_LSHLREV_B32_E32 9, R_IMM(17), 2
    G1250_V_LSHL_ADD_U32 9, R_VSRC(1), R_IMM(2), R_VSRC(9) ; 8 h rows of 16 KiB + i experts
    R4_S_WAIT_KMCNT      0
    G1250_S_MOV_B64      64, 30                     ; lamp_err
    R4_S_CMP_EQ_U32      S_SPIN, R_IMM(0)
    R4_S_MOV_B32_LIT     S_CNT, SPIN_LIMIT
    G1250_S_CSELECT_B32  S_CNT, S_CNT, S_SPIN
    R4_S_MOV_B32_LIT     41, MAIL_OFF
    ADDR64               S_MAIL, S_PART, 41
    R4_S_LSHL_B32        41, S_NT, R_IMM(6)
    R4_S_CMP_LT_U32      S_G, 41
    R4_S_CBRANCH_SCC0    .tables
%if WAVES == 4                              ; g = 128 T + 64 N + 4 s + wave; wave = row half + 2 * expert half
    R4_S_AND_B32         50, S_WV, R_IMM(1)
    R4_S_LSHR_B32        51, S_WV, R_IMM(1)
    R4_S_LSHR_B32        37, S_G, R_IMM(7)
    R4_S_LSHL_B32        37, 37, R_IMM(1)
    R4_S_OR_B32          37, 37, 50                 ; t = tile of 64 rows
    R4_S_LSHR_B32        38, S_G, R_IMM(5)
    R4_S_AND_B32         38, 38, R_IMM(2)
    R4_S_OR_B32          49, 38, 50                 ; tile of 64 experts whose panel waves 2 and 3 load
    R4_S_OR_B32          38, 38, 51                 ; n = tile of 64 experts
    R4_S_LSHR_B32        39, S_G, R_IMM(2)
    R4_S_AND_B32         39, 39, R_IMM(15)          ; s
%else
    R4_S_LSHR_B32        37, S_G, R_IMM(6)          ; t = row tile
    R4_S_LSHR_B32        38, S_G, R_IMM(4)
    R4_S_AND_B32         38, 38, R_IMM(3)           ; n
    R4_S_AND_B32         39, S_G, R_IMM(15)         ; s
%endif

; --- A: partial logits of 64 rows x 64 experts x 512 inputs --------------------
; Stage p = inputs 64 p .. + 63 of the 64 rows and the 64 experts, by tensor load into LDS slot p % STAGES (rows of 128 + 16 B).
; Fragment f = half a stage: v[16 + 64 (f % 3) ..] = 4 X tiles x 8, then 4 W tiles x 8. Accumulators v[384 ..].
%define PANEL_B     (64 * 144)
%define STAGE_B     (PANELS * PANEL_B)
%define FR(f)       (16 + 64 * ((f) % 3))
%define DX          40                      ; tensor descriptors: 4 + 8 SGPRs each
%define DW          88
    R4_S_LSHL_B32        53, 39, R_IMM(10)          ; s * 1024: input bytes, and the partial's offset in a row
    R4_S_LSHL_B32        54, 37, R_IMM(20)          ; t * 64 rows * 16 KiB
%if WAVES == 4
    R4_S_LSHL_B32        55, 49, R_IMM(20)          ; 64 experts * 16 KiB
%else
    R4_S_LSHL_B32        55, 38, R_IMM(20)          ; n * 64 experts * 16 KiB
%endif
    ADDR64               56, S_X, 53
    ADDR64               56, 56, 54
    ADDR64               58, S_W, 53
    ADDR64               58, 58, 55
    ADDR64               86, S_PART, 54             ; partial of row 0, expert 0 of the unit
    ADDR64               86, 86, 53
    R4_S_LSHL_B32        55, 38, R_IMM(8)
    ADDR64               86, 86, 55
    R4_S_LSHL_B32        54, 37, R_IMM(6)
    R4_S_SUB_CO_U32      54, S_M, 54                ; rows left from the tile's first
    G1250_S_CSELECT_B32  54, R_IMM(0), 54           ; none
    G1250_S_MIN_U32      55, 54, R_IMM(64)
    R4_S_MOV_B32_LIT     51 + 1, 0x01FFFFFF
    R4_S_MOV_B32_LIT     100, 0x80000000
%macro TDESC 3                              ; descriptor, pointer, rows
    R4_S_MOV_B32         (%1), R_IMM(1)
    R4_S_MOV_B32         (%1 + 2), (%2)
    R4_S_AND_B32         (%1 + 3), (%2 + 1), 52
    R4_S_OR_B32          (%1 + 3), (%1 + 3), 100
    R4_S_MOV_B32_LIT     (%1 + 4), 0x07100000
    R4_S_MOV_B32_LIT     (%1 + 5), (128 << 16)
    R4_S_LSHL_B32        (%1 + 6), %3, R_IMM(16)
    R4_S_MOV_B32_LIT     (%1 + 7), (128 << 16)
    R4_S_MOV_B32         (%1 + 8), %3
    R4_S_MOV_B32_LIT     (%1 + 9), 16384
    R4_S_MOV_B32         (%1 + 10), R_IMM(0)
    R4_S_MOV_B32         (%1 + 11), R_IMM(0)
%endmacro
%if WAVES == 4
    R4_S_CMP_LT_U32      S_WV, R_IMM(2)             ; waves 0, 1 load the X panels, 2, 3 the W panels
    G1250_S_CSELECT_B32  56, 56, 58
    G1250_S_CSELECT_B32  57, 57, 59
    G1250_S_CSELECT_B32  55, 55, R_IMM(64)
    R4_S_MOV_B32_LIT     101, PANEL_B
    R4_S_MUL_I32         S_LB, S_WV, 101
    R4_S_MUL_I32         50, 50, 101                ; own X panel
    R4_S_ADD_CO_U32      51, 51, R_IMM(2)
    R4_S_MUL_I32         51, 51, 101                ; own W panel
    R4_S_MOV_B32_LIT     101, STAGE_B
    R4_V_ADD_NC_U32_E32  5, 50, 4                   ; v[5 + slot], v[12 + slot]: LDS address of the X and W fragments
    R4_V_ADD_NC_U32_E32  12, 51, 4
    %assign _p 1
    %rep STAGES - 1
    R4_V_ADD_NC_U32_E32  (5 + _p), 101, (4 + _p)
    R4_V_ADD_NC_U32_E32  (12 + _p), 101, (11 + _p)
    %assign _p _p + 1
    %endrep
    TDESC DX, 56, 55
%else
    TDESC DX, 56, 55
    TDESC DW, 58, R_IMM(64)
%endif
    R4_S_MOV_B32_LIT     101, 128
%macro TLOAD 1                              ; stage %1
%if WAVES == 4
    R4_S_CMP_EQ_U32      55, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%none
    R4_S_MOV_B32_LIT     (DX + 1), (STAGE_B * ((%1) % STAGES))
    R4_S_ADD_CO_U32      (DX + 1), (DX + 1), S_LB
    G1250_TENSOR_LOAD_TO_LDS DX, (DX + 4)
    ADDR64               (DX + 2), (DX + 2), 101
%%none:
%else
    R4_S_MOV_B32_LIT     (DX + 1), (STAGE_B * ((%1) % STAGES))
    R4_S_MOV_B32_LIT     (DW + 1), (STAGE_B * ((%1) % STAGES) + STAGE_B / 2)
    G1250_TENSOR_LOAD_TO_LDS DX, (DX + 4)
    G1250_TENSOR_LOAD_TO_LDS DW, (DW + 4)
    ADDR64               (DX + 2), (DX + 2), 101
    ADDR64               (DW + 2), (DW + 2), 101
%endif
%endmacro
%macro FLOAD 1                              ; fragment %1 out of LDS
    %assign _r 0
%if WAVES == 4
    %rep 8
    R4_DS_LOAD_B128      (FR(%1) + 8 * _r), (5 + 7 * (_r >> 2) + (((%1) / 2) % STAGES)), ((_r & 3) * 2304 + ((%1) & 1) * 64)
    R4_DS_LOAD_B128      (FR(%1) + 8 * _r + 4), (5 + 7 * (_r >> 2) + (((%1) / 2) % STAGES)), ((_r & 3) * 2304 + ((%1) & 1) * 64 + 16)
    %assign _r _r + 1
    %endrep
%else
    %rep 8
    R4_DS_LOAD_B128      (FR(%1) + 8 * _r), 4, (STAGE_B * (((%1) / 2) % STAGES) + _r * 2304 + ((%1) & 1) * 64)
    R4_DS_LOAD_B128      (FR(%1) + 8 * _r + 4), 4, (STAGE_B * (((%1) / 2) % STAGES) + _r * 2304 + ((%1) & 1) * 64 + 16)
    %assign _r _r + 1
    %endrep
%endif
%endmacro
%macro FMUL 3                               ; fragment %1, W tiles %2 .. %3 - 1
    MSB 0x50
    %assign _w %2
    %rep (%3) - (%2)
    %assign _mu 0
    %rep 4
    %if (%1) == 0
    WMMA0 (128 + 32 * _mu + 8 * _w), (FR(%1) + 8 * _mu), (FR(%1) + 32 + 8 * _w)
    %else
    G1250_V_WMMA_F32_16X16X32_BF16 (128 + 32 * _mu + 8 * _w), (FR(%1) + 8 * _mu), (FR(%1) + 32 + 8 * _w), (128 + 32 * _mu + 8 * _w)
    %endif
    %assign _mu _mu + 1
    %endrep
    %assign _w _w + 1
    %endrep
    MSB 0
%endmacro
    %assign _p 0
    %rep STAGES
    TLOAD _p
    %assign _p _p + 1
    %endrep
    R4_S_CMP_LT_U32      S_G, S_M
    R4_S_CBRANCH_SCC0    .bias_done
    G1250_S_WAIT_ALU     0x0f9f
    G1250_GLOBAL_LOAD_B128 224, 11, S_BIAS, 0       ; bias of experts 4 lane + 0..3, 128 + 4 lane + 0..3
    G1250_GLOBAL_LOAD_B128 228, 11, S_BIAS, 512
.bias_done:
    G1250_S_WAIT_ALU     0x0f9f
%if WAVES == 4
    G1250_S_WAIT_TENSORCNT (STAGES - 1)
    R4_S_BARRIER                                    ; stage 0 is there
%else
    G1250_S_WAIT_TENSORCNT (2 * (STAGES - 1))
%endif
    FLOAD 0
    %assign _f 0
    %rep 16
    %if _f < 15
    R4_S_WAIT_DSCNT      0
    FMUL _f, 0, 1
%if WAVES == 4
    %if _f & 1                                      ; stage (f + 1) / 2 is there for all, stage f / 2 has been read by all
    %assign _last (_f >> 1) + STAGES - 1
    %if _last > 7
    %assign _last 7
    %endif
    G1250_S_WAIT_TENSORCNT (_last - ((_f + 1) >> 1))
    R4_S_BARRIER
    %if (_f >> 1) + STAGES < 8
    TLOAD ((_f >> 1) + STAGES)
    %endif
    %endif
%else
    %if (_f & 1) && ((_f >> 1) + STAGES < 8)
    TLOAD ((_f >> 1) + STAGES)                        ; stage f / 2 has been read
    %endif
    %if _f & 1                                      ; stage (f + 1) / 2: the loads of later stages may be in flight
    %assign _q (_f + 1) >> 1
    %assign _last (_f >> 1) + STAGES
    %if _last > 7
    %assign _last 7
    %endif
    G1250_S_WAIT_TENSORCNT (2 * (_last - _q))
    %endif
%endif
    FLOAD (_f + 1)
    FMUL _f, 1, 4
    %else
    R4_S_WAIT_DSCNT      0
    FMUL _f, 0, 4
    %endif
    %assign _f _f + 1
    %endrep

%macro CLEAN 0                              ; row g (and g + 64 NT ..) of the previous scratch, below M_prev
    %assign _j 0
    %rep 4
    R4_V_MOV_B32_E32     (216 + _j), R_NEG(1)
    %assign _j _j + 1
    %endrep
    R4_S_MOV_B32         83, S_G
    R4_S_LSHL_B32        84, S_NT, R_IMM(6)
    G1250_S_WAIT_ALU     0x0f9f
%%next:
    R4_S_CMP_LT_U32      83, 82
    R4_S_CBRANCH_SCC0    %%done
    R4_S_LSHL_B32        85, 83, R_IMM(14)
    ADDR64               52, 80, 85
    %assign _s 0
    %rep 32
    G1250_GLOBAL_STORE_B128 11, 216, 52, (512 * _s), M_SCOPE_DEV
    %assign _s _s + 1
    %endrep
    R4_S_ADD_CO_U32      83, 83, 84
    G1250_S_WAIT_XCNT    0                          ; s[52:53]
    R4_S_BRANCH          %%next
%%done:
%endmacro
    WMMA_WAIT
    R4_S_CMP_EQ_U32      54, R_IMM(0)
    R4_S_CBRANCH_SCC1    .a_done
    MSB 0x04                                        ; store data: bank 1
    R4_S_MOV_B32_LIT     55, 0x0000FFFF
    R4_S_MOV_B32_LIT     56, 0xFFFF0000
    %assign _r 0
    %rep 64
    %if (_r & 8) == 0                               ; rows r (lanes 0-15) and r + 8 (16-31), those below M
    R4_S_CMP_LT_U32      R_IMM(_r), 54
    G1250_S_CSELECT_B32  57, 55, R_IMM(0)
    R4_S_CMP_LT_U32      R_IMM(_r + 8), 54
    G1250_S_CSELECT_B32  58, 56, R_IMM(0)
    R4_S_OR_B32          S_EXEC_LO, 57, 58
    %assign _w 0
    %rep 4
    G1250_GLOBAL_STORE_B32 9, (128 + 32 * (_r >> 4) + 8 * _w + (_r & 7)), 86, (16384 * _r + 64 * _w), M_SCOPE_DEV
    %assign _w _w + 1
    %endrep
    %endif
    %assign _r _r + 1
    %endrep
    MSB 0
.a_done:
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_CMP_LT_U32      S_G, S_M
    R4_S_CBRANCH_SCC1    .row
.end:
    CLEAN
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

; --- B: one row: sum of the partials, top-8, mail ----------------------------
; v[256 + 8 s + j] = partial s of expert id(lane, j) = 4 lane + (j & 3) + 128 (j >> 2). Four groups of four partials {q, q + 4,
; q + 8, q + 12} are polled in turn, all in flight: a group is checked when its loads are back and loaded
; again at once, so a late partial costs one round trip. s76 = groups that are complete.
%macro GLOAD 1
    MSB 0x40
    %assign _s %1
    %rep 4
    G1250_GLOBAL_LOAD_B128 (8 * _s), 11, 48, (1024 * _s), M_SCOPE_DEV
    G1250_GLOBAL_LOAD_B128 (8 * _s + 4), 11, 48, (1024 * _s + 512), M_SCOPE_DEV
    %assign _s _s + 4
    %endrep
    MSB 0
%endmacro
.row:
    ; low words of the keys: v[232 + j] = (255 - tie order) << 8 | id
    R4_S_MOV_B32_LIT     54, 255
    R4_S_MOV_B32_LIT     53, -896                   ; id + 128: tie order + 4
    R4_S_LSHL_B32        S_LB, S_WV, R_IMM(10)      ; LDS: 1 KiB a wave (slot 0, which no wave reads any more)
    R4_V_ADD_NC_U32_E32  13, S_LB, 11
    G1250_S_WAIT_ALU     0xff83
    %assign _j 0
    %rep 4
    G1250_V_LSHL_ADD_U32 (16 + _j), R_VSRC(0), R_IMM(2), R_IMM(_j)
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 4
    G1250_V_BFREV_B32_E32 (20 + _j), R_VSRC(16 + _j)
    R4_V_LSHRREV_B32_E32 (24 + _j), R_IMM(5), (16 + _j)
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 4
    R4_V_LSHRREV_B32_E32 (20 + _j), R_IMM(27), (20 + _j)
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 4
    G1250_V_LSHL_ADD_U32 (20 + _j), R_VSRC(20 + _j), R_IMM(3), R_VSRC(24 + _j)
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 4
    R4_V_SUB_NC_U32_E32  (20 + _j), 54, (20 + _j)
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 4
    G1250_V_LSHL_OR_B32  (232 + _j), R_VSRC(20 + _j), R_IMM(8), R_VSRC(16 + _j)
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 4
    R4_V_ADD_NC_U32_E32  (236 + _j), 53, (232 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_MOV_B32         70, R_IMM(SLEEP_B)         ; early polls only slow the writers down: sleep (tuned)
    dd 0xBE805800 | 70                              ; s_sleep_var s70, units of 64 clocks
    R4_S_LSHL_B32        48, S_G, R_IMM(14)
    ADDR64               48, S_PART, 48
    R4_S_MOV_B32         76, R_IMM(0)
    %assign _g 0
    %rep 4
    GLOAD _g
    %assign _g _g + 1
    %endrep
.row_poll:
    %assign _g 0
    %rep 4
    R4_S_WAIT_LOADCNT    24                         ; the three other groups may be in flight
    MSB 0x05
    %assign _j 0
    %rep 4
    PKADD (16 + 8 * _g + 2 * _j), (8 * _g + 2 * _j), (8 * (_g + 8) + 2 * _j)
    PKADD (80 + 8 * _g + 2 * _j), (8 * (_g + 4) + 2 * _j), (8 * (_g + 12) + 2 * _j)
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
    VMAX3_U32 (24 + (_k & 3)), (8 * _g + 32 * (_k & 3) + 2 * (_k >> 2)), (8 * _g + 32 * (_k & 3) + 2 * (_k >> 2) + 1), (24 + (_k & 3))
    %assign _k _k + 1
    %endrep
    MSB 0
    VMAX3_U32 24, 24, 25, 26
    G1250_V_MAX_U32_E32  24, R_VSRC(24), 27
    R4_V_CMP_EQ_U32_E32  R_NEG(1), 24
    R4_S_CMP_EQ_U32      S_VCC_LO, R_IMM(0)
    R4_S_CBRANCH_SCC0    .again %+ _g
.in %+ _g:
    R4_S_OR_B32          76, 76, R_IMM(1 << _g)
    R4_S_CMP_EQ_U32      76, R_IMM(15)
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
    ; rest of the sum: the 4 groups, pairwise
    %assign _s 0
    %rep 2
    %assign _j 0
    %rep 4
    PKADD (32 + 8 * _s + 2 * _j), (144 + 8 * _s + 2 * _j), (160 + 8 * _s + 2 * _j)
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
    G1250_S_WAIT_ALU     0x0f9f
    G1250_GLOBAL_STORE_B128 11, 16, 70, 0
    G1250_GLOBAL_STORE_B128 11, 20, 70, 512
.no_logits:
    R4_S_MOV_B32_LIT     51, 0xBFB8AA3B             ; -log2(e)
    R4_S_MOV_B32_LIT     52, 0x80000000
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
    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(24 + _j), (224 + _j)
    %assign _j _j + 1
    %endrep
    G1250_S_WAIT_ALU     0x0f9f
    R4_DS_STORE_B128     13, 24, 0                  ; scores for the winners' lookup, by id
    R4_DS_STORE_B128     13, 28, 512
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
    R4_V_MOV_B32_E32     (40 + 2 * _j), R_VSRC(232 + _j)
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
    G1250_V_LSHL_ADD_U32 (88 + _j), R_VSRC(80 + _j), R_IMM(2), S_LB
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
; Unit u of NC + 3. chunk c = rows 32 c + lane; mail of chunk c: v[256 + 4c ..] = {mask_lo, mask_hi, codes 0-3, codes 4-7}.
; Own chunks: TC u .. TC u + TC - 1. v[112 + 2k], v[113 + 2k] = row masks of own chunk k by expert (lane, lane + 32),
; v[128 + 2k], v[129 + 2k] = its codes, v[64], v[65] = rows of the experts before own chunk 0.
%macro ROR 3                                ; vdst, source, bits (VGPR)
    G1250_ENC_VOP3       0x216, %1, R_VSRC(%2), R_VSRC(%2), R_VSRC(%3), 0, 0
%endmacro
%macro BFI 4                                ; vdst = mask ? a : b
    G1250_ENC_VOP3       0x212, %1, R_VSRC(%2), R_VSRC(%3), R_VSRC(%4), 0, 0
%endmacro
.tables:
    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 0            ; lane * 32
    R4_S_MOV_B32         S_BSH, 83
    SBFM_LO              S_BM1, 83
    R4_S_LSHL_B32        41, S_NT, R_IMM(6)
    R4_S_SUB_CO_U32      S_U, S_G, 41
    R4_S_MOV_B32_LIT     S_LB, (TC * TBL_STRIDE)
    R4_S_MUL_I32         S_LB, S_WV, S_LB
    R4_S_MOV_B32_LIT     42, (32 * TC - 1)
    R4_S_ADD_CO_U32      S_NC, S_M, 42
    R4_S_LSHR_B32        S_NC, S_NC, R_IMM(5 + TLOG)
    R4_S_ADD_CO_U32      98, S_NC, R_IMM(3)
    R4_S_CMP_LT_U32      S_U, 98                    ; the last workgroup may have waves without work
    R4_S_CBRANCH_SCC0    .c_end
    R4_S_LSHR_B32        98, S_U, R_IMM(3 - TLOG)   ; own group of 8 chunks
    R4_S_AND_B32         99, S_U, R_IMM(8 / TC - 1) ; own part of it
    R4_S_MOV_B32         46, 82                     ; M_prev
    R4_S_MOV_B32_LIT     41, MAIL_OFF
    ADDR64               44, 80, 41                 ; mail of the previous dispatch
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
    G1250_V_LSHL_ADD_U32 18, R_VSRC(0), R_IMM(9), R_VSRC(11) ; lane * TBL_STRIDE
    R4_V_ADD_NC_U32_E32  18, S_LB, 18
    R4_V_MOV_B32_E32     20, R_NEG(1)
    R4_V_MOV_B32_E32     21, R_IMM(0)
    R4_S_MOV_B32_LIT     58, 0x40404040
    ; rows without an entry (past M, chunks not in use) keep {0, 0, 64 x 8}
    MSB 0x40
    %assign _c 0
    %rep 64
    R4_V_MOV_B32_E32     (4 * _c), R_IMM(0)
    R4_V_MOV_B32_E32     (4 * _c + 1), R_IMM(0)
    R4_V_MOV_B32_E32     (4 * _c + 2), 58
    R4_V_MOV_B32_E32     (4 * _c + 3), 58
    %assign _c _c + 1
    %endrep
    MSB 0
    R4_S_MOV_B32_LIT     S_EXEC_LO, ((1 << TC) - 1)
    G1250_S_WAIT_ALU     0x0f9f
    G1250_DS_STORE_B64   18, 20, 512                ; entry 64 of every own chunk: slot -1
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_ADD_CO_U32      59, S_M, R_IMM(31)
    R4_S_LSHR_B32        59, 59, R_IMM(5)           ; chunks in use
    R4_S_SUB_CO_U32      61, 59, R_IMM(1)           ; the last one
    R4_S_AND_B32         70, S_M, R_IMM(31)
    SBFM_LO              62, S_M
    R4_S_CMP_EQ_U32      70, R_IMM(0)
    G1250_S_CSELECT_B32  62, R_NEG(1), 62           ; its lanes with a row
    ; s[90 + k] = lanes of own chunk k with a row
    R4_S_LSHL_B32        47, S_U, R_IMM(5 + TLOG)   ; own first row
    R4_S_SUB_CO_U32      70, S_M, 47
    %assign _c 0
    %rep TC
    SBFM_LO              (90 + _c), 70
    R4_S_SUB_CO_U32      71, 70, R_IMM(32)
    R4_S_CMP_GE_U32      70, R_IMM(32)
    G1250_S_CSELECT_B32  (90 + _c), R_NEG(1), (90 + _c)
    G1250_S_CSELECT_B32  70, 71, R_IMM(0)
    %assign _c _c + 1
    %endrep
    ; Groups of 8 chunks are counted as soon as all their mail is there, in any order: a pass checks the pending groups, loads
    ; the incomplete ones again and counts the others meanwhile. s100 = groups pending, s101 = groups to count now.
%macro MLOAD 1
    G1250_S_WAIT_ALU     0x0f9f                     ; the last check has read the registers the loads overwrite
    MSB 0x40
    %assign _c 8 * %1
    %rep 8
    %if _c
    R4_S_CMP_LT_U32      R_IMM(_c), 59
    R4_S_CBRANCH_SCC0    %%issued
    %endif
    R4_S_CMP_EQ_U32      R_IMM(_c), 61
    G1250_S_CSELECT_B32  S_EXEC_LO, 62, R_NEG(1)
    G1250_GLOBAL_LOAD_B128 (4 * _c), 11, S_MAIL, (512 * _c), M_SCOPE_DEV
    %assign _c _c + 1
    %endrep
%%issued:
    MSB 0
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
%endmacro
    R4_S_MOV_B32_LIT     55, 0x76543210
    R4_S_MOV_B32_LIT     56, 0xFEDCBA98
    G1250_S_WAIT_ALU     0xff83                     ; v18 was a store address
    R4_V_MOV_B32_E32     80, R_IMM(0)               ; rows an expert has
    R4_V_MOV_B32_E32     81, R_IMM(0)
    R4_V_MOV_B32_E32     64, R_IMM(0)               ; ... in the chunks before the own ones
    R4_V_MOV_B32_E32     65, R_IMM(0)
    R4_S_ADD_CO_U32      70, 59, R_IMM(7)
    R4_S_LSHR_B32        70, 70, R_IMM(3)
    SBFM_LO              100, 70
    %assign _g 0
    %rep 8
    %if _g
    R4_S_CMP_LT_U32      R_IMM(8 * _g), 59
    R4_S_CBRANCH_SCC0    .mail_poll
    %endif
    MLOAD _g
    %assign _g _g + 1
    %endrep
.mail_poll:
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         101, R_IMM(0)
    %assign _g 0
    %rep 8
    TESTBIT 100, _g
    R4_S_CBRANCH_SCC0    .checked %+ _g
    R4_V_MOV_B32_E32     22, R_IMM(0)
    R4_V_MOV_B32_E32     23, R_IMM(0)
    R4_V_MOV_B32_E32     24, R_IMM(0)
    R4_V_MOV_B32_E32     25, R_IMM(0)
    MSB 0x05
    %assign _c 8 * _g
    %rep 8
    VMAX3_U32            (22 + 2 * (_c & 1)), (4 * _c), (4 * _c + 1), (22 + 2 * (_c & 1))
    VMAX3_U32            (23 + 2 * (_c & 1)), (4 * _c + 2), (4 * _c + 3), (23 + 2 * (_c & 1))
    %assign _c _c + 1
    %endrep
    MSB 0
    VMAX3_U32            22, 22, 23, 24
    G1250_V_MAX_U32_E32  22, R_VSRC(22), 25
    R4_V_CMP_EQ_U32_E32  R_NEG(1), 22
    R4_S_CMP_EQ_U32      S_VCC_LO, R_IMM(0)
    R4_S_CBRANCH_SCC1    .complete %+ _g
    MLOAD _g
    R4_S_BRANCH          .checked %+ _g
.complete %+ _g:
    SETBIT 101, _g
.checked %+ _g:
    %assign _g _g + 1
    %endrep
    R4_S_CMP_EQ_U32      101, R_IMM(0)
    R4_S_CBRANCH_SCC0    .mail_in
    R4_S_SUB_CO_U32      S_CNT, S_CNT, R_IMM(1)
    R4_S_MOV_B32_LIT     69, 0x000003FF
    R4_S_AND_B32         68, S_CNT, 69
    R4_S_CBRANCH_SCC1    .mail_more
    R4_S_WAIT_LOADCNT    0                          ; both exits below: no loads in flight
.mail_more:
    LAMP_POLL_TAIL       S_CNT, .mail_poll

.mail_in:
    R4_S_XOR_B32         100, 100, 101
    ; row masks by expert: v[16 + 2k] (experts 0-31), v[17 + 2k] (32-63), lane = expert
    %assign _g 0
    %rep 8
    TESTBIT 101, _g
    R4_S_CBRANCH_SCC0    .not_now %+ _g
    MSB 0x01
    %assign _k 0
    %rep 8
    R4_V_MOV_B32_E32     (16 + 2 * _k), R_VSRC(32 * _g + 4 * _k)
    R4_V_MOV_B32_E32     (17 + 2 * _k), R_VSRC(32 * _g + 4 * _k + 1)
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep 8
    G1250_V_PERMLANEX16_B32 (32 + 2 * _k), R_VSRC(32 * _g + 4 * _k), 55, 56
    G1250_V_PERMLANEX16_B32 (33 + 2 * _k), R_VSRC(32 * _g + 4 * _k + 1), 55, 56
    %assign _k _k + 1
    %endrep
    MSB 0
    %assign _j 0
    %rep 5
    %if _j
    %assign _k 0
    %rep 16
    G1250_V_MOV_B32_DPP  (32 + _k), (16 + _k), DPP_ROW_XMASK(16 >> _j), DPP_ALL_ROWS_BANKS
    %assign _k _k + 1
    %endrep
    %endif
    %assign _k 0
    %rep 16
    ROR                  (32 + _k), (32 + _k), (240 + _j)
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep 16
    BFI                  (16 + _k), (245 + _j), (16 + _k), (32 + _k)
    %assign _k _k + 1
    %endrep
    %assign _j _j + 1
    %endrep
    R4_V_MOV_B32_E32     66, R_IMM(0)
    R4_V_MOV_B32_E32     67, R_IMM(0)
    %assign _k 0
    %rep 8
    VBCNT                66, (16 + 2 * _k), 66
    VBCNT                67, (17 + 2 * _k), 67
    %assign _k _k + 1
    %endrep
    R4_V_ADD_NC_U32_E32  80, R_VSRC(66), 80
    R4_V_ADD_NC_U32_E32  81, R_VSRC(67), 81
    R4_S_CMP_LT_U32      R_IMM(_g), 98
    R4_S_CBRANCH_SCC0    .not_before %+ _g
    R4_V_ADD_NC_U32_E32  64, R_VSRC(66), 64
    R4_V_ADD_NC_U32_E32  65, R_VSRC(67), 65
    R4_S_BRANCH          .not_now %+ _g
.not_before %+ _g:
    R4_S_CMP_EQ_U32      R_IMM(_g), 98
    R4_S_CBRANCH_SCC0    .not_now %+ _g
    %assign _h 0
    %rep 8 / TC
    %if _h                                          ; the rows of the parts before
    %assign _k (_h - 1) * TC
    %rep TC
    VBCNT                64, (16 + 2 * _k), 64
    VBCNT                65, (17 + 2 * _k), 65
    %assign _k _k + 1
    %endrep
    %endif
    %if _h < 8 / TC - 1
    R4_S_CMP_EQ_U32      R_IMM(_h), 99
    R4_S_CBRANCH_SCC0    .not_part %+ _g %+ _ %+ _h
    %endif
    %assign _k 0
    %rep 2 * TC
    R4_V_MOV_B32_E32     (112 + _k), R_VSRC(16 + 2 * TC * _h + _k)
    %assign _k _k + 1
    %endrep
    MSB 0x01
    %assign _k 0
    %rep TC
    R4_V_MOV_B32_E32     (128 + 2 * _k), R_VSRC(32 * _g + 4 * (TC * _h + _k) + 2)
    R4_V_MOV_B32_E32     (129 + 2 * _k), R_VSRC(32 * _g + 4 * (TC * _h + _k) + 3)
    %assign _k _k + 1
    %endrep
    MSB 0
    %if _h < 8 / TC - 1
    R4_S_BRANCH          .not_now %+ _g
.not_part %+ _g %+ _ %+ _h:
    %endif
    %assign _h _h + 1
    %endrep
.not_now %+ _g:
    %assign _g _g + 1
    %endrep
    R4_S_CMP_EQ_U32      100, R_IMM(0)
    R4_S_CBRANCH_SCC0    .mail_poll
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
    R4_V_ADD_NC_U32_E32  64, R_VSRC(64), 88         ; slot of the first row in own chunk 0
    R4_V_ADD_NC_U32_E32  65, R_VSRC(65), 89
    R4_S_CMP_LT_U32      S_U, S_NC
    R4_S_CBRANCH_SCC0    .shared
    G1250_V_LSHL_ADD_U32 3, R_VSRC(0), R_IMM(3), S_LB ; table offset of expert lane
    R4_S_MOV_B32_LIT     62, 0x7F8
    ; table entries {slot of the chunk's first row, row mask}, then the slots of every row
    %assign _c 0
    %rep TC
    R4_V_MOV_B32_E32     (152 + 4 * _c), R_VSRC(64)
    R4_V_MOV_B32_E32     (153 + 4 * _c), R_VSRC(112 + 2 * _c)
    R4_V_MOV_B32_E32     (154 + 4 * _c), R_VSRC(65)
    R4_V_MOV_B32_E32     (155 + 4 * _c), R_VSRC(113 + 2 * _c)
    VBCNT                64, (112 + 2 * _c), 64
    VBCNT                65, (113 + 2 * _c), 65
    %assign _k 0
    %rep 8
    %if (_k & 3) == 0
    R4_V_LSHLREV_B32_E32 (184 + 8 * _c + _k), R_IMM(3), (128 + 2 * _c + (_k >> 2))
    %else
    R4_V_LSHRREV_B32_E32 (184 + 8 * _c + _k), R_IMM(8 * (_k & 3) - 3), (128 + 2 * _c + (_k >> 2))
    %endif
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep 8
    R4_V_AND_B32_E32     (184 + 8 * _c + _k), 62, (184 + 8 * _c + _k)
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep 8
    R4_V_ADD_NC_U32_E32  (184 + 8 * _c + _k), S_LB, (184 + 8 * _c + _k)
    %assign _k _k + 1
    %endrep
    %assign _c _c + 1
    %endrep
    G1250_S_WAIT_ALU     0x0f9f
    %assign _c 0
    %rep TC
    G1250_DS_STORE_B64   3, (152 + 4 * _c), (TBL_STRIDE * _c)
    G1250_DS_STORE_B64   3, (154 + 4 * _c), (TBL_STRIDE * _c + 256)
    %assign _c _c + 1
    %endrep
    MSB 0x40
    %assign _c 0
    %rep TC
    %assign _k 0
    %rep 8
    R4_DS_LOAD_B64       (16 * _c + 2 * _k), (184 + 8 * _c + _k), (TBL_STRIDE * _c)
    %assign _k _k + 1
    %endrep
    %assign _c _c + 1
    %endrep
    MSB 0
    R4_V_ADD_NC_U32_E32  26, 47, 0                  ; row of own chunk 0; v[26 + c] of chunk c
    %assign _c 1
    %rep TC - 1
    R4_V_ADD_NC_U32_E32  (26 + _c), R_IMM(32), (25 + _c)
    %assign _c _c + 1
    %endrep
    R4_S_LSHL_B32        70, 47, R_IMM(5)
    ADDR64               48, S_SLOT, 70             ; tok_tile_slot of the own rows
    R4_S_WAIT_DSCNT      0
    %assign _c 0
    %rep TC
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
    R4_V_LSHLREV_B32_E32 (184 + 8 * _c + _k), R_IMM(2), (96 + 8 * _c + _k)
    %assign _k _k + 1
    %endrep
    %assign _c _c + 1
    %endrep
    G1250_S_WAIT_ALU     0x0f9f
    %assign _c 0
    %rep TC
    %if _c
    R4_S_CMP_EQ_U32      (90 + _c), R_IMM(0)
    R4_S_CBRANCH_SCC1    .placed
    %endif
    R4_S_MOV_B32         S_EXEC_LO, (90 + _c)
    G1250_GLOBAL_STORE_B128 10, (96 + 8 * _c), 48, (1024 * _c)
    G1250_GLOBAL_STORE_B128 10, (100 + 8 * _c), 48, (1024 * _c + 16)
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    %assign _k 0
    %rep 8
    R4_V_CMP_NE_U32_E32  R_NEG(1), (96 + 8 * _c + _k)
    R4_S_MOV_B32         S_EXEC_LO, S_VCC_LO
    G1250_GLOBAL_STORE_B32 (184 + 8 * _c + _k), (26 + _c), S_TTOK, 0
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    %assign _k _k + 1
    %endrep
    %assign _c _c + 1
    %endrep
.placed:
    R4_V_MOV_B32_E32     4, R_NEG(1)
    R4_V_MOV_B32_E32     5, R_NEG(1)
    R4_V_MOV_B32_E32     6, R_NEG(1)
    R4_V_MOV_B32_E32     7, R_NEG(1)
    R4_S_BRANCH          .clean_mail
    ; units NC .. NC + 2 have no rows: they pad the tiles of experts 0-31 and 32-63 and write the tile list
.shared:
    R4_V_MOV_B32_E32     4, R_NEG(1)
    R4_V_MOV_B32_E32     5, R_NEG(1)
    R4_V_MOV_B32_E32     6, R_NEG(1)
    R4_V_MOV_B32_E32     7, R_NEG(1)
%macro PAD 4                                ; %1 rows, %2 tiles, %3 first slot of expert lane; v[%4 .. %4 + 4] scratch
    R4_V_LSHLREV_B32_E32 (%4), S_BSH, %2        ; slots of the expert
    R4_V_ADD_NC_U32_E32  (%4 + 1), R_VSRC(%3), (%4)
    R4_V_SUB_NC_U32_E32  (%4), R_VSRC(%4), %1 ; empty ones, at its end
    R4_V_LSHLREV_B32_E32 (%4 + 1), R_IMM(2), (%4 + 1) ; end, bytes
    R4_V_AND_B32_E32     (%4 + 2), R_IMM(3), (%4)
    R4_V_LSHRREV_B32_E32 (%4 + 3), R_IMM(2), (%4)
    R4_V_LSHLREV_B32_E32 (%4 + 4), R_IMM(4), (%4 + 3)
    R4_V_SUB_NC_U32_E32  (%4 + 4), R_VSRC(%4 + 1), (%4 + 4)
    G1250_S_WAIT_ALU     0x0f9f
    %assign _p 1
    %rep 3
    R4_V_CMP_LE_U32_E32  R_IMM(_p), (%4 + 2)
    R4_S_MOV_B32         S_EXEC_LO, S_VCC_LO
    G1250_GLOBAL_STORE_B32 (%4 + 4), 4, S_TTOK, (-4 * _p)
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    %assign _p _p + 1
    %endrep
    %assign _p 1
    %rep 31
    R4_V_CMP_LE_U32_E32  R_IMM(_p), (%4 + 3)
    R4_S_CMP_EQ_U32      S_VCC_LO, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%done
    R4_S_MOV_B32         S_EXEC_LO, S_VCC_LO
    G1250_GLOBAL_STORE_B128 (%4 + 1), 4, S_TTOK, (-16 * _p)
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    %assign _p _p + 1
    %endrep
%%done:
%endmacro
    R4_S_SUB_CO_U32      70, S_U, S_NC
    R4_S_CMP_EQ_U32      70, R_IMM(2)
    R4_S_CBRANCH_SCC1    .list
    R4_S_CMP_EQ_U32      70, R_IMM(1)
    R4_S_CBRANCH_SCC1    .pad_hi
    G1250_S_WAIT_ALU     0xff83
    PAD 80, 82, 88, 66
    R4_S_BRANCH          .c_end
.pad_hi:
    G1250_S_WAIT_ALU     0xff83
    PAD 81, 83, 89, 71
    R4_S_BRANCH          .c_end
.list:
    ; meta[0]; expert of every tile; -1 behind the last tile
    R4_V_LSHLREV_B32_E32 76, R_IMM(2), 86
    R4_V_LSHLREV_B32_E32 77, R_IMM(2), 87
    R4_V_ADD_NC_U32_E32  78, R_IMM(32), 0
    R4_V_MOV_B32_E32     14, 61
    R4_V_MOV_B32_E32     15, R_IMM(0)
    R4_V_ADD_NC_U32_E32  79, 61, 0
    R4_V_LSHLREV_B32_E32 79, R_IMM(2), 79
    G1250_S_WAIT_ALU     0x0f9f
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_STORE_B32 15, 14, S_META, 0
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_MOV_B32         70, R_IMM(0)               ; tile of the expert
    R4_S_MOV_B32         50, S_TLE
    R4_S_MOV_B32         51, S_TLE + 1
.te_loop:
    %assign _p 0
    %rep 8
    R4_S_ADD_CO_U32      71, 70, R_IMM(_p)
    R4_V_CMP_LT_U32_E32  71, 82
    R4_S_MOV_B32         72, S_VCC_LO
    R4_S_MOV_B32         S_EXEC_LO, S_VCC_LO
    G1250_GLOBAL_STORE_B32 76, 0, 50, (4 * _p)
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_V_CMP_LT_U32_E32  71, 83
    R4_S_OR_B32          72, 72, S_VCC_LO
    R4_S_MOV_B32         S_EXEC_LO, S_VCC_LO
    G1250_GLOBAL_STORE_B32 77, 78, 50, (4 * _p)
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_CMP_EQ_U32      72, R_IMM(0)
    R4_S_CBRANCH_SCC1    .te_done
    %assign _p _p + 1
    %endrep
    R4_S_ADD_CO_U32      70, 70, R_IMM(8)
    G1250_S_WAIT_XCNT    0                          ; s[50:51] is the address of the stores above
    ADDR64               50, 50, R_IMM(32)
    R4_S_BRANCH          .te_loop
.te_done:
    R4_S_SUB_CO_U32      70, S_MAXT, 61             ; >= 0
    G1250_S_WAIT_XCNT    0
    R4_S_MOV_B32         50, S_TLE
    R4_S_MOV_B32         51, S_TLE + 1
.tail_loop:
    R4_S_CMP_EQ_U32      70, R_IMM(0)
    R4_S_CBRANCH_SCC1    .c_end
    SBFM_LO              72, 70
    R4_S_SUB_CO_U32      71, 70, R_IMM(32)
    R4_S_CMP_GE_U32      70, R_IMM(32)
    G1250_S_CSELECT_B32  S_EXEC_LO, R_NEG(1), 72
    G1250_S_CSELECT_B32  70, 71, R_IMM(0)
    G1250_GLOBAL_STORE_B32 79, 4, 50, 0
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    G1250_S_WAIT_XCNT    0
    R4_S_MOV_B32_LIT     71, 128
    ADDR64               50, 50, 71
    R4_S_BRANCH          .tail_loop

.clean_mail:                                ; the own rows (and + 32 TC NC ..) of the previous mail, below M_prev
    G1250_S_WAIT_ALU     0x0f9f
    R4_S_LSHL_B32        70, S_NC, R_IMM(5 + TLOG)
    R4_S_MOV_B32         71, 47
.cm_loop:
    R4_S_CMP_LT_U32      71, 46
    R4_S_CBRANCH_SCC0    .c_end
    R4_S_LSHL_B32        72, 71, R_IMM(4)
    G1250_S_WAIT_XCNT    0
    ADDR64               50, 44, 72
    R4_S_SUB_CO_U32      73, 46, 71                 ; rows left
    %assign _c 0
    %rep TC
    R4_S_CMP_EQ_U32      73, R_IMM(0)
    R4_S_CBRANCH_SCC1    .c_end
    SBFM_LO              74, 73
    R4_S_SUB_CO_U32      75, 73, R_IMM(32)
    R4_S_CMP_GE_U32      73, R_IMM(32)
    G1250_S_CSELECT_B32  S_EXEC_LO, R_NEG(1), 74
    G1250_S_CSELECT_B32  73, 75, R_IMM(0)
    G1250_GLOBAL_STORE_B128 11, 4, 50, (512 * _c), M_SCOPE_DEV
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    %assign _c _c + 1
    %endrep
    R4_S_ADD_CO_U32      71, 71, 70
    R4_S_BRANCH          .cm_loop
.c_end:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    LAMP_ERR_EXITS       15, S_RANK, S_G, 4, 5
_code_end:
%if ((_code_end - _code + 127) / 128) > 255
PREF_UNITS equ 255
%else
PREF_UNITS equ ((_code_end - _code + 127) / 128)
%endif
    times 1024 dd 0xBF800000
