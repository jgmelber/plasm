; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; k_cb_gemm_bf16_big_ab_rs.asm  o_proj: k_cb_gemm_bf16_big_ab main loop (128x128 tile, 4 Wave32s,
; each wave = one 64x64 sub-tile with the AB kernel's exact WMMA/K order) + Agent T's k_cb_gemm_bf16_m64_n64_ab_rs flags = 2
; epilogue, unchanged per wave: RNE F32 -> BF16, 0x8000 -> 0, LDS staging (wave-private 8 KiB slot), coalesced B128 stores
; (B128_SYS into peer (n_base >> 10)'s RS inbox, plain B128 into the local C_out for my_rank). Agent T's _ab_rs is untouched.
; Output bytes are identical to k_cb_gemm_bf16_m64_n64_ab_rs (same per-element math, same store addresses).
; Kernarg (128 B) as _ab_rs: +0x00 C_out, +0x08 A, +0x10 B, +0x18 M, +0x1C N, +0x20 K, +0x24 split_k, +0x28 flags,
;   +0x30..0x6F rs_inbox[8], +0x70 my_rank, +0x74 rs_slot_off. flags = 0 keeps the F32 epilogue (split-K partials).
; Launch ceil(M / 128) * (N / 128) * split_k workgroups of 128 threads, LDS_BYTES (110592) of LDS.
bits 64
%include "gfx1250_strict.inc"

%macro G1250_GLOBAL_STORE_B128 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (0x003C0000 | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%define BIG_WM 2
%define NPANEL      (BIG_WM + 2)
%define PANEL_BYTES (64 * 144)
%define STAGE_BYTES (NPANEL * PANEL_BYTES)
%define LDS_BYTES   (3 * STAGE_BYTES)
%define ACC         80      ; v16:47 = A, v48:79 = B, v80:207 = 16 accumulators
%if BIG_WM == 2
%define TILE_M_SHIFT 7
%elif BIG_WM == 4
%define TILE_M_SHIFT 8
%else
%error "BIG_WM must be 2 or 4"
%endif

; Descriptor in s32:35 (D0) / s40:47 (D1): 64 rows of 128 bytes, 16 B LDS row padding (same as the AB kernel).
%macro DESC 0
    R4_S_MOV_B32       32, R_IMM(1)
    R4_S_MOV_B32       34, 6
    R4_S_AND_B32       35, 7, 51
    R4_S_OR_B32        35, 35, 52
    R4_S_MOV_B32_LIT   40, 0x07100000
    R4_S_MOV_B32_LIT   41, (128 << 16)
    R4_S_MOV_B32_LIT   42, (64 << 16)
    R4_S_MOV_B32_LIT   43, (128 << 16)
    R4_S_MOV_B32_LIT   44, 64
    R4_S_MOV_B32       45, 19
    R4_S_MOV_B32       46, R_IMM(0)
    R4_S_MOV_B32       47, R_IMM(0)
%endmacro

; This wave's panel of stage %1 (s48+%1 = LDS destination); s53 = 1 if this wave loads.
%macro PREFETCH 1
    R4_S_CMP_EQ_U32     53, R_IMM(0)
    R4_S_CBRANCH_SCC1   %%skip
    R4_S_MOV_B32        33, (48 + %1)
    G1250_TENSOR_LOAD_TO_LDS 32,40
    R4_S_ADD_CO_U32      34, 34, 51
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
%%skip:
%endmacro

; Identical to the AB kernel's DOT except that the A and B panels have separate bases (v0 = A, v3 = B).
%macro DOT 1
    R4_V_ADD_NC_U32_E32 0, (56+2*%1), 4
    R4_V_ADD_NC_U32_E32 3, (57+2*%1), 4
    %assign half 0
    %rep 2
        %assign row 0
        %rep 4
            R4_DS_LOAD_B128 (16 + 8 * row), 0, (row * 2304 + half*64)
            R4_DS_LOAD_B128 (20 + 8 * row), 0, (row * 2304 + half*64 + 16)
            %assign row row+1
        %endrep
        %assign row 0
        %rep 4
            R4_DS_LOAD_B128 (48 + 8 * row), 3, (row * 2304 + half*64)
            R4_DS_LOAD_B128 (52 + 8 * row), 3, (row * 2304 + half*64 + 16)
            %assign row row+1
        %endrep
        %assign col 0
        %rep 4
            R4_S_WAIT_DSCNT (2 * (4 - col - 1))
            %assign row 0
            %rep 4
                %assign dest (ACC + 8 * (row * 4 + col))
                G1250_V_WMMA_F32_16X16X32_BF16 dest, (16+8*row), (48 + 8 * col), dest
                %assign row row+1
            %endrep
            %assign col col+1
        %endrep
        %assign half half+1
    %endrep
%endmacro

; One pipeline step: wait for this wave's load of the current stage (%2 = loads allowed to stay in flight),
; barrier, optionally prefetch stage buffer %3 (-1 = none), then DOT on buffer %1.
%macro STEP 3
    G1250_S_WAIT_TENSORCNT %2
    R4_S_BARRIER
    %if %3 >= 0
        PREFETCH %3
    %endif
    DOT %1
%endmacro

GFX1250_KERNEL_DESC 256, 128, LDS_BYTES, 208, 0, 0x80
times (256 - 64) db 0
    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=C, s[6:7]=A, s[8:9]=B, s10=M, s11=N
    R4_S_LOAD_B128       12, 0, 32                  ; s12=K, s13=split_k, s14=flags, s15=_pad
%ifndef BIG_RS_ORDER
%define BIG_RS_ORDER 2                 ; [P1] o_proj RS push order: 0 = M-fastest (incast), 1 = rotate, 2 = spread
%endif
%if BIG_RS_ORDER != 0
    R4_S_LOAD_B64        56, 0, 112                 ; [P1] s56 = my_rank (s56/s57 are free until the DOT bases)
%endif
    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 29, 3                    ; s29 = wave id
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32         54, 14                     ; s54 = flags (kept for the epilogue)
    R4_S_MOV_B32         26, R_IMM(0)
    R4_S_MOV_B32         27, 13
.sk_log_lp:
    R4_S_CMP_GE_U32      27, R_IMM(2)
    R4_S_CBRANCH_SCC0    .sk_log_done
    R4_S_LSHR_B32        27, 27, R_IMM(1)
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_BRANCH          .sk_log_lp
.sk_log_done:
    R4_S_SUB_CO_U32      27, 13, R_IMM(1)
    R4_S_AND_B32         28, 2, 27                  ; s28 = k_slice
    R4_S_LSHR_B32        16, 2, 26                  ; s16 = mn_wg

    ; m_tiles of the big tile; consecutive M tiles reuse a weight panel.
    R4_S_MOV_B32_LIT     14, ((64 * BIG_WM) - 1)
    R4_S_ADD_CO_U32      14, 10, 14
    R4_S_LSHR_B32        14, 14, R_IMM(TILE_M_SHIFT)
    R4_S_MOV_B32         15, R_IMM(0)
.div_lp:
    R4_S_CMP_LT_U32      16, 14
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      16, 16, 14
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:
%if BIG_RS_ORDER != 0
    ; RS push order for flags == 2 (o_proj, N = 8192 -> 64 big N-tiles, 8 per peer).
    ; Only the WG -> tile mapping changes; every tile's WMMA, K order, epilogue and pushed bytes are identical.
    ;   1 = rotate: GPU r starts at peer (r+1)'s 1024 columns (no incast, but each GPU feeds 1-2 links at a time)
    ;   2 = spread: consecutive N-tiles go to peers (n + r + 1) & 7, so the resident WGs push to all 7 peers at once
    R4_S_CMP_EQ_U32      54, R_IMM(2)
    R4_S_CBRANCH_SCC0    .no_rot
    R4_S_LSHR_B32        57, 11, R_IMM(7)           ; n_tiles = N / 128
    R4_S_CMP_EQ_U32      57, R_IMM(64)              ; o_proj only (N = 8192)
    R4_S_CBRANCH_SCC0    .no_rot
    R4_S_ADD_CO_U32      56, 56, R_IMM(1)           ; my_rank + 1
  %if BIG_RS_ORDER == 1
%ifdef MS_SPX_TP4
    R4_S_LSHL_B32        56, 56, R_IMM(4)
%else
    R4_S_LSHL_B32        56, 56, R_IMM(3)
%endif
    R4_S_ADD_CO_U32      15, 15, 56
    R4_S_AND_B32         15, 15, R_IMM(63)
  %else
    R4_S_ADD_CO_U32      57, 15, 56
%ifdef MS_SPX_TP4
    R4_S_AND_B32         57, 57, R_IMM(3)           ; peer = (n + r + 1) & 3
    R4_S_LSHL_B32        57, 57, R_IMM(4)
    R4_S_LSHR_B32        15, 15, R_IMM(2)           ; j = n >> 2 (0..15)
%else
    R4_S_AND_B32         57, 57, R_IMM(7)           ; peer = (n + r + 1) & 7
    R4_S_LSHL_B32        57, 57, R_IMM(3)
    R4_S_LSHR_B32        15, 15, R_IMM(3)           ; j = n >> 3
%endif
    R4_S_OR_B32          15, 15, 57                 ; n' = peer * tiles_per_peer + j (bijective on 0..63)
  %endif
.no_rot:
%endif
    R4_S_LSHL_B32        17, 16, R_IMM(TILE_M_SHIFT) ; s17 = big m_base
    R4_S_LSHL_B32        18, 15, R_IMM(7)           ; s18 = big n_base
    ; wm = w % BIG_WM -> s30, wn = w / BIG_WM -> s31
    R4_S_MOV_B32         30, R_IMM(BIG_WM - 1)
    R4_S_AND_B32         30, 29, 30
    R4_S_LSHR_B32        31, 29, R_IMM(BIG_WM / 2)  ; BIG_WM 2 -> >>1, 4 -> >>2

    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; lane row
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0
    R4_V_AND_B32_E32     2, R_IMM(1), 2             ; lane half

    ; Advance C_out to slice k_slice
    R4_S_MUL_I32         20, 10, 11
    R4_S_LSHL_B32        20, 20, R_IMM(2)
    R4_S_MUL_I32         20, 20, 28
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_LSHL_B32        19, 12, R_IMM(1)           ; s19 = K * 2 (row bytes)
    R4_S_LSHR_B32        23, 12, R_IMM(6)
    R4_S_LSHR_B32        23, 23, 26                 ; s23 = n_ktiles
    R4_S_MUL_I32         24, 28, 23
    R4_S_LSHL_B32        24, 24, R_IMM(7)           ; s24 = k_start_bytes

    ; Which panel does this wave load?  s53 = 1 if any, s6:7 = its global row pointer, s22 = rows.
    R4_S_MOV_B32         53, R_IMM(0)
    R4_S_MOV_B32         22, R_IMM(64)
    R4_S_CMP_LT_U32      29, R_IMM(BIG_WM)
    R4_S_CBRANCH_SCC0    .ld_b
    ; A panel: row r0 = m_base + 64*w; rows = clamp(M - r0, 1, 64); if r0 >= M point at row M-1.
    R4_S_MOV_B32         53, R_IMM(1)
    R4_S_LSHL_B32        20, 29, R_IMM(6)
    R4_S_ADD_CO_U32      20, 17, 20                 ; r0
    R4_S_CMP_LT_U32      20, 10
    R4_S_CBRANCH_SCC1    .a_in
    R4_S_SUB_CO_U32      20, 10, R_IMM(1)
    R4_S_MOV_B32         22, R_IMM(1)
    R4_S_BRANCH          .a_ptr
.a_in:
    R4_S_SUB_CO_U32      21, 10, 20
    R4_S_CMP_GE_U32      21, R_IMM(64)
    R4_S_CBRANCH_SCC1    .a_ptr
    R4_S_MOV_B32         22, 21
.a_ptr:
    R4_S_MUL_I32         20, 20, 19
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_BRANCH          .ld_k
.ld_b:
    R4_S_SUB_CO_U32      20, 29, R_IMM(BIG_WM)
    R4_S_CMP_LT_U32      20, R_IMM(2)
    R4_S_CBRANCH_SCC0    .ld_k
    R4_S_MOV_B32         53, R_IMM(1)
    R4_S_LSHL_B32        20, 20, R_IMM(6)
    R4_S_ADD_CO_U32      20, 18, 20                 ; n row
    R4_S_MUL_I32         20, 20, 19
    R4_S_ADD_CO_U32      6, 8, 20
    R4_S_ADD_CO_CI_U32   7, 9, R_IMM(0)
.ld_k:
    R4_S_ADD_CO_U32      6, 6, 24
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; LDS: load destination of stage p = p*STAGE + w*PANEL (s48..50);
    ; DOT bases: A = p*STAGE + wm*PANEL (s56/58/60), B = p*STAGE + (BIG_WM + wn)*PANEL (s57/59/61).
    R4_S_MOV_B32_LIT     20, PANEL_BYTES
    R4_S_MUL_I32         48, 29, 20
    R4_S_MUL_I32         56, 30, 20
    R4_S_ADD_CO_U32      21, 31, R_IMM(BIG_WM)
    R4_S_MUL_I32         57, 21, 20
    R4_S_MOV_B32_LIT     20, STAGE_BYTES
    R4_S_ADD_CO_U32      49, 48, 20
    R4_S_ADD_CO_U32      58, 56, 20
    R4_S_ADD_CO_U32      59, 57, 20
    R4_S_ADD_CO_U32      50, 49, 20
    R4_S_ADD_CO_U32      60, 58, 20
    R4_S_ADD_CO_U32      61, 59, 20

    R4_S_MOV_B32_LIT     51, 0x01ffffff
    R4_S_MOV_B32_LIT     52, 0x80000000
    DESC
    R4_S_CMP_GE_U32      22, R_IMM(64)
    R4_S_CBRANCH_SCC1    .full
    R4_S_LSHL_B32        42, 22, R_IMM(16)
    R4_S_MOV_B32         44, 22
.full:
    R4_S_MOV_B32_LIT 51, 128
    R4_S_MOV_B32_LIT 52, 144
    R4_V_LSHLREV_B32_E32 8, R_IMM(5), 2
    R4_V_MUL_LO_U32 4, R_VSRC(1), 52
    R4_V_ADD_NC_U32_E32 4, R_VSRC(4), 8
    PREFETCH 0
    %assign reg ACC
    %rep 128
        R4_V_MOV_B32_E32 reg, R_IMM(0)
        %assign reg reg+1
    %endrep
    PREFETCH 1
    ; s23 = stages remaining including the current one (>= 2).
.loop:
    R4_S_CMP_GE_U32 23, R_IMM(5)
    R4_S_CBRANCH_SCC0 .tail
    STEP 0, 1, 2
    STEP 1, 1, 0
    STEP 2, 1, 1
    R4_S_SUB_CO_U32 23, 23, R_IMM(3)
    R4_S_BRANCH .loop
.tail:
    R4_S_CMP_EQ_U32 23, R_IMM(2)
    R4_S_CBRANCH_SCC1 .last2
    R4_S_CMP_EQ_U32 23, R_IMM(3)
    R4_S_CBRANCH_SCC1 .last3
    ; 4 remaining
    STEP 0, 1, 2
    STEP 1, 1, 0
    STEP 2, 1, -1
    STEP 0, 0, -1
    R4_S_BRANCH .done
.last3:
    STEP 0, 1, 2
    STEP 1, 1, -1
    STEP 2, 0, -1
    R4_S_BRANCH .done
.last2:
    STEP 0, 1, -1
    STEP 1, 0, -1
.done:
    ; This wave's sub-tile origin.
    R4_S_LSHL_B32 20, 30, R_IMM(6)
    R4_S_ADD_CO_U32 17, 17, 20
    R4_S_LSHL_B32 20, 31, R_IMM(6)
    R4_S_ADD_CO_U32 18, 18, 20
    R4_S_CMP_EQ_U32 54, R_IMM(2)
    R4_S_CBRANCH_SCC1 .ep_rs
    ; Epilogue identical to the AB kernel.
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2
    R4_V_ADD_NC_U32_E32 10, 17, 10
    R4_V_ADD_NC_U32_E32 11, 18, 1
    R4_V_MUL_LO_U32 13, R_VSRC(10), 11
    R4_V_ADD_NC_U32_E32 13, R_VSRC(13), 11
    R4_V_LSHLREV_B32_E32 13, R_IMM(2), 13
    R4_S_LSHL_B32 36, 11, R_IMM(2)
    R4_S_MUL_I32 37, 36, R_IMM(9)
    %assign row 0
    %rep 4
        %assign i 0
        %rep 8
            R4_V_CMP_GT_U32_E32 10, 10
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            %assign col 0
            %rep 4
                %assign dest (ACC + 8*(row * 4 + col) + i)
                R4_GLOBAL_STORE_B32 13, dest, 4, (64*col)
                %assign col col+1
            %endrep
            R4_S_MOV_B32 S_EXEC_LO, 38
            %if i == 7
                R4_V_ADD_NC_U32_E32 10, R_IMM(9), 10
                R4_V_ADD_NC_U32_E32 13, 37, 13
            %else
                R4_V_ADD_NC_U32_E32 10, R_IMM(1), 10
                R4_V_ADD_NC_U32_E32 13, 36, 13
            %endif
            %assign i i+1
        %endrep
        %assign row row+1
    %endrep
    R4_S_WAIT_STORECNT 0
    R4_S_ENDPGM

.ep_rs:
    ; 4 waves share the LDS panels: wait until every wave has finished its last DOT, then each wave
    ; stages its 64 x 64 BF16 sub-tile in a private 8 KiB slot at wave_id * 8192 (s55).
    R4_S_BARRIER
    R4_S_LSHL_B32        55, 29, R_IMM(13)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 2
    R4_V_OR_B32_E32      3, R_VSRC(3), 1            ; v3 = lane (0..31)
    R4_V_XOR_B32_E32     4, R_IMM(1), 3
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; v4 = (lane ^ 1) * 4
    R4_V_AND_B32_E32     5, R_IMM(1), 1             ; v5 = lane_row & 1
    R4_V_LSHLREV_B32_E32 6, R_IMM(1), 1             ; lane_row * 2 B
    R4_V_LSHLREV_B32_E32 7, R_IMM(10), 2            ; lane_half * 1024 (8 rows * 128 B)
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 7            ; v6 = LDS base for (row 0, col 0, i 0)
    R4_V_ADD_NC_U32_E32  6, 55, 6                   ; + wave slot
    R4_S_MOV_B32_LIT     39, 0x00007FFF
    R4_S_MOV_B32_LIT     59, 0x00008000
    %assign _r 0
    %rep 4
        %assign _c 0
        %rep 4
            %assign _i 0
            %rep 8
                %assign _a (ACC + 8 * (_r * 4 + _c) + _i)
                R4_V_LSHRREV_B32_E32 14, R_IMM(16), _a
                R4_V_AND_B32_E32     14, R_IMM(1), 14
                R4_V_ADD_NC_U32_E32  (16 + _i), 39, _a
                R4_V_ADD_NC_U32_E32  (16 + _i), R_VSRC(14), (16 + _i)
                R4_V_LSHRREV_B32_E32 (16 + _i), R_IMM(16), (16 + _i)
                R4_V_CMP_NE_U32_E32  59, (16 + _i)
                R4_V_CNDMASK_B32_E32 (16 + _i), R_IMM(0), (16 + _i)
                %assign _i _i + 1
            %endrep
            %assign _i 0
            %rep 8
                R4_DS_BPERMUTE_B32   (24 + _i), 4, (16 + _i)
                %assign _i _i + 1
            %endrep
            R4_S_WAIT_DSCNT      0
            %assign _i 0
            %rep 8
                R4_V_LSHLREV_B32_E32 (24 + _i), R_IMM(16), (24 + _i)
                R4_V_OR_B32_E32      (16 + _i), R_VSRC(16 + _i), (24 + _i)
                %assign _i _i + 1
            %endrep
            R4_V_CMP_EQ_U32_E32  R_IMM(0), 5
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            %assign _i 0
            %rep 8
                R4_DS_STORE_B32      6, (16 + _i), (_r * 2048 + _c * 32 + _i * 128)
                %assign _i _i + 1
            %endrep
            R4_S_MOV_B32         S_EXEC_LO, 38
            %assign _c _c + 1
        %endrep
        %assign _r _r + 1
    %endrep
    R4_S_WAIT_DSCNT      0

    ; Read back 16 rows per lane: lane -> chunk = lane & 7, r0 = lane >> 3; rows r0 + 4 j.
    R4_V_AND_B32_E32     9, R_IMM(7), 3             ; v9 = chunk
    R4_V_LSHRREV_B32_E32 10, R_IMM(3), 3            ; v10 = r0 (0..3)
    R4_V_LSHLREV_B32_E32 11, R_IMM(7), 10
    R4_V_LSHLREV_B32_E32 12, R_IMM(4), 9            ; v12 = chunk * 16
    R4_V_ADD_NC_U32_E32  11, R_VSRC(11), 12         ; v11 = r0 * 128 + chunk * 16
    R4_V_ADD_NC_U32_E32  11, 55, 11                 ; + wave slot
    %assign _j 0
    %rep 16
        R4_DS_LOAD_B128  (16 + 4 * _j), 11, (_j * 512)
        %assign _j _j + 1
    %endrep
    R4_V_ADD_NC_U32_E32  13, 17, 10                 ; v13 = global_row0 = m_base + r0

    R4_S_LOAD_B64        56, 0, 112                 ; s56 = my_rank, s57 = rs_slot_off
    R4_S_WAIT_KMCNT      0
%ifdef MS_SPX_TP4
    R4_S_LSHR_B32        58, 18, R_IMM(11)          ; s58 = peer = n_base / 2048 (0..3)
%else
    R4_S_LSHR_B32        58, 18, R_IMM(10)          ; s58 = peer = n_base / 1024 (0..7)
%endif
    R4_S_CMP_EQ_U32      58, 56
    R4_S_CBRANCH_SCC1    .ep_rs_local

    R4_S_LSHL_B32        59, 58, R_IMM(3)
    R4_S_ADD_CO_U32      59, 59, R_IMM(48)
    R4_S_ADD_CO_U32      60, 0, 59
    R4_S_ADD_CO_CI_U32   61, 1, R_IMM(0)
    R4_S_LOAD_B64        4,  60, 0                  ; s[4:5] = rs_inbox[peer]
    R4_S_WAIT_KMCNT      0
%ifdef MS_SPX_TP4
    R4_S_MOV_B32_LIT     59, 2047
    R4_S_AND_B32         18, 18, 59
    R4_S_LSHL_B32        18, 18, R_IMM(1)           ; (n_base & 2047) * 2
    R4_S_LSHL_B32        59, 56, R_IMM(24)          ; my_rank * 16 MiB (CB_MAX_M=4096)
    R4_S_ADD_CO_U32      59, 59, 57
    R4_S_ADD_CO_U32      59, 59, 18
    R4_S_ADD_CO_U32      4,  4,  59
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_V_LSHLREV_B32_E32 14, R_IMM(12), 13          ; global_row0 * 4096
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 12         ; + chunk * 16
    R4_S_WAIT_DSCNT      0
    %assign _j 0
    %rep 16
        R4_V_ADD_NC_U32_E32  15, R_IMM(4 * _j), 13
        R4_V_CMP_GT_U32_E32  10, 15
        R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
        G1250_GLOBAL_STORE_B128_SYS 14, (16 + 4 * _j), 4, (_j * 16384)
        R4_S_MOV_B32         S_EXEC_LO, 38
        %assign _j _j + 1
    %endrep
%else
    R4_S_MOV_B32_LIT     59, 1023
    R4_S_AND_B32         18, 18, 59
    R4_S_LSHL_B32        18, 18, R_IMM(1)           ; (n_base & 1023) * 2
    R4_S_LSHL_B32        59, 56, R_IMM(22)          ; my_rank * 4 MiB (CB_MAX_M=2048)
    R4_S_ADD_CO_U32      59, 59, 57
    R4_S_ADD_CO_U32      59, 59, 18
    R4_S_ADD_CO_U32      4,  4,  59
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_V_LSHLREV_B32_E32 14, R_IMM(11), 13          ; global_row0 * 2048
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 12         ; + chunk * 16
    R4_S_WAIT_DSCNT      0
    %assign _j 0
    %rep 16
        R4_V_ADD_NC_U32_E32  15, R_IMM(4 * _j), 13
        R4_V_CMP_GT_U32_E32  10, 15
        R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
        G1250_GLOBAL_STORE_B128_SYS 14, (16 + 4 * _j), 4, (_j * 8192)
        R4_S_MOV_B32         S_EXEC_LO, 38
        %assign _j _j + 1
    %endrep
%endif
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.ep_rs_local:
    R4_S_LSHL_B32        18, 18, R_IMM(1)
    R4_S_ADD_CO_U32      4,  4,  18
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)          ; C_out + n_base * 2
    R4_V_LSHLREV_B32_E32 14, R_IMM(14), 13          ; global_row0 * 16384
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 12
    R4_S_WAIT_DSCNT      0
    %assign _j 0
    %rep 16
        R4_V_ADD_NC_U32_E32  15, R_IMM(4 * _j), 13
        R4_V_CMP_GT_U32_E32  10, 15
        R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
        G1250_GLOBAL_STORE_B128 14, (16 + 4 * _j), 4, (_j * 65536)
        R4_S_MOV_B32         S_EXEC_LO, 38
        %assign _j _j + 1
    %endrep
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
