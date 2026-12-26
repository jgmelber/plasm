; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; k_cb_gemm_bf16_m64_n64_ab_rs.asm (from k_cb_gemm_bf16_m64_n64_ab.asm)
; BF16 CB o_proj: one Wave32 owns a 64 x 64 tile (triple-buffered AB main loop:
; three wave-private 18 KiB LDS stage pairs, TDM for A and B, original K/WMMA order),
; plus the flags = 2 epilogue of k_cb_gemm_bf16_m64_n64_tdm: RNE F32 -> BF16, 0x8000 -> 0
; (Lamport sentinel), stage the 64 x 64 BF16 tile in LDS, then coalesced B128 stores:
; B128_SYS into peer (n_base >> 10)'s RS inbox, or plain B128 into the local C_out when
; that peer is my_rank. N must be 8192, split_k = 1. flags = 0 keeps the AB F32 epilogue.
; Kernarg (128 B): +0x00 C_out, +0x08 A, +0x10 B, +0x18 M, +0x1C N, +0x20 K, +0x24 split_k,
;   +0x28 flags, +0x30..0x6F rs_inbox[8], +0x70 my_rank, +0x74 rs_slot_off.
; Launch ceil(M / 64) * (N / 64) workgroups of 32 threads, 55296 B LDS.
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

%define PANEL_BYTES (64 * 144)
%define LDS_BYTES   (6 * PANEL_BYTES)
%define ACC         80      ; v16:47 = A, v48:79 = B, v80:207 = 16 accumulators

; D0 contains the panel pointer, D1 describes 64 rows of 128 bytes,
; with 16 bytes of padding per LDS row. Patch the A height at the M tail.
%macro DESC 3 ; descriptor, shape, ptr
    R4_S_MOV_B32       %1, R_IMM(1)
    R4_S_MOV_B32       (%1+2), %3
    R4_S_AND_B32       (%1+3), (%3+1), 51
    R4_S_OR_B32        (%1+3), (%1+3), 52
    R4_S_MOV_B32_LIT   %2, 0x07100000
    R4_S_MOV_B32_LIT   (%2+1), (128 << 16)
    R4_S_MOV_B32_LIT   (%2+2), (64 << 16)
    R4_S_MOV_B32_LIT   (%2+3), (128 << 16)
    R4_S_MOV_B32_LIT   (%2+4), 64
    R4_S_MOV_B32       (%2+5), 19
    R4_S_MOV_B32       (%2+6), R_IMM(0)
    R4_S_MOV_B32       (%2+7), R_IMM(0)
%endmacro

; s56:s61 contain the three pairs of LDS addresses.
%macro PREFETCH 1
    R4_S_MOV_B32        33, (56 + 2 * %1)
    R4_S_MOV_B32        37, (57 + 2 * %1)
    G1250_TENSOR_LOAD_TO_LDS 32,40
    G1250_TENSOR_LOAD_TO_LDS 36,64
    R4_S_ADD_CO_U32      34, 34, 51
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      38, 38, 51
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)
%endmacro

; Each K=64 stage consists of two 16x16x32 WMMA rounds.
; Read all four A fragments first. Each B fragment is reused four times.
%macro DOT 1
    R4_V_ADD_NC_U32_E32 0, (56+2*%1), 4
    %assign half 0
    %rep 2
        %assign row 0
        %rep 8
            R4_DS_LOAD_B128 (16 + 8 * row), 0, (row * 2304 + half*64)
            R4_DS_LOAD_B128 (20 + 8 * row), 0, (row * 2304 + half*64 + 16)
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

GFX1250_KERNEL_DESC 256, 128, LDS_BYTES, 208, 0, 0x80
times (256 - 64) db 0
    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=C, s[6:7]=A, s[8:9]=B, s10=M, s11=N
    R4_S_LOAD_B128       12, 0, 32                  ; s12=K, s13=split_k, s14=flags, s15=_pad
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32         54, 14                     ; s54 = flags (kept for the epilogue)
    ; Compute split_k_shift = log2(split_k) into s26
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

    ; Consecutive M tiles reuse a weight panel.
    R4_S_ADD_CO_U32      14, 10, R_IMM(63)
    R4_S_LSHR_B32        14, 14, R_IMM(6)

    ; Decompose mn_wg (s16) -> (wg_n = s15, tile_m = s16)
    R4_S_MOV_B32         15, R_IMM(0)
.div_lp:
    R4_S_CMP_LT_U32      16, 14
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      16, 16, 14
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_LSHL_B32        17, 16, R_IMM(6)           ; s17 = m_base = tile_m * 64
    R4_S_LSHL_B32        18, 15, R_IMM(6)           ; n_base
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; lane row
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0             ; lane half

    ; Advance C_out to slice k_slice (only when k_slice > 0, always F32 for split_k > 1)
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

    ; Advance A to (m_base, k_start) and B to (n_base, k_start)
    R4_S_MUL_I32         20, 17, 19
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 24
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MUL_I32         20, 18, 19
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 24
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)


    R4_S_MOV_B32         56, R_IMM(0)
    R4_S_MOV_B32_LIT     57, PANEL_BYTES
    R4_S_MOV_B32_LIT     58, (2 * PANEL_BYTES)
    R4_S_MOV_B32_LIT     59, (3 * PANEL_BYTES)
    R4_S_MOV_B32_LIT     60, (4 * PANEL_BYTES)
    R4_S_MOV_B32_LIT     61, (5 * PANEL_BYTES)
    R4_S_MOV_B32_LIT     51, 0x01ffffff
    R4_S_MOV_B32_LIT     52, 0x80000000
    DESC 32, 40, 6
    DESC 36, 64, 8
    R4_S_SUB_CO_U32      22, 10, 17                 ; rows from m_base to M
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
    ; The two oldest panels are ready once only four TDM loads remain.
    R4_S_SUB_CO_U32 23, 23, R_IMM(2)
.loop:
    R4_S_CMP_GE_U32 23, R_IMM(3)
    R4_S_CBRANCH_SCC0 .tail
    PREFETCH 2
    G1250_S_WAIT_TENSORCNT 4
    DOT 0
    PREFETCH 0
    G1250_S_WAIT_TENSORCNT 4
    DOT 1
    PREFETCH 1
    G1250_S_WAIT_TENSORCNT 4
    DOT 2
    R4_S_SUB_CO_U32 23, 23, R_IMM(3)
    R4_S_BRANCH .loop
.tail:
    R4_S_CMP_EQ_U32 23, R_IMM(0)
    R4_S_CBRANCH_SCC1 .last2
    PREFETCH 2
    G1250_S_WAIT_TENSORCNT 4
    DOT 0
    R4_S_CMP_EQ_U32 23, R_IMM(1)
    R4_S_CBRANCH_SCC1 .last3
    PREFETCH 0
    G1250_S_WAIT_TENSORCNT 4
    DOT 1
    G1250_S_WAIT_TENSORCNT 2
    DOT 2
    G1250_S_WAIT_TENSORCNT 0
    DOT 0
    R4_S_BRANCH .done
.last3:
    G1250_S_WAIT_TENSORCNT 2
    DOT 1
    G1250_S_WAIT_TENSORCNT 0
    DOT 2
    R4_S_BRANCH .done
.last2:
    G1250_S_WAIT_TENSORCNT 2
    DOT 0
    G1250_S_WAIT_TENSORCNT 0
    DOT 1
.done:
    R4_S_CMP_EQ_U32 54, R_IMM(2)
    R4_S_CBRANCH_SCC1 .ep_rs
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2
    R4_V_ADD_NC_U32_E32 10, 17, 10
    R4_V_ADD_NC_U32_E32 11, 18, 1
    R4_V_MUL_LO_U32 13, R_VSRC(10), 11
    R4_V_ADD_NC_U32_E32 13, R_VSRC(13), 11
    R4_V_LSHLREV_B32_E32 13, R_IMM(2), 13
    R4_S_LSHL_B32 36, 11, R_IMM(2)
    R4_S_MUL_I32 37, 36, R_IMM(9)
    ; All four column fragments have the same row mask. Keep every
    ; lane active through the WMMA rounds, then predicate only the tail stores.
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
    ; All DS reads and TDM loads have completed (DOT ends at DSCNT 0, last TENSORCNT 0).
    ; One wave per WG, so LDS[0..8191] can be reused without a barrier.
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 2
    R4_V_OR_B32_E32      3, R_VSRC(3), 1            ; v3 = lane (0..31)
    R4_V_XOR_B32_E32     4, R_IMM(1), 3
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; v4 = (lane ^ 1) * 4
    R4_V_AND_B32_E32     5, R_IMM(1), 1             ; v5 = lane_row & 1
    R4_V_LSHLREV_B32_E32 6, R_IMM(1), 1             ; lane_row * 2 B
    R4_V_LSHLREV_B32_E32 7, R_IMM(10), 2            ; lane_half * 1024 (8 rows * 128 B)
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 7            ; v6 = LDS base for (row 0, col 0, i 0)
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
