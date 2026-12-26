; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; M=8 MXFP4 routed projections for EP4 (whole experts) or TP4 (quarter width).
; C[8,N] = A[8,K] @ B[N,K]^T. E2M1 low nibble first, E8M0 per 32, FP32 output.
; Tile B by [N/16,K/128,2 loads,32 lanes,16 bytes], scales by [N/16,K/128,16,4].
; Args: per-expert 64-byte records {C, A, B, SA, SB, padding}.
; N/16 groups per expert. Split K across four waves with 2048 B LDS,
; except for TP4 down which uses a single wave with no LDS.
bits 64
%include "gfx1250_strict.inc"
%if K == 768
%define WAVES 1
%elif K == 6144 || K == 3072
%define WAVES 4
%else
    %error "Expected MiniMax expert projection width"
%endif
%define TILES (K/(128*WAVES))
; Distribute consecutive K blocks across waves on gate/up. For the
; shorter down projection each wave reads one contiguous K range.
%if K == 6144
%define WAVE_STEP 64
%define TILE_STEP (64*WAVES)
%else
%define WAVE_STEP (K/(2*WAVES))
%define TILE_STEP 64
%endif
%if N != 6144 && N != 1536
%error "Unexpected output width"
%endif
GFX1250_KERNEL_DESC 256, 64, (512*WAVES*(WAVES/4)), (16+18*TILES), 0, 0x80
times (256-64) db 0
    R4_S_MOV_B32 2, S_TTMP9
    ; floor(group / (N/16)) for up to 32 experts. 43691 = ceil(2^17 / 3).
    R4_S_MOV_B32_LIT 3, 43691
    R4_S_MUL_I32 3, 2, 3
%if N == 6144
    R4_S_LSHR_B32 3, 3, R_IMM(24)
%else
    R4_S_LSHR_B32 3, 3, R_IMM(22)
%endif
    R4_S_MOV_B32_LIT 4, N/16
    R4_S_MUL_I32 4, 3, 4
    R4_S_SUB_CO_U32 2, 2, 4
    R4_S_LSHL_B32 3, 3, R_IMM(6)
    R4_S_ADD_CO_U32 0, 0, 3
    R4_S_ADD_CO_CI_U32 1, 1, R_IMM(0)
    R4_S_LOAD_B256 4, 0, 0
    R4_S_LOAD_B64 12, 0, 32
    R4_S_MOV_B32_LIT 14, K/2
    R4_S_MOV_B32_LIT 15, K/32
    R4_S_MOV_B32_LIT 16, WAVE_STEP
    R4_S_MOV_B32_LIT 17, (WAVE_STEP/16)
    R4_S_MOV_B32_LIT 18, 0x03010200
    R4_S_LSHL_B32 19, 2, R_IMM(4)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0      ; wave
    R4_V_AND_B32_E32 2, R_IMM(15), 0          ; column within tile
    R4_V_AND_B32_E32 3, R_IMM(7), 0           ; A rows 8..15 mirror 0..7
    R4_V_AND_B32_E32 4, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(1), 4       ; lane half * 32
    R4_V_ADD_NC_U32_E32 2, 19, 2
    R4_V_MUL_LO_U32 5, R_VSRC(1), 16
    R4_V_MUL_LO_U32 6, R_VSRC(1), 17
    R4_V_ADD_NC_U32_E32 5, R_VSRC(4), 5
    R4_V_MUL_LO_U32 7, R_VSRC(3), 14
    R4_V_MUL_LO_U32 9, R_VSRC(3), 15
    R4_V_ADD_NC_U32_E32 7, R_VSRC(5), 7
    R4_V_ADD_NC_U32_E32 9, R_VSRC(6), 9
    ; Each K tile of the 16 output channels holds 1024 bytes plus 64 scales bytes.
    R4_S_MUL_I32 19, 19, 14
    R4_V_LSHLREV_B32_E32 8, R_IMM(8), 6
    R4_V_ADD_NC_U32_E32 8, 19, 8
    R4_V_LSHRREV_B32_E32 10, R_IMM(4), 8
    R4_V_AND_B32_E32 5, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 5, R_IMM(4), 5
    R4_V_ADD_NC_U32_E32 8, R_VSRC(5), 8
    R4_V_AND_B32_E32 6, R_IMM(15), 0
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_V_ADD_NC_U32_E32 10, R_VSRC(6), 10
    R4_S_WAIT_KMCNT 0
    %assign t 0
    %rep TILES
        %assign b 16+t*18
        R4_GLOBAL_LOAD_B128 b,    7, 6, TILE_STEP*t
        R4_GLOBAL_LOAD_B128 b+4,  7, 6, TILE_STEP*t+16
        R4_GLOBAL_LOAD_B128 b+8,  8, 8, 16*TILE_STEP*t
        R4_GLOBAL_LOAD_B128 b+12, 8, 8, 16*TILE_STEP*t+512
        R4_GLOBAL_LOAD_B32  b+16, 9, 10, (TILE_STEP/16)*t
        R4_GLOBAL_LOAD_B32  b+17, 10, 12, TILE_STEP*t
        %assign t t+1
    %endrep
%if WAVES > 1
    R4_V_LSHLREV_B32_E32 5, R_IMM(9), 1
    R4_V_AND_B32_E32 3, R_IMM(15), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 3
    R4_V_ADD_NC_U32_E32 5, R_VSRC(3), 5
%endif
    %assign j 0
    %rep 8
        R4_V_MOV_B32_E32 8+j, R_IMM(0)
        %assign j j+1
    %endrep
    %assign t 0
    %rep TILES
        %assign b 16+t*18
%if 6*(TILES-t-1) > 60
        R4_S_WAIT_LOADCNT 60
%else
        R4_S_WAIT_LOADCNT (6*(TILES-t-1))
%endif
        R4_V_PERM_B32 b+16, R_VSRC(b+16), R_VSRC(b+16), 18
        R4_V_PERM_B32 b+17, R_VSRC(b+17), R_VSRC(b+17), 18
        G1250_V_WMMA_SCALE_F32_16X16X128_FP4 8, b, b+8, 8, b+16, b+17
        %assign t t+1
    %endrep
    R4_S_NOP 7
    ; Only the lower half of each wave holds valid output rows.
    R4_V_CMP_EQ_U32_E32 R_IMM(0), 4
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
%if WAVES == 1
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 2
    R4_S_MOV_B32_LIT 22, N*4
    %assign j 0
    %rep 8
        R4_GLOBAL_STORE_B32 3, 8+j, 4, 0
        R4_V_ADD_NC_U32_E32 3, 22, 3
        %assign j j+1
    %endrep
%else
    %assign j 0
    %rep 8
        R4_DS_STORE_B32 5, 8+j, 64*j
        %assign j j+1
    %endrep
    R4_S_MOV_B32 S_EXEC_LO, 20
    R4_S_WAIT_DSCNT 0
    R4_S_BARRIER
    ; Threads 0..127 each own one of the 8x16 outputs.
    R4_S_MOV_B32_LIT 21, 128
    R4_V_CMP_GT_U32_E32 21, 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ .end
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 0
    %assign j 0
    %rep WAVES
        R4_DS_LOAD_B32 8+j, 5, 512*j
        %assign j j+1
    %endrep
    R4_S_MOV_B32_LIT 22, N
    R4_V_LSHRREV_B32_E32 3, R_IMM(4), 0
    R4_V_MUL_LO_U32 3, R_VSRC(3), 22
    R4_V_ADD_NC_U32_E32 3, R_VSRC(2), 3
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 3
    R4_S_WAIT_DSCNT 0
    %assign s WAVES/2
    %rep 2
        %assign j 0
        %rep s
            R4_V_ADD_F32_E32 8+j, R_VSRC(8+j), 8+j+s
            %assign j j+1
        %endrep
        %assign s s/2
    %endrep
    R4_GLOBAL_STORE_B32 3, 8, 4, 0
%endif
.end:
    R4_S_ENDPGM
