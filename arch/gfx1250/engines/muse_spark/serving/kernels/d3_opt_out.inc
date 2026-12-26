; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Multi-WG Split-K epilogue for d3_opt.asm.
; Producer ABI: s2 tile, s3 global split, s27 local_split (when D3_KG>1),
; s4:5 output, s10 M (1..8), s11 N, s18 nbase, s60:61 sk_partials & s62:63 tile_done
; (when D3_KG>1 && REDUCE_EFF==1), v0 lane ID, v2 col mod 16.
; Lanes 0..15 own rows 0..7 in v80..87.

%define G1250_SCOPE_DEV 0x00080000

%macro G1250_GLOBAL_STORE_B32_DEV 4 ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B32_DEV 4 ; vdst, vaddr, saddr, offset
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 5 ; vdst, vaddr, vdata, saddr, offset
    dd (0xEE0D4000 | ((%4) & 0x7F))
    dd (0x00180000 | (((%3) & 0xFF) << 23) | ((%1) & 0xFF))
    dd ((((%5) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_INV_DEV 0
    dd 0xEE0AC07C
    dd 0x00080000
    dd 0x00000000
%endmacro

%macro G1250_GLOBAL_WB_DEV 0
    dd 0xEE0B007C
    dd 0x00080000
    dd 0x00000000
%endmacro

; Exact-order 0..(SPLITS-1) FP32 reduction burst for up to n_rows rows starting at s66
; with stride step_imm. Uses v8..v(8+n_rows-1) for row offsets and v16..v(16+n_rows*SPLITS-1)
; for split partials. Preserves v7 ((nbase+col)*4), s4:5, s10, s20, s21, s60:61.
%macro REDUCE_BURST 2 ; step_imm, n_rows
    R4_S_CMP_LT_U32 66, 10
    R4_S_CBRANCH_SCC0 %%done
    R4_S_MOV_B32 68, 66                       ; save start_row
    %assign _k 0
    %rep %2
        %if _k > 0
            R4_S_ADD_CO_U32 66, 66, R_IMM(%1)
            R4_S_CMP_LT_U32 66, 10
            R4_S_CBRANCH_SCC0 %%loads_done
        %endif
        R4_S_MUL_I32 67, 66, 20               ; row * row_bytes
        R4_V_ADD_NC_U32_E32 (8 + _k), 67, 7   ; row * row_bytes + (nbase + col) * 4
        R4_S_MOV_B32 64, 60
        R4_S_MOV_B32 65, 61
        %assign _s 0
        %rep SPLITS
            G1250_GLOBAL_LOAD_B32_DEV (16 + _k * SPLITS + _s), (8 + _k), 64, 0
            %if _s < SPLITS - 1
                R4_S_ADD_CO_U32 64, 64, 21
                R4_S_ADD_CO_CI_U32 65, 65, R_IMM(0)
            %endif
            %assign _s _s + 1
        %endrep
        %assign _k _k + 1
    %endrep
%%loads_done:
    R4_S_WAIT_LOADCNT 0
    R4_S_MOV_B32 66, 68                       ; restore start_row
    %assign _k 0
    %rep %2
        %if _k > 0
            R4_S_ADD_CO_U32 66, 66, R_IMM(%1)
            R4_S_CMP_LT_U32 66, 10
            R4_S_CBRANCH_SCC0 %%done
        %endif
        %assign _j 1
        %rep SPLITS - 1
            R4_V_ADD_F32_E32 (16 + _k * SPLITS), R_VSRC(16 + _k * SPLITS), (16 + _k * SPLITS + _j)
            %assign _j _j + 1
        %endrep
        R4_GLOBAL_STORE_B32 (8 + _k), (16 + _k * SPLITS), 4, 0
        %assign _k _k + 1
    %endrep
%%done:
%endmacro

%if D3_KG == 1
    ; Original single-WG epilogue (identical to comb_v8_cand d3_out.inc)
    R4_S_LSHL_B32 20,11,R_IMM(2)
    R4_V_ADD_NC_U32_E32 7,18,2
    R4_V_LSHLREV_B32_E32 7,R_IMM(2),7
    R4_V_LSHLREV_B32_E32 6,R_IMM(2),2
    R4_V_CMP_GT_U32_E32 R_IMM(16),0
    R4_S_AND_SAVEEXEC_B32 25,S_VCC_LO
%if REDUCE_EFF
    R4_S_MOV_B32_LIT 21,SCRATCH
    R4_S_LSHL_B32 22,3,R_IMM(9)
    R4_S_ADD_CO_U32 22,21,22
    R4_V_ADD_NC_U32_E32 8,22,6
    %assign j 0
    %rep 8
        R4_DS_STORE_B32 8,(ACC+j),(64*j)
        %assign j j+1
    %endrep
    R4_S_MOV_B32 S_EXEC_LO,25
    R4_S_WAIT_DSCNT 0
    R4_S_BARRIER
    R4_S_CMP_GE_U32 3,10
    R4_S_CBRANCH_SCC1 .exit
    R4_V_CMP_GT_U32_E32 R_IMM(16),0
    R4_S_AND_SAVEEXEC_B32 25,S_VCC_LO
    R4_S_LSHL_B32 22,3,R_IMM(6)
    R4_S_ADD_CO_U32 22,21,22
    R4_V_ADD_NC_U32_E32 8,22,6
    %assign j 0
    %rep SPLITS
        R4_DS_LOAD_B32 (16+j),8,(512*j)
        %assign j j+1
    %endrep
    R4_S_MUL_I32 23,3,20
    R4_V_ADD_NC_U32_E32 7,23,7
    R4_S_WAIT_DSCNT 0
    %assign j 1
    %rep SPLITS-1
        R4_V_ADD_F32_E32 16,R_VSRC(16),(16+j)
        %assign j j+1
    %endrep
    R4_GLOBAL_STORE_B32 7,16,4,0
%else
    R4_S_MUL_I32 21,3,10
    R4_S_MUL_I32 22,21,20
    R4_V_ADD_NC_U32_E32 7,22,7
    %assign j 0
    %rep 8
        R4_S_CMP_GE_U32 10,R_IMM(j+1)
        R4_S_CBRANCH_SCC0 .exit
        R4_GLOBAL_STORE_B32 7,(ACC+j),4,0
        R4_V_ADD_NC_U32_E32 7,20,7
        %assign j j+1
    %endrep
%endif

%elif REDUCE_EFF == 0
    ; Multi-WG Split-K direct split-plane store (d3_post kg=2/4/8, d3_pre_raw kg=4/8)
    R4_S_LSHL_B32 20,11,R_IMM(2)
    R4_V_ADD_NC_U32_E32 7,18,2
    R4_V_LSHLREV_B32_E32 7,R_IMM(2),7
    R4_V_CMP_GT_U32_E32 R_IMM(16),0
    R4_S_AND_SAVEEXEC_B32 25,S_VCC_LO
    R4_S_MUL_I32 21,3,10
    R4_S_MUL_I32 22,21,20
    R4_V_ADD_NC_U32_E32 7,22,7
    %assign j 0
    %rep 8
        R4_S_CMP_GE_U32 10,R_IMM(j+1)
        R4_S_CBRANCH_SCC0 .exit
        R4_GLOBAL_STORE_B32 7,(ACC+j),4,0
        %if j < 7
            R4_V_ADD_NC_U32_E32 7,20,7
        %endif
        %assign j j+1
    %endrep

%else
    ; Multi-WG Single-Pass Atomic Self-Reducing Split-K (exact sequential 0..SPLITS-1 order)
    R4_S_LSHL_B32 20, 11, R_IMM(2)            ; s20 = row_bytes = N * 4
    R4_S_MUL_I32 21, 10, 20                   ; s21 = plane_bytes = M * N * 4
    R4_V_ADD_NC_U32_E32 7, 18, 2              ; v7 = nbase + col
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7       ; v7 = (nbase + col) * 4

    ; 1. Store this wave's raw F32 partials into sk_partials[split, 0..M-1, nbase..+15] (SCOPE_DEV)
    R4_S_MUL_I32 22, 3, 21                    ; s22 = split * plane_bytes
    R4_S_ADD_CO_U32 64, 60, 22
    R4_S_ADD_CO_CI_U32 65, 61, R_IMM(0)       ; s[64:65] = &sk_partials[split]
    R4_V_MOV_B32_E32 8, R_VSRC(7)
    R4_V_CMP_GT_U32_E32 R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    %assign j 0
    %rep 8
        R4_S_CMP_GE_U32 10, R_IMM(j+1)
        R4_S_CBRANCH_SCC0 .st_done
        G1250_GLOBAL_STORE_B32_DEV 8, (ACC+j), 64, 0
        %if j < 7
            R4_V_ADD_NC_U32_E32 8, 20, 8
        %endif
        %assign j j+1
    %endrep
.st_done:
    R4_S_MOV_B32 S_EXEC_LO, 25
    R4_S_WAIT_STORECNT 0
    G1250_GLOBAL_WB_DEV                       ; release write-back per publishing wave before barrier/atomic
    R4_S_WAIT_STORECNT 0

    ; 2. Per-WG atomic ticket increment on tile_done[tile] + self-reset by last WG
%if WG_SPLITS > 1
    R4_S_BARRIER                              ; wait for all waves in WG to commit stores
    R4_S_CMP_EQ_U32 27, R_IMM(0)
    R4_S_CBRANCH_SCC0 .wait_bcast

    R4_S_LSHL_B32 22, 2, R_IMM(2)             ; s22 = tile * 4
    R4_V_MOV_B32_E32 9, 22
    R4_V_MOV_B32_E32 10, R_IMM(1)
    R4_V_MOV_B32_E32 11, R_IMM(0)             ; LDS[0] addr & reset value 0
    R4_S_MOV_B32 25, S_EXEC_LO
    R4_S_MOV_B32 S_EXEC_LO, R_IMM(1)          ; Lane 0 only
    G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 12, 9, 10, 62, 0
    R4_S_WAIT_LOADCNT 0
    R4_DS_STORE_B32 11, 12, 0                 ; broadcast old count to WG via dead LDS[0]
    R4_S_WAIT_DSCNT 0
    R4_S_MOV_B32 S_EXEC_LO, 25
    R4_V_READFIRSTLANE_B32 28, 12
    R4_S_CMP_EQ_U32 28, R_IMM(D3_KG - 1)
    R4_S_CBRANCH_SCC0 .wait_bcast

    R4_S_MOV_B32 25, S_EXEC_LO
    R4_S_MOV_B32 S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_STORE_B32_DEV 9, 11, 62, 0   ; race-free self-reset tile_done[tile] = 0
    R4_S_WAIT_STORECNT 0
    R4_S_MOV_B32 S_EXEC_LO, 25

.wait_bcast:
    R4_S_BARRIER
    R4_V_MOV_B32_E32 11, R_IMM(0)
    R4_DS_LOAD_B32 12, 11, 0
    R4_S_WAIT_DSCNT 0
    R4_V_READFIRSTLANE_B32 28, 12
    R4_S_CMP_EQ_U32 28, R_IMM(D3_KG - 1)
    R4_S_CBRANCH_SCC0 .exit
%else
    ; Single wave/WG: zero barriers, zero LDS broadcast!
    R4_S_LSHL_B32 22, 2, R_IMM(2)             ; s22 = tile * 4
    R4_V_MOV_B32_E32 9, 22
    R4_V_MOV_B32_E32 10, R_IMM(1)
    R4_S_MOV_B32 25, S_EXEC_LO
    R4_S_MOV_B32 S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 12, 9, 10, 62, 0
    R4_S_WAIT_LOADCNT 0
    R4_S_MOV_B32 S_EXEC_LO, 25
    R4_V_READFIRSTLANE_B32 28, 12
    R4_S_CMP_EQ_U32 28, R_IMM(D3_KG - 1)
    R4_S_CBRANCH_SCC0 .exit

    R4_V_MOV_B32_E32 11, R_IMM(0)
    R4_S_MOV_B32 25, S_EXEC_LO
    R4_S_MOV_B32 S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_STORE_B32_DEV 9, 11, 62, 0
    R4_S_WAIT_STORECNT 0
    R4_S_MOV_B32 S_EXEC_LO, 25
%endif

    ; 3. Acquire device-scope visibility for peer WGs' partials in L2
    G1250_GLOBAL_INV_DEV
    R4_S_WAIT_LOADCNT 0

    ; 4. Exact-order sequential 0..(SPLITS-1) burst reduction & store to C_out
    R4_V_CMP_GT_U32_E32 R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO

%if WG_SPLITS == 4
    ; 4 waves/WG: each wave handles rows s27 and s27+4 in 1 burst (<= 32 loads)
    R4_S_MOV_B32 66, 27
    REDUCE_BURST 4, 2
%elif WG_SPLITS == 2
    ; 2 waves/WG: each wave handles rows s27, s27+2, s27+4, s27+6 in 1 burst (<= 64 loads)
    R4_S_MOV_B32 66, 27
    REDUCE_BURST 2, 4
%elif WG_SPLITS == 1 && SPLITS == 16
    ; 1 wave/WG, 16 splits: 2 bursts of 4 rows (rows 0..3, then rows 4..7 if M > 4)
    R4_S_MOV_B32 66, R_IMM(0)
    REDUCE_BURST 1, 4
    R4_S_WAIT_STORECNT 0
    R4_S_MOV_B32 66, R_IMM(4)
    REDUCE_BURST 1, 4
%elif WG_SPLITS == 1 && SPLITS == 8
    ; 1 wave/WG, 8 splits: all 8 rows (0..7) in 1 single burst (<= 64 loads)
    R4_S_MOV_B32 66, R_IMM(0)
    REDUCE_BURST 1, 8
%else
    %error Unsupported (WG_SPLITS, SPLITS) atomic reduction schedule
%endif
    R4_S_WAIT_STORECNT 0
%endif

.exit:
    R4_S_ENDPGM
