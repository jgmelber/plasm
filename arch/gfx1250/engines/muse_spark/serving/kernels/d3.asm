; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; D3 TP4 BF16 projection for 1..8 rows. One N16 tile per workgroup.
; D3_MODE: pre+router=0, QKVG=1, O=2, post=3. FP32 output only.
; D3_WIDE: 0=K64 TDM strips (144 B LDS stride), 1=K128 wide TDM strips (272 B LDS stride).
; Same C,A,B,M,N,K,SK,flags fields as CK76 or CK73. C is a split plane
; array for O/post, or the full reduced matrix for pre/QKVG.
bits 64
%include "gfx1250_strict.inc"
%ifndef D3_WIDE
    %define D3_WIDE 0
%endif
%if D3_MODE == 0
    %define SPLITS 16
    %define INNER 8192
    %define REDUCE 1
%elif D3_MODE == 1
    %define SPLITS 8
    %define INNER 8192
    %define REDUCE 1
%elif D3_MODE == 2
    %define SPLITS 4
    %define INNER 2048
    %define REDUCE 0
%elif D3_MODE == 3
    %define SPLITS 8
    %define INNER 4096
    %define REDUCE 0
%else
    %error Unknown D3_MODE
%endif

%define KSTEPS (INNER / SPLITS / 64)
%if D3_WIDE == 0
    %define ROW_BYTES 128
    %define ROW_STRIDE 144
    %define TDM_DESC0 0x07100000
%elif D3_WIDE == 1
    %if (KSTEPS % 2) != 0 || KSTEPS < 6
        %error D3_WIDE requires even KSTEPS >= 6
    %endif
    %define TSTEPS (KSTEPS / 2)
    %define ROW_BYTES 256
    %define ROW_STRIDE 272
    %define TDM_DESC0 0x07500000
%else
    %error Unknown D3_WIDE
%endif
%define PANEL (16 * ROW_STRIDE)
%define RING (3 * PANEL)
%define SCRATCH (SPLITS * RING)
%define LDS_BYTES (SCRATCH + REDUCE * SPLITS * 512)
%define ACC 80
%define NREG 96

%macro D3_KERNEL_DESC 6
    dd (%3)                                 ; +0x00: group_segment_fixed_size (LDS)
    dd 0                                    ; +0x04: private_segment_fixed_size
    dd (%2)                                 ; +0x08: kernarg_size
    dd 0                                    ; +0x0C: reserved
    dq (%1)                                 ; +0x10: kernel_code_entry_byte_offset
    times 20 db 0                           ; +0x18..+0x2B: reserved
%if D3_WIDE
    dd ((((d3_end - d3_entry) + 127) / 128) << 4) ; +0x2C: compute_pgm_rsrc3 (inst_pref_size)
%else
    dd 0x00000010                           ; +0x2C: compute_pgm_rsrc3
%endif
    dd (0xE00F0000 | (((%4) - 1) / 16))     ; +0x30: compute_pgm_rsrc1 (gfx1250 gran=16!)
    dd (0x00000004 | (%6))                  ; +0x34: compute_pgm_rsrc2
    dw 0x0408                               ; +0x38: kernel_code_properties (kernarg+wave32)
    times 6 db 0                            ; +0x3A..+0x3F: reserved
%endmacro

%if D3_WIDE
; Load one K128 wide strip of weights (256 B/row) into this wave's LDS ring.
%macro ISSUE_TDM 1
    R4_S_MOV_B32 33, (56 + (%1 % 3))
    G1250_TENSOR_LOAD_TO_LDS 32,40
    R4_S_ADD_CO_U32 34, 34, 51
    R4_S_ADD_CO_CI_U32 35, 35, R_IMM(0)
%endmacro

; Load one K64 strip of activations directly into four 128-bit VGPR tuples.
%macro ISSUE_A 1
    %assign t 0
    %rep 4
        R4_GLOBAL_LOAD_B128 (16+16*(%1 % 3)+4*t), 4, 6, (128*%1+16*(t&1)+64*(t>>1))
        %assign t t+1
    %endrep
%endmacro

; Consume one K64 half (sub-offset 0 or 128) from a wide K128 LDS panel.
%macro STEP_HALF 4
    R4_DS_LOAD_B128 64, 5, (PANEL*(%1 % 3) + %2)
    R4_DS_LOAD_B128 68, 5, (PANEL*(%1 % 3) + %2 + 16)
    R4_DS_LOAD_B128 72, 5, (PANEL*(%1 % 3) + %2 + 64)
    R4_DS_LOAD_B128 76, 5, (PANEL*(%1 % 3) + %2 + 80)
    R4_S_WAIT_LOADCNT %4
    R4_S_WAIT_DSCNT 2
    G1250_V_WMMA_F32_16X16X32_BF16 ACC,(16+16*(%3 % 3)),64,ACC
    R4_S_WAIT_DSCNT 0
    G1250_V_WMMA_F32_16X16X32_BF16 ACC,(24+16*(%3 % 3)),72,ACC
%endmacro
%else
; Load one K64 strip of weights into this wave's LDS ring and the
; corresponding activations directly into four 128-bit VGPR tuples.
%macro ISSUE 1
    R4_S_MOV_B32 33, (56 + (%1 % 3))
    G1250_TENSOR_LOAD_TO_LDS 32,40
    R4_S_ADD_CO_U32 34, 34, 51
    R4_S_ADD_CO_CI_U32 35, 35, R_IMM(0)
    %assign t 0
    %rep 4
        R4_GLOBAL_LOAD_B128 (16+16*(%1 % 3)+4*t), 4, 6, (128*%1+16*(t&1)+64*(t>>1))
        %assign t t+1
    %endrep
%endmacro

; Per-lane bank layout follows the CK76 padded B panel. Both halves of K
; accumulate into v80..87 in increasing K order.
%macro STEP 2
    G1250_S_WAIT_TENSORCNT %2
    R4_DS_LOAD_B128 64, 5, (PANEL*(%1 % 3))
    R4_DS_LOAD_B128 68, 5, (PANEL*(%1 % 3)+16)
    R4_DS_LOAD_B128 72, 5, (PANEL*(%1 % 3)+64)
    R4_DS_LOAD_B128 76, 5, (PANEL*(%1 % 3)+80)
    R4_S_WAIT_LOADCNT (4*%2)
    R4_S_WAIT_DSCNT 2
    G1250_V_WMMA_F32_16X16X32_BF16 ACC,(16+16*(%1 % 3)),64,ACC
    R4_S_WAIT_DSCNT 0
    G1250_V_WMMA_F32_16X16X32_BF16 ACC,(24+16*(%1 % 3)),72,ACC
%endmacro
%endif

D3_KERNEL_DESC 256, (48+16*REDUCE), LDS_BYTES, NREG, 0, 0x80
times (256 - 64) db 0
d3_entry:
    R4_S_MOV_B32 2, S_TTMP9
    R4_S_LOAD_B256 4,0,0
    R4_S_LOAD_B128 12,0,32
    R4_V_LSHRREV_B32_E32 1,R_IMM(5),0
    R4_V_READFIRSTLANE_B32 3,1
    R4_V_AND_B32_E32 0,R_IMM(31),0
    R4_V_AND_B32_E32 2,R_IMM(15),0
    R4_V_AND_B32_E32 3,R_IMM(16),0
    R4_V_LSHLREV_B32_E32 3,R_IMM(1),3
    R4_S_WAIT_KMCNT 0
    R4_S_SUB_CO_U32 15,10,R_IMM(1)
    R4_S_CMP_GE_U32 15,R_IMM(8)
    R4_S_CBRANCH_SCC1 .bad
    R4_S_MOV_B32_LIT 19,INNER
    R4_S_CMP_EQ_U32 12,19
    R4_S_CBRANCH_SCC0 .bad
    R4_S_CMP_EQ_U32 13,R_IMM(SPLITS)
    R4_S_CBRANCH_SCC0 .bad
    R4_S_CMP_EQ_U32 14,R_IMM(0)
    R4_S_CBRANCH_SCC0 .bad
    R4_S_LSHR_B32 16,11,R_IMM(4)
    R4_S_CMP_LT_U32 2,16
    R4_S_CBRANCH_SCC1 .ok
.bad:
    R4_S_ENDPGM
.ok:
    R4_S_LSHL_B32 18,2,R_IMM(4)
    R4_S_LSHL_B32 19,12,R_IMM(1)
    R4_S_MOV_B32_LIT 20,(2 * INNER / SPLITS)
    R4_S_MUL_I32 24,3,20
    R4_S_MUL_I32 20,18,19
    R4_S_ADD_CO_U32 20,20,24
    R4_S_ADD_CO_U32 34,8,20
    R4_S_ADD_CO_CI_U32 35,9,R_IMM(0)
    R4_S_MOV_B32_LIT 51,0x01ffffff
    R4_S_MOV_B32_LIT 52,0x80000000
    R4_S_AND_B32 35,35,51
    R4_S_OR_B32 35,35,52
    R4_S_MOV_B32 32,R_IMM(1)
    R4_S_MOV_B32_LIT 40,TDM_DESC0
    R4_S_MOV_B32_LIT 41,(ROW_BYTES<<16)
    R4_S_MOV_B32_LIT 42,(16<<16)
    R4_S_MOV_B32_LIT 43,(ROW_BYTES<<16)
    R4_S_MOV_B32 44,R_IMM(16)
    R4_S_MOV_B32 45,19
    R4_S_MOV_B32 46,R_IMM(0)
    R4_S_MOV_B32 47,R_IMM(0)
    R4_S_MOV_B32_LIT 50,RING
    R4_S_MUL_I32 56,3,50
    R4_S_MOV_B32_LIT 50,PANEL
    R4_S_ADD_CO_U32 57,56,50
    R4_S_ADD_CO_U32 58,57,50
    R4_S_MOV_B32_LIT 51,ROW_BYTES
    R4_S_MOV_B32_LIT 52,ROW_STRIDE
    R4_V_AND_B32_E32 4,R_IMM(7),0
    R4_V_CMP_GT_U32_E32 10,4
    R4_V_CNDMASK_B32_E32 4,R_IMM(0),4
    R4_V_MUL_LO_U32 4,R_VSRC(4),19
    R4_V_ADD_NC_U32_E32 4,24,4
    R4_V_ADD_NC_U32_E32 4,R_VSRC(3),4
%if D3_WIDE
    ISSUE_TDM 0
    ISSUE_A 0
    R4_V_MUL_LO_U32 5,R_VSRC(2),52
    R4_V_ADD_NC_U32_E32 5,56,5
    R4_V_ADD_NC_U32_E32 5,R_VSRC(3),5
    ISSUE_TDM 1
    ISSUE_A 1
    %assign i 0
    %rep 8
        R4_V_MOV_B32_E32 (ACC+i),R_IMM(0)
        %assign i i+1
    %endrep
    ISSUE_TDM 2
    ISSUE_A 2
    ; Three K128 wide panels per wave. Each retired TDM supplies two K64
    ; WMMA halves (sub-offsets 0 and 128) while keeping 3 A-strips in flight.
    %assign w 0
    %rep TSTEPS
        %assign k0 (2 * w)
        %assign k1 (2 * w + 1)
        %if w < TSTEPS - 2
            %assign twait 2
        %elif w == TSTEPS - 2
            %assign twait 1
        %else
            %assign twait 0
        %endif
        %assign rem0 (KSTEPS - 1 - k0)
        %if rem0 > 2
            %assign rem0 2
        %endif
        %assign rem1 (KSTEPS - 1 - k1)
        %if rem1 > 2
            %assign rem1 2
        %endif
        G1250_S_WAIT_TENSORCNT twait
        STEP_HALF w, 0, k0, (4 * rem0)
        %if (k0 + 3) < KSTEPS
            ISSUE_A (k0 + 3)
        %endif
        STEP_HALF w, 128, k1, (4 * rem1)
        %if (w + 3) < TSTEPS
            ISSUE_TDM (w + 3)
        %endif
        %if (k1 + 3) < KSTEPS
            ISSUE_A (k1 + 3)
        %endif
        %assign w w+1
    %endrep
%else
    ISSUE 0
    R4_V_MUL_LO_U32 5,R_VSRC(2),52
    R4_V_ADD_NC_U32_E32 5,56,5
    R4_V_ADD_NC_U32_E32 5,R_VSRC(3),5
    ISSUE 1
    %assign i 0
    %rep 8
        R4_V_MOV_B32_E32 (ACC+i),R_IMM(0)
        %assign i i+1
    %endrep
    ISSUE 2
    ; Three panels per wave. Retire the oldest TDM before reading the
    ; panel and drain its LDS reads before reusing it for the next strip.
    %assign i 0
    %rep KSTEPS-3
        STEP i,2
        ISSUE (i+3)
        %assign i i+1
    %endrep
    STEP i,2
    STEP (i+1),1
    STEP (i+2),0
%endif
    %include "d3_out.inc"
    times 64 dd 0xbf9f0000
d3_end:
