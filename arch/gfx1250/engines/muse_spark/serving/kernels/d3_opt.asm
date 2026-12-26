; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Multi-WG Split-K D3 TP4 BF16 projection for 1..8 rows. One N16 tile per K-group.
; D3_MODE: pre+router=0, QKVG=1, O=2, post=3. FP32 output only.
; D3_KG:   workgroups per N16 tile (power of 2: 1, 2, 4, 8, 16; <= SPLITS).
;          D3_KG=1 reproduces comb_v8_cand d3.asm byte-for-byte (with pref_full RSRC3).
;          D3_KG>1 + REDUCE_EFF=0: writes exact same split planes directly to C.
;          D3_KG>1 + REDUCE_EFF=1: single-pass self-reducing atomic Split-K using
;            kernarg +0x30 (sk_partials) and +0x38 (tile_done), preserving EXACT
;            sequential 0..SPLITS-1 FP32 accumulation order (bit-identical to D3_KG=1).
; D3_RAW:  optional (0=default, 1=force REDUCE_EFF=0 to write raw split planes to C).
bits 64
%include "gfx1250_strict.inc"

%ifndef D3_KG
    %define D3_KG 1
%endif
%ifndef D3_RAW
    %define D3_RAW 0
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

%if D3_RAW != 0
    %define REDUCE_EFF 0
%else
    %define REDUCE_EFF REDUCE
%endif

%if D3_KG == 1
    %define LOG2_KG 0
%elif D3_KG == 2
    %define LOG2_KG 1
%elif D3_KG == 4
    %define LOG2_KG 2
%elif D3_KG == 8
    %define LOG2_KG 3
%elif D3_KG == 16
    %define LOG2_KG 4
%else
    %error Unsupported D3_KG (must be 1, 2, 4, 8, or 16)
%endif

%if (SPLITS % D3_KG) != 0
    %error D3_KG must divide SPLITS
%endif

%define WG_SPLITS (SPLITS / D3_KG)

%if WG_SPLITS == 1
    %define LOG2_WGS 0
%elif WG_SPLITS == 2
    %define LOG2_WGS 1
%elif WG_SPLITS == 4
    %define LOG2_WGS 2
%elif WG_SPLITS == 8
    %define LOG2_WGS 3
%elif WG_SPLITS == 16
    %define LOG2_WGS 4
%else
    %error Unsupported WG_SPLITS
%endif

%define KSTEPS (INNER / SPLITS / 64)
%define PANEL (16 * 144)
%define RING (3 * PANEL)
%define SCRATCH (WG_SPLITS * RING)
%if D3_KG == 1
    %define LDS_BYTES (SCRATCH + REDUCE_EFF * SPLITS * 512)
%else
    ; Multi-WG atomic mode reuses dead SCRATCH[0] for 4B old-count broadcast.
    %define LDS_BYTES SCRATCH
%endif
%define ACC 80
%define NREG 96

%macro D3_KERNEL_DESC 6
    dd (%3)                                   ; +0x00: group_segment_fixed_size (LDS)
    dd 0                                      ; +0x04: private_segment_fixed_size
    dd (%2)                                   ; +0x08: kernarg_size
    dd 0                                      ; +0x0C: reserved
    dq (%1)                                   ; +0x10: kernel_code_entry_byte_offset
    times 20 db 0                             ; +0x18..+0x2B: reserved
    dd ((((.end - .entry) + 127) / 128) << 4) ; +0x2C: compute_pgm_rsrc3 (pref_full!)
    dd (0xE00F0000 | (((%4) - 1) / 16))       ; +0x30: compute_pgm_rsrc1 (gfx1250 gran=16!)
    dd (0x00000004 | (%6))                    ; +0x34: compute_pgm_rsrc2
    dw 0x0408                                 ; +0x38: kernel_code_properties (kernarg+wave32)
    times 6 db 0                              ; +0x3A..+0x3F: reserved
%endmacro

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

D3_KERNEL_DESC 256, (48+16*REDUCE_EFF), LDS_BYTES, NREG, 0, 0x80
times (256 - 64) db 0
.entry:
    R4_S_MOV_B32 2, S_TTMP9
    R4_S_LOAD_B256 4,0,0
    R4_S_LOAD_B128 12,0,32
%if D3_KG > 1 && REDUCE_EFF == 1
    R4_S_LOAD_B128 60,0,48                    ; s[60:61]=sk_partials, s[62:63]=tile_done
%endif
%if D3_KG == 1
    R4_V_LSHRREV_B32_E32 1,R_IMM(5),0
    R4_V_READFIRSTLANE_B32 3,1
%else
  %if WG_SPLITS > 1
    R4_V_LSHRREV_B32_E32 1,R_IMM(5),0         ; v1 = local_split (0..WG_SPLITS-1)
    R4_V_READFIRSTLANE_B32 27,1               ; s27 = local_split
  %else
    R4_S_MOV_B32 27,R_IMM(0)                  ; s27 = 0 (single wave/WG)
  %endif
    R4_S_AND_B32 26,2,R_IMM(D3_KG - 1)        ; s26 = kg (0..D3_KG-1)
    R4_S_LSHR_B32 2,2,R_IMM(LOG2_KG)          ; s2 = tile (0..N_TILES-1)
  %if WG_SPLITS > 1
    R4_S_LSHL_B32 3,26,R_IMM(LOG2_WGS)        ; s3 = kg * WG_SPLITS
    R4_S_ADD_CO_U32 3,3,27                    ; s3 = global split (0..SPLITS-1)
  %else
    R4_S_MOV_B32 3,26                         ; s3 = kg = global split
  %endif
%endif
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
    R4_S_MOV_B32_LIT 40,0x07100000
    R4_S_MOV_B32_LIT 41,(128<<16)
    R4_S_MOV_B32_LIT 42,(16<<16)
    R4_S_MOV_B32_LIT 43,(128<<16)
    R4_S_MOV_B32 44,R_IMM(16)
    R4_S_MOV_B32 45,19
    R4_S_MOV_B32 46,R_IMM(0)
    R4_S_MOV_B32 47,R_IMM(0)
%if D3_KG == 1
    R4_S_MOV_B32_LIT 50,RING
    R4_S_MUL_I32 56,3,50
%elif WG_SPLITS > 1
    R4_S_MOV_B32_LIT 50,RING
    R4_S_MUL_I32 56,27,50                     ; wave-local LDS ring base = local_split * RING
%else
    R4_S_MOV_B32 56,R_IMM(0)                  ; single wave/WG: LDS ring starts at 0
%endif
    R4_S_MOV_B32_LIT 50,PANEL
    R4_S_ADD_CO_U32 57,56,50
    R4_S_ADD_CO_U32 58,57,50
    R4_S_MOV_B32_LIT 51,128
    R4_S_MOV_B32_LIT 52,144
    R4_V_AND_B32_E32 4,R_IMM(7),0
    R4_V_CMP_GT_U32_E32 10,4
    R4_V_CNDMASK_B32_E32 4,R_IMM(0),4
    R4_V_MUL_LO_U32 4,R_VSRC(4),19
    R4_V_ADD_NC_U32_E32 4,24,4
    R4_V_ADD_NC_U32_E32 4,R_VSRC(3),4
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
    %include "d3_opt_out.inc"
    times 64 dd 0xbf9f0000
.end:
