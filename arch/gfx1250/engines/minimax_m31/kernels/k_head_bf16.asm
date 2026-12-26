; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; One wave per 16 local vocabulary entries. N % 16 = 0, K % 128 = 0.
; Each WMMA consumes the same weights for all live rows, in ascending K.
bits 64
%include "kernels/chunk_attention.inc"
%include "prefill_layout.inc"
%ifdef MM_PREFILL
    %define ROWS MM_ROWS
%else
    %define ROWS 1
%endif
%ifdef MM_T4_PAGED
; Variable-head gathered mode (48 B kernarg):
;   +0x00: u64 y_out (f32[n_head, N])
;   +0x08: u64 w_bf16 (bf16[N, K])
;   +0x10: u64 x (bf16[M_pad, 6144], row stride MM_ROW_BYTES)
;   +0x18: u32 N (vocab_local, multiple of 16)
;   +0x1C: u32 K (6144, multiple of 128)
;   +0x20: u64 head_gather (16 B entries; u32 row_idx at +0)
;   +0x28: u32 n_head
;   +0x2C: u32 h_tile_shift (ceil(n_head/16) rounded up to power of 2 = 1<<shift)
; Launch: grid_x = (N / 16) * (1 << h_tile_shift) * 32, block_x = 32, lds = 0
GFX1250_KERNEL_DESC 256, 48, 0, 80, 0, 0x80
%else
; Args: FP32 logits[rows,N], BF16 weights[N,K], BF16 X[rows,6144], u32 N, u32 K.
; Only the low half of the wave writes results. Pad unused X lanes with
; row zero, so scalar decode never reads another row of activations.
GFX1250_KERNEL_DESC 256, 32, 0, 80, 0, 0x80
%endif
times (256 - 64) db 0
    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0
%ifdef MM_T4_PAGED
    R4_S_LOAD_B128       20, 0, 32
%endif
    R4_V_AND_B32_E32     1, R_IMM(15), 0
    R4_V_AND_B32_E32     2, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(1), 2
%ifdef MM_T4_PAGED
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        24, R_IMM(1), 23           ; s24 = 1 << h_tile_shift
    R4_S_SUB_CO_U32      25, 24, R_IMM(1)           ; s25 = h_tile_mask
    R4_S_AND_B32         26, 2, 25                  ; s26 = h_tile
    R4_S_LSHR_B32        2, 2, 23                   ; s2 = n_tile
    R4_S_LSHL_B32        26, 26, R_IMM(4)           ; s26 = h_base = h_tile * 16
    R4_S_CMP_LT_U32      26, 22
    R4_S_CBRANCH_SCC1    .t4_head_live
    R4_S_ENDPGM
.t4_head_live:
    R4_V_ADD_NC_U32_E32  3, 26, 1                   ; v3 = r_idx = h_base + (lane & 15)
    R4_V_CMP_GT_U32_E32  22, 3                      ; vcc = (n_head > r_idx)
    R4_V_CNDMASK_B32_E32 3, R_IMM(0), 3             ; clamp out-of-range lanes to entry 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 3             ; v3 *= sizeof(T4HeadGatherEntry) (16)
    R4_GLOBAL_LOAD_B32   3, 3, 20, 0                ; v3 = head_gather[r_idx].row_idx
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32_LIT     14, MM_ROW_BYTES
    R4_V_MUL_LO_U32      3, R_VSRC(3), 14
    R4_V_ADD_NC_U32_E32  3, R_VSRC(2), 3
%assign i 0
%rep 8
    R4_V_MOV_B32_E32     8+i, R_IMM(0)
%assign i i+1
%endrep
%else
    R4_V_CMP_GT_U32_E32  R_IMM(ROWS), 1
    R4_V_CNDMASK_B32_E32 3, R_IMM(0), 1
    R4_S_MOV_B32_LIT     14, MM_ROW_BYTES
    R4_V_MUL_LO_U32      3, R_VSRC(3), 14
    R4_V_ADD_NC_U32_E32  3, R_VSRC(2), 3
%assign i 0
%rep 8
    R4_V_MOV_B32_E32     8+i, R_IMM(0)
%assign i i+1
%endrep
    R4_S_WAIT_KMCNT      0
%endif
    R4_S_LSHL_B32        12, 2, R_IMM(4)
    R4_S_LSHL_B32        13, 11, R_IMM(1)
    R4_S_MUL_I32         15, 12, 13
    CHUNK_ADD_U64_U32      6, 15
    R4_V_MUL_LO_U32      4, R_VSRC(1), 13
    R4_V_ADD_NC_U32_E32  4, R_VSRC(2), 4
    R4_S_LSHR_B32        16, 11, R_IMM(7)
    R4_S_MOV_B32_LIT     17, 256
; Four independent K tiles in flight. Accumulate in the same order
; for scalar decode and verification, including the last vocabulary tile.
.loop:
%assign i 0
%rep 4
    R4_GLOBAL_LOAD_B128  16+16*i, 3, 8, 64*i
    R4_GLOBAL_LOAD_B128  20+16*i, 3, 8, 64*i+16
    R4_GLOBAL_LOAD_B128  24+16*i, 4, 6, 64*i
    R4_GLOBAL_LOAD_B128  28+16*i, 4, 6, 64*i+16
%assign i i+1
%endrep
    CHUNK_ADD_U64_U32      6, 17
    CHUNK_ADD_U64_U32      8, 17
%assign i 0
%rep 4
    R4_S_WAIT_LOADCNT    12-i*4
    G1250_V_WMMA_F32_16X16X32_BF16 8, 16+16*i, 24+16*i, 8
%assign i i+1
%endrep
    R4_S_SUB_CO_U32      16, 16, R_IMM(1)
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .loop
    G1250_WMMA_WAIT_VALU_BF16
    R4_S_LSHL_B32        13, 10, R_IMM(2)
%ifdef MM_T4_PAGED
    R4_V_LSHRREV_B32_E32 5, R_IMM(2), 2             ; v5 = 0 (lanes 0..15) or 8 (lanes 16..31)
    R4_V_ADD_NC_U32_E32  5, 26, 5                   ; v5 = h_base + half_row_off
    R4_V_ADD_NC_U32_E32  1, 12, 1                   ; v1 = n_base + (lane & 15)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 1             ; v1 = col_byte_off
    R4_V_MUL_LO_U32      6, R_VSRC(5), 13           ; v6 = h_row * (N * 4)
    R4_V_ADD_NC_U32_E32  1, R_VSRC(6), 1            ; v1 = (h_row * N + col) * 4
%assign i 0
%rep 8
    R4_V_CMP_GT_U32_E32  22, 5                      ; vcc = (n_head > h_row)
    R4_S_AND_SAVEEXEC_B32 18, S_VCC_LO
    R4_GLOBAL_STORE_B32  1, 8+i, 4, 0
    R4_S_MOV_B32         S_EXEC_LO, 18
%if i < 7
    R4_V_ADD_NC_U32_E32  5, R_IMM(1), 5
    R4_V_ADD_NC_U32_E32  1, 13, 1
%endif
%assign i i+1
%endrep
%else
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 18, S_VCC_LO
    R4_V_ADD_NC_U32_E32  1, 12, 1
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 1
%assign i 0
%rep ROWS
    R4_GLOBAL_STORE_B32  1, 8+i, 4, 0
%if i+1 < ROWS
    R4_V_ADD_NC_U32_E32  1, 13, 1
%endif
%assign i i+1
%endrep
%endif
    R4_S_ENDPGM
