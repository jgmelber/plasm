; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; Shared gfx1250 chunk attention ABI and addressing helpers
;
; RowMeta (16 bytes per row):
;   +0x00: u32 pos          (absolute position, 0 .. 1048575)
;   +0x04: u32 seq_slot     (sequence slot for optional paged block_table)
;   +0x08: u32 score_blocks (pos >> 7)
;   +0x0C: u32 n_splits     ((pos >> 5) + 1 if pos < 2048 else 61 + ((pos >> 5) & 3))
;
; Paging (optional):
;   u64 block_table: 0 = contiguous (phys_blk = logical_blk)
;                    nonzero = u32[seq_slot * bt_stride + logical_blk]
; ============================================================================
%include "gfx1250_strict.inc"

; Verified via llvm-mc -mcpu=gfx1250: s_mul_hi_u32 sdst, ssrc0, ssrc1
; SOP2 op=0x2D: [0x0b, 0x0c, 0x8a, 0x96] for s10, s11, s12
%macro CHUNK_S_MUL_HI_U32 3 ; sdst, ssrc0, ssrc1
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; 64-bit base += 32-bit unsigned offset
%macro CHUNK_ADD_U64_U32 2 ; s_base_lo (even), s_off32
    R4_S_ADD_CO_U32    %1, %1, %2
    R4_S_ADD_CO_CI_U32 (%1)+1, (%1)+1, R_IMM(0)
%endmacro

; 64-bit base += (u64)s_a * (u64)s_b (full 64-bit product, safe past 4 GiB)
%macro CHUNK_ADD_MUL_U64 5 ; s_base_lo, s_a, s_b, s_tmp0, s_tmp1
    R4_S_MUL_I32       %4, %2, %3
    CHUNK_S_MUL_HI_U32   %5, %2, %3
    R4_S_ADD_CO_U32    %1, %1, %4
    R4_S_ADD_CO_CI_U32 (%1)+1, (%1)+1, %5
%endmacro

; Exact unsigned integer division (s_q = s_n / s_d, s_r = s_n % s_d)
; Exact for all 0 <= s_n < 2^21 and 1 <= s_d <= 65535.
; Clobbers s_tmp, v_t0, v_t1, SCC. s_q/s_r/s_tmp must not alias s_n/s_d.
%macro CHUNK_UDIV_MOD 7 ; s_n, s_d, s_q, s_r, s_tmp, v_t0, v_t1
    R4_V_CVT_F32_U32_E32   %6, %1
    R4_V_CVT_F32_U32_E32   %7, %2
    R4_V_RCP_F32_E32       %7, R_VSRC(%7)
    R4_V_MUL_F32_E32       %6, R_VSRC(%6), %7
    R4_V_CVT_I32_F32_E32   %6, R_VSRC(%6)
    R4_V_READFIRSTLANE_B32 %3, %6
    R4_S_MUL_I32           %5, %3, %2
    R4_S_CMP_LT_U32        %1, %5
    R4_S_CBRANCH_SCC0      %%no_dec
    R4_S_SUB_CO_U32        %3, %3, R_IMM(1)
    R4_S_SUB_CO_U32        %5, %5, %2
%%no_dec:
    R4_S_SUB_CO_U32        %4, %1, %5
    R4_S_CMP_GE_U32        %4, %2
    R4_S_CBRANCH_SCC0      %%done
    R4_S_ADD_CO_U32        %3, %3, R_IMM(1)
    R4_S_SUB_CO_U32        %4, %4, %2
%%done:
%endmacro

; Resolve logical 128-token block ID -> physical block ID via optional block_table.
; If (s_bt_lo | s_bt_lo+1) == 0: s_out = s_log_blk
; Else: s_out = block_table[s_seq_slot * s_bt_stride + s_log_blk]
; s_tmp_pair must be an EVEN SGPR (uses s_tmp_pair and s_tmp_pair+1).
%macro CHUNK_RESOLVE_BLK 9 ; s_out, s_log_blk, s_seq_slot, s_bt_lo, s_bt_stride, s_tmp_pair, s_tmp2, v_t0, v_t1
    R4_S_MOV_B32           %1, %2
    R4_S_OR_B32            %7, %4, (%4)+1
    R4_S_CMP_EQ_U32        %7, R_IMM(0)
    R4_S_CBRANCH_SCC1      %%contig
    R4_S_MUL_I32           %7, %3, %5
    R4_S_ADD_CO_U32        %7, %7, %2
    R4_S_LSHL_B32          (%6), %7, R_IMM(2)
    R4_S_LSHR_B32          (%6)+1, %7, R_IMM(30)
    R4_S_ADD_CO_U32        (%6), %4, (%6)
    R4_S_ADD_CO_CI_U32     (%6)+1, (%4)+1, (%6)+1
    R4_V_MOV_B32_E32       %8, R_IMM(0)
    R4_GLOBAL_LOAD_B32     %9, %8, %6, 0
    R4_S_WAIT_LOADCNT      0
    R4_V_READFIRSTLANE_B32 %1, %9
%%contig:
%endmacro

; --- BF16 activation helpers (matching kernels/activation.inc with MM_BF16_ACT) ---
%macro BF16_LOAD4 4 ; vdst (2 regs -> widened to 4), vaddr, saddr, offset
    R4_GLOBAL_LOAD_B64 %1, %2, %3, %4
%endmacro

%macro BF16_WIDEN4 1 ; vbase (v[base:base+1] -> v[base:base+3] FP32)
    %assign %%i 3
    %rep 4
        dd 0x7e00e500 | (((%1)+%%i) << 17) | ((%%i & 1) << 7) | ((%1)+%%i/2)
        %assign %%i %%i-1
    %endrep
%endmacro

%macro BF16_PACK 3 ; vdst, vsrc0, vsrc1 (v_cvt_pk_bf16_f32, RNE)
    dd 0xd76d0000 | (%1), 0x02020100 | (%2) | ((%3) << 9)
%endmacro

%macro BF16_STORE1 4 ; vaddr, vdata (clobbered), saddr, offset
    BF16_PACK %2, %2, %2
    dd 0xee064000 | (%3), (%2) << 23, ((%4) << 8) | (%1)
%endmacro

%macro BF16_STORE4 3 ; vaddr, vbase (v[base:base+3], clobbers base:base+1), saddr
    BF16_PACK %2, %2, (%2)+1
    BF16_PACK (%2)+1, (%2)+2, (%2)+3
    dd 0xee06c000 | (%3), (%2) << 23, (%1)
%endmacro

%macro CHUNK_V_CMP_EQ_F32_E32 2
    dd (0x7C240000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro
