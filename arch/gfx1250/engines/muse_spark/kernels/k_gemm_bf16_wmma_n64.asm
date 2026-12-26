; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_gemm_bf16_wmma_n64.asm - 4-Wave N_TILE=64 BF16 WMMA
;
; Multi-wave (4 Wave32s/WG, block_x=128) N_TILE=64 Split-K BF16 WMMA kernel
; with LDS-cached A_tile[16, 32] (1024 bytes) and 2-stage software pipelining:
; partials[k_slice, M, N] = A_bf16[M, K_slice] * B_bf16[N, K_slice]^T
;
; Optimization over k_gemm_bf16_wmma_sk.asm (1-wave N_TILE=16):
; - 4 waves/WG share A_tile[16, 32] (1024 B) in LDS: each of 128 threads
; cooperatively loads 8 bytes (GLOBAL_LOAD_B64) per K=32 step -> eliminates
; 75% of A global memory loads!
; - Each wave computes its own 16x16 B tile (n_base = (wg_n*4 + wave_id)*16),
; covering 64 output columns per WG with 2-stage double-buffered B loads
; (Bank 0: v[16:23], Bank 1: v[40:47], 48 VGPRs/wave).
; - Supports arbitrary N (including non-multiple-of-64 like LM head N=25256):
; out-of-bounds waves participate safely in cooperative LDS barriers with
; clamped B addresses and skip stores via col < N guard.
; - Supports split_k >= 1 (power of 2: 1, 2, 4, 8, 16, ...).
;
; Preserves verified gfx1250 WMMA contiguous C/D output row layout:
; lanes 0..15 -> rows 0..7, lanes 16..31 -> rows 8..15.
;
; Kernarg (48B — identical layout to k_gemm_bf16_wmma_sk.asm):
; +0x00: u64 C_out (f32[split_k, M, N] partials; or f32[M, N] when split_k=1)
; +0x08: u64 A_bf16 (bf16[M, K])
; +0x10: u64 B_bf16 (bf16[N, K])
; +0x18: u32 M (1..inf)
; +0x1C: u32 N (1..inf, e.g. 1024, 1280, 4096, 8192, 25256)
; +0x20: u32 K (multiple of 32 * split_k, e.g. 1024, 4096, 8192)
; +0x24: u32 split_k (power of 2: 1, 2, 4, 8, 16, ...)
; Launch:
; block_x = 128 (4 Wave32s/WG)
; grid_x = ((M + 15) / 16) * ((N + 63) / 64) * split_k * 128
; lds_bytes = 1024
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; Verified via llvm-mc --triple=amdgcn-amd-amdhsa --mcpu=gfx1250 --show-encoding:
; ds_store_b64 vaddr, vdata offset:off16 -> dw0=0xD9340000|off16, dw1=(vdata<<8)|vaddr
; ds_load_b128 vdst, vaddr offset:off16 -> dw0=0xDBFC0000|off16, dw1=(vdst<<24)|vaddr
%macro G1250_DS_STORE_B64 3         ; vaddr, vdata (2 regs), offset16
    dd (0xD9340000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_DS_LOAD_B128 3         ; vdst (4 regs), vaddr, offset16
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 48, 1024, 48, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (workgroup id)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=C, s[6:7]=A, s[8:9]=B, s10=M, s11=N
    R4_S_LOAD_B64        12, 0, 32                  ; s12=K, s13=split_k
    R4_S_WAIT_KMCNT      0

    ; Compute split_k_shift = log2(split_k) into s26
    R4_S_MOV_B32         26, R_IMM(0)               ; s26 = split_k_shift
    R4_S_MOV_B32         27, 13                     ; s27 = tmp = split_k
.sk_log_lp:
    R4_S_CMP_GE_U32      27, R_IMM(2)
    R4_S_CBRANCH_SCC0    .sk_log_done
    R4_S_LSHR_B32        27, 27, R_IMM(1)
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_BRANCH          .sk_log_lp
.sk_log_done:
    R4_S_SUB_CO_U32      27, 13, R_IMM(1)           ; s27 = split_k - 1
    R4_S_AND_B32         28, 2, 27                  ; s28 = k_slice = tgid & (split_k - 1)
    R4_S_LSHR_B32        16, 2, 26                  ; s16 = mn_wg = tgid >> split_k_shift

    ; wg_tiles_n = (N + 63) >> 6
    R4_S_ADD_CO_U32      14, 11, R_IMM(63)
    R4_S_LSHR_B32        14, 14, R_IMM(6)           ; s14 = wg_tiles_n

    ; Decompose mn_wg -> (tile_m = s15, wg_n = s16)
    R4_S_MOV_B32         15, R_IMM(0)
.div_lp:
    R4_S_CMP_LT_U32      16, 14
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      16, 16, 14
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_LSHL_B32        17, 15, R_IMM(4)           ; s17 = m_base = tile_m * 16
    R4_S_LSHL_B32        20, 16, R_IMM(6)           ; s20 = wg_n_base = wg_n * 64

    ; Whole-WG bounds check (uniform across all 4 waves -> barrier-safe early exit)
    R4_S_CMP_LT_U32      17, 10
    R4_S_CBRANCH_SCC1    .m_ok
    R4_S_ENDPGM
.m_ok:
    R4_S_CMP_LT_U32      20, 11
    R4_S_CBRANCH_SCC1    .wgn_ok
    R4_S_ENDPGM
.wgn_ok:

    ; Wave & lane decomposition from v0 = tid (0..127)
    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0             ; v3 = wave_id (0..3)
    R4_V_READFIRSTLANE_B32 29, 3                    ; s29 = wave_id (0..3, uniform per wave)
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row = tid & 15 (0..15)
    R4_V_AND_B32_E32     2, R_IMM(31), 0            ; v2 = lane_id = tid & 31 (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half = (tid & 31) >> 4 (0..1)

    ; Per-wave column base: n_base = wg_n * 64 + wave_id * 16
    R4_S_LSHL_B32        18, 29, R_IMM(4)           ; s18 = wave_id * 16
    R4_S_ADD_CO_U32      18, 20, 18                 ; s18 = n_base = (wg_n * 4 + wave_id) * 16

    ; Safe B base row: n_base_safe = min(n_base, N - 1) so OOB waves never fault on B loads
    R4_S_SUB_CO_U32      31, 11, R_IMM(1)           ; s31 = N - 1
    R4_S_MOV_B32         30, 18                     ; s30 = n_base
    R4_S_CMP_LT_U32      30, 31
    R4_S_CBRANCH_SCC1    .nbs_ok
    R4_S_MOV_B32         30, 31                     ; clamp to N - 1
.nbs_ok:

    ; Advance C_out (partials) pointer to slice k_slice: C_out += k_slice * M * N * 4
    R4_S_MUL_I32         20, 10, 11                 ; M * N
    R4_S_LSHL_B32        20, 20, R_IMM(2)           ; M * N * 4
    R4_S_MUL_I32         20, 20, 28                 ; k_slice * M * N * 4
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Row stride in bytes = K * 2 (BF16)
    R4_S_LSHL_B32        19, 12, R_IMM(1)           ; s19 = d_row_bytes = K * 2

    ; K-slice parameters: n_k_iters = (K / 32) >> split_k_shift
    R4_S_LSHR_B32        23, 12, R_IMM(5)           ; K / 32
    R4_S_LSHR_B32        23, 23, 26                 ; s23 = n_k_iters per slice
    R4_S_MUL_I32         24, 28, 23                 ; s24 = k_start_tile = k_slice * n_k_iters
    R4_S_LSHL_B32        24, 24, R_IMM(6)           ; s24 = k_start_bytes = k_start_tile * 64

    ; Advance A base pointer to (m_base, k_start)
    R4_S_MUL_I32         20, 17, 19
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 24
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Advance B base pointer to (n_base_safe, k_start)
    R4_S_MUL_I32         20, 30, 19
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 24
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Cooperative A global load address (128 threads load 16x32 BF16 = 1024B, 8B/thread):
    ; a_load_row = tid >> 3 (0..15), a_col_bytes = (tid & 7) << 3 (0,8,..,56)
    ; lds_st_off = tid << 3 (0, 8, ..., 1016)
    R4_V_LSHLREV_B32_E32 6, R_IMM(3), 0             ; v6 = lds_st_off = tid * 8
    R4_V_LSHRREV_B32_E32 33, R_IMM(3), 0            ; v33 = a_load_row (0..15)
    R4_S_SUB_CO_U32      21, 10, 17
    R4_S_SUB_CO_U32      21, 21, R_IMM(1)           ; s21 = M - m_base - 1
    R4_V_MOV_B32_E32     34, 21
    R4_V_CMP_LT_U32_E32  21, 33                     ; vcc = (s21 < a_load_row)
    R4_V_CNDMASK_B32_E32 33, R_VSRC(33), 34         ; v33 = clamped a_load_row

    R4_V_AND_B32_E32     34, R_IMM(7), 0            ; v34 = tid & 7
    R4_V_LSHLREV_B32_E32 34, R_IMM(3), 34           ; v34 = (tid & 7) * 8
    R4_V_MUL_LO_U32      3, R_VSRC(33), 19          ; v3 = clamped_a_row * (K * 2)
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 34           ; v3 = a_gmem_off

    ; LDS read offset for WMMA A operand: lane_row * 64 + lane_half * 32
    R4_V_LSHLREV_B32_E32 32, R_IMM(6), 1            ; v32 = lane_row * 64
    R4_V_LSHLREV_B32_E32 34, R_IMM(5), 2            ; v34 = lane_half * 32
    R4_V_ADD_NC_U32_E32  32, R_VSRC(32), 34         ; v32 = lds_ld_off

    ; Per-lane B global load offset: clamped_n_local * (K * 2) + lane_half * 32
    R4_S_SUB_CO_U32      22, 31, 30                 ; s22 = (N - 1) - n_base_safe
    R4_V_MOV_B32_E32     33, 22
    R4_V_CMP_LT_U32_E32  22, 1                      ; vcc = (s22 < lane_row)
    R4_V_CNDMASK_B32_E32 33, R_VSRC(1), 33          ; v33 = clamped n_local
    R4_V_MUL_LO_U32      7, R_VSRC(33), 19
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 34           ; v7 = b_gmem_off

    ; Zero 8 F32 WMMA accumulators v[24:31]
    R4_V_MOV_B32_E32     24, R_IMM(0)
    R4_V_MOV_B32_E32     25, R_IMM(0)
    R4_V_MOV_B32_E32     26, R_IMM(0)
    R4_V_MOV_B32_E32     27, R_IMM(0)
    R4_V_MOV_B32_E32     28, R_IMM(0)
    R4_V_MOV_B32_E32     29, R_IMM(0)
    R4_V_MOV_B32_E32     30, R_IMM(0)
    R4_V_MOV_B32_E32     31, R_IMM(0)

    ; 2-stage software-pipelined K-loop with LDS-cached A
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_done
    R4_S_MOV_B32         25, R_IMM(64)              ; s25 = 64B stride (32 BF16)

    ; Prologue: preload tile 0 (A -> v[4:5], B -> Bank 0 v[16:23]), populate LDS with A[0]
    R4_GLOBAL_LOAD_B64   4,  3, 6, 0                ; A[0] cooperative 8B/thread
    R4_GLOBAL_LOAD_B128  16, 7, 8, 0                ; B[0] low 16B
    R4_GLOBAL_LOAD_B128  20, 7, 8, 16               ; B[0] high 16B
    R4_S_ADD_CO_U32      6, 6, 25
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_SUB_CO_U32      23, 23, R_IMM(1)           ; s23 = remaining tiles to load

    R4_S_WAIT_LOADCNT    2                          ; wait for A[0] (B[0] still in flight)
    G1250_DS_STORE_B64   6, 4, 0                    ; store A[0] to LDS
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER                                    ; A[0] visible to all 4 waves

.k_lp2:
    R4_S_CMP_GE_U32      23, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_tail

    ; ---- Stage A: read A[k] from LDS, prefetch A[k+1] & B[k+1] (Bank 1), WMMA Bank 0 ----
    G1250_DS_LOAD_B128   8,  32, 0
    G1250_DS_LOAD_B128   12, 32, 16
    R4_GLOBAL_LOAD_B64   4,  3, 6, 0                ; prefetch A[k+1]
    R4_GLOBAL_LOAD_B128  40, 7, 8, 0                ; prefetch B[k+1] Bank 1 low
    R4_GLOBAL_LOAD_B128  44, 7, 8, 16               ; prefetch B[k+1] Bank 1 high
    R4_S_ADD_CO_U32      6, 6, 25
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_WAIT_DSCNT      0                          ; A[k] ready in v[8:15]
    R4_S_WAIT_LOADCNT    3                          ; B[k] ready in Bank 0 v[16:23]
    G1250_V_WMMA_F32_16X16X32_BF16 24, 8, 16, 24

    R4_S_BARRIER                                    ; all waves done reading A[k] from LDS
    R4_S_WAIT_LOADCNT    2                          ; A[k+1] ready in v[4:5]
    G1250_DS_STORE_B64   6, 4, 0                    ; write A[k+1] to LDS
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER                                    ; A[k+1] visible to all 4 waves

    ; ---- Stage B: read A[k+1] from LDS, prefetch A[k+2] & B[k+2] (Bank 0), WMMA Bank 1 ----
    G1250_DS_LOAD_B128   8,  32, 0
    G1250_DS_LOAD_B128   12, 32, 16
    R4_GLOBAL_LOAD_B64   4,  3, 6, 0                ; prefetch A[k+2]
    R4_GLOBAL_LOAD_B128  16, 7, 8, 0                ; prefetch B[k+2] Bank 0 low
    R4_GLOBAL_LOAD_B128  20, 7, 8, 16               ; prefetch B[k+2] Bank 0 high
    R4_S_ADD_CO_U32      6, 6, 25
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_WAIT_DSCNT      0                          ; A[k+1] ready in v[8:15]
    R4_S_WAIT_LOADCNT    3                          ; B[k+1] ready in Bank 1 v[40:47]
    G1250_V_WMMA_F32_16X16X32_BF16 24, 8, 40, 24

    R4_S_BARRIER                                    ; all waves done reading A[k+1] from LDS
    R4_S_WAIT_LOADCNT    2                          ; A[k+2] ready in v[4:5]
    G1250_DS_STORE_B64   6, 4, 0                    ; write A[k+2] to LDS
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER                                    ; A[k+2] visible to all 4 waves

    R4_S_SUB_CO_U32      23, 23, R_IMM(2)
    R4_S_BRANCH          .k_lp2

.k_tail:
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_epilogue

    ; rem == 1: consume current Bank 0 while prefetching final tile into Bank 1, then consume Bank 1
    G1250_DS_LOAD_B128   8,  32, 0
    G1250_DS_LOAD_B128   12, 32, 16
    R4_GLOBAL_LOAD_B64   4,  3, 6, 0
    R4_GLOBAL_LOAD_B128  40, 7, 8, 0
    R4_GLOBAL_LOAD_B128  44, 7, 8, 16

    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_LOADCNT    3
    G1250_V_WMMA_F32_16X16X32_BF16 24, 8, 16, 24

    R4_S_BARRIER
    R4_S_WAIT_LOADCNT    2
    G1250_DS_STORE_B64   6, 4, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    G1250_DS_LOAD_B128   8,  32, 0
    G1250_DS_LOAD_B128   12, 32, 16
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_LOADCNT    0
    G1250_V_WMMA_F32_16X16X32_BF16 24, 8, 40, 24
    R4_S_BRANCH          .k_done

.k_epilogue:
    G1250_DS_LOAD_B128   8,  32, 0
    G1250_DS_LOAD_B128   12, 32, 16
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_LOADCNT    0
    G1250_V_WMMA_F32_16X16X32_BF16 24, 8, 16, 24
.k_done:

    ; Store 16x16 F32 tile to partials[k_slice, row, col] with col < N and row < M guards
    ; GFX1250 Wave32 16x16 layout: col = n_base + lane_row, row = m_base + 8*lane_half + i
    R4_V_ADD_NC_U32_E32  35, 18, 1                  ; v35 = col = n_base + lane_row
    R4_V_CMP_GT_U32_E32  11, 35                     ; vcc = (N > col)
    R4_S_AND_SAVEEXEC_B32 26, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 36, R_IMM(3), 2            ; v36 = 8 * lane_half
    R4_V_ADD_NC_U32_E32  36, 17, 36                 ; v36 = row0 = m_base + 8 * lane_half
    R4_S_LSHL_B32        27, 11, R_IMM(2)           ; s27 = N * 4 (1-row byte stride)

    R4_V_MUL_LO_U32      37, R_VSRC(36), 11
    R4_V_ADD_NC_U32_E32  37, R_VSRC(37), 35
    R4_V_LSHLREV_B32_E32 37, R_IMM(2), 37           ; v37 = byte offset of C[row0, col]

    %assign _i 0
    %rep 8
    R4_V_CMP_GT_U32_E32  10, 36                     ; vcc = (M > row)
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st_%[_i]
    R4_GLOBAL_STORE_B32  37, (24 + _i), 4, 0
.skip_st_%[_i]:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_V_ADD_NC_U32_E32  36, R_IMM(1), 36
    R4_V_ADD_NC_U32_E32  37, 27, 37
    %assign _i _i + 1
    %endrep

    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
