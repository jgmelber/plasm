; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_reduce_lamport_ag_64wg_b128.asm
; 64..256-WG Split-K Reduction + 2-Level DPX+UALoE Lamport B128 BF16 AllGather
; Target: gfx1250, Wave32
;
; Handles BOTH:
; - pre_expert_proj (slice_dim=512, row_stride=768, col_offset=256, split_k=8)
; - post_expert_proj (slice_dim=1024, row_stride=1024, col_offset=0, split_k=8)
; at both B=8 and B=16 (or any B >= 1, slice_dim = 512 * k, split_k >= 1).
;
; Launch Geometry (saturates with 32..128 parallel pushing WGs!):
; block_x = 64 (2 Wave32s, 8 contiguous elements/thread = 512 elements/WG)
; chunks_per_tok = slice_dim / 512 (1 for ag512, 2 for ag1024)
; n_wg = B * chunks_per_tok * 8 (1 WG per (b, chunk, src_rank))
; grid_x = n_wg * 64
; lds_bytes = 0, vgprs = 48
;
; Decompose tgid = (b * chunks_per_tok + chunk) * 8 + src_rank:
; src_rank = tgid & 7
; bc = tgid >> 3
; (b, chunk) = (bc / chunks_per_tok, bc % chunks_per_tok)
;
; 3 Disjoint WG Roles (100% slot-disjoint, zero self-inbox push, exact BF16):
; Role A (src_rank == my_rank — 1/8 WGs):
; - Reduces sk_partials[0..split_k-1, b, col_offset + chunk*512 + tid*8..+7]
; - Packs 8 F32s -> 4 sanitized BF16 dwords (v[8:11], -0.0 -> +0.0)
; - Pushes 16B to inbox[twin] (my_rank ^ 1) at cur_slot + my_rank*msg_bytes
; over
; - Unpacks v[8:11] -> 8 bit-identical BF16-rounded F32s in v[16:23] and
; stores directly to out_f32[b, my_rank*slice_dim + chunk*512 + tid*8..+7]
; - Waits storecnt 0 and exits (inbox[my_rank][slot=my_rank] never used!).
;
; Role B (src_rank != my_rank && (src_rank & 1) == (my_rank & 1) — 3/8 WGs):
; - Reduces sk_partials (L2-cached across the 4 same-parity WGs!) -> v[8:11]
; - Pushes 16B to 1 distinct remote-package same-parity peer inbox[src_rank]
; at cur_slot + my_rank*msg_bytes (32..128 WGs pushing in parallel!)
; - Spin-waits on inbox[my_rank] at cur_slot + src_rank*msg_bytes -> v[12:15]
; - Immediately DPX-forwards v[12:15] to inbox[twin] at cur_slot + src_rank*msg_bytes
; - Stores unpacked F32s v[16:23] -> out_f32[b, src_rank*slice_dim + ...]
; - Clears inbox[my_rank] at clr_slot + src_rank*msg_bytes -> {0x80008000 x 4}
; - Waits storecnt 0 and exits.
;
; Role C ((src_rank & 1) != (my_rank & 1) — 4/8 WGs):
; - Spin-waits on inbox[my_rank] at cur_slot + src_rank*msg_bytes -> v[12:15]
; (forwarded by twin over!)
; - Stores unpacked F32s v[16:23] -> out_f32[b, src_rank*slice_dim + ...]
; - Clears inbox[my_rank] at clr_slot + src_rank*msg_bytes -> {0x80008000 x 4}
; - Waits storecnt 0 and exits.
;
; Kernarg (128B, 16B-aligned):
; +0x00: u64 out_f32 (f32[B, 8 * slice_dim], L2-resident ws.moe_pre / ws.x_norm)
; +0x08: u64 sk_partials (f32[split_k, B, row_stride], ws.sk_partials)
; +0x10: u32 B (batch size, e.g. 8 or 16)
; +0x14: u32 split_k (>= 1, e.g. 8)
; +0x18: u32 slice_dim (512 or 1024; any multiple of 512)
; +0x1C: u32 row_stride (768 or 1024)
; +0x20: u32 col_offset (256 or 0)
; +0x24: u32 my_rank (0..7)
; +0x28: u32 cur_slot_bytes ((c % 3) * 8 * B * slice_dim * 2)
; +0x2C: u32 clr_slot_bytes (((c + 2) % 3) * 8 * B * slice_dim * 2)
; +0x30: u64 inbox_p0 (GPU 0 3-slot Lamport inbox base)
; +0x38: u64 inbox_p1 (GPU 1 3-slot Lamport inbox base)
; +0x40: u64 inbox_p2 (GPU 2 3-slot Lamport inbox base)
; +0x48: u64 inbox_p3 (GPU 3 3-slot Lamport inbox base)
; +0x50: u64 inbox_p4 (GPU 4 3-slot Lamport inbox base)
; +0x58: u64 inbox_p5 (GPU 5 3-slot Lamport inbox base)
; +0x60: u64 inbox_p6 (GPU 6 3-slot Lamport inbox base)
; +0x68: u64 inbox_p7 (GPU 7 3-slot Lamport inbox base)
; +0x70..+0x7F: u64 _pad[2] (0)
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; GFX1250 coherent system-bypass 128-bit global load/store:
; dw1[21:20] = TH_BYPASS (3), dw1[19:18] = SCOPE_SYS (3) -> 0x003C0000
%define LAMP_MEM_MOD 0x003C0000

%macro G1250_GLOBAL_LOAD_B128_SYS 4     ; vdst (4 regs), vaddr, saddr, offset
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4    ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; Normal cached 128-bit global store (verified via llvm-mc --mcpu=gfx1250):
%macro G1250_GLOBAL_STORE_B128 4        ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; Convert 2 F32s (vlo, vhi) -> RNE BF16, sanitize -0.0 (0x8000 -> 0x0000), pack -> vdst.
; Mutates vlo and vhi in place.
; Args: vdst, vlo, vhi, vtmp0, vtmp1, s_bias(0x7FFF), s_himask(0xFFFF0000), s_losent(0x8000), s_hisent(0x80000000)
%macro G1250_PACK_2F32_TO_BF16_SANITIZED 9
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %2
    R4_V_AND_B32_E32     %4, R_IMM(1), %4
    R4_V_ADD_NC_U32_E32  %2, %6, %2
    R4_V_ADD_NC_U32_E32  %2, R_VSRC(%4), %2
    R4_V_LSHRREV_B32_E32 %2, R_IMM(16), %2
    R4_V_CMP_NE_U32_E32  %8, %2
    R4_V_CNDMASK_B32_E32 %2, R_IMM(0), %2

    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %3
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %3, %6, %3
    R4_V_ADD_NC_U32_E32  %3, R_VSRC(%5), %3
    R4_V_AND_B32_E32     %3, %7, %3
    R4_V_CMP_NE_U32_E32  %9, %3
    R4_V_CNDMASK_B32_E32 %3, R_IMM(0), %3

    R4_V_OR_B32_E32      %1, R_VSRC(%2), %3
%endmacro

GFX1250_KERNEL_DESC 256, 128, 0, 48, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid

    ; Load first 48B of kernargs:
    ; s[4:5]=out_f32, s[6:7]=sk_partials, s8=B, s9=split_k, s10=slice_dim, s11=row_stride
    ; s12=col_offset, s13=my_rank, s14=cur_slot_bytes, s15=clr_slot_bytes
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B128       12, 0, 32
    R4_S_WAIT_KMCNT      0

    ; Decompose tgid = bc * 8 + src_rank
    R4_S_AND_B32         16, 2, R_IMM(7)            ; s16 = src_rank (0..7)
    R4_S_LSHR_B32        17, 2, R_IMM(3)            ; s17 = bc = b * chunks_per_tok + chunk

    ; chunks_per_tok = slice_dim >> 9 (1 for ag512, 2 for ag1024)
    R4_S_LSHR_B32        18, 10, R_IMM(9)           ; s18 = chunks_per_tok
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .exit

    ; Fast-path decomposition for chunks_per_tok == 1 or 2, general fallback loop otherwise
    R4_S_CMP_EQ_U32      18, R_IMM(1)
    R4_S_CBRANCH_SCC0    .chk_c2
    R4_S_MOV_B32         19, 17                     ; s19 = b = bc
    R4_S_MOV_B32         20, R_IMM(0)               ; s20 = chunk = 0
    R4_S_BRANCH          .decomp_done

.chk_c2:
    R4_S_CMP_EQ_U32      18, R_IMM(2)
    R4_S_CBRANCH_SCC0    .div_general
    R4_S_LSHR_B32        19, 17, R_IMM(1)           ; s19 = b = bc >> 1
    R4_S_AND_B32         20, 17, R_IMM(1)           ; s20 = chunk = bc & 1
    R4_S_BRANCH          .decomp_done

.div_general:
    R4_S_MOV_B32         20, 17                     ; s20 = rem = bc
    R4_S_MOV_B32         19, R_IMM(0)               ; s19 = b = 0
.div_lp:
    R4_S_CMP_LT_U32      20, 18
    R4_S_CBRANCH_SCC1    .decomp_done
    R4_S_SUB_CO_U32      20, 20, 18
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_BRANCH          .div_lp

.decomp_done:
    ; Guard b < B
    R4_S_CMP_LT_U32      19, 8
    R4_S_CBRANCH_SCC1    .in_bounds
.exit:
    R4_S_ENDPGM
.in_bounds:

    ; Load 3 needed inbox pointers from kernarg + 0x30:
    ; s[32:33] = inbox[my_rank]
    ; s[34:35] = inbox[twin] (twin = my_rank ^ 1)
    ; s[36:37] = inbox[src_rank] (peer inbox for Role B)
    R4_S_MOV_B32_LIT     25, 0x30
    R4_S_ADD_CO_U32      26, 0, 25
    R4_S_ADD_CO_CI_U32   27, 1, R_IMM(0)            ; s[26:27] = &kernarg.inbox_p0

    R4_S_LSHL_B32        24, 13, R_IMM(3)           ; my_rank * 8
    R4_S_ADD_CO_U32      24, 26, 24
    R4_S_ADD_CO_CI_U32   25, 27, R_IMM(0)
    R4_S_LOAD_B64        32, 24, 0                  ; s[32:33] = inbox[my_rank]

    R4_S_XOR_B32         24, 13, R_IMM(1)           ; twin = my_rank ^ 1
    R4_S_LSHL_B32        24, 24, R_IMM(3)           ; twin * 8
    R4_S_ADD_CO_U32      24, 26, 24
    R4_S_ADD_CO_CI_U32   25, 27, R_IMM(0)
    R4_S_LOAD_B64        34, 24, 0                  ; s[34:35] = inbox[twin]

    R4_S_LSHL_B32        24, 16, R_IMM(3)           ; src_rank * 8
    R4_S_ADD_CO_U32      24, 26, 24
    R4_S_ADD_CO_CI_U32   25, 27, R_IMM(0)
    R4_S_LOAD_B64        36, 24, 0                  ; s[36:37] = inbox[src_rank]

    ; Compute out_f32 slice pointer:
    ; s[40:41] = out_f32 + ((b * 8 + src_rank) * slice_dim + chunk * 512) * 4
    R4_S_LSHL_B32        24, 19, R_IMM(3)           ; b * 8
    R4_S_OR_B32          24, 24, 16                 ; b * 8 + src_rank
    R4_S_MUL_I32         24, 24, 10                 ; (b * 8 + src_rank) * slice_dim
    R4_S_LSHL_B32        25, 20, R_IMM(9)           ; chunk * 512
    R4_S_ADD_CO_U32      24, 24, 25
    R4_S_LSHL_B32        24, 24, R_IMM(2)           ; * 4 bytes
    R4_S_ADD_CO_U32      40, 4, 24
    R4_S_ADD_CO_CI_U32   41, 5, R_IMM(0)            ; s[40:41] = &out_f32[b, src_rank*slice_dim + chunk*512]

    ; Strides & BF16 constants:
    ; s21 = msg_bytes = B * slice_dim * 2
    ; s23 = parity_diff = (src_rank ^ my_rank) & 1 (0 = same parity, 1 = opposite)
    R4_S_MUL_I32         21, 8, 10
    R4_S_LSHL_B32        21, 21, R_IMM(1)           ; s21 = msg_bytes = B * slice_dim * 2
    R4_S_XOR_B32         23, 16, 13
    R4_S_AND_B32         23, 23, R_IMM(1)           ; s23 = parity_diff (0 or 1)

    R4_S_MOV_B32_LIT     28, 0x00007FFF             ; s28 = RNE rounding bias
    R4_S_MOV_B32_LIT     29, 0xFFFF0000             ; s29 = hi16 mask
    R4_S_MOV_B32_LIT     30, 0x00008000             ; s30 = lo16 -0.0 sentinel
    R4_S_MOV_B32_LIT     31, 0x80000000             ; s31 = hi16 -0.0 sentinel

    ; Thread byte offsets:
    ; v1 = tid * 32 (F32 offset for sk_partials & out_f32)
    ; v2 = tid * 16 (BF16 offset)
    ; v3 = local_bf16_off = (bc << 10) + tid * 16 (= (b*slice_dim + chunk*512 + tid*8)*2)
    R4_V_LSHLREV_B32_E32 1, R_IMM(5), 0             ; v1 = tid * 32
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0             ; v2 = tid * 16
    R4_S_LSHL_B32        24, 17, R_IMM(10)          ; s24 = bc * 1024
    R4_V_ADD_NC_U32_E32  3, 24, 2                   ; v3 = local_bf16_off

    ; Opposite-parity WGs (Role C) skip Split-K reduction and go straight to spin-wait!
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC0    .role_c_entry

    ; ========================================================================
    ; Role A & Role B: Split-K Reduction (2x-unrolled, 4x B128 loads in flight)
    ; ========================================================================
    ; s[42:43] = sk_partials + (b * row_stride + col_offset + chunk * 512) * 4
    ; s22 = sk_slice_bytes = B * row_stride * 4
    R4_S_MUL_I32         24, 19, 11                 ; b * row_stride
    R4_S_ADD_CO_U32      24, 24, 12                 ; + col_offset
    R4_S_LSHL_B32        25, 20, R_IMM(9)           ; + chunk * 512
    R4_S_ADD_CO_U32      24, 24, 25
    R4_S_LSHL_B32        24, 24, R_IMM(2)           ; * 4 bytes
    R4_S_ADD_CO_U32      42, 6, 24
    R4_S_ADD_CO_CI_U32   43, 7, R_IMM(0)            ; s[42:43] = &sk_partials[0, b, col_offset + chunk*512]

    R4_S_MUL_I32         22, 8, 11
    R4_S_LSHL_B32        22, 22, R_IMM(2)           ; s22 = sk_slice_bytes = B * row_stride * 4

    ; Zero 8 F32 accumulators v[16:23]
    %assign _r 16
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_S_MOV_B32         24, 9                      ; s24 = rem = split_k

.sk_lp2:
    R4_S_CMP_GE_U32      24, R_IMM(2)
    R4_S_CBRANCH_SCC0    .sk_lp1

    R4_S_ADD_CO_U32      26, 42, 22
    R4_S_ADD_CO_CI_U32   27, 43, R_IMM(0)           ; s[26:27] = p + 1 * sk_slice_bytes

    R4_GLOBAL_LOAD_B128  28, 1, 42, 0               ; slice +0 [0..3]
    R4_GLOBAL_LOAD_B128  32, 1, 42, 16              ; slice +0 [4..7]
    R4_GLOBAL_LOAD_B128  36, 1, 26, 0               ; slice +1 [0..3]
    R4_GLOBAL_LOAD_B128  40, 1, 26, 16              ; slice +1 [4..7]

    R4_S_ADD_CO_U32      42, 26, 22
    R4_S_ADD_CO_CI_U32   43, 27, R_IMM(0)           ; p += 2 * sk_slice_bytes
    R4_S_SUB_CO_U32      24, 24, R_IMM(2)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (28 + _j), R_VSRC(28 + _j), (36 + _j)
    R4_V_ADD_F32_E32     (16 + _j), R_VSRC(16 + _j), (28 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_BRANCH          .sk_lp2

.sk_lp1:
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk_done

    R4_GLOBAL_LOAD_B128  28, 1, 42, 0
    R4_GLOBAL_LOAD_B128  32, 1, 42, 16
    R4_S_ADD_CO_U32      42, 42, 22
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)
    R4_S_SUB_CO_U32      24, 24, R_IMM(1)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (16 + _j), R_VSRC(16 + _j), (28 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_BRANCH          .sk_lp1

.sk_done:
    ; Pack 8 reduced F32s (v[16:23]) -> 4 sanitized BF16 dwords (v[8:11], RESERVED!)
    G1250_PACK_2F32_TO_BF16_SANITIZED 8,  16, 17, 7, 28, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 9,  18, 19, 7, 28, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 10, 20, 21, 7, 28, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 11, 22, 23, 7, 28, 28, 29, 30, 31

    ; Push offset: v4 = cur_slot_bytes + my_rank * msg_bytes + local_bf16_off (RESERVED!)
    R4_S_MUL_I32         24, 13, 21                 ; my_rank * msg_bytes
    R4_S_ADD_CO_U32      24, 14, 24                 ; cur_slot_bytes + my_rank * msg_bytes
    R4_V_ADD_NC_U32_E32  4, 24, 3                   ; v4 = push_off

    R4_S_WAIT_KMCNT      0                          ; ensure s[32:37] inbox pointers valid

    ; Branch: Role A (src_rank == my_rank) vs Role B (src_rank != my_rank)
    R4_S_CMP_EQ_U32      16, 13
    R4_S_CBRANCH_SCC0    .role_b_push

    ; ========================================================================
    ; Role A (src_rank == my_rank):
    ; 1) Push v[8:11] to inbox[twin] at slot = my_rank
    ; 2) Unpack v[8:11] -> bit-identical BF16-rounded F32s in v[16:23]
    ; 3) Store v[16:23] directly to out_f32[b, my_rank*slice_dim + ...]
    ; 4) Wait storecnt 0 and exit (no self-inbox push, no self-slot clear!)
    ; ========================================================================
    G1250_GLOBAL_STORE_B128_SYS 4, 8, 34, 0         ; inbox[twin] at slot = my_rank

    %assign _d 0
    %rep 4
    R4_V_LSHLREV_B32_E32 (16 + _d * 2),     R_IMM(16), (8 + _d)
    R4_V_AND_B32_E32     (16 + _d * 2 + 1), 29,        (8 + _d)
    %assign _d _d + 1
    %endrep

    G1250_GLOBAL_STORE_B128 1, 16, 40, 0            ; out_f32[b, my_rank*slice_dim + chunk*512 + tid*8 + 0..3]
    G1250_GLOBAL_STORE_B128 1, 20, 40, 16           ; out_f32[b, my_rank*slice_dim + chunk*512 + tid*8 + 4..7]

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; ========================================================================
    ; Role B (same-parity remote peer):
    ; Push v[8:11] to 1 distinct remote peer inbox[src_rank] at slot = my_rank
    ; over UALoE (32..128 WGs pushing simultaneously!), then fall through to
    ; spin-wait on inbox[my_rank] at slot = src_rank!
    ; ========================================================================
.role_b_push:
    G1250_GLOBAL_STORE_B128_SYS 4, 8, 36, 0         ; inbox[src_rank] at slot = my_rank
    R4_S_BRANCH          .spin_wait

.role_c_entry:
    R4_S_WAIT_KMCNT      0                          ; ensure s[32:33] = inbox[my_rank] valid

    ; ========================================================================
    ; Role B & Role C: Spin-wait on inbox[my_rank] at slot = src_rank
    ; Uses disjoint v[12:15] + v5 so Role B's UALoE push stays asynchronous!
    ; ========================================================================
.spin_wait:
    R4_S_MUL_I32         24, 16, 21                 ; s24 = src_rank * msg_bytes
    R4_S_ADD_CO_U32      25, 14, 24                 ; s25 = cur_slot_bytes + src_rank * msg_bytes
    R4_V_ADD_NC_U32_E32  5, 25, 3                   ; v5 = recv_off (RESERVED for DPX fwd!)
    R4_S_ADD_CO_U32      25, 15, 24                 ; s25 = clr_slot_bytes + src_rank * msg_bytes
    R4_V_ADD_NC_U32_E32  6, 25, 3                   ; v6 = clr_off (RESERVED for clr_slot!)

    R4_S_MOV_B32_LIT     38, 0x04000000             ; s38 = spin-timeout guard (~1-2s)

.spin_load:
    G1250_GLOBAL_LOAD_B128_SYS 12, 5, 32, 0         ; load 16B from inbox[my_rank]
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 16, R_IMM(16), 12
    R4_V_CMP_EQ_U32_E32  31, 16
    R4_S_CBRANCH_VCCNZ   .spin_delay
    R4_V_AND_B32_E32     17, 29, 12
    R4_V_CMP_EQ_U32_E32  31, 17
    R4_S_CBRANCH_VCCNZ   .spin_delay

    R4_V_LSHLREV_B32_E32 18, R_IMM(16), 13
    R4_V_CMP_EQ_U32_E32  31, 18
    R4_S_CBRANCH_VCCNZ   .spin_delay
    R4_V_AND_B32_E32     19, 29, 13
    R4_V_CMP_EQ_U32_E32  31, 19
    R4_S_CBRANCH_VCCNZ   .spin_delay

    R4_V_LSHLREV_B32_E32 20, R_IMM(16), 14
    R4_V_CMP_EQ_U32_E32  31, 20
    R4_S_CBRANCH_VCCNZ   .spin_delay
    R4_V_AND_B32_E32     21, 29, 14
    R4_V_CMP_EQ_U32_E32  31, 21
    R4_S_CBRANCH_VCCNZ   .spin_delay

    R4_V_LSHLREV_B32_E32 22, R_IMM(16), 15
    R4_V_CMP_EQ_U32_E32  31, 22
    R4_S_CBRANCH_VCCNZ   .spin_delay
    R4_V_AND_B32_E32     23, 29, 15
    R4_V_CMP_EQ_U32_E32  31, 23
    R4_S_CBRANCH_VCCZ    .got_chunk

.spin_delay:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      38, 38, R_IMM(1)
    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC0    .spin_load
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.got_chunk:
    ; Role B (parity_diff == 0) immediately DPX-forwards v[12:15] to inbox[twin]
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_dpx_fwd
    G1250_GLOBAL_STORE_B128_SYS 5, 12, 34, 0        ; inbox[twin] at slot = src_rank
.skip_dpx_fwd:

    ; Store 8 unpacked F32s (v[16:23]) to L2-resident out_f32
    G1250_GLOBAL_STORE_B128 1, 16, 40, 0
    G1250_GLOBAL_STORE_B128 1, 20, 40, 16

    ; Clear own inbox's clr_slot ((c + 2) % 3) at slot = src_rank -> {0x80008000 x 4}
    R4_V_MOV_B32_LIT     24, 0x80008000
    R4_V_MOV_B32_LIT     25, 0x80008000
    R4_V_MOV_B32_LIT     26, 0x80008000
    R4_V_MOV_B32_LIT     27, 0x80008000
    G1250_GLOBAL_STORE_B128_SYS 6, 24, 32, 0        ; inbox[my_rank] clr_slot

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
