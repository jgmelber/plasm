; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_lamport_ar_2gpu.asm - gfx1250-strict
;   1-Hop Zero-Host-Sync 2-GPU FP32 Lamport AllReduce + Optional Shared Add
;   + Optional Fused mHC Post-Mix (streams in-place update!)
;
; Computes blk[i] = local_in[i] + peer_in[i] + (shared_in ? shared_in[i] : 0)
;   - If hc_post == 0: writes blk[0..4095] to out_ptr
;   - If hc_post != 0: out_ptr is streams[4, 4096]; updates streams in-place:
;       streams[i, d] = post[i] * blk[d] + sum_{j=0..3} comb[j, i] * streams[j, d]
;     Eliminates all 90 k_glm_hc_expand_mix dispatches & barriers per token!
;
; Kernarg (64B):
;   +0x00: u64 out_ptr      (f32[4096] or streams f32[4, 4096])
;   +0x08: u64 local_in     (f32[4096])
;   +0x10: u64 shared_in    (f32[4096] or 0)
;   +0x18: u64 my_inbox     (P2P VA of my 3-slot inbox)
;   +0x20: u64 peer_inbox   (P2P VA of peer's 3-slot inbox)
;   +0x28: u32 cur_slot     (0..2)
;   +0x2C: u32 clr_slot     ((cur_slot + 2) % 3)
;   +0x30: u64 hc_post      (f32[4] or 0 for plain store)
;   +0x38: u64 hc_comb      (f32[16])
; Launch: block_x = 64, grid_x = (4096 / 256) * 64 = 1024, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define LAMP_MEM_MOD 0x003C0000         ; TH_BYPASS(3) | SCOPE_SYS(3)

%macro G1250_GLOBAL_LOAD_B128_SYS 4
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 64, 0, 36, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0..15)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out/streams, s[6:7]=local, s[8:9]=shared, s[10:11]=my_ib
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=peer_ib, s14=cur, s15=clr, s[16:17]=hc_post, s[18:19]=hc_comb
    R4_S_WAIT_KMCNT      0

    ; byte_off = (tgid * 64 + tid) * 16 = (tgid << 10) + (tid << 4)
    R4_S_LSHL_B32        20, 2, R_IMM(10)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    R4_V_ADD_NC_U32_E32  1, 20, 1                   ; v1 = byte_off (0..16368)

    ; Load local_in -> v[4:7], and shared_in -> v[8:11] (or 0 if shared_in == 0)
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0
    R4_S_OR_B32          22, 8, 9
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_shared
    R4_GLOBAL_LOAD_B128  8, 1, 8, 0
    R4_S_BRANCH          .wait_in
.no_shared:
    R4_V_MOV_B32_E32     8,  R_IMM(0)
    R4_V_MOV_B32_E32     9,  R_IMM(0)
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_V_MOV_B32_E32     11, R_IMM(0)
.wait_in:
    R4_S_MOV_B32_LIT     23, 0x80000000             ; -0.0f sentinel
    R4_S_WAIT_LOADCNT    0

    ; Sanitize -0.0f -> +0.0f in v[4:7]
    %assign _k 0
    %rep 4
    R4_V_CMP_NE_U32_E32  23, (4 + _k)
    R4_V_CNDMASK_B32_E32 (4 + _k), R_IMM(0), (4 + _k)
    %assign _k _k + 1
    %endrep

    ; Push v[4:7] to peer_inbox[cur_slot]
    R4_S_LSHL_B32        20, 14, R_IMM(14)          ; cur_slot * 16384
    R4_V_ADD_NC_U32_E32  2, 20, 1
    G1250_GLOBAL_STORE_B128_SYS 2, 4, 12, 0
    R4_S_WAIT_STORECNT   0

    ; Poll my_inbox[cur_slot] until none of 4 dwords == 0x80000000
.poll:
    G1250_GLOBAL_LOAD_B128_SYS 12, 2, 10, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_EQ_U32_E32  23, 12
    R4_S_MOV_B32         21, S_VCC_LO
    R4_V_CMP_EQ_U32_E32  23, 13
    R4_S_OR_B32          21, 21, S_VCC_LO
    R4_V_CMP_EQ_U32_E32  23, 14
    R4_S_OR_B32          21, 21, S_VCC_LO
    R4_V_CMP_EQ_U32_E32  23, 15
    R4_S_OR_B32          21, 21, S_VCC_LO
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .poll

    ; Sum: blk[0..3] = local (v4..7) + peer (v12..15) + shared (v8..11) -> v[4:7]
    %assign _k 0
    %rep 4
    R4_V_ADD_F32_E32     (4 + _k), R_VSRC(4 + _k), (12 + _k)
    R4_V_ADD_F32_E32     (4 + _k), R_VSRC(4 + _k), (8 + _k)
    %assign _k _k + 1
    %endrep

    ; Clear my_inbox[clr_slot] back to 0x80000000 sentinel (in flight while we do mHC!)
    R4_S_LSHL_B32        20, 15, R_IMM(14)
    R4_V_ADD_NC_U32_E32  3, 20, 1
    R4_V_MOV_B32_E32     12, 23
    R4_V_MOV_B32_E32     13, 23
    R4_V_MOV_B32_E32     14, 23
    R4_V_MOV_B32_E32     15, 23
    G1250_GLOBAL_STORE_B128_SYS 3, 12, 10, 0

    ; Check if hc_post != 0 (fused mHC Post-Mix!)
    R4_S_OR_B32          22, 16, 17
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC0    .fused_hc

    ; Plain store blk -> out_ptr
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    R4_GLOBAL_STORE_B32  1, 6, 4, 8
    R4_GLOBAL_STORE_B32  1, 7, 4, 12
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.fused_hc:
    ; Load post[0..3] -> s[24:27], comb[0..15] -> s[28:43]
    R4_S_LOAD_B128       24, 16, 0
    R4_S_LOAD_B128       28, 18, 0
    R4_S_LOAD_B128       32, 18, 16
    R4_S_LOAD_B128       36, 18, 32
    R4_S_LOAD_B128       40, 18, 48

    ; Load old streams[0..3, d..d+3] -> v[16:31]
    R4_S_MOV_B32_LIT     44, 16384                  ; stream stride = 4096 * 4 B
    R4_S_ADD_CO_U32      46, 4,  44                 ; S1
    R4_S_ADD_CO_CI_U32   47, 5,  R_IMM(0)
    R4_S_ADD_CO_U32      48, 46, 44                 ; S2
    R4_S_ADD_CO_CI_U32   49, 47, R_IMM(0)
    R4_S_ADD_CO_U32      50, 48, 44                 ; S3
    R4_S_ADD_CO_CI_U32   51, 49, R_IMM(0)

    R4_GLOBAL_LOAD_B128  16, 1, 4,  0               ; old S0
    R4_GLOBAL_LOAD_B128  20, 1, 46, 0               ; old S1
    R4_GLOBAL_LOAD_B128  24, 1, 48, 0               ; old S2
    R4_GLOBAL_LOAD_B128  28, 1, 50, 0               ; old S3
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0

    ; Compute and store each new stream i=0..3 into v[8..11] -> S[i]
    %assign _i 0
    %rep 4
        %assign _k 0
        %rep 4
        R4_V_MUL_F32_E32     (8 + _k), (24 + _i), (4 + _k)
        R4_V_FMAC_F32_E32    (8 + _k), (28 + _i), (16 + _k)
        R4_V_FMAC_F32_E32    (8 + _k), (32 + _i), (20 + _k)
        R4_V_FMAC_F32_E32    (8 + _k), (36 + _i), (24 + _k)
        R4_V_FMAC_F32_E32    (8 + _k), (40 + _i), (28 + _k)
        %assign _k _k + 1
        %endrep
        %if _i == 0
            %define _SB 4
        %elif _i == 1
            %define _SB 46
        %elif _i == 2
            %define _SB 48
        %else
            %define _SB 50
        %endif
        R4_GLOBAL_STORE_B32  1, 8,  _SB, 0
        R4_GLOBAL_STORE_B32  1, 9,  _SB, 4
        R4_GLOBAL_STORE_B32  1, 10, _SB, 8
        R4_GLOBAL_STORE_B32  1, 11, _SB, 12
        %assign _i _i + 1
    %endrep

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
