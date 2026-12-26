; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ergo/serve/kernels/k_kv_page_copy_ergo.asm
; Host-DRAM KV tier page copy (PLASM_KV_HOST_TIER): moves whole KV pages of
; every layer between the paged FP8 KV pool in VRAM and a per-GPU host arena
; (GTT, kfd_mgpu_alloc_vram(gpu, size, 0xA0000002)). Both directions.
; Target: gfx1250, Wave32. No LDS.
;
; 1 workgroup = 1 wave32 = one (pair, layer). Per layer it copies the K page
; (4096 B), the V page (4096 B) with b128 accesses (every instruction moves 512
; contiguous bytes) and the K/V scale pages (128 B each) with one b64 access
; (lanes 0-15 K, 16-31 V). All 17 loads of a lane are in flight before the
; first store (wide, contiguous host traffic: ~98/105 GB/s GPU<->host measured
; vs ~17 GB/s for scattered 16 B stores).
;
; Device addresses (cb_kv_base / cb_kv_scale_base layout, ergo_batch.asm):
;   K   = kv_base + layer * 2*plane_b + page * 4096,  V = K + plane_b
;   Ks  = sc_base + layer * 2*sc_plane_b + page * 128, Vs = Ks + sc_plane_b
;   (scale page = f32[n_kv=2][16] = 128 B: the stride the writer
;   k_cb_qkv_rope_paged_kv_fp8_ergo and reader k_cb_gqa_mixed_splitkv_fp8_ergo
;   use, (page * n_kv + h) * 64. The plane itself is allocated at 256 B/page,
;   CB_KV_FP8_SC_PLANE_B = pages * 256, so only its first half is ever used.)
; page = pair.dev_full if bit `layer` of full_layer_mask is set (full-attention
; layer, block table bt_full) else pair.dev_swa (SWA layer, bt_swa); a pair
; whose selected page is RADIX_NULL skips that layer (no SWA copy kept).
; Host slot layout (slot_b = n_layers * 8448 B, contiguous per slot):
;   host + slot * slot_b + layer * 8448 + {0: K[4096], 4096: V[4096],
;                                          8192: Ks[128], 8320: Vs[128]}
;
; Kernarg (72 B):
; +0x00: u64 kv_base        cb_kv_base[g]
; +0x08: u64 kv_scale_base  cb_kv_scale_base[g]
; +0x10: u64 host_base      this GPU's host arena (GPU VA of the GTT buffer)
; +0x18: u64 pairs          KvXfer[n_pairs] {u32 dev_full, dev_swa, host_slot, node}
; +0x20: u64 plane_b        K->V plane offset (CB_KV_FP8_PLANE_B)
; +0x28: u32 sc_plane_b     scale K->V plane offset (CB_KV_FP8_SC_PLANE_B, < 2^31)
; +0x2C: u32 slot_b         host bytes per slot (n_layers * 8448)
; +0x30: u64 full_layer_mask bit l = layer l reads/writes dev_full
; +0x38: u32 n_pairs
; +0x3C: u32 layer_shift    log2(n_layers) (Ergo: 6)
; +0x40: u32 dir            0 = page-out (VRAM -> host), 1 = page-in (host -> VRAM)
; +0x44: u32 _pad
;
; Launch: block_x = 32, grid = (n_pairs << layer_shift) workgroups,
;         lds_bytes = 0, vgprs = 80. Page-outs of a step must complete before
;         the page-ins of the same step (and both before the forward): enqueue
;         dir 0 then dir 1 then the forward on one in-order queue (barrier bit).
; ============================================================================
bits 64
%include "gfx1250_ext.inc"

%define WAIT_VA_VDST    G1250_S_WAIT_ALU 0x0f9f
%define S_INL_NEG1      193                         ; inline constant -1

; SGPRs
%define sTG     2
%define sKV     4       ; [4:5]
%define sSC     6       ; [6:7]
%define sHB     8       ; [8:9]
%define sPR     10      ; [10:11]
%define sPLN    12      ; [12:13]
%define sSCP    14
%define sSLB    15
%define sMSK    16      ; [16:17]
%define sNP     18
%define sLSH    19
%define sDIR    20
%define sPAIR   21
%define sLAY    23
%define sPF     24      ; pair: [24]=dev_full [25]=dev_swa [26]=slot [27]=node
%define sT0     28      ; [28:29] temp
%define sPG     30
%define sT1     31
%define sDK     32      ; [32:33] device K base
%define sDV     34      ; [34:35] device V base
%define sT2     36      ; [36:37] temp
%define sDS     40      ; [40:41] device scale base (K; V via vaddr)
%define sHS     44      ; [44:45] host layer base

; VGPRs
%define vLANE   0
%define vOFF    1       ; lane * 16
%define vDSC    2       ; device scale vaddr: (lane & 15) * 8 + (lane >= 16 ? sc_plane_b : 0)
%define vHSC    5       ; host scale vaddr: lane * 8 (+ imm 8192)
%define vT      3
%define vT2     4
%define vK      8       ; v[8:39]  K page (8 x b128)
%define vV      40      ; v[40:71] V page
%define vS      72      ; v[72:73] scale (b64)

GFX1250_KERNEL_DESC 256, 72, 0, 80, 0, 0x80     ; v[0:75] used
times (256 - 64) db 0

    R4_S_MOV_B32         sTG, S_TTMP9                 ; tgid
    R4_S_LOAD_B256       sKV, 0, 0                    ; kv_base, sc_base, host_base, pairs
    R4_S_LOAD_B128       sPLN, 0, 0x20                ; plane_b, sc_plane_b, slot_b
    R4_S_LOAD_B128       sMSK, 0, 0x30                ; mask, n_pairs, layer_shift
    G1250_S_LOAD_B32     sDIR, 0, 0x40                ; dir
    R4_S_WAIT_KMCNT      0

    ; pair = tgid >> layer_shift; layer = tgid - (pair << layer_shift)
    G1250_S_LSHR_B32     sPAIR, sTG, sLSH
    R4_S_CMP_LT_U32      sPAIR, sNP
    R4_S_CBRANCH_SCC1    .pair_ok
    R4_S_ENDPGM
.pair_ok:
    G1250_S_LSHL_B32     sT1, sPAIR, sLSH
    R4_S_SUB_CO_U32      sLAY, sTG, sT1

    ; pair entry (16 B)
    G1250_S_LSHL_B32     sT1, sPAIR, R_IMM(4)
    R4_S_ADD_CO_U32      sPR, sPR, sT1
    G1250_S_ADD_CO_CI_U32 sPR + 1, sPR + 1, R_IMM(0)
    R4_S_LOAD_B128       sPF, sPR, 0
    R4_S_WAIT_KMCNT      0

    ; page = (mask >> layer) & 1 ? dev_full : dev_swa
    G1250_S_LSHR_B64     sT0, sMSK, sLAY
    G1250_S_AND_B32      sT0, sT0, R_IMM(1)
    G1250_S_CMP_LG_U32   sT0, R_IMM(0)
    G1250_S_CSELECT_B32  sPG, sPF, sPF + 1
    G1250_S_CMP_EQ_U32   sPG, S_INL_NEG1
    R4_S_CBRANCH_SCC0    .page_ok
    R4_S_ENDPGM                                       ; RADIX_NULL: layer not kept
.page_ok:

    ; --- device K base = kv_base + layer * (2 * plane_b) + page * 4096 ---
    G1250_S_LSHL_B64     sT2, sPLN, R_IMM(1)          ; s[36:37] = layer_b
    G1250_S_MUL_I32      sDK, sT2, sLAY
    G1250_S_MUL_HI_U32   sDK + 1, sT2, sLAY
    G1250_S_MUL_I32      sT1, sT2 + 1, sLAY
    R4_S_ADD_CO_U32      sDK + 1, sDK + 1, sT1
    G1250_S_ADD_NC_U64   sDK, sDK, sKV
    G1250_S_LSHL_B32     sT0, sPG, R_IMM(12)
    G1250_S_LSHR_B32     sT0 + 1, sPG, R_IMM(20)
    G1250_S_ADD_NC_U64   sDK, sDK, sT0
    G1250_S_ADD_NC_U64   sDV, sDK, sPLN               ; V = K + plane_b

    ; --- device scale base = sc_base + layer * (2 * sc_plane_b) + page * 128 ---
    G1250_S_LSHL_B32     sT1, sSCP, R_IMM(1)
    G1250_S_MUL_I32      sDS, sT1, sLAY
    G1250_S_MUL_HI_U32   sDS + 1, sT1, sLAY
    G1250_S_ADD_NC_U64   sDS, sDS, sSC
    G1250_S_LSHL_B32     sT0, sPG, R_IMM(7)
    G1250_S_LSHR_B32     sT0 + 1, sPG, R_IMM(25)
    G1250_S_ADD_NC_U64   sDS, sDS, sT0

    ; --- host layer base = host_base + slot * slot_b + layer * 8448 ---
    G1250_S_MUL_I32      sHS, sPF + 2, sSLB
    G1250_S_MUL_HI_U32   sHS + 1, sPF + 2, sSLB
    G1250_S_ADD_NC_U64   sHS, sHS, sHB
    G1250_S_MUL_I32      sT0, sLAY, 255, 8448
    G1250_S_MOV_B32      sT0 + 1, R_IMM(0)
    G1250_S_ADD_NC_U64   sHS, sHS, sT0

    ; --- lane offsets ---
    G1250_V_AND_B32_E32  vLANE, R_IMM(31), vLANE
    G1250_V_LSHLREV_B32_E32 vOFF, R_IMM(4), vLANE     ; lane * 16
    G1250_V_LSHRREV_B32_E32 vT, R_IMM(4), vLANE       ; lane >> 4 (0 / 1)
    G1250_V_SUB_NC_U32_E32 vT, R_IMM(0), vT           ; 0 / 0xFFFFFFFF
    G1250_V_AND_B32_E32  vT, sSCP, vT                 ; 0 / sc_plane_b
    G1250_V_AND_B32_E32  vT2, R_IMM(15), vLANE
    G1250_V_LSHLREV_B32_E32 vT2, R_IMM(3), vT2        ; (lane & 15) * 8
    G1250_V_ADD_NC_U32_E32 vDSC, R_VSRC(vT), vT2
    G1250_V_LSHLREV_B32_E32 vHSC, R_IMM(3), vLANE     ; lane * 8
    WAIT_VA_VDST                                      ; VALU-written vaddrs feed VMEM below

    G1250_S_CMP_EQ_U32   sDIR, R_IMM(0)
    R4_S_CBRANCH_SCC0    .page_in

    ; ===================== page-out: VRAM -> host =====================
%assign i 0
%rep 8
    G1250_GLOBAL_LOAD_B128 vK + 4*i, vOFF, sDK, i*512
%assign i i+1
%endrep
%assign i 0
%rep 8
    G1250_GLOBAL_LOAD_B128 vV + 4*i, vOFF, sDV, i*512
%assign i i+1
%endrep
    G1250_GLOBAL_LOAD_B64 vS, vDSC, sDS, 0
    R4_S_WAIT_LOADCNT    0
%assign i 0
%rep 8
    G1250_GLOBAL_STORE_B128 vOFF, vK + 4*i, sHS, i*512
%assign i i+1
%endrep
%assign i 0
%rep 8
    G1250_GLOBAL_STORE_B128 vOFF, vV + 4*i, sHS, 4096 + i*512
%assign i i+1
%endrep
    G1250_GLOBAL_STORE_B64 vHSC, vS, sHS, 8192
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; ===================== page-in: host -> VRAM =====================
.page_in:
%assign i 0
%rep 8
    G1250_GLOBAL_LOAD_B128 vK + 4*i, vOFF, sHS, i*512
%assign i i+1
%endrep
%assign i 0
%rep 8
    G1250_GLOBAL_LOAD_B128 vV + 4*i, vOFF, sHS, 4096 + i*512
%assign i i+1
%endrep
    G1250_GLOBAL_LOAD_B64 vS, vHSC, sHS, 8192
    R4_S_WAIT_LOADCNT    0
%assign i 0
%rep 8
    G1250_GLOBAL_STORE_B128 vOFF, vK + 4*i, sDK, i*512
%assign i i+1
%endrep
%assign i 0
%rep 8
    G1250_GLOBAL_STORE_B128 vOFF, vV + 4*i, sDV, i*512
%assign i i+1
%endrep
    G1250_GLOBAL_STORE_B64 vDSC, vS, sDS, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; Instruction-prefetch guard: 16 KB of s_nop past the end of code.
    times 4096 dd 0xBF800000
