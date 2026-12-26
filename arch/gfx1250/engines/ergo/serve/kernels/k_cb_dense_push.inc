; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; k_cb_dense_push.inc - pre-include (nasm -p) that turns a k_cb_dense_* image with a BF16 store epilogue (EPI 0) into
; its push build k_cb_dense_*_push: the output goes to the all-reduce inboxes of the four GPUs, not to Y.
;
; Kernarg +0x18 .. +0x37 (Inbox0..3, unused by the plain images) = where this GPU's partial starts in the inbox of GPU
; 0..3 (the own one included); +0x00 (Y) must be 0, so that the image's store addresses are byte offsets (< 2 GiB).
; Only the final stores have no scalar base (saddr = S_NULL); the split-K partials keep theirs. x + 0.0 turns -0.0
; into +0.0: 0x8000 means "not arrived" in the inbox. s[80:87] are free in these images (sgpr <= 75 in their headers).
%ifndef K_CB_DENSE_PUSH_INC
%define K_CB_DENSE_PUSH_INC
; single-line names are expanded first: the image's two instructions below become the macros of this file
%define G1250_S_LOAD_B32        DGP_S_LOAD_B32
%define G1250_GLOBAL_STORE_B128 DGP_GLOBAL_STORE_B128

%macro DGP_S_LOAD_B32 3-5 S_NULL, 0
%ifndef DGP_BASES
%define DGP_BASES
%if (%2) != 0
%error "the first s_load_b32 does not read the kernarg segment"
%endif
    G1250_ENC_SMEM 0x3, 80, 0, 0x18, S_NULL, M_NV   ; s_load_b256 s[80:87] = Inbox0..3, waited for with this load
%endif
    G1250_ENC_SMEM 0x0, %1, %2, %3, %4, %5
%endmacro

%macro DGP_GLOBAL_STORE_B128 3-5 0, 0
%if (%3) == S_NULL
%if (%4) != 0
%error "unexpected offset in a final store"
%endif
    %assign %%i 0
    %rep 4
    dd (0xCC234000 | (((%2) + %%i) & 0xFF))         ; v_pk_add_bf16 d, d, 0
    dd (0x1A000000 | (R_IMM(0) << 9) | R_VSRC((%2) + %%i))
    %assign %%i %%i + 1
    %endrep
    G1250_S_WAIT_ALU 0x0f9f                         ; va_vdst(0)
    %assign %%i 0
    %rep 4
    G1250_ENC_VGLOBAL 0x1d, 0, %1, %2, (80 + 2 * %%i), 0, (M_SCOPE_SYS | M_TH(3))
    %assign %%i %%i + 1
    %endrep
    G1250_S_WAIT_ALU 0xff83                         ; vm_vsrc(0)
%else
    G1250_ENC_VGLOBAL 0x1d, 0, %1, %2, %3, %4, %5
%endif
%endmacro
%endif
