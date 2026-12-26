; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/muse_spark/serving/test_desc_vram_bt_asm.asm
; Pure-CPU NASM harness assembling the exact cb_desc_vram_upload_fwd routine
; and layout constants from cb_desc_vram_fwd.inc with zero KFD/DRI symbols.
; ============================================================================
bits 64
default rel

%define MS_SPX_TP4
%include "muse_batch_consts.inc"
%include "cb_desc_vram_fwd.inc"

section .bss
global g_n_gpus
global cb_desc_vram_on
global cb_desc_vram
global cb_cur_desc_ptr
global cb_cur_bt_full
global cb_cur_bt_swa
global cb_cur_bt_full_gpu
global cb_cur_bt_swa_gpu

alignb 8
g_n_gpus:           resq 1
cb_desc_vram_on:    resd 1
alignb 8
cb_desc_vram:       resq CB_MAX_GPUS
cb_cur_desc_ptr:    resq CB_MAX_GPUS
cb_cur_bt_full:     resq 1
cb_cur_bt_swa:      resq 1
cb_cur_bt_full_gpu: resq CB_MAX_GPUS
cb_cur_bt_swa_gpu:  resq CB_MAX_GPUS

section .text
global cb_desc_vram_upload_fwd
global cb_desc_vram_layout_info

DEFINE_CB_DESC_VRAM_UPLOAD_FWD

; void cb_desc_vram_layout_info(uint64_t out[8])
cb_desc_vram_layout_info:
    mov     qword [rdi + 0],  CB_DESC_VRAM_SIZE
    mov     qword [rdi + 8],  CB_DESC_BT_FULL_OFF
    mov     qword [rdi + 16], CB_DESC_BT_SWA_OFF
    mov     qword [rdi + 24], CB_DESC_BT_MAX_B
    mov     qword [rdi + 32], CB_SM_TOK_IDS
    mov     qword [rdi + 40], CB_SM_TOK_META
    mov     qword [rdi + 48], CB_SM_ATTN_TILES
    mov     qword [rdi + 56], CB_SM_LM_ROWS
    ret
