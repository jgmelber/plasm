; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

%define SYS_fstat           5
%define SYS_getdents64      217
%define O_DIRECTORY         0o200000
%define MAP_PRIVATE         2

%define L3_MAX_TP           8
%define L3_MAX_LAYERS       128
%define L3_MAX_HIDDEN       8192
%define L3_MAX_FFN          65536
%define L3_MAX_VOCAB        262144
%define L3_MAX_HEAD_DIM     256
%define L3_MAX_PATH         4096
%define L3_ARGMAX_WAVES     256
%define L3_ARG_BYTES        64
%define L3_HEAD_DISPATCHES  5
%define L3_BATCH            32

struc Model
    .layers:        resd 1
    .context:       resd 1
    .hidden:        resd 1
    .ffn:           resd 1
    .heads:         resd 1
    .kv_heads:      resd 1
    .head_dim:      resd 1
    .vocab:         resd 1
    .freq_base:     resd 1
    .epsilon:       resd 1
    .gqa_shift:     resd 1
    .kv_dim:        resd 1
    .scale:         resd 1
    .rope_step:     resd 1
    .shards:        resd 1
    .tensors:       resd 1
    .f32_count:     resd 1
    .q8_count:      resd 1
    .embedding:     resq 1
    .output:        resq 1
    .output_norm:   resq 1
    .factors:       resq 1
endstruc

struc Layer
    .attn_norm:     resq 1
    .query:         resq 1
    .key:           resq 1
    .value:         resq 1
    .attn_output:   resq 1
    .ffn_norm:      resq 1
    .gate:          resq 1
    .up:            resq 1
    .down:          resq 1
endstruc

struc Split
    .tp:            resd 1
    .heads:         resd 1
    .kv_heads:      resd 1
    .query:         resd 1
    .kv:            resd 1
    .qkv:           resd 1
    .ffn:           resd 1
    .gate_up:       resd 1
    .vocab:         resd 1
    .last_vocab:    resd 1
    .row_bytes:     resd 1
    .layer_bytes:   resd 1
    .weight_bytes:  resq 1
    .last_bytes:    resq 1
endstruc

struc GpuLayer
    .attn_norm:     resq 1
    .qkv:           resq 1
    .attn_output:   resq 1
    .ffn_norm:      resq 1
    .gate_up:       resq 1
    .down:          resq 1
    .k_cache:       resq 1
    .v_cache:       resq 1
endstruc

struc Dispatch
    .kernel:        resq 1
    .args:          resq 1
    .grid:          resd 1
    .block:         resd 1
    .lds:           resd 1
    .batch_grid:    resd 1
endstruc

struc Block
    .attn_norm:     resb Dispatch_size
    .attn_quant:    resb Dispatch_size
    .qkv:           resb Dispatch_size
    .rope:          resb Dispatch_size
    .attn:          resb Dispatch_size
    .attn_merge:    resb Dispatch_size
    .output_quant:  resb Dispatch_size
    .attn_output:   resb Dispatch_size
    .attn_ar:       resb Dispatch_size
    .ffn_norm:      resb Dispatch_size
    .ffn_quant:     resb Dispatch_size
    .gate_up:       resb Dispatch_size
    .swiglu:        resb Dispatch_size
    .down:          resb Dispatch_size
    .ffn_ar:        resb Dispatch_size
endstruc

struc Rank
    .index:         resd 1
    .first_id:      resd 1
    .rows:          resd 1
    .pad:           resd 1
    .args:          resq 1
    .result:        resq 1
    .residual:      resq 1
    .angles:        resq 1
    .attn_scratch:  resq 1
    .vec:           resq 1
    .wide:          resq 1
    .quant:         resq 1
    .logits:        resq 1
    .partials:      resq 1
    .factors:       resq 1
    .output_norm:   resq 1
    .output:        resq 1
    .layers:        resb L3_MAX_LAYERS * GpuLayer_size
    .commands:      resb L3_BATCH * (Dispatch_size + L3_MAX_LAYERS * Block_size)
    .head:          resb L3_HEAD_DISPATCHES * Dispatch_size
endstruc

%macro say 1
    lea rdi,[%1]
    call kfd_print_str
%endmacro

%macro fail 1
    lea rdi,[%1]
    jmp l3_fail
%endmacro
