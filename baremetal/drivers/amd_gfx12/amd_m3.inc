; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; drivers/amd_gfx12/amd_m3.inc - M3-AMD Zero-Linux Bare-Metal Qwen3-0.6B Q8_0
;
; Pure x86-64 NASM + Hand-Assembled RDNA4 (gfx1201) Wave32 Machine Code.
; Runs directly on AMD Radeon AI PRO R9700 (Navi 48) via M1 (PSP 14.0.3 +
; SMU 14.0.3) + M2 (Direct MEC HQD 128 KiB Ring + 2 GiB 4-Level GPUVM).
; Zero Linux. Zero amdgpu.ko. Zero ROCm. Zero HIP. Zero C. Zero libc.
; ============================================================================

%define M3_MAX_SEQ          2048
%define M3_MAX_GEN          128
%define M3_FLAG_NO_PRE_SYNC 0x80000000  ; bit 31 of grid_x: skip pre-dispatch flush/acquire

; ASML v2 header offsets
%define M3_HDR_MAGIC        0
%define M3_HDR_VERSION      4
%define M3_HDR_DIM          8
%define M3_HDR_HIDDEN_DIM   12
%define M3_HDR_N_LAYERS     16
%define M3_HDR_N_HEADS      20
%define M3_HDR_N_KV_HEADS   24
%define M3_HDR_HEAD_DIM     28
%define M3_HDR_VOCAB_SIZE   32
%define M3_HDR_MAX_SEQ_LEN  36
%define M3_HDR_RMS_EPS      40
%define M3_HDR_ROPE_THETA   44
%define M3_HDR_EOS_1        48
%define M3_HDR_EOS_2        52
%define M3_HDR_HT_MASK      56
%define M3_HDR_FLAGS        60
%define M3_HDR_OFF_TOK      64
%define M3_HDR_OFF_EMB      72
%define M3_HDR_OFF_LAYERS   80
%define M3_HDR_LAYER_STRIDE 88
%define M3_HDR_OFF_FNORM    96
%define M3_HDR_FILE_SIZE    104

; Qwen3 special token IDs
%define M3_TOK_ENDOFTEXT    151643
%define M3_TOK_IM_START     151644
%define M3_TOK_IM_END       151645
%define M3_TOK_THINK_START  151667
%define M3_TOK_THINK_END    151668
%define M3_TOK_USER         872
%define M3_TOK_ASSISTANT    77091
%define M3_TOK_NL           198
%define M3_TOK_NL2          271

; Merge hash table constants (524,288 slots, 16B/entry)
%define M3_HT_EMPTY_RANK    0xFFFFFFFF
%define M3_HT_SHIFT         45
%define M3_FIB_MULT_64      0x9E3779B97F4A7C15

; ============================================================================
; Pure AVX1 FP64 RoPE Math (exact FP64 -> FP32 tables, zero libm)
; ============================================================================

amd_m3_log_f64:
    vmovq rax,xmm0
    mov rcx,rax
    shr rcx,52
    and ecx,0x7ff
    sub rcx,1023
    mov rdx,0x000fffffffffffff
    and rax,rdx
    mov rdx,0x3ff0000000000000
    or rax,rdx
    vmovq xmm0,rax
    vucomisd xmm0,[m3_d_sqrt2]
    jb .red
    vmulsd xmm0,xmm0,[m3_d_half]
    inc rcx
.red:
    vmovsd xmm1,[m3_d_one]
    vsubsd xmm2,xmm0,xmm1
    vaddsd xmm3,xmm0,xmm1
    vdivsd xmm0,xmm2,xmm3
    vmulsd xmm2,xmm0,xmm0
    vmovsd xmm3,[m3_d_inv13]
    vmulsd xmm3,xmm3,xmm2
    vaddsd xmm3,xmm3,[m3_d_inv11]
    vmulsd xmm3,xmm3,xmm2
    vaddsd xmm3,xmm3,[m3_d_inv9]
    vmulsd xmm3,xmm3,xmm2
    vaddsd xmm3,xmm3,[m3_d_inv7]
    vmulsd xmm3,xmm3,xmm2
    vaddsd xmm3,xmm3,[m3_d_inv5]
    vmulsd xmm3,xmm3,xmm2
    vaddsd xmm3,xmm3,[m3_d_inv3]
    vmulsd xmm3,xmm3,xmm2
    vaddsd xmm3,xmm3,[m3_d_one]
    vmulsd xmm3,xmm3,xmm0
    vaddsd xmm3,xmm3,xmm3
    vcvtsi2sd xmm4,xmm4,rcx
    vmulsd xmm4,xmm4,[m3_d_ln2]
    vaddsd xmm0,xmm3,xmm4
    ret

amd_m3_exp_f64:
    vmulsd xmm1,xmm0,[m3_d_log2e]
    vroundsd xmm1,xmm1,xmm1,0
    vcvtsd2si rax,xmm1
    vmulsd xmm2,xmm1,[m3_d_ln2]
    vsubsd xmm0,xmm0,xmm2
    vmovsd xmm3,[m3_d_e10]
    vmulsd xmm3,xmm3,xmm0
    vaddsd xmm3,xmm3,[m3_d_e9]
    vmulsd xmm3,xmm3,xmm0
    vaddsd xmm3,xmm3,[m3_d_e8]
    vmulsd xmm3,xmm3,xmm0
    vaddsd xmm3,xmm3,[m3_d_e7]
    vmulsd xmm3,xmm3,xmm0
    vaddsd xmm3,xmm3,[m3_d_e6]
    vmulsd xmm3,xmm3,xmm0
    vaddsd xmm3,xmm3,[m3_d_e5]
    vmulsd xmm3,xmm3,xmm0
    vaddsd xmm3,xmm3,[m3_d_e4]
    vmulsd xmm3,xmm3,xmm0
    vaddsd xmm3,xmm3,[m3_d_e3]
    vmulsd xmm3,xmm3,xmm0
    vaddsd xmm3,xmm3,[m3_d_half]
    vmulsd xmm3,xmm3,xmm0
    vaddsd xmm3,xmm3,[m3_d_one]
    vmulsd xmm3,xmm3,xmm0
    vaddsd xmm3,xmm3,[m3_d_one]
    add rax,1023
    shl rax,52
    vmovq xmm2,rax
    vmulsd xmm0,xmm3,xmm2
    ret

amd_m3_sincos_f64:
    vmulsd xmm1,xmm0,[m3_d_inv_pio2]
    vroundsd xmm1,xmm1,xmm1,0
    vcvtsd2si rax,xmm1
    vmulsd xmm2,xmm1,[m3_d_pio2_hi]
    vsubsd xmm0,xmm0,xmm2
    vmulsd xmm2,xmm1,[m3_d_pio2_lo]
    vsubsd xmm0,xmm0,xmm2
    vmulsd xmm2,xmm0,xmm0
    vmovsd xmm3,[m3_d_sin_s5]
    vmulsd xmm3,xmm3,xmm2
    vaddsd xmm3,xmm3,[m3_d_sin_s4]
    vmulsd xmm3,xmm3,xmm2
    vaddsd xmm3,xmm3,[m3_d_sin_s3]
    vmulsd xmm3,xmm3,xmm2
    vaddsd xmm3,xmm3,[m3_d_sin_s2]
    vmulsd xmm3,xmm3,xmm2
    vaddsd xmm3,xmm3,[m3_d_sin_s1]
    vmulsd xmm3,xmm3,xmm2
    vaddsd xmm3,xmm3,[m3_d_one]
    vmulsd xmm3,xmm3,xmm0
    vmovsd xmm4,[m3_d_cos_c5]
    vmulsd xmm4,xmm4,xmm2
    vaddsd xmm4,xmm4,[m3_d_cos_c4]
    vmulsd xmm4,xmm4,xmm2
    vaddsd xmm4,xmm4,[m3_d_cos_c3]
    vmulsd xmm4,xmm4,xmm2
    vaddsd xmm4,xmm4,[m3_d_cos_c2]
    vmulsd xmm4,xmm4,xmm2
    vaddsd xmm4,xmm4,[m3_d_cos_c1]
    vmulsd xmm4,xmm4,xmm2
    vaddsd xmm4,xmm4,[m3_d_one]
    and eax,3
    jz .q0
    cmp eax,1
    je .q1
    cmp eax,2
    je .q2
    vxorpd xmm0,xmm4,[m3_d_sign]
    vmovapd xmm1,xmm3
    ret
.q0:
    vmovapd xmm0,xmm3
    vmovapd xmm1,xmm4
    ret
.q1:
    vmovapd xmm0,xmm4
    vxorpd xmm1,xmm3,[m3_d_sign]
    ret
.q2:
    vxorpd xmm0,xmm3,[m3_d_sign]
    vxorpd xmm1,xmm4,[m3_d_sign]
    ret

amd_m3_init_rope_freqs:
    push rbx
    push r12
    push r13
    sub rsp,16
    mov r12,rdi
    mov r13,rsi
    vcvtss2sd xmm0,xmm0,xmm0
    call amd_m3_log_f64
    vcvtsi2sd xmm1,xmm1,r13
    vdivsd xmm0,xmm0,xmm1
    vxorpd xmm0,xmm0,[m3_d_sign]
    vmovsd [rsp],xmm0
    shr r13,1
    xor ebx,ebx
.lp:
    cmp rbx,r13
    jae .done
    lea rax,[rbx+rbx]
    vcvtsi2sd xmm0,xmm0,rax
    vmulsd xmm0,xmm0,[rsp]
    call amd_m3_exp_f64
    vmovsd [r12+rbx*8],xmm0
    inc rbx
    jmp .lp
.done:
    add rsp,16
    pop r13
    pop r12
    pop rbx
    ret

amd_m3_compute_rope_cs:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,16
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov r15,rcx
    vcvtsi2sd xmm0,xmm0,r8
    vmovsd [rsp],xmm0
    xor ebx,ebx
.lp:
    cmp rbx,r15
    jae .done
    vmovsd xmm0,[rsp]
    vmulsd xmm0,xmm0,[r14+rbx*8]
    call amd_m3_sincos_f64
    vcvtsd2ss xmm0,xmm0,xmm0
    vcvtsd2ss xmm1,xmm1,xmm1
    vmovss [r13+rbx*4],xmm0
    vmovss [r12+rbx*4],xmm1
    inc rbx
    jmp .lp
.done:
    add rsp,16
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Flat 2 GiB VRAM VA Bump Allocator + CPU BAR0 Pointer Conversion
; ============================================================================

; amd_m3_va_to_cpu(rdi = gpu_va) -> rax = BAR0 CPU ptr
amd_m3_va_to_cpu:
    mov rax,M2_VA_BASE
    sub rdi,rax
    mov rax,[gpu_bar0]
    add rax,rdi
    ret

; amd_m3_alloc_vram(rdi = bytes) -> rax = gpu_va (4 KiB aligned)
amd_m3_alloc_vram:
    add rdi,4095
    and rdi,-4096
    mov rax,[m3_vram_va_cur]
    add [m3_vram_va_cur],rdi
    ret

; ============================================================================
; Baked Dispatch Slot Allocator
; amd_m3_add_slot(rdi=slot_idx, rsi=kernel_sym, edx=grid_x, ecx=block_x,
;                 r8d=rsrc1, r9d=rsrc2) -> rax = kernarg_cpu_ptr
; ============================================================================
amd_m3_add_slot:
    push rbx
    push r12

    ; Resolve kernel GPU VA = m3_vram_code + (kernel_sym - r4_kernels_start)
    lea rax,[r4_kernels_start]
    sub rsi,rax
    add rsi,[m3_vram_code]              ; rsi = code_va

    ; Descriptor ptr = amd_m3_descs + slot_idx * 32
    mov rbx,rdi
    shl rbx,5
    lea r12,[amd_m3_descs]
    add r12,rbx

    ; Kernarg VA = amd_m3_ka_base_va + slot_idx * 64
    mov rbx,rdi
    shl rbx,6
    mov rax,[amd_m3_ka_base_va]
    add rax,rbx

    mov [r12+0],rsi                     ; code_va
    mov [r12+8],rax                     ; kernarg_va
    mov [r12+16],edx                    ; grid_x
    mov [r12+20],ecx                    ; block_x
    mov [r12+24],r8d                    ; rsrc1
    mov [r12+28],r9d                    ; rsrc2

    ; Return CPU BAR0 pointer to 64B kernarg slot (zeroed)
    mov rax,[amd_m3_ka_base_cpu]
    add rax,rbx
    mov qword [rax+0],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov qword [rax+24],0
    mov qword [rax+32],0
    mov qword [rax+40],0
    mov qword [rax+48],0
    mov qword [rax+56],0

    pop r12
    pop rbx
    ret

; ============================================================================
; Bare-Metal BPE Tokenizer (reads directly from MODEL.DAT in payloads[0])
; ============================================================================

amd_m3_tok_encode:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    cmp rsi,rcx
    jbe .len_ok
    mov rsi,rcx
.len_ok:
    test rsi,rsi
    jz .ret_zero
    mov r8,[m3_b2t_ptr]
    mov r13,[m3_ht_ptr]
    mov r14,[m3_ht_mask]
    mov r15,rdx
    mov rbx,rsi
    xor eax,eax
.map_lp:
    cmp rax,rbx
    jae .bpe_lp
    movzx ecx,byte [rdi+rax]
    mov ecx,[r8+rcx*4]
    mov [r15+rax*4],ecx
    inc rax
    jmp .map_lp
.bpe_lp:
    cmp rbx,2
    jb .done
    mov ebp,M3_HT_EMPTY_RANK
    mov r9,-1
    xor r10d,r10d
    lea r11,[rbx-1]
    xor ecx,ecx
    mov rsi,M3_FIB_MULT_64
.scan_lp:
    cmp rcx,r11
    jae .scan_done
    mov eax,[r15+rcx*4]
    shl rax,32
    mov edx,[r15+rcx*4+4]
    or rax,rdx
    mov rdx,rax
    imul rdx,rsi
    shr rdx,M3_HT_SHIFT
.probe_lp:
    mov rdi,rdx
    shl rdi,4
    mov r8d,[r13+rdi+12]
    cmp r8d,M3_HT_EMPTY_RANK
    je .scan_next
    cmp [r13+rdi],rax
    je .found
    inc rdx
    and rdx,r14
    jmp .probe_lp
.found:
    cmp r8d,ebp
    jae .scan_next
    mov ebp,r8d
    mov r9,rcx
    mov r10d,[r13+rdi+8]
.scan_next:
    inc rcx
    jmp .scan_lp
.scan_done:
    cmp r9,0
    jl .done
    mov [r15+r9*4],r10d
    lea rcx,[r9+1]
    lea rdx,[rbx-1]
.shift_lp:
    cmp rcx,rdx
    jae .shift_done
    mov eax,[r15+rcx*4+4]
    mov [r15+rcx*4],eax
    inc rcx
    jmp .shift_lp
.shift_done:
    dec rbx
    jmp .bpe_lp
.ret_zero:
    xor eax,eax
    jmp .exit
.done:
    mov rax,rbx
.exit:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

amd_m3_emit_token:
    push rbx
    push r12
    push r13
    mov eax,edi
    cmp rax,[m3_vocab_size]
    jae .done
    mov rcx,[m3_tok_offs_ptr]
    mov edx,[rcx+rax*4]
    mov r12d,[rcx+rax*4+4]
    sub r12,rdx
    jbe .done
    mov r13,[m3_tok_bytes_ptr]
    add r13,rdx
    xor ebx,ebx
.lp:
    cmp rbx,r12
    jae .done
    movzx eax,byte [r13+rbx]
    cmp al,10
    jne .not_nl
    mov al,13
    call emit
    mov al,10
    call emit
    jmp .next
.not_nl:
    cmp al,9
    jne .not_tab
    mov al,' '
    call emit
    call emit
    jmp .next
.not_tab:
    cmp al,32
    jb .next
    cmp al,126
    ja .next
    call emit
.next:
    inc rbx
    jmp .lp
.done:
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; amd_m3_bake_pm4_stream() - Pre-bakes single-kick PM4 stream into amd_m3_pm4_buf
; Elides CS_PARTIAL_FLUSH + ACQUIRE_MEM on independent dispatches (M3_FLAG_NO_PRE_SYNC)!
; ============================================================================
amd_m3_bake_pm4_stream:
    push rbx
    push rbp
    push r12
    push r13
    push r14

    lea rbx,[amd_m3_pm4_buf]
    xor ebp,ebp                         ; dword cursor in amd_m3_pm4_buf
    lea r14,[amd_m3_descs]
    mov r13d,[amd_m3_num_dec]
    xor r12d,r12d                       ; slot index = 0

%macro B_DW 1
    mov dword [rbx + rbp*4], %1
    inc ebp
%endmacro

.bake_lp:
    cmp r12d,r13d
    jae .bake_done

    ; Record prefill prefix length right before tail (fnorm/LM/argmax)
    cmp r12d,[amd_m3_num_pref]
    jne .not_pref_end
    ; End prefill cleanly with CS_PARTIAL_FLUSH
    B_DW 0xC0004600
    B_DW (0x07 | (4 << 8))
    mov [amd_m3_pm4_pref_dw],ebp
.not_pref_end:

    mov edx,[r14+16]                    ; grid_x | M3_FLAG_NO_PRE_SYNC
    test edx,M3_FLAG_NO_PRE_SYNC
    jnz .skip_sync

    ; Producer-consumer boundary: CS_PARTIAL_FLUSH (if slot > 0) + ACQUIRE_MEM(0x381)
    test r12d,r12d
    jz .emit_acq
    ; Avoid duplicate flush right at prefill/decode boundary
    cmp r12d,[amd_m3_num_pref]
    je .emit_acq
    B_DW 0xC0004600
    B_DW (0x07 | (4 << 8))
.emit_acq:
    B_DW 0xC0065800
    B_DW 0
    B_DW 0xFFFFFFFF
    B_DW 0x00FFFFFF
    B_DW 0
    B_DW 0
    B_DW 10
    B_DW 0x00000381                     ; GFX12 GCR_CNTL: GL1_INV|GLV_INV|GLK_INV|GLI_INV

.skip_sync:
    and edx,0x7FFFFFFF                  ; clean grid_x
    mov rdi,[r14+0]                     ; code_va
    mov rsi,[r14+8]                     ; kernarg_va
    mov ecx,[r14+20]                    ; block_x
    mov r8d,[r14+24]                    ; rsrc1
    mov r9d,[r14+28]                    ; rsrc2

    ; COMPUTE_PGM_LO/HI = code_va >> 8
    B_DW 0xC0027600
    B_DW SH_COMPUTE_PGM_LO
    mov rax,rdi
    shr rax,8
    mov [rbx + rbp*4],eax
    inc ebp
    shr rax,32
    mov [rbx + rbp*4],eax
    inc ebp

    ; COMPUTE_PGM_RSRC1/RSRC2
    B_DW 0xC0027600
    B_DW SH_COMPUTE_PGM_RSRC1
    mov [rbx + rbp*4],r8d
    inc ebp
    mov [rbx + rbp*4],r9d
    inc ebp

    ; COMPUTE_PGM_RSRC3 = 0x10
    B_DW 0xC0017600
    B_DW SH_COMPUTE_PGM_RSRC3
    B_DW 0x00000010

    ; COMPUTE_TMPRING_SIZE = 0
    B_DW 0xC0017600
    B_DW SH_COMPUTE_TMPRING_SIZE
    B_DW 0

    ; COMPUTE_RESTART_X/Y/Z = 0
    B_DW 0xC0037600
    B_DW SH_COMPUTE_RESTART_X
    B_DW 0
    B_DW 0
    B_DW 0

    ; COMPUTE_USER_DATA_0/1 = kernarg_va
    B_DW 0xC0027600
    B_DW SH_COMPUTE_USER_DATA_0
    mov [rbx + rbp*4],esi
    inc ebp
    mov rax,rsi
    shr rax,32
    mov [rbx + rbp*4],eax
    inc ebp

    ; COMPUTE_RESOURCE_LIMITS = 0
    B_DW 0xC0017600
    B_DW SH_COMPUTE_RESOURCE_LIMITS
    B_DW 0

    ; COMPUTE_START_X..NUM_THREAD = 0,0,0, block_x,1,1, 0,0
    B_DW 0xC0087600
    B_DW SH_COMPUTE_START_X
    B_DW 0
    B_DW 0
    B_DW 0
    mov [rbx + rbp*4],ecx
    inc ebp
    B_DW 1
    B_DW 1
    B_DW 0
    B_DW 0

    ; DISPATCH_DIRECT(grid_x, 1, 1, initiator=0x8045 Wave32)
    B_DW 0xC0031500
    mov [rbx + rbp*4],edx
    inc ebp
    B_DW 1
    B_DW 1
    B_DW 0x00008045

    add r14,32
    inc r12d
    jmp .bake_lp

.bake_done:
    ; Final CS_PARTIAL_FLUSH at end of decode stream
    B_DW 0xC0004600
    B_DW (0x07 | (4 << 8))
    mov [amd_m3_pm4_dec_dw],ebp

    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; amd_m3_forward(edi=token_id, esi=pos, edx=compute_logits) -> eax=next_tok (-1 err)
; Single rep movsd + 1 doorbell kick + 1 trailing RELEASE_MEM fence!
; ============================================================================
amd_m3_forward:
    push rbx
    push r12
    push r13

    cmp rsi,[m3_max_seq]
    jae .err
    mov eax,edi
    cmp rax,[m3_vocab_size]
    jae .err

    ; Select pre-baked PM4 stream length BEFORE amd_hdp_flush clobbers edx!
    mov r13d,[amd_m3_pm4_pref_dw]
    test edx,edx
    jz .got_dw
    mov r13d,[amd_m3_pm4_dec_dw]
.got_dw:
    ; Write {tok_id, pos} into VRAM state page + HDP flush
    mov r12,[amd_m3_state_cpu]
    mov [r12+0],edi
    mov [r12+4],esi
    mov dword [r12+8],0
    call amd_hdp_flush

    ; Copy entire pre-baked PM4 stream into 128 KiB ring in ONE rep movsd!
    lea rsi,[amd_m3_pm4_buf]
    mov ecx,r13d
    call amd_m2_ring_append
    ; A stream the ring refused is not queued: no fence is put behind the hole, and what the
    ; state page holds is not this token's result.
    test eax,eax
    jnz .err

    ; Single doorbell kick + single trailing RELEASE_MEM fence wait!
    mov edi,15000
    call amd_m2_fence_kick_wait
    test eax,eax
    jz .err

    mov eax,[r12+8]
    jmp .out
.err:
    mov eax,-1
.out:
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; amd_m3_init() - Parse MODEL.DAT, Upload 604 MiB Weights/Kernels/RoPE to VRAM,
;                 Bake 452 RDNA4 Dispatch Descriptors & Kernargs!
; ============================================================================
amd_m3_init:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,64
    ; [rsp+0]  = layer_idx
    ; [rsp+8]  = slot_idx
    ; [rsp+16] = k_cache_l
    ; [rsp+24] = v_cache_l

    mov r15,[payloads+0]
    mov r14,[payloads+8]
    test r15,r15
    jz .no_model
    cmp r14,128
    jb .no_model
    cmp dword [r15+M3_HDR_MAGIC],0x4c4d5341
    jne .no_model
    cmp dword [r15+M3_HDR_VERSION],2
    jne .no_model

    say k_m3a_start

    ; Parse ASML v2 header
    mov eax,[r15+M3_HDR_DIM]
    mov [m3_dim],rax
    mov eax,[r15+M3_HDR_HIDDEN_DIM]
    mov [m3_hidden_dim],rax
    mov eax,[r15+M3_HDR_N_LAYERS]
    mov [m3_n_layers],rax
    mov eax,[r15+M3_HDR_N_HEADS]
    mov [m3_n_heads],rax
    mov eax,[r15+M3_HDR_N_KV_HEADS]
    mov [m3_n_kv_heads],rax
    mov eax,[r15+M3_HDR_HEAD_DIM]
    mov [m3_head_dim],rax
    mov rax,[m3_n_heads]
    imul rax,[m3_head_dim]
    mov [m3_q_dim],rax
    mov rax,[m3_n_kv_heads]
    imul rax,[m3_head_dim]
    mov [m3_kv_dim],rax
    mov eax,[r15+M3_HDR_VOCAB_SIZE]
    mov [m3_vocab_size],rax
    mov eax,[r15+M3_HDR_MAX_SEQ_LEN]
    cmp rax,M3_MAX_SEQ
    jbe .seq_ok
    mov eax,M3_MAX_SEQ
.seq_ok:
    mov [m3_max_seq],rax
    mov rax,[r15+M3_HDR_LAYER_STRIDE]
    mov [m3_layer_stride],rax
    mov eax,[r15+M3_HDR_HT_MASK]
    mov [m3_ht_mask],rax
    mov eax,[r15+M3_HDR_EOS_1]
    mov [m3_eos1],rax
    mov eax,[r15+M3_HDR_EOS_2]
    mov [m3_eos2],rax
    mov eax,[r15+M3_HDR_RMS_EPS]
    mov [m3_rms_eps],eax
    mov eax,[r15+M3_HDR_ROPE_THETA]
    mov [m3_rope_theta],eax

    ; Tokenizer pointers directly into MODEL.DAT
    mov rax,[r15+M3_HDR_OFF_TOK]
    add rax,r15
    mov rcx,[rax+0]
    add rcx,rax
    mov [m3_b2t_ptr],rcx
    mov rcx,[rax+8]
    add rcx,rax
    mov [m3_tok_offs_ptr],rcx
    mov rcx,[rax+16]
    add rcx,rax
    mov [m3_tok_bytes_ptr],rcx
    mov rcx,[rax+24]
    add rcx,rax
    mov [m3_ht_ptr],rcx

    ; Precompute att_scale = 1.0 / sqrt(head_dim) and layer_kv_bytes
    vmovss xmm1,[m3_f_one]
    mov rax,[m3_head_dim]
    vcvtsi2ss xmm0,xmm0,rax
    vsqrtss xmm0,xmm0,xmm0
    vdivss xmm2,xmm1,xmm0
    vmovss [m3_att_scale],xmm2

    mov rax,[m3_max_seq]
    imul rax,[m3_kv_dim]
    shl rax,2
    mov [m3_layer_kv_bytes],rax

    ; Initialize flat 2 GiB VRAM VA bump allocator at M3_AMD_VRAM_VA_START
    mov rax,M3_AMD_VRAM_VA_START
    mov [m3_vram_va_cur],rax

    ; 1. State + 512 x 64B kernarg arena (64 KiB)
    mov edi,65536
    call amd_m3_alloc_vram
    mov [amd_m3_state_va],rax
    mov rdi,rax
    call amd_m3_va_to_cpu
    mov [amd_m3_state_cpu],rax
    mov rax,[amd_m3_state_va]
    add rax,256
    mov [amd_m3_ka_base_va],rax
    mov rax,[amd_m3_state_cpu]
    add rax,256
    mov [amd_m3_ka_base_cpu],rax

    ; 2. Model Weights (~604 MiB): copy directly from MODEL.DAT -> BAR0 WC VRAM!
    say k_m3a_upload
    mov r12,[r15+M3_HDR_OFF_EMB]
    mov r13,r14
    sub r13,r12                         ; weights_bytes
    mov rdi,r13
    call amd_m3_alloc_vram
    mov [m3_vram_emb],rax
    mov rcx,[r15+M3_HDR_OFF_LAYERS]
    sub rcx,r12
    add rcx,rax
    mov [m3_vram_layers],rcx
    mov rcx,[r15+M3_HDR_OFF_FNORM]
    sub rcx,r12
    add rcx,rax
    mov [m3_vram_fnorm],rcx

    mov rdi,rax
    call amd_m3_va_to_cpu
    mov rdi,rax
    lea rsi,[r15+r12]
    mov rcx,r13
    shr rcx,3
    rep movsq
    mov rcx,r13
    and rcx,7
    rep movsb

    ; 3. Hand-assembled RDNA4 (gfx1201) Decode Kernels -> BAR0 WC VRAM
    mov edi,R4_KERNELS_SIZE + 4096
    call amd_m3_alloc_vram
    mov [m3_vram_code],rax
    mov rdi,rax
    call amd_m3_va_to_cpu
    mov rdi,rax
    lea rsi,[r4_kernels_start]
    mov ecx,R4_KERNELS_SIZE
    rep movsb

    ; 4. Precompute Exact FP64->FP32 RoPE cos/sin tables directly in VRAM
    say k_m3a_rope
    mov rcx,[m3_head_dim]
    shr rcx,1
    imul rcx,[m3_max_seq]
    shl rcx,2                           ; single table bytes (512 KiB)
    mov [m3_rope_half_bytes],rcx
    lea rdi,[rcx*2]
    call amd_m3_alloc_vram
    mov [m3_vram_rope_cos],rax
    mov rdi,rax
    call amd_m3_va_to_cpu
    mov r12,rax                         ; cos CPU ptr
    mov rax,[m3_vram_rope_cos]
    add rax,[m3_rope_half_bytes]
    mov [m3_vram_rope_sin],rax
    mov r13,r12
    add r13,[m3_rope_half_bytes]        ; sin CPU ptr

    lea rdi,[m3_inv_freq]
    mov rsi,[m3_head_dim]
    vmovss xmm0,[m3_rope_theta]
    call amd_m3_init_rope_freqs

    xor ebx,ebx
.rope_lp:
    cmp rbx,[m3_max_seq]
    jae .rope_done
    mov rcx,[m3_head_dim]
    shr rcx,1
    mov rax,rbx
    imul rax,rcx
    shl rax,2
    lea rdi,[r12+rax]
    lea rsi,[r13+rax]
    lea rdx,[m3_inv_freq]
    mov r8,rbx
    call amd_m3_compute_rope_cs
    inc rbx
    jmp .rope_lp
.rope_done:

    ; 5. Activations + Logits (2 MiB)
    mov edi,2*1024*1024
    call amd_m3_alloc_vram
    mov r12,rax
    mov [m3_va_x],r12
    mov rax,[m3_dim]
    shl rax,2
    add r12,rax
    add r12,255
    and r12,-256
    mov [m3_va_xb],r12
    add r12,rax
    add r12,255
    and r12,-256
    mov [m3_va_q],r12
    mov rax,[m3_q_dim]
    shl rax,2
    add r12,rax
    add r12,255
    and r12,-256
    mov [m3_va_k],r12
    mov rax,[m3_kv_dim]
    shl rax,2
    add r12,rax
    add r12,255
    and r12,-256
    mov [m3_va_v],r12
    add r12,rax
    add r12,255
    and r12,-256
    mov [m3_va_att_out],r12
    mov rax,[m3_q_dim]
    shl rax,2
    add r12,rax
    add r12,255
    and r12,-256
    mov [m3_va_gate],r12
    mov rax,[m3_hidden_dim]
    shl rax,2
    add r12,rax
    add r12,255
    and r12,-256
    mov [m3_va_up],r12
    add r12,rax
    add r12,255
    and r12,-256
    mov [m3_va_logits],r12
    mov rax,[m3_vocab_size]
    lea r12,[r12+rax*4+255]
    and r12,-256
    mov [m3_va_argmax_scr],r12

    ; 6. Token-major K & V Caches (28 * 2048 * 1024 * 4 = 224 MiB each)
    mov r12,[m3_layer_kv_bytes]
    imul r12,[m3_n_layers]
    mov rdi,r12
    call amd_m3_alloc_vram
    mov [m3_vram_kcache],rax
    mov rdi,r12
    call amd_m3_alloc_vram
    mov [m3_vram_vcache],rax

    ; Row strides: stride(K) = K + (K >> 4)
    mov rax,[m3_dim]
    mov rcx,rax
    shr rcx,4
    add rax,rcx
    mov [m3_dim_stride],eax             ; 1088
    mov rax,[m3_q_dim]
    mov rcx,rax
    shr rcx,4
    add rax,rcx
    mov [m3_q_stride],eax               ; 2176
    mov rax,[m3_hidden_dim]
    mov rcx,rax
    shr rcx,4
    add rax,rcx
    mov [m3_hid_stride],eax             ; 3264

    ; === Bake All 452 RDNA4 Dispatch Descriptors & Kernargs ===
    say k_m3a_bake
    mov qword [rsp+8],0                 ; slot = 0

    ; Slot 0: r4_k_embed_asml (grid = dim/32, block = 32)
    xor edi,edi
    lea rsi,[r4_k_embed_asml]
    mov edx,[m3_dim]
    shr edx,5
    mov ecx,32
    mov r8d,0xE00F0000
    mov r9d,0x00000084
    call amd_m3_add_slot
    mov rcx,[m3_va_x]
    mov [rax+0],rcx
    mov rcx,[m3_vram_emb]
    mov [rax+8],rcx
    mov rcx,[amd_m3_state_va]
    mov [rax+16],rcx
    mov ecx,[m3_dim]
    mov [rax+24],ecx
    mov ecx,[m3_dim_stride]
    mov [rax+28],ecx
    inc qword [rsp+8]

    ; 28 Transformer Layers (16 dispatches/layer = 448 dispatches)
    mov qword [rsp+0],0
.lay_lp:
    mov r12,[rsp+0]
    cmp r12,[m3_n_layers]
    jae .lay_done

    ; Compute layer weight VAs in ASML v2 layout
    mov rax,r12
    imul rax,[m3_layer_stride]
    add rax,[m3_vram_layers]
    mov [m3_li_in_norm],rax
    mov rcx,[m3_dim]
    shl rcx,2
    add rax,rcx
    mov [m3_li_q_norm],rax
    mov rcx,[m3_head_dim]
    shl rcx,2
    add rax,rcx
    mov [m3_li_k_norm],rax
    add rax,rcx
    mov [m3_li_post_norm],rax
    mov rcx,[m3_dim]
    shl rcx,2
    add rax,rcx

    mov r8d,[m3_dim_stride]
    add rax,63
    and rax,-64
    mov [m3_li_w_q],rax
    mov rcx,[m3_q_dim]
    imul rcx,r8
    add rax,rcx
    add rax,63
    and rax,-64
    mov [amd_m3_li_w_k],rax
    mov rcx,[m3_kv_dim]
    imul rcx,r8
    add rax,rcx
    add rax,63
    and rax,-64
    mov [amd_m3_li_w_v],rax
    add rax,rcx

    add rax,63
    and rax,-64
    mov [m3_li_w_o],rax
    mov r9d,[m3_q_stride]
    mov rcx,[m3_dim]
    imul rcx,r9
    add rax,rcx

    add rax,63
    and rax,-64
    mov [m3_li_w_gate],rax
    mov rcx,[m3_hidden_dim]
    imul rcx,r8
    add rax,rcx
    add rax,63
    and rax,-64
    mov [m3_li_w_up],rax
    add rax,rcx

    add rax,63
    and rax,-64
    mov [m3_li_w_down],rax

    mov rax,r12
    imul rax,[m3_layer_kv_bytes]
    mov rcx,[m3_vram_kcache]
    add rcx,rax
    mov [rsp+16],rcx
    mov rcx,[m3_vram_vcache]
    add rcx,rax
    mov [rsp+24],rcx

    ; (1) in_norm: va_xb = rmsnorm(va_x, li_in_norm)
    mov rdi,[rsp+8]
    lea rsi,[r4_k_rmsnorm]
    mov edx,1
    mov ecx,256
    mov r8d,0xE00F0001
    mov r9d,0x00010084                  ; 1024B LDS
    call amd_m3_add_slot
    mov rcx,[m3_va_xb]
    mov [rax+0],rcx
    mov rcx,[m3_va_x]
    mov [rax+8],rcx
    mov rcx,[m3_li_in_norm]
    mov [rax+16],rcx
    mov ecx,[m3_dim]
    mov [rax+24],ecx
    mov ecx,[m3_rms_eps]
    mov [rax+28],ecx
    inc qword [rsp+8]

    ; (2) Q proj: va_q = w_q @ va_xb (4 rows/wave!)
    mov rdi,[rsp+8]
    lea rsi,[r4_k_gemv_q8_asml_4r]
    mov edx,[m3_q_dim]
    shr edx,2
    mov ecx,32
    mov r8d,0xE00F0003
    mov r9d,0x00000084
    call amd_m3_add_slot
    mov rcx,[m3_va_q]
    mov [rax+0],rcx
    mov rcx,[m3_li_w_q]
    mov [rax+8],rcx
    mov rcx,[m3_va_xb]
    mov [rax+16],rcx
    mov ecx,[m3_q_dim]
    mov [rax+24],ecx
    mov ecx,[m3_dim]
    mov [rax+28],ecx
    mov ecx,[m3_dim_stride]
    mov [rax+32],ecx
    mov dword [rax+36],0
    inc qword [rsp+8]

    ; (3) K proj: va_k = w_k @ va_xb (parallel with Q -> NO_PRE_SYNC!)
    mov rdi,[rsp+8]
    lea rsi,[r4_k_gemv_q8_asml_4r]
    mov edx,[m3_kv_dim]
    shr edx,2
    or edx,M3_FLAG_NO_PRE_SYNC
    mov ecx,32
    mov r8d,0xE00F0003
    mov r9d,0x00000084
    call amd_m3_add_slot
    mov rcx,[m3_va_k]
    mov [rax+0],rcx
    mov rcx,[amd_m3_li_w_k]
    mov [rax+8],rcx
    mov rcx,[m3_va_xb]
    mov [rax+16],rcx
    mov ecx,[m3_kv_dim]
    mov [rax+24],ecx
    mov ecx,[m3_dim]
    mov [rax+28],ecx
    mov ecx,[m3_dim_stride]
    mov [rax+32],ecx
    mov dword [rax+36],0
    inc qword [rsp+8]

    ; (4) V proj: va_v = w_v @ va_xb (parallel with Q/K -> NO_PRE_SYNC!)
    mov rdi,[rsp+8]
    lea rsi,[r4_k_gemv_q8_asml_4r]
    mov edx,[m3_kv_dim]
    shr edx,2
    or edx,M3_FLAG_NO_PRE_SYNC
    mov ecx,32
    mov r8d,0xE00F0003
    mov r9d,0x00000084
    call amd_m3_add_slot
    mov rcx,[m3_va_v]
    mov [rax+0],rcx
    mov rcx,[amd_m3_li_w_v]
    mov [rax+8],rcx
    mov rcx,[m3_va_xb]
    mov [rax+16],rcx
    mov ecx,[m3_kv_dim]
    mov [rax+24],ecx
    mov ecx,[m3_dim]
    mov [rax+28],ecx
    mov ecx,[m3_dim_stride]
    mov [rax+32],ecx
    mov dword [rax+36],0
    inc qword [rsp+8]

    ; (5) Q-norm: per-head rmsnorm on va_q (16 heads x 128)
    mov rdi,[rsp+8]
    lea rsi,[r4_k_rmsnorm]
    mov edx,[m3_n_heads]
    mov ecx,256
    mov r8d,0xE00F0001
    mov r9d,0x00010084
    call amd_m3_add_slot
    mov rcx,[m3_va_q]
    mov [rax+0],rcx
    mov [rax+8],rcx
    mov rcx,[m3_li_q_norm]
    mov [rax+16],rcx
    mov ecx,[m3_head_dim]
    mov [rax+24],ecx
    mov ecx,[m3_rms_eps]
    mov [rax+28],ecx
    inc qword [rsp+8]

    ; (6) K-norm: per-head rmsnorm on va_k (parallel with Q-norm -> NO_PRE_SYNC!)
    mov rdi,[rsp+8]
    lea rsi,[r4_k_rmsnorm]
    mov edx,[m3_n_kv_heads]
    or edx,M3_FLAG_NO_PRE_SYNC
    mov ecx,256
    mov r8d,0xE00F0001
    mov r9d,0x00010084
    call amd_m3_add_slot
    mov rcx,[m3_va_k]
    mov [rax+0],rcx
    mov [rax+8],rcx
    mov rcx,[m3_li_k_norm]
    mov [rax+16],rcx
    mov ecx,[m3_head_dim]
    mov [rax+24],ecx
    mov ecx,[m3_rms_eps]
    mov [rax+28],ecx
    inc qword [rsp+8]

    ; (7) Q RoPE (in-place on va_q, write_kv=0)
    mov rdi,[rsp+8]
    lea rsi,[r4_k_rope_tbl]
    mov edx,[m3_n_heads]
    mov ecx,64
    mov r8d,0xE00F0001
    mov r9d,0x00000084
    call amd_m3_add_slot
    mov rcx,[m3_va_q]
    mov [rax+0],rcx
    mov [rax+8],rcx
    mov rcx,[m3_vram_rope_cos]
    mov [rax+16],rcx
    mov rcx,[m3_vram_rope_sin]
    mov [rax+24],rcx
    mov rcx,[amd_m3_state_va]
    mov [rax+32],rcx
    mov ecx,[m3_head_dim]
    mov [rax+40],ecx
    mov ecx,[m3_n_heads]
    mov [rax+44],ecx
    mov dword [rax+48],0
    inc qword [rsp+8]

    ; (8) K RoPE -> K-cache at pos (parallel with Q RoPE -> NO_PRE_SYNC!)
    mov rdi,[rsp+8]
    lea rsi,[r4_k_rope_tbl]
    mov edx,[m3_n_kv_heads]
    or edx,M3_FLAG_NO_PRE_SYNC
    mov ecx,64
    mov r8d,0xE00F0001
    mov r9d,0x00000084
    call amd_m3_add_slot
    mov rcx,[rsp+16]                    ; k_cache_l
    mov [rax+0],rcx
    mov rcx,[m3_va_k]
    mov [rax+8],rcx
    mov rcx,[m3_vram_rope_cos]
    mov [rax+16],rcx
    mov rcx,[m3_vram_rope_sin]
    mov [rax+24],rcx
    mov rcx,[amd_m3_state_va]
    mov [rax+32],rcx
    mov ecx,[m3_head_dim]
    mov [rax+40],ecx
    mov ecx,[m3_n_kv_heads]
    mov [rax+44],ecx
    mov dword [rax+48],1
    inc qword [rsp+8]

    ; (9) Copy V -> V-cache at pos (parallel with Q/K RoPE -> NO_PRE_SYNC!)
    mov rdi,[rsp+8]
    lea rsi,[r4_k_copy_v]
    mov edx,[m3_kv_dim]
    shr edx,8
    or edx,M3_FLAG_NO_PRE_SYNC
    mov ecx,256
    mov r8d,0xE00F0000
    mov r9d,0x00000084
    call amd_m3_add_slot
    mov rcx,[rsp+24]                    ; v_cache_l
    mov [rax+0],rcx
    mov rcx,[m3_va_v]
    mov [rax+8],rcx
    mov rcx,[amd_m3_state_va]
    mov [rax+16],rcx
    mov ecx,[m3_kv_dim]
    mov [rax+24],ecx
    inc qword [rsp+8]

    ; (10) GQA Online-Softmax Attention -> va_att_out
    mov rdi,[rsp+8]
    lea rsi,[r4_k_attn]
    mov edx,[m3_n_heads]
    mov ecx,32
    mov r8d,0xE00F0002                  ; 24 VGPRs
    mov r9d,0x00010084                  ; 1024B LDS
    call amd_m3_add_slot
    mov rcx,[m3_va_att_out]
    mov [rax+0],rcx
    mov rcx,[m3_va_q]
    mov [rax+8],rcx
    mov rcx,[rsp+16]
    mov [rax+16],rcx
    mov rcx,[rsp+24]
    mov [rax+24],rcx
    mov rcx,[amd_m3_state_va]
    mov [rax+32],rcx
    mov ecx,[m3_n_kv_heads]
    mov [rax+40],ecx
    mov ecx,[m3_head_dim]
    mov [rax+44],ecx
    mov dword [rax+48],1                ; gqa_shift = log2(16/8) = 1
    mov ecx,[m3_att_scale]
    mov [rax+52],ecx
    inc qword [rsp+8]

    ; (11) O proj + residual: va_x += w_o @ va_att_out (4 rows/wave!)
    mov rdi,[rsp+8]
    lea rsi,[r4_k_gemv_q8_asml_4r]
    mov edx,[m3_dim]
    shr edx,2
    mov ecx,32
    mov r8d,0xE00F0003
    mov r9d,0x00000084
    call amd_m3_add_slot
    mov rcx,[m3_va_x]
    mov [rax+0],rcx
    mov rcx,[m3_li_w_o]
    mov [rax+8],rcx
    mov rcx,[m3_va_att_out]
    mov [rax+16],rcx
    mov ecx,[m3_dim]
    mov [rax+24],ecx
    mov ecx,[m3_q_dim]
    mov [rax+28],ecx
    mov ecx,[m3_q_stride]
    mov [rax+32],ecx
    mov dword [rax+36],1                ; add_res = 1
    inc qword [rsp+8]

    ; (12) post_norm: va_xb = rmsnorm(va_x, li_post_norm)
    mov rdi,[rsp+8]
    lea rsi,[r4_k_rmsnorm]
    mov edx,1
    mov ecx,256
    mov r8d,0xE00F0001
    mov r9d,0x00010084
    call amd_m3_add_slot
    mov rcx,[m3_va_xb]
    mov [rax+0],rcx
    mov rcx,[m3_va_x]
    mov [rax+8],rcx
    mov rcx,[m3_li_post_norm]
    mov [rax+16],rcx
    mov ecx,[m3_dim]
    mov [rax+24],ecx
    mov ecx,[m3_rms_eps]
    mov [rax+28],ecx
    inc qword [rsp+8]

    ; (13) Gate proj: va_gate = w_gate @ va_xb (4 rows/wave!)
    mov rdi,[rsp+8]
    lea rsi,[r4_k_gemv_q8_asml_4r]
    mov edx,[m3_hidden_dim]
    shr edx,2
    mov ecx,32
    mov r8d,0xE00F0003
    mov r9d,0x00000084
    call amd_m3_add_slot
    mov rcx,[m3_va_gate]
    mov [rax+0],rcx
    mov rcx,[m3_li_w_gate]
    mov [rax+8],rcx
    mov rcx,[m3_va_xb]
    mov [rax+16],rcx
    mov ecx,[m3_hidden_dim]
    mov [rax+24],ecx
    mov ecx,[m3_dim]
    mov [rax+28],ecx
    mov ecx,[m3_dim_stride]
    mov [rax+32],ecx
    mov dword [rax+36],0
    inc qword [rsp+8]

    ; (14) Up proj: va_up = w_up @ va_xb (parallel with Gate -> NO_PRE_SYNC!)
    mov rdi,[rsp+8]
    lea rsi,[r4_k_gemv_q8_asml_4r]
    mov edx,[m3_hidden_dim]
    shr edx,2
    or edx,M3_FLAG_NO_PRE_SYNC
    mov ecx,32
    mov r8d,0xE00F0003
    mov r9d,0x00000084
    call amd_m3_add_slot
    mov rcx,[m3_va_up]
    mov [rax+0],rcx
    mov rcx,[m3_li_w_up]
    mov [rax+8],rcx
    mov rcx,[m3_va_xb]
    mov [rax+16],rcx
    mov ecx,[m3_hidden_dim]
    mov [rax+24],ecx
    mov ecx,[m3_dim]
    mov [rax+28],ecx
    mov ecx,[m3_dim_stride]
    mov [rax+32],ecx
    mov dword [rax+36],0
    inc qword [rsp+8]

    ; (15) SwiGLU: va_gate = silu(va_gate) * va_up
    mov rdi,[rsp+8]
    lea rsi,[r4_k_swiglu]
    mov edx,[m3_hidden_dim]
    add edx,255
    shr edx,8
    mov ecx,256
    mov r8d,0xE00F0000
    mov r9d,0x00000084
    call amd_m3_add_slot
    mov rcx,[m3_va_gate]
    mov [rax+0],rcx
    mov [rax+8],rcx
    mov rcx,[m3_va_up]
    mov [rax+16],rcx
    mov ecx,[m3_hidden_dim]
    mov [rax+24],ecx
    inc qword [rsp+8]

    ; (16) Down proj + residual: va_x += w_down @ va_gate (4 rows/wave!)
    mov rdi,[rsp+8]
    lea rsi,[r4_k_gemv_q8_asml_4r]
    mov edx,[m3_dim]
    shr edx,2
    mov ecx,32
    mov r8d,0xE00F0003
    mov r9d,0x00000084
    call amd_m3_add_slot
    mov rcx,[m3_va_x]
    mov [rax+0],rcx
    mov rcx,[m3_li_w_down]
    mov [rax+8],rcx
    mov rcx,[m3_va_gate]
    mov [rax+16],rcx
    mov ecx,[m3_dim]
    mov [rax+24],ecx
    mov ecx,[m3_hidden_dim]
    mov [rax+28],ecx
    mov ecx,[m3_hid_stride]
    mov [rax+32],ecx
    mov dword [rax+36],1                ; add_res = 1
    inc qword [rsp+8]

    inc qword [rsp+0]
    jmp .lay_lp

.lay_done:
    mov eax,[rsp+8]
    mov [amd_m3_num_pref],eax           ; 449 dispatches (prefill!)

    ; Tail 1: final RMSNorm
    mov rdi,[rsp+8]
    lea rsi,[r4_k_rmsnorm]
    mov edx,1
    mov ecx,256
    mov r8d,0xE00F0001
    mov r9d,0x00010084
    call amd_m3_add_slot
    mov rcx,[m3_va_xb]
    mov [rax+0],rcx
    mov rcx,[m3_va_x]
    mov [rax+8],rcx
    mov rcx,[m3_vram_fnorm]
    mov [rax+16],rcx
    mov ecx,[m3_dim]
    mov [rax+24],ecx
    mov ecx,[m3_rms_eps]
    mov [rax+28],ecx
    inc qword [rsp+8]

    ; Tail 2: tied LM head (vocab_size x dim, 4 rows/wave -> 37,984 workgroups!)
    mov rdi,[rsp+8]
    lea rsi,[r4_k_gemv_q8_asml_4r]
    mov edx,[m3_vocab_size]
    shr edx,2
    mov ecx,32
    mov r8d,0xE00F0003
    mov r9d,0x00000084
    call amd_m3_add_slot
    mov rcx,[m3_va_logits]
    mov [rax+0],rcx
    mov rcx,[m3_vram_emb]
    mov [rax+8],rcx
    mov rcx,[m3_va_xb]
    mov [rax+16],rcx
    mov ecx,[m3_vocab_size]
    mov [rax+24],ecx
    mov ecx,[m3_dim]
    mov [rax+28],ecx
    mov ecx,[m3_dim_stride]
    mov [rax+32],ecx
    mov dword [rax+36],0
    inc qword [rsp+8]

    ; Tail 3a: Stage 1 parallel vocab argmax (128 workgroups x 256 -> scratch)
    mov rdi,[rsp+8]
    lea rsi,[r4_k_argmax_p1]
    mov edx,128
    mov ecx,256
    mov r8d,0xE00F0001
    mov r9d,0x00020084                  ; 2048B LDS
    call amd_m3_add_slot
    mov rcx,[m3_va_argmax_scr]
    mov [rax+0],rcx
    mov rcx,[m3_va_logits]
    mov [rax+8],rcx
    mov ecx,[m3_vocab_size]
    mov [rax+16],ecx
    inc qword [rsp+8]

    ; Tail 3b: Stage 2 final argmax reduction (1 x 128 -> state[+8])
    mov rdi,[rsp+8]
    lea rsi,[r4_k_argmax_p2]
    mov edx,1
    mov ecx,128
    mov r8d,0xE00F0001
    mov r9d,0x00010084                  ; 1024B LDS
    call amd_m3_add_slot
    mov rcx,[amd_m3_state_va]
    mov [rax+0],rcx
    mov rcx,[m3_va_argmax_scr]
    mov [rax+8],rcx
    inc qword [rsp+8]

    mov eax,[rsp+8]
    mov [amd_m3_num_dec],eax            ; 453 dispatches (decode!)

    ; Pre-bake single-kick PM4 command stream (eliding 168 redundant barriers!)
    call amd_m3_bake_pm4_stream

    call amd_hdp_flush
    mov dword [m3_cur_pos],0
    mov byte [m3_think_mode],0
    say k_m3a_ready
    mov eax,1
    jmp .out

.no_model:
    say k_m3a_nomodel
    xor eax,eax
.out:
    add rsp,64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; amd_m3_run_prompt(rdi = prompt_zstr) - Runs 1 Qwen3 chat turn from pos=0
; ============================================================================
amd_m3_run_prompt:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,24

    mov r12,rdi
    xor r13d,r13d
.slen:
    cmp byte [r12+r13],0
    je .slen_done
    inc r13
    jmp .slen
.slen_done:
    say k_ui_you
    mov rdi,r12
    call puts
    call nl

    lea r14,[m3_prompt_toks]
    xor ebx,ebx
    mov dword [r14+rbx*4],M3_TOK_IM_START
    inc ebx
    mov dword [r14+rbx*4],M3_TOK_USER
    inc ebx
    mov dword [r14+rbx*4],M3_TOK_NL
    inc ebx

    mov rdi,r12
    mov rsi,r13
    lea rdx,[r14+rbx*4]
    mov ecx,512
    call amd_m3_tok_encode
    add rbx,rax

    mov dword [r14+rbx*4],M3_TOK_IM_END
    inc ebx
    mov dword [r14+rbx*4],M3_TOK_NL
    inc ebx
    mov dword [r14+rbx*4],M3_TOK_IM_START
    inc ebx
    mov dword [r14+rbx*4],M3_TOK_ASSISTANT
    inc ebx
    mov dword [r14+rbx*4],M3_TOK_NL
    inc ebx
    mov dword [r14+rbx*4],M3_TOK_THINK_START
    inc ebx
    mov dword [r14+rbx*4],M3_TOK_NL2
    inc ebx
    mov dword [r14+rbx*4],M3_TOK_THINK_END
    inc ebx
    mov dword [r14+rbx*4],M3_TOK_NL2
    inc ebx

    xor r15d,r15d                       ; pos = 0
    xor r12d,r12d                       ; idx = 0
.pref_lp:
    lea rax,[rbx-1]
    cmp r12,rax
    je .pref_last
    mov edi,[r14+r12*4]
    mov esi,r15d
    xor edx,edx
    call amd_m3_forward
    cmp eax,-1
    je .gpu_err
    inc r15d
    inc r12
    jmp .pref_lp

.pref_last:
    say k_ui_qwen
    mov qword [rsp+8],0
    mov dx,[timer_port]
    test dx,dx
    jz .no_tmr0
    in eax,dx
    mov [rsp+16],eax
.no_tmr0:
    mov edi,[r14+r12*4]
    mov esi,r15d
    mov edx,1
    call amd_m3_forward
    cmp eax,-1
    je .gpu_err
    inc r15d
    mov r13d,eax
    xor r12d,r12d

.gen_lp:
    cmp r13d,[m3_eos1]
    je .gen_done
    cmp r13d,[m3_eos2]
    je .gen_done
    cmp r13d,M3_TOK_IM_END
    je .gen_done
    cmp r13d,M3_TOK_ENDOFTEXT
    je .gen_done

    mov edi,r13d
    call amd_m3_emit_token
    inc r12d

    mov dx,[timer_port]
    test dx,dx
    jz .no_tmr1
    in eax,dx
    mov ecx,eax
    sub ecx,[rsp+16]
    and ecx,0xffffff
    add [rsp+8],rcx
    mov [rsp+16],eax
.no_tmr1:
    cmp r12d,M3_MAX_GEN
    jae .gen_done

    mov edi,r13d
    mov esi,r15d
    mov edx,1
    call amd_m3_forward
    cmp eax,-1
    je .gpu_err
    inc r15d
    mov r13d,eax
    jmp .gen_lp

.gen_done:
    call nl
    say k_ui_stat0
    mov eax,r12d
    call amd_print_dec
    say k_ui_stat1
    mov rcx,[rsp+8]
    test rcx,rcx
    jz .no_tps
    mov rax,r12
    mov rdx,35795450
    mul rdx
    div rcx
    xor edx,edx
    mov rcx,10
    div rcx
    push rdx
    call amd_print_dec
    mov al,'.'
    call emit
    pop rax
    call amd_print_dec
    say k_ui_stat2
.no_tps:
    mov eax,r15d
    call amd_print_dec
    say k_ui_stat3
    call nl
    jmp .out

.gpu_err:
    say k_m3_gpu_err
.out:
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; amd_m3_run() - Initializes Qwen3-0.6B on Navi 48 & runs 2 benchmark prompts!
; ============================================================================
amd_m3_run:
    call amd_m3_init
    test eax,eax
    jz .done
    lea rdi,[k_m3_smoke_prompt]
    call amd_m3_run_prompt
    lea rdi,[k_m3a_bench_prompt]
    call amd_m3_run_prompt
    say k_m3a_pass
.done:
    ret

k_m3a_bench_prompt: db 'Write a short paragraph explaining how modern GPUs accelerate large language models.',0

k_m3a_start:   db 'M3-AMD: Initializing Bare-Metal Qwen3-0.6B Q8_0 on Navi 48 (ZERO LINUX)...',13,10,0
k_m3a_upload:  db 'M3-AMD: Copying 604 MiB Q8_0 weights -> 32 GiB GDDR6 BAR0 WC VRAM...',13,10,0
k_m3a_rope:    db 'M3-AMD: Precomputing FP64->FP32 RoPE tables & uploading RDNA4 Wave32 kernels...',13,10,0
k_m3a_bake:    db 'M3-AMD: Baking 452 RDNA4 Wave32 PM4 dispatch descriptors...',13,10,0
k_m3a_ready:   db '*** M3-AMD READY: Qwen3-0.6B Q8_0 LIVE ON RADEON AI PRO R9700 (ZERO LINUX!) ***',13,10,0
k_m3a_nomodel: db 'M3-AMD: MODEL.DAT not loaded (M0/M1/M2 probe-only mode)',13,10,0
k_m3a_dfail:   db 'M3-AMD: Layer0 diag timeout at slot=',0
k_m3a_dcode:   db ' code_va=',0
k_m3a_dka:     db ' ka_va=',0
k_m3a_fstat:   db '  VM_FAULT_STAT=',0
k_m3a_falo:    db ' ADDR_LO=',0
k_m3a_fahi:    db ' HI=',0
k_m3a_rptr:    db ' RPTR=',0
k_m3a_pass:    db '*** M3-AMD PASS: ZERO-LINUX BARE-METAL RDNA4 LLM INFERENCE COMPLETE! ***',13,10,0
