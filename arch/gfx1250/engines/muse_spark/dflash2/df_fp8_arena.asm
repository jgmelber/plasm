; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; df_fp8_arena.asm  FP8 drafter arena: the 31 P4 FP8 drafter slabs in one 2 MiB-aligned BO (bit-exact)
; %included at the end of dflash2_runner.asm. Init code only: df_quant_all_weights calls df_arena_begin /
; df_arena_end around each GPU's 31 P4 FP8 slabs, and df_quant_mat_fp8 asks df_arena_carve first.
;
; ON by default; PLASM_DF_FP8_ARENA=0 (exactly "0") turns it off (A/B switch). Per GPU, when on:
;   - the 31 FP8 weight blocks (fc + 5 layers x 6 GEMMs) are carved from ONE KFD_ALLOC_VRAM_PUBLIC arena BO.
;     Its VA is 2 MiB-aligned and its size a whole number of 2 MiB. Each block sits at a 2 MiB-aligned
;     offset, in allocation order;
;   - their 31 scale vectors come from ONE separate scale BO (64 B-aligned each, in order);
;   - placement is "in place" at the P4 point. S = the GPU's VRAM cursor at P4, E = S + the VA span the 31
;     original slab BOs would take. The arena goes at align2M(S). The scale BO goes right after the arena if
;     that ends <= E, else into the hole [S, align2M(S)) if it fits there. Then the cursor is set to E, so
;     every later BO keeps its VA ("shift 0x0"). If neither layout fits, shift = end - E is logged.
;   Only the W/scale pointers change; the quantisation kernel, its inputs and N/K are unchanged, so the
;   FP8 bytes and every result are bit-identical.
; Why: with one BO per slab (N*K + N*4 bytes = MiB + <=64 KiB, VA at a 64 KiB phase mod 2 MiB) a process
; could land in a SLOW state (+1.5/+3.5 us per FP8 GEMM dispatch on even/odd GPUs, ~+0.1 ms per c4 decode
; step, random per process); with the arena 0 of 6 processes were SLOW vs 3 of 4 controls (REST Phase 3b).
; PLASM_DF_FP8_ARENA=0: one /proc/self/environ read at the first GPU, no log line, and df_quant_mat_fp8
; takes its original path (allocations and enqueues identical to the engine without this file).
; Log, stderr, one line per GPU:
;   "[df] FP8 arena: 31 slabs gpu G arena 0x.. size 0x.. scales 0x.. ssize 0x.. p4 0x.. next 0x.. shift 0x.."
;   "[df] FP8 arena: FALLBACK gpu G slabs N reason R"   (R 1 = arena/scale alloc failed, 2 = VA not the
;   cursor, 3 = arena full, 4 = fewer than 31 slabs carved); the remaining slabs take the original path.
; GpuCtx layout (kfd_mgpu.asm struc GpuCtx): 256 B per GPU, .va_cursor at +0x38; exported as g_gpus.
; ============================================================================

extern g_gpus

%define AR_GPUCTX_SHIFT     8
%define AR_VA_CURSOR        0x38
%define AR_N_SLABS          (1 + DF_N_LAYER * 6)
%define AR_2M               0x200000
%define AR_ENV_CAP          65536
%define AR_SYS_read         0
%define AR_SYS_write        1
%define AR_SYS_close        3
%define AR_SYS_openat       257
%define AR_AT_FDCWD         -100

section .rodata
ar_environ_path:    db '/proc/self/environ',0
ar_key:             db 'PLASM_DF_FP8_ARENA=',0
ar_t_ok:            db '[df] FP8 arena: 31 slabs gpu ',0
ar_t_fb:            db '[df] FP8 arena: FALLBACK gpu ',0
ar_t_arena:         db ' arena 0x',0
ar_t_size:          db ' size 0x',0
ar_t_scales:        db ' scales 0x',0
ar_t_ssize:         db ' ssize 0x',0
ar_t_p4:            db ' p4 0x',0
ar_t_next:          db ' next 0x',0
ar_t_shift:         db ' shift 0x',0
ar_t_slabs:         db ' slabs ',0
ar_t_reason:        db ' reason ',0
ar_hexd:            db '0123456789abcdef'

section .bss
alignb 64
ar_state:           resd 1      ; 0 = not checked, 1 = on, 2 = off
ar_active:          resd 1      ; 1 while the current GPU's arena is open
ar_gpu:             resd 1
ar_count:           resd 1      ; slabs carved for ar_gpu
ar_fail:            resd 1      ; FALLBACK reason (0 = none)
ar_len:             resd 1
ar_w_next:          resq 1
ar_w_end:           resq 1
ar_s_next:          resq 1
ar_s_end:           resq 1
ar_base:            resq 1      ; arena VA
ar_wsz:             resq 1      ; arena bytes (sum of align2M(N*K))
ar_sbase:           resq 1      ; scale BO VA
ar_ssz:             resq 1      ; scale bytes (sum of align64(N*4))
ar_p4:              resq 1      ; S
ar_next:            resq 1      ; cursor after the arena (E when shift = 0)
ar_shift:           resq 1
alignb 64
ar_line:            resb 256
alignb 64
ar_env:             resb AR_ENV_CAP

section .text

; ar_env_init: ar_state = 2 (off) iff PLASM_DF_FP8_ARENA=0, else 1 (on, also when the environ read fails).
; Clobbers rax, rcx, rdx, rsi, rdi, r8, r10, r11.
ar_env_init:
    push r12
    mov dword [ar_state],1
    mov edi,AR_AT_FDCWD
    lea rsi,[ar_environ_path]
    xor edx,edx
    xor r10d,r10d
    mov eax,AR_SYS_openat
    syscall
    test rax,rax
    js .out
    mov r12,rax
    xor r8d,r8d
.rd:
    cmp r8d,AR_ENV_CAP - 2
    jae .rd_done
    mov edi,r12d
    lea rsi,[ar_env]
    add rsi,r8
    mov edx,AR_ENV_CAP - 2
    sub edx,r8d
    mov eax,AR_SYS_read
    syscall
    test rax,rax
    jle .rd_done
    add r8d,eax
    jmp .rd
.rd_done:
    lea rax,[ar_env]
    mov byte [rax + r8],0
    mov byte [rax + r8 + 1],0
    mov edi,r12d
    mov eax,AR_SYS_close
    syscall
    lea rdi,[ar_env]
.entry:
    cmp byte [rdi],0
    je .out
    xor ecx,ecx
    lea rsi,[ar_key]
.cmp:
    mov dl,[rsi + rcx]
    test dl,dl
    jz .hit
    cmp [rdi + rcx],dl
    jne .skip
    inc ecx
    jmp .cmp
.skip:
    cmp byte [rdi],0
    je .next
    inc rdi
    jmp .skip
.next:
    inc rdi
    jmp .entry
.hit:
    cmp byte [rdi + rcx],'0'
    jne .out
    cmp byte [rdi + rcx + 1],0
    jne .out
    mov dword [ar_state],2
.out:
    pop r12
    ret

; ar_acc(r8 = N, r9 = K): r12 += align2M(align64(N*K)), r13 += align64(N*4),
; r14 += align64K(align4K(align64(N*K) + align64(N*4))) (= the original slab's cursor advance). Clobbers rax, rcx.
ar_acc:
    mov rax,r8
    imul rax,r9
    add rax,63
    and rax,~63
    mov rcx,r8
    shl rcx,2
    add rcx,63
    and rcx,~63
    add r13,rcx
    add rcx,rax
    add rcx,4095
    and rcx,-4096
    add rcx,0xFFFF
    and rcx,-0x10000
    add r14,rcx
    add rax,AR_2M - 1
    and rax,-AR_2M
    add r12,rax
    ret

; ar_put(rsi = cstr): append to ar_line. Clobbers rax, rcx, rdx, rsi.
ar_put:
    mov ecx,[ar_len]
    lea rax,[ar_line]
.lp:
    cmp ecx,240
    jae .done
    mov dl,[rsi]
    test dl,dl
    jz .done
    mov [rax + rcx],dl
    inc rsi
    inc ecx
    jmp .lp
.done:
    mov [ar_len],ecx
    ret

; ar_puthex(rax = value): append lowercase hex without leading zeros ("0" for 0). Clobbers rax, rcx, rdx, rsi, r8, r9.
ar_puthex:
    mov r8,rax
    mov r9d,60
.skip0:
    test r9d,r9d
    jz .emit
    mov rax,r8
    mov ecx,r9d
    shr rax,cl
    test eax,0xF
    jnz .emit
    sub r9d,4
    jmp .skip0
.emit:
    mov esi,[ar_len]
    lea rdx,[ar_line]
.e_lp:
    mov rax,r8
    mov ecx,r9d
    shr rax,cl
    and eax,0xF
    lea rcx,[ar_hexd]
    mov al,[rcx + rax]
    cmp esi,240
    jae .e_next
    mov [rdx + rsi],al
    inc esi
.e_next:
    sub r9d,4
    jns .e_lp
    mov [ar_len],esi
    ret

; ar_putdec(eax = 0..99): append decimal. Clobbers rax, rcx, rdx.
ar_putdec:
    mov ecx,[ar_len]
    lea rdx,[ar_line]
    cmp eax,10
    jb .one
    push rbx
    mov ebx,10
    push rdx
    xor edx,edx
    div ebx
    mov ebx,edx
    pop rdx
    add al,'0'
    mov [rdx + rcx],al
    inc ecx
    mov eax,ebx
    pop rbx
.one:
    add al,'0'
    mov [rdx + rcx],al
    inc ecx
    mov [ar_len],ecx
    ret

; df_arena_begin(edi = gpu) -> void. Opens this GPU's arena unless PLASM_DF_FP8_ARENA=0. Preserves rbx, rbp, r12-r15.
df_arena_begin:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov ebx,edi
    mov dword [ar_active],0
    cmp dword [ar_state],0
    jne .chk
    call ar_env_init
.chk:
    cmp dword [ar_state],1
    jne .out
    mov [ar_gpu],ebx
    mov dword [ar_count],0
    mov dword [ar_fail],0
    xor eax,eax
    mov [ar_base],rax
    mov [ar_wsz],rax
    mov [ar_sbase],rax
    mov [ar_ssz],rax
    mov [ar_next],rax
    mov [ar_shift],rax

    ; Sizes of the 31 slabs, in df_quant_all_weights order
    xor r12d,r12d               ; W  = sum align2M(N*K)
    xor r13d,r13d               ; SC = sum align64(N*4)
    xor r14d,r14d               ; O  = original cursor span
    mov r8d,DF_HIDDEN
    mov r9d,[g_df_fc_k_pg]
    call ar_acc
    xor r15d,r15d
.sz_layer:
    cmp r15d,DF_N_LAYER
    jge .sz_done
    mov r8d,DF_CONV_PROJ_OUT
    mov r9d,DF_HIDDEN
    call ar_acc
    mov r8d,[g_df_kv_dim_pg]
    shl r8d,1
    add r8d,[g_df_q_dim_pg]
    mov r9d,DF_HIDDEN
    call ar_acc
    mov r8d,DF_HIDDEN
    mov r9d,[g_df_q_dim_pg]
    call ar_acc
    mov r8d,DF_CONV_PROJ_OUT
    mov r9d,DF_HIDDEN
    call ar_acc
    mov r8d,[g_df_inter_pg]
    shl r8d,1
    mov r9d,DF_HIDDEN
    call ar_acc
    mov r8d,DF_HIDDEN
    mov r9d,[g_df_inter_pg]
    call ar_acc
    inc r15d
    jmp .sz_layer
.sz_done:
    mov [ar_wsz],r12
    mov [ar_ssz],r13

    ; rbp = &g_gpus[g]; r15 = S; r14 = E = S + O
    mov eax,ebx
    shl eax,AR_GPUCTX_SHIFT
    lea rbp,[g_gpus]
    add rbp,rax
    mov r15,[rbp + AR_VA_CURSOR]
    mov [ar_p4],r15
    add r14,r15
    ; rcx = A = align2M(S); r13 -> SCB = scale BO cursor span = align64K(align4K(SC))
    mov rcx,r15
    add rcx,AR_2M - 1
    and rcx,-AR_2M
    add r13,4095
    and r13,-4096
    add r13,0xFFFF
    and r13,-0x10000
    ; layout: scales after the arena if A + W + SCB <= E; else before (hole) if A - S >= SCB; else after + shift
    lea rax,[rcx + r12]
    add rax,r13
    cmp rax,r14
    jbe .after
    mov rax,rcx
    sub rax,r15
    cmp rax,r13
    jae .before
.after:
    mov [rbp + AR_VA_CURSOR],rcx
    push rcx
    mov edi,ebx
    mov rsi,r12
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    pop rcx
    test rax,rax
    jz .f_alloc
    cmp rax,rcx
    jne .f_va
    mov [ar_base],rax
    lea rcx,[rax + r12]         ; expected scale VA
    push rcx
    mov edi,ebx
    mov rsi,[ar_ssz]
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    pop rcx
    test rax,rax
    jz .f_alloc
    cmp rax,rcx
    jne .f_va
    mov [ar_sbase],rax
    jmp .placed
.before:
    push rcx
    mov edi,ebx
    mov rsi,[ar_ssz]
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram    ; at S
    pop rcx
    test rax,rax
    jz .f_alloc
    cmp rax,r15
    jne .f_va
    mov [ar_sbase],rax
    mov [rbp + AR_VA_CURSOR],rcx
    push rcx
    mov edi,ebx
    mov rsi,r12
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram    ; at A
    pop rcx
    test rax,rax
    jz .f_alloc
    cmp rax,rcx
    jne .f_va
    mov [ar_base],rax
.placed:
    ; cursor -> E when everything fits below it (shift 0); else leave it and record the shift
    mov rax,[rbp + AR_VA_CURSOR]
    cmp rax,r14
    ja .shifted
    mov [rbp + AR_VA_CURSOR],r14
    mov [ar_next],r14
    jmp .open
.shifted:
    mov [ar_next],rax
    sub rax,r14
    mov [ar_shift],rax
.open:
    mov rax,[ar_base]
    mov [ar_w_next],rax
    add rax,r12
    mov [ar_w_end],rax
    mov rax,[ar_sbase]
    mov [ar_s_next],rax
    add rax,[ar_ssz]
    mov [ar_s_end],rax
    mov dword [ar_active],1
    jmp .out
.f_alloc:
    mov dword [ar_fail],1       ; cursor left where kfd_mgpu_alloc_vram put it (no VA reuse)
    jmp .out
.f_va:
    mov dword [ar_fail],2
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; df_arena_carve(edi = gpu, rsi = weight bytes, rdx = scale bytes) -> rax = weight VA (2 MiB-aligned) or 0,
; rdx = scale VA. rax = 0: arena closed/off/full, take the original path. Preserves all other registers.
df_arena_carve:
    push rcx
    push r8
    push r9
    push r10
    xor eax,eax
    cmp dword [ar_active],0
    je .zero
    cmp edi,[ar_gpu]
    jne .zero
    mov r8,rsi
    add r8,AR_2M - 1
    and r8,-AR_2M
    mov r9,[ar_w_next]
    lea r10,[r9 + r8]
    cmp r10,[ar_w_end]
    ja .full
    mov rcx,[ar_s_next]
    add rdx,rcx
    cmp rdx,[ar_s_end]
    ja .full
    mov [ar_w_next],r10
    mov [ar_s_next],rdx
    inc dword [ar_count]
    mov rax,r9
    mov rdx,rcx
    jmp .ret
.full:
    mov dword [ar_fail],3
    mov dword [ar_active],0
.zero:
    xor eax,eax
    xor edx,edx
.ret:
    pop r10
    pop r9
    pop r8
    pop rcx
    ret

; df_arena_end(edi = gpu) -> void. Logs this GPU's arena line and closes it. Preserves rbx, rbp, r12-r15.
df_arena_end:
    cmp dword [ar_state],1
    jne .ret
    push rbx
    mov ebx,edi
    mov dword [ar_len],0
    cmp dword [ar_active],0
    je .fb
    cmp dword [ar_count],AR_N_SLABS
    je .ok
    mov dword [ar_fail],4
.fb:
    lea rsi,[ar_t_fb]
    call ar_put
    mov eax,ebx
    call ar_putdec
    lea rsi,[ar_t_slabs]
    call ar_put
    mov eax,[ar_count]
    call ar_putdec
    lea rsi,[ar_t_reason]
    call ar_put
    mov eax,[ar_fail]
    call ar_putdec
    jmp .emit
.ok:
    lea rsi,[ar_t_ok]
    call ar_put
    mov eax,ebx
    call ar_putdec
    lea rsi,[ar_t_arena]
    call ar_put
    mov rax,[ar_base]
    call ar_puthex
    lea rsi,[ar_t_size]
    call ar_put
    mov rax,[ar_wsz]
    call ar_puthex
    lea rsi,[ar_t_scales]
    call ar_put
    mov rax,[ar_sbase]
    call ar_puthex
    lea rsi,[ar_t_ssize]
    call ar_put
    mov rax,[ar_ssz]
    call ar_puthex
    lea rsi,[ar_t_p4]
    call ar_put
    mov rax,[ar_p4]
    call ar_puthex
    lea rsi,[ar_t_next]
    call ar_put
    mov rax,[ar_next]
    call ar_puthex
    lea rsi,[ar_t_shift]
    call ar_put
    mov rax,[ar_shift]
    call ar_puthex
.emit:
    mov ecx,[ar_len]
    lea rsi,[ar_line]
    mov byte [rsi + rcx],10
    lea edx,[rcx + 1]
    mov edi,2
    mov eax,AR_SYS_write
    syscall
    mov dword [ar_active],0
    pop rbx
.ret:
    ret
