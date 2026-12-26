; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; arch/gfx1201/engines/qwen4/dflash2_qwen4.asm - Optional GPU DFlash2 (B=8)
; Speculative Decoding Module for Qwen4-35B-A3B (gfx1201 + gfx1151, QSA_CTX + PF_CHUNK)
;
; Included from main.asm. Opt-in: the default decode path is MTP=3, also when the
; DFlash-2 files are present. DFlash-2 is loaded only when it is asked for:
;   --dflash2 [<dir>]   <dir> holds dflash2_q8_0.bin and dflash2_codebooks.bin. The next
;                       argument is taken as <dir> only if it names an existing directory
;                       and does not start with "--"; otherwise it is left alone (it may
;                       be the prompt) and the default <model-dir>/qwen4-dflash2/ is used.
;   PLASM_DFLASH2=1     environment; the same, from the default directory unless
;                       --dflash2 <dir> names another one.
; --no-dflash2 and PLASM_DFLASH2=0 switch it off and win over both. Other values of
; PLASM_DFLASH2 are ignored. If DFlash-2 is asked for but its files are absent or an
; optional VRAM allocation fails, the engine says so and stays on MTP=3.
;
; Exports (to prefill_qwen4.asm):
;   g_df_enabled, g_pf_df_taps, df_absorb_from
; ============================================================================

global g_df_enabled
global g_pf_df_taps
global df_absorb_from

section .rodata
rel_df_w:       db 'qwen4-dflash2/dflash2_q8_0.bin',0
rel_df_cb:      db 'qwen4-dflash2/dflash2_codebooks.bin',0
s_opt_dflash2:  db '--dflash2',0
s_opt_nodf:     db '--no-dflash2',0
s_env_df:       db 'PLASM_DFLASH2=0',0
s_env_df_on:    db 'PLASM_DFLASH2=1',0
s_env_df_b:     db 'PLASM_DF_B=',0
s_df_w_name:    db '/dflash2_q8_0.bin',0
s_df_cb_name:   db '/dflash2_codebooks.bin',0
m_df_on:        db '[DFlash2] Enabled (GPU drafter + 2-bit exact head_screen)',10,0
%ifdef SERVE_CB
m_df_on_cb:     db '[DFlash2] Enabled (GPU drafter + 2-bit exact head_screen, batched per-slot rings)',10,0
%endif
m_df_unavail:   db '[DFlash2] Requested but not available (files not readable or VRAM allocation failed): using MTP=3',10,0
m_df_b_hdr:     db '  DF_B: ',0
m_df_stats_hdr: db '  DFlash2 steps: ',0
m_df_acc_hdr:   db '  DFlash2 accepts: ',0
m_df_us_d:      db '  draft_us/st: ',0
m_df_us_v:      db '  verify_us/st: ',0
m_df_us_a:      db '  absorb_us/st: ',0

section .bss
align 16
g_df_enabled:       resd 1          ; 1 if GPU DFlash2 loaded & active, 0 = MTP=3 (the default)
g_df_disabled:      resd 1          ; 1 if --no-dflash2 or PLASM_DFLASH2=0 (wins over g_df_requested)
g_df_dir_override:  resq 1          ; optional CLI --dflash2 <dir> pointer
g_df_envp:          resq 1          ; envp of the process (set by _start), read by df_check_env
g_df_weights:       resq 1          ; ~272 MiB DFlash2 Q8_0 weights BO
g_df_state:         resq 1          ; 32 MiB DFlash2 KV ring + scratch + logits BO
g_df_k_ring_cur:    resq 1          ; active slot DFlash2 K ring VA
g_df_v_ring_cur:    resq 1          ; active slot DFlash2 V ring VA
%ifdef SERVE_CB
g_df_cb_rings:      resq 1          ; (Q4_MAX_SLOTS - 1) * 20 MiB per-slot DFlash2 KV rings
g_df_cb_multi:      resd 1          ; 1 if per-slot DFlash2 KV rings allocated
g_df_use_pool_ckpts:resd 1          ; 1 to pick 8 free checkpoints from cb_pool_va in qwen4_verify_b8
df_cb2_pos:         resd 2
df_cb2_rbegin:      resd 2
df_cb2_nabs:        resd 2
df_cb2_ctx:         resq 2
df_cb2_kv_v:        resq 2
df_cb2_state:       resq 2
df_cb2_hist:        resq 2
df_cb2_kring:       resq 2
df_cb2_vring:       resq 2
%endif
g_df_taps:          resq 1          ; 512 KiB VRAM_PUBLIC tap buffer BO (8 x 40960 B)
g_df_extra_slots:   resq 1          ; 128 MiB VRAM_PUBLIC (checkpoint slots 7 and 8)
g_pf_df_taps:       resq 1          ; PF_C * 40960 B VRAM_PUBLIC prefill tail tap buffer
g_df_codebooks:     resq 1          ; 243 MiB host mmap of dflash2_codebooks.bin
g_df_gemv_slot:     resq 1          ; DF_KSLOT_GEMV_Q8_B8 or DF_KSLOT_GEMV_Q4_B8
g_df_requested:     resd 1          ; 1 if --dflash2 [<dir>] or PLASM_DFLASH2=1
g_df_b:             resd 1          ; active draft block size B in 2..16 (default 8, PLASM_DF_B=)
g_df_b_m1:          resd 1          ; B - 1 (number of drafted mask tokens)
g_v_ntok:           resd 1          ; active token count (2..8) for qwen4_verify_b8
g_b8_slots:         resd 8          ; 8 candidate checkpoint slot indices (in 0..8)
g_b8_bases:         resq 8          ; 8 candidate checkpoint base VAs
df_blk_toks:        resd 16         ; [anchor, d0 .. d14]
g_df_steps:         resq 1          ; DFlash2 rounds completed (current request)
g_df_accepts:       resq 1          ; accepted draft tokens (current request)
g_df_draft_ns:      resq 1          ; cumulative draft ns (CLI breakdown)
g_df_verify_ns:     resq 1          ; cumulative verify ns (CLI breakdown)
g_df_absorb_ns:     resq 1          ; cumulative absorb ns (CLI breakdown)
g_df_ts0:           resq 2
g_df_ts1:           resq 2
g_df_ts2:           resq 2
g_df_ts3:           resq 2
g_mask_emb:         resb 8192       ; cached target embedding of <|MASK|> token (248077)
alignb 16
g_pvec:             resd 256        ; SSE2 CandidateSelector scratch
df_statbuf:         resb 144
path_df_w:          resb 512
path_df_cb:         resb 512

section .text

; df_slot_va(ecx = slot_idx in 0..8) -> rax = 64 MiB slot base VA
df_slot_va:
    cmp ecx,ST_N_SLOTS
    jae .extra
    mov eax,ecx
    shl rax,26
    add rax,[g_state]
    ret
.extra:
    mov eax,ecx
    sub eax,ST_N_SLOTS
    shl rax,26
    add rax,[g_df_extra_slots]
    ret

; df_read_file_all(rdi = path, rsi = dst, rdx = len) -> rax = bytes read (or <0)
df_read_file_all:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rsi
    mov r13,rdx
    mov rsi,rdi
    mov edi,AT_FDCWD
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .fail
    mov rbx,rax
    xor r14d,r14d
.rd_lp:
    cmp r14,r13
    jae .rd_done
    mov edi,ebx
    lea rsi,[r12+r14]
    mov rdx,r13
    sub rdx,r14
    cmp rdx,0x40000000
    jbe .rd_go
    mov rdx,0x40000000
.rd_go:
    xor eax,eax                     ; SYS_read
    syscall
    test rax,rax
    jle .rd_done
    add r14,rax
    jmp .rd_lp
.rd_done:
    mov edi,ebx
    mov eax,SYS_close
    syscall
    mov rax,r14
.fail:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; df_concat_path(rdi = dst, rsi = dir, rdx = suffix)
df_concat_path:
    push rdi
.cp1:
    mov al,[rsi]
    test al,al
    jz .cp2
    mov [rdi],al
    inc rsi
    inc rdi
    jmp .cp1
.cp2:
    mov al,[rdx]
    mov [rdi],al
    test al,al
    jz .done
    inc rdx
    inc rdi
    jmp .cp2
.done:
    pop rdi
    ret

; df_check_env: reads "PLASM_DFLASH2=1" (opt in), "PLASM_DFLASH2=0" (off) and "PLASM_DF_B=<N>" from envp
; (g_df_envp, saved by _start), wherever they sit in an environment of any size
df_check_env:
    mov dword [g_df_b],6
    mov dword [g_df_b_m1],5
    mov r8,[g_df_envp]
    test r8,r8
    jz .env_done
.env_lp:
    mov r9,[r8]                     ; next "NAME=value" string, NULL ends envp
    test r9,r9
    jz .env_done
    add r8,8
    mov rdi,r9
    lea rsi,[s_env_df]
    call df_str_eq                  ; preserves r8, r9
    test eax,eax
    jnz .env_set_dis
    mov rdi,r9
    lea rsi,[s_env_df_on]
    call df_str_eq
    test eax,eax
    jnz .env_set_req
    ; Check prefix "PLASM_DF_B=" (11 bytes)
    lea rsi,[s_env_df_b]
    xor edx,edx
.pfx_lp:
    mov al,[rsi+rdx]
    test al,al
    jz .parse_dfb
    cmp al,[r9+rdx]
    jne .env_lp
    inc edx
    jmp .pfx_lp
.parse_dfb:
    lea rdi,[r9+rdx]
    xor eax,eax
.dig_lp:
    movzx edx,byte [rdi]
    sub edx,'0'
    cmp edx,9
    ja .dig_done
    imul eax,eax,10
    add eax,edx
    inc rdi
    jmp .dig_lp
.dig_done:
    cmp eax,2
    jb .env_lp
    cmp eax,16
    jbe .dfb_ok
    mov eax,16
.dfb_ok:
    mov [g_df_b],eax
    dec eax
    mov [g_df_b_m1],eax
    jmp .env_lp
.env_set_dis:
    mov dword [g_df_disabled],1
    jmp .env_lp
.env_set_req:
    mov dword [g_df_requested],1
    jmp .env_lp
.env_done:
    ret

df_str_eq:
.lp:
    mov al,[rdi]
    cmp al,[rsi]
    jne .ne
    test al,al
    jz .eq
    inc rdi
    inc rsi
    jmp .lp
.eq:
    mov eax,1
    ret
.ne:
    xor eax,eax
    ret

; ============================================================================
; df_try_init(): Optional GPU DFlash2 initialization (MUST run before kfd_sync!)
; ============================================================================
df_try_init:
    push rbx
    push r12
    push r13
    push r14
    mov dword [g_df_enabled],0
    call df_check_env
    cmp dword [g_df_disabled],0
    jne .skip                       ; --no-dflash2 / PLASM_DFLASH2=0 win over a request
    cmp dword [g_df_requested],0
    je .skip                        ; not asked for: MTP=3, no file probe, no VRAM

    ; Resolve weights & codebooks paths (--dflash2 <dir>, else <model-dir>/qwen4-dflash2/)
    mov rsi,[g_df_dir_override]
    test rsi,rsi
    jz .use_default_paths
    lea rdi,[path_df_w]
    lea rdx,[s_df_w_name]
    call df_concat_path
    lea rdi,[path_df_cb]
    mov rsi,[g_df_dir_override]
    lea rdx,[s_df_cb_name]
    call df_concat_path
    jmp .check_files
.use_default_paths:
    lea rdi,[path_df_w]
    lea rsi,[rel_df_w]
    call mp_resolve_path
    lea rdi,[path_df_cb]
    lea rsi,[rel_df_cb]
    call mp_resolve_path

.check_files:
    ; Stat weights file
    mov edi,AT_FDCWD
    lea rsi,[path_df_w]
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .unavail
    mov r13,rax
    mov edi,r13d
    lea rsi,[df_statbuf]
    mov eax,SYS_fstat
    syscall
    mov r14,[df_statbuf+48]         ; weights file size
    mov edi,r13d
    mov eax,SYS_close
    syscall
    test r14,r14
    jz .unavail

    ; Open & mmap codebooks in host RAM (243 MiB)
    mov edi,AT_FDCWD
    lea rsi,[path_df_cb]
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .unavail
    mov r13,rax
    mov edi,r13d
    lea rsi,[df_statbuf]
    mov eax,SYS_fstat
    syscall
    mov r12,[df_statbuf+48]
    xor edi,edi
    mov rsi,r12
    mov edx,PROT_READ
    mov r10d,MAP_PRIVATE
    mov r8,r13
    xor r9d,r9d
    mov eax,SYS_mmap
    syscall
    mov rbx,rax
    mov edi,r13d
    mov eax,SYS_close
    syscall
    cmp rbx,-4095
    jae .unavail
    mov [g_df_codebooks],rbx

    ; Allocate VRAM BOs (gracefully bail to MTP=3 if any alloc fails)
    mov rdi,DF_ST_TOTAL_SIZE
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .unavail
    mov [g_df_state],rax
    mov rdx,rax
    add rdx,DF_ST_K_RING
    mov [g_df_k_ring_cur],rdx
    add rdx,DF_RING_HALF_BYTES
    mov [g_df_v_ring_cur],rdx

    mov rdi,0x80000
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .unavail
    mov [g_df_taps],rax

    mov rdi,(2 * ST_SLOT_STRIDE)
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .unavail
    mov [g_df_extra_slots],rax

%ifdef PF_CHUNK
    mov rdi,(PF_C * 40960)
    add rdi,0xFFFF
    and rdi,~0xFFFF
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .unavail
    mov [g_pf_df_taps],rax
%endif

    mov rdi,r14
    add rdi,0xFFFF
    and rdi,~0xFFFF
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .unavail
    mov [g_df_weights],rax

    lea rdi,[path_df_w]
    mov rsi,rax
    mov rdx,r14
    call df_read_file_all
    cmp rax,r14
    jne .unavail

    mov rax,[g_df_weights]
    cmp dword [rax+0x0C],8          ; Q8_0
    je .use_q8
    mov qword [g_df_gemv_slot],DF_KSLOT_GEMV_Q4_B8
    jmp .q_ok
.use_q8:
    mov qword [g_df_gemv_slot],KSLOT_GEMV_Q8_B8_FAST
.q_ok:
%ifdef SERVE_CB
    mov dword [g_df_cb_multi],0
%if Q4_MAX_SLOTS > 1
    mov rdi,((Q4_MAX_SLOTS - 1) * DF_RING_SLOT_BYTES)
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .cb_rings_done
    mov [g_df_cb_rings],rax
    mov dword [g_df_cb_multi],1
.cb_rings_done:
%endif
%endif
    mov dword [g_df_enabled],1
    lea rdi,[m_df_on]
%ifdef SERVE_CB
    cmp dword [g_df_cb_multi],0
    je .print_df_on
    lea rdi,[m_df_on_cb]
.print_df_on:
%endif
    call kfd_print_str
    jmp .skip
.unavail:
    ; Asked for, but a file is not readable or an optional allocation failed: say so, stay on MTP=3
    lea rdi,[m_df_unavail]
    call kfd_print_str
.skip:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; df_post_model_init(): cache <|MASK|> embedding once after qwen4_load_models
df_post_model_init:
    cmp dword [g_df_enabled],0
    je .ret
    mov edi,DF_MASK_TOK_ID
    lea rsi,[g_mask_emb]
    jmp qwen4_embed_token
.ret:
    ret

; ============================================================================
; enq_df_gemv_b8(rdi=y, rsi=W, rdx=x_q8, ecx=M, r8d=K, r9d=barrier)
; Dispatches INT8 WMMA (k_df_q8_wmma_i8, n_tok=8) when g_wmma_i8 != 0.
; ============================================================================
enq_df_gemv_b8:
    cmp dword [g_wmma_i8],0
    je enq_df_gemv_b8_dp4a
    cmp qword [g_df_gemv_slot],KSLOT_GEMV_Q8_B8_FAST
    jne enq_df_gemv_b8_dp4a
    test ecx,63
    jnz enq_df_gemv_b8_dp4a
    test r8d,31
    jnz enq_df_gemv_b8_dp4a
    mov eax,8
    jmp enq_df_wmma_launch
enq_df_gemv_b8_dp4a:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov eax,ecx
    shl eax,2
    mov [r11+0x20],eax
    mov eax,r8d
    shr eax,5
    imul eax,eax,40
    mov [r11+0x24],eax
    mov rdi,[g_code_vram]
    mov rax,[g_df_gemv_slot]
    add rdi,rax
    mov rsi,r11
    cmp rax,KSLOT_GEMV_Q8_B8_FAST
    je .fast_q8
    mov edx,ecx
    shl edx,5
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue
.fast_q8:
    mov edx,ecx
    shl edx,6
    mov ecx,64
    mov r8d,64
    jmp kfd_enqueue

; enq_df_gemv_bN(rdi=y, rsi=W, rdx=x_q8, ecx=M, r8d=K, r9d=barrier)
; Runs INT8 WMMA (k_df_q8_wmma_i8) in one launch for B=4..16 when --wmma-i8 is on,
; else B=8 GEMV for rows 0..7 + optional overlapped 2nd B=8 pass for rows 8..15
enq_df_gemv_bN:
    cmp dword [g_wmma_i8],0
    je enq_df_bn_dp4a
    cmp qword [g_df_gemv_slot],KSLOT_GEMV_Q8_B8_FAST
    jne enq_df_bn_dp4a
    mov eax,[g_df_b]
    cmp eax,4
    jb enq_df_bn_dp4a
    cmp eax,16
    ja enq_df_bn_dp4a
    test ecx,63
    jnz enq_df_bn_dp4a
    test r8d,31
    jnz enq_df_bn_dp4a
enq_df_wmma_launch:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx              ; N (= M)
    mov [r11+0x1C],r8d              ; K
    mov [r11+0x20],eax              ; n_tok (= g_df_b in 4..16)
    mov eax,ecx
    shl eax,2
    mov [r11+0x24],eax              ; y_stride = N * 4
    mov eax,r8d
    shr eax,5
    mov [r11+0x2C],eax              ; blk32_per_split = K / 32 (split_k = 1)
    imul eax,eax,40
    mov [r11+0x28],eax              ; x_stride = (K / 32) * 40
    mov dword [r11+0x30],0          ; split_stride = 0
    mov eax,ecx
    shr eax,6
    mov [r11+0x34],eax              ; n_nb = N / 64
    mov edx,ecx
    shl edx,1                       ; (N / 64) * 128 = N * 2
    mov rdi,[g_code_vram]
    add rdi,KSLOT_DF_Q8_WMMA_I8
    mov rsi,r11
    mov ecx,128
    xor r8d,r8d
    jmp kfd_enqueue
enq_df_bn_dp4a:
    cmp dword [g_df_b],8
    jbe enq_df_gemv_b8_dp4a
    push rdi
    push rsi
    push rdx
    push rcx
    push r8
    call enq_df_gemv_b8_dp4a
    pop r8
    pop rcx
    pop rdx
    pop rsi
    pop rdi
    ; Advance y += 8 * M * 4, x += 8 * (K/32) * 40, barrier = 0 (runs in parallel!)
    mov eax,ecx
    shl eax,5                       ; 8 * M * 4
    add rdi,rax
    mov eax,r8d
    shr eax,5
    imul eax,eax,320                ; 8 * (K/32) * 40
    add rdx,rax
    xor r9d,r9d
    jmp enq_df_gemv_b8_dp4a

; ============================================================================
; df_absorb_from(edi = pos0, esi = n_toks in 1..8, rdx = taps_gpu_va)
; df_absorb_n(edi = pos0, esi = n_toks in 1..8): taps_gpu_va = [g_df_taps]
; ============================================================================
df_absorb_n:
    mov rdx,[g_df_taps]
df_absorb_from:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                    ; pos0
    mov r13d,esi                    ; n_toks (1..8)
    push rdx                        ; [rsp] = taps_gpu_va
    mov rbx,[g_df_state]
    mov r14,[g_df_weights]

    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    ; 0. Quantize n_toks * 10240 floats -> DF_ST_TAPS_Q8
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_TAPS_Q8]
    mov [r9+0x00],rdx
    pop rdx                         ; taps_gpu_va
    mov [r9+0x08],rdx
    mov eax,r13d
    imul eax,eax,10240
    mov [r9+0x10],eax
    mov edx,eax
    mov rdi,[g_code_vram]
    add rdi,DF_KSLOT_QUANT_Q8
    mov rsi,r9
    mov ecx,32
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    ; 1. th = taps @ fc^T ([8, 10240] -> [8, 2048])
    lea rdi,[rbx+DF_ST_TH]
    mov rsi,[r14+0x40]
    add rsi,r14
    lea rdx,[rbx+DF_ST_TAPS_Q8]
    mov ecx,2048
    mov r8d,10240
    mov r9d,1
    call enq_df_gemv_b8

    ; 2. thn = rmsnorm(th, hidden_norm) + Q8_1 -> DF_ST_THN_Q8
    ALLOC_KA r9
    lea rax,[rbx+DF_ST_THN]
    mov [r9+0x00],rax
    lea rax,[rbx+DF_ST_TH]
    mov [r9+0x08],rax
    mov rax,[r14+0x48]
    add rax,r14
    mov [r9+0x10],rax
    lea rax,[rbx+DF_ST_THN_Q8]
    mov [r9+0x18],rax
    mov dword [r9+0x20],8
    mov dword [r9+0x24],DF_RMS_EPS
    ENQ DF_KSLOT_RMSNORM, (8*256), 256, 32, 1

    ; 3. 5 layers: K, V + k_norm + NeoX RoPE -> ring[pos0 .. pos0 + n_toks - 1]
    xor r15d,r15d
.abs_lyr:
    mov rax,[r14+0x60+r15*8]
    add rax,r14
    push rax

    lea rdi,[rbx+DF_ST_K]
    mov rsi,[rax+0x20]
    add rsi,r14
    lea rdx,[rbx+DF_ST_THN_Q8]
    mov ecx,256
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_b8

    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_V]
    mov rsi,[rax+0x28]
    add rsi,r14
    lea rdx,[rbx+DF_ST_THN_Q8]
    mov ecx,256
    mov r8d,2048
    xor r9d,r9d
    call enq_df_gemv_b8

    pop rax
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rdx,[rbx+DF_ST_K]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_V]
    mov [r9+0x10],rdx
    mov rcx,r15
    shl rcx,21
    mov rdx,[g_df_k_ring_cur]
    add rdx,rcx
    mov [r9+0x18],rdx
    mov rdx,[g_df_v_ring_cur]
    add rdx,rcx
    mov [r9+0x20],rdx
    mov qword [r9+0x28],0
    mov rdx,[rax+0x38]
    add rdx,r14
    mov [r9+0x30],rdx
    mov [r9+0x38],r12d
    mov dword [r9+0x3C],1           ; mode = 1 (absorb)
    mov dword [r9+0x40],DF_LOG2_THETA
    mov dword [r9+0x44],0
    mov edx,r13d
    shl edx,8
    mov rdi,[g_code_vram]
    add rdi,DF_KSLOT_QK_ROPE
    mov rsi,r9
    mov ecx,128
    mov r8d,512
    mov r9d,1
    call kfd_enqueue

    inc r15d
    cmp r15d,5
    jl .abs_lyr

    call kfd_sync
    test rax,rax
    js .abs_err

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.abs_err:
    mov rdi,0xE030
    jmp fatal

; ============================================================================
; df_draft_b8(edi = anchor_tok, esi = ring_end)
; Writes df_blk_toks[0..7] = [anchor_tok, d0, d1, d2, d3, d4, d5, d6]
; ============================================================================
df_draft_b8:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                    ; anchor_tok
    mov r13d,esi                    ; ring_end (== blk_pos0)
    mov [df_blk_toks + 0],r12d
    mov rbx,[g_df_state]
    mov r14,[g_df_weights]

    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    ; 1. Stage [anchor_tok, MASK x (B-1)] embeddings into DF_ST_H
    cmp qword [g_lm_w2bit],0
    jne .df_b_ok
    cmp dword [g_df_b],8
    jbe .df_b_ok
    mov dword [g_df_b],8
    mov dword [g_df_b_m1],7
.df_b_ok:
    mov edi,r12d
    lea rsi,[rbx+DF_ST_H]
    call qwen4_embed_token

    mov ecx,1
.cp_mask:
    mov rax,rcx
    shl rax,13
    lea rdi,[rbx+DF_ST_H]
    add rdi,rax
    lea rsi,[g_mask_emb]
    push rcx
    mov ecx,8192/8
    rep movsq
    pop rcx
    inc ecx
    cmp ecx,[g_df_b]
    jb .cp_mask

    ; ring_begin = max(0, ring_end - 2048)
    mov eax,r13d
    sub eax,2048
    jns .rb_ok
    xor eax,eax
.rb_ok:
    push rax                        ; [rsp] = ring_begin

    ; 2. 5 DFlash2 layers
    xor r15d,r15d
.df_lyr:
    mov rax,[r14+0x60+r15*8]
    add rax,r14
    push rax                        ; [rsp] = LayerTable[i], [rsp+8] = ring_begin

    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_X]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_H]
    mov [r9+0x08],rdx
    mov rdx,[rax+0x00]
    add rdx,r14
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_X_Q8]
    mov [r9+0x18],rdx
    mov eax,[g_df_b]
    mov [r9+0x20],eax
    mov dword [r9+0x24],DF_RMS_EPS
    mov rdi,[g_code_vram]
    add rdi,DF_KSLOT_RMSNORM
    mov rsi,r9
    mov edx,eax
    shl edx,8
    mov ecx,256
    mov r8d,32
    mov r9d,1
    test r15d,r15d
    jnz .rms_b1
    mov r9d,2
.rms_b1:
    call kfd_enqueue

    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_DYN]
    mov rsi,[rax+0x10]
    add rsi,r14
    lea rdx,[rbx+DF_ST_X_Q8]
    mov ecx,512
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_bN

    mov rax,[rsp]
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rdx,[rbx+DF_ST_X]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_DYN]
    mov [r9+0x10],rdx
    mov rdx,[rax+0x08]
    add rdx,r14
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov [r9+0x28],rdx
    mov dword [r9+0x30],0
    mov eax,[g_df_b]
    mov [r9+0x34],eax
    mov edx,eax
    shl edx,11
    mov rdi,[g_code_vram]
    add rdi,DF_KSLOT_DYN_CONV
    mov rsi,r9
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_Q]
    mov rsi,[rax+0x18]
    add rsi,r14
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov ecx,2048
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_bN

    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_K]
    mov rsi,[rax+0x20]
    add rsi,r14
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov ecx,256
    mov r8d,2048
    xor r9d,r9d
    call enq_df_gemv_bN

    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_V]
    mov rsi,[rax+0x28]
    add rsi,r14
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov ecx,256
    mov r8d,2048
    xor r9d,r9d
    call enq_df_gemv_bN

    mov rax,[rsp]
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_K]
    mov [r9+0x08],rdx
    mov qword [r9+0x10],0
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov rdx,[rax+0x30]
    add rdx,r14
    mov [r9+0x28],rdx
    mov rdx,[rax+0x38]
    add rdx,r14
    mov [r9+0x30],rdx
    mov [r9+0x38],r13d
    mov dword [r9+0x3C],0
    mov dword [r9+0x40],DF_LOG2_THETA
    mov dword [r9+0x44],0
    mov edx,[g_df_b]
    imul edx,edx,(18*128)
    mov rdi,[g_code_vram]
    add rdi,DF_KSLOT_QK_ROPE
    mov rsi,r9
    mov ecx,128
    mov r8d,512
    mov r9d,1
    call kfd_enqueue

    ; Split-KV S=8 Causal GQA Pass 1 (B*16*8 Wave32s, 0 LDS, 0 barriers!)
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_GQA_PACC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_GQA_PML]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_Q]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+DF_ST_V]
    mov [r9+0x20],rdx
    mov rcx,r15
    shl rcx,21
    mov rdx,[g_df_k_ring_cur]
    add rdx,rcx
    mov [r9+0x28],rdx
    mov rdx,[g_df_v_ring_cur]
    add rdx,rcx
    mov [r9+0x30],rdx
    mov eax,[rsp+8]
    mov [r9+0x38],eax
    mov [r9+0x3C],r13d
    mov edx,[g_df_b]
    shl edx,12                      ; B * 16 * 8 * 32
    mov rdi,[g_code_vram]
    add rdi,DF_KSLOT_CAUSAL_GQA
    mov rsi,r9
    mov ecx,32
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    ; Split-KV S=8 Pass 2 Combine -> DF_ST_ATT_Q8 (B*16 Wave32s, ring_end = 0xFFFFFFFF)
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rdx,[rbx+DF_ST_ATT_Q8]
    mov [r9+0x08],rdx
    mov qword [r9+0x10],0
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    lea rdx,[rbx+DF_ST_GQA_PACC]
    mov [r9+0x28],rdx
    lea rdx,[rbx+DF_ST_GQA_PML]
    mov [r9+0x30],rdx
    mov dword [r9+0x38],0
    mov dword [r9+0x3C],0xFFFFFFFF
    mov edx,[g_df_b]
    shl edx,9                       ; B * 16 * 32
    mov rdi,[g_code_vram]
    add rdi,DF_KSLOT_CAUSAL_GQA
    mov rsi,r9
    mov ecx,32
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_ATTN_OUT]
    mov rsi,[rax+0x40]
    add rsi,r14
    lea rdx,[rbx+DF_ST_ATT_Q8]
    mov ecx,2048
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_bN

    mov rax,[rsp]
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_H2]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_ATTN_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_DYN]
    mov [r9+0x10],rdx
    mov rdx,[rax+0x08]
    add rdx,r14
    mov [r9+0x18],rdx
    lea rdx,[rbx+DF_ST_H]
    mov [r9+0x20],rdx
    mov qword [r9+0x28],0
    mov dword [r9+0x30],1
    mov eax,[g_df_b]
    mov [r9+0x34],eax
    mov edx,eax
    shl edx,11
    mov rdi,[g_code_vram]
    add rdi,DF_KSLOT_DYN_CONV
    mov rsi,r9
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    mov rax,[rsp]
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_X]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_H2]
    mov [r9+0x08],rdx
    mov rdx,[rax+0x48]
    add rdx,r14
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_X_Q8]
    mov [r9+0x18],rdx
    mov eax,[g_df_b]
    mov [r9+0x20],eax
    mov dword [r9+0x24],DF_RMS_EPS
    mov edx,eax
    shl edx,8
    mov rdi,[g_code_vram]
    add rdi,DF_KSLOT_RMSNORM
    mov rsi,r9
    mov ecx,256
    mov r8d,32
    mov r9d,1
    call kfd_enqueue

    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_DYN]
    mov rsi,[rax+0x58]
    add rsi,r14
    lea rdx,[rbx+DF_ST_X_Q8]
    mov ecx,512
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_bN

    mov rax,[rsp]
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rdx,[rbx+DF_ST_X]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_DYN]
    mov [r9+0x10],rdx
    mov rdx,[rax+0x50]
    add rdx,r14
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov [r9+0x28],rdx
    mov dword [r9+0x30],0
    mov eax,[g_df_b]
    mov [r9+0x34],eax
    mov edx,eax
    shl edx,11
    mov rdi,[g_code_vram]
    add rdi,DF_KSLOT_DYN_CONV
    mov rsi,r9
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_GATE]
    mov rsi,[rax+0x60]
    add rsi,r14
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov ecx,6144
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_bN

    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_UP]
    mov rsi,[rax+0x68]
    add rsi,r14
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov ecx,6144
    mov r8d,2048
    xor r9d,r9d
    call enq_df_gemv_bN

    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rdx,[rbx+DF_ST_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_UP]
    mov [r9+0x10],rdx
    mov eax,[g_df_b]
    imul eax,eax,6144
    mov [r9+0x18],eax
    mov dword [r9+0x1C],0
    lea rdx,[rbx+DF_ST_MLP_Q8]
    mov [r9+0x20],rdx
    mov edx,eax
    mov rdi,[g_code_vram]
    add rdi,DF_KSLOT_SWIGLU
    mov rsi,r9
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    mov rax,[rsp]
    lea rdi,[rbx+DF_ST_DOWN]
    mov rsi,[rax+0x70]
    add rsi,r14
    lea rdx,[rbx+DF_ST_MLP_Q8]
    mov ecx,2048
    mov r8d,6144
    mov r9d,1
    call enq_df_gemv_bN

    pop rax
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_H]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_DOWN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_DYN]
    mov [r9+0x10],rdx
    mov rdx,[rax+0x50]
    add rdx,r14
    mov [r9+0x18],rdx
    lea rdx,[rbx+DF_ST_H2]
    mov [r9+0x20],rdx
    mov qword [r9+0x28],0
    mov dword [r9+0x30],1
    mov eax,[g_df_b]
    mov [r9+0x34],eax
    mov edx,eax
    shl edx,11
    mov rdi,[g_code_vram]
    add rdi,DF_KSLOT_DYN_CONV
    mov rsi,r9
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    inc r15d
    cmp r15d,5
    jl .df_lyr

    pop rax                         ; discard ring_begin

    ; 3. Final RMSNorm -> DF_ST_X_Q8
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_X]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_H]
    mov [r9+0x08],rdx
    mov rdx,[r14+0x50]
    add rdx,r14
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_X_Q8]
    mov [r9+0x18],rdx
    mov eax,[g_df_b]
    mov [r9+0x20],eax
    mov dword [r9+0x24],DF_RMS_EPS
    mov edx,eax
    shl edx,8
    mov rdi,[g_code_vram]
    add rdi,DF_KSLOT_RMSNORM
    mov rsi,r9
    mov ecx,256
    mov r8d,32
    mov r9d,1
    call kfd_enqueue

    ; 4. sel_hproj ([B, 256]) AND target LM head (2-bit screen or full Q4_0) IN PARALLEL!
    lea rdi,[rbx+DF_ST_HP]
    mov rsi,[r14+0x58]
    add rsi,r14
    lea rdx,[rbx+DF_ST_X_Q8]
    mov ecx,256
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_bN

    ; Target LM head -> exact Top-16 on mask slots 1 .. B-1
    cmp qword [g_lm_w2bit],0
    je .dr_lm_q4_full
    ; Pass A: rows 0..7 -> mask slots 1..n_lo (n_lo = min(7, B-1))
    mov r10,[g_state]
    ALLOC_KA r9
    lea rdx,[r10+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[r10+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[g_lm_w2bit]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_X_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],Q4_N_VOCAB
    mov dword [r9+0x24],1940
    mov dword [r9+0x28],2560
    mov dword [r9+0x2C],0
    cmp dword [g_wmma_i8],0
    jne .df_hs1_i8
    ENQ KSLOT_HEAD_SCREEN_2BIT, (1940*128), 128, 2048, 0
    jmp .df_hs1_done
.df_hs1_i8:
    ENQ KSLOT_HEAD_SCREEN_2BIT_I8, (1940*128), 128, 2048, 0
.df_hs1_done:

    mov r10,[g_state]
    ALLOC_KA r9
    lea rdx,[r10+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[r10+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    lea rdx,[r10+ACT_HEAD_ROWS]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],1940
    mov dword [r9+0x1C],0
    ENQ KSLOT_HEAD_PICK_4X64, (8*64), 64, 0, 1

    mov eax,[g_df_b_m1]
    cmp eax,7
    jbe .dr_nlo_ok
    mov eax,7
.dr_nlo_ok:
    mov r15d,eax                    ; r15d = n_lo (1..7)
    mov r10,[g_state]
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_TOPK_PVAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX]
    mov [r9+0x08],rdx
    mov rdx,[g_output_w]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_X_Q8 + 2560]
    mov [r9+0x18],rdx
    lea rdx,[r10+ACT_HEAD_ROWS + 1024]
    mov [r9+0x20],rdx
    mov edx,r15d
    shl edx,13                      ; n_lo * 256 * 32
    mov rdi,[g_code_vram]
    add rdi,KSLOT_HEAD_VERIFY_TOP16
    mov rsi,r9
    mov ecx,32
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+HOST_DF_TOPK_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rax+HOST_DF_TOPK_IDX]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_TOPK_PVAL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX]
    mov [r9+0x18],rdx
    mov edx,r15d
    shl edx,8                       ; n_lo * 256
    mov rdi,[g_code_vram]
    add rdi,DF_KSLOT_TOPK16_S2
    mov rsi,r9
    mov ecx,256
    mov r8d,10240
    mov r9d,1
    call kfd_enqueue

    ; Pass B (ONLY when g_df_b > 8): rows 8..B-1 -> mask slots 8..B-1 (n_hi = B - 8)
    mov eax,[g_df_b]
    sub eax,8
    jle .dr_lm_done
    mov r15d,eax                    ; r15d = n_hi (1..8)

    mov r10,[g_state]
    ALLOC_KA r9
    lea rdx,[r10+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[r10+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[g_lm_w2bit]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_X_Q8 + 8*2560]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],Q4_N_VOCAB
    mov dword [r9+0x24],1940
    mov dword [r9+0x28],2560
    mov dword [r9+0x2C],0
    cmp dword [g_wmma_i8],0
    jne .df_hs2_i8
    ENQ KSLOT_HEAD_SCREEN_2BIT, (1940*128), 128, 2048, 1
    jmp .df_hs2_done
.df_hs2_i8:
    ENQ KSLOT_HEAD_SCREEN_2BIT_I8, (1940*128), 128, 2048, 1
.df_hs2_done:

    mov r10,[g_state]
    ALLOC_KA r9
    lea rdx,[r10+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[r10+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    lea rdx,[r10+ACT_HEAD_ROWS]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],1940
    mov dword [r9+0x1C],0
    ENQ KSLOT_HEAD_PICK_4X64, (8*64), 64, 0, 1

    mov r10,[g_state]
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_TOPK_PVAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX]
    mov [r9+0x08],rdx
    mov rdx,[g_output_w]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_X_Q8 + 8*2560]
    mov [r9+0x18],rdx
    lea rdx,[r10+ACT_HEAD_ROWS]
    mov [r9+0x20],rdx
    mov edx,r15d
    shl edx,13                      ; n_hi * 256 * 32
    mov rdi,[g_code_vram]
    add rdi,KSLOT_HEAD_VERIFY_TOP16
    mov rsi,r9
    mov ecx,32
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+HOST_DF_TOPK_VAL + 7*64]
    mov [r9+0x00],rdx
    lea rdx,[rax+HOST_DF_TOPK_IDX + 7*64]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_TOPK_PVAL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX]
    mov [r9+0x18],rdx
    mov edx,r15d
    shl edx,8                       ; n_hi * 256
    mov rdi,[g_code_vram]
    add rdi,DF_KSLOT_TOPK16_S2
    mov rsi,r9
    mov ecx,256
    mov r8d,10240
    mov r9d,1
    call kfd_enqueue
    jmp .dr_lm_done

.dr_lm_q4_full:
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_LOGITS]
    mov [r9+0x00],rdx
    mov rdx,[g_output_w]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_X_Q8]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_VOCAB
    mov dword [r9+0x1C],Q4_N_EMBD
    mov dword [r9+0x20],(Q4_N_VOCAB * 4)
    mov dword [r9+0x24],2560
    ENQ DF_KSLOT_GEMV_Q4_B8, (Q4_N_VOCAB * 32), 32, 0, 0

    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_TOPK_PVAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_LOGITS + (Q4_N_VOCAB * 4)]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_VOCAB
    mov dword [r9+0x1C],0
    ENQ DF_KSLOT_TOPK16_S1, (7 * 64 * 256), 256, 6144, 1

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+HOST_DF_TOPK_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rax+HOST_DF_TOPK_IDX]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_TOPK_PVAL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX]
    mov [r9+0x18],rdx
    ENQ DF_KSLOT_TOPK16_S2, (7 * 256), 256, 10240, 1

.dr_lm_done:

    call kfd_sync
    test rax,rax
    js .dr_err

    ; 5. CPU CandidateSelector Greedy Bigram Walk (SSE2, < 20 us!)
    mov r8,[g_df_codebooks]
    mov r9,r8
    add r9,DF_CB_STRIDE_BYTES
    mov r10,[g_arena]
    lea r11,[r10+HOST_DF_TOPK_IDX]
    add r10,HOST_DF_TOPK_VAL

    xor r15d,r15d
.sel_slot:
    mov eax,r12d
    shl rax,9
    lea rsi,[r8+rax]
    lea rdx,[r15+1]
    shl rdx,10
    lea rdx,[rbx+DF_ST_HP+rdx]
    lea rdi,[g_pvec]
    xor ecx,ecx
    pxor xmm5,xmm5
.pvec_lp:
    movq xmm0,[rsi+rcx*2]
    movdqa xmm1,xmm5
    punpcklwd xmm1,xmm0
    movups xmm2,[rdx+rcx*4]
    mulps xmm1,xmm2
    movaps [rdi+rcx*4],xmm1
    add ecx,4
    cmp ecx,256
    jb .pvec_lp

    mov eax,0xF1000000
    movd xmm6,eax
    xor r14d,r14d
    xor r13d,r13d
.cand_lp:
    mov eax,r15d
    shl eax,4
    add eax,r13d
    mov edx,[r11+rax*4]
    movss xmm4,[r10+rax*4]

    mov rax,rdx
    shl rax,9
    lea rsi,[r9+rax]
    lea rdi,[g_pvec]
    pxor xmm3,xmm3
    xor ecx,ecx
.dot_lp:
    movq xmm0,[rsi+rcx*2]
    movdqa xmm1,xmm5
    punpcklwd xmm1,xmm0
    mulps xmm1,[rdi+rcx*4]
    addps xmm3,xmm1
    add ecx,4
    cmp ecx,256
    jb .dot_lp

    movhlps xmm0,xmm3
    addps xmm3,xmm0
    movaps xmm0,xmm3
    shufps xmm0,xmm0,1
    addss xmm3,xmm0
    addss xmm3,xmm4

    ucomiss xmm3,xmm6
    jbe .not_best
    movss xmm6,xmm3
    mov r14d,edx
.not_best:
    inc r13d
    cmp r13d,16
    jb .cand_lp

    mov [df_blk_toks + 4 + r15*4],r14d
    mov r12d,r14d
    inc r15d
    cmp r15d,[g_df_b_m1]
    jb .sel_slot

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.dr_err:
    mov rdi,0xE031
    jmp fatal

; ============================================================================
; B=8 GEMV & HC Mix Helpers for qwen4_verify_b8 (always B=8, independent of cb_pad_b)
; ============================================================================
df_gemv_q4_0_b8:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    cmp dword [g_wmma_i8],0
    je .q4_def
    test ecx,63
    jnz .q4_def
    test r8d,127
    jnz .q4_def
    mov dword [r11+0x28],8
    mov edx,ecx
    shl edx,1
    mov rdi,[g_code_vram]
    add rdi,KSLOT_Q4_0_WMMA_B16_I8
    mov rsi,r11
    mov ecx,128
    mov r8d,2560
    jmp kfd_enqueue
.q4_def:
    cmp r8d,512
    je .k512
    cmp r8d,2048
    jae .fast
    mov edx,ecx
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q4_0_B8
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue
.k512:
    mov edx,ecx
    add edx,1
    shr edx,1
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q4_0_B8_K512
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue
.fast:
    mov edx,ecx
    shl edx,6
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q4_0_B8_FAST
    mov rsi,r11
    mov ecx,64
    mov r8d,64
    jmp kfd_enqueue

df_gemv_q8_b8:
    cmp dword [g_wmma_i8],0
    je .q8_def
    test ecx,63
    jnz .q8_def
    test r8d,31
    jnz .q8_def
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov dword [r11+0x20],8
    mov [r11+0x24],eax
    mov [r11+0x28],r10d
    mov edx,r8d
    shr edx,5
    mov [r11+0x2C],edx
    mov dword [r11+0x30],0
    mov edx,ecx
    shr edx,6
    mov [r11+0x34],edx
    mov edx,ecx
    shl edx,1
    mov rdi,[g_code_vram]
    add rdi,KSLOT_DF_Q8_WMMA_I8
    mov rsi,r11
    mov ecx,128
    xor r8d,r8d
    jmp kfd_enqueue
.q8_def:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    cmp r8d,8192
    je .k8192
    cmp r8d,256
    je .k256
    mov edx,ecx
    shl edx,6
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q8_B8_FAST
    mov rsi,r11
    mov ecx,64
    mov r8d,64
    jmp kfd_enqueue
.k256:
    mov edx,ecx
    add edx,3
    shr edx,2
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q8_B8_K256
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue
.k8192:
    mov edx,ecx
    shl edx,8
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q8_B8_K8192
    mov rsi,r11
    mov ecx,256
    mov r8d,256
    jmp kfd_enqueue

df_gemv_bf16_b8:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    test r8d,1023
    jnz .slow
    mov edx,ecx
    shl edx,7
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_BF16_B8_FAST
    mov rsi,r11
    mov ecx,128
    mov r8d,128
    jmp kfd_enqueue
.slow:
    mov edx,ecx
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_BF16_B8
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

df_gemv_f32_b8:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov edx,ecx
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_F32_B8
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

df_hc_mix_b8:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov r15d,ecx
    mov rbx,[g_state]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov [r9+0x10],r12
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (8*4*256), 256, 1024, 1
    jmp df_hc_mix_b8_common

df_hc_mix_b8_after_norm:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r13,rsi
    mov r14,rdx
    mov r15d,ecx
    mov rbx,[g_state]
df_hc_mix_b8_common:
    lea rdi,[rbx+ACT_HC_LO_INJ]
    mov rsi,r13
    lea rdx,[rbx+ACT_XN_Q8]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    mov r9d,1
    mov eax,2048
    mov r10d,10240
    call df_gemv_q8_b8

    ; Fused Scale-SiLU + HC Up + Pre-Mix + Q8_1 (reads ACT_HC_LO_INJ directly!)
%ifndef HC_UP_MIX
    cmp dword [g_wmma_i8],0
    jne .df_hc_b8_up_i8
%endif
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x08],rdx
    mov [r9+0x10],r14
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_UP_MIX_B8, (64*1024), 1024, 3328, 1
%ifndef HC_UP_MIX
    jmp .df_hc_b8_done
.df_hc_b8_up_i8:
    ALLOC_KA r9
    lea rdx,[rbx+ACT_LO_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_LR
    ENQ KSLOT_SCALE_SILU, (8*256), 256, 0, 1

    lea rdi,[rbx+ACT_HC_GATE]
    mov rsi,r14
    lea rdx,[rbx+ACT_LO_Q8]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_HC_LR
    mov r9d,1
    mov eax,32768
    mov r10d,320
    call df_gemv_q8_b8

    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    ENQ KSLOT_HC_PRE_MIX, (8*Q4_N_EMBD), 256, 0, 1
.df_hc_b8_done:
%endif

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; DF_KV_LAYER dst, base: dst = the dense K or V cache of the full-attention layer in r15 (4 MiB per
; layer from [base], which is g_kv_k_cur or g_kv_v_cur; builds without QSA_CTX). Clobbers rax.
%macro DF_KV_LAYER 2
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22
    mov %1,[%2]
    add %1,rax
%endmacro

; ============================================================================
; Shared-expert gate, up and routing for both DFlash-2 target verifiers.
df_verify_shexp_router:
    sub rsp,8
    cmp dword [g_wmma_i8],0
    jne .i8_gates
    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_shexp]
    mov [r9+0x08],rdx
    mov rdx,[r15+Q4Layer.ffn_up_shexp]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],2048
    mov dword [r9+0x24],2560
    ENQ KSLOT_SHEXP_GU_Q4_0_B8, (512 * 64), 64, 64, 1

    jmp .router
.i8_gates:
    lea rdi,[rbx+ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,2048
    mov r10d,2560
    call df_gemv_q4_0_b8

    lea rdi,[rbx+ACT_SHEXP_U]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call df_gemv_q4_0_b8

.router:
    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,1024
    mov r10d,8192
    call df_gemv_bf16_b8

    lea rdi,[rbx+ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,16
    mov r10d,8192
    call df_gemv_f32_b8

    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x28],rdx
    mov eax,[g_v_ntok]
    mov [r9+0x30],eax
    mov dword [r9+0x34],0
    ENQ KSLOT_RTR_DEDUP_B8, 256, 256, 256, 1

    cmp dword [g_wmma_i8],0
    jne .i8_quant
    lea rdi,[rbx+ACT_SHEXP_G_Q8]
    lea rsi,[rbx+ACT_SHEXP_G]
    mov edx,(8 * Q4_N_FF_SHEXP)
    xor r9d,r9d
    add rsp,8
    jmp run_quant_q8_1
.i8_quant:
    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(8 * Q4_N_FF_SHEXP)
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x20],rdx
    mov rdi,[g_code_vram]
    add rdi,KSLOT_SWIGLU
    mov rsi,r9
    mov edx,(8 * Q4_N_FF_SHEXP)
    mov ecx,256
    xor r8d,r8d
    xor r9d,r9d
    add rsp,8
    jmp kfd_enqueue

; qwen4_verify_b8(rdi = &toks[8], esi = base_pos)
; Single-read B=8 sequential verify with QSA_CTX long-context attention,
; 9-slot checkpoint ring, 5 trunk taps (layers 20,24,28,32,36), and 2-bit
; Lloyd-Max exact head_screen! Writes argmax[0..7] -> KSLOT_HOST_ARGMAX.
; ============================================================================
qwen4_verify_b8:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12,rdi                     ; &toks[n_tok]
    mov r13d,esi                    ; base_pos
    mov [g_v_ntok],edx              ; n_tok (2..8)
    mov rbx,[g_state]

    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    ; 1. Stage n_tok token embeddings + n_tok PLE embeddings into coherent GTT arena
    xor r14d,r14d
.b8_emb:
    mov edi,[r12+r14*4]
    mov rax,r14
    shl rax,13
    mov rsi,[g_arena]
    add rsi,KSLOT_HOST_EMB
    add rsi,rax
    call qwen4_embed_token

    mov rdi,[g_tok_hist_ptr]
    lea esi,[r13d+r14d]
    mov rax,r14
    shl rax,13
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    add rdx,rax
    call qwen4_ple_lookup

    inc r14d
    cmp r14d,[g_v_ntok]
    jb .b8_emb

    ; 2. Allocate 8 candidate checkpoint slots != g_cur_slot from 9-slot ring (0..8)
%ifdef SERVE_CB
    cmp dword [g_df_use_pool_ckpts],0
    je .b8_pick_solo
    mov edi,8
    call cb_pick_free_ckpts
    jmp .b8_pick_done
.b8_pick_solo:
%endif
    xor r8d,r8d
    xor ecx,ecx
.b8_pick:
    cmp ecx,(ST_N_SLOTS + 2)
    jae .b8_pick_done
    cmp ecx,[g_cur_slot]
    je .b8_pick_skip
    mov [g_b8_slots+r8*4],ecx
    push rcx
    push r8
    call df_slot_va
    pop r8
    pop rcx
    mov [g_b8_bases+r8*8],rax
    inc r8d
    cmp r8d,8
    jae .b8_pick_done
.b8_pick_skip:
    inc ecx
    jmp .b8_pick
.b8_pick_done:

    ; 3. Init HC-4 for ALL 8 tokens
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_EMB
    mov [r9+0x08],rdx
    ENQ KSLOT_INIT_HC, (8*Q4_N_EMBD), 256, 0, 2

    ; 4. 40 trunk layers
    xor r14d,r14d
    lea r15,[g_layers]
.b8_layer_lp:
    cmp r14d,1
    jne .b8_skip_ple

    ; Layer 1 PLE: stage 64 KiB host PLE -> VRAM ACT_PLE_EMB, then B=8 BF16 GEMVs
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_EMB]
    mov [r9+0x00],rdx
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(8 * Q4_N_EMBD)
    ENQ KSLOT_COPY_F32, ((8 * Q4_N_EMBD) / 4), 256, 0, 1

    lea rdi,[rbx+ACT_PLE_KEY]
    mov rsi,[g_ple_key]
    lea rdx,[rbx+ACT_PLE_EMB]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,8192
    call df_gemv_bf16_b8

    lea rdi,[rbx+ACT_PLE_VAL]
    mov rsi,[g_ple_val]
    lea rdx,[rbx+ACT_PLE_EMB]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,8192
    mov r10d,8192
    call df_gemv_bf16_b8

    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_KEY]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nk]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (8*4*256), 256, 1024, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nq]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (8*4*256), 256, 1024, 0

%assign _t 0
%rep 8
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_GATED + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN + _t*32768]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE + _t*32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_PLE_VAL + _t*8192]
    mov [r9+0x18],rdx
    %if _t == 0
        ENQ KSLOT_PLE_GATE, (4*256), 256, 1024, 1
    %else
        ENQ KSLOT_PLE_GATE, (4*256), 256, 1024, 0
    %endif
%assign _t (_t + 1)
%endrep

    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_NORMED]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nc]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (8*4*256), 256, 1024, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_PLE_NORMED]
    mov [r9+0x10],rdx
    mov rdx,[g_ple_cur]
    mov [r9+0x18],rdx
    mov rdx,[g_ple_conv]
    mov [r9+0x20],rdx
    mov qword [r9+0x28],0
%assign _t 0
%rep 8
    mov rdx,[g_b8_bases + _t*8]
    add rdx,ST_PLE_CONV
    mov [r9 + 0x30 + _t*8],rdx
%assign _t (_t + 1)
%endrep
    ENQ KSLOT_PLE_CONV_ADD_B8, Q4_HC_DIM, 256, 0, 1

.b8_skip_ple:
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    cmp r14d,2
    jae .b8_pre_attn_fused
    call df_hc_mix_b8
    jmp .b8_pre_attn_done
.b8_pre_attn_fused:
    call df_hc_mix_b8_after_norm
.b8_pre_attn_done:

    ; --- DFlash2 Tap Capture for ALL 8 tokens at layers 20, 24, 28, 32, 36 ---
    mov eax,r14d
    sub eax,20
    cmp eax,16
    ja .b8_no_tap
    test eax,3
    jnz .b8_no_tap
    shr eax,2                       ; col = 0..4
    shl rax,13                      ; col * 8192
    add rax,[g_df_taps]
    push rax
%assign _t 0
%rep 8
    ALLOC_KA r9
    mov rdx,[rsp]
    add rdx,(_t * 40960)
    mov [r9+0x00],rdx
    lea rdx,[rbx + ACT_CUR + _t*8192]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_N_EMBD
    %if _t == 0
        ENQ KSLOT_COPY_F32, (Q4_N_EMBD / 4), 256, 0, 1
    %else
        ENQ KSLOT_COPY_F32, (Q4_N_EMBD / 4), 256, 0, 0
    %endif
%assign _t (_t + 1)
%endrep
    pop rax
.b8_no_tap:

    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .b8_full_attn

    ; === Gated DeltaNet (B=8 sequential, 8 checkpoints!) ===
    lea rdi,[rbx+ACT_QKVZ]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,12288
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,49152
    mov r10d,2560
    call df_gemv_q4_0_b8

    lea rdi,[rbx+ACT_BA]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,256
    mov r10d,2560
    call df_gemv_q8_b8

    mov eax,[r15+Q4Layer.state_idx]
    imul r10,rax,0x18000
    mov r11,r10
    add r11,[g_conv_cur]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKVZ]
    mov [r9+0x08],rdx
    mov [r9+0x10],r11
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
%assign _t 0
%rep 8
    mov rdx,[g_b8_bases + _t*8]
    add rdx,ST_GDN_CONV
    add rdx,r10
    mov [r9 + 0x20 + _t*8],rdx
%assign _t (_t + 1)
%endrep
    ENQ KSLOT_CONV4_SILU_B8, Q4_SSM_CONV_DIM, 256, 0, 1

    mov eax,[r15+Q4Layer.state_idx]
    shl rax,21
    mov r10,rax
    add rax,[g_gdn_cur]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_QKVZ + 32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x18],rdx
    mov [r9+0x20],rax
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
%assign _t 0
%rep 8
    mov rdx,[g_b8_bases + _t*8]
    add rdx,r10
    mov [r9 + 0x40 + _t*8],rdx
%assign _t (_t + 1)
%endrep
    push r9
    ENQ KSLOT_DELTA128_B8_FAST, (256*32), 32, 0, 1
    pop rsi
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GDN_NORM_GATE_Q8
    mov edx,(8 * 32 * 32)
    mov ecx,32
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_SSM_VAL_DIM
    mov r9d,1
    mov eax,8192
    mov r10d,5120
    call df_gemv_q4_0_b8
    jmp .b8_after_mixer

.b8_full_attn:
    ; === Full Attention (B=8 sequential, QSA_CTX long-context OR dense KV!) ===
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,2560
    call df_gemv_q4_0_b8

    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call df_gemv_q4_0_b8

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call df_gemv_q4_0_b8

%ifdef QSA_CTX
    mov edi,r13d
    mov esi,[g_v_ntok]
    call qsa_attn_layer
%else
    ; Dense KV (no QSA_CTX): the n_tok rows of this pass at base_pos .. base_pos + n_tok - 1, like
    ; qsa_attn_layer. A row past n_tok would store K/V past the caller's position bound (base_pos + B
    ; <= Q4_MAX_SEQ), in the next layer's cache.
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x20],rdx
    DF_KV_LAYER rdx,g_kv_k_cur
    mov [r9+0x28],rdx
    DF_KV_LAYER rdx,g_kv_v_cur
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov [r9+0x48],r13d
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    mov rdi,[g_code_vram]
    add rdi,KSLOT_QK_NORM_ROPE
    mov rsi,r9
    imul edx,[g_v_ntok],(32*256)    ; tgid = tok*32 + wg
    mov ecx,256
    mov r8d,1024
    mov r9d,1
    call kfd_enqueue

    ; kfd_enqueue keeps rbx, rbp and r12..r15 only: the cache addresses are worked out again
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x08],rdx
    DF_KV_LAYER rdx,g_kv_k_cur
    mov [r9+0x10],rdx
    DF_KV_LAYER rdx,g_kv_v_cur
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    lea eax,[r13d+1]
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GQA_GATE_FAST
    mov rsi,r9
    imul edx,[g_v_ntok],(16*32)     ; tgid = tok*16 + head
    mov ecx,32
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue
%endif

    lea rdi,[rbx+ACT_MIX_Q8]
    lea rsi,[rbx+ACT_ATTN_OUT]
    mov edx,(8 * 4096)
    mov r9d,1
    call run_quant_q8_1

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    mov eax,8192
    mov r10d,5120
    call df_gemv_q4_0_b8

.b8_after_mixer:
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov rdx,[r15+Q4Layer.hc_ffn_norm]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x38],rdx
    ENQ KSLOT_HC_COMB_NORM, (8*4*256), 256, 1024, 1

    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call df_hc_mix_b8_after_norm

    call df_verify_shexp_router

    ; Single-read B=8 MoE Gate+Up+SwiGLU + Inline Q8_1 Quant (kills 40 k_quant_q8_1 dispatches!) + Shexp Down in parallel!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x30],rdx
    mov dword [r9+0x38],Q4_N_EMBD
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x3C],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q4_K
    je .gu_q4k
    cmp eax,GGML_TYPE_Q5_K
    je .gu_q5k
    add rdi,KSLOT_MOE_GU_IQ4XS_B8_SR
    jmp .gu_go
.gu_q4k:
    add rdi,KSLOT_MOE_GU_Q4K_B8_SR
    jmp .gu_go
.gu_q5k:
    add rdi,KSLOT_MOE_GU_Q5K_B8_SR
.gu_go:
    mov edx,[g_v_ntok]
    shl edx,15                      ; n_tok * 8 * 16 * 256
    mov ecx,256
    mov r8d,1024
    mov r9d,1
    call kfd_enqueue

    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    xor r9d,r9d
    mov eax,8192
    mov r10d,640
    call df_gemv_q4_0_b8

    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x30],rdx
    mov edx,[r15+Q4Layer.stride_down_exp]
    mov [r9+0x38],edx
    mov dword [r9+0x3C],8
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_down_exps]
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q6_K
    je .dn_q6k
    add rdi,KSLOT_MOE_DN_Q5K_B8_PIPE
    jmp .dn_go
.dn_q6k:
    add rdi,KSLOT_MOE_DN_Q6K_B8_PIPE
.dn_go:
    mov edx,(Q4_N_EMBD * 32)
    mov ecx,32
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    test r14d,r14d
    jnz .b8_post_ffn_fused

    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_COMBINE, (8*Q4_HC_DIM), 256, 0, 1
    jmp .b8_layer_next

.b8_post_ffn_fused:
    mov rax,[g_out_hc_norm]
    cmp r14d,(Q4_N_LAYER - 1)
    je .b8_next_norm_ok
    mov rax,[r15 + Q4Layer_size + Q4Layer.hc_attn_norm]
.b8_next_norm_ok:
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    mov [r9+0x28],rax
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x38],rdx
    ENQ KSLOT_HC_COMB_NORM, (8*4*256), 256, 1024, 1

.b8_layer_next:
    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .b8_layer_lp

    mov rsi,[g_out_hc_down]
    mov rdx,[g_out_hc_up]
    mov ecx,256
    call df_hc_mix_b8_after_norm

    ; Sampling path (temp > 0): exact full 248K Q4_0 logits -> exact Top-512 radix collector!
%if SAMP_TOPK
    cmp dword [g_samp_active],0
    je .b8_lm_greedy
    lea rdi,[rbx+ACT_LOGITS]
    mov rsi,[g_output_w]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_VOCAB
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,(Q4_N_VOCAB * 4)
    mov r10d,2560
    call df_gemv_q4_0_b8
    mov edi,[g_v_ntok]
    call run_samp_topk
    jmp .b8_lm_done
.b8_lm_greedy:
%endif
    ; 2-bit Lloyd-Max exact head_screen (falls back to full R=128 B=8 Q4_0 if g_lm_w2bit==0)
    cmp qword [g_lm_w2bit],0
    je .b8_lm_q4
    mov edi,[g_v_ntok]
    call run_lmhead_2bit
    jmp .b8_lm_done
.b8_lm_q4:
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[g_output_w]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],Q4_N_VOCAB
    mov dword [r9+0x24],1940
    mov dword [r9+0x28],2560
    mov dword [r9+0x2C],0
    ENQ KSLOT_LMHEAD_B8_R128, (1940*64), 64, 8192, 1

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],1940
    mov dword [r9+0x1C],0
    ENQ KSLOT_ARGMAX_PARTIALS, (8*256), 256, 2048, 1
.b8_lm_done:

    call kfd_sync
    test rax,rax
    js .b8_err

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.b8_err:
    mov rdi,0xE022
    jmp fatal

%ifdef SERVE_CB
; ============================================================================
; Batched DFlash2 (M=2 slots x K=4 tokens = B=8) for SERVE_CB
; ============================================================================

; df_sel_walk_n(edi = anchor_tok, esi = topk_row0, edx = hp_row0, rcx = dst_ptr, r8d = n_steps)
df_sel_walk_n:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,16

    mov r12d,edi
    mov [rsp+0],esi
    mov [rsp+4],edx
    mov r14,rcx
    mov [rsp+8],r8d
    mov rbx,[g_df_state]

    mov r8,[g_df_codebooks]
    mov r9,r8
    add r9,DF_CB_STRIDE_BYTES
    mov r10,[g_arena]
    lea r11,[r10+HOST_DF_TOPK_IDX]
    add r10,HOST_DF_TOPK_VAL

    xor r15d,r15d
.sw_slot:
    cmp r15d,[rsp+8]
    jae .sw_done
    mov eax,r12d
    shl rax,9
    lea rsi,[r8+rax]
    mov edx,[rsp+4]
    add edx,r15d
    shl rdx,10
    lea rdx,[rbx+DF_ST_HP+rdx]
    lea rdi,[g_pvec]
    xor ecx,ecx
    pxor xmm5,xmm5
.sw_pvec:
    movq xmm0,[rsi+rcx*2]
    movdqa xmm1,xmm5
    punpcklwd xmm1,xmm0
    movups xmm2,[rdx+rcx*4]
    mulps xmm1,xmm2
    movaps [rdi+rcx*4],xmm1
    add ecx,4
    cmp ecx,256
    jb .sw_pvec

    mov eax,0xF1000000
    movd xmm6,eax
    xor ebp,ebp
    xor r13d,r13d
.sw_cand:
    mov eax,[rsp+0]
    add eax,r15d
    shl eax,4
    add eax,r13d
    mov edx,[r11+rax*4]
    movss xmm4,[r10+rax*4]

    mov rax,rdx
    shl rax,9
    lea rsi,[r9+rax]
    lea rdi,[g_pvec]
    pxor xmm3,xmm3
    xor ecx,ecx
.sw_dot:
    movq xmm0,[rsi+rcx*2]
    movdqa xmm1,xmm5
    punpcklwd xmm1,xmm0
    mulps xmm1,[rdi+rcx*4]
    addps xmm3,xmm1
    add ecx,4
    cmp ecx,256
    jb .sw_dot

    movhlps xmm0,xmm3
    addps xmm3,xmm0
    movaps xmm0,xmm3
    shufps xmm0,xmm0,1
    addss xmm3,xmm0
    addss xmm3,xmm4

    ucomiss xmm3,xmm6
    jbe .sw_not_best
    movss xmm6,xmm3
    mov ebp,edx
.sw_not_best:
    inc r13d
    cmp r13d,16
    jb .sw_cand

    mov [r14+r15*4],ebp
    mov r12d,ebp
    inc r15d
    jmp .sw_slot
.sw_done:
    add rsp,16
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; df_draft_cb2(edi = slot0_idx, esi = slot1_idx)
; Drafts 2 slots x 4 tokens -> df_blk_toks[0..3] and df_blk_toks[4..7].
df_draft_cb2:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8

    ; Load slot metadata for both slots
    mov eax,edi
    imul rax,rax,CBSlot_size
    lea rbp,[cb_slots+rax]
    mov eax,[rbp+CBSlot.last_tok]
    mov [df_blk_toks+0],eax
    mov eax,[rbp+CBSlot.pos]
    mov [df_cb2_pos+0],eax
    sub eax,2048
    jns .dr2_rb0
    xor eax,eax
.dr2_rb0:
    mov [df_cb2_rbegin+0],eax
    mov rax,[rbp+CBSlot.df_k_ring_va]
    mov [df_cb2_kring+0],rax
    add rax,DF_RING_HALF_BYTES
    mov [df_cb2_vring+0],rax

    mov eax,esi
    imul rax,rax,CBSlot_size
    lea rbp,[cb_slots+rax]
    mov eax,[rbp+CBSlot.last_tok]
    mov [df_blk_toks+16],eax
    mov eax,[rbp+CBSlot.pos]
    mov [df_cb2_pos+4],eax
    sub eax,2048
    jns .dr2_rb1
    xor eax,eax
.dr2_rb1:
    mov [df_cb2_rbegin+4],eax
    mov rax,[rbp+CBSlot.df_k_ring_va]
    mov [df_cb2_kring+8],rax
    add rax,DF_RING_HALF_BYTES
    mov [df_cb2_vring+8],rax

    mov rbx,[g_df_state]
    mov r14,[g_df_weights]
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    ; 1. Stage [anchor0, MASK x 3, anchor1, MASK x 3] into DF_ST_H
    mov edi,[df_blk_toks+0]
    lea rsi,[rbx+DF_ST_H]
    call qwen4_embed_token

    mov edi,[df_blk_toks+16]
    lea rsi,[rbx+DF_ST_H + 4*8192]
    call qwen4_embed_token

    mov r12d,1
.dr2_cp_m0:
    mov rax,r12
    shl rax,13
    lea rdi,[rbx+DF_ST_H+rax]
    lea rsi,[g_mask_emb]
    mov ecx,(8192 / 8)
    rep movsq
    inc r12d
    cmp r12d,4
    jb .dr2_cp_m0

    mov r12d,5
.dr2_cp_m1:
    mov rax,r12
    shl rax,13
    lea rdi,[rbx+DF_ST_H+rax]
    lea rsi,[g_mask_emb]
    mov ecx,(8192 / 8)
    rep movsq
    inc r12d
    cmp r12d,8
    jb .dr2_cp_m1

    ; 2. Five DFlash2 layers across all 8 rows (2 groups of 4)
    xor r15d,r15d
.dr2_lyr:
    mov r12,[r14+0x60+r15*8]
    add r12,r14

    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_X]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_H]
    mov [r9+0x08],rdx
    mov rdx,[r12+0x00]
    add rdx,r14
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_X_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],8
    mov dword [r9+0x24],DF_RMS_EPS
    mov rdi,[g_code_vram]
    add rdi,DF_KSLOT_RMSNORM
    mov rsi,r9
    mov edx,(8 * 256)
    mov ecx,256
    mov r8d,32
    mov r9d,1
    test r15d,r15d
    jnz .dr2_rms_b1
    mov r9d,2
.dr2_rms_b1:
    call kfd_enqueue

    lea rdi,[rbx+DF_ST_DYN]
    mov rsi,[r12+0x10]
    add rsi,r14
    lea rdx,[rbx+DF_ST_X_Q8]
    mov ecx,512
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_b8

    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rdx,[rbx+DF_ST_X]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_DYN]
    mov [r9+0x10],rdx
    mov rdx,[r12+0x08]
    add rdx,r14
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov [r9+0x28],rdx
    mov dword [r9+0x30],2           ; side=0 | group4
    mov dword [r9+0x34],8
    ENQ DF_KSLOT_DYN_CONV, (8 * 2048), 256, 0, 1

    lea rdi,[rbx+DF_ST_Q]
    mov rsi,[r12+0x18]
    add rsi,r14
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov ecx,2048
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_b8

    lea rdi,[rbx+DF_ST_K]
    mov rsi,[r12+0x20]
    add rsi,r14
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov ecx,256
    mov r8d,2048
    xor r9d,r9d
    call enq_df_gemv_b8

    lea rdi,[rbx+DF_ST_V]
    mov rsi,[r12+0x28]
    add rsi,r14
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov ecx,256
    mov r8d,2048
    xor r9d,r9d
    call enq_df_gemv_b8

    ; QK norm + NeoX RoPE for slot 0 (rows 0..3) and slot 1 (rows 4..7) in parallel
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_K]
    mov [r9+0x08],rdx
    mov qword [r9+0x10],0
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov rdx,[r12+0x30]
    add rdx,r14
    mov [r9+0x28],rdx
    mov rdx,[r12+0x38]
    add rdx,r14
    mov [r9+0x30],rdx
    mov eax,[df_cb2_pos+0]
    mov [r9+0x38],eax
    mov dword [r9+0x3C],0
    mov dword [r9+0x40],DF_LOG2_THETA
    mov dword [r9+0x44],0
    ENQ DF_KSLOT_QK_ROPE, (4 * 18 * 128), 128, 512, 1

    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_Q + 4*8192]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_K + 4*1024]
    mov [r9+0x08],rdx
    mov qword [r9+0x10],0
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov rdx,[r12+0x30]
    add rdx,r14
    mov [r9+0x28],rdx
    mov rdx,[r12+0x38]
    add rdx,r14
    mov [r9+0x30],rdx
    mov eax,[df_cb2_pos+4]
    mov [r9+0x38],eax
    mov dword [r9+0x3C],0
    mov dword [r9+0x40],DF_LOG2_THETA
    mov dword [r9+0x44],0
    ENQ DF_KSLOT_QK_ROPE, (4 * 18 * 128), 128, 512, 0

    ; Split-KV S=8 Causal GQA Pass 1 for slot 0 and slot 1 in parallel
    mov r13,r15
    shl r13,21                      ; layer * 2 MiB
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_GQA_PACC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_GQA_PML]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_Q]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+DF_ST_V]
    mov [r9+0x20],rdx
    mov rdx,[df_cb2_kring+0]
    add rdx,r13
    mov [r9+0x28],rdx
    mov rdx,[df_cb2_vring+0]
    add rdx,r13
    mov [r9+0x30],rdx
    mov eax,[df_cb2_rbegin+0]
    mov [r9+0x38],eax
    mov eax,[df_cb2_pos+0]
    mov [r9+0x3C],eax
    ENQ DF_KSLOT_CAUSAL_GQA, (4 * 16 * 8 * 32), 32, 0, 1

    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_GQA_PACC + 0x40000]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_GQA_PML + 0x1000]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_Q + 4*8192]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_K + 4*1024]
    mov [r9+0x18],rdx
    lea rdx,[rbx+DF_ST_V + 4*1024]
    mov [r9+0x20],rdx
    mov rdx,[df_cb2_kring+8]
    add rdx,r13
    mov [r9+0x28],rdx
    mov rdx,[df_cb2_vring+8]
    add rdx,r13
    mov [r9+0x30],rdx
    mov eax,[df_cb2_rbegin+4]
    mov [r9+0x38],eax
    mov eax,[df_cb2_pos+4]
    mov [r9+0x3C],eax
    ENQ DF_KSLOT_CAUSAL_GQA, (4 * 16 * 8 * 32), 32, 0, 0

    ; Split-KV S=8 Pass 2 Combine over all 8 rows
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rdx,[rbx+DF_ST_ATT_Q8]
    mov [r9+0x08],rdx
    mov qword [r9+0x10],0
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    lea rdx,[rbx+DF_ST_GQA_PACC]
    mov [r9+0x28],rdx
    lea rdx,[rbx+DF_ST_GQA_PML]
    mov [r9+0x30],rdx
    mov dword [r9+0x38],0
    mov dword [r9+0x3C],0xFFFFFFFF
    ENQ DF_KSLOT_CAUSAL_GQA, (8 * 16 * 32), 32, 0, 1

    lea rdi,[rbx+DF_ST_ATTN_OUT]
    mov rsi,[r12+0x40]
    add rsi,r14
    lea rdx,[rbx+DF_ST_ATT_Q8]
    mov ecx,2048
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_b8

    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_H2]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_ATTN_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_DYN]
    mov [r9+0x10],rdx
    mov rdx,[r12+0x08]
    add rdx,r14
    mov [r9+0x18],rdx
    lea rdx,[rbx+DF_ST_H]
    mov [r9+0x20],rdx
    mov qword [r9+0x28],0
    mov dword [r9+0x30],3           ; side=1 | group4
    mov dword [r9+0x34],8
    ENQ DF_KSLOT_DYN_CONV, (8 * 2048), 256, 0, 1

    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_X]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_H2]
    mov [r9+0x08],rdx
    mov rdx,[r12+0x48]
    add rdx,r14
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_X_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],8
    mov dword [r9+0x24],DF_RMS_EPS
    ENQ DF_KSLOT_RMSNORM, (8 * 256), 256, 32, 1

    lea rdi,[rbx+DF_ST_DYN]
    mov rsi,[r12+0x58]
    add rsi,r14
    lea rdx,[rbx+DF_ST_X_Q8]
    mov ecx,512
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_b8

    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rdx,[rbx+DF_ST_X]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_DYN]
    mov [r9+0x10],rdx
    mov rdx,[r12+0x50]
    add rdx,r14
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov [r9+0x28],rdx
    mov dword [r9+0x30],2           ; side=0 | group4
    mov dword [r9+0x34],8
    ENQ DF_KSLOT_DYN_CONV, (8 * 2048), 256, 0, 1

    lea rdi,[rbx+DF_ST_GATE]
    mov rsi,[r12+0x60]
    add rsi,r14
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov ecx,6144
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_b8

    lea rdi,[rbx+DF_ST_UP]
    mov rsi,[r12+0x68]
    add rsi,r14
    lea rdx,[rbx+DF_ST_XIN_Q8]
    mov ecx,6144
    mov r8d,2048
    xor r9d,r9d
    call enq_df_gemv_b8

    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rdx,[rbx+DF_ST_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_UP]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(8 * 6144)
    mov dword [r9+0x1C],0
    lea rdx,[rbx+DF_ST_MLP_Q8]
    mov [r9+0x20],rdx
    ENQ DF_KSLOT_SWIGLU, (8 * 6144), 256, 0, 1

    lea rdi,[rbx+DF_ST_DOWN]
    mov rsi,[r12+0x70]
    add rsi,r14
    lea rdx,[rbx+DF_ST_MLP_Q8]
    mov ecx,2048
    mov r8d,6144
    mov r9d,1
    call enq_df_gemv_b8

    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_H]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_DOWN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_DYN]
    mov [r9+0x10],rdx
    mov rdx,[r12+0x50]
    add rdx,r14
    mov [r9+0x18],rdx
    lea rdx,[rbx+DF_ST_H2]
    mov [r9+0x20],rdx
    mov qword [r9+0x28],0
    mov dword [r9+0x30],3           ; side=1 | group4
    mov dword [r9+0x34],8
    ENQ DF_KSLOT_DYN_CONV, (8 * 2048), 256, 0, 1

    inc r15d
    cmp r15d,5
    jl .dr2_lyr

    ; 3. Final RMSNorm -> DF_ST_X_Q8
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_X]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_H]
    mov [r9+0x08],rdx
    mov rdx,[r14+0x50]
    add rdx,r14
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_X_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],8
    mov dword [r9+0x24],DF_RMS_EPS
    ENQ DF_KSLOT_RMSNORM, (8 * 256), 256, 32, 1

    ; 4. sel_hproj and target LM head (top-16 on rows 1..7) in parallel
    lea rdi,[rbx+DF_ST_HP]
    mov rsi,[r14+0x58]
    add rsi,r14
    lea rdx,[rbx+DF_ST_X_Q8]
    mov ecx,256
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_b8

    cmp qword [g_lm_w2bit],0
    je .dr2_lm_q4

    mov r10,[g_state]
    ALLOC_KA r9
    lea rdx,[r10+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[r10+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[g_lm_w2bit]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_X_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],Q4_N_VOCAB
    mov dword [r9+0x24],1940
    mov dword [r9+0x28],2560
    mov dword [r9+0x2C],0
    cmp dword [g_wmma_i8],0
    jne .dr2_screen_i8
    ENQ KSLOT_HEAD_SCREEN_2BIT, (1940*128), 128, 2048, 0
    jmp .dr2_screen_done
.dr2_screen_i8:
    ENQ KSLOT_HEAD_SCREEN_2BIT_I8, (1940*128), 128, 2048, 0
.dr2_screen_done:

    mov r10,[g_state]
    ALLOC_KA r9
    lea rdx,[r10+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[r10+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    lea rdx,[r10+ACT_HEAD_ROWS]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],1940
    mov dword [r9+0x1C],0
    ENQ KSLOT_HEAD_PICK_4X64, (8*64), 64, 0, 1

    mov r10,[g_state]
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_TOPK_PVAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX]
    mov [r9+0x08],rdx
    mov rdx,[g_output_w]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_X_Q8 + 2560]
    mov [r9+0x18],rdx
    lea rdx,[r10+ACT_HEAD_ROWS + 1024]
    mov [r9+0x20],rdx
    ENQ KSLOT_HEAD_VERIFY_TOP16, (7 * 256 * 32), 32, 0, 1

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+HOST_DF_TOPK_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rax+HOST_DF_TOPK_IDX]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_TOPK_PVAL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX]
    mov [r9+0x18],rdx
    ENQ DF_KSLOT_TOPK16_S2, (7 * 256), 256, 10240, 1
    jmp .dr2_lm_done

.dr2_lm_q4:
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_LOGITS]
    mov [r9+0x00],rdx
    mov rdx,[g_output_w]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_X_Q8]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_VOCAB
    mov dword [r9+0x1C],Q4_N_EMBD
    mov dword [r9+0x20],(Q4_N_VOCAB * 4)
    mov dword [r9+0x24],2560
    ENQ DF_KSLOT_GEMV_Q4_B8, (Q4_N_VOCAB * 32), 32, 0, 0

    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_TOPK_PVAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_LOGITS + (Q4_N_VOCAB * 4)]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_VOCAB
    mov dword [r9+0x1C],0
    ENQ DF_KSLOT_TOPK16_S1, (7 * 64 * 256), 256, 6144, 1

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+HOST_DF_TOPK_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rax+HOST_DF_TOPK_IDX]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_TOPK_PVAL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+DF_ST_TOPK_PIDX]
    mov [r9+0x18],rdx
    ENQ DF_KSLOT_TOPK16_S2, (7 * 256), 256, 10240, 1

.dr2_lm_done:
    call kfd_sync
    test rax,rax
    js .dr2_err

    ; 5. CPU CandidateSelector bigram walk (3 tokens per slot)
    mov edi,[df_blk_toks+0]
    xor esi,esi
    mov edx,1
    lea rcx,[df_blk_toks+4]
    mov r8d,3
    call df_sel_walk_n

    mov edi,[df_blk_toks+16]
    mov esi,4
    mov edx,5
    lea rcx,[df_blk_toks+20]
    mov r8d,3
    call df_sel_walk_n

    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.dr2_err:
    mov rdi,0xE031
    jmp fatal

; df_absorb_cb2(edi = slot0_idx, esi = slot1_idx, edx = n0, ecx = n1, r8d = pos0, r9d = pos1)
; Projects all 8 tap rows in g_df_taps once and writes n0/n1 rows into slot0/slot1 KV rings.
df_absorb_cb2:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8

    mov [df_cb2_nabs+0],edx
    mov [df_cb2_nabs+4],ecx
    mov [df_cb2_pos+0],r8d
    mov [df_cb2_pos+4],r9d

    mov eax,edi
    imul rax,rax,CBSlot_size
    lea rbp,[cb_slots+rax]
    mov rax,[rbp+CBSlot.df_k_ring_va]
    mov [df_cb2_kring+0],rax
    add rax,DF_RING_HALF_BYTES
    mov [df_cb2_vring+0],rax

    mov eax,esi
    imul rax,rax,CBSlot_size
    lea rbp,[cb_slots+rax]
    mov rax,[rbp+CBSlot.df_k_ring_va]
    mov [df_cb2_kring+8],rax
    add rax,DF_RING_HALF_BYTES
    mov [df_cb2_vring+8],rax

    mov rbx,[g_df_state]
    mov r14,[g_df_weights]
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_TAPS_Q8]
    mov [r9+0x00],rdx
    mov rdx,[g_df_taps]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(8 * 10240)
    ENQ DF_KSLOT_QUANT_Q8, (8 * 10240), 32, 0, 1

    lea rdi,[rbx+DF_ST_TH]
    mov rsi,[r14+0x40]
    add rsi,r14
    lea rdx,[rbx+DF_ST_TAPS_Q8]
    mov ecx,2048
    mov r8d,10240
    mov r9d,1
    call enq_df_gemv_b8

    ALLOC_KA r9
    lea rax,[rbx+DF_ST_THN]
    mov [r9+0x00],rax
    lea rax,[rbx+DF_ST_TH]
    mov [r9+0x08],rax
    mov rax,[r14+0x48]
    add rax,r14
    mov [r9+0x10],rax
    lea rax,[rbx+DF_ST_THN_Q8]
    mov [r9+0x18],rax
    mov dword [r9+0x20],8
    mov dword [r9+0x24],DF_RMS_EPS
    ENQ DF_KSLOT_RMSNORM, (8 * 256), 256, 32, 1

    xor r15d,r15d
.ab2_lyr:
    mov r12,[r14+0x60+r15*8]
    add r12,r14

    lea rdi,[rbx+DF_ST_K]
    mov rsi,[r12+0x20]
    add rsi,r14
    lea rdx,[rbx+DF_ST_THN_Q8]
    mov ecx,256
    mov r8d,2048
    mov r9d,1
    call enq_df_gemv_b8

    lea rdi,[rbx+DF_ST_V]
    mov rsi,[r12+0x28]
    add rsi,r14
    lea rdx,[rbx+DF_ST_THN_Q8]
    mov ecx,256
    mov r8d,2048
    xor r9d,r9d
    call enq_df_gemv_b8

    mov r13d,1                      ; barrier for first active slot
    mov eax,[df_cb2_nabs+0]
    test eax,eax
    jz .ab2_slot1
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rdx,[rbx+DF_ST_K]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_V]
    mov [r9+0x10],rdx
    mov rcx,r15
    shl rcx,21
    mov rdx,[df_cb2_kring+0]
    add rdx,rcx
    mov [r9+0x18],rdx
    mov rdx,[df_cb2_vring+0]
    add rdx,rcx
    mov [r9+0x20],rdx
    mov qword [r9+0x28],0
    mov rdx,[r12+0x38]
    add rdx,r14
    mov [r9+0x30],rdx
    mov eax,[df_cb2_pos+0]
    mov [r9+0x38],eax
    mov dword [r9+0x3C],1           ; mode = 1 (absorb)
    mov dword [r9+0x40],DF_LOG2_THETA
    mov dword [r9+0x44],0
    mov edx,[df_cb2_nabs+0]
    shl edx,8
    mov rdi,[g_code_vram]
    add rdi,DF_KSLOT_QK_ROPE
    mov rsi,r9
    mov ecx,128
    mov r8d,512
    mov r9d,r13d
    call kfd_enqueue
    xor r13d,r13d

.ab2_slot1:
    mov eax,[df_cb2_nabs+4]
    test eax,eax
    jz .ab2_next
    ALLOC_KA r9
    mov qword [r9+0x00],0
    lea rdx,[rbx+DF_ST_K + 4*1024]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DF_ST_V + 4*1024]
    mov [r9+0x10],rdx
    mov rcx,r15
    shl rcx,21
    mov rdx,[df_cb2_kring+8]
    add rdx,rcx
    mov [r9+0x18],rdx
    mov rdx,[df_cb2_vring+8]
    add rdx,rcx
    mov [r9+0x20],rdx
    mov qword [r9+0x28],0
    mov rdx,[r12+0x38]
    add rdx,r14
    mov [r9+0x30],rdx
    mov eax,[df_cb2_pos+4]
    mov [r9+0x38],eax
    mov dword [r9+0x3C],1
    mov dword [r9+0x40],DF_LOG2_THETA
    mov dword [r9+0x44],0
    mov edx,[df_cb2_nabs+4]
    shl edx,8
    mov rdi,[g_code_vram]
    add rdi,DF_KSLOT_QK_ROPE
    mov rsi,r9
    mov ecx,128
    mov r8d,512
    mov r9d,r13d
    call kfd_enqueue

.ab2_next:
    inc r15d
    cmp r15d,5
    jl .ab2_lyr

    call kfd_sync
    test rax,rax
    js .ab2_err

    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.ab2_err:
    mov rdi,0xE030
    jmp fatal

; qwen4_verify_cb2(edi = slot0_idx, esi = slot1_idx)
; Verifies df_blk_toks[0..3] (slot0) and df_blk_toks[4..7] (slot1) in one B=8 trunk pass.
; Writes 8 checkpoints to g_b8_bases[0..7] and logits/argmax to HOST_SAMP_BUF / KSLOT_HOST_ARGMAX.
qwen4_verify_cb2:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8

    mov eax,edi
    imul rax,rax,CBSlot_size
    lea rbp,[cb_slots+rax]
    mov eax,[rbp+CBSlot.pos]
    mov [df_cb2_pos+0],eax
    mov rax,[rbp+CBSlot.cur_state_va]
    mov [df_cb2_state+0],rax
    mov rax,[rbp+CBSlot.hist_ptr]
    mov [df_cb2_hist+0],rax
    mov rax,[rbp+CBSlot.kv_or_ctx_va]
    mov [df_cb2_ctx+0],rax
%ifndef QSA_CTX
    mov rax,[rbp+CBSlot.kv_v_va]
    mov [df_cb2_kv_v+0],rax
%endif

    mov eax,esi
    imul rax,rax,CBSlot_size
    lea rbp,[cb_slots+rax]
    mov eax,[rbp+CBSlot.pos]
    mov [df_cb2_pos+4],eax
    mov rax,[rbp+CBSlot.cur_state_va]
    mov [df_cb2_state+8],rax
    mov rax,[rbp+CBSlot.hist_ptr]
    mov [df_cb2_hist+8],rax
    mov rax,[rbp+CBSlot.kv_or_ctx_va]
    mov [df_cb2_ctx+8],rax
%ifndef QSA_CTX
    mov rax,[rbp+CBSlot.kv_v_va]
    mov [df_cb2_kv_v+8],rax
%endif

    mov dword [g_v_ntok],8
    mov rbx,[g_state]
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    ; 1. Stage 8 token embeddings + 8 PLE embeddings into KSLOT_HOST_EMB / KSLOT_HOST_PLE
    xor r14d,r14d
.v2_emb0:
    mov edi,[df_blk_toks+r14*4]
    mov rax,r14
    shl rax,13
    mov rsi,[g_arena]
    add rsi,KSLOT_HOST_EMB
    add rsi,rax
    call qwen4_embed_token

    mov rdi,[df_cb2_hist+0]
    mov esi,[df_cb2_pos+0]
    add esi,r14d
    mov rax,r14
    shl rax,13
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    add rdx,rax
    call qwen4_ple_lookup

    inc r14d
    cmp r14d,4
    jb .v2_emb0

    xor r14d,r14d
.v2_emb1:
    mov edi,[df_blk_toks+16+r14*4]
    lea rax,[r14+4]
    shl rax,13
    mov rsi,[g_arena]
    add rsi,KSLOT_HOST_EMB
    add rsi,rax
    call qwen4_embed_token

    mov rdi,[df_cb2_hist+8]
    mov esi,[df_cb2_pos+4]
    add esi,r14d
    lea rax,[r14+4]
    shl rax,13
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    add rdx,rax
    call qwen4_ple_lookup

    inc r14d
    cmp r14d,4
    jb .v2_emb1

    ; 2. Pick 8 free 64 MiB checkpoint buffers from cb_pool_va
    mov edi,8
    call cb_pick_free_ckpts

    ; 3. Init HC-4 for all 8 tokens
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_EMB
    mov [r9+0x08],rdx
    ENQ KSLOT_INIT_HC, (8 * Q4_N_EMBD), 256, 0, 2

    ; 4. 40 trunk layers
    xor r14d,r14d
    lea r15,[g_layers]
.v2_layer_lp:
    cmp r14d,1
    jne .v2_skip_ple

    ; Layer 1 PLE: batched B=8 projections + 4-step parallel per-slot PLE conv
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_EMB]
    mov [r9+0x00],rdx
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(8 * Q4_N_EMBD)
    ENQ KSLOT_COPY_F32, ((8 * Q4_N_EMBD) / 4), 256, 0, 1

    lea rdi,[rbx+ACT_PLE_KEY]
    mov rsi,[g_ple_key]
    lea rdx,[rbx+ACT_PLE_EMB]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,8192
    call df_gemv_bf16_b8

    lea rdi,[rbx+ACT_PLE_VAL]
    mov rsi,[g_ple_val]
    lea rdx,[rbx+ACT_PLE_EMB]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,8192
    mov r10d,8192
    call df_gemv_bf16_b8

    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_KEY]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nk]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (8 * 4 * 256), 256, 1024, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nq]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (8 * 4 * 256), 256, 1024, 0

%assign _t 0
%rep 8
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_GATED + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN + _t*32768]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE + _t*32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_PLE_VAL + _t*8192]
    mov [r9+0x18],rdx
    %if _t == 0
        ENQ KSLOT_PLE_GATE, (4 * 256), 256, 1024, 1
    %else
        ENQ KSLOT_PLE_GATE, (4 * 256), 256, 1024, 0
    %endif
%assign _t (_t + 1)
%endrep

    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_NORMED]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nc]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (8 * 4 * 256), 256, 1024, 1

    ; 4 sequential PLE conv steps, running slot 0 and slot 1 in parallel at each step
    xor r12d,r12d
.v2_ple_k:
    cmp r12d,4
    jae .v2_skip_ple

    ; Copy previous PLE conv history -> ckpt[0*4 + k] and ckpt[1*4 + k]
    ALLOC_KA r9
    mov rdx,[g_b8_bases + r12*8]
    add rdx,ST_PLE_CONV
    mov [r9+0x00],rdx
    mov rdx,[df_cb2_state+0]
    test r12d,r12d
    jz .v2_ple_s0_ok
    mov rdx,[g_b8_bases + r12*8 - 8]
.v2_ple_s0_ok:
    add rdx,ST_PLE_CONV
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(Q4_PLE_HIST * Q4_HC_DIM)
    ENQ KSLOT_COPY_F32, ((Q4_PLE_HIST * Q4_HC_DIM) / 4), 256, 0, 1

    ALLOC_KA r9
    mov rdx,[g_b8_bases + 32 + r12*8]
    add rdx,ST_PLE_CONV
    mov [r9+0x00],rdx
    mov rdx,[df_cb2_state+8]
    test r12d,r12d
    jz .v2_ple_s1_ok
    mov rdx,[g_b8_bases + 32 + r12*8 - 8]
.v2_ple_s1_ok:
    add rdx,ST_PLE_CONV
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(Q4_PLE_HIST * Q4_HC_DIM)
    ENQ KSLOT_COPY_F32, ((Q4_PLE_HIST * Q4_HC_DIM) / 4), 256, 0, 0

    ; In-place k_ple_conv_add on ckpt[0*4 + k] and ckpt[1*4 + k]
    mov r13,r12
    shl r13,15                      ; k * 32768
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC+r13]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED+r13]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_PLE_NORMED+r13]
    mov [r9+0x10],rdx
    mov rdx,[g_b8_bases + r12*8]
    add rdx,ST_PLE_CONV
    mov [r9+0x18],rdx
    mov rdx,[g_ple_conv]
    mov [r9+0x20],rdx
    ENQ KSLOT_PLE_CONV_ADD, Q4_HC_DIM, 256, 0, 1

    lea r13,[r12+4]
    shl r13,15                      ; (4 + k) * 32768
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC+r13]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED+r13]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_PLE_NORMED+r13]
    mov [r9+0x10],rdx
    mov rdx,[g_b8_bases + 32 + r12*8]
    add rdx,ST_PLE_CONV
    mov [r9+0x18],rdx
    mov rdx,[g_ple_conv]
    mov [r9+0x20],rdx
    ENQ KSLOT_PLE_CONV_ADD, Q4_HC_DIM, 256, 0, 0

    inc r12d
    jmp .v2_ple_k

.v2_skip_ple:
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    cmp r14d,2
    jae .v2_pre_attn_fused
    call df_hc_mix_b8
    jmp .v2_pre_attn_done
.v2_pre_attn_fused:
    call df_hc_mix_b8_after_norm
.v2_pre_attn_done:

    ; DFlash2 tap capture for all 8 tokens at layers 20, 24, 28, 32, 36
    mov eax,r14d
    sub eax,20
    cmp eax,16
    ja .v2_no_tap
    test eax,3
    jnz .v2_no_tap
    shr eax,2
    shl rax,13
    add rax,[g_df_taps]
    mov r12,rax
%assign _t 0
%rep 8
    ALLOC_KA r9
    lea rdx,[r12 + _t*40960]
    mov [r9+0x00],rdx
    lea rdx,[rbx + ACT_CUR + _t*8192]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_N_EMBD
    %if _t == 0
        ENQ KSLOT_COPY_F32, (Q4_N_EMBD / 4), 256, 0, 1
    %else
        ENQ KSLOT_COPY_F32, (Q4_N_EMBD / 4), 256, 0, 0
    %endif
%assign _t (_t + 1)
%endrep
.v2_no_tap:

    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .v2_full_attn

    ; === Gated DeltaNet: batched B=8 QKVZ/BA + 2 parallel B=4 Conv4 & Delta128 ===
    lea rdi,[rbx+ACT_QKVZ]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,12288
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,49152
    mov r10d,2560
    call df_gemv_q4_0_b8

    lea rdi,[rbx+ACT_BA]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,256
    mov r10d,2560
    call df_gemv_q8_b8

    mov eax,[r15+Q4Layer.state_idx]
    imul r13,rax,0x18000            ; layer conv byte offset
    ALLOC_KA r9
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKVZ]
    mov [r9+0x08],rdx
    mov rdx,[df_cb2_state+0]
    add rdx,ST_GDN_CONV
    add rdx,r13
    mov [r9+0x10],rdx
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
%assign _t 0
%rep 4
    mov rdx,[g_b8_bases + _t*8]
    add rdx,ST_GDN_CONV
    add rdx,r13
    mov [r9 + 0x20 + _t*8],rdx
%assign _t (_t + 1)
%endrep
    ENQ KSLOT_CONV4_SILU_B4, Q4_SSM_CONV_DIM, 256, 0, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_QKV_CONV + 4*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKVZ + 4*49152]
    mov [r9+0x08],rdx
    mov rdx,[df_cb2_state+8]
    add rdx,ST_GDN_CONV
    add rdx,r13
    mov [r9+0x10],rdx
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
%assign _t 0
%rep 4
    mov rdx,[g_b8_bases + 32 + _t*8]
    add rdx,ST_GDN_CONV
    add rdx,r13
    mov [r9 + 0x20 + _t*8],rdx
%assign _t (_t + 1)
%endrep
    ENQ KSLOT_CONV4_SILU_B4, Q4_SSM_CONV_DIM, 256, 0, 0

    mov eax,[r15+Q4Layer.state_idx]
    shl rax,21                      ; layer GDN byte offset (2 MiB)
    mov r13,rax
    ALLOC_KA r9
    mov r12,r9                      ; keep slot-0 KA pointer for B=8 k_gdn_norm_gate_q8
    lea rdx,[rbx+ACT_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_QKVZ + 32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x18],rdx
    mov rdx,[df_cb2_state+0]
    add rdx,r13
    mov [r9+0x20],rdx
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
%assign _t 0
%rep 4
    mov rdx,[g_b8_bases + _t*8]
    add rdx,r13
    mov [r9 + 0x40 + _t*8],rdx
%assign _t (_t + 1)
%endrep
    ENQ KSLOT_DELTA128_B4_FAST, (256 * 32), 32, 0, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_MIX_Q8 + 4*5120]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKV_CONV + 4*32768]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_QKVZ + 4*49152 + 32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_BA + 4*256]
    mov [r9+0x18],rdx
    mov rdx,[df_cb2_state+8]
    add rdx,r13
    mov [r9+0x20],rdx
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
%assign _t 0
%rep 4
    mov rdx,[g_b8_bases + 32 + _t*8]
    add rdx,r13
    mov [r9 + 0x40 + _t*8],rdx
%assign _t (_t + 1)
%endrep
    ENQ KSLOT_DELTA128_B4_FAST, (256 * 32), 32, 0, 0

    mov rdi,[g_code_vram]
    add rdi,KSLOT_GDN_NORM_GATE_Q8
    mov rsi,r12
    mov edx,(8 * 32 * 32)
    mov ecx,32
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_SSM_VAL_DIM
    mov r9d,1
    mov eax,8192
    mov r10d,5120
    call df_gemv_q4_0_b8
    jmp .v2_after_mixer

.v2_full_attn:
    ; === Full Attention: batched B=8 Q/K/V + 2 parallel 4-row QSA/dense KV ===
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,2560
    call df_gemv_q4_0_b8

    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call df_gemv_q4_0_b8

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call df_gemv_q4_0_b8

%ifdef QSA_CTX
    call qsa_attn_layer_cb2
%else
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22                      ; 4 MiB per attention layer
    mov r13,rax

    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x20],rdx
    mov rdx,[df_cb2_ctx+0]
    add rdx,r13
    mov [r9+0x28],rdx
    mov rdx,[df_cb2_kv_v+0]
    add rdx,r13
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov eax,[df_cb2_pos+0]
    mov [r9+0x48],eax
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    ENQ KSLOT_QK_NORM_ROPE, (4 * 32 * 256), 256, 1024, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q + 4*16384]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_GATE + 4*16384]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ATTN_QFULL + 4*32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_ATTN_K + 4*2048]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_V + 4*2048]
    mov [r9+0x20],rdx
    mov rdx,[df_cb2_ctx+8]
    add rdx,r13
    mov [r9+0x28],rdx
    mov rdx,[df_cb2_kv_v+8]
    add rdx,r13
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov eax,[df_cb2_pos+4]
    mov [r9+0x48],eax
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    ENQ KSLOT_QK_NORM_ROPE, (4 * 32 * 256), 256, 1024, 0

    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x08],rdx
    mov rdx,[df_cb2_ctx+0]
    add rdx,r13
    mov [r9+0x10],rdx
    mov rdx,[df_cb2_kv_v+0]
    add rdx,r13
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    mov eax,[df_cb2_pos+0]
    inc eax
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    ENQ KSLOT_GQA_GATE_FAST, (4 * 16 * 32), 32, 0, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT + 4*16384]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q + 4*16384]
    mov [r9+0x08],rdx
    mov rdx,[df_cb2_ctx+8]
    add rdx,r13
    mov [r9+0x10],rdx
    mov rdx,[df_cb2_kv_v+8]
    add rdx,r13
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_GATE + 4*16384]
    mov [r9+0x20],rdx
    mov eax,[df_cb2_pos+4]
    inc eax
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    ENQ KSLOT_GQA_GATE_FAST, (4 * 16 * 32), 32, 0, 0
%endif

    lea rdi,[rbx+ACT_MIX_Q8]
    lea rsi,[rbx+ACT_ATTN_OUT]
    mov edx,(8 * 4096)
    mov r9d,1
    call run_quant_q8_1

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    mov eax,8192
    mov r10d,5120
    call df_gemv_q4_0_b8

.v2_after_mixer:
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov rdx,[r15+Q4Layer.hc_ffn_norm]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x38],rdx
    ENQ KSLOT_HC_COMB_NORM, (8 * 4 * 256), 256, 1024, 1

    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call df_hc_mix_b8_after_norm

    call df_verify_shexp_router

    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x30],rdx
    mov dword [r9+0x38],Q4_N_EMBD
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x3C],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q4_K
    je .v2_gu_q4k
    cmp eax,GGML_TYPE_Q5_K
    je .v2_gu_q5k
    add rdi,KSLOT_MOE_GU_IQ4XS_B8_SR
    jmp .v2_gu_go
.v2_gu_q4k:
    add rdi,KSLOT_MOE_GU_Q4K_B8_SR
    jmp .v2_gu_go
.v2_gu_q5k:
    add rdi,KSLOT_MOE_GU_Q5K_B8_SR
.v2_gu_go:
    mov edx,(8 * 8 * 16 * 256)
    mov ecx,256
    mov r8d,1024
    mov r9d,1
    call kfd_enqueue

    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    xor r9d,r9d
    mov eax,8192
    mov r10d,640
    call df_gemv_q4_0_b8

    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x30],rdx
    mov edx,[r15+Q4Layer.stride_down_exp]
    mov [r9+0x38],edx
    mov dword [r9+0x3C],8
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_down_exps]
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q6_K
    je .v2_dn_q6k
    add rdi,KSLOT_MOE_DN_Q5K_B8_PIPE
    jmp .v2_dn_go
.v2_dn_q6k:
    add rdi,KSLOT_MOE_DN_Q6K_B8_PIPE
.v2_dn_go:
    mov edx,(Q4_N_EMBD * 32)
    mov ecx,32
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue

    test r14d,r14d
    jnz .v2_post_ffn_fused

    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_COMBINE, (8 * Q4_HC_DIM), 256, 0, 1
    jmp .v2_layer_next

.v2_post_ffn_fused:
    mov rax,[g_out_hc_norm]
    cmp r14d,(Q4_N_LAYER - 1)
    je .v2_next_norm_ok
    mov rax,[r15 + Q4Layer_size + Q4Layer.hc_attn_norm]
.v2_next_norm_ok:
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    mov [r9+0x28],rax
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x38],rdx
    ENQ KSLOT_HC_COMB_NORM, (8 * 4 * 256), 256, 1024, 1

.v2_layer_next:
    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .v2_layer_lp

    mov rsi,[g_out_hc_down]
    mov rdx,[g_out_hc_up]
    mov ecx,256
    call df_hc_mix_b8_after_norm

%if SAMP_TOPK
    cmp dword [g_samp_active],0
    je .v2_lm_greedy
    lea rdi,[rbx+ACT_LOGITS]
    mov rsi,[g_output_w]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_VOCAB
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,(Q4_N_VOCAB * 4)
    mov r10d,2560
    call df_gemv_q4_0_b8
    mov edi,8
    call run_samp_topk
    jmp .v2_lm_done
.v2_lm_greedy:
%endif
    cmp qword [g_lm_w2bit],0
    je .v2_lm_q4
    mov edi,8
    call run_lmhead_2bit
    jmp .v2_lm_done
.v2_lm_q4:
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[g_output_w]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],Q4_N_VOCAB
    mov dword [r9+0x24],1940
    mov dword [r9+0x28],2560
    mov dword [r9+0x2C],0
    ENQ KSLOT_LMHEAD_B8_R128, (1940 * 64), 64, 8192, 1

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],1940
    mov dword [r9+0x1C],0
    ENQ KSLOT_ARGMAX_PARTIALS, (8 * 256), 256, 2048, 1
.v2_lm_done:
    call kfd_sync
    test rax,rax
    js .v2_err

    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.v2_err:
    mov rdi,0xE022
    jmp fatal
%endif
