; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; hotswap/tests/hs_mock.asm - CPU-only test fixture for hotswap/hotswap_core.asm
;
; Linked with the core into a shared object and driven from Python (ctypes) by
; test_hotswap_core.py. Provides:
;   * mock backend descriptors: one per GPU target and queue kind, with and
;     without the "RSRC3 from the image" capability, and a few with other
;     capability sets or a queue kind the target is not qualified for
;   * backend operations that log every call together with the value of
;     HSX_ACTIVE at that moment (to prove what is published when), return a
;     status the test can set, and record the arguments of the last dispatch
;   * hs_test_hook: a function the test installs; the core (built with
;     -DHS_TEST_HOOKS) calls it right after hs_enqueue loaded HSX_ACTIVE, and every
;     mock operation calls it on entry (point MOCK_TP_BACKEND + operation). The
;     concurrency tests block a dispatch or the control thread in it.
;   * invariants checked on every call, as counters that must stay 0:
;       hs_mock_stale     a dispatch whose image was not the published one of its slot
;                         at the moment the backend was asked to queue it
;       hs_mock_overlap   a backend operation entered while another one was running
;       hs_mock_midseq    a dispatch or sync right after a drain or an invalidate, that
;                         is inside a control sequence (only meaningful while no
;                         operation is made to fail)
;       hs_mock_unproved  an operation entered while an image that was dispatched since
;                         the last completed drain sits in a cell that can be handed out
;                         again (RETIRED, FREE, or STAGED anew): a packet in the queue
;                         names memory the control thread may rewrite. This is what a
;                         swap that lets a dispatch in between its drain and its
;                         publication produces.
;   * hs_mock_dispatch_loop: a dispatch thread in native code, for the stress test
;   * hs_layout: the offsets and sizes of hotswap.inc / kbundle.inc, so the test
;     reads the layout from the assembled includes instead of repeating it
; The backend context (rdi of every operation) is the hot-swap context itself.
; ============================================================================

bits 64
default rel

%include "hotswap.inc"

%define MOCK_LOG_CAP    4096
%define MOCK_OP_FLUSH   1
%define MOCK_OP_DRAIN   2
%define MOCK_OP_INVAL   3
%define MOCK_OP_ICACHE  4
%define MOCK_OP_REBIND  5
%define MOCK_OP_ENQUEUE 6
%define MOCK_OP_SYNC    7
%define MOCK_OP_PROTECT 8
%define MOCK_TP_BACKEND 0x10                ; hs_test_hook point of operation n: MOCK_TP_BACKEND + n

section .bss
global hs_mock_log, hs_mock_log_len, hs_mock_ret, hs_mock_last, hs_mock_corrupt, hs_mock_misaligned, hs_test_hook
global hs_mock_stale, hs_mock_replace, hs_mock_overlap, hs_mock_midseq, hs_mock_loop_failures
global hs_mock_unproved, hs_mock_marked, hs_mock_mark_ctx, hs_mock_scribble
hs_mock_log:        resq MOCK_LOG_CAP * 4   ; { op, HSX_ACTIVE at the time of the call, HSE_BUNDLE_VA (enqueue), 0 }
hs_mock_log_len:    resq 1
hs_mock_ret:        resq 16                 ; status returned by operation n (0 = ok)
hs_mock_last:       resq 16                 ; last dispatch: entry, kernarg, grid_x, lds, barrier; rebind old, new;
                                            ; protect va; then a copy of the launch record the dispatch was given
hs_mock_corrupt:    resq 1                  ; if set: flush_writes flips the low bit of this byte once
hs_mock_scribble:   resq 1                  ; if set (slot + 1): the next rebind first overwrites the launch record of
                                            ; that slot in the table it is given (a backend that fails half-way)
hs_mock_misaligned: resq 1                  ; bit n: operation n was called with a stack that is not 16-byte aligned
hs_test_hook:       resq 1                  ; 0 or void hook(int point, void *ctx)
hs_mock_stale:      resq 1                  ; dispatches of an image that was not published when it was queued
hs_mock_replace:    resq 3                  ; if [0] is set: flush_writes copies [2] bytes from [1] to [0], once
hs_mock_inside:     resq 1                  ; backend operations in progress
hs_mock_overlap:    resq 1                  ; operations entered while another one was in progress
hs_mock_prev_op:    resq 1                  ; the operation before this one
hs_mock_midseq:     resq 1                  ; dispatches / syncs entered right after a drain or an invalidate
hs_mock_loop_failures: resq 1               ; hs_mock_dispatch_loop: calls that did not return 0
hs_mock_unproved:   resq 1                  ; operations entered with a dispatched, undrained image in a reusable cell
hs_mock_mark_ctx:   resq 1                  ; the context the marks below belong to
hs_mock_marked:     resb HS_CELL_CAP        ; cell n was dispatched since the last completed drain

section .text

; mock_enter(eax = op): first thing every operation does.
;   * rsp is 16-byte aligned here exactly when the operation was called the way the SysV
;     convention asks for
;   * the core never runs two operations at once, and never a dispatch inside a control sequence
; Clobbers rax, r10, r11.
mock_enter:
    test rsp,15
    jz .aligned
    lock bts qword [hs_mock_misaligned],rax
.aligned:
    mov r10d,1
    lock xadd [hs_mock_inside],r10
    test r10,r10
    jz .alone
    lock inc qword [hs_mock_overlap]
.alone:
    mov r11,rax
    xchg [hs_mock_prev_op],r11              ; r11 = the operation before this one
    cmp eax,MOCK_OP_ENQUEUE
    je .dispatch
    cmp eax,MOCK_OP_SYNC
    jne .done
.dispatch:
    cmp r11,MOCK_OP_DRAIN
    je .mid
    cmp r11,MOCK_OP_INVAL
    jne .done
.mid:
    lock inc qword [hs_mock_midseq]
.done:
    ; no image that was dispatched since the last completed drain is in a cell that can be reused
    cmp rdi,[hs_mock_mark_ctx]
    jne .scanned
    push rcx
    mov ecx,[rdi+HSX_NCELLS]
    lea r10,[hs_mock_marked]
    lea r11,[rdi+HSX_CELLS]
    test ecx,ecx
    jz .clean
.cell:
    cmp byte [r10],0
    je .next
    mov eax,[r11+HSC_STATE]
    cmp eax,HSC_ACTIVE
    je .next
    cmp eax,HSC_DRAINING
    je .next
    lock inc qword [hs_mock_unproved]
    jmp .clean
.next:
    inc r10
    add r11,HSC_BYTES
    dec ecx
    jnz .cell
.clean:
    pop rcx
.scanned:
    ret

; mock_hook(eax = op, rdi = ctx): a concurrency test may hold the thread inside this operation.
; Preserves every register but rax.
mock_hook:
    push rdi
    push rsi
    push rdx
    push rcx
    push r8
    push r9
    push r10
    push r11
    push rbp
    mov r10,[hs_test_hook]
    test r10,r10
    jz .none
    mov rsi,rdi
    lea edi,[rax+MOCK_TP_BACKEND]
    mov rbp,rsp
    and rsp,-16
    call r10
    mov rsp,rbp
.none:
    pop rbp
    pop r11
    pop r10
    pop r9
    pop r8
    pop rcx
    pop rdx
    pop rsi
    pop rdi
    ret

%macro MOCK_LEAVE 0
    lock dec qword [hs_mock_inside]
    ret
%endmacro

; mock_append(eax = op, rdi = ctx, rsi = extra): append to the call log (dropped when the log is
; full: the test did not read it for a while). Clobbers rax, rcx, rdx, r10.
mock_append:
    mov r10,rax
    mov rax,[hs_mock_log_len]
.claim:
    cmp rax,MOCK_LOG_CAP
    jae .full
    lea rdx,[rax+1]
    lock cmpxchg [hs_mock_log_len],rdx      ; rax = the entry we own when it succeeds, else the new length
    jnz .claim
    lea rdx,[hs_mock_log]
    shl rax,5
    mov [rdx+rax],r10
    mov rcx,[rdi+HSX_ACTIVE]
    mov [rdx+rax+8],rcx
    mov [rdx+rax+16],rsi
.full:
    ret

%macro MOCK_STATUS_OP 2                     ; label, op id
%1:
    mov eax,%2
    call mock_enter
    mov eax,%2
    call mock_hook
    mov eax,%2
    xor esi,esi
    call mock_append
    lea rdx,[hs_mock_ret]
    mov rax,[rdx+%2*8]
    MOCK_LEAVE
%endmacro

mock_flush:
    mov eax,MOCK_OP_FLUSH
    call mock_enter
    mov eax,MOCK_OP_FLUSH
    call mock_hook
    mov eax,MOCK_OP_FLUSH
    xor esi,esi
    call mock_append
    mov rax,[hs_mock_corrupt]
    test rax,rax
    jz .replace
    xor byte [rax],1
    mov qword [hs_mock_corrupt],0
.replace:
    ; other bytes reach GPU-visible memory than the ones that were verified
    mov rax,[hs_mock_replace]
    test rax,rax
    jz .r
    push rdi
    push rsi
    mov rdi,rax
    mov rsi,[hs_mock_replace+8]
    mov rcx,[hs_mock_replace+16]
    rep movsb
    pop rsi
    pop rdi
    mov qword [hs_mock_replace],0
.r:
    xor eax,eax
    MOCK_LEAVE

mock_drain:
    mov eax,MOCK_OP_DRAIN
    call mock_enter
    mov eax,MOCK_OP_DRAIN
    call mock_hook
    mov eax,MOCK_OP_DRAIN
    xor esi,esi
    call mock_append
    lea rdx,[hs_mock_ret]
    mov rax,[rdx+MOCK_OP_DRAIN*8]
    test rax,rax
    js .failed
    ; the queue is idle: no packet names any image any more
    cmp rdi,[hs_mock_mark_ctx]
    jne .failed
    push rdi
    push rax
    lea rdi,[hs_mock_marked]
    mov ecx,HS_CELL_CAP
    xor eax,eax
    rep stosb
    pop rax
    pop rdi
.failed:
    MOCK_LEAVE

MOCK_STATUS_OP mock_inval,  MOCK_OP_INVAL
MOCK_STATUS_OP mock_icache, MOCK_OP_ICACHE
MOCK_STATUS_OP mock_sync,   MOCK_OP_SYNC

mock_rebind:
    mov eax,MOCK_OP_REBIND
    call mock_enter
    mov eax,MOCK_OP_REBIND
    call mock_hook
    lea r8,[hs_mock_last]
    mov [r8+40],rsi
    mov [r8+48],rdx
    mov rax,[hs_mock_scribble]
    test rax,rax
    jz .kept
    mov qword [hs_mock_scribble],0
    dec rax
    shl rax,HSE_SHIFT
    not qword [rdx+HST_ENTRIES+rax+HSE_BUNDLE_VA]
    not dword [rdx+HST_ENTRIES+rax+HSE_GENERATION]
.kept:
    mov eax,MOCK_OP_REBIND
    xor esi,esi
    call mock_append
    lea rdx,[hs_mock_ret]
    mov rax,[rdx+MOCK_OP_REBIND*8]
    MOCK_LEAVE

; (rdi=ctx, rsi=launch record, rdx=kernarg, ecx=grid_x, r8d=lds_bytes, r9d=barrier)
mock_enqueue:
    mov eax,MOCK_OP_ENQUEUE
    call mock_enter
    mov eax,MOCK_OP_ENQUEUE
    call mock_hook                          ; a concurrency test may hold the dispatch here
    ; the launch record as it is NOW: the packets a real backend writes are built from it
    lea r10,[hs_mock_last]
    mov [r10+0],rsi
    mov [r10+8],rdx
    mov ecx,ecx
    mov [r10+16],rcx
    mov r8d,r8d
    mov [r10+24],r8
    movsxd r9,r9d
    mov [r10+32],r9
    xor ecx,ecx
.copy:
    mov rax,[rsi+rcx*8]
    mov [r10+64+rcx*8],rax
    inc ecx
    cmp ecx,HSE_BYTES / 8
    jb .copy
    ; the image must be the published one of its slot right now: its cell is ACTIVE, or it is a golden
    mov eax,[rsi+HSE_CELL]
    cmp eax,HS_CELL_GOLDEN
    je .published
    shl rax,HSC_SHIFT
    cmp dword [rdi+HSX_CELLS+rax+HSC_STATE],HSC_ACTIVE
    je .published
    lock inc qword [hs_mock_stale]
.published:
    ; a packet names this image from now until a drain completes
    cmp rdi,[hs_mock_mark_ctx]
    je .mark
    push rdi
    push rcx
    lea rdi,[hs_mock_marked]
    mov ecx,HS_CELL_CAP
    xor eax,eax
    rep stosb                               ; marks of another context: forget them
    pop rcx
    pop rdi
    mov [hs_mock_mark_ctx],rdi
.mark:
    mov eax,[rsi+HSE_CELL]
    cmp eax,HS_CELL_GOLDEN
    je .marked
    lea r10,[hs_mock_marked]
    mov byte [r10+rax],1
.marked:
    mov eax,MOCK_OP_ENQUEUE
    mov rsi,[rsi+HSE_BUNDLE_VA]
    call mock_append
    lea rdx,[hs_mock_ret]
    mov rax,[rdx+MOCK_OP_ENQUEUE*8]
    MOCK_LEAVE

mock_protect:
    mov eax,MOCK_OP_PROTECT
    call mock_enter
    mov eax,MOCK_OP_PROTECT
    call mock_hook
    lea r8,[hs_mock_last]
    mov [r8+56],rsi
    mov eax,MOCK_OP_PROTECT
    xor esi,esi
    call mock_append
    lea rdx,[hs_mock_ret]
    mov rax,[rdx+MOCK_OP_PROTECT*8]
    MOCK_LEAVE

; ----------------------------------------------------------------------------
; hs_mock_dispatch_loop(rdi=ctx, esi=slot, rdx=stop) -> rax = dispatches made
; A dispatch thread that never leaves native code: hs_enqueue + hs_sync, until the
; qword at `stop` is not 0. hs_mock_loop_failures counts calls that did not return 0.
; ----------------------------------------------------------------------------
extern hs_enqueue
extern hs_sync
global hs_mock_dispatch_loop
hs_mock_dispatch_loop:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8
    mov rbx,rdi
    mov r12d,esi
    mov r13,rdx
    xor r14d,r14d
.next:
    cmp qword [r13],0
    jne .done
    mov rdi,rbx
    mov esi,r12d
    mov edx,0x1000
    mov ecx,1003
    mov r8d,HS_BAR_DEFAULT
    xor r9d,r9d
    call hs_enqueue
    test rax,rax
    jz .queued
    lock inc qword [hs_mock_loop_failures]
.queued:
    mov rdi,rbx
    call hs_sync
    test rax,rax
    jz .synced
    lock inc qword [hs_mock_loop_failures]
.synced:
    inc r14
    jmp .next
.done:
    mov rax,r14
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; MOCK_BACKEND label, caps, target id, queue kind, with_rebind_and_protect
%macro MOCK_BACKEND 5
align 16, db 0
global %1
%1:
    dd 0x7E570000 + (%3)
    dd (%2)
    dd (%3)
    dd (%4)
    HSB_OP %1, mock_flush
    HSB_OP %1, mock_drain
    HSB_OP %1, mock_inval
    HSB_OP %1, mock_icache
%if %5
    HSB_OP %1, mock_rebind
%else
    dq 0
%endif
    HSB_OP %1, mock_enqueue
    HSB_OP %1, mock_sync
%if %5
    HSB_OP %1, mock_protect
%else
    dq 0
%endif
%endmacro

%define MOCK_CAPS (HSB_CAP_RSRC3 | HSB_CAP_HDP | HSB_CAP_LDS_DYN)

; hs_mock_backend_<t>: the queue kind the Plasm runtime of target t uses (direct PM4 on the
; RDNA targets, AQL on the CDNA targets); _legacy_<t>: the same without per-image RSRC3
%assign t 1
%rep KB_TGT_COUNT
%if t >= KB_TGT_GFX950
%assign q KB_Q_AQL
%else
%assign q KB_Q_PM4
%endif
    MOCK_BACKEND hs_mock_backend_ %+ t, MOCK_CAPS, t, q, 0
    MOCK_BACKEND hs_mock_backend_legacy_ %+ t, HSB_CAP_HDP | HSB_CAP_LDS_DYN, t, q, 0
%assign t t+1
%endrep
; gfx1250 through its AQL runtime
    MOCK_BACKEND hs_mock_backend_gfx1250_aql, MOCK_CAPS, KB_TGT_GFX1250, KB_Q_AQL, 0
; everything a backend can offer, with the two optional operations
    MOCK_BACKEND hs_mock_backend_full, MOCK_CAPS | HSB_CAP_CODE_RO | HSB_CAP_SCRATCH, KB_TGT_GFX1201, KB_Q_PM4, 1
; a backend that launches with the static LDS size only
    MOCK_BACKEND hs_mock_backend_static_lds, HSB_CAP_RSRC3 | HSB_CAP_HDP, KB_TGT_GFX1201, KB_Q_PM4, 0
; queue kinds hs_init must refuse: one the target is not qualified for, and none at all
    MOCK_BACKEND hs_mock_backend_bad_queue, MOCK_CAPS, KB_TGT_GFX1201, KB_Q_AQL, 0
    MOCK_BACKEND hs_mock_backend_no_queue, MOCK_CAPS, KB_TGT_GFX1201, 0, 0
    MOCK_BACKEND hs_mock_backend_cdna_pm4, MOCK_CAPS, KB_TGT_GFX950, KB_Q_PM4, 0

; Layout of the includes, as { name, value } pairs; read by the Python tests.
%macro LAYOUT 2
    dq %%name, %2
[section .rodata]
%%name: db %1, 0
__SECT__
%endmacro

section .data
global hs_test_cpu
hs_test_cpu:        dd 0xFFFFFFFF           ; HS_CPU_* that hs_cpu_features of the unit-test build may report
                    dd 0
global hs_layout
hs_layout:
    LAYOUT 'HS_SLOT_CAP', HS_SLOT_CAP
    LAYOUT 'HS_CELL_CAP', HS_CELL_CAP
    LAYOUT 'HSX_BYTES', HSX_BYTES
    LAYOUT 'HSX_ACTIVE', HSX_ACTIVE
    LAYOUT 'HSX_GATE', HSX_GATE
    LAYOUT 'HSX_CLOSING', HSX_CLOSING
    LAYOUT 'HSX_STATE', HSX_STATE
    LAYOUT 'HSX_NSLOTS', HSX_NSLOTS
    LAYOUT 'HSX_EPOCH_SEQ', HSX_EPOCH_SEQ
    LAYOUT 'HSX_GOLD_USED', HSX_GOLD_USED
    LAYOUT 'HSX_NCELLS', HSX_NCELLS
    LAYOUT 'HSX_NEXT_CELL', HSX_NEXT_CELL
    LAYOUT 'HSX_POLICY', HSX_POLICY
    LAYOUT 'HSX_CAPS', HSX_CAPS
    LAYOUT 'HSX_QUEUE', HSX_QUEUE
    LAYOUT 'HSX_DRAINING', HSX_DRAINING
    LAYOUT 'HSX_CPU', HSX_CPU
    LAYOUT 'HSX_SPARE_DIFF', HSX_SPARE_DIFF
    LAYOUT 'HSX_EVOLVED', HSX_EVOLVED
    LAYOUT 'HS_SPARE_UNSYNCED', HS_SPARE_UNSYNCED
    LAYOUT 'HS_CPU_SHA', HS_CPU_SHA
    LAYOUT 'HS_CPU_SSE42', HS_CPU_SSE42
    LAYOUT 'HSX_SPARE', HSX_SPARE
    LAYOUT 'HSX_STAT_STAGES', HSX_STAT_STAGES
    LAYOUT 'HSX_STAT_COMMITS', HSX_STAT_COMMITS
    LAYOUT 'HSX_STAT_ROLLBACKS', HSX_STAT_ROLLBACKS
    LAYOUT 'HSX_STAT_REJECTS', HSX_STAT_REJECTS
    LAYOUT 'HSX_LAST_STAGE_TSC', HSX_LAST_STAGE_TSC
    LAYOUT 'HSX_LAST_SWAP_TSC', HSX_LAST_SWAP_TSC
    LAYOUT 'HSX_REG', HSX_REG
    LAYOUT 'HSX_CELLS', HSX_CELLS
    LAYOUT 'HSX_TBL_GOLDEN', HSX_TBL_GOLDEN
    LAYOUT 'HSX_TBL_A', HSX_TBL_A
    LAYOUT 'HSX_TBL_B', HSX_TBL_B
    LAYOUT 'HST_EPOCH', HST_EPOCH
    LAYOUT 'HST_NSLOTS', HST_NSLOTS
    LAYOUT 'HST_FLAGS', HST_FLAGS
    LAYOUT 'HST_ENTRIES', HST_ENTRIES
    LAYOUT 'HST_BYTES', HST_BYTES
    LAYOUT 'HSE_BUNDLE_VA', HSE_BUNDLE_VA
    LAYOUT 'HSE_GENERATION', HSE_GENERATION
    LAYOUT 'HSE_RSRC1', HSE_RSRC1
    LAYOUT 'HSE_RSRC2', HSE_RSRC2
    LAYOUT 'HSE_RSRC3', HSE_RSRC3
    LAYOUT 'HSE_LDS_BYTES', HSE_LDS_BYTES
    LAYOUT 'HSE_WG_SIZE', HSE_WG_SIZE
    LAYOUT 'HSE_GRID_MUL', HSE_GRID_MUL
    LAYOUT 'HSE_GRID_SHR', HSE_GRID_SHR
    LAYOUT 'HSE_BARRIER', HSE_BARRIER
    LAYOUT 'HSE_WAVE', HSE_WAVE
    LAYOUT 'HSE_FLAGS', HSE_FLAGS
    LAYOUT 'HSE_KERNARG_BYTES', HSE_KERNARG_BYTES
    LAYOUT 'HSE_SCRATCH_BYTES', HSE_SCRATCH_BYTES
    LAYOUT 'HSE_CELL', HSE_CELL
    LAYOUT 'HSE_LDS_DYN_MAX', HSE_LDS_DYN_MAX
    LAYOUT 'HSE_BYTES', HSE_BYTES
    LAYOUT 'HSR_GOLDEN_VA', HSR_GOLDEN_VA
    LAYOUT 'HSR_CONTRACT', HSR_CONTRACT
    LAYOUT 'HSR_ACTIVE_CELL', HSR_ACTIVE_CELL
    LAYOUT 'HSR_COMMITS', HSR_COMMITS
    LAYOUT 'HSR_ROLLBACKS', HSR_ROLLBACKS
    LAYOUT 'HSR_STAGES', HSR_STAGES
    LAYOUT 'HSR_REJECTS', HSR_REJECTS
    LAYOUT 'HSR_BYTES', HSR_BYTES
    LAYOUT 'HSC_STATE', HSC_STATE
    LAYOUT 'HSC_SLOT', HSC_SLOT
    LAYOUT 'HSC_ENTRY', HSC_ENTRY
    LAYOUT 'HSC_BYTES', HSC_BYTES
    LAYOUT 'HSC_FREE', HSC_FREE
    LAYOUT 'HSC_STAGED', HSC_STAGED
    LAYOUT 'HSC_ACTIVE', HSC_ACTIVE
    LAYOUT 'HSC_RETIRED', HSC_RETIRED
    LAYOUT 'HSC_DRAINING', HSC_DRAINING
    LAYOUT 'HSI_BYTES', HSI_BYTES
    LAYOUT 'HSI_CAPS', HSI_CAPS
    LAYOUT 'HSB_BYTES', HSB_BYTES
    LAYOUT 'HSB_CAPS', HSB_CAPS
    LAYOUT 'HSB_QUEUE', HSB_QUEUE
    LAYOUT 'HSB_CAP_RSRC3', HSB_CAP_RSRC3
    LAYOUT 'HSB_CAP_HDP', HSB_CAP_HDP
    LAYOUT 'HSB_CAP_CODE_RO', HSB_CAP_CODE_RO
    LAYOUT 'HSB_CAP_LDS_DYN', HSB_CAP_LDS_DYN
    LAYOUT 'HSB_CAP_SCRATCH', HSB_CAP_SCRATCH
    LAYOUT 'HSB_CAP_RUNTIME', HSB_CAP_RUNTIME
    LAYOUT 'HS_POL_REQUIRE_VERIFIED', HS_POL_REQUIRE_VERIFIED
    LAYOUT 'HS_POL_REQUIRE_CODE_RO', HS_POL_REQUIRE_CODE_RO
    LAYOUT 'KB_F_GOLDEN', KB_F_GOLDEN
    LAYOUT 'KB_F_CANDIDATE', KB_F_CANDIDATE
    LAYOUT 'KB_F_NONCANONICAL', KB_F_NONCANONICAL
    LAYOUT 'KB_F_KNOWN', KB_F_KNOWN
    LAYOUT 'KB_Q_PM4', KB_Q_PM4
    LAYOUT 'KB_Q_AQL', KB_Q_AQL
    LAYOUT 'HSB_FLUSH_WRITES', HSB_FLUSH_WRITES
    LAYOUT 'HSB_DRAIN', HSB_DRAIN
    LAYOUT 'HSB_INVALIDATE', HSB_INVALIDATE
    LAYOUT 'HSB_FLUSH_ICACHE', HSB_FLUSH_ICACHE
    LAYOUT 'HSB_REBIND', HSB_REBIND
    LAYOUT 'HSB_ENQUEUE', HSB_ENQUEUE
    LAYOUT 'HSB_SYNC', HSB_SYNC
    LAYOUT 'HSB_PROTECT', HSB_PROTECT
    LAYOUT 'KB_HDR_OFF', KB_HDR_OFF
    LAYOUT 'KB_HDR_BYTES', KB_HDR_BYTES
    LAYOUT 'KB_CODE_OFF', KB_CODE_OFF
    LAYOUT 'KB_MAGIC', KB_MAGIC
    LAYOUT 'KB_MAGIC_OFF', KB_MAGIC_OFF
    LAYOUT 'KB_ABI', KB_ABI
    LAYOUT 'KB_HDR_SIZE', KB_HDR_SIZE
    LAYOUT 'KB_TARGET', KB_TARGET
    LAYOUT 'KB_WAVE', KB_WAVE
    LAYOUT 'KB_QUEUE', KB_QUEUE
    LAYOUT 'KB_FLAGS', KB_FLAGS
    LAYOUT 'KB_GENERATION', KB_GENERATION
    LAYOUT 'KB_SLOT', KB_SLOT
    LAYOUT 'KB_CONTRACT', KB_CONTRACT
    LAYOUT 'KB_BUNDLE_BYTES', KB_BUNDLE_BYTES
    LAYOUT 'KB_CODE_BYTES', KB_CODE_BYTES
    LAYOUT 'KB_RSRC1', KB_RSRC1
    LAYOUT 'KB_RSRC2', KB_RSRC2
    LAYOUT 'KB_RSRC3', KB_RSRC3
    LAYOUT 'KB_KCP', KB_KCP
    LAYOUT 'KB_RSRC3_KIND', KB_RSRC3_KIND
    LAYOUT 'KB_BARRIER', KB_BARRIER
    LAYOUT 'KB_VGPRS', KB_VGPRS
    LAYOUT 'KB_SGPRS', KB_SGPRS
    LAYOUT 'KB_AGPRS', KB_AGPRS
    LAYOUT 'KB_USER_SGPRS', KB_USER_SGPRS
    LAYOUT 'KB_USER_SGPRS_KERNARG', KB_USER_SGPRS_KERNARG
    LAYOUT 'KB_LDS_BYTES', KB_LDS_BYTES
    LAYOUT 'KB_LDS_DYN_MAX', KB_LDS_DYN_MAX
    LAYOUT 'KB_SCRATCH_BYTES', KB_SCRATCH_BYTES
    LAYOUT 'KB_KERNARG_BYTES', KB_KERNARG_BYTES
    LAYOUT 'KB_WG_SIZE', KB_WG_SIZE
    LAYOUT 'KB_GRID_MUL', KB_GRID_MUL
    LAYOUT 'KB_GRID_SHR', KB_GRID_SHR
    LAYOUT 'KB_GUARD', KB_GUARD
    LAYOUT 'KB_ISA_HASH', KB_ISA_HASH
    LAYOUT 'KB_RULESET', KB_RULESET
    LAYOUT 'KB_SOURCE_HASH', KB_SOURCE_HASH
    LAYOUT 'KB_NAME', KB_NAME
    LAYOUT 'KB_RSVD', KB_RSVD
    LAYOUT 'KB_CRC', KB_CRC
    LAYOUT 'KB_GUARD_BYTES', KB_GUARD_BYTES
    LAYOUT 'KB_RULESET_HASH', KB_RULESET_HASH
    LAYOUT 'KB_TGT_COUNT', KB_TGT_COUNT
    LAYOUT 'KBT_BYTES', KBT_BYTES
    LAYOUT 'KR_MAGIC', KR_MAGIC
    LAYOUT 'KR_VERSION', KR_VERSION
    LAYOUT 'KR_MAGIC_OFF', KR_MAGIC_OFF
    LAYOUT 'KR_VERSION_OFF', KR_VERSION_OFF
    LAYOUT 'KR_RULESET', KR_RULESET
    LAYOUT 'KR_DIGEST', KR_DIGEST
    LAYOUT 'KR_BYTES', KR_BYTES
    LAYOUT 'HS_E_ARG', HS_E_ARG
    LAYOUT 'HS_E_STATE', HS_E_STATE
    LAYOUT 'HS_E_SLOT', HS_E_SLOT
    LAYOUT 'HS_E_NOSPACE', HS_E_NOSPACE
    LAYOUT 'HS_E_TOOBIG', HS_E_TOOBIG
    LAYOUT 'HS_E_SIZE', HS_E_SIZE
    LAYOUT 'HS_E_MAGIC', HS_E_MAGIC
    LAYOUT 'HS_E_ABI', HS_E_ABI
    LAYOUT 'HS_E_TARGET', HS_E_TARGET
    LAYOUT 'HS_E_FLAGS', HS_E_FLAGS
    LAYOUT 'HS_E_UNVERIFIED', HS_E_UNVERIFIED
    LAYOUT 'HS_E_GENERATION', HS_E_GENERATION
    LAYOUT 'HS_E_DESC', HS_E_DESC
    LAYOUT 'HS_E_RSRC3', HS_E_RSRC3
    LAYOUT 'HS_E_REGS', HS_E_REGS
    LAYOUT 'HS_E_LDS', HS_E_LDS
    LAYOUT 'HS_E_LAUNCH', HS_E_LAUNCH
    LAYOUT 'HS_E_CRC', HS_E_CRC
    LAYOUT 'HS_E_CONTRACT', HS_E_CONTRACT
    LAYOUT 'HS_E_PINNED', HS_E_PINNED
    LAYOUT 'HS_E_READBACK', HS_E_READBACK
    LAYOUT 'HS_E_BADIMAGE', HS_E_BADIMAGE
    LAYOUT 'HS_E_DRAIN', HS_E_DRAIN
    LAYOUT 'HS_E_ICACHE', HS_E_ICACHE
    LAYOUT 'HS_E_REBIND', HS_E_REBIND
    LAYOUT 'HS_E_EMPTY', HS_E_EMPTY
    LAYOUT 'HS_E_BUSY', HS_E_BUSY
    LAYOUT 'HS_E_BACKEND', HS_E_BACKEND
    LAYOUT 'HS_E_PENDING', HS_E_PENDING
    LAYOUT 'HS_E_NOROOM', HS_E_NOROOM
    LAYOUT 'HS_E_SCRATCH', HS_E_SCRATCH
    LAYOUT 'HS_E_MODE', HS_E_MODE
    LAYOUT 'HS_E_CPU', HS_E_CPU
    LAYOUT 'KD_RSRC1_DENY', KD_RSRC1_DENY
    LAYOUT 'KD_RSRC1_DENY_GFX9', KD_RSRC1_DENY_GFX9
    LAYOUT 'KD_RSRC2_DENY', KD_RSRC2_DENY
    dq 0, 0
