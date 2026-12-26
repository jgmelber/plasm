; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; tools/prof/plasm_prof.inc - Plasm per-dispatch GPU profiler: shared ABI
;
; Included by the portable core (plasm_prof.asm), by hardware backends
; (e.g. arch/gfx1250/runtime/kfd_mgpu.asm) and by engine code that sets tags or
; host ranges. Define PLASM_PROF_EXTERN before including it from a file
; that does not contain the core, so the core symbols become externs.
;
; Enabling (environment, read once by prof_init from /proc/self/environ):
;   PLASM_KPROF=1      profile dispatches enqueued while g_prof_step > 0
;                      (engine decode/serve steps; skips CLI prompt prefill)
;   PLASM_KPROF=2      profile every dispatch
;   PLASM_KPROF_OUT=f  record file (default ./plasm_kprof.bin)
; Backend knobs (gfx1250 kfd_mgpu.asm): PLASM_KPROF_SIG=gtt puts the signal
; rings in coherent system memory instead of per-GPU VRAM (default; GTT adds
; host-fabric barrier overhead); PLASM_KPROF_QPROP=0 leaves the queue's
; ENABLE_PROFILING bit clear (diagnostic: the CP then writes no timestamps).
; With PLASM_KPROF unset or 0 nothing is allocated, no signal is attached to
; any packet, and every hook costs one not-taken branch (or one plain store
; for the tag macros).
;
; Core ABI (all functions preserve every register except rax and flags):
;   prof_init(edi = n_queues)                       -> eax = 1 enabled, 0 off
;   prof_backend_attach(rdi = &ProfBackend)         -> eax = 0 ok, <0 off
;   prof_register_kernel(rdi = code_va, rsi = cstr) -> void
;   prof_tag(edi = layer, esi = phase, edx = step)  -> void (step -1 = keep)
;   prof_host_begin(rdi = cstr) / prof_host_end(rdi = cstr) / prof_host_mark
;   prof_dispatch_signal(edi = queue, rsi = code_va, edx = flags,
;                        ecx = grid_x, r8d = wg_x, r9d = tag)
;                                                   -> rax = signal VA or 0
;   prof_sync_point()      after a full device sync: harvest when the rings
;                          are a quarter full (PROF_HARVEST_AT)
;   prof_flush()           harvest everything completed, recalibrate, write
;   prof_fini()            prof_flush + close
;   prof_getenv(rsi = "KEY=")   -> rax = value cstr or 0 (environment as read by prof_init)
; ============================================================================

%ifndef PLASM_PROF_INC
%define PLASM_PROF_INC

; --- Phase ids (byte 1 of g_prof_tag) ---
%define PROF_PH_NONE         0
%define PROF_PH_PREFILL      1      ; CLI B=1 prompt prefill (muse_forward_token)
%define PROF_PH_DRAFT        2      ; CLI DFlash2 draft (df_draft_b8/b16)
%define PROF_PH_VERIFY       3      ; CLI B=8 verify forward (muse_forward_b8)
%define PROF_PH_VERIFY_LM    4      ; CLI verify final norm + lm_head + argmax
%define PROF_PH_CB_FWD       8      ; --serve CB target forward (muse_cb_forward_816b)
%define PROF_PH_CB_LM        9      ; --serve CB final norm + lm_head
%define PROF_PH_CB_DRAFT     10     ; --serve CB DFlash2 step (muse_cb_dflash2_step)

; g_prof_tag layout: [7:0] layer (0xFF = none), [15:8] phase, [31:16] aux
; (CB forward: M tokens).

; --- Dispatch flags (prof_dispatch_signal edx) ---
%define PROF_F_BARRIER       0x01   ; packet waits for the previous one
%define PROF_F_INCOMPLETE    0x02   ; set by the core: signal not consumed at harvest
%define PROF_F_REPLAY        0x04   ; packet came from a recorded IB

; --- Ring geometry ---
%define PROF_MAX_QUEUES      16
%define PROF_RING_LOG2       14
%define PROF_RING            (1 << PROF_RING_LOG2)  ; signal slots per queue
%define PROF_RING_MASK       (PROF_RING - 1)
%define PROF_HARVEST_AT      (PROF_RING / 4)        ; prof_sync_point threshold
%define PROF_BLOB_BYTES      4096                   ; code bytes captured per new code VA

; --- Backend descriptor (filled by the backend, passed to prof_backend_attach) ---
struc ProfBackend
    .name:          resq 1      ; +0x00 cstr, e.g. "gfx1250-kfd-aql"
    .sig_base:      resq 1      ; +0x08 VA of n_queues * PROF_RING signal slots (CPU+GPU visible)
    .slot_bytes:    resd 1      ; +0x10 bytes per signal slot (64 for amd_signal_t)
    .value_off:     resd 1      ; +0x14 i64 completion value (core writes 1, device decrements to 0)
                                ;       value/start/end must be qwords inside the first 48 bytes
    .start_off:     resd 1      ; +0x18 u64 device start timestamp
    .end_off:       resd 1      ; +0x1C u64 device end timestamp
    .clock_fn:      resq 1      ; +0x20 fn(edi = queue, rsi = u64 out[4]) -> eax 0 ok
                                ;       out = {device_ticks, host_raw_ns, host_boot_ns, host_freq}
    .n_queues:      resd 1      ; +0x28
    .ticks_hz:      resd 1      ; +0x2C nominal device tick rate (0 = unknown; tool fits it)
    .sig_bases:     resq 1      ; +0x30 optional u64[n_queues] per-queue ring VAs (0 = sig_base + q * ring bytes)
endstruc

; --- Record file format (little endian, all records start with header qword q0) ---
;   q0 = kind[7:0] | queue[15:8] | flags[23:16] | reserved[31:24] | aux32[63:32]
; kind 1 DISPATCH (7 qwords): aux=tag, q1 start ticks, q2 end ticks, q3 code VA,
;        q4 host TSC at enqueue/copy, q5 step[31:0] | grid_x[63:32], q6 wg_x
; kind 2 HOST (4 qwords): flags 0 begin / 1 end / 2 mark, aux=tag, q1 TSC,
;        q2 name ptr (see kind 3), q3 step
; kind 3 STRING: q1 ptr, q2 nbytes, then ceil(nbytes/8) qwords
; kind 4 KERNEL NAME: q1 code VA, q2 nbytes, then the name bytes (padded)
; kind 5 CODE BLOB: queue, q1 code VA, q2 nbytes, then nbytes of code object
; kind 6 CALIB (9 qwords): queue, q1 device ticks, q2 host raw ns, q3 host boot ns,
;        q4 host freq, q5 CLOCK_MONOTONIC before, q6 after, q7 TSC before, q8 after
; kind 7 FILE HEADER (8 qwords): q1 magic 'PLASMPRF', q2 version, q3 n_queues,
;        q4 PROF_RING, q5 PROF_BLOB_BYTES, q6 pid, q7 mode
; kind 8 STATS (4 qwords): q1 dropped dispatches, q2 TSC, q3 step
; kind 9 BACKEND: q1 ticks_hz, q2 nbytes, then backend name bytes
%define PROF_K_DISPATCH      1
%define PROF_K_HOST          2
%define PROF_K_STRING        3
%define PROF_K_KNAME         4
%define PROF_K_BLOB          5
%define PROF_K_CALIB         6
%define PROF_K_HEADER        7
%define PROF_K_STATS         8
%define PROF_K_BACKEND       9
%define PROF_FILE_VERSION    1

%ifdef PLASM_PROF_EXTERN
extern g_prof_on
extern g_prof_tag
extern g_prof_step
extern prof_tag
extern prof_register_kernel
extern prof_host_begin
extern prof_host_end
extern prof_host_mark
extern prof_flush
extern prof_getenv
%endif

; --- Engine hook macros -------------------------------------------------------
; Tag macros are plain stores (no branch); they run whether profiling is on or not.
%macro PROF_PHASE 1             ; phase id; resets layer to 0xFF, keeps aux
    mov     word [g_prof_tag], (((%1) << 8) | 0xFF)
%endmacro
%macro PROF_LAYER 1             ; 8-bit register or imm8
    mov     byte [g_prof_tag], %1
%endmacro
%macro PROF_AUX 1               ; 16-bit register or imm16
    mov     word [g_prof_tag + 2], %1
%endmacro
%macro PROF_STEP 0
    inc     dword [g_prof_step]
%endmacro
; Host ranges: one not-taken branch when profiling is off; all registers kept.
%macro PROF_HOST 2              ; PROF_HOST prof_host_begin|prof_host_end|prof_host_mark, name_label
    cmp     dword [g_prof_on], 0
    je      %%skip
    push    rdi
    lea     rdi, [%2]
    call    %1
    pop     rdi
%%skip:
%endmacro

%endif
