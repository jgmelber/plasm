; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; hotswap/hotswap.inc - live kernel hot-swap: slot table, epochs, backend contract
; Pure x86-64 NASM, no libc, no C. The same core (hotswap/hotswap_core.asm) runs
; in the zero-libc Linux /dev/kfd engines and in the bare-metal UEFI image; a
; runtime plugs in through a backend descriptor (HSB_*): six operations plus two
; optional ones.
;
; Data plane (what a dispatch reads; immutable once published)
;   bundle        one immutable code object (hotswap/kbundle.inc) in a cell of its own
;   epoch table   HS_SLOT_CAP launch records (HSE_*), one per kernel slot
;   HSX_ACTIVE    the ONE mutable word: pointer to the current epoch table
;
; Control plane (one control thread, never read by a dispatch)
;   registry      per slot: golden image, contract, counters
;   cells         staging arena bookkeeping + the prepared launch record of each image
;
; A swap publishes a complete new epoch table with one atomic 64-bit store, at a
; drained batch boundary. A dispatch takes everything (code address, RSRC1/2/3,
; LDS, launch shape) from the table HSX_ACTIVE points to, so it can never pair new
; code with old resources. No queued PM4 or AQL packet is ever edited.
;
; Life cycle
;   hs_init          set up the tables and the two code regions
;   hs_golden        install the reviewed baseline image of a slot      (before hs_seal)
;   hs_seal          make the goldens immutable and publish epoch 1
;   hs_stage         validate + copy a candidate into a fresh cell      (nothing published)
;   hs_commit        prove the queue idle, order the cache invalidate, publish   (the swap)
;   hs_rollback      publish the golden image of one slot again
;   hs_rollback_all  publish the golden table itself with one store, before anything
;                    else; then prove the queue idle and order the cache invalidate
;   hs_quiesce       the same proof and invalidate, after a rollback whose proof failed
;   hs_release       give a staged or retired cell back
;   hs_enqueue       dispatch a slot through the published epoch
;   hs_sync          kick and wait for everything queued
;
; The admission gate, the rule for reclaiming a cell, the sequence of hs_commit step by step
; and what a swap costs: docs/HOTSWAP.md ("Life cycle", "Dispatch admission and reclamation").
; ============================================================================

%ifndef PLASM_HOTSWAP_INC
%define PLASM_HOTSWAP_INC

%include "kbundle.inc"

; --- capacities (build parameters) ---------------------------------------------
%ifndef HS_SLOT_CAP
%define HS_SLOT_CAP         256             ; kernel slots per epoch table
%endif
%ifndef HS_CELL_CAP
%define HS_CELL_CAP         256             ; staging cells (resident candidate images)
%endif
%if HS_SLOT_CAP < 128
%error "hotswap.inc: HS_SLOT_CAP must be at least 128 (the engines use up to 86 slots today)"
%endif
%if HS_CELL_CAP < 4
%error "hotswap.inc: HS_CELL_CAP must be at least 4"
%endif

; --- status codes: 0 = ok, negative = refused (nothing was published) ------------
%define HS_OK               0
%define HS_E_ARG            -1              ; bad argument or configuration
%define HS_E_STATE          -2              ; wrong life-cycle state for this call
%define HS_E_SLOT           -3              ; slot out of range, empty, taken, or image built for another slot
%define HS_E_NOSPACE        -4              ; golden region or staging arena is full
%define HS_E_TOOBIG         -5              ; image + guard does not fit a staging cell
%define HS_E_SIZE           -6              ; size fields are inconsistent
%define HS_E_MAGIC          -7              ; not a kernel bundle
%define HS_E_ABI            -8              ; unsupported bundle ABI version
%define HS_E_TARGET         -9              ; built for another GPU target, wave size or queue kind
%define HS_E_FLAGS          -10             ; golden/candidate flags do not fit the call, or reserved bits set
%define HS_E_UNVERIFIED     -11             ; no static-gate receipt for these bytes (or from another rule set)
%define HS_E_GENERATION     -12             ; generation 0 is the golden and only the golden
%define HS_E_DESC           -13             ; header and kernel descriptor disagree, or the descriptor uses a reserved
                                            ; field or preloads more than the kernarg pointer
%define HS_E_RSRC3          -14             ; RSRC3 not valid for the target or not programmable by the backend
%define HS_E_REGS           -15             ; register counts: more declared than RSRC1 allocates, or more allocated
                                            ; than the target has
%define HS_E_LDS            -16             ; LDS size out of range, or a per-launch size the backend cannot program
%define HS_E_LAUNCH         -17             ; launch record out of range
%define HS_E_CRC            -18             ; image checksum mismatch
%define HS_E_CONTRACT       -19             ; candidate has another kernarg/effect contract than the slot
%define HS_E_PINNED         -20             ; candidate changes RSRC bits that are pinned to the golden
%define HS_E_READBACK       -21             ; image in GPU-visible memory differs from the verified source
%define HS_E_BADIMAGE       -22             ; not a resident image of this slot
%define HS_E_DRAIN          -23             ; queue did not drain
%define HS_E_ICACHE         -24             ; cache invalidate is not in effect for the next dispatch
%define HS_E_REBIND         -25             ; backend could not re-record its baked streams (hs_commit: nothing was
                                            ; published; hs_rollback_all: the golden table is published)
%define HS_E_EMPTY          -26             ; slot has no image
%define HS_E_BUSY           -27             ; image is published
%define HS_E_BACKEND        -28             ; backend operation failed
%define HS_E_PENDING        -29             ; image was unpublished, but the queue has not been proved idle since
%define HS_E_NOROOM         -30             ; command queue full and not being consumed: nothing was queued
%define HS_E_SCRATCH        -31             ; image needs scratch memory, which the backend does not provision
%define HS_E_MODE           -32             ; RSRC1/RSRC2 set a priority, privilege, debug, trap or exception bit
%define HS_E_CPU            -33             ; hs_init: the host processor lacks SSE4.2 or SSE4.1 (HS_CPU_SSE42)

; --- life-cycle states ------------------------------------------------------------
%define HS_ST_NONE          0
%define HS_ST_INIT          1               ; goldens may be registered
%define HS_ST_LIVE          2               ; sealed: goldens immutable, epochs published

; --- policy bits (HSI_POLICY) -------------------------------------------------------
%define HS_POL_REQUIRE_VERIFIED 0x1         ; refuse images without a static-gate receipt (KR_*) for their exact bytes
%define HS_POL_REQUIRE_CODE_RO  0x2         ; refuse a context whose code regions the GPU can write

; --- host processor (HSX_CPU, hs_cpu_features) ----------------------------------------------
; The loader needs SSE4.2 and SSE4.1: crc32 for the image checksum, movntdqa for the read-back
; of an installed image. hs_init refuses a processor without them (HS_E_CPU). Everything else
; is used when it is there.
%define HS_CPU_SHA          0x1             ; SHA-256 rounds in hardware (SHA, with SSSE3 and SSE4.1)
%define HS_CPU_SSE42        0x2             ; SSE4.2 and SSE4.1: required

; --- barrier classes of a dispatch (same values as kfd_enqueue's barrier_flag) ---------
%define HS_BAR_NONE         0
%define HS_BAR_AGENT        1
%define HS_BAR_SYSTEM       2
%define HS_BAR_DEFAULT      -1              ; use the class recorded in the image

; --- LDS of a dispatch (hs_enqueue) ----------------------------------------------------
%define HS_LDS_STATIC       0               ; the image's static LDS size

; --- GPU access rights for HSB_PROTECT ------------------------------------------------
%define HS_PROT_RX          1               ; read + execute (code: golden region, staging arena)
%define HS_PROT_RW          2               ; read + write, no execute (kernargs, outputs, scratch)

; --- launch record: one per slot per epoch table (64 bytes, immutable once published) --
%define HSE_BUNDLE_VA       0x00            ; u64 GPU address of the bundle == its kernel descriptor; 0 = empty
%define HSE_GENERATION      0x08            ; u64
%define HSE_RSRC1           0x10            ; u32
%define HSE_RSRC2           0x14            ; u32 for a PM4 queue: static LDS folded in
%define HSE_RSRC3           0x18            ; u32
%define HSE_LDS_BYTES       0x1C            ; u32 static LDS bytes
%define HSE_WG_SIZE         0x20            ; u32 threads per workgroup
%define HSE_GRID_MUL        0x24            ; u32
%define HSE_GRID_SHR        0x28            ; u32
%define HSE_BARRIER         0x2C            ; u8  default barrier class
%define HSE_WAVE            0x2D            ; u8  wave size
%define HSE_FLAGS           0x2E            ; u16 KB_F_*
%define HSE_KERNARG_BYTES   0x30            ; u32
%define HSE_SCRATCH_BYTES   0x34            ; u32 scratch bytes per wave (0 unless the backend provisions scratch)
%define HSE_CELL            0x38            ; u32 staging cell, HS_CELL_GOLDEN for a golden image
%define HSE_LDS_DYN_MAX     0x3C            ; u32 largest LDS a launch may ask for (0 = static only)
%define HSE_BYTES           64
%define HSE_SHIFT           6
%define HS_CELL_GOLDEN      0xFFFFFFFF

; --- epoch table ----------------------------------------------------------------------
%define HST_EPOCH           0x00            ; u64 id of this snapshot (0 = the golden table)
%define HST_NSLOTS          0x08            ; u32
%define HST_FLAGS           0x0C            ; u32 HST_F_*
%define HST_BAKED           0x10            ; u64 backend cookie for the baked streams of this epoch
%define HST_ENTRIES         0x40            ; HS_SLOT_CAP x HSE_BYTES
%define HST_BYTES           (HST_ENTRIES + HS_SLOT_CAP * HSE_BYTES)
%define HST_F_GOLDEN        0x1
%define HS_SPARE_UNSYNCED   0xFFFFFFFF

; --- registry entry (control plane, 32 bytes per slot) -----------------------------------
%define HSR_GOLDEN_VA       0x00            ; u64 0 = slot not registered
%define HSR_CONTRACT        0x08            ; u32
%define HSR_ACTIVE_CELL     0x0C            ; u32 published staging cell, HS_CELL_GOLDEN = the golden
%define HSR_COMMITS         0x10            ; u32
%define HSR_ROLLBACKS       0x14            ; u32
%define HSR_STAGES          0x18            ; u32
%define HSR_REJECTS         0x1C            ; u32
%define HSR_BYTES           32
%define HSR_SHIFT           5

; --- staging cell record (control plane, 128 bytes per cell) -----------------------------
%define HSC_STATE           0x00            ; u32 HSC_*
%define HSC_SLOT            0x04            ; u32
%define HSC_SERIAL          0x08            ; u64 stage counter value when the image was written
%define HSC_ENTRY           0x40            ; prepared launch record (HSE_BYTES)
%define HSC_BYTES           128
%define HSC_SHIFT           7
%define HSC_FREE            0
%define HSC_STAGED          1               ; written and verified, never published
%define HSC_ACTIVE          2               ; published in the current epoch
%define HSC_RETIRED         3               ; was published, proved idle since: resident (pointer-only re-commit), releasable
%define HSC_DRAINING        4               ; unpublished by hs_rollback_all, not yet proved idle: resident, NOT releasable

; --- context (caller-provided, HSX_BYTES, any content: hs_init clears it) -----------------
%define HSX_ACTIVE          0x000           ; u64 -> published epoch table (the atomically swapped word)
%define HSX_GATE            0x008           ; u32 admission gate: 0 open, 1 held by one dispatch or by the control thread
%define HSX_CLOSING         0x00C           ; u32 control operations waiting for or holding the gate (dispatches stay out)
%define HSX_STATE           0x040           ; u32 HS_ST_*
%define HSX_NSLOTS          0x044           ; u32
%define HSX_BACKEND         0x048           ; u64 -> backend descriptor (HSB_*)
%define HSX_BCTX            0x050           ; u64 backend context
%define HSX_TARGET          0x058           ; u64 -> kb_targets row
%define HSX_EPOCH_SEQ       0x060           ; u64 id of the published epoch
%define HSX_GOLD_CPU        0x068           ; u64 golden region, CPU mapping
%define HSX_GOLD_GPU        0x070           ; u64 golden region, GPU address
%define HSX_GOLD_BYTES      0x078           ; u64
%define HSX_GOLD_USED       0x080           ; u64
%define HSX_STAGE_CPU       0x088           ; u64 staging arena, CPU mapping
%define HSX_STAGE_GPU       0x090           ; u64 staging arena, GPU address
%define HSX_CELL_BYTES      0x098           ; u64
%define HSX_NCELLS          0x0A0           ; u32
%define HSX_NEXT_CELL       0x0A4           ; u32 next-fit cursor: an address is reused as late as possible
%define HSX_POLICY          0x0A8           ; u32 HS_POL_*
%define HSX_CAPS            0x0AC           ; u32 HSB_CAP_* in effect: the backend's, plus what this context's opener established
%define HSX_RULESET         0x0B0           ; u64 rule set a receipt must name, 0 = any
%define HSX_SPARE           0x0B8           ; u64 -> the epoch buffer the next commit builds in
%define HSX_STAT_STAGES     0x0C0           ; u64
%define HSX_STAT_COMMITS    0x0C8           ; u64
%define HSX_STAT_ROLLBACKS  0x0D0           ; u64
%define HSX_STAT_REJECTS    0x0D8           ; u64
%define HSX_LAST_STAGE_TSC  0x0E0           ; u64 TSC ticks spent in the last hs_stage
%define HSX_LAST_SWAP_TSC   0x0E8           ; u64 TSC ticks spent in the last hs_commit / hs_rollback*
%define HSX_QUEUE           0x0F0           ; u32 KB_Q_* of the backend
%define HSX_DRAINING        0x0F4           ; u32 cells in state HSC_DRAINING
%define HSX_CPU             0x0F8           ; u32 HS_CPU_*: extensions of this processor the core uses (hs_init)
%define HSX_SPARE_DIFF      0x0FC           ; u32 the one slot in which the spare table differs from the published
                                            ;     one, or HS_SPARE_UNSYNCED: it is not a copy of it
%define HSX_EVOLVED         0x100           ; u32 slots whose published image is not their golden
%define HSX_REG             0x140
%define HSX_CELLS           (HSX_REG + HS_SLOT_CAP * HSR_BYTES)
%define HSX_TBL_GOLDEN      (HSX_CELLS + HS_CELL_CAP * HSC_BYTES)
%define HSX_TBL_A           (HSX_TBL_GOLDEN + HST_BYTES)
%define HSX_TBL_B           (HSX_TBL_A + HST_BYTES)
%define HSX_BYTES           (HSX_TBL_B + HST_BYTES)

; --- hs_init configuration ------------------------------------------------------------------
%define HSI_BACKEND         0x00            ; u64 -> backend descriptor
%define HSI_BCTX            0x08            ; u64 backend context (first argument of every backend operation)
%define HSI_GOLD_CPU        0x10            ; u64 golden region: CPU mapping, page aligned
%define HSI_GOLD_GPU        0x18            ; u64 golden region: GPU address, page aligned
%define HSI_GOLD_BYTES      0x20            ; u64
%define HSI_STAGE_CPU       0x28            ; u64 staging arena: CPU mapping, page aligned
%define HSI_STAGE_GPU       0x30            ; u64 staging arena: GPU address, page aligned
%define HSI_STAGE_BYTES     0x38            ; u64
%define HSI_CELL_BYTES      0x40            ; u64 bytes per staging cell (image + guard), a multiple of 4096
%define HSI_NSLOTS          0x48            ; u32 1 .. HS_SLOT_CAP
%define HSI_POLICY          0x4C            ; u32 HS_POL_*
%define HSI_RULESET         0x50            ; u64 rule set a receipt must name, 0 = any
%define HSI_CAPS            0x58            ; u32 HSB_CAP_RUNTIME capabilities the opener established for this context
%define HSI_BYTES           0x60

; --- backend descriptor ------------------------------------------------------------------------
; Operation fields hold the address of the routine RELATIVE TO THE DESCRIPTOR (so the table
; needs no relocation in the position-independent UEFI image); 0 = not provided, allowed only
; for the operations marked optional. Every operation takes rdi = backend context, is called
; with a 16-byte aligned stack (SysV x86-64) and returns rax = 0 or a negative value where a
; status is listed. The core never runs two operations at once (admission gate).
%define HSB_ID              0x00            ; u32 HSB_ID_*
%define HSB_CAPS            0x04            ; u32 HSB_CAP_*: what the backend provides in every context
%define HSB_TARGET_ID       0x08            ; u32 KB_TGT_*
%define HSB_QUEUE           0x0C            ; u32 KB_Q_*: the queue kind this backend drives (one of the target's KBT_QUEUES)
%define HSB_FLUSH_WRITES    0x10            ; ()                       host writes to code memory are visible to the GPU
%define HSB_DRAIN           0x18            ; () -> status             every queued dispatch has retired (no wait when
                                            ;                          the backend has that proved already)
%define HSB_INVALIDATE      0x20            ; ()                       drop host-side caches keyed on a code object
%define HSB_FLUSH_ICACHE    0x28            ; () -> status             system-scope instruction/L1/L2 invalidate that
                                            ;   takes effect before any instruction of a later dispatch is fetched:
                                            ;   completed, or queued ahead of the next dispatch. Called on a drained
                                            ;   queue, after HSB_FLUSH_WRITES, with admission closed.
%define HSB_REBIND          0x30            ; (rsi=old table, rdx=new table) -> status    optional. Re-record what
                                            ;   the backend derived from an epoch. The backend reads the launch
                                            ;   records of the two tables and does not change them. hs_commit
                                            ;   calls it BEFORE the new table is published, hs_rollback_all AFTER
                                            ;   the golden table (rdx) was. What a failure leaves behind in each
                                            ;   case: see docs/HOTSWAP.md, "Dispatch admission and reclamation".
%define HSB_ENQUEUE         0x38            ; (rsi=&HSE, rdx=kernarg, ecx=grid_x, r8d=lds_bytes, r9d=barrier) -> status:
                                            ;   0 queued; < 0 nothing queued (the queue has no room)
%define HSB_SYNC            0x40            ; () -> status             kick and wait for everything queued
%define HSB_PROTECT         0x48            ; (rsi=gpu va, rdx=bytes, ecx=HS_PROT_*) -> status    optional
%define HSB_BYTES           0x50

; Capabilities. A backend states in HSB_CAPS what it always provides. HDP and CODE_RO can
; depend on what an open obtained (a kernel without the flush page, a driver that refuses
; read-only code mappings): the opener passes those in HSI_CAPS, and HSX_CAPS is the union.
; An image that needs a capability the context lacks is refused by hs_golden / hs_stage.
%define HSB_CAP_RSRC3       0x01            ; COMPUTE_PGM_RSRC3 is taken from each image
%define HSB_CAP_HDP         0x02            ; HSB_FLUSH_WRITES flushes a host data path
%define HSB_CAP_CODE_RO     0x04            ; code regions are not GPU-writable
%define HSB_CAP_LDS_DYN     0x08            ; HSB_ENQUEUE programs the LDS size of each launch (r8d)
%define HSB_CAP_SCRATCH     0x10            ; scratch (private segment) memory is provisioned for images that need it
%define HSB_CAP_RUNTIME     (HSB_CAP_HDP | HSB_CAP_CODE_RO)

%define HSB_ID_GFX1201_KFD_PM4  0x12010001  ; Linux /dev/kfd, direct PM4 queue
%define HSB_ID_GFX1201_UEFI_PM4 0x12010002  ; bare-metal UEFI, direct MEC queue

; HSB_OP table, routine - emit one operation field of a backend descriptor.
%macro HSB_OP 2
    dq (%2) - (%1)
%endmacro

%endif ; PLASM_HOTSWAP_INC
