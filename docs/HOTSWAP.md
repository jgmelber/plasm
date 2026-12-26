# Live Kernel Hot-Swap (RFC-001, first deliverable)

Plasm can replace a GPU kernel while the process and the compute queue stay up: no restart, no
re-initialization, no edited command packet. The mechanism is pure assembly (x86-64 NASM on the
host, AMDGPU assembly on the GPU) and is implemented for the Radeon AI PRO R9700 (`gfx1201`) on both
runtimes, Linux `/dev/kfd` and bare-metal UEFI. Its contract is target-agnostic from day one: the
bundle format, the slot tables and the backend interface carry all eight Plasm targets.

This is the registry and swap mechanism of [RFC-001](SELF_EVOLUTION_RFC.md) section 3, plus the
static gate (Gate 1) of section 5. The assemblers, the dry-run, parity and benchmark gates, and the
CPU-kernel swap of the RFC are not part of this deliverable.

> **Verification status.** Everything below is built and tested on a CPU-only machine: unit tests of
> the core (including several threads inside it at once), the static tools against `llvm-mc`,
> `llvm-objdump` and `llc` for all eight targets, and the real host code of both runtimes executed
> against a pessimistic device model. The Linux runtime is also tested on an R9700, with the code in
> system memory and in CPU-visible VRAM: the hardware test of
> [Running on an R9700](#running-on-an-r9700), and the same test built with the instruction-cache or
> the L1 and L2 invalidates taken out of the system-scope acquire, which fails there as it must. The
> bare-metal runtime has been run against the device model only.

## The contract

### Kernel bundle (ABI 1)

A kernel is one immutable, self-describing object. `hotswap/kbundle.inc` is the definition;
`toolchain/verify/kbundle.py` packs, checks and prints bundles.

| Bytes | Content |
|---|---|
| `0x000..0x03F` | The target's 64-byte HSA kernel descriptor, unchanged: LDS size, scratch size, kernarg size, entry offset (always 256), `COMPUTE_PGM_RSRC3`, `RSRC1`, `RSRC2`, kernel code properties |
| `0x040..0x0FF` | Bundle header: magic `PLKB`, ABI, target, wave size, queue kind, flags, generation, slot, contract id, sizes, copies of RSRC1 / RSRC2 / RSRC3, register counts (VGPR, SGPR, AGPR, user SGPR), LDS (static and the largest a launch may ask for), scratch, kernarg bytes, launch shape (workgroup size, grid rule), barrier class, guard size, assembler / rule-set / source identities, name, CRC-32C of the whole bundle |
| `0x100..` | Machine code |

Bytes 64..255 are zero padding in today's kernel blobs and every runtime ignores them, so a bundle is
also a valid legacy blob: **the address of a bundle is a kernel descriptor address** for `kfd_enqueue`
(PM4 queues) and for an AQL packet's `kernel_object` (AQL queues). Code, RSRC1, RSRC2, RSRC3, LDS,
workgroup size and generation therefore always travel together and are published by one pointer.

Flags: `GOLDEN` (reviewed baseline of a slot, generation 0), `CANDIDATE` (evolved image, generation
> 0), `NONCANONICAL` (goldens only; see [Static gate](#static-gate-gate-1)). No flag says "verified".

### Trust boundary: the receipt

A bundle is untrusted data. Nothing inside it can vouch for it: the CRC detects damage, not forgery,
and the header's rule-set field is what the producer claims. Anyone who can form a bundle can write
both.

That the static gate accepted an image is stated by a **receipt**: a separate 48-byte record (magic
`PLRC`, version, rule-set identity, SHA-256 of the sealed image) that `kbundle.py` writes after the
gate passed (`pack --receipt`, or `receipt`). The receipt is host state. The trusted host keeps it
out of reach of whoever produced the bundle and hands it to `hs_golden` / `hs_stage` beside the
image. Under `HS_POL_REQUIRE_VERIFIED` the core

- refuses an image without a receipt, with a receipt of another rule set, or with a receipt whose
  digest is not the SHA-256 of exactly these bytes (`HS_E_UNVERIFIED`); it computes the digest
  itself, in assembly (`hs_sha256`);
- compares the digest again with the copy it installed in GPU-visible memory, so what runs is byte
  for byte what the gate saw (`HS_E_READBACK` otherwise). The installed copy is read back once, through
  the same mapping it was written through and after the writes were flushed; its digest and its
  checksum are computed from that one reading, and so is the launch record.

A producer that changes an image and recomputes the CRC therefore gets nowhere: it has no receipt for
the new bytes. The receipt is trusted because of where it comes from, never because of its content;
moving it between processes is the host's responsibility. The test programs embed the receipts their
build wrote, as their own read-only data beside the bundles.

### Targets

One 64-byte row per target (`kb_targets`, emitted by `KB_TARGET_TABLE`; mirrored in `kbundle.py` and
cross-checked against LLVM for every target by `test_kbundle.py`: `llvm-mc` for the descriptor
fields and the registers, `llc` for the LDS limit and unit):

| Target | Wave | Queue kinds | VGPR granule | SGPRs in RSRC1 | RSRC3 | Host flush | `s_endpgm` |
|---|---|---|---|---|---|---|---|
| `gfx1201` (R9700) | 32 | PM4 | 8 | not encoded (106) | instruction prefetch, mask `0xFF0` | HDP | `0xBFB00000` |
| `gfx1250` | 32 | PM4, AQL | 16 | not encoded (106) | instruction prefetch, mask `0xFF0` | HDP | `0xBFB00000` |
| `gfx1151` | 32 | PM4 | 8 | not encoded (106) | instruction prefetch, mask `0x3F0` | none (unified memory) | `0xBFB00000` |
| `gfx1100` | 32 | PM4 | 8 | not encoded (106) | instruction prefetch, mask `0x3F0` | HDP | `0xBFB00000` |
| `gfx1030` | 32 | PM4 | 8 | not encoded (106) | must be zero | HDP | `0xBF810000` |
| `gfx950` | 64 | AQL | 8 | blocks of 8 (102) | accumulation offset, mask `0x3F` | HDP | `0xBF810000` |
| `gfx942` | 64 | AQL | 8 | blocks of 8 (102) | accumulation offset, mask `0x3F` | HDP | `0xBF810000` |
| `gfx90a` | 64 | AQL | 8 | blocks of 8 (102) | accumulation offset, mask `0x3F` | HDP | `0xBF810000` |

The row also holds the KFD `gfx_target_version`, the RSRC1 register-count bits, the RSRC1 and RSRC2
bits no image may set, the required kernel code properties, the RSRC3 value a legacy runtime
programs once at init, and the LDS limit with the unit of `RSRC2.LDS_SIZE`: 64 KiB in 512-byte units,
except `gfx1250` (320 KiB, 1024-byte units) and `gfx950` (160 KiB, 2048-byte units).

**Queue kind is a fact of the backend, not of the instruction set.** The row lists the kinds a
backend of the target may use (the ones a Plasm runtime drives it with today; `gfx1250` has a
direct-PM4 runtime and an AQL one). A backend names the kind it drives, and a bundle is sealed for
one kind, because the kind decides who consumes the descriptor: a PM4 host programs
`COMPUTE_PGM_RSRC2` itself, with the static LDS size folded in (in the target's unit; a size the
field cannot hold is refused, never truncated), so the header carries that value; on an AQL queue
the command processor reads the descriptor, where `LDS_SIZE` is zero because it derives the field
from the launch, and the header repeats it unchanged. An image sealed for the other kind is refused.

**Registers.** `highest register the code uses + 1 <= declared <= allocated by RSRC1 <= what the
target has`, for vector and scalar registers. The first comparison needs a decoder and is a rule of
the static gate; the others are also checked by the loader. On the Wave64 targets RSRC1 encodes SGPRs
in blocks of 8, and the allocation also holds the six registers above a kernel's own (VCC, the XNACK
mask, flat scratch), as the assembler allocates them: `declared + 6 <= allocated`, and 14 blocks at
most. On the Wave32 targets the field must be zero. The CDNA accumulation registers share
the vector register file: VGPRs lie below the accumulation offset of RSRC3, the accumulation
registers from there to the end of what RSRC1 allocates. The user-SGPR count of the header must
equal `RSRC2.USER_SGPR` and be 2: the kernarg segment pointer in `s[0:1]` is the one preload the
contract defines. The descriptor's `kernarg_preload` and its reserved bytes are zero for the same
reason.

**Launch mode.** No image, golden or candidate, may set a priority, privilege, debug, trap or
exception bit of RSRC1 / RSRC2 (`HS_E_MODE`; the masks are in `kbundle.inc`, from LLVM's
`AMDHSAKernelDescriptor.h`). That includes RSRC2 bit 6, which is the trap handler before gfx12,
dynamic VGPRs on gfx12.0 and the sixth bit of the user-SGPR count on gfx12.5. Every other bit a
kernel does not own is pinned to the slot's golden image for candidates (`HS_E_PINNED`).

### Slots and epochs

`hotswap/hotswap.inc` and `hotswap/hotswap_core.asm`. All state lives in a caller-provided context;
the core has no writable static data, makes no system call and needs no relocation.

- **Launch record** (64 bytes): bundle address, generation, RSRC1/2/3, static LDS and the largest a
  launch may ask for, workgroup size, grid rule, barrier class, wave size, kernarg and scratch size.
  Everything a dispatch needs; it is filled from the installed copy of the image, as the loader read
  it back, and lives in host memory: a dispatch never reads the image itself.
- **Epoch table**: `HS_SLOT_CAP` launch records. The default is **256 slots**; the build refuses
  fewer than 128 and is tested at 512. The engines use up to 86 slots today.
- **`HSX_ACTIVE`**: the one mutable word of the data plane, a pointer to the published epoch table.
- Three tables per context: the **golden table** (written by `hs_seal`, never again) and an A/B
  pair. A commit builds the complete next table in the spare buffer and publishes it. The spare is
  the table that was published before, so one record brings it up to date (`HSX_SPARE_DIFF`); it
  is copied as a whole only behind `hs_seal`, `hs_rollback_all` and the commit after one.
- The control plane (slot registry, staging-cell records, counters) is separate and is never read by
  a dispatch.

### Life cycle

```
hs_init          set up the tables and the two code regions (golden region, staging arena)
hs_golden        validate and install the reviewed baseline image of a slot (with its receipt)
hs_seal          goldens become immutable; epoch 1 is published
hs_stage         validate a candidate (with its receipt), copy it into a fresh staging cell, fill
                 the guard with s_endpgm, flush host writes, check the installed copy. Publishes nothing.
hs_commit        the swap (below)
hs_rollback      publish the golden image of one slot again (same sequence as a commit)
hs_rollback_all  publish the golden table: one store, before anything else; then prove the queue
                 idle and order the cache invalidate (a backend with baked streams re-records them)
hs_quiesce       prove the queue idle and order the cache invalidate (after a rollback whose proof failed)
hs_release       give a staged or retired cell back
hs_enqueue       dispatch a slot through the published epoch;  hs_sync  wait for the queue
```

`hs_commit`, in this order; a failure at any step leaves the published epoch untouched:

0. **close admission**: no dispatch is between its load of `HSX_ACTIVE` and the command ring, and
   none starts until the swap is published.
1. **writes flushed**: host writes to code memory are visible to the GPU (HDP flush). There is
   nothing to do at a commit: `hs_golden` and `hs_stage` flush what they write, before they read
   it back, and nothing else writes code memory.
2. **drain**: every queued dispatch has retired. A backend fences and waits, unless a fence that
   arrived already covers everything it queued: then the queue is proved idle and there is nothing
   to wait for.
3. **invalidate**: host-side caches keyed on a code object are dropped.
4. **flush icache**: a system-scope cache invalidate (instruction, L1, L2 and the data caches) is in
   effect for everything dispatched from here on. The backend may complete it now, or order it in
   the queue ahead of the next dispatch: a command queue is executed in order, so the GPU runs the
   invalidate before it fetches the first instruction of that dispatch.
5. **build**: spare table := published table with the slot's launch record replaced.
6. **rebind** (optional): a backend that bakes command streams records new ones for the new table.
   It reads the table and does not change a launch record; if it fails, nothing is published and
   that table is discarded as a whole (the next commit copies the published one again).
7. **publish**: `sfence`, then `xchg [HSX_ACTIVE], spare`, one atomic 64-bit store; reopen admission.

A retired image stays resident until it is released, so switching back to it is a pointer-only
commit. Staging cells are handed out next-fit, so an address is reused as late as possible; address
reuse is still safe because of step 4.

**A swap between two batches costs no round trip to the GPU.** On an R9700 a fence is a wake-up of
the command processor: about 10 us whatever is queued with it, ten times that after a millisecond of
idling (see [Latency](#latency)). Steps 2 and 4 used to be one fence each. They are none when the
queue is already proved idle, which is the normal case, and what a caller observes is the same: when
`hs_commit` returns 0 every dispatch queued before it has retired, the image it replaced is
releasable, and the next dispatch runs the new image from freshly fetched code. With dispatches
queued and not yet synced, step 2 is one fence, and those dispatches run the image that was published
when they were queued. One thing changes: a commit on an idle queue sends nothing to the GPU, so it
cannot notice a GPU that stopped answering; the next `hs_sync` reports that. `hs_rollback`,
`hs_rollback_all` and `hs_quiesce` behave the same way.

`hs_stage` refuses, without side effects on the published epoch: a wrong magic, ABI, target, wave
size or queue kind; inconsistent sizes; a CRC mismatch; a missing or foreign receipt; a header that
disagrees with its descriptor, or a descriptor with a preload or a reserved byte set; a privilege,
debug, trap or exception bit; an RSRC3 outside the target's mask; register counts that do not fit
RSRC1, or an RSRC1 that allocates more than the target has; LDS or launch shape out of range; a
capability the backend lacks (per-launch LDS, scratch); a candidate with generation 0, with the
`GOLDEN` or `NONCANONICAL` flag, with another contract or kernarg size than the slot's golden, or
with RSRC1/RSRC2 bits that are not register counts or the LDS size (float mode, user SGPRs, scratch,
the workgroup-id enables and so on are pinned to the golden). The sizes of an image are read from
the source once; the checksum, the digest and the copy all use those values.

`hs_enqueue(ctx, slot, kernarg, n, barrier, lds_bytes)` takes the launch shape from the image.
`lds_bytes` is 0 for the image's static LDS, or the LDS of this launch: at least the static size and
at most the image's dynamic maximum, otherwise `HS_E_LDS`. It returns `HS_E_NOROOM` when the command
ring is full and the GPU does not consume it; nothing is queued then. That batch has a hole, and the
backend keeps it from ending as a success: every later `hs_enqueue` returns `HS_E_NOROOM` and
`hs_sync` returns `HS_E_DRAIN`, also when the GPU has caught up in the meantime. The `hs_sync` that
finds the queue drained reports the failure one last time and ends the batch; the next dispatch
starts a new one. Until then control operations fail with `HS_E_DRAIN` and publish nothing.

### Dispatch admission and reclamation

One control thread calls `hs_init` .. `hs_release`. Any number of dispatch threads call
`hs_enqueue` and `hs_sync`. A backend has one command ring and one write pointer and is not
re-entrant.

The **admission gate** (`HSX_GATE`, `HSX_CLOSING`) makes these mutually exclusive:

- the read side of a dispatch: from its load of `HSX_ACTIVE`, through every read of the launch
  record, to the return of the backend's enqueue, when the packets that name the image are in the
  ring;
- every backend operation, on either kind of thread;
- a control operation from its drain to its publication and the bookkeeping after it.

`hs_enqueue` and `hs_sync` hold the gate for their whole body. A control operation closes admission
first (while `HSX_CLOSING` is not zero no new dispatch enters, so a stream of dispatches cannot
starve a swap), waits until the dispatch that is inside has left, and reopens admission only after
it has published. It is a spin lock: the core has no operating system to sleep on.

What follows:

- The drain of a commit runs with admission closed, so it is a real boundary: every packet that
  names the outgoing image is in front of the fence, and the fence proves the GPU finished them.
- No dispatch holds the outgoing epoch across the publication: a reader is either completely before
  the drain, or it loads `HSX_ACTIVE` after the store.
- An epoch table is rewritten only as the spare of a later commit, again with admission closed, so a
  dispatch never reads a table that is being rebuilt (no A -> B -> A reuse under a reader).
- So the cell of the outgoing image is `RETIRED` with nothing left that can refer to it, on the GPU
  or on a CPU, and `hs_release` may hand it out again at once.

`hs_rollback_all` is the one operation that publishes first and proves afterwards. The golden table
is immutable and always valid, so the store is safe at any time, also when the GPU no longer
answers: it waits only for the dispatch that is inside the gate, that is for one backend operation,
and those are bounded (a full ring or a fence that does not arrive ends with an error after the
backend's timeout). The cells it unpublishes are not `RETIRED` but `DRAINING`: still resident, **not
releasable** (`HS_E_PENDING`), because packets queued before the rollback may still run them. They
become `RETIRED` when a quiescence proof succeeds: the drain, and the cache invalidate (completed,
or ordered ahead of the next dispatch), of `hs_rollback_all` itself, of a later `hs_commit`, or of
`hs_quiesce`. If the proof fails
(`HS_E_DRAIN`, `HS_E_ICACHE`), the golden table is published and the cells stay `DRAINING`. A backend
with baked streams is asked to re-record them for the golden table before admission reopens;
`HS_E_REBIND` then means the rollback stands and the queue was proved idle, but the streams were not
re-recorded.

**Rule for reclamation: a cell becomes releasable only through a completed drain and a cache
invalidate that is in effect for the next dispatch (completed, or ordered ahead of it), both with
admission closed.**

`hs_entry` returns a pointer into the published table; it is for the control thread, which is the
only writer of tables. A backend operation must not call back into the core.

### Backend

A runtime plugs in with one descriptor (`HSB_*`): identity, capabilities, target, queue kind and
eight operations, stored as offsets relative to the descriptor so that the position-independent UEFI
image needs no relocation. The core calls every operation with a 16-byte aligned stack (SysV) and
inside the admission gate.

| Operation | Meaning |
|---|---|
| `flush_writes` | host writes to code memory are visible to the GPU (HDP flush where a BAR is involved) |
| `drain` | everything queued has retired (no wait when the backend has that proved already) |
| `invalidate` | drop host-side caches keyed on a code object |
| `flush_icache` | system-scope instruction/L1/L2 invalidate that takes effect before any instruction of a later dispatch is fetched: completed, or queued ahead of the next dispatch. Called on a drained queue |
| `rebind` (optional) | re-record baked command streams for a new epoch table (`hs_commit`: before the publication; `hs_rollback_all`: right after it). The launch records of that table are read-only for the backend |
| `enqueue` | dispatch one launch record with the LDS size of this launch; < 0: nothing queued |
| `sync` | kick and wait |
| `protect` (optional) | set GPU access rights of a region: read + execute, or read + write |

| Capability | Meaning | Without it |
|---|---|---|
| `RSRC3` | `COMPUTE_PGM_RSRC3` is taken from each image | a PM4 backend accepts only the value programmed at init |
| `LDS_DYN` | `enqueue` programs the LDS size of each launch | images with a dynamic LDS maximum are refused |
| `SCRATCH` | scratch (private segment) memory is provisioned | images with a private segment or `RSRC2.SCRATCH_EN` are refused (`HS_E_SCRATCH`) |
| `HDP` | `flush_writes` flushes a host data path | informational |
| `CODE_RO` | the GPU cannot write to the code regions | `HS_POL_REQUIRE_CODE_RO` refuses the context |

A backend states in its descriptor what it always provides. `HDP` and `CODE_RO` can depend on what
an open obtained (a kernel without the flush page, a driver that refuses read-only code mappings):
the opener passes those to `hs_init`, and the context's `HSX_CAPS` is the union. Both gfx1201
backends provide `RSRC3` and `LDS_DYN` and **no scratch**: they program `COMPUTE_TMPRING_SIZE = 0`.

**PM4 backends** program `COMPUTE_PGM_LO/HI` and `RSRC1/2/3` from the launch record. **AQL backends**
put the bundle address in `kernel_object`; the command processor reads the same descriptor. Neither
edits a packet that was already queued: `drain` comes first and new packets are written for the new
epoch.

## What the mechanism fixes

| Defect found in the RFC evaluations | Fix | Proved by |
|---|---|---|
| Code address, RSRC1 and RSRC2 updated as three fields; RSRC3 missing | One immutable bundle and one launch record per image; RSRC3 is part of both | core unit test; `rewrite` scenario |
| Registry of 64 slots (DFlash2 uses 84 to 86, bare metal 69 to 70 ids) | 256 slots by default, at least 128 enforced | tests run slots 0, 85 and the last slot; 512-slot build |
| Swap that patches live PM4 packets | Epoch tables published by one `xchg` at a drained boundary with admission closed; no queued packet is touched | device model compares every queued packet at execution with what was published |
| `kfd_enqueue` kept `(descriptor address, LDS)` across `kfd_sync` and reused stale `COMPUTE_PGM_*` | `kfd_sync` and `kfd_pgm_cache_reset` drop the cache; RSRC3 is written with RSRC1/2 on every program change | `rewrite` scenario (the unfixed runtime runs the new code with the old RSRC1 there) |
| No HDP flush on the gfx1201 Linux runtime | `kfd_hdp_flush` through the KFD MMIO remap page; `hs_stage` flushes and checks the installed copy | `control/no-hdp-flush` must fail |
| No instruction-cache invalidate after a code change | `kfd_cache_flush_next` / `amd_hs_flush_icache`: a system-scope `ACQUIRE_MEM` in the ring in front of the first dispatch after every publication (`kfd_cache_flush`: the same, fenced, for code rewritten in place) | `control/no-icache-invalidate`, `no-l1-invalidate`, `no-l2-invalidate`, `no-flush-next` must fail |
| `amdgpu.py` accepted undecodable words (`.long`) on gfx1201, gfx1250 and gfx950 | Fatal on every target; see below | `test_amdgpu_verify.py` |
| Bare metal: code, weights and scratch in one writable mapping | Code regions are mapped without GPU write permission, data without execute permission; rollback is one store | bare-metal model: GPU cannot write code or execute data |

## gfx1201 backends

### Linux `/dev/kfd` (`arch/gfx1201/runtime/kfd_hotswap.asm`)

`kfd_hs_open` allocates the golden region and the staging arena as one buffer, so that both have the
same access rights, and calls `hs_init`. The buffer is requested without
`KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE`, so the GPU page tables map it read + execute only; kernels that
refuse such an allocation get a writable one, unless the caller insists (`HS_POL_REQUIRE_CODE_RO`).
What was obtained is reported: `HSB_CAP_CODE_RO` in the context's capabilities (and `KHO_CODE_RO`),
`HSB_CAP_HDP` when the flush page is mapped. Placement is system memory (`KHO_GTT`) or CPU-visible
VRAM (`KHO_VRAM`, only with the HDP flush page mapped). Most operations of the backend leave by a
jump into the runtime routine, so that routine is entered with the stack the core provided; `sync`
makes two calls with the stack re-aligned (`kfd_sync`, and `kfd_batch_reset` when that failed, see
"Lost dispatches" below), `enqueue` one. The control plane's `drain` is `kfd_drain`: `kfd_sync`,
or nothing at all on a queue that is proved idle. Its `flush_icache` is `kfd_cache_flush_next`.

`flush_writes` flushes the HDP only for a context whose code is in VRAM (the backend context says
which); writes to system memory do not pass the host data path, and the flush is a register write
of 0.17 us.

`enqueue` is `kfd_enqueue_pgm` with a program record built from the published launch record: code
address, RSRC1/2/3 and the static LDS come from host memory, where the core put them when the
image was staged (from the installed copy). The bundle in GPU-visible memory is not read on the
dispatch path. For code in VRAM that matters: a load through the BAR mapping is a bus read of
more than a microsecond, and `kfd_enqueue` makes five of them from the descriptor whenever it
programs a kernel (12.8 us per batch at 62d4ffc, measured). It also means that what is programmed
is what the loader verified, whatever the GPU-visible copy holds later.

Changes to the runtime itself (`kfd.asm`), which also benefit the existing engines:

- `kfd_enqueue_pgm` is `kfd_enqueue` with the program state in a caller's record (`KFD_PGM_*`)
  instead of the kernel descriptor: the same packets, no read of GPU-visible memory.
- `kfd_enqueue` writes `COMPUTE_PGM_RSRC3` from the descriptor together with `PGM_LO/HI` and
  `RSRC1/2`. Existing kernels keep their value: their descriptors hold `0x10`, which is what the
  runtime used to program once at init.
- `kfd_sync` forgets the cached program state; `kfd_pgm_cache_reset` does the same on request.
- **Ring space.** The producer never overwrites a dword the command processor has not read.
  `ring_floor` is the position a completed fence proved the command processor to have passed
  (`kfd_sync` moves it). Every packet group (dispatches, wrap padding, the fence, the cache flush)
  is placed by `kfd_ring_take`, which refuses a group unless
  `(wptr - floor) + padding + group + reserve <= ring - 1`: one dword always stays between the
  producer and unread packets, and room for a fence always remains. When a group does not fit, the
  producer puts that fence behind everything queued and waits for it (15 s at most); the whole ring
  is free afterwards. If the GPU does not answer, nothing is written and `kfd_enqueue` returns -1.
  When a fence that timed out in `kfd_sync` arrives late, with dispatches queued behind it, the
  producer takes the room in front of it and no more, and leaves the batch state alone: dispatches
  queued behind that fence are not proved finished, so the next one keeps the barrier its caller
  asked for. A ring so full of timed-out fences that not even one more fits waits for the last
  fence written. The firmware's read-pointer report is not used to grant space: it is written in
  blocks and lags, a completed fence is exact.
- **Lost dispatches.** A group that was refused is missing from its batch, and the existing engines
  queue a whole batch without looking at the status of each `kfd_enqueue`: they decide on the
  `kfd_sync` that ends it. So the refusal is latched (`batch_err`, set in `kfd_ring_reclaim`, where
  it is decided). While the latch is set, `kfd_enqueue` and `kfd_cache_flush` return -1 at once and
  write nothing, also when the GPU has caught up and the fence that was to reclaim the ring has
  arrived: nothing is queued behind a hole. `kfd_sync` still fences and waits, so that what was
  queued is drained, and returns -1 also when its fence arrives; `kfd_dispatch` returns -1. No call
  clears the latch by itself, so such a batch cannot end in success, however often it is synced.
  Its owner ends it with `kfd_batch_reset`, which succeeds only once a fence has proved everything
  queued to be executed. The engines never call it: they stop at the failed `kfd_sync`, as they do
  for a fence timeout. The hot-swap backend calls it in its `sync` operation, after the failed
  `kfd_sync` that the core reports to the dispatch side as `HS_E_DRAIN`.
- `kfd_drain`: `kfd_sync` for a caller that needs the queue idle and not a fence of its own. When
  the last fence arrived, nothing was written behind it, no dispatch is counted against the batch, no
  fence is overdue and no dispatch was lost, it returns at once; in every other state it is
  `kfd_sync`. A fence that arrived proves every dword in front of it fetched and every dispatch in
  front of it finished (it is an end-of-pipe event behind a `CS_PARTIAL_FLUSH`), so there is nothing
  a second fence could add. The cached `COMPUTE_PGM_*` state needs no reset on that path either: it
  was dropped when the fence arrived, and only `kfd_enqueue` sets it again, which also moves the
  write pointer.
- `kfd_cache_flush_next`: the system-scope `ACQUIRE_MEM` without a round trip. It is owed to the next
  dispatch: `kfd_enqueue` writes it in front of that dispatch, behind a `CS_PARTIAL_FLUSH` when
  dispatches of the same batch are queued before it, and it stays owed while a dispatch is refused.
  The command processor executes the ring in order, so the invalidate runs after everything queued
  before it and after every host write that was flushed before the call, and before the first
  instruction of the next dispatch is fetched. (A batch starts with that acquire anyway. The call
  states the requirement instead of relying on the convention, and it also holds inside a batch.)
- `kfd_cache_flush`: system-scope `ACQUIRE_MEM`, fenced. `PM4_GCR_SYS_GFX12` is `0x0001C3F1`: every
  bit the Linux gfx12 driver requests in `gfx_v12_0_emit_mem_sync` (`0xC3B1`: L2 write-back and
  invalidate, metadata write-back and invalidate, L1, vector, scalar and instruction invalidate),
  plus the two bits this runtime's barriers have always carried on this hardware (forward
  sequencing, scalar-cache write-back). The same mask starts every batch and serves the SYS barrier
  class. The masks are built from named bits in `kfd_consts.inc`.
- The fence is the gfx12 `RELEASE_MEM` of `gfx_v12_0_ring_emit_fence` (`0x06600514`): an end-of-pipe
  timestamp event with an L2 **write-back**. It invalidates nothing; that is the `ACQUIRE_MEM` in
  front of the next dispatch.
- `kfd_hdp_flush`: host-data-path flush through the MMIO remap page (`kfd_hdp_ptr`; absent on old
  kernels, where the call is a no-op). The register is written and not read back, as in the Linux
  driver, which dropped that read because it faults on some platforms; `mfence` orders the write.
- `kfd_init` waits for the page-table updates of the render node's VM before it hands the VM to
  KFD (`kfd_fence_render_vm`, #127: a GEM VA map and unmap, each waited for through a sync object).
  The device model refuses `ACQUIRE_VM` without it whenever the kernel returns that fence.
- The dispatch profiler (`PLASM_KPROF_OUT`, #125) writes its timestamp packets into the packet group
  of the dispatch they belong to: 33 dwords at most without it, 49 with both of them, of the 64 a
  group may hold, so `kfd_ring_take` accounts for them like every other dword. A dispatch through
  `kfd_enqueue_pgm` is recorded under its code address with bit 0 set, the key it has in the
  register cache.
- With `-DKFD_SIM` every system call goes to `kfd_sim_syscall` and every exported routine checks at
  its entry that the stack is aligned as the SysV convention requires (CPU-only tests). A normal
  build contains the plain `syscall` instructions and no check.

### Bare-metal UEFI (`baremetal/drivers/amd_gfx12/amd_hotswap.inc`)

The same core is `%include`d into the flat image. The backend writes fresh PM4 for every dispatch
from the launch record, fences with `RELEASE_MEM`, flushes the HDP after host writes, and uses the
same system and agent `ACQUIRE_MEM` masks as the Linux runtime. Its `drain` fences only when
packets were queued since the last fence, and its `flush_icache` orders the system-scope acquire in
front of the next dispatch (`hsbm_flush_next`), as on Linux: a swap on an idle queue sends nothing
to the GPU. Image `BOOTX64_HOTSWAP.EFI` (`-DHOTSWAP_TEST`) runs the end-to-end test after the M2
bring-up.

- **`protect`** edits the GPU page-table entries of the compute VM (write bit cleared for the code
  regions, execute bit cleared for data) and then invalidates the TLB of the VM with the request the
  Linux driver uses. It waits for the invalidate engine's acknowledge, 100 ms at most, and **fails
  without it**: the GPU may still translate through the old entries, so `hs_seal` (or the setup of
  the regions) fails and nothing is published.
- **Ring space** (`amd_m2_ring_append` in `amd_m2.inc`, shared with the other bare-metal engines):
  the same rule as on Linux, `(wptr - floor) + padding + dwords + reserve <= ring - 1`. The floor
  moves up when the fence cell proves it. Every engine numbers its fences from one counter and adds
  one before it appends the packet; the writer notes the ring position at which it first sees a
  number, so once the fence cell reaches that number everything below the position was read. If
  that is not enough, the writer queues a fence of its own behind everything, kicks, and waits for
  it (15 s at most). If the GPU does not answer, the append returns -1 and writes nothing.
- **Lost packets.** On this queue the fence that ends a batch is appended like every other packet,
  so the refusal is latched in the writer (`amd_m2_batch_err`): every later append fails at once,
  the fence included, also when the GPU has caught up. `amd_m2_submit` and `amd_m2_fence_kick_wait`
  fail with it, so no fence can pass a batch with a hole off as complete. `amd_m2_batch_reset` ends
  the lost batch once the ring is drained; the hot-swap backend's `sync` calls it when it has the
  failure to report (`HS_E_DRAIN`), its `drain` does not. The other engines treat a refused packet
  as the end of the run, like a fence that does not arrive: `amd_m3_forward` returns its error
  without queuing a fence behind the missing stream, and the four Qwen4 engines append through
  `q4_ring_put` / `q4_ring_submit`, which go to `q4_fatal`. `q4_dispatch_b` writes its register
  cache (`q4_last_kid`, `q4_last_block_x`) and counts the dispatch (`q4_queued_disps`) only after
  the packet is in the ring, and `q4_flush_ring` polls only for a fence that was queued.

## Static gate (Gate 1)

`toolchain/verify/amdgpu.py` (all kernels, all targets). Every word of a stream is listed by
`llvm-objdump` (zero words too: nothing is elided) and every line of the listing is accounted for.
Fatal on every target:

- a word LLVM cannot decode (`.long`, `<unknown>`);
- an instruction it decodes with a remark in its operands: `/*Invalid immediate*/`,
  `/* wave_shl is not supported starting from GFX10 */` and the like. The one remark that is not a
  complaint is the alias gfx1250 prints behind a VGPR above v255: `/*v257*/` behind a register,
  `/*v[258:261]*/` behind a register group. Those two forms are fine, and nothing else in a remark is;
- a tensor instruction with an operand that is not a register group (a byte that is no register
  makes LLVM print a "literal" assembled from the instruction's own dwords);
- `v_illegal` (the all-zero word on gfx10 and later) in front of the last `s_endpgm`; zero padding
  behind it is tolerated, except with `--strict`;
- a listing line the verifier cannot read, a word no line lists, and a stream without `s_endpgm`.

`llvm-objdump` adds a note behind the encoding of an instruction whose 64-bit scalar operand starts
at an odd register (`; Warning: SGPR_64: scalar reg isn't aligned 73`); the pair it prints is then
not the one encoded. Shipping CDNA kernels have such instructions, so the note is tolerated without
`--strict` and fatal with it. Any other note is fatal.

The only exception is an exact list (`WAIVERS`): instructions a kernel in this tree encodes with a
filler in an operand field the instruction does not have, which LLVM therefore prints as raw data.
Each entry names the target, the opcode, the width of the instruction, the unused field and the one
reviewed filler value. For exactly those the verifier clears the field in a private copy and requires
the copy to decode as the named instruction, of that width, without a note; each use is reported as
`VERIFY NOTE`. Today: `v_cvt_pk_fp8_f32` on gfx1201; on gfx1250 that and `v_cvt_pk_f32_fp8`,
`v_readlane_b32`, `v_cvt_pk_bf16_f32`, `v_cvt_scale_pk8_bf16_fp8`, `v_cvt_scale_pk8_bf16_fp4`,
`v_mbcnt_lo_u32_b32`, `v_max_num_f32`, `v_pk_min_i16`, `v_pk_mul_f32`, `v_pk_add_f32`, the WMMA scale
prefix and `tensor_load_to_lds`. Nothing else is rewritten, and a word LLVM itself decodes, with or
without a remark, is never waived. The list was checked against every verifier call of every make
target in the tree and against every kernel source assembled with its default options: none changes
its result.

The compiled Ergo TEP4 kernels of gfx1250 (`arch/gfx1250/engines/ergo/tep4`) have the same `0x80`
filler on more instructions, and the gfx1250 list names each of them:

- filler in the third source field: the VOP3 compares `v_cmp_lt_f32`, `v_cmp_eq_f32`, `v_cmp_gt_f32`,
  `v_cmp_lg_f32`, `v_cmp_eq_u16`, `v_cmp_ne_u16`, `v_cmp_lt_i32`, `v_cmp_gt_i32`, `v_cmp_ge_i32`,
  `v_cmp_eq_u32`, `v_cmp_le_u32`, `v_cmp_gt_u32`, `v_cmp_ne_u32` and `v_cmp_lt_i64`, the VOP3 form of
  `v_xor_b32`, and `v_cvt_scalef32_pk8_fp8_f32`, `v_ldexp_f32`, `v_mul_lo_u32`, `v_mul_hi_u32`,
  `v_writelane_b32`, `v_maximum_f32`;
- filler in the second and third source field: `v_s_exp_f32`, `v_s_rcp_f32`.

Three more things come with those kernels:

- **A literal operand.** A source field that holds `0xFF` takes a 32-bit literal from the dword
  behind the instruction, which is then one dword wider. An entry names the one source field that may
  do so; the literal is part of the instruction and is not judged as an instruction of its own.
  Entries with a literal first source: `v_cmp_lt_f32`, `v_cmp_gt_f32`, `v_cmp_lg_f32`, `v_cmp_eq_u16`,
  `v_cmp_ne_u16`, `v_cmp_gt_i32`, `v_cmp_eq_u32`, `v_cmp_gt_u32`, `v_mul_lo_u32`, `v_pk_mul_f32`,
  `v_pk_add_f32`; with a literal second source: `v_cvt_scale_pk8_bf16_fp8` (its scale). A literal in
  the other source, or in an entry that names none, fails as before.
- **An instruction the first listing hides.** The second dword of a non-canonical instruction, read
  as an instruction of its own, can take the word behind it as its literal (`v_pk_add_f32` with
  `neg_hi` set reads as `v_fmaak_f32`). That word may be the first one of another listed instruction,
  and LLVM lists it as raw data only once the instruction in front of it decodes. So the private copy
  is listed again as long as a listing shows a raw word that an entry covers, and the last listing
  is the one that is judged.
- **`v_mov_b16`** (VOP1 opcode `0x1C`, and VOP3 opcode `0x19C` with the filler in both unused source
  fields). The LLVM 22 disassembler decodes it for gfx1250 only with `--mattr=+real-true16`. The
  kernel is not listed with that attribute as a whole, because `kbundle.py` reads the operands of the
  default listing; the two entries carry the attribute instead. The canonical dwords of every
  `v_mov_b16` of a kernel are put back to back in a stream of their own, `s_endpgm` behind the last,
  and listed once with the attribute: each must decode to the named `v_mov_b16_e32` or
  `v_mov_b16_e64`, of the listed width, and the stream must hold nothing else (no raw word, no remark,
  no note). In the private copy `s_nop` words of the same width stand in for them, so the default
  listing stays aligned and judges every other word as before. The listing handed to the hot-swap
  gate shows the instruction as decoded, not the `s_nop` words, so its registers and its start are
  checked there. The `VERIFY NOTE` reports them as `true16:v_mov_b16_e32` and `true16:v_mov_b16_e64`.
  The VOP3 form without the filler matches no entry and fails.

With these entries all 52 TEP4 kernels pass `make verify` there. The kernel bytes are not changed,
`--strict` still takes no entry, and a raw word that matches no entry still fails.

A kernel may keep a constant table behind its code; the two rope kernels of the gfx1201 Qwen4 engine
end with 32 frequencies behind their last `s_endpgm`. Every word of a stream is judged as an
instruction, so such a table is declared with its size: `--data-tail BYTES`. Those bytes are not
judged; the instructions in front of them are, and they must end with `s_endpgm`, so that nothing
runs into the table. A table that is not declared, or declared with another size, fails as raw data
does anywhere else, and `--strict` takes no table: a hot-swap bundle is code only.

`--strict` accepts no waiver, no note and no `v_illegal`, and requires the stream to end with
`s_endpgm`.

`toolchain/verify/kbundle.py` (hot-swappable bundles, rule set `plasm-kbundle-static-gate/3`) judges
goldens and candidates alike with the strict listing (goldens may carry a waived encoding, flagged
`NONCANONICAL`; candidates may not) and adds:

- the last instruction is `s_endpgm`;
- **scalar instructions come from a closed list.** The scalar encoding classes hold everything that
  moves the program counter, changes wave or privileged state, or addresses registers through
  another register. `SCALAR_ALLOWED` and three refused groups are exactly the scalar mnemonics LLVM
  knows for the eight targets (`test_kbundle.py` decodes the opcode space of every target and
  compares), and a scalar mnemonic that is on none of them is refused. Refused: indirect jumps and
  calls under every spelling (`s_setpc_b64`, `s_set_pc_i64`, `s_swappc`, `s_add_pc_i64`, `s_call`,
  `s_rfe`), the fork / join and sub-vector loop branches, `s_movrel*`, `s_set_gpr_idx_*`,
  `s_set_vgpr_msb`, `s_alloc_vgpr`, halt / kill / trap, `s_setreg`, `s_setvskip`, priority,
  messages, trace data, and the cache-control instructions. Other instructions must belong to a
  family a compute kernel uses (`v_`, `ds_`, `global_`, `flat_`, `buffer_`, `tbuffer_`, `scratch_`,
  `tensor_`), without `v_movrel*`, `v_illegal`, global wave sync and the global data share;
- a trap-handler register (`ttmp`, where gfx11 and gfx12 pass the workgroup ids) only as a source
  operand of a scalar instruction: never the first operand, never in a vector, LDS or memory
  instruction, so no form with a second destination can write one;
- every branch target is an instruction inside the image;
- vector, scalar and accumulation registers within the declared counts, those within the RSRC1
  allocation, that within the target; the user-SGPR count;
- LDS instructions (also the tensor and `..._lds` loads and the `lds` flag of a buffer load) only
  with an LDS allocation, and constant LDS offsets within the static one, scaled as the two-address
  and stride-64 forms scale them; scratch instructions only with a private segment;
- the descriptor: no preload beyond the kernarg pointer, reserved bytes zero, no priority,
  privilege, debug, trap or exception bit, `LDS_SIZE` zero for an AQL queue;
- header, descriptor and target row consistent; the queue kind one the target is qualified for; no
  capability the backend lacks (`--queue`, `--backend-caps`; by default per-image RSRC3 and
  per-launch LDS, no scratch); CRC.

For a bundle that passes, the tool writes the receipt.

Limits, stated plainly: the gate does not prove memory safety of computed addresses, termination or
`s_wait_*` correctness, and it reads register use from the operands LLVM prints. A gfx1250 kernel
cannot use VGPRs above v255 (that needs `s_set_vgpr_msb`, which is refused). Containment of a wrong
candidate rests on the page permissions above and on the dry-run gate of the RFC (scratch-only
buffers, bounded fence, queue reset), which is future work. A drain that times out makes `hs_commit`
return `HS_E_DRAIN` with nothing published; recovering the queue is outside this deliverable.

## Latency

Why the swap path looks the way it does. The figures of this section are per-call timings on one
R9700 (Linux `/dev/kfd`, the queue of `kfd.asm`, one CPU pinned, time-stamp counter; medians unless a
column says otherwise), taken with timing programs that are not part of the tree. Where a figure is
compared with the runtime before this change, both ran alternately in one job on the same GPU.
`kfd_hotswap_test` prints the minimum, average and maximum of its own stage, commit and rollback
calls. First, raw PM4 on the queue, 1000 samples per row:

| One submission, 20 us of idle time before it | median | min |
|---|---:|---:|
| `CS_PARTIAL_FLUSH` + `RELEASE_MEM` (the fence) | 16.3 us | 12.1 us |
| `RELEASE_MEM` alone, with or without the L2 write-back | 16.4 us | 11.9 us |
| `ACQUIRE_MEM` (system scope) + `RELEASE_MEM` | 15.1 us | 11.4 us |
| two complete fences | 16.5 us | 12.1 us |
| a second fence, submitted while the first is in flight | +0.9 us | |

| Idle time before a fence | median |
|---|---:|
| none (submitted the moment the previous one arrived) | 11.0 us |
| 20 us | 16.2 us |
| 1 ms | 121 us |

A round trip is a wake-up of the command processor. Its cost does not depend on what is queued,
only on how long the queue was idle, and work that reaches a processor that is awake is nearly free.
A control operation is therefore fast exactly when it needs no answer from the GPU, and that is how
the sequence above is built: the drain is taken from the last fence when that fence already covers
everything queued, and the cache invalidate travels in the ring in front of the dispatch that needs
it.

Code in VRAM is written and read back through the PCI BAR, a write-combined mapping:

| Access to CPU-visible VRAM | median |
|---|---:|
| one ordinary load, 4 to 64 bytes wide | 1.1 to 1.7 us |
| 64 bytes with four `movntdqa` loads, many lines in one loop | 0.06 to 0.2 us per line |
| 64 bytes with four `movntdqa` loads, each line hashed before the next is loaded | 1.5 us per line |
| 4 KiB written (`rep movsb` / `rep stosd`), with the flush | 0.3 to 0.9 us |
| 7 lines read, the path used within the last 15 us | 1.4 us |
| 7 lines read after 20 us or more without an access | 15.2 us |
| 7 lines read after 1 ms without an access | 23.9 us |

Ordinary loads from such a mapping are bus reads, one after the other. The loader's read-back used
8-byte loads for the checksum and 4-byte loads for SHA-256: about 160 bus reads for a 400-byte
image, 250 us. It now fetches the lines of the image in one loop of streaming loads, which overlap
on the bus, and hashes the copy: 2.3 us for the same image while the path is in use. What remains
is the path itself: like the command processor it goes to sleep, and the first read after 20 us of
silence waits about 14 us for it. `hs_stage` in VRAM therefore takes 2.3 us back to back, 8 us
right behind a dispatch and 17 us from idle (in system memory 0.5 to 0.9 us, whatever came before).
A 12 KiB image, about the largest a 16 KiB cell takes, is staged in 37 us in VRAM (6.8 ms with
ordinary loads) and in 12 us in system memory: about 1 ns per byte for the two hash passes, and 1 to
2 ns per byte more for the read through the BAR. The guard fill is not what costs: 0 or 7.8 KiB of
fill differ by 0.2 us.

SHA-256 uses the SHA extensions of the processor where it has them (`hs_cpu_features`, asked once
by `hs_init`) and scalar rounds otherwise; both are tested against a reference.

What a swap costs on the host once no round trip is left: the admission gate (two atomic
operations to close, two to reopen), one launch record copied into the spare table, the header of
that table, one `xchg`. On an R9700 host `hs_commit`, `hs_rollback`, `hs_rollback_all` and
`hs_quiesce` take 30 to 60 ns on an idle queue when one call is timed, in either placement, and 256
calls in a row average 23 ns for a commit and 12 ns for a quiesce. They took 22 to 31 us with a
fence each.

The first dispatch after a swap costs what any dispatch of that kernel costs (a 64-thread kernel
with LDS: 21.3 us the first, 21.2 us the following ones; behind a swap between two resident images
19.1 and 19.0 us). The wake-up of the command processor is now in that dispatch, where a fenced
commit paid it once and left the processor awake for the dispatch behind it: the dispatch alone was
2.8 us shorter then, the commit 30 us longer, and swap plus first result went from 43 us to 19 us
(in VRAM from 314 us to 26 us for a new image, from 57 us to 17 us between resident ones). With
dispatches queued a commit is one fence behind them: 30 us where it was 42 us. In VRAM the first
dispatch of an image that was just written takes 1.0 to 1.5 us more than the following ones, as it
did before; between resident images there is no such difference.

## Adding a target

1. The row in `KB_TARGET_TABLE` and in `kbundle.py` already exists for all eight targets; adjust it
   only if `test_kbundle.py` disagrees with the assembler, or when a runtime with another queue kind
   is qualified.
2. Write a backend descriptor: the queue kind, the capabilities, and the six mandatory operations
   (`flush_writes`, `drain`, `invalidate`, `flush_icache`, `enqueue`, `sync`) on top of the runtime's
   allocate, enqueue and sync and the target's cache invalidate. AQL runtimes pass the bundle address
   as `kernel_object`. The ring writer must not overwrite unread packets.
3. Allocate the two code regions without GPU write permission where the driver allows it, report
   what was obtained, and call `hs_init`.
4. Build `hotswap/tests/hs_e2e.inc` with four bundles for the target and a small platform file
   (console, clock, `ht_open`). The test body is shared.

Only the gfx1201 backends exist today. For the other seven targets the bundle format, the validator
and the tools are tested (`test_kbundle.py`, `test_hotswap_core.py`); their backends and hardware
runs are open.

## Building and testing

Tools: NASM 3.0 or newer, `llvm-mc` and `llvm-objdump` with AMDGPU support (`LLVM=/opt/rocm/llvm/bin`
by default), a linker and `readelf` (binutils, or `LD=$(LLVM)/ld.lld READELF=$(LLVM)/llvm-readelf`),
`python3` 3.10 or newer (standard library only). The host needs SSE4.2 and SSE4.1 (`crc32` for the
image checksum, `movntdqa` for the read-back): `hs_init` returns `HS_E_CPU` on a processor without
them. The SHA extensions are used when CPUID reports them.

CPU-only (no GPU needed):

```sh
python3 toolchain/verify/tests/test_amdgpu_verify.py     # verifier, 8 targets, every waiver and its neighbours
python3 toolchain/verify/tests/test_kbundle.py           # bundle tool against llvm-mc, llvm-objdump and llc, 8 targets
python3 hotswap/tests/test_hotswap_core.py               # core: life cycle, planted violations, several threads
make -C arch/gfx1201/tests/hotswap all verify            # test binary + bundles + receipts, static checks
make -C arch/gfx1201/tests/hotswap test                  # Linux runtime against the device model
make -C baremetal hotswap-efi                            # BOOTX64_HOTSWAP.EFI
make -C baremetal test-hotswap                           # bare-metal runtime against the device model
```

`make test-cpu` runs all of them; `make verify` includes the builds and static checks.

`test_hotswap_core.py` also runs several threads inside the core. A dispatch is held right after it
loaded the published epoch, and at the backend's enqueue, while the control thread swaps the slot
and releases the old image; a reader holds a table while two commits cycle it through the spare; a
dispatch is held under `hs_rollback_all` and under `hs_quiesce`, an `hs_sync` under `hs_seal`; the
control thread is held inside a swap, after its drain and before its publication, while a dispatch
arrives (it must wait, and then launch the new image); and one and three native dispatch loops run
against thousands of stage / commit / rollback / release calls. The mock backend counts, on every
operation, dispatches of an image that was not published, operations that overlap, and images that
were dispatched since the last completed drain but sit in a cell that can be handed out again: the
last one is what a swap that reopened admission between its drain and its publication would
produce. All scenarios are repeated against a build without the gate (`-DHS_TEST_UNGATED`, test
builds only), where they must show the violation.

The device model (`hotswap/tests/gfx12_model.py`) executes the PM4 stream and interprets the kernels.
It is deliberately pessimistic: an instruction cache, an L1 and an L2 that each keep old code until
that level is invalidated; a host data path that hides BAR writes until it is flushed; register and
LDS allocation taken from the programmed RSRC1/RSRC2; page permissions; a TLB that keeps
translations until a full invalidate is processed, with an invalidate engine that acknowledges at
once, late or never; a consumer that reads the ring only when the host waits, and checks that no
published packet changed and that the producer never laps it. `hotswap/tests/gfx12_pm4.py` holds the
gfx12 `ACQUIRE_MEM` and `RELEASE_MEM` fields as the Linux driver defines them; every such packet the
host code queues is compared with them field by field.

Scenarios beyond the end-to-end runs: the ring over several laps with the consumer held behind (the
512 KiB ring as shipped, the same code with a 16 KiB ring, and the bare-metal ring), a consumer that
never comes back (the producer stops with an error, nothing published changes, all of it runs
once the consumer returns, and the batch that lost a dispatch stays failed until its owner ends it:
directly and through `hs_enqueue` / `hs_sync`, on both runtimes), the batch pattern of the existing
engines while the consumer stalls and comes back late (Linux: `kfd_enqueue` for a whole step
without a look at its status, then `kfd_sync`, which must fail; bare metal: the dispatch queue of
`amd_qwen4.inc` and `amd_m3_forward` of `amd_m3.inc`, assembled from the engine sources into the
hosted test), a fence that arrives late with dispatches queued behind it, a fence
that needs wrap padding, a full ring met by the cache flush, a ring too full of timed-out fences
for one more, what a swap sends to the GPU (nothing on a queue that is proved idle, for commit,
rollback, rollback of every slot and quiesce; one fence with dispatches queued, which then run the
image that was published when they were queued; a queue that stops answering fails a swap in flight
with nothing published; on both runtimes), code rewritten inside an open batch behind
`kfd_cache_flush_next`, a dispatch thread beside a swapping control thread on the real backend,
the entry-alignment check, and negative controls that must fail in the expected way: each cache
invalidate removed, the ordered acquire of `kfd_cache_flush_next` left out, HDP flush removed, the
TLB acknowledge withheld, no memory for a code region (a failed run, not a skipped placement),
read-only code required where the kernel refuses it, and a queue that stops answering (the run ends
at the first fence timeout).

### Running on an R9700

Linux, on a node with an R9700 and access to `/dev/kfd` and the render node:

```sh
make -C arch/gfx1201/tests/hotswap all verify
./arch/gfx1201/tests/hotswap/build/kfd_hotswap_test          # 200 swaps per placement
./arch/gfx1201/tests/hotswap/build/kfd_hotswap_test 2000     # longer swap loop
./arch/gfx1201/tests/hotswap/build/kfd_hotswap_test 200 rw   # GPU-writable code regions
./arch/gfx1201/tests/hotswap/build/kfd_hotswap_test 200 ro   # read-only code regions or fail
```

The binary is static, has no libc and embeds its four bundles and their receipts, so it can also be
built elsewhere and copied to the node. It selects the GPU like the other gfx1201 programs: the first
gfx1201 node of the KFD topology, or the node named by `PLASM_KFD_NODE=<n>` (with
`PLASM_RENDER_NODE=<path>` to override its render node). It runs the whole sequence once with the
code in system memory and once in CPU-visible VRAM, prints one `PASS`/`FAIL` line per check, the swap
latencies, and ends with

```
*** HOTSWAP-GFX1201 PASS: live hot-swap gen0 -> gen1 -> gen2 -> gen3 -> golden verified, placements run: N ***
```

Exit status: 0 pass, 1 a check failed, 2 the device could not be opened.

The VRAM placement is skipped with a `SKIP` line only where it cannot exist: on a GPU whose BAR does
not cover VRAM (KFD refuses CPU-visible VRAM there) or on a kernel without the HDP flush page; the
pass line then says `placements run: 1`. Any other failure to set a placement up is a failed run. If
a fence times out, or the ring is full and the GPU does not consume it, the placement ends at once
with an `ABORT` line instead of waiting for the same timeout in every remaining step.

The four kernels (`arch/gfx1201/tests/hotswap/k_hs_gen*.s`) share one kernarg contract and differ in
everything else:

| Generation | Computation | Workgroup | VGPRs | LDS | RSRC1 / RSRC2 / RSRC3 |
|---|---|---|---|---|---|
| 0 (golden) | `out[i] = 3*i + base` | 256 | 4 | none | `0xE00F0000` / `0x84` / `0x10` |
| 1 | LDS mirror within the workgroup, uses `v40..v47` | 64 | 48 | 256 B + barrier | `0xE00F0005` / `0x8084` / `0x20` |
| 2 | four elements per thread, LDS at offsets 3584..4095 | 128 | 24 | 4096 B + barrier | `0xE00F0002` / `0x40084` / `0x30` |
| 3 | LDS mirror at byte 6144 and up: more than it allocates | 64 | 16 | 512 B static, launched with 8192 B | `0xE00F0001` / `0x80084` (as launched) / `0x40` |

Generation 1 run with generation 0's RSRC1 would use unallocated registers, and without its LDS
allocation would have no LDS; the reverse mismatches produce wrong launch shapes. Generation 3 run
without the LDS its launch asks for stores out of range and produces a wrong output. A stale cache
or a lost launch parameter of any kind therefore shows up as a wrong output, not as a silent pass.

Bare metal (UEFI, GPU passed through to a VM or booted directly):

```sh
make -C baremetal hotswap-efi
cd baremetal && python3 tests/boot_vfio_amd.py --efi build/BOOTX64_HOTSWAP.EFI shutdown
```

The image prints the same check lines on the console and ends with
`*** HOTSWAP-GFX1201 BARE-METAL PASS: live hot-swap gen0 -> gen1 -> gen2 -> gen3 -> golden verified ***`.
