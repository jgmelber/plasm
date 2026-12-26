# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU-only test of the bare-metal live hot-swap path (drivers/amd_gfx12/amd_hotswap.inc).

Assembles tests/hotswap_host.asm, which %includes the real bare-metal sources of
BOOTX64_HOTSWAP.EFI (amd_m2.inc bring-up, flat hot-swap core, backend, hs_e2e.inc) and replaces
only BAR/MMIO/console access, links it into a shared object and runs amd_m2_init in this process.
The GPU is hotswap/tests/gfx12_model.py behind a model of the bare-metal address space:

  * VRAM is a buffer; the GPU sees CPU writes to it only after an HDP flush
  * GPU virtual addresses go through the GFX12 page tables the driver built in VRAM (PDB2 ->
    PDB1 -> PDB0 -> PTB), with a TLB that keeps a translation until the driver's invalidate
    request is processed; the invalidate engine acknowledges a request at once, late, or never
  * read / write / execute bits of the PTEs are enforced
  * the command ring is read only when the driver sleeps: the consumer lags the producer

Scenarios:
  bare-metal/e2e   the M2 self tests (NOP, WRITE_DATA, k_smoke), the page-protection edits, the whole
                   end-to-end hot-swap sequence; then the GPU can no longer write to a code region or
                   execute the data region, and every ACQUIRE_MEM / RELEASE_MEM of the hot-swap
                   backend matches the Linux gfx12 definitions field by field
  tlb/*            the TLB invalidate is acknowledged late (still passes), or never: with warm,
                   writable translations in the TLB the protection change is reported as failed and
                   nothing is published; also when the acknowledge is missing only at hs_seal
  ring/*           numbered packets through amd_m2_ring_append with the consumer held behind for
                   several laps of the ring: none lost, repeated, reordered or overwritten; a
                   consumer that never comes back makes the writer refuse instead (also through
                   hs_enqueue: HS_E_NOROOM), and the batch that lost a packet that way stays failed,
                   also when the consumer comes back, until its owner ends it
  swap/*           what a swap costs and what it still proves: on a queue that is proved idle, hs_commit,
                   hs_rollback, hs_rollback_all and hs_quiesce write no packet and wait for nothing, and
                   the next dispatch is preceded by the system-scope acquire; with dispatches queued they
                   fence once, those dispatches run the image that was published when they were queued,
                   and a queue that stopped answering fails the swap with nothing published
  engine/*         the queue routines of the existing engines, taken from their sources (the dispatch
                   queue of each of the four Qwen4 engines, amd_m3_forward of amd_m3.inc), while the
                   consumer is held and comes back late: a refused packet ends the batch (q4_fatal with
                   the queue state of the last dispatch that is in the ring; no token from
                   amd_m3_forward) and no later fence turns it into a success
  control/*        negative controls: instruction-cache, L1, L2 invalidate or HDP flush made
                   ineffective must fail; a dead queue ends the run at its first fence timeout

Needs nasm, GNU ld, llvm-objdump; no GPU, no QEMU.
"""

import argparse
import ctypes
import mmap
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "hotswap" / "tests"))
sys.path.insert(0, str(ROOT / "toolchain" / "verify"))
import amdgpu
import gfx12_model as gm
import gfx12_pm4 as pm4

PAGE = 4096
VRAM_BYTES = 48 << 20
FB_START = 0x0000_0080_0000_0000  # GPU address of VRAM offset 0 (system aperture)
RING_OFF, RING_DWORDS, WPTR_OFF, FENCE_OFF = 0x01000000, 65536, 0x01042000, 0x01044000
REG_PT_BASE_LO, REG_INV_ACK = 0x168F, 0x1659
VA_BASE = 0x0000_2000_0000_0000
GOLD_OFF, STAGE_OFF, DATA_OFF = 0x02000000, 0x02100000, 0x02200000
EV_EMIT, EV_DELAY, EV_HDP, EV_TLB = 1, 2, 3, 4
PTE_VALID, PTE_EXEC, PTE_READ, PTE_WRITE, PTE_IS_LEAF = 1 << 0, 1 << 4, 1 << 5, 1 << 6, 1 << 63
TLB_REQ_LEVELS = 0x00F80000  # GCVM_INVALIDATE_ENG0_REQ: L2 PTEs, L2 PDE0..PDE2, L1 PTEs
PA_MASK = 0x0000_FFFF_FFFF_F000
# what the GPU reads through its own path and the driver writes through BAR0
HDP_WINDOWS = ((0x01000000, 0x00046000), (0x01050000, 0x00013000), (0x01100000, 0x00300000), (0x02200000, 0x00010000))
# arena of the engine/* scenarios (their own HDP window): two kernels, the outputs, the M3 state page, and from
# the engine's Q4_SLOT_KERNARG (0x40000 .. 0x120000) on the kernarg ring of a Qwen4 engine
ENGINE_OFF, ENGINE_BYTES, ENGINE_KERNEL_STRIDE = 0x02400000, 0x00180000, 0x2000
ENGINE_OUT, ENGINE_M3_STATE = 0x10000, 0x18000
HDP_CODE_WINDOW = (GOLD_OFF, 0x00200000)  # golden region + staging arena
BANNER = "HOTSWAP-GFX1201: bare-metal live kernel hot-swap"
FLOOD_MARK = 0x5EC00000  # BM_FLOOD_MARK of hotswap_host.asm
HS_E_NOROOM, HS_E_DRAIN = -30, -23
HT_GEN3_LDS = 8192  # the LDS a launch of generation 3 asks for (hs_e2e.inc)
M3_STATE_OFF = ENGINE_OFF + ENGINE_M3_STATE  # state page of the M3 scenario: token, position, next token
# q4_fatal code for a packet the ring refused: 0xE0FE in amd_qwen4.inc, 0xE0FE0000 | q4_queued_disps in the
# three engines that report their fence timeout as 0xE0FF0000 | q4_queued_disps
Q4_E_RING = 0xE0FE
# The queue routines of the existing engines that the engine/* scenarios run: first line of the part, the line
# behind its last one. Section 4 of a Qwen4 engine is its dispatch queue, up to the macro that wraps it.
Q4_PART, Q4_DEFINES = ("; 4. ", "%macro Q4_ENQ 4"), ("%define Q4_MAX_BATCH_DISPS ", "%define Q4_SLOT_KERNARG ")
M3_PART = ("amd_m3_forward:", "amd_m3_init:")
RESOURCES = {(0xE00F0000, 0x84, 0x10, 256), (0xE00F0005, 0x8084, 0x20, 64), (0xE00F0002, 0x40084, 0x30, 128),
             (0xE00F0001, 0x80084, 0x40, 64)}  # fmt: skip


class BareMetalMemory:
    """GPU view of the bare-metal machine: system aperture + GPUVM page tables, behind the HDP."""

    def __init__(self, vram, regs, *, honour_hdp=True):
        self.vram, self.regs, self.honour_hdp = vram, regs, honour_hdp
        self.windows = HDP_WINDOWS
        self.shadow = bytearray(len(vram))
        self.tlb = {}
        self.tlb_flushes, self.tlb_requests = 0, 0

    def hdp_flush(self):
        # honour_hdp=False is the negative control: flushes do nothing for the hot-swap code regions
        for off, size in self.windows + ((HDP_CODE_WINDOW,) if self.honour_hdp else ()):
            self.shadow[off : off + size] = self.vram[off : off + size]

    def gpu_bytes(self, off, n):
        return bytes(self.shadow[off : off + n])

    def page(self, va):
        """(VRAM offset of the page, PTE flags) for a GPU virtual page, through the TLB."""
        key = va & -PAGE
        if key in self.tlb:
            return self.tlb[key]
        if FB_START <= va < FB_START + len(self.vram):  # system aperture: the ring, the fence, WRITE_DATA
            hit = (key - FB_START, PTE_VALID | PTE_READ | PTE_WRITE)
        else:
            table = self.regs[REG_PT_BASE_LO] & ~0xFFF
            if not self.regs[REG_PT_BASE_LO] & PTE_VALID:
                raise gm.ModelError("GPUVM access before the page-table base was programmed")
            hit = None
            for shift in (39, 30, 21, 12):
                (entry,) = struct.unpack("<Q", self.gpu_bytes(table + 8 * ((va >> shift) & 511), 8))
                if not entry & PTE_VALID:
                    raise gm.ModelError(f"GPU access to unmapped address 0x{va:x}")
                if shift == 12 or (shift == 21 and entry & PTE_IS_LEAF):
                    size = 1 << shift
                    hit = ((entry & PA_MASK & -size) + (va & (size - 1) & -PAGE), entry)
                    break
                table = entry & PA_MASK
        self.tlb[key] = hit
        return hit

    def lookup(self, va, n, need):
        """Offsets of every page of [va, va+n), after checking the access right."""
        out = []
        for page_va in range(va & -PAGE, va + n, PAGE):
            off, flags = self.page(page_va)
            if need == "x" and not flags & PTE_EXEC:
                raise gm.ModelError(f"instruction fetch from non-executable memory 0x{va:x}")
            if need == "w" and not flags & PTE_WRITE:
                raise gm.ModelError(f"GPU store to memory without write permission 0x{va:x}")
            if not flags & PTE_READ:
                raise gm.ModelError(f"GPU access to unreadable memory 0x{va:x}")
            out.append(off)
        return out

    def _span(self, va, n, need):
        pos, end = va, va + n
        for off in self.lookup(va, n, need):
            lo = pos & (PAGE - 1)
            take = min(PAGE - lo, end - pos)
            yield off + lo, take
            pos += take

    def read(self, va, n, need="r"):
        return b"".join(self.gpu_bytes(off, take) for off, take in self._span(va, n, need))

    def write(self, va, data):
        done = 0
        for off, take in self._span(va, len(data), "w"):
            self.vram[off : off + take] = data[done : done + take]
            self.shadow[off : off + take] = data[done : done + take]
            done += take

    def host_view(self, va, n):
        return b"".join(bytes(self.vram[off : off + take]) for off, take in self._span(va, n, "r"))


class BareMetalSim:
    def __init__(self, lib_path, objdump, *, honour_hdp=True, honour_gli_inv=True, honour_gl1_inv=True,
                 honour_gl2_inv=True, quiet=True, dead_after=None, ack_after=0, ack_from=None):  # fmt: skip
        self.quiet = quiet
        self.dead_after, self.dead_polls = dead_after, 0  # the queue stops answering after that many dispatches
        self.dead = False  # set by a test: the consumer does not read the ring at all
        self.revive_at = None  # ... until the driver has slept that many times in all
        self.eager = False  # the consumer also reads at every kick (for a driver that polls without sleeping)
        # TLB invalidate engine: it acknowledges a request after `ack_after` sleeps of the driver (0 = at
        # once), and never from request number `ack_from` on
        self.ack_after, self.ack_from, self.ack_wait, self.full_requests = ack_after, ack_from, None, 0
        self.rewarm = ack_from is not None  # the regions are touched again between the invalidates
        self.vram = mmap.mmap(-1, VRAM_BYTES)
        self.doorbell = mmap.mmap(-1, 2 * PAGE)
        self.lib = ctypes.CDLL(str(lib_path))
        self.regs = (ctypes.c_uint32 * (2 * 0x10000)).in_dll(self.lib, "bm_gc_regs")
        self.mem = BareMetalMemory(self.vram, self.regs, honour_hdp=honour_hdp)
        self.model = gm.Gfx12Model(self.mem, objdump, amdgpu.wrap_amdgpu_elf, honour_gli_inv=honour_gli_inv,
                                   honour_gl1_inv=honour_gl1_inv, honour_gl2_inv=honour_gl2_inv)  # fmt: skip
        self.executed, self.published, self.queued = 0, 0, {}  # ring positions; published dwords not yet executed
        self.max_behind, self.delays = 0, 0
        self.console, self.errors, self.events = bytearray(), [], []
        self.hotswap_from = None  # index into model.packets where the hot-swap test begins
        self.warm = {}  # translations the GPU held when the hot-swap test began
        ctypes.c_uint64.in_dll(self.lib, "gpu_bar0").value = ctypes.addressof(ctypes.c_char.from_buffer(self.vram))
        ctypes.c_uint64.in_dll(self.lib, "gpu_bar1").value = ctypes.addressof(ctypes.c_char.from_buffer(self.doorbell))
        ctypes.c_uint64.in_dll(self.lib, "amd_fb_start").value = FB_START
        self.hook = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_long, ctypes.c_long)(self.event)
        ctypes.c_void_p.in_dll(self.lib, "bm_hook").value = ctypes.cast(self.hook, ctypes.c_void_p).value
        u32 = ctypes.c_uint32
        for name, args, res in (("bm_test_main", (), ctypes.c_int), ("bm_ring_sync", (), ctypes.c_int),
                                ("bm_ring_flood", (u32, u32), u32), ("bm_ring_reset", (), ctypes.c_int),
                                ("bm_hs_flood", (u32,), u32), ("bm_hs_sync", (), ctypes.c_int64),
                                ("bm_q4_start", (ctypes.c_uint64,), ctypes.c_int64),
                                ("bm_q4_batch", (u32, u32), ctypes.c_int64), ("bm_q4_flush", (), ctypes.c_int64),
                                ("bm_m3_forward", (u32, u32, u32), ctypes.c_int)):  # fmt: skip
            getattr(self.lib, name).argtypes, getattr(self.lib, name).restype = args, res

    def event(self, kind, arg):
        try:
            if kind == EV_EMIT:
                self.console.append(arg & 0xFF)
                if not self.quiet:
                    sys.stdout.write(chr(arg & 0xFF))
                if arg == 10 and self.hotswap_from is None and BANNER in self.console.decode(errors="replace"):
                    self.on_hotswap_start()
            elif kind == EV_HDP:
                self.events.append("hdp")
                self.mem.hdp_flush()
                self.note_queued()
                if self.eager and not self.dead:
                    self.run_gpu()
            elif kind == EV_TLB:
                # pessimistic: only a request for VMID 0 that names every cached level drops translations,
                # and only when the engine gets to process it (then it acknowledges)
                self.mem.tlb_requests += 1
                self.regs[REG_INV_ACK] = 0
                if not (arg & 1 and arg & TLB_REQ_LEVELS == TLB_REQ_LEVELS):
                    self.regs[REG_INV_ACK] = 1  # the VMID-only request of the GPUVM setup: not under test
                    return 0
                self.full_requests += 1
                if self.ack_from is not None and self.full_requests >= self.ack_from:
                    self.ack_wait = None  # the engine never answers this one
                elif self.ack_after == 0:
                    self.tlb_done()
                else:
                    self.ack_wait = self.ack_after
            elif kind == EV_DELAY:
                self.delays += 1
                if self.revive_at is not None and self.delays >= self.revive_at:
                    self.dead, self.revive_at = False, None
                if self.ack_wait is not None:
                    self.ack_wait -= 1
                    if self.ack_wait <= 0:
                        self.ack_wait = None
                        self.tlb_done()
                self.run_gpu()
        except Exception as exc:  # noqa: BLE001 - never unwind a Python exception through assembly frames
            self.errors.append(f"{type(exc).__name__}: {exc}")
        return 0

    def tlb_done(self):
        self.mem.tlb.clear()
        self.mem.tlb_flushes += 1
        self.regs[REG_INV_ACK] = 1
        if self.rewarm:  # the GPU uses the pages again: it holds their translations as they are now
            for va in self.warm.values():
                self.mem.lookup(va, 4, "r")

    def on_hotswap_start(self):
        """The M2 bring-up is done. Warm the TLB the way a GPU that has used these pages would have it."""
        self.hotswap_from, self.delays_at_start = len(self.model.packets), self.delays
        for name, va in (("golden region", VA_BASE + GOLD_OFF), ("staging arena", VA_BASE + STAGE_OFF),
                         ("kernarg/output region", VA_BASE + DATA_OFF)):  # fmt: skip
            self.mem.lookup(va, 4, "w")  # writable and executable so far
            self.mem.lookup(va, 4, "x")
            self.warm[name] = va

    def ring(self, start, end):
        raw, pos = b"", start
        while pos < end:
            at = pos % RING_DWORDS
            take = min(end - pos, RING_DWORDS - at)
            raw += self.mem.gpu_bytes(RING_OFF + 4 * at, 4 * take)
            pos += take
        return list(struct.unpack(f"<{end - start}I", raw))

    def wptr(self):
        return struct.unpack("<Q", self.mem.gpu_bytes(WPTR_OFF, 8))[0]

    def note_queued(self):
        """At a flush the GPU can see the write pointer: remember every dword that was published."""
        end = self.wptr()
        if end > self.published:
            behind = end - self.executed
            self.max_behind = max(self.max_behind, behind)
            if behind > RING_DWORDS - 1:
                self.errors.append(f"the writer lapped the consumer: write pointer {end}, read pointer {self.executed}")
            for i, dword in enumerate(self.ring(self.published, end), self.published):
                self.queued[i] = dword
            self.published = end

    def check_published(self):
        """Every published dword the consumer has not executed is still what it was when it was published."""
        now = self.ring(self.executed, self.published)
        changed = [i for i, dword in enumerate(now, self.executed) if self.queued[i] != dword]
        if changed:
            self.errors.append(f"queued PM4 dwords changed after they were published (first at {changed[0]})")
        return not changed

    def run_gpu(self):
        if self.dead or (self.dead_after is not None and len(self.model.dispatches) >= self.dead_after):
            self.dead_polls += 1
            return
        end = self.published
        if end <= self.executed:
            return
        self.check_published()
        dwords = [self.queued.pop(i) for i in range(self.executed, end)]
        try:
            self.model.run_pm4(dwords)
        except gm.ModelError as exc:
            self.errors.append(f"ModelError: {exc}")
            tail = [i for i, d in enumerate(dwords) if d == 0xC0064900]
            if tail:  # still signal the fence, so the driver reports the failure instead of timing out
                self.model.run_pm4(dwords[tail[-1] :])
        self.executed = end

    def allowed(self, va, need):
        """Whether the GPU may access va right now: through the TLB as the driver left it."""
        try:
            self.mem.lookup(va, 4, need)
        except gm.ModelError:
            return False
        return True

    def forbidden(self, what, va, need):
        if not self.allowed(va, need):
            return True
        self.errors.append(f"the GPU can still {what}")
        return False

    def text(self):
        return self.console.decode(errors="replace")

    def hotswap_packets(self):
        return self.model.packets[self.hotswap_from :] if self.hotswap_from is not None else []

    def flood_values(self, fixed=0):
        """Sequence numbers of the bm_ring_flood packets the GPU executed, in order (one per packet).

        A packet carries 1 + (number % 7) data dwords, or `fixed` of them where the test asked for that.
        """
        out = []
        for opcode, _hdr, body in self.model.packets:
            if opcode == gm.OP_WRITE_DATA and body[3] & 0xFFF00000 == FLOOD_MARK:
                if len(set(body[3:])) != 1 or len(body) - 3 not in ((body[3] & 0xFFFFF) % 7 + 1, fixed):
                    self.errors.append(f"flood packet {body[3] & 0xFFFFF} arrived damaged")
                out.append(body[3] & 0xFFFFF)
        return out


def check_stream(sim) -> list[str]:
    """Every ACQUIRE_MEM and RELEASE_MEM of the hot-swap backend, field by field (gfx12_pm4.py)."""
    errors, seq, packets = [], None, sim.hotswap_packets()
    for i, (opcode, hdr, body) in enumerate(packets):
        if opcode == gm.OP_ACQUIRE_MEM:
            as_system = pm4.check_acquire_mem(hdr, list(body), pm4.GCR_SYSTEM)
            if as_system and pm4.check_acquire_mem(hdr, list(body), pm4.GCR_AGENT):
                errors += [f"packet {i}: {e}" for e in as_system]
        elif opcode == gm.OP_RELEASE_MEM:
            seq = body[4] | body[5] << 32 if seq is None else seq + 1
            errors += [f"packet {i}: {e}" for e in pm4.check_fence(hdr, list(body), FB_START + FENCE_OFF, seq)]
            if i == 0 or packets[i - 1][0] != gm.OP_EVENT_WRITE:
                errors.append(f"packet {i}: fence without a CS_PARTIAL_FLUSH in front of it")
        elif opcode == gm.OP_EVENT_WRITE and (hdr != 0xC0004600 or body != (0x80000407,)):
            errors.append(f"packet {i}: EVENT_WRITE 0x{hdr:08x} {body} is not CS_PARTIAL_FLUSH with offload")
    kinds = {body[6] for opcode, _hdr, body in packets if opcode == gm.OP_ACQUIRE_MEM}
    if kinds != {0x0001C3F1, 0x000101C0}:  # system scope at a batch start and a cache flush, agent scope inside
        errors.append(f"GCR_CNTL values {sorted(hex(k) for k in kinds)}, expected 0x1c3f1 and 0x101c0")
    return errors


def engine_paths(out, q4_source):
    """engine_paths.inc for hotswap_host.asm: the queue routines of the existing engines, as their sources have them."""
    drivers = ROOT / "baremetal" / "drivers" / "amd_gfx12"
    text = ["; written by test_hotswap_bm.py: parts of the engine sources, unchanged\n"]
    for source, (first, behind), defines in ((q4_source, Q4_PART, Q4_DEFINES), ("amd_m3.inc", M3_PART, ())):
        lines = (drivers / source).read_text().splitlines(keepends=True)
        start = [i for i, line in enumerate(lines) if line.startswith(first)]
        end = [i for i, line in enumerate(lines) if line.startswith(behind)]
        found = [line for line in lines if defines and line.startswith(defines)]
        if len(start) != 1 or len(end) != 1 or end[0] <= start[0] or len(found) != len(defines):
            raise SystemExit(f"{source}: the part from `{first}` to `{behind}` is not where this test expects it")
        text += [*found, f"; ---- {source}, lines {start[0] + 1}..{end[0]} ----\n", *lines[start[0] : end[0]]]
    (out / "engine_paths.inc").write_text("".join(text))


def build(args, q4_source="amd_qwen4.inc"):
    out = args.build / "hotswap_host"
    out.mkdir(parents=True, exist_ok=True)
    obj, so = out / "hotswap_host.o", out / "libhotswap_host.so"
    engine_paths(out, q4_source)
    inc = [f"-I{ROOT / 'baremetal'}/", f"-I{ROOT / 'hotswap'}/", f"-I{ROOT / 'hotswap' / 'tests'}/",
           f"-I{args.build / 'hotswap_k'}/", f"-I{out}/"]  # fmt: skip
    flags = ["-Wall", "-Werror", "-w-unknown-warning", "-w-reloc-rel", "-w-reloc-abs", "-f", "elf64"]
    subprocess.check_call([args.nasm, *inc, *flags, str(HERE / "hotswap_host.asm"), "-o", str(obj)])
    subprocess.check_call(["ld", "-shared", "-Bsymbolic", "-z", "noexecstack", "-o", str(so), str(obj)])
    return so


def scenario(args, name, *, expect_fail=False, **kw):
    sim = BareMetalSim(build(args), args.objdump, quiet=not args.verbose, **kw)
    rc = sim.lib.bm_test_main()
    text = sim.text()
    d = sim.model.dispatches
    stale = [x for x in d if x["stale"]]
    info = (f"rc={rc} dispatches={len(d)} icache invalidates={sim.model.stats['icache_invalidate']} "
            f"hdp flushes={sim.events.count('hdp')} tlb flushes={sim.mem.tlb_flushes} model errors={len(sim.errors)}")  # fmt: skip
    if kw.get("dead_after") is not None:
        # one fence timeout (HSBM_TIMEOUT_MS one-millisecond polls) ends the run; it must not be waited for again and again
        ok = rc == 1 and "ABORT the queue stopped answering" in text and text.count("SUMMARY") == 1
        ok = ok and "BARE-METAL FAIL" in text and not sim.errors and 2900 <= sim.dead_polls <= 3100
        info += f" timeout polls={sim.dead_polls}"
    elif expect_fail:
        ok = rc != 0 and (sim.errors or stale)
    else:
        ok = rc == 0 and not sim.errors and not stale and "M2-AMD PASS" in text and "BARE-METAL PASS" in text
        ok = ok and "FAIL" not in text and text.count("SUMMARY") == 1
        # every generation ran with its own resources (the first dispatch is the M2 k_smoke)
        ok = ok and {(x["rsrc1"], x["rsrc2"], x["rsrc3"], x["threads"]) for x in d} == RESOURCES
        ok = ok and all(set(gm.PER_KERNEL_REGS) <= x["programmed"] for x in d[1:])
        # containment: no write to a page the GPU can execute, no execute of a page it can write
        ok = ok and sim.forbidden("write to the golden region", VA_BASE + GOLD_OFF, "w")
        ok = ok and sim.forbidden("write to the staging arena", VA_BASE + STAGE_OFF + 0x4000, "w")
        ok = ok and sim.forbidden("execute the kernarg/output region", VA_BASE + DATA_OFF, "x")
        # three protection changes (staging arena, data, golden region), each acknowledged by the engine
        ok = ok and sim.mem.tlb_flushes >= 3 and sim.mem.lookup(VA_BASE + GOLD_OFF, 4, "x")
        # one more batch, of three dispatches without a sync in between: the agent-scope barrier
        ran = len(d)
        ok = ok and sim.lib.bm_hs_flood(3) == 3 and sim.lib.bm_hs_sync() == 0 and len(d) == ran + 3
        packet_errors = check_stream(sim) if ok else []
        ok = ok and not packet_errors
        info += f" {packet_errors[:2]}" if packet_errors else ""
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {info}" + ("" if ok else f" {sim.errors[:3]}"))
    if not ok and not args.verbose:
        print(text[-2500:])
    return ok


def scenario_tlb_withheld(args, name, *, ack_from):
    """The invalidate engine does not acknowledge: the protection change is reported, not assumed."""
    sim = BareMetalSim(build(args), args.objdump, quiet=not args.verbose, ack_from=ack_from)
    rc = sim.lib.bm_test_main()
    text, why = sim.text(), []

    def need(cond, what):
        if not cond:
            why.append(what)

    hot = sim.model.dispatches[1:]  # dispatches after the M2 k_smoke
    need(
        rc != 0 and "FATAL setup failed" in text and "BARE-METAL FAIL" in text, f"rc={rc}: the failure was not reported"
    )
    need("BARE-METAL PASS" not in text and "PASS  generation" not in text and not hot, "something was dispatched")
    need(text.count("TLB invalidate was not acknowledged") == 1, "the driver did not say why")
    need(sim.full_requests == ack_from and sim.mem.tlb_flushes == ack_from - 1, f"{sim.full_requests} requests")
    need(not sim.errors, f"model errors {sim.errors[:2]}")
    # the driver waited its bounded time, once: the 100 one-millisecond sleeps of the timeout (+ the clock calibration)
    waited = sim.delays - sim.delays_at_start
    need(100 <= waited <= 105, f"the driver slept {waited} times for the acknowledge")
    # The GPU still holds the translations it had: had the driver gone on, the GPU could write to pages that
    # are meant to be read + execute only. That is what the refused protection change says.
    stale = {what: sim.allowed(va, "w") for what, va in sim.warm.items()}
    target = "staging arena" if ack_from == 1 else "golden region"
    need(stale[target], f"the model lost the stale writable translation of the {target}")
    if ack_from > 1:  # the two earlier changes were acknowledged and are in effect
        need(not stale["staging arena"] and not sim.allowed(sim.warm["kernarg/output region"], "x"), "earlier changes")
    ok = not why
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: rc={rc}, invalidate {ack_from} of the hot-swap backend never "
          f"acknowledged: reported as a failed setup after {waited} ms, nothing published or dispatched; the GPU "
          f"could still write to the {target} through its stale translation {why[:3]}")  # fmt: skip
    if not ok and not args.verbose:
        print(text[-1500:])
    return ok


def scenario_ring(args, name, *, packets=30000):
    """amd_m2_ring_append with the consumer reading only when the writer sleeps: several laps of the ring."""
    sim = BareMetalSim(build(args), args.objdump, quiet=not args.verbose)
    assert sim.lib.bm_test_main() == 0 and not sim.errors, sim.errors[:3]
    start, fences = sim.published, sim.model.fences
    appended = sim.lib.bm_ring_flood(packets, 37)
    ok = appended == packets and sim.lib.bm_ring_sync() == 1
    laps = (sim.published - start) / RING_DWORDS
    values = sim.flood_values()
    forced = sim.model.fences - fences - 1
    ok = ok and values == list(range(packets)) and not sim.errors and not sim.queued
    ok = ok and laps >= 3 and 0.9 * RING_DWORDS <= sim.max_behind <= RING_DWORDS - 1 and forced >= int(laps) - 1
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {appended} numbered packets over {laps:.1f} laps of the "
          f"{RING_DWORDS}-dword ring, consumer up to {sim.max_behind} dwords behind, {forced} fences forced by a "
          f"full ring; executed once each, in order: {values == list(range(packets))} {sim.errors[:2]}")  # fmt: skip
    return ok


def scenario_ring_padding(args, name):
    """64-dword packets into a full ring whose end is near: the padding in front of a packet that does not
    fit before the ring end counts against the room like the packet itself.

    The writer's floor is the last fence the consumer answered. It is put a little behind the ring start,
    so that the ring is full again just in front of the ring end, at many distances from it.
    """
    sim = BareMetalSim(build(args), args.objdump, quiet=not args.verbose)
    assert sim.lib.bm_test_main() == 0 and not sim.errors, sim.errors[:3]
    wptr = ctypes.c_uint64.in_dll(sim.lib, "amd_m2_wptr")
    floor = ctypes.c_uint64.in_dll(sim.lib, "amd_m2_rfloor")
    size = ctypes.c_uint32.in_dll(sim.lib, "bm_flood_data")
    why, floors, total, big = [], set(), 0, 60

    def need(cond, what):
        if not cond:
            why.append(what)

    def flood(count, data_dwords, kick=0):
        nonlocal total
        size.value = data_dwords
        got = sim.lib.bm_ring_flood(count, kick)
        total += got
        return got

    for target in range(20, 131, 3):
        # large packets up to the ring end, small ones across it and on to `target` dwords behind the start
        to_end = RING_DWORDS - wptr.value % RING_DWORDS
        need(flood(max(0, (to_end - 96) // (big + 4)), big, 64) == max(0, (to_end - 96) // (big + 4)), "walk")
        while not target <= wptr.value % RING_DWORDS < RING_DWORDS // 2:
            need(flood(1, 0) == 1, "a small packet was refused")
        at = wptr.value % RING_DWORDS
        need(sim.lib.bm_ring_sync() == 1, "the fence that is to be the floor")
        # the consumer stops; 64-dword packets until the writer refuses (it first moves its floor up to that fence)
        sim.dead = True
        got = flood(1200, big, 16)
        need(0 < got < 1200 and floor.value % RING_DWORDS == at, f"{got} packets, floor at {floor.value % RING_DWORDS}")
        floors.add(at)
        sim.note_queued()
        need(wptr.value - floor.value <= RING_DWORDS - 1 and sim.max_behind <= RING_DWORDS - 1,
             f"floor at {at}: {wptr.value - floor.value} dwords in use, consumer {sim.max_behind} behind")  # fmt: skip
        need(sim.check_published() and not sim.errors, f"floor at {at}: {sim.errors[:1]}")
        sim.dead = False
        sim.run_gpu()
        # a packet was refused: the batch stays failed, with the consumer back, until its owner ends it
        need(sim.lib.bm_ring_sync() == 0, "the fence wait succeeded for a batch that lost a packet")
        need(sim.lib.bm_ring_reset() == 0 and sim.lib.bm_ring_sync() == 1, "the fence after the consumer came back")
        if why:
            break
    need(sim.flood_values(big) == list(range(total)), "packets lost, repeated or reordered")
    need(not sim.errors and not sim.queued and len(floors) >= 25, f"{len(floors)} floors {sim.errors[:2]}")
    ok = not why
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {total} packets, 64-dword ones into a full ring that ends just in "
          f"front of the ring end, for {len(floors)} positions of the floor ({min(floors, default=0)}.."
          f"{max(floors, default=0)} dwords behind the ring start); never lapped, executed once each, in order {why[:3]}")  # fmt: skip
    return ok


def expected(gen, i, base):
    """out[i] of the test kernel of generation `gen` (arch/gfx1201/tests/hotswap/k_hs_gen*.s)."""
    m = 0xFFFFFFFF
    if gen == 0:
        return (i * 3 + base) & m

    def t(j, key=0xA5A5A5, mul=7):
        return ((j ^ key) * mul + base) & m

    if gen == 1:
        return (t(i) + 2 * t(i ^ 63)) & m
    if gen == 3:
        return (t(i, 0x3C3C3C, 5) + 3 * t(i ^ 63, 0x3C3C3C, 5)) & m
    return (i * 0x9E3779B1 + ((i >> 2) ^ 127 ^ 0x5A5A5A5A) + base) & m


def scenario_round_trips(args, name):
    """A swap on an idle queue costs no round trip; one with dispatches queued costs one, and proves them retired.

    Runs behind the end-to-end test, on its context (the golden table is published, the queue is idle).
    """
    sim = BareMetalSim(build(args), args.objdump, quiet=not args.verbose)
    assert sim.lib.bm_test_main() == 0 and not sim.errors, sim.errors[:3]
    lib, why, n, state = sim.lib, [], 1003, {"base": 0x7000}
    u64, u32, i64, vp = ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int64, ctypes.c_void_p
    for fn, argtypes in {"hs_stage": (vp, u32, vp, u64, vp), "hs_commit": (vp, u32, u64), "hs_rollback": (vp, u32),
                         "hs_rollback_all": (vp,), "hs_quiesce": (vp,), "hs_release": (vp, u64), "hs_sync": (vp,),
                         "hs_enqueue": (vp, u32, u64, u32, ctypes.c_int32, u32)}.items():  # fmt: skip
        getattr(lib, fn).argtypes, getattr(lib, fn).restype = argtypes, i64
    ctx = ctypes.addressof(ctypes.c_char.in_dll(lib, "ht_ctx"))
    wptr, fence = u64.in_dll(lib, "amd_m2_wptr"), u64.in_dll(lib, "amd_m2_fence_seq")
    kernarg, out = DATA_OFF, DATA_OFF + PAGE
    d = sim.model.dispatches

    def need(cond, what):
        if not cond:
            why.append(what)

    def image(gen):
        size = (args.build / "hotswap_k" / f"k_hs_gen{gen}.kbn").stat().st_size
        return (ctypes.addressof(ctypes.c_char.in_dll(lib, f"ht_gen{gen}")), size,
                ctypes.addressof(ctypes.c_char.in_dll(lib, f"ht_rc{gen}")))  # fmt: skip

    def stage(gen):
        got = lib.hs_stage(ctx, 0, *image(gen))
        need(got > 0, f"hs_stage of generation {gen} returned {got}")
        return got

    def prepare():
        state["base"] = (state["base"] + 0x01000193) & 0xFFFFFFFF
        sim.vram[kernarg : kernarg + 16] = struct.pack("<QII", VA_BASE + out, state["base"], n)
        sim.vram[out : out + 4 * n] = b"\xee" * (4 * n)

    def enqueue(gen):
        return lib.hs_enqueue(ctx, 0, VA_BASE + kernarg, n, -1, HT_GEN3_LDS if gen == 3 else 0)

    def exact(gen):
        got = struct.unpack(f"<{n}I", sim.vram[out : out + 4 * n])
        return all(got[i] == expected(gen, i, state["base"]) for i in range(n))

    def host_ring(start, end):
        return [struct.unpack_from("<I", sim.vram, RING_OFF + 4 * (pos % RING_DWORDS))[0] for pos in range(start, end)]

    def dispatch(gen, what):
        prepare()
        start = wptr.value
        rc = enqueue(gen)
        group = host_ring(start, wptr.value)
        rc = rc or lib.hs_sync(ctx)
        need(rc == 0 and exact(gen), f"{what}: status {rc}, output of generation {gen} exact: {exact(gen)}")
        return group

    def system_first(group):
        return len(group) >= 8 and not pm4.check_acquire_mem(group[0], group[1:8], pm4.GCR_SYSTEM)

    def quiet(call, what):
        before = (wptr.value, fence.value, sim.delays, len(d))
        rc = call()
        after = (wptr.value, fence.value, sim.delays, len(d))
        need(rc == 0 and after == before, f"{what}: status {rc}, ring/fence/sleeps/dispatches {before} -> {after}")

    dispatch(0, "golden")
    # 1. idle queue
    g1 = stage(1)
    quiet(lambda: lib.hs_commit(ctx, 0, g1), "hs_commit on an idle queue")
    quiet(lambda: lib.hs_rollback(ctx, 0), "hs_rollback on an idle queue")
    quiet(lambda: lib.hs_commit(ctx, 0, g1), "pointer-only hs_commit on an idle queue")
    quiet(lambda: lib.hs_quiesce(ctx), "hs_quiesce on an idle queue")
    fences = fence.value
    group = dispatch(1, "first dispatch after the swap")
    need(system_first(group), f"the dispatch after a swap does not start with the system acquire: "
         f"{[hex(x) for x in group[:8]]}")  # fmt: skip
    need(fence.value == fences + 1 and d[-1]["code_va"] == g1 + 256, "the dispatch after the swap")
    # 2. dispatches queued and not synced: one fence, they run the image published when they were queued
    g3 = stage(3)
    prepare()
    ran, fences = len(d), fence.value
    need(all(enqueue(1) == 0 for _ in range(3)), "hs_enqueue of the three dispatches in flight")
    need(lib.hs_commit(ctx, 0, g3) == 0, "hs_commit with dispatches in flight")
    need(len(d) == ran + 3 and fence.value == fences + 1, f"{len(d) - ran} of 3 ran, {fence.value - fences} fences")
    need(all(x["code_va"] == g1 + 256 for x in d[ran:]) and exact(1), "a dispatch in flight did not run generation 1")
    need(lib.hs_release(ctx, g1) == 0, "the replaced image is not releasable after the commit")
    group = dispatch(3, "first dispatch after the swap in flight")
    need(system_first(group) and d[-1]["code_va"] == g3 + 256, "the dispatch after the swap in flight")
    # 3. the rollback of every slot: one store on an idle queue, one fence with dispatches queued
    quiet(lambda: lib.hs_rollback_all(ctx), "hs_rollback_all on an idle queue")
    dispatch(0, "after hs_rollback_all")
    quiet(lambda: lib.hs_commit(ctx, 0, g3), "pointer-only hs_commit of a resident image")
    prepare()
    ran, fences = len(d), fence.value
    need(all(enqueue(3) == 0 for _ in range(2)), "hs_enqueue of the two dispatches in flight")
    need(lib.hs_rollback_all(ctx) == 0 and fence.value == fences + 1, "hs_rollback_all with dispatches in flight")
    need(len(d) == ran + 2 and all(x["code_va"] == g3 + 256 for x in d[ran:]) and exact(3),
         "a dispatch in flight did not run generation 3")  # fmt: skip
    need(lib.hs_release(ctx, g3) == 0, "the image hs_rollback_all unpublished is not releasable after its proof")
    dispatch(0, "after hs_rollback_all in flight")
    # 4. a queue that stops answering with dispatches in flight: hs_commit fails, nothing is published
    g1 = stage(1)
    prepare()
    need(all(enqueue(0) == 0 for _ in range(2)), "hs_enqueue before the queue stopped")
    sim.dead, ran, delays = True, len(d), sim.delays
    need(lib.hs_commit(ctx, 0, g1) == HS_E_DRAIN, "hs_commit succeeded although its fence did not come back")
    need(2900 <= sim.delays - delays <= 3100 and len(d) == ran, "the commit did not wait for exactly one timeout")
    sim.dead = False
    need(lib.hs_sync(ctx) == 0 and len(d) == ran + 2 and exact(0), "the dispatches in flight after the queue came back")
    dispatch(0, "the published image after the failed commit")
    quiet(lambda: lib.hs_commit(ctx, 0, g1), "hs_commit of the staged image once the queue is idle")
    dispatch(1, "after the commit that succeeded")
    stale = [x for x in d if x["stale"]]
    need(not stale and not sim.errors and not check_stream(sim), f"stale={len(stale)} {sim.errors[:2]}")
    ok = not why
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: commit, rollback, rollback of every slot and quiesce on an idle queue "
          f"wrote no packet and waited for nothing; with dispatches in flight each fenced once and those "
          f"dispatches ran the image published when they were queued; a dead queue failed the commit in flight "
          f"(HS_E_DRAIN after one timeout, nothing published) {why[:3]}")  # fmt: skip
    return ok


def scenario_ring_dead(args, name, *, through_core):
    """A consumer that never reads: the writer refuses, before it reaches a published dword."""
    sim = BareMetalSim(build(args), args.objdump, quiet=not args.verbose)
    assert sim.lib.bm_test_main() == 0 and not sim.errors, sim.errors[:3]
    status = ctypes.c_int64.in_dll(sim.lib, "bm_hs_status")
    flood = (lambda n: sim.lib.bm_hs_flood(n)) if through_core else (lambda n: sim.lib.bm_ring_flood(n, 37))
    start, why, total = sim.published, [], 12000

    def need(cond, what):
        if not cond:
            why.append(what)

    sim.dead = True
    first = flood(total)
    delays = sim.delays
    need(0 < first < total, f"{first} of {total} were accepted")
    need(sim.published - start < RING_DWORDS and sim.max_behind <= RING_DWORDS - 1, "the ring was lapped")
    need(sim.max_behind >= 0.9 * RING_DWORDS, f"the ring was only {sim.max_behind}/{RING_DWORDS} dwords full")
    waited = sim.dead_polls
    need(15000 <= waited <= 15200, f"the writer waited {waited} ms for the GPU, not its 15 s")
    # full and stalled: every further append is refused at once, and nothing that was published changes
    need(all(flood(1) == 0 for _ in range(50)), "an append was accepted into a full ring")
    need(sim.delays == delays, f"a full, stalled ring was waited for again ({sim.delays - delays} sleeps)")
    if through_core:
        need(status.value == HS_E_NOROOM, f"hs_enqueue returned {status.value}, not HS_E_NOROOM")
        need(sim.lib.bm_hs_sync() != 0, "hs_sync succeeded on a dead queue")
    else:
        need(sim.lib.bm_ring_sync() == 0, "the fence wait succeeded on a dead queue")
    need(sim.lib.bm_ring_reset() == -1, "the lost batch was ended while packets of it were unread")
    need(sim.delays == delays, f"a fence that could not be queued was waited for ({sim.delays - delays} sleeps)")
    sim.note_queued()
    need(sim.check_published() and not sim.errors, f"published packets: {sim.errors[:2]}")
    executed = len(sim.model.dispatches)
    # the consumer comes back: everything that was queued runs, exactly once. The batch lost packets: nothing
    # is queued behind them and its sync fails, with the ring drained, until the owner ends the batch (the
    # backend of the core does that when hs_sync has the failure to report); then the ring is usable again
    sim.dead = False
    sim.run_gpu()
    if through_core:
        need(flood(1) == 0 and status.value == HS_E_NOROOM, "hs_enqueue was accepted into the lost batch")
        need(sim.lib.bm_hs_sync() == HS_E_DRAIN, "hs_sync succeeded for a batch that lost dispatches")
        need(sim.lib.bm_hs_sync() == 0, "hs_sync after the consumer came back")
        need(len(sim.model.dispatches) - executed == first, "the queued dispatches did not all run")
        need(flood(300) == 300 and sim.lib.bm_hs_sync() == 0, "the ring is not usable again")
        need(len(sim.model.dispatches) - executed == first + 300, "dispatches after the recovery")
        need(all(not x["stale"] for x in sim.model.dispatches), "stale dispatch")
    else:
        need(flood(1) == 0 and sim.lib.bm_ring_sync() == 0, "the batch that lost packets came back to life")
        need(sim.lib.bm_ring_reset() == 0 and sim.lib.bm_ring_sync() == 1, "the fence after the consumer came back")
        need(flood(total - first) == total - first and sim.lib.bm_ring_sync() == 1, "the ring is not usable again")
        need(sim.flood_values() == list(range(total)), "packets lost, repeated or reordered")
    need(not sim.errors and not sim.queued, f"model errors {sim.errors[:2]}")
    ok = not why
    what = "hs_enqueue (HS_E_NOROOM)" if through_core else "amd_m2_ring_append"
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {what} refused after {first} with the ring {sim.max_behind}/"
          f"{RING_DWORDS} dwords full and one bounded wait of {waited} ms; 50 more refused without "
          f"waiting; nothing published was touched; all of it ran after the consumer came back, and the batch "
          f"stayed failed until its owner ended it {why[:3]}")  # fmt: skip
    return ok


def engine_sim(args, q4_source="amd_qwen4.inc"):
    """The machine after the M2 bring-up and the hot-swap test, with an arena for the engine under test."""
    sim = BareMetalSim(build(args, q4_source), args.objdump, quiet=not args.verbose)
    sim.mem.windows += ((ENGINE_OFF, ENGINE_BYTES),)
    assert sim.lib.bm_test_main() == 0 and not sim.errors, sim.errors[:3]
    return sim


def engine_fill(sim, room):
    """Hold the consumer and put 64-dword packets into the ring until about `room` dwords are left."""
    size = ctypes.c_uint32.in_dll(sim.lib, "bm_flood_data")
    sim.dead, size.value = True, 60
    # (the writer's floor moves up to the fence that just arrived: 10 dwords and its padding are in use)
    fill = (RING_DWORDS - 1 - 32 - 74 - room) // 64
    return fill if sim.lib.bm_ring_flood(fill, 0) == fill else -1


def scenario_q4_lost_dispatch(args, name, *, source):
    """The dispatch queue of a bare-metal Qwen4 engine while the consumer is held and comes back late.

    q4_ka_alloc, q4_dispatch_b and q4_flush_ring are the routines of the engine source (engine_paths.inc). A
    dispatch the ring refuses ends the batch: the engine goes to q4_fatal with the queue state of the last
    dispatch that is in the ring (q4_queued_disps; q4_last_kid and q4_last_block_x, the kernel and workgroup
    size the queue is programmed with), and from then on nothing is queued and no fence is waited for, also
    once the consumer has caught up: the batch cannot be flushed into a success.
    """
    sim = engine_sim(args, source)
    lib, why = sim.lib, []

    def need(cond, what):
        if not cond:
            why.append(what)

    def var(symbol, ctype=ctypes.c_uint32):
        return ctype.in_dll(lib, symbol)

    queued, kid, block, done = (var(v) for v in ("q4_queued_disps", "q4_last_kid", "q4_last_block_x", "bm_q4_done"))
    wptr = var("amd_m2_wptr", ctypes.c_uint64)
    # the engine's arena: two kernels (the golden test kernel at two addresses), the kernarg ring, the outputs
    code = (args.build / "hotswap_k" / "k_hs_gen0.kbn").read_bytes()[256:]
    meta, outputs = (ctypes.c_uint32 * 8).in_dll(lib, "q4_k_meta"), 512
    for k in (0, 1):
        at = ENGINE_OFF + k * ENGINE_KERNEL_STRIDE
        sim.vram[at : at + len(code)] = code
        meta[4 * k : 4 * k + 3] = [k * ENGINE_KERNEL_STRIDE, 0xE00F0000, 0x84]
    sim.vram[ENGINE_OFF + ENGINE_OUT : ENGINE_OFF + ENGINE_OUT + 4 * outputs] = b"\xee" * (4 * outputs)
    var("bm_q4_out_va", ctypes.c_uint64).value = VA_BASE + ENGINE_OFF + ENGINE_OUT
    before = len(sim.model.dispatches)

    def out(first, n):
        at = ENGINE_OFF + ENGINE_OUT + 4 * first
        return list(struct.unpack(f"<{n}I", sim.vram[at : at + 4 * n]))

    def ran():
        """(kernel, threads per workgroup) of the engine's dispatches the GPU executed, in order."""
        engine = sim.model.dispatches[before:]
        return [((x["code_va"] - VA_BASE - ENGINE_OFF) // ENGINE_KERNEL_STRIDE, x["threads"]) for x in engine]

    def shape(n):
        return [(j & 1, 32 << (j & 1)) for j in range(n)]

    def state():
        return queued.value, kid.value, block.value

    def lost(status):
        """Whether `status` is the engine's q4_fatal code for a packet the ring refused."""
        return status == (Q4_E_RING if source == "amd_qwen4.inc" else Q4_E_RING << 16 | queued.value)

    def report(n=0, waited=0):
        ok = not why
        print(f"  {'ok  ' if ok else 'FAIL'} {name}: {source}: q4_dispatch_b ended the batch in q4_fatal "
              f"(0x{Q4_E_RING:x}) at the dispatch the ring refused, after {n} that were queued and one bounded wait "
              f"of {waited} ms, with q4_queued_disps / q4_last_kid / q4_last_block_x of the last one queued; "
              f"q4_flush_ring failed at once, also with the consumer back; complete after the owner's reset "
              f"{why[:3]} {sim.errors[:2]}")  # fmt: skip
        return ok

    # 1. a batch with the consumer at work. The engine polls for its fence without sleeping, so the consumer
    #    reads at every kick
    sim.eager = True
    need(lib.bm_q4_start(ENGINE_OFF) == 0, "q4_init_sh_state")
    need(lib.bm_q4_batch(40, 0) == 0 and done.value == 40 and state() == (40, 1, 64), f"a batch that fits: {state()}")
    need(lib.bm_q4_flush() == 0 and queued.value == 0, "q4_flush_ring of a batch that fits")
    need(out(0, 40) == list(range(40)) and ran() == shape(40), "outputs and workgroup sizes of the first batch")
    # 2. the consumer stops reading, and other packets fill the ring until 3000 dwords are left
    need(engine_fill(sim, 3000) > 0, "the flood was refused")
    if why:
        return report()
    # 3. the engine's next batch: 400 dispatches, of which about a hundred fit. The first that does not is
    #    refused after the ring writer's bounded wait, and that is the end of the batch
    polls, delays = sim.dead_polls, sim.delays
    status = lib.bm_q4_batch(400, 40)
    n, waited = done.value, sim.dead_polls - polls
    last = 40 + n - 1  # the last dispatch that is in the ring
    need(lost(status) and 0 < n < 400, f"q4_dispatch_b: status 0x{status:x} after {n} of 400 dispatches")
    need(waited == 15000, f"the ring writer waited {waited} ms")
    need(state() == (n, last & 1, 32 << (last & 1)),
         f"queue state {state()} after the refused dispatch, {(n, last & 1, 32 << (last & 1))} is in the ring")  # fmt: skip
    if why:
        return report(n, waited)
    # 4. whatever the engine did next (it has halted): refused at once, nothing queued, no fence waited for
    at_refusal = wptr.value
    need(lost(lib.bm_q4_batch(3, 40 + n)) and done.value == 0, "a dispatch behind the refused one")
    need(lost(lib.bm_q4_flush()), "q4_flush_ring of a batch that lost a dispatch")
    need(wptr.value == at_refusal and sim.delays == delays + waited and state() == (n, last & 1, 32 << (last & 1)),
         f"something was queued or waited for: {state()}")  # fmt: skip
    need(lib.bm_ring_reset() == -1, "the lost batch was ended while packets of it were unread")
    # 5. late: the consumer comes back and reads all that was published. What was queued runs, each dispatch
    #    with its kernel and workgroup size; the refused one does not, and the batch stays lost
    sim.dead = False
    sim.run_gpu()
    need(ran() == shape(40 + n) and out(0, 40 + n) == list(range(40 + n)), "the dispatches that were queued")
    need(set(out(40 + n, 400 - n)) == {0xEEEEEEEE}, "a refused dispatch ran")
    need(lost(lib.bm_q4_flush()) and lost(lib.bm_q4_batch(1, 40 + n)), "the lost batch came back")
    need(wptr.value == at_refusal and sim.delays == delays + waited, "something was queued or waited for")
    # 6. the owner of the queue ends the lost batch. The refused dispatch left the queue state alone, so the
    #    same dispatch, queued now, programs its kernel and its workgroup size and runs with them
    need(lib.bm_ring_reset() == 0, "amd_m2_batch_reset on a drained ring")
    need(lib.bm_q4_batch(30, 40 + n) == 0 and lib.bm_q4_flush() == 0, "the batch after amd_m2_batch_reset")
    need(ran() == shape(70 + n) and out(0, 70 + n) == list(range(70 + n)), "its outputs and workgroup sizes")
    need(not sim.errors and not sim.queued and sim.max_behind <= RING_DWORDS - 1, f"model errors {sim.errors[:2]}")
    return report(n, waited)


def scenario_m3_lost_stream(args, name):
    """amd_m3_forward (amd_m3.inc, engine_paths.inc) while the consumer is held and comes back late.

    A forward appends the engine's pre-baked PM4 stream and a fence, waits for the fence and reads the next
    token from the state page. Here the stream is one WRITE_DATA that stores the token there (as the last
    kernel of the real stream does) and a NOP that gives it a real stream's length. A stream the ring
    refuses must fail the forward: no fence is queued for it, so none can arrive and pass off what the state
    page holds as the token; and the engine gets no token afterwards either, consumer back or not.
    """
    sim = engine_sim(args)
    lib, why = sim.lib, []

    def need(cond, what):
        if not cond:
            why.append(what)

    def var(symbol, ctype=ctypes.c_uint32):
        return ctype.in_dll(lib, symbol)

    wptr, fence_seq = var("amd_m2_wptr", ctypes.c_uint64), var("amd_m2_fence_seq", ctypes.c_uint64)
    stream, token_va = 6000, VA_BASE + M3_STATE_OFF + 8
    buf = (ctypes.c_uint32 * stream).in_dll(lib, "amd_m3_pm4_buf")
    buf[0:5] = [0xC0033700, (5 << 8) | (1 << 20), token_va & 0xFFFFFFFF, token_va >> 32, 0]
    buf[5] = 0xC0001000 | ((stream - 5 - 2) << 16)
    var("amd_m3_pm4_dec_dw").value = var("amd_m3_pm4_pref_dw").value = stream
    var("m3_vocab_size").value, var("m3_max_seq").value = 50000, 4096
    var("amd_m3_state_cpu", ctypes.c_uint64).value = var("gpu_bar0", ctypes.c_uint64).value + M3_STATE_OFF

    def forward(token, position):
        """amd_m3_forward with a stream that computes `token`."""
        buf[4] = token
        return lib.bm_m3_forward(7, position, 1)

    def state_page():
        return struct.unpack_from("<III", sim.vram, M3_STATE_OFF)

    # 1. two tokens with the consumer at work
    need(forward(1001, 0) == 1001 and forward(1002, 1) == 1002, "amd_m3_forward with the consumer at work")
    # 2. the consumer stops reading, and other packets fill the ring until half a stream is left
    fill = engine_fill(sim, stream // 2)
    need(fill > 0, "the flood was refused")
    # 3. the next token. Its stream is refused after the ring writer's bounded wait. The consumer comes back
    #    200 sleeps after that: late for the stream, in time for a fence queued behind the hole
    delays, seq, sim.revive_at = sim.delays, fence_seq.value, sim.delays + 15000 + 200
    got = forward(1003, 2)
    waited = sim.delays - delays
    need(got == -1, f"amd_m3_forward returned {got} for a token whose stream was never queued")
    need(waited == 15000 and fence_seq.value == seq + 1, f"it waited {waited} ms and numbered a fence of its own")
    # 4. the consumer is back and reads all that was published. The engine gets no token from this queue:
    #    nothing is appended, nothing waited for, and the state page still holds what the CPU put there
    sim.dead, sim.revive_at = False, None
    sim.run_gpu()
    at = wptr.value
    got = forward(1004, 3)
    need(got == -1 and wptr.value == at and sim.delays == delays + waited, f"amd_m3_forward returned {got} afterwards")
    need(state_page() == (7, 3, 0), f"state page {state_page()}")
    # 5. tokens again once the owner of the queue has ended the lost batch
    need(lib.bm_ring_reset() == 0 and forward(1005, 4) == 1005, "amd_m3_forward after amd_m2_batch_reset")
    need(sim.flood_values(60) == list(range(fill)), "packets lost, repeated or reordered")
    need(not sim.errors and not sim.queued and sim.max_behind <= RING_DWORDS - 1, f"model errors {sim.errors[:2]}")
    ok = not why
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: amd_m3.inc: amd_m3_forward failed for the token whose {stream}-dword "
          f"stream the ring refused (one bounded wait of {waited} ms, no fence queued behind the hole), and again "
          f"with the consumer back; tokens came again after the owner's reset {why[:3]} {sim.errors[:2]}")  # fmt: skip
    return ok


def q4_engine(source):
    return lambda a, n: scenario_q4_lost_dispatch(a, n, source=source)


SCENARIOS = {
    "bare-metal/e2e": lambda a, n: scenario(a, n),
    "tlb/ack-late": lambda a, n: scenario(a, n, ack_after=40),
    "tlb/ack-withheld": lambda a, n: scenario_tlb_withheld(a, n, ack_from=1),
    "tlb/ack-withheld-at-seal": lambda a, n: scenario_tlb_withheld(a, n, ack_from=3),
    "ring/multi-wrap": scenario_ring,
    "ring/padding": scenario_ring_padding,
    "ring/dead-consumer": lambda a, n: scenario_ring_dead(a, n, through_core=False),
    "ring/dead-consumer-hs-enqueue": lambda a, n: scenario_ring_dead(a, n, through_core=True),
    "swap/round-trips": scenario_round_trips,
    # the existing engines: their own queue routines, assembled from the engine sources
    "engine/qwen4-lost-dispatch": q4_engine("amd_qwen4.inc"),
    "engine/qwen4-dflash2-lost-dispatch": q4_engine("amd_qwen4_dflash2.inc"),
    "engine/qwen4-exl3-int8-lost-dispatch": q4_engine("amd_qwen4_exl3_int8.inc"),
    "engine/qwen4-exl3-int8-b16-lost-dispatch": q4_engine("amd_qwen4_exl3_int8_b16.inc"),
    "engine/m3-lost-stream": scenario_m3_lost_stream,
    "control/no-icache-invalidate": lambda a, n: scenario(a, n, expect_fail=True, honour_gli_inv=False),
    "control/no-l1-invalidate": lambda a, n: scenario(a, n, expect_fail=True, honour_gl1_inv=False),
    "control/no-l2-invalidate": lambda a, n: scenario(a, n, expect_fail=True, honour_gl2_inv=False),
    "control/no-hdp-flush": lambda a, n: scenario(a, n, expect_fail=True, honour_hdp=False),
    "control/dead-queue": lambda a, n: scenario(a, n, expect_fail=True, dead_after=6),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nasm", default="nasm")
    ap.add_argument("--objdump", default="/opt/rocm/llvm/bin/llvm-objdump")
    ap.add_argument("--build", type=Path, default=ROOT / "baremetal" / "build")
    ap.add_argument("--scenario")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    args.build = args.build.resolve()
    if args.scenario:
        return 0 if SCENARIOS[args.scenario](args, args.scenario) else 1
    print(f"bare-metal hot-swap path against the device model ({len(SCENARIOS)} scenarios):")
    failed = 0
    for name in SCENARIOS:  # one process each: the code under test keeps its state in static memory
        cmd = [sys.executable, "-B", __file__, "--nasm", args.nasm, "--objdump", args.objdump, "--build",
               str(args.build), "--scenario", name] + (["--verbose"] if args.verbose else [])  # fmt: skip
        failed += subprocess.run(cmd, check=False).returncode != 0
    print(f"bare-metal hot-swap device-model test {'PASS' if not failed else 'FAIL'} "
          f"({len(SCENARIOS) - failed}/{len(SCENARIOS)} scenarios)")  # fmt: skip
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
