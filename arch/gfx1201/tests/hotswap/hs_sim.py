# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""hs_sim.py - run the gfx1201 hot-swap host code without a GPU, against a device model.

The shared object under test is the real pure-NASM host (kfd.asm, kfd_hotswap.asm,
hotswap_core.asm, kfd_hotswap_test.asm) assembled with -DKFD_SIM, which only replaces every
`syscall` by a call into this script and checks the stack alignment at the runtime's entry points.
The script plays /dev/kfd, the DRM render node, sysfs and the GPU: buffer objects are real shared
memory mapped at the addresses the driver asks for, and the PM4 the driver queues is executed by
hotswap/tests/gfx12_model.py (instruction cache, L1 and L2 that stay stale until each is
invalidated, HDP shadow for BAR-mapped VRAM, RSRC1/2 allocation checks, page permissions).

Scenarios (each in its own process; all must end as stated):
  e2e/*            the whole end-to-end test of hs_e2e.inc on a large-BAR and a small-BAR node, with
                   the queue executed at every doorbell and only when the host waits, on an old kernel
                   (no GEM_VA syncobj, no HDP page), where read-only code mappings are refused, and
                   with the `rw` and `ro` options of the test
  rewrite          runtime regression: a kernel rewritten in place at the same address with other
                   RSRC1/2/3 runs with its own resources after kfd_sync (the stale SH-register cache)
  packets/*        every field of every ACQUIRE_MEM and RELEASE_MEM the runtime queues, against the
                   Linux gfx12 definitions (hotswap/tests/gfx12_pm4.py)
  ring/*           the PM4 producer against a consumer that is held behind: it never overwrites a
                   published dword, over many laps of the ring; a consumer that never comes back
                   makes the producer stop with an error instead, and the batch that lost a dispatch
                   that way stays failed until its owner ends it (also through hs_enqueue / hs_sync)
  engine/*         the batch pattern of the existing engines (kfd_enqueue for every dispatch, no status
                   looked at, one kfd_sync whose status decides) while the consumer stalls and comes
                   back late: the kfd_sync fails, the step never looks complete
  swap/*           what a swap costs and what it still proves: on a queue that a fence already proved
                   idle, hs_commit, hs_rollback, hs_rollback_all and hs_quiesce write no packet and wait
                   for nothing, and the next dispatch is preceded by the system-scope acquire; with
                   dispatches queued they fence once, those dispatches run the image that was published
                   when they were queued, and a queue that stopped answering fails the swap with
                   nothing published
  runtime/*        kfd_drain and kfd_cache_flush_next of the runtime by themselves: code rewritten
                   while a batch is open runs fresh behind the ordered acquire; the dispatch profiler
                   (PLASM_KPROF_OUT) over many laps of the ring: its timestamp packets are counted
                   like every other dword, and its file holds one record per dispatch
  concurrent/*     a dispatch thread and a control thread in the core at the same time
  abi/*            the stack-alignment check at the runtime's entry points reports a misaligned call
  control/*        negative controls: with the instruction-cache, L1 or L2 invalidate or the HDP flush
                   made ineffective in the model, the end-to-end test must FAIL; without
                   kfd_cache_flush_next the rewritten code of runtime/* runs stale; setup failures are
                   reported and not skipped; a dead queue ends the run at its first timeout

Usage: hs_sim.py --lib build/sim/libkfd_hotswap_sim.so --ring-lib build/sim/libkfd_hotswap_ring16k.so
                 [--objdump llvm-objdump] [--scenario NAME] [--loops N]
"""

import argparse
import ctypes
import mmap
import os
import random
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "hotswap" / "tests"))
sys.path.insert(0, str(ROOT / "toolchain" / "verify"))
import amdgpu
import gfx12_model as gm
import gfx12_pm4 as pm4

U64 = 0xFFFFFFFFFFFFFFFF
PAGE = 4096
SYS_READ, SYS_WRITE, SYS_CLOSE, SYS_MMAP, SYS_IOCTL, SYS_EXIT, SYS_CLOCK_GETTIME, SYS_OPENAT = (
    0,
    1,
    3,
    9,
    16,
    60,
    228,
    257,
)
EV_DOORBELL, EV_HDP, EV_MISALIGNED = 0x51D00001, 0x51D00002, 0x51D00100
ENTRIES = ("?", "kfd_init", "kfd_alloc", "kfd_dispatch", "kfd_enqueue", "kfd_kick", "kfd_sync",
           "kfd_pgm_cache_reset", "kfd_cache_flush", "kfd_hdp_flush", "kfd_fini", "kfd_batch_reset", "kfd_drain",
           "kfd_cache_flush_next", "kfd_enqueue_pgm")  # fmt: skip
ENOENT, EINVAL, ENOMEM, EFAULT = 2, 22, 12, 14
O_ACCMODE, O_WRONLY, O_CREAT, O_TRUNC = 3, 1, 0x40, 0x200

IOC_ACQUIRE_VM, IOC_ALLOC, IOC_MAP, IOC_CREATE_QUEUE, IOC_DESTROY_QUEUE = (
    0x40084B15, 0xC0284B16, 0xC0184B18, 0xC0604B02, 0xC0084B03)  # fmt: skip
DRM_SYNCOBJ_CREATE, DRM_SYNCOBJ_DESTROY, DRM_SYNCOBJ_WAIT = 0xC00864BF, 0xC00864C0, 0xC02864C3
DRM_GEM_CREATE, DRM_GEM_VA, DRM_GEM_CLOSE = 0xC0206440, 0x40406448, 0x40086409

MEM_VRAM, MEM_GTT, MEM_MMIO_REMAP = 0x1, 0x2, 0x10
MEM_PUBLIC, MEM_EXECUTABLE, MEM_WRITABLE = 0x20000000, 0x40000000, 0x80000000
ALLOC_GTT_COHERENT, ALLOC_GTT_EXEC = 0xA6000002, 0xE6000002
MAP_SHARED, MAP_FIXED, MAP_FIXED_NOREPLACE = 0x01, 0x10, 0x100000
FD_KFD, FD_DRM, FD_FILE0 = 40, 41, 50
BACKING_BYTES = 512 << 20
NODE, GPU_ID, RENDER_MINOR = 1, 45678, 128
VA_SIG = 0x0000001000300000  # kfd.asm: the fence value page
VA_VM_FENCE = 0x0000001000000000  # kfd.asm: the scratch page of kfd_fence_render_vm (KFD_VM_FENCE_VA)
HS_E_DRAIN, HS_E_NOROOM, HS_E_LDS = -23, -30, -16
KHO_GTT, HT_MODE_RW, HT_MODE_RO = 0, 1, 2
# (RSRC1, RSRC2, RSRC3, threads per workgroup) each test generation must be launched with
RESOURCES = {
    0: (0xE00F0000, 0x84, 0x10, 256),
    1: (0xE00F0005, 0x8084, 0x20, 64),
    2: (0xE00F0002, 0x40084, 0x30, 128),
    3: (0xE00F0001, 0x80084, 0x40, 64),  # 8192 bytes of LDS: asked for by the launch, not in its descriptor
}


class KfdSim:
    def __init__(self, lib_path, objdump, *, large_bar=True, syncobj=True, hdp_page=True, ro_code=True, eager=True,
                 honour_gli_inv=True, honour_gl1_inv=True, honour_gl2_inv=True, honour_hdp=True, quiet=False,
                 no_code_in=0, dead_after=None, environ=b""):  # fmt: skip
        self.large_bar, self.syncobj, self.hdp_page, self.ro_code = large_bar, syncobj, hdp_page, ro_code
        self.eager, self.honour_hdp, self.quiet = eager, honour_hdp, quiet
        self.no_code_in = no_code_in  # MEM_GTT or MEM_VRAM: executable buffers of that kind cannot be allocated
        self.dead_after = dead_after  # the queue stops answering after this many dispatches
        self.dead_polls, self.clock_skew = 0, 0
        self.environ = environ  # /proc/self/environ of the host
        self.written = {}  # path -> bytearray of every file the host created
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.libc.mmap.restype = ctypes.c_void_p
        self.libc.mmap.argtypes = (
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_long,
        )
        self.memfd = os.memfd_create("kfd-sim")
        os.ftruncate(self.memfd, BACKING_BYTES)
        self.backing = mmap.mmap(self.memfd, BACKING_BYTES)
        self.next_off = 0
        self.mem = gm.Memory()
        self.model = gm.Gfx12Model(self.mem, objdump, amdgpu.wrap_amdgpu_elf, honour_gli_inv=honour_gli_inv,
                                   honour_gl1_inv=honour_gl1_inv, honour_gl2_inv=honour_gl2_inv)  # fmt: skip
        self.bos, self.files, self.next_handle, self.next_fd = {}, {}, 1, FD_FILE0
        self.queue = None
        self.pending = []  # ring snapshots queued by a doorbell, not executed yet (lazy mode)
        self.executed = 0  # ring dwords executed so far
        self.max_behind = 0  # most dwords the consumer was ever behind the published write pointer
        self.hdp_addr = 0
        self.vm = {"syncobj": 0, "gem": 0, "signalled": False, "mapped": False, "fenced": False}
        self.output, self.errors, self.events, self.misaligned = b"", [], [], []
        self.lib = ctypes.CDLL(str(lib_path))
        self.hook = ctypes.CFUNCTYPE(ctypes.c_long, *([ctypes.c_long] * 7))(self.syscall)
        ctypes.c_void_p.in_dll(self.lib, "kfd_sim_hook").value = ctypes.cast(self.hook, ctypes.c_void_p).value

    # --- the pretend kernel ---------------------------------------------------------------------------------
    def syscall(self, nr, a1, a2, a3, a4, a5, a6):
        try:
            return self.dispatch_syscall(nr & U64, a1 & U64, a2 & U64, a3 & U64, a4 & U64, a5 & U64, a6 & U64)
        except Exception as exc:  # noqa: BLE001 - a Python exception must not unwind through assembly frames
            self.errors.append(f"{type(exc).__name__}: {exc}")
            return -EFAULT

    def dispatch_syscall(self, nr, a1, a2, a3, a4, a5, a6):
        if nr == EV_DOORBELL:
            return self.on_doorbell()
        if nr == EV_HDP:
            if ctypes.c_uint32.from_address(self.hdp_addr).value != 1:
                raise gm.ModelError("HDP flush event without a write to HDP_MEM_FLUSH_CNTL")
            ctypes.c_uint32.from_address(self.hdp_addr).value = 0
            self.events.append("hdp")
            if self.honour_hdp:
                self.mem.hdp_flush()
            return 0
        if EV_MISALIGNED <= nr < EV_MISALIGNED + len(ENTRIES):
            self.misaligned.append(ENTRIES[nr - EV_MISALIGNED])
            self.errors.append(f"{ENTRIES[nr - EV_MISALIGNED]} was entered with a misaligned stack (SysV x86-64)")
            return 0
        if nr == SYS_WRITE and "out" in self.files.get(a1, ()):
            self.files[a1]["out"] += ctypes.string_at(a2, a3)
            return a3
        if nr == SYS_WRITE:
            data = ctypes.string_at(a2, a3)
            self.output += data
            if not self.quiet:
                os.write(1, data)
            return a3
        if nr == SYS_OPENAT:
            return self.sys_open(ctypes.string_at(a2).decode(), a3)
        if nr == SYS_READ:
            f = self.files.get(a1)
            if f is None:
                return -EINVAL
            chunk = f["data"][f["pos"] : f["pos"] + a3]
            ctypes.memmove(a2, chunk, len(chunk))
            f["pos"] += len(chunk)
            return len(chunk)
        if nr == SYS_CLOSE:
            self.files.pop(a1, None)
            return 0
        if nr == SYS_CLOCK_GETTIME:
            self.run_pending()  # the host is about to wait: let the GPU catch up
            if self.is_dead():  # the host is waiting for a fence that will not come: let its timeout expire
                self.dead_polls += 1
                self.clock_skew += 16 * 10**9
            now = time.clock_gettime_ns(time.CLOCK_MONOTONIC) + self.clock_skew
            ctypes.memmove(a2, struct.pack("<qq", now // 10**9, now % 10**9), 16)
            return 0
        if nr == SYS_MMAP:
            return self.sys_mmap(a1, a2, a5, a6)
        if nr == SYS_IOCTL:
            return self.kfd_ioctl(a2, a3) if a1 == FD_KFD else self.drm_ioctl(a2, a3) if a1 == FD_DRM else -EINVAL
        if nr == SYS_EXIT:
            raise gm.ModelError(f"the host called exit({a1})")
        raise gm.ModelError(f"system call {nr} is not modelled")

    def sys_open(self, path, flags=0):
        nodes = "/sys/class/kfd/kfd/topology/nodes/"
        if flags & O_ACCMODE == O_WRONLY:  # a file the host creates (the profile): kept in memory
            if flags != O_WRONLY | O_CREAT | O_TRUNC:
                return -EINVAL
            self.next_fd += 1
            self.files[self.next_fd] = {"out": self.written.setdefault(path, bytearray())}
            return self.next_fd
        table = {
            "/proc/self/environ": self.environ,
            f"{nodes}0/gpu_id": b"0\n",
            f"{nodes}{NODE}/gpu_id": f"{GPU_ID}\n".encode(),
            f"{nodes}{NODE}/properties": (
                f"cpu_cores_count 0\nsimd_count 128\nmem_banks_count 1\ngfx_target_version 120001\n"
                f"vendor_id 4098\ndevice_id 30032\ndrm_render_minor {RENDER_MINOR}\nnum_xcc 1\n").encode(),
            f"{nodes}{NODE}/mem_banks/0/properties": (
                f"heap_type {1 if self.large_bar else 2}\nsize_in_bytes 34208743424\nflags 0\nwidth 0\n").encode(),
        }  # fmt: skip
        if path == "/dev/kfd":
            return FD_KFD
        if path == f"/dev/dri/renderD{RENDER_MINOR}":
            return FD_DRM
        if path not in table:
            return -ENOENT
        self.next_fd += 1
        self.files[self.next_fd] = {"data": table[path], "pos": 0}
        return self.next_fd

    def sys_mmap(self, addr, length, fd, offset):
        prot = mmap.PROT_READ | mmap.PROT_WRITE
        if fd == FD_DRM:  # CPU mapping of a buffer object at its GPU address
            bo = self.bos.get(offset >> 12 & 0xFFFFFF)
            if bo is None or addr != bo["va"] or length != bo["size"]:
                return -EINVAL
            got = self.libc.mmap(
                addr, length, prot, MAP_SHARED | MAP_FIXED | MAP_FIXED_NOREPLACE, self.memfd, bo["off"]
            )
            if got != addr:
                raise gm.ModelError(f"cannot map a buffer at 0x{addr:x} in this process (errno {ctypes.get_errno()})")
            return addr
        if fd == FD_KFD:  # doorbell or HDP register page: plain memory the host can store to
            got = self.libc.mmap(None, length, prot, 0x22, -1, 0)  # MAP_PRIVATE | MAP_ANONYMOUS
            if offset >> 40 == 2:
                self.hdp_addr = got
            return got
        return -EINVAL

    def kfd_ioctl(self, cmd, arg):
        if cmd == IOC_ACQUIRE_VM:
            drm_fd, gpu = struct.unpack("<II", ctypes.string_at(arg, 8))
            if drm_fd != FD_DRM or gpu != GPU_ID:
                return -EINVAL
            if self.syncobj and not self.vm["fenced"]:
                raise gm.ModelError("ACQUIRE_VM before the page-table updates of the render VM were waited for")
            self.events.append("acquire_vm")
            return 0
        if cmd == IOC_ALLOC:
            va, size, _h, _o, gpu, flags = struct.unpack("<QQQQII", ctypes.string_at(arg, 40))
            if gpu != GPU_ID or size == 0 or size % PAGE or va % PAGE:
                return -EINVAL
            if flags & MEM_MMIO_REMAP:
                if not self.hdp_page or size != PAGE:
                    return -ENOMEM
                ctypes.memmove(arg + 16, struct.pack("<QQ", 0xFFFF, 2 << 40), 16)
                return 0
            if flags & MEM_VRAM and flags & MEM_PUBLIC and not self.large_bar:
                return -EINVAL  # small BAR: no CPU-visible VRAM
            if flags & MEM_EXECUTABLE and not flags & MEM_WRITABLE and not self.ro_code:
                return -EINVAL  # this pretend kernel refuses read-only executable mappings
            if flags & MEM_EXECUTABLE and flags & self.no_code_in and self.queue is not None:
                return -ENOMEM  # planted: no memory of that kind for code (after kfd_init)
            handle = self.next_handle
            self.next_handle += 1
            self.bos[handle] = {"va": va, "size": size, "flags": flags, "off": self.next_off, "mapped": False}
            self.next_off += size
            if self.next_off > BACKING_BYTES:
                return -ENOMEM
            ctypes.memmove(arg + 16, struct.pack("<QQ", handle, (3 << 40) | (handle << 12)), 16)
            return 0
        if cmd == IOC_MAP:
            handle, _ids, _n, _ok = struct.unpack("<QQII", ctypes.string_at(arg, 24))
            bo = self.bos.get(handle)
            if bo is None or bo["mapped"]:
                return -EINVAL
            bo["mapped"] = True
            fl = bo["flags"]
            self.mem.add(gm.Region(
                bo["va"], bo["size"], self.backing, bo["off"], writable=bool(fl & MEM_WRITABLE),
                executable=bool(fl & MEM_EXECUTABLE), hdp=bool(fl & MEM_VRAM and fl & MEM_PUBLIC),
                name=f"bo{handle}@0x{bo['va']:x}"))  # fmt: skip
            ctypes.memmove(arg + 20, struct.pack("<I", 1), 4)
            return 0
        if cmd == IOC_CREATE_QUEUE:
            ring, wptr, rptr, _db, ring_size, gpu, qtype = struct.unpack("<QQQQIII", ctypes.string_at(arg, 44))
            if gpu != GPU_ID or qtype != 0 or ring_size & (ring_size - 1):
                return -EINVAL
            self.mem.lookup(ring, ring_size, "r")
            self.queue = {"ring": ring, "dwords": ring_size // 4, "wptr": wptr, "rptr": rptr}
            ctypes.memmove(arg + 24, struct.pack("<Q", (1 << 40) | 0x118), 8)
            ctypes.memmove(arg + 52, struct.pack("<I", 3), 4)
            return 0
        if cmd == IOC_DESTROY_QUEUE:
            self.queue = None
            return 0
        return -EINVAL

    def drm_ioctl(self, cmd, arg):
        vm = self.vm
        if cmd == DRM_SYNCOBJ_CREATE:
            vm["syncobj"] = 7
            ctypes.memmove(arg, struct.pack("<I", 7), 4)
            return 0
        if cmd == DRM_GEM_CREATE:
            size, align, domains = struct.unpack("<QQQ", ctypes.string_at(arg, 24))
            if (size, align, domains) != (PAGE, PAGE, 2):
                return -EINVAL
            vm["gem"] = 9
            ctypes.memmove(arg, struct.pack("<II", 9, 0), 8)
            return 0
        if cmd == DRM_GEM_VA:
            handle, _pad, op, flags, va, off, size, point, sync_out, n_in, in_ptr = struct.unpack(
                "<IIIIQQQQIIQ", ctypes.string_at(arg, 64))  # fmt: skip
            if handle != vm["gem"] or va != VA_VM_FENCE or size != PAGE or off or point or n_in or in_ptr:
                return -EINVAL
            if op == 1 and not vm["mapped"] and flags == 2:
                vm["mapped"] = True
            elif op == 2 and vm["mapped"]:
                vm["mapped"] = False
                vm["unmapped_once"] = True
            else:
                return -EINVAL
            if self.syncobj and sync_out == vm["syncobj"]:
                vm["signalled"] = True
            return 0
        if cmd == DRM_SYNCOBJ_WAIT:
            ptr, timeout, count, flags = struct.unpack("<QqII", ctypes.string_at(arg, 24))
            (handle,) = struct.unpack("<I", ctypes.string_at(ptr, 4))
            now = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
            if handle != vm["syncobj"] or count != 1 or flags or not now < timeout < now + 60 * 10**9:
                return -EINVAL
            if not vm["signalled"]:
                return -EINVAL  # no fence in the syncobj: a kernel without the GEM_VA timeline output
            vm["signalled"] = False
            if vm.get("unmapped_once"):
                vm["fenced"] = True
            return 0
        if cmd == DRM_GEM_CLOSE:
            vm["gem"] = 0
            return 0
        if cmd == DRM_SYNCOBJ_DESTROY:
            vm["syncobj"] = 0
            return 0
        return -EINVAL

    # --- the pretend GPU ------------------------------------------------------------------------------------------
    def ring_dwords(self, start, end):
        """Ring dwords at the monotonic positions [start, end), as the GPU sees them now."""
        q = self.queue
        raw, pos = b"", start
        while pos < end:
            at = pos % q["dwords"]
            take = min(end - pos, q["dwords"] - at)
            raw += self.mem.read(q["ring"] + 4 * at, 4 * take)
            pos += take
        return list(struct.unpack(f"<{end - start}I", raw))

    def is_dead(self):
        return self.dead_after is not None and len(self.model.dispatches) >= self.dead_after

    def published(self):
        (wptr,) = struct.unpack("<Q", self.mem.read(self.queue["wptr"], 8))
        return wptr

    def on_doorbell(self):
        if self.queue is None:
            raise gm.ModelError("doorbell without a queue")
        wptr = self.published()
        queued = self.pending[-1][1] if self.pending else self.executed
        # The producer must stay behind the dwords the consumer has not read: one lap and it overwrites them.
        behind = wptr - self.executed
        self.max_behind = max(self.max_behind, behind)
        if behind > self.queue["dwords"] - 1:
            self.errors.append(
                f"the producer lapped the consumer: write pointer {wptr}, read pointer {self.executed}, "
                f"ring of {self.queue['dwords']} dwords"
            )
        if wptr > queued:  # also for a queue that stopped answering: what was published must be left alone
            self.pending.append((queued, wptr, self.ring_dwords(queued, wptr)))
        self.events.append("doorbell")
        if self.eager:
            self.run_pending()
        return 0

    def check_published(self):
        """Every published dword the consumer has not executed is still what it was at its doorbell."""
        for start, end, snapshot in self.pending:
            if self.ring_dwords(start, end) != snapshot:
                self.errors.append(f"queued PM4 dwords {start}..{end} changed after the doorbell")
                return False
        return True

    def run_pending(self):
        while self.pending and not self.is_dead():
            start, end, snapshot = self.pending.pop(0)
            if self.ring_dwords(start, end) != snapshot:
                self.errors.append(f"queued PM4 dwords {start}..{end} changed after the doorbell")
            try:
                self.model.run_pm4(snapshot)
            except gm.ModelError as exc:
                # keep going so that the host is not left waiting for its fence: skip to the fence packets
                self.errors.append(f"ModelError: {exc}")
                tail = [i for i, d in enumerate(snapshot) if d == 0xC0064900]
                if tail:
                    self.model.run_pm4(snapshot[tail[-1] :])
            self.executed = end
            if self.queue is not None:
                self.mem.write(self.queue["rptr"], struct.pack("<Q", end % self.queue["dwords"]))


# ----------------------------------------------------------------------------------------------------------------------
def expected(gen, i, base):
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


def bind(lib):
    """Prototypes of the runtime and core routines the scenarios call directly."""
    u64, u32, i64, vp = ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int64, ctypes.c_void_p
    for name, args in {
        "kfd_init": (), "kfd_sync": (), "kfd_cache_flush": (), "kfd_batch_reset": (), "kfd_drain": (),
        "kfd_cache_flush_next": (),
        "kfd_enqueue": (u64, u64, u32, u32, u32, u32),
        "kfd_dispatch": (u64, u64, u32, u32, u32), "hs_golden": (vp, u32, vp, u64, vp), "hs_seal": (vp,),
        "hs_stage": (vp, u32, vp, u64, vp), "hs_commit": (vp, u32, u64), "hs_rollback": (vp, u32),
        "hs_rollback_all": (vp,), "hs_release": (vp, u64), "hs_sync": (vp,), "hs_quiesce": (vp,),
        "hs_enqueue": (vp, u32, u64, u32, ctypes.c_int32, u32), "ht_open": (vp, u32),
    }.items():  # fmt: skip
        getattr(lib, name).argtypes = args
        getattr(lib, name).restype = i64
    lib.kfd_alloc.argtypes, lib.kfd_alloc.restype = (u64, u64), u64
    lib.kfd_kick.argtypes, lib.kfd_kick.restype = (), None
    lib.kfd_pgm_cache_reset.argtypes, lib.kfd_pgm_cache_reset.restype = (), None
    lib.hs_test_main.argtypes, lib.hs_test_main.restype = (u32, u32), ctypes.c_int
    lib.kfd_sim_call_misaligned.argtypes, lib.kfd_sim_call_misaligned.restype = (vp,), None
    return lib


def bundle(gen):
    return (HERE / "build" / f"k_hs_gen{gen}.kbn").read_bytes()


def check_stream(sim) -> list[str]:
    """Every ACQUIRE_MEM and RELEASE_MEM the runtime queued, field by field (gfx12_pm4.py).

    An acquire is the system-scope or the agent-scope one, exactly; every fence writes the next
    64-bit sequence number to the fence page and is preceded by a CS_PARTIAL_FLUSH; any other
    RELEASE_MEM is the profiler's timestamp packet, exactly.
    """
    errors, seq, packets = [], 0, sim.model.packets
    for i, (opcode, hdr, body) in enumerate(packets):
        if opcode == gm.OP_ACQUIRE_MEM:
            as_system = pm4.check_acquire_mem(hdr, list(body), pm4.GCR_SYSTEM)
            if as_system and pm4.check_acquire_mem(hdr, list(body), pm4.GCR_AGENT):
                errors += [f"packet {i}: {e}" for e in as_system]
        elif opcode == gm.OP_RELEASE_MEM and pm4.is_timestamp(list(body)):
            errors += [f"packet {i}: {e}" for e in pm4.check_timestamp(hdr, list(body))]
        elif opcode == gm.OP_RELEASE_MEM:
            seq += 1
            errors += [f"packet {i}: {e}" for e in pm4.check_fence(hdr, list(body), VA_SIG, seq)]
            if i == 0 or packets[i - 1][0] != gm.OP_EVENT_WRITE:
                errors.append(f"packet {i}: fence without a CS_PARTIAL_FLUSH in front of it")
        elif opcode == gm.OP_EVENT_WRITE and (hdr != 0xC0004600 or body != (0x80000407,)):
            errors.append(f"packet {i}: EVENT_WRITE 0x{hdr:08x} {body} is not CS_PARTIAL_FLUSH with offload")
    return errors


def scenario_e2e(args, name, *, expect_fail=False, placements=2, mode=0, **sim_kw):
    sim = KfdSim(args.lib, args.objdump, quiet=not args.verbose, **sim_kw)
    rc = bind(sim.lib).hs_test_main(args.loops, mode)
    out = sim.output.decode()
    d = sim.model.dispatches
    stale = [x for x in d if x["stale"]]
    missing = [x for x in d if not set(gm.PER_KERNEL_REGS) <= x["programmed"]]
    summary = (f"rc={rc} dispatches={len(d)} icache invalidates={sim.model.stats['icache_invalidate']} "
               f"hdp flushes={sim.events.count('hdp')} model errors={len(sim.errors)}")  # fmt: skip
    if expect_fail:
        ok = rc == 1 and "FAIL" in out and (sim.errors or stale) and not sim.misaligned
        why = "" if ok else " (the planted fault was NOT detected)"
    else:
        ok = (rc == 0 and not sim.errors and not stale and not missing and out.count("SUMMARY") == placements
              and "FAIL" not in out and f"placements run: {placements} ***" in out)  # fmt: skip
        ok = ok and (not sim.syncobj or sim.vm["fenced"])
        why = "" if ok else f" errors={sim.errors[:3]} stale={len(stale)} unprogrammed={len(missing)}"
        if ok:
            # every generation ran with its own resources, and code regions honour the mapping that was granted
            rsrc = {(x["rsrc1"], x["rsrc2"], x["rsrc3"], x["threads"]) for x in d}
            ok = rsrc == set(RESOURCES.values())
            why = "" if ok else f" resources seen {sorted(rsrc)}"
            want_ro = sim.ro_code and mode != HT_MODE_RW
            ro = "(GPU access: read + execute)" in out and "(GPU access: read + write + execute)" not in out
            rw = "(GPU access: read + write + execute)" in out and "(GPU access: read + execute)" not in out
            ok = ok and (ro if want_ro else rw)
            # what the context reports is what the driver granted: no code buffer is GPU-writable when it says so
            code = [bo for bo in sim.bos.values() if bo["flags"] & MEM_EXECUTABLE and bo["va"] >= 0x1002400000]
            ok = ok and len(code) == placements and all(bool(bo["flags"] & MEM_WRITABLE) != want_ro for bo in code)
        if ok:
            packet_errors = check_stream(sim)
            ok = not packet_errors
            why = "" if ok else f" packets: {packet_errors[:3]}"
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {summary}{why}")
    if not ok and not args.verbose:
        print(out[-2500:])
    return ok


def scenario_refused(args, name, *, want, absent, max_dead_polls=0, mode=0, **sim_kw):
    """Failures of the machine: the test reports them, does not hide them and does not hang on them."""
    sim = KfdSim(args.lib, args.objdump, quiet=not args.verbose, **sim_kw)
    rc = bind(sim.lib).hs_test_main(args.loops, mode)
    out = sim.output.decode()
    ok = rc == 1 and all(w in out for w in want) and not any(a in out for a in absent) and not sim.errors
    ok = ok and "HOTSWAP-GFX1201 FAIL: failed checks" in out and sim.dead_polls <= max_dead_polls
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: rc={rc} dispatches={len(sim.model.dispatches)} "
          f"timeout polls={sim.dead_polls} model errors={len(sim.errors)}")  # fmt: skip
    if not ok and not args.verbose:
        print(out[-2500:], sim.errors[:3])
    return ok


def scenario_rewrite(args, name):
    """A kernel rewritten in place at one address, with other resources, after a drained batch."""
    sim = KfdSim(args.lib, args.objdump, quiet=not args.verbose)
    lib = bind(sim.lib)
    assert lib.kfd_init() == 0, "kfd_init"
    arena = lib.kfd_alloc(0x40000, ALLOC_GTT_EXEC)  # one address for descriptor and code
    assert arena, "kfd_alloc"
    n, ok = 1000, True
    kernarg, out = arena + 0x10000, arena + 0x20000
    for step, (gen, block, base) in enumerate(((0, 256, 0x100), (1, 64, 0x200), (0, 256, 0x300), (2, 128, 0x400))):
        image = bundle(gen)
        ctypes.memmove(arena, image + struct.pack("<I", 0xBFB00000) * 64, len(image) + 256)
        ctypes.memmove(kernarg, struct.pack("<QII", out, base, n), 16)
        ctypes.memset(out, 0xEE, 4 * n)
        if step:
            assert lib.kfd_cache_flush() == 0  # new code at an address that already ran
        threads = (n + 3) // 4 if gen == 2 else n
        grid = (threads + block - 1) // block * block
        assert lib.kfd_enqueue(arena, kernarg, grid, block, 0, 1) == 0  # same descriptor address and lds_bytes
        assert lib.kfd_sync() == 0
        got = struct.unpack(f"<{n}I", ctypes.string_at(out, 4 * n))
        good = all(got[i] == expected(gen, i, base) for i in range(n))
        ok = ok and good and not sim.errors
        if not good or sim.errors:
            print(
                f"       step {step} (generation {gen} in place): output {'exact' if good else 'WRONG'} {sim.errors[:2]}"
            )
    d = sim.model.dispatches
    ok = ok and [x["rsrc1"] for x in d] == [0xE00F0000, 0xE00F0005, 0xE00F0000, 0xE00F0002]
    ok = ok and [x["rsrc3"] for x in d] == [0x10, 0x20, 0x10, 0x30] and all(not x["stale"] for x in d)
    ok = ok and not check_stream(sim)
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: in-place rewrite at one address: RSRC1 seen "
          f"{[hex(x['rsrc1']) for x in d]} RSRC3 {[hex(x['rsrc3']) for x in d]}")  # fmt: skip
    return ok


class Flood:
    """One-wave dispatches of generation 0, each with a kernarg of its own: dispatch j writes j to out[j].

    So a dispatch that was lost, repeated or corrupted in the ring shows in the output, and the
    model's dispatch count says how many ran.
    """

    def __init__(self, args, lib_path, count, **sim_kw):
        self.sim = KfdSim(lib_path, args.objdump, quiet=True, **sim_kw)
        self.lib, self.count, self.queued = bind(self.sim.lib), count, 0
        assert self.lib.kfd_init() == 0, "kfd_init"
        self.code = self.lib.kfd_alloc(0x10000, ALLOC_GTT_EXEC)
        image = bundle(0)
        ctypes.memmove(self.code, image + struct.pack("<I", 0xBFB00000) * 64, len(image) + 256)
        self.kernargs = self.lib.kfd_alloc(16 * count, ALLOC_GTT_COHERENT)
        self.out = self.lib.kfd_alloc(4 * count, ALLOC_GTT_COHERENT)
        assert self.code and self.kernargs and self.out, "kfd_alloc"
        ctypes.memmove(
            self.kernargs, b"".join(struct.pack("<QII", self.out + 4 * j, j, 1) for j in range(count)), 16 * count
        )
        ctypes.memset(self.out, 0xEE, 4 * count)
        self.ring = self.sim.queue["dwords"]

    def enqueue(self, barrier):
        rc = self.lib.kfd_enqueue(self.code, self.kernargs + 16 * self.queued, 32, 32, 0, barrier)
        self.queued += rc == 0
        return rc

    def wrong(self, upto):
        got = struct.unpack(f"<{upto}I", ctypes.string_at(self.out, 4 * upto))
        return [j for j in range(upto) if got[j] != j]

    def laps(self):
        return self.sim.published() / self.ring


def scenario_ring(args, name, *, lib_path, count, mixed, **sim_kw):
    """The consumer runs only when the host waits for a fence, over several laps of the ring."""
    f = Flood(args, lib_path, count, eager=False, **sim_kw)
    sim, lib, rng, calls = f.sim, f.lib, random.Random(1201), 0
    for j in range(count):
        if f.enqueue(rng.choice((0, 1, 1, 2)) if mixed else 1):
            print(f"  FAIL {name}: kfd_enqueue {j} was refused {sim.errors[:2]}")
            return False
        if mixed:  # the other writers of the ring, in between: kick, fence, cache flush
            roll = rng.random()
            if roll < 0.004:
                assert lib.kfd_sync() == 0
                calls += 1
            elif roll < 0.008:
                assert lib.kfd_cache_flush() == 0
                calls += 1
            elif roll < 0.03:
                lib.kfd_kick()
    ok = lib.kfd_sync() == 0
    wrong = f.wrong(count)
    fences = sim.model.fences
    ok = ok and not wrong and not sim.errors and len(sim.model.dispatches) == count and not sim.pending
    # the producer was stopped by the ring, more than once, and never came closer than one dword
    ok = ok and f.laps() >= 3 and sim.max_behind <= f.ring - 1 and sim.max_behind >= 0.9 * f.ring
    forced = fences - calls - 1
    # (where the test itself fences now and then, the ring fills up less often)
    ok = ok and forced >= (3 if mixed else int(f.laps()) - 1) and not check_stream(sim)
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {count} dispatches over {f.laps():.1f} laps of a {f.ring}-dword "
          f"ring, consumer up to {sim.max_behind} dwords behind, {forced} fences forced by a full ring, "
          f"wrong outputs={len(wrong)} model errors={len(sim.errors)} {sim.errors[:2]}")  # fmt: skip
    return ok


def scenario_ring_dead(args, name, *, lib_path):
    """A consumer that never reads: the producer stops with an error, before it reaches a published dword."""
    count = 9000
    f = Flood(args, lib_path, count, eager=False, dead_after=0)
    sim, lib, why = f.sim, f.lib, []

    def need(cond, what):
        if not cond:
            why.append(what)

    while f.queued < count and f.enqueue(1) == 0:
        pass
    refused_at, polls = f.queued, sim.dead_polls
    need(0 < refused_at < count and f.laps() < 1, f"refused at {refused_at} after {f.laps():.2f} laps")
    need(0.9 * f.ring <= sim.max_behind <= f.ring - 1, f"the ring was {sim.max_behind}/{f.ring} dwords full")
    # the ring is full and its fence timed out: every writer refuses, at once, and nothing published changes
    need(all(f.enqueue(1) == -1 for _ in range(40)), "a dispatch was accepted into a full ring")
    need(lib.kfd_cache_flush() == -1, "kfd_cache_flush did not fail on a full ring")
    need(lib.kfd_dispatch(f.code, f.kernargs, 32, 32, 0) == -1, "kfd_dispatch did not fail on a full ring")
    need(sim.dead_polls == polls, f"a full, stalled ring was waited for again ({sim.dead_polls - polls} polls)")
    need(lib.kfd_sync() == -1 and lib.kfd_sync() == -1, "kfd_sync did not time out")
    need(lib.kfd_batch_reset() == -1, "the lost batch was ended while packets of it were unread")
    need(f.queued == refused_at and len(sim.model.dispatches) == 0, "something ran or was queued")
    need(
        sim.check_published() and sim.max_behind <= f.ring - 1 and not sim.errors,
        f"published packets: {sim.errors[:2]}",
    )
    # the consumer comes back: everything that was queued runs, exactly once. The batch lost dispatches, so
    # its sync keeps failing, with its fence in, and nothing more is queued, until the owner ends the batch
    sim.dead_after = None
    need(lib.kfd_sync() == -1 and lib.kfd_sync() == -1, "kfd_sync succeeded for a batch that lost dispatches")
    need(len(sim.model.dispatches) == refused_at and not f.wrong(refused_at), "the queued dispatches did not all run")
    need(f.enqueue(1) == -1 and f.queued == refused_at, "a dispatch was accepted into the lost batch")
    need(lib.kfd_batch_reset() == 0 and lib.kfd_sync() == 0, "the ring is not usable after kfd_batch_reset")
    while f.queued < count and f.enqueue(1) == 0:
        pass
    need(f.queued == count and lib.kfd_sync() == 0, f"only {f.queued} of {count} could be queued afterwards")
    need(not f.wrong(count) and len(sim.model.dispatches) == count and f.laps() > 1, "outputs after the recovery")
    need(not sim.errors and not check_stream(sim), f"model errors {sim.errors[:2]}")
    ok = not why
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: producer refused dispatch {refused_at} with the ring "
          f"{sim.max_behind}/{f.ring} dwords full, 42 more calls refused without waiting, nothing published was "
          f"touched; when the consumer came back kfd_sync still failed until kfd_batch_reset, then all {count} "
          f"ran {why[:3]}")  # fmt: skip
    return ok


def scenario_ring_late_fence(args, name, *, lib_path):
    """A fence times out, more dispatches are queued behind it until the ring is full, and then the fence arrives.

    The producer takes the room in front of that fence and no more, without a fence of its own and without
    waiting, and the next dispatch keeps the barrier its caller asked for: what is queued behind the fence has
    not been proved finished. No dispatch is refused on the way, so the batch is whole.
    """
    f = Flood(args, lib_path, 16000, eager=False, dead_after=0)
    sim, lib, why = f.sim, f.lib, []
    count = max(9000, f.ring // 9)  # more than two laps: the producer comes round to what was unread

    def need(cond, what):
        if not cond:
            why.append(what)

    def room():
        """Whether one more dispatch fits: the rule of kfd_ring_take, with nothing proved read yet (floor 0).

        The write pointer is read off a kick that the consumer is not shown: it stays where it was.
        """
        seen = len(sim.pending)
        lib.kfd_kick()
        del sim.pending[seen:]
        at = sim.published() % f.ring
        padding = f.ring - at if at > f.ring - 64 else 0
        return sim.published() + padding + 64 + 128 <= f.ring - 1

    front = f.ring // 40  # dispatches in front of the fence: about half of the ring
    need(all(f.enqueue(1) == 0 for _ in range(front)), "the ring was full too early")
    need(lib.kfd_sync() == -1, "the fence of a consumer that does not read did not time out")
    # behind the fence, as long as one more fits. The next one is not tried here: a refused dispatch fails
    # the batch for good (ring/dead-consumer, engine/lost-dispatch)
    while f.queued < count and not why and room():
        need(f.enqueue(1) == 0, f"dispatch {f.queued} was refused although the ring has room for it")
    behind, polls = f.queued - front, sim.dead_polls
    need(behind > 20 and f.laps() < 1 and f.queued < count, f"{behind} behind the fence after {f.laps():.2f} laps")
    # the consumer comes back and reads what was published; the host has not waited for anything yet
    sim.dead_after = None
    sim.run_pending()
    need(0 < len(sim.model.dispatches) <= f.queued, f"the consumer ran {len(sim.model.dispatches)} of {f.queued}")
    lib.kfd_kick()
    start, fences = sim.published(), sim.model.fences
    need(f.enqueue(1) == 0, "the room in front of the fence that came in was not taken")
    lib.kfd_kick()
    group = [d for d in sim.ring_dwords(start, sim.published()) if d != 0xFFFF1000]
    need(group[:2] == [0xC0004600, 0x80000407] and not pm4.check_acquire_mem(group[2], group[3:10], pm4.GCR_AGENT),
         f"the dispatch lost its barrier: {[hex(d) for d in group[:10]]}")  # fmt: skip
    need(sim.model.fences == fences and sim.dead_polls == polls, "the producer fenced or waited again")
    need(sim.max_behind <= f.ring - 1 and not sim.errors, f"published packets: {sim.errors[:2]}")
    while f.queued < count and f.enqueue(1) == 0:
        pass
    need(f.queued == count and lib.kfd_sync() == 0, f"only {f.queued} of {count} could be queued afterwards")
    need(not f.wrong(count) and len(sim.model.dispatches) == count and f.laps() > 1, "outputs after the recovery")
    need(not sim.errors and not check_stream(sim), f"model errors {sim.errors[:2]}")
    ok = not why
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: fence behind {front} dispatches timed out, {behind} more queued "
          f"behind it until the {f.ring}-dword ring was full; when it came in, the next dispatch took the room in "
          f"front of it and kept its barrier; all {count} ran, none refused {why[:3]}")  # fmt: skip
    return ok


def scenario_ring_edges(args, name, *, lib_path, ring):
    """The corners of the ring accounting: a fence that needs wrap padding, a full ring met by the cache flush,
    and a ring so full of fences that timed out that not even one more fits."""
    sweep = 72 if ring <= 4096 else 0  # part 4, on the small ring: rounds of up to two fills each
    f = Flood(args, lib_path, (3 + 2 * sweep) * (ring // 19 + 64) + ring // 8 + 64, eager=False)
    assert f.ring == ring, f"the library has a ring of {f.ring} dwords"
    sim, lib, why = f.sim, f.lib, []

    def need(cond, what):
        if not cond:
            why.append(what)

    def position():
        lib.kfd_kick()
        return sim.published()

    # 1. a fence written where fewer than 64 dwords remain before the ring end: padding, then the fence at 0
    while not f.ring - 64 < position() % f.ring < f.ring:
        need(f.enqueue(1) == 0, "refused while walking to the ring end")
    need(lib.kfd_sync() == 0 and sim.published() % f.ring == 10, f"fence at {sim.published() % f.ring}, not at 0..10")
    # 2. the cache flush meets a ring without room for it: it fences, waits, and then goes in (with a fence
    #    of its own)
    floor = sim.published()
    while position() - floor <= f.ring - 193:
        need(f.enqueue(1) == 0, "refused while filling the ring")
    fences = sim.model.fences
    need(lib.kfd_cache_flush() == 0 and sim.model.fences == fences + 2, f"{sim.model.fences - fences} fences")
    need(not f.wrong(f.queued) and len(sim.model.dispatches) == f.queued, "outputs after the cache flush")
    # 3. the consumer stops; the ring fills; every further fence times out, until no fence fits any more.
    #    The host then waits for the last fence it wrote, and for no other
    sim.dead_after = 0
    while f.enqueue(1) == 0:
        pass
    refused_at, no_room = f.queued, 0
    for _ in range(30):
        before = sim.published()
        need(lib.kfd_sync() == -1, "kfd_sync on a queue that does not answer")
        no_room += sim.published() == before
    need(no_room >= 15, f"only {no_room} of 30 fences found the ring too full for them")
    polls = sim.dead_polls
    need(f.enqueue(1) == -1 and lib.kfd_cache_flush() == -1 and sim.dead_polls == polls, "a full, stalled ring")
    # every fence but the last one arrives: nothing behind that one is proved read
    newest = sim.pending.pop()
    sim.dead_after = None
    sim.run_pending()
    sim.pending.append(newest)
    sim.dead_after = 0
    need(lib.kfd_sync() == -1 and f.enqueue(1) == -1, "the ring counted as free before its last fence arrived")
    need(lib.kfd_batch_reset() == -1, "the ring counted as drained before its last fence arrived")
    need(sim.check_published() and sim.max_behind <= f.ring - 1 and not sim.errors, f"published: {sim.errors[:2]}")
    # the consumer comes back. Dispatches were refused, so the sync that drains the ring still fails; the
    # owner ends that batch, and the ring is free
    sim.dead_after = None
    need(lib.kfd_sync() == -1 and len(sim.model.dispatches) == f.queued == refused_at, "after the consumer came back")
    need(lib.kfd_batch_reset() == 0 and lib.kfd_sync() == 0, "the ring is not usable after kfd_batch_reset")
    while f.queued < refused_at + f.ring // 8 and f.enqueue(1) == 0:  # two more laps
        pass
    need(lib.kfd_sync() == 0 and f.queued == refused_at + f.ring // 8, f"{f.queued - refused_at} more queued")
    need(not f.wrong(f.queued) and len(sim.model.dispatches) == f.queued, "outputs after the recovery")

    # 4. (small ring) such a pile of timed-out fences at many distances from the ring end: where a fence
    #    needs padding, the padding counts against the room like the fence itself. The pile starts about
    #    190 dwords in front of the last fence the consumer answered, so that fence is put a little behind
    #    the ring start: `a` dispatches and `b` fences after the wrap.
    floors, piles = set(), set()
    for a, b in ((a, b) for a in range(6 if sweep else 0) for b in range(1, 13)):
        need(lib.kfd_sync() == 0, "fence between two rounds")
        while not f.ring - 64 < position() % f.ring < f.ring:
            need(f.enqueue(1) == 0, "refused while walking to the ring end")
        need(all(f.enqueue(1) == 0 for _ in range(a)) and all(lib.kfd_sync() == 0 for _ in range(b)), "the floor")
        floors.add(position() % f.ring)
        sim.dead_after = 0
        while f.enqueue(1) == 0:
            pass
        piles.add(position() % f.ring)
        need(all(lib.kfd_sync() == -1 for _ in range(14)), "kfd_sync on a queue that does not answer")
        need(sim.max_behind <= f.ring - 1 and sim.check_published() and not sim.errors,
             f"floor at {max(floors)}: consumer {sim.max_behind} dwords behind {sim.errors[:1]}")  # fmt: skip
        sim.dead_after = None
        need(lib.kfd_sync() == -1 and lib.kfd_batch_reset() == 0, "the batch that lost a dispatch, drained")
        if why:
            break
    if sweep:
        need(lib.kfd_sync() == 0 and len(floors) > 40 and len(piles) > 40, f"{len(floors)} floors, {len(piles)} piles")
        need(not f.wrong(f.queued) and len(sim.model.dispatches) == f.queued, "outputs after the sweep")
    need(not sim.errors and not check_stream(sim), f"model errors {sim.errors[:2]}")
    ok = not why
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: fence with wrap padding, forced fence inside kfd_cache_flush, and "
          f"{no_room} of 30 timed-out fences on a {f.ring}-dword ring too full for one more (the host waits for "
          f"the last one written, also when all the others arrive)"
          + (f", such a pile at {len(piles)} distances from the ring end" if sweep else "")
          + f"; {f.queued} dispatches ran once each {why[:3]}")  # fmt: skip
    return ok


def scenario_engine_batch(args, name, *, lib_path):
    """The batch pattern of the existing gfx1201 engines while the consumer stalls and comes back late.

    An engine queues the dispatches of one step with kfd_enqueue, looks at the status of none of them, and
    decides on the status of the kfd_sync that ends the step: ENQ ... `call kfd_sync` / `js .disp_err` in
    qwen4/main.asm, the absorb and verify loops of qwen4-dflash2 and qwen4-exl3, pf_enq / pf_sync of the
    prefill. A dispatch the ring refused must therefore fail that kfd_sync, also when the consumer has caught
    up by then, the fence that was to reclaim the ring has arrived and the fence of the sync arrives too.
    """
    probe = 400  # dispatches of a step that fits
    f = Flood(args, lib_path, 3 * probe + 20000, eager=False)
    sim, lib, why = f.sim, f.lib, []
    big = f.ring // 12  # dispatches of a step the ring cannot hold (19 dwords each)
    assert big + 3 * probe <= f.count, "kernargs"

    def need(cond, what):
        if not cond:
            why.append(what)

    def enqueue(j):
        return lib.kfd_enqueue(f.code, f.kernargs + 16 * j, 32, 32, 0, 1)

    def written():
        lib.kfd_kick()
        return sim.published()

    def out(first, n):
        return struct.unpack(f"<{n}I", ctypes.string_at(f.out + 4 * first, 4 * n))

    # 1. a step with the consumer at work: every dispatch queued, the sync succeeds, the outputs are there
    need(not any(enqueue(j) for j in range(probe)) and lib.kfd_sync() == 0, "a step that fits failed")
    need(list(out(0, probe)) == list(range(probe)), "outputs of the first step")

    # 2. the consumer stalls. The step goes on as the engines write it: no status is looked at. After `late`
    #    refused dispatches the consumer comes back and reads everything that was published, the fence that
    #    was to reclaim the ring included; the engine queues the rest of its step
    sim.dead_after, polls, late, first = len(sim.model.dispatches), sim.dead_polls, 25, probe
    status, refused, at_refusal, waited = [], 0, None, None
    for j in range(first, first + big):
        status.append(enqueue(j))
        refused += status[-1] != 0
        if refused == 1 and at_refusal is None:
            at_refusal, waited = written(), sim.dead_polls - polls
        if refused == late and sim.dead_after is not None:
            sim.dead_after = None
            sim.run_pending()
    accepted = status.index(-1) if -1 in status else len(status)
    need(0 < accepted < big - 2 * late, f"{accepted} of {big} dispatches were accepted")
    need(waited in (2, 3) and sim.dead_polls - polls == waited, f"the full ring was waited for {waited} polls")
    need(set(status[accepted:]) == {-1},
         f"{status[accepted:].count(0)} dispatches were accepted after one of the step was refused")  # fmt: skip
    need(sim.dead_after is None and not sim.pending, "the consumer did not come back during the step")
    need(written() == at_refusal, "a refused dispatch wrote to the ring")
    ran = len(sim.model.dispatches)
    need(ran == first + accepted, f"{ran - first} dispatches of the step ran, {accepted} were queued")
    # 3. the sync that ends the step: its fence arrives (the consumer is back), and it fails all the same
    rc = lib.kfd_sync()
    need(rc == -1, f"kfd_sync returned {rc} for a step that lost {big - accepted} of its {big} dispatches")
    need(not sim.pending and len(sim.model.dispatches) == ran, "the queue is not drained")
    need(list(out(first, accepted)) == list(range(first, first + accepted)), "outputs of the dispatches that ran")
    need(set(out(first + accepted, big - accepted)) == {0xEEEEEEEE}, "a refused dispatch ran")
    # 4. it stays failed: another sync, a dispatch, a cache flush, a blocking dispatch. Nothing is written
    #    but the fences of the syncs
    behind_sync = written()
    need(lib.kfd_sync() == -1 and enqueue(first + accepted) == -1 and lib.kfd_cache_flush() == -1, "sticky")
    need(lib.kfd_dispatch(f.code, f.kernargs + 16 * (first + accepted), 32, 32, 0) == -1, "kfd_dispatch")
    need(written() - behind_sync <= 10 + 63 and len(sim.model.dispatches) == ran, "something was queued")
    # 5. the owner ends the batch; the lost dispatches are queued again and the next step is complete
    need(lib.kfd_batch_reset() == 0, "kfd_batch_reset on a drained queue")
    redo = range(first + accepted, first + accepted + 2 * probe)
    need(not any(enqueue(j) for j in redo) and lib.kfd_sync() == 0, "the step after kfd_batch_reset failed")
    need(list(out(redo[0], len(redo))) == list(redo) and len(sim.model.dispatches) == ran + len(redo), "its outputs")
    need(sim.max_behind <= f.ring - 1 and not sim.errors and not check_stream(sim), f"model errors {sim.errors[:2]}")
    ok = not why
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: engine step of {big} dispatches, no enqueue status looked at: "
          f"{accepted} queued, the next refused after one bounded wait, the consumer back {late} dispatches "
          f"later; the other {big - accepted - 1} stayed refused and kfd_sync failed with its fence in; complete "
          f"again after kfd_batch_reset {why[:3]}")  # fmt: skip
    return ok


def scenario_ring_dead_core(args, name, *, lib_path):
    """The same through the hot-swap core and its Linux backend: hs_enqueue into a ring nobody reads."""
    sim = KfdSim(lib_path, args.objdump, quiet=True, eager=False)
    lib, why = bind(sim.lib), []
    assert lib.kfd_init() == 0, "kfd_init"
    data = lib.kfd_alloc(0x10000, ALLOC_GTT_COHERENT)
    kernarg, out, n = data, data + PAGE, 40
    ctx = ctypes.addressof(ctypes.c_char.in_dll(lib, "ht_ctx"))
    golden = (ctypes.addressof(ctypes.c_char.in_dll(lib, "ht_gen0")), len(bundle(0)),
              ctypes.addressof(ctypes.c_char.in_dll(lib, "ht_rc0")))  # fmt: skip
    assert lib.ht_open(ctx, KHO_GTT) == 0, sim.output.decode()
    assert lib.hs_golden(ctx, 0, *golden) > 0 and lib.hs_seal(ctx) == 0
    ctypes.memmove(kernarg, struct.pack("<QII", out, 0x700, n), 16)

    def need(cond, what):
        if not cond:
            why.append(what)

    def flood(limit):
        queued = 0
        while queued < limit and lib.hs_enqueue(ctx, 0, kernarg, n, -1, 0) == 0:
            queued += 1
        return queued

    need(flood(3) == 3 and lib.hs_sync(ctx) == 0, "a batch with the consumer at work")
    ran, ring = len(sim.model.dispatches), sim.queue["dwords"]
    sim.dead_after, polls = ran, sim.dead_polls
    first = flood(ring // 8)
    need(0 < first < ring // 8 and sim.dead_polls - polls in (2, 3), f"{first} dispatches were accepted")
    polls = sim.dead_polls
    refused = [lib.hs_enqueue(ctx, 0, kernarg, n, -1, 0) for _ in range(20)]
    need(set(refused) == {HS_E_NOROOM} and sim.dead_polls == polls, f"hs_enqueue into a full ring: {set(refused)}")
    need(lib.hs_sync(ctx) == HS_E_DRAIN, "hs_sync succeeded on a queue that does not answer")
    need(lib.hs_enqueue(ctx, 0, kernarg, n, -1, 0) == HS_E_NOROOM, "hs_enqueue after the failed hs_sync")
    need(len(sim.model.dispatches) == ran and sim.check_published() and not sim.errors, f"{sim.errors[:2]}")
    # the consumer comes back and reads what was published. The batch lost dispatches: the sync that drains
    # the queue reports that once more, the backend ends the batch with it, and the queue is usable again
    sim.dead_after = None
    sim.run_pending()
    need(lib.hs_enqueue(ctx, 0, kernarg, n, -1, 0) == HS_E_NOROOM, "hs_enqueue once the reclaim fence was in")
    need(lib.hs_sync(ctx) == HS_E_DRAIN, "hs_sync succeeded for a batch that lost dispatches")
    need(len(sim.model.dispatches) == ran + first and not sim.pending, "the queued dispatches did not all run")
    need(lib.hs_sync(ctx) == 0 and flood(300) == 300 and lib.hs_sync(ctx) == 0, "the queue is not usable again")
    need(len(sim.model.dispatches) == ran + first + 300, "dispatches after the recovery")
    got = struct.unpack(f"<{n}I", ctypes.string_at(out, 4 * n))
    need(all(got[i] == expected(0, i, 0x700) for i in range(n)), "output")
    need(all(not x["stale"] for x in sim.model.dispatches) and sim.max_behind <= ring - 1, "stale dispatch")
    need(not sim.errors and not sim.misaligned and not check_stream(sim), f"model errors {sim.errors[:2]}")
    ok = not why
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: hs_enqueue refused (HS_E_NOROOM) after {first} with the "
          f"{ring}-dword ring full, 21 more at once; hs_sync HS_E_DRAIN while the queue did not answer and once "
          f"more when it was drained, then the batch was over: 300 more dispatches ran {why[:3]}")  # fmt: skip
    return ok


def scenario_packets(args, name):
    """One batch with every barrier class, a fence and two cache flushes: each packet field by field."""
    sim = KfdSim(args.lib, args.objdump, quiet=True)
    lib = bind(sim.lib)
    assert lib.kfd_init() == 0, "kfd_init"
    arena = lib.kfd_alloc(0x40000, ALLOC_GTT_EXEC)
    image = bundle(0)
    ctypes.memmove(arena, image + struct.pack("<I", 0xBFB00000) * 64, len(image) + 256)
    kernarg, out = arena + 0x10000, arena + 0x20000
    ctypes.memmove(kernarg, struct.pack("<QII", out, 7, 64), 16)
    for barrier in (0, 0, 1, 2):  # the first dispatch of a batch always gets the system acquire
        assert lib.kfd_enqueue(arena, kernarg, 256, 256, 0, barrier) == 0
    assert lib.kfd_sync() == 0 and lib.kfd_cache_flush() == 0
    assert lib.kfd_enqueue(arena, kernarg, 256, 256, 0, 1) == 0 and lib.kfd_cache_flush() == 0
    acquires = [(hdr, list(body)) for op, hdr, body in sim.model.packets if op == gm.OP_ACQUIRE_MEM]
    want = [
        pm4.GCR_SYSTEM,
        pm4.GCR_SYSTEM,
        pm4.GCR_AGENT,
        pm4.GCR_SYSTEM,
        pm4.GCR_SYSTEM,
        pm4.GCR_SYSTEM,
        pm4.GCR_SYSTEM,
    ]  # kfd_init, batch start, agent barrier, system barrier, flush, batch start, flush
    errors = [] if len(acquires) == len(want) else [f"{len(acquires)} ACQUIRE_MEM packets, expected {len(want)}"]
    for i, ((hdr, body), fields) in enumerate(zip(acquires, want)):
        errors += [f"acquire {i}: {e}" for e in pm4.check_acquire_mem(hdr, body, fields)]
    gcr = [body[6] for _hdr, body in acquires]
    errors += check_stream(sim)
    fences = [body for op, _hdr, body in sim.model.packets if op == gm.OP_RELEASE_MEM]
    if [b[4] for b in fences] != [1, 2, 3] or any(b[0] != 0x06600514 for b in fences):
        errors.append(f"fences {[(hex(b[0]), b[4]) for b in fences]}")
    # the reference set of the Linux driver is contained in every system acquire, bit by bit
    reference = pm4.encode(pm4.GCR_FIELDS, pm4.GCR_MEM_SYNC)
    if any(g & reference != reference for g in gcr if g != pm4.encode(pm4.GCR_FIELDS, pm4.GCR_AGENT)):
        errors.append("a system acquire lacks a bit of gfx_v12_0_emit_mem_sync")
    ok = not errors and not sim.errors and gcr == [0x1C3F1, 0x1C3F1, 0x101C0, 0x1C3F1, 0x1C3F1, 0x1C3F1, 0x1C3F1]
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {len(acquires)} ACQUIRE_MEM (GCR_CNTL {[hex(g) for g in gcr]}) and "
          f"{len(fences)} RELEASE_MEM fences match the Linux gfx12 definitions field by field {errors[:3]}")  # fmt: skip
    return ok


def scenario_alignment(args, name):
    """The entry check of the -DKFD_SIM build reports a call that breaks the SysV stack alignment."""
    sim = KfdSim(args.lib, args.objdump, quiet=True)
    lib = bind(sim.lib)
    assert lib.kfd_init() == 0 and not sim.misaligned, sim.errors
    flagged = []
    for routine in ("kfd_pgm_cache_reset", "kfd_hdp_flush", "kfd_kick"):
        lib.kfd_sim_call_misaligned(ctypes.cast(getattr(lib, routine), ctypes.c_void_p))
        flagged.append(sim.misaligned[-1:] == [routine])
        getattr(lib, routine)()  # the same routine, called properly, is not reported
    ok = all(flagged) and len(sim.misaligned) == 3
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: 3 misaligned calls reported by name, 3 aligned calls not "
          f"(the end-to-end scenarios fail on any such report) {sim.misaligned}")  # fmt: skip
    return ok


def scenario_concurrent(args, name, swaps=120):
    """A dispatch thread (hs_enqueue + hs_sync) while the control thread stages, commits, rolls back, releases."""
    sim = KfdSim(args.lib, args.objdump, quiet=True)
    lib = bind(sim.lib)
    assert lib.kfd_init() == 0, "kfd_init"
    data = lib.kfd_alloc(0x10000, ALLOC_GTT_COHERENT)
    kernarg, out, n = data, data + PAGE, 1003
    ctx = ctypes.addressof(ctypes.c_char.in_dll(lib, "ht_ctx"))
    image = {g: (ctypes.addressof(ctypes.c_char.in_dll(lib, f"ht_gen{g}")), len(bundle(g)),
                 ctypes.addressof(ctypes.c_char.in_dll(lib, f"ht_rc{g}"))) for g in range(3)}  # fmt: skip
    assert lib.ht_open(ctx, KHO_GTT) == 0, sim.output.decode()
    assert lib.hs_golden(ctx, 0, *image[0]) > 0 and lib.hs_seal(ctx) == 0
    stop, seen, problems = threading.Event(), {0: 0, 1: 0, 2: 0}, []

    def dispatcher():
        base = 0x5000
        while not stop.is_set() and not problems:
            base += 0x01000193
            ctypes.memmove(kernarg, struct.pack("<QII", out, base & 0xFFFFFFFF, n), 16)
            ctypes.memset(out, 0xEE, 4 * n)
            rc = lib.hs_enqueue(ctx, 0, kernarg, n, -1, 0) or lib.hs_sync(ctx)
            got = struct.unpack(f"<{n}I", ctypes.string_at(out, 4 * n))
            gens = [
                g for g in range(3) if all(got[i] == expected(g, i, base & 0xFFFFFFFF) for i in (0, 1, 63, 64, n - 1))
            ]
            gens = [g for g in gens if all(got[i] == expected(g, i, base & 0xFFFFFFFF) for i in range(n))]
            if rc or len(gens) != 1:
                problems.append(f"dispatch status {rc}, output matches generations {gens}")
            else:
                seen[gens[0]] += 1

    disp = threading.Thread(target=dispatcher)
    disp.start()
    prev, done = 0, 0
    try:
        for i in range(swaps):
            if problems:
                break
            staged = lib.hs_stage(ctx, 0, *image[1 + i % 2])
            if staged <= 0 or lib.hs_commit(ctx, 0, staged) or (prev and lib.hs_release(ctx, prev)):
                problems.append(f"swap {i} failed (staged 0x{staged & U64:x})")
                break
            prev = staged
            if i % 5 == 4:
                rc = lib.hs_rollback_all(ctx) if i % 2 else lib.hs_rollback(ctx, 0)
                if rc or lib.hs_release(ctx, prev):
                    problems.append(f"rollback {i} failed ({rc})")
                    break
                prev = 0
            done += 1
    finally:
        stop.set()
        disp.join(120)
    d = sim.model.dispatches
    stale = [x for x in d if x["stale"]]
    resources = {(x["rsrc1"], x["rsrc2"], x["rsrc3"], x["threads"]) for x in d}
    ok = not problems and not sim.errors and not stale and not disp.is_alive() and done == swaps
    ok = ok and all(seen.values()) and resources == {RESOURCES[g] for g in range(3)} and not check_stream(sim)
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {done} swaps beside {sum(seen.values())} dispatches "
          f"(generation 0/1/2: {seen[0]}/{seen[1]}/{seen[2]}), every output exact for one generation, "
          f"model errors={len(sim.errors)} {problems[:2]} {sim.errors[:2]}")  # fmt: skip
    return ok


class Swapper:
    """The core and its Linux backend driven call by call: one context, generation 0 as the golden of slots 0 and 1."""

    N = 1003

    def __init__(self, args, *, placement=KHO_GTT, **sim_kw):
        self.sim = KfdSim(args.lib, args.objdump, quiet=True, **sim_kw)
        self.lib = lib = bind(self.sim.lib)
        assert lib.kfd_init() == 0, "kfd_init"
        data = lib.kfd_alloc(0x10000, ALLOC_GTT_COHERENT)
        self.kernarg, self.out, self.base, self.why = data, data + PAGE, 0x9000, []
        self.ctx = ctypes.addressof(ctypes.c_char.in_dll(lib, "ht_ctx"))
        self.image = {g: (ctypes.addressof(ctypes.c_char.in_dll(lib, f"ht_gen{g}")), len(bundle(g)),
                          ctypes.addressof(ctypes.c_char.in_dll(lib, f"ht_rc{g}"))) for g in range(4)}  # fmt: skip
        assert lib.ht_open(self.ctx, placement) == 0, self.sim.output.decode()
        assert lib.hs_golden(self.ctx, 0, *self.image[0]) > 0 and lib.hs_golden(self.ctx, 1, *self.image[0]) > 0
        assert lib.hs_seal(self.ctx) == 0, "hs_seal"

    def need(self, cond, what):
        if not cond:
            self.why.append(what)

    def written(self):
        """Dwords the runtime has written to the ring (a kick publishes its write pointer)."""
        self.lib.kfd_kick()
        return self.sim.published()

    def prepare(self):
        self.base = (self.base + 0x01000193) & 0xFFFFFFFF
        ctypes.memmove(self.kernarg, struct.pack("<QII", self.out, self.base, self.N), 16)
        ctypes.memset(self.out, 0xEE, 4 * self.N)

    def enqueue(self, slot, gen):
        return self.lib.hs_enqueue(self.ctx, slot, self.kernarg, self.N, -1, 8192 if gen == 3 else 0)

    def exact(self, gen):
        got = struct.unpack(f"<{self.N}I", ctypes.string_at(self.out, 4 * self.N))
        return all(got[i] == expected(gen, i, self.base) for i in range(self.N))

    def dispatch(self, slot, gen, what):
        """One dispatch of `slot` and its sync; the output must be the one of `gen`. -> the packets it queued."""
        self.prepare()
        start = self.written()
        rc = self.enqueue(slot, gen)
        group = [d for d in self.sim.ring_dwords(start, self.written()) if d != 0xFFFF1000]
        rc = rc or self.lib.hs_sync(self.ctx)
        self.need(
            rc == 0 and self.exact(gen), f"{what}: status {rc}, output of generation {gen} exact: {self.exact(gen)}"
        )
        return group

    def stage(self, slot, gen):
        image = self.lib.hs_stage(self.ctx, slot, *self.image[gen])
        self.need(image > 0, f"hs_stage of generation {gen} returned {image}")
        return image

    def quiet(self, call, what):
        """A control operation on a queue that is proved idle: status 0, no packet written, no fence, no wait."""
        before = (self.written(), self.sim.model.fences, self.sim.events.count("doorbell"), len(self.sim.pending))
        rc = call()
        doorbells = self.sim.events.count("doorbell")  # before the kick of written()
        after = (self.written(), self.sim.model.fences, doorbells, len(self.sim.pending))
        self.need(
            rc == 0 and after == before, f"{what}: status {rc}, ring/fences/doorbells/pending {before} -> {after}"
        )

    def finish(self):
        sim = self.sim
        stale = [x for x in sim.model.dispatches if x["stale"]]
        self.need(not stale and not sim.errors and not sim.misaligned, f"stale={len(stale)} errors={sim.errors[:2]}")
        self.need(not check_stream(sim), f"packets: {check_stream(sim)[:2]}")
        return not self.why


def starts_with_system_acquire(group, *, flushed=False):
    """A packet group that begins with the system-scope ACQUIRE_MEM (behind a CS_PARTIAL_FLUSH when `flushed`)."""
    if flushed:
        if group[:2] != [0xC0004600, 0x80000407]:
            return False
        group = group[2:]
    return len(group) >= 8 and not pm4.check_acquire_mem(group[0], group[1:8], pm4.GCR_SYSTEM)


def scenario_round_trips(args, name, **sim_kw):
    """A swap on an idle queue costs no round trip; one with dispatches queued costs one, and proves them retired."""
    s = Swapper(args, **sim_kw)
    sim, lib, ctx, need = s.sim, s.lib, s.ctx, s.need
    need(sim.model.fences == 1, f"hs_seal fenced {sim.model.fences} times (the packets of kfd_init were pending)")
    s.dispatch(0, 0, "golden")

    # 1. idle queue: stage, commit, a commit of another slot right behind it, rollback, quiesce
    g1 = s.stage(0, 1)
    s.quiet(lambda: lib.hs_commit(ctx, 0, g1), "hs_commit on an idle queue")
    g2 = s.stage(1, 2)
    s.quiet(lambda: lib.hs_commit(ctx, 1, g2), "a second hs_commit without a dispatch in between")
    s.quiet(lambda: lib.hs_rollback(ctx, 1), "hs_rollback on an idle queue")
    s.quiet(lambda: lib.hs_quiesce(ctx), "hs_quiesce on an idle queue")
    need(lib.hs_release(ctx, g2) == 0, "the image a rollback on an idle queue unpublished is not releasable")
    fences = sim.model.fences
    group = s.dispatch(0, 1, "first dispatch after the swap")
    need(starts_with_system_acquire(group), f"the dispatch after a swap does not start with the system acquire: "
         f"{[hex(d) for d in group[:8]]}")  # fmt: skip
    need(sim.model.fences == fences + 1, "the dispatch after the swap was fenced more than once")
    s.dispatch(1, 0, "the slot that was rolled back")

    # 2. dispatches queued and not synced: hs_commit fences once, they run the image published when they
    #    were queued, and the image it replaced is releasable when it returns
    g3 = s.stage(0, 3)
    s.prepare()
    ran, fences = len(sim.model.dispatches), sim.model.fences
    need(all(s.enqueue(0, 1) == 0 for _ in range(3)), "hs_enqueue of the three dispatches in flight")
    need(lib.hs_commit(ctx, 0, g3) == 0, "hs_commit with dispatches in flight")
    d = sim.model.dispatches
    need(len(d) == ran + 3 and sim.model.fences == fences + 1 and not sim.pending,
         f"{len(d) - ran} of 3 dispatches ran, {sim.model.fences - fences} fences, {len(sim.pending)} submissions pending")  # fmt: skip
    need(all(x["code_va"] == g1 + 256 for x in d[ran:]) and s.exact(1), "a dispatch in flight did not run generation 1")
    need(lib.hs_release(ctx, g1) == 0, "the replaced image is not releasable after the commit")
    group = s.dispatch(0, 3, "first dispatch after the swap in flight")
    need(starts_with_system_acquire(group) and d[-1]["code_va"] == g3 + 256, "the dispatch after the swap in flight")

    # 3. the same for the rollback of every slot: one store on an idle queue, one fence with dispatches queued
    s.quiet(lambda: lib.hs_rollback_all(ctx), "hs_rollback_all on an idle queue")
    s.dispatch(0, 0, "after hs_rollback_all")
    s.quiet(lambda: lib.hs_commit(ctx, 0, g3), "pointer-only hs_commit of a resident image")
    s.prepare()
    ran, fences = len(d), sim.model.fences
    need(all(s.enqueue(0, 3) == 0 for _ in range(2)), "hs_enqueue of the two dispatches in flight")
    need(lib.hs_rollback_all(ctx) == 0 and sim.model.fences == fences + 1, "hs_rollback_all with dispatches in flight")
    need(len(d) == ran + 2 and all(x["code_va"] == g3 + 256 for x in d[ran:]) and s.exact(3),
         "a dispatch in flight did not run generation 3")  # fmt: skip
    need(lib.hs_release(ctx, g3) == 0, "the image hs_rollback_all unpublished is not releasable after its proof")
    s.dispatch(0, 0, "after hs_rollback_all in flight")

    # 4. a queue that stops answering with dispatches in flight: hs_commit fails, nothing is published
    g1 = s.stage(0, 1)
    s.prepare()
    need(all(s.enqueue(0, 0) == 0 for _ in range(2)), "hs_enqueue before the queue stopped")
    sim.dead_after, ran, polls = len(d), len(d), sim.dead_polls
    need(lib.hs_commit(ctx, 0, g1) == HS_E_DRAIN, "hs_commit succeeded although its fence did not come back")
    need(0 < sim.dead_polls - polls <= 3 and len(d) == ran, "the commit did not wait for exactly one timeout")
    need(lib.hs_release(ctx, g1) == 0, "the image of the failed commit is not a staged image any more")
    sim.dead_after = None
    sim.run_pending()
    need(
        lib.hs_sync(ctx) == 0 and len(d) == ran + 2 and s.exact(0), "the dispatches in flight after the queue came back"
    )
    s.dispatch(0, 0, "the published image after the failed commit")

    # 5. a queue that stops answering while it is idle: hs_commit touches no packet, so it cannot notice;
    #    the first sync behind it does, and the dispatch runs the image it published once the queue
    #    answers again
    g2 = s.stage(0, 2)
    sim.dead_after = len(d)
    s.quiet(lambda: lib.hs_commit(ctx, 0, g2), "hs_commit on an idle queue that stopped answering")
    s.prepare()
    need(
        s.enqueue(0, 2) == 0 and lib.hs_sync(ctx) == HS_E_DRAIN, "the sync behind that commit did not report the queue"
    )
    sim.dead_after = None
    sim.run_pending()
    need(lib.hs_sync(ctx) == 0 and s.exact(2) and d[-1]["code_va"] == g2 + 256, "the dispatch behind that commit")
    ok = s.finish()
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: commit, rollback, rollback of every slot and quiesce on an idle queue "
          f"wrote no packet and waited for nothing; with dispatches in flight each fenced once and those "
          f"dispatches ran the image published when they were queued; a dead queue failed the commit in flight "
          f"(HS_E_DRAIN, nothing published); {len(d)} dispatches, {sim.model.fences} fences {s.why[:3]}")  # fmt: skip
    return ok


def scenario_flush_next(args, name, *, flush=True):
    """Code rewritten while a batch is open: kfd_cache_flush_next orders the system acquire in front of the next
    dispatch, without a fence. Without it (flush=False, the negative control) that dispatch runs stale code.

    The host may rewrite the code here because it saw the dispatch that ran it finish, by its output and
    without a fence; the batch is still open. (Through the hot-swap core the invalidate is only ever ordered
    on a drained queue, where the next dispatch opens a batch and gets the acquire anyway.)
    """
    sim = KfdSim(args.lib, args.objdump, quiet=True)
    lib, why = bind(sim.lib), []
    assert lib.kfd_init() == 0, "kfd_init"
    arena = lib.kfd_alloc(0x40000, ALLOC_GTT_EXEC)
    code, kernarg, out, n = arena, arena + 0x10000, arena + 0x20000, 1000

    def need(cond, what):
        if not cond:
            why.append(what)

    def enqueue(gen):
        threads = (n + 3) // 4 if gen == 2 else n
        block = RESOURCES[gen][3]
        return lib.kfd_enqueue(code, kernarg, (threads + block - 1) // block * block, block, 0, 0)

    def written():
        lib.kfd_kick()
        return sim.published()

    def exact(gen):
        got = struct.unpack(f"<{n}I", ctypes.string_at(out, 4 * n))
        return all(got[i] == expected(gen, i, 0x4400) for i in range(n))

    ctypes.memmove(kernarg, struct.pack("<QII", out, 0x4400, n), 16)
    ctypes.memset(out, 0xEE, 4 * n)
    image = bundle(1)
    ctypes.memmove(code, image + struct.pack("<I", 0xBFB00000) * 64, len(image) + 256)
    # kfd_drain: a fence only when something is not proved yet
    fences = sim.model.fences
    need(lib.kfd_drain() == 0 and sim.model.fences == fences + 1, "kfd_drain did not fence the packets of kfd_init")
    at = written()
    need(lib.kfd_drain() == 0 and sim.model.fences == fences + 1 and written() == at, "kfd_drain fenced an idle queue")
    # a batch is opened with generation 1; the GPU runs it (the kick) and every cache level holds its code
    need(enqueue(1) == 0, "the dispatch that opens the batch")
    start = written()
    need(exact(1) and sim.model.fences == fences + 1, "the first dispatch of the batch did not run at the kick")
    # the same address gets generation 2, and is dispatched again in the same batch, without a barrier
    image = bundle(2)
    ctypes.memmove(code, image + struct.pack("<I", 0xBFB00000) * 64, len(image) + 256)
    ctypes.memset(out, 0xEE, 4 * n)
    lib.kfd_pgm_cache_reset()
    if flush:
        need(lib.kfd_cache_flush_next() == 0, "kfd_cache_flush_next")
    need(enqueue(2) == 0, "the dispatch of the rewritten code")
    middle = written()
    need(enqueue(2) == 0, "a second dispatch of the rewritten code")
    first = [d for d in sim.ring_dwords(start, middle) if d != 0xFFFF1000]
    second = [d for d in sim.ring_dwords(middle, written()) if d != 0xFFFF1000]
    need(starts_with_system_acquire(first, flushed=True) == flush, f"first group: {[hex(d) for d in first[:10]]}")
    need(second[0] not in (0xC0004600, 0xC0065800), "the acquire was queued twice")
    need(sim.model.fences == fences + 1, "kfd_cache_flush_next fenced")
    need(lib.kfd_drain() == 0 and sim.model.fences == fences + 2, "kfd_drain behind dispatches")
    stale = [x for x in sim.model.dispatches if x["stale"]]
    if flush:
        need(
            exact(2) and not stale and not sim.errors and not check_stream(sim), f"stale={len(stale)} {sim.errors[:2]}"
        )
    else:
        need(not exact(2) and (stale or sim.errors), f"the stale code was NOT detected: output exact={exact(2)}")
    ok = not why
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: code rewritten in an open batch "
          + ("ran fresh behind CS_PARTIAL_FLUSH + the system acquire that kfd_cache_flush_next ordered, without a "
             "fence; kfd_drain fenced only what was not proved" if flush else
             f"ran from a stale cache without kfd_cache_flush_next: detected ({len(stale)} stale dispatches, "
             f"{len(sim.errors)} model errors)")
          + f" {why[:3]}")  # fmt: skip
    return ok


def scenario_kprof(args, name, *, lib_path):
    """The dispatch profiler of the runtime (PLASM_KPROF_OUT) inside the ring accounting.

    Every dispatch is followed by a timestamp packet, and the first of a batch is preceded by one,
    over many laps of a ring whose consumer runs only when the host waits. The producer still never
    overwrites a published dword, every dispatch runs once, every packet is a known one, and the
    profile holds one record per dispatch with the clock values in the order of the ring.
    """
    count, path = 2500, "/kprof.out"
    f = Flood(args, lib_path, count, eager=False, environ=f"PLASM_KPROF_OUT={path}".encode() + b"\0")
    sim, lib, rng, why, syncs = f.sim, f.lib, random.Random(125), [], 0

    def need(cond, what):
        if not cond:
            why.append(what)

    need(path in sim.written and not sim.misaligned, f"the profiler did not start cleanly {sim.misaligned}")
    for j in range(count):
        need(f.enqueue(rng.choice((0, 1, 1, 2))) == 0, f"kfd_enqueue {j} was refused")
        if rng.random() < 0.01:
            need(lib.kfd_sync() == 0, "kfd_sync inside the run")
            syncs += 1
        if why:
            break
    need(lib.kfd_sync() == 0, "the last kfd_sync")
    need(not f.wrong(count) and len(sim.model.dispatches) == count, "an output is missing or wrong")
    need(not sim.errors and not sim.pending, f"model errors {sim.errors[:2]}")
    need(f.laps() >= 10 and sim.max_behind <= f.ring - 1, f"{f.laps():.1f} laps, {sim.max_behind} dwords behind")
    need(not check_stream(sim), f"packets: {check_stream(sim)[:2]}")
    # the file: per batch {u32 'KPRO', u32 n, u64 host enter, u64 host done, u64 clock at the start},
    # then n x {u64 kernel descriptor, u32 grid_x, u32 block_x, u64 clock at the end}
    data, at, batches, records, clocks = bytes(sim.written.get(path, b"")), 0, 0, 0, []
    while at + 32 <= len(data):
        magic, n, enter, done, start = struct.unpack_from("<IIQQQ", data, at)
        need(magic == 0x4F52504B and enter <= done and at + 32 + 24 * n <= len(data), f"batch header at {at}")
        if magic != 0x4F52504B:
            break
        clocks.append(start)
        for k in range(n):
            desc, grid, block, end = struct.unpack_from("<QIIQ", data, at + 32 + 24 * k)
            need((desc, grid, block) == (f.code, 32, 32), f"record {records + k}: {desc:#x} {grid} {block}")
            clocks.append(end)
        at, batches, records = at + 32 + 24 * n, batches + 1, records + n
    need(at == len(data) and records == count, f"{records} records in {batches} batches, {len(data) - at} bytes left")
    need(clocks == list(range(1, len(clocks) + 1)), "the clock values are not in the order of the ring")
    need(sim.model.timestamps == count + batches, f"{sim.model.timestamps} timestamp packets")
    # the timestamps went to the profiler's own buffer, and only there
    stamps = {
        b[2] | b[3] << 32 for op, _h, b in sim.model.packets if op == gm.OP_RELEASE_MEM and pm4.is_timestamp(list(b))
    }
    buffers = [bo for bo in sim.bos.values() if bo["va"] <= min(stamps, default=0) < bo["va"] + bo["size"]]
    need(len(buffers) == 1 and max(stamps, default=0) < buffers[0]["va"] + buffers[0]["size"], "timestamp addresses")
    forced = sim.model.fences - syncs - 1
    need(forced >= 5, f"the ring filled up only {forced} times")
    ok = not why
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {count} profiled dispatches over {f.laps():.1f} laps of a {f.ring}-dword "
          f"ring, {records} records in {batches} batches, {sim.model.timestamps} timestamp packets, {forced} fences "
          f"forced by a full ring{'' if ok else ' ' + '; '.join(why[:4])}")  # fmt: skip
    return ok


def e2e(**kw):
    return lambda a, n: scenario_e2e(a, n, **kw)


def refused(**kw):
    return lambda a, n: scenario_refused(a, n, **kw)


DEAD_QUEUE_OUTPUT = ("ABORT the queue stopped answering", "SUMMARY", "FATAL setup failed")
SCENARIOS = {
    "e2e/large-bar": e2e(),
    "e2e/large-bar-lazy": e2e(eager=False),
    "e2e/small-bar": e2e(large_bar=False, placements=1),
    "e2e/old-kernel": e2e(syncobj=False, hdp_page=False, placements=1),
    "e2e/no-readonly-code": e2e(ro_code=False),
    "e2e/writable-code-option": e2e(mode=HT_MODE_RW),
    "e2e/readonly-code-required": e2e(mode=HT_MODE_RO),
    "rewrite": scenario_rewrite,
    "packets/gfx12-fields": scenario_packets,
    # the ring: 512 KiB as shipped (three laps), and the same code with a 16 KiB ring (dozens of laps,
    # every writer of the ring mixed in)
    "ring/multi-wrap": lambda a, n: scenario_ring(a, n, lib_path=a.lib, count=22000, mixed=False),
    "ring/multi-wrap-16k": lambda a, n: scenario_ring(a, n, lib_path=a.ring_lib, count=7000, mixed=True),
    "ring/dead-consumer": lambda a, n: scenario_ring_dead(a, n, lib_path=a.lib),
    "ring/dead-consumer-16k": lambda a, n: scenario_ring_dead(a, n, lib_path=a.ring_lib),
    "ring/late-fence": lambda a, n: scenario_ring_late_fence(a, n, lib_path=a.lib),
    "ring/late-fence-16k": lambda a, n: scenario_ring_late_fence(a, n, lib_path=a.ring_lib),
    "ring/edges": lambda a, n: scenario_ring_edges(a, n, lib_path=a.lib, ring=0x80000 // 4),
    "ring/edges-16k": lambda a, n: scenario_ring_edges(a, n, lib_path=a.ring_lib, ring=0x4000 // 4),
    "ring/dead-consumer-hs-enqueue": lambda a, n: scenario_ring_dead_core(a, n, lib_path=a.ring_lib),
    # the existing engines: kfd_enqueue without a look at its status, kfd_sync at the end of the step
    "engine/lost-dispatch": lambda a, n: scenario_engine_batch(a, n, lib_path=a.lib),
    "engine/lost-dispatch-16k": lambda a, n: scenario_engine_batch(a, n, lib_path=a.ring_lib),
    "swap/round-trips": scenario_round_trips,
    "swap/round-trips-lazy": lambda a, n: scenario_round_trips(a, n, eager=False),
    "swap/round-trips-vram": lambda a, n: scenario_round_trips(a, n, placement=1),
    "runtime/flush-next": scenario_flush_next,
    "runtime/kprof-16k": lambda a, n: scenario_kprof(a, n, lib_path=a.ring_lib),
    "concurrent/dispatch-vs-swap": scenario_concurrent,
    "abi/entry-alignment": scenario_alignment,
    "control/no-icache-invalidate": e2e(expect_fail=True, honour_gli_inv=False),
    "control/no-l1-invalidate": e2e(expect_fail=True, honour_gl1_inv=False),
    "control/no-l2-invalidate": e2e(expect_fail=True, honour_gl2_inv=False),
    "control/no-hdp-flush": e2e(expect_fail=True, honour_hdp=False),
    "control/no-flush-next": lambda a, n: scenario_flush_next(a, n, flush=False),
    # a code region that cannot be allocated is a failed run, never a skipped placement
    "control/no-code-memory-gtt": refused(
        no_code_in=MEM_GTT, want=("FATAL setup failed", "SUMMARY"), absent=("SKIP", "ABORT")
    ),
    "control/no-code-memory-vram": refused(
        no_code_in=MEM_VRAM, want=("FATAL setup failed", "SUMMARY"), absent=("SKIP", "ABORT")
    ),
    # `ro` on a kernel that refuses read-only code mappings: no silent fallback to writable code
    "control/readonly-code-refused": refused(
        ro_code=False, mode=HT_MODE_RO, want=("FATAL setup failed",), absent=("SKIP", "ABORT", "PASS  generation")
    ),
    # a queue that stops answering: one timeout ends the placement and the next placement fails at its first
    # fence (a timeout costs two or three polls of the clock; waiting in every later step would cost dozens).
    # Noticed by the sync of the dispatch behind a commit (after 7 dispatches: hs_commit itself finds the
    # queue proved idle and waits for nothing) and by the sync of a dispatch in front of one (after 6). A
    # commit with dispatches in flight notices it itself: swap/round-trips.
    "control/dead-queue-commit": refused(dead_after=7, max_dead_polls=8, absent=("SKIP",), want=DEAD_QUEUE_OUTPUT),
    "control/dead-queue-dispatch": refused(dead_after=6, max_dead_polls=8, absent=("SKIP",), want=DEAD_QUEUE_OUTPUT),
}
QUICK = ("e2e/large-bar", "e2e/small-bar", "rewrite", "packets/gfx12-fields", "ring/multi-wrap-16k",
         "control/no-icache-invalidate")  # fmt: skip


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--ring-lib", type=Path, required=True, help="the same host code built with a 16 KiB ring")
    ap.add_argument("--objdump", default="/opt/rocm/llvm/bin/llvm-objdump")
    ap.add_argument("--scenario", help="run one scenario in this process")
    ap.add_argument("--loops", type=int, default=130, help="swap-loop iterations (two laps of the 61 staging cells)")
    ap.add_argument("--quick", action="store_true", help="a representative subset")
    ap.add_argument("--verbose", action="store_true", help="show the output of the host under test")
    args = ap.parse_args()
    if args.scenario:
        return 0 if SCENARIOS[args.scenario](args, args.scenario) else 1
    names = QUICK if args.quick else tuple(SCENARIOS)
    print(f"gfx1201 hot-swap, host code against the device model ({len(names)} scenarios, {args.loops} swaps each):")
    failed = 0
    for name in names:  # one process per scenario: the driver maps buffers at fixed addresses
        cmd = [sys.executable, "-B", __file__, "--lib", str(args.lib), "--ring-lib", str(args.ring_lib), "--objdump",
               args.objdump, "--scenario", name, "--loops", str(args.loops)] + (["--verbose"] if args.verbose else [])  # fmt: skip
        failed += subprocess.run(cmd, check=False).returncode != 0
    print(
        f"hot-swap device-model test {'PASS' if not failed else 'FAIL'} ({len(names) - failed}/{len(names)} scenarios)"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
