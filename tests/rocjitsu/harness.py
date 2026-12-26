#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU-executable rocjitsu KFD/AQL kernel test harness for plasm.

Executes real hand-assembled AMDGPU `.bin` kernels (64-byte HSA kernel
descriptor + 256-byte-aligned machine code) on CPU via TheRock's `rocjitsu`
emulator (`mirage run --in-process`), supporting both:
  - `gfx950`  (CDNA4 / MI350X / MI355X, mirage profile `mi350x`)
  - `gfx1250` (CDNA5 / gfx1250,          mirage profile `mi450x`)

Zero GPU hardware or GPU lease required.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLCHAIN_DIR = REPO_ROOT / "toolchain"

ARCH_TO_PROFILE = {
    "gfx950": "mi350x",
    "gfx1250": "mi450x",
}
ARCH_TO_PROFILE["gfx1250-strict"] = ARCH_TO_PROFILE["gfx1250"]

ARCH_TO_GFX_VER = {
    "gfx950": 90500,
    "gfx1250": 120500,
    "gfx1250-strict": 120500,
}

# AMDKFD ioctl command numbers (linux/kfd_ioctl.h)
AMDKFD_IOC_GET_VERSION = 0x80084B01
AMDKFD_IOC_CREATE_QUEUE = 0xC0604B02
AMDKFD_IOC_DESTROY_QUEUE = 0xC0084B03
AMDKFD_IOC_ACQUIRE_VM = 0x40084B15
AMDKFD_IOC_ALLOC_MEMORY_OF_GPU = 0xC0284B16
AMDKFD_IOC_FREE_MEMORY_OF_GPU = 0x40084B17
AMDKFD_IOC_MAP_MEMORY_TO_GPU = 0xC0184B18
AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU = 0xC0184B19

# KFD_IOC_ALLOC_MEM_FLAGS
KFD_MEM_VRAM = 0x00000001
KFD_MEM_GTT = 0x00000002
KFD_MEM_UNCACHED = 0x02000000
KFD_MEM_COHERENT = 0x04000000
KFD_MEM_PUBLIC = 0x20000000
KFD_MEM_EXECUTABLE = 0x40000000
KFD_MEM_WRITABLE = 0x80000000
KFD_ALLOC_GTT_EXEC = (
    KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_COHERENT | KFD_MEM_UNCACHED | KFD_MEM_EXECUTABLE
)

MAP_FIXED = 0x10
MAP_FAILED = 0xFFFFFFFFFFFFFFFF

# AQL packet headers (HSA)
AQL_HDR_KERNEL_DISPATCH_SYS = 0x1502
AQL_PACKET_TYPE_INVALID = 1
AMD_SIGNAL_KIND_USER = 1


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def find_mirage() -> str:
    """Locate the `mirage` CLI binary."""
    m = shutil.which("mirage")
    if m:
        return m
    default = Path(os.environ.get("ROCJITSU_ROOT", "/opt/rocjitsu")) / "bin" / "mirage"
    if default.exists():
        return str(default)
    raise FileNotFoundError("mirage CLI not found. Activate <rocjitsu-venv>/bin/activate first.")


def in_mirage_session() -> bool:
    return bool(os.environ.get("MIRAGE_SESSION"))


def run_under_mirage(
    arch: str,
    cmd: Sequence[str],
    *,
    cpu_thread_budget: int = 2,
    wait_checking: str | None = None,
    exec_mode: str = "functional",
    env: dict | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess:
    """Run a command inside an in-process `mirage` rocjitsu session."""
    if arch not in ARCH_TO_PROFILE:
        raise ValueError(f"Unsupported arch {arch!r}; expected one of {list(ARCH_TO_PROFILE)}")
    profile = ARCH_TO_PROFILE[arch]
    mirage_bin = find_mirage()
    full_cmd = [
        mirage_bin,
        "run",
        "--in-process",
        "--profile",
        profile,
        "--exec-mode",
        exec_mode,
        "--cpu-thread-budget",
        str(cpu_thread_budget),
    ]
    if wait_checking is not None:
        full_cmd.extend(["--wait-checking", wait_checking])
    full_cmd.append("--")
    full_cmd.extend(cmd)
    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    return subprocess.run(full_cmd, env=run_env, check=check)


def assemble_nasm(
    asm_path: str | Path,
    out_bin: str | Path | None = None,
    include_dirs: Sequence[str | Path] | None = None,
    defines: Sequence[str] | None = None,
) -> Path:
    """Assemble a plasm `.asm` kernel into a raw `.bin` file using NASM."""
    asm_path = Path(asm_path).resolve()
    if not asm_path.exists():
        raise FileNotFoundError(f"ASM source not found: {asm_path}")

    if out_bin is None:
        fd, tmp = tempfile.mkstemp(prefix=f"{asm_path.stem}_", suffix=".bin")
        os.close(fd)
        out_path = Path(tmp)
    else:
        out_path = Path(out_bin).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = ["nasm", "-Wall", "-Werror", "-f", "bin"]
    inc_list = [TOOLCHAIN_DIR / "isa", TOOLCHAIN_DIR, asm_path.parent]
    if include_dirs:
        inc_list.extend(Path(d).resolve() for d in include_dirs)
    for inc in inc_list:
        cmd.extend(["-I", str(inc) + "/"])
    if defines:
        for d in defines:
            cmd.append(f"-D{d}")
    cmd.extend([str(asm_path), "-o", str(out_path)])

    r = subprocess.run(cmd, cwd=str(asm_path.parent), capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"NASM failed for {asm_path}:\n{r.stderr}\n{r.stdout}")
    return out_path


def verify_objdump(bin_path: str | Path, arch: str, skip_desc: int = 256) -> None:
    """Verify every instruction in a `.bin` kernel decodes cleanly via llvm-objdump."""
    bin_path = Path(bin_path).resolve()
    objdump = shutil.which("llvm-objdump") or os.path.join(
        os.environ.get("LLVM_BIN", "/opt/rocm/llvm/bin"), "llvm-objdump"
    )
    script = TOOLCHAIN_DIR / "verify" / ("rdna.py" if arch == "gfx950" else "amdgpu.py")
    r = subprocess.run(
        [
            sys.executable,
            str(script),
            "--arch",
            arch,
            "--objdump",
            objdump,
            "--skip-desc",
            str(skip_desc),
            str(bin_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode != 0:
        raise RuntimeError(f"objdump verification failed for {bin_path} ({arch}):\n{r.stderr}\n{r.stdout}")


@dataclass
class GpuBuffer:
    """CPU+GPU coherent buffer mapped at identical CPU/GPU virtual address."""

    va: int
    size: int
    handle: int

    def zero(self) -> None:
        ctypes.memset(self.va, 0, self.size)

    def write_bytes(self, data: bytes, offset: int = 0) -> None:
        if offset + len(data) > self.size:
            raise ValueError(f"Write of {len(data)}B at +{offset} exceeds buffer size {self.size}B")
        ctypes.memmove(self.va + offset, data, len(data))

    def read_bytes(self, length: int | None = None, offset: int = 0) -> bytes:
        n = self.size - offset if length is None else length
        if offset + n > self.size:
            raise ValueError(f"Read of {n}B at +{offset} exceeds buffer size {self.size}B")
        return ctypes.string_at(self.va + offset, n)

    def write_array(self, arr: np.ndarray, offset: int = 0) -> None:
        raw = np.ascontiguousarray(arr).tobytes()
        self.write_bytes(raw, offset=offset)

    def read_array(self, dtype, shape: int | tuple[int, ...], offset: int = 0) -> np.ndarray:
        dt = np.dtype(dtype)
        count = int(np.prod(shape)) if isinstance(shape, tuple) else int(shape)
        raw = self.read_bytes(count * dt.itemsize, offset=offset)
        return np.frombuffer(raw, dtype=dt, count=count).reshape(shape).copy()


class RocjitsuKFD:
    """Minimal pure-Python KFD/AQL driver for executing plasm `.bin` kernels under rocjitsu.

    Must be used inside a `mirage run --in-process` session (where `librocjitsu.so`
    is LD_PRELOADed to interpose `/dev/kfd` and `/dev/dri/renderD*`).
    """

    RING_SIZE = 65536
    RING_PKTS = RING_SIZE // 64
    RING_MASK = RING_PKTS - 1

    def __init__(self, expected_arch: str | None = None, base_va: int = 0x1000000000):
        self.expected_arch = expected_arch
        self._base_va = base_va
        self._va_cursor = base_va
        self._libc = ctypes.CDLL(None, use_errno=True)
        self._setup_libc()

        self.gpu_id: int = 0
        self.gfx_target_version: int = 0
        self.render_minor: int = 0
        self._fd_drm: int = -1
        self._fd_kfd: int = -1
        self._queue_id: int = -1
        self._doorbell_base: int = 0
        self._doorbell_ptr: int = 0
        self._wptr: int = 0
        self._allocs: list[GpuBuffer] = []

        self._buf_ring: GpuBuffer | None = None
        self._buf_ptrs: GpuBuffer | None = None
        self._buf_sig: GpuBuffer | None = None
        self._buf_kernarg: GpuBuffer | None = None

    def _setup_libc(self) -> None:
        self._libc.open.argtypes = [ctypes.c_char_p, ctypes.c_int]
        self._libc.open.restype = ctypes.c_int
        self._libc.read.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
        self._libc.read.restype = ctypes.c_ssize_t
        self._libc.close.argtypes = [ctypes.c_int]
        self._libc.close.restype = ctypes.c_int
        self._libc.ioctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_void_p]
        self._libc.ioctl.restype = ctypes.c_int
        self._libc.mmap.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int64,
        ]
        self._libc.mmap.restype = ctypes.c_uint64
        self._libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self._libc.munmap.restype = ctypes.c_int

    def _read_sysfs(self, path: str, max_bytes: int = 8192) -> str | None:
        fd = self._libc.open(path.encode(), os.O_RDONLY)
        if fd < 0:
            return None
        try:
            buf = (ctypes.c_char * max_bytes)()
            n = self._libc.read(fd, buf, max_bytes - 1)
            if n <= 0:
                return None
            return buf.raw[:n].decode("utf-8", errors="ignore")
        finally:
            self._libc.close(fd)

    def _kfd_ioctl(self, cmd: int, buf) -> None:
        rc = self._libc.ioctl(self._fd_kfd, cmd, buf)
        if rc != 0:
            err = ctypes.get_errno()
            raise OSError(err, f"KFD ioctl {hex(cmd)} failed (rc={rc}, errno={err})")

    def _discover_gpu(self) -> None:
        want_ver = ARCH_TO_GFX_VER.get(self.expected_arch) if self.expected_arch else None
        for node in range(64):
            gid_txt = self._read_sysfs(f"/sys/class/kfd/kfd/topology/nodes/{node}/gpu_id", 64)
            if not gid_txt:
                continue
            gid = int(gid_txt.strip())
            if gid == 0:
                continue
            props = self._read_sysfs(f"/sys/class/kfd/kfd/topology/nodes/{node}/properties", 8192)
            if not props:
                continue
            gfx_ver = 0
            minor = -1
            for line in props.splitlines():
                if line.startswith("gfx_target_version "):
                    gfx_ver = int(line.split()[1])
                elif line.startswith("drm_render_minor "):
                    minor = int(line.split()[1])
            if want_ver is not None and gfx_ver != want_ver:
                continue
            if minor >= 128:
                self.gpu_id = gid
                self.gfx_target_version = gfx_ver
                self.render_minor = minor
                return
        raise RuntimeError(
            f"No simulated KFD GPU found (expected_arch={self.expected_arch}). "
            "Are you running inside `mirage run --in-process`?"
        )

    def open(self) -> RocjitsuKFD:
        self._discover_gpu()

        self._fd_drm = self._libc.open(f"/dev/dri/renderD{self.render_minor}".encode(), os.O_RDWR | os.O_CLOEXEC)
        if self._fd_drm < 0:
            err = ctypes.get_errno()
            raise OSError(err, f"Failed to open /dev/dri/renderD{self.render_minor}")

        self._fd_kfd = self._libc.open(b"/dev/kfd", os.O_RDWR | os.O_CLOEXEC)
        if self._fd_kfd < 0:
            err = ctypes.get_errno()
            raise OSError(err, "Failed to open /dev/kfd")

        avm = (ctypes.c_ubyte * 8)()
        struct.pack_into("<II", avm, 0, self._fd_drm, self.gpu_id)
        self._kfd_ioctl(AMDKFD_IOC_ACQUIRE_VM, avm)

        # Allocate internal AQL queue structures
        self._buf_ring = self.alloc(self.RING_SIZE, align=0x10000, zero=True)
        self._buf_ptrs = self.alloc(4096, align=0x10000, zero=True)
        self._buf_sig = self.alloc(4096, align=0x10000, zero=True)
        self._buf_kernarg = self.alloc(65536, align=0x10000, zero=True)

        # Initialize all AQL ring packet headers to HSA_PACKET_TYPE_INVALID (1)
        for i in range(self.RING_PKTS):
            ctypes.c_uint16.from_address(self._buf_ring.va + i * 64).value = AQL_PACKET_TYPE_INVALID

        # Initialize amd_queue_t
        ptrs = self._buf_ptrs.va
        ctypes.c_uint32.from_address(ptrs + 0).value = 0  # HSA_QUEUE_TYPE_MULTIPLE
        ctypes.c_uint32.from_address(ptrs + 4).value = 3  # KERNEL_DISPATCH | AGENT_DISPATCH
        ctypes.c_uint64.from_address(ptrs + 8).value = self._buf_ring.va
        ctypes.c_uint32.from_address(ptrs + 24).value = self.RING_PKTS
        ctypes.c_uint32.from_address(ptrs + 136).value = 128  # read_dispatch_id offset
        ctypes.c_uint32.from_address(ptrs + 180).value = 2  # AMD_QUEUE_PROPERTIES_IS_PTR64

        # Create AQL compute queue
        qbuf = (ctypes.c_ubyte * 96)()
        struct.pack_into(
            "<QQQQIIIIIIQQQII",
            qbuf,
            0,
            self._buf_ring.va,
            ptrs + 56,  # write_dispatch_id
            ptrs + 128,  # read_dispatch_id
            0,  # doorbell_offset (out)
            self.RING_SIZE,
            self.gpu_id,
            2,  # KFD_QUEUE_TYPE_COMPUTE_AQL
            100,  # queue_percentage
            7,  # queue_priority
            0,  # queue_id (out)
            0,
            0,
            0,
            0,
            0,
        )
        self._kfd_ioctl(AMDKFD_IOC_CREATE_QUEUE, qbuf)
        doorbell_off = struct.unpack_from("<Q", qbuf, 24)[0]
        self._queue_id = struct.unpack_from("<I", qbuf, 52)[0]

        db_page = doorbell_off & ~0x1FFF
        db_in = doorbell_off & 0x1FFF
        self._doorbell_base = self._libc.mmap(
            0, 8192, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, self._fd_kfd, db_page
        )
        if self._doorbell_base == MAP_FAILED:
            err = ctypes.get_errno()
            raise OSError(err, "Failed to mmap KFD doorbell")
        self._doorbell_ptr = self._doorbell_base + db_in
        self._wptr = 0
        return self

    def close(self) -> None:
        if self._queue_id >= 0 and self._fd_kfd >= 0:
            try:
                dq = (ctypes.c_ubyte * 8)()
                struct.pack_into("<I", dq, 0, self._queue_id)
                self._kfd_ioctl(AMDKFD_IOC_DESTROY_QUEUE, dq)
            except OSError:
                pass
            self._queue_id = -1

        if self._doorbell_base and self._doorbell_base != MAP_FAILED:
            self._libc.munmap(self._doorbell_base, 8192)
            self._doorbell_base = 0
            self._doorbell_ptr = 0

        for buf in reversed(self._allocs):
            if self._fd_kfd >= 0:
                try:
                    ubuf = (ctypes.c_ubyte * 24)()
                    garr = (ctypes.c_uint32 * 1)(self.gpu_id)
                    struct.pack_into("<QQII", ubuf, 0, buf.handle, ctypes.addressof(garr), 1, 0)
                    self._kfd_ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, ubuf)
                except OSError:
                    pass
            self._libc.munmap(buf.va, buf.size)
            if self._fd_kfd >= 0:
                try:
                    fbuf = (ctypes.c_ubyte * 8)()
                    struct.pack_into("<Q", fbuf, 0, buf.handle)
                    self._kfd_ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, fbuf)
                except OSError:
                    pass
        self._allocs.clear()

        if self._fd_kfd >= 0:
            self._libc.close(self._fd_kfd)
            self._fd_kfd = -1
        if self._fd_drm >= 0:
            self._libc.close(self._fd_drm)
            self._fd_drm = -1

    def __enter__(self) -> RocjitsuKFD:  # noqa: PYI034 - not subclassed
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def alloc(
        self,
        nbytes: int,
        *,
        align: int = 4096,
        flags: int = KFD_ALLOC_GTT_EXEC,
        zero: bool = True,
    ) -> GpuBuffer:
        """Allocate CPU+GPU coherent memory at an identical virtual address."""
        size = _align_up(max(nbytes, 4096), 4096)
        va = _align_up(self._va_cursor, max(align, 4096))
        self._va_cursor = va + _align_up(size, 0x10000)

        abuf = (ctypes.c_ubyte * 40)()
        struct.pack_into("<QQQQII", abuf, 0, va, size, 0, 0, self.gpu_id, flags)
        self._kfd_ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, abuf)
        _, _, handle, mmap_off, _, _ = struct.unpack_from("<QQQQII", abuf, 0)

        mapped = self._libc.mmap(
            va,
            size,
            mmap.PROT_READ | mmap.PROT_WRITE,
            mmap.MAP_SHARED | MAP_FIXED,
            self._fd_drm,
            mmap_off,
        )
        if mapped != va:
            err = ctypes.get_errno()
            raise OSError(err, f"mmap failed at {hex(va)}: got {hex(mapped)}, errno={err}")

        mbuf = (ctypes.c_ubyte * 24)()
        garr = (ctypes.c_uint32 * 1)(self.gpu_id)
        struct.pack_into("<QQII", mbuf, 0, handle, ctypes.addressof(garr), 1, 0)
        self._kfd_ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, mbuf)

        gbuf = GpuBuffer(va=va, size=size, handle=handle)
        if zero:
            gbuf.zero()
        self._allocs.append(gbuf)
        return gbuf

    def load_kernel(self, bin_path_or_bytes: str | Path | bytes) -> GpuBuffer:
        """Load a raw plasm `.bin` kernel (descriptor + code) into executable GPU memory."""
        data = (
            bin_path_or_bytes
            if isinstance(bin_path_or_bytes, (bytes, bytearray))
            else Path(bin_path_or_bytes).read_bytes()
        )
        buf = self.alloc(len(data), align=4096, zero=True)
        buf.write_bytes(bytes(data))
        return buf

    def dispatch(
        self,
        kernel: GpuBuffer | int,
        kernarg_bytes: bytes,
        *,
        grid_x: int,
        block_x: int,
        grid_y: int = 1,
        grid_z: int = 1,
        block_y: int = 1,
        block_z: int = 1,
        lds_bytes: int = 0,
        private_bytes: int = 0,
        timeout_s: float = 30.0,
    ) -> float:
        """Dispatch one AQL kernel packet and wait for completion. Returns elapsed ms."""
        kernel_va = kernel.va if isinstance(kernel, GpuBuffer) else int(kernel)
        assert self._buf_kernarg is not None
        assert self._buf_sig is not None
        assert self._buf_ring is not None
        assert self._buf_ptrs is not None

        if len(kernarg_bytes) > self._buf_kernarg.size:
            raise ValueError(f"kernarg ({len(kernarg_bytes)}B) exceeds {self._buf_kernarg.size}B")
        self._buf_kernarg.zero()
        if kernarg_bytes:
            self._buf_kernarg.write_bytes(kernarg_bytes)

        # Reset completion signal (amd_signal_t: kind=1, value=1)
        sig_va = self._buf_sig.va
        ctypes.memset(sig_va, 0, 64)
        ctypes.c_int64.from_address(sig_va + 0).value = AMD_SIGNAL_KIND_USER
        ctypes.c_int64.from_address(sig_va + 8).value = 1

        dims = 3 if (grid_z > 1 or block_z > 1) else (2 if (grid_y > 1 or block_y > 1) else 1)
        slot = self._wptr & self.RING_MASK
        slot_va = self._buf_ring.va + slot * 64

        pkt = struct.pack(
            "<HHHHHHIIIIIQQQQ",
            AQL_HDR_KERNEL_DISPATCH_SYS,
            dims,
            block_x,
            block_y,
            block_z,
            0,
            grid_x,
            grid_y,
            grid_z,
            private_bytes,
            lds_bytes,
            kernel_va,
            self._buf_kernarg.va,
            0,
            sig_va,
        )
        # Write payload first, then header+setup last
        ctypes.memmove(slot_va + 4, pkt[4:], 60)
        ctypes.c_uint32.from_address(slot_va).value = struct.unpack_from("<I", pkt, 0)[0]

        pkt_idx = self._wptr
        self._wptr += 1
        ctypes.c_uint64.from_address(self._buf_ptrs.va + 56).value = self._wptr
        ctypes.c_uint64.from_address(self._doorbell_ptr).value = pkt_idx

        t0 = time.monotonic()
        while ctypes.c_int64.from_address(sig_va + 8).value != 0:
            if time.monotonic() - t0 > timeout_s:
                rptr = ctypes.c_uint64.from_address(self._buf_ptrs.va + 128).value
                sval = ctypes.c_int64.from_address(sig_va + 8).value
                raise TimeoutError(
                    f"rocjitsu dispatch timed out after {timeout_s}s (wptr={self._wptr}, rptr={rptr}, signal={sval})"
                )
            time.sleep(0.0005)
        return (time.monotonic() - t0) * 1000.0
