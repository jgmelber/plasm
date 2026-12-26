# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gfx12_model.py - a pessimistic CPU model of a gfx1201 compute queue, for tests without a GPU.

It executes the PM4 stream a host driver queues (SET_SH_REG, ACQUIRE_MEM, DISPATCH_DIRECT,
RELEASE_MEM, ...) and interprets the dispatched kernels from their machine code, decoded with
llvm-objdump. Where real hardware may or may not show a host bug, the model always shows it:

  * instruction caches: code bytes are cached per page at first fetch, in the instruction cache
    and in the L1 and L2 behind it, and each level keeps them until an ACQUIRE_MEM names that
    level (GLI_INV, GL1_INV, GL2_INV): an instruction cache that was invalidated refills from a
    stale L1, an L1 from a stale L2. Rewriting code without all three runs the old code. A
    RELEASE_MEM fence invalidates nothing
  * host data path: CPU writes to BAR-mapped VRAM reach the GPU only at an HDP flush
  * command-processor registers keep their value until programmed again, and a dispatch
    with a register that was never programmed is an error
  * register and LDS use beyond what RSRC1 / RSRC2 allocate is an error
  * page permissions: fetch needs execute, stores need write, everything needs a mapping
  * a queued PM4 packet that changes before it is executed is an error
  * a packet whose length does not fit its opcode is an error

Only the instructions the test kernels use are implemented; anything else raises ModelError,
so a kernel is never silently mis-executed. This is a test fixture, not an emulator of Navi 48.
"""

import re
import struct
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

M32 = 0xFFFFFFFF
PAGE = 4096

# SET_SH_REG offsets (relative to 0x2C00)
SH_START_X = 0x204
SH_NUM_THREAD_X = 0x207
SH_PGM_LO = 0x20C
SH_PGM_HI = 0x20D
SH_PGM_RSRC1 = 0x212
SH_PGM_RSRC2 = 0x213
SH_RESOURCE_LIMITS = 0x215
SH_TMPRING_SIZE = 0x218
SH_RESTART_X = 0x21B
SH_PGM_RSRC3 = 0x228
SH_USER_DATA_0 = 0x240
PER_KERNEL_REGS = (SH_PGM_LO, SH_PGM_HI, SH_PGM_RSRC1, SH_PGM_RSRC2, SH_PGM_RSRC3, SH_NUM_THREAD_X, SH_USER_DATA_0)

OP_NOP, OP_DISPATCH_DIRECT, OP_WRITE_DATA, OP_EVENT_WRITE = 0x10, 0x15, 0x37, 0x46
OP_RELEASE_MEM, OP_ACQUIRE_MEM, OP_SET_SH_REG = 0x49, 0x58, 0x76

GCR_GLI_INV = 0x3  # field [1:0]; 1 = the whole instruction cache
GCR_GLI_ALL = 0x1
GCR_GL1_INV = 1 << 9
GCR_GL2_INV = 1 << 14
# body dwords (after the header) of the packets with a fixed shape
PACKET_BODY = {OP_ACQUIRE_MEM: 7, OP_RELEASE_MEM: 7, OP_DISPATCH_DIRECT: 4, OP_EVENT_WRITE: 1}
TRACED = (OP_ACQUIRE_MEM, OP_RELEASE_MEM, OP_EVENT_WRITE, OP_WRITE_DATA, OP_DISPATCH_DIRECT)

INSN_RE = re.compile(r"^\s*(?P<text>\S.*?)\s*//\s*(?P<off>[0-9A-Fa-f]+):\s*(?P<words>[0-9A-Fa-f ]+?)(\s*<.*>)?\s*$")


class ModelError(Exception):
    """The model cannot continue (unknown packet or instruction, unmapped access, ...)."""


class Region:
    """A range of GPU address space backed by host memory.

    backing   object with buffer-style slicing (mmap, bytearray, ctypes array view)
    hdp       True: the GPU sees `shadow`, which follows the backing only at an HDP flush
    """

    def __init__(self, va, size, backing, offset=0, *, readable=True, writable=True, executable=False, hdp=False,
                 name=""):  # fmt: skip
        self.va, self.size, self.backing, self.offset = va, size, backing, offset
        self.readable, self.writable, self.executable, self.hdp, self.name = readable, writable, executable, hdp, name
        self.shadow = bytearray(self.host_bytes(0, size)) if hdp else None

    def host_bytes(self, off, n):
        return bytes(self.backing[self.offset + off : self.offset + off + n])

    def gpu_read(self, off, n):
        if self.hdp:
            return bytes(self.shadow[off : off + n])
        return self.host_bytes(off, n)

    def gpu_write(self, off, data):
        self.backing[self.offset + off : self.offset + off + len(data)] = data
        if self.hdp:
            self.shadow[off : off + len(data)] = data

    def hdp_flush(self):
        if self.hdp:
            self.shadow[:] = self.host_bytes(0, self.size)


class Memory:
    """GPU address space as a list of regions (the Linux KFD view: one region per buffer object)."""

    def __init__(self):
        self.regions = []

    def add(self, region):
        for r in self.regions:
            if region.va < r.va + r.size and r.va < region.va + region.size:
                raise ModelError(f"GPU address range 0x{region.va:x}+0x{region.size:x} overlaps {r.name}")
        self.regions.append(region)
        return region

    def lookup(self, va, n, need):
        for r in self.regions:
            if r.va <= va and va + n <= r.va + r.size:
                if need == "x" and not r.executable:
                    raise ModelError(f"instruction fetch from non-executable memory 0x{va:x} ({r.name})")
                if need == "w" and not r.writable:
                    raise ModelError(f"GPU store to memory without write permission 0x{va:x} ({r.name})")
                if not r.readable:
                    raise ModelError(f"GPU access to unreadable memory 0x{va:x} ({r.name})")
                return r, va - r.va
        raise ModelError(f"GPU access to unmapped address 0x{va:x} (+{n})")

    def read(self, va, n, need="r"):
        r, off = self.lookup(va, n, need)
        return r.gpu_read(off, n)

    def write(self, va, data):
        r, off = self.lookup(va, len(data), "w")
        r.gpu_write(off, data)

    def host_view(self, va, n):
        """What the CPU mapping holds right now (the model's view of a host write, flushed or not)."""
        for r in self.regions:
            if r.va <= va and va + n <= r.va + r.size:
                return r.host_bytes(va - r.va, n)
        raise ModelError(f"unmapped address 0x{va:x}")

    def hdp_flush(self):
        for r in self.regions:
            r.hdp_flush()


class Decoder:
    """Machine code -> instruction list, through llvm-objdump (cached by content)."""

    def __init__(self, objdump, wrap_elf, mcpu="gfx1201"):
        self.objdump, self.wrap_elf, self.mcpu, self.cache = objdump, wrap_elf, mcpu, {}

    def decode(self, code):
        if code in self.cache:
            return self.cache[code]
        with tempfile.NamedTemporaryFile(suffix=".o", delete=False) as tf:
            tf.write(self.wrap_elf(code, "k", self.mcpu))
            tmp = Path(tf.name)
        try:
            out = subprocess.check_output([self.objdump, "-d", f"--mcpu={self.mcpu}", str(tmp)], text=True)
        finally:
            tmp.unlink(missing_ok=True)
        insns = {}
        for ln in out.splitlines():
            m = INSN_RE.match(ln)
            if m:
                text = m.group("text")
                insns[int(m.group("off"), 16)] = (text.split()[0], _split_operands(text), len(m.group("words").split()))
        self.cache[code] = insns
        return insns


def _split_operands(text):
    parts = text.split(None, 1)
    if len(parts) == 1:
        return []
    ops = []
    for chunk in parts[1].split(","):
        chunk = chunk.strip()
        if " offset:" in chunk or chunk.startswith("offset:"):
            head, _, tail = chunk.partition("offset:")
            if head.strip():
                ops.append(head.strip())
            ops.append("offset:" + tail.strip())
        elif chunk:
            ops.append(chunk)
    return ops


class Wave:
    """One wave32: 32 lanes, its own VGPRs and SGPRs; LDS is shared by the workgroup."""

    def __init__(self, model, lanes, first_tid, wg_id, user_sgprs, code_va, insns, vgprs, lds, code_bytes):
        self.model, self.insns, self.code_va, self.lds, self.code_bytes = model, insns, code_va, lds, code_bytes
        self.vgprs_allocated = vgprs
        self.v = {}
        self.s = {i: val for i, val in enumerate(user_sgprs)}
        self.s["ttmp9"] = wg_id
        self.exec = (1 << lanes) - 1
        self.vcc = 0
        self.scc = 0
        self.pc = 0
        self.v[0] = [(first_tid + lane) & M32 if lane < lanes else 0 for lane in range(32)]

    # --- operands ---------------------------------------------------------------------------------
    def vreg(self, idx, write=False):
        if idx >= self.vgprs_allocated:
            raise ModelError(f"v{idx} used, RSRC1 allocates {self.vgprs_allocated} VGPRs (stale or wrong RSRC1)")
        if idx not in self.v:
            if not write:
                raise ModelError(f"v{idx} read before it was written")
            self.v[idx] = [0] * 32
        return self.v[idx]

    def sread(self, name):
        if name == "vcc_lo":
            return self.vcc
        if name == "exec_lo":
            return self.exec
        if name in ("ttmp9",):
            return self.s[name]
        if name == "null":
            return 0
        m = re.fullmatch(r"s(\d+)", name)
        if m:
            idx = int(m.group(1))
            if idx not in self.s:
                raise ModelError(f"s{idx} read before it was written")
            return self.s[idx]
        return _imm(name)

    def swrite(self, name, val):
        val &= M32
        if name == "vcc_lo":
            self.vcc = val
        elif name == "exec_lo":
            self.exec = val
        elif name == "null":
            pass
        else:
            m = re.fullmatch(r"s(\d+)", name)
            if not m:
                raise ModelError(f"cannot write scalar operand `{name}`")
            self.s[int(m.group(1))] = val

    def spair(self, name):
        m = re.fullmatch(r"s\[(\d+):(\d+)\]", name)
        if not m:
            raise ModelError(f"expected an SGPR pair, got `{name}`")
        lo = int(m.group(1))
        return self.sread(f"s{lo}") | (self.sread(f"s{lo + 1}") << 32)

    def vsrc(self, name):
        """Per-lane values of a vector-instruction source operand (VGPR, SGPR or constant)."""
        m = re.fullmatch(r"v(\d+)", name)
        if m:
            return self.vreg(int(m.group(1)))
        return [self.sread(name)] * 32

    def vdst(self, name, values):
        m = re.fullmatch(r"v(\d+)", name)
        if not m:
            raise ModelError(f"expected a VGPR destination, got `{name}`")
        reg = self.vreg(int(m.group(1)), write=True)
        for lane in range(32):
            if self.exec >> lane & 1:
                reg[lane] = values[lane] & M32

    # --- execution ------------------------------------------------------------------------------------
    def run(self):
        """Generator: yields at every workgroup barrier, returns at s_endpgm."""
        steps = 0
        while True:
            if self.pc not in self.insns:
                raise ModelError(f"execution left the decoded code at +0x{self.pc:x}")
            op, ops, ndw = self.insns[self.pc]
            nxt = self.pc + 4 * ndw
            steps += 1
            if steps > 200000:
                raise ModelError("kernel does not terminate")
            base = op[:-4] if op.endswith(("_e32", "_e64")) else op
            if base == "s_endpgm":
                return
            if base in ("s_nop", "s_wait_kmcnt", "s_wait_loadcnt", "s_wait_storecnt", "s_wait_dscnt", "s_wait_alu",
                        "s_delay_alu", "s_barrier_signal", "s_wait_loadcnt_dscnt", "s_wait_storecnt_dscnt"):  # fmt: skip
                pass
            elif base == "s_barrier_wait":
                self.pc = nxt
                yield
                continue
            elif base in ("s_branch", "s_cbranch_scc0", "s_cbranch_scc1", "s_cbranch_vccz", "s_cbranch_vccnz",
                          "s_cbranch_execz", "s_cbranch_execnz"):  # fmt: skip
                (word,) = struct.unpack_from("<I", self.code_bytes, self.pc)
                simm = word & 0xFFFF
                target = self.pc + 4 + 4 * (simm - 0x10000 if simm & 0x8000 else simm)
                taken = {
                    "s_branch": True, "s_cbranch_scc0": not self.scc, "s_cbranch_scc1": bool(self.scc),
                    "s_cbranch_vccz": self.vcc == 0, "s_cbranch_vccnz": self.vcc != 0,
                    "s_cbranch_execz": self.exec == 0, "s_cbranch_execnz": self.exec != 0,
                }[base]  # fmt: skip
                if taken:
                    nxt = target
            elif base == "s_mov_b32":
                self.swrite(ops[0], self.sread(ops[1]))
            elif base in _SOP2:
                a, b = self.sread(ops[1]), self.sread(ops[2])
                res, scc = _SOP2[base](a, b, self.scc)
                self.swrite(ops[0], res)
                self.scc = scc
            elif base in _SOPC:
                self.scc = int(_SOPC[base](self.sread(ops[0]), self.sread(ops[1])))
            elif base == "s_and_saveexec_b32":
                old = self.exec
                self.exec = self.sread(ops[1]) & old
                self.swrite(ops[0], old)
                self.scc = int(self.exec != 0)
            elif base in ("s_load_b32", "s_load_b64", "s_load_b96", "s_load_b128", "s_load_b256"):
                n = int(base.split("_b")[1]) // 32
                first = int(re.match(r"s\[?(\d+)", ops[0]).group(1))
                addr = self.spair(ops[1]) + _imm(ops[2])
                data = struct.unpack(f"<{n}I", self.model.mem.read(addr, 4 * n))
                for i, val in enumerate(data):
                    self.s[first + i] = val
            elif base == "v_mov_b32":
                self.vdst(ops[0], self.vsrc(ops[1]))
            elif base in _VOP2:
                a, b = self.vsrc(ops[1]), self.vsrc(ops[2])
                self.vdst(ops[0], [_VOP2[base](a[i], b[i]) for i in range(32)])
            elif base == "v_mad_u32_u24":
                a, b, c = self.vsrc(ops[1]), self.vsrc(ops[2]), self.vsrc(ops[3])
                self.vdst(ops[0], [(a[i] & 0xFFFFFF) * (b[i] & 0xFFFFFF) + c[i] for i in range(32)])
            elif base in _VCMP:
                a, b = self.vsrc(ops[1]), self.vsrc(ops[2])
                mask = 0
                for lane in range(32):
                    if self.exec >> lane & 1 and _VCMP[base](a[lane], b[lane]):
                        mask |= 1 << lane
                self.swrite(ops[0], mask)
            elif base in ("ds_store_b32", "ds_load_b32"):
                off = _imm(ops[2].split(":")[1]) if len(ops) > 2 else 0
                addr_reg = self.vsrc(ops[0] if base == "ds_store_b32" else ops[1])
                if base == "ds_store_b32":
                    data = self.vsrc(ops[1])
                    for lane in range(32):
                        if self.exec >> lane & 1:
                            self.lds_access(addr_reg[lane] + off)
                            struct.pack_into("<I", self.lds, addr_reg[lane] + off, data[lane])
                else:
                    vals = [0] * 32
                    for lane in range(32):
                        if self.exec >> lane & 1:
                            self.lds_access(addr_reg[lane] + off)
                            (vals[lane],) = struct.unpack_from("<I", self.lds, addr_reg[lane] + off)
                    self.vdst(ops[0], vals)
            elif base in ("global_store_b32", "global_load_b32"):
                extra = [o for o in ops[2:] if o.startswith("offset:")]
                off = _imm(extra[0].split(":")[1]) if extra else 0
                saddr = [o for o in ops[2:] if o.startswith("s[")]
                sbase = self.spair(saddr[0]) if saddr else 0
                if base == "global_store_b32":
                    vaddr, data = self.vsrc(ops[0]), self.vsrc(ops[1])
                    for lane in range(32):
                        if self.exec >> lane & 1:
                            self.model.mem.write(sbase + vaddr[lane] + off, struct.pack("<I", data[lane]))
                else:
                    vaddr, vals = self.vsrc(ops[1]), [0] * 32
                    for lane in range(32):
                        if self.exec >> lane & 1:
                            (vals[lane],) = struct.unpack("<I", self.model.mem.read(sbase + vaddr[lane] + off, 4))
                    self.vdst(ops[0], vals)
            else:
                raise ModelError(f"instruction `{op}` at +0x{self.pc:x} is not modelled")
            self.pc = nxt

    def lds_access(self, off):
        if off + 4 > len(self.lds):
            raise ModelError(f"LDS access at byte {off}, RSRC2 allocates {len(self.lds)} bytes (stale or wrong RSRC2)")


def _imm(text):
    try:
        return int(text, 0) & M32
    except ValueError as exc:
        raise ModelError(f"operand `{text}` is not modelled") from exc


_SOP2 = {
    "s_lshl_b32": lambda a, b, c: ((a << (b & 31)) & M32, int((a << (b & 31)) & M32 != 0)),
    "s_lshr_b32": lambda a, b, c: (a >> (b & 31), int(a >> (b & 31) != 0)),
    "s_add_co_u32": lambda a, b, c: ((a + b) & M32, int(a + b > M32)),
    "s_sub_co_u32": lambda a, b, c: ((a - b) & M32, int(b > a)),
    "s_add_co_ci_u32": lambda a, b, c: ((a + b + c) & M32, int(a + b + c > M32)),
    "s_and_b32": lambda a, b, c: (a & b, int(a & b != 0)),
    "s_or_b32": lambda a, b, c: (a | b, int(a | b != 0)),
    "s_xor_b32": lambda a, b, c: (a ^ b, int(a ^ b != 0)),
    "s_mul_i32": lambda a, b, c: ((a * b) & M32, c),
}
_SOPC = {
    "s_cmp_eq_u32": lambda a, b: a == b,
    "s_cmp_lg_u32": lambda a, b: a != b,
    "s_cmp_lt_u32": lambda a, b: a < b,
    "s_cmp_ge_u32": lambda a, b: a >= b,
    "s_cmp_gt_u32": lambda a, b: a > b,
    "s_cmp_le_u32": lambda a, b: a <= b,
}
_VOP2 = {
    "v_add_nc_u32": lambda a, b: a + b,
    "v_sub_nc_u32": lambda a, b: a - b,
    "v_xor_b32": lambda a, b: a ^ b,
    "v_and_b32": lambda a, b: a & b,
    "v_or_b32": lambda a, b: a | b,
    "v_lshlrev_b32": lambda a, b: b << (a & 31),
    "v_lshrrev_b32": lambda a, b: b >> (a & 31),
    "v_mul_lo_u32": lambda a, b: a * b,
}
_VCMP = {
    "v_cmp_gt_u32": lambda a, b: a > b,
    "v_cmp_lt_u32": lambda a, b: a < b,
    "v_cmp_ge_u32": lambda a, b: a >= b,
    "v_cmp_le_u32": lambda a, b: a <= b,
    "v_cmp_eq_u32": lambda a, b: a == b,
    "v_cmp_ne_u32": lambda a, b: a != b,
}


class Gfx12Model:
    """Command processor + shader model. Feed it PM4 dwords with run_pm4()."""

    def __init__(self, mem, objdump, wrap_elf, *, honour_gli_inv=True, honour_gl1_inv=True, honour_gl2_inv=True,
                 code_window=2 * PAGE):  # fmt: skip
        self.mem, self.decoder = mem, Decoder(objdump, wrap_elf)
        self.honour = {"gli": honour_gli_inv, "gl1": honour_gl1_inv, "gl2": honour_gl2_inv}
        self.code_window = code_window
        self.regs = {}
        self.programmed = set()  # SH registers written since the last fence
        self.gli, self.gl1, self.gl2 = {}, {}, {}  # code pages held by the instruction cache, L1 and L2
        self.stats = Counter()
        self.dispatches = []  # one record per DISPATCH_DIRECT
        self.packets = []  # (opcode, header, body) of every ACQUIRE_MEM, RELEASE_MEM, EVENT_WRITE, WRITE_DATA, dispatch
        self.fences = 0
        self.clock, self.timestamps = 0, 0  # the GPU clock a timestamp packet stores, and how many did

    # --- PM4 ------------------------------------------------------------------------------------------------
    def run_pm4(self, dwords):
        i, n = 0, len(dwords)
        while i < n:
            hdr = dwords[i]
            ptype = hdr >> 30
            if ptype == 2:  # filler
                i += 1
                continue
            if ptype != 3:
                raise ModelError(f"PM4 type-{ptype} packet 0x{hdr:08x} at dword {i}")
            opcode, count = (hdr >> 8) & 0xFF, (hdr >> 16) & 0x3FFF
            if opcode == OP_NOP and count == 0x3FFF:  # one-dword NOP
                i += 1
                continue
            body = dwords[i + 1 : i + 2 + count]
            if len(body) != count + 1:
                raise ModelError(f"PM4 packet 0x{hdr:08x} at dword {i} runs past the published write pointer")
            self.packet(opcode, body, hdr)
            i += 2 + count

    def packet(self, opcode, body, hdr):
        self.stats[f"pm4_0x{opcode:02x}"] += 1
        if opcode in PACKET_BODY and len(body) != PACKET_BODY[opcode]:
            raise ModelError(
                f"PM4 packet 0x{hdr:08x}: {len(body)} body dwords, opcode 0x{opcode:02x} has {PACKET_BODY[opcode]}"
            )
        if opcode in TRACED:
            self.packets.append((opcode, hdr, tuple(body)))
        if opcode == OP_NOP or opcode == OP_EVENT_WRITE:
            return
        if opcode == OP_SET_SH_REG:
            for k, val in enumerate(body[1:]):
                self.regs[body[0] + k] = val
                self.programmed.add(body[0] + k)
            return
        if opcode == OP_ACQUIRE_MEM:
            gcr = body[6]
            if gcr & GCR_GLI_INV == GCR_GLI_ALL and self.honour["gli"]:
                self.gli.clear()
                self.stats["icache_invalidate"] += 1
            if gcr & GCR_GL1_INV and self.honour["gl1"]:
                self.gl1.clear()
            if gcr & GCR_GL2_INV and self.honour["gl2"]:
                self.gl2.clear()
            return
        if opcode == OP_RELEASE_MEM:
            addr = body[2] | (body[3] << 32)
            if (body[1] >> 29) & 7 == 3:  # the 64-bit GPU clock: a timestamp, not a fence
                self.clock += 1
                self.mem.write(addr, struct.pack("<Q", self.clock))
                self.timestamps += 1
                return
            if (body[1] >> 29) & 7 != 2:
                raise ModelError(f"RELEASE_MEM data_sel {(body[1] >> 29) & 7} is not modelled")
            self.mem.write(addr, struct.pack("<II", body[4], body[5]))
            self.fences += 1
            self.programmed = set()
            return
        if opcode == OP_WRITE_DATA:
            addr = body[1] | (body[2] << 32)
            self.mem.write(addr, struct.pack(f"<{len(body) - 3}I", *body[3:]))
            return
        if opcode == OP_DISPATCH_DIRECT:
            self.dispatch(*body[:4])
            return
        raise ModelError(f"PM4 opcode 0x{opcode:02x} (header 0x{hdr:08x}) is not modelled")

    # --- dispatch ---------------------------------------------------------------------------------------------
    def fetch(self, va, n):
        """Instruction bytes through the (deliberately sticky) instruction cache, L1 and L2."""
        out = b""
        page = va & -PAGE
        while page < va + n:
            if page not in self.gli:
                if page not in self.gl1:
                    if page not in self.gl2:
                        self.gl2[page] = self.mem.read(page, PAGE, "x")
                        self.stats["icache_fill"] += 1
                    self.gl1[page] = self.gl2[page]
                self.gli[page] = self.gl1[page]
            out += self.gli[page]
            page += PAGE
        return out[va & (PAGE - 1) :][:n]

    def dispatch(self, dim_x, dim_y, dim_z, initiator):
        for reg in PER_KERNEL_REGS:
            if reg not in self.regs:
                raise ModelError(f"DISPATCH_DIRECT with SH register 0x{reg:x} never programmed")
        if not initiator & 0x8000:
            raise ModelError("DISPATCH_DIRECT without the wave32 bit")
        if dim_x == 0 or dim_y != 1 or dim_z != 1:
            raise ModelError(f"DISPATCH_DIRECT dimensions {dim_x} x {dim_y} x {dim_z} are not modelled")
        code_va = (self.regs[SH_PGM_LO] | (self.regs[SH_PGM_HI] << 32)) << 8
        rsrc1, rsrc2, rsrc3 = self.regs[SH_PGM_RSRC1], self.regs[SH_PGM_RSRC2], self.regs[SH_PGM_RSRC3]
        threads = self.regs[SH_NUM_THREAD_X]
        if threads == 0 or threads > 1024:
            raise ModelError(f"COMPUTE_NUM_THREAD_X = {threads}")
        vgprs = ((rsrc1 & 0x3F) + 1) * 8
        lds_bytes = ((rsrc2 >> 15) & 0x1FF) * 512
        n_user = (rsrc2 >> 1) & 0x1F
        user = [self.regs.get(SH_USER_DATA_0 + i, 0) for i in range(n_user)]
        prefetch = ((rsrc3 >> 4) & 0xFF) * 128
        if prefetch:
            self.mem.lookup(code_va, prefetch, "x")  # the prefetch window must be mapped and executable

        # what would run: the cached bytes. What should run: what the host wrote. Report both kinds of staleness.
        cached = self.fetch(code_va, self.code_window)
        visible = self.mem.read(code_va, self.code_window, "x")
        written = self.mem.host_view(code_va, self.code_window)
        stale = []
        if cached != visible:
            stale.append("instruction cache, L1 or L2")
        if visible != written:
            stale.append("host data path (write not flushed)")
        insns = self.decoder.decode(cached)
        if 0 not in insns:
            raise ModelError(f"no instruction at the kernel entry 0x{code_va:x}")

        for wg in range(dim_x):
            lds = bytearray(lds_bytes)
            waves = []
            for first in range(0, threads, 32):
                lanes = min(32, threads - first)
                wave = Wave(self, lanes, first, wg, user, code_va, insns, vgprs, lds, cached)
                waves.append(wave.run())
            while waves:  # run every wave to its next barrier (or to its end), then release them together
                still = []
                for gen in waves:
                    try:
                        next(gen)
                        still.append(gen)
                    except StopIteration:
                        pass
                waves = still
        self.stats["dispatch"] += 1
        self.dispatches.append(
            {
                "code_va": code_va,
                "rsrc1": rsrc1,
                "rsrc2": rsrc2,
                "rsrc3": rsrc3,
                "threads": threads,
                "workgroups": dim_x,
                "stale": stale,
                "programmed": frozenset(self.programmed),
                "fence": self.fences,
            }
        )
