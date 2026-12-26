#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""pfemu.py - CPU interpreter for the gfx1151 assembly subset that pfgen.py emits (wave32).

It runs the same .s text that llvm-mc assembles. It is a functional model, not a timing model; it
also checks the rules a functional model can see:
  - every VGPR/SGPR index below the kernel's .amdhsa_next_free_vgpr / _sgpr;
  - global and LDS accesses in bounds and naturally aligned (b32: 4, b64: 8, b128: 16, 2addr: per element);
  - a register written by a load is not read or overwritten before the s_waitcnt that covers it
    (vmcnt in order; lgkmcnt in order for LDS, SMEM needs lgkmcnt(0));
  - no LDS operation pending at s_barrier (another wave would read stale LDS);
  - WMMA A/B replicated in lanes 16-31; WMMA A/B not overlapping the previous WMMA's D without a VALU
    in between (LLVM GCNHazardRecognizer::fixWMMAHazards, gfx11);
  - a VALU reading a transcendental result within 5 VALUs / 1 TRANS needs s_waitcnt_depctr va_vdst(0)
    (GCNHazardRecognizer::fixVALUTransUseHazard, gfx11);
  - DPP only with all 32 lanes active.
Barriers: waves run in turn until each reaches s_barrier; the order of waves between barriers can be
reversed (order='rev') to expose missing barriers.

WMMA layouts (gfx11 wave32): A lane l%16 = row, B lane l%16 = column, k packed 4 (iu8) or 2 (bf16)
per VGPR; D VGPR v lane l = row 2v + l//16, column l%16.
"""

import math
import re
import struct

MASK = 0xFFFFFFFF
VCC, EXEC, NULL, M0 = "vcc_lo", "exec_lo", "null", "m0"
TRANS = {"v_exp_f32", "v_rcp_f32", "v_rsq_f32", "v_log_f32", "v_sqrt_f32", "v_sin_f32", "v_cos_f32"}


class EmuError(Exception):
    pass


def f2b(x):
    try:
        return struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        return 0x7F800000 if x > 0 else 0xFF800000


def b2f(b):
    return struct.unpack("<f", struct.pack("<I", b & MASK))[0]


def rf(x):
    return b2f(f2b(x))


def h2f(b):
    return struct.unpack("<e", struct.pack("<H", b & 0xFFFF))[0]


def f2h(x):
    """f32/f64 value -> f16 bits, round to nearest even (overflow -> inf)."""
    try:
        return struct.unpack("<H", struct.pack("<e", x))[0]
    except (OverflowError, struct.error):
        if math.isnan(x):
            return 0x7E00
        return 0x7C00 if x > 0 else 0xFC00


def pk16(fn, *srcs):
    """Packed f16 op: fn on (lo halves), (hi halves) in float64, one rounding to f16."""
    lo = f2h(fn(*[h2f(v) for v in srcs]))
    hi = f2h(fn(*[h2f(v >> 16) for v in srcs]))
    return lo | hi << 16


def bf2f(b):
    return b2f((b & 0xFFFF) << 16)


def sx(v, bits):
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


# ----------------------------------------------------------------------------------------------
class Mem:
    def __init__(self):
        self.regions = []  # (base, bytearray, name)
        self.next = 0x100000000

    def alloc(self, data, name="", align=256):
        if isinstance(data, int):
            data = bytearray(data)
        base = (self.next + align - 1) // align * align
        self.regions.append((base, bytearray(data), name))
        self.next = base + len(data) + 4096  # guard gap: an overrun faults
        return base

    def find(self, addr, n):
        for base, buf, name in self.regions:
            if base <= addr and addr + n <= base + len(buf):
                return buf, addr - base
        raise EmuError("global access out of bounds: 0x%x +%d" % (addr, n))

    def read(self, addr, n):
        buf, o = self.find(addr, n)
        return bytes(buf[o : o + n])

    def write(self, addr, data):
        buf, o = self.find(addr, len(data))
        buf[o : o + len(data)] = data

    def region(self, base):
        for b, buf, name in self.regions:
            if b == base:
                return buf
        raise KeyError(base)


# ----------------------------------------------------------------------------------------------
def split_ops(rest):
    """Split operand text at top-level commas; trailing modifiers are space-separated tokens."""
    out, cur, depth = [], "", 0
    for ch in rest:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    mods = {}
    if out:
        toks = out[-1].split()
        # tokens after the first that look like modifiers
        keep = []
        for i, t in enumerate(toks):
            if i > 0 or re.match(
                r"^(offset|offset0|offset1|row_share|row_xmask|row_mask|bank_mask|neg_lo|neg_hi|vmcnt|lgkmcnt|depctr)",
                t,
            ):
                m = re.match(r"^(\w+)(?::(.*)|\((\d+)\))$", t)
                if m and (i > 0 or not re.match(r"^[vs]\d|^[vs]\[", t)):
                    key = m.group(1)
                    val = m.group(2) if m.group(2) is not None else m.group(3)
                    mods[key] = val
                    continue
            keep.append(t)
        if keep:
            out[-1] = " ".join(keep)
        else:
            out.pop()
    return out, mods


def parse_operand(t):
    t = t.strip()
    absm = neg = False
    if t.startswith("|") and t.endswith("|"):
        absm = True
        t = t[1:-1]
    if t.startswith("-") and (t[1:2] in ("v", "s")):
        neg = True
        t = t[1:]
    m = re.match(r"^([vs])\[(\d+):(\d+)\]$", t)
    if m:
        a, b = int(m.group(2)), int(m.group(3))
        return {"kind": m.group(1), "idx": a, "n": b - a + 1, "abs": absm, "neg": neg}
    m = re.match(r"^([vs])(\d+)$", t)
    if m:
        return {"kind": m.group(1), "idx": int(m.group(2)), "n": 1, "abs": absm, "neg": neg}
    if t == "off":
        return {"kind": "off", "n": 1}
    if t in (VCC, EXEC, NULL, M0):
        return {"kind": "special", "name": t, "n": 1, "abs": absm, "neg": neg}
    if t == "1.0":
        return {"kind": "imm", "val": 0x3F800000, "n": 1, "abs": False, "neg": False}
    if t.startswith(".L"):
        return {"kind": "label", "name": t}
    try:
        v = int(t, 0)
        return {"kind": "imm", "val": v & MASK, "n": 1, "abs": False, "neg": False}
    except ValueError:
        raise EmuError("bad operand %r" % t)


class Prog:
    def __init__(self, text, name=None):
        self.ins = []
        self.labels = {}
        self.meta = {}
        in_body = False
        for raw in text.split("\n"):
            line = raw.split("//")[0].split(";")[0].rstrip()
            st = line.strip()
            if not st:
                continue
            m = re.match(r"^\s*\.amdhsa_(\w+)\s+(\d+)", line)
            if m:
                self.meta[m.group(1)] = int(m.group(2))
                continue
            if st.startswith(".") and not st.endswith(":"):
                continue
            if st.endswith(":"):
                lab = st[:-1]
                if not lab.startswith(".L"):
                    in_body = True
                    self.name = lab
                    continue
                if lab.endswith("_end") and lab == ".L%s_end" % getattr(self, "name", ""):
                    in_body = False
                    continue
                self.labels[lab] = len(self.ins)
                continue
            if not in_body:
                continue
            parts = st.split(None, 1)
            mn = parts[0]
            ops, mods = split_ops(parts[1]) if len(parts) > 1 else ([], {})
            if mn == "s_waitcnt":
                mods = dict(re.findall(r"(\w+)\((\d+)\)", parts[1]))
                ops = []
            if mn == "s_waitcnt_depctr":
                ops = []
                mods = {"depctr": parts[1]}
            self.ins.append((mn, [parse_operand(o) for o in ops], mods, st))
        self.nv = self.meta.get("next_free_vgpr", 256)
        self.ns = self.meta.get("next_free_sgpr", 106)


# ----------------------------------------------------------------------------------------------
class Wave:
    def __init__(self, emu, wid, tid0, nlanes):
        self.emu = emu
        self.wid = wid
        self.v = [[0xDEADBEEF] * 32 for _ in range(256)]
        self.s = [0] * 128
        self.sp = {VCC: 0, EXEC: (1 << nlanes) - 1 if nlanes < 32 else MASK, M0: 0, NULL: 0}
        self.scc = 0
        self.pc = 0
        self.done = False
        self.at_bar = False
        for l in range(32):
            self.v[0][l] = tid0 + l
        self.pend = []  # [kind, smem, regs, apply]
        self.pregs = {}
        self.last_wmma_d = None
        self.valu_since_wmma = True
        self.trans_w = {}  # vgpr -> (valu_count, trans_count)
        self.valu_n = 0
        self.trans_n = 0
        self.icount = 0

    # ---- register access
    def chk_v(self, i):
        if i >= self.emu.prog.nv:
            raise EmuError("v%d >= next_free_vgpr %d" % (i, self.emu.prog.nv))

    def chk_s(self, i):
        if i >= self.emu.prog.ns:
            raise EmuError("s%d >= next_free_sgpr %d" % (i, self.emu.prog.ns))

    def chk_pend(self, key, what):
        if key in self.pregs:
            raise EmuError(
                "%s %s%d while a load to it is pending (missing s_waitcnt) at %s" % (what, key[0], key[1], self.cur)
            )

    def sget(self, op, j=0):
        k = op["kind"]
        if k == "s":
            i = op["idx"] + j
            self.chk_s(i)
            self.chk_pend(("s", i), "read")
            return self.s[i]
        if k == "special":
            if op["name"] == VCC and j == 1:
                return 0
            return self.sp[op["name"]]
        if k == "imm":
            return op["val"]
        raise EmuError("not scalar %r" % op)

    def sset(self, op, val, j=0):
        k = op["kind"]
        if k == "s":
            i = op["idx"] + j
            self.chk_s(i)
            self.chk_pend(("s", i), "write")
            self.s[i] = val & MASK
        elif k == "special":
            if op["name"] != NULL:
                self.sp[op["name"]] = val & MASK
        else:
            raise EmuError("bad sdst")

    def vread(self, op, j=0, lane=None):
        """Return list of 32 values for a source operand (VGPR, SGPR or constant)."""
        k = op["kind"]
        if k == "v":
            i = op["idx"] + j
            self.chk_v(i)
            self.chk_pend(("v", i), "read")
            self.chk_trans(i)
            return self.v[i]
        val = self.sget(op, j)
        return [val] * 32

    def vwrite(self, op, vals, j=0, mask=None):
        i = op["idx"] + j
        self.chk_v(i)
        self.chk_pend(("v", i), "write")
        ex = self.sp[EXEC] if mask is None else mask
        r = self.v[i]
        for l in range(32):
            if ex >> l & 1:
                r[l] = vals[l] & MASK

    def chk_trans(self, i):
        t = self.trans_w.get(i)
        if t is None:
            return
        if self.valu_n - t[0] <= 5 and self.trans_n - t[1] <= 1 and self.in_valu:
            raise EmuError("trans result v%d read within 5 VALU without s_waitcnt_depctr at %s" % (i, self.cur))

    # ---- pending loads
    def add_pend(self, kind, smem, regs, apply):
        for r in regs:
            if r in self.pregs:
                raise EmuError("load into %s%d with a load already pending at %s" % (r[0], r[1], self.cur))
        for r in regs:
            self.pregs[r] = 1
        self.pend.append([kind, smem, regs, apply])

    def retire(self, kind, n):
        q = [p for p in self.pend if p[0] == kind]
        if kind == "lgkm" and n > 0 and any(p[1] for p in q):
            raise EmuError("lgkmcnt(%d) with SMEM pending (SMEM returns out of order) at %s" % (n, self.cur))
        while len(q) > n:
            p = q.pop(0)
            self.pend.remove(p)
            for r in p[2]:
                del self.pregs[r]
            if p[3]:
                p[3]()

    def flush(self):
        self.retire("vm", 0)
        self.retire("lgkm", 0)


# ----------------------------------------------------------------------------------------------
def fop(name):
    return {
        "v_mul_f32": lambda a, b: a * b,
        "v_add_f32": lambda a, b: a + b,
        "v_sub_f32": lambda a, b: a - b,
        "v_max_f32": lambda a, b: max(a, b),
        "v_min_f32": lambda a, b: min(a, b),
    }[name]


CMPS = {
    "gt": lambda a, b: a > b,
    "lt": lambda a, b: a < b,
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
    "ge": lambda a, b: a >= b,
    "le": lambda a, b: a <= b,
    "lg": lambda a, b: a != b,
}


class Emu:
    def __init__(self, text, mem):
        self.prog = Prog(text)
        self.mem = mem
        self.stats = {"wmma": 0, "valu": 0, "ins": 0}

    # ------------------------------------------------------------------------------------------
    def dispatch(self, kernarg, block, wgs, lds_bytes=None, order="fwd"):
        """Run the listed workgroup ids. kernarg: bytes."""
        ka = self.mem.alloc(kernarg, "kernarg")
        lds_n = max(lds_bytes or 0, self.prog.meta.get("group_segment_fixed_size", 0))
        for g in wgs:
            self.lds = bytearray(b"\xff" * lds_n) if lds_n else bytearray(0)  # garbage, as on the GPU
            nw = (block + 31) // 32
            waves = [Wave(self, w, 32 * w, min(32, block - 32 * w)) for w in range(nw)]
            for w in waves:
                w.s[0], w.s[1], w.s[2] = ka & MASK, ka >> 32, g
            self.run_wg(waves, order)

    def run_wg(self, waves, order):
        while True:
            seq = waves if order == "fwd" else list(reversed(waves))
            for w in seq:
                if not w.done:
                    self.run_wave(w)
            live = [w for w in waves if not w.done]
            if not live:
                return
            if not all(w.at_bar for w in live):
                raise EmuError("deadlock: some waves neither at barrier nor done")
            for w in live:
                w.at_bar = False

    def run_wave(self, w):
        P = self.prog
        while True:
            if w.pc >= len(P.ins):
                raise EmuError("fell off the end")
            mn, ops, mods, txt = P.ins[w.pc]
            w.cur = "%s:%d %s" % (P.name, w.pc, txt)
            w.pc += 1
            w.icount += 1
            if w.icount > 5_000_000:
                raise EmuError("instruction limit")
            r = self.exec1(w, mn, ops, mods)
            if r == "bar":
                w.at_bar = True
                return
            if r == "end":
                w.flush()
                w.done = True
                return

    # ------------------------------------------------------------------------------------------
    def exec1(self, w, mn, ops, mods):
        self.stats["ins"] += 1
        w.in_valu = mn.startswith("v_")
        if mn.startswith("v_"):
            return self.valu(w, mn, ops, mods)
        if mn.startswith("s_"):
            return self.salu(w, mn, ops, mods)
        if mn.startswith("ds_"):
            w.trans_w.clear()
            return self.ds(w, mn, ops, mods)
        if mn.startswith("global_"):
            w.trans_w.clear()
            return self.glob(w, mn, ops, mods)
        raise EmuError("unknown instruction %s" % mn)

    # ---------------- SALU
    def salu(self, w, mn, ops, mods):
        g = w.sget
        if mn == "s_endpgm":
            return "end"
        if mn == "s_barrier":
            if any(p[0] == "lgkm" and not p[1] for p in w.pend):
                raise EmuError("s_barrier with LDS ops pending at %s" % w.cur)
            return "bar"
        if mn == "s_nop":
            return
        if mn == "s_waitcnt":
            if "vmcnt" in mods:
                w.retire("vm", int(mods["vmcnt"]))
            if "lgkmcnt" in mods:
                w.retire("lgkm", int(mods["lgkmcnt"]))
            return
        if mn == "s_waitcnt_depctr":
            w.trans_w.clear()
            return
        if mn in ("s_branch", "s_cbranch_scc0", "s_cbranch_scc1", "s_cbranch_execz", "s_cbranch_execnz"):
            tgt = self.prog.labels[ops[0]["name"]]
            take = {
                "s_branch": True,
                "s_cbranch_scc0": w.scc == 0,
                "s_cbranch_scc1": w.scc == 1,
                "s_cbranch_execz": w.sp[EXEC] == 0,
                "s_cbranch_execnz": w.sp[EXEC] != 0,
            }[mn]
            if take:
                w.pc = tgt
            return
        if mn.startswith("s_load_b"):
            n = int(mn[8:]) // 32
            d, base, off = ops
            addr = (g(base, 0) | g(base, 1) << 32) + g(off)
            data = self.mem.read(addr, 4 * n)
            regs = [("s", d["idx"] + j) for j in range(n)]
            for j in range(n):
                w.chk_s(d["idx"] + j)

            def ap(d=d, data=data, n=n):
                for j in range(n):
                    w.s[d["idx"] + j] = struct.unpack_from("<I", data, 4 * j)[0]

            w.add_pend("lgkm", True, regs, ap)
            return
        if mn == "s_mov_b32":
            w.sset(ops[0], g(ops[1]))
            return
        if mn == "s_mov_b64":
            w.sset(ops[0], g(ops[1], 0), 0)
            w.sset(ops[0], g(ops[1], 1), 1)
            return
        if mn == "s_cselect_b32":
            w.sset(ops[0], g(ops[1]) if w.scc else g(ops[2]))
            return
        if mn == "s_and_saveexec_b32":
            old = w.sp[EXEC]
            w.sset(ops[0], old)
            w.sp[EXEC] = g(ops[1]) & old
            w.scc = int(w.sp[EXEC] != 0)
            return
        m = re.match(r"^s_cmp_(\w+)_(u32|i32)$", mn)
        if m:
            a, b = g(ops[0]), g(ops[1])
            if m.group(2) == "i32":
                a, b = sx(a, 32), sx(b, 32)
            w.scc = int(CMPS[m.group(1)](a, b))
            return
        a, b = g(ops[1]), g(ops[2])
        if mn == "s_add_u32":
            r = a + b
            w.scc = int(r > MASK)
        elif mn == "s_addc_u32":
            r = a + b + w.scc
            w.scc = int(r > MASK)
        elif mn == "s_sub_u32":
            r = a - b
            w.scc = int(r < 0)
        elif mn == "s_sub_i32":
            r = sx(a, 32) - sx(b, 32)
            w.scc = int(r < -(2**31) or r >= 2**31)
        elif mn == "s_add_i32":
            r = sx(a, 32) + sx(b, 32)
            w.scc = int(r < -(2**31) or r >= 2**31)
        elif mn == "s_mul_i32":
            r = sx(a, 32) * sx(b, 32)
        elif mn == "s_mul_hi_u32":
            r = ((a & MASK) * (b & MASK)) >> 32
        elif mn == "s_lshl_b32":
            r = (a << (b & 31)) & MASK
            w.scc = int(r != 0)
        elif mn == "s_lshr_b32":
            r = a >> (b & 31)
            w.scc = int(r != 0)
        elif mn == "s_and_b32":
            r = a & b
            w.scc = int(r != 0)
        elif mn == "s_or_b32":
            r = a | b
            w.scc = int(r != 0)
        elif mn == "s_min_u32":
            r = min(a, b)
            w.scc = int(a < b)
        elif mn == "s_max_u32":
            r = max(a, b)
            w.scc = int(a > b)
        else:
            raise EmuError("unknown SALU %s" % mn)
        w.sset(ops[0], r & MASK)

    # ---------------- VALU
    def dpp_src(self, w, op, mods):
        src = w.vread(op)
        if w.sp[EXEC] != MASK:
            raise EmuError("DPP with partial exec at %s" % w.cur)
        if "row_share" in mods:
            n = int(mods["row_share"], 0)
            return [src[(l & ~15) + n] for l in range(32)]
        if "row_xmask" in mods:
            n = int(mods["row_xmask"], 0)
            return [src[(l & ~15) + ((l & 15) ^ n)] for l in range(32)]
        raise EmuError("dpp ctrl")

    def fsrc(self, w, op, j=0):
        vals = w.vread(op, j)
        out = [b2f(x) for x in vals]
        if op.get("abs"):
            out = [abs(x) for x in out]
        if op.get("neg"):
            out = [-x for x in out]
        return out

    def valu(self, w, mn, ops, mods):
        self.stats["valu"] += 1
        ex = w.sp[EXEC]
        base = mn.replace("_e32", "").replace("_e64", "")
        dpp = base.endswith("_dpp")
        if dpp:
            base = base[:-4]
        if base.startswith("v_wmma"):
            return self.wmma(w, base, ops, mods)
        if base == "v_nop":
            w.valu_since_wmma = True
            self._valu_done(w, base, None)
            return
        w.valu_since_wmma = True
        # transcendental tracking happens after the op
        res = None
        d = ops[0] if ops else None
        if base == "v_readfirstlane_b32":
            src = w.vread(ops[1])
            if ex == 0:
                val = src[0]
            else:
                val = src[(ex & -ex).bit_length() - 1]
            w.sset(d, val)
            self._valu_done(w, base, None)
            return
        if base.startswith("v_cmp_"):
            m = re.match(r"^v_cmp_(\w+)_(u32|i32|f32)$", base)
            if len(ops) == 3:
                sd, a, b = ops
            else:
                sd, a, b = {"kind": "special", "name": VCC}, ops[0], ops[1]
            if m.group(2) == "f32":
                A, B = self.fsrc(w, a), self.fsrc(w, b)
            else:
                A, B = w.vread(a), w.vread(b)
                if m.group(2) == "i32":
                    A, B = [sx(x, 32) for x in A], [sx(x, 32) for x in B]
            cmpf = CMPS[m.group(1)]
            r = 0
            for l in range(32):
                if ex >> l & 1 and cmpf(A[l], B[l]):
                    r |= 1 << l
            w.sset(sd, r)
            self._valu_done(w, base, None)
            return
        if base == "v_cndmask_b32":
            A, B = w.vread(ops[1]), w.vread(ops[2])
            sel = w.sget(ops[3]) if len(ops) > 3 else w.sp[VCC]
            res = [B[l] if sel >> l & 1 else A[l] for l in range(32)]
        elif base in ("v_pk_add_f16", "v_pk_mul_f16", "v_pk_fma_f16"):
            U = [w.vread(o) for o in ops[1:]]
            fn = {
                "v_pk_add_f16": lambda a, b: a + b,
                "v_pk_mul_f16": lambda a, b: a * b,
                "v_pk_fma_f16": lambda a, b, c: a * b + c,
            }[base]
            res = [pk16(fn, *[u[l] for u in U]) for l in range(32)]
        elif base == "v_pack_b32_f16":
            A, B = w.vread(ops[1]), w.vread(ops[2])
            res = [(A[l] & 0xFFFF) | (B[l] & 0xFFFF) << 16 for l in range(32)]
        elif base == "v_cvt_f16_f32":
            res = [f2h(x) for x in self.fsrc(w, ops[1])]
        elif base in ("v_add_co_u32", "v_add_co_ci_u32"):
            # v_add_co_u32 vD, vcc_lo, a, b ; v_add_co_ci_u32 vD, vcc_lo, a, b, vcc_lo
            A, B = w.vread(ops[2]), w.vread(ops[3])
            cin = w.sget(ops[4]) if base == "v_add_co_ci_u32" else 0
            res, cout = [], 0
            for l in range(32):
                t = A[l] + B[l] + (cin >> l & 1)
                res.append(t & MASK)
                if ex >> l & 1 and t >> 32:
                    cout |= 1 << l
            w.vwrite(d, res)
            w.sset(ops[1], cout)
            self._valu_done(w, base, d)
            return
        elif base == "v_permlanex16_b32":
            src = w.vread(ops[1])
            s1, s2 = w.sget(ops[2]), w.sget(ops[3])
            res = []
            for l in range(32):
                i = l & 15
                sel = (s1 >> (4 * i)) & 15 if i < 8 else (s2 >> (4 * (i - 8))) & 15
                res.append(src[(16 if l < 16 else 0) + sel])
        else:
            srcs = ops[1:]
            if base in ("v_mul_f32", "v_add_f32", "v_sub_f32", "v_max_f32", "v_min_f32"):
                A = self.dpp_f(w, srcs[0], mods) if dpp else self.fsrc(w, srcs[0])
                B = self.fsrc(w, srcs[1])
                fn = fop(base)
                res = [f2b(rf(fn(A[l], B[l]))) for l in range(32)]
            elif base == "v_fmac_f32":
                A = self.dpp_f(w, srcs[0], mods) if dpp else self.fsrc(w, srcs[0])
                B = self.fsrc(w, srcs[1])
                D = self.fsrc(w, d)
                res = [f2b(rf(A[l] * B[l] + D[l])) for l in range(32)]
            elif base == "v_fma_f32":
                A, B, C = self.fsrc(w, srcs[0]), self.fsrc(w, srcs[1]), self.fsrc(w, srcs[2])
                res = [f2b(rf(A[l] * B[l] + C[l])) for l in range(32)]
            elif base == "v_mov_b32":
                res = self.dpp_src(w, srcs[0], mods) if dpp else list(w.vread(srcs[0]))
            elif base == "v_cvt_f32_i32":
                res = [f2b(float(sx(x, 32))) for x in w.vread(srcs[0])]
            elif base == "v_cvt_f32_u32":
                res = [f2b(float(x)) for x in w.vread(srcs[0])]
            elif base == "v_cvt_f32_f16":
                res = [f2b(h2f(x)) for x in w.vread(srcs[0])]
            elif base == "v_cvt_i32_f32":
                res = []
                for x in self.fsrc(w, srcs[0]):
                    if math.isnan(x):
                        res.append(0)
                    else:
                        t = int(x) if abs(x) < 2**40 else (2**40 if x > 0 else -(2**40))
                        res.append(max(-(2**31), min(2**31 - 1, t)) & MASK)
            elif base == "v_rndne_f32":
                res = [f2b(float(round(x))) if math.isfinite(x) else f2b(x) for x in self.fsrc(w, srcs[0])]
            elif base == "v_rcp_f32":
                res = [f2b(rf(1.0 / x)) if x != 0 else f2b(math.copysign(math.inf, x)) for x in self.fsrc(w, srcs[0])]
            elif base == "v_exp_f32":
                res = []
                for x in self.fsrc(w, srcs[0]):
                    try:
                        res.append(f2b(rf(2.0**x)))
                    except OverflowError:
                        res.append(0x7F800000)
            else:
                U = [w.vread(o) for o in srcs]
                fn = INT_OPS.get(base)
                if fn is None:
                    raise EmuError("unknown VALU %s" % mn)
                if dpp:
                    U[0] = self.dpp_src(w, srcs[0], mods)
                res = [fn(*[u[l] for u in U]) & MASK for l in range(32)]
        w.vwrite(d, res)
        self._valu_done(w, base, d)

    def dpp_f(self, w, op, mods):
        return [b2f(x) for x in self.dpp_src(w, op, mods)]

    def _valu_done(self, w, base, d):
        w.valu_n += 1
        if base in TRANS:
            w.trans_n += 1
            w.trans_w[d["idx"]] = (w.valu_n, w.trans_n)

    def wmma(self, w, base, ops, mods):
        self.stats["wmma"] += 1
        D, A, B, C = ops
        if w.sp[EXEC] != MASK:
            raise EmuError("WMMA with partial exec")
        # hazard: A/B overlapping previous WMMA D without an intervening VALU
        if w.last_wmma_d is not None and not w.valu_since_wmma:
            lo, hi = w.last_wmma_d
            for op in (A, B):
                if not (op["idx"] + op["n"] <= lo or op["idx"] >= hi):
                    raise EmuError("WMMA src overlaps previous WMMA dst (needs a VALU between) at %s" % w.cur)
        iu8 = "iu8" in base
        per = 4 if iu8 else 2
        nreg = 16 // per
        Av = [w.vread(A, j) for j in range(nreg)]
        Bv = [w.vread(B, j) for j in range(nreg)]
        for X in (Av, Bv):
            for r in X:
                if r[:16] != r[16:]:
                    raise EmuError("WMMA operand not replicated in lanes 16-31 at %s" % w.cur)
        neg = [int(x) for x in mods.get("neg_lo", "[0,0,0]").strip("[]").split(",")]

        def elem(regs, lane, kk):
            word = regs[kk // per][lane]
            if iu8:
                b = (word >> (8 * (kk % 4))) & 0xFF
                return b
            return (word >> (16 * (kk % 2))) & 0xFFFF

        Am = [[elem(Av, m, kk) for kk in range(16)] for m in range(16)]
        Bm = [[elem(Bv, n, kk) for kk in range(16)] for n in range(16)]
        if iu8:
            if neg[0]:
                Am = [[sx(x, 8) for x in row] for row in Am]
            if neg[1]:
                Bm = [[sx(x, 8) for x in row] for row in Bm]
        else:
            cv = h2f if "_f16" in base else bf2f
            Am = [[cv(x) for x in row] for row in Am]
            Bm = [[cv(x) for x in row] for row in Bm]
        if C["kind"] == "imm":
            Cm = [[C["val"] if iu8 else b2f(C["val"])] * 16 for _ in range(16)]
        else:
            Cv = [w.vread(C, j) for j in range(8)]
            Cm = [[0] * 16 for _ in range(16)]
            for v in range(8):
                for l in range(32):
                    Cm[2 * v + l // 16][l % 16] = sx(Cv[v][l], 32) if iu8 else b2f(Cv[v][l])
        out = [[0] * 32 for _ in range(8)]
        for m in range(16):
            arow = Am[m]
            for n in range(16):
                bcol = Bm[n]
                s = sum(arow[kk] * bcol[kk] for kk in range(16)) + Cm[m][n]
                val = (s & MASK) if iu8 else f2b(rf(s))
                out[m // 2][(m % 2) * 16 + n] = val
        for v in range(8):
            w.vwrite(D, out[v], j=v)
        w.last_wmma_d = (D["idx"], D["idx"] + 8)
        w.valu_since_wmma = False
        w.valu_n += 1

    # ---------------- LDS
    def lds_rw(self, addr, n, data=None):
        if addr % min(n, 16) != 0 and n in (4, 8, 16):
            raise EmuError("misaligned LDS access %d B at 0x%x" % (n, addr))
        if addr < 0 or addr + n > len(self.lds):
            raise EmuError("LDS out of bounds 0x%x+%d (size %d)" % (addr, n, len(self.lds)))
        if data is None:
            return bytes(self.lds[addr : addr + n])
        self.lds[addr : addr + n] = data

    def ds(self, w, mn, ops, mods):
        ex = w.sp[EXEC]
        lanes = [l for l in range(32) if ex >> l & 1]
        if mn.startswith("ds_load"):
            d, a = ops[0], ops[1]
            A = w.vread(a)
            if mn == "ds_load_2addr_b32" or mn == "ds_load_2addr_b64":
                sz = 4 if mn.endswith("b32") else 8
                o0, o1 = int(mods.get("offset0", 0)) * sz, int(mods.get("offset1", 0)) * sz
                vals = {}
                for l in lanes:
                    b = self.lds_rw(A[l] + o0, sz) + self.lds_rw(A[l] + o1, sz)
                    vals[l] = struct.unpack("<%dI" % (2 * sz // 4), b)
                nd = 2 * sz // 4
            else:
                sz = {"ds_load_b32": 4, "ds_load_b64": 8, "ds_load_b128": 16, "ds_load_u16": 2}[mn]
                off = int(mods.get("offset", 0))
                vals = {}
                for l in lanes:
                    b = self.lds_rw(A[l] + off, sz)
                    if sz == 2:
                        vals[l] = (struct.unpack("<H", b)[0],)
                    else:
                        vals[l] = struct.unpack("<%dI" % (sz // 4), b)
                nd = max(1, sz // 4)
            regs = [("v", d["idx"] + j) for j in range(nd)]
            for j in range(nd):
                w.chk_v(d["idx"] + j)

            def ap(d=d, vals=vals, nd=nd):
                for j in range(nd):
                    r = w.v[d["idx"] + j]
                    for l, t in vals.items():
                        r[l] = t[j]

            w.add_pend("lgkm", False, regs, ap)
            return
        if mn in ("ds_store_b32", "ds_store_b64", "ds_store_b128"):
            a, dsrc = ops[0], ops[1]
            n = {"ds_store_b32": 1, "ds_store_b64": 2, "ds_store_b128": 4}[mn]
            A = w.vread(a)
            Dv = [w.vread(dsrc, j) for j in range(n)]
            off = int(mods.get("offset", 0))
            for l in lanes:
                self.lds_rw(A[l] + off, 4 * n, struct.pack("<%dI" % n, *[Dv[j][l] for j in range(n)]))
            w.add_pend("lgkm", False, [], None)
            return
        if mn == "ds_store_b16":
            a, dsrc = ops[0], ops[1]
            A, Dv = w.vread(a), w.vread(dsrc)
            off = int(mods.get("offset", 0))
            for l in lanes:
                self.lds_rw(A[l] + off, 2, struct.pack("<H", Dv[l] & 0xFFFF))
            w.add_pend("lgkm", False, [], None)
            return
        if mn == "ds_store_2addr_b64":
            a, d0, d1 = ops
            A = w.vread(a)
            D0 = [w.vread(d0, j) for j in range(2)]
            D1 = [w.vread(d1, j) for j in range(2)]
            o0, o1 = int(mods.get("offset0", 0)) * 8, int(mods.get("offset1", 0)) * 8
            for l in lanes:
                self.lds_rw(A[l] + o0, 8, struct.pack("<2I", D0[0][l], D0[1][l]))
                self.lds_rw(A[l] + o1, 8, struct.pack("<2I", D1[0][l], D1[1][l]))
            w.add_pend("lgkm", False, [], None)
            return
        if mn in ("ds_or_b32", "ds_add_u32"):
            a, dsrc = ops
            A, Dv = w.vread(a), w.vread(dsrc)
            off = int(mods.get("offset", 0))
            for l in lanes:
                old = struct.unpack("<I", self.lds_rw(A[l] + off, 4))[0]
                new = (old | Dv[l]) if mn == "ds_or_b32" else (old + Dv[l]) & MASK
                self.lds_rw(A[l] + off, 4, struct.pack("<I", new))
            w.add_pend("lgkm", False, [], None)
            return
        raise EmuError("unknown DS %s" % mn)

    # ---------------- global
    def glob(self, w, mn, ops, mods):
        ex = w.sp[EXEC]
        lanes = [l for l in range(32) if ex >> l & 1]
        off = int(mods.get("offset", 0))
        if off < -4096 or off > 4095:
            raise EmuError("global offset out of 13-bit range")
        if mn.startswith("global_load_b") or mn == "global_load_u16":
            u16 = mn == "global_load_u16"
            n = 1 if u16 else int(mn[13:]) // 32
            d, vo, sb = ops
            vals = {}
            if sb["kind"] == "off":
                # 64-bit VGPR address. The f16 MoE kernels read Q6_K rows (210-B superblocks) with dword and
                # 16-B loads at 2-aligned addresses: the driver's SH_MEM_CONFIG alignment_mode = unaligned.
                V0, V1 = w.vread(vo, 0), w.vread(vo, 1)
                addrs = {l: (V0[l] | V1[l] << 32) + off for l in lanes}
                for l, addr in addrs.items():
                    if addr % 2:
                        raise EmuError("odd global load address 0x%x (%s)" % (addr, w.cur))
            else:
                base = w.sget(sb, 0) | w.sget(sb, 1) << 32
                V0 = w.vread(vo)
                addrs = {l: base + V0[l] + off for l in lanes}
                for l, addr in addrs.items():
                    if addr % (2 if u16 else 4 * n) and n in (1, 2, 4):
                        raise EmuError("misaligned global load %d B at 0x%x (%s)" % (4 * n, addr, w.cur))
            for l, addr in addrs.items():
                if u16:
                    vals[l] = (struct.unpack("<H", self.mem.read(addr, 2))[0],)
                else:
                    vals[l] = struct.unpack("<%dI" % n, self.mem.read(addr, 4 * n))
            regs = [("v", d["idx"] + j) for j in range(n)]

            def ap(d=d, vals=vals, n=n):
                for j in range(n):
                    r = w.v[d["idx"] + j]
                    for l, t in vals.items():
                        r[l] = t[j]

            w.add_pend("vm", False, regs, ap)
            return
        if mn == "global_store_b16":
            vo, dsrc, sb = ops
            base = w.sget(sb, 0) | w.sget(sb, 1) << 32
            V0, Dv = w.vread(vo), w.vread(dsrc)
            for l in lanes:
                addr = base + V0[l] + off
                if addr % 2:
                    raise EmuError("misaligned global store at 0x%x" % addr)
                self.mem.write(addr, struct.pack("<H", Dv[l] & 0xFFFF))
            return
        if mn.startswith("global_store_b"):
            n = int(mn[14:]) // 32
            vo, dsrc, sb = ops
            base = w.sget(sb, 0) | w.sget(sb, 1) << 32
            V0 = w.vread(vo)
            Dv = [w.vread(dsrc, j) for j in range(n)]
            for l in lanes:
                addr = base + V0[l] + off
                if addr % (4 * n):
                    raise EmuError("misaligned global store at 0x%x" % addr)
                self.mem.write(addr, struct.pack("<%dI" % n, *[Dv[j][l] for j in range(n)]))
            return
        raise EmuError("unknown global %s" % mn)


INT_OPS = {
    "v_and_b32": lambda a, b: a & b,
    "v_or_b32": lambda a, b: a | b,
    "v_xor_b32": lambda a, b: a ^ b,
    "v_add_nc_u32": lambda a, b: a + b,
    "v_sub_nc_u32": lambda a, b: a - b,
    "v_subrev_nc_u32": lambda a, b: b - a,
    "v_lshlrev_b32": lambda a, b: b << (a & 31),
    "v_lshrrev_b32": lambda a, b: b >> (a & 31),
    "v_bfe_u32": lambda a, b, c: (a >> (b & 31)) & ((1 << (c & 31)) - 1),
    "v_bfe_i32": lambda a, b, c: sx((a >> (b & 31)) & ((1 << (c & 31)) - 1), c & 31) if c & 31 else 0,
    "v_lshl_or_b32": lambda a, b, c: ((a << (b & 31)) & MASK) | c,
    "v_lshl_add_u32": lambda a, b, c: ((a << (b & 31)) & MASK) + c,
    "v_mul_u32_u24": lambda a, b: (a & 0xFFFFFF) * (b & 0xFFFFFF),
    "v_mad_u32_u24": lambda a, b, c: (a & 0xFFFFFF) * (b & 0xFFFFFF) + c,
    "v_mul_lo_u32": lambda a, b: a * b,
    "v_mul_hi_u32": lambda a, b: (a * b) >> 32,
    "v_min_u32": lambda a, b: min(a, b),
    "v_max_u32": lambda a, b: max(a, b),
    "v_alignbyte_b32": lambda a, b, c: ((a << 32 | b) >> (8 * (c & 3))) & MASK,
    "v_bfi_b32": lambda a, b, c: (a & b) | (~a & c),
    "v_and_or_b32": lambda a, b, c: (a & b) | c,
    "v_add3_u32": lambda a, b, c: a + b + c,
    "v_bcnt_u32_b32": lambda a, b: (a).bit_count() + b,
    "v_perm_b32": None,
}


def _perm(a, b, sel):
    src = (a << 32) | b
    out = 0
    for i in range(4):
        s = (sel >> (8 * i)) & 0xFF
        if s < 8:
            byte = (src >> (8 * s)) & 0xFF
        elif s == 12:
            byte = 0
        elif s >= 13:
            byte = 0xFF
        else:
            # 8..11: sign of bytes 1,3,5,7 replicated
            bit = (src >> (16 * (s - 8) + 15)) & 1
            byte = 0xFF if bit else 0
        out |= byte << (8 * i)
    return out


INT_OPS["v_perm_b32"] = _perm
