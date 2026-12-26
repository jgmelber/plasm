#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gfx1250 VALU <-> memory VGPR hazard checker for plasm kernel images.

gfx1250 does not interlock VGPRs between the VALU and the memory pipes (verified on MI455X 12-17; the
compiler inserts the waits: in 3,460 compiler-built gfx1250 kernels every adjacent VALU-write ->
memory-read pair carries `s_wait_alu depctr_va_vdst(N)`). Three hazards:

  RAW  a VMEM/DS instruction reads a VGPR (address or data) that a VALU wrote, with fewer than
       `va_vdst` VALU instructions retired in between: needs `s_wait_alu depctr_va_vdst(k)`
       (G1250_S_WAIT_ALU 0x0f9f for k = 0), where k = VALU instructions issued after the writer.
  WAR  a VALU overwrites a VGPR that an earlier VMEM/DS instruction reads, before that instruction
       has read its sources: needs `s_wait_alu depctr_vm_vsrc(0)` (0xff83), or a s_wait_*cnt that
       drains the memory instruction.
  LOAD a VMEM/DS load writes a VGPR that an earlier VALU reads or writes, and that VALU can still be
       queued: needs `s_wait_alu depctr_va_vdst(k)`, k = VALU instructions issued after it. Seen on
       MI455X 12-22: with two waves a SIMD, a matrix instruction of a fragment ring read the data of the
       next load (k_cb_attn_bf16kv_q16_ergo, wrong 16-dim blocks); every such load in compiler-built
       kernels has the wait.

VALU-written SGPRs (v_readfirstlane, v_cmp -> vcc) read by SALU are interlocked (the compiler emits
no wait for them: 12,183 adjacent readfirstlane -> SALU reads in the same corpus), so they are not
checked.

Usage: g1250_alu_hazards.py --objdump PATH [--json] image.bin...   (256-byte descriptor + code)
Dataflow over the kernel's control-flow graph (branch targets, fall-through, loop back edges); the
windows count issued instructions. Exit 1 when any hazard is found.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from amdgpu import wrap_amdgpu_elf

RAW_WINDOW = 14  # va_vdst is 4 bits, 15 = no wait: 15 VALU instructions later the write has retired
RD = 1 << 16  # key offset of the registers VALU instructions read
WAR_WINDOW_MEM = 7  # vm_vsrc is 3 bits
WAR_WINDOW_INS = 64  # stop looking for a WAR overwrite this many instructions after the memory op

RX_LINE = re.compile(r"^\s*(\S+)\s*(.*?)\s*//\s*([0-9A-Fa-f]+):")
RX_VREG = re.compile(r"\bv\[(\d+):(\d+)\]|\bv(\d+)\b")
MEM_PREFIX = ("global_", "buffer_", "ds_", "flat_", "scratch_")
RX_TGT = re.compile(r"<k(?:\+0x([0-9a-f]+))?>")


def vregs(text):
    out = set()
    for m in RX_VREG.finditer(text):
        if m.group(3):
            out.add(int(m.group(3)))
        else:
            out.update(range(int(m.group(1)), int(m.group(2)) + 1))
    return out


def split_ops(args):
    # split on commas outside brackets
    ops, depth, cur = [], 0, ""
    for ch in args:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "," and depth == 0:
            ops.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        ops.append(cur.strip())
    return ops


def parse_depctr(args):
    """-> (va_vdst or None, vm_vsrc or None) from s_wait_alu text or immediate."""
    va = vm = None
    m = re.search(r"va_vdst\((\d+)\)", args)
    if m:
        va = int(m.group(1))
    m = re.search(r"vm_vsrc\((\d+)\)", args)
    if m:
        vm = int(m.group(1))
    m = re.match(r"\s*(0x[0-9a-fA-F]+|\d+)\s*$", args)
    if m:
        v = int(m.group(1), 0)
        va = (v >> 12) & 0xF
        vm = (v >> 2) & 0x7
        if va == 0xF:
            va = None
        if vm == 0x7:
            vm = None
    return va, vm


class Ins:
    __slots__ = ("args", "msb", "off", "op")

    def __init__(self, off, op, args, msb):
        self.off, self.op, self.args, self.msb = off, op, args, msb


def phys(regs, bank):
    return {r + 256 * bank for r in regs}


def slots(ins):
    """-> (dst_regs, src_regs) as physical VGPR sets for the VGPR operands of VALU/memory ops."""
    op, ops = ins.op, split_ops(ins.args)
    b = ins.msb
    bank = {"src0": b & 3, "src1": (b >> 2) & 3, "src2": (b >> 4) & 3, "dst": (b >> 6) & 3}
    if op.startswith(MEM_PREFIX):
        is_store = ("store" in op) or (
            op.startswith(("global_atomic", "buffer_atomic", "flat_atomic", "ds_"))
            and "load" not in op
            and "bpermute" not in op
            and "permute" not in op
        )
        has_ret = (
            (" th:" in ins.args and "RETURN" in ins.args)
            or "_rtn" in op
            or "bpermute" in op
            or "permute" in op
            or op.startswith("ds_load")
            or "load" in op
        )
        dst, src = set(), set()
        if "load" in op or "bpermute" in op or "permute" in op:
            if ops:
                dst = phys(vregs(ops[0]), bank["dst"])
            if len(ops) > 1:
                src |= phys(vregs(ops[1]), bank["src0"])
        else:
            names = ["src0", "src1", "src2"]
            for k, o in enumerate(ops[:3]):
                src |= phys(vregs(o), bank[names[k]])
            if has_ret and is_store and op.startswith("ds_"):
                pass
        return dst, src
    if op.startswith("v_"):
        if op.startswith(("v_readfirstlane", "v_readlane", "v_cmp_", "v_cmpx_", "v_nop")):
            dst = set()
        else:
            dst = phys(vregs(ops[0]), bank["dst"]) if ops else set()
        src = set()
        for k, o in enumerate(ops[1:4]):
            src |= phys(vregs(o), bank[("src0", "src1", "src2")[k]])
        return dst, src
    return set(), set()


def valu_srcs(x):
    """VGPRs a VALU instruction reads (both halves of a dual-issue pair)."""
    full = x.op + " " + x.args
    if "::" not in full:
        return slots(x)[1]
    out = set()
    for half in full.split("::"):
        p = half.strip().split(None, 1)
        if len(p) == 2 and p[0].startswith("v_"):
            for k, o in enumerate(split_ops(p[1])[1:4]):
                out |= phys(vregs(o), (x.msb >> (2 * k)) & 3)
    return out


def disasm(path, objdump):
    raw = open(path, "rb").read()  # noqa: SIM115
    code = raw[256:]
    end = len(code)
    while end >= 4 and code[end - 4 : end] in (b"\x00\x00\x80\xbf", b"\x00\x00\x00\x00"):
        end -= 4
    code = code[:end]
    with tempfile.NamedTemporaryFile(suffix=".o") as t:
        t.write(wrap_amdgpu_elf(code, "k", "gfx1250"))
        t.flush()
        out = subprocess.run([objdump, "-d", "--mcpu=gfx1250", t.name], capture_output=True, text=True).stdout  # noqa: PLW1510
    ins, msb = [], 0
    for line in out.splitlines():
        m = RX_LINE.match(line)
        if not m:
            continue
        op, args, off = m.group(1), m.group(2), int(m.group(3), 16)
        if op == "s_set_vgpr_msb":
            v = int(args.split()[0].rstrip(","), 0)
            msb = v & 0xFF
        t = None
        if op.startswith(("s_branch", "s_cbranch")):
            tm = RX_TGT.search(line)
            if tm:
                t = int(tm.group(1), 16) if tm.group(1) else 0
        ins.append((Ins(off, op, args, msb), t))
    return ins


def va_count(op):
    """va_vdst counts of one VALU instruction: a scaled matrix instruction is two (scale load + matrix), as in compiler-built kernels."""
    return 2 if op.startswith("v_wmma_scale") else 1


def is_valu(op):
    return op.startswith("v_") and op not in ("v_nop",)


# CFG dataflow (follows real branch successors and loop back edges, both VOPD destinations,
# async-to-LDS loads' VGPR sources). Written with the fork that fixed the engine kernels, 12-19.
def valu_dsts(x):
    if x.args and "::" in (x.op + " " + x.args):
        full = x.op + " " + x.args
        out = set()
        for half in full.split("::"):
            half = half.strip()
            p = half.split(None, 1)
            if len(p) == 2 and p[0].startswith("v_"):
                out |= phys(vregs(split_ops(p[1])[0]), (x.msb >> 6) & 3)
        return out
    return slots(x)[0]


def mem_srcs(x):
    if (
        x.op.startswith(
            ("global_load_async", "global_load_lds", "buffer_load_lds", "global_store_async", "global_load_tr")
        )
        and "async" in x.op
        or "lds_" in x.op
    ):
        ops = split_ops(x.args)
        b = x.msb
        out = set()
        for k, o in enumerate(ops[:3]):
            out |= phys(vregs(o), (b >> (2 * k)) & 3)
        return out
    return slots(x)[1]


def memtype(op):
    if op.startswith("ds_"):
        return "ds"
    if "store" in op or "atomic" in op:
        return "store"
    return "load"


def analyze(ins):
    n = len(ins)
    idx = {x.off: i for i, (x, _) in enumerate(ins)}
    succ = []
    for i, (x, t) in enumerate(ins):
        s = []
        if x.op == "s_endpgm" or x.op.startswith(("s_setpc", "s_swappc", "s_rfe")):
            pass
        elif x.op.startswith("s_branch"):
            if t is not None and t in idx:
                s.append(idx[t])
        elif x.op.startswith("s_cbranch"):
            if t is not None and t in idx:
                s.append(idx[t])
            if i + 1 < n:
                s.append(i + 1)
        else:
            if i + 1 < n:
                s.append(i + 1)
        succ.append(s)
    # RAW / LOAD dataflow: register -> VALU instructions since it was last written; register + RD -> since last read
    raw_in = [None] * n
    war_in = [None] * n
    raw_in[0] = {}
    war_in[0] = {}
    hits = {}  # noqa: F841

    def join_raw(a, b):
        if a is None:
            return dict(b)
        c = dict(a)
        for r, g in b.items():
            if r not in c or g < c[r]:
                c[r] = g
        return c

    def join_war(a, b):
        if a is None:
            return dict(b)
        c = dict(a)
        for r, v in b.items():
            if r not in c:
                c[r] = v
            else:
                o = c[r]
                c[r] = tuple(min(p, q) for p, q in zip(o[:2], v[:2])) + (o[2] | v[2],)
        return c

    def step(i, rs, ws, record):
        x = ins[i][0]
        op = x.op
        rs = dict(rs)
        ws = dict(ws)
        fix_va = None
        fix_vm = False
        if op == "s_wait_alu":
            va, vm = parse_depctr(x.args)
            if va is not None:
                rs = {r: g for r, g in rs.items() if g < va}
            if vm is not None:
                ws = {r: v for r, v in ws.items() if v[1] < vm}
            return rs, ws, None, False
        if op.startswith("s_wait_") and re.match(r"\s*(0x0|0)\s*$", x.args):
            cov = {
                "s_wait_loadcnt": {"load"},
                "s_wait_storecnt": {"store"},
                "s_wait_dscnt": {"ds"},
                "s_wait_loadcnt_dscnt": {"load", "ds"},
                "s_wait_storecnt_dscnt": {"store", "ds"},
            }.get(op)
            if cov:
                ws = {r: (v[0], v[1], v[2] - cov) for r, v in ws.items()}
                ws = {r: v for r, v in ws.items() if v[2]}
        if op.startswith(MEM_PREFIX):
            src = mem_srcs(x)
            bad = [rs[r] for r in src if r in rs]
            late = [rs[k] for r in slots(x)[0] for k in (r, r + RD) if k in rs]
            if bad or late:
                k = min(bad + late)
                fix_va = (k, "RAW" if bad and min(bad) == k else "LOAD")
                rs = {r: g for r, g in rs.items() if g < k}
            ws = {r: (v[0] + 1, v[1] + 1, v[2]) for r, v in ws.items()}
            ws = {r: v for r, v in ws.items() if v[1] <= WAR_WINDOW_MEM and v[0] <= WAR_WINDOW_INS}
            t = memtype(op)
            for r in src:
                ws[r] = (0, 0, frozenset({t}))
            return rs, ws, fix_va, False
        if op.startswith("v_") and op != "v_nop":
            d = valu_dsts(x)
            if d & set(ws):
                fix_vm = True
                ws = {}
            c = va_count(op)
            rs = {r: g + c for r, g in rs.items() if g + c <= RAW_WINDOW}
            for r in valu_srcs(x):
                rs[r + RD] = 0
            for r in d:
                rs[r] = 0
        ws = {r: (v[0] + 1, v[1], v[2]) for r, v in ws.items() if v[0] + 1 <= WAR_WINDOW_INS}
        return rs, ws, None, fix_vm

    # fix war tuple: (instr_since, mem_since, types frozenset)
    work = [0]
    inq = {0}
    it = 0
    while work and it < 200000:
        it += 1
        i = work.pop()
        inq.discard(i)
        rs, ws, _, _ = step(i, raw_in[i], war_in[i], False)
        for s in succ[i]:
            nr = join_raw(raw_in[s], rs)
            nw = join_war(war_in[s], ws)
            if nr != raw_in[s] or nw != war_in[s]:
                raw_in[s], war_in[s] = nr, nw
                if s not in inq:
                    work.append(s)
                    inq.add(s)
    out = []
    for i in range(n):
        if raw_in[i] is None:
            continue
        _, _, va, vm = step(i, raw_in[i], war_in[i], True)
        if va is not None:
            out.append((va[1], ins[i][0].off, va[0]))
        if vm:
            out.append(("WAR", ins[i][0].off, 0))
    return out


def check(ins):
    """-> list of hit dicts for (Ins, branch_target) pairs from disasm()."""
    out = []
    for kind, off, k in analyze(ins):
        fix = "s_wait_alu depctr_vm_vsrc(0)" if kind == "WAR" else f"s_wait_alu depctr_va_vdst({k})"
        x = next(x for x, _ in ins if x.off == off)
        out.append({"kind": kind, "off": off, "ins": f"{x.op} {x.args}", "k": k, "fix": f"{fix} before 0x{off:x}"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objdump", default=os.environ.get("LLVM_OBJDUMP", "llvm-objdump"))
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("bins", nargs="+")
    a = ap.parse_args()
    total = 0
    res = {}
    for p in a.bins:
        h = check(disasm(p, a.objdump))
        res[p] = h
        total += len(h)
        if a.summary:
            print(
                f"{os.path.basename(p)}: "
                + " ".join(f"{k} {sum(x['kind'] == k for x in h)}" for k in ("RAW", "WAR", "LOAD"))
            )
        elif not a.json:
            for x in h:
                print(f"{os.path.basename(p)} {x['kind']} 0x{x['off']:x}: {x['ins']}   fix: {x['fix']}")
    if a.json:
        json.dump(res, sys.stdout, indent=1)
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
