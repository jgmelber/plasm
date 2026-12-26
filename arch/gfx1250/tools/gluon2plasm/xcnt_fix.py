# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Find and fix gfx1250 xcnt WAR hazards the compiler leaves after async-to-LDS loads.

Triton 3.8 and 3.9 (AMD LLVM 24) emit global_load_async_to_lds followed by a write to its address
registers with no s_wait_xcnt between them. On MI455X that hung every Ergo MoE up kernel on its last K
iteration (found 2026-12-17 by bisecting with early exits); an s_wait_xcnt 0 after the load fixes it.
LLVM puts that wait behind plain loads and stores, for every register operand; it only forgets the async ones.

Reads plasm macro asm (objdump text in each line's trailing comment; lines without one are skipped). From each
global_load_async_to_lds it follows all paths (branches, loop back edges). A VALU, SALU, scalar-load or LDS-load
write to an operand of the load (global address VGPRs, LDS address VGPR, SGPR base) before s_wait_xcnt 0 or
s_wait_asynccnt 0 is reported, and --fix inserts G1250_S_WAIT_XCNT 0x0 after the load. A later global load may
overwrite them (LLVM's rule: vector memory operations are translated in order). regen.sh runs it with --fix after the import.

usage: xcnt_fix.py [--fix] kernel.asm...
"""

import re
import sys
from pathlib import Path

RX_TXT = re.compile(r";\s*[0-9a-f]+:\s*(\S+)\s*(.*)$")
RX_LABEL = re.compile(r"\s*([.\w]+):")
RX_REG = re.compile(r"([vs])(?:\[(\d+):(\d+)\]|(\d+))$")
RX_MSB = re.compile(r"\bG1250_S_SET_VGPR_MSB\s+(\w+)")
FIX = "    G1250_S_WAIT_XCNT 0x0                                                      ; plasm: xcnt WAR fix"
# scalar instructions without a destination (their first operand is a source)
NO_DST = (
    "s_cmp",
    "s_bitcmp",
    "s_wait",
    "s_set",
    "s_barrier",
    "s_sendmsg",
    "s_branch",
    "s_cbranch",
    "s_delay",
    "s_endpgm",
    "s_nop",
    "s_prefetch",
    "s_clause",
    "s_dcache",
    "s_icache",
    "s_sleep",
)


def regs(text, bank=0):
    """registers of one operand: ("v", number with its bank) or ("s", number)"""
    m = RX_REG.match(re.sub(r"/\*.*?\*/", "", text).strip())
    if not m:
        return set()
    lo, hi = (int(m[2]), int(m[3])) if m[2] else (int(m[4]), int(m[4]))
    return {(m[1], r + (bank << 8 if m[1] == "v" else 0)) for r in range(lo, hi + 1)}


def operands(args):
    return [a.split()[0] if a.split() else "" for a in re.sub(r"/\*.*?\*/", "", args).split(",")]


def dst_regs(op, args, msb):
    """registers an instruction overwrites; msb: s_set_vgpr_msb state, bits 7:6 = bank of the destination"""
    if op.startswith(("global_", "buffer_", "tensor_", "ds_store") + NO_DST):
        return set()
    out = set()
    for half in args.split("::"):
        half = re.sub(r"^\s*v_dual_\w+\s+", "", half)
        ops = operands(half)
        out |= regs(ops[0], msb >> 6)
        if op.startswith("v_") and "_co_" in op and len(ops) > 1:  # carry out
            out |= regs(ops[1])
    return out


def overwrite(lines, i, label, msb):
    """line of the first write to an operand of the async load in line i that no wait precedes, or None"""
    a = operands(RX_TXT.search(lines[i])[2])  # LDS address, global address, SGPR base
    live = regs(a[0], msb[i] >> 6) | regs(a[1], msb[i] & 3) | regs(a[2])
    todo, seen = [i + 1], set()
    while todo:
        j = todo.pop()
        if j in seen or j >= len(lines):
            continue
        seen.add(j)
        c = lines[j].split(";")[0]
        if re.search(r"_S_WAIT_(XCNT|ASYNCCNT) +0(x0)?\s*$", c) or "S_ENDPGM" in c:
            continue
        t = RX_TXT.search(lines[j])
        if t and dst_regs(t[1], t[2], msb[j]) & live:
            return j
        if "BRANCH" in c and c.split()[-1] in label:
            todo.append(label[c.split()[-1]])
        if "BRANCH" not in c or "CBRANCH" in c:
            todo.append(j + 1)
    return None


def check(path, fix):
    lines = Path(path).read_text().split("\n")
    hits = []
    loads = [i for i, l in enumerate(lines) if (t := RX_TXT.search(l)) and t[1].startswith("global_load_async_to_lds")]
    for i in reversed(loads):  # last first: its wait may cover the loads before it
        label, msb, mode = {}, [], 0
        for n, l in enumerate(lines):  # the bank state in file order holds on every path
            if m := RX_LABEL.match(l):
                label[m[1]] = n
            msb.append(mode)
            if m := RX_MSB.search(l.split(";")[0]):
                mode = int(m[1], 0) & 255
        j = overwrite(lines, i, label, msb)
        if j is not None:
            hits.append(f"{path}:{i + 1}: operand of an async load overwritten: {lines[j].split(';')[-1].strip()}")
            lines.insert(i + 1, FIX)
    for h in reversed(hits):
        print(h)
    if fix and hits:
        Path(path).write_text("\n".join(lines))
    return len(hits)


if __name__ == "__main__":
    fix = "--fix" in sys.argv
    files = [a for a in sys.argv[1:] if a != "--fix"]
    total = sum(check(f, fix) for f in files)
    print(f"{total} hazard(s) in {len(files)} file(s)")
