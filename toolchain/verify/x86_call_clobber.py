#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""x86_call_clobber.py - host code check: a register is read after a call clobbered it.

The engines are hand-written x86-64, so nothing keeps a value alive across a call for the author. This
reads the disassembly of an engine object (GNU objdump) and follows every path through every function:

  * a call into another object clobbers rcx, rsi, rdi and r8..r11; rax and rdx hold what it returns
    (System V AMD64). kfd_enqueue returns in rax only and keeps rbx, rbp and r12..r15 (its header in
    arch/gfx1201/runtime/kfd.asm), so it clobbers rdx as well;
  * a function of the object clobbers what the calls inside it clobbered and it did not write again
    before it returned. What it writes itself is taken as its result;
  * syscall clobbers rcx and r11;
  * a read of a clobbered register is a finding.

Not checked: the arguments a callee reads, memory, flags and vector registers. A register that a
function writes on one of its paths counts as written by it. A path ends at the exit system call.

Usage: x86_call_clobber.py [--objdump OBJDUMP] OBJ...       status 1 on a finding, 2 on an error
"""

import argparse
import bisect
import re
import subprocess
import sys

CANON = {}
for _n in ("ax", "cx", "dx", "bx"):
    for _a in (f"r{_n}", f"e{_n}", _n, f"{_n[0]}l", f"{_n[0]}h"):
        CANON[_a] = f"r{_n}"
for _n in ("si", "di", "bp", "sp"):
    for _a in (f"r{_n}", f"e{_n}", _n, f"{_n}l"):
        CANON[_a] = f"r{_n}"
for _i in range(8, 16):
    for _a in ("", "d", "w", "b"):
        CANON[f"r{_i}{_a}"] = f"r{_i}"

EXTERN_KILLS = frozenset(("rcx", "rsi", "rdi", "r8", "r9", "r10", "r11"))
EXTERN_RESULTS = frozenset(("rax", "rdx"))
# name -> (clobbered, results) of a function in another object whose contract is not the convention's
CONTRACTS = {"kfd_enqueue": (EXTERN_KILLS | {"rdx"}, frozenset(("rax",)))}

PREFIXES = ("rep", "repz", "repe", "repnz", "repne", "lock", "data16", "cs", "ds", "es", "fs", "gs", "ss")
NO_OPERAND_EFFECT = {"ret", "nop", "pause", "lfence", "sfence", "mfence", "cld", "std", "endbr64", "ud2"}
WRITES_DST = {"mov", "movzx", "movsx", "movsxd", "movabs", "lea", "pop"}
READS_AND_WRITES_DST = {"add", "sub", "and", "or", "xor", "adc", "sbb", "shl", "shr", "sar", "rol", "ror", "inc", "dec"}
READS_AND_WRITES_DST |= {"neg", "not", "xchg", "bts", "btr", "shld", "shrd"}
READS_ALL = {"cmp", "test", "push", "bt"}
# vector instructions that write their first operand when it is a general register
VECTOR_TO_GPR = re.compile(r"^v?(?:movd|movq|cvtt?s[sd]2si|pextr[bwdq]|movmskp[sd]|pmovmskb)$")
# string instructions: (read, written); rcx joins both under a rep prefix
STRING = {
    "movs": ({"rsi", "rdi"}, {"rsi", "rdi"}),
    "cmps": ({"rsi", "rdi"}, {"rsi", "rdi"}),
    "stos": ({"rax", "rdi"}, {"rdi"}),
    "scas": ({"rax", "rdi"}, {"rdi"}),
    "lods": ({"rsi"}, {"rax", "rsi"}),
}

WORD = re.compile(r"[a-z][a-z0-9]*")
VECTOR_REG = re.compile(r"\b[xyz]mm\d+\b")
SYMBOL_LINE = re.compile(r"^([0-9a-f]+) <(.+)>:$")
INSN_LINE = re.compile(r"^\s*([0-9a-f]+):\t(.*)$")
RELOC_LINE = re.compile(r"^\s+[0-9a-f]+: R_X86_64_\S+\s+(\S+?)(?:[-+]0x[0-9a-f]+)?$")
BRANCH_TARGET = re.compile(r"^([0-9a-f]+)$")
# what objdump adds to an operand: its size, and the symbol an address belongs to
OPERAND_NOTES = re.compile(r"\b(?:[xyz]mmword|[dqt]?word|byte) ptr\b|<[^>]*>")


class CheckError(Exception):
    pass


def regs_in(text):
    return {CANON[w] for w in WORD.findall(text) if w in CANON}


def split_operands(text):
    ops, depth, cur = [], 0, ""
    for ch in text:
        depth += (ch == "[") - (ch == "]")
        if ch == "," and depth == 0:
            ops.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        ops.append(cur.strip())
    return ops


def effects(mnemonic, rep, ops):
    """(registers read, registers written) by one instruction that is not a call or a branch."""
    if mnemonic in NO_OPERAND_EFFECT:
        return set(), set()
    if mnemonic == "syscall":
        # how many of rdi, rsi, rdx, r10, r8, r9 it reads depends on the call number
        return {"rax"}, {"rax"}
    if mnemonic in STRING and not any(VECTOR_REG.search(o) for o in ops):
        reads, writes = STRING[mnemonic]
        return (reads | {"rcx"}, writes | {"rcx"}) if rep else (set(reads), set(writes))
    reads = set()
    for op in ops:
        if "[" in op:
            reads |= regs_in(op[op.index("[") :])
    plain = [None if "[" in op else regs_in(op) for op in ops]  # None: a memory operand
    dst = plain[0] if plain and plain[0] is not None else set()
    rest = set().union(*[p for p in plain[1:] if p])
    if any(VECTOR_REG.search(o) for o in ops):
        if VECTOR_TO_GPR.match(mnemonic) and dst:
            return reads | rest, dst
        return reads | dst | rest, set()
    if mnemonic in ("div", "idiv"):
        return reads | dst | {"rax", "rdx"}, {"rax", "rdx"}
    if mnemonic == "mul" or (mnemonic == "imul" and len(ops) == 1):
        return reads | dst | {"rax"}, {"rax", "rdx"}
    if mnemonic in ("cqo", "cdq", "cwd"):
        return {"rax"}, {"rdx"}
    if mnemonic in ("cdqe", "cwde", "cbw"):
        return {"rax"}, {"rax"}
    if mnemonic == "imul":
        return (reads | rest, dst) if len(ops) == 3 else (reads | dst | rest, dst)
    if mnemonic in WRITES_DST or mnemonic.startswith("set"):
        return reads | rest, dst
    if mnemonic.startswith("cmov"):
        return reads | dst | rest, dst
    if mnemonic in READS_AND_WRITES_DST:
        if mnemonic in ("xor", "sub") and len(ops) == 2 and ops[0] == ops[1] and dst:
            return reads, dst  # the zeroing idiom reads nothing
        if mnemonic == "xchg":
            return reads | dst | rest, dst | rest
        return reads | dst | rest, dst
    if mnemonic in READS_ALL:
        return reads | dst | rest, set()
    raise CheckError(f"instruction not in the table of x86_call_clobber.py: {mnemonic} {', '.join(ops)}")


class Insn:
    __slots__ = ("addr", "extern", "mnemonic", "ops", "rep", "target", "text")

    def __init__(self, addr, text):
        self.addr, self.text = addr, " ".join(text.split("#")[0].split())
        words = self.text.split()
        self.rep = any(w.startswith("rep") for w in words[:-1] if w in PREFIXES)
        while len(words) > 1 and words[0] in PREFIXES:
            words.pop(0)
        self.mnemonic = words[0]
        rest = OPERAND_NOTES.sub("", " ".join(words[1:]).lower()).strip()
        self.target = self.extern = None
        self.ops = []
        if self.is_branch():
            m = BRANCH_TARGET.match(rest)
            if m:
                self.target = int(m.group(1), 16)
        else:
            self.ops = split_operands(rest)

    def is_branch(self):
        return self.mnemonic == "call" or self.mnemonic.startswith("j") or self.mnemonic.startswith("loop")


class Obj:
    def __init__(self, path, objdump="objdump"):
        self.path = path
        cmd = [objdump, "-d", "-r", "--no-show-raw-insn", "-M", "intel", "-j", ".text", path]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError) as e:
            raise CheckError(f"{' '.join(cmd)}: {getattr(e, 'stderr', '') or e}") from e
        self.insns, self.syms = [], {}
        for line in out.splitlines():
            m = SYMBOL_LINE.match(line)
            if m:
                self.syms.setdefault(int(m.group(1), 16), m.group(2))
                continue
            m = INSN_LINE.match(line)
            if m and m.group(2).strip():
                self.insns.append(Insn(int(m.group(1), 16), m.group(2)))
                continue
            m = RELOC_LINE.match(line)
            if m and self.insns and self.insns[-1].is_branch():
                self.insns[-1].extern = m.group(1)
        if not self.insns:
            raise CheckError(f"{path}: no code in .text")
        self.index = {ins.addr: i for i, ins in enumerate(self.insns)}
        self.sym_addrs = sorted(self.syms)
        self.summaries = {}
        self.findings = {}

    def where(self, addr):
        i = bisect.bisect_right(self.sym_addrs, addr) - 1
        if i < 0:
            return hex(addr)
        base = self.sym_addrs[i]
        return self.syms[base] + (f"+0x{addr - base:x}" if addr != base else "")

    def no_return(self, i):
        """exit and exit_group: the call number 60 or 231 is loaded right in front of the syscall"""
        if self.insns[i].mnemonic != "syscall" or i == 0:
            return False
        prev = self.insns[i - 1]
        if prev.mnemonic != "mov" or len(prev.ops) != 2:
            return False
        return prev.ops[0] in ("eax", "rax") and prev.ops[1] in ("0x3c", "0xe7")

    def callee(self, ins):
        """(clobbered, results, name) of the function a call or a tail jump goes to."""
        if ins.extern is None and ins.target in self.index:
            kills, writes = self.summary(self.index[ins.target])
            return kills, writes, self.where(ins.target)
        kills, results = CONTRACTS.get(ins.extern, (EXTERN_KILLS, EXTERN_RESULTS))
        return kills, results, ins.extern or "an address in a register or in memory"

    def summary(self, entry):
        """(clobbered when it returns, written) for the function at instruction `entry`; records its findings."""
        if entry in self.summaries:
            return self.summaries[entry]
        self.summaries[entry] = (frozenset(), frozenset())  # what a call back into it sees meanwhile
        states = {entry: {}}  # instruction -> {clobbered register: (address of the call, its callee)}
        work = [entry]
        exit_kills, written = {}, set()

        def reach(i, state):
            if i >= len(self.insns):
                return
            have = states.get(i)
            if have is None:
                states[i] = dict(state)
                work.append(i)
            elif not state.keys() <= have.keys():
                for reg, site in state.items():
                    have.setdefault(reg, site)
                work.append(i)

        def apply_call(ins, state):
            kills, results, name = self.callee(ins)
            written.update(results)
            for reg in results:
                state.pop(reg, None)
            for reg in kills:
                state[reg] = (ins.addr, name)

        while work:
            i = work.pop()
            ins = self.insns[i]
            state = dict(states[i])
            if ins.mnemonic == "call":
                apply_call(ins, state)
                reach(i + 1, state)
            elif ins.mnemonic == "jmp":
                if ins.extern is None and ins.target in self.index:
                    reach(self.index[ins.target], state)
                else:  # a tail call: the callee returns for this function
                    apply_call(ins, state)
                    exit_kills.update(state)
            elif ins.mnemonic == "ret":
                exit_kills.update(state)
            elif ins.is_branch():
                if ins.target in self.index:
                    reach(self.index[ins.target], state)
                reach(i + 1, state)
            else:
                reads, writes = effects(ins.mnemonic, ins.rep, ins.ops)
                for reg in sorted(reads & state.keys()):
                    site, name = state[reg]
                    self.findings.setdefault(
                        (ins.addr, reg),
                        f"{self.where(ins.addr)}: `{ins.text}` reads {reg}, which the call to {name} "
                        f"at {self.where(site)} clobbered",
                    )
                written |= writes
                for reg in writes:
                    state.pop(reg, None)
                if ins.mnemonic == "syscall":
                    state["rcx"] = state["r11"] = (ins.addr, "the kernel")
                if not self.no_return(i):
                    reach(i + 1, state)
        self.summaries[entry] = (frozenset(exit_kills), frozenset(written))
        return self.summaries[entry]

    def check(self):
        """Every function: the labels that are not local to another one, and every call target."""
        entries = {self.index[a] for a, name in self.syms.items() if "." not in name and a in self.index}
        for ins in self.insns:
            if ins.mnemonic == "call" and ins.extern is None and ins.target in self.index:
                entries.add(self.index[ins.target])
        for entry in sorted(entries):
            self.summary(entry)
        return [self.findings[k] for k in sorted(self.findings)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--objdump", default="objdump", help="GNU objdump (default: objdump)")
    ap.add_argument("objects", nargs="+", metavar="OBJ")
    args = ap.parse_args(argv)
    status = 0
    for path in args.objects:
        try:
            obj = Obj(path, args.objdump)
            findings = obj.check()
        except CheckError as e:
            print(f"x86_call_clobber: {path}: {e}", file=sys.stderr)
            return 2
        for line in findings:
            print(f"{path}: {line}")
        print(f"{path}: {len(obj.insns)} instructions, {len(obj.summaries)} functions: ", end="")
        print("OK" if not findings else f"{len(findings)} read(s) of a clobbered register")
        status |= bool(findings)
    return status


if __name__ == "__main__":
    sys.exit(main())
