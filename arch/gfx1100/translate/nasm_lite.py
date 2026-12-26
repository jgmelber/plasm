#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline census helper: a small NASM preprocessor/assembler for Plasm kernel files.

It supports only what Plasm's GPU kernel files use: %include, %define (object- and
function-like), %assign, %macro/%endmacro with %1..%N, %%local labels and %+, %rep/%endrep,
%if/%else/%endif, labels, $, bits, times, db/dw/dd/dq. It records every call of a "leaf"
macro (a macro whose body has only data directives) with its evaluated arguments and the
words it emits. That trace gives instruction forms and counts without NASM or LLVM.

It is NOT the build path: build_kernels.sh uses real NASM and LLVM. On the box, the trace's
bytes can be compared with NASM's output (`nasm_lite.py --bin`) to check this tool.

usage: python3 -I nasm_lite.py <kernel.asm> <include_dir[:include_dir...]> [--bin out.bin] [--trace out.tsv]
"""

import os
import re
import struct
import sys
from pathlib import Path


class NasmError(Exception):
    pass


TOK = re.compile(
    r"\s*(0x[0-9A-Fa-f_]+|\d[\d_]*|\$\$|\$|[A-Za-z_.@][A-Za-z0-9_.@#$~]*|<<|>>|==|!=|<=|>=|&&|\|\||//|[-+*/%&|^~()!<>,?:])"
)


def strip_comment(line):
    out, q = [], None
    for ch in line:
        if q:
            out.append(ch)
            if ch == q:
                q = None
            continue
        if ch in "\"'":
            q = ch
        if ch == ";":
            break
        out.append(ch)
    return "".join(out).rstrip()


def split_args(s):
    out, depth, cur = [], 0, []
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    last = "".join(cur).strip()
    if last or out:
        out.append(last)
    return out


def ternary(toks):
    # NASM 'c ? a : b' (lowest precedence) -> Python '(a if c else b)', recursively
    depth = 0
    for k, t in enumerate(toks):
        if t == "(":
            depth += 1
        elif t == ")":
            depth -= 1
        elif t == "?" and depth == 0:
            d2 = 0
            nest = 0
            for j in range(k + 1, len(toks)):
                u = toks[j]
                if u == "(":
                    d2 += 1
                elif u == ")":
                    d2 -= 1
                elif u == "?" and d2 == 0:
                    nest += 1
                elif u == ":" and d2 == 0:
                    if nest:
                        nest -= 1
                        continue
                    c, a, b = toks[:k], toks[k + 1 : j], toks[j + 1 :]
                    return ["(("] + ternary(a) + [") if ("] + ternary(c) + [") else ("] + ternary(b) + ["))"]
            raise NasmError("bad ternary")
    out = []
    # parenthesised sub-expressions may hold their own ternaries
    k = 0
    while k < len(toks):
        if toks[k] == "(":
            d, j = 1, k + 1
            while d:
                if toks[j] == "(":
                    d += 1
                elif toks[j] == ")":
                    d -= 1
                j += 1
            out += ["("] + ternary(toks[k + 1 : j - 1]) + [")"]
            k = j
        else:
            out.append(toks[k])
            k += 1
    return out


class Macro:
    def __init__(self, name, nmin, nmax, body):
        self.name, self.nmin, self.nmax, self.body = name, nmin, nmax, body
        self.leaf = all(re.match(r"^\s*(dd|dw|db|dq|times)\b", l) or not l.strip() for l in body)


class Asm:
    def __init__(self, incdirs):
        self.incdirs = incdirs
        self.reset()

    def reset(self):
        self.defs = {}  # name -> (params or None, body)
        self.assigns = {}
        self.macros = {}  # name -> list of Macro (overload by arg count)
        self.out = bytearray()
        self.trace = []  # (addr, macro, args, words, stack)
        self.labels = getattr(self, "labels", {})
        self.new_labels = {}
        self.last_global = ""
        self.uniq = 0
        self.stack = []

    # ---------------- expression evaluation ----------------
    def subst_defs(self, s, depth=0):
        if depth > 50:
            raise NasmError("define recursion")
        changed = True
        while changed:
            changed = False
            for name, (params, body) in self.defs.items():
                if params is None:
                    ns = re.sub(r"(?<![\w.$])" + re.escape(name) + r"(?![\w])", "(" + body + ")", s)
                else:
                    pat = re.compile(r"(?<![\w.$])" + re.escape(name) + r"\s*\(")
                    ns = s
                    m = pat.search(ns)
                    while m:
                        i = m.end()
                        dpt, j = 1, i
                        while dpt:
                            if ns[j] == "(":
                                dpt += 1
                            elif ns[j] == ")":
                                dpt -= 1
                            j += 1
                        args = split_args(ns[i : j - 1])
                        b = body
                        for p, a in zip(params, args):
                            b = re.sub(r"(?<![\w.$])" + re.escape(p) + r"(?![\w])", "(" + a + ")", b)
                        ns = ns[: m.start()] + "(" + b + ")" + ns[j:]
                        m = pat.search(ns)
                if ns != s:
                    s = ns
                    changed = True
        return s

    def eval(self, expr):
        s = self.subst_defs(expr)
        toks = []
        pos = 0
        s = s.strip()
        while pos < len(s):
            m = TOK.match(s, pos)
            if not m:
                raise NasmError("bad expression %r" % expr)
            t = m.group(1)
            pos = m.end()
            toks.append(t)
        py = []
        for t in toks:
            if re.match(r"^(0x[0-9A-Fa-f_]+|\d[\d_]*)$", t):
                py.append(str(int(t.replace("_", ""), 0)))
            elif t == "$":
                py.append(str(len(self.out)))
            elif t == "$$":
                py.append("0")
            elif re.match(r"^[A-Za-z_.@]", t):
                if t in self.assigns:
                    py.append("(%d)" % self.assigns[t])
                else:
                    lab = self.full_label(t)
                    if lab in self.new_labels:
                        py.append(str(self.new_labels[lab]))
                    elif lab in self.labels:
                        py.append(str(self.labels[lab]))
                    else:
                        self.unresolved = True
                        py.append("0")
            elif t == "/" or t == "//":
                py.append("//")
            elif t == "&&":
                py.append(" and ")
            elif t == "||":
                py.append(" or ")
            elif t == "!":
                py.append(" not ")
            else:
                py.append(t)
        py = ternary(py)
        try:
            v = eval(" ".join(py), {"__builtins__": {}}, {})
        except Exception as e:
            raise NasmError("cannot evaluate %r -> %r: %s" % (expr, "".join(py), e)) from e
        return int(v)

    def full_label(self, t):
        if t.startswith("."):
            return self.last_global + t
        return t

    # ---------------- line processing ----------------
    def run_file(self, path):
        lines = Path(path).read_text().split("\n")
        self.run_lines([strip_comment(l) for l in lines], path)

    def find_include(self, name, cur):
        for d in [os.getcwd()] + self.incdirs:
            p = os.path.normpath(os.path.join(d, name))
            if os.path.exists(p):
                return p
        raise NasmError("include %s not found" % name)

    def run_lines(self, lines, where):
        i = 0
        n = len(lines)
        while i < n:
            line = lines[i]
            s = line.strip()
            i += 1
            if not s:
                continue
            low = s.lower()
            if low.startswith("%macro"):
                parts = s.split()
                name = parts[1]
                rng = parts[2]
                if "-" in rng:
                    a, b = rng.split("-")
                    nmin, nmax = int(a), (int(b) if b != "*" else 99)
                else:
                    nmin = nmax = int(rng)
                body, depth = [], 1
                while True:
                    l2 = lines[i]
                    i += 1
                    t2 = l2.strip().lower()
                    if t2.startswith("%macro"):
                        depth += 1
                    elif t2.startswith("%endmacro"):
                        depth -= 1
                        if depth == 0:
                            break
                    body.append(l2)
                lst = [m for m in self.macros.get(name, []) if not (m.nmin == nmin and m.nmax == nmax)]
                lst.append(Macro(name, nmin, nmax, body))
                self.macros[name] = lst
                continue
            if low.startswith("%rep"):
                cnt = self.eval(s[4:])
                body, depth = [], 1
                while True:
                    l2 = lines[i]
                    i += 1
                    t2 = l2.strip().lower()
                    if t2.startswith("%rep"):
                        depth += 1
                    elif t2.startswith("%endrep"):
                        depth -= 1
                        if depth == 0:
                            break
                    body.append(l2)
                for _ in range(cnt):
                    self.run_lines(body, where)
                continue
            if low.startswith("%if"):
                cond = self.eval(s[3:])
                tb, fb, depth, cur = [], [], 1, None
                cur = tb
                while True:
                    l2 = lines[i]
                    i += 1
                    t2 = l2.strip().lower()
                    if t2.startswith("%if"):
                        depth += 1
                    elif t2.startswith("%endif"):
                        depth -= 1
                        if depth == 0:
                            break
                    elif t2.startswith("%else") and depth == 1:
                        cur = fb
                        continue
                    elif t2.startswith("%elif"):
                        raise NasmError("%elif not supported")
                    cur.append(l2)
                self.run_lines(tb if cond else fb, where)
                continue
            if low.startswith("%include"):
                name = re.search(r'"([^"]+)"', s).group(1)
                self.run_file(self.find_include(name, where))
                continue
            if low.startswith("%assign"):
                parts = s.split(None, 2)
                self.assigns[self.cat(parts[1])] = self.eval(parts[2])
                continue
            if low.startswith(("%define", "%xdefine")):
                m = re.match(r"%x?define\s+([A-Za-z_][\w]*)(\(([^)]*)\))?\s*(.*)$", s, re.IGNORECASE)
                params = [p.strip() for p in m.group(3).split(",")] if m.group(2) else None
                self.defs[m.group(1)] = (params, m.group(4))
                continue
            if low.startswith("%"):
                raise NasmError("directive not supported: %s" % s)
            self.statement(self.inline_eval(s))

    def inline_eval(self, s):
        while "%[" in s:
            i = s.index("%[")
            j = s.index("]", i)
            s = s[:i] + str(self.eval(s[i + 2 : j])) + s[j + 1 :]
        return s

    def cat(self, s):
        # resolve %+ concatenation: expand assigns adjacent to %+
        if "%+" not in s:
            return s
        parts = [p.strip() for p in s.split("%+")]
        out = []
        for p in parts:
            if p in self.assigns:
                out.append(str(self.assigns[p]))
            else:
                out.append(p)
        return "".join(out)

    def statement(self, s):
        # label?
        m = re.match(r"^([A-Za-z_.@?][\w.@?$#~]*(?:\s*%\+\s*[\w.]+)*)\s*:\s*(.*)$", s)
        if m and not s.lower().startswith("times"):
            lab = self.cat(m.group(1))
            full = self.full_label(lab)
            if not lab.startswith("."):
                self.last_global = lab
                full = lab
            self.new_labels[full] = len(self.out)
            self.trace.append((len(self.out), ".LABEL", [], [], full))
            s = m.group(2).strip()
            if not s:
                return
        parts = s.split(None, 1)
        op = parts[0]
        rest = parts[1] if len(parts) > 1 else ""
        lop = op.lower()
        if lop == "bits":
            return
        if lop == "times":
            m = re.match(r"^(\(.*?\)|\S+)\s+(.*)$", rest)
            cnt = self.eval(m.group(1))
            for _ in range(cnt):
                self.statement(m.group(2))
            return
        if lop in ("db", "dw", "dd", "dq"):
            size = {"db": 1, "dw": 2, "dd": 4, "dq": 8}[lop]
            for a in split_args(rest):
                v = self.eval(a) & ((1 << (8 * size)) - 1)
                self.out += v.to_bytes(size, "little")
            return
        if op in self.macros:
            args = split_args(rest) if rest.strip() else []
            args = [self.cat(a) for a in args]
            cands = [mm for mm in self.macros[op] if mm.nmin <= len(args) <= mm.nmax]
            if not cands:
                raise NasmError("macro %s with %d args" % (op, len(args)))
            mac = cands[-1]
            self.uniq += 1
            u = self.uniq
            body = []
            for l in mac.body:
                l = re.sub(r"%%([\w.]+)", lambda mm: "..@%d.%s" % (u, mm.group(1)), l)
                for k in range(len(args), 0, -1):
                    l = l.replace("%%%d" % k, args[k - 1])
                body.append(strip_comment(l))
            start = len(self.out)
            self.stack.append(op)
            if mac.leaf:
                vals = []
                for a in args:
                    try:
                        vals.append(self.eval(a))
                    except NasmError:
                        vals.append(None)
                self.run_lines(body, op)
                words = (
                    [struct.unpack_from("<I", self.out, o)[0] for o in range(start, len(self.out), 4)]
                    if (len(self.out) - start) % 4 == 0
                    else []
                )
                self.trace.append((start, op, vals, words, "/".join(self.stack[:-1])))
            else:
                self.run_lines(body, op)
            self.stack.pop()
            return
        raise NasmError("unknown statement: %s" % s)


def assemble(path, incdirs):
    a = Asm(incdirs)
    a.labels = {}
    for _ in range(2):  # pass 1 collects labels, pass 2 resolves forward references
        a.unresolved = False
        a.reset()
        a.run_file(path)
        a.labels = dict(a.new_labels)
    if a.unresolved:
        raise NasmError("unresolved symbols after pass 2")
    return a


def main(argv):
    path, inc = argv[1], argv[2]
    a = assemble(path, inc.split(os.pathsep))
    if "--bin" in argv:
        Path(argv[argv.index("--bin") + 1]).write_bytes(bytes(a.out))
    if "--trace" in argv:
        with open(argv[argv.index("--trace") + 1], "w") as f:
            f.writelines(
                "%d\t%s\t%s\t%s\t%s\n"
                % (
                    addr,
                    op,
                    ",".join("" if v is None else str(v) for v in vals),
                    " ".join("%08x" % w for w in words),
                    st,
                )
                for addr, op, vals, words, st in a.trace
            )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
