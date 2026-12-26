# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""asm.py: instruction emitter of the monokernel.

Instructions are written in LLVM syntax (`a.i("v_add_f32_e32 v5, v1, v2")`); llvm-mc encodes them in one batch at the end and the
.asm file gets `dd` words with the text as a comment, so nasm alone rebuilds it. The emitter keeps three books:
  WMMA spacing     v_nops between a WMMA and the VALU instructions that touch its registers (4, or 5 for A / B of a WMMA)
  tagged loads     need(tag) / dneed(tag): the smallest s_wait_loadcnt / s_wait_dscnt that covers the last load with that tag,
                   over forward branches too; back edges are checked
  EXEC             exec_() puts s_wait_xcnt 0 between a global memory instruction and a change of EXEC
VALU <-> memory waits (s_wait_alu) are NOT its job: build.py runs g1250_hazard_fix.py over the finished file."""

import re
import subprocess

LLVM_MC = "/opt/rocm/llvm/bin/llvm-mc"
VGPR_MAX, SGPR_MAX = 256, 106
RX_V = re.compile(r"\bv\[(\d+):(\d+)\]|\bv(\d+)\b")
RX_S = re.compile(r"\bs\[(\d+):(\d+)\]|\bs(\d+)\b")


class V(int):
    """block of n VGPRs starting at this number; v[i] is the i-th register, v.sub(i, n) a part, str(v) the operand text"""

    def __new__(cls, r, n=1):
        o = int.__new__(cls, r)
        o.n = n
        assert 0 <= r and r + n <= VGPR_MAX, (r, n)
        return o

    P = "v"

    def __getitem__(self, i):
        i = i + self.n if i < 0 else i
        assert 0 <= i < self.n, f"{self!s}[{i}]"
        return type(self)(int(self) + i)

    def sub(self, i, n):
        assert 0 <= i and i + n <= self.n, f"{self!s}.sub({i}, {n})"
        return type(self)(int(self) + i, n)

    def __iter__(self):
        return (self[i] for i in range(self.n))

    def __str__(self):
        return f"{self.P}{int(self)}" if self.n == 1 else f"{self.P}[{int(self)}:{int(self) + self.n - 1}]"

    __format__ = lambda self, spec: str(self)
    __repr__ = __str__


class S(V):
    """block of n SGPRs"""

    P = "s"

    def __new__(cls, r, n=1):
        o = int.__new__(cls, r)
        o.n = n
        assert 0 <= r and r + n <= SGPR_MAX, (r, n)
        assert n < 4 or r % 4 == 0, f"s{r}: blocks of 4 and more start at a multiple of 4"
        assert n != 2 or r % 2 == 0, f"s{r}: pairs start at an even register"
        return o


def inline(x):
    """operand text of an integer: inline constant or 32-bit literal"""
    return str(x) if -16 <= x <= 64 else f"0x{x & 0xFFFFFFFF:x}"


STORE_MAX, STORE_LOOP = 60, 32  # at most so many global stores open; bound at every label


class Asm:
    def __init__(self):
        self.out = []  # ('i', llvm text) | ('t', nasm text)
        self.slot, self.wm = 0, []  # VALU slots; recent WMMAs (slot, D, A | B | C)
        self.nstore = 0  # upper bound of the open global stores
        self.q = {"load": {}, "ds": {}}  # tag -> loads issued after it
        self.cnt = {"load": 0, "ds": 0}  # outstanding operations, at most
        self.snap, self.lab = {}, {}
        self.xdirty = False
        self.src = {"g": set(), "ds": set()}  # VGPRs that global / LDS instructions may still have to read
        self.log, self.at = [], {}  # (place, queue, VGPRs a load writes); label -> place
        self.nlab = 0
        self.site = 0

    # ---- text
    def i(self, text):
        """one instruction in LLVM syntax"""
        mn = text.split(None, 1)[0]
        if mn.startswith("v_"):
            self._valu(text, mn)
        self.out.append(("i", text))

    def t(self, text=""):
        """a line of NASM text (labels, comments); no bookkeeping"""
        self.out.append(("t", text))

    def c(self, text):
        self.t(f"; {text}")

    # ---- VALU and WMMA spacing
    def _valu(self, text, mn):
        ops = text.split(None, 1)[1].split(",") if " " in text else []
        regs = lambda s: {
            r for m in RX_V.finditer(s) for r in (range(int(m[1]), int(m[2]) + 1) if m[1] else (int(m[3]),))
        }
        dst = regs(ops[0]) if ops else set()
        src = regs(",".join(ops[1:]))
        wmma = mn.startswith("v_wmma")
        ab = regs(",".join(ops[1:3])) if wmma else None
        need = 0
        for sl, d0, r0 in self.wm:
            if wmma:
                lim = 5 if d0 & ab else (4 if d0 & (src - ab) and not (d0 == dst) else 0)  # noqa: SIM201
                lim = max(lim, 4 if r0 & dst and d0 != dst else 0)
            else:
                lim = 4 if (d0 & (src | dst)) or (r0 & dst) else 0
            need = max(need, lim - (self.slot - sl - 1))
        self._nops(need)
        if wmma:
            self.wm.append((self.slot, dst, src))
        self.slot += 1
        self.wm = [w for w in self.wm if self.slot - w[0] - 1 < 5]

    def _nops(self, n):
        for _ in range(n):
            self.out.append(("i", "v_nop"))
            self.slot += 1

    def _settle(self):
        """no WMMA hazard survives a label or a branch"""
        if self.wm:
            self._nops(max(5 - (self.slot - sl - 1) for sl, _, _ in self.wm))
        self.wm = []

    # ---- labels and branches
    def newlabel(self, name):
        self.nlab += 1
        return f".{name}_{self.nlab}"

    def label(self, name, loads=None):
        """loads: {tag: age} the loop's back edge brings (age = loads issued after it); without it a back edge may bring no load
        that is younger than at the label"""
        self._settle()
        for k in ("load", "ds"):
            st = dict(self.q[k]) if not self.dead() else {}
            for q, cnt in self.snap.get((name, k), ()):
                for tag, age in q.items():
                    st[tag] = min(age, st.get(tag, 1 << 20))
                self.cnt[k] = max(self.cnt[k], cnt)
            if loads and k == "load":
                for tag, age in loads.items():
                    st[tag] = min(age, st.get(tag, 1 << 20))
            self.q[k] = st
            self.lab[(name, k)] = dict(st)
        dead = self.dead()
        for k in ("g", "ds"):
            self.src[k] = (set() if dead else self.src[k]).union(*(x for x in self.snap.get((name, "src" + k), ())))
        n = max([STORE_LOOP] + [0 if dead else self.nstore] + self.snap.get((name, "store"), []))
        self.nstore = self.lab[(name, "store")] = n
        self.xdirty = True
        self.at[name] = len(self.out)
        self.t(f"{name}:")

    def dead(self):
        """the code before this place never falls through"""
        for kind, x in reversed(self.out):
            if kind == "i":
                return x.startswith("s_endpgm")
            if x.strip() and not x.startswith(";"):
                return "R4_S_BRANCH" in x
        return False

    def br(self, cond, target):
        """cond: '', 'scc0', 'scc1', 'vccz', 'vccnz', 'execz', 'execnz'"""
        self._settle()
        for k in ("load", "ds"):
            if (target, k) in self.lab:  # back edge
                at = self.lab[(target, k)]
                for tag, age in self.q[k].items():
                    if tag is not None and (tag not in at or at[tag] > age):  # None: stores, nobody can ask for them
                        raise AssertionError(
                            f"back edge to {target}: {k} '{tag}' is still open (age {age}, at the label {at.get(tag)}); wait for it or declare it in label()"
                        )
            else:
                self.snap.setdefault((target, k), []).append((dict(self.q[k]), self.cnt[k]))
        if (target, "store") in self.lab:
            if self.nstore > self.lab[(target, "store")]:  # stores of a loop must not pile up over its rounds
                self.nstore = self.lab[(target, "store")]
                self.i(f"s_wait_storecnt {self.nstore}")
        else:
            self.snap.setdefault((target, "store"), []).append(self.nstore)
        if any(at > self.at.get(target, 1 << 30) and w & self.src["ds" if k == "g" else "g"] for at, k, w in self.log):
            self.vsrc()  # the next round loads over a register a store of this one may still read
        for k in ("g", "ds"):
            self.snap.setdefault((target, "src" + k), []).append(set(self.src[k]))
        self.t(f"    {'R4_S_BRANCH' if not cond else 'R4_S_CBRANCH_' + cond.upper()} {target}")

    # ---- memory. off: immediate bytes
    def _issue(self, k, tag, limit=60):
        if self.cnt[k] >= limit:
            self.i(f"s_wait_{k}cnt {limit - 12}")
            self._seen(k, limit - 12)
        self.q[k] = {t: n + 1 for t, n in self.q[k].items()}
        self.q[k][tag] = 0
        self.cnt[k] += 1

    def _cross(self, k, reads, writes=None):
        """a load of one queue (k = 'g' global, 'ds' LDS) must not overwrite what the other queue has not read yet;
        g1250_alu_hazards.py does not look for this one"""
        rg = lambda v: set(range(int(v), int(v) + v.n))
        if writes is not None and rg(writes) & self.src["ds" if k == "g" else "g"]:
            self.vsrc()
        if writes is not None:
            self.log.append((len(self.out), k, rg(writes)))
        for v in reads:
            self.src[k] |= rg(v)

    def _seen(self, k, n):
        self.q[k] = {t: a for t, a in self.q[k].items() if a < n}
        self.cnt[k] = min(self.cnt[k], n)

    @staticmethod
    def flags(scope, store=False):
        d = "STORE" if store else "LOAD"
        return {"": "", "DEV": " scope:SCOPE_DEV", "SYS": f" th:TH_{d}_NT_HT scope:SCOPE_SYS"}[scope]

    def load(self, v, va, sb, off=0, tag="load", scope=""):
        """global load of v.n = 1, 2, 4 registers a lane from sb (SGPR pair) + va (VGPR, bytes) + off"""
        assert v.n in (1, 2, 4) and -(1 << 23) <= off < 1 << 23
        self._issue("load", tag)
        self._cross("g", (va,), v)
        self.i(f"global_load_b{32 * v.n} {v}, {va}, {sb} offset:{off}{self.flags(scope)}")
        self.xdirty = True

    def store(self, va, v, sb, off=0, scope="DEV"):
        assert v.n in (1, 2, 4) and -(1 << 23) <= off < 1 << 23
        self._cross("g", (va, v))
        if self.nstore >= STORE_MAX:  # the counter of open stores ends at 63; the drains need it to be right
            self.nstore = STORE_MAX - 12
            self.i(f"s_wait_storecnt {self.nstore}")
        self.nstore += 1
        self.i(f"global_store_b{32 * v.n} {va}, {v}, {sb} offset:{off}{self.flags(scope, True)}")
        self.xdirty = True

    def ds_load(self, v, va, off=0, tag="ds", tr=0):
        """tr = 4: ds_load_tr4_b64"""
        assert v.n in (1, 2, 4) and 0 <= off < 65536
        self._issue("ds", tag)
        self._cross("ds", (va,), v)
        self.i(f"ds_load_{f'tr{tr}_' if tr else ''}b{32 * v.n} {v}, {va} offset:{off}")

    def ds_store(self, va, v, off=0):
        assert v.n in (1, 2, 4) and 0 <= off < 65536
        self._issue("ds", None)
        self._cross("ds", (va, v))
        self.i(f"ds_store_b{32 * v.n} {va}, {v} offset:{off}")

    def ds_op(self, op, va, v, off=0, rtn=None):
        """LDS atomic: op 'add_u32', 'sub_u32', 'or_b64', ..; rtn: VGPR that takes the old value"""
        self._issue("ds", "rtn" if rtn is not None else None)
        self._cross("ds", (va, v), rtn)
        self.i(
            f"ds_{op.replace('_', '_rtn_', 1) if rtn is not None else op} {f'{rtn}, ' if rtn is not None else ''}{va}, {v} offset:{off}"
        )

    def need(self, tag):
        """wait until the last global load with this tag has landed"""
        if tag in self.q["load"]:
            n = self.q["load"][tag]
            self.i(f"s_wait_loadcnt {min(n, 62)}")
            self._seen("load", min(n, 62))

    def dneed(self, tag):
        if tag in self.q["ds"]:
            n = self.q["ds"][tag]
            self.i(f"s_wait_dscnt {min(n, 62)}")
            self._seen("ds", min(n, 62))

    def wait0(self, what):
        """'load', 'ds', 'store', 'km', 'tensor'"""
        self.i(f"s_wait_{what}cnt 0")
        if what == "store":
            self.nstore = 0
        if what in self.q:
            self._seen(what, 0)
        if what == "ds":
            self.src["ds"] = set()

    def vsrc(self):
        """the memory instructions so far have read their VGPRs: these may be overwritten"""
        self.i("s_wait_alu depctr_vm_vsrc(0)")
        self.src = {"g": set(), "ds": set()}

    def s_load(self, d, sb, off):
        """scalar load of d.n dwords; results after wait0('km')"""
        self.i(f"s_load_b{32 * d.n} {d}, {sb}, {inline(off)}")

    # ---- EXEC, scalar helpers
    def exec_(self, x=-1):
        """EXEC = x (SGPR or integer)"""
        if self.xdirty:
            self.i("s_wait_xcnt 0")
            self.xdirty = False
        self.i(f"s_mov_b32 exec_lo, {x if isinstance(x, V) else inline(x)}")

    def smov(self, d, x):
        self.i(f"s_mov_b32 {d}, {x if isinstance(x, V) else inline(x)}")

    def sadd(self, d, a, x):
        self.i(f"s_add_co_u32 {d}, {a}, {x if isinstance(x, V) else inline(x)}")

    def smul(self, d, a, k):
        """d = a * k (integer k); a shift when k is a power of two"""
        if k & (k - 1) == 0 and k:
            self.i(f"s_lshl_b32 {d}, {a}, {k.bit_length() - 1}" if k > 1 else f"s_mov_b32 {d}, {a}")
        else:
            self.i(f"s_mul_i32 {d}, {a}, {inline(k)}")

    def add64(self, d, a, x):
        """SGPR pair d = pair a + u32 x (SGPR or integer)"""
        self.i(f"s_add_co_u32 {d[0]}, {a[0]}, {x if isinstance(x, V) else inline(x)}")
        self.i(f"s_add_co_ci_u32 {d[1]}, {a[1]}, 0")

    # ---- matrix products
    def wmma(self, acc, a, b, first=False):
        """BF16 16x16x32: acc[m][n] += sum_k b[m][k] a[n][k]. Operands a, b (8 VGPRs each): lane l holds row l & 15, columns
        16 (r >> 2) + 8 (l >> 4) + 2 (r & 3), +1 in register r. Result: lane l, register r = m = l & 15, n = 8 (l >> 4) + r"""
        self.i(f"v_wmma_f32_16x16x32_bf16 {acc}, {a}, {b}, {0 if first else acc}")

    def wmma_mx(self, acc, w, x, ws, xs, row1=False, first=False):
        """FP4 w (8 VGPRs) x FP8 x (16 VGPRs) with E8M0 scales ws, xs (one VGPR each), 16x16x128; row1: w scale of the odd block of 16"""
        self.i(
            f"v_wmma_scale_f32_16x16x128_f8f6f4 {acc}, {w}, {x}, {0 if first else acc}, {ws}, {xs} matrix_a_fmt:MATRIX_FMT_FP4"
            + (" matrix_a_scale:MATRIX_SCALE_ROW1" if row1 else "")
        )

    # ---- output
    def encode(self):
        """-> NASM lines"""
        texts = list(dict.fromkeys(x for k, x in self.out if k == "i"))
        r = subprocess.run(  # noqa: PLW1510
            [LLVM_MC, "--triple=amdgcn-amd-amdhsa", "--mcpu=gfx1250", "-show-encoding"],
            input="\n".join(texts) + "\n",
            capture_output=True,
            text=True,
        )
        errs = [e for e in r.stderr.split("\n") if "error" in e]
        if errs:
            raise SystemExit("\n".join(f"{e}\n    {texts[int(e.split(':')[1]) - 1]}" for e in errs[:20]))
        enc = [re.search(r"encoding: \[([^\]]*)\]", ln)[1] for ln in r.stdout.split("\n") if "encoding: [" in ln]
        assert len(enc) == len(texts), (len(enc), len(texts))
        tab = {}
        for t, e in zip(texts, enc):
            b = bytes(int(x, 16) for x in e.split(","))
            w = [f"0x{int.from_bytes(b[k : k + 4], 'little'):08X}" for k in range(0, len(b), 4)]
            tab[t] = [
                "dd " + ", ".join(w[k : k + 2]) for k in range(0, len(w), 2)
            ]  # g1250_hazard_fix.py wants at most 8 bytes a line
        o = []
        for k, x in self.out:
            if k == "i":
                o.append(f"    {tab[x][0]:<25} ; {x}")
                o += ["    " + y for y in tab[x][1:]]
            else:
                o.append(x)
        return o
