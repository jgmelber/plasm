# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""belt.py: the weight belt: program of the loader waves L0..L7 and the cell addresses the C waves use (DESIGN.md 6.1).

A belt LINE is 8 cells, one a loader: cell j of a kind = line (j >> 3) of the kind, loader j & 7. Every kind starts a new line, a loader
without a cell in a line skips it. Slot of (line, loader k) = 2 k + (line & 1). Kinds follow each other in ORDER; a build holds the
kinds its phases name. A kind is an object with

  name, lines      lines: integer, or the SGPR that holds the count at run time (valid in C and L waves when they get there)
  entry(a, rf)     optional code of ALL 16 waves at kernel entry (e.g. the line count of this CU). Kernarg fields M .. SLEEP, C .. PAR, WS
                   and LTE are valid
  load(b)          loader program of the kind: b.step(..) once a line, ascending; b = the Belt

Kinds in other files: put `CELLS = [MyKind()]` into the phase module; build.py calls register() for it."""

from . import lds as L
from . import regs as R
from .asm import S

ORDER = ("QKV", "KV", "WO", "RT", "SU", "SD", "W1", "W2")
KINDS = {}


def register(kind):
    assert kind.name in ORDER, kind.name
    KINDS[kind.name] = kind


class Dense:
    """cells of 16 rows (outputs) x 512 B (256 K, BF16), one TDM, LDS row stride 544. lines: one dict a line with
    cells (default 8), readers (1), at: constant byte offset, and factors of n, h, c, k, k1 = k & 1, k2 = k >> 1"""

    LAST = 15 * L.ROWB + 256 + 16 + 252  # last dword of the cell

    def __init__(self, name, field, stride, lines):
        self.name, self.field, self.stride, self.spec, self.lines = name, field, stride, lines, len(lines)

    def load(self, b):
        a, rf = b.a, b.rf
        ptr, base, t = rf.s(2, name="ptr"), rf.s(2, name="base"), R.T[0]
        b.sync.ltab(ptr, self.field)
        a.smov(b.D1[5], self.stride)
        a.wait0("km")
        old = None
        for i, sp in enumerate(self.spec):
            terms = {k: v for k, v in sp.items() if k not in ("cells", "readers", "at")}
            if terms != old:
                a.smov(t, 0)
                for k, f in terms.items():
                    u = {"n": R.N, "h": R.H, "c": R.C, "k": R.W}.get(k, R.T[1])
                    if k == "k1":
                        a.i(f"s_and_b32 {u}, {R.W}, 1")
                    elif k == "k2":
                        a.i(f"s_lshr_b32 {u}, {R.W}, 1")
                    a.smul(R.T[1], u, f)
                    a.sadd(t, t, R.T[1])
                a.add64(base, ptr, t)
                old = terms
            nc = sp.get("cells", 8)
            none, end = a.newlabel("nc"), a.newlabel("ne")
            if nc < 8:
                a.i(f"s_cmp_ge_u32 {R.W}, {nc}")
                a.br("scc1", none)

            def issue():
                a.add64(S(R.T[2], 2), base, sp.get("at", 0))  # noqa: B023
                b.tdm(S(R.T[2], 2), b.D1)

            b.step(self, i, issue, sp.get("readers", 1), 1, (self.LAST,))
            if nc < 8:
                a.br("", end)
                a.label(none)
                b.no_cell(self, i)
                a.label(end)
        rf.free(ptr, base)


def _by_output(row):  # one stripe a CU: outputs 32c + 16 line, K 256 k ..
    return [dict(at=16 * row * i, c=32 * row, k=512) for i in range(2)]  # noqa: C408


for _k in (
    Dense(
        "QKV",
        "wqkv",
        16384,
        [dict(at=512 * i, n=128 * 16384, k=16 * 16384, h=1024) for i in range(2)]  # noqa: C408
        + [dict(at=2048 * 16384, n=32 * 16384, k1=16 * 16384, k2=512, h=1024, cells=4, readers=2)],  # noqa: C408
    ),
    Dense("WO", "wo", 4096, _by_output(4096)),
    Dense("RT", "gate", 16384, [dict(n=16 * 16384, h=1024, k=512, cells=2, readers=4)]),  # noqa: C408
    Dense("SU", "shared_up", 16384, [dict(at=512 * i, n=128 * 16384, k=16 * 16384, h=1024) for i in range(2)]),  # noqa: C408
    Dense("SD", "shared_dn", 4096, _by_output(4096)),
):
    register(_k)


class Belt:
    def __init__(self, a, cfg, names):
        unknown = [n for n in names if n not in KINDS]
        assert not unknown, f"cell kinds {unknown} are not registered (CELLS of a phase module)"
        self.a, self.cfg = a, cfg
        self.kinds = [KINDS[n] for n in ORDER if n in names]
        self.rf = self.sync = None

    def line0(self, kind):
        """-> (constant, [SGPRs]): the first line of a kind is their sum"""
        const, regs = 0, []
        for k in self.kinds:
            if k.name == kind:
                return const, regs
            if isinstance(k.lines, S):
                regs.append(k.lines)
            else:
                const += k.lines
        raise AssertionError(f"no cells of kind {kind} in this build: name it in Phase.cells")

    # ---- loader program
    def program(self, rf, sync):
        a = self.a
        self.rf, self.sync = rf, sync
        self.D0, self.D1 = rf.s(4, name="D0"), rf.s(8, name="D1 dense")
        self.cell = rf.s(name="LDS address of the cell in work")
        self.k16, self.kbase = rf.s(name="16 k"), rf.s(name="slots of loader k")
        self.pend, self.pst = rf.s(name="pending cell: line + 1"), rf.s(name="its slot record")
        self.pla, self.plb = rf.s(name="last dword of its last TDM"), rf.s(name=".. of its first TDM")
        self.line, self.rec = rf.s(name="line in work"), rf.s(name="slot record of the cell in work")
        a.smov(self.pend, 0)
        a.smul(self.k16, R.W, 16)
        a.smul(self.kbase, R.W, 2 * L.SLOTB)
        a.sadd(self.kbase, self.kbase, L.BELT)
        self.shape(self.D1, 512, 16, 4096, 0x07500000)
        a.smov(self.D0[0], 1)
        for k in self.kinds:
            a.c(f"---- belt {k.name}")
            m = rf.mark()
            k.load(self)
            assert rf.mark() == m, f"loader of {k.name} leaves registers allocated"
        self.land()

    def shape(self, d1, width, rows, stride, pad):
        """TDM shape descriptor (8 SGPRs): rows x width bytes, stride bytes apart. pad: 0x07500000 = 16 B after every 256 B,
        0x07100000 = after every 128 B, 0 = none"""
        for i, x in enumerate((pad, width << 16, rows << 16, width << 16, rows, stride, 0, 0)):
            self.a.smov(d1[i], x)

    def tdm(self, addr, d1, lds_off=0):
        """tensor load from the address pair to LDS address self.cell + lds_off; D0 can be used again at once"""
        a = self.a
        if lds_off:
            a.sadd(self.D0[1], self.cell, lds_off)
        else:
            a.smov(self.D0[1], self.cell)
        a.smov(self.D0[2], addr[0])
        a.i(f"s_or_b32 {self.D0[3]}, {addr[1]}, 0x80000000")
        a.i(f"tensor_load_to_lds {self.D0}, {d1}")

    def _slot(self, kind, line):
        """self.line = absolute line; -> parity (integer or None = run time); VS[1] = offset of the slot record"""
        a = self.a
        const, regs = self.line0(kind.name)
        regs = regs + [line] if isinstance(line, S) else regs
        const += 0 if isinstance(line, S) else line
        if not regs:
            a.smov(self.line, const)
            return const & 1
        self.sync._sum(self.line, regs, const)
        return None

    def step(self, kind, line, issue, readers, tdms, last):
        """one cell of this loader: wait for its slot, issue(), then land the cell before it. line: line in the kind (integer or
        SGPR). issue() emits exactly `tdms` self.tdm() (T is free in it, VS and MS too). last: LDS offset in the cell of the last dword of every TDM.
        EXEC = -1"""
        a, sy = self.a, self.sync
        par = self._slot(kind, line)
        rec, go = self.rec, a.newlabel("bg")
        if par is None:
            p = R.T[5]
            a.i(f"s_and_b32 {p}, {self.line}, 1")
            a.i(f"s_lshl3_add_u32 {rec}, {p}, {self.k16}")
            a.smul(p, p, L.SLOTB)
            a.sadd(self.cell, self.kbase, p)
        else:
            a.sadd(rec, self.k16, 8 * par)
            a.sadd(self.cell, self.kbase, L.SLOTB * par)
        a.i(f"v_mov_b32_e32 {R.VS[2]}, {rec}")
        sy._one(
            lambda: a.ds_op("add_u32", R.VS[2], R.VS[0], L.SLOT + 4, rtn=R.VS[0]), 0
        )  # an atomic: orders this wave after the readers
        a.wait0("ds")
        a.i(f"v_readfirstlane_b32 {R.T[5]}, {R.VS[0]}")
        a.i(f"s_bitcmp1_b32 {R.FLAGS}, 1")  # one cell in flight a loader: always land first
        a.i(f"s_cselect_b32 {R.T[6]}, 0, 1")
        a.i(f"s_or_b32 {R.T[5]}, {R.T[5]}, {R.T[6]}")
        a.i(f"s_cmp_eq_u32 {R.T[5]}, 0")
        a.br("scc1", go)
        self.land()
        sy.spin(L.SLOT + 4, 0, 0xF00 + ORDER.index(kind.name), va=R.VS[2])
        a.label(go)
        sy._one(lambda: a.ds_store(R.VS[2], R.VS[0], L.SLOT + 4), readers)
        a.wait0("ds")
        issue()
        self._land(tdms)
        a.sadd(self.pend, self.line, 1)
        a.smov(self.pst, rec)
        a.sadd(self.pla, self.cell, last[-1])
        a.sadd(self.plb, self.cell, last[0])

    def no_cell(self, kind, line):
        """this loader has no cell in the line. Only the barrier build has something to do"""
        if self.cfg.flag == "barrier":
            self.land()
            self._slot(kind, line)
            self.a.sadd(self.pend, self.line, 1)

    def land(self):
        """publish everything that is in flight. Call it before the loader waits for anything else than a slot"""
        self._land(0)

    def _land(self, younger):
        """if a cell is pending: wait until it is in LDS (`younger` TDMs were issued after it), tell the C waves"""
        a = self.a
        none = a.newlabel("bl")
        a.i(f"s_cmp_eq_u32 {self.pend}, 0")
        a.br("scc1", none)
        a.i(f"s_wait_tensorcnt {younger}")
        if self.cfg.flag == "barrier":
            self.sync.barrier()
        else:
            if self.cfg.flag == "readback":
                a.i(f"v_mov_b32_e32 {R.VS[0]}, {self.pla}")
                a.i(f"v_mov_b32_e32 {R.VS[1]}, {self.plb}")
                a.ds_load(R.VS[0], R.VS[0], 0, "back")
                a.ds_load(R.VS[1], R.VS[1], 0, "back")
                a.wait0("ds")
            a.i(f"v_mov_b32_e32 {R.VS[3]}, {self.pst}")
            self.sync._one(lambda: a.ds_store(R.VS[3], R.VS[0], L.SLOT), self.pend)
        a.smov(self.pend, 0)
        a.label(none)


# ---- C waves: reading a dense cell
def row_addr(a, va, cell):
    """va = LDS address of (row lane & 15, half lane >> 4) of a cell with row stride 544; VS[0] is clobbered"""
    a.i(f"v_and_b32_e32 {R.VS[0]}, 15, {R.VLANE}")
    a.i(f"v_lshl_add_u32 {va}, {R.VS[0]}, 9, {R.VTILE}")
    a.i(f"v_add_nc_u32_e32 {va}, {cell.base}, {va}")


def load_block(a, v, va, b, tag):
    """v (8 VGPRs) = K block b = 0..7 (32 K, 64 B a row) of the 16 rows: a WMMA operand. Two DS loads"""
    for i in range(2):
        a.ds_load(v.sub(4 * i, 4), va, 64 * b + 16 * (b >> 2) + 32 * i, tag)
