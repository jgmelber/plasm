# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""excells.py: belt cells W1, W2 of the routed experts and what P11, P12, P13 share (DESIGN.md 6.1, 6.9; V0.md 3).

Cell (line i, loader k) = 32 outputs x 512 K of the i-th active expert (ascending id), taken by wave k:
  +0, +4096   FP4 codes of output block 0, 1: [16 k32][16 rows][16 B], as stored; one TDM of 2 rows x 4 KiB
  +8192       the E8M0 scales of the 32 outputs: [4 K tiles of 128][32 outputs][4 B], as stored; one TDM of 512 B
The scales travel with the codes (DESIGN.md lets the C waves load them ahead): one landing flag covers both, and no wave needs a ring of preloaded
scale registers. A line is 68 KiB a CU, 1.02 us of HBM at 17 TB/s."""

from . import lds as L
from . import regs as R
from .asm import S, inline
from .sync import Op
from .sync import miss as MISS

CODES, SCALES, LAST = 4096, 8192, (8188, 8192 + 508)
YDONE = L.AMASK + 8  # LDS word (0 at entry): experts whose Y of this CU is complete in YR; written by P12, read by P13


class Expert:
    lines = R.NEX

    def __init__(self, name, w, s, stride, at_w, at_s):
        """stride: bytes between two output blocks; at_w, at_s: factors of n, h, c, k in the address of a cell inside an expert"""
        self.name, self.w, self.s, self.stride, self.at = name, w, s, stride, (at_w, at_s)

    def load(self, b):
        a, sy, rf = b.a, b.sync, b.rf
        ptr = (rf.s(2, name="codes"), rf.s(2, name="scales"))
        d = (rf.s(8, name="D1 codes"), rf.s(8, name="D1 scales"))
        left, i, e = rf.s(2, name="experts still to load"), rf.s(name="line"), rf.s(name="expert")
        for p, field in zip(ptr, (self.w, self.s)):
            sy.ltab(p, field)
        b.shape(d[0], CODES, 2, self.stride, 0)
        b.shape(d[1], 512, 1, 512, 0)
        a.wait0("km")
        for p, terms in zip(ptr, self.at):
            for r, f in terms.items():
                a.smul(R.T[0], {"n": R.N, "h": R.H, "c": R.C, "k": R.W}[r], f)
                a.add64(p, p, R.T[0])
        if next(k for k in b.kinds if isinstance(k, Expert)) is self:  # the list exists as soon as the ids are known
            b.land()
            sy.spin(L.CNT["T8CNT"], 8, 0xF10)
            a.ds_load(R.VS.sub(0, 2), R.VZERO, L.AMASK, "amask")
            a.wait0("ds")
            for j in range(2):
                a.i(f"v_readfirstlane_b32 {R.AM[j]}, {R.VS[j]}")
            a.i(f"s_bcnt1_i32_b64 {R.NEX}, {R.AM}")
        loop, end = a.newlabel("ex"), a.newlabel("ey")
        a.i(f"s_mov_b64 {left}, {R.AM}")
        a.smov(i, 0)
        a.i(f"s_cmp_eq_u32 {R.NEX}, 0")
        a.br("scc1", end)
        a.label(loop)

        def issue():
            t, at = R.T[0], S(R.T[2], 2)
            next_expert(a, e, left)
            for p, dd, log, off in ((ptr[0], d[0], 24, 0), (ptr[1], d[1], 20, SCALES)):
                a.i(f"s_lshl_b32 {t}, {e}, {log}")
                a.add64(at, p, t)
                b.tdm(at, dd, off)

        b.step(self, i, issue, 1, 2, LAST)
        a.sadd(i, i, 1)
        a.i(f"s_cmp_lt_u32 {i}, {R.NEX}")
        a.br("scc1", loop)
        a.label(end)
        rf.free(*ptr, *d, left, i, e)


W1 = Expert(
    "W1",
    "exp_up_w",
    "exp_up_s",
    65536,
    dict(n=16 * 65536, k=2 * 65536, h=4096),  # noqa: C408
    dict(n=8 * 8192, k=8192, h=512),  # noqa: C408
)
W2 = Expert("W2", "exp_dn_w", "exp_dn_s", 32768, dict(c=2 * 32768, k=4096), dict(c=4096, k=512))  # noqa: C408


def next_expert(a, e, left):
    """e = lowest expert in the mask pair `left`, taken out of it"""
    a.i(f"s_ctz_i32_b64 {e}, {left}")
    a.i(f"s_bitset0_b64 {left}, {e}")


class Rows:
    """per expert: which rows it has and with which pick. r01: lane l stands for row l & 15"""

    def __init__(self, a, rf):
        self.a, self.rf = a, rf
        self.word, self.shift = rf.v(name="PICK dword of the row"), rf.v(name="bit of its byte")
        self.t = rf.v(2, 1, "RMASK, PICK of an expert")
        a.i(f"v_and_b32_e32 {self.word}, 12, {R.VLANE}")
        a.i(f"v_and_b32_e32 {self.shift}, 3, {R.VLANE}")
        a.i(f"v_lshlrev_b32_e32 {self.shift}, 3, {self.shift}")

    def ask(self, e):
        """issue the two table reads of expert e. T[0], T[1]"""
        a, (t0, t1) = self.a, self.t
        a.i(f"s_lshl_b32 {R.T[0]}, {e}, 3")
        a.i(f"s_lshl_b32 {R.T[1]}, {e}, 6")
        a.i(f"v_mov_b32_e32 {t0}, {R.T[0]}")
        a.i(f"v_add_nc_u32_e32 {t1}, {R.T[1]}, {self.word}")
        a.ds_load(t0, t0, L.RMASK, "rows")
        a.ds_load(t1, t1, L.PICK, "rows")

    def get(self, rm, q):
        """rm (SGPR) = rows of the expert in both halves of the lanes, q (VGPR) = pick of the lane's row"""
        a = self.a
        a.dneed("rows")
        a.i(f"v_readfirstlane_b32 {rm}, {self.t[0]}")
        a.i(f"v_lshrrev_b32_e32 {q}, {self.shift}, {self.t[1]}")
        a.i(f"v_and_b32_e32 {q}, 15, {q}")
        a.i(f"s_lshl_b32 {R.T[0]}, {rm}, 16")
        a.i(f"s_or_b32 {rm}, {rm}, {R.T[0]}")

    def free(self):
        self.rf.free(self.word, self.shift, self.t)


def settle(a, sy, ops, tag, site):
    """the loads `ops` were issued long ago with this tag: wait for them only, younger loads stay open. If a dword was not there yet, look at
    the last operation alone until it is complete, then load all again. The last operation must hold a dword of every writer.
    EXEC as at the issue, not 0"""
    top, probe, done = a.newlabel("st"), a.newlabel("sp"), a.newlabel("sd")
    t = list(R.VS)

    def missing(regs, k=4):
        """vcc = lanes where one of regs is the empty mark; regs over k chains"""
        for j in range(k):
            mine, acc = [str(r) for r in regs[j::k]], []
            while mine:
                n = 3 - len(acc)
                src, mine = mine[:n] + acc, mine[n:]
                a.i(
                    f"v_max3_u32 {t[j]}, {', '.join(src)}"
                    if len(src) == 3
                    else f"v_max_u32_e32 {t[j]}, {src[0]}, {src[-1]}"
                )
                acc = [str(t[j])]
        if k == 4:
            a.i(f"v_max3_u32 {t[0]}, {t[0]}, {t[1]}, {t[2]}")
            a.i(f"v_max_u32_e32 {t[0]}, {t[0]}, {t[3]}")
        a.i(f"v_cmp_eq_u32_e32 vcc_lo, -1, {t[0]}")
        a.i("s_cmp_eq_u32 vcc_lo, 0")

    a.need(tag)
    sy._begin(site)
    a.smov(MISS, -1)  # error record: which ones is not known
    a.label(top)
    missing([r for o in ops for r in o.v])
    a.br("scc1", done)
    a.label(probe)
    sy.tick()
    o = ops[-1]
    a.load(o.v, o.va, o.sb, o.off, tag, o.scope)
    a.wait0("load")
    missing(list(o.v), 1)
    a.br("scc0", probe)
    for o in ops[:-1]:
        a.load(o.v, o.va, o.sb, o.off, tag, o.scope)
    a.wait0("load")
    a.br("", top)
    a.label(done)


def weights(a, sy, cell, va, vs, w, ws, half, tiles):
    """read K tiles `tiles` (of 0..3) of a cell: w (16 registers a tile: block 0, block 1), ws (one register a tile). va, vs: free VGPRs, set by
    the call with half = 0"""
    if half == 0:
        a.i(f"v_add_nc_u32_e32 {va}, {cell.base}, {R.VL16}")
        a.i(f"v_lshl_add_u32 {vs}, {R.VLANE}, 2, {cell.base}")
        for t in range(4):
            a.ds_load(ws[t], vs, SCALES + 128 * t, "ws")
    for n, t in enumerate(tiles):
        for blk in range(2):
            for h in range(2):
                a.ds_load(w.sub(16 * n + 8 * blk + 4 * h, 4), va, CODES * blk + 1024 * t + 512 * h, ("w", t))


def products(a, y, w, x, ws, xs, n, t):
    """both output blocks x K tile t; w: 16 registers of the tile"""
    for blk in range(2):
        a.wmma_mx(
            y.sub(8 * blk, 8), w.sub(16 * n + 8 * blk, 8), x.sub(16 * t, 16), ws[t], xs[t], row1=blk == 1, first=t == 0
        )


__all__ = [
    "CODES",
    "SCALES",
    "W1",
    "W2",
    "YDONE",
    "Expert",
    "Op",
    "Rows",
    "inline",
    "next_expert",
    "products",
    "settle",
    "weights",
]
