# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""down.py: P12 expert down (V0.md 3), r01.

CU c makes the 32 outputs of stripe c, wave w the K part 512 w ..+511 of them, for every active expert: codes and scales of its rows from INTER, one tile
of 16 rows (lane = row) x 4 K tiles x 2 output blocks, red() over the 8 waves. The last arriver keeps Y in LDS (area YR: [row][pick][32 columns F32])
and publishes the sum of squares of the stripe in SSQ, all 8 copies. Box DPP is not used.
INTER of expert i + 2 is loaded before the reduction of expert i starts, so the L2 latency hides behind the wait for the next cell: two sets of x
registers, the loop body is there twice."""

from . import lds as L
from . import regs as R
from .boxes import BOX
from .excells import W2, YDONE, Op, Rows, next_expert, products, settle, weights
from .phase import Phase


class Down(Phase):
    num, name = 12, "expert down"
    needs, gives = ("INTER",), ("SSQ",)
    cells, lds = ("W2",), ("BANK0", "BANK1", "YR")

    def run(self, a, sy, rf):
        end = a.newlabel("dn_end")
        a.i(f"s_cmp_eq_u32 {R.NEX}, 0")
        a.br("scc1", end)
        self.x = [rf.v(64, 2, f"x {k}") for k in range(2)]
        self.xs = [rf.v(4, 2, f"x scales {k}") for k in range(2)]
        self.vx = [rf.v(name=f"INTER address {k}") for k in range(2)]
        self.vs = [rf.v(name=f"INTER scale address {k}") for k in range(2)]
        self.q = [rf.v(name=f"pick {k}") for k in range(2)]
        self.rm = [rf.s(name=f"rows {k}") for k in range(2)]
        w, ws = rf.v(32, 2, "weights: 2 K tiles x 2 blocks"), rf.v(4, 2, "weight scales")
        y, tmp, va, vb = rf.v(16, 2, "32 outputs"), rf.v(16, 2, "partial of another wave"), rf.v(), rf.v()
        yr, sq = rf.v(name="YR address"), rf.v(name="SSQ address")
        i, left, e, now = (
            rf.s(name="item"),
            rf.s(2, name="experts left"),
            rf.s(name="expert"),
            rf.s(name="rows of the item in work"),
        )
        inter, ssq = rf.s(2, name="INTER base"), rf.s(2, name="SSQ base")
        self.inter, self.o = inter, BOX["INTER"].addr(a, inter, kp=R.W)
        so = BOX["SSQ"].addr(a, ssq)
        a.i(f"s_lshl_b32 {R.T[0]}, {R.C}, 2")
        a.add64(ssq, ssq, R.T[0])
        rows = Rows(a, rf)
        a.i(f"s_mov_b64 {left}, {R.AM}")
        a.smov(i, 0)
        loop, two, done = a.newlabel("dn"), a.newlabel("dn1"), a.newlabel("dn_done")
        self.fetch(a, rows, 0, e, left)
        a.i(f"s_cmp_ge_u32 {R.NEX}, 2")
        a.br("scc1", two)
        a.need("x0")  # where a set is not loaded, the other one has landed: so the
        a.br("", loop)  # number of younger loads is 17 on every path that has any
        a.label(two)
        self.fetch(a, rows, 1, e, left)
        a.label(loop, loads={"x0": 17, "x1": 0})
        for k in range(2):
            self.item(a, sy, rows, k, i, left, e, now, w, ws, y, tmp, va, vb, yr, sq, ssq, so)
            a.i(f"s_cmp_ge_u32 {i}, {R.NEX}")
            a.br(*(("scc1", done) if k == 0 else ("scc0", loop)))
        a.label(done)
        a.wait0("load")  # nothing is open here; the checkers cannot see that
        rows.free()
        rf.free(
            *self.x,
            *self.xs,
            *self.vx,
            *self.vs,
            *self.q,
            *self.rm,
            w,
            ws,
            y,
            tmp,
            va,
            vb,
            yr,
            sq,
            i,
            left,
            e,
            now,
            inter,
            ssq,
        )
        a.label(end)
        self.hooks(a, sy, rf)

    def ops(self, k):
        x, o = self.x[k], self.o
        return [Op(x.sub(4 * j, 4), self.vx[k], self.inter, o + 32 * j) for j in range(16)] + [
            Op(self.xs[k], self.vs[k], self.inter, o + 640)
        ]

    def fetch(self, a, rows, k, e, left):
        """next expert of the list: rows, picks, addresses, and the loads of its x into set k"""
        next_expert(a, e, left)
        rows.ask(e)
        rows.get(self.rm[k], self.q[k])
        b = BOX["INTER"]
        a.i(f"v_and_b32_e32 {self.vs[k]}, 15, {R.VLANE}")
        a.i(f"v_mul_u32_u24_e32 {self.vs[k]}, 0x{b.stride['row']:x}, {self.vs[k]}")
        a.i(f"v_mad_u32_u24 {self.vs[k]}, {self.q[k]}, 0x{b.stride['pick']:x}, {self.vs[k]}")
        a.i(f"v_and_b32_e32 {self.vx[k]}, 16, {R.VLANE}")
        a.i(f"v_add_nc_u32_e32 {self.vx[k]}, {self.vs[k]}, {self.vx[k]}")
        a.exec_(self.rm[k])
        for o in self.ops(k):
            a.load(o.v, o.va, o.sb, o.off, f"x{k}", o.scope)
        a.exec_(-1)

    def item(self, a, sy, rows, k, i, left, e, now, w, ws, y, tmp, va, vb, yr, sq, ssq, so):
        b = BOX["SSQ"]
        a.c(f"item with x set {k}")
        a.exec_(self.rm[k])
        settle(a, sy, self.ops(k), f"x{k}", self.site(1))  # the scale dwords come from all 4 writers
        a.exec_(-1)
        a.smov(now, self.rm[k])
        a.i(f"v_and_b32_e32 {sq}, 15, {R.VLANE}")
        a.i(f"v_lshl_add_u32 {yr}, {sq}, 3, {self.q[k]}")  # route 8 r + q
        a.i(f"v_lshlrev_b32_e32 {sq}, {b.stride['pick'].bit_length() - 1}, {yr}")
        assert b.stride["row"] == 8 * b.stride["pick"]
        a.i(f"v_lshlrev_b32_e32 {yr}, 7, {yr}")
        a.i(f"v_and_b32_e32 {R.VS[0]}, 16, {R.VLANE}")
        a.i(f"v_lshl_add_u32 {yr}, {R.VS[0]}, 1, {yr}")  # + 32 B for columns 8..15 of a block
        a.i(f"v_add_nc_u32_e32 {yr}, 0x{L.YR.at:x}, {yr}")
        cell = sy.take("W2", i)
        for half, tiles in enumerate(((0, 1), (2, 3))):
            weights(a, sy, cell, va, vb, w, ws, half, tiles)
            for n, t in enumerate(tiles):
                a.dneed(("w", t))
                if t == 3:
                    sy.release(cell)
                products(a, y, w, self.x[k], ws, self.xs[k], n, t)
        a.sadd(i, i, 1)
        more, on = a.newlabel("dm"), a.newlabel("dq")
        a.sadd(R.T[0], i, 1)
        a.i(f"s_cmp_lt_u32 {R.T[0]}, {R.NEX}")
        a.br("scc1", more)
        a.need(f"x{1 - k}")
        a.br("", on)
        a.label(more)
        self.fetch(a, rows, k, e, left)
        a.label(on)

        def last():
            ss, other = tmp[0], tmp[1]
            a.exec_(now)
            for blk in range(2):
                for j in range(2):
                    a.ds_store(yr, y.sub(8 * blk + 4 * j, 4), 64 * blk + 16 * j)
            a.i(f"v_mul_f32_e32 {ss}, {y[0]}, {y[0]}")
            for j in range(1, 16):
                a.i(f"v_fmac_f32_e32 {ss}, {y[j]}, {y[j]}")
            a.smov(R.T[0], 0x76543210)
            a.smov(R.T[1], 0xFEDCBA98)
            a.i(f"v_permlanex16_b32 {other}, {ss}, {R.T[0]}, {R.T[1]}")
            a.i(f"v_add_f32_e32 {ss}, {ss}, {other}")
            a.wait0("ds")  # Y is in LDS before anybody can see the sum of squares
            a.exec_(-1)
            sy._one(lambda: a.ds_op("add_u32", R.VZERO, R.VS[0], YDONE), 1)
            a.i("s_wait_storecnt 48")
            a.exec_(now)  # both lanes of a row hold the same sum and address
            for c in range(8):
                a.store(sq, ss, ssq, so + c * b.stride["copy"], "DEV")
            a.vsrc()

        sy.red(k, R.W, 8, y, tmp, last, self.site(2 + k))


CELLS = [W2]
PHASES = {12: Down()}
