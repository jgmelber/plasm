# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""qkv.py: P1 (DESIGN.md 6.3): x_bf16 x Wqkv^T -> QPP. CU (h, n): input columns 512 h ..+511, Q head n (wave w: outputs 128 n + 16 w ..+15)
and K / V outputs 2048 + 32 n ..+31 (waves 6 and 7, 16 outputs each).

Unlike DESIGN.md the K / V part is not split over K: its cells arrive one HBM latency after the Q cells, so two waves make it alone, without
a reduction, and the other six go on to the Q heads of P2.

XINREL: a CU counts here when all its waves have read XIN for the last time; P2 waits for it at its end, because P3 writes over XIN."""

from . import lds as L
from . import regs as R
from .asm import S
from .belt import load_block, row_addr
from .boxes import BOX
from .phase import Phase

L.CNT.setdefault("XINREL", 0x0E8)
KV0 = 6  # first of the two K / V waves
QPP, XIN = BOX["QPP"], L.XIN.at


def places(a, rf):
    """-> VGPR with the offset of (row lane & 15, outputs 8 (lane >> 4)) in a piece of QPP"""
    vq = rf.v(name="QPP lane offset")
    a.i(f"v_and_b32_e32 {vq}, 15, {R.VLANE}")
    a.i(f"v_lshlrev_b32_e32 {vq}, 13, {vq}")
    a.i(f"v_and_b32_e32 {R.VS[0]}, 16, {R.VLANE}")
    a.i(f"v_lshl_add_u32 {vq}, {R.VS[0]}, 1, {vq}")
    assert QPP.stride["row"] == 1 << 13
    return vq


def q_piece(a, p):
    """p = address of this wave's 16 outputs of head n, slice h -> immediate"""
    o = QPP.addr(a, p, piece=R.N, h=R.H)
    a.smul(R.T[17], R.W, 64)
    a.add64(p, p, R.T[17])
    return o


def kv_piece(a, p):
    """the same for K / V waves: outputs 2048 + 32 n + 16 (w - 6)"""
    t = R.T[17]
    a.i(f"s_lshr_b32 {t}, {R.N}, 2")
    o = QPP.addr(a, p, piece=(t, 1, 16), h=R.H)
    a.i(f"s_and_b32 {t}, {R.N}, 3")
    a.i(f"s_lshl1_add_u32 {t}, {t}, {R.W}")
    a.smul(t, t, 64)
    a.add64(p, p, t)
    return o - 64 * KV0


def store(a, vq, y, p, o):
    a.exec_(R.XT)
    for i in range(2):
        a.store(vq, y.sub(4 * i, 4), p, o + 16 * i, "DEV")
    a.exec_(-1)


class Qkv(Phase):
    num, name = 1, "qkv"
    gives, cells, lds = ("QPP",), ("QKV",), ("XIN",)

    def run(self, a, sy, rf):
        early = [
            q for q in self.build.phases if hasattr(q, "under_p1")
        ]  # P2 and P4 prepare their addresses under the waits of P1
        xp, qp = rf.s(2, name="x_bf16"), rf.s(2, name="QPP piece")
        x = rf.v(64, 2, "x: 8 K blocks")
        vx = rf.v(name="lane address")
        sy.karg(xp, "x_bf16")
        for q in early:
            q.under_p1(a, sy, rf, 0)
        a.c("x: columns 512 h + 64 w ..+63 of all rows")
        a.i(f"v_and_b32_e32 {vx}, 15, {R.VLANE}")
        a.i(f"v_and_b32_e32 {R.VS[0]}, 16, {R.VLANE}")
        a.i(f"v_lshl_add_u32 {vx}, {vx}, 14, {R.VS[0]}")
        a.smul(R.T[0], R.H, 1024)
        a.smul(R.T[1], R.W, 128)
        a.sadd(R.T[0], R.T[0], R.T[1])
        a.wait0("km")
        a.add64(xp, xp, R.T[0])
        a.exec_(R.XT)
        for i in range(4):
            a.load(x.sub(4 * i, 4), vx, xp, 32 * i, "x")
        a.exec_(-1)
        for q in early:
            q.under_p1(a, sy, rf, 1)
        self.hooks(a, sy, rf)
        vq = places(a, rf)
        o = q_piece(a, qp)
        vt = rf.v(name="XIN lane address")
        a.smul(R.T[0], R.W, 2048)
        a.sadd(R.T[0], R.T[0], XIN)
        a.i(f"v_add_nc_u32_e32 {vt}, {R.T[0]}, {R.VTILE}")
        a.need("x")
        for i in range(4):
            a.ds_store(vt, x.sub(4 * i, 4), 512 * i)
        sy.arrive("XINCNT")
        sy.drain("D1")
        self.reset_point(a, sy, rf, "E1")
        for q in early:
            q.under_p1(a, sy, rf, 2)
        a.i(f"v_add_nc_u32_e32 {vt}, 0x{XIN:x}, {R.VTILE}")

        w = [rf.v(64, 2, f"weights {g}: 16 outputs x 8 K blocks") for g in range(2)]
        y = rf.v(8, 2, "16 outputs")
        va = vx  # its loads are done

        def load_x(v, half):
            for b in range(8):
                for i in range(2):
                    a.ds_load(v.sub(8 * b + 4 * i, 4), vt, 1024 * (8 * half + b) + 512 * i, "xin")

        a.c("Q: K 0..255 of the slice")
        cell = sy.take("QKV", 0)
        row_addr(a, va, cell)
        for b in range(8):
            load_block(a, w[0].sub(8 * b, 8), va, b, "w")
        sy.release(cell)  # early: the K / V cell of this loader takes the same slot
        sy.await_all("XINCNT", self.site(1))
        load_x(x, 0)
        cell = sy.take("QKV", 1)
        row_addr(a, va, cell)
        for b in range(8):
            load_block(a, w[1].sub(8 * b, 8), va, b, "w")
        a.dneed("xin")
        for b in range(8):
            a.wmma(y, w[0].sub(8 * b, 8), x.sub(8 * b, 8), first=b == 0)
        a.c("K 256..511; K / V waves keep x of both halves: XIN is not read after the Q piece is out")
        load_x(x, 1)
        only_q = a.newlabel("q1")
        a.i(f"s_cmp_lt_u32 {R.W}, {KV0}")
        a.br("scc1", only_q)
        load_x(w[0], 0)
        a.label(only_q)
        sy.release(cell)
        a.dneed("w")
        for b in range(8):
            a.wmma(y, w[1].sub(8 * b, 8), x.sub(8 * b, 8))
        store(a, vq, y, qp, o)
        sy.arrive("XINREL")

        a.c("K / V: 16 outputs, second half of K first (its x is still there)")
        skip, end = a.newlabel("q2"), a.newlabel("q3")
        a.i(f"s_cmp_lt_u32 {R.W}, {KV0}")
        a.br("scc1", skip)
        z, k = rf.v(8, 2, "16 K / V outputs"), rf.s(name="cell number")
        o = kv_piece(a, qp)
        a.i(f"s_sub_co_u32 {k}, {R.W}, {KV0 - 2}")
        c1 = sy.take("QKV", 2, k=k)
        row_addr(a, va, c1)
        for b in range(8):
            load_block(a, w[1].sub(8 * b, 8), va, b, "w")
        a.i(f"s_sub_co_u32 {k}, {k}, 2")
        c0 = sy.take("QKV", 2, k=k, first=False)
        a.dneed("w")
        for b in range(8):
            a.wmma(z, w[1].sub(8 * b, 8), x.sub(8 * b, 8), first=b == 0)
        row_addr(a, va, c0)
        for b in range(8):
            load_block(a, x.sub(8 * b, 8), va, b, "w")
        a.wait0("ds")
        for c in (c1, c0):  # the only reader, but the cell counts two
            sy._one(lambda: a.ds_op("sub_u32", R.VS[1], R.VS[0], 4), 2, c.st)
        for b in range(8):
            a.wmma(z, x.sub(8 * b, 8), w[0].sub(8 * b, 8))
        store(a, vq, z, qp, o)
        a.wait0("ds")
        a.br("", end)
        a.label(skip)
        if self.cfg.flag == "barrier":  # every C wave meets the loaders at every line
            a.wait0("ds")
            sy.barrier()
        a.label(end)
        a.wait0("ds")
        rf.free(xp, qp, x, vx, vq, vt, *w, y, z, k, c1.base, c1.st, c0.base, c0.st)

    def resets(self, a, sy, rf, point, rows, par):
        """QPP: what this wave stored (rows is M here)"""
        p = S(R.T[0], 2)
        vq = places(a, rf)
        skip = a.newlabel("qr")
        o = q_piece(a, p)
        for i in range(4):
            a.i(f"v_mov_b32_e32 {R.VS[i]}, -1")
        ff = R.VS
        a.exec_(R.XT)
        for i in range(2):
            a.store(vq, ff, p, o + 16 * i, "DEV")
        a.exec_(-1)
        a.i(f"s_cmp_lt_u32 {R.W}, {KV0}")
        a.br("scc1", skip)
        o = kv_piece(a, p)
        a.exec_(R.XT)
        for i in range(2):
            a.store(vq, ff, p, o + 16 * i, "DEV")
        a.exec_(-1)
        a.label(skip)
        rf.free(vq)


PHASES = {1: Qkv()}
