# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""front.py: P7, the start of the FFN half (DESIGN.md 6.8). All CUs: 16 experts 16 n .. of the router and 128 outputs 128 n .. of the shared
up matrix, both for the hidden columns of slice h. Weights go to registers before the wait for x.

  wave w   router: K blocks 2 w, 2 w + 1 of 32 columns, its own part of x; the sum of the 8 waves -> LOGP
           shared up: outputs 16 w ..+15 over all 512 columns, x from LDS -> SPP, no sum inside the CU
  XIN      x of the slice, BF16, [block of 16 columns][16 rows][32 B]
  XE       x of the slice, MXFP8, 528 B a row, for P11. Complete when XINCNT is

x comes from XF and XF8. A build that starts with P7 (the cut 7-14) has no P6: there x is x_bf16, and CU r < M makes row r of XF8 first."""

from . import lds as L
from . import regs as R
from .asm import S
from .belt import load_block, row_addr
from .boxes import BOX
from .phase import Phase
from .sync import Op
from .tail import Xf8, col_addr, unpack

T = R.T


class Front(Phase):
    num, name = 7, "front"
    waves = "C"
    needs, gives = ("XF",), ("XF8", "LOGP", "SPP")  # XF8: written here only when phases 1-6 are not in the image
    cells, lds = ("RT", "SU"), ("BANK0", "XIN", "XE")

    @property
    def first(self):
        return self.cfg.phases[0] == 7

    def quantize(self, a, rf):
        """cut 7-14: CU r < M makes row r of XF8 from x_bf16"""
        skip = a.newlabel("fq")
        a.i(f"s_cmp_ge_u32 {R.C}, {R.M}")
        a.br("scc1", skip)
        p, va, bf, f = rf.s(2, name="x_bf16 row"), rf.v(name="columns"), rf.v(16, 2, "row"), rf.v(32, 2, "row F32")
        a.smul(T[0], R.C, 16384)
        a.add64(p, self.xb, T[0])
        col_addr(a, va, 2)
        for i in range(4):
            a.load(bf.sub(4 * i, 4), va, p, 512 * i, "own row")
        xf8 = Xf8(a, rf)
        a.need("own row")
        unpack(a, f, bf)
        xf8.publish(a, f)
        xf8.free()
        rf.free(p, va, bf, f)
        a.label(skip)

    def run(self, a, sy, rf):
        if self.first:
            self.xb = rf.s(2, name="x_bf16")
            sy.karg(self.xb, "x_bf16")
            a.wait0("km")
            for q in self.build.phases:  # P8 asks for its preload under P6, which is not here
                if q.prefetch_under == 6:
                    q.prefetch(a, sy, rf, self)
            self.quantize(a, rf)
        half, j = rf.s(name="router cell"), T[0]
        w, wr = rf.v(128, 2, "shared up: 16 outputs x 16 K blocks"), rf.v(16, 2, "router: 16 experts x 2 K blocks")
        x, acc, buf = rf.v(16, 2, "x: own 2 K blocks"), rf.v(8, 2, "sum"), rf.v(64, 2, "x: 8 K blocks from LDS")
        va, vr, vp = rf.v(name="LDS address"), rf.v(name="router lanes"), rf.v(name="row, half")

        a.c("router weights: K blocks 2 w, 2 w + 1 = blocks 2 (w & 3), +1 of cell w >> 2")
        a.i(f"s_lshr_b32 {half}, {R.W}, 2")
        cell = sy.take("RT", 0, k=half)
        row_addr(a, va, cell)
        a.i(f"s_and_b32 {j}, {R.W}, 3")
        a.i(f"s_lshl_b32 {T[1]}, {j}, 7")
        a.i(f"s_lshr_b32 {j}, {j}, 1")
        a.i(f"s_lshl4_add_u32 {j}, {j}, {T[1]}")
        a.i(f"v_add_nc_u32_e32 {va}, {j}, {va}")
        for b in range(2):
            load_block(a, wr.sub(8 * b, 8), va, b, "wr")
        sy.release(cell)
        a.c("shared up weights")
        for g in range(2):
            cell = sy.take("SU", g)
            row_addr(a, va, cell)
            for b in range(8):
                load_block(a, w.sub(64 * g + 8 * b, 8), va, b, "w")
            sy.release(cell)

        a.c("addresses, all before the wait")
        px, pl, ps, pe = (rf.s(2, name=n) for n in ("x", "LOGP", "SPP", "XF8"))
        pe2 = rf.s(2, name="XF8, second row")
        blk = T[0]
        logp, spp, e = BOX["LOGP"], BOX["SPP"], BOX["XF8"]
        ol = logp.addr(a, pl, h=R.H, n=R.N)
        os_ = spp.addr(a, ps, n=R.N, h=R.H)
        a.smul(T[1], R.W, 64)
        a.add64(ps, ps, T[1])
        oe = e.addr(a, pe, h=R.H)
        r1 = rf.s(name="second XF8 row")
        a.sadd(r1, R.W, 8)  # rows w and w + 8; without the second one: w twice
        a.i(f"s_cmp_lt_u32 {r1}, {R.M}")
        a.i(f"s_cselect_b32 {r1}, {r1}, {R.W}")
        a.smul(T[1], r1, e.stride["row"])
        a.add64(pe2, pe, T[1])
        a.smul(T[1], R.W, e.stride["row"])
        a.add64(pe, pe, T[1])
        # vr = 16384 (l & 15) + 32 (l >> 4): LOGP; vp = 131072 (l & 15) + 32 (l >> 4): SPP
        assert (logp.stride["row"], spp.stride["row"]) == (16384, 131072)
        a.i(f"v_and_b32_e32 {va}, 15, {R.VLANE}")
        a.i(f"v_lshrrev_b32_e32 {R.VS[0]}, 4, {R.VLANE}")
        a.i(f"v_lshlrev_b32_e32 {R.VS[1]}, 5, {R.VS[0]}")
        a.i(f"v_lshl_or_b32 {vr}, {va}, 14, {R.VS[1]}")
        a.i(f"v_lshl_or_b32 {vp}, {va}, 17, {R.VS[1]}")
        if self.first:
            a.i(f"s_lshl_b32 {T[1]}, {R.H}, 10")
            a.i(f"s_lshl_b32 {T[2]}, {R.W}, 7")
            a.sadd(T[1], T[1], T[2])
            a.add64(px, self.xb, T[1])
            a.i(f"v_lshlrev_b32_e32 {R.VS[1]}, 4, {R.VS[0]}")
            vx = rf.v(name="x_bf16 lanes")
            a.i(f"v_lshl_or_b32 {vx}, {va}, 14, {R.VS[1]}")
            a.c("x of all rows, columns 64 w ..+63 of the slice: written before the launch, no marks")
            a.exec_(R.XT)
            for i in range(4):
                a.load(x.sub(4 * i, 4), vx, px, 32 * i, "x")
            a.exec_(-1)
            a.need("x")
            rf.free(vx)
        else:
            a.i(f"s_lshl_b32 {blk}, {R.H}, 5")
            a.i(f"s_lshl2_add_u32 {blk}, {R.W}, {blk}")
            ox = BOX["XF"].addr(a, px, block=blk)
            a.c("x of all rows, columns 64 w ..+63 of the slice")
            a.exec_(R.XT)
            sy.poll([Op(x.sub(4 * i, 4), R.VTILE, px, ox + 512 * i) for i in range(4)], self.site(1))
            a.exec_(-1)
        a.smul(T[1], R.W, 2048)
        a.sadd(T[1], T[1], L.XIN.at)
        a.i(f"v_add_nc_u32_e32 {va}, {T[1]}, {R.VTILE}")
        for i in range(4):
            a.ds_store(va, x.sub(4 * i, 4), 512 * i)

        a.c("router")
        for b in range(2):
            a.wmma(acc, wr.sub(8 * b, 8), x.sub(8 * b, 8), first=b == 0)

        def last():
            a.exec_(R.XT)
            for i in range(2):
                a.store(vr, acc.sub(4 * i, 4), pl, ol + 16 * i, "DEV")
            a.exec_(-1)

        a.wait0("ds")
        sy.red(0, R.W, 8, acc, buf.sub(0, 32), last, self.site(2))
        rf.free(wr, x)

        a.c("XF8 rows w, w + 8 -> XE")
        none = a.newlabel("fe")
        a.i(f"s_cmp_ge_u32 {R.W}, {R.M}")
        a.br("scc1", none)
        sy.poll(
            [
                Op(buf.sub(8 * i + 4 * s, 4), R.VZERO if s else R.VL16, (pe, pe2)[i], oe + 512 * s)
                for i in range(2)
                for s in range(2)
            ],
            self.site(3),
        )
        for i, r in enumerate((R.W, r1)):
            a.smul(T[1], r, 528)
            a.sadd(T[1], T[1], L.XE.at)
            a.i(f"v_add_nc_u32_e32 {va}, {T[1]}, {R.VL16}")
            a.ds_store(va, buf.sub(8 * i, 4))
            a.exec_(1)
            a.ds_store(va, buf.sub(8 * i + 4, 4), 512)
            a.exec_(-1)
        a.label(none)
        sy.arrive("XINCNT")
        self.reset_point(a, sy, rf, "E2")
        sy.await_all("XINCNT", self.site(4))

        a.c("shared up")
        a.i(f"v_add_nc_u32_e32 {va}, 0x{L.XIN.at:x}, {R.VTILE}")

        def fetch(b):
            for i in range(2):
                a.ds_load(buf.sub(8 * (b & 7) + 4 * i, 4), va, 1024 * b + 512 * i, ("x", b))

        for b in range(8):
            fetch(b)
        for b in range(16):
            a.dneed(("x", b))
            a.wmma(acc, w.sub(8 * b, 8), buf.sub(8 * (b & 7), 8), first=b == 0)
            if 4 <= b < 12:
                fetch(b + 4)  # into the registers of the product 4 before
        a.exec_(R.XT)
        for i in range(2):
            a.store(vp, acc.sub(4 * i, 4), ps, os_ + 16 * i, "DEV")
        a.exec_(-1)
        rf.free(half, w, acc, buf, va, vr, vp, px, pl, ps, pe, pe2, r1)
        if self.first:
            rf.free(self.xb)
        self.hooks(a, sy, rf)

    def resets(self, a, sy, rf, point, rows, par):
        """SPP: the wave's own 16 outputs of all rows. LOGP: rows w and w + 8"""
        mask, v = rf.s(name="lanes"), rf.v(name="reset lanes")
        a.i(f"v_and_b32_e32 {v}, 15, {R.VLANE}")
        a.i(f"v_lshrrev_b32_e32 {R.VS[0]}, 4, {R.VLANE}")
        a.i(f"v_lshlrev_b32_e32 {R.VS[0]}, 5, {R.VS[0]}")
        a.i(f"v_lshl_or_b32 {v}, {v}, 17, {R.VS[0]}")
        for k in range(4):
            a.i(f"v_mov_b32_e32 {R.VS[k]}, -1")
        p = S(T[0], 2)
        a.i(f"s_bfm_b32 {mask}, {rows}, 0")  # row = l & 15
        a.i(f"s_lshl_b32 {T[2]}, {mask}, 16")
        a.i(f"s_or_b32 {mask}, {mask}, {T[2]}")
        o = BOX["SPP"].addr(a, p, n=R.N, h=R.H)
        a.smul(T[2], R.W, 64)
        a.add64(p, p, T[2])
        a.exec_(mask)
        for i in range(2):
            a.store(v, R.VS, p, o + 16 * i, "DEV")
        a.exec_(-1)
        a.vsrc()
        a.i(f"s_cmp_lt_u32 {R.W}, {rows}")  # row = w + 8 (l >> 2)
        a.i(f"s_cselect_b32 {mask}, 15, 0")
        a.sadd(T[2], R.W, 8)
        a.i(f"s_cmp_lt_u32 {T[2]}, {rows}")
        a.i(f"s_cselect_b32 {mask}, 0xff, {mask}")
        a.i(f"v_lshrrev_b32_e32 {v}, 2, {R.VLANE}")
        a.i(f"v_mul_u32_u24_e32 {v}, 0x{8 * BOX['LOGP'].stride['row']:x}, {v}")
        a.i(f"v_and_b32_e32 {R.VS[0]}, 3, {R.VLANE}")
        a.i(f"v_lshl_add_u32 {v}, {R.VS[0]}, 4, {v}")
        a.i(f"v_mov_b32_e32 {R.VS[0]}, -1")
        o = BOX["LOGP"].addr(a, p, row=R.W, h=R.H, n=R.N)
        a.exec_(mask)
        a.store(v, R.VS, p, o, "DEV")
        a.exec_(-1)
        rf.free(mask, v)


PHASES = {7: Front()}
