# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""fold.py: P13 fold and push (DESIGN.md 6.11, V0.md 3), r01.

Wave w serves pick w of all 16 rows (DESIGN.md: rows w mod 8): sum of squares of the 256 stripes from SSQ, Y of the own stripe from LDS (YR), then
Y * (rsqrt(sum / 8192 + 1e-12) * weight) * exp_out_norm. red() adds the 8 picks in ascending order, picks of experts on other GPUs and rows without a local
expert count as +0. The last arriver rounds to BF16 and pushes the stripe to the 4 inboxes.
Lanes: row group rg (rows 8 rg ..+7), row l >> 2, quarter l & 3 = columns 8 (l & 3) ..+7 = the layout of push().
prefetch() loads weights, norms and pointers as soon as the ids are known. AMASK and RMASK are not cleared: a launch is one layer, the entry clears them."""

from . import lds as L
from . import regs as R
from .boxes import BOX
from .excells import YDONE
from .phase import Phase
from .sync import Op

NONE = 255


class Fold(Phase):
    num, name = 13, "expert fold"
    needs, gives = ("SSQ",), ("AR2b",)
    lds = ("BANK0", "YR")
    prefetch_under = 8

    def prefetch(self, a, sy, rf, under):
        """at the end of P8 (or the start of P11), when the tables are complete. For pick w of all rows: rows with a local expert (EXEC masks), top-8 weight, exp_out_norm of the expert on stripe c"""
        inbox, norm = rf.s(8, name="P13 inbox pointers"), rf.s(2, name="P13 exp_out_norm")
        mask = rf.s(2, name="P13 local rows")
        wt, nv, va = rf.v(2, 2, "P13 top-8 weights"), rf.v(16, 2, "P13 norms"), rf.v(2, 1, "P13 addresses")
        t = R.T[0]
        sy.karg(inbox, "inbox")
        sy.ltab(norm, "exp_out_norm")
        a.i(f"v_lshrrev_b32_e32 {R.VS[3]}, 2, {R.VLANE}")
        for rg in range(2):
            a.i(f"s_and_b32 {t}, {R.W}, 4")
            a.i(f"v_lshl_add_u32 {va[rg]}, {R.VS[3]}, 3, {t}")
            a.ds_load(va[rg], va[rg], L.T8E + 64 * rg, "e")
            a.i(f"v_lshlrev_b32_e32 {R.VS[rg]}, 5, {R.VS[3]}")
            a.i(f"s_lshl_b32 {t}, {R.W}, 2")
            a.i(f"v_add_nc_u32_e32 {R.VS[rg]}, {t}, {R.VS[rg]}")
            a.ds_load(wt[rg], R.VS[rg], L.T8W + 256 * rg, "e")
        a.wait0("km")
        a.i(f"s_lshl_b32 {t}, {R.C}, 7")
        a.add64(norm, norm, t)
        a.dneed("e")
        a.i(f"s_and_b32 {t}, {R.W}, 3")
        a.i(f"s_lshl_b32 {t}, {t}, 3")
        a.i(f"v_and_b32_e32 {R.VS[2]}, 3, {R.VLANE}")
        a.i(f"v_lshlrev_b32_e32 {R.VS[2]}, 5, {R.VS[2]}")
        for rg, x in enumerate((R.XG0, R.XG1)):
            a.i(f"v_bfe_u32 {va[rg]}, {va[rg]}, {t}, 8")
            a.exec_(x)  # T8E of rows >= M is not written
            a.i(f"v_cmp_ne_u32_e32 vcc_lo, {NONE}, {va[rg]}")
            a.i(f"s_mov_b32 {mask[rg]}, vcc_lo")
            a.i(f"v_lshl_add_u32 {va[rg]}, {va[rg]}, 15, {R.VS[2]}")
            a.exec_(-1)
        for rg in range(2):
            a.exec_(mask[rg])
            for j in range(2):
                a.load(nv.sub(8 * rg + 4 * j, 4), va[rg], norm, 16 * j, "norm")
        a.exec_(-1)
        a.vsrc()
        rf.free(norm, va)
        rf.hold("P13", inbox, mask, wt, nv)

    def run(self, a, sy, rf):
        got = rf.claim("P13")
        if got is None:
            self.prefetch(a, sy, rf, None)
            got = rf.claim("P13")
        inbox, mask, wt, nv = got
        y, v = rf.v(16, 2, "partial sum of 16 rows"), rf.v(64, 2, "sums of squares")
        va, yr, p = rf.v(), rf.v(), rf.s(2)
        b, t = BOX["SSQ"], R.T[0]
        o = b.addr(a, p, copy=R.K, pick=R.W)
        a.i(f"v_lshrrev_b32_e32 {R.VS[0]}, 2, {R.VLANE}")
        a.i(f"v_and_b32_e32 {R.VS[1]}, 3, {R.VLANE}")
        a.i(f"v_mul_u32_u24_e32 {va}, 0x{b.stride['row']:x}, {R.VS[0]}")
        a.i(f"v_lshl_add_u32 {va}, {R.VS[1]}, 4, {va}")
        a.i(f"v_lshlrev_b32_e32 {yr}, 10, {R.VS[0]}")
        a.i(f"v_lshl_add_u32 {yr}, {R.VS[1]}, 5, {yr}")
        a.i(f"s_lshl_b32 {t}, {R.W}, 7")
        a.sadd(t, t, L.YR.at)
        a.i(f"v_add_nc_u32_e32 {yr}, {t}, {yr}")
        for r in y:
            a.i(f"v_mov_b32_e32 {r}, 0")
        sy.spin(YDONE, R.NEX, self.site(3))  # Y of all experts is in LDS
        loop, none, done = (a.newlabel(n) for n in ("fl", "fn", "fd"))
        left = rf.s(name="row groups left")
        a.need("norm")
        a.smov(left, 2)
        a.label(loop)  # rows 0-7, then 8-15 in the same registers
        a.i(f"s_cmp_eq_u32 {mask[0]}, 0")
        a.br("scc1", none)
        a.exec_(mask[0])
        sy.poll([Op(v.sub(4 * j, 4), va, p, o + 64 * j) for j in range(16)], self.site(1))
        for j in range(2):
            a.ds_load(y.sub(4 * j, 4), yr, 16 * j, "y")
        n = 64
        while n > 2:  # a fixed tree: the same bits on every CU
            n //= 2
            for j in range(0, n, 2):
                a.i(f"v_pk_add_f32 {v.sub(j, 2)}, {v.sub(j, 2)}, {v.sub(n + j, 2)}")
        s = v[0]
        a.i(f"v_add_f32_e32 {s}, {v[0]}, {v[1]}")
        for k in (1, 2):
            a.i(f"v_add_f32_dpp {s}, {s}, {s} row_xmask:{k}")
        a.i(f"v_mul_f32_e32 {s}, 0x39000000, {s}")  # 1 / 8192
        a.i(f"v_add_f32_e32 {s}, 0x2b8cbccc, {s}")  # 1e-12
        a.i(f"v_rsq_f32_e32 {s}, {s}")
        a.i(f"v_mul_f32_e32 {s}, {s}, {wt[0]}")
        a.dneed("y")
        for j in range(8):
            a.i(f"v_mul_f32_e32 {y[j]}, {y[j]}, {s}")
        for j in range(8):
            a.i(f"v_mul_f32_e32 {y[j]}, {y[j]}, {nv[j]}")
        a.exec_(-1)
        a.label(none)
        a.i(f"s_sub_co_u32 {left}, {left}, 1")
        a.i(f"s_cmp_eq_u32 {left}, 0")
        a.br("scc1", done)
        for j in range(8):
            a.i(f"v_mov_b32_e32 {y[8 + j]}, {y[j]}")
        for j in range(8):
            a.i(f"v_mov_b32_e32 {y[j]}, 0")
        for j in range(8):
            a.i(f"v_mov_b32_e32 {nv[j]}, {nv[8 + j]}")
        a.i(f"v_mov_b32_e32 {wt[0]}, {wt[1]}")
        a.smov(mask[0], mask[1])
        a.add64(p, p, 8 * b.stride["row"])
        a.i(f"v_add_nc_u32_e32 {yr}, 8192, {yr}")
        a.br("", loop)
        a.label(done)

        def last():
            bf = v.sub(0, 8)
            for j in range(8):
                k = (2 * j + 8) % 16  # y holds rows 8-15 first
                a.i(f"v_cvt_pk_bf16_f32 {bf[j]}, {y[k]}, {y[k + 1]}")
            a.i("s_wait_storecnt 48")  # 62 may be open
            sy.push(BOX["AR2b"], bf, inbox)

        sy.red(0, R.W, 8, y, v.sub(0, 32), last, self.site(2))
        rf.free(inbox, mask, wt, nv, y, v, va, yr, p, left)
        self.hooks(a, sy, rf)


PHASES = {13: Fold()}
