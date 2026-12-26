# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""route.py: P8 (DESIGN.md 6.8).

P8a   CU r < M: sum of the 16 partial logits of row r, sigmoid + router_bias, the 8 best experts, weights -> T8 [parity][8 copies][r]
      {f32 w[8], u32 e[8]}, best first. Same arithmetic and tie order as part B of k_cb_router_fused_ergo: the winner of equal
      scores has the smallest (bitrev5(e & 31), e >> 5)
P8    all CUs, wave w < 4: rows 4 w ..+3 of T8 (so an LDS dword of PICK has one writer) -> the tables of the active local experts in LDS (T8W, T8E, RMASK, PICK, AMASK), then
      T8CNT; R.AM = AMASK, R.NEX = number of active local experts"""

from . import lds as L
from . import regs as R
from .boxes import BOX
from .phase import Phase
from .sync import Op

T = R.T


class Keys:
    """8 pairs of VGPRs a lane, {low: (255 - tie) << 8 | expert, high: score as an ordered integer}, sorted with the largest first"""

    def __init__(self, k, spare):
        self.k, self.free = k, spare  # lists of pairs

    def layer(self, a, *ij):
        """compare-exchanges: the larger key of each two places goes to the first"""
        ij = [(ij[n], ij[n + 1]) for n in range(0, len(ij), 2)]
        for n, (i, j) in enumerate(ij):
            a.i(f"v_cmp_gt_u64_e64 {T[n]}, {self.k[j]}, {self.k[i]}")
        for n, (i, j) in enumerate(ij):
            x, y, d = self.k[i], self.k[j], self.free[n]
            for h in range(2):
                a.i(f"v_cndmask_b32_e64 {d[h]}, {x[h]}, {y[h]}, {T[n]}")
            for h in range(2):
                a.i(f"v_cndmask_b32_e64 {y[h]}, {y[h]}, {x[h]}, {T[n]}")
            self.k[i], self.free[n] = d, x

    def sort(self, a):
        for ij in (
            (0, 2, 1, 3, 4, 6, 5, 7),
            (0, 4, 1, 5, 2, 6, 3, 7),
            (0, 1, 2, 3, 4, 5, 6, 7),
            (2, 4, 3, 5),
            (1, 4, 3, 6),
            (1, 2, 3, 4, 5, 6),
        ):
            self.layer(a, *ij)

    def merges(self, a, other, n):
        """all 32 lanes end with the 8 largest of the wave: with lane ^ 16, 8, 4, 2, 1 in turn, the 8 largest of both, sorted.
        A loop, because unrolled it is 4 KB; n: SGPR"""
        loop, body = a.newlabel("ml"), a.newlabel("mb")
        a.smov(T[8], 0x76543210)
        a.smov(T[9], 0xFEDCBA98)
        a.smov(n, 16)
        a.label(loop)
        for mask in (16, 8, 4, 2, 1):
            no = a.newlabel("mn")
            if mask > 1:
                a.i(f"s_cmp_eq_u32 {n}, {mask}")
                a.br("scc0", no)
            for j in range(8):
                for h in range(2):
                    if mask == 16:
                        a.i(f"v_permlanex16_b32 {other[2 * j + h]}, {self.k[j][h]}, {T[8]}, {T[9]}")
                    else:
                        a.i(
                            f"v_mov_b32_dpp {other[2 * j + h]}, {self.k[j][h]} row_xmask:{mask} row_mask:0xf bank_mask:0xf"
                        )
            if mask > 1:
                a.br("", body)
                a.label(no)
        a.label(body)
        k0, free0 = list(self.k), list(self.free)
        self.best(a, other)
        # back to the registers of the loop's start: every place that moved, over the free pairs
        todo = {int(d): (d, x) for d, x in zip(k0, self.k) if d != x}
        busy = {int(x) for x in self.k}
        while todo:
            ready = [d for d in todo if d not in busy]
            if ready:
                d, x = todo.pop(ready[0])
            else:  # only cycles left: open one through a pair that is free
                d0, (_, x) = next(iter(todo.items()))
                d = next(p for p in free0 if int(p) not in busy)
                todo[d0] = (todo[d0][0], d)
            for h in range(2):
                a.i(f"v_mov_b32_e32 {d[h]}, {x[h]}")
            busy.discard(int(x))
            busy.add(int(d))
        self.k, self.free = k0, free0
        a.i(f"s_lshr_b32 {n}, {n}, 1")
        a.i(f"s_cmp_lg_u32 {n}, 0")
        a.br("scc1", loop)

    def best(self, a, other):
        for j in range(8):
            a.i(f"v_cmp_gt_u64_e64 {T[j]}, {other.sub(2 * (7 - j), 2)}, {self.k[j]}")
        for j in range(8):
            for h in range(2):
                a.i(f"v_cndmask_b32_e64 {self.k[j][h]}, {self.k[j][h]}, {other[2 * (7 - j) + h]}, {T[j]}")
        for ij in ((0, 4, 1, 5, 2, 6, 3, 7), (0, 2, 1, 3, 4, 6, 5, 7), (0, 1, 2, 3, 4, 5, 6, 7)):
            self.layer(a, *ij)


class Route(Phase):
    num, name = 8, "routing"
    waves = "C"
    needs, gives, lds = ("LOGP",), ("T8",), ("BANK0",)
    prefetch_under = 6
    key = "P8 bias"

    def prefetch(self, a, sy, rf, under):
        """router_bias for the CUs with a row. A short wait for the pointer, under the long wait of `under`"""
        skip, bias = a.newlabel("rp"), rf.v(8, 2, "router_bias")
        a.i(f"s_cmp_ge_u32 {R.C}, {R.M}")
        a.br("scc1", skip)
        self.load_bias(a, sy, rf, bias)
        a.label(skip)
        rf.hold(self.key, bias)

    def load_bias(self, a, sy, rf, bias):
        p = rf.s(2, name="router_bias")
        sy.ltab(p, "router_bias")
        a.wait0("km")
        for i in range(2):
            a.load(bias.sub(4 * i, 4), R.VL16, p, 512 * i, self.key)
        rf.free(p)

    # expert of register j = 4 i + k in lane l: 128 i + 4 l + k
    def top8(self, a, rf, z, bias, low, dst, o8, vdst):
        """z: 8 logits a lane. Every lane ends with the 8 winners; lane l stores 16 bytes: copy l >> 2, piece l & 3"""
        s, keys, spare, other = (
            rf.v(8, 2, "scores"),
            rf.v(16, 2, "keys"),
            rf.v(8, 2, "spare keys"),
            rf.v(16, 2, "keys of the partner lane"),
        )
        r8 = range(8)
        a.smov(T[0], 0xBFB8AA3B)  # -log2(e)
        for j in r8:
            a.i(f"v_mul_f32_e32 {s[j]}, {T[0]}, {z[j]}")
        for j in r8:
            a.i(f"v_exp_f32_e32 {s[j]}, {s[j]}")
        for j in r8:
            a.i(f"v_add_f32_e32 {s[j]}, 1.0, {s[j]}")
        for j in r8:
            a.i(f"v_rcp_f32_e32 {s[j]}, {s[j]}")
        a.i(f"v_add_nc_u32_e32 {other[0]}, 0x{L.BANK[0].at:x}, {R.VL16}")
        for i in range(2):  # for the look-up by expert id; the bank belongs to this wave until T8CNT is full
            a.ds_store(other[0], s.sub(4 * i, 4), 512 * i)
        for j in r8:
            a.i(f"v_add_f32_e32 {z[j]}, {s[j]}, {bias[j]}")
        for j in r8:  # float order -> unsigned order
            a.i(f"v_ashrrev_i32_e32 {keys[2 * j]}, 31, {z[j]}")
        for j in r8:
            a.i(f"v_or_b32_e32 {keys[2 * j]}, 0x80000000, {keys[2 * j]}")
        for j in r8:
            a.i(f"v_xor_b32_e32 {keys[2 * j + 1]}, {keys[2 * j]}, {z[j]}")
        for j in r8:
            a.i(f"v_mov_b32_e32 {keys[2 * j]}, {low[j]}")
        k = Keys([keys.sub(2 * j, 2) for j in r8], [spare.sub(2 * j, 2) for j in range(4)])
        k.sort(a)
        k.merges(a, other, T[10])
        e, w, t = other.sub(0, 8), other.sub(8, 8), z
        for j in r8:
            a.i(f"v_and_b32_e32 {e[j]}, 0xff, {k.k[j][0]}")
        for j in r8:
            a.i(f"v_lshl_add_u32 {t[j]}, {e[j]}, 2, 0x{L.BANK[0].at:x}")
        a.wait0("ds")
        for j in r8:
            a.ds_load(w[j], t[j], 0, "score")
        a.dneed("score")
        tot = t[0]
        a.i(f"v_add_f32_e32 {tot}, 0, {w[0]}")
        for j in range(1, 8):
            a.i(f"v_add_f32_e32 {tot}, {w[j]}, {tot}")
        a.i(f"v_add_f32_e32 {tot}, 0x1e3ce508, {tot}")  # + 1e-20
        a.i(f"v_rcp_f32_e32 {tot}, {tot}")
        a.i(f"v_mul_f32_e32 {tot}, 0x403504f3, {tot}")  # sqrt(8)
        for j in r8:
            a.i(f"v_mul_f32_e32 {w[j]}, {w[j]}, {tot}")
        for n in range(1, 4):
            a.smov(T[n], 0x11111111 << n)
        out = s.sub(0, 4)
        for j in range(4):
            a.i(f"v_cndmask_b32_e64 {out[j]}, {w[j]}, {w[4 + j]}, {T[1]}")
        for j in range(4):
            a.i(f"v_cndmask_b32_e64 {out[j]}, {out[j]}, {e[j]}, {T[2]}")
        for j in range(4):
            a.i(f"v_cndmask_b32_e64 {out[j]}, {out[j]}, {e[4 + j]}, {T[3]}")
        a.store(vdst, out, dst, o8, "DEV")
        rf.free(s, keys, spare, other)

    def rows(self, a, sy, rf):
        """P8a"""
        bias = (rf.claim(self.key) or (None,))[0]
        skip = a.newlabel("ra")
        a.i(f"s_cmp_ge_u32 {R.C}, {R.M}")
        a.br("scc1", skip)
        if bias is None:
            bias = rf.v(8, 2, "router_bias")
            self.load_bias(a, sy, rf, bias)
        src, dst = rf.s(2, name="LOGP"), rf.s(2, name="T8")
        low, z, tmp, vd = (
            rf.v(8, 1, "low words of the keys"),
            rf.v(16, 2, "logits"),
            rf.v(16, 2, "partials"),
            rf.v(name="T8 lanes"),
        )
        for j in range(8):
            a.i(f"v_lshl_add_u32 {z[j]}, {R.VLANE}, 2, {128 * (j >> 2) + (j & 3)}")  # expert
        for j in range(8):
            a.i(f"v_bfrev_b32_e32 {low[j]}, {z[j]}")
        for j in range(8):
            a.i(f"v_lshrrev_b32_e32 {low[j]}, 27, {low[j]}")
        for j in range(8):
            a.i(f"v_lshlrev_b32_e32 {low[j]}, 3, {low[j]}")
        for j in range(8):
            a.i(f"v_lshrrev_b32_e32 {tmp[j]}, 5, {z[j]}")
        for j in range(8):
            a.i(f"v_add_nc_u32_e32 {low[j]}, {tmp[j]}, {low[j]}")  # tie
        for j in range(8):
            a.i(f"v_sub_nc_u32_e32 {low[j]}, 0xff, {low[j]}")
        for j in range(8):
            a.i(f"v_lshl_or_b32 {low[j]}, {low[j]}, 8, {z[j]}")
        t8 = BOX["T8"]
        a.i(f"v_lshrrev_b32_e32 {vd}, 2, {R.VLANE}")
        a.i(f"v_and_b32_e32 {R.VS[0]}, 3, {R.VLANE}")
        a.i(f"v_lshlrev_b32_e32 {vd}, {t8.stride['copy'].bit_length() - 1}, {vd}")
        a.i(f"v_lshl_add_u32 {vd}, {R.VS[0]}, 4, {vd}")
        o8 = t8.addr(a, dst, par=R.PAR, row=R.C)
        o = BOX["LOGP"].addr(a, src, row=R.C, h=(R.W, 2, 0))
        sy.poll([Op(z.sub(4 * i, 4), R.VL16, src, o + 512 * i) for i in range(4)], self.site(1))
        y = z.sub(0, 8)
        for i in range(0, 8, 2):
            a.i(f"v_pk_add_f32 {y.sub(i, 2)}, {y.sub(i, 2)}, {z.sub(8 + i, 2)}")
        sy.red(0, R.W, 8, y, tmp, lambda: self.top8(a, rf, y, bias, low, dst, o8, vd), self.site(2))
        a.label(skip)
        rf.free(bias, src, dst, low, z, tmp, vd)

    def run(self, a, sy, rf):
        self.rows(a, sy, rf)
        a.c("P8: one lane a pick: row 4 w + (l >> 3), pick l & 7")
        p, mask = rf.s(2, name="T8"), rf.s(name="lanes with a row")
        va, w, e, row, le, t, bit = (
            rf.v(),
            rf.v(name="weight"),
            rf.v(name="expert"),
            rf.v(name="row"),
            rf.v(name="local expert"),
            rf.v(),
            rf.v(2, 2),
        )
        none, nolocal = a.newlabel("rn"), a.newlabel("rl")
        t8 = BOX["T8"]
        a.i(f"s_lshl_b32 {T[0]}, {R.W}, 2")  # rows from 4 w on
        a.i(f"s_sub_co_i32 {T[1]}, {R.M}, {T[0]}")
        a.i(f"s_cmp_le_i32 {T[1]}, 0")
        a.br("scc1", none)
        a.i(f"s_lshl_b32 {T[2]}, {T[1]}, 3")
        a.i(f"s_bfm_b32 {mask}, {T[2]}, 0")
        a.i(f"s_cmp_ge_i32 {T[1]}, 4")
        a.i(f"s_cselect_b32 {mask}, -1, {mask}")
        pick = bit[0]
        a.i(f"v_and_b32_e32 {pick}, 7, {R.VLANE}")
        a.i(f"v_lshrrev_b32_e32 {row}, 3, {R.VLANE}")
        a.i(f"v_add_nc_u32_e32 {row}, {T[0]}, {row}")
        a.i(f"v_lshlrev_b32_e32 {va}, {t8.stride['row'].bit_length() - 1}, {row}")
        a.i(f"v_lshl_add_u32 {va}, {pick}, 2, {va}")
        o = t8.addr(a, p, par=R.PAR, copy=R.K)
        a.exec_(mask)
        sy.poll([Op(w, va, p, o), Op(e, va, p, o + 32)], self.site(3))
        a.i(f"v_lshrrev_b32_e32 {t}, 6, {e}")
        a.i(f"v_and_b32_e32 {le}, 63, {e}")
        a.i(f"v_lshlrev_b32_e32 {va}, 3, {row}")
        a.i(f"v_add_nc_u32_e32 {va}, {pick}, {va}")  # 8 row + pick
        a.i(f"v_cmp_eq_u32_e32 vcc_lo, {R.RANK}, {t}")
        a.i(f"s_and_b32 {T[0]}, vcc_lo, {mask}")
        a.i(f"v_cndmask_b32_e32 {t}, 0xff, {le}, vcc_lo")
        a.ds_op("store_b8", va, t, L.T8E)
        a.i(f"v_lshlrev_b32_e32 {t}, 2, {va}")
        a.ds_store(t, w, L.T8W)
        a.i(f"s_cmp_eq_u32 {T[0]}, 0")
        a.br("scc1", nolocal)
        a.exec_(T[0])
        a.i(f"v_lshl_add_u32 {va}, {le}, 6, {row}")
        a.ds_op("store_b8", va, pick, L.PICK)
        a.vsrc()
        a.i(f"v_lshlrev_b64_e64 {bit}, {row}, 1")
        a.i(f"v_lshlrev_b32_e32 {va}, 3, {le}")
        a.ds_op("or_b64", va, bit, L.RMASK)
        a.vsrc()
        a.i(f"v_lshlrev_b64_e64 {bit}, {le}, 1")
        a.ds_op("or_b64", R.VZERO, bit, L.AMASK)
        a.label(nolocal)
        a.exec_(-1)
        a.label(none)
        sy.arrive("T8CNT")
        sy.await_all("T8CNT", self.site(4))
        a.ds_load(bit, R.VZERO, L.AMASK, "mask")
        a.dneed("mask")
        for i in range(2):
            a.i(f"v_readfirstlane_b32 {R.AM[i]}, {bit[i]}")
        a.i(f"s_bcnt1_i32_b64 {R.NEX}, {R.AM}")
        rf.free(p, mask, va, w, e, row, le, t, bit)
        self.hooks(a, sy, rf)

    def resets(self, a, sy, rf, point, rows, par):
        """CU r < rows, wave w: copy w of row r. Not at E1: there the other CUs still read the routes of the layer before from it"""
        if point == "E1":
            return
        skip = a.newlabel("rr")
        a.i(f"s_cmp_ge_u32 {R.C}, {rows}")
        a.br("scc1", skip)
        sy.reset(BOX["T8"], [dict(par=par, copy=R.W, row=R.C)], exec=0xF)  # noqa: C408
        a.label(skip)


PHASES = {8: Route()}
