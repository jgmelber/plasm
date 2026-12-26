# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""merge.py: P4 (DESIGN.md 8): row r = c >> 4, query head j = c & 15 on CU c. The partial results OP (already divided by their own sum l), ML
{m, l} of the S units of the request -> softmax over all of them -> BF16 -> ATT, 8 copies.

  mx = max m_u;  g_u = l_u exp(m_u - mx);  ATT = sum g_u OP_u / sum g_u

Units go in pairs from the end (one b128 a lane reads 2 of them): pair q = units 2 q - odd, 2 q - odd + 1 with odd = S & 1; only pair 0 can lack
its first unit. P = ceil(S / 2) pairs, wave w adds up pairs [w P / 8, (w + 1) P / 8). It loads a window of 2 (S <= 32) or 16 pairs that lies
inside the request; what belongs to another wave gets the weight 0. OP of a unit without keys (l = 0) must be finite.

P3DONE: every wave counts here when it comes from P3, and P4 ends (and uses BANK0) only when all 8 have: P3 keeps its queries in the LDS that
the reductions of P4 and P5 use."""

from . import lds as L
from . import regs as R
from .asm import S
from .boxes import BOX, LTAB
from .heads import across
from .phase import Phase
from .sync import Op

L.CNT.setdefault("P3DONE", 0x0EC)
OP, ML, ATT = BOX["OP"], BOX["ML"], BOX["ATT"]


def att_lanes(a, va):
    """va = offset of lane l in ATT: dims 8 (l & 15) ..+7 of the head, the copies k + 4 in lanes 16..31"""
    a.i(f"v_lshlrev_b32_e32 {va}, 8, {R.VLANE}")
    a.i(f"v_and_b32_e32 {va}, 0xe00, {va}")  # block of 16 columns
    a.i(f"v_and_b32_e32 {R.VS[0]}, 1, {R.VLANE}")
    a.i(f"v_lshl_add_u32 {va}, {R.VS[0]}, 4, {va}")
    a.i(f"v_lshrrev_b32_e32 {R.VS[0]}, 4, {R.VLANE}")
    assert ATT.stride["copy"] == 1 << 18
    a.i(f"v_lshl_add_u32 {va}, {R.VS[0]}, 20, {va}")


def att_addr(a, p):
    """p + immediate = ATT[copy 0][tile 0][first block of head n], row h; copies 262,144 B apart"""
    o = ATT.addr(a, p, block=(R.N, 8, 0))
    a.smul(R.T[17], R.H, 32)
    a.add64(p, p, R.T[17])
    return o


class Merge(Phase):
    num, name = 4, "merge"
    needs, gives, lds = ("OP", "ML"), ("ATT",), ("BANK0",)

    # ---- units of the request of row h; P1 calls the three steps under its waits, alone run() does
    def under_p1(self, a, sy, rf, step):
        T = R.T
        if step == 0:
            self.c = dict(  # noqa: C408
                u0=rf.s(name="first unit"),
                S=rf.s(name="units of the request"),
                rec=rf.s(name="unit record, first word"),
            )
            self.p = dict(up=rf.s(2, name="unit plan"), glob=rf.s(name="is_glob"))  # noqa: C408
            sy.karg(self.p["up"], "units")
            a.i(f"s_load_b32 {self.p['glob']}, {R.LTE}, 0x{LTAB['is_glob']:x}")
            return
        c, up, glob = self.c, *self.p.values()
        if step == 1:
            self.v = rf.v(8, name="unit records")
            a.wait0("km")
            a.i(f"s_cmp_lg_u32 {glob}, 0")
            a.i(f"s_cselect_b32 {T[0]}, 0x1000, 0")
            a.add64(up, up, T[0])
            for g in range(8):
                a.load(self.v[g], R.VL16, up, 512 * g, "units")
            return
        a.need("units")
        a.smov(c["u0"], 0)
        a.smov(c["S"], 0)
        v = R.VS
        for g in reversed(range(8)):  # record: slot, rows, first row, last (bytes); rows 0: no unit
            a.i(f"v_bfe_u32 {v[0]}, {self.v[g]}, 16, 8")
            a.i(f"v_bfe_u32 {v[1]}, {self.v[g]}, 8, 8")
            a.i(f"v_sub_nc_u32_e32 {v[0]}, {R.H}, {v[0]}")
            a.i(f"v_cmp_lt_u32_e32 vcc_lo, {v[0]}, {v[1]}")
            a.i(f"s_ctz_i32_b32 {T[0]}, vcc_lo")
            a.sadd(T[0], T[0], 32 * g)
            a.i(f"s_bcnt1_i32_b32 {T[1]}, vcc_lo")  # SCC = any
            a.i(f"s_cselect_b32 {c['u0']}, {T[0]}, {c['u0']}")
            a.sadd(c["S"], c["S"], T[1])
        a.i(f"s_lshl_b32 {T[0]}, {c['u0']}, 4")
        a.add64(up, up, T[0])
        a.i(f"s_load_b32 {c['rec']}, {up}, 0")
        a.wait0("km")
        rf.free(up, glob, self.v)
        rf.hold("merge", *c.values())

    # ----
    def run(self, a, sy, rf):
        got = rf.claim("merge")
        if got is None:
            for step in range(3):
                self.under_p1(a, sy, rf, step)
            got = rf.claim("merge")
        c = dict(zip(self.c, got))
        u0, S_, rec = c["u0"], c["S"], c["rec"]
        T = R.T
        sy.arrive("P3DONE")
        wait, end, big, polled, few = (a.newlabel(x) for x in ("mw", "me", "mb", "mp", "mf"))
        pml, pop, pop1 = (rf.s(2, name=n) for n in ("ML of the request", "OP window", "OP pair 1"))
        P, odd, s, own = (
            rf.s(name="pairs"),
            rf.s(name="S is odd"),
            rf.s(name="first pair of the window"),
            rf.s(name="lanes with own units"),
        )
        o = rf.v(64, 2, "OP: 16 pairs x 8 dims")
        ml = rf.v(16, 2, "ML of all units")
        me = rf.v(2, 2, "ML of the window")
        va0, va1, vm, vo = (rf.v(name=n) for n in ("OP pair 0", "OP pair 1", "ML all", "ML window"))
        vb = rf.v(3, name="ML all, further pieces")
        acc = rf.v(12, 2, "sum g OP (8), g, 0")
        g, q = rf.v(name="g of a pair"), rf.v(name="unit of a lane")
        a.i(f"s_cmp_ge_u32 {R.H}, {R.M}")
        a.br("scc1", wait)

        a.c("addresses: request row, pairs of this wave")
        rq, st, en, t = T[0], T[1], T[2], T[3]
        a.i(f"s_bfe_u32 {rq}, {rec}, 0x80010")
        a.i(f"s_sub_co_u32 {rq}, {R.H}, {rq}")
        oml = ML.addr(a, pml, rq=rq, head=R.N)
        a.smul(t, u0, ML.stride["unit"])
        a.add64(pml, pml, t)
        oop = OP.addr(a, pop, rq=rq, head=R.N)
        a.smul(t, u0, OP.stride["unit"])
        a.add64(pop, pop, t)
        a.i(f"s_and_b32 {odd}, {S_}, 1")
        a.sadd(P, S_, 1)
        a.i(f"s_lshr_b32 {P}, {P}, 1")
        a.i(f"s_mul_i32 {st}, {P}, {R.W}")
        a.sadd(en, st, P)
        a.i(f"s_lshr_b32 {st}, {st}, 3")
        a.i(f"s_lshr_b32 {en}, {en}, 3")
        a.i(f"s_sub_co_u32 {t}, {P}, 16")
        a.i(f"s_min_u32 {t}, {t}, {st}")
        a.i(f"s_cmp_gt_u32 {S_}, 32")
        a.i(f"s_cselect_b32 {s}, {t}, {st}")
        a.c("ML of the window: lane l = pair s + (l & 15), half l >> 4; own = pair in [start, end) and the unit exists")
        v = R.VS
        a.i(f"v_and_b32_e32 {v[0]}, 15, {R.VLANE}")
        a.i(f"v_add_nc_u32_e32 {v[0]}, {s}, {v[0]}")
        a.i(f"v_lshrrev_b32_e32 {q}, 4, {R.VLANE}")
        a.i(f"v_lshl_add_u32 {q}, {v[0]}, 1, {q}")
        a.i(f"v_subrev_nc_u32_e32 {q}, {odd}, {q}")
        a.i(f"v_cmp_le_u32_e64 {own}, {st}, {v[0]}")
        a.i(f"v_cmp_gt_u32_e64 {T[4]}, {en}, {v[0]}")
        a.i(f"v_cmp_le_i32_e64 {T[5]}, 0, {q}")
        a.i(f"s_and_b32 {own}, {own}, {T[4]}")
        a.i(f"s_and_b32 {own}, {own}, {T[5]}")
        a.i(f"s_sub_co_u32 {t}, {S_}, 1")
        a.i(f"v_min_i32_e32 {q}, {t}, {q}")
        a.i(f"v_max_i32_e32 {q}, 0, {q}")
        a.i(f"v_lshlrev_b32_e32 {vo}, 3, {q}")
        a.c("OP: 16 l from unit 2 q - odd on; pair 0 without its first unit reads the second one twice")

        def first(pair, d):
            a.i(f"s_cmp_eq_u32 {pair}, 0")
            a.i(f"s_cselect_b32 {T[4]}, {odd}, 0")
            a.i(f"s_lshl_b32 {T[4]}, {T[4]}, 8")
            a.i(f"v_and_b32_e32 {d}, 16, {R.VLANE}")
            a.i(f"v_cmp_eq_u32_e32 vcc_lo, 0, {d}")
            a.i(f"v_mov_b32_e32 {d}, {T[4]}")
            a.i(f"v_cndmask_b32_e32 {d}, 0, {d}, vcc_lo")
            a.i(f"v_add_nc_u32_e32 {d}, {R.VL16}, {d}")

        first(s, va0)
        a.smul(T[6], odd, 256)
        a.i(f"s_sub_co_u32 {pop[0]}, {pop[0]}, {T[6]}")
        a.i(f"s_sub_co_ci_u32 {pop[1]}, {pop[1]}, 0")
        a.i(f"s_cmp_gt_u32 {S_}, 32")
        a.br("scc1", big)

        a.c("S <= 32: 2 pairs a wave")
        a.i(f"s_sub_co_u32 {T[7]}, {P}, 1")
        a.sadd(T[8], s, 1)
        a.i(f"s_min_u32 {T[8]}, {T[8]}, {T[7]}")
        first(T[8], va1)
        a.smul(T[8], T[8], 512)
        a.add64(pop1, pop, T[8])
        a.smul(T[7], s, 512)
        a.add64(pop, pop, T[7])
        a.i(f"v_min_u32_e32 {vm}, {t}, {R.VLANE}")
        a.i(f"v_lshlrev_b32_e32 {vm}, 3, {vm}")
        sy.poll(
            [
                Op(o.sub(0, 4), va0, pop, oop),
                Op(o.sub(4, 4), va1, pop1, oop),
                Op(ml.sub(0, 2), vm, pml, oml),
                Op(me, vo, pml, oml),
            ],
            self.site(1),
        )
        a.br("", polled)

        a.label(big)
        a.c("up to 256 units: a window of 16 pairs")
        a.smul(T[7], s, 512)
        a.add64(pop, pop, T[7])
        a.i(f"s_sub_co_u32 {T[8]}, {P}, 1")
        vms = [vm, *vb]
        for i, d in enumerate(vms):  # lane l: pair min(32 i + l, P - 1)
            a.i(f"v_add_nc_u32_e32 {d}, {32 * i}, {R.VLANE}")
            a.i(f"v_min_u32_e32 {d}, {T[8]}, {d}")
            a.i(f"v_lshlrev_b32_e32 {d}, 1, {d}")
            a.i(f"v_subrev_nc_u32_e32 {d}, {odd}, {d}")
            a.i(f"v_max_i32_e32 {d}, 0, {d}")
            a.i(f"v_lshlrev_b32_e32 {d}, 3, {d}")
        sy.poll(
            [Op(ml.sub(4 * i, 4), d, pml, oml) for i, d in enumerate(vms)]
            + [Op(me, vo, pml, oml)]
            + [Op(o.sub(4 * i, 4), va0 if i == 0 else R.VL16, pop, oop + 512 * i) for i in range(16)],
            self.site(2),
        )
        for i in range(4):
            a.i(f"v_max_num_f32_e32 {ml[4 * i]}, {ml[4 * i]}, {ml[4 * i + 2]}")
        a.i(f"v_max3_num_f32 {ml[0]}, {ml[0]}, {ml[4]}, {ml[8]}")
        a.i(f"v_max_num_f32_e32 {ml[0]}, {ml[0]}, {ml[12]}")

        a.label(polled)
        a.c("g = l exp(m - mx) of the own units")
        across(a, "max_num_f32", ml[0], ml[1])
        a.i(f"v_sub_f32_e32 {me[0]}, {me[0]}, {ml[0]}")
        a.i(f"v_mul_f32_e32 {me[0]}, 0x3fb8aa3b, {me[0]}")  # log2 e
        a.i(f"v_exp_f32_e32 {me[0]}, {me[0]}")
        a.i(f"v_mul_f32_e32 {me[0]}, {me[1]}, {me[0]}")
        a.i(f"v_cndmask_b32_e64 {acc[8]}, 0, {me[0]}, {own}")
        for i in (*range(8), 9, 10, 11):
            a.i(f"v_mov_b32_e32 {acc[i]}, 0")

        def add(pairs):
            for i in pairs:
                a.i(f"v_mov_b32_dpp {g}, {acc[8]} row_share:{i} row_mask:0xf bank_mask:0xf")
                for r in range(4):
                    for h in range(2):
                        d = acc[2 * r + h]
                        a.i(f"v_fma_mix_f32_bf16 {d}, {o[4 * i + r]}, {g}, {d} op_sel:[{h},0,0] op_sel_hi:[1,0,0]")

        add(range(2))
        a.i(f"s_cmp_gt_u32 {S_}, 32")
        a.br("scc0", few)
        add(range(2, 16))
        a.label(few)
        a.label(wait)
        sy.await_all("P3DONE", self.site(3))
        a.i(f"s_cmp_ge_u32 {R.H}, {R.M}")
        a.br("scc1", end)

        def last():
            t, u = ml[0], ml[1]
            a.smov(T[0], 0x76543210)
            a.smov(T[1], 0xFEDCBA98)
            for i in range(8):  # lanes 0-15 and 16-31 hold the same dims
                a.i(f"v_permlanex16_b32 {o[i]}, {acc[i]}, {T[0]}, {T[1]}")
            for i in range(0, 8, 2):
                a.i(f"v_pk_add_f32 {acc.sub(i, 2)}, {acc.sub(i, 2)}, {o.sub(i, 2)}")
            across(a, "add_f32", acc[8], t)
            a.i(f"v_rcp_f32_e32 {t}, {acc[8]}")
            for i in range(8):
                a.i(f"v_mul_f32_e32 {acc[i]}, {acc[i]}, {t}")
            for i in range(4):
                a.i(f"v_cvt_pk_bf16_f32 {o[i]}, {acc[2 * i]}, {acc[2 * i + 1]}")
            p = S(T[2], 2)
            im = att_addr(a, p)
            att_lanes(a, u)
            for k in range(4):
                a.store(u, o.sub(0, 4), p, im + k * ATT.stride["copy"], "DEV")

        sy.red(0, R.W, 8, acc, o.sub(0, 60), last, self.site(4))
        a.label(end)
        rf.free(u0, S_, rec, pml, pop, pop1, P, odd, s, own, o, ml, me, va0, va1, vm, vo, vb, acc, g, q)
        self.hooks(a, sy, rf)

    def resets(self, a, sy, rf, point, rows, par):
        """ATT: the 256 B of row h, head n in all copies; wave h & 7 does it (rows is M here)"""
        skip, va, p = a.newlabel("mr"), rf.v(name="ATT lane offset"), S(R.T[0], 2)
        a.i(f"s_cmp_ge_u32 {R.H}, {rows}")
        a.br("scc1", skip)
        a.i(f"s_and_b32 {R.T[2]}, {R.H}, 7")
        a.i(f"s_cmp_lg_u32 {R.T[2]}, {R.W}")
        a.br("scc1", skip)
        att_lanes(a, va)
        for i in range(4):
            a.i(f"v_mov_b32_e32 {R.VS[i]}, -1")
        o = att_addr(a, p)
        for k in range(4):
            a.store(va, R.VS, p, o + k * ATT.stride["copy"], "DEV")
        a.label(skip)
        rf.free(va)


PHASES = {4: Merge()}
