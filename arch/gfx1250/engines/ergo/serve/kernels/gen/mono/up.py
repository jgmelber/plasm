# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""up.py: P11 expert up + P11r reduce (DESIGN.md 6.9), r01.

up      CU (slice h, group n), wave w: outputs 256 n + 32 w ..+31 of every active expert on columns 512 h ..+511 of all rows. One tile of 16 rows:
        x stays in registers for the whole phase, lane = row, and the store of an expert keeps only its own rows -> UPP
reduce  route (row r, pick q), outputs 128 d ..+127: CU 32 q + d, wave r & 7. So a wave has at most two routes a layer, rows w and w + 8. It serves the
        route of expert number j after its own up item j + BEHIND, when the other CUs are normally done with j -> INTER (codes and scales; no live words)"""

from . import lds as L
from . import regs as R
from .asm import S
from .boxes import BOX, LTAB
from .excells import W1, Op, Rows, next_expert, products, weights
from .phase import Phase

BEHIND = 2
NONE = 255
XROW = 528  # bytes a row in XE: 512 codes, 16 scales


class Up(Phase):
    num, name = 11, "expert up"
    needs, gives = ("UPP",), ("UPP", "INTER")
    cells, lds = ("W1",), ("XE",)
    prefetch_under = 8

    def prefetch(self, a, sy, rf, under):
        """at the end of P8, when the tables are complete: which items this wave reduces (one LDS read)"""
        idx, v = rf.s(2, name="P11 items of my routes, rows w and w + 8"), rf.v()
        self.mine(a, rf, idx, v)
        rf.free(v)
        rf.hold("P11", idx)

    def run(self, a, sy, rf):
        """XE is complete and T8CNT was waited for by every C wave of the CU; NEX and AM are set (P7, P8)"""
        got = rf.claim("P11")
        if got is None:  # a build without P8's hooks
            self.prefetch(a, sy, rf, None)
            got = rf.claim("P11")
        idx = got[0]
        for q in self.build.phases:
            if q.num == 13 and "P13" not in rf.held:
                q.prefetch(a, sy, rf, self)
        end = a.newlabel("up_end")
        a.i(f"s_cmp_eq_u32 {R.NEX}, 0")
        a.br("scc1", end)
        x, xs = rf.v(64, 2, "x: 4 K tiles"), rf.v(4, 2, "x scales")
        w, ws = rf.v(64, 2, "weights: 4 K tiles x 2 blocks"), rf.v(4, 2, "weight scales")
        y, va, vs = rf.v(16, 2, "32 outputs"), rf.v(name="cell"), rf.v(name="cell scales")
        q, vrow, vout = rf.v(name="pick"), rf.v(name="row part of the UPP address"), rf.v(name="UPP address")
        i, left, e, rm = rf.s(name="item"), rf.s(2, name="experts left"), rf.s(name="expert"), rf.s(name="its rows")
        out, vxe = rf.s(2, name="UPP base"), rf.v(2, 1, "XE address")
        t = R.T[0]
        a.i(f"v_and_b32_e32 {vrow}, 15, {R.VLANE}")
        a.i(f"v_lshrrev_b32_e32 {q}, 4, {R.VLANE}")
        a.i(f"v_mul_u32_u24_e32 {vxe[1]}, {XROW}, {vrow}")
        a.i(f"v_add_nc_u32_e32 {vxe[1]}, 0x{L.XE.at:x}, {vxe[1]}")
        a.i(f"v_lshl_add_u32 {vxe[0]}, {q}, 4, {vxe[1]}")
        a.i(f"v_lshlrev_b32_e32 {vrow}, {BOX['UPP'].stride['row'].bit_length() - 1}, {vrow}")
        a.i(f"v_lshl_add_u32 {vrow}, {q}, 4, {vrow}")  # row, half of a block of 16 columns
        a.i(f"s_lshr_b32 {t}, {R.W}, 2")
        a.i(f"s_lshl1_add_u32 {t}, {R.N}, {t}")
        o = BOX["UPP"].addr(a, out, d=t, h=R.H)
        a.i(f"s_and_b32 {t}, {R.W}, 3")
        a.i(f"s_lshl_b32 {t}, {t}, 6")
        a.add64(out, out, t)
        rows = Rows(a, rf)
        a.i(f"s_mov_b64 {left}, {R.AM}")
        a.smov(i, 0)
        loop, no_up, have = a.newlabel("up"), a.newlabel("ur"), a.newlabel("ux")
        a.label(loop)
        a.i(f"s_cmp_ge_u32 {i}, {R.NEX}")
        a.br("scc1", no_up)
        next_expert(a, e, left)
        rows.ask(e)
        rows.get(rm, q)
        a.i(f"v_lshl_add_u32 {vout}, {q}, {BOX['UPP'].stride['pick'].bit_length() - 1}, {vrow}")
        cell = sy.take("W1", i)
        weights(a, sy, cell, va, vs, w, ws, 0, range(4))
        sy.release(cell)  # as soon as the weights are in registers: the loader waits for the slot
        a.i(f"s_cmp_lg_u32 {i}, 0")
        a.br("scc1", have)
        a.c("first item: x of all rows, 16 rows x 512 codes, 4 scale bytes a K tile")
        for k in range(16):
            a.ds_load(x.sub(4 * k, 4), vxe[0], 32 * k, "x")
        a.ds_load(xs, vxe[1], 512, "x")
        a.wait0("ds")
        a.label(have)
        for k in range(4):
            products(a, y, w, x, ws, xs, k, k)
        for k in range(8):
            a.i(f"v_cvt_pk_bf16_f32 {y[k]}, {y[2 * k]}, {y[2 * k + 1]}")
        a.i("s_wait_storecnt 56")  # 62 may be open
        a.exec_(rm)
        for blk in range(2):
            a.store(vout, y.sub(4 * blk, 4), out, o + 32 * blk, "DEV")
        a.exec_(-1)
        a.label(no_up)
        self.reduce(a, sy, rf, i, idx)
        a.sadd(i, i, 1)
        a.sadd(t, R.NEX, BEHIND)
        a.i(f"s_cmp_lt_u32 {i}, {t}")
        a.br("scc1", loop)
        rows.free()
        rf.free(x, xs, w, ws, y, va, vs, q, vrow, vout, i, left, e, rm, out, vxe)
        a.label(end)
        rf.free(idx)
        self.hooks(a, sy, rf)

    def mine(self, a, rf, idx, v):
        """idx[0], idx[1] = item number of the expert of (row w, pick c >> 5) and (row w + 8, ..), NONE if there is none on this GPU"""
        t, u, m = R.T[1], R.T[2], S(R.T[4], 2)
        a.i(f"s_lshr_b32 {t}, {R.C}, 5")
        a.i(f"s_and_b32 {u}, {t}, 4")
        a.i(f"s_lshl3_add_u32 {u}, {R.W}, {u}")
        a.i(f"v_lshlrev_b32_e32 {v}, 6, {R.VLANE}")  # lane 1: 8 rows on
        a.i(f"v_add_nc_u32_e32 {v}, {u}, {v}")
        a.exec_(3)
        a.ds_load(v, v, L.T8E, "mine")
        a.exec_(-1)
        a.dneed("mine")
        a.i(f"s_and_b32 {t}, {t}, 3")
        a.i(f"s_lshl_b32 {t}, {t}, 3")
        for j, d in enumerate(idx):
            a.i(f"v_readlane_b32 {u}, {v}, {j}")
            a.i(f"s_lshr_b32 {u}, {u}, {t}")
            a.i(f"s_and_b32 {u}, {u}, 0xff")
            a.i(f"s_bfm_b64 {m}, {u}, 0")
            a.i(f"s_and_b64 {m}, {m}, {R.AM}")
            a.i(f"s_bcnt1_i32_b64 {d}, {m}")
            a.i(f"s_cmp_eq_u32 {u}, {NONE}")
            a.i(f"s_cselect_b32 {d}, {NONE}, {d}")
            a.sadd(u, R.W, 8 * j)
            a.i(f"s_cmp_lt_u32 {u}, {R.M}")
            a.i(f"s_cselect_b32 {d}, {d}, {NONE}")

    def reduce(self, a, sy, rf, i, idx):
        """the routes of item i - BEHIND that are mine"""
        again, second, go, end = (a.newlabel(n) for n in ("ra", "rs", "rg", "rx"))
        row, pick, d, p, inter = rf.s(name="row"), rf.s(name="pick"), rf.s(name="d"), rf.s(2), rf.s(2)
        u, va = rf.v(32, 2, "16 partials"), rf.v(name="8 x lane")
        y, m, ex = rf.v(8, 2, "4 outputs a lane"), rf.v(), rf.v()
        t, hi = R.T[6], R.T[7]
        a.label(again)
        a.i(f"s_sub_co_u32 {t}, {i}, {BEHIND}")
        a.i(f"s_cmp_eq_u32 {idx[0]}, {t}")
        a.br("scc0", second)
        a.smov(row, R.W)
        a.smov(idx[0], NONE)
        a.br("", go)
        a.label(second)
        a.i(f"s_cmp_eq_u32 {idx[1]}, {t}")
        a.br("scc0", end)
        a.sadd(row, R.W, 8)
        a.smov(idx[1], NONE)
        a.label(go)
        a.i(f"s_lshr_b32 {pick}, {R.C}, 5")
        a.i(f"s_and_b32 {d}, {R.C}, 31")
        a.i(f"v_lshlrev_b32_e32 {va}, 3, {R.VLANE}")
        o = BOX["UPP"].addr(a, p, row=row, pick=pick, d=d)
        sy.poll([Op(u.sub(2 * h, 2), va, p, o + h * BOX["UPP"].stride["h"]) for h in range(16)], self.site(1))
        a.c("sum in the order of h, ReLU^2")
        a.smov(hi, 0xFFFF0000)
        for h in range(16):
            for j in range(2):
                lo = y[2 * j] if h == 0 else R.VS[2 * j]
                up = y[2 * j + 1] if h == 0 else R.VS[2 * j + 1]
                a.i(f"v_lshlrev_b32_e32 {lo}, 16, {u[2 * h + j]}")
                a.i(f"v_and_b32_e32 {up}, {hi}, {u[2 * h + j]}")
            if h:
                a.i(f"v_pk_add_f32 {y.sub(0, 2)}, {y.sub(0, 2)}, {R.VS.sub(0, 2)}")
                a.i(f"v_pk_add_f32 {y.sub(2, 2)}, {y.sub(2, 2)}, {R.VS.sub(2, 2)}")
        for j in range(4):
            a.i(f"v_max_num_f32_e32 {y[j]}, 0, {y[j]}")
        for j in range(4):
            a.i(f"v_mul_f32_e32 {y[j]}, {y[j]}, {y[j]}")
        a.c("MXFP8: a scale for 32 outputs = 8 lanes: ceil_pow2(amax / 448)")
        a.i(f"v_max3_num_f32 {m}, {y[0]}, {y[1]}, {y[2]}")
        a.i(f"v_max_num_f32_e32 {m}, {m}, {y[3]}")
        for k in (1, 2, 4):
            a.i(f"v_max_num_f32_dpp {m}, {m}, {m} row_xmask:{k}")
        a.i(f"v_mul_f32_e32 {ex}, 0x3b124925, {m}")
        a.i(f"v_add_nc_u32_e32 {ex}, 0x7fffff, {ex}")
        a.i(f"v_lshrrev_b32_e32 {ex}, 23, {ex}")
        a.i(f"v_max_u32_e32 {ex}, 1, {ex}")
        a.i(f"v_min_u32_e32 {ex}, 0xfe, {ex}")
        a.i(f"v_sub_nc_u32_e32 {m}, 0xfe, {ex}")
        a.i(f"v_lshlrev_b32_e32 {m}, 23, {m}")
        for j in range(4):
            a.i(f"v_mul_f32_e32 {y[j]}, {y[j]}, {m}")
        for j in range(4, 8):
            a.i(f"v_mov_b32_e32 {y[j]}, 0")
        a.i(f"v_cvt_scalef32_pk8_fp8_f32 {u.sub(0, 2)}, {y}, 1.0")
        a.c("codes: 128 B, one dword a lane; the 4 scale bytes in one dword")
        a.smov(hi, 0)
        for j in range(4):
            a.i(f"v_readlane_b32 {t}, {ex}, {8 * j}")
            a.i(f"s_lshl_b32 {t}, {t}, {8 * j}")
            a.i(f"s_or_b32 {hi}, {hi}, {t}")
        a.i(f"s_lshr_b32 {R.T[8]}, {d}, 2")
        a.i(f"s_and_b32 {d}, {d}, 3")
        o = BOX["INTER"].addr(a, p, row=row, pick=pick, kp=R.T[8])
        a.i(f"s_lshl_b32 {t}, {d}, 7")
        a.add64(inter, p, t)
        a.i(f"v_lshlrev_b32_e32 {va}, 2, {R.VLANE}")
        a.store(va, u[0], inter, o, "DEV")
        a.i(f"s_lshl_b32 {t}, {d}, 2")
        a.add64(inter, p, t)
        a.i(f"v_mov_b32_e32 {m}, {hi}")
        a.exec_(3)  # no flag: the reader tests every dword. Two lanes write the same
        a.store(R.VZERO, m, inter, o + 640, "DEV")
        a.exec_(-1)
        a.br("", again)
        a.label(end)
        rf.free(row, pick, d, p, inter, u, va, y, m, ex)

    # ---- resets of all expert boxes: UPP and INTER of P11, SSQ of P12
    def resets(self, a, sy, rf, point, rows, par):
        """PX, E1. Wave split: UPP the piece the wave writes; INTER rows w, w + 8; SSQ pick w"""
        m = rf.s(8, name="rows with a local expert, a mask a pick")
        va, e = rf.v(), rf.v(8, 2)
        p, t, u, bit = S(R.T[0], 2), R.T[2], R.T[3], R.T[4]
        a.i(f"v_and_b32_e32 {va}, 15, {R.VLANE}")
        a.i(f"s_bfm_b32 {bit}, {rows}, 0")
        a.i(f"s_lshl_b32 {t}, {bit}, 16")
        a.i(f"s_or_b32 {bit}, {bit}, {t}")
        if point == "PX":  # T8E in LDS: a byte a pick, NONE = not here
            a.i(f"v_lshlrev_b32_e32 {va}, 3, {va}")
            a.ds_load(e.sub(0, 2), va, L.T8E, "t8e")
            a.dneed("t8e")
            a.exec_(bit)  # T8E of rows >= M is not written
            for q in range(8):
                a.i(f"v_bfe_u32 {e[2]}, {e[q >> 2]}, {8 * (q & 3)}, 8")
                a.i(f"v_cmp_ne_u32_e32 vcc_lo, {NONE}, {e[2]}")
                a.i(f"s_mov_b32 {m[q]}, vcc_lo")
            a.exec_(-1)
        else:  # E1: the ids of the layer before, from memory
            a.i(f"v_lshlrev_b32_e32 {va}, 6, {va}")
            a.i(f"s_cmp_eq_u32 {bit}, 0")
            skip, have = a.newlabel("e1a"), a.newlabel("e1b")
            a.br("scc1", skip)
            o = BOX["T8"].addr(a, p, par=par, copy=R.K)
            a.exec_(bit)
            for j in range(2):
                a.load(e.sub(4 * j, 4), va, p, o + 32 + 16 * j, "t8", "DEV")
            a.need("t8")  # only the rows of the layer before have ids: compare in their lanes
            for q in range(8):
                a.i(f"v_lshrrev_b32_e32 {e[q]}, 6, {e[q]}")
                a.i(f"v_cmp_eq_u32_e32 vcc_lo, {R.RANK}, {e[q]}")
                a.i(f"s_mov_b32 {m[q]}, vcc_lo")
            a.exec_(-1)
            a.br("", have)
            a.label(skip)
            for q in range(8):
                a.smov(m[q], 0)
            a.label(have)
        for r in R.VS:
            a.i(f"v_mov_b32_e32 {r}, -1")

        a.c("UPP: 64 B of every route; lane = row, half of the 64 B")
        a.i(f"v_and_b32_e32 {va}, 15, {R.VLANE}")
        a.i(f"v_lshlrev_b32_e32 {va}, {BOX['UPP'].stride['row'].bit_length() - 1}, {va}")
        a.i(f"v_lshrrev_b32_e32 {e[0]}, 4, {R.VLANE}")
        a.i(f"v_lshl_add_u32 {va}, {e[0]}, 5, {va}")
        a.i(f"s_lshr_b32 {t}, {R.W}, 2")
        a.i(f"s_lshl1_add_u32 {t}, {R.N}, {t}")
        o = BOX["UPP"].addr(a, p, d=t, h=R.H)
        a.i(f"s_and_b32 {t}, {R.W}, 3")
        a.i(f"s_lshl_b32 {t}, {t}, 6")
        a.add64(p, p, t)
        for q in range(8):
            a.exec_(m[q])
            for j in range(2):
                a.store(va, R.VS, p, o + q * BOX["UPP"].stride["pick"] + 16 * j, "DEV")
        a.exec_(-1)

        a.c("SSQ: all copies of pick w, the dword of this CU")
        a.i(f"v_and_b32_e32 {va}, 15, {R.VLANE}")
        a.i(f"v_mul_u32_u24_e32 {va}, 0x{BOX['SSQ'].stride['row']:x}, {va}")
        o = BOX["SSQ"].addr(a, p, pick=R.W)
        a.i(f"s_lshl_b32 {t}, {R.C}, 2")
        a.add64(p, p, t)
        self.pick_mask(a, t, m, R.W)
        a.exec_(t)
        for c in range(8):
            a.store(va, R.VS[0], p, o + c * BOX["SSQ"].stride["copy"], "DEV")
        a.exec_(-1)

        a.c("INTER: rows w, w + 8 of pick c >> 5")
        a.i(f"s_lshr_b32 {u}, {R.C}, 5")
        self.pick_mask(a, t, m, u)
        a.i(f"s_lshr_b32 {R.T[5]}, {R.C}, 2")
        a.i(f"s_and_b32 {R.T[5]}, {R.T[5]}, 7")
        a.i(f"s_and_b32 {R.T[6]}, {R.C}, 3")
        o = BOX["INTER"].addr(a, p, row=R.W, pick=u, kp=R.T[5])
        a.i(f"v_mov_b32_e32 {va}, {R.T[6]}")
        a.i(f"v_lshlrev_b32_e32 {e[0]}, 7, {va}")
        a.i(f"v_lshl_add_u32 {e[0]}, {R.VLANE}, 2, {e[0]}")  # codes: 128 (d & 3) + 4 lane
        a.i(f"v_lshlrev_b32_e32 {va}, 2, {va}")  # scales: 4 (d & 3)
        for j in range(2):
            no = a.newlabel("ri")
            a.sadd(u, R.W, 8 * j)
            a.i(f"s_bitcmp1_b32 {t}, {u}")
            a.br("scc0", no)
            at = o + 8 * j * BOX["INTER"].stride["row"]
            a.store(e[0], R.VS[0], p, at, "DEV")
            a.exec_(3)
            a.store(va, R.VS[0], p, at + 640, "DEV")
            a.exec_(-1)
            a.label(no)
        a.vsrc()
        rf.free(m, va, e)

    @staticmethod
    def pick_mask(a, d, m, q):
        """d = m[q], q an SGPR"""
        a.smov(d, m[0])
        for j in range(1, 8):
            a.i(f"s_cmp_eq_u32 {q}, {j}")
            a.i(f"s_cselect_b32 {d}, {m[j]}, {d}")


assert LTAB["exp_up_s"] == LTAB["exp_up_w"] + 8
CELLS = [W1]
PHASES = {11: Up()}
