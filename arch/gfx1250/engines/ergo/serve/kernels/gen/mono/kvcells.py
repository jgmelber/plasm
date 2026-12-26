# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""kvcells.py: belt cells KV: the cached keys and values of the unit of this CU (DESIGN.md 6.1, 8).

Block b = 32 keys = pages 2 b, 2 b + 1 of the unit. A page is [16 tokens][2 KV heads][row], a row 256 B (BF16, sliding) or 128 B (FP8, global).
A cell keeps the 32 rows of a page in that order, 16 B of padding behind every row:

  sliding   a cell = 1 page, 32 x 272 B;            line i = blocks 2 i, 2 i + 1;       loader k: block 2 i + (k >> 2), K page 0, K page 1, V page 0, V page 1
  global    a cell = 2 pages, 2 x 32 x 144 B;       line i = blocks 4 i .. 4 i + 3;     loader k: block 4 i + (k >> 1), K, V

Readers: the 4 C waves with w & 1 = b & 1. A page the table does not have is loaded from page 0 and masked by P3; so is the page behind
the last one of the unit."""

from . import regs as R
from .asm import S
from .boxes import KARG, LTAB

ROW = (272, 144)  # LDS stride of a KV row, by is_glob
PAGE2 = 32 * 144  # global: second page of a cell
READERS = 4
REC = dict(  # noqa: C408
    head=0, page0=1, pages=2, pos=3
)  # dwords of a unit record; head = slot | rows << 8 | first << 16 | last << 24


def unit_record(a, rec, units, glob, t):
    """s_load of the unit record of this CU; units: pointer (pair), glob: 0 / 1; clobbers t (pair). Result after wait0('km')"""
    a.i(f"s_lshl_b32 {t[0]}, {glob}, 12")
    a.i(f"s_lshl4_add_u32 {t[0]}, {R.C}, {t[0]}")
    a.add64(t, units, t[0])
    a.s_load(rec, t, 0)


def table_row(a, row, tabs, rec, mpr, glob, t):
    """row (pair) = address of the page id of the unit's first page. tabs: 4 SGPRs bt_full, bt_swa. Clobbers t, SCC"""
    a.i(f"s_cmp_lg_u32 {glob}, 0")
    a.i(f"s_cselect_b64 {row}, {tabs.sub(0, 2)}, {tabs.sub(2, 2)}")
    a.i(f"s_and_b32 {t}, {rec[0]}, 0xff")
    a.i(f"s_mul_i32 {t}, {t}, {mpr}")
    a.sadd(t, t, rec[REC["page0"]])
    a.i(f"s_lshl_b32 {t}, {t}, 2")
    a.add64(row, row, t)


class KV:
    name, lines = "KV", R.LKV

    def entry(self, a, rf):
        """all 16 waves at kernel entry: LKV = number of belt lines, 0 for a CU without a unit"""
        u, rec, g, t = rf.s(2), rf.s(4), rf.s(), S(R.T[2], 2)
        a.s_load(u, R.KARG, KARG["units"])
        a.s_load(g, R.LTE, LTAB["is_glob"])
        a.wait0("km")
        unit_record(a, rec, u, g, t)
        a.wait0("km")
        nb, n4 = R.T[2], R.T[3]
        a.sadd(nb, rec[REC["pages"]], 1)
        a.i(f"s_lshr_b32 {nb}, {nb}, 1")
        a.sadd(n4, nb, 3)
        a.i(f"s_lshr_b32 {n4}, {n4}, 2")
        a.sadd(nb, nb, 1)
        a.i(f"s_lshr_b32 {nb}, {nb}, 1")
        a.i(f"s_cmp_lg_u32 {g}, 0")
        a.i(f"s_cselect_b32 {R.LKV}, {n4}, {nb}")

    def load(self, b):
        a, rf, sy = b.a, b.rf, b.sync  # noqa: F841
        done = a.newlabel("kv")
        a.i(f"s_cmp_eq_u32 {R.LKV}, 0")
        a.br("scc1", done)
        rec, tabs, kv = rf.s(4, name="unit"), rf.s(4, name="tables"), rf.s(4, name="K, V")
        row, i, nb, base = rf.s(2, name="table row"), rf.s(name="line"), rf.s(name="blocks"), rf.s(2, name="plane")
        u = S(R.T[6], 2)
        t = S(R.T[0], 2)
        g, mpr = R.T[2], R.T[3]
        a.s_load(u, R.KARG, KARG["units"])
        a.s_load(tabs, R.KARG, KARG["bt_full"])
        a.s_load(mpr, R.KARG, KARG["max_pages_req"])
        a.s_load(g, R.LTE, LTAB["is_glob"])
        a.s_load(kv, R.LTE, LTAB["K"])
        a.wait0("km")
        unit_record(a, rec, u, g, t)
        a.wait0("km")
        table_row(a, row, tabs, rec, mpr, g, t[0])
        a.sadd(nb, rec[REC["pages"]], 1)
        a.i(f"s_lshr_b32 {nb}, {nb}, 1")
        a.smov(i, 0)
        a.i(f"s_sub_co_u32 {t[0]}, 1, {g}")  # K or V: bit 0 of k (global) or bit 1
        a.i(f"s_lshr_b32 {t[0]}, {R.W}, {t[0]}")
        a.i(f"s_bitcmp1_b32 {t[0]}, 0")
        a.i(f"s_cselect_b64 {base}, {kv.sub(2, 2)}, {kv.sub(0, 2)}")
        rf.free(rec, tabs, kv)
        d1, pid, pa = rf.s(8, name="D1 of a page"), rf.s(2, name="page ids"), rf.s(2, name="table address")
        slide, end = a.newlabel("ks"), a.newlabel("ke")
        a.i(f"s_cmp_eq_u32 {g}, 0")
        a.br("scc1", slide)

        def loop(glob):
            per, sh = (4, 1) if glob else (2, 2)  # blocks a line; block in the line = k >> sh
            blk, off = R.T[4], rf.s(name="byte offset of the next page id")
            a.i(f"s_lshr_b32 {t[0]}, {R.W}, {sh}")  # first block of this loader
            a.i(f"s_lshl_b32 {off}, {t[0]}, 3")
            if not glob:
                a.i(f"s_and_b32 {t[1]}, {R.W}, 1")
                a.i(f"s_lshl2_add_u32 {off}, {t[1]}, {off}")
            b.shape(d1, 128 if glob else 256, 32, 128 if glob else 256, 0x07100000 if glob else 0x07500000)
            top, none, nxt = a.newlabel("kl"), a.newlabel("kn"), a.newlabel("kx")
            # the table entry of a block behind the unit is not read: such a loader has no cell
            fetch = a.newlabel("kf")

            def read_ids(skip, line):
                a.i(f"s_lshr_b32 {t[0]}, {R.W}, {sh}")
                a.i(f"s_lshl{per.bit_length() - 1}_add_u32 {blk}, {line}, {t[0]}")
                a.i(f"s_cmp_ge_u32 {blk}, {nb}")
                a.br("scc1", skip)
                a.i(f"s_lshl_b32 {t[0]}, {line}, {(per * 8).bit_length() - 1}")
                a.sadd(t[0], t[0], off)
                a.add64(pa, row, t[0])  # stays as it is until the load is back
                a.s_load(pid if glob else pid[0], pa, 0)
                a.label(skip)

            read_ids(fetch, i)
            a.label(top)
            a.i(f"s_lshr_b32 {t[0]}, {R.W}, {sh}")
            a.i(f"s_lshl{per.bit_length() - 1}_add_u32 {blk}, {i}, {t[0]}")
            a.i(f"s_cmp_ge_u32 {blk}, {nb}")
            a.br("scc1", none)
            a.wait0("km")

            cur = rf.s(2, name="page ids of this cell")
            for p in range(2 if glob else 1):  # no page: page 0
                a.i(f"s_cmp_eq_u32 {pid[p]}, -1")
                a.i(f"s_cselect_b32 {cur[p]}, 0, {pid[p]}")
            ahead, line1 = a.newlabel("ka"), R.T[5]
            a.sadd(line1, i, 1)
            read_ids(ahead, line1)

            def issue():
                for p in range(2 if glob else 1):
                    a.i(f"s_lshl_b32 {t[0]}, {cur[p]}, {12 if glob else 13}")
                    a.add64(t, base, t[0])
                    b.tdm(t, d1, p * PAGE2)

            last = 31 * ROW[glob] + (124 if glob else 252)
            b.step(self, i, issue, READERS, 2 if glob else 1, (last, PAGE2 + last) if glob else (last,))
            rf.free(cur)
            a.br("", nxt)
            a.label(none)
            b.no_cell(self, i)
            a.label(nxt)
            a.sadd(i, i, 1)
            a.i(f"s_cmp_lt_u32 {i}, {R.LKV}")
            a.br("scc1", top)
            rf.free(off)

        loop(1)
        a.br("", end)
        a.label(slide)
        loop(0)
        a.label(end)
        a.wait0("km")
        rf.free(row, i, nb, base, d1, pid, pa)
        a.label(done)
