# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""attn.py: P3 attention (DESIGN.md 8, V0.md), sliding and global layers, any context.

CU u works on unit u of the plan: one request (up to 8 rows), a range of pages, both KV heads, all 16 query heads. Wave w: KV head
v = w >> 2, query heads 8 v + 4 a .. +3 (a = (w >> 1) & 1) x 8 rows = 2 tiles of 16 rows, blocks of 32 keys with b & 1 = w & 1 = half;
the last unit of a request also attends to the new rows (KVN): half 1 does that.

One loop over items (sliding block, global block, new rows). An item: S = q K^T (BF16 WMMA; FP8 keys are converted, exactly, after the
LDS load), S' = S scale log2(e) - m, mask, P = 2^S', l += sum P, O += bf16(P scale) V. m is a reference a row, not the running maximum: it moves
only when an S' is over 64 (or no key was seen yet), so most blocks do not rescale O. ML gets {m ln 2, l}: any m is right for P4.

A row = lane & 7, query head of a tile = (lane >> 3) & 1, half h = lane >> 4. WMMA operands: dims 32 g + 16 h + 2 r, +1 in register r of
group g (q and K alike); keys 16 g + 8 h + 2 r, +1 (P and V alike). Register tile 0 of wave w is global tile w (heads 2 w, 2 w + 1), register
tile 1 is tile w ^ 1: at the end the waves w and w ^ 1 swap their tiles 1 through LDS and add them to their tiles 0."""

from . import kvcells as KVC
from . import lds as L
from . import regs as R
from .asm import S
from .boxes import BOX, KARG, LTAB
from .kvcells import KV
from .phase import Phase
from .sync import Op

QROW = 272  # ATQ: [16 tiles of 2 heads.. = 128 rows][256 B + 16]
NEWROW = 1040  # new keys and values: [8 rows][K0 K1 V0 V1][256 B] + 16
NEW = 0x42800  # .. behind ATO: free in P3 at T = 1 (XE ends at 0x42100)
XML = L.ATKV.at  # {m, l} of the swap, 256 B a wave
XO = L.ATO.at  # O of the swap, 8 KiB a wave
assert NEW >= L.ATO.at + L.ATO.size and NEW + 8 * NEWROW <= L.SIZE
SLIDE, GLOB, NEWK = 0, 1, 2
LOG2E, LN2, NINF, LOW = 0x3FB8AA3B, 0x3F317218, 0xFF800000, 0xF149F2CA  # LOW = -1e30: m of a row without a key
HI = 0x42800000  # 64.0: S' above it moves m
WIN = 512


def bcast(a, op, d, a_, b_, i, fma=None, neg=False):
    """packed F32: d = a_ + b, a_ * b or a_ * fma + b, b = register i of the pair b_ in both halves; neg: -b"""
    n = 3 if fma is not None else 2
    last = lambda v: ",".join(["0"] * (n - 1) + [str(v)])
    text = f"{op} {d}, {a_}{f', {fma}' if fma is not None else ''}, {b_} op_sel:[{last(i)}] op_sel_hi:[{','.join(['1'] * (n - 1) + [str(i)])}]"
    a.i(text + (f" neg_lo:[{last(1)}] neg_hi:[{last(1)}]" if neg else ""))


class Attn(Phase):
    num, name = 3, "attention"
    needs, gives = ("QH", "KVN"), ("OP", "ML")
    cells = ("KV",)
    lds = ("ATQ", "ATKV", "ATO")

    # ---------------------------------------------------------------- set-up
    def under_p1(self, a, sy, rf, step):
        """kernarg and descriptor -> unit record -> page ids: P1 calls the three steps under its waits; without P1 in the build run() does"""
        t = R.T
        if step == 0:
            self.g, self.un = rf.s(name="is_glob"), rf.s(2, name="units")
            a.s_load(self.un, R.KARG, KARG["units"])
            a.s_load(self.g, R.LTE, LTAB["is_glob"])
            return
        a.wait0("km")
        if step == 1:
            self.rec = rf.s(4, name="unit")
            KVC.unit_record(a, self.rec, self.un, self.g, S(t[0], 2))
            rf.free(self.un)  # few SGPRs are left for the resets of point E1, which come next
            return
        tabs, mpr = S(t[4], 4), t[8]
        a.s_load(tabs, R.KARG, KARG["bt_full"])  # this line of the kernarg is in the scalar cache since step 0 of P2
        a.s_load(mpr, R.KARG, KARG["max_pages_req"])
        a.wait0("km")
        self.row, self.maxp, self.half = rf.s(2, name="table row"), rf.s(name="last page pair"), rf.s(name="half")
        KVC.table_row(a, self.row, tabs, self.rec, mpr, self.g, t[0])
        self.pages, self.pid, self.pa = (
            rf.s(4, name="page ids"),
            rf.s(2, name="page ids ahead"),
            rf.s(2, name="table address"),
        )
        a.sadd(self.maxp, self.rec[2], 1)
        a.i(f"s_lshr_b32 {self.maxp}, {self.maxp}, 1")
        a.sadd(self.maxp, self.maxp, -1)
        a.smul(self.maxp, self.maxp, 2)  # first page of the last block
        a.i(f"s_max_i32 {self.maxp}, {self.maxp}, 0")  # a CU without a unit reads an id of slot 0
        a.i(f"s_and_b32 {self.half}, {R.W}, 1")
        self.read_ids(a, self.pages.sub(0, 2), 0, S(t[4], 2), self.half)
        self.read_ids(a, self.pages.sub(2, 2), 4, S(t[6], 2), self.half)
        self.read_ids(a, self.pid, 8, self.pa, self.half)
        rf.hold("attn", self.g, self.rec, self.row, self.maxp, self.half, self.pages, self.pid, self.pa)

    def run(self, a, sy, rf):
        held = rf.claim("attn")
        if held is None:
            for step in range(3):
                self.under_p1(a, sy, rf, step)
            held = rf.claim("attn")
        g, rec, row, maxp, half, pages, pid, pa = held  # noqa: RUF059
        out = a.newlabel("p3_end")
        a.wait0("load")  # P2 leaves its norm weights open in waves without a task; they are long back
        a.wait0("km")
        a.i(f"s_cmp_eq_u32 {rec[2]}, 0")
        a.br("scc1", out)  # no unit: all 8 waves leave
        o, pool, s = rf.v(128, 2, "O"), rf.v(64, 2, "pool"), rf.v(32, 2, "S, P")
        ring, cur = rf.v(4, 1, "scales of the next 2 blocks"), rf.v(2, 1, "scales of this block")
        self.vs = vs = rf.v(2, 1, "their addresses")
        m, l = rf.v(2, 2, "m"), rf.v(4, 2, "l")
        tm = rf.v(2, 2, "temporaries")
        vq, ck, cv, va = (
            rf.v(2, 1, "q address"),
            rf.v(name="K lane offset"),
            rf.v(name="V lane offset"),
            rf.v(2, 1, "cell address"),
        )
        self.o, self.pool, self.s, self.ring, self.cur, self.m, self.l, self.tm = o, pool, s, ring, cur, m, l, tm
        self.vq, self.ck, self.cv, self.va = vq, ck, cv, va
        rows, nb, b, typ = (rf.s(name=x) for x in ("rows", "blocks", "block", "type"))
        miss, force, need, kp = (rf.s(name=x) for x in ("missing pages", "force", "mask", "first key"))
        ks = self.ks = rf.s(4, name="Ks, Vs")
        line, k, x16, e8 = rf.s(name="line"), rf.s(name="cell"), rf.s(2, name="half swap"), rf.s(name="1.0 of E8M0")
        self.rows, self.nb, self.b, self.typ, self.miss, self.force = rows, nb, b, typ, miss, force
        self.needm, self.kp, self.line, self.k, self.x16, self.e8 = need, kp, line, k, x16, e8

        a.s_load(ks, R.LTE, LTAB["Ks"])
        a.i(f"s_bfe_u32 {rows}, {rec[0]}, 0x80008")
        a.sadd(nb, rec[2], 1)
        a.i(f"s_lshr_b32 {nb}, {nb}, 1")
        a.smov(x16[0], 0x76543210)
        a.smov(x16[1], 0xFEDCBA98)
        a.smov(e8, 0x7F7F7F7F)
        a.c("scales: load those of the next block, touch those of the one after it (-> L2)")
        a.smov(miss, 0)
        noscale = a.newlabel("p3_ns")
        pp = pages.sub(0, 2), pages.sub(2, 2)
        for j, p in enumerate(pp):
            self.missing(a, p, 2 * j)
        a.i(f"s_cmp_eq_u32 {g}, 0")
        a.br("scc1", noscale)
        for j, p in enumerate(pp):
            self.scale_addr(a, p, j)
        a.wait0("km")
        for j in range(2):
            self.scales(a, j)
        a.label(noscale)
        a.wait0("km")
        self.lanes(a)
        for i in range(0, 128, 2):
            a.i(f"v_mov_b64_e32 {o.sub(i, 2)}, 0")
        for i in range(0, 4, 2):
            a.i(f"v_mov_b64_e32 {l.sub(i, 2)}, 0")
        a.i(f"v_mov_b64_e32 {m}, 0")
        a.vsrc()

        self.inputs(a, sy, rf)
        self.loop(a, sy, rf)
        self.finish(a, sy, rf)
        a.wait0("load")  # the touches of scales behind the last block
        rf.free(rows, nb, b, typ, miss, force, need, kp, ks, line, k, x16, e8)
        rf.free(o, pool, s, ring, cur, vs, m, l, tm, vq, ck, cv, va)
        a.label(out)
        rf.free(*held)
        a.wait0("ds")
        self.hooks(a, sy, rf)

    def read_ids(self, a, d, add, pa, base):
        """page ids of the block whose first page is 2 base + add, clamped to the unit; pa keeps the address"""
        t = R.T[8]
        a.i(f"s_lshl1_add_u32 {t}, {base}, {add}")
        a.i(f"s_min_u32 {t}, {t}, {self.maxp}")
        a.i(f"s_lshl_b32 {t}, {t}, 2")
        a.add64(pa, self.row, t)
        a.s_load(d, pa, 0)

    def missing(self, a, p, at):
        """bits at, at + 1 of miss: page without an id; the id becomes 0"""
        for i in range(2):
            t = R.T[8]
            a.i(f"s_cmp_eq_u32 {p[i]}, -1")
            a.i(f"s_cselect_b32 {t}, {1 << (at + i)}, 0")
            a.i(f"s_cselect_b32 {p[i]}, 0, {p[i]}")
            a.i(f"s_or_b32 {self.miss}, {self.miss}, {t}")

    def scale_addr(self, a, p, j):
        """vs[j]: lane 16 h + 8 g + r = key 16 g + 8 h + r of the block with the pages p: page 128 + v 64 + 4 key"""
        t, v0, v1 = R.T, self.vs[j], R.VS[3]
        a.i(f"s_lshl_b32 {t[9]}, {p[0]}, 7")
        a.i(f"s_lshl_b32 {t[10]}, {p[1]}, 7")
        a.i(f"v_mov_b32_e32 {v0}, {t[10]}")
        a.smov(t[11], 0xFF00FF00)
        a.i(f"v_cndmask_b32_e64 {v0}, {t[9]}, {v0}, {t[11]}")
        a.i(f"v_and_b32_e32 {v1}, 7, {R.VLANE}")
        a.i(f"v_lshl_add_u32 {v0}, {v1}, 2, {v0}")
        a.i(f"v_and_b32_e32 {v1}, 16, {R.VLANE}")
        a.i(f"v_lshl_add_u32 {v0}, {v1}, 1, {v0}")
        a.i(f"s_lshr_b32 {t[9]}, {R.W}, 2")
        a.i(f"s_lshl_b32 {t[9]}, {t[9]}, 6")
        a.i(f"v_add_nc_u32_e32 {v0}, {t[9]}, {v0}")

    def scales(self, a, j):
        """K and V scales at vs[j] -> ring[2 j], ring[2 j + 1], one register each"""
        a.load(self.ring[2 * j], self.vs[j], self.ks.sub(0, 2), 0, "scale")
        a.load(self.ring[2 * j + 1], self.vs[j], self.ks.sub(2, 2), 0, "scale")

    def lanes(self, a):
        """addresses that depend on the lane: q in ATQ, a K operand and a V operand in their cells"""
        t, x, h, u = R.T, R.VS[0], R.VS[1], R.VS[2]
        a.i(f"v_and_b32_e32 {x}, 15, {R.VLANE}")
        a.i(f"v_lshrrev_b32_e32 {h}, 4, {R.VLANE}")
        a.i(f"v_mad_u32_u24 {u}, {x}, {QROW:#x}, 0")
        a.i(f"v_lshl_add_u32 {u}, {h}, 5, {u}")
        for i in range(2):  # register tile 0 = tile w, 1 = tile w ^ 1
            a.i(f"s_xor_b32 {t[9]}, {R.W}, {i}")
            a.i(f"s_mul_i32 {t[9]}, {t[9]}, {16 * QROW}")
            a.sadd(t[9], t[9], L.ATQ.at)
            a.i(f"v_add_nc_u32_e32 {self.vq[i]}, {t[9]}, {u}")
        # V, global (tr8, 8 B a lane): key (l & 3) + 4 bit3 + 8 h, byte 8 bit2.  Sliding (tr16, 16 B): key (l & 7) + 8 h, byte 16 bit3
        slide, end = a.newlabel("p3_ls"), a.newlabel("p3_le")
        a.i(f"s_lshr_b32 {t[9]}, {R.W}, 2")
        a.i(f"s_cmp_eq_u32 {self.g}, 0")
        a.br("scc1", slide)
        for glob in (1, 0):
            row = KVC.ROW[glob]
            a.i(f"s_mul_i32 {t[9]}, {t[9]}, {row}")  # KV head
            a.i(f"v_mul_u32_u24_e32 {u}, {2 * row:#x}, {x}")
            a.i(f"v_lshl_add_u32 {u}, {h}, {4 if glob else 5}, {u}")
            a.i(f"v_add_nc_u32_e32 {self.ck}, {t[9]}, {u}")
            if glob:
                a.i(f"v_and_b32_e32 {x}, 3, {R.VLANE}")
                a.i(f"v_lshrrev_b32_e32 {u}, 1, {R.VLANE}")
                a.i(f"v_and_b32_e32 {u}, 12, {u}")
                a.i(f"v_or_b32_e32 {x}, {x}, {u}")  # (l & 3) + 4 bit3 + 8 bit4
            else:
                a.i(f"v_and_b32_e32 {x}, 7, {R.VLANE}")
                a.i(f"v_lshl_add_u32 {x}, {h}, 3, {x}")
            a.i(f"v_mul_u32_u24_e32 {x}, {2 * row:#x}, {x}")
            a.i(f"v_and_b32_e32 {u}, {4 if glob else 8}, {R.VLANE}")
            a.i(f"v_lshl_add_u32 {x}, {u}, 1, {x}")
            a.i(f"v_add_nc_u32_e32 {self.cv}, {t[9]}, {x}")
            if glob:
                a.br("", end)
                a.label(slide)
        a.label(end)

    def inputs(self, a, sy, rf):
        """QH (heads 2 w, 2 w + 1 of the request's rows) -> ATQ; last unit: KVN of row w -> NEW. Rows the request does not have repeat its last
        row, a wave without a new row loads its q again: every loaded dword exists, and the masks keep the copies out"""
        t, pool, rec = R.T, self.pool, self.rec
        pq, pn = S(t[0], 2), S(t[2], 2)
        first = t[4]
        a.i(f"s_bfe_u32 {first}, {rec[0]}, 0x80010")
        oq = BOX["QH"].addr(a, pq, copy=R.K, row=first, head=(R.W, 2, 0))
        a.add64(pq, pq, oq)
        a.sadd(t[5], first, R.W)
        on = BOX["KVN"].addr(a, pn, row=t[5])
        a.add64(pn, pn, on)
        n2 = S(t[6], 2)
        a.add64(n2, pn, 512)
        a.i(f"s_lshr_b32 {t[8]}, {rec[0]}, 24")  # last unit and w < rows?
        a.i(f"s_cmp_lt_u32 {R.W}, {self.rows}")
        a.i(f"s_cselect_b32 {t[8]}, {t[8]}, 0")
        a.i(f"s_cmp_lg_u32 {t[8]}, 0")
        for p in (pn, n2):
            a.i(f"s_cselect_b64 {p}, {p}, {pq}")
        ops, rowb = [], BOX["QH"].stride["row"]
        a.sadd(t[9], self.rows, -1)
        for r in range(8):
            a.i(f"s_min_u32 {t[8]}, {t[9]}, {r}")
            a.i(f"s_mul_i32 {t[8]}, {t[8]}, {rowb:#x}")
            a.i(f"v_add_nc_u32_e32 {pool[40 + r]}, {t[8]}, {R.VL16}")
            ops.append(Op(pool.sub(4 * r, 4), pool[40 + r], pq, 0))
        ops += [Op(pool.sub(32, 4), R.VL16, pn, 0), Op(pool.sub(36, 4), R.VL16, n2, 0)]
        sy.poll(ops, self.site(0))
        a.i(f"s_mul_i32 {t[8]}, {R.W}, {16 * QROW}")
        a.sadd(t[8], t[8], L.ATQ.at)
        a.i(f"v_lshrrev_b32_e32 {pool[40]}, 4, {R.VLANE}")
        a.i(f"v_mul_u32_u24_e32 {pool[40]}, {8 * QROW:#x}, {pool[40]}")
        a.i(f"v_and_b32_e32 {pool[41]}, 15, {R.VLANE}")
        a.i(f"v_lshl_add_u32 {pool[40]}, {pool[41]}, 4, {pool[40]}")
        a.i(f"v_add_nc_u32_e32 {pool[40]}, {t[8]}, {pool[40]}")
        for r in range(8):
            a.ds_store(pool[40], pool.sub(4 * r, 4), QROW * r)
        a.i(f"s_mul_i32 {t[8]}, {R.W}, {NEWROW}")
        a.i(f"s_add_co_u32 {t[8]}, {t[8]}, {NEW:#x}")
        a.i(f"v_add_nc_u32_e32 {pool[42]}, {t[8]}, {R.VL16}")
        for i in range(2):
            a.ds_store(pool[42], pool.sub(32 + 4 * i, 4), 512 * i)
        sy.arrive("ATQCNT")
        sy.await_all("ATQCNT", self.site(1))

    # ---------------------------------------------------------------- the loop
    def loop(self, a, sy, rf):
        t, g = R.T, self.g
        top, new, done, soft = (a.newlabel(x) for x in ("p3_top", "p3_new", "p3_done", "p3_soft"))
        barrier = self.cfg.flag == "barrier"
        b, typ, need = self.b, self.typ, self.needm
        a.smov(b, self.half)
        a.smov(self.force, 1)
        a.smov(typ, g)
        if barrier:
            a.smov(self.line, 0)
        a.label(top, loads={"scale": 0})
        if barrier:
            # every C wave meets the loaders once a line, in lines without a block for it, too
            nobar = a.newlabel("p3_nb")
            a.i(f"s_lshr_b32 {t[0]}, {b}, 1")
            a.i(f"s_lshr_b32 {t[1]}, {b}, 2")
            a.i(f"s_cmp_lg_u32 {g}, 0")
            a.i(f"s_cselect_b32 {t[0]}, {t[1]}, {t[0]}")  # line of block b
            a.i(f"s_cmp_ge_u32 {t[0]}, {self.line}")
            a.br("scc0", nobar)  # its second block of this line
            a.i(f"s_cmp_ge_u32 {t[0]}, {R.LKV}")
            a.br("scc1", nobar)
            a.wait0("ds")
            sy.barrier()
            a.sadd(self.line, t[0], 1)
            a.label(nobar)
        a.i(f"s_cmp_ge_u32 {b}, {self.nb}")
        a.br("scc1", new)
        a.wait0("km")
        a.c("scales: take those of this block, load those of the next one, touch the one after it")
        self.missing(a, self.pid, 4)
        nos = a.newlabel("p3_a")
        a.i(f"s_cmp_eq_u32 {g}, 0")
        a.br("scc1", nos)
        a.i("s_wait_loadcnt 2")  # the two youngest only touch the block after this one
        a._seen("load", 2)
        a.i(f"v_mul_f32_e32 {self.cur[0]}, 0x{LOG2E:x}, {self.ring[0]}")
        a.i(f"v_mov_b32_e32 {self.cur[1]}, {self.ring[1]}")
        a.i("s_wait_xcnt 0")  # the addresses of the last round, long translated
        a.i(f"v_mov_b32_e32 {self.vs[0]}, {self.vs[1]}")
        self.scale_addr(a, self.pid, 1)
        self.scales(a, 0)
        self.scales(a, 1)
        a.vsrc()
        a.label(nos)
        a.c("mask needed: sliding, a missing page, or keys at and behind the cached length")
        a.i(f"s_lshl1_add_u32 {self.kp}, {b}, {self.rec[1]}")
        a.i(f"s_lshl_b32 {self.kp}, {self.kp}, 4")
        a.sadd(t[8], self.kp, 32)
        a.i(f"s_cmp_gt_u32 {t[8]}, {self.rec[3]}")
        a.i(f"s_cselect_b32 {need}, 1, 0")
        a.i(f"s_and_b32 {t[8]}, {self.miss}, 3")
        a.i(f"s_or_b32 {need}, {need}, {t[8]}")
        a.i(f"s_xor_b32 {t[8]}, {g}, 1")
        a.i(f"s_or_b32 {need}, {need}, {t[8]}")
        slide = a.newlabel("p3_ks")
        a.i(f"s_cmp_eq_u32 {g}, 0")
        a.br("scc1", slide)
        cg = self.scores(a, sy, GLOB)
        a.br("", soft)
        a.label(slide)
        cs = self.scores(a, sy, SLIDE)
        a.br("", soft)

        a.label(new)
        a.c("no block left: half 1 of the last unit does the new rows, once")
        a.i(f"s_cmp_eq_u32 {typ}, {NEWK}")
        a.br("scc1", done)
        a.i(f"s_lshr_b32 {t[8]}, {self.rec[0]}, 24")
        a.i(f"s_and_b32 {t[8]}, {t[8]}, {self.half}")
        a.br("scc0", done)
        a.smov(typ, NEWK)
        a.smov(need, 1)
        a.smov(self.miss, 0)
        a.smov(self.kp, self.rec[3])
        self.scores(a, sy, NEWK)

        a.label(soft)
        self.softmax(a)
        nxt, vs, vn = a.newlabel("p3_nx"), a.newlabel("p3_vs"), a.newlabel("p3_vn")
        a.i(f"s_cmp_eq_u32 {typ}, {SLIDE}")
        a.br("scc1", vs)
        a.i(f"s_cmp_eq_u32 {typ}, {NEWK}")
        a.br("scc1", vn)
        self.values(a, sy, GLOB, cg)
        a.br("", nxt)
        a.label(vs)
        self.values(a, sy, SLIDE, cs)
        a.br("", nxt)
        a.label(vn)
        self.values(a, sy, NEWK, ())
        a.label(nxt)
        a.sadd(b, b, 2)
        a.i(f"s_lshr_b32 {self.miss}, {self.miss}, 2")
        a.br("", top)
        a.label(done)

    def takes(self, a, sy, typ, what):
        """the cells of keys (what = 0) or values (1) of block b"""
        t = R.T[8]
        if typ == GLOB:
            a.i(f"s_lshr_b32 {self.line if self.cfg.flag != 'barrier' else R.T[9]}, {self.b}, 2")
            a.i(f"s_and_b32 {t}, {self.b}, 3")
            a.i(f"s_lshl1_add_u32 {self.k}, {t}, {what}")
        else:
            a.i(f"s_lshr_b32 {self.line if self.cfg.flag != 'barrier' else R.T[9]}, {self.b}, 1")
            a.i(f"s_and_b32 {t}, {self.b}, 1")
            a.i(f"s_lshl2_add_u32 {self.k}, {t}, {2 * what}")
        ln = self.line if self.cfg.flag != "barrier" else R.T[9]
        out = []
        for p in range(1 if typ == GLOB else 2):
            if p:
                a.sadd(self.k, self.k, 1)
            out.append(sy.take("KV", ln, k=self.k, first=False, site=self.site(2 + what)))
        return out

    def scores(self, a, sy, typ):
        """S (register 8 g + r: key 16 g + 8 h + r) of both tiles; then the loads of V. -> cells of V"""
        pool, va, vq = self.pool, self.va, self.vq
        npage = 1 if typ == NEWK else 2
        if typ == NEWK:
            t = R.T[8]
            a.i(f"s_lshr_b32 {t}, {R.W}, 2")
            a.i(f"s_lshl_b32 {t}, {t}, 8")
            a.i(f"s_add_co_u32 {t}, {t}, {NEW:#x}")
            a.i(f"v_and_b32_e32 {va[1]}, 7, {R.VLANE}")
            a.i(f"v_mul_u32_u24_e32 {va[1]}, {NEWROW:#x}, {va[1]}")
            a.i(f"v_add_nc_u32_e32 {va[1]}, {t}, {va[1]}")
            a.i(f"v_and_b32_e32 {va[0]}, 16, {R.VLANE}")
            a.i(f"v_lshl_add_u32 {va[0]}, {va[0]}, 1, {va[1]}")
            cells = []
        else:
            cells = self.takes(a, sy, typ, 0)
            for i, c in enumerate(cells):
                a.i(f"v_add_nc_u32_e32 {va[i]}, {c.base}, {self.ck}")
        a.c(f"S = q K^T, {('sliding block', 'global block', 'new rows')[typ]}")
        wide = 16 if typ != GLOB else 8  # registers of K a group and slot
        q = lambda sl: pool.sub((32 if typ != GLOB else 16) * sl, 16)
        kr = lambda sl: pool.sub(32 * sl + 16, 8 * npage) if typ != GLOB else pool.sub(32 + wide * sl, 8)

        def issue(g):
            sl = g & 1
            for i in range(2):
                for tl in range(2):
                    a.ds_load(q(sl).sub(8 * tl + 4 * i, 4), vq[tl], 64 * g + 16 * i, ("k", g))
            for p in range(npage):
                if typ == GLOB:
                    a.ds_load(kr(sl).sub(4 * p, 4), va[0], KVC.PAGE2 * p + 32 * g, ("k", g))
                else:
                    for i in range(2):
                        a.ds_load(kr(sl).sub(8 * p + 4 * i, 4), va[p if typ == SLIDE else 0], 64 * g + 16 * i, ("k", g))

        issue(0)
        issue(1)
        for g in range(4):
            a.dneed(("k", g))
            for p in range(npage):
                if typ == GLOB:
                    op = pool.sub(48 + 8 * p, 8)
                    for i in range(2):
                        a.i(
                            f"v_cvt_scale_pk8_bf16_fp8 {op.sub(4 * i, 4)}, {kr(g & 1).sub(4 * p + 2 * i, 2)}, {self.e8}"
                        )
                else:
                    op = kr(g & 1).sub(8 * p, 8)
                for tl in range(2):
                    a.wmma(self.s.sub(16 * tl + 8 * p, 8), op, q(g & 1).sub(8 * tl, 8), first=g == 0)
            if g + 2 < 4:
                issue(g + 2)
        for c in cells:
            sy.release(c)
        if typ == NEWK:
            a.i(f"v_and_b32_e32 {va[0]}, 8, {R.VLANE}")
            a.i(f"v_lshl_add_u32 {va[0]}, {va[0]}, 1, {va[1]}")
            for d in range(8):
                a.ds_load(pool.sub(4 * d, 4), va[0], 512 + 32 * d, "v", tr=16)
            self.logits(a, typ)
            return ()
        cells = self.takes(a, sy, typ, 1)
        self.read_ids(
            a, self.pid, 12, self.pa, self.b
        )  # block b + 6: three rounds ahead; here, so that no wait loop sees it open
        for i, c in enumerate(cells):
            a.i(f"v_add_nc_u32_e32 {va[i]}, {c.base}, {self.cv}")
        for d in range(8):
            for p in range(2):
                if typ == GLOB:
                    a.ds_load(pool.sub(4 * d + 2 * p, 2), va[0], KVC.PAGE2 * p + 16 * d, "v", tr=8)
                else:
                    a.ds_load(pool.sub(8 * d + 4 * p, 4), va[p], 32 * d, "v", tr=16)
        self.logits(a, typ)
        return cells

    def values(self, a, sy, typ, cells):
        """O += P V"""
        pool, o = self.pool, self.o
        a.dneed("v")
        for c in cells:
            sy.release(c)
        s = self.s
        if typ == GLOB:
            self.expand(a, self.cur[1])
            for i in range(0, 32, 2):
                a.i(f"v_pk_mul_f32 {s.sub(i, 2)}, {s.sub(i, 2)}, {pool.sub(32 + (i & 15), 2)}")
        for i in range(8):  # BF16 pairs in the first 8 registers of each tile
            for r in (s.sub(0, 16), s.sub(16, 16)):
                a.i(f"v_cvt_pk_bf16_f32 {r[i]}, {r[2 * i]}, {r[2 * i + 1]}")
        a.c(f"O += P V, {('sliding block', 'global block', 'new rows')[typ]}")
        if typ == NEWK:  # keys 16 .. 31 have P = 0; their V must be finite
            for i in range(0, 4, 2):
                a.i(f"v_mov_b64_e32 {pool.sub(32 + i, 2)}, 0")
        for d in range(8):
            if typ == GLOB:
                op = pool.sub(48 + 8 * (d & 1), 8)
                for p in range(2):
                    a.i(f"v_cvt_scale_pk8_bf16_fp8 {op.sub(4 * p, 4)}, {pool.sub(4 * d + 2 * p, 2)}, {self.e8}")
            else:
                op = pool.sub((8 if typ == SLIDE else 4) * d, 8)
            for tl in range(2):
                a.wmma(o.sub(64 * tl + 8 * d, 8), op, self.s.sub(16 * tl, 8))

    # ---------------------------------------------------------------- softmax
    def logits(self, a, typ):
        """S' = S scale log2(e) - m. Global: E = the 16 scales of a lane, in registers of the pool that hold no V"""
        s, m, tm = self.s, self.m, self.tm
        if typ == GLOB:
            self.expand(a, self.cur[0])
        else:
            a.i(f"v_mov_b32_e32 {tm[0]}, 0x{LOG2E:x}")
            a.i(f"v_mov_b32_e32 {tm[1]}, 0x{LOG2E:x}")
        for tl in range(2):
            for i in range(0, 16, 2):
                d = s.sub(16 * tl + i, 2)
                bcast(a, "v_pk_fma_f32", d, d, m, tl, fma=self.pool.sub(32 + i, 2) if typ == GLOB else tm, neg=True)

    def expand(self, a, src):
        for i in range(16):
            a.i(f"v_mov_b32_dpp {self.pool[32 + i]}, {src} row_share:{i} row_mask:0xf bank_mask:0xf")

    def softmax(self, a):
        """S' -> P (F32), l += sum P; moves m where it must"""
        s, m, l, tm, x, t, typ = self.s, self.m, self.l, self.tm, R.VS, R.T, self.typ
        nomask, keep = a.newlabel("p3_sm"), a.newlabel("p3_sk")

        a.i(f"s_cmp_eq_u32 {self.needm}, 0")
        a.br("scc1", nomask)
        a.c("mask: lo < c <= hi, c = key - first key - 8 h; blocks: hi = cached keys, new rows: hi = the row itself")
        hi, lo, h8 = tm[0], tm[1], x[0]
        a.i(f"v_lshrrev_b32_e32 {h8}, 1, {R.VLANE}")
        a.i(f"v_and_b32_e32 {h8}, 8, {h8}")
        a.i(f"v_and_b32_e32 {x[1]}, 7, {R.VLANE}")
        a.i(f"v_sub_nc_u32_e32 {x[1]}, {x[1]}, {h8}")  # row - 8 h
        a.i(f"s_sub_co_i32 {t[0]}, {self.rec[3]}, {self.kp}")  # pos - first key
        a.sadd(t[1], t[0], -1)
        a.i(f"v_sub_nc_u32_e32 {hi}, {t[1]}, {h8}")
        a.i(f"s_cmp_eq_u32 {typ}, {NEWK}")
        a.i(f"s_cselect_b32 {t[2]}, -1, 0")
        a.i(f"v_cndmask_b32_e64 {hi}, {hi}, {x[1]}, {t[2]}")
        a.i(f"s_cmp_lg_u32 {self.g}, 0")
        a.i(f"s_cselect_b32 {t[1]}, 0x40000000, {WIN}")
        a.i(f"s_sub_co_i32 {t[1]}, {t[0]}, {t[1]}")
        a.i(f"v_add_nc_u32_e32 {lo}, {t[1]}, {x[1]}")
        for p in range(2):
            a.i(f"s_bitcmp1_b32 {self.miss}, {p}")
            a.i(f"s_cselect_b32 {t[4 + p]}, 0, -1")
        for i in range(16):
            c = 16 * (i >> 3) + (i & 7)
            a.i(f"v_cmp_le_i32_e32 vcc_lo, {c}, {hi}")
            a.i(f"v_cmp_gt_i32_e64 {t[3]}, {c}, {lo}")
            a.i(f"s_and_b32 vcc_lo, vcc_lo, {t[3]}")
            a.i(f"s_and_b32 vcc_lo, vcc_lo, {t[4 + (i >> 3)]}")
            for tl in range(2):
                a.i(f"v_cndmask_b32_e32 {s[16 * tl + i]}, 0x{NINF:x}, {s[16 * tl + i]}, vcc_lo")
        a.label(nomask)

        a.c("is an S' over 64?")
        mx = tm
        for tl in range(2):
            r = [s[16 * tl + i] for i in range(16)]
            a.i(f"v_max3_num_f32 {mx[tl]}, {r[0]}, {r[1]}, {r[2]}")
            for i in range(3, 15, 2):
                a.i(f"v_max3_num_f32 {mx[tl]}, {mx[tl]}, {r[i]}, {r[i + 1]}")
            a.i(f"v_max_num_f32_e32 {mx[tl]}, {mx[tl]}, {r[15]}")
        a.i(f"v_max_num_f32_e32 {x[0]}, {mx[0]}, {mx[1]}")
        a.i(f"v_cmp_lt_f32_e32 vcc_lo, 0x{HI:x}, {x[0]}")
        a.i(f"s_or_b32 vcc_lo, vcc_lo, {self.force}")
        a.br("scc0", keep)
        a.c("move m to the maximum of this block (down only in rows that have seen no key)")
        for tl in range(2):
            lt = l.sub(2 * tl, 2)
            a.i(f"v_permlanex16_b32 {x[0]}, {mx[tl]}, {self.x16[0]}, {self.x16[1]}")
            a.i(f"v_max_num_f32_e32 {mx[tl]}, {mx[tl]}, {x[0]}")
            a.i(f"v_add_f32_e32 {x[0]}, {lt[0]}, {lt[1]}")
            a.i(f"v_permlanex16_b32 {x[1]}, {x[0]}, {self.x16[0]}, {self.x16[1]}")
            a.i(f"v_add_f32_e32 {x[0]}, {x[0]}, {x[1]}")
            a.i(f"v_cmp_lt_f32_e64 {t[tl]}, 0, {x[0]}")  # rows with a sum
            a.i(f"v_max_num_f32_e32 {x[1]}, 0, {mx[tl]}")
            a.i(f"v_cndmask_b32_e64 {mx[tl]}, {mx[tl]}, {x[1]}, {t[tl]}")
            a.i(f"v_cmp_eq_f32_e32 vcc_lo, 0x{NINF:x}, {mx[tl]}")
            a.i(f"v_cndmask_b32_e64 {mx[tl]}, {mx[tl]}, 0, vcc_lo")
            a.i(f"v_add_f32_e32 {m[tl]}, {m[tl]}, {mx[tl]}")
            a.i(f"v_exp_f32_e64 {x[2 + tl]}, -{mx[tl]}")
            a.i(f"v_cndmask_b32_e64 {x[2 + tl]}, 1.0, {x[2 + tl]}, {t[tl]}")
        for tl in range(2):
            for i in range(0, 16, 2):
                d = s.sub(16 * tl + i, 2)
                bcast(a, "v_pk_add_f32", d, d, mx, tl, neg=True)
        a.i(f"s_and_b32 {self.force}, {self.force}, {self.needm}")
        nosum = a.newlabel("p3_sn")
        a.i(f"s_or_b32 {t[0]}, {t[0]}, {t[1]}")
        a.br("scc0", nosum)
        for tl in range(2):
            for i in range(0, 64, 2):
                d = self.o.sub(64 * tl + i, 2)
                bcast(a, "v_pk_mul_f32", d, d, x.sub(2, 2), tl)
            bcast(a, "v_pk_mul_f32", l.sub(2 * tl, 2), l.sub(2 * tl, 2), x.sub(2, 2), tl)
        a.label(nosum)
        a.label(keep)

        a.c("P = 2^S'")
        for i in range(16):
            for tl in range(2):
                a.i(f"v_exp_f32_e32 {s[16 * tl + i]}, {s[16 * tl + i]}")
        for i in range(0, 16, 2):
            for tl in range(2):
                a.i(f"v_pk_add_f32 {l.sub(2 * tl, 2)}, {l.sub(2 * tl, 2)}, {s.sub(16 * tl + i, 2)}")

    # ---------------------------------------------------------------- the end
    def finish(self, a, sy, rf):
        """swap tile 1 with wave w ^ 1, add, divide, store OP and ML of the heads 2 w, 2 w + 1"""
        o, l, m, s, pool, x, t, tm = self.o, self.l, self.m, self.s, self.pool, R.VS, R.T, self.tm  # noqa: F841
        a.wait0("km")
        a.c("sums of the rows; a row without a key gets m = -1e30")
        ls = s.sub(0, 2)
        for tl in range(2):
            a.i(f"v_add_f32_e32 {ls[tl]}, {l[2 * tl]}, {l[2 * tl + 1]}")
            a.i(f"v_permlanex16_b32 {s[2 + tl]}, {ls[tl]}, {self.x16[0]}, {self.x16[1]}")
        for tl in range(2):
            a.i(f"v_add_f32_e32 {ls[tl]}, {ls[tl]}, {s[2 + tl]}")
            a.i(f"v_cmp_lt_f32_e32 vcc_lo, 0, {ls[tl]}")
            a.i(f"v_cndmask_b32_e32 {m[tl]}, 0x{LOW:x}, {m[tl]}, vcc_lo")
        vo, vml = s[4], s[5]
        a.i(f"s_lshl_b32 {t[0]}, {R.W}, 13")
        a.i(f"s_add_co_u32 {t[0]}, {t[0]}, {XO:#x}")
        a.i(f"v_add_nc_u32_e32 {vo}, {t[0]}, {R.VL16}")
        a.i(f"s_lshl_b32 {t[1]}, {R.W}, 8")
        a.i(f"s_add_co_u32 {t[1]}, {t[1]}, {XML:#x}")
        a.i(f"v_lshl_add_u32 {vml}, {R.VLANE}, 3, {t[1]}")
        for i in range(16):
            a.ds_store(vo, o.sub(64 + 4 * i, 4), 512 * i)
        ml = s.sub(6, 2)
        a.i(f"v_mov_b32_e32 {ml[0]}, {m[1]}")
        a.i(f"v_mov_b32_e32 {ml[1]}, {ls[1]}")
        a.ds_store(vml, ml, 0)
        a.wait0("ds")
        a.i(f"s_lshr_b32 {t[2]}, {R.W}, 1")
        a.i(f"s_lshl_b32 {t[2]}, {t[2]}, 2")
        sy._one(lambda: a.ds_op("add_u32", x[1], x[0], L.ATOFLAG), 1, t[2])
        a.i(f"v_mov_b32_e32 {s[8]}, {t[2]}")
        sy.spin(L.ATOFLAG, 2, self.site(4), va=s[8])

        a.c("the other wave's sum of tile 0")
        a.i(f"s_xor_b32 {t[3]}, {R.W}, 1")
        a.i(f"s_lshl_b32 {t[0]}, {t[3]}, 13")
        a.i(f"s_add_co_u32 {t[0]}, {t[0]}, {XO:#x}")
        a.i(f"v_add_nc_u32_e32 {vo}, {t[0]}, {R.VL16}")
        a.i(f"s_lshl_b32 {t[1]}, {t[3]}, 8")
        a.i(f"s_add_co_u32 {t[1]}, {t[1]}, {XML:#x}")
        a.i(f"v_lshl_add_u32 {vml}, {R.VLANE}, 3, {t[1]}")
        a.ds_load(ml, vml, 0, "ml")
        for i in range(16):
            a.ds_load(pool.sub(4 * i, 4), vo, 512 * i, ("o", i))
        a.dneed("ml")
        mr, lr, f = s[10], s[11], s.sub(12, 2)  # f: own and other factor
        a.i(f"v_max_num_f32_e32 {mr}, {m[0]}, {ml[0]}")
        a.i(f"v_sub_f32_e32 {f[0]}, {m[0]}, {mr}")
        a.i(f"v_sub_f32_e32 {f[1]}, {ml[0]}, {mr}")
        a.i(f"v_exp_f32_e32 {f[0]}, {f[0]}")
        a.i(f"v_exp_f32_e32 {f[1]}, {f[1]}")
        a.i(f"v_mul_f32_e32 {lr}, {ls[0]}, {f[0]}")
        a.i(f"v_fma_f32 {lr}, {ml[1]}, {f[1]}, {lr}")
        a.i(f"v_max_num_f32_e32 {s[14]}, 0x0da24260, {lr}")  # 1e-30: O of an empty row is 0
        a.i(f"v_rcp_f32_e32 {s[14]}, {s[14]}")
        a.i(f"v_mul_f32_e32 {f[0]}, {f[0]}, {s[14]}")
        a.i(f"v_mul_f32_e32 {f[1]}, {f[1]}, {s[14]}")
        for i in range(0, 64, 2):
            d = o.sub(i, 2)
            a.i(f"v_pk_mul_f32 {d}, {d}, {f} op_sel:[0,0] op_sel_hi:[1,0]")
        for i in range(16):
            a.dneed(("o", i))
            for j in range(0, 4, 2):
                d, p = o.sub(4 * i + j, 2), pool.sub(4 * i + j, 2)
                a.i(f"v_pk_fma_f32 {d}, {p}, {f}, {d} op_sel:[0,1,0] op_sel_hi:[1,1,1]")
        bf = pool.sub(0, 32)
        for i in range(32):
            a.i(f"v_cvt_pk_bf16_f32 {bf[i]}, {o[2 * i]}, {o[2 * i + 1]}")

        a.c("through LDS (the area just read) into rows of 256 B: one store = a row of both heads")
        a.i(f"v_and_b32_e32 {vml}, 15, {R.VLANE}")
        a.i(f"v_lshrrev_b32_e32 {s[8]}, 4, {R.VLANE}")
        a.i(f"v_mul_u32_u24_e32 {s[9]}, {QROW:#x}, {vml}")
        a.i(f"v_lshl_add_u32 {s[9]}, {s[8]}, 4, {s[9]}")
        a.i(f"v_add_nc_u32_e32 {s[9]}, {t[0]}, {s[9]}")  # row l & 15, half h
        for d in range(8):
            a.ds_store(s[9], bf.sub(4 * d, 4), 32 * d)
        a.i(f"v_mul_u32_u24_e32 {s[8]}, {8 * QROW:#x}, {s[8]}")
        a.i(f"v_lshl_add_u32 {s[8]}, {vml}, 4, {s[8]}")
        a.i(f"v_add_nc_u32_e32 {s[8]}, {t[0]}, {s[8]}")  # head h, byte 16 (l & 15)
        a.wait0("ds")
        y = pool.sub(32, 32)
        for r in range(8):
            a.ds_load(y.sub(4 * r, 4), s[8], QROW * r, ("y", r))
        # ML: lane = row + 8 head
        po, pm = S(t[4], 2), S(t[6], 2)
        head = (R.W, 2, 0)
        oo = BOX["OP"].addr(a, po, head=head, unit=R.C)
        om = BOX["ML"].addr(a, pm, head=head, unit=R.C)
        rowb, headb = BOX["ML"].stride["rq"], BOX["ML"].stride["head"]
        a.i(f"v_and_b32_e32 {s[16]}, 7, {R.VLANE}")
        a.i(f"v_mul_u32_u24_e32 {s[16]}, {rowb:#x}, {s[16]}")
        a.i(f"v_lshrrev_b32_e32 {s[17]}, 3, {R.VLANE}")
        a.i(f"v_mul_u32_u24_e32 {s[17]}, {headb:#x}, {s[17]}")
        a.i(f"v_add_nc_u32_e32 {s[17]}, {s[16]}, {s[17]}")
        a.i(f"v_mul_f32_e32 {mr}, 0x{LN2:x}, {mr}")
        a.i(f"s_bfm_b32 {t[8]}, {self.rows}, 0")
        a.i(f"s_lshl_b32 {t[9]}, {t[8]}, 8")
        a.i(f"s_or_b32 {t[8]}, {t[8]}, {t[9]}")
        a.exec_(t[8])
        a.store(s[17], s.sub(10, 2), pm, om, "DEV")
        a.exec_(-1)
        a.i(f"v_lshrrev_b32_e32 {s[18]}, 4, {R.VLANE}")
        a.i(f"v_lshlrev_b32_e32 {s[18]}, 16, {s[18]}")
        a.i(f"v_lshl_add_u32 {s[18]}, {vml}, 4, {s[18]}")
        assert BOX["OP"].stride["head"] == 1 << 16
        end = a.newlabel("p3_op")
        for r in range(8):
            if r:
                a.i(f"s_cmp_le_u32 {self.rows}, {r}")
                a.br("scc1", end)
            a.dneed(("y", r))
            a.store(s[18], y.sub(4 * r, 4), po, oo + r * BOX["OP"].stride["rq"], "DEV")
        a.label(end)
        a.vsrc()

    # ---------------------------------------------------------------- resets
    def resets(self, a, sy, rf, point, rows, par):
        """OP and ML of this CU's unit, heads 2 w, 2 w + 1: what finish() stored"""
        if point not in ("E2", "PX"):
            return
        out = a.newlabel("p3_r")
        un, g, rec, t = rf.s(2), rf.s(), rf.s(4), R.T
        a.s_load(un, R.KARG, KARG["units"])
        a.s_load(g, R.LTE, LTAB["is_glob"])
        a.wait0("km")
        KVC.unit_record(a, rec, un, g, S(t[0], 2))
        a.wait0("km")
        a.i(f"s_cmp_eq_u32 {rec[2]}, 0")
        a.br("scc1", out)
        n = t[8]
        a.i(f"s_bfe_u32 {n}, {rec[0]}, 0x80008")
        x, va = R.VS, rf.v(2)
        a.i(f"v_and_b32_e32 {x[0]}, 7, {R.VLANE}")
        a.i(f"v_lshrrev_b32_e32 {x[1]}, 3, {R.VLANE}")
        a.i(f"v_mul_u32_u24_e32 {x[0]}, {BOX['ML'].stride['rq']:#x}, {x[0]}")
        a.i(f"v_mul_u32_u24_e32 {x[1]}, {BOX['ML'].stride['head']:#x}, {x[1]}")
        a.i(f"v_add_nc_u32_e32 {va[0]}, {x[0]}, {x[1]}")
        a.i(f"v_and_b32_e32 {x[0]}, 15, {R.VLANE}")
        a.i(f"v_lshrrev_b32_e32 {x[1]}, 4, {R.VLANE}")
        a.i(f"v_lshlrev_b32_e32 {x[1]}, 16, {x[1]}")
        a.i(f"v_lshl_add_u32 {va[1]}, {x[0]}, 4, {x[1]}")
        for i in range(4):
            a.i(f"v_mov_b32_e32 {x[i]}, -1")
        po, pm = S(t[4], 2), S(t[6], 2)
        oo = BOX["OP"].addr(a, po, head=(R.W, 2, 0), unit=R.C)
        om = BOX["ML"].addr(a, pm, head=(R.W, 2, 0), unit=R.C)
        a.i(f"s_bfm_b32 {t[9]}, {n}, 0")
        a.i(f"s_lshl_b32 {t[10]}, {t[9]}, 8")
        a.i(f"s_or_b32 {t[9]}, {t[9]}, {t[10]}")
        a.exec_(t[9])
        a.store(va[0], x.sub(0, 2), pm, om, "DEV")
        a.exec_(-1)
        end = a.newlabel("p3_rr")
        for r in range(8):
            if r:
                a.i(f"s_cmp_le_u32 {n}, {r}")
                a.br("scc1", end)
            a.store(va[1], x, po, oo + r * BOX["OP"].stride["rq"], "DEV")
        a.label(end)
        a.vsrc()
        rf.free(va)
        a.label(out)
        rf.free(un, g, rec)


PHASES = {3: Attn()}
CELLS = [KV()]
