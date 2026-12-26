# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""sync.py: waits, reductions, belt cells, stores into boxes (DESIGN.md 6.1, 6.2, 7). README.md lists what every macro clobbers.

Every macro needs EXEC != 0 at its call, keeps EXEC unless noted, and may clobber MS, VS, VCC and SCC."""

from dataclasses import dataclass

from . import lds as L
from . import regs as R
from .asm import S, V, inline
from .boxes import BOX

TRIES = 1 << 24  # second bound of every wait loop, for bound = 0
FAIL, SEEN = ".mono_late", ".mono_dead"
tries, miss, want, prev = R.MS[0], R.MS[1], R.MS[2], R.MS[3]
now, tmp, site_r = S(R.MS[4], 2), R.MS[6], R.MS[7]


@dataclass(frozen=True)
class Op:
    """one global load of a poll: v.n = 1, 2 or 4 registers a lane from sb + va + off"""

    v: V
    va: V
    sb: S
    off: int = 0
    scope: str = "DEV"


@dataclass(frozen=True)
class CellRef:
    kind: str
    base: S  # LDS byte address of the cell
    st: S  # LDS byte address of its slot record


class Sync:
    def __init__(self, a, rf, cfg, belt):
        self.a, self.rf, self.cfg, self.belt = a, rf, cfg, belt
        self.uses = {}

    # ---- waits
    def tick(self, sleep=None):
        """one round of a wait loop: every 64 rounds DEAD, the clock and the round limit, else sleep (kernarg, or `sleep` units)"""
        a = self.a
        go = a.newlabel("tk")
        a.sadd(tries, tries, 1)
        a.i(f"s_and_b32 {tmp}, {tries}, 63")
        a.br("scc1", go)
        a.i(f"s_sendmsg_rtn_b64 {now}, sendmsg(MSG_RTN_GET_REALTIME)")
        a.ds_load(R.VS[0], R.VZERO, L.DEAD, "tick")
        a.wait0("km")
        a.wait0("ds")
        a.i(f"v_readfirstlane_b32 {tmp}, {R.VS[0]}")
        a.i(f"s_cmp_lg_u32 {tmp}, 0")
        a.br("scc1", SEEN)
        a.i(f"s_cmp_ge_u32 {tries}, {inline(TRIES)}")
        a.br("scc1", FAIL)
        a.i(f"s_cmp_eq_u32 {R.DEADLINE}, 0")
        a.br("scc1", go)
        a.i(f"s_sub_co_u32 {now[0]}, {now[0]}, {R.DEADLINE}")
        a.i(f"s_cmp_ge_i32 {now[0]}, 0")
        a.br("scc1", FAIL)
        a.label(go)
        a.i(f"s_sleep {sleep}" if sleep else f"s_sleep_var {R.SLEEP}")

    def _begin(self, site):
        self.a.smov(tries, 0)
        self.a.smov(site_r, site)

    def poll(self, ops, site):
        """load all ops until no dword of theirs (in the lanes of EXEC) is the empty mark. Leaves loadcnt 0"""
        a, n = self.a, len(ops)
        assert 1 <= n <= 32
        bit = lambda i: n - 1 - i
        test, done, issue = a.newlabel("pt"), a.newlabel("pd"), a.newlabel("pi")
        self._begin(site)
        if n > 4:
            a.smov(prev, 0)
        for o in ops:
            a.load(o.v, o.va, o.sb, o.off, "poll", o.scope)
        a.label(test)
        a.wait0("load")
        a.smov(miss, 0)
        for k in range(0, n, 4):
            g = [(R.VS[j], o.v) for j, o in enumerate(ops[k : k + 4])]
            for t, v in g:
                if v.n == 4:
                    a.i(f"v_max3_u32 {t}, {v[0]}, {v[1]}, {v[2]}")
                elif v.n == 2:
                    a.i(f"v_max_u32_e32 {t}, {v[0]}, {v[1]}")
            for t, v in g:
                if v.n == 4:
                    a.i(f"v_max_u32_e32 {t}, {v[3]}, {t}")
            for t, v in g:
                a.i(f"v_cmp_eq_u32_e32 vcc_lo, -1, {t if v.n > 1 else v}")
                a.i("s_cmp_lg_u32 vcc_lo, 0")
                a.i(f"s_add_co_ci_u32 {miss}, {miss}, {miss}")
        a.i(f"s_cmp_eq_u32 {miss}, 0")
        a.br("scc1", done)
        if n > 4:  # probe the last missing op alone; when it is there, load all missing ones
            first, tk = a.newlabel("pf"), a.newlabel("pk")
            a.i(f"s_and_b32 {tmp}, {miss}, {prev}")
            a.br("scc1", tk)
            a.i(f"s_cmp_eq_u32 {prev}, 0")
            a.br("scc1", first)
            a.smov(want, miss)
            a.smov(prev, 0)
            a.br("", issue)
            a.label(first)
            a.i(f"s_sub_co_u32 {tmp}, 0, {miss}")
            a.i(f"s_and_b32 {prev}, {miss}, {tmp}")
            a.smov(want, prev)
            a.label(tk)
            self.tick()
            a.label(issue)
        else:
            self.tick()
            want_ = miss
        w = want if n > 4 else want_
        for i, o in enumerate(ops):
            skip = a.newlabel("ps")
            a.i(f"s_bitcmp1_b32 {w}, {bit(i)}")
            a.br("scc0", skip)
            a.load(o.v, o.va, o.sb, o.off, "poll", o.scope)
            a.label(skip)
        a.br("", test)
        a.label(done)

    def spin(self, at, value, site, mask16=False, va=R.VZERO, ge=False):
        """wait until the LDS dword at va + at equals value (SGPR or integer), or with ge is at least that (unsigned). Leaves dscnt 0"""
        a = self.a
        loop, done = a.newlabel("sl"), a.newlabel("sd")
        self._begin(site)
        a.label(loop)
        a.ds_load(R.VS[0], va, at, "spin")
        a.wait0("ds")
        a.i(f"v_readfirstlane_b32 {tmp}, {R.VS[0]}")
        if mask16:
            a.i(f"s_and_b32 {tmp}, {tmp}, 0xffff")
        a.i(f"s_cmp_{'ge' if ge else 'eq'}_u32 {tmp}, {value if isinstance(value, V) else inline(value)}")
        a.br("scc1", done)
        self.tick(sleep=1)
        a.br("", loop)
        a.label(done)

    # ---- counters: 8 waves add 1 each, everybody waits for the sum
    def arrive(self, name):
        """drain dscnt, add 1 to a counter of CTRL. EXEC = -1 afterwards"""
        a = self.a
        a.wait0("ds")
        self._one(lambda: a.ds_op("add_u32", R.VZERO, R.VS[0], L.CNT[name]), 1)
        self.uses[name] = self.uses.get(name, 0) + 1

    def await_all(self, name, site, n=8):
        """wait for the n arrivals of the last arrive(name). The count runs on, so this is n * (number of arrive() sites so far):
        every C wave of the CU must pass each arrive() of the kernel, or none. At least, not equal: a fast wave may already have added
        its 1 for the next use when this one looks"""
        self.spin(L.CNT[name], n * self.uses[name], site, ge=True)

    def _one(self, emit, *vals):
        """emit() with EXEC = lane 0 and VS[0..] = vals; EXEC = -1 afterwards"""
        a = self.a
        for i, x in enumerate(vals):
            a.i(f"v_mov_b32_e32 {R.VS[i]}, {x if isinstance(x, V) else inline(x)}")
        a.exec_(1)
        emit()
        a.vsrc()
        a.exec_(-1)

    # ---- reduction over n waves of the CU: the last arriver goes on
    def red(self, bank, me, n, v, tmpv, last, site, area=None, st=None, ld=None):
        """Partial sums v (VGPR block, v.n a multiple of 4, F32) of n waves, me = 0..n-1 (SGPR or integer). The last arriver gets
        the sum p0 + p1 + .. in v and runs last(); the others go on behind it. EXEC must be -1 and is -1 at last().
        area: LDS address, default the bank half of `bank` (0, 1); n * v.n * 128 bytes. tmpv: free VGPR block, a multiple of v.n.
        st, ld: (VGPR with a byte offset a lane, [byte offset of registers 4 i .. 4 i + 3]) of the partial in LDS as stored and as
        loaded; default both (VL16, [512 i]). dscnt 0 at the start and at the end of either path"""
        a = self.a
        nb = v.n // 4
        size = v.n * 128
        assert v.n % 4 == 0 and tmpv.n % v.n == 0 and 0 <= bank < 4
        area = area if area is not None else L.BANK[bank].at
        assert area + n * size <= L.SIZE and (area is None or bank > 1 or n * size <= L.BANK[bank].size)
        st = st or (R.VL16, [512 * i for i in range(nb)])
        ld = ld or (R.VL16, [512 * i for i in range(nb)])
        use, sh, rec = R.USE[bank >> 1], 16 * (bank & 1), L.RED + 16 * bank
        end = a.newlabel("re")
        a.i(f"s_bfe_u32 {want}, {use}, {inline(16 << 16 | sh)}")
        self.spin(rec + 4, want, site, mask16=True)
        if isinstance(me, V):
            a.smul(tmp, me, size)
            a.sadd(tmp, tmp, area)
        else:
            a.smov(tmp, area + me * size)
        a.i(f"v_add_nc_u32_e32 {R.VS[1]}, {tmp}, {st[0]}")
        for i in range(nb):
            a.ds_store(R.VS[1], v.sub(4 * i, 4), st[1][i])
        a.wait0("ds")
        self._one(lambda: a.ds_op("add_u32", R.VZERO, R.VS[0], rec, rtn=R.VS[0]), 1)
        a.sadd(use, use, 1 << sh)
        a.wait0("ds")
        a.i(f"v_readfirstlane_b32 {tmp}, {R.VS[0]}")
        a.i(f"s_cmp_eq_u32 {tmp}, {n - 1}")
        a.br("scc0", end)
        a.smov(tmp, area)
        a.i(f"v_add_nc_u32_e32 {R.VS[1]}, {tmp}, {ld[0]}")
        part = [v] + [tmpv.sub(j * v.n, v.n) for j in range(tmpv.n // v.n)]
        where = lambda p: part[0] if p == 0 else part[1 + (p - 1) % (len(part) - 1)]

        def fetch(p):
            for i in range(nb):
                a.ds_load(where(p).sub(4 * i, 4), R.VS[1], p * size + ld[1][i], ("red", p))

        ahead = len(part) - 1
        for p in range(min(n, ahead + 1)):
            fetch(p)
        for p in range(1, n):
            a.dneed(("red", p))
            q = where(p)
            for i in range(0, v.n, 2):
                if v % 2 == 0 and q % 2 == 0:
                    a.i(f"v_pk_add_f32 {v.sub(i, 2)}, {v.sub(i, 2)}, {q.sub(i, 2)}")
                else:
                    a.i(f"v_add_f32_e32 {v[i]}, {v[i]}, {q[i]}")
                    a.i(f"v_add_f32_e32 {v[i + 1]}, {v[i + 1]}, {q[i + 1]}")
            if p + ahead < n:
                fetch(p + ahead)
        a.wait0("ds")
        a.i(f"s_bfe_u32 {tmp}, {use}, {inline(16 << 16 | sh)}")
        self._one(lambda: a.ds_store(R.VZERO, R.VS.sub(0, 2), rec), 0, tmp)  # {cnt = 0, gen + 1}: the bank is free
        a.wait0("ds")
        last()
        a.wait0("ds")
        a.exec_(-1)
        a.label(end)

    # ---- belt cells
    def take(self, kind, line, k=R.W, first=True, site=None):
        """wait for cell 8 * line + k of a kind; k: loader number (SGPR or integer), line: integer or SGPR. -> CellRef, whose two SGPRs
        live until release(). `first`: the wave has taken no other cell of this line (matters in the barrier build only: there every
        C wave must take at least one cell of every line, lines ascending). Leaves dscnt 0. EXEC must be -1"""
        a, rf = self.a, self.rf
        base, st = rf.s(name=f"{kind} cell"), rf.s(name=f"{kind} slot")
        const, regs = self.belt.line0(kind)
        regs = list(regs)
        if isinstance(line, S):
            regs.append(line)
        else:
            const += line
        k_is_reg = isinstance(k, V)
        if not regs:
            par = const & 1
            if k_is_reg:
                a.smul(base, k, 2 * L.SLOTB)
                a.sadd(base, base, L.BELT + L.SLOTB * par)
                a.smul(st, k, 16)
                a.sadd(st, st, L.SLOT + 8 * par)
            else:
                a.smov(base, L.BELT + L.SLOTB * L.slot(k, par))
                a.smov(st, L.SLOT + 8 * L.slot(k, par))
            val = const + 1
        else:
            self._sum(want, regs, const)
            a.i(f"s_and_b32 {tmp}, {want}, 1")
            if k_is_reg:
                a.i(f"s_lshl1_add_u32 {tmp}, {k}, {tmp}")
            else:
                a.sadd(tmp, tmp, 2 * k)
            a.smul(base, tmp, L.SLOTB)
            a.sadd(base, base, L.BELT)
            a.i(f"s_lshl3_add_u32 {st}, {tmp}, {inline(L.SLOT)}")
            a.sadd(want, want, 1)
            val = want
        if self.cfg.flag == "barrier":
            if first:
                a.wait0("ds")
                self.barrier()
        else:
            a.i(f"v_mov_b32_e32 {R.VS[1]}, {st}")
            self.spin(0, val, site if site is not None else a.site * 16 + 15, va=R.VS[1])
        return CellRef(kind, base, st)

    def _sum(self, d, regs, const):
        a = self.a
        if len(regs) == 1:
            a.sadd(d, regs[0], const)
        else:
            a.sadd(d, regs[0], regs[1])
            for r in regs[2:]:
                a.sadd(d, d, r)
            if const:
                a.sadd(d, d, const)

    def barrier(self):
        self.a.i("s_barrier_signal -1")
        self.a.i("s_barrier_wait -1")

    def release(self, cell):
        """this wave reads the cell no more: drains dscnt, one reader less, gives the two SGPRs back. EXEC = -1 afterwards"""
        a = self.a
        a.wait0("ds")
        self._one(lambda: a.ds_op("sub_u32", R.VS[1], R.VS[0], 4), 1, cell.st)
        self.rf.free(cell.base, cell.st)

    # ---- stores into boxes
    def publish(self, box, v, index, lane="seq", exec=None, t=0):
        """v (a multiple of 4 VGPRs) -> v.n / 4 blocks of 512 B in a row from box[index] on. lane 'seq': lane l stores bytes 16 l ..+15
        of the block; 'tile': an x tile block (row l & 15, half l >> 4). exec: EXEC mask of the store (SGPR or integer), -1 after it.
        Clobbers T[t], T[t + 1]"""
        a = self.a
        assert v.n % 4 == 0 and not box.inbox
        p = S(R.T[t], 2)
        o = box.addr(a, p, **index)
        if exec is not None:
            a.exec_(exec)
        for i in range(v.n // 4):
            a.store({"seq": R.VL16, "tile": R.VTILE}[lane], v.sub(4 * i, 4), p, o + 512 * i, "DEV")
        if exec is not None:
            a.exec_(-1)

    def push(self, box, v, inbox):
        """v (8 VGPRs: BF16 of rows 0-7, then rows 8-15, 32 columns; lane l: row l >> 2, columns 8 (l & 3) ..+7) -> stripe C of the
        inbox kind `box` of all 4 GPUs, rows < M only. inbox: 4 pointers in 8 SGPRs. Clobbers T[0..8]. EXEC = -1 afterwards"""
        a = self.a
        assert v.n == 8 and box.inbox and inbox.n == 8
        o = R.T[8]
        a.i(f"s_lshl2_add_u32 {o}, {R.PAR}, {R.RANK}")
        a.i(f"s_lshl_b32 {o}, {o}, 8")
        a.sadd(o, o, R.C)
        a.smul(o, o, box.stride["c"])
        if box.at:
            a.sadd(o, o, box.at)
        for d in range(4):
            a.add64(S(R.T[2 * d], 2), inbox.sub(2 * d, 2), o)
        assert (box.stride["src"], box.stride["par"]) == (256 * box.stride["c"], 1024 * box.stride["c"])
        for rg, x in enumerate((R.XG0, R.XG1)):
            a.exec_(x)
            for d in range(4):
                a.store(R.VL16, v.sub(4 * rg, 4), S(R.T[2 * d], 2), box.stride["rg"] * rg, "SYS")
        a.exec_(-1)

    def reset(self, box, indexes, n=1, lane="seq", exec=None, base=None, t=0):
        """n blocks of 512 B from box[index] on := empty, for every index of the list; always SCOPE_DEV, for inboxes too (then give
        base). Clobbers VS, T[t], T[t + 1]"""
        a = self.a
        for i in range(4):
            a.i(f"v_mov_b32_e32 {R.VS[i]}, -1")
        p = S(R.T[t], 2)
        for ix in indexes:
            o = box.addr(a, p, base=base, **ix)
            if exec is not None:
                a.exec_(exec)
            for i in range(n):
                a.store({"seq": R.VL16, "tile": R.VTILE}[lane], R.VS, p, o + 512 * i, "DEV")
            if exec is not None:
                a.exec_(-1)

    def drain(self, rule):
        """D1, D2, D3 of DESIGN.md 7.4"""
        assert rule in ("D1", "D2", "D3")
        self.a.c(f"{rule}: every reset of this wave has landed")
        if rule not in self.cfg.nodrain:
            self.a.wait0("store")

    # ---- kernarg and descriptor fields
    def karg(self, d, name, n=None):
        """scalar load of d from the kernarg; results after a.wait0('km')"""
        from .boxes import KARG

        self.a.s_load(d, R.KARG, KARG[name])

    def ltab(self, d, name):
        """scalar load of d (2, 4, 8, 16 SGPRs: consecutive fields) from the descriptor of the layer"""
        from .boxes import LTAB

        self.a.s_load(d, R.LTE, LTAB[name])


__all__ = ["BOX", "CellRef", "Op", "Sync"]
