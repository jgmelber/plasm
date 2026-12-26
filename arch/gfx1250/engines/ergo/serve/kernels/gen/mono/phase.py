# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""phase.py: build options, the base class of the phases, the exit phase PX of the two cuts (DESIGN.md 12.2, 12.4)."""

from dataclasses import dataclass, field

from . import lds as L
from . import regs as R
from .asm import S
from .boxes import BOX

# phase number -> module; every module has PHASES = {number: object} and may have CELLS = [cell kinds]
MODULES = {
    1: "qkv",
    2: "heads",
    3: "attn",
    4: "merge",
    5: "gemm32",
    6: "tail",
    7: "front",
    8: "route",
    9: "shmid",
    10: "gemm32",
    11: "up",
    12: "down",
    13: "fold",
    14: "tail",
}
WHOLE, CUT_A, CUT_B = (1, 14), (1, 6), (7, 14)


@dataclass(frozen=True)
class Cfg:
    phases: tuple  # (first, last)
    flag: str = "readback"  # landing flag: plain | readback | barrier
    nodrain: frozenset = field(default_factory=frozenset)  # test builds: drains left out
    T: int = 1

    @property
    def whole(self):
        return self.phases == WHOLE

    @property
    def cut(self):
        """'A', 'B' for the two halves that run in the engine beside today's kernels, else None"""
        return {CUT_A: "A", CUT_B: "B"}.get(self.phases)

    @property
    def cut_word(self):
        return self.phases[0] | self.phases[1] << 8


class Phase:
    num, name, waves = 0, "", "C"
    needs = gives = ()  # box names
    cells = ()  # names of belt cell kinds
    lds = ()  # names of lds.AREAS used
    prefetch_under = None  # number of the earlier phase in whose wait prefetch() runs
    build = None  # set by build.py: .cfg, .phases
    holds = frozenset()  # names its prefetch() has put into rf.hold

    @property
    def cfg(self):
        return self.build.cfg

    def site(self, n):
        assert 0 <= n < 15  # 15: take()
        return self.num * 16 + n

    def run(self, a, sy, rf):
        """enters and leaves with EXEC -1, dscnt 0, no WMMA open; frees every register it took"""
        raise NotImplementedError

    def prefetch(self, a, sy, rf, under):
        """code inside an earlier phase: scalar loads, vector preloads of constants. No waits, no LDS writes. Registers go to run()
        through rf.hold(name, ..) / rf.claim(name)"""

    def resets(self, a, sy, rf, point, rows, par):
        """empty this wave's part of the boxes this phase gives (split of DESIGN.md 7.4). rows: SGPR, rows to clean; par: SGPR, parity
        of the layer that wrote them. point 'E1' (boxes of P7 .. P13 of the layer before; routes from T8[par] in memory), 'E2' (boxes of
        P1 .. P4 of this layer; T8 rows of the layer before), 'PX' (all of them, this layer; routes from T8E in LDS, never from T8)"""

    def hooks(self, a, sy, rf):
        """call this where the phase is about to wait or has just finished: emits the prefetch() of the phases that asked for it"""
        for q in self.build.phases:
            if q.prefetch_under == self.num and q.num > self.num:
                a.c(f"prefetch of P{q.num} {q.name}")
                before = set(rf.held)
                q.prefetch(a, sy, rf, self)
                q.holds = set(rf.held) - before

    def reset_point(self, a, sy, rf, point):
        """P1 calls 'E1', P7 calls 'E2', both right after their arrive(); empty unless the build is P1 .. P14"""
        if not self.cfg.whole:
            return
        a.c(f"reset point {point}")
        other = rf.s(name="other parity")
        a.i(f"s_xor_b32 {other}, {R.PAR}, 1")
        for q in self.build.phases:
            if point == "E1" and 7 <= q.num <= 13:
                q.resets(a, sy, rf, "E1", R.MPREV, other)
            elif point == "E2" and q.num <= 4:
                q.resets(a, sy, rf, "E2", R.M, R.PAR)
            elif point == "E2" and q.num == 8:
                q.resets(a, sy, rf, "E2", R.MPREV, other)
        rf.free(other)


class ExitPhase(Phase):
    """PX: only in the cuts 1-6 and 7-14. CU r says in END[r] that its tail has read everything; every C wave waits for all M rows,
    then empties the boxes of its half, so the host passes M_prev = 0"""

    num, name = 15, "exit"
    needs = gives = ("END",)

    def run(self, a, sy, rf):
        end = BOX["END"]
        done = R.T[3]  # seq without its top bit: never the empty mark 0xFFFFFFFF
        no_tail, not_last, others, go = (a.newlabel(x) for x in ("xa", "xb", "xc", "xd"))
        p, t = S(R.T[0], 2), R.T[2]
        a.i(f"s_and_b32 {done}, {R.SEQ}, 0x7fffffff")
        a.i(f"s_cmp_ge_u32 {R.C}, {R.M}")
        a.br("scc1", no_tail)
        sy._one(lambda: a.ds_op("add_u32", R.VZERO, R.VS[0], L.CNT["PXCNT"], rtn=R.VS[0]), 1)
        a.wait0("ds")
        a.i(f"v_readfirstlane_b32 {t}, {R.VS[0]}")
        a.i(f"s_cmp_eq_u32 {t}, 7")
        a.br("scc0", not_last)
        o = end.addr(a, p, row=R.C)
        for i in range(4):
            a.i(f"v_mov_b32_e32 {R.VS[i]}, {done}")
        a.exec_(0xFF)  # the whole line; it says "row r has read", nothing about stores
        for c in range(8):
            a.store(R.VL16, R.VS, p, o + c * end.stride["copy"], "DEV")
        a.vsrc()
        a.exec_(-1)
        a.label(not_last)
        a.label(no_tail)
        a.i(f"s_cmp_eq_u32 {R.W}, 0")
        a.br("scc0", others)
        # wave 0 looks at END, one lane a row; the others wait in LDS
        o = end.addr(a, p, copy=R.K)
        a.i(f"s_and_b32 {done}, {R.SEQ}, 0x7fffffff")
        a.i(f"v_lshlrev_b32_e32 {R.VS[1]}, 7, {R.VLANE}")
        a.i(f"s_bfm_b32 {t}, {R.M}, 0")
        a.exec_(t)
        loop, there = a.newlabel("xl"), a.newlabel("xt")
        sy._begin(self.site(1))
        a.label(loop)
        a.load(R.VS[2], R.VS[1], p, o, "end", "DEV")
        a.wait0("load")
        a.i(f"v_cmp_ne_u32_e32 vcc_lo, {done}, {R.VS[2]}")
        a.i("s_cmp_eq_u32 vcc_lo, 0")
        a.br("scc1", there)
        sy.tick()
        a.br("", loop)
        a.label(there)
        a.exec_(-1)
        sy._one(lambda: a.ds_store(R.VZERO, R.VS[0], L.CNT["PXGO"]), 1)
        a.wait0("ds")
        a.br("", go)
        a.label(others)
        sy.spin(L.CNT["PXGO"], 1, self.site(2))
        a.label(go)
        for q in self.build.phases:
            if q is not self:
                a.c(f"PX resets of P{q.num} {q.name}")
                q.resets(a, sy, rf, "PX", R.M, R.PAR)
