# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""regs.py: fixed registers and the allocator (DESIGN.md 5; the table in README.md)."""

from .asm import S, V

# ---- fixed for the life of a wave, C and L waves alike
KARG = S(0, 2)
M, MPREV, SEQ, RANK, FLAGS, SLEEP = (S(r) for r in range(2, 8))
C, W, H, N, K, PAR = (S(r) for r in range(8, 14))  # CU; wave in its role 0..7; c >> 4; c & 15; c & 7; seq & 1
WS, LTE = S(14, 2), S(16, 2)  # own slab; descriptor of the layer
DEADLINE = S(18)  # REALTIME low word, 0 = none
USE = (S(19), S(20))  # use counts of red[0], red[1] | red[2], red[3], 16 bits each
XT, XG0, XG1 = S(21), S(22), S(23)  # EXEC masks of the rows < M, see README.md
LKV = S(56)  # belt lines of the KV cells of this CU
NEX, AM = S(57), S(58, 2)  # active local experts, their mask (C waves: set by P8; L waves: by the W1 kind)
T = tuple(S(r) for r in range(80, 98))  # temporaries: dead over every macro of sync.py and belt.py
MS = tuple(S(r) for r in range(98, 106))  # scratch of those macros only
VCC = "vcc_lo"

VLANE, VZERO, VL16, VTILE = V(0), V(1), V(2), V(3)  # lane; 0; 16 * lane; 32 * (lane & 15) + 16 * (lane >> 4)
VS = V(252, 4)  # scratch of the macros only
V_FREE = range(4, 252)
S_FREE = (*range(24, 56), *range(60, 80))


class Regs:
    def __init__(self):
        self.vf, self.sf = set(V_FREE), set(S_FREE)
        self.own = {}  # (kind, first register) -> (n, name)
        self.held = {}
        self.vmax = 0

    def _get(self, cls, pool, n, align, name):
        for r in sorted(pool):
            if r % align == 0 and all(x in pool for x in range(r, r + n)):
                pool.difference_update(range(r, r + n))
                self.own[(cls.P, r)] = (n, name)
                if cls is V:
                    self.vmax = max(self.vmax, 248 - len(pool))
                return cls(r, n)
        raise AssertionError(
            f"no {n} free {cls.P}-registers for '{name}'; in use: "
            + ", ".join(f"{k}{r}+{m} {nm}" for (k, r), (m, nm) in sorted(self.own.items()) if k == cls.P)
        )

    def v(self, n=1, align=1, name=""):
        return self._get(V, self.vf, n, align, name)

    def s(self, n=1, align=None, name=""):
        return self._get(S, self.sf, n, align or (4 if n >= 4 else 2 if n >= 2 else 1), name)

    def free(self, *regs):
        for r in regs:
            n, _ = self.own.pop((r.P, int(r)))  # KeyError: not allocated, or only a part of a block
            assert n == r.n, f"{r}: allocated with {n} registers"
            (self.sf if isinstance(r, S) else self.vf).update(range(int(r), int(r) + n))

    def mark(self):
        return dict(self.own)

    def back_to(self, mark):
        """free everything allocated since mark()"""
        for (p, r), (n, _) in list(self.own.items()):
            if (p, r) not in mark:
                self.free((S if p == "s" else V)(r, n))

    # ---- registers that prefetch() hands to run() of the same phase
    def hold(self, name, *regs):
        assert name not in self.held, name
        self.held[name] = regs

    def claim(self, name):
        """-> the registers of hold(name), or None if the prefetch did not run in this build"""
        return self.held.pop(name, None)

    def check_empty(self, where):
        keep = {(r.P, int(r)) for g in self.held.values() for r in g}
        left = {k: v for k, v in self.own.items() if k not in keep}
        assert not left, f"{where} leaves registers allocated: {left}"
