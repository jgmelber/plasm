# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""shmid.py: P9, middle of the shared expert (DESIGN.md 6.8): CU 16 r + n, wave 0: outputs 128 n ..+127 of row r: sum over the 16 slices,
ReLU^2, BF16 -> MID, 8 copies. One tile (r < 16), so the other waves have no task."""

from . import regs as R
from .boxes import BOX
from .phase import Phase
from .sync import Op

T = R.T


def mid_addr(a, p, v):
    """-> offset; p = MID row H, columns 128 N; v: lane l = columns 4 l ..+3 (8 B)"""
    o = BOX["MID"].addr(a, p, block=(R.N, 8, 0))
    a.smul(T[0], R.H, 32)
    a.add64(p, p, T[0])
    a.i(f"v_lshrrev_b32_e32 {v}, 2, {R.VLANE}")
    a.i(f"v_and_b32_e32 {R.VS[0]}, 3, {R.VLANE}")
    a.i(f"v_lshlrev_b32_e32 {v}, 9, {v}")
    a.i(f"v_lshl_add_u32 {v}, {R.VS[0]}, 3, {v}")
    return o


class SharedMid(Phase):
    num, name = 9, "shared mid"
    waves = "C"
    needs, gives = ("SPP",), ("MID",)

    def run(self, a, sy, rf):
        skip = a.newlabel("sm")
        a.i(f"s_cmp_ge_u32 {R.H}, {R.M}")
        a.br("scc1", skip)
        a.i(f"s_cmp_lg_u32 {R.W}, 0")
        a.br("scc1", skip)
        src, dst = rf.s(2, name="SPP"), rf.s(2, name="MID")
        x, bf, va = rf.v(64, 2, "16 partial sums"), rf.v(2, 2, "BF16"), rf.v(name="MID lanes")
        om = mid_addr(a, dst, va)
        o = BOX["SPP"].addr(a, src, row=R.H, n=R.N)
        sy.poll([Op(x.sub(4 * h, 4), R.VL16, src, o + 512 * h) for h in range(16)], self.site(1))
        y = x.sub(0, 4)
        for h in range(1, 16):
            for i in range(0, 4, 2):
                a.i(f"v_pk_add_f32 {y.sub(i, 2)}, {y.sub(i, 2)}, {x.sub(4 * h + i, 2)}")
        for r in y:
            a.i(f"v_max_num_f32_e32 {r}, 0, {r}")
        for i in range(0, 4, 2):
            a.i(f"v_pk_mul_f32 {y.sub(i, 2)}, {y.sub(i, 2)}, {y.sub(i, 2)}")
        for i in range(2):
            a.i(f"v_cvt_pk_bf16_f32 {bf[i]}, {y[2 * i]}, {y[2 * i + 1]}")
        for c in range(8):
            a.store(va, bf, dst, om + c * BOX["MID"].stride["copy"], "DEV")
        a.label(skip)
        rf.free(src, dst, x, bf, va)
        self.hooks(a, sy, rf)

    def resets(self, a, sy, rf, point, rows, par):
        """wave w: copy w"""
        skip = a.newlabel("sr")
        a.i(f"s_cmp_ge_u32 {R.H}, {rows}")
        a.br("scc1", skip)
        p, va = rf.s(2, name="MID"), rf.v(name="MID lanes")
        o = mid_addr(a, p, va)
        a.smul(T[0], R.W, BOX["MID"].stride["copy"])
        a.add64(p, p, T[0])
        for i in range(2):
            a.i(f"v_mov_b32_e32 {R.VS[i]}, -1")
        a.store(va, R.VS.sub(0, 2), p, o, "DEV")
        a.label(skip)
        rf.free(p, va)


PHASES = {9: SharedMid()}
