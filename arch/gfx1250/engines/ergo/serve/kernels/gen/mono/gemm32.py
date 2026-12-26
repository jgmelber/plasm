# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""gemm32.py: P5 o_proj and P10 shared down (DESIGN.md 6.6): BF16 rows x 2048 columns -> 8192 hidden columns, one stripe of 32 a CU, pushed
to the inboxes of the 4 GPUs. The example of README.md."""

from . import regs as R
from .belt import load_block, row_addr
from .boxes import BOX
from .phase import Phase
from .sync import Op


class Gemm32(Phase):
    waves = "C"
    lds = ("BANK0",)

    def __init__(self, num, name, cell, src, dst, drain):
        self.num, self.name, self.cell, self.src, self.dst, self.rule = num, name, cell, src, dst, drain
        self.needs, self.gives, self.cells = (src,), (dst,), (cell,)

    def run(self, a, sy, rf):
        inbox, src = rf.s(8, name="inbox pointers"), rf.s(2, name="source")
        w = rf.v(128, 2, "weights: 2 x 16 outputs x 8 K blocks")
        x = rf.v(64, 2, "x: 8 K blocks")
        y = rf.v(16, 2, "32 outputs")
        va = rf.v(1, name="cell row address")
        sy.karg(inbox, "inbox")

        a.c("weights: K 256 w ..+255 of outputs 32c ..+31")
        for g in range(2):
            cell = sy.take(self.cell, g)
            row_addr(a, va, cell)
            for b in range(8):
                load_block(a, w.sub(64 * g + 8 * b, 8), va, b, "w")
            sy.release(cell)

        a.c("input: columns 256 w ..+255 of all rows, from the copy of this XCD")
        o = BOX[self.src].addr(a, src, copy=R.K, block=(R.W, 16, 0))
        a.exec_(R.XT)
        sy.poll([Op(x.sub(4 * i, 4), R.VTILE, src, o + 512 * i) for i in range(16)], self.site(1))
        a.exec_(-1)

        for b in range(8):
            for g in range(2):
                a.wmma(y.sub(8 * g, 8), w.sub(64 * g + 8 * b, 8), x.sub(8 * b, 8), first=b == 0)

        a.wait0("km")
        sy.drain(self.rule)
        rowv = va  # stored: row lane & 15, columns 8 (lane >> 4) + register, F32
        a.i(f"v_and_b32_e32 {rowv}, 15, {R.VLANE}")
        a.i(f"v_lshlrev_b32_e32 {rowv}, 7, {rowv}")
        a.i(f"v_lshrrev_b32_e32 {R.VS[0]}, 4, {R.VLANE}")
        a.i(f"v_lshl_add_u32 {rowv}, {R.VS[0]}, 5, {rowv}")
        lane32 = w[0]  # loaded: row lane >> 2, columns 8 (lane & 3) ..+7: the push layout
        a.i(f"v_lshlrev_b32_e32 {lane32}, 5, {R.VLANE}")

        def last():
            bf = x.sub(0, 8)
            for i in range(8):
                a.i(f"v_cvt_pk_bf16_f32 {bf[i]}, {y[2 * i]}, {y[2 * i + 1]}")
            sy.push(BOX[self.dst], bf, inbox)

        sy.red(
            0, R.W, 8, y, x.sub(0, 32), last, self.site(2), st=(rowv, [0, 16, 64, 80]), ld=(lane32, [0, 16, 1024, 1040])
        )
        rf.free(inbox, src, w, x, y, va)
        self.hooks(a, sy, rf)  # preloads of later phases


PHASES = {5: Gemm32(5, "o_proj", "WO", "ATT", "AR1", "D2"), 10: Gemm32(10, "shared down", "SD", "MID", "AR2a", "D3")}
