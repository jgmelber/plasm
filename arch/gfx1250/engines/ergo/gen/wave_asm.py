# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""wave_asm.py: the Asm class of gen_dsp_attn_bf16.py with loads that overwrite registers of earlier VALU instructions."""

from gen_dsp_attn_bf16 import Asm, V


class WaveAsm(Asm):
    def __init__(self):
        super().__init__()
        self.lq, self.dq, self.last = [], [], {}
        self.va = {}  # address register -> (queue, tag) of the last load that reads it

    def valu(self, line, dst, src, ab=None, c=()):
        super().valu(line, dst, src, ab, c)
        for r in (*dst, *src):  # by number in its bank: g1250_alu_hazards.py does not tell the banks apart
            self.last[r & 255] = self.nv - 1

    def settle(self, dst, src):
        """memory instruction that overwrites registers dst and reads src: the VALU instructions that use them must be done"""
        ages = [self.nv - self.last[r & 255] - 1 for r in dst if r & 255 in self.last]
        ages += [self.nv - self.wr[r] - 1 for r in src if r in self.wr]
        ages = [k for k in ages if k <= 14]
        if ages:
            k = min(ages)
            self.s(f"G1250_S_WAIT_ALU 0x{0x0F9F | (k << 12):04x}")
            self.wr = {r: n for r, n in self.wr.items() if self.nv - n - 1 < k}
            self.last = {r: n for r, n in self.last.items() if self.nv - n - 1 < k}

    def load(self, vd, va, sb, off, tag, tr=False, n=4):
        """global load of n registers a lane"""
        vd, va = V(vd), V(va)
        self.bank(vd, va)
        self.settle(range(vd, vd + n), [va])
        op = (
            "G1250_ENC_VGLOBAL 0x57, {}, {}, 0, {}, {}, 0"
            if tr
            else f"G1250_GLOBAL_LOAD_B{32 * n} {{}}, {{}}, {{}}, {{}}"
        )
        self.s(op.format(vd & 255, va & 255, sb, off) + (", M_SCOPE_DEV" if tag[0] == "part" else ""))
        self.lq.append(tag)
        self.va[int(va)] = (self.lq, tag)
        self.rd[va] = "load"

    def lds(self, vd, va, off, tag):
        """LDS load of 4 registers a lane"""
        if len(self.dq) >= 60:
            self.s("R4_S_WAIT_DSCNT 50")
            self.done(self.dq, len(self.dq) - 50)
        vd, va = V(vd), V(va)
        self.bank(vd, va)
        self.settle(range(vd, vd + 4), [va])
        self.s(f"R4_DS_LOAD_B128 {vd & 255}, {va & 255}, {off}")
        self.dq.append(tag)
        self.va[int(va)] = (self.dq, tag)
        self.rd[va] = "ds"

    def done(self, q, n):
        """the first n loads of a queue have returned: their address registers are free"""
        gone = q[:n]
        del q[:n]
        for r, (p, tag) in list(self.va.items()):
            if p is q and tag in gone and tag not in q:
                del self.va[r]
                self.rd.pop(r, None)

    def dneed(self, tag):
        if tag in self.dq:
            i = len(self.dq) - 1 - self.dq[::-1].index(tag)
            self.s(f"R4_S_WAIT_DSCNT {len(self.dq) - i - 1}")
            self.done(self.dq, i + 1)

    def need(self, tag):
        """global loads return in order; 62 is the longest wait, the counter's largest value (63) waits for nothing"""
        if tag in self.lq:
            i = len(self.lq) - 1 - self.lq[::-1].index(tag)
            self.s(f"R4_S_WAIT_LOADCNT {min(62, len(self.lq) - i - 1)}")
            self.done(self.lq, i + 1)

    def mul(self, vd, va, vb, acc):
        vd, va, vb = V(vd), V(va), V(vb)
        self.bank(vd, va, vb, vd if acc else None)
        w1 = 0x18000000 | ((256 + (vd & 255) if acc else 0x80) << 18) | ((256 + (vb & 255)) << 9) | (256 + (va & 255))
        src = [*range(va, va + 8), *range(vb, vb + 8)]
        self.valu(
            f"dd 0x{0xCC620000 | (vd & 255):08x}, 0x{w1:08x}   ; v_wmma_f32_16x16x32_bf16",
            range(vd, vd + 8),
            src + (list(range(vd, vd + 8)) if acc else []),
            ab=src,
        )

    def add64(self, d, x, b32):
        self.s(f"R4_S_ADD_CO_U32 {d}, {x}, {b32}")
        self.s(f"R4_S_ADD_CO_CI_U32 {d + 1}, {x + 1}, R_IMM(0)")
