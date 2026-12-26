# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""tail.py: P6 and P14, all-reduce sum, norms and residual of one row (DESIGN.md 6.7). CU r < M does row r, wave w columns 1024 w ..+1023.

  P6    br = ((p0 + p1) + p2) + p3 of AR1
  P14   sh = the same sum of AR2a, normed, x shared_out_norm;  br = (((sh + p0) + p1) + p2) + p3 of AR2b
  both  y = rc x_hidden + post_norm bc br / rms(br);  x' = bf16(y / rms(y) next_norm);  publish; then empty what was read

Register layout of a row: register 8 i + j of lane l = column 1024 w + 256 i + 8 l + j (i = 0..3), so 128 bits a lane are contiguous in every
format. Both rms come from one exchange of sums over the 8 waves. All sums have a fixed order: x_hidden has the same bits on the 4 GPUs.
Outputs: P6 XF and XF8, in the cut 1-6 x_bf16 instead; P14 x_bf16 and the taps."""

from . import lds as L
from . import regs as R
from .asm import S
from .boxes import BOX, KARG, LTAB
from .phase import Phase
from .sync import Op

T = R.T


# ---- pieces that P7 uses, too
def unpack(a, f, b):
    """f[2 k], f[2 k + 1] = F32 of the two BF16 in b[k]"""
    for k in range(b.n):
        a.i(f"v_lshlrev_b32_e32 {f[2 * k]}, 16, {b[k]}")
        a.i(f"v_and_b32_e32 {f[2 * k + 1]}, 0xffff0000, {b[k]}")


def add_bf(a, f, b):
    for k in range(b.n):
        a.i(f"v_fma_mix_f32_bf16 {f[2 * k]}, {b[k]}, 1.0, {f[2 * k]} op_sel_hi:[1,0,0]")
        a.i(f"v_fma_mix_f32_bf16 {f[2 * k + 1]}, {b[k]}, 1.0, {f[2 * k + 1]} op_sel:[1,0,0] op_sel_hi:[1,0,0]")


def pack(a, b, f):
    for k in range(b.n):
        a.i(f"v_cvt_pk_bf16_f32 {b[k]}, {f[2 * k]}, {f[2 * k + 1]}")


def pk(a, op, d, *src):
    """packed F32 operation on blocks; a source of 2 registers is used for every pair"""
    for i in range(0, d.n, 2):
        a.i(f"v_pk_{op}_f32 {d.sub(i, 2)}, " + ", ".join(str(s if s.n == 2 else s.sub(i, 2)) for s in src))


def dpp(op, d, x, y, mask):
    return f"v_{op}_dpp {d}, {x}, {y} row_xmask:{mask} row_mask:0xf bank_mask:0xf"


def col_addr(a, v, unit):
    """v = byte address of the lane's columns in a row of `unit` bytes a column"""
    a.i(f"v_lshlrev_b32_e32 {v}, {(8 * unit).bit_length() - 1}, {R.VLANE}")
    a.smul(T[0], R.W, 1024 * unit)
    a.i(f"v_add_nc_u32_e32 {v}, {T[0]}, {v}")


class Xf:
    """row C of XF in its x tile (one tile: C < 16), wave w: blocks 64 w ..+63"""

    def __init__(self, a, rf):
        self.rf, self.p, self.va = rf, rf.s(2, name="XF row"), rf.v(name="XF lanes")
        self.o = BOX["XF"].addr(a, self.p, block=(R.W, 64, 0))
        a.smul(T[0], R.C, 32)
        a.add64(self.p, self.p, T[0])
        a.i(f"v_lshrrev_b32_e32 {self.va}, 1, {R.VLANE}")
        a.i(f"v_and_b32_e32 {R.VS[0]}, 1, {R.VLANE}")
        a.i(f"v_lshlrev_b32_e32 {self.va}, 9, {self.va}")
        a.i(f"v_lshl_add_u32 {self.va}, {R.VS[0]}, 4, {self.va}")

    def free(self):
        self.rf.free(self.p, self.va)


class Xf8:
    """row C of XF8 (MXFP8 of x', wave w: slices 2 w, 2 w + 1): codes E4M3, one E8M0 scale a block of 32 columns = ceil_pow2(max / 448),
    the rule of k_cb_quant_mxfp8_bf16_ergo"""

    def __init__(self, a, rf):
        box = BOX["XF8"]
        self.rf, self.p = rf, rf.s(2, name="XF8 row")
        self.o = box.addr(a, self.p, h=(R.W, 2, 0), row=R.C)
        self.va = rf.v(3, name="XF8: 8 l, 4 (l >> 4), 8 (l >> 2 & 3)")
        a.i(f"v_lshlrev_b32_e32 {self.va[0]}, 3, {R.VLANE}")
        a.i(f"v_lshrrev_b32_e32 {self.va[1]}, 4, {R.VLANE}")
        a.i(f"v_lshlrev_b32_e32 {self.va[1]}, 2, {self.va[1]}")
        a.i(f"v_and_b32_e32 {self.va[2]}, 12, {R.VLANE}")
        a.i(f"v_lshlrev_b32_e32 {self.va[2]}, 1, {self.va[2]}")

    def at(self, i):
        return self.o + (i >> 1) * BOX["XF8"].stride["h"], i & 1

    def publish(self, a, f):
        """f: 32 registers, F32 values of the BF16 row; destroyed"""
        rf = self.rf
        e, m, q = rf.v(4, name="scale"), rf.v(2, 2, "factor"), rf.v(8, 2, "codes")
        four = range(4)
        x = [f.sub(8 * i, 8) for i in four]
        for j in (0, 3, 5):
            for i in four:
                a.i(
                    f"v_max3_num_f32 {e[i]}, {f'|{x[i][0]}|, |{x[i][1]}|, |{x[i][2]}|' if j == 0 else f'{e[i]}, |{x[i][j]}|, |{x[i][j + 1]}|'}"
                )
        for i in four:
            a.i(f"v_max_num_f32_e64 {e[i]}, {e[i]}, |{x[i][7]}|")
        for mask in (1, 2):
            for i in four:
                a.i(dpp("max_num_f32", e[i], e[i], e[i], mask))
        for i in four:
            a.i(f"v_mul_f32_e32 {e[i]}, 0x3b124925, {e[i]}")  # / 448
        for i in four:
            a.i(f"v_add_nc_u32_e32 {e[i]}, 0x7fffff, {e[i]}")  # round the exponent up
        for i in four:
            a.i(f"v_lshrrev_b32_e32 {e[i]}, 23, {e[i]}")
        for i in four:
            a.i(f"v_min_u32_e32 {e[i]}, 0xfe, {e[i]}")
        for i in four:
            a.i(f"v_max_u32_e32 {e[i]}, 1, {e[i]}")
        for i in four:
            a.i(f"v_lshlrev_b32_e32 {m[0]}, 23, {e[i]}")
            a.i(f"v_sub_nc_u32_e32 {m[0]}, 0x7f000000, {m[0]}")  # 2^(127 - e)
            a.i(f"v_mov_b32_e32 {m[1]}, {m[0]}")
            pk(a, "mul", x[i], x[i], m)
            a.i(f"v_cvt_scalef32_pk8_fp8_f32 {q.sub(2 * i, 2)}, {x[i]}, 1.0")
        for i in four:
            a.i(f"v_lshlrev_b32_e32 {e[i]}, {self.va[2]}, {e[i]}")
        for mask in (4, 8):  # 4 blocks of 32 columns -> one dword
            for i in four:
                a.i(dpp("or_b32", e[i], e[i], e[i], mask))
        for i in four:
            o, half = self.at(i)
            a.store(self.va[0], q.sub(2 * i, 2), self.p, o + 256 * half, "DEV")
        a.exec_(0x00010001)
        for i in four:
            o, half = self.at(i)
            a.store(self.va[1], e[i], self.p, o + 512 + 8 * half, "DEV")
        a.exec_(-1)
        rf.free(e, m, q)

    def reset(self, a, ones):
        for i in range(4):
            o, half = self.at(i)
            a.store(self.va[0], ones.sub(0, 2), self.p, o + 256 * half, "DEV")
        a.exec_(0x00010001)
        for i in range(4):
            o, half = self.at(i)
            a.store(self.va[1], ones[0], self.p, o + 512 + 8 * half, "DEV")
        a.exec_(-1)

    def free(self):
        self.rf.free(self.p, self.va)


# ---- the phases
class Tail(Phase):
    waves = "C"

    def __init__(self, num, name, inboxes, fields, base, under):
        self.num, self.name, self.boxes, self.prefetch_under = num, name, inboxes, under
        self.fields, self.base = fields, base  # descriptor fields of the norm vectors; the scalar load that covers them
        self.needs = inboxes
        self.key = f"P{num} vectors"

    @property
    def gives(self):
        return ("XF", "XF8") if self.num == 6 else ()

    @property
    def row_major(self):
        """x' goes to x_bf16: P14, and P6 when today's kernels do the FFN half"""
        return self.num == 14 or self.cfg.cut == "A"

    # ---- everything that does not depend on the partials
    def prefetch(self, a, sy, rf, under):
        skip = a.newlabel("tp")
        a.i(f"s_cmp_ge_u32 {R.C}, {R.M}")
        a.br("scc1", skip)
        got = self.vectors(a, sy, rf)
        a.label(skip)
        rf.hold(self.key, *got)

    def vectors(self, a, sy, rf):
        n = 8 if self.base[1] == 8 else 16
        ptr = rf.s(n, name="norm pointers")
        xh, mine, xb = rf.s(2, name="x_hidden row"), rf.s(2, name="own inbox"), rf.s(2, name="x_bf16 row")
        q = S(T[0], 2)
        sy.ltab(ptr, self.base[0])
        sy.karg(xh, "x_hidden")
        sy.karg(xb, "x_bf16")
        a.smul(T[2], R.RANK, 8)
        a.add64(q, R.KARG, T[2])
        a.s_load(mine, q, KARG["inbox"])
        va = rf.v(name="F32 columns")
        a.wait0("km")
        col_addr(a, va, 4)
        a.smul(T[0], R.C, 32768)
        a.add64(xh, xh, T[0])
        a.smul(T[0], R.C, 16384)
        a.add64(xb, xb, T[0])
        # bc and rc last and side by side: they make room for the inbox pieces
        order = [f for f in ("post", "x", "next", "shared") if f == "x" or f in self.fields] + ["bc", "rc"]
        vec = {f: rf.v(32, 2, f) for f in order}
        for f in order:
            if f == "x":
                p, scope = xh, "DEV"  # P14: this wave wrote it in P6
            else:
                k = (LTAB[self.fields[f]] - LTAB[self.base[0]]) // 4
                p, scope = ptr.sub(k, 2), ""
            for i in range(4):
                for h in range(2):
                    a.load(vec[f].sub(8 * i + 4 * h, 4), va, p, 1024 * i + 16 * h, self.key, scope)
        rf.free(ptr)
        return (xh, mine, xb, va, *(vec[f] for f in order))

    # ---- sums
    def dots(self, a, terms):
        """terms: (accumulator pair, x, y): pair += x y over the 16 pairs of registers"""
        for i in range(0, 32, 2):
            for acc, x, y in terms:
                if i == 0:
                    a.i(f"v_pk_mul_f32 {acc}, {x.sub(0, 2)}, {y.sub(0, 2)}")
                else:
                    a.i(f"v_pk_fma_f32 {acc}, {x.sub(i, 2)}, {y.sub(i, 2)}, {acc}")

    def exchange(self, a, sy, s, n, area, site):
        """the first n of the 4 registers s := their sum over all lanes and the 8 waves, the same bits in every lane"""
        regs = [s[i] for i in range(n)]
        for mask in (1, 2, 4, 8):
            for r in regs:
                a.i(dpp("add_f32", r, r, r, mask))
        a.smov(T[0], 0x76543210)
        a.smov(T[1], 0xFEDCBA98)
        for i, r in enumerate(regs):
            a.i(f"v_permlanex16_b32 {R.VS[i]}, {r}, {T[0]}, {T[1]}")
        for i, r in enumerate(regs):
            a.i(f"v_add_f32_e32 {r}, {R.VS[i]}, {r}")
        at = L.TSUM + 128 * area
        a.exec_(1)
        a.ds_store(self.rec[0], s, at)
        a.exec_(-1)
        sy.arrive("TSUMCNT")
        sy.await_all("TSUMCNT", site)
        a.ds_load(s, self.rec[1], at, "sums")
        a.dneed("sums")
        for mask in (1, 2, 4):
            for r in regs:
                a.i(dpp("add_f32", r, r, r, mask))

    @staticmethod
    def rsq(a, d, s):
        """d = rsqrt(s / 8192 + 1e-12)"""
        a.i(f"v_mul_f32_e32 {d}, 0x39000000, {s}")
        a.i(f"v_add_f32_e32 {d}, 0x2b8cbccc, {d}")
        a.i(f"v_rsq_f32_e32 {d}, {d}")

    # ----
    def run(self, a, sy, rf):
        p14 = self.num == 14
        self.hooks(a, sy, rf)  # preloads of later phases that fit under this wait; for all CUs
        got = rf.claim(self.key)
        skip = a.newlabel("tl")
        a.i(f"s_cmp_ge_u32 {R.C}, {R.M}")
        a.br("scc1", skip)
        if got is None:
            got = self.vectors(a, sy, rf)
        xh, mine, xb, va32 = got[:4]
        post, x, nw, *sh_norm, bc, rc = got[4:]
        a.c("addresses, all under the wait")
        ptr = []
        for n in self.boxes:  # [source g][stripe 32 w + 8 i + (l >> 2)] row C, 16 (l & 3)
            p = rf.s(2, name=n)
            o = BOX[n].addr(a, p, base=mine, par=R.PAR, c=(R.W, 32, 0))
            a.smul(T[0], R.C, 64)
            a.add64(p, p, T[0])
            ptr.append((p, o))
        va_in, self.rec, va_x = rf.v(name="inbox lanes"), rf.v(2, name="sum records"), rf.v(name="x' lanes")
        a.i(f"v_lshrrev_b32_e32 {va_in}, 2, {R.VLANE}")
        a.i(f"v_and_b32_e32 {R.VS[0]}, 3, {R.VLANE}")
        a.i(f"v_lshlrev_b32_e32 {va_in}, {BOX[self.boxes[0]].stride['c'].bit_length() - 1}, {va_in}")
        a.i(f"v_lshl_add_u32 {va_in}, {R.VS[0]}, 4, {va_in}")
        a.i(f"s_lshl_b32 {T[0]}, {R.W}, 4")
        a.i(f"v_mov_b32_e32 {self.rec[0]}, {T[0]}")
        a.i(f"v_and_b32_e32 {self.rec[1]}, 7, {R.VLANE}")
        a.i(f"v_lshlrev_b32_e32 {self.rec[1]}, 4, {self.rec[1]}")
        xf, xf8 = (Xf(a, rf), Xf8(a, rf)) if not self.row_major else (None, None)
        if self.row_major:
            col_addr(a, va_x, 2)

        a.need(self.key)
        pb, rr = post, x
        pk(a, "mul", pb, post, bc)
        pk(a, "mul", rr, rc, x)
        rf.free(bc, rc)
        inb = rf.v(64, 2, "inbox pieces")
        acc = rf.v(8, 2, "pairs of partial sums S0..S3")
        s, k = rf.v(4, 2, "S0..S3"), rf.v(4, 2, "1 / rms, twice each")
        br = rf.v(32, 2, "br")
        self.dots(a, [(acc.sub(2, 2), rr, rr)])
        src = lambda g: inb.sub(16 * g, 16)
        ops = lambda b: [
            Op(
                inb.sub(16 * g + 4 * i, 4),
                va_in,
                ptr[b][0],
                ptr[b][1] + g * BOX[self.boxes[b]].stride["src"] + 8 * i * BOX[self.boxes[b]].stride["c"],
                "SYS",
            )
            for g in range(4)
            for i in range(4)
        ]
        if p14:
            a.c("shared expert: sum, norm")
            sy.poll(ops(0), self.site(1))
            unpack(a, br, src(0))
            for g in range(1, 4):
                add_bf(a, br, src(g))
            self.dots(a, [(acc.sub(0, 2), br, br)])
            a.i(f"v_add_f32_e32 {s[0]}, {acc[0]}, {acc[1]}")
            self.exchange(a, sy, s, 1, 0, self.site(2))
            self.rsq(a, k[0], s[0])
            a.i(f"v_mov_b32_e32 {k[1]}, {k[0]}")
            pk(a, "mul", br, br, k.sub(0, 2))
            pk(a, "mul", br, br, sh_norm[0])
        a.c("sum of the 4 partials")
        sy.poll(ops(len(ptr) - 1), self.site(3))
        if not p14:
            unpack(a, br, src(0))
        for g in range(0 if p14 else 1, 4):
            add_bf(a, br, src(g))
        q = pb
        pk(a, "mul", q, pb, br)
        self.dots(a, [(acc.sub(0, 2), br, br), (acc.sub(4, 2), rr, q), (acc.sub(6, 2), q, q)])
        for i in range(4):
            a.i(f"v_add_f32_e32 {s[i]}, {acc[2 * i]}, {acc[2 * i + 1]}")
        self.exchange(a, sy, s, 4, 1 if p14 else 0, self.site(4))
        self.rsq(a, k[0], s[0])
        a.i(f"v_add_f32_e32 {s[2]}, {s[2]}, {s[2]}")  # |y|^2 = S1 + inv (2 S2 + inv S3)
        a.i(f"v_fma_f32 {s[2]}, {k[0]}, {s[3]}, {s[2]}")
        a.i(f"v_fma_f32 {s[1]}, {k[0]}, {s[2]}, {s[1]}")
        self.rsq(a, k[2], s[1])
        a.i(f"v_mov_b32_e32 {k[1]}, {k[0]}")
        a.i(f"v_mov_b32_e32 {k[3]}, {k[2]}")
        y, z, bf = rr, br, inb.sub(0, 16)
        pk(a, "fma", y, q, k.sub(0, 2), rr)
        pk(a, "mul", z, y, k.sub(2, 2))
        pk(a, "mul", z, z, nw)
        pack(a, bf, z)
        a.c("publish x' first")
        a.i("s_wait_storecnt 24")  # never more than 62 stores open; those of earlier phases are long done
        for i in range(4):
            if self.row_major:
                a.store(va_x, bf.sub(4 * i, 4), xb, 512 * i, "DEV")
            else:
                a.store(xf.va, bf.sub(4 * i, 4), xf.p, xf.o + 16 * 512 * i, "DEV")
        if not self.row_major:
            unpack(a, z, bf)
            xf8.publish(a, z)
        for i in range(4):
            for h in range(2):
                a.store(va32, y.sub(8 * i + 4 * h, 4), xh, 1024 * i + 16 * h, "DEV")
        if p14:
            self.tap(a, sy, rf, y, inb.sub(16, 16), va_x)
        rf.free(br)
        if p14:
            xf, xf8 = Xf(a, rf), Xf8(a, rf)
        a.c("empty what this row has read")
        if p14:
            a.i("s_wait_storecnt 8")  # 44 stores follow, then 8 of PX
        ones = R.VS
        for v in ones:
            a.i(f"v_mov_b32_e32 {v}, -1")
        for (p, o), n in zip(ptr, self.boxes):
            for g in range(4):
                for i in range(4):
                    a.store(va_in, ones, p, o + g * BOX[n].stride["src"] + 8 * i * BOX[n].stride["c"], "DEV")
        if p14:
            if self.build.cfg.phases[0] <= 6:  # without phases 1-6 nobody writes XF
                for i in range(4):
                    a.store(xf.va, ones, xf.p, xf.o + 16 * 512 * i, "DEV")
            xf8.reset(a, ones)
        a.label(skip)
        for b in filter(None, (xf, xf8)):
            b.free()
        rf.free(xh, mine, xb, va32, post, x, nw, *sh_norm, *(p for p, _ in ptr), va_in, self.rec, va_x, inb, acc, s, k)

    def tap(self, a, sy, rf, y, bf, va):
        """layers with a tap: bf16(y) -> taps + 81920 row + 16384 tap"""
        no, p, t = a.newlabel("tt"), rf.s(2, name="taps"), rf.s(name="tap")
        sy.karg(p, "taps")
        sy.ltab(t, "tap")
        a.wait0("km")
        a.i(f"s_cmp_eq_u32 {t}, -1")
        a.br("scc1", no)
        a.i(f"s_or_b32 {T[0]}, {p[0]}, {p[1]}")
        a.i(f"s_cmp_eq_u32 {T[0]}, 0")
        a.br("scc1", no)
        a.smul(T[0], R.C, 81920)
        a.add64(p, p, T[0])
        a.smul(T[0], t, 16384)
        a.add64(p, p, T[0])
        pack(a, bf, y)
        for i in range(4):
            a.store(va, bf.sub(4 * i, 4), p, 512 * i, "DEV")
        a.label(no)
        rf.free(p, t)


PHASES = {
    6: Tail(
        6,
        "tail 1",
        ("AR1",),
        dict(post="post_attn_norm", bc="attn_res_bc", rc="attn_res_rc", next="ffn_norm"),  # noqa: C408
        ("post_attn_norm", 8),
        5,
    ),
    14: Tail(
        14,
        "tail 2",
        ("AR2a", "AR2b"),
        dict(post="post_ffn_norm", bc="ffn_res_bc", rc="ffn_res_rc", next="next_norm", shared="shared_out_norm"),  # noqa: C408
        ("exp_out_norm", 16),
        13,
    ),
}
