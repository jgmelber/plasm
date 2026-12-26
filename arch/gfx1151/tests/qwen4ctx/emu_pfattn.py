# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""emu_pfattn.py - run pf_qsa_fattn.s (engines/qwen4ctx/gen_pf_qsa_fattn.py) in the CPU emulator
(engines/qwen4ctx/pf_gemm/gen/pfemu.py, with WMMA rounding toward zero as gfx1151 does) on chosen workgroups and compare every output of those workgroups with a
float64 reference of the qwen4_ctx.inc cell rule. CPU only (no GPU); slow (pure Python WMMA), so cases are small.

Usage: emu_pfattn.py <pf_qsa_fattn.s> [--plant] [--rev] [r0:nrows:wg[,wg...] ...]
  --plant  mutate the kernel text (one row-mask bit test) and require every case to FAIL
  --rev    run the waves of each workgroup in reverse order between barriers (exposes missing barriers)
Checks per case: the emulator's rules (pending loads, LDS before barriers, WMMA hazards, bounds) and
max |out - ref| <= 2e-6 * max|ref| + 1e-7 over the rows and heads of the chosen workgroups.
"""

import math
import os
import random
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "engines", "qwen4ctx", "pf_gemm", "gen"))
import pfemu


class Emu(pfemu.Emu):
    """pfemu plus the few scalar ops this kernel uses that pfemu does not model."""

    def salu(self, w, mn, ops, mods):
        if mn == "s_bcnt1_i32_b32":
            r = bin(w.sget(ops[1])).count("1")  # noqa: FURB161
            w.scc = int(r != 0)
            w.sset(ops[0], r)
            return None
        return super().salu(w, mn, ops, mods)

    def valu(self, w, mn, ops, mods):
        if mn == "v_fma_mix_f32":
            # D = fma(A, B, C); operand k is the f16 low half when op_sel_hi[k] (op_sel all 0 here)
            hi = [int(x) for x in mods.get("op_sel_hi", "[0,0,0]").strip("[]").split(",")]
            src = []
            for k, op in enumerate(ops[1:4]):
                vals = w.vread(op)
                src.append([pfemu.h2f(x) if hi[k] else pfemu.b2f(x) for x in vals])
            res = [pfemu.f2b(pfemu.rf(src[0][l] * src[1][l] + src[2][l])) for l in range(32)]
            w.vwrite(ops[0], res)
            w.valu_since_wmma = True
            self._valu_done(w, mn, ops[0])
            return None
        return super().valu(w, mn, ops, mods)

    def wmma(self, w, base, ops, mods):
        # gfx1151 WMMA f32 accumulation truncates (round toward zero; measured): exact sum, then RTZ
        rne = pfemu.rf
        pfemu.rf = rtz
        try:
            return super().wmma(w, base, ops, mods)
        finally:
            pfemu.rf = rne


def rtz(x):
    f = pfemu.b2f(pfemu.f2b(x))
    if abs(f) > abs(x):
        b = pfemu.f2b(f)
        f = pfemu.b2f(b - 1)
    return f


def prep(text):
    """pfemu has no VOPD: run X then Y (valid here: no Y source is X's destination); -1.0 as a literal."""
    out = []
    for ln in text.split("\n"):
        code = ln.split("//")[0]
        if "::" in code:
            x, y = code.split("::")
            for part in (x, y):
                mn, rest = part.strip().split(None, 1)
                out.append("    " + mn.replace("v_dual_", "v_") + "_e32 " + rest.strip())
            continue
        out.append(ln.replace(", -1.0,", ", 0xbf800000,"))
    return "\n".join(out)


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def make_case(r0, nrows, seed):
    rng = random.Random(seed)
    npos = r0 + nrows + 4
    K = [f32(rng.uniform(-1, 1)) for _ in range(npos * 512)]
    Vv = [f32(rng.uniform(-1, 1)) for _ in range(npos * 512)]
    Q = [f32(rng.uniform(-4, 4)) for _ in range(nrows * 4096)]
    G = [f32(rng.uniform(-3, 3)) for _ in range(nrows * 4096)]
    sel = [0xFFFFFFFF] * (nrows * 1024)
    base = [rng.uniform(-1, 1) for _ in range((r0 + nrows) // 4 + 2)]
    for b in range(nrows):
        r = r0 + b
        nv = (r + 1) >> 2
        if nv <= 512:
            continue
        sc = sorted(range(nv), key=lambda j: -(base[j] + 0.3 * rng.uniform(-1, 1)))
        ids = sorted(sc[:512])
        sel[b * 1024 : b * 1024 + 4] = [512, nv, 2, 0]
        sel[b * 1024 + 4 : b * 1024 + 516] = ids
    return K, Vv, Q, G, sel


def cells_of(r, sel, b):
    nv = (r + 1) >> 2
    if nv <= 512:
        return list(range(r + 1))
    c = [4 * sel[b * 1024 + 4 + i] + q for i in range(512) for q in range(4)]
    return c + [4 * nv + i for i in range((r + 1) & 3)]


def ref_row(K, Vv, Q, G, sel, r0, b, h, scale):
    r = r0 + b
    g = h // 8
    q = Q[(b * 16 + h) * 256 : (b * 16 + h + 1) * 256]
    cs = cells_of(r, sel, b)
    sc = []
    for c in cs:
        k = K[c * 512 + g * 256 : c * 512 + g * 256 + 256]
        sc.append(sum(a * bb for a, bb in zip(q, k)) * scale)
    m = max(sc)
    p = [math.exp(s - m) for s in sc]
    L = sum(p)
    out = []
    for d in range(256):
        o = sum(pi * Vv[c * 512 + g * 256 + d] for pi, c in zip(p, cs)) / L
        gt = G[(b * 16 + h) * 256 + d]
        out.append(o / (1 + math.exp(-gt)))
    return out


def run_case(text, r0, nrows, wgs, order, seed):
    K, Vv, Q, G, sel = make_case(r0, nrows, seed)
    mem = pfemu.Mem()
    pk = lambda xs: struct.pack("<%df" % len(xs), *xs)
    qa, ka, va = mem.alloc(pk(Q), "Q"), mem.alloc(pk(K), "K"), mem.alloc(pk(Vv), "V")
    sa = mem.alloc(struct.pack("<%dI" % len(sel), *sel), "sel")
    oa = mem.alloc(b"\xff" * (nrows * 4096 * 4), "out")
    ga = mem.alloc(pk(G), "gate")
    scale = 0.0625
    nblk = (r0 + nrows + 3) // 4
    ksa = mem.alloc(b"\xff" * (nblk * 8192), "KS")
    vsa = mem.alloc(b"\xff" * (nblk * 8192), "VS")
    emu = Emu(text, mem)
    # mode 1: K/V -> f16 hi/lo for every block, then the attention of the chosen workgroups
    emu.dispatch(struct.pack("<4Q16xIII", ksa, ka, va, vsa, 0, nblk, 0) + struct.pack("<I", 1), 128, range(nblk))
    karg = struct.pack("<6QIIfI", qa, ksa, vsa, sa, oa, ga, r0, nrows, scale, 0)
    emu.dispatch(karg, 128, wgs, order=order)
    out = struct.unpack("<%df" % (nrows * 4096), bytes(mem.region(oa)))
    amax = err = 0.0
    bad_unwritten = 0
    for wg in wgs:
        Gi, g = wg >> 1, wg & 1
        for b in range(2 * Gi, min(2 * Gi + 2, nrows)):
            for h in range(8 * g, 8 * g + 8):
                ref = ref_row(K, Vv, Q, G, sel, r0, b, h, scale)
                got = out[(b * 16 + h) * 256 : (b * 16 + h + 1) * 256]
                for x, y in zip(got, ref):
                    if not math.isfinite(x):
                        bad_unwritten += 1
                        continue
                    amax = max(amax, abs(y))
                    err = max(err, abs(x - y))
    tol = 2e-6 * amax + 1e-7
    ok = not bad_unwritten and err <= tol
    return ok, "r0=%d nrows=%d wgs=%s: max|ref| %.3g err %.3g (tol %.3g) unwritten %d wmma %d ins %d" % (
        r0,
        nrows,
        wgs,
        amax,
        err,
        tol,
        bad_unwritten,
        emu.stats["wmma"],
        emu.stats["ins"],
    )


def main():
    args = sys.argv[1:]
    src = args.pop(0)
    plant = "--plant" in args
    order = "rev" if "--rev" in args else "fwd"
    cases = [a for a in args if not a.startswith("--")] or ["0:8:0,3", "5:7:1,6", "2046:6:0,3"]
    text = prep(open(src).read())  # noqa: SIM115
    if plant:
        # every row-mask bit test (v_and of the entry with the row bit, compared with 0) passes: rows attend to
        # the whole union (a capped-union shortcut)
        import re

        text, n = re.subn(r"(v_cmp_ne_u32_e(?:32|64) (?:vcc_lo|s\d+)), 0, (v248)", r"\1, -1, \2", text)
        assert n >= 2, n
    fails = 0
    for i, c in enumerate(cases):
        r0, nrows, w = c.split(":")
        wgs = [int(x) for x in w.split(",")]
        try:
            ok, msg = run_case(text, int(r0), int(nrows), wgs, order, 11 + i)
        except pfemu.EmuError as ex:
            ok, msg = False, "%s: EmuError %s" % (c, ex)
        print(("PASS " if ok else "FAIL ") + msg, flush=True)
        fails += not ok
    if plant:
        print("PLANTS CAUGHT" if fails == len(cases) else "PLANT MISSED")
        return 0 if fails == len(cases) else 1
    print("EMU PFATTN PASS" if not fails else "EMU PFATTN FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
