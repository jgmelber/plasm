#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""test_rope_cpu.py - CPU-side tests for k_qsa_qk_rope / k_qsa_iprep (no GPU; stdlib only).

1. qsa_rope_tab.inc holds exactly the frequencies of qsa_common.FREQ (gen_rope_tab.py output).
2. Rope angle error, cos/sin vs math.cos/sin of llama.cpp's f32 angle, max over i = 0..31 and positions near
   2K, 16K, 128K, 1M: (a) the kernels' f64 fract reduction (f32 turns, then exact cos/sin) must stay within
   the derived bound 2*pi*2^-25 + 2*pi*theta_max*2^-52 = 1.9e-7; (b) Plasm's k_qk_norm_rope method (exp2
   frequency, f32 angle, f32 turns) is reported for comparison.
3. Pooling rule: the kernel's control flow (which rows pool, LDS vs IK members) against llama's rule (block j
   is pooled when cell 4j+3 is written, from the raw keys of cells 4j..4j+3), p0 % 4 = 0..3, nrows 1..8.
4. The scalar divisions by 18 and 5 in the kernels are exact over their ranges.
5. check_rope.py on synthetic dumps whose outputs come from the f32 emulation of the kernels (emu_*): every
   case passes, every planted corruption is caught, and two wrong kernels (Plasm's f32-turns rope at large
   positions; pooling that reads the launch's own IK rows from global memory) are rejected."""

import math
import os
import random
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import functools
import operator
from pathlib import Path

import ref_rope
from qsa_common import FREQ, f16, f32, f32_bits, theta

FAILS = []


def ok(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


# ---------- 1. table ----------
def test_table():
    tab = Path(os.path.join(HERE, "..", "..", "engines", "qwen4ctx", "qsa_rope_tab.inc")).read_text().split("\n")
    vals = [int(l.split()[1], 16) for l in tab if l.strip().startswith(".long")]
    ok(vals == [f32_bits(v) for v in FREQ] and len(vals) == 32, "qsa_rope_tab.inc == FREQ (32 entries)")


# ---------- 2. rope angle error ----------
INV2PI32 = struct.unpack("<f", struct.pack("<I", 0x3E22F983))[0]
LOG2T = struct.unpack("<f", struct.pack("<I", 0x41BA0727))[0]


def cs_ours(p, i):
    t = theta(p, i) * ref_rope.INV2PI64
    r = f32(t - math.floor(t))
    return math.cos(2 * math.pi * r), math.sin(2 * math.pi * r)


def cs_plasm(p, i):
    e = f32(2.0 ** f32(f32(f32(i) * -0.03125) * LOG2T))  # v_exp_f32 taken as exact
    ang = f32(e * f32(p))
    turns = f32(ang * INV2PI32)
    fr = turns - math.floor(turns)
    return math.cos(2 * math.pi * fr), math.sin(2 * math.pi * fr)


def test_rope_error():
    rnd = random.Random(1)
    bound = 2 * math.pi * 2**-25 + 2 * math.pi * 1.05e6 * 2**-52
    print("    context   ours max|dcos|,|dsin|   Plasm f32-turns max|dcos|,|dsin|")
    for n in (2048, 16384, 131072, 1048576):
        ps = list(range(n - 512, n)) + [rnd.randrange(n) for _ in range(1500)]
        eo = ep = 0.0
        for p in ps:
            for i in range(32):
                t = theta(p, i)
                c, s = math.cos(t), math.sin(t)
                a, b = cs_ours(p, i)
                eo = max(eo, abs(a - c), abs(b - s))
                a, b = cs_plasm(p, i)
                ep = max(ep, abs(a - c), abs(b - s))
        print(f"    {n:8d}   {eo:.3e}               {ep:.3e}")
        ok(eo <= bound, f"ours within {bound:.3e} at {n}")


# ---------- 3. pooling rule ----------
def kernel_pool_plan(p0, nrows):
    """the kernel's phase B: wave w = row w pools when (p0+w) & 3 == 3; members from LDS row m-p0 if m >= p0"""
    plan = {}
    for w in range(8):
        if w >= nrows:
            continue
        p = p0 + w
        if (p & 3) != 3:
            continue
        j = p >> 2
        plan[j] = [("lds", m - p0) if m >= p0 else ("ik", m) for m in range(4 * j, 4 * j + 4)]
    return plan


def test_pool_rule():
    good = True
    for base in (0, 1000, 1048568):
        for r4 in range(4):
            p0 = base + r4
            for nrows in range(1, 9):
                plan = kernel_pool_plan(p0, nrows)
                want = {j for j in range((p0 + nrows) // 4 + 1) if p0 <= 4 * j + 3 < p0 + nrows}
                if set(plan) != want:
                    good = False
                for j, mem in plan.items():
                    for kind, v in mem:
                        if kind == "lds" and not (0 <= v < nrows):
                            good = False
                        if kind == "ik" and not (max(0, p0 - 3) <= v < p0):
                            good = False
    ok(good, "pooled blocks == {j: p0 <= 4j+3 < p0+nrows}; LDS rows in [0,nrows); IK reads in [p0-3, p0)")
    # values: emulated kernel vs the llama-order reference, and a wrong kernel that pools at p % 4 == 0
    rnd = random.Random(2)
    good = True
    caught_any = False
    for p0 in (0, 1, 2, 3, 1001):
        for nrows in (1, 3, 5, 8):
            iqk = [rnd.uniform(-3, 3) for _ in range(nrows * 640)]
            iqn = [rnd.uniform(0.5, 1.5) for _ in range(128)]
            ikn = [rnd.uniform(0.5, 1.5) for _ in range(128)]
            prev = {p: [f16(rnd.uniform(-3, 3)) for _ in range(128)] for p in range(max(0, p0 - 3), p0)}
            _, _, ipr = ref_rope.ref_iprep(iqk, iqn, ikn, prev, p0, nrows)
            _, _, ipe = ref_rope.emu_iprep(iqk, iqn, ikn, prev, p0, nrows)
            if set(ipr) != set(ipe):
                good = False
            for j in ipr:
                for a, b in zip(ipr[j][1], ipe[j]):
                    ha, hb = struct.unpack("<H", struct.pack("<e", a))[0], struct.unpack("<H", struct.pack("<e", b))[0]
                    if abs(ha - hb) > 1:
                        good = False
            wrong = {j for j in range((p0 + nrows) // 4 + 1) if p0 <= 4 * j < p0 + nrows}
            if wrong != set(ipr):
                caught_any = True
    ok(good, "emulated iprep pooled keys == float64 reference within 1 f16 ulp, same blocks")
    ok(caught_any, "planted: pooling on (pos & 3) == 0 gives a different block set in some case")


# ---------- 4. divisions ----------
def test_div():
    ok(all((w * 3641) >> 16 == w // 18 for w in range(8 * 18)), "wg / 18 == (wg*3641)>>16 for wg < 144")
    ok(all((t * 13108) >> 16 == t // 5 for t in range(8 * 5 + 8)), "task / 5 == (task*13108)>>16 for task < 48")


# ---------- 5. checker on synthetic dumps ----------
def sec(f, name, data):
    f.write(struct.pack("<I", len(name)) + name.encode() + struct.pack("<Q", len(data)) + data)


def fbytes(v):
    return struct.pack("<%df" % len(v), *v)


def hbytes(v):
    return struct.pack("<%dH" % len(v), *v)


def synth_dump(path, p0, nrows, trig=False, variant=None, seed=3):
    rnd = random.Random(seed * 1000003 + p0 * 11 + nrows)
    f32r = lambda lo, hi: f32(rnd.uniform(lo, hi))
    qfull = [f32r(-2, 2) for _ in range(nrows * 8192)]
    kin = [f32r(-2, 2) for _ in range(nrows * 512)]
    vin = [f32r(-2, 2) for _ in range(nrows * 512)]
    qn = [f32r(0.5, 1.5) for _ in range(256)]
    kn = [f32r(0.5, 1.5) for _ in range(256)]
    iqk = [f32r(-3, 3) for _ in range(nrows * 640)]
    iqn = [f32r(0.5, 1.5) for _ in range(128)]
    ikn = [f32r(0.5, 1.5) for _ in range(128)]
    if trig:
        for r in range(nrows):
            for h in range(16):
                for d in range(32, 64):
                    qfull[r * 8192 + h * 512 + d] = 0.0
    p_lo = max(0, p0 - 3)
    prev = {p: [f16(rnd.uniform(-3, 3)) for _ in range(128)] for p in range(p_lo, p0)}
    if variant == "plasm_rope":
        saved = ref_rope.emu_head

        def emu_plasm(x, w, p):
            y = saved(x, w, 0)  # norm, rope at 0 is identity
            for i in range(32):
                c, s = cs_plasm(p, i)
                x0, x1 = y[i], y[i + 32]
                y[i], y[i + 32] = f32(x0 * c - x1 * s), f32(x0 * s + x1 * c)
            return y

        ref_rope.emu_head = emu_plasm
    qo, go, kc, vc = ref_rope.emu_qk_rope(qfull, kin, vin, qn, kn, p0, nrows)
    iqo, ikn_new, ip = ref_rope.emu_iprep(iqk, iqn, ikn, prev, p0, nrows)
    if variant == "plasm_rope":
        ref_rope.emu_head = saved
    if variant == "global_member":  # in-launch members read from global memory: the NaN-filled IK rows
        for j in ip:
            if 4 * j < p0 + nrows and any(4 * j + t >= p0 for t in range(4)):
                ip[j] = [float("nan")] * 128
    jlo, jhi = p_lo >> 2, (p0 + nrows - 1) >> 2
    nblk = jhi - jlo + 1
    ik = []
    for p in range(p_lo, p0 + nrows):
        ik += [struct.unpack("<H", struct.pack("<e", v))[0] for v in (prev.get(p) or ikn_new[p])]
    ipb = []
    for j in range(jlo, jhi + 1):
        ipb += [struct.unpack("<H", struct.pack("<e", v))[0] for v in ip[j]] if j in ip else [0x7E00] * 128
    with open(path, "wb") as f:
        sec(f, "params", struct.pack("<6I", p0, nrows, 1 if trig else 0, p_lo, jlo, nblk))
        for name, v in (
            ("qfull", qfull),
            ("kin", kin),
            ("vin", vin),
            ("qn", qn),
            ("kn", kn),
            ("qout", functools.reduce(operator.iadd, qo, [])),
            ("gout", functools.reduce(operator.iadd, go, [])),
            ("kc", functools.reduce(operator.iadd, kc, [])),
            ("vc", functools.reduce(operator.iadd, vc, [])),
            ("iqk", iqk),
            ("iqn", iqn),
            ("ikn", ikn),
            ("iqo", functools.reduce(operator.iadd, iqo, [])),
        ):
            sec(f, name, fbytes(v))
        sec(f, "ik", hbytes(ik))
        sec(f, "ip", hbytes(ipb))


def run_check(path, plant=False):
    a = [sys.executable, "-I", os.path.join(HERE, "check_rope.py")] + (["--plant"] if plant else []) + [path]
    r = subprocess.run(a, capture_output=True, text=True, check=False)
    return r.returncode, (r.stdout + r.stderr).strip()


def test_checker():
    tmp = tempfile.mkdtemp(prefix="qsa_rope_")
    cases = [(0, 1), (1, 4), (2, 6), (3, 8), (2045, 8), (16381, 4), (131069, 6), (1048570, 8)]
    for p0, nrows in cases:
        path = os.path.join(tmp, f"c{p0}_{nrows}.bin")
        synth_dump(path, p0, nrows)
        rc, out = run_check(path)
        ok(rc == 0, f"check passes emulated kernel p0 {p0} nrows {nrows}: {out.splitlines()[0]}")
        rc, out = run_check(path, plant=True)
        ok(rc == 1, f"plants caught p0 {p0} nrows {nrows}: {out.splitlines()[-1]}")
    path = os.path.join(tmp, "trig.bin")
    synth_dump(path, 1048570, 8, trig=True)
    rc, out = run_check(path)
    ok(rc == 0, f"trig case passes and measures: {out.splitlines()[0]}")
    path = os.path.join(tmp, "plasm.bin")
    synth_dump(path, 131069, 4, variant="plasm_rope")
    rc, out = run_check(path)
    ok(rc == 1, "wrong kernel rejected: Plasm f32-turns rope at p0 131069")
    path = os.path.join(tmp, "glob.bin")
    synth_dump(path, 2, 6, variant="global_member")
    rc, out = run_check(path)
    ok(rc == 1, "wrong kernel rejected: pooling reads this launch's IK rows from global memory")


if __name__ == "__main__":
    test_table()
    test_div()
    test_rope_error()
    test_pool_rule()
    test_checker()
    print("ALL ROPE CPU TESTS PASS" if not FAILS else f"{len(FAILS)} ROPE CPU TESTS FAILED")
    sys.exit(1 if FAILS else 0)
