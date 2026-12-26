#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""check_rope.py <dump> | --plant <dump>: compare a gpu_test_rope dump with the float64 references (ref_rope.py).

Tolerances (per output element; x0n, x1n = the rope pair after RMSNorm*w in float64):
  gate copy, V copy, raw indexer keys IK (f16 of the f32 input): bit exact.
  f32 head outputs, dims >= 64:   |gpu - ref| <= REL * |ref|
  f32 head outputs, rope dims:    |gpu - ref| <= (REL + E_TRIG) * (|x0n| + |x1n|)
    REL = 2e-6: the f32 sum of squares (8 fma + 5 adds of positive terms, <= 13 u = 7.7e-7 relative), rsq
    (<= 1 ulp), and 2-3 roundings of the products; E_TRIG = 2e-6 rad: f32 rounding of the reduced angle
    (<= 2^-25 turn = 1.9e-7 rad) plus v_cos/v_sin error, assumed <= 1.8e-6 (the trig cases measure it).
  pooled keys IP (f16): equal to f16(ref), or the two f16 values bracket ref and ref is within the f32
    tolerance above of their midpoint (a correct f32 pipeline can round either way there).
  IP blocks the launch must not pool: still the f16 NaN sentinel 0x7E00.
--plant: corrupts one element of each output class in turn; exits 1 (the expected FAIL) only if every
corruption is caught, 0 if one slips through."""

import math
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qsa_dump
from qsa_common import rms_norm, theta
from ref_rope import pool_pre, ref_iprep, ref_qk_rope

REL = 2e-6
E_TRIG = 2e-6


def h2f(h):
    return struct.unpack("<e", struct.pack("<H", h))[0]


def f2h(x):
    return struct.unpack("<H", struct.pack("<e", x))[0]


def load(path):
    d = qsa_dump.read(path)
    out = {"params": qsa_dump.u32s(d["params"])}
    for k in ("qfull", "kin", "vin", "qn", "kn", "qout", "gout", "kc", "vc", "iqk", "iqn", "ikn", "iqo"):
        out[k] = qsa_dump.f32s(d[k])
    out["ik"] = qsa_dump.u16s(d["ik"])
    out["ip"] = qsa_dump.u16s(d["ip"])
    out["raw"] = {k: d[k] for k in ("gout", "vin", "vc", "qfull")}
    return out


def head_tols(x, w):
    """per-dim tolerance for RMSNorm(x)*w then rope (len 128 or 256)"""
    xn = rms_norm(x, w)
    t = [REL * abs(v) for v in xn]
    for i in range(32):
        a = (REL + E_TRIG) * (abs(xn[i]) + abs(xn[i + 32]))
        t[i] = a
        t[i + 32] = a
    return t


class Ctx:
    def __init__(self, D):
        self.D = D
        p0, nrows, trig, p_lo, jlo, nblk = D["params"]
        self.p0, self.nrows, self.trig, self.p_lo, self.jlo, self.nblk = p0, nrows, trig, p_lo, jlo, nblk
        self.qr = ref_qk_rope(D["qfull"], D["kin"], D["vin"], D["qn"], D["kn"], p0, nrows)
        ik = D["ik"]
        self.ik_prev = {p: [h2f(v) for v in ik[(p - p_lo) * 128 : (p - p_lo + 1) * 128]] for p in range(p_lo, p0)}
        self.ipr = ref_iprep(D["iqk"], D["iqn"], D["ikn"], self.ik_prev, p0, nrows)
        # tolerances
        self.tq, self.tk, self.ti = [], [], []
        for r in range(nrows):
            t = []
            for h in range(16):
                b = r * 8192 + h * 512
                t += head_tols(D["qfull"][b : b + 256], D["qn"])
            self.tq.append(t)
            self.tk.append(
                head_tols(D["kin"][r * 512 : r * 512 + 256], D["kn"])
                + head_tols(D["kin"][r * 512 + 256 : r * 512 + 512], D["kn"])
            )
            t = []
            for h in range(4):
                b = r * 640 + h * 128
                t += head_tols(D["iqk"][b : b + 128], D["iqn"])
            self.ti.append(t)
        allk = dict(self.ik_prev)
        allk.update(self.ipr[1])
        self.tp = {j: head_tols(pool_pre([allk[4 * j + t] for t in range(4)]), D["ikn"]) for j in self.ipr[2]}


def check(C, D, verbose=True):
    fails = []
    stats = {}

    def cmp_f32(name, gpu, ref, tol):
        worst = 0.0
        for i, (g, r, t) in enumerate(zip(gpu, ref, tol)):
            e = abs(g - r)
            if not (e <= t + 1e-30) or math.isnan(g):
                fails.append(f"{name}[{i}] gpu {g!r} ref {r!r} tol {t:.3g}")
                return
            if t > 0:
                worst = max(worst, e / t)
        stats[name] = max(stats.get(name, 0.0), worst)

    p0, nrows = C.p0, C.nrows
    qout, _gout, kc, _vc = C.qr
    for r in range(nrows):
        cmp_f32(f"qout.r{r}", D["qout"][r * 4096 : (r + 1) * 4096], qout[r], C.tq[r])
        cmp_f32(f"kc.r{r}", D["kc"][r * 512 : (r + 1) * 512], kc[r], C.tk[r])
        cmp_f32(f"iqo.r{r}", D["iqo"][r * 512 : (r + 1) * 512], C.ipr[0][r], C.ti[r])
    # bit-exact copies: gate = Qfull[.., 256..511] per head, V cache = V_in
    for r in range(nrows):
        for h in range(16):
            a = D["raw"]["gout"][(r * 4096 + h * 256) * 4 : (r * 4096 + h * 256 + 256) * 4]
            b = D["raw"]["qfull"][(r * 8192 + h * 512 + 256) * 4 : (r * 8192 + h * 512 + 512) * 4]
            if a != b:
                fails.append(f"gate r{r} h{h} not a bit-exact copy")
    if D["raw"]["vc"] != D["raw"]["vin"]:
        fails.append("V cache rows not a bit-exact copy of V_in")
    # raw indexer keys: f16 of the f32 inputs, bit exact
    for r in range(nrows):
        p = p0 + r
        got = D["ik"][(p - C.p_lo) * 128 : (p - C.p_lo + 1) * 128]
        want = [f2h(v) for v in C.ipr[1][p]]
        if got != want:
            i = next(i for i in range(128) if got[i] != want[i])
            fails.append(f"IK[{p}][{i}] gpu 0x{got[i]:04x} want 0x{want[i]:04x}")
    # pooled keys
    worst = 0.0
    for jj in range(C.nblk):
        j = C.jlo + jj
        got = D["ip"][jj * 128 : (jj + 1) * 128]
        if j not in C.ipr[2]:
            if any(v != 0x7E00 for v in got):
                fails.append(f"IP[{j}] written but the launch does not complete block {j}")
            continue
        pre, want = C.ipr[2][j]
        tol = C.tp[j]
        for i in range(128):
            g = h2f(got[i])
            if math.isnan(g):
                fails.append(f"IP[{j}][{i}] NaN (a member read from a row this launch wrote?)")
                break
            if got[i] == f2h(want[i]):
                continue
            mid = 0.5 * (g + want[i])
            w = f2h(want[i])
            adjacent = (got[i] & 0x8000) == (w & 0x8000) and abs(got[i] - w) == 1
            if adjacent and abs(pre[i] - mid) <= tol[i]:
                worst = max(worst, abs(pre[i] - mid) / tol[i] if tol[i] else 0)
                continue
            fails.append(f"IP[{j}][{i}] gpu {g!r} want {want[i]!r} (pre {pre[i]!r})")
            break
    stats["ip_midpoint"] = worst
    if C.trig:
        # rope dims with x1 = 0: gpu (y0, y1) = x0n * (cos, sin) of the angle the GPU used; the scale cancels
        ea, em = 0.0, 0.0
        for r in range(nrows):
            p = p0 + r
            for h in range(16):
                for i in range(32):
                    th = theta(p, i)
                    a0, a1 = qout[r][h * 256 + i], qout[r][h * 256 + i + 32]
                    sg = 1.0 if a0 * math.cos(th) + a1 * math.sin(th) >= 0 else -1.0
                    y0 = sg * D["qout"][r * 4096 + h * 256 + i]
                    y1 = sg * D["qout"][r * 4096 + h * 256 + i + 32]
                    d = math.atan2(y1, y0) - th
                    d = (d + math.pi) % (2 * math.pi) - math.pi
                    ea = max(ea, abs(d))
                    em = max(em, abs(math.hypot(y0, y1) / math.hypot(a0, a1) - 1.0))
        stats["trig_angle_err_rad"] = ea
        stats["trig_amplitude_rel_err"] = em
    if verbose:
        print(
            f"p0 {p0} nrows {nrows}{' trig' if C.trig else ''}: "
            + ", ".join(f"{k} {v:.3g}" for k, v in sorted(stats.items()) if not k.startswith(("qout.", "kc.", "iqo.")))
            + f"; worst err/tol qout {max((v for k, v in stats.items() if k.startswith('qout.')), default=0):.3g}"
            + f" kc {max((v for k, v in stats.items() if k.startswith('kc.')), default=0):.3g}"
            + f" iqo {max((v for k, v in stats.items() if k.startswith('iqo.')), default=0):.3g}"
        )
    return fails


def plants(C, D):
    """yield (name, corrupted copy of D)"""
    import copy

    r = C.nrows - 1

    def bumped(key, idx, tol):
        E = copy.deepcopy(D)
        E[key][idx] += 10 * tol + 1e-6
        return E

    yield "qout rope dim", bumped("qout", r * 4096 + 5 * 256 + 3, C.tq[r][5 * 256 + 3])
    yield "qout pass dim", bumped("qout", r * 4096 + 7 * 256 + 100, C.tq[r][7 * 256 + 100])
    yield "kc rope dim", bumped("kc", r * 512 + 256 + 31, C.tk[r][256 + 31])
    yield "iqo rope dim", bumped("iqo", r * 512 + 3 * 128 + 40, C.ti[r][3 * 128 + 40])
    E = copy.deepcopy(D)
    g = bytearray(E["raw"]["gout"])
    g[(r * 4096 + 9 * 256 + 17) * 4] ^= 1
    E["raw"]["gout"] = bytes(g)
    yield "gate lsb", E
    E = copy.deepcopy(D)
    g = bytearray(E["raw"]["vc"])
    g[(r * 512 + 300) * 4] ^= 1
    E["raw"]["vc"] = bytes(g)
    yield "V lsb", E
    E = copy.deepcopy(D)
    E["ik"][(C.p0 + r - C.p_lo) * 128 + 77] ^= 1
    yield "IK f16 ulp", E
    for jj in range(C.nblk):
        j = C.jlo + jj
        if j in C.ipr[2]:
            pre, want = C.ipr[2][j]
            for i in range(128):
                w = f2h(want[i])
                if D["ip"][jj * 128 + i] != w or want[i] == 0:
                    continue
                # the f16 neighbour on the far side of w from the reference value
                away = next((c for c in (w + 1, w - 1) if (h2f(c) - h2f(w)) * (h2f(w) - pre[i]) > 0), None)
                if away is None:
                    continue
                if 0.5 * abs(h2f(away) - h2f(w)) <= 2 * C.tp[j][i]:
                    continue  # f16 step below the f32 tolerance here: the check cannot see it
                E = copy.deepcopy(D)
                E["ip"][jj * 128 + i] = away
                yield "IP f16 ulp away", E
                break
            break
    for jj in range(C.nblk):
        if C.jlo + jj not in C.ipr[2]:
            E = copy.deepcopy(D)
            E["ip"][jj * 128 + 5] = 0
            yield "IP untouched block written", E
            break


def main():
    args = sys.argv[1:]
    plant = "--plant" in args
    path = next(a for a in args if a != "--plant")
    D = load(path)
    C = Ctx(D)
    if not plant:
        f = check(C, D)
        if f:
            for x in f[:10]:
                print("FAIL", x)
            sys.exit(1)
        print("PASS")
        return
    missed = []
    n = 0
    for name, E in plants(C, D):
        n += 1
        if not check(C, E, verbose=False):
            missed.append(name)
    if missed:
        print("PLANTS NOT CAUGHT:", missed)
        sys.exit(0)
    print(f"all {n} planted corruptions caught (expected FAIL)")
    sys.exit(1)


if __name__ == "__main__":
    main()
