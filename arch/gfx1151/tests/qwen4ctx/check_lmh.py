#!/usr/bin/env python3
"""check_lmh.py [--plant] <dump> - check a gpu_test_lmh dump (LM-head screen + exact candidate rescoring).

1. Screen bytes EXACTLY equal to this file's build from the Q4_0 rows (layout of gen_lmh.py; the GPU test built
   them with the engine's load-time routine, lmh_screen.inc): group-major, E5M2 scales, code planes.
2. Screen scores T within the f32 bound of the kernel's arithmetic (66 roundings per block term, relative to the
   sum of |terms|) of the float64 screen score; chunk maxima EXACTLY the max of the GPU's own T per 128 rows.
3. Thresholds (sync[1 + t]) EXACTLY (K-th largest of key >> 16) << 16 over the GPU's chunk maxima (key: the
   order-preserving u32 of the f32).
4. Pick partials EXACTLY (bitwise) equal to an exact emulation of the Q4_0 head's f32 arithmetic (correctly
   rounded fma via rationals, the 64-block pairwise tree) over the candidates (rows with key(T) >= threshold) of
   each workgroup's chunks (g + 256 i), visited in the Q4_0 head's tie order, strict > (0xF1000000 / 0 if none).
5. Every chunk whose Q4_0-head winner (k_lmhead_q4_0_b*_r128 partial) is a candidate: the emulated value of that
   row is bitwise the Q4_0 head's partial value (same arithmetic as the replaced kernel).
6. Final argmax: the screen path (k_lmh_pick + k_argmax_partials) EXACTLY equals the Q4_0 head path for every
   token, and that row is a candidate (the screen kept the true argmax).
--plant corrupts the dump in memory (one pick partial value by 1 ulp) and must FAIL.
--plant-all runs one plant per check above, each on a fresh copy, and exits 0 only if each is caught by the check it
targets (verdict line "LMH PLANTS CAUGHT k/n", exit 0): a screen byte (1), one non-candidate, non-maximum screen
score T moved down by 20x its f32 bound (2: a tolerance sanity check), a chunk maximum by 1 ulp (2), a threshold by
one step (3), the screen counter (3), a pick partial by 1 ulp (4), a candidate chunk winner's Q4_0-head partial by 1
ulp (5), the final argmax (6)."""

import os
import struct
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qsa_dump

LUT = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3], np.uint32)
SENT = 0xF1000000


def keys(f32arr):
    u = f32arr.view(np.uint32).astype(np.uint64)
    neg = (u >> 31) == 1
    return np.where(neg, (~u) & 0xFFFFFFFF, u | 0x80000000).astype(np.uint64)


def e5m2(f16bits):
    """the high byte of f16 bits, rounded to nearest even"""
    lo, hi = f16bits & 0xFF, (f16bits >> 8).astype(np.uint32)
    up = (lo > 0x80) | ((lo == 0x80) & ((hi & 1) == 1))
    return (hi + up).astype(np.uint8)


def scales(blk):
    """screen scale of each Q4_0 block as f32: E5M2(3.5 * d)"""
    d = blk[:, :, :2].copy().view(np.float16)[..., 0].astype(np.float32)
    e = e5m2((d * np.float32(3.5)).astype(np.float16).view(np.uint16))
    return e, (e.astype(np.uint16) << 8).view(np.float16).astype(np.float32)


def build_screen(W, M):
    """screen bytes of Q4_0 rows W (M x 1152 B), 16,384 rows at a time"""
    parts = []
    for r0 in range(0, M, 16384):
        n = min(16384, M - r0)
        nch = n // 128
        blk = W[r0 * 1152:(r0 + n) * 1152].reshape(n, 64, 18)
        sc, _ = scales(blk)                                                  # [n, 64] u8
        qs = blk[:, :, 2:]
        lo, hi = LUT[qs & 15], LUT[qs >> 4]                                  # codes of elements 0..15, 16..31

        def pack(c):                                                         # [n, 64, 16] -> word [n, 64]
            w = np.zeros(c.shape[:2], np.uint32)
            for q in range(4):
                for b in range(4):
                    w |= c[:, :, 4 * q + b] << np.uint32(8 * b + 2 * q)
            return w
        out = np.zeros((nch, 16, 4608), np.uint8)
        scr = sc.reshape(nch, 128, 16, 4).transpose(0, 2, 1, 3)              # [chunk, group, row, j]
        out[:, :, :512] = np.ascontiguousarray(scr).reshape(nch, 16, 512)
        cw = np.stack([pack(lo), pack(hi)], -1).reshape(nch, 128, 16, 2, 2, 2)   # [chunk, row, g, plane, j&1, w]
        cw = np.ascontiguousarray(cw.transpose(0, 2, 3, 1, 4, 5))            # [chunk, g, plane, row, j&1, w]
        out[:, :, 512:] = cw.view(np.uint8).reshape(nch, 16, 4096)
        parts.append(out)
    return np.ascontiguousarray(np.concatenate(parts).transpose(1, 0, 2)).reshape(-1)   # group-major


def screen_ref(W, M, x):
    """float64 screen scores of one token and the sum of |block terms| (for the f32 bound)"""
    dx, sx, qx = xblocks(x)
    tref, tabs = np.empty(M), np.empty(M)
    for r0 in range(0, M, 16384):
        n = min(16384, M - r0)
        blk = W[r0 * 1152:(r0 + n) * 1152].reshape(n, 64, 18)
        _, dsc = scales(blk)
        qs = blk[:, :, 2:]
        codes = np.concatenate([LUT[qs & 15], LUT[qs >> 4]], 2).astype(np.int64)  # [n, 64, 32]
        dot = np.einsum("rbk,bk->rb", codes, qx)
        term = dsc.astype(np.float64) * (dx.astype(np.float64) * dot - 1.5 * sx.astype(np.float64))
        tref[r0:r0 + n] = term.sum(1)
        tabs[r0:r0 + n] = np.abs(term).sum(1)
    return tref, tabs


def xblocks(xb):
    """q8_1 token -> (dx[64] f32, sx[64] f32, qx[64, 32] int)"""
    b = np.frombuffer(xb, np.uint8).reshape(64, 40)
    dx = b[:, :4].copy().view(np.float32)[:, 0]
    sx = b[:, 4:8].copy().view(np.float32)[:, 0]
    qx = b[:, 8:].view(np.int8).astype(np.int64)
    return dx, sx, qx


def f32r(q):
    """round a Fraction to the nearest f32 (ties to even), as np.float32"""
    if q == 0:
        return np.float32(0.0)
    s = -1 if q < 0 else 1
    q = abs(q)
    e = q.numerator.bit_length() - q.denominator.bit_length()
    if Fraction(2) ** e > q:
        e -= 1
    e = max(e, -126)                                   # subnormal range: fixed quantum 2^-149
    m = q / Fraction(2) ** (e - 23)                    # in [2^23, 2^24) for normals
    n, r = divmod(m.numerator, m.denominator)
    if 2 * r > m.denominator or (2 * r == m.denominator and n & 1):
        n += 1
    return np.float32(s * float(Fraction(n) * Fraction(2) ** (e - 23)))


def row_exact(row, dx, sx, qx):
    """the Q4_0 head's f32 value of one row: p_b = d * fma(float(dot), dx, -8 sx), pairwise tree over 64 blocks"""
    blk = np.frombuffer(row, np.uint8).reshape(64, 18)
    d = blk[:, :2].copy().view(np.float16)[:, 0].astype(np.float32)
    qs = blk[:, 2:].astype(np.int64)
    q = np.concatenate([qs & 15, qs >> 4], 1)                                # elements 0..15, 16..31
    dot = (q * qx).sum(1)
    n8 = (sx * np.float32(-8.0)).astype(np.float32)
    p = []
    for b in range(64):
        fm = f32r(Fraction(float(np.float32(dot[b]))) * Fraction(float(dx[b])) + Fraction(float(n8[b])))
        p.append(np.float32(d[b] * fm))
    while len(p) > 1:
        p = [np.float32(p[i] + p[i + 1]) for i in range(0, len(p), 2)]
    return p[0]


def tie_order(r):
    """k_lmhead_q4_0_b*_r128's tie order inside a chunk: lane r & 63 (row r & 127 < 64 first), lanes in the order
    of the 64-lane tree (lower lane of each pair first = smaller bit-reversed lane)"""
    rr = r & 127
    return int(f"{rr & 63:06b}"[::-1], 2) * 2 + (rr >> 6)


def check(d, plant=False, exact=True):
    nt, M, K, tie = qsa_dump.u32s(d["params"])[:4]
    nch = M // 128
    W = np.frombuffer(d["W"], np.uint8)
    S = np.frombuffer(d["screen"], np.uint8)
    T = np.frombuffer(d["T"], np.float32).reshape(nt, M)
    CM = np.frombuffer(d["CM"], np.float32).reshape(nt, 2048)
    sync = qsa_dump.u32s(d["sync"])
    pval = np.frombuffer(d["pval"], np.float32).reshape(nt, 256).copy()
    pidx = np.frombuffer(d["pidx"], np.uint32).reshape(nt, 256)
    rval = np.frombuffer(d["rval"], np.float32).reshape(nt, nch)
    ridx = np.frombuffer(d["ridx"], np.uint32).reshape(nt, nch)
    out_new, out_ref = qsa_dump.u32s(d["out_new"]), qsa_dump.u32s(d["out_ref"])
    errs = []
    if plant:
        t0 = 0
        g = int(np.argmax(pval[t0]))
        pval[t0, g] = np.nextafter(pval[t0, g], np.float32(np.inf), dtype=np.float32)

    # 1. screen bytes
    ref = build_screen(W, M)
    bad = np.nonzero(ref != S)[0]
    if len(bad):
        errs.append(f"screen: {len(bad)} bytes differ, first at {bad[0]}")

    # 2. screen scores and chunk maxima
    worst = 0.0
    for t in range(nt):
        tref, tabs = screen_ref(W, M, d["x"][t * 2560:(t + 1) * 2560])
        bound = 66 * 2.0 ** -24 * tabs * 4 + 1e-30
        e = np.abs(T[t].astype(np.float64) - tref)
        if not np.all(np.isfinite(T[t])) or np.any(e > bound):
            i = int(np.argmax(e / bound))
            errs.append(f"T token {t} row {i}: {T[t, i]!r} vs ref {tref[i]!r} bound {bound[i]:.3g}")
        worst = max(worst, float((e / bound).max()))
        cm = T[t].reshape(nch, 128).max(1)
        if not np.array_equal(cm.view(np.uint32), CM[t, :nch].view(np.uint32)):
            errs.append(f"CM token {t}: {int((cm != CM[t, :nch]).sum())} chunk maxima differ")

    # 3. thresholds
    thr = []
    for t in range(nt):
        kk = np.sort(keys(CM[t, :nch].copy()) >> 16)[::-1]
        thr.append(int(kk[K - 1]) << 16)
        if sync[1 + t] != thr[t]:
            errs.append(f"threshold token {t}: {sync[1 + t]:#x} vs {thr[t]:#x}")
    if sync[0] != 0:
        errs.append(f"counter not reset: {sync[0]}")

    # 4./5. pick partials
    ncand = []
    for t in range(nt if exact else 0):
        dx, sx, qx = xblocks(d["x"][t * 2560:(t + 1) * 2560])
        cand = np.nonzero(keys(T[t].copy()) >= thr[t])[0]
        ncand.append(len(cand))
        cache = {}
        for r in cand:
            cache[int(r)] = row_exact(d["W"][r * 1152:(r + 1) * 1152], dx, sx, qx)
        for g in range(256):
            bv, bi = np.float32(np.uint32(SENT).view(np.float32)), 0
            for c in range(g, nch, 256):
                for r in sorted(range(c * 128, c * 128 + 128), key=tie_order):
                    if r in cache and cache[r] > bv:
                        bv, bi = cache[r], r
            if bv.view(np.uint32) != pval[t, g].view(np.uint32) or bi != pidx[t, g]:
                errs.append(f"pick token {t} wg {g}: ({pval[t, g]!r}, {pidx[t, g]}) vs ({bv!r}, {bi})")
        for c in range(nch):
            r = int(ridx[t, c])
            if r in cache and cache[r].view(np.uint32) != rval[t, c].view(np.uint32):
                errs.append(f"token {t} row {r}: emulated {cache[r]!r} != Q4_0 head partial {rval[t, c]!r}")

    # 6. final argmax
    for t in range(nt):
        if out_new[t] != out_ref[t]:
            errs.append(f"token {t}: screen path argmax {out_new[t]} != Q4_0 head argmax {out_ref[t]}")
        if keys(T[t, out_ref[t]:out_ref[t] + 1].copy())[0] < thr[t]:
            errs.append(f"token {t}: true argmax {out_ref[t]} is not a candidate")
    print(f"lmh nt={nt} M={M} K={K} tie={tie}: candidates {ncand}, worst T error {worst:.3f} of bound, "
          f"argmax {out_new} (ref {out_ref})")
    return errs


def _set(d, k, dtype, idx, fn):
    a = np.frombuffer(d[k], dtype).copy()
    a[idx] = fn(a[idx])
    d[k] = a.tobytes()


def _up(v):
    return np.nextafter(v, np.float32(np.inf), dtype=np.float32)


def plants(d):
    """[(name, mutate(d), expected error substring, needs the exact sections 4/5)]"""
    nt, M, K, _ = qsa_dump.u32s(d["params"])[:4]
    nch = M // 128
    W = np.frombuffer(d["W"], np.uint8)
    T = np.frombuffer(d["T"], np.float32).reshape(nt, M)
    sync = qsa_dump.u32s(d["sync"])
    thr0 = sync[1]
    k0 = keys(T[0].copy())
    cm = T[0].reshape(nch, 128).max(1)
    # 2: a row of token 0 below the threshold and below its chunk maximum, moved down by 20x its f32 bound
    tref, tabs = screen_ref(W, M, d["x"][:2560])
    bound = 66 * 2.0 ** -24 * tabs * 4
    rows = [r for r in range(M) if k0[r] < thr0 and T[0, r] < cm[r // 128] and bound[r] > 0]
    r = rows[len(rows) // 2]
    tdel = np.float32(20 * bound[r])
    # 5: a chunk of token 0 whose Q4_0-head winner is a candidate
    ridx = np.frombuffer(d["ridx"], np.uint32).reshape(nt, nch)
    c5 = next(c for c in range(nch) if k0[int(ridx[0, c])] >= thr0)
    g4 = int(np.argmax(np.frombuffer(d["pval"], np.float32)[:256]))   # a workgroup with a real candidate
    out = [
        ("screen byte", lambda d: _set(d, "screen", np.uint8, 0, lambda v: v ^ 1), "screen:", False),
        ("T x20 bound", lambda d: _set(d, "T", np.float32, r, lambda v: np.float32(v - tdel)), "T token 0", False),
        ("chunk max", lambda d: _set(d, "CM", np.float32, 0, _up), "CM token 0", False),
        ("threshold", lambda d: _set(d, "sync", np.uint32, 1, lambda v: v + (1 << 16)), "threshold token 0", False),
        ("counter", lambda d: _set(d, "sync", np.uint32, 0, lambda v: v + 1), "counter not reset", False),
        ("pick partial", lambda d: _set(d, "pval", np.float32, g4, _up), "pick token 0", True),
        ("head partial", lambda d: _set(d, "rval", np.float32, c5, _up), "token 0 row", True),
        ("argmax", lambda d: _set(d, "out_new", np.uint32, 0, lambda v: v ^ 1), "token 0: screen path argmax", False),
    ]
    return out


def plant_all(path):
    base = qsa_dump.read(path)
    errs = check(dict(base))
    if errs:
        print(f"CHECK FAILED on the unplanted dump: {errs[0]}")
        return 1
    missed = 0
    pl = plants(base)
    for name, mutate, want, exact in pl:
        d = dict(base)
        mutate(d)
        errs = check(d, exact=exact)
        hit = [e for e in errs if want in e]
        print(f"  plant {name:14s} {'caught: ' + hit[0] if hit else 'MISSED (errors: ' + '; '.join(errs[:2]) + ')'}")
        missed += not hit
    print(f"LMH PLANTS {'CAUGHT' if not missed else 'MISSED'} {len(pl) - missed}/{len(pl)}")
    return 1 if missed else 0


def main():
    if "--plant-all" in sys.argv:
        sys.exit(plant_all([a for a in sys.argv[1:] if not a.startswith("--")][0]))
    args = [a for a in sys.argv[1:] if a != "--plant"]
    errs = check(qsa_dump.read(args[0]), "--plant" in sys.argv)
    for e in errs[:20]:
        print("FAIL", e)
    if errs:
        print(f"CHECK FAILED ({len(errs)} errors)")
        sys.exit(1)
    print("CHECK OK")


if __name__ == "__main__":
    main()
