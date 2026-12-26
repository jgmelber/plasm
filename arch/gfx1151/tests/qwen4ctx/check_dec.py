# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""check_dec.py [--plant] <dump> - check a gpu_test_dec dump.

1. Identity: every output of the native kernel (n_*) EQUALS the translated Plasm kernel's (t_*) byte for byte,
   including the entries neither may write (they keep the 0xA5 sentinel). This is what keeps the engine's
   tokens identical.
2. Reference (on the native outputs):
   comb_norm / hc_norm / pre_mix / scale_silu / quant / swiglu: float64 HC combine, grouped RMSNorm, pre-mix,
     silu and swiglu within a few f32 ulps (relative to the row's scale); every Q8_1 block [d, s, qs[32]]
     re-derived from the kernel's own f32 values (from the float64 values where the kernel stores no f32):
     d = amax/127, |qs - x/d| <= 0.5 (+1 at a rounding tie), s = d * sum(qs); outputs not produced by the
     case (Q8_1 off, f32 off) keep the sentinel.
   router: float64 softmax; the 8 picks are distinct, each pick's probability is >= every unpicked one (up to
     f32 rounding), the weights equal p_k / sum(p) within 1e-5 relative; dedup tables exactly equal the
     first-appearance deduplication of the picked ids (mask bit tok, slot nibble slot << 4*tok, unused entries
     0xFFFFFFFF / 0 / 0, entries 48.. untouched).
--plant corrupts one native output value in memory and must FAIL (the identity check catches it).
--plant-all runs every plant of the dump's case, each on a fresh copy, and exits 0 only if each is caught by the
check it targets (verdict line "DEC PLANTS CAUGHT k/n <case>", exit 0). Besides the identity plant, every plant
changes the native AND the translated output the same way, so the identity check passes and the float64 / Q8_1 /
exact reference check must catch it on its own (and no identity error may appear). Their size is a tolerance sanity
check: f32 outputs move by 20x the tolerance (rel 4e-4 of the array's max |value|; tolerance 2e-5 of the row scale),
a Q8_1 scale by 10x its tolerance (rel 1e-5 vs 1e-6), a Q8_1 quant by 2 (the bound is 0.5, 1 at a rounding tie), a
router weight by 10x (rel 1e-4 vs 1e-5); exact checks (picks, dedup tables, sentinels) get one changed entry."""

import math
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qsa_dump

SENT32 = 0xA5A5A5A5


def check_router(d, plant):
    n_tok, mode, dedup, _ = qsa_dump.u32s(d["params"])
    if plant:
        b = bytearray(d["n_w"])
        b[0] ^= 0x01
        d["n_w"] = bytes(b)
    errs = []
    for k in ("ids", "w", "uid", "umask", "uslot"):
        if d["t_" + k] != d["n_" + k]:
            a, b = qsa_dump.u32s(d["t_" + k]), qsa_dump.u32s(d["n_" + k])
            i = next(i for i in range(len(a)) if a[i] != b[i])
            errs.append(f"{k}[{i}]: native {b[i]:#010x} != translated {a[i]:#010x}")
    lg = qsa_dump.f32s(d["logits"])
    ids = qsa_dump.u32s(d["n_ids"])
    w = qsa_dump.f32s(d["n_w"])
    for t in range(n_tok):
        x = lg[t * 256 : (t + 1) * 256]
        m = max(x)
        e = [math.exp(v - m) for v in x]
        s = sum(e)
        p = [v / s for v in e]
        pick = ids[t * 8 : t * 8 + 8]
        if len(set(pick)) != 8 or max(pick) > 255:
            errs.append(f"tok {t}: picks {pick} not 8 distinct experts")
            continue
        lo = min(p[i] for i in pick)
        hi = max(p[i] for i in range(256) if i not in pick)
        if hi > lo * (1 + 1e-5):
            errs.append(f"tok {t}: unpicked prob {hi!r} > picked {lo!r}")
        ps = sum(p[i] for i in pick)
        for k in range(8):
            ref = p[pick[k]] / ps
            if abs(w[t * 8 + k] - ref) > 1e-5 * ref + 1e-12:
                errs.append(f"tok {t} k {k}: w {w[t * 8 + k]!r} vs ref {ref!r}")
    tail_ids = qsa_dump.u32s(d["n_ids"])[n_tok * 8 :]
    if any(v != SENT32 for v in tail_ids):
        errs.append("ids written past n_tok*8")
    uid, umk, usl = (qsa_dump.u32s(d["n_" + k]) for k in ("uid", "umask", "uslot"))
    if dedup:
        ru, rm, rs = [], [], []
        for i in range(n_tok * 8):
            e = ids[i]
            if e not in ru:
                ru.append(e)
                rm.append(0)
                rs.append(0)
            j = ru.index(e)
            rm[j] |= 1 << (i >> 3)
            rs[j] |= (i & 7) << (4 * (i >> 3))
        n = len(ru)
        ru += [0xFFFFFFFF] * (48 - n)
        rm += [0] * (48 - n)
        rs += [0] * (48 - n)
        if uid[:48] != ru or umk[:48] != rm or usl[:48] != rs:
            errs.append(f"dedup tables differ from the reference ({n} unique)")
        if any(v != SENT32 for v in uid[48:] + umk[48:] + usl[48:]):
            errs.append("dedup wrote past entry 47")
    elif any(v != SENT32 for v in uid + umk + usl):
        errs.append("dedup tables written with dedup off")
    return errs, f"router n_tok {n_tok} mode {mode} dedup {dedup}"


def sig(x):
    return 1.0 / (1.0 + math.exp(-x))


def close(errs, what, got, ref, scale, rel=2e-5):
    bad = [i for i in range(len(ref)) if not math.isfinite(got[i]) or abs(got[i] - ref[i]) > rel * scale]
    if bad:
        i = bad[0]
        errs.append(f"{what}: {len(bad)} values off, first [{i}] {got[i]!r} vs ref {ref[i]!r} (scale {scale:.3g})")


def check_q8(errs, what, q8, x):
    """q8: bytes of len(x)/32 Q8_1 blocks; x: the f32 values they quantize."""
    import struct

    for b in range(len(x) // 32):
        d, s = struct.unpack_from("<ff", q8, 40 * b)
        qs = struct.unpack_from("<32b", q8, 40 * b + 8)
        xs = x[32 * b : 32 * b + 32]
        amax = max(abs(v) for v in xs)
        if abs(d - amax / 127.0) > 1e-6 * amax / 127.0 + 1e-30:
            errs.append(f"{what} block {b}: d {d!r} vs amax/127 {amax / 127.0!r}")
            return
        if amax > 0:
            for i in range(32):
                e = abs(qs[i] - xs[i] * 127.0 / amax)
                if e > 0.5 + 1e-4 and not (e <= 1.0 + 1e-4 and abs(abs(xs[i] * 127.0 / amax) % 1.0 - 0.5) < 1e-3):
                    errs.append(f"{what} block {b} q[{i}] {qs[i]} vs {xs[i] * 127.0 / amax:.4f}")
                    return
        if abs(s - d * sum(qs)) > 1e-6 * abs(d * sum(qs)) + 1e-30:
            errs.append(f"{what} block {b}: s {s!r} vs d*sum(q) {d * sum(qs)!r}")
            return


def identity(d, errs):
    for k in sorted(d):
        if k.startswith("t_"):
            a, b = d[k], d["n_" + k[2:]]
            if a != b:
                i = next(i for i in range(len(a)) if a[i] != b[i])
                errs.append(f"{k[2:]}: native differs from translated at byte {i}")


def check_elem(d, case, plant):
    n, mode, _, _ = qsa_dump.u32s(d[case])
    outs = [k[2:] for k in d if k.startswith("n_")]
    if plant:
        b = bytearray(d["n_" + outs[0]])
        b[1] ^= 0x01
        d["n_" + outs[0]] = bytes(b)
    errs = []
    identity(d, errs)
    F = lambda k: qsa_dump.f32s(d[k])
    if case == "comb_norm":
        rin, blk, inj, sh, gate, w = F("res_in"), F("blk"), F("inj"), F("sh"), F("gate"), F("w")
        res, xn = F("n_res"), F("n_xn")
        for t in range(n):
            ws = sig(gate[t * 4]) if mode else 0.0
            for c in range(4):
                wi = 2.0 * sig(0.25 * inj[t * 512 + c])
                g = t * 4 + c
                o = g * 2048
                rref = [rin[o + i] + (blk[t * 2048 + i] + ws * sh[t * 2048 + i]) * wi for i in range(2048)]
                scale = max(
                    abs(rin[o + i]) + (abs(blk[t * 2048 + i]) + ws * abs(sh[t * 2048 + i])) * wi for i in range(2048)
                )
                close(errs, f"res[{t},{c}]", res[o : o + 2048], rref, scale)
                inv = 1.0 / math.sqrt(sum(v * v for v in rref) / 2048.0 + 1e-6)
                ref = [rref[i] * w[c * 2048 + i] * inv for i in range(2048)]
                close(errs, f"xn[{t},{c}]", xn[o : o + 2048], ref, max(abs(v) for v in ref))
                check_q8(errs, f"q8[{t},{c}]", d["n_q8"][g * 2560 : (g + 1) * 2560], xn[o : o + 2048])
    elif case == "hc_norm":
        x, w, out = F("x"), F("w"), F("n_out")
        for g in range(n):
            r = x[g * 2048 : (g + 1) * 2048]
            inv = 1.0 / math.sqrt(sum(v * v for v in r) / 2048.0 + 1e-6)
            ref = [r[i] * inv * w[(g & 3) * 2048 + i] for i in range(2048)]
            close(errs, f"out[{g}]", out[g * 2048 : (g + 1) * 2048], ref, max(abs(v) for v in ref))
            if mode:
                check_q8(errs, f"q8[{g}]", d["n_q8"][g * 2560 : (g + 1) * 2560], out[g * 2048 : (g + 1) * 2048])
        if not mode and any(v != SENT32 for v in qsa_dump.u32s(d["n_q8"])):
            errs.append("q8 written with out_q8 = 0")
    elif case == "pre_mix":
        xn, gate, cur = F("xn"), F("gate"), F("n_cur")
        for t in range(n):
            ref = [
                0.25 * sum(xn[t * 8192 + c * 2048 + i] * sig(gate[t * 8192 + c * 2048 + i]) for c in range(4))
                for i in range(2048)
            ]
            scale = max(sum(abs(xn[t * 8192 + c * 2048 + i]) for c in range(4)) for i in range(2048)) * 0.25
            close(errs, f"cur[{t}]", cur[t * 2048 : (t + 1) * 2048], ref, scale)
            check_q8(errs, f"q8[{t}]", d["n_q8"][t * 2560 : (t + 1) * 2560], cur[t * 2048 : (t + 1) * 2048])
    elif case == "scale_silu":
        x = F("x")
        for t in range(n):
            ref = [0.25 * v * sig(0.25 * v) for v in x[t * 512 : t * 512 + 256]]
            q8 = d["n_q8"][t * 320 : (t + 1) * 320]
            check_q8(errs, f"q8[{t}]", q8, ref)
    elif case == "quant":
        x = F("x")
        check_q8(errs, "q8", d["n_q8"], x)
    elif case == "swiglu":
        g, u = F("g"), F("u")
        ref = [g[i] * sig(g[i]) * u[i] for i in range(len(g))]
        if mode:
            check_q8(errs, "q8", d["n_q8"], ref)
            if any(v != SENT32 for v in qsa_dump.u32s(d["n_out"])):
                errs.append("f32 output written with out_q8 set")
        else:
            close(errs, "out", F("n_out"), ref, max(abs(v) for v in ref))
            if any(v != SENT32 for v in qsa_dump.u32s(d["n_q8"])):
                errs.append("q8 written with out_q8 = 0")
    return errs, f"{case} n {n} mode {mode}"


def _both(d, k, fn):
    """apply fn(bytearray) to the native and the translated copy of output k (identity unchanged)"""
    for p in ("n_", "t_"):
        b = bytearray(d[p + k])
        fn(b)
        d[p + k] = bytes(b)


def _f32_bump(k, rel):
    """the element with the largest |value| of output k moves by rel * max |value|"""

    def go(d):
        x = qsa_dump.f32s(d["n_" + k])
        i = max(range(len(x)), key=lambda j: abs(x[j]) if math.isfinite(x[j]) else -1)
        v = x[i] + rel * abs(x[i])
        _both(d, k, lambda b: struct.pack_into("<f", b, 4 * i, v))

    return go


def _q8_block(d, k):
    """offset of the Q8_1 block with the largest scale (not an all-zero block, whose checks are trivially met)"""
    b = d["n_" + k]
    return 40 * max(range(len(b) // 40), key=lambda i: abs(struct.unpack_from("<f", b, 40 * i)[0]))


def _q8_d(k, rel):
    def go(d):
        o = _q8_block(d, k)
        (v,) = struct.unpack_from("<f", d["n_" + k], o)
        _both(d, k, lambda b: struct.pack_into("<f", b, o, v * (1 + rel)))

    return go


def _q8_q(k):
    def go(d):
        o = _q8_block(d, k)
        q = struct.unpack_from("<b", d["n_" + k], o + 8)[0]
        _both(d, k, lambda b: struct.pack_into("<b", b, o + 8, q + 2 if q < 100 else q - 2))

    return go


def _word0(k, at=0):
    def go(d):
        _both(d, k, lambda b: struct.pack_into("<I", b, 4 * at, 0))

    return go


def plants(d):
    """[(name, mutate(d), expected error substring)] for the dump's case"""
    if "logits" in d:
        n_tok, _, dedup, _ = qsa_dump.u32s(d["params"])
        out = [("identity", lambda d: _both_native_flip(d, "w"), "native")]

        def weight(d):
            (v,) = struct.unpack_from("<f", d["n_w"], 0)
            _both(d, "w", lambda b: struct.pack_into("<f", b, 0, v * (1 + 1e-4)))

        out.append(("weight", weight, "tok 0 k 0: w"))
        x = qsa_dump.f32s(d["logits"])[:256]
        pick = qsa_dump.u32s(d["n_ids"])[:8]
        top = max(pick, key=lambda e: x[e])
        best = max((e for e in range(256) if e not in pick), key=lambda e: x[e])
        if x[top] > x[best] + 1e-3:  # not a tie: swapping the top pick for the best unpicked expert is wrong

            def swap(d):
                j = pick.index(top)
                _both(d, "ids", lambda b: struct.pack_into("<I", b, 4 * j, best))

            out.append(("pick", swap, "unpicked prob"))
        out.append(("ids sentinel", _word0("ids", 8 * n_tok), "ids written past"))
        if dedup:
            out.append(
                ("dedup", lambda d: _both(d, "uid", lambda b: b.__setitem__(0, b[0] ^ 1)), "dedup tables differ")
            )
        else:
            out.append(("dedup sentinel", _word0("uid", 0), "dedup tables written"))
        return out
    case = next(c for c in ("comb_norm", "hc_norm", "pre_mix", "scale_silu", "quant", "swiglu") if c in d)
    n, mode, _, _ = qsa_dump.u32s(d[case])  # noqa: RUF059
    outs = [k[2:] for k in d if k.startswith("n_")]
    out = [("identity", lambda d: _both_native_flip(d, outs[0]), "native differs")]
    f32 = {
        "comb_norm": [("res", "res["), ("xn", "xn[")],
        "hc_norm": [("out", "out[")],
        "pre_mix": [("cur", "cur[")],
        "swiglu": [] if mode else [("out", "out:")],
    }.get(case, [])
    for k, e in f32:
        out.append((f"{k} f32 x20 tol", _f32_bump(k, 4e-4), e))
    q8 = case in ("comb_norm", "pre_mix", "scale_silu", "quant") or (case in ("hc_norm", "swiglu") and mode)
    if q8:
        out.append(("q8 d x10 tol", _q8_d("q8", 1e-5), ": d "))
        out.append(("q8 quant +-2", _q8_q("q8"), " q["))
    if case == "hc_norm" and not mode:
        out.append(("q8 sentinel", _word0("q8"), "q8 written"))
    if case == "swiglu":
        out.append(("sentinel", _word0("q8" if not mode else "out"), "written"))
    return out


def _both_native_flip(d, k):
    b = bytearray(d["n_" + k])
    b[1] ^= 0x01
    d["n_" + k] = bytes(b)


def check(d):
    if "logits" in d:
        return check_router(d, False)
    case = next(c for c in ("comb_norm", "hc_norm", "pre_mix", "scale_silu", "quant", "swiglu") if c in d)
    return check_elem(d, case, False)


def plant_all(path):
    base = qsa_dump.read(path)
    errs0, what = check(dict(base))
    if errs0:
        print(f"FAIL {what}: the unplanted dump fails ({errs0[0]})")
        return 1
    missed = 0
    pl = plants(base)
    for name, mutate, want in pl:
        d = dict(base)
        mutate(d)
        errs, _ = check(d)
        hit = [e for e in errs if want in e]
        ident = [e for e in errs if "native" in e and "translated" in e or "native differs" in e]
        ok = bool(hit) and (name == "identity" or not ident)
        print(f"  plant {name:18s} {'caught: ' + hit[0] if ok else 'MISSED (errors: ' + '; '.join(errs[:2]) + ')'}")
        missed += not ok
    print(f"DEC PLANTS {'CAUGHT' if not missed else 'MISSED'} {len(pl) - missed}/{len(pl)} {what}")
    return 1 if missed else 0


def main():
    if "--plant-all" in sys.argv:
        sys.exit(plant_all([a for a in sys.argv[1:] if not a.startswith("--")][0]))  # noqa: RUF015
    plant = "--plant" in sys.argv
    path = [a for a in sys.argv[1:] if a != "--plant"][0]  # noqa: RUF015
    d = qsa_dump.read(path)
    if "logits" in d:
        errs, what = check_router(d, plant)
    elif any(c in d for c in ("comb_norm", "hc_norm", "pre_mix", "scale_silu", "quant", "swiglu")):
        case = next(c for c in ("comb_norm", "hc_norm", "pre_mix", "scale_silu", "quant", "swiglu") if c in d)
        errs, what = check_elem(d, case, plant)
    else:
        sys.exit(f"{path}: unknown dump")
    for e in errs[:20]:
        print("  " + e)
    print(f"{'FAIL' if errs else 'PASS'} {what}" + (f" ({len(errs)} errors)" if errs else ""))
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
