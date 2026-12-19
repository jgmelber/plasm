#!/usr/bin/env python3
"""check_dec.py [--plant] <dump> - check a gpu_test_dec dump.

1. Identity: every output of the native kernel (n_*) EQUALS the translated Plasm kernel's (t_*) byte for byte,
   including the entries neither may write (they keep the 0xA5 sentinel). This is what keeps the engine's
   tokens identical.
2. Reference (on the native outputs):
   router: float64 softmax; the 8 picks are distinct, each pick's probability is >= every unpicked one (up to
     f32 rounding), the weights equal p_k / sum(p) within 1e-5 relative; dedup tables exactly equal the
     first-appearance deduplication of the picked ids (mask bit tok, slot nibble slot << 4*tok, unused entries
     0xFFFFFFFF / 0 / 0, entries 48.. untouched).
--plant corrupts one native output value in memory and must FAIL."""

import math
import os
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


def main():
    plant = "--plant" in sys.argv
    path = [a for a in sys.argv[1:] if a != "--plant"][0]
    d = qsa_dump.read(path)
    if "logits" in d:
        errs, what = check_router(d, plant)
    else:
        sys.exit(f"{path}: unknown dump")
    for e in errs[:20]:
        print("  " + e)
    print(f"{'FAIL' if errs else 'PASS'} {what}" + (f" ({len(errs)} errors)" if errs else ""))
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
