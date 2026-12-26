# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""P2 (heads) alone, or P1 + P2 (--phases 1-2), on the CPU emulator: QH, KVN and the KV pages against numpy, sliding and global.

  test_heads.py WORKDIR [--phases 2-2] [--types sliding,global] [--pos 1000] [--M ..] [--flag ..] [--waitcheck]

The expected values use the engine's RoPE (F32 angle, gen_qkv_fused.py), which differs from the exact one at long contexts."""

import sys

import numpy as np
import test_qkv as T
from mono.heads import FREQ
from test_qkv import ref, spec

F32 = np.float32


def rope_engine(x, pos):
    """ref.rope() with the angle as the kernels round it: fract(F32(F32(pos) * f) * F32(1 / 2 pi))"""
    f = np.array(FREQ, np.uint32).view(F32)
    a = (np.asarray(pos, F32)[:, None] * f).astype(F32)
    a = (a * F32(0.15915494)).astype(F32)
    a = (a - np.floor(a)).astype(np.float64) * 2 * np.pi
    c, s = np.cos(a)[:, None], np.sin(a)[:, None]
    o = np.empty_like(x)
    o[..., 0::2], o[..., 1::2] = x[..., 0::2] * c - x[..., 1::2] * s, x[..., 1::2] * c + x[..., 0::2] * s
    return o


def requests(M, pos):
    """2 rows, then up to 8 a request, positions around `pos` so that pages and page borders vary"""
    out, left = [], M
    for i in range(M):
        if not left:
            break
        n = min(2 if i == 0 else 8, left)
        p = max(0, pos + 37 * i - 9)
        out.append((p if i % 2 == 0 else p // 16 * 16 + 13, n))  # 3 rows in one page, the others in the next
        left -= n
    return out


def check(m, r, M, glob, qpp, qn, kn, name, tol):
    keep, ref.rope = ref.rope, rope_engine
    try:
        want = ref.p2_heads(qpp, m.pos, qn, kn, glob)
    finally:
        ref.rope = keep
    f, ok = ref.unbf, True
    ok &= spec.check(f"{name}: QH", f(r.get("QH")), f(want["QH"]), rel=2**-7, abs_=tol)
    amax = np.abs(np.concatenate([qpp[16:]])).max()
    step = lambda x: np.abs(f(x)).max(-1, keepdims=True) / 440 * (0.5 if glob else 0) + tol * max(1, amax)
    got = r.get("KVN")
    ok &= spec.check(f"{name}: KVN", f(got), f(want["KVN"]), rel=2**-3 if glob else 2**-7, abs_=step(want["KVN"]))
    kv, bad, none = r.kv(), 0, 0
    for i, e in enumerate(kv):
        if e is None:
            none += 1
            continue
        for k, (code, sc) in enumerate(e):  # what a later step reads from the page = KVN, bit for bit
            back = ref.bf(ref.E4M3[code] * sc[:, None].astype(np.float64)) if glob else code
            bad += int((back != got[i, 2 * k : 2 * k + 2]).sum())
            if glob:
                w = want["Ks" if k == 0 else "Vs"][i]
                bad += int((np.abs(sc / w - 1) > 1e-3).sum())
    print(
        f"{'FAIL' if bad else 'ok  '} {name}: {len(kv) - none} rows in the pages equal KVN, {none} rows without a page, {bad} wrong values"
    )
    ok &= not bad
    # nothing else in the planes may change
    p = m.kv_pages
    for n in ("K", "V") + (("Ks", "Vs") if glob else ()):
        after = np.fromfile(r.outs[(n, 0)], p[n].dtype).reshape(p[n].shape).copy()
        for i in range(M):
            page, s = p["bt"][m.slot[i], m.pos[i] >> 4], int(m.pos[i] & 15)
            if page != 0xFFFFFFFF:
                if n[1:]:
                    after[page, :, s] = p[n][page, :, s]
                else:
                    after[page, s] = p[n][page, s]
        if after.tobytes() != p[n].tobytes():
            ok = False
            print(f"FAIL {name}: {n} changed outside the {M} rows")
    if not glob and any(np.fromfile(r.outs[(n, 0)], F32).tobytes() != p[n].tobytes() for n in ("Ks", "Vs")):
        ok = False
        print(f"FAIL {name}: scales written on a sliding layer")
    return ok & T.empty_rows(r, "QH", M) & T.empty_rows(r, "KVN", M)


def main():
    A = T.args(__doc__, phases="2-2", types="sliding,global", pos=1000)
    lo, hi = map(int, A.phases.split("-"))
    img = f"{A.work}/p{lo}_{hi}_{A.flag}.bin"
    T.build((lo, hi), img, A.flag, not A.no_poison)
    rng, ok = np.random.default_rng(2), True
    qn, kn = (rng.uniform(0.6, 1.4, 128).astype(F32) for _ in range(2))
    W = ref.bf(rng.standard_normal((2560, ref.H), F32) / 90)
    for glob in ("global" in A.types,) if "," not in A.types else (False, True):
        for M in A.rows:
            m = spec.Mono(
                f"{A.work}/M{M}_{'gl' if glob else 'sl'}_{A.phases}_{A.flag}",
                M=M,
                seq=A.seq,
                flags=A.flags,
                is_glob=glob,
                reqs=requests(M, A.pos),
            )
            if M >= 7:
                m.bt_missing = ((1, (int(m.pos[2]) >> 4) + 1),)
            m.weights(dict(q_norm=qn, k_norm=kn))  # noqa: C408
            name = f"P{A.phases} M={M} {'global' if glob else 'sliding'}"
            if lo == 1:
                x = ref.bf(rng.standard_normal((M, ref.H), F32))
                m.put("x_bf16", x, nan=True)
                m.weights(dict(wqkv=W))  # noqa: C408
                qpp, tol = ref.p1_qkv(x, W), 1e-5
            else:
                qpp = (rng.standard_normal((20, M, 16, 128), F32) * F32(0.3)).astype(F32)
                if M >= 8:
                    qpp[17:19, 3] = 0  # amax = 0: scale 1
                m.put("QPP", qpp, nan=True)
                tol = 2e-6
            r = m.run(img, phases=(lo, hi), dump=["QH", "KVN", "KV"])
            ok &= check(m, r, M, glob, qpp, qn, kn, name, tol)
            if A.waitcheck:
                ok &= m.waitcheck(img) == 0
    print("PASS" if ok else "FAIL")
    return not ok


if __name__ == "__main__":
    sys.exit(main())
