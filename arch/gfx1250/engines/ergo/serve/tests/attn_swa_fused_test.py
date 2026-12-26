# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""k_cb_attn_swa_fused_pN_ergo (sliding-window attention of a small step in one dispatch) against a numpy reference and against
the pair it replaces: k_cb_attn_bf16kvw_q8_ergo with 4 KV splits and k_cb_gqa_splitkv_merge_bf16_ergo.

  python3 tests/attn_swa_fused_test.py --krun KRUN --work DIR [--wrap "CMD ARGS"] [--build build] [--check] [--big-pages]
      [--chain] [--time] [--cold] [--images p4,p6] [--tiles 1,3,6,10,14,20]

--check      tiles of 1 to 8 rows, contexts from 0 tokens to the end of the block table, every alignment of the window start to a page
--big-pages  the same with page ids up to 131,071 (byte offsets of 1 GiB)
--chain      k_cb_qkv_fused_rNN_ergo, then this kernel over the pages it has just written, four layers with different inputs in one
             submission, against the same chain of the current kernels
--time       tiles of 7 rows, 12 layers back to back; --cold: as in qkv_fused_test.py
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qkv_fused_test as Q
from qkv_fused_test import F32, Spec, cold_copy, dec, enc

WIN, MPR, ML = 512, 512, 512 << 20
WAVES = {"p4": 18, "p6": 12}  # workgroups a (tile, KV head)
NPAGE = 2048  # pages with contents


def current(M, nt, ns=4):
    a = [
        (0, "ptr", "part"),
        (8, "ptr", f"part {ML}"),
        (16, "ptr", "q"),
        (24, "ptr", "kp"),
        (32, "ptr", "vp"),
        (40, "null", None),
        (48, "null", None),
        (56, "ptr", "bt"),
        (64, "ptr", "tiles"),
        (76, "u32", MPR),
        (80, "u32", WIN),
        (84, "u32", M),
        (88, "u32", ns),
        (96, "null", None),
    ]
    b = [
        (0, "ptr", "out"),
        (8, "ptr", "part"),
        (16, "ptr", f"part {ML}"),
        (24, "null", None),
        (32, "u32", M * 16),
        (36, "u32", ns),
        (40, "null", None),
    ]
    return [
        dict(k="k_cb_attn_bf16kvw_q8_ergo", block=64, grid=nt * ns * 2, lds=215040, kargs=112, args=a),  # noqa: C408
        dict(k="k_cb_gqa_splitkv_merge_bf16_ergo", block=32, grid=M * 16, lds=0, kargs=48, args=b),  # noqa: C408
    ]


def fused(nt, im):
    a = [
        (0, "ptr", "out"),
        (8, "ptr", "part"),
        (16, "ptr", "q"),
        (24, "ptr", "kp"),
        (32, "ptr", "vp"),
        (40, "ptr", "cnt"),
        (56, "ptr", "bt"),
        (64, "ptr", "tiles"),
        (76, "u32", MPR),
        (80, "u32", WIN),
    ]
    return [dict(k=f"k_cb_attn_swa_fused_{im}_ergo", block=32, grid=nt * 2 * WAVES[im], lds=0, kargs=96, args=a)]  # noqa: C408


def pages_of(p0, m):
    return range(max(0, p0 + 1 - WIN) >> 4, (p0 + m - 1 >> 4) + 1)


def make_case(rng, ms, pos, ids):
    """tiles {first row, first position, request, rows}, block table with random distinct pages of ids, queries"""
    nt, M = len(ms), int(sum(ms))
    tiles = np.stack([np.cumsum(ms) - ms, pos, rng.permutation(nt), ms], 1).astype(np.uint32)
    bt = np.full((nt, MPR), 0xFFFFFFFF, np.uint32)
    need = [(int(t[2]), p) for t in tiles for p in pages_of(int(t[1]), int(t[3]))]
    pick = rng.permutation(len(ids))[: len(need)]
    pick[0] = len(ids) - 1  # the pool's last page is always in use
    assert len(np.unique(pick)) >= len(need) - 1 and max(p for _, p in need) < MPR and len(need) <= len(ids)
    for (r, p), i in zip(need, pick):
        bt[r, p] = ids[i]
    q = (rng.standard_normal((M, 16, 128)) * rng.uniform(0.3, 3, (M, 16, 1))).astype(F32)
    return dict(M=M, nt=nt, tiles=tiles, bt=bt, q=q)  # noqa: C408


def reference(c, ids, K, V):
    """softmax over the keys max(0, p + 1 - 512) .. p in f64, BF16 queries as in the kernels"""
    Q, out = dec(enc(c["q"])).astype(np.float64), np.zeros((c["M"], 16, 128))
    for t0, p0, slot, m in c["tiles"].astype(np.int64):
        for j in range(m):
            keys = np.arange(max(0, p0 + j + 1 - WIN), p0 + j + 1)
            pg = np.searchsorted(ids, c["bt"][slot, keys >> 4])
            for g in (0, 1):
                s = K[pg, keys & 15, g] @ Q[t0 + j, g * 8 : g * 8 + 8].T / np.sqrt(128)
                p = np.exp(s - s.max(0))
                out[t0 + j, g * 8 : g * 8 + 8] = (p.T @ V[pg, keys & 15, g]) / p.sum(0)[:, None]
    return out


def pool(s, n, ids, x, npage):
    p = f"{s.a.work}/{s.name}_{n}.bin"  # sparse: only the pages in use take room
    with open(p, "wb") as f:
        f.truncate(npage * 8192)
        for i, d in zip(ids, x):
            f.seek(int(i) * 8192)
            f.write(d.tobytes())
    s.L.append(f"buf {n} {npage * 8192} file {p}")


def check(a, big):
    rng, ok, npage = np.random.default_rng(11), True, 131072 if big else NPAGE
    s = Spec(a, "abig" if big else "achk")
    ids = np.arange(NPAGE)
    if big:  # around every power of two, and random ones
        ids = np.array(
            [p for b in range(11, 18) for p in (2**b - 1, 2**b, 2**b + 1) if p < npage] + [0, 1, npage - 2, npage - 1]
        )
        ids = np.unique(np.concatenate([ids, rng.permutation(npage)[: NPAGE - len(ids)]]))
    K = enc(rng.standard_normal((len(ids), 16, 2, 128)).astype(F32))
    V = enc((rng.standard_normal((len(ids), 16, 2, 128)) * 2).astype(F32))
    pool(s, "kp", ids, K, npage), pool(s, "vp", ids, V, npage)
    s.buf("part", 640 << 20), s.buf("cnt", 8192), s.buf("out", 257 * 4096)
    cases = [
        ("1 row", [1], [0]),
        ("1 row", [1], [700]),
        ("8 rows", [8], [0]),
        ("8 rows", [8], [506]),
        ("7 rows", [7], [8000]),
    ]
    cases += [("table end", [8], [MPR * 16 - 8]), ("table end", [7, 7, 1], [MPR * 16 - 24, MPR * 16 - 8, MPR * 16 - 1])]
    cases += [(f"{t} x 7 rows", [7] * t, rng.integers(520, 8000, t)) for t in (1, 3, 6, 10, 14, 20, 28, 32)]
    cases += [
        ("window start", [8] * 16, 512 + np.arange(16)),
        ("window start", [7] * 16, 528 + np.arange(16)),
        ("32 x 8 rows", [8] * 32, 490 + np.arange(32)),
        ("window filling", [8] * 16, 496 + np.arange(16)),
        ("short", [7] * 16, 9 * np.arange(16)),
    ]
    cases += [("mixed", rng.integers(1, 9, t), rng.integers(0, 1200, t)) for t in (2, 9, 25, 32)]
    out = []
    for i, (name, ms, pos) in enumerate(cases):
        c = make_case(rng, np.array(ms), np.array(pos), ids)
        for n in ("q", "bt", "tiles"):
            s.arr(f"{n}{i}", c[n])
        sub, o = {n: f"{n}{i}" for n in ("q", "bt", "tiles")}, {}
        for ver in ["current"] + a.images:
            s.clear("out")
            for d in current(c["M"], c["nt"]) if ver == "current" else fused(c["nt"], ver):
                s.run(d, sub)
            o[ver] = s.dump("out", 0, 257 * 4096)
        out.append((name, pos, c, o))
    s.go()
    Kd, Vd = dec(K).astype(np.float64), dec(V).astype(np.float64)
    for name, pos, c, o in out:
        ref, M = reference(c, ids, Kd, Vd), c["M"]
        line, base = [], None
        for ver, f in o.items():
            r = np.fromfile(f, np.uint16)
            x = dec(r[: M * 2048].reshape(M, 16, 128)).astype(np.float64)
            e = np.abs(x - ref).max(-1) / np.abs(ref).max(-1)  # a row and head, relative to its largest element
            base = x if base is None else base
            stray, good = int(r[M * 2048 :].any()), bool(np.isfinite(x).all() and e.max() < 1.2e-2)
            d = float((np.abs(x - base).max(-1) / np.abs(ref).max(-1)).max())
            line.append(
                f"{ver} {e.max():.1e} / {e.mean():.1e}"
                + ("" if ver == "current" else f", to current {d:.1e}")
                + (" STRAY" if stray else "")
            )
            if ver != "current":
                ok &= good and not stray
                line[-1] += "" if good and not stray else "   BAD"
        print(
            f"{name:15s} M {M:3d}, {c['nt']:2d} tiles, positions {min(pos)}..{max(pos)}: error max / mean "
            + "; ".join(line)
        )
    print("ALL OK" if ok else "FAILED")
    return ok


def chain(a):
    ok, NL = True, 4
    for ms, pos in (
        ([7] * 6, [0, 3, 20, 600, 777, 900]),
        ([7, 1, 4, 8, 7, 2], [0, 9, 1, 503, 511, 40]),
        ([7] * 20, [37 * i % 950 for i in range(20)]),
    ):
        rng, M, nt = np.random.default_rng(5), sum(ms), len(ms)
        s, ids = Spec(a, "achain"), np.arange(NPAGE)
        c = make_case(rng, np.array(ms), np.array(pos), ids)
        for n in ("kp", "vp"):
            s.arr(n, enc(rng.standard_normal((NPAGE, 16, 2, 128)).astype(F32)))
        for i in range(NL):
            s.arr(f"A{i}", enc((rng.standard_normal((M, 8192)) * 0.5).astype(F32)))
            s.buf(f"cur{i}", M * 4096), s.buf(f"new{i}", M * 4096)
        s.arr("B", enc((rng.standard_normal((2560, 8192)) / 90).astype(F32)))
        for n, z in (
            ("C", M * 10240),
            ("part", 640 << 20),
            ("tdone", 65536),
            ("qrot", M * 8192),
            ("ks", 4096),
            ("vs", 4096),
            ("cnt", 4096),
            ("cnt2", 8192),
        ):
            s.buf(n, z)
        meta = np.zeros(M + 240, np.uint64)
        for t0, p0, slot, m in c["tiles"].tolist():
            meta[t0 : t0 + m] = np.arange(p0, p0 + m, dtype=np.uint64) | np.uint64(slot << 32)
        s.arr("meta", meta), s.arr("bt", c["bt"]), s.arr("tiles", c["tiles"])
        for n in ("qn", "kn"):
            s.arr(n, (1 + 0.3 * rng.standard_normal(128)).astype(F32))
        im, f = "p4" if M <= 104 else "p6", {}
        for ver in ("cur", "new"):
            s.L.append("stage clear")
            for i in range(NL):
                seq = (
                    Q.current(M, 0, 0, MPR) + current(M, nt) if ver == "cur" else Q.fused(M, 0, 0, MPR) + fused(nt, im)
                )
                for d in seq:
                    at = "attn" in d["k"] or "merge" in d["k"]
                    s.kern(d, {"q": "qrot", "cnt": "cnt2", "out": f"{ver}{i}"} if at else {"A": f"A{i}"})
                    s.L.append("stage")
            s.L.append("timestaged 1 5")
            f[ver] = (len(s.L), [s.dump(f"{ver}{i}", 0, M * 4096) for i in range(NL)])
        t = s.go()
        x, y = [np.stack([dec(np.fromfile(p, np.uint16)).reshape(M, 16, 128) for p in f[v][1]]) for v in ("cur", "new")]
        e, o = [float((np.abs(z - x).max(-1) / np.abs(x).max(-1)).max()) for z in (y, np.roll(x, 1, 0))]
        good = np.isfinite(y).all() and e < 2e-2
        ok &= bool(good)
        print(
            f"chain M {M:3d}, {nt} tiles: new to current {e:.1e} (one layer to the next {o:.1e}); a layer {t[f['cur'][0]] / NL:.2f} -> "
            f"{t[f['new'][0]] / NL:.2f} us" + ("" if good else "   BAD")
        )
    print("ALL OK" if ok else "FAILED")
    return ok


def timing(a):
    NL, tiles = 12, [int(x) for x in a.tiles.split(",")]
    rng, nt = np.random.default_rng(3), max(tiles)
    s, ids = Spec(a, "atime"), np.arange(NPAGE)
    c = make_case(rng, np.full(nt, a.tile_rows), 700 + rng.integers(0, 300, nt), ids)
    for n in ("kp", "vp"):
        x = enc(rng.standard_normal((NPAGE, 16, 2, 128)).astype(F32))
        x.tofile(f"{a.work}/atime_{n}.bin")
        s.L += [f"buf {n}{i} {x.nbytes} file {a.work}/atime_{n}.bin" for i in range(NL)]
    for n in ("q", "bt", "tiles"):
        s.arr(n, c[n])
    s.buf("part", 640 << 20), s.buf("cnt", 65536), s.buf("out", 257 * 4096)
    tag = []
    for t in tiles:
        for ver in ["current"] + a.images:
            s.L.append("stage clear")
            for i in range(NL):
                for d in current(t * a.tile_rows, t) if ver == "current" else fused(t, ver):
                    s.kern(d, {"kp": f"kp{i}", "vp": f"vp{i}"}, cold_copy(a, d["k"], i) if a.cold else None)
                    s.L.append("stage")
            s.L.append("timestaged 3 40")
            tag.append((t, ver, len(s.L)))
    r = s.go()
    for t in tiles:
        x = {v: r[ln] / NL for tt, v, ln in tag if tt == t}
        print(
            f"{t:3d} tiles, {t * a.tile_rows:3d} rows: current {x['current']:6.2f} us"
            + "".join(f", {v} {x[v]:6.2f} us (saved {x['current'] - x[v]:5.2f})" for v in a.images)
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--krun", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--dry", action="store_true", help="write the specs, run nothing")
    p.add_argument("--wrap", default="", help="command in front of krun (GPU selection, lock)")
    p.add_argument("--build", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
    p.add_argument("--images", default="p4,p6", type=lambda x: x.split(","))
    p.add_argument("--tiles", default="1,3,6,10,14,20,28,32", help="tile counts of --time")
    p.add_argument("--tile-rows", type=int, default=7)
    for f in ("check", "big-pages", "chain", "time", "cold"):
        p.add_argument("--" + f, action="store_true")
    a = p.parse_args()
    os.makedirs(a.work, exist_ok=True)
    ok = True
    if a.check:
        ok &= check(a, False)
    if a.big_pages:
        ok &= check(a, True)
    if a.chain:
        ok &= chain(a)
    if a.time:
        timing(a)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
