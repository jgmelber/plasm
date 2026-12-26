# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""k_cb_qkv_tiles_mNNN_sS_ergo (QKV GEMM + q/k norm + RoPE + paged KV write of a large step in one dispatch) against a numpy reference
and against the kernels it replaces: the QKV GEMM picked by ergo_dense_sel.inc and k_cb_qkv_rope_paged_kv_fp8_ergo.

  python3 tests/qkv_tiles_test.py --krun KRUN --work DIR [--wrap "CMD ARGS"] [--build build] [--rows 256,512,998,1024,2042]
      [--check] [--big-pages] [--time] [--cold]

--check      rows of 6 requests of 7 rows and 1 to 4 longer ones, two layer kinds (RoPE + BF16 pages, no RoPE + FP8 pages), a page
             without memory, a dispatch with other weights in front (its partials must not show), two runs with the same bits,
             writes outside the rows' slots
--big-pages  page ids up to 131,071 (BF16 pages) and 1,048,575 (FP8 pages); also looks where a page would land with its offset cut
             to 30, 31 or 32 bits
--time       8 weight buffers in turn; --cold: a copy of every image for each as well
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qkv_fused_test import F32, FP8, KINDS, NOPG, Spec, cold_copy, current, dec, enc, reference, relerr

MPR = 192
TABLE = [
    (256, 128, 6),
    (320, 160, 6),
    (384, 192, 6),
    (448, 224, 6),
    (512, 128, 3),
    (640, 160, 3),
    (768, 192, 3),
    (896, 224, 3),
    (1024, 256, 3),
    (1152, 288, 3),
    (1280, 320, 3),
    (1536, 256, 2),
    (1728, 288, 2),
    (1920, 320, 2),
    (2112, 352, 2),
    (4096, 256, 3),
]  # cb_qkt_tbl of ergo_batch.asm


def tiles(M, full, fp8, mpr):
    rows, s = next((r, s) for m, r, s in TABLE if M <= m)
    stage = 18432 + 144 * rows
    a = [
        (0, "ptr", "A"),
        (8, "ptr", "B"),
        (16, "ptr", "part"),
        (24, "u32", M),
        (28, "u32", full),
        (32, "ptr", "meta"),
        (40, "ptr", "bt"),
        (48, "u32", mpr),
        (52, "f32", 1.0),
        (56, "ptr", "qrot"),
        (64, "ptr", "kp"),
        (72, "ptr", "vp"),
        (80, "ptr" if fp8 else "null", "ks"),
        (88, "ptr" if fp8 else "null", "vs"),
        (96, "ptr", "qn"),
        (104, "ptr", "kn"),
        (112, "ptr", "cnt"),
    ]
    return [
        dict(  # noqa: C408
            k=f"k_cb_qkv_tiles_m{rows}_s{s}_ergo",
            block=128,
            grid=-(-M // rows) * 20 * s,
            lds=min(8, 327680 // stage) * stage,
            kargs=128,
            args=a,
        )
    ]


def rows_of(M, rng, nreq):
    """(position, slot) of the rows: 6 requests of 7 rows, the rest over nreq requests"""
    n = [7] * 6 + [(M - 42) // nreq + (i < (M - 42) % nreq) for i in range(nreq)] if M > 60 else [M]
    slot = rng.permutation(len(n))
    p0 = [int(rng.integers(0, MPR * 16 - k)) for k in n]
    return np.concatenate([p + np.arange(k) for p, k in zip(p0, n)]), np.repeat(slot, n), len(n)


def check(a, big):
    rng, ok, Mm = np.random.default_rng(17), True, max(a.rows)
    qn, kn = [(1 + 0.3 * rng.standard_normal(128)).astype(F32) for _ in range(2)]
    s = Spec(a, "tbig" if big else "tchk")
    x, w = (
        enc((rng.standard_normal((Mm, 8192)) * 0.5).astype(F32)),
        enc((rng.standard_normal((2560, 8192)) / 90).astype(F32)),
    )
    s.arr("A", x), s.arr("B", w), s.arr("qn", qn), s.arr("kn", kn)
    s.arr("Bx", enc((rng.standard_normal((2560, 8192)) / 60).astype(F32)))
    (
        s.buf("C", Mm * 10240),
        s.buf("part", 160 << 20),
        s.buf("tdone", 65536),
        s.buf("cnt", 65536),
        s.buf("qrot", (Mm + 1) * 8192),
    )
    Y = (dec(x) @ dec(w).T).reshape(Mm, 20, 128)
    npg = {0: 131072, 1: 1048576} if big else {0: 4096, 1: 4096}
    size = max(npg[0] * 8192, npg[1] * 4096)
    for n, z in (("kp", size), ("vp", size), ("ks", npg[1] * 128), ("vs", npg[1] * 128)):
        s.buf(n, z)
    out = []
    for i, (M, kind) in enumerate((M, k) for M in a.rows for k in ("rope+bf16", "nope+fp8")):
        (full, fp8), N = KINDS[kind], npg[KINDS[kind][1]]
        pos, slot, nreq = rows_of(M, rng, 1 + (M + i) % 4)
        need = np.unique(slot * MPR + (pos >> 4))
        ids = np.array(
            sorted({p for b in range(12, 21) for p in (2**b - 1, 2**b, 2**b + 1) if p < N} | {0, 1, N - 2, N - 1})
        )
        ids = np.concatenate([ids, np.setdiff1d(rng.permutation(N)[: len(need) + 64], ids)])[: max(len(need), len(ids))]
        bt = np.full(nreq * MPR, NOPG, np.uint32)
        bt[need] = rng.permutation(ids)[: len(need)]
        bt[need[0]] = N - 1 if N - 1 not in bt[need] else bt[need[0]]
        bt[slot[M // 2] * MPR + (pos[M // 2] >> 4)] = NOPG
        assert (
            (slot * MPR + (pos >> 4)).max() < len(bt)
            and len(np.unique(bt[need])) == len(need)
            and bt[bt != NOPG].max() < N
        )
        s.arr(f"meta{i}", pos.astype(np.uint64) | (slot.astype(np.uint64) << np.uint64(32))), s.arr(f"bt{i}", bt)
        sub, pb = {"meta": f"meta{i}", "bt": f"bt{i}"}, 4096 if fp8 else 8192
        pages = np.unique(bt[bt != NOPG])
        pages = np.unique(np.concatenate([pages] + [pages % (2**b // pb) for b in (30, 31, 32)]))
        o = {}
        for ver in ("cur", "new", "again"):
            seq = (current if ver == "cur" else tiles)(M, full, fp8, MPR)
            if ver == "new":
                s.run(seq[0], dict(sub, B="Bx"))
            if ver != "again":
                s.clear("kp", "vp", "ks", "vs")
            s.clear("qrot")
            for d in seq:
                s.run(d, sub)
            o[ver] = (
                s.dump("qrot", 0, (M + 1) * 8192),
                [
                    [s.dump(n, int(p) * z, z) for p in pages]
                    for n, z in (("kp", pb), ("vp", pb), ("ks", 128), ("vs", 128))
                ],
            )
        out.append((M, kind, pos, slot, bt, pages, o))
    s.go()
    for M, kind, pos, slot, bt, pages, o in out:
        full, fp8 = KINDS[kind]
        q, k, v = reference(Y[:M], pos, full, qn, kn)
        pg = bt[slot * MPR + (pos >> 4)]
        hit = pg != NOPG
        idx, sl, e, raw, n = np.searchsorted(pages, pg[hit]), pos[hit] & 15, {}, {}, len(pages)
        used = np.zeros((n, 16), bool)
        used[idx, sl] = True
        for ver, (fq, kv) in o.items():
            r = raw[ver] = [np.concatenate([np.fromfile(f, np.uint8) for f in fs]) for fs in kv] + [
                np.fromfile(fq, F32)
            ]
            e[ver], stray = [relerr(r[4][: M * 2048].reshape(M, 16, 128), q)], int(r[4][M * 2048 :].any())
            for j, ref in ((0, k), (1, v)):
                if fp8:
                    sc = r[j + 2].view(F32).reshape(n, 2, 16)
                    g = FP8[r[j].reshape(n, 16, 2, 128)[idx, sl]] * sc[idx, :, sl][..., None]
                    stray += int((sc.any(1) & ~used).sum())
                else:
                    g = dec(r[j].view(np.uint16)).reshape(n, 16, 2, 128)[idx, sl]
                    stray += int(r[j + 2].any())
                e[ver].append(relerr(g, ref[hit]))
                stray += int((r[j].reshape(n, 16, -1).any(-1) & ~used).sum())
            e[ver].append(stray)
        same = all((x == y).all() for x, y in zip(raw["new"], raw["again"]))
        good = e["new"][0] < 2e-4 and max(e["new"][1:3]) < (4e-2 if fp8 else 5e-3) and e["new"][3] == 0 and same
        ok &= bool(good)
        nd = sum(int((raw["cur"][j] != raw["new"][j]).sum()) for j in range(2))
        dq = float(np.abs(raw["cur"][4] - raw["new"][4]).max())
        print(
            f"M {M:4d} {kind:9s} error q/k/v current {e['cur'][0]:.1e} {e['cur'][1]:.1e} {e['cur'][2]:.1e}, new {e['new'][0]:.1e} "
            f"{e['new'][1]:.1e} {e['new'][2]:.1e}; stray {e['cur'][3]}/{e['new'][3]}; new - current: q {dq:.1e}, {nd} of "
            f"{2 * int(hit.sum()) * (256 if fp8 else 512)} KV bytes; largest page {int(pg[hit].max())}; twice the same bits: {same}"
            + ("" if good else "   BAD")
        )
    print("ALL OK" if ok else "FAILED")
    return ok


def timing(a):
    NW, rng, Mm = 8, np.random.default_rng(1), max(a.rows)
    s = Spec(a, "ttime")
    s.arr("A", enc((rng.standard_normal((Mm, 8192)) * 0.5).astype(F32)))
    s.L += [f"buf B{i} {2560 * 8192 * 2} u16 0x3c00" for i in range(NW)]
    (
        s.buf("C", Mm * 10240),
        s.buf("part", 160 << 20),
        s.buf("tdone", 65536),
        s.buf("cnt", 65536),
        s.buf("qrot", Mm * 8192),
    )
    s.arr("qn", np.ones(128, F32)), s.arr("kn", np.ones(128, F32)), s.arr("bt", np.arange(10 * MPR, dtype=np.uint32))
    for n, z in (("kp", 8192), ("vp", 8192), ("ks", 128), ("vs", 128)):
        s.buf(n, 10 * MPR * z)
    tag = []
    for M in a.rows:
        pos, slot, _ = rows_of(M, rng, 2)
        s.arr(f"meta{M}", pos.astype(np.uint64) | (slot.astype(np.uint64) << np.uint64(32)))
        for kind in ("rope+bf16", "nope+fp8"):
            for f in (current, tiles):
                s.L.append("stage clear")
                for i in range(NW):
                    for d in f(M, *KINDS[kind], MPR):
                        s.kern(d, {"B": f"B{i}", "meta": f"meta{M}"}, cold_copy(a, d["k"], i) if a.cold else None)
                        s.L.append("stage")
                s.L.append("timestaged 3 40")
                tag.append((M, kind, len(s.L)))
    r = s.go()
    for (M, kind, l0), (_, _, l1) in zip(tag[0::2], tag[1::2]):
        print(
            f"M {M:4d} {kind:9s} current {r[l0] / NW:6.2f} us, new {r[l1] / NW:6.2f} us, saved {(r[l0] - r[l1]) / NW:5.2f} us"
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--krun", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--dry", action="store_true", help="write the specs, run nothing")
    p.add_argument("--wrap", default="", help="command in front of krun (GPU selection, lock)")
    p.add_argument("--build", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
    p.add_argument("--rows", default="256,512,998,1024,2042", type=lambda x: [int(i) for i in x.split(",")])
    for f in ("check", "big-pages", "time", "cold"):
        p.add_argument("--" + f, action="store_true")
    a = p.parse_args()
    os.makedirs(a.work, exist_ok=True)
    ok = True
    if a.check:
        ok &= check(a, False)
    if a.big_pages:
        ok &= check(a, True)
    if a.time:
        timing(a)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
