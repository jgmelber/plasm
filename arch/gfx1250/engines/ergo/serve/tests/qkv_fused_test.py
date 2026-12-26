# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""k_cb_qkv_fused_rNN_ergo (QKV GEMM + q/k norm + RoPE + paged KV write in one dispatch, M <= 224) against a numpy reference
and against the kernels it replaces: the QKV GEMM picked by ergo_dense_sel.inc and k_cb_qkv_rope_paged_kv_fp8_ergo.

  python3 tests/qkv_fused_test.py --krun KRUN --work DIR [--wrap "CMD ARGS"] [--build build] [--rows 7,42,...]
      [--check] [--big-pages] [--time] [--cold]

--check      three layer kinds (RoPE + BF16 pages, no RoPE + FP8 pages, RoPE + FP8 pages), rows without a page, dispatches with
             other weights in between (partials left over must not show), writes outside the rows' slots
--big-pages  page ids up to 131,071 (BF16 pages) and 1,048,575 (FP8 pages): byte offsets of 1 and 4 GiB
--time       both sequences back to back, 12 weight buffers in turn; --cold: 12 copies of every image as well (in the engine
             other kernels run between two uses), INST_PREF_SIZE as kfd_mgpu_set_inst_pref sets it
"""

import argparse
import os
import re
import shlex
import struct
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dense_gemm_bench as D
from kernel_tests import E4M3

enc, dec, F32 = D.bf16_encode, D.bf16_decode, np.float32
NOPG = 0xFFFFFFFF
NREQ = 64  # requests the page pool of --check has room for
FP8 = np.concatenate([np.asarray(E4M3[:128], np.float64), -np.asarray(E4M3[:128], np.float64)])
KINDS = {"rope+bf16": (0, 0), "nope+fp8": (1, 1), "rope+fp8": (0, 1)}  # is_full_attn, FP8 pool


class Spec:
    def __init__(self, a, name):
        self.a, self.name, self.L = a, name, ["gpus 1", "on 0"]

    def buf(self, n, size):
        self.L.append(f"buf {n} {size} zero")

    def arr(self, n, x):
        p = f"{self.a.work}/{self.name}_{n}.bin"
        x.tofile(p)
        self.L.append(f"buf {n} {x.nbytes} file {p}")

    def clear(self, *names):
        self.L += [f"load {n} /dev/null" for n in names]

    def kern(self, d, sub={}, image=None):  # noqa: B006
        self.L += [
            f"kernel {image or self.a.build + '/' + d['k'] + '.bin'}",
            f"block {d['block']}",
            f"grid {d['grid']}",
            f"lds {d['lds']}",
            f"kargs {d['kargs']}",
        ]
        for off, t, v in d["args"]:
            self.L.append(f"arg {off} null" if t == "null" else f"arg {off} {t} {sub.get(v, v)}")

    def run(self, d, sub={}):  # noqa: B006
        self.kern(d, sub)
        self.L.append("run")

    def dump(self, n, off, size):
        p = f"{self.a.work}/{self.name}_{n}_{len(self.L)}.out"
        self.L.append(f"dump {n} {p} {off} {size}")
        return p

    def go(self):
        p = f"{self.a.work}/{self.name}.spec"
        open(p, "w").write("\n".join(self.L) + "\n")  # noqa: SIM115
        if self.a.dry:
            sys.exit(f"wrote {p}")
        r = subprocess.run(shlex.split(self.a.wrap) + [self.a.krun, p], capture_output=True, text=True)  # noqa: PLW1510
        if r.returncode:
            sys.exit(f"krun: exit status {r.returncode}\n{r.stdout[-800:]}\n{r.stderr[-800:]}")
        return {int(m[1]): float(m[2]) for m in re.finditer(r"timestaged line (\d+): ([\d.]+) us", r.stdout)}


def current(M, full, fp8, mpr):
    a = [
        (0, "ptr", "C"),
        (8, "ptr", "qrot"),
        (16, "null", None),
        (24, "ptr", "kp"),
        (32, "ptr", "vp"),
        (40, "ptr", "meta"),
        (48, "ptr", "bt"),
        (56, "u32", M),
        (60, "u32", 16),
        (64, "u32", 2),
        (68, "u32", full),
        (72, "u32", mpr),
        (76, "f32", 1.0),
        (80, "ptr" if fp8 else "null", "ks"),
        (88, "ptr" if fp8 else "null", "vs"),
        (96, "ptr", "qn"),
        (104, "ptr", "kn"),
    ]
    return D.plan_for("sel", "qkv", M, None)[1] + [
        dict(k="k_cb_qkv_rope_paged_kv_fp8_ergo", block=256, grid=M, lds=0, kargs=112, args=a)  # noqa: C408
    ]


def fused(M, full, fp8, mpr):
    nrb = (M + 15) // 16
    stage = 128 * 144 + nrb * 16 * 144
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
            k=f"k_cb_qkv_fused_r{nrb:02d}_ergo",
            block=128,
            grid=240,
            lds=min(11, 327680 // stage) * stage,
            kargs=128,
            args=a,
        )
    ]


def reference(y, pos, full, qn, kn):
    """y: [M, 20, 128] -> q, k, v"""
    y = y.astype(np.float64)
    n = y / np.sqrt((y**2).mean(-1, keepdims=True) + 1e-12)
    q, k, v = n[:, :16] * qn, n[:, 16:18] * kn, y[:, 18:]
    if not full:
        an = pos[:, None] * 1e6 ** (-2 * np.arange(64) / 128)
        c, s = np.cos(an)[:, None], np.sin(an)[:, None]
        q, k = [
            np.stack([z[..., 0::2] * c - z[..., 1::2] * s, z[..., 1::2] * c + z[..., 0::2] * s], -1).reshape(z.shape)
            for z in (q, k)
        ]
    return q, k, v


def rows_of(M, rng, mpr):
    pos, slot, t, r = np.zeros(M, np.int64), np.zeros(M, np.int64), 0, 0
    while t < M:
        n = min(int(rng.integers(1, 9)), M - t)
        pos[t : t + n], slot[t : t + n] = rng.integers(0, mpr * 16 - 8) + np.arange(n), r
        t, r = t + n, r + 1
    return pos, slot, r


def setup(s, a, rng, Mm, qn, kn):
    x = enc((rng.standard_normal((Mm, 8192)) * 0.5).astype(F32))
    w = enc((rng.standard_normal((2560, 8192)) / 90).astype(F32))
    s.arr("A", x), s.arr("B", w), s.arr("qn", qn), s.arr("kn", kn)
    s.arr("Bx", enc((rng.standard_normal((2560, 8192)) / 60).astype(F32)))
    (
        s.buf("C", Mm * 2560 * 4),
        s.buf("part", 64 << 20),
        s.buf("tdone", 65536),
        s.buf("cnt", 4096),
        s.buf("qrot", Mm * 8192),
    )
    return (dec(x) @ dec(w).T).reshape(Mm, 20, 128)


def relerr(g, r):
    return float(np.abs(g - r).max() / np.abs(r).max()) if r.size else 0.0


def check(a, rows, big):
    rng, ok = np.random.default_rng(7), True
    mpr = 16 if big else 64
    qn, kn = [(1 + 0.3 * rng.standard_normal(128)).astype(F32) for _ in range(2)]
    s = Spec(a, "big" if big else "chk")
    Y = setup(s, a, rng, max(rows), qn, kn)
    npg = {0: 131072, 1: 1048576} if big else {0: NREQ * mpr, 1: NREQ * mpr}
    kinds = [k for k in KINDS if not big or k != "rope+fp8"]
    top = max(npg.values())
    for n, z in (
        ("kp", max(npg[0] * 8192, npg[1] * 4096)),
        ("vp", max(npg[0] * 8192, npg[1] * 4096)),
        ("ks", top * 128),
        ("vs", top * 128),
    ):
        s.buf(n, z)
    out, i = [], 0
    for M in rows:
        for kind in kinds:
            full, fp8 = KINDS[kind]
            pos, slot, nreq = rows_of(M, rng, mpr)
            if big:  # ids around every power of two up to the pool's last page
                N = npg[fp8]
                ids = np.array(
                    sorted(
                        {p for b in range(12, 21) for p in (2**b - 1, 2**b, 2**b + 1) if p < N} | {0, 1, N - 1, N - 2}
                    )
                )
                bt = np.full(nreq * mpr, NOPG, np.uint32)
                need = np.unique(slot * mpr + (pos >> 4))
                bt[need] = (
                    np.concatenate([[N - 1], rng.permutation(ids)])[: len(need)]
                    if len(need) <= len(ids)
                    else rng.permutation(N)[: len(need)]
                )
                if len(np.unique(bt[need])) < len(need):
                    bt[need] = np.concatenate([[N - 1], rng.permutation(ids[ids != N - 1])])[: len(need)]
            else:
                bt = rng.permutation(npg[fp8]).astype(np.uint32)[: nreq * mpr]
                if M > 2:
                    bt[slot[M // 2] * mpr + (pos[M // 2] >> 4)] = NOPG
            # the kernels do not check these: an index past the table gives a wild page id and hangs the GPU
            assert len(bt) == nreq * mpr and (slot * mpr + (pos >> 4)).max() < len(bt), "block table too short"
            assert bt[bt != NOPG].max(initial=0) < npg[fp8], "page id outside the pool"
            meta = np.zeros(M + 240, np.uint64)
            meta[:M] = pos.astype(np.uint64) | (slot.astype(np.uint64) << np.uint64(32))
            s.arr(f"meta{i}", meta), s.arr(f"bt{i}", bt)
            sub = {"meta": f"meta{i}", "bt": f"bt{i}"}
            i += 1
            pb = 4096 if fp8 else 8192
            pages = np.unique(bt[bt != NOPG]) if big else None
            if big:  # and where a page would land with its offset cut to 31 or 32 bits
                pages = np.unique(np.concatenate([pages] + [pages % (2**b // pb) for b in (30, 31, 32)]))
            o = {}
            for ver, seq in (("cur", current(M, full, fp8, mpr)), ("new", fused(M, full, fp8, mpr))):
                if ver == "new" and not big:
                    for _ in range(2):
                        s.run(seq[0], dict(sub, B="Bx"))
                s.clear("qrot", "kp", "vp", "ks", "vs")
                for d in seq:
                    s.run(d, sub)
                q = s.dump("qrot", 0, M * 8192)
                if big:
                    kv = [
                        [s.dump(n, int(p) * z, z) for p in pages]
                        for n, z in (("kp", pb), ("vp", pb), ("ks", 128), ("vs", 128))
                    ]
                else:
                    kv = [[s.dump(n, 0, npg[fp8] * z)] for n, z in (("kp", pb), ("vp", pb), ("ks", 128), ("vs", 128))]
                o[ver] = (q, kv)
            out.append((M, kind, pos, slot, bt, pages, o))
    s.go()
    for M, kind, pos, slot, bt, pages, o in out:
        full, fp8 = KINDS[kind]
        q, k, v = reference(Y[:M], pos, full, qn, kn)
        pg = bt[slot * mpr + (pos >> 4)]
        hit = pg != NOPG
        idx = np.searchsorted(pages, pg[hit]) if big else pg[hit].astype(np.int64)
        e, raw = {}, {}
        for ver, (fq, kv) in o.items():
            raw[ver] = [np.concatenate([np.fromfile(f, np.uint8) for f in fs]) for fs in kv]
            got = np.fromfile(fq, F32).reshape(M, 16, 128)
            e[ver] = [relerr(got, q)]
            raw[ver].append(got)
            n = len(raw[ver][2]) // 128
            used = np.zeros((n, 16), bool)
            used[idx, pos[hit] & 15] = True
            stray = 0
            for j, ref in ((0, k), (1, v)):
                if fp8:
                    sc = raw[ver][j + 2].view(F32).reshape(n, 2, 16)
                    g = (
                        FP8[raw[ver][j].reshape(n, 16, 2, 128)[idx, pos[hit] & 15]]
                        * sc[idx, :, pos[hit] & 15][..., None]
                    )
                    stray += int((sc.any(1) & ~used).sum())
                else:
                    g = dec(raw[ver][j].view(np.uint16)).reshape(n, 16, 2, 128)[idx, pos[hit] & 15]
                    stray += int(raw[ver][j + 2].any())
                e[ver].append(relerr(g, ref[hit]))
                stray += int((raw[ver][j].reshape(n, 16, -1).any(-1) & ~used).sum())
            e[ver].append(stray)
        lim = 4e-2 if fp8 else 5e-3  # half a step of the format, relative to the largest element
        good = e["new"][0] < 2e-4 and max(e["new"][1:3]) < lim and e["new"][3] == 0
        ok &= good
        nd = sum(int((raw["cur"][j] != raw["new"][j]).sum()) for j in range(2))
        dq = float(np.abs(raw["cur"][4] - raw["new"][4]).max())
        print(
            f"M {M:3d} {kind:9s} error q/k/v current {e['cur'][0]:.1e} {e['cur'][1]:.1e} {e['cur'][2]:.1e}, new {e['new'][0]:.1e} "
            f"{e['new'][1]:.1e} {e['new'][2]:.1e}; stray {e['cur'][3]}/{e['new'][3]}; new - current: q {dq:.1e}, {nd} of {2 * int(hit.sum()) * (256 if fp8 else 512)} "
            f"KV bytes"
            + (f"; largest page {int(pg[hit].max())}" if big and hit.any() else "")
            + ("" if good else "   BAD")
        )
    print("ALL OK" if ok else "FAILED")
    return ok


def cold_copy(a, name, i):
    p, q = f"{a.build}/{name}.bin", f"{a.work}/cold_{name}_{i}.bin"
    b = bytearray(open(p, "rb").read())  # noqa: SIM115
    n = len(b) & ~3
    while n > 256 and struct.unpack_from("<I", b, n - 4)[0] in (0, 0xBF800000, 0xBF9F0000):
        n -= 4
    v, r = min(255, (n - 256 + 127) >> 7), struct.unpack_from("<I", b, 0x2C)[0]
    if (r >> 4 & 255) < v:
        struct.pack_into("<I", b, 0x2C, (r & ~0xFF0) | (v << 4))
    open(q, "wb").write(b)  # noqa: SIM115
    return q


def timing(a, rows):
    NW, mpr, rng = 12, 64, np.random.default_rng(1)
    s = Spec(a, "time")
    s.arr("A", enc((rng.standard_normal((224, 8192)) * 0.5).astype(F32)))
    s.L += [f"buf B{i} {2560 * 8192 * 2} u16 0x3c00" for i in range(NW)]
    (
        s.buf("C", 224 * 2560 * 4),
        s.buf("part", 256 << 20),
        s.buf("tdone", 65536),
        s.buf("cnt", 4096),
        s.buf("qrot", 224 * 8192),
    )
    for n, z in (("kp", 8192), ("vp", 8192), ("ks", 128), ("vs", 128)):
        s.buf(n, 32 * mpr * z)
    t = np.arange(464)
    (
        s.arr("meta", ((600 + t % 7) | ((np.minimum(t, 223) // 7) << 32)).astype(np.uint64)),
        s.arr("bt", np.arange(32 * mpr, dtype=np.uint32)),
    )
    s.arr("qn", np.ones(128, F32)), s.arr("kn", np.ones(128, F32))
    tag = []
    for M in rows:
        for kind in ("rope+bf16", "nope+fp8"):
            for ver, f in (("current", current), ("new", fused)):
                s.L.append("stage clear")
                for i in range(NW):
                    for d in f(M, *KINDS[kind], mpr):
                        s.kern(d, {"B": f"B{i}"}, cold_copy(a, d["k"], i) if a.cold else None)
                        s.L.append("stage")
                s.L.append("timestaged 3 40")
                tag.append((M, kind, ver, len(s.L)))
    r = s.go()
    for (M, kind, _, l0), (_, _, _, l1) in zip(tag[0::2], tag[1::2]):
        print(
            f"M {M:3d} {kind:9s} current {r[l0] / NW:6.2f} us, new {r[l1] / NW:6.2f} us, saved {(r[l0] - r[l1]) / NW:5.2f} us"
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--krun", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--dry", action="store_true", help="write the specs, run nothing")
    p.add_argument("--wrap", default="", help="command in front of krun (GPU selection, lock)")
    p.add_argument("--build", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
    p.add_argument("--rows", default="1,7,8,16,17,21,33,42,49,70,98,113,140,161,177,200,224")
    for f in ("check", "big-pages", "time", "cold"):
        p.add_argument("--" + f, action="store_true")
    a = p.parse_args()
    os.makedirs(a.work, exist_ok=True)
    rows, ok = [int(x) for x in a.rows.split(",")], True
    if a.check:
        ok &= check(a, rows, False)
    if a.big_pages:
        ok &= check(a, [r for r in rows if r <= 98], True)
    if a.time:
        timing(a, rows)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
