# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One-workgroup debug of attn_pf (PF_DEBUG builds): raw / scaled QK of the first tiles vs numpy."""

import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kernel_tests as kt
import test_attn_pf as tp

F32 = np.float32
dbg = int(sys.argv[1]) if len(sys.argv) > 1 else 1
reqs = [(100, 16)]
rng = np.random.default_rng(0)
b = tp.PfBatch(reqs, rng, 0, 16)
pool = kt.make_pool(b, rng)
q = kt.make_q(b.M, rng)
PROBE = os.environ.get("PF_PROBE", "")
if PROBE == "k1":
    pool["kc"][:] = 0x38
if PROBE == "q1":
    q[:] = 0
    q[..., 0] = 1.0
if PROBE == "qd":  # q row m: one-hot at d = m % 128 (per token/head) -> S[m, key] = 440 * k[key, d(m)]
    q[:] = 0
    for t in range(16):
        for h in range(16):
            q[t, h, (t * 8 + h % 8) % 128] = 1.0
work = Path(tempfile.mkdtemp(prefix="pfdbg_"))
a = SimpleNamespace(
    build=str(kt.SERVE / "build"),
    krun=str(kt.ERGO / "tep4" / "build" / "krun"),
    time=False,
    dry_run=False,
    timeout=60,
    time_warmup=1,
    time_iters=1,
    work=work,
)
import os

tag = os.environ.get("PF_TAG", f"ergo_attn_pf_fp8_q16_n64_b2_w4_dbg{dbg}")
sp = kt.Spec(work, "d")
for k_, v_ in (
    ("q", q),
    ("kp", pool["kc"]),
    ("vp", pool["vc"]),
    ("ks", pool["ks"]),
    ("vs", pool["vs"]),
    ("bt", b.bt),
    ("tiles", b.tiles_arr),
):
    sp.buf(k_, v_)
sp.buf("O", nbytes=((1 << 20) + 4 * 128 * 64) * 4, fill=0x7FC00000)
sp.buf("ml", nbytes=((1 << 16) + 8192) * 4, fill=0x7FC00000)
lds = tp.lds_of(a, tag)
sp.dispatch(
    a,
    tag,
    128,
    1,
    lds,
    112,
    tp.pf_args("O", "ml", "q", "kp", "vp", "ks", "vs", "bt", "tiles", b.n_pool, b.mpr, 0, b.M, 1),
)
sp.dump("O", np.float32, ((1 << 20) + 4 * 128 * 64,))
sp.dump("ml", np.float32, ((1 << 16) + 8192,))
out = sp.run(a)

# numpy: rows m = token m // 8, head m % 8 (kv head 0); keys 0..127
qs = (q[:16, 0:8].astype(F32) * kt.C_ATT).astype(F32)  # [tok, head, d]
amax = np.abs(qs).max(-1)
inv = (kt.F440 * (F32(1) / amax).astype(F32)).astype(F32)
qsc = (amax * kt.INV440).astype(F32)
q8 = kt.E4M3[kt.e4m3_encode((qs * inv[..., None]).astype(F32))].reshape(128, 128)
keys = np.arange(128)
pages = b.bt[0, np.minimum(keys >> 4, (116 - 1) >> 4)].astype(np.int64)
kc = kt.E4M3[pool["kc"][pages, keys & 15, 0]]
ks = pool["ks"][pages, 0, keys & 15]
raw = q8 @ kc.T  # [128 rows, 128 keys]
sc = raw * qsc.reshape(128)[:, None] * ks[None, :]
got = out["O"][1 << 20 :].reshape(4, 128, 64)
out["ml"] = out["ml"][1 << 16 :]
for i in range(2):
    ref = (raw if dbg == 1 else sc)[:, 64 * i : 64 * (i + 1)]
    g = got[i]
    err = np.abs(g - ref)
    print(f"tile {i}: max|err| {np.nanmax(err):.4g} ref rms {np.sqrt(np.mean(ref**2)):.4g} nan {np.isnan(g).sum()}")
    if np.nanmax(err) > 1e-2 * np.abs(ref).max():
        # find a permutation: match got rows/cols to ref
        print(" got[0,:8]", np.round(g[0, :8], 3))
        print(" ref[0,:8]", np.round(ref[0, :8], 3))
        # correlate rows
        best = [int(np.argmin(np.abs(ref - g[r][None, :]).sum(1))) for r in range(16)]
        print(" best-matching ref row for got rows 0..15:", best)
        bestc = [int(np.argmin(np.abs(ref.T - g[:, c][None, :]).sum(1))) for c in range(16)]
        print(" best-matching ref col for got cols 0..15:", bestc)
if dbg == 2:
    print("ksc got", np.round(out["ml"][:8], 5), "ref", np.round(ks[:8], 5))
    print("qsc got", np.round(out["ml"][4096:4104], 5), "ref", np.round(qsc.reshape(128)[:8], 5))

if dbg == 1:
    kflat = pool["kc"].reshape(-1, 128)  # rows (page*16 + r)*2 + kvh, 128 B
    g = np.concatenate([got[0], got[1]], 1)  # [128, 128 keys]

    def score(name, kk, qq=q8):
        ref = qq @ kt.E4M3[kk].T
        e = np.nanmax(np.abs(g - ref)) / np.abs(ref).max()
        print(f"  {name:40s} rel max err {e:.3g}")

    kidx = lambda pg, r, kvh: (pg * 16 + r) * 2 + kvh
    score("bt pages, kvh0 (intended)", kflat[kidx(pages, keys & 15, 0)])
    score("bt pages, kvh1", kflat[kidx(pages, keys & 15, 1)])
    score("linear pages, kvh0", kflat[kidx(keys >> 4, keys & 15, 0)])
    score("stride 128: row pg*16+r", kflat[pages * 16 + (keys & 15)])
    score("stride 128 + kvh: row pg*16+r (+.5)", kflat[pages * 16 + (keys & 15)])
    q8h = q8.reshape(16, 8, 128).transpose(1, 0, 2).reshape(128, 128)
    score("head-major q rows", kflat[kidx(pages, keys & 15, 0)], q8h)
    # per 16x16 block correlation: which ref block best matches got block (0,0)
    ref = q8 @ kt.E4M3[kflat[kidx(pages, keys & 15, 0)]].T
    for bi, bj in [(0, 0), (0, 1), (1, 0)]:
        gb = g[16 * bi : 16 * bi + 16, 16 * bj : 16 * bj + 16]
        best = min(
            (np.abs(ref[16 * x : 16 * x + 16, 16 * y : 16 * y + 16] - gb).max(), x, y)
            for x in range(8)
            for y in range(8)
        )
        bestT = min(
            (np.abs(ref[16 * x : 16 * x + 16, 16 * y : 16 * y + 16].T - gb).max(), x, y)
            for x in range(8)
            for y in range(8)
        )
        print(
            f"  got block {bi},{bj}: best ref block {best[1:]} err {best[0]:.3g}; transposed {bestT[1:]} err {bestT[0]:.3g}; block max {np.abs(gb).max():.3g}"
        )

if PROBE == "k1":
    g = np.concatenate([got[0], got[1]], 1)
    ref = q8 @ kt.E4M3[kflat[kidx(pages, keys & 15, 0)]].T
    re = np.abs(g - ref).max(1)
    print("  bad rows:", np.nonzero(re > 1)[0][:40], "count", (re > 1).sum())
    ce = np.abs(g - ref).max(0)
    print("  bad cols:", np.nonzero(ce > 1)[0][:40])
    r = int(np.nonzero(re > 1)[0][0])
    print("  row", r, "got", g[r, :6], "ref", ref[r, :6])
if PROBE == "q1":
    g = np.concatenate([got[0], got[1]], 1)
    col0 = kt.E4M3[kflat[:, 0]] * 448  # every pool row's d=0 code * 440
    for c in list(range(20)) + [64, 65, 80]:
        hits = np.nonzero(np.abs(col0 - g[0, c]) < 1e-3)[0]
        dec = [(int(h // 2 // 16), int(h // 2 % 16), int(h % 2)) for h in hits[:6]]
        print(f"  col {c:3d} (key {c}, page {pages[c]} r {c & 15}): got {g[0, c]:9.1f} matches (page,r,kvh) {dec}")
