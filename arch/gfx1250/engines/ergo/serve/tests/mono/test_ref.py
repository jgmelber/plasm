# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""test_ref.py: ref.py and the weight packing of spec.py against the references of the existing kernel tests (CPU, numpy
only). The reference functions are taken out of those files by their syntax tree, so nothing of them runs on import."""

import ast
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ref
import spec

F32 = np.float32


def lift(fname, names, env):
    """the functions and top-level constants `names` of tests/<fname>, executed into env"""
    tree = ast.parse((HERE.parent / fname).read_text())
    keep = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in names)
        or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets))
    ]
    got = {n.name if isinstance(n, ast.FunctionDef) else n.targets[0].id for n in keep}
    assert set(names) <= got, (fname, set(names) - got)
    exec(compile(ast.Module(keep, []), fname, "exec"), env)  # noqa: S102
    return env


ok = True


def chk(name, got, want, rel=0.0, abs_=0.0):
    global ok
    ok &= spec.check(name, got, want, rel, abs_)


g = np.random.default_rng(1)
M = 15
# qkv_fused_test.reference: RMSNorm, RoPE
e = lift("qkv_fused_test.py", ["reference"], dict(np=np))  # noqa: C408
pos = np.concatenate([np.arange(8) + 700, np.arange(7) + 4990])
y = (g.standard_normal((M, 20, 128)) * 2).astype(F32)
qpp = np.zeros((20, M, 16, 128), F32)
parts = g.dirichlet(np.ones(16), 1)[0].astype(F32)
for h in range(16):
    qpp[:, :, h] = y.transpose(1, 0, 2) * parts[h]
ys = ref.fsum([qpp[:, :, h] for h in range(16)]).transpose(1, 0, 2)
qn, kn = [(1 + 0.3 * g.standard_normal(128)).astype(F32) for _ in range(2)]
for full in (0, 1):
    q, k, v = e["reference"](ys, pos, full, qn, kn)
    o = ref.p2_heads(qpp, pos, qn, kn, bool(full))
    chk(f"p2 Q full={full}", ref.unbf(o["QH"]), q / np.sqrt(128), rel=2**-8, abs_=1e-6)
    K = ref.E4M3[o["K"]] * o["Ks"][..., None] if full else ref.unbf(o["K"])
    V = ref.E4M3[o["V"]] * o["Vs"][..., None] if full else ref.unbf(o["V"])
    for n, a, b in (("K", K, k), ("V", V, v)):
        amax = np.abs(b).max(-1, keepdims=True)
        chk(f"p2 {n} full={full}", a, b, rel=2**-3.9 if full else 2**-8, abs_=amax.max() / 440 * 0.5 if full else 1e-6)

# attn_swa_fused_test.reference: sliding window of 512 keys, softmax, one request of 8 rows at 1,500 and one of 7 at 100
WIN = 512
e = lift(
    "attn_swa_fused_test.py",
    ["reference"],
    dict(np=np, enc=ref.bf, dec=lambda u: ref.unbf(u).astype(np.float32), F32=F32, WIN=WIN),  # noqa: C408
)
reqs = [(1500, 8), (100, 7)]
kv = ref.rand_kv(reqs, False)
qf = (g.standard_normal((M, 16, 128)) * 0.5).astype(F32)
new = [(g.standard_normal((n, 2, 128)) * 0.5).astype(F32) for n in (M, M)]
kvn = ref.bf(np.concatenate([new[0][:, 0:2], new[1][:, 0:2]], 1))
units = ref.plan(reqs, False)
op, ml = ref.p3_attn(ref.bf(ref.unbf(ref.bf(qf)) / F32(np.sqrt(128))), kvn, kv, units, reqs, False)
att = ref.unbf(ref.p4_merge(op, ml, units, M)).reshape(M, 16, 128)
ids, K, V, bt, first = np.arange(2 * 100), [], [], np.zeros((2, 100), np.uint32), 0
for slot, (p, n) in enumerate(reqs):
    allk = [np.concatenate([kv[slot][i], ref.unbf(kvn[first : first + n, 2 * i : 2 * i + 2])]) for i in (0, 1)]
    pad = [np.zeros((1600, 2, 128), F32) for _ in range(2)]
    for i in (0, 1):
        pad[i][: len(allk[i])] = allk[i]
        (K, V)[i].append(pad[i].reshape(100, 16, 2, 128))
    bt[slot] = slot * 100 + np.arange(100)
    first += n
c = dict(M=M, nt=2, q=qf, bt=bt, tiles=np.array([[0, 1500, 0, 8], [8, 100, 1, 7]], np.uint32))  # noqa: C408
want = e["reference"](c, ids, np.concatenate(K), np.concatenate(V))
chk("p3 + p4 sliding", att, want, rel=1.5e-2, abs_=3e-3)

# moe_fused_test.weights / deq read our packed expert files
d = Path(tempfile.mkdtemp(prefix="monoref"))
ex = ref.Experts()
m = spec.Mono(d, M=1)
files = m._expert_files(ex, 0)
for side, nm in (("up", "wu"), ("dn", "wd")):
    Path(files[side + "_w"]).rename(d / f"{nm}.rnd")
    Path(files[side + "_s"]).rename(d / f"{nm}s.rnd")
e = lift("moe_fused_test.py", ["weights", "deq", "E4M3", "FP4"], dict(np=np, W=d))  # noqa: C408
wu = e["weights"]("wu", 0, 4096, 8192)
chk("expert up weights packed", wu, ref.Experts.dq(ex.get(0)["up"], ex.get(0)["ups"]))
x = (g.standard_normal((3, 8192))).astype(F32)
xq, xs = ref.mxfp8(x)
routes = {0: [(0, 0), (2, 5)]}
upp = ref.p11_up(xq, xs, routes, ex)
inter = ref.p11r_reduce(upp)
h = np.maximum(e["deq"](xq[[0, 2]], xs[[0, 2]]) @ wu.T, 0) ** 2
got = np.stack([ref.mxfp8_dq(*inter[k][:2]) for k in routes[0]])
amax = np.abs(h.reshape(2, -1, 32)).max(-1).repeat(32, 1)
chk("p11 + p11r up", got, h, rel=0.07, abs_=amax * 2.0**-9 + 0.01 * np.sqrt((h**2).mean()))
Y, ssq = ref.p12_down(inter, routes, ex)
wd = e["weights"]("wd", 0, 8192, 4096)
want = got @ wd.T
chk("p12 down", np.stack([Y[k].reshape(-1) for k in routes[0]]), want, rel=1e-5, abs_=1e-5 * np.abs(want).max())
w8 = np.zeros((3, 8), F32)
w8[0, 0], w8[2, 5] = 0.7, 1.3
on = ex.out_norm[0].astype(np.float64)
acc = np.zeros((3, 8192))
for i, (r, q) in enumerate(routes[0]):
    acc[r] += want[i] / np.sqrt((want[i] ** 2).mean() + 1e-12) * w8[r, q] * on
chk("p13 fold", ref.unbf(ref.p13_fold(Y, ssq, routes, w8, ex, 3)), acc, rel=2**-8 * 1.01, abs_=2e-5 * np.abs(acc).max())

# ar_tail_bench: br = sum of the four partials in rank order; rc res + bc pw br / rms(br); then / rms * nw
e = lift("ar_tail_bench.py", ["rms"], dict(np=np))  # noqa: C408
W = ref.rand_weights()
ar = [ref.bf((g.standard_normal((3, 8192)) * (0.5 + i)).astype(F32)) for i in range(4)]
res = (g.standard_normal((3, 8192)) * 3).astype(F32)
br = ref.fsum([ref.unbf(p) for p in ar])
want = W["attn_res_rc"] * res.astype(np.float64) + W["attn_res_bc"].astype(np.float64) * W["post_attn_norm"] * br * e[
    "rms"
](br)
y1, xf, q, s = ref.p6_tail1(ar, res, W["post_attn_norm"], W["attn_res_bc"], W["attn_res_rc"], W["ffn_norm"])
chk("p6 residual", y1, want, rel=1e-5, abs_=1e-6)
chk("p6 next x", ref.unbf(xf), want * e["rms"](want) * W["ffn_norm"], rel=2**-8 * 1.01, abs_=1e-5)
chk("p6 MXFP8", ref.mxfp8_dq(q, s), ref.unbf(xf), rel=0.07, abs_=np.abs(ref.unbf(xf)).max() * 2.0**-8)
y2, x2 = ref.p14_tail2(
    ar[::-1], ar, y1, W["shared_out_norm"], W["post_ffn_norm"], W["ffn_res_bc"], W["ffn_res_rc"], W["next_norm"]
)
sh = ref.fsum([ref.unbf(p) for p in ar[::-1]]).astype(np.float64)
br2 = sh * e["rms"](sh) * W["shared_out_norm"] + br
want = W["ffn_res_rc"] * y1.astype(np.float64) + W["ffn_res_bc"].astype(np.float64) * W["post_ffn_norm"] * br2 * e[
    "rms"
](br2)
chk("p14 residual", y2, want, rel=1e-5, abs_=1e-6)

# router_fused_test: sigmoid + bias, top 8; weights = sigmoid renormalized to sqrt(8); tie rule
lg = (g.standard_normal((M, 16, 256)) * 0.5).astype(F32)
bias = g.uniform(-0.05, 0.05, 256).astype(F32)
w, ids = ref.p8a_top8(lg, bias)
sc = 1 / (1 + np.exp(-ref.fsum([lg[:, h] for h in range(16)]).astype(np.float64)))
sel = sc.astype(F32) + bias
top = np.sort(sel, 1)[:, ::-1][:, :8]
chk("p8a top-8", np.take_along_axis(sel, ids.astype(np.int64), 1), top, abs_=1e-6)
s8 = np.take_along_axis(sc, ids.astype(np.int64), 1)
chk("p8a weights", w, s8 / s8.sum(1, keepdims=True) * np.sqrt(8), rel=1e-6)
w, ids = ref.p8a_top8(np.zeros((1, 16, 256), F32), np.zeros(256, F32))
chk("p8a ties", ids[0], [0, 32, 64, 96, 128, 160, 192, 224])
print("ALL OK" if ok else "FAILED")
sys.exit(not ok)
