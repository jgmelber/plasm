# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The real image on 4 emulated GPUs against ref.py: a cut or the whole layer, several launches in a row on the same slab and inboxes.

  test_layer.py WORKDIR --cut ffn|attn|all [--steps s1000x7,g700x8+5000x8,s29x3] [--seq 0xFFFFFFFE] [--ar SPEC] [--chain] [--drop G]
                [--img BIN] [--imgg BIN] [--flag readback] [--flags 6] [--waitcheck] [--late-stores] [--budget S]

A step is one launch: layer type (s sliding, g global), then CONTEXTxROWS a request, joined by '+'. Without --img the image is built here;
--imgg: another image for the global layers. seq counts up by one a launch, M_prev is the row count of the launch before in the whole layer and
0 in the cuts, as in ergo_mono.inc.
--ar: a krun spec of today's all-reduce kernels; it runs between the launches and must give what it gives alone.
--chain: x of a launch is what the kernel left in the one before (same rows). Otherwise every launch gets new x, NaN in the rows >= M.
--krun BIN: run the spec with this krun on the GPUs instead of the emulator (needs loadat, ptrat and 'none'; the caller holds the GPU lock). Every
wait then has the engine's limit of 50 ms a layer. --emit: only write the spec.
--drop G: the packet of GPU G is missing in the last launch: all others must end, the records must name G.
All GPUs have different weight shards and experts, the same norms, gate and router bias. Checked for each launch: x_hidden and x_bf16 against
numpy, bit-identical on the 4 GPUs, rows >= M untouched, new KV pages, top-8 (whole layer), and which boxes hold data afterwards."""

import argparse
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../../kernels/gen")]
import ref
import spec
from test_heads import rope_engine

G4 = range(4)
CUTS = {"attn": (1, 6), "ffn": (7, 14), "all": (1, 14)}
SHARD = ("wqkv", "wo", "shared_up", "shared_dn")
FFN_BOX, ATT_BOX = ("LOGP", "SPP", "MID", "UPP", "INTER", "SSQ"), ("QPP", "QH", "KVN", "OP", "ML", "ATT")
FULL = lambda a: np.ascontiguousarray(a).view(np.uint32) != 0xFFFFFFFF
OK = [True]


def say(good, text):
    OK[0] &= bool(good)
    print("ok  " if good else "FAIL", text, flush=True)
    return good


def parse(t):
    m = re.fullmatch(r"([sg])(\d+x\d+(?:\+\d+x\d+)*)", t)
    assert m, t
    return m[1] == "g", [tuple(map(int, r.split("x"))) for r in m[2].split("+")]


def merge(ms, texts, ars, chain):
    """one spec of several launches: slab, inboxes, weights, error block (and x when chained) are those of the first one, the rest is renamed"""
    keep = re.compile(
        r"(ws|in|err|dbg|taps|up_w|up_s|dn_w|dn_s|%s%s)\d*$"
        % ("xb|xh|" if chain else "", "|".join(set(spec.LTAB) - {"K", "V", "Ks", "Vs"}))
    )
    out = []
    for i, text in enumerate(texts):
        names = {w[1] for w in map(str.split, text) if w[0].startswith("buf")}
        new = {n: f"{n}_L{i}" for n in names if not keep.match(n)}
        if i:
            out += ["stage clear", *ars[i - 1], "stage clear"]
        for ln in text:
            w = ln.split()
            if i and (
                w[0] == "gpus" or w[0].startswith("buf") and w[1] not in new or w[0] == "loadat" and w[1] not in new
            ):
                continue
            if w[0] != "kernel":
                w = [w[0], *(new.get(x, x) for x in w[1:])]
            out.append(" ".join(w))
    return out


def ar_lines(path, k, outdir):
    """today's all-reduce spec under other buffer names -> (lines, dump files)"""
    names, out, res = {}, [], {}
    for ln in open(path):  # noqa: SIM115
        w = ln.split("#")[0].split()
        if not w or w[0] in ("gpus", "dump"):
            continue
        if w[0].startswith("buf"):
            names[w[1]] = f"ar{k}_{w[1]}"
        out.append(" ".join([w[0], *(names.get(x, x) for x in w[1:])]))
        if w[0].startswith("buf") and w[1].startswith("out"):
            res[w[1]] = (names[w[1]], f"{outdir}/ar{k}_{w[1]}.out", w[2])
    out += [f"dump {b} {p} 0 {n}" for b, p, n in res.values()]
    return out, {n: p for n, (_, p, _) in res.items()}


def reference(cut, m, x, h, W, ex, kv, picks=None):
    """-> (x_hidden, x_bf16, [per GPU dict]). picks: ids of the top-8 to use instead of the reference's own"""
    o = [dict() for _ in G4]  # noqa: C408
    w0 = W[0]
    if cut != "ffn":
        for g in G4:
            d, w = o[g], W[g]
            d["QPP"] = ref.p1_qkv(x, w["wqkv"])
            d.update(ref.p2_heads(d["QPP"], m.pos, w["q_norm"], w["k_norm"], m.is_glob))
            op, ml = ref.p3_attn(d["QH"], d["KVN"], kv, m.units, m.reqs, m.is_glob)
            d["AR1"] = ref.p5_oproj(ref.p4_merge(op, ml, m.units, m.M), w["wo"])
        h, xf, q, s = ref.p6_tail1(
            [d["AR1"] for d in o], h, w0["post_attn_norm"], w0["attn_res_bc"], w0["attn_res_rc"], w0["ffn_norm"]
        )
        if cut == "attn":
            return h, xf, o
    else:
        xf = x
        q, s = ref.mxfp8(ref.unbf(x))
    logp = ref.p7_router(xf, w0["gate"])
    wt, ids = ref.p8a_top8(logp, w0["router_bias"], picks)
    sel = 1 / (1 + np.exp(-np.asarray(logp, np.float64).sum(1))) + w0["router_bias"]
    for g in G4:
        d, w = o[g], W[g]
        d["ids"], d["routes"], d["sel"] = ids, ref.p8_routes(ids, g), sel
        d["AR2a"] = ref.p10_shdn(ref.p9_mid(ref.p7_shup(xf, w["shared_up"])), w["shared_dn"])
        y, ssq = ref.p12_down(ref.p11r_reduce(ref.p11_up(q, s, d["routes"], ex[g])), d["routes"], ex[g])
        d["AR2b"] = ref.p13_fold(y, ssq, d["routes"], wt, ex[g], m.M)
    h2, x2 = ref.p14_tail2(
        [d["AR2a"] for d in o],
        [d["AR2b"] for d in o],
        h,
        w0["shared_out_norm"],
        w0["post_ffn_norm"],
        w0["ffn_res_bc"],
        w0["ffn_res_rc"],
        w0["next_norm"],
    )
    return h2, x2, o


def compare(tag, got, want, base, lim=(1.5e-2, 0.15)):
    """error of got against the size of what the layer added"""
    upd = np.sqrt(((want - base) ** 2).mean())
    e = np.abs(got - want)
    bad = ~np.isfinite(got).all()
    rms, top = np.sqrt((e**2).mean()) / upd, e.max() / upd
    return say(
        not bad and rms < lim[0] and top < lim[1],
        f"{tag}: rms error {rms:.2e}, largest {top:.2e} of the rms of the update ({upd:.3g})",
    )


NEAR = 4e-3


def top8(tag, t8, o, tol=NEAR):
    """the 4 GPUs agree bit for bit; where a pick differs from ref.py the reference's scores of the two experts are a near tie: the router's
    input carries the rounding of the attention half (1.4e-3 of its rms in BF16), which moves a score by about 1e-3. The routes of the kernel are
    then the ones its boxes are compared with"""
    ids, sel = o[0]["ids"], o[0]["sel"]
    say(
        all(t[0].tobytes() == t8[0][0].tobytes() and t[1].tobytes() == t8[0][1].tobytes() for t in t8),
        f"{tag}: weights and ids of the top-8 bit-identical on 4 GPUs",
    )
    got = t8[0][1]
    if not say(
        (got < 256).all() and all(len(set(r)) == 8 for r in got.tolist()), f"{tag}: ids valid, no expert twice in a row"
    ):
        return
    gap = np.abs(np.take_along_axis(sel, got.astype(np.int64), 1) - np.take_along_axis(sel, ids.astype(np.int64), 1))
    say(
        gap.max() < tol,
        f"{tag}: top-8 against ref.py: {int((got != ids).sum())} of {ids.size} picks differ, largest gap of their scores {gap.max():.1e}",
    )
    for g in G4:
        o[g]["routes"] = ref.p8_routes(got, g)


def occupied(cut, i, r, m, o, last):
    """boxes that must be empty are, the others hold exactly the pieces of this launch"""
    for g in G4:
        dirty = [n for n in (*ATT_BOX, "XF", "XF8") if FULL(r.raw(n, g)).any()]
        if cut != "all":
            dirty += [n for n in (*FFN_BOX, "T8") if FULL(r.raw(n, g)).any()]
        inb = np.fromfile(r.outs[("inbox", g)], np.uint32)
        if (inb != 0xFFFFFFFF).any():
            dirty.append("inbox")
        say(
            not dirty,
            f"launch {i} GPU {g}: empty afterwards: attention boxes, XF, XF8, inbox{'' if cut == 'all' else ', FFN boxes, T8'} {dirty or ''}",
        )
        if cut != "all":
            continue
        want = np.zeros((64, 8), bool)
        for e in o[g]["routes"].values():
            for rq in e:
                want[rq] = True
        rows = np.arange(64) < m.M
        bad = []
        for n in ("LOGP", "SPP"):
            f = FULL(r.raw(n, g)).reshape(64, -1)
            if not ((f.any(1) == rows).all() and f[: m.M].all()):
                bad.append(n)
        for n in ("UPP", "INTER"):
            f = FULL(r.raw(n, g)).reshape(64, 8, -1)
            if not ((f.any(2) == want).all()):
                bad.append(n)
        f = FULL(r.raw("SSQ", g))
        if not (f == want[None, :, :, None]).all():
            bad.append("SSQ")
        say(
            not bad,
            f"launch {i} GPU {g}: FFN boxes hold the pieces of this launch and nothing of the one before {bad or ''}",
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work")
    ap.add_argument("--cut", default="all", choices=CUTS)
    ap.add_argument("--steps", default="s1000x7")
    ap.add_argument("--seq", type=lambda v: int(v, 0), default=4)
    ap.add_argument("--ar")
    ap.add_argument("--chain", action="store_true")
    ap.add_argument("--drop", type=int)
    ap.add_argument("--img")
    ap.add_argument("--imgg")
    ap.add_argument(
        "--bound",
        type=int,
        default=2_000_000_000,
        help="wait limit of a --drop run, ticks of the emulator clock, below 2^31",
    )
    ap.add_argument("--flag", default="readback")
    ap.add_argument("--flags", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--waitcheck", action="store_true")
    ap.add_argument("--late-stores", action="store_true")
    ap.add_argument("--budget", default="100")
    ap.add_argument("--krun")
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--keep", action="store_true", help="keep the weight files")
    A = ap.parse_args()
    ph = CUTS[A.cut]
    A.work = os.path.abspath(A.work)
    os.makedirs(A.work, exist_ok=True)
    if not A.img:
        A.img = str(spec.build(ph, out=f"{A.work}/mono_{A.cut}.bin", extra=("--flag", A.flag)))
    ref.rope = rope_engine  # angle in F32 as in the kernels
    steps = [parse(t) for t in A.steps.split(",")]
    W = [ref.rand_weights(2 + g) for g in G4]
    for g in range(1, 4):
        for k in W[0]:
            if k not in SHARD:
                W[g][k] = W[0][k]
    ex = [ref.Experts(seed=20 + g) for g in G4]
    ms, data, texts, outs, prev = [], [], [], [], 0
    bound = 5_000_000 if A.krun else 0 if A.drop is None else A.bound
    for i, (glob, reqs) in enumerate(steps):
        M = sum(n for _, n in reqs)
        il = 2 + i
        m = spec.Mono(
            f"{A.work}/L{i}",
            M=M,
            ngpu=4,
            reqs=reqs,
            il=il,
            is_glob=glob,
            seq=(A.seq + i) & 0xFFFFFFFF,
            M_prev=prev,
            flags=A.flags,
            bound=bound,
            sleep=int(bool(A.krun)),
        )
        prev = M if A.cut == "all" else 0
        kv = m.kv(ref.rand_kv(reqs, glob, seed=30 + i)) if A.cut != "ffn" else None
        x, h = ref.rand_x(M, seed=A.seed + 100 * i)
        if i == 0 or not A.chain:
            m.put("x_bf16", x, nan=True)
            m.put("x_hidden", h, nan=True)
        ms.append(m)
        data.append([x, h, kv])
    # the experts the router will pick; a chained run needs the picks of steps whose input is not known yet, so it gets what ref.py predicts
    need = [{63} for _ in G4]
    want = []
    for i, (m, (x, h, kv)) in enumerate(zip(ms, data)):
        if i and A.chain:
            h, x = want[-1][:2]
        want.append(reference(A.cut, m, x, h, W, ex, kv))
        for g in G4:
            d = want[-1][2][g]
            need[g] |= set(d.get("routes", ()))
            if "sel" in d:  # a near tie may go the other way in the kernel: those experts too
                last = np.take_along_axis(d["sel"], d["ids"].astype(np.int64), 1).min(1, keepdims=True)
                need[g] |= {int(e) & 63 for e in np.nonzero((d["sel"] > last - NEAR).any(0))[0] if e >> 6 == g}
    if A.cut != "ffn":
        need = [set() for _ in G4] if A.cut == "attn" else need
    print("active experts a GPU:", [[len(o.get("routes", ())) for o in w[2]] for w in want], flush=True)
    for g in G4:
        ms[0].weights(W[g] if A.cut == "all" else {k: v for k, v in W[g].items()}, g=g)
        ms[0].experts(ex[g], sorted(need[g]), g=g)
    dump = ["x_hidden", "x_bf16", "AR1", *ATT_BOX, *FFN_BOX, "XF", "XF8", "T8"] + ["KV"] * (A.cut != "ffn")
    for i, m in enumerate(ms):
        img = A.imgg if A.imgg and m.is_glob else A.img
        p, o = m.spec(img, ph, dump)
        t = p.read_text().splitlines()
        if A.drop is not None and i == len(ms) - 1:  # the stage of GPU `drop` goes
            at = [k for k, ln in enumerate(t) if ln == "stage"][A.drop]
            del t[at]
        texts.append(t)
        outs.append(o)
    ars, arout = [], []
    for k in range(len(ms) - 1):
        a, f = ar_lines(A.ar, k, A.work) if A.ar else ([], {})
        ars.append(a)
        arout.append(f)
    m = ms[0]
    path = m.dir / "k.spec"
    path.write_text("\n".join(merge(ms, texts, ars, A.chain)) + "\n")
    m.last = (path, None)
    if A.emit:
        print(path)
        return
    env = (
        dict(os.environ)
        if A.krun
        else dict(
            os.environ,
            NGPU="4",
            THR=os.environ.get("THR", "12"),
            RJK=str(m._runner()),
            RJ_TIMEOUT="400",
            RJ_ITERS="1",
            CPUS=os.environ.get("CPUS", "32-63,128-159"),
        )
    )
    env.setdefault("EMU_TMP", f"{A.work}/emu")
    runner = [A.krun] if A.krun else [str(spec._exp() / "probes" / "emu.sh")]
    r = subprocess.run([*runner, str(path)], env=env, capture_output=True, text=True)  # noqa: PLW1510
    open(f"{A.work}/run.log", "w").write(r.stdout + r.stderr)  # noqa: SIM115
    print("\n".join(ln for ln in r.stdout.splitlines() if "timestaged" in ln), flush=True)
    if r.returncode:
        print(f"FAIL {runner[0]} exit {r.returncode}: {r.stderr[-800:]}")
        sys.exit(r.returncode)  # 2 = GPU timeout: go.sh stops everything
    for i, m in enumerate(ms):
        res = spec.Result(m, outs[i])
        wh, wx, o = want[i]
        x, h, kv = data[i]
        if A.drop is not None and i == len(ms) - 1:
            dropped(A, m, res)
            break
        if res.err:
            say(False, f"launch {i}: mono_err {res.err:#x}")
            for v in [v for v in res.records() if v[3][1] >> 16][:8] or res.records()[:8]:
                print("      gpu", v[0], "cu", v[1], "wave", v[2], [hex(a) for a in v[3]])
            sys.exit(1)
        if i and A.chain:  # the kernel's own input, not the reference's
            x, h = data[i][:2] = (
                spec.Result(ms[i - 1], outs[i - 1]).get("x_bf16"),
                spec.Result(ms[i - 1], outs[i - 1]).get("x_hidden"),
            )
            wh, wx, o = reference(A.cut, m, x, h, W, ex, kv)
        rc = (W[0]["attn_res_rc"] if A.cut != "ffn" else 1) * (W[0]["ffn_res_rc"] if A.cut != "attn" else 1)
        H, X = ([res.get(n, g=g) for g in G4] for n in ("x_hidden", "x_bf16"))
        tag = f"launch {i} ({'global' if m.is_glob else 'sliding'}, M={m.M}, seq={m.seq:#x})"
        if A.cut == "all":
            t8 = [res.get("T8", g=g) for g in G4]
            top8(tag, t8, o)
            if (t8[0][1] != o[0]["ids"]).any() and OK[
                0
            ]:  # a near tie went the other way: the values that belong to the kernel's picks
                wh, wx, o = reference(A.cut, m, x, h, W, ex, kv, t8[0][1])
        compare(f"{tag}: x_hidden", H[0], wh, h * rc)
        compare(f"{tag}: x_bf16", ref.unbf(X[0]), ref.unbf(wx), 0)
        say(
            all(a.tobytes() == H[0].tobytes() for a in H) and all(a.tobytes() == X[0].tobytes() for a in X),
            f"{tag}: x_hidden and x_bf16 bit-identical on 4 GPUs",
        )
        if not A.chain or i == 0:
            fresh = all(
                np.isnan(np.fromfile(outs[i][("x_hidden", g)], np.float32).reshape(64, -1)[m.M :]).all()
                and (np.fromfile(outs[i][("x_bf16", g)], np.uint16).reshape(64, -1)[m.M :] == 0x7FC0).all()
                for g in G4
            )
            say(fresh, f"{tag}: rows >= M of x untouched")
        if A.cut != "ffn":
            worst = 0
            for g in G4:
                for row, e in enumerate(res.kv(g)):
                    for half, (c, sc) in enumerate(e):
                        v = ref.E4M3[c] * sc[:, None] if m.is_glob else ref.unbf(c)
                        t = o[g]["KVN"][row].reshape(2, 2, 128)[half]
                        worst = max(worst, float(np.abs(v - ref.unbf(t)).max() / np.abs(ref.unbf(t)).max()))
            say(worst < 0.02, f"{tag}: new K, V rows in the pages: largest error {worst:.2e} of the largest value")
        occupied(A.cut, i, res, m, o, i == len(ms) - 1)
    if A.ar:
        a, f = ar_lines(A.ar, 9, A.work)
        p = f"{A.work}/ar.spec"
        open(p, "w").write("gpus 4\n" + "\n".join(a) + "\n")  # noqa: SIM115
        q = subprocess.run([*runner, p], env=env, capture_output=True, text=True)  # noqa: PLW1510
        rd = lambda n: open(n, "rb").read()  # noqa: SIM115
        same = q.returncode == 0 and all(rd(f[n]) == rd(k[n]) for k in arout for n in f)
        say(
            same and any(any(rd(p)) for p in f.values()),
            f"today's all-reduce between the launches: {len(f)} outputs the same as alone",
        )
    if A.waitcheck:
        for img in sorted({A.img, A.imgg or A.img}):
            ms[0].last = (path, None)
            say(
                ms[0].waitcheck(img, args=["--budget", A.budget, *["--late-stores"] * A.late_stores]) == 0,
                f"waitcheck {os.path.basename(img)}",
            )
    if not A.keep:
        for m in ms:
            for f in m.dir.glob("*.in"):
                f.unlink()
            for f in (m.dir / "out").glob("*.out"):
                f.unlink()
    print("PASS" if OK[0] else "FAIL")
    sys.exit(not OK[0])


def dropped(A, m, res):
    """GPU `drop` never started: every other wave must have ended (the emulator run came back), the records name the missing source"""
    rec = res.records()
    late = [v for v in rec if v[3][1] >> 16]
    first = 6 if A.cut != "ffn" else 14  # the tail that reads the inboxes first
    say(res.err >> 28 == 9, f"mono_err {res.err:#x}, {len(rec)} records, {len(late)} of waves whose own wait ended")
    say({v[0] for v in rec} == set(G4) - {A.drop}, f"records of GPUs {sorted({v[0] for v in rec})}")
    sites = {}
    for v in late:
        sites.setdefault((v[3][0], v[3][2]), []).append((v[0], v[1], v[2]))
    for (s, miss), w in sorted(sites.items())[:12]:
        print(f"      site {s:#x} (P{s >> 4}), missing mask {miss:#010x}: {len(w)} waves, e.g. {w[:3]}")
    # the host's rule (cb_mono_recover): the record with the smallest site names the cause. 16 pieces a poll of the tail, 4 a source GPU, first = highest bit
    g, c, w, r = min(rec, key=lambda v: v[3][0])
    src = {k for k in G4 if r[2] >> 4 * (3 - k) & 15}
    say(
        r[0] >> 4 == first and src == {A.drop},
        f"earliest record: GPU {g} CU {c} wave {w}, site {r[0]:#x} (P{r[0] >> 4}), missing {r[2]:#x} = pieces of GPU {sorted(src)}",
    )


if __name__ == "__main__":
    main()
