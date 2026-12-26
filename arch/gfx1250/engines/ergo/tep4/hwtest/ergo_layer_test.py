#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One Ergo MoE decoder layer, every kernel chained, on 4 TEP4 ranks over xGMI: wall time a layer.

    PLASM_GPU_BASE=1 python3 hwtest/ergo_layer_test.py [--gpus 3|4] [--attn global|swa] [--ctx 162000]
                                                       [--layers 16] [--keep DIR]

A rank's kernels, in order (krun stages each step for all ranks before the next step, so on a GPU that
hosts two ranks (--gpus 3: ranks 0 and 3) no kernel waits on one queued behind it):

  ag_consume      x inbox (pushed by the previous layer's boundary) -> clean bf16 x
  qkv             QKV GEMM + q/k norm (+ RoPE): Q, staged k/v rows; kv_scatter: k/v into the paged caches
                  (global: FP8 KV p128, swa: BF16 KV p64)
  attention       global: verify attention (work list) + split-KV reduce; swa: window-512 attention
  wo              reduce-scatter push of the bf16 partials to the row owners' inboxes
  boundary_attn   owner: poll + sum, post-attention norm, residual mix, ffn_norm -> push x to every rank
  ag_consume_mx   clean bf16 x + MXFP8 x
  router          logits GEMM -> top-8 -> this rank's expert-tile tables
  shared up/down  relu^2 MLP (TP4); down pushes its partials to the owners' shared inboxes
  expert up/down  MXFP8 x MXFP4, 64 local experts
  combine         per-expert norm, route weights, top-k sum -> push to the owners' inboxes
  boundary_moe    owner: poll both inboxes, shared norm, post-FFN norm, residual mix, next attention_norm ->
                  push x to every rank (the next layer's input)

The same layer runs --layers times back to back (each round's all-gathers order the next round: no inbox
reuse race). Dense and router weights are random (routing spreads like the real model); expert weights and
KV are byte fills (timing does not depend on values). Checks: every rank's gathered x is finite and equal
across ranks, inboxes end at -0.0. Prints the wall time a layer (host enqueue + wait included: an upper
bound) and the routing spread.
"""

import argparse
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ergo_hwtest import SENT, bf16_decode, bf16_encode, kernel_iface

TEP4 = Path(__file__).resolve().parents[1]
H, HQ, HK, D, Q, TOPK, NL, I_DIM, E = 8192, 16, 2, 128, 7, 8, 64, 4096, 256
MOE = "m32_n128_k512_b2"
BM = 32
MAXT = 256


class Stage:
    def __init__(self, build):
        self.build, self.lines, self.steps = Path(build), [], []

    def disp(self, gpu, k, grid, args):
        kk = kernel_iface(k)
        out = [f"on {gpu}", f"kernel {self.build / (k + '.bin')}", f"block {kk['BLOCK_X']}"]
        out += ["grid " + " ".join(map(str, grid)), f"lds {kk['LDS']}", f"kargs {kk['KARG_SIZE']}"]
        seen = set()
        for a, v in args.items():
            if f"KA_{a.upper()}" not in kk:
                continue
            off = kk[f"KA_{a.upper()}"]
            seen.add(a.upper())
            if isinstance(v, tuple) and v[0] == "i64":
                out.append(f"arg {off} i64 {v[1]}")
            elif isinstance(v, tuple):
                out.append(f"arg {off} ptr {v[0]} {v[1]}")
            elif isinstance(v, str):
                out.append(f"arg {off} ptr {v}")
            elif isinstance(v, float):
                out.append(f"arg {off} f32 {v!r}")
            else:
                out.append(f"arg {off} i32 {int(v)}")
        missing = [key for key in kk if key.startswith("KA_") and key[3:] not in seen]
        for key in missing:
            if key[3:] not in ("GLOBAL_SCRATCH", "PROFILE_SCRATCH"):
                raise KeyError(f"{k}: no value for {key[3:]}")
            out.append(f"arg {kk[key]} null")
        self.lines += out + ["stage"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--build", default=str(TEP4 / "build"))
    ap.add_argument("--gpus", type=int, default=3, choices=(3, 4))
    ap.add_argument("--attn", default="global", choices=("global", "swa"))
    ap.add_argument("--seqs", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=162000)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--keep")
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    work = Path(a.keep) if a.keep else Path(tempfile.mkdtemp(prefix="ergo_layer_"))
    work.mkdir(parents=True, exist_ok=True)
    G = [0, 1, 2, 3] if a.gpus == 4 else [0, 1, 2, 0]
    rng = np.random.default_rng(a.seed)
    nseq = a.seqs
    S = nseq * Q
    R = S // 4
    glob = a.attn == "global"
    page = 128 if glob else 64

    def f(name, arr):
        p = work / f"{name}.in"
        if not p.exists():
            np.ascontiguousarray(arr).tofile(p)
        return p

    def rnd_bf16(name, shape, scale):
        return f(name, bf16_encode(rng.standard_normal(shape) * scale))

    # shared random inputs (every rank gets the same dense weights: timing and routing only)
    files = {
        "wqkv": rnd_bf16("wqkv", ((HQ + 2 * HK) * D, H), 1 / math.sqrt(H)),
        "wo": rnd_bf16("wo", (H, HQ * D), 1 / math.sqrt(HQ * D)),
        "gate": rnd_bf16("gate", (E, H), 1 / math.sqrt(H)),
        "wsu": rnd_bf16("wsu", (2048, H), 1 / math.sqrt(H)),
        "wsd": rnd_bf16("wsd", (H, 2048), 1 / math.sqrt(2048)),
        "x0": f("x0", bf16_encode(rng.standard_normal((S, H)))),
        "ones128": f("ones128", np.ones(D, np.float32)),
        "onesH": f("onesH", np.ones(H, np.float32)),
        "bc": f("bc", np.full(H, 0.5, np.float32)),
        "rc": f("rc", np.full(H, math.sqrt(0.75), np.float32)),
        "bias": f("bias", np.zeros(E, np.float32)),
        "escale": f("escale", np.ones((NL, H), np.float32)),
    }
    # KV / positions: request b has lens[b] tokens, its 7 new ones at the end
    lens = (
        rng.integers(int(a.ctx * 0.9), int(a.ctx * 1.1), nseq).astype(np.int32)
        if glob
        else np.full(nseq, a.ctx, np.int32)
    )
    nblk = -(-lens // page)
    if glob:
        mnb = -(-int(nblk.max()) // 16) * 16
        nb = -(-int(nblk.sum()) // 16) * 16
        bt = np.zeros((nseq, mnb), np.int32)
        perm, o = rng.permutation(int(nblk.sum())), 0
        for b in range(nseq):
            bt[b, : nblk[b]] = perm[o : o + nblk[b]]
            o += nblk[b]
    else:  # only the pages under the window
        first = np.maximum(0, lens - Q - 512 + 1) // page
        live = nblk - first
        mnb = -(-int(nblk.max()) // 16) * 16
        nb = int(live.sum())
        bt = np.zeros((nseq, mnb), np.int32)
        perm, o = rng.permutation(nb), 0
        for b in range(nseq):
            bt[b, first[b] : nblk[b]] = perm[o : o + live[b]]
            o += live[b]
    pos = (lens[:, None] - Q + np.arange(Q)[None, :]).reshape(-1)
    seq = np.repeat(np.arange(nseq), Q)
    slot = (bt[seq, pos // page] * page + pos % page).astype(np.int32)
    inv = 1e6 ** (-np.arange(0, D, 2) / D)
    ang = pos[:, None].astype(np.float64) * inv[None, :]
    files.update(
        bt=f("bt", bt),
        lens=f("lens", lens),
        cu=f("cu", (np.arange(nseq + 1) * Q).astype(np.int32)),
        slot=f("slot", slot),
        cos=f("cos", np.cos(ang).astype(np.float32)),
        sin=f("sin", np.sin(ang).astype(np.float32)),
        one=f("one", np.ones(1, np.float32)),
    )
    if glob:
        tiles = -(-lens // page)
        nseg = 64
        segm_tiles = max(16, -(-int(tiles.max()) // nseg))
        work_l = np.array(
            [
                b | (h << 16) | (s << 20)
                for b in range(nseq)
                for h in range(HK)
                for s in range(-(-int(tiles[b]) // segm_tiles))
            ],
            np.int32,
        )
        files.update(work=f("work", work_l), segm=f("segm", np.array([segm_tiles], np.int32)))
    kvb = nb * HK * D * page * (1 if glob else 2)

    st = Stage(a.build)
    L = [f"gpus {a.gpus}"]
    for r in range(4):
        L.append(f"on {G[r]}")
        L += [
            f"bufp2p xga{r} {S * H * 2} file {files['x0']}",  # the layer input, as if pushed by a boundary
            f"bufp2p xgf{r} {S * H * 2} u16 {SENT:#x}",
            f"bufp2p iba{r} {4 * R * H * 2} u16 {SENT:#x}",
            f"bufp2p ibf{r} {4 * R * H * 2} u16 {SENT:#x}",
            f"bufp2p ibs{r} {4 * R * H * 2} u16 {SENT:#x}",
        ]
        for n_ in (
            "wqkv",
            "wo",
            "gate",
            "wsu",
            "wsd",
            "bt",
            "lens",
            "cu",
            "slot",
            "cos",
            "sin",
            "one",
            "bias",
            "escale",
        ):
            sz = Path(files[n_]).stat().st_size
            L.append(f"buf {n_}{r} {sz} file {files[n_]}")
        for n_ in ("ones128", "onesH", "bc", "rc"):
            L.append(f"buf {n_}{r} {Path(files[n_]).stat().st_size} file {files[n_]}")
        if glob:
            L += [f"buf work{r} {work_l.nbytes} file {files['work']}", f"buf segm{r} 4 file {files['segm']}"]
            L += [
                f"buf so{r} {S * HQ * nseg * D * 4} zero",
                f"buf sm{r} {S * HQ * nseg * 4} zero",
                f"buf se{r} {S * HQ * nseg * 4} zero",
            ]
        L += [f"buf kc{r} {kvb} fill 0x30", f"buf vc{r} {kvb} fill 0x30"]
        L += [f"buf xa{r} {S * H * 2} zero", f"buf q{r} {S * HQ * D * 2} zero", f"buf ao{r} {S * HQ * D * 2} zero"]
        L += [f"buf kvs{r} {S * 2 * HK * D * 2} zero"]
        L += [f"buf res{r} {R * H * 4} fill 0x3c", f"buf xf{r} {S * H * 2} zero", f"buf xq{r} {S * H} zero"]
        L += [f"buf xs{r} {S * H // 32} zero", f"buf lg{r} {S * E * 4} zero"]
        for n_, sz in (("tid", S * TOPK * 4), ("tw", S * TOPK * 4), ("rank", S * TOPK * 4), ("slot8", S * TOPK * 4)):
            L.append(f"buf {n_}{r} {sz} zero")
        L += [f"buf hist{r} {64 * NL * 4} zero", f"buf off{r} {64 * NL * 4} zero", f"buf te{r} {MAXT * 4} zero"]
        L += [f"buf tt{r} {MAXT * BM * 4} zero", f"buf meta{r} 16 zero", f"buf sh{r} {S * 2048 * 2} zero"]
        L += [f"buf it{r} {MAXT * BM * I_DIM} zero", f"buf its{r} {MAXT * BM * I_DIM // 32} zero"]
        L += [f"buf y{r} {MAXT * BM * H * 2} zero"]
        for n_, nn, kk_ in (("wu", I_DIM, H), ("wd", H, I_DIM)):
            L += [f"buf {n_}{r} {NL * nn * kk_ // 2} fill 0x22", f"buf {n_}s{r} {NL * nn * kk_ // 32} fill 0x76"]
        L += [f"buf part{r} {64 * 1024 * 1024} zero", f"buf cnt{r} 65536 zero", f"buf nul{r} 4096 zero"]
    st.lines = L

    def tiles_of(name, m, n_):
        bm, bn, split = _geom(name)
        return -(-m // bm) * (n_ // bn) * split

    for r in range(4):
        st.disp(G[r], "ergo_ag_consume", [S * 4], {"XG": f"xga{r}", "XOut": f"xa{r}", "S": S})
    qk = "ergo_qkv_global_fp8kv_p128" if glob else "ergo_qkv_swa_bf16kv_p64"
    for r in range(4):
        args = {"QOut": f"q{r}", "KCache": f"kvs{r}", "VCache": f"vc{r}", "X": f"xa{r}", "W": f"wqkv{r}"}
        args.update(
            {"QNormW": f"ones128{r}", "KNormW": f"ones128{r}", "Cos": f"cos{r}", "Sin": f"sin{r}", "Slot": f"slot{r}"}
        )
        args.update({"Part": f"part{r}", "Cnt": f"cnt{r}", "M": S, "k_inv_scale": 1.0, "v_inv_scale": 1.0})
        st.disp(G[r], qk, [tiles_of(qk, S, (HQ + 2 * HK) * D)], args)
    sc = f"ergo_kv_scatter_{'fp8' if glob else 'bf16'}_p{page}"
    for r in range(4):  # staged k, v rows -> the paged caches
        args = {"KVStage": f"kvs{r}", "KCache": f"kc{r}", "VCache": f"vc{r}", "Slot": f"slot{r}", "S": S}
        args.update({"k_inv_scale": 1.0, "v_inv_scale": 1.0})
        st.disp(G[r], sc, [S], args)
    for r in range(4):
        if glob:
            k_str = (HK * D * page, D * page, page * 16, 16)
            args = {
                "segm_output_ptr": f"so{r}",
                "segm_max_ptr": f"sm{r}",
                "segm_expsum_ptr": f"se{r}",
                "query_ptr": f"q{r}",
            }
            args.update({"key_cache_ptr": f"kc{r}", "value_cache_ptr": f"vc{r}", "block_tables_ptr": f"bt{r}"})
            args.update(
                {
                    "seq_lens_ptr": f"lens{r}",
                    "k_scale_ptr": f"one{r}",
                    "v_scale_ptr": f"one{r}",
                    "segm_tiles_ptr": f"segm{r}",
                }
            )
            args.update(
                {"softcap": 0.0, "num_seqs": nseq, "num_blocks": nb, "query_stride_0": HQ * D, "query_stride_1": D}
            )
            args.update({"query_scales_stride_0": 0, "query_scales_stride_1": 0, "qq_bias_stride_0": 0})
            args.update({f"stride_k_cache_{i}": k_str[i] for i in range(4)})
            args.update({f"stride_v_cache_{i}": (HK * D * page, D * page, D * 16, 16)[i] for i in range(4)})
            args.update(
                {"block_table_stride": ("i64", mnb), "max_num_blocks_per_seq": mnb, "query_start_len_ptr": f"cu{r}"}
            )
            args["work_list"] = f"work{r}"
            st.disp(G[r], f"ergo_attn_verify_fp8kv_p{page}", [len(work_l)], args)
        else:
            args = {
                "query_ptr": f"q{r}",
                "key_cache_ptr": f"kc{r}",
                "value_cache_ptr": f"vc{r}",
                "output_ptr": f"ao{r}",
            }
            args.update({"block_tables_ptr": f"bt{r}", "seq_lens_ptr": f"lens{r}", "query_start_len_ptr": f"cu{r}"})
            args.update({"query_stride_0": HQ * D, "output_stride_0": HQ * D, "block_table_stride": ("i64", mnb)})
            args.update({"num_seqs": nseq, "query_scales_stride_0": 0, "query_scales_stride_1": 0})
            st.disp(G[r], "ergo_attn_swa_bf16kv_p64", [HK, nseq * 2], args)
    if glob:
        for r in range(4):
            args = {
                "output_ptr": f"ao{r}",
                "segm_output_ptr": f"so{r}",
                "segm_max_ptr": f"sm{r}",
                "segm_expsum_ptr": f"se{r}",
            }
            args.update({"seq_lens_ptr": f"lens{r}", "num_seqs": nseq, "segm_tiles_ptr": f"segm{r}"})
            args.update({"output_stride_0": HQ * D, "output_stride_1": D})
            st.disp(G[r], f"ergo_attn_reduce_s{nseg}_p{page}", [S, HQ], args)
    for r in range(4):
        args = {
            "Y": f"nul{r}",
            "X": f"ao{r}",
            "W": f"wo{r}",
            "Part": f"part{r}",
            "Cnt": f"cnt{r}",
            "M": S,
            "rows_per_rank": R,
        }
        args.update({f"Inbox{o}": (f"iba{o}", r * R * H * 2) for o in range(4)})
        st.disp(G[r], "ergo_dense_wo", [tiles_of("ergo_dense_wo", S, H)], args)
    for r in range(4):
        args = {
            "Inbox": f"iba{r}",
            "SInbox": f"nul{r}",
            "Residual": f"res{r}",
            "SharedScale": f"nul{r}",
            "PostW": f"onesH{r}",
        }
        args.update({"BranchC": f"bc{r}", "ResidC": f"rc{r}", "NextW": f"onesH{r}", "rows_per_rank": R, "my_rank": r})
        args.update({"eps": 1e-12, **{f"XG{o}": f"xgf{o}" for o in range(4)}})
        st.disp(G[r], "ergo_boundary_attn", [R], args)
    for r in range(4):
        st.disp(
            G[r],
            "ergo_ag_consume_mx",
            [S * 4],
            {"XG": f"xgf{r}", "XOut": f"xf{r}", "XQ": f"xq{r}", "XS": f"xs{r}", "S": S},
        )
    for r in range(4):
        args = {
            "Y": f"lg{r}",
            "X": f"xf{r}",
            "W": f"gate{r}",
            "Part": f"part{r}",
            "Cnt": f"cnt{r}",
            "M": S,
            "rows_per_rank": R,
        }
        args.update({f"Inbox{o}": f"nul{r}" for o in range(4)})
        st.disp(G[r], "ergo_dense_router", [tiles_of("ergo_dense_router", S, E)], args)
    for r in range(4):
        args = {"Logits": f"lg{r}", "Bias": f"bias{r}", "TopkId": f"tid{r}", "TopkW": f"tw{r}", "Rank": f"rank{r}"}
        args.update({"Hist": f"hist{r}", "S": S, "my_rank": r, "scale": 2.8284271247461903})
        st.disp(G[r], "ergo_route_topk", [-(-S // 16)], args)
    for r in range(4):
        args = {"TopkId": f"tid{r}", "Rank": f"rank{r}", "Hist": f"hist{r}", "Off": f"off{r}", "TokSlot": f"slot8{r}"}
        args.update({"TileE": f"te{r}", "TileTok": f"tt{r}", "Meta": f"meta{r}", "S": S, "my_rank": r})
        st.disp(G[r], f"ergo_route_bucket_m{BM}", [1], args)
    for r in range(4):
        args = {
            "Y": f"sh{r}",
            "X": f"xf{r}",
            "W": f"wsu{r}",
            "Part": f"part{r}",
            "Cnt": f"cnt{r}",
            "M": S,
            "rows_per_rank": R,
        }
        args.update({f"Inbox{o}": f"nul{r}" for o in range(4)})
        st.disp(G[r], "ergo_dense_shup", [tiles_of("ergo_dense_shup", S, 2048)], args)
    for r in range(4):
        args = {
            "Y": f"nul{r}",
            "X": f"sh{r}",
            "W": f"wsd{r}",
            "Part": f"part{r}",
            "Cnt": f"cnt{r}",
            "M": S,
            "rows_per_rank": R,
        }
        args.update({f"Inbox{o}": (f"ibs{o}", r * R * H * 2) for o in range(4)})
        st.disp(G[r], "ergo_dense_shdn", [tiles_of("ergo_dense_shdn", S, H)], args)
    common = {"tilee": None, "tiletok": None, "meta": None, "max_tiles": MAXT, "n_x_rows": S}
    for r in range(4):
        c = dict(common, tilee=f"te{r}", tiletok=f"tt{r}", meta=f"meta{r}")
        args = dict(y=f"it{r}", ys=f"its{r}", x=f"xq{r}", xs=f"xs{r}", w=f"wu{r}", ws=f"wus{r}", **c)
        st.disp(G[r], f"ergo_moe_up_{MOE}", [MAXT * (I_DIM // 128)], args)
    for r in range(4):
        c = dict(common, tilee=f"te{r}", tiletok=f"tt{r}", meta=f"meta{r}")
        args = dict(y=f"y{r}", x=f"it{r}", xs=f"its{r}", w=f"wd{r}", ws=f"wds{r}", **c)
        st.disp(G[r], f"ergo_moe_dn_{MOE}", [MAXT * (H // 128)], args)
    for r in range(4):
        args = {"y": f"y{r}", "tilee": f"te{r}", "tokslot": f"slot8{r}", "topkw": f"tw{r}", "escale": f"escale{r}"}
        args.update({"sharedpart": f"nul{r}", "rows_per_rank": R, "eps": 1e-12})
        args.update({f"inbox{o}": (f"ibf{o}", r * R * H * 2) for o in range(4)})
        args.update({f"sinbox{o}": f"nul{r}" for o in range(4)})
        st.disp(G[r], f"ergo_moe_combine_m{BM}_ns", [S], args)
    for r in range(4):
        args = {
            "Inbox": f"ibf{r}",
            "SInbox": f"ibs{r}",
            "Residual": f"res{r}",
            "SharedScale": f"onesH{r}",
            "PostW": f"onesH{r}",
        }
        args.update({"BranchC": f"bc{r}", "ResidC": f"rc{r}", "NextW": f"onesH{r}", "rows_per_rank": R, "my_rank": r})
        args.update({"eps": 1e-12, **{f"XG{o}": f"xga{o}" for o in range(4)}})
        st.disp(G[r], "ergo_boundary_moe", [R], args)
    n_disp = sum(1 for ln in st.lines if ln == "stage")
    st.lines.append("timestaged 0 1")
    for r in range(4):
        st.lines += [f"dump meta{r} {work / f'meta{r}.out'}"]
    st.lines.append(f"timestaged 0 {a.layers}")
    for r in range(4):
        for n_ in ("xga", "iba", "ibf", "ibs", "xgf"):
            st.lines.append(f"dump {n_}{r} {work / f'{n_}{r}.out'}")
    spec = work / "spec.txt"
    spec.write_text("\n".join(st.lines) + "\n")
    p = subprocess.run([str(Path(a.build) / "krun"), str(spec)], capture_output=True, text=True, check=False)
    times = [ln for ln in p.stdout.splitlines() if "timestaged" in ln]
    if p.returncode:
        print(p.stdout[-3000:], p.stderr[-2000:])
        return 1
    print(
        f"  {a.attn} layer, {nseq} requests x {Q} rows (S = {S}), ctx ~{a.ctx}, {a.gpus} GPUs, {n_disp} dispatches a layer"
    )
    print(f"  first layer (cold): {times[0].split(': ')[1]}")
    print(f"  steady state:       {times[-1].split(': ')[1]}")
    metas = [int(np.fromfile(work / f"meta{r}.out", np.int32)[0]) for r in range(4)]
    print(f"  expert tiles of {BM} rows a rank: {metas} (uniform routing ~{S * TOPK / 4 / NL:.0f} rows an expert)")
    xs_ = [np.fromfile(work / f"xga{r}.out", np.uint16).reshape(S, H) for r in range(4)]
    finite = all(np.isfinite(bf16_decode(x)).all() for x in xs_)
    same = all(np.array_equal(xs_[0], x) for x in xs_[1:])
    reset = all(
        (np.fromfile(work / f"{n_}{r}.out", np.uint16) == SENT).all()
        for r in range(4)
        for n_ in ("iba", "ibf", "ibs", "xgf")
    )
    ok = finite and same and reset
    print(
        f"  {'PASS' if finite else 'FAIL'} next-layer x finite; {'PASS' if same else 'FAIL'} identical on every rank; "
        f"{'PASS' if reset else 'FAIL'} inboxes back to -0.0"
    )
    print(f"SUMMARY: layer test {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _geom(kname):
    import re

    txt = (TEP4 / "kernels" / f"{kname}.asm").read_text(errors="replace")[:4000]
    return tuple(int(re.search(rf"\b{k}=(\d+)", txt).group(1)) for k in ("BLOCK_M", "BLOCK_N", "SPLIT_K"))


if __name__ == "__main__":
    sys.exit(main())
