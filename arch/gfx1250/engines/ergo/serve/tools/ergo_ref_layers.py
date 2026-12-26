#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU numpy reference for the first N Ergo layers, to check ergo_serve_kfd bring-up.

  ergo_serve_kfd /mnt/data/models/Ergo 65 4 --layers 1 --dump /tmp/h1.f32 --selftest 1 2 1234 5678
  python3 tools/ergo_ref_layers.py --model /mnt/data/models/Ergo --layers 1 --tokens 2 1234 5678 --cmp /tmp/h1.f32
  python3 tools/ergo_ref_layers.py --layers 64 --lm --gen 4 --tokens 2 1234 5678   # full-model greedy reference

Computes the residual stream after layers 0..N-1 (what ergo_cb_forward leaves in x_hidden when
ergo_cb_debug_layers = N) for one prompt (positions 0..M-1), in F32 with BF16-rounded GEMM inputs
(like the engine). Differences to expect vs the engine: FP8 KV + FP8 Q/P in attention (~1e-2
relative on the attention branch), MXFP4 expert activations (engine, A4W4) vs BF16 here, BF16
all-reduce of partials. Layer 0 (dense) should match to ~1e-2 relative; layer 1+ a few e-2.
Math follows sglang_srt_models_ergo.py: RMSNorm eps 1e-12 with F32 weights as-is, q/k per-head
norms, GPT-J (interleaved) RoPE theta 1e6 on sliding layers (window 512), NoPE on (il+1)%4==0,
residual blend bc*RMSNorm(branch)*post_w + rc*res, relu^2 FFNs, sigmoid top-8 router (+bias for
selection, renormalised * sqrt(8)), per-expert output RMSNorm, shared expert output RMSNorm.
Only numpy is needed (no torch / ml_dtypes). Memory: ~6 GiB for layer 1.
"""

import argparse
import json
import os
import struct
import sys

import numpy as np

EPS = 1e-12
H, NQ, NKV, HD, WIN = 8192, 64, 8, 128, 512


class Ckpt:
    def __init__(self, d):
        self.d, self.idx = d, {}
        for f in sorted(os.listdir(d)):
            if f.startswith("model-") and f.endswith(".safetensors"):
                p = os.path.join(d, f)
                with open(p, "rb") as fh:
                    n = struct.unpack("<Q", fh.read(8))[0]
                    hdr = json.loads(fh.read(n))
                for k, v in hdr.items():
                    if k != "__metadata__":
                        self.idx[k] = (p, 8 + n, v)

    def get(self, name):
        p, base, v = self.idx[name]
        a, b = v["data_offsets"]
        dt = {"F32": np.float32, "BF16": np.uint16, "U8": np.uint8}[v["dtype"]]
        m = np.memmap(p, dtype=np.uint8, mode="r", offset=base + a, shape=(b - a,))
        arr = m.view(dt).reshape(v["shape"])
        if v["dtype"] == "BF16":
            return arr
        return arr

    def f32(self, name):
        a = self.get(name)
        if a.dtype == np.uint16:
            return (a.astype(np.uint32) << 16).view(np.float32)
        return np.asarray(a, dtype=np.float32)


def bf16r(x):  # round-to-nearest-even to bf16, back to f32
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.view(np.float32)


def rms(x, w=None):
    y = x / np.sqrt(np.mean(x.astype(np.float64) ** 2, -1, keepdims=True) + EPS).astype(np.float32)
    return y * w if w is not None else y


def res_coeff(s):
    bc = 1.0 / (1.0 + np.exp(-s))
    rc = np.where(s < 1.0, np.sqrt(np.maximum(1.0 - bc * bc, 0)), bc * np.sqrt(2 * np.exp(-s) + np.exp(-2 * s)))
    return bc.astype(np.float32), rc.astype(np.float32)


def blend(br, res, post_w, s, next_w):
    bc, rc = res_coeff(s)
    res = bc * rms(br, post_w) + rc * res
    return res, rms(res, next_w)


def rope_gptj(x, pos):  # x [M, nh, 128]; pairs (2i, 2i+1); theta 1e6
    i = np.arange(HD // 2, dtype=np.float64)
    f = 1e6 ** (-2 * i / HD)
    a = pos[:, None].astype(np.float64) * f[None, :]
    c, s = np.cos(a).astype(np.float32)[:, None, :], np.sin(a).astype(np.float32)[:, None, :]
    xe, xo = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = xe * c - xo * s
    out[..., 1::2] = xo * c + xe * s
    return out


def attention(ck, il, xb, pos):
    p = f"layers.{il}.attention."
    qkv = xb @ ck.f32(p + "wqkv.weight").T  # [M, 10240]
    M = xb.shape[0]
    q = qkv[:, : NQ * HD].reshape(M, NQ, HD)
    k = qkv[:, NQ * HD : (NQ + NKV) * HD].reshape(M, NKV, HD)
    v = qkv[:, (NQ + NKV) * HD :].reshape(M, NKV, HD)
    q = rms(q, ck.f32(p + "q_norm.weight"))
    k = rms(k, ck.f32(p + "k_norm.weight"))
    is_global = (il + 1) % 4 == 0
    if not is_global:
        q, k = rope_gptj(q, pos), rope_gptj(k, pos)
    out = np.zeros((M, NQ, HD), np.float32)
    for t in range(M):
        lo = 0 if is_global else max(0, t + 1 - WIN)
        for h in range(NQ):
            kv = h // (NQ // NKV)
            s = (k[lo : t + 1, kv] @ q[t, h]) / np.sqrt(HD)
            pr = np.exp(s - s.max())
            out[t, h] = (pr @ v[lo : t + 1, kv]) / pr.sum()
    o = bf16r(out.reshape(M, NQ * HD)) @ ck.f32(p + "wo.weight").T
    return o


def mxfp4_dequant(q4, sc):
    lut = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)
    v = np.stack([lut[q4 & 15], lut[q4 >> 4]], -1).reshape(*q4.shape[:-1], -1)
    return v * np.repeat(2.0 ** (sc.astype(np.float32) - 127), 32, -1)


def moe(ck, il, xb):
    p = f"layers.{il}.feed_forward."
    logits = xb @ ck.f32(p + "gate_kernel").astype(np.float32)  # ckpt [8192, 256] (in, out)
    score = 1.0 / (1.0 + np.exp(-logits))
    sel = score + ck.f32(p + "router_bias")[None, :]
    up, ups = ck.get(p + "up_proj"), ck.get(p + "up_proj_scale")
    dn, dns = ck.get(p + "down_proj"), ck.get(p + "down_proj_scale")
    eon = ck.f32(p + "expert_output_norm.scale")
    routed = np.zeros((xb.shape[0], H), np.float32)
    cache = {}
    for t in range(xb.shape[0]):
        top = np.argsort(-sel[t], kind="stable")[:8]
        w = score[t, top] / (score[t, top].sum() + 1e-20) * np.float32(2.8284271247461903)
        for e, we in zip(top, w):
            if e not in cache:
                cache[e] = (
                    mxfp4_dequant(np.asarray(up[e]), np.asarray(ups[e])),
                    mxfp4_dequant(np.asarray(dn[e]), np.asarray(dns[e])),
                )
            Wu, Wd = cache[e]
            h = np.maximum(xb[t] @ Wu.T, 0) ** 2
            y = h @ Wd.T
            routed[t] += we * rms(y, eon[e])
    su = ck.f32(p + "shared_up_proj")  # ckpt [in 8192, out 8192]
    sd = ck.f32(p + "shared_down_proj")  # ckpt [in 8192, out 8192]
    sh = bf16r(np.maximum(xb @ su, 0) ** 2) @ sd
    return routed + rms(sh, ck.f32(p + "shared_expert_output_norm.scale"))


def dense(ck, il, xb):
    p = f"layers.{il}.feed_forward."
    h = np.maximum(xb @ ck.f32(p + "up.weight").T, 0) ** 2
    return bf16r(h) @ ck.f32(p + "down.weight").T


def run_layers(ck, toks, n_layers):
    pos = np.arange(len(toks))
    emb = ck.get("tok_embeddings.weight")
    res = np.stack([np.asarray(emb[t], np.float32) for t in toks])  # no embedding norm
    x = rms(res, ck.f32("layers.0.attention_norm.weight"))
    for il in range(n_layers):
        p = f"layers.{il}."
        o = attention(ck, il, bf16r(x), pos)
        res, x = blend(
            o,
            res,
            ck.f32(p + "post_attention_norm.weight"),
            ck.f32(p + "post_attention_residual.scale"),
            ck.f32(p + "ffn_norm.weight"),
        )
        f = dense(ck, il, bf16r(x)) if il == 0 else moe(ck, il, bf16r(x))
        nxt = ck.f32(f"layers.{il + 1}.attention_norm.weight") if il + 1 < 64 else ck.f32("norm.weight")
        res, x = blend(f, res, ck.f32(p + "post_ffn_norm.weight"), ck.f32(p + "post_ffn_residual.scale"), nxt)
        print(f"layer {il}: |res| rms {np.sqrt(np.mean(res**2)):.4f}", file=sys.stderr, flush=True)
    return res, x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/data/models/Ergo")
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--tokens", type=int, nargs="+", required=True)
    ap.add_argument("--out", help="write the reference residual F32 [M, 8192]")
    ap.add_argument("--cmp", help="engine dump (ergo_serve_kfd --dump) to compare against")
    ap.add_argument("--lm", action="store_true", help="with --layers 64: LM head argmax of the last token")
    ap.add_argument("--gen", type=int, default=1, help="with --lm: greedy steps (full recompute per step)")
    a = ap.parse_args()
    ck = Ckpt(a.model)
    toks = list(a.tokens)
    gen = []
    for step in range(max(1, a.gen)):
        res, x = run_layers(ck, np.array(toks), a.layers)
        if not a.lm or a.layers != 64:
            break
        out_w = ck.get("output.weight")
        last = bf16r(x[-1])
        logits = np.empty(out_w.shape[0], np.float32)
        for c in range(0, out_w.shape[0], 16384):  # chunked bf16 -> f32 LM head
            w = (np.asarray(out_w[c : c + 16384]).astype(np.uint32) << 16).view(np.float32)
            logits[c : c + 16384] = w @ last
        top = np.argsort(-logits)[:5]
        print(
            f"step {step}: argmax {int(top[0])} top5 {[(int(i), round(float(logits[i]), 3)) for i in top]}", flush=True
        )
        gen.append(int(top[0]))
        toks.append(int(top[0]))
    if gen:
        print("greedy continuation:", " ".join(map(str, gen)))
    if a.out:
        res.astype(np.float32).tofile(a.out)
    if a.cmp:
        n = len(a.tokens)
        eng = np.fromfile(a.cmp, np.float32).reshape(-1, H)[:n]
        for t in range(n):
            d = eng[t] - res[t]
            rel = np.linalg.norm(d) / (np.linalg.norm(res[t]) + 1e-30)
            cos = float(eng[t] @ res[t] / (np.linalg.norm(eng[t]) * np.linalg.norm(res[t]) + 1e-30))
            print(f"tok {t}: rel_l2 {rel:.3e} cos {cos:.6f} max_abs {np.abs(d).max():.3e}")


if __name__ == "__main__":
    main()
