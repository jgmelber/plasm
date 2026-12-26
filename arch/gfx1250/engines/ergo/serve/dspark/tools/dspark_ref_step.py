#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU numpy reference of one DSpark draft step on the real checkpoints.

Math (SGLang sglang_srt_models_dspark.py / sglang_srt_speculative_dspark_components_dspark_draft.py,
vLLM vllm_qwen3_dspark.py + qwen3_dflash.py; ~/plasm_work/ref/dspark_src):

  taps     : Ergo residual `res` after target layers [1, 16, 31, 46, 61], cast to BF16, concatenated
             in that order -> [n_ctx, 40960]
  ctx      : hidden_norm(fc(taps))                                   [n_ctx, 8192]
  ctx K/V  : per drafter layer l: K = RoPE_neox(k_norm(k_proj(ctx))), V = v_proj(ctx), positions 0..n_ctx-1
             (no input_layernorm on the context path)
  block    : sample_from_anchor = True (config has no override): K rows
             [anchor, mask(4) x (K-1)] at positions p .. p+K-1 (p = n_ctx = position of the anchor),
             embedded with the target's F32 tok_embeddings (cast to BF16)
  layers   : Qwen3: x += o_proj(attn(q_norm/k_norm, neox RoPE theta 1e6, GQA 64/8, over
             [ctx K/V ; block K/V]) -- causal inside the block: sliding_attention layers default to
             causal in SGLang/vLLM when config.json has no is_causal); x += down(silu(gate) * up)
  hidden   : norm(x)  (final norm.weight); row i predicts the token at position p + i + 1
  base     : hidden @ output.weight^T (target LM head, 262144)
  Markov   : step s: logits_s = base_s + markov_w2 @ markov_w1[prev_s]; prev_0 = anchor,
             prev_s = draft_{s-1}; draft_s = argmax (greedy) or a temperature sample
  confidence: sigmoid(proj([hidden_s ; markov_w1[prev_s]]) + bias)

Usage:
  dspark_ref_step.py --tokens 2 1120 5339 544 8630 593 --anchor 9997 --K 6 [--taps-cache f.npy]
The target taps need 62 target layers on CPU (~5-6 min for a few tokens); --taps-cache saves/reuses them.
--dump-dir writes the intermediates (ctx, per-layer K/V, hidden, base logits top-k, drafts) as .npy for
engine comparison.
"""

import argparse
import json
import os
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import ergo_ref_layers as er

TAPS = [1, 16, 31, 46, 61]
H, NQ, NKV, HD, INTER = 8192, 64, 8, 128, 16384
EPS = 1e-12
THETA = 1.0e6
MASK_ID = 4
RANK = 256
CAUSAL = True  # --non-causal flips it (Muse DFlash2 sets is_causal=false; DSpark does not)


class DsCkpt:
    """Single-file safetensors reader (the drafter has one shard named model.safetensors)."""

    def __init__(self, path):
        self.p = path
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            self.hdr = {k: v for k, v in json.loads(fh.read(n)).items() if k != "__metadata__"}
        self.base = 8 + n

    def get(self, name):
        v = self.hdr[name]
        a, b = v["data_offsets"]
        dt = {"F32": np.float32, "BF16": np.uint16}[v["dtype"]]
        m = np.memmap(self.p, dtype=np.uint8, mode="r", offset=self.base + a, shape=(b - a,))
        return m.view(dt).reshape(v["shape"])

    def f32(self, name):
        a = self.get(name)
        if a.dtype == np.uint16:
            return (np.asarray(a).astype(np.uint32) << 16).view(np.float32)
        return np.asarray(a, np.float32)


def bf(x):
    return er.bf16r(x)


def rms(x, w):
    x = x.astype(np.float32)
    y = x / np.sqrt(np.mean(x.astype(np.float64) ** 2, -1, keepdims=True) + EPS).astype(np.float32)
    return bf(bf(y) * w)  # HF Qwen3RMSNorm: weight * hidden.to(bf16)


def lin(x, w):  # x [M, K] (bf16 values), w [N, K] -> bf16 output
    return bf(x @ w.T)


def rope_neox(x, pos):  # x [M, nh, 128]; halves (i, i+64)
    inv = THETA ** (-np.arange(0, HD // 2, dtype=np.float64) * 2.0 / HD)
    ang = np.asarray(pos, np.float64)[:, None] * inv[None, :]
    c = np.cos(ang).astype(np.float32)[:, None, :]
    s = np.sin(ang).astype(np.float32)[:, None, :]
    x1, x2 = x[..., : HD // 2], x[..., HD // 2 :]
    return bf(np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], -1))


def target_taps(tokens, model, cache):
    if cache and os.path.exists(cache):
        print(f"taps: loading {cache}", file=sys.stderr)
        return np.load(cache)
    ck = er.Ckpt(model)
    toks = np.array(tokens)
    pos = np.arange(len(toks))
    emb = ck.get("tok_embeddings.weight")
    res = np.stack([np.asarray(emb[t], np.float32) for t in toks])
    x = er.rms(res, ck.f32("layers.0.attention_norm.weight"))
    taps = []
    t0 = time.time()
    for il in range(max(TAPS) + 1):
        p = f"layers.{il}."
        o = er.attention(ck, il, er.bf16r(x), pos)
        res, x = er.blend(
            o,
            res,
            ck.f32(p + "post_attention_norm.weight"),
            ck.f32(p + "post_attention_residual.scale"),
            ck.f32(p + "ffn_norm.weight"),
        )
        f = er.dense(ck, il, er.bf16r(x)) if il == 0 else er.moe(ck, il, er.bf16r(x))
        nxt = ck.f32(f"layers.{il + 1}.attention_norm.weight")
        res, x = er.blend(f, res, ck.f32(p + "post_ffn_norm.weight"), ck.f32(p + "post_ffn_residual.scale"), nxt)
        if il in TAPS:
            taps.append(er.bf16r(res))
        print(f"target layer {il} ({time.time() - t0:.0f} s)", file=sys.stderr, flush=True)
    taps = np.concatenate(taps, -1).astype(np.float32)  # [n, 40960]
    if cache:
        np.save(cache, taps)
    return taps


def attn_layer(ds, l, x_norm, pos_q, ctx_k, ctx_v):
    p = f"layers.{l}.self_attn."
    M = x_norm.shape[0]
    q = lin(x_norm, ds.f32(p + "q_proj.weight")).reshape(M, NQ, HD)
    k = lin(x_norm, ds.f32(p + "k_proj.weight")).reshape(M, NKV, HD)
    v = lin(x_norm, ds.f32(p + "v_proj.weight")).reshape(M, NKV, HD)
    q = rope_neox(rms(q, ds.f32(p + "q_norm.weight")), pos_q)
    k = rope_neox(rms(k, ds.f32(p + "k_norm.weight")), pos_q)
    K = np.concatenate([ctx_k, k], 0)  # [n_ctx + M, NKV, HD]
    V = np.concatenate([ctx_v, v], 0)
    n_ctx = ctx_k.shape[0]
    # Causal block: layer_types are all "sliding_attention" and config.json has no is_causal, so
    # SGLang (_get_dflash_layer_attention_params: default DECODER) and vLLM (_dflash_layer_causal)
    # both run these layers causally: block row i sees ctx + block rows 0..i (window 32768 >> n).
    mask = np.zeros((M, n_ctx + M), np.float32)
    if CAUSAL:
        mask[:, n_ctx:] = np.where(np.arange(M)[None, :] > np.arange(M)[:, None], -np.inf, 0.0)
    out = np.empty((M, NQ, HD), np.float32)
    for h in range(NQ):
        kh = h // (NQ // NKV)
        s = (q[:, h, :] @ K[:, kh, :].T) / np.sqrt(HD) + mask
        s = s - s.max(-1, keepdims=True)
        e = np.exp(s)
        out[:, h, :] = (e / e.sum(-1, keepdims=True)) @ V[:, kh, :]
    return lin(bf(out.reshape(M, NQ * HD)), ds.f32(p + "o_proj.weight"))


def mlp(ds, l, x):
    p = f"layers.{l}.mlp."
    g = lin(x, ds.f32(p + "gate_proj.weight"))
    u = lin(x, ds.f32(p + "up_proj.weight"))
    a = bf(bf(g / (1.0 + np.exp(-g))) * u)
    return lin(a, ds.f32(p + "down_proj.weight"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/data/models/Ergo")
    ap.add_argument("--draft", default="/mnt/data/models/Ergo-dspark/model.safetensors")
    ap.add_argument("--tokens", type=int, nargs="+", required=True, help="context tokens (prompt)")
    ap.add_argument("--anchor", type=int, required=True, help="the bonus token (target's next token)")
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--taps-cache")
    ap.add_argument("--dump-dir")
    ap.add_argument("--non-causal", action="store_true", help="non-causal block attention (not the checkpoint's)")
    a = ap.parse_args()
    global CAUSAL
    CAUSAL = not a.non_causal

    taps = target_taps(a.tokens, a.model, a.taps_cache)
    n = taps.shape[0]
    ds = DsCkpt(a.draft)
    t0 = time.time()

    # Phase A: context KV
    ctx = lin(bf(taps), ds.f32("fc.weight"))
    ctx = rms(ctx, ds.f32("hidden_norm.weight"))
    ctx_pos = np.arange(n)
    ctx_kv = []
    for l in range(5):
        p = f"layers.{l}.self_attn."
        k = lin(ctx, ds.f32(p + "k_proj.weight")).reshape(n, NKV, HD)
        v = lin(ctx, ds.f32(p + "v_proj.weight")).reshape(n, NKV, HD)
        ctx_kv.append((rope_neox(rms(k, ds.f32(p + "k_norm.weight")), ctx_pos), v))
    print(f"phase A done ({time.time() - t0:.0f} s)", file=sys.stderr, flush=True)

    # Phase B: block forward
    emb = er.Ckpt(a.model).get("tok_embeddings.weight")
    ids = [a.anchor] + [MASK_ID] * (a.K - 1)
    x = bf(np.stack([np.asarray(emb[t], np.float32) for t in ids]))
    pos_q = np.arange(n, n + a.K)
    for l in range(5):
        p = f"layers.{l}."
        h = attn_layer(ds, l, rms(x, ds.f32(p + "input_layernorm.weight")), pos_q, *ctx_kv[l])
        x = bf(x + h)
        h = mlp(ds, l, rms(x, ds.f32(p + "post_attention_layernorm.weight")))
        x = bf(x + h)
    hidden = rms(x, ds.f32("norm.weight"))  # [K, 8192]

    out_w = er.Ckpt(a.model).get("output.weight")
    V = out_w.shape[0]
    base = np.empty((a.K, V), np.float32)
    for c in range(0, V, 16384):
        w = (np.asarray(out_w[c : c + 16384]).astype(np.uint32) << 16).view(np.float32)
        base[:, c : c + 16384] = hidden @ w.T
    print(f"phase B done ({time.time() - t0:.0f} s)", file=sys.stderr, flush=True)

    w1 = ds.get("markov_head.markov_w1.weight")
    w2 = ds.f32("markov_head.markov_w2.weight")  # [V, 256]
    cw = ds.f32("confidence_head.proj.weight")[0]
    cb = float(ds.f32("confidence_head.proj.bias")[0])
    rng = np.random.default_rng(a.seed)
    prev = a.anchor
    drafts, confs = [], []
    for s in range(a.K):
        e = (np.asarray(w1[prev]).astype(np.uint32) << 16).view(np.float32)
        bias = w2 @ e
        lg = base[s] + bias
        top_base = int(np.argmax(base[s]))
        if a.temperature > 0:
            z = lg / a.temperature
            pr = np.exp(z - z.max())
            pr /= pr.sum()
            tok = int(rng.choice(V, p=pr))
        else:
            tok = int(np.argmax(lg))
        conf = 1.0 / (1.0 + np.exp(-(float(np.concatenate([hidden[s], bf(e)]) @ cw) + cb)))
        top5 = np.argsort(-lg)[:5]
        print(
            f"step {s}: prev {prev} -> draft {tok} (logit {lg[tok]:.3f} = base {base[s, tok]:.3f} + markov {bias[tok]:.3f}; base argmax {top_base} "
            f"{base[s, top_base]:.3f}) conf {conf:.4f} top5 {[(int(i), round(float(lg[i]), 3)) for i in top5]}"
        )
        drafts.append(tok)
        confs.append(conf)
        prev = tok
    print("drafts:", " ".join(map(str, drafts)))
    print("confidence:", " ".join(f"{c:.4f}" for c in confs))
    if a.dump_dir:
        os.makedirs(a.dump_dir, exist_ok=True)
        np.save(os.path.join(a.dump_dir, "taps.npy"), taps)
        np.save(os.path.join(a.dump_dir, "ctx.npy"), ctx)
        for l in range(5):
            np.save(os.path.join(a.dump_dir, f"ctx_k{l}.npy"), ctx_kv[l][0])
            np.save(os.path.join(a.dump_dir, f"ctx_v{l}.npy"), ctx_kv[l][1])
        np.save(os.path.join(a.dump_dir, "hidden.npy"), hidden)
        np.save(os.path.join(a.dump_dir, "drafts.npy"), np.array(drafts, np.int64))


if __name__ == "__main__":
    main()
