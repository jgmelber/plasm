# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""CPU-only DeepSeek-V4.1-Flash operator oracle. A request owns one Cache instance."""

from dataclasses import dataclass, field

import numpy as np
from fixture import Fixture, Trace  # noqa: F401  (re-export: callers import Trace from golden)
from golden_math import bf, candidate_mask, dot_rows, ngrams, rotate, route, select, sigmoid, sparse, split_mix

D = 5120
OWNERS = (2, 8, 14, 20)
INDEX = (*OWNERS, 24, 28, 32, 36)
MODES = ("ref", "tp4", "ep4_dpa")
DEFAULT_LAYERS = (0, 2, 14, 20, 24)


@dataclass
class Cache:
    position: int = 0
    history: list = field(default_factory=list)
    windows: dict = field(default_factory=dict)
    main: dict = field(default_factory=dict)
    keys: dict = field(default_factory=dict)
    partial: dict = field(default_factory=dict)


def joined(old, new):
    return new.copy() if old is None else np.concatenate((old, new), axis=0)


def window_rows(history, new):
    """Chronological views into the union, with no future tokens visible."""
    window = joined(history, new)
    offset = len(window) - len(new)
    rows = [window[max(0, end - 128) : end] for end in range(offset + 1, len(window) + 1)]
    return window[-128:].copy(), rows


def shifted_indices(start, length, ids, total):
    out = np.full(min(512, total), -1, np.int32)
    out[: len(ids)] = ids + (128 if start else length)
    return out


def window_indices(start, length, j):
    """Return physical KV indices in the same tile order as model.py."""
    t = start + j
    if start:
        idx = (np.arange(128, dtype=np.int32) + t + 1) % 128
    else:
        idx = np.arange(min(128, length), dtype=np.int32) + max(0, t - 127)
    idx[idx > t] = -1
    return idx


def validate_layers(layers):
    if not layers or tuple(sorted(set(layers))) != layers or layers[0] < 0 or layers[-1] >= 40:
        raise ValueError("select increasing backbone layers 0 through 39")
    for i in layers:
        if i >= 2:
            for group in (INDEX, OWNERS):
                need = max(j for j in group if j <= i)
                if need not in layers:
                    raise ValueError(f"layer {i} requires layer {need}")


class Golden(Fixture):
    def __init__(self, seed=41, trace=None, compact=False, mode="ref"):
        super().__init__(seed, trace)
        self.compact = compact
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.column = "replicated" if mode == "ep4_dpa" else "column"
        self.row = "replicated" if mode == "ep4_dpa" else "row"
        self.index_tp = "column" if mode == "ref" else "replicated"

    def rope(self, name, x, positions, comp, inverse=False):
        out = rotate(x, positions, comp, inverse)
        self.trace(name, x=x, positions=positions, y=out)
        return out

    def hc(self, name, h, incoming):
        flat = h.reshape(len(h), -1)
        w = self.rand(name + ".fn", (24, 20480), 0.006)
        base = self.rand(name + ".base", 24, 0.2)
        scale = np.array([0.4, 0.35, 0.2], np.float32)
        logits = (dot_rows(flat, w)) / np.sqrt((flat * flat).mean(-1, keepdims=True) + 1e-20)
        self.trace(name + ".mix", x=h, w=w, y=logits)
        pre, post, comb = split_mix(logits, scale, base)
        self.trace(name + ".split", x=logits, scale=scale, base=base, pre=pre, post=post, comb=comb)
        x = self.collapse(name, h, incoming)
        return self.norm(name + ".norm", x), pre, post, comb

    def collapse(self, name, h, pre):
        y = bf((h * pre[..., None]).sum(1))
        self.trace(name + ".pre", x=h, pre=pre, y=y)
        return y

    def post(self, name, h, x, post, comb):
        out = bf(x[:, None, :] * post[:, :, None] + comb.transpose(0, 2, 1) @ h)
        self.trace(name + ".post", residual=h, x=x, post=post, comb=comb, y=out)
        return out

    def engram(self, layer, h, history, tokens, pad):
        name = f"l{layer}.engram"
        ids = ngrams(layer, history, tokens, pad)
        self.trace(name + ".ids", history=np.asarray(history, np.int64), tokens=tokens, pad=pad, y=ids)
        size = {1: 384006168, 14: 384016682}[layer]
        vectors = self.embedding(name + ".embed", ids, 256, size, True)
        kv = self.linear(name + ".wkv", vectors.reshape(len(h), 6144), 5 * D)
        key = kv[:, : 4 * D].reshape(-1, 4, D)
        val = kv[:, 4 * D :]
        wq = bf(1 + self.rand(name + ".q", (4, D)))
        wk = bf(1 + self.rand(name + ".k", (4, D)))
        dot = (h * (wq * wk) * key).sum(-1)
        dot *= (1 / np.sqrt((h * h).mean(-1) + 1e-20)) * (1 / np.sqrt((key * key).mean(-1) + 1e-20))
        dot *= np.float32(D**-0.5)
        gate = sigmoid(np.copysign(np.sqrt(np.maximum(abs(dot), 1e-6)), dot))
        gate[tokens == -1] = 0
        out = bf(h + gate[..., None] * val[:, None, :])
        self.trace(name + ".gate", x=h, key=key, value=val, wq=wq, wk=wk, gate=gate, y=out)
        return out

    def moe(self, layer, x, image=None):
        name = f"l{layer}.moe"
        size, k = (384, 6) if layer < 40 else (128, 3)
        logits = self.linear(name + ".gate", x, size, "bf16", output_bf=False)
        bias = self.rand(name + ".bias", size)
        if image is not None:
            bias = np.where(image[:, None], self.rand(name + ".bias_vl", size), bias)
        ids, weights = route(logits, bias, k)
        self.trace(name + ".route", logits=logits, bias=bias, ids=ids, weights=weights)

        split = self.mode == "tp4"
        gu = "column" if split else "replicated"
        down = "partial" if split else "replicated"

        def expert(tag, rows, kind, w=None):
            g = self.linear(tag + ".w1", rows, 2304, kind, gu)
            up = self.linear(tag + ".w3", rows, 2304, kind, gu)
            clipped = np.minimum(g, 10)
            a = (clipped * sigmoid(clipped)) * np.clip(up, -10, 10)
            if w is not None:
                a *= w[:, None]
            y = bf(a)
            self.trace(
                tag + ".swiglu", gate=g, up=up, y=y, weight=w if w is not None else np.ones(len(rows), np.float32)
            )
            return self.linear(tag + ".w2", y, D, kind, down)

        partial = np.zeros((4, len(x), D), np.float32)
        for i in np.unique(ids):
            r, slot = np.where(ids == i)
            rank = int(i) // (size // 4)
            y = expert(name + f".expert{i}", x[r], "fp4", weights[r, slot])
            if split:
                partial[:, r] += y
            else:
                partial[rank, r] += y
        shared = expert(name + ".shared", x, "fp8")
        out = bf((partial + shared).sum(0) if split else partial.sum(0) + shared)
        self.trace(name + ".reduce", partial=partial, shared=shared, y=out)
        return out

    def compress(self, layer, x, positions, state):
        p = f"l{layer}.compress"
        ratio = 2 if layer < 20 else 1
        v = self.linear(p + ".wkv", x, 512, "bf16", output_bf=ratio == 1)
        if ratio == 2:
            g = self.linear(p + ".wgate", x, 512, "bf16", output_bf=False)
            if positions[0] % 2:
                prev_v, prev_g = state.partial.pop(layer)
                v, g = joined(prev_v, v), joined(prev_g, g)
            if len(v) % 2:
                state.partial[layer] = v[-1:].copy(), g[-1:].copy()
                self.trace(p + ".partial", x=v[-1:], score=g[-1:])
                v, g = v[:-1], g[:-1]
            if not len(v):
                return
            a = g.reshape(-1, 2, 512)
            prob = np.exp(a - a.max(1, keepdims=True))
            prob /= prob.sum(1, keepdims=True)
            pooled = bf((v.reshape(-1, 2, 512) * prob).sum(1))
            self.trace(p + ".pool", kv=v, score=g, y=pooled)
            v = pooled
        latent = self.norm(p + ".norm", v)
        pos = positions[0] // ratio * ratio + np.arange(len(v)) * ratio
        # K is projected from the unrotated latent. Both RoPE operations use the group origin.
        key = self.norm(p + ".knorm", self.linear(p + ".wk", latent, 128, "bf16"))
        key = self.round(p + ".index", self.rope(p + ".krope", key, pos, True), "index")
        kv = self.round(p + ".main", self.rope(p + ".rope", latent, pos, True), "latent")
        state.main[layer] = joined(state.main.get(layer), kv)
        state.keys[layer] = joined(state.keys.get(layer), key)
        self.trace(p + ".append", positions=pos, main=kv, index=key)

    def index(self, layer, x, qr, positions, state, shared):
        p = f"l{layer}.index"
        owner = max(i for i in OWNERS if i <= layer)
        r = 2 if layer < 20 else 1
        key = state.keys.get(owner, np.empty((0, 128), np.float32))
        if (positions[-1] + 1) // r == 0:
            shared["ids"] = [np.empty(0, np.int32) for _ in positions]
            shared["owner"] = owner
            return
        q = self.linear(p + ".wq_b", qr, 4096, tp=self.index_tp).reshape(len(x), 32, 128)
        q = self.round(p + ".q", self.rope(p + ".rope", q, positions, True), "index")
        weights = bf(self.linear(p + ".weights", x, 32, "bf16", self.index_tp) * np.float32(1 / 64))
        indexes = []
        masks = []
        for j, t in enumerate(positions):
            count = int((t + 1) // r)
            k = key[:count]
            if len(k) != count:
                raise ValueError("incomplete index history")
            scores = np.maximum(bf(q[j] @ k.T), 0)
            weighted = bf(scores * weights[j, :, None])
            parts = (
                bf(weighted.reshape(4, 8, count).sum(axis=1))
                if self.mode == "ref"
                else bf(weighted.sum(axis=0, keepdims=True))
            )
            score = bf(parts.sum(axis=0))
            if layer == 20:
                masks.append(candidate_mask(score))
            if layer > 20:
                score = np.where(shared["mask"][j], score, -np.inf)
            idx = np.sort(select(score, 512)).astype(np.int32)
            indexes.append(idx)
            self.trace(
                p + f".select{j}",
                q=q[j],
                keys=k,
                w=weights[j],
                partial=parts,
                score=score,
                indices=idx,
                topk_idxs=shifted_indices(int(positions[0]), len(x), idx, len(key)),
                candidates=masks[-1] if layer == 20 else shared["mask"][j] if layer > 20 else np.empty(0, bool),
            )
        if layer == 20:
            shared["mask"] = masks
        shared["ids"] = indexes
        shared["owner"] = owner

    def qkv(self, layer, x, positions, comp):
        p = f"l{layer}.attn"
        qr = self.norm(p + ".qnorm", self.linear(p + ".wq_a", x, 1280))
        q = self.linear(p + ".wq_b", qr, 32768, tp=self.column).reshape(len(x), 64, 512)
        q = self.rope(p + ".qrope", q, positions, comp)
        return qr, q, self.window_kv(layer, x, positions, comp)

    def window_kv(self, layer, x, positions, comp):
        p = f"l{layer}.attn"
        kv = self.norm(p + ".kvnorm", self.linear(p + ".wkv", x, 512))
        return self.round(p + ".window", self.rope(p + ".krope", kv, positions, comp), "window")

    def output_projection(self, layer, q, rows, positions, comp):
        p = f"l{layer}.attn"
        sink = self.rand(p + ".sink", 64, 0.5)
        out = []
        for j, (kv, valid) in enumerate(rows):
            y = sparse(q[j], kv, sink, valid)
            self.trace(p + f".sparse{j}", q=q[j], kv=kv, valid=valid, sink=sink, y=y)
            out.append(y)
        o = self.rope(p + ".inverse", np.stack(out), positions, comp, True)
        o = self.round(p + ".o", o.reshape(len(q), 8, 4096), "window")
        grouped = []
        for g in range(8):
            # The source dequantizes each 32x32 FP8 weight tile into BF16.
            tag = p + f".wo_a.g{g}"
            result = []
            for j in (0, 512):
                w, aux = self.weight_tile(tag, 4096, 512, j, "fp8")
                if self.trace.include_weights:
                    self.trace(tag + f".W{j}", **aux)
                result.append(bf(dot_rows(o[:, g], bf(w))))
            y = np.concatenate(result, -1)
            self.trace(tag, x=o[:, g], y=y)
            grouped.append(y)
        return self.linear(p + ".wo_b", np.concatenate(grouped, -1), D, tp=self.row)

    def attention(self, layer, x, positions, state, shared):
        comp = layer >= 2
        qr, q, kv = self.qkv(layer, x, positions, comp)
        if layer in OWNERS:
            self.compress(layer, x, positions, state)
        if layer in INDEX:
            self.index(layer, x, qr, positions, state, shared)
        history = state.windows.get(layer)
        start = int(positions[0])
        if (0 if history is None else len(history)) != min(start, 128):
            raise ValueError("missing window")
        state.windows[layer], views = window_rows(history, kv)
        rows = []
        for j, window in enumerate(views):
            ids = shared["ids"][j] if comp else np.empty(0, np.int32)
            total = len(state.main.get(shared["owner"], ())) if comp else 0
            slots = window_indices(start, len(x), j)
            shifted = shifted_indices(start, len(x), ids, total)
            topk = np.concatenate((slots, shifted))
            if self.compact:
                topk = topk[topk >= 0]
            valid = topk >= 0
            v = np.zeros((len(topk), 512), np.float32)
            compressed = state.main[shared["owner"]][ids] if len(ids) else v[:0]
            v[valid] = np.concatenate((window, compressed), axis=0)
            rows.append((v, valid))
            self.trace(
                f"l{layer}.attn.gather{j}",
                window=window,
                compressed=compressed,
                indices=ids,
                topk_idxs=topk,
                valid=valid,
                y=v,
            )
        return self.output_projection(layer, q, rows, positions, comp)

    def block(self, i, h, pre, attention, image=None):
        for kind in ("attn", "ffn"):
            tag = f"l{i}.hc.{kind}"
            x, pre, post, comb = self.hc(tag, h, pre)
            sub = attention(x) if kind == "attn" else self.moe(i, x, image)
            h = self.post(tag, h, sub, post, comb)
        return h, pre

    def forward(self, ids, state, layers=DEFAULT_LAYERS, compressed=None, pad=2, head=False):
        layers = tuple(layers)
        validate_layers(layers)
        ids = np.asarray(ids, np.int64)
        if ids.ndim != 1 or not len(ids):
            raise ValueError("provide a nonempty 1-D chunk")
        tokens = ids % 99092 if compressed is None else np.asarray(compressed, np.int64)
        if tokens.shape != ids.shape:
            raise ValueError("compressed ID count")
        pos = state.position + np.arange(len(ids))
        emb = self.embedding("embed", ids, D)
        h = np.repeat(emb[:, None], 4, 1)
        pre = np.zeros((len(ids), 4), np.float32)
        pre[:, 0] = 1
        self.trace("expand", x=emb, y=h, pre=pre)
        shared, taps = {}, []
        for i in layers:
            if i in (1, 14):
                h = self.engram(i, h, state.history, tokens, pad)
            if i in (37, 38, 39):
                taps.append(bf(h.mean(axis=1)))
                self.trace(f"l{i}.tap", x=h, y=taps[-1])
            h, pre = self.block(i, h, pre, lambda x: self.attention(i, x, pos, state, shared), tokens == -1)  # noqa: B023
        state.position += len(ids)
        state.history = (state.history + tokens.tolist())[-3:]
        hidden = self.collapse("output", h, pre)
        logits = self.head(self.norm("norm", hidden[-1:])) if head else None
        return hidden, logits, np.concatenate(taps, -1) if taps else None

    def head(self, x, name="head"):
        y = self.linear(name, x, 129280, "bf16", self.column, output_bf=False)
        self.trace(name + ".argmax", x=y, y=y.argmax(-1))
        return y
