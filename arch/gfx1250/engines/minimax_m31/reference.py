# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Independent unsharded CPU reference for the Plasm short-context FP32 path."""

import argparse
import ctypes as C
import json
import mmap
from pathlib import Path

import numpy as np

gemv = C.CDLL(str(Path(__file__).resolve().parent / "build/reference.so")).gemv
gemv.argtypes = [C.c_int] * 3 + [C.c_void_p] * 4
gemv.restype = None


def checkpoint(directory):
    weights = {}
    for path in sorted(directory.glob("model-*.safetensors")):
        with path.open("rb") as f:
            data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            n = int.from_bytes(data[:8], "little")
            for name, info in json.loads(data[8 : 8 + n]).items():
                if not name.startswith("language_model."):
                    continue
                dtype = {"BF16": "<u2", "F32": "<f4", "F8_E4M3": "u1", "U8": "u1"}[info["dtype"]]
                weights[name.removeprefix("language_model.")] = np.ndarray(
                    info["shape"], dtype, data, 8 + n + info["data_offsets"][0]
                )
    return weights


def bf16(w):
    return (w.astype(np.uint32) << 16).view(np.float32)


def norm(x, weight):
    return x * (1 + bf16(weight)) / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def rotate(x, pos):
    p = pos * 1e7 ** (-np.arange(32, dtype=np.float32) / 32)
    a, b = x[:, :32], x[:, 32:64]
    x[:, :32], x[:, 32:64] = a * np.cos(p) - b * np.sin(p), a * np.sin(p) + b * np.cos(p)
    return x


def activation(g, u):
    g = np.minimum(g, 7)
    return g * np.exp(-np.logaddexp(0, -1.702 * g)) * (np.clip(u, -7, 7) + 1)


def forward(weights, token, kv, pos, layers, routes=None):
    def linear(name, x):
        w = weights[name + ".weight"]
        scale = weights.get(name + ".weight_scale")
        x = np.ascontiguousarray(x, dtype=np.float32)
        bits = w.shape[1] * w.itemsize * 8 // x.size
        assert bits in (4, 8, 16) and w.nbytes * 8 == w.shape[0] * x.size * bits
        assert x.size % 32 == 0 and (bits == 16 or scale.shape == (w.shape[0], x.size // 32))
        y = np.empty(w.shape[0], np.float32)
        gemv(
            bits,
            y.size,
            x.size,
            w.ctypes.data,
            None if scale is None else scale.ctypes.data,
            x.ctypes.data,
            y.ctypes.data,
        )
        return y

    h = bf16(weights["model.embed_tokens.weight"][token])
    for i in range(layers):
        name = f"model.layers.{i}."
        attn = name + "self_attn."
        x = norm(h, weights[name + "input_layernorm.weight"])
        q, k, v = [linear(attn + j + "_proj", x).reshape(-1, 128) for j in "qkv"]
        q = rotate(norm(q, weights[attn + "q_norm.weight"]), pos)
        k = rotate(norm(k, weights[attn + "k_norm.weight"]), pos)
        kv[i].append((k, v))
        keys, values = map(np.stack, zip(*kv[i]))
        scores = np.einsum("hqd,thd->hqt", q.reshape(4, 16, 128), keys) * np.float32(128**-0.5)
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        context = np.einsum("hqt,thd->hqd", probs, values)
        h = h + linear(attn + "o_proj", context.ravel())
        x = norm(h, weights[name + "post_attention_layernorm.weight"])
        moe = name + "block_sparse_moe."
        mlp = name + "mlp." if i < 3 else moe + "shared_experts."
        out = linear(mlp + "down_proj", activation(linear(mlp + "gate_proj", x), linear(mlp + "up_proj", x)))
        if i >= 3:
            score = 1 / (1 + np.exp(-(weights[moe + "gate.weight"] @ x)))
            ids = np.argsort(-(score + weights[moe + "e_score_correction_bias"]))[:4]
            if routes is not None:
                routes.append(ids)
            for e, prob in zip(ids, score[ids] * 2 / score[ids].sum()):
                expert = moe + f"experts.{e}."
                out += prob * linear(expert + "w2", activation(linear(expert + "w1", x), linear(expert + "w3", x)))
        h = h + out
        yield h
    if layers == 60:
        yield linear("lm_head", norm(h, weights["model.norm.weight"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("tokens", type=lambda x: list(map(int, x.split(","))))
    p.add_argument("--layers", type=int, default=60, choices=range(1, 61))
    p.add_argument("--compare", type=Path)
    p.add_argument("--routes", type=Path, help="Save top-4 expert IDs by token and MoE layer")
    p.add_argument("--save", type=Path)
    p.add_argument("--log", type=Path, help="Check every generated ID from a Plasm run")
    args = p.parse_args()
    prompt_length = len(args.tokens)
    if args.log:
        runs = [
            list(map(int, line.split("generated_ids:")[1].split()))
            for line in args.log.read_text().splitlines()
            if "generated_ids:" in line
        ]
        if not runs or not runs[0] or any(ids != runs[0] for ids in runs) or args.layers != 60:
            p.error("Need non-empty identical generations and all 60 layers")
        args.tokens.extend(runs[0][:-1])
    if not prompt_length or len(args.tokens) > 2048 or any(i < 0 or i >= 200064 for i in args.tokens):
        p.error("Invalid token or sequence length")
    w = checkpoint(args.model)
    cache = [[] for _ in range(60)]
    actual = np.fromfile(args.compare, "f4").reshape(-1, 60, 6144) if args.compare else None
    if args.log and actual is not None and len(actual) != len(args.tokens):
        p.error("Trace length must match prompt plus decode steps")
    worst = 0
    results = []
    routes = [] if args.routes else None
    for t, token in enumerate(args.tokens):
        residuals = []
        for layer, y in enumerate(forward(w, token, cache, t, args.layers, routes)):
            if layer == 60:
                if args.log and t >= prompt_length - 1 and y.argmax() != runs[0][t - prompt_length + 1]:
                    raise ValueError(f"CPU greedy token mismatch at position {t}")
                print(f"pos={t} next={y.argmax()} top5={np.argsort(-y)[:5]}", flush=True)
                continue
            residuals.append(y)
            if actual is not None:
                err = np.linalg.norm(actual[t, layer] - y) / np.linalg.norm(y)
                if not np.isfinite(err):
                    raise ValueError(f"non-finite residual at {t}/{layer}")
                if layer in (0, 2, 3, 59) or err > max(1e-3, worst * 1.25):
                    print(f"pos={t} layer={layer} rel_l2={err:.5g}", flush=True)
                worst = max(worst, err)
        results.append(residuals)
    if args.log:
        print(f"Matched {len(runs[0])} generated IDs in {len(runs)} runs")
    if args.routes:
        np.save(args.routes, np.array(routes, dtype=np.uint8).reshape(len(args.tokens), max(0, args.layers - 3), 4))
    if args.save:
        np.save(args.save, results)
    if actual is not None:
        print("max relative L2", worst)
        if worst > 1e-3:
            raise SystemExit(1)
