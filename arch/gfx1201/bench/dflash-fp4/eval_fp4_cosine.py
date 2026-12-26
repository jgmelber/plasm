#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Evaluate E2M1 FP4 (g=16, g=32, MXFP4 UE8M0) vs Q4_0 vs Q8_0 cosine similarity
on actual RadixArk/Qwen4-35B-A3B-Dflash2 weights (model.safetensors).
"""

import json
import os
import struct
import sys

import numpy as np

# Exact E2M1 FP4 representable values (magnitudes: 0, 0.5, 1, 1.5, 2, 3, 4, 6)
E2M1_VALS = np.array(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32
)

# Midpoints for nearest-neighbor quantization to E2M1
E2M1_MIDS = 0.5 * (E2M1_VALS[:-1] + E2M1_VALS[1:])


def bf16_to_f32(raw_bytes: bytes, shape) -> np.ndarray:
    u16 = np.frombuffer(raw_bytes, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape)


def quant_dequant_q8_0(w: np.ndarray, g: int = 32) -> np.ndarray:
    flat = w.reshape(-1)
    pad = (-flat.size) % g
    if pad:
        flat = np.pad(flat, (0, pad))
    blk = flat.reshape(-1, g)
    amax = np.max(np.abs(blk), axis=1, keepdims=True)
    scale = np.where(amax > 0, amax / 127.0, 1.0)
    q = np.clip(np.round(blk / scale), -127, 127)
    out = (q * scale).reshape(-1)
    return out[: w.size].reshape(w.shape)


def quant_dequant_q4_0(w: np.ndarray, g: int = 32) -> np.ndarray:
    flat = w.reshape(-1)
    pad = (-flat.size) % g
    if pad:
        flat = np.pad(flat, (0, pad))
    blk = flat.reshape(-1, g)
    amax = np.max(np.abs(blk), axis=1, keepdims=True)
    scale = np.where(amax > 0, amax / 7.0, 1.0)
    q = np.clip(np.round(blk / scale), -8, 7)
    out = (q * scale).reshape(-1)
    return out[: w.size].reshape(w.shape)


def quant_dequant_fp4_e2m1(w: np.ndarray, g: int = 16, ue8m0: bool = False) -> np.ndarray:
    flat = w.reshape(-1)
    pad = (-flat.size) % g
    if pad:
        flat = np.pad(flat, (0, pad))
    blk = flat.reshape(-1, g)
    amax = np.max(np.abs(blk), axis=1, keepdims=True)
    if ue8m0:
        # Power-of-2 scale (MXFP4 style): smallest 2^e >= amax / 6.0
        scale = np.where(amax > 0, np.exp2(np.ceil(np.log2(np.maximum(amax / 6.0, 1e-38)))), 1.0)
    else:
        # FP16 scale (NVFP4 / block-FP16 style)
        scale = np.where(amax > 0, (amax / 6.0).astype(np.float16).astype(np.float32), 1.0)
        scale = np.where(scale == 0, 1.0, scale)
    scaled = blk / scale
    idx = np.searchsorted(E2M1_MIDS, scaled)
    dq = E2M1_VALS[idx] * scale
    out = dq.reshape(-1)
    return out[: w.size].reshape(w.shape)


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.ravel().astype(np.float64)
    b64 = b.ravel().astype(np.float64)
    na = np.linalg.norm(a64)
    nb = np.linalg.norm(b64)
    if na == 0 or nb == 0:
        return 1.0
    return float(np.dot(a64, b64) / (na * nb))


def main():
    default_path = os.path.join(os.environ.get("PLASM_MODEL_DIR", "models"), "qwen4-dflash2/model.safetensors")
    path = sys.argv[1] if len(sys.argv) > 1 else default_path
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len

        tensors = [(k, v) for k, v in hdr.items() if k != "__metadata__"]
        tensors.sort(key=lambda x: x[0])

        print(f"Loaded {len(tensors)} tensors from {path}\n")
        print(
            f"{'Tensor':<45} {'Shape':<16} {'Q4_0(g32)':>10} {'MXFP4(g32)':>11} {'FP4(g32)':>10} {'FP4(g16)':>10} {'Q8_0(g32)':>10}"
        )
        print("-" * 116)

        buckets = {}
        total_elems = 0
        # Also test matmul output cosine (y = x @ W.T with random N(0,1) x, M=16)
        np.random.default_rng(42)

        for name, meta in tensors:
            shape = meta["shape"]
            dtype = meta["dtype"]
            if len(shape) < 2 or min(shape) < 16:
                continue
            off0, off1 = meta["data_offsets"]
            f.seek(data_start + off0)
            raw = f.read(off1 - off0)
            if dtype == "BF16":
                w = bf16_to_f32(raw, shape)
            elif dtype == "F16":
                w = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
            elif dtype == "F32":
                w = np.frombuffer(raw, dtype=np.float32).reshape(shape)
            else:
                continue

            # For very large tensors (like codebooks), still evaluate!
            c_q4 = cos_sim(w, quant_dequant_q4_0(w, 32))
            c_mx = cos_sim(w, quant_dequant_fp4_e2m1(w, 32, ue8m0=True))
            c_f32 = cos_sim(w, quant_dequant_fp4_e2m1(w, 32, ue8m0=False))
            c_f16 = cos_sim(w, quant_dequant_fp4_e2m1(w, 16, ue8m0=False))
            c_q8 = cos_sim(w, quant_dequant_q8_0(w, 32))

            # Categorize
            if "fc" in name:
                cat = "fc"
            elif "conv" in name:
                cat = "conv"
            elif "self_attn" in name or "q_proj" in name or "k_proj" in name or "v_proj" in name or "o_proj" in name:
                cat = "attn_proj"
            elif "mlp" in name or "gate_proj" in name or "up_proj" in name or "down_proj" in name:
                cat = "mlp_proj"
            else:
                cat = "other"

            buckets.setdefault(cat, []).append((w.size, c_q4, c_mx, c_f32, c_f16, c_q8))
            total_elems += w.size

            if cat in ("fc", "conv", "other") or "layers.0." in name:
                print(f"{name:<45} {shape!s:<16} {c_q4:10.6f} {c_mx:11.6f} {c_f32:10.6f} {c_f16:10.6f} {c_q8:10.6f}")

        print("\n=== Category Summary (element-weighted mean cosine) ===")
        print(
            f"{'Category':<15} {'Params (M)':>10} {'Q4_0(g32)':>10} {'MXFP4(g32)':>11} {'FP4(g32)':>10} {'FP4(g16)':>10} {'Q8_0(g32)':>10}"
        )
        print("-" * 80)
        for cat, items in sorted(buckets.items()):
            n = sum(x[0] for x in items)
            means = [sum(x[0] * x[i] for x in items) / n for i in range(1, 6)]
            print(
                f"{cat:<15} {n / 1e6:10.2f} {means[0]:10.6f} {means[1]:11.6f} {means[2]:10.6f} {means[3]:10.6f} {means[4]:10.6f}"
            )


if __name__ == "__main__":
    main()
