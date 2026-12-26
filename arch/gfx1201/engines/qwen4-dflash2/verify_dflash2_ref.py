#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
Reference DFlash2 forward pass (BF16 vs packed Q4_0 / Q8_0) for RadixArk/Qwen4-35B-A3B-Dflash2.
Verifies:
  1. Exact absorb pass (fc + hidden_norm + 5x K/V + k_norm + NeoX RoPE -> KV ring).
  2. Exact 5-layer causal sliding-window block draft pass (DFlashGroupedConv + GQA + SwiGLU).
  3. Quantization fidelity: BF16 vs Q8_0 vs Q4_0 cosine similarity, max abs diff, and hidden_projection fidelity.
  4. Saves deterministic test inputs & golden reference outputs (.bin) for validating our pure-NASM gfx1201 KFD prototype.
"""

import argparse
import json
import math
import os
import struct
import time

import numpy as np


def load_safetensors_hdr(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
    hdr.pop("__metadata__", None)
    return hdr, base


def read_bf16_f32(f, base, info):
    off0, off1 = info["data_offsets"]
    f.seek(base + off0)
    raw = np.frombuffer(f.read(off1 - off0), dtype=np.uint16)
    return (raw.astype(np.uint32) << 16).view(np.float32).reshape(info["shape"])


def dequant_q4_0(raw: bytes, M: int, K: int) -> np.ndarray:
    nb = K // 32
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(M, nb, 18)
    d = arr[..., :2].copy().view(np.float16).astype(np.float32)[..., 0]  # [M, nb]
    qs = arr[..., 2:]  # [M, nb, 16]
    lo = (qs & 0x0F).astype(np.int32) - 8
    hi = (qs >> 4).astype(np.int32) - 8
    q = np.concatenate([lo, hi], axis=-1).astype(np.float32)  # [M, nb, 32]
    return (q * d[..., None]).reshape(M, K)


def dequant_q8_0(raw: bytes, M: int, K: int) -> np.ndarray:
    nb = K // 32
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(M, nb, 34)
    d = arr[..., :2].copy().view(np.float16).astype(np.float32)[..., 0]
    q = arr[..., 2:].view(np.int8).astype(np.float32)
    return (q * d[..., None]).reshape(M, K)


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x * (1.0 / np.sqrt(ms + eps)) * w


def neox_rope(x: np.ndarray, positions: np.ndarray, theta: float = 10000000.0) -> np.ndarray:
    """x: [B, H, D], positions: [B], NeoX half-split RoPE over all D=128 dims."""
    _B, _H, D = x.shape
    half = D // 2
    freqs = 1.0 / (theta ** (np.arange(0, D, 2, dtype=np.float64) / D))  # [half]
    ang = positions[:, None].astype(np.float64) * freqs[None, :]  # [B, half]
    cos = np.cos(ang).astype(np.float32)[:, None, :]
    sin = np.sin(ang).astype(np.float32)[:, None, :]
    x0 = x[..., :half]
    x1 = x[..., half:]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return np.concatenate([y0, y1], axis=-1)


def dyn_conv(x: np.ndarray, dyn: np.ndarray, base: np.ndarray, side: int) -> np.ndarray:
    """
    x: [B, 2048]
    dyn: [B, 512] -> reshaped [B, 2 (side), 2 (tap), 128 (groups)]
    base: [2 (side), 2 (tap), 2048]
    """
    B, D = x.shape
    groups = 128
    gsize = 16
    dyn4 = dyn.reshape(B, 2, 2, groups)[:, side]  # [B, 2, 128]
    base_s = base[side].reshape(2, groups, gsize)  # [2, 128, 16]
    xb = x.reshape(B, groups, gsize)
    c0 = base_s[0][None] + dyn4[:, 0, :, None]  # [B, 128, 16]
    out = c0 * xb
    c1 = base_s[1][None] + dyn4[:, 1, :, None]
    shifted = np.zeros_like(xb)
    shifted[1:] = xb[:-1]
    out = out + c1 * shifted
    return out.reshape(B, D)


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def load_weights_from_safetensors(path: str):
    hdr, base = load_safetensors_hdr(path)
    w = {}
    with open(path, "rb") as f:
        w["fc"] = read_bf16_f32(f, base, hdr["fc.weight"])
        w["hidden_norm"] = read_bf16_f32(f, base, hdr["hidden_norm.weight"])
        w["final_norm"] = read_bf16_f32(f, base, hdr["norm.weight"])
        w["sel_hproj"] = read_bf16_f32(f, base, hdr["candidate_selector.hidden_projection.weight"])
        layers = []
        for i in range(5):
            p = f"layers.{i}"
            layers.append(
                {
                    "input_norm": read_bf16_f32(f, base, hdr[f"{p}.input_layernorm.weight"]),
                    "attn_conv_base": read_bf16_f32(f, base, hdr[f"{p}.attention_conv.base_kernel"]),
                    "attn_conv_proj": read_bf16_f32(f, base, hdr[f"{p}.attention_conv.kernel_projection.weight"]),
                    "q_proj": read_bf16_f32(f, base, hdr[f"{p}.self_attn.q_proj.weight"]),
                    "k_proj": read_bf16_f32(f, base, hdr[f"{p}.self_attn.k_proj.weight"]),
                    "v_proj": read_bf16_f32(f, base, hdr[f"{p}.self_attn.v_proj.weight"]),
                    "q_norm": read_bf16_f32(f, base, hdr[f"{p}.self_attn.q_norm.weight"]),
                    "k_norm": read_bf16_f32(f, base, hdr[f"{p}.self_attn.k_norm.weight"]),
                    "o_proj": read_bf16_f32(f, base, hdr[f"{p}.self_attn.o_proj.weight"]),
                    "post_norm": read_bf16_f32(f, base, hdr[f"{p}.post_attention_layernorm.weight"]),
                    "mlp_conv_base": read_bf16_f32(f, base, hdr[f"{p}.mlp_conv.base_kernel"]),
                    "mlp_conv_proj": read_bf16_f32(f, base, hdr[f"{p}.mlp_conv.kernel_projection.weight"]),
                    "gate_proj": read_bf16_f32(f, base, hdr[f"{p}.mlp.gate_proj.weight"]),
                    "up_proj": read_bf16_f32(f, base, hdr[f"{p}.mlp.up_proj.weight"]),
                    "down_proj": read_bf16_f32(f, base, hdr[f"{p}.mlp.down_proj.weight"]),
                }
            )
        w["layers"] = layers
    return w


def load_weights_from_packed(path: str):
    with open(path, "rb") as f:
        data = f.read()
    hdr = struct.unpack_from("<8s14I4Q5QQ", data, 0)
    magic, ver, qtype = hdr[0], hdr[1], hdr[2]
    assert magic == b"DFLASH2\x00" and ver == 1
    dq = dequant_q4_0 if qtype == 2 else dequant_q8_0
    bpb = 18 if qtype == 2 else 34

    def rd_lin(off, M, K):
        sz = M * (K // 32) * bpb
        return dq(data[off : off + sz], M, K)

    def rd_f32(off, shape):
        n = int(np.prod(shape))
        return np.frombuffer(data[off : off + n * 4], dtype=np.float32).reshape(shape).copy()

    off_fc, off_hnorm, off_fnorm, off_hp = hdr[15], hdr[16], hdr[17], hdr[18]
    lt_offs = hdr[19:24]
    w = {
        "fc": rd_lin(off_fc, 2048, 10240),
        "hidden_norm": rd_f32(off_hnorm, (2048,)),
        "final_norm": rd_f32(off_fnorm, (2048,)),
        "sel_hproj": rd_lin(off_hp, 256, 2048),
        "layers": [],
    }
    for loff in lt_offs:
        lt = struct.unpack_from("<16Q", data, loff)
        w["layers"].append(
            {
                "input_norm": rd_f32(lt[0], (2048,)),
                "attn_conv_base": rd_f32(lt[1], (2, 2, 2048)),
                "attn_conv_proj": rd_lin(lt[2], 512, 2048),
                "q_proj": rd_lin(lt[3], 2048, 2048),
                "k_proj": rd_lin(lt[4], 256, 2048),
                "v_proj": rd_lin(lt[5], 256, 2048),
                "q_norm": rd_f32(lt[6], (128,)),
                "k_norm": rd_f32(lt[7], (128,)),
                "o_proj": rd_lin(lt[8], 2048, 2048),
                "post_norm": rd_f32(lt[9], (2048,)),
                "mlp_conv_base": rd_f32(lt[10], (2, 2, 2048)),
                "mlp_conv_proj": rd_lin(lt[11], 512, 2048),
                "gate_proj": rd_lin(lt[12], 6144, 2048),
                "up_proj": rd_lin(lt[13], 6144, 2048),
                "down_proj": rd_lin(lt[14], 2048, 6144),
            }
        )
    return w


def run_dflash2(w, taps_ctx: np.ndarray, emb_block: np.ndarray, pos0_ctx: int = 0):
    """
    taps_ctx:  [L_ctx, 10240] float32 (concatenated 5 target layers)
    emb_block: [8, 2048] float32 (embeddings of [anchor, MASK*7])
    Returns: (x_final [7, 2048], hp [7, 256], K_ring [5, L_ctx, 2, 128], V_ring [5, L_ctx, 2, 128])
    """
    L_ctx = taps_ctx.shape[0]
    B = emb_block.shape[0]
    assert B == 8

    # 1. Absorb
    th = taps_ctx @ w["fc"].T
    thn = rmsnorm(th, w["hidden_norm"], 1e-6)
    ctx_pos = np.arange(pos0_ctx, pos0_ctx + L_ctx, dtype=np.int32)
    K_ring = np.zeros((5, L_ctx, 2, 128), dtype=np.float32)
    V_ring = np.zeros((5, L_ctx, 2, 128), dtype=np.float32)
    for i, lyr in enumerate(w["layers"]):
        k = (thn @ lyr["k_proj"].T).reshape(L_ctx, 2, 128)
        v = (thn @ lyr["v_proj"].T).reshape(L_ctx, 2, 128)
        k = rmsnorm(k, lyr["k_norm"], 1e-6)
        k = neox_rope(k, ctx_pos)
        K_ring[i] = k
        V_ring[i] = v

    # 2. Draft block forward (causal!)
    blk_pos = np.arange(pos0_ctx + L_ctx, pos0_ctx + L_ctx + B, dtype=np.int32)
    h = emb_block.copy()
    scale = 1.0 / math.sqrt(128.0)

    for i, lyr in enumerate(w["layers"]):
        x = rmsnorm(h, lyr["input_norm"], 1e-6)
        dyn_a = x @ lyr["attn_conv_proj"].T
        xin = dyn_conv(x, dyn_a, lyr["attn_conv_base"], side=0)

        q = (xin @ lyr["q_proj"].T).reshape(B, 16, 128)
        kb = (xin @ lyr["k_proj"].T).reshape(B, 2, 128)
        vb = (xin @ lyr["v_proj"].T).reshape(B, 2, 128)
        q = neox_rope(rmsnorm(q, lyr["q_norm"], 1e-6), blk_pos)
        kb = neox_rope(rmsnorm(kb, lyr["k_norm"], 1e-6), blk_pos)

        # Concatenate ring KV + block KV: [L_ctx + B, 2, 128]
        K_all = np.concatenate([K_ring[i], kb], axis=0)
        V_all = np.concatenate([V_ring[i], vb], axis=0)

        # Causal GQA attention (16 Q heads, 2 KV heads, ratio 8)
        att = np.zeros((B, 16, 128), dtype=np.float32)
        for q_idx in range(B):
            n_vis = L_ctx + q_idx + 1  # causal within block!
            for head in range(16):
                kvh = head // 8
                scores = (K_all[:n_vis, kvh, :] @ q[q_idx, head, :]) * scale
                scores = scores - np.max(scores)
                p = np.exp(scores)
                p /= np.sum(p)
                att[q_idx, head, :] = p @ V_all[:n_vis, kvh, :]
        att = att.reshape(B, 2048)

        attn_out = att @ lyr["o_proj"].T
        h2 = h + dyn_conv(attn_out, dyn_a, lyr["attn_conv_base"], side=1)

        x = rmsnorm(h2, lyr["post_norm"], 1e-6)
        dyn_m = x @ lyr["mlp_conv_proj"].T
        xin = dyn_conv(x, dyn_m, lyr["mlp_conv_base"], side=0)
        act = silu(xin @ lyr["gate_proj"].T) * (xin @ lyr["up_proj"].T)
        down = act @ lyr["down_proj"].T
        h = h2 + dyn_conv(down, dyn_m, lyr["mlp_conv_base"], side=1)

    x_final = rmsnorm(h[1:], w["final_norm"], 1e-6)  # [7, 2048]
    hp = x_final @ w["sel_hproj"].T  # [7, 256]
    return x_final, hp, K_ring, V_ring


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def main():
    model_dir = os.environ.get("PLASM_MODEL_DIR", "models")
    ap = argparse.ArgumentParser()
    ap.add_argument("--safetensors", default=os.path.join(model_dir, "qwen4-dflash2/model.safetensors"))
    ap.add_argument("--q4", default=os.path.join(model_dir, "qwen4-dflash2/dflash2_q4_0.bin"))
    ap.add_argument("--q8", default=os.path.join(model_dir, "qwen4-dflash2/dflash2_q8_0.bin"))
    ap.add_argument("--dump-dir", default=None)
    ap.add_argument("--ctx-len", type=int, default=16)
    args = ap.parse_args()

    rng = np.random.default_rng(42)
    taps_ctx = (rng.standard_normal((args.ctx_len, 10240)) * 0.5).astype(np.float32)
    emb_block = (rng.standard_normal((8, 2048)) * 0.1).astype(np.float32)

    print(f"Running BF16 reference (L_ctx={args.ctx_len}, B=8)...")
    t0 = time.time()
    w_bf16 = load_weights_from_safetensors(args.safetensors)
    xf_bf16, hp_bf16, _, _ = run_dflash2(w_bf16, taps_ctx, emb_block)
    print(f"  BF16 done in {time.time() - t0:.2f}s | x_final norm={np.linalg.norm(xf_bf16):.4f}")

    if args.q8 and os.path.exists(args.q8):
        w_q8 = load_weights_from_packed(args.q8)
        xf_q8, hp_q8, _, _ = run_dflash2(w_q8, taps_ctx, emb_block)
        print(
            f"  Q8_0 vs BF16: x_final cos={cosine_sim(xf_bf16, xf_q8):.6f}, max_diff={np.max(np.abs(xf_bf16 - xf_q8)):.5f} | hp cos={cosine_sim(hp_bf16, hp_q8):.6f}"
        )

    if args.q4 and os.path.exists(args.q4):
        w_q4 = load_weights_from_packed(args.q4)
        xf_q4, hp_q4, _kr_q4, _vr_q4 = run_dflash2(w_q4, taps_ctx, emb_block)
        print(
            f"  Q4_0 vs BF16: x_final cos={cosine_sim(xf_bf16, xf_q4):.6f}, max_diff={np.max(np.abs(xf_bf16 - xf_q4)):.5f} | hp cos={cosine_sim(hp_bf16, hp_q4):.6f}"
        )
        if args.dump_dir:
            os.makedirs(args.dump_dir, exist_ok=True)
            taps_ctx.tofile(os.path.join(args.dump_dir, "taps_ctx.f32"))
            emb_block.tofile(os.path.join(args.dump_dir, "emb_block.f32"))
            xf_q4.tofile(os.path.join(args.dump_dir, "ref_xf_q4.f32"))
            hp_q4.tofile(os.path.join(args.dump_dir, "ref_hp_q4.f32"))
            xf_bf16.tofile(os.path.join(args.dump_dir, "ref_xf_bf16.f32"))
            print(f"  Dumped golden test tensors to {args.dump_dir}")


if __name__ == "__main__":
    main()
