#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
Pack RadixArk/Qwen4-35B-A3B-Dflash2 (model.safetensors) into a compact binary
format for the zero-libc gfx1201 KFD engine (Q4_0 or Q8_0 linear weights + F32 norms/bases).

Also exports candidate_selector.{predecessor,successor}_codebook to a separate
host-side BF16 binary so the 254 MB codebooks stay in host RAM (CPU bigram walk).

Binary format (dflash2_<quant>.bin):
  Header (256 bytes, 64-byte aligned):
    +0x00: magic[8]         = b"DFLASH2\0"
    +0x08: u32 version      = 1
    +0x0C: u32 quant_type   = 2 (Q4_0) or 8 (Q8_0)
    +0x10: u32 n_layers     = 5
    +0x14: u32 hidden_size  = 2048
    +0x18: u32 inter_size   = 6144
    +0x1C: u32 n_heads      = 16
    +0x20: u32 n_kv_heads   = 2
    +0x24: u32 head_dim     = 128
    +0x28: u32 block_size   = 8
    +0x2C: u32 window_size  = 2048
    +0x30: u32 conv_groups  = 128
    +0x34: u32 sel_rank     = 256
    +0x38: u32 sel_topk     = 16
    +0x3C: u32 mask_tok_id  = 248077
    +0x40: u64 off_fc
    +0x48: u64 off_hidden_norm
    +0x50: u64 off_final_norm
    +0x58: u64 off_sel_hproj
    +0x60: u64 off_layers[5]   (each points to a 128-byte LayerTable)
    +0x88: u64 total_bytes
    +0x90..0xFF: zero padding

  Each LayerTable (128 bytes = 16 x u64 offsets from file start):
    +0x00: off_input_norm       (F32 [2048])
    +0x08: off_attn_conv_base   (F32 [2, 2, 2048])
    +0x10: off_attn_conv_proj   (Q4_0/Q8_0 [512, 2048])
    +0x18: off_q_proj           (Q4_0/Q8_0 [2048, 2048])
    +0x20: off_k_proj           (Q4_0/Q8_0 [256, 2048])
    +0x28: off_v_proj           (Q4_0/Q8_0 [256, 2048])
    +0x30: off_q_norm           (F32 [128])
    +0x38: off_k_norm           (F32 [128])
    +0x40: off_o_proj           (Q4_0/Q8_0 [2048, 2048])
    +0x48: off_post_norm        (F32 [2048])
    +0x50: off_mlp_conv_base    (F32 [2, 2, 2048])
    +0x58: off_mlp_conv_proj    (Q4_0/Q8_0 [512, 2048])
    +0x60: off_gate_proj        (Q4_0/Q8_0 [6144, 2048])
    +0x68: off_up_proj          (Q4_0/Q8_0 [6144, 2048])
    +0x70: off_down_proj        (Q4_0/Q8_0 [2048, 6144])
    +0x78: reserved (0)
"""

import argparse
import json
import os
import struct
import time

import numpy as np


def load_safetensors_bf16_as_f32(path):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        data_base = 8 + hdr_len
    hdr.pop("__metadata__", None)
    return hdr, data_base


def read_tensor_f32(f, data_base, info):
    assert info["dtype"] == "BF16", f"Expected BF16, got {info['dtype']}"
    off0, off1 = info["data_offsets"]
    f.seek(data_base + off0)
    raw = np.frombuffer(f.read(off1 - off0), dtype=np.uint16)
    u32 = raw.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(info["shape"])


def read_tensor_raw(f, data_base, info):
    off0, off1 = info["data_offsets"]
    f.seek(data_base + off0)
    return f.read(off1 - off0)


def quantize_q4_0(w_f32: np.ndarray) -> bytes:
    """GGML Q4_0: 32 elems -> 2B fp16 d + 16B nibbles (low=0..15, high=16..31), q = round(x/d) + 8 in [0..15]."""
    assert w_f32.ndim == 2
    M, K = w_f32.shape
    assert K % 32 == 0
    nb = K // 32
    x = w_f32.reshape(M, nb, 32)
    # Match GGML quantize_row_q4_0_ref: amax with sign of largest-magnitude element
    idx = np.argmax(np.abs(x), axis=-1, keepdims=True)
    max_val = np.take_along_axis(x, idx, axis=-1)[..., 0]  # [M, nb]
    d = max_val / -8.0
    inv_d = np.where(d != 0.0, 1.0 / d, 0.0)[..., None]
    q = np.clip(np.trunc(x * inv_d + 8.5), 0, 15).astype(np.uint8)
    lo = q[..., :16]
    hi = q[..., 16:]
    packed = (lo | (hi << 4)).astype(np.uint8)  # [M, nb, 16]
    d_f16 = d.astype(np.float16).view(np.uint8).reshape(M, nb, 2)
    out = np.concatenate([d_f16, packed], axis=-1)  # [M, nb, 18]
    return out.tobytes()


def quantize_q8_0(w_f32: np.ndarray) -> bytes:
    """GGML Q8_0: 32 elems -> 2B fp16 d + 32B int8."""
    assert w_f32.ndim == 2
    M, K = w_f32.shape
    assert K % 32 == 0
    nb = K // 32
    x = w_f32.reshape(M, nb, 32)
    amax = np.max(np.abs(x), axis=-1)
    d = amax / 127.0
    inv_d = np.where(d != 0.0, 1.0 / d, 0.0)[..., None]
    q = np.clip(np.rint(x * inv_d), -127, 127).astype(np.int8).view(np.uint8)
    d_f16 = d.astype(np.float16).view(np.uint8).reshape(M, nb, 2)
    out = np.concatenate([d_f16, q], axis=-1)  # [M, nb, 34]
    return out.tobytes()


def align64(n: int) -> int:
    return (n + 63) & ~63


def pack_model(safetensors_path: str, out_path: str, quant: str, codebooks_path: str | None):
    t0 = time.time()
    hdr, data_base = load_safetensors_bf16_as_f32(safetensors_path)
    qfn = quantize_q4_0 if quant == "q4_0" else quantize_q8_0
    qtype = 2 if quant == "q4_0" else 8

    # Layout: 256B header + 5 * 128B layer tables = 896B -> aligned to 1024B
    buf = bytearray(1024)
    layer_table_offs = [256 + i * 128 for i in range(5)]

    def append_blob(raw: bytes) -> int:
        pad = align64(len(buf)) - len(buf)
        if pad:
            buf.extend(b"\x00" * pad)
        off = len(buf)
        buf.extend(raw)
        return off

    with open(safetensors_path, "rb") as f:

        def pack_lin(name: str) -> int:
            w = read_tensor_f32(f, data_base, hdr[name])
            return append_blob(qfn(w))

        def pack_f32(name: str) -> int:
            w = read_tensor_f32(f, data_base, hdr[name])
            return append_blob(w.astype(np.float32).tobytes())

        off_fc = pack_lin("fc.weight")
        off_hidden_norm = pack_f32("hidden_norm.weight")
        off_final_norm = pack_f32("norm.weight")
        off_sel_hproj = pack_lin("candidate_selector.hidden_projection.weight")

        for i in range(5):
            p = f"layers.{i}"
            lt = [
                pack_f32(f"{p}.input_layernorm.weight"),
                pack_f32(f"{p}.attention_conv.base_kernel"),
                pack_lin(f"{p}.attention_conv.kernel_projection.weight"),
                pack_lin(f"{p}.self_attn.q_proj.weight"),
                pack_lin(f"{p}.self_attn.k_proj.weight"),
                pack_lin(f"{p}.self_attn.v_proj.weight"),
                pack_f32(f"{p}.self_attn.q_norm.weight"),
                pack_f32(f"{p}.self_attn.k_norm.weight"),
                pack_lin(f"{p}.self_attn.o_proj.weight"),
                pack_f32(f"{p}.post_attention_layernorm.weight"),
                pack_f32(f"{p}.mlp_conv.base_kernel"),
                pack_lin(f"{p}.mlp_conv.kernel_projection.weight"),
                pack_lin(f"{p}.mlp.gate_proj.weight"),
                pack_lin(f"{p}.mlp.up_proj.weight"),
                pack_lin(f"{p}.mlp.down_proj.weight"),
                0,
            ]
            struct.pack_into("<16Q", buf, layer_table_offs[i], *lt)

        if codebooks_path:
            pred = read_tensor_raw(f, data_base, hdr["candidate_selector.predecessor_codebook"])
            succ = read_tensor_raw(f, data_base, hdr["candidate_selector.successor_codebook"])
            with open(codebooks_path, "wb") as cf:
                cf.write(pred)
                cf.write(succ)
            print(f"Wrote host codebooks: {codebooks_path} ({(len(pred) + len(succ)) / 1e6:.2f} MB)")

    pad = align64(len(buf)) - len(buf)
    if pad:
        buf.extend(b"\x00" * pad)
    total_bytes = len(buf)

    # Write 256-byte header
    struct.pack_into(
        "<8s14I4Q5QQ",
        buf,
        0,
        b"DFLASH2\x00",
        1,  # version
        qtype,  # 2=Q4_0, 8=Q8_0
        5,  # n_layers
        2048,  # hidden_size
        6144,  # inter_size
        16,  # n_heads
        2,  # n_kv_heads
        128,  # head_dim
        8,  # block_size
        2048,  # window_size
        128,  # conv_groups
        256,  # sel_rank
        16,  # sel_topk
        248077,  # mask_tok_id
        off_fc,
        off_hidden_norm,
        off_final_norm,
        off_sel_hproj,
        *layer_table_offs,
        total_bytes,
    )

    with open(out_path, "wb") as out_f:
        out_f.write(buf)
    dt = time.time() - t0
    print(f"Packed {quant.upper()} -> {out_path} ({total_bytes / 1e6:.2f} MB) in {dt:.2f}s")


if __name__ == "__main__":
    model_dir = os.environ.get("PLASM_MODEL_DIR", "models")
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(model_dir, "qwen4-dflash2/model.safetensors"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--quant", choices=["q4_0", "q8_0"], default="q4_0")
    ap.add_argument("--codebooks", default=None)
    args = ap.parse_args()
    pack_model(args.input, args.out, args.quant, args.codebooks)
