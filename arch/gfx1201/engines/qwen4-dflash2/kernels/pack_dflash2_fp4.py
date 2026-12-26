#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
Pack RadixArk/Qwen4-35B-A3B-Dflash2 (model.safetensors) into FP4(g16) K64-tiled
binary format (`dflash2_fp4_g16.bin`) for the pure-NASM gfx1201 WMMA kernel
(`k_df_wmma_fp4_b8.asm`).

Zero external Python dependencies: uses numpy if available, or auto-compiles an
embedded C++17 OpenMP helper via g++ + ctypes on machines without numpy.

Binary format (dflash2_fp4_g16.bin):
  Identical 256-byte header + 5 x 128-byte LayerTables as dflash2_q4_0/q8_0.bin,
  with quant_type = 4 (FP4 E2M1, group=16, FP16 scale, K64-tiled).

  Each linear matrix [N, K] (N % 16 == 0, K % 64 == 0) is stored as
  (N/16) x (K/64) contiguous 640-byte tiles (0.625 bytes/param):
    For tile (n_blk, k_blk) covering rows [n_blk*16 .. +15], cols [k_blk*64 .. +63]:
      +0x000..+0x1FF (512B): W_fp4[32, 4] uint32  (indexed by [lane, ks])
          lane = (k_half << 4) | col,  col in 0..15,  k_half in 0..1
          ks   = 0..3 (four K=16 groups inside the K=64 tile)
          Each uint32 holds 8 E2M1 nibbles (nibble i in bits [4i+3:4i])
          for k = k_blk*64 + ks*16 + k_half*8 + i.
          -> 1 coalesced GLOBAL_LOAD_B128 per lane (512B = 4 cachelines)!
      +0x200..+0x27F (128B): S_w[16, 4] float16   (indexed by [col, ks])
          4 FP16 scales for col = lane & 15, ks = 0..3.
          -> 1 coalesced GLOBAL_LOAD_B64 per lane (128B = 1 cacheline)!

  E2M1 nibble encoding (bit3=sign, bits2:0=magnitude index):
    0:+0.0, 1:+0.5, 2:+1.0, 3:+1.5, 4:+2.0, 5:+3.0, 6:+4.0, 7:+6.0
    8:-0.0, 9:-0.5, 10:-1.0, 11:-1.5, 12:-2.0, 13:-3.0, 14:-4.0, 15:-6.0
"""

import argparse
import ctypes
import json
import os
import struct
import subprocess
import tempfile
import time

CPP_SRC = r"""
#include <cmath>
#include <cstdint>
#include <cstring>

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_f16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = ((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t m = mant >> shift;
        if ((mant & (round_bit - 1)) > 0 || (m & 1u)) {
            if (mant & round_bit) m++;
        }
        return (uint16_t)(sign | m);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu); // clamp to max finite fp16
    uint32_t m = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        m++;
        if (m == 0x400u) { m = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7BFFu); }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | m);
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static constexpr float E2M1_POS[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
static constexpr float E2M1_MIDS[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};

static inline uint8_t quant_mag(float a) {
    if (a < E2M1_MIDS[3]) {
        if (a < E2M1_MIDS[1]) return (a < E2M1_MIDS[0]) ? 0 : 1;
        return (a < E2M1_MIDS[2]) ? 2 : 3;
    } else {
        if (a < E2M1_MIDS[5]) return (a < E2M1_MIDS[4]) ? 4 : 5;
        return (a < E2M1_MIDS[6]) ? 6 : 7;
    }
}

extern "C" void bf16_to_f32_buf(const uint16_t* src, float* dst, size_t n) {
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
}

extern "C" double quantize_bf16_to_fp4_k64(
    const uint16_t* bf16_w, int N, int K, uint8_t* out_tiles)
{
    const int n_blks = N / 16;
    const int k_blks = K / 64;
    double dot = 0.0, na2 = 0.0, nb2 = 0.0;

    #pragma omp parallel for collapse(2) reduction(+:dot,na2,nb2) schedule(static)
    for (int nb = 0; nb < n_blks; ++nb) {
        for (int kb = 0; kb < k_blks; ++kb) {
            uint8_t* tile = out_tiles + ((size_t)nb * k_blks + kb) * 640;
            uint32_t* w_u32 = (uint32_t*)tile;         // [32, 4]
            uint16_t* s_f16 = (uint16_t*)(tile + 512); // [16, 4]

            for (int col = 0; col < 16; ++col) {
                int row = nb * 16 + col;
                const uint16_t* row_ptr = bf16_w + (size_t)row * K + kb * 64;
                for (int ks = 0; ks < 4; ++ks) {
                    float vals[16];
                    float amax = 0.0f;
                    for (int i = 0; i < 16; ++i) {
                        float v = bf16_to_f32(row_ptr[ks * 16 + i]);
                        vals[i] = v;
                        float av = fabsf(v);
                        if (av > amax) amax = av;
                    }
                    uint16_t sh = f32_to_f16(amax / 6.0f);
                    float sc = f16_to_f32(sh);
                    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    s_f16[col * 4 + ks] = sh;

                    uint32_t p0 = 0, p1 = 0;
                    for (int i = 0; i < 16; ++i) {
                        float v = vals[i];
                        float sv = v * inv_sc;
                        uint8_t sgn = (sv < 0.0f) ? 8u : 0u;
                        uint8_t mag = quant_mag(fabsf(sv));
                        uint32_t nib = (uint32_t)(sgn | mag);
                        if (i < 8) p0 |= (nib << (i * 4));
                        else       p1 |= (nib << ((i - 8) * 4));

                        float dq = (sgn ? -E2M1_POS[mag] : E2M1_POS[mag]) * sc;
                        dot += (double)v * (double)dq;
                        na2 += (double)v * (double)v;
                        nb2 += (double)dq * (double)dq;
                    }
                    // lane = (k_half << 4) | col
                    w_u32[(0 * 16 + col) * 4 + ks] = p0;
                    w_u32[(1 * 16 + col) * 4 + ks] = p1;
                }
            }
        }
    }
    if (na2 <= 0.0 || nb2 <= 0.0) return 1.0;
    return dot / sqrt(na2 * nb2);
}
"""


def build_cpp_helper():
    so_path = os.path.join(tempfile.gettempdir(), "libpack_dflash2_fp4_k64.so")
    cpp_path = os.path.join(tempfile.gettempdir(), "pack_dflash2_fp4_k64.cpp")
    with open(cpp_path, "w") as f:
        f.write(CPP_SRC)
    subprocess.run(
        ["g++", "-O3", "-fopenmp", "-shared", "-fPIC", cpp_path, "-o", so_path],
        check=True,
    )
    lib = ctypes.CDLL(so_path)
    lib.bf16_to_f32_buf.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.quantize_bf16_to_fp4_k64.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.quantize_bf16_to_fp4_k64.restype = ctypes.c_double
    return lib


def load_safetensors_hdr(path: str):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
    hdr.pop("__metadata__", None)
    return hdr, data_base


def align64(n: int) -> int:
    return (n + 63) & ~63


def pack_model(safetensors_path: str, out_path: str):
    t0 = time.time()
    lib = build_cpp_helper()
    hdr, data_base = load_safetensors_hdr(safetensors_path)

    buf = bytearray(1024)
    layer_table_offs = [256 + i * 128 for i in range(5)]

    def append_blob(raw: bytes) -> int:
        pad = align64(len(buf)) - len(buf)
        if pad:
            buf.extend(b"\x00" * pad)
        off = len(buf)
        buf.extend(raw)
        return off

    stats = []  # (name, n_elems, cos, n_bytes)

    with open(safetensors_path, "rb") as f:

        def read_raw(info: dict) -> bytes:
            assert info["dtype"] == "BF16", f"Expected BF16, got {info['dtype']}"
            off0, off1 = info["data_offsets"]
            f.seek(data_base + off0)
            return f.read(off1 - off0)

        def pack_lin(name: str) -> int:
            info = hdr[name]
            N, K = info["shape"]
            assert N % 16 == 0 and K % 64 == 0, f"Shape {(N, K)} not divisible by (16, 64)"
            raw = read_raw(info)
            out_nbytes = (N * K * 5) // 8
            out_arr = (ctypes.c_uint8 * out_nbytes)()
            cos = lib.quantize_bf16_to_fp4_k64(raw, N, K, out_arr)
            stats.append((name, N * K, cos, out_nbytes))
            return append_blob(bytes(out_arr))

        def pack_f32(name: str) -> int:
            info = hdr[name]
            raw = read_raw(info)
            n = len(raw) // 2
            out_arr = (ctypes.c_float * n)()
            lib.bf16_to_f32_buf(raw, out_arr, n)
            return append_blob(bytes(out_arr))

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

    pad = align64(len(buf)) - len(buf)
    if pad:
        buf.extend(b"\x00" * pad)
    total_bytes = len(buf)

    struct.pack_into(
        "<8s14I4Q5QQ",
        buf,
        0,
        b"DFLASH2\x00",
        1,  # version
        4,  # quant_type = 4 (FP4_G16 K64-tiled)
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
    tot_elems = sum(x[1] for x in stats)
    w_cos = sum(x[1] * x[2] for x in stats) / tot_elems
    min_cos_entry = min(stats, key=lambda x: x[2])

    print(f"Packed FP4(g16) K64-tiled -> {out_path}")
    print(f"  File size : {total_bytes:,} bytes ({total_bytes / (1024 * 1024):.2f} MiB) in {dt:.2f}s")
    print(f"  Linear    : {tot_elems / 1e6:.2f} M params across {len(stats)} tensors")
    print(f"  Weighted cosine : {w_cos:.6f}  (min: {min_cos_entry[2]:.6f} on {min_cos_entry[0]})")

    cats = {}
    for name, ne, c, nb in stats:
        if name == "fc.weight":
            cat = "fc"
        elif "conv" in name:
            cat = "conv"
        elif "self_attn" in name:
            cat = "attn_proj"
        elif "mlp." in name:
            cat = "mlp_proj"
        else:
            cat = "sel_hproj"
        cats.setdefault(cat, []).append((ne, c, nb))

    print(f"\n  {'Category':<12} {'Params(M)':>10} {'MiB':>8} {'Cosine':>10}")
    print("  " + "-" * 44)
    for cat, items in sorted(cats.items()):
        ne = sum(x[0] for x in items)
        nb = sum(x[2] for x in items)
        mc = sum(x[0] * x[1] for x in items) / ne
        print(f"  {cat:<12} {ne / 1e6:10.2f} {nb / (1024 * 1024):8.2f} {mc:10.6f}")

    assert w_cos >= 0.9955, f"Element-weighted cosine {w_cos:.6f} < 0.9955!"


if __name__ == "__main__":
    model_dir = os.environ.get("PLASM_MODEL_DIR", "models")
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(model_dir, "qwen4-dflash2/model.safetensors"))
    ap.add_argument("--out", default=os.path.join(model_dir, "qwen4-dflash2/dflash2_fp4_g16.bin"))
    args = ap.parse_args()
    pack_model(args.input, args.out)
