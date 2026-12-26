#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
pack_exl3_int8.py - Offline Packer for Qwen4-35B-A3B-EXL3-INT8-4bpw -> qwen4_exl3_int8.bin

Packs the 3 safetensors trunk shards (18.23 GiB) into a single flat 64B-aligned binary
with the exact same 16 KiB fixed header and 384-byte Exl3Layer table as qwen4_exl3_v3.bin:
  - Hyper-Connections: L0..L19 F16 -> Q8_0; L20..L39 + final mixer Int8W32 -> lossless Q8_0
  - 40 MoE routers + Layer 1 PLE key/val repacked F16 -> BF16
  - All RMSNorms converted to F32 (+1.0 applied on Qwen4 zero-centered norms; ssm_norm unchanged)
  - GDN 32-V-head tensors permuted from HF (16x2) -> GGUF (2x16) (K=4, tile_bytes=128)
  - QSA: q_proj K=4, k_proj/v_proj/o_proj K=6
  - 40x256 MoE routed experts + 40x3 shared experts: all K=4 (stride_trellis=524288)
  - EXL3-INT8 K=6 lm_head (WMMA B-fragment tile map, mul24=0x00DCD12D) dequantized in parallel:
      * 135.1 MB Lloyd-Max 2-bit chunk-transposed W_2bit (head_screen)
      * 286.1 MB Q4_0 output.weight (used by k_head_verify_rows_q4_0_b8 AND DFlash2 drafters!)
      * lm_head.trellis omitted from VRAM (saves 381 MB!)
  - embed_tokens (Int8W32 -> 1,017 MB BF16) appended after vram_bytes for host-RAM mmap
"""

import ctypes
import json
import math
import mmap
import os
import struct
import subprocess
import sys
import tempfile
import time

HEADER_SIZE = 16384
LAYER_TABLE_OFF = 0x0400
LAYER_STRUCT_SIZE = 384
N_LAYERS = 40
N_EXPERTS = 256
N_VOCAB = 248320
N_EMBD = 2048

# GGUF[dst_h] = HF[GDN_PERM[dst_h]]
GDN_PERM = [(h & 15) * 2 + (h >> 4) for h in range(32)]

C_HELPER_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    union { uint32_t u; float f; } v;
    if (exp == 0) {
        if (mant == 0) { v.u = sign; return v.f; }
        float f = ldexpf((float)mant, -24);
        return sign ? -f : f;
    }
    if (exp == 31) { v.u = sign | 0x7F800000u | (mant << 13); return v.f; }
    v.u = sign | ((exp + 112u) << 23) | (mant << 13);
    return v.f;
}

static inline uint16_t f32_to_f16(float f) {
    union { float f; uint32_t u; } v = { f };
    uint32_t sign = (v.u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((v.u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = v.u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t r = mant + 0x1000u;
    if (r & 0x800000u) { r = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7C00u); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (r >> 13));
}

static inline uint16_t f32_to_bf16(float f) {
    union { float f; uint32_t u; } v = { f };
    uint32_t u = v.u;
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

// Quantize F16 -> GGML Q8_0 (34 bytes per 32 elems)
void f16_to_q8_0(const uint16_t* src, uint8_t* dst, int64_t n_elems) {
    int64_t n_blocks = n_elems / 32;
    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < n_blocks; ++b) {
        const uint16_t* s = src + b * 32;
        float vals[32];
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float x = f16_to_f32(s[i]);
            vals[i] = x;
            float a = fabsf(x);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        uint16_t dh = f32_to_f16(d);
        float dq = f16_to_f32(dh);
        float id = (dq > 0.0f) ? (1.0f / dq) : 0.0f;
        uint8_t* out = dst + b * 34;
        memcpy(out, &dh, 2);
        int8_t* qs = (int8_t*)(out + 2);
        for (int i = 0; i < 32; ++i) {
            int q = (int)lrintf(vals[i] * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            qs[i] = (int8_t)q;
        }
    }
}

// Lossless interleave Int8W32 (I8 + F16 scales, group 32) -> GGML Q8_0 (34 bytes per 32 elems)
void int8_w32_to_q8_0(const int8_t* qs, const uint16_t* scales, uint8_t* dst, int64_t n_elems) {
    int64_t n_blocks = n_elems / 32;
    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < n_blocks; ++b) {
        uint8_t* out = dst + b * 34;
        memcpy(out, scales + b, 2);
        memcpy(out + 2, qs + b * 32, 32);
    }
}

// Dequantize Int8W32 (I8 + F16 scales, group 32) -> BF16
void int8_w32_to_bf16(const int8_t* qs, const uint16_t* scales, uint16_t* dst, int64_t n_elems) {
    int64_t n_blocks = n_elems / 32;
    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < n_blocks; ++b) {
        float sc = f16_to_f32(scales[b]);
        const int8_t* q = qs + b * 32;
        uint16_t* d = dst + b * 32;
        for (int i = 0; i < 32; ++i) {
            d[i] = f32_to_bf16((float)q[i] * sc);
        }
    }
}

void f16_to_bf16(const uint16_t* src, uint16_t* dst, int64_t n_elems) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n_elems; ++i) {
        dst[i] = f32_to_bf16(f16_to_f32(src[i]));
    }
}

static inline void fwht128_inplace(float* x) {
    for (int len = 1; len < 128; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < 128; i += step) {
            for (int j = 0; j < len; ++j) {
                float a = x[i + j];
                float b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const float sc = 0.08838834764831845f; // 1/sqrt(128)
    for (int i = 0; i < 128; ++i) x[i] *= sc;
}

static void pack_w2bit_row(const float* w, uint8_t* c_base, int r_in) {
    uint8_t codes[128];
    for (int g = 0; g < 16; ++g) {
        const float* wg = w + g * 128;
        float ss = 0.0f;
        for (int i = 0; i < 128; ++i) ss += wg[i] * wg[i];
        float s = 0.9957f * sqrtf(ss * (1.0f / 128.0f));
        for (int it = 0; it < 4 && s > 0.0f; ++it) {
            float inv = 1.0f / s, num = 0.0f, den = 0.0f;
            for (int i = 0; i < 128; ++i) {
                float c = rintf(wg[i] * inv + 1.5f);
                if (c < 0.0f) c = 0.0f;
                if (c > 3.0f) c = 3.0f;
                float l = c - 1.5f;
                num += wg[i] * l;
                den += l * l;
            }
            if (!(num > 0.0f) || !(den > 0.0f)) break;
            s = num / den;
        }
        uint16_t sh = f32_to_f16(s);
        uint8_t* g_base = c_base + (size_t)g * 4352;
        ((uint16_t*)g_base)[r_in] = sh;
        float sq = f16_to_f32(sh);
        float inv = (sq > 0.0f) ? (1.0f / sq) : 0.0f;
        for (int i = 0; i < 128; ++i) {
            int c = (int)lrintf(wg[i] * inv + 1.5f);
            if (c < 0) c = 0;
            if (c > 3) c = 3;
            codes[i] = (uint8_t)c;
        }
        uint32_t* clo = (uint32_t*)(g_base + 256  + r_in * 16);
        uint32_t* chi = (uint32_t*)(g_base + 2304 + r_in * 16);
        for (int blk = 0; blk < 4; ++blk) {
            uint32_t w0 = 0, w1 = 0;
            const uint8_t* c0 = codes + blk * 32;
            const uint8_t* c1 = codes + blk * 32 + 16;
            for (int q = 0; q < 4; ++q) {
                for (int b = 0; b < 4; ++b) {
                    w0 |= ((uint32_t)c0[q * 4 + b]) << (b * 8 + q * 2);
                    w1 |= ((uint32_t)c1[q * 4 + b]) << (b * 8 + q * 2);
                }
            }
            if (blk < 2) { clo[blk * 2 + 0] = w0; clo[blk * 2 + 1] = w1; }
            else         { chi[(blk - 2) * 2 + 0] = w0; chi[(blk - 2) * 2 + 1] = w1; }
        }
    }
}

static void pack_q4_0_row(const float* w, uint8_t* dst) {
    for (int b = 0; b < 64; ++b) {
        const float* wb = w + b * 32;
        float amax = 0.0f, vmax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = fabsf(wb[i]);
            if (a > amax) { amax = a; vmax = wb[i]; }
        }
        float d = vmax / -8.0f;
        uint16_t dh = f32_to_f16(d);
        float dq = f16_to_f32(dh);
        float id = (dq != 0.0f) ? (1.0f / dq) : 0.0f;
        uint8_t* blk = dst + b * 18;
        memcpy(blk, &dh, 2);
        for (int i = 0; i < 16; ++i) {
            int q0 = (int)(wb[i] * id + 8.5f);
            int q1 = (int)(wb[i + 16] * id + 8.5f);
            if (q0 < 0) q0 = 0; if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; if (q1 > 15) q1 = 15;
            blk[2 + i] = (uint8_t)((q1 << 4) | q0);
        }
    }
}

// Dequantize EXL3-INT8 K=6 lm_head [K=2048, N=248320] -> W_2bit (135.1 MB) + Q4_0 (286.1 MB)
void build_lm_head_shadows_int8_k6(
    const uint16_t* trellis, // [128, 15520, 96] u16 (K=6, 48 u32 words per 16x16 tile)
    const uint16_t* suh_h,   // [2048] f16
    const uint16_t* svh_h,   // [248320] f16
    uint8_t* out_w2bit,      // [1940 * 69632]
    uint8_t* out_q4_0,       // [248320 * 1152]
    float* out_stats         // [3]: mean, std, max_abs of chunk 0
) {
    float suh[2048];
    for (int k = 0; k < 2048; ++k) suh[k] = f16_to_f32(suh_h[k]);

    // Precompute EXL3-INT8 (mul24 = 0x00DCD12D) LUT for all 65536 16-bit states
    const float kGridStep = 4.0f * 887.0f / 131072.0f;
    float int8_lut[65536];
    for (uint32_t s = 0; s < 65536; ++s) {
        uint32_t x = s * 0x00DCD12Du;
        int32_t b = (int32_t)((x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24));
        int32_t q = (b - 509) >> 2;
        int8_lut[s] = (float)q * kGridStep;
    }

    // WMMA B-fragment tile map (shelf/exl3_int8.cpp):
    //   lane = t / 8, j = t % 8 -> row k = 8 * (lane / 16) + j, col n = lane % 16
    int rk_tbl[256], cn_tbl[256];
    uint32_t wi_tbl[256], wi1_tbl[256], sh_tbl[256];
    const uint32_t nbits = 256u * 6u; // 1536
    const uint32_t nwords = 48u;
    for (uint32_t t = 0; t < 256; ++t) {
        uint32_t lane = t >> 3;
        uint32_t j    = t & 7u;
        rk_tbl[t] = (int)(8u * (lane >> 4) + j);
        cn_tbl[t] = (int)(lane & 15u);
        uint32_t p0 = ((t + 1u) * 6u - 16u + nbits) % nbits;
        wi_tbl[t]  = p0 >> 5;
        wi1_tbl[t] = (wi_tbl[t] + 1u) % nwords;
        sh_tbl[t]  = 48u - (p0 & 31u);
    }

    const int n_chunks = 248320 / 128; // 1940
    const int n_tiles_n = 15520;

    #pragma omp parallel
    {
        float* W = (float*)malloc((size_t)128 * 2048 * sizeof(float));
        float buf[128];

        #pragma omp for schedule(dynamic, 4)
        for (int nb = 0; nb < n_chunks; ++nb) {
            // 1. Decode 128 x 8 tiles into W[c][k]
            for (int kt = 0; kt < 128; ++kt) {
                for (int dt = 0; dt < 8; ++dt) {
                    int nt = nb * 8 + dt;
                    const uint32_t* tw = (const uint32_t*)(trellis + ((size_t)kt * n_tiles_n + nt) * 96);
                    for (uint32_t t = 0; t < 256; ++t) {
                        uint64_t merged = ((uint64_t)tw[wi_tbl[t]] << 32) | (uint64_t)tw[wi1_tbl[t]];
                        uint32_t st = (uint32_t)((merged >> sh_tbl[t]) & 0xFFFFu);
                        int k = kt * 16 + rk_tbl[t];
                        int c = dt * 16 + cn_tbl[t];
                        W[(size_t)c * 2048 + k] = int8_lut[st];
                    }
                }
            }

            // 2. Apply H_128 along K (16 blocks of 128) + suh[k]
            for (int c = 0; c < 128; ++c) {
                float* row = W + (size_t)c * 2048;
                for (int g = 0; g < 16; ++g) {
                    fwht128_inplace(row + g * 128);
                }
                for (int k = 0; k < 2048; ++k) row[k] *= suh[k];
            }

            // 3. Apply H_128 along N (1 block of 128) + svh[nb*128 + c]
            float svh_blk[128];
            for (int c = 0; c < 128; ++c) svh_blk[c] = f16_to_f32(svh_h[nb * 128 + c]);
            for (int k = 0; k < 2048; ++k) {
                for (int c = 0; c < 128; ++c) buf[c] = W[(size_t)c * 2048 + k];
                fwht128_inplace(buf);
                for (int c = 0; c < 128; ++c) W[(size_t)c * 2048 + k] = buf[c] * svh_blk[c];
            }

            if (nb == 0 && out_stats != NULL) {
                double sum = 0.0, sum2 = 0.0;
                float maxa = 0.0f;
                size_t total = (size_t)128 * 2048;
                for (size_t i = 0; i < total; ++i) {
                    float v = W[i];
                    sum += v;
                    sum2 += (double)v * v;
                    float a = fabsf(v);
                    if (a > maxa) maxa = a;
                }
                out_stats[0] = (float)(sum / total);
                out_stats[1] = (float)sqrt(sum2 / total);
                out_stats[2] = maxa;
            }

            // 4. Pack 128 rows into W_2bit chunk nb and Q4_0 rows nb*128..nb*128+127
            uint8_t* c_base = out_w2bit + (size_t)nb * 69632;
            for (int c = 0; c < 128; ++c) {
                const float* row = W + (size_t)c * 2048;
                pack_w2bit_row(row, c_base, c);
                pack_q4_0_row(row, out_q4_0 + (size_t)(nb * 128 + c) * 1152);
            }
        }
        free(W);
    }
}
"""


def compile_helper():
    td = tempfile.mkdtemp(prefix="pack_exl3_int8_")
    c_path = os.path.join(td, "helper.c")
    so_path = os.path.join(td, "helper.so")
    with open(c_path, "w") as f:
        f.write(C_HELPER_SRC)
    subprocess.check_call(["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", c_path, "-o", so_path, "-lm"])
    lib = ctypes.CDLL(so_path)
    lib.f16_to_q8_0.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib.int8_w32_to_q8_0.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib.int8_w32_to_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib.f16_to_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib.build_lm_head_shadows_int8_k6.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    return lib


class ShardReader:
    def __init__(self, model_dir):
        self.shards = {}
        self.index = {}
        for i in (1, 2, 3):
            p = os.path.join(model_dir, f"model-0000{i}-of-00003.safetensors")
            f = open(p, "rb")  # noqa: SIM115 - kept open with its mmap for the reader's lifetime
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            data_off = 8 + hlen
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self.shards[i] = (f, mm, data_off)
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                self.index[k] = (i, v["dtype"], v["shape"], v["data_offsets"])

    def has(self, name):
        return name in self.index

    def get_view(self, name):
        si, dtype, shape, (s, e) = self.index[name]
        _, mm, data_off = self.shards[si]
        return memoryview(mm)[data_off + s : data_off + e], dtype, shape

    def get_bytes(self, name):
        mv, _, _ = self.get_view(name)
        return bytes(mv)

    def get_f32_list(self, name):
        mv, dtype, _ = self.get_view(name)
        n = len(mv) // 2
        vals = struct.unpack(f"<{n}H", mv)
        if dtype == "BF16":
            return [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in vals]
        elif dtype == "F16":
            return [struct.unpack("<e", struct.pack("<H", u))[0] for u in vals]
        else:
            raise ValueError(f"Unsupported dtype {dtype} for {name}")


class BinWriter:
    def __init__(self, out_path):
        self.f = open(out_path, "wb")  # noqa: SIM115 - the writer owns the file across its methods
        self.f.write(b"\x00" * HEADER_SIZE)
        self.pos = HEADER_SIZE

    def align64(self):
        rem = self.pos & 63
        if rem:
            pad = 64 - rem
            self.f.write(b"\x00" * pad)
            self.pos += pad

    def write_blob(self, data):
        self.align64()
        off = self.pos
        self.f.write(data)
        self.pos += len(data)
        return off

    def write_chunks(self, chunks):
        self.align64()
        off = self.pos
        for c in chunks:
            self.f.write(c)
            self.pos += len(c)
        return off

    def write_header(self, hdr_bytes):
        assert len(hdr_bytes) == HEADER_SIZE
        self.f.seek(0)
        self.f.write(hdr_bytes)
        self.f.flush()
        self.f.close()


def pack_q8_0(lib, raw_f16_bytes):
    n_elems = len(raw_f16_bytes) // 2
    assert n_elems % 32 == 0
    src_buf = (ctypes.c_ubyte * len(raw_f16_bytes)).from_buffer_copy(raw_f16_bytes)
    out_sz = (n_elems // 32) * 34
    dst_buf = (ctypes.c_ubyte * out_sz)()
    lib.f16_to_q8_0(ctypes.byref(src_buf), ctypes.byref(dst_buf), n_elems)
    return bytes(dst_buf)


def pack_int8_w32_to_q8_0(lib, sr, base_name):
    if sr.has(f"{base_name}.weight"):
        return pack_q8_0(lib, sr.get_bytes(f"{base_name}.weight"))
    qs_b = sr.get_bytes(f"{base_name}.int8_w32")
    sc_b = sr.get_bytes(f"{base_name}.int8_w32_scales")
    n_elems = len(qs_b)
    assert n_elems % 32 == 0 and len(sc_b) == (n_elems // 32) * 2
    out_sz = (n_elems // 32) * 34
    dst_buf = (ctypes.c_ubyte * out_sz)()
    lib.int8_w32_to_q8_0(ctypes.c_char_p(qs_b), ctypes.c_char_p(sc_b), ctypes.byref(dst_buf), n_elems)
    return bytes(dst_buf)


def pack_bf16(lib, raw_f16_bytes):
    n_elems = len(raw_f16_bytes) // 2
    src_buf = (ctypes.c_ubyte * len(raw_f16_bytes)).from_buffer_copy(raw_f16_bytes)
    dst_buf = (ctypes.c_ubyte * len(raw_f16_bytes))()
    lib.f16_to_bf16(ctypes.byref(src_buf), ctypes.byref(dst_buf), n_elems)
    return bytes(dst_buf)


def permute_trellis_n_vheads(mv, n_ktiles, n_ntiles, tile_bytes, v_tile_offset):
    """Permute 32 blocks of 8 N-tiles starting at v_tile_offset along dim 1."""
    row_bytes = n_ntiles * tile_bytes
    blk_bytes = 8 * tile_bytes
    out = bytearray(len(mv))
    for kt in range(n_ktiles):
        rbase = kt * row_bytes
        if v_tile_offset > 0:
            prefix = v_tile_offset * tile_bytes
            out[rbase : rbase + prefix] = mv[rbase : rbase + prefix]
        vbase = rbase + v_tile_offset * tile_bytes
        for dst_h in range(32):
            src_h = GDN_PERM[dst_h]
            d0 = vbase + dst_h * blk_bytes
            s0 = vbase + src_h * blk_bytes
            out[d0 : d0 + blk_bytes] = mv[s0 : s0 + blk_bytes]
    return bytes(out)


def permute_trellis_k_vheads(mv, n_ntiles, tile_bytes):
    """Permute 32 blocks of 8 K-tiles along dim 0 (for out_proj [256, 128, 64])."""
    blk_bytes = 8 * n_ntiles * tile_bytes
    out = bytearray(len(mv))
    for dst_h in range(32):
        src_h = GDN_PERM[dst_h]
        d0 = dst_h * blk_bytes
        s0 = src_h * blk_bytes
        out[d0 : d0 + blk_bytes] = mv[s0 : s0 + blk_bytes]
    return bytes(out)


def permute_f16_vheads(mv, offset_elems=0):
    """Permute 32 blocks of 128 F16 elements starting at offset_elems."""
    out = bytearray(mv)
    blk_bytes = 128 * 2
    base = offset_elems * 2
    for dst_h in range(32):
        src_h = GDN_PERM[dst_h]
        d0 = base + dst_h * blk_bytes
        s0 = base + src_h * blk_bytes
        out[d0 : d0 + blk_bytes] = mv[s0 : s0 + blk_bytes]
    return bytes(out)


def main():
    t0 = time.time()
    model_dir = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/github/llmasm/models/qwen4-exl3-int8-4bpw")
    out_path = os.path.join(model_dir, "qwen4_exl3_int8.bin")
    print(f"[pack_exl3_int8] Source: {model_dir}")
    print(f"[pack_exl3_int8] Output: {out_path}")

    lib = compile_helper()
    sr = ShardReader(model_dir)
    bw = BinWriter(out_path)

    # Verify mul1 == 0x00DCD12D
    mul1_raw = sr.get_bytes("lm_head.mul1")
    mul1_val = struct.unpack("<I", mul1_raw)[0]
    assert mul1_val == 0x00DCD12D, f"Expected mul1=0x00DCD12D, got 0x{mul1_val:08X}"
    print(f"[pack_exl3_int8] Verified mul1 = 0x{mul1_val:08X}")

    # --- 1. Global non-layer VRAM tensors ---
    out_hc_norm = [v + 1.0 for v in sr.get_f32_list("model.language_model.hyper_connection_mixer.hc_norm.weight")]
    off_out_hc_norm = bw.write_blob(struct.pack(f"<{len(out_hc_norm)}f", *out_hc_norm))

    off_out_hc_down = bw.write_blob(
        pack_int8_w32_to_q8_0(lib, sr, "model.language_model.hyper_connection_mixer.input_mix_weight_down")
    )
    off_out_hc_up = bw.write_blob(
        pack_int8_w32_to_q8_0(lib, sr, "model.language_model.hyper_connection_mixer.input_mix_weight_up")
    )

    # Layer 1 PLE
    off_ple_key = bw.write_blob(pack_bf16(lib, sr.get_bytes("model.language_model.layers.1.ple.key_proj.weight")))
    off_ple_val = bw.write_blob(pack_bf16(lib, sr.get_bytes("model.language_model.layers.1.ple.value_proj.weight")))
    ple_nk = [v + 1.0 for v in sr.get_f32_list("model.language_model.layers.1.ple.norm_key.weight")]
    ple_nq = [v + 1.0 for v in sr.get_f32_list("model.language_model.layers.1.ple.norm_query.weight")]
    ple_nc = [v + 1.0 for v in sr.get_f32_list("model.language_model.layers.1.ple.norm_conv.weight")]
    off_ple_nk = bw.write_blob(struct.pack(f"<{len(ple_nk)}f", *ple_nk))
    off_ple_nq = bw.write_blob(struct.pack(f"<{len(ple_nq)}f", *ple_nq))
    off_ple_nc = bw.write_blob(struct.pack(f"<{len(ple_nc)}f", *ple_nc))
    off_ple_conv = bw.write_blob(sr.get_bytes("model.language_model.layers.1.ple.conv1d.weight"))

    # LM Head: dequantize EXL3-INT8 K=6 -> 2-bit head_screen (135.1 MB) + Q4_0 output.weight (286.1 MB)
    # Note: lm_head.trellis is NOT needed in VRAM (k_head_verify_rows_q4_0_b8 verifies top-256 rows directly on Q4_0)!
    t_lm = time.time()
    lm_trellis_mv, _, lm_shape = sr.get_view("lm_head.trellis")
    assert lm_shape == [128, 15520, 96], f"Unexpected lm_head.trellis shape {lm_shape}"
    lm_suh_mv, _, _ = sr.get_view("lm_head.suh")
    lm_svh_mv, _, _ = sr.get_view("lm_head.svh")
    off_lm_trellis = 0
    off_lm_suh = bw.write_blob(lm_suh_mv)
    off_lm_svh = bw.write_blob(lm_svh_mv)

    print(
        "[pack_exl3_int8] Building 2-bit head_screen (135.1 MB) + Q4_0 output.weight (286.1 MB) from EXL3-INT8 K=6 lm_head..."
    )
    w2bit_sz = (N_VOCAB // 128) * 69632
    q4_0_sz = N_VOCAB * 1152
    out_w2bit = (ctypes.c_ubyte * w2bit_sz)()
    out_q4_0 = (ctypes.c_ubyte * q4_0_sz)()
    stats = (ctypes.c_float * 3)()
    tr_bytes = bytes(lm_trellis_mv)
    su_bytes = bytes(lm_suh_mv)
    sv_bytes = bytes(lm_svh_mv)
    lib.build_lm_head_shadows_int8_k6(
        ctypes.c_char_p(tr_bytes),
        ctypes.c_char_p(su_bytes),
        ctypes.c_char_p(sv_bytes),
        ctypes.byref(out_w2bit),
        ctypes.byref(out_q4_0),
        ctypes.byref(stats),
    )
    del tr_bytes, su_bytes, sv_bytes
    print(f"[pack_exl3_int8] LM head chunk-0 stats: mean={stats[0]:.6f}, rms={stats[1]:.6f}, max_abs={stats[2]:.6f}")
    off_lm_w2bit = bw.write_blob(memoryview(out_w2bit))
    off_lm_q4_0 = bw.write_blob(memoryview(out_q4_0))
    del out_w2bit, out_q4_0
    print(f"[pack_exl3_int8] LM head shadows built in {time.time() - t_lm:.2f}s")

    # --- 2. 40 Trunk Layers ---
    layer_records = bytearray()
    gdn_idx = 0
    qsa_idx = 0

    for il in range(N_LAYERS):
        t_l = time.time()
        pfx = f"model.language_model.layers.{il}"
        is_full = 1 if (il % 4 == 3) else 0
        if is_full:
            state_idx = qsa_idx
            qsa_idx += 1
        else:
            state_idx = gdn_idx
            gdn_idx += 1

        # Hyper-Connections (Q8_0: F16->Q8_0 for L0..L19, Int8W32->lossless Q8_0 for L20..L39)
        hc_an = [v + 1.0 for v in sr.get_f32_list(f"{pfx}.attn_hyper_connection.hc_norm.weight")]
        off_hc_an = bw.write_blob(struct.pack(f"<{len(hc_an)}f", *hc_an))
        hc_ad_q8 = pack_int8_w32_to_q8_0(lib, sr, f"{pfx}.attn_hyper_connection.input_mix_weight_down")
        hc_ai_q8 = pack_q8_0(lib, sr.get_bytes(f"{pfx}.attn_hyper_connection.block_inject_weight.weight"))
        off_hc_adi = bw.write_blob(hc_ad_q8 + hc_ai_q8)
        off_hc_au = bw.write_blob(pack_int8_w32_to_q8_0(lib, sr, f"{pfx}.attn_hyper_connection.input_mix_weight_up"))

        hc_fn = [v + 1.0 for v in sr.get_f32_list(f"{pfx}.mlp_hyper_connection.hc_norm.weight")]
        off_hc_fn = bw.write_blob(struct.pack(f"<{len(hc_fn)}f", *hc_fn))
        hc_fd_q8 = pack_int8_w32_to_q8_0(lib, sr, f"{pfx}.mlp_hyper_connection.input_mix_weight_down")
        hc_fi_q8 = pack_q8_0(lib, sr.get_bytes(f"{pfx}.mlp_hyper_connection.block_inject_weight.weight"))
        off_hc_fdi = bw.write_blob(hc_fd_q8 + hc_fi_q8)
        off_hc_fu = bw.write_blob(pack_int8_w32_to_q8_0(lib, sr, f"{pfx}.mlp_hyper_connection.input_mix_weight_up"))

        # Token Mixer
        if not is_full:
            # GDN: all K=4 (tile_bytes = 128)! Permute 32 V-heads HF -> GGUF.
            qkv_tr_mv, _, qkv_sh = sr.get_view(f"{pfx}.linear_attn.in_proj_qkv.trellis")
            assert qkv_sh == [128, 512, 64], f"L{il} qkv shape {qkv_sh}"
            qkv_sv_mv, _, _ = sr.get_view(f"{pfx}.linear_attn.in_proj_qkv.svh")
            off_mq_tr = bw.write_blob(permute_trellis_n_vheads(qkv_tr_mv, 128, 512, 128, 256))
            off_mq_su = bw.write_blob(sr.get_bytes(f"{pfx}.linear_attn.in_proj_qkv.suh"))
            off_mq_sv = bw.write_blob(permute_f16_vheads(qkv_sv_mv, offset_elems=4096))

            z_tr_mv, _, z_sh = sr.get_view(f"{pfx}.linear_attn.in_proj_z.trellis")
            assert z_sh == [128, 256, 64], f"L{il} z shape {z_sh}"
            z_sv_mv, _, _ = sr.get_view(f"{pfx}.linear_attn.in_proj_z.svh")
            off_mk_tr = bw.write_blob(permute_trellis_n_vheads(z_tr_mv, 128, 256, 128, 0))
            off_mk_su = bw.write_blob(sr.get_bytes(f"{pfx}.linear_attn.in_proj_z.suh"))
            off_mk_sv = bw.write_blob(permute_f16_vheads(z_sv_mv, offset_elems=0))

            off_mv_tr = off_mv_su = off_mv_sv = 0

            o_tr_mv, _, o_sh = sr.get_view(f"{pfx}.linear_attn.out_proj.trellis")
            assert o_sh == [256, 128, 64], f"L{il} out_proj shape {o_sh}"
            o_su_mv, _, _ = sr.get_view(f"{pfx}.linear_attn.out_proj.suh")
            off_mo_tr = bw.write_blob(permute_trellis_k_vheads(o_tr_mv, 128, 128))
            off_mo_su = bw.write_blob(permute_f16_vheads(o_su_mv, offset_elems=0))
            off_mo_sv = bw.write_blob(sr.get_bytes(f"{pfx}.linear_attn.out_proj.svh"))

            # ssm_beta_alpha: [b_perm (32x2048); a_perm (32x2048)] -> Q8_0
            b_mv, _, _ = sr.get_view(f"{pfx}.linear_attn.in_proj_b.weight")
            a_mv, _, _ = sr.get_view(f"{pfx}.linear_attn.in_proj_a.weight")
            row_b = 2048 * 2
            ba_raw = bytearray(64 * row_b)
            for dst_h in range(32):
                src_h = GDN_PERM[dst_h]
                ba_raw[dst_h * row_b : (dst_h + 1) * row_b] = b_mv[src_h * row_b : (src_h + 1) * row_b]
                ba_raw[(32 + dst_h) * row_b : (33 + dst_h) * row_b] = a_mv[src_h * row_b : (src_h + 1) * row_b]
            off_aux0 = bw.write_blob(pack_q8_0(lib, bytes(ba_raw)))

            # ssm_conv1d: [8192, 4] F32, V-part (channels 4096..8191) permuted by GDN_PERM
            conv_f32 = sr.get_f32_list(f"{pfx}.linear_attn.conv1d.weight")
            conv_out = list(conv_f32)
            for dst_h in range(32):
                src_h = GDN_PERM[dst_h]
                d0 = (4096 + dst_h * 128) * 4
                s0 = (4096 + src_h * 128) * 4
                conv_out[d0 : d0 + 128 * 4] = conv_f32[s0 : s0 + 128 * 4]
            off_aux1 = bw.write_blob(struct.pack(f"<{len(conv_out)}f", *conv_out))

            dt_raw = sr.get_f32_list(f"{pfx}.linear_attn.dt_bias")
            dt_perm = [dt_raw[GDN_PERM[h]] for h in range(32)]
            off_aux2 = bw.write_blob(struct.pack("<32f", *dt_perm))

            alog_raw = sr.get_f32_list(f"{pfx}.linear_attn.A_log")
            ssm_a = [-math.exp(alog_raw[GDN_PERM[h]]) for h in range(32)]
            off_aux3 = bw.write_blob(struct.pack("<32f", *ssm_a))

            # ssm_norm: NO +1.0!
            ssm_norm = sr.get_f32_list(f"{pfx}.linear_attn.norm.weight")
            off_aux4 = bw.write_blob(struct.pack(f"<{len(ssm_norm)}f", *ssm_norm))
        else:
            # QSA (Full Attention): q_proj K=4, k_proj/v_proj/o_proj K=6
            q_mv, _, q_sh = sr.get_view(f"{pfx}.self_attn.q_proj.trellis")
            k_mv, _, k_sh = sr.get_view(f"{pfx}.self_attn.k_proj.trellis")
            v_mv, _, v_sh = sr.get_view(f"{pfx}.self_attn.v_proj.trellis")
            o_mv, _, o_sh = sr.get_view(f"{pfx}.self_attn.o_proj.trellis")
            assert q_sh == [128, 512, 64] and k_sh == [128, 32, 96] and v_sh == [128, 32, 96] and o_sh == [256, 128, 96]

            off_mq_tr = bw.write_blob(q_mv)
            off_mq_su = bw.write_blob(sr.get_view(f"{pfx}.self_attn.q_proj.suh")[0])
            off_mq_sv = bw.write_blob(sr.get_view(f"{pfx}.self_attn.q_proj.svh")[0])

            off_mk_tr = bw.write_blob(k_mv)
            off_mk_su = bw.write_blob(sr.get_view(f"{pfx}.self_attn.k_proj.suh")[0])
            off_mk_sv = bw.write_blob(sr.get_view(f"{pfx}.self_attn.k_proj.svh")[0])

            off_mv_tr = bw.write_blob(v_mv)
            off_mv_su = bw.write_blob(sr.get_view(f"{pfx}.self_attn.v_proj.suh")[0])
            off_mv_sv = bw.write_blob(sr.get_view(f"{pfx}.self_attn.v_proj.svh")[0])

            off_mo_tr = bw.write_blob(o_mv)
            off_mo_su = bw.write_blob(sr.get_view(f"{pfx}.self_attn.o_proj.suh")[0])
            off_mo_sv = bw.write_blob(sr.get_view(f"{pfx}.self_attn.o_proj.svh")[0])

            qn = [v + 1.0 for v in sr.get_f32_list(f"{pfx}.self_attn.q_norm.weight")]
            kn = [v + 1.0 for v in sr.get_f32_list(f"{pfx}.self_attn.k_norm.weight")]
            off_aux0 = bw.write_blob(struct.pack(f"<{len(qn)}f", *qn))
            off_aux1 = bw.write_blob(struct.pack(f"<{len(kn)}f", *kn))
            off_aux2 = off_aux3 = off_aux4 = 0

        # MoE Router (BF16) & Shared Expert Gate (F32)
        off_rtr = bw.write_blob(pack_bf16(lib, sr.get_bytes(f"{pfx}.mlp.gate.weight")))
        sh_g_inp = sr.get_f32_list(f"{pfx}.mlp.shared_expert_gate.weight")
        off_shinp = bw.write_blob(struct.pack(f"<{len(sh_g_inp)}f", *sh_g_inp))

        # Shared Expert (EXL3-INT8 K=4)
        off_shg_tr = bw.write_blob(sr.get_view(f"{pfx}.mlp.shared_expert.gate_proj.trellis")[0])
        off_shg_su = bw.write_blob(sr.get_view(f"{pfx}.mlp.shared_expert.gate_proj.suh")[0])
        off_shg_sv = bw.write_blob(sr.get_view(f"{pfx}.mlp.shared_expert.gate_proj.svh")[0])

        off_shu_tr = bw.write_blob(sr.get_view(f"{pfx}.mlp.shared_expert.up_proj.trellis")[0])
        off_shu_su = bw.write_blob(sr.get_view(f"{pfx}.mlp.shared_expert.up_proj.suh")[0])
        off_shu_sv = bw.write_blob(sr.get_view(f"{pfx}.mlp.shared_expert.up_proj.svh")[0])

        off_shd_tr = bw.write_blob(sr.get_view(f"{pfx}.mlp.shared_expert.down_proj.trellis")[0])
        off_shd_su = bw.write_blob(sr.get_view(f"{pfx}.mlp.shared_expert.down_proj.suh")[0])
        off_shd_sv = bw.write_blob(sr.get_view(f"{pfx}.mlp.shared_expert.down_proj.svh")[0])

        # Routed Experts (256 contiguous experts, all K=4)
        e0_mv, _, e0_shape = sr.get_view(f"{pfx}.mlp.experts.0.gate_proj.trellis")
        moe_bits = e0_shape[2] // 16
        stride_trellis = len(e0_mv)
        assert moe_bits == 4 and stride_trellis == 524288, f"L{il}: moe_bits={moe_bits}, stride={stride_trellis}"

        off_eg_tr = bw.write_chunks(
            sr.get_view(f"{pfx}.mlp.experts.{e}.gate_proj.trellis")[0] for e in range(N_EXPERTS)
        )
        off_eg_su = bw.write_chunks(sr.get_view(f"{pfx}.mlp.experts.{e}.gate_proj.suh")[0] for e in range(N_EXPERTS))
        off_eg_sv = bw.write_chunks(sr.get_view(f"{pfx}.mlp.experts.{e}.gate_proj.svh")[0] for e in range(N_EXPERTS))

        off_eu_tr = bw.write_chunks(sr.get_view(f"{pfx}.mlp.experts.{e}.up_proj.trellis")[0] for e in range(N_EXPERTS))
        off_eu_su = bw.write_chunks(sr.get_view(f"{pfx}.mlp.experts.{e}.up_proj.suh")[0] for e in range(N_EXPERTS))
        off_eu_sv = bw.write_chunks(sr.get_view(f"{pfx}.mlp.experts.{e}.up_proj.svh")[0] for e in range(N_EXPERTS))

        off_ed_tr = bw.write_chunks(
            sr.get_view(f"{pfx}.mlp.experts.{e}.down_proj.trellis")[0] for e in range(N_EXPERTS)
        )
        off_ed_su = bw.write_chunks(sr.get_view(f"{pfx}.mlp.experts.{e}.down_proj.suh")[0] for e in range(N_EXPERTS))
        off_ed_sv = bw.write_chunks(sr.get_view(f"{pfx}.mlp.experts.{e}.down_proj.svh")[0] for e in range(N_EXPERTS))

        rec = struct.pack(
            "<43Q4I24s",
            off_hc_an,
            off_hc_adi,
            off_hc_au,
            off_hc_fn,
            off_hc_fdi,
            off_hc_fu,
            off_mq_tr,
            off_mq_su,
            off_mq_sv,
            off_mk_tr,
            off_mk_su,
            off_mk_sv,
            off_mv_tr,
            off_mv_su,
            off_mv_sv,
            off_mo_tr,
            off_mo_su,
            off_mo_sv,
            off_aux0,
            off_aux1,
            off_aux2,
            off_aux3,
            off_aux4,
            off_rtr,
            off_shinp,
            off_shg_tr,
            off_shg_su,
            off_shg_sv,
            off_shu_tr,
            off_shu_su,
            off_shu_sv,
            off_shd_tr,
            off_shd_su,
            off_shd_sv,
            off_eg_tr,
            off_eg_su,
            off_eg_sv,
            off_eu_tr,
            off_eu_su,
            off_eu_sv,
            off_ed_tr,
            off_ed_su,
            off_ed_sv,
            is_full,
            state_idx,
            moe_bits,
            stride_trellis,
            b"\x00" * 24,
        )
        assert len(rec) == LAYER_STRUCT_SIZE
        layer_records.extend(rec)
        if il in (0, 3, 19, 20, 39):
            print(
                f"  Layer {il:2d} ({'QSA' if is_full else 'GDN'}, K={moe_bits}): pos={bw.pos / 1e9:.3f} GB ({time.time() - t_l:.2f}s)"
            )

    bw.align64()
    vram_bytes = bw.pos

    # --- 3. Dequantize host-only embed_tokens (Int8W32 -> BF16 [248320, 2048]) ---
    t_emb = time.time()
    emb_q = sr.get_bytes("model.language_model.embed_tokens.int8_w32")
    emb_s = sr.get_bytes("model.language_model.embed_tokens.int8_w32_scales")
    n_emb = N_VOCAB * N_EMBD
    assert len(emb_q) == n_emb and len(emb_s) == (n_emb // 32) * 2
    emb_bf16 = (ctypes.c_ubyte * (n_emb * 2))()
    lib.int8_w32_to_bf16(ctypes.c_char_p(emb_q), ctypes.c_char_p(emb_s), ctypes.byref(emb_bf16), n_emb)
    del emb_q, emb_s
    off_embed_tokens = bw.write_blob(memoryview(emb_bf16))
    del emb_bf16
    print(f"[pack_exl3_int8] embed_tokens Int8W32 -> BF16 built in {time.time() - t_emb:.2f}s")
    file_bytes = bw.pos

    # --- 4. Assemble 16 KiB header ---
    hdr = bytearray(HEADER_SIZE)
    struct.pack_into(
        "<2I17Q",
        hdr,
        0,
        0x334C5845,  # "EXL3"
        1,  # version
        vram_bytes,
        file_bytes,
        off_embed_tokens,
        off_out_hc_norm,
        off_out_hc_down,
        off_out_hc_up,
        off_ple_key,
        off_ple_val,
        off_ple_nk,
        off_ple_nq,
        off_ple_nc,
        off_ple_conv,
        off_lm_trellis,
        off_lm_suh,
        off_lm_svh,
        off_lm_w2bit,
        off_lm_q4_0,
    )
    hdr[LAYER_TABLE_OFF : LAYER_TABLE_OFF + len(layer_records)] = layer_records
    bw.write_header(bytes(hdr))

    print(f"\n[pack_exl3_int8] DONE in {time.time() - t0:.2f}s!")
    print(f"  VRAM payload : {vram_bytes:,} bytes ({vram_bytes / (1024**3):.3f} GiB)")
    print(f"  Host embed   : {file_bytes - vram_bytes:,} bytes ({(file_bytes - vram_bytes) / (1024**3):.3f} GiB)")
    print(f"  Total file   : {file_bytes:,} bytes ({file_bytes / (1024**3):.3f} GiB)")
    print(f"  Global offsets: lm_w2bit=0x{off_lm_w2bit:X}, lm_q4_0=0x{off_lm_q4_0:X}, embed=0x{off_embed_tokens:X}")


if __name__ == "__main__":
    main()
