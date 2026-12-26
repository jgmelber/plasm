#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Fixtures, weight packing and the CPU reference for k_dsv41_gemm_mxfp8_*.

Shapes are the DSv4.1 TP4 per-rank dense GEMMs (FP8 e4m3 weights with the
checkpoint's 32x32 E8M0 block scales; activations quantized per 1x32, E8M0).
emulate() re-runs the kernel's lane addressing over the packed bytes (operand
rows from lane % 16, k bytes 32c + 16(lane/16) + j, accumulator lane l ->
token l % 16, columns 8(l/16) + i) and must agree with the plain reference.
"""

import argparse
import os
import struct
import sys

import numpy as np

FP8 = np.array([i / 512 if i < 8 else (1 + (i % 8) / 8) * 2.0 ** (i // 8 - 7) for i in range(127)])


def enc(x):
    a = np.minimum(np.abs(x), FP8[-1])
    hi = np.minimum(np.searchsorted(FP8, a), len(FP8) - 1)
    lo = np.maximum(0, hi - 1)
    dh, dl = FP8[hi] - a, a - FP8[lo]
    idx = np.where((dh < dl) | ((dh == dl) & (hi % 2 == 0)), hi, lo)
    return (idx + np.signbit(x) * 128).astype(np.uint8)


def dec(c):
    c = c.astype(np.int64)
    return np.where(c >= 128, -1.0, 1.0) * FP8[c % 128]


def e8m0_for(peak):
    """Power-of-two scale exponent in the E8M0 range [-127, 127] (0xff = NaN is
    never produced). An all-zero block gets exponent 0 (byte 127, neutral)."""
    frac, e = np.frexp(np.maximum(peak, 2.0**-120) / FP8[-1])
    e = np.clip(e - (frac == 0.5), -127, 127)
    return np.where(peak == 0, 0, e)


def quant_x(x, Kp):
    """[M][K] -> codes [M][Kp], e8m0 [M][Kp/32], dequantized [M][Kp]."""
    M, K = x.shape
    xp = np.zeros((M, Kp))
    xp[:, :K] = x
    v = xp.reshape(M, Kp // 32, 32)
    e = e8m0_for(np.abs(v).max(-1))
    e[:, (K + 31) // 32 :] = 0  # K padding: neutral 127
    c = enc(v / np.ldexp(1.0, e)[..., None])
    return c.reshape(M, Kp), (e + 127).astype(np.uint8), (dec(c) * np.ldexp(1.0, e)[..., None]).reshape(M, Kp)


def quant_w(w, Kp):
    """[N][K] -> codes [N][Kp], e8m0 [N/32][Kp/32] (32x32 blocks), dequantized."""
    N, K = w.shape
    wp = np.zeros((N, Kp))
    wp[:, :K] = w
    v = wp.reshape(N // 32, 32, Kp // 32, 32)
    e = e8m0_for(np.abs(v).max(axis=(1, 3)))
    e[:, (K + 31) // 32 :] = 0  # K padding: neutral 127
    s = np.ldexp(1.0, e)[:, None, :, None]
    c = enc(v / s)
    return c.reshape(N, Kp), (e + 127).astype(np.uint8), (dec(c) * s).reshape(N, Kp)


def pack_w(codes):
    """[N][Kp] -> [N/16][Kp/128][32 lanes][64 B] in the WMMA operand order."""
    N, Kp = codes.shape
    t = codes.reshape(N // 16, 16, Kp // 128, 4, 2, 16)  # tile, row, step, c, half, j
    # lane = half * 16 + row; per lane bytes ordered c, j
    return np.ascontiguousarray(t.transpose(0, 2, 4, 1, 3, 5)).reshape(N // 16, Kp // 128, 32, 64)


def bf16(x):
    a = np.asarray(x, np.float32)
    b = a.view(np.uint32)
    r = (b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return r.view(np.float32)


def emulate(xc, xs, wpk, ws, M, N, Kp):
    """The kernel's addressing, in numpy (one group)."""
    steps = Kp // 128
    y = np.zeros((M, N))
    lanes = np.arange(32)
    for n0 in range(0, N, 32):
        for t in range(2):
            tile = n0 // 16 + t
            for mt in range((M + 15) // 16):
                rows = np.minimum(mt * 16 + lanes % 16, M - 1)
                acc = np.zeros((32, 8))
                for s in range(steps):
                    lanebytes = wpk[tile, s]  # [32][64]
                    B = np.zeros((16, 128))
                    A = np.zeros((16, 128))
                    sw = ws[n0 // 32, 4 * s : 4 * s + 4].astype(int) - 127
                    for L in range(32):
                        for c in range(4):
                            k = 32 * c + 16 * (L // 16) + np.arange(16)
                            B[L % 16, k] = dec(lanebytes[L, 16 * c : 16 * c + 16]) * 2.0 ** sw[c]
                            xr = xc[rows[L], s * 128 + k]
                            A[L % 16, k] = dec(xr) * 2.0 ** (xs[rows[L], 4 * s + c].astype(int) - 127)
                    D = B @ A.T  # [n 16][m 16]
                    for L in range(32):
                        acc[L] += D[(L // 16) * 8 + np.arange(8), L % 16]
                for L in range(32):
                    m = mt * 16 + L % 16
                    if m < M:
                        y[m, n0 + 16 * t + 8 * (L // 16) + np.arange(8)] = acc[L]
    return y


def make_case(seed, M, N, K, G=1, out_bf16=False):
    """x is stored token-major [M][G][Kp] (wo_a producer layout): ldx = G*Kp."""
    rng = np.random.default_rng(seed)
    Kp = (K + 127) // 128 * 128
    X, XS, WP, WS, Y = [], [], [], [], []
    for g in range(G):
        x = rng.standard_normal((M, K)) * (0.25 + rng.random((M, 1)) * 4)
        w = rng.standard_normal((N, K)) * 0.02 * (0.5 + rng.random((N // 32, 1, 1, 1)).repeat(32, 1).reshape(N, 1))
        xc, xs, xd = quant_x(x, Kp)
        wc, ws, wd = quant_w(w, Kp)
        y = xd @ wd.T
        X.append(xc)
        XS.append(xs)
        WP.append(pack_w(wc))
        WS.append(ws)
        Y.append(bf16(y).astype(np.float64) if out_bf16 else y)
    return dict(  # noqa: C408
        M=M,
        N=N,
        K=K,
        Kp=Kp,
        G=G,
        out_bf16=int(out_bf16),
        x=np.stack(X),
        xs=np.stack(XS),
        wp=np.stack(WP),
        ws=np.stack(WS),
        y=np.stack(Y),
    )


def write_case(path, c):
    with open(path, "wb") as f:
        f.write(b"DSV4GEM1")
        f.write(struct.pack("<6I", c["M"], c["N"], c["Kp"], c["G"], c["out_bf16"], 0))
        for k in ("x", "xs"):  # token-major [M][G][...]: row stride ldx = G*Kp  # noqa: FURB122
            f.write(np.ascontiguousarray(c[k].transpose(1, 0, 2), np.uint8).tobytes())
        for k in ("wp", "ws"):
            f.write(np.ascontiguousarray(c[k], np.uint8).tobytes())
        f.write(c["y"].astype("<f4").tobytes())


# name: (seed, M, N, K, G, out_bf16) -- DSv4.1 TP4 per-rank shapes
CASES = {
    "qkv_a_m6": (1, 6, 1792, 5120, 1, False),  # wq_a + wkv, replicated
    "wq_b_m12": (2, 12, 8192, 1280, 1, False),
    "wo_a_g2_m6": (3, 6, 1024, 4096, 2, True),  # 2 groups per rank
    "wo_b_m12": (4, 12, 5120, 2048, 1, False),  # split-K partial (all-reduce after)
    "sh_gu_m6": (5, 6, 1152, 5120, 1, False),  # shared gate + up
    "sh_dn_m12": (6, 12, 5120, 576, 1, False),  # K 576 -> 640 (ragged-K case)
    "sh_dn_m24": (7, 24, 5120, 576, 1, False),
    "qkv_a_m48": (8, 48, 1792, 5120, 1, False),
    "wo_b_m96": (9, 96, 5120, 2048, 1, True),
    "iq_b_m1": (10, 1, 4096, 1280, 1, False),  # index q_b, single row
    # small shapes, also checked by the lane-level emulation
    "tiny_m12": (11, 12, 64, 576, 1, False),
    "tiny_m40_g2": (12, 40, 64, 384, 2, False),
    "tiny_m96": (13, 96, 32, 256, 1, True),
    # M > 96: m6 in ceil(M / 96) row slabs (prefill / mixed steps), last slab partial
    "wo_b_m300": (14, 300, 5120, 2048, 1, False),
    "qkv_a_m1024": (15, 1024, 1792, 5120, 1, False),
    "wo_a_g2_m200": (16, 200, 1024, 4096, 2, True),
    "tiny_m200_g2": (17, 200, 64, 384, 2, False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--emulate", action="store_true", help="also run the lane-level emulation (slow)")
    a = ap.parse_args()
    for name, (seed, M, N, K, G, ob) in CASES.items():
        c = make_case(seed, M, N, K, G, ob)
        assert (c["xs"] != 0xFF).all() and (c["ws"] != 0xFF).all(), name  # E8M0 NaN
        if c["Kp"] > K:
            assert (c["xs"][..., (K + 31) // 32 :] == 127).all() and (c["ws"][..., (K + 31) // 32 :] == 127).all()
        # M > 96 fixtures only for the row-slab build: cases_mgrid/ (the M <= 96 blobs must never see them)
        d = a.outdir + "_mgrid" if M > 96 else a.outdir
        os.makedirs(d, exist_ok=True)
        write_case(f"{d}/{name}.bin", c)
        msg = f"{name:12s} M={M:3d} N={N:5d} K={K:5d}->{c['Kp']:5d} G={G} max|y| {np.abs(c['y']).max():.3f}"
        if a.emulate and N * c["Kp"] <= 64 * 640:
            g = G - 1
            e = emulate(c["x"][g], c["xs"][g], c["wp"][g], c["ws"][g], M, N, c["Kp"])
            ref = c["y"][g]
            tol = 1e-2 if ob else 1e-9
            rel = np.abs(e - ref).max() / np.abs(ref).max()
            assert rel < tol, (name, rel)
            msg += f"  emulate rel {rel:.1e}"
        print(msg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
