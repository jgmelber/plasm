# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""CPU check of the MXFP8 GEMM fused epilogues (dsv41_gemm_epi.h) against numpy references of
dsv41_ar_push (EPI_PUSH), k_dsv41_bf16_to_mxfp8 with ROUND_BF16 (EPI_MXFP8) and k_dsv41_q_rope_pack
(EPI_QROPE). Prints GEMM_EPI_CPU_OK."""

import ctypes
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "hc", "hc_test"))
from test_hc_seam import bf16, bfr, enc_e4m3

lib = ctypes.CDLL(os.path.join(HERE, "libgemmepi_cpu.so"))
P = ctypes.c_void_p


class Epi(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int),
        ("zero_after", ctypes.c_int),
        ("cnt", P),
        ("dst", P * 4),
        ("add2", P),
        ("n_dst", ctypes.c_int),
        ("dst_ld", ctypes.c_int),
        ("q", P),
        ("qs", P),
        ("q_ld", ctypes.c_int),
        ("qs_ld", ctypes.c_int),
        ("rot", P),
        ("pos", P),
    ]


assert ctypes.sizeof(Epi) == 104
lib.gemm_epi_cpu.argtypes = [
    ctypes.POINTER(Epi),
    P,
    ctypes.c_longlong,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
]


def quant_ref(v):
    """v [..., 32] f32 (already bf16-rounded) -> e4m3 codes, e8m0 code (reference act_quant)."""
    amax = np.abs(v).max(-1)
    s = (np.maximum(amax, np.float32(1e-4)) * np.float32(1.0 / 448.0)).astype(np.float32)
    bits = s.view(np.uint32)
    e = ((bits >> 23) & 0xFF).astype(np.int64) + ((bits & 0x7FFFFF) != 0)
    inv = ((254 - e) << 23).astype(np.uint32).view(np.float32)
    q = enc_e4m3(np.clip(v * inv[..., None], -448, 448).astype(np.float32))
    return q, e.astype(np.uint8)


def run(mode, y, G, M, N, ldy, nthr, **kw):
    ep = Epi()
    ep.mode, ep.zero_after = mode, kw.get("zero_after", 0)
    keep = []
    for k, v in kw.items():  # noqa: PERF102
        if isinstance(v, np.ndarray):
            keep.append(v)
    if "dst" in kw:
        for i, d in enumerate(kw["dst"]):
            ep.dst[i] = d.ctypes.data
        ep.n_dst, ep.dst_ld = len(kw["dst"]), kw["dst_ld"]
    if kw.get("add2") is not None:
        ep.add2 = kw["add2"].ctypes.data
    if "q" in kw:
        ep.q, ep.qs, ep.q_ld, ep.qs_ld = kw["q"].ctypes.data, kw["qs"].ctypes.data, kw["q_ld"], kw["qs_ld"]
    if "rot" in kw:
        ep.rot, ep.pos = kw["rot"].ctypes.data, kw["pos"].ctypes.data
    lib.gemm_epi_cpu(ctypes.byref(ep), y.ctypes.data, M * ldy, ldy, M, N, G, nthr)


def check(name, good):
    print(f"{name:40s} {'PASS' if good else 'FAIL'}")
    return good


def main():
    rng = np.random.default_rng(5)
    ok = True
    # ---- EPI_PUSH: wo_b (G=1, N=5120) and MoE (with add2), 4 inbox slots, zero_after
    for M, add, nthr in ((6, False, 128), (13, True, 128), (96, True, 256)):
        N = 5120
        y = (rng.standard_normal((M, N)) * 0.3).astype(np.float32)
        y[0, :8] = -0.0
        y[1, :8] = -1e-45
        a2 = (rng.standard_normal((M, N)) * 0.1).astype(np.float32) if add else None
        if add:
            a2[0, :8] = -0.0
            a2[1, :8] = -0.0
        tot = y + a2 if add else y.copy()
        dst = [np.full((M, N // 2), 0x80008000, np.uint32) for _ in range(4)]
        yk = y.copy()
        a2k = a2.copy() if add else None
        run(1, yk, 1, M, N, N, nthr, dst=dst, dst_ld=N, add2=a2k, zero_after=1)
        h = bf16(tot)
        h[h == 0x8000] = 0
        want = h[:, 0::2].astype(np.uint32) | (h[:, 1::2].astype(np.uint32) << 16)
        ok &= check(f"push M={M} add2={add} values", all(np.array_equal(d, want) for d in dst))
        ok &= check(f"push M={M} canonical (no 0x8000)", not any(np.any(d.view(np.uint16) == 0x8000) for d in dst))
        ok &= check(f"push M={M} zero_after", not np.any(yk) and (a2k is None or not np.any(a2k)))
    # ---- EPI_MXFP8: wo_a out (G=2, N=1024, ldy=1024 per group) -> [M][2048] + [M][64]
    for M, nthr in ((6, 128), (96, 128), (17, 256)):
        G, N = 2, 1024
        y = (rng.standard_normal((G, M, N)) * np.exp(rng.standard_normal((G, M, 1)) * 3)).astype(np.float32)
        y[0, 0, :32] = 0.0  # amax 0 block
        y[1, 2, 32:64] = 1e-30  # tiny block
        for b in range(4):  # amax = 448 * 2^k: the x(1/448) vs /448 boundary
            y[0, 1, 64 + 32 * b : 96 + 32 * b] = np.float32(448.0 * 2.0 ** (b - 9)) * np.linspace(-1, 1, 32)
        q = np.full((M, G * N), 0xEE, np.uint8)
        qs = np.full((M, G * N // 32), 0xEE, np.uint8)
        yk = y.copy()
        run(2, yk, G, M, N, N, nthr, q=q, qs=qs, q_ld=G * N, qs_ld=G * N // 32)
        v = bfr(np.concatenate([y[0], y[1]], 1)).reshape(M, G * N // 32, 32)
        rq, rs = quant_ref(v)
        ok &= check(f"mxfp8 M={M} bytes", np.array_equal(q, rq.reshape(M, G * N)))
        ok &= check(
            f"mxfp8 M={M} scales (no 0xff, zero block 105)",
            np.array_equal(qs, rs) and not np.any(qs == 0xFF) and qs[0, 0] == 105,
        )
        ok &= check(f"mxfp8 M={M} y kept (zero_after 0)", np.array_equal(yk, y))
    # ---- EPI_QROPE: wq_b out (G=1, N=8192 = 16 heads x 512) -> q [M][16][512] + [M][16][16]
    for M in (6, 40):
        N = 8192
        y = (rng.standard_normal((M, N)) * 2).astype(np.float32)
        pos = rng.integers(0, 70000, M).astype(np.uint32)
        maxp = int(pos.max()) + 1
        ang = rng.random((maxp, 32)).astype(np.float64) * 6.28
        rot = np.stack([np.cos(ang), np.sin(ang)], -1).astype(np.float32)
        q = np.zeros((M, N), np.uint8)
        qs = np.zeros((M, N // 32), np.uint8)
        yk = y.copy()
        run(3, yk, 1, M, N, N, 128, q=q, qs=qs, q_ld=N, qs_ld=N // 32, rot=rot, pos=pos, zero_after=1)
        v = bfr(y).reshape(M, 16, 512)
        r = rot[pos]  # [M, 32, 2]
        x0, x1 = v[:, :, 448::2], v[:, :, 449::2]
        c, s = r[:, None, :, 0], r[:, None, :, 1]
        n0 = bfr((x0 * c - x1 * s).astype(np.float32))
        n1 = bfr((x0 * s + x1 * c).astype(np.float32))
        v = v.copy()
        v[:, :, 448::2], v[:, :, 449::2] = n0, n1
        rq, rs = quant_ref(v.reshape(M, N // 32, 32))
        ok &= check(f"qrope M={M} bytes", np.array_equal(q, rq.reshape(M, N)))
        ok &= check(f"qrope M={M} scales", np.array_equal(qs, rs))
        ok &= check(f"qrope M={M} zero_after", not np.any(yk))
    print("GEMM_EPI_CPU_OK" if ok else "GEMM_EPI_CPU_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
