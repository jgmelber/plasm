#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Fixtures and the CPU reference for k_dsv41_attn_a8w8_h16 (DSv4.1 TP4 sparse
MLA attention, 16 heads per rank, D = 512).

Kernel contract (AITER OPUS opus_mla_v41_prefill_kargs, 160 bytes):
  q        [N, H, 512] e4m3 + q_scale [N, H, 16] e8m0 (block 32)
  prefix   = compressed rows: unified_kv [rows_c, 512] e4m3 + [rows_c, 16] e8m0,
             rows listed per token by kv_indptr_prefix / kv_indices_prefix
  extend   = window rows: kv [rows_w, 512] e4m3 + [rows_w, 16] e8m0,
             rows listed per token by kv_indptr_extend / kv_indices_extend
  sink     [H] fp32 (in the denominator only) or NULL
  out      [N, H, 512] bf16
Semantics (DSv4 reference sparse_attn, as the kernel computes it):
  s = q . k * softmax_scale over all listed rows of both streams; one softmax;
  P rounded to BF16 before P.V, the denominator sums unrounded P; V = K;
  out = sum(P v) / (sum(P) + exp(sink - max)); a row with no keys gives 0.
Index lists must be compacted: the kernel has no -1 handling (an out-of-range
row reads as zeros and is NOT masked). Plasm row ids: window row = SWA pid *
16 + position % 16 in the layer's window plane; compressed row = page pid *
rows_per_page + j in the layer's compressed plane.

Writes CASE.bin (see write_case) for test_attn_gpu, and checks the reference
against an independent float64 evaluation.
"""

import argparse
import struct
import sys

import numpy as np

D, SB = 512, 32

# ---- FP8 e4m3fn with E8M0 per 32 (same codebook and rounding as golden_math 'window')
FP8 = np.array([i / 512 if i < 8 else (1 + (i % 8) / 8) * 2.0 ** (i // 8 - 7) for i in range(127)], np.float64)


def encode_fp8(x):
    a = np.minimum(np.abs(x), FP8[-1])
    hi = np.searchsorted(FP8, a)
    hi = np.minimum(hi, len(FP8) - 1)
    lo = np.maximum(0, hi - 1)
    dh, dl = FP8[hi] - a, a - FP8[lo]
    idx = np.where((dh < dl) | ((dh == dl) & (hi % 2 == 0)), hi, lo)
    return (idx + np.signbit(x) * 128).astype(np.uint8)


def decode_fp8(c):
    c = c.astype(np.int64)
    return np.where(c >= 128, -1.0, 1.0) * FP8[c % 128]


def quant_rows(x):
    """x [..., 512] -> (codes u8 [..., 512], e8m0 u8 [..., 16], dequantized f64)."""
    v = x.reshape(*x.shape[:-1], D // SB, SB)
    peak = np.max(np.abs(v), axis=-1)
    frac, exp = np.frexp(np.maximum(peak, 1e-4) / FP8[-1])
    exp = exp - (frac == 0.5)
    scale = np.ldexp(1.0, exp)
    codes = encode_fp8(v / scale[..., None])
    deq = decode_fp8(codes) * scale[..., None]
    return codes.reshape(x.shape), (exp + 127).astype(np.uint8), deq.reshape(x.shape)


def bf16(x):
    a = np.asarray(x, np.float32)
    b = a.view(np.uint32)
    r = (b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return r.view(np.float32).astype(np.float64)


def reference(qd, kc, kw, sink, ic, iw, scale):
    """qd [N,H,D]; kc/kw dequantized rows; ic/iw per-token row lists; sink [H] or None."""
    N, H, _ = qd.shape
    out = np.zeros((N, H, D))
    for n in range(N):
        rows = np.concatenate([kc[ic[n]], kw[iw[n]]]) if len(ic[n]) + len(iw[n]) else np.zeros((0, D))
        if not len(rows):
            continue
        s = (qd[n] @ rows.T) * scale  # [H, R]
        m = s.max(axis=1, keepdims=True)
        p = np.exp(s - m)
        den = p.sum(axis=1)
        if sink is not None:
            den = den + np.exp(sink - m[:, 0])
        out[n] = (bf16(p) @ rows) / den[:, None]
    return bf16(out)


def make_case(seed, N, H, nc, nw, rows_c, rows_w, sink=True, qmag=1.0, empty=()):
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((N, H, D)) * qmag
    kc = rng.standard_normal((rows_c, D)) * (0.5 + rng.random((rows_c, 1)))
    kw = rng.standard_normal((rows_w, D)) * (0.5 + rng.random((rows_w, 1)))
    # a few correlated keys so the softmax is not flat
    for n in range(N):
        if rows_w:
            kw[rng.integers(rows_w)] += q[n, 0] * 0.15
    qc, qs, qd = quant_rows(q)
    cc, cs, cd = quant_rows(kc)
    wc, ws, wd = quant_rows(kw)
    snk = (rng.standard_normal(H) * 2).astype(np.float32) if sink else None
    ic, iw = [], []
    for n in range(N):
        a = nc[n] if not isinstance(nc, int) else nc
        b = nw[n] if not isinstance(nw, int) else nw
        if n in empty:
            a = b = 0
        ic.append(np.sort(rng.choice(rows_c, size=a, replace=False)) if a else np.zeros(0, np.int64))
        iw.append(rng.choice(rows_w, size=b, replace=False) if b else np.zeros(0, np.int64))
    scale = D**-0.5
    exp = reference(qd, cd, wd, None if snk is None else snk.astype(np.float64), ic, iw, scale)
    return dict(  # noqa: C408
        N=N,
        H=H,
        rows_c=rows_c,
        rows_w=rows_w,
        q=qc,
        qs=qs,
        kc=cc,
        kcs=cs,
        kw=wc,
        kws=ws,
        sink=snk,
        ic=ic,
        iw=iw,
        scale=scale,
        exp=exp,
        deq=(qd, cd, wd),
    )


def write_case(path, c):
    ptr_c = np.concatenate([[0], np.cumsum([len(x) for x in c["ic"]])]).astype(np.int32)
    ptr_w = np.concatenate([[0], np.cumsum([len(x) for x in c["iw"]])]).astype(np.int32)
    idx_c = np.concatenate(c["ic"] + [np.zeros(0)]).astype(np.int32)
    idx_w = np.concatenate(c["iw"] + [np.zeros(0)]).astype(np.int32)
    has_sink = c["sink"] is not None
    with open(path, "wb") as f:
        f.write(b"DSV4ATT1")
        f.write(
            struct.pack("<9I", c["N"], c["H"], D, c["rows_c"], c["rows_w"], len(idx_c), len(idx_w), int(has_sink), 0)
        )
        f.write(struct.pack("<f", c["scale"]))
        f.writelines(
            np.ascontiguousarray(a, np.uint8).tobytes() for a in (c["q"], c["qs"], c["kc"], c["kcs"], c["kw"], c["kws"])
        )
        f.write((c["sink"] if has_sink else np.zeros(c["H"], np.float32)).astype("<f4").tobytes())
        f.writelines(a.astype("<i4").tobytes() for a in (ptr_c, idx_c, ptr_w, idx_w))
        f.write(c["exp"].astype("<f4").tobytes())


CASES = {
    # name: (seed, N, H, nc, nw, rows_c, rows_w, kwargs)
    # B1 decode step: 6 verify rows, full window, top-512 compressed
    "b1_full": (1, 6, 16, 512, 128, 4096, 1024, {}),
    # early context: window only, short
    "early": (2, 6, 16, 0, [3, 4, 5, 6, 7, 8], 64, 64, {}),
    # compressed only
    "comp_only": (3, 4, 16, 300, 0, 2048, 64, {}),
    # ragged tails across both streams, one empty token
    "ragged": (
        4,
        8,
        16,
        [1, 63, 64, 65, 200, 0, 511, 700],
        [1, 17, 64, 100, 128, 0, 33, 128],
        4096,
        1024,
        {"empty": (5,)},
    ),
    # no sink
    "no_sink": (5, 3, 16, 100, 50, 512, 256, {"sink": False}),
    # large scores: exercises the lazy rescale (threshold 8 in log2 units)
    "hot": (6, 4, 16, 256, 128, 1024, 512, {"qmag": 6.0}),
    # prefill-like: 64 query tokens, one request
    "prefill64": (7, 64, 16, 512, 128, 8192, 2048, {}),
}


def self_check(c):
    """Independent float64 evaluation of the same quantized inputs."""
    qd, cd, wd = c["deq"]
    worst = 0.0
    for n in range(c["N"]):
        rows = np.concatenate([cd[c["ic"][n]], wd[c["iw"][n]]])
        for h in range(c["H"]):
            if not len(rows):
                assert not c["exp"][n, h].any()
                continue
            s = rows @ qd[n, h] * c["scale"]
            terms = np.exp(s - s.max())
            den = terms.sum() + (np.exp(c["sink"][h] - s.max()) if c["sink"] is not None else 0)
            ref = (bf16(terms) @ rows) / den
            worst = max(worst, np.max(np.abs(ref - c["exp"][n, h])) / (np.max(np.abs(ref)) + 1e-30))
    assert worst < 8e-3, worst
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--only")
    a = ap.parse_args()
    for name, (seed, N, H, nc, nw, rc, rw, kw) in CASES.items():
        if a.only and name != a.only:
            continue
        c = make_case(seed, N, H, nc, nw, rc, rw, **kw)
        w = self_check(c)
        write_case(f"{a.outdir}/{name}.bin", c)
        nnz = sum(len(x) for x in c["ic"]) + sum(len(x) for x in c["iw"])
        print(f"{name:10s} N={N:3d} rows={nnz:6d} self-check rel {w:.1e}  max|out| {np.abs(c['exp']).max():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
