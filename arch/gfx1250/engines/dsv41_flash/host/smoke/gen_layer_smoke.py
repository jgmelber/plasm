#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Layer-0 attention smoke fixture from E1 golden model (CPU only).

Runs Golden(seed).forward on a 4-token chunk (positions 0..3) through layer 0 and records, for the
TP4 attention sublayer and the following seam:
  inputs   x MXFP8 (wq_a input), packed FP8 weights in the GEMM WMMA layout (pack_w), norms, sink,
           RoPE rows, the entering stream and the attention-side HC coefficients
  expected every stage our kernels produce, per rank: wqkv_a f32, qr_x MXFP8, Q (bf16, before our
           FP8), window KV MXFP8, attention out bf16, wo_a input MXFP8, wo_b input MXFP8, wo_b rank
           partial bf16, then the seam outputs (stream, xb, xn, ffn coefficients).
Output: a record file "DSV4SMK1" + records [32-byte name][u64 size][data], read by test_layer_smoke.c.
  python3 -I gen_layer_smoke.py OUT.bin
"""

import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GOLD = os.path.join(HERE, "..", "..", "..", "..", "tests", "dsv41_flash")
sys.path.insert(0, os.path.join(HERE, "..", "gemm_test"))
sys.path.insert(0, os.path.abspath(GOLD))
from fixture import Trace
from gen_gemm_case import pack_w
from golden import Cache, Golden
from golden_math import quant, rotation_table

D, M, RANKS = 5120, 4, 4


def bf16_codes(x):
    a = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((a + 0x7FFF + ((a >> 16) & 1)) >> 16).astype(np.uint16)


def stitch(rec, base, n_total):
    """Concatenate weight tiles base.W0, base.W512, ... -> codes [N][K], scales [N/32][K/32]."""
    codes, scales = [], []
    for i in range(0, n_total, 512):
        r = rec[f"{base}.W{i}"]
        codes.append(r["codes"])
        scales.append(r["scales"])
    return np.concatenate(codes), np.concatenate(scales)


def deq(codes, scales, block_rows):
    """e4m3 codes [N][K] + E8M0 [N/block_rows][K/32] -> f32."""
    from golden_math import FP8

    book = np.concatenate((FP8, [0], -FP8, [0])).astype(np.float64)
    w = book[codes]
    sc = np.ldexp(1.0, scales.astype(np.int64) - 127)
    return w * np.repeat(np.repeat(sc, block_rows, 0), 32, 1)


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def check(rec, a, cq, sq, ck, sk, cqb, sqb, cob, sob, o, wb, parts):
    """CPU self-check of the fixture mapping (dense numpy, our weight/scale conventions)."""
    from gen_gemm_case import emulate

    x = deq(a["codes"], a["scales"], 1)
    W = deq(np.concatenate([cq, ck]), np.concatenate([sq, sk]), 32)
    y = x @ W.T
    e = np.concatenate([rec["l0.attn.wq_a"]["y"], rec["l0.attn.wkv"]["y"]], -1)
    print(f"check wqkv_a dense vs golden      rel {rel(y, e):.2e}")
    wp = pack_w(np.concatenate([cq, ck])[:64])
    ye = emulate(a["codes"], a["scales"], wp, np.concatenate([sq, sk])[:2], M, 64, 5120)
    print(f"check wqkv_a GEMM emulation (64)  rel {rel(ye, y[:, :64]):.2e}")
    for r in range(RANKS):
        xr = deq(wb["codes"][:, r * 2048 : (r + 1) * 2048], wb["scales"][:, r * 64 : (r + 1) * 64], 1)
        Wr = deq(cob[:, r * 2048 : (r + 1) * 2048], sob[:, r * 64 : (r + 1) * 64], 32)
        print(f"check wo_b rank{r} partial          rel {rel(xr @ Wr.T, parts[r]):.2e}")
        qx = deq(rec["l0.attn.wq_b.A"]["codes"], rec["l0.attn.wq_b.A"]["scales"], 1)
        Wq = deq(cqb[r * 8192 : (r + 1) * 8192], sqb[r * 256 : (r + 1) * 256], 32)
        e = rec["l0.attn.wq_b"][("y")][:, r * 8192 : (r + 1) * 8192]
        print(f"check wq_b rank{r}                  rel {rel(qx @ Wq.T, e):.2e}")
    for gg in range(8):
        c0, s0 = stitch(rec, f"l0.attn.wo_a.g{gg}", 1024)
        xo = deq(o["codes"][:, gg], o["scales"][:, gg], 1)
        print(
            f"check wo_a g{gg}                     rel {rel(xo @ deq(c0, s0, 32).T, rec[f'l0.attn.wo_a.g{gg}']['y']):.2e}"
        ) if gg in (0, 7) else None


def main():
    out = sys.argv[1]
    rec = {}

    def keep(name, arrays):
        rec[name] = {k: np.array(v, copy=True) for k, v in arrays.items()}

    tr = Trace(pattern=r"^(expand$|l0\.(attn|hc))", include_weights=True, callback=keep)
    g = Golden(seed=41, trace=tr, compact=True)
    g.forward([5, 77, 130, 81], Cache(), layers=(0,))

    R = []  # (name, bytes)

    def put(name, arr):
        assert len(name) < 32, name
        R.append((name, np.ascontiguousarray(arr).tobytes()))

    # ---- replicated inputs
    a = rec["l0.attn.wq_a.A"]
    put("x", a["codes"])  # [4][5120] e4m3
    put("xs", a["scales"])  # [4][160]
    assert np.array_equal(rec["l0.attn.wkv.A"]["codes"], a["codes"])
    cq, sq = stitch(rec, "l0.attn.wq_a", 1280)
    ck, sk = stitch(rec, "l0.attn.wkv", 512)
    put("wqkv_a.wp", pack_w(np.concatenate([cq, ck])))  # N = 1792, Kp = 5120
    put("wqkv_a.ws", np.concatenate([sq, sk]))
    put("q_norm_w", bf16_codes(rec["l0.attn.qnorm"]["w"]))
    put("kv_norm_w", bf16_codes(rec["l0.attn.kvnorm"]["w"]))
    rot = rotation_table(tuple(range(M)), False)  # [4][32][2]
    put("rot", rot.astype(np.float32))
    put("pos", np.arange(M, dtype=np.uint32))
    # expected replicated stages
    put("e.wqkv_a", np.concatenate([rec["l0.attn.wq_a"]["y"], rec["l0.attn.wkv"]["y"]], -1).astype(np.float32))
    put("e.qr_x", rec["l0.attn.wq_b.A"]["codes"])  # [4][1280]
    put("e.qr_xs", rec["l0.attn.wq_b.A"]["scales"])  # [4][40]
    put("e.kv", rec["l0.attn.window"]["codes"])  # [4][512] e4m3
    put("e.kvs", rec["l0.attn.window"]["scales"])  # [4][16]
    # ---- per rank
    cqb, sqb = stitch(rec, "l0.attn.wq_b", 32768)
    sink = rec["l0.attn.sparse0"]["sink"].astype(np.float32)
    cob, sob = stitch(rec, "l0.attn.wo_b", D)
    q = rec["l0.attn.qrope"]["y"]  # [4][64][512] bf16 values
    att = np.stack([rec[f"l0.attn.sparse{j}"]["y"] for j in range(M)])  # [4][64][512]
    o = rec["l0.attn.o"]  # codes [4][8][4096], scales [4][8][128]
    wb = rec["l0.attn.wo_b.A"]  # codes [4][8192], scales [4][256]
    parts = np.concatenate([rec[f"l0.attn.wo_b.reduce{i}"]["partial"] for i in range(0, D, 512)], -1)  # [4r][4][5120]
    for r in range(RANKS):
        put(f"r{r}.wq_b.wp", pack_w(cqb[r * 8192 : (r + 1) * 8192]))
        put(f"r{r}.wq_b.ws", sqb[r * 256 : (r + 1) * 256])
        put(f"r{r}.sink", sink[r * 16 : (r + 1) * 16])
        wa, sa = [], []
        for gg in (2 * r, 2 * r + 1):
            c0, s0 = stitch(rec, f"l0.attn.wo_a.g{gg}", 1024)
            wa.append(pack_w(c0))
            sa.append(s0)
        put(f"r{r}.wo_a.wp", np.stack(wa))  # [2][...]
        put(f"r{r}.wo_a.ws", np.stack(sa))  # [2][32][128]
        put(f"r{r}.wo_b.wp", pack_w(np.ascontiguousarray(cob[:, r * 2048 : (r + 1) * 2048])))
        put(f"r{r}.wo_b.ws", np.ascontiguousarray(sob[:, r * 64 : (r + 1) * 64]))
        put(f"e{r}.q", bf16_codes(q[:, 16 * r : 16 * r + 16]))
        _, qc, qsc = quant(q[:, 16 * r : 16 * r + 16], "window")  # golden act_quant of golden bf16 Q
        put(f"e{r}.q8", np.ascontiguousarray(qc).reshape(M, 8192))
        put(f"e{r}.q8s", np.ascontiguousarray(qsc).reshape(M, 256))
        put(f"e{r}.attn", bf16_codes(att[:, 16 * r : 16 * r + 16]))
        put(f"e{r}.wo_a_x", np.ascontiguousarray(o["codes"][:, 2 * r : 2 * r + 2]))
        put(f"e{r}.wo_a_xs", np.ascontiguousarray(o["scales"][:, 2 * r : 2 * r + 2]))
        put(f"e{r}.wo_b_x", np.ascontiguousarray(wb["codes"][:, r * 2048 : (r + 1) * 2048]))
        put(f"e{r}.wo_b_xs", np.ascontiguousarray(wb["scales"][:, r * 64 : (r + 1) * 64]))
        put(f"e{r}.partial", bf16_codes(parts[r]))
        put(f"g{r}.wq_b", bf16_codes(rec["l0.attn.wq_b"]["y"][:, r * 8192 : (r + 1) * 8192]))
        put(
            f"g{r}.wo_a", bf16_codes(np.concatenate([rec[f"l0.attn.wo_a.g{gg}"]["y"] for gg in (2 * r, 2 * r + 1)], -1))
        )
    # ---- seam (attention -> ffn)
    put("R", bf16_codes(rec["expand"]["y"]))  # [4][4][5120]
    sa_ = rec["l0.hc.attn.split"]
    coef_in = np.concatenate([sa_["pre"], sa_["post"], sa_["comb"].reshape(M, 16)], -1).astype(np.float32)
    put("coef_in", coef_in)
    put("hc_fn", rec["l0.hc.ffn.mix"]["w"].astype(np.float32))
    sf = rec["l0.hc.ffn.split"]
    put("hc_base", sf["base"].astype(np.float32))
    put("hc_scale", sf["scale"].astype(np.float32))
    put("ffn_norm_w", bf16_codes(rec["l0.hc.ffn.norm"]["w"]))
    put("e.wo_b", bf16_codes(rec["l0.attn.wo_b"]["y"]))
    put("e.S", bf16_codes(rec["l0.hc.attn.post"]["y"]))
    put("e.xb", bf16_codes(rec["l0.hc.ffn.pre"]["y"]))
    put("e.xn", bf16_codes(rec["l0.hc.ffn.norm"]["y"]))
    put("e.coef", np.concatenate([sf["pre"], sf["post"], sf["comb"].reshape(M, 16)], -1).astype(np.float32))
    if "--check" in sys.argv:
        check(rec, a, cq, sq, ck, sk, cqb, sqb, cob, sob, o, wb, parts)
    with open(out, "wb") as f:
        f.write(b"DSV4SMK1")
        f.writelines(name.encode().ljust(32, b"\0") + struct.pack("<Q", len(data)) + data for name, data in R)
    print(f"wrote {out}: {len(R)} records, {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
