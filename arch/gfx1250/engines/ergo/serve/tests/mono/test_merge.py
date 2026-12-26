# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""P4 (merge) alone on the CPU emulator: OP, ML of random units -> ATT against numpy.

  test_merge.py WORKDIR [--mode alone] [--cases "g:5000x7;s:1000x8,40x8;..."] [--flag ..] [--waitcheck]

--mode chain   image 1-4 with an empty P3: P2 and P4 prepare their addresses inside P1; OP and ML come from the test. QH, KVN, KV pages, ATT
--mode attn    image 1-4 with the real P3 and random keys and values: ATT against the chain p1 .. p4 of ref.py
--mode cut     image 1-6 on 4 GPUs, P3 empty, P5 real, P6 = the stub of test_frame.py: afterwards QPP, QH, KVN, ATT must be empty again

A case: g(lobal) or s(liding), then the requests as POSITIONxROWS. The unit counts of the default cases: 1, 2, 3, 17, 32 .. 34, 64, 241, 256, and
several requests a step. Units without a valid key (m = -inf, l = 0, OP = 0) are mixed in. The poll of units that belong to nobody would hang:
all OP and ML outside the plan stay empty."""

import sys
import types

import numpy as np
import test_heads as H
import test_qkv as T
from test_qkv import P, ref, spec

F32 = np.float32
CASES = (
    "s:1000x1;s:1000x7;s:1000x8;s:1000x7,3000x8;s:1000x8,40x8;s:3x1,900x2,20x3,5000x4,600x6;g:10x1;g:40x2;g:90x7;g:1000x8;g:1050x7;g:1080x7;"
    "g:2000x7;g:100000x7;g:200000x7;g:131072x8;g:800000x7;g:30000x8,600000x8;g:100x3,4000x5,90000x8"
)


def partials(m, rng):
    """random OP and ML of the units of m"""
    op, ml = np.full((8, 16, 256, 128), 0xFFFF, np.uint16), np.full((8, 16, 256, 2), 0xFFFFFFFF, np.uint32).view(F32)
    for u, d in enumerate(m.units):
        k = d["rows"]
        op[:k, :, u] = ref.bf(rng.standard_normal((k, 16, 128), F32) * F32(2))
        mm, l = rng.uniform(-6, 6, (k, 16)).astype(F32), rng.uniform(1, 90, (k, 16)).astype(F32)
        none = (rng.random((k, 16)) < 0.15) & (not d["last"])
        mm[none], l[none] = -np.inf, 0
        op[:k, :, u][none] = 0
        ml[:k, :, u, 0], ml[:k, :, u, 1] = mm, l
    return op, ml


def main():
    A = T.args(__doc__, cases=CASES, mode="alone")
    lo, hi = {"alone": (4, 4), "chain": (1, 4), "cut": (1, 6), "attn": (1, 4)}[A.mode]
    ngpu = 4 if A.mode == "cut" else 1
    if A.mode in ("chain", "cut"):
        import test_frame as F

        stubs = {3: F.Nop(3)} if A.mode == "chain" else {3: F.Nop(3), 6: F.SumAr1(6)}
        for n, o in stubs.items():
            mod = types.ModuleType(f"mono.stub{n}")
            mod.PHASES = {n: o}
            sys.modules[mod.__name__] = mod
            P.MODULES[n] = f"stub{n}"
    img = f"{A.work}/p{lo}_{hi}_{A.flag}.bin"
    T.build((lo, hi), img, A.flag, not A.no_poison and A.mode != "cut")
    ok, f = True, ref.unbf
    for n, case in enumerate(A.cases.split(";")):
        rng = np.random.default_rng(100 + n)
        kind, rq = case.split(":")
        reqs = [tuple(map(int, x.split("x"))) for x in rq.split(",")]
        M, glob = sum(k for _, k in reqs), kind == "g"
        m = spec.Mono(
            f"{A.work}/{A.mode}{n}_{A.flag}", M=M, ngpu=ngpu, seq=A.seq, flags=A.flags, is_glob=glob, reqs=reqs
        )
        op, ml = partials(m, rng)
        if A.mode != "attn":
            m.put("OP", op)
            m.put("ML", ml)
        att, name = (
            ref.p4_merge(op, ml, m.units, M),
            f"P4 {case} (M={M}, units {[sum(u['first'] == a for u in m.units) for a in sorted({u['first'] for u in m.units})]})",
        )
        dump = {
            "alone": ["ATT"],
            "chain": ["QPP", "QH", "KVN", "KV", "ATT"],
            "attn": ["QPP", "QH", "KVN", "KV", "ATT"],
            "cut": ["QPP", "QH", "KVN", "KV", "ATT", "x_hidden", "AR1"],
        }[A.mode]
        if A.mode != "alone":
            x, W = ref.bf(rng.standard_normal((M, ref.H), F32)), ref.bf(rng.standard_normal((2560, ref.H), F32) / 90)
            qn, kn = (rng.uniform(0.6, 1.4, 128).astype(F32) for _ in range(2))
            m.put("x_bf16", x, nan=True)
            m.weights(dict(wqkv=W, q_norm=qn, k_norm=kn))  # noqa: C408
            wo = [ref.bf(rng.standard_normal((ref.H, ref.ATT), F32) / 90) for _ in range(ngpu if ngpu > 1 else 0)]
            for g, w in enumerate(wo):
                m.weights(dict(wo=w), g=g)  # noqa: C408
        tol = dict(rel=2**-7, abs_=1e-5)  # noqa: C408
        if A.mode == "attn":
            kv, keep = m.kv(ref.rand_kv(reqs, glob)), ref.rope
            ref.rope = H.rope_engine
            h = ref.p2_heads(ref.p1_qkv(x, W), m.pos, qn, kn, glob)
            ref.rope = keep
            att, tol = (
                ref.p4_merge(*ref.p3_attn(h["QH"], h["KVN"], kv, m.units, reqs, glob), m.units, M),
                dict(rel=0.03, abs_=0.02),  # noqa: C408
            )
        r = m.run(img, phases=(lo, hi), dump=dump)
        if A.mode == "cut":
            want = ref.fsum([f(ref.gemm32(att, w)) for w in wo])
            for g in range(4):
                ok &= spec.check(
                    f"{name} GPU {g}: P4, P5, sum", r.get("x_hidden", g=g), want, rel=0.012, abs_=1e-2, show=g == 0
                )
                left = [b for b in ("QPP", "QH", "KVN", "ATT") if not (r.raw(b, g).view(np.uint8) == 0xFF).all()]
                ok &= not left
                print(f"{'FAIL' if left else 'ok  '} {name} GPU {g}: not empty after the resets: {left}")
        else:
            ok &= spec.check(name, f(r.get("ATT")), f(att), **tol)
            raw = r.raw("ATT")
            clean = (raw[:, 1:] == 0xFFFF).all() and (raw[:, 0, :, M:] == 0xFFFF).all()
            ok &= bool(clean)
            if not clean:
                print(f"FAIL ATT: rows >= {M} were written")
        if A.mode in ("chain", "attn"):
            qpp = ref.p1_qkv(x, W)
            ok &= spec.check(f"{case}: QPP", r.get("QPP"), qpp, abs_=2e-5) & T.empty_rows(r, "QPP", M)
            ok &= H.check(m, r, M, glob, qpp, qn, kn, case, 1e-5)
        if A.waitcheck:
            ok &= m.waitcheck(img) == 0
    print("PASS" if ok else "FAIL")
    return not ok


if __name__ == "__main__":
    sys.exit(main())
