# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Compile the Ergo dense BF16 GEMMs for gfx1250.

python3 build_dense.py [filter...]          (production images, see CASES)
python3 build_dense.py --sweep SHAPE ...    (experiment: every tile config of SHAPEs)
"""

import sys

import paths  # sets sys.path for compile_util
from compile_util import Ptr, compile_kernel, print_summary
from dense_gemm import _ergo_dense_gemm

BUILD = paths.BUILD

# per-GPU shapes (TP4): name -> (N, K, EPI)
SHAPES = {
    "qkv": (2560, 8192, 0),
    "wo": (8192, 2048, 3),
    "shup": (2048, 8192, 1),
    "shdn": (8192, 2048, 3),
    "l0up": (8192, 8192, 1),
    "l0dn": (8192, 8192, 3),
    "lmhead": (65536, 8192, 2),
    "router": (256, 8192, 2),
    # DSpark drafter (TP4): SwiGLU gate/up interleaved (2 x 4096 a rank), down with the RS push
    "dgu": (8192, 8192, 4),
    "ddn": (8192, 4096, 3),
    # probes (experiments only): QKV N at shorter K
    "pk1536": (2560, 1536, 0),
    "pk3072": (2560, 3072, 0),
    "pwo512": (8192, 512, 3),
}


def dense_args(shape, bm, bn, bk, nb, warps, split=1, wn=1, pf=0, epi=None, group_xcd=1):
    N, K, e = SHAPES[shape]
    e = e if epi is None else epi
    out = {2: "fp32"}.get(e, "bf16")  # EPI 4 writes N / 2 bf16 columns
    return {
        "Y": Ptr(out),
        "X": Ptr("bf16"),
        "W": Ptr("bf16"),
        "Inbox0": Ptr("bf16"),
        "Inbox1": Ptr("bf16"),
        "Inbox2": Ptr("bf16"),
        "Inbox3": Ptr("bf16"),
        "Part": Ptr("fp32"),
        "Cnt": Ptr("i32"),
        "M": 448,
        "rows_per_rank": 112,
        "N": N,
        "K": K,
        "EPI": e,
        "BLOCK_M": bm,
        "BLOCK_N": bn,
        "BLOCK_K": bk,
        "NUM_BUFFERS": nb,
        "SPLIT_K": split,
        "GROUP_XCD": group_xcd,
        "num_warps": warps,
        "WARP_N_BITS": wn,
        "PF_DIST": pf,
    }, warps


def tag_of(shape, bm, bn, bk, nb, warps, split=1, wn=1, pf=0):
    t = f"ergo_dense_{shape}_m{bm}_n{bn}_k{bk}_b{nb}_w{warps}_s{split}"
    return t + ("" if wn == 1 else f"_wn{wn}") + (f"_pf{pf}" if pf else "")


SWEEP = [
    (32, 128, 128, 3, 4),
    (64, 64, 128, 3, 4),
    (64, 128, 64, 4, 4),
    (64, 128, 128, 3, 4),
    (64, 128, 128, 4, 4),
    (64, 256, 64, 4, 4),
    (64, 256, 64, 4, 8),
    (128, 128, 64, 4, 4),
    (128, 128, 128, 3, 8),
    (128, 256, 64, 3, 8),
    (256, 128, 64, 3, 8),
    (256, 256, 64, 2, 8),
    (256, 256, 64, 3, 8),
    (128, 256, 64, 4, 8),
]

# production images (M = 448 compiled, M a runtime arg). MI455X 2026-12-17, weights rotated over 40 warmed
# copies (cold HBM): qkv 23.2 us (floor 6.3), wo 18.3 us (5.0), lmhead 264 us (160). Per 64-wide K step a
# 128x128 tile costs ~0.30 us from HBM vs ~0.19 us warm (HBM latency, not bandwidth); ~5 us fixed a launch.
# Tried without gain: 8 warps, 128x256 / 256x128 / 256x256 tiles, BLOCK_K 32/128, 8-12 buffers, L2 prefetch
# of W 4-16 tiles ahead; split-K past one wave of workgroups (LDS > 160 KB: one workgroup a CU) is slower.
CASES = {
    "ergo_dense_qkv": ("qkv", 128, 128, 64, 6, 4, 3, 1, 0),
    "ergo_dense_wo": ("wo", 128, 128, 64, 6, 4, 1, 1, 0),
    "ergo_dense_shup": ("shup", 128, 128, 64, 6, 4, 3, 1, 0),
    "ergo_dense_shdn": ("shdn", 128, 128, 64, 6, 4, 1, 1, 0),
    "ergo_dense_l0up": ("l0up", 64, 128, 128, 3, 4, 1, 1, 0),
    "ergo_dense_l0dn": ("l0dn", 64, 128, 128, 3, 4, 1, 1, 0),
    "ergo_dense_lmhead": ("lmhead", 128, 128, 64, 4, 4, 1, 1, 0),
    "ergo_dense_router": ("router", 64, 64, 128, 4, 4, 4, 1, 0),  # 8.0 us (k64 s8: 8.95, s16: 15.1, s1: 19.1)
    "ergo_dense_draft_gateup": ("dgu", 64, 128, 128, 3, 4, 1, 1, 0),
    "ergo_dense_draft_down": ("ddn", 128, 128, 64, 6, 4, 1, 1, 0),  # 10.4 us (64x128 s16: 15.7)
}

if __name__ == "__main__":
    argv = sys.argv[1:]
    jobs = []
    if argv and argv[0] == "--sweep":
        for shape in argv[1:]:
            for bm, bn, bk, nb, w in SWEEP:
                if SHAPES[shape][0] % bn == 0:
                    jobs.append((tag_of(shape, bm, bn, bk, nb, w), (shape, bm, bn, bk, nb, w, 1, 1, 0)))
    elif argv and argv[0] == "--one":  # --one shape bm bn bk nb w split wn pf ...
        v = argv[1:]
        while v:
            c = (v[0], *map(int, v[1:9]))
            jobs.append((tag_of(*c), c))
            v = v[9:]
    else:
        jobs = [(t, c) for t, c in CASES.items() if not argv or any(o in t for o in argv)]
    for tag, (shape, bm, bn, bk, nb, w, split, wn, pf) in jobs:
        a, w = dense_args(shape, bm, bn, bk, nb, w, split, wn, pf)
        try:
            _, s = compile_kernel(_ergo_dense_gemm, a, num_warps=w, out_dir=BUILD, tag=tag)
            print_summary(s)
            print(f"    shared={s['shared']}")
        except Exception as ex:  # noqa: BLE001
            print(f"== {tag}: FAILED {type(ex).__name__}: {str(ex)[:1500]}")
