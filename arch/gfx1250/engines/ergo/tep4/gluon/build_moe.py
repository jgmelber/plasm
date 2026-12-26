# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Compile the Ergo MoE GEMMs for gfx1250 and import them into plasm form."""

import sys

import paths  # sets sys.path for compile_util
from compile_util import Ptr, compile_kernel, print_summary
from moe_gemm import _ergo_moe_gemm

BUILD = paths.BUILD


def moe_args(up, bm, bn, bk, nb, warps=4, w_cache=""):
    N, K = (4096, 8192) if up else (8192, 4096)
    return {
        "Y": Ptr("fp8e4nv" if up else "bf16"),
        "YS": Ptr("u8") if up else None,
        "X": Ptr("fp8e4nv"),
        "XS": Ptr("u8"),
        "W": Ptr("u8"),
        "WS": Ptr("u8"),
        "TileE": Ptr("i32"),
        "TileTok": Ptr("i32"),
        "Meta": Ptr("i32"),
        "max_tiles": 128,
        "n_x_rows": 448,
        "N": N,
        "K": K,
        "GATHER": up,
        "RELU2_MX_OUT": up,
        "BLOCK_M": bm,
        "BLOCK_N": bn,
        "BLOCK_K": bk,
        "NUM_BUFFERS": nb,
        "num_warps": warps,
        "W_CACHE": w_cache,
    }, warps


CASES = {}
for up in (True, False):
    for bm in (16, 32):
        for bn, bk, nb in ((128, 512, 2), (128, 512, 3), (256, 512, 2), (256, 256, 3)):
            CASES[f"ergo_moe_{'up' if up else 'dn'}_m{bm}_n{bn}_k{bk}_b{nb}"] = (up, bm, bn, bk, nb)

if __name__ == "__main__":
    only = sys.argv[1:]
    for tag, (up, bm, bn, bk, nb) in CASES.items():
        if only and not any(o in tag for o in only):
            continue
        a, w = moe_args(up, bm, bn, bk, nb)
        try:
            _, s = compile_kernel(_ergo_moe_gemm, a, num_warps=w, out_dir=BUILD, tag=tag)
            print_summary(s)
            print(f"    shared={s['shared']}")
        except Exception as ex:  # noqa: BLE001
            print(f"== {tag}: FAILED {type(ex).__name__}: {str(ex)[:1500]}")
