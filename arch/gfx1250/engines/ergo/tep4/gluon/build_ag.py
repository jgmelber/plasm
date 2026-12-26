# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Compile the Ergo all-gather consume kernels for gfx1250: bf16 only (attention input) and bf16 + MXFP8
(MoE input: router and shared expert read bf16, the expert up GEMM MXFP8)."""

import paths  # sets sys.path for compile_util
from ag_consume import _ergo_ag_consume
from compile_util import Ptr, compile_kernel, print_summary

BUILD = paths.BUILD


def ag_args(mx, ch=2048, warps=8):
    return {
        "XG": Ptr("i16", big=True),
        "XOut": Ptr("bf16"),
        "XQ": Ptr("fp8e4nv") if mx else None,
        "XS": Ptr("u8") if mx else None,
        "S": 448,
        "H": 8192,
        "CH": ch,
        "MX": mx,
        "num_warps": warps,
    }, warps


CASES = {"ergo_ag_consume": False, "ergo_ag_consume_mx": True}

if __name__ == "__main__":
    for tag, mx in CASES.items():
        a, w = ag_args(mx)
        try:
            _, s = compile_kernel(_ergo_ag_consume, a, num_warps=w, out_dir=BUILD, tag=tag)
            print_summary(s)
        except Exception as ex:  # noqa: BLE001
            e = ex
            while e.__cause__ is not None or e.__context__ is not None:
                e = e.__cause__ or e.__context__
            print(f"== {tag}: FAILED {type(ex).__name__}: {str(ex)[:1500]} || root: {str(e)[:800]}")
