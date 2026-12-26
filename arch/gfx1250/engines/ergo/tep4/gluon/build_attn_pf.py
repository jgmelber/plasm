# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Compile L2-prefetch variants of the Ergo verify attention (see make_attn_fork.py, L2_PF_DIST).

usage: python3 build_attn_pf.py PAGE DIST [DIST ...]   -> <build>/ergo_attn_verify_fp8kv_p<PAGE>_pf<DIST>.{hsaco,json}
DIST 0 is the stock loop (same code as build_attn.py's kernel).
"""

import sys

import paths  # sets sys.path for compile_util and the aiter stub: import it first

# isort: split
import aiter.ops.triton.utils._triton.arch_info as ai

ai._CACHED_ARCH = "gfx1250"
from attn_verify import _unified_attention_gluon_kernel_3d as K3W
from build_attn import NSEG
from build_attn_stock import attn_args
from compile_util import Ptr, compile_kernel, print_summary

WPE = int(__import__("os").environ.get("ERGO_ATTN_WPE", "1"))
NW = int(__import__("os").environ.get("ERGO_ATTN_WARPS", "4"))
BM = int(__import__("os").environ.get("ERGO_ATTN_BLOCK_M", "64"))

if __name__ == "__main__":
    page = int(sys.argv[1])
    for dist in map(int, sys.argv[2:]):
        a, w = attn_args(page, page, NW, NSEG, block_m=BM)
        a["WORK_LIST"] = Ptr("i32")
        a["L2_PF_DIST"] = dist
        _, s = compile_kernel(
            K3W,
            a,
            num_warps=w,
            out_dir=paths.BUILD,
            tag=f"ergo_attn_verify_fp8kv_p{page}_pf{dist}"
            + (f"_w{WPE}" if WPE != 1 else "")
            + (f"_nw{NW}" if NW != 4 else "")
            + (f"_bm{BM}" if BM != 64 else ""),
            waves_per_eu=WPE,
        )
        print_summary(s)
