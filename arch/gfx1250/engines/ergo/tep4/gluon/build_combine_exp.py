# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Compile combine variants into $ERGO_TEP4_BUILD: python3 build_combine_exp.py WARPS..."""

import sys

import paths  # sets sys.path for compile_util

# isort: split
from boundary import _ergo_moe_combine
from build_boundary import combine_args
from compile_util import compile_kernel, print_summary

for nw in map(int, sys.argv[1:]):
    for bm in (16, 32):
        a = combine_args(bm)
        a["num_warps"] = nw
        _, s = compile_kernel(
            _ergo_moe_combine, a, num_warps=nw, out_dir=paths.BUILD, tag=f"ergo_moe_combine_m{bm}_nw{nw}"
        )
        print_summary(s)
