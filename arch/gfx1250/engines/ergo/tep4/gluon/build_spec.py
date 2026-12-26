# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Compile the Ergo DSpark verify sampling kernels (vocab-parallel rejection sampling) for gfx1250."""

import paths  # sets sys.path for compile_util
from compile_util import F32, Ptr, compile_kernel, print_summary
from spec_sample import _ergo_spec_accept, _ergo_spec_final, _ergo_spec_stats

BUILD = paths.BUILD
V = 65536  # vocab columns a rank (262144 / 4)

CASES = {
    "ergo_spec_stats": (
        _ergo_spec_stats,
        dict(
            TL=Ptr("fp32", big=True),
            DL=Ptr("fp32", big=True),
            DT=Ptr("i32"),
            **{f"Stats{i}": Ptr("i32") for i in range(4)},
            n_req=64,
            gamma=8,
            v0=0,
            inv_t=F32(1.0),
            V=V,
            CH=4096,
            num_warps=8,
        ),
        8,
    ),
    "ergo_spec_accept": (
        _ergo_spec_accept,
        dict(
            TL=Ptr("fp32", big=True),
            DL=Ptr("fp32", big=True),
            Stats=Ptr("i32"),
            **{f"Cand{i}": Ptr("i32") for i in range(4)},
            AccLen=Ptr("i32"),
            n_req=64,
            gamma=8,
            v0=0,
            seed=12345,
            inv_t=F32(1.0),
            V=V,
            CH=4096,
            num_warps=8,
        ),
        8,
    ),
    "ergo_spec_final": (
        _ergo_spec_final,
        {
            "Cand": Ptr("i32"),
            "DT": Ptr("i32"),
            "AccLen": Ptr("i32"),
            "Out": Ptr("i32"),
            "OutLen": Ptr("i32"),
            "n_req": 64,
            "gamma": 8,
            "num_warps": 4,
        },
        4,
    ),
}

if __name__ == "__main__":
    for tag, (fn, a, w) in CASES.items():
        try:
            _, s = compile_kernel(fn, a, num_warps=w, out_dir=BUILD, tag=tag)
            print_summary(s)
        except Exception as ex:  # noqa: BLE001
            e = ex
            while e.__cause__ is not None or e.__context__ is not None:
                e = e.__cause__ or e.__context__
            print(f"== {tag}: FAILED {type(ex).__name__}: {str(ex)[:1500]} || root: {str(e)[:800]}")
