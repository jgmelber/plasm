# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Compile Ergo verify attention (global layers: BF16 Q, FP8 KV) for gfx1250: the
work-list fork of aiter's unified_attention_3d and aiter's split-rebalance reduce."""

import paths  # sets sys.path for compile_util and the aiter stub: import it first

# isort: split
import aiter.ops.triton.utils._triton.arch_info as ai

ai._CACHED_ARCH = "gfx1250"
from aiter.ops.triton._gluon_kernels.gfx1250.attention.unified_attention_reduce import (
    reduce_segments_split_rebalance_gluon as RED,
)
from attn_verify import _unified_attention_gluon_kernel_3d as K3W
from build_attn_stock import HQ, attn_args
from compile_util import Ptr, compile_kernel, print_summary

BUILD = paths.BUILD
NSEG = 64  # most KV segments a sequence: the host sizes segments so the longest fits


def red_args(S=NSEG, tile=128):
    return {
        "output_ptr": Ptr("bf16"),
        "segm_output_ptr": Ptr("fp32", big=True),
        "segm_max_ptr": Ptr("fp32"),
        "segm_expsum_ptr": Ptr("fp32"),
        "seq_lens_ptr": Ptr("i32"),
        "num_seqs": 64,
        "segm_tiles_ptr": Ptr("i32"),
        "out_scale_ptr": None,
        "gate_ptr": None,
        "gate_stride_0": None,
        "rows_ptr": None,
        "output_stride_0": HQ * 128,
        "output_stride_1": 128,
        "H": HQ,
        "S": S,
        "D": 128,
        "TILE_SIZE": tile,
        "SEQLEN_Q": 7,
        "SB": 8,
        "CHUNK": 64,
        "SPEC": 32,
        "NUM_WARPS": 2,
        "IS_FP8_OUT": False,
        "FP8_MIN": -448.0,
        "FP8_MAX": 448.0,
    }


if __name__ == "__main__":
    for page in (64, 128):
        # one wave a workgroup: aiter splits BLOCK_M = 64 rows over the warps, and every warp reads the whole K and
        # V tile from LDS, so 4 warps read each tile 4 times. MI455X 2026-12-17, 64 x 162K, page 128: 4 warps
        # 829 us (781 us with KV cache-resident: issue/LDS-bound), 2 warps 644 us, 1 warp 474 us, same output bits.
        a, w = attn_args(page, page, 1, NSEG)
        a["WORK_LIST"] = Ptr("i32")
        tag = f"ergo_attn_verify_fp8kv_p{page}"
        _, s = compile_kernel(K3W, a, num_warps=w, out_dir=BUILD, tag=tag, waves_per_eu=1)
        print_summary(s)
        print(f"    shared={s['shared']}")
        # the reduce sizes segments from segm_tiles * TILE_SIZE: one reduce a page size
        _, s = compile_kernel(
            RED, red_args(tile=page), num_warps=2, out_dir=BUILD, tag=f"ergo_attn_reduce_s{NSEG}_p{page}"
        )
        print_summary(s)
        print(f"    shared={s['shared']}")
