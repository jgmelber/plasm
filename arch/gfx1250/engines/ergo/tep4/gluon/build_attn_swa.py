# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Compile Ergo sliding-window verify attention (window 512, BF16 Q, BF16 KV) for gfx1250:
the 2-D fork of aiter's unified_attention_2d (make_attn2d_fork.py).

    python3 build_attn_swa.py                              (the production images)
    python3 build_attn_swa.py --sweep page:tile:warps:block_m ...   (experiments)
"""

import sys

import paths  # sets sys.path for compile_util and the aiter stub: import it first

# isort: split
import aiter.ops.triton.utils._triton.arch_info as ai

ai._CACHED_ARCH = "gfx1250"
from attn_swa import _unified_attention_gluon_kernel_2d as K2
from compile_util import I64, Ptr, compile_kernel, print_summary

BUILD = paths.BUILD
HQ, HK, D = 16, 2, 128  # TP4 shard of 64 Q / 8 KV heads
WINDOW = 512


def swa_args(page, tile, warps, block_m=64, nbuf=2, loop=0):
    x = 8  # bf16 K_WIDTH
    k_str = (HK * D * page, D * page, page * x, x)  # [nb, HK, D/x, page, x]
    v_str = (HK * D * page, D * page, D * x, x)  # [nb, HK, page/x, D, x]
    return {
        "query_ptr": Ptr("bf16"),
        "key_cache_ptr": Ptr("bf16", big=True),
        "value_cache_ptr": Ptr("bf16", big=True),
        "sink_ptr": None,
        "output_ptr": Ptr("bf16"),
        "block_tables_ptr": Ptr("i32"),
        "seq_lens_ptr": Ptr("i32"),
        "query_start_len_ptr": Ptr("i32"),
        "query_stride_0": HQ * D,
        "query_stride_1": D,
        "output_stride_0": HQ * D,
        "output_stride_1": D,
        "k_descale_ptr": None,
        "v_descale_ptr": None,
        "q_descale_ptr": None,
        "out_scale_ptr": None,
        "USE_SINKS": False,
        "SLIDING_WINDOW": WINDOW,
        "num_blocks": 100000,
        "stride_k_cache_0": k_str[0],
        "stride_k_cache_1": k_str[1],
        "stride_k_cache_2": k_str[2],
        "stride_k_cache_3": k_str[3],
        "stride_v_cache_0": v_str[0],
        "stride_v_cache_1": v_str[1],
        "stride_v_cache_2": v_str[2],
        "stride_v_cache_3": v_str[3],
        "block_table_stride": I64(64),
        "num_seqs": 64,
        "SCALE": 1.0 / D**0.5,
        "NUM_QUERY_HEADS": HQ,
        "NUM_KV_HEADS": HK,
        "BLOCK_SIZE": page,
        "TILE_SIZE": tile,
        "HEAD_SIZE": D,
        "BLOCK_Q": block_m // (HQ // HK),
        "BLOCK_M": block_m,
        "ARCH_NAME": "gfx1250",
        "USE_LOAD_BUFFER_OP": False,
        "USE_STORE_BUFFER_OP": False,
        "ALL_DECODE": False,
        "SPEC_DECODE": True,
        "SEQLEN_Q": 7,
        "SHUFFLED_KV_CACHE": True,
        "CAUSAL": True,
        "NUM_BUFFERS": nbuf,
        "LOOP_VARIANT": loop,
        "USE_TDM_STORE": 0,
        "K_WIDTH": 8,
    }


# MI455X 2026-12-17, 64 requests, 12 rotated KV copies (cold HBM): page 64 tile 64 2 warps BLOCK_M 32
# 11.1 us (4 warps BLOCK_M 64: 11.5; tiles 128/256: 12-15; page 128: 13-17). Floor 1.9 us KV + 1.5 us launch;
# about 3 us fixed (one-tile contexts) + ~0.9 us a cold tile (one tile in flight). aiter's loop variants 1/2
# (deeper pipeline, 8.9 us) mask only at the loop end and give wrong rows under the window: not usable as is.
PROD = {"ergo_attn_swa_bf16kv_p64": (64, 64, 2, 32, 2, 0)}

if __name__ == "__main__":
    if sys.argv[1:2] == ["--sweep"]:
        jobs = {}
        for c in sys.argv[2:]:
            page, tile, w, bm, nbuf, loop = (list(map(int, c.split(":"))) + [2, 0])[:6]
            jobs[f"ergo_attn_swa_bf16kv_p{page}_t{tile}_w{w}_bm{bm}_nb{nbuf}_lv{loop}"] = (
                page,
                tile,
                w,
                bm,
                nbuf,
                loop,
            )
    else:
        jobs = PROD
    for tag, (page, tile, w, bm, nbuf, loop) in jobs.items():
        try:
            a = swa_args(page, tile, w, block_m=bm, nbuf=nbuf, loop=loop)
            _, s = compile_kernel(K2, a, num_warps=w, out_dir=BUILD, tag=tag, waves_per_eu=1)
            print_summary(s)
            print(f"    shared={s['shared']}")
        except Exception as ex:  # noqa: BLE001
            e = ex
            while e.__cause__ is not None or e.__context__ is not None:
                e = e.__cause__ or e.__context__
            print(f"== {tag}: FAILED {type(ex).__name__}: {str(ex)[:800]} || root: {type(e).__name__}: {str(e)[:800]}")
