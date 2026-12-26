# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Compile aiter's stock gfx1250 unified_attention_3d (A16W8) at Ergo TP4 verify shapes."""

import sys

import paths  # sets sys.path for compile_util and the aiter stub: import it first

# isort: split
import aiter.ops.triton.utils._triton.arch_info as ai

ai._CACHED_ARCH = "gfx1250"
from aiter.ops.triton._gluon_kernels.gfx1250.attention.unified_attention_3d import (
    _unified_attention_gluon_kernel_3d as K3,
)
from compile_util import F32, I64, Ptr, compile_kernel, print_summary

HQ, HK, D = 16, 2, 128  # TP4 shard of 64 Q / 8 KV heads


def attn_args(page, tile, warps, nseg, block_m=64):
    x = 16  # fp8 K_WIDTH
    k_str = (HK * D * page, D * page, page * x, x)  # [nb, HK, D/x, page, x]
    v_str = (HK * D * page, D * page, D * x, x)  # [nb, HK, page/x, D, x]
    return {
        "segm_output_ptr": Ptr("fp32"),
        "segm_max_ptr": Ptr("fp32"),
        "segm_expsum_ptr": Ptr("fp32"),
        "query_ptr": Ptr("bf16"),
        "query_scales_ptr": None,
        "key_cache_ptr": Ptr("fp8e4nv", big=True),
        "value_cache_ptr": Ptr("fp8e4nv", big=True),
        "sink_ptr": None,
        "block_tables_ptr": Ptr("i32"),
        "seq_lens_ptr": Ptr("i32"),
        "alibi_slopes_ptr": None,
        "qq_bias_ptr": None,
        "q_scale_ptr": None,
        "k_scale_ptr": Ptr("fp32"),
        "v_scale_ptr": Ptr("fp32"),
        "out_scale_ptr": None,
        "segm_tiles_ptr": Ptr("i32"),
        "softcap": F32(0.0),
        "num_seqs": 64,
        "num_blocks": 100000,
        "query_stride_0": HQ * D,
        "query_stride_1": D,
        "query_scales_stride_0": 0,
        "query_scales_stride_1": 0,
        "qq_bias_stride_0": 0,
        "USE_ALIBI_SLOPES": False,
        "USE_QQ_BIAS": False,
        "USE_SOFTCAP": False,
        "USE_SINKS": False,
        "SLIDING_WINDOW": 0,
        "stride_k_cache_0": k_str[0],
        "stride_k_cache_1": k_str[1],
        "stride_k_cache_2": k_str[2],
        "stride_k_cache_3": k_str[3],
        "stride_v_cache_0": v_str[0],
        "stride_v_cache_1": v_str[1],
        "stride_v_cache_2": v_str[2],
        "stride_v_cache_3": v_str[3],
        "block_table_stride": I64(4096),
        "max_num_blocks_per_seq": 4096,
        "query_start_len_ptr": Ptr("i32"),
        "SCALE": 1.0 / D**0.5,
        "NUM_QUERY_HEADS": HQ,
        "NUM_KV_HEADS": HK,
        "BLOCK_SIZE": page,
        "TILE_SIZE": tile,
        "HEAD_SIZE": D,
        "BLOCK_Q": block_m // (HQ // HK),
        "BLOCK_M": block_m,
        "NUM_SEGMENTS_PER_SEQ": nseg,
        "WARP_SIZE": 32,
        "num_warps": warps,
        "waves_per_eu": 1,
        "num_stages": 2,
        "num_ctas": 1,
        "NUM_BLOCKS_GATHER_PER_TILE": tile // page,
        "ALL_DECODE": False,
        "SPEC_DECODE": True,
        "SEQLEN_Q": 7,
        "SHUFFLED_KV_CACHE": True,
        "K_WIDTH": 16,
        "SCALE_K_WIDTH": 4,
        "USE_LOAD_BUFFER_OP": False,
        "USE_STORE_BUFFER_OP": False,
        "USE_STORE_TDM": False,
        "QUERY_DTYPE": "bf16",
        "KV_CACHE_DTYPE": "fp8",
    }, warps


CASES = {
    "ua3d_a16w8_p64_t64_w4": (64, 64, 4),
    "ua3d_a16w8_p128_t128_w4": (128, 128, 4),
    "ua3d_a16w8_p64_t128_w4": (64, 128, 4),
    "ua3d_a16w8_p256_t256_w4": (256, 256, 4),
}
if __name__ == "__main__":
    only = sys.argv[1:]
    for tag, (page, tile, warps) in CASES.items():
        if only and not any(o in tag for o in only):
            continue
        a, w = attn_args(page, tile, warps, 1024)
        try:
            _, s = compile_kernel(K3, a, num_warps=w, out_dir=paths.BUILD, tag=tag, waves_per_eu=1)
            print_summary(s)
            print(f"    shared={s['shared']}")
        except Exception as ex:  # noqa: BLE001
            e = ex
            while e.__cause__ is not None or e.__context__ is not None:
                e = e.__cause__ or e.__context__
            print(f"== {tag}: FAILED {type(ex).__name__}: {str(ex)[:600]} || root: {type(e).__name__}: {str(e)[:600]}")
