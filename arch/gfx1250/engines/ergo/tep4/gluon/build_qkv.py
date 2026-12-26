# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Compile the Ergo attention QKV projection (GEMM + q/k norm + RoPE + KV write) for gfx1250."""

import paths  # sets sys.path for compile_util
from compile_util import F32, Ptr, compile_kernel, print_summary
from kv_scatter import _ergo_kv_scatter
from qkv_gemm import _ergo_qkv_gemm

BUILD = paths.BUILD


def qkv_args(page, rope, fp8, bm=128, bk=64, nb=6, warps=4, split=3, neox=False, stage=True):
    kv = "fp8e4nv" if fp8 else "bf16"
    return {
        "QOut": Ptr("bf16"),
        "KCache": Ptr("bf16" if stage else kv, big=True),
        "VCache": Ptr(kv, big=True),
        "X": Ptr("bf16"),
        "W": Ptr("bf16"),
        "QNormW": Ptr("fp32"),
        "KNormW": Ptr("fp32"),
        "Cos": Ptr("fp32"),
        "Sin": Ptr("fp32"),
        "Slot": Ptr("i32"),
        "Part": Ptr("fp32"),
        "Cnt": Ptr("i32"),
        "M": 448,
        "k_inv_scale": F32(1.0),
        "v_inv_scale": F32(1.0),
        "N": 2560,
        "K": 8192,
        "HQ": 16,
        "HK": 2,
        "PAGE": page,
        "ROPE": rope,
        "KV_FP8": fp8,
        "NEOX": neox,
        "STAGE_KV": stage,
        "BLOCK_M": bm,
        "BLOCK_N": 128,
        "BLOCK_K": bk,
        "NUM_BUFFERS": nb,
        "SPLIT_K": split,
        "GROUP_XCD": 1,
        "num_warps": warps,
    }, warps


# global layers: NoPE, FP8 KV, page 128 (the 1-warp verify attention's page); sliding layers: RoPE, BF16 KV,
# page 64 (ergo_attn_swa_bf16kv_p64). Main loop config = ergo_dense_qkv's.
CASES = {
    "ergo_qkv_global_fp8kv_p128": (128, False, True),
    "ergo_qkv_swa_bf16kv_p64": (64, True, False),
    "ergo_qkv_draft_bf16kv_p64": (64, True, False, True),  # DSpark drafter: neox RoPE, BF16 KV
}


def scatter_args(page, fp8, warps=4):
    kv = "fp8e4nv" if fp8 else "bf16"
    return {
        "KVStage": Ptr("bf16"),
        "KCache": Ptr(kv, big=True),
        "VCache": Ptr(kv, big=True),
        "Slot": Ptr("i32"),
        "S": 448,
        "k_inv_scale": F32(1.0),
        "v_inv_scale": F32(1.0),
        "HK": 2,
        "D": 128,
        "PAGE": page,
        "KV_FP8": fp8,
        "num_warps": warps,
    }, warps


SCATTER = {"ergo_kv_scatter_fp8_p128": (128, True), "ergo_kv_scatter_bf16_p64": (64, False)}

if __name__ == "__main__":
    for tag, (page, fp8) in SCATTER.items():
        a, w = scatter_args(page, fp8)
        _, s = compile_kernel(_ergo_kv_scatter, a, num_warps=w, out_dir=BUILD, tag=tag)
        print_summary(s)
    for tag, (page, rope, fp8, *neox) in CASES.items():
        a, w = qkv_args(page, rope, fp8, neox=bool(neox and neox[0]))
        try:
            _, s = compile_kernel(_ergo_qkv_gemm, a, num_warps=w, out_dir=BUILD, tag=tag)
            print_summary(s)
            print(f"    shared={s['shared']}")
        except Exception as ex:  # noqa: BLE001
            e = ex
            while e.__cause__ is not None or e.__context__ is not None:
                e = e.__cause__ or e.__context__
            print(f"== {tag}: FAILED {type(ex).__name__}: {str(ex)[:1500]} || root: {str(e)[:800]}")
