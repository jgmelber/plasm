# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Compile the Ergo combine and boundary kernels for gfx1250."""

import sys

import paths  # sets sys.path for compile_util
from boundary import _ergo_boundary, _ergo_embed, _ergo_moe_combine
from compile_util import F32, Ptr, compile_kernel, print_summary

BUILD = paths.BUILD
H = 8192


def combine_args(block_m, has_shared=True):
    return dict(
        Y=Ptr("bf16"),
        TileE=Ptr("i32"),
        TokSlot=Ptr("i32"),
        TopkW=Ptr("fp32"),
        EScale=Ptr("fp32"),
        SharedPart=Ptr("bf16"),
        **{f"Inbox{i}": Ptr("i16", big=True) for i in range(4)},
        **{f"SInbox{i}": Ptr("i16", big=True) for i in range(4)},
        rows_per_rank=112,
        eps=F32(1e-12),
        H=H,
        BLOCK_M=block_m,
        TOPK=8,
        HAS_SHARED=has_shared,
        num_warps=16,
    )


CASES = {
    # embedding gather (table bf16, replicated on every rank) + layer-0 attention_norm + all-gather push
    "ergo_embed": (
        _ergo_embed,
        dict(
            Tok=Ptr("i32"),
            Emb=Ptr("bf16", big=True),
            Residual=Ptr("fp32"),
            NextW=Ptr("fp32"),
            **{f"XG{i}": Ptr("i16", big=True) for i in range(4)},
            rows_per_rank=112,
            my_rank=0,
            eps=F32(1e-12),
            H=H,
            num_warps=8,
        ),
        8,
    ),
    # one combine a tile height: the slot -> tile map divides by BLOCK_M (pair with the expert GEMMs)
    # 16 warps: MI455X 2026-12-17, S = 448: 8 warps 17.9 us, 16 warps 12.4 us, 32 warps 23.6 us
    "ergo_moe_combine_m16": (_ergo_moe_combine, combine_args(16), 16),
    "ergo_moe_combine_m32": (_ergo_moe_combine, combine_args(32), 16),
    # without the shared-expert push: ergo_dense_shdn pushes its partials to the shared inboxes itself
    "ergo_moe_combine_m16_ns": (_ergo_moe_combine, combine_args(16, False), 16),
    "ergo_moe_combine_m32_ns": (_ergo_moe_combine, combine_args(32, False), 16),
    "ergo_boundary_moe": (
        _ergo_boundary,
        dict(
            Inbox=Ptr("i16"),
            SInbox=Ptr("i16"),
            Residual=Ptr("fp32"),
            SharedScale=Ptr("fp32"),
            PostW=Ptr("fp32"),
            BranchC=Ptr("fp32"),
            ResidC=Ptr("fp32"),
            NextW=Ptr("fp32"),
            **{f"XG{i}": Ptr("i16", big=True) for i in range(4)},
            rows_per_rank=112,
            my_rank=0,
            eps=F32(1e-12),
            H=H,
            HAS_SHARED=True,
            num_warps=16,
        ),
        16,
    ),
    "ergo_boundary_moe_cap": (
        _ergo_boundary,
        dict(
            Inbox=Ptr("i16"),
            SInbox=Ptr("i16"),
            Residual=Ptr("fp32"),
            SharedScale=Ptr("fp32"),
            PostW=Ptr("fp32"),
            BranchC=Ptr("fp32"),
            ResidC=Ptr("fp32"),
            NextW=Ptr("fp32"),
            **{f"XG{i}": Ptr("i16", big=True) for i in range(4)},
            rows_per_rank=112,
            my_rank=0,
            eps=F32(1e-12),
            H=H,
            HAS_SHARED=True,
            num_warps=16,
            Capture=Ptr("bf16"),
        ),
        16,
    ),
    "ergo_boundary_attn": (
        _ergo_boundary,
        dict(
            Inbox=Ptr("i16"),
            SInbox=None,
            Residual=Ptr("fp32"),
            SharedScale=None,
            PostW=Ptr("fp32"),
            BranchC=Ptr("fp32"),
            ResidC=Ptr("fp32"),
            NextW=Ptr("fp32"),
            **{f"XG{i}": Ptr("i16", big=True) for i in range(4)},
            rows_per_rank=112,
            my_rank=0,
            eps=F32(1e-12),
            H=H,
            HAS_SHARED=False,
            num_warps=16,
        ),
        16,
    ),
}

if __name__ == "__main__":
    only = sys.argv[1:]
    for tag, (fn, a, w) in CASES.items():
        if only and not any(o in tag for o in only):
            continue
        try:
            _, s = compile_kernel(fn, a, num_warps=w, out_dir=BUILD, tag=tag)
            print_summary(s)
            print(f"    shared={s['shared']}")
        except Exception as ex:  # noqa: BLE001
            print(f"== {tag}: FAILED {type(ex).__name__}: {str(ex)[:2000]}")
