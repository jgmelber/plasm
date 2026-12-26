# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Ergo KV cache write for gfx1250 (Gluon): the new tokens' k and v (staged token-major by ergo_qkv_*) into the
shuffled paged caches of the attention kernels.

One workgroup a token t (a verify row): its 2 * HK vectors of D from KVStage [S, 2 HK, D] bf16 (k heads, then v
heads) -> K [nb, HK, D/X, PAGE, X] and V [nb, HK, PAGE/X, D, X] at Slot[t] (block = slot // PAGE, row = slot %
PAGE; Slot < 0 skips the token), X = 16 (FP8: e4m3 of v * inv_scale, saturating) or 8 (BF16). Spread over S
workgroups the scattered stores cost little; in the QKV GEMM's tail they cost 7.5-9 us.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit(do_not_specialize=["S"])
def _ergo_kv_scatter(
    KVStage,
    KCache,
    VCache,
    Slot,
    S,
    k_inv_scale,
    v_inv_scale,
    HK: gl.constexpr,
    D: gl.constexpr,
    PAGE: gl.constexpr,
    KV_FP8: gl.constexpr,
    num_warps: gl.constexpr,
):
    t = gl.program_id(0).to(gl.int64)
    L: gl.constexpr = gl.BlockedLayout(
        [1, D // (32 * num_warps // (2 * HK)) if 32 * num_warps >= 2 * HK else D],
        [2 * HK, 32 // (2 * HK)],
        [1, num_warps],
        [1, 0],
    )
    vh = gl.arange(0, 2 * HK, layout=gl.SliceLayout(1, L))  # 0..HK-1: k heads, HK..2HK-1: v heads
    d = gl.arange(0, D, layout=gl.SliceLayout(0, L))
    x = gl.load(KVStage + t * (2 * HK * D) + vh[:, None] * D + d[None, :]).to(gl.float32)
    slot = gl.load(Slot + t)
    if slot >= 0:
        XW: gl.constexpr = 16 if KV_FP8 else 8
        blk = (slot // PAGE).to(gl.int64)
        off = slot % PAGE
        h = vh % HK
        is_k = vh < HK
        base = blk * (HK * D * PAGE) + h.to(gl.int64) * (D * PAGE)
        ka = base[:, None] + ((d // XW) * (PAGE * XW) + d % XW + off * XW)[None, :]
        va = base[:, None] + ((off // XW) * (D * XW) + off % XW + d * XW)[None, :]
        km = is_k[:, None] & (d[None, :] < D)
        vm = (is_k == 0)[:, None] & (d[None, :] < D)
        if KV_FP8:
            k8 = gl.minimum(gl.maximum(x * k_inv_scale, -448.0), 448.0).to(gl.float8e4nv)
            v8 = gl.minimum(gl.maximum(x * v_inv_scale, -448.0), 448.0).to(gl.float8e4nv)
            gl.store(KCache + ka, k8, mask=km)
            gl.store(VCache + va, v8, mask=vm)
        else:
            gl.store(KCache + ka, x.to(gl.bfloat16), mask=km)
            gl.store(VCache + va, x.to(gl.bfloat16), mask=vm)
