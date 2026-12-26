# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Ergo all-gather consume for gfx1250 (Gluon): the input of a sublayer's projections.

Every rank's boundary kernel pushes its owned rows of x (bf16, -0.0 turned into +0.0) into row t of every
rank's x inbox (Lamport: elements start as bf16 -0.0). One program a (row, CH columns): poll the chunk with
system-scope loads until no element is -0.0, write -0.0 back (the inbox is ready for the next layer), and
write the clean bf16 row (QKV / router / shared-expert GEMMs) and, with MX, its MXFP8 form for the expert up
GEMM: e4m3 + an e8m0 scale a 32-column block, scale = ceil_pow2(amax / 448) with code >= 1, e4m3 RNE
(the rule of moe_gemm.py's RELU2_MX_OUT, on |x|).
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

SENT = gl.constexpr(-32768)  # bf16 -0.0 as int16


@gluon.jit(do_not_specialize=["S"])
def _ergo_ag_consume(
    XG,
    XOut,
    XQ,
    XS,
    S,
    H: gl.constexpr,
    CH: gl.constexpr,
    MX: gl.constexpr,
    num_warps: gl.constexpr,
):
    pid = gl.program_id(0)
    NC: gl.constexpr = H // CH
    _ag_item(XG, XOut, XQ, XS, (pid // NC).to(gl.int64), (pid % NC) * CH, H, CH, MX, num_warps)


@gluon.jit
def _ag_item(
    XG,
    XOut,
    XQ,
    XS,
    t,
    c0,
    H: gl.constexpr,
    CH: gl.constexpr,
    MX: gl.constexpr,
    num_warps: gl.constexpr,
    WT_RESET: gl.constexpr = True,
):
    """Row t, columns [c0, c0 + CH): poll, re-arm, clean bf16 (+ MXFP8) copy. WT_RESET False: plain re-arm stores,
    for a caller that issues a device-scope release (writes L2 back) before anyone pushes again."""
    NB: gl.constexpr = CH // 32
    # 8 contiguous columns a lane (16 B), 4 lanes a 32-column scale block, 8 blocks a warp
    L2: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [num_warps, 1], [1, 0])
    LB: gl.constexpr = gl.SliceLayout(1, L2)
    LC: gl.constexpr = gl.SliceLayout(0, L2)
    b = gl.arange(0, NB, layout=LB)
    j = gl.arange(0, 32, layout=LC)
    off = t * H + c0 + b[:, None] * 32 + j[None, :]
    bits = gl.load(XG + off, cache_modifier=".cv", volatile=True)
    pending = gl.max(gl.max((bits == SENT).to(gl.int32), axis=1), axis=0)
    while pending != 0:
        bits = gl.load(XG + off, cache_modifier=".cv", volatile=True)
        pending = gl.max(gl.max((bits == SENT).to(gl.int32), axis=1), axis=0)
    if WT_RESET:
        gl.store(
            XG + off, gl.full([NB, 32], SENT, gl.int16, L2), cache_modifier=".wt"
        )  # write-through: see boundary.py
    else:
        gl.store(XG + off, gl.full([NB, 32], SENT, gl.int16, L2))
    x = bits.to(gl.bfloat16, bitcast=True)
    gl.store(XOut + off, x)
    if MX:
        v = x.to(gl.float32)
        amax = gl.max(gl.abs(v), axis=1)
        u = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
        e = (u >> 23) & 255
        e = gl.where(((u & 0x7FFFFF) != 0) & (e < 254), e + 1, e)
        e = gl.maximum(e, 1)
        inv = ((254 - e) << 23).to(gl.float32, bitcast=True)  # 2^(127 - e)
        gl.store(XQ + off, (v * inv[:, None]).to(gl.float8e4nv))
        gl.store(XS + t * (H // 32) + c0 // 32 + b, e.to(gl.uint8))
