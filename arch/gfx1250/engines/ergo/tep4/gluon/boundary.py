# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Ergo TEP4 combine and sublayer-boundary kernels for gfx1250 (Gluon).

Sequence-parallel boundaries: rank o owns rows [o * R, (o + 1) * R) of the S
verify rows (R = S / 4). Partial outputs go to the owner's inbox, the owner
reduces them (bf16 in, fp32 accumulate), applies the boundary, and pushes the
next projection input to every rank's x buffer (all-gather).

Transport is Lamport-style, as in muse_spark's k_cb_lamp_* kernels: every
inbox element starts as bf16 -0.0 (0x8000), producers turn -0.0 into +0.0,
and the reader polls until no element is -0.0, then writes -0.0 back.
Pushes are plain stores: Triton follows each cache_modifier=".wt" store
(NT, system scope) with s_wait_storecnt 0, one xGMI round trip a store
(MI455X 2026-12-17: wo's push +53 us, plain stores +6 us); Lamport needs no
order between stores, and the producer's end-of-kernel release publishes them.
The reader's reset to -0.0 is the opposite case: a plain store can stay dirty in the
reader's L2 while the next round's remote push lands in HBM over xGMI, and the later
eviction overwrites the new data with -0.0 (a poller then waits forever: seen as a hang
at S = 224, 2026-12-17). Resets are ".wt" stores here, which Triton emits as NT system-scope stores; regen.sh's
reset_scope_fix.py then makes them device-scope stores without NT (write-through, no dirty line) -- the NT hint
cost ~20 us a boundary (MI455X 2026-12-17: ergo_boundary_attn 26 -> 7.2 us warm).

_ergo_moe_combine (one program a row t, every rank):
    acc = sum over t's local picks k in top-k order of
          bf16(y * rsqrt(mean(y^2) + eps) * scale_e) * w[t, k]   (fp32)
    -> bf16 routed partial -> owner's inbox; the shared-expert partial row
    (bf16, TP4 shard) goes to the owner's shared inbox.
    This is vLLM's _post_expert_finalize_loop_kernel with round_routes=True.

_ergo_boundary (one program an owned row, every rank):
    branch = bf16(sum of 4 routed partials); shared likewise (MoE layers)
    then vLLM's _residual_norm_kernel: branch = bf16(branch +
    bf16(shared / rms(shared) * shared_scale)); branch = rmsnorm(branch) *
    post_w; residual = bc * branch + rc * residual (fp32, owned rows);
    x = bf16(rmsnorm(residual) * next_w) -> row t of every rank's x buffer.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

SENT = gl.constexpr(-32768)  # bf16 -0.0 as int16


@gluon.jit
def _sanitize(v_bf16):
    bits = v_bf16.to(gl.int16, bitcast=True)
    return gl.where(bits == SENT, 0, bits)


@gluon.jit
def _pick_ptr(o, P0, P1, P2, P3):
    p = P0
    if o == 1:
        p = P1
    if o == 2:
        p = P2
    if o == 3:
        p = P3
    return p


# rows_per_rank is S / 4 (56 at c = 32): never let the compiler assume it is a multiple of 16
@gluon.jit(do_not_specialize=["rows_per_rank"])
def _ergo_moe_combine(
    Y,
    TileE,
    TokSlot,
    TopkW,
    EScale,
    SharedPart,
    Inbox0,
    Inbox1,
    Inbox2,
    Inbox3,
    SInbox0,
    SInbox1,
    SInbox2,
    SInbox3,
    rows_per_rank,
    eps,
    H: gl.constexpr,
    BLOCK_M: gl.constexpr,
    TOPK: gl.constexpr,
    HAS_SHARED: gl.constexpr,
    num_warps: gl.constexpr,
):
    t = gl.program_id(0)
    # Branch-free over the TOPK picks: one load of the slots, masked [TOPK, CH] loads of the local picks'
    # rows (remote picks are masked off: no traffic), one reduction for all TOPK norms, in two passes over
    # H in CH-column chunks (pass 2 rereads x from L2) to stay in registers. A per-pick loop with
    # `if slot >= 0` serialized TOPK chains of dependent loads and a block reduction each (MI455X
    # 2026-12-17: 16-17 us at S = 448). Each thread holds all TOPK picks of its columns.
    CH: gl.constexpr = 2048
    L2: gl.constexpr = gl.BlockedLayout([TOPK, CH // (32 * num_warps)], [1, 32], [1, num_warps], [1, 0])
    LK: gl.constexpr = gl.SliceLayout(1, L2)
    L: gl.constexpr = gl.SliceLayout(0, L2)
    offs = gl.arange(0, CH, layout=L)
    offs_k = gl.arange(0, TOPK, layout=LK)
    slot = gl.load(TokSlot + t * TOPK + offs_k)
    valid = slot >= 0
    e = gl.load(TileE + gl.where(valid, slot // BLOCK_M, 0), mask=valid, other=0).to(gl.int64)
    tw = gl.where(valid, gl.load(TopkW + t * TOPK + offs_k), 0.0)
    xrow = Y + gl.where(valid, slot, 0).to(gl.int64)[:, None] * H + offs[None, :]
    wrow = EScale + e[:, None] * H + offs[None, :]
    m2 = valid[:, None] & (offs[None, :] < CH)
    sq = gl.zeros([TOPK, CH], gl.float32, L2)
    for c in gl.static_range(H // CH):
        x = gl.load(xrow + c * CH, mask=m2, other=0.0).to(gl.float32)
        sq += x * x
    rstd = gl.rsqrt(gl.sum(sq, axis=1) / H + eps)
    o = t // rows_per_rank
    r = (t - o * rows_per_rank).to(gl.int64)
    dst = _pick_ptr(o, Inbox0, Inbox1, Inbox2, Inbox3)
    for c in gl.static_range(H // CH):
        x = gl.load(xrow + c * CH, mask=m2, other=0.0).to(gl.float32)
        w = gl.load(wrow + c * CH, mask=m2, other=0.0)
        y = (x * rstd[:, None] * w).to(gl.bfloat16).to(gl.float32)
        acc = gl.sum(y * tw[:, None], axis=0)
        gl.store(dst + r * H + c * CH + offs, _sanitize(acc.to(gl.bfloat16)))
    if HAS_SHARED:
        sdst = _pick_ptr(o, SInbox0, SInbox1, SInbox2, SInbox3)
        for c in gl.static_range(H // CH):
            sh = gl.load(SharedPart + t.to(gl.int64) * H + c * CH + offs)
            gl.store(sdst + r * H + c * CH + offs, _sanitize(sh))


@gluon.jit
def _poll_sum4(Inbox, r, rows_per_rank, H: gl.constexpr, L2: gl.constexpr):
    """Wait for the 4 partials of owned row r, reset them, return bf16(sum) as fp32."""
    src = gl.arange(0, 4, layout=gl.SliceLayout(1, L2))
    col = gl.arange(0, H, layout=gl.SliceLayout(0, L2))
    ptrs = Inbox + ((src.to(gl.int64) * rows_per_rank + r) * H)[:, None] + col[None, :]
    bits = gl.load(ptrs, cache_modifier=".cv", volatile=True)
    pending = gl.max(gl.max((bits == SENT).to(gl.int32), axis=1), axis=0)
    while pending != 0:
        bits = gl.load(ptrs, cache_modifier=".cv", volatile=True)
        pending = gl.max(gl.max((bits == SENT).to(gl.int32), axis=1), axis=0)
    gl.store(ptrs, gl.full([4, H], SENT, gl.int16, L2), cache_modifier=".wt")  # see the module docstring
    v = gl.sum(bits.to(gl.bfloat16, bitcast=True).to(gl.float32), axis=0)
    return v.to(gl.bfloat16).to(gl.float32)


@gluon.jit(do_not_specialize=["rows_per_rank", "my_rank"])
def _ergo_boundary(
    Inbox,
    SInbox,
    Residual,
    SharedScale,
    PostW,
    BranchC,
    ResidC,
    NextW,
    XG0,
    XG1,
    XG2,
    XG3,
    rows_per_rank,
    my_rank,
    eps,
    H: gl.constexpr,
    HAS_SHARED: gl.constexpr,
    num_warps: gl.constexpr,
    Capture=None,  # DSpark: bf16(residual) of the owned rows after this layer (layers 1, 16, 31, 46, 61)
):
    r = gl.program_id(0)
    t = (my_rank * rows_per_rank + r).to(gl.int64)
    L2: gl.constexpr = gl.BlockedLayout([1, H // (32 * num_warps)], [1, 32], [1, num_warps], [1, 0])
    L: gl.constexpr = gl.SliceLayout(0, L2)
    col = gl.arange(0, H, layout=L)
    branch = _poll_sum4(Inbox, r, rows_per_rank, H, L2)
    if HAS_SHARED:
        shared = _poll_sum4(SInbox, r, rows_per_rank, H, L2)
        rms = gl.sqrt(gl.sum(shared * shared, axis=0) / H + eps)
        shared = (shared / rms * gl.load(SharedScale + col)).to(gl.bfloat16).to(gl.float32)
        branch = (branch + shared).to(gl.bfloat16).to(gl.float32)
    rstd = gl.rsqrt(gl.sum(branch * branch, axis=0) / H + eps)
    branch = branch * rstd * gl.load(PostW + col)
    res_ptrs = Residual + r.to(gl.int64) * H + col
    residual = gl.load(BranchC + col) * branch + gl.load(ResidC + col) * gl.load(res_ptrs)
    gl.store(res_ptrs, residual)
    if Capture is not None:  # SGLang ergo.py: aux.append(res.to(compute_dtype)) after the layer
        gl.store(Capture + r.to(gl.int64) * H + col, residual.to(gl.bfloat16))
    rstd = gl.rsqrt(gl.sum(residual * residual, axis=0) / H + eps)
    x = _sanitize((residual * rstd * gl.load(NextW + col)).to(gl.bfloat16))
    gl.store(XG0 + t * H + col, x)
    gl.store(XG1 + t * H + col, x)
    gl.store(XG2 + t * H + col, x)
    gl.store(XG3 + t * H + col, x)


@gluon.jit(do_not_specialize=["rows_per_rank", "my_rank"])
def _ergo_embed(
    Tok,
    Emb,
    Residual,
    NextW,
    XG0,
    XG1,
    XG2,
    XG3,
    rows_per_rank,
    my_rank,
    eps,
    H: gl.constexpr,
    num_warps: gl.constexpr,
):
    """One program an owned row (rank o owns rows [o R, (o + 1) R)): residual = fp32 embedding row (HF/SGLang
    hold the table in fp32, no scaling), x = bf16(rmsnorm(residual) * attention_norm of layer 0) -> row t
    of every rank's x inbox (the all-gather, Lamport -0.0 sanitized), as _ergo_boundary's tail."""
    r = gl.program_id(0)
    t = (my_rank * rows_per_rank + r).to(gl.int64)
    L: gl.constexpr = gl.BlockedLayout([H // (32 * num_warps)], [32], [num_warps], [0])
    col = gl.arange(0, H, layout=L)
    tok = gl.load(Tok + t).to(gl.int64)
    residual = gl.load(Emb + tok * H + col).to(gl.float32)
    gl.store(Residual + r.to(gl.int64) * H + col, residual)
    rstd = gl.rsqrt(gl.sum(residual * residual, axis=0) / H + eps)
    x = _sanitize((residual * rstd * gl.load(NextW + col)).to(gl.bfloat16))
    gl.store(XG0 + t * H + col, x)
    gl.store(XG1 + t * H + col, x)
    gl.store(XG2 + t * H + col, x)
    gl.store(XG3 + t * H + col, x)
