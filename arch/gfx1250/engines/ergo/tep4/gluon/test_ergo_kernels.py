# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""On-device checks of the Ergo gfx1250 Gluon kernels (run on gfx1250 or under rocjitsu).

    python3 test_ergo_kernels.py [moe] [combine] [boundary] [attn]

Each check launches the Gluon kernel through Triton and compares it with a torch
reference of the vLLM Ergo math. Single GPU: every inbox / x-buffer pointer is
local and rows_per_rank = S, so rank 0 owns every row.
"""

import math
import sys

import paths  # noqa: F401  (sys.path, aiter stub)
import torch
from boundary import _ergo_boundary, _ergo_moe_combine
from moe_gemm import _ergo_moe_gemm

DEV = "cuda"
FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
    device=DEV,
)


# ------------------------------------------------------------------ MX helpers
def e8m0_to_f32(s):
    return torch.exp2(s.to(torch.float32) - 127.0)


def mxfp8_quant(v):
    """vLLM Ergo rule: scale = ceil_pow2(amax / 448) (code >= 1), e4m3 RNE."""
    r, c = v.shape
    g = v.view(r, c // 32, 32)
    amax = g.abs().amax(-1, keepdim=True)
    u = (amax / 448.0).view(torch.int32)
    e = (u >> 23) & 255
    e = torch.where(((u & 0x7FFFFF) != 0) & (e < 254), e + 1, e).clamp(min=1)
    q = (g * torch.exp2(127.0 - e.to(torch.float32))).to(torch.float8_e4m3fn)
    return q.view(r, c), e.view(r, c // 32).to(torch.uint8)


def mxfp8_dequant(q, s):
    r, c = q.shape
    return (q.to(torch.float32).view(r, c // 32, 32) * e8m0_to_f32(s).view(r, c // 32, 1)).view(r, c)


def fp4_dequant(wb, ws):
    """wb [.., N, K/2] uint8 (low nibble = even k), ws [.., N, K/32] e8m0."""
    lo = FP4_LUT[(wb & 0xF).long()]
    hi = FP4_LUT[(wb >> 4).long()]
    w = torch.stack([lo, hi], -1).flatten(-2)
    return w * e8m0_to_f32(ws).repeat_interleave(32, -1)


def shuffle_w(wb):
    """[E, N, K/2] -> the kernel's TDM view [E, N/16, K/2*16] (16x16 preshuffle)."""
    E, N, KB = wb.shape
    return wb.view(E, N // 16, 16, KB // 16, 16).permute(0, 1, 3, 2, 4).reshape(E, N // 16, KB * 16).contiguous()


def shuffle_ws(ws):
    """[E, N, K/32] -> the kernel's GFX1250_SCALE view [E, N/32, K/32*32] (n32k4)."""
    E, N, KS = ws.shape
    return ws.view(E, N // 32, 32, KS // 4, 4).permute(0, 1, 3, 2, 4).reshape(E, N // 32, KS * 32).contiguous()


# ------------------------------------------------------------------ routing
def make_routing(S, n_local, topk, block_m, gen):
    """Random top-k picks over 4 * n_local experts; tiles of this rank's local experts."""
    ids = torch.stack([torch.randperm(4 * n_local, generator=gen)[:topk] for _ in range(S)])
    tile_e, tile_tok, tok_slot = [], [], torch.full((S, topk), -1, dtype=torch.int32)
    for e in range(n_local):
        rows = [(t, k) for t in range(S) for k in range(topk) if ids[t, k] == e]
        for i in range(0, len(rows), block_m):
            chunk = rows[i : i + block_m]
            tile = len(tile_e)
            tile_e.append(e)
            toks = [t for t, _ in chunk] + [-1] * (block_m - len(chunk))
            tile_tok += toks
            for r, (t, k) in enumerate(chunk):
                tok_slot[t, k] = tile * block_m + r
    n_tiles = len(tile_e)
    return ids, n_tiles, tile_e, tile_tok, tok_slot


def check(name, got, ref, atol, rtol):
    err = (got - ref).abs()
    bad = err > atol + rtol * ref.abs()
    ok = not bool(bad.any())
    print(f"{'PASS' if ok else 'FAIL'} {name}: max_abs={err.max().item():.4g} bad={int(bad.sum())}/{bad.numel()}")
    return ok


# ------------------------------------------------------------------ tests
def test_moe(block_m=16, block_n=128, block_k=512, nbuf=2, S=64, n_local=8, H=8192, I=4096):
    gen = torch.Generator().manual_seed(0)
    _, n_tiles, tile_e, tile_tok, tok_slot = make_routing(S, n_local, 8, block_m, gen)
    max_tiles = n_tiles + 3
    x = torch.randn(S, H, device=DEV) * 2.0
    xq, xs = mxfp8_quant(x)
    wu = torch.randint(0, 256, (n_local, I, H // 2), dtype=torch.uint8, device=DEV)
    wus = torch.randint(118, 124, (n_local, I, H // 32), dtype=torch.uint8, device=DEV)
    wd = torch.randint(0, 256, (n_local, H, I // 2), dtype=torch.uint8, device=DEV)
    wds = torch.randint(118, 124, (n_local, H, I // 32), dtype=torch.uint8, device=DEV)
    t_e = torch.tensor(tile_e + [-1] * 3, dtype=torch.int32, device=DEV)
    t_tok = torch.tensor(tile_tok + [-1] * (3 * block_m), dtype=torch.int32, device=DEV)
    meta = torch.tensor([n_tiles, 0, 0, 0], dtype=torch.int32, device=DEV)
    inter = torch.zeros(max_tiles * block_m, I, dtype=torch.float8_e4m3fn, device=DEV)
    inter_s = torch.zeros(max_tiles * block_m, I // 32, dtype=torch.uint8, device=DEV)
    y = torch.zeros(max_tiles * block_m, H, dtype=torch.bfloat16, device=DEV)

    _ergo_moe_gemm[(max_tiles * (I // block_n),)](
        inter,
        inter_s,
        xq,
        xs,
        shuffle_w(wu),
        shuffle_ws(wus),
        t_e,
        t_tok,
        meta,
        max_tiles,
        S,
        N=I,
        K=H,
        GATHER=True,
        RELU2_MX_OUT=True,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        NUM_BUFFERS=nbuf,
        num_warps=4,
    )
    _ergo_moe_gemm[(max_tiles * (H // block_n),)](
        y,
        None,
        inter,
        inter_s,
        shuffle_w(wd),
        shuffle_ws(wds),
        t_e,
        t_tok,
        meta,
        max_tiles,
        S,
        N=H,
        K=I,
        GATHER=False,
        RELU2_MX_OUT=False,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        NUM_BUFFERS=nbuf,
        num_warps=4,
    )
    torch.cuda.synchronize()

    xd = mxfp8_dequant(xq, xs)
    ok = True
    for tile in range(n_tiles):
        e = tile_e[tile]
        toks = [t for t in tile_tok[tile * block_m : (tile + 1) * block_m] if t >= 0]
        rows = slice(tile * block_m, tile * block_m + len(toks))
        h = xd[toks] @ fp4_dequant(wu[e], wus[e]).T
        a = torch.relu(h) ** 2
        aq, asc = mxfp8_quant(a)
        ok &= check(
            f"up tile {tile} (e{e}, {len(toks)} rows)",
            mxfp8_dequant(inter[rows], inter_s[rows]),
            mxfp8_dequant(aq, asc),
            atol=1e-6,
            rtol=0.07,
        )
        yr = mxfp8_dequant(inter[rows], inter_s[rows]) @ fp4_dequant(wd[e], wds[e]).T
        ok &= check(f"down tile {tile}", y[rows].float(), yr.to(torch.bfloat16).float(), atol=1e-3, rtol=0.02)
        if not ok:
            break
    return ok, (y, t_e, tok_slot.to(DEV), n_local, block_m)


def test_combine(state, S=64, H=8192, eps=1e-12):
    y, t_e, tok_slot, n_local, block_m = state
    topk_w = torch.rand(S, 8, device=DEV) * 0.5
    escale = torch.rand(n_local, H, device=DEV) + 0.5
    shared = torch.randn(S, H, device=DEV).to(torch.bfloat16)
    inbox = torch.full((S, H), -32768, dtype=torch.int16, device=DEV)
    sinbox = torch.full((S, H), -32768, dtype=torch.int16, device=DEV)
    _ergo_moe_combine[(S,)](
        y,
        t_e,
        tok_slot,
        topk_w,
        escale,
        shared,
        inbox,
        inbox,
        inbox,
        inbox,
        sinbox,
        sinbox,
        sinbox,
        sinbox,
        S,
        eps,
        H=H,
        BLOCK_M=block_m,
        TOPK=8,
        HAS_SHARED=True,
        num_warps=8,
    )
    torch.cuda.synchronize()
    ref = torch.zeros(S, H, device=DEV)
    for t in range(S):
        for k in range(8):
            s = int(tok_slot[t, k])
            if s < 0:
                continue
            xr = y[s].float()
            yr = xr * torch.rsqrt((xr * xr).sum() / H + eps) * escale[int(t_e[s // block_m])]
            ref[t] += yr.to(torch.bfloat16).float() * topk_w[t, k]
    ok = check(
        "combine routed", inbox.view(torch.bfloat16).float(), ref.to(torch.bfloat16).float(), atol=1e-2, rtol=0.02
    )
    ok &= check("combine shared push", sinbox.view(torch.bfloat16).float(), shared.float(), atol=0, rtol=0)
    ok &= bool((inbox != -32768).all())
    return ok


def test_boundary(S=32, H=8192, eps=1e-12, has_shared=True):
    gen = torch.Generator(device=DEV).manual_seed(1)
    parts = (torch.randn(4, S, H, device=DEV, generator=gen)).to(torch.bfloat16)
    sparts = (torch.randn(4, S, H, device=DEV, generator=gen)).to(torch.bfloat16)
    inbox = parts.view(torch.int16).clone()
    sinbox = sparts.view(torch.int16).clone()
    res = torch.randn(S, H, device=DEV, generator=gen)
    res0 = res.clone()
    w = [torch.rand(H, device=DEV, generator=gen) + 0.5 for _ in range(5)]
    xg = torch.full((S, H), -32768, dtype=torch.int16, device=DEV)
    _ergo_boundary[(S,)](
        inbox,
        sinbox if has_shared else None,
        res,
        w[0] if has_shared else None,
        w[1],
        w[2],
        w[3],
        w[4],
        xg,
        xg,
        xg,
        xg,
        S,
        0,
        eps,
        H=H,
        HAS_SHARED=has_shared,
        num_warps=16,
    )
    torch.cuda.synchronize()
    branch = parts.float().sum(0).to(torch.bfloat16).float()
    if has_shared:
        sh = sparts.float().sum(0).to(torch.bfloat16).float()
        sh = (sh / torch.sqrt((sh * sh).mean(-1, keepdim=True) + eps) * w[0]).to(torch.bfloat16).float()
        branch = (branch + sh).to(torch.bfloat16).float()
    branch = branch * torch.rsqrt((branch * branch).mean(-1, keepdim=True) + eps) * w[1]
    rr = w[2] * branch + w[3] * res0
    xr = (rr * torch.rsqrt((rr * rr).mean(-1, keepdim=True) + eps) * w[4]).to(torch.bfloat16)
    ok = check("boundary residual", res, rr, atol=1e-4, rtol=1e-4)
    ok &= check("boundary next input", xg.view(torch.bfloat16).float(), xr.float(), atol=1e-2, rtol=0.01)
    ok &= bool((inbox == -32768).all()) and (not has_shared or bool((sinbox == -32768).all()))
    print(f"{'PASS' if ok else 'FAIL'} boundary inbox reset to sentinel")
    return ok


def test_attn_worklist(page=128, nseq=8, ctx=(3000, 9000), nseg=64):
    """The work-list fork must match its own 3-D grid path (aiter's stock kernel) bitwise."""
    import aiter.ops.triton.utils._triton.arch_info as ai

    ai._CACHED_ARCH = "gfx1250"
    from attn_verify import _unified_attention_gluon_kernel_3d as K3

    HQ, HK, D, Q = 16, 2, 128, 7
    gen = torch.Generator().manual_seed(2)
    lens = torch.randint(ctx[0], ctx[1], (nseq,), generator=gen).to(torch.int32)
    nblk_seq = int((lens.max() + page - 1) // page)
    nb = nseq * nblk_seq
    kc = (torch.randn(nb, HK, D // 16, page, 16, device=DEV) * 0.5).to(torch.float8_e4m3fn)
    vc = (torch.randn(nb, HK, page // 16, D, 16, device=DEV) * 0.5).to(torch.float8_e4m3fn)
    bt = torch.randperm(nb, generator=gen).view(nseq, nblk_seq).to(torch.int32).to(DEV)
    q = torch.randn(nseq * Q, HQ, D, device=DEV).to(torch.bfloat16)
    seq_lens = lens.to(DEV)
    cu = torch.arange(0, nseq + 1, dtype=torch.int32, device=DEV) * Q
    tiles = (lens + page - 1) // page
    segm_tiles = int(max(16, math.ceil(int(tiles.max()) / nseg)))
    work = [
        qb | (h << 16) | (s << 20)
        for qb in range(nseq)
        for h in range(HK)
        for s in range(math.ceil(int(tiles[qb]) / segm_tiles))
    ]
    outs = []
    for use_wl in (False, True):
        so = torch.zeros(nseq * Q, HQ, nseg, D, device=DEV)
        sm = torch.full((nseq * Q, HQ, nseg), float("-inf"), device=DEV)
        se = torch.zeros(nseq * Q, HQ, nseg, device=DEV)
        st = torch.tensor([segm_tiles], dtype=torch.int32, device=DEV)
        one = torch.ones(1, device=DEV)
        grid = (len(work),) if use_wl else (nseq, HK, nseg)
        K3[grid](
            so,
            sm,
            se,
            q,
            None,
            kc,
            vc,
            None,
            bt,
            seq_lens,
            None,
            None,
            None,
            one,
            one,
            None,
            st,
            0.0,
            nseq,
            nb,
            q.stride(0),
            q.stride(1),
            0,
            0,
            0,
            False,
            False,
            False,
            False,
            0,
            kc.stride(0),
            kc.stride(1),
            kc.stride(2),
            kc.stride(3),
            vc.stride(0),
            vc.stride(1),
            vc.stride(2),
            vc.stride(3),
            bt.stride(0),
            nblk_seq,
            cu,
            SCALE=1.0 / math.sqrt(D),
            NUM_QUERY_HEADS=HQ,
            NUM_KV_HEADS=HK,
            BLOCK_SIZE=page,
            TILE_SIZE=page,
            HEAD_SIZE=D,
            BLOCK_Q=8,
            BLOCK_M=64,
            NUM_SEGMENTS_PER_SEQ=nseg,
            WARP_SIZE=32,
            num_warps=4,
            waves_per_eu=1,
            num_stages=2,
            SPEC_DECODE=True,
            SEQLEN_Q=Q,
            SHUFFLED_KV_CACHE=True,
            K_WIDTH=16,
            QUERY_DTYPE="bf16",
            KV_CACHE_DTYPE="fp8",
            WORK_LIST=torch.tensor(work, dtype=torch.int32, device=DEV) if use_wl else None,
        )
        torch.cuda.synchronize()
        outs.append((so, sm, se))
    ok = all(torch.equal(a, b) for a, b in zip(outs[0], outs[1]))
    print(
        f"{'PASS' if ok else 'FAIL'} attn work list == 3-D grid ({len(work)} work items vs {nseq * HK * nseg} programs)"
    )
    return ok


if __name__ == "__main__":
    want = set(sys.argv[1:]) or {"moe", "combine", "boundary", "attn"}
    results = {}
    state = None
    if want & {"moe", "combine"}:
        results["moe"], state = test_moe()
    if "combine" in want:
        results["combine"] = test_combine(state)
    if "boundary" in want:
        results["boundary"] = test_boundary() and test_boundary(has_shared=False)
    if "attn" in want:
        results["attn"] = test_attn_worklist()
    print("SUMMARY", results)
    sys.exit(0 if all(results.values()) else 1)
