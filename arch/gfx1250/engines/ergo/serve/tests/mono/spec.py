# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""spec.py: builds CPU-emulator (krun) specs for monokernel images, fills boxes from ref.py and reads them back.
CPU only. Formats: DESIGN.md 2 (kernarg, layer descriptor), 7.1 (boxes), 7.2 (empty mark 0xFFFFFFFF), 8 (units).

    import spec, ref
    m = spec.Mono(workdir, M=7, ngpu=1)                  # ngpu=4 when phases exchange between GPUs
    m.put("SPP", spp)                                    # logical arrays, exactly as ref.py returns them; g=None: all GPUs
    r = m.run(image, phases=(9, 9), dump=["MID"])        # kernarg cut = phases; raises on emulator failure / mono_err
    got = r.get("MID")                                   # logical array of GPU 0, rows < M
    r.untouched("MID")                                   # True: no word of a row >= M was written
    spec.check("MID", spec.f(got), spec.f(want), rel=0.02, abs_=1e-3)
    m.waitcheck(image)                                   # second pass of the same spec through waitcheck.py (--lds-flags)

Everything in the slab and the inboxes starts as 0xFF (empty). put(..., nan=True) fills the rows >= M of that box with NaN.
Weights: m.weights(ref.rand_weights()), m.experts(ref.Experts(), ids). KV: kv = m.kv(ref.rand_kv(reqs, is_glob))
returns what the kernel will see (use that in ref.p3_attn). build(phases) makes an image with mono.build.
Environment: MONO_EXP (folder with probes/emu.sh, emu/rjkrun.py, tools/waitcheck.py; default: found next to the worktree),
EMU_TMP (emulator state folder, must be below the folder the emulator's guard allows), THR (default 12)."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SERVE = HERE.parents[1]
sys.path.insert(0, str(HERE))
import ref

MIB = 1 << 20


def _exp():
    if os.environ.get("MONO_EXP"):
        return Path(os.environ["MONO_EXP"])
    for p in HERE.parents:
        if (p / "exp" / "mono" / "probes" / "emu.sh").exists():
            return p / "exp" / "mono"
    raise RuntimeError("set MONO_EXP to the folder that holds probes/emu.sh")


F32, BF, U8, U32 = np.float32, np.uint16, np.uint8, np.uint32
# name: (offset in the slab, shape in memory order, dtype)
BOXES = {
    "QPP": (0x00000000, (20, 64, 16, 128), F32),
    "QH": (0x00A00000, (8, 64, 16, 128), BF),
    "KVN": (0x00C00000, (64, 4, 128), BF),
    "OP": (0x00C10000, (8, 16, 256, 128), BF),
    "ML": (0x01410000, (8, 16, 256, 2), F32),
    "ATT": (0x01450000, (8, 4, 128, 16, 16), BF),  # [copy][tile][block of 16 columns][16 rows][16]
    "XQ": (0x01650000, (4, 512, 16, 16), BF),
    "XF": (0x01750000, (4, 512, 16, 16), BF),
    "XF8": (0x01850000, (16, 64, 640), U8),
    "LOGP": (0x018F0000, (64, 16, 16, 16), F32),
    "SPP": (0x019F0000, (64, 16, 16, 128), F32),
    "MID": (0x021F0000, (8, 4, 128, 16, 16), BF),
    "T8": (0x023F0000, (2, 8, 64, 16), U32),  # f32 w[8], u32 e[8]
    "UPP": (0x02400000, (64, 8, 32, 16, 128), BF),
    "INTER": (0x06400000, (64, 8, 8, 768), U8),  # codes 512, live 32 x u32, scales 16, pad
    "DPP": (0x06700000, (64, 8, 256, 8, 32), F32),
    "SSQ": (0x0E700000, (8, 64, 8, 256), F32),
    "END": (0x0EB00000, (8, 64, 32), U32),  # [copy][row], 128 B
}
SLAB = 0x0EB10000
INBOX = (3, 2, 4, 256, 8, 8, 32)  # [kind][parity][source][stripe][row group][8 rows][32] BF16
KINDS = {"AR1": 0, "AR2a": 1, "AR2b": 2}
LDS, KARG = 327680, 256
KA = dict(  # noqa: C408
    layer_tab=0x00,
    units=0x08,
    L0=0x10,
    L1=0x14,
    M=0x18,
    M_prev=0x1C,
    seq=0x20,
    rank=0x24,
    flags=0x28,
    cut=0x2C,
    bound=0x30,
    sleep=0x34,
    mono_err=0x38,
    mono_dbg=0x40,
    ws=0x48,
    inbox=0x50,
    x_hidden=0x70,
    x_bf16=0x78,
    bt_full=0x80,
    bt_swa=0x88,
    tok_meta=0x90,
    max_pages_req=0x98,
    nreq=0x9C,
    taps=0xA0,
    stamps=0xA8,
)
LTAB = dict(  # noqa: C408
    wqkv=0x00,
    wo=0x08,
    q_norm=0x10,
    k_norm=0x18,
    K=0x20,
    V=0x28,
    Ks=0x30,
    Vs=0x38,
    post_attn_norm=0x40,
    attn_res_bc=0x48,
    attn_res_rc=0x50,
    ffn_norm=0x58,
    gate=0x60,
    router_bias=0x68,
    shared_up=0x70,
    shared_dn=0x78,
    exp_up_w=0x80,
    exp_up_s=0x88,
    exp_dn_w=0x90,
    exp_dn_s=0x98,
    exp_out_norm=0xA0,
    shared_out_norm=0xA8,
    post_ffn_norm=0xB0,
    ffn_res_bc=0xB8,
    ffn_res_rc=0xC0,
    next_norm=0xC8,
    is_glob=0xD0,
)


def _frame():
    """addresses from the generator's boxes.py (the authority); the copies above are used while it cannot be imported"""
    global SLAB, KA, LTAB
    sys.path.insert(0, str(SERVE / "kernels" / "gen"))
    try:
        from mono import boxes as B
    except Exception as e:  # the package is missing or does not import  # noqa: BLE001
        print(f"spec.py: mono/boxes.py not used ({type(e).__name__}: {e})", file=sys.stderr)
        return False
    for n, (off, shape, dt) in list(BOXES.items()):
        b = B.BOX[n]
        assert b.size == int(np.prod(shape)) * np.dtype(dt).itemsize, (
            f"box {n}: {b.size} bytes in boxes.py, spec.py packs another shape"
        )
        BOXES[n] = (b.at, shape, dt)
    assert B.INBOX_SIZE >= int(np.prod(INBOX)) * 2 and all(
        B.BOX[n].at == i * (B.INBOX_SIZE // 3) for n, i in KINDS.items()
    )
    SLAB, KA, LTAB = max(B.WS_SIZE, SLAB), dict(B.KARG), dict(B.LTAB)
    return True


NORMS_A = ("q_norm", "k_norm")


def boxbytes(n):
    off, shape, dt = BOXES[n]  # noqa: RUF059
    return int(np.prod(shape)) * np.dtype(dt).itemsize


def empty(shape, dt):
    return np.full(int(np.prod(shape)) * np.dtype(dt).itemsize, 0xFF, U8).view(dt).reshape(shape)


def nanfill(a):
    """NaN that is not the empty mark"""
    if a.dtype == F32:
        a[...] = np.nan
    elif a.dtype == BF:
        a[...] = 0x7FC0
    elif a.dtype == U8:
        a[...] = 0x7F
    else:
        a[...] = 0x7FC00000


def f(x):
    """BF16 codes -> f32"""
    return ref.unbf(x)


def check(name, got, want, rel=0.0, abs_=0.0, show=True):
    """|got - want| <= abs_ + rel * |want|, NaN in got is an error. -> True when it holds; prints the worst element"""
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    assert got.shape == want.shape, (name, got.shape, want.shape)
    with np.errstate(invalid="ignore"):
        d = np.abs(got - want) - (abs_ + rel * np.abs(want))
    d = np.where(got == want, -1, d)
    d = np.where(np.isnan(d), np.inf, d)
    ok = bool((d <= 0).all()) if d.size else True
    if show:
        msg = f"{'ok  ' if ok else 'FAIL'} {name}: {d.size} values"
        if not ok:
            i = np.unravel_index(int(np.argmax(d)), d.shape)
            msg += f", {int((d > 0).sum())} wrong, worst at {tuple(int(v) for v in i)}: got {got[i]:.6g} want {want[i]:.6g}"
        print(msg)
    return ok


def build(phases=(1, 14), out=None, nrb=1, workdir=".", extra=()):
    """python3 -m mono.build -> image path (runs only if the frame package exists)"""
    out = Path(out or Path(workdir) / f"mono_{phases[0]}_{phases[1]}_t{nrb}.bin").resolve()
    cmd = [
        sys.executable,
        "-m",
        "mono.build",
        "--nrb",
        str(nrb),
        "--out",
        str(out),
        "--phases",
        f"{phases[0]}-{phases[1]}",
        *extra,
    ]
    subprocess.run(cmd, cwd=SERVE / "kernels" / "gen", check=True)
    return out


FRAME = _frame()


class Mono:
    def __init__(
        s,
        workdir,
        M=7,
        ngpu=1,
        reqs=None,
        il=2,
        is_glob=False,
        seq=0,
        M_prev=0,
        flags=2 | 4,
        bound=0,
        sleep=0,
        ranks=None,
        kv_positions=None,
    ):
        s.dir = Path(workdir).resolve()
        s.dir.mkdir(parents=True, exist_ok=True)
        s.M, s.ngpu, s.il, s.is_glob, s.seq, s.M_prev, s.flags, s.bound, s.sleep = (
            M,
            ngpu,
            il,
            is_glob,
            seq,
            M_prev,
            flags,
            bound,
            sleep,
        )
        s.ranks = list(ranks) if ranks is not None else list(range(ngpu))
        if reqs is None:  # default: one request per 8 rows, 1000 tokens
            reqs = [(1000, min(8, M - i)) for i in range(0, M, 8)]
        assert sum(n for _, n in reqs) == M and all(1 <= n <= 8 for _, n in reqs)
        s.reqs = reqs
        s.pos = np.concatenate([p + np.arange(n) for p, n in reqs])
        s.slot = np.concatenate([np.full(n, i) for i, (_, n) in enumerate(reqs)])
        s.units = ref.plan(reqs, is_glob)
        s.boxes = [dict() for _ in range(ngpu)]  # name -> memory-shape array  # noqa: C408
        s.inbox = [None] * 4
        s.files, s.wfiles, s.expert = {}, [dict() for _ in range(ngpu)], [dict() for _ in range(ngpu)]  # noqa: C408
        s.xb = [None] * ngpu
        s.xh = [None] * ngpu
        s.kvdata = None
        s.kv_pages = None
        s.bt_missing = ()  # (slot, page) pairs without a page
        s.n = 0

    def _gs(s, g):
        return range(s.ngpu) if g is None else [g]

    def _file(s, name, arr):
        p = s.dir / f"{name}.in"
        np.ascontiguousarray(arr).tofile(p)
        return str(p)

    # ------------------------------------------------------------ boxes (inputs)
    def box(s, name, g=0):
        """memory-shape array of an input box of GPU g (0xFF = empty until written); written into the slab before the run"""
        if name not in s.boxes[g]:
            _, shape, dt = BOXES[name]
            s.boxes[g][name] = empty(shape, dt)
        return s.boxes[g][name]

    def put(s, name, v, g=None, nan=False, parity=None):
        """v: logical array as ref.py returns it (rows 0..M-1). Names: the boxes, x_bf16, x_hidden, AR1, AR2a, AR2b."""
        if name in KINDS:
            return s.put_inbox(name, v, g, nan)
        if name == "x_bf16":
            for k in s._gs(g):
                s.xb[k] = (np.asarray(v, BF), nan)
            return
        if name == "x_hidden":
            for k in s._gs(g):
                s.xh[k] = (np.asarray(v, F32), nan)
            return
        M = s.M
        for k in s._gs(g):
            a = s.box(name, k)
            if nan:
                t = a.copy()
                nanfill(t)
                a[s._rowsel(name, slice(M, None))] = t[s._rowsel(name, slice(M, None))]
            if name == "QPP":
                a[:, :M] = v
            elif name in ("QH", "MID", "ATT", "XQ", "XF"):
                if name == "QH":
                    a[:, :M] = v
                else:
                    cols = np.asarray(v).shape[1]
                    t = a if name in ("XQ", "XF") else a[0]
                    for r in range(M):
                        t[r // 16, : cols // 16, r % 16] = np.asarray(v[r]).reshape(cols // 16, 16)
                    if name in ("ATT", "MID"):
                        a[1:] = a[0]
            elif name == "XF8":
                q, sc = v  # codes [M, 8192], scales [M, 256]
                for h in range(16):
                    a[h, :M, :512] = q[:, 512 * h : 512 * h + 512]
                    a[h, :M, 512:528] = sc[:, 16 * h : 16 * h + 16]
                    a[h, :M, 528:] = 0
            elif name == "LOGP":
                a[:M] = np.asarray(v).reshape(M, 16, 16, 16)
            elif name in ("KVN", "SPP"):
                a[:M] = v
            elif name in ("OP", "ML"):
                a[...] = v
            elif name == "T8":  # v = (weights [M, 8], ids [M, 8]); parity of seq unless given
                w, ids = v
                p = s.seq & 1 if parity is None else parity
                a[p, :, : len(w), :8] = np.asarray(w, F32).view(U32)
                a[p, :, : len(w), 8:] = ids
            elif name == "UPP":
                for (r, q), u in v.items():
                    a[r, q] = u
            elif name == "INTER":  # v = {(row, q): (codes 4096, scales 128, live 256)}
                for (r, q), (c, sc, live) in v.items():
                    for kp in range(8):
                        a[r, q, kp, :512] = c[512 * kp : 512 * kp + 512]
                        a[r, q, kp, 512:640] = np.ascontiguousarray(live[32 * kp : 32 * kp + 32], U32).view(U8)
                        a[r, q, kp, 640:656] = sc[16 * kp : 16 * kp + 16]
                        a[r, q, kp, 656:] = 0
            elif name == "SSQ":
                for (r, q), x in v.items():
                    a[:, r, q] = x
            else:
                raise KeyError(f"put: no packer for {name}")

    def _rowsel(s, name, rows):
        axis = {"QPP": 1, "QH": 1, "XF8": 1, "T8": 2, "SSQ": 1}.get(name, 0)
        if name in ("ATT", "MID"):  # whole tiles only past M's tile
            return (slice(None), slice((s.M + 15) // 16, None))
        if name in ("XQ", "XF"):
            return (slice((s.M + 15) // 16, None),)
        if name in ("OP", "ML"):
            return (slice(0, 0),)
        return (slice(None),) * axis + (rows,)

    def put_inbox(s, kind, parts, g=None, nan=False):
        """parts: 4 source partials [M, 8192] BF16 codes, the same for the inbox of every GPU in g"""
        parity = s.seq & 1
        for k in range(4) if g is None else [g]:
            a = s._inbox(k)[KINDS[kind], parity]
            for src, p in enumerate(parts):
                for r in range(64 if nan else s.M):
                    a[src, :, r // 8, r % 8] = 0x7FC0 if r >= s.M else np.asarray(p[r]).reshape(256, 32)

    def _inbox(s, k):
        if s.inbox[k] is None:
            s.inbox[k] = empty(INBOX, BF)
        return s.inbox[k]

    # ------------------------------------------------------------ weights and KV
    def weights(s, W, g=None):
        """W: dict of ref.rand_weights() (GPU g or all)"""
        for name, v in W.items():
            for k in s._gs(g):
                key = (name, id(v))
                if key not in s.files:
                    s.files[key] = (s._file(f"w_{name}_{len(s.files)}", v), v.nbytes, v)
                s.wfiles[k][name] = s.files[key]

    def experts(s, ex, ids, g=None):
        """make the matrices of the local experts `ids` (0..63) of GPU g present; ex: ref.Experts (or one per GPU)"""
        for k in s._gs(g):
            x = ex[k] if isinstance(ex, (list, tuple)) else ex
            for e in ids:
                s.expert[k][int(e)] = x
            s.wfiles[k]["exp_out_norm"] = (s._file(f"outnorm{k}", x.out_norm), x.out_norm.nbytes, x.out_norm)

    def _expert_files(s, x, e):
        key = ("exp", id(x), e)
        if key not in s.files:
            w = x.get(e)
            out = {}
            for side, N, K in (("up", 4096, 8192), ("dn", 8192, 4096)):
                c, sc = w[side], w[side + "s"]
                packed = (c[:, 0::2] | (c[:, 1::2] << 4)).astype(U8)  # [N, K/2]
                codes = packed.reshape(N // 16, 16, K // 32, 16).transpose(0, 2, 1, 3)  # [n][c][16 rows][16 B]
                scales = sc.reshape(N // 32, 32, K // 128, 4).transpose(0, 2, 1, 3)  # [np][kq][32 rows][4 B]
                out[side + "_w"] = s._file(f"x{len(s.files)}_{e}_{side}w", codes)
                out[side + "_s"] = s._file(f"x{len(s.files)}_{e}_{side}s", scales)
            s.files[key] = out
        return s.files[key]

    def kv(s, kvlist):
        """kvlist: per slot (K, V) f32 [pos, 2, 128] (ref.rand_kv) -> the same in the values the kernel dequantizes to"""
        out = []
        s.kvdata = []
        for K, V in kvlist:
            enc, eff = [], []
            for v in (K, V):
                if s.is_glob:
                    c, sc = ref.fp8_row(v)
                    enc.append((c, sc))
                    eff.append(ref.unbf(ref.bf(ref.E4M3[c] * sc[..., None])).astype(F32))
                else:
                    c = ref.bf(v)
                    enc.append((c, None))
                    eff.append(ref.unbf(c).astype(F32))
            s.kvdata.append(enc)
            out.append(tuple(eff))
        return out

    def _kv_planes(s):
        maxpos = max(p + n for p, n in s.reqs)
        mpr = (maxpos + 15) // 16 + 2
        npages = [(p + n + 15) // 16 for p, n in s.reqs]
        total = sum(npages) + 4
        perm = np.random.default_rng(11).permutation(total)
        bt = np.full((64, mpr), 0xFFFFFFFF, U32)
        it = iter(perm)
        for slot, n in enumerate(npages):
            for pg in range(n):
                page = next(it)
                if (slot, pg) not in s.bt_missing:
                    bt[slot, pg] = page
        elem = U8 if s.is_glob else BF
        K = np.zeros((total, 16, 2, 128), elem)
        V = np.zeros_like(K)
        Ks = np.ones((total, 2, 16), F32)
        Vs = Ks.copy()
        if s.kvdata:
            for slot, ((pos, _), enc) in enumerate(zip(s.reqs, s.kvdata)):
                for pg in range((pos + 15) // 16):
                    page = bt[slot, pg]
                    if page == 0xFFFFFFFF:
                        continue
                    a, b = pg * 16, min(pos, pg * 16 + 16)
                    for (c, sc), P, S in zip(enc, (K, V), (Ks, Vs)):
                        P[page, : b - a] = c[a:b]
                        if sc is not None:
                            S[page, :, : b - a] = sc[a:b].T
        s.kv_pages = dict(bt=bt, K=K, V=V, Ks=Ks, Vs=Vs, mpr=mpr)  # noqa: C408
        return s.kv_pages

    # ------------------------------------------------------------ the spec
    def _spec(s, image, phases, dump, L, outdir):
        M = s.M
        lines = [f"gpus {s.ngpu}"]
        kv = s._kv_planes()
        units = np.zeros((2, 256, 16), U8)
        for u, d in enumerate(s.units):
            rec = units[int(s.is_glob), u]
            rec[:4] = [d["slot"], d["rows"], d["first"], d["last"]]
            rec[4:16] = np.array([d["page0"], d["pages"], d["pos"]], U32).view(U8)
        tok = np.zeros(64, np.uint64)
        tok[:M] = s.pos.astype(np.uint64) | (s.slot.astype(np.uint64) << np.uint64(32))
        unitsf, tokf = s._file("units", units), s._file("tok", tok)

        def buf(kind, name, size, init="fill 0", data=None, at=0):
            lines.append(f"{kind} {name} {size} {init}")
            if data is not None:
                lines.append(f"loadat {name} {at} {data}")

        lines.append("on 0")
        buf("bufp2p", "err", 4096)
        buf("bufp2p", "dbg", 4 * 256 * 16 * 16)
        # inboxes: inbox d of the kernarg lives on GPU d (all on GPU 0 when there is one GPU)
        for d in range(4):
            lines.append(f"on {d if s.ngpu == 4 else 0}")
            buf("bufp2p", f"in{d}", int(np.prod(INBOX)) * 2, "fill 0xff")
            if s.inbox[d] is not None:
                lines.append(f"loadat in{d} 0 {s._file(f'inbox{d}', s.inbox[d])}")
        for g in range(s.ngpu):
            lines.append(f"on {g}")
            buf("buf", f"ws{g}", SLAB, "fill 0xff")
            for name, a in s.boxes[g].items():
                lines.append(f"loadat ws{g} {BOXES[name][0]} {s._file(f'ws{g}_{name}', a)}")
            x = empty((64, 8192), BF)
            h = empty((64, 8192), F32)
            for arr, src in ((x, s.xb[g]), (h, s.xh[g])):
                if src is not None:
                    if src[1]:
                        nanfill(arr)
                    arr[:M] = src[0][:M]
            buf("buf", f"xb{g}", x.nbytes, "fill 0xff", s._file(f"xb{g}", x))
            buf("buf", f"xh{g}", h.nbytes, "fill 0xff", s._file(f"xh{g}", h))
            W = s.wfiles[g]
            sizes = dict(  # noqa: C408
                wqkv=2560 * 8192 * 2,
                wo=8192 * 2048 * 2,
                gate=256 * 8192 * 2,
                router_bias=1024,
                shared_up=2048 * 8192 * 2,
                shared_dn=8192 * 2048 * 2,
                q_norm=512,
                k_norm=512,
                exp_out_norm=64 * 8192 * 4,
            )
            for n in (
                "wqkv",
                "wo",
                "gate",
                "router_bias",
                "shared_up",
                "shared_dn",
                "q_norm",
                "k_norm",
                "post_attn_norm",
                "attn_res_bc",
                "attn_res_rc",
                "ffn_norm",
                "shared_out_norm",
                "post_ffn_norm",
                "ffn_res_bc",
                "ffn_res_rc",
                "next_norm",
                "exp_out_norm",
            ):
                size = sizes.get(n, 32768)
                buf("buf", f"{n}{g}", size, "none" if size > MIB else "fill 0", W[n][0] if n in W else None)
                if n not in W and size > MIB:
                    lines[-1] = f"buf {n}{g} {size} fill 0"
            nexp = max(s.expert[g], default=-1) + 1
            for n, size in (("up_w", 16 * MIB), ("up_s", MIB), ("dn_w", 16 * MIB), ("dn_s", MIB)):
                buf("buf", f"{n}{g}", size * max(nexp, 1), "none")
                for e, x_ in sorted(s.expert[g].items()):
                    lines.append(f"loadat {n}{g} {e * size} {s._expert_files(x_, e)[n]}")
            for n in ("K", "V", "Ks", "Vs", "bt"):
                buf("buf", f"{n}{g}", kv[n].nbytes, "fill 0", s._file(f"kv_{n}", kv[n]))
            buf("buf", f"tok{g}", tok.nbytes, "fill 0", tokf)
            buf("buf", f"units{g}", units.nbytes, "fill 0", unitsf)
            buf("buf", f"taps{g}", 64 * 81920)
            # layer table: DESIGN.md section 2, the same descriptor at every layer number
            tap = {1: 0, 16: 1, 31: 2, 46: 3, 61: 4}
            desc = []  # (offset in the table, buffer)
            for il in L:
                o = il * 256
                ptrs = {
                    n.replace("exp_up", "up").replace("exp_dn", "dn"): off
                    for n, off in LTAB.items()
                    if n not in ("is_glob", "il", "tap", "w2_layout")
                }
                desc += [(o + off, f"{n}{g}") for n, off in ptrs.items()]
            lines.append(f"buf ltab{g} {64 * 256} fill 0")
            tail = np.zeros((64, 4), U32)
            for il in L:
                tail[il] = [int(s.is_glob), il, tap.get(il, 0xFFFFFFFF), 0]
                lines.append(f"loadat ltab{g} {il * 256 + LTAB['is_glob']} {s._file(f'ltail{il}', tail[il])}")
            lines += [f"ptrat ltab{g} {off} {b}" for off, b in desc]
        ka = [
            ("layer_tab", "ptr", "ltab{g}"),
            ("units", "ptr", "units{g}"),
            ("L0", "u32", L[0]),
            ("L1", "u32", L[-1] + 1),
            ("M", "u32", M),
            ("M_prev", "u32", s.M_prev),
            ("seq", "u32", s.seq),
            ("rank", "u32", "rank"),
            ("flags", "u32", s.flags),
            ("cut", "u32", phases[0] | phases[1] << 8),
            ("bound", "u32", s.bound),
            ("sleep", "u32", s.sleep),
            ("mono_err", "ptr", "err"),
            ("mono_dbg", "ptr", "dbg"),
            ("ws", "ptr", "ws{g}"),
            ("x_hidden", "ptr", "xh{g}"),
            ("x_bf16", "ptr", "xb{g}"),
            ("bt_full", "ptr", "bt{g}"),
            ("bt_swa", "ptr", "bt{g}"),
            ("tok_meta", "ptr", "tok{g}"),
            ("max_pages_req", "u32", s._kvmpr),
            ("nreq", "u32", len(s.reqs)),
            ("taps", "ptr", "taps{g}"),
        ]
        ka = [(KA[n], t, v) for n, t, v in ka] + [(KA["inbox"] + 8 * d, "ptr", f"in{d}") for d in range(4)]
        for g in range(s.ngpu):
            lines += [
                f"on {g}",
                f"kernel {Path(image).resolve()}",
                "block 512",
                "grid 256",
                f"lds {LDS}",
                f"kargs {KARG}",
            ]
            for off, ty, v in ka:
                v = s.ranks[g] if v == "rank" else v.format(g=g) if isinstance(v, str) else v
                lines.append(f"arg {off} {ty} {v}")
            lines.append("stage")
        lines.append("timestaged 0 1")
        outs = {}
        for g in range(s.ngpu):
            for n in dump:
                if n in BOXES:
                    b, off, size = f"ws{g}", BOXES[n][0], boxbytes(n)
                elif n in KINDS:
                    continue
                elif n == "x_hidden":
                    b, off, size = f"xh{g}", 0, 64 * 32768
                elif n == "x_bf16":
                    b, off, size = f"xb{g}", 0, 64 * 16384
                elif n == "taps":
                    b, off, size = f"taps{g}", 0, 64 * 81920
                elif n == "KV":
                    for p in ("K", "V", "Ks", "Vs"):
                        outs[(p, g)] = str(outdir / f"{p}{g}.out")
                        lines.append(f"dump {p}{g} {outs[(p, g)]} 0 {kv[p].nbytes}")
                    continue
                else:
                    raise KeyError(n)
                outs[(n, g)] = str(outdir / f"{n}{g}.out")
                lines.append(f"dump {b} {outs[(n, g)]} {off} {size}")
        for d in range(4):
            if any(n in KINDS for n in dump):
                outs[("inbox", d)] = str(outdir / f"inbox{d}.out")
                lines.append(f"dump in{d} {outs[('inbox', d)]} 0 {int(np.prod(INBOX)) * 2}")
        outs["err"], outs["dbg"] = str(outdir / "err.out"), str(outdir / "dbg.out")
        lines += [f"dump err {outs['err']} 0 4", f"dump dbg {outs['dbg']} 0 {4 * 256 * 16 * 16}"]
        p = s.dir / "k.spec"
        p.write_text("\n".join(lines) + "\n")
        return p, outs

    def spec(s, image, phases=(1, 14), dump=(), layers=None):
        """write k.spec (and input files) -> (path, dump files)"""
        L = list(layers or [s.il])
        out = s.dir / "out"
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir()
        maxpos = max(p + n for p, n in s.reqs)
        s._kvmpr = (maxpos + 15) // 16 + 2
        s.last = s._spec(image, phases, list(dump), L, out)
        return s.last

    def _runner(s):
        """rjkrun.py with three more directives: loadat BUF OFF FILE, ptrat BUF OFF TARGET, init 'none'"""
        src = (_exp() / "emu" / "rjkrun.py").read_text()
        a = '    elif d == "load": init(*bufs[t[1]], ["file", t[2]])'
        b = (
            '    elif d == "loadat":\n        x = np.fromfile(t[3], np.uint8); assert n64(t[2]) + len(x) <= bufs[t[1]][1], line; view(bufs[t[1]][0] + n64(t[2]), len(x))[:] = x\n'
            '    elif d == "ptrat": ctypes.c_uint64.from_address(bufs[t[1]][0] + n64(t[2])).value = bufs[t[3]][0]\n'
        )
        c = '    if how[0] == "zero": v[:] = 0'
        assert a in src and c in src, "rjkrun.py changed"
        src = src.replace(a, b + a).replace(c, '    if how[0] == "none": return\n' + c)
        p = s.dir / "rjkrun_mono.py"
        p.write_text(src)
        return p

    def run(s, image, phases=(1, 14), dump=(), layers=None, timeout=300, expect_err=False):
        path, outs = s.spec(image, phases, dump, layers)
        env = dict(
            os.environ,
            NGPU=str(s.ngpu),
            THR=os.environ.get("THR", "12"),
            RJK=str(s._runner()),
            RJ_TIMEOUT=str(timeout),
            RJ_ITERS="1",
            CPUS=os.environ.get("CPUS", "32-63,128-159"),
        )
        env.setdefault("EMU_TMP", str(s.dir / "emu"))
        r = subprocess.run(  # noqa: PLW1510
            [str(_exp() / "probes" / "emu.sh"), str(path)],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout + 60,
        )
        (s.dir / "run.log").write_text(r.stdout + r.stderr)
        if r.returncode:
            raise RuntimeError(
                f"emulator exit {r.returncode} (log {s.dir}/run.log):\n{r.stderr[-1500:]}\n{r.stdout[-500:]}"
            )
        res = Result(s, outs)
        if res.err and not expect_err:
            raise RuntimeError(f"mono_err = {res.err:#x}; records {res.records()[:5]}")
        return res

    def waitcheck(s, image, args=(), quiet=False):
        """waitcheck.py on the last spec -> exit status (0 = pass)"""
        r = subprocess.run(  # noqa: PLW1510
            [
                sys.executable,
                str(_exp() / "tools" / "waitcheck.py"),
                str(image),
                "--spec",
                str(s.last[0]),
                "--lds-flags",
                *args,
            ],
            capture_output=True,
            text=True,
        )
        if not quiet:
            print(r.stdout + r.stderr)
        return r.returncode


class Result:
    def __init__(s, m, outs):
        s.m, s.outs = m, outs
        s.err = int(np.fromfile(outs["err"], U32)[0])

    def records(s):
        """mono_dbg records that are not zero: (gpu, cu, wave, [4 u32])"""
        a = np.fromfile(s.outs["dbg"], U32).reshape(4, 256, 16, 4)
        return [(int(g), int(c), int(w), [int(v) for v in a[g, c, w]]) for g, c, w in zip(*np.nonzero(a.any(-1)))]

    def raw(s, name, g=0):
        """memory-shape array of a dumped box"""
        _, shape, dt = BOXES[name]
        return np.fromfile(s.outs[(name, g)], dt).reshape(shape)

    def untouched(s, name, g=0):
        """rows >= M of a box are still empty (only for boxes the test did not fill)"""
        a = s.raw(name, g)[s.m._rowsel(name, slice(s.m.M, None))]
        return bool((np.ascontiguousarray(a).view(U8) == 0xFF).all())

    def get(s, name, g=0, routes=None, kind=None, src=None, dst=0, parity=None):
        """logical array as ref.py returns it. UPP, INTER, SSQ need routes (ref.p8_routes). AR1 / AR2a / AR2b: the partial
        that GPU `src` pushed into the inbox of GPU `dst`. Copies are compared with each other."""
        m, M = s.m, s.m.M
        if name in KINDS:
            a = np.fromfile(s.outs[("inbox", dst)], BF).reshape(INBOX)
            a = a[KINDS[name], m.seq & 1 if parity is None else parity, m.ranks[g] if src is None else src]
            return a.transpose(1, 2, 0, 3).reshape(64, 8192)[:M]
        if name == "x_hidden":
            return np.fromfile(s.outs[(name, g)], F32).reshape(64, 8192)[:M]
        if name == "x_bf16":
            return np.fromfile(s.outs[(name, g)], BF).reshape(64, 8192)[:M]
        if name == "taps":
            return np.fromfile(s.outs[(name, g)], BF).reshape(64, 5, 8192)[:M]
        a = s.raw(name, g)

        def same(x):
            assert all(
                np.array_equal(x[0], x[i], equal_nan=False) or x[0].tobytes() == x[i].tobytes()
                for i in range(1, len(x))
            ), f"{name}: copies differ"
            return x[0]

        if name == "QPP":
            return a[:, :M]
        if name == "QH":
            return same(a)[:M]
        if name in ("ATT", "MID", "XQ", "XF"):
            t = same(a) if name in ("ATT", "MID") else a
            return t.transpose(0, 2, 1, 3).reshape(64, -1)[:M]
        if name == "XF8":
            a = a[:, :M]
            return a[..., :512].transpose(1, 0, 2).reshape(M, 8192), a[..., 512:528].transpose(1, 0, 2).reshape(M, 256)
        if name == "LOGP":
            return a[:M].reshape(M, 16, 256)
        if name in ("KVN", "SPP"):
            return a[:M]
        if name in ("OP", "ML"):
            return a
        if name == "T8":
            t = same(a[m.seq & 1 if parity is None else parity])[:M]
            return t[:, :8].copy().view(F32), t[:, 8:]
        keys = [k for rr in routes.values() for k in rr]
        if name == "UPP":
            return {(r, q): a[r, q] for r, q in keys}
        if name == "INTER":
            return {
                (r, q): (
                    a[r, q, :, :512].reshape(4096),
                    a[r, q, :, 640:656].reshape(128),
                    a[r, q, :, 512:640].reshape(-1).view(U32),
                )
                for r, q in keys
            }
        if name == "SSQ":
            return {(r, q): same(a[:, r, q]) for r, q in keys}
        raise KeyError(name)

    def kv(s, g=0):
        """-> per row ((K code [2, 128], Ks [2]), (V code, Vs)) read from the pages at the row's position; None: no page"""
        p = s.m.kv_pages
        out = []
        planes = {n: np.fromfile(s.outs[(n, g)], p[n].dtype).reshape(p[n].shape) for n in ("K", "V", "Ks", "Vs")}
        for r in range(s.m.M):
            page = p["bt"][s.m.slot[r], s.m.pos[r] >> 4]
            i = int(s.m.pos[r] & 15)
            out.append(
                None
                if page == 0xFFFFFFFF
                else tuple(
                    (planes[n][page, i], planes[n + "s"][page, :, i] if s.m.is_glob else None) for n in ("K", "V")
                )
            )
        return out


if __name__ == "__main__":
    print("addresses from mono/boxes.py" if FRAME else "addresses from spec.py's own copy")
