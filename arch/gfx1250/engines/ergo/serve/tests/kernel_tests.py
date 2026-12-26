# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""On-device tests of the Ergo serve (gfx1250) batch kernels against numpy references, via krun.

    make -C arch/gfx1250/engines/ergo/serve           (builds build/*.bin)
    python3 kernel_tests.py [--only name,...] [--dry-run] [--time] [--build DIR] [--krun PATH]
                            [--keep DIR] [--seed N] [--full] [--moe-experts 64] [--rows 1,8,64,448]

Tests (in default order, simplest / least risky first; persistent MoE GEMMs last):
  selfcheck    numpy-only: E4M3 / BF16 / MXFP4 quantizers, per-row FP8 round trip, the attention
               emulation (online softmax == direct softmax; splits + merge == one split; quantized vs
               float64 error level), bucket-table invariants. Runs in --dry-run too. No GPU.
  sample       k_cb_lmhead_sample_topk_ergo (README_sampling.md cases 1-6)
  blend        k_cb_ergo_blend_norm_rows
  normacc      k_cb_ergo_norm_accum_rows
  normscatter  k_cb_ergo_moe_norm_scatter_bf16 (engine bucket layout, NaN in unused tile rows)
  qkv          k_cb_qkv_rope_paged_kv_fp8_ergo (SWA RoPE + global NoPE; FP8 pool codes + scales)
  merge        k_cb_gqa_splitkv_merge_bf16_ergo alone on synthetic partials (n_splits 1, 4, 33, 64)
  attn         k_cb_gqa_mixed_splitkv_fp8_ergo (+ merge): unit tile first (head 0, then all heads,
               m / l / O_part separately), then decode / verify / prefill / mixed batches, window
               512 and 0, n_splits 0 (fused bf16), 1 (intermediates) and 4 or 64 (+ merge)
  moe          k_cb_moe_up_relu2_mxfp4_persist_tk512_ergo -> k_cb_moe_dn_mxfp4_persist_tk512_ergo,
               64 local experts, top-8 over 256 (EP4 rank), k_cb_moe_bucket_fast tile layout
  t4shuffle    CPU only (also in --dry-run): serve/ergo_moe_shuffle.inc, the -DERGO_MOE_TEP4 loader's x86 expert
               weight relayout, == the tep4 numpy preshuffle / scale swizzle (built with nasm + ld, called via ctypes)
  moe_tep4     the -DERGO_MOE_TEP4 engine MoE chain (MOE_TEP4.md): k_cb_quant_mxfp8_bf16_ergo -> k_cb_moe_bucket_fast
               (BM 16, pack_valid 0) or k_cb_moe_bucket_m32_ergo (BM 32) -> tep4 ergo_moe_up/dn_m{BM}_n128_k512_b2
               (A8W4, weights in the loader's layout) -> k_cb_ergo_moe_norm_scatter_y16_ergo; each stage checked on
               the GPU's own inputs. --t4-bm auto (engine rule: BM 32 from M >= 256) | 16 | 32 | both
  kvcopy       k_kv_page_copy_ergo (host-DRAM KV tier, PLASM_KV_HOST_TIER): page-out VRAM -> host
               arena then page-in host -> other VRAM pages, all 64 layers (K, V, scales), NULL SWA
               pages and cancelled pairs skipped, bytes outside the copied pages untouched. The arena
               is GTT (krun 'bufgtt') unless --kvcopy-vram. With --time also a bandwidth case
               (1024 pages each way, GB/s printed).

Each GPU test writes its inputs and a krun spec to a work directory, runs krun once per spec, reads
the dumps back and compares them with (a) a numpy reference that applies the kernel's own
quantizers (pass/fail) and (b) an unquantized float64 reference (reported; loose sanity gate).
--dry-run writes inputs, specs and references and runs nothing (no GPU). The GPU is the one krun
opens: PLASM_GPU_BASE=k selects physical GPU k. Every krun call has a timeout (exit 2 = GPU timeout).
"""

import argparse
import math
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time as _time
from pathlib import Path

import numpy as np

SERVE = Path(__file__).resolve().parents[1]
ERGO = SERVE.parent
NQ, NKV, HD = 16, 2, 128  # per GPU at TP4
HID, INTER, TOPK, NEXP = 8192, 4096, 8, 256
PAGE = 16

# ------------------------------------------------------------------ number formats
F32 = np.float32


def f32c(bits):
    return np.array([bits], np.uint32).view(np.float32)[0]


INV440 = f32c(0x3B14F209)  # the kernels' 1/440 literal
F440 = F32(440.0)
C_ATT = f32c(0x3E0293EE)  # log2(e)/sqrt(128) literal in the attention kernel
ROPE_C = f32c(0xBE9F73DA)  # -log2(1e6)/64 literal in the qkv kernel
INV2PI = F32(0.15915494)  # inline constant R_INV2PI
FP4_LUT = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def _e4m3_table():
    v = np.zeros(256)
    for c in range(256):
        s, e, m = c >> 7, (c >> 3) & 15, c & 7
        x = m * 2.0**-9 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        v[c] = np.nan if (e == 15 and m == 7) else (-x if s else x)
    return v


E4M3 = _e4m3_table()
E4M3_POS = E4M3[:127]


def e4m3_encode(x):
    """f32 -> OCP e4m3fn codes, round to nearest even, saturating at 448 (v_cvt_pk_fp8_f32 on |x| <= 448)."""
    x = np.asarray(x, np.float64)
    a = np.minimum(np.abs(x), 448.0)
    ex = np.floor(np.log2(np.maximum(a, 2.0**-6))).clip(-6, 8)
    ulp = 2.0 ** (ex - 3)
    q = np.minimum(np.round(a / ulp) * ulp, 448.0)
    code = np.searchsorted(E4M3_POS, q).astype(np.uint8)
    return code | (np.signbit(x).astype(np.uint8) << 7)


def e4m3_rank(c):
    """Signed position on the e4m3 grid (+0 and -0 both 0): code distance = |rank difference|."""
    c = np.asarray(c).astype(np.int32)
    return np.where(c & 0x80, -(c & 0x7F), c & 0x7F)


def bf16_encode(x):
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_decode(h):
    return (np.asarray(h, np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def bf16_round(x):
    return bf16_decode(bf16_encode(x))


def quant_row_fp8(v):
    """Muse per-row FP8: scale = amax * (1/440), codes = e4m3(v * 440 * rcp(amax)); amax == 0 -> scale 1."""
    v = np.asarray(v, np.float32)
    amax = np.abs(v).max(-1)
    z = amax == 0
    with np.errstate(divide="ignore"):
        scale = np.where(z, F32(1), (amax * INV440).astype(F32)).astype(F32)
        inv = np.where(z, F32(1), (F440 * (F32(1) / amax).astype(F32)).astype(F32)).astype(F32)
    return e4m3_encode((v * inv[..., None]).astype(F32)), scale


def mxfp4_dequant(q4, sc):
    v = np.stack([FP4_LUT[q4 & 15], FP4_LUT[q4 >> 4]], -1).reshape(*q4.shape[:-1], -1)
    return v * np.repeat(np.exp2(sc.astype(np.float32) - 127), 32, -1)


MX_THR = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], np.float32)


def mxfp4_codes_of_scaled(x):
    """Kernel E2M1 encode of already-scaled f32 values: count of strict thresholds below |x| + sign bit."""
    ax = np.abs(x)
    code = np.zeros(x.shape, np.uint8)
    for t in MX_THR:
        code += ax > t
    return code | ((x.view(np.uint32) >> 28) & 8).astype(np.uint8)


def mxfp4_quant(h):
    """Kernel epilogue quantizer (README mxfp4_quant_block, vectorized): h f32[..., n] -> (u8[..., n/2], e8m0[..., n/32])."""
    h = np.ascontiguousarray(h, np.float32)
    sh = h.shape
    g = h.reshape(*sh[:-1], sh[-1] // 32, 32)
    amax = np.ascontiguousarray(np.abs(g).max(-1))
    e = (amax.view(np.uint32) >> 23).astype(np.int32)
    sc = np.maximum(e, 3) - 2
    mul = ((254 - sc).astype(np.uint32) << 23).view(np.float32)
    x = np.ascontiguousarray((g * mul[..., None]).astype(np.float32))
    code = mxfp4_codes_of_scaled(x).reshape(sh)
    return (code[..., 0::2] | (code[..., 1::2] << 4)).astype(np.uint8), sc.astype(np.uint8)


def fp4_step_units(u):
    """E2M1 grid spacing (in units of the block scale) around magnitude u."""
    return np.where(u < 2, 0.5, np.where(u < 4, 1.0, 2.0))


# ------------------------------------------------------------------ krun spec
class Spec:
    """A krun spec: buffers (inputs written to files), dispatches with explicit kernarg offsets, dumps.
    Timed re-dispatches (--time) are appended after the dumps, so in-place kernels are checked first."""

    def __init__(self, work, tag):
        self.dir = Path(work) / tag
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tag = tag
        self.lines, self.dumps, self.replay, self.timed = [], {}, [], {}

    def buf(self, name, arr=None, nbytes=None, fill=None, u16=None, path=None):
        if path is not None:
            self.lines.append(f"buf {name} {nbytes} file {path}")
        elif arr is not None:
            arr = np.ascontiguousarray(arr)
            p = self.dir / f"{name}.in"
            arr.tofile(p)
            self.lines.append(f"buf {name} {max(arr.nbytes, 4)} file {p}")
        elif u16 is not None:
            self.lines.append(f"buf {name} {nbytes} u16 {u16:#x}")
        elif fill is not None:
            self.lines.append(f"buf {name} {nbytes} fill {fill:#x}")
        else:
            self.lines.append(f"buf {name} {nbytes} zero")

    def dispatch(self, a, kname, block, grid, lds, kargs, args, timed=True):
        """args: list of (offset, type, value); type ptr (value = buffer or (buffer, byte offset)),
        null, i32/u32/i64/u64/f32."""
        ls = [
            f"kernel {Path(a.build) / (kname + '.bin')}",
            f"block {block}",
            "grid " + " ".join(str(int(g)) for g in (grid if isinstance(grid, (list, tuple)) else [grid])),
            f"lds {lds}",
            f"kargs {kargs}",
        ]
        for off, ty, v in args:
            if ty == "ptr":
                ls.append(f"arg {off:#x} ptr {v[0]} {v[1]}" if isinstance(v, tuple) else f"arg {off:#x} ptr {v}")
            elif ty == "null":
                ls.append(f"arg {off:#x} null")
            elif ty == "f32":
                ls.append(f"arg {off:#x} f32 {float(v)!r}")
            else:
                ls.append(f"arg {off:#x} {ty} {int(v)}")
        self.lines += [f"# {kname}"] + ls + ["run"]
        if a.time and timed:
            self.replay.append((kname, ls))

    def dump(self, name, dtype, shape):
        p = self.dir / f"{name}.out"
        self.lines.append(f"dump {name} {p}")
        self.dumps[name] = (p, dtype, shape)

    def run(self, a):
        lines = list(self.lines)
        for kname, ls in self.replay:
            lines += [f"# time {kname}"] + ls + [f"time {a.time_warmup} {a.time_iters}"]
            self.timed[len(lines)] = kname
        spec = self.dir / "spec.txt"
        spec.write_text("\n".join(lines) + "\n")
        if a.dry_run:
            print(f"  (dry run) spec {spec} ({sum(1 for l in lines if l == 'run')} dispatches)")
            return None

        def nocore():
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

        t0 = _time.time()
        try:
            r = subprocess.run(
                [str(a.krun), str(spec)],
                capture_output=True,
                text=True,
                check=False,
                timeout=a.timeout,
                preexec_fn=nocore,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"krun timed out after {a.timeout} s on {spec} (GPU hang? do not retry blindly)")
        for ln in r.stdout.splitlines():
            m = re.match(r"time line (\d+): (.*)", ln)
            if m:
                print(f"  TIME {self.timed.get(int(m.group(1)), '?')}: {m.group(2)}")
        if r.returncode:
            print(r.stdout[-4000:] + r.stderr[-4000:])
            raise RuntimeError(
                f"krun failed (exit {r.returncode}{', GPU timeout' if r.returncode == 2 else ''}) on {spec}"
            )
        print(f"  krun {_time.time() - t0:.1f} s")
        out = {}
        for name, (p, dtype, shape) in self.dumps.items():
            out[name] = np.fromfile(p, dtype=dtype)[: int(np.prod(shape))].reshape(shape)
        return out


def mock_out(a, out):
    """--mock-corrupt: damage one element of every fake dump, to prove each check can fail."""
    if out is None or not getattr(a, "mock_corrupt", False):
        return out
    for k, v in out.items():
        v = v.copy()
        f = v.reshape(-1)
        i = f.size // 3
        if v.dtype == np.float32:
            f[i] = f[i] * 1.5 + 1.0
        elif v.dtype == np.uint16:
            f[i] ^= 0x0040
        elif v.dtype == np.uint8:
            f[i] ^= 0x10
        elif v.dtype == np.uint32:
            f[i] ^= 0x00400000
        out[k] = v
    return out


# ------------------------------------------------------------------ comparison
def check(name, got, ref, atol, rtol, allow=0, far=None, quiet=False):
    """PASS iff every element is within atol + rtol*|ref| (NaN = bad), except at most `allow` elements that
    stay within `far` (absolute; default 4x the limit) - isolated rounding flips of an intermediate."""
    got = np.asarray(got, np.float64)
    ref = np.asarray(ref, np.float64)
    atol = np.broadcast_to(np.asarray(atol, np.float64), ref.shape)
    err = np.abs(got - ref)
    lim = atol + rtol * np.abs(ref)
    bad = ~(err <= lim)
    nbad = int(bad.sum())
    ok = nbad == 0
    note = ""
    if not ok and allow:
        farlim = 4 * lim if far is None else far + rtol * np.abs(ref)
        nfar = int((~(err <= farlim)).sum())
        if nbad <= allow and nfar == 0:
            ok, note = True, f" ({nbad} isolated flips allowed)"
    fin = np.isfinite(err)
    mx = float(err[fin].max()) if fin.any() else float("nan")
    mean = float(err[fin].mean()) if fin.any() else float("nan")
    rms = float(np.sqrt(np.mean(ref[np.isfinite(ref)] ** 2))) if np.isfinite(ref).any() else 0.0
    where = ""
    if not ok and err.size:
        e2 = np.where(np.isfinite(err), err - lim, np.inf)
        i = np.unravel_index(int(np.argmax(e2)), err.shape)
        where = f" worst@{tuple(int(x) for x in i)} got={got[i]:.6g} ref={ref[i]:.6g}"
        if not fin.all():
            where += f" NaN/inf={int((~fin).sum())}"
    if not quiet or not ok:
        print(
            f"  {'PASS' if ok else 'FAIL'} {name}: max_abs={mx:.4g} mean_abs={mean:.3g} ref_rms={rms:.4g} "
            f"bad={nbad}/{bad.size}{note}{where}"
        )
    return ok


def report(name, got, ref, gate=None):
    """Error vs an unquantized float64 reference: relative L2 and max-abs; optional loose gate on rel L2."""
    got = np.asarray(got, np.float64)
    ref = np.asarray(ref, np.float64)
    rel = float(np.linalg.norm((got - ref).ravel()) / max(np.linalg.norm(ref.ravel()), 1e-300))
    mx = float(np.nanmax(np.abs(got - ref))) if got.size else 0.0
    ok = gate is None or rel <= gate
    tag = "INFO" if gate is None else ("PASS" if ok else "FAIL")
    print(
        f"  {tag} {name} vs float64 (unquantized): rel_L2={rel:.4g} max_abs={mx:.4g}"
        + (f" (gate {gate:g})" if gate is not None else "")
    )
    return ok


def fp8_codes_check(name, got, ref, max_frac=5e-3):
    """FP8 codes: at most one grid step off, and at most max_frac of the elements off at all."""
    d = np.abs(e4m3_rank(got) - e4m3_rank(ref))
    n1, nfar = int((d == 1).sum()), int((d > 1).sum())
    ok = nfar == 0 and n1 <= max_frac * d.size
    where = ""
    if nfar:
        i = np.unravel_index(int(np.argmax(d)), d.shape)
        where = f" worst@{tuple(int(x) for x in i)} got={int(got[i]):#04x} ref={int(ref[i]):#04x}"
    print(
        f"  {'PASS' if ok else 'FAIL'} {name}: exact {d.size - n1 - nfar}/{d.size}, 1-step {n1}, >1-step {nfar}{where}"
    )
    return ok


# ------------------------------------------------------------------ scenarios (paged KV)
def scenario(kind, rng):
    """List of requests (ctx_before, n_new): the batch shapes the engine sees."""
    if kind == "unit":
        return [(100, 8)]
    if kind == "decode1":
        return [(int(rng.integers(600, 3000)), 1)]
    if kind == "decode8":
        return [(int(c), 1) for c in rng.integers(1, 3000, 8)]
    if kind == "mixed64":  # prefill chunk + MTP verify + decodes, contexts up to ~3k
        return (
            [(int(rng.integers(500, 2000)), 29)]
            + [(int(c), 7) for c in rng.integers(300, 3000, 4)]
            + [(int(c), 1) for c in rng.integers(1, 3000, 7)]
        )
    if kind == "verify448":  # c64 x 7 verify rows, the production decode step
        return [(int(c), 7) for c in rng.integers(200, 3000, 64)]
    if kind == "verify16long":  # AgentX c32 verify: 16 requests x 7 rows at long contexts
        return [(int(c), 7) for c in rng.integers(20000, 100000, 16)]
    if kind == "prefill200":  # fresh prompt from position 0
        return [(0, 200)]
    if kind == "long8":  # long global contexts: the engine's n_splits 64 regime
        return [(int(c), 1) for c in rng.integers(6000, 12000, 8)]
    raise KeyError(kind)


class Batch:
    def __init__(self, reqs, rng, window=0, spare=1.25):
        self.reqs = reqs
        self.window = window
        self.M = sum(n for _, n in reqs)
        lens = [c + n for c, n in reqs]
        npg = [-(-L // PAGE) for L in lens]
        self.mpr = -(-max(npg) // 16) * 16
        tot = sum(npg)
        self.n_pool = int(tot * spare) + 2
        self.poison = self.n_pool - 1
        perm = rng.permutation(self.n_pool - 1)
        self.bt = np.full((len(reqs), self.mpr), 0xFFFFFFFF, np.uint32)
        o = 0
        self.tok_slot, self.tok_pos, self.tiles = [], [], []
        t = 0
        for r, ((c, n), np_) in enumerate(zip(reqs, npg)):
            self.bt[r, :np_] = perm[o : o + np_]
            o += np_
            for j in range(n):
                self.tok_slot.append(r)
                self.tok_pos.append(c + j)
            for j in range(0, n, 8):
                self.tiles.append((t + j, c + j, r, min(8, n - j)))
            t += n
        self.tok_slot = np.array(self.tok_slot, np.int64)
        self.tok_pos = np.array(self.tok_pos, np.int64)
        self.tiles_arr = np.array(self.tiles, np.uint32).reshape(-1, 4)

    def t_start_all(self, p0):
        lo = (p0 + 1 - self.window) if (self.window and self.window < p0 + 1) else 0
        return lo & ~15


def make_pool(b, rng):
    """Float K/V for every pool slot (unquantized truth) and the FP8 pool the kernels read."""
    shp = (b.n_pool, PAGE, NKV, HD)
    gk = np.exp(rng.standard_normal((b.n_pool, PAGE, NKV, 1)) * 0.3).astype(F32)
    gv = np.exp(rng.standard_normal((b.n_pool, PAGE, NKV, 1)) * 0.5).astype(F32)
    kf = (rng.standard_normal(shp, dtype=F32) * gk).astype(F32)
    vf = (rng.standard_normal(shp, dtype=F32) * gv).astype(F32)
    kc, ks = quant_row_fp8(kf)
    vc, vs = quant_row_fp8(vf)
    # poison page: NaN codes and scales (a read of an unmapped window page shows up as NaN, never a fault)
    for arr in (kc, vc):
        arr[b.poison] = 0x7F
    ks[b.poison] = np.nan
    vs[b.poison] = np.nan
    # scale pool layout [page, kv, row]
    return dict(  # noqa: C408
        kf=kf,
        vf=vf,
        kc=kc,
        vc=vc,
        ks=np.ascontiguousarray(ks.transpose(0, 2, 1)),
        vs=np.ascontiguousarray(vs.transpose(0, 2, 1)),
    )


def window_bt(b):
    """SWA block table: pages entirely below every tile's window start point at the poison page."""
    bt = b.bt.copy()
    if not b.window:
        return bt
    for r in range(len(b.reqs)):
        first = min(t[1] for t in b.tiles if t[2] == r)
        lo_pg = b.t_start_all(first) >> 4
        live = bt[r] != 0xFFFFFFFF
        idx = np.arange(b.mpr)
        bt[r, live & (idx < lo_pg)] = b.poison
    return bt


# ------------------------------------------------------------------ attention references
def attn_split_ref(q, keys, kc, ks, vc, vs, qpos, window, quant=True):
    """One split of one (tile, kv head): q f32[8 heads, m, 128] (q_rot), keys = absolute positions of the
    split's keys (32-key chunks start at keys[0]), kc/vc = e4m3 values (codes decoded, unscaled) [L, 128],
    ks/vs [L]. quant=True mirrors the kernel (Q per-row E4M3 amax/440, S = (K8.Q8) q_scale k_scale in log2
    units, online softmax per 32-key chunk from m = -1e30, P*v_scale per-row E4M3 per chunk); quant=False
    is the same online softmax in float64 on exact Q and dequantized K/V. -> O (unnormalized), m, l."""
    L = len(keys)
    nch = -(-L // 32)
    pad = nch * 32 - L
    qs = (q.astype(F32) * C_ATT).astype(F32)
    kd = kc.astype(np.float64)
    vd = vc.astype(np.float64)
    if quant:
        amax = np.abs(qs).max(-1)
        z = amax == 0
        with np.errstate(divide="ignore"):
            qsc = np.where(z, F32(1), (amax * INV440).astype(F32)).astype(np.float64)
            inv = np.where(z, F32(1), (F440 * (F32(1) / amax).astype(F32)).astype(F32))
        q8 = E4M3[e4m3_encode((qs * inv[..., None]).astype(F32))]
        S = (q8 @ kd.T) * (qsc[..., None] * ks[None, None, :])
    else:
        S = qs.astype(np.float64) @ (kd * ks[:, None]).T
    qpos = np.asarray(qpos)
    lo = np.maximum(0, qpos + 1 - window) if window else np.zeros_like(qpos)
    valid = (keys[None, :] <= qpos[:, None]) & (keys[None, :] >= lo[:, None])
    S = np.where(valid[None], S, -np.inf)
    H, m = S.shape[:2]
    S = np.concatenate([S, np.full((H, m, pad), -np.inf)], -1).reshape(H, m, nch, 32)
    vsp = np.concatenate([vs, np.zeros(pad)]).reshape(nch, 32)
    vdp = np.concatenate([vd, np.zeros((pad, HD))]).reshape(nch, 32, HD)
    mrun = np.maximum.accumulate(np.maximum(S.max(-1), -1e30), axis=-1)
    with np.errstate(invalid="ignore"):
        p = np.exp2(S - mrun[..., None])
    p = np.nan_to_num(p, nan=0.0)
    mfin = mrun[..., -1]
    w = np.exp2(mrun - mfin[..., None])
    l = (p.sum(-1) * w).sum(-1)
    pv = p * vsp[None, None]
    if quant:
        pvmax = pv.max(-1).astype(F32)
        z = pvmax == 0
        with np.errstate(divide="ignore", over="ignore"):
            psc = np.where(z, F32(1), (pvmax * INV440).astype(F32)).astype(F32)
            inv = np.where(z, F32(1), (F440 * (F32(1) / pvmax).astype(F32)).astype(F32)).astype(F32)
        big = ~np.isfinite(inv)
        inv = np.where(big, F32(2.0**126), inv)
        psc = np.where(big, F32(2.0**-126), psc)
        p8 = E4M3[e4m3_encode((pv.astype(F32) * inv[..., None]).astype(F32))]
        contrib = np.einsum("hmck,ckd->hmcd", p8, vdp) * psc[..., None].astype(np.float64)
    else:
        contrib = np.einsum("hmck,ckd->hmcd", pv, vdp)
    O = (contrib * w[..., None]).sum(2)
    return O, mfin, l


def split_ranges(b, tile, ns):
    """The kernel's split partition of [t_start_all & ~15, seq_pos + tile_m) into 32-key chunks."""
    _, p0, _, m = tile
    t0, tend = b.t_start_all(p0), p0 + m
    nchunks = -(-(tend - t0) // 32)
    nse = max(ns, 1)
    cps = -(-nchunks // nse)
    out = []
    for s in range(nse):
        a0 = t0 + s * cps * 32
        out.append((a0, min(a0 + cps * 32, tend)) if a0 < tend else None)
    return out


def gather_keys(b, pool, bt, slot, lo, hi):
    keys = np.arange(lo, hi)
    pages = bt[slot, keys >> 4].astype(np.int64)
    rows = keys & 15
    return keys, pages, rows


def attn_ref_all(b, pool, bt, q, ns, quant=True):
    """Per split partials for every tile and head: O f32[nse, M, 16, 128], ml [nse, M, 16, 2] (empty split:
    m = -inf, l = 0 as the kernel writes); plus the merged output [M, 16, 128]."""
    nse = max(ns, 1)
    O = np.zeros((nse, b.M, NQ, HD))
    ml = np.zeros((nse, b.M, NQ, 2))
    ml[..., 0] = -np.inf
    for tile in b.tiles:
        t0, p0, slot, m = tile
        qpos = p0 + np.arange(m)
        for s, rg in enumerate(split_ranges(b, tile, ns)):
            if rg is None:
                continue
            keys, pages, rows = gather_keys(b, pool, bt, slot, *rg)
            for kvh in range(NKV):
                kc = E4M3[pool["kc"][pages, rows, kvh]]
                vc = E4M3[pool["vc"][pages, rows, kvh]]
                ks = pool["ks"][pages, kvh, rows].astype(np.float64)
                vs = pool["vs"][pages, kvh, rows].astype(np.float64)
                qq = q[t0 : t0 + m, kvh * 8 : (kvh + 1) * 8].transpose(1, 0, 2)
                o_, m_, l_ = attn_split_ref(qq, keys, kc, ks, vc, vs, qpos, b.window, quant)
                O[s, t0 : t0 + m, kvh * 8 : (kvh + 1) * 8] = o_.transpose(1, 0, 2)
                ml[s, t0 : t0 + m, kvh * 8 : (kvh + 1) * 8, 0] = m_.T
                ml[s, t0 : t0 + m, kvh * 8 : (kvh + 1) * 8, 1] = l_.T
    return O, ml, merge_ref(O, ml)


def merge_ref(O, ml):
    m, l = ml[..., 0], ml[..., 1]
    ms = np.max(np.where(l > 0, m, -np.inf), 0)
    with np.errstate(invalid="ignore", over="ignore"):
        w = np.where(l > 0, np.exp2(m - ms[None]), 0.0)
    num = (w[..., None] * np.where(l[..., None] > 0, O, 0.0)).sum(0)
    den = (w * l).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den[..., None]


def attn_ref_f64(b, pool, q):
    """Plain softmax attention on exact q and the UNQUANTIZED float K/V (the model's math)."""
    out = np.zeros((b.M, NQ, HD))
    for t in range(b.M):
        slot, p = b.tok_slot[t], b.tok_pos[t]
        lo = max(0, p + 1 - b.window) if b.window else 0
        keys = np.arange(lo, p + 1)
        pages = b.bt[slot, keys >> 4].astype(np.int64)
        rows = keys & 15
        for kvh in range(NKV):
            K = pool["kf"][pages, rows, kvh].astype(np.float64)
            V = pool["vf"][pages, rows, kvh].astype(np.float64)
            s = q[t, kvh * 8 : (kvh + 1) * 8].astype(np.float64) @ K.T / math.sqrt(HD)
            pr = np.exp(s - s.max(-1, keepdims=True))
            out[t, kvh * 8 : (kvh + 1) * 8] = (pr @ V) / pr.sum(-1, keepdims=True)
    return out


def make_q(M, rng):
    g = np.exp(rng.uniform(-0.5, 1.2, (1, NQ, 1)))
    return (rng.standard_normal((M, NQ, HD)) * g).astype(F32)


ATT_TOL = dict(m=(1e-3, 1e-4), l=(1e-6, 2e-4), o_rel=2e-3, out_rel=1e-2)  # noqa: C408


def attn_args(O, q, kp, vp, ml, mpr, n_tiles, window, M, ns, bt, tiles, ks, vs):
    return [
        (0x00, "ptr", O),
        (0x08, "ptr", q),
        (0x10, "ptr", kp),
        (0x18, "ptr", vp),
        (0x20, "ptr", ml) if ml else (0x20, "null", 0),
        (0x28, "u32", mpr),
        (0x2C, "u32", n_tiles),
        (0x30, "u32", window),
        (0x34, "u32", NQ),
        (0x38, "u32", NKV),
        (0x3C, "u32", 0xFFFFFFFF),
        (0x40, "u32", M),
        (0x44, "u32", ns),
        (0x48, "ptr", bt),
        (0x50, "ptr", tiles),
        (0x58, "ptr", ks),
        (0x60, "ptr", vs),
        (0x68, "null", 0),
    ]


def merge_args(out, O, ml, total_heads, ns, row_splits=None):
    return [
        (0x00, "ptr", out),
        (0x08, "ptr", O),
        (0x10, "ptr", ml),
        (0x18, "ptr", row_splits) if row_splits else (0x18, "null", 0),
        (0x20, "u32", total_heads),
        (0x24, "u32", ns),
        (0x28, "null", 0),
    ]


ATT_K, MRG_K = "k_cb_gqa_mixed_splitkv_fp8_ergo", "k_cb_gqa_splitkv_merge_bf16_ergo"
# ATT_KERN / ATT_BLOCK / ATT_LDS: test another kernel of the same 112 B ABI (e.g. pairv: 128 / 18432,
# verify: 32 / 56832, decodev: 32 / 4608); grid = n_tiles * kv_heads * max(n_splits, 1) as the engine.
ATT_K = os.environ.get("ATT_KERN", ATT_K)
ATT_BLOCK = int(os.environ.get("ATT_BLOCK", 256))  # noqa: PLW1508
ATT_LDS = int(os.environ.get("ATT_LDS", 36864))  # noqa: PLW1508


def check_partials(tag, got_O, got_ml, rO, rml, sel=None):
    """Bisect order: m (= max of S, i.e. QK^T * scale in log2 units), l (softmax denominator), O_part."""
    if sel is not None:
        got_O, got_ml, rO, rml = got_O[sel], got_ml[sel], rO[sel], rml[sel]
    live = rml[..., 1] > 0
    ok = True
    gm = np.where(live, got_ml[..., 0], 0)
    rm = np.where(live, rml[..., 0], 0)
    ok &= check(
        f"{tag} m = max S (log2 units)", gm, rm, ATT_TOL["m"][0], ATT_TOL["m"][1], allow=max(2, live.sum() // 500)
    )
    ok &= check(
        f"{tag} l = softmax denominator",
        got_ml[..., 1],
        rml[..., 1],
        ATT_TOL["l"][0],
        ATT_TOL["l"][1],
        allow=max(2, live.sum() // 500),
    )
    empty = ~live
    if empty.any():
        e_ok = bool(np.all(got_ml[..., 1][empty] == 0))
        print(f"  {'PASS' if e_ok else 'FAIL'} {tag} empty splits/rows l == 0 ({int(empty.sum())})")
        ok &= e_ok
    rowmax = np.abs(rO).max(-1, keepdims=True)
    ok &= check(
        f"{tag} O_part (unnormalized)",
        np.where(live[..., None], got_O, 0),
        rO,
        ATT_TOL["o_rel"] * rowmax,
        ATT_TOL["o_rel"],
        allow=max(4, rO.size // 20000),
    )
    return ok


def test_attn(a, rng, kind, window, ns_big):
    reqs = scenario(kind, rng)
    b = Batch(reqs, rng, window)
    pool = make_pool(b, rng)
    bt = window_bt(b)
    q = make_q(b.M, rng)
    nt = len(b.tiles)
    tag = f"attn_{kind}_w{window}"
    print(
        f"  M={b.M} tokens, {len(reqs)} requests, {nt} tiles (tile_m: {sorted(set(t[3] for t in b.tiles))}), "  # noqa: C401
        f"ctx {min(c for c, _ in reqs)}..{max(c + n for c, n in reqs)}, pool {b.n_pool} pages, mpr {b.mpr}, "
        f"n_splits 0/1/{ns_big}"
    )
    sp = Spec(a.work, tag)
    sp.buf("q", q)
    sp.buf("kp", pool["kc"])
    sp.buf("vp", pool["vc"])
    sp.buf("ks", pool["ks"])
    sp.buf("vs", pool["vs"])
    sp.buf("bt", bt)
    sp.buf("tiles", b.tiles_arr)
    M = b.M
    sp.buf("out0", nbytes=M * NQ * HD * 2, u16=0x7FC0)
    sp.buf("O1", nbytes=M * NQ * HD * 4, fill=0xFF)
    sp.buf("ml1", nbytes=M * NQ * 8, fill=0xFF)
    sp.buf("ON", nbytes=ns_big * M * NQ * HD * 4, fill=0xFF)
    sp.buf("mlN", nbytes=ns_big * M * NQ * 8, fill=0xFF)
    sp.buf("outN", nbytes=M * NQ * HD * 2, u16=0x7FC0)
    for ns, Ob, mlb in ((1, "O1", "ml1"), (0, "out0", None), (ns_big, "ON", "mlN")):
        sp.dispatch(
            a,
            ATT_K,
            ATT_BLOCK,
            nt * NKV * max(ns, 1),
            ATT_LDS,
            112,
            attn_args(Ob, "q", "kp", "vp", mlb, b.mpr, nt, window, M, ns, "bt", "tiles", "ks", "vs"),
        )
    sp.dispatch(a, MRG_K, 32, M * NQ, 0, 48, merge_args("outN", "ON", "mlN", M * NQ, ns_big))
    sp.dump("O1", np.float32, (1, M, NQ, HD))
    sp.dump("ml1", np.float32, (1, M, NQ, 2))
    sp.dump("out0", np.uint16, (M, NQ, HD))
    sp.dump("ON", np.float32, (ns_big, M, NQ, HD))
    sp.dump("mlN", np.float32, (ns_big, M, NQ, 2))
    sp.dump("outN", np.uint16, (M, NQ, HD))
    out = sp.run(a)

    t0 = _time.time()
    rO1, rml1, rout = attn_ref_all(b, pool, bt, q, 1)
    rON, rmlN, routN = attn_ref_all(b, pool, bt, q, ns_big)
    r64 = attn_ref_f64(b, pool, q)
    print(
        f"  references {_time.time() - t0:.1f} s; quantized-reference vs float64: "
        f"rel_L2 {np.linalg.norm(rout - r64) / np.linalg.norm(r64):.4g} (the FP8 Q/K/V/P level to expect)"
    )
    if out is None and a.mock:
        out = dict(  # noqa: C408
            O1=rO1.astype(F32),
            ml1=rml1.astype(F32),
            out0=bf16_encode(rout),
            ON=rON.astype(F32),
            mlN=rmlN.astype(F32),
            outN=bf16_encode(routN),
        )
    out = mock_out(a, out)
    if out is None:
        return True
    ok = True
    if kind == "unit":  # one tile, one head first, then all heads
        ok &= check_partials(
            f"{tag} n_splits=1 tile 0 head 0",
            out["O1"],
            out["ml1"],
            rO1,
            rml1,
            sel=(slice(None), slice(0, b.tiles[0][3]), slice(0, 1)),
        )
    ok &= check_partials(f"{tag} n_splits=1", out["O1"], out["ml1"], rO1, rml1)
    rms = np.sqrt(np.mean(rout**2))
    ok &= check(
        f"{tag} n_splits=0 fused BF16 O",
        bf16_decode(out["out0"]),
        rout,
        ATT_TOL["out_rel"] * rms,
        ATT_TOL["out_rel"],
        allow=max(4, rout.size // 20000),
    )
    ok &= check_partials(f"{tag} n_splits={ns_big} partials", out["ON"], out["mlN"], rON, rmlN)
    ok &= check(
        f"{tag} n_splits={ns_big} + merge BF16 O",
        bf16_decode(out["outN"]),
        routN,
        ATT_TOL["out_rel"] * rms,
        ATT_TOL["out_rel"],
        allow=max(4, rout.size // 20000),
    )
    ok &= report(f"{tag} fused O", bf16_decode(out["out0"]), r64, gate=0.15)
    if not ok:
        bad_t = np.argwhere(np.abs(bf16_decode(out["out0"]) - rout).max(-1) > ATT_TOL["out_rel"] * 4 * rms)
        if len(bad_t):
            toks = sorted(set(int(x) for x in bad_t[:, 0]))[:16]  # noqa: C401
            tl = [next(i for i, t in enumerate(b.tiles) if t[0] <= tk < t[0] + t[3]) for tk in toks]
            print(
                f"    bisect: bad tokens {toks} in tiles {sorted(set(tl))}; heads {sorted(set(int(x) for x in bad_t[:, 1]))}"  # noqa: C401
            )
    return ok


def test_merge(a, rng, M=64):
    """Merge alone on synthetic partials: random m spread over +-20 (log2), some empty splits (m=-inf, l=0)."""
    ok = True
    for ns in (1, 4, 33, 64, 96, 100, 128, 256, "rows"):
        tab = None
        if ns == "rows":  # per-row split counts, 1..256; entries past a row's count are garbage
            tab, ns = rng.integers(1, 257, M).astype(np.uint32), 256
            tab[:6] = (1, 256, 32, 33, 64, 255)
        th = M * NQ
        O = rng.standard_normal((ns, th, HD)).astype(F32) * 5
        m = (rng.standard_normal((ns, th)) * 6).astype(F32)
        l = (rng.random((ns, th)) * 40 + 0.5).astype(F32)
        empty = rng.random((ns, th)) < 0.2
        empty[0] = False  # split 0 is never empty in the attention kernel's partition
        if ns > 1:
            empty[1:, :4] = True  # heads with a single live split
        m[empty] = -np.inf
        l[empty] = 0
        O[empty] = np.nan  # the merge must never load an empty split's O
        mlr, Or = np.stack([m, l], -1).astype(F32), O
        if tab is not None:
            past = np.arange(ns)[:, None] >= np.repeat(tab, NQ)[None]
            m, l = np.where(past, F32(1e6), m), np.where(past, F32(3), l)
            mlr = np.where(past[..., None], np.array([-np.inf, 0], F32), mlr)
            O = np.where(past[..., None], F32(np.nan), O)
        ml = np.stack([m, l], -1).astype(F32)
        sp = Spec(a.work, f"merge_ns{ns}{'_rows' if tab is not None else ''}")
        sp.buf("O", O)
        sp.buf("ml", ml)
        sp.buf("out", nbytes=th * HD * 2, u16=0x7FC0)
        if tab is not None:
            sp.buf("tab", tab)
        sp.dispatch(a, MRG_K, 32, th, 0, 48, merge_args("out", "O", "ml", th, ns, "tab" if tab is not None else None))
        sp.dump("out", np.uint16, (th, HD))
        out = sp.run(a)
        ref = merge_ref(Or.astype(np.float64)[:, :, None], mlr.astype(np.float64)[:, :, None])[:, 0]
        if out is None and a.mock:
            out = dict(out=bf16_encode(ref))  # noqa: C408
        out = mock_out(a, out)
        if out is None:
            continue
        ok &= check(
            f"merge n_splits={ns}{' per-row table' if tab is not None else ' (two-pass >32 path)' if ns > 32 else ''}",
            bf16_decode(out["out"]),
            bf16_round(ref),
            1e-6,
            2**-7,
        )
    return ok


# ------------------------------------------------------------------ qkv + rope + FP8 KV scatter
def rope_f32(pos):
    """The kernel's RoPE angle in f32: f_i = v_exp(f32(i) * literal), a = f32(pos) * f_i, revolutions
    = a * (1/2pi), v_fract, then cos/sin of the revolutions (exact here)."""
    i = np.arange(64, dtype=F32)
    f = np.exp2((i * ROPE_C).astype(F32).astype(np.float64)).astype(F32)
    a = (pos.astype(F32)[:, None] * f[None, :]).astype(F32)
    rev = (a * INV2PI).astype(F32)
    fr = (rev - np.floor(rev)).astype(np.float64)
    return np.cos(2 * np.pi * fr), np.sin(2 * np.pi * fr)


def rope_f64(pos):
    f = 1e6 ** (-2.0 * np.arange(64) / HD)
    ang = pos.astype(np.float64)[:, None] * f[None, :]
    return np.cos(ang), np.sin(ang)


def qkv_ref(x, pos, qw, kw, is_full, emulate=True):
    """-> q_out [M,16,128], kv rows [M, 4, 128] (K heads 0..1 normed+roped, V heads 2..3 raw)."""
    xd = x.astype(np.float64)
    qk = xd[:, : NQ + NKV]
    if emulate:
        ss = (x[:, : NQ + NKV].astype(F32) ** 2).sum(-1, dtype=np.float64).astype(F32)
        r = (1.0 / np.sqrt((ss * F32(1 / 128) + F32(1e-12)).astype(F32).astype(np.float64))).astype(F32)
        y = (x[:, : NQ + NKV] * r[..., None]).astype(F32)
        y[:, :NQ] = (y[:, :NQ] * qw).astype(F32)
        y[:, NQ:] = (y[:, NQ:] * kw).astype(F32)
        y = y.astype(np.float64)
    else:
        y = qk / np.sqrt((qk * qk).mean(-1, keepdims=True) + 1e-12)
        y[:, :NQ] *= qw
        y[:, NQ:] *= kw
    if not is_full:
        c, s = rope_f32(pos) if emulate else rope_f64(pos)
        c, s = c[:, None, :], s[:, None, :]
        e, o = y[..., 0::2].copy(), y[..., 1::2].copy()
        y[..., 0::2], y[..., 1::2] = e * c - o * s, o * c + e * s
        if emulate:
            y = y.astype(F32).astype(np.float64)
    kv = np.concatenate([y[:, NQ:], xd[:, NQ + NKV :]], 1)
    return y[:, :NQ], kv


def test_qkv(a, rng, kind, is_full, big_pos=False, bf16=False):
    """bf16: null scale pools, K / V pools bf16[page, 16, n_kv, 128] (sliding-window layers)."""
    reqs = scenario(kind, rng)
    if big_pos:  # long-context positions: the f32 RoPE phase error grows with position (reported)
        reqs = [(int(rng.integers(100_000, 200_000)) // 16 * 16 + c % 16, n) for c, n in reqs]
    b = Batch(reqs, rng, 0)
    M = b.M
    pos = b.tok_pos
    hg = np.exp(rng.standard_normal((1, NQ + 2 * NKV, 1)) * 0.7)
    tg = np.exp(rng.standard_normal((M, 1, 1)) * 0.3)
    x = (rng.standard_normal((M, NQ + 2 * NKV, HD)) * hg * tg).astype(F32)
    x[0, 0, 5] *= 30  # an outlier dimension
    qw = (1 + 0.2 * rng.standard_normal(HD)).astype(F32)
    kw = (1 + 0.2 * rng.standard_normal(HD)).astype(F32)
    bt = b.bt.copy()
    skip_tok = []
    if M >= 8:  # unmapped page (0xFFFFFFFF): those tokens write no KV
        t = M - 1
        bt[b.tok_slot[t], b.tok_pos[t] >> 4] = 0xFFFFFFFF
        skip_tok = [
            i for i in range(M) if b.tok_slot[i] == b.tok_slot[t] and (b.tok_pos[i] >> 4) == (b.tok_pos[t] >> 4)
        ]
    meta = (pos.astype(np.uint64) | (b.tok_slot.astype(np.uint64) << np.uint64(32))).astype(np.uint64)
    tag = f"qkv_{kind}_{'global' if is_full else 'swa'}{'_bigpos' if big_pos else ''}{'_bf16' if bf16 else ''}"
    print(
        f"  M={M}, pos {pos.min()}..{pos.max()}, {'NoPE' if is_full else 'RoPE'}, {len(skip_tok)} tokens on an unmapped page"
    )
    pool_b = b.n_pool * PAGE * NKV * HD * (2 if bf16 else 1)
    sc_b = b.n_pool * NKV * PAGE * 4
    sp = Spec(a.work, tag)
    sp.buf("qkv", x)
    sp.buf("qout", nbytes=M * NQ * HD * 4, fill=0xFF)
    sp.buf("kp", nbytes=pool_b, fill=0x5A)
    sp.buf("vp", nbytes=pool_b, fill=0x5A)
    sp.buf("meta", meta)
    sp.buf("bt", bt)
    sp.buf("ksc", nbytes=sc_b, fill=0x5A)
    sp.buf("vsc", nbytes=sc_b, fill=0x5A)
    sp.buf("qw", qw)
    sp.buf("kw", kw)
    args = [
        (0x00, "ptr", "qkv"),
        (0x08, "ptr", "qout"),
        (0x10, "null", 0),
        (0x18, "ptr", "kp"),
        (0x20, "ptr", "vp"),
        (0x28, "ptr", "meta"),
        (0x30, "ptr", "bt"),
        (0x38, "u32", M),
        (0x3C, "u32", NQ),
        (0x40, "u32", NKV),
        (0x44, "u32", int(is_full)),
        (0x48, "u32", b.mpr),
        (0x4C, "f32", 1.0),
        (0x50, "null", 0) if bf16 else (0x50, "ptr", "ksc"),
        (0x58, "null", 0) if bf16 else (0x58, "ptr", "vsc"),
        (0x60, "ptr", "qw"),
        (0x68, "ptr", "kw"),
    ]
    sp.dispatch(a, "k_cb_qkv_rope_paged_kv_fp8_ergo", 256, M, 0, 112, args)
    sp.dump("qout", np.float32, (M, NQ, HD))
    sp.dump("kp", np.uint16 if bf16 else np.uint8, (b.n_pool, PAGE, NKV, HD))
    sp.dump("vp", np.uint16 if bf16 else np.uint8, (b.n_pool, PAGE, NKV, HD))
    sp.dump("ksc", np.float32, (b.n_pool, NKV, PAGE))
    sp.dump("vsc", np.float32, (b.n_pool, NKV, PAGE))
    out = sp.run(a)
    q_e, kv_e = qkv_ref(x, pos, qw, kw, is_full, True)
    q_x, kv_x = qkv_ref(x, pos, qw, kw, is_full, False)
    print(
        f"  f32-emulated vs float64 reference: q max_abs {np.abs(q_e - q_x).max():.3g} (RoPE phase at these positions)"
    )
    if out is None and a.mock:
        out = dict(  # noqa: C408
            qout=q_e.astype(F32),
            kp=np.full((b.n_pool, PAGE, NKV, HD), 0x5A5A if bf16 else 0x5A, np.uint16 if bf16 else np.uint8),
            vp=np.full((b.n_pool, PAGE, NKV, HD), 0x5A5A if bf16 else 0x5A, np.uint16 if bf16 else np.uint8),
            ksc=np.full((b.n_pool, NKV, PAGE), 0x5A5A5A5A, np.uint32).view(F32),
            vsc=np.full((b.n_pool, NKV, PAGE), 0x5A5A5A5A, np.uint32).view(F32),
        )
        for t in range(M):
            if t in skip_tok:
                continue
            pg_, rw_ = int(bt[b.tok_slot[t], b.tok_pos[t] >> 4]), int(b.tok_pos[t] & 15)
            for j, (pn, sn) in enumerate((("kp", "ksc"), ("vp", "vsc"))):
                if bf16:
                    out[pn][pg_, rw_] = bf16_encode(kv_e[t, j * NKV : (j + 1) * NKV].astype(F32))
                    continue
                c_, s_ = quant_row_fp8(kv_e[t, j * NKV : (j + 1) * NKV].astype(F32))
                out[pn][pg_, rw_] = c_
                out[sn][pg_, :, rw_] = s_
    out = mock_out(a, out)
    if out is None:
        return True
    ok = check(f"{tag} q_out vs f32-emulated", out["qout"], q_e, 5e-4, 5e-4)
    report(f"{tag} q_out", out["qout"], q_x)
    live = np.array([i not in skip_tok for i in range(M)])
    tl = np.nonzero(live)[0]
    pg = bt[b.tok_slot[tl], b.tok_pos[tl] >> 4].astype(np.int64)
    rw = b.tok_pos[tl] & 15
    ok_kv = True
    for j, (pname, sname) in enumerate((("kp", "ksc"), ("vp", "vsc"))):
        rows = kv_e[tl][:, j * NKV : (j + 1) * NKV].astype(F32)
        if bf16:
            nm, gb, rb = "KV"[j], out[pname][pg, rw].astype(np.int64), bf16_encode(rows).astype(np.int64)
            df = np.abs(gb - rb)  # K: f32 norm / RoPE rounding can flip the last bf16 bit; V is copied (exact)
            good = df.max() <= (1 if j == 0 else 0) and (df > 0).mean() <= 0.01
            print(
                f"  {'PASS' if good else 'FAIL'} {tag} {nm} bf16 pool: {int((df > 0).sum())}/{df.size} off by one ulp, max {int(df.max())}"
            )
            ok_kv &= bool(good)
            report(f"{tag} {nm}", bf16_decode(out[pname][pg, rw]), kv_x[tl][:, j * NKV : (j + 1) * NKV], gate=0.01)
            continue
        rc, rs = quant_row_fp8(rows)
        gc = out[pname][pg, rw]  # [n, kv, 128]
        gs = out[sname][pg, :, rw]  # [n, kv]
        nm = "K" if j == 0 else "V"
        ok_kv &= fp8_codes_check(f"{tag} {nm} pool codes", gc, rc)
        ok_kv &= check(f"{tag} {nm} scales (amax/440)", gs, rs, 0, 1e-4 if j == 0 else 1e-6)
        report(f"{tag} {nm} dequantized", E4M3[gc] * gs[..., None], kv_x[tl][:, j * NKV : (j + 1) * NKV], gate=0.05)
    # untouched: every pool row not addressed by a live token keeps the 0x5A fill
    touched = np.zeros((b.n_pool, PAGE), bool)
    touched[pg, rw] = True
    keep = all(bool((out[p][~touched] == (0x5A5A if bf16 else 0x5A)).all()) for p in ("kp", "vp"))
    st = np.zeros_like(touched) if bf16 else touched  # BF16 mode writes no scales at all
    keep &= all(bool((out[s].transpose(0, 2, 1)[~st].view(np.uint8) == 0x5A).all()) for s in ("ksc", "vsc"))
    print(f"  {'PASS' if keep else 'FAIL'} {tag} untouched pool rows / scales unchanged ({int((~touched).sum())} rows)")
    return bool(ok and ok_kv and keep)


# ------------------------------------------------------------------ row kernels
def rms_norm(x, w, eps=1e-12):
    x = np.asarray(x, np.float64)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def test_blend(a, rng, M):
    res = (rng.standard_normal((M, HID)) * np.exp(rng.standard_normal((M, 1)))).astype(F32)
    br = (rng.standard_normal((M, HID)) * np.exp(rng.standard_normal((M, 1)))).astype(F32)
    pw, nw = [(1 + 0.2 * rng.standard_normal(HID)).astype(F32) for _ in range(2)]
    bc = (1 / (1 + np.exp(-rng.standard_normal(HID)))).astype(F32)
    rc = np.sqrt(1 - bc.astype(np.float64) ** 2).astype(F32)
    sp = Spec(a.work, f"blend_M{M}")
    for n, v in (("res", res), ("br", br), ("pw", pw), ("bc", bc), ("rc", rc), ("nw", nw)):
        sp.buf(n, v)
    sp.buf("of", nbytes=M * HID * 4, fill=0xFF)
    sp.buf("ob", nbytes=M * HID * 2, u16=0x7FC0)
    args = [
        (0x00, "ptr", "res"),
        (0x08, "ptr", "br"),
        (0x10, "ptr", "pw"),
        (0x18, "ptr", "bc"),
        (0x20, "ptr", "rc"),
        (0x28, "ptr", "nw"),
        (0x30, "ptr", "of"),
        (0x38, "ptr", "ob"),
    ]
    sp.dispatch(a, "k_cb_ergo_blend_norm_rows", 256, M, 32, 64, args)
    for n, dt in (("res", np.float32), ("of", np.float32), ("ob", np.uint16)):
        sp.dump(n, dt, (M, HID))
    out = sp.run(a)
    r_res = bc * rms_norm(br, pw) + rc * res.astype(np.float64)
    r_out = rms_norm(r_res, nw)
    if out is None and a.mock:
        out = dict(res=r_res.astype(F32), of=r_out.astype(F32), ob=bf16_encode(r_out.astype(F32)))  # noqa: C408
    out = mock_out(a, out)
    if out is None:
        return True
    ok = check(f"blend M={M} residual (in place)", out["res"], r_res, 1e-5, 1e-5)
    ok &= check(f"blend M={M} out_f32", out["of"], r_out, 1e-5, 1e-5)
    ok &= check(f"blend M={M} out_bf16 = bf16(out_f32)", bf16_decode(out["ob"]), bf16_round(out["of"]), 0, 0)
    return ok


def test_normacc(a, rng, M, w=1.0):
    acc = rng.standard_normal((M, HID)).astype(F32)
    x = (rng.standard_normal((M, HID)) * np.exp(rng.standard_normal((M, 1)))).astype(F32)
    sc = (1 + 0.2 * rng.standard_normal(HID)).astype(F32)
    sp = Spec(a.work, f"normacc_M{M}")
    sp.buf("acc", acc)
    sp.buf("x", x)
    sp.buf("sc", sc)
    sp.dispatch(
        a,
        "k_cb_ergo_norm_accum_rows",
        256,
        M,
        32,
        32,
        [(0x00, "ptr", "acc"), (0x08, "ptr", "x"), (0x10, "ptr", "sc"), (0x18, "f32", w), (0x1C, "u32", HID)],
        timed=False,
    )  # accumulates in place: not re-runnable on the same check data
    sp.dump("acc", np.float32, (M, HID))
    out = sp.run(a)
    ref = acc.astype(np.float64) + rms_norm(x, sc) * w
    if out is None and a.mock:
        out = dict(acc=ref.astype(F32))  # noqa: C408
    out = mock_out(a, out)
    if out is None:
        return True
    return check(f"norm_accum M={M} w={w}", out["acc"], ref, 1e-5, 1e-5)


# ------------------------------------------------------------------ MoE routing + bucket layout
def route(M, rng, n_local, rank=None):
    """Sigmoid top-8 over 256 experts with skewed popularity (hot experts), EP4 rank's local ids (-1 off-GPU)."""
    pop = rng.standard_normal(NEXP) * 0.8
    logits = rng.standard_normal((M, NEXP)) + pop[None]
    s = 1 / (1 + np.exp(-logits))
    ids = np.argsort(-s, 1, kind="stable")[:, :TOPK]
    w = np.take_along_axis(s, ids, 1)
    w = (w / w.sum(1, keepdims=True) * math.sqrt(8)).astype(F32)
    if rank is None:  # the busiest rank (M = 1 must route something here)
        rank = int(np.argmax([((ids >= r * 64) & (ids < r * 64 + 64)).sum() for r in range(4)]))
    loc = np.where((ids >= rank * 64) & (ids < rank * 64 + 64), ids - rank * 64, -1)
    if n_local < 64:  # reduced expert count (--moe-experts): fold local ids
        loc = np.where(loc >= 0, loc % n_local, -1)
        for m in range(M):  # keep (token, expert) unique
            seen = set()
            for k in range(TOPK):
                if loc[m, k] >= 0:
                    if loc[m, k] in seen:
                        loc[m, k] = -1
                    seen.add(loc[m, k])
    return loc.astype(np.int32), w


def bucket(loc, n_local=64):
    """k_cb_moe_bucket_fast (MS_SPX_TP4, pack_valid = 1): experts ascending, tokens ascending within an
    expert, 16-row tiles; tile_local_e = e | valid << 8 (valid 1..16), -1 past the last tile;
    tile_tok_ids -1 padded; tok_tile_slot[m, k] = tile * 16 + row or -1; meta[0] = tiles."""
    M = loc.shape[0]
    max_tiles = (M * 8 + 15) // 16 + 64
    te = np.full(max_tiles, -1, np.int32)
    tt = np.full(max_tiles * 16, -1, np.int32)
    slot = np.full(loc.shape, -1, np.int32)
    n = 0
    for e in range(n_local):
        mm, kk = np.nonzero(loc == e)
        for i in range(0, len(mm), 16):
            v = min(16, len(mm) - i)
            te[n] = e | (v << 8)
            tt[n * 16 : n * 16 + v] = mm[i : i + v]
            slot[mm[i : i + v], kk[i : i + v]] = n * 16 + np.arange(v)
            n += 1
    return te, tt, slot, n, max_tiles


def test_normscatter(a, rng, M):
    loc, w = route(M, rng, 64)
    te, tt, slot, n, max_tiles = bucket(loc)  # noqa: RUF059
    dn = np.full((max_tiles * 16, HID), np.nan, F32)  # unused rows NaN: a wrong slot read shows
    for t in range(n):
        v = te[t] >> 8
        dn[t * 16 : t * 16 + v] = rng.standard_normal((v, HID)) * np.exp(rng.standard_normal((v, 1)))
    en = (1 + 0.2 * rng.standard_normal((64, HID))).astype(F32)
    sp = Spec(a.work, f"normscatter_M{M}")
    sp.buf("dn", dn)
    sp.buf("slot", slot)
    sp.buf("w", w)
    sp.buf("en", en)
    sp.buf("te", te)
    sp.buf("out", nbytes=M * HID * 2, u16=0x7FC0)
    args = [
        (0x00, "ptr", "out"),
        (0x08, "ptr", "dn"),
        (0x10, "ptr", "slot"),
        (0x18, "ptr", "w"),
        (0x20, "ptr", "en"),
        (0x28, "ptr", "te"),
        (0x30, "u32", M),
        (0x34, "f32", 1e-12),
        (0x38, "null", 0),
    ]
    sp.dispatch(a, "k_cb_ergo_moe_norm_scatter_bf16", 256, M, 32, 64, args)
    sp.dump("out", np.uint16, (M, HID))
    out = sp.run(a)
    ref = np.zeros((M, HID))
    for m in range(M):
        for k in range(TOPK):
            s = slot[m, k]
            if s >= 0:
                ref[m] += float(w[m, k]) * rms_norm(dn[s], en[te[s >> 4] & 0xFF])
    print(f"  {n} tiles, {int((slot >= 0).sum())} local routes, {int((slot < 0).all(1).sum())} tokens with none")
    if out is None and a.mock:
        out = dict(out=bf16_encode(ref))  # noqa: C408
    out = mock_out(a, out)
    if out is None:
        return True
    rms = np.sqrt((ref**2).mean(1, keepdims=True)) + 1e-30
    return check(f"moe_norm_scatter M={M}", bf16_decode(out["out"]), ref, 2e-3 * rms, 8e-3)


# ------------------------------------------------------------------ MoE expert GEMMs
class MoeWeights:
    """Random MXFP4 expert weights for all local experts (raw checkpoint layout), written once per run."""

    def __init__(self, a, rng, n_local):
        self.n = n_local
        d = Path(a.work) / "moe_weights"
        d.mkdir(parents=True, exist_ok=True)
        t0 = _time.time()
        self.wu = rng.integers(0, 256, (n_local, INTER, HID // 2), dtype=np.uint8)
        self.wus = rng.integers(118, 123, (n_local, INTER, HID // 32), dtype=np.uint8)
        self.wd = rng.integers(0, 256, (n_local, HID, INTER // 2), dtype=np.uint8)
        self.wds = rng.integers(119, 124, (n_local, HID, INTER // 32), dtype=np.uint8)
        self.paths = {}
        # the kernels address 64 experts' strides; fewer experts -> the buffer still spans what is used
        for nm in ("wu", "wus", "wd", "wds"):
            p = d / f"{nm}.in"
            getattr(self, nm).tofile(p)
            self.paths[nm] = (p, getattr(self, nm).nbytes)
        print(
            f"  expert weights: {n_local} experts, {sum(v[1] for v in self.paths.values()) / 2**30:.2f} GiB "
            f"written in {_time.time() - t0:.1f} s"
        )
        self.cache = {}

    def deq(self, which, e):
        key = (which, e)
        if key not in self.cache:
            if len(self.cache) > 4:
                self.cache.clear()
            if which == "up":
                self.cache[key] = mxfp4_dequant(self.wu[e], self.wus[e]).astype(np.float32)
            else:
                self.cache[key] = mxfp4_dequant(self.wd[e], self.wds[e]).astype(np.float32)
        return self.cache[key]


def pick_slots(te, n, full, cap=128, rng=None):
    if full or n <= cap:
        return list(range(n))
    ex = te[:n] & 0xFF
    valid = te[:n] >> 8
    chosen = {int(ex[0]), int(ex[n - 1])}
    part = [int(ex[t]) for t in range(n) if valid[t] < 16]
    chosen |= set(part[:3])
    hot = np.bincount(ex, minlength=64).argmax()
    chosen.add(int(hot))
    while len(chosen) < 8 and len(chosen) < len(set(ex.tolist())):
        chosen.add(int(rng.choice(ex)))
    return [t for t in range(n) if int(ex[t]) in chosen]


def test_moe(a, rng, M, W):
    loc, _ = route(M, rng, W.n)
    te, tt, slot, n, max_tiles = bucket(loc, W.n)  # noqa: RUF059
    xf = (rng.standard_normal((M, HID)) * np.exp(rng.standard_normal((M, 1)) * 0.3)).astype(F32)  # x_norm
    aq, asc = mxfp4_quant(xf)  # stands in for k_quant_mxfp4 (any valid MXFP4 rows serve as input)
    tag = f"moe_M{M}"
    valid = te[:n] >> 8
    print(
        f"  M={M}: {int((loc >= 0).sum())} local routes over {len(set((te[:n] & 0xFF).tolist()))} experts -> {n} tiles "
        f"({int((valid < 16).sum())} partial), max_tiles {max_tiles}"
    )
    sp = Spec(a.work, tag)
    for nm, (p, nb) in W.paths.items():
        sp.buf(nm, path=p, nbytes=nb)
    sp.buf("aq", aq)
    sp.buf("asc", asc)
    sp.buf("te", te)
    sp.buf("tt", tt)
    sp.buf("meta", np.array([n, 0, 0, 0], np.uint32))
    sp.buf("mq", nbytes=max_tiles * 16 * INTER // 2, fill=0x77)
    sp.buf("ms", nbytes=max_tiles * 16 * INTER // 32, fill=0xFF)  # e8m0 NaN: unwritten scale rows show
    sp.buf("dn", nbytes=max_tiles * 16 * HID * 4, fill=0xFF)
    up = [
        (0x00, "ptr", "mq"),
        (0x08, "ptr", "ms"),
        (0x10, "ptr", "aq"),
        (0x18, "ptr", "asc"),
        (0x20, "ptr", "wu"),
        (0x28, "ptr", "wus"),
        (0x30, "null", 0),
        (0x38, "null", 0),
        (0x40, "ptr", "te"),
        (0x48, "u32", 16),
        (0x4C, "u32", INTER),
        (0x50, "u32", HID),
        (0x54, "u32", INTER * HID // 2),
        (0x58, "u32", INTER * HID // 32),
        (0x5C, "u32", 0),
        (0x60, "ptr", "meta"),
        (0x68, "ptr", "tt"),
    ]
    dn = [
        (0x00, "ptr", "dn"),
        (0x08, "ptr", "mq"),
        (0x10, "ptr", "ms"),
        (0x18, "ptr", "wd"),
        (0x20, "ptr", "wds"),
        (0x28, "ptr", "te"),
        (0x30, "u32", 16),
        (0x34, "u32", HID),
        (0x38, "u32", INTER),
        (0x3C, "u32", 16 * INTER // 2),
        (0x40, "u32", 16 * INTER // 32),
        (0x44, "u32", HID * INTER // 2),
        (0x48, "u32", HID * INTER // 32),
        (0x4C, "u32", 0),
        (0x50, "ptr", "meta"),
        (0x58, "null", 0),
    ]
    sp.dispatch(a, "k_cb_moe_up_relu2_mxfp4_persist_tk512_ergo", 32, 2560, 34816, 112, up)
    sp.dispatch(a, "k_cb_moe_dn_mxfp4_persist_tk512_ergo", 64, 1024, 43008, 96, dn)
    sp.dump("mq", np.uint8, (max_tiles, 16, INTER // 2))
    sp.dump("ms", np.uint8, (max_tiles, 16, INTER // 32))
    sp.dump("dn", np.float32, (max_tiles, 16, HID))
    wb = len(set((te[:n] & 0xFF).tolist())) * (INTER * HID // 2 + INTER * HID // 32)
    print(f"  weight bytes a GEMM {wb / 1e9:.2f} GB: HBM floor {wb / 16.5e12 * 1e6:.0f} us at 16.5 TB/s")
    out = sp.run(a)

    slots = pick_slots(te, n, a.full, rng=rng)
    print(f"  checking {len(slots)}/{n} tiles{' (sampled by expert; --full checks all)' if len(slots) < n else ''}")
    ad = mxfp4_dequant(aq, asc)
    ok = True
    errs = dict(up_q=[], up_f=[], dn=[], dn_chain=[], chain_f=[])  # noqa: C408
    t0 = _time.time()
    if out is None and a.mock:
        out = dict(  # noqa: C408
            mq=np.full((max_tiles, 16, INTER // 2), 0x77, np.uint8),
            ms=np.full((max_tiles, 16, INTER // 32), 0xFF, np.uint8),
            dn=np.full((max_tiles, 16, HID), np.nan, F32),
        )
        mock = True
    else:
        mock = False
    for t in slots:
        e, v = int(te[t] & 0xFF), int(te[t] >> 8)
        toks = tt[t * 16 : t * 16 + v]
        wu = W.deq("up", e)
        acc = ad[toks].astype(np.float64) @ wu.T.astype(np.float64)
        h = np.maximum(acc, 0) ** 2
        rq, rs = mxfp4_quant(h.astype(F32))
        h_f = np.maximum(xf[toks].astype(np.float64) @ wu.T.astype(np.float64), 0) ** 2  # no activation quant
        wd = W.deq("dn", e)
        ref_chain = mxfp4_dequant(rq, rs) @ wd.T.astype(np.float64)
        f_chain = h_f @ wd.T.astype(np.float64)
        if mock:
            out["mq"][t, :v], out["ms"][t, :v] = rq, rs
            out["dn"][t, :v] = ref_chain
        if out is None:
            if t == slots[0]:
                print(
                    f"  (dry run) tile {t}: expert {e}, {v} rows; up quantized vs float64 rel_L2 "
                    f"{np.linalg.norm(mxfp4_dequant(rq, rs) - h_f) / np.linalg.norm(h_f):.3g}; "
                    f"chain rel_L2 {np.linalg.norm(ref_chain - f_chain) / np.linalg.norm(f_chain):.3g}"
                )
            continue
        gq, gs = out["mq"][t, :v], out["ms"][t, :v]
        gdq = mxfp4_dequant(gq, gs)
        # tolerance: one E2M1 step at the larger of the two block scales
        scl = np.exp2(np.maximum(gs, rs).astype(np.float64) - 127)
        units = np.abs(h) / np.repeat(np.exp2(rs.astype(np.float64) - 127), 32, -1)
        tol = 1.01 * np.repeat(scl, 32, -1) * fp4_step_units(units)
        sc_d = np.abs(gs.astype(np.int32) - rs.astype(np.int32))
        cq = np.stack([gq & 15, gq >> 4], -1).reshape(v, -1)
        cr = np.stack([rq & 15, rq >> 4], -1).reshape(v, -1)
        code_eq = float((cq == cr).mean())
        okt = check(
            f"{tag} up tile {t} (e{e}, {v} rows) dequant vs same-quantizer ref",
            gdq,
            mxfp4_dequant(rq, rs),
            tol,
            0,
            quiet=True,
        )
        okt &= bool(sc_d.max() <= 1) and float((sc_d > 0).mean()) <= 0.01 and code_eq >= 0.99
        if not okt:
            print(
                f"  FAIL {tag} up tile {t}: scales exact {float((sc_d == 0).mean()):.4f} (max diff {int(sc_d.max())}), "
                f"codes exact {code_eq:.4f}"
            )
        ok &= okt
        errs["up_q"].append(code_eq)
        errs["up_f"].append(np.linalg.norm(gdq - h_f) / max(np.linalg.norm(h_f), 1e-30))
        # down on the GPU's own up output (isolates dn), then the chain
        rdn = gdq @ wd.T.astype(np.float64)
        gdn = out["dn"][t, :v].astype(np.float64)
        rms = np.sqrt((rdn**2).mean()) + 1e-30
        okd = check(f"{tag} dn tile {t} (e{e}) on GPU up output", gdn, rdn, 1e-3 * rms, 1e-3, quiet=True)
        ok &= okd
        errs["dn"].append(np.abs(gdn - rdn).max() / rms)
        errs["dn_chain"].append(np.linalg.norm(gdn - ref_chain) / max(np.linalg.norm(ref_chain), 1e-30))
        errs["chain_f"].append(np.linalg.norm(gdn - f_chain) / max(np.linalg.norm(f_chain), 1e-30))
        if not ok and not a.full:
            break
    print(f"  references {_time.time() - t0:.1f} s")
    out = mock_out(a, out)
    if out is None:
        return True
    print(
        f"  {'PASS' if ok else 'FAIL'} {tag}: up codes exact (min over tiles) {min(errs['up_q']):.4f}; "
        f"dn max_abs/rms (max over tiles) {max(errs['dn']):.3g}"
    )
    print(
        f"  INFO {tag} up (GPU, MXFP4 out) vs float64 unquantized-activation h: rel_L2 mean {np.mean(errs['up_f']):.3g}"
    )
    print(
        f"  INFO {tag} dn vs same-quantizer chain rel_L2 mean {np.mean(errs['dn_chain']):.3g}; "
        f"vs float64 chain (no activation quant) {np.mean(errs['chain_f']):.3g}"
    )
    # rows >= valid must not be written (header claim): their scale bytes keep the 0xFF fill
    pad_ok = all(bool((out["ms"][t, int(te[t] >> 8) :] == 0xFF).all()) for t in range(n))
    pad_ok &= bool((out["ms"][n:] == 0xFF).all())
    print(f"  {'PASS' if pad_ok else 'FAIL'} {tag} rows past valid and slots past meta[0] untouched")
    return bool(ok and pad_ok)


# ------------------------------------------------------------------ tep4 A8W4 MoE path (MOE_TEP4.md)
# Engine with -DERGO_MOE_TEP4: k_cb_quant_mxfp8_bf16_ergo -> k_cb_moe_bucket_fast (BM 16, pack_valid 0) or
# k_cb_moe_bucket_m32_ergo (BM 32) -> tep4 ergo_moe_up_m{BM}_n128_k512_b2 -> ergo_moe_dn_m{BM}_n128_k512_b2 ->
# k_cb_ergo_moe_norm_scatter_y16_ergo. Weights: the loader's host relayout (serve/ergo_moe_shuffle.inc).
T4_KERNELS = ERGO / "tep4" / "kernels"
T4_M32_MIN_M = 256  # ergo_batch.asm ERGO_T4_M32_MIN_M


def t4_iface(name):
    """Launch geometry and kernarg offsets of a tep4 image from its hsaco2plasm interface file."""
    txt = (T4_KERNELS / f"{name}.inc").read_text()
    pre = name.upper() + "_"
    return {
        m.group(1)[len(pre) :]: int(m.group(2))
        for m in re.finditer(r"^%define\s+(\w+)\s+(\d+)", txt, re.MULTILINE)
        if m.group(1).startswith(pre)
    }


def t4_max_tiles(M, bm):
    """ergo_batch.asm [rsp+64]: min((P + 64 (BM-1)) >> log2 BM, 64 ceil(M / BM), P), P = 8M."""
    P = 8 * M
    return min((P + 64 * (bm - 1)) // bm, 64 * ((M + bm - 1) // bm), P)


def mx_scale_e(amax):
    """vLLM Ergo MXFP8 rule (tep4 ergo_ag_consume_mx): scale = ceil_pow2(amax / 448), code >= 1."""
    u = (np.asarray(amax, np.float32) * f32c(0x3B124925)).astype(np.float32).view(np.uint32)
    e = (u >> 23) & 255
    e = np.where(((u & 0x7FFFFF) != 0) & (e < 254), e + 1, e)
    return np.maximum(e, 1).astype(np.uint8)


def mxfp8_quant(v):
    """f32 [r, c] -> (e4m3 [r, c], e8m0 [r, c/32]); q = e4m3_rne(v * 2^(127 - e))."""
    v = np.asarray(v, np.float32)
    r, c = v.shape
    g = v.reshape(r, c // 32, 32)
    e = mx_scale_e(np.abs(g).max(-1))
    q = e4m3_encode(g.astype(np.float64) * np.exp2(127.0 - e.astype(np.float64))[..., None])
    return q.reshape(r, c), e


def mxfp8_dequant(q, e):
    r, c = q.shape
    return (E4M3[q].reshape(r, c // 32, 32) * np.exp2(e.astype(np.float64) - 127.0)[..., None]).reshape(r, c)


def t4_shuffle_w(wb):
    """[E, N, K/2] -> [E, N/16, K/2/16, 16, 16] (tep4 hwtest shuffle_w)."""
    E, N, KB = wb.shape
    return np.ascontiguousarray(wb.reshape(E, N // 16, 16, KB // 16, 16).transpose(0, 1, 3, 2, 4))


def t4_shuffle_ws(ws):
    """[E, N, K/32] -> [E, N/32, K/32/4, 32, 4] (tep4 hwtest shuffle_ws, GFX1250 n32k4)."""
    E, N, KS = ws.shape
    return np.ascontiguousarray(ws.reshape(E, N // 32, 32, KS // 4, 4).transpose(0, 1, 3, 2, 4))


def bucket_bm(loc, bm, max_tiles, n_local=64):
    """k_cb_moe_bucket_fast / _m32_ergo with pack_valid = 0: tile_local_e = e (-1 past the last tile)."""
    M = loc.shape[0]  # noqa: F841
    te = np.full(max_tiles, -1, np.int32)
    tt = np.full(max_tiles * bm, -1, np.int32)
    slot = np.full(loc.shape, -1, np.int32)
    n = 0
    for e in range(n_local):
        mm, kk = np.nonzero(loc == e)
        for i in range(0, len(mm), bm):
            v = min(bm, len(mm) - i)
            te[n] = e
            tt[n * bm : n * bm + v] = mm[i : i + v]
            slot[mm[i : i + v], kk[i : i + v]] = n * bm + np.arange(v)
            n += 1
    assert n <= max_tiles, (n, max_tiles)
    return te, tt, slot, n


class T4Weights:
    """The MoeWeights expert weights in the tep4 layout (what the -DERGO_MOE_TEP4 loader writes to VRAM)."""

    def __init__(self, a, W):
        d = Path(a.work) / "moe_weights"
        d.mkdir(parents=True, exist_ok=True)
        t0 = _time.time()
        self.paths = {}
        for nm, fn in (("wu", t4_shuffle_w), ("wus", t4_shuffle_ws), ("wd", t4_shuffle_w), ("wds", t4_shuffle_ws)):
            arr = fn(getattr(W, nm))
            p = d / f"{nm}_t4.in"
            arr.tofile(p)
            self.paths[nm] = (p, arr.nbytes)
            del arr
        print(f"  tep4-layout expert weights written in {_time.time() - t0:.1f} s")


def build_shuffle_lib(a):
    """serve/ergo_moe_shuffle.inc (the loader's host relayout) as a shared object for ctypes, or None."""
    nasm = shutil.which("nasm") or str(Path.home() / "plasm_work/tools/nasm/usr/bin/nasm")
    if not Path(nasm).exists() or not shutil.which("ld"):
        return None
    d = Path(a.work) / "t4shuffle"
    d.mkdir(parents=True, exist_ok=True)
    (d / "wrap.asm").write_text(
        "bits 64\ndefault rel\nsection .text\nglobal ergo_shuffle_w16\nglobal ergo_shuffle_ws\n"
        '%include "ergo_moe_shuffle.inc"\n'
    )
    subprocess.run(
        [nasm, "-f", "elf64", "-Wall", "-Werror", f"-I{SERVE}/", str(d / "wrap.asm"), "-o", str(d / "s.o")], check=True
    )
    subprocess.run(["ld", "-shared", "-z", "noexecstack", "-o", str(d / "libshuf.so"), str(d / "s.o")], check=True)
    return d / "libshuf.so"


def test_t4shuffle(a, rng):
    """CPU only (runs in --dry-run): the loader's x86 relayout == the tep4 hwtest numpy relayout."""
    import ctypes

    so = build_shuffle_lib(a)
    if so is None:
        print("  SKIP t4shuffle: nasm or ld not found")
        return True
    lib = ctypes.CDLL(str(so))
    V, U = ctypes.c_void_p, ctypes.c_uint64
    ok = True
    for nm, fn, ref, shp in (
        ("W up (K/2 = 4096)", lib.ergo_shuffle_w16, t4_shuffle_w, (2, 4096, 4096)),
        ("W down (K/2 = 2048)", lib.ergo_shuffle_w16, t4_shuffle_w, (3, 8192, 2048)),
        ("scales up (K/32 = 256)", lib.ergo_shuffle_ws, t4_shuffle_ws, (2, 4096, 256)),
        ("scales down (K/32 = 128)", lib.ergo_shuffle_ws, t4_shuffle_ws, (3, 8192, 128)),
    ):
        src = rng.integers(0, 256, shp, dtype=np.uint8)
        dst = np.zeros_like(src)
        t0 = _time.time()
        fn(V(dst.ctypes.data), V(src.ctypes.data), U(src.nbytes), U(shp[2]))
        dt = _time.time() - t0
        good = bool(np.array_equal(dst.reshape(-1), ref(src).reshape(-1)))
        print(
            f"  {'PASS' if good else 'FAIL'} loader relayout {nm}: {src.nbytes / 2**20:.0f} MiB, {src.nbytes / dt / 1e9:.1f} GB/s host"
        )
        ok &= good
    return ok


def t4_scatter_ref(y16, slot, w, en, te, bm):
    """k_cb_ergo_moe_norm_scatter_y16_ergo in float64: sum_k w * RMSNorm(y[slot]) * exp_norm[e]."""
    y = bf16_decode(y16)
    ref = np.zeros((slot.shape[0], HID))
    for m in range(slot.shape[0]):
        for k in range(TOPK):
            s = int(slot[m, k])
            if s >= 0:
                ref[m] += float(w[m, k]) * rms_norm(y[s], en[te[s // bm]])
    return ref


def t4_kname(a, k):
    """A tep4 image from --build if the patched Makefile put it there, else from ergo/tep4/build."""
    return k if (Path(a.build) / f"{k}.bin").exists() else str(ERGO / "tep4" / "build" / k)


def test_moe_tep4(a, rng, M, W, T4, bm):
    """Engine MoE chain on the tep4 kernels: quant -> bucket -> up -> down -> norm/scatter, each stage checked on
    the GPU's own inputs (isolates the stage), plus a float64 report of the chain."""
    loc, w = route(M, rng, W.n)
    xf = (rng.standard_normal((M, HID)) * np.exp(rng.standard_normal((M, 1)) * 0.3)).astype(F32)
    xb = bf16_encode(xf)  # x_bf16, the engine's normed layer input
    max_tiles = t4_max_tiles(M, bm)
    te, tt, slot, n = bucket_bm(loc, bm, max_tiles, W.n)
    rows = max_tiles * bm
    en = (1 + 0.2 * rng.standard_normal((64, HID))).astype(F32)  # expert_output_norm.scale
    cfg = a.t4_cfg if bm >= 64 else "n128_k512_b2"  # BM 16 / 32: the images the engine uses
    bn = int(cfg.split("_")[0][1:])
    up_k, dn_k = f"ergo_moe_up_m{bm}_{cfg}", f"ergo_moe_dn_m{bm}_{cfg}"
    ui, di = t4_iface(up_k), t4_iface(dn_k)
    live = sorted(set(te[:n].tolist()))
    tag = f"moe_tep4_M{M}_bm{bm}"
    print(
        f"  M={M} BM={bm}: {int((loc >= 0).sum())} local routes over {len(live)} experts -> {n} tiles "
        f"(max_tiles {max_tiles}: {max_tiles * (INTER // bn)} up / {max_tiles * (HID // bn)} down workgroups, {cfg})"
    )
    sp = Spec(a.work, tag)
    for nm, (p, nb) in T4.paths.items():
        sp.buf(nm, path=p, nbytes=nb)
    sp.buf("xb", xb)
    sp.buf("topk", loc.astype(np.int32))
    sp.buf("tw", w.astype(F32))
    sp.buf("en", en)
    sp.buf("xq", nbytes=M * HID, fill=0x7F)
    sp.buf("xs", nbytes=M * HID // 32, fill=0xFF)
    sp.buf("te", nbytes=max_tiles * 4, fill=0x5A)
    sp.buf("tt", nbytes=rows * 4, fill=0x5A)
    sp.buf("slot", nbytes=M * TOPK * 4, fill=0x5A)
    sp.buf("meta", nbytes=64, fill=0x5A)
    sp.buf("inter", nbytes=rows * INTER, fill=0x7F)  # e4m3 NaN: unwritten rows show
    sp.buf("inter_s", nbytes=rows * INTER // 32, fill=0xFF)
    sp.buf("y", nbytes=rows * HID * 2, fill=0xFF)
    sp.buf("out", nbytes=M * HID * 2, u16=0x7FC0)
    sp.dispatch(
        a,
        "k_cb_quant_mxfp8_bf16_ergo",
        256,
        M,
        0,
        32,
        [(0x00, "ptr", "xq"), (0x08, "ptr", "xs"), (0x10, "ptr", "xb"), (0x18, "u32", M), (0x1C, "u32", 0)],
    )
    sp.dispatch(
        a,
        "k_cb_moe_bucket_fast" if bm == 16 else f"k_cb_moe_bucket_m{bm}_ergo",
        256,
        64,
        2048,
        64,
        [
            (0x00, "ptr", "topk"),
            (0x08, "ptr", "te"),
            (0x10, "ptr", "tt"),
            (0x18, "ptr", "slot"),
            (0x20, "ptr", "meta"),
            (0x28, "u32", M),
            (0x2C, "u32", max_tiles),
            (0x30, "u32", 0),
            (0x34, "u32", 0),
            (0x38, "null", 0),
        ],
    )
    common = lambda k: [
        (k["KA_TILEE"], "ptr", "te"),
        (k["KA_TILETOK"], "ptr", "tt"),
        (k["KA_META"], "ptr", "meta"),
        (k["KA_MAX_TILES"], "u32", max_tiles),
        (k["KA_N_X_ROWS"], "u32", M),
        (k["KA_GLOBAL_SCRATCH"], "null", 0),
        (k["KA_PROFILE_SCRATCH"], "null", 0),
    ]
    sp.dispatch(
        a,
        t4_kname(a, up_k),
        ui["BLOCK_X"],
        max_tiles * (INTER // bn),
        ui["LDS"],
        ui["KARG_SIZE"],
        [
            (ui["KA_Y"], "ptr", "inter"),
            (ui["KA_YS"], "ptr", "inter_s"),
            (ui["KA_X"], "ptr", "xq"),
            (ui["KA_XS"], "ptr", "xs"),
            (ui["KA_W"], "ptr", "wu"),
            (ui["KA_WS"], "ptr", "wus"),
        ]
        + common(ui),
    )
    sp.dispatch(
        a,
        t4_kname(a, dn_k),
        di["BLOCK_X"],
        max_tiles * (HID // bn),
        di["LDS"],
        di["KARG_SIZE"],
        [
            (di["KA_Y"], "ptr", "y"),
            (di["KA_X"], "ptr", "inter"),
            (di["KA_XS"], "ptr", "inter_s"),
            (di["KA_W"], "ptr", "wd"),
            (di["KA_WS"], "ptr", "wds"),
        ]
        + common(di),
    )
    sp.dispatch(
        a,
        "k_cb_ergo_moe_norm_scatter_y16_ergo",
        256,
        M,
        256,
        64,
        [
            (0x00, "ptr", "out"),
            (0x08, "ptr", "y"),
            (0x10, "ptr", "slot"),
            (0x18, "ptr", "tw"),
            (0x20, "ptr", "en"),
            (0x28, "ptr", "te"),
            (0x30, "u32", M),
            (0x34, "f32", 1e-12),
            (0x38, "u32", bm.bit_length() - 1),
            (0x3C, "u32", 0),
        ],
    )
    for nm, dt, sh in (
        ("xq", np.uint8, (M, HID)),
        ("xs", np.uint8, (M, HID // 32)),
        ("te", np.int32, (max_tiles,)),
        ("tt", np.int32, (rows,)),
        ("slot", np.int32, (M, TOPK)),
        ("meta", np.int32, (16,)),
        ("inter", np.uint8, (rows, INTER)),
        ("inter_s", np.uint8, (rows, INTER // 32)),
        ("y", np.uint16, (rows, HID)),
        ("out", np.uint16, (M, HID)),
    ):
        sp.dump(nm, dt, sh)
    wb = len(live) * (INTER * HID // 2 + INTER * HID // 32)
    print(f"  weight bytes a GEMM {wb / 1e9:.2f} GB: HBM floor {wb / 16.5e12 * 1e6:.0f} us at 16.5 TB/s")
    out = sp.run(a)

    rq, rs = mxfp8_quant(bf16_decode(xb).astype(F32))
    slots = pick_slots(te, n, a.full, rng=rng) if n else []
    if out is None and a.mock:  # references fed back as dumps (exercises the comparisons)
        out = dict(xq=rq, xs=rs, te=te, tt=tt.copy(), slot=slot, meta=np.array([n] + [0x5A5A5A5A] * 15, np.int32))  # noqa: C408
        out["inter"] = np.full((rows, INTER), 0x7F, np.uint8)
        out["inter_s"] = np.full((rows, INTER // 32), 0xFF, np.uint8)
        out["y"] = np.zeros((rows, HID), np.uint16)
        xd = mxfp8_dequant(rq, rs)
        for t in range(n):
            v = int((tt[t * bm : (t + 1) * bm] >= 0).sum())
            toks = tt[t * bm : t * bm + v]
            out["inter"][t * bm : (t + 1) * bm] = 0
            h = np.maximum(xd[toks] @ W.deq("up", int(te[t])).T.astype(np.float64), 0) ** 2
            q, s = mxfp8_quant(h.astype(F32))
            out["inter"][t * bm : t * bm + v], out["inter_s"][t * bm : t * bm + v] = q, s
            out["y"][t * bm : t * bm + v] = bf16_encode(
                mxfp8_dequant(q, s) @ W.deq("dn", int(te[t])).T.astype(np.float64)
            )
        out["out"] = bf16_encode(t4_scatter_ref(out["y"], slot, w, en, te, bm))
    if out is None:
        print(f"  (dry run) {n} tiles; checks would cover {len(slots)} of them")
        return True
    out = mock_out(a, out) if a.mock else out
    ok = True
    # 1. quant: codes and scales exact
    dq = int((out["xq"] != rq).sum())
    ds = int((out["xs"] != rs).sum())
    near = int((np.abs(e4m3_rank(out["xq"]) - e4m3_rank(rq)) > 1).sum())
    okq = dq == 0 and ds == 0
    print(
        f"  {'PASS' if okq else 'FAIL'} {tag} MXFP8 quant: code mismatches {dq} (>1 step {near}), scale mismatches {ds}"
    )
    ok &= okq
    # 2. bucket tables
    gm = int(out["meta"][0])
    okb = gm == n and np.array_equal(out["te"], te) and np.array_equal(out["slot"], slot)
    okb &= bool(np.array_equal(out["tt"][: n * bm], tt[: n * bm]))
    print(
        f"  {'PASS' if okb else 'FAIL'} {tag} bucket BM={bm}: meta {gm} (ref {n}), tile_local_e / tile_tok_ids / tok_tile_slot"
    )
    ok &= okb
    if not okb:
        return False
    # 3. up / down per sampled tile on the GPU's own inputs
    xd = mxfp8_dequant(out["xq"], out["xs"])
    t0 = _time.time()
    errs_f, nb_up, nb_dn = [], 0, 0
    for t in slots:
        e = int(te[t])
        v = int((tt[t * bm : (t + 1) * bm] >= 0).sum())
        toks = tt[t * bm : t * bm + v]
        r0, r1 = t * bm, t * bm + v
        wu = W.deq("up", e)
        ref_up = np.maximum(xd[toks] @ wu.T.astype(np.float64), 0.0) ** 2
        gs = out["inter_s"][r0:r1]
        gup = mxfp8_dequant(out["inter"][r0:r1], gs)
        sub = np.repeat(np.exp2(gs.astype(np.float64) - 127.0), 32, -1) * 2.0**-10
        oku = check(f"{tag} up tile {t} (e{e}, {v} rows)", gup, ref_up, sub * 1.01, 0.0626, quiet=True)
        ref_s = mx_scale_e(np.abs(ref_up.reshape(v, -1, 32)).max(-1))
        oku &= check(
            f"{tag} up tile {t} scales (+-1 binade)", gs.astype(np.int32), ref_s.astype(np.int32), 1, 0, quiet=True
        )
        pad_rows = out["inter"][r1 : (t + 1) * bm]
        oku &= bool(((pad_rows & 0x7F) == 0).all())  # pad rows: relu^2(0) -> +-0 codes
        wd = W.deq("dn", e)
        ref_dn = gup @ wd.T.astype(np.float64)
        rms = np.sqrt((ref_dn**2).mean()) + 1e-30
        okd = check(f"{tag} down tile {t} (e{e})", bf16_decode(out["y"][r0:r1]), ref_dn, 1e-3 * rms, 0.01, quiet=True)
        nb_up += not oku
        nb_dn += not okd
        ok &= oku and okd
        h_f = np.maximum(xf[toks].astype(np.float64) @ wu.T.astype(np.float64), 0) ** 2
        f_chain = h_f @ wd.T.astype(np.float64)
        errs_f.append(np.linalg.norm(bf16_decode(out["y"][r0:r1]) - f_chain) / max(np.linalg.norm(f_chain), 1e-30))
        if not ok and not a.full:
            break
    print(
        f"  {'PASS' if nb_up == 0 and nb_dn == 0 else 'FAIL'} {tag} up / down on {len(slots)}/{n} tiles "
        f"({nb_up} up, {nb_dn} down tiles failed; references {_time.time() - t0:.1f} s)"
    )
    if errs_f:
        print(
            f"  INFO {tag} down tile rows vs float64 chain (bf16 x, no activation quant): rel_L2 mean {np.mean(errs_f):.3g}"
        )
    # 4. norm / weighted scatter on the GPU's BF16 tile rows
    ref = t4_scatter_ref(out["y"], slot, w, en, te, bm)
    rr = np.sqrt((ref**2).mean(1, keepdims=True)) + 1e-30
    ok &= check(
        f"{tag} norm_scatter_y16 (tile_shift {bm.bit_length() - 1})", bf16_decode(out["out"]), ref, 2e-3 * rr, 8e-3
    )
    return bool(ok)


# ------------------------------------------------------------------ LM head top-K sampling
def sample_ref(logits, temps, off, K, s_override=None):
    R = logits.shape[0]
    ys, ids, ms, Zs = [], [], [], []
    for r in range(R):
        T = F32(temps[r])
        s = (F32(1.0) / T) if (T > F32(1e-4)) else F32(1.0)
        if s_override is not None and s_override[r] is not None:
            s = s_override[r]
        y = (logits[r] * s).astype(F32)
        o = np.argsort(-y, kind="stable")[:K]
        ys.append(y[o])
        ids.append(o + off)
        ms.append(y.max())
        Zs.append(np.exp(y.astype(np.float64) - float(y.max())).sum())
    return np.array(ys), np.array(ids), np.array(ms), np.array(Zs)


def sample_case(name, rng, R, K, off=0, kind="normal"):
    V = 65536
    L = (rng.standard_normal((R, V)) * 3).astype(F32)
    temps = rng.choice(np.array([1.0, 0.7, 0.0, 1.3, 1e-5], F32), R).astype(F32)
    if kind == "ties":
        L[:] = 0
        for r in range(R):
            L[r, rng.choice(V, 3, replace=False)] = [5.0, 4.0, 3.0]
    if kind == "onelane":
        t = int(rng.integers(0, 1024))
        cols = np.array([c * 4096 + 4 * t + qq for c in range(16) for qq in range(4)])
        L[:, cols] = 50 + rng.permutation(64)[None, :].astype(F32) * 0.5
    return name, L, temps, off, K


def test_sample(a, rng):
    cases = [
        sample_case("R1_K64", rng, 1, 64),
        sample_case("R64_K64_off3", rng, 64, 64, 3 * 65536),
        sample_case("ties", rng, 4, 64, kind="ties"),
        sample_case("onelane", rng, 2, 64, kind="onelane"),
        sample_case("K1", rng, 8, 1),
        sample_case("K63", rng, 8, 63),
        sample_case("R512_K64", rng, 512, 64),
    ]
    ok = True
    for name, L, temps, off, K in cases:
        R = L.shape[0]
        sp = Spec(a.work, f"sample_{name}")
        stride = 65536 * 4 + (64 if name == "R64_K64_off3" else 0)  # also a non-minimal row stride
        Lp = np.zeros((R, stride // 4), F32)
        Lp[:, :65536] = L
        sp.buf("lg", Lp)
        sp.buf("t", temps)
        sp.buf("cand", nbytes=R * K * 8, fill=0xFF)
        sp.buf("st", nbytes=R * 8, fill=0xFF)
        args = [
            (0x00, "ptr", "lg"),
            (0x08, "ptr", "t"),
            (0x10, "ptr", "cand"),
            (0x18, "ptr", "st"),
            (0x20, "u32", stride),
            (0x24, "u32", 65536),
            (0x28, "u32", off),
            (0x2C, "u32", R),
            (0x30, "u32", K),
            (0x34, "u32", 0),
            (0x38, "null", 0),
        ]
        sp.dispatch(a, "k_cb_lmhead_sample_topk_ergo", 1024, R, 1536, 64, args)
        sp.dump("cand", np.uint32, (R, K, 2))
        sp.dump("st", np.float32, (R, 2))
        out = sp.run(a)
        if out is None and a.mock:
            ry, rid, rm, rZ = sample_ref(L, temps, off, K)
            cand = np.stack([ry.astype(F32).view(np.uint32), rid.astype(np.uint32)], -1)
            out = dict(cand=cand, st=np.stack([rm, rZ], -1).astype(F32))  # noqa: C408
        out = mock_out(a, out)
        if out is None:
            sample_ref(L[:2], temps[:2], off, K)
            continue
        gy = out["cand"][..., 0].copy().view(np.float32)
        gid = out["cand"][..., 1].astype(np.int64)
        T = temps
        s_np = np.where(T > F32(1e-4), F32(1) / np.where(T > 0, T, 1), F32(1)).astype(F32)
        so, bad_s = [], []
        for r in range(R):  # the GPU's scale: v_rcp_f32 may differ from 1/T by an ulp
            i0 = gid[r, 0] - off
            cands = [s_np[r], np.nextafter(s_np[r], F32(np.inf)), np.nextafter(s_np[r], F32(-np.inf))]
            hit = None
            if 0 <= i0 < 65536:
                hit = next((c for c in cands if F32(L[r, i0] * c) == gy[r, 0]), None)
            if hit is None:
                bad_s.append(r)
            so.append(hit)
        ry, rid, rm, rZ = sample_ref(L, temps, off, K, so)
        okc = not bad_s
        okc &= bool(np.array_equal(gy, ry))
        idx_ok = True
        for r in range(R):
            g_ok = bool(np.all((gid[r] - off >= 0) & (gid[r] - off < 65536)))
            if g_ok:
                y = (L[r] * (so[r] if so[r] is not None else s_np[r])).astype(F32)
                g_ok = bool(np.array_equal(y[gid[r] - off], gy[r]))  # every id carries its own value
                for v in np.unique(gy[r][:-1] if K > 1 else []):  # tie sets, last run may be cut at K
                    if v == gy[r][-1]:
                        continue
                    g_ok &= set(gid[r][gy[r] == v].tolist()) == set((np.nonzero(y == v)[0] + off).tolist())
                g_ok &= len(set(gid[r].tolist())) == K
            idx_ok &= g_ok
        m_ok = bool(np.array_equal(out["st"][:, 0], gy[:, 0])) and bool(np.array_equal(out["st"][:, 0], rm))
        z_ok = check(f"sample {name} Z (1e-5 rel)", out["st"][:, 1], rZ, 0, 1e-5, quiet=True)
        okc &= idx_ok and m_ok and z_ok
        print(
            f"  {'PASS' if okc else 'FAIL'} sample {name} (R={R}, K={K}): values {'=' if np.array_equal(gy, ry) else '!='} ref, "
            f"ids {'ok' if idx_ok else 'BAD'}, m {'ok' if m_ok else 'BAD'}, Z {'ok' if z_ok else 'BAD'}"
            + (f", top value is not logit * (1/T +- 1 ulp) on rows {bad_s[:8]}" if bad_s else "")
        )
        ok &= okc
    return ok


# ------------------------------------------------------------------ offline self-checks
def selfcheck(a, rng):
    ok = True

    def say(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'} {msg}")

    codes = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], np.uint8)
    rt = e4m3_encode(E4M3[codes].astype(F32))
    say(
        np.array_equal(rt[(codes & 0x7F) != 0], codes[(codes & 0x7F) != 0]),
        "E4M3 encode(decode(code)) == code for all finite codes",
    )
    x = rng.standard_normal(200_000).astype(F32) * np.exp2(rng.uniform(-8, 8, 200_000)).astype(F32)
    x = np.clip(x, -448, 448)
    d = E4M3[e4m3_encode(x)]
    ulp = np.exp2(np.floor(np.log2(np.maximum(np.abs(x), 2.0**-6))).clip(-6, 8) - 3)
    say(np.all(np.abs(d - x) <= ulp / 2 * (1 + 1e-9)), "E4M3 RNE: |decode(encode(x)) - x| <= ulp/2")
    ties = np.array([1.0625, 1.1875, 17.0, 0.5 * (2**-9)], F32)  # halfway points: round to even
    say(np.array_equal(E4M3[e4m3_encode(ties)], [1.0, 1.25, 16.0, 0.0]), "E4M3 ties round to even")
    v = rng.standard_normal((1000, 128)).astype(F32) * np.exp(rng.standard_normal((1000, 1))).astype(F32)
    c, s = quant_row_fp8(v)
    rel = np.abs(E4M3[c] * s[:, None] - v).max(1) / np.abs(v).max(1)
    say(
        rel.max() <= 1 / 16 * 448 / 440 + 1e-6 and np.abs(E4M3[c]).max() <= 448,
        f"FP8 per-row round trip: max err {rel.max():.4f} of amax (<= 1/16)",
    )
    say(
        np.array_equal(bf16_decode(bf16_encode(np.array([1 + 2**-8, 1 + 3 * 2**-8], F32))), [1.0, 1 + 2**-6]),
        "BF16 RNE ties",
    )
    h = (np.abs(rng.standard_normal((64, 4096))) ** 2 * np.exp(rng.standard_normal((64, 1)) * 3)).astype(F32)
    q4, sc = mxfp4_quant(h)
    dq = mxfp4_dequant(q4, sc)
    blk = np.repeat(np.exp2(sc.astype(np.float64) - 127), 32, -1)
    amax = np.repeat(np.abs(h.reshape(64, -1, 32)).max(-1), 32, -1)
    sat = h / blk > 6.0
    err = np.abs(dq - h)
    say(
        np.all(err[~sat] <= blk[~sat] * fp4_step_units(h[~sat] / blk[~sat]) / 2 + 1e-30),
        "MXFP4 (README quantizer): err <= half an E2M1 step, unsaturated",
    )
    say(np.all((amax / blk >= 4) & (amax / blk < 8)), "MXFP4 scale = max(exp(amax),3)-2 puts amax in [4, 8) x scale")
    say(
        np.all(dq[sat] == 6 * blk[sat]),
        f"MXFP4 values in (6, 8) x scale saturate to 6 ({int(sat.sum())} of {sat.size})",
    )
    tie_x = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], F32)
    kc = mxfp4_codes_of_scaled(tie_x)
    rne = np.array([0, 2, 2, 4, 4, 6, 6])  # OCP RNE codes at the ties
    print(
        f"  NOTE MXFP4 kernel thresholds are strict '>' (ties toward zero): tie codes {kc.tolist()} vs RNE {rne.tolist()} "
        f"({int((kc != rne).sum())} of 7 ties differ; the references follow the kernel)"
    )

    # MXFP4 against the README's per-block function (literal transcription)
    def readme_block(hb):
        e = np.abs(hb).max().view(np.uint32) >> 23
        scb = max(int(e), 3) - 2
        xx = (hb * np.float32(2.0 ** (127 - scb))).astype(F32)
        code = (np.abs(xx)[:, None] > MX_THR).sum(1) | ((xx.view(np.uint32) >> 28) & 8)
        return (code[0::2] | (code[1::2] << 4)).astype(np.uint8), np.uint8(scb)

    same = all(
        np.array_equal(readme_block(h[r, b * 32 : (b + 1) * 32])[0], q4[r, b * 16 : (b + 1) * 16])
        and readme_block(h[r, b * 32 : (b + 1) * 32])[1] == sc[r, b]
        for r in range(0, 64, 7)
        for b in range(0, 128, 5)
    )
    say(same, "vectorized MXFP4 quantizer == README mxfp4_quant_block")
    # bucket invariants
    loc, _ = route(448, rng, 64, rank=1)
    te, tt, slot, n, mt = bucket(loc)
    inv = all(
        tt[slot[m, k]] == m and (te[slot[m, k] >> 4] & 0xFF) == loc[m, k]
        for m in range(448)
        for k in range(8)
        if loc[m, k] >= 0
    )
    say(
        inv and int((slot >= 0).sum()) == int((loc >= 0).sum()) and n <= mt and np.all(te[n:] == -1),
        f"bucket layout: every local route in exactly one tile row ({n} tiles of max {mt})",
    )
    # attention emulation: online softmax over chunks / splits == direct softmax
    b = Batch(scenario("mixed64", rng), rng, 512)
    pool = make_pool(b, rng)
    bt = window_bt(b)
    q = make_q(b.M, rng)
    _, _, o_onl = attn_ref_all(b, pool, bt, q, 1, quant=False)
    direct = np.zeros_like(o_onl)
    for t in range(b.M):
        sl, p = b.tok_slot[t], b.tok_pos[t]
        keys = np.arange(max(0, p - 511), p + 1)
        pg, rw = bt[sl, keys >> 4].astype(np.int64), keys & 15
        for kvh in range(NKV):
            K = E4M3[pool["kc"][pg, rw, kvh]] * pool["ks"][pg, kvh, rw][:, None]
            V = E4M3[pool["vc"][pg, rw, kvh]] * pool["vs"][pg, kvh, rw][:, None]
            s_ = q[t, kvh * 8 : (kvh + 1) * 8].astype(np.float64) @ K.T / math.sqrt(HD)
            pr = np.exp(s_ - s_.max(-1, keepdims=True))
            direct[t, kvh * 8 : (kvh + 1) * 8] = pr @ V / pr.sum(-1, keepdims=True)
    say(
        np.abs(o_onl - direct).max() < 1e-5 * max(1, np.abs(direct).max()) and np.isfinite(o_onl).all(),
        f"attention emulation (window 512, poison pages unread): chunked online softmax == direct softmax (f32 log2e/sqrt(128) literal; max {np.abs(o_onl - direct).max():.2g})",
    )
    _, _, o1 = attn_ref_all(b, pool, bt, q, 1)
    _, _, o4 = attn_ref_all(b, pool, bt, q, 4)
    _, _, o64 = attn_ref_all(b, pool, bt, q, 64)
    d4 = np.abs(o4 - o1).max() / np.abs(o1).max()
    d64 = np.abs(o64 - o1).max() / np.abs(o1).max()
    say(
        d4 < 0.03 and d64 < 0.03,
        f"quantized emulation: 4 / 64 splits + merge vs 1 split differ only by P-quant chunking ({d4:.3g}, {d64:.3g} of max)",
    )
    r64 = attn_ref_f64(b, pool, q)
    e1 = np.linalg.norm(o1 - r64) / np.linalg.norm(r64)
    say(e1 < 0.15, f"quantized emulation vs float64 unquantized: rel_L2 {e1:.4g} (gate 0.15 used on the GPU output)")
    # qkv: f32 emulation vs exact at moderate positions
    pos = np.array([0, 1, 17, 3000, 4095, 150_000])
    cs_e, sn_e = rope_f32(pos)
    cs_x, sn_x = rope_f64(pos)
    ph = np.abs(np.arctan2(sn_e, cs_e) - np.arctan2(sn_x, cs_x))
    ph = np.minimum(ph, 2 * np.pi - ph).max(1)
    print(f"  INFO RoPE f32 phase error vs exact by position {dict(zip(pos.tolist(), np.round(ph, 6).tolist()))}")
    return ok


# ------------------------------------------------------------------ main
ALL = "selfcheck,sample,blend,normacc,normscatter,qkv,merge,attn,moe,t4shuffle,moe_tep4,kvcopy"


# ------------------------------------------------------------------ host-tier KV page copy
KVC_K = "k_kv_page_copy_ergo"
KVC_L, KVC_PAGE, KVC_SC, KVC_SC_ALLOC = 64, 4096, 128, 256
KVC_LHB = 2 * KVC_PAGE + 2 * KVC_SC  # 8448 host bytes per layer
KVC_SLOT = KVC_L * KVC_LHB  # 540,672
KVC_MASK = 0x8888888888888888  # (il + 1) % 4 == 0 -> full attention (bt_full page)
KVC_NULL = 0xFFFFFFFF


def kvc_full(l):
    return (KVC_MASK >> l) & 1


def kvc_args(kv, sc, host, pairs, n_pool, n_pairs, d):
    return [
        (0x00, "ptr", kv),
        (0x08, "ptr", sc),
        (0x10, "ptr", host),
        (0x18, "ptr", pairs),
        (0x20, "u64", n_pool * KVC_PAGE),
        (0x28, "u32", n_pool * KVC_SC_ALLOC),
        (0x2C, "u32", KVC_SLOT),
        (0x30, "u64", KVC_MASK),
        (0x38, "u32", n_pairs),
        (0x3C, "u32", 6),
        (0x40, "u32", d),
        (0x44, "u32", 0),
    ]


def test_kvcopy(a, rng, n_pairs, n_pool, bw=False):
    """Page-out pool A -> host slots, then page-in host -> pool B at other pages; numpy reference of both."""
    n_slots = n_pairs + 4
    kvA = rng.integers(0, 256, (KVC_L, 2, n_pool, KVC_PAGE), dtype=np.uint8)
    scA = rng.integers(0, 256, (KVC_L, 2, n_pool * KVC_SC_ALLOC), dtype=np.uint8)
    pf = rng.permutation(n_pool)[:n_pairs].astype(np.uint32)
    ps = rng.permutation(n_pool)[:n_pairs].astype(np.uint32)
    slots = rng.permutation(n_slots)[:n_pairs].astype(np.uint32)
    if not bw:
        ps[1] = KVC_NULL  # host copy without SWA layers
        pf[2] = ps[2] = KVC_NULL  # cancelled pair: skipped entirely
    outp = np.stack([pf, ps, slots, np.arange(n_pairs, dtype=np.uint32)], 1).astype(np.uint32)
    qf = rng.permutation(n_pool)[:n_pairs].astype(np.uint32)  # page-in destinations
    qs = rng.permutation(n_pool)[:n_pairs].astype(np.uint32)
    qs[ps == KVC_NULL] = KVC_NULL
    qf[pf == KVC_NULL] = KVC_NULL
    inp = np.stack([qf, qs, slots, np.arange(n_pairs, dtype=np.uint32)], 1).astype(np.uint32)
    host0 = np.full((n_slots, KVC_L, KVC_LHB), 0xA5, np.uint8)
    kvB0 = np.full_like(kvA, 0x5A)
    scB0 = np.full_like(scA, 0x3C)

    # references
    host = host0.copy()
    for f, w, sl, _ in outp:
        for l in range(KVC_L):
            pg = f if kvc_full(l) else w
            if pg == KVC_NULL:
                continue
            host[sl, l, 0:4096] = kvA[l, 0, pg]
            host[sl, l, 4096:8192] = kvA[l, 1, pg]
            host[sl, l, 8192:8320] = scA[l, 0, pg * KVC_SC : pg * KVC_SC + KVC_SC]
            host[sl, l, 8320:8448] = scA[l, 1, pg * KVC_SC : pg * KVC_SC + KVC_SC]
    kvB, scB = kvB0.copy(), scB0.copy()
    for f, w, sl, _ in inp:
        for l in range(KVC_L):
            pg = f if kvc_full(l) else w
            if pg == KVC_NULL:
                continue
            kvB[l, 0, pg] = host[sl, l, 0:4096]
            kvB[l, 1, pg] = host[sl, l, 4096:8192]
            scB[l, 0, pg * KVC_SC : pg * KVC_SC + KVC_SC] = host[sl, l, 8192:8320]
            scB[l, 1, pg * KVC_SC : pg * KVC_SC + KVC_SC] = host[sl, l, 8320:8448]

    sp = Spec(a.work, f"kvcopy_{n_pairs}")
    sp.buf("kvA", kvA)
    sp.buf("scA", scA)
    sp.buf("kvB", kvB0)
    sp.buf("scB", scB0)
    sp.buf("outp", outp)
    sp.buf("inp", inp)
    if a.kvcopy_vram:
        sp.buf("host", host0)
    else:
        p = sp.dir / "host.in"
        host0.tofile(p)
        sp.lines.append(f"bufgtt host {host0.nbytes} file {p}")
    grid = n_pairs * KVC_L
    sp.dispatch(a, KVC_K, 32, grid, 0, 72, kvc_args("kvA", "scA", "host", "outp", n_pool, n_pairs, 0), timed=bw)
    sp.dispatch(a, KVC_K, 32, grid, 0, 72, kvc_args("kvB", "scB", "host", "inp", n_pool, n_pairs, 1), timed=bw)
    sp.dump("host", np.uint8, host0.shape)
    sp.dump("kvB", np.uint8, kvB0.shape)
    sp.dump("scB", np.uint8, scB0.shape)
    out = sp.run(a)
    if out is None and a.mock:
        out = dict(host=host, kvB=kvB, scB=scB)  # noqa: C408
    out = mock_out(a, out)
    if out is None:
        return True
    ok = True
    for name, got, ref in (
        ("page-out host arena", out["host"], host),
        ("page-in KV pool", out["kvB"], kvB),
        ("page-in scale pool", out["scB"], scB),
    ):
        bad = int(np.count_nonzero(got != ref))
        print(f"  {'ok ' if bad == 0 else 'BAD'} kvcopy {name}: {bad} mismatching bytes of {ref.size}")
        ok &= bad == 0
    if bw:
        nsw = int(np.count_nonzero(ps != KVC_NULL))
        b = n_pairs * 16 * KVC_LHB + nsw * 48 * KVC_LHB
        print(
            f"  kvcopy_bw: {b / 2**20:.0f} MiB a direction ({n_pairs} pages x 64 layers); GB/s = MiB*1.048576/(us/1000) from the TIME lines above"
        )
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--build", default=str(SERVE / "build"), help="directory with the kernel .bin images")
    ap.add_argument("--krun", default=str(ERGO / "tep4" / "build" / "krun"))
    ap.add_argument("--only", default=ALL, help=f"comma list of {ALL}")
    ap.add_argument("--rows", default="1,8,64,448", help="M values for the row / MoE tests")
    ap.add_argument(
        "--attn",
        default="unit,decode1,decode8,mixed64,prefill200,verify448,long8",
        help="attention scenarios (unit first: one tile, head 0)",
    )
    ap.add_argument("--moe-experts", type=int, default=64, help="local experts with real weights (64 = production)")
    ap.add_argument("--full", action="store_true", help="MoE: check every tile (default samples ~8 experts at large M)")
    ap.add_argument(
        "--t4-bm", default="auto", help="moe_tep4 tile rows: auto (engine rule) | 16 | 32 | both | 64 | 128 | all"
    )
    ap.add_argument(
        "--t4-cfg",
        default="n128_k512_b2",
        help="moe_tep4 GEMM config for BM 64 / 128 (n128_k512_b2 | n256_k256_b2 | n128_k256_b2)",
    )
    ap.add_argument("--time", action="store_true", help="also time each re-runnable dispatch (after the checks)")
    ap.add_argument("--time-warmup", type=int, default=3)
    ap.add_argument("--time-iters", type=int, default=20)
    ap.add_argument("--timeout", type=int, default=600, help="seconds per krun invocation")
    ap.add_argument("--keep", help="work directory to keep (default: temporary, removed)")
    ap.add_argument("--dry-run", action="store_true", help="inputs, references and specs only (no GPU)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kvcopy-vram", action="store_true", help="kvcopy: host arena in VRAM (krun without bufgtt)")
    ap.add_argument(
        "--mock-corrupt", action="store_true", help="with --mock: damage one element of each dump (checks must FAIL)"
    )
    ap.add_argument(
        "--mock",
        action="store_true",
        help="with --dry-run: feed the references back as fake GPU dumps (exercises the comparison code)",
    )
    a = ap.parse_args()
    a.krun = Path(a.krun)
    a.mock = a.mock or a.mock_corrupt
    a.dry_run = a.dry_run or a.mock
    a.work = Path(a.keep) if a.keep else Path(tempfile.mkdtemp(prefix="ergo_serve_kt_"))
    want = a.only.split(",")
    rows = [int(x) for x in a.rows.split(",")]
    rng = np.random.default_rng(a.seed)
    if not a.dry_run:
        missing = [p for p in [a.krun] if not p.exists()]
        if missing and not a.mock:
            sys.exit(f"missing {missing}: build krun (make -C arch/gfx1250/engines/ergo/tep4 build/krun)")
    res = {}

    def run(name, fn, *args):
        print(f"[{name}]")
        t0 = _time.time()
        try:
            res[name] = bool(fn(*args))
        except RuntimeError as e:
            print(f"  FAIL {name}: {e}")
            res[name] = False
            if "timed out" in str(e) or "GPU timeout" in str(e):
                print("  stopping: a GPU timeout usually means a hung queue (check rocm-smi before anything else)")
                raise SystemExit(2)
        print(f"  ({_time.time() - t0:.1f} s)")

    if "selfcheck" in want:
        run("selfcheck", selfcheck, a, rng)
    if "sample" in want:
        run("sample", test_sample, a, rng)
    if "blend" in want:
        for M in rows:
            run(f"blend_M{M}", test_blend, a, rng, M)
    if "normacc" in want:
        for M in rows:
            run(f"normacc_M{M}", test_normacc, a, rng, M, 1.0 if M != 8 else 0.5)
    if "normscatter" in want:
        for M in rows:
            run(f"normscatter_M{M}", test_normscatter, a, rng, M)
    if "qkv" in want:
        for kind in ("decode1", "decode8", "mixed64", "verify448"):
            for full in (False, True):
                run(f"qkv_{kind}_{'global' if full else 'swa'}", test_qkv, a, rng, kind, full)
        run("qkv_mixed64_swa_bigpos", test_qkv, a, rng, "mixed64", False, True)
        for kind in ("decode1", "decode8", "mixed64", "verify448"):
            run(f"qkv_{kind}_swa_bf16", test_qkv, a, rng, kind, False, False, True)
        run("qkv_mixed64_swa_bigpos_bf16", test_qkv, a, rng, "mixed64", False, True, True)
    if "merge" in want:
        run("merge", test_merge, a, rng)
    if "attn" in want:
        for kind in a.attn.split(","):
            for window in (512, 0):
                ns = 64 if kind in ("long8", "decode1", "verify16long") and window == 0 else 4
                run(f"attn_{kind}_w{window}", test_attn, a, rng, kind, window, ns)
    if "moe" in want:
        W = MoeWeights(a, rng, a.moe_experts)
        for M in rows:
            run(f"moe_M{M}", test_moe, a, rng, M, W)
    if "t4shuffle" in want:
        run("t4shuffle", test_t4shuffle, a, rng)
    if "moe_tep4" in want:
        if "moe" not in want:
            W = MoeWeights(a, rng, a.moe_experts)
        T4 = T4Weights(a, W)
        for M in rows:
            bms = {
                "auto": [32 if M >= T4_M32_MIN_M else 16],
                "16": [16],
                "32": [32],
                "both": [16, 32],
                "64": [64],
                "128": [128],
                "all": [16, 32, 64, 128],
            }[a.t4_bm]
            for bm in bms:
                run(f"moe_tep4_M{M}_bm{bm}", test_moe_tep4, a, rng, M, W, T4, bm)
    if "kvcopy" in want:
        run("kvcopy", test_kvcopy, a, rng, 12, 48)
        if a.time:
            run("kvcopy_bw", test_kvcopy, a, rng, 1024, 2048, True)
    if not a.keep:
        shutil.rmtree(a.work, ignore_errors=True)
    bad = [k for k, v in res.items() if not v]
    if a.dry_run:
        print(
            f"DRY RUN{' + MOCK (references fed back as dumps)' if a.mock else ''}: {len(res)} tests built (specs/inputs/references), nothing executed on a GPU"
            + (f"; offline failures: {', '.join(bad)}" if bad else "")
        )
        return 1 if bad else 0
    print(f"SUMMARY: {len(res) - len(bad)}/{len(res)} passed" + (f"; failed: {', '.join(bad)}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
