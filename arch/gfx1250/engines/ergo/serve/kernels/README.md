# Ergo serve kernels (fork of the Muse Spark TP4 batch kernels)

Kernels the Ergo batch engine (`../ergo_batch.asm`) dispatches by name. Each one is a fork of the
Muse Spark kernel with the same name stem in `muse_spark/serving/kernels/`, and each file header
gives its kernarg layout, launch shape and math. Per GPU at TP4: 16 q heads and 2 kv heads,
head_dim 128, 64 local experts. None of these kernels has run on a GPU yet; they assemble
and pass the gfx1250 decode check.

| image | Muse source | change |
|---|---|---|
| `k_cb_qkv_rope_paged_kv_fp8_ergo.bin` | `k_cb_qkvg_rope_paged_kv_fp8` | hd 128, no gate, q/k RMSNorm with fp32 weight (eps 1e-12), GPT-J RoPE (theta 1e6), FP8 KV at 128 B/(token, head) |
| `k_cb_gqa_mixed_splitkv_fp8_ergo.bin` | `k_cb_gqa_mixed_splitkv_fp8` | hd 128 (2 chained QK WMMAs, 8 PV WMMAs), window as a kernarg, fused epilogue is plain BF16 |
| `k_cb_gqa_splitkv_merge_bf16_ergo.bin` | `k_cb_gqa_splitkv_merge_bf16` | hd 128, merge only (no norm, no gate) |
| `k_cb_moe_up_relu2_mxfp4_persist_tk512_ergo.bin` | `k_cb_moe_gu_mxfp4_persist_tk512` | relu², single W (the g and u streams read rows n and n+32), K 8192, N_TILE 64 |
| `k_cb_moe_dn_mxfp4_persist_tk512_ergo.bin` | `k_cb_moe_dn_mxfp4_persist_tk512` | N 8192 (128 tasks per slot); everything else is verbatim |

`k_cb_qkv_fused_r01_ergo` to `_r14_ergo` are not forks: one dispatch for the QKV GEMM, the q/k norm, RoPE and the paged KV
write in steps of up to 224 rows (`--qkv-fused 1`). `../../gen/gen_qkv_fused.py` generates them and holds the contract,
`../tests/qkv_fused_test.py` tests and times them against the kernels they replace.

`k_cb_attn_swa_fused_p4_ergo` and `_p6_ergo` do the same for sliding-window attention: `k_cb_attn_bf16kvw_q8_ergo` with split KV
and its merge in one dispatch, for steps of up to 32 tiles without prefill (`--swa-fused 1`; `../../gen/gen_attn_swa_fused.py`,
`../tests/attn_swa_fused_test.py`). `_p4` serves steps of up to 104 rows, `_p6` larger ones.

Large steps have one-dispatch kernels as well, both off by default (the switches take a row limit, 0 = never):

- `k_cb_qkv_tiles_mNNN_sS_ergo` (`--qkv-tiles N`; `../../gen/gen_qkv_tiles.py`, `../tests/qkv_tiles_test.py`): the QKV GEMM, norms,
  RoPE and KV write in tiles of NNN rows and S slices of K. `cb_qkt_tbl` in `../ergo_batch.asm` picks the image so that a step has
  240 workgroups for the 256 CUs (up to 2,112 rows). Steps of 1,025 to 1,920 rows keep the GEMM + rope pair whatever N is: with cold
  instruction caches the pair is faster at 1,280 rows (39 against 44 us) and slower at 1,024 (39 against 36) and 2,042 (67 against 63).
  Row counts between these are not measured.
- `k_cb_attn_swa_w16_ergo` and `_w32_ergo` (`--swa-wave N`; `../../gen/gen_attn_swa_wave.py`, `../tests/attn_swa_wave_test.py`):
  sliding-window attention of all tiles, decode and prefill. A wave takes 16 or 32 rows and their whole window, so there are no key
  splits and no merge. Steps of more than 192 tiles use them for the decode tiles only, beside `k_cb_attn_bf16kvw_q16_ergo` over the
  prefill tiles.

## Build

```
export PATH=~/plasm_work/tools/nasm/usr/bin:$PATH
R=~/plasm_work/plasm
for k in $R/arch/gfx1250/engines/ergo/serve/kernels/k_cb_*_ergo.asm; do
  n=$(basename $k .asm)
  nasm -I$R/toolchain/isa/ -f bin -Wall -Werror -w-unknown-warning -DMS_SPX_TP4 $k -o build/$n.bin
  python3 $R/toolchain/verify/amdgpu.py --arch gfx1250 --objdump /opt/rocm/llvm/bin/llvm-objdump \
      --skip-desc 256 build/$n.bin
done
```

This uses the same flags as Muse's `KFLAGS`, so the Muse Makefile rule `$(BUILD)/k_cb_%.bin: kernels/k_cb_%.asm`
works unchanged once these files are in its kernel directory. The attention kernels include
`gfx1250_ext.inc`; the MoE forks keep Muse's `gfx1250_strict.inc`. Each image ends with 16 KB of `s_nop`
padding, because instruction prefetch reads past the end of the code. This is in addition to the engine
loader's own 4096 B guard.

## Engine-side changes these kernels need

- **KV pool sizes.** One FP8 K or V plane per layer is `N_pages * 16 * 2 * 128` bytes, twice Muse's per-head
  size. The scale planes keep Muse's size, `[N_pages, n_kv, 16]` f32. `CB_KV_FP8_LAYER_B` and
  `CB_KV_FP8_PLANE_B` must be recomputed.
- **qkv kernel.** Pass the per-layer `q_norm_w` at +0x60 and `k_norm_w` at +0x68 (fp32 [128]). Set
  `q_scale` at +0x4C to 1.0f; the attention kernel applies log2(e)/sqrt(128) itself. +0x10 is ignored.
  Keep `is_full_attn` at +0x44 meaning 1 = global (NoPE) layer, i.e. `(layer+1) % 4 == 0`.
- **Attention kernel.** +0x30 is now the window: **512 on sliding-window layers, 0 on global layers**. Muse
  wrote `is_full_attn` there. Passing 1 would mean a 1-token window.
- **MoE up.** +0x30 and +0x38 (Muse Wu/Wus) are ignored. Set K = 8192 (+0x50), N = 4096 (+0x4C), and the
  expert strides to 16 MiB (W) and 1 MiB (Ws). The kernel now has 64 tasks per slot instead of 128.
- **MoE dn.** Set N = 8192 (+0x34), K = 4096 (+0x38), and the expert strides to 16 MiB and 1 MiB. The output
  `tile_dn_f32` is `[slots, 16, 8192]` f32, twice Muse's size.
- **Grid sizes.** krun's `grid` counts workgroups. Muse's `kfd_mgpu_enqueue` call passes grid_x in threads
  (workgroups * block).

## CPU reference (numpy) per kernel

These functions match the kernel math, including the FP8 and MXFP4 quantizers. Compare FP8 and FP4 outputs
with a tolerance of one quantization step, because rcp/exp/sin are approximate on the GPU.

```python
import numpy as np, ml_dtypes  # ml_dtypes for float8_e4m3fn / bfloat16


def e4m3(x):  # OCP E4M3, RNE (v_cvt_pk_fp8_f32); |x| <= 440 by construction
    return x.astype(ml_dtypes.float8_e4m3fn)


def quant_row_fp8(v):  # per-(token, head) scale, Muse format
    amax = np.abs(v).max()
    scale = np.float32(1.0) if amax == 0 else np.float32(amax) * np.float32(1 / 440)
    inv = np.float32(1.0) if amax == 0 else np.float32(440) / np.float32(amax)
    return e4m3(v * inv), scale


# 1) k_cb_qkv_rope_paged_kv_fp8_ergo
def qkv_rope(
    qkv,
    tok_meta,
    bt,
    max_pages_req,
    is_full,
    q_scale,
    qw,
    kw,
    n_q=16,
    n_kv=2,
    k_pool=None,
    v_pool=None,
    k_sc=None,
    v_sc=None,
):
    # qkv f32[M, n_q+2n_kv, 128]; tok_meta u64[M] (lo pos, hi slot); pools e4m3[P,16,n_kv,128], sc f32[P,n_kv,16]
    M = qkv.shape[0]
    q_out = np.zeros((M, n_q, 128), np.float32)
    i = np.arange(64)
    f = 2.0 ** (-i * np.log2(1e6) / 64)  # f_i = 1e6^(-2i/128)
    for t in range(M):
        pos, slot = int(tok_meta[t] & 0xFFFFFFFF), int(tok_meta[t] >> 32)
        page = bt[slot * max_pages_req + (pos >> 4)]
        a = pos * f
        c, s = np.cos(a), np.sin(a)
        for h in range(n_q + 2 * n_kv):
            x = qkv[t, h].astype(np.float32)
            if h < n_q + n_kv:  # Q or K
                w = qw if h < n_q else kw
                y = x / np.sqrt((x * x).mean() + 1e-12) * w
                if not is_full:
                    e, o = y[0::2].copy(), y[1::2].copy()
                    y[0::2], y[1::2] = e * c - o * s, o * c + e * s  # GPT-J pairs (2i, 2i+1)
            else:
                y = x
            if h < n_q:
                q_out[t, h] = y * q_scale
            elif page != 0xFFFFFFFF:
                kvh = (h - n_q) % n_kv
                pool, sc = (k_pool, k_sc) if h < n_q + n_kv else (v_pool, v_sc)
                pool[page, pos & 15, kvh], sc[page, kvh, pos & 15] = quant_row_fp8(y)
    return q_out


# 2) k_cb_gqa_mixed_splitkv_fp8_ergo (+ 3) merge)
# tiles: list of (tok_offset, seq_pos, req_slot, tile_m); token tok_offset+j has position seq_pos+j.
def attn_ref(q_rot, tiles, bt, max_pages_req, window, k_pool, v_pool, k_sc, v_sc, n_q=16, n_kv=2):
    out = np.zeros((q_rot.shape[0], n_q * 128), np.float32)
    for t0, p0, slot, m in tiles:
        for j in range(m):
            p = p0 + j
            lo = 0 if window == 0 else max(0, p + 1 - window)
            keys = np.arange(lo, p + 1)
            pages = bt[slot * max_pages_req + (keys >> 4)]
            for h in range(n_q):
                kvh = h // 8
                K = k_pool[pages, keys & 15, kvh].astype(np.float32) * k_sc[pages, kvh, keys & 15][:, None]
                V = v_pool[pages, keys & 15, kvh].astype(np.float32) * v_sc[pages, kvh, keys & 15][:, None]
                s = K @ q_rot[t0 + j, h] / np.sqrt(128)
                pr = np.exp(s - s.max())
                out[t0 + j, h * 128 : (h + 1) * 128] = (pr @ V) / pr.sum()
    return out.astype(ml_dtypes.bfloat16)  # n_splits=0 output, or merge output for n_splits>=1


# The kernel also quantizes Q (per row, amax/440) and P*v_scale (per row) to E4M3, so expect
# ~1e-2 relative error vs this exact reference (the same as Muse's FP8 path).
# Partials for n_splits >= 1: per split s the kernel writes O_part (unnormalized, f32[...,128]) and
# ml_part = (m, l) in log2 units: m = max(log2e * q.k/sqrt(128)), l = sum 2^(s - m); empty split -> (-inf, 0).
# Merge: m* = max m_k; w_k = 2^(m_k - m*) (0 if l_k == 0); out = bf16(sum w_k O_k / sum w_k l_k).


# 4) k_cb_moe_up_relu2_mxfp4_persist_tk512_ergo
def mxfp4_dequant(q4, sc):  # q4 u8[..., K/2] (low nibble = even k), sc u8[..., K/32]
    lut = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)
    v = np.stack([lut[q4 & 15], lut[q4 >> 4]], -1).reshape(*q4.shape[:-1], -1)
    return v * np.repeat(2.0 ** (sc.astype(np.float32) - 127), 32, -1)


def mxfp4_quant_block(h):  # h f32[32] -> (16 bytes, e8m0) exactly as the kernel epilogue
    e = np.abs(h).max().view(np.uint32) >> 23
    sc = max(int(e), 3) - 2
    x = h * np.float32(2.0 ** (127 - sc))
    thr = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], np.float32)
    code = (np.abs(x)[:, None] > thr).sum(1) | ((x.view(np.uint32) >> 28) & 8)
    return (code[0::2] | (code[1::2] << 4)).astype(np.uint8), np.uint8(sc)


def moe_up_ref(A_q4, A_sc, W, Ws, e, valid):  # A [16, 4096]/[16, 256]; W [E, 4096, 4096]; Ws [E, 4096, 256]
    acc = mxfp4_dequant(A_q4, A_sc) @ mxfp4_dequant(W[e], Ws[e]).T  # [16, 4096]
    h = np.maximum(acc, 0) ** 2
    out = np.zeros((16, 2048), np.uint8)
    osc = np.zeros((16, 128), np.uint8)
    for m in range(valid):
        for b in range(128):
            out[m, b * 16 : (b + 1) * 16], osc[m, b] = mxfp4_quant_block(h[m, b * 32 : (b + 1) * 32])
    return out, osc


# 5) k_cb_moe_dn_mxfp4_persist_tk512_ergo
def moe_dn_ref(A_q4, A_sc, W, Ws, e, valid):  # A [16, 2048]/[16, 128]; W [E, 8192, 2048]; Ws [E, 8192, 128]
    out = mxfp4_dequant(A_q4, A_sc) @ mxfp4_dequant(W[e], Ws[e]).T  # f32 [16, 8192]
    out[valid:] = 0  # rows >= valid are not written
    return out
```

## krun specs

`krun` reads a text spec (`arch/gfx1250/tools/krun/krun.c`; directives are listed at the top of that file).
Below is a one-token decode of kernel 1 on a fresh pool. Generate `qkv.bin`, `qw.bin`, `kw.bin`,
`meta.bin` (u64: pos | slot << 32) and `bt.bin` with numpy, then compare the dumps against `qkv_rope`.

```
gpu 0
buf qkv   10240 file qkv.bin        # f32[1, 20, 128]
buf qout   8192 zero
buf kpool 65536 zero                # e4m3[16 pages, 16, 2, 128]
buf vpool 65536 zero
buf ksc    2048 zero                # f32[16, 2, 16]
buf vsc    2048 zero
buf meta      8 file meta.bin
buf bt       64 file bt.bin         # u32[1, 16]
buf qw      512 file qw.bin
buf kw      512 file kw.bin
kernel build/k_cb_qkv_rope_paged_kv_fp8_ergo.bin
block 256
grid 1
kargs 112
arg 0x00 ptr qkv
arg 0x08 ptr qout
arg 0x10 null
arg 0x18 ptr kpool
arg 0x20 ptr vpool
arg 0x28 ptr meta
arg 0x30 ptr bt
arg 0x38 u32 1
arg 0x3C u32 16
arg 0x40 u32 2
arg 0x44 u32 0                      # SWA layer: RoPE
arg 0x48 u32 16
arg 0x4C f32 1.0
arg 0x50 ptr ksc
arg 0x58 ptr vsc
arg 0x60 ptr qw
arg 0x68 ptr kw
run
dump qout qout.bin
dump kpool kpool.bin
dump ksc ksc.bin
```

Attention: run kernel 1 for a sequence of tokens first (or fill the pools from numpy). Then dispatch with
`block 256`, `grid n_tiles*2*max(n_splits,1)`, `lds 36864`, `kargs 112`, and an `attn_tiles` buffer of
16 B records `{tok_offset, seq_pos, req_slot, tile_m<=8}`. Test window = 512 and window = 0, n_splits = 0
(BF16 out) and n_splits = 4 (partials, then the merge with `block 32`, `grid M*16`, `kargs 48`). Use one
context longer than 512 so the window mask and the interior-tile skip both run. Also test a tile_m < 8 tile,
which takes the generic epilogue; tile_m == 8 with n_splits >= 1 takes the direct-store path.

MoE: `block 32` / `grid 2560` / `lds 34816` (up) and `block 64` / `grid 1024` / `lds 43008` (dn). Set
meta[0] = active slots and `tile_local_e[slot] = e | (valid << 8)`. The tile ids are only needed for the
gather mode.

## Assumptions and open questions

- **Q/K/V precision.** The QKV GEMM output is f32 (Muse's qkvg epilogue writes f32), and q_rot stays f32.
  The HF/Gluon reference rounds y, the normed y and q to bf16 at each step; these kernels do not. Expect
  small differences against a bf16 reference.
- **FP8 scales.** These use Muse's per-(token, head) amax/440 scale. The tep4 Gluon path uses per-layer
  k/v scales and 448 saturation. The pool format is Muse's, so its pool code works unchanged.
- **RoPE angle.** The angle is f32 `pos * f_i` and is range-reduced before sin/cos. The phase error grows with
  position (about 0.008 rad at 128k, 0.06 rad at 1M); the Gluon path uses f64 cos/sin tables. To fix this,
  pass a cos/sin table pointer instead.
- **WMMA operand ordering.** The attention kernel assumes, like Muse, that the K-index mapping of the FP8
  WMMA A and B operands is the same. Q and K use the same byte order, so the dot product is exact
  regardless. Back-to-back dependent WMMAs (same D/C) match what the compiler emits on gfx1250.
- **MoE up structure.** Both weight streams read W, so each workgroup now covers 64 columns. Per-workgroup
  LDS, VGPR count and TDM traffic are Muse's, and the total weight bytes are the same. Ergo's K is twice
  Muse's, so each task runs 16 K stages instead of 8.
- **Untested on hardware.** The ds_load_tr8 address pattern with a 144 B row stride is Muse's pattern with
  a different stride (every lane still supplies its own address). This is the first thing to check if the
  attention output is wrong while S/softmax look right.
