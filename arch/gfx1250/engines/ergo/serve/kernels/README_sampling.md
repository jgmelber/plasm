# k_cb_lmhead_sample_topk_ergo: GPU test spec

Per-GPU half of exact temperature / top-p sampling for Ergo (no logit softcap).
The host half is `../ergo_sample_host.asm` (`ergo_sample_merge_host`); wiring is in
`../SAMPLING.md`.

## Build and static check (CPU)

```sh
export PATH=~/plasm_work/tools/nasm/usr/bin:$PATH
cd arch/gfx1250/engines/ergo/serve
nasm -f bin -Wall -Werror -w-unknown-warning -I ../../../../../toolchain/isa/ \
     kernels/k_cb_lmhead_sample_topk_ergo.asm -o build/k_cb_lmhead_sample_topk_ergo.bin
python3 ../../../../../toolchain/verify/amdgpu.py --arch gfx1250 \
     --objdump /opt/rocm/llvm/bin/llvm-objdump --skip-desc 256 build/k_cb_lmhead_sample_topk_ergo.bin
```

Image: 64 B descriptor + 192 B pad + code + 16 KiB of `s_nop` (instruction prefetch guard).

## Launch

| item | value |
|---|---|
| block | 1024 work-items (32 Wave32s) |
| grid_x | R * 1024 work-items (one workgroup per row; workgroup id = row) |
| LDS | 1536 B (descriptor) |
| VGPRs | 96 (8 waves per SIMD, 128 cap) |
| kernarg | 64 B, below |

| off | type | field |
|---|---|---|
| 0x00 | u64 | `logits`: F32, row r at `logits + r * row_stride` (65536 columns) |
| 0x08 | u64 | `temps`: f32[R] per-row temperature |
| 0x10 | u64 | `out_cand`: {f32 y, u32 global_id}[R][K] (row stride K*8 B) |
| 0x18 | u64 | `out_stats`: {f32 m, f32 Z}[R] |
| 0x20 | u32 | `row_stride` in bytes (>= 262144, multiple of 16) |
| 0x24 | u32 | `vocab_local`: must be 65536 (otherwise the workgroup exits, writes nothing) |
| 0x28 | u32 | `vocab_offset` = tp_rank * 65536 |
| 0x2C | u32 | `R` rows |
| 0x30 | u32 | `K`: 1..64 (otherwise exits, writes nothing) |
| 0x34 | u32 | pad |
| 0x38 | u64 | pad |

In the batch engine the logits buffer is `CbGpuWs.logits` (F32 [n_lm, 65536] per GPU,
`row_stride = 262144`), as written by the LM-head GEMM (FP8 or BF16 fallback), i.e. it
replaces the `k_cb_lmhead_screen_rescore_argmax` / `k_lmhead_softcap_argmax` launch.

## Reference (numpy)

```python
import numpy as np


def ref_sample_topk(logits, temps, vocab_offset, K):
    """logits: float32 [R, 65536]; temps: float32 [R].
    Returns cand_y [R, K] f32, cand_id [R, K] u32, m [R] f32, Z [R] f32."""
    R, V = logits.shape
    assert V == 65536
    cand_y = np.zeros((R, K), np.float32)
    cand_id = np.zeros((R, K), np.uint32)
    m = np.zeros(R, np.float32)
    Z = np.zeros(R, np.float32)
    for r in range(R):
        T = np.float32(temps[r])
        s = np.float32(1.0) / T if T > np.float32(1e-4) else np.float32(1.0)  # GPU: v_rcp_f32 (<= 1 ulp)
        y = logits[r] * s  # F32 multiply
        m[r] = y.max()
        Z[r] = np.exp((y.astype(np.float64) - m[r])).sum()
        order = np.argsort(-y, kind="stable")[:K]
        cand_y[r] = y[order]
        cand_id[r] = order + vocab_offset
    return cand_y, cand_id, m, Z
```

Acceptance on GPU (per row):
- `m` bit-exact equal to `max(y)` computed with the GPU's scale (compare against
  `cand_y[r, 0]`, which must equal `m`).
- `Z` within 1e-5 relative of the float64 reference (v_exp_f32 and a 64-term per-thread
  F32 sum, then a tree).
- `cand_y` sorted descending and equal to the reference values; `cand_id` equal to the
  reference ids except inside runs of equal `y` (tie order is unspecified but
  deterministic: the set of ids for a tied value must match, and the last tied run may
  be cut at K differently).
- Scale: with T = 0.7 the GPU scale is `v_rcp_f32(0.7)`; compare `cand_y` against
  `logits[id] * s_gpu` where `s_gpu = cand_y[r,0] / logits[r, cand_id[r,0] - vocab_offset]`
  if the numpy `1/T` differs by an ulp.
- Greedy rows (T = 0, T <= 1e-4 or NaN): scale 1, `cand_y[r, 0] = max(logits[r])`.

CPU pre-check (no GPU): `../tests/emu_sample_topk.py` runs cases 1, 3, 4 and 5 below
through a functional emulator of the disassembly and passes bit-exact (see its header).

Test cases for 08:30:
1. R = 1, K = 64, random normal logits * 3, T in {1.0, 0.7, 0}.
2. R = 64, K = 64, row_stride = 262144, mixed T; also `vocab_offset = 3 * 65536`.
3. Ties: logits all equal to 0 except 3 entries -> ids of the 3 first, then any 61 zeros;
   Z = 65533 * exp(-max) + ...
4. All top-64 inside one thread's columns (column = c*4096 + 4*t + q for a fixed t):
   exercises 64 knock-outs in one lane.
5. K = 1 and K = 63 (odd K exercises the loop exit after an even round).
6. Large R (e.g. 512 rows, the draft-verify worst case) for timing; expected ~45 us per
   wave of rows (one 1024-thread workgroup per CU), not yet measured.

## Math and layout notes

- Thread t holds 64 scaled logits: register j = 4c + q holds column c*4096 + 4t + q
  (16 coalesced `global_load_b128`, the row is read once).
- K rounds of exact workgroup argmax with knock-out; candidate code = t*64 + j through
  the reductions; one barrier per round (two LDS slots alternate by round parity).
- Round 0 also gives m; all threads then add `exp2((y - m) * log2 e)` over their 64
  registers before the first knock-out; wave sums -> LDS -> wave 0.
- Host merge exactness: the 4 GPUs' `(m_g, Z_g)` give the exact global normalizer
  `Z = sum_g Z_g * exp(m_g - M)`; the merged top-(4K) list carries exact probabilities
  `exp(y - M) / Z` for every candidate.

## Known limits / follow-ups

- Speed: ~1500 cycles per round (two 5-step `ds_bpermute` butterflies + barrier), about
  45 us per row for K = 64 (estimate). A DPP/permlane max on sortable u32 keys plus
  `s_ff1` would cut the butterfly cost ~5x; a threshold prefilter (K-th largest of
  per-thread maxima bounds the K-th largest overall) could skip most rounds.
- NaN logits are not handled (strict compares ignore them).
- Hazard waits are conservative (`s_wait_alu depctr_va_vdst(0) depctr_va_sdst(0)` before
  each DS/VMEM op that reads VALU results); nothing was run on hardware yet.
