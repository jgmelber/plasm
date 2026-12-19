# Plasm Optimization Playbook

A structured engineering reference documenting every verified optimization technique—and every instructive negative result—built across Plasm's bare-metal and `/dev/kfd` inference stack on `gfx1201` (RDNA4), `gfx1151` (RDNA3.5), `gfx950` (CDNA4), `gfx1250` (`DPX (3 XCC)` and `SPX (8 XCC)`), and `host` (x86-64 zero-libc runtime).

Every technique is cataloged with a stable **Technique ID**, **Target Archs**, **Mechanism & Exact Repo File Paths**, **Why It Works (Hardware Physics)**, and **Pitfalls / Regime Boundaries**.

---

## Table of Contents

1. [GEMM & Quantized Matrix Pipelines (`OPT-GEMM-01`..`08`)](#1-gemm--quantized-matrix-pipelines)
2. [Attention, Recurrent State & KV Cache (`OPT-ATTN-01`..`07`)](#2-attention-recurrent-state--kv-cache)
3. [MoE Routing & Expert Parallelism (`OPT-MOE-01`..`06`)](#3-moe-routing--expert-parallelism)
4. [Multi-GPU Collectives & Interconnect (`OPT-COLL-01`..`05`)](#4-multi-gpu-collectives--interconnect)
5. [Speculative Decoding: DFlash2, MTP-3 & DSpark (`OPT-SPEC-01`..`06`)](#5-speculative-decoding-dflash2-mtp-3--dspark)
6. [Continuous-Batching Serving & Radix Prefix Cache (`OPT-SERVE-01`..`05`)](#6-continuous-batching-serving--radix-prefix-cache)
7. [Host, `/dev/kfd`, PM4/AQL Dispatch & Zero-Libc Runtime (`OPT-HOST-01`..`05`)](#7-host-devkfd-pm4aql-dispatch--zero-libc-runtime)
8. [ISA Toolchain, Cross-Arch Translation & `rocjitsu` CPU Verification (`OPT-TOOL-01`..`04`)](#8-isa-toolchain-cross-arch-translation--rocjitsu-cpu-verification)
9. [Negative Results & Dead Ends (`DEAD-01`..`13`)](#9-negative-results--dead-ends)

---

## 1. GEMM & Quantized Matrix Pipelines

### `OPT-GEMM-01`: Multi-Stage TDM Async Tensor-Load Pipelines with Wave-Private LDS
- **Target Archs:** `gfx1250`
- **Mechanism & Repo Files:**
  - Uses `gfx1250` Tensor Data Mover (`TDM`) hardware async DMA descriptors (`toolchain/isa/gfx1250_strict.inc`) to stream weight tiles from HBM directly into per-wave private LDS ring buffers (`STAGES = 2` or `3`) while `v_wmma_*` executes on the prior stage.
  - Because each wave owns its own LDS staging region, the K-loop requires **zero** workgroup barriers (`R4_S_BARRIER`), synchronizing solely on hardware TDM tensor completion counters.
  - Implementations: `arch/gfx1250/engines/muse_spark/kernels/k_gemm_bf16_wmma_n128_tdm.asm`, `arch/gfx1250/engines/muse_spark/kernels/k_gemm_bf16_wmma_n64_tdm3.asm`, `arch/gfx1250/engines/muse_spark/kernels/k_gemm_bf16_wmma_n64_tdm3_sig.asm`, `arch/gfx1250/engines/muse_spark/kernels/k_gemm_bf16_wmma_n64_w2_tdm.asm`.
- **Why It Works (Hardware Physics):**
  - Offloads address generation, bounds clamping, and 2D strided HBM fetches from the VALU/VMEM issue slots to the dedicated TDM engine, freeing VGPRs and issue bandwidth for matrix instructions.
  - Eliminating workgroup barriers inside the K-loop lets independent waves overlap HBM miss latency with WMMA compute without stalling on the slowest wave in the workgroup.
- **Pitfalls / Regime Boundaries:**
  - Never place `R4_S_BARRIER` inside a TDM K-loop (see `DEAD-07`).
  - Weight tiles should use non-temporal TDM hints (`TDM_FLAG_TH_NT`) during decode so streaming weights do not evict hot activations or KV cache lines from L2.
  - At small matrix footprints, overly large `N_TILE=128` LDS footprints cap resident workgroups per CU; switching to 2-wave `N_TILE=64` (`k_gemm_bf16_wmma_n64_w2_tdm.asm`) increases CU wave occupancy to hide memory latency.

### `OPT-GEMM-02`: Single-Wave32 3-Stage Dual-Operand TDM Panel-Pair GEMMs (`M_TILE=64`)
- **Target Archs:** `gfx1250`
- **Mechanism & Repo Files:**
  - Uses a 1-wave32 workgroup (`64x64` output tile) with three wave-private LDS panel-pair stages that stream **both** A (activation) and B (weight) panels via TDM for BF16 and FP8 batched projections, alongside A-double-buffered `M_TILE=64` TDM variants for moderate batch sizes.
  - Implementations: `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_gemm_bf16_m64_n64_ab.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_gemm_fp8_m64_n64_ab.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_gemm_bf16_m16_n64_ab.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_gemm_fp8_m16_n64_ab.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_gemm_bf16_m64_n128_tdm.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_gemm_fp8_m64_n128_tdm.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_gemm_bf16_m64_n64_tdm.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_gemm_fp8_m64_n64_tdm.asm`.
- **Why It Works (Hardware Physics):**
  - Moving from skinny `M<=16` tiles to `M_TILE=64` raises arithmetic intensity by `4x`, transitioning continuous-batching verify and prefill projections from memory-bandwidth-bound to matrix-throughput-bound.
  - A single wave per workgroup eliminates all intra-workgroup barrier overhead while 3-stage dual-operand TDM keeps both HBM and WMMA pipelines saturated.
- **Pitfalls / Regime Boundaries:**
  - Dual-operand FP8 TDM (`k_cb_gemm_fp8_m64_n64_ab.asm`) requires `K % (128 * split_k) == 0` and wins at larger batched verify counts (`M >= 256`); smaller batches (`M <= 128`) should stay on `k_cb_gemm_fp8_m64_n64_tdm.asm` or `m16_n64_ab` to avoid under-filled M-tiles.

### `OPT-GEMM-03`: Native Hardware OCP MXFP4 WMMA & Full-K Scale Preload (`SCALE_MODE=2`)
- **Target Archs:** `gfx1250`
- **Mechanism & Repo Files:**
  - Executes OCP MXFP4 (`E2M1` 4-bit weights + `E8M0` per-32-element block scales) directly in hardware via `v_wmma_scale_f32_16x16x128_f8f6f4` without software dequantization.
  - Preloads all `E8M0` scales for the full `K` dimension (`K <= 4096`) into LDS before entering the K-loop (`SCALE_MODE=2`), cutting per-stage TDM descriptors in half (from 4 to 2 per stage for Gate+Up).
  - Implementations: `arch/gfx1250/engines/muse_spark/kernels/k_gemm_mxfp4_wmma.asm`, `arch/gfx1250/engines/muse_spark/kernels/k_gemm_mxfp4_wmma_sk.asm`, `arch/gfx1250/engines/muse_spark/kernels/k_moe_grouped_gu_highbw_v2.asm`, `arch/gfx1250/engines/muse_spark/kernels/k_moe_grouped_gu_highbw_v3.asm`, `arch/gfx1250/engines/muse_spark/kernels/k_moe_grouped_dn_n256_tdm_v2.asm`, `arch/gfx1250/engines/ergo/kernels/k_ergo_moe_wmma_ind.asm`.
- **Why It Works (Hardware Physics):**
  - Hardware scaled WMMA fuses 4-bit unpacking, E8M0 exponent scaling, and 128-wide dot-product accumulation into a single matrix instruction, achieving nearly `3.56x` memory-traffic reduction over BF16.
  - Preloading the tiny scale plane upfront removes half of the TDM descriptor setup instructions and wait dependencies from the hot K-loop.
- **Pitfalls / Regime Boundaries:**
  - `SCALE_MODE=2` requires the full-K scale buffer per wave to fit comfortably in LDS without reducing workgroup occupancy (`K <= 4096`); larger `K` falls back to `SCALE_MODE=0` per-stage scale streaming.
  - Activation quantization (`k_quant_mxfp4.asm`, `k_quant_mxfp4_active.asm`) must clamp and round consistently with the checkpoint's OCP MXFP4 scale convention.

### `OPT-GEMM-04`: Two-Stage Screened LM Head with Exact Top-K Rescore
- **Target Archs:** `gfx1201`, `gfx1250`, `gfx1151`
- **Mechanism & Repo Files:**
  - Replaces a full-precision scan over 200K–262K vocabulary rows with a cheap low-precision screen (`2-bit` Lloyd-Max on `gfx1201`, `FP8` on `gfx1250`) to select the top-K candidate vocabulary indices per token, followed by an exact full-precision rescore (`Q4_0` / `EXL3 K=8` on `gfx1201`, `BF16` on `gfx1250`) over only those candidates before final argmax.
  - Implementations: `arch/gfx1201/engines/qwen4-exl3/kernels/k_head_screen_2bit_b8_wmma.asm`, `arch/gfx1201/engines/qwen4-exl3/kernels/k_head_screen_2bit_b16_wmma.asm`, `arch/gfx1201/engines/qwen4-exl3/kernels/k_head_pick_top4x64.asm`, `arch/gfx1201/engines/qwen4-exl3/kernels/k_head_verify_exl3_k8_b8.asm`, `arch/gfx1201/engines/qwen4-exl3/kernels/k_head_verify_q4_0_b8.asm`, `arch/gfx1250/engines/muse_spark/kernels/k_lmhead_screen_rescore_argmax.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_lmhead_screen_rescore_argmax.asm`.
  - `gfx1151` (`-DLMH_SCREEN`, `arch/gfx1151/engines/qwen4ctx/gen_lmh.py`, load-time build `arch/gfx1201/engines/qwen4/lmh_screen.inc`): the MTP **draft** head only (first 64K rows). The screen is derived from the engine's own `Q4_0` rows (each nibble to its nearest of 4 levels, `3.5 * d` as an `E5M2` byte; 576 B per row instead of 1,152), the candidates are the rows reaching the 64th largest per-128-row screen maximum, and `k_lmh_pick` rescores them with the exact `Q4_0` arithmetic and tie order. Draft heads `3 x 0.44 -> 3 x 0.19 ms` per step. The verify head stays the full `Q4_0` head: sound bounds on the 2-bit screen error (per-row Cauchy-Schwarz, per-block C-S, L1) run ~68x the actual error and certified 0 of 1,541 decode-time head evaluations, so a screened verify head cannot be proven exact; drafts only propose tokens, so screening them cannot change greedy output.
- **Why It Works (Hardware Physics):**
  - Decode LM-head projections are strictly memory-bandwidth-bound across massive vocabulary tables. Screening cuts weight bytes transferred by `2x–8x` while rescoring a tiny candidate set (`K_cand <= 32..256`) preserves **100% exact top-1 greedy parity** across the entire vocabulary.
  - On `SPX (8 XCC)` TP4 deployments (where each rank holds twice as many vocabulary rows as TP8), the absolute memory-traffic savings double.
- **Pitfalls / Regime Boundaries:**
  - Unlike vocabulary truncation (`DEAD-04`), two-stage screening visits every token in the vocabulary and therefore never collapses on rare, code, or multilingual tokens.
  - For sampling (non-greedy) workloads, `K_cand` must exceed the active `top_k` / nucleus mass; for greedy decode, `top-32` (`FP8`) or `top-256` (`2-bit`) is exact.

### `OPT-GEMM-05`: EXL3 QTIP 4-Bit Trellis + Pre-Quantized `FWHT128` Hardware INT8 WMMA
- **Target Archs:** `gfx1201`
- **Mechanism & Repo Files:**
  - Decodes EXL3 QTIP trellis weights via `mul24` lattice arithmetic directly into signed INT8 registers and feeds them into RDNA4 hardware INT8 WMMA (`v_wmma_i32_16x16x16_iu8`), pairing with a fused pre-quantized 128-point Fast Walsh-Hadamard Transform (`FWHT128`) on activations (`H_128(x * suh)` -> INT8).
  - Implementations: `arch/gfx1201/engines/qwen4-exl3/kernels/k_exl3_fwht_q8_b8.asm`, `arch/gfx1201/engines/qwen4-exl3/kernels/k_exl3_i8_k4_b8_preq.asm`, `arch/gfx1201/engines/qwen4-exl3/kernels/k_exl3_i8_k6_b8_preq.asm`, `arch/gfx1201/engines/qwen4-exl3/kernels/k_exl3_i8_k4_b16.asm`, `arch/gfx1201/engines/qwen4-exl3/kernels/k_exl3_i8_moe_gu_k4_b8_preq.asm`, `arch/gfx1201/engines/qwen4-exl3/kernels/k_exl3_i8_moe_dn_k4_b8.asm`, `arch/gfx1201/engines/qwen4-exl3/pack_exl3_int8.py`.
- **Why It Works (Hardware Physics):**
  - Pre-rotating and quantizing activations once per projection removes redundant per-tile Hadamard transforms from the GEMM inner loop.
  - Hardware `iu8` WMMA delivers higher throughput than FP16/F32 SIMT dequantization while QTIP trellis packing compresses weights to ~4 bits per weight with minimal KL divergence.
- **Pitfalls / Regime Boundaries:**
  - `gfx1151` (RDNA3.5) uses a different WMMA register layout than `gfx1201` (RDNA4), so `gfx1201` WMMA kernels cannot be mechanically translated without a hand rewrite (`arch/gfx1151/translate/isa-map.tsv`).

### `OPT-GEMM-06`: Zero-LDS 2-Row Vectorized BF16/FP8/MXFP4 GEMV & Fused Epilogues
- **Target Archs:** `gfx1250`, `gfx950`, `gfx1201`
- **Mechanism & Repo Files:**
  - For single-token (`B=1`) or ultra-small-batch decode projections, assigns 1 wave per 2 output rows with vectorized `B128` global loads, low VGPR footprint (~24 VGPRs), zero LDS, and zero workgroup barriers, optionally fusing activation functions (`relu2`, `SiLU`) and BF16 packing in the epilogue.
  - Implementations: `arch/gfx1250/engines/ergo/kernels/k_ergo_gemv_bf16.asm`, `arch/gfx1250/engines/kimi_k3/kernels/k_gemv_bf16_k3.asm`, `arch/gfx1250/engines/kimi_k3/kernels/k_gemv_fp8_k3.asm`, `arch/gfx1250/engines/kimi_k3/kernels/k_gemv_mxfp4_k3.asm`, `arch/gfx950/engines/kimi_k3/kernels/k_gemv_bf16_k3.asm`, `arch/gfx950/engines/kimi_k3/kernels/k_gemv_fp8_k3.asm`, `arch/gfx950/engines/kimi_k3/kernels/k_gemv_mxfp4_k3.asm`, `arch/gfx1201/engines/dense/k_gemv_q4k.asm`, `arch/gfx1201/engines/dense/k_gemv_q8.asm`.
- **Why It Works (Hardware Physics):**
  - At `B=1`, matrix units are underutilized because `M=1` wastes 15/16 rows of a 16-row WMMA tile. A zero-LDS, low-VGPR 2-row GEMV maximizes wave occupancy per CU to saturate HBM bandwidth while reusing each loaded activation vector across two weight rows.
- **Pitfalls / Regime Boundaries:**
  - Crosses over to WMMA/MFMA once batch size reaches `B >= 4..8` (speculative verify or continuous batching).
  - Never use relaxed non-zero `s_wait_loadcnt` counts across mixed L1-hit activation loads and HBM-miss weight loads (see `DEAD-05`).

### `OPT-GEMM-07`: Native Wave64 FP8 MFMA with Block-128 Scales & K-Split Mapping
- **Target Archs:** `gfx950`
- **Mechanism & Repo Files:**
  - Maps `gfx1201` Wave32 GEMV/MoE kernels natively to `gfx950` Wave64 using **K-split** (both 32-lane halves process the same output rows on even/odd K blocks, keeping row base addresses in SGPRs, then combining via `C4_RED_PL32` / `C4_WAVE64_RED`).
  - For FP8 checkpoints, uses `v_mfma_f32_16x16x128_f8f6f4` with per-token 128-element activation quantization (`FP8_QX` in `moe_common.inc`) and `128x128` F32 block weight scales.
  - Implementations: `arch/gfx950/engines/qwen4/kernels/k_moe_gu_fp8.asm`, `arch/gfx950/engines/qwen4/kernels/k_moe_dn_fp8.asm`, `arch/gfx950/engines/qwen4/kernels/k_qkv_iqk_b4_mfma.asm`, `arch/gfx950/engines/qwen4/kernels/k_qkv_iqk_b8_mfma.asm`, `arch/gfx950/engines/qwen4/kernels/moe_common.inc`, `arch/gfx950/engines/qwen4/PORTING.md`.
- **Why It Works (Hardware Physics):**
  - K-splitting preserves scalar SGPR row pointers and uniform control flow across all 64 lanes, avoiding VGPR address duplication and half-occupied virtual waves.
  - `16x16x128` FP8 MFMA processes an entire 128-element scale block in a single instruction, amortizing per-block F32 scale multiplication.
- **Pitfalls / Regime Boundaries:**
  - `gfx950` `GLOBAL` immediate offsets are 13-bit signed (`-4096..4095`), and 64/128-bit VGPR tuples must be even-aligned (`PORTING.md`).
  - `VOP2 v_cndmask` with an SGPR `src0` reads two constant-bus values (`SGPR + VCC`); `gfx950` allows only one, silently corrupting half the lanes if not placed in VGPRs.

### `OPT-GEMM-08`: Dynamic Split-K Selection & Topology-Aware Grid Scaling (`DPX (3 XCC)` vs. `SPX (8 XCC)`)
- **Target Archs:** `gfx1250`, `gfx950`, `gfx1201`
- **Mechanism & Repo Files:**
  - Dynamically selects `split_k` (`1, 2, 4, 8, 16`) at dispatch time based on runtime `(M, N, K)` and CU count (`DPX (3 XCC)` vs. `SPX (8 XCC)`), targeting `1x–4x` resident waves per CU while avoiding unnecessary `k_cb_reduce_splitk` barriers once `base_wgs` already saturates the GPU.
  - Implementations: `arch/gfx1250/engines/muse_spark/muse_main.asm`, `arch/gfx1250/engines/muse_spark/dflash2/dflash2_runner.asm`, `arch/gfx1250/engines/muse_spark/serving/muse_batch_816b.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_reduce_splitk.asm`, `arch/gfx1201/engines/qwen4-exl3/kernels/k_reduce_split_k.asm`.
- **Why It Works (Hardware Physics):**
  - Small-`N` projections (`qkv`, `router_pre`, `post_exp`) at low `M` produce fewer output tiles than CUs; splitting along `K` multiplies active workgroups to hide HBM latency across all XCCs.
  - Conversely, on wide `SPX (8 XCC)` TP4 shards (`lm_head`, `gate_up`) or large `M`, reducing `split_k` to `1` or `2` avoids redundant split-K reduction traffic and extra kernel barriers.
- **Pitfalls / Regime Boundaries:**
  - Over-splitting K increases atomic/reduction overhead and fragments L2 reuse of activations. Always benchmark `split_k` thresholds separately for `DPX (3 XCC)` and `SPX (8 XCC)` topologies.

---

## 2. Attention, Recurrent State & KV Cache

### `OPT-ATTN-01`: Cooperative Shared-LDS Double-Buffered Paged GQA with Bank-Conflict Padding
- **Target Archs:** `gfx1250`
- **Mechanism & Repo Files:**
  - In grouped-query attention where 8 Q-heads share 1 KV-head (8 Wave32s per workgroup), all 8 waves cooperatively load each 32-token K and V tile into shared double-buffered LDS (`2 x 9,216 B` buffers, with `136 B` padded row stride = `128 B + 8 B` pad).
  - Waves `0..3` load from `phys_p0` and waves `4..7` from `phys_p1` using a single precomputed constant offset (`8 consecutive lanes = 1 token = 128 B`), prefetching `buf_next` while computing `QK^T + Online Softmax + PV` from `buf_cur` with 1 `R4_S_BARRIER` per tile (non-TDM kernel).
  - Implementation: `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_gqa_mixed_splitkv_bf16.asm`.
- **Why It Works (Hardware Physics):**
  - Replaces 8x redundant per-wave global loads (128 VMEM loads/WG/tile) with 2 coalesced `GLOBAL_LOAD_B128` per thread (`8x` fewer VMEM instructions).
  - Consecutive lanes reading a single 128B token produce 4 fully coalesced 128B cache-line transactions per wave instead of 32 strided transactions (`8x` lower L1/L2 tag pressure per load, `64x` total), and the 8-byte LDS row padding eliminates 128B-stride LDS bank conflicts.
- **Pitfalls / Regime Boundaries:**
  - Preserves exact FP32 online softmax and 2-term BF16 WMMA operand layout (100% bit-exact).
  - Double-buffered LDS (`18,432 B`) is safe only because this kernel uses `GLOBAL_LOAD_B128` rather than TDM; never mix `R4_S_BARRIER` into TDM K-loops (`DEAD-07`).

### `OPT-ATTN-02`: 2-Pass BF16 WMMA Split-KV GQA with Context-Length Crossover
- **Target Archs:** `gfx1250`
- **Mechanism & Repo Files:**
  - Keeps 1-pass fused GQA (`k_gqa_verify_fused_1k_bf16.asm`) for short contexts (`eff_ctx <= 512`) to avoid merge overhead, and switches to 2-pass BF16 WMMA Split-KV (`n_splits = 6` for `512 < eff_ctx <= 4096`, `n_splits = 12` for `eff_ctx > 4096`) distributing KV chunks across `B * n_kv * n_splits` workgroups, followed by a parallel log-sum-exp merge.
  - Implementations: `arch/gfx1250/engines/muse_spark/kernels/k_gqa_verify_fused_1k_bf16.asm`, `arch/gfx1250/engines/muse_spark/kernels/k_gqa_verify_wmma_splitkv_bf16.asm`, `arch/gfx1250/engines/muse_spark/kernels/k_gqa_verify_wmma_splitkv_merge_bf16.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_gqa_splitkv_merge_bf16.asm`, `arch/gfx1250/engines/muse_spark/dflash2/kernels/k_df_gqa_128_wmma_splitkv.asm`, `arch/gfx1250/engines/muse_spark/dflash2/kernels/k_df_gqa_128_wmma_merge.asm`.
- **Why It Works (Hardware Physics):**
  - At `c=1`, 1-pass GQA launches only `B * n_kv` workgroups (e.g., 16 WGs), leaving over 80% of CUs idle as context grows to 2K–8K tokens. Splitting across KV partitions fills all CUs across `DPX (3 XCC)` and `SPX (8 XCC)` so HBM KV reads scale linearly with CU count.
- **Pitfalls / Regime Boundaries:**
  - Below `eff_ctx <= 512`, the extra merge dispatch and partial-buffer traffic outweigh parallelism gains; gate strictly on effective context length (respecting SWA window caps).
  - Always test boundary transitions (`±1` around `512`, `2048`, `4096`, and SWA wrap) for empty splits and causal masking.

### `OPT-ATTN-03`: Per-(Token, Head) FP8 KV Cache with Native `v_wmma_f32_16x16x64_fp8_fp8`
- **Target Archs:** `gfx1250`
- **Mechanism & Repo Files:**
  - Stores paged K and V in OCP FP8 (`E4M3FN`) with per-(token, head) F32 scales (`k_cb_qkvg_rope_paged_kv_fp8.asm`) and executes paged split-KV attention using native `gfx1250` FP8 WMMA (`v_wmma_f32_16x16x64_fp8_fp8`) without software dequantization (`k_cb_gqa_mixed_splitkv_fp8.asm`).
  - Opt-in via `PLASM_CB_FP8_KV=1` in `arch/gfx1250/engines/muse_spark/serving/muse_batch_816b.asm`.
- **Why It Works (Hardware Physics):**
  - Doubles paged KV pool capacity in HBM (preventing admission stalls at high concurrency and long contexts) and halves KV memory bandwidth.
  - `16x16x64` FP8 WMMA computes an entire `head_dim=64` QK dot product in 1 matrix instruction (vs. 2 BF16 `16x16x32` WMMAs) with zero software unpack penalty.
- **Pitfalls / Regime Boundaries:**
  - **Only** beneficial in high-concurrency / long-context serving (`c >= 16`, `ctx >= 2048`) or VRAM-capacity-constrained regimes. Rejected for `c=1` decode where total KV footprint is tiny and attention is latency-bound (`DEAD-12`).

### `OPT-ATTN-04`: Fused Split-K Reduction + QK-RMSNorm + RoPE + Paged KV Scatter
- **Target Archs:** `gfx1250`, `gfx950`
- **Mechanism & Repo Files:**
  - Combines split-K partial reduction of `qkvg_proj`, per-head Q/K RMSNorm, rotary position embeddings (RoPE), gate extraction, and paged KV cache scatter into a single kernel dispatch.
  - Implementations: `arch/gfx1250/engines/muse_spark/kernels/k_reduce_qkvg_rope_kv_bf16_w8g.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_qkvg_rope_paged_kv.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_qkvg_rope_paged_kv_fp8.asm`, `arch/gfx1250/engines/muse_spark/dflash2/kernels/k_df_qkv_norm_rope_128.asm`, `arch/gfx950/engines/qwen4/kernels/k_qk_norm_rope_idx_b8.asm`.
- **Why It Works (Hardware Physics):**
  - Eliminates 3–4 intermediate global-memory round trips and associated kernel-launch/barrier drains per layer on every attention block, keeping Q/K/V vectors hot in registers from reduction through KV writeout.
- **Pitfalls / Regime Boundaries:**
  - Must handle hybrid SWA rolling-window indices vs. full-attention linear indices cleanly, and distinguish interleaved RoPE `(2i, 2i+1)` (`arch/gfx1250/engines/ergo/kernels/k_ergo_qk_rope_kv.asm`) from split-half RoPE.

### `OPT-ATTN-05`: Hybrid 3:1 Attention (SWA/Full, MLA NoPE + KDA, GDN Delta-Rule) & Specialized Residuals
- **Target Archs:** `gfx1250`, `gfx950`, `gfx1201`
- **Mechanism & Repo Files:**
  - Implements native kernels for modern hybrid decoder families:
    - **GDN (Gated DeltaNet) recurrent state:** causal Conv1D `k=4` + SiLU and delta-rule state updates (`arch/gfx1201/engines/qwen4-dflash2/q4_kernels/k_conv4_silu_b8.asm`, `arch/gfx1201/engines/qwen4-dflash2/q4_kernels/k_delta128_b8_fast.asm`, `arch/gfx950/engines/qwen4/kernels/k_pf_gdn_delta.asm`, `arch/gfx1151/engines/qwen4ctx/pf_gdn_scan.s`).
    - **KDA (Kimi Delta Attention) + MLA (Multi-Latent Attention, NoPE + output gate) + Block Attention Residuals:** `arch/gfx1250/engines/kimi_k3/kernels/k_kda_conv4_silu_k3.asm`, `arch/gfx1250/engines/kimi_k3/kernels/k_kda_recurrent_k3.asm`, `arch/gfx1250/engines/kimi_k3/kernels/k_mla_decode_k3.asm`, `arch/gfx1250/engines/kimi_k3/kernels/k_attn_res_k3.asm` (with Wave64 CDNA4 twins in `arch/gfx950/engines/kimi_k3/kernels/`).
    - **Spherical Residual Gate + 4-in-1 Sub-Layer Tail (`post_norm -> res_blend -> next_norm -> BF16`):** `arch/gfx1250/engines/ergo/kernels/k_ergo_blend_norm.asm`, `arch/gfx1250/engines/ergo/kernels/k_ergo_res_blend.asm`.
- **Why It Works (Hardware Physics):**
  - Keeps recurrent state matrices (`128x128`) in registers/LDS during decode updates, avoiding O(L) KV traffic on 75% of layers, while fusing residual blending with surrounding RMSNorms removes hundreds of memory-bound elementwise launches per token.
- **Pitfalls / Regime Boundaries:**
  - Recurrent delta states must be maintained in FP32 math (even if stored in half precision) to prevent drift over long generations, and speculative rollback must snapshot or only commit accepted positions.

### `OPT-ATTN-06`: Qwen Sparse Attention (QSA) Long-Context Indexer & Top-K Selection
- **Target Archs:** `gfx1151`, `gfx950`, `gfx1201`
- **Mechanism & Repo Files:**
  - Implements the QSA sparse-attention pipeline—indexer query/key RoPE preparation, block scoring, deterministic top-K selection, sparse attention, and output combine—enabling up to 1,048,576-token context windows on unified-memory `gfx1151` and datacenter `gfx950`.
  - Implementations: `arch/gfx1151/engines/qwen4ctx/qsa_iprep.s`, `arch/gfx1151/engines/qwen4ctx/qsa_qk_rope.s`, `arch/gfx1151/engines/qwen4ctx/qsa_score.s`, `arch/gfx1151/engines/qwen4ctx/qsa_topk.s`, `arch/gfx1151/engines/qwen4ctx/qsa_attn.s`, `arch/gfx1151/engines/qwen4ctx/qsa_combine.s`, `arch/gfx950/engines/qwen4/kernels/k_gqa_idx_b8_v3.asm`, `arch/gfx950/engines/qwen4/kernels/k_idx_select_b8_v2.asm`.
- **Why It Works (Hardware Physics):**
  - Bounds attention memory traffic to a fixed top-K subset of historical KV positions regardless of sequence length, turning linear-in-context decode bandwidth into near-constant cost at 16K–1M tokens.
- **Pitfalls / Regime Boundaries:**
  - Top-K tie-breaking must be deterministic (e.g., index-ordered) so greedy decode remains reproducible across runs and batch sizes.

### `OPT-ATTN-07`: Hybrid Full + Sliding-Window Paged KV Allocator (`page_size=16`)
- **Target Archs:** `host`, `gfx1250`
- **Mechanism & Repo Files:**
  - Reference-counted paged KV allocator (`serving/paged_kv.asm`, `serving/serving_consts.inc`) supporting heterogeneous layers: full-attention pages remain pinned for the full sequence while SWA pages beyond the sliding window are evicted in-place via `kv_hybrid_evict_swa_window` / `kv_hybrid_evict_swa_window_ex`.
  - Sized to `CB_KV_POOL_PAGES = 40960` (`arch/gfx1250/engines/muse_spark/serving/muse_batch_consts.inc`) so high-concurrency long-context batches (`64 x 8K` tokens) fit without triggering admission throttling.
- **Why It Works (Hardware Physics):**
  - Decouples logical sequence length from contiguous VRAM allocation, eliminates external fragmentation, enables Copy-on-Write prefix sharing, and reclaims SWA pages immediately once they scroll out of window.
- **Pitfalls / Regime Boundaries:**
  - Pool page count must account for reserved safety headroom and active decode growth; under-provisioning causes severe queueing starvation at high concurrency (`c=64` at 8K context).

---

## 3. MoE Routing & Expert Parallelism

### `OPT-MOE-01`: Co-Occurrence Graph-Partitioned Expert Placement (`build_ep_remap.py`)
- **Target Archs:** `gfx1250`, `host`
- **Mechanism & Repo Files:**
  - Offline calibration tool (`arch/gfx1250/engines/muse_spark/build_ep_remap.py`) that refines per-layer expert-to-rank bijections via `refine_coact_swaps` to minimize **joint** co-activation of experts placed on the same GPU across speculative blocks (rather than only marginal expert frequency).
  - Consumed at runtime by `arch/gfx1250/engines/muse_spark/kernels/k_moe_router_muse_remap.asm`, `arch/gfx1250/engines/muse_spark/kernels/k_reduce_router_dedup_b8_remap.asm`, and `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_split_rtr_router_push_ag_bf16.asm`.
- **Why It Works (Hardware Physics):**
  - In synchronous Expert Parallelism (EP4 / EP8), every collective barrier waits for the **single most-loaded GPU** (`max_g active_g`). Reducing `E[max_g active_g]` by even 1 expert per layer cuts end-to-end straggler latency across all 60+ MoE layers without touching a single floating-point operation.
- **Pitfalls / Regime Boundaries:**
  - **Objective mismatch:** A placement optimized for padded `M_TILE=32` serving tiles can regress `c=1` unique-active-expert latency (and vice versa). Calibrate separate remap tables for `c=1` (`unique active` objective) vs. high-batch serving (`padded tile` objective), and always validate bijection integrity and held-out p95 max load.

### `OPT-MOE-02`: Deduplicated Active-Expert Dispatch & GPU-Indirect MoE Execution
- **Target Archs:** `gfx1250`, `gfx950`, `gfx1201`
- **Mechanism & Repo Files:**
  - Deduplicates routed `(token, slot)` pairs into a compact list of unique active experts per batch (`uniq_ids`, `uniq_mask`, `uniq_slots`) directly on the GPU, so each active expert's weights are read from memory **once** across all tokens that selected it.
  - GPU-indirect MoE kernels read router outputs directly from VRAM, eliminating all per-layer host synchronization round trips (`1` single `kfd_mgpu_sync_all` per token across all 64 layers in Ergo).
  - Implementations: `arch/gfx1250/engines/muse_spark/kernels/k_moe_dedup_compact_b8.asm`, `arch/gfx1250/engines/muse_spark/kernels/k_reduce_router_dedup_preexp_33wg_b8.asm`, `arch/gfx1250/engines/ergo/kernels/k_ergo_moe_wmma_ind.asm`, `arch/gfx1250/engines/ergo/kernels/k_ergo_moe_q4_ind.asm`, `arch/gfx1250/engines/ergo/kernels/k_ergo_moe_norm_reduce_ind.asm`, `arch/gfx950/engines/qwen4/kernels/k_router_select_dedup_b4.asm`, `arch/gfx1201/engines/qwen4-exl3/kernels/k_router_dedup_b16.asm`.
- **Why It Works (Hardware Physics):**
  - Speculative verify blocks (`B=8`) exhibit high expert reuse across adjacent draft tokens; reading each unique expert weight matrix once instead of once per token cuts MoE HBM traffic dramatically.
  - Keeping routing decisions entirely device-resident removes dozens of host-GPU sync bubbles per token.
- **Pitfalls / Regime Boundaries:**
  - On `gfx1250` `k_ergo_moe_q4_ind.asm`, launching 256 WGs for 8 small scalar slots added dispatch overhead; compacting to 32 WGs with an 8-slot scalar loop cut kernel latency by more than `3x`.

### `OPT-MOE-03`: Parallel Zero-Host-Overhead MoE Bucketing & Persistent `M_TILE=32` Work-Stealing
- **Target Archs:** `gfx1250`
- **Mechanism & Repo Files:**
  - Parallel GPU bucketing (`k_cb_moe_bucket_m32.asm`, `k_cb_moe_bucket_fast.asm`) assigns 1 WG per local expert (with `-DNGPUS_4` supporting 64 local experts on EP4 via 2 experts/lane prefix sum) to group batched tokens into `M_TILE=32` expert tiles without host involvement.
  - Persistent work-stealing kernels (`k_cb_moe_gather_persist.asm`, `k_cb_moe_gu_mxfp4_m32_persist.asm`, `k_cb_moe_dn_mxfp4_m32_persist.asm`, `k_cb_rmsnorm_tiles_persist.asm`) loop exclusively over active `(expert, tile)` pairs.
- **Why It Works (Hardware Physics):**
  - At high concurrency (`M=128..2048`), static worst-case grids waste massive dispatch and early-exit cycles on empty expert tiles. Persistent work-stealing launches a fixed grid sized to CU count and dynamically balances uneven token counts across experts.
- **Pitfalls / Regime Boundaries:**
  - Persistent grids must be tuned to avoid over-launching at moderate batch sizes (`c=16`); at `c=1` (`B=8`) with `bar=0` pipelining, static `v3_pipe` early-exit (5 instructions) can outperform persistent loops due to lower concurrent spin contention (`DEAD-03`).

### `OPT-MOE-04`: Fused Gate+Up+SwiGLU + In-Epilogue OCP MXFP4 Quantization
- **Target Archs:** `gfx1250`
- **Mechanism & Repo Files:**
  - Computes both `gate_proj` and `up_proj` in the same K-loop, applies `SwiGLU(gate, up)` in registers, and quantizes the resulting intermediate activation directly to OCP MXFP4 (`E2M1` + `E8M0` per-32-element block scale, `32 cols/wave = 1 exact MXFP4 block`) before writing out to HBM for `down_proj`.
  - Implementations: `arch/gfx1250/engines/muse_spark/kernels/k_moe_grouped_gu_highbw_v2.asm`, `arch/gfx1250/engines/muse_spark/kernels/k_moe_grouped_gu_highbw_v3.asm`, `arch/gfx1250/engines/muse_spark/kernels/k_lxe_moe_gu_v3_pipe.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_moe_gu_mxfp4_m32_persist.asm`.
- **Why It Works (Hardware Physics):**
  - Aligning each Wave32 to 32 output columns makes every wave own an exact 32-element MXFP4 quantization group, allowing `amax` reduction via intra-wave DPP/permute with zero LDS or cross-wave synchronization.
  - Eliminates a standalone `SwiGLU` launch, a standalone `k_quant_mxfp4` launch, and two full intermediate HBM read/write passes per MoE layer.
- **Pitfalls / Regime Boundaries:**
  - Keep `STAGES=2` in `N_TILE=64` high-occupancy `gu` kernels; `STAGES=3` crosses the LDS/VGPR occupancy cliff (`DEAD-10`).

### `OPT-MOE-05`: Dual-Expert MFMA Packing & Grouped Prefill Tiling
- **Target Archs:** `gfx950`
- **Mechanism & Repo Files:**
  - Decode `down_proj` (`arch/gfx950/engines/qwen4/kernels/k_moe_dn_fp8.asm`) packs **two distinct experts** into a single `16x16x128` MFMA instruction (A rows `0..7` = expert `a`, rows `8..15` = expert `b`; B cols `0..7` / `8..15` = tokens of `a` / `b`; off-diagonal lanes zero-scaled).
  - Prefill MoE (`arch/gfx950/engines/qwen4/kernels/k_moe_ggu_fp8.asm`, `arch/gfx950/engines/qwen4/kernels/k_moe_gdn_fp8.asm`) sorts picks by expert into tiles of up to 128 picks so each expert's weights are streamed once per 128-pick tile instead of once per 16-pick tile.
- **Why It Works (Hardware Physics):**
  - At `B=1..4` decode, a single expert activates too few tokens to fill a 16-column MFMA; packing two experts doubles effective matrix utilization while maintaining a fixed deterministic reduction order.
  - Widening prefill expert tiles from 16 to 128 picks cuts weight-read traffic by up to `8x`.
- **Pitfalls / Regime Boundaries:**
  - `gu` writes intermediate `h` already rounded to BF16 (matching `dn`'s quantization input) to avoid redundant FP32-to-BF16 rounding inside `dn`.

### `OPT-MOE-06`: Mega-Fused Router + Pre-Expert Split + Peer Push
- **Target Archs:** `gfx1250`
- **Mechanism & Repo Files:**
  - Uses a 3-Wave32/WG heterogeneous-wave kernel (`arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_split_rtr_router_push_ag_bf16.asm`) where Waves `0..1` pack `pre_expert` slices and push them directly to remote peers via `B128_SYS`, while Wave `2` simultaneously executes the 256-expert Top-8 router and EP4/EP8 remap directly from the fused `router_pre` output.
- **Why It Works (Hardware Physics):**
  - Deletes 62 standalone router kernel dispatches per step and eliminates intermediate HBM write/read traffic for router logits, overlapping XGMI P2P pushes with router top-K selection inside the same workgroup.
- **Pitfalls / Regime Boundaries:**
  - Supports both EP8 (`32` experts/rank) and EP4 (`64` experts/rank) dynamically via runtime expert-count register checks without recompilation.

---

## 4. Multi-GPU Collectives & Interconnect

### `OPT-COLL-01`: Zero-Barrier 3-Slot Self-Cleaning Lamport P2P Collectives over XGMI
- **Target Archs:** `gfx1250`
- **Mechanism & Repo Files:**
  - Replaces two-phase `barrier + copy` collectives with lock-free Lamport P2P inboxes over XGMI using `GLOBAL_STORE_B128_SYS` / `GLOBAL_LOAD_B128_SYS` (`TH_BYPASS | SCOPE_SYS`).
  - Uses a **3-slot rotating ring** per GPU (`cur_slot`, `(cur_slot + 1) % 3`, `(cur_slot + 2) % 3`): every collective polls for non-sentinel data (`-0.0` = `0x8000` in BF16 or `0x80000000` in F32; valid outputs canonicalize `-0.0 -> +0.0`), consumes `cur_slot`, and self-cleans `(cur_slot + 2) % 3` back to sentinel—eliminating all cross-GPU barrier dispatches (`372` barriers/step removed in continuous batching).
  - Implementations: `arch/gfx1250/engines/muse_spark/kernels/k_lamport_ar_attn_tail_32wg_b8.asm`, `arch/gfx1250/engines/muse_spark/kernels/k_lamport_moe_finalize_32wg_b8.asm`, `arch/gfx1250/engines/muse_spark/kernels/k_lamport_ag_postffn_tail_32wg_u4_b8.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_lamp_push_rs_bf16.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_lamp_rs_push_ag_bf16.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_lamp_ag_bf16_8gpu.asm`, `arch/gfx1250/engines/ergo/kernels/k_ergo_lamport_ar_4gpu.asm`.
- **Why It Works (Hardware Physics):**
  - Data words themselves act as completion flags, collapsing `data write + fence + flag write + flag poll + data read` into a single `B128_SYS` transaction per 16 bytes.
  - The 3-slot ring guarantees a fast GPU can advance one collective ahead of a lagging peer without overwriting the peer's unread slot or colliding with the slot being cleared.
- **Pitfalls / Regime Boundaries:**
  - **Never alias inbox memory** between different decode paths (e.g., `B=1` prefill vs. `B=8` verify); stale non-sentinel words from a prior path cause immediate false-ready reads and silent numerical divergence! Always isolate or re-initialize inboxes across path switches.
  - All producers must canonicalize `-0.0` to `+0.0` before writing to a Lamport inbox, or the consumer will spin forever on a legitimate zero value.

### `OPT-COLL-02`: Producer-Epilogue Direct `B128_SYS` Push into Peer Lamport Inboxes
- **Target Archs:** `gfx1250`
- **Mechanism & Repo Files:**
  - Fuses the collective `PushRS` or `PushAG` phase directly into the epilogue of the producing GEMM, split-K reducer, or MoE scatter kernel, staging 64x64 tiles through LDS when needed so every remote peer write is a fully coalesced 16-byte `GLOBAL_STORE_B128_SYS`.
  - Implementations: `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_gemm_bf16_m64_n64_ab_rs.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_gemm_bf16_m64_n64_tdm.asm` (`flags=2`), `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_reduce_splitk_push_ag_bf16.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_moe_norm_scatter_push_rs_bf16.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_split_rtr_preexp_push_ag_bf16.asm`.
- **Why It Works (Hardware Physics):**
  - Deletes 124–186 standalone push dispatches and `bar=1` drains per step, avoids writing intermediate activations to local HBM only to immediately re-read them in a push kernel, and overlaps XGMI egress with GEMM tail waves.
- **Pitfalls / Regime Boundaries:**
  - Remote pushes **must** be coalesced `B128_SYS` (staging through LDS if the producer's register layout is transposed). Issuing scalar `B16_SYS` remote pushes saturates the fabric with 2-byte transactions and regresses severely (`DEAD-09`).

### `OPT-COLL-03`: Topology-Specialized 2-Level (8-GPU DPX) vs. 1-Hop Full-Mesh (4-GPU SPX) Collectives
- **Target Archs:** `gfx1250`
- **Mechanism & Repo Files:**
  - Matches collective routing to physical interconnect topology:
    - **8-GPU `DPX (3 XCC)`:** Uses 2-level hierarchical Reduction/Gather (intra-pair local + cross-pair XGMI) for low-WG decode collectives, and 7-peer `B128_SYS` Lamport RS+AG for high-batch continuous batching.
    - **4-GPU `SPX (8 XCC)`:** Compiles `-DNGPUS_4` variants with 3 remote peers over 1-hop full-mesh XGMI, single 4-peer parallel poll batches, and tightened `R4_S_NOP 7` spin-poll intervals.
  - Implementations: `arch/gfx1250/engines/muse_spark/kernels/k_lamport_ar_attn_tail_32wg_b8.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_lamp_ar1hop_attn_tail_bf16.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_lamp_ar1hop_8k_f32.asm`, `arch/gfx1250/engines/ergo/kernels/k_ergo_lamport_ar_4gpu.asm`, `arch/gfx1250/engines/kimi_k3/kernels/k_allreduce_8gpu_k3.asm`.
- **Why It Works (Hardware Physics):**
  - On 4-GPU full-mesh SPX, every peer is 1 direct XGMI hop away; a 2-level scheme would needlessly double synchronization latency. On 8-GPU DPX at `B=8`, 2-level hierarchical reduction avoids 7-way fan-in contention on tiny payloads (`DEAD-13`).
- **Pitfalls / Regime Boundaries:**
  - Dual-mode binaries (`muse_spark_kfd`) auto-detect `n_gpus == 4` vs. `8` at runtime and select the matching collective kernel set and inbox stride (`slot << 24, peer << 22` for 4-GPU vs. 8-GPU geometry).

### `OPT-COLL-04`: Fused Collective + Residual Gate + Post-Norm + Next-Layer Pre-Norm Tails
- **Target Archs:** `gfx1250`
- **Mechanism & Repo Files:**
  - Fuses the Lamport AllReduce/AllGather consumer directly with post-attention/post-FFN RMSNorm, residual gating, next-sublayer pre-RMSNorm, optional OCP MXFP4 activation quantization, and even DFlash2 tap captures + final-layer norm.
  - Implementations: `arch/gfx1250/engines/muse_spark/kernels/k_lamport_ar_attn_tail_32wg_b8.asm`, `arch/gfx1250/engines/muse_spark/kernels/k_lamport_ag_postffn_tail_32wg_u4_b8.asm`, `arch/gfx1250/engines/muse_spark/kernels/k_reduce_lamport_ag_norm_q4_32wg_b8.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_lamp_ag_attn_tail_bf16.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_lamp_ag_postffn_tail_bf16.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_lamp_ag_preexp_norm_q4.asm`.
- **Why It Works (Hardware Physics):**
  - Eliminates 3–5 separate memory-bound elementwise dispatches and full-GPU barriers per collective boundary, keeping reduced hidden states in registers/LDS through normalization and quantization.
- **Pitfalls / Regime Boundaries:**
  - When a fused tail computes cross-WG `sum_sq` in a scratch buffer (`ssq_scratch`), **always** clear the previous scratch slot even on the last layer (`L61`) when next-layer norm is skipped; leaving stale `ssq_scratch` residue causes subtle cross-step non-determinism on subsequent calls!

### `OPT-COLL-05`: `bar=0` Atomic-Counter Pipelining Across Dense-to-Collective and MoE `gu->dn` Edges
- **Target Archs:** `gfx1250`
- **Mechanism & Repo Files:**
  - Replaces full-GPU `bar=1` AQL drains with `bar=0` (`kfd_mgpu_enqueue_nobar` / `kfd_mgpu_enqueue_nobar_norel`) paired with VRAM `GLOBAL_ATOMIC_ADD_U32` per-tile or per-slot completion counters (`TDM_SIG`).
  - Applied across 4 dense edges (`#1 qkvg -> #2 rope`, `#5 o_proj -> #6 attn_tail`, `#7 router_pre -> #8+#9 dedup`, `#13 post_exp -> #14 postffn_tail`) and the MoE `#10 gu -> #11 dn` per-slot handoff.
  - Implementations: `arch/gfx1250/engines/muse_spark/kernels/k_lxe_moe_gu_v3_pipe.asm`, `arch/gfx1250/engines/muse_spark/kernels/k_lxe_moe_dn_v3_pipe.asm`, `arch/gfx1250/engines/muse_spark/kernels/k_lamport_ar_attn_tail_pipe_b8.asm`, `arch/gfx1250/engines/muse_spark/kernels/k_lamport_ag_postffn_tail_pipe_b8.asm`, `arch/gfx1250/engines/muse_spark/dflash2/kernels/k_df_gemm_bf16_n128_tdm_sig.asm`, `arch/gfx1250/engines/muse_spark/dflash2/kernels/k_df_gemm_fp8_wmma_n128_tdm_sig.asm`.
- **Why It Works (Hardware Physics):**
  - Preserves the optimal workgroup grid for **both** producer (wide 128–256 WG GEMM) and consumer (narrow 8–33 WG reducer/collective) while eliminating the full-GPU end-of-pipe drain between them.
  - Consumer workgroups launch into idle CUs during producer tail waves and begin XGMI pushes or `down_proj` slots the instant their specific input slice completes.
- **Pitfalls / Regime Boundaries:**
  - **Only** pipeline when the consumer grid is small relative to total CUs (e.g., 8–33 WGs behind a 128–256 WG producer). Launching a *wide* spinning consumer (160–576 WGs) behind a narrow collective starves the collective on CUs and L2 and regresses (`DEAD-03`).
  - Producer data must be L2-coherent (`SCOPE_DEV`) before signaling the atomic counter; never rely on un-flushed CU VL1 writes across concurrent `bar=0` kernels.

---

## 5. Speculative Decoding: DFlash2, MTP-3 & DSpark

### `OPT-SPEC-01`: DFlash2 Block Drafter Weight-Concatenation Fusion & FP8 WMMA Draft Path
- **Target Archs:** `gfx1250`, `gfx1201`
- **Mechanism & Repo Files:**
  - Concatenates draft projections that share an input activation (`ctx_k + ctx_v`, `q_proj + k_proj + v_proj + attn_conv_proj`, `gate_proj + up_proj + mlp_conv_proj`) at load time and quantizes DFlash2 weights on-the-fly to OCP FP8 (`E4M3FN`) executed via `k_df_gemm_fp8_wmma_n128_tdm_sig.asm` (with fast scalar `S_LOAD_B256` `scale_a` path for `M <= 8`).
  - Implementations: `arch/gfx1250/engines/muse_spark/dflash2/dflash2_runner.asm`, `arch/gfx1250/engines/muse_spark/dflash2/safetensors_dflash2.asm`, `arch/gfx1250/engines/muse_spark/dflash2/kernels/k_df_gemm_fp8_wmma_n128_tdm_sig.asm`, `arch/gfx1250/engines/muse_spark/dflash2/kernels/k_df_rmsnorm_fp8.asm`, `arch/gfx1250/engines/muse_spark/dflash2/kernels/k_df_swiglu_gu_bf16.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_df_swiglu_fp8.asm`, `arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_df_dyn_conv_res_rmsnorm_fp8.asm`, `arch/gfx1201/engines/qwen4-dflash2/kernels/k_df_wmma_fp4_b8.asm`.
- **Why It Works (Hardware Physics):**
  - Target verification enforces 100% exact output distribution regardless of draft weight precision. Weight concatenation turns multiple tiny, bandwidth-starved draft GEMMs into single CU-saturating waves, while FP8 halves draft weight reads across all 5 draft layers and the draft LM head.
- **Pitfalls / Regime Boundaries:**
  - Aggressive draft quantization (`Q4_0` / `MXFP4` on `fc`/`conv` in `arch/gfx1201/bench/dflash-fp4/`) can degrade acceptance length (`AL`) enough to offset the faster draft step; always gate draft quantization on held-out `AL` across both prose and random-token prompts.

### `OPT-SPEC-02`: Durable Chunked-Prefill Tap Capture & Zero-Copy Shared Donor Prefix Ring
- **Target Archs:** `gfx1250`
- **Mechanism & Repo Files:**
  - Captures all prompt rows overlapping the final `<= 2,048` tokens at target tap layers during chunked causal prefill (`arch/gfx1250/engines/muse_spark/serving/muse_prefill_chunked.asm`) and populates the DFlash2 draft context KV ring in a single batched pass (`k_cb_df_taps_pack.asm` Mode 2 for TP8 / Mode 3 for TP4, `k_cb_df_qkv_rope_ring.asm`).
  - On RadixAttention prefix hits in continuous batching, `k_cb_df_gqa_128.asm` / `k_cb_df_gqa_128_wmma.asm` unpacks `(req_slot, donor_slot, prefix_len)` per request and reads `[ring_begin .. prefix_len-1]` directly from the donor's intact circular ring with zero KV copy (`sv_df_ring_on_write`, `sv_df_find_donor` in `arch/gfx1250/engines/muse_spark/serving/muse_serve_816b.asm`).
- **Why It Works (Hardware Physics):**
  - DFlash2's acceptance length depends heavily on seeing full target-layer hidden-state context across the prompt suffix. Without durable prefill tap capture or donor ring reuse on prefix hits, draft context starts empty and `AL` collapses by `~2x`.
  - Zero-copy donor indirection restores full warm `AL` with zero extra HBM copy traffic or VRAM duplication.
- **Pitfalls / Regime Boundaries:**
  - Donor tracking must verify circular ring wrap-around (`2,048`-token rolling window) before granting a donor slot; if the donor has overwritten the shared prefix range, fall back cleanly to local refill.

### `OPT-SPEC-03`: Heterogeneous Zen 5 AVX-512 / L3-Resident CPU Drafter with Async GPU Verify Overlap
- **Target Archs:** `gfx1201`, `host`
- **Mechanism & Repo Files:**
  - Runs the `Q8_0` DFlash2 drafter (`272 MiB`) across 64 Zen 5 CPU cores using AVX-512 VNNI—fitting 100% inside the 384 MiB L3 cache—in both Linux `/dev/kfd` (`arch/gfx1201/engines/qwen4-dflash2/cpu_drafter/dflash2_cpu.c`, `df_cpu_bridge.c`) and bare-metal UEFI (`baremetal/drivers/amd_gfx12/dflash2_cpu_bm.c`, `amd_qwen4_exl3_int8.inc`) with BAR2 auto-kick.
- **Why It Works (Hardware Physics):**
  - When a small drafter fits entirely in CPU L3 cache, multi-core AVX-512 VNNI aggregate L3 bandwidth and sub-microsecond barrier latency beat discrete-GPU GDDR6 launch and memory latency, while freeing GPU VRAM and overlapping host work with GPU verify.
- **Pitfalls / Regime Boundaries:**
  - Wins only when the drafter footprint fits in CPU L3 (e.g., `~272 MiB` on 384 MiB L3). Larger multi-GiB drafters on datacenter multi-GPU nodes should stay on HBM GPUs.

### `OPT-SPEC-04`: Device-Chained MTP-3 Decode Loop (Single Host Sync per Speculative Step)
- **Target Archs:** `gfx950`, `gfx1201`
- **Mechanism & Repo Files:**
  - Uploads token embedding and Engram PLE tables to VRAM (`arch/gfx950/engines/qwen4/kernels/k_tok_embed.asm`, `k_ple_lookup.asm`, `k_tok_ple_b8.asm`) and maintains a device-resident token history (`ACT_TOK_HIST`), allowing all 3 MTP draft steps and the `B=4` verify pass to chain on the GPU with **one** `kfd_sync` per speculative step (`arch/gfx950/engines/qwen4/main.asm`, `arch/gfx950/engines/qwen4/notes/gpu_loop.md`).
- **Why It Works (Hardware Physics):**
  - Eliminates 3–4 host-GPU round-trip sync bubbles and CPU embedding/PLE stalls per speculative step, keeping the GPU command processor continuously fed.
- **Pitfalls / Regime Boundaries:**
  - Host writes to `ACT_TOK_HIST` over the BAR rely on doorbell HDP flush + dispatch acquire; GPU-to-host readbacks (`KSLOT_HOST_ARGMAX`, `KSLOT_HOST_DRAFTS`) must target system-coherent GTT (`sc0 sc1`) rather than BAR-mapped VRAM.

### `OPT-SPEC-05`: RadixArk DSpark Markov Bigram Bias & Acceptance-Rate Confidence Head
- **Target Archs:** `gfx1250`, `gfx950`
- **Mechanism & Repo Files:**
  - Implements the DSpark speculative drafter's rank-256 `VanillaMarkov` bigram logit bias and `AcceptRatePredictor` confidence head (`arch/gfx1250/engines/kimi_k3/kernels/k_dspark_markov_conf_k3.asm`, `arch/gfx950/engines/kimi_k3/kernels/k_dspark_markov_conf_k3.asm`), verified on CPU via `tests/kimi_k3/test_kimi_k3_rocjitsu.py`.
- **Why It Works (Hardware Physics):**
  - Injecting low-rank bigram transition priors directly into draft logits improves speculative token alignment at negligible compute cost, while the confidence head enables dynamic early-stop of draft chains when predicted acceptance drops.
- **Pitfalls / Regime Boundaries:**
  - Confidence thresholds must be calibrated against target verify step cost vs. draft step cost so early stopping does not sacrifice easy multi-token runs.

### `OPT-SPEC-06`: Fused Draft Top-1 Reduction & In-Epilogue Argmax
- **Target Archs:** `gfx1250`, `gfx1201`
- **Mechanism & Repo Files:**
  - Computes per-tile top-1 `(logit, token_id)` directly inside the draft LM-head GEMM epilogue (`arch/gfx1250/engines/muse_spark/serving/kernels/df_top1.inc`, `df_top1_epilogue.inc`, `df_top1_reduce.inc`, `k_cb_df_top1_reduce.asm`), avoiding materialization of full `[M, vocab_local]` FP32/BF16 logit tensors in HBM.
- **Why It Works (Hardware Physics):**
  - At `M=512` and `vocab_local=25,256..50,512`, writing full draft logits consumes tens of megabytes of HBM bandwidth per step; reducing to 1 `(val, idx)` pair per output tile cuts epilogue traffic by over `100x` with zero accuracy loss.
- **Pitfalls / Regime Boundaries:**
  - Uses deterministic tie-breaking (lowest `token_id` wins on equal logits) so greedy draft proposals are bit-reproducible across workgroup scheduling orders.

---

## 6. Continuous-Batching Serving & Radix Prefix Cache

### `OPT-SERVE-01`: Zero-Libc Arena-Allocated RadixAttention Prefix Tree
- **Target Archs:** `host`
- **Mechanism & Repo Files:**
  - Implements an arena-allocated 64-byte-node RadixAttention tree (`serving/radix_tree.asm`, `serving/serving_consts.inc`) using chained `FNV-1a64 + SplitMix64` page-token hashing, open-addressed hash table with backward-shift deletion, and intrusive O(1) LRU eviction of unpinned leaf pages.
  - Verified by a 100,000-operation randomized CPU soak test (`serving/test_serving_phase1.c`) with zero leaks or corruption.
- **Why It Works (Hardware Physics):**
  - Fixed 64-byte nodes align cleanly to x86-64 cache lines with zero `malloc`/`free` allocator overhead or heap fragmentation, keeping prefix lookup and insertion in the single-digit microsecond range even at tens of thousands of cached pages.
- **Pitfalls / Regime Boundaries:**
  - Open-addressed hash capacity (`SV_CB_RADIX_HASH_CAP`) must remain at least `2x` `SV_CB_RADIX_MAX_NODES` to keep probe chains short under heavy churn.

### `OPT-SERVE-02`: Unified `c=1` / `c>=2` Prefix Pool Mirroring & Strict FCFS Page-Reservation Admission
- **Target Archs:** `host`, `gfx1250`
- **Mechanism & Repo Files:**
  - Mirrors `c=1` prefill KV pages and DFlash2 donor rings into the continuous-batching RadixAttention pool (`sv_cb_mirror_c1_prefix` in `arch/gfx1250/engines/muse_spark/serving/muse_serve_816b.asm`) so subsequent multi-request waves immediately hit warm prefix cache.
  - Admits queued requests in strict **FCFS order by `ConnMeta.req_id`** (`sv_cb_admit_queued`), reserving required KV pages atomically and stopping admission at the oldest queued request whose reservation does not fit.
- **Why It Works (Hardware Physics):**
  - Unifying `c=1` and `c>=2` pools eliminates cold-start misses when traffic transitions from single-user to concurrent load.
  - Strict FCFS page-reservation admission prevents short requests from endlessly jumping ahead of long-context requests, eliminating multi-minute tail-latency starvation and out-of-KV-page deadlocks.
- **Pitfalls / Regime Boundaries:**
  - Slot-order (`0..SV_MAX_CONNS`) admission scanning without `req_id` ordering causes severe head-of-line unfairness under mixed prompt lengths.

### `OPT-SERVE-03`: Wide-Chunk Causal Prefill (`PF_MAX_CHUNK=4096`) with Dedicated Row Budget
- **Target Archs:** `gfx1250`, `gfx1151`, `gfx950`
- **Mechanism & Repo Files:**
  - Processes long prompts in causal chunks up to `PF_MAX_CHUNK=4096` tokens (`arch/gfx1250/engines/muse_spark/serving/muse_prefill_chunked.asm`, `arch/gfx1151/engines/qwen4ctx/gen_pf.py`, `arch/gfx950/engines/qwen4/pf_host.inc`), dispatching `M_TILE=64` BF16 TDM GEMMs (`k_cb_gemm_bf16_m64_n128_tdm.asm`) and chunked WMMA causal attention (`k_gqa_chunked_prefill_wmma_bf16.asm`).
- **Why It Works (Hardware Physics):**
  - Widening the prefill chunk from `1024` to `4096` cuts the number of full-model weight-streaming passes over HBM by `4x` on 8K+ prompts, amortizing MoE and dense weight loads across 4x more tokens per pass.
- **Pitfalls / Regime Boundaries:**
  - Activation and P2P scratch slabs must be sized for worst-case `PF_MAX_CHUNK` and TP4/EP4 shard widths (`1536` MoE tiles); under-sized slabs cause silent out-of-bounds corruption.

### `OPT-SERVE-04`: Raw Linux `epoll` HTTP/1.1 + SSE Server with `TCP_NODELAY`, Batched SSE Writes & Queueing
- **Target Archs:** `host`
- **Mechanism & Repo Files:**
  - Zero-libc raw-syscall TCP + `epoll` server (`serving/http_epoll.asm`, `arch/gfx1250/engines/muse_spark/serving/muse_serve_816b.asm`) with:
    - `TCP_NODELAY=1` set immediately after `accept4` (eliminates Nagle 40 ms delayed-ACK stalls on small SSE chunks).
    - `sv_fmt_sse_chunk` batching all speculative accepted tokens from one verify step into a single `write()` syscall.
    - `SV_MAX_CONNS=256` and `listen(512)` so high concurrency (`c=128+`) queues cleanly into active CB slots with zero dropped sockets.
    - `"ignore_eos": true` and exact `"verify_steps"` reporting in JSON/SSE `usage` payloads for reproducible benchmarking.
- **Why It Works (Hardware Physics):**
  - Eliminates Python/libc/TLS framing overhead, Nagle kernel timers, and per-token syscall thrashing, bringing live HTTP/SSE step latency within noise of bare-metal CLI execution.
- **Pitfalls / Regime Boundaries:**
  - Never close incoming sockets when active CB slots are full; queue accepted connections up to `SV_MAX_CONNS` and drain via FCFS admission (`OPT-SERVE-02`).

### `OPT-SERVE-05`: Pluggable Arch- & Model-Agnostic Serving Core (`serving/`) with JSON FSM
- **Target Archs:** `host`
- **Mechanism & Repo Files:**
  - Separates all generic serving infrastructure (`serving/http_epoll.asm`, `serving/paged_kv.asm`, `serving/radix_tree.asm`, `serving/scheduler.asm`, `serving/plasm_serve.h`, `serving/plasm_serve.c`, `serving/openai_proxy.py`) from model/GPU backends via a clean 4-callback `PlasmServeBackend` (`alloc_vram`, `enqueue`, `kick_all`, `sync_all`) and zero-libc `.o` linking.
  - Supports GPU-side constrained JSON FSM logit masking (`arch/gfx1250/engines/muse_spark/serving/kernels/k_lmhead_reduce_softcap_argmax_fsm.asm`).
- **Why It Works (Hardware Physics):**
  - Allows new models and GPU targets (`gfx1201`, `gfx1151`, `gfx950`, `gfx1250`) to inherit tested continuous batching, paged KV, RadixAttention, and OpenAI SSE serving with zero duplicated host code and zero libc dependencies.
- **Pitfalls / Regime Boundaries:**
  - Verify `make -C serving verify-zero-libc` (`nm -u` empty) whenever modifying the assembly serving primitives.

---

## 7. Host, `/dev/kfd`, PM4/AQL Dispatch & Zero-Libc Runtime

### `OPT-HOST-01`: Direct `/dev/kfd` Static Zero-Libc ELF64 Runtime & Bare-Metal UEFI Execution
- **Target Archs:** `host`, `gfx1201`, `gfx1151`, `gfx950`, `gfx1250`
- **Mechanism & Repo Files:**
  - Issues raw Linux `open`/`ioctl`/`mmap` syscalls directly to `/dev/kfd` and writes PM4 (`gfx1201`, `gfx1151`) or AQL (`gfx950`, `gfx1250`) packets directly into user-space ring buffers, linked with `ld -static -nostdlib` (verified by `! readelf -lW <bin> | grep -q INTERP` and `GNU_STACK RW`).
  - On `gfx1201`, also cold-boots the GPU from bare-metal UEFI without an OS (`baremetal/efi/`, `baremetal/drivers/amd_gfx12/`).
  - Implementations: `arch/gfx1201/runtime/kfd.asm`, `arch/gfx1151/runtime/kfd.asm`, `arch/gfx950/runtime/kfd.asm`, `arch/gfx1250/runtime/kfd.asm`, `arch/gfx1250/runtime/kfd_mgpu.asm`.
- **Why It Works (Hardware Physics):**
  - Removes the entire ROCr/HIP/PyTorch runtime stack, cutting binary size to ~50 KB, eliminating dynamic-loader and driver-layer dispatch jitter, and giving cycle-exact control over cache scopes, barriers, and doorbell timing.
- **Pitfalls / Regime Boundaries:**
  - Because `-static -nostdlib` issues raw `syscall` instructions, `LD_PRELOAD` emulators (`rocjitsu`) cannot intercept the static host binary directly; use `tests/rocjitsu/harness.py` (`ctypes` libc `open`/`ioctl`/`mmap`) to test the identical `.bin` GPU kernels on CPU (`OPT-TOOL-02`).

### `OPT-HOST-02`: VRAM-Resident Kernel Code & Kernargs with Pre-Recorded Packet Replay (`--ib-replay`)
- **Target Archs:** `gfx1250`, `gfx950`, `gfx1201`
- **Mechanism & Repo Files:**
  - Allocates both GPU kernel `.bin` code objects and per-dispatch kernarg slabs in device VRAM (rather than PCIe-mapped GTT) and records an entire multi-layer verify/draft packet sequence into a replayable buffer (`kfd_mgpu_ib_alloc` / `--ib-replay`), patching only dynamic step fields (`pos`, `slot`, `active_len`) before replay.
  - Implementations: `arch/gfx1250/runtime/kfd_mgpu.asm`, `arch/gfx1250/engines/muse_spark/muse_main.asm`, `arch/gfx950/bench/k_kapatch.asm`, `arch/gfx950/bench/kapatch.py`.
- **Why It Works (Hardware Physics):**
  - Fetching kernargs and instruction cache lines from GTT over PCIe adds microsecond-scale stalls to every kernel launch and breaks `bar=0` pipelining. Moving both to VRAM and replaying pre-built packet rings collapses host enqueue overhead to a couple of microseconds per 62-layer step.
- **Pitfalls / Regime Boundaries:**
  - Every dynamic parameter (RoPE position, Lamport slot index, Split-KV split count, KV context length) must be directly patched or read via device-resident indirection; missing a patch silently replays stale metadata.

### `OPT-HOST-03`: Fine-Grained AQL Packet Headers (`NOREL`, `NOBAR`, `SYSTEM` Acquire) & Host-BAR GL2 Coherency
- **Target Archs:** `gfx1250`, `gfx950`
- **Mechanism & Repo Files:**
  - Uses explicit AQL packet headers (`arch/gfx1250/runtime/kfd_mgpu.asm`):
    - `0x0B02` (`AQL_HDR_DISP_AGENT`): `bar=1, acq=AGENT, rel=AGENT` (standard coherent boundary).
    - `0x0302` (`AQL_HDR_DISP_AGENT_NOREL`): `bar=1, acq=AGENT, rel=NONE` (omits L2 release flush when producer already wrote `SCOPE_DEV`).
    - `0x0802` / `0x0002` (`NOBAR` / `NOBAR_NOREL`): `bar=0` concurrent pipelining.
    - `0x1502` (`AQL_HDR_DISP_SYS`): `acq=SYSTEM, rel=SYSTEM` after CPU BAR writes (`rep movsq` + `sfence`) into VRAM (`arch/gfx1250/engines/ergo/ergo_main.asm`).
- **Why It Works (Hardware Physics):**
  - On 8-XCC `SPX (8 XCC)` GPUs, every `bar=1` EOP drain and full-L2 release flush incurs substantial command-processor synchronization latency across all 8 XCCs. Dropping redundant `rel=AGENT` on `SCOPE_DEV` producers avoids wasted L2 writebacks, while `sfence + acq=SYSTEM` prevents GL2 from serving stale host-written embedding lines.
- **Pitfalls / Regime Boundaries:**
  - Never drop `acq=AGENT` across dependent dispatches unless the consumer directly bypasses VL1/KL1 (`SCOPE_DEV` / `SCOPE_SYS`); dropping acquire causes silent VL1/KL1 incoherence (`DEAD-02`).

### `OPT-HOST-04`: Early Doorbell Kick & Parallel `SYS_clone` Safetensors Loaders
- **Target Archs:** `host`, `gfx1250`
- **Mechanism & Repo Files:**
  - **Early Doorbell Kick:** Rings `kfd_mgpu_kick_all` after enqueuing the first head batch of packets (`head = 16`) during IB replay, then enqueues the remainder while the GPU command processor is already fetching and launching the first layers (`arch/gfx1250/engines/muse_spark/muse_main.asm`, `arch/gfx1250/engines/muse_spark/dflash2/dflash2_runner.asm`).
  - **Parallel `SYS_clone` Loader:** Spawns per-GPU Linux threads via raw `SYS_clone` using SSE2 64B streaming copies to load hundreds of GiB of safetensors shards in parallel directly into each GPU's HBM (`arch/gfx1250/engines/muse_spark/safetensors_muse.asm`, `arch/gfx1250/engines/ergo/safetensors_ergo.asm`).
- **Why It Works (Hardware Physics):**
  - Overlapping host ring writes with GPU command-processor prefetch hides ring-population latency at step boundaries.
  - Per-GPU `SYS_clone` threads saturate PCIe Gen5 x16 links across all GPUs simultaneously with zero libc pthread overhead.
- **Pitfalls / Regime Boundaries:**
  - Sweep `head` (`4/8/16/32`) carefully on multi-GPU setups; kicking one rank far ahead of others can introduce cross-GPU Lamport arrival skew.

### `OPT-HOST-05`: Hardware-Safe Executable Guard Padding (`+4096 B`) & In-Place Dispatch Profiling
- **Target Archs:** `gfx1250`, `gfx950`, `gfx1201`
- **Mechanism & Repo Files:**
  - Pads every allocated GPU kernel code BO by `+4096 B` of zeroed executable guard memory beyond the assembled `.bin` length (`arch/gfx1250/engines/ergo/ergo_main.asm`, `arch/gfx1250/engines/kimi_k3/kimi_k3_main.asm`, `arch/gfx950/engines/kimi_k3/kimi_k3_host.asm`).
  - Uses lightweight timestamp-signal profiling (`tools/prof/plasm_prof.asm`, `tools/prof/plasm_prof.inc`, `tools/prof/plasm_prof_report.py`) to profile raw PM4/AQL dispatches in-place without ROCm profiler distortion.
- **Why It Works (Hardware Physics):**
  - AMDGPU instruction prefetchers fetch ahead past `s_endpgm`; without executable guard padding at the end of a kernel BO, speculative I$ prefetch can cross an unmapped page boundary and trigger a fatal GPUVM page fault.
- **Pitfalls / Regime Boundaries:**
  - Always allocate `+4096 B` guard padding on every kernel BO, even for tiny 88-byte utility kernels.

---

## 8. ISA Toolchain, Cross-Arch Translation & `rocjitsu` CPU Verification

### `OPT-TOOL-01`: Pure-NASM Strict ISA Encoders with Automated Zero-Invalid Disassembly Gates
- **Target Archs:** `gfx1201`, `gfx950`, `gfx1250`
- **Mechanism & Repo Files:**
  - Encodes every GPU instruction via hand-verified NASM macro headers (`toolchain/isa/rdna4_gfx12.inc`, `toolchain/isa/cdna4_gfx950.inc`, `toolchain/isa/gfx1250_strict.inc`) with zero raw `.long` escape hatches.
  - Enforces two automated CPU-only gates on every kernel:
    1. Byte-exact encoder verification against the LLVM assembler (`toolchain/verify/cdna4_verify.py` + `toolchain/isa/tests/cdna4_gfx950_tests.asm`).
    2. Full binary disassembly via `toolchain/verify/amdgpu.py` / `toolchain/verify/rdna.py` (`--arch <arch> --skip-desc 256`) requiring **0 invalid instructions**.
- **Why It Works (Hardware Physics):**
  - Gives deterministic, bit-exact control over instruction scheduling, register allocation, cache policies (`TH_NT`, `SCOPE_DEV`, `SCOPE_SYS`), and TDM/WMMA/MFMA pairings without compiler heuristic regressions—while the LLVM disassembly gate catches encoding bugs immediately on CPU before touching silicon.
- **Pitfalls / Regime Boundaries:**
  - Watch out for NASM macro variable name collisions (`%assign` inside a helper macro clobbering a caller's local variable) and silent bitfield truncation on signed immediate offsets (`PORTING.md`).

### `OPT-TOOL-02`: 100% CPU-Only `rocjitsu` / `mirage` Kernel Execution & Wait-Hazard Verification
- **Target Archs:** `gfx950`, `gfx1250`
- **Mechanism & Repo Files:**
  - Executes assembled `.bin` AMDGPU kernels directly on a host CPU via the `rocjitsu` / `mirage` emulator (`tests/rocjitsu/harness.py`, `tests/rocjitsu/run_rocjitsu_test.py`, `tests/rocjitsu/test_gfx950_kernels.py`, `tests/rocjitsu/test_gfx1250_kernels.py`, `tests/kimi_k3/test_kimi_k3_rocjitsu.py`) with hardware wait-counter hazard checking (`--wait-checking on` / `all`), verifying numerical outputs against FP64 NumPy references.
- **Why It Works (Hardware Physics):**
  - Decouples kernel bring-up, numerical parity testing, and `s_wait_*` / `s_waitcnt` hazard detection from scarce multi-GPU hardware leases, catching out-of-order memory hazards and bit-level math bugs in milliseconds on CPU.
- **Pitfalls / Regime Boundaries:**
  - `RocjitsuKFD` uses `ctypes` libc `open`/`ioctl`/`mmap` so `LD_PRELOAD=librocjitsu.so` can intercept `/dev/kfd`, while loading the exact same `.bin` GPU kernel binaries used by the static `-nostdlib` host engine.

### `OPT-TOOL-03`: Deterministic Source-to-Source `gfx1201 -> gfx1151` ISA Translation
- **Target Archs:** `gfx1151`
- **Mechanism & Repo Files:**
  - Assembles unchanged `gfx1201` NASM kernels to words, lifts them with `llvm-objdump` (enforcing byte-for-byte re-assembly parity), rewrites architectural deltas via a cited rule table (`arch/gfx1151/translate/isa-map.tsv`, `arch/gfx1151/translate/plasm_isa.py`), re-assembles for `gfx1151`, and rebuilds the `gfx11` kernel descriptor (`arch/gfx1151/translate/build_kernels.sh`).
- **Why It Works (Hardware Physics):**
  - Lets `gfx1151` (RDNA3.5) reuse dozens of tuned `gfx1201` Wave32 kernels automatically without maintaining a forked assembly tree, reserving hand-written `gfx1151` assembly (`arch/gfx1151/engines/qwen4ctx/`) strictly for long-context QSA and `gfx11` `iu8` WMMA prefill kernels.
- **Pitfalls / Regime Boundaries:**
  - Kernels using `gfx12`-only instructions (`wmma_fp8`, `cvt_fp8`, or `gfx12` WMMA register layouts) cannot be auto-translated and are marked unsupported in `arch/gfx1151/translate/isa-map.tsv`.

### `OPT-TOOL-04`: Explicit CDNA4 Hardware Hazard Macros & `ktest` / `PLL` Verification Discipline
- **Target Archs:** `gfx950`, `gfx1201`
- **Mechanism & Repo Files:**
  - Encodes every non-interlocked `gfx950` pipeline hazard (transcendental -> VALU, VALU -> SGPR/VCC -> VMEM, VALU -> DPP/permlane, VMEM store > 8B -> data VGPR overwrite, `v_dot*` -> VALU) as explicit named macros (`C4_HAZ_*` in `toolchain/isa/cdna4_gfx950.inc`), validated via `arch/gfx950/tests/ktest/selftest/` and `arch/gfx950/tests/ktest/ktest.py`.
  - Documented continual-compilation verification gates (`Gate 1` static ISA -> `Gate 2` fault-contained dry run -> `Gate 3` real-trace numerical parity -> `Gate 4` persistent A/B benchmark) in `docs/SELF_EVOLUTION_RFC.md`.
- **Why It Works (Hardware Physics):**
  - CDNA4 omits hardware scoreboard interlocks on several rare cross-unit paths to save area/power; explicit hazard macros make timing contracts auditable and prevent Heisenbugs that depend on wave scheduling.
- **Pitfalls / Regime Boundaries:**
  - Never promote a kernel based on an isolated microbenchmark alone; always gate on full-engine token-hash repeatability and interleaved A/B blocks.

---

## 9. Negative Results & Dead Ends

Every entry below was built, verified, and **empirically rejected or reverted** based on hardware physics. Documenting these dead ends prevents future re-invention.

### `DEAD-01`: Q8_0 Activation Exchange over XGMI at Small/Medium Batch (`M <= 512`)
- **Target Archs:** `gfx1250`
- **What Was Tried:** Block-64 Q8_0 (`INT8` + `BF16` scale, ~`1.94x` wire compression) zero-barrier Lamport `AR8k` and `AG8k` collectives across `M = 8, 128, 256, 512` to halve XGMI P2P egress bytes.
- **Why It Failed (Hardware Physics):**
  - Native BF16 `B128_SYS` Lamport collectives already achieve high effective XGMI egress bandwidth, meaning the majority of live collective step time at `M <= 512` is **non-wire overhead** (separate push launches, `bar=1` drains, norm tails, and cross-GPU arrival skew)—not wire bytes.
  - Software INT8 pack/unpack (`v_rndne` / `v_cvt_i32` / `v_bfe_i32`), halved WG parallelism, and lane-0-only `B128_SYS` scale fabric transactions add more compute and fabric-transaction overhead than halving the wire payload saves.
- **Regime Boundary / What Works Instead:** Do **not** compress activations over high-bandwidth XGMI for `M <= 512`; instead fuse direct coalesced BF16 `B128_SYS` pushes into the producing GEMM epilogue (`OPT-COLL-02`). Activation compression only wins on severely bandwidth-starved interconnects (e.g., PCIe) or much larger `M`.

### `DEAD-02`: `--csbar` (`CS_PARTIAL_FLUSH`-Only) Barriers & VL1/KL1 Incoherence
- **Target Archs:** `gfx1250`
- **What Was Tried:** Enabling `--csbar` (`arch/gfx1250/engines/muse_spark/muse_main.asm`, `arch/gfx1250/runtime/kfd_mgpu.asm`) to replace full `AGENT`-scope AQL barriers (`0x0B02`) with `CS_PARTIAL_FLUSH`-only compute-shader drains.
- **Why It Failed (Hardware Physics):**
  - `CS_PARTIAL_FLUSH` waits for prior compute waves to retire from CUs, but does **not** invalidate per-CU vector L1 (`VL1`) or scalar constant L1 (`KL1`) caches. Subsequent dispatches scheduled on the same CU silently read stale activation or routing lines cached from earlier layers, corrupting outputs.
- **Regime Boundary / What Works Instead:** Keep `acq=AGENT` (`0x0B02` or `0x0302` `NOREL` when producers use `SCOPE_DEV`) on `bar=1` boundaries (`OPT-HOST-03`), and use explicit `SCOPE_DEV` + atomic-counter `bar=0` pipelining (`OPT-COLL-05`) only on audited producer-consumer edges.

### `DEAD-03`: Spinning `bar=0` Consumers & Persistent Contention on 8-XCC SPX
- **Target Archs:** `gfx1250` (`SPX (8 XCC)`)
- **What Was Tried:**
  1. Adding `wait_flag_ptr` + `GLOBAL_INV_CU` to wide `k_gemm_bf16_wmma_n128_tdm.asm` (160–576 WGs) launched `bar=0` behind 32–64 WG collectives (`#6->#7`, `#12->#13`, `#14->#1`).
  2. Launching 512 persistent `#11 dn` WGs `bar=0` concurrently behind 768 persistent `#10 gu` WGs at `c=1`.
- **Why It Failed (Hardware Physics):**
  - Launching hundreds of spinning consumer WGs concurrently with a narrow producer saturates CU wave slots and L2 bandwidth with poll traffic, starving the producer waves that are supposed to set the completion flag.
  - At `c=1`, static `v3_pipe` kernels exit empty expert slots in 5 scalar instructions without holding CU slots, whereas persistent loops keep all 512–768 WGs resident and contending.
- **Regime Boundary / What Works Instead:** Only launch **narrow** consumers (`8–33` WGs) `bar=0` behind **wide** producers (`OPT-COLL-05`), never the reverse.

### `DEAD-04`: Truncated Draft Vocabulary Head & Acceptance-Length Collapse
- **Target Archs:** `gfx1250`, `gfx1201`, `gfx950`
- **What Was Tried:** Truncating the speculative drafter's vocabulary head to only the top-K most frequent English tokens (e.g., 40,960 rows) to shrink draft LM-head reads.
- **Why It Failed (Hardware Physics / Statistical Regime):**
  - Any target token outside the truncated vocabulary has **zero** probability of being proposed by the drafter, forcing immediate speculative rejection. On multilingual text, code, technical identifiers, or random-token prompts, acceptance length collapses toward `AL = 1.0`, destroying net decode throughput for a negligible savings in draft LM-head time.
- **Regime Boundary / What Works Instead:** Use full-vocabulary two-stage screening (`OPT-GEMM-04`) or fused in-epilogue top-1 reduction (`OPT-SPEC-06`), which preserve 100% vocabulary coverage and zero `AL` loss.

### `DEAD-05`: Out-of-Order `LOADCNT` Wait Non-Determinism in Double-Buffered GEMV/WMMA
- **Target Archs:** `gfx1250`
- **What Was Tried:** Double-buffered GEMV/WMMA inner loops using partial `s_wait_loadcnt 3` or `s_wait_loadcnt 6` to overlap Bank 1 activation loads with Bank 0 weight loads (`arch/gfx1250/engines/ergo/`).
- **Why It Failed (Hardware Physics):**
  - AMDGPU `LOADCNT` tracks the **total count** of outstanding VMEM loads, not FIFO arrival order across different memory tiers. Fast L1-hit activation loads from Bank 1 can return and decrement `LOADCNT` *before* slow HBM-miss weight loads from Bank 0 complete—causing the wave to consume uninitialized or prior-iteration weight registers and producing subtle, intermittent multi-token non-determinism.
- **Regime Boundary / What Works Instead:** Use exact `s_wait_loadcnt 0` (hiding latency via high wave occupancy per CU) or separate hardware async DMA counters (TDM tensor-load counters for weights vs. `LOADCNT` for activations). Validate every kernel under `rocjitsu --wait-checking all` (`OPT-TOOL-02`).

### `DEAD-06`: Float Atomics (`GLOBAL_ATOMIC_ADD_F32`) in Split-K & Collective Reductions
- **Target Archs:** `gfx1250`, `gfx950`, `gfx1201`
- **What Was Tried:** Accumulating split-K GEMM partials or MoE scatter outputs directly via floating-point atomic adds (`GLOBAL_ATOMIC_ADD_F32`).
- **Why It Failed (Hardware Physics):**
  - Floating-point addition is non-associative. Workgroup arrival order varies nondeterministically across CUs and XCCs, causing 1-ULP rounding jitter that flips near-tie greedy argmax tokens and destroys trajectory-hash repeatability (and slows down under atomic contention on shared output addresses).
- **Regime Boundary / What Works Instead:** Plasm enforces **zero** `GLOBAL_ATOMIC_ADD_F32` across all kernels; all split-K, Lamport RS, and MoE scatter reductions write to disjoint per-split/per-peer slots and reduce in a fixed deterministic order. Integer atomics (`GLOBAL_ATOMIC_ADD_U32`) are used strictly for completion counters.

### `DEAD-07`: `R4_S_BARRIER` Inside `gfx1250` TDM K-Loops
- **Target Archs:** `gfx1250`
- **What Was Tried:** Sharing a single LDS staging buffer across multiple waves in a TDM GEMM/MoE K-loop synchronized with `R4_S_BARRIER`.
- **Why It Failed (Hardware Physics):**
  - Mixing workgroup barriers with multi-wave TDM tensor loads inside a tight K-loop stalls every wave on the slowest HBM miss and risks tensor-queue ordering/deadlock hazards when waves diverge on boundary tiles.
- **Regime Boundary / What Works Instead:** Give each wave its own private LDS ring buffer (`OPT-GEMM-01`, `OPT-GEMM-02`) with **zero** `R4_S_BARRIER` inside any TDM K-loop (`k_moe_grouped_gu_highbw_v2.asm`, `k_cb_gemm_bf16_m64_n64_ab.asm`).

### `DEAD-08`: Replicated `pre_expert_proj` / `post_expert_proj` Across TP Ranks
- **Target Archs:** `gfx1250`
- **What Was Tried:** Replicating full `pre_expert_proj` and `post_expert_proj` weights on every GPU to eliminate the corresponding AllGather collectives.
- **Why It Failed (Hardware Physics):**
  - Replicating these projections multiplies per-GPU HBM weight reads by `TP` (`4x` or `8x`). At low batch sizes, the added HBM weight-streaming cost vastly exceeds the microsecond-scale latency of a small-payload Lamport AllGather over XGMI.
- **Regime Boundary / What Works Instead:** Keep `pre_expert_proj` and `post_expert_proj` tensor-parallel sharded and eliminate collective overhead via producer-epilogue `B128_SYS` pushes (`OPT-COLL-02`) and `bar=0` pipelining (`OPT-COLL-05`).

### `DEAD-09`: Uncoalesced `B16_SYS` Remote Pushes & Per-Wave `GLOBAL_WB_CU` Flushes
- **Target Archs:** `gfx1250`
- **What Was Tried:**
  1. Pushing BF16 GEMM outputs directly to peer Lamport inboxes using 2-byte `GLOBAL_STORE_B16_SYS` from transposed WMMA register layouts.
  2. Keeping L1-coalesced scalar `B16` stores in `#11 dn` and issuing a per-wave `GLOBAL_WB_CU` (`global_wb`) before signaling `#12 moe_finalize` `bar=0` (`SPX (8 XCC)`).
- **Why It Failed (Hardware Physics):**
  - `B16_SYS` floods the XGMI/UALoE fabric with 2-byte uncoalesced transactions (8x lower fabric efficiency than `B128_SYS`).
  - Issuing `global_wb` at the end of every wave across thousands of MoE waves triggers ~180K CU VL1 writebacks per step, stalling concurrent waves sharing the same CUs.
- **Regime Boundary / What Works Instead:** Stage through LDS (or `v_permlane16` / `ds_bpermute`) to emit coalesced `GLOBAL_STORE_B128_SYS` (`OPT-COLL-02`) or `GLOBAL_STORE_B32_DEV`/`B64_DEV` without `global_wb`.

### `DEAD-10`: `STAGES=3` in High-Occupancy `N_TILE=64` MoE `gu`
- **Target Archs:** `gfx1250`
- **What Was Tried:** Increasing the TDM pipeline depth from `STAGES=2` to `STAGES=3` in `N_TILE=64` (2-Wave32) grouped MoE `gu` (`k_moe_grouped_gu_highbw_v2.asm` / `v3.asm`).
- **Why It Failed (Hardware Physics):**
  - Because `gu` streams **two** weight matrices (`gate` + `up`) per stage, adding a 3rd LDS stage pushes per-workgroup LDS and VGPR usage across the CU occupancy cliff, dropping resident workgroups per CU from 6 to 4 and exposing more HBM tail latency than the extra prefetch stage hides.
- **Regime Boundary / What Works Instead:** Use `STAGES=2` + `SCALE_MODE=2` (Full-K Scale Preload) for 2-matrix `gu` (`52 KiB` LDS -> 6 WGs/CU), reserving `STAGES=3` for single-matrix `dn` (`k_moe_grouped_dn_n256_tdm_v2.asm`) and single-wave `M_TILE=64` panel-pair GEMMs (`OPT-GEMM-02`).

### `DEAD-11`: Single-Kernel Mega-Fusion of Wide GEMMs into Narrow Collectives
- **Target Archs:** `gfx1250` (`SPX (8 XCC)`)
- **What Was Tried:** Fusing `#5 o_proj` directly into `#6 attn_tail` (64 WGs) and `#13 post_exp` directly into `#14 postffn_tail` (32 WGs) into single mega-kernels (`k_oproj_lamport_ar_mega_b8.asm`, `k_postexp_lamport_ag_mega_b8.asm`).
- **Why It Failed (Hardware Physics):**
  - A wide HBM-bound GEMM needs 256+ WGs to saturate all CUs across 8 XCCs, whereas a small-payload Lamport collective degrades under P2P contention if run with 256+ WGs. Forcing both into 32–64 WGs cuts HBM CU concurrency by `4x–8x`, and when the edge is already `bar=0` pipelined, mega-fusion eliminates zero `bar=1` drains while severely slowing the GEMM.
- **Regime Boundary / What Works Instead:** Use `bar=0` atomic-counter pipelining (`OPT-COLL-05`) so the GEMM runs at 256+ WGs and the collective runs at 32 WGs concurrently.

### `DEAD-12`: FP8 KV Cache for Single-User (`c=1`) Decode
- **Target Archs:** `gfx1250`
- **What Was Tried:** Enabling FP8 KV cache (`--fp8-kv`, `k_gqa_verify_splitkv_fp8.asm`) for single-user (`c=1`) decode at 1K–8K context.
- **Why It Failed (Hardware Physics):**
  - At `c=1`, even an 8K full-attention layer reads only a few megabytes of KV cache per GPU—well below a microsecond of HBM bandwidth floor. Attention latency is dominated by launch, softmax, and scale-handling overhead, so FP8 KV quantization/dequantization adds latency with zero bandwidth benefit.
- **Regime Boundary / What Works Instead:** Keep lossless BF16 KV with 2-pass WMMA Split-KV (`OPT-ATTN-02`) for `c=1`. Reserve hardware FP8 WMMA KV (`OPT-ATTN-03`) strictly for high-concurrency / long-context serving (`c >= 16`, `ctx >= 2048`) where aggregate KV reads reach gigabytes per step.

### `DEAD-13`: 1-Hop Direct AllReduce at Low WG Count on 8-GPU 2-Level Topologies & Scheduler Prefill Caps
- **Target Archs:** `gfx1250`, `host`
- **What Was Tried:**
  1. Replacing 2-level 8-GPU AllReduce with 1-hop 7-peer direct AllReduce at 32 WGs on `DPX (3 XCC)`.
  2. Capping prefill rows aggressively inside the continuous-batching scheduler (`scheduler.asm`) to reduce mixed-batch step jitter.
- **Why It Failed (Hardware Physics):**
  1. On a 2-level 8-GPU topology, 7-way simultaneous fan-in at 32 WGs creates cross-pair link contention that is slower than a 2-level intra-pair + cross-pair tree.
  2. Artificial scheduler prefill caps starve prefill tokens, fragmenting `M_TILE=64` GEMM efficiency and regressing both first-token latency and aggregate serving throughput.
- **Regime Boundary / What Works Instead:** Match collective topology to hardware (`OPT-COLL-03`) and decouple prefill row budgets with wide `PF_MAX_CHUNK=4096` chunks (`OPT-SERVE-03`) rather than throttling the scheduler.
