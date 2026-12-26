# gfx1151 (AMD Strix Halo, RDNA 3.5) port of the Qwen4 `/dev/kfd` engine

This directory runs Plasm's Qwen4-35B-A3B engine (`arch/gfx1201/engines/qwen4`) on the
Radeon 8060S iGPU of Strix Halo (gfx1151). The gfx1201 build is unchanged: `make` in `arch/gfx1201/engines/qwen4`
builds the same engine as before. Everything below is opt-in.

## Parts

| Path | What it does |
|---|---|
| `arch/gfx1151/runtime/` | Host runtime: raw KFD ioctls and a PM4 compute queue for gfx1151, with the same symbols as `arch/gfx1201/runtime/kfd.asm`. It finds the gfx11.5 KFD node from the topology, maps the doorbell slice as ROCr does, enables the runtime (`AMDKFD_IOC_RUNTIME_ENABLE`) before the queue exists, and creates and starts the queue in `kfd_init`, before the process's large allocations (the queue-start workaround in Known limits), then checks it with one fence. `kfd_init` returns an error code when the queue does not start; the engine then exits with status 3. |
| `arch/gfx1151/translate/` | Source-to-source translator from Plasm's gfx1201 kernels to gfx1151. NASM assembles each unchanged kernel to gfx12 words; `llvm-objdump` lifts them (the lift must re-assemble byte for byte); `plasm_isa.py` rewrites the text; `llvm-mc --mcpu=gfx1151` assembles it; the descriptor is rebuilt for gfx11. Every rule and its LLVM citation is in `isa-map.tsv`. |
| `arch/gfx1151/engines/qwen4/` | The gfx1151 chunked prefill, `prefill_qwen4.asm` and `prefill_qwen4.inc` (`PF=1`): trunk pieces of `PF_C` rows (128 to 4096, default 2048); with `PF_MOE_C` > `PF_C` (default 8192, a multiple of `PF_C`, at most 16384) the routed MoE runs once per layer over `PF_MOE_C` rows and the GDN layers overlap a piece's input GEMM with the previous piece's scan. `build_qwen4.sh` copies them over the shared `arch/gfx1201/engines/qwen4` copies, which upstream's gfx1100 target builds unchanged. |
| `arch/gfx1151/engines/qwen4ctx/` | Native gfx1151 kernels (LLVM AMDGPU assembly): QSA long-context attention (`qsa_*.s`), chunked prefill (`pf_*.s`, from `gen_pf.py`; its fused QSA attention `pf_qsa_fattn.s` from `gen_pf_qsa_fattn.py`: a K/V f16 hi/lo split pass, then f16 hi/lo WMMA over the block union of 2 rows with exact per-row masks, not bit-identical (error vs float64 RMS 1.0-1.4x the f32 kernel it replaced; the hi/lo split is 2^-22 relative only for |x| >= ~0.125, below that <= 2^-25 absolute); note that gfx1151 WMMA f32 accumulation rounds toward zero, so long WMMA accumulation chains drift: start products from a zero accumulator and add them in VALU), the prefill matrix kernels (`pf_gemm/`, from `gen/pfgen.py`: f16 WMMA over f16-rounded weights and activations with f32 accumulation for the dense trunk and the routed and shared experts; iu8 WMMA for the HC, beta/alpha and MTP GEMMs; bf16 WMMA for router, PLE and indexer) and decode kernels (`dec_*.s`, `build_dec.sh`) that give the same results as the translated Plasm kernels they replace, bit for bit, in fewer dispatches or less time, the decode Q4_0 GEMV for the 4 verify rows (`k_gemv_q4_0_b4_fast`, from `gen_q4gemv.py`; bit-identical to the gfx1201 kernel it replaces), and the MTP draft head's 2-bit screen (`lmh_*.s`, from `gen_lmh.py`, `build_lmh.sh`), and decode GEMVs that replace translated ones with the same kernarg ABI and bit-identical results (`gemv/`, from `gen_*.py`; `build_qwen4.sh` copies them over the translated blobs). Each has CPU float64 references, a CPU emulator check where it applies, and a GPU test with planted failures. |
| `arch/gfx1201/engines/qwen4/` | Engine options, all off in the default build: `-DQSA_CTX` (QSA attention over a context store sized by `-DQ4_MAX_SEQ`, up to the model's 1,048,576), `-DPF_CHUNK` (chunked prefill, `PF_C` = 128, 256, 512 or 1024 rows per chunk; needs `QSA_CTX`), `-DSERVE_STDIN` (persistent engine: load once, then requests on stdin), `-DPRINT_IDS` (parity output), `-DPLE_B4` (the layer-1 PLE key/value projections of the 4-token verify pass as one batched BF16 GEMV each, reading the 40 MiB of weights once instead of once per token; same arithmetic per token; the gfx1151 build sets it), `-DHC_UP_MIX` (gfx1151: the hc mix step after hc_dn of the verify pass, k_scale_silu + hc_up GEMV + k_hc_pre_mix, as one dispatch of the native `k_gemv_q8_b4_k256`; same results bit for bit; the gfx1151 build sets it, so the gfx1151 engine supports `MTP_K=3` (4-token verify) only), `-DLMH_SCREEN` (the MTP draft head through a 2-bit screen of its Q4_0 rows plus exact scores of the candidates; drafts only, so the generated ids are unchanged; `build_qwen4.sh` sets it unless `LMH=0`). The tokenizer is a port of llama.cpp's `qwen4` pre-tokenizer and is used by every build. |
| `arch/gfx1151/tools/` | `build_qwen4.sh` (builds the gfx1151 engine: engine sources with `-DQSA_CTX`, `arch/gfx1151/runtime/`, translated kernels, and native gfx1151 kernels), `build_dflash2.sh` (the DFlash2 demo engine, see Known limits) and `mkblob.py` (packs ELF `.so` kernels into Plasm blobs). |
| `arch/gfx1151/tools/serve/` | `plasm_openai.py`, a Python stdlib OpenAI-style HTTP front for the `SERVE_STDIN` build, and an example systemd unit (`plasm-qwen4.service`). For HTTP-based `plasm-serve` deployments with `tokenizer.json` and Jinja2 templates, see top-level `serving/openai_proxy.py`. |
| `arch/gfx1151/tests/` | `qwen4ctx/` (kernel unit/GPU tests), `p1/` (P1 queue and dispatch smoke test with ROCr reference), `p3/` (greedy-id parity against llama.cpp), and `ctx/` (`gates.sh`: build, link check, gfx1201 byte identity, unit tests, 4-prompt id check, 1K/4K/16K parity with timed prefill and decode; opt-in reliability: `starts.sh`, `soak.py`, `cold_start.py`). |

## Requirements

- Linux with the amdgpu KFD (tested: Linux 7.0 for the current numbers; earlier Linux 7.2.7, KFD ioctl 1.23,
  `amd_iommu=off`, and Linux 6.17.0-1011-oem with the IOMMU on), a Strix Halo with gfx1151.
  GTT must hold the weights (21.7 GiB) plus the context store (about 48.6 KB per context position).
  Host RAM must also hold the two tables decode reads one row of per token: shard 2 (11.5 GiB, per-layer token
  embeddings) and token_embd (0.33 GiB, the tail of shard 1). The gfx1151 build (`-DPLE_RESIDENT`) reads both into
  anonymous memory locked with `mlock` (11.1 GiB), so decode never takes a page fault on them, even with the model
  on NFS or a cold page cache. Memory budget for one engine: about 33 GiB of GTT (weights plus the context store)
  plus the 11.1 GiB locked copy, plus a 1 GiB read window of page cache during the load. The lock needs
  `RLIMIT_MEMLOCK` of at least 11.1 GiB (`ulimit -l`; `LimitMEMLOCK=infinity` in a systemd unit, see
  `tools/serve/plasm-qwen4.service`). With a smaller limit the engine prints `QWEN4-KFD WARNING: PLE_RESIDENT could
  not mlock ...` and pre-faults the file mapping instead (`MADV_POPULATE_READ`, not pinned): it runs, but under
  memory pressure the kernel can evict those pages and decode slows down by page faults. A cgroup limit
  (`MemoryMax`) below the budget makes the lock reclaim or OOM-kill the engine rather than fail cleanly.
  The copy costs load time: start to READY grows by the time to read 11.5 GiB, and because the shard's page cache is
  dropped after the copy, every restart reads it again (tens of seconds from a local disk, minutes from network
  storage).
- NASM 2.15 or later (the code-slot check in `main.asm` uses `[warning push]` / `[warning pop]` and label
  redefinition; tested with 3.01), GNU ld, gcc, python3.
- ROCm's LLVM in `/opt/rocm/llvm/bin` (`llvm-mc`, `llvm-objdump`, `ld.lld`; tested with AMD LLVM 23.0.0git).
  Set `LLVM=<dir>` for another LLVM 20 or later.
- The model as for the gfx1201 engine: `<models>/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf`.
- For the parity tests only: a llama.cpp v1.1.1 build (`LL=<install prefix>`) and its `src/unicode-data.cpp`.

## Build

All steps run on the CPU. Outputs go to `arch/gfx1151/build/` unless `WORK` is set.

```bash
bash arch/gfx1151/translate/build_kernels.sh -o arch/gfx1151/build/isa arch/gfx1151/translate/lists/qwen4_mtp3.txt arch/gfx1151/translate/lists/qwen4_other.txt
bash arch/gfx1151/engines/qwen4ctx/build_qsa.sh
bash arch/gfx1151/engines/qwen4ctx/build_lmh.sh
bash arch/gfx1151/engines/qwen4ctx/build_prefill.sh
bash arch/gfx1151/engines/qwen4ctx/pf_gemm/build_pf.sh
bash arch/gfx1151/engines/qwen4ctx/build_dec.sh
bash arch/gfx1151/engines/qwen4ctx/build_q4gemv.sh
bash arch/gfx1151/engines/qwen4ctx/gemv/build_gemv.sh
# one-shot CLI engine with the defaults, 32K context and chunked prefill (PF=0 MAX_SEQ=16384: per-token prefill, 16K):
bash arch/gfx1151/tools/build_qwen4.sh
# serve engine, full context, chunked prefill (2048-row trunk pieces, routed MoE over 8192-row chunks: PF_MOE_C=8192 default):
SERVE=1 PF=1 PF_C=2048 MAX_SEQ=1048576 bash arch/gfx1151/tools/build_qwen4.sh
```

`DEC=0` builds the engine without the native small decode kernels (no `-DGFX1151_DEC`; the A/B reference; the
native BF16 / Q8 GEMVs with `PLE_B4` / `HC_UP_MIX` stay):
`k_dec_router_dedup` routes the MTP draft step's token (the verify passes route with Plasm's `k_router_dedup_b8`
in every build: see the note at the top of `main.asm`), and the `dec_*.s` kernels from `gen_dec.py` take the place of the
translated `k_hc_norm`, `k_hc_comb_norm`, `k_hc_pre_mix`, `k_scale_silu`, `k_swiglu` and `k_quant_q8_1` (same
kernarg, launch and results; they issue their loads at once and reduce with DPP instead of LDS round trips).

`LMH=0` builds without the MTP draft-head screen and `Q4GEMV_LEGACY=1` with the translated gfx1201
`k_gemv_q4_0_b4_fast` instead of the gfx1151 one (A/B references; the generated ids are the same).

`KPROF=1` builds the runtime with per-kernel GPU timing (`arch/gfx1151/runtime/kfd_kprof.inc`): a GPU timestamp
after every dispatch, one `KPROF` line per kernel on stderr at exit. Turn it into a table with
`python3 -I arch/gfx1151/tools/kprof_report.py <stderr log>`. The default build is unchanged.

`arch/gfx1151/tests/qwen4ctx/link_check.sh` assembles and links every engine configuration it lists, with
placeholder blobs, on any x86-64 Linux without a GPU.
`make verify-gfx1151` runs it with the CPU tests; `make gfx1151` builds the kernels and the serve engine.

Other `build_qwen4.sh` options: `PF_GEMV=1` (Plasm's one-row GEMV kernels instead of the pf_gemm GEMMs, f32
rows, `PF_MOE_C` = `PF_C`; A/B reference), `DUMP_PF_LOGITS=1` (the first generated token's logits to stderr).

## Run

```bash
export PLASM_MODEL_DIR=/path/to/models        # or --model-dir; holds qwen4-35b-a3b/
E=arch/gfx1151/build/engine/qwen4/build/qwen4_kfd
$E "Explain in two short sentences what a GPU is."     # CLI build: [--model-dir D] [prompt | @file] [max_new]
python3 -I arch/gfx1151/tools/serve/plasm_openai.py --engine $E \
    --gguf $PLASM_MODEL_DIR/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
    --udata /path/to/llama.cpp/src/unicode-data.cpp     # serve build (SERVE=1): OpenAI API on 127.0.0.1:18563
```

The serve wire protocol is described at the top of `arch/gfx1151/tools/serve/plasm_openai.py` (for HTTP `plasm-serve` deployments, see top-level `serving/openai_proxy.py`).

## Tests

```bash
bash arch/gfx1151/tests/qwen4ctx/run_halo_tests.sh       # QSA kernels vs float64, planted failures (GPU)
bash arch/gfx1151/tests/qwen4ctx/run_dec_tests.sh        # decode kernels: bit-identical to the translated ones, vs float64 (GPU)
bash arch/gfx1151/tests/qwen4ctx/run_halo.sh all         # prefill kernels, pf_gemm, engine A/B (GPU)
bash arch/gfx1151/tests/qwen4ctx/run_pfattn_tests.sh     # prefill QSA attention: CPU emulator vs float64, then GPU vs k_qsa_attn + k_qsa_combine and float64, plants
bash arch/gfx1151/tests/qwen4ctx/run_pfhc_tests.sh       # prefill HC chain: bit-identical to the chain it replaces, float64, plant (GPU)
bash arch/gfx1151/tests/qwen4ctx/run_route_scan_tests.sh # prefill MoE top-k / grouping and GDN scan: bit-exact, plants (GPU)
bash arch/gfx1151/tests/qwen4ctx/run_q4gemv_tests.sh     # decode Q4_0 GEMV: bit-exact vs gfx1201 arithmetic, float64, plants (GPU)
bash arch/gfx1151/tests/qwen4ctx/run_moedn_tests.sh      # decode MoE down-reduce of the verify batch: bit-exact, plants (GPU)
bash arch/gfx1151/tests/qwen4ctx/run_q8hc_tests.sh       # decode HC low-rank Q8_0 GEMV: bit-exact, plants (GPU)
bash arch/gfx1151/tests/p1/loop.sh                       # queue / dispatch smoke loop (engine starts, fault signature)
bash arch/gfx1151/engines/qwen4ctx/pf_gemm/tests/run_cpu_checks.sh   # pf_gemm CPU emulator vs float64 (CPU)
TEST=1 bash arch/gfx1151/engines/qwen4ctx/gemv/build_gemv.sh && flock /tmp/qwen4-gpu.lock \
  arch/gfx1151/engines/qwen4ctx/gemv/build/gemv_gpu arch/gfx1151/build/isa/bin arch/gfx1151/engines/qwen4ctx/gemv/build --plant
                                                          # decode GEMVs: bit-exact vs Plasm's, float64, planted (GPU)
LL=/path/to/llama.cpp/install bash arch/gfx1151/tests/ctx/gates.sh       # all of the above + tokenizer + 1K/4K/16K parity
LL=/path/to/llama.cpp/install bash arch/gfx1151/tests/ctx/gates.sh ref <base rev>   # build <base rev>, write its REF dir
REF=/path/to/ref BASE=<base rev> bash arch/gfx1151/tests/ctx/gates.sh pr   # a change's gate: build, link check, gfx1201
                                                     # identical to BASE, kernel tests, ids on REF's 4 prompts (no llama.cpp),
                                                     # DFlash-2 ids = MTP=3 ids when MODELS holds the drafter
python3 -I arch/gfx1151/tests/ctx/dflash2_ids.py <engine>   # that check alone: serve, continuous-batching or (--cli) plain build
SOAK=1 REF=/path/to/ref bash arch/gfx1151/tests/ctx/gates.sh pr  # + 100 engine starts, 200-request serve soak, cold start
```

GPU steps hold `/tmp/qwen4-gpu.lock`, so two GPU jobs never overlap. The GPU test binaries exit 0 pass, 1 failure,
2 setup error, 3 queue-start fault (the runners retry it) and 4 GPU timeout (the runners stop);
`tests/qwen4ctx/gpu_run.sh` holds the convention. The ids check (`gates.sh pr`) applies to a change that keeps the
arithmetic; build REF from the change's base revision (`gates.sh ref`).

## Benchmark

`arch/gfx1151/tools/bench/bench_qwen4.py` runs Plasm's serve build and llama.cpp's `llama-server` on the same
prompt ids, greedy, and writes `results.jsonl` and `results.md`. Its header describes the method (warmup, what each
tok/s means for each engine, which rows are dropped):

```bash
SERVE=1 PF=1 MAX_SEQ=32768 B=arch/gfx1151/build/serve bash arch/gfx1151/tools/build_qwen4.sh   # PF_C 2048, PF_MOE_C 8192
python3 -I arch/gfx1151/tools/bench/bench_qwen4.py --engine arch/gfx1151/build/serve/qwen4/build/qwen4_kfd \
    --ll /path/to/llama.cpp/build/bin --models $PLASM_MODEL_DIR --reps 3
```

Ryzen AI MAX+ 395 (Radeon 8060S, 128 GB); llama.cpp v1.1.1 with `-fa on -ngl 99` on the same UD-Q4_K_M GGUF
(`*-mtp`: `--spec-type draft-mtp --spec-draft-n-max 3`); Plasm MTP=3.

Measured 2026-12-21, Linux 7.0, one session with the engines interleaved; mean of 3 runs, greedy, 256 new tokens,
the same prompt ids for every engine. Plasm prefill is timed client side, llama.cpp's from its prompt timer.

| tok/s | 128 ctx | 1K ctx | 4K ctx | 16K ctx | 32K ctx |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Plasm `/dev/kfd` decode (MTP=3) | 127.6 | 125.2 | 120.7 | 124.6 | 115.3 |
| llama.cpp ROCm decode | 40.3 | 40.3 | 39.2 | 36.6 | 34.0 |
| llama.cpp ROCm-mtp decode | 59.2 | 57.1 | 62.7 | 60.4 | 55.5 |
| Plasm `/dev/kfd` prefill | 1196 | 2655 | 2922 | 2829 | 2712 |
| llama.cpp ROCm prefill | 601 | 949 | 1176 | 1053 | 920 |

Plasm decode costs 22.0-24.1 ms per MTP=3 step. Time to first token at 16K / 32K: Plasm 5.8 / 11.8 s, llama.cpp
15.6 / 34.8 s. Peak memory: 30.8 GiB GPU plus 11.1 GiB locked host memory.

## Prefill notes (measured, not adopted)

- f16 activations for the dense f16 GEMMs (gdn_in, qsa_in, out), i.e. f16 rows instead of the Q8_1 rows the A
  fill converts: measured at C = 1024 with `build_dense16`'s `a16` option (us per call, Q8_1 ->
  f16): gdn_in 1552 -> 1506, out 539 -> 712..1243, qsa_in 1406 -> 1891..3258. The Q8_1 -> f16 conversion is a
  small part of these kernels, and f16 rows carry 2 B per value instead of 1.25. Rows of K f16 values have a
  power-of-two stride (4 / 8 KiB), which slows the A loads; 128 B of row padding brings out back to parity but
  qsa_in stays slower. The producers (the HC chain) would also have to write f16. Not adopted; `a16` is used
  only where the A rows are already f16 (the shared expert's H).

## Known limits

- f16 intermediate storage in prefill (QKVZ rows from gdn_in, the routed and shared experts' H, the routed
  experts' weighted outputs Ypair) saturates to +-65504 before the f16 conversion (`pfgen.py` `f16_sat`), so an
  outlier cannot become inf/NaN; in range it changes nothing. Measured margins (max |x| over long prompts vs
  65504): Ypair 945x, routed H 172x, QKVZ 375x, shared-expert H ~616x.

- The queue-start fault is not root-caused (kernel/MES side). On an idle GPU, creating the compute queue can
  raise a GPU VM fault (not present) on the queue's write-pointer or ring page while MES maps the queue; KFD
  then evicts the process's queues, and HIP/ROCr is not affected. On some hosts it hit almost every start. The
  runtime works around it (`arch/gfx1151/runtime/kfd.asm`, note 5): it starts the queue in `kfd_init`, before the
  large allocations, right after a short-lived helper process has opened and closed its own KFD process. With
  that, 16 of 16 engine starts passed on a host that had been failing every start. If a start still faults,
  the runtime prints `KFD VM FAULT va: <address>` and `KFD QUEUE START FAILED stage=<n>` on stderr, `kfd_init`
  returns an error, and the engine exits with status 3 within about 0.1 s, before the weight upload. Restart it
  (the example unit does, up to 5 times in 10 minutes). No GPU reset or reboot is needed.
- The token the prefill produces matches llama.cpp v1.1.1's on every evidence prompt. Greedy decoding then leaves
  llama.cpp at a near-tie, taking its second choice: the first differing generated token is index 1 on the 4K and
  16K benchmark prompts (where llama.cpp's own index 1 is a near-tie) and index 3 / 8 on 4K / 16K multilingual
  prompts. This is consistent with the load-time repack the engine already does
  on gfx1201 (Q8_0 trunk projections to Q4_0, F32 routers to BF16), which llama.cpp does not do.
- Parity was measured up to 16K positions. The 1,048,576-position build loads and runs; it is not measured.
- A prompt of zero tokens is an error. The MTP layer does work at prefill that is not used.
- The DFlash2 engine (`arch/gfx1201/engines/qwen4-dflash2`) builds for gfx1151 with
  `arch/gfx1151/tools/build_dflash2.sh`, as a CLI demo only: dense attention, 2048 positions, per-token prefill,
  no serve mode, shard 2 not resident. All 88 kernels it uses translate (`translate/lists/dflash2_e2e.txt`).
  Only two kernels in its directory need a hand rewrite, and the engine uses neither:
  `k_df_wmma_fp4_b8` (FP8 WMMA and FP8 converts, which gfx11 does not have) and `k_gemv_q4_0_b16_wmma`
  (iu8 WMMA in the gfx12 register layout; `isa-map.tsv` rows `wmma_iu8`, `wmma_fp8`, `cvt_fp8`).
  On the 2026-12-18 runs it decodes coherently but is not faster than the base engine. A B=8 verify takes 32 to
  33 ms against 26 to 28 ms for a whole MTP=3 step. The drafter runs in series with the verify: 7 ms per step
  on the CPU (it does not fit in the 64 MiB L3), 4 to 6 ms on the GPU. The drafter weights
  (RadixArk/Qwen4-35B-A3B-Dflash2, packed by `pack_dflash2.py`) are not in the repository. The EXL3 engine is
  not ported: it uses iu8 WMMA in the gfx12 layout.

## Muse Glimmer 1.5 30B

`arch/gfx1151/tools/build_muse_glimmer.sh` builds the gfx1201 Muse Glimmer engine (`arch/gfx1201/engines/muse_glimmer`,
`-DGFX1151`) into `arch/gfx1151/build/engine_mg/muse_glimmer/build`: 17 translated kernels
(`translate/lists/muse_glimmer.txt`), the native WMMA kernels in `engines/muse_glimmer/*.s` and two generated kernels
(`engines/muse_glimmer/build_native.sh`, also run by `make gfx1151-kernels`):

| Kernel | Generator | Used for |
|---|---|---|
| `k_q4k_dot` | `gen_q4k_dot.py` | Q4_K x Q8_1 GEMM for B <= `MG_DOT_MAX_B` rows (default 4, at most 32) and the B = 1 greedy LM head: one lane per row, `v_dot4_i32_iu8` on scalar-loaded x, the float32 order of `k_q4k_wmma_b16` / `pf`, so tokens do not change. |
| `k_gqa_dsk_s1` | `gen_gqa_dsk.py` | Split-KV decode attention for decode rows and DFlash-2 verify rows below `MG_VERIFY_COOP_MIN_POS`: fixed `1 << MG_DSK_LOG2_CHUNK`-position chunks of the absolute position grid, merged by `k_gqa_splitkv_s2`, so a row's result does not depend on the batch. |

GEMM residency: the decode and verify GEMMs request more LDS than they use (`MG_DOT_LDS`, `MG_B16_CAP_LDS*`,
`MG_PF_CAP_LDS` in `main.asm`) to cap the workgroups resident per CU. The 8060S streams a GEMM's weights at about
half bandwidth when every row of the 39936-row GU GEMM is in flight at once (`run_mg_q4k.sh` with `TIME=N` and
`--dot-lds`, or the KPROF build, shows it).

Build options: `MAX_SEQ`, `MAX_SLOTS`, `DF_B` (DFlash-2 verify block, default 24) and `KPROF=1` (per-kernel GPU
time to stderr; report with `python3 -I arch/gfx1151/tools/kprof_report.py <stderr>
arch/gfx1201/engines/muse_glimmer/main.asm`).

Tests (GPU, `arch/gfx1151/tests/muse_glimmer/`, built by `make verify-gfx1151`): `run_mg_q4k.sh` (b16, pf and
`k_q4k_dot` bit-identical to a CPU float32 emulation, float64, every output written, planted faults; `TIME=N` adds
bandwidth per Muse shape) and `run_mg_attn.sh` (`k_gqa_gate_q8` and `k_gqa_dsk_s1` + `k_gqa_splitkv_s2` against
float64 and per-chunk partials; SWA ring wrap, several slots, B = 1 / 4 / 24; planted faults). Engine:
`python3 -I arch/gfx1201/engines/muse_glimmer/test_parallel_cb.py --engine <build>/muse_glimmer_kfd_cb --model-dir
<models> --prompt-u32 <prompt>` (continuous-batching invariance, N = 1..16).
