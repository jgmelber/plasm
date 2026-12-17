# gfx1151 (AMD Strix Halo, RDNA 3.5) port of the Qwen4 `/dev/kfd` engine

This directory runs Plasm's Qwen4-35B-A3B engine (`arch/gfx1201/engines/qwen4`) on the
Radeon 8060S iGPU of Strix Halo (gfx1151). The gfx1201 build is unchanged: `make` in `arch/gfx1201/engines/qwen4`
builds the same engine as before. Everything below is opt-in.

## Parts

| Path | What it does |
|---|---|
| `arch/gfx1151/runtime/` | Host runtime: raw KFD ioctls and a PM4 compute queue for gfx1151, with the same symbols as `arch/gfx1201/runtime/kfd.asm`. It finds the gfx11.5 KFD node from the topology, maps the doorbell slice as ROCr does, enables the runtime (`AMDKFD_IOC_RUNTIME_ENABLE`) before the queue exists, and creates the queue only on the first GPU use, after the process's large allocations, then checks it with one fence. A queue that fails to start ends the process with exit status 3. |
| `arch/gfx1151/translate/` | Source-to-source translator from Plasm's gfx1201 kernels to gfx1151. NASM assembles each unchanged kernel to gfx12 words; `llvm-objdump` lifts them (the lift must re-assemble byte for byte); `plasm_isa.py` rewrites the text; `llvm-mc --mcpu=gfx1151` assembles it; the descriptor is rebuilt for gfx11. Every rule and its LLVM citation is in `isa-map.tsv`. |
| `arch/gfx1151/engines/qwen4ctx/` | Native gfx1151 kernels (LLVM AMDGPU assembly): QSA long-context attention (`qsa_*.s`), chunked prefill (`pf_*.s`, from `gen_pf.py`) and the prefill matrix kernels with iu8 WMMA (`pf_gemm/`, from `gen/pfgen.py`). Each has CPU float64 references, a CPU emulator check where it applies, and a GPU test with planted failures. |
| `arch/gfx1201/engines/qwen4/` | Engine options, all off in the default build: `-DQSA_CTX` (QSA attention over a context store sized by `-DQ4_MAX_SEQ`, up to the model's 1,048,576), `-DPF_CHUNK` (chunked prefill, `PF_C` = 128, 256 or 512 rows per chunk; needs `QSA_CTX`), `-DSERVE_STDIN` (persistent engine: load once, then requests on stdin), `-DPRINT_IDS` (parity output). The tokenizer is a port of llama.cpp's `qwen4` pre-tokenizer and is used by every build. |
| `arch/gfx1151/tools/` | `build_qwen4.sh` (builds the gfx1151 engine: engine sources with `-DQSA_CTX`, `arch/gfx1151/runtime/`, translated kernels, and native gfx1151 kernels) and `mkblob.py` (packs ELF `.so` kernels into Plasm blobs). |
| `arch/gfx1151/tools/serve/` | `plasm_openai.py`, a Python stdlib OpenAI-style HTTP front for the `SERVE_STDIN` build, and an example systemd unit (`plasm-qwen4.service`). For HTTP-based `plasm-serve` deployments with `tokenizer.json` and Jinja2 templates, see top-level `serving/openai_proxy.py`. |
| `arch/gfx1151/tests/` | `qwen4ctx/` (kernel unit/GPU tests), `p1/` (P1 queue and dispatch smoke test with ROCr reference), `p3/` (greedy-id parity against llama.cpp), and `ctx/` (`gates.sh`: build, unit tests, 1K/4K/16K parity with timed prefill and decode). |

## Requirements

- Linux with the amdgpu KFD (tested: Linux 7.2.7, KFD ioctl 1.23, `amd_iommu=off`), a Strix Halo with gfx1151.
  GTT must hold the weights (21.7 GiB) plus the context store (about 48.6 KB per context position).
  Host RAM must also hold shard 2 (11.5 GiB, per-layer token embeddings): the gfx1151 build (`-DPLE_RESIDENT`)
  faults it in at load and `mlock`s it (falls back to `MADV_POPULATE_READ` if `RLIMIT_MEMLOCK` is smaller), so
  decode, which reads one row per token, never takes a page fault on it, even with the model on NFS.
- NASM 2.16, GNU ld, gcc, python3.
- ROCm's LLVM in `/opt/rocm/llvm/bin` (`llvm-mc`, `llvm-objdump`, `ld.lld`; tested with AMD LLVM 23.0.0git).
  Set `LLVM=<dir>` for another LLVM 20 or later.
- The model as for the gfx1201 engine: `<models>/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf`.
- For the parity tests only: a llama.cpp v1.1.1 build (`LL=<install prefix>`) and its `src/unicode-data.cpp`.

## Build

All steps run on the CPU. Outputs go to `arch/gfx1151/build/` unless `WORK` is set.

```bash
bash arch/gfx1151/translate/build_kernels.sh -o arch/gfx1151/build/isa arch/gfx1151/translate/lists/qwen4_mtp3.txt arch/gfx1151/translate/lists/qwen4_other.txt
bash arch/gfx1151/engines/qwen4ctx/build_qsa.sh
bash arch/gfx1151/engines/qwen4ctx/build_prefill.sh
bash arch/gfx1151/engines/qwen4ctx/pf_gemm/build_pf.sh
# one-shot CLI engine, 16K context, per-token prefill:
bash arch/gfx1151/tools/build_qwen4.sh
# serve engine, full context, chunked prefill:
SERVE=1 PF=1 PF_C=512 MAX_SEQ=1048576 bash arch/gfx1151/tools/build_qwen4.sh
```

`KPROF=1` builds the runtime with per-kernel GPU timing (`arch/gfx1151/runtime/kfd_kprof.inc`): a GPU timestamp
after every dispatch, one `KPROF` line per kernel on stderr at exit. Turn it into a table with
`python3 -I arch/gfx1151/tools/kprof_report.py <stderr log>`. The default build is unchanged.

`arch/gfx1151/tests/qwen4ctx/link_check.sh` assembles and links six engine configurations with placeholder
blobs on any x86-64 Linux, without a GPU.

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
bash arch/gfx1151/tests/qwen4ctx/run_halo.sh all         # prefill kernels, pf_gemm, engine A/B (GPU)
bash arch/gfx1151/engines/qwen4ctx/pf_gemm/tests/run_cpu_checks.sh   # pf_gemm CPU emulator vs float64 (CPU)
LL=/path/to/llama.cpp/install bash arch/gfx1151/tests/ctx/gates.sh       # all of the above + tokenizer + 1K/4K/16K parity
```

GPU steps hold `/tmp/qwen4-gpu.lock`, so two GPU jobs never overlap.

## Known limits

- The queue-start fault is not root-caused. About 1 engine start in 24 still fails with a CPF permission fault
  on the queue's write-pointer page; the start check catches it and the process exits with status 3 instead of
  hanging. Restart it (the example unit does). It may be related to `amd_iommu=off`.
- Greedy ids match llama.cpp v1.1.1 for the first 4 to 26 tokens (1K to 16K prompts), then Plasm takes
  llama.cpp's second choice at a near-tie. This is consistent with the load-time repack the engine already does
  on gfx1201 (Q8_0 trunk projections to Q4_0, F32 routers to BF16), which llama.cpp does not do.
- Parity was measured up to 16K positions. The 1,048,576-position build loads and runs; it is not measured.
- A prompt of zero tokens is an error. The MTP layer does work at prefill that is not used.
- Only the base `qwen4` engine is ported. The DFlash2 and EXL3 kernels use WMMA in the gfx12 register layout
  (a hand rewrite for gfx11), and DFlash2 also uses FP8 WMMA and FP8 converts, which gfx11 does not have
  (`isa-map.tsv` rows `wmma_iu8`, `wmma_fp8`, `cvt_fp8`).
