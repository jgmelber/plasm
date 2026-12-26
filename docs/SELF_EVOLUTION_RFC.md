# RFC-001: `PLL` — Plasm's Phase-Locked Loop Continual Compiler (Self-Evolving CPU + GPU Assembly)

- **Status:** Draft / Proposed
- **Target Silicon:** AMD Zen 5 (`x86-64` AVX-512 / VNNI) + AMD RDNA4 (`gfx1201`, Navi 48 — Radeon AI PRO R9700 / RX 9070 XT)
- **Runtimes:** Zero-`libc` Linux (`/dev/kfd` + `mmap`) and Zero-Linux Bare-Metal UEFI (`BOOTX64_PLASM.EFI`)

---

## 1. Motivation

Plasm runs `Qwen4-35B-A3B` directly on AMD silicon—both over Linux `/dev/kfd` AQL queues and bare-metal UEFI—using native `gfx1201` GPU kernels and L3-resident Zen 5 AVX-512 CPU drafters.

However, hand-tuning kernels across changing model architectures, quantization formats (e.g., `Q4_K`, `Q8_0`, `IQ4_XS`, `EXL3` trellis), batch sizes, and coupled CPU+GPU speculative decoding pipelines (`DFlash2`) is bottlenecked by human iteration speed.

This RFC defines a **clean-room, zero-external-toolchain self-evolution architecture** that allows Plasm to **profile, rewrite, verify, benchmark, and atomically hot-swap its own native CPU and GPU assembly kernels at runtime**—without sacrificing numerical correctness or system stability.

### Core Design Principles
1. **Native silicon, not interpreted bytecode:** Candidates compile directly to native `x86-64` (AVX-512/VNNI) and `gfx1201` (RDNA4 ISA) machine code.
2. **Atomic staging & zero-corruption rollback:** Candidates are assembled, verified, and benchmarked strictly in isolated staging buffers. A live `active_ptr` is never mutated until all gates pass.
3. **Immutable golden reference:** Every evolvable kernel slot retains its original verified baseline (`golden_ptr`) for continuous numerical parity checking and instant rollback.
4. **Hardware-enforced containment:** CPU faults are caught via guard pages + IDT/`sigsetjmp`; GPU hangs are caught via scratch-only VRAM pointers + fence timeouts + queue reset.
5. **Closed-loop diagnostics:** Assembler syntax errors, static verifier rejections, fault dumps, ULP drift, and cycle/occupancy telemetry are fed directly back into the model's context window for iterative refinement.

---

## 2. Architecture Overview

```mermaid
flowchart TD
    subgraph Loop["Parallel Multi-Agent Synthesis + Shared Message Board"]
        PROF["1. Live Trace Ring & Regime Detector\n(Capture real MoE skew, ctx len, KV fill;\nrank hot KSlots & fusion windows)"]
        BOARD["Shared Message Board (board.jsonl)\n(Tried hypotheses, dead-ends, wins)"]
        LLM["2a. Local Workers (Qwen4-35B-A3B)\n(High-frequency micro-mutations:\ntiling, VOPD, unroll, prefetch)"]
        EXT["2b. Periodic / Plateau External API\n(Optional frontier LLM over HTTPS/vsock\nfor structural fusion & deep ISA rewrites)"]
        COST["Tiered Macro Cost Model\n(--draft cpu|gpu, DFlash2 B, Split-KV,\nMoE tile, Zen 5 CCD / TP-EP)"]
        PROF --> BOARD
        BOARD <--> LLM
        BOARD <--> EXT
        PROF --> COST
    end

    subgraph Emitters["In-Memory Native Emitters (Zero External Toolchain)"]
        U_CPU["uasm_x86\nZen 5 scalar + AVX2 + AVX-512/VNNI\n-> Staging W^X Page"]
        U_GPU["uasm_gfx12\nRDNA4 SALU/VOP/VOPD/DP4A/WMMA\n-> Staging VRAM VA + RSRC1/2"]
    end

    LLM -->|"x86-64 asm"| U_CPU
    LLM -->|"gfx1201 asm"| U_GPU

    subgraph Gate["Serialized Persistent Eval Queue: 4-Stage Verification & Two-Tier Bench"]
        G1["Gate 1: Static Verifier\n(Legal ops, VGPR/SGPR/LDS bounds,\ns_wait_* hazards, no privileged ops)"]
        G2["Gate 2: Fault-Contained Dry Run\n(CPU: guard pages + IDT/sigsetjmp\nGPU: scratch VRAM + fence timeout)"]
        G3["Gate 3: Real-Trace Numerical Parity\n(Replay captured MoE/KV traces vs\ngolden_ptr / composite window)"]
        G4["Gate 4: Two-Tier Persistent Bench\n(4a: Fast 1-2 layer screen <5ms\n4b: Full 40-layer replay, >=2% gain)"]
        G1 --> G2 --> G3 --> G4
    end

    U_CPU --> G1
    U_GPU --> G1

    G1 -. "Line/encoding error" .-> BOARD
    G2 -. "Fault RIP / GPU timeout" .-> BOARD
    G3 -. "ULP / NaN mismatch" .-> BOARD
    G4 -. "No speedup" .-> BOARD

    subgraph Registry["Regime-Specialized Kernel Registry (RegimeKey -> KSlot[] + OpStep[])"]
        SLOT["O(1) Atomic Swap (<1 ms, no restart)\n(CPU: indirect call table\nGPU: rebake PM4 COMPUTE_PGM_LO/HI)"]
        PERSIST["Persist Winning .asm + Evolution Corpus\n(Disk on Linux / NVMe-FAT32 on UEFI)"]
    end

    COST --> SLOT
    G4 -->|"PASS"| SLOT
    SLOT --> PERSIST
    SLOT -->|"Updated tok/s & trace telemetry"| PROF
```

---

## 3. Double-Buffered Kernel Registry (`KSlot`)

> **Implementation status (GPU, `gfx1201`).** The GPU side of this section and the static gate of section 5 are implemented in pure assembly for Linux `/dev/kfd` and bare-metal UEFI: see [HOTSWAP.md](HOTSWAP.md). Where the sketch below proved unsafe, the implementation supersedes it: the registry has 256 slots instead of 64; code, `RSRC1`, `RSRC2`, `RSRC3`, LDS and launch shape form one immutable kernel bundle that is published through a single pointer to an epoch table, instead of three fields updated in turn; and no queued or pre-baked PM4 packet is patched in place.

Every performance-critical CPU and GPU kernel in Plasm is invoked through a fixed-size registry (`KSlot[64]`, 64-byte cacheline-aligned entries):

```c
struct KSlot {
    uint64_t active_ptr;     // Live code address (CPU RX page or GPU VRAM VA)
    uint64_t golden_ptr;     // Immutable baseline kernel (parity oracle + fallback)
    uint64_t staging_ptr;    // Scratch executable buffer for candidate code
    uint32_t active_rsrc1;   // GPU COMPUTE_PGM_RSRC1 (VGPRs, SGPRs, priority)
    uint32_t active_rsrc2;   // GPU COMPUTE_PGM_RSRC2 (LDS size, user SGPRs)
    uint64_t best_cycles;    // Best verified median cycles (CPU) or ticks (GPU)
    uint32_t target_kind;    // 0 = CPU_X86_64, 1 = GPU_GFX1201
    uint32_t generation;     // Monotonic commit counter
    uint32_t abi_sig_id;     // Buffer geometry, alignment, and dtype contract
    uint32_t flags;          // Pin/freeze bits, parity tolerance class
};
```

### Atomic Hot-Swap Mechanics
- **CPU (`Zen 5`):** Call sites dispatch via `call [rel kslot_table + slot*64 + KSLOT_ACTIVE_PTR]`. Promoting a candidate flips the staging page from `RW` to `RX` (W^X), executes an instruction serialization barrier, and performs a single aligned 64-bit store to `active_ptr` at a token boundary.
- **GPU (`RDNA4 / gfx1201`):**
  - **Linux `/dev/kfd`:** Staging code is written into an executable VRAM BO; `active_ptr`, `active_rsrc1`, and `active_rsrc2` are updated atomically before the next AQL/PM4 dispatch, followed by `L1/SQ` instruction cache invalidation.
  - **Bare-Metal UEFI:** Staging code is written via BAR0 WC aperture into a pre-allocated VRAM code arena; the pre-baked PM4 stream patches `COMPUTE_PGM_LO/HI` and `COMPUTE_PGM_RSRC1/2` in place between decode steps, preceded by a `SURFACE_SYNC` / `ACQUIRE_MEM` ICACHE flush.

---

## 4. In-Memory Native Assemblers

To enable true self-evolution on both Linux and zero-OS UEFI without shelling out to `nasm`, `gcc`, or `llvm-mc`, Plasm embeds two compact, single-pass in-memory assemblers (~1.5–2.5K LOC each) covering the exact instruction subsets used by LLM kernels.

### 4.1 `uasm_x86` (Zen 5 CPU Emitter)
- **Scope:** General-purpose 64-bit ALU/control flow, `AVX2` (`ymm`), `AVX-512F/BW/DQ/VL/VNNI` (`zmm`, `vpdpbusd`, `vfmadd231ps`, `vcvtph2ps`, `vpermb`, masked loads/stores), `prefetcht0`, and local label resolution.
- **Target workloads:** `DFlash2` L3-resident CPU drafter (`dflash2_cpu`), dynamic activation quantizers, MoE routing/dedup helpers, and prefill packing.
- **Diagnostics:** Returns exact `"Line N: <reason>"` strings (invalid register width, out-of-range displacement, unsupported opcode) directly into the agent tool response.

### 4.2 `uasm_gfx12` (RDNA4 `gfx1201` GPU Emitter)
- **Scope:** Derived directly from Plasm's verified `toolchain/isa/rdna4_gfx12.inc` tables—covering `SOP1/2/C/K/P`, `SMEM`, `VOP1/2/3/3P/VOPD` (dual-issue), `VINTERP`, `DS` (LDS), `GLOBAL` / `FLAT` loads & stores, `v_dot4_i32_i8` (DP4A), `v_wmma_*`, and `s_wait_loadcnt` / `s_wait_dscnt` / `s_wait_alu` / `s_barrier_*`.
- **Metadata emission:** Automatically computes `COMPUTE_PGM_RSRC1` (`VGPR` granularity) and `COMPUTE_PGM_RSRC2` (`LDS` blocks, `USER_SGPR` count) from the registers and directives actually used in the candidate source.
- **Bootstrap verification:** During development (Phase A), every emitted instruction stream is cross-checked against `llvm-objdump -mcpu=gfx1201` (`0` invalid instructions, bit-exact encoding parity).

---

## 5. Four-Stage Verification & Containment Gate

No candidate kernel can ever corrupt live weights, KV-cache, or the host runtime. Every candidate submitted to `emit_and_bench` must pass four sequential gates:

| Stage | CPU (`Zen 5`) | GPU (`RDNA4 / gfx1201`) | Failure Action |
|---|---|---|---|
| **1. Static Verifier** | Whitelist-only opcodes; forbid `syscall`, `int`, `hlt`, `cli/sti`, `cr*`/`msr`, and indirect branches targeting outside the staging page. Verify callee-saved register balance and `ret` termination. | Whitelist-only `gfx1201` opcodes; enforce `VGPR <= 256`, `SGPR <= 106`, `LDS <= 64 KiB`, valid `s_endpgm`, and conservative `s_wait_*` hazard checks before dependent reads. | Reject immediately; return verifier diagnostic to LLM. |
| **2. Fault-Contained Dry Run** | Execute on a **guard-paged scratch arena** (`PROT_NONE` pages flanking all input/output buffers). Catch `#PF`/`#UD`/`#GP`/`#DE` via IDT trap (UEFI) or `sigaction` + `sigsetjmp` + watchdog alarm (Linux). | Dispatch via PM4/KFD using **scratch-only VRAM buffers** (zero pointers to live weights or KV-cache) with a bounded fence timeout (e.g., `50 ms`). On timeout, reset the compute ring/queue cleanly. | Abort candidate; return faulting RIP/opcode or timeout state to LLM. |
| **3. Numerical Parity** | Execute candidate and `golden_ptr` on deterministic + randomized edge-case tensors (zeros, subnormals, large magnitudes, unaligned tail lengths). Require `max_abs_err <= eps` and `cosine >= 0.99999` (bit-exact for integer/quant ops). | Same comparison on GPU scratch output buffers; reject on any `NaN`, `Inf`, or ULP drift exceeding the slot's tolerance class. | Reject candidate; return worst index, expected vs. actual values, and cosine similarity. |
| **4. Cycle / Timestamp Bench** | Pin thread, warm caches, measure median `RDTSC`/`APERF` over `N` iterations. Require `candidate_cycles < best_cycles * 0.98` (2% noise margin). | Measure GPU-side `s_memrealtime` / PM4 `WRITE_DATA` hardware timestamps over `N` dispatches (eliminating host jitter). Require strictly faster median duration (`>= 2%` gain). | Keep `active_ptr` unchanged if slower; promote and update `best_cycles` if faster. |

---

## 6. Evolutionary Kernel Fusion (Multi-Slot Subgraph Rewrites)

Single-kernel tuning often hits a memory-bandwidth wall when adjacent ops bounce intermediate activations through VRAM/L2 and pay repeated PM4/AQL dispatch + barrier overhead. Plasm extends `KSlot` evolution to **multi-slot kernel fusion**:

### 6.1 Linearized Execution Plan (`OpStep[]`)
Instead of hardcoding a fixed sequence of dispatches, a layer's forward pass is represented as a compact table of `OpStep` descriptors:

```c
struct OpStep {
    uint16_t slot_id;        // Index into KSlot[64]
    uint16_t span_len;       // 1 = unfused; >1 = replaces [i .. i+span_len-1]
    uint32_t in_buf_mask;    // Live-in buffer bitmask
    uint32_t out_buf_mask;   // Live-out buffer bitmask
    uint32_t scratch_mask;   // Intermediate buffers dead after this step
};
```

### 6.2 Fusion Window Verification & Promotion
The profiler automatically flags adjacent windows `[i .. j]` with high intermediate traffic or dispatch overhead (e.g., `RMSNorm + Q8_1 quant + GEMV`, `SwiGLU + MoE Down`, `GQA gate + RoPE + KV write`, `PLE gate + conv + add`, or `EXL3` trellis dequant + FMA).

1. **Composite Golden Oracle:** To verify a fused candidate for `[i .. j]`, Gate 3 executes the original **unfused golden sequence** `golden(i) -> ... -> golden(j)` on the scratch arena and snapshots only the **live-out buffers** (`out_buf_mask`, ignoring dead intermediates in `scratch_mask`).
2. **End-to-End Window Timing:** Gate 4 benchmarks the single fused dispatch against the **total wall time of the unfused sequence including inter-kernel barriers and PM4 launch latency** (via a single start/end `s_memrealtime` or `RDTSC` bracket).
3. **Atomic Plan Swap:** On `commit_fusion(start_step, end_step)`, Plasm atomically replaces `OpStep[i..j]` with one fused `OpStep` (rebaking the PM4 stream / CPU call loop) while preserving the original unfused steps in a rollback stack.
4. **Cross-Device Boundary Shifting:** On `DFlash2` (`--draft cpu`), the same window mechanism can test moving small boundary ops (e.g., router top-K, argmax, or small reductions) between Zen 5 and RDNA4 to minimize total step latency.

---

## 7. Continual Compilation Extensions (Inspired by Together Compiler / TKCC)

Together AI's **Together Compiler (`TKCC`)** demonstrated that continual, agent-driven online compilation can outperform hand-tuned baselines and megakernels by up to `1.7x–2.6x` when experimentation throughput and measurement fidelity are co-designed. Plasm incorporates five key continual-compilation mechanisms adapted for bare-metal AMD silicon:

### 7.1 Live Traffic-Distribution Replay (Real Traces, Not Random Tensors)
Standalone random-input microbenchmarks mislead optimizers on data-dependent primitives (MoE routing skew, PLE N-grams, attention sparsity, and speculative draft acceptance). Plasm maintains a low-overhead **Live Trace Ring** that snapshots real router indices, active expert histograms, prompt lengths, KV-cache fill levels, and `DFlash2` acceptance lengths from live traffic, replaying those exact distributions inside Gates 3 and 4.

### 7.2 Two-Tier Persistent Evaluation (Fast Screen → Full-Model Fidelity)
To balance experimentation throughput against full-system L2/L3 cache and VRAM contention fidelity, Gate 4 is split into two persistent tiers with zero process restarts:
- **Gate 4a (Fast 1–2 Layer Screen, `< 5 ms`):** Executes the candidate on captured single-layer activations to rapidly prune ~95% of non-improving mutations with low variance.
- **Gate 4b (Full 40-Layer Replay):** Only winners from Gate 4a are benchmarked across the full model forward pass under real KV-cache pressure and captured traffic traces before promotion to `active_ptr`.

### 7.3 Continual Regime Specialization (`RegimeKey -> KSlot[] + OpStep[]`)
Because traffic shapes drift continuously (e.g., short interactive chat → long-context agentic prompts, bursty batches, shifting MoE skew), Plasm indexes compiled kernel tables and fusion plans by a **Regime Key**:

```c
struct RegimeKey {
    uint8_t batch_bucket;     // 1, 2-4, 5-8, 9-16, ...
    uint8_t ctx_bucket;       // <4K, 4K-16K, 16K-64K, 64K+
    uint8_t draft_mode;       // NONE, MTP, DFLASH2_GPU, DFLASH2_CPU
    uint8_t moe_skew_bucket;  // Uniform vs. skewed active-expert distribution
};
```

Plasm switches active kernel/fusion profiles in `O(1)` as traffic shifts and directs evolution budget toward whichever regime currently accounts for the most wall-clock time.

### 7.4 Parallel Multi-Agent Synthesis + Shared Message Board
To prevent the R9700 + Zen 5 eval hardware from sitting idle while a single agent reasons, Plasm decouples **Candidate Generation** from **Evaluation**:
- Multiple concurrent synthesis workers (local `Qwen4-35B-A3B` + optional Tier-2 external frontier API) coordinate through an append-only **Shared Message Board (`board.jsonl`)** recording hypotheses, failed verifier/fault diagnostics, dead-ends, and verified wins.
- All candidates feed into a **serialized Persistent Eval Queue** so only one candidate runs on the R9700/Zen 5 hardware at a time, guaranteeing zero cross-experiment timing interference.

### 7.5 Tiered Macro Cost Model
Alongside ISA-level kernel evolution, Plasm uses a tiered cost model (**hardware roofline specs → microbenchmarks → measured forward passes**) to prune and continuously adapt macro execution parameters as traffic drifts:
- `--draft cpu` (Zen 5 L3 AVX-512) vs. `--draft gpu` (RDNA4)
- `DFlash2` speculation block size `B` and MTP depth
- Split-KV partition count and MoE tile variant (`b128` vs. `r4`)
- Zen 5 thread count / CCD pinning (and multi-GPU TP/EP layouts when scaling beyond 1x R9700)

### 7.6 Comparison: Plasm vs. Together Compiler (`TKCC`)

| Dimension | Together Compiler (`TKCC`) | Plasm (`pl.asm`) Online Compiler |
|---|---|---|
| **Target Stack** | Python/CUDA datacenter engines (vLLM / SGLang / TRT-LLM) on NVIDIA H100/B200 | Zero-ROCm, zero-`libc` bare-metal UEFI & Linux `/dev/kfd` on AMD Zen 5 + RDNA4 (`gfx1201`) |
| **Hot-Reload Latency** | **~9.0 s** (down from 467 s cold restart; dominated by 7.3 s CUDA-graph re-capture) | **< 1 ms** (in-memory `uasm_*` emit + atomic `KSlot` pointer / PM4 `COMPUTE_PGM` rebake) |
| **Codegen Target** | High-level Triton / CUDA C++ / engine forward-pass graphs | Direct native **`x86-64` AVX-512/VNNI** + **`gfx1201` RDNA4 ISA** (`VOPD`, `DP4A`, `WMMA`) |
| **Kernel Fusion** | Forward-pass graph & megakernel rewrites | Linearized `OpStep[]` fusion windows with composite golden oracle & PM4 rebaking |
| **Fidelity vs. Speed** | Two-tier persistent engines (fast few-layer + full-layer) on real traffic | Same two-tier persistent eval (`Gate 4a <5 ms` → `Gate 4b` full 40-layer) + Live Trace Ring |
| **Traffic Drift** | Continual recompilation + tiered cost model (TP/EP/DCP) | `RegimeKey` `O(1)` profile switching + tiered macro cost model (`--draft cpu|gpu`, `B`, tiles, CCD/TP-EP) |
| **Agent Orchestration** | Multi-agent cloud synthesis + shared message board | Hybrid **local self-hosted (`Qwen4-35B-A3B`)** + optional **periodic/plateau external frontier API** over `board.jsonl` |
| **Zero-OS Capability** | Requires Linux + CUDA runtime + host cluster | Runs on Linux `/dev/kfd` **and** zero-OS Bare-Metal UEFI (`BOOTX64_PLASM.EFI`) |

---

## 8. Hybrid Local + Periodic External Frontier LLM Escalation

Plasm supports two complementary synthesis tiers sharing the **exact same local Verification & Containment Gate**:

| Tier | Trigger | Strengths | Trust Model |
|---|---|---|---|
| **Tier 1: Local Model (`Qwen4-35B-A3B`)** | Continuous / background | Zero cost, 214–367 tok/s, 100% offline & bare-metal capable; ideal for high-frequency micro-mutations (tiling, unrolling, register pressure, prefetching, `VOPD` packing). | Untrusted — must pass Gates 1–4. |
| **Tier 2: External Frontier LLM API** *(optional)* | Periodic schedule (e.g., nightly/every `M` steps) or **local plateau** (`N` rounds with `< 1%` gain) | Deep architectural rewrites: multi-kernel fusion, novel `gfx1201` `WMMA`/`VOPD` schedules, `EXL3` trellis bit-unpacking, and cross-device CPU+GPU restructuring. | **100% Untrusted** — passes through identical Gates 1–4 before execution or commit. |

### Transport & Self-Distillation
- **Transport:** On Linux, Plasm sends a compact, privacy-scoped **Evolution Packet** (only the target kernel `.asm`, ABI contract, roofline telemetry, and recent failed diagnostics—never user prompts or weights) to any OpenAI/Anthropic/Gemini-compatible HTTPS endpoint. On bare-metal UEFI, the same packet travels over `virtio-vsock` / host bridge (or LAN NIC) to a thin host relay.
- **Self-Distillation Corpus:** Every verified speedup discovered by an external frontier model is logged to `kernels/evolved/corpus.jsonl` as `(hardware_profile, before_asm, telemetry, after_asm, speedup_pct)`. Plasm feeds top corpus entries back as **few-shot exemplars** (or offline LoRA/GRPO data) to continuously raise the local model's own assembly-writing ceiling.

---

## 9. Autonomous Co-Evolution Loop & Tool Interface

Plasm exposes five minimal tools to its own running `Qwen4-35B-A3B` model (or the Tier-2 external API controller):

1. `inspect_kernel(slot_id)` / `inspect_window(start_step, end_step)`
   Returns the current assembly source(s), ABI contract, live-in/live-out buffers, `best_cycles`, achieved bandwidth (`GB/s`) or `TFLOP/s` vs. hardware roofline, and microarchitectural stats (`VGPR`/`SGPR`/`LDS` occupancy on RDNA4; L1/L2 miss / IPC counters on Zen 5).
2. `emit_and_bench(slot_id, target, asm_src)`
   Runs `uasm_x86` or `uasm_gfx12` into `staging_ptr` and executes Gates 1–4. Returns structured JSON with pass/fail status, exact diagnostics if failed, and speedup (`%` and `cycles`/`µs`) if passed.
3. `fuse_and_bench(start_step, end_step, target, asm_src)`
   Assembles a single fused candidate replacing `OpStep[start_step..end_step]`, verifies live-out parity against the composite golden sequence, and benchmarks against the full unfused window (including inter-dispatch barrier/launch overhead).
4. `commit_kernel(slot_id)` / `commit_fusion(start_step, end_step)`
   Atomically swaps `active_ptr` or `OpStep[]`, increments `generation`, persists the winning `.asm` source, and appends to `corpus.jsonl`.
5. `rollback_kernel(slot_id)`
   Restores `active_ptr = golden_ptr` (or the prior unfused `OpStep[]` span) immediately if an end-to-end regression is observed.

### End-to-End CPU + GPU Co-Optimization
Because Plasm's `DFlash2` engine overlaps **Zen 5 L3-resident drafting** (`--draft cpu`) with **RDNA4 target verification**, the outer evolution loop tracks both:
- **Per-kernel / fusion-window micro-speedup** (e.g., fusing and vectorizing `qwen4-exl3` trellis decode via `VOPD` dual-issue, register tiling, and LDS staging).
- **End-to-end `tok/s`** across the coupled CPU+GPU pipeline, automatically prioritizing whichever side (`Zen 5` draft or `RDNA4` verify) is currently on the critical path.

---

## 10. Persistence

- **Linux:** Winning kernel sources are written atomically to `kernels/evolved/<slot_name>.gen<N>.asm` with a JSON receipt (commit hash, hardware ID, median cycles, parity cosine, tier source `local|external`) and can be promoted into the static build.
- **Bare-Metal UEFI:** Winning `.asm` sources and verified binaries are stored in a dedicated RAM-FS overlay and optionally flushed to an NVMe / FAT32 partition so evolved kernels survive power cycles.

---

## 11. Phased Rollout Plan

| Phase | Environment | Deliverables | First Target |
|---|---|---|---|
| **Phase A** | Linux `/dev/kfd` + `mmap` | `KSlot` + `OpStep[]` registry, Gates 2–4 harness (`sigsetjmp` + KFD fence timeout + composite fusion parity + GPU timestamps), optional Tier-2 external API relay, bootstrap emitter oracle (`llvm-mc` / `amdgpu.py`). | Optimize & fuse `qwen4-exl3` (`122.95 tok/s` scalar FP16 trellis → vectorized/fused RDNA4) and `dflash2_cpu`. |
| **Phase B** | Zero-external-tool Linux | Self-contained `uasm_x86` and `uasm_gfx12` in-memory assemblers + Gate 1 static verifier (100% `llvm-objdump` verified) + `corpus.jsonl` self-distillation. | Autonomous multi-round local evolution with periodic Tier-2 frontier escalation. |
| **Phase C** | Bare-Metal UEFI (`BOOTX64_PLASM.EFI`) | Plug `KSlot`/`OpStep[]`, `uasm_*`, IDT fault trap, PM4 ring-reset timeout, and optional `vsock` relay directly into the clean-room AMD UEFI OS. | Zero-OS live self-evolving `Qwen4-35B-A3B` on R9700 + Zen 5. |
