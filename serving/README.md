# Top-Level `serving/` — Model- & GPU-Architecture-Agnostic Serving Core

Zero-libc x86-64 NASM serving primitives and an optional C11 OpenAI HTTP/1.1 + SSE server library shared across all Plasm targets (`gfx1201`, `gfx1151`, `gfx950`, `gfx1250`, and future backends).

## Components

| File | Role | Dependencies |
| :--- | :--- | :--- |
| `http_epoll.asm` | Raw Linux x86-64 syscall TCP + `epoll` layer (`plasm_sys_*`, `plasm_http_listen_tcp`, `plasm_http_write_all`) | Zero libc (`nm -u` empty) |
| `paged_kv.asm` | Hybrid Full-Attention + Sliding-Window Attention (`page_size = 16`) reference-counted paged KV allocator (`kv_pool_*`, `kv_hybrid_evict_swa_window`, `kv_hybrid_evict_swa_window_ex`) | Zero libc (`nm -u` empty) |
| `radix_tree.asm` | Arena-allocated 64B-node RadixAttention prefix cache with chained FNV-1a64 + SplitMix64 hashing, backward-shift deletion, and intrusive LRU eviction (`radix_*`) | Zero libc (`paged_kv.o` only) |
| `scheduler.asm` | Iteration-level continuous batching scheduler with chunked prefill, mixed decode/speculative verify batches, preemption, and `AttnTileDesc` emission (`sched_*`) | Zero libc (`paged_kv.o`, `radix_tree.o` only) |
| `serving_consts.inc` | Shared NASM constants & ABI structs (`KvPool`, `RadixNode`, `RadixHashSlot`, `RadixTree`); geometry defaults (`KV_PAGE_SIZE`, `KV_SWA_WINDOW_DEFAULT`) overridable via `-D` | — |
| `scheduler_consts.inc` | Shared NASM scheduler ABI structs (`AttnTileDesc`, `SchedConfig`, `SchedReq`, `SchedBatch`, `Scheduler`) | `serving_consts.inc` |
| `plasm_serve.h` / `plasm_serve.c` | OpenAI-compatible HTTP/1.1 + SSE server library (`/health`, `/v1/completions`, `/v1/chat/completions`, JSON FSM constrained decoding) wired to `http_epoll.o`, `paged_kv.o`, `radix_tree.o`, `scheduler.o` | C11 libc + pluggable `PlasmServeBackend` |
| `test_serving_phase1.c` | CPU-only unit & 100k-op soak test suite for `paged_kv.o` and `radix_tree.o` | C11 libc |
| `tool_call.h` / `tool_call.c` | Qwen4 chat-template renderer (reasoning effort, tools block, tool-response reordering, control tokens emitted as IDs), request validation (400 for `tool_choice` `"required"`/named and `strict` schemas, which need constrained decoding), JSON DOM, and incremental reasoning/content/`<tool_call>` parser with OpenAI-style `tool_calls` output. Also built as `libplasm_tool_call.so` for `openai_proxy.py` (ctypes; pure-Python fallback, `PLASM_TOOL_CALL_PURE=1` forces it) | C11 libc subset (`verify-zero-libc` allowlist) |
| `qwen4_tokenizer.h` / `qwen4_tokenizer.c` | GGUF vocab loader + byte-level BPE matching llama.cpp's `qwen35` pre-tokenizer and special-token partitioning; `qwen4_ucls.h` is generated from the engine's `tokenizer_qwen4.asm` by `gen_qwen4_ucls.py` (`--check` verifies it is in sync) | C11 libc subset |
| `plasm_openai_serve.c` | Native single-threaded `epoll` OpenAI-compatible server (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, SSE) that drives a `SERVE_STDIN` or `SERVE_CB` engine process; sockets and epoll go through `http_epoll.o` only | `tool_call.o`, `qwen4_tokenizer.o`, `http_epoll.o` |
| `test_tool_call.c` / `test_tool_call_cpu.py` | CPU-only tests: renderer/parser/validation unit checks, tokenizer vs. a Python reference, native server against a mock engine in both protocols, proxy integration (C library and pure Python) | — |

## Backend Hook Interface

Model and GPU-architecture backends plug into `serving/` at either layer:

1. **Zero-Libc Static Assembly Engine (recommended for `/dev/kfd` static ELFs):**
   - Assemble with `-I<path-to-repo>/serving` and `%include "serving_consts.inc"` / `%include "scheduler_consts.inc"`.
   - Link `serving/{http_epoll,paged_kv,radix_tree,scheduler}.o` directly with `ld -static -nostdlib`.
   - The backend owns model-specific KV geometry, VRAM allocation, kernel dispatch (`kfd.asm` / `kfd_mgpu.asm`), tokenizer, and per-step execution loop; `serving/` provides TCP/epoll I/O, paged KV pools, prefix caching, and ragged batch planning.
   - Reference integration: `arch/gfx1250/engines/muse_spark/serving/`.

2. **C Library Server (`plasm_serve.h`):**
   - Populate `PlasmServerConfig.backend` (`PlasmServeBackend`) with runtime callbacks:
     - `alloc_vram(ctx, gpu, size, flags)`
     - `enqueue(ctx, gpu, desc_va, kernarg_va, grid_x, block_x, lds_bytes)`
     - `kick_all(ctx)`
     - `sync_all(ctx)`
   - Leave `gpu_enabled = 0` or `backend` callbacks `NULL` for CPU-only loopback testing.

## Build & Verify (CPU-Only)

```bash
make -C serving -j8 all
make -C serving verify-zero-libc
./serving/test_serving_phase1
make -C serving test        # also runs test_tool_call and test_tool_call_cpu.py, then test-sanitize
make -C serving test-sanitize  # the C front under ASan + UBSan (unit tests + server end-to-end tests)
```

## Native OpenAI-Compatible Server With Tool Calling

```bash
make -C serving all
./serving/plasm_openai_serve --engine <path-to-engine-elf> --gguf <model.gguf or dir> \
    [--model-dir <dir>] [--host 127.0.0.1] [--port 18563] [--model qwen4-35b-a3b-plasm]
```

The engine must speak the `SERVE_STDIN` or `SERVE_CB` protocol on stdin/stdout; the
server detects which one from the engine's startup lines. Chat requests accept
`tools`, `tool_choice` (`"auto"`/`"none"`), `parallel_tool_calls`, `reasoning_effort`
(`off`/`low`/`high`/`xhigh`, default `high`; `none` means `off`; anything else is a 400),
`enable_thinking`, `preserve_thinking` and `chat_template_kwargs` (keys
`enable_thinking`, `reasoning_effort` and `preserve_thinking` only). `openai_proxy.py` applies the same rules. Responses carry `reasoning_content`, `content` and
`tool_calls`; a tool call cut off by `max_tokens` finishes with `"length"` and
`"truncated_tool_call": true`. Streams carry the usage on the finish chunk, or, with
`stream_options.include_usage: true`, in a separate chunk with `choices: []` after it
(`false`: no usage). `stop` takes at most 16 strings of at most 256 bytes. `--tokenize
[--special]` and `--render` read stdin and print token IDs for offline checks.

`openai_proxy.py` compiles the chat template with provenance tracking: only control
tokens written by the template itself (its text and string constants, through `+`, `~`,
macros and `trim`) become control IDs; request text, and any filter or method result,
is always plain text. Request objects reach the template unmodified. With
`--hf-tokenizer` the proxy renders the checkpoint's template itself, with the
environment settings `apply_chat_template` uses, then encodes with the checkpoint's
tokenizer.
