# AgentX on four MI455X

How to run the AgentX client of the InferenceX dashboard against this engine.

## Setup

| Part | Used here |
|---|---|
| GPUs | 4x MI455X (gfx1250) in one host, no other process on them |
| Driver | amdgpu-dkms 7.2.4, loaded with `gpu_recovery=0 halt_if_hws_hang=1 mtype_local=0 ip_block_mask=0xcff` |
| Host | Linux 7.0, `sysctl -w kernel.numa_balancing=0`, about 100 GB of free memory; the user is in the groups `render`, `video` and `docker` |
| Build tools | NASM 3.01, `llvm-objdump` of ROCm (only for `make verify`), Python 3 |
| Target model | `Amazon-FMR/Ergo`, revision `6c3135eb42c8ef2ae46eb693e1a503f57432ff26` |
| Drafter | `Amazon-FMR/Ergo-dspark`, revision `dd6ea892381880c614a3b6167efb37ebd6dc781f` |
| Client | `agentx-harness==1.0.14`, `datasets>=4.7.0`, `pyarrow==26.0.1`, Python 3.11 (`tools/agentx_client.Dockerfile`) |
| Trace | `semianalysis_cc_traces_weka_062126`, downloaded by the client |

```
hf download Amazon-FMR/Ergo --revision 6c3135eb42c8ef2ae46eb693e1a503f57432ff26 --local-dir /models/Ergo
hf download Amazon-FMR/Ergo-dspark --revision dd6ea892381880c614a3b6167efb37ebd6dc781f --local-dir /models/Ergo-dspark
```

`pyarrow` 27.0.0 cannot read the long lines of the trace file, hence the pin.

## Run

```
make -C arch/gfx1250/engines/ergo/serve -j
MODEL_DIR=/models/Ergo DRAFTER_DIR=/models/Ergo-dspark OUT=$PWD/run_c32 arch/gfx1250/engines/ergo/serve/tools/agentx_run.sh
```

The script starts the engine, the OpenAI proxy and the client, and stops them at the end. Loading the weights takes a few minutes.
Defaults: concurrency 32 (`CONC`), 900 s (`DURATION`; the dashboard uses 3,600), DSpark with K = 6 and the dashboard's acceptance
length for Ergo, 3.96 (`--spec-k 6 --spec-al 3.96`). The engine needs no other options.

The proxy is `serving/openai_proxy.py` of commit `af9b093`, which the script takes from the git history (so it needs a full clone).
The version since #117 does not load Ergo's tokenizer: it protects every added token from request text, and Ergo has the
newline as an added token.

Results are in `$OUT`:
- `client/**/profile_export_aiperf.json`: the client's numbers. Tokens a second and GPU = `total_token_throughput` / 4.
- `steps.bin`, `ks.bin`: step log and kernel times, read by `tools/steplog_report.py` and `tools/kstamp_report.py`.

A 900 s run starts with an empty KV cache. A longer run spends a larger share of its time with a warm one.

If a run fails, do not `SIGKILL` a process that hangs on a GPU, and do not wrap the engine in `timeout`: the driver runs without GPU
recovery, and the host then needs a reboot.

## The reference run of 2026-12-22

The branch `cld/ergo-agentx-c32` (`a426f62`) is the exact source of that run. A clean build of it gives the same bytes for the
engine and all 143 kernels. To run it with the script of this directory:

```
git worktree add ../plasm-ref a426f62 && make -C ../plasm-ref/arch/gfx1250/engines/ergo/serve -j
BUILD=$PWD/../plasm-ref/arch/gfx1250/engines/ergo/serve/build MODEL_DIR=.. DRAFTER_DIR=.. OUT=.. \
  arch/gfx1250/engines/ergo/serve/tools/agentx_run.sh
```

Later commits add waits and bounds to several kernels, and a second set of kernels for large steps that is off by default. One of the
fixes concerns `a426f62` itself: in the expert scatter two routes of a row could share an LDS slot. Use the current code for anything
but a comparison with that run.
