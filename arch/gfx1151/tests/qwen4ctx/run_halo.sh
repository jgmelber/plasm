#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1151/tests/qwen4ctx/run_halo.sh <stage> - chunked-prefill tests on a Strix Halo (gfx1151).
# Every GPU step holds /tmp/qwen4-gpu.lock with a timeout; a dispatch timeout means a GPU hang: stop and report.
#   cpu      CPU-only: pf_cpu_test (float64 vs float32 order models, planted failures)
#   harness  build the prefill kernels + pf_gpu_test, run it on the GPU, check with pf_gpu_check
#            (each prefill kernel vs float64 and vs Plasm's decode kernel run token by token)
#   gemm     the matrix kernels (pf_gemm): build, then tests/pf_gpu on every kernel vs float64, with
#            planted failures (pf_gemm/tests/pf_gpu.c)
#   engine   build qwen4_kfd three times: per-token prefill (PF=0), chunked with the pf_gemm GEMMs (PF=1) and
#            chunked with Plasm's one-row GEMVs (PF=1 PF_GEMV=1, isolates the prefill kernels from pf_gemm);
#            same prompts (one ~1.5K tokens = 3 chunks), compare greedy token ids with the per-token build.
#            Needs the model: MODELS holds qwen4-35b-a3b/ (passed to the engine as PLASM_MODEL_DIR).
#   all      cpu, harness, gemm, engine in that order; prints one PASS/FAIL line per stage at the end.
# Env: KBIN (Plasm's translated k_*.bin, default $WORK/isa/bin), LLVM (/opt/rocm/llvm/bin),
#      NASM (nasm), WORK (default arch/gfx1151/build), W (default $WORK/prefill-tests), MODELS (default models/), PF_C (512).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="$(cd "$HERE/../../../.." && pwd)"
STAGE="${1:-harness}"
WORK="${WORK:-$PORT/arch/gfx1151/build}"
W="${W:-$WORK/prefill-tests}"
KBIN="${KBIN:-$WORK/isa/bin}"
LLVM="${LLVM:-/opt/rocm/llvm/bin}"
NASM="${NASM:-nasm}"
export PLASM_MODEL_DIR="${MODELS:-$PORT/models}"
PF_C="${PF_C:-512}"
LOCK="${GPU_LOCK:-/tmp/qwen4-gpu.lock}"
. "$HERE/gpu_run.sh"   # gpu_run: GPU lock, timeout, queue-start retry; exit-code convention
CC="${CC:-$(command -v cc || command -v gcc || echo "$LLVM/clang")}"
mkdir -p "$W"
# C checkers: built here, or prebuilt static elsewhere (gcc -static ... -lm) and copied to $W/bin/ when
# the box has no C headers. cbuild <name>: $W/<name> from test/<name>.c or $W/bin/<name>.
cbuild() {
  if "$CC" -O2 -std=c11 -o "$W/$1" "$HERE/$1.c" -lm 2>/dev/null; then return; fi
  [ -x "$W/bin/$1" ] || { echo "no C compiler for $1.c and no prebuilt $W/bin/$1" >&2; exit 1; }
  cp "$W/bin/$1" "$W/$1"
}

if [ "$STAGE" = all ]; then
  rc=0; res=()
  for st in cpu harness gemm engine; do
    if "$0" "$st"; then res+=("$st PASS"); else res+=("$st FAIL"); rc=1; fi
  done
  printf '%s\n' "${res[@]}"
  exit $rc
fi

case "$STAGE" in
cpu)
  cbuild pf_cpu_test
  "$W/pf_cpu_test"
  ;;
harness)
  OUT="$W/pf-build" LLVM="$LLVM" "$PORT/arch/gfx1151/engines/qwen4ctx/build_prefill.sh"
  H="$W/harness"; rm -rf "$H"; mkdir -p "$H/build" "$W/run"
  cp "$W"/pf-build/pf_*.bin "$H/build/"
  for k in k_delta128 k_conv4_silu k_ple_conv_add k_ple_gate k_gqa_gate_fast k_gemv_f32; do
    cp "$KBIN/$k.bin" "$H/build/"
  done
  cp "$PORT/arch/gfx1151/runtime/kfd_consts.inc" "$W/kfd_consts.inc"
  cd "$H"
  "$NASM" -Wall -Werror -w-reloc-rel -w-reloc-abs -I"$W/" -f elf64 "$PORT/arch/gfx1151/runtime/kfd.asm" -o kfd.o
  "$NASM" -Wall -Werror -w-reloc-rel -w-reloc-abs -I"$H/" -I"$W/" -f elf64 "$HERE/pf_gpu_test.asm" -o pf_gpu_test.o
  ld -static -nostdlib -z noexecstack -o pf_gpu_test pf_gpu_test.o kfd.o
  cbuild pf_gpu_check
  "$W/pf_gpu_check" gen "$W/run"
  GPU_LOCK="$LOCK" gpu_run 120 ./pf_gpu_test "$W/run" || { rc=$?; echo "pf_gpu_test rc=$rc ($(gpu_rc_text $rc))"; exit 1; }
  "$W/pf_gpu_check" verify "$W/run"
  ;;
gemm)
  G="$PORT/arch/gfx1151/engines/qwen4ctx/pf_gemm"
  LLVM="$LLVM" bash "$G/build_pf.sh" | tail -1
  "$NASM" -w-reloc-rel -w-reloc-abs -f elf64 -I "$PORT/arch/gfx1151/runtime/" "$PORT/arch/gfx1151/runtime/kfd.asm" -o "$G/build/kfd.o"
  "$CC" -O2 -no-pie -I "$G/build/src" -I "$G/tests" "$G/tests/pf_gpu.c" "$G/tests/pf_ref.c" "$G/build/kfd.o" -lm -o "$G/build/pf_gpu"
  GPU_LOCK="$LOCK" gpu_run 900 "$G/build/pf_gpu" "$G/build/bin" --plant || { rc=$?; echo "pf_gpu rc=$rc ($(gpu_rc_text $rc))"; exit 1; }
  ;;
engine)
  OUT="$W/pf-build" LLVM="$LLVM" "$PORT/arch/gfx1151/engines/qwen4ctx/build_prefill.sh" >/dev/null
  LLVM="$LLVM" bash "$PORT/arch/gfx1151/engines/qwen4ctx/build_q4gemv.sh" | tail -1
  LLVM="$LLVM" bash "$PORT/arch/gfx1151/engines/qwen4ctx/gemv/build_gemv.sh" | tail -1
  LLVM="$LLVM" bash "$PORT/arch/gfx1151/engines/qwen4ctx/pf_gemm/build_pf.sh" | tail -1
  for cfg in tok pf gemv; do
    pf=1; gemv=0
    [ $cfg = tok ] && pf=0
    [ $cfg = gemv ] && gemv=1
    flock -w 600 "$LOCK" env B="$W/b-$cfg" NASM="$NASM" KBIN="$KBIN" PF_KBIN="$W/pf-build" \
      PRINT_IDS=1 PF=$pf PF_GEMV=$gemv PF_C="$PF_C" bash "$PORT/arch/gfx1151/tools/build_qwen4.sh" | tail -1
  done
  bad=0
  LONG=$(python3 -I -c "print(' '.join(['Unified memory lets the CPU and the GPU of an APU share one pool of DRAM, so a model loaded once is visible to both without copies.']*40) + ' Summarize the text above in one sentence.')")
  i=0
  for P in "Explain in two short sentences what a GPU is." "What is the capital of France? Answer in one sentence." \
           "List three uses of unified memory on an APU." "$LONG"; do
    i=$((i+1))
    for cfg in tok pf gemv; do
      s=$(date +%s.%N)
      flock -w 1800 "$LOCK" timeout -k 10 1800 "$W/b-$cfg/qwen4/build/qwen4_kfd" "$P" 64 > "$W/run/eng$i.$cfg.txt" 2>&1 || echo "exit $? ($cfg, prompt $i)"
      echo "prompt $i $cfg wall $(python3 -I -c "import time;print(round(time.time()-$s,2))") s (includes the model load)"
    done
    python3 -I - "$W/run/eng$i" <<'PY' || bad=1
import re, sys
t = sys.argv[1]
ids = {}
for c in ("tok", "pf", "gemv"):
    s = open(t + "." + c + ".txt", errors="replace").read()
    ids[c] = ([int(x, 16) for x in re.findall(r"^P:([0-9a-f]{16})$", s, re.M)],
              [int(x, 16) for x in re.findall(r"\[([0-9a-f]{16})\]", s)])
pa, oa = ids["tok"]
ok = bool(oa)
for c in ("pf", "gemv"):
    pb, ob = ids[c]
    n = 0
    while n < min(len(oa), len(ob)) and oa[n] == ob[n]:
        n += 1
    full = n == len(oa) == len(ob)
    ok = ok and pa == pb
    print("%s %s vs tok: prompt ids %d (%s), output tok %d %s %d, identical prefix %d%s" % (
        t, c, len(pa), "same" if pa == pb else "DIFFER", len(oa), c, len(ob), n,
        "" if full else "  <- first divergence at %d" % n))
sys.exit(0 if ok else 1)
PY
  done
  exit $bad                                # prompt ids differ or no output; id divergence is reported only
  ;;
*) echo "stage: cpu | harness | gemm | engine | all" >&2; exit 2 ;;
esac
