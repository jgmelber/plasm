#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1151/tests/qwen4ctx/run_q4gemv_tests.sh - GPU test of the gfx1151 decode Q4_0 GEMV (k_gemv_q4_0_b4_fast,
# arch/gfx1151/engines/qwen4ctx/gen_q4gemv.py) on a Halo: builds it and gpu_test_q4gemv, then
#   1. the engine's shapes plus partial-workgroup tails: every output bit-identical to the float32 emulation of the
#      gfx1201 kernel and within 2e-6 * sum|terms| of float64, all outputs written, guard words intact;
#   2. a planted failure (one weight block scale doubled) must be caught by both checks, at K = 2048 and 4096;
#   3. TIME=N (optional): us per call and W GB/s for the new kernel and the translated gfx1201 one (needs
#      arch/gfx1151/build/isa/bin from translate/build_kernels.sh).
# Holds /tmp/qwen4-gpu.lock only around each GPU run.  Usage: [TIME=N] run_q4gemv_tests.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="$(cd "$HERE/../../../.." && pwd)"
KB="$PORT/arch/gfx1151/engines/qwen4ctx/build-q4gemv"
T="$PORT/arch/gfx1151/engines/qwen4ctx/build/test"
bash "$PORT/arch/gfx1151/engines/qwen4ctx/build_q4gemv.sh" > /dev/null && OUT="$T" bash "$HERE/build_gpu_tests.sh" > /dev/null || { echo BUILD FAILED; exit 1; }
read -r R2K R4K < "$KB/k_gemv_q4_0_b4_fast.rows"   # rows per workgroup at K = 2048 / 4096 (the engine's grid)
BIN="$KB/k_gemv_q4_0_b4_fast.bin"
. "$HERE/gpu_run.sh"   # gpu_run: GPU lock, timeout, queue-start retry; exit-code convention
# run ARGS: gpu_test_q4gemv under gpu_run; returns its exit code. Exit 0 / 1 is the test's own verdict (it prints it).
# Any other exit is reported (75: the GPU lock wait ran out, so the case did not run), and a hang (exit 4, or 124 / 137
# from timeout) stops the runner with exit 4 before any further GPU run, as in run_dec_tests.sh.
run() {
  gpu_run 120 "$T/gpu_test_q4gemv" "$@"; local rc=$?
  [ $rc -le 1 ] && return $rc
  echo "RUN FAIL gpu_test_q4gemv $* rc=$rc ($(gpu_rc_text $rc))"
  gpu_hung $rc && { echo "GPU hang: stop"; exit 4; }
  return $rc
}
fail=0
run --shapes 12288:2048,8192:2048,512:2048,1022:2048,2:2048 "$BIN" "$R2K" 64 || fail=1
run --shapes 2048:4096,510:4096,1:4096 "$BIN" "$R4K" 64 || fail=1
run --plant --shapes 12288:2048 "$BIN" "$R2K" 64 || fail=1
run --plant --shapes 2048:4096 "$BIN" "$R4K" 64 || fail=1
if [ -n "${TIME:-}" ]; then
  TB="$PORT/arch/gfx1151/build/isa/bin/k_gemv_q4_0_b4_fast.bin"
  echo "gfx1151 kernel:"
  run --time "$TIME" --shapes 12288:2048,8192:2048,512:2048 "$BIN" "$R2K" 64 || fail=1
  run --time "$TIME" --shapes 2048:4096 "$BIN" "$R4K" 64 || fail=1
  if [ -f "$TB" ]; then echo "translated gfx1201 kernel:"; run --time "$TIME" "$TB" 1 64 || fail=1; fi
fi
[ $fail -eq 0 ] && echo "ALL Q4GEMV GPU TESTS PASS" || echo "Q4GEMV GPU TESTS FAILED"
exit $fail
