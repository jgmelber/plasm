#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1151/tests/qwen4ctx/run_q8hc_tests.sh - run gpu_test_q8hc on a Halo: the gfx1151 decode HC-down low-rank
# Q8_0 GEMV (engines/qwen4ctx/gen_q8hc.py) against the translated k_gemv_q8_b4_k8192 (bit-identical y[4][M] on the
# engine's shapes and partial tails, nothing written past M, then a planted block scale must be caught). The HC-up
# fused kernel is tested by gemv/tests/gemv_gpu.c (q8_hc_up_mix_b4). Needs the translated blobs (arch/gfx1151/translate/build_kernels.sh, default arch/gfx1151/build/isa/bin;
# override with TBIN=).
# Usage: run_q8hc_tests.sh [--time N]
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="$(cd "$HERE/../../../.." && pwd)"
DB="$HERE/../../engines/qwen4ctx/build/dec"
TBIN="${TBIN:-$PORT/arch/gfx1151/build/isa/bin}"
T="$HERE/../../engines/qwen4ctx/build/test"
bash "$HERE/../../engines/qwen4ctx/build_dec.sh" > /dev/null && bash "$HERE/build_gpu_tests.sh" > /dev/null || { echo BUILD FAILED; exit 1; }
fail=0
. "$HERE/gpu_run.sh"   # gpu_run: GPU lock, timeout, queue-start retry; exit-code convention
run() { gpu_run 300 "$T/gpu_test_q8hc" "$@"; }
# run_failed NAME RC: true when the GPU run did not reach the test's own verdict (exit 0 pass, 1 failure). It is
# reported and fails the runner (75: the GPU lock wait ran out, so the case did not run); a hang (exit 4, or 124 / 137
# from timeout) stops the runner with exit 4 before any further GPU run, as in run_dec_tests.sh.
run_failed() {
  [ "$2" -le 1 ] && return 1
  echo "RUN FAIL $1 rc=$2 ($(gpu_rc_text "$2"))"; fail=1
  gpu_hung "$2" && { echo "GPU hang: stop"; exit 4; }
  return 0
}
b=("$TBIN/k_gemv_q8_b4_k8192.bin" "$DB/k_dec_q8hc_k8192.bin" 1)
out=$(run "${b[@]}"); rc=$?
run_failed k8192 $rc || { [ $rc -eq 0 ] && tail -1 <<<"$out" | grep -q "TEST PASSED"; } || { echo "FAIL k8192"; fail=1; }
out=$(run "${b[@]}" --plant); rc=$?
run_failed "k8192 --plant" $rc || { [ $rc -eq 0 ] && tail -1 <<<"$out" | grep -q "PLANTS CAUGHT"; } ||
  { echo "PLANT NOT CAUGHT k8192"; fail=1; }
if [ $# -gt 0 ]; then out=$(run "${b[@]}" "$@"); rc=$?; run_failed "k8192 $*" $rc || { [ $rc -eq 0 ] && grep "us," <<<"$out"; } || fail=1; fi
[ $fail -eq 0 ] && echo "ALL Q8HC GPU TESTS PASS" || echo "Q8HC GPU TESTS FAILED"
exit $fail
