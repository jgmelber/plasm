#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1151/tests/qwen4ctx/run_moedn_tests.sh - run gpu_test_moedn on a Halo: the gfx1151 decode MoE down-reduce
# kernels (engines/qwen4ctx/gen_moedn.py) against the translated k_moe_dn_q5k_b128 / k_moe_dn_q6k_b128 (bit-identical
# out[4][2048] on 24 table cases each, then the planted scale byte must be caught). Needs the translated blobs
# (arch/gfx1151/translate/build_kernels.sh, default arch/gfx1151/build/isa/bin; override with TBIN=).
# Usage: run_moedn_tests.sh [--time N]
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="$(cd "$HERE/../../../.." && pwd)"
DB="$HERE/../../engines/qwen4ctx/build/dec"
TBIN="${TBIN:-$PORT/arch/gfx1151/build/isa/bin}"
T="$HERE/../../engines/qwen4ctx/build/test"
bash "$HERE/../../engines/qwen4ctx/build_dec.sh" > /dev/null && bash "$HERE/build_gpu_tests.sh" > /dev/null || { echo BUILD FAILED; exit 1; }
fail=0
. "$HERE/gpu_run.sh"   # gpu_run: GPU lock, timeout, queue-start retry; exit-code convention
run() { gpu_run 300 "$T/gpu_test_moedn" "$@"; }
# run_failed NAME RC: true when the GPU run did not reach the test's own verdict (exit 0 pass, 1 failure). It is
# reported and fails the runner (75: the GPU lock wait ran out, so the case did not run); a hang (exit 4, or 124 / 137
# from timeout) stops the runner with exit 4 before any further GPU run, as in run_dec_tests.sh.
run_failed() {
  [ "$2" -le 1 ] && return 1
  echo "RUN FAIL $1 rc=$2 ($(gpu_rc_text "$2"))"; fail=1
  gpu_hung "$2" && { echo "GPU hang: stop"; exit 4; }
  return 0
}
for t in q5k q6k; do
  k=("$TBIN/k_moe_dn_${t}_b128.bin" "$DB/k_dec_moe_dn_${t}_b128.bin")
  out=$(run $t "${k[@]}"); rc=$?
  run_failed $t $rc || { [ $rc -eq 0 ] && tail -1 <<<"$out" | grep -q "TEST PASSED"; } || { echo "FAIL $t"; fail=1; }
  out=$(run $t "${k[@]}" --plant); rc=$?
  run_failed "$t --plant" $rc || { [ $rc -eq 0 ] && tail -1 <<<"$out" | grep -q "PLANTS CAUGHT"; } ||
    { echo "PLANT NOT CAUGHT $t"; fail=1; }
  if [ $# -gt 0 ]; then out=$(run $t "${k[@]}" "$@" 0); rc=$?; run_failed "$t $*" $rc || { [ $rc -eq 0 ] && grep "us," <<<"$out"; } || fail=1; fi
done
[ $fail -eq 0 ] && echo "ALL MOEDN GPU TESTS PASS" || echo "MOEDN GPU TESTS FAILED"
exit $fail
