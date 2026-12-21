#!/bin/bash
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
for t in q5k q6k; do
  k=("$TBIN/k_moe_dn_${t}_b128.bin" "$DB/k_dec_moe_dn_${t}_b128.bin")
  run $t "${k[@]}" | tail -1 | grep -q "TEST PASSED" || { echo "FAIL $t"; fail=1; }
  run $t "${k[@]}" --plant | tail -1 | grep -q "PLANTS CAUGHT" || { echo "PLANT NOT CAUGHT $t"; fail=1; }
  [ $# -gt 0 ] && run $t "${k[@]}" "$@" 0 | grep "us,"
done
[ $fail -eq 0 ] && echo "ALL MOEDN GPU TESTS PASS" || echo "MOEDN GPU TESTS FAILED"
exit $fail
