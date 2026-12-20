#!/bin/bash
# arch/gfx1151/tests/qwen4ctx/run_q8hc_tests.sh - run gpu_test_q8hc on a Halo: the gfx1151 decode HC low-rank Q8_0
# GEMVs (engines/qwen4ctx/gen_q8hc.py) against the translated k_gemv_q8_b4_k256 / k_gemv_q8_b4_k8192 (bit-identical
# y[4][M] on the engine's shapes and partial tails, nothing written past M, then a planted block scale must be
# caught). Needs the translated blobs (arch/gfx1151/translate/build_kernels.sh, default arch/gfx1151/build/isa/bin;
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
run() { flock -w 900 /tmp/qwen4-gpu.lock timeout -k 5 300 "$T/gpu_test_q8hc" "$@"; }
for k in k256 k8192; do
  b=("$TBIN/k_gemv_q8_b4_$k.bin" "$DB/k_dec_q8hc_$k.bin" 1)
  run $k "${b[@]}" | tail -1 | grep -q "TEST PASSED" || { echo "FAIL $k"; fail=1; }
  run $k "${b[@]}" --plant | tail -1 | grep -q "PLANTS CAUGHT" || { echo "PLANT NOT CAUGHT $k"; fail=1; }
  [ $# -gt 0 ] && run $k "${b[@]}" "$@" | grep "us,"
done
[ $fail -eq 0 ] && echo "ALL Q8HC GPU TESTS PASS" || echo "Q8HC GPU TESTS FAILED"
exit $fail
