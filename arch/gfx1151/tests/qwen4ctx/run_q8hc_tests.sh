#!/bin/bash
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
b=("$TBIN/k_gemv_q8_b4_k8192.bin" "$DB/k_dec_q8hc_k8192.bin" 1)
run "${b[@]}" | tail -1 | grep -q "TEST PASSED" || { echo "FAIL k8192"; fail=1; }
run "${b[@]}" --plant | tail -1 | grep -q "PLANTS CAUGHT" || { echo "PLANT NOT CAUGHT k8192"; fail=1; }
[ $# -gt 0 ] && run "${b[@]}" "$@" | grep "us,"
[ $fail -eq 0 ] && echo "ALL Q8HC GPU TESTS PASS" || echo "Q8HC GPU TESTS FAILED"
exit $fail
