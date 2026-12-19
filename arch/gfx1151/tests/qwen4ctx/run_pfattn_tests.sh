#!/bin/bash
# arch/gfx1151/tests/qwen4ctx/run_pfattn_tests.sh - GPU test of pf_qsa_attn (the chunked-prefill QSA attention,
# engines/qwen4ctx/gen_pf_qsa_attn.py) on a Halo: its partials must be bit-identical to k_qsa_attn's (checked
# against float64 by run_halo_tests.sh) for dense, boundary and sparse rows, and a planted K/V change between
# the two runs must be caught. Holds /tmp/qwen4-gpu.lock around each GPU run.  Usage: [TIME=N] run_pfattn_tests.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
Q="$HERE/../../engines/qwen4ctx/build"
P="$HERE/../../engines/qwen4ctx/build-prefill"
T="$Q/test"
{ bash "$HERE/../../engines/qwen4ctx/build_qsa.sh" && bash "$HERE/../../engines/qwen4ctx/build_prefill.sh" \
    && bash "$HERE/build_gpu_tests.sh"; } > /dev/null || { echo BUILD FAILED; exit 1; }
run() { flock -w 600 /tmp/qwen4-gpu.lock timeout -k 5 300 "$T/gpu_test_pfattn" "$Q" "$P" "$@"; }
fail=0
run ${TIME:+--time "$TIME"} || fail=1
run --plant 1000:8 2050:5 4095:8 || fail=1
[ $fail -eq 0 ] && echo "ALL PFATTN GPU TESTS PASS" || echo "PFATTN GPU TESTS FAILED"
exit $fail
