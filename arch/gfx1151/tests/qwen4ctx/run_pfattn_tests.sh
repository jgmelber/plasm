#!/bin/bash
# arch/gfx1151/tests/qwen4ctx/run_pfattn_tests.sh - GPU test of pf_qsa_fattn (the chunked-prefill QSA attention,
# engines/qwen4ctx/gen_pf_qsa_fattn.py) on a Halo: its output rows must match k_qsa_attn + k_qsa_combine (checked
# against float64 by run_halo_tests.sh) to float rounding and float64 to within 2x the pipeline's error, for dense,
# boundary and sparse rows up to 1024 per launch; a planted V change must be caught. First the CPU emulator test
# (emu_pfattn.py: every output of a few workgroups vs float64, a planted row-mask bug caught).
# Holds /tmp/qwen4-gpu.lock around each GPU run.  Usage: [TIME=N] run_pfattn_tests.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
Q="$HERE/../../engines/qwen4ctx/build"
P="$HERE/../../engines/qwen4ctx/build-prefill"
T="$Q/test"
{ bash "$HERE/../../engines/qwen4ctx/build_qsa.sh" && bash "$HERE/../../engines/qwen4ctx/build_prefill.sh" \
    && bash "$HERE/build_gpu_tests.sh"; } > /dev/null || { echo BUILD FAILED; exit 1; }
# exit 3 = the runtime's queue-start fault (arch/gfx1151/README.md, known limits): retried
run() {
  local rc
  for _ in 1 2 3 4 5 6; do
    flock -w 600 /tmp/qwen4-gpu.lock timeout -k 5 600 "$T/gpu_test_pffattn" "$Q" "$P" "$@"; rc=$?
    [ $rc -ne 3 ] && return $rc
  done
  return $rc
}
fail=0
python3 -I "$HERE/emu_pfattn.py" "$HERE/../../engines/qwen4ctx/pf_qsa_fattn.s" 0:8:0,3 5:7:1,6 2046:6:0,3 | tail -1 | grep -q PASS || fail=1
python3 -I "$HERE/emu_pfattn.py" "$HERE/../../engines/qwen4ctx/pf_qsa_fattn.s" --plant 3001:3:0 | tail -1 | grep -q "PLANTS CAUGHT" || fail=1
[ $fail -eq 0 ] && echo "EMU PFATTN TESTS PASS" || echo "EMU PFATTN TESTS FAILED"
run ${TIME:+--time "$TIME"} || fail=1
run --plant 1000:8 2050:5 4095:64 || fail=1
[ $fail -eq 0 ] && echo "ALL PFATTN GPU TESTS PASS" || echo "PFATTN GPU TESTS FAILED"
exit $fail
