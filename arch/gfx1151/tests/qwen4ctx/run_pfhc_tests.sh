#!/bin/bash
# arch/gfx1151/tests/qwen4ctx/run_pfhc_tests.sh - GPU test of the fused prefill HC chain (engines/qwen4ctx/gen_pf_hc.py
# pf_hc_cn / pf_hc_silu, pf_gemm_hc_upmix) on a Halo: every output must be bit-identical to the kernel chain it
# replaces (pf_gemm_moe_combine, k_hc_combine, k_dec_hc_norm, pf_gemm_hc_dn, pf_misc_rowcopy, k_dec_scale_silu, pf_gemm_hc_up,
# k_dec_hc_pre_mix) for full and tail row counts and all six modes, the old chain must match float64, and a planted
# byte flip must be caught. Needs the translated blobs (translate/build_kernels.sh; override with TBIN=).
# Holds /tmp/qwen4-gpu.lock around each GPU run.  Usage: run_pfhc_tests.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="$(cd "$HERE/../../../.." && pwd)"
E="$HERE/../../engines/qwen4ctx"
TBIN="${TBIN:-$PORT/arch/gfx1151/build/isa/bin}"
T="$E/build/test"
{ bash "$E/build_dec.sh" && bash "$E/build_prefill.sh" && bash "$E/pf_gemm/build_pf.sh" \
    && bash "$HERE/build_gpu_tests.sh"; } > /dev/null || { echo BUILD FAILED; exit 1; }
[ -f "$TBIN/k_hc_combine.bin" ] || { echo "no translated blobs in $TBIN (run translate/build_kernels.sh)"; exit 1; }
# rc 3 = the shim's queue start failed (KFD QUEUE START FAILED, a host flake seen on one Strix Halo system with every GPU test): retry
# a GPU lock wait that runs out (LOCK_WAIT s, default 3600) exits 75 and is reported as LOCK TIMEOUT, not as a failure
run1() { flock -E 75 -w ${LOCK_WAIT:-3600} /tmp/qwen4-gpu.lock timeout -k 5 120 "$T/gpu_test_pfhc" "$E/build/dec" "$TBIN" "$E/build-prefill" \
           "$E/pf_gemm/build/bin" "$@"; }
run() { local i rc; for i in 1 2 3 4 5 6 7 8; do run1 "$@"; rc=$?; [ $rc -ne 3 ] && return $rc; sleep 5; done; return $rc; }
fail=0
# the _c1024, _c2048 and _c4096 pf_gemm variants (PF_C 1024 / 2048 / 4096 engines); the build covers both (build_pf.sh default)
for cm in 1024 2048 4096; do
  ns="1 37 1000 1024"; [ $cm = 2048 ] && ns="1 513 2048"; [ $cm = 4096 ] && ns="1 2049 4096"
  for n in $ns; do
    for mode in 0 1 2 3 4 5; do
      out=$(PFHC_CM=$cm run $n $mode); rc=$?
      [ $rc -eq 75 ] && { echo "LOCK TIMEOUT cm=$cm n=$n mode=$mode (GPU lock busy; not run)"; fail=1; continue; }
      echo "$out" | grep -q '^PASS' && [ $rc -eq 0 ] || { echo "$out"; echo "FAIL cm=$cm n=$n mode=$mode rc=$rc"; fail=1; }
    done
  done
done
run 1000 4 | tail -3
# The plant counts as caught only when the test ran to its verdict: exit 1, a MISMATCH line and the final FAIL. A crash,
# a timeout (124/137), a queue-start failure (3) or a usage error (2) is a failed plant run, not a caught plant.
out=$(run 300 1 1); rc=$?
if [ $rc -eq 75 ]; then echo "LOCK TIMEOUT plant (not run)"; fail=1
elif [ $rc -eq 1 ] && echo "$out" | grep -q '^  MISMATCH' && [ "$(echo "$out" | tail -1)" = FAIL ]; then echo "plant caught"
else echo "$out" | tail -3; echo "PLANT NOT CAUGHT (rc=$rc)"; fail=1; fi
[ $fail -eq 0 ] && echo "ALL PFHC GPU TESTS PASS" || echo "PFHC GPU TESTS FAILED"
exit $fail
