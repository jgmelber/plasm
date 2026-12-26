#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1151/tests/qwen4ctx/run_halo_tests.sh - run every QSA kernel GPU test on a Halo and check it
# against its float64 reference. Holds /tmp/qwen4-gpu.lock for the build and for each GPU run (short holds).
# A GPU hang shows as a dispatch timeout (exit 4) or a kill by timeout: stop and report, never reboot (gpu_run.sh).
# Usage: run_halo_tests.sh [test-name-filter]
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
B="$HERE/../../engines/qwen4ctx/build"
T="$B/test"
D="$B/dumps"; mkdir -p "$D"
F="${1:-}"
. "$HERE/gpu_run.sh"   # gpu_run: GPU lock, timeout, queue-start retry; exit-code convention
# Each GPU run waits up to LOCK_WAIT s (default 3600) for the shared lock; a wait that runs out is reported as
# LOCK TIMEOUT (exit 75 from flock), not as a test failure, though the run still fails (the case did not run).
LOCK="flock -E 75 -w ${LOCK_WAIT:-3600} ${GPU_LOCK:-/tmp/qwen4-gpu.lock}"
$LOCK bash -c "'$HERE/../../engines/qwen4ctx/build_qsa.sh' && '$HERE/../../engines/qwen4ctx/build_lmh.sh' && '$HERE/build_gpu_tests.sh'" || { echo BUILD FAILED; exit 1; }
fail=0
# cases_{attn,rope,select,lmh}.txt, one line each: <test binary> <checker> <case name> <args...>
# (cases_dec.txt has another format and is run by run_dec_tests.sh)
while read -r bin chk name args; do
  [ -z "$bin" ] && continue
  case "$bin" in \#*) continue ;; esac
  [ -n "$F" ] && [[ "$name" != *"$F"* ]] && continue
  dump="$D/$name.bin"
  gpu_run 120 "$T/$bin" "$B" "$dump" $args
  rc=$?
  [ $rc -eq 75 ] && { echo "LOCK TIMEOUT $name (GPU lock busy > ${LOCK_WAIT:-3600} s; not run)"; fail=1; continue; }
  if [ $rc -ne 0 ]; then
    echo "RUN FAIL $name rc=$rc ($(gpu_rc_text $rc))"; fail=1
    gpu_hung $rc && { echo "GPU hang: stop"; exit 4; }
    continue
  fi
  python3 -I "$HERE/$chk" "$dump" || { echo "CHECK FAIL $name"; fail=1; continue; }
  # caught = the checker ran and reported its own failure verdict (exit 1 + its FAIL marker); a traceback or any other
  # exit is a broken plant run, not a caught plant
  pout=$(python3 -I "$HERE/$chk" --plant "$dump" 2>&1); prc=$?
  if ! { [ $prc -eq 1 ] && ! grep -q '^Traceback' <<<"$pout" \
         && grep -qE '^(FAIL |CHECK FAILED|all [0-9]+ planted corruptions caught)' <<<"$pout"; }; then
    echo "$pout" | tail -2; echo "PLANT NOT CAUGHT $name (rc=$prc)"; fail=1
  fi
  # check_lmh.py: one plant per check (screen, T bound, chunk maxima, thresholds, picks, head partials, argmax)
  if [ "$chk" = check_lmh.py ] && { ! python3 -I "$HERE/$chk" --plant-all "$dump" > "$D/$name.plants.txt" 2>&1 ||
                                     ! grep -q "^LMH PLANTS CAUGHT" "$D/$name.plants.txt"; }; then
    echo "PLANT NOT CAUGHT $name"; cat "$D/$name.plants.txt"; fail=1
  fi
done < <(cat "$HERE"/cases_attn.txt "$HERE"/cases_rope.txt "$HERE"/cases_select.txt "$HERE"/cases_lmh.txt)
# k_qsa_qk_rope at prefill sizes (one launch of up to 16384 rows == 8-row launches, bit for bit)
if [ -z "$F" ] || [[ ropebig == *"$F"* ]]; then
  gpu_run 300 "$T/gpu_test_ropebig" "$B"
  rc=$?
  [ $rc -eq 75 ] && echo "LOCK TIMEOUT ropebig (GPU lock busy > ${LOCK_WAIT:-3600} s; not run)"
  [ $rc -ne 0 ] && [ $rc -ne 75 ] && echo "RUN FAIL ropebig rc=$rc ($(gpu_rc_text $rc))"
  [ $rc -ne 0 ] && fail=1
fi
# k_qsa_iprep / k_qsa_score batched launches (chunked prefill) == 8-row launches, bit for bit; plants caught
if [ -z "$F" ] || [[ qsabatch == *"$F"* ]]; then
  gpu_run 300 "$T/gpu_test_qsabatch" "$B"
  rc=$?
  [ $rc -ne 0 ] && { echo "RUN FAIL qsabatch rc=$rc ($(gpu_rc_text $rc))"; fail=1; }
  out=$(gpu_run 300 "$T/gpu_test_qsabatch" "$B" --plant 2048:1024 16000:9 2>&1)
  rc=$?
  echo "$out" | tail -1
  { [ $rc -eq 0 ] && echo "$out" | grep -q '^QSABATCH PLANTS CAUGHT'; } || { echo "PLANT NOT CAUGHT qsabatch (rc=$rc)"; fail=1; }
fi
[ $fail -eq 0 ] && echo "ALL QSA GPU TESTS PASS" || echo "QSA GPU TESTS FAILED"
exit $fail
