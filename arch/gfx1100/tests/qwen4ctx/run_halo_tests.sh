#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1100/tests/qwen4ctx/run_halo_tests.sh - run every QSA kernel GPU test on RDNA3 and check it
# against its float64 reference. Holds /tmp/qwen4-gpu.lock for the build and for each GPU run (short holds).
# A GPU hang shows as a dispatch timeout (exit 2): stop and report, never reboot.
# Usage: run_halo_tests.sh [test-name-filter]
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
B="$HERE/../../engines/qwen4ctx/build"
T="$B/test"
D="$B/dumps"; mkdir -p "$D"
F="${1:-}"
flock -w 600 /tmp/qwen4-gpu.lock bash -c "'$HERE/../../engines/qwen4ctx/build_qsa.sh' && '$HERE/build_gpu_tests.sh'" || { echo BUILD FAILED; exit 1; }
fail=0; ran=0
# cases_*.txt, one line each: <test binary> <checker> <case name> <args...>
while read -r bin chk name args; do
  [ -z "$bin" ] && continue
  case "$bin" in \#*) continue ;; esac
  [ -n "$F" ] && [[ "$name" != *"$F"* ]] && continue
  ran=$((ran+1))
  dump="$D/$name.bin"
  flock -w 600 /tmp/qwen4-gpu.lock timeout -k 5 120 "$T/$bin" "$B" "$dump" $args
  rc=$?
  if [ $rc -ne 0 ]; then echo "RUN FAIL $name rc=$rc: stop"; exit "$rc"; fi
  python3 -I "$HERE/$chk" "$dump" || { echo "CHECK FAIL $name"; fail=1; continue; }
  plant=$(python3 -I "$HERE/$chk" --plant "$dump")
  if [ $? -ne 1 ] || [[ $plant != *FAIL* ]]; then echo "PLANT NOT CAUGHT $name: $plant"; fail=1; fi
done < <(cat "$HERE"/cases_*.txt)
if [ "$ran" -eq 0 ]; then echo "no matching QSA cases"; exit 1; fi
[ $fail -eq 0 ] && echo "ALL QSA GPU TESTS PASS" || echo "QSA GPU TESTS FAILED"
exit $fail
