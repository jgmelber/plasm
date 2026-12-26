#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1151/tests/qwen4ctx/run_dec_tests.sh - run the native decode small-kernel GPU tests (dec_*.s) on a Halo:
# each case runs the native kernel and the translated Plasm kernel it replaces on the same inputs, then
# check_dec.py requires bit-identical outputs and checks them against a float64 / exact reference; a planted
# corruption of every dump must be caught, by the identity check and (planted in both outputs) by each reference
# check on its own (check_dec.py --plant-all). Needs the translated blobs (arch/gfx1151/translate/build_kernels.sh,
# default arch/gfx1151/build/isa/bin; override with TBIN=). Holds /tmp/qwen4-gpu.lock around each GPU run (gpu_run.sh).
# Usage: run_dec_tests.sh [case-name-filter]
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="$(cd "$HERE/../../../.." && pwd)"
DB="$HERE/../../engines/qwen4ctx/build/dec"
TBIN="${TBIN:-$PORT/arch/gfx1151/build/isa/bin}"
T="$HERE/../../engines/qwen4ctx/build/test"
D="$DB/dumps"
F="${1:-}"
bash "$HERE/../../engines/qwen4ctx/build_dec.sh" > /dev/null && bash "$HERE/build_gpu_tests.sh" > /dev/null || { echo BUILD FAILED; exit 1; }
[ -f "$TBIN/k_moe_router.bin" ] || { echo "no translated blobs in $TBIN (run translate/build_kernels.sh)"; exit 1; }
mkdir -p "$D"
fail=0
CASES=$(grep -v '^#' "$HERE/cases_dec.txt" | awk -v f="$F" 'NF && index($1, f)')
. "$HERE/gpu_run.sh"   # gpu_run: GPU lock, timeout, queue-start retry; exit-code convention
[ -n "$CASES" ] || { echo "no cases match '$F' in cases_dec.txt"; exit 1; }
while read -r name args; do
  gpu_run 60 "$T/gpu_test_dec" "$DB" "$TBIN" "$D/$name.bin" $args < /dev/null > /dev/null; rc=$?
  if [ $rc -ne 0 ]; then
    echo "RUN FAIL $name rc=$rc ($(gpu_rc_text $rc))"; fail=1
    gpu_hung $rc && { echo "GPU hang: stop"; exit 4; }
    continue
  fi
  dump="$D/$name.bin"
  python3 -I "$HERE/check_dec.py" "$dump" || { echo "CHECK FAIL $name"; fail=1; continue; }
  # caught = exit 0 AND the verdict line (a traceback or any other exit is a failure, not a catch)
  if ! python3 -I "$HERE/check_dec.py" --plant-all "$dump" > "$D/$name.plants.txt" 2>&1 || ! grep -q "^DEC PLANTS CAUGHT" "$D/$name.plants.txt"; then
    echo "PLANT NOT CAUGHT $name"; cat "$D/$name.plants.txt"; fail=1
  fi
done <<< "$CASES"
[ $fail -eq 0 ] && echo "ALL DEC GPU TESTS PASS" || echo "DEC GPU TESTS FAILED"
exit $fail
