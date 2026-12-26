#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1151/tests/qwen4ctx/run_route_scan_tests.sh - GPU tests of the prefill routing and GDN-scan kernels on a Halo,
# each in a reference mode that a clean tree builds (no historical kernels), each with its planted failure:
#   moetopk  pf_moe_topk vs the native decode router k_dec_router_dedup (--dedup-ref; build_dec.sh; run_dec_tests.sh
#            proves it has k_moe_router's bits): topk_ids and topk_w bit-exact               gpu_test_moetopk
#   moegroup pf_moe_group vs the CPU slot-contract spec (ref_dir "-": einfo, tok_slot,
#            slot_tok, slot_w) at sizes up to 16384                                          gpu_test_moegroup
#   gdnscan  --h16: pf_gdn_scan_h on f16 QKVZ rows vs pf_gdn_scan on the same values as f32
#            (outputs, GDN state, conv state; pf_gdn_scan itself is checked against float64
#            by run_halo.sh harness)                                                         gpu_test_gdnscan
# The A/B modes against older or out-of-build kernels (gdnscan's pre-94dd394 scan, moegroup's pf_gemm_moe_group_c*)
# stay dev-only. Each test runs on its size list, then with --plant: the test corrupts the new kernel's input or
# output itself and succeeds (exit 0, "<TEST> PLANTS CAUGHT") only if every planted size flags the difference.
# Sizes and plants are the tests' defaults. Builds the decode and prefill blobs and the GPU tests.
# Holds /tmp/qwen4-gpu.lock around each GPU run (LOCK_WAIT s, default 3600; a run-out is LOCK TIMEOUT, not run).
# Usage: run_route_scan_tests.sh [test-name-filter]
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
E="$HERE/../../engines/qwen4ctx"
T="$E/build/test"
P="$E/build-prefill"
D="$E/build/dec"
F="${1:-}"
LOCK="flock -E 75 -w ${LOCK_WAIT:-3600} ${GPU_LOCK:-/tmp/qwen4-gpu.lock}"
. "$HERE/gpu_run.sh"   # gpu_run: GPU lock, timeout, queue-start retry; exit-code convention
{ bash "$E/build_dec.sh" && bash "$E/build_prefill.sh" && bash "$HERE/build_gpu_tests.sh"; } > /dev/null 2>&1 \
  || { echo BUILD FAILED; exit 1; }
fail=0
# one(name, "sizes", "plant sizes", test command and options...): the run on the sizes ("" = the test's own list) must
# pass; the --plant run on the plant sizes must catch every plant. Options go before sizes (the tests parse them first).
one() {
  local name=$1 sizes=$2 psizes=$3; shift 3
  [ -n "$F" ] && [[ "$name" != *"$F"* ]] && return
  local out rc
  out=$(gpu_run 600 "$@" $sizes 2>&1); rc=$?
  if [ $rc -eq 75 ]; then echo "LOCK TIMEOUT $name (GPU lock busy > ${LOCK_WAIT:-3600} s; not run)"; fail=1; return; fi
  if [ $rc -ne 0 ]; then echo "$out" | tail -5; echo "FAIL $name rc=$rc ($(gpu_rc_text $rc))"; fail=1; gpu_hung $rc && { echo "GPU hang: stop"; exit 4; }; return; fi
  echo "$out" | tail -1; echo "PASS $name"
  out=$(gpu_run 600 "$@" --plant $psizes 2>&1); rc=$?
  if [ $rc -eq 75 ]; then echo "LOCK TIMEOUT $name --plant (not run)"; fail=1
  elif [ $rc -eq 0 ] && echo "$out" | grep -q "PLANTS CAUGHT"; then echo "plants caught $name ($psizes)"
  else echo "$out" | grep -E "MISSED|FAILED" | head -3; echo "PLANT NOT CAUGHT $name (rc=$rc)"; fail=1; fi
}
one moetopk  "" "1 100 1024"   "$T/gpu_test_moetopk" "$D/k_dec_router_dedup.bin" "$P/pf_moe_topk.bin" --dedup-ref
one moegroup "" "7 1024 16384" "$T/gpu_test_moegroup" - "$P/pf_moe_group.bin"
one gdnscan  "1 2 31 32 33 1000 2048 4096" "1 2048" \
             "$T/gpu_test_gdnscan" "$P/pf_gdn_scan.bin" "$P/pf_gdn_scan_h.bin" "$P/pf_conv_c.bin" --h16
[ $fail -eq 0 ] && echo "ALL ROUTE/SCAN GPU TESTS PASS" || echo "ROUTE/SCAN GPU TESTS FAILED"
exit $fail
