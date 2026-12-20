#!/bin/bash
# arch/gfx1151/tests/qwen4ctx/run_route_scan_tests.sh - GPU tests of the prefill routing and GDN-scan kernels on a Halo,
# each bit-exact against the kernel it replaced, each with its planted failure:
#   moetopk  pf_moe_topk vs Plasm's translated k_moe_router (topk_ids, topk_w)          gpu_test_moetopk
#   moegroup pf_moe_group vs pf_gemm_moe_group_c{1024..16384} and a CPU spec           gpu_test_moegroup
#   gdnscan  --h16: pf_gdn_scan_h on f16 QKVZ rows vs pf_gdn_scan on the same values   gpu_test_gdnscan
#            as f32 (outputs, GDN state, conv state). The test's default mode compares against an older
#            pf_gdn_scan blob that is not part of the tree, so the gate runs --h16 only.
# Each test runs on its built-in size list, then again with --plant: there the test corrupts the new kernel's input
# or output itself and succeeds (exit 0, "<TEST> PLANTS CAUGHT") only if every size flags the difference.
# Needs the translated blobs (translate/build_kernels.sh; TBIN, default arch/gfx1151/build/isa/bin). Builds the
# prefill blobs (build_prefill.sh), the GPU tests, and the pf_gemm_moe_group_c8192/_c16384 references (not in
# build_pf.sh's default list) into its own directory. Holds /tmp/qwen4-gpu.lock around each GPU run (LOCK_WAIT s).
# Usage: run_route_scan_tests.sh [test-name-filter]
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="$(cd "$HERE/../../../.." && pwd)"
E="$HERE/../../engines/qwen4ctx"
TBIN="${TBIN:-$PORT/arch/gfx1151/build/isa/bin}"
LLVM="${LLVM:-/opt/rocm/llvm/bin}"
T="$E/build/test"
P="$E/build-prefill"
R="$E/build/route-ref"
F="${1:-}"
LOCK="flock -E 75 -w ${LOCK_WAIT:-3600} /tmp/qwen4-gpu.lock"
[ -f "$TBIN/k_moe_router.bin" ] || { echo "no translated blobs in $TBIN (run translate/build_kernels.sh)"; exit 1; }
{ bash "$E/build_prefill.sh" && bash "$HERE/build_gpu_tests.sh"; } > /dev/null 2>&1 || { echo BUILD FAILED; exit 1; }
# pf_gemm_moe_group references for every CMAX the test loads: the default pf_gemm build has up to c4096
mkdir -p "$R/src" "$R/bin"
cp "$E"/pf_gemm/build/bin/pf_gemm_moe_group_c{1024,2048,4096}.bin "$R/bin/" || { echo BUILD FAILED; exit 1; }
if [ ! -f "$R/bin/pf_gemm_moe_group_c16384.bin" ] || [ ! -f "$R/bin/pf_gemm_moe_group_c8192.bin" ]; then
  python3 -I "$E/pf_gemm/gen/pfgen.py" "$R/src" 8192,16384 > "$R/gen.log" || { echo BUILD FAILED; exit 1; }
  for c in 8192 16384; do
    k=pf_gemm_moe_group_c$c
    "$LLVM/llvm-mc" -triple=amdgcn-amd-amdhsa -mcpu=gfx1151 -filetype=obj "$R/src/$k.s" -o "$R/src/$k.o" \
      && python3 -I "$PORT/arch/gfx1151/tools/mkblob.py" "$R/src/$k.o" "$k" "$R/bin/$k.bin" > /dev/null \
      || { echo "BUILD FAILED ($k)"; exit 1; }
  done
fi
fail=0
# one(name, test args...): the run must pass, and the --plant run must report every plant caught
one() {
  local name=$1; shift
  [ -n "$F" ] && [[ "$name" != *"$F"* ]] && return
  local out rc
  out=$($LOCK timeout -k 5 600 "$@" 2>&1); rc=$?
  if [ $rc -eq 75 ]; then echo "LOCK TIMEOUT $name (GPU lock busy > ${LOCK_WAIT:-3600} s; not run)"; fail=1; return; fi
  if [ $rc -ne 0 ]; then echo "$out" | tail -5; echo "FAIL $name rc=$rc"; fail=1; [ $rc -eq 2 ] && echo "(rc 2: dispatch timeout?)"; return; fi
  echo "$out" | tail -1; echo "PASS $name"
  out=$($LOCK timeout -k 5 600 "$@" --plant 2>&1); rc=$?
  if [ $rc -eq 75 ]; then echo "LOCK TIMEOUT $name --plant (not run)"; fail=1
  elif [ $rc -eq 0 ] && echo "$out" | grep -q "PLANTS CAUGHT"; then echo "plants caught $name"
  else echo "$out" | grep -E "MISSED|FAILED" | head -3; echo "PLANT NOT CAUGHT $name (rc=$rc)"; fail=1; fi
}
one moetopk  "$T/gpu_test_moetopk"  "$TBIN/k_moe_router.bin" "$P/pf_moe_topk.bin"
one moegroup "$T/gpu_test_moegroup" "$R/bin" "$P/pf_moe_group.bin"
one gdnscan  "$T/gpu_test_gdnscan"  "$P/pf_gdn_scan.bin" "$P/pf_gdn_scan_h.bin" "$P/pf_conv_c.bin" --h16
[ $fail -eq 0 ] && echo "ALL ROUTE/SCAN GPU TESTS PASS" || echo "ROUTE/SCAN GPU TESTS FAILED"
exit $fail
