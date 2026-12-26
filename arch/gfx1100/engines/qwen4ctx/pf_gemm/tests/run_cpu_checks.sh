#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# run_cpu_checks.sh - every CPU-side check of the pf_gemm kernels (any x86-64 Linux; no GPU).
#   1. build_pf.sh: generate, assemble (llvm-mc gfx1100), mkblob, verify gfx1100/1101/1102, register/LDS budget
#   2. pf_selftest: float64 references == llama.cpp's own dequantize_row_* (needs GGML_DIR with ggml-quants.c
#      and ggml-common.h of llama.cpp 3a4d3041), Q8_1 and grouping invariants, planted failures caught
#   3. pf_gpu compile check against the runtime's kfd.o
#   4. emu_test.py: every kernel's assembly in the CPU emulator vs the float64 references, forward and reversed
#      wave order, then with a planted mutation per kernel (must fail)
# run_cpu_checks.sh quick - the CMAX 128 kernels only: pf_gpu.c compiles against the generated pf_kernels.h, then
#   step 4 in forward order with emu_test.py --quick. Needs python3 and gcc only (no LLVM, NASM or GGML_DIR) and
#   builds in build/quick. make test-cpu runs it, so a kernel that lays out a buffer or maps workgroup ids
#   differently from its tests fails there.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
cd "$HERE"
if [ "${1:-}" = quick ]; then
  B=build/quick
  modes=("--quick")
  mkdir -p $B/src
  python3 -I gen/pfgen.py $B/src 128 > $B/gen.log
  gcc -O2 -Wall -c -I $B/src -I tests tests/pf_gpu.c -o $B/pf_gpu.o
else
  B=build
  modes=("" "--rev" "--plant --quick")
  GGML_DIR=${GGML_DIR:?set GGML_DIR to a directory with ggml-quants.c and ggml-common.h}
  NASM=${NASM:-nasm}
  bash build_pf.sh "${CMAX:-128,256,512}"
  python3 -I tests/ggml_xcheck_gen.py "$GGML_DIR/ggml-quants.c" build/ggml_xcheck.c
  gcc -O2 -std=gnu11 -w -I"$GGML_DIR" -I tests tests/pf_selftest.c tests/pf_ref.c build/ggml_xcheck.c -lm -o build/pf_selftest
  build/pf_selftest
  "$NASM" -w-reloc-rel -w-reloc-abs -f elf64 -I ../../../runtime/ ../../../runtime/kfd.asm -o build/kfd.o
  gcc -O2 -Wall -no-pie -I build/src -I tests tests/pf_gpu.c tests/pf_ref.c build/kfd.o -lm -o build/pf_gpu
fi
gcc -O2 -shared -fPIC tests/pf_ref.c -lm -o $B/libpfref.so
python3 -I -c 'import json, sys; print("\n".join(sorted(json.load(open(sys.argv[1])))))' $B/src/pf_manifest.json > $B/klist
grep -q . $B/klist || { echo "empty kernel manifest" >&2; exit 1; }
for mode in "${modes[@]}"; do
  tag=$(echo "x$mode" | tr -d ' -')
  summary=$B/emu_${tag}.txt
  expected=PASS
  if [[ $mode == --plant* ]]; then expected="PLANT CAUGHT"; fi
  read -ra flags <<< "$mode"
  xargs -P "${JOBS:-7}" -I{} sh -c '
    b=$1; log=$2; expected=$3; shift 3
    if ! python3 -I tests/emu_test.py "$b" "$b/libpfref.so" "$@" > "$log" 2>&1 ||
       ! grep -E "^$1 +$expected " "$log"; then
      echo "expected $1 $expected in $log" >&2
      cat "$log" >&2
      exit 1
    fi
  ' sh $B "$B/emu_${tag}_{}.log" "$expected" {} "${flags[@]}" < $B/klist | LC_ALL=C sort > "$summary"
  cut -d' ' -f1 "$summary" | diff -u $B/klist -
  echo "emu $mode: $(wc -l < "$summary") ok / $(wc -l < $B/klist)"
done
if [ $B = build ]; then python3 -I gen/pf_floor.py build/src > build/floor.txt; fi
echo CPU CHECKS DONE
