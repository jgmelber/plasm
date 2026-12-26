#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# run_cpu_checks.sh - every CPU-side check of the pf_gemm kernels (any x86-64 Linux; no GPU).
#   1. build_pf.sh: generate, assemble (llvm-mc gfx1151), objdump decode check, mkblob, register/LDS budget
#   2. pf_selftest: float64 references == llama.cpp's own dequantize_row_* (needs GGML_DIR with ggml-quants.c
#      and ggml-common.h of llama.cpp 3a4d3041), Q8_1 and grouping invariants, planted failures caught
#   3. pf_gpu compile check against the runtime's kfd.o
#   4. emu_test.py: every kernel's assembly in the CPU emulator vs the float64 references, forward and reversed
#      wave order, then with a planted mutation per kernel (must fail)
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
cd "$HERE"
GGML_DIR=${GGML_DIR:?set GGML_DIR to a directory with ggml-quants.c and ggml-common.h}
NASM=${NASM:-nasm}
bash build_pf.sh "${CMAX:-128,256,512,1024,2048,4096}"
python3 -I tests/ggml_xcheck_gen.py "$GGML_DIR/ggml-quants.c" build/ggml_xcheck.c
gcc -O2 -std=gnu11 -w -I"$GGML_DIR" -I tests tests/pf_selftest.c tests/pf_ref.c build/ggml_xcheck.c -lm -o build/pf_selftest
build/pf_selftest
gcc -O2 -shared -fPIC tests/pf_ref.c -lm -o build/libpfref.so
"$NASM" -w-reloc-rel -w-reloc-abs -f elf64 -I ../../../runtime/ ../../../runtime/kfd.asm -o build/kfd.o
gcc -O2 -Wall -no-pie -I build/src -I tests tests/pf_gpu.c tests/pf_ref.c build/kfd.o -lm -o build/pf_gpu
python3 -I -c 'import json; print("\n".join(sorted(json.load(open("build/src/pf_manifest.json")))))' > build/klist
# A failed emulator run (emu_test.py exits 1 on FAIL, PLANT MISSED or a crash) or any result line that is not PASS /
# PLANT CAUGHT fails the script, after every mode has run and printed its count and its failing lines.
fail=0
for mode in "" "--rev" "--plant --quick"; do
  tag=$(echo "x$mode" | tr -d ' -')
  rm -f build/emu_"${tag}"_*.log   # no result lines of an earlier run (another CMAX list)
  xargs -P "${JOBS:-7}" -I{} sh -c "python3 -I tests/emu_test.py build build/libpfref.so {} $mode > build/emu_${tag}_{}.log 2>&1 || { echo 'emu_test.py {} $mode failed: build/emu_${tag}_{}.log'; exit 1; }" < build/klist || fail=1
  cat build/emu_${tag}_*.log | grep -E 'PASS|FAIL|CAUGHT|MISSED|ERROR' | grep -v 'ALL ' | sort > build/emu_${tag}.txt
  echo "emu $mode: $(grep -cE ' (PASS|PLANT CAUGHT) ' build/emu_${tag}.txt) ok / $(wc -l < build/emu_${tag}.txt)"
  if grep -vE ' (PASS|PLANT CAUGHT) ' build/emu_${tag}.txt; then fail=1; fi
done
python3 -I gen/pf_floor.py build/src > build/floor.txt
[ $fail = 0 ] || { echo "CPU CHECKS FAILED: emulator failures above (logs: build/emu_*.log)" >&2; exit 1; }
echo CPU CHECKS DONE
