#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1100/tests/qwen4ctx/build_gpu_tests.sh - build the QSA kernel GPU tests (C + the runtime's kfd.asm).
# Linux x86-64. The build is CPU only; run_halo_tests.sh runs the binaries on a gfx11.0 dGPU.
# Usage: [NASM=...] [OUT=dir] build_gpu_tests.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="$(cd "$HERE/../../../.." && pwd)"
NASM="${NASM:-nasm}"
OUT="${OUT:-$HERE/../../engines/qwen4ctx/build/test}"
mkdir -p "$OUT"
"$NASM" -Wall -Werror -w-reloc-rel -w-reloc-abs -I "$PORT/arch/gfx1100/runtime/" -f elf64 "$PORT/arch/gfx1100/runtime/kfd.asm" -o "$OUT/kfd.o"
"$NASM" -Wall -Werror -w-reloc-rel-dword -f elf64 "$HERE/kfd_c.asm" -o "$OUT/kfd_c.o"
for c in "$HERE"/gpu_test_*.c; do
  [ -e "$c" ] || continue
  t=$(basename "$c" .c)
  gcc -O2 -Wall -Wextra -Werror -std=c11 -static -no-pie -I "$HERE" "$c" "$OUT/kfd_c.o" "$OUT/kfd.o" -lm -o "$OUT/$t"
  echo "built $OUT/$t"
done
echo GPU TESTS BUILD OK "$OUT"
