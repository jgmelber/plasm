#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1151/tests/qwen4ctx/build_gpu_tests.sh - build the QSA and LM-head kernel GPU tests (C + the runtime's
# kfd.asm + the engine's LM-head screen builder).
# Linux x86-64. Off the Strix Halo it is a compile and link check; the binaries run on gfx1151 (run_halo_tests.sh).
# Usage: [NASM=...] [OUT=dir] build_gpu_tests.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="$(cd "$HERE/../../../.." && pwd)"
NASM="${NASM:-nasm}"
OUT="${OUT:-$HERE/../../engines/qwen4ctx/build/test}"
mkdir -p "$OUT"
"$NASM" -Wall -Werror -w-reloc-rel -w-reloc-abs -I "$PORT/arch/gfx1151/runtime/" -f elf64 "$PORT/arch/gfx1151/runtime/kfd.asm" -o "$OUT/kfd.o"
"$NASM" -Wall -Werror -w-reloc-rel-dword -f elf64 "$HERE/kfd_c.asm" -o "$OUT/kfd_c.o"
"$NASM" -Wall -Werror -w-reloc-rel-dword -I "$PORT/arch/gfx1201/engines/qwen4/" -f elf64 "$HERE/lmh_screen_c.asm" -o "$OUT/lmh_screen_c.o"
for c in "$HERE"/gpu_test_*.c; do
  [ -e "$c" ] || continue
  t=$(basename "$c" .c)
  gcc -O2 -Wall -Wextra -Werror -std=c11 -static -no-pie -I "$HERE" "$c" "$OUT/kfd_c.o" "$OUT/kfd.o" "$OUT/lmh_screen_c.o" -lm -o "$OUT/$t"
  echo "built $OUT/$t"
done
echo GPU TESTS BUILD OK "$OUT"
