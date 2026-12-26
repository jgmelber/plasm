#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1151/engines/qwen4ctx/gemv/build_gemv.sh - generate (gen_*.py -> gemv_*.s, LLVM AMDGPU asm) and assemble
# the gfx1151 dense GEMV kernels and pack each into a Plasm blob with arch/gfx1151/tools/mkblob.py. They keep the
# kernarg ABI and launch of the Plasm kernels they replace (k_gemv_*.bin); build_qwen4.sh copies them over the
# translated ones.
# CPU only. Usage: [LLVM=<bindir>] [OUT=<dir>] [NOLINK=1] [TEST=1] build_gemv.sh
#   TEST=1 also builds tests/gemv_gpu (the GPU harness, linked with the runtime's kfd.asm).
# Output: $OUT/k_gemv_*.bin (+ .so, .dis).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="$(cd "$HERE/../../../../.." && pwd)"
LLVM="${LLVM:-/opt/rocm/llvm/bin}"
NASM="${NASM:-nasm}"
OUT="${OUT:-$HERE/build}"
mkdir -p "$OUT/src"
shopt -s nullglob
for g in "$HERE"/gen_*.py; do
  python3 -I "$g" > "$OUT/src/gemv_$(basename "$g" .py | sed 's/^gen_//').s"
done
for s in "$OUT"/src/gemv_*.s "$HERE"/gemv_*.s; do
  k="k_$(basename "$s" .s)"      # gen_bf16.py -> gemv_bf16.s -> k_gemv_bf16 (symbol and blob name)
  "$LLVM/llvm-mc" -triple=amdgcn-amd-amdhsa -mcpu=gfx1151 -mattr=+wavefrontsize32 -I "$HERE" -filetype=obj "$s" -o "$OUT/$k.o"
  if [ "${NOLINK:-0}" = 1 ]; then cp "$OUT/$k.o" "$OUT/$k.so"; else "$LLVM/ld.lld" -shared "$OUT/$k.o" -o "$OUT/$k.so"; fi
  "$LLVM/llvm-objdump" -d --mcpu=gfx1151 "$OUT/$k.so" > "$OUT/$k.dis"
  if grep -qiE 'invalid|<unknown>' "$OUT/$k.dis"; then echo "BAD DECODE in $k" >&2; exit 1; fi
  python3 -I "$PORT/arch/gfx1151/tools/mkblob.py" "$OUT/$k.so" "$k" "$OUT/$k.bin"
  python3 -I "$PORT/arch/gfx1151/tests/qwen4ctx/kd_check.py" "$OUT/$k.bin"
done
if [ "${TEST:-0}" = 1 ]; then
  "$NASM" -Wall -Werror -w-reloc-rel -w-reloc-abs -I "$PORT/arch/gfx1151/runtime/" -f elf64 \
    "$PORT/arch/gfx1151/runtime/kfd.asm" -o "$OUT/kfd.o"
  gcc -O2 -Wall -Wextra -Werror -std=c11 -no-pie -Wl,-z,noexecstack "$HERE/tests/gemv_gpu.c" "$OUT/kfd.o" -lm -o "$OUT/gemv_gpu"
  echo "built $OUT/gemv_gpu"
fi
echo GEMV BUILD OK "$OUT"
