#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1100/tests/p1/build.sh - build the P1 test (CPU only; run it with run.sh on gfx11.0).
# Needs: AMD LLVM (llvm-mc, ld.lld, llvm-objdump; /opt/rocm/llvm/bin), nasm 2.16, GNU ld, python3.
# The caller holds the lock: flock /tmp/qwen4-gpu.lock ./build.sh
set -euo pipefail
NASM=${NASM:-nasm}
cd "$(dirname "$0")"
mkdir -p build
for k in k_smoke k_add1; do
  bash ../../translate/build_kernels.sh --native "$k" "$k.s" "build/$k" "build/$k.bin"
done
"$NASM" -Wall -Werror -w-reloc-rel -w-reloc-abs -I ../../runtime/ -f elf64 ../../runtime/kfd.asm -o build/kfd.o
"$NASM" -Wall -Werror -w-reloc-rel -w-reloc-abs -I ../../runtime/ -f elf64 p1_smoke.asm -o build/p1_smoke.o
ld -static -nostdlib -z noexecstack -o build/p1_smoke build/p1_smoke.o build/kfd.o
if readelf -lW build/p1_smoke | grep -q INTERP; then echo "not static" >&2; exit 1; fi
# Known-good comparison through ROCr (links libhsa-runtime64; the shim itself does not)
gcc -O1 -Wall -I/opt/rocm/include hsa_ref.c -L/opt/rocm/lib -lhsa-runtime64 -Wl,-rpath,/opt/rocm/lib -o build/hsa_ref
sha256sum build/k_smoke.bin build/k_add1.bin build/p1_smoke
echo BUILD OK
