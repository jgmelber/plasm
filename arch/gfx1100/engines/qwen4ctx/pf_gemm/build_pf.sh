#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# build_pf.sh - generate, assemble and verify the qwen4 prefill kernels (pf_*) for gfx11.0.
# CPU only (llvm-mc, ld.lld, llvm-objdump, python3); any x86-64 Linux with LLVM >= 20.
# Usage: build_pf.sh [CMAX list, default 128,256,512]
# Env: LLVM (dir with llvm-mc, ld.lld, llvm-objdump), MKBLOB (arch/gfx1100/tools/mkblob.py)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CM=${1:-128,256,512}
OUT=$HERE/build
mkdir -p "$OUT/src" "$OUT/obj" "$OUT/bin"
python3 -I "$HERE/gen/pfgen.py" "$OUT/src" "$CM" > "$OUT/gen.log"
: > "$OUT/blobs.log"
n=0
for s in "$OUT"/src/*.s; do
  k=$(basename "$s" .s)
  NOLINK=${NOLINK:-auto} bash "$HERE/../../../translate/build_kernels.sh" --native "$k" "$s" \
      "$OUT/obj/$k" "$OUT/bin/$k.bin" >> "$OUT/blobs.log"
  n=$((n + 1))
done
python3 -I "$HERE/gen/pfcheck.py" "$OUT" | tee "$OUT/budget.txt"
echo "BUILD OK: $n kernels"
