#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# build_pf.sh - generate, assemble, link and pack the qwen4 prefill kernels (pf_*) for gfx1151.
# CPU only (llvm-mc, ld.lld, llvm-objdump, python3); any x86-64 Linux with LLVM >= 20.
# Usage: build_pf.sh [CMAX list, default 128,256,512,1024,2048,4096] [pfgen.py experiment flags: --shx-tm=N,
#        --gm-sweep=a,b; the generator reads no environment variables]
# Env: LLVM (dir with llvm-mc, ld.lld, llvm-objdump), MKBLOB (arch/gfx1151/tools/mkblob.py),
#      MCPU (gfx1151; gfx1201 builds that target's kernel set, pfgen.py --arch: CMAX list default 128,256,512)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PORT=${PORT:-$(cd "$HERE/../../../../.." && pwd)}
LLVM=${LLVM:-/opt/rocm/llvm/bin}
MCPU=${MCPU:-gfx1151}
MKBLOB=${MKBLOB:-$HERE/../../../tools/mkblob.py}
if [ "$MCPU" = "gfx1151" ]; then CM=${1:-128,256,512,1024,2048,4096}; else CM=${1:-128,256,512}; fi
if [ -z "${OUT:-}" ]; then
  if [ "$MCPU" = "gfx1151" ]; then
    OUT="$HERE/build"
  else
    OUT="$HERE/build-$MCPU"
  fi
fi
mkdir -p "$OUT/src" "$OUT/obj" "$OUT/bin"
if [ "$MCPU" = "gfx1151" ]; then
  python3 -I "$HERE/gen/pfgen.py" "$OUT/src" "$CM" "${@:2}" > "$OUT/gen.log"
  # pf_abi.inc (the host path's constants, build_qwen4.sh copies it) is committed: at the default CMAX list and with no
  # generator flags it must equal the generator's output (a stale copy fails here)
  if [ "$CM" = "128,256,512,1024,2048,4096" ] && [ $# -le 1 ]; then
    cmp -s "$OUT/src/pf_abi.inc" "$HERE/pf_abi.inc" || { echo "pf_abi.inc differs from gen/pfgen.py output (regenerate and commit it)" >&2; exit 1; }
  fi
else
  python3 -I "$HERE/gen/pfgen.py" --arch "$MCPU" "$OUT/src" "$CM" > "$OUT/gen.log"
fi
n=0
for s in "$OUT"/src/*.s; do
  k=$(basename "$s" .s)
  "$LLVM/llvm-mc" -triple=amdgcn-amd-amdhsa -mcpu="$MCPU" -filetype=obj "$s" -o "$OUT/obj/$k.o"
  # ld.lld when it runs; some LLVM 20 builds of ld.lld lack libxml2.so.2, and mkblob reads the
  # relocatable object the same way (it rewrites the descriptor's entry offset itself)
  if "$LLVM/ld.lld" -shared "$OUT/obj/$k.o" -o "$OUT/obj/$k.so" 2>/dev/null; then :; else cp "$OUT/obj/$k.o" "$OUT/obj/$k.so"; fi
  "$LLVM/llvm-objdump" -d --mcpu="$MCPU" "$OUT/obj/$k.so" > "$OUT/obj/$k.dis"
  if grep -qiE 'invalid|<unknown>' "$OUT/obj/$k.dis"; then echo "BAD DECODE in $k" >&2; exit 1; fi
  python3 -I "$MKBLOB" "$OUT/obj/$k.so" "$k" "$OUT/bin/$k.bin" >> "$OUT/blobs.log"
  if [ "$MCPU" = "gfx1201" ]; then
    python3 -I "$PORT/toolchain/verify/amdgpu.py" --objdump "$LLVM/llvm-objdump" --skip-desc 256 "$OUT/bin/$k.bin" | tail -n 1 >> "$OUT/verify.log"
  fi
  n=$((n + 1))
done
python3 -I "$HERE/gen/pfcheck.py" "$OUT" | tee "$OUT/budget.txt"
echo "BUILD OK ($MCPU): $n kernels"
