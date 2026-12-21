#!/bin/bash
# build_pf.sh - generate, assemble, link and pack the qwen4 prefill kernels (pf_*) for gfx1151.
# CPU only (llvm-mc, ld.lld, llvm-objdump, python3); any x86-64 Linux with LLVM >= 20.
# Usage: build_pf.sh [CMAX list, default 128,256,512,1024,2048,4096]
# Env: LLVM (dir with llvm-mc, ld.lld, llvm-objdump), MKBLOB (arch/gfx1151/tools/mkblob.py)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
LLVM=${LLVM:-/opt/rocm/llvm/bin}
MKBLOB=${MKBLOB:-$HERE/../../../tools/mkblob.py}
CM=${1:-128,256,512,1024,2048,4096}
OUT=$HERE/build
mkdir -p "$OUT/src" "$OUT/obj" "$OUT/bin"
python3 -I "$HERE/gen/pfgen.py" "$OUT/src" "$CM" > "$OUT/gen.log"
# pf_abi.inc (the host path's constants, build_qwen4.sh copies it) is committed: at the default CMAX list it must
# equal the generator's output (a stale copy, or a stray PF_* environment variable, fails here)
if [ "$CM" = "128,256,512,1024,2048,4096" ]; then
  cmp -s "$OUT/src/pf_abi.inc" "$HERE/pf_abi.inc" || { echo "pf_abi.inc differs from gen/pfgen.py output (regenerate and commit it)" >&2; exit 1; }
fi
n=0
for s in "$OUT"/src/*.s; do
  k=$(basename "$s" .s)
  "$LLVM/llvm-mc" -triple=amdgcn-amd-amdhsa -mcpu=gfx1151 -filetype=obj "$s" -o "$OUT/obj/$k.o"
  # ld.lld when it runs; some LLVM 20 builds of ld.lld lack libxml2.so.2, and mkblob reads the
  # relocatable object the same way (it rewrites the descriptor's entry offset itself)
  if "$LLVM/ld.lld" -shared "$OUT/obj/$k.o" -o "$OUT/obj/$k.so" 2>/dev/null; then :; else cp "$OUT/obj/$k.o" "$OUT/obj/$k.so"; fi
  "$LLVM/llvm-objdump" -d --mcpu=gfx1151 "$OUT/obj/$k.so" > "$OUT/obj/$k.dis"
  if grep -qiE 'invalid|<unknown>' "$OUT/obj/$k.dis"; then echo "BAD DECODE in $k" >&2; exit 1; fi
  python3 -I "$MKBLOB" "$OUT/obj/$k.so" "$k" "$OUT/bin/$k.bin" >> "$OUT/blobs.log"
  n=$((n + 1))
done
python3 -I "$HERE/gen/pfcheck.py" "$OUT" | tee "$OUT/budget.txt"
echo "BUILD OK: $n kernels"
