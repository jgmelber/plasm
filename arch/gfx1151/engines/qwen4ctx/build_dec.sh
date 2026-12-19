#!/bin/bash
# arch/gfx1151/engines/qwen4ctx/build_dec.sh - assemble the decode small kernels (dec_*.s, LLVM AMDGPU asm) for
# gfx1151 and pack each into a Plasm blob (64-byte descriptor, code at byte 256) with arch/gfx1151/tools/mkblob.py.
# Runs with ROCm's LLVM (/opt/rocm/llvm/bin) or any LLVM >= 20 (CPU only;
# NOLINK=1 packs from the object file where ld.lld cannot run).
# Usage: [LLVM=<bindir>] [OUT=<dir>] [NOLINK=1] build_dec.sh [kernel.s ...]   (default: every dec_*.s here)
# Output: $OUT/k_dec_<name>.bin (+ .so, .dis), one summary line per kernel (code bytes, VGPRs, SGPRs, LDS).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="$(cd "$HERE/../../../.." && pwd)"
LLVM="${LLVM:-/opt/rocm/llvm/bin}"
OUT="${OUT:-$HERE/build/dec}"
mkdir -p "$OUT"
SRCS=("$@")
[ ${#SRCS[@]} -gt 0 ] || SRCS=("$HERE"/dec_*.s)
for s in "${SRCS[@]}"; do
  b=$(basename "$s" .s)          # dec_router_dedup
  k="k_${b}"                     # k_dec_router_dedup (symbol and blob name)
  "$LLVM/llvm-mc" -triple=amdgcn-amd-amdhsa -mcpu=gfx1151 -mattr=+wavefrontsize32 -I "$HERE" -filetype=obj "$s" -o "$OUT/$k.o"
  if [ "${NOLINK:-0}" = 1 ]; then
    cp "$OUT/$k.o" "$OUT/$k.so"   # compile check only (no ld.lld): mkblob reads the relocatable object
  else
    "$LLVM/ld.lld" -shared "$OUT/$k.o" -o "$OUT/$k.so"
  fi
  "$LLVM/llvm-objdump" -d --mcpu=gfx1151 "$OUT/$k.so" > "$OUT/$k.dis"
  if grep -qiE 'invalid|<unknown>' "$OUT/$k.dis"; then echo "BAD DECODE in $k" >&2; exit 1; fi
  python3 -I "$PORT/arch/gfx1151/tools/mkblob.py" "$OUT/$k.so" "$k" "$OUT/$k.bin"
  python3 -I "$HERE/../../tests/qwen4ctx/kd_check.py" "$OUT/$k.bin"
done
echo DEC BUILD OK "$OUT"
