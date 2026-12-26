#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1151/engines/qwen4ctx/build_q4gemv.sh - generate (gen_q4gemv.py), assemble and pack the gfx1151 decode
# Q4_0 GEMV kernel k_gemv_q4_0_b4_fast into a Plasm blob (64-byte descriptor, code at byte 256), checking that it
# fits the engine's 4 KiB kernel slot (arch/gfx1201/engines/qwen4/qwen4_consts.inc).
# CPU only, ROCm's LLVM (/opt/rocm/llvm/bin) or any LLVM >= 20.
# Usage: [LLVM=<bindir>] [OUT=<dir>] [ROWS="<rows per workgroup, K=2048> [<K=4096>]"] build_q4gemv.sh
# Output: $OUT/k_gemv_q4_0_b4_fast.bin (+ .s, .so, .dis) and .rows ("<K=2048> <K=4096>" rows per workgroup, for
# the engine's grid)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="$(cd "$HERE/../../../.." && pwd)"
LLVM="${LLVM:-/opt/rocm/llvm/bin}"
OUT="${OUT:-$HERE/build-q4gemv}"
mkdir -p "$OUT"
k=k_gemv_q4_0_b4_fast
python3 -I "$HERE/gen_q4gemv.py" "$OUT/$k.s" ${ROWS:-}
sed -n 's/.*(ROWS=\([0-9]* [0-9]*\)).*/\1/p' "$OUT/$k.s" | head -1 > "$OUT/$k.rows"   # read by tools/build_qwen4.sh (grid)
"$LLVM/llvm-mc" -triple=amdgcn-amd-amdhsa -mcpu=gfx1151 -mattr=+wavefrontsize32 -filetype=obj "$OUT/$k.s" -o "$OUT/$k.o"
if "$LLVM/ld.lld" -shared "$OUT/$k.o" -o "$OUT/$k.so" 2>/dev/null; then :; else cp "$OUT/$k.o" "$OUT/$k.so"; fi
"$LLVM/llvm-objdump" -d --mcpu=gfx1151 "$OUT/$k.so" > "$OUT/$k.dis"
if grep -qiE 'invalid|<unknown>' "$OUT/$k.dis"; then echo "BAD DECODE in $k" >&2; exit 1; fi
python3 -I "$PORT/arch/gfx1151/tools/mkblob.py" "$OUT/$k.so" "$k" "$OUT/$k.bin"
python3 -I "$PORT/arch/gfx1151/tests/qwen4ctx/kd_check.py" "$OUT/$k.bin"
n=$(stat -c %s "$OUT/$k.bin")
[ "$n" -le 4096 ] || { echo "$k.bin is $n bytes: exceeds the engine's 4 KiB kernel slot" >&2; exit 1; }
echo Q4GEMV BUILD OK "$OUT/$k.bin" "$n bytes"
