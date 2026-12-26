#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1100/engines/qwen4ctx/build_qsa.sh - assemble the QSA long-context kernels (qsa_*.s, LLVM AMDGPU asm) for
# gfx11.0 and verify each Plasm blob (64-byte descriptor, code at byte 256) on gfx1100/1101/1102.
# Runs with ROCm's LLVM (/opt/rocm/llvm/bin) or any LLVM >= 20 (CPU only;
# NOLINK=1 packs from the object file where ld.lld cannot run).
# Usage: [LLVM=<bindir>] [OUT=<dir>] [NOLINK=1] build_qsa.sh [kernel.s ...]   (default: every qsa_*.s here)
# Output: $OUT/k_qsa_<name>.bin (+ .so, .dis), one summary line per kernel (code bytes, VGPRs, SGPRs, LDS).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
QSA_KV_F16="${QSA_KV_F16:-0}"
if [ -z "${OUT:-}" ]; then
  if [ "$QSA_KV_F16" = 1 ]; then
    OUT="$HERE/build-f16"
  else
    OUT="$HERE/build"
  fi
fi
mkdir -p "$OUT"
SRCS=("$@")
[ ${#SRCS[@]} -gt 0 ] || SRCS=("$HERE"/qsa_*.s)
for s in "${SRCS[@]}"; do
  b=$(basename "$s" .s)          # qsa_score
  k="k_${b}"                     # k_qsa_score (symbol and blob name)
  QSA_KV_F16="$QSA_KV_F16" bash "$HERE/../../translate/build_kernels.sh" --native "$k" "$s" "$OUT/$k" "$OUT/$k.bin"
  python3 -I "$HERE/../../tests/qwen4ctx/kd_check.py" "$OUT/$k.bin"
done
echo QSA BUILD OK "$OUT"
