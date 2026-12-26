#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1151/tests/qwen4ctx/link_check.sh - CPU-only build check (no GPU, any x86-64 Linux): assemble
# the prefill kernels, then assemble and link the gfx1151 qwen4 engine in eleven configurations (per-token and
# chunked prefill, serve build (PF_C 2048, PF_MOE_C 8192), PF_MOE_C = PF_C 2048, PF_C 128/256/1024/4096, GEMV fallback, translated decode kernels only, without the LM-head
# screen). Plasm's translated k_*.bin blobs are
# zero-filled placeholders here (arch/gfx1151/translate/build_kernels.sh makes the real ones), so the binaries link but
# must not be run.
#   NASM=<nasm>  LLVM=<llvm bin dir>  W=<work dir>
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="$(cd "$HERE/../../../.." && pwd)"
W="${W:-$PORT/arch/gfx1151/build/link-check}"
NASM="${NASM:-nasm}"
LLVM="${LLVM:-/opt/rocm/llvm/bin}"
mkdir -p "$W/placeholder-kbin"
KERNELS=$(sed -n '/^KERNELS :=/,/^KERNEL_BINS/p' "$PORT/arch/gfx1201/engines/qwen4/Makefile" | grep -o 'k_[a-z0-9_]*')
# 512 B, as build_qwen4.sh's PLACEHOLDER=1: the smallest shared code slots are 1 KiB (KSLOT_CHECK in main.asm)
for k in $KERNELS; do head -c 512 /dev/zero > "$W/placeholder-kbin/$k.bin"; done
LLVM="$LLVM" "$PORT/arch/gfx1151/engines/qwen4ctx/build_qsa.sh" | tail -1   # F32 QSA kernels -> qwen4ctx/build
QSA_KV_F16=1 OUT="$PORT/arch/gfx1151/engines/qwen4ctx/build-f16" LLVM="$LLVM" "$PORT/arch/gfx1151/engines/qwen4ctx/build_qsa.sh" | tail -1   # KV16 QSA kernels -> qwen4ctx/build-f16
LLVM="$LLVM" "$PORT/arch/gfx1151/engines/qwen4ctx/build_dec.sh" | tail -1   # decode small kernels -> qwen4ctx/build/dec
LLVM="$LLVM" "$PORT/arch/gfx1151/engines/qwen4ctx/build_lmh.sh" | tail -1   # LM-head screen kernels -> qwen4ctx/build
OUT="$W/pf-build" LLVM="$LLVM" "$PORT/arch/gfx1151/engines/qwen4ctx/build_prefill.sh"
LLVM="$LLVM" "$PORT/arch/gfx1151/engines/qwen4ctx/pf_gemm/build_pf.sh" | tail -1   # pf_gemm kernels -> pf_gemm/build/bin
LLVM="$LLVM" bash "$PORT/arch/gfx1151/engines/qwen4ctx/build_q4gemv.sh" | tail -1   # decode Q4_0 GEMV -> qwen4ctx/build-q4gemv
LLVM="$LLVM" bash "$PORT/arch/gfx1151/engines/qwen4ctx/gemv/build_gemv.sh" | tail -1   # decode BF16 / Q8 GEMVs -> qwen4ctx/gemv/build
for cfg in "PF=0 SERVE=0" "PF=1 SERVE=0" "PF=1 SERVE=1" "PF=1 SERVE=1 PF_MOE_C=2048" "PF=1 PF_C=1024" "PF=1 PF_C=4096" "PF=1 PF_C=256" "PF=1 PF_C=128" "PF=1 PF_GEMV=1 PF_C=1024" \
           "PF=1 SERVE=1 DEC=0" "PF=1 SERVE=1 LMH=0"; do
  echo "== $cfg"
  env $cfg B="$W/b" NASM="$NASM" KBIN="$W/placeholder-kbin" PF_KBIN="$W/pf-build" \
    bash "$PORT/arch/gfx1151/tools/build_qwen4.sh" | tail -2
  size "$W/b/qwen4/build/qwen4_kfd"
done
echo "LINK CHECK OK"
