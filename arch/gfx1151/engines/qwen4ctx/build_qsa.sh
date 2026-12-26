#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root.

# arch/gfx1151/engines/qwen4ctx/build_qsa.sh - assemble the QSA long-context kernels (qsa_*.s, LLVM AMDGPU asm) for
# gfx1151 and pack each into a Plasm blob (64-byte descriptor, code at byte 256) with arch/gfx1151/tools/mkblob.py.
# Runs with ROCm's LLVM (/opt/rocm/llvm/bin) or any LLVM >= 20 (CPU only;
# NOLINK=1 packs from the object file where ld.lld cannot run).
# Usage: [LLVM=<bindir>] [OUT=<dir>] [NOLINK=1] build_qsa.sh [kernel.s ...]   (default: every qsa_*.s here)
# Output: $OUT/k_qsa_<name>.bin (+ .so, .dis), one summary line per kernel (code bytes, VGPRs, SGPRs, LDS).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="$(cd "$HERE/../../../.." && pwd)"
LLVM="${LLVM:-/opt/rocm/llvm/bin}"
MCPU="${MCPU:-gfx1151}"
QSA_KV_F16="${QSA_KV_F16:-0}"
MC_DEFS=()
[ "$QSA_KV_F16" = 1 ] && MC_DEFS+=(--defsym QSA_KV_F16=1)
# k_qsa_score: the gfx1201 prefill driver launches groups of up to 64 rows in one grid of column workgroups; the
# batched mode (nrows > 8 = 8-row sub-groups) is the gfx1151 prefill driver's (qsa_score.s)
[ "$MCPU" = gfx1201 ] && MC_DEFS+=(--defsym QSA_SCORE_FLAT=1)
if [ -z "${OUT:-}" ]; then
  if [ "$MCPU" = "gfx1151" ]; then
    OUT="$HERE/build"
  else
    OUT="$HERE/build-$MCPU"
  fi
fi
mkdir -p "$OUT"
SRCS=("$@")
[ ${#SRCS[@]} -gt 0 ] || SRCS=("$HERE"/qsa_*.s)
for s in "${SRCS[@]}"; do
  b=$(basename "$s" .s)          # qsa_score
  k="k_${b}"                     # k_qsa_score (symbol and blob name)
  src_s="$s"
  if [ "$MCPU" = "gfx1201" ]; then
    src_s="$OUT/${b}.gfx1201.s"
    python3 -I "$HERE/gfx12_asm.py" "$s" "$src_s"
  fi
  "$LLVM/llvm-mc" -triple=amdgcn-amd-amdhsa -mcpu="$MCPU" -mattr=+wavefrontsize32 "${MC_DEFS[@]}" -I "$HERE" -filetype=obj "$src_s" -o "$OUT/$k.o"
  if [ "${NOLINK:-0}" = 1 ]; then
    cp "$OUT/$k.o" "$OUT/$k.so"   # compile check only (no ld.lld): mkblob reads the relocatable object
  else
    "$LLVM/ld.lld" -shared "$OUT/$k.o" -o "$OUT/$k.so" 2>/dev/null || cp "$OUT/$k.o" "$OUT/$k.so"
  fi
  "$LLVM/llvm-objdump" -d --mcpu="$MCPU" "$OUT/$k.so" > "$OUT/$k.dis"
  if grep -qiE 'invalid|<unknown>' "$OUT/$k.dis"; then echo "BAD DECODE in $k" >&2; exit 1; fi
  python3 -I "$PORT/arch/gfx1151/tools/mkblob.py" "$OUT/$k.so" "$k" "$OUT/$k.bin"
  python3 -I "$HERE/../../tests/qwen4ctx/kd_check.py" "$OUT/$k.bin"
  if [ "$MCPU" = "gfx1201" ]; then
    # the rope kernels end with their frequency table (qsa_rope_tab.inc, behind s_endpgm): data for the verifier
    tab=0
    grep -q 'qsa_rope_tab\.inc' "$s" && tab=$((4 * $(grep -c '^ *\.long' "$HERE/qsa_rope_tab.inc")))
    python3 -I "$PORT/toolchain/verify/amdgpu.py" --objdump "$LLVM/llvm-objdump" --skip-desc 256 --data-tail "$tab" \
      "$OUT/$k.bin" | tail -n 1
  fi
done
# Also assemble the hosted WMMA QSA prefill attention kernels:
#   - k_qsa_attn_pf_i8.bin      (Arm 2: direct FP16 WMMA on FP16/F32 KV)
#   - k_qsa_attn_pf_f16_kv8.bin (Arm 3/6: direct FP16 WMMA on 8.5-bit affine KV8)
#   - k_qsa_attn_pf_i8_kv8.bin  (Arm 4: direct zero-requant INT8 WMMA on 8.5-bit affine KV8)
if [ $# -eq 0 ]; then
  PF_I8_SRC="k_qsa_attn_pf_i8.${MCPU}.s"
  [ "$QSA_KV_F16" = 1 ] && PF_I8_SRC="k_qsa_attn_pf_i8_kv16.${MCPU}.s"
  for asm_pair in \
    "${PF_I8_SRC}:k_qsa_attn_pf_i8" \
    "k_qsa_attn_pf_f16_kv8.${MCPU}.s:k_qsa_attn_pf_f16_kv8" \
    "k_qsa_attn_pf_i8_kv8.${MCPU}.s:k_qsa_attn_pf_i8_kv8"; do
    IFS=: read -r asm_file kname <<< "$asm_pair"
    src_s="$HERE/$asm_file"
    [ -f "$src_s" ] || { echo "missing hosted QSA asm $src_s" >&2; exit 1; }
    "$LLVM/llvm-mc" -triple=amdgcn-amd-amdhsa -mcpu="$MCPU" -mattr=+wavefrontsize32 -filetype=obj \
      "$src_s" -o "$OUT/$kname.o"
    if [ "${NOLINK:-0}" = 1 ]; then
      cp "$OUT/$kname.o" "$OUT/$kname.so"
    else
      "$LLVM/ld.lld" -shared "$OUT/$kname.o" -o "$OUT/$kname.so" 2>/dev/null || cp "$OUT/$kname.o" "$OUT/$kname.so"
    fi
    "$LLVM/llvm-objdump" -d --mcpu="$MCPU" "$OUT/$kname.so" > "$OUT/$kname.dis"
    if grep -qiE 'invalid|<unknown>' "$OUT/$kname.dis"; then echo "BAD DECODE in $kname" >&2; exit 1; fi
    python3 -I "$PORT/arch/gfx1151/tools/mkblob.py" "$OUT/$kname.so" "$kname" "$OUT/$kname.bin"
    python3 -I "$HERE/../../tests/qwen4ctx/kd_check.py" "$OUT/$kname.bin" 0x4000
    if [ "$MCPU" = "gfx1201" ]; then
      python3 -I "$PORT/toolchain/verify/amdgpu.py" --objdump "$LLVM/llvm-objdump" --skip-desc 256 \
        "$OUT/$kname.bin" | tail -n 1
    fi
  done
fi
echo QSA BUILD OK "$MCPU" "$OUT"
