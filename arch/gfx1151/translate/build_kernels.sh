#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Build Plasm kernels for gfx1151 from the unchanged gfx1201 sources.
#
# usage: build_kernels.sh [-k] [-o OUT] LIST...
#   LIST : files with lines "<engine>\t<path relative to arch/gfx1201/engines>/k_*.asm"
#          (arch/gfx1151/translate/lists/*.txt)
#   -k   : keep going after a kernel fails (census mode); exit status is still 1
#   -o   : output directory (default: $PWD/out)
#
# Per kernel (stops with the kernel name on any failure unless -k):
#   1. nasm -f bin -> gfx12 blob (64 B descriptor, pad to 256, code)
#   2. split descriptor / code
#   3. lift: llvm-mc .incbin wrapper (ELF) + llvm-objdump --mcpu=gfx1201
#   4. round trip: re-assemble the lifted text for gfx1201, bytes must equal step 1
#   5. translate to gfx11.5 text, assemble with llvm-mc --mcpu=gfx1151
#   6. pack the Plasm blob (gfx1151 descriptor + pad + code) as OUT/bin/<k>.bin
#   7. llvm-objdump --mcpu=gfx1151 of the result: no unknown words, same mnemonic sequence
#
# Linux x86-64. CPU tools only (nasm, ROCm LLVM >= 20, python3): no GPU dispatch, nothing opens /dev/kfd.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="${PORT:-$(cd "$HERE/../../.." && pwd)}"             # repo root (has arch/ and toolchain/)
NASM="${NASM:-nasm}"
LLVM="${LLVM:-/opt/rocm/llvm/bin}"
PY="${PY:-python3}"
MC="$LLVM/llvm-mc"
OBJDUMP="$LLVM/llvm-objdump"
TOOL="$HERE/plasm_isa.py"
OUT="$PWD/out"
KEEP=0

while getopts "ko:" opt; do
  case $opt in
    k) KEEP=1 ;;
    o) OUT="$OPTARG" ;;
    *) echo "usage: $0 [-k] [-o OUT] LIST..." >&2; exit 2 ;;
  esac
done
shift $((OPTIND - 1))
[ $# -ge 1 ] || { echo "usage: $0 [-k] [-o OUT] LIST..." >&2; exit 2; }

for t in "$NASM" "$MC" "$OBJDUMP"; do
  command -v "$t" >/dev/null || { echo "FAIL tool: $t not found" >&2; exit 1; }
done
mkdir -p "$OUT/bin" "$OUT/work"
OUT="$(cd "$OUT" && pwd)"    # build_one runs nasm from the engine dir, so OUT must be absolute
KROOT="$PORT/arch/gfx1201/engines"
MCFLAGS12=(-triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -mattr=+wavefrontsize32)
MCFLAGS11=(-triple=amdgcn-amd-amdhsa -mcpu=gfx1151 -mattr=+wavefrontsize32)

ALLOW=""
[ "$KEEP" = 1 ] && ALLOW=--allow-rewrite
fail_count=0
ok_count=0
STATUS="$OUT/status.tsv"
: > "$STATUS"

build_one() {
  local engine="$1" rel="$2"
  local k sub edir w
  k="$(basename "$rel" .asm)"
  sub="$(basename "$(dirname "$rel")")"          # kernels | q4_kernels | q4_extra
  edir="$KROOT/$(dirname "$(dirname "$rel")")"   # engine dir (cwd for nasm, as in the Makefiles)
  w="$OUT/work/$engine/$k"
  mkdir -p "$w"
  local step=nasm
  {
    (cd "$edir" && "$NASM" -Wall -Werror -I "$sub" -I "$PORT/toolchain/isa/" -f bin "$sub/$k.asm" -o "$w/k.gfx12.bin") &&
    step="split" && "$PY" -I "$TOOL" split "$w/k.gfx12.bin" "$w/k.code" "$w/k.desc.json" &&
    step=lift && printf '.text\n.p2align 8\nplasm_kernel:\n.incbin "%s"\n' "$w/k.code" > "$w/k.wrap.s" &&
    "$MC" "${MCFLAGS12[@]}" -filetype=obj "$w/k.wrap.s" -o "$w/k.wrap.o" &&
    "$OBJDUMP" -d --mcpu=gfx1201 --mattr=+wavefrontsize32 "$w/k.wrap.o" > "$w/k.gfx12.dis" &&
    step=roundtrip && "$PY" -I "$TOOL" rtsrc "$w/k.gfx12.dis" "$w/k.desc.json" "$w/k.rt.s" &&
    "$MC" "${MCFLAGS12[@]}" -filetype=obj "$w/k.rt.s" -o "$w/k.rt.o" &&
    "$PY" -I "$TOOL" elftext "$w/k.rt.o" "$w/k.rt.code" &&
    "$PY" -I "$TOOL" cmp "$w/k.code" "$w/k.rt.code" "$w/k.gfx12.dis" &&
    step=translate && "$PY" -I "$TOOL" translate "$engine/$k" "$w/k.gfx12.dis" "$w/k.desc.json" \
        "$w/k.gfx11.s" "$w/report.json" $ALLOW &&
    step=rewrite-check && ! grep -q 'HAND-REWRITE' "$w/k.gfx11.s" &&
    step=assemble11 && "$MC" "${MCFLAGS11[@]}" -filetype=obj "$w/k.gfx11.s" -o "$w/k.gfx11.o" &&
    "$PY" -I "$TOOL" elftext "$w/k.gfx11.o" "$w/k.gfx11.code" &&
    step=pack && "$PY" -I "$TOOL" pack "$w/k.gfx11.code" "$w/k.desc.json" "$w/report.json" "$w/k.bin" &&
    step=verify11 && "$OBJDUMP" -d --mcpu=gfx1151 --mattr=+wavefrontsize32 "$w/k.gfx11.o" > "$w/k.gfx11.dis" &&
    "$PY" -I "$TOOL" verify "$w/k.gfx11.dis" "$w/k.gfx11.s" "$(stat -c %s "$w/k.gfx11.code")" &&
    cp "$w/k.bin" "$OUT/bin/$k.bin"
  } > "$w/log.txt" 2>&1
  local rc=$?
  # Census cross-check (never fails the build): nasm_lite.py must reproduce NASM's bytes,
  # so the offline census (census_src.py) describes the same code.
  local cc=-
  if [ -f "$w/k.gfx12.bin" ]; then
    if (cd "$edir" && "$PY" -I "$HERE/nasm_lite.py" "$sub/$k.asm" "$sub:$PORT/toolchain/isa" --bin "$w/k.lite.bin") >> "$w/log.txt" 2>&1 &&
       cmp -s "$w/k.lite.bin" "$w/k.gfx12.bin"; then cc=census-bytes-equal; else cc=census-bytes-DIFFER; fi
  fi
  if [ $rc -ne 0 ]; then
    printf '%s\t%s\tFAIL\t%s\t%s\n' "$engine" "$k" "$step" "$(grep -m1 -E 'FAIL|error' "$w/log.txt" | tr '\t' ' ' | cut -c1-300)" >> "$STATUS"
    echo "FAIL $engine/$k at $step: $(grep -m1 -E 'FAIL|error' "$w/log.txt" | cut -c1-300)" >&2
    return 1
  fi
  printf '%s\t%s\tOK\t-\t%s\n' "$engine" "$k" "$cc" >> "$STATUS"
  return 0
}

for list in "$@"; do
  while IFS=$'\t' read -r engine rel; do
    [ -n "$engine" ] || continue
    case "$engine" in \#*) continue ;; esac
    if build_one "$engine" "$rel"; then
      ok_count=$((ok_count + 1))
    else
      fail_count=$((fail_count + 1))
      [ "$KEEP" = 1 ] || { echo "stopped at $engine/$(basename "$rel" .asm)" >&2; exit 1; }
    fi
  done < "$list"
done
echo "built $ok_count, failed $fail_count -> $OUT/bin ($OUT/status.tsv)"
[ "$fail_count" = 0 ]
