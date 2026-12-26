#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Build Plasm kernels for gfx1100, gfx1101 and gfx1102 from gfx1201 sources or native LLVM asm.
#
# usage: build_kernels.sh [-k] [-o OUT] LIST...
#        build_kernels.sh --native NAME KERNEL.s OBJ_BASE OUT.bin
#   LIST : files with lines "<engine>\t<path relative to arch/gfx1201/engines>/k_*.asm"
#          (arch/gfx1100/translate/lists/*.txt)
#   -k   : keep going after a kernel fails (census mode); exit status is still 1
#   -o   : output directory (default: $PWD/out)
#
# Per kernel (stops with the kernel name on any failure unless -k):
#   1. nasm -f bin -> gfx12 blob (64 B descriptor, pad to 256, code)
#   2. split descriptor / code
#   3. lift: llvm-mc .incbin wrapper (ELF) + llvm-objdump --mcpu=gfx1201
#   4. round trip: re-assemble the lifted text for gfx1201, bytes must equal step 1
#   5. translate to gfx11.0 text with the shared workarounds, assemble with llvm-mc --mcpu=gfx1100
#   6. pack the Plasm blob (gfx1100 descriptor + pad + code) as OUT/bin/<k>.bin
#   7. verify packed bytes, descriptor, hazards and identical decoding on all three targets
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
MCFLAGS11=(-triple=amdgcn-amd-amdhsa -mcpu=gfx1100 -mattr=+wavefrontsize32)
MCDEFS11=()
[ "${QSA_KV_F16:-0}" = 1 ] && MCDEFS11+=(--defsym QSA_KV_F16=1)

verify() {
  local base="$1" blob="$2" target dis asm="$1.s"
  local limit=() mode=()
  if [ $# = 3 ]; then
    # Native kernels can have literal data after s_endpgm. Verify those bytes as
    # data, not instructions: the QSA RoPE tables include undecodable words.
    asm="$base.native.s"
    limit=(--stop-address="$(( $(stat -c %s "$blob") - 256 - $3 ))")
    mode=(--native)
  fi
  for target in gfx1100 gfx1101 gfx1102; do
    dis="$base.$target.dis"
    if [ "$target" = gfx1100 ]; then dis="$base.dis"; fi
    "$OBJDUMP" -d --mcpu="$target" --mattr=+wavefrontsize32 "${limit[@]}" "$base.o" > "$dis" || return 1
  done
  "$PY" -I "$TOOL" verify "$base.dis" "$asm" "$blob" "$base.gfx1101.dis" "$base.gfx1102.dis" "${mode[@]}"
}

if [ "${1:-}" = --native ]; then
  [ $# = 5 ] || { echo "usage: $0 --native NAME KERNEL.s OBJ_BASE OUT.bin" >&2; exit 2; }
  name="$2" src="$3" base="$4" blob="$5"
  # Let llvm-mc expand macros and includes but retain labels, expressions and
  # descriptor directives. Require the complete unmodified object to round trip.
  "$MC" "${MCFLAGS11[@]}" "${MCDEFS11[@]}" -I "$(dirname "$src")" -filetype=obj "$src" -o "$base.raw.o"
  "$MC" "${MCFLAGS11[@]}" "${MCDEFS11[@]}" -I "$(dirname "$src")" -filetype=asm "$src" -o "$base.raw.s"
  "$MC" "${MCFLAGS11[@]}" -filetype=obj "$base.raw.s" -o "$base.rt.o"
  cmp "$base.raw.o" "$base.rt.o"
  data_bytes=$("$PY" -I "$TOOL" native "$name" "$base.raw.s" "$base.native.s" "$base.report.json")
  "$MC" "${MCFLAGS11[@]}" -filetype=obj "$base.native.s" -o "$base.o"
  # mkblob can also use a relocatable object when ld.lld is unavailable.
  if [ "${NOLINK:-0}" = 1 ]; then
    cp "$base.o" "$base.so"
  elif ! "$LLVM/ld.lld" -shared "$base.o" -o "$base.so"; then
    [ "${NOLINK:-0}" = auto ] || exit 1
    cp "$base.o" "$base.so"
  fi
  "$PY" -I "${MKBLOB:-$HERE/../tools/mkblob.py}" "$base.so" "$name" "$base.tmp.bin"
  verify "$base" "$base.tmp.bin" "$data_bytes"
  mv "$base.tmp.bin" "$blob"
  exit 0
fi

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
OUT="$(cd "$OUT" && pwd)"
KROOT="$PORT/arch/gfx1201/engines"
MCFLAGS12=(-triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -mattr=+wavefrontsize32)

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
        "$w/k.gfx11.s" "$w/report.json" &&
    step=assemble11 && "$MC" "${MCFLAGS11[@]}" -filetype=obj "$w/k.gfx11.s" -o "$w/k.gfx11.o" &&
    "$PY" -I "$TOOL" elftext "$w/k.gfx11.o" "$w/k.gfx11.code" &&
    step=pack && "$PY" -I "$TOOL" pack "$w/k.gfx11.code" "$w/k.desc.json" "$w/report.json" "$w/k.bin" &&
    step=verify11 && verify "$w/k.gfx11" "$w/k.bin" &&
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
