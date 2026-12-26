#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1151/tests/ctx/gfx1100_ident.sh [base-rev] - CPU-only check that the gfx1151 work leaves upstream's gfx1100
# (RDNA3) qwen4 engine byte-identical. gfx1100 has no engine sources of its own: arch/gfx1100/tools/build_qwen4.sh
# builds the shared arch/gfx1201/engines/qwen4 sources (main.asm, prefill_qwen4.asm, ...) with its runtime and
# kernels. This builds that engine twice, in three configurations (PF=0, SERVE=1, PF=1 SERVE=1), from one gfx1100
# tree (arch/gfx1100 etc. of G1100_REV, default base-rev) with arch/gfx1201/{engines/qwen4,runtime} taken
# from (a) this working tree and (b) base-rev (default BASE or origin/main), and compares the sha256 of every
# build output. Kernel blobs are zero-filled placeholders (PLACEHOLDER=1, and for the PF=1 prefill blobs), so
# only the engine's own code and data are compared; nothing here runs on a GPU.
# The gfx1151 chunked prefill lives in arch/gfx1151/engines/qwen4/prefill_qwen4.{asm,inc} (an overlay that
# arch/gfx1151/tools/build_qwen4.sh copies over the shared files), so the shared copies stay upstream's.
# Env: WORK (default arch/gfx1151/build), G1100_REV (rev holding arch/gfx1100; without one: "GFX1100 IDENT SKIP",
#      exit 0), PLANT=1 (self-test: plant a one-byte change in the shared main.asm, the check must fail), nasm on PATH.
# Exit 0 when every output is identical (or skipped), 1 otherwise.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="$(cd "$HERE/../../../.." && pwd)"
WORK=${WORK:-$PORT/arch/gfx1151/build}
BASE=${1:-${BASE:-origin/main}}
G1100_REV=${G1100_REV:-$BASE}
O=$WORK/gfx1100-ident; rm -rf "$O"; mkdir -p "$O"
if ! git -C "$PORT" cat-file -e "$G1100_REV:arch/gfx1100/tools/build_qwen4.sh" 2>/dev/null; then
  echo "GFX1100 IDENT SKIP: no arch/gfx1100 at $G1100_REV (set G1100_REV to a revision that has it)"; exit 0
fi
git -C "$PORT" cat-file -e "$BASE:arch/gfx1201/engines/qwen4/main.asm" 2>/dev/null \
  || { echo "GFX1100 IDENT FAIL: no tree for $BASE"; exit 1; }
# one source tree per side: the gfx1100 rev, then the shared engine and runtime dirs of that side
for t in head base; do
  mkdir -p "$O/$t-src"
  git -C "$PORT" archive "$G1100_REV" | tar -x -C "$O/$t-src"
  rm -rf "$O/$t-src/arch/gfx1201/engines/qwen4" "$O/$t-src/arch/gfx1201/runtime"
done
git -C "$PORT" archive "$BASE" arch/gfx1201/engines/qwen4 arch/gfx1201/runtime | tar -x -C "$O/base-src"
rsync -a --exclude 'build/' "$PORT/arch/gfx1201/engines/qwen4" "$O/head-src/arch/gfx1201/engines/"
rsync -a --exclude 'build/' "$PORT/arch/gfx1201/runtime" "$O/head-src/arch/gfx1201/"
[ "${PLANT:-0}" = 1 ] && printf '\nsection .data\n    db 0x5a\n' >> "$O/head-src/arch/gfx1201/engines/qwen4/main.asm"
# placeholder prefill blobs: whatever names the gfx1100 build asks for ("missing ... kernel <f> in <dir>")
PFB=$O/pf-placeholder; mkdir -p "$PFB"
fail=0
for cfg in "PF=0 SERVE=0" "SERVE=1" "PF=1 SERVE=1"; do
  tag=$(echo "$cfg" | tr ' =' '__')
  for t in head base; do
    for try in $(seq 1 64); do
      env $cfg PLACEHOLDER=1 PORT="$O/$t-src" WORK="$O/$t-w" B="$O/$t-$tag" KBIN="$O/none" PF_KBIN="$PFB" PF_GEMM_KBIN="$PFB" \
        bash "$O/$t-src/arch/gfx1100/tools/build_qwen4.sh" > "$O/$t-$tag.log" 2>&1 && break
      m=$(grep -o 'missing [a-z_]* *kernel [A-Za-z0-9_.]*' "$O/$t-$tag.log" | head -1 | awk '{print $NF}')
      [ -n "$m" ] || break
      case "$m" in *.bin) ;; *) m="$m.bin" ;; esac
      head -c 512 /dev/zero > "$PFB/$m"
    done
    if ! grep -q "BUILD OK" "$O/$t-$tag.log"; then
      echo "build $t [$cfg] failed: $(grep -v placeholder "$O/$t-$tag.log" | tail -2 | tr '\n' ' ')"; fail=1; continue 2
    fi
    (cd "$O/$t-$tag/qwen4/build" && find . -type f | sort | xargs sha256sum) > "$O/$t-$tag.sha256"
  done
  if diff "$O/base-$tag.sha256" "$O/head-$tag.sha256" > "$O/$tag.diff"; then
    echo "gfx1100 [$cfg]: $(wc -l < "$O/head-$tag.sha256") outputs identical (engine $(grep qwen4_kfd "$O/head-$tag.sha256" | cut -c1-16))"
  else
    echo "gfx1100 [$cfg]: DIFFERS from $BASE:"; sed 's/^/  /' "$O/$tag.diff"; fail=1
  fi
done
BREV="$BASE = $(git -C "$PORT" rev-parse --short "$BASE"), gfx1100 tree $G1100_REV = $(git -C "$PORT" rev-parse --short "$G1100_REV")"
[ $fail = 0 ] && echo "GFX1100 IDENT PASS (base $BREV)" || echo "GFX1100 IDENT FAIL"
exit $fail
