#!/bin/bash
# arch/gfx1151/tests/ctx/gfx1201_ident.sh [base-rev] - CPU-only check that the gfx1151 work leaves the gfx1201 (R9700)
# engines byte-identical: builds each engine in ENGINES from a copy of this tree (working-tree sources, build outputs
# excluded) and from base-rev (git archive, default BASE or origin/main; or a directory holding an extracted base
# tree, for hosts without the repository), then compares the sha256 of every build output (kernel blobs, objects,
# the linked engine). The Makefiles incbin from build/, so each builds in its own copy.
# Env: WORK (default arch/gfx1151/build), ENGINES (default "qwen4 qwen4-dflash2", dirs of arch/gfx1201/engines),
#      PLANT=1 (self-test: plant a one-byte change, the check must fail), nasm on PATH.
# Exit 0 when every output is identical, 1 otherwise.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="$(cd "$HERE/../../../.." && pwd)"
WORK=${WORK:-$PORT/arch/gfx1151/build}
BASE=${1:-${BASE:-origin/main}}
O=$WORK/gfx1201-ident; rm -rf "$O"; mkdir -p "$O/base-src" "$O/head-src"
if [ -d "$BASE" ]; then   # an extracted base tree (hosts without the git repository): git archive <rev> | tar -x
  rsync -a --exclude 'build/' "$BASE/" "$O/base-src/"
else
  git -C "$PORT" archive "$BASE" | tar -x -C "$O/base-src" || { echo "GFX1201 IDENT FAIL: no tree for $BASE"; exit 1; }
fi
rsync -a --exclude '/arch/gfx1151/build/' --exclude 'build/' --exclude 'build-*/' --exclude '*.o' --exclude '.git' \
  "$PORT/" "$O/head-src/"
# PLANT=1: one extra data byte in the head copy's qwen4 main.asm, which this check must catch
[ "${PLANT:-0}" = 1 ] && printf '\nsection .data\n    db 0x5a\n' >> "$O/head-src/arch/gfx1201/engines/qwen4/main.asm"
fail=0
for e in ${ENGINES:-qwen4 qwen4-dflash2}; do
  for t in head base; do
    d=$O/$t-src/arch/gfx1201/engines/$e
    make -s -C "$d" all > "$O/$t-$e.log" 2>&1 \
      || { echo "build $t $e failed: $(tail -3 "$O/$t-$e.log" | tr '\n' ' ')"; fail=1; continue 2; }
    (cd "$d/build" && find . -type f | sort | xargs sha256sum) > "$O/$t-$e.sha256"
  done
  if diff "$O/base-$e.sha256" "$O/head-$e.sha256" > "$O/$e.diff"; then
    echo "$e: $(wc -l < "$O/head-$e.sha256") outputs identical to $BASE (engine $(grep -vE '\.(bin|o)$' "$O/head-$e.sha256" | cut -c1-16 | tr '\n' ' ' | sed 's/ $//'))"
  else
    echo "$e: DIFFERS from $BASE:"; sed 's/^/  /' "$O/$e.diff"; fail=1
  fi
done
BREV=$BASE; [ -d "$BASE" ] || BREV="$BASE = $(git -C "$PORT" rev-parse --short "$BASE")"
[ $fail = 0 ] && echo "GFX1201 IDENT PASS (base $BREV)" || echo "GFX1201 IDENT FAIL"
exit $fail
