#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# GPU tests of the 12-20/21 changes (prefill attention, mixed-step splits, DSpark speculative decoding, VRAM
# block tables). Logs in $OUT (default ~/plasm_work/exp/spec_<mmdd>).
#   A  selftest, no drafter: tokens must equal the 12-19/12-20 reference (VRAM block tables + metadata path)
#   1  drafter vs numpy reference (rep27 greedy drafts)
#   2  greedy A/B without / with the drafter (prefix agreement)
#   3  real acceptance length, temperature 1.0 top_p 0.99, conc 32
#   E  AgentX c32 8 min, no drafter (split fix c73af38 + VRAM tables; vs 561 tok/s ag_pf1)
#   4  AgentX c32 8 min, DSpark K 6, synthetic AL 3.96
# Stops at the first step whose engine cannot start or whose selftest tokens differ.
set -u
MODEL=${MODEL:-/mnt/data/models/Ergo}
D=$(cd "$(dirname "$0")" && pwd)
SERVE=$(cd "$D/../.." && pwd)
OUT=${OUT:-$HOME/plasm_work/exp/spec_$(date +%m%d)}
export OUT
mkdir -p "$OUT"
# START_AT="08:30:30" (US Central) waits until then; unset runs now
if [ -n "${START_AT:-}" ]; then now=$(date +%s); tgt=$(TZ=America/Chicago date -d "today $START_AT" +%s); [ "$tgt" -gt "$now" ] && sleep $((tgt - now)); fi
echo "=== preflight $(TZ=America/Chicago date +%H:%M:%S)"
# Shared hosts: never stop other users' containers unless STOP_FOREIGN=1 (the old e15-06 behaviour).
foreign=$(docker ps --format '{{.Names}}' | grep -v "^${CONTAINER_PREFIX:-plasm}_" | tr '\n' ' ')
if [ -n "$foreign" ]; then
    if [ "${STOP_FOREIGN:-0}" = 1 ]; then for c in $foreign; do echo "stopping foreign container $c"; docker stop "$c" > /dev/null; done
    else echo "foreign containers running: $foreign-> not starting (STOP_FOREIGN=1 stops them)"; exit 3; fi
fi
others=$(for p in $(sudo fuser /dev/kfd 2>/dev/null); do ps -o user= -p "$p"; done | grep -v '^vigokhal$' | sort -u | tr '\n' ' ')
if [ -n "$others" ]; then echo "GPUs held by: $others -> not starting"; exit 3; fi
sudo sh -c 'echo 0 > /proc/sys/kernel/numa_balancing'
(cd "$SERVE" && git log --oneline -1)
ulimit -c 0

echo "=== A selftest $(TZ=America/Chicago date +%H:%M)"
WANT="9997 251334 108 251409 251345 251345 251348 251345"
timeout 1500 "$SERVE/build/ergo_serve_kfd" "$MODEL" 65 4 --selftest 8 2 1120 5339 544 8630 593 > "$OUT/A_selftest.log" 2>&1
rc=$?
GOT=$(grep -E '^TOK' "$OUT/A_selftest.log" | awk '{print $3}' | tr '\n' ' ' | sed 's/ $//')
echo "selftest rc=$rc tokens: $GOT"
[ "$GOT" = "$WANT" ] || { echo "SELFTEST MISMATCH (want $WANT) -> stop"; tail -5 "$OUT/A_selftest.log"; exit 1; }
echo "selftest PASS"

"$D/spec_run.sh" 1 2 3

echo "=== E AgentX no drafter $(TZ=America/Chicago date +%H:%M)"
"$D/run_ag.sh" "$OUT/ag_nospec"

"$D/spec_run.sh" 4
echo "=== all done $(TZ=America/Chicago date +%H:%M)"
