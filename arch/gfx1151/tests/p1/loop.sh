#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1151/tests/p1/loop.sh N [mode] - run the P1 test (build/p1_smoke, from build.sh) N times to measure the
# rate of the queue-start fault without loading a model: each run creates a queue, runs stages Q, A, B and C
# (C allocates four 1 GiB BOs after the queue exists, then dispatches). Each run holds /tmp/qwen4-gpu.lock and is
# bounded at 180 s. Per run: exit code (0 pass, 19 stage Q fence timeout, 1x failed call, 2x wrong value), the
# stage it reached, UTC time and host memory state (MemAvailable, page cache, GTT in use) -> build/loop.tsv; the
# output of failed runs -> build/loop.<i>.log. A run that times out stops the loop (GPU hang: report, never retry).
# GAP=<s> idles the GPU between runs. STOP_AFTER (default 5) consecutive failures stop it too and classify the fault PERSISTENT (the compute queue is
# stuck until a reset); failures a later run recovers from are TRANSIENT. Exit 0 none, 1 transient, 2 persistent,
# 3 not run (no build/p1_smoke, or the GPU lock stayed busy for LOCK_WAIT s). GPU_LOCK: the lock file.
set -u
cd "$(dirname "$0")" || exit
N=${1:?usage: loop.sh N [mode]}
[ -x build/p1_smoke ] || { echo "no build/p1_smoke (run build.sh)"; exit 3; }
T=build/loop.tsv; : > $T
mem() { awk '/^MemAvailable/{a=$2}/^Cached:/{c=$2}END{printf "%.1f %.1f", a/1048576, c/1048576}' /proc/meminfo
        cat /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | awk '{s+=$1}END{printf " %.1f", s/1073741824}'; }
for i in $(seq 1 "$N"); do
  [ "$i" -gt 1 ] && sleep "${GAP:-0}"            # idle GPU between runs (outside the lock)
  ts=$(date -u +%FT%TZ); m=$(mem)
  flock -E 75 -w "${LOCK_WAIT:-3600}" "${GPU_LOCK:-/tmp/qwen4-gpu.lock}" timeout -k 10 180 ./build/p1_smoke ${2:-} > build/loop.out 2>&1; rc=$?
  [ $rc = 75 ] && { echo "GPU lock busy for ${LOCK_WAIT:-3600} s before run $i: stopping (not run, not a fault)"; exit 3; }
  last=$(grep -oE 'P1 STAGE [QABC] PASS|P1 FAIL stage=[0-9a-fA-Fx]+|KFD SYNC TIMEOUT|KFD VM FAULT|KFD QUEUE START FAILED stage=[0-9a-f]+|FAIL code=0x[0-9a-fA-F]+|P1 MARKER NOT seen' build/loop.out \
         | tail -1 | tr ' ' _)
  echo "$i $rc ${last:--} $m $ts" | tee -a $T
  [ $rc = 0 ] || cp build/loop.out build/loop.$i.log
  [ $rc = 124 ] || [ $rc = 137 ] && { echo "TIMEOUT at run $i: stopping"; hung=1; break; }
  [ $rc = 0 ] && run=0 || run=$(( ${run:-0} + 1 ))
  [ "$run" -ge "${STOP_AFTER:-5}" ] && { echo "$run consecutive failures: stopping (persistent)"; break; }
done
cls=none; [ "${run:-0}" -ge "${STOP_AFTER:-5}" ] || [ "${hung:-0}" = 1 ] && cls="PERSISTENT (queue stuck: needs a reset)"
[ "$cls" = none ] && awk '$2 != 0 {f = 1} END {exit !f}' $T && cls=TRANSIENT
awk -v c="$cls" '{n++; if ($2 != 0) {f++; r++; if (r > b) b = r} else r = 0}
     END {printf "P1 LOOP %d runs: failures %d (%.1f%%), %s, longest failure run %d\n", n, f, 100 * f / n, c, b}' $T
awk '$2 != 0 {print "  failed: " $0}' $T
case "$cls" in none) exit 0 ;; TRANSIENT) exit 1 ;; *) exit 2 ;; esac
