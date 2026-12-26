#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1151/tests/ctx/starts.sh N [engine] - engine start reliability: N serve-engine starts, each under
# /tmp/qwen4-gpu.lock (taken per start), each running one short request (start_once.py: the first 128 prompt ids,
# 16 new tokens).
# Records per start: status (ok / exit3 = the known queue-start fault / died / hang / bad), exit status, the exit-3
# signature (start_once.py: vmfault-create / vmfault-fetch / sync-timeout / other),
# start -> READY seconds, major page faults, host memory state (MemAvailable, page cache, GTT in use) and UTC start
# time (OUT/starts.tsv; a failed start's last engine lines in OUT/err.<i>, to match against the kernel log), then
# reports the failure rate, the longest run of consecutive failures (clustering) and P50/P95 start time.
# Classification of queue-start faults (exit 3): STOP_AFTER (default 5) consecutive ones stop the run as PERSISTENT:
# the GPU's compute queue is stuck (seen after a faulting kernel; only a reset clears it), retrying is pointless.
# Queue-start faults that a later start recovers from are TRANSIENT (retry on exit 3 is the remedy).
# A hang stops the run (report, never retry).
# Env: WORK (default arch/gfx1151/build), IDS (prompt ids {"prompt": [...]}, default $WORK/p3ctx/g1024.ids.json from
#      gates.sh; the first 128 are used), OUT (default $WORK/starts), PLASM_MODEL_DIR,
#      COLD=1 (evict both model shards from the page cache before every start: cold_start.py --evict-only, run under
#      the GPU lock so that it cannot drop the cache of another run that holds the lock; a failed eviction stops the
#      run, since that start would not be cold),
#      GAP (idle seconds between starts, default 0), STOP_AFTER (see above), GPU_LOCK (lock file, default /tmp/qwen4-gpu.lock; only for testing this script).
# Exit: 0 when every start is ok, 1 when there were transient failures only, 2 when persistent (or a hang), 3 when the
# GPU lock stayed busy for LOCK_WAIT s (default 3600) before a start (not run; recorded as neither a hang nor a fault),
# 4 when the COLD=1 eviction failed before a start (not run, not recorded; takes precedence over transient exit 1,
# while persistent failure or hang exit 2 remains more severe).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="$(cd "$HERE/../../../.." && pwd)"
WORK=${WORK:-$PORT/arch/gfx1151/build}
N=${1:?usage: starts.sh N [engine]}
ENG=${2:-$WORK/serve/qwen4/build/qwen4_kfd}
IDS=${IDS:-$WORK/p3ctx/g1024.ids.json}
OUT=${OUT:-$WORK/starts}; mkdir -p "$OUT"
[ -x "$ENG" ] || { echo "no engine $ENG"; exit 1; }
[ -f "$IDS" ] || { echo "no prompt ids $IDS"; exit 1; }
T="$OUT/starts.tsv"
GPU_LOCK="${GPU_LOCK:-/tmp/qwen4-gpu.lock}"
: > "$T"
for i in $(seq 1 "$N"); do
  [ "$i" -gt 1 ] && sleep "${GAP:-0}"            # idle GPU between starts (outside the lock)
  ts=$(date -u +%FT%TZ)
  # One lock hold per start: the COLD=1 eviction (its failure ends the locked command with 76), then the start.
  line=$(flock -E 75 -w "${LOCK_WAIT:-3600}" "${GPU_LOCK:-/tmp/qwen4-gpu.lock}" bash -c '
           if [ "$4" = 1 ]; then python3 -I "$1/cold_start.py" --evict-only >&2 || exit 76; fi
           exec timeout -k 10 900 python3 -I "$1/start_once.py" "$2" "$3" 16 128' starts "$HERE" "$ENG" "$IDS" "${COLD:-0}" \
         2> "$OUT/err.$i"); lrc=$?
  if [ $lrc = 75 ]; then   # the GPU lock wait ran out: no start happened (not a hang, not a fault)
    echo "GPU lock $GPU_LOCK busy for ${LOCK_WAIT:-3600} s before start $i: stopping (not run)"; lockout=1; break
  fi
  if [ $lrc = 76 ]; then   # COLD=1 and the eviction failed: no start happened (it would have been warm, not cold)
    echo "COLD=1: page-cache eviction failed before start $i (see $OUT/err.$i): stopping (not run)"; evictfail=1; break
  fi
  [ -z "$line" ] && line="hang -1 - 0 0 - - - -"  # the client itself timed out
  [ -s "$OUT/err.$i" ] || rm -f "$OUT/err.$i"     # kept only for failed starts: the engine's last lines
  echo "$i $line $ts" | tee -a "$T"
  case "$line" in hang*) echo "HANG at start $i: stopping"; break ;; esac
  case "$line" in exit3*) run=$(( ${run:-0} + 1 )) ;; *) run=0 ;; esac
  [ "$run" -ge "${STOP_AFTER:-5}" ] && { echo "$run consecutive queue-start faults: stopping (persistent)"; break; }
done
python3 -I - "$T" "${STOP_AFTER:-5}" <<'PY'
import sys
rows = [l.split() for l in open(sys.argv[1]) if l.strip()]
n = len(rows)
fail = [r[1] != "ok" for r in rows]
run = best = 0
for f in fail:
    run = run + 1 if f else 0
    best = max(best, run)
by = {}
for r in rows:
    by[r[1]] = by.get(r[1], 0) + 1
loads = sorted(float(r[3]) for r in rows if r[3] != "-")
q = lambda p: loads[min(len(loads) - 1, int(p * (len(loads) - 1) + 0.5))] if loads else float("nan")
mf = [int(r[4]) for r in rows if r[1] == "ok"]
q3 = [r[1] == "exit3" for r in rows]
tail = len(rows) - max([i + 1 for i, f in enumerate(q3) if not f] or [0])  # exit-3 starts at the end, unrecovered
persistent = tail >= int(sys.argv[2]) or any(r[1] == "hang" for r in rows)
cls = ("queue-start faults PERSISTENT (queue stuck: needs a reset)" if persistent else
       "queue-start faults TRANSIENT" if any(q3) else "no queue-start fault")
print("STARTS %d: failures %d (%.1f%%) %s, %s, longest failure run %d, start->READY P50 %.1f s P95 %.1f s, "
      "majflt median %d" % (n, sum(fail), 100.0 * sum(fail) / max(n, 1),
                            " ".join("%s=%d" % kv for kv in sorted(by.items())), cls, best, q(0.5), q(0.95),
                            sorted(mf)[len(mf) // 2] if mf else -1))
kinds = {}
for r in rows:
    if r[1] == "exit3":
        kinds[r[9]] = kinds.get(r[9], 0) + 1
if kinds:
    print("exit-3 signatures: " + " ".join("%s=%d" % kv for kv in sorted(kinds.items())))
if any(fail):
    print("failed starts: " + " ".join("%s(%s@%s)" % (r[0], r[1], r[-1]) for r in rows if r[1] != "ok"))
    def avg(rs, k):
        v = [float(r[k]) for r in rs if r[k] != "-"]
        return "%.1f" % (sum(v) / len(v)) if v else "-"
    for name, rs in (("ok", [r for r in rows if r[1] == "ok"]), ("failed", [r for r in rows if r[1] != "ok"])):
        print("  %s starts: mean MemAvailable %s GiB, page cache %s GiB, GTT in use %s GiB" % (
            name, avg(rs, 6), avg(rs, 7), avg(rs, 8)))
sys.exit(2 if persistent else (1 if any(fail) else 0))
PY
rc=$?
[ "${lockout:-0}" = 1 ] && [ $rc = 0 ] && rc=3   # not every start ran
[ "${evictfail:-0}" = 1 ] && [ $rc != 2 ] && rc=4
exit $rc
