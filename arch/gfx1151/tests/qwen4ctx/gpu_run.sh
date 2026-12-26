# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1151/tests/qwen4ctx/gpu_run.sh - sourced by the GPU test runners: one exit-code convention and one
# queue-start retry for every GPU test binary.
# Test binaries exit 0 pass, 1 test failure, 2 fatal setup or usage error ("FATAL: ..."), 3 the runtime's
# queue-start fault (arch/gfx1151/README.md, known limits: transient, retried here), 4 GPU dispatch timeout (a
# hang: stop the runner and report; never retried).
# gpu_run SECONDS cmd [args]: holds the GPU lock (GPU_LOCK, default /tmp/qwen4-gpu.lock; waits up to LOCK_WAIT s,
# default 3600, then returns 75), runs cmd under `timeout -k 5 SECONDS` (124/137 when it does not finish: treated
# as a hang) and retries an exit 3 up to GPU_RETRIES (default 8) times, 5 s apart. Returns the last exit code.
GPU_LOCK="${GPU_LOCK:-/tmp/qwen4-gpu.lock}"
gpu_run() {
  local t=$1 i rc=3; shift
  for ((i = 1; i <= ${GPU_RETRIES:-8}; i++)); do
    flock -E 75 -w "${LOCK_WAIT:-3600}" "$GPU_LOCK" timeout -k 5 "$t" "$@"; rc=$?
    [ $rc -ne 3 ] && return $rc
    echo "queue-start fault (exit 3), retry $i: $(basename "$1")" >&2
    sleep 5
  done
  return $rc
}
# gpu_hung RC: true when RC means the GPU hung (dispatch timeout or killed by timeout): the runner must stop
gpu_hung() { case "$1" in 4|124|137) return 0 ;; esac; return 1; }
gpu_rc_text() {
  case "$1" in
    0) echo pass ;; 1) echo "test failure" ;; 2) echo "fatal setup error" ;; 3) echo "queue-start fault, retries exhausted" ;;
    4) echo "GPU dispatch timeout (hang)" ;; 75) echo "GPU lock wait ran out (not run)" ;; 124|137) echo "killed by timeout (hang)" ;;
    *) echo "exit $1" ;;
  esac
}
