#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1151/tests/p1/run.sh - run the P1 test once on a Strix Halo (gfx1151) running Linux.
# Holds the GPU lock for the whole run, bounds it at 180 s, and keeps the kernel log delta.
# A GPU hang: record the log, do not retry, do not reboot.
# Start it detached so a dropped ssh session cannot kill it: setsid -f ./run.sh; then read build/p1_run_*.log
set -u
klog() { dmesg 2>/dev/null || sudo -n dmesg 2>/dev/null || true; }
cd "$(dirname "$0")" || exit
LOG=build/p1_run_$(date -u +%Y%m%dT%H%M%S.%NZ)_$$.log
{
  echo "start $(date -u +%FT%TZ) kernel $(uname -r) host $(hostname)"
  K0=$(klog | wc -l)
  flock -w "${LOCK_WAIT:-3600}" "${GPU_LOCK:-/tmp/qwen4-gpu.lock}" sh -c '[ "${NOREF:-0}" = 1 ] || { timeout -k 10 120 ./build/hsa_ref build/k_add1.so 1000; echo "hsa_ref exit=$?"; }; timeout -k 10 180 ./build/p1_smoke "$@"; echo "p1_smoke exit=$?"' p1 "$@"
  echo "end $(date -u +%FT%TZ)"
  if [ "$K0" -gt 0 ]; then echo "--- kernel log delta ---"; klog | tail -n +$((K0 + 1)) | grep -iE 'amdgpu|kfd|gpu|mes|ring|fault|hang|reset|queue' || true
  else echo "--- kernel log not readable (dmesg_restrict, no sudo -n) ---"; fi
} 2>&1 | tee "$LOG"
