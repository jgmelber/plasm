#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1100/tests/p1/run.sh - run the P1 test once on a Linux RDNA3 dGPU.
# Holds the GPU lock for the whole run, bounds ROCr at 120 s and P1 at 180 s, and keeps the kernel log delta.
# A GPU hang: record the log, do not retry, do not reboot.
# On multi-GPU hosts select the same GPU for ROCr (ROCR_VISIBLE_DEVICES) and KFD (PLASM_KFD_NODE).
set -uo pipefail
klog() { dmesg 2>/dev/null || sudo -n dmesg 2>/dev/null || true; }
cd "$(dirname "$0")" || exit
LOG=build/p1_run_$(date -u +%Y%m%dT%H%M%S.%NZ)_$$.log
{
  exec 9>/tmp/qwen4-gpu.lock
  flock -w 900 9 || exit 1
  echo "start $(date -u +%FT%TZ) kernel $(uname -r)"
  K0=$(klog | wc -l)
  rc=0
  if [ "${NOREF:-0}" != 1 ]; then
    timeout -k 10 120 ./build/hsa_ref build/k_add1.so 1000 || rc=$?
    echo "hsa_ref exit=$rc"
  fi
  if [ "$rc" = 0 ]; then
    timeout -k 10 180 ./build/p1_smoke "$@" || rc=$?
    echo "p1_smoke exit=$rc"
  fi
  echo "end $(date -u +%FT%TZ)"
  if [ "$K0" -gt 0 ]; then echo "--- kernel log delta ---"; klog | tail -n +$((K0 + 1)) | grep -iE 'amdgpu|kfd|gpu|mes|ring|fault|hang|reset|queue' || true
  else echo "--- kernel log not readable (dmesg_restrict, no sudo -n) ---"; fi
  exit "$rc"
} 2>&1 | tee "$LOG"
