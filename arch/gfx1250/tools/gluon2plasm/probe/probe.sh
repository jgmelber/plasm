#!/bin/sh
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Print llvm-mc gfx1250 encodings for the asm lines in $1.
L=${LLVM:-/opt/rocm/llvm/bin}
$L/llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1250 -show-encoding "$1" 2>&1 | grep -E "encoding|error" | sed -E 's/\s+; encoding: / => /'
