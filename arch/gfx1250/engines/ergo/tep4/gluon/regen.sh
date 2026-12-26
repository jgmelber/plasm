#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Rebuild the Ergo TEP4 kernels from their Gluon sources.
#
#   AITER_DIR=<aiter checkout> LLVM=<llvm bin dir> ./regen.sh [compile] [import]   (default: both)
#
# compile : Gluon/Triton -> gfx1250 code objects in $ERGO_TEP4_BUILD (default ../build/gluon)
# import  : each code object -> plasm flat image + word-level listing (NASM parity checked),
#           then all of them -> plasm macro assembly in ../kernels/<name>.asm over the regenerated
#           toolchain/isa/gfx1250_ext.inc, ../kernels/<name>.inc (launch geometry, kernarg
#           offsets) and ../kernels/SHA256SUMS (the compiler's images, for `make parity`)
#
# Needs Triton with Gluon gfx1250 (tested: rocm/vllm-dev:nightly_455_wip, Triton 3.9.0), an aiter
# checkout for the attention kernels (tested at a57ca35), nasm and an llvm-objdump that knows
# gfx1250 (tested: AMD LLVM 24 from the ROCm SDK wheel). Re-importing overwrites hand edits in
# ../kernels/*.asm.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
TEP4=$(dirname "$HERE")
ROOT=$(cd "$TEP4/../../../../.." && pwd)
TOOLS=$ROOT/arch/gfx1250/tools/gluon2plasm
BUILD=${ERGO_TEP4_BUILD:-$TEP4/build/gluon}
LLVM=${LLVM:-/opt/rocm/llvm/bin}
export ERGO_TEP4_BUILD=$BUILD
steps=${*:-compile import}

if [[ " $steps " == *" compile "* ]]; then
  : "${AITER_DIR:?set AITER_DIR to an aiter checkout (attention kernels)}"
  mkdir -p "$BUILD"
  cd "$HERE"
  python3 make_attn_fork.py
  python3 make_attn2d_fork.py
  python3 build_moe.py
  python3 build_boundary.py
  python3 build_attn.py
  python3 build_attn_swa.py
  python3 build_dense.py
  python3 build_route.py
  python3 build_qkv.py
  python3 build_ag.py
  python3 build_spec.py
fi

if [[ " $steps " == *" import "* ]]; then
  P=$BUILD/plasm
  rm -rf "$P"; mkdir -p "$P"
  for j in "$BUILD"/ergo_*.json; do
    tag=$(basename "$j" .json)
    python3 "$TOOLS/hsaco2plasm.py" "$tag" --build "$BUILD" --out "$P" --objdump "$LLVM/llvm-objdump" > /dev/null
    mv "$P/$tag.asm" "$P/$tag.dd.asm"
    nasm -f bin -o "$P/$tag.nasm.bin" "$P/$tag.dd.asm"
    cmp -s "$P/$tag.bin" "$P/$tag.nasm.bin" || { echo "FAIL $tag: word listing does not reassemble"; exit 1; }
    rm -f "$P/$tag.nasm.bin"
  done
  python3 "$TOOLS/plasm_asm.py" --inc "$ROOT/toolchain/isa/gfx1250_ext.inc" "$P"/*.dd.asm
  # hand-written replacements (../asm/elementwise) win over these Gluon imports: keep them across a regen
  HAND="ergo_ag_consume ergo_ag_consume_mx ergo_boundary_attn ergo_boundary_moe ergo_moe_combine_m32 ergo_moe_combine_m32_ns"
  KEEP=$BUILD/hand; rm -rf "$KEEP"; mkdir -p "$KEEP"
  for n in $HAND; do cp "$TEP4/kernels/$n.asm" "$TEP4/kernels/$n.inc" "$KEEP/"; done
  rm -f "$TEP4"/kernels/ergo_*.asm "$TEP4"/kernels/ergo_*.inc
  for d in "$P"/*.dd.asm; do
    n=$(basename "$d" .dd.asm)
    cp "$P/$n.asm" "$P/$n.inc" "$TEP4/kernels/"
  done
  cp "$KEEP"/* "$TEP4/kernels/"
  # the compiler omits s_wait_xcnt after async-to-LDS loads (hangs on MI455X): fix before hashing, so
  # SHA256SUMS is compiler output + these fixes and `make parity` still means "no hand edits since regen"
  python3 "$TOOLS/xcnt_fix.py" --fix "$TEP4"/kernels/ergo_*.asm
  python3 "$TOOLS/wmma_fix.py" --fix "$TEP4"/kernels/ergo_*.asm      # and a v_nop too few after some WMMAs
  # inbox resets: ".wt" (NT, system scope) -> device scope without NT (boundary.py docstring)
  python3 "$TOOLS/reset_scope_fix.py" "$TEP4"/kernels/ergo_boundary_*.asm "$TEP4"/kernels/ergo_ag_consume*.asm
  make -C "$TEP4" -s all
  (cd "$TEP4/build" && sha256sum ergo_*.bin) > "$TEP4/kernels/SHA256SUMS"
  make -C "$TEP4" -s parity verify OBJDUMP="$LLVM/llvm-objdump"
fi
