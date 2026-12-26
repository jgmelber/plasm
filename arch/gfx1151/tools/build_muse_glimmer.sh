#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root.

# arch/gfx1151/tools/build_muse_glimmer.sh - build Plasm's Muse Glimmer 1.5 engine for gfx1151 (Strix Halo).
# Builds both CLI (muse_glimmer_kfd) and Continuous-Batching Parallel Decode server (muse_glimmer_kfd_cb).
set -euo pipefail
PORT="${PORT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
WORK="${WORK:-$PORT/arch/gfx1151/build}"
B="${B:-$WORK/engine_mg}"
NASM="${NASM:-nasm}"
KBIN="${KBIN:-$WORK/isa_mg/bin}"
MAX_SEQ="${MAX_SEQ:-32768}"
MAX_SLOTS="${MAX_SLOTS:-16}"
DF_B="${DF_B:-24}"

rm -rf "$B/muse_glimmer"
mkdir -p "$B/muse_glimmer/build"
cp "$PORT/arch/gfx1151/runtime/kfd_consts.inc" "$B/kfd_consts.inc"
cp "$PORT/arch/gfx1151/runtime/kfd.asm" "$B/kfd.asm"
cp "$PORT/arch/gfx1201/runtime/model_paths.inc" "$B/model_paths.inc"
cp "$PORT"/arch/gfx1201/engines/muse_glimmer/*.asm "$PORT"/arch/gfx1201/engines/muse_glimmer/*.inc "$B/muse_glimmer/"

cd "$B/muse_glimmer"
# Assemble native gfx1151 WMMA kernels directly with llvm-mc + mkblob.py
LLVM="${LLVM:-/opt/rocm/llvm/bin}"
for wk in k_q4k_wmma_b16 k_q4k_wmma_pf k_q4k_wmma_pf_gu k_gqa_wmma_pf k_gqa_wmma_pf_i8 k_gqa_wmma_pf_kv8 k_gqa_wmma_pf_i8_kv8 k_df_bf16_mm_i8 k_gqa_splitkv_s1 k_gqa_splitkv_s1_i8 k_gqa_splitkv_s1_kv8 k_gqa_splitkv_s1_i8_kv8; do
  "$LLVM/llvm-mc" -triple=amdgcn-amd-amdhsa -mcpu=gfx1151 -mattr=+wavefrontsize32 -filetype=obj \
    "$PORT/arch/gfx1151/engines/muse_glimmer/$wk.s" -o "build/$wk.o"
  "$LLVM/ld.lld" -shared "build/$wk.o" -o "build/$wk.so"
  "$LLVM/llvm-objdump" -d --mcpu=gfx1151 "build/$wk.so" > "build/$wk.dis"
  if grep -qiE 'invalid|<unknown>' "build/$wk.dis"; then echo "BAD DECODE in $wk" >&2; exit 1; fi
  python3 -I "$PORT/arch/gfx1151/tools/mkblob.py" "build/$wk.so" "$wk" "build/$wk.bin"
done

KERNELS="k_rmsnorm_q8 k_embed_q4k k_postnorm_res_prenorm_q8 k_qk_norm_rope_kv k_qk_norm_rope_kv_kv8 k_gqa_gate_q8 k_gqa_gate_q8_kv8 k_gqa_splitkv_s2 k_swiglu_q8 k_lmhead_q4k_argmax k_argmax_partials k_df_concat_q8 k_df_bf16_mm k_df_dyn_conv_q8 k_df_qk_rope_kv k_df_noncausal_gqa_q8 k_df_topk16_s1 k_df_topk16_s2 k_logit_sample k_row_nll"
for k in $KERNELS; do
  [ -f "$KBIN/$k.bin" ] || { echo "missing gfx1151 kernel $KBIN/$k.bin" >&2; exit 1; }
  cp "$KBIN/$k.bin" build/
done

W_CB=(-Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -DGFX1151 "-DMG_MAX_SEQ=$MAX_SEQ" "-DMG_MAX_SLOTS=$MAX_SLOTS" "-DDF_B=$DF_B")
W_CLI=(-Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -DGFX1151 "-DMG_MAX_SEQ=$MAX_SEQ" -DMG_MAX_SLOTS=1 "-DDF_B=$DF_B")
"$NASM" -Wall -Werror -w-reloc-rel -w-reloc-abs -I.. -f elf64 ../kfd.asm -o build/kfd.o
"$NASM" "${W_CB[@]}" -I.. -I. -f elf64 gguf_muse.asm -o build/gguf_muse.o
"$NASM" "${W_CLI[@]}" -I.. -I. -f elf64 gguf_muse.asm -o build/gguf_muse_cli.o
"$NASM" "${W_CB[@]}" -I.. -I. -f elf64 gguf_dflash2.asm -o build/gguf_dflash2.o
"$NASM" "${W_CLI[@]}" -I.. -I. -f elf64 gguf_dflash2.asm -o build/gguf_dflash2_cli.o
"$NASM" "${W_CLI[@]}" -I.. -I. -f elf64 main.asm -o build/main.o
"$NASM" "${W_CB[@]}" -DSERVE_CB -I.. -I. -f elf64 main.asm -o build/main_cb.o

ld -static -nostdlib -z noexecstack -o build/muse_glimmer_kfd build/main.o build/gguf_muse_cli.o build/gguf_dflash2_cli.o build/kfd.o
ld -static -nostdlib -z noexecstack -o build/muse_glimmer_kfd_cb build/main_cb.o build/gguf_muse.o build/gguf_dflash2.o build/kfd.o

for bin in build/muse_glimmer_kfd build/muse_glimmer_kfd_cb; do
  if grep -q INTERP < <(readelf -lW "$bin"); then echo "$bin not static" >&2; exit 1; fi
done
sha256sum build/muse_glimmer_kfd build/muse_glimmer_kfd_cb
echo "GFX1151 BUILD OK: $B/muse_glimmer/build (MG_MAX_SEQ=$MAX_SEQ, MG_MAX_SLOTS=$MAX_SLOTS)"
