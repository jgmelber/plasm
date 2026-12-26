#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1151/engines/qwen4ctx/build_prefill.sh - assemble the chunked-prefill kernels (pf_gdn_*, pf_conv_*, pf_misc_*, pf_hc_*)
# for gfx1151 and pack them as Plasm blobs (descriptor at 0, code at 256; arch/gfx1151/tools/mkblob.py).
# CPU only (llvm-mc, ld.lld, python3): any x86-64 Linux with LLVM >= 20. No GPU.
#   LLVM=<dir with llvm-mc, ld.lld, llvm-objdump>  OUT=<blob dir> (default: ./build)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="${PORT:-$(cd "$HERE/../../../.." && pwd)}"
LLVM="${LLVM:-/opt/rocm/llvm/bin}"
MCPU="${MCPU:-gfx1151}"
if [ -z "${OUT:-}" ]; then
  if [ "$MCPU" = "gfx1151" ]; then
    OUT="$HERE/build-prefill"
  else
    OUT="$HERE/build-prefill-$MCPU"
  fi
fi
mkdir -p "$OUT"
# The gfx1151 .s files are generated (gen_pf.py, gen_pf_qsa_fattn.py, gen_pf_hc.py, gen_pf_route.py) and committed;
# regenerate and fail if they drift. Only gen_pf.py supports --arch: it writes the kernel set of the gfx1201 prefill
# driver (the split pf_gdn_scan, pf_conv_c modes 0 and 1, pf_misc_*) translated to that target. The kernels of the
# gfx1151 driver alone (the fused pf_gdn_scan and pf_gdn_scan_h, pf_qsa_fattn and its f16 K/V store variant
# pf_qsa_fattn_kv16, pf_hc_*, pf_moe_*) are gfx1151-only.
if [ "$MCPU" = "gfx1151" ]; then
  KERNELS="pf_gdn_scan pf_gdn_scan_h pf_conv_c pf_misc_ple_gate pf_misc_ple_conv pf_misc_attn_dense pf_misc_rowdot pf_misc_mtp_pack pf_misc_rowcopy pf_qsa_fattn pf_qsa_fattn_kv16 pf_hc_cn pf_hc_silu pf_moe_topk pf_moe_group"
  python3 -I "$HERE/gen_pf.py" "$OUT" >/dev/null
  python3 -I "$HERE/gen_pf_qsa_fattn.py" "$OUT/pf_qsa_fattn.s"
  python3 -I "$HERE/gen_pf_qsa_fattn.py" --kv16 "$OUT/pf_qsa_fattn_kv16.s"
  python3 -I "$HERE/gen_pf_hc.py" "$OUT" >/dev/null
  python3 -I "$HERE/gen_pf_route.py" "$OUT" >/dev/null
  for k in $KERNELS; do
    cmp -s "$OUT/$k.s" "$HERE/$k.s" || { echo "$k.s differs from its generator (gen_pf.py, gen_pf_qsa_fattn.py, gen_pf_hc.py, gen_pf_route.py) output" >&2; exit 1; }
  done
else
  KERNELS="pf_gdn_scan pf_conv_c pf_misc_ple_gate pf_misc_ple_conv pf_misc_attn_dense pf_misc_rowdot pf_misc_mtp_pack pf_misc_rowcopy"
  python3 -I "$HERE/gen_pf.py" --arch "$MCPU" "$OUT" >/dev/null
fi
printf '%-20s %8s %6s %6s %7s %s\n' kernel code_B vgpr sgpr lds rsrc1/rsrc2
for k in $KERNELS; do
  src_s="$HERE/$k.s"
  [ "$MCPU" = "gfx1151" ] || src_s="$OUT/$k.s"
  "$LLVM/llvm-mc" -triple=amdgcn-amd-amdhsa -mcpu="$MCPU" -filetype=obj "$src_s" -o "$OUT/$k.o"
  # mkblob reads a relocatable object the same way (it rewrites the entry offset itself), so the
  # object stands in when ld.lld cannot run (some LLVM 20 builds of ld.lld need libxml2.so.2)
  "$LLVM/ld.lld" -shared "$OUT/$k.o" -o "$OUT/$k.so" 2>/dev/null || cp "$OUT/$k.o" "$OUT/$k.so"
  info=$(python3 -I "$PORT/arch/gfx1151/tools/mkblob.py" "$OUT/$k.so" "$k" "$OUT/$k.bin")
  # descriptor fields: group_segment (+0x00), rsrc1 (+0x30): VGPR granule [5:0] (8 per granule, wave32)
  read -r lds rsrc1 rsrc2 < <(python3 -I - "$OUT/$k.bin" <<'EOF'
import struct, sys
b = open(sys.argv[1], 'rb').read()
lds, = struct.unpack_from('<I', b, 0)
r1, r2 = struct.unpack_from('<II', b, 0x30)
print(lds, '0x%08x' % r1, '0x%08x' % r2)
EOF
)
  vg=$(( ((0x${rsrc1#0x} & 0x3f) + 1) * 8 ))
  sg=$(grep -o 'next_free_sgpr [0-9]*' "$src_s" | awk '{print $2}')
  code=$(echo "$info" | sed -n 's/.*code \([0-9]*\) B.*/\1/p')
  printf '%-20s %8s %6s %6s %7s %s/%s\n' "$k" "$code" "$vg" "$sg" "$lds" "$rsrc1" "$rsrc2"
  # round trip: the disassembly must parse (catches encodings llvm-mc accepted but cannot print back)
  "$LLVM/llvm-objdump" -d --mcpu="$MCPU" "$OUT/$k.o" > "$OUT/$k.dis"
  if grep -qiE 'invalid|<unknown>' "$OUT/$k.dis"; then echo "BAD DECODE in $k" >&2; exit 1; fi
  grep -q 's_endpgm' "$OUT/$k.dis" || { echo "$k: no s_endpgm in disassembly" >&2; exit 1; }
  if [ "$MCPU" = "gfx1201" ]; then
    python3 -I "$PORT/toolchain/verify/amdgpu.py" --objdump "$LLVM/llvm-objdump" --skip-desc 256 "$OUT/$k.bin" | tail -n 1
  fi
done
echo "PF KERNELS OK $MCPU $OUT"
