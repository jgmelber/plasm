#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1100/engines/qwen4ctx/build_prefill.sh - assemble the chunked-prefill kernels (pf_gdn_*, pf_conv_*, pf_misc_*)
# for gfx11.0 and verify the Plasm blobs on gfx1100/1101/1102.
# CPU only (llvm-mc, ld.lld, python3): any x86-64 Linux with LLVM >= 20. No GPU.
#   LLVM=<dir with llvm-mc, ld.lld, llvm-objdump>  OUT=<blob dir> (default: ./build-prefill)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="${PORT:-$(cd "$HERE/../../../.." && pwd)}"
OUT="${OUT:-$HERE/build-prefill}"
mkdir -p "$OUT"
KERNELS="pf_gdn_scan pf_conv_c pf_misc_ple_gate pf_misc_ple_conv pf_misc_attn_dense pf_misc_rowdot pf_misc_mtp_pack pf_misc_rowcopy"
# The .s files are generated (gen_pf.py) and committed; regenerate and fail if they drift.
python3 -I "$HERE/gen_pf.py" "$OUT" >/dev/null
for k in $KERNELS; do
  cmp -s "$OUT/$k.s" "$HERE/$k.s" || { echo "$k.s differs from gen_pf.py output: run gen_pf.py" >&2; exit 1; }
done
printf '%-20s %8s %6s %6s %7s %s\n' kernel code_B vgpr sgpr lds rsrc1/rsrc2
for k in $KERNELS; do
  info=$(NOLINK=${NOLINK:-auto} bash "$PORT/arch/gfx1100/translate/build_kernels.sh" --native "$k" "$HERE/$k.s" \
      "$OUT/$k" "$OUT/$k.bin")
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
  sg=$(grep -o 'next_free_sgpr [0-9]*' "$OUT/$k.native.s" | awk '{print $2}')
  code=$(echo "$info" | sed -n 's/.*code \([0-9]*\) B.*/\1/p')
  printf '%-20s %8s %6s %6s %7s %s/%s\n' "$k" "$code" "$vg" "$sg" "$lds" "$rsrc1" "$rsrc2"
done
echo "PF KERNELS OK $OUT"
