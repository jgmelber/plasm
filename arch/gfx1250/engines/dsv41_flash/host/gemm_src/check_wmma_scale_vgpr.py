#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""ISA rule check for generated Plasm asm (co2plasm comments): every v_wmma_scale* instruction must take
both scale operands (the last two) from VGPRs. On gfx1250 an SGPR scaleA (e.g. from readfirstlane) gives
wrong results without any fault (GPU: rel error 3.5e4), so a CPU model cannot catch it; this check can.
Usage: check_wmma_scale_vgpr.py FILE.asm ...   exit 1 on any violation or if no file has the instruction."""

import re
import sys

bad, seen = 0, 0
for path in sys.argv[1:]:
    with open(path) as f:
        for n, line in enumerate(f, 1):
            m = re.search(r";\s*[0-9a-f]+:\s*(v_wmma_scale\S*)\s+(.*)$", line)
            if not m:
                continue
            seen += 1
            ops = [o.strip() for o in m.group(2).split(",")]
            scales = ops[-2:]
            if len(ops) < 6 or not all(re.fullmatch(r"v\d+", s) for s in scales):
                bad += 1
                print(f"{path}:{n}: {m.group(1)} scale operands {scales} not VGPRs")
if not seen:
    print("no v_wmma_scale instruction found (wrong files?)")
    sys.exit(1)
print(f"WMMA_SCALE_VGPR_{'OK' if not bad else 'FAIL'} ({seen} instructions, {bad} bad)")
sys.exit(1 if bad else 0)
