#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""pfcheck.py - register, LDS, occupancy and launch checks for the built pf_* blobs (gfx11.0).

Bound wave32 occupancy with gfx1102's 1024 VGPRs per SIMD lane, granule 16 (gfx1100/1101: 1536,
granule 24; LLVM GCNFeatures.td:2462-2473, AMDGPUBaseInfo.cpp:1378-1413). Four SIMD32 per WGP,
max 16 waves per SIMD, LDS 64 KiB per workgroup and 128 KiB per WGP, kernarg slot 128 B
(main.asm KSLOT_KERNARG_STRIDE)."""

import json
import os
import struct
import sys
from pathlib import Path

VGPR_FILE, GRANULE, MAXW = 1024, 16, 16
LDS_WGP = 131072


def main(out):
    man = json.loads(Path(os.path.join(out, "src", "pf_manifest.json")).read_text())
    bad = 0
    print(
        "%-28s %5s %5s %6s %6s %5s %5s %7s %7s"
        % ("kernel", "vgpr", "sgpr", "lds", "code", "w/SIMD", "byLDS", "gridWG", "need/SIMD")
    )
    for name, e in sorted(man.items()):
        blob = Path(os.path.join(out, "bin", name + ".bin")).read_bytes()
        kd = blob[:64]
        rsrc1, rsrc2 = struct.unpack_from("<II", kd, 0x30)
        encoded = ((rsrc1 & 0x3F) + 1) * 8
        code = len(blob) - 256
        system = (rsrc2 >> 7) & 15
        user_sgpr = (rsrc2 >> 1) & 0x1F
        vg = (encoded + GRANULE - 1) // GRANULE * GRANULE
        w_v = min(MAXW, VGPR_FILE // vg)
        block = e["notes"].get("block", 128)
        waves_wg = (block + 31) // 32
        need = (waves_wg + 3) // 4
        lds = struct.unpack_from("<I", kd)[0]
        wg_wgp = LDS_WGP // lds if lds else 99
        w_l = min(MAXW, wg_wgp * waves_wg // 4) if lds else MAXW
        grid = e["notes"].get("grid_wg", "-")
        ok = True
        if e["karg_size"] > 128:
            ok = False
        if system != 1 or user_sgpr != 15:
            ok = False
        if lds != e["lds"] or lds > 65536:
            ok = False
        if not e["vgpr"] <= encoded <= 256 or need > w_v:
            ok = False
        bad += not ok
        print(
            "%-28s %5d %5d %6d %6d %5d %5d %7s %7s%s"
            % (name, encoded, max(16, e["sgpr"]), lds, code, w_v, w_l, grid, need, "" if ok else "  <-- FAIL")
        )
    print(
        "checks: %d kernels, %d failing (kernarg <= 128 B, TGID_X + 15 user SGPRs, LDS <= 64 KiB, gfx1102 VGPR budget)"
        % (len(man), bad)
    )
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv[1])
