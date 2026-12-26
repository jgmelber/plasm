#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""pfcheck.py - register, LDS, occupancy and launch checks for the built pf_* blobs (gfx1151).

gfx1151 facts used: 40 CUs (20 WGPs), 2 SIMD32 per CU, 1536 VGPRs per SIMD lane for wave32
(LLVM GCNFeatures.td FeatureISAVersion11_5_1: Feature1536VGPRs), VGPR granule 24 (wave32, 1536),
max 16 waves per SIMD, LDS 64 KiB per workgroup and 128 KiB per WGP, kernarg slot 128 B
(main.asm KSLOT_KERNARG_STRIDE)."""

import json
import os
import struct
import sys
from pathlib import Path

VGPR_FILE, GRANULE, MAXW = 1536, 24, 16
LDS_WGP = 131072


def main(out):
    man = json.loads(Path(os.path.join(out, "src", "pf_manifest.json")).read_text())
    bad = 0
    print(
        "%-28s %5s %5s %6s %6s %5s %5s %7s %7s"
        % ("kernel", "vgpr", "sgpr", "lds", "code", "w/SIMD", "byLDS", "gridWG", "WG/CU")
    )
    for name, e in sorted(man.items()):
        blob = Path(os.path.join(out, "bin", name + ".bin")).read_bytes()
        kd = blob[:64]
        rsrc1, rsrc2 = struct.unpack_from("<II", kd, 0x30)
        # the assembled descriptor must say what the manifest (generator) says: VGPRs (COMPUTE_PGM_RSRC1
        # GRANULATED_WORKITEM_VGPR_COUNT, units of 8 for wave32) and static LDS (group_segment_fixed_size).
        # gfx10+ allocates SGPRs at a fixed size; the RSRC1 SGPR field must be 0.
        kd_vgpr = ((rsrc1 & 0x3F) + 1) * 8
        (kd_lds,) = struct.unpack_from("<I", kd, 0)
        kd_bad = []
        if kd_vgpr != (max(e["vgpr"], 1) + 7) // 8 * 8:
            kd_bad.append("descriptor VGPRs %d, manifest %d" % (kd_vgpr, e["vgpr"]))
        if kd_lds != e["lds"]:
            kd_bad.append("descriptor LDS %d, manifest %d" % (kd_lds, e["lds"]))
        if (rsrc1 >> 6) & 0xF:
            kd_bad.append("RSRC1 SGPR field %d (must be 0 on gfx11)" % ((rsrc1 >> 6) & 0xF))
        code = len(blob) - 256
        tg_en = (rsrc2 >> 7) & 1
        user_sgpr = (rsrc2 >> 1) & 0x1F
        vg = (e["vgpr"] + GRANULE - 1) // GRANULE * GRANULE
        w_v = min(MAXW, VGPR_FILE // vg)
        block = e["notes"].get("block", 128)
        waves_wg = max(1, block // 32)
        lds = e["lds"]
        wg_wgp = LDS_WGP // lds if lds else 99
        w_l = min(MAXW, wg_wgp * waves_wg // 4) if lds else MAXW
        grid = e["notes"].get("grid_wg", "-")
        wgcu = "%.1f" % (grid / 40) if isinstance(grid, int) else "C/40"
        ok = True
        if e["karg_size"] > 128:
            ok = False
        if not tg_en or user_sgpr != 2:
            ok = False
        if lds > 65536:
            ok = False
        if e["vgpr"] > 256:
            ok = False
        if kd_bad:
            ok = False
        bad += not ok
        print(
            "%-28s %5d %5d %6d %6d %5d %5d %7s %7s%s"
            % (
                name,
                e["vgpr"],
                e["sgpr"],
                lds,
                code,
                w_v,
                w_l,
                grid,
                wgcu,
                "" if ok else "  <-- FAIL " + "; ".join(kd_bad),
            )
        )
    print(
        "checks: %d kernels, %d failing (kernarg <= 128 B, TGID_X + 2 user SGPRs, LDS <= 64 KiB, VGPR <= 256, "
        "descriptor VGPRs / LDS == manifest)" % (len(man), bad)
    )
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv[1])
