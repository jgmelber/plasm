#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""kd_check.py <blob.bin> [lds_launch_bytes] - check a QSA kernel blob's descriptor for Plasm's dispatcher.

Plasm's kfd_enqueue sets COMPUTE_PGM_LO/RSRC1/RSRC2 from the descriptor, passes the kernarg pointer in
USER_DATA_0/1 and launches a 1-D grid (TGID X only, wave32). The remaining user inputs are reserved for
UserSGPRInit16Bug (SIISelLowering.cpp:3369-3389). Bound occupancy on the smallest target: gfx1102 has 1024
VGPRs per lane per SIMD, allocation granule 16; gfx1100/1101 have 1536, granule 24 (GCNFeatures.td:2462-2473,
AMDGPUBaseInfo.cpp:1378-1413). All three encode wave32 VGPRs in units of 8 and allow at most 16 waves."""

import struct
import sys
from pathlib import Path

SLOT = 0x2000  # KSLOT_QSA_SLOT_SIZE


def main():
    path = sys.argv[1]
    b = Path(path).read_bytes()
    lds_s, priv, karg = struct.unpack_from("<III", b, 0)
    (entry,) = struct.unpack_from("<q", b, 0x10)
    _rsrc3, rsrc1, rsrc2 = struct.unpack_from("<III", b, 0x2C)
    (props,) = struct.unpack_from("<H", b, 0x38)
    errs = []
    if entry != 256:
        errs.append(f"entry offset {entry}")
    if priv != 0:
        errs.append(f"private segment {priv} B (scratch is not set up by kfd_enqueue)")
    user_sgpr = (rsrc2 >> 1) & 0x1F
    system_sgpr = ((rsrc2 >> 7) & 15).bit_count()
    if user_sgpr + system_sgpr != 16:
        errs.append(f"user SGPR count {user_sgpr}, expected {16 - system_sgpr} with reserved inputs")
    if not (props & (1 << 3)):
        errs.append("kernarg segment pointer not enabled")
    if props & ~((1 << 3) | (1 << 10)):
        errs.append(f"extra user SGPR features 0x{props:x}")
    if not (rsrc2 & (1 << 7)):
        errs.append("TGID_X not enabled")
    if rsrc2 & ((1 << 8) | (1 << 9) | (1 << 10)):
        errs.append("TGID_Y/Z or TG_SIZE enabled (QSA needs only TGID_X)")
    if rsrc2 & 1:
        errs.append("SCRATCH_EN set")
    if not (props & (1 << 10)):
        errs.append("not wave32")
    if rsrc1 & (1 << 23):
        errs.append("IEEE_MODE on (gfx11 kernels in this port run with IEEE_MODE 0, like the translated set)")
    vgpr = ((rsrc1 & 0x3F) + 1) * 8
    code = len(b) - 256
    if len(b) > SLOT:
        errs.append(f"blob {len(b)} B > slot {SLOT} B")
    waves = min(16, 1024 // ((vgpr + 15) // 16 * 16))
    print(
        f"{path.rsplit('/', 1)[-1]}: code {code} B, VGPRs {vgpr} (gfx1102: 1024 VGPRs/SIMD, waves/SIMD <= {waves}), "
        f"kernarg {karg} B, static LDS {lds_s} B, rsrc1 0x{rsrc1:08x} rsrc2 0x{rsrc2:08x} props 0x{props:04x}"
    )
    if errs:
        for e in errs:
            print("  DESCRIPTOR ERROR:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
