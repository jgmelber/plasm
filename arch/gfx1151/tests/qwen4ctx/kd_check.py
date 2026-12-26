#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""kd_check.py <blob.bin> [slot_bytes] - check a native gfx1151 kernel blob's descriptor for Plasm's dispatcher
(QSA: 8 KiB slots, the default; LM-head screen kernels: KSLOT_LMH_SCREEN_B1 8 KiB, KSLOT_LMH_PICK 4 KiB).

Plasm's kfd_enqueue sets COMPUTE_PGM_LO/RSRC1/RSRC2 from the descriptor, passes the kernarg pointer in
USER_DATA_0/1 and launches a 1-D grid (TGID X only, wave32). So the descriptor must enable exactly the kernarg
user SGPR pair, workgroup id X, wave32, and no scratch. Prints VGPRs, SGPRs, static LDS, code bytes and the
VGPR-limited waves per SIMD (gfx11.5: 1536 VGPRs per lane per SIMD for wave32, at most 16 waves)."""

import struct
import sys
from pathlib import Path

SLOT = 0x2000  # KSLOT_QSA_SLOT_SIZE


def main():
    path = sys.argv[1]
    slot = int(sys.argv[2], 0) if len(sys.argv) > 2 else SLOT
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
    if user_sgpr != 2:
        errs.append(f"user SGPR count {user_sgpr} (kernarg pointer pair only)")
    if not (props & (1 << 3)):
        errs.append("kernarg segment pointer not enabled")
    if props & ~((1 << 3) | (1 << 10)) & 0x7FF:
        errs.append(f"extra user SGPR features 0x{props:x}")
    if not (rsrc2 & (1 << 7)):
        errs.append("TGID_X not enabled")
    if rsrc2 & ((1 << 8) | (1 << 9)):
        errs.append("TGID_Y/Z enabled (Plasm launches 1-D grids)")
    if rsrc2 & 1:
        errs.append("SCRATCH_EN set")
    if not (props & (1 << 10)):
        errs.append("not wave32")
    if rsrc1 & (1 << 21) == 0:
        pass  # DX10_CLAMP off is fine
    if rsrc1 & (1 << 23):
        errs.append("IEEE_MODE on (gfx11 kernels in this port run with IEEE_MODE 0, like the translated set)")
    vgpr = ((rsrc1 & 0x3F) + 1) * 8
    code = len(b) - 256
    if len(b) > slot:
        errs.append(f"blob {len(b)} B > slot {slot} B")
    waves = min(16, 1536 // vgpr)
    print(
        f"{path.rsplit('/', 1)[-1]}: code {code} B, VGPRs {vgpr} (waves/SIMD <= {waves}), "
        f"kernarg {karg} B, static LDS {lds_s} B, rsrc1 0x{rsrc1:08x} rsrc2 0x{rsrc2:08x} props 0x{props:04x}"
    )
    if errs:
        for e in errs:
            print("  DESCRIPTOR ERROR:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
