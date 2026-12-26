# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""lds.py: LDS map (DESIGN.md 4, V0.md 3). The packet always asks for SIZE bytes, so a CU holds one workgroup."""

from dataclasses import dataclass

SIZE = 327680

# ---- CTRL, zeroed at entry
CTRL = 0x000
DEAD = 0x000
RED = 0x080  # red[4] {u32 cnt, u32 gen}, 16 B apart
CNT = {"T8CNT": 0x0C0, "XINCNT": 0x0C4, "TSUMCNT": 0x0C8, "ATQCNT": 0x0CC, "PXCNT": 0x0E0, "PXGO": 0x0E4}
ATOFLAG = 0x0D0  # [4]
SLOT = 0x100  # [16] {u32 landed = belt line + 1, u32 readers}
TSUM = 0x700  # [2][8][16 B]
ZROW = 0x800  # 256 B of zeros
AMASK = 0x900  # u64
# used by the phases beside the names here: 0x0E8 XINREL (qkv.py), 0x0EC P3DONE (merge.py), 0x908 YDONE (P12 -> P13), 0x42800 + 8,320 B new K, V rows (P3)
CTRL_SIZE = 4096
# ---- TAB
TAB = 0x1000
T8W, RMASK, PICK, T8E = TAB, TAB + 0x800, TAB + 0xA00, TAB + 0x1A00  # RMASK is zeroed at entry, too
# ---- belt
BELT, SLOTB, NSLOT = 0x4000, 9216, 16
ROWB = 544  # LDS row stride of a 16 x 512 B cell (16 B of padding after every 256)


def slot(k, par):
    """slot number of loader k, parity of the belt line"""
    return 2 * k + par


@dataclass(frozen=True)
class Area:
    name: str
    at: int
    size: int


BANK = (Area("BANK0", 0x28000, 16384), Area("BANK1", 0x2C000, 16384))
YR = Area("YR", 0x30000, 16384)  # V0: P12 -> P13, 128 routes x 32 columns F32
XIN = Area("XIN", 0x30000, 16384)  # x 4 tiles in DESIGN.md; T = 1 here
XE = Area("XE", 0x40000, 8448)
ATQ = Area("ATQ", 0x28000, 34816)
ATKV = Area("ATKV", 0x30800, 8192)
ATO = Area("ATO", 0x32800, 65536)
AREAS = {a.name: a for a in (*BANK, YR, XIN, XE, ATQ, ATKV, ATO)}


def check(names, where):
    """areas of one phase must not overlap"""
    a = sorted((AREAS[n] for n in names), key=lambda x: x.at)
    for x, y in zip(a, a[1:]):  # noqa: RUF007
        assert x.at + x.size <= y.at, f"{where}: LDS areas {x.name} and {y.name} overlap"


assert BELT + NSLOT * SLOTB == BANK[0].at and all(a.at + a.size <= SIZE for a in AREAS.values())
