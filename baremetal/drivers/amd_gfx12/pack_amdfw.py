#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Pack Navi 48 (gfx1201) AMD firmware blobs from /lib/firmware/amdgpu/ into a
single indexed AMDFW.DAT bundle for bare-metal UEFI loading (M1-AMD).

Binary format (little-endian):
  Header (64 bytes):
    +0   4B  magic        = b'AMDF' (0x46444D41)
    +4   4B  version      = 1
    +8   4B  num_entries
    +12  4B  total_size   (bytes)
    +16  4B  payload_crc  (IEEE CRC32 of bytes [64..total_size])
    +20  4B  data_offset  (4096-aligned start of first blob)
    +24 40B  reserved (0)

  Entry[i] (64 bytes, starting at offset 64):
    +0  24B  name (NUL-padded ASCII)
    +24  4B  fw_id
    +28  4B  psp_fw_type (GFX_FW_TYPE_* enum, 0 if N/A)
    +32  4B  file_offset (4096-aligned offset in AMDFW.DAT)
    +36  4B  total_len   (full decompressed .bin size)
    +40  4B  ucode_off   (common_firmware_header.ucode_array_offset_bytes)
    +44  4B  ucode_len   (common_firmware_header.ucode_size_bytes)
    +48  4B  ucode_ver   (common_firmware_header.ucode_version)
    +52  4B  blob_crc32  (IEEE CRC32 of full blob)
    +56  8B  reserved (0)
"""

import argparse
import struct
import subprocess
import sys
import zlib
from pathlib import Path

AMDFW_MAGIC = 0x46444D41  # 'AMDF'
AMDFW_VERSION = 1

# (fw_id, short_name, filename_stem, psp_gfx_fw_type)
NAVI48_BLOBS = [
    (1, "psp_sos", "psp_14_0_3_sos", 0),
    (2, "gc_toc", "gc_12_0_1_toc", 0),
    (3, "gc_imu", "gc_12_0_1_imu", 68),  # GFX_FW_TYPE_IMU_I
    (4, "gc_rlc", "gc_12_0_1_rlc", 8),  # GFX_FW_TYPE_RLC_G
    (5, "smu", "smu_14_0_3", 18),  # GFX_FW_TYPE_SMU
    (6, "sdma0", "sdma_7_0_1", 9),  # GFX_FW_TYPE_SDMA0
    (7, "gc_mec", "gc_12_0_1_mec", 4),  # GFX_FW_TYPE_CP_MEC
    (8, "gc_me", "gc_12_0_1_me", 1),  # GFX_FW_TYPE_CP_ME
    (9, "gc_pfp", "gc_12_0_1_pfp", 2),  # GFX_FW_TYPE_CP_PFP
    (10, "gc_mes", "gc_12_0_1_mes", 33),  # GFX_FW_TYPE_CP_MES
    (11, "gc_mes1", "gc_12_0_1_mes1", 81),  # GFX_FW_TYPE_CP_MES_KIQ
    (12, "gc_uni_mes", "gc_12_0_1_uni_mes", 33),  # Unified MES
    (13, "psp_ta", "psp_14_0_3_ta", 0),
]


def load_fw_blob(fw_dir: Path, stem: str) -> bytes:
    zst = fw_dir / f"{stem}.bin.zst"
    raw_bin = fw_dir / f"{stem}.bin"
    if zst.exists():
        return subprocess.check_output(["zstdcat", str(zst)])
    if raw_bin.exists():
        return raw_bin.read_bytes()
    raise FileNotFoundError(f"Missing firmware blob {zst} or {raw_bin}")


def align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def pack_amdfw(fw_dir: Path, out_path: Path, optional_missing: bool = False) -> None:
    blobs = []
    for fw_id, short_name, stem, psp_type in NAVI48_BLOBS:
        try:
            raw = load_fw_blob(fw_dir, stem)
        except FileNotFoundError:
            if optional_missing:
                continue
            raise
        if len(raw) < 32:
            raise ValueError(f"{stem}: too small ({len(raw)} bytes)")
        (
            _size_bytes,
            _hdr_sz,
            _hmaj,
            _hmin,
            _ipmaj,
            _ipmin,
            ucode_ver,
            ucode_sz,
            ucode_off,
            _hdr_crc,
        ) = struct.unpack_from("<IIHHHHIIII", raw, 0)
        blobs.append(
            {
                "fw_id": fw_id,
                "name": short_name,
                "stem": stem,
                "psp_type": psp_type,
                "raw": raw,
                "ucode_off": ucode_off,
                "ucode_len": ucode_sz,
                "ucode_ver": ucode_ver,
                "crc32": zlib.crc32(raw) & 0xFFFFFFFF,
            }
        )

    num_entries = len(blobs)
    header_size = 64
    table_size = num_entries * 64
    data_offset = align_up(header_size + table_size, 4096)

    cur_off = data_offset
    entry_bytes = bytearray()
    data_chunks = []

    for b in blobs:
        file_off = cur_off
        raw = b["raw"]
        padded_len = align_up(len(raw), 4096)
        name_b = b["name"].encode("ascii")[:23].ljust(24, b"\x00")
        entry = struct.pack(
            "<24sIIIIIIIIQ",
            name_b,
            b["fw_id"],
            b["psp_type"],
            file_off,
            len(raw),
            b["ucode_off"],
            b["ucode_len"],
            b["ucode_ver"],
            b["crc32"],
            0,
        )
        assert len(entry) == 64
        entry_bytes.extend(entry)
        data_chunks.append((file_off, raw, padded_len))
        cur_off += padded_len

    total_size = cur_off
    out = bytearray(total_size)
    out[64 : 64 + len(entry_bytes)] = entry_bytes
    for file_off, raw, _ in data_chunks:
        out[file_off : file_off + len(raw)] = raw

    payload_crc = zlib.crc32(memoryview(out)[64:]) & 0xFFFFFFFF
    hdr = struct.pack(
        "<IIIIII40s",
        AMDFW_MAGIC,
        AMDFW_VERSION,
        num_entries,
        total_size,
        payload_crc,
        data_offset,
        b"\x00" * 40,
    )
    assert len(hdr) == 64
    out[0:64] = hdr

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(out)
    print(f"Packed {num_entries} Navi 48 firmware blobs -> {out_path} ({total_size} bytes, CRC32=0x{payload_crc:08x})")
    for b in blobs:
        print(
            f"  [{b['fw_id']:2d}] {b['name']:12s} type={b['psp_type']:2d} "
            f"len={len(b['raw']):7d} ucode={b['ucode_len']:7d} "
            f"off={b['ucode_off']:4d} ver=0x{b['ucode_ver']:08x}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack Navi 48 AMDFW.DAT firmware bundle")
    ap.add_argument(
        "--fw-dir",
        type=Path,
        default=Path("/lib/firmware/amdgpu"),
        help="Source firmware directory (default: /lib/firmware/amdgpu)",
    )
    ap.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("build/AMDFW.DAT"),
        help="Output AMDFW.DAT path (default: build/AMDFW.DAT)",
    )
    ap.add_argument(
        "--optional-missing",
        action="store_true",
        help="Skip missing optional blobs instead of failing",
    )
    args = ap.parse_args()
    pack_amdfw(args.fw_dir, args.output, optional_missing=args.optional_missing)
    return 0


if __name__ == "__main__":
    sys.exit(main())
