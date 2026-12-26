# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gfx12_pm4.py - the gfx12 PM4 packet fields the hot-swap backends emit, as the Linux driver defines them.

Reference, transcribed field by field (Linux drivers/gpu/drm/amd/amdgpu):

  nvd.h         PACKET3_ACQUIRE_MEM_GCR_CNTL_*  the GCR_CNTL dword of ACQUIRE_MEM
                PACKET3_RELEASE_MEM_*           the first two dwords of RELEASE_MEM
  gfx_v12_0.c   gfx_v12_0_emit_mem_sync         what gfx12 requests to make memory consistent
                gfx_v12_0_ring_emit_fence       the gfx12 fence

The device-model tests of both runtimes pass every ACQUIRE_MEM and RELEASE_MEM the real host code
queued through check_acquire_mem / check_fence, which compare each field with the definition here:
a mask that drops a bit, sets a reserved one or changes a field is reported by name. Run as a
script, this file checks the definitions against the numbers of the reference emitters.
"""

PACKET3_NOP = 0x10
PACKET3_DISPATCH_DIRECT = 0x15
PACKET3_EVENT_WRITE = 0x46
PACKET3_RELEASE_MEM = 0x49
PACKET3_ACQUIRE_MEM = 0x58
PACKET3_SET_SH_REG = 0x76


def packet3(op: int, count: int, shader_type: int = 0) -> int:
    """PACKET3 header: `count` is the number of body dwords minus one; bit 1 marks a compute packet."""
    return (3 << 30) | ((count & 0x3FFF) << 16) | ((op & 0xFF) << 8) | (shader_type << 1)


# --- ACQUIRE_MEM dword 7: GCR_CNTL [18:0] ----------------------------------------------------------------------------
# (name, lowest bit, width) in nvd.h order
GCR_FIELDS = (
    ("GLI_INV", 0, 2),  # 0 nop, 1 all, 2 range, 3 first/last
    ("GL1_RANGE", 2, 2),  # 0 all
    ("GLM_WB", 4, 1),
    ("GLM_INV", 5, 1),
    ("GLK_WB", 6, 1),
    ("GLK_INV", 7, 1),
    ("GLV_INV", 8, 1),
    ("GL1_INV", 9, 1),
    ("GL2_US", 10, 1),
    ("GL2_RANGE", 11, 2),  # 0 all
    ("GL2_DISCARD", 13, 1),
    ("GL2_INV", 14, 1),
    ("GL2_WB", 15, 1),
    ("SEQ", 16, 2),  # 0 parallel, 1 forward, 2 reverse
    ("RANGE_IS_PA", 18, 1),
)
GCR_WIDTH = 19
GLI_ALL = 1
SEQ_FORWARD = 1

# gfx_v12_0_emit_mem_sync: GL2_INV | GL2_WB | GLM_INV | GLM_WB | GL1_INV | GLV_INV | GLK_INV | GLI_INV(1)
GCR_MEM_SYNC = {"GL2_INV": 1, "GL2_WB": 1, "GLM_INV": 1, "GLM_WB": 1, "GL1_INV": 1, "GLV_INV": 1, "GLK_INV": 1,
                "GLI_INV": GLI_ALL}  # fmt: skip
# The system-scope acquire of the Plasm gfx1201 runtimes: every bit of the reference set, plus the two
# their barriers have always carried on this hardware (forward sequencing, scalar-cache write-back).
GCR_SYSTEM = {**GCR_MEM_SYNC, "SEQ": SEQ_FORWARD, "GLK_WB": 1}
# The agent-scope barrier between dispatches of one batch: the data caches a kernel writes.
GCR_AGENT = {"SEQ": SEQ_FORWARD, "GLV_INV": 1, "GLK_INV": 1, "GLK_WB": 1}

# --- RELEASE_MEM dword 1 and dword 2 ---------------------------------------------------------------------------------
RELEASE_DW1_FIELDS = (
    ("EVENT_TYPE", 0, 6),
    ("EVENT_INDEX", 8, 4),
    ("GCR_GLM_WB", 12, 1),
    ("GCR_GLM_INV", 13, 1),
    ("GCR_GLV_INV", 14, 1),
    ("GCR_GL1_INV", 15, 1),
    ("GCR_GL2_US", 16, 1),
    ("GCR_GL2_RANGE", 17, 2),
    ("GCR_GL2_DISCARD", 19, 1),
    ("GCR_GL2_INV", 20, 1),
    ("GCR_GL2_WB", 21, 1),
    ("GCR_SEQ", 22, 1),
    ("CACHE_POLICY", 25, 2),  # 3 bypass
    ("EXECUTE", 28, 1),
)
RELEASE_DW2_FIELDS = (
    ("DST_SEL", 16, 2),  # 0 memory
    ("INT_SEL", 24, 2),  # 0 no interrupt
    ("DATA_SEL", 29, 3),  # 2 write the 64-bit value
)
CACHE_FLUSH_AND_INV_TS_EVENT = 0x14
# gfx_v12_0_ring_emit_fence: GCR_SEQ | GCR_GL2_WB | CACHE_POLICY(3) | EVENT_TYPE(CACHE_FLUSH_AND_INV_TS_EVENT) |
# EVENT_INDEX(5). It writes L2 back and invalidates nothing.
FENCE_DW1 = {"GCR_SEQ": 1, "GCR_GL2_WB": 1, "CACHE_POLICY": 3, "EVENT_TYPE": CACHE_FLUSH_AND_INV_TS_EVENT,
             "EVENT_INDEX": 5}  # fmt: skip
FENCE_DW2 = {"DATA_SEL": 2, "INT_SEL": 0, "DST_SEL": 0}
BOTTOM_OF_PIPE_TS_EVENT = 0x28
# The dispatch profiler of kfd.asm (PLASM_KPROF_OUT): an end-of-pipe timestamp event without a cache
# operation, DATA_SEL 3 (the 64-bit GPU clock goes to the address).
TIMESTAMP_DW1 = {"EVENT_TYPE": BOTTOM_OF_PIPE_TS_EVENT, "EVENT_INDEX": 5}
TIMESTAMP_DW2 = {"DATA_SEL": 3, "INT_SEL": 0, "DST_SEL": 0}


def encode(fields: tuple, values: dict) -> int:
    word = 0
    known = {name for name, _lo, _width in fields}
    assert set(values) <= known, set(values) - known
    for name, lo, width in fields:
        value = values.get(name, 0)
        assert value < 1 << width, (name, value)
        word |= value << lo
    return word


def decode(fields: tuple, word: int) -> tuple[dict, int]:
    """(field values, bits of `word` that belong to no field)."""
    out, covered = {}, 0
    for name, lo, width in fields:
        mask = ((1 << width) - 1) << lo
        out[name] = (word & mask) >> lo
        covered |= mask
    return out, word & ~covered & 0xFFFFFFFF


def _diff(what: str, fields: tuple, word: int, want: dict) -> list[str]:
    got, stray = decode(fields, word)
    errors = [f"{what}: {name} = {got[name]}, must be {want.get(name, 0)}" for name, _lo, _w in fields
              if got[name] != want.get(name, 0)]  # fmt: skip
    if stray:
        errors.append(f"{what}: bits 0x{stray:08x} belong to no field")
    return errors


def check_acquire_mem(hdr: int, body: list[int], want: dict) -> list[str]:
    """Every difference between an ACQUIRE_MEM packet and the full-range acquire with GCR_CNTL == `want`."""
    if hdr & ~2 != packet3(PACKET3_ACQUIRE_MEM, 6) or len(body) != 7:
        return [f"ACQUIRE_MEM: header 0x{hdr:08x} with {len(body)} body dwords, must be 0xC0065800 with 7"]
    names = ("COHER_CNTL", "COHER_SIZE", "COHER_SIZE_HI", "COHER_BASE_LO", "COHER_BASE_HI", "POLL_INTERVAL")
    full_range = (0, 0xFFFFFFFF, 0x00FFFFFF, 0, 0, 10)
    errors = [
        f"ACQUIRE_MEM: {n} = 0x{got:x}, must be 0x{w:x}" for n, got, w in zip(names, body, full_range) if got != w
    ]
    return errors + _diff("ACQUIRE_MEM GCR_CNTL", GCR_FIELDS, body[6], want)


def check_fence(hdr: int, body: list[int], addr: int | None = None, seq: int | None = None) -> list[str]:
    """Every difference between a RELEASE_MEM packet and the gfx12 fence that writes the 64-bit `seq` to `addr`."""
    if hdr & ~2 != packet3(PACKET3_RELEASE_MEM, 6) or len(body) != 7:
        return [f"RELEASE_MEM: header 0x{hdr:08x} with {len(body)} body dwords, must be 0xC0064900 with 7"]
    errors = _diff("RELEASE_MEM dword 1", RELEASE_DW1_FIELDS, body[0], FENCE_DW1)
    errors += _diff("RELEASE_MEM dword 2", RELEASE_DW2_FIELDS, body[1], FENCE_DW2)
    got_addr, got_seq = body[2] | body[3] << 32, body[4] | body[5] << 32
    if got_addr & 7:
        errors.append(f"RELEASE_MEM: address 0x{got_addr:x} of a 64-bit write is not qword aligned")
    if addr is not None and got_addr != addr:
        errors.append(f"RELEASE_MEM: address 0x{got_addr:x}, must be 0x{addr:x}")
    if seq is not None and got_seq != seq:
        errors.append(f"RELEASE_MEM: value {got_seq}, must be {seq}")
    if body[6]:
        errors.append(f"RELEASE_MEM: last dword 0x{body[6]:x}, must be 0")
    return errors


def is_timestamp(body: list[int]) -> bool:
    """A RELEASE_MEM that stores the GPU clock (DATA_SEL 3), not a value of the sender: no fence."""
    return len(body) == 7 and decode(RELEASE_DW2_FIELDS, body[1])[0]["DATA_SEL"] == 3


def check_timestamp(hdr: int, body: list[int]) -> list[str]:
    """Every difference between a RELEASE_MEM packet and the profiler's timestamp packet."""
    if hdr & ~2 != packet3(PACKET3_RELEASE_MEM, 6) or len(body) != 7:
        return [f"RELEASE_MEM: header 0x{hdr:08x} with {len(body)} body dwords, must be 0xC0064900 with 7"]
    errors = _diff("RELEASE_MEM dword 1", RELEASE_DW1_FIELDS, body[0], TIMESTAMP_DW1)
    errors += _diff("RELEASE_MEM dword 2", RELEASE_DW2_FIELDS, body[1], TIMESTAMP_DW2)
    if (body[2] | body[3] << 32) & 7:
        errors.append(f"RELEASE_MEM: address 0x{body[2] | body[3] << 32:x} of a 64-bit write is not qword aligned")
    if any(body[4:]):
        errors.append(f"RELEASE_MEM: data dwords {[hex(d) for d in body[4:]]} of a timestamp, must be 0")
    return errors


def self_test() -> int:
    """The definitions against the numbers of the reference emitters, and the checks against known-bad packets."""
    assert encode(GCR_FIELDS, GCR_MEM_SYNC) == 0x0000C3B1, hex(encode(GCR_FIELDS, GCR_MEM_SYNC))
    assert encode(GCR_FIELDS, GCR_SYSTEM) == 0x0001C3F1 and encode(GCR_FIELDS, GCR_AGENT) == 0x000101C0
    assert all(GCR_SYSTEM[name] == value for name, value in GCR_MEM_SYNC.items()), "not a superset of the reference"
    assert sum(width for _n, _lo, width in GCR_FIELDS) == GCR_WIDTH and decode(GCR_FIELDS, 0x7FFFF)[1] == 0
    assert encode(RELEASE_DW1_FIELDS, FENCE_DW1) == 0x06600514 and encode(RELEASE_DW2_FIELDS, FENCE_DW2) == 0x40000000
    assert packet3(PACKET3_ACQUIRE_MEM, 6) == 0xC0065800 and packet3(PACKET3_RELEASE_MEM, 6) == 0xC0064900
    full = [0, 0xFFFFFFFF, 0x00FFFFFF, 0, 0, 10]
    checks = 6
    assert check_acquire_mem(0xC0065800, full + [0x0001C3F1], GCR_SYSTEM) == []
    assert check_acquire_mem(0xC0065800, full + [0x0000C3B1], GCR_MEM_SYNC) == []
    assert check_acquire_mem(0xC0065800, full + [0x000101C0], GCR_AGENT) == []
    # 0x0001C1C1 as "system": three reference bits are missing, each named
    old = check_acquire_mem(0xC0065800, full + [0x0001C1C1], GCR_SYSTEM)
    assert sorted(e.split(": ")[1].split(" ")[0] for e in old) == ["GL1_INV", "GLM_INV", "GLM_WB"], old
    # one bit at a time: dropping any bit of the system mask, or adding any other, is reported
    for bit in range(32):
        errors = check_acquire_mem(0xC0065800, full + [0x0001C3F1 ^ (1 << bit)], GCR_SYSTEM)
        assert len(errors) == 1, (bit, errors)
        checks += 1
    for i, value in enumerate((1, 0xFFFFFFFE, 0x00FFFFFE, 4096, 1, 11)):
        body = full + [0x0001C3F1]
        body[i] = value
        assert len(check_acquire_mem(0xC0065800, body, GCR_SYSTEM)) == 1, i
        checks += 1
    assert check_acquire_mem(0xC0055800, full + [0x0001C3F1], GCR_SYSTEM) and check_acquire_mem(0xC0065800, full, {})
    fence = [0x06600514, 0x40000000, 0x1000, 0x80, 7, 0, 0]
    assert check_fence(0xC0064900, fence, 0x80_0000_1000, 7) == []
    for i, value in ((0, 0x06700514), (0, 0x06603514), (0, 0x06600414), (0, 0x04600514), (0, 0x16600514),
                     (0, 0x06600515), (1, 0x20000000), (1, 0x42000000), (1, 0x40010000), (2, 0x1004), (4, 8), (6, 1)):  # fmt: skip
        body = list(fence)
        body[i] = value
        assert check_fence(0xC0064900, body, 0x80_0000_1000, 7), (i, hex(value))
        checks += 1
    # GL2_INV in a fence (what the old comments claimed): it is a different packet
    assert "GCR_GL2_INV" in check_fence(0xC0064900, [0x06700514, *fence[1:]], 0x80_0000_1000, 7)[0]
    # the profiler's timestamp packet (PM4_RELEASE_MEM_TS_DW1 / _DW2 of kfd.asm), and what is not one
    assert encode(RELEASE_DW1_FIELDS, TIMESTAMP_DW1) == 0x00000528
    assert encode(RELEASE_DW2_FIELDS, TIMESTAMP_DW2) == 0x60000000
    stamp = [0x00000528, 0x60000000, 0x1008, 0x80, 0, 0, 0]
    assert is_timestamp(stamp) and not is_timestamp(fence) and check_timestamp(0xC0064900, stamp) == []
    for i, value in ((0, 0x00000514), (0, 0x00200528), (0, 0x00000428), (1, 0x61000000), (2, 0x100C), (4, 1), (6, 1)):
        body = list(stamp)
        body[i] = value
        assert check_timestamp(0xC0064900, body), (i, hex(value))
        checks += 1
    assert check_fence(0xC0064900, stamp, 0x80_0000_1008, 0) and check_timestamp(0xC0064900, fence)
    return checks + 13


if __name__ == "__main__":
    print(f"gfx12 PM4 field definitions PASS ({self_test()} checks against the Linux gfx12 emitters)")
