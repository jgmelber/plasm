# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Verify Muse serving MoE kernel slot bounds match host CB_MAX_TILES."""

import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
ENGINE = ROOT / "arch/gfx1250/engines/muse_spark"
SERVING = ENGINE / "serving"
CONSTS = SERVING / "muse_batch_consts.inc"
MUSE_CONSTS = ENGINE / "muse_consts.inc"
BATCH_ASM = SERVING / "muse_batch_816b.asm"

FIXED_SLOT_MOE_KERNELS = (
    "k_prefill_moe_gu_bf16.bin",
    "k_prefill_moe_dn_bf16.bin",
    "k_prefill_moe_gu_mxfp4.bin",
    "k_prefill_moe_dn_mxfp4.bin",
    "k_cb_moe_gu_mxfp4.bin",
)


def parse_serving_consts(tp4: bool) -> dict[str, int]:
    """Extract CB_MAX_M, CB_MAX_TILES, and MS_EXPERTS_PER_GPU for TP4 or TP8."""

    def eval_ifdef_file(path: Path) -> dict[str, int]:
        vals: dict[str, int] = {}
        stack: list[tuple[bool, bool]] = []
        for raw in path.read_text().splitlines():
            line = raw.split(";", 1)[0].strip()
            if not line:
                continue
            if line.startswith("%ifdef "):
                sym = line.split()[1]
                active = tp4 if sym == "MS_SPX_TP4" else False
                parent = all(a for a, _ in stack)
                stack.append((parent and active, active))
                continue
            if line.startswith("%ifndef "):
                sym = line.split()[1]
                active = (not tp4) if sym == "MS_SPX_TP4" else True
                parent = all(a for a, _ in stack)
                stack.append((parent and active, active))
                continue
            if line == "%else":
                prev_eff, prev_cond = stack.pop()  # noqa: RUF059
                parent = all(a for a, _ in stack)
                stack.append((parent and (not prev_cond), not prev_cond))
                continue
            if line == "%endif":
                if stack:
                    stack.pop()
                continue
            if stack and not all(a for a, _ in stack):
                continue
            m = re.match(r"%define\s+([A-Z0-9_]+)\s+((?:0x[0-9a-fA-F]+|\d+))", line)
            if m:
                vals[m.group(1)] = int(m.group(2), 0)
        return vals

    cb = eval_ifdef_file(CONSTS)
    ms = eval_ifdef_file(MUSE_CONSTS)
    return {
        "CB_MAX_M": cb["CB_MAX_M"],
        "CB_MAX_TILES": cb["CB_MAX_TILES"],
        "MS_EXPERTS_PER_GPU": ms["MS_EXPERTS_PER_GPU"],
    }


def find_const_slot_exit_guards(image: bytes) -> list[tuple[int, int]]:
    """Decode GFX1250 code section for constant-bounded `slot < K` early-exit guards.

    Matches both:
      1) s_mov_b32 sD, lit32 ; s_cmp_lt_u32 sSlot, sD ; s_cbranch_scc1 +1 ; s_endpgm
      2) s_cmp_lt_u32 sSlot, inline_imm(0..64) ; s_cbranch_scc1 +1 ; s_endpgm
    Returns list of (code_byte_offset, bound).
    """
    code = image[256:]
    n = len(code) // 4
    words = struct.unpack(f"<{n}I", code[: n * 4])
    guards: list[tuple[int, int]] = []
    for i in range(n - 2):
        w_cmp = words[i]
        w_br = words[i + 1]
        w_end = words[i + 2]
        if (w_cmp & 0xFFFF0000) != 0xBF0A0000:
            continue
        if w_br != 0xBFA20001 or w_end != 0xBFB00000:
            continue
        src1 = (w_cmp >> 8) & 0xFF
        # Inline integer constant 0..64 is encoded as 0x80..0xC0.
        if 0x80 <= src1 <= 0xC0:
            guards.append((i * 4, src1 - 0x80))
            continue
        # Preceding s_mov_b32 sD, lit32 loading src1.
        if src1 < 128 and i >= 2:
            w_mov = words[i - 2]
            if w_mov == (0xBE8000FF | (src1 << 16)):
                guards.append(((i - 2) * 4, words[i - 1]))
    return guards


@pytest.fixture(scope="module", params=[1, 0], ids=["tp4", "tp8"])
def built_serving_moe_bins(request, tmp_path_factory):
    for tool in ("make", "nasm"):
        if not shutil.which(tool):
            pytest.skip(f"requires {tool}")
    tp4 = bool(request.param)
    out = tmp_path_factory.mktemp(f"moe_slots_tp{'4' if tp4 else '8'}")
    subprocess.run(
        [
            "make",
            "-s",
            "-j4",
            "ARCH=gfx1250-strict",
            f"SPX_TP4={request.param}",
            f"BUILD={out}",
            "kernels",
        ],
        cwd=SERVING,
        check=True,
    )
    bins = sorted(out.glob("*moe*.bin"))
    assert bins, "no serving MoE kernel binaries built"
    return tp4, parse_serving_consts(tp4), bins


def test_host_max_tiles_covers_worst_case():
    for tp4 in (True, False):
        c = parse_serving_consts(tp4)
        worst = ((c["CB_MAX_M"] * 8 + 15) >> 4) + c["MS_EXPERTS_PER_GPU"]
        assert worst <= c["CB_MAX_TILES"], (tp4, worst, c)


def test_all_serving_moe_kernels_slot_guard_covers_cb_max_tiles(built_serving_moe_bins):
    tp4, consts, bins = built_serving_moe_bins
    limit = consts["CB_MAX_TILES"]
    by_name = {p.name: p for p in bins}
    assert set(FIXED_SLOT_MOE_KERNELS).issubset(by_name), set(FIXED_SLOT_MOE_KERNELS) - set(by_name)

    too_small = {}
    for p in bins:
        guards = find_const_slot_exit_guards(p.read_bytes())
        # Ignore small loop/expert-count guards only if not a slot-table guard;
        # every serving MoE constant early-exit guard must cover CB_MAX_TILES.
        bad = [(off, b) for off, b in guards if b < limit]
        if bad:
            too_small[p.name] = bad
        if p.name in FIXED_SLOT_MOE_KERNELS:
            assert any(b == limit for _, b in guards), f"{p.name} (tp4={tp4}) expected guard == {limit}, got {guards}"
    assert not too_small, f"serving MoE kernels with slot guard < CB_MAX_TILES ({limit}): {too_small}"


def test_host_rejects_tile_overflow_instead_of_clamping(tmp_path):
    if not shutil.which("nasm"):
        pytest.skip("requires nasm")
    src = BATCH_ASM.read_text()
    # Runtime path must reject num_moe_slots > CB_MAX_TILES with .err_inval.
    assert "cmp     ecx, CB_MAX_TILES\n    ja      .err_inval" in src
    assert "num_moe_slots = min(CB_MAX_TILES" not in src

    # Compile-time %if guard must fail if CB_MAX_TILES is lowered below worst-case M16 bound.
    bad_inc = tmp_path / "bad_consts.inc"
    bad_inc.write_text(
        CONSTS.read_text().replace("%define CB_MAX_TILES            2112", "%define CB_MAX_TILES            576")
    )
    bad_asm = tmp_path / "muse_batch_816b_bad.asm"
    bad_asm.write_text(src.replace('%include "muse_batch_consts.inc"', f'%include "{bad_inc}"'))
    res = subprocess.run(  # noqa: PLW1510
        [
            "nasm",
            "-f",
            "elf64",
            "-Wall",
            "-Werror",
            "-w-unknown-warning",
            "-w-reloc-rel",
            "-w-reloc-abs",
            "-DMS_SPX_TP4",
            f"-I{SERVING}",
            f"-I{ROOT}/serving",
            f"-I{ROOT}/toolchain/isa/",
            f"-I{ROOT}/arch/gfx1250/runtime/",
            f"-I{ROOT}/tools/prof/",
            str(bad_asm),
            "-o",
            str(tmp_path / "bad.o"),
        ],
        cwd=SERVING,
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "CB_MAX_TILES" in (res.stderr + res.stdout)
