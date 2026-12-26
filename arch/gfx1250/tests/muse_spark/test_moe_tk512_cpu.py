# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU-only build, descriptor, disassembly, and persistent-loop checks for MoE TK512 kernels."""

import os
import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
ISA = ROOT / "toolchain/isa"
SERVING = ROOT / "arch/gfx1250/engines/muse_spark/serving"
KERNELS = SERVING / "kernels"


def find_llvm_mc():
    for cand in (
        os.getenv("LLVM_MC"),
        "/opt/rocm/lib/llvm/bin/llvm-mc",
        "/opt/rocm/llvm/bin/llvm-mc",
        "llvm-mc",
    ):
        if cand and shutil.which(cand):
            info = subprocess.run(  # noqa: PLW1510
                [cand, "--triple=amdgcn", "--mcpu=help"],
                input="",
                capture_output=True,
                text=True,
            )
            if "gfx1250" in info.stderr + info.stdout:
                return cand
    return None


def check_kdesc(data: bytes, exp_lds: int, exp_ka: int, exp_vgprs: int):
    assert len(data) > 256
    assert (len(data) - 256) % 4 == 0
    w = struct.unpack("<16I", data[:64])
    assert w[0] == exp_lds, f"LDS mismatch: {w[0]} != {exp_lds}"
    assert w[1] == 0, f"private_segment_fixed_size != 0: {w[1]}"
    assert w[2] == exp_ka, f"kernarg_size mismatch: {w[2]} != {exp_ka}"
    assert w[4] == 256 and w[5] == 0, f"entry offset mismatch: {w[4]}, {w[5]}"
    assert w[13] == 0x84 and (w[14] & 0xFFFF) == 0x0408
    gran = w[12] & 0x3F
    assert (gran + 1) * 8 == exp_vgprs, f"VGPR gran mismatch: {(gran + 1) * 8} != {exp_vgprs}"


def disassemble_instructions(llvm_mc: str, body: bytes):
    hex_in = " ".join(f"0x{b:02x}" for b in body)
    proc = subprocess.run(
        [llvm_mc, "--triple=amdgcn", "--mcpu=gfx1250", "--disassemble", "--show-encoding"],
        input=hex_in,
        text=True,
        capture_output=True,
        check=True,
    )
    assert not proc.stderr.strip(), f"llvm-mc errors: {proc.stderr}"
    ins = {}
    pc = 256
    for line in proc.stdout.splitlines():
        if "; encoding: [" in line:
            op, enc = line.split("; encoding: [")
            ins[pc] = op.strip()
            pc += len(enc.partition("]")[0].split(","))
    assert pc == len(body) + 256, f"decoded {pc - 256} != {len(body)}"
    return proc.stdout, ins


# (filename, expected_lds, expected_ka, expected_vgprs, n_tile, persist_wgs)
CASES = [
    ("k_cb_moe_gu_mxfp4_persist_tk512.asm", 34816, 112, 96, 32, 2560),
    ("k_cb_moe_dn_mxfp4_persist_tk512.asm", 43008, 96, 64, 64, 1024),
]


@pytest.mark.parametrize("name,exp_lds,exp_ka,exp_vgprs,width,grid", CASES)
def test_moe_tk512_kernel(tmp_path, name, exp_lds, exp_ka, exp_vgprs, width, grid):
    nasm = shutil.which("nasm")
    if not nasm:
        pytest.skip("requires nasm")
    src = KERNELS / name
    out = tmp_path / f"{src.stem}.bin"
    res = subprocess.run(
        [
            nasm,
            "-f",
            "bin",
            "-Wall",
            "-Werror",
            "-w-unknown-warning",
            f"-I{ISA}/",
            "-DGFX1250_STRICT=1",
            "-DMS_SPX_TP4",
            str(src),
            "-o",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert not res.stderr.strip(), f"NASM emitted warnings: {res.stderr}"

    data = out.read_bytes()
    check_kdesc(data, exp_lds, exp_ka, exp_vgprs)

    llvm_mc = find_llvm_mc()
    if not llvm_mc:
        pytest.skip("requires llvm-mc with gfx1250 support")

    stdout, ins = disassemble_instructions(llvm_mc, data[256:])

    vs = [int(x) for x in re.findall(r"\bv(\d+)\b", stdout)]
    for lo, hi in re.findall(r"\bv\[(\d+):(\d+)\]", stdout):
        vs.extend([int(lo), int(hi)])
    assert max(vs) < exp_vgprs, f"max VGPR v{max(vs)} >= declared {exp_vgprs}"

    if "gu_mxfp4" in name:
        # Zero-LDS DPP epilogue checks
        assert "v_permlane16_swap_b32" in stdout
        assert "v_max_num_f32_dpp" in stdout
        assert "s_bitcmp0_b32" in stdout
        assert "ds_store_b32" not in stdout
        assert "ds_bpermute_b32" not in stdout

    # Verify persistent task loop bounds and full tile coverage
    shifts = [
        (pc, match[1], int(match[2]))
        for pc, op in ins.items()
        if (match := re.fullmatch(r"s_lshr_b32 (s\d+), s2, (\d+)", op))
    ]
    assert len(shifts) == 2, f"expected 2 slot shifts, got {shifts}"
    (entry, slot, first), (end, dest, repeat) = shifts
    assert 1 << first == 4096 // width
    assert dest == "s4"
    assert ins[end - 12].startswith("s_mov_b32 s4, ")
    assert int(ins[end - 12].split(", ")[1], 0) == grid
    assert ins[end - 4] == "s_add_co_u32 s2, s2, s4"
    assert ins[end + 4].startswith("s_cmp_lt_u32 s4, ")
    bound = ins[end + 4].split(", ")[1]
    assert any(op == f"s_cmp_lt_u32 {slot}, {bound}" for pc, op in ins.items() if entry < pc <= entry + 40)
    assert ins[end + 8].startswith("s_cbranch_scc1 ")
    offset = int(ins[end + 8].split()[-1], 0)
    if offset >= 32768:
        offset -= 65536
    assert end + 12 + offset * 4 <= entry

    for live in range(2113):
        tasks = live * (4096 // width)
        marks = bytearray(tasks)
        for start in range(min(tasks, grid)):
            marks[start] = 1
            stop = min(tasks, live << repeat)
            if start + grid < stop:
                count = (stop - 1 - start) // grid
                marks[start + grid : stop : grid] = b"\x01" * count
        missing = marks.count(0)
        assert not missing, f"{live} live tiles: {missing} of {tasks} tasks skipped"


@pytest.mark.parametrize("tp4_flags", [("-DMS_SPX_TP4",), ()])
def test_muse_batch_host_assembly_and_geometry(tmp_path, tp4_flags):
    nasm = shutil.which("nasm")
    if not nasm:
        pytest.skip("requires nasm")
    out = tmp_path / "muse_batch_816b.o"
    res = subprocess.run(
        [
            nasm,
            "-f",
            "elf64",
            "-Wall",
            "-Werror",
            "-w-unknown-warning",
            "-w-reloc-rel",
            "-w-reloc-abs",
            f"-I{ISA}/",
            f"-I{ROOT / 'arch/gfx1250/runtime'}/",
            f"-I{ROOT / 'tools/prof'}/",
            f"-I{ROOT / 'serving'}/",
            "-I.",
            *tp4_flags,
            "muse_batch_816b.asm",
            "-o",
            str(out),
        ],
        cwd=SERVING,
        capture_output=True,
        text=True,
        check=True,
    )
    assert not res.stderr.strip(), f"NASM emitted warnings: {res.stderr}"
    assert out.stat().st_size > 0

    batch_asm = (SERVING / "muse_batch_816b.asm").read_text()
    assert "k_cb_moe_gu_mxfp4_persist_tk512.bin" in batch_asm
    assert "k_cb_moe_dn_mxfp4_persist_tk512.bin" in batch_asm
    assert "mov     ecx, (2560 * 32)" in batch_asm
    assert "mov     r9d, 34816" in batch_asm
    assert "call    cb_pick_v14_e1_dn_wgs_lds" in batch_asm
    # Run only the isolated integer geometry helper. No loader or device calls.
    start = batch_asm.index("cb_pick_moe_dn_wgs_lds:")
    end = batch_asm.index("cb_v11_dn_wgs:", start)
    helper = batch_asm[start:end]
    assert "call" not in helper
    obj, binary = tmp_path / "dn.o", tmp_path / "dn"
    asm = tmp_path / "dn.asm"
    asm.write_text(
        """bits 64
default rel
section .data
cb_moe_tk512_mode: dd 1
cb_moe_dn_v11_mode: dd 0
section .text
global _start
_start:
    call cb_pick_moe_dn_wgs_lds
    mov edi, 1
    cmp edx, 1024
    jne finish
    cmp ecx, (1024 * 64)
    jne finish
    cmp r8d, 64
    jne finish
%ifdef MS_SPX_TP4
    cmp r9d, 43008
%else
    cmp r9d, 45056
%endif
    jne finish
    xor edi, edi
finish:
    mov eax, 60
    syscall
"""
        + helper
    )
    subprocess.run([nasm, "-f", "elf64", *tp4_flags, asm, "-o", obj], check=True)
    subprocess.run(["ld", "-z", "noexecstack", "-o", binary, obj], check=True)
    subprocess.run([binary], check=True, timeout=3)
