#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Report possible CDNA2 / gfx90a hazards in plasm kernel blobs; warnings are nonfatal.

Take the shortest issue distance along direct SOPP branches, including back
edges. Infeasible paths and hardware stalls can cause false positives. No
indirect control flow, register indexing, general implicit operands, memory
completion or proof of hazard freedom. DS shuffle advice is optional.

LLVM AMDGPU GCNHazardRecognizer.cpp (gfx90a):
  1388-1440 VALU SGPR -> VMEM, VGPR/EXEC -> DPP
  1458-1480 setreg/getreg; 597-605,1918-1923 SALU M0 -> LDS DMA
  3435-3640 MFMA -> MFMA and legacy VALU/EXEC -> MFMA
  3768-4060 MFMA and DOT -> VALU or memory (RAW, WAW, srcC WAR)
"""

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from cdna2_check import OBJDUMP, disassemble, invalid_nop

REG = re.compile(r"\b([vas])(?:\[(\d+):(\d+)\]|(\d+)\b)|\b(m0|exec|vcc)(?:_lo|_hi)?\b")
MATRIX = "v_mfma_"
VMEM = ("global_", "flat_", "buffer_", "tbuffer_", "scratch_", "image_")
MEMORY = (*VMEM, "ds_", "exp")


def registers(text):
    result = set()
    for kind, start, end, single, special in REG.findall(text):
        if special:
            result.add(special)
        elif single:
            result.add(kind + single)
        else:
            result.update(kind + str(index) for index in range(int(start), int(end) + 1))
    return frozenset(result)


def passes(op):
    """LLVM SISchedule.td:256-278 SIDPFullSpeedModel."""
    if "_4x4x" in op:
        return 4 if "_f64_" in op else 2
    if "_16x16x" in op:
        return 8
    if "_32x32x" in op:
        return 16
    raise ValueError(f"unknown matrix shape: {op}")


@dataclass
class Instruction:
    offset: int
    op: str
    dest: set
    sources: list
    states: int
    successors: list


def parse(offset, asm):
    op, _, text = asm.partition(" ")
    args = [registers(arg) for arg in text.split(",")]
    dest = set()
    if op.startswith(("s_setreg", "s_getreg")):
        match = re.search(r"hwreg\((\w+)", text)
        if match:
            hwreg = "hwreg:" + match[1]
            if op.startswith("s_setreg"):
                dest.add(hwreg)
            args.append({hwreg})
    writes_m0 = (
        op.startswith("s_")
        and "m0" in args[0]
        and not op.startswith(("s_cmp", "s_bitcmp", "s_store", "s_buffer_store", "s_set_gpr_idx"))
    )
    dma = op.startswith(VMEM) and " lds" in text
    ds_result = op.startswith(
        ("ds_read", "ds_swizzle", "ds_permute", "ds_bpermute", "ds_append", "ds_consume", "ds_ordered_count")
    ) or (op.startswith("ds_") and "_rtn_" in op)
    if writes_m0 or ds_result or op.startswith(("v_", "s_getreg")):
        dest.update(args.pop(0))
    elif op.startswith(VMEM) and not dma and ("_load_" in op or "_atomic_" in op and " glc" in text):
        dest.update(args[0])
        if "_load_" in op or op.startswith(("flat_", "global_")):
            args.pop(0)
    if op.startswith("v_cmpx"):
        dest.add("exec")
    if "_dpp" in op or op.startswith(MATRIX):
        args.append({"exec"})
    if dma:
        args.append({"m0"})
    if op.startswith(("v_add_co_", "v_sub_co_", "v_addc_co_", "v_subb_co_")) and args:
        dest.update(args.pop(0))
    if op.startswith(("v_fmac_", "v_mac_", "v_dot2c_", "v_dot4c_")):
        args.append(dest)
    states = 1 + int(text, 0) if op == "s_nop" else 1
    return Instruction(offset, op, dest, args, states, [])


def matrix_wait(writer, op, src_c=False, memory=False):
    count = passes(writer)
    if "_f64_" in writer:
        if src_c:
            return (4 if count == 4 else 9) if "_f64_" in op else 0
        if memory:
            return 9 if count == 4 else 18
        return 6 if count == 4 else 11
    return count + int("_f64_" in op) if src_c else count + 3


def dependencies(prev, inst, advisory):
    """Yield (hazard kind, overlapping registers, required issue slots)."""
    op = inst.op
    matrix = op.startswith(MATRIX)
    memory = op.startswith(MEMORY)
    if prev.op.startswith(MATRIX) and not matrix and (memory or op.startswith("v_")):
        yield "WAW", prev.dest & inst.dest, matrix_wait(prev.op, op)
        if "_f64_" not in prev.op:
            yield "WAR srcC", prev.sources[2] & inst.dest, passes(prev.op) - 1
        elif op.startswith(("v_fma_f64", "v_fmac_f64")):
            yield "DGEMM", {"FMA"}, 2
    if prev.op.startswith("v_dot") and not matrix and (memory or op.startswith("v_")) and prev.op != op:
        yield "WAW", prev.dest & inst.dest, 3
    for index, source in enumerate(inst.sources):
        overlap = source & prev.dest
        if not overlap:
            continue
        kind = "RAW src" + "ABC"[index] if matrix and index < 3 else "RAW"
        if prev.op.startswith(MATRIX) and (memory or op.startswith("v_")):
            src_c = matrix and index == 2
            if src_c and prev.dest == source:
                needed = 4 if "_f64_4x4x" in prev.op and "_f64_4x4x" in op else 0
            else:
                needed = matrix_wait(prev.op, op, src_c, memory)
        elif prev.op.startswith("v_dot") and not matrix and (memory or op.startswith("v_")):
            needed = 0 if prev.op == op and index == 2 else 3
        elif matrix and prev.op.startswith("v_") and not prev.op.startswith("v_dot"):
            needed = 4 if "exec" in overlap else 2
        elif (
            op.startswith(VMEM)
            and prev.op.startswith("v_")
            and any(reg.startswith("s") for reg in overlap)
            or "_dpp" in op
            and "exec" in overlap
            and prev.op.startswith("v_")
        ):
            needed = 5
        elif ("_dpp" in op or advisory and op.startswith(("ds_permute_", "ds_bpermute_", "ds_swizzle_"))) and any(
            reg.startswith("v") for reg in overlap
        ):
            needed = 2
        elif op.startswith(VMEM) and "m0" in overlap:
            needed = 1
        elif any(reg.startswith("hwreg:") for reg in overlap):
            needed = 2
        else:
            continue
        yield kind, overlap, needed


def dgemm_hazard(program, producer):
    """GFX90A VALU write -> DGEMM -> VMEM/DS read (LLVM checkMAIVALUHazards)."""
    for middle in producer.successors:
        if middle not in program or not program[middle].op.startswith("v_mfma_f64_"):
            continue
        for target in program[middle].successors:
            inst = program[target]
            if inst.op.startswith((*VMEM, "ds_")):
                overlap = producer.dest & set().union(*inst.sources)
                vector = {reg for reg in overlap if re.fullmatch("[va][0-9]+", reg)}
                if vector:
                    yield (
                        f"+0x{target:x}: {inst.op} RAW {min(vector)} after {producer.op} at "
                        f"+0x{producer.offset:x} across DGEMM: 1/2 intervening wait states"
                    )


def window(program, producer, limit):
    """Minimum intervening wait states to each reachable instruction."""
    pending = [(target, 0) for target in producer.successors]
    best = {}
    while pending:
        target, gap = pending.pop()
        if gap >= best.get(target, limit) or target not in program:
            continue
        best[target] = gap
        inst = program[target]
        if gap + inst.states < limit:
            pending.extend((succ, gap + inst.states) for succ in inst.successors)
    return best.items()


def lint(instructions, ds_advisory=False):
    program = {}
    fallthrough = None
    for offset, asm in instructions:
        if asm.startswith(".") or re.search("unknown|invalid", asm, re.IGNORECASE):
            yield f"+0x{offset:x}: undecoded {asm}; skipping dependencies across this word"
            fallthrough = None
            continue
        if invalid_nop(asm):
            yield f"+0x{offset:x}: invalid {asm}; counting only one wait state"
            asm = "s_nop 0"
        inst = program[offset] = parse(offset, asm)
        if fallthrough:
            fallthrough.successors.append(offset)
        if inst.op == "s_branch" or inst.op.startswith("s_cbranch_"):
            delta = int(asm.split()[1], 0)
            if delta >= 0x8000:
                delta -= 0x10000
            inst.successors.append(offset + 4 + 4 * delta)
        fallthrough = None if inst.op in ("s_endpgm", "s_branch", "s_setpc_b64") else inst

    for prev in program.values():
        if not prev.dest:
            continue
        if prev.op.startswith("v_"):
            yield from dgemm_hazard(program, prev)
        limit = 19 if prev.op.startswith(MATRIX) else 5 if prev.op.startswith("v_") else 2
        for target, gap in window(program, prev, limit):
            inst = program[target]
            for kind, overlap, needed in dependencies(prev, inst, ds_advisory):
                if overlap and gap < needed:
                    yield (
                        f"+0x{target:x}: {inst.op} {kind} {min(overlap)} after {prev.op} "
                        f"at +0x{prev.offset:x}: {gap}/{needed} intervening wait states"
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blobs", nargs="+", type=Path)
    parser.add_argument("--objdump", default=OBJDUMP)
    parser.add_argument(
        "--ds-advisory",
        action="store_true",
        help="also flag DS shuffle inputs with <2 slots (DPP analogy, not an LLVM DS rule)",
    )
    args = parser.parse_args()
    count = errors = 0
    for path in args.blobs:
        try:
            code = path.read_bytes()[256:]
            if not code or len(code) % 4:
                raise ValueError("invalid code size")
            for warning in lint(disassemble(code, "gfx90a", args.objdump), args.ds_advisory):
                print(f"{path}: warning: {warning}")
                count += 1
        except (OSError, ValueError) as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            errors += 1
    print(f"gfx90a hazards: {count} warnings, {errors} input errors")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
