# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""CPU-only static ISA, AMDHSA descriptor, dual-NASM, and Category-0 WMMA
hazard verification for DeepSeek-V4.1-Flash TP4 Routed MoE W4A8 kernels.

Checks:
  1. Exhaustive llvm-mc encoding check for dsv41_w4a8_isa.inc macros
     (FP8xFP4, FP4xFP8, NT loads, stores, atomics, cvt_pk_fp8, DPP max, etc.)
  2. Dual-NASM (2.16.03 vs 3.01) byte-identity SHA-256 on all 3 kernel binaries
  3. Full disassembly of every byte after offset 256 via llvm-mc -disassemble
     AND llvm-objdump (0 decode errors, 0 invalid instructions, 100% coverage)
  4. 256-byte AMDHSA kernel descriptor audit: kernarg_size == C sizeof,
     INST_PREF_SIZE, 16-VGPR granule vs actual max VGPR used, SGPR granule,
     WAVEFRONT_SIZE32=1, USE_FLAT_SCRATCH=0, LDS_SIZE
  5. Every v_wmma_scale_f32_16x16x128_f8f6f4 checked for FP8xFP4 format bits,
     v_perm_b32 (0x03010200) scale-swap presence, th:TH_LOAD_NT weight loads,
     and strict Category-0 (latency 8) WMMA hazard spacing across ALL CFG paths
     including loop back-edges (RAW/WAW/WAR VALU gap >= 4, D->A/B WMMA gap >= 5).
"""

import argparse
import hashlib
import random
import re
import struct
import subprocess
import tempfile
from pathlib import Path

REG_RE = re.compile(r"\bv(?:\[(\d+):(\d+)\]|(\d+)\b)")
SREG_RE = re.compile(r"\bs(?:\[(\d+):(\d+)\]|(\d+)\b)")


def vregs(operand: str) -> set[int]:
    out = set()
    for lo, hi, single in REG_RE.findall(operand):
        if single:
            out.add(int(single))
        else:
            out.update(range(int(lo), int(hi) + 1))
    return out


def operands_valu(op: str) -> tuple[set[int], set[int]]:
    if "::" in op:
        raise ValueError(f"Unsupported dual instruction: {op}")
    dst, _, src = op.partition(",")
    writes = vregs(dst)
    reads = vregs(src)
    if op.startswith(("v_fmac_", "v_mac_", "v_cvt_pk_fp8_f32")):
        reads.update(writes)
    return reads, writes


def check_isa_macros(isa_dir: Path, kern_dir: Path, nasm: str, llvm_mc: str) -> int:
    """Verify every custom macro in dsv41_w4a8_isa.inc byte-for-byte against llvm-mc."""
    rng = random.Random(41)
    asm = ["bits 64", '%include "dsv41_w4a8_isa.inc"']
    llvm = []

    # 1. Mixed-precision & FP8xFP8 WMMA: 64 FP8xFP4 + 64 FP4xFP8 + 64 FP8xFP8 (including max register bounds)
    for fmt_a, fmt_b in [(0, 4), (4, 0), (0, 0)]:
        sizes = [8, 8 if fmt_a else 16, 8 if fmt_b else 16, 8]
        for j in range(64):
            ops = [rng.randrange(0, 257 - n, 8) for n in sizes]
            if j == 0:
                ops = [256 - n for n in sizes]
            d, a, b, c = [f"v[{s}:{s + n - 1}]" for s, n in zip(ops, sizes)]
            u, v = j * 3, 255 - j * 3
            if fmt_a == 0 and fmt_b == 0:
                asm.append("G1250_WMMA_F8F8_16x16x128 " + ",".join(map(str, ops + [u, v])))
                llvm.append(
                    f"v_wmma_scale_f32_16x16x128_f8f6f4 {d}, {a}, {b}, {c}, v{u}, v{v} matrix_a_fmt:0 matrix_b_fmt:0"
                )
            else:
                label = "FP4_FP8" if fmt_a else "FP8_FP4"
                asm.append(f"G1250_V_WMMA_SCALE_F32_16X16X128_{label} " + ",".join(map(str, ops + [u, v])))
                llvm.append(
                    f"v_wmma_scale_f32_16x16x128_f8f6f4 {d}, {a}, {b}, {c}, v{u}, v{v} "
                    f"matrix_a_fmt:{fmt_a} matrix_b_fmt:{fmt_b}"
                )

    # 2. Additional scalar, entry prefetch, NT load, store, atomic, FP8 cvt, wait_xcnt, and DPP max macros
    extra = [
        ("G1250_S_MOV_B64_ZERO 80", "s_mov_b64 s[80:81], 0"),
        ("G1250_GLOBAL_PREFETCH_B8_SE 0, 80", "global_prefetch_b8 v0, s[80:81] scope:SCOPE_SE"),
        ("G1250_S_WAIT_XCNT 0", "s_wait_xcnt 0x0"),
        ("G1250_S_WAIT_XCNT 7", "s_wait_xcnt 0x7"),
        ("R4_S_WAIT_LOADCNT 0", "s_wait_loadcnt 0x0"),
        ("R4_S_WAIT_LOADCNT 13", "s_wait_loadcnt 0xd"),
        ("R4_S_WAIT_LOADCNT 17", "s_wait_loadcnt 0x11"),
        ("R4_S_WAIT_LOADCNT 20", "s_wait_loadcnt 0x14"),
        ("R4_S_WAIT_LOADCNT 63", "s_wait_loadcnt 0x3f"),
        ("G1250_S_SENDMSG_DEALLOC_VGPRS", "s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)"),
        ("G1250_S_BARRIER_SIGNAL -1", "s_barrier_signal -1"),
        ("G1250_S_BARRIER_WAIT -1", "s_barrier_wait -1"),
        ("DS_STORE_B128 16, 80, 0", "ds_store_b128 v16, v[80:83]"),
        ("DS_STORE_B128 16, 108, 3584", "ds_store_b128 v16, v[108:111] offset:3584"),
        ("DS_LOAD_B128 112, 16, 0", "ds_load_b128 v[112:115], v16"),
        ("DS_LOAD_B128 140, 16, 3584", "ds_load_b128 v[140:143], v16 offset:3584"),
        ("R4_V_READFIRSTLANE_B32 3, 0", "v_readfirstlane_b32 s3, v0"),
        ("R4_V_READFIRSTLANE_B32 78, 1", "v_readfirstlane_b32 s78, v1"),
        ("G1250_S_CMP_EQ_U64_ZERO 34", "s_cmp_eq_u64 s[34:35], 0"),
        ("G1250_S_CMP_EQ_U64_ZERO 30", "s_cmp_eq_u64 s[30:31], 0"),
        ("G1250_S_LOAD_B32_DEV 26, 34, 0x0", "s_load_b32 s26, s[34:35], 0x0 scope:SCOPE_DEV"),
        ("G1250_S_LOAD_B32_DEV 20, 30, 0x0", "s_load_b32 s20, s[30:31], 0x0 scope:SCOPE_DEV"),
        ("G1250_S_MUL_HI_U32 31, 28, 29", "s_mul_hi_u32 s31, s28, s29"),
        ("G1250_S_CSELECT_B32 48, R_F1, R_IMM(0)", "s_cselect_b32 s48, 1.0, 0"),
        ("G1250_S_CSELECT_B32 34, 34, R_IMM(16)", "s_cselect_b32 s34, s34, 16"),
        ("G1250_S_LOAD_B512 48, 20, 0x50", "s_load_b512 s[48:63], s[20:21], 0x50"),
        ("G1250_GLOBAL_LOAD_U16_NT 128, 6, 40, 16", "global_load_u16 v128, v6, s[40:41] offset:16 th:TH_LOAD_NT"),
        ("G1250_GLOBAL_LOAD_B32_NT 74, 6, 14, 0", "global_load_b32 v74, v6, s[14:15] th:TH_LOAD_NT"),
        ("G1250_GLOBAL_LOAD_B128_NT 42, 5, 12, 16", "global_load_b128 v[42:45], v5, s[12:13] offset:16 th:TH_LOAD_NT"),
        ("G1250_GLOBAL_STORE_B8 7, 10, 24, 0", "global_store_b8 v7, v10, s[24:25]"),
        ("G1250_GLOBAL_STORE_B16 7, 24, 24, 1", "global_store_b16 v7, v24, s[24:25] offset:1"),
        ("G1250_GLOBAL_STORE_B64 7, 10, 24, 8", "global_store_b64 v7, v[10:11], s[24:25] offset:8"),
        ("G1250_GLOBAL_STORE_B128 7, 10, 24, 16", "global_store_b128 v7, v[10:13], s[24:25] offset:16"),
        ("G1250_GLOBAL_ATOMIC_ADD_F32 154, 132, 18, 0", "global_atomic_add_f32 v154, v132, s[18:19]"),
        (
            "G1250_GLOBAL_ATOMIC_ADD_F32_DEV 154, 132, 18, 0",
            "global_atomic_add_f32 v154, v132, s[18:19] scope:SCOPE_DEV",
        ),
        (
            "G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 12, 10, 11, 42, 0",
            "global_atomic_add_u32 v12, v10, v11, s[42:43] th:TH_ATOMIC_RETURN scope:SCOPE_DEV",
        ),
        (
            "G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 10, 20, 30, 40, 16",
            "global_atomic_add_u32 v10, v20, v30, s[40:41] offset:16 th:TH_ATOMIC_RETURN scope:SCOPE_DEV",
        ),
        ("G1250_GLOBAL_WB_DEV", "global_wb scope:SCOPE_DEV"),
        ("G1250_GLOBAL_INV_DEV", "global_inv scope:SCOPE_DEV"),
        ("G1250_GLOBAL_STORE_B32_DEV 10, 11, 42, 0", "global_store_b32 v10, v11, s[42:43] scope:SCOPE_DEV"),
        ("G1250_GLOBAL_STORE_B32_SYS 15, 20, 46, 0", "global_store_b32 v15, v20, s[46:47] scope:SCOPE_SYS"),
        ("G1250_GLOBAL_STORE_B32_SYS 15, 20, 46, 4", "global_store_b32 v15, v20, s[46:47] offset:4 scope:SCOPE_SYS"),
        ("G1250_V_CVT_PK_FP8_F32_LO 15, 3, 12", "v_cvt_pk_fp8_f32 v15, v3, v12"),
        ("G1250_V_CVT_PK_FP8_F32_HI 15, 13, 14", "v_cvt_pk_fp8_f32 v15, v13, v14 op_sel:[0,0,1]"),
        (
            "G1250_V_MAX_NUM_F32_DPP 4, 4, 4, 0x00B1",
            "v_max_num_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf",
        ),
        (
            "G1250_V_MAX_NUM_F32_DPP 4, 4, 4, 0x0168",
            "v_max_num_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf",
        ),
    ]
    for a_line, l_line in extra:
        asm.append(a_line)
        llvm.append(l_line)

    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "isa_check.asm"
        dst = Path(td) / "isa_check.bin"
        src.write_text("\n".join(asm) + "\n")
        subprocess.run(
            [
                nasm,
                f"-I{isa_dir}/",
                f"-I{kern_dir}/",
                "-Wall",
                "-Werror",
                "-w-unknown-warning",
                "-f",
                "bin",
                str(src),
                "-o",
                str(dst),
            ],
            check=True,
        )
        actual = dst.read_bytes()

    proc = subprocess.run(
        [llvm_mc, "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx1250", "-show-encoding"],
        input="\n".join(llvm) + "\n",
        text=True,
        check=True,
        capture_output=True,
    )
    expected = bytes(
        int(x, 16)
        for line in proc.stdout.splitlines()
        if "encoding:" in line
        for x in re.findall(r"0x([0-9a-fA-F]{2})", line.split("encoding:")[1])
    )
    if actual != expected:
        raise AssertionError(f"ISA macro mismatch: len(actual)={len(actual)} len(expected)={len(expected)}")
    return len(llvm)


def disassemble_llvm_mc(code: bytes, llvm_mc: str, name: str) -> dict[int, str]:
    proc = subprocess.run(
        [llvm_mc, "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx1250", "-show-encoding", "-disassemble"],
        input="0x" + code.hex(" ").replace(" ", " 0x"),
        text=True,
        capture_output=True,
        check=True,
    )
    if proc.stderr.strip():
        raise AssertionError(f"{name}: llvm-mc stderr: {proc.stderr[:300]}")
    ins: dict[int, str] = {}
    pc = 256
    for line in proc.stdout.splitlines():
        if "; encoding: [" in line:
            op, data = line.split("; encoding: [", 1)
            op = op.strip()
            if "invalid" in op.lower():
                raise AssertionError(f"{name}: invalid instruction at 0x{pc:x}: {op}")
            ins[pc] = op
            pc += len(data.partition("]")[0].split(","))
    if pc != 256 + len(code):
        raise AssertionError(f"{name}: incomplete decode {pc} != {256 + len(code)}")
    return ins


def disassemble_llvm_objdump(code: bytes, llvm_objdump: str, name: str) -> int:
    """Wrap raw gfx1250 machine code into a minimal ELF64 AMDGPU object and
    verify llvm-objdump -d --mcpu=gfx1250 decodes every byte with 0 errors."""
    # Minimal 64-bit little-endian ELF64 relocatable object (EM_AMDGPU=224, EF_AMDGPU_MACH_AMDGCN_GFX1250=0x48? No, --mcpu overrides!)
    shstrtab = b"\x00.text\x00.shstrtab\x00"
    text_off = 64
    shstr_off = text_off + len(code)
    # align section headers to 8 bytes
    pad = (-shstr_off - len(shstrtab)) % 8
    shoff = shstr_off + len(shstrtab) + pad

    e_ident = b"\x7fELF\x02\x01\x01\x40\x02" + b"\x00" * 7
    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        e_ident,
        1,  # ET_REL
        224,  # EM_AMDGPU
        1,  # EV_CURRENT
        0,  # e_entry
        0,  # e_phoff
        shoff,  # e_shoff
        0,  # e_flags
        64,  # e_ehsize
        0,
        0,  # e_phentsize, e_phnum
        64,  # e_shentsize
        3,  # e_shnum
        2,  # e_shstrndx
    )
    sh_null = struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    sh_text = struct.pack("<IIQQQQIIQQ", 1, 1, 0x6, 0, text_off, len(code), 0, 0, 4, 0)
    sh_shstr = struct.pack("<IIQQQQIIQQ", 7, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0)
    elf = ehdr + code + shstrtab + (b"\x00" * pad) + sh_null + sh_text + sh_shstr

    with tempfile.TemporaryDirectory() as td:
        obj = Path(td) / f"{name}.o"
        obj.write_bytes(elf)
        proc = subprocess.run(
            [llvm_objdump, "-d", "--triple=amdgcn-amd-amdhsa", "--mcpu=gfx1250", str(obj)],
            text=True,
            capture_output=True,
            check=True,
        )
    if proc.stderr.strip():
        raise AssertionError(f"{name}: llvm-objdump stderr: {proc.stderr[:300]}")
    inst_lines = 0
    for line in proc.stdout.splitlines():
        low = line.lower()
        if "invalid" in low or "<unknown>" in low or "error" in low:
            raise AssertionError(f"{name}: llvm-objdump invalid line: {line}")
        if "//" in line and re.match(r"^\s+\S+", line):
            inst_lines += 1
    if inst_lines == 0:
        raise AssertionError(f"{name}: llvm-objdump decoded 0 instructions")
    return inst_lines


def build_cfg(ins: dict[int, str], name: str) -> dict[int, list[int]]:
    graph: dict[int, list[int]] = {}
    nxt = None
    for pc in reversed(sorted(ins)):  # noqa: C413
        op = ins[pc]
        if op.startswith(("s_setpc", "s_swappc", "s_call", "s_rfe")):
            raise AssertionError(f"{name}: unsupported control flow at 0x{pc:x}: {op}")
        edges = []
        if nxt is not None and not op.startswith(("s_endpgm", "s_branch ")):
            edges.append(nxt)
        if op.startswith(("s_branch ", "s_cbranch_")):
            off = int(op.split()[-1], 0)
            if off >= 32768:
                off -= 65536
            target = pc + 4 + 4 * off
            if target not in ins:
                raise AssertionError(f"{name}: invalid branch target 0x{target:x} at 0x{pc:x}: {op}")
            edges.append(target)
        graph[pc] = edges
        nxt = pc
    return graph


def audit_category0_wmma_hazards(ins: dict[int, str], name: str) -> tuple[int, list]:
    """Strict gfx1250 Category-0 (latency 8) mixed-WMMA spacing verifier:
    - WMMA -> dependent VALU (RAW on D, or WAW/WAR on A/B/C/D/scaleA/scaleB): gap >= 4
    - WMMA -> dependent WMMA (D0 -> A1/B1/sA1/sB1): gap >= 5
    - WMMA -> same-accumulator WMMA (D0 == C1, no overlap on A1/B1/sA1/sB1): gap >= 0
    """
    graph = build_cfg(ins, name)
    wmma_pcs = [pc for pc, op in sorted(ins.items()) if op.startswith("v_wmma")]
    violations = []

    for start in wmma_pcs:
        prod = ins[start]
        reads, writes = operands_valu(prod)
        reads -= writes  # C == D accumulator
        seen = set()
        stack = [(pc, 0) for pc in graph[start]]
        while stack:
            pc, gap = stack.pop()
            if (pc, gap) in seen or gap >= 5:
                continue
            seen.add((pc, gap))
            op = ins[pc]
            if op.startswith("v_"):
                r, w = operands_valu(op)
                is_wmma = op.startswith("v_wmma")
                # Same-accumulator chain check
                same_acc_chain = False
                if is_wmma:
                    parts = op.split(",")
                    if len(parts) >= 4:
                        d_b = vregs(parts[0])
                        c_b = vregs(parts[3])
                        other_b = vregs(",".join(parts[1:3] + parts[4:]))
                        if writes == d_b == c_b and not writes.intersection(other_b):
                            same_acc_chain = True
                for kind, aff in [("RAW", writes & r), ("WAW", writes & w), ("WAR", reads & w)]:
                    if not aff:
                        continue
                    if same_acc_chain and kind in ("RAW", "WAW"):
                        continue
                    need = 5 if (is_wmma and kind == "RAW") else 4
                    if gap < need:
                        violations.append((hex(start), hex(pc), gap, need, kind, sorted(aff), op))
                gap += 1
            for npc in graph[pc]:
                stack.append((npc, gap))
    return len(wmma_pcs), violations


def sregs(operand: str) -> set[int]:
    out = set()
    for lo, hi, single in SREG_RE.findall(operand):
        if single:
            out.add(int(single))
        else:
            out.update(range(int(lo), int(hi) + 1))
    return out


def vmem_operands_read(op: str) -> tuple[str | None, set[str]]:
    """Return (kind, operand_tokens) read asynchronously under gfx1250 XCNT:
    - global_load_*   : ('load',  vaddr + saddr + {'exec'})
    - global_store_*  : ('store', vaddr + vdata + saddr + {'exec'})
    - global_atomic_* : ('store', vaddr + vdata + saddr + {'exec'})
    """
    if op.startswith("global_load_"):
        # global_load_* vdst, vaddr, saddr [offset:..] [th:..]
        parts = op.split(",")
        assert len(parts) >= 3, f"Unexpected global_load syntax: {op}"
        reads = {f"v{r}" for r in vregs(parts[1])}
        reads.update(f"s{r}" for r in sregs(parts[2]))
        reads.add("exec")
        return "load", reads
    if op.startswith("global_atomic_"):
        parts = op.split(",")
        if "TH_ATOMIC_RETURN" in op:
            # Returning atomic: global_atomic_* vdst, vaddr, vdata, saddr [offset:..] th:TH_ATOMIC_RETURN
            assert len(parts) >= 4, f"Unexpected returning global_atomic syntax: {op}"
            reads = {f"v{r}" for r in vregs(parts[1])}
            reads.update(f"v{r}" for r in vregs(parts[2]))
            reads.update(f"s{r}" for r in sregs(parts[3]))
            reads.add("exec")
            return "atomic_rtn", reads
        # Non-returning atomic: global_atomic_* vaddr, vdata, saddr [offset:..]
        assert len(parts) >= 3, f"Unexpected global_atomic syntax: {op}"
        reads = {f"v{r}" for r in vregs(parts[0])}
        reads.update(f"v{r}" for r in vregs(parts[1]))
        reads.update(f"s{r}" for r in sregs(parts[2]))
        reads.add("exec")
        return "store", reads
    if op.startswith("global_store_"):
        # global_store_* vaddr, vdata, saddr [offset:..]
        parts = op.split(",")
        assert len(parts) >= 3, f"Unexpected global_store syntax: {op}"
        reads = {f"v{r}" for r in vregs(parts[0])}
        reads.update(f"v{r}" for r in vregs(parts[1]))
        reads.update(f"s{r}" for r in sregs(parts[2]))
        reads.add("exec")
        return "store", reads
    if op.startswith("global_prefetch_"):
        # global_prefetch_b8 vaddr, saddr scope:SCOPE_SE
        parts = op.split(",")
        assert len(parts) >= 2, f"Unexpected global_prefetch syntax: {op}"
        reads = {f"v{r}" for r in vregs(parts[0])}
        reads.update(f"s{r}" for r in sregs(parts[1]))
        reads.add("exec")
        return "prefetch", reads
    return None, set()


def instruction_writes_all(op: str) -> set[str]:
    """Return all VGPRs, SGPRs, and 'exec' written by instruction `op`."""
    writes: set[str] = set()
    mnem = op.split()[0]
    if mnem.startswith(
        (
            "s_wait_",
            "s_cmp_",
            "s_branch",
            "s_cbranch_",
            "s_endpgm",
            "s_sendmsg",
            "s_nop",
            "s_barrier",
            "v_nop",
            "ds_store_",
            "global_store_",
        )
    ):
        return writes
    if mnem.startswith("global_atomic_"):
        if "TH_ATOMIC_RETURN" in op:
            dst = op.partition(",")[0]
            dst_op = dst.split(None, 1)[1] if " " in dst else ""
            writes.update(f"v{r}" for r in vregs(dst_op))
        return writes
    if mnem.startswith("v_cmpx_"):
        writes.add("exec")
        return writes
    if mnem.startswith("v_cmp_"):
        return writes  # writes vcc_lo
    dst = op.partition(",")[0]
    # Remove mnemonic from dst
    dst_op = dst.split(None, 1)[1] if " " in dst else ""
    if mnem.startswith(("s_and_saveexec_", "s_or_saveexec_", "s_xor_saveexec_")):
        writes.add("exec")
    if "exec_lo" in dst_op or "exec_hi" in dst_op or re.search(r"\bexec\b", dst_op):
        writes.add("exec")
    writes.update(f"v{r}" for r in vregs(dst_op))
    writes.update(f"s{r}" for r in sregs(dst_op))
    return writes


def audit_vmem_xcnt_war(ins: dict[int, str], name: str) -> tuple[int, int, list]:
    """Full-CFG gfx1250 `wait-xcnt` VMEM WAR auditor across ALL paths & loops:
    Every global_load_*, global_store_*, and global_atomic_* reads its vaddr,
    saddr, vdata (for stores/atomics), and EXEC asynchronously under XCNT.
      - s_wait_xcnt 0x0     clears ALL pending load & store/atomic WAR sets.
      - s_wait_loadcnt 0x0  clears pending LOAD WAR sets (N > 0 clears NOTHING!).
      - s_wait_storecnt 0x0 clears pending STORE/ATOMIC WAR sets (N > 0 clears NOTHING!).
    NOTE: A load's own vdst == vaddr (e.g. `global_load_b32 v7, v7, s[20:21]`)
    is resolved by hardware when the load completes, so we skip self-dst at the
    issuing PC and check all strictly subsequent instructions until cleared.
    """
    graph = build_cfg(ins, name)
    vmem_pcs = []
    n_xcnt = sum(1 for op in ins.values() if op.strip() == "s_wait_xcnt 0x0")
    violations = []

    for start, prod in sorted(ins.items()):
        kind, need_regs = vmem_operands_read(prod)
        if kind is None:
            continue
        vmem_pcs.append(start)
        seen = set()
        stack = list(graph[start])
        while stack:
            pc = stack.pop()
            if pc in seen:
                continue
            seen.add(pc)
            op = ins[pc].strip()
            # Check wait barriers that drain XCNT for this VMEM class
            if op == "s_wait_xcnt 0x0":
                continue
            if kind == "load" and op == "s_wait_loadcnt 0x0":
                continue
            if kind == "store" and op == "s_wait_storecnt 0x0":
                continue
            # Check if this instruction clobbers any still-unread VMEM operand or EXEC
            if kind == "prefetch" and op.startswith(("s_sendmsg", "s_endpgm")):
                violations.append((hex(start), prod, hex(pc), op, ["unawaited_prefetch"]))
                continue
            written = instruction_writes_all(op)
            clobbered = sorted(need_regs & written)
            if clobbered:
                violations.append((hex(start), prod, hex(pc), op, clobbered))
                continue
            for npc in graph[pc]:
                stack.append(npc)  # noqa: PERF402

    return len(vmem_pcs), n_xcnt, violations


def audit_wmma_vmem_war(ins: dict[int, str], name: str) -> list:
    """Full-CFG WMMA -> VMEM/DS VGPR hazard auditor (across ALL paths & loops):
    Verifies that every global_load_*, global_store_*, global_atomic_*, or ds_*
    writing a VGPR read/written by a recent Category-0 WMMA (WAR/WAW) or reading
    a VGPR written by a recent WMMA (RAW) has >= 4 intervening VALU instructions.
    """
    graph = build_cfg(ins, name)
    wmma_pcs = [pc for pc, op in sorted(ins.items()) if op.startswith("v_wmma")]
    violations = []

    for start in wmma_pcs:
        prod = ins[start]
        reads, writes = operands_valu(prod)
        reads_all = reads | writes
        seen = set()
        stack = [(pc, 0) for pc in graph[start]]
        while stack:
            pc, gap = stack.pop()
            if (pc, gap) in seen or gap >= 4:
                continue
            seen.add((pc, gap))
            op = ins[pc].strip()
            if op.startswith("global_load_"):
                parts = op.split(",")
                dst_op = parts[0].split(None, 1)[1] if " " in parts[0] else ""
                v_w = vregs(dst_op)
                v_r = vregs(parts[1]) if len(parts) >= 2 else set()
                for kind, aff in [("RAW", writes & v_r), ("WAW", writes & v_w), ("WAR", reads_all & v_w)]:
                    if aff:
                        violations.append((hex(start), hex(pc), gap, 4, f"VMEM_{kind}", sorted(aff), op))
            elif op.startswith(("global_store_", "global_atomic_")):
                parts = op.split(",")
                if op.startswith("global_atomic_") and "TH_ATOMIC_RETURN" in op:
                    dst_op = parts[0].split(None, 1)[1] if " " in parts[0] else ""
                    v_w = vregs(dst_op)
                    v_r = vregs(parts[1]) | (vregs(parts[2]) if len(parts) >= 3 else set())
                else:
                    v_w = set()
                    v_r = vregs(parts[0]) | (vregs(parts[1]) if len(parts) >= 2 else set())
                for kind, aff in [("RAW", writes & v_r), ("WAW", writes & v_w), ("WAR", reads_all & v_w)]:
                    if aff:
                        violations.append((hex(start), hex(pc), gap, 4, f"VMEM_{kind}", sorted(aff), op))
            elif op.startswith("ds_"):
                parts = op.split(",")
                if op.startswith("ds_store_"):
                    v_w = set()
                    v_r = vregs(op)
                else:
                    dst_op = parts[0].split(None, 1)[1] if " " in parts[0] else ""
                    v_w = vregs(dst_op)
                    v_r = vregs(",".join(parts[1:])) if len(parts) >= 2 else set()
                for kind, aff in [("RAW", writes & v_r), ("WAW", writes & v_w), ("WAR", reads_all & v_w)]:
                    if aff:
                        violations.append((hex(start), hex(pc), gap, 4, f"DS_{kind}", sorted(aff), op))
            if op.startswith("v_"):
                gap += 1
            for npc in graph[pc]:
                stack.append((npc, gap))
    return violations


def audit_barriers(ins: dict[int, str], name: str) -> tuple[int, int, list[str]]:
    """Full-CFG workgroup barrier auditor:
    1. Every s_barrier_signal -1 is paired with an immediate s_barrier_wait 0xffff
       (and total signal count == wait count).
    2. Every s_barrier_signal -1 is preceded by s_wait_dscnt 0x0 on ALL incoming
       CFG paths (zero ds_store_* or entry reachable without s_wait_dscnt 0x0).
    """
    graph = build_cfg(ins, name)
    pred: dict[int, list[int]] = {pc: [] for pc in ins}
    for pc, succs in graph.items():
        for spc in succs:
            pred[spc].append(pc)

    sig_pcs = [pc for pc, op in sorted(ins.items()) if op.startswith("s_barrier_signal")]
    wait_pcs = [pc for pc, op in sorted(ins.items()) if op.startswith("s_barrier_wait")]
    issues: list[str] = []

    if len(sig_pcs) != len(wait_pcs):
        issues.append(f"{name}: barrier signal/wait count mismatch ({len(sig_pcs)} != {len(wait_pcs)})")

    for bpc in sig_pcs:
        if ins[bpc].strip() != "s_barrier_signal -1":
            issues.append(f"{name}: unexpected barrier signal at 0x{bpc:x}: {ins[bpc]}")
        succs = graph[bpc]
        if len(succs) != 1 or ins[succs[0]].strip() != "s_barrier_wait 0xffff":
            issues.append(f"{name}: s_barrier_signal at 0x{bpc:x} not paired with s_barrier_wait 0xffff")

        # Backward DFS: every incoming path must hit s_wait_dscnt 0x0 before any ds_store_* or entry
        visited: set[int] = set()
        stack = list(pred[bpc])
        if not stack:
            issues.append(f"{name}: s_barrier_signal at 0x{bpc:x} has no predecessors")
            continue
        while stack:
            pc = stack.pop()
            if pc in visited:
                continue
            visited.add(pc)
            op = ins[pc].strip()
            if op in ("s_wait_dscnt 0x0", "s_wait_storecnt_dscnt 0x0"):
                continue
            if op.startswith(("ds_store_", "ds_write_")):
                issues.append(
                    f"{name}: s_barrier_signal at 0x{bpc:x} reachable from {op} at 0x{pc:x} without s_wait_dscnt 0"
                )
                continue
            if not pred[pc]:
                issues.append(
                    f"{name}: s_barrier_signal at 0x{bpc:x} reachable from entry 0x{pc:x} without s_wait_dscnt 0"
                )
                continue
            for ppc in pred[pc]:
                stack.append(ppc)  # noqa: PERF402

    return len(sig_pcs), len(wait_pcs), issues


def audit_binary(
    path: Path,
    expected_kernarg: int,
    expected_lds: int,
    expected_vgprs: int,
    llvm_mc: str,
    llvm_objdump: str,
) -> dict:
    raw = path.read_bytes()
    assert len(raw) > 256, f"{path}: binary too small ({len(raw)} B)"
    code = raw[256:]
    code_size = len(code)

    # Parse 64-byte AMDHSA kernel_descriptor_t + 192B zero padding
    lds_size, priv_size, kernarg_size, res0, entry_off = struct.unpack_from("<IIIIQ", raw, 0)  # noqa: RUF059
    rsrc3, rsrc1, rsrc2, props = struct.unpack_from("<IIIH", raw, 0x2C)
    assert raw[0x40:0x100] == b"\x00" * 192, f"{path}: non-zero descriptor pad bytes"
    assert entry_off == 256, f"{path}: entry_off={entry_off} != 256"
    assert priv_size == 0, f"{path}: private_segment_fixed_size={priv_size} != 0"
    assert kernarg_size == expected_kernarg, f"{path}: kernarg_size={kernarg_size} != {expected_kernarg}"
    assert lds_size == expected_lds, f"{path}: lds_size={lds_size} != {expected_lds}"

    inst_pref_size = (rsrc3 >> 4) & 0xFF
    expected_pref = min(255, (code_size + 127) // 128)
    assert inst_pref_size == expected_pref, (
        f"{path}: INST_PREF_SIZE={inst_pref_size} != expected {expected_pref} (code_size={code_size})"
    )

    gran_vgpr = rsrc1 & 0x3F
    gran_sgpr = (rsrc1 >> 6) & 0xF
    assert gran_sgpr == 0, f"{path}: GRANULATED_WAVEFRONT_SGPR_COUNT={gran_sgpr} != 0"
    assert (rsrc2 & 0x80) != 0, f"{path}: TGID_X_EN not set in rsrc2=0x{rsrc2:x}"
    assert (rsrc2 & 0x1) == 0, f"{path}: USE_FLAT_SCRATCH set in rsrc2=0x{rsrc2:x}"
    assert (props & 0x0408) == 0x0408, f"{path}: WAVE32/KERNARG bits missing in props=0x{props:x}"

    # Full disassembly with both llvm-mc and llvm-objdump
    ins = disassemble_llvm_mc(code, llvm_mc, path.name)
    objdump_cnt = disassemble_llvm_objdump(code, llvm_objdump, path.name)
    assert objdump_cnt == len(ins), f"{path}: objdump count {objdump_cnt} != llvm-mc {len(ins)}"

    # Max VGPR actually referenced across entire kernel
    max_vgpr = max((max(vregs(op)) for op in ins.values() if vregs(op)), default=0)
    min_gran_needed = ((max_vgpr + 1) + 15) // 16 - 1
    assert gran_vgpr >= min_gran_needed, (
        f"{path}: gran_vgpr={gran_vgpr} ({(gran_vgpr + 1) * 16} VGPRs) < max_vgpr={max_vgpr}"
    )
    assert (gran_vgpr + 1) * 16 == expected_vgprs, (
        f"{path}: allocated VGPRs={(gran_vgpr + 1) * 16} != expected {expected_vgprs}"
    )

    # Check gfx1250 LLVM 24 entry prologue sequence at PC 256:
    #   s_mov_b64 s[p:p+1], 0 ; v_nop ; global_prefetch_b8 v0, s[p:p+1] scope:SCOPE_SE
    entry_pcs = sorted(ins)[:3]
    assert len(entry_pcs) == 3, f"{path}: kernel shorter than entry prologue"
    e0, e1, e2 = ins[entry_pcs[0]], ins[entry_pcs[1]], ins[entry_pcs[2]]
    assert e0.startswith("s_mov_b64 ") and e0.endswith(", 0"), f"{path}: bad entry[0]: {e0}"
    assert e1 == "v_nop", f"{path}: bad entry[1]: {e1}"
    assert e2.startswith("global_prefetch_b8 v0, ") and "scope:SCOPE_SE" in e2, f"{path}: bad entry[2]: {e2}"

    # Check every WMMA instruction format, v_perm_b32 scale swap, and NT loads
    is_shared_bin = path.name.endswith(("_sh.bin", "_sh_pipe.bin", "_sh_k4.bin"))
    wmma_ops = [op for op in ins.values() if op.startswith("v_wmma")]
    assert wmma_ops, f"{path}: no WMMA instructions found"
    n_wmma_f8f4 = 0
    n_wmma_f8f8 = 0
    for op in wmma_ops:
        assert op.startswith("v_wmma_scale_f32_16x16x128_f8f6f4 "), f"{path}: unexpected WMMA: {op}"
        parts = op.split(",")
        assert len(vregs(parts[0])) == 8, f"{path}: bad D span: {op}"
        assert len(vregs(parts[1])) == 16, f"{path}: bad A(FP8) span: {op}"
        assert len(vregs(parts[3])) == 8, f"{path}: bad C span: {op}"
        if "matrix_b_fmt:MATRIX_FMT_FP4" in op and "matrix_a_fmt:" not in op:
            assert len(vregs(parts[2])) == 8, f"{path}: bad B(FP4) span: {op}"
            n_wmma_f8f4 += 1
        elif is_shared_bin and "matrix_a_fmt:" not in op and "matrix_b_fmt:" not in op:
            assert len(vregs(parts[2])) == 16, f"{path}: bad B(FP8) span: {op}"
            n_wmma_f8f8 += 1
        else:
            raise AssertionError(f"{path}: unexpected WMMA format: {op}")
    assert n_wmma_f8f4 > 0, f"{path}: missing FP8xFP4 WMMA instructions"
    if is_shared_bin:
        assert n_wmma_f8f8 > 0, f"{path}: _sh binary missing FP8xFP8 WMMA instructions"

    perm_ops = [op for op in ins.values() if op.startswith("v_perm_b32 ")]
    assert perm_ops, f"{path}: missing v_perm_b32 scale swap"
    assert any("0x3010200" in op.lower() for op in ins.values()), f"{path}: missing 0x03010200 scale-swap constant"
    nt_loads = [op for op in ins.values() if "th:TH_LOAD_NT" in op]
    # DSV41_MOE_CACHED=1 intentionally clears th:TH_LOAD_NT on gfx1250 strided FP4/FP8 loads
    assert len(nt_loads) == 0, f"{path}: unexpected TH_LOAD_NT weight loads ({len(nt_loads)}) in cached build"

    # Check zero-host-sync device n_tasks_ptr SCOPE_DEV load & clean DEALLOC_VGPRS exit
    dev_sloads = [op for op in ins.values() if op.startswith("s_load_b32 ") and "scope:SCOPE_DEV" in op]
    assert dev_sloads, f"{path}: missing device-coherent s_load_b32 ... scope:SCOPE_DEV for n_tasks_ptr"
    dealloc_msgs = [op for op in ins.values() if "MSG_DEALLOC_VGPRS" in op]
    assert dealloc_msgs, f"{path}: missing s_sendmsg sendmsg(MSG_DEALLOC_VGPRS) clean exit"

    # DN-specific Mode 2/3 silicon-safety checks (SCOPE_DEV atomics + Mode 3 Lamport push protocol)
    if "moe_dn_" in path.name:
        f32_atomics = [op for op in ins.values() if op.startswith("global_atomic_add_f32 ")]
        assert f32_atomics, f"{path}: missing global_atomic_add_f32"
        for op in f32_atomics:
            assert "scope:SCOPE_DEV" in op, f"{path}: global_atomic_add_f32 missing scope:SCOPE_DEV: {op}"
        assert any(op == "global_wb scope:SCOPE_DEV" for op in ins.values()), (
            f"{path}: missing global_wb scope:SCOPE_DEV release fence"
        )
        assert any(op == "global_inv scope:SCOPE_DEV" for op in ins.values()), (
            f"{path}: missing global_inv scope:SCOPE_DEV acquire fence"
        )
        assert any(
            op.startswith("global_atomic_add_u32 ") and "th:TH_ATOMIC_RETURN" in op and "scope:SCOPE_DEV" in op
            for op in ins.values()
        ), f"{path}: missing returning global_atomic_add_u32 ... th:TH_ATOMIC_RETURN scope:SCOPE_DEV"
        assert any(op.startswith("global_store_b32 ") and "scope:SCOPE_DEV" in op for op in ins.values()), (
            f"{path}: missing global_store_b32 ... scope:SCOPE_DEV for counter reset"
        )
        assert any(op.startswith("global_store_b32 ") and "scope:SCOPE_SYS" in op for op in ins.values()), (
            f"{path}: missing global_store_b32 ... scope:SCOPE_SYS for Lamport push / sticky error"
        )
        assert any(op.startswith("global_store_b64 ") for op in ins.values()), (
            f"{path}: missing global_store_b64 for ZERO_AFTER"
        )

    # Category-0 WMMA spacing audit
    n_wmma, violations = audit_category0_wmma_hazards(ins, path.name)
    if violations:
        details = "\n".join(f"  {v}" for v in violations[:10])
        raise AssertionError(f"{path}: {len(violations)} Category-0 WMMA hazard(s):\n{details}")

    # gfx1250 `wait-xcnt` VMEM WAR audit (vaddr / saddr / vdata / EXEC)
    n_vmem, n_xcnt, war_violations = audit_vmem_xcnt_war(ins, path.name)
    assert n_xcnt > 0, f"{path}: expected s_wait_xcnt 0x0 barriers for gfx1250 VMEM WAR safety"
    if war_violations:
        details = "\n".join(f"  {v}" for v in war_violations[:10])
        raise AssertionError(f"{path}: {len(war_violations)} VMEM XCNT WAR violation(s):\n{details}")

    # WMMA source/dest VGPR -> VMEM/DS WAR/RAW/WAW spacing audit (>= 4 VALUs)
    wmma_vmem_violations = audit_wmma_vmem_war(ins, path.name)
    if path.name.endswith(("_pipe.bin", "_sh_k4.bin")) or "moe_dn_" in path.name:  # noqa: SIM102
        if wmma_vmem_violations:
            details = "\n".join(f"  {v}" for v in wmma_vmem_violations[:10])
            raise AssertionError(f"{path}: {len(wmma_vmem_violations)} WMMA->VMEM/DS hazard(s):\n{details}")

    # Full-CFG workgroup barrier pairing & wait_dscnt 0 audit (mandatory for _sh_k4)
    n_bar_sig, n_bar_wait, bar_issues = audit_barriers(ins, path.name)
    if bar_issues:
        details = "\n".join(f"  {v}" for v in bar_issues[:10])
        raise AssertionError(f"{path}: barrier audit violation(s):\n{details}")
    if path.name.endswith("_sh_k4.bin"):
        assert n_bar_sig >= 2 and n_bar_sig == n_bar_wait, (
            f"{path}: expected >= 2 paired s_barrier_signal/wait, got {n_bar_sig}/{n_bar_wait}"
        )
        n_ds_st128 = sum(1 for op in ins.values() if op.startswith("ds_store_b128 "))
        n_ds_ld128 = sum(1 for op in ins.values() if op.startswith("ds_load_b128 "))
        n_rfl = sum(1 for op in ins.values() if op.startswith("v_readfirstlane_b32 "))
        assert n_ds_st128 == 8, f"{path}: expected 8 ds_store_b128, got {n_ds_st128}"
        assert n_ds_ld128 == 24, f"{path}: expected 24 ds_load_b128, got {n_ds_ld128}"
        assert n_rfl >= 1, f"{path}: missing v_readfirstlane_b32 for s_wave extraction"

    return {
        "name": path.name,
        "bytes": len(raw),
        "code_bytes": code_size,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "n_inst": len(ins),
        "n_wmma": n_wmma,
        "n_wmma_f8f4": n_wmma_f8f4,
        "n_wmma_f8f8": n_wmma_f8f8,
        "n_perm": len(perm_ops),
        "n_nt_loads": len(nt_loads),
        "n_vmem": n_vmem,
        "n_xcnt": n_xcnt,
        "n_wmma_vmem_war": len(wmma_vmem_violations),
        "n_bar_sig": n_bar_sig,
        "n_bar_wait": n_bar_wait,
        "kernarg_size": kernarg_size,
        "lds_size": lds_size,
        "inst_pref_size": inst_pref_size,
        "max_vgpr": max_vgpr,
        "alloc_vgprs": (gran_vgpr + 1) * 16,
        "gran_vgpr": gran_vgpr,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--nasm-216", default="nasm")
    parser.add_argument("--nasm-301", default="nasm")
    parser.add_argument("--llvm-mc", default="/opt/rocm/llvm/bin/llvm-mc")
    parser.add_argument("--llvm-objdump", default="/opt/rocm/llvm/bin/llvm-objdump")
    args = parser.parse_args()

    engine_dir = Path(__file__).resolve().parent.parent
    kern_dir = engine_dir / "kernels"
    isa_dir = engine_dir.parent.parent.parent.parent / "toolchain" / "isa"

    # 1. Macro encoding check
    n_macros = check_isa_macros(isa_dir, kern_dir, args.nasm_301, args.llvm_mc)
    print(f"[OK] dsv41_w4a8_isa.inc: {n_macros}/{n_macros} encodings byte-identical to llvm-mc -mcpu=gfx1250")

    # 2. Dual-NASM build & byte identity check + full ISA/descriptor/hazard audit (all 8 binaries)
    specs = [
        (
            "k_dsv41_moe_gu_w4a8.bin",
            "k_dsv41_moe_gu_w4a8.asm",
            ["-DDSV41_MOE_PIPE=1", "-DDSV41_MOE_CACHED=1"],
            112,
            2048,
            160,
        ),
        (
            "k_dsv41_moe_dn_w4a8_k576.bin",
            "k_dsv41_moe_dn_w4a8.asm",
            ["-DDSV41_DN_K640=0", "-DDSV41_MOE_CACHED=1"],
            176,
            0,
            160,
        ),
        (
            "k_dsv41_moe_dn_w4a8_k640.bin",
            "k_dsv41_moe_dn_w4a8.asm",
            ["-DDSV41_DN_K640=1", "-DDSV41_MOE_PIPE=1", "-DDSV41_MOE_CACHED=1"],
            176,
            0,
            160,
        ),
        (
            "k_dsv41_moe_gu_w4a8_sh.bin",
            "k_dsv41_moe_gu_w4a8.asm",
            ["-DDSV41_MOE_SHARED_FP8=1", "-DDSV41_MOE_PIPE=1", "-DDSV41_MOE_CACHED=1", "-DDSV41_MOE_SH_FIRST=1"],
            160,
            2048,
            160,
        ),
        (
            "k_dsv41_moe_dn_w4a8_k640_sh.bin",
            "k_dsv41_moe_dn_w4a8.asm",
            [
                "-DDSV41_DN_K640=1",
                "-DDSV41_MOE_SHARED_FP8=1",
                "-DDSV41_MOE_PIPE=1",
                "-DDSV41_MOE_CACHED=1",
                "-DDSV41_MOE_SH_FIRST=1",
                "-DDSV41_MOE_DN_FAST=1",
            ],
            208,
            0,
            160,
        ),
        (
            "k_dsv41_moe_gu_w4a8_sh_pipe.bin",
            "k_dsv41_moe_gu_w4a8.asm",
            ["-DDSV41_MOE_SHARED_FP8=1", "-DDSV41_MOE_PIPE=1", "-DDSV41_MOE_CACHED=1", "-DDSV41_MOE_SH_FIRST=1"],
            160,
            2048,
            160,
        ),
        (
            "k_dsv41_moe_dn_w4a8_k640_sh_pipe.bin",
            "k_dsv41_moe_dn_w4a8.asm",
            [
                "-DDSV41_DN_K640=1",
                "-DDSV41_MOE_SHARED_FP8=1",
                "-DDSV41_MOE_PIPE=1",
                "-DDSV41_MOE_CACHED=1",
                "-DDSV41_MOE_SH_FIRST=1",
                "-DDSV41_MOE_DN_FAST=1",
            ],
            208,
            0,
            160,
        ),
        (
            "k_dsv41_moe_gu_w4a8_sh_k4.bin",
            "k_dsv41_moe_gu_w4a8.asm",
            [
                "-DDSV41_MOE_SHARED_FP8=1",
                "-DDSV41_MOE_PIPE=1",
                "-DDSV41_MOE_K4=1",
                "-DDSV41_MOE_CACHED=1",
                "-DDSV41_MOE_SH_FIRST=1",
                "-DDSV41_MOE_K4_FAST=1",
            ],
            160,
            12288,
            160,
        ),
    ]

    with tempfile.TemporaryDirectory() as td:
        for bin_name, src_name, extra_flags, ka_sz, lds_sz, vgprs in specs:
            prod_bin = args.build_dir / bin_name
            assert prod_bin.exists(), f"Missing built binary: {prod_bin}"
            out_216 = Path(td) / f"216_{bin_name}"
            out_301 = Path(td) / f"301_{bin_name}"
            base_flags = [
                f"-I{isa_dir}/",
                f"-I{kern_dir}/",
                "-Wall",
                "-Werror",
                "-w-unknown-warning",
                "-f",
                "bin",
                *extra_flags,
                str(kern_dir / src_name),
            ]
            subprocess.run([args.nasm_216, *base_flags, "-o", str(out_216)], check=True)
            subprocess.run([args.nasm_301, *base_flags, "-o", str(out_301)], check=True)

            b_prod = prod_bin.read_bytes()
            b_216 = out_216.read_bytes()
            b_301 = out_301.read_bytes()
            assert b_216 == b_301 == b_prod, f"{bin_name}: dual-NASM byte mismatch!"

            info = audit_binary(prod_bin, ka_sz, lds_sz, vgprs, args.llvm_mc, args.llvm_objdump)
            print(
                f"[OK] {info['name']}: {info['bytes']} B (code {info['code_bytes']} B), "
                f"insts={info['n_inst']}, WMMA={info['n_wmma']} (f8f4={info['n_wmma_f8f4']}, f8f8={info['n_wmma_f8f8']}), "
                f"V_PERM={info['n_perm']}, NT_loads={info['n_nt_loads']}, VMEM={info['n_vmem']}, XCNT={info['n_xcnt']}, "
                f"WMMA_VMEM_WAR={info['n_wmma_vmem_war']}, BAR={info['n_bar_sig']}/{info['n_bar_wait']}, "
                f"max_v=v{info['max_vgpr']} (alloc={info['alloc_vgprs']}, gran={info['gran_vgpr']}), "
                f"pref={info['inst_pref_size']}, ka={info['kernarg_size']}B, "
                f"lds={info['lds_size']}B, sha256={info['sha256']}"
            )
    print(
        "[PASS] All 8 binaries dual-NASM byte-identical, llvm-objdump clean, Category-0 WMMA, WMMA->VMEM WAR (pipe/k4/dn=0), BARRIER/DSCNT & XCNT VMEM WAR clean!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
