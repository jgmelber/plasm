#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Static ISA, AMDHSA descriptor, dual-NASM, co2plasm, and CFG barrier verifier
for DeepSeek-V4.1-Flash E2-4a kernels (gfx1250, wave32).

Checks all 6 kernels:
  1. k_dsv41_dual_qkv_prep     (kernarg 96 B,  LDS 16 B)
  2. k_dsv41_q_rope_pack       (kernarg 64 B,  LDS 0 B)
  3. k_dsv41_csa2_compress     (kernarg 128 B, LDS 16 B)
  4. k_dsv41_inv_rope_pack     (kernarg 64 B,  LDS 0 B)
  5. k_dsv41_shared_swiglu_pad (kernarg 64 B,  LDS 0 B)
  6. k_dsv41_bf16_to_mxfp8     (kernarg 64 B,  LDS 0 B)

Verifies:
  - Dual-NASM (2.16.03 == 3.01) SHA-256 byte-identity on every .asm -> .bin
  - co2plasm.py --verify against build/dsv41_e24a.co
  - AMDHSA 64-byte kernel descriptor: entry_off == 256, priv == 0 (zero scratch),
    exact kernarg_size & lds_size, native 16-VGPR granule >= max referenced VGPR,
    WAVEFRONT_SIZE32=1, USE_FLAT_SCRATCH=0, TGID_X_EN=1, zero pad [0x40:0x100]
  - Full disassembly with llvm-mc AND llvm-objdump (100% byte coverage, 0 errors,
    0 s_call / s_swappc)
  - Full-CFG barrier audit: every path to s_barrier_signal drains DS writes with a
    zero DS count, either alone or in a combined load/store wait.
  - Category-0 WMMA hazard count == 0
  - Hardware v_cvt_pk_fp8_f32 usage in all 6 kernels
"""

import argparse
import hashlib
import os
import re
import struct
import subprocess
import tempfile
from pathlib import Path

REG_RE = re.compile(r"\bv(?:\[(\d+):(\d+)\]|(\d+)\b)")

KERNEL_SPECS = [
    # (symbol, kernarg_size, expected_lds, min_barriers)
    ("k_dsv41_dual_qkv_prep", 96, 16, 2),
    ("k_dsv41_q_rope_pack", 64, 0, 0),
    ("k_dsv41_csa2_compress", 128, 16, 1),
    ("k_dsv41_inv_rope_pack", 64, 0, 0),
    ("k_dsv41_shared_swiglu_pad", 64, 0, 0),
    ("k_dsv41_bf16_to_mxfp8", 64, 0, 0),
]


def vregs(operand: str) -> set[int]:
    out = set()
    for lo, hi, single in REG_RE.findall(operand):
        if single:
            out.add(int(single))
        else:
            out.update(range(int(lo), int(hi) + 1))
    return out


def disassemble_llvm_mc(code: bytes, llvm_mc: str, name: str) -> dict[int, str]:
    proc = subprocess.run(
        [llvm_mc, "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx1250", "-show-encoding", "-disassemble"],
        input="0x" + code.hex(" ").replace(" ", " 0x"),
        text=True,
        capture_output=True,
        check=True,
    )
    if proc.stderr.strip():
        raise AssertionError(f"{name}: llvm-mc stderr: {proc.stderr[:400]}")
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
        raise AssertionError(f"{name}: incomplete decode 0x{pc:x} != 0x{256 + len(code):x}")
    return ins


def disassemble_llvm_objdump(code: bytes, llvm_objdump: str, name: str) -> int:
    shstrtab = b"\x00.text\x00.shstrtab\x00"
    text_off = 64
    shstr_off = text_off + len(code)
    pad = (-shstr_off - len(shstrtab)) % 8
    shoff = shstr_off + len(shstrtab) + pad

    e_ident = b"\x7fELF\x02\x01\x01\x40\x02" + b"\x00" * 7
    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        e_ident,
        1,
        224,
        1,
        0,
        0,
        shoff,
        0,
        64,
        0,
        0,
        64,
        3,
        2,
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
        raise AssertionError(f"{name}: llvm-objdump stderr: {proc.stderr[:400]}")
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


def build_cfg(ins: dict[int, str], name: str) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    succ: dict[int, list[int]] = {}
    pred: dict[int, list[int]] = {pc: [] for pc in ins}
    nxt = None
    for pc in reversed(sorted(ins)):  # noqa: C413
        op = ins[pc]
        if op.startswith(("s_setpc", "s_swappc", "s_call", "s_rfe")):
            raise AssertionError(f"{name}: unsupported call/indirect control flow at 0x{pc:x}: {op}")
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
        succ[pc] = edges
        for e in edges:
            pred[e].append(pc)
        nxt = pc
    return succ, pred


def audit_barriers_cfg(ins: dict[int, str], pred: dict[int, list[int]], name: str) -> tuple[int, list[str]]:
    """Verify every s_barrier_signal has a zero DS count wait
    on ALL backward CFG paths before encountering any ds_store_* or kernel entry."""
    bar_pcs = [pc for pc, op in sorted(ins.items()) if op.startswith("s_barrier_signal")]
    issues: list[str] = []

    for bpc in bar_pcs:
        # Backward DFS from predecessors of bpc; every path must hit a dscnt==0 wait
        # before hitting any ds_store_* or kernel entry.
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
            # Combined zero waits drain DS as well as their global counter.
            if op in ("s_wait_dscnt 0x0", "s_wait_storecnt_dscnt 0x0", "s_wait_loadcnt_dscnt 0x0"):
                continue
            if op.startswith("ds_store_") or op.startswith("ds_write_"):  # noqa: PIE810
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
    return len(bar_pcs), issues


def audit_kernel(
    sym: str,
    want_ka: int,
    want_lds: int,
    min_bars: int,
    build_dir: Path,
    co_path: Path,
    co2plasm: Path,
    header_path: Path,
    nasm_216: str,
    nasm_301: str,
    llvm_mc: str,
    llvm_objdump: str,
) -> dict:
    asm_path = build_dir / f"{sym}.asm"
    bin_path = build_dir / f"{sym}.bin"
    assert asm_path.exists(), f"Missing {asm_path}"
    assert bin_path.exists(), f"Missing {bin_path}"

    raw = bin_path.read_bytes()

    # 1. Dual-NASM byte identity (2.16.03 == 3.01 == built .bin) + co2plasm --verify
    with tempfile.TemporaryDirectory() as td:
        out_216 = Path(td) / f"{sym}_216.bin"
        out_301 = Path(td) / f"{sym}_301.bin"
        subprocess.run([nasm_216, "-f", "bin", str(asm_path), "-o", str(out_216)], check=True)
        subprocess.run([nasm_301, "-f", "bin", str(asm_path), "-o", str(out_301)], check=True)
        b_216 = out_216.read_bytes()
        b_301 = out_301.read_bytes()
        assert b_216 == b_301 == raw, f"{sym}: dual-NASM mismatch!"

        # co2plasm --verify check against .co
        co_asm = Path(td) / f"{sym}_co.asm"
        co_bin = Path(td) / f"{sym}_co.bin"
        env = dict(os.environ, NASM=nasm_301, LLVM_OBJDUMP=llvm_objdump)
        subprocess.run(
            [
                "python3",
                str(co2plasm),
                str(co_path),
                sym,
                str(co_asm),
                "--blob",
                str(co_bin),
                "--header",
                str(header_path),
                "--verify",
            ],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        assert co_bin.read_bytes() == raw, f"{sym}: co2plasm regenerated blob differs from {bin_path}"

    # 2. AMDHSA 64-byte kernel descriptor audit
    assert len(raw) > 256 and len(raw) % 4 == 0, f"{sym}: invalid blob size {len(raw)}"
    code = raw[256:]
    code_size = len(code)

    lds_size, priv_size, kernarg_size, res0, entry_off = struct.unpack_from("<IIIIQ", raw, 0)
    rsrc3, rsrc1, rsrc2, props = struct.unpack_from("<IIIH", raw, 0x2C)
    assert raw[0x40:0x100] == b"\x00" * 192, f"{sym}: non-zero descriptor padding"
    assert entry_off == 256, f"{sym}: entry_off={entry_off} != 256"
    assert priv_size == 0, f"{sym}: private_segment_fixed_size={priv_size} != 0 (scratch forbidden)"
    assert res0 == 0, f"{sym}: reserved0={res0} != 0"
    assert kernarg_size == want_ka, f"{sym}: kernarg_size={kernarg_size} != {want_ka}"
    assert lds_size == want_lds, f"{sym}: lds_size={lds_size} != {want_lds}"

    gran_vgpr = rsrc1 & 0x3F
    gran_sgpr = (rsrc1 >> 6) & 0xF
    alloc_vgprs = (gran_vgpr + 1) * 16
    assert gran_sgpr == 0, f"{sym}: gran_sgpr={gran_sgpr} != 0"
    assert (rsrc2 & 0x1) == 0, f"{sym}: USE_FLAT_SCRATCH set in rsrc2=0x{rsrc2:x}"
    assert (rsrc2 & 0x80) != 0, f"{sym}: TGID_X_EN not set in rsrc2=0x{rsrc2:x}"
    assert (props & 0x0408) == 0x0408, f"{sym}: WAVE32/KERNARG bits missing in props=0x{props:x}"

    inst_pref = (rsrc3 >> 4) & 0xFF
    user_sgprs = (rsrc2 >> 1) & 0x1F

    # 3. Full disassembly via llvm-mc AND llvm-objdump
    ins = disassemble_llvm_mc(code, llvm_mc, sym)
    od_cnt = disassemble_llvm_objdump(code, llvm_objdump, sym)
    assert od_cnt == len(ins), f"{sym}: objdump count {od_cnt} != llvm-mc {len(ins)}"

    # Verify native 16-VGPR granule covers max referenced VGPR
    max_vgpr = max((max(vregs(op)) for op in ins.values() if vregs(op)), default=0)
    min_gran = ((max_vgpr + 1) + 15) // 16 - 1
    assert gran_vgpr >= min_gran, f"{sym}: gran_vgpr={gran_vgpr} ({alloc_vgprs}) < max_vgpr=v{max_vgpr}"

    # 4. CFG build & barrier audit
    _, pred = build_cfg(ins, sym)
    n_bars, bar_issues = audit_barriers_cfg(ins, pred, sym)
    assert n_bars >= min_bars, f"{sym}: expected >= {min_bars} barriers, found {n_bars}"
    if bar_issues:
        raise AssertionError("\n".join(bar_issues))

    # 5. WMMA hazard check (0 WMMAs => 0 hazards) & hardware FP8 conversion check
    wmma_ops = [op for op in ins.values() if op.startswith("v_wmma")]
    assert len(wmma_ops) == 0, f"{sym}: unexpected WMMA instructions ({len(wmma_ops)})"
    fp8_cvts = [op for op in ins.values() if "v_cvt_pk_fp8_f32" in op]
    assert len(fp8_cvts) > 0, f"{sym}: missing hardware v_cvt_pk_fp8_f32"

    return {
        "sym": sym,
        "bytes": len(raw),
        "code_bytes": code_size,
        "n_inst": len(ins),
        "kernarg": kernarg_size,
        "lds": lds_size,
        "priv": priv_size,
        "max_vgpr": max_vgpr,
        "alloc_vgprs": alloc_vgprs,
        "gran_vgpr": gran_vgpr,
        "user_sgprs": user_sgprs,
        "inst_pref": inst_pref,
        "barriers": n_bars,
        "fp8_cvts": len(fp8_cvts),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-dir", type=Path, required=True)
    ap.add_argument("--co", type=Path, required=True)
    ap.add_argument("--co2plasm", type=Path, default=Path(__file__).resolve().parents[3] / "tools" / "co2plasm.py")
    ap.add_argument("--header", type=Path, default=Path(__file__).resolve().parent / "header.txt")
    ap.add_argument("--nasm-216", default="nasm")
    ap.add_argument("--nasm-301", default="nasm")
    ap.add_argument("--llvm-mc", default="/opt/rocm/llvm/bin/llvm-mc")
    ap.add_argument("--llvm-objdump", default="/opt/rocm/llvm/bin/llvm-objdump")
    args = ap.parse_args()

    results = []
    for sym, ka, lds, min_bars in KERNEL_SPECS:
        info = audit_kernel(
            sym,
            ka,
            lds,
            min_bars,
            args.build_dir,
            args.co,
            args.co2plasm,
            args.header,
            args.nasm_216,
            args.nasm_301,
            args.llvm_mc,
            args.llvm_objdump,
        )
        results.append(info)
        print(
            f"[OK] {info['sym']:26s} {info['bytes']:5d}B (code {info['code_bytes']:4d}B, "
            f"{info['n_inst']:4d} inst) ka={info['kernarg']:3d}B lds={info['lds']:2d}B "
            f"priv={info['priv']}B max_v=v{info['max_vgpr']:<2d}(alloc={info['alloc_vgprs']:2d},g={info['gran_vgpr']}) "
            f"bar={info['barriers']} fp8cvt={info['fp8_cvts']} sha256={info['sha256']}"
        )

    print(
        "[PASS] All 6 E2-4a blobs verified: dual-NASM (2.16.03==3.01), co2plasm --verify, "
        "0 scratch, 16-VGPR granules, CFG barrier wait_dscnt==0, 0 WMMA hazards, llvm-mc/objdump clean!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
