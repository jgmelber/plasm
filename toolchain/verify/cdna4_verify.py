#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""cdna4_verify.py - check NASM ISA encoders against LLVM (default: gfx950).

Test formats (toolchain/isa/tests):
  %include "relative/path.inc"  (additional NASM macros, relative to tests)
  <NASM macro call>      ;= <llvm-mc assembly> [; gfx950-only]
                         ;= <another instruction in the same expansion>
  <kernel descriptor>    ;~ vgpr=N [agpr=N] sgpr=N kernarg=N lds=N tgid=0|1
  <unsupported call>     ;! <expected NASM error substring>

For ';=' lines the script assembles the macro with NASM and the text with
`llvm-mc -mcpu=<target> -show-encoding`, and compares the bytes.
For ';~' lines it builds the same kernel descriptor with an LLVM
.amdhsa_kernel block and compares the 64 bytes.

Needs nasm and llvm-mc (AMD LLVM) on PATH, or LLVM_BIN=<dir>.
Exit status 0 = all tests pass.
"""

import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def tool(name):
    d = os.environ.get("LLVM_BIN")
    return str(Path(d) / name) if d and name != "nasm" else name


def nasm_bytes(inc: Path, body: str, tmp: Path) -> bytes:
    src = tmp / "t.asm"
    out = tmp / "t.bin"
    src.write_text(f'bits 64\n%include "{inc}"\n{body}\nt_next:\n')
    subprocess.run(
        [tool("nasm"), f"-I{inc.parent}/", f"-I{HERE / 'isa'}/", "-f", "bin", str(src), "-o", str(out)],
        check=True,
        capture_output=True,
        text=True,
    )
    return out.read_bytes()


def llvm_encodings(lines, tmp: Path, mcpu: str):
    src = tmp / "l.s"
    src.write_text(".text\n" + "\n".join(lines) + "\n")
    attrs = ["-mattr=+wavefrontsize32"] if mcpu == "gfx1030" else []
    r = subprocess.run(
        [tool("llvm-mc"), "-triple=amdgcn-amd-amdhsa", f"-mcpu={mcpu}", *attrs, "-show-encoding", str(src)],
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode != 0:
        sys.exit("llvm-mc failed:\n" + r.stderr)
    encs = []
    for ln in r.stdout.splitlines():
        m = re.search(r"encoding: \[([^\]]*)\]", ln)
        if m:
            encs.append(bytes(int(x, 16) for x in m.group(1).split(",")))
    if len(encs) != len(lines):
        sys.exit(f"llvm-mc gave {len(encs)} encodings for {len(lines)} lines")
    return encs


def elf_section(data: bytes, want: str) -> bytes:
    (shoff,) = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)

    def sh(i):
        return struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize)

    stro = sh(shstrndx)[4]
    for i in range(shnum):
        s = sh(i)
        name = data[stro + s[0] : data.index(b"\0", stro + s[0])].decode()
        if name == want:
            return data[s[4] : s[4] + s[5]]
    raise KeyError(want)


def llvm_desc(p: dict, tmp: Path, mcpu: str) -> bytes:
    nfv = p["vgpr"]
    if mcpu == "gfx1030":
        settings = """.amdhsa_wavefront_size32 1
  .amdhsa_workgroup_processor_mode 1
  .amdhsa_memory_ordered 1
  .amdhsa_forward_progress 1"""
    else:
        acc = max(4, (nfv + 3) & ~3)
        if p["agpr"]:
            nfv = acc + p["agpr"]
        settings = f".amdhsa_accum_offset {acc}"
    src = tmp / "d.s"
    src.write_text(f""".amdgcn_target "amdgcn-amd-amdhsa--{mcpu}"
.text
.p2align 8
k:
  s_endpgm
.rodata
.p2align 6
.amdhsa_kernel k
  .amdhsa_next_free_vgpr {nfv}
  .amdhsa_next_free_sgpr {p["sgpr"]}
  {settings}
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x {p["tgid"]}
  .amdhsa_kernarg_size {p["kernarg"]}
  .amdhsa_group_segment_fixed_size {p["lds"]}
  .amdhsa_reserve_vcc 0
  .amdhsa_float_denorm_mode_32 3
  .amdhsa_float_denorm_mode_16_64 3
  .amdhsa_dx10_clamp 0
  .amdhsa_ieee_mode 0
.end_amdhsa_kernel
""")
    obj = tmp / "d.o"
    r = subprocess.run(
        [tool("llvm-mc"), "-triple=amdgcn-amd-amdhsa", f"-mcpu={mcpu}", "-filetype=obj", str(src), "-o", str(obj)],
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode != 0:
        sys.exit("llvm-mc (descriptor) failed:\n" + r.stderr)
    return elf_section(obj.read_bytes(), ".rodata")[:64]


def unused_src2_only(got: bytes, want: bytes, ref: str) -> bool:
    """True when `want` differs from `got` only by LLVM >= 24 encoding the unused src2 of a two-source
    VOP3/VOP3P instruction as inline constant 0 (src2 = 0x80) where NASM, and older LLVM, leave 0.
    Hardware ignores the field, so the encodings are equivalent."""
    # VOP3, VOP3P, optionally followed by a literal dword that must match
    if len(got) not in (8, 12) or len(want) != len(got) or want[3] not in (0xD5, 0xCC) or got[8:] != want[8:]:
        return False
    if len(ref.split(",")) > 3:  # dst + two sources at most: a three-source op really uses src2
        return False
    g, w = int.from_bytes(got[:8], "little"), int.from_bytes(want[:8], "little")
    return (g >> 50) & 0x1FF == 0 and g ^ w == 0x80 << 50


def same_encoding(got: bytes, encs, refs, mcpu: str) -> bool:
    want = b"".join(encs)
    if got == want:
        return True
    if mcpu != "gfx1030" or len(got) != len(want):  # only the RDNA2 table is checked this loosely
        return False
    pos = 0
    for enc, ref in zip(encs, refs):
        part = got[pos : pos + len(enc)]
        pos += len(enc)
        if part != enc and not unused_src2_only(part, enc, ref):
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcpu", choices=("gfx950", "gfx942", "gfx90a", "gfx1030"), default="gfx950")
    ap.add_argument("--tests", type=Path)
    ap.add_argument("--inc", type=Path)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    stem = {"gfx1030": "rdna2_gfx1030", "gfx942": "cdna3_gfx942", "gfx90a": "cdna2_gfx90a"}.get(a.mcpu, "cdna4_gfx950")
    inc = a.inc.resolve() if a.inc else HERE / "isa" / f"{stem}.inc"
    tests = a.tests or HERE / "isa" / "tests" / (
        "rdna2_gfx1030_tests.asm" if a.mcpu == "gfx1030" else "cdna4_gfx950_tests.asm"
    )

    ins, descs, rejects = [], [], []
    includes = ""
    skipped = 0
    refs = None
    for n, ln in enumerate(tests.read_text().splitlines(), 1):
        ln = ln.strip()
        if ln.startswith(";="):
            if refs is None or not ln[2:].strip():
                sys.exit(f"line {n}: unexpected or empty ;= continuation")
            refs.append(ln[2:].strip())
            continue
        refs = None
        if ln.startswith(";") or not ln:
            continue
        include = re.fullmatch(r'%include\s+"([^"]+)"', ln)
        if include:
            includes += f'%include "{tests.resolve().parent / include[1]}"\n'
        elif ";=" in ln:
            mac, ref = ln.split(";=", 1)
            only = ref.endswith("; gfx950-only")
            refs = [ref.removesuffix("; gfx950-only").strip()]
            if only and a.mcpu != "gfx950":
                print(f"skip {n:4d} {mac.strip()} (gfx950-only)")
                skipped += 1
            else:
                ins.append((n, mac.strip(), refs))
        elif ";~" in ln:
            mac, spec = ln.split(";~", 1)
            p = {k: int(v, 0) for k, v in (kv.split("=") for kv in spec.split())}
            descs.append((n, mac.strip(), p))
        elif ";!" in ln:
            mac, error = ln.split(";!", 1)
            if not error.strip():
                sys.exit(f"line {n}: missing error substring")
            rejects.append((n, mac.strip(), error.strip()))
        else:
            sys.exit(f"line {n}: no ;=, ;~ or ;! reference")

    fails = 0
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        encs = iter(llvm_encodings([ref for _, _, refs in ins for ref in refs], tmp, a.mcpu))
        for n, mac, refs in ins:
            parts = [next(encs) for _ in refs]
            want = b"".join(parts)
            got = nasm_bytes(inc, includes + mac, tmp)
            ok = same_encoding(got, parts, refs, a.mcpu)
            fails += not ok
            if a.verbose or not ok:
                print(f"{'ok  ' if ok else 'FAIL'} {n:4d} {mac:44s} {'; '.join(refs)}")
                if not ok:
                    print(f"       nasm {got.hex(' ')}\n       llvm {want.hex(' ')}")
        for n, mac, p in descs:
            got = nasm_bytes(inc, includes + mac, tmp)
            want = llvm_desc(p, tmp, a.mcpu)
            # +0x10 kernel_code_entry_byte_offset is a relocation in the LLVM
            # object. Resolve it for the requested layout before comparing.
            entry = int(mac.split()[1].rstrip(","), 0)
            want = want[:16] + struct.pack("<Q", entry) + want[24:]
            ok = len(got) == 64 and got == want
            fails += not ok
            if a.verbose or not ok:
                print(f"{'ok  ' if ok else 'FAIL'} {n:4d} {mac}")
                if not ok:
                    for off in range(0, 64, 16):
                        print(
                            f"       +{off:02x} nasm {got[off : off + 16].hex(' ')}\n"
                            f"           llvm {want[off : off + 16].hex(' ')}"
                        )
        for n, mac, error in rejects:
            try:
                nasm_bytes(inc, includes + mac, tmp)
                diagnostic = "assembly unexpectedly succeeded"
            except subprocess.CalledProcessError as exc:
                diagnostic = exc.stderr.strip()
            ok = any("error:" in line and error in line for line in diagnostic.splitlines())
            fails += not ok
            if a.verbose or not ok:
                print(f"{'ok  ' if ok else 'FAIL'} {n:4d} {mac:44s} expected error: {error}")
                if not ok:
                    print(diagnostic)
    total = len(ins) + len(descs) + len(rejects)
    if skipped:
        print(f"cdna4_verify: {skipped} gfx950-only skipped on {a.mcpu}")
    print(f"cdna4_verify: {total - fails}/{total} pass")
    return 1 if fails else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.stderr)
