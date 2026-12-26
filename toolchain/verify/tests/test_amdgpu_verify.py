# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests of toolchain/verify/amdgpu.py: raw words and a missing s_endpgm fail on every architecture.

CPU-only; needs llvm-objdump (LLVM=<dir>, default /opt/rocm/llvm/bin). With NASM available it also
re-checks the one shipping gfx1201 kernel that relies on a reviewed non-canonical encoding.

No word and no line of a listing is skipped: zero words are listed and judged (v_illegal fails in
front of the last s_endpgm), an instruction llvm-objdump prints with a remark in its operands or
with a note behind its encoding fails (the alignment note of a scalar pair only with --strict), a
tensor instruction with a made-up literal fails, and a line the verifier cannot read fails.

The waiver list (amdgpu.WAIVERS) is tested entry by entry: the reviewed encoding passes and is
reported, and its near neighbours do not: another filler value, the filler in only one of two
unused fields, the neighbouring opcodes, a truncated instruction, another target, --strict. A word
that LLVM decodes with an `Invalid` operand is never waived, whatever its opcode. The expected
result of a neighbour comes from a reading of llvm-objdump's output that this file does itself
(llvm_accepts), not from the verifier under test.

Three things an entry may involve are tested on their own: a literal operand, which makes the
instruction one dword wider and is not judged as an instruction; a waived instruction whose second
dword hides the first word of the next one from the first listing; and v_mov_b16 of gfx1250, which
is decoded with +real-true16 in a stream of its own.
"""

import contextlib
import io
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "toolchain" / "verify"))
import amdgpu

OBJDUMP = str(Path(os.environ.get("LLVM", "/opt/rocm/llvm/bin")) / "llvm-objdump")
NOP = 0xBF800000
ENDPGM = {"gfx1201": 0xBFB00000, "gfx1250": 0xBFB00000, "gfx1151": 0xBFB00000, "gfx1100": 0xBFB00000,
          "gfx1030": 0xBF810000, "gfx950": 0xBF810000, "gfx942": 0xBF810000, "gfx90a": 0xBF810000}  # fmt: skip
SRC0, SRC1, SRC2 = 0, 9, 18  # bit positions of the VOP3 source fields in the second dword

# One shipping example of every entry of amdgpu.WAIVERS: (architecture, dwords, unused fields, note)
APPROVED = (
    ("gfx1201", [0xD7690030, 0x02025328], (SRC2,), "vop3-unused-src:v_cvt_pk_fp8_f32"),
    ("gfx1250", [0xD7690006, 0x02020F06], (SRC2,), "vop3-unused-src:v_cvt_pk_fp8_f32"),
    ("gfx1250", [0xD5EE0822, 0x02010110], (SRC1, SRC2), "vop3-unused-src:v_cvt_pk_f32_fp8_e64"),
    ("gfx1250", [0xD7600021, 0x0201030A], (SRC2,), "vop3-unused-src:v_readlane_b32"),
    ("gfx1250", [0xD7600020, 0x0201010A], (SRC2,), "vop3-unused-src:v_readlane_b32"),  # lane 0: src1 is 0x80 too
    ("gfx1250", [0xCC350000, 0x02023318, 0xCC336000, 0x04022108], (SRC2,),
     "vop3-unused-src:v_wmma_scale_f32_16x16x128_f8f6f4"),
    ("gfx1250", [0xD0710001, 0x7C100000, 0x7C7C2820], (), "tdm-null-fill:tensor_load_to_lds"),
    ("gfx1250", [0xD76D0020, 0x02024120], (SRC2,), "vop3-unused-src:v_cvt_pk_bf16_f32"),
    ("gfx1250", [0xD6A90060, 0x02023D20], (SRC2,), "vop3-unused-src:v_cvt_scale_pk8_bf16_fp8"),
    ("gfx1250", [0xD6A00058, 0x0202E168], (SRC2,), "vop3-unused-src:v_cvt_scale_pk8_bf16_fp4"),
    ("gfx1250", [0xD71F000C, 0x02010012], (SRC2,), "vop3-unused-src:v_mbcnt_lo_u32_b32"),
    ("gfx1250", [0xD5160204, 0x02022104], (SRC2,), "vop3-unused-src:v_max_num_f32_e64"),
    ("gfx1250", [0xCC08403C, 0x1A022310], (SRC2,), "vop3-unused-src:v_pk_min_i16"),
    ("gfx1250", [0xCC284010, 0x1A024110], (SRC2,), "vop3-unused-src:v_pk_mul_f32"),
    ("gfx1250", [0xCC294010, 0x1A024110], (SRC2,), "vop3-unused-src:v_pk_add_f32"),
    # from the compiled kernels of arch/gfx1250/engines/ergo/tep4. A third dword is the literal of a source
    # (0xFF in its field). The second dword of [0xCC29421E, 0x5A02051E] reads as v_fmaak_f32.
    ("gfx1250", [0xD6A9000A, 0x0201FF10, 0x0000007F], (SRC2,), "vop3-unused-src:v_cvt_scale_pk8_bf16_fp8"),
    ("gfx1250", [0xCC2840BA, 0x120374FF, 0x3E0293EE], (SRC2,), "vop3-unused-src:v_pk_mul_f32"),
    ("gfx1250", [0xCC294084, 0x120308FF, 0x2B8CBCCC], (SRC2,), "vop3-unused-src:v_pk_add_f32"),
    ("gfx1250", [0xCC29421E, 0x5A02051E], (SRC2,), "vop3-unused-src:v_pk_add_f32"),
    ("gfx1250", [0xD4110001, 0x0202DE80], (SRC2,), "vop3-unused-src:v_cmp_lt_f32_e64"),
    ("gfx1250", [0xD4110002, 0x02026CFF, 0x80800000], (SRC2,), "vop3-unused-src:v_cmp_lt_f32_e64"),
    ("gfx1250", [0xD4120001, 0x02028207], (SRC2,), "vop3-unused-src:v_cmp_eq_f32_e64"),
    ("gfx1250", [0xD4140001, 0x0202B974], (SRC2,), "vop3-unused-src:v_cmp_gt_f32_e64"),
    ("gfx1250", [0xD4140001, 0x020284FF, 0xC2FC0000], (SRC2,), "vop3-unused-src:v_cmp_gt_f32_e64"),
    ("gfx1250", [0xD4150000, 0x020332FF, 0xFF800000], (SRC2,), "vop3-unused-src:v_cmp_lg_f32_e64"),
    ("gfx1250", [0xD43A0002, 0x020206FF, 0x00008000], (SRC2,), "vop3-unused-src:v_cmp_eq_u16_e64"),
    ("gfx1250", [0xD43D0000, 0x020202FF, 0x00008000], (SRC2,), "vop3-unused-src:v_cmp_ne_u16_e64"),
    ("gfx1250", [0xD4410000, 0x0202D58F], (SRC2,), "vop3-unused-src:v_cmp_lt_i32_e64"),
    ("gfx1250", [0xD4440002, 0x0202100F], (SRC2,), "vop3-unused-src:v_cmp_gt_i32_e64"),
    ("gfx1250", [0xD4440021, 0x020324FF, 0x00000200], (SRC2,), "vop3-unused-src:v_cmp_gt_i32_e64"),
    ("gfx1250", [0xD4460000, 0x0202021E], (SRC2,), "vop3-unused-src:v_cmp_ge_i32_e64"),
    ("gfx1250", [0xD44A0000, 0x02033480], (SRC2,), "vop3-unused-src:v_cmp_eq_u32_e64"),
    ("gfx1250", [0xD44A0004, 0x020204FF, 0x80000000], (SRC2,), "vop3-unused-src:v_cmp_eq_u32_e64"),
    ("gfx1250", [0xD44B0000, 0x0203780C], (SRC2,), "vop3-unused-src:v_cmp_le_u32_e64"),
    ("gfx1250", [0xD44C0000, 0x020200C0], (SRC2,), "vop3-unused-src:v_cmp_gt_u32_e64"),
    ("gfx1250", [0xD44C0012, 0x020240FF, 0x000000FE], (SRC2,), "vop3-unused-src:v_cmp_gt_u32_e64"),
    ("gfx1250", [0xD44D0000, 0x02022080], (SRC2,), "vop3-unused-src:v_cmp_ne_u32_e64"),
    ("gfx1250", [0xD4510006, 0x02008858], (SRC2,), "vop3-unused-src:v_cmp_lt_i64_e64"),
    ("gfx1250", [0xD51D007D, 0x02000445], (SRC2,), "vop3-unused-src:v_xor_b32_e64"),
    ("gfx1250", [0xD6C30024, 0x02024318], (SRC2,), "vop3-unused-src:v_cvt_scalef32_pk8_fp8_f32"),
    ("gfx1250", [0xD71C0043, 0x02028F43], (SRC2,), "vop3-unused-src:v_ldexp_f32"),
    ("gfx1250", [0xD72C00BA, 0x020019C2], (SRC2,), "vop3-unused-src:v_mul_lo_u32"),
    ("gfx1250", [0xD72C0020, 0x0202C8FF, 0x9E3779B1], (SRC2,), "vop3-unused-src:v_mul_lo_u32"),
    ("gfx1250", [0xD72D00C2, 0x02001B0A], (SRC2,), "vop3-unused-src:v_mul_hi_u32"),
    ("gfx1250", [0xD7610000, 0x02010215], (SRC2,), "vop3-unused-src:v_writelane_b32"),
    ("gfx1250", [0xD7610000, 0x02010014], (SRC2,), "vop3-unused-src:v_writelane_b32"),  # lane 0, as v_readlane_b32
    ("gfx1250", [0xD7660091, 0x020377BA], (SRC2,), "vop3-unused-src:v_maximum_f32"),
    ("gfx1250", [0xD680000A, 0x0201000A], (SRC1, SRC2), "vop3-unused-src:v_s_exp_f32"),
    ("gfx1250", [0xD684000B, 0x0201000B], (SRC1, SRC2), "vop3-unused-src:v_s_rcp_f32"),
    ("gfx1250", [0x7E003907], (), "true16:v_mov_b16_e32"),
    ("gfx1250", [0x7FC23978], (), "true16:v_mov_b16_e32"),  # v97.h, v120.l
    ("gfx1250", [0xD59C4041, 0x02010187], (SRC1, SRC2), "true16:v_mov_b16_e64"),
)  # fmt: skip
ALIAS_RE = re.compile(r"/\*v(?:\d+|\[\d+:\d+\])\*/")  # the register alias of gfx1250: `/*v257*/`, `/*v[258:261]*/`
# llvm-objdump line: text, offset, encoding, and what follows the encoding (a branch target, a note)
LINE_RE = re.compile(r"^\t(?P<text>\S.*?)\s*// [0-9A-F]{12}:(?: [0-9A-F]{8})+(?P<tail>.*)$")


def verify(words, arch, strict=False, data_tail=0):
    """(exit status, text printed) of amdgpu.verify_bin for a code stream given as dwords."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "k.bin"
        path.write_bytes(struct.pack(f"<{len(words)}I", *words))
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            rc = amdgpu.verify_bin(path, OBJDUMP, arch, 0, strict, data_tail)
    return rc, out.getvalue()


def llvm_accepts(words, arch):
    """True when llvm-objdump decodes every word of the stream, as shipped, to a clean instruction.

    This file's own reading of the listing (not the verifier's): no raw word, no remark in the
    operands, no note behind the encoding, no v_illegal in front of the last s_endpgm.
    """
    with tempfile.TemporaryDirectory() as tmp:
        obj = Path(tmp) / "k.o"
        obj.write_bytes(amdgpu.wrap_amdgpu_elf(struct.pack(f"<{len(words)}I", *words), "kernel", arch))
        mcpu = "gfx1250" if arch.startswith("gfx1250") else arch
        out = subprocess.check_output([OBJDUMP, "-d", "-z", f"--mcpu={mcpu}", str(obj)], text=True)
    lines = [m for m in map(LINE_RE.match, out.splitlines()) if m]
    texts = [m.group("text") for m in lines]
    assert texts and "..." not in out, out
    last_end = max((i for i, t in enumerate(texts) if t.split()[0] == "s_endpgm"), default=len(texts))
    for i, m in enumerate(lines):
        text = m.group("text")
        if text.startswith(".") or "/*" in ALIAS_RE.sub("", text) or "<unknown>" in text or ";" in m.group("tail"):
            return False
        if (text.split()[0] == "v_illegal" and i < last_end) or (text.startswith("tensor_") and "lit" in text):
            return False
    return True


def not_waived(what, words, arch):
    """A neighbour of a waived encoding: LLVM alone decides, and no waiver is reported."""
    stream = [NOP, *words, NOP, ENDPGM[arch]]
    rc, text = verify(stream, arch)
    want = 0 if llvm_accepts(stream, arch) else 1
    assert rc == want and "VERIFY NOTE" not in text, f"{arch}: {what}: exit {rc}, LLVM says {want}\n{text[-500:]}"
    assert rc == 0 or "VERIFY FAIL" in text, f"{arch}: {what}\n{text[-300:]}"
    return want


def main():
    checks = 0
    for arch, end in ENDPGM.items():
        cases = (
            ("valid stream", [NOP, end], 0),
            ("raw words 0xDEADBEEF 0xCAFEBABE", [0xDEADBEEF, 0xCAFEBABE, NOP, end], 1),
            ("one raw word between valid instructions", [NOP, 0xDEADBEEF, NOP, end], 1),
            ("raw word after s_endpgm", [NOP, end, 0xDEADBEEF], 1),
            ("no s_endpgm", [NOP, NOP], 1),
        )
        for what, words, want in cases:
            rc, text = verify(words, arch)
            assert rc == want, f"{arch}: {what}: exit {rc}, expected {want}\n{text[-600:]}"
            if want:
                assert "VERIFY FAIL" in text and "VERIFY PASS" not in text, f"{arch}: {what}\n{text[-400:]}"
            checks += 1
        # --strict also wants s_endpgm to be the last instruction
        assert verify([end, NOP], arch)[0] == 0 and verify([end, NOP], arch, strict=True)[0] == 1, arch
        checks += 2
        # a constant table behind the code is data only when it is declared (--data-tail), with its exact
        # size, and the instructions end with s_endpgm right in front of it
        table = [0x3F800000, 0x38F22CE1, 0xDEADBEEF]
        tail = 4 * len(table)
        rc, text = verify([NOP, end, *table], arch, data_tail=tail)
        assert rc == 0 and f"{tail} bytes of declared data" in text, f"{arch}: a declared table\n{text[-400:]}"
        assert "deadbeef" not in text.lower(), f"{arch}: the table is listed as instructions"
        refused = (
            ("the table, not declared", [NOP, end, *table], 0, False),
            ("a raw word in front of the table", [NOP, 0xDEADBEEF, end, *table], tail, False),
            ("an instruction between s_endpgm and the table", [NOP, end, NOP, *table], tail, False),
            ("no s_endpgm in front of the table", [NOP, NOP, *table], tail, False),
            ("a table declared one word short", [NOP, end, *table], tail - 4, False),
            ("a table declared one word long", [NOP, end, *table], tail + 4, False),
            ("a table that is the whole stream", table, tail, False),
            ("a size that is not a multiple of 4", [NOP, end, *table], tail - 1, False),
            ("a table with --strict", [NOP, end, *table], tail, True),
        )
        for what, words, size, strict in refused:
            rc, text = verify(words, arch, strict, data_tail=size)
            assert rc == 1 and "VERIFY FAIL" in text and "VERIFY PASS" not in text, f"{arch}: {what}\n{text[-400:]}"
        checks += 2 + len(refused)

    # --- nothing in a listing is skipped -----------------------------------------------------------------------
    # s_setpc_b64 with the odd register s3 as its 64-bit operand: llvm-objdump prints `s[2:3]` and a note
    # that the register is not aligned. The line is an instruction like any other and its word is
    # judged; with --strict, where register use is read from the operands, the note is an error.
    setpc_s3 = {"gfx1030": 0xBE802003, "gfx950": 0xBE801D03, "gfx942": 0xBE801D03, "gfx90a": 0xBE801D03}
    for arch, end in ENDPGM.items():
        modern = arch not in ("gfx950", "gfx942", "gfx90a")  # gfx10 and later: the all-zero word is v_illegal
        odd = setpc_s3.get(arch, 0xBE804803)
        rc, text = verify([NOP, odd, NOP, end], arch)
        assert rc == 0 and "isn't aligned 3" in text, f"{arch}: the line with the note is not in the listing"
        rc, text = verify([NOP, odd, NOP, end], arch, strict=True)
        assert rc == 1 and "isn't aligned 3" in text and "VERIFY PASS" not in text, f"{arch}\n{text[-400:]}"
        assert verify([NOP, odd - 1, NOP, end], arch, strict=True)[0] == 0, f"{arch}: the jump through s[2:3]"
        # a note does not hide what is wrong with the line it is on: raw data, an invalid operand
        for words in ([0xF4337BD1], [0xBEB341B2]) if arch in ("gfx1201", "gfx1250") else ():
            for strict in (False, True):
                rc, text = verify([NOP, *words, NOP, end], arch, strict)
                assert rc == 1 and "isn't aligned" in text, f"{arch} {hex(words[0])} strict={strict}\n{text[-400:]}"
                checks += 1
        # zero words are listed, one by one, and judged: v_illegal on gfx10 and later, an ordinary
        # v_cndmask_b32 on gfx9. Behind the last s_endpgm they are padding, which only --strict refuses.
        for strict in (False, True):
            rc, text = verify([NOP, *[0] * 8, end], arch, strict)
            assert rc == (1 if modern else 0) and "\t..." not in text, f"{arch} strict={strict}\n{text[-400:]}"
            assert text.count("v_illegal" if modern else "v_cndmask_b32") >= 8, f"{arch}: zero words are not listed"
            assert verify([NOP, 0, end], arch, strict)[0] == (1 if modern else 0), f"{arch}: one zero word"
            assert verify([NOP, end, 0, 0, 0, 0], arch, strict)[0] == (1 if strict else 0), f"{arch}: zero padding"
            assert verify([NOP, end, 0, 0, NOP, end], arch, strict)[0] == (1 if modern else 0), arch
            checks += 4
        checks += 3
    # a remark of the disassembler in the operands is an error whether or not it says "invalid" ...
    remarks = (
        ("gfx1201", [0x020004FA, 0xFF013001], "wave_shl is not supported"),
        ("gfx1250", [0x020004FA, 0xFF013C01], "is not supported"),
        ("gfx1100", [0x020004FA, 0xFF014201], "is not supported"),
        ("gfx1030", [0x7E0402FA, 0xFF013001], "wave_shl is not supported"),
        ("gfx942", [0x000004FA, 0xFF016001], "is not supported"),
        ("gfx90a", [0x080004FA, 0xFF000001], "only supports"),
    )
    for arch, words, remark in remarks:
        for strict in (False, True):
            rc, text = verify([NOP, *words, NOP, ENDPGM[arch]], arch, strict)
            assert rc == 1 and remark in text and "VERIFY PASS" not in text, f"{arch}: {remark}\n{text[-500:]}"
            checks += 1
    # ... except the register alias gfx1250 prints behind a VGPR above v255
    rc, text = verify([0xBF8600FF, 0x7E020303, NOP, ENDPGM["gfx1250"]], "gfx1250")
    assert rc == 0 and "/*v769*/" in text, text[-300:]
    # ... and behind a register group: s_set_vgpr_msb and the instruction behind it, from the Ergo TEP4 kernels
    for words, alias in (
        ([0xBF864541, 0x5031FD10], "v_add_nc_u64_e32 v[24:25] /*v[280:281]*/, v[16:17] /*v[272:273]*/, v[254:255]"),
        ([0xBF860041, 0xDBFCA300, 0x02000001], "ds_load_b128 v[2:5] /*v[258:261]*/, v1 /*v257*/ offset:41728"),
        ([0xBF860004, 0xDB7C0000, 0x00005447], "ds_store_b128 v71, v[84:87] /*v[340:343]*/"),
    ):
        for strict in (False, True):
            rc, text = verify([*words, NOP, ENDPGM["gfx1250"]], "gfx1250", strict)
            assert rc == 0 and alias in text and "VERIFY NOTE" not in text, f"strict={strict}: {alias}\n{text[-400:]}"
            assert llvm_accepts([*words, NOP, ENDPGM["gfx1250"]], "gfx1250"), alias
            checks += 1
    # tensor instructions take register groups: a byte that is no register makes LLVM print a "literal"
    # assembled from the instruction's own dwords, without any remark
    end = ENDPGM["gfx1250"]
    for words, want in (([0xD0710001, 0x00100000, 0x7C7C2820], 0), ([0xD0710001, 0x00100000, 0x10182820], 0),
                        ([0xD0710001, 0x00100000, 0x7C7C28FE], 1), ([0xD0710001, 0x7C100000, 0x7C7C28FE], 1),
                        ([0xD0710001, 0x00100000, 0x7C7CFE20], 1), ([0xD0710001, 0x7C100000, 0xFE7C2820], 1)):  # fmt: skip
        for strict in (False, True):
            rc, text = verify([NOP, *words, NOP, end], "gfx1250", strict)
            assert rc == (1 if strict and words[1] >> 24 else want) and (rc or "lit64" not in text), (
                f"tensor {[hex(w) for w in words]} strict={strict}: exit {rc}\n{text[-400:]}"
            )
            checks += 1
    # the listing itself: a line that is neither an instruction nor part of the frame is an error, so is a
    # gap, an elision or a short listing, and an instruction line with any other note than the alignment one
    frame = "\nk.o:\tfile format elf64-amdgpu\n\nDisassembly of section .text:\n\n0000000000000000 <kernel>:\n"
    line = "\t{}  // {:012X}: {}\n".format
    good = frame + line("s_nop 0", 0, "BF800000") + line("s_endpgm", 4, "BFB00000")
    assert amdgpu.judge_listing(good, 8, True) == [] and amdgpu.parse_listing(good) == [(0, "s_nop 0"), (4, "s_endpgm")]
    two_words = frame + line("s_mov_b32 s2, 0x12345678", 0, "BE8200FF 12345678") + line("s_endpgm", 8, "BFB00000")
    assert amdgpu.judge_listing(two_words, 12, True) == [] and amdgpu.scan_listing(two_words)[0][0][2] == 2
    branch = frame + "\ts_branch 0  // 000000000000: BFA00000 <kernel+0x4>\n" + line("s_endpgm", 4, "BFB00000")
    assert amdgpu.judge_listing(branch, 8, True) == []
    target = '\t.amdgcn_target "amdgpu-amd-amdhsa-unknown-gfx1250"\n'
    assert amdgpu.judge_listing(target + good, 8, True) == []
    assert amdgpu.judge_listing(good + "\t.amdgcn_target\n", 8, False)
    half = "v_cvt_pk_fp8_f32 v159.h /*v671.{}*/, v126 /*v638*/, v127 /*v639*/ op_sel:[0,0,1]"
    for suffix, good_alias in (("h", True), ("x", False)):
        listing = frame + line(half.format(suffix), 0, "D769409F 0001FF7E") + line("s_endpgm", 8, "BFB00000")
        assert (amdgpu.judge_listing(listing, 12, False) == []) == good_alias, suffix
        checks += 1
    aligned = frame + "\ts_setpc_b64 s[2:3]  // 000000000000: BE804803 ; Warning: SGPR_64: scalar reg isn't aligned 3\n"
    assert amdgpu.judge_listing(aligned, 4, False) == [] and amdgpu.judge_listing(aligned, 4, True)
    padded = good + line("v_illegal", 8, "00000000")
    assert amdgpu.judge_listing(padded, 12, False) == [] and amdgpu.judge_listing(padded, 12, True)
    for what, listing, nbytes, needle in (
        ("an unreadable line", good + "\ts_new_form s2 @ 000000000008\n", 8, "unreadable listing line"),
        ("another note", frame + "\ts_setpc_b64 s[2:3]  // 000000000000: BE804803 ; Warning: odd\n", 4, "Warning: odd"),
        ("a note behind a branch target", frame + "\ts_branch 0  // 000000000000: BFA00000 <kernel+0x4> ; hm\n", 4,
         "; hm"),
        ("an elided run", frame + line("s_nop 0", 0, "BF800000") + "\t\t...\n" + line("s_endpgm", 28, "BFB00000"),
         32, "not listed as instructions"),
        ("a gap", frame + line("s_nop 0", 0, "BF800000") + line("s_endpgm", 8, "BFB00000"), 12, "4 byte(s)"),
        ("a short listing", good, 12, "covers 8 of 12"),
        ("v_illegal in front of s_endpgm", frame + line("v_illegal", 0, "00000000") + line("s_endpgm", 4, "BFB00000"),
         8, "v_illegal"),
        ("a remark", frame + line("v_mov_b32_dpp v2, v1 /* not supported */ row_mask:0xf", 0, "7E0402FA FF013001"),
         8, "not supported"),
    ):  # fmt: skip
        bad = amdgpu.judge_listing(listing, nbytes, False)
        assert bad and any(needle in why for _off, why in bad), f"{what}: {bad}"
        checks += 1
    # the alias is `v<n>` or `v[<n>:<m>]` and nothing else: any other remark is an error, with an alias beside it too
    insn = "v_add_nc_u64_e32 v[24:25] {}, v[16:17] /*v[272:273]*/, v[254:255]"
    for alias in ("/*v[280:281]*/", "/*v280*/"):
        listing = frame + line(insn.format(alias), 0, "5031FD10") + line("s_endpgm", 4, "BFB00000")
        assert not amdgpu.is_bad_line(insn.format(alias)) and amdgpu.judge_listing(listing, 8, True) == [], alias
        checks += 1
    for remark in ("/*v[280:281] is not supported*/", "/* v[280:281] */", "/*v[280:281:282]*/", "/*v[280:]*/",
                   "/*v[280]*/", "/*v[:281]*/", "/*s[280:281]*/", "/*V[280:281]*/", "/*v280 v281*/", "/*v[280:281],*/",
                   "/*v[280:281]", "/*Invalid register*/", "/**/"):  # fmt: skip
        listing = frame + line(insn.format(remark), 0, "5031FD10") + line("s_endpgm", 4, "BFB00000")
        assert amdgpu.is_bad_line(insn.format(remark)), remark
        assert [off for off, _why in amdgpu.judge_listing(listing, 8, False)] == [0], remark
        checks += 1

    # --- a word LLVM decodes with an invalid operand is an error, never a waiver ---------------------------
    # v_cndmask_b32_e64 v1, s1, s2, <inline constant 0 where a mask register is required>: clearing
    # its "unused" VOP3 source field would turn it into a valid instruction with another mask.
    for arch in ("gfx1201", "gfx1250"):
        end = ENDPGM[arch]
        for words in ([0xD5010001, 0x02000401, end], [NOP, 0xD5010001, 0x02000401, NOP, end]):
            for strict in (False, True):
                rc, text = verify(words, arch, strict)
                assert rc == 1 and "Invalid immediate" in text and "VERIFY NOTE" not in text, (
                    f"{arch} strict={strict}: an invalid immediate was accepted\n{text[-500:]}"
                )
                assert "VERIFY PASS" not in text
                checks += 1
        # the same invalid operand in front of, and behind, an encoding that IS waived: still an error
        approved = next(w for a, w, _f, _n in APPROVED if a == arch)
        for words in ([0xD5010001, 0x02000401, *approved, end], [*approved, 0xD5010001, 0x02000401, end]):
            rc, text = verify(words, arch)
            assert rc == 1 and "VERIFY NOTE" not in text, f"{arch}: invalid operand beside a waiver\n{text[-500:]}"
            checks += 1

    # --- every approved exception, and its near neighbours -----------------------------------------------------
    assert {(a, n.split(":")[1]) for a, _w, _f, n in APPROVED} == {
        (a, w.mnemonic) for a, ws in amdgpu.WAIVERS.items() if a != "gfx1250-strict" for w in ws
    }, "APPROVED does not cover amdgpu.WAIVERS entry by entry"
    assert amdgpu.WAIVERS["gfx1250-strict"] is amdgpu.WAIVERS["gfx1250"]
    elsewhere = [0, 0]  # approved encodings on a target without the entry: decoded by LLVM anyway, refused
    for arch, words, unused, note in APPROVED:
        end = ENDPGM[arch]
        tdm, true16 = note.startswith("tdm-null-fill:"), note.startswith("true16:")
        literal = len(words) == 3 and any((words[1] >> shift) & 0x1FF == 0xFF for shift in (SRC0, SRC1))
        rc, text = verify([NOP, *words, NOP, end], arch)
        assert rc == 0 and f"{note} x1" in text and "VERIFY NOTE" in text, f"{arch} {note}\n{text[-500:]}"
        assert not llvm_accepts([NOP, *words, NOP, end], arch), f"{note}: LLVM decodes it; the waiver is not needed"
        assert verify([NOP, *words, end], arch, strict=True)[0] == 1, f"--strict accepted {note}"
        rc, text = verify([*words, *words, end], arch)  # back to back
        assert rc == 0 and f"{note} x2" in text, f"{arch} {note} twice\n{text[-500:]}"
        checks += 4
        # the canonical form (filler cleared) needs no waiver
        canon = list(words)
        for shift in unused:
            canon[1] &= ~(0x1FF << shift)
        if tdm:
            canon[1] &= 0x00FF0000
        rc, text = verify([*canon, end], arch)
        if not true16:
            assert rc == 0 and "VERIFY NOTE" not in text, f"{note}: canonical form\n{text[-400:]}"
        elif unused:  # v_mov_b16_e64: raw data to the default listing without its filler too, and no entry covers that
            assert rc == 1 and "VERIFY NOTE" not in text and not llvm_accepts([*canon, end], arch), text[-400:]
        else:  # v_mov_b16_e32 has no filler; its opcode is in bits 16:9, so these are its neighbours
            for delta in (-0x200, 0x200):
                not_waived(f"{note}: opcode {delta >> 9:+d}", [words[0] + delta], arch)
        checks += 1

        # another value in the unused field(s)
        for shift in unused:
            for filler in (0x81, 0x7F, 0xC1, 0xFF, 0x100, 0x180):
                mutant = list(words)
                mutant[1] = (mutant[1] & ~(0x1FF << shift)) | (filler << shift)
                assert not_waived(f"{note} with 0x{filler:x} in the unused field", mutant, arch) == 1
                checks += 1
        if len(unused) == 2:  # the filler in only one of the two unused fields
            for shift in unused:
                mutant = list(words)
                mutant[1] &= ~(0x1FF << shift)
                assert not_waived(f"{note} with one unused field cleared", mutant, arch) == 1
                checks += 1
        if tdm:  # the tensor load: other fill byte, stray low bits, another first dword
            for mutant in ([words[0], (words[1] & 0x00FFFFFF) | 0x7B000000, words[2]],
                           [words[0], words[1] | 0x00000001, words[2]],
                           [words[0], words[1] | 0x00007C00, words[2]],
                           [words[0] + 1, words[1], words[2]],
                           [words[0] ^ 0x00010000, words[1], words[2]]):  # fmt: skip
                not_waived(f"{note} mutated to {[hex(w) for w in mutant]}", mutant, arch)
                checks += 1
        # the neighbouring opcodes with the same filler (unless the neighbour is an entry of its own, as
        # v_pk_add_f32 is of v_pk_mul_f32), and the other encoding class
        for delta in (-0x10000, 0x10000, -0x20000, 0x20000):
            if any((words[0] + delta) & w.dw0_mask == w.dw0_value for w in amdgpu.WAIVERS[arch]):
                continue
            not_waived(f"{note}: opcode {delta >> 16:+d}", [words[0] + delta, *words[1:]], arch)
            checks += 1
        not_waived(f"{note}: other encoding class", [words[0] ^ 0x18000000, *words[1:]], arch)
        checks += 1
        # truncated: the stream ends inside the instruction, or its tail is another instruction
        for cut in range(1, len(words)):
            for tail in ([end], [NOP, end]):
                stream = [*words[:cut], *tail]
                rc, text = verify(stream, arch)
                want = 0 if llvm_accepts(stream, arch) else 1
                if len(words) == 2 or cut == 1:
                    want = 1  # the first dword alone is raw data and stays raw data
                if literal and cut == 2:
                    # the word behind the two dwords is the literal, whatever it is: s_nop gives an instruction
                    # (reported), the terminator gives a stream without s_endpgm
                    want = 0 if len(tail) == 2 else 1
                    assert rc == want and (f"{note} x1" in text) == (not rc), f"{note}: the literal cut off"
                    assert rc == 0 or "missing s_endpgm" in text, text[-300:]
                else:
                    assert rc == want and (rc or "VERIFY NOTE" not in text), (
                        f"{arch} {note}: cut after {cut} dword(s), tail {len(tail)}: exit {rc}\n{text[-400:]}"
                    )
                checks += 1
        # a waiver belongs to its target: elsewhere LLVM alone decides (on gfx1030, for one, the dwords of
        # v_cvt_pk_bf16_f32 are an ordinary v_add3_u32 with the constant 0 as its third source)
        for other, other_end in ENDPGM.items():
            if not any(a == other and n == note for a, _w, _f, n in APPROVED):
                stream = [*words, other_end]
                rc, text = verify(stream, other)
                want = 0 if llvm_accepts(stream, other) else 1
                assert rc == want and "VERIFY NOTE" not in text, f"{note} on {other}: exit {rc}\n{text[-400:]}"
                elsewhere[want] += 1
                checks += 1

    assert elsewhere[1] > 80 and elsewhere[0] < 12, elsewhere
    # the two checks on the canonical form, shown with entries that are wrong on purpose: the name it must
    # decode to, and its width
    fp8_1201 = [0xD7690030, 0x02025328, ENDPGM["gfx1201"]]
    real = amdgpu.WAIVERS["gfx1201"]
    try:
        for wrong in (amdgpu.Waiver("x", "v_cvt_pk_f32_fp8", 2, amdgpu.OPCODE_MASK, 0xD7690000, *amdgpu._UNUSED_SRC2),
                      amdgpu.Waiver("x", "v_cvt_pk_fp8_f32", 3, amdgpu.OPCODE_MASK, 0xD7690000, *amdgpu._UNUSED_SRC2)):  # fmt: skip
            amdgpu.WAIVERS["gfx1201"] = (wrong,)
            rc, text = verify(fp8_1201, "gfx1201")
            assert rc == 1 and "VERIFY NOTE" not in text, f"a waiver for {wrong.mnemonic} x{wrong.width} was applied"
            checks += 1
    finally:
        amdgpu.WAIVERS["gfx1201"] = real
    assert verify(fp8_1201, "gfx1201")[0] == 0
    # the canonical form must be the instruction of the listed width: here its second dword takes a literal
    for arch in ("gfx1201", "gfx1250"):
        rc, text = verify([0xD7690030, 0x020252FF, 0x3F800000, ENDPGM[arch]], arch)
        assert rc == 1 and "VERIFY NOTE" not in text, f"{arch}: a waived instruction with a literal operand"
    # the tail of a waived instruction is not the start of another one
    rc, text = verify([0xD0710001, 0x7C100000, 0x7C7C2821, ENDPGM["gfx1250"]], "gfx1250")
    assert rc == 1 and "VERIFY NOTE" not in text, text[-300:]
    checks += 3

    # --- a literal operand is part of its instruction ----------------------------------------------------------
    # v_cmp_lt_f32_e64 s2, <literal>, v54 is three dwords whatever the literal is. As an instruction of its
    # own the literal would be raw data (0xDEADBEEF) or v_illegal (0): it is not judged.
    end = ENDPGM["gfx1250"]
    for lit, shown in ((0x80800000, "0x80800000"), (0xDEADBEEF, "0xdeadbeef"), (0, "0")):
        stream = [NOP, 0xD4110002, 0x02026CFF, lit, NOP, end]
        code = struct.pack(f"<{len(stream)}I", *stream)
        _first, clean, bad, waived = amdgpu.decode_checked(code, OBJDUMP, "gfx1250", False)
        assert bad == [] and waived == [(4, "vop3-unused-src", f"v_cmp_lt_f32_e64 s2, {shown}, v54")], (bad, waived)
        widths = [(off, text.split()[0], ndw) for off, text, ndw, _note in amdgpu.scan_listing(clean)[0]]
        assert widths == [(0, "s_nop", 1), (4, "v_cmp_lt_f32_e64", 3), (16, "s_nop", 1), (20, "s_endpgm", 1)], widths
        rc, text = verify(stream, "gfx1250")
        assert rc == 0 and "vop3-unused-src:v_cmp_lt_f32_e64 x1" in text, text[-400:]
        checks += 1
    # an entry names the source that may be a literal: not its other source, and not every entry has one
    for what, words in (
        ("v_cmp_lt_f32_e64 with a literal second source", [0xD4110002, 0x0201FF36, 0x3F800000]),
        ("v_cmp_eq_f32_e64 with a literal", [0xD4120001, 0x020282FF, 0x3F800000]),
        ("v_cvt_scale_pk8_bf16_fp8 with a literal first source", [0xD6A9000A, 0x020220FF, 0x0000007F]),
        ("v_s_rcp_f32 with a literal", [0xD684000B, 0x020100FF, 0x3F800000]),
    ):
        assert not_waived(what, words, "gfx1250") == 1, what
        checks += 1

    # --- an instruction that the first listing hides -----------------------------------------------------------
    # The second dword of this v_pk_add_f32 reads as v_fmaak_f32, which takes the word behind it as its constant.
    # That word is the first one of the next instruction, so it is on a line of its own only in a listing where
    # the instruction in front of it decodes: the private copy is listed until nothing new shows.
    pk_add = [0xCC29421E, 0x5A02051E]
    chain = [*pk_add, *pk_add, 0xD4120001, 0x02028207, *pk_add, 0xD4110002, 0x02026CFF, 0x80800000, end]
    first = amdgpu.disassemble(struct.pack(f"<{len(chain)}I", *chain), OBJDUMP, "gfx1250")
    assert first.count(".long") == 2 and first.count("v_fmaak_f32") == 3, first
    rc, text = verify(chain, "gfx1250")
    assert rc == 0 and "5 non-canonical" in text and "v_pk_add_f32 x3" in text and "v_cmp_eq_f32_e64 x1" in text, text
    checks += 1
    # what it hides is judged like anything else: a raw word, an invalid operand, a neighbour of an entry
    for what, hidden in (
        ("a raw word", [0xDEADBEEF]),
        ("an invalid operand", [0xD5010001, 0x02000401]),
        ("another filler", [0xD4120001, 0x02068207]),
        ("an opcode without an entry", [0xD4130001, 0x02028207]),
    ):
        for lead in (pk_add, [*pk_add, *pk_add]):
            rc, text = verify([*lead, *hidden, NOP, end], "gfx1250")
            assert rc == 1 and "VERIFY NOTE" not in text and "VERIFY PASS" not in text, f"{what}\n{text[-400:]}"
            checks += 1
    assert verify([*pk_add, *pk_add, end], "gfx1250", strict=True)[0] == 1
    checks += 1

    # --- v_mov_b16 of gfx1250: decoded with +real-true16, in a stream of its own -------------------------------
    mov16 = [0x7E003907, 0xD59C4041, 0x02010187, 0xD4120001, 0x02028207, 0x7FC23978, NOP, end]
    code = struct.pack(f"<{len(mov16)}I", *mov16)
    rc, text = verify(mov16, "gfx1250")
    want = "true16:v_mov_b16_e32 x2, true16:v_mov_b16_e64 x1, vop3-unused-src:v_cmp_eq_f32_e64 x1"
    assert rc == 0 and want in text, text[-400:]
    # The listing as shipped has no v_mov_b16. The clean one has each at its offset, with its dwords, where
    # s_nop words stood in for it, and everything around it as the default listing decodes it.
    first, clean, bad, waived = amdgpu.decode_checked(code, OBJDUMP, "gfx1250", False)
    assert bad == [] and "v_mov_b16" not in first and first.count(".long") == 4, first
    assert [(off, text, ndw) for off, text, ndw, _note in amdgpu.scan_listing(clean)[0]] == [
        (0, "v_mov_b16_e32 v0.l, v7.l", 1),
        (4, "v_mov_b16_e64 v65.h, v135.l op_sel:[0,1]", 2),
        (12, "v_cmp_eq_f32_e64 s1, s7, v65", 2),
        (20, "v_mov_b16_e32 v97.h, v120.l", 1),
        (24, "s_nop 0", 1),
        (28, "s_endpgm", 1),
    ], clean
    assert amdgpu.judge_listing(clean, len(code), True) == [] and [name for _off, name, _text in waived] == [
        "true16", "true16", "vop3-unused-src", "true16"]  # fmt: skip
    # a golden image of the hot-swap gate takes it (and is flagged); --strict does not
    assert amdgpu.decode_checked(code, OBJDUMP, "gfx1250", False, complete=True)[2:] == ([], waived)
    assert [off for off, _why in amdgpu.decode_checked(code, OBJDUMP, "gfx1250", True)[2]] == [0, 4, 12, 20]
    assert verify([*mov16[:-2], end], "gfx1250", strict=True)[0] == 1
    checks += 5
    # the stand-in hides nothing: what is wrong beside a v_mov_b16, or missing behind it, is still an error
    for what, stream in (
        ("a raw word behind it", [0x7E003907, 0xDEADBEEF, end]),
        ("an invalid operand in front of it", [0xD5010001, 0x02000401, 0x7E003907, end]),
        ("no s_endpgm", [NOP, 0x7E003907]),
        ("v_illegal behind it", [0x7E003907, 0, end]),
        ("the e64 form cut off", [NOP, 0xD59C4041, end]),
    ):
        rc, text = verify(stream, "gfx1250")
        assert rc == 1 and "VERIFY PASS" not in text, f"{what}\n{text[-400:]}"
        checks += 1
    # With the attribute the dwords must be the listed v_mov_b16, of the listed width. These are raw data to
    # the default listing only in their first dword, so the stream of their own is what refuses them.
    for what, words in (
        ("a literal source: two dwords, the entry lists one", [0x7E0038FF, 0x12345678]),
        ("a DPP source: v_mov_b16_dpp, two dwords", [0x7E0038E9, NOP]),
        ("a literal source of the e64 form: three dwords", [0xD59C0041, 0x020100FF, 0x12345678]),
        ("op_sel bits that v_mov_b16_e64 does not have", [0xD59C1041, 0x02010187]),
        ("the clamp bit", [0xD59C8041, 0x02010187]),
    ):
        for stream in ([NOP, *words, NOP, end], [0x7E003907, *words, 0xD59C4041, 0x02010187, end]):
            first, clean, bad, waived = amdgpu.decode_checked(
                struct.pack(f"<{len(stream)}I", *stream), OBJDUMP, "gfx1250", False
            )
            assert bad and not waived and clean == first, f"{what}: {waived}"
            assert verify(stream, "gfx1250")[0] == 1, what
            checks += 1
    # the entries are gfx1250's: gfx1201 has the same encodings and no entry
    for words in ([0x7E003907], [0xD59C4041, 0x02010187], mov16[:-1]):
        rc, text = verify([*words, ENDPGM["gfx1201"]], "gfx1201")
        assert rc == 1 and "VERIFY NOTE" not in text, text[-300:]
        checks += 1
    # decode_isolated, entry by entry: the attribute, the mnemonic, the width, and a stream that holds nothing else
    e32, e64 = (
        next(w for w in amdgpu.WAIVERS["gfx1250"] if w.mnemonic == m) for m in ("v_mov_b16_e32", "v_mov_b16_e64")
    )
    assert {(a, w.mnemonic, w.mattr) for a, ws in amdgpu.WAIVERS.items() for w in ws if w.mattr} == {
        (a, w.mnemonic, amdgpu.TRUE16) for a in ("gfx1250", "gfx1250-strict") for w in (e32, e64)
    }, "v_mov_b16 of gfx1250 is the one instruction with a disassembler attribute"
    pair = [(e32, [0x7E003907]), (e64, [0xD59C4041, 0x00000187])]
    assert amdgpu.decode_isolated(pair, OBJDUMP, "gfx1250", amdgpu.TRUE16) == [
        "v_mov_b16_e32 v0.l, v7.l", "v_mov_b16_e64 v65.h, v135.l op_sel:[0,1]"]  # fmt: skip
    for what, entries, mattr in (
        ("without the attribute", pair, ""),
        ("with the attribute switched off", pair, "-real-true16"),
        ("the e64 form with its filler", [(e64, [0xD59C4041, 0x02010187])], amdgpu.TRUE16),
        ("the entries swapped", [(e64, [0x7E003907]), (e32, [0xD59C4041, 0x00000187])], amdgpu.TRUE16),
        ("an instruction that is no v_mov_b16", [(e32, [NOP])], amdgpu.TRUE16),
        ("a second instruction in the dwords of one", [(e32, [0x7E003907, 0x7E003907])], amdgpu.TRUE16),
        ("a literal that takes the terminator", [(e32, [0x7E0038FF])], amdgpu.TRUE16),
    ):
        assert amdgpu.decode_isolated(entries, OBJDUMP, "gfx1250", mattr) is None, what
        checks += 1
    # ... no remark and no note either. v_mov_b16 has neither, so these entries are made up: an instruction
    # with a remark, one with the note of an odd scalar pair, and s_nop to show that they are read at all
    made_up = (
        ("v_cndmask_b32_dpp", [0x020004FA, 0xFF013C01], "is not supported", None),
        ("s_set_pc_i64", [0xBE804803], "isn't aligned 3", None),
        ("s_nop", [NOP], "s_nop 0", ["s_nop 0"]),
    )
    for name, words, needle, want in made_up:
        listing = amdgpu.disassemble(struct.pack(f"<{len(words)}I", *words), OBJDUMP, "gfx1250")
        assert f"\t{name} " in listing and needle in listing, listing
        entry = amdgpu.Waiver("x", name, len(words), 0, 0)
        assert amdgpu.decode_isolated([(entry, words)], OBJDUMP, "gfx1250", "") == want, name
        checks += 1
    # the terminator of that stream is the target's own
    for arch, word in ENDPGM.items():
        assert amdgpu.s_endpgm_word(arch) == word and amdgpu.s_endpgm_word("gfx1250-strict") == ENDPGM["gfx1250"], arch
        checks += 1
    # entries that are wrong on purpose: the name, the width, no attribute, and an opcode slot (VOP1 0x66) that
    # is raw data to the default listing and v_swap_b16 with the attribute
    real = amdgpu.WAIVERS["gfx1250"]
    vop1 = amdgpu.VOP1_OPCODE_MASK
    try:
        for wrong, stream in (
            (amdgpu.Waiver("true16", "v_mov_b16_e64", 1, vop1, 0x7E003800, mattr=amdgpu.TRUE16), [0x7E003907, end]),
            (
                amdgpu.Waiver("true16", "v_mov_b16_e32", 2, vop1, 0x7E003800, mattr=amdgpu.TRUE16),
                [0x7E003907, NOP, end],
            ),
            (amdgpu.Waiver("true16", "v_mov_b16_e32", 1, vop1, 0x7E003800), [0x7E003907, end]),
            (amdgpu.Waiver("true16", "v_mov_b16_e32", 1, vop1, 0x7E00CC00, mattr=amdgpu.TRUE16), [0x7E00CD07, end]),
        ):
            amdgpu.WAIVERS["gfx1250"] = (wrong,)
            rc, text = verify(stream, "gfx1250")
            assert rc == 1 and "VERIFY NOTE" not in text, f"a waiver for {wrong.mnemonic} x{wrong.width} was applied"
            checks += 1
        amdgpu.WAIVERS["gfx1250"] = (amdgpu.Waiver("true16", "v_swap_b16", 1, vop1, 0x7E00CC00, mattr=amdgpu.TRUE16),)
        rc, text = verify([0x7E00CD07, end], "gfx1250")  # the last one, named as what it is: the mechanism applies
        assert rc == 0 and "true16:v_swap_b16 x1" in text, text[-300:]
        # An entry is not consulted for a word LLVM decodes, with an Invalid operand or cleanly. Made up: one
        # that would clear the mask of the v_cndmask_b32_e64 above, and one for s_nop.
        amdgpu.WAIVERS["gfx1250"] = (
            *real,
            amdgpu._two_sources("v_cndmask_b32_e64", 0xD5010000),
            amdgpu.Waiver("true16", "s_nop", 1, 0xFFFFFFFF, NOP, mattr=amdgpu.TRUE16),
        )
        rc, text = verify([NOP, 0x7E003907, 0xD5010001, 0x02000401, end], "gfx1250")
        assert rc == 1 and "Invalid immediate" in text and "VERIFY NOTE" not in text, text[-400:]
        rc, text = verify([NOP, 0x7E003907, NOP, end], "gfx1250")
        assert rc == 0 and "1 non-canonical encoding(s) accepted (true16:v_mov_b16_e32 x1)" in text, text[-400:]
        checks += 3
    finally:
        amdgpu.WAIVERS["gfx1250"] = real
    assert verify([0x7E003907, end], "gfx1250")[0] == 0 and verify([0x7E00CD07, end], "gfx1250")[0] == 1
    checks += 2

    # look-alikes that no entry covers stay errors
    fp8 = [0xD7690030, 0x02025328]
    not_covered = (
        ("gfx1201", [0xD7FF0030, 0x02025328]),  # VOP3 with the 0x80 filler but an opcode unknown to LLVM
        ("gfx1201", [0xD7690030, 0x04025328]),  # another value in the unused field
        ("gfx1250", [0xD0710001, 0x7B000000, 0x7C7C1000]),  # tensor_load_to_lds with another filler byte
        ("gfx1201", [0xD0710001, 0x7C000000, 0x7C7C1000]),  # the gfx1250 entry does not apply to gfx1201
        ("gfx950", fp8),  # no entry at all for gfx950
        ("gfx942", fp8),
        ("gfx1030", fp8),
    )
    for arch, words in not_covered:
        rc, text = verify(words + [ENDPGM[arch]], arch)
        assert rc == 1, f"{arch}: {[hex(w) for w in words]} was accepted\n{text[-500:]}"
        checks += 1

    # the shipping kernel with the non-canonical v_cvt_pk_fp8_f32 (needs NASM to assemble it)
    nasm = os.environ.get("NASM") or shutil.which("nasm")
    kdir = ROOT / "arch" / "gfx1201" / "engines" / "qwen4-dflash2" / "kernels"
    if nasm and (kdir / "k_df_wmma_fp4_b8.asm").exists():
        with tempfile.TemporaryDirectory() as tmp:
            blob = Path(tmp) / "k_df_wmma_fp4_b8.bin"
            inc = [f"-I{ROOT / 'toolchain' / 'isa'}/", f"-I{kdir}/"]
            subprocess.check_call([nasm, *inc, "-f", "bin", str(kdir / "k_df_wmma_fp4_b8.asm"), "-o", str(blob)])
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                rc = amdgpu.verify_bin(blob, OBJDUMP, "gfx1201", 256)
                rc_strict = amdgpu.verify_bin(blob, OBJDUMP, "gfx1201", 256, True)
            assert rc == 0 and "vop3-unused-src:v_cvt_pk_fp8_f32 x4" in out.getvalue(), out.getvalue()[-600:]
            assert rc_strict == 1, "--strict accepted a non-canonical encoding"
            checks += 2
    # a compiled gfx1250 kernel that has all of it: both forms of v_mov_b16, register-group aliases, literal
    # operands, and instructions that the first listing hides
    kdir = ROOT / "arch" / "gfx1250" / "engines" / "ergo" / "tep4" / "kernels"
    if nasm and (kdir / "ergo_qkv_draft_bf16kv_p64.asm").exists():
        with tempfile.TemporaryDirectory() as tmp:
            blob = Path(tmp) / "ergo_qkv_draft_bf16kv_p64.bin"
            dirs = ("toolchain/isa", "arch/gfx1250/runtime", "tools/prof", "serving")
            inc = [f"-I{ROOT / d}/" for d in dirs]
            subprocess.check_call(
                [nasm, *inc, "-f", "bin", str(kdir / "ergo_qkv_draft_bf16kv_p64.asm"), "-o", str(blob)]
            )
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                rc = amdgpu.verify_bin(blob, OBJDUMP, "gfx1250", 256)
                rc_strict = amdgpu.verify_bin(blob, OBJDUMP, "gfx1250", 256, True)
            text = out.getvalue()
            note = text[text.index("VERIFY NOTE") :]
            rules = ("true16:v_mov_b16_e32", "true16:v_mov_b16_e64", "tdm-null-fill:tensor_load_to_lds",
                     "vop3-unused-src:v_pk_mul_f32", "vop3-unused-src:v_s_rcp_f32")  # fmt: skip
            assert rc == 0 and all(f"{rule} x" in note for rule in rules), note[:1200]
            assert rc_strict == 1, "--strict accepted the kernel"
            first, clean, bad, waived = amdgpu.decode_checked(blob.read_bytes()[256:], OBJDUMP, "gfx1250", False)
            raw = {
                off for off, line_text, _ndw, _note in amdgpu.scan_listing(first)[0] if amdgpu.is_raw_line(line_text)
            }
            width = {off: ndw for off, _text, ndw, _note in amdgpu.scan_listing(clean)[0]}
            assert bad == [] and "/*v[258:261]*/" in clean and "/*v257*/" in clean
            assert any(off not in raw for off, _name, _text in waived), "no instruction was hidden"
            assert any(width[off] == 3 for off, name, _text in waived if name == "vop3-unused-src"), "no literal"
            checks += 3
    print(f"amdgpu.py verifier test PASS ({checks} checks, {len(ENDPGM)} architectures, "
          f"{len(APPROVED)} approved encodings with their neighbours)")  # fmt: skip


if __name__ == "__main__":
    main()
