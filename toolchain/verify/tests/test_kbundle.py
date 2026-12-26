# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests of toolchain/verify/kbundle.py: target table, packing, the static gate, the sealed image.

CPU-only; needs llvm-mc, llvm-objdump and llc (LLVM=<dir>, default /opt/rocm/llvm/bin).
  * the per-target facts agree with LLVM for each of the eight -mcpu values: register granules and
    what RSRC1 encodes, the last addressable SGPR, the RSRC3 field, kernel_code_properties, s_endpgm
    (llvm-mc), and the LDS limit and the unit of RSRC2.LDS_SIZE (llc)
  * the scalar instruction lists of the gate are exactly the scalar mnemonics llvm-objdump knows:
    the opcode space of the scalar encoding classes is decoded for every target, and each
    mnemonic must be on the allowed list or in one of the refused groups
  * a kernel packs and checks for every target and every queue kind the target is qualified for
  * every rule of the static gate rejects a planted violation, on every target it applies to:
    words the listing does not show cleanly, refused instructions, trap-handler registers,
    branches, registers against the declared and the allocated counts (Wave32 and Wave64), user
    SGPRs, descriptor and mode bits, queue kind, LDS, scratch
  * a sealed image that was changed afterwards no longer checks
  * a receipt is issued only for an image that passes the gate, and only matches that image
"""

import hashlib
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "toolchain" / "verify"))
import kbundle
from kbundle import KB_Q_AQL, KB_Q_PM4, BundleError

LLVM = Path(os.environ.get("LLVM", "/opt/rocm/llvm/bin"))
OBJDUMP = str(LLVM / "llvm-objdump")
TMP = Path(tempfile.mkdtemp(prefix="kbundle-test-"))
WAVE64 = ("gfx950", "gfx942", "gfx90a")


def kernel_source(tgt, body="s_nop 0", vgprs=8, sgprs=8, lds=0, extra="", user_sgprs=2, scratch=0, accum=None):
    if tgt.rsrc3_kind == kbundle.KB_R3_ACCUM:
        extra += f"\n .amdhsa_accum_offset {accum or min(256, max(4, (vgprs + 3) & ~3))}"
    return f"""
        .text
        .globl k
        .p2align 8
        .type k,@function
k:
        {body}
        s_endpgm
.Lend:
        .size k, .Lend-k
        .rodata
        .p2align 6
        .amdhsa_kernel k
         .amdhsa_group_segment_fixed_size {lds}
         .amdhsa_private_segment_fixed_size {scratch}
         .amdhsa_kernarg_size 16
         .amdhsa_user_sgpr_count {user_sgprs}
         .amdhsa_user_sgpr_kernarg_segment_ptr 1
         .amdhsa_next_free_vgpr {vgprs}
         .amdhsa_next_free_sgpr {sgprs}
         {extra}
        .end_amdhsa_kernel
"""


def assemble(tgt, source, raw_tail=b""):
    src, obj = TMP / "k.s", TMP / "k.o"
    src.write_text(source)
    cmd = [str(LLVM / "llvm-mc"), "-triple=amdgcn-amd-amdhsa", f"-mcpu={tgt.name}", *tgt.mc_attrs, "-filetype=obj"]
    subprocess.run([*cmd, str(src), "-o", str(obj)], check=True, capture_output=True)
    desc, code = kbundle.elf_code_object(obj.read_bytes(), "k")
    return desc, code + raw_tail


def llc_lds(tgt, nbytes):
    """RSRC2.LDS_SIZE as llc programs it for `nbytes` of LDS on the target, or its error message."""
    ll = (
        f"@lds = internal addrspace(3) global [{nbytes} x i8] poison, align 4\n"
        "define amdgpu_cs void @main() {\n  store i8 1, ptr addrspace(3) @lds\n  ret void\n}\n"
    )
    cmd = [str(LLVM / "llc"), "-mtriple=amdgcn--", f"-mcpu={tgt.name}", "-filetype=asm", "-o", "-"]
    r = subprocess.run(cmd, input=ll, capture_output=True, text=True, check=False)
    if r.returncode:
        return r.stderr.strip()
    out = r.stdout.splitlines()
    at = next(i for i, ln in enumerate(out) if ln.split() == [".long", "47180"])  # 0xB84C: COMPUTE_PGM_RSRC2
    return (int(out[at + 1].split()[1]) >> tgt.lds_field_shift) & tgt.lds_field_mask


def scalar_universe(tgt):
    """{mnemonic: a code word that decodes to it}: the scalar encoding classes of the target, opcode by opcode."""
    probes = []
    for op in range(128):  # SOP2, and SOPK in the same space
        probes += [0x80000000 | op << 23 | d << 16 | s1 << 8 | s0 for d, s1, s0 in ((2, 3, 4), (0, 0, 0), (4, 6, 8))]
    for op in range(256):  # SOP1
        probes += [0xBE800000 | d << 16 | op << 8 | s0 for d, s0 in ((2, 4), (0, 0), (0, 4), (2, 0), (4, 6))]
    for op in range(128):  # SOPC, SOPP
        probes += [0xBF000000 | op << 16 | s1 << 8 | s0 for s1, s0 in ((3, 4), (0, 0), (6, 8))]
        probes += [0xBF800000 | op << 16 | simm for simm in (0, 1, 2, 0x10, 0x80)]
    for op in range(256):  # SMEM, old and new encoding
        probes += [base | op << 18 | lo for base in (0xF4000000, 0xC0000000, 0xC0020000) for lo in (2 << 6, 0)]
    nop = 0xBF800000  # spacers: a probe that is the first word of a longer instruction eats these, not a probe
    code = b"".join(struct.pack("<4I", word, nop, nop, nop) for word in probes)
    listing = kbundle.amdgpu.scan_listing(kbundle.amdgpu.disassemble(code, OBJDUMP, tgt.name))[0]
    found, clean = {}, set()
    for off, text, _ndw, note in listing:
        op = text.split()[0]
        if off % 16 == 0 and op.startswith("s_") and op not in clean:
            if not kbundle.amdgpu.is_bad_line(text, note, True):  # prefer a probe the verifier has nothing against
                clean.add(op)
                found[op] = probes[off // 16]
            else:
                found.setdefault(op, probes[off // 16])
    return found, clean


def pack(tgt, desc, code, **kw):
    args = {"golden": False, "generation": 1, "slot": kbundle.KB_SLOT_ANY, "contract": 1, "wg_size": 4 * tgt.wave}
    if len(tgt.queue_kinds()) > 1:
        args["queue"] = tgt.queue_kinds()[0]
    args.update(kw)
    return kbundle.pack_bundle(tgt, desc, code, OBJDUMP, **args)


def rejects(what, needle, fn):
    try:
        fn()
    except BundleError as exc:
        assert needle in str(exc), f"{what}: rejected for another reason: {exc}"
        return 1
    raise AssertionError(f"{what}: was accepted")


def resealed(bundle, *edits):
    """`bundle` with (offset, struct format, value) edits, under a fresh CRC."""
    b = bytearray(bundle)
    for off, fmt, value in edits:
        struct.pack_into(fmt, b, off, value)
    struct.pack_into("<I", b, kbundle.KB_CRC_OFF, kbundle.image_crc(bytes(b)))
    return bytes(b)


def hdr_off(field):
    i = kbundle.HDR_FIELDS.index(field)
    fmt, n, j = kbundle.HDR_STRUCT.format[1:], 0, 0
    while n < i:
        k = j
        while fmt[k].isdigit():
            k += 1
        j, n = k + 1, n + 1
    return kbundle.KB_HDR_OFF + struct.calcsize("<" + fmt[:j])


def main():
    checks = 0
    seen_scalar = set()
    # --- 1. target facts against llvm-mc ------------------------------------------------------------------
    for tgt in kbundle.TARGETS.values():
        cdna = tgt.rsrc3_kind == kbundle.KB_R3_ACCUM
        assert (tgt.name in WAVE64) == (tgt.wave == 64) == bool(tgt.sgpr_granule) == cdna, tgt.name
        for vg in (1, 8, 9, 16, 17, 41, 48, 64, 128, 256):
            desc, _code = assemble(tgt, kernel_source(tgt, vgprs=vg))
            d = kbundle.parse_descriptor(desc + bytes(196))
            got = kbundle.allocated_vgprs(tgt, d["rsrc1"])
            want = -(-vg // tgt.vgpr_granule) * tgt.vgpr_granule
            assert got == want, f"{tgt.name}: {vg} VGPRs -> RSRC1 0x{d['rsrc1']:08x} allocates {got}, expected {want}"
            assert d["kcp"] == tgt.kcp, f"{tgt.name}: kernel_code_properties 0x{d['kcp']:04x}"
            assert bool(d["kcp"] & kbundle.KD_KCP_WAVE32) == (tgt.wave == 32), tgt.name
            assert d["rsrc3"] & ~tgt.rsrc3_mask == 0, f"{tgt.name}: RSRC3 0x{d['rsrc3']:x} outside the mask"
            assert cdna or d["rsrc3"] == 0, f"{tgt.name}: RSRC3 0x{d['rsrc3']:x} without a directive"
            assert kbundle.user_sgprs(d["rsrc2"]) == kbundle.KB_USER_SGPRS_KERNARG, tgt.name
            checks += 1
        # RSRC1.SGPRS: whole blocks of 8 on the Wave64 targets (the assembler adds the registers it
        # reserves), never encoded on the Wave32 targets
        for sg in (1, 2, 3, 8, 10, 11, 16, 24, 50, 90, 96, 98, 99, 102):
            desc, _code = assemble(tgt, kernel_source(tgt, sgprs=sg))
            rsrc1 = kbundle.parse_descriptor(desc + bytes(196))["rsrc1"]
            alloc = kbundle.allocated_sgprs(tgt, rsrc1)
            if tgt.sgpr_granule:
                # the six registers above the kernel's own (VCC, XNACK mask, flat scratch) are allocated with them
                want = -(-(sg + kbundle.KB_SGPR_RESERVED) // 8) * 8
                assert alloc == want, f"{tgt.name}: {sg} SGPRs -> {alloc} allocated, expected {want}"
                assert alloc - tgt.sgpr_granule < tgt.sgpr_max + kbundle.KB_SGPR_RESERVED, f"{tgt.name}: {alloc}"
            else:
                assert kbundle.sgpr_field(rsrc1) == 0 and alloc == tgt.sgpr_max == 106, f"{tgt.name}: 0x{rsrc1:08x}"
            checks += 1
        if tgt.rsrc3_kind == kbundle.KB_R3_INST_PREF:
            top = tgt.rsrc3_mask >> 4
            desc, _ = assemble(tgt, kernel_source(tgt, extra=f".amdhsa_inst_pref_size {top}"))
            assert kbundle.parse_descriptor(desc + bytes(196))["rsrc3"] == tgt.rsrc3_mask, tgt.name
            desc, _ = assemble(tgt, kernel_source(tgt, extra=".amdhsa_inst_pref_size 1"))
            assert kbundle.parse_descriptor(desc + bytes(196))["rsrc3"] == tgt.rsrc3_legacy == 0x10, tgt.name
        _desc, code = assemble(tgt, kernel_source(tgt))
        assert struct.unpack("<I", code[-4:])[0] == tgt.endpgm, f"{tgt.name}: s_endpgm encoding"
        # the last scalar register: llvm-mc takes s(max-1) and nothing above it
        assemble(tgt, kernel_source(tgt, f"s_mov_b32 s{tgt.sgpr_max - 1}, s2", sgprs=min(tgt.sgpr_max, 102)))
        try:
            assemble(tgt, kernel_source(tgt, f"s_mov_b32 s{tgt.sgpr_max}, s2"))
        except subprocess.CalledProcessError:
            checks += 1
        else:
            raise AssertionError(f"{tgt.name}: llvm-mc knows s{tgt.sgpr_max}, the table says {tgt.sgpr_max} SGPRs")
        # RSRC2.LDS_SIZE and the LDS limit, against llc: one unit, two units, the limit, and past it
        unit = 1 << tgt.lds_unit_log2
        for nbytes, want in ((unit, 1), (unit + 1, 2), (2 * unit, 2), (tgt.lds_max, tgt.lds_max // unit)):
            assert llc_lds(tgt, nbytes) == want, f"{tgt.name}: llc folds {nbytes} bytes to {llc_lds(tgt, nbytes)}"
            checks += 1
        assert f"exceeds limit ({tgt.lds_max})" in str(llc_lds(tgt, tgt.lds_max + 4)), f"{tgt.name}: LDS limit"
        assert tgt.lds_max // unit <= tgt.lds_field_mask, f"{tgt.name}: the LDS limit does not fit LDS_SIZE"
        # the exception enables are bits a hot-swappable kernel may not set
        for directive in ("fp_ieee_invalid_op", "fp_denorm_src", "fp_ieee_div_zero", "fp_ieee_overflow",
                          "fp_ieee_underflow", "fp_ieee_inexact", "int_div_zero"):  # fmt: skip
            desc, code = assemble(tgt, kernel_source(tgt, extra=f".amdhsa_exception_{directive} 1"))
            rsrc2 = kbundle.parse_descriptor(desc + bytes(196))["rsrc2"]
            assert rsrc2 & tgt.rsrc2_deny and not rsrc2 & ~tgt.rsrc2_deny & 0x7F000000, f"{tgt.name}: {directive}"
            checks += rejects(f"{tgt.name}: {directive} exception enabled", "exception or reserved bit",
                              lambda t=tgt, d=desc, c=code: pack(t, d, c))  # fmt: skip
        desc, _code = assemble(tgt, kernel_source(tgt))
        d = kbundle.parse_descriptor(desc + bytes(196))
        assert not d["rsrc1"] & tgt.rsrc1_deny and not d["rsrc2"] & tgt.rsrc2_deny and not d["reserved"], tgt.name
        assert tgt.rsrc1_deny == (0xFB500C00 if tgt.wave == 64 else 0x1B500C00) and tgt.rsrc2_deny == 0xFF006040

        # the scalar instructions of the target: each one is on the allowed list or in a refused group
        universe, clean = scalar_universe(tgt)
        refused = {name: why for why, group in kbundle.SCALAR_REFUSED for name in group}
        assert len(universe) > 200 and "s_endpgm" in universe and "s_mov_b32" in universe, (tgt.name, len(universe))
        for name in universe:
            listed = (name in kbundle.SCALAR_ALLOWED) + (name in refused)
            assert listed == 1, f"{tgt.name}: `{name}` is on {listed} of the scalar lists of the gate"
            assert (kbundle.instruction_rule(name) is None) == (name in kbundle.SCALAR_ALLOWED), name
        seen_scalar.update(universe)
        # every refused one, as the first instruction of an otherwise empty kernel
        desc, code = assemble(tgt, kernel_source(tgt))
        by_rule = 0
        for name in sorted(set(universe) & set(refused)):
            body = struct.pack("<4I", universe[name], 0xBF800000, 0xBF800000, 0xBF800000)
            try:
                pack(tgt, desc, body + code, sgprs=16, vgprs=8)
            except BundleError as exc:
                # a probe the verifier decodes cleanly is refused by the instruction rule, with its reason
                if name in clean:
                    assert f"`{name}` is not allowed in a hot-swappable kernel: it {refused[name]}" in str(exc), exc
                    by_rule += 1
                else:
                    assert "instructions:" in str(exc), exc
                checks += 1
            else:
                raise AssertionError(f"{tgt.name}: a kernel with `{name}` was packed")
        assert by_rule >= len(set(universe) & set(refused)) - 2, f"{tgt.name}: only {by_rule} refused by the rule"

        # --- 2. pack + check round trip, for every queue kind the target is qualified for -----------------------
        desc, code = assemble(tgt, kernel_source(tgt, lds=1024))
        d_rsrc2 = kbundle.parse_descriptor(desc + bytes(196))["rsrc2"]
        assert tgt.queue_kinds(), tgt.name
        for queue in tgt.queue_kinds():
            hdr = kbundle.parse_header(pack(tgt, desc, code, queue=queue))
            # a PM4 host programs RSRC2 with the static LDS folded in, as llc does; an AQL queue reads the
            # descriptor, where the field is zero
            want_rsrc2 = d_rsrc2 | ((llc_lds(tgt, 1024) << 15) if queue == KB_Q_PM4 else 0)
            assert not d_rsrc2 & (0x1FF << 15)
            assert hdr["rsrc2"] == want_rsrc2 and hdr["lds_bytes"] == 1024, f"{tgt.name}: rsrc2 0x{hdr['rsrc2']:x}"
            assert hdr["queue"] == queue and hdr["user_sgprs"] == 2 and hdr["sgprs"] == 2
            for golden in (True, False):
                b = pack(tgt, desc, code, golden=golden, generation=0 if golden else 3, slot=5, name=f"t_{tgt.name}",
                         queue=queue)  # fmt: skip
                hdr = kbundle.check_bundle(b, OBJDUMP, tgt.name, queue=queue)
                assert hdr["flags"] == (kbundle.KB_F_GOLDEN if golden else kbundle.KB_F_CANDIDATE)
                assert (hdr["target"], hdr["wave"], hdr["slot"], hdr["name"]) == (
                    tgt.ident,
                    tgt.wave,
                    5,
                    f"t_{tgt.name}",
                )
                assert len(b) == 256 + len(code) and b[:16] == desc[:16] and b[256:] == code
                assert kbundle.check_bundle(b, OBJDUMP)["queue"] == queue, "any qualified kind when none is expected"
                checks += 1
            # a queue kind the target has no backend for
            for other in (KB_Q_PM4, KB_Q_AQL):
                if other not in tgt.queue_kinds():
                    name = kbundle.QUEUE_NAMES[other]
                    checks += rejects(f"{tgt.name} packed for a {name} queue", f"has no {name} backend",
                                      lambda o=other, t=tgt, d=desc, c=code: pack(t, d, c, queue=o))  # fmt: skip
                    forged = resealed(b, (hdr_off("queue"), "<B", other))
                    checks += rejects(f"{tgt.name} relabelled {name}", "is not one",
                                      lambda f=forged: kbundle.check_bundle(f, OBJDUMP))  # fmt: skip
                    checks += rejects(f"{tgt.name} expected as {name}", "expected",
                                      lambda o=other, b=b, t=tgt: kbundle.check_bundle(b, OBJDUMP, t.name, queue=o))  # fmt: skip
        other = next(t for t in kbundle.TARGETS.values() if t.wave != tgt.wave or t.endpgm != tgt.endpgm)
        checks += rejects(
            f"{tgt.name} image checked as {other.name}",
            "expected",
            lambda b=b, o=other: kbundle.check_bundle(b, OBJDUMP, o.name),
        )

    # the two lists name nothing unknown to LLVM (a misspelt entry would allow or refuse nothing)
    listed = set(kbundle.SCALAR_ALLOWED) | {n for _why, group in kbundle.SCALAR_REFUSED for n in group}
    assert listed == seen_scalar, f"not scalar mnemonics of any target: {sorted(listed - seen_scalar)}"
    assert not set(kbundle.SCALAR_ALLOWED) & {n for _why, group in kbundle.SCALAR_REFUSED for n in group}
    for name in ("s_frobnicate_b32", "s_set_pc_b64", "s_mov_b128", "image_load", "lds_direct_load", "exp", "nop"):
        assert kbundle.instruction_rule(name), f"`{name}` is not an instruction the gate knows, and it passes"
    for name in ("v_mov_b32_e32", "ds_load_b32", "global_load_b32", "buffer_store_dword", "tensor_load_to_lds"):
        assert kbundle.instruction_rule(name) is None, name
    checks += 12
    # the LDS and memory families are closed by shape: a load, a store or an atomic, or refused
    shapes = {
        None: (
            "v_add_f32_e32", "v_wmma_f32_16x16x16_f16", "v_permlane16_b32", "v_readlane_b32", "v_cmp_eq_f32_e64_dpp",
            "ds_read_b32", "ds_write2st64_b64", "ds_load_2addr_stride64_b32", "ds_storexchg_2addr_rtn_b64",
            "ds_wrxchg2st64_rtn_b32", "ds_cmpstore_rtn_f64", "ds_add_rtn_u64", "ds_condxchg32_rtn_b64", "ds_nop",
            "ds_bpermute_b32", "ds_swizzle_b32", "ds_load_tr16_b128", "ds_pk_add_rtn_bf16", "ds_sub_clamp_u32",
            "global_load_b128", "global_store_dwordx4", "global_atomic_cmpswap_x2", "global_load_lds_dwordx3",
            "global_load_block", "global_load_async_to_lds_b64", "flat_load_dword", "flat_atomic_pk_add_bf16",
            "buffer_load_format_xyzw", "buffer_store_lds_dword", "buffer_atomic_fcmpswap_x2",
            "tbuffer_store_format_d16_xy", "scratch_load_b96", "scratch_store_short_d16_hi", "tensor_store_from_lds",
        ),
        "addresses registers through another register": (
            "v_movreld_b32_e32", "v_movrels_b32_e64", "v_movrelsd_2_b32_e32", "v_swaprel_b32_e32", "v_swaprel_b32",
            "v_illegal",
        ),
        "is not an LDS load, store or atomic": (
            "ds_gws_init", "ds_gws_sema_release_all", "ds_gws_barrier", "ds_ordered_count", "ds_append", "ds_consume",
            "ds_add_gs_reg_rtn", "ds_sub_gs_reg_rtn", "ds_direct_load", "ds_param_load", "ds_bvh_stack_rtn_b32",
            "ds_atomic_barrier_arrive_rtn_b64", "ds_frobnicate_b32", "ds_nop2",
        ),
        "is not a memory load, store or atomic": (
            "global_inv", "global_wb", "global_wbinv", "global_prefetch_b8", "global_load_monitor_b64",
            "flat_prefetch_b8", "flat_load_monitor_b32", "buffer_inv", "buffer_invl2", "buffer_wbinvl1",
            "buffer_wbinvl1_vol", "buffer_wbl2", "buffer_gl0_inv", "buffer_gl1_inv", "scratch_frob_b32",
        ),
        "belongs to no instruction family": (
            "tensor_save", "tensor_stop", "cluster_load_b32", "cluster_load_async_to_lds_b8", "image_sample",
            "lds_param_load", "export",
        ),
    }  # fmt: skip
    for why, ops in shapes.items():
        for op in ops:
            got = kbundle.instruction_rule(op)
            assert (got is None) if why is None else (got or "").startswith(why), f"`{op}`: {got!r}"
            checks += 1
    # the forms with two addresses scale their offsets: every one of them is known as such
    for op in shapes[None]:
        assert bool(kbundle.DS_TWO_ADDR_RE.search(op)) == any(
            k in op for k in ("2addr", "read2", "write2", "wrxchg2")
        ), op

    # --- 3. queue kind is a fact of the backend: gfx1250 has a direct-PM4 and an AQL one -----------------------
    q = kbundle.TARGETS["gfx1250"]
    desc, code = assemble(q, kernel_source(q, lds=1024))
    checks += rejects("gfx1250 packed without a queue kind", "name the queue kind",
                      lambda: kbundle.pack_bundle(q, desc, code, OBJDUMP, golden=True, generation=0, slot=1, contract=1,
                                                  wg_size=128))  # fmt: skip
    b_pm4, b_aql = pack(q, desc, code, queue=KB_Q_PM4), pack(q, desc, code, queue=KB_Q_AQL)
    assert b_pm4 != b_aql and kbundle.parse_header(b_pm4)["rsrc2"] != kbundle.parse_header(b_aql)["rsrc2"]
    for mine, theirs, bundle in ((KB_Q_PM4, KB_Q_AQL, b_pm4), (KB_Q_AQL, KB_Q_PM4, b_aql)):
        assert kbundle.check_bundle(bundle, OBJDUMP, "gfx1250", queue=mine)["queue"] == mine
        checks += rejects("image sealed for the other queue kind", "expected",
                          lambda b=bundle, t=theirs: kbundle.check_bundle(b, OBJDUMP, "gfx1250", queue=t))  # fmt: skip
        relabelled = resealed(bundle, (hdr_off("queue"), "<B", theirs))  # only the label changed, not RSRC2
        checks += rejects("queue byte changed without RSRC2", "is not what a",
                          lambda b=relabelled: kbundle.check_bundle(b, OBJDUMP, "gfx1250"))  # fmt: skip
    # an AQL backend consumes RSRC3 from the descriptor; a PM4 one needs the capability or the legacy value
    desc3, code3 = assemble(q, kernel_source(q, extra=".amdhsa_inst_pref_size 3"))
    pack(q, desc3, code3, queue=KB_Q_AQL, caps=0)
    checks += rejects("per-image RSRC3 on a PM4 backend without the capability", "programs 0x10 for every kernel",
                      lambda: pack(q, desc3, code3, queue=KB_Q_PM4, caps=0))  # fmt: skip
    desc1, code1 = assemble(q, kernel_source(q, extra=".amdhsa_inst_pref_size 1"))
    pack(q, desc1, code1, queue=KB_Q_PM4, caps=0)
    checks += 3

    # --- 4. the static gate (gfx1201) --------------------------------------------------------------------------
    g = kbundle.TARGETS["gfx1201"]

    def gate(what, needle, body, raw_tail=b"", tgt=g, **kw):
        src_kw = {k: kw.pop(k) for k in ("vgprs", "sgprs", "lds", "scratch", "user_sgprs") if k in kw}
        if "declare_sgprs" in kw:
            kw["sgprs"] = kw.pop("declare_sgprs")
        desc, code = assemble(tgt, kernel_source(tgt, body, **src_kw), raw_tail)
        return rejects(f"{tgt.name}: {what}", needle, lambda: pack(tgt, desc, code, **kw))

    def words(what, needle, *code_words, tgt=g, **kw):
        """A kernel that is these code words and s_endpgm."""
        desc, code = assemble(tgt, kernel_source(tgt))
        body = struct.pack(f"<{len(code_words)}I", *code_words)
        return rejects(f"{tgt.name}: {what}", needle, lambda: pack(tgt, desc, body + code[-4:], **kw))

    # refused instructions, from source, on every target that assembles them (llvm-objdump prints some of
    # them under another name than llvm-mc accepts: s_setpc_b64 is s_set_pc_i64 on gfx1250)
    sources = (
        "s_setpc_b64 s[2:3]", "s_swappc_b64 s[2:3], s[4:5]", "s_sethalt 1", "s_trap 2", "s_icache_inv",
        "s_rfe_b64 s[2:3]", "v_movreld_b32 v0, v1", "s_sendmsg sendmsg(MSG_INTERRUPT)",
        "s_setreg_b32 hwreg(HW_REG_MODE), s2", "s_setkill 1", "s_call_b64 s[2:3], 4",
        "s_mov_b32 m0, 90\n s_movreld_b32 s2, s3", "s_mov_b32 m0, 90\n s_movrels_b64 s[2:3], s[4:5]",
        "s_movrelsd_2_b32 s2, s3", "s_cbranch_g_fork s[2:3], s[4:5]", "s_cbranch_i_fork s[2:3], 1000",
        "s_cbranch_join s2", "s_set_gpr_idx_on s2, 0x1", "s_set_vgpr_msb 0x1", "s_alloc_vgpr s2", "v_illegal",
        "s_subvector_loop_begin s2, 4", "s_setprio 1", "s_dcache_inv", "s_gl1_inv", "s_code_end",
        "s_ttracedata", "s_incperflevel 1", "s_endpgm_saved",
        # outside the scalar classes: register addressing through M0, cache control, state shared between kernels
        "s_mov_b32 m0, 200\n v_swaprel_b32 v1, v2", "global_inv", "global_wb", "global_wbinv scope:SCOPE_SYS",
        "buffer_wbinvl1", "buffer_wbinvl1_vol", "buffer_invl2", "buffer_wbl2", "buffer_gl0_inv", "buffer_gl1_inv",
        "tensor_stop", "ds_gws_init v2 offset:1 gds", "ds_ordered_count v1, v2 offset:4 gds",
    )  # fmt: skip
    refused_on = {}
    for tgt in kbundle.TARGETS.values():
        for body in sources:
            try:
                desc, code = assemble(tgt, kernel_source(tgt, body, sgprs=8))
            except subprocess.CalledProcessError:
                continue  # the target has no such instruction
            # (two of them never get as far as the instruction rules: the verifier calls them bad words)
            needle = (
                f"+0x0 {body}" if body in ("v_illegal", "s_code_end") else "is not allowed in a hot-swappable kernel"
            )
            checks += rejects(f"{tgt.name}: {body}", needle, lambda t=tgt, d=desc, c=code: pack(t, d, c))
            refused_on.setdefault(body, []).append(tgt.name)
    assert all(len(refused_on.get(body, ())) >= 1 for body in sources), sorted(set(sources) - set(refused_on))
    assert len(refused_on["s_setpc_b64 s[2:3]"]) == 8 and "gfx1250" in refused_on["s_set_vgpr_msb 0x1"]
    assert set(refused_on["s_cbranch_join s2"]) == set(WAVE64)
    assert len(refused_on["s_mov_b32 m0, 200\n v_swaprel_b32 v1, v2"]) >= 5 and len(refused_on["global_inv"]) >= 2
    assert "gfx90a" in refused_on["buffer_wbinvl1"] and len(refused_on["buffer_gl0_inv"]) >= 3

    # words the listing does not show as clean instructions. A 64-bit scalar operand at an odd register
    # gets a note of the disassembler, and the registers it prints are then not the ones encoded
    for tgt in kbundle.TARGETS.values():
        setpc = {"gfx1030": 0xBE802003, "gfx950": 0xBE801D03, "gfx942": 0xBE801D03, "gfx90a": 0xBE801D03}
        checks += words("indirect jump through s[3:4]", "scalar reg isn't aligned", setpc.get(tgt.name, 0xBE804803),
                        tgt=tgt)  # fmt: skip
        # zero words: a run that llvm-objdump would elide, and a tail behind s_endpgm. On the Wave32 targets
        # a zero word is v_illegal; on the Wave64 ones it is `v_cndmask_b32 v0, s0, v0`, an instruction like
        # any other, which the gate now sees and judges
        desc, code = assemble(tgt, kernel_source(tgt))
        run = struct.pack("<I", 0xBF800000) + bytes(160) + code
        if tgt.wave == 32:
            checks += rejects(f"{tgt.name}: a run of zero words", "+0x4 v_illegal",
                              lambda t=tgt, d=desc, c=run: pack(t, d, c))  # fmt: skip
        else:
            listing = kbundle.amdgpu.decode_checked(run, OBJDUMP, tgt.name, strict=True)[1]
            ops = [text.split()[0] for _off, text in kbundle.amdgpu.parse_listing(listing)]
            assert ops == ["s_nop"] + ["v_cndmask_b32_e32"] * 40 + ["s_nop", "s_endpgm"], f"{tgt.name}: {ops[:4]}"
            checks += rejects(f"{tgt.name}: zero words that use an undeclared register", "uses s0",
                              lambda t=tgt, d=desc, c=run: kbundle.static_gate(
                                  c, t, {"vgprs": 1, "sgprs": 0, "agprs": 0, "lds_bytes": 0, "lds_dyn_max": 0,
                                         "scratch_bytes": 0}, OBJDUMP, True))  # fmt: skip
        checks += rejects(f"{tgt.name}: zero words behind s_endpgm",
                          "v_illegal" if tgt.wave == 32 else "must end with s_endpgm",
                          lambda t=tgt, d=desc, c=code: pack(t, d, c + bytes(64)))  # fmt: skip
    checks += words("s_mov_b64 into s[103:104]", "scalar reg isn't aligned", 0xBEE70102)
    checks += words("s_mov_b64 into ttmp[5:6]", "scalar reg isn't aligned", 0xBEF10102)
    checks += words("one zero word", "+0x0 v_illegal", 0)
    listing = kbundle.amdgpu.disassemble(struct.pack("<2I", 0xBE804803, 0xBFB00000), OBJDUMP, "gfx1201")
    assert "s[2:3]" in listing and "isn't aligned 3" in listing, "the case above no longer shows the wrong operand"

    # trap-handler registers: read by scalar instructions (gfx11 and gfx12 pass the workgroup ids there), and
    # nothing else; no form with a second destination can reach them
    for body in ("s_mov_b32 ttmp4, s2", "s_cmp_eq_u32 ttmp9, s2", "v_add_co_u32 v1, ttmp4, v2, v3",
                 "v_sub_co_u32 v1, ttmp4, v2, v3", "v_mad_co_u64_u32 v[1:2], ttmp4, v3, v4, v[5:6]",
                 "v_div_scale_f32 v1, ttmp4, v2, v3, v4", "v_mov_b32 v1, ttmp9", "s_mov_b64 ttmp[4:5], s[2:3]"):  # fmt: skip
        checks += gate(body, "may only be a source operand of a scalar instruction", body)
    for name in WAVE64:
        checks += gate("carry out into ttmp", "may only be a source operand of a scalar instruction",
                       "v_add_co_u32_e64 v1, ttmp[4:5], v2, v3", tgt=kbundle.TARGETS[name])  # fmt: skip
    checks += gate("branch out of the image", "which is not an instruction", "s_branch 100")
    checks += gate("branch into the middle of an instruction", "which is not an instruction",
                   "s_branch 1\n s_mov_b32 s2, 0x12345678")  # fmt: skip
    checks += gate("conditional branch before the image", "which is not an instruction", "s_cbranch_scc0 -3")
    checks += rejects("register above the declared count", "uses v20",
                      lambda: pack(g, *assemble(g, kernel_source(g, "v_mov_b32 v20, v1", vgprs=24)), vgprs=8))  # fmt: skip
    checks += rejects("more VGPRs declared than RSRC1 allocates", "RSRC1 allocates 8",
                      lambda: pack(g, *assemble(g, kernel_source(g, vgprs=8)), vgprs=40))  # fmt: skip
    # RSRC1 against the target: more vector registers allocated than it has
    for tgt in kbundle.TARGETS.values():
        base = pack(tgt, *assemble(tgt, kernel_source(tgt)))
        r1 = kbundle.parse_descriptor(base)["rsrc1"]
        for blocks in (tgt.vgpr_max // tgt.vgpr_granule + 1, 64):
            if blocks <= 64 and blocks * tgt.vgpr_granule > tgt.vgpr_max:
                wide = (r1 & ~0x3F) | (blocks - 1)
                checks += rejects(f"{tgt.name}: RSRC1 allocating {blocks * tgt.vgpr_granule} VGPRs",
                                  f"RSRC1 allocates {blocks * tgt.vgpr_granule}, {tgt.name} has {tgt.vgpr_max}",
                                  lambda b=base, w=wide: kbundle.check_bundle(
                                      resealed(b, (0x30, "<I", w), (hdr_off("rsrc1"), "<I", w)), OBJDUMP))  # fmt: skip
        most = (r1 & ~0x3F) | (tgt.vgpr_max // tgt.vgpr_granule - 1)
        assert kbundle.check_bundle(resealed(base, (0x30, "<I", most), (hdr_off("rsrc1"), "<I", most)), OBJDUMP)
        # the descriptor: reserved bytes, kernarg preload, mode bits; the same under a fresh seal
        for what, needle, edits in (
            ("kernarg_preload", "kernarg_preload (0x0004)", ((0x3A, "<H", 4),)),
            ("reserved0", "reserved bytes must be zero", ((0x0C, "<B", 1),)),
            ("reserved1", "reserved bytes must be zero", ((0x2B, "<B", 0x80),)),
            ("reserved3", "reserved bytes must be zero", ((0x3F, "<B", 1),)),
            ("PRIV", "exception or reserved bit", ((0x30, "<I", r1 | 1 << 20), (hdr_off("rsrc1"), "<I", r1 | 1 << 20))),
            ("DEBUG_MODE", "exception or reserved bit",
             ((0x30, "<I", r1 | 1 << 22), (hdr_off("rsrc1"), "<I", r1 | 1 << 22))),
            ("PRIORITY", "exception or reserved bit", ((0x30, "<I", r1 | 1 << 10), (hdr_off("rsrc1"), "<I", r1 | 1 << 10))),
        ):  # fmt: skip
            checks += rejects(f"{tgt.name}: descriptor {what}", needle,
                              lambda b=base, e=edits: kbundle.check_bundle(resealed(b, *e), OBJDUMP))  # fmt: skip
        r2, h2 = kbundle.parse_descriptor(base)["rsrc2"], kbundle.parse_header(base)["rsrc2"]
        for bit in (6, 13, 14, 24, 30, 31):
            checks += rejects(f"{tgt.name}: RSRC2 bit {bit}", "exception or reserved bit",
                              lambda b=base, bit=bit, r2=r2, h2=h2: kbundle.check_bundle(
                                  resealed(b, (0x34, "<I", r2 | 1 << bit), (hdr_off("rsrc2"), "<I", h2 | 1 << bit)),
                                  OBJDUMP))  # fmt: skip
        if KB_Q_AQL in tgt.queue_kinds():
            aql = pack(tgt, *assemble(tgt, kernel_source(tgt, lds=1024)), queue=KB_Q_AQL)
            folded = kbundle.parse_descriptor(aql)["rsrc2"] | (0x1FF << 15)
            checks += rejects(f"{tgt.name}: LDS_SIZE in the descriptor of an AQL kernel", "LDS_SIZE must be 0",
                              lambda b=aql, f=folded: kbundle.check_bundle(
                                  resealed(b, (0x34, "<I", f), (hdr_off("rsrc2"), "<I", f)), OBJDUMP))  # fmt: skip
    # gfx1250 counts the user SGPRs in six bits: 34 of them set the bit the other targets use for traps
    desc34, code34 = assemble(q, kernel_source(q, user_sgprs=34, sgprs=40))
    assert kbundle.parse_descriptor(desc34 + bytes(196))["rsrc2"] & 0x40
    checks += rejects("gfx1250: 34 user SGPRs", "exception or reserved bit",
                      lambda: pack(q, desc34, code34, queue=KB_Q_AQL))  # fmt: skip
    # an LDS size that RSRC2.LDS_SIZE cannot hold is refused, not truncated
    for tgt in kbundle.TARGETS.values():
        if KB_Q_PM4 in tgt.queue_kinds():
            over = (tgt.lds_field_mask + 1) << tgt.lds_unit_log2
            assert kbundle.fold_lds(tgt, KB_Q_PM4, 0, tgt.lds_max) >> 15 == tgt.lds_max >> tgt.lds_unit_log2
            checks += rejects(f"{tgt.name}: {over} bytes of LDS", "more than RSRC2.LDS_SIZE holds",
                              lambda t=tgt, o=over: kbundle.fold_lds(t, KB_Q_PM4, 0, o))  # fmt: skip
    big = pack(q, *assemble(q, kernel_source(q, lds=327680)), queue=KB_Q_PM4)
    assert kbundle.parse_header(big)["rsrc2"] >> 15 & 0x1FF == 320 == llc_lds(q, 327680), "gfx1250: 320 KiB of LDS"
    # scalar registers: against the declared count, and that against what the target has
    checks += gate("SGPR above the declared count", "uses s20, the bundle declares 8 SGPRs", "s_mov_b32 s20, s2",
                   declare_sgprs=8)  # fmt: skip
    checks += gate("SGPR pair above the declared count", "uses s21, the bundle declares 21 SGPRs",
                   "s_load_b64 s[20:21], s[0:1], 0x0", declare_sgprs=21)  # fmt: skip
    checks += gate("more SGPRs declared than the target has", "107 SGPRs declared", "s_nop 0", declare_sgprs=107)
    checks += gate("fewer SGPRs declared than are preloaded", "but 2 are preloaded", "s_nop 0", declare_sgprs=1)
    assert kbundle.parse_header(pack(g, *assemble(g, kernel_source(g, "s_mov_b32 s20, s2"))))["sgprs"] == 21
    # user SGPRs: the contract preloads the kernarg pointer and nothing else
    checks += gate("four user SGPRs", "4 user SGPRs", "s_nop 0", user_sgprs=4)
    good = pack(g, *assemble(g, kernel_source(g, "v_mov_b32 v1, v0")))
    checks += rejects("header user SGPRs that differ from RSRC2", "differs from RSRC2.USER_SGPR",
                      lambda: kbundle.check_bundle(resealed(good, (hdr_off("user_sgprs"), "<H", 3)), OBJDUMP))  # fmt: skip
    checks += rejects("RSRC1.SGPRS on a target that does not encode it", "does not encode an SGPR count",
                      lambda: kbundle.check_bundle(
                          resealed(good, (0x30, "<I", kbundle.parse_descriptor(good)["rsrc1"] | 0x40),
                                   (hdr_off("rsrc1"), "<I", kbundle.parse_descriptor(good)["rsrc1"] | 0x40)), OBJDUMP))  # fmt: skip
    # LDS: needs an allocation; a constant offset must lie inside the STATIC one, whatever a launch may add
    checks += gate("LDS instruction without an LDS allocation", "needs LDS", "ds_store_b32 v1, v2")
    checks += gate(
        "LDS offset past the allocation",
        "reaches past the 512-byte static LDS",
        "ds_load_b32 v1, v2 offset:510",
        lds=512,
    )
    checks += gate("constant LDS offset inside the dynamic maximum only", "reaches past the 512-byte static LDS",
                   "ds_load_b32 v1, v2 offset:600", lds=512, lds_dyn_max=4096)  # fmt: skip
    checks += gate("constant LDS offset with a dynamic allocation only", "reaches past the 0-byte static LDS",
                   "ds_load_b32 v1, v2 offset:4", lds_dyn_max=4096)  # fmt: skip
    checks += gate("dynamic LDS on a backend that launches with the static size", "no `lds-dyn`",
                   "ds_load_b32 v1, v2", lds=512, lds_dyn_max=4096, caps=kbundle.CAP_RSRC3)  # fmt: skip
    checks += gate("dynamic maximum below the static size", "smaller than the static", "s_nop 0", lds=1024,
                   lds_dyn_max=512)  # fmt: skip
    # the two-address forms scale their offsets by the element size (and by 64 with a stride), and a
    # 64-bit access is eight bytes wide
    checks += gate("stride-64 offset", "reaches past the 512-byte static LDS",
                   "ds_load_2addr_stride64_b32 v[1:2], v3 offset0:1 offset1:2", lds=512)  # fmt: skip
    checks += gate("two-address offset", "reaches past the 512-byte static LDS",
                   "ds_load_2addr_b32 v[1:2], v3 offset0:100 offset1:128", lds=512)  # fmt: skip
    checks += gate("64-bit access at the end", "reaches past the 512-byte static LDS",
                   "ds_add_u64 v1, v[2:3] offset:508", lds=512)  # fmt: skip
    # the gfx9 spellings of the same forms, and the exchange forms, which have two addresses as well
    # (register tuples start at an even register: the Wave64 targets assemble no others; one step of the
    # stride-64 64-bit form is 512 bytes, so only its offset 0 lies inside this allocation)
    for name in (*WAVE64, "gfx1030"):
        t9 = kbundle.TARGETS[name]
        for body, legal in (("ds_read2st64_b32 v[2:3], v4 offset1:2", "ds_read2st64_b32 v[2:3], v4 offset1:1"),
                            ("ds_write2_b32 v3, v1, v2 offset1:128", "ds_write2_b32 v3, v1, v2 offset1:127"),
                            ("ds_wrxchg2_rtn_b32 v[2:3], v4, v5, v6 offset1:128",
                             "ds_wrxchg2_rtn_b32 v[2:3], v4, v5, v6 offset1:127"),
                            ("ds_wrxchg2st64_rtn_b64 v[2:5], v6, v[8:9], v[10:11] offset1:1",
                             "ds_wrxchg2st64_rtn_b64 v[2:5], v6, v[8:9], v[10:11]"),
                            ("ds_read_b96 v[2:4], v5 offset:504", "ds_read_b96 v[2:4], v5 offset:500")):  # fmt: skip
            checks += gate(body.split()[0], "reaches past the 512-byte static LDS", body, tgt=t9, lds=512, vgprs=16)
            pack(t9, *assemble(t9, kernel_source(t9, legal, lds=512, vgprs=16)))
            checks += 1
    checks += gate("global data share", "uses the global data share", "ds_add_u32 v1, v2 gds",
                   tgt=kbundle.TARGETS["gfx1030"], lds=512)  # fmt: skip
    # LDS reached without a ds_ instruction
    g1250, g950 = kbundle.TARGETS["gfx1250"], kbundle.TARGETS["gfx950"]
    checks += gate("tensor load", "needs LDS", "tensor_load_to_lds s[0:3], s[4:11]", tgt=g1250, sgprs=16)
    checks += gate("tensor store", "needs LDS", "tensor_store_from_lds s[0:3], s[4:11]", tgt=g1250, sgprs=16)
    checks += gate("global load to LDS", "needs LDS", "global_load_lds_dwordx3 v0, s[2:3]", tgt=g950)
    for name in ("gfx950", "gfx90a", "gfx1030"):
        checks += gate("buffer load to LDS", "needs LDS", "buffer_load_dword off, s[8:11], s3 lds",
                       tgt=kbundle.TARGETS[name], sgprs=16)  # fmt: skip
    checks += gate("global wave sync", "is not allowed", "ds_gws_init v2 offset:1 gds", tgt=kbundle.TARGETS["gfx942"])
    # scratch instructions need the private segment that no backend provisions today
    checks += gate("scratch store", "needs scratch memory", "scratch_store_b32 off, v1, s2 offset:4")
    checks += gate("scratch load", "needs scratch memory", "scratch_load_b32 v1, off, s2 offset:4")
    checks += gate("scratch load", "needs scratch memory", "scratch_load_dword v1, off, s2 offset:4",
                   tgt=kbundle.TARGETS["gfx942"])  # fmt: skip
    checks += gate("flat scratch register", "needs scratch memory", "s_mov_b32 s2, flat_scratch_lo",
                   tgt=kbundle.TARGETS["gfx90a"])  # fmt: skip
    # scratch: no backend provisions it today, so the default refuses it; a capable backend takes it
    checks += gate("kernel with a private segment", "needs scratch memory", "s_nop 0", scratch=64)
    desc_s, code_s = assemble(g, kernel_source(g, scratch=64))
    with_scratch = pack(g, desc_s, code_s, caps=kbundle.DEFAULT_CAPS | kbundle.CAP_SCRATCH)
    assert kbundle.parse_header(with_scratch)["scratch_bytes"] == 64
    checks += rejects("scratch image checked for a backend without scratch", "provisions none",
                      lambda: kbundle.check_bundle(with_scratch, OBJDUMP, "gfx1201"))  # fmt: skip
    checks += rejects("RSRC2.SCRATCH_EN without a private segment", "needs scratch memory",
                      lambda: kbundle.check_bundle(resealed(good, (0x34, "<I", 0x85), (hdr_off("rsrc2"), "<I", 0x85)),
                                                   OBJDUMP))  # fmt: skip
    checks += gate(
        "stream that does not end with s_endpgm",
        "must end with s_endpgm",
        "s_nop 0",
        raw_tail=struct.pack("<I", 0xBF800000),
    )
    checks += gate("raw word in the code", "not gfx1201 instructions", ".long 0xdeadbeef")
    checks += gate("instruction with an invalid immediate", "not gfx1201 instructions", "s_nop 0",
                   raw_tail=struct.pack("<3I", 0xD5010001, 0x02000401, 0xBFB00000), golden=True, generation=0)  # fmt: skip
    checks += rejects("workgroup size that is not whole waves", "workgroup size",
                      lambda: pack(g, *assemble(g, kernel_source(g)), wg_size=48))  # fmt: skip
    # legal neighbours of the rules above still pack
    for body, kw in (("ds_bpermute_b32 v1, v2, v3", {}), ("ds_load_b32 v1, v2 offset:508", {"lds": 512}),
                     ("s_mov_b32 s2, ttmp9", {}), ("s_branch 0", {}), ("s_and_b32 s2, ttmp9, 0xff", {}),
                     ("s_mov_b32 s105, s2", {}), ("ds_add_u64 v1, v[2:3] offset:504", {"lds": 512}),
                     ("ds_load_2addr_b32 v[1:2], v3 offset0:100 offset1:127", {"lds": 512}),
                     ("ds_load_2addr_stride64_b32 v[1:2], v3 offset1:1", {"lds": 512}),
                     ("s_getpc_b64 s[2:3]", {}), ("s_cbranch_scc0 -1", {}), ("v_mov_b32 v1, 0", {})):  # fmt: skip
        pack(g, *assemble(g, kernel_source(g, body, **kw)))
        checks += 1
    with_private = pack(g, *assemble(g, kernel_source(g, "scratch_load_b32 v1, off, s2 offset:4", scratch=64)),
                        caps=kbundle.DEFAULT_CAPS | kbundle.CAP_SCRATCH)  # fmt: skip
    assert kbundle.parse_header(with_private)["scratch_bytes"] == 64
    lds_1250 = pack(g1250, *assemble(g1250, kernel_source(g1250, "tensor_load_to_lds s[0:3], s[4:11]", sgprs=16,
                                                           lds=1024)), queue=KB_Q_AQL)  # fmt: skip
    assert kbundle.parse_header(lds_1250)["lds_bytes"] == 1024
    checks += 2
    dyn = pack(g, *assemble(g, kernel_source(g, "ds_load_b32 v1, v2 offset:508", lds=512)), lds_dyn_max=8192)
    assert kbundle.parse_header(dyn)["lds_dyn_max"] == 8192  # computed addresses may use what a launch adds
    # a reviewed non-canonical encoding: a golden may carry it (flagged), a candidate may not
    desc, code = assemble(g, kernel_source(g, vgprs=56))
    odd = desc, struct.pack("<2I", 0xD7690030, 0x02025328) + code  # descriptor and code, also used further down
    hdr = kbundle.parse_header(pack(g, *odd, golden=True, generation=0))
    assert hdr["flags"] & kbundle.KB_F_NONCANONICAL
    checks += rejects("candidate with a non-canonical encoding", "not gfx1201 instructions", lambda: pack(g, *odd))

    # --- 5. Wave64 targets: SGPR use against the header, the header against RSRC1, RSRC1 against the target ----
    for name in WAVE64:
        t = kbundle.TARGETS[name]
        uses_s20 = "s_mov_b32 s20, s2"
        desc, code = assemble(t, kernel_source(t, uses_s20, sgprs=8))  # RSRC1 allocates 16
        assert kbundle.allocated_sgprs(t, kbundle.parse_descriptor(desc + bytes(196))["rsrc1"]) == 16
        checks += rejects(f"{name}: s20 used, 8 declared, 16 allocated", "uses s20, the bundle declares 8 SGPRs",
                          lambda t=t, d=desc, c=code: pack(t, d, c, sgprs=8))  # fmt: skip
        checks += rejects(f"{name}: s20 used, 21 declared, 16 allocated",
                          "21 SGPRs declared and 6 reserved (VCC, XNACK mask, flat scratch), RSRC1 allocates 16",
                          lambda t=t, d=desc, c=code: pack(t, d, c))  # fmt: skip
        desc, code = assemble(t, kernel_source(t, uses_s20, sgprs=24))  # RSRC1 allocates 32: 24 + 6, in blocks of 8
        ok = pack(t, desc, code)
        assert kbundle.parse_header(ok)["sgprs"] == 21 and kbundle.check_bundle(ok, OBJDUMP, name)
        # a sealed image with a declaration edited afterwards
        checks += rejects(f"{name}: declaration lowered under a fresh seal", "uses s20, the bundle declares 8 SGPRs",
                          lambda b=ok: kbundle.check_bundle(resealed(b, (hdr_off("sgprs"), "<H", 8)), OBJDUMP))  # fmt: skip
        checks += rejects(f"{name}: declaration raised past the allocation", "40 SGPRs declared and 6 reserved",
                          lambda b=ok: kbundle.check_bundle(resealed(b, (hdr_off("sgprs"), "<H", 40)), OBJDUMP))  # fmt: skip
        # the kernel's own registers end six below the allocation: VCC, the XNACK mask and flat scratch follow
        assert kbundle.check_bundle(resealed(ok, (hdr_off("sgprs"), "<H", 26)), OBJDUMP)
        checks += rejects(f"{name}: a declaration that reaches into the reserved registers", "27 SGPRs declared and 6",
                          lambda b=ok: kbundle.check_bundle(resealed(b, (hdr_off("sgprs"), "<H", 27)), OBJDUMP))  # fmt: skip
        r1 = kbundle.parse_descriptor(ok)["rsrc1"]
        most = (r1 & ~(0xF << 6)) | (13 << 6)  # 14 blocks = 112 registers: what the assembler allocates for 102
        assert kbundle.check_bundle(resealed(ok, (0x30, "<I", most), (hdr_off("rsrc1"), "<I", most)), OBJDUMP)
        wide = (r1 & ~(0xF << 6)) | (14 << 6)  # 15 blocks: past the target's last register and its reserved ones
        checks += rejects(f"{name}: RSRC1 allocating past the target", "RSRC1 allocates 120 SGPRs",
                          lambda b=ok, w=wide: kbundle.check_bundle(
                              resealed(b, (0x30, "<I", w), (hdr_off("rsrc1"), "<I", w)), OBJDUMP))  # fmt: skip
        assert kbundle.check_bundle(
            resealed(ok, (0x30, "<I", most), (hdr_off("rsrc1"), "<I", most), (hdr_off("sgprs"), "<H", 102)), OBJDUMP)  # fmt: skip
        checks += rejects(f"{name}: more declared than addressable", "103 SGPRs declared",
                          lambda b=ok, m=most: kbundle.check_bundle(
                              resealed(b, (0x30, "<I", m), (hdr_off("rsrc1"), "<I", m), (hdr_off("sgprs"), "<H", 103)),
                              OBJDUMP))  # fmt: skip

        # accumulation registers (llvm-objdump prints them as aN): one register file with the VGPRs, which
        # end where RSRC3's accumulation offset says the accumulation registers begin
        writes_a5 = "v_accvgpr_write_b32 a5, v2"
        desc, code = assemble(t, kernel_source(t, writes_a5, vgprs=16, accum=8))  # 16 allocated: v0..v7, a0..a7
        assert kbundle.accum_offset(kbundle.parse_descriptor(desc + bytes(196))["rsrc3"]) == 8
        ok = pack(t, desc, code)
        assert (kbundle.parse_header(ok)["agprs"], kbundle.parse_header(ok)["vgprs"]) == (6, 3)
        checks += rejects(f"{name}: a5 used, 2 AGPRs declared", "uses a5, the bundle declares 2 AGPRs",
                          lambda t=t, d=desc, c=code: pack(t, d, c, agprs=2))  # fmt: skip
        assert pack(t, desc, code, agprs=8)
        checks += rejects(f"{name}: more AGPRs than the allocation holds", "the accumulation registers start at 8",
                          lambda t=t, d=desc, c=code: pack(t, d, c, agprs=9))  # fmt: skip
        assert pack(t, desc, code, vgprs=8), "VGPRs up to the accumulation offset"
        checks += rejects(f"{name}: a VGPR declared at the accumulation offset", "the accumulation registers start at 8",
                          lambda t=t, d=desc, c=code: pack(t, d, c, vgprs=9))  # fmt: skip
        desc, code = assemble(t, kernel_source(t, "v_mov_b32 v9, v1", vgprs=16, accum=8))
        checks += rejects(f"{name}: a VGPR inside the accumulation registers", "the accumulation registers start at 8",
                          lambda t=t, d=desc, c=code: pack(t, d, c))  # fmt: skip
    checks += rejects("accumulation registers declared on gfx1201", "has no accumulation registers",
                      lambda: pack(g, *assemble(g, kernel_source(g)), agprs=1))  # fmt: skip

    # --- 6. a sealed image that changed fails its check ---------------------------------------------------------
    for what, off, needle in (("code byte", 0x100, "CRC mismatch"), ("descriptor byte", 0x30, "CRC mismatch"),
                              ("header byte", 0x90, "CRC mismatch")):  # fmt: skip
        bad = bytearray(good)
        bad[off] ^= 0x40
        checks += rejects(f"changed {what}", needle, lambda bad=bad: kbundle.check_bundle(bytes(bad), OBJDUMP))
    checks += rejects(
        "raw word under a valid seal",
        "not gfx1201 instructions",
        lambda: kbundle.check_bundle(resealed(good, (0x104, "<I", 0xDEADBEEF)), OBJDUMP),
    )
    checks += rejects("truncated image", "bundle is", lambda: kbundle.check_bundle(good[:200], OBJDUMP))
    checks += rejects("image of another rule set", "another rule set",
                      lambda: kbundle.check_bundle(resealed(good, (hdr_off("ruleset"), "<Q", 0x1111)), OBJDUMP))  # fmt: skip
    checks += rejects("a `verified` flag inside the image", "reserved header bits",
                      lambda: kbundle.check_bundle(
                          resealed(good, (hdr_off("flags"), "<I", kbundle.KB_F_CANDIDATE | 0x4)), OBJDUMP))  # fmt: skip

    # --- 6b. every header and descriptor field, one wrong value at a time, under a fresh seal ----------------------
    field = dict(zip(kbundle.HDR_FIELDS, kbundle.HDR_STRUCT.unpack_from(good, kbundle.KB_HDR_OFF)))
    assert field["flags"] == kbundle.KB_F_CANDIDATE and field["generation"] == 1 and field["lds_bytes"] == 0
    size = len(good)
    wrong = {
        "magic": ("I", (0, 0x12345678), "bad magic"),
        "abi": ("H", (0, 2), "unsupported bundle ABI"),
        "hdr_bytes": ("H", (0, 128, 256), "unsupported bundle ABI"),
        "target": ("H", (0, 9, 2), ("unknown target id", "expected gfx1201")),
        "wave": ("B", (0, 16, 64), "wave size"),
        "queue": ("B", (0, 2, 3), "queue kind"),
        "flags": ("I", (0, 3, 0x10, 0x4, 0x80000002), ("exactly one of GOLDEN and CANDIDATE", "reserved header bits")),
        "generation": ("Q", (0,), "generation 0 is the golden image"),
        "bundle_bytes": ("I", (0, size - 4, size + 4), "size fields"),
        "code_bytes": ("I", (0, size - 256 - 4, size - 256 + 4), "size fields"),
        "rsrc1": ("I", (field["rsrc1"] ^ 1, field["rsrc1"] | 1 << 20), "differs from the descriptor"),
        "rsrc2": ("I", (field["rsrc2"] ^ 0x80, field["rsrc2"] | 1 << 15), "is not what a pm4 backend"),
        "rsrc3": ("I", (field["rsrc3"] ^ 0x10,), "differs from the descriptor"),
        "kcp": ("H", (0x0008, 0x0409), "differs from the descriptor"),
        "rsrc3_kind": ("B", (0, 2, 3), "is not valid on gfx1201"),
        "barrier": ("B", (3, 255), "launch rule is out of range"),
        "vgprs": ("H", (0, 1, 9), ("VGPRs + 0 AGPRs declared", "uses v1, the bundle declares 1 VGPRs")),
        "sgprs": ("H", (0, 1, 107), ("are preloaded", "SGPRs declared")),
        "agprs": ("H", (1,), "has no accumulation registers"),
        "user_sgprs": ("H", (0, 1, 3), "differs from RSRC2.USER_SGPR"),
        "lds_bytes": ("I", (512,), "differs from the descriptor"),
        "lds_dyn_max": ("I", (65537, 0xFFFFFFFF), "exceeds 65536 bytes"),
        "scratch_bytes": ("I", (16,), "differs from the descriptor"),
        "kernarg_bytes": ("I", (24,), "differs from the descriptor"),
        "wg_size": ("I", (0, 48, 1056, 2048), "workgroup size"),
        "grid_mul": ("I", (0,), "launch rule is out of range"),
        "grid_shr": ("I", (32, 255), "launch rule is out of range"),
        "guard": ("I", (0, 4095, 4097, 2048), "guard"),
        "rsvd": ("I", (1, 0x80000000), "reserved header bits"),
        "ruleset": ("Q", (0, kbundle.hash64(kbundle.KB_RULESET.encode())), "another rule set"),
    }
    for name, (fmt, values, needles) in wrong.items():
        for value in values:
            needles = (needles,) if isinstance(needles, str) else needles
            bad = resealed(good, (hdr_off(name), "<" + fmt, value))
            try:
                kbundle.check_bundle(bad, OBJDUMP, "gfx1201")
            except BundleError as exc:
                assert any(n in str(exc) for n in needles), (
                    f"header {name} = {value:#x}: refused for another reason: {exc}"
                )
                checks += 1
            else:
                raise AssertionError(f"header {name} = {value:#x} was accepted")
    # fields that are the image's own business stay free (a positive control for the loop above)
    for name, fmt, value in (("slot", "I", 7), ("contract", "I", 99), ("isa_hash", "Q", 5), ("source_hash", "Q", 6),
                             ("generation", "Q", 77), ("barrier", "B", 0), ("grid_mul", "I", 3), ("grid_shr", "I", 31),
                             ("wg_size", "I", 1024), ("vgprs", "H", 8), ("sgprs", "H", 106)):  # fmt: skip
        assert kbundle.check_bundle(resealed(good, (hdr_off(name), "<" + fmt, value)), OBJDUMP, "gfx1201"), name
        checks += 1
    # the descriptor alone: each mirrored field, the entry offset, and every byte the contract does not use
    for off, fmt, value, needle in ((0x00, "I", 512, "differs from the descriptor"), (0x04, "I", 16, "differs from"),
                                    (0x08, "I", 24, "differs from the descriptor"), (0x10, "q", 64, "entry offset"),
                                    (0x10, "q", 260, "entry offset"), (0x10, "q", -256, "entry offset"),
                                    (0x2C, "I", field["rsrc3"] ^ 0x10, "differs from the descriptor"),
                                    (0x30, "I", field["rsrc1"] ^ 1, "differs from the descriptor"),
                                    (0x34, "I", 0x86, "is not what a pm4 backend"),
                                    (0x38, "H", 0x0008, "differs from the descriptor")):  # fmt: skip
        checks += rejects(f"descriptor +{off:#x} = {value:#x}", needle,
                          lambda o=off, f=fmt, v=value: kbundle.check_bundle(resealed(good, (o, "<" + f, v)), OBJDUMP))  # fmt: skip
    for off in (*range(0x0C, 0x10), *range(0x18, 0x2C), 0x3A, 0x3B, *range(0x3C, 0x40)):
        for bit in (0x01, 0x80):
            checks += rejects(f"descriptor byte {off:#x}", "reserved bytes must be zero",
                              lambda o=off, b=bit: kbundle.check_bundle(resealed(good, (o, "<B", b)), OBJDUMP))  # fmt: skip
    # kernel_code_properties, both sides together: nothing but the kernarg pointer and the wave size
    for kcp in (0x0409, 0x040A, 0x040C, 0x0418, 0x0428, 0x0448, 0x0C08, 0x0008, 0x0400):
        checks += rejects(f"kernel_code_properties {kcp:#06x}", "kernel_code_properties",
                          lambda k=kcp: kbundle.check_bundle(
                              resealed(good, (0x38, "<H", k), (hdr_off("kcp"), "<H", k)), OBJDUMP))  # fmt: skip
    # RSRC3, both sides together: only the bits the target defines
    for r3 in (0x1010, 0x2010, 0x80000010, 0x11):
        checks += rejects(f"RSRC3 {r3:#x}", "is not valid on gfx1201",
                          lambda r=r3: kbundle.check_bundle(
                              resealed(good, (0x2C, "<I", r), (hdr_off("rsrc3"), "<I", r)), OBJDUMP))  # fmt: skip
    # the LDS limit of the target (the PM4 fold still fits there), static and per launch
    over = pack(g, *assemble(g, kernel_source(g, lds=65536)), lds_dyn_max=65536)
    assert kbundle.parse_header(over)["rsrc2"] >> 15 & 0x1FF == 128
    checks += rejects("static LDS above the target limit", "exceeds 65536 bytes",
                      lambda: kbundle.check_bundle(
                          resealed(over, (0x00, "<I", 66048), (hdr_off("lds_bytes"), "<I", 66048),
                                   (hdr_off("rsrc2"), "<I", kbundle.parse_header(over)["rsrc2"] + (1 << 15)),
                                   (hdr_off("lds_dyn_max"), "<I", 0)), OBJDUMP))  # fmt: skip
    # the fold rounds up, as llc does, also for sizes that are no multiple of the unit
    for tgt in kbundle.TARGETS.values():
        if KB_Q_PM4 in tgt.queue_kinds():
            for nbytes in (1, 513, 1000, 1025, 2049, 4097, tgt.lds_max - 1):
                got = kbundle.fold_lds(tgt, KB_Q_PM4, 0, nbytes) >> tgt.lds_field_shift
                assert got == llc_lds(tgt, nbytes), (
                    f"{tgt.name}: {nbytes} bytes fold to {got}, llc says {llc_lds(tgt, nbytes)}"
                )
                checks += 1
    # golden, candidate and the non-canonical flag, on sealed images
    waived = pack(g, *odd, golden=True, generation=0)
    plain = pack(g, *assemble(g, kernel_source(g, "v_mov_b32 v1, v0")), golden=True, generation=0)
    f_gold, f_cand, f_nc = kbundle.KB_F_GOLDEN, kbundle.KB_F_CANDIDATE, kbundle.KB_F_NONCANONICAL
    for what, bundle, flags, generation, needle in (
        ("a golden with a waived encoding relabelled candidate, flag kept", waived, f_cand | f_nc, 1, "may not rely"),
        ("the same with the flag dropped", waived, f_cand, 1, "not gfx1201 instructions"),
        ("a golden with a waived encoding and the flag cleared", waived, f_gold, 0, "NONCANONICAL flag does not match"),
        ("a canonical golden with the flag set", plain, f_gold | f_nc, 0, "NONCANONICAL flag does not match"),
        ("a golden with a generation", plain, f_gold, 3, "generation 0 is the golden image"),
        ("a candidate of generation 0", good, f_cand, 0, "generation 0 is the golden image"),
        ("golden and candidate at once", plain, f_gold | f_cand, 0, "exactly one of GOLDEN and CANDIDATE"),
        ("neither golden nor candidate", plain, 0, 0, "exactly one of GOLDEN and CANDIDATE"),
    ):
        checks += rejects(what, needle,
                          lambda b=bundle, f=flags, n=generation: kbundle.check_bundle(
                              resealed(b, (hdr_off("flags"), "<I", f), (hdr_off("generation"), "<Q", n)), OBJDUMP))  # fmt: skip
    assert kbundle.check_bundle(waived, OBJDUMP)["flags"] == f_gold | f_nc

    # --- 7. the receipt: issued by the gate, for exactly the bytes it accepted -----------------------------------
    receipt = kbundle.issue_receipt(good, OBJDUMP, "gfx1201")
    r1_good = kbundle.parse_descriptor(good)["rsrc1"]
    magic, version, ruleset, digest = kbundle.RECEIPT_STRUCT.unpack(receipt)
    assert (len(receipt), magic, version, ruleset) == (48, kbundle.KR_MAGIC, 1, kbundle.KB_RULESET_HASH)
    assert digest == hashlib.sha256(good).digest() and kbundle.receipt_error(receipt, good) is None
    renamed = resealed(good, (hdr_off("name"), "<B", ord("Z")))  # still a valid bundle, with its own CRC
    assert kbundle.check_bundle(renamed, OBJDUMP) and "other bytes" in kbundle.receipt_error(receipt, renamed)
    assert "another rule set" in kbundle.receipt_error(receipt[:8] + bytes(8) + receipt[16:], good)
    assert "not a receipt" in kbundle.receipt_error(good[:48], good) and "48 bytes" in kbundle.receipt_error(b"", good)
    assert "not a receipt" in kbundle.receipt_error(receipt[:4] + struct.pack("<I", 2) + receipt[8:], good), "version"
    # the identity in a receipt is the rules themselves: the name, and both files that hold them, by content
    here = ROOT / "toolchain" / "verify"
    parts = [kbundle.KB_RULESET.encode()] + [
        hashlib.sha256((here / name).read_bytes().replace(b"\r\n", b"\n")).digest()
        for name in ("kbundle.py", "amdgpu.py")
    ]
    assert ruleset == int.from_bytes(hashlib.sha256(b"\0".join(parts)).digest()[:8], "little"), "rule-set identity"
    assert ruleset != kbundle.hash64(kbundle.KB_RULESET.encode()), "the identity is more than the name"
    # issue_receipt runs the gate for the backend the caller names
    checks += rejects("receipt for the other queue kind", "expected aql",
                      lambda: kbundle.issue_receipt(b_pm4, OBJDUMP, "gfx1250", queue=KB_Q_AQL))  # fmt: skip
    checks += rejects("receipt for a backend without per-image RSRC3", "programs 0x10 for every kernel",
                      lambda: kbundle.issue_receipt(pack(q, desc3, code3, queue=KB_Q_PM4), OBJDUMP, queue=KB_Q_PM4, caps=0))  # fmt: skip
    checks += rejects(
        "receipt for another target", "expected gfx1250", lambda: kbundle.issue_receipt(good, OBJDUMP, "gfx1250")
    )
    # no receipt for an image the gate refuses, however well it is sealed
    for what, needle, bundle in (
        ("raw word", "not gfx1201 instructions", resealed(good, (0x104, "<I", 0xDEADBEEF))),
        ("scratch", "provisions none", with_scratch),
        ("forged declaration", "uses v1, the bundle declares 1 VGPRs", resealed(good, (hdr_off("vgprs"), "<H", 1))),
        ("indirect jump", "scalar reg isn't aligned", resealed(good, (0x100, "<I", 0xBE804803))),
        ("zero word", "+0x0 v_illegal", resealed(good, (0x100, "<I", 0))),
        ("privilege bit", "exception or reserved bit", resealed(good, (0x30, "<I", r1_good | 1 << 20),
                                                                (hdr_off("rsrc1"), "<I", r1_good | 1 << 20))),
    ):  # fmt: skip
        checks += rejects(f"receipt for an image with a {what}", needle,
                          lambda b=bundle: kbundle.issue_receipt(b, OBJDUMP))  # fmt: skip
    checks += 5

    # --- 8. command line ---------------------------------------------------------------------------------------------
    tool = [sys.executable, "-B", str(ROOT / "toolchain" / "verify" / "kbundle.py"), "--objdump", OBJDUMP]
    assemble(g, kernel_source(g, "v_mov_b32 v1, v0"))
    out, rcpt = TMP / "k.kbn", TMP / "k.rcpt"
    subprocess.run([*tool, "pack", "--target", "gfx1201", "--elf", str(TMP / "k.o"), "--symbol", "k", "--golden",
                    "--wg-size", "64", "-o", str(out), "--receipt", str(rcpt)], check=True, capture_output=True)  # fmt: skip
    assert kbundle.receipt_error(rcpt.read_bytes(), out.read_bytes()) is None
    r = subprocess.run([*tool, "check", str(out), "--target", "gfx1201", "--receipt", str(rcpt)], capture_output=True,
                       text=True, check=False)  # fmt: skip
    assert r.returncode == 0 and "KBUNDLE CHECK PASS" in r.stdout, r.stdout + r.stderr
    r = subprocess.run([*tool, "check", str(out), "--target", "gfx950"], capture_output=True, text=True, check=False)
    assert r.returncode == 1 and "KBUNDLE FAIL" in r.stderr
    r = subprocess.run([*tool, "check", str(out), "--queue", "aql"], capture_output=True, text=True, check=False)
    assert r.returncode == 1 and "expected aql" in r.stderr, r.stderr
    assert "magic" in subprocess.run([*tool, "dump", str(out)], capture_output=True, text=True, check=True).stdout
    legacy = TMP / "legacy.bin"  # a legacy blob (descriptor, zero padding, code) packs too
    legacy.write_bytes(out.read_bytes()[:64] + bytes(192) + out.read_bytes()[256:])
    subprocess.run([*tool, "pack", "--target", "gfx1201", "--blob", str(legacy), "--golden", "--wg-size", "64",
                    "-o", str(TMP / "legacy.kbn")], check=True, capture_output=True)  # fmt: skip
    assert (TMP / "legacy.kbn").read_bytes()[256:] == out.read_bytes()[256:]
    # `receipt` runs the gate again; a receipt does not fit another image
    subprocess.run([*tool, "receipt", str(TMP / "legacy.kbn"), "-o", str(TMP / "legacy.rcpt")], check=True,
                   capture_output=True)  # fmt: skip
    r = subprocess.run([*tool, "check", str(out), "--receipt", str(TMP / "legacy.rcpt")], capture_output=True,
                       text=True, check=False)  # fmt: skip
    assert r.returncode == 1 and "other bytes" in r.stderr, r.stderr
    (TMP / "bad.kbn").write_bytes(resealed(out.read_bytes(), (0x104, "<I", 0xDEADBEEF)))
    r = subprocess.run([*tool, "receipt", str(TMP / "bad.kbn"), "-o", str(TMP / "bad.rcpt")], capture_output=True,
                       text=True, check=False)  # fmt: skip
    assert r.returncode == 1 and not (TMP / "bad.rcpt").exists(), "a receipt was written for a refused image"
    evil = TMP / "evil.bin"  # a blob whose first code word is an indirect jump the listing shows wrongly
    evil.write_bytes(out.read_bytes()[:64] + bytes(192) + struct.pack("<2I", 0xBE804803, 0xBFB00000))
    r = subprocess.run([*tool, "pack", "--target", "gfx1201", "--blob", str(evil), "--generation", "1", "--wg-size",
                        "64", "-o", str(TMP / "evil.kbn"), "--receipt", str(TMP / "evil.rcpt")], capture_output=True,
                       text=True, check=False)  # fmt: skip
    assert r.returncode == 1 and "scalar reg isn't aligned" in r.stderr, r.stderr
    assert not (TMP / "evil.kbn").exists() and not (TMP / "evil.rcpt").exists()
    r = subprocess.run([*tool, "ruleset"], capture_output=True, text=True, check=True)
    assert r.stdout.split() == [kbundle.KB_RULESET, f"0x{kbundle.KB_RULESET_HASH:016X}"], r.stdout
    stray = TMP / "stray.bin"  # bytes 64..255 of a legacy blob are padding: anything else there is refused
    stray.write_bytes(out.read_bytes()[:64] + b"\x01" + bytes(191) + out.read_bytes()[256:])
    r = subprocess.run([*tool, "pack", "--target", "gfx1201", "--blob", str(stray), "--golden", "--wg-size", "64",
                        "-o", str(TMP / "stray.kbn")], capture_output=True, text=True, check=False)  # fmt: skip
    assert r.returncode == 1 and "neither zero nor a bundle header" in r.stderr, r.stderr
    # the queue kind and the capabilities of the backend are named on the command line
    assemble(q, kernel_source(q, lds=1024))
    r = subprocess.run([*tool, "pack", "--target", "gfx1250", "--elf", str(TMP / "k.o"), "--symbol", "k", "--golden",
                        "--wg-size", "64", "-o", str(TMP / "q.kbn")], capture_output=True, text=True, check=False)  # fmt: skip
    assert r.returncode == 1 and "name the queue kind" in r.stderr, r.stderr
    for kind in ("pm4", "aql"):
        subprocess.run([*tool, "pack", "--target", "gfx1250", "--elf", str(TMP / "k.o"), "--symbol", "k", "--golden",
                        "--wg-size", "64", "--queue", kind, "-o", str(TMP / f"q_{kind}.kbn")], check=True,
                       capture_output=True)  # fmt: skip
        r = subprocess.run([*tool, "check", str(TMP / f"q_{kind}.kbn"), "--queue", kind], capture_output=True,
                           text=True, check=False)  # fmt: skip
        assert r.returncode == 0 and f"gfx1250/{kind}" in r.stdout, r.stdout + r.stderr
    assemble(g, kernel_source(g, scratch=64))
    base = [*tool, "pack", "--target", "gfx1201", "--elf", str(TMP / "k.o"), "--symbol", "k", "--golden", "--wg-size",
            "64", "-o", str(TMP / "s.kbn")]  # fmt: skip
    r = subprocess.run(base, capture_output=True, text=True, check=False)
    assert r.returncode == 1 and "needs scratch memory" in r.stderr, r.stderr
    subprocess.run([*base, "--backend-caps", "rsrc3,lds-dyn,scratch"], check=True, capture_output=True)
    r = subprocess.run([*base, "--backend-caps", "rsrc3,warp"], capture_output=True, text=True, check=False)
    assert r.returncode == 1 and "unknown backend capability" in r.stderr
    # check judges the image for the backend named: this one needs scratch, and RSRC3 from the image
    r = subprocess.run([*tool, "check", str(TMP / "s.kbn")], capture_output=True, text=True, check=False)
    assert r.returncode == 1 and "provisions none" in r.stderr, r.stderr
    assemble(g, kernel_source(g, extra=".amdhsa_inst_pref_size 3"))
    subprocess.run([*tool, "pack", "--target", "gfx1201", "--elf", str(TMP / "k.o"), "--symbol", "k", "--golden",
                    "--wg-size", "64", "-o", str(TMP / "r3.kbn")], check=True, capture_output=True)  # fmt: skip
    r = subprocess.run([*tool, "check", str(TMP / "r3.kbn"), "--backend-caps", "none"], capture_output=True, text=True,
                       check=False)  # fmt: skip
    assert r.returncode == 1 and "programs 0x10 for every kernel" in r.stderr, r.stderr
    checks += 19
    print(f"kbundle.py test PASS ({checks} checks, {len(kbundle.TARGETS)} targets against llvm-mc and llc, "
          f"{len(seen_scalar)} scalar mnemonics classified)")  # fmt: skip


if __name__ == "__main__":
    main()
