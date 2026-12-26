#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""kbundle.py - build, statically check and seal Plasm kernel bundles (all eight GPU targets).

A kernel bundle is one immutable, self-describing code object (layout: hotswap/kbundle.inc):

    +0x000  64-byte HSA kernel descriptor (the target's native launch descriptor)
    +0x040  192-byte bundle header, sealed by a CRC-32C over the whole bundle
    +0x100  machine code

    kbundle.py pack    --target gfx1201 --elf k.o --symbol k_name [options] -o k.kbn [--receipt k.rcpt]
    kbundle.py pack    --target gfx1201 --blob k.bin [options] -o k.kbn    (legacy descriptor|pad|code blob)
    kbundle.py check   k.kbn [--target gfx1201] [--queue pm4] [--receipt k.rcpt]
    kbundle.py receipt k.kbn -o k.rcpt
    kbundle.py dump    k.kbn
    kbundle.py ruleset

`pack` and `check` run the static gate (rule set KB_RULESET):

  * every code word is listed by llvm-objdump as an instruction of the target, word for word from
    the first to the last (toolchain/verify/amdgpu.py: no raw data, no invalid operand, no note of
    the disassembler, no elided zero run, no line left unread); a candidate may not rely on any
    non-canonical encoding
  * the last instruction is s_endpgm
  * scalar instructions come from a closed list (SCALAR_ALLOWED): nothing that leaves the image or
    branches where the gate cannot follow, addresses registers indirectly or changes the register
    allocation, or changes privileged, cache or scheduling state. A scalar mnemonic the list does
    not know is refused. Vector instructions: all but the ones that address registers through M0.
    LDS and memory instructions are closed by shape: loads, stores and atomics, and nothing else
    (no cache control, prefetch, monitor, global wave sync or global data share)
  * a trap-handler register (ttmp, where gfx11 and gfx12 pass the workgroup ids) is only ever a
    source operand of a scalar instruction: never the first operand, never in a vector, LDS or
    memory instruction, so no form with a second destination can write one
  * every branch lands on an instruction boundary inside the image
  * no vector, scalar or accumulation register above what the header declares; the header
    declares no more than the descriptor (RSRC1, and RSRC3's accumulation offset on CDNA)
    allocates, and that no more than the target has. On the Wave64 targets the six registers
    above a kernel's own SGPRs hold VCC, the XNACK mask and flat scratch, as the assembler
    allocates them
  * LDS instructions only with an LDS allocation, constant LDS offsets inside the static one;
    scratch instructions only with a private segment
  * descriptor and header agree, and both fit the target (wave size, RSRC1/2/3, limits); the
    descriptor preloads nothing but the kernarg pointer, its reserved bytes are zero, and
    RSRC1/RSRC2 set no priority, privilege, debug, trap or exception bit
  * the image fits the backend it is sealed for: its queue kind is one the target is qualified
    for, and it needs no capability (per-image RSRC3, per-launch LDS, scratch) the backend lacks

Trust: a bundle cannot vouch for itself. Its CRC detects damage, and its rule-set field is only
what the producer claims; anyone can write both. What tells a loader that the gate accepted an
image is a RECEIPT: a separate 48-byte record (magic, version, rule-set identity, SHA-256 of the
sealed image) that this tool writes after the gate passed, and that the trusted host keeps and
hands to hs_golden / hs_stage beside the image. The loader recomputes the digest itself.

The rule-set identity is derived from the rules themselves: a hash over KB_RULESET and the
contents of this file and of amdgpu.py (`kbundle.py ruleset` prints it). A receipt issued by
another version of either file therefore names another rule set, and a host that pins the identity
(KB_RULESET_HASH in hotswap/kbundle.inc; test_hotswap_core.py compares the two) refuses it.

This is a floor, not a proof: it does not show termination, memory safety or wait
correctness, and register use is read from the operands llvm-objdump prints. It needs python3
and llvm-objdump; nothing here runs on a GPU.
"""

import argparse
import hashlib
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import amdgpu

KB_MAGIC = 0x424B4C50
KB_ABI_VERSION = 1
KB_HDR_OFF = 64
KB_HDR_BYTES = 192
KB_CODE_OFF = 256
KB_GUARD_BYTES = 4096
KB_SLOT_ANY = 0xFFFFFFFF
KB_NAME_BYTES = 64

KB_F_GOLDEN = 1
KB_F_CANDIDATE = 2
KB_F_NONCANONICAL = 8
KB_F_KNOWN = 0xB

KB_Q_PM4, KB_Q_AQL = 1, 2
QUEUE_NAMES = {KB_Q_PM4: "pm4", KB_Q_AQL: "aql"}
KB_R3_ZERO, KB_R3_INST_PREF, KB_R3_ACCUM = 0, 1, 2
KB_FLUSH_NONE, KB_FLUSH_HDP = 0, 1

KD_KCP_KERNARG_PTR = 0x0008
KD_KCP_WAVE32 = 0x0400
KD_RSRC1_SGPRS_SHIFT, KD_RSRC1_SGPRS_MASK = 6, 0xF
KD_RSRC2_SCRATCH_EN = 0x1
KD_RSRC2_USER_SGPR_SHIFT, KD_RSRC2_USER_SGPR_MASK = 1, 0x1F
# Where RSRC1 encodes an SGPR count (the gfx9 class), the registers above a kernel's own hold VCC,
# the XNACK mask and flat scratch: the assembler allocates next_free_sgpr + 6, rounded up to a block.
KB_SGPR_RESERVED = 6
KB_USER_SGPRS_KERNARG = 2  # the one preload of the contract: the kernarg segment pointer in s[0:1]
# kernel_descriptor_t (llvm/Support/AMDHSAKernelDescriptor.h): the bytes no field of the contract uses
KD_RESERVED = ((0x0C, 0x10), (0x18, 0x2C), (0x3C, 0x40))
KD_KERNARG_PRELOAD_OFF = 0x3A
# COMPUTE_PGM_RSRC1 / RSRC2 bits no hot-swappable kernel may set (same header):
#   RSRC1  PRIORITY [11:10], PRIV [20], DEBUG_MODE [22], BULKY [24], CDBG_USER [25], [28:27] (reserved; on
#          gfx12.5 bit 27 is FLAT_SCRATCH_IS_NV, and no backend provisions scratch), and [31:29] on gfx9
#   RSRC2  bit 6 (ENABLE_TRAP_HANDLER before gfx12, ENABLE_DYNAMIC_VGPR on gfx12.0, the sixth bit of
#          USER_SGPR_COUNT on gfx12.5), the exception enables [14:13] and [30:24], and bit 31
KD_RSRC1_DENY = 0x1B500C00
KD_RSRC1_DENY_GFX9 = KD_RSRC1_DENY | 0xE0000000
KD_RSRC2_DENY = 0xFF006040

# Backend capabilities an image can depend on (HSB_CAP_* in hotswap/hotswap.inc).
CAP_RSRC3, CAP_HDP, CAP_CODE_RO, CAP_LDS_DYN, CAP_SCRATCH = 0x01, 0x02, 0x04, 0x08, 0x10
CAP_NAMES = {"rsrc3": CAP_RSRC3, "hdp": CAP_HDP, "code-ro": CAP_CODE_RO, "lds-dyn": CAP_LDS_DYN, "scratch": CAP_SCRATCH}
# What pack/check assume of the backend unless told otherwise: RSRC3 from each image and the
# LDS size of each launch, as the gfx1201 backends program them. No backend provisions scratch.
DEFAULT_CAPS = CAP_RSRC3 | CAP_LDS_DYN

# The static rule set of this file. Change the string whenever a rule changes.
KB_RULESET = "plasm-kbundle-static-gate/3"

# Header after the descriptor: see hotswap/kbundle.inc for the meaning of every field.
HDR_STRUCT = struct.Struct("<IHHHBBIQIIIIIIIHBBHHHHIIIIIIIIQQQ64sII")
HDR_FIELDS = [
    "magic",
    "abi",
    "hdr_bytes",
    "target",
    "wave",
    "queue",
    "flags",
    "generation",
    "slot",
    "contract",
    "bundle_bytes",
    "code_bytes",
    "rsrc1",
    "rsrc2",
    "rsrc3",
    "kcp",
    "rsrc3_kind",
    "barrier",
    "vgprs",
    "sgprs",
    "agprs",
    "user_sgprs",
    "lds_bytes",
    "lds_dyn_max",
    "scratch_bytes",
    "kernarg_bytes",
    "wg_size",
    "grid_mul",
    "grid_shr",
    "guard",
    "isa_hash",
    "ruleset",
    "source_hash",
    "name",
    "rsvd",
    "crc",
]
assert HDR_STRUCT.size == KB_HDR_BYTES, HDR_STRUCT.size
KB_CRC_OFF = KB_HDR_OFF + KB_HDR_BYTES - 4

# Static-gate receipt (KR_* in hotswap/kbundle.inc): host-owned, never part of a bundle.
KR_MAGIC = 0x43524C50
KR_VERSION = 1
RECEIPT_STRUCT = struct.Struct("<IIQ32s")
KR_BYTES = RECEIPT_STRUCT.size


@dataclass(frozen=True)
class Target:
    """Per-target facts; mirrors KB_TARGET_ROW in hotswap/kbundle.inc.

    `queues` is a mask of the KB_Q_* kinds a backend of the target may use. Which one a
    bundle is sealed for is a fact of the backend, named when the bundle is packed.
    """

    ident: int
    name: str
    wave: int
    queues: int
    gfx_version: int
    vgpr_max: int
    sgpr_max: int
    vgpr_granule: int
    sgpr_granule: int
    rsrc3_kind: int
    flush: int
    rsrc3_mask: int
    rsrc3_legacy: int
    kcp: int
    lds_max: int
    endpgm: int
    lds_unit_log2: int  # log2(bytes per RSRC2.LDS_SIZE unit): LLVM's LDSAlignShift for the target
    mc_attrs: tuple = ()
    rsrc1_counts: int = 0x3FF
    lds_field_shift: int = 15
    lds_field_mask: int = 0x1FF
    wg_max: int = 1024
    rsrc2_deny: int = KD_RSRC2_DENY

    @property
    def rsrc1_deny(self) -> int:
        return KD_RSRC1_DENY_GFX9 if self.gfx_version < 100000 else KD_RSRC1_DENY

    def queue_kinds(self) -> tuple[int, ...]:
        return tuple(q for q in (KB_Q_PM4, KB_Q_AQL) if self.queues & q)

    def row(self) -> bytes:
        """The 64-byte row hotswap/kbundle.inc emits for this target."""
        return struct.pack(
            "<HBBIHHBBBBIIIHBBIIII8sII",
            self.ident,
            self.wave,
            self.queues,
            self.gfx_version,
            self.vgpr_max,
            self.sgpr_max,
            self.vgpr_granule,
            self.sgpr_granule,
            self.rsrc3_kind,
            self.flush,
            self.rsrc1_counts,
            self.rsrc3_mask,
            self.rsrc3_legacy,
            self.kcp,
            self.lds_unit_log2,
            self.lds_field_shift,
            self.lds_field_mask,
            self.lds_max,
            self.wg_max,
            self.endpgm,
            self.name.encode(),
            self.rsrc1_deny,
            self.rsrc2_deny,
        )


W32 = ("-mattr=+wavefrontsize32",)
PM4, AQL = KB_Q_PM4, KB_Q_AQL
TARGETS = {
    t.name: t
    for t in (
        Target(1, "gfx1201", 32, PM4, 120001, 256, 106, 8, 0, KB_R3_INST_PREF, KB_FLUSH_HDP, 0xFF0, 0x10, 0x0408, 65536, 0xBFB00000, 9),
        Target(2, "gfx1250", 32, PM4 | AQL, 120500, 256, 106, 16, 0, KB_R3_INST_PREF, KB_FLUSH_HDP, 0xFF0, 0x10, 0x0408, 327680, 0xBFB00000, 10),
        Target(3, "gfx1151", 32, PM4, 110501, 256, 106, 8, 0, KB_R3_INST_PREF, KB_FLUSH_NONE, 0x3F0, 0x10, 0x0408, 65536, 0xBFB00000, 9, W32),
        Target(4, "gfx1100", 32, PM4, 110000, 256, 106, 8, 0, KB_R3_INST_PREF, KB_FLUSH_HDP, 0x3F0, 0x10, 0x0408, 65536, 0xBFB00000, 9, W32),
        Target(5, "gfx1030", 32, PM4, 100300, 256, 106, 8, 0, KB_R3_ZERO, KB_FLUSH_HDP, 0x000, 0x00, 0x0408, 65536, 0xBF810000, 9, W32),
        Target(6, "gfx950", 64, AQL, 90500, 512, 102, 8, 8, KB_R3_ACCUM, KB_FLUSH_HDP, 0x03F, 0x00, 0x0008, 163840, 0xBF810000, 11),
        Target(7, "gfx942", 64, AQL, 90402, 512, 102, 8, 8, KB_R3_ACCUM, KB_FLUSH_HDP, 0x03F, 0x00, 0x0008, 65536, 0xBF810000, 9),
        Target(8, "gfx90a", 64, AQL, 90010, 512, 102, 8, 8, KB_R3_ACCUM, KB_FLUSH_HDP, 0x03F, 0x00, 0x0008, 65536, 0xBF810000, 9),
    )
}  # fmt: skip
TARGET_BY_ID = {t.ident: t for t in TARGETS.values()}


# --- instruction rules ---------------------------------------------------------------------------------------
# Scalar instructions. The scalar encoding classes (SOP1, SOP2, SOPC, SOPK, SOPP, SMEM) hold every
# instruction that moves the program counter, changes wave or privileged state, or addresses registers
# through another register, so they are a closed list: SCALAR_ALLOWED and the three refused groups
# below are exactly the scalar mnemonics LLVM knows for the eight targets (tests/test_kbundle.py decodes
# the opcode space and compares), and a scalar mnemonic that is in none of them is refused.
def _scalar(text: str) -> frozenset:
    return frozenset("s_" + name for name in text.split())


SCALAR_ALLOWED = _scalar(
    """
    abs_i32 absdiff_i32 add_co_ci_u32 add_co_i32 add_co_u32 add_f16 add_f32 add_i32 add_nc_u64 add_u32 addc_u32
    addk_co_i32 addk_i32 and_b32 and_b64 and_not0_saveexec_b32 and_not0_saveexec_b64 and_not0_wrexec_b32
    and_not0_wrexec_b64 and_not1_b32 and_not1_b64 and_not1_saveexec_b32 and_not1_saveexec_b64 and_not1_wrexec_b32
    and_not1_wrexec_b64 and_saveexec_b32 and_saveexec_b64 andn1_saveexec_b32 andn1_saveexec_b64 andn1_wrexec_b32
    andn1_wrexec_b64 andn2_b32 andn2_b64 andn2_saveexec_b32 andn2_saveexec_b64 andn2_wrexec_b32 andn2_wrexec_b64
    ashr_i32 ashr_i64 atc_probe atc_probe_buffer atomic_add atomic_add_x2 atomic_and atomic_and_x2 atomic_cmpswap
    atomic_cmpswap_x2 atomic_dec atomic_dec_x2 atomic_inc atomic_inc_x2 atomic_or atomic_or_x2 atomic_smax
    atomic_smax_x2 atomic_smin atomic_smin_x2 atomic_sub atomic_sub_x2 atomic_swap atomic_swap_x2 atomic_umax
    atomic_umax_x2 atomic_umin atomic_umin_x2 atomic_xor atomic_xor_x2 barrier barrier_init barrier_join
    barrier_leave barrier_signal barrier_signal_isfirst barrier_wait bcnt0_i32_b32 bcnt0_i32_b64 bcnt1_i32_b32
    bcnt1_i32_b64 bfe_i32 bfe_i64 bfe_u32 bfe_u64 bfm_b32 bfm_b64 bitcmp0_b32 bitcmp0_b64 bitcmp1_b32 bitcmp1_b64
    bitreplicate_b64_b32 bitset0_b32 bitset0_b64 bitset1_b32 bitset1_b64 branch brev_b32 brev_b64 buffer_atomic_add
    buffer_atomic_add_x2 buffer_atomic_and buffer_atomic_and_x2 buffer_atomic_cmpswap buffer_atomic_cmpswap_x2
    buffer_atomic_dec buffer_atomic_dec_x2 buffer_atomic_inc buffer_atomic_inc_x2 buffer_atomic_or
    buffer_atomic_or_x2 buffer_atomic_smax buffer_atomic_smax_x2 buffer_atomic_smin buffer_atomic_smin_x2
    buffer_atomic_sub buffer_atomic_sub_x2 buffer_atomic_swap buffer_atomic_swap_x2 buffer_atomic_umax
    buffer_atomic_umax_x2 buffer_atomic_umin buffer_atomic_umin_x2 buffer_atomic_xor buffer_atomic_xor_x2
    buffer_load_b128 buffer_load_b256 buffer_load_b32 buffer_load_b512 buffer_load_b64 buffer_load_dword
    buffer_load_dwordx16 buffer_load_dwordx2 buffer_load_dwordx4 buffer_load_dwordx8 buffer_store_dword
    buffer_store_dwordx2 buffer_store_dwordx4 cbranch_cdbgsys cbranch_cdbgsys_and_user cbranch_cdbgsys_or_user
    cbranch_cdbguser cbranch_execnz cbranch_execz cbranch_scc0 cbranch_scc1 cbranch_vccnz cbranch_vccz ceil_f16
    ceil_f32 clause cls_i32 cls_i32_i64 clz_i32_u32 clz_i32_u64 cmov_b32 cmov_b64 cmovk_i32 cmp_eq_f16 cmp_eq_f32
    cmp_eq_i32 cmp_eq_u32 cmp_eq_u64 cmp_ge_f16 cmp_ge_f32 cmp_ge_i32 cmp_ge_u32 cmp_gt_f16 cmp_gt_f32 cmp_gt_i32
    cmp_gt_u32 cmp_le_f16 cmp_le_f32 cmp_le_i32 cmp_le_u32 cmp_lg_f16 cmp_lg_f32 cmp_lg_i32 cmp_lg_u32 cmp_lg_u64
    cmp_lt_f16 cmp_lt_f32 cmp_lt_i32 cmp_lt_u32 cmp_neq_f16 cmp_neq_f32 cmp_nge_f16 cmp_nge_f32 cmp_ngt_f16
    cmp_ngt_f32 cmp_nle_f16 cmp_nle_f32 cmp_nlg_f16 cmp_nlg_f32 cmp_nlt_f16 cmp_nlt_f32 cmp_o_f16 cmp_o_f32
    cmp_u_f16 cmp_u_f32 cmpk_eq_i32 cmpk_eq_u32 cmpk_ge_i32 cmpk_ge_u32 cmpk_gt_i32 cmpk_gt_u32 cmpk_le_i32
    cmpk_le_u32 cmpk_lg_i32 cmpk_lg_u32 cmpk_lt_i32 cmpk_lt_u32 cselect_b32 cselect_b64 ctz_i32_b32 ctz_i32_b64
    cvt_f16_f32 cvt_f32_f16 cvt_f32_i32 cvt_f32_u32 cvt_hi_f32_f16 cvt_i32_f32 cvt_pk_rtz_f16_f32 cvt_u32_f32
    delay_alu denorm_mode endpgm ff0_i32_b32 ff0_i32_b64 ff1_i32_b32 ff1_i32_b64 flbit_i32 flbit_i32_b32
    flbit_i32_b64 flbit_i32_i64 floor_f16 floor_f32 fmaak_f32 fmac_f16 fmac_f32 fmamk_f32 get_barrier_state
    get_pc_i64 get_shader_cycles_u64 getpc_b64 getreg_b32 inst_prefetch load_b128 load_b256 load_b32 load_b512
    load_b64 load_dword load_dwordx16 load_dwordx2 load_dwordx4 load_dwordx8 lshl1_add_u32 lshl2_add_u32
    lshl3_add_u32 lshl4_add_u32 lshl_b32 lshl_b64 lshr_b32 lshr_b64 max_f16 max_f32 max_i32 max_num_f16 max_num_f32
    max_u32 maximum_f16 maximum_f32 memrealtime memtime min_f16 min_f32 min_i32 min_num_f16 min_num_f32 min_u32
    minimum_f16 minimum_f32 mov_b32 mov_b64 movk_i32 mul_f16 mul_f32 mul_hi_i32 mul_hi_u32 mul_i32 mul_u64 mulk_i32
    nand_b32 nand_b64 nand_saveexec_b32 nand_saveexec_b64 nop nor_b32 nor_b64 nor_saveexec_b32 nor_saveexec_b64
    not_b32 not_b64 or_b32 or_b64 or_not0_saveexec_b32 or_not0_saveexec_b64 or_not1_b32 or_not1_b64
    or_not1_saveexec_b32 or_not1_saveexec_b64 or_saveexec_b32 or_saveexec_b64 orn1_saveexec_b32 orn1_saveexec_b64
    orn2_b32 orn2_b64 orn2_saveexec_b32 orn2_saveexec_b64 pack_hh_b32_b16 pack_hl_b32_b16 pack_lh_b32_b16
    pack_ll_b32_b16 quadmask_b32 quadmask_b64 rndne_f16 rndne_f32 round_mode scratch_load_dword scratch_load_dwordx2
    scratch_load_dwordx4 scratch_store_dword scratch_store_dwordx2 scratch_store_dwordx4 set_inst_prefetch_distance
    sext_i32_i16 sext_i32_i8 sleep sleep_var store_dword store_dwordx2 store_dwordx4 sub_co_ci_u32 sub_co_i32
    sub_co_u32 sub_f16 sub_f32 sub_i32 sub_nc_u64 sub_u32 subb_u32 trunc_f16 trunc_f32 version wait_alu
    wait_asynccnt wait_bvhcnt wait_dscnt wait_event wait_expcnt wait_idle wait_kmcnt wait_loadcnt wait_loadcnt_dscnt
    wait_samplecnt wait_storecnt wait_storecnt_dscnt wait_tensorcnt wait_xcnt waitcnt waitcnt_depctr waitcnt_expcnt
    waitcnt_lgkmcnt waitcnt_vmcnt waitcnt_vscnt wakeup wqm_b32 wqm_b64 xnor_b32 xnor_b64 xnor_saveexec_b32
    xnor_saveexec_b64 xor_b32 xor_b64 xor_saveexec_b32 xor_saveexec_b64
    """
)
SCALAR_REFUSED = (
    (
        "leaves the image, or is a branch the gate cannot follow",
        _scalar(
            """
            setpc_b64 set_pc_i64 swappc_b64 swap_pc_i64 add_pc_i64 call_b64 call_i64 rfe_b64 rfe_i64 rfe_restore_b64
            cbranch_g_fork cbranch_i_fork cbranch_join subvector_loop_begin subvector_loop_end endpgm_saved
            endpgm_ordered_ps_done
            """
        ),
    ),
    (
        "addresses registers through another register, or changes the register allocation",
        _scalar(
            """
            movrels_b32 movrels_b64 movreld_b32 movreld_b64 movrelsd_2_b32 set_gpr_idx_on set_gpr_idx_off
            set_gpr_idx_idx set_gpr_idx_mode set_vgpr_msb alloc_vgpr
            """
        ),
    ),
    (
        "changes privileged, cache or scheduling state",
        _scalar(
            """
            sethalt setkill trap setreg_b32 setreg_imm32_b32 setvskip setprio setprio_inc_wg sendmsg sendmsghalt
            sendmsg_rtn_b32 sendmsg_rtn_b64 ttracedata ttracedata_imm incperflevel decperflevel monitor_sleep
            code_end icache_inv dcache_inv dcache_inv_vol dcache_wb dcache_wb_vol dcache_discard dcache_discard_x2
            gl1_inv
            """
        ),
    ),
)
# Everything else. Vector instructions: all but the ones that address a register through M0
# (v_movreld, v_movrels, v_movrelsd, v_swaprel) and the illegal-opcode trap. The LDS and memory
# families are closed by shape: control of the caches and state shared between kernels hide there under
# many names (global_inv, global_wb, buffer_wbinvl1, buffer_gl0_inv, ds_gws_*, ds_ordered_count, ...),
# so an instruction of those families is a load, a store or an atomic, or it is refused.
VECTOR_REFUSED_RE = re.compile(r"^v_[a-z]*rel|^v_illegal")
MEMORY_PREFIXES = ("global_", "flat_", "scratch_", "buffer_", "tbuffer_")
MEMORY_ALLOWED_RE = re.compile(r"^(?:global|flat|scratch|buffer|tbuffer)_(?:load|store|atomic)_(?!monitor)")
DS_ALLOWED_RE = re.compile(
    r"^ds_(?:nop$|(?:add|sub|rsub|inc|dec|min|max|and|or|xor|mskor|cmpst|cmpstore|wrxchg|wrxchg2|wrxchg2st64|"
    r"storexchg|wrap|cond_sub|sub_clamp|pk_add|read|read2|read2st64|write|write2|write2st64|load|store|"
    r"condxchg32|swizzle|bpermute|permute)_(?!gs_reg))"
)
TENSOR_ALLOWED = ("tensor_load_to_lds", "tensor_store_from_lds")
BRANCH_RE = re.compile(r"^(s_branch|s_cbranch_\w+)\s+(-?\d+|0x[0-9a-fA-F]+)\s*$")
VREG_RE = re.compile(r"(?<![\w.])v(\d+)(?!\w)|(?<![\w.])v\[(\d+):(\d+)\]")
SREG_RE = re.compile(r"(?<![\w.])s(\d+)(?!\w)|(?<![\w.])s\[(\d+):(\d+)\]")
# accumulation registers (CDNA): llvm-objdump prints them as a0 .. a255
AREG_RE = re.compile(r"(?<![\w.])a(\d+)(?!\w)|(?<![\w.])a\[(\d+):(\d+)\]")
# trap-handler state: ttmp0..15 (read-only for a kernel), and the trap base / trap mask registers
TRAP_REG_RE = re.compile(r"(?<![\w.])(?:ttmp|tba|tma)")
GDS_RE = re.compile(r"(?<![\w.])gds(?!\w)")  # global data share: memory shared with every other process
# LDS: the ds_ instructions that touch no memory, the `lds` flag of a buffer load, constant offsets
DS_WITHOUT_LDS = ("ds_nop", "ds_bpermute_b32", "ds_bpermute_fi_b32", "ds_permute_b32", "ds_swizzle_b32")
LDS_FLAG_RE = re.compile(r"(?<![\w.])lds(?!\w)")
DS_OFFSET_RE = re.compile(r"offset\d?:(\d+|0x[0-9a-fA-F]+)")
# element width of an LDS instruction, from its mnemonic (ds_add_u64, ds_load_2addr_stride64_b32, ds_read_b96)
DS_ELEM_RE = re.compile(r"_[buif](8|16|32|64|96|128)(?=_|$)")
DS_TWO_ADDR_RE = re.compile(r"2addr|(?:read|write|wrxchg)2")

_CRC_TABLE = []
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (_c >> 1) ^ 0x82F63B78 if _c & 1 else _c >> 1
    _CRC_TABLE.append(_c)


def crc32c(data: bytes, crc: int = 0) -> int:
    """CRC-32C (Castagnoli), the checksum the x86 `crc32` instruction computes."""
    crc ^= 0xFFFFFFFF
    for b in data:
        crc = _CRC_TABLE[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def hash64(data: bytes) -> int:
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "little")


def ruleset_identity() -> int:
    """The identity a receipt carries: KB_RULESET and the two files that hold the rules, by content."""
    here = Path(__file__).resolve().parent
    # the same identity whatever line ends the checkout has
    texts = [(here / name).read_bytes().replace(b"\r\n", b"\n") for name in RULE_FILES]
    parts = [KB_RULESET.encode()] + [hashlib.sha256(text).digest() for text in texts]
    return hash64(b"\0".join(parts))


RULE_FILES = ("kbundle.py", "amdgpu.py")
KB_RULESET_HASH = ruleset_identity()


class BundleError(Exception):
    """A bundle (or the input for one) breaks a rule; the message names it."""


def image_crc(bundle: bytes) -> int:
    return crc32c(bundle[:KB_CRC_OFF] + b"\0\0\0\0" + bundle[KB_CRC_OFF + 4 :])


def parse_header(bundle: bytes) -> dict:
    if len(bundle) < KB_CODE_OFF + 4:
        raise BundleError(f"bundle is {len(bundle)} bytes; it needs a descriptor, a header and code")
    hdr = dict(zip(HDR_FIELDS, HDR_STRUCT.unpack_from(bundle, KB_HDR_OFF)))
    hdr["name"] = hdr["name"].split(b"\0", 1)[0].decode("ascii", "replace")
    return hdr


def parse_descriptor(bundle: bytes) -> dict:
    lds, scratch, kernarg = struct.unpack_from("<III", bundle, 0)
    (entry,) = struct.unpack_from("<q", bundle, 0x10)
    rsrc3, rsrc1, rsrc2, kcp, preload = struct.unpack_from("<IIIHH", bundle, 0x2C)
    return {
        "lds": lds,
        "scratch": scratch,
        "kernarg": kernarg,
        "entry": entry,
        "rsrc3": rsrc3,
        "rsrc1": rsrc1,
        "rsrc2": rsrc2,
        "kcp": kcp,
        "kernarg_preload": preload,
        "reserved": int(any(any(bundle[lo:hi]) for lo, hi in KD_RESERVED)),
    }


def parse_caps(text: str) -> int:
    """`rsrc3,lds-dyn` -> capability mask (`none` or an empty string: no capability)."""
    caps = 0
    for name in filter(None, (part.strip() for part in text.split(","))):
        if name == "none":
            continue
        if name not in CAP_NAMES:
            raise BundleError(f"unknown backend capability `{name}` (known: {', '.join(CAP_NAMES)})")
        caps |= CAP_NAMES[name]
    return caps


def resolve_queue(tgt: Target, queue: int | None) -> int:
    """The queue kind a bundle is sealed for: the backend's, which must be one the target is qualified for."""
    kinds = tgt.queue_kinds()
    if queue is None:
        if len(kinds) != 1:
            names = " and ".join(QUEUE_NAMES[q] for q in kinds)
            raise BundleError(f"{tgt.name} has a {names} backend: name the queue kind the bundle is for")
        return kinds[0]
    if queue not in kinds:
        raise BundleError(f"{tgt.name} has no {QUEUE_NAMES.get(queue, queue)} backend")
    return queue


def fold_lds(tgt: Target, queue: int, rsrc2: int, lds_bytes: int) -> int:
    """RSRC2 as the backend's queue kind consumes it.

    A PM4 host programs COMPUTE_PGM_RSRC2 itself: the descriptor value with the static LDS size
    in LDS_SIZE. On an AQL queue the command processor reads the descriptor, unchanged.
    """
    if queue != KB_Q_PM4:
        return rsrc2
    units = (lds_bytes + (1 << tgt.lds_unit_log2) - 1) >> tgt.lds_unit_log2
    if units > tgt.lds_field_mask:
        raise BundleError(
            f"{lds_bytes} bytes of LDS are {units} units of {1 << tgt.lds_unit_log2} bytes: more than "
            f"RSRC2.LDS_SIZE holds on {tgt.name} ({tgt.lds_field_mask})"
        )
    mask = tgt.lds_field_mask << tgt.lds_field_shift
    return (rsrc2 & ~mask) | (units << tgt.lds_field_shift)


def allocated_vgprs(tgt: Target, rsrc1: int) -> int:
    return ((rsrc1 & 0x3F) + 1) * tgt.vgpr_granule


def sgpr_field(rsrc1: int) -> int:
    return (rsrc1 >> KD_RSRC1_SGPRS_SHIFT) & KD_RSRC1_SGPRS_MASK


def allocated_sgprs(tgt: Target, rsrc1: int) -> int:
    """SGPRs RSRC1 allocates: whole blocks where the target encodes them, else all addressable ones."""
    if tgt.sgpr_granule == 0:
        return tgt.sgpr_max
    return (sgpr_field(rsrc1) + 1) * tgt.sgpr_granule


def user_sgprs(rsrc2: int) -> int:
    return (rsrc2 >> KD_RSRC2_USER_SGPR_SHIFT) & KD_RSRC2_USER_SGPR_MASK


def accum_offset(rsrc3: int) -> int:
    """First accumulation register in the unified register file (CDNA): RSRC3.ACCUM_OFFSET."""
    return ((rsrc3 & 0x3F) + 1) * 4


def _reg_max(regex: re.Pattern, text: str) -> int:
    top = -1
    for m in regex.finditer(text):
        top = max(top, int(m.group(1)) if m.group(1) is not None else int(m.group(3)))
    return top


def instruction_rule(op: str) -> str | None:
    """Why a hot-swappable kernel may not contain the instruction `op`; None when it may."""
    if op.startswith("s_"):
        if op in SCALAR_ALLOWED:
            return None
        for why, group in SCALAR_REFUSED:
            if op in group:
                return why
        return "is not a scalar instruction this rule set knows"
    if op.startswith("v_"):
        if VECTOR_REFUSED_RE.search(op):
            return "addresses registers through another register, or is the illegal-opcode trap"
        return None
    if op.startswith("ds_"):
        if DS_ALLOWED_RE.match(op):
            return None
        return "is not an LDS load, store or atomic (global wave sync and the like reach state shared between kernels)"
    if op.startswith(MEMORY_PREFIXES):
        if MEMORY_ALLOWED_RE.match(op):
            return None
        return "is not a memory load, store or atomic (cache control, prefetch and monitor forms are refused)"
    if op in TENSOR_ALLOWED:
        return None
    return "belongs to no instruction family a compute kernel uses"


def uses_lds(op: str, operands: str) -> bool:
    if op.startswith("ds_"):
        return op not in DS_WITHOUT_LDS
    return "lds" in op.split("_") or bool(LDS_FLAG_RE.search(operands))


def uses_scratch(op: str, operands: str) -> bool:
    return "scratch" in op.split("_") or "flat_scratch" in operands


def ds_reach(op: str, operands: str) -> int:
    """Bytes of LDS the constant offsets of a ds_ instruction reach, base address 0 (0: no constant offset).

    The two-address forms scale their offsets by the element size, the stride-64 forms by 64 more.
    """
    widths = DS_ELEM_RE.findall(op)
    elem = int(widths[-1]) // 8 if widths else 4
    scale = (elem if DS_TWO_ADDR_RE.search(op) else 1) * (64 if "stride64" in op or "st64" in op else 1)
    return max((int(v, 0) * scale + elem for v in DS_OFFSET_RE.findall(operands)), default=0)


def static_gate(code: bytes, tgt: Target, hdr: dict, objdump: str, candidate: bool) -> list[tuple[int, str, str]]:
    """Check the machine code of a bundle; raise BundleError on the first broken rule.

    Returns the accepted non-canonical encodings (always empty for a candidate).
    """
    if not code or len(code) % 4:
        raise BundleError(f"code is {len(code)} bytes; it must be a positive multiple of 4")
    _first, clean, bad, waived = amdgpu.decode_checked(code, objdump, tgt.name, strict=candidate, complete=True)
    if bad:
        words = ", ".join((f"+0x{off:x} " if off >= 0 else "") + text for off, text in bad[:6])
        raise BundleError(f"code has {len(bad)} word(s) that are not {tgt.name} instructions: {words}")
    insns = amdgpu.parse_listing(clean)
    if not insns:
        raise BundleError("code decodes to no instruction")
    if insns[-1][1].split()[0] != "s_endpgm":
        raise BundleError(f"code must end with s_endpgm, it ends with `{insns[-1][1]}`")
    starts = {off for off, _text in insns}
    for off, text in insns:
        op = text.split()[0]
        operands = text[len(op) :]
        why = instruction_rule(op)
        if why:
            raise BundleError(f"+0x{off:x}: `{op}` is not allowed in a hot-swappable kernel: it {why}")
        if TRAP_REG_RE.search(operands) and (not op.startswith("s_") or TRAP_REG_RE.search(operands.split(",")[0])):
            raise BundleError(
                f"+0x{off:x}: `{text}`: a trap-handler register may only be a source operand of a scalar instruction"
            )
        if GDS_RE.search(operands):
            raise BundleError(f"+0x{off:x}: `{text}` uses the global data share")
        if op == "s_branch" or op.startswith("s_cbranch_"):
            if not BRANCH_RE.match(text):
                raise BundleError(f"+0x{off:x}: `{text}` is a branch whose target the gate cannot read")
            (word,) = struct.unpack_from("<I", code, off)
            simm = word & 0xFFFF
            target = off + 4 + 4 * (simm - 0x10000 if simm & 0x8000 else simm)
            if target not in starts:
                raise BundleError(f"+0x{off:x}: `{text}` branches to +0x{target:x}, which is not an instruction here")
        vmax, smax, amax = _reg_max(VREG_RE, operands), _reg_max(SREG_RE, operands), _reg_max(AREG_RE, operands)
        if vmax >= hdr["vgprs"]:
            raise BundleError(f"+0x{off:x}: `{text}` uses v{vmax}, the bundle declares {hdr['vgprs']} VGPRs")
        if smax >= hdr["sgprs"]:
            raise BundleError(f"+0x{off:x}: `{text}` uses s{smax}, the bundle declares {hdr['sgprs']} SGPRs")
        if amax >= hdr["agprs"]:
            raise BundleError(f"+0x{off:x}: `{text}` uses a{amax}, the bundle declares {hdr['agprs']} AGPRs")
        if uses_lds(op, operands):
            if max(hdr["lds_bytes"], hdr["lds_dyn_max"]) == 0:
                raise BundleError(f"+0x{off:x}: `{op}` needs LDS, the bundle allocates none")
            # a launch is only guaranteed the static size: a constant offset must lie inside it
            if op.startswith("ds_") and ds_reach(op, operands) > hdr["lds_bytes"]:
                raise BundleError(
                    f"+0x{off:x}: `{text}` reaches past the {hdr['lds_bytes']}-byte static LDS allocation"
                )
        if uses_scratch(op, operands) and hdr["scratch_bytes"] == 0:
            raise BundleError(f"+0x{off:x}: `{text}` needs scratch memory, the bundle has no private segment")
    return waived


def check_bundle(
    bundle: bytes,
    objdump: str,
    target: str | None = None,
    decode: bool = True,
    *,
    queue: int | None = None,
    caps: int = DEFAULT_CAPS,
) -> dict:
    """Validate a sealed bundle completely; return its header. Raises BundleError.

    target, queue   what the caller expects (the backend the image is meant for); None = any
                    target, and any queue kind the bundle's target is qualified for
    caps            capabilities of that backend (CAP_*): an image that needs more is refused
    """
    hdr = parse_header(bundle)
    desc = parse_descriptor(bundle)
    if hdr["magic"] != KB_MAGIC:
        raise BundleError(f"bad magic 0x{hdr['magic']:08x}")
    if hdr["abi"] != KB_ABI_VERSION or hdr["hdr_bytes"] != KB_HDR_BYTES:
        raise BundleError(f"unsupported bundle ABI {hdr['abi']} / header size {hdr['hdr_bytes']}")
    tgt = TARGET_BY_ID.get(hdr["target"])
    if tgt is None:
        raise BundleError(f"unknown target id {hdr['target']}")
    if target is not None and tgt.name != target:
        raise BundleError(f"bundle is for {tgt.name}, expected {target}")
    if hdr["wave"] != tgt.wave:
        raise BundleError(f"wave size {hdr['wave']} does not match {tgt.name}")
    if hdr["queue"] not in tgt.queue_kinds():
        raise BundleError(f"queue kind {hdr['queue']} is not one {tgt.name} is qualified for")
    if queue is not None and hdr["queue"] != queue:
        raise BundleError(
            f"bundle is sealed for a {QUEUE_NAMES[hdr['queue']]} queue, expected {QUEUE_NAMES.get(queue, queue)}"
        )
    if hdr["flags"] & ~KB_F_KNOWN or hdr["rsvd"]:
        raise BundleError("reserved header bits are set")
    golden, candidate = bool(hdr["flags"] & KB_F_GOLDEN), bool(hdr["flags"] & KB_F_CANDIDATE)
    if golden == candidate:
        raise BundleError("exactly one of GOLDEN and CANDIDATE must be set")
    if golden and hdr["generation"] != 0 or candidate and hdr["generation"] == 0:
        raise BundleError("generation 0 is the golden image and only that")
    if candidate and hdr["flags"] & KB_F_NONCANONICAL:
        raise BundleError("a candidate may not rely on a non-canonical encoding")
    if hdr["bundle_bytes"] != len(bundle) or hdr["code_bytes"] != len(bundle) - KB_CODE_OFF:
        raise BundleError(f"size fields ({hdr['bundle_bytes']}, {hdr['code_bytes']}) do not match {len(bundle)} bytes")
    if hdr["code_bytes"] <= 0 or hdr["code_bytes"] % 4:
        raise BundleError(f"code size {hdr['code_bytes']} must be a positive multiple of 4")
    if hdr["guard"] < KB_GUARD_BYTES or hdr["guard"] % 4096:
        raise BundleError(f"guard {hdr['guard']} must be a multiple of 4096, at least {KB_GUARD_BYTES}")
    if image_crc(bundle) != hdr["crc"]:
        raise BundleError(f"CRC mismatch: header 0x{hdr['crc']:08x}, image 0x{image_crc(bundle):08x}")

    if desc["entry"] != KB_CODE_OFF:
        raise BundleError(f"descriptor entry offset {desc['entry']} must be {KB_CODE_OFF}")
    for field, key in (("lds_bytes", "lds"), ("scratch_bytes", "scratch"), ("kernarg_bytes", "kernarg"),
                       ("rsrc1", "rsrc1"), ("rsrc3", "rsrc3"), ("kcp", "kcp")):  # fmt: skip
        if hdr[field] != desc[key]:
            raise BundleError(f"header {field}=0x{hdr[field]:x} differs from the descriptor (0x{desc[key]:x})")
    if hdr["rsrc2"] != fold_lds(tgt, hdr["queue"], desc["rsrc2"], hdr["lds_bytes"]):
        raise BundleError(
            f"header rsrc2=0x{hdr['rsrc2']:08x} is not what a {QUEUE_NAMES[hdr['queue']]} backend of {tgt.name} "
            f"consumes (descriptor 0x{desc['rsrc2']:08x}, static LDS {hdr['lds_bytes']})"
        )
    if desc["kcp"] != tgt.kcp:
        raise BundleError(f"kernel_code_properties 0x{desc['kcp']:04x} must be 0x{tgt.kcp:04x} on {tgt.name}")
    if desc["reserved"] or desc["kernarg_preload"]:
        raise BundleError(
            f"descriptor: reserved bytes must be zero and kernarg_preload (0x{desc['kernarg_preload']:04x}) must "
            "be 0: the contract preloads the kernarg segment pointer and nothing else"
        )
    if desc["rsrc1"] & tgt.rsrc1_deny or desc["rsrc2"] & tgt.rsrc2_deny:
        raise BundleError(
            f"RSRC1 0x{desc['rsrc1']:08x} / RSRC2 0x{desc['rsrc2']:08x} set a priority, privilege, debug, trap, "
            f"exception or reserved bit (0x{desc['rsrc1'] & tgt.rsrc1_deny:08x} / 0x{desc['rsrc2'] & tgt.rsrc2_deny:08x})"
        )
    if hdr["queue"] == KB_Q_AQL and desc["rsrc2"] & (tgt.lds_field_mask << tgt.lds_field_shift):
        raise BundleError(
            f"RSRC2 0x{desc['rsrc2']:08x}: LDS_SIZE must be 0 in the descriptor of an AQL kernel (the command "
            "processor derives it from the launch)"
        )
    if hdr["rsrc3_kind"] != tgt.rsrc3_kind or desc["rsrc3"] & ~tgt.rsrc3_mask:
        raise BundleError(f"RSRC3 0x{desc['rsrc3']:08x} (kind {hdr['rsrc3_kind']}) is not valid on {tgt.name}")
    if hdr["queue"] == KB_Q_PM4 and not caps & CAP_RSRC3 and desc["rsrc3"] != tgt.rsrc3_legacy:
        raise BundleError(
            f"RSRC3 0x{desc['rsrc3']:08x}: the backend programs 0x{tgt.rsrc3_legacy:x} for every kernel (no `rsrc3`)"
        )

    total, vgprs_allocated = hdr["vgprs"] + hdr["agprs"], allocated_vgprs(tgt, desc["rsrc1"])
    if not 1 <= hdr["vgprs"] or total > vgprs_allocated or vgprs_allocated > tgt.vgpr_max:
        raise BundleError(
            f"{hdr['vgprs']} VGPRs + {hdr['agprs']} AGPRs declared, RSRC1 allocates "
            f"{vgprs_allocated}, {tgt.name} has {tgt.vgpr_max}"
        )
    if tgt.rsrc3_kind == KB_R3_ACCUM:
        # one register file: VGPRs below RSRC3's accumulation offset, the accumulation registers from there
        first = accum_offset(desc["rsrc3"])
        if hdr["vgprs"] > first or first + hdr["agprs"] > allocated_vgprs(tgt, desc["rsrc1"]):
            raise BundleError(
                f"{hdr['vgprs']} VGPRs + {hdr['agprs']} AGPRs declared; the accumulation registers start at "
                f"{first} (RSRC3) and RSRC1 allocates {allocated_vgprs(tgt, desc['rsrc1'])}"
            )
    elif hdr["agprs"]:
        raise BundleError(f"{hdr['agprs']} AGPRs declared, {tgt.name} has no accumulation registers")
    if tgt.sgpr_granule == 0 and sgpr_field(desc["rsrc1"]):
        raise BundleError(f"RSRC1.SGPRS = {sgpr_field(desc['rsrc1'])}: {tgt.name} does not encode an SGPR count")
    sgprs_allocated = allocated_sgprs(tgt, desc["rsrc1"])
    reserved = KB_SGPR_RESERVED if tgt.sgpr_granule else 0  # VCC, XNACK mask, flat scratch: in the allocation
    if tgt.sgpr_granule and sgprs_allocated - tgt.sgpr_granule >= tgt.sgpr_max + reserved:
        raise BundleError(
            f"RSRC1 allocates {sgprs_allocated} SGPRs, {tgt.name} has {tgt.sgpr_max} and {reserved} reserved ones"
        )
    if hdr["sgprs"] > tgt.sgpr_max or hdr["sgprs"] + reserved > sgprs_allocated:
        raise BundleError(
            f"{hdr['sgprs']} SGPRs declared"
            + (f" and {reserved} reserved (VCC, XNACK mask, flat scratch)" if reserved else "")
            + f", RSRC1 allocates {sgprs_allocated}, {tgt.name} has {tgt.sgpr_max}"
        )
    if hdr["user_sgprs"] != user_sgprs(desc["rsrc2"]):
        raise BundleError(
            f"header user_sgprs={hdr['user_sgprs']} differs from RSRC2.USER_SGPR ({user_sgprs(desc['rsrc2'])})"
        )
    if hdr["user_sgprs"] != KB_USER_SGPRS_KERNARG:
        raise BundleError(
            f"{hdr['user_sgprs']} user SGPRs: the contract preloads the kernarg segment pointer in s[0:1] and "
            f"nothing else ({KB_USER_SGPRS_KERNARG})"
        )
    if hdr["user_sgprs"] > hdr["sgprs"]:
        raise BundleError(f"{hdr['sgprs']} SGPRs declared, but {hdr['user_sgprs']} are preloaded")

    if hdr["lds_bytes"] > tgt.lds_max or hdr["lds_dyn_max"] > tgt.lds_max:
        raise BundleError(f"LDS {hdr['lds_bytes']} / {hdr['lds_dyn_max']} exceeds {tgt.lds_max} bytes on {tgt.name}")
    if hdr["lds_dyn_max"] and hdr["lds_dyn_max"] < hdr["lds_bytes"]:
        raise BundleError("lds_dyn_max is smaller than the static LDS size")
    if hdr["lds_dyn_max"] and not caps & CAP_LDS_DYN:
        raise BundleError(
            f"lds_dyn_max={hdr['lds_dyn_max']}: the backend launches with the static LDS size only (no `lds-dyn`)"
        )
    if (hdr["scratch_bytes"] or desc["rsrc2"] & KD_RSRC2_SCRATCH_EN) and not caps & CAP_SCRATCH:
        raise BundleError(
            f"the kernel needs scratch memory (private segment {hdr['scratch_bytes']} bytes per wave, "
            f"RSRC2.SCRATCH_EN {desc['rsrc2'] & 1}); the backend provisions none (no `scratch`)"
        )
    if not 0 < hdr["wg_size"] <= tgt.wg_max or hdr["wg_size"] % tgt.wave:
        raise BundleError(f"workgroup size {hdr['wg_size']} must be a multiple of {tgt.wave}, at most {tgt.wg_max}")
    if hdr["grid_mul"] == 0 or hdr["grid_shr"] > 31 or hdr["barrier"] > 2:
        raise BundleError("launch rule is out of range (grid_mul 0, grid_shr > 31 or barrier class > 2)")
    if hdr["ruleset"] != KB_RULESET_HASH:
        raise BundleError(f"packed under another rule set (0x{hdr['ruleset']:016x}); pack it again")
    if decode:
        waived = static_gate(bundle[KB_CODE_OFF:], tgt, hdr, objdump, candidate)
        if bool(waived) != bool(hdr["flags"] & KB_F_NONCANONICAL):
            raise BundleError("the NONCANONICAL flag does not match the code")
    return hdr


def issue_receipt(
    bundle: bytes, objdump: str, target: str | None = None, *, queue: int | None = None, caps: int = DEFAULT_CAPS
) -> bytes:
    """Run the complete static gate on a sealed image and, only if it passes, return the host's receipt.

    The receipt binds the gate's verdict to these exact bytes (SHA-256). It is host state: keep it
    out of reach of whoever produced the bundle, and pass it to the loader beside the image.
    """
    check_bundle(bundle, objdump, target, queue=queue, caps=caps)
    return RECEIPT_STRUCT.pack(KR_MAGIC, KR_VERSION, KB_RULESET_HASH, hashlib.sha256(bundle).digest())


def receipt_error(receipt: bytes, bundle: bytes) -> str | None:
    """Why `receipt` is not a receipt of this rule set for exactly `bundle`; None when it is."""
    if len(receipt) != KR_BYTES:
        return f"a receipt is {KR_BYTES} bytes, this is {len(receipt)}"
    magic, version, ruleset, digest = RECEIPT_STRUCT.unpack(receipt)
    if magic != KR_MAGIC or version != KR_VERSION:
        return f"not a receipt (magic 0x{magic:08x}, version {version})"
    if ruleset != KB_RULESET_HASH:
        return f"issued under another rule set (0x{ruleset:016x})"
    if digest != hashlib.sha256(bundle).digest():
        return "issued for other bytes (SHA-256 differs)"
    return None


def elf_code_object(elf: bytes, symbol: str) -> tuple[bytes, bytes]:
    """(descriptor, code) of kernel `symbol` in an llvm-mc object or a linked code object."""
    if elf[:4] != b"\x7fELF" or struct.unpack_from("<H", elf, 0x12)[0] != 224:
        raise BundleError("not an AMDGPU ELF file")
    (shoff,) = struct.unpack_from("<Q", elf, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", elf, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", elf, shoff + i * shentsize) for i in range(shnum)]
    found = {}
    for sh in secs:
        if sh[1] not in (2, 11):  # SHT_SYMTAB, SHT_DYNSYM
            continue
        strtab = secs[sh[6]]
        for j in range(sh[5] // 24):
            st_name, _info, _other, st_shndx, st_value, st_size = struct.unpack_from("<IBBHQQ", elf, sh[4] + j * 24)
            if st_shndx == 0 or st_shndx >= len(secs):
                continue
            name = elf[strtab[4] + st_name : elf.index(b"\0", strtab[4] + st_name)].decode()
            sec = secs[st_shndx]
            found[name] = (sec[4] + (st_value - sec[3]), st_size)
    if symbol not in found or symbol + ".kd" not in found:
        raise BundleError(f"`{symbol}` and `{symbol}.kd` are not both defined in the ELF file")
    kd_off, kd_size = found[symbol + ".kd"]
    code_off, code_size = found[symbol]
    if kd_size != 64 or code_size <= 0 or code_size % 4:
        raise BundleError(f"unexpected sizes: descriptor {kd_size}, code {code_size}")
    return elf[kd_off : kd_off + 64], elf[code_off : code_off + code_size]


def pack_bundle(
    tgt: Target,
    descriptor: bytes,
    code: bytes,
    objdump: str,
    *,
    golden: bool,
    generation: int,
    slot: int,
    contract: int,
    wg_size: int,
    grid_mul: int = 1,
    grid_shr: int = 0,
    barrier: int = 1,
    lds_dyn_max: int = 0,
    vgprs: int | None = None,
    sgprs: int | None = None,
    agprs: int | None = None,
    name: str = "",
    isa_id: str = "",
    source: bytes = b"",
    queue: int | None = None,
    caps: int = DEFAULT_CAPS,
) -> bytes:
    """Build, statically check and seal one bundle. Raises BundleError when a rule is broken.

    queue   KB_Q_* of the backend the bundle is for; may be omitted where the target has one kind
    caps    CAP_* of that backend
    """
    if len(descriptor) != 64:
        raise BundleError("the kernel descriptor must be 64 bytes")
    queue = resolve_queue(tgt, queue)
    desc = bytearray(descriptor)
    struct.pack_into("<q", desc, 0x10, KB_CODE_OFF)
    d = parse_descriptor(bytes(desc) + bytes(KB_HDR_BYTES + 4))
    # Declared register use defaults to what the code references (and, for SGPRs, what the
    # dispatcher preloads); it is checked against the allocation below.
    _first, clean, _bad, _waived = amdgpu.decode_checked(code, objdump, tgt.name, strict=False, complete=True)
    listing = amdgpu.parse_listing(clean)
    used_v = max((_reg_max(VREG_RE, text) for _off, text in listing), default=-1) + 1
    used_s = max((_reg_max(SREG_RE, text) for _off, text in listing), default=-1) + 1
    used_a = max((_reg_max(AREG_RE, text[len(text.split()[0]) :]) for _off, text in listing), default=-1) + 1
    hdr = {
        "magic": KB_MAGIC,
        "abi": KB_ABI_VERSION,
        "hdr_bytes": KB_HDR_BYTES,
        "target": tgt.ident,
        "wave": tgt.wave,
        "queue": queue,
        "flags": KB_F_GOLDEN if golden else KB_F_CANDIDATE,
        "generation": generation,
        "slot": slot,
        "contract": contract,
        "bundle_bytes": KB_CODE_OFF + len(code),
        "code_bytes": len(code),
        "rsrc1": d["rsrc1"],
        "rsrc2": fold_lds(tgt, queue, d["rsrc2"], d["lds"]),
        "rsrc3": d["rsrc3"],
        "kcp": d["kcp"],
        "rsrc3_kind": tgt.rsrc3_kind,
        "barrier": barrier,
        "vgprs": max(1, used_v) if vgprs is None else vgprs,
        "sgprs": max(used_s, user_sgprs(d["rsrc2"])) if sgprs is None else sgprs,
        "agprs": used_a if agprs is None else agprs,
        "user_sgprs": user_sgprs(d["rsrc2"]),
        "lds_bytes": d["lds"],
        "lds_dyn_max": lds_dyn_max,
        "scratch_bytes": d["scratch"],
        "kernarg_bytes": d["kernarg"],
        "wg_size": wg_size,
        "grid_mul": grid_mul,
        "grid_shr": grid_shr,
        "guard": KB_GUARD_BYTES,
        "isa_hash": hash64(isa_id.encode()),
        "ruleset": KB_RULESET_HASH,
        "source_hash": hash64(source or code),
        "name": name.encode()[: KB_NAME_BYTES - 1],
        "rsvd": 0,
        "crc": 0,
    }
    waived = static_gate(code, tgt, hdr, objdump, candidate=not golden)
    hdr["flags"] |= KB_F_NONCANONICAL if waived else 0
    bundle = bytearray(bytes(desc) + HDR_STRUCT.pack(*(hdr[f] for f in HDR_FIELDS)) + code)
    struct.pack_into("<I", bundle, KB_CRC_OFF, image_crc(bytes(bundle)))
    check_bundle(bytes(bundle), objdump, tgt.name, queue=queue, caps=caps)
    return bytes(bundle)


def describe(hdr: dict) -> str:
    tgt = TARGET_BY_ID[hdr["target"]]
    kind = "golden" if hdr["flags"] & KB_F_GOLDEN else "candidate"
    slot = "any" if hdr["slot"] == KB_SLOT_ANY else str(hdr["slot"])
    return (
        f"{hdr['name'] or '?'}: {tgt.name}/{QUEUE_NAMES.get(hdr['queue'], hdr['queue'])} {kind} gen "
        f"{hdr['generation']} slot {slot} contract 0x{hdr['contract']:x} "
        f"code {hdr['code_bytes']} B rsrc1 0x{hdr['rsrc1']:08x} rsrc2 0x{hdr['rsrc2']:08x} rsrc3 0x{hdr['rsrc3']:08x} "
        f"vgprs {hdr['vgprs']} sgprs {hdr['sgprs']} lds {hdr['lds_bytes']}"
        + (f"..{hdr['lds_dyn_max']}" if hdr["lds_dyn_max"] else "")
        + f" wg {hdr['wg_size']} grid n*{hdr['grid_mul']}>>{hdr['grid_shr']} crc 0x{hdr['crc']:08x}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--objdump", default="/opt/rocm/llvm/bin/llvm-objdump")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def backend_options(parser):
        parser.add_argument("--queue", choices=sorted(QUEUE_NAMES.values()), help="queue kind of the backend")
        parser.add_argument(
            "--backend-caps",
            default="rsrc3,lds-dyn",
            help=f"capabilities of the backend, comma separated ({', '.join(CAP_NAMES)}, or none)",
        )

    p = sub.add_parser("pack", help="build, check and seal a bundle")
    p.add_argument("--target", required=True, choices=sorted(TARGETS))
    p.add_argument("--elf", type=Path, help="llvm-mc object or linked code object")
    p.add_argument("--symbol", help="kernel symbol in --elf")
    p.add_argument("--blob", type=Path, help="legacy blob: 64-byte descriptor, padding, code at byte 256")
    p.add_argument("--golden", action="store_true", help="reviewed baseline image (generation 0)")
    p.add_argument("--generation", type=lambda s: int(s, 0), default=0)
    p.add_argument("--slot", default="any", help="kernel slot id, or `any`")
    p.add_argument("--contract", type=lambda s: int(s, 0), default=0)
    p.add_argument("--wg-size", type=int, required=True, help="threads per workgroup")
    p.add_argument("--grid-mul", type=int, default=1)
    p.add_argument("--grid-shr", type=int, default=0)
    p.add_argument("--barrier", type=int, default=1, choices=(0, 1, 2))
    p.add_argument("--lds-dyn-max", type=int, default=0, help="largest LDS a launch may ask for (0: static only)")
    p.add_argument("--vgprs", type=int, help="declared VGPRs (default: highest register the code references + 1)")
    p.add_argument("--sgprs", type=int, help="declared SGPRs (default: highest referenced + 1, the preloaded included)")
    p.add_argument("--agprs", type=int, help="declared accumulation registers (default: highest referenced + 1)")
    p.add_argument("--name", default="")
    p.add_argument("--isa-id", default="", help="identity of the assembler, e.g. its version line")
    p.add_argument("--receipt", type=Path, help="also write the static-gate receipt of the sealed image here")
    p.add_argument("-o", "--output", type=Path, required=True)
    backend_options(p)
    c = sub.add_parser("check", help="validate a sealed bundle")
    c.add_argument("bundle", type=Path)
    c.add_argument("--target", choices=sorted(TARGETS))
    c.add_argument("--receipt", type=Path, help="a receipt that must be the one of this image")
    backend_options(c)
    r = sub.add_parser("receipt", help="run the static gate on a sealed bundle and write its receipt")
    r.add_argument("bundle", type=Path)
    r.add_argument("--target", choices=sorted(TARGETS))
    r.add_argument("-o", "--output", type=Path, required=True)
    backend_options(r)
    d = sub.add_parser("dump", help="print the header of a bundle")
    d.add_argument("bundle", type=Path)
    sub.add_parser("ruleset", help="print the identity of this rule set (KB_RULESET_HASH in hotswap/kbundle.inc)")
    args = ap.parse_args()

    if args.cmd == "ruleset":
        print(f"{KB_RULESET} 0x{KB_RULESET_HASH:016X}")
        return 0
    try:
        if args.cmd != "dump":
            queue = {v: k for k, v in QUEUE_NAMES.items()}[args.queue] if args.queue else None
            caps = parse_caps(args.backend_caps)
        if args.cmd == "pack":
            if (args.elf is None) == (args.blob is None):
                raise BundleError("give exactly one of --elf and --blob")
            if args.elf is not None:
                if not args.symbol:
                    raise BundleError("--elf needs --symbol")
                raw = args.elf.read_bytes()
                descriptor, code = elf_code_object(raw, args.symbol)
            else:
                raw = args.blob.read_bytes()
                descriptor, code = raw[:64], raw[KB_CODE_OFF:]
                if any(raw[64:KB_CODE_OFF]) and struct.unpack_from("<I", raw, KB_HDR_OFF)[0] != KB_MAGIC:
                    raise BundleError("bytes 64..255 of the blob are neither zero nor a bundle header")
            bundle = pack_bundle(
                TARGETS[args.target],
                descriptor,
                code,
                args.objdump,
                golden=args.golden,
                generation=args.generation,
                slot=KB_SLOT_ANY if args.slot == "any" else int(args.slot, 0),
                contract=args.contract,
                wg_size=args.wg_size,
                grid_mul=args.grid_mul,
                grid_shr=args.grid_shr,
                barrier=args.barrier,
                lds_dyn_max=args.lds_dyn_max,
                vgprs=args.vgprs,
                sgprs=args.sgprs,
                agprs=args.agprs,
                name=args.name or (args.symbol or args.blob.stem),
                isa_id=args.isa_id,
                source=raw,
                queue=queue,
                caps=caps,
            )
            args.output.write_bytes(bundle)
            if args.receipt is not None:
                hdr = parse_header(bundle)
                args.receipt.write_bytes(
                    issue_receipt(bundle, args.objdump, args.target, queue=hdr["queue"], caps=caps)
                )
            print("KBUNDLE PACK OK " + describe(parse_header(bundle)))
        elif args.cmd == "check":
            data = args.bundle.read_bytes()
            hdr = check_bundle(data, args.objdump, args.target, queue=queue, caps=caps)
            if args.receipt is not None:
                why = receipt_error(args.receipt.read_bytes(), data)
                if why:
                    raise BundleError(f"{args.receipt.name}: {why}")
            print("KBUNDLE CHECK PASS " + describe(hdr))
        elif args.cmd == "receipt":
            data = args.bundle.read_bytes()
            args.output.write_bytes(issue_receipt(data, args.objdump, args.target, queue=queue, caps=caps))
            print("KBUNDLE RECEIPT OK " + describe(parse_header(data)))
        else:
            data = args.bundle.read_bytes()
            for key, val in parse_header(data).items():
                print(f"{key:14} {val if isinstance(val, str) else hex(val)}")
            for key, val in parse_descriptor(data).items():
                print(f"desc.{key:9} {hex(val)}")
    except BundleError as exc:
        print(f"KBUNDLE FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
