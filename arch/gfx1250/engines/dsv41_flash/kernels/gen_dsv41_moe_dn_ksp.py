# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""gen_dsv41_moe_dn_ksp.py - persistent W4A8 routed-expert DN GEMM (gfx1250), k_dsv41_moe_dn_ksp, out mode 2.

ABI: Dsv41MoeDnArgs (kernels/dsv41_moe_abi.h, 176 B). Used: mid_fp8, mid_scale (rows slot*16 + r, 640 fp8 + 20
e8m0, K 576 padded to 640 with zero codes / scale 127 as the GU writes them), w2_fp4 (packed below; w2_scale
unused), task_list, out_ptr, n_tasks, n_tasks_ptr. out[tok, col] += f32 atomics (SCOPE_DEV), i.e.
DSV41_MOE_DN_OUT_ATOMIC_F32 whatever out_mode says; mode 3 (fused push) is not implemented. Launch: grid G
(default 256), block 128 (4 waves), LDS from the descriptor; out must be zeroed before.
  W packed [E][160 n32 groups][5 k128 steps][2176 B]: Ergo shuffle (ergo_hwtest.shuffle_w / shuffle_ws), 2048 B
    data + 128 B scales a unit, each row's 4 scale bytes in K-block order 0, 2, 1, 3: with A = fp8 and B = fp4 the
    WMMA takes both scale operands in that order (see DSV41_WMMA_SCALE_PERM in k_dsv41_moe_dn_w4a8.asm). The
    item (task t, n-tile c of 64 cols) is units 10c .. 10c+9, 21760 contiguous bytes, one TDM op.
Each wave is an independent stream: items i = t * 80 + c, wave w (of G * 4) takes [w * per, (w + 1) * per),
per = ceil(n_tasks * 80 / (G * 4)). The task's mid (16 rows x 640) is loaded into VGPRs when the task changes.
3 LDS slots a wave (one item each); the body is unrolled 3x so the slot and the three B-operand banks are static.
An item: 5 k-steps x 4 WMMA 16x16x128 (A = mid fp8 16 rows, B = W fp4 16 cols); D lane l = col 16t + (l & 15),
VGPR v = row v + 8 (l >> 4); 32 atomics a lane, rows >= n_toks masked off.
TDM in flight per wave: 3 (<= 10).

usage: python3 gen_dsv41_moe_dn_ksp.py [OUT=k_dsv41_moe_dn_ksp.s] [G=256]
"""

import sys

P = {"G": 256, "OUT": "k_dsv41_moe_dn_ksp.s", "SYM": "k_dsv41_moe_dn_ksp", "WTH": "NT"}
for a in sys.argv[1:]:
    k, v = a.split("=", 1)
    P[k] = v if k in ("OUT", "SYM", "WTH") else int(v)
G, SYM = P["G"], P["SYM"]
NS = 3
NWV = G * 4
assert NWV & (NWV - 1) == 0
LG = lambda v: v.bit_length() - 1

H = 5120
NT = H // 64  # 80 n-tiles
KP = 640
NK = KP // 128  # 5
UNIT = 2176
ITEM = 2 * NK * UNIT  # 21760
EXP = (H // 32) * NK * UNIT  # 1740800
MIDK, MIDS = 640, 20
TASK = 208
SLOT = ITEM
assert SLOT % 256 == 0
LDS = 4 * NS * SLOT
assert LDS <= 320 * 1024

# VGPRs
VW = [240, 241, 242]  # per slot: (l >> 4) * 512 + (l & 15) * 16 + slot base (B-operand fp4 layout)
VWS = [243, 244, 245]  # per slot: lane*4 + slot base + 2048
VTB, VH32, VMROW, VMSROW, VL15, VT, VH16 = 4, 5, 6, 7, 11, 12, 13
VTOKB = list(range(246, 254))  # per D row v: tok(row v + 8h) * H * 4 + (l & 15) * 4
ABANK = [16, 50, 84]  # 4 tiles x 8 data + 2 scales
VMID, VMIDS = 120, 200
VACC = 208

out = []


def e(s):
    out.append("\t" + s)


def lab(s):
    out.append(s + ":")


def uniq(p):
    return f".L{p}{len(out)}"


def bank(b, ks):
    return ABANK[(5 * b + ks) % 3]


def a_loads(b, ks, slot):
    """W B operand of k-step ks (item in LDS slot `slot`) into bank(b, ks): 4 tiles x 2 b128 + 2 scale b32.
    fp4 B layout: lane half h holds bytes 32h .. 32h + 31 of its W row = Ergo chunks 2h, 2h + 1."""
    r = bank(b, ks)
    for t in range(4):
        g, half = divmod(t, 2)
        o = (g * NK + ks) * UNIT + half * 1024
        e(f"ds_load_b128 v[{r + 8 * t}:{r + 8 * t + 3}], v{VW[slot]} offset:{o}")
        e(f"ds_load_b128 v[{r + 8 * t + 4}:{r + 8 * t + 7}], v{VW[slot]} offset:{o + 256}")
    for g in range(2):
        e(f"ds_load_b32 v{r + 32 + g}, v{VWS[slot]} offset:{(g * NK + ks) * UNIT}")


def wmma(b, ks):
    r = bank(b, ks)
    for t in range(4):
        d = VACC + 8 * t
        mods = "matrix_b_fmt:MATRIX_FMT_FP4" + (" matrix_b_scale:MATRIX_SCALE_ROW1" if t % 2 else "")
        cin = "0" if ks == 0 else f"v[{d}:{d + 7}]"
        e(
            f"v_wmma_scale_f32_16x16x128_f8f6f4 v[{d}:{d + 7}], v[{VMID + 16 * ks}:{VMID + 16 * ks + 15}], "
            f"v[{r + 8 * t}:{r + 8 * t + 7}], {cin}, v{VMIDS + ks}, v{r + 32 + t // 2} {mods}"
        )


def issue(slot):
    """TDM of the issue cursor's item into LDS slot `slot`; advance the cursor. Exhausted -> re-load the last
    address (keeps the static tensorcnt bookkeeping)."""
    L = uniq("is")
    e("s_cmp_eq_u32 s39, 0")
    e(f"s_cbranch_scc1 {L}_t")
    e("s_wait_kmcnt 0x0")  # s40 = expert of task s37
    e(f"s_mul_i32 s96, s40, {EXP}")
    e(f"s_mul_i32 s98, s38, {ITEM}")
    e("s_add_co_u32 s96, s96, s98")
    e("s_mov_b32 s97, 0")
    e("s_add_nc_u64 s[42:43], s[12:13], s[96:97]")
    e("s_add_co_u32 s38, s38, 1")
    e("s_sub_co_u32 s39, s39, 1")
    e(f"s_cmp_lg_u32 s38, {NT}")
    e(f"s_cbranch_scc1 {L}_t")
    e("s_mov_b32 s38, 0")
    e("s_add_co_u32 s37, s37, 1")
    e("s_cmp_eq_u32 s39, 0")
    e(f"s_cbranch_scc1 {L}_t")
    e(f"s_mul_i32 s96, s37, {TASK}")
    e("s_mov_b32 s97, 0")
    e("s_add_nc_u64 s[96:97], s[16:17], s[96:97]")
    e("s_load_b32 s40, s[96:97], 0x0")
    lab(f"{L}_t")
    e("s_wait_xcnt 0x0")  # the previous TDM has taken s[80:83]
    e("s_mov_b32 s80, 1")
    e(f"s_add_co_u32 s81, s46, {slot * SLOT}")
    e("s_mov_b64 s[82:83], s[42:43]")
    e("s_bitset1_b32 s83, 31")
    e("tensor_load_to_lds s[80:83], s[84:91]" + (f" th:TH_LOAD_{P['WTH']}" if P.get("WTH") else ""))


def load_task():
    """meta, tok ids, mid / mid scales of compute task s34 (synchronous; once or twice per wave)."""
    e(f"s_mul_i32 s96, s34, {TASK}")
    e("s_mov_b32 s97, 0")
    e("s_add_nc_u64 s[96:97], s[16:17], s[96:97]")
    e("s_load_b128 s[48:51], s[96:97], 0x0")  # expert, n_toks, slot, flags
    e("s_wait_alu depctr_va_vdst(0)")  # WMMAs reading the old mid are done
    e("s_wait_xcnt 0x0")
    for v in range(8):
        e(f"global_load_b32 v{VTOKB[v]}, v{VH32}, s[96:97] offset:{16 + 4 * v}")
    e("s_wait_kmcnt 0x0")
    for v in range(8):  # exec of D row v: lanes 0..15 (row v) if v < n_toks, lanes 16..31 (row v + 8) if v + 8 < n
        e(f"s_cmp_lt_u32 {v}, s49")
        e(f"s_cselect_b32 s{72 + v}, 0xffff, 0")
        e(f"s_cmp_lt_u32 {v + 8}, s49")
        e("s_cselect_b32 s98, 0xffff0000, 0")
        e(f"s_or_b32 s{72 + v}, s{72 + v}, s98")
    e("s_lshl_b32 s98, s50, 4")
    e(f"v_add_nc_u32 v{VT}, s98, v{VL15}")
    e("s_wait_alu depctr_va_vdst(0)")
    e(f"v_mad_u32_u24 v{VMROW}, v{VT}, {MIDK}, v{VH16}")
    e(f"v_mul_u32_u24 v{VMSROW}, {MIDS}, v{VT}")
    e("s_wait_alu depctr_va_vdst(0)")
    for ks in range(NK):
        for i in range(4):
            v = VMID + 16 * ks + 4 * i
            e(f"global_load_b128 v[{v}:{v + 3}], v{VMROW}, s[8:9] offset:{128 * ks + (0, 64, 32, 96)[i]}")
        e(f"global_load_b32 v{VMIDS + ks}, v{VMSROW}, s[10:11] offset:{4 * ks}")
    e("s_wait_loadcnt 0x0")
    for ks in range(
        NK
    ):  # A = fp8 / B = fp4: the scale bytes go in K-block order 0, 2, 1, 3 (see DSV41_WMMA_SCALE_PERM in k_dsv41_moe_dn_w4a8.asm)
        e(f"v_perm_b32 v{VMIDS + ks}, v{VMIDS + ks}, v{VMIDS + ks}, 0x3010200")
    for v in range(8):
        e(f"v_mad_u32_u24 v{VTOKB[v]}, v{VTOKB[v]}, {H * 4}, v{VTB}")
    e("s_wait_alu depctr_va_vdst(0)")


# ------------------------------------------------------------------ prologue
out.append("// Copyright (C) 2026 Advanced Micro Devices, Inc.\n// SPDX-License-Identifier: MIT")
CFG = " ".join(x for x in sys.argv[1:] if not x.startswith("OUT="))
out.append(f"// Generated by gen_dsv41_moe_dn_ksp.py {CFG}".rstrip() + ": do not edit.")
out.append('\t.amdgcn_target "amdgcn-amd-amdhsa--gfx1250"')
out.append(f"\t.text\n\t.globl\t{SYM}\n\t.p2align\t8\n\t.type\t{SYM},@function")
lab(SYM)
e("s_load_b512 s[8:23], s[0:1], 0x0")  # mid mids w2 w2s tasks out n_tasks H I midk
e("s_load_b64 s[24:25], s[0:1], 0x58")  # n_tasks_ptr
e("v_and_b32 v0, 0x3ff, v0")
e("v_lshrrev_b32 v1, 5, v0")
e("v_readfirstlane_b32 s3, v1")
e("v_and_b32 v1, 31, v0")
e("s_wait_kmcnt 0x0")
e("s_cmp_eq_u64 s[24:25], 0")
e("s_cbranch_scc1 .Lnt")
e("s_load_b32 s20, s[24:25], 0x0")
e("s_wait_kmcnt 0x0")
lab(".Lnt")
e("s_cmp_eq_u32 s20, 0")
e("s_cbranch_scc1 .Lend")
e("s_cmp_eq_u32 s20, -1")  # router overflow sentinel: no writes
e("s_cbranch_scc1 .Lend")
# item range of this wave
e(f"s_mul_i32 s30, s20, {NT}")  # total items
e(f"s_add_co_u32 s31, s30, {NWV - 1}")
e(f"s_lshr_b32 s31, s31, {LG(NWV)}")  # per
e("s_lshl_b32 s4, ttmp9, 2")
e("s_add_co_u32 s4, s4, s3")  # global wave id
e("s_mul_i32 s32, s4, s31")  # i0
e("s_add_co_u32 s33, s32, s31")
e("s_min_u32 s33, s33, s30")  # i1
e("s_cmp_ge_u32 s32, s33")
e("s_cbranch_scc1 .Lend")
e("s_sub_co_u32 s36, s33, s32")  # compute items left
e("s_mov_b32 s39, s36")  # issue items left
e("s_mul_i32 s34, s32, 52429")
e("s_lshr_b32 s34, s34, 22")  # task = i0 / 80 (exact for i0 < 81920)
e(f"s_mul_i32 s35, s34, {NT}")
e("s_sub_co_u32 s35, s32, s35")  # n-tile
e("s_mov_b32 s37, s34")
e("s_mov_b32 s38, s35")
e(f"s_mul_i32 s96, s37, {TASK}")
e("s_mov_b32 s97, 0")
e("s_add_nc_u64 s[96:97], s[16:17], s[96:97]")
e("s_load_b32 s40, s[96:97], 0x0")
e(f"s_mul_i32 s46, s3, {NS * SLOT}")
for i, v in enumerate([0, UNIT << 16, 10 << 16, UNIT << 16, 10, UNIT, 0, 0]):
    e(f"s_mov_b32 s{84 + i}, {v:#x}")
# lane constants
e(f"v_and_b32 v{VL15}, 15, v1")
e(f"v_lshlrev_b32 v{VTB}, 2, v{VL15}")
e(f"v_lshrrev_b32 v{VT}, 4, v1")
e("s_wait_alu depctr_va_vdst(0)")
e(f"v_lshlrev_b32 v{VH32}, 5, v{VT}")
e(f"v_lshlrev_b32 v{VH16}, 4, v{VT}")
for s in range(NS):
    e(f"s_add_co_u32 s97, s46, {s * SLOT}")
    e(f"v_lshl_add_u32 v{VW[s]}, v{VL15}, 4, s97")
    e(f"v_lshl_add_u32 v{VW[s]}, v{VT}, 9, v{VW[s]}")
    e("s_add_co_u32 s97, s97, 2048")
    e(f"v_lshl_add_u32 v{VWS[s]}, v1, 2, s97")
e("s_wait_alu depctr_va_vdst(0)")
for s in range(NS):
    issue(s)
load_task()
e(f"s_wait_tensorcnt {NS - 1:#x}")
a_loads(0, 0, 0)
a_loads(0, 1, 0)


# ------------------------------------------------------------------ item bodies (slot b, unrolled 3x)
def body(b):
    nb = (b + 1) % NS
    lab(f".Lbody{b}")
    for ks in range(NK):
        if ks <= 3:
            e(f"s_wait_dscnt {10 if ks < 3 else 0:#x}")  # loads of ks done (ks + 1 may be in flight)
        if ks == 0:
            e("s_wait_xcnt 0x0")  # the previous item's atomics have read the accumulators
            e("s_lshl_b32 s98, s35, 8")  # atomics base: out + n-tile * 64 cols * 4 B
            e("s_add_co_u32 s60, s18, s98")
            e("s_add_co_ci_u32 s61, s19, 0")
        wmma(b, ks)
        if ks < 3:
            e("s_wait_alu depctr_va_vdst(4)")  # WAR: the bank of ks - 1
            a_loads(b, ks + 2, b)
        elif ks == 3:
            # slot b fully read (ks 4 waited above) -> stream the item NS ahead into it; next item's W -> ks 0 loads
            issue(b)
            e(f"s_wait_tensorcnt {NS - 1:#x}")
            e("s_wait_alu depctr_va_vdst(4)")
            a_loads(nb, 0, nb)
        else:
            e("s_wait_alu depctr_va_vdst(4)")
            a_loads(nb, 1, nb)
    # epilogue: 32 atomics a lane (live rows only)
    for _ in range(4):
        e("v_nop")
    e("s_wait_alu depctr_va_vdst(0)")
    La = uniq("at")
    for v in range(8):  # D row v (lanes 16..31: row v + 8): 16 consecutive cols of a tile per half-wave
        if v:
            e(f"s_cmp_le_u32 s49, {v}")
            e(f"s_cbranch_scc1 {La}")
        e(f"s_mov_b32 exec_lo, s{72 + v}")
        for t in range(4):
            e(f"global_atomic_add_f32 v{VTOKB[v]}, v{VACC + 8 * t + v}, s[60:61] offset:{64 * t} scope:SCOPE_DEV")
    lab(La)
    e("s_mov_b32 exec_lo, -1")
    # advance the compute cursor
    e("s_sub_co_u32 s36, s36, 1")
    e("s_cmp_eq_u32 s36, 0")
    e("s_cbranch_scc1 .Ldone")
    e("s_add_co_u32 s35, s35, 1")
    e(f"s_cmp_lg_u32 s35, {NT}")
    e(f"s_cbranch_scc1 .Lbody{nb}")
    e("s_mov_b32 s35, 0")
    e("s_add_co_u32 s34, s34, 1")
    load_task()
    e(f"s_branch .Lbody{nb}")


for b in range(NS):
    body(b)
lab(".Ldone")
e("s_wait_dscnt 0x0")
lab(".Lend")
e("s_wait_tensorcnt 0x0")
e("s_wait_loadcnt 0x0")
e("s_wait_kmcnt 0x0")
e("s_wait_storecnt 0x0")
e("s_endpgm")
lab(".Lfunc_end")
e(f".size\t{SYM}, .Lfunc_end-{SYM}")

KA = 176
args = [(o, 8, "global_buffer") for o in range(0, 0x30, 8)]
args += [(o, 4, "by_value") for o in range(0x30, 0x58, 4)]
args += [(0x58, 8, "global_buffer"), (0x60, 8, "global_buffer"), (0x68, 8, "global_buffer"), (0x70, 8, "global_buffer")]
args += [(o, 8, "global_buffer") for o in range(0x78, 0x98, 8)]
args += [(o, 4, "by_value") for o in range(0x98, 0xA8, 4)]
args += [(0xA8, 8, "by_value")]
md = "".join(
    f"      - {{ .offset: {o}, .size: {s}, .value_kind: {k}"
    + (", .address_space: global }\n" if k == "global_buffer" else " }\n")
    for o, s, k in args
)
out.append(
    f"""
	.rodata
	.p2align 6
	.amdhsa_kernel {SYM}
		.amdhsa_group_segment_fixed_size {LDS}
		.amdhsa_kernarg_size {KA}
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_wavefront_size32 1
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 256
		.amdhsa_next_free_sgpr 106
		.amdhsa_reserve_vcc 1
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
	.end_amdhsa_kernel
	.amdgpu_metadata
---
amdhsa.version: [ 1, 2 ]
amdhsa.kernels:
  - .name: {SYM}
    .symbol: {SYM}.kd
    .kernarg_segment_size: {KA}
    .kernarg_segment_align: 8
    .group_segment_fixed_size: {LDS}
    .private_segment_fixed_size: 0
    .wavefront_size: 32
    .sgpr_count: 108
    .vgpr_count: 256
    .max_flat_workgroup_size: 128
    .args:
"""
    + md
    + "...\n\t.end_amdgpu_metadata\n"
)
with open(P["OUT"], "w") as f:
    f.write("\n".join(out) + "\n")
print(f"{P['OUT']}: G={G} slot={SLOT} B, LDS={LDS} B, {sum(1 for l in out if 'v_wmma' in l)} wmma")
