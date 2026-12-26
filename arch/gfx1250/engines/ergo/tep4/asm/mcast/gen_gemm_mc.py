# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gfx1250 8-wave (512-VGPR, 2 waves/SIMD) 256x256 BF16 GEMM with clusters, TDM multicast & split barriers.

  python3 gen_gemm_mc.py MT_M MT_N MT_K NST CX CY MC_A MC_B NT_B [NAME] [OUT_DIR]

Supported tiles (8 waves = 4x2 wave layout, <= 512 VGPRs -> 2 waves/SIMD):
  256x256x64  (NST=4, ROWB=128, PADB=8,  LDS=278,528 B)
  256x256x128 (NST=2, ROWB=256, PADB=16, LDS=278,528 B)
  256x128x128 (NST=2 or 3, ROWB=256, PADB=16, 4x2 -> 64x64/wave or 8x1)
  128x256x128 (NST=2 or 3, ROWB=256, PADB=16)

Key optimizations over gen_gemm_pf.py:
  1. Symmetric 256x256 tile: 28% higher AI than 448x128, zero M-padding on 4096/8192, exact 4.00 waves on 256 CUs.
  2. 8 waves/WG (256 threads) with 512 VGPRs (2 waves/SIMD vs 1 wave/SIMD in 1024-VGPR 4-wave).
     All A/B double-buffers in bank 0 (v16..v207), all 32 accumulators in bank 1 (v256..v511) -> 1 s_set_vgpr_msb per kh!
  3. Supports MT_K=128 (ROWB=256 B TDM bursts, 2x fewer TDM issues & barriers, 4 kh sub-steps per stage).
  4. Interleaved ds_load_b128 + v_wmma inside every kh step.
  5. Split workgroup barrier & split cluster barrier (s_barrier_signal -3 before WMMAs, wait -3 right before multicast TDM)
     so cluster barrier latency is hidden behind WMMA compute.
  6. Configurable W L2 caching (NT_B=0 default so W is cached in L2 across M-blocks; NT_B=1 for TH_NT).
  7. Optional A/B TDM multicast (MC_A=1 cluster row, MC_B=1 cluster col) + kernarg preload (10 dwords).

Kernargs: +0 C (fp32 [M, N]), +8 X (bf16 [M, K]), +16 W (bf16 [N, K]), +24 M, +28 N, +32 K, +36 unused.
"""

import os
import sys
from pathlib import Path

MT_M = int(sys.argv[1]) if len(sys.argv) > 1 else 256
MT_N = int(sys.argv[2]) if len(sys.argv) > 2 else 256
MT_K = int(sys.argv[3]) if len(sys.argv) > 3 else 128
NST = int(sys.argv[4]) if len(sys.argv) > 4 else (2 if MT_K == 128 else 4)
CX = int(sys.argv[5]) if len(sys.argv) > 5 else 1
CY = int(sys.argv[6]) if len(sys.argv) > 6 else 1
MC_A = int(sys.argv[7]) if len(sys.argv) > 7 else 0
MC_B = int(sys.argv[8]) if len(sys.argv) > 8 else 0
NT_B = int(sys.argv[9]) if len(sys.argv) > 9 else 0
NAME = (
    sys.argv[10]
    if len(sys.argv) > 10 and sys.argv[10]
    else (f"mc_m{MT_M}n{MT_N}k{MT_K}_s{NST}_c{CX}x{CY}_mc{MC_A}{MC_B}_nt{NT_B}")
)
OUT = Path(sys.argv[11]) if len(sys.argv) > 11 else Path(".")

DIAG = os.environ.get("PF_DIAG", "")
SPLIT_CBAR = int(os.environ.get("SPLIT_CBAR", "1"))
INTERLEAVE = int(os.environ.get("INTERLEAVE", "1"))
DS_BATCH = int(os.environ.get("DS_BATCH", "6"))
WM_BATCH = int(os.environ.get("WM_BATCH", "8"))
WM_LEAD = int(os.environ.get("WM_LEAD", "0"))  # >0 = issue WM_LEAD WMMAs FIRST, then all DS loads, then remaining WMMAs
SPLIT_KH3 = int(os.environ.get("SPLIT_KH3", "0"))  # 0, 1 (16/16), 2 (24/8)
EARLY_TDM = int(
    os.environ.get("EARLY_TDM", "1")
)  # 1 = issue next TDM right after s_barrier (before kh=3 WMMAs -> 100% overlap)
OVERLAP_CBAR = int(
    os.environ.get("OVERLAP_CBAR", "0")
)  # 1 = split cbar -3 across kh=3 first half + issue TDM(st) before wait_tensorcnt 2
NT_C = int(os.environ.get("NT_C", "0"))  # 1 = global_store_b32 th:TH_STORE_NT in epilogue
REUSE = int(os.environ.get("REUSE", "0"))  # 1 = matrix_a_reuse on j>0
PRIO_W0 = int(os.environ.get("PRIO_W0", "0"))  # 1 = s_setprio 1 on Wave 0
PINGPONG = int(os.environ.get("PINGPONG", "0"))  # 1 = stagger waves 0..3 vs 4..7 (DS vs WMMA overlap)
NT_A = int(os.environ.get("NT_A", "0"))  # 1 = TDM_FLAG_TH_NT on X
TH_A = os.environ.get("TH_A", "TDM_FLAG_TH_NT" if NT_A else "TDM_FLAG_DEFAULT")
TH_B = os.environ.get("TH_B", "TDM_FLAG_TH_NT" if NT_B else "TDM_FLAG_DEFAULT")
FAST_EPI = int(os.environ.get("FAST_EPI", "1"))  # 1 = hoist in-bounds check & single msb
PERSIST_GY = int(
    os.environ.get("PERSIST_GY", "0")
)  # >0 = persistent WGs stepping mblk by PERSIST_GY (e.g. 8 for N=8192)
NO_MID_WAITSTORE = int(os.environ.get("NO_MID_WAITSTORE", "0"))  # 1 = skip s_wait_storecnt 0 between persistent tiles
PROF_CYC = int(
    os.environ.get("PROF_CYC", "0")
)  # 1 = record per-phase HW_REG_SHADER_CYCLES_LO on Wave 0 into C[wg*8..+7]
SWZ_G = int(os.environ.get("SWZ_G", "0"))  # cluster-level M-group swizzle (0, 2, 4, 8)
XCD_SWZ = int(os.environ.get("XCD_SWZ", "0"))  # 1 = XCD-contiguous cluster remap (8 XCDs)
if DIAG:
    NAME += f"_{DIAG}"

CLUSTER = CX * CY > 1
assert CX * CY <= 16 and (CLUSTER or not (MC_A or MC_B))
assert MT_K in (64, 128)
assert NST >= 2 and NST <= 4

# Wave layout: 8 waves = 4 (M) x 2 (N)
WM, WN = 4, 2
NWAVES = WM * WN  # 8
WR = MT_M // WM  # rows per wave (64 for MT_M=256)
WC = MT_N // WN  # cols per wave (128 for MT_N=256)
MI = WR // 16  # 4
NJ = WC // 16  # 8
assert WR % 16 == 0 and WC % 16 == 0
assert MI * NJ * 8 <= 256, f"acc VGPRs {MI * NJ * 8} > 256"
assert (MI + NJ) * 8 <= 120, f"operand VGPRs {(MI + NJ) * 8} > 120"

KH_PER_ST = MT_K // 32  # 2 for K=64, 4 for K=128
ROWB = MT_K * 2  # 128 B for K=64, 256 B for K=128
PADB = 16 if ROWB == 256 else 8
STR = ROWB + PADB  # 272 B or 136 B
TDM_D1_DW0 = 0x07500000 if ROWB == 256 else ((1 << 20) | (4 << 22) | (1 << 25))
A_BYTES = MT_M * STR
B_BYTES = MT_N * STR
STAGE = A_BYTES + B_BYTES
LDS = NST * STAGE
assert LDS <= 327680, f"LDS {LDS} > 327680"

MASK_A = ((1 << CX) - 1) if MC_A else 0
MASK_B = sum(1 << (j * CX) for j in range(CY)) if MC_B else 0

# VGPR map:
# If (MI*NJ*8 <= 128 and 16 + 2*SET_SZ <= 128): EVERYTHING fits in bank 0 (<= 256 VGPRs, ZERO s_set_vgpr_msb!)
# Otherwise: Bank 0 (v0..v255) holds A/B double-buffers, Bank 1 (v256..v511) holds accumulators (<= 512 VGPRs).
V_TID, V_LR, V_HALF = 0, 1, 2
V_AL, V_BL = 3, 12
V_A = [4, 5, 6, 7]
V_B = [8, 9, 10, 11]
V_ST = 13
V_T0 = 14
SET_SZ = (MI + NJ) * 8  # 96 for MI=4, NJ=8; 64 for MI=4, NJ=4
NACC = MI * NJ * 8  # 256 for MI=4, NJ=8; 128 for MI=4, NJ=4
SINGLE_BANK = (NACC <= 128) and (16 + 2 * SET_SZ + NACC <= 256)
if SINGLE_BANK:
    # Pack A/B in v16..v143 (or v16..v111) and ACC in v128..v255 (Wait: 16 + 128 = 144 > 128! Let's check!)
    # For MI=4, NJ=4: SET_SZ = 64, 2*SET_SZ = 128 -> 16 + 128 = 144, + 128 = 272 > 256.
    # So still use 2 banks (ACC = 256) unless total <= 256.
    pass
SET = [16, 16 + SET_SZ]  # [16, 112] -> ends at 207 <= 255!
assert SET[1] + SET_SZ <= 256
# Bank 1 (v256..v511):
ACC = 256

# SGPR map
S_C, S_X, S_W = 4, 6, 8
S_M, S_N, S_K = 10, 11, 12
S_WAVE, S_TILE, S_MBLK, S_NK = 14, 15, 16, 17
S_ROWB = 18
S_WM, S_WN = 19, 52
S_AD0, S_AD1 = 20, 24
S_BD0, S_BD1 = 32, 40
S_KI = 54
S_T0, S_T1 = 56, 57
S_WBASE_LO, S_WBASE_HI, S_MBLK_CUR, S_HAS_NEXT = 66, 67, 68, 69
S_T6, S_CXI, S_CYI = 100, 101, 102

WAIT_VA_VDST0 = "    G1250_S_WAIT_ALU 0x0f9f   ; depctr_va_vdst(0)"

# Per-phase realtime profiler (uses unused s70..s89, 100 MHz = 10 ns/tick):
# s[70:71]=t_start, s[86:87]=t_prev, s[88:89]=t_cur, s73=tmp_dt
# Accumulators (u32 ticks @ 10 ns):
#   s74: pro, s75: kh012, s76: wt (wait_tensorcnt), s77: wbar (s_barrier),
#   s78: cbar_tdm, s79: kh3, s80: epi, s81: total
P_T0, P_PREV, P_CUR, P_DT = 70, 86, 88, 73
P_PRO, P_KH012, P_WT, P_WBAR, P_CTDM, P_KH3, P_EPI, P_TOT = 74, 75, 76, 77, 78, 79, 80, 81


def rd_cyc(sdst):
    assert (sdst & 1) == 0
    e(
        f"    dd 0x{(0xBE804D83 | ((sdst & 0x7F) << 16)):08x}   ; s_sendmsg_rtn_b64 s[{sdst}:{sdst + 1}], MSG_RTN_GET_REALTIME"
    )
    e("    dd 0xbfc70000   ; s_wait_kmcnt 0")


_prof_lbl = 0


def prof_mark():
    global _prof_lbl
    if not PROF_CYC:
        return
    _prof_lbl += 1
    e(f"    R4_S_CMP_EQ_U32 {S_WAVE}, R_IMM(0)")
    e(f"    R4_S_CBRANCH_SCC0 .pm_{_prof_lbl}")
    rd_cyc(P_PREV)
    e(f".pm_{_prof_lbl}:")


def prof_add(acc_s):
    global _prof_lbl
    if not PROF_CYC:
        return
    _prof_lbl += 1
    e(f"    R4_S_CMP_EQ_U32 {S_WAVE}, R_IMM(0)")
    e(f"    R4_S_CBRANCH_SCC0 .pa_{_prof_lbl}")
    rd_cyc(P_CUR)
    e(f"    R4_S_SUB_CO_U32 {P_DT}, {P_CUR}, {P_PREV}")
    e(f"    R4_S_ADD_CO_U32 {acc_s}, {acc_s}, {P_DT}")
    e(f"    R4_S_MOV_B32 {P_PREV}, {P_CUR}")
    e(f".pa_{_prof_lbl}:")


out = []


def e(s=""):
    out.append(s)


mode = 0


def msb(m):
    global mode
    if m != mode:
        e(f"    G1250_S_SET_VGPR_MSB 0x{(mode << 8) | m:x}")
        mode = m


def acc_reg(i, j):
    return ACC + 8 * (i * NJ + j)


def ds_loads_list(p, kh, st):
    """Return list of ds_load_b128 instructions for buffer p, sub-k kh, LDS stage st."""
    if DIAG in ("tdmonly", "wmmaonly"):
        return []
    a0, b0 = SET[p], SET[p] + MI * 8
    ins = []
    for i in range(MI):
        for h in range(2):
            ins.append(f"    R4_DS_LOAD_B128 {a0 + 8 * i + 4 * h}, {V_A[st]}, {i * 16 * STR + kh * 64 + h * 16}")
    for j in range(NJ):
        for h in range(2):
            ins.append(f"    R4_DS_LOAD_B128 {b0 + 8 * j + 4 * h}, {V_B[st]}, {j * 16 * STR + kh * 64 + h * 16}")
    return ins


NLD = 2 * (MI + NJ)  # 24 loads for MI=4, NJ=8


def wmma_list(p, i_range=None):
    """Return list of (r, a, b, mods) tuples for buffer p (all acc in bank 1!)."""
    if DIAG in ("nowmma", "tdmonly"):
        return []
    a0, b0 = SET[p], SET[p] + MI * 8
    res = []
    ir = range(MI) if i_range is None else i_range
    for i in ir:
        for j in range(NJ):
            mods = 28 if (REUSE and j > 0) else 0  # 4 = bit 13 matrix_a_reuse; 24 = op_sel_hi 3, as LLVM encodes WMMA
            res.append((acc_reg(i, j), a0 + 8 * i, b0 + 8 * j, mods))
    return res


def emit_wmma_ins(r, a, b, mods):
    if mods:
        e(f"    G1250_V_WMMA_F32_16X16X32_BF16_M {r & 255}, R_VSRC({a}), R_VSRC({b}), R_VSRC({r & 255}), {mods}")
    else:
        e(f"    G1250_V_WMMA_F32_16X16X32_BF16 {r & 255}, {a}, {b}, {r & 255}")


def emit_ds_set(p, kh, st):
    msb(0)
    for ins in ds_loads_list(p, kh, st):
        e(ins)


def emit_wmma_set(p, i_range=None):
    wl = wmma_list(p, i_range=i_range)
    if not wl:
        return
    # All acc in bank 1 (v256..v511), all A/B in bank 0 (v16..v207):
    # dst=1 (bit 6 -> 0x40), src2=1 (bit 4 -> 0x10) => msb = 0x50!
    msb(0x50)
    for r, a, b, mods in wl:
        emit_wmma_ins(r, a, b, mods)
    msb(0)


_pp_id = 0


def emit_interleaved(p_wmma, p_ds, kh_ds, st_ds, i_range=None):
    """Interleave ds_load_b128 for (p_ds, kh_ds, st_ds) with WMMAs for p_wmma!"""
    global _pp_id
    if PINGPONG and i_range is None and not INTERLEAVE:
        # Wave-group ping-pong:
        #   Waves 0..3 (S_WM < 2): 24 DS loads, then 32 WMMAs
        #   Waves 4..7 (S_WM >= 2): 16 WMMAs (i=0,1), then 24 DS loads, then 16 WMMAs (i=2,3)
        # Result: on every SIMD (2 waves/SIMD), while wave 0..3 issues DS loads, wave 4..7 runs WMMAs!
        _pp_id += 1
        pid = _pp_id
        e(f"    R4_S_CMP_LT_U32 {S_WM}, R_IMM(2)")
        e(f"    R4_S_CBRANCH_SCC0 .pp_hi_{pid}")
        emit_ds_set(p_ds, kh_ds, st_ds)
        emit_wmma_set(p_wmma)
        e(f"    R4_S_BRANCH .pp_end_{pid}")
        e(f".pp_hi_{pid}:")
        emit_wmma_set(p_wmma, i_range=range(MI // 2))
        emit_ds_set(p_ds, kh_ds, st_ds)
        emit_wmma_set(p_wmma, i_range=range(MI // 2, MI))
        e(f".pp_end_{pid}:")
        return
    if WM_LEAD > 0:
        dl = ds_loads_list(p_ds, kh_ds, st_ds)
        wl = wmma_list(p_wmma, i_range=i_range)
        if not dl:
            emit_wmma_set(p_wmma, i_range=i_range)
            return
        if not wl:
            emit_ds_set(p_ds, kh_ds, st_ds)
            return
        n_lead = min(WM_LEAD, len(wl))
        msb(0x50)
        for r, a, b, mods in wl[:n_lead]:
            emit_wmma_ins(r, a, b, mods)
        msb(0)
        for ins in dl:
            e(ins)
        if n_lead < len(wl):
            msb(0x50)
            for r, a, b, mods in wl[n_lead:]:
                emit_wmma_ins(r, a, b, mods)
        msb(0)
        return
    if not INTERLEAVE:
        emit_ds_set(p_ds, kh_ds, st_ds)
        emit_wmma_set(p_wmma, i_range=i_range)
        return
    dl = ds_loads_list(p_ds, kh_ds, st_ds)
    wl = wmma_list(p_wmma, i_range=i_range)
    if not dl:
        emit_wmma_set(p_wmma, i_range=i_range)
        return
    if not wl:
        emit_ds_set(p_ds, kh_ds, st_ds)
        return
    di = 0
    wi = 0
    ds_batch = DS_BATCH
    wm_batch = WM_BATCH
    while di < len(dl) or wi < len(wl):
        if di < len(dl):
            msb(0)
            for _ in range(min(ds_batch, len(dl) - di)):
                e(dl[di])
                di += 1
        if wi < len(wl):
            msb(0x50)
            for _ in range(min(wm_batch, len(wl) - wi)):
                r, a, b, mods = wl[wi]
                emit_wmma_ins(r, a, b, mods)
                wi += 1
    msb(0)


def cbar_signal(label):
    if not (MC_A or MC_B):
        return
    e(f"    R4_S_CMP_EQ_U32 {S_WAVE}, R_IMM(0)")
    e(f"    R4_S_CBRANCH_SCC0 {label}")
    e("    G1250_S_BARRIER_SIGNAL 0xC3   ; s_barrier_signal -3 (split cluster barrier)")
    e(f"{label}:")


def tdm_issue(st, label, wait_cbar_only=False):
    e(f"    R4_S_CMP_EQ_U32 {S_WAVE}, R_IMM(0)")
    e(f"    R4_S_CBRANCH_SCC0 {label}")
    if MC_A or MC_B:
        if not wait_cbar_only:
            e("    G1250_S_BARRIER_SIGNAL 0xC3   ; s_barrier_signal -3")
        e("    G1250_S_BARRIER_WAIT 0xfffd   ; s_barrier_wait -3")
    if PROF_CYC:
        rd_cyc(P_CUR)
        e(f"    R4_S_SUB_CO_U32 {P_DT}, {P_CUR}, {P_PREV}")
        e(f"    R4_S_ADD_CO_U32 {P_CTDM}, {P_CTDM}, {P_DT}")
        e(f"    R4_S_MOV_B32 {P_PREV}, {P_CUR}")
    e(f"    R4_S_MOV_B32_LIT {S_AD0 + 1}, {st * STAGE}")
    if DIAG not in ("notdm", "wmmaonly"):
        if TH_A != "TDM_FLAG_DEFAULT":
            e(f"    G1250_TENSOR_LOAD_TO_LDS {S_AD0}, {S_AD1}, {TH_A}")
        else:
            e(f"    G1250_TENSOR_LOAD_TO_LDS {S_AD0}, {S_AD1}")
    e(f"    R4_S_MOV_B32_LIT {S_BD0 + 1}, {st * STAGE + A_BYTES}")
    if DIAG not in ("notdm", "wmmaonly"):
        if TH_B != "TDM_FLAG_DEFAULT":
            e(f"    G1250_TENSOR_LOAD_TO_LDS {S_BD0}, {S_BD1}, {TH_B}")
        else:
            e(f"    G1250_TENSOR_LOAD_TO_LDS {S_BD0}, {S_BD1}")
    for d0 in (S_AD0, S_BD0):
        e(f"    R4_S_ADD_CO_U32 {d0 + 2}, {d0 + 2}, {S_T1}")
        e(f"    R4_S_ADD_CO_CI_U32 {d0 + 3}, {d0 + 3}, R_IMM(0)")
    e(f"{label}:")


# --- Kernel Descriptor (512 VGPRs -> rsrc1=0xc00f001f, kernarg_preload=10 dwords) ---
e(
    f"; {NAME}.asm - 8-wave 512-VGPR BF16 GEMM (MT_M={MT_M} MT_N={MT_N} MT_K={MT_K} NST={NST} C={CX}x{CY} MC={MC_A}{MC_B} NT_B={NT_B})"
)
e("bits 64")
e('%include "gfx1250_ext.inc"')
e(f"    dd {LDS}  ; group_segment_fixed_size")
e("    dd 0, 40, 0")
e("    dq 256")
e("    times 20 db 0")
e("    dd 0x00000a70  ; compute_pgm_rsrc3")
e("    dd 0xc00f001f  ; compute_pgm_rsrc1: 512 VGPRs (2 waves/SIMD)")
e(f"    dd 0x{(0x380 | (12 << 1)):08x}  ; compute_pgm_rsrc2: 12 user SGPRs (preload)")
e("    dw 0x0408")
e("    dw 10  ; kernarg_preload: 10 dwords")
e("    dd 0")
e("    times (256 - 64) db 0")

# Move preloaded kernargs s[2:11] -> s[4:13]
for d in range(9, -1, -1):
    e(f"    R4_S_MOV_B32 {S_C + d}, {2 + d}")

if PROF_CYC:
    rd_cyc(P_T0)
    e(f"    R4_S_MOV_B32 {P_PREV}, {P_T0}")
    for r in range(P_PRO, P_TOT + 1):
        e(f"    R4_S_MOV_B32 {r}, R_IMM(0)")

# Workgroup ID (clustered or plain) with optional cluster-level L2/XCD swizzle
if CLUSTER:
    e(f"    R4_S_MOV_B32 {S_T6}, 114   ; ttmp6")
    e(f"    G1250_S_BFE_U32 {S_CXI}, {S_T6}, 255, 0x40000")
    e(f"    G1250_S_BFE_U32 {S_CYI}, {S_T6}, 255, 0x40004")
    e(f"    R4_S_MOV_B32 {S_TILE}, S_TTMP9")
    e(f"    G1250_S_BFE_U32 {S_MBLK}, 115, 255, 0x100000")
else:
    e(f"    R4_S_MOV_B32 {S_TILE}, S_TTMP9")
    e(f"    G1250_S_BFE_U32 {S_MBLK}, 115, 255, 0x100000")

if SWZ_G > 1 or XCD_SWZ:
    # Swizzle cluster coordinates (S_TILE = cx_id, S_MBLK = cy_id) before scaling by CX, CY!
    # Assumes NCX = N / (MT_N * CX) and NCY = ceil(M / (MT_M * CY)) are powers of 2 or divisible by SWZ_G.
    # For general N, compute NCX = N / (MT_N * CX) via shift (MT_N*CX is power of 2).
    import math

    ncx_shift = int(math.log2(MT_N * CX))
    ncy_shift = int(math.log2(MT_M * CY))
    assert (1 << ncx_shift) == MT_N * CX and (1 << ncy_shift) == MT_M * CY
    # S_T0 = NCX, S_T1 = NCY (rounded up), s58 = cid = cy_id * NCX + cx_id
    e(f"    R4_S_LSHR_B32 {S_T0}, {S_N}, R_IMM({ncx_shift})")  # NCX
    e(f"    R4_S_ADD_CO_U32 {S_T1}, {S_M}, 255")
    out[-1] = f"    R4_S_MOV_B32_LIT 59, {MT_M * CY - 1}"
    e(f"    R4_S_ADD_CO_U32 {S_T1}, {S_M}, 59")
    e(f"    R4_S_LSHR_B32 {S_T1}, {S_T1}, R_IMM({ncy_shift})")  # NCY
    e(f"    R4_S_MUL_I32 58, {S_MBLK}, {S_T0}")
    e(f"    R4_S_ADD_CO_U32 58, 58, {S_TILE}")  # cid = cy * NCX + cx
    if XCD_SWZ:
        # Remap round-robin 8-XCD dispatch: xcd = cid & 7; local = cid >> 3; total_per_xcd = (NCX * NCY) >> 3
        e(f"    R4_S_MUL_I32 59, {S_T0}, {S_T1}")
        e("    R4_S_LSHR_B32 59, 59, R_IMM(3)")  # per_xcd = total / 8
        e("    R4_S_AND_B32 60, 58, R_IMM(7)")  # xcd = cid & 7
        e("    R4_S_LSHR_B32 61, 58, R_IMM(3)")  # local = cid >> 3
        e("    R4_S_MUL_I32 58, 60, 59")
        e("    R4_S_ADD_CO_U32 58, 58, 61")  # cid' = xcd * per_xcd + local
    if SWZ_G > 1:
        g_shift = int(math.log2(SWZ_G))
        assert (1 << g_shift) == SWZ_G
        # Group SWZ_G cluster-rows along M:
        # swath_sz = NCX * SWZ_G
        # Note: if NCX is power of 2 or general, use integer div/mod? Wait: for SWZ_G=2,4,8 and NCX=16 (or 8, 10):
        # We can compute: pos_in_g = cid & (G-1), q = cid >> g_shift -> cx = q % NCX, mg = q / NCX -> cy = mg * G + pos_in_g!
        # Wait: for general NCX without s_udiv, use floating-point rcp or assume NCX is power-of-2?
        # Even simpler: check if NCX is power of 2 at runtime? No, use v_rcp_f32 or simple subtract loop?
        # Actually, for NCX = 16 (N=8192, CX=2) or NCX = 32 (CX=1) or NCX = 8 (CX=4) or NCX = 4 (N=2048, CX=2):
        # ALL of them are powers of 2 except N=2560 (NCX=5)!
        # Let's do an exact division by NCX using a tiny scalar loop (runs once in prologue, <= 16 iters, ~30 cycles!):
        # q = cid >> g_shift; mg = 0; while (q >= NCX) { q -= NCX; mg += 1; } -> cx = q, cy = (mg << g_shift) | (cid & (G-1))
        e(f"    R4_S_AND_B32 60, 58, R_IMM({SWZ_G - 1})")  # pos_in_g
        e(f"    R4_S_LSHR_B32 61, 58, R_IMM({g_shift})")  # q = cid >> g_shift
        e("    R4_S_MOV_B32 62, R_IMM(0)")  # mg = 0
        e(".swz_div:")
        e(f"    R4_S_CMP_LT_U32 61, {S_T0}")
        e("    R4_S_CBRANCH_SCC1 .swz_done")
        e(f"    R4_S_SUB_CO_U32 61, 61, {S_T0}")
        e("    R4_S_ADD_CO_U32 62, 62, R_IMM(1)")
        e("    R4_S_BRANCH .swz_div")
        e(".swz_done:")
        e(f"    R4_S_MOV_B32 {S_TILE}, 61")  # new cx_id
        e(f"    R4_S_LSHL_B32 62, 62, R_IMM({g_shift})")
        e(f"    R4_S_OR_B32 {S_MBLK}, 62, 60")  # new cy_id
    else:
        # Only XCD_SWZ: recover cx = cid % NCX, cy = cid / NCX
        e("    R4_S_MOV_B32 61, 58")
        e("    R4_S_MOV_B32 62, R_IMM(0)")
        e(".swz_div:")
        e(f"    R4_S_CMP_LT_U32 61, {S_T0}")
        e("    R4_S_CBRANCH_SCC1 .swz_done")
        e(f"    R4_S_SUB_CO_U32 61, 61, {S_T0}")
        e("    R4_S_ADD_CO_U32 62, 62, R_IMM(1)")
        e("    R4_S_BRANCH .swz_div")
        e(".swz_done:")
        e(f"    R4_S_MOV_B32 {S_TILE}, 61")
        e(f"    R4_S_MOV_B32 {S_MBLK}, 62")

if CLUSTER:
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {CX}")
    e(f"    R4_S_MUL_I32 {S_TILE}, {S_TILE}, {S_T0}")
    e(f"    R4_S_ADD_CO_U32 {S_TILE}, {S_TILE}, {S_CXI}")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {CY}")
    e(f"    R4_S_MUL_I32 {S_MBLK}, {S_MBLK}, {S_T0}")
    e(f"    R4_S_ADD_CO_U32 {S_MBLK}, {S_MBLK}, {S_CYI}")

# Wave & lane coordinates (no va_sdst wait needed on gfx1250!)
e(f"    R4_V_LSHRREV_B32_E32 {V_T0}, R_IMM(5), {V_TID}")
e(f"    R4_V_READFIRSTLANE_B32 {S_WAVE}, {V_T0}")
e(f"    R4_S_LSHR_B32 {S_WM}, {S_WAVE}, R_IMM(1)")  # wm = wave >> 1 (0..3)
e(f"    R4_S_AND_B32 {S_WN}, {S_WAVE}, R_IMM(1)")  # wn = wave & 1  (0..1)
if PRIO_W0:
    e(f"    R4_S_CMP_EQ_U32 {S_WAVE}, R_IMM(0)")
    e("    R4_S_CBRANCH_SCC0 .no_prio")
    e("    dd 0xbfb50001   ; s_setprio 1 on Wave 0")
    e(".no_prio:")
e(f"    R4_V_AND_B32_E32 {V_LR}, R_IMM(15), {V_TID}")
e(f"    R4_V_LSHRREV_B32_E32 {V_HALF}, R_IMM(4), {V_TID}")
e(f"    R4_V_AND_B32_E32 {V_HALF}, R_IMM(1), {V_HALF}")

k_shift = 7 if MT_K == 128 else 6
e(f"    R4_S_LSHR_B32 {S_NK}, {S_K}, R_IMM({k_shift})")
e(f"    R4_S_LSHL_B32 {S_ROWB}, {S_K}, R_IMM(1)")


def emit_x_desc():
    """Set X TDM descriptor (S_AD0+2..3 and S_AD1+2) for current S_MBLK."""
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {MT_M}")
    e(f"    R4_S_MUL_I32 {S_T0}, {S_MBLK}, {S_T0}")
    e(f"    R4_S_MUL_I32 {S_T1}, {S_T0}, {S_ROWB}")
    e(f"    G1250_S_MUL_HI_U32 58, {S_T0}, {S_ROWB}")
    e(f"    R4_S_ADD_CO_U32 {S_AD0 + 2}, {S_X}, {S_T1}")
    e(f"    R4_S_ADD_CO_CI_U32 {S_AD0 + 3}, {S_X + 1}, 58")
    e(f"    R4_S_SUB_CO_U32 {S_T1}, {S_M}, {S_T0}")
    e(f"    G1250_S_MAX_I32 {S_T1}, {S_T1}, R_IMM(0)")
    e(f"    G1250_S_MIN_I32 {S_T1}, {S_T1}, 255, {MT_M}")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x01FFFFFF")
    e(f"    R4_S_AND_B32 {S_AD0 + 3}, {S_AD0 + 3}, {S_T0}")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x80000000")
    e(f"    R4_S_OR_B32 {S_AD0 + 3}, {S_AD0 + 3}, {S_T0}")
    e(f"    R4_S_LSHL_B32 {S_AD1 + 2}, {S_T1}, R_IMM(16)")


# X TDM descriptor: rows [MT_M * mblk, +MT_M), row width ROWB
e(f"    R4_S_MOV_B32 {S_AD0}, R_IMM(1)")
emit_x_desc()
if MC_A:
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {CX}")
    e(f"    R4_S_MUL_I32 {S_T0}, {S_CYI}, {S_T0}")
    e(f"    R4_S_MOV_B32_LIT {S_AD1}, {MASK_A}")
    e(f"    R4_S_LSHL_B32 {S_AD1}, {S_AD1}, {S_T0}")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x{TDM_D1_DW0:08x}")
    e(f"    R4_S_OR_B32 {S_AD1}, {S_AD1}, {S_T0}")
else:
    e(f"    R4_S_MOV_B32_LIT {S_AD1}, 0x{TDM_D1_DW0:08x}")
e(f"    R4_S_MOV_B32_LIT {S_AD1 + 1}, {ROWB << 16}")
e(f"    R4_S_MOV_B32_LIT {S_AD1 + 3}, {ROWB << 16}")
e(f"    R4_S_MOV_B32_LIT {S_AD1 + 4}, {MT_M}")
e(f"    R4_S_MOV_B32 {S_AD1 + 5}, {S_ROWB}")
e(f"    R4_S_MOV_B32 {S_AD1 + 6}, R_IMM(0)")
e(f"    R4_S_MOV_B32 {S_AD1 + 7}, R_IMM(0)")

# W TDM descriptor: rows [MT_N * tile, +MT_N), row width ROWB
e(f"    R4_S_MOV_B32_LIT {S_T0}, {MT_N}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_TILE}, {S_T0}")
e(f"    R4_S_MUL_I32 {S_T1}, {S_T0}, {S_ROWB}")
e(f"    G1250_S_MUL_HI_U32 58, {S_T0}, {S_ROWB}")
e(f"    R4_S_ADD_CO_U32 {S_BD0 + 2}, {S_W}, {S_T1}")
e(f"    R4_S_ADD_CO_CI_U32 {S_BD0 + 3}, {S_W + 1}, 58")
e(f"    R4_S_MOV_B32 {S_BD0}, R_IMM(1)")
e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x01FFFFFF")
e(f"    R4_S_AND_B32 {S_BD0 + 3}, {S_BD0 + 3}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x80000000")
e(f"    R4_S_OR_B32 {S_BD0 + 3}, {S_BD0 + 3}, {S_T0}")
if PERSIST_GY > 0:
    e(f"    R4_S_MOV_B32 {S_WBASE_LO}, {S_BD0 + 2}")
    e(f"    R4_S_MOV_B32 {S_WBASE_HI}, {S_BD0 + 3}")
if MC_B:
    e(f"    R4_S_MOV_B32_LIT {S_BD1}, {MASK_B}")
    e(f"    R4_S_LSHL_B32 {S_BD1}, {S_BD1}, {S_CXI}")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, 0x{TDM_D1_DW0:08x}")
    e(f"    R4_S_OR_B32 {S_BD1}, {S_BD1}, {S_T0}")
else:
    e(f"    R4_S_MOV_B32_LIT {S_BD1}, 0x{TDM_D1_DW0:08x}")
e(f"    R4_S_MOV_B32_LIT {S_BD1 + 1}, {ROWB << 16}")
e(f"    R4_S_MOV_B32_LIT {S_BD1 + 2}, {MT_N << 16}")
e(f"    R4_S_MOV_B32_LIT {S_BD1 + 3}, {ROWB << 16}")
e(f"    R4_S_MOV_B32_LIT {S_BD1 + 4}, {MT_N}")
e(f"    R4_S_MOV_B32 {S_BD1 + 5}, {S_ROWB}")
e(f"    R4_S_MOV_B32 {S_BD1 + 6}, R_IMM(0)")
e(f"    R4_S_MOV_B32 {S_BD1 + 7}, R_IMM(0)")
e(f"    R4_S_MOV_B32_LIT {S_T1}, {ROWB}")

# Per-lane LDS offsets: A row = WR * wm + lr, B row = WC * wn + lr; + 32 * half
e(f"    R4_V_LSHLREV_B32_E32 {V_T0}, R_IMM(5), {V_HALF}")
e(f"    R4_S_MOV_B32_LIT 59, {STR}")
e(f"    R4_V_MUL_LO_U32 {V_BL}, R_VSRC({V_LR}), 59")
e(f"    R4_V_ADD_NC_U32_E32 {V_BL}, R_VSRC({V_BL}), {V_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {WR * STR}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_WM}, {S_T0}")
e(f"    R4_V_ADD_NC_U32_E32 {V_AL}, {S_T0}, {V_BL}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {WC * STR}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_WN}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT 59, {A_BYTES}")
e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, 59")
e(f"    R4_V_ADD_NC_U32_E32 {V_BL}, {S_T0}, {V_BL}")
for st in range(NST):
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {st * STAGE}")
    e(f"    R4_V_ADD_NC_U32_E32 {V_A[st]}, {S_T0}, {V_AL}")
    e(f"    R4_V_ADD_NC_U32_E32 {V_B[st]}, {S_T0}, {V_BL}")

# Precompute V_ST (epilogue per-lane byte offset within row) ONCE in prologue (invariant across persistent tiles!)
e(f"    R4_V_LSHLREV_B32_E32 {V_T0}, R_IMM(3), {V_HALF}")
e(f"    R4_V_MUL_LO_U32 {V_ST}, R_VSRC({V_T0}), {S_N}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {MT_N}")
e(f"    R4_S_MUL_I32 {S_T1}, {S_TILE}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {WC}")
e(f"    R4_S_MUL_I32 {S_T0}, {S_WN}, {S_T0}")
e(f"    R4_S_ADD_CO_U32 {S_T1}, {S_T1}, {S_T0}")
e(f"    R4_V_ADD_NC_U32_E32 {V_ST}, {S_T1}, {V_ST}")
e(f"    R4_V_ADD_NC_U32_E32 {V_ST}, R_VSRC({V_ST}), {V_LR}")
e(f"    R4_V_LSHLREV_B32_E32 {V_ST}, R_IMM(2), {V_ST}")
e(f"    R4_S_MOV_B32_LIT {S_T1}, {ROWB}")

# Prologue: prefetch NST-1 stages (1 stage for NST=2, 2 for NST=3)
PRE_STAGES = NST - 1
for st in range(PRE_STAGES):
    tdm_issue(st, f".pro{st}", wait_cbar_only=False)
# Zero accumulators in bank 1 (v256..v511) — OVERLAPS WITH PROLOGUE TDM!!
msb(0x40)
for r in range(ACC, ACC + NACC):
    e(f"    R4_V_MOV_B32_E32 {r & 255}, R_IMM(0)")
msb(0)
e(WAIT_VA_VDST0)

if PERSIST_GY > 0:
    e(".persist_loop:")
# Wait for stage 0 to land: (PRE_STAGES - 1) * 2 TDMs still in flight
e(f"    G1250_S_WAIT_TENSORCNT {(PRE_STAGES - 1) * 2}")
e("    R4_S_BARRIER")
emit_ds_set(0, 0, 0)
e(f"    R4_S_MOV_B32 {S_KI}, R_IMM(0)")
e("    R4_S_WAIT_DSCNT 0")

# Main K-loop unrolled over NST stages!
# Invariant at entry to .k{st}:
#   - stage `st` is in LDS, stage `st` kh=0 is ALREADY in SET[0]
#   - PRE_STAGES - 1 future stages are in flight (so NST-1 total stages active; stage (st + PRE_STAGES) % NST is free to refill once we finish reading stage `st`!)
# Wait: for NST=2 (PRE_STAGES=1):
#   - Prologue issues stage 0 (1 stage). At .k0: stage 0 is in LDS!
#   - We immediately issue stage 1 (if ki+1 < NK) while consuming stage 0's 4 kh substeps!
#   - Stage 0 has 4 kh substeps (kh=0..3):
#       kh=0: SET[0] ready -> interleave ds(1, kh=1, st) + wmma(0)
#       kh=1: wait_dscnt 0 -> interleave ds(0, kh=2, st) + wmma(1)
#       kh=2: wait_dscnt 0 -> interleave ds(1, kh=3, st) + wmma(0)
#       kh=3: wait_dscnt 0 -> s_barrier (all waves done reading stage `st`!) ->
#             if SPLIT_CBAR: wave 0 signals cluster barrier BEFORE wmma(1)!
#             wait_tensorcnt 0 (stage `nx` ready) -> s_barrier -> ds(0, kh=0, nx) + wmma(1) -> wait_dscnt 0!
#   Wait: for NST=2, stage `nx` = (st+1)%2 must be issued at the START of `.k{st}` (BEFORE kh=0 WMMAs!),
#   so stage `nx` TDM overlaps ALL 4 kh WMMAs (128 WMMAs = ~2,500 cycles!) of stage `st`!!
if NST == 2 and OVERLAP_CBAR:
    # Hidden cluster barrier + TDM(st)-before-wait_tensorcnt(2) pipeline!
    e(f"    R4_S_CMP_LT_U32 R_IMM(1), {S_NK}")
    e("    R4_S_CBRANCH_SCC0 .pro_no_st1")
    tdm_issue(1, ".pro_no_st1", wait_cbar_only=False)
    prof_add(P_PRO)
    for st in range(2):
        nx = st ^ 1
        e(f".k{st}:")
        prof_mark()
        for kh in range(KH_PER_ST - 1):
            p_w = kh & 1
            p_d = 1 - p_w
            emit_interleaved(p_w, p_d, kh + 1, st)
            e("    R4_S_WAIT_DSCNT 0")
        prof_add(P_KH012)
        last_p = (KH_PER_ST - 1) & 1
        # All 8 waves done reading stage `st`! Sync WG, then Wave 0 signals cbar -3 BEFORE kh=3 first half!
        e("    R4_S_BARRIER")
        prof_add(P_WBAR)
        if MC_A or MC_B:
            e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM(2)")
            e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
            e(f"    R4_S_CBRANCH_SCC0 .ocb_nosig_{st}")
            cbar_signal(f".ocb_nosig_{st}")
        # First half of kh=3 WMMAs (16 WMMAs) hides BOTH TDM(nx) AND cluster barrier (-3)!
        emit_wmma_set(last_p, i_range=range(MI // 2))
        prof_add(P_KH3)
        e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM(1)")
        e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
        e("    R4_S_CBRANCH_SCC0 .last_rem")
        # Wave 0: if ki+2 < NK -> wait cbar -3, issue TDM(st), then wait_tensorcnt 2 (TDM(nx) done, TDM(st) in flight!)
        #         else -> wait_tensorcnt 0!
        e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM(2)")
        e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
        e(f"    R4_S_CBRANCH_SCC0 .ocb_last_{st}")
        tdm_issue(st, f".ocb_after_tdm_{st}", wait_cbar_only=True)
        e("    G1250_S_WAIT_TENSORCNT 2")
        e(f"    R4_S_BRANCH .ocb_wd_{st}")
        e(f".ocb_last_{st}:")
        e("    G1250_S_WAIT_TENSORCNT 0")
        e(f".ocb_wd_{st}:")
        prof_add(P_WT)
        e("    R4_S_BARRIER")
        prof_add(P_WBAR)
        # Overlap stage `nx` kh=0 DS loads with remaining 16 WMMAs of kh=3!
        emit_interleaved(last_p, 0, 0, nx, i_range=range(MI // 2, MI))
        e("    R4_S_WAIT_DSCNT 0")
        prof_add(P_KH3)
        e(f"    R4_S_ADD_CO_U32 {S_KI}, {S_KI}, R_IMM(1)")
    e("    R4_S_BRANCH .k0")
elif NST == 2 and EARLY_TDM:
    # 100% TDM-WMMA overlap!
    # Prologue already loaded stage 0 and waited for it. Now immediately issue stage 1 (if NK > 1) BEFORE .k0!
    # Inside .k{st}:
    #   - TDM(nx) is ALREADY in flight during kh=0,1,2!
    #   - After kh=2's wait_dscnt 0: wait_tensorcnt 0 + s_barrier (nx ready, all waves done reading st!)
    #   - Immediately issue TDM(st) for ki+2 (with cbar -3 on wave 0) BEFORE kh=3 WMMAs!
    #   - Overlap ds_load(0, kh=0, nx) + kh=3 WMMAs with TDM(st)!
    #   - Thus TDM overlaps ALL 4 kh substeps (128 WMMAs = 100% duty cycle)!
    e(f"    R4_S_CMP_LT_U32 R_IMM(1), {S_NK}")
    e("    R4_S_CBRANCH_SCC0 .pro_no_st1")
    tdm_issue(1, ".pro_no_st1", wait_cbar_only=False)
    prof_add(P_PRO)
    for st in range(2):
        nx = st ^ 1
        e(f".k{st}:")
        prof_mark()
        for kh in range(KH_PER_ST - 1):
            p_w = kh & 1
            p_d = 1 - p_w
            emit_interleaved(p_w, p_d, kh + 1, st)
            e("    R4_S_WAIT_DSCNT 0")
        prof_add(P_KH012)
        last_p = (KH_PER_ST - 1) & 1
        e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM(1)")
        e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
        e("    R4_S_CBRANCH_SCC0 .last")
        e("    G1250_S_WAIT_TENSORCNT 0")
        prof_add(P_WT)
        e("    R4_S_BARRIER")
        prof_add(P_WBAR)
        # Issue TDM(st) for ki+2 RIGHT NOW (before kh=3 WMMAs!) so TDM runs during all 4 kh substeps!
        e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM(2)")
        e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
        e(f"    R4_S_CBRANCH_SCC0 .skip_tdm_{st}")
        tdm_issue(st, f".skip_tdm_{st}", wait_cbar_only=False)
        prof_add(P_CTDM)
        # Overlap stage `nx` kh=0 DS loads with stage `st` kh=3 WMMAs (and TDM(st)!)
        emit_interleaved(last_p, 0, 0, nx)
        e("    R4_S_WAIT_DSCNT 0")
        prof_add(P_KH3)
        e(f"    R4_S_ADD_CO_U32 {S_KI}, {S_KI}, R_IMM(1)")
    e("    R4_S_BRANCH .k0")
elif NST == 2:
    # For NST=2 (K=128): stage 0 is in LDS; at start of .k{st}, issue stage `nx` = st^1 (if ki+1 < NK)!
    # Wait: when can stage `st` be overwritten? Only AFTER all WGs in the cluster have finished reading stage `st`!
    # At end of .k{st}, after kh=3's ds_load finishes and s_barrier passes, NO wave in THIS WG reads stage `st` again!
    # So wave 0 can signal cluster_barrier (-3) right after s_barrier (BEFORE kh=3 WMMAs!),
    # and at the start of .k{nx}, wave 0 waits on cluster_barrier (-3) and issues TDM into stage `st`!
    # Let's double-check: in .k0 (ki=0):
    #   - Stage 1 has NEVER been read yet, so cluster_barrier is not needed for ki=0 (or harmless if all WGs signal in prologue).
    #   - If we signal cluster_barrier in prologue for stage 1, then every .k{st} is 100% uniform!
    if SPLIT_CBAR and (MC_A or MC_B):
        # Signal once before loop so .k0's wait_cbar_only matches!
        cbar_signal(".pro_cb")
    for st in range(2):
        nx = st ^ 1
        e(f".k{st}:")
        # Issue next stage `nx` into LDS `nx` (overlaps all 4 kh WMMAs of stage `st`!)
        e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM(1)")
        e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
        e(f"    R4_S_CBRANCH_SCC0 .skip_tdm_{st}")
        tdm_issue(nx, f".skip_tdm_{st}", wait_cbar_only=bool(SPLIT_CBAR))

        # kh = 0..KH_PER_ST-2
        for kh in range(KH_PER_ST - 1):
            p_w = kh & 1
            p_d = 1 - p_w
            emit_interleaved(p_w, p_d, kh + 1, st)
            e("    R4_S_WAIT_DSCNT 0")

        # Now last kh = KH_PER_ST - 1 is in SET[(KH_PER_ST-1)&1] (buffer 1 for K=128/64).
        # All DS loads from stage `st` are COMPLETE (wait_dscnt 0 above)!
        last_p = (KH_PER_ST - 1) & 1
        if SPLIT_KH3 == 1:
            # Run first half of kh=3 WMMAs (i=0,1 -> 16 WMMAs) BEFORE wait_tensorcnt 0!
            # Gives TDM(nx) 112 WMMAs instead of 96 to finish!
            emit_wmma_set(last_p, i_range=range(MI // 2))
            e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM(1)")
            e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
            e("    R4_S_CBRANCH_SCC0 .last_rem")
            e("    G1250_S_WAIT_TENSORCNT 0")
            e("    R4_S_BARRIER")
            if SPLIT_CBAR and (MC_A or MC_B):
                cbar_signal(f".cb_{st}")
            # Overlap stage `nx` kh=0 DS loads (24 loads) with remaining 16 WMMAs (i=2,3) of kh=3!
            emit_interleaved(last_p, 0, 0, nx, i_range=range(MI // 2, MI))
            e("    R4_S_WAIT_DSCNT 0")
            e(f"    R4_S_ADD_CO_U32 {S_KI}, {S_KI}, R_IMM(1)")
        elif SPLIT_KH3 == 2:
            # Run first 3/4 of kh=3 WMMAs (i=0,1,2 -> 24 WMMAs) BEFORE wait_tensorcnt 0!
            emit_wmma_set(last_p, i_range=range(MI - 1))
            e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM(1)")
            e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
            e("    R4_S_CBRANCH_SCC0 .last_rem")
            e("    G1250_S_WAIT_TENSORCNT 0")
            e("    R4_S_BARRIER")
            if SPLIT_CBAR and (MC_A or MC_B):
                cbar_signal(f".cb_{st}")
            emit_interleaved(last_p, 0, 0, nx, i_range=range(MI - 1, MI))
            e("    R4_S_WAIT_DSCNT 0")
            e(f"    R4_S_ADD_CO_U32 {S_KI}, {S_KI}, R_IMM(1)")
        else:
            e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM(1)")
            e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
            e("    R4_S_CBRANCH_SCC0 .last")
            # Wait for stage `nx` TDM to finish + WG barrier (also guarantees all waves finished reading stage `st`!)
            e("    G1250_S_WAIT_TENSORCNT 0")
            e("    R4_S_BARRIER")
            if SPLIT_CBAR and (MC_A or MC_B):
                # Signal cluster barrier NOW (stage `st` is free!), hidden behind the last kh's WMMAs!
                cbar_signal(f".cb_{st}")
            # Overlap stage `nx` kh=0 DS loads with stage `st` last kh WMMAs!
            emit_interleaved(last_p, 0, 0, nx)
            e("    R4_S_WAIT_DSCNT 0")
            e(f"    R4_S_ADD_CO_U32 {S_KI}, {S_KI}, R_IMM(1)")
    e("    R4_S_BRANCH .k0")
elif NST == 3:
    # True 3-stage pipelining (2 TDM stages in flight at all times!) with optional SPLIT_CBAR!
    # Prologue issued stages 0 and 1, waited tensorcnt 2 (stage 0 in LDS, stage 1 in flight, stage 2 FREE!).
    # If SPLIT_CBAR: signal -3 once in prologue so .k0's wait_cbar_only matches, then signal -3 right after
    # R4_S_BARRIER (before kh=3 WMMAs!) so cluster barrier latency is 100% hidden behind kh=3 WMMAs!
    if SPLIT_CBAR and (MC_A or MC_B):
        cbar_signal(".pro_cb3")
    prof_add(P_PRO)
    for st in range(3):
        nx = (st + 1) % 3
        rf = (st + 2) % 3
        e(f".k{st}:")
        prof_mark()
        e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM(2)")
        e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
        e(f"    R4_S_CBRANCH_SCC0 .ni_{st}")
        tdm_issue(rf, f".ni_{st}", wait_cbar_only=bool(SPLIT_CBAR))
        prof_add(P_PRO)  # accumulate TDM issue only into P_PRO? No, keep P_CTDM for cbar, P_PRO for tdm_issue!
        for kh in range(KH_PER_ST - 1):
            p_w = kh & 1
            p_d = 1 - p_w
            emit_interleaved(p_w, p_d, kh + 1, st)
            e("    R4_S_WAIT_DSCNT 0")
        prof_add(P_KH012)
        e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM(1)")
        e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
        e("    R4_S_CBRANCH_SCC0 .last")
        e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM(2)")
        e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
        e(f"    R4_S_CBRANCH_SCC0 .w0_{st}")
        e("    G1250_S_WAIT_TENSORCNT 2")
        e(f"    R4_S_BRANCH .wd_{st}")
        e(f".w0_{st}:")
        e("    G1250_S_WAIT_TENSORCNT 0")
        e(f".wd_{st}:")
        prof_add(P_WT)
        e("    R4_S_BARRIER")
        prof_add(P_WBAR)
        if SPLIT_CBAR and (MC_A or MC_B):
            cbar_signal(f".cb3_{st}")
        emit_interleaved((KH_PER_ST - 1) & 1, 0, 0, nx)
        e("    R4_S_WAIT_DSCNT 0")
        prof_add(P_KH3)
        e(f"    R4_S_ADD_CO_U32 {S_KI}, {S_KI}, R_IMM(1)")
    e("    R4_S_BRANCH .k0")
else:
    # NST = 3 or 4 (e.g. 256x256x64 with 4 stages):
    for st in range(NST):
        nx = (st + 1) % NST
        rf = (st + PRE_STAGES) % NST
        e(f".k{st}:")
        for kh in range(KH_PER_ST - 1):
            p_w = kh & 1
            p_d = 1 - p_w
            emit_interleaved(p_w, p_d, kh + 1, st)
            if kh < KH_PER_ST - 2:
                e("    R4_S_WAIT_DSCNT 0")
        # Last kh DS loads are in flight; wait for stage `nx` TDM + WG barrier before refilling `rf`
        e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM(1)")
        e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
        e("    R4_S_CBRANCH_SCC0 .last")
        # Wait for stage `nx` TDM
        for rem in range(PRE_STAGES - 1, 0, -1):
            e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM({rem + 1})")
            e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
            e(f"    R4_S_CBRANCH_SCC0 .w{rem - 1}_{st}")
            e(f"    G1250_S_WAIT_TENSORCNT {rem * 2}")
            e(f"    R4_S_BRANCH .wd_{st}")
            e(f".w{rem - 1}_{st}:")
        e("    G1250_S_WAIT_TENSORCNT 0")
        e(f".wd_{st}:")
        e("    R4_S_WAIT_DSCNT 0")
        e("    R4_S_BARRIER")
        # Refill stage `rf` (which was last read PRE_STAGES ago)
        e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_KI}, R_IMM({PRE_STAGES})")
        e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_NK}")
        e(f"    R4_S_CBRANCH_SCC0 .ni_{st}")
        tdm_issue(rf, f".ni_{st}", wait_cbar_only=False)
        # Overlap stage `nx` kh=0 DS loads with stage `st` last kh WMMAs!
        emit_interleaved((KH_PER_ST - 1) & 1, 0, 0, nx)
        e("    R4_S_WAIT_DSCNT 0")
        e(f"    R4_S_ADD_CO_U32 {S_KI}, {S_KI}, R_IMM(1)")
    e("    R4_S_BRANCH .k0")

if NST == 2 and (OVERLAP_CBAR or (not EARLY_TDM and SPLIT_KH3 in (1, 2))):
    rem_i = range(MI // 2, MI) if (OVERLAP_CBAR or SPLIT_KH3 == 1) else range(MI - 1, MI)
    e(".last_rem:")
    emit_wmma_set((KH_PER_ST - 1) & 1, i_range=rem_i)
    prof_add(P_KH3)
else:
    e(".last:")
    e("    R4_S_WAIT_DSCNT 0")
    emit_wmma_set((KH_PER_ST - 1) & 1)
    prof_add(P_KH3)

# Epilogue: C[row, col] fp32 (V_ST already precomputed in prologue!)
# If PERSIST_GY > 0: save S_MBLK -> S_MBLK_CUR, check if next tile exists, and IMMEDIATELY prefetch
# next tile's TDM(stage 0) BEFORE our epilogue stores so next tile's TDM overlaps 100% of our epilogue!
if PERSIST_GY > 0:
    e(f"    R4_S_MOV_B32 {S_MBLK_CUR}, {S_MBLK}")
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {PERSIST_GY}")
    e(f"    R4_S_ADD_CO_U32 {S_MBLK}, {S_MBLK}, {S_T0}")
    # Check if cluster base row (mblk - cyi) * MT_M < M (all WGs in cluster must agree!)
    e(f"    R4_S_SUB_CO_U32 {S_T0}, {S_MBLK}, {S_CYI if CLUSTER else 'R_IMM(0)'}")
    e(f"    R4_S_MOV_B32_LIT {S_T1}, {MT_M}")
    e(f"    R4_S_MUL_I32 {S_T0}, {S_T0}, {S_T1}")
    e(f"    R4_S_MOV_B32 {S_HAS_NEXT}, R_IMM(0)")
    e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_M}")
    e("    R4_S_CBRANCH_SCC0 .no_next_pre")
    e(f"    R4_S_MOV_B32 {S_HAS_NEXT}, R_IMM(1)")
    # All waves finished reading LDS (s_wait_dscnt 0 already ran before final WMMAs); barrier so LDS stage 0 is free!
    e("    R4_S_BARRIER")
    # Update X desc for next S_MBLK, reset W desc to S_WBASE, restore S_T1 = ROWB, issue TDM(stage 0)!
    emit_x_desc()
    e(f"    R4_S_MOV_B32 {S_BD0 + 2}, {S_WBASE_LO}")
    e(f"    R4_S_MOV_B32 {S_BD0 + 3}, {S_WBASE_HI}")
    e(f"    R4_S_MOV_B32_LIT {S_T1}, {ROWB}")
    tdm_issue(0, ".no_next_pre", wait_cbar_only=False)
    e(".no_next_pre:")

S_LR, S_EX, S_SV = 59, 63, 64
e(WAIT_VA_VDST0)
mblk_epi = S_MBLK_CUR if PERSIST_GY > 0 else S_MBLK
e(f"    R4_S_MOV_B32_LIT {S_T0}, {WR}")
e(f"    R4_S_MUL_I32 {S_LR}, {S_WM}, {S_T0}")
e(f"    R4_S_MOV_B32_LIT {S_T0}, {MT_M}")
e(f"    R4_S_MUL_I32 {S_T0}, {mblk_epi}, {S_T0}")
e(f"    R4_S_ADD_CO_U32 {S_LR}, {S_LR}, {S_T0}")


def emit_gstore_b32(vaddr, vdata, saddr, offset):
    if NT_C:
        dw0 = 0xEE068000 | (saddr & 0x7F)
        dw1 = 0x00100000 | ((vdata & 0xFF) << 23)
        dw2 = (vaddr & 0xFF) | ((offset & 0xFFFFFF) << 8)
        e(f"    dd 0x{dw0:08x}, 0x{dw1:08x}, 0x{dw2:08x}   ; global_store_b32 th:TH_STORE_NT")
    else:
        e(f"    R4_GLOBAL_STORE_B32 {vaddr}, {vdata}, {saddr}, {offset}")


e(f"    R4_S_MOV_B32 {S_SV}, S_EXEC_LO")
if FAST_EPI:
    # Fast path when entire wave's rows [S_LR, S_LR + WR) are in-bounds (S_LR + WR <= M)
    e(f"    R4_S_MOV_B32_LIT {S_T0}, {WR}")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_LR}, {S_T0}")
    e(f"    R4_S_CMP_LT_U32 {S_M}, {S_T0}")
    e("    R4_S_CBRANCH_SCC1 .epi_slow")
    # S_T1 = row_stride_bytes = S_N << 2
    e(f"    R4_S_LSHL_B32 {S_T1}, {S_N}, R_IMM(2)")
    # s[60:61] = C + S_LR * row_stride_bytes (64-bit!)
    e(f"    R4_S_MUL_I32 {S_T0}, {S_LR}, {S_T1}")
    e(f"    G1250_S_MUL_HI_U32 58, {S_LR}, {S_T1}")
    e(f"    R4_S_ADD_CO_U32 60, {S_C}, {S_T0}")
    e(f"    R4_S_ADD_CO_CI_U32 61, {S_C + 1}, 58")
    # s62 = 9 * row_stride_bytes (jump from v=7 of i to v=0 of i+1 is 16 - 7 = 9 rows!)
    e(f"    R4_S_LSHL_B32 62, {S_T1}, R_IMM(3)")
    e(f"    R4_S_ADD_CO_U32 62, 62, {S_T1}")
    msb(0x04)  # src1 (vdata) in bank 1 (v256..v511) for ENTIRE store loop!
    for i in range(MI):
        for v in range(8):
            for j in range(NJ):
                r = acc_reg(i, j) + v
                emit_gstore_b32(V_ST, r & 255, 60, 64 * j)
            if v < 7:
                e(f"    R4_S_ADD_CO_U32 60, 60, {S_T1}")
                e("    R4_S_ADD_CO_CI_U32 61, 61, R_IMM(0)")
            elif i < MI - 1:
                e("    R4_S_ADD_CO_U32 60, 60, 62")
                e("    R4_S_ADD_CO_CI_U32 61, 61, R_IMM(0)")
    msb(0)
    e("    R4_S_BRANCH .epi_done")
    e(".epi_slow:")
for i in range(MI):
    for v in range(8):
        r0 = 16 * i + v
        e(f"    R4_S_MOV_B32_LIT {S_T0}, {r0}")
        e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_LR}, {S_T0}")
        e(f"    R4_S_MOV_B32 {S_EX}, R_IMM(0)")
        e(f"    R4_S_CMP_LT_U32 {S_T0}, {S_M}")
        e(f"    R4_S_CBRANCH_SCC0 .ex_{i}_{v}")
        e(f"    R4_S_MOV_B32_LIT {S_EX}, 0xFFFF")
        e(f"    R4_S_ADD_CO_U32 {S_T1}, {S_T0}, R_IMM(8)")
        e(f"    R4_S_CMP_LT_U32 {S_T1}, {S_M}")
        e(f"    R4_S_CBRANCH_SCC0 .ex_{i}_{v}")
        e(f"    R4_S_MOV_B32_LIT {S_EX}, 0xFFFFFFFF")
        e(f".ex_{i}_{v}:")
        e(f"    R4_S_MOV_B32 S_EXEC_LO, {S_EX}")
        e(f"    R4_S_MUL_I32 {S_T0}, {S_T0}, {S_N}")
        e(f"    R4_S_LSHL_B32 {S_T0}, {S_T0}, R_IMM(2)")
        e(f"    R4_S_ADD_CO_U32 60, {S_C}, {S_T0}")
        e(f"    R4_S_ADD_CO_CI_U32 61, {S_C + 1}, R_IMM(0)")
        msb(0x04)  # src1 (vdata) in bank 1 (v256..v511)!
        for j in range(NJ):
            r = acc_reg(i, j) + v
            emit_gstore_b32(V_ST, r & 255, 60, 64 * j)
        msb(0)
e(".epi_done:")
e(f"    R4_S_MOV_B32 S_EXEC_LO, {S_SV}")
if not (PERSIST_GY > 0 and NO_MID_WAITSTORE):
    e("    R4_S_WAIT_STORECNT 0")
if PERSIST_GY > 0:
    e(f"    R4_S_CMP_EQ_U32 {S_HAS_NEXT}, R_IMM(0)")
    e("    R4_S_CBRANCH_SCC1 .persist_done")
    # Zero accumulators in bank 1 while next tile's TDM(stage 0) finishes!
    msb(0x40)
    for r in range(ACC, ACC + NACC):
        e(f"    R4_V_MOV_B32_E32 {r & 255}, R_IMM(0)")
    msb(0)
    e(f"    R4_S_MOV_B32_LIT {S_T1}, {ROWB}")
    e("    R4_S_BRANCH .persist_loop")
    e(".persist_done:")
    if NO_MID_WAITSTORE:
        e("    R4_S_WAIT_STORECNT 0")
if PROF_CYC:
    prof_add(P_EPI)
    # Wave 0 lane 0 of every WG writes 8 u32 cycle counters to C + M*N*4 + (mblk * 64 + tile) * 32
    e(f"    R4_S_CMP_EQ_U32 {S_WAVE}, R_IMM(0)")
    e("    R4_S_CBRANCH_SCC0 .prof_done")
    rd_cyc(P_CUR)
    e(f"    R4_S_SUB_CO_U32 {P_TOT}, {P_CUR}, {P_T0}")
    # base = C + M * N * 4 (64-bit)
    e(f"    R4_S_MUL_I32 {S_T0}, {S_M}, {S_N}")
    e(f"    G1250_S_MUL_HI_U32 58, {S_M}, {S_N}")
    e("    R4_S_LSHL_B32 59, 58, R_IMM(2)")
    e(f"    R4_S_LSHR_B32 {S_T1}, {S_T0}, R_IMM(30)")
    e(f"    R4_S_OR_B32 59, 59, {S_T1}")
    e(f"    R4_S_LSHL_B32 {S_T0}, {S_T0}, R_IMM(2)")
    e(f"    R4_S_ADD_CO_U32 60, {S_C}, {S_T0}")
    e(f"    R4_S_ADD_CO_CI_U32 61, {S_C + 1}, 59")
    e(f"    R4_S_LSHL_B32 {S_T0}, {S_MBLK}, R_IMM(6)")
    e(f"    R4_S_ADD_CO_U32 {S_T0}, {S_T0}, {S_TILE}")
    e(f"    R4_S_LSHL_B32 {S_T0}, {S_T0}, R_IMM(5)")  # * 32 bytes
    e(f"    R4_S_ADD_CO_U32 60, 60, {S_T0}")
    e("    R4_S_ADD_CO_CI_U32 61, 61, R_IMM(0)")
    e("    R4_S_MOV_B32 S_EXEC_LO, R_IMM(1)")  # lane 0 only
    e(f"    R4_V_MOV_B32_E32 {V_ST}, R_IMM(0)")
    for idx, sr in enumerate((P_PRO, P_KH012, P_WT, P_WBAR, P_CTDM, P_KH3, P_EPI, P_TOT)):
        e(f"    R4_V_MOV_B32_E32 {V_T0}, {sr}")
        e(WAIT_VA_VDST0)
        e(f"    R4_GLOBAL_STORE_B32 {V_ST}, {V_T0}, 60, {idx * 4}")
    e("    R4_S_WAIT_STORECNT 0")
    e(".prof_done:")
e("    R4_S_ENDPGM")
e("    times 4096 dd 0xBF800000")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / f"{NAME}.asm").write_text("\n".join(out) + "\n")
print(f"{NAME}: MT={MT_M}x{MT_N}x{MT_K} NST={NST} NWAVES={NWAVES} C={CX}x{CY} MC={MC_A}{MC_B} NT_B={NT_B} LDS={LDS}")
