# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gfx1250 probes for kernarg preload, workgroup clusters and TDM multicast (emits plasm .asm files).

  python3 gen_probes.py <outdir>     then nasm each <outdir>/*.asm (see Makefile), run with run_probes.py

k_preload16    preload 16 kernarg dwords: stores s2..s19 and ttmp9 (out pointer from s_load, not preload)
k_preload0     same code without preload (control: what s2.. hold then)
k_cluster_ids  every workgroup stores ttmp9, ttmp7, ttmp6, ttmp8 at out[wg * 8]
k_cbar_w1      cluster barrier, 1 wave: cluster member 0 sleeps, sets flag[cluster], signals; the others
               signal, wait, read the flag (SCOPE_SYS) -> res[wg]
k_cbar_w2      same with 2 waves: wave 1 waits on the cluster barrier without signalling -> res[grid + wg]
k_mc_tdm       TDM 32 x 128 B into LDS 0 (mode 0: own tile, no mask; 1: the cluster's tile, mask = whole
               cluster; 2: the cluster row's tile, mask = cluster row), wait tensorcnt, copy LDS -> out[wg]
"""

import sys
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
TTMP6, TTMP7, TTMP8, TTMP9 = 114, 115, 116, 117
# ttmp6 is written by the CP only for clustered dispatches; in a plain dispatch it holds whatever an earlier wave
# left there (stale cluster fields sent wg ids out of range and hung the GPU twice). Kernels read a copy, S_T6,
# that is ttmp6 when the dispatch is clustered and 0 otherwise.
S_T6 = 100


def t6_select(flag_sreg=None):
    """S_T6 = flag ? ttmp6 : 0 (no flag: the kernel is only ever dispatched clustered)."""
    L = [f"    R4_S_MOV_B32 {S_T6}, {TTMP6}"]
    if flag_sreg is not None:
        L += [f"    R4_S_CMP_EQ_U32 {flag_sreg}, R_IMM(0)", f"    G1250_S_CSELECT_B32 {S_T6}, R_IMM(0), {S_T6}"]
    return L


WAIT_VA = "    G1250_S_WAIT_ALU 0x0f9f   ; va_vdst(0)"
WAIT_VSRC = "    G1250_S_WAIT_ALU 0xff83   ; vm_vsrc(0)"
SCOPE_SYS = 6  # VGLOBAL flags: scope[2:1] = 3


def desc(lds, kargs, user_sgprs, preload, vgprs=32):
    rsrc1 = 0xE00F0000 | ((vgprs - 1) // 16)
    rsrc2 = (user_sgprs << 1) | 0x380  # TGID x/y/z
    return [
        "bits 64",
        '%include "gfx1250_ext.inc"',
        f"    dd {lds}, 0, {kargs}, 0",
        "    dq 256",
        "    times 20 db 0",
        "    dd 0x00000010   ; compute_pgm_rsrc3",
        f"    dd 0x{rsrc1:08x}   ; compute_pgm_rsrc1",
        f"    dd 0x{rsrc2:08x}   ; compute_pgm_rsrc2: user SGPRs {user_sgprs}",
        "    dw 0x0408   ; kernarg segment ptr, wave32",
        f"    dw 0x{preload:04x}   ; kernarg_preload: length {preload & 0x7F} dwords, offset {preload >> 7}",
        "    dd 0",
        "    times (256 - 64) db 0",
    ]


def tail():
    return ["    R4_S_WAIT_STORECNT 0", "    R4_S_ENDPGM", "    times 1024 dd 0xBF800000   ; s_nop: prefetch pad"]


def wg_xy(dx, dy, tmp):
    """Workgroup id. With clusters ttmp9 / ttmp7[15:0] hold the cluster id and ttmp6 the place in the cluster:
    x = ttmp9 * (ttmp6[15:12] + 1) + ttmp6[3:0], y = ttmp7[15:0] * (ttmp6[19:16] + 1) + ttmp6[7:4]; without
    clusters ttmp6 = 0 and this is ttmp9 / ttmp7."""
    return [
        f"    G1250_S_BFE_U32 {tmp}, {S_T6}, 255, 0x4000c",
        f"    R4_S_ADD_CO_U32 {tmp}, {tmp}, R_IMM(1)",
        f"    R4_S_MUL_I32 {dx}, {TTMP9}, {tmp}",
        f"    G1250_S_BFE_U32 {tmp}, {S_T6}, 255, 0x40000",
        f"    R4_S_ADD_CO_U32 {dx}, {dx}, {tmp}",
        f"    G1250_S_BFE_U32 {tmp}, {S_T6}, 255, 0x40010",
        f"    R4_S_ADD_CO_U32 {tmp}, {tmp}, R_IMM(1)",
        f"    G1250_S_BFE_U32 {dy}, {TTMP7}, 255, 0x100000",
        f"    R4_S_MUL_I32 {dy}, {dy}, {tmp}",
        f"    G1250_S_BFE_U32 {tmp}, {S_T6}, 255, 0x40004",
        f"    R4_S_ADD_CO_U32 {dy}, {dy}, {tmp}",
    ]


def wg_linear(dst, gx_sreg, tmp):
    """dst = wg_y * gx + wg_x (uses tmp, tmp + 1)"""
    return wg_xy(dst, tmp + 1, tmp) + [
        f"    R4_S_MUL_I32 {tmp + 1}, {tmp + 1}, {gx_sreg}",
        f"    R4_S_ADD_CO_U32 {dst}, {dst}, {tmp + 1}",
    ]


def preload_probe(n):
    L = desc(0, 64, 2 + n, n)
    regs = list(range(2, 20)) + [TTMP9]
    L += ["    G1250_S_LOAD_B64 40, 0, 0   ; out pointer from memory", "    R4_S_WAIT_KMCNT 0"]
    L += ["    R4_S_MOV_B32 S_EXEC_LO, R_IMM(1)", "    R4_V_MOV_B32_E32 0, R_IMM(0)"]
    for i, r in enumerate(regs):
        L.append(f"    R4_V_MOV_B32_E32 {1 + i}, {r}")
    L.append(WAIT_VA)
    for i in range(len(regs)):
        L.append(f"    G1250_GLOBAL_STORE_B32 0, {1 + i}, 40, {4 * i}")
    return L + tail()


def cluster_ids():
    # kargs: +0 out, +8 gx, +12 clustered
    L = desc(0, 16, 2, 0)
    L += ["    G1250_S_LOAD_B64 40, 0, 0", "    G1250_S_LOAD_B64 42, 0, 8", "    R4_S_WAIT_KMCNT 0"]
    L += t6_select(43)
    L += wg_linear(43, 42, 44)  # uses s44, s45
    L += [
        "    R4_S_LSHL_B32 43, 43, R_IMM(5)",
        "    R4_S_ADD_CO_U32 40, 40, 43",
        "    R4_S_ADD_CO_CI_U32 41, 41, R_IMM(0)",
    ]
    L += ["    R4_S_MOV_B32 S_EXEC_LO, R_IMM(1)", "    R4_V_MOV_B32_E32 0, R_IMM(0)"]
    regs = [TTMP9, TTMP7, TTMP6, TTMP8]
    for i, r in enumerate(regs):
        L.append(f"    R4_V_MOV_B32_E32 {1 + i}, {r}")
    L.append(WAIT_VA)
    for i in range(len(regs)):
        L.append(f"    G1250_GLOBAL_STORE_B32 0, {1 + i}, 40, {4 * i}")
    return L + tail()


def cbar(waves):
    # kargs: +0 flags (u32 a cluster), +8 res (u32 a wg, [waves][grid]), +16 gx, +20 log2(cluster size x)
    L = desc(0, 24, 2, 0)
    L += ["    G1250_S_LOAD_B128 40, 0, 0", "    G1250_S_LOAD_B64 44, 0, 16", "    R4_S_WAIT_KMCNT 0"]
    L += t6_select()
    L += wg_linear(46, 44, 50)
    L += [
        f"    R4_S_LSHL_B32 47, {TTMP9}, R_IMM(2)   ; cluster index (1D clusters along x) = ttmp9",
        "    R4_S_ADD_CO_U32 40, 40, 47",
        "    R4_S_ADD_CO_CI_U32 41, 41, R_IMM(0)   ; s[40:41] = &flag[cluster]",
        "    R4_S_LSHL_B32 47, 46, R_IMM(2)",
        "    R4_S_ADD_CO_U32 42, 42, 47",
        "    R4_S_ADD_CO_CI_U32 43, 43, R_IMM(0)   ; s[42:43] = &res[wg]",
        "    R4_S_MOV_B32 S_EXEC_LO, R_IMM(1)",
        "    R4_V_MOV_B32_E32 0, R_IMM(0)",
        "    R4_V_MOV_B32_E32 1, R_IMM(1)",
        WAIT_VA,
        f"    G1250_S_BFE_U32 48, {TTMP8}, 255, 0x50019   ; ttmp8[29:25] = wave id in the workgroup",
    ]
    if waves == 2:
        L += ["    R4_S_CMP_EQ_U32 48, R_IMM(0)", "    R4_S_CBRANCH_SCC0 .wave1"]
    L += [
        f"    G1250_S_BFE_U32 49, {S_T6}, 255, 0x40000   ; cluster workgroup id x",
        "    R4_S_CMP_EQ_U32 49, R_IMM(0)",
        "    R4_S_CBRANCH_SCC0 .member",
        "    R4_S_MOV_B32_LIT 50, 400",
        ".sleep:",
        "    G1250_ENC_SOPP 0x3, 127   ; s_sleep 127 (~8K clocks)",
        "    R4_S_SUB_CO_U32 50, 50, R_IMM(1)",
        "    R4_S_CMP_EQ_U32 50, R_IMM(0)",
        "    R4_S_CBRANCH_SCC0 .sleep",
        f"    G1250_GLOBAL_STORE_B32 0, 1, 40, 0, {SCOPE_SYS}",
        "    R4_S_WAIT_STORECNT 0",
        ".member:",
        "    G1250_S_BARRIER_SIGNAL 0xC3   ; s_barrier_signal -3 (cluster)",
        "    G1250_S_BARRIER_WAIT 0xfffd   ; s_barrier_wait -3",
        f"    G1250_GLOBAL_LOAD_B32 2, 0, 40, 0, {SCOPE_SYS}",
        "    R4_S_WAIT_LOADCNT 0",
        "    G1250_GLOBAL_STORE_B32 0, 2, 42, 0",
        "    R4_S_BRANCH .done",
    ]
    if waves == 2:
        L += [
            ".wave1:",
            "    G1250_S_BARRIER_WAIT 0xfffd   ; s_barrier_wait -3 without signalling",
            f"    G1250_GLOBAL_LOAD_B32 2, 0, 40, 0, {SCOPE_SYS}",
            "    R4_S_WAIT_LOADCNT 0",
            "    R4_S_LSHL_B32 47, 44, R_IMM(2)   ; second half of res: + grid * 4 (1D grid)",
            "    R4_S_ADD_CO_U32 42, 42, 47",
            "    R4_S_ADD_CO_CI_U32 43, 43, R_IMM(0)",
            "    G1250_GLOBAL_STORE_B32 0, 2, 42, 0",
        ]
    L += [".done:"]
    return L + tail()


ROWS, ROWB = 32, 128
TILE = ROWS * ROWB


def mc_tdm():
    # kargs: +0 src, +8 out, +16 mode, +20 gx, +24 log2 cx, +28 log2 cy
    L = desc(TILE, 32, 2, 0, vgprs=48)
    L += ["    G1250_S_LOAD_B128 40, 0, 0", "    G1250_S_LOAD_B128 44, 0, 16", "    R4_S_WAIT_KMCNT 0"]
    L += t6_select(44)  # mode 0 is a plain dispatch
    # s44 mode, s45 gx, s46 log2cx, s47 log2cy
    L += wg_linear(48, 45, 72)  # s48 = wg linear
    L += [
        f"    G1250_S_BFE_U32 50, {S_T6}, 255, 0x40000   ; cluster x",
        f"    G1250_S_BFE_U32 51, {S_T6}, 255, 0x40004   ; cluster y",
        f"    G1250_S_BFE_U32 52, {S_T6}, 255, 0x4000c   ; cluster max x",
        "    R4_S_ADD_CO_U32 52, 52, R_IMM(1)            ; cx",
        f"    G1250_S_BFE_U32 53, {S_T6}, 255, 0x40010   ; cluster max y",
        "    R4_S_ADD_CO_U32 53, 53, R_IMM(1)            ; cy",
        # cluster index cl = ttmp9 + ttmp7[15:0] * (gx >> l2cx)
        f"    R4_S_MOV_B32 54, {TTMP9}",
        f"    G1250_S_BFE_U32 55, {TTMP7}, 255, 0x100000",
        "    R4_S_LSHR_B32 56, 45, 46",
        "    R4_S_MUL_I32 55, 55, 56",
        "    R4_S_ADD_CO_U32 54, 54, 55                  ; cl",
        "    R4_S_MOV_B32 57, R_IMM(0)                   ; mask",
        "    R4_S_MOV_B32 58, 48                         ; tile index: mode 0 -> wg",
        "    R4_S_CMP_EQ_U32 44, R_IMM(0)",
        "    R4_S_CBRANCH_SCC1 .mask_done",
        "    R4_S_MOV_B32 58, 54                         ; mode 1 -> cl",
        "    R4_S_MUL_I32 59, 52, 53",
        "    R4_S_LSHL_B32 57, R_IMM(1), 59",
        "    R4_S_SUB_CO_U32 57, 57, R_IMM(1)            ; whole cluster",
        "    R4_S_CMP_EQ_U32 44, R_IMM(1)",
        "    R4_S_CBRANCH_SCC1 .mask_done",
        "    R4_S_MUL_I32 58, 54, 53",
        "    R4_S_ADD_CO_U32 58, 58, 51                  ; mode 2 -> cl * cy + y",
        "    R4_S_LSHL_B32 57, R_IMM(1), 52",
        "    R4_S_SUB_CO_U32 57, 57, R_IMM(1)",
        "    R4_S_MUL_I32 59, 51, 52",
        "    R4_S_LSHL_B32 57, 57, 59                    ; row y of the cluster",
        ".mask_done:",
        # D0 s[60:63], D1 s[64:71]
        "    R4_S_MOV_B32 60, R_IMM(1)",
        "    R4_S_MOV_B32 61, R_IMM(0)",
        f"    R4_S_MOV_B32_LIT 59, {TILE}",
        "    R4_S_MUL_I32 59, 58, 59",
        "    R4_S_ADD_CO_U32 62, 40, 59",
        "    R4_S_ADD_CO_CI_U32 63, 41, R_IMM(0)",
        "    R4_S_MOV_B32_LIT 59, 0x01FFFFFF",
        "    R4_S_AND_B32 63, 63, 59",
        "    R4_S_MOV_B32_LIT 59, 0x80000000",
        "    R4_S_OR_B32 63, 63, 59",
        "    R4_S_MOV_B32 64, 57                         ; mask | u8 data, no pad",
        f"    R4_S_MOV_B32_LIT 65, {ROWB << 16}",
        f"    R4_S_MOV_B32_LIT 66, {ROWS << 16}",
        f"    R4_S_MOV_B32_LIT 67, {ROWB << 16}",
        f"    R4_S_MOV_B32 68, R_IMM({ROWS})",
        f"    R4_S_MOV_B32_LIT 69, {ROWB}",
        "    R4_S_MOV_B32 70, R_IMM(0)",
        "    R4_S_MOV_B32 71, R_IMM(0)",
        "    R4_S_CMP_EQ_U32 44, R_IMM(0)",
        "    R4_S_CBRANCH_SCC1 .issue",
        "    G1250_S_BARRIER_SIGNAL 0xC3",
        "    G1250_S_BARRIER_WAIT 0xfffd",
        ".issue:",
        "    G1250_TENSOR_LOAD_TO_LDS 60, 64",
        "    G1250_S_WAIT_TENSORCNT 0",
        # out + wg * TILE
        f"    R4_S_MOV_B32_LIT 59, {TILE}",
        "    R4_S_MUL_I32 59, 48, 59",
        "    R4_S_ADD_CO_U32 42, 42, 59",
        "    R4_S_ADD_CO_CI_U32 43, 43, R_IMM(0)",
        "    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0         ; lane * 16",
        WAIT_VA,
    ]
    for it in range(TILE // 512):
        L.append(f"    R4_DS_LOAD_B128 {4 + 4 * it}, 1, {it * 512}")
    L.append("    R4_S_WAIT_DSCNT 0")
    for it in range(TILE // 512):
        L.append(f"    G1250_GLOBAL_STORE_B128 1, {4 + 4 * it}, 42, {it * 512}")
    if True:  # keep the cluster alive until every peer's multicast into our LDS has landed
        L += [
            "    R4_S_CMP_EQ_U32 44, R_IMM(0)",
            "    R4_S_CBRANCH_SCC1 .end",
            "    G1250_S_BARRIER_SIGNAL 0xC3",
            "    G1250_S_BARRIER_WAIT 0xfffd",
            ".end:",
        ]
    return L + tail()


KERNELS = {
    "k_preload16": preload_probe(16),
    "k_preload0": preload_probe(0),
    "k_cluster_ids": cluster_ids(),
    "k_cbar_w1": cbar(1),
    "k_cbar_w2": cbar(2),
    "k_mc_tdm": mc_tdm(),
}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, lines in KERNELS.items():
        (OUT / f"{name}.asm").write_text(f"; {name}.asm - generated by gen_probes.py\n" + "\n".join(lines) + "\n")
    print(" ".join(KERNELS))
