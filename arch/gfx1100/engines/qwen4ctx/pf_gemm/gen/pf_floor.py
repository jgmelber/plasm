#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""pf_floor.py - bytes, FLOPs, memory and compute floors of every prefill GEMM at C = 64/128/256/512, the
expected fraction of floor from the generated code's instruction mix, and the GEMM-only prefill tok/s.

Reference model (gfx1100, RX 7900 XTX): 960 GB/s GDDR6; 96 CUs x 2 SIMD32; WMMA 16x16x16 f16/bf16/iu8 =
512 FLOP/clk/CU (GPUOpen "How to accelerate AI applications on RDNA 3 using WMMA": FP16, BF16 and IU8 all
512 FLOPS/clock/CU on RX 7900 XTX; one WMMA = 32 clocks of a SIMD), 2.5 GHz -> 122.9 TFLOP/s;
VALU f32 FMA 96 x 2 x 32 x 2 FLOP x 2.5 GHz = 30.7 TFLOP/s (no dual issue).
Model: Plasm's in-memory formats for Unsloth UD-Q4_K_M rev 3260a77d (gguf_qwen4.asm repack).
Efficiency model for compute-bound iu8/bf16 kernels: one SIMD issues WMMA (32 clk) and VALU (1 clk) serially;
LDS and VMEM latency hidden by the 3-7 waves per SIMD; eff = 32*nWMMA / (32*nWMMA + nVALU + nSALU/2)
counted in the generated chunk body (nT = TM version). Memory-bound kernels: 85% of reference bandwidth.
Attention, GDN, norms, HC mixes and the LM head are excluded."""

import json
import os
import re
import sys
from pathlib import Path

BW = 960e9
WMMA_PEAK = 96 * 512 * 2.5e9
VALU_PEAK = 96 * 2 * 32 * 2 * 2.5e9
MEM_EFF = 0.85
BYTES = {
    "Q4_0": 18 / 32,
    "Q8_0": 34 / 32,
    "Q4_K": 144 / 256,
    "Q5_K": 176 / 256,
    "Q6_K": 210 / 256,
    "IQ4_XS": 136 / 256,
    "BF16": 2.0,
    "F32": 4.0,
}
QSA = [il for il in range(40) if il % 4 == 3]
EXP = {
    **{il: ("IQ4_XS", "Q5_K") for il in range(8)},
    **{il: ("Q4_K", "Q5_K") for il in range(8, 32)},
    **{il: ("Q5_K", "Q6_K") for il in range(32, 40)},
}


def mix(src, name, TM):
    """Instruction mix of the nT = TM chunk version (first body) of a generated kernel."""
    t = Path(os.path.join(src, name + ".s")).read_text().split("\n")
    lab = None
    for i, l in enumerate(t):
        if re.match(r"^\.L_%s_nt%d_\d+:" % (re.escape(name), TM), l):
            lab = i
            break
    if lab is None:  # bf16: k-loop body
        for i, l in enumerate(t):
            if re.match(r"^\.L_%s_kloop\d+:" % re.escape(name), l):
                lab = i
                break
    c = {"wmma": 0, "valu": 0, "salu": 0, "ds": 0, "vmem": 0}
    for l in t[lab + 1 :]:
        s = l.strip()
        if s.startswith("s_branch") or re.match(r"^\.L_.*_ce\d+:", s):
            break
        if s.startswith("v_wmma"):
            c["wmma"] += 1
        elif s.startswith("v_"):
            c["valu"] += 1
        elif s.startswith("s_"):
            c["salu"] += 1
        elif s.startswith("ds_"):
            c["ds"] += 1
        elif s.startswith("global_"):
            c["vmem"] += 1
    c["eff"] = 32 * c["wmma"] / (32 * c["wmma"] + c["valu"] + c["salu"] / 2) if c["wmma"] else 0
    return c


def gemms(C):
    """(kernel, count per chunk, bytes, flops, kind) for the 40 trunk layers at chunk C."""
    out = []
    xq = lambda K: C * K * 40 / 32  # Q8_1 activations
    for il in range(40):
        if il in QSA:
            out.append(
                ("pf_gemm_qsa_in", 1, 9216 * 2048 * BYTES["Q4_0"] + xq(2048) + C * 9216 * 4, 2 * C * 9216 * 2048, "iu8")
            )
            out.append(
                ("pf_gemm_bf16_indexer", 1, 640 * 2048 * 2 + C * 2048 * 4 + C * 640 * 4, 2 * C * 640 * 2048, "bf16")
            )
        else:
            out.append(
                (
                    "pf_gemm_gdn_in",
                    1,
                    (12288 * BYTES["Q4_0"] + 64 * BYTES["Q8_0"]) * 2048 + xq(2048) + C * 12352 * 4,
                    2 * C * 12352 * 2048,
                    "iu8",
                )
            )
        out.append(
            ("pf_gemm_out", 1, 2048 * 4096 * BYTES["Q4_0"] + xq(4096) + C * 2048 * 4, 2 * C * 2048 * 4096, "iu8")
        )
        out.append(("pf_gemm_hc_dn", 2, 260 * 8192 * BYTES["Q8_0"] + xq(8192) + C * 260 * 4, 2 * C * 260 * 8192, "iu8"))
        out.append(("pf_gemm_hc_up", 2, 8192 * 256 * BYTES["Q8_0"] + xq(256) + C * 8192 * 4, 2 * C * 8192 * 256, "iu8"))
        out.append(
            ("pf_gemm_shexp_gu", 1, 1024 * 2048 * BYTES["Q4_0"] + xq(2048) + xq(512), 2 * C * 1024 * 2048, "iu8")
        )
        out.append(
            ("pf_gemm_shexp_dn", 1, 2048 * 512 * BYTES["Q4_0"] + xq(512) + C * 2048 * 4, 2 * C * 2048 * 512, "iu8")
        )
        out.append(("pf_gemm_bf16_router", 1, 256 * 2048 * 2 + C * 2048 * 4 + C * 256 * 4, 2 * C * 256 * 2048, "bf16"))
        out.append(("pf_gemm_dot_f32_k2048", 1, 2048 * 4 + C * 2048 * 4, 2 * C * 2048, "valu"))
        touched = 1 - (1 - 8 / 256) ** C
        gu, dn = EXP[il]
        tag = gu.lower().replace("_", "")
        out.append(("pf_gemm_moe_group", 1, C * 8 * 8 * 3, 0, "mem"))
        out.append(
            (
                "pf_gemm_moe_gu_" + tag,
                1,
                touched * 256 * 1024 * 2048 * BYTES[gu] + xq(2048) + C * 8 * 512 * 40 / 32,
                2 * C * 8 * 1024 * 2048,
                "moe",
            )
        )
        out.append(
            (
                "pf_gemm_moe_dn_" + dn.lower().replace("_", ""),
                1,
                touched * 256 * 2048 * 512 * BYTES[dn] + C * 8 * 512 * 40 / 32 + C * 8 * 2048 * 4,
                2 * C * 8 * 2048 * 512,
                "moe",
            )
        )
        out.append(("pf_gemm_moe_combine", 1, C * 8 * 2048 * 4 + C * 2048 * 4, 0, "mem"))
        if il == 1:
            out.append(
                ("pf_gemm_bf16_ple", 1, 10240 * 2048 * 2 + C * 2048 * 4 + C * 10240 * 4, 2 * C * 10240 * 2048, "bf16")
            )
    return out


def main(src):
    man = json.loads(Path(os.path.join(src, "pf_manifest.json")).read_text())
    print(__doc__.split("\n")[0])
    print("\nInstruction mix of each compute kernel (per wave, one chunk, nT = TM version):")
    mixes = {}
    for name in sorted(man):
        cfg = man[name].get("cfg") or {}
        if not name.endswith("_c512") or not ("TM" in cfg or name.startswith("pf_gemm_bf16")):
            continue
        base = name[:-5]
        m = mix(src, name, cfg.get("TM", 2))
        mixes[base] = m
        print(
            "  %-24s WMMA %4d VALU %5d SALU %4d DS %4d VMEM %3d -> WMMA-issue efficiency %.0f%%"
            % (base, m["wmma"], m["valu"], m["salu"], m["ds"], m["vmem"], 100 * m["eff"])
        )
    res = {}
    for C in (64, 128, 256, 512):
        rows = {}
        for k, cnt, by, fl, kind in gemms(C):
            r = rows.setdefault(k, [0, 0.0, 0.0, kind])
            r[0] += cnt
            r[1] += cnt * by
            r[2] += cnt * fl
        print("\nC = %d (40 trunk layers per chunk; attention, GDN, norms, HC mixes excluded)" % C)
        print(
            "  %-20s %5s %9s %9s %9s %9s %6s %6s %9s"
            % ("kernel", "calls", "GB", "GFLOP", "mem ms", "cmp ms", "bound", "eff%", "exp ms")
        )
        tot_floor = tot_exp = 0.0
        for k, (cnt, by, fl, kind) in sorted(rows.items(), key=lambda x: -x[1][1]):
            mem = by / BW * 1e3
            cmp_ = fl / (VALU_PEAK if kind == "valu" else WMMA_PEAK) * 1e3
            bound = "mem" if mem >= cmp_ else "cmp"
            if bound == "mem":
                eff = MEM_EFF
            else:
                eff = mixes.get(k, {}).get("eff", 0.5) or 0.5
            fl_ms = max(mem, cmp_)
            exp_ms = fl_ms / eff
            tot_floor += fl_ms
            tot_exp += exp_ms
            print(
                "  %-20s %5d %9.3f %9.1f %9.2f %9.2f %6s %6.0f %9.2f"
                % (k, cnt, by / 1e9, fl / 1e9, mem, cmp_, bound, 100 * eff, exp_ms)
            )
        print(
            "  total: floor %.1f ms -> %.0f tok/s; expected %.1f ms -> %.0f tok/s (GEMMs only)"
            % (tot_floor, C / tot_floor * 1e3, tot_exp, C / tot_exp * 1e3)
        )
        res[C] = (tot_floor, tot_exp)
    return res


if __name__ == "__main__":
    main(sys.argv[1])
