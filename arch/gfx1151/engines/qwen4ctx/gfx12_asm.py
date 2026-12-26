#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gfx12_asm.py - translate gfx1151 LLVM AMDGPU assembly (.s) to gfx1201 (RDNA4, wave32).

Handles the mechanical ISA & HSA kernel descriptor differences between gfx1151 and gfx1201:
  - Target directive & kernel descriptor directives (keeps denorm_mode_32/16_64 = 3)
  - Workgroup ID X ABI: gfx12 passes tgid_x in ttmp9; prepends `s_mov_b32 s2, ttmp9` at entry
  - Split wait counters: vmcnt(N) -> s_wait_loadcnt N; lgkmcnt(N) -> s_wait_dscnt N + s_wait_kmcnt 0
  - Split barrier: s_barrier -> s_barrier_signal -1 ; s_barrier_wait -1
  - Depctr wait: s_waitcnt_depctr -> s_wait_alu
  - Renamed SALU/VALU ops: s_add_u32/s_addc_u32/s_sub_u32/s_subb_u32/s_add_i32/s_sub_i32,
    v_min_f32*/v_max_f32*/v_max3_f32* -> *_num_f32*

Note: WMMA operand widths (gfx12 wave32: 2 VGPRs for iu8 A/B, 4 VGPRs for bf16 A/B) are handled
at generation time in pf_gemm/gen/pfgen.py (--arch gfx1201); this module handles the mechanical
instruction and descriptor lowering shared across qsa_*.s, gen_pf.py, and pfgen.py.

CLI usage: python3 -I gfx12_asm.py <in.s> <out.s>
"""

import re
import sys
from pathlib import Path

_DROP_DIRECTIVES = (
    ".amdhsa_ieee_mode",
    ".amdhsa_dx10_clamp",
    ".amdhsa_workgroup_processor_mode",
    ".amdhsa_memory_ordered",
    ".amdhsa_forward_progress",
)

_MNEM_MAP = {
    "s_add_u32": "s_add_co_u32",
    "s_addc_u32": "s_add_co_ci_u32",
    "s_sub_u32": "s_sub_co_u32",
    "s_subb_u32": "s_sub_co_ci_u32",
    "s_add_i32": "s_add_co_i32",
    "s_sub_i32": "s_sub_co_i32",
    "s_waitcnt_depctr": "s_wait_alu",
    "v_min_f32": "v_min_num_f32",
    "v_min_f32_e32": "v_min_num_f32_e32",
    "v_min_f32_e64": "v_min_num_f32_e64",
    "v_min_f32_dpp": "v_min_num_f32_dpp",
    "v_max_f32": "v_max_num_f32",
    "v_max_f32_e32": "v_max_num_f32_e32",
    "v_max_f32_e64": "v_max_num_f32_e64",
    "v_max_f32_dpp": "v_max_num_f32_dpp",
    "v_max3_f32": "v_max3_num_f32",
}

_RE_TYPE_FUNC = re.compile(r"^\s*\.type\s+([A-Za-z0-9_.$]+)\s*,\s*@function\b")
_RE_LABEL = re.compile(r"^\s*([A-Za-z0-9_.$]+):(?:\s|$)")
_RE_BRANCH = re.compile(r"^\s*(s_(?:c)?branch[a-z0-9_]*)\s+([A-Za-z0-9_.$]+)")
_RE_WAITCNT = re.compile(r"^(\s*)s_waitcnt\s+(.*)$")
_RE_BARRIER = re.compile(r"^(\s*)s_barrier(\s*)$")
_RE_INSN = re.compile(r"^(\s*)([a-zA-Z0-9_]+)(\s+.*)?$")


def _analyze_lgkm_flow(raw_lines):
    """Sound forward dataflow over the kernel CFG: tracks whether SMEM or LDS ops
    can be in flight at each line, so lgkmcnt(N) lowers only to the needed counter(s)."""
    n = len(raw_lines)
    codes = [line[: line.index("//")] if "//" in line else line for line in raw_lines]
    labels = {}
    for i, c in enumerate(codes):
        m = _RE_LABEL.match(c)
        if m:
            labels[m.group(1)] = i

    smem_in = [False] * n
    ds_in = [False] * n
    # Detect macros that issue SMEM or LDS ops (e.g. QLOAD in qsa_score.s)
    macro_smem = set()
    macro_ds = set()
    cur_mac = None
    for c in codes:
        st = c.strip()
        if st.startswith(".macro "):
            parts = st.split()
            if len(parts) >= 2:
                cur_mac = parts[1].rstrip(",")
        elif st.startswith(".endm"):
            cur_mac = None
        elif cur_mac is not None:
            m_in = _RE_INSN.match(c)
            if m_in:
                mn = m_in.group(2)
                if mn.startswith(("s_load_", "s_buffer_load_", "s_dcache_", "s_memtime", "s_memrealtime")):
                    macro_smem.add(cur_mac)
                elif mn.startswith("ds_"):
                    macro_ds.add(cur_mac)

    # Fixed-point iteration (converges in 2-4 passes on <3000 lines)
    changed = True
    while changed:
        changed = False
        for i, c in enumerate(codes):
            s_out = smem_in[i]
            d_out = ds_in[i]
            st = c.strip()
            fallthrough = True
            target = None
            m_br = _RE_BRANCH.match(c)
            if m_br:
                bop, tgt = m_br.group(1), m_br.group(2)
                if tgt in labels:
                    target = labels[tgt]
                if bop == "s_branch":
                    fallthrough = False
            elif st.startswith(("s_endpgm", ".amdhsa_kernel")):
                fallthrough = False
            else:
                m_in = _RE_INSN.match(c)
                if m_in:
                    mn = m_in.group(2)
                    rest = m_in.group(3) or ""
                    if mn in macro_smem or mn.startswith(
                        ("s_load_", "s_store_", "s_buffer_load_", "s_dcache_", "s_memtime", "s_memrealtime", "flat_")
                    ):
                        s_out = True
                    if mn in macro_ds or mn.startswith(("ds_", "flat_")):
                        d_out = True
                    if mn == "s_waitcnt" and "lgkmcnt(0)" in rest:
                        s_out = False
                        d_out = False

            if target is not None:
                if s_out and not smem_in[target]:
                    smem_in[target] = True
                    changed = True
                if d_out and not ds_in[target]:
                    ds_in[target] = True
                    changed = True
            if fallthrough and i + 1 < n:
                if s_out and not smem_in[i + 1]:
                    smem_in[i + 1] = True
                    changed = True
                if d_out and not ds_in[i + 1]:
                    ds_in[i + 1] = True
                    changed = True
    return smem_in, ds_in


def translate_gfx11_to_gfx12(text):
    """Translate a gfx1151 LLVM AMDGPU assembly string to gfx1201."""
    raw_lines = text.splitlines()
    smem_in, ds_in = _analyze_lgkm_flow(raw_lines)
    out = []
    entry_func = None
    entry_done = False
    in_kd = False
    has_denorm32 = False
    has_denorm16 = False

    in_macro = False
    for line_idx, raw in enumerate(raw_lines):
        if "//" in raw:
            idx = raw.index("//")
            code, comment = raw[:idx], raw[idx:]
        else:
            code, comment = raw, ""
        stripped = code.strip()
        if stripped.startswith(".macro "):
            in_macro = True
        elif stripped.startswith(".endm"):
            in_macro = False

        if stripped.startswith(".amdgcn_target"):
            out.append(code.replace("gfx1151", "gfx1201") + comment)
            continue

        m_fn = _RE_TYPE_FUNC.match(code)
        if m_fn:
            entry_func = m_fn.group(1)
            entry_done = False
            out.append(raw)
            continue

        if entry_func and not entry_done and stripped == f"{entry_func}:":
            out.append(raw)
            out.append("    s_mov_b32 s2, ttmp9")
            entry_done = True
            continue

        if stripped.startswith(".amdhsa_kernel"):
            in_kd = True
            has_denorm32 = False
            has_denorm16 = False
            out.append(raw)
            continue

        if in_kd:
            if stripped.startswith(".amdhsa_float_denorm_mode_32"):
                has_denorm32 = True
            elif stripped.startswith(".amdhsa_float_denorm_mode_16_64"):
                has_denorm16 = True
            if any(stripped.startswith(d) for d in _DROP_DIRECTIVES):
                continue
            if stripped.startswith(".end_amdhsa_kernel"):
                if not has_denorm32:
                    out.append("    .amdhsa_float_denorm_mode_32 3")
                if not has_denorm16:
                    out.append("    .amdhsa_float_denorm_mode_16_64 3")
                in_kd = False
                out.append(raw)
                continue
            out.append(raw)
            continue

        m_bar = _RE_BARRIER.match(code)
        if m_bar:
            ind = m_bar.group(1)
            out.append(f"{ind}s_barrier_signal -1{comment}")
            out.append(f"{ind}s_barrier_wait -1")
            continue

        m_wc = _RE_WAITCNT.match(code)
        if m_wc:
            ind, args = m_wc.group(1), m_wc.group(2).strip()
            vm = re.search(r"vmcnt\((\d+)\)", args)
            lgkm = re.search(r"lgkmcnt\((\d+)\)", args)
            emitted = []
            if vm:
                emitted.append(f"{ind}s_wait_loadcnt {vm.group(1)}")
            if lgkm:
                n = int(lgkm.group(1))
                need_ds = ds_in[line_idx]
                need_km = smem_in[line_idx]
                if in_macro or (not need_ds and not need_km):
                    # Conservative inside macro definitions (callers may have SMEM or LDS in flight)
                    need_ds = True
                    need_km = True
                if need_ds:
                    emitted.append(f"{ind}s_wait_dscnt {n}")
                if need_km:
                    emitted.append(f"{ind}s_wait_kmcnt {0 if need_ds else n}")
            if not emitted:
                raise ValueError(f"Unsupported s_waitcnt form: {raw!r}")
            emitted[0] += comment
            out.extend(emitted)
            continue

        m_in = _RE_INSN.match(code)
        if m_in:
            ind, mnem, rest = m_in.group(1), m_in.group(2), m_in.group(3) or ""
            new_mnem = _MNEM_MAP.get(mnem)
            if new_mnem:
                out.append(f"{ind}{new_mnem}{rest}{comment}")
                continue

        out.append(raw)

    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage: gfx12_asm.py <in.s> <out.s>")
    src = Path(sys.argv[1]).read_text()
    Path(sys.argv[2]).write_text(translate_gfx11_to_gfx12(src))


if __name__ == "__main__":
    main()
