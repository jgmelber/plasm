# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline Gluon/Triton -> gfx1250 compiler with no GPU present.

compile_kernel(fn, args, num_warps=..., out_dir=...) builds the signature,
constexprs and attrs that the JIT launcher would build, compiles for
GPUTarget("hip", "gfx1250", 32), writes hsaco/amdgcn/ttgir/llir/meta and
returns a summary (registers, LDS, spills, instruction mix, kernarg layout).

Argument values in `args`:
  Ptr("bf16")          pointer, 16-byte aligned, within 2 GB (buffer ops OK)
  Ptr("u8", big=True)  pointer that may exceed 2 GB (no tt.pointer_range)
  int                  i32 (constexpr if the param is constexpr or == 1,
                       tt.divisibility 16 if a multiple of 16)
  I64(v)               i64 scalar
  F32(v)               fp32 scalar
  None / str / bool    constexpr
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

try:
    from triton.experimental.gluon._runtime import GluonASTSource, GluonJITFunction
except ImportError:  # pragma: no cover
    GluonASTSource = None
    GluonJITFunction = ()

TARGET = GPUTarget("hip", "gfx1250", 32)


@dataclass(frozen=True)
class Ptr:
    dtype: str
    big: bool = False
    aligned: bool = True


@dataclass(frozen=True)
class I64:
    value: int


@dataclass(frozen=True)
class F32:
    value: float


def _build(fn, args):
    sig, constexprs, attrs = {}, {}, {}
    for p in fn.params:
        name = p.name
        if name in args:
            v = args[name]
        elif p.default is not p._param.empty:
            v = p.default
        else:
            raise KeyError(f"missing argument {name}")
        if p.is_constexpr or v is None or isinstance(v, (str, bool)):
            sig[name] = "constexpr"
            constexprs[name] = v
            continue
        if isinstance(v, Ptr):
            sig[name] = "*" + v.dtype
            a = []
            if v.aligned:
                a.append(["tt.divisibility", 16])
            if not v.big:
                a.append(["tt.pointer_range", 32])
            if a:
                attrs[(p.num,)] = a
        elif isinstance(v, I64):
            sig[name] = "i64"
        elif isinstance(v, F32):
            sig[name] = "fp32"
        elif isinstance(v, int):
            if v == 1 and not p.do_not_specialize:
                sig[name] = "constexpr"
                constexprs[name] = 1
                continue
            sig[name] = "i32"
            if v % 16 == 0 and not p.do_not_specialize and not p.do_not_specialize_on_alignment:
                attrs[(p.num,)] = [["tt.divisibility", 16]]
        elif isinstance(v, float):
            sig[name] = "constexpr"
            constexprs[name] = v
        else:
            raise TypeError(f"{name}: unsupported value {v!r}")
    return sig, constexprs, attrs


_YAML_ARG = re.compile(r"-\s+(?:\.actual_access:\s+\S+\s+)?((?:\.\w+:\s+[^\n]+\s+)+)")


def _kernarg_layout(asm):
    """Parse .amdgpu_metadata args: [(name, offset, size, value_kind)]."""
    m = re.search(r"\.amdgpu_metadata(.*?)\.end_amdgpu_metadata", asm, re.DOTALL)
    if not m:
        return [], {}
    meta = m.group(1)
    out = []
    args_blk = re.search(r"\.args:\s*\n(.*?)\n\s+\.group_segment_fixed_size", meta, re.DOTALL)
    if args_blk:
        for item in re.split(r"\n\s+-\s+", "\n" + args_blk.group(1)):
            kv = dict(re.findall(r"\.(\w+):\s+(\S+)", item))
            if "offset" in kv:
                out.append((kv.get("name", "?"), int(kv["offset"]), int(kv["size"]), kv.get("value_kind", "?")))
    scal = dict(
        re.findall(
            r"^\s+\.(group_segment_fixed_size|kernarg_segment_size|private_segment_fixed_size|"
            r"sgpr_count|vgpr_count|sgpr_spill_count|vgpr_spill_count|max_flat_workgroup_size|"
            r"wavefront_size|agpr_count|uses_dynamic_stack):\s+(\S+)",
            meta,
            re.MULTILINE,
        )
    )
    return out, scal


def summarize(asm):
    body = asm.split(".amdgpu_metadata")[0]
    ops = re.findall(r"^\s+([a-z_][a-z0-9_]*)\b", body, re.MULTILINE)
    ops = [o for o in ops if not o.startswith(".")]
    count = {}
    for o in ops:
        count[o] = count.get(o, 0) + 1
    groups = {
        "wmma": sum(v for k, v in count.items() if k.startswith("v_wmma")),
        "tdm": sum(v for k, v in count.items() if k.startswith("tensor_")),
        "ds_load": sum(v for k, v in count.items() if k.startswith(("ds_load", "ds_read"))),
        "ds_store": sum(v for k, v in count.items() if k.startswith(("ds_store", "ds_write"))),
        "global/buffer_load": sum(v for k, v in count.items() if k.startswith(("global_load", "buffer_load"))),
        "global/buffer_store": sum(v for k, v in count.items() if k.startswith(("global_store", "buffer_store"))),
        "async_lds": sum(v for k, v in count.items() if "async" in k or "lds_" in k),
        "s_wait": sum(v for k, v in count.items() if k.startswith("s_wait")),
        "scratch": sum(v for k, v in count.items() if k.startswith("scratch_")),
        "total": len(ops),
    }
    return count, groups


def _no_kernarg_preload():
    """Newer Triton AMD backends mark every kernel argument inreg (kernarg preload into user SGPRs, descriptor
    bytes 0x3A-0x3B). The CP fills those SGPRs only when the kernarg segment is mapped executable (KFD_ALLOC_KERNARG);
    12-20 a preload kernel dispatched from non-executable kernargs took a CPF permission fault at 0x10000000000.
    krun and the Ergo engine now map kernargs executable, so PLASM_KERNARG_PRELOAD=1 keeps the compiler's preload;
    the default stays off so existing images do not change."""
    import os

    if os.environ.get("PLASM_KERNARG_PRELOAD") == "1":
        return
    try:
        from triton.backends.amd import compiler as amdc
    except ImportError:  # pragma: no cover
        return
    if hasattr(amdc, "amd") and hasattr(amdc.amd, "set_all_fn_arg_inreg"):
        try:
            amdc.amd.set_all_fn_arg_inreg = lambda fn: None
        except (AttributeError, TypeError):  # extension module attribute is read-only: shadow the module
            import types

            shim = types.SimpleNamespace(**{n: getattr(amdc.amd, n) for n in dir(amdc.amd) if not n.startswith("__")})
            shim.set_all_fn_arg_inreg = lambda fn: None
            amdc.amd = shim


def compile_kernel(fn, args, num_warps=4, out_dir=None, tag=None, waves_per_eu=0, **options):
    _no_kernarg_preload()
    sig, constexprs, attrs = _build(fn, args)
    is_gluon = isinstance(fn, GluonJITFunction) if GluonJITFunction else False
    src_cls = GluonASTSource if is_gluon else ASTSource
    src = src_cls(fn, sig, constexprs=constexprs, attrs=attrs)
    opts = {"num_warps": num_warps, "waves_per_eu": waves_per_eu}
    opts.update(options)
    k = triton.compile(src, target=TARGET, options=opts)
    asm = k.asm["amdgcn"]
    layout, scal = _kernarg_layout(asm)
    count, groups = summarize(asm)
    md = k.metadata
    summary = {
        "name": md.name,
        "tag": tag,
        "num_warps": num_warps,
        "block_size": num_warps * 32,
        "shared": md.shared,
        "global_scratch_size": getattr(md, "global_scratch_size", 0),
        "profile_scratch_size": getattr(md, "profile_scratch_size", 0),
        "meta": scal,
        "groups": groups,
        "kernargs": layout,
        "signature": sig,
        "constexprs": {k_: repr(v) for k_, v in constexprs.items()},
    }
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, tag or md.name)
        for ext, key, mode in (
            ("hsaco", "hsaco", "wb"),
            ("s", "amdgcn", "w"),
            ("ttgir", "ttgir", "w"),
            ("llir", "llir", "w"),
        ):
            if key in k.asm:
                with open(f"{base}.{ext}", mode) as f:
                    f.write(k.asm[key])
        with open(f"{base}.json", "w") as f:
            json.dump({**summary, "opcodes": dict(sorted(count.items(), key=lambda kv: -kv[1]))}, f, indent=1)
    return k, summary


def print_summary(s):
    m = s["meta"]
    print(
        f"== {s['tag'] or s['name']}: block={s['block_size']} lds={m.get('group_segment_fixed_size')} "
        f"vgpr={m.get('vgpr_count')} sgpr={m.get('sgpr_count')} spill v/s={m.get('vgpr_spill_count')}/"
        f"{m.get('sgpr_spill_count')} priv={m.get('private_segment_fixed_size')} "
        f"kernarg={m.get('kernarg_segment_size')} gscratch={s['global_scratch_size']}"
    )
    print("   ", " ".join(f"{k}={v}" for k, v in s["groups"].items()))
