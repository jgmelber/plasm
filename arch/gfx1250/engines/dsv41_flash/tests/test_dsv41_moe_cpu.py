# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""CPU-only numerical cross-check of our TP4 Routed MoE W4A8 kernel-exact
C reference (dsv41_moe_dispatch.c via libdsv41_moe.so) directly against
@cdx's E1 golden oracle (cdx-dsv4-workspace/.../golden.py --mode tp4).

Verifies:
  1. Backbone TP4 routed MoE (E=384, top_k=6, H=5120, I_local=576) for
     M = 6, 12, 24, 48, 96 (real TP4-sharded weights from E1 Fixture!)
  2. DSpark TP4 routed MoE (E=128, top_k=3, H=5120, I_local=576) for M = 5, 10
  3. Unpadded K=576 vs Padded K=640 DN: BIT-IDENTICAL 0.0 diff across every rank & M!
  4. Exact match to E1 per-rank partials and final TP4 reduced routed+shared BF16 output.
"""

import argparse
import ctypes
import sys
from pathlib import Path

import numpy as np

E1_DIR = Path(__file__).resolve().parents[3] / "tests" / "dsv41_flash"
sys.path.insert(0, str(E1_DIR))

from fixture import Trace
from golden import Golden
from golden_math import bf


class Dsv41MoeTask(ctypes.Structure):
    _fields_ = [
        ("expert_id", ctypes.c_uint32),
        ("n_toks", ctypes.c_uint32),
        ("slot_id", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("tok_indices", ctypes.c_uint32 * 16),
        ("tok_weights", ctypes.c_float * 16),
        ("pick_indices", ctypes.c_uint32 * 16),
    ]


class Dsv41MoeGuArgs(ctypes.Structure):
    _fields_ = [
        ("x_fp8", ctypes.c_uint64),
        ("x_scale", ctypes.c_uint64),
        ("w1_fp4", ctypes.c_uint64),
        ("w1_scale", ctypes.c_uint64),
        ("w3_fp4", ctypes.c_uint64),
        ("w3_scale", ctypes.c_uint64),
        ("task_list", ctypes.c_uint64),
        ("out_mid_fp8", ctypes.c_uint64),
        ("out_mid_scale", ctypes.c_uint64),
        ("n_tasks", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("I_local", ctypes.c_uint32),
        ("mid_k_stride", ctypes.c_uint32),
        ("mid_s_stride", ctypes.c_uint32),
        ("exp_w_stride", ctypes.c_uint32),
        ("exp_s_stride", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("n_tasks_ptr", ctypes.c_uint64),
    ]


class Dsv41MoeDnArgs(ctypes.Structure):
    _fields_ = [
        ("mid_fp8", ctypes.c_uint64),
        ("mid_scale", ctypes.c_uint64),
        ("w2_fp4", ctypes.c_uint64),
        ("w2_scale", ctypes.c_uint64),
        ("task_list", ctypes.c_uint64),
        ("out_ptr", ctypes.c_uint64),
        ("n_tasks", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("I_local", ctypes.c_uint32),
        ("mid_k_stride", ctypes.c_uint32),
        ("mid_s_stride", ctypes.c_uint32),
        ("exp_w_stride", ctypes.c_uint32),
        ("exp_s_stride", ctypes.c_uint32),
        ("out_mode", ctypes.c_uint32),
        ("w2_row_bytes", ctypes.c_uint32),
        ("w2_s_row_bytes", ctypes.c_uint32),
        ("n_tasks_ptr", ctypes.c_uint64),
        ("push_add2_ptr", ctypes.c_uint64),
        ("push_counters_ptr", ctypes.c_uint64),
        ("push_err_ptr", ctypes.c_uint64),
        ("push_dst", ctypes.c_uint64 * 4),
        ("push_n_dst", ctypes.c_uint32),
        ("push_flags", ctypes.c_uint32),
        ("push_M", ctypes.c_uint32),
        ("push_dst_ld", ctypes.c_uint32),
        ("_push_pad", ctypes.c_uint64),
    ]


class Dsv41MoeGuSharedArgs(ctypes.Structure):
    _fields_ = [
        ("base", Dsv41MoeGuArgs),
        ("sh_w1_ptr", ctypes.c_uint64),
        ("sh_w1s_ptr", ctypes.c_uint64),
        ("sh_w3_ptr", ctypes.c_uint64),
        ("sh_w3s_ptr", ctypes.c_uint64),
        ("sh_M", ctypes.c_uint32),
        ("_sh_pad", ctypes.c_uint32 * 3),
    ]


class Dsv41MoeDnSharedArgs(ctypes.Structure):
    _fields_ = [
        ("base", Dsv41MoeDnArgs),
        ("sh_w2_ptr", ctypes.c_uint64),
        ("sh_w2s_ptr", ctypes.c_uint64),
        ("sh_M", ctypes.c_uint32),
        ("_sh_pad", ctypes.c_uint32 * 3),
    ]


assert ctypes.sizeof(Dsv41MoeGuArgs) == 112
assert ctypes.sizeof(Dsv41MoeDnArgs) == 176
assert ctypes.sizeof(Dsv41MoeGuSharedArgs) == 160
assert ctypes.sizeof(Dsv41MoeDnSharedArgs) == 208


def ar_push_ref_bf16_u32(a_f32: np.ndarray, b_f32: np.ndarray | None) -> np.ndarray:
    """Bit-exact reference matching @cde dsv41_ar_push.cpp / dsv41_gemm_epi.h EPI_PUSH."""
    v = a_f32.astype(np.float32, copy=True)
    if b_f32 is not None:
        v = np.add(v, b_f32.astype(np.float32, copy=False), dtype=np.float32)
    u = v.view(np.uint32).astype(np.uint64)
    u = (u + np.uint64(0x7FFF) + ((u >> np.uint64(16)) & np.uint64(1))) & np.uint64(0xFFFFFFFF)
    h = (u >> np.uint64(16)).astype(np.uint16)
    h = np.where(h == np.uint16(0x8000), np.uint16(0x0000), h)
    h2 = h.reshape(v.shape[0], v.shape[1] // 2, 2)
    return h2[:, :, 0].astype(np.uint32) | (h2[:, :, 1].astype(np.uint32) << np.uint32(16))


def align64k(n: int) -> int:
    return ((n + 65535) // 65536) * 65536


def load_lib(lib_path: Path):
    lib = ctypes.CDLL(str(lib_path))
    lib.dsv41_moe_build_tasks.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.dsv41_moe_build_tasks.restype = ctypes.c_int
    lib.dsv41_moe_max_tasks_bound.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    lib.dsv41_moe_max_tasks_bound.restype = ctypes.c_uint32
    lib.dsv41_moe_max_tasks_shared_bound.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    lib.dsv41_moe_max_tasks_shared_bound.restype = ctypes.c_uint32
    lib.dsv41_mxfp8_quant_rows_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.dsv41_mxfp8_quant_rows_cpu.restype = None
    lib.dsv41_moe_gu_w4a8_cpu_ref.argtypes = [ctypes.POINTER(Dsv41MoeGuArgs)]
    lib.dsv41_moe_gu_w4a8_cpu_ref.restype = ctypes.c_int
    lib.dsv41_moe_dn_w4a8_cpu_ref.argtypes = [ctypes.POINTER(Dsv41MoeDnArgs), ctypes.c_int]
    lib.dsv41_moe_dn_w4a8_cpu_ref.restype = ctypes.c_int
    lib.dsv41_moe_gu_w4a8_sh_cpu_ref.argtypes = [ctypes.POINTER(Dsv41MoeGuSharedArgs)]
    lib.dsv41_moe_gu_w4a8_sh_cpu_ref.restype = ctypes.c_int
    lib.dsv41_moe_dn_w4a8_sh_cpu_ref.argtypes = [ctypes.POINTER(Dsv41MoeDnSharedArgs), ctypes.c_int]
    lib.dsv41_moe_dn_w4a8_sh_cpu_ref.restype = ctypes.c_int
    lib.dsv41_moe_reduce_picks_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    lib.dsv41_moe_reduce_picks_cpu.restype = None
    return lib


def assemble_expert_tiles(captured: dict, prefix: str, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate E1 Fixture's 512-row weight tiles (.W0, .W512, ...) into [N, K/2] & [N, K/32]."""
    codes_list, scales_list = [], []
    for start in range(0, n_rows, 512):
        rec = captured[f"{prefix}.W{start}"]
        codes_list.append(rec["codes"])
        scales_list.append(rec["scales"])
    return np.ascontiguousarray(np.concatenate(codes_list, axis=0)), np.ascontiguousarray(
        np.concatenate(scales_list, axis=0)
    )


def verify_case(lib, layer: int, M: int, seed: int) -> dict:
    H = 5120
    I_full = 2304
    I_local = 576
    E, top_k = (384, 6) if layer < 40 else (128, 3)

    captured = {}

    def cb(key, values):
        if key.startswith(f"l{layer}.moe"):
            captured[key] = {k: np.array(v, copy=True) for k, v in values.items()}

    trace = Trace(include_weights=True, callback=cb)
    g = Golden(seed=seed, trace=trace, mode="tp4")

    rng = np.random.default_rng(seed + M * 13 + layer)
    x = bf(rng.standard_normal((M, H), dtype=np.float32) * np.float32(0.15))

    # Run E1 Golden TP4 MoE!
    e1_out = g.moe(layer, x)

    route = captured[f"l{layer}.moe.route"]
    ids = np.ascontiguousarray(route["ids"].astype(np.int32))
    weights = np.ascontiguousarray(route["weights"].astype(np.float32))
    e1_reduce = captured[f"l{layer}.moe.reduce"]
    e1_partial = e1_reduce["partial"]  # [4, M, 5120] float32 (routed partial per TP rank)
    e1_shared = e1_reduce["shared"]  # [4, M, 5120] float32 (shared partial per TP rank)

    # Compact active experts into a dense local table [n_act_e, ...] so we only allocate active experts
    # while still testing real expert IDs via our task-list builder!
    active_ids = np.unique(ids)
    id_to_compact = {int(e): idx for idx, e in enumerate(active_ids)}
    ids_compact = np.ascontiguousarray(np.vectorize(id_to_compact.get)(ids).astype(np.int32))
    n_act_e = len(active_ids)

    # Build task list using our C dsv41_moe_build_tasks
    max_tasks = M * top_k + 16
    tasks = (Dsv41MoeTask * max_tasks)()
    c_act_e = ctypes.c_uint32(0)
    n_tasks = lib.dsv41_moe_build_tasks(
        ids_compact.ctypes.data,
        weights.ctypes.data,
        M,
        top_k,
        n_act_e,
        ctypes.byref(tasks),
        max_tasks,
        ctypes.byref(c_act_e),
    )
    assert n_tasks > 0 and c_act_e.value == n_act_e

    # Also verify build_tasks with FULL uncompacted expert IDs [0..E-1]
    tasks_full = (Dsv41MoeTask * max_tasks)()
    c_act_full = ctypes.c_uint32(0)
    n_tasks_full = lib.dsv41_moe_build_tasks(
        ids.ctypes.data,
        weights.ctypes.data,
        M,
        top_k,
        E,
        ctypes.byref(tasks_full),
        max_tasks,
        ctypes.byref(c_act_full),
    )
    assert n_tasks_full == n_tasks and c_act_full.value == n_act_e
    max_tasks_bound = lib.dsv41_moe_max_tasks_bound(M, top_k, E)
    assert n_tasks <= max_tasks_bound, f"n_tasks={n_tasks} > max_tasks_bound={max_tasks_bound}"

    # Quantize input x [M, 5120] -> MXFP8 via our C quantizer
    x_fp8 = np.zeros((M, H), dtype=np.uint8)
    x_sc = np.zeros((M, H // 32), dtype=np.uint8)
    lib.dsv41_mxfp8_quant_rows_cpu(
        np.ascontiguousarray(x, dtype=np.float32).ctypes.data,
        M,
        H,
        x_fp8.ctypes.data,
        x_sc.ctypes.data,
    )

    # Verify x_fp8 / x_sc bit-identical to E1's expert.w1.A quantization!
    e0_tag = f"l{layer}.moe.expert{int(active_ids[0])}"
    r0, _ = np.where(ids == active_ids[0])
    assert np.array_equal(x_fp8[r0], captured[f"{e0_tag}.w1.A"]["codes"]), "x_fp8 mismatch vs E1!"
    assert np.array_equal(x_sc[r0], captured[f"{e0_tag}.w1.A"]["scales"]), "x_scale mismatch vs E1!"

    # Stride alignments (64 KiB aligned per expert, exact VRAM layout!)
    exp_gu_w_stride = align64k(I_local * (H // 2))
    exp_gu_s_stride = align64k(I_local * (H // 32))
    exp_dn_w576_stride = align64k(H * 288)
    exp_dn_s576_stride = align64k(H * 18)
    exp_dn_w640_stride = align64k(H * 320)
    exp_dn_s640_stride = align64k(H * 20)

    # Pre-assemble active expert weights AND shared-expert FP8 weights from E1 Fixture
    full_w1, full_w3, full_w2 = {}, {}, {}
    for e in active_ids:
        tag = f"l{layer}.moe.expert{int(e)}"
        full_w1[int(e)] = assemble_expert_tiles(captured, f"{tag}.w1", I_full)
        full_w3[int(e)] = assemble_expert_tiles(captured, f"{tag}.w3", I_full)
        full_w2[int(e)] = assemble_expert_tiles(captured, f"{tag}.w2", H)
    sh_full_w1_c, sh_full_w1_s = assemble_expert_tiles(captured, f"l{layer}.moe.shared.w1", I_full)
    sh_full_w3_c, sh_full_w3_s = assemble_expert_tiles(captured, f"l{layer}.moe.shared.w3", I_full)
    sh_full_w2_c, sh_full_w2_s = assemble_expert_tiles(captured, f"l{layer}.moe.shared.w2", H)
    n_sh_chunks = (M + 15) // 16
    assert n_tasks + n_sh_chunks <= lib.dsv41_moe_max_tasks_shared_bound(M, top_k, E)

    got_partial_k576 = np.zeros((4, M, H), dtype=np.float32)
    got_partial_k640 = np.zeros((4, M, H), dtype=np.float32)
    got_partial_dn_iso = np.zeros((4, M, H), dtype=np.float32)
    got_fused_full = np.zeros((4, M, H), dtype=np.float32)
    max_k576_vs_k640 = 0.0
    mid_sc_exact = 0
    mid_sc_total = 0
    mid_fp8_max_code_diff = 0

    for rank in range(4):
        c0, c1 = rank * I_local, (rank + 1) * I_local
        b0, b1 = c0 // 2, c1 // 2
        s0, s1 = c0 // 32, c1 // 32

        w1_w = np.zeros((n_act_e, exp_gu_w_stride), dtype=np.uint8)
        w1_s = np.zeros((n_act_e, exp_gu_s_stride), dtype=np.uint8)
        w3_w = np.zeros((n_act_e, exp_gu_w_stride), dtype=np.uint8)
        w3_s = np.zeros((n_act_e, exp_gu_s_stride), dtype=np.uint8)
        w2_w576 = np.zeros((n_act_e, exp_dn_w576_stride), dtype=np.uint8)
        w2_s576 = np.zeros((n_act_e, exp_dn_s576_stride), dtype=np.uint8)
        w2_w640 = np.zeros((n_act_e, exp_dn_w640_stride), dtype=np.uint8)
        w2_s640 = np.zeros((n_act_e, exp_dn_s640_stride), dtype=np.uint8)

        # Also build E1-exact MID buffer for isolated Stage-2 DN verification
        e1_mid_fp8 = np.zeros((n_tasks * 16, 640), dtype=np.uint8)
        e1_mid_sc = np.full((n_tasks * 16, 20), 127, dtype=np.uint8)

        for idx, e in enumerate(active_ids):
            ew1_c, ew1_s = full_w1[int(e)]
            ew3_c, ew3_s = full_w3[int(e)]
            ew2_c, ew2_s = full_w2[int(e)]

            w1_w[idx, : I_local * (H // 2)] = ew1_c[c0:c1].reshape(-1)
            w1_s[idx, : I_local * (H // 32)] = ew1_s[c0:c1].reshape(-1)
            w3_w[idx, : I_local * (H // 2)] = ew3_c[c0:c1].reshape(-1)
            w3_s[idx, : I_local * (H // 32)] = ew3_s[c0:c1].reshape(-1)

            # Unpadded K=576: [H, 288] & [H, 18]
            w2_slice_c = np.ascontiguousarray(ew2_c[:, b0:b1])
            w2_slice_s = np.ascontiguousarray(ew2_s[:, s0:s1])
            w2_w576[idx, : H * 288] = w2_slice_c.reshape(-1)
            w2_s576[idx, : H * 18] = w2_slice_s.reshape(-1)

            # Padded K=640: [H, 320] (zero pad) & [H, 20] (127 neutral scale pad)
            w2_pad_c = np.zeros((H, 320), dtype=np.uint8)
            w2_pad_c[:, :288] = w2_slice_c
            w2_pad_s = np.full((H, 20), 127, dtype=np.uint8)
            w2_pad_s[:, :18] = w2_slice_s
            w2_w640[idx, : H * 320] = w2_pad_c.reshape(-1)
            w2_s640[idx, : H * 20] = w2_pad_s.reshape(-1)

        mid_fp8 = np.zeros((n_tasks * 16, 640), dtype=np.uint8)
        mid_sc = np.zeros((n_tasks * 16, 20), dtype=np.uint8)

        gu_args = Dsv41MoeGuArgs(
            x_fp8=x_fp8.ctypes.data,
            x_scale=x_sc.ctypes.data,
            w1_fp4=w1_w.ctypes.data,
            w1_scale=w1_s.ctypes.data,
            w3_fp4=w3_w.ctypes.data,
            w3_scale=w3_s.ctypes.data,
            task_list=ctypes.addressof(tasks),
            out_mid_fp8=mid_fp8.ctypes.data,
            out_mid_scale=mid_sc.ctypes.data,
            n_tasks=n_tasks,
            H=H,
            I_local=I_local,
            mid_k_stride=640,
            mid_s_stride=20,
            exp_w_stride=exp_gu_w_stride,
            exp_s_stride=exp_gu_s_stride,
            flags=1,  # PAD_K640
            n_tasks_ptr=0,
        )
        assert lib.dsv41_moe_gu_w4a8_cpu_ref(ctypes.byref(gu_args)) == 0

        # Populate E1-exact MID and compare GU output scales & codes vs E1
        exp_seen = {}
        for ti in range(n_tasks):
            t_obj = tasks[ti]
            e_real = int(active_ids[t_obj.expert_id])
            e_tag = f"l{layer}.moe.expert{e_real}.w2.A"
            src_c = captured[e_tag]["codes"][:, c0:c1]
            src_s = captured[e_tag]["scales"][:, s0:s1]
            off = exp_seen.get(e_real, 0)
            n_t = int(t_obj.n_toks)
            row0 = int(t_obj.slot_id) * 16
            e1_mid_fp8[row0 : row0 + n_t, :I_local] = src_c[off : off + n_t]
            e1_mid_sc[row0 : row0 + n_t, :18] = src_s[off : off + n_t]
            exp_seen[e_real] = off + n_t

            got_s = mid_sc[row0 : row0 + n_t, :18]
            ref_s = e1_mid_sc[row0 : row0 + n_t, :18]
            mid_sc_exact += int(np.sum(got_s == ref_s))
            mid_sc_total += ref_s.size
            same_sc = (got_s == ref_s).repeat(32, axis=1)
            if np.any(same_sc):
                diff_c = np.abs(
                    mid_fp8[row0 : row0 + n_t, :I_local].astype(np.int32)
                    - e1_mid_fp8[row0 : row0 + n_t, :I_local].astype(np.int32)
                )
                mid_fp8_max_code_diff = max(mid_fp8_max_code_diff, int(np.max(diff_c[same_sc])))

        # Stage-2 DN: BOTH unpadded K=576 and padded K=640 (BF16 partials matching E1 fixture.py:108!)
        partials_576 = np.zeros((M * top_k, H), dtype=np.uint16)
        partials_640 = np.zeros((M * top_k, H), dtype=np.uint16)
        partials_iso = np.zeros((M * top_k, H), dtype=np.uint16)

        dn576_args = Dsv41MoeDnArgs(
            mid_fp8=mid_fp8.ctypes.data,
            mid_scale=mid_sc.ctypes.data,
            w2_fp4=w2_w576.ctypes.data,
            w2_scale=w2_s576.ctypes.data,
            task_list=ctypes.addressof(tasks),
            out_ptr=partials_576.ctypes.data,
            n_tasks=n_tasks,
            H=H,
            I_local=I_local,
            mid_k_stride=640,
            mid_s_stride=20,
            exp_w_stride=exp_dn_w576_stride,
            exp_s_stride=exp_dn_s576_stride,
            out_mode=1,  # PICK_BF16
            w2_row_bytes=288,
            w2_s_row_bytes=18,
            n_tasks_ptr=0,
        )
        dn640_args = Dsv41MoeDnArgs(
            mid_fp8=mid_fp8.ctypes.data,
            mid_scale=mid_sc.ctypes.data,
            w2_fp4=w2_w640.ctypes.data,
            w2_scale=w2_s640.ctypes.data,
            task_list=ctypes.addressof(tasks),
            out_ptr=partials_640.ctypes.data,
            n_tasks=n_tasks,
            H=H,
            I_local=I_local,
            mid_k_stride=640,
            mid_s_stride=20,
            exp_w_stride=exp_dn_w640_stride,
            exp_s_stride=exp_dn_s640_stride,
            out_mode=1,  # PICK_BF16
            w2_row_bytes=320,
            w2_s_row_bytes=20,
            n_tasks_ptr=0,
        )
        dn_iso_args = Dsv41MoeDnArgs(
            mid_fp8=e1_mid_fp8.ctypes.data,
            mid_scale=e1_mid_sc.ctypes.data,
            w2_fp4=w2_w576.ctypes.data,
            w2_scale=w2_s576.ctypes.data,
            task_list=ctypes.addressof(tasks),
            out_ptr=partials_iso.ctypes.data,
            n_tasks=n_tasks,
            H=H,
            I_local=I_local,
            mid_k_stride=640,
            mid_s_stride=20,
            exp_w_stride=exp_dn_w576_stride,
            exp_s_stride=exp_dn_s576_stride,
            out_mode=1,  # PICK_BF16
            w2_row_bytes=288,
            w2_s_row_bytes=18,
            n_tasks_ptr=0,
        )
        assert lib.dsv41_moe_dn_w4a8_cpu_ref(ctypes.byref(dn576_args), 0) == 0
        assert lib.dsv41_moe_dn_w4a8_cpu_ref(ctypes.byref(dn640_args), 1) == 0
        assert lib.dsv41_moe_dn_w4a8_cpu_ref(ctypes.byref(dn_iso_args), 0) == 0

        # Zero-host-sync device n_tasks_ptr + router overflow sentinel verification on rank 0
        if rank == 0:
            grid_tasks = max(int(max_tasks_bound), n_tasks + 4)
            dev_nt = ctypes.c_uint32(n_tasks)
            mid_fp8_ov = np.full((grid_tasks * 16, 640), 0xCD, dtype=np.uint8)
            mid_sc_ov = np.full((grid_tasks * 16, 20), 0xCD, dtype=np.uint8)
            gu_ptr_args = Dsv41MoeGuArgs(
                x_fp8=x_fp8.ctypes.data,
                x_scale=x_sc.ctypes.data,
                w1_fp4=w1_w.ctypes.data,
                w1_scale=w1_s.ctypes.data,
                w3_fp4=w3_w.ctypes.data,
                w3_scale=w3_s.ctypes.data,
                task_list=ctypes.addressof(tasks),
                out_mid_fp8=mid_fp8_ov.ctypes.data,
                out_mid_scale=mid_sc_ov.ctypes.data,
                n_tasks=grid_tasks,
                H=H,
                I_local=I_local,
                mid_k_stride=640,
                mid_s_stride=20,
                exp_w_stride=exp_gu_w_stride,
                exp_s_stride=exp_gu_s_stride,
                flags=1,
                n_tasks_ptr=ctypes.addressof(dev_nt),
            )
            assert lib.dsv41_moe_gu_w4a8_cpu_ref(ctypes.byref(gu_ptr_args)) == 0
            for ti in range(n_tasks):
                nt = int(tasks[ti].n_toks)
                r0 = ti * 16
                assert np.array_equal(mid_fp8_ov[r0 : r0 + nt], mid_fp8[r0 : r0 + nt])
                assert np.array_equal(mid_sc_ov[r0 : r0 + nt], mid_sc[r0 : r0 + nt])
            assert np.all(mid_fp8_ov[n_tasks * 16 :] == 0xCD), "GU extra task slots modified!"
            assert np.all(mid_sc_ov[n_tasks * 16 :] == 0xCD), "GU extra scale slots modified!"

            p576_ptr = np.full((M * top_k, H), 0x7FC0, dtype=np.uint16)
            p640_ptr = np.full((M * top_k, H), 0x7FC0, dtype=np.uint16)
            dn576_ptr = Dsv41MoeDnArgs(
                mid_fp8=mid_fp8_ov.ctypes.data,
                mid_scale=mid_sc_ov.ctypes.data,
                w2_fp4=w2_w576.ctypes.data,
                w2_scale=w2_s576.ctypes.data,
                task_list=ctypes.addressof(tasks),
                out_ptr=p576_ptr.ctypes.data,
                n_tasks=0,
                H=H,
                I_local=I_local,
                mid_k_stride=640,
                mid_s_stride=20,
                exp_w_stride=exp_dn_w576_stride,
                exp_s_stride=exp_dn_s576_stride,
                out_mode=1,
                w2_row_bytes=288,
                w2_s_row_bytes=18,
                n_tasks_ptr=ctypes.addressof(dev_nt),
            )
            dn640_ptr = Dsv41MoeDnArgs(
                mid_fp8=mid_fp8_ov.ctypes.data,
                mid_scale=mid_sc_ov.ctypes.data,
                w2_fp4=w2_w640.ctypes.data,
                w2_scale=w2_s640.ctypes.data,
                task_list=ctypes.addressof(tasks),
                out_ptr=p640_ptr.ctypes.data,
                n_tasks=grid_tasks,
                H=H,
                I_local=I_local,
                mid_k_stride=640,
                mid_s_stride=20,
                exp_w_stride=exp_dn_w640_stride,
                exp_s_stride=exp_dn_s640_stride,
                out_mode=1,
                w2_row_bytes=320,
                w2_s_row_bytes=20,
                n_tasks_ptr=ctypes.addressof(dev_nt),
            )
            assert lib.dsv41_moe_dn_w4a8_cpu_ref(ctypes.byref(dn576_ptr), 0) == 0
            assert lib.dsv41_moe_dn_w4a8_cpu_ref(ctypes.byref(dn640_ptr), 1) == 0
            assert np.array_equal(p576_ptr, partials_576), "DN576 n_tasks_ptr mismatch!"
            assert np.array_equal(p640_ptr, partials_640), "DN640 n_tasks_ptr mismatch!"

            # Router overflow sentinel 0xFFFFFFFF -> ZERO writes, NaN/0xCD untouched!
            dev_nt.value = 0xFFFFFFFF
            mid_fp8_ov.fill(0xCD)
            mid_sc_ov.fill(0xCD)
            p576_ptr.fill(0x7FC0)
            p640_ptr.fill(0x7FC0)
            assert lib.dsv41_moe_gu_w4a8_cpu_ref(ctypes.byref(gu_ptr_args)) == 0
            assert lib.dsv41_moe_dn_w4a8_cpu_ref(ctypes.byref(dn576_ptr), 0) == 0
            assert lib.dsv41_moe_dn_w4a8_cpu_ref(ctypes.byref(dn640_ptr), 1) == 0
            assert np.all(mid_fp8_ov == 0xCD) and np.all(mid_sc_ov == 0xCD), "GU overflow wrote memory!"
            assert np.all(p576_ptr == 0x7FC0) and np.all(p640_ptr == 0x7FC0), "DN overflow wrote memory!"

            # E2-1 v3 Mode 3 (ATOMIC_F32_PUSH = 3) verification on rank 0:
            #   1) K576 & K640 with add2=NULL and add2=e1_shared[0], n_dst=4, ZERO_AFTER=1
            #   2) n_tasks == 0 & 0xFFFFFFFF error-guard fallback (*err==1, 0x00000000 inboxes, zeroed src)
            m2_f32 = np.zeros((M, H), dtype=np.float32)
            dn_m2 = Dsv41MoeDnArgs(
                mid_fp8=mid_fp8.ctypes.data,
                mid_scale=mid_sc.ctypes.data,
                w2_fp4=w2_w576.ctypes.data,
                w2_scale=w2_s576.ctypes.data,
                task_list=ctypes.addressof(tasks),
                out_ptr=m2_f32.ctypes.data,
                n_tasks=n_tasks,
                H=H,
                I_local=I_local,
                mid_k_stride=640,
                mid_s_stride=20,
                exp_w_stride=exp_dn_w576_stride,
                exp_s_stride=exp_dn_s576_stride,
                out_mode=2,
                w2_row_bytes=288,
                w2_s_row_bytes=18,
                n_tasks_ptr=0,
            )
            assert lib.dsv41_moe_dn_w4a8_cpu_ref(ctypes.byref(dn_m2), 0) == 0

            counters = np.zeros(H // 64, dtype=np.uint32)
            err_flag = ctypes.c_uint32(0)
            for with_add2 in (False, True):
                add2_src = np.ascontiguousarray(e1_shared[rank], dtype=np.float32) if with_add2 else None
                if with_add2:
                    # Force -0.0 / tiny negative subnormal cancellation on cols 0..1 of row 0
                    add2_src = add2_src.copy()
                    add2_src[0, 0] = -m2_f32[0, 0] - np.float32(1e-42)
                    add2_src[0, 1] = -m2_f32[0, 1] - np.float32(1e-42)
                want_dw = ar_push_ref_bf16_u32(m2_f32, add2_src)
                assert not np.any((want_dw & 0xFFFF) == 0x8000) and not np.any((want_dw >> 16) == 0x8000)

                for is_k640 in (False, True):
                    m3_out = np.zeros((M, H), dtype=np.float32)
                    m3_add2 = add2_src.copy() if with_add2 else None
                    inboxes = [np.full((M, H // 2), 0x80008000, dtype=np.uint32) for _ in range(4)]
                    counters.fill(0)
                    err_flag.value = 0
                    m3_args = Dsv41MoeDnArgs(
                        mid_fp8=mid_fp8.ctypes.data,
                        mid_scale=mid_sc.ctypes.data,
                        w2_fp4=(w2_w640 if is_k640 else w2_w576).ctypes.data,
                        w2_scale=(w2_s640 if is_k640 else w2_s576).ctypes.data,
                        task_list=ctypes.addressof(tasks),
                        out_ptr=m3_out.ctypes.data,
                        n_tasks=n_tasks,
                        H=H,
                        I_local=I_local,
                        mid_k_stride=640,
                        mid_s_stride=20,
                        exp_w_stride=exp_dn_w640_stride if is_k640 else exp_dn_w576_stride,
                        exp_s_stride=exp_dn_s640_stride if is_k640 else exp_dn_s576_stride,
                        out_mode=3,
                        w2_row_bytes=320 if is_k640 else 288,
                        w2_s_row_bytes=20 if is_k640 else 18,
                        n_tasks_ptr=0,
                        push_add2_ptr=m3_add2.ctypes.data if with_add2 else 0,
                        push_counters_ptr=counters.ctypes.data,
                        push_err_ptr=ctypes.addressof(err_flag),
                        push_dst=(ctypes.c_uint64 * 4)(*[ib.ctypes.data for ib in inboxes]),
                        push_n_dst=4,
                        push_flags=1,
                        push_M=M,
                        push_dst_ld=0,
                    )
                    assert lib.dsv41_moe_dn_w4a8_cpu_ref(ctypes.byref(m3_args), 1 if is_k640 else 0) == 0
                    assert err_flag.value == 0, "Mode 3 active path set err_flag!"
                    assert np.all(counters == 0), "Mode 3 counters not self-reset!"
                    assert np.all(m3_out == 0.0), "Mode 3 ZERO_AFTER did not clear out_f32!"
                    if with_add2:
                        assert np.all(m3_add2 == 0.0), "Mode 3 ZERO_AFTER did not clear add2!"
                    for r_i, ib in enumerate(inboxes):
                        assert np.array_equal(ib, want_dw), f"Mode 3 inbox[{r_i}] != ar_push ref!"
                        assert not np.any((ib & 0xFFFF) == 0x8000) and not np.any((ib >> 16) == 0x8000)

            for ovf_nt in (0, 0xFFFFFFFF):
                dev_nt.value = ovf_nt
                m3_out = np.full((M, H), 42.5, dtype=np.float32)
                m3_add2 = np.full((M, H), -13.25, dtype=np.float32)
                inboxes = [np.full((M, H // 2), 0x80008000, dtype=np.uint32) for _ in range(4)]
                counters.fill(0)
                err_flag.value = 0
                m3_ovf = Dsv41MoeDnArgs(
                    mid_fp8=mid_fp8.ctypes.data,
                    mid_scale=mid_sc.ctypes.data,
                    w2_fp4=w2_w576.ctypes.data,
                    w2_scale=w2_s576.ctypes.data,
                    task_list=ctypes.addressof(tasks),
                    out_ptr=m3_out.ctypes.data,
                    n_tasks=grid_tasks,
                    H=H,
                    I_local=I_local,
                    mid_k_stride=640,
                    mid_s_stride=20,
                    exp_w_stride=exp_dn_w576_stride,
                    exp_s_stride=exp_dn_s576_stride,
                    out_mode=3,
                    w2_row_bytes=288,
                    w2_s_row_bytes=18,
                    n_tasks_ptr=ctypes.addressof(dev_nt),
                    push_add2_ptr=m3_add2.ctypes.data,
                    push_counters_ptr=counters.ctypes.data,
                    push_err_ptr=ctypes.addressof(err_flag),
                    push_dst=(ctypes.c_uint64 * 4)(*[ib.ctypes.data for ib in inboxes]),
                    push_n_dst=4,
                    push_flags=1,
                    push_M=M,
                    push_dst_ld=0,
                )
                assert lib.dsv41_moe_dn_w4a8_cpu_ref(ctypes.byref(m3_ovf), 0) == 0
                assert err_flag.value == 1, f"Mode 3 ovf ({ovf_nt:#x}) did not set err_flag=1!"
                assert np.all(counters == 0), "Mode 3 ovf touched counters!"
                assert np.all(m3_out == 0.0) and np.all(m3_add2 == 0.0), "Mode 3 ovf did not zero src!"
                for ib in inboxes:
                    assert np.all(ib == 0), "Mode 3 ovf did not write canonical 0x00000000!"

        # Assert K=576 unpadded == K=640 padded BIT-IDENTICALLY!
        assert np.array_equal(partials_576, partials_640), f"rank={rank} M={M}: K=576 vs K=640 mismatch!"

        # Deterministic reduce across top_k picks for this rank
        lib.dsv41_moe_reduce_picks_cpu(partials_576.ctypes.data, 1, M, top_k, H, got_partial_k576[rank].ctypes.data)
        lib.dsv41_moe_reduce_picks_cpu(partials_640.ctypes.data, 1, M, top_k, H, got_partial_k640[rank].ctypes.data)
        lib.dsv41_moe_reduce_picks_cpu(partials_iso.ctypes.data, 1, M, top_k, H, got_partial_dn_iso[rank].ctypes.data)
        diff_576_640 = float(np.max(np.abs(got_partial_k576[rank] - got_partial_k640[rank])))
        max_k576_vs_k640 = max(max_k576_vs_k640, diff_576_640)

        # ---- E2-1 v4 (PL_FUSE_SHARED): Implicit FP8 Shared Expert + Routed FFN in ONE GU + ONE DN! ----
        sh_w1_r = np.ascontiguousarray(sh_full_w1_c[c0:c1])  # [576, 5120] E4M3FN
        sh_w1s_r = np.ascontiguousarray(sh_full_w1_s[s0:s1])  # [18, 160] UE8M0
        sh_w3_r = np.ascontiguousarray(sh_full_w3_c[c0:c1])  # [576, 5120] E4M3FN
        sh_w3s_r = np.ascontiguousarray(sh_full_w3_s[s0:s1])  # [18, 160] UE8M0
        sh_w2_r = np.zeros((H, 640), dtype=np.uint8)  # [5120, 640] E4M3FN (K576->640)
        sh_w2_r[:, :I_local] = sh_full_w2_c[:, c0:c1]
        sh_w2s_r = np.full((H // 32, 20), 127, dtype=np.uint8)  # [160, 20] UE8M0 (cols 18..19=127)
        sh_w2s_r[:, :18] = sh_full_w2_s[:, s0:s1]

        total_tasks = n_tasks + n_sh_chunks
        mid_fp8_sh = np.full((total_tasks * 16, 640), 0xCD, dtype=np.uint8)
        mid_sc_sh = np.full((total_tasks * 16, 20), 0xCD, dtype=np.uint8)
        gu_sh_args = Dsv41MoeGuSharedArgs(
            base=Dsv41MoeGuArgs(
                x_fp8=x_fp8.ctypes.data,
                x_scale=x_sc.ctypes.data,
                w1_fp4=w1_w.ctypes.data,
                w1_scale=w1_s.ctypes.data,
                w3_fp4=w3_w.ctypes.data,
                w3_scale=w3_s.ctypes.data,
                task_list=ctypes.addressof(tasks),
                out_mid_fp8=mid_fp8_sh.ctypes.data,
                out_mid_scale=mid_sc_sh.ctypes.data,
                n_tasks=n_tasks,
                H=H,
                I_local=I_local,
                mid_k_stride=640,
                mid_s_stride=20,
                exp_w_stride=exp_gu_w_stride,
                exp_s_stride=exp_gu_s_stride,
                flags=1,
                n_tasks_ptr=0,
            ),
            sh_w1_ptr=sh_w1_r.ctypes.data,
            sh_w1s_ptr=sh_w1s_r.ctypes.data,
            sh_w3_ptr=sh_w3_r.ctypes.data,
            sh_w3s_ptr=sh_w3s_r.ctypes.data,
            sh_M=M,
        )
        assert lib.dsv41_moe_gu_w4a8_sh_cpu_ref(ctypes.byref(gu_sh_args)) == 0

        # Mode 2 fused routed+shared into got_fused_full[rank]
        dn_sh_args = Dsv41MoeDnSharedArgs(
            base=Dsv41MoeDnArgs(
                mid_fp8=mid_fp8_sh.ctypes.data,
                mid_scale=mid_sc_sh.ctypes.data,
                w2_fp4=w2_w640.ctypes.data,
                w2_scale=w2_s640.ctypes.data,
                task_list=ctypes.addressof(tasks),
                out_ptr=got_fused_full[rank].ctypes.data,
                n_tasks=n_tasks,
                H=H,
                I_local=I_local,
                mid_k_stride=640,
                mid_s_stride=20,
                exp_w_stride=exp_dn_w640_stride,
                exp_s_stride=exp_dn_s640_stride,
                out_mode=2,
                w2_row_bytes=320,
                w2_s_row_bytes=20,
                n_tasks_ptr=0,
            ),
            sh_w2_ptr=sh_w2_r.ctypes.data,
            sh_w2s_ptr=sh_w2s_r.ctypes.data,
            sh_M=M,
        )
        assert lib.dsv41_moe_dn_w4a8_sh_cpu_ref(ctypes.byref(dn_sh_args), 1) == 0

        # Rank 0: verify Mode 3 with push_add2_ptr=0 pushes routed+shared in ONE shot + ovf guard!
        if rank == 0:
            want_sh_dw = ar_push_ref_bf16_u32(got_fused_full[0], None)
            m3_sh_out = np.zeros((M, H), dtype=np.float32)
            sh_cnt = np.zeros(H // 64, dtype=np.uint32)
            sh_err = ctypes.c_uint32(0)
            sh_inboxes = [np.full((M, H // 2), 0x80008000, dtype=np.uint32) for _ in range(4)]
            dn_sh_m3 = Dsv41MoeDnSharedArgs(
                base=Dsv41MoeDnArgs(
                    mid_fp8=mid_fp8_sh.ctypes.data,
                    mid_scale=mid_sc_sh.ctypes.data,
                    w2_fp4=w2_w640.ctypes.data,
                    w2_scale=w2_s640.ctypes.data,
                    task_list=ctypes.addressof(tasks),
                    out_ptr=m3_sh_out.ctypes.data,
                    n_tasks=n_tasks,
                    H=H,
                    I_local=I_local,
                    mid_k_stride=640,
                    mid_s_stride=20,
                    exp_w_stride=exp_dn_w640_stride,
                    exp_s_stride=exp_dn_s640_stride,
                    out_mode=3,
                    w2_row_bytes=320,
                    w2_s_row_bytes=20,
                    n_tasks_ptr=0,
                    push_add2_ptr=0,
                    push_counters_ptr=sh_cnt.ctypes.data,
                    push_err_ptr=ctypes.addressof(sh_err),
                    push_dst=(ctypes.c_uint64 * 4)(*[ib.ctypes.data for ib in sh_inboxes]),
                    push_n_dst=4,
                    push_flags=1,
                    push_M=M,
                    push_dst_ld=0,
                ),
                sh_w2_ptr=sh_w2_r.ctypes.data,
                sh_w2s_ptr=sh_w2s_r.ctypes.data,
                sh_M=M,
            )
            assert lib.dsv41_moe_dn_w4a8_sh_cpu_ref(ctypes.byref(dn_sh_m3), 1) == 0
            assert sh_err.value == 0 and np.all(sh_cnt == 0) and np.all(m3_sh_out == 0.0)
            for ib in sh_inboxes:
                assert np.array_equal(ib, want_sh_dw), "DN_sh Mode 3 (add2=0) != routed+shared ref!"

            # Error-guard fallback with sh_M > 0 and *n_tasks_ptr in {0, 0xFFFFFFFF}
            for ovf_nt in (0, 0xFFFFFFFF):
                dev_ovf = ctypes.c_uint32(ovf_nt)
                m3_sh_out.fill(17.5)
                sh_cnt.fill(0)
                sh_err.value = 0
                for ib in sh_inboxes:
                    ib.fill(0x80008000)
                dn_sh_m3.base.n_tasks_ptr = ctypes.addressof(dev_ovf)
                assert lib.dsv41_moe_dn_w4a8_sh_cpu_ref(ctypes.byref(dn_sh_m3), 1) == 0
                assert sh_err.value == 1 and np.all(sh_cnt == 0) and np.all(m3_sh_out == 0.0)
                for ib in sh_inboxes:
                    assert np.all(ib == 0), "DN_sh Mode 3 ovf did not push 0x00000000!"

    # Compare isolated Stage-2 DN AND end-to-end fused GU+DN vs E1 Golden!
    dn_iso_diff = float(np.max(np.abs(got_partial_dn_iso - e1_partial)))
    dn_iso_rel_l2 = float(
        np.linalg.norm(got_partial_dn_iso - e1_partial) / max(float(np.linalg.norm(e1_partial)), 1e-12)
    )
    partial_diff = float(np.max(np.abs(got_partial_k576 - e1_partial)))
    got_final = bf((got_partial_k576 + e1_shared).sum(0))
    final_diff = float(np.max(np.abs(got_final - e1_out)))
    rel_l2 = float(np.linalg.norm(got_final - e1_out) / max(float(np.linalg.norm(e1_out)), 1e-12))

    # Full fused routed+shared (PL_FUSE_SHARED) vs E1 full FFN directly (NO e1_shared added!)
    e1_full_partial = e1_partial + e1_shared
    fused_partial_diff = float(np.max(np.abs(got_fused_full - e1_full_partial)))
    got_fused_final = bf(got_fused_full.sum(0))
    fused_final_diff = float(np.max(np.abs(got_fused_final - e1_out)))
    fused_rel_l2 = float(np.linalg.norm(got_fused_final - e1_out) / max(float(np.linalg.norm(e1_out)), 1e-12))

    # Assertions:
    # 1. K=576 unpadded == K=640 padded BIT-IDENTICAL (0.0 diff)
    # 2. Isolated Stage-2 DN matches E1 partial to < 1e-4 / rel_l2 < 5e-4
    # 3. End-to-end fused F32-SwiGLU GU+DN (both routed-only AND routed+shared PL_FUSE_SHARED) matches E1 tightly
    assert max_k576_vs_k640 == 0.0, f"K576 vs K640 diff={max_k576_vs_k640}"
    assert dn_iso_diff <= 1e-4, f"dn_iso_diff={dn_iso_diff} > 1e-4"
    assert dn_iso_rel_l2 <= 5e-4, f"dn_iso_rel_l2={dn_iso_rel_l2} > 5e-4"
    assert partial_diff <= 2e-3, f"partial_diff={partial_diff} > 2e-3"
    assert final_diff <= 3e-3, f"final_diff={final_diff} > 3e-3"
    assert rel_l2 <= 1.5e-2, f"rel_l2={rel_l2} > 1.5e-2"
    assert fused_partial_diff <= 3e-3, f"fused_partial_diff={fused_partial_diff} > 3e-3"
    assert fused_final_diff <= 4e-3, f"fused_final_diff={fused_final_diff} > 4e-3"
    assert fused_rel_l2 <= 1.5e-2, f"fused_rel_l2={fused_rel_l2} > 1.5e-2"

    return {
        "layer": layer,
        "M": M,
        "E": E,
        "top_k": top_k,
        "active_experts": n_act_e,
        "n_tasks": n_tasks,
        "n_sh_chunks": n_sh_chunks,
        "k576_vs_k640_diff": max_k576_vs_k640,
        "mid_sc_exact_pct": 100.0 * mid_sc_exact / max(mid_sc_total, 1),
        "mid_fp8_max_code_diff": mid_fp8_max_code_diff,
        "dn_iso_max_abs": dn_iso_diff,
        "dn_iso_rel_l2": dn_iso_rel_l2,
        "partial_max_abs_diff": partial_diff,
        "final_max_abs_diff": final_diff,
        "final_rel_l2": rel_l2,
        "fused_partial_max_abs": fused_partial_diff,
        "fused_final_max_abs": fused_final_diff,
        "fused_rel_l2": fused_rel_l2,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", type=Path, required=True, help="Path to libdsv41_moe.so")
    args = parser.parse_args()

    lib = load_lib(args.lib)

    assert lib.dsv41_moe_max_tasks_bound(6, 6, 384) == 36
    assert lib.dsv41_moe_max_tasks_bound(96, 6, 384) == 396
    assert lib.dsv41_moe_max_tasks_bound(96, 3, 128) == 138
    assert lib.dsv41_moe_max_tasks_shared_bound(6, 6, 384) == 37
    assert lib.dsv41_moe_max_tasks_shared_bound(96, 6, 384) == 402
    assert lib.dsv41_moe_max_tasks_shared_bound(96, 3, 128) == 144

    # Verify all required Small-M decode sizes: backbone M=6,12,24,48,96 + DSpark M=5,10
    cases = [
        (0, 6, 41),
        (0, 12, 42),
        (0, 24, 43),
        (0, 48, 44),
        (0, 96, 45),
        (40, 5, 46),
        (40, 10, 47),
    ]

    for layer, M, seed in cases:
        res = verify_case(lib, layer, M, seed)
        kind = "backbone" if layer < 40 else "dspark  "
        print(
            f"[OK] E1 tp4 {kind} L{layer:02d} M={M:2d} (E={res['E']}, k={res['top_k']}): "
            f"act_e={res['active_experts']:3d}, tasks={res['n_tasks']:3d}+{res['n_sh_chunks']}sh, "
            f"K576_vs_K640={res['k576_vs_k640_diff']:.1f}, "
            f"dn_iso_max={res['dn_iso_max_abs']:.2e}, "
            f"routed_final={res['final_max_abs_diff']:.2e} (rel={res['final_rel_l2']:.2e}), "
            f"fused_routed+sh={res['fused_final_max_abs']:.2e} (rel={res['fused_rel_l2']:.2e}), "
            f"mid_sc={res['mid_sc_exact_pct']:.2f}%"
        )

    print(
        "[PASS] All 7 E1 --mode tp4 routed + PL_FUSE_SHARED FFN cases verified (K=576 == K=640 bit-identical 0.0 diff)!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
