# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU-only unit test of the hot-swap core (hotswap/hotswap_core.asm).

Links the core with a mock backend (hs_mock.asm) into a shared object and drives it with
ctypes: bundle validation (every rule, one planted violation each), the static-gate receipt,
golden registration, staging, the commit sequence and what is published when, rollback and its
failure semantics, cell reuse, slot-table capacity, backend failures, queue kinds and backend
capabilities, per-launch LDS, and a stage/commit round trip for each of the eight GPU targets.

Concurrency (several threads inside the core at once): a dispatch is held right after it loaded
the published epoch, and at the backend's enqueue, while the control thread swaps and releases;
an A -> B -> A table reuse under a held reader; a dispatch held under hs_rollback_all and under
hs_quiesce, an hs_sync under hs_seal; the control thread held inside a swap, after its drain and
before its publication, while a dispatch arrives; and stress runs with one and three native
dispatch loops. The mock backend counts what must never happen (hs_mock.asm): a dispatch of an
unpublished image, overlapping operations, an image dispatched since the last drain in a cell
that can be reused. The same scenarios are run against a build without the admission gate
(-DHS_TEST_UNGATED), where they MUST show the violation, so the tests are known to see it.

Needs nasm, GNU ld, llvm-mc and llvm-objdump; no GPU.
"""

import ctypes
import hashlib
import mmap
import os
import random
import struct
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "toolchain" / "verify"))
import kbundle

NASM = os.environ.get("NASM", "nasm")
LLVM = Path(os.environ.get("LLVM", "/opt/rocm/llvm/bin"))
OBJDUMP = str(LLVM / "llvm-objdump")
BUILD = Path(os.environ.get("HS_TEST_BUILD", ROOT / "hotswap" / "build"))
KERNEL_DIR = ROOT / "arch" / "gfx1201" / "tests" / "hotswap"
CONTRACT = 0x48530001
GPU_BASE = 0x0000_2000_0000_0000
PAGE = 4096
OPS = {1: "flush", 2: "drain", 3: "invalidate", 4: "icache", 5: "rebind", 6: "enqueue", 7: "sync", 8: "protect"}
# hook points: HS_TP_ENQUEUE_LOADED in the core, MOCK_TP_BACKEND + operation in the mock backend
TP_ENQUEUE_LOADED, TP_VALIDATE_SIZED, TP_BACKEND = 1, 2, 0x10
TP_BACKEND_ICACHE, TP_BACKEND_ENQUEUE, TP_BACKEND_SYNC = TP_BACKEND + 4, TP_BACKEND + 6, TP_BACKEND + 7
COUNTERS = ("hs_mock_stale", "hs_mock_overlap", "hs_mock_midseq", "hs_mock_unproved", "hs_mock_loop_failures")
AUTO = object()
HOOK = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_void_p)


def build_lib(tag: str, defines: tuple = ()) -> ctypes.CDLL:
    out = BUILD / tag
    out.mkdir(parents=True, exist_ok=True)
    inc = ["-I", str(ROOT / "hotswap") + "/"]
    for src in ("hotswap_core.asm", "tests/hs_mock.asm"):
        obj = out / (Path(src).stem + ".o")
        cmd = [NASM, *inc, *defines, "-Wall", "-Werror", "-w-reloc-rel", "-w-reloc-abs", "-f", "elf64"]
        subprocess.check_call([*cmd, str(ROOT / "hotswap" / src), "-o", str(obj)])
    so = out / "libhs_test.so"
    objs = [str(out / "hotswap_core.o"), str(out / "hs_mock.o")]
    subprocess.check_call(["ld", "-shared", "-Bsymbolic", "-z", "noexecstack", "-o", str(so), *objs])
    lib = ctypes.CDLL(str(so))
    i64, u64, u32, vp = ctypes.c_int64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p
    for name, args in {
        "hs_init": (vp, vp), "hs_golden": (vp, u32, vp, u64, vp), "hs_seal": (vp,),
        "hs_stage": (vp, u32, vp, u64, vp), "hs_commit": (vp, u32, u64), "hs_rollback": (vp, u32),
        "hs_rollback_all": (vp,), "hs_quiesce": (vp,), "hs_release": (vp, u64),
        "hs_enqueue": (vp, u32, u64, u32, ctypes.c_int32, u32), "hs_sync": (vp,),
        "hs_validate_image": (vp, vp, u64, u32, u32, vp), "hs_mock_dispatch_loop": (vp, u32, vp),
    }.items():  # fmt: skip
        getattr(lib, name).argtypes = args
        getattr(lib, name).restype = i64
    lib.hs_entry.argtypes, lib.hs_entry.restype = (vp, u32), u64
    lib.hs_image_crc.argtypes, lib.hs_image_crc.restype = (vp, u64), u32
    lib.hs_sha256.argtypes, lib.hs_sha256.restype = (ctypes.c_char_p, u64, ctypes.c_char_p), None
    lib.hs_sha256_x.argtypes, lib.hs_sha256_x.restype = (ctypes.c_char_p, u64, ctypes.c_char_p, u32), None
    lib.hs_cpu_features.argtypes, lib.hs_cpu_features.restype = (), u32
    arr = (u64 * 800).in_dll(lib, "hs_layout")
    lib.L = {}
    i = 0
    while arr[i]:
        lib.L[ctypes.string_at(arr[i]).decode()] = i64(arr[i + 1]).value
        i += 2
    return lib


def assemble(tgt: kbundle.Target, src: Path | str, symbol: str, out: Path) -> tuple[bytes, bytes]:
    out.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(src, Path):
        text, src = src, out.with_suffix(".s")
        src.write_text(text)
    cmd = [str(LLVM / "llvm-mc"), "-triple=amdgcn-amd-amdhsa", f"-mcpu={tgt.name}", *tgt.mc_attrs, "-filetype=obj"]
    subprocess.check_call([*cmd, str(src), "-o", str(out)])
    return kbundle.elf_code_object(out.read_bytes(), symbol)


def tiny_kernel(
    tgt: kbundle.Target, lds: int = 0, scratch: int = 0, vgprs: int = 8, sgprs: int = 8, body: str = "s_nop 0"
) -> str:
    extra = ".amdhsa_accum_offset 8" if tgt.rsrc3_kind == kbundle.KB_R3_ACCUM else ""
    if tgt.rsrc3_kind == kbundle.KB_R3_INST_PREF:
        extra = ".amdhsa_inst_pref_size 1"
    return f"""
        .text
        .globl k_tiny
        .p2align 8
        .type k_tiny,@function
k_tiny:
        {body}
        s_endpgm
.Lend:
        .size k_tiny, .Lend-k_tiny
        .rodata
        .p2align 6
        .amdhsa_kernel k_tiny
                .amdhsa_group_segment_fixed_size {lds}
                .amdhsa_private_segment_fixed_size {scratch}
                .amdhsa_kernarg_size 16
                .amdhsa_user_sgpr_count 2
                .amdhsa_user_sgpr_kernarg_segment_ptr 1
                .amdhsa_next_free_vgpr {vgprs}
                .amdhsa_next_free_sgpr {sgprs}
                {extra}
        .end_amdhsa_kernel
"""


def reseal(bundle: bytearray) -> bytes:
    struct.pack_into("<I", bundle, kbundle.KB_CRC_OFF, kbundle.image_crc(bytes(bundle)))
    return bytes(bundle)


def receipt_for(data: bytes, ruleset: int = kbundle.KB_RULESET_HASH, magic: int = kbundle.KR_MAGIC,
                version: int = kbundle.KR_VERSION) -> bytes:  # fmt: skip
    """What the trusted host would hold for `data` had its gate accepted it (this test plays that host)."""
    return kbundle.RECEIPT_STRUCT.pack(magic, version, ruleset, hashlib.sha256(data).digest())


class Fixture:
    """One hot-swap context on anonymous memory, with the mock backend of a target."""

    def __init__(self, lib, backend="hs_mock_backend_1", nslots=None, cells=8, cell_bytes=4 * PAGE, policy=1,
                 ruleset=kbundle.KB_RULESET_HASH, golden_bytes=64 * PAGE, caps=0):  # fmt: skip
        self.lib, self.L = lib, lib.L
        self.ctx = mmap.mmap(-1, (self.L["HSX_BYTES"] + PAGE - 1) & -PAGE)
        self.ctx.write(b"\xa5" * len(self.ctx))  # hs_init must not rely on zeroed memory
        self.golden = mmap.mmap(-1, golden_bytes)
        self.stage = mmap.mmap(-1, cells * cell_bytes)
        self.cell_bytes = cell_bytes
        self.ctx_p = ctypes.addressof(ctypes.c_char.from_buffer(self.ctx))
        self.gold_cpu = ctypes.addressof(ctypes.c_char.from_buffer(self.golden))
        self.stage_cpu = ctypes.addressof(ctypes.c_char.from_buffer(self.stage))
        self.gold_gpu, self.stage_gpu = GPU_BASE, GPU_BASE + 0x1000_0000
        be = ctypes.addressof(ctypes.c_char.in_dll(lib, backend))
        self.cfg = struct.pack(
            "<QQQQQQQQQIIQI4x", be, self.ctx_p, self.gold_cpu, self.gold_gpu, golden_bytes, self.stage_cpu,
            self.stage_gpu, cells * cell_bytes, cell_bytes, nslots or self.L["HS_SLOT_CAP"], policy, ruleset, caps,
        )  # fmt: skip
        assert len(self.cfg) == self.L["HSI_BYTES"]
        self.keep = []
        self.reset_mock()
        # which images were dispatched since the last drain: per context, and this one starts empty
        ctypes.c_uint64.in_dll(lib, "hs_mock_mark_ctx").value = 0
        ctypes.memset(ctypes.addressof(ctypes.c_char.in_dll(lib, "hs_mock_marked")), 0, self.L["HS_CELL_CAP"])

    def counter(self, name: str) -> int:
        return ctypes.c_uint64.in_dll(self.lib, name).value

    def zero_counters(self):
        for name in COUNTERS:
            ctypes.c_uint64.in_dll(self.lib, name).value = 0

    def reset_mock(self):
        ctypes.c_uint64.in_dll(self.lib, "hs_mock_log_len").value = 0
        ctypes.memset(ctypes.addressof(ctypes.c_char.in_dll(self.lib, "hs_mock_ret")), 0, 16 * 8)
        ctypes.c_uint64.in_dll(self.lib, "hs_mock_corrupt").value = 0
        ctypes.c_uint64.in_dll(self.lib, "hs_mock_scribble").value = 0
        (ctypes.c_uint64 * 3).in_dll(self.lib, "hs_mock_replace")[0] = 0

    def fail(self, op: str, status: int = -1):
        num = {v: k for k, v in OPS.items()}[op]
        (ctypes.c_int64 * 16).in_dll(self.lib, "hs_mock_ret")[num] = status

    def log3(self) -> list[tuple[str, int, int]]:
        """Every backend call since the last look: (operation, HSX_ACTIVE at the call, image address for enqueue)."""
        n = min(ctypes.c_uint64.in_dll(self.lib, "hs_mock_log_len").value, 4096)
        raw = (ctypes.c_uint64 * (4 * n)).in_dll(self.lib, "hs_mock_log")
        ctypes.c_uint64.in_dll(self.lib, "hs_mock_log_len").value = 0
        return [(OPS[raw[4 * i]], raw[4 * i + 1], raw[4 * i + 2]) for i in range(n)]

    def log(self) -> list[tuple[str, int]]:
        return [(op, active) for op, active, _va in self.log3()]

    def last(self) -> list[int]:
        return list((ctypes.c_int64 * 8).in_dll(self.lib, "hs_mock_last"))

    def last_record(self) -> dict:
        """The launch record the last dispatch handed to the backend, as it was at that moment."""
        raw = bytes((ctypes.c_uint8 * 128).in_dll(self.lib, "hs_mock_last"))[64:]
        return self.record(raw)

    def stale(self) -> int:
        return ctypes.c_uint64.in_dll(self.lib, "hs_mock_stale").value

    def buf(self, data: bytes | None):
        if data is None:
            return None
        b = ctypes.create_string_buffer(data, len(data))
        self.keep.append(b)
        return ctypes.addressof(b)

    def init(self) -> int:
        return self.lib.hs_init(self.ctx_p, self.cfg)

    def golden_add(self, slot, data, receipt=AUTO) -> int:
        receipt = receipt_for(data) if receipt is AUTO else receipt
        return self.lib.hs_golden(self.ctx_p, slot, self.buf(data), len(data), self.buf(receipt))

    def seal(self) -> int:
        return self.lib.hs_seal(self.ctx_p)

    def stage_add(self, slot, data, receipt=AUTO) -> int:
        receipt = receipt_for(data) if receipt is AUTO else receipt
        return self.lib.hs_stage(self.ctx_p, slot, self.buf(data), len(data), self.buf(receipt))

    def commit(self, slot, image) -> int:
        return self.lib.hs_commit(self.ctx_p, slot, image)

    def release(self, image) -> int:
        return self.lib.hs_release(self.ctx_p, image)

    def enqueue(self, slot, n=1003, barrier=-1, lds=0, kernarg=0x1234000) -> int:
        return self.lib.hs_enqueue(self.ctx_p, slot, kernarg, n, barrier, lds)

    def validate(self, data, slot=0, kind=kbundle.KB_F_CANDIDATE, receipt=AUTO) -> int:
        receipt = receipt_for(data) if receipt is AUTO else receipt
        return self.lib.hs_validate_image(self.ctx_p, self.buf(data), len(data), slot, kind, self.buf(receipt))

    def q(self, off: int) -> int:
        return struct.unpack_from("<Q", self.ctx, off)[0]

    def d(self, off: int) -> int:
        return struct.unpack_from("<I", self.ctx, off)[0]

    def active(self) -> int:
        return self.q(self.L["HSX_ACTIVE"])

    def table(self, name: str) -> int:
        return self.ctx_p + self.L[name]

    @staticmethod
    def record(raw: bytes) -> dict:
        f = struct.unpack_from("<QQIIIIIIIBBHIIII", raw)
        keys = (
            "va generation rsrc1 rsrc2 rsrc3 lds wg grid_mul grid_shr barrier wave flags kernarg scratch cell lds_dyn"
        )
        return dict(zip(keys.split(), f))

    def entry(self, slot: int) -> dict:
        p = self.lib.hs_entry(self.ctx_p, slot)
        if not p:
            return {}
        return dict(self.record(ctypes.string_at(p, self.L["HSE_BYTES"])), ptr=p)

    def cell_state(self, idx: int) -> int:
        return self.d(self.L["HSX_CELLS"] + idx * self.L["HSC_BYTES"] + self.L["HSC_STATE"])

    def reg(self, slot: int, field: str) -> int:
        off = self.L["HSX_REG"] + slot * self.L["HSR_BYTES"] + self.L[field]
        return self.q(off) if field == "HSR_GOLDEN_VA" else self.d(off)

    def cell_va(self, idx: int) -> int:
        return self.stage_gpu + idx * self.cell_bytes

    def state_of(self, image: int) -> int:
        """Cell state of a staged image, by its address."""
        return self.cell_state((image - self.stage_gpu) // self.cell_bytes)

    def stage_mem(self, idx: int, n: int) -> bytes:
        return self.stage[idx * self.cell_bytes : idx * self.cell_bytes + n]


class Hold:
    """Holds the thread that reaches a hook point of the library until the test lets it go."""

    def __init__(self, lib, point, on_reach=None):
        self.lib, self.point, self.on_reach = lib, point, on_reach
        self.reached, self.go, self.armed = threading.Event(), threading.Event(), True
        self.cb = HOOK(self.hook)
        ctypes.c_void_p.in_dll(lib, "hs_test_hook").value = ctypes.cast(self.cb, ctypes.c_void_p).value

    def hook(self, point, _ctx):
        if point == self.point and self.armed:
            self.armed = False
            if self.on_reach:
                self.on_reach()
            self.reached.set()
            self.go.wait(30)

    def remove(self):
        ctypes.c_void_p.in_dll(self.lib, "hs_test_hook").value = None


def run_held(fx, point, control, on_reach=None, slot=0, gated=True, held=None):
    """One call (`held`; by default a dispatch of `slot`) is held at `point`; meanwhile another thread runs `control`.

    Returns what an observer saw while the first call was still held (with the gate: after a quarter of a
    second, during which the other thread must not get anywhere; without it: once the other thread is
    done), and the results of both after the first call was let go.
    """
    hold = Hold(fx.lib, point, on_reach)
    out = {}
    first = threading.Thread(target=lambda: out.__setitem__("held", (held or (lambda: fx.enqueue(slot)))()))
    first.start()
    assert hold.reached.wait(30), "the call that was to be held never reached the hook point"
    ctl = threading.Thread(target=lambda: out.__setitem__("control", control()))
    ctl.start()
    ctl.join(0.25 if gated else 30)
    seen = {
        "control_done": not ctl.is_alive(),
        "active": fx.active(),
        "epoch": fx.q(fx.L["HSX_EPOCH_SEQ"]),
        "closing": fx.d(fx.L["HSX_CLOSING"]),
        "gate": fx.d(fx.L["HSX_GATE"]),
        "held": first.is_alive(),
    }
    hold.go.set()
    first.join(30)
    ctl.join(30)
    hold.remove()
    assert not first.is_alive() and not ctl.is_alive(), "a thread is stuck"
    assert seen["held"], "the first call was not held while the other thread ran"
    return seen, out


def concurrency(lib, gen, gated: bool) -> int:
    """Held-thread scenarios. gated=False is the negative control: the violations must be seen."""
    L = lib.L
    g0, g1, g2 = gen(0), gen(1), gen(2)
    what = "gated" if gated else "ungated (negative control)"
    checks = 0

    # --- the race of the review: a dispatch of the outgoing image, held while the slot is swapped and the
    #     old cell is released ---------------------------------------------------------------------------------
    for point in (TP_ENQUEUE_LOADED, TP_BACKEND_ENQUEUE):
        fx = Fixture(lib)
        ctypes.c_uint64.in_dll(lib, "hs_mock_stale").value = 0
        assert fx.init() == 0 and fx.golden_add(0, g0) > 0 and fx.seal() == 0
        img1, img2 = fx.stage_add(0, g1), fx.stage_add(0, g2)
        assert fx.commit(0, img1) == 0
        before = fx.active()
        fx.log()

        def swap_and_release(fx=fx, img1=img1, img2=img2):
            return fx.commit(0, img2), fx.release(img1)

        seen, out = run_held(fx, point, swap_and_release, gated=gated)
        ops = fx.log3()
        names = [op for op, _a, _va in ops]
        i_enq, i_drain = names.index("enqueue"), names.index("drain")
        assert out == {"held": 0, "control": (0, 0)}, (what, point, out)
        if gated:
            # the swap waited for the dispatch: nothing drained, published or released while it was held
            assert not seen["control_done"] and seen["active"] == before and seen["closing"] == 1, (point, seen)
            assert i_enq < i_drain, f"point {point}: the outgoing image was queued behind the drain: {names}"
            assert ops[i_enq][1] == before and ops[i_enq][2] == img1 and fx.last_record()["generation"] == 1
            assert fx.stale() == 0 and fx.active() != before and fx.entry(0)["va"] == img2
            assert fx.cell_state(0) == L["HSC_FREE"], "the retired image is released after the swap"
        else:
            # without the gate the swap and the release complete under the held dispatch, which then queues
            # a packet for a cell that is already free: exactly the defect
            assert seen["control_done"] and seen["active"] != before, (point, seen)
            assert i_drain < i_enq and ops[i_enq][2] == img1 and fx.stale() == 1, (point, names, fx.stale())
        checks += 1

    # --- A -> B -> A: a reader holds table A while two commits cycle it through the spare -------------------
    fx = Fixture(lib)
    ctypes.c_uint64.in_dll(lib, "hs_mock_stale").value = 0
    assert fx.init() == 0 and fx.golden_add(0, g0) > 0 and fx.seal() == 0
    va0 = fx.entry(0)["va"]
    img1, img2 = fx.stage_add(0, g1), fx.stage_add(0, g2)
    table_a, epoch = fx.active(), fx.q(L["HSX_EPOCH_SEQ"])
    assert table_a == fx.table("HSX_TBL_A")
    fx.log()
    snap = {}

    def remember():
        snap["a"] = bytes(fx.ctx[L["HSX_TBL_A"] : L["HSX_TBL_A"] + L["HST_BYTES"]])

    seen, out = run_held(fx, TP_ENQUEUE_LOADED, lambda: (fx.commit(0, img1), fx.commit(0, img2)), remember, gated=gated)
    rec = fx.last_record()
    assert out == {"held": 0, "control": (0, 0)} and fx.active() == table_a, (what, out)
    if gated:
        assert not seen["control_done"] and seen["closing"] == 1, seen
        assert (seen["active"], seen["epoch"]) == (table_a, epoch), "a commit went through under the held reader"
        # the reader dispatched the image of the epoch it loaded, from a table nobody rewrote under it
        assert (rec["va"], rec["generation"], rec["rsrc1"]) == (va0, 0, 0xE00F0000), rec
        assert fx.stale() == 0
        first = [op for op, _a, _va in fx.log3()]
        assert first.index("enqueue") < first.index("drain")
    else:
        # A is published again, two epochs later, rewritten
        assert seen["control_done"] and (seen["active"], seen["epoch"]) == (table_a, epoch + 2), seen
        now = bytes(fx.ctx[L["HSX_TBL_A"] : L["HSX_TBL_A"] + L["HST_BYTES"]])
        assert now != snap["a"] and rec["generation"] == 2 and rec["va"] == img2, (
            "the negative control did not show the rewritten table",
            rec,
        )
    checks += 1

    # --- hs_rollback_all under a held dispatch: the golden table is published only after the dispatch left ---
    fx = Fixture(lib)
    ctypes.c_uint64.in_dll(lib, "hs_mock_stale").value = 0
    assert fx.init() == 0 and fx.golden_add(0, g0) > 0 and fx.seal() == 0
    img1 = fx.stage_add(0, g1)
    assert fx.commit(0, img1) == 0
    before = fx.active()
    fx.log()
    seen, out = run_held(
        fx, TP_BACKEND_ENQUEUE, lambda: (fx.lib.hs_rollback_all(fx.ctx_p), fx.release(img1)), gated=gated
    )
    ops = fx.log3()
    names = [op for op, _a, _va in ops]
    assert out == {"held": 0, "control": (0, 0)}, (what, out)
    if gated:
        assert not seen["control_done"] and seen["active"] == before and seen["closing"] == 1, seen
        assert names.index("enqueue") < names.index("drain") and fx.stale() == 0
    else:
        assert seen["control_done"] and seen["active"] == fx.table("HSX_TBL_GOLDEN") and fx.stale() == 1
    checks += 1

    # --- hs_quiesce under a held dispatch: its drain is a backend operation like any other --------------------
    fx = Fixture(lib)
    assert fx.init() == 0 and fx.golden_add(0, g0) > 0 and fx.seal() == 0
    img1 = fx.stage_add(0, g1)
    assert fx.commit(0, img1) == 0
    fx.log()
    fx.zero_counters()
    seen, out = run_held(fx, TP_BACKEND_ENQUEUE, lambda: fx.lib.hs_quiesce(fx.ctx_p), gated=gated)
    names = [op for op, _a, _va in fx.log3()]
    assert out == {"held": 0, "control": 0}, (what, out)
    if gated:
        assert not seen["control_done"] and seen["closing"] == 1, seen
        assert names.index("enqueue") < names.index("drain") and fx.counter("hs_mock_overlap") == 0, names
    else:
        assert seen["control_done"] and fx.counter("hs_mock_overlap") >= 1, (seen, fx.counter("hs_mock_overlap"))
    checks += 1

    # --- hs_seal under a held hs_sync: the first publication waits for the operation that is inside -----------
    fx = Fixture(lib)
    assert fx.init() == 0 and fx.golden_add(0, g0) > 0
    fx.log()
    fx.zero_counters()
    seen, out = run_held(fx, TP_BACKEND_SYNC, fx.seal, gated=gated, held=lambda: fx.lib.hs_sync(fx.ctx_p))
    names = [op for op, _a, _va in fx.log3()]
    assert out == {"held": 0, "control": 0} and fx.active() == fx.table("HSX_TBL_A"), (what, out)
    if gated:
        assert not seen["control_done"] and (seen["active"], seen["closing"]) == (0, 1), seen
        assert names.index("sync") < names.index("drain") and fx.counter("hs_mock_overlap") == 0, names
    else:
        assert seen["control_done"] and seen["active"] == fx.table("HSX_TBL_A"), seen
        assert fx.counter("hs_mock_overlap") >= 1
    checks += 1

    # --- the control thread held inside a swap, after its drain and before its publication: a dispatch that
    #     arrives now waits, and then launches the image the swap published. (A swap that reopened admission
    #     here would queue the outgoing image behind the drain that was to prove it idle.) ----------------------
    for _ in range(6 if gated else 1):
        fx = Fixture(lib)
        assert fx.init() == 0 and fx.golden_add(0, g0) > 0 and fx.seal() == 0
        img1, img2 = fx.stage_add(0, g1), fx.stage_add(0, g2)
        assert fx.commit(0, img1) == 0
        before = fx.active()
        fx.log()
        fx.zero_counters()
        seen, out = run_held(
            fx,
            TP_BACKEND_ICACHE,
            lambda fx=fx: fx.enqueue(0),
            gated=gated,
            held=lambda fx=fx, img2=img2: fx.commit(0, img2),
        )
        ops = fx.log3()
        names = [op for op, _a, _va in ops]
        rec = fx.last_record()
        assert out == {"held": 0, "control": 0} and fx.entry(0)["va"] == img2, (what, out)
        assert fx.lib.hs_sync(fx.ctx_p) == 0  # one more operation: the mock looks at every cell on entry
        if gated:
            assert not seen["control_done"] and (seen["gate"], seen["closing"], seen["active"]) == (1, 1, before), seen
            assert names.index("icache") < names.index("enqueue"), names
            i_enq = names.index("enqueue")
            assert ops[i_enq][1] == fx.active() != before and ops[i_enq][2] == img2 and rec["generation"] == 2, rec
            assert fx.stale() == 0 and fx.counter("hs_mock_unproved") == 0
            assert fx.state_of(img1) == L["HSC_RETIRED"] and fx.release(img1) == 0
        else:
            # the dispatch went in behind the drain and queued the outgoing image, whose cell is then retired
            assert seen["control_done"] and names.index("drain") < names.index("enqueue") < names.index("icache"), names
            assert rec["generation"] == 1 and rec["va"] == img1 and fx.counter("hs_mock_unproved") >= 1, rec
    checks += 1
    return checks


def stress(lib, gen, swaps: int = 3000, dispatchers: int = 1) -> str:
    """Dispatch threads that never leave native code, against stage / commit / release / rollback."""
    L = lib.L
    fx = Fixture(lib, cells=8)
    u64 = ctypes.c_uint64
    fx.zero_counters()
    images = [gen(1), gen(2)]
    assert fx.init() == 0 and fx.golden_add(0, gen(0)) > 0 and fx.seal() == 0
    stop, made = u64(0), []
    lib.hs_mock_dispatch_loop.argtypes = (ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p)
    threads = [
        threading.Thread(target=lambda: made.append(lib.hs_mock_dispatch_loop(fx.ctx_p, 0, ctypes.addressof(stop))))
        for _ in range(dispatchers)
    ]
    for t in threads:
        t.start()
    prev = 0
    try:
        for i in range(swaps):
            image = fx.stage_add(0, images[i % 2])
            assert image > 0 and fx.commit(0, image) == 0, (i, image)
            if prev:
                assert fx.release(prev) == 0, i
            prev = image
            if i % 7 == 6:  # back to the golden: one slot, or every slot at once
                rc = lib.hs_rollback_all(fx.ctx_p) if i % 2 else lib.hs_rollback(fx.ctx_p, 0)
                assert rc == 0 and fx.release(prev) == 0, (i, rc)
                prev = 0
            if i % 64 == 0:
                fx.log()
    finally:
        stop.value = 1
        for t in threads:
            t.join(60)
    assert not any(t.is_alive() for t in threads), "a dispatch loop is stuck"
    seen = {name: fx.counter(name) for name in COUNTERS}
    assert len(made) == dispatchers and min(made) > 0 and sum(made) > swaps, f"dispatches {made} beside {swaps} swaps"
    assert seen["hs_mock_loop_failures"] == 0, f"{seen['hs_mock_loop_failures']} dispatches failed during the swaps"
    assert seen["hs_mock_stale"] == 0, f"{seen['hs_mock_stale']} dispatches of an image that was not published"
    assert seen["hs_mock_overlap"] == 0, f"{seen['hs_mock_overlap']} backend operations ran beside another one"
    assert seen["hs_mock_midseq"] == 0, f"{seen['hs_mock_midseq']} dispatches inside a control sequence"
    assert seen["hs_mock_unproved"] == 0, (
        f"{seen['hs_mock_unproved']} operations with a dispatched, undrained image in a reusable cell"
    )
    assert fx.d(L["HSX_GATE"]) == 0 and fx.d(L["HSX_CLOSING"]) == 0
    fx.log()
    return f"{swaps} swaps against {sum(made)} concurrent dispatches on {dispatchers} thread{'s' * (dispatchers > 1)}"


def main() -> None:
    lib = build_lib("cap256", ("-DHS_TEST_HOOKS",))
    L = lib.L
    E = {k[5:]: v for k, v in L.items() if k.startswith("HS_E_")}
    C = {n: L[f"HSC_{n}"] for n in ("FREE", "STAGED", "ACTIVE", "RETIRED", "DRAINING")}
    g1201 = kbundle.TARGETS["gfx1201"]

    # --- 1. the NASM and Python definitions of the bundle, the receipt and the target table agree ---------
    for i, field in enumerate(kbundle.HDR_FIELDS):
        off = kbundle.KB_HDR_OFF + struct.calcsize("<" + kbundle.HDR_STRUCT.format[1:][: len(_fmt_prefix(i))])
        assert off == L[_NASM_NAME[field]], (field, hex(off), hex(L[_NASM_NAME[field]]))
    rows = ctypes.string_at(ctypes.addressof(ctypes.c_char.in_dll(lib, "kb_targets")), 8 * L["KBT_BYTES"])
    for t in kbundle.TARGETS.values():
        assert rows[(t.ident - 1) * 64 : t.ident * 64] == t.row(), f"kb_targets row for {t.name} differs"
    assert L["HS_SLOT_CAP"] >= 256 and L["KB_MAGIC"] == kbundle.KB_MAGIC and L["KB_GUARD_BYTES"] == 4096
    assert L["KB_RULESET_HASH"] == kbundle.KB_RULESET_HASH - (1 << 64 if kbundle.KB_RULESET_HASH >> 63 else 0), (
        "kbundle.inc and kbundle.py name different rule sets"
    )
    assert (L["KR_MAGIC"], L["KR_VERSION"], L["KR_BYTES"]) == (kbundle.KR_MAGIC, kbundle.KR_VERSION, kbundle.KR_BYTES)
    assert (L["KR_MAGIC_OFF"], L["KR_VERSION_OFF"], L["KR_RULESET"], L["KR_DIGEST"]) == (0, 4, 8, 16)
    assert (L["KB_F_GOLDEN"], L["KB_F_CANDIDATE"], L["KB_F_NONCANONICAL"], L["KB_F_KNOWN"]) == (
        kbundle.KB_F_GOLDEN, kbundle.KB_F_CANDIDATE, kbundle.KB_F_NONCANONICAL, kbundle.KB_F_KNOWN)  # fmt: skip
    assert (L["KB_Q_PM4"], L["KB_Q_AQL"]) == (kbundle.KB_Q_PM4, kbundle.KB_Q_AQL)
    assert [L[f"HSB_CAP_{n}"] for n in ("RSRC3", "HDP", "CODE_RO", "LDS_DYN", "SCRATCH")] == [
        kbundle.CAP_RSRC3, kbundle.CAP_HDP, kbundle.CAP_CODE_RO, kbundle.CAP_LDS_DYN, kbundle.CAP_SCRATCH]  # fmt: skip
    assert L["KB_USER_SGPRS_KERNARG"] == kbundle.KB_USER_SGPRS_KERNARG
    # hs_sha256 against hashlib: as the processor allows, and both ways of compressing a block by name (the
    # scalar rounds, and the SHA extensions where this processor has them)
    cpu = lib.hs_cpu_features()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        flags = cpuinfo.read_text().split("flags", 1)[-1].split("\n", 1)[0].split()
        assert bool(cpu & L["HS_CPU_SHA"]) == ({"sha_ni", "ssse3", "sse4_1", "sse4_2"} <= set(flags)), (
            "hs_cpu_features disagrees with the kernel about the SHA extensions"
        )
        assert bool(cpu & L["HS_CPU_SSE42"]) == ({"sse4_1", "sse4_2"} <= set(flags)), (
            "hs_cpu_features disagrees with the kernel about SSE4.1 / SSE4.2"
        )
    # The loader needs crc32 and movntdqa: hs_init refuses a processor without them, with a status, before
    # anything executes one. (The unit-test build can mask what hs_cpu_features reports.)
    assert cpu & L["HS_CPU_SSE42"], "this test needs a host with SSE4.2"
    test_cpu = ctypes.c_uint32.in_dll(lib, "hs_test_cpu")
    for mask in (0, L["HS_CPU_SHA"]):
        test_cpu.value = mask
        assert lib.hs_cpu_features() == cpu & mask
        assert Fixture(lib).init() == E["CPU"], "hs_init accepted a processor without SSE4.2"
    test_cpu.value = L["HS_CPU_SSE42"]  # no SHA extensions: the scalar rounds, found by hs_init itself
    plain = Fixture(lib)
    assert plain.init() == 0 and plain.d(L["HSX_CPU"]) == L["HS_CPU_SSE42"]
    test_cpu.value = 0xFFFFFFFF
    assert lib.hs_cpu_features() == cpu
    sha_ways = sorted({0, cpu & L["HS_CPU_SHA"]})
    for n in (0, 1, 55, 56, 63, 64, 65, 119, 120, 127, 128, 1000, 4097):
        data, out = os.urandom(n), ctypes.create_string_buffer(32)
        lib.hs_sha256(data, n, out)
        assert out.raw == hashlib.sha256(data).digest(), f"SHA-256 of {n} bytes: asm != python"
        for way in sha_ways:
            ctypes.memset(out, 0, 32)
            lib.hs_sha256_x(data, n, out, way)
            assert out.raw == hashlib.sha256(data).digest(), f"SHA-256 of {n} bytes, extensions {way}: asm != python"

    # --- bundles of the test generations (gfx1201) -----------------------------------------------------------
    def gen(n: int, **kw) -> bytes:
        desc, code = assemble(g1201, KERNEL_DIR / f"k_hs_gen{n}.s", f"k_hs_gen{n}", BUILD / f"k_hs_gen{n}.o")
        args = {"golden": n == 0, "generation": n, "slot": kbundle.KB_SLOT_ANY, "contract": CONTRACT, "name": f"k_hs_gen{n}",
                    "wg_size": (256, 64, 128, 64)[n], "grid_shr": (0, 0, 2, 0)[n], "lds_dyn_max": (0, 0, 0, 8192)[n]}  # fmt: skip
        args.update(kw)
        return kbundle.pack_bundle(g1201, desc, code, OBJDUMP, **args)

    g0, g1, g2, g3 = gen(0), gen(1), gen(2), gen(3)
    raw = ctypes.create_string_buffer(g1, len(g1))
    assert lib.hs_image_crc(raw, len(g1)) == kbundle.parse_header(g1)["crc"], "CRC-32C: asm != python"
    # the receipt the real gate issues is the one this test forges for its planted cases
    assert kbundle.issue_receipt(g1, OBJDUMP, "gfx1201") == receipt_for(g1)

    # --- 2. hs_init argument checks ---------------------------------------------------------------------------
    fx = Fixture(lib)
    assert fx.init() == 0 and fx.d(L["HSX_STATE"]) == 1 and fx.d(L["HSX_NCELLS"]) == 8
    assert fx.active() == 0, "nothing is published before hs_seal"
    assert (fx.d(L["HSX_QUEUE"]), fx.d(L["HSX_GATE"]), fx.d(L["HSX_CLOSING"])) == (kbundle.KB_Q_PM4, 0, 0)
    assert fx.d(L["HSX_CAPS"]) == L["HSB_CAP_RSRC3"] | L["HSB_CAP_HDP"] | L["HSB_CAP_LDS_DYN"]
    for bad in (
        Fixture(lib, nslots=L["HS_SLOT_CAP"] + 1),
        Fixture(lib, cell_bytes=PAGE),
        Fixture(lib, golden_bytes=PAGE),
        Fixture(lib, policy=4),  # an unknown policy bit
        Fixture(lib, caps=L["HSB_CAP_SCRATCH"]),  # only HDP and CODE_RO can be established per context
        Fixture(lib, caps=L["HSB_CAP_RSRC3"]),
        Fixture(lib, backend="hs_mock_backend_bad_queue"),  # gfx1201 has no AQL backend
        Fixture(lib, backend="hs_mock_backend_no_queue"),  # a backend must name its queue kind
        Fixture(lib, backend="hs_mock_backend_cdna_pm4"),  # gfx950 has no direct-PM4 backend
    ):
        assert bad.init() == E["ARG"]
    bad = Fixture(lib)
    bad.cfg = bad.cfg[:16] + struct.pack("<Q", bad.gold_cpu + 8) + bad.cfg[24:]
    assert bad.init() == E["ARG"], "unaligned golden region"
    # capabilities in effect = the backend's + what the opener established for this context
    ro = Fixture(lib, caps=L["HSB_CAP_CODE_RO"])
    assert ro.init() == 0 and ro.d(L["HSX_CAPS"]) & L["HSB_CAP_CODE_RO"]
    assert Fixture(lib, policy=3).init() == E["BACKEND"], "REQUIRE_CODE_RO without read-only code regions"
    assert Fixture(lib, policy=3, caps=L["HSB_CAP_CODE_RO"]).init() == 0
    assert Fixture(lib, policy=3, backend="hs_mock_backend_full").init() == 0
    # a backend descriptor must provide every operation except rebind and protect
    be = ctypes.string_at(ctypes.addressof(ctypes.c_char.in_dll(lib, "hs_mock_backend_1")), L["HSB_BYTES"])
    for op, ok in (("FLUSH_WRITES", False), ("DRAIN", False), ("INVALIDATE", False), ("FLUSH_ICACHE", False),
                   ("ENQUEUE", False), ("SYNC", False), ("REBIND", True), ("PROTECT", True)):  # fmt: skip
        desc = ctypes.create_string_buffer(be[: L[f"HSB_{op}"]] + bytes(8) + be[L[f"HSB_{op}"] + 8 :], len(be))
        bad = Fixture(lib)
        bad.cfg = struct.pack("<Q", ctypes.addressof(desc)) + bad.cfg[8:]
        assert bad.init() == (0 if ok else E["ARG"]), f"backend without {op}"
    assert fx.stage_add(0, g1) == E["STATE"] and fx.commit(0, 1) == E["STATE"], "not live before hs_seal"
    assert lib.hs_quiesce(fx.ctx_p) == E["STATE"] and fx.enqueue(0) == E["STATE"]
    # hs_validate_image: the same rules without side effects; it checks its own arguments
    assert fx.validate(g0, 0, kbundle.KB_F_GOLDEN) == 0
    assert fx.validate(g0, L["HS_SLOT_CAP"], kbundle.KB_F_GOLDEN) == E["SLOT"]
    assert fx.validate(g1, 0xFFFFFF) == E["SLOT"], "slot far outside the registry"
    assert fx.validate(g1, 0) == E["SLOT"], "a candidate needs the golden of its slot"
    for kind in (0, kbundle.KB_F_GOLDEN | kbundle.KB_F_CANDIDATE, kbundle.KB_F_NONCANONICAL, 0x100):
        assert fx.validate(g0, 0, kind) == E["ARG"], f"kind {kind} is neither GOLDEN nor CANDIDATE"
    never = Fixture(lib, golden_bytes=PAGE)
    assert never.init() == E["ARG"] and never.validate(g0, 0, kbundle.KB_F_GOLDEN) == E["STATE"]
    # a context hs_init refused has no backend: its dispatch entry points say so, they do not call one
    for refused in (never, Fixture(lib, backend="hs_mock_backend_bad_queue")):
        assert refused.init() == E["ARG"]
        assert lib.hs_sync(refused.ctx_p) == E["STATE"] and refused.enqueue(0) == E["STATE"]
        assert (refused.d(L["HSX_GATE"]), refused.d(L["HSX_CLOSING"])) == (0, 0)

    # --- 3. golden registration ----------------------------------------------------------------------------------
    assert fx.golden_add(0, g1) == E["FLAGS"], "a candidate is not a golden"
    assert fx.golden_add(0, g0, receipt=None) == E["UNVERIFIED"], "a golden needs a receipt too"
    va0 = fx.golden_add(0, g0, receipt=kbundle.issue_receipt(g0, OBJDUMP, "gfx1201"))
    assert va0 == fx.gold_gpu, hex(va0)
    assert fx.golden[: len(g0)] == g0
    fill = struct.pack("<I", g1201.endpgm)
    assert fx.golden[len(g0) : 2 * PAGE] == fill * ((2 * PAGE - len(g0)) // 4), "guard is not s_endpgm"
    assert fx.golden_add(0, g0) == E["SLOT"], "one golden per slot"
    assert fx.golden_add(L["HS_SLOT_CAP"], g0) == E["SLOT"]
    va85, va255 = fx.golden_add(85, g0), fx.golden_add(L["HS_SLOT_CAP"] - 1, g0)
    assert (va85, va255) == (fx.gold_gpu + 2 * PAGE, fx.gold_gpu + 4 * PAGE), "each image: own page + guard"
    assert [op for op, _ in fx.log()] == ["flush"] * 3, "one host-write flush per installed image"
    small = Fixture(lib, golden_bytes=2 * PAGE)
    assert small.init() == 0 and small.golden_add(0, g0) > 0 and small.golden_add(1, g0) == E["NOSPACE"]
    fx.log()  # the call log is shared by every context of the library

    # --- 4. seal ------------------------------------------------------------------------------------------------------
    assert fx.seal() == 0 and fx.d(L["HSX_STATE"]) == 2
    assert [op for op, _ in fx.log()] == ["flush", "drain", "invalidate", "icache"]
    assert fx.active() == fx.table("HSX_TBL_A") and fx.q(L["HSX_EPOCH_SEQ"]) == 1
    assert fx.seal() == E["STATE"] and fx.golden_add(1, g0) == E["STATE"], "goldens are frozen after hs_seal"
    e = fx.entry(0)
    assert (e["va"], e["rsrc1"], e["rsrc2"], e["rsrc3"], e["lds"], e["wg"]) == (va0, 0xE00F0000, 0x84, 0x10, 0, 256)
    assert fx.entry(1) == {} and fx.entry(255)["va"] == va255 and fx.entry(85)["cell"] == 0xFFFFFFFF
    assert (fx.d(L["HSX_GATE"]), fx.d(L["HSX_CLOSING"])) == (0, 0), "the gate is open between operations"

    # --- 5. stage: written, verified, not published -----------------------------------------------------------
    img1 = fx.stage_add(0, g1)
    assert img1 == fx.cell_va(0) and fx.stage_mem(0, len(g1)) == g1 and fx.cell_state(0) == C["STAGED"]
    assert fx.stage_mem(0, 2 * PAGE)[len(g1) :] == fill * ((2 * PAGE - len(g1)) // 4)
    assert fx.entry(0)["va"] == va0 and fx.active() == fx.table("HSX_TBL_A"), "staging must not publish"
    assert [op for op, _ in fx.log()] == ["flush"]

    # --- 6. commit: order of the sequence, and nothing is published before its last step --------------------
    old = fx.active()
    assert fx.commit(0, img1) == 0
    assert fx.log() == [("drain", old), ("invalidate", old), ("icache", old)], "published too early or out of order"
    assert fx.active() == fx.table("HSX_TBL_B") != old and fx.q(L["HSX_EPOCH_SEQ"]) == 2
    e = fx.entry(0)
    assert (e["va"], e["generation"], e["rsrc1"], e["rsrc2"], e["rsrc3"]) == (img1, 1, 0xE00F0005, 0x8084, 0x20)
    assert (e["lds"], e["wg"], e["grid_mul"], e["grid_shr"], e["cell"]) == (256, 64, 1, 0, 0)
    assert fx.entry(85)["va"] == va85, "other slots keep their image"
    assert fx.cell_state(0) == C["ACTIVE"] and fx.reg(0, "HSR_COMMITS") == 1 and fx.q(L["HSX_LAST_SWAP_TSC"]) > 0
    assert fx.commit(0, img1) == 0 and fx.log() == [], "re-committing the published image is a no-op"
    assert struct.unpack_from("<Q", fx.ctx, L["HSX_TBL_A"] + L["HST_ENTRIES"])[0] == va0, "old epoch table was edited"
    assert (fx.d(L["HSX_GATE"]), fx.d(L["HSX_CLOSING"])) == (0, 0)

    # --- 7. dispatch through the published epoch: launch shape comes from the image ----------------------------
    for slot, n, grid, lds, wg in ((0, 1003, 1024, 256, 64), (85, 1003, 1024, 0, 256), (0, 1, 64, 256, 64)):
        assert fx.enqueue(slot, n) == 0
        entry, kernarg, grid_x, lds_bytes, barrier = fx.last()[:5]
        assert (entry, kernarg, grid_x, lds_bytes, barrier) == (fx.entry(slot)["ptr"], 0x1234000, grid, lds, 1)
    assert fx.enqueue(0, 5, barrier=2) == 0 and fx.last()[4] == 2, "explicit barrier class"
    assert fx.enqueue(1, 5) == E["EMPTY"] and fx.enqueue(256, 5) == E["SLOT"]
    assert fx.enqueue(0, 0) == E["LAUNCH"]
    assert lib.hs_sync(fx.ctx_p) == 0
    # a backend that cannot queue (ring full, GPU not consuming) and one whose fence does not come back
    fx.fail("enqueue")
    assert fx.enqueue(0, 5) == E["NOROOM"]
    fx.fail("sync")
    assert lib.hs_sync(fx.ctx_p) == E["DRAIN"]
    fx.reset_mock()
    assert (fx.d(L["HSX_GATE"]), fx.d(L["HSX_CLOSING"])) == (0, 0), "a refused dispatch leaves the gate open"
    fx.log()

    # --- 8. second generation, pointer-only flips, release ---------------------------------------------------------
    img2 = fx.stage_add(0, g2)
    assert img2 == fx.cell_va(1) and fx.commit(0, img2) == 0
    e = fx.entry(0)
    assert (e["va"], e["rsrc1"], e["rsrc2"], e["rsrc3"], e["lds"], e["wg"], e["grid_shr"]) == (
        img2, 0xE00F0002, 0x40084, 0x30, 4096, 128, 2)  # fmt: skip
    assert fx.active() == fx.table("HSX_TBL_A") and (fx.cell_state(0), fx.cell_state(1)) == (C["RETIRED"], C["ACTIVE"])
    assert fx.enqueue(0, 1003) == 0 and fx.last()[2:4] == [256, 4096]
    fx.log()
    assert fx.commit(0, img1) == 0, "a retired image is still resident: flip without staging"
    assert [op for op, _ in fx.log()] == ["drain", "invalidate", "icache"] and fx.entry(0)["va"] == img1
    assert fx.release(img1) == E["BUSY"] and fx.release(img2) == 0
    assert fx.commit(0, img2) == E["BADIMAGE"] and fx.entry(0)["va"] == img1, "a released image cannot be published"
    assert fx.commit(0, img1 + 4) == E["BADIMAGE"] and fx.commit(0, 0x1000) == E["BADIMAGE"]
    assert fx.commit(85, img1) == E["BADIMAGE"], "an image belongs to the slot it was staged for"
    assert fx.commit(1, img1) == E["SLOT"]

    # --- 9. rollback: one slot, all slots, and what a failed quiescence proof leaves behind ------------------------
    assert lib.hs_rollback(fx.ctx_p, 0) == 0 and fx.entry(0)["va"] == va0 and fx.reg(0, "HSR_ROLLBACKS") == 1
    assert fx.cell_state(0) == C["RETIRED"] and fx.reg(0, "HSR_ACTIVE_CELL") == 0xFFFFFFFF
    assert lib.hs_rollback(fx.ctx_p, 1) == E["SLOT"]
    img85 = fx.stage_add(85, g2)
    assert fx.commit(0, img1) == 0 and fx.commit(85, img85) == 0
    fx.log()
    assert lib.hs_rollback_all(fx.ctx_p) == 0
    ops = fx.log()
    assert fx.active() == fx.table("HSX_TBL_GOLDEN") and ops[0] == ("invalidate", fx.table("HSX_TBL_GOLDEN"))
    assert [op for op, _ in ops] == ["invalidate", "drain", "icache"], "instant rollback publishes before anything else"
    assert all(active == fx.table("HSX_TBL_GOLDEN") for _, active in ops)
    assert fx.entry(0)["va"] == va0 and fx.entry(85)["va"] == va85
    assert (fx.state_of(img1), fx.state_of(img85), fx.d(L["HSX_DRAINING"])) == (C["RETIRED"], C["RETIRED"], 0), (
        "the queue was proved idle: the unpublished images are retired"
    )
    assert fx.reg(85, "HSR_ACTIVE_CELL") == 0xFFFFFFFF and fx.d(L["HSX_TBL_GOLDEN"] + L["HST_FLAGS"]) == 1
    epoch = fx.q(L["HSX_EPOCH_SEQ"])
    assert fx.commit(0, img1) == 0 and fx.active() in (fx.table("HSX_TBL_A"), fx.table("HSX_TBL_B"))
    assert fx.q(L["HSX_EPOCH_SEQ"]) == epoch + 1 and fx.entry(0)["va"] == img1 and fx.entry(85)["va"] == va85
    assert fx.q(L["HSX_TBL_GOLDEN"] + L["HST_ENTRIES"]) == va0, "the golden table never changes"

    # the drain fails: the golden table is published, but no image it unpublished can be released, because
    # packets queued before the rollback may still run it
    assert fx.commit(85, img85) == 0
    fx.fail("drain")
    assert lib.hs_rollback_all(fx.ctx_p) == E["DRAIN"] and fx.active() == fx.table("HSX_TBL_GOLDEN"), (
        "a rollback is published even when the queue does not drain"
    )
    assert (fx.state_of(img1), fx.state_of(img85), fx.d(L["HSX_DRAINING"])) == (C["DRAINING"], C["DRAINING"], 2)
    assert fx.release(img1) == E["PENDING"] and fx.release(img85) == E["PENDING"], (
        "an image was released although the queue was not proved idle"
    )
    assert (fx.state_of(img1), fx.state_of(img85)) == (C["DRAINING"], C["DRAINING"])
    assert fx.stage_mem(0, len(g1)) == g1, "the image of a draining cell is still resident"
    spare = fx.stage_add(0, g2)
    assert spare > 0 and spare not in (img1, img85), "a draining cell is not handed out again"
    assert lib.hs_quiesce(fx.ctx_p) == E["DRAIN"] and fx.release(img1) == E["PENDING"], "still not proved"
    assert lib.hs_rollback_all(fx.ctx_p) == E["DRAIN"] and fx.release(img85) == E["PENDING"], (
        "nor by rolling back again"
    )
    assert fx.commit(0, spare) == E["DRAIN"] and fx.release(img1) == E["PENDING"], "nor by a failed commit"
    assert fx.entry(0)["va"] == va0 and fx.state_of(spare) == C["STAGED"]
    fx.reset_mock()
    fx.log()
    assert lib.hs_quiesce(fx.ctx_p) == 0
    assert [op for op, _ in fx.log()] == ["drain", "invalidate", "icache"]
    assert (fx.state_of(img1), fx.state_of(img85), fx.d(L["HSX_DRAINING"])) == (C["RETIRED"], C["RETIRED"], 0)
    assert fx.release(img1) == 0 and fx.release(img85) == 0 and fx.release(spare) == 0

    # the cache invalidate fails: same rule (the drain alone is not the whole proof)
    img1 = fx.stage_add(0, g1)
    assert fx.commit(0, img1) == 0 and fx.entry(0)["va"] == img1
    fx.fail("icache")
    assert lib.hs_rollback_all(fx.ctx_p) == E["ICACHE"] and fx.active() == fx.table("HSX_TBL_GOLDEN"), (
        "a rollback is published even when the cache invalidate does not complete"
    )
    assert fx.state_of(img1) == C["DRAINING"] and fx.release(img1) == E["PENDING"]
    assert lib.hs_quiesce(fx.ctx_p) == E["ICACHE"] and fx.release(img1) == E["PENDING"]
    # nor does a commit whose drain completes and whose cache invalidate does not
    spare = fx.stage_add(0, g2)
    assert fx.commit(0, spare) == E["ICACHE"] and fx.entry(0)["va"] == va0
    assert (fx.state_of(img1), fx.d(L["HSX_DRAINING"])) == (C["DRAINING"], 1) and fx.release(img1) == E["PENDING"]
    assert fx.release(spare) == 0
    fx.reset_mock()
    # a later commit proves the queue idle as part of its own sequence, and settles the rollback with it;
    # a draining image can also be published again directly (pointer-only)
    assert fx.commit(0, img1) == 0 and fx.entry(0)["va"] == img1 and fx.state_of(img1) == C["ACTIVE"]
    assert fx.d(L["HSX_DRAINING"]) == 0 and fx.release(img1) == E["BUSY"]
    fx.fail("drain")
    assert lib.hs_rollback_all(fx.ctx_p) == E["DRAIN"] and fx.release(img1) == E["PENDING"]
    fx.reset_mock()
    img2 = fx.stage_add(0, g2)
    assert fx.commit(0, img2) == 0 and fx.state_of(img1) == C["RETIRED"], "the commit's drain settled the rollback"
    assert fx.release(img1) == 0 and lib.hs_rollback(fx.ctx_p, 0) == 0 and fx.release(img2) == 0
    img1 = fx.stage_add(0, g1)
    assert fx.commit(0, img1) == 0
    fx.log()

    # --- 10. every validation rule, one planted violation each; nothing is published ----------------------------
    def mut(base: bytes, off: int, fmt: str, value, seal: bool = True) -> bytes:
        b = bytearray(base)
        struct.pack_into(fmt, b, off, value)
        return reseal(b) if seal else bytes(b)

    def mut2(base: bytes, desc_off: int, hdr_field: str, fmt: str, value, hdr_value=None) -> bytes:
        """Descriptor and header changed together, under a fresh seal."""
        return mut(
            mut(base, desc_off, fmt, value, seal=False), L[hdr_field], fmt, value if hdr_value is None else hdr_value
        )

    K = L
    flags1 = kbundle.parse_header(g1)["flags"]
    assert flags1 == kbundle.KB_F_CANDIDATE
    cases = [
        ("MAGIC", mut(g1, K["KB_MAGIC_OFF"], "<I", 0x12345678)),
        ("ABI", mut(g1, K["KB_ABI"], "<H", 2)),
        ("ABI", mut(g1, K["KB_HDR_SIZE"], "<H", 128)),
        ("TARGET", mut(g1, K["KB_TARGET"], "<H", 2)),
        ("TARGET", mut(g1, K["KB_WAVE"], "<B", 64)),
        ("TARGET", mut(g1, K["KB_QUEUE"], "<B", 2)),  # sealed for an AQL queue; this backend is PM4
        ("TARGET", mut(g1, K["KB_QUEUE"], "<B", 0)),
        ("FLAGS", mut(g1, K["KB_FLAGS"], "<I", flags1 | 0x100)),
        ("FLAGS", mut(g1, K["KB_FLAGS"], "<I", flags1 | 0x4)),  # no flag inside an image says "verified"
        ("FLAGS", mut(g1, K["KB_FLAGS"], "<I", flags1 | kbundle.KB_F_GOLDEN)),
        ("FLAGS", mut(g1, K["KB_FLAGS"], "<I", flags1 | kbundle.KB_F_NONCANONICAL)),
        ("FLAGS", mut(g1, K["KB_RSVD"], "<I", 1)),
        ("GENERATION", mut(g1, K["KB_GENERATION"], "<Q", 0)),
        ("SIZE", mut(g1, K["KB_BUNDLE_BYTES"], "<I", len(g1) + 4)),
        ("SIZE", mut(g1, K["KB_CODE_BYTES"], "<I", len(g1) - 256 - 4)),
        ("SIZE", mut(g1, K["KB_GUARD"], "<I", 0)),
        ("SIZE", mut(g1, K["KB_GUARD"], "<I", 4100)),
        ("SIZE", g1[:200]),
        ("DESC", mut(g1, 0x10, "<q", 64)),
        ("DESC", mut(g1, 0x0C, "<I", 1)),  # descriptor reserved0
        ("DESC", mut(g1, 0x18, "<Q", 1 << 40)),  # descriptor reserved1, first, middle and last bytes
        ("DESC", mut(g1, 0x20, "<Q", 1)),
        ("DESC", mut(g1, 0x28, "<I", 0x80000000)),
        ("DESC", mut(g1, 0x3A, "<H", 4)),  # kernarg_preload: four more registers preloaded
        ("DESC", mut(g1, 0x3C, "<I", 1)),  # descriptor reserved3
        ("DESC", mut(g1, K["KB_LDS_BYTES"], "<I", 512)),
        ("DESC", mut(g1, K["KB_SCRATCH_BYTES"], "<I", 16)),
        ("DESC", mut(g1, K["KB_RSRC1"], "<I", 0xE00F0006)),
        ("DESC", mut(g1, K["KB_RSRC3"], "<I", 0x30)),
        ("DESC", mut(g1, K["KB_RSRC2"], "<I", 0x84)),  # LDS not folded in: what an AQL backend would consume
        ("TARGET", mut2(g1, 0x38, "KB_KCP", "<H", 0x0008)),  # wave64 properties
        ("RSRC3", mut(g1, K["KB_RSRC3_KIND"], "<B", 2)),
        ("RSRC3", mut2(g1, 0x2C, "KB_RSRC3", "<I", 0x1010)),
        ("REGS", mut(g1, K["KB_VGPRS"], "<H", 49)),
        ("REGS", mut(g1, K["KB_VGPRS"], "<H", 0)),
        ("REGS", mut(g1, K["KB_AGPRS"], "<H", 1)),  # gfx1201 has no accumulation registers
        # (the same with room in the allocation: 40 + 1 of 48, so that only that rule can refuse it)
        ("REGS", mut(mut(g1, K["KB_VGPRS"], "<H", 40, seal=False), K["KB_AGPRS"], "<H", 1)),
        ("REGS", mut2(g1, 0x30, "KB_RSRC1", "<I", 0xE00F0020)),  # RSRC1 allocates 264 VGPRs, gfx1201 has 256
        ("REGS", mut2(g1, 0x30, "KB_RSRC1", "<I", 0xE00F003F)),  # 512
        ("REGS", mut(g1, K["KB_SGPRS"], "<H", 107)),  # more than gfx1201 has
        ("REGS", mut(g1, K["KB_SGPRS"], "<H", 1)),  # fewer than the dispatcher preloads
        ("REGS", mut2(g1, 0x30, "KB_RSRC1", "<I", 0xE00F0045)),  # RSRC1.SGPRS set on a target that does not encode it
        ("REGS", mut(g1, K["KB_USER_SGPRS"], "<H", 3)),  # header user SGPRs != RSRC2.USER_SGPR
        ("REGS", mut2(g1, 0x34, "KB_RSRC2", "<I", 0x86, 0x8086)),  # RSRC2.USER_SGPR = 3, the header still says 2
        (
            "REGS",
            mut(mut2(g1, 0x34, "KB_RSRC2", "<I", 0x86, 0x8086), K["KB_USER_SGPRS"], "<H", 3),
        ),  # consistent, not the contract
        (
            "LDS",
            mut(mut2(g1, 0x00, "KB_LDS_BYTES", "<I", 65537), K["KB_RSRC2"], "<I", 0x408084),
        ),  # 129 units: past 64 KiB
        ("LDS", mut2(g1, 0x00, "KB_LDS_BYTES", "<I", 262144)),  # 512 units: more than RSRC2.LDS_SIZE holds
        ("LDS", mut2(g1, 0x00, "KB_LDS_BYTES", "<I", 0xFFFFFE01)),
        ("LDS", mut(g1, K["KB_LDS_DYN_MAX"], "<I", 128)),  # dynamic maximum below the static size
        ("LDS", mut(g1, K["KB_LDS_DYN_MAX"], "<I", 65537)),
        ("SCRATCH", mut2(g1, 0x04, "KB_SCRATCH_BYTES", "<I", 64)),  # private segment: this backend provisions none
        ("SCRATCH", mut2(g1, 0x34, "KB_RSRC2", "<I", 0x85, 0x8085)),  # RSRC2.SCRATCH_EN
        ("LAUNCH", mut(g1, K["KB_WG_SIZE"], "<I", 48)),
        ("LAUNCH", mut(g1, K["KB_WG_SIZE"], "<I", 2048)),
        ("LAUNCH", mut(g1, K["KB_GRID_MUL"], "<I", 0)),
        ("LAUNCH", mut(g1, K["KB_GRID_SHR"], "<I", 32)),
        ("LAUNCH", mut(g1, K["KB_BARRIER"], "<B", 3)),
        ("SLOT", mut(g1, K["KB_SLOT"], "<I", 7)),
        ("CONTRACT", mut(g1, K["KB_CONTRACT"], "<I", CONTRACT + 1)),
        ("MODE", mut2(g1, 0x30, "KB_RSRC1", "<I", 0xE01F0005)),  # PRIV
        ("MODE", mut2(g1, 0x30, "KB_RSRC1", "<I", 0xE04F0005)),  # DEBUG_MODE
        ("MODE", mut2(g1, 0x30, "KB_RSRC1", "<I", 0xE00F0405)),  # PRIORITY
        ("MODE", mut2(g1, 0x30, "KB_RSRC1", "<I", 0xE20F0005)),  # CDBG_USER
        ("MODE", mut2(g1, 0x34, "KB_RSRC2", "<I", 0xC4, 0x80C4)),  # bit 6: trap handler / dynamic VGPRs
        ("MODE", mut2(g1, 0x34, "KB_RSRC2", "<I", 0x01000084, 0x01008084)),  # an exception enable
        ("MODE", mut2(g1, 0x34, "KB_RSRC2", "<I", 0x2084, 0xA084)),  # address-watch exception
        ("PINNED", mut2(g1, 0x30, "KB_RSRC1", "<I", 0xE02F0005)),  # bit 21: not what the golden launches with
        ("PINNED", mut2(g1, 0x34, "KB_RSRC2", "<I", 0x184, 0x8184)),  # TGID_Y_EN
        ("PINNED", mut2(g1, 0x08, "KB_KERNARG_BYTES", "<I", 24)),
        ("CRC", mut(g1, 0x104, "<I", 0xDEADBEEF, seal=False)),
        ("CRC", mut(g1, K["KB_CRC"], "<I", 0, seal=False)),
    ]
    published = fx.active()
    snapshot = bytes(fx.ctx[L["HSX_TBL_GOLDEN"] :])
    rejects = fx.q(L["HSX_STAT_REJECTS"])
    for want, data in cases:
        got = fx.stage_add(0, data)
        assert got == E[want], f"planted {want}: got {got}"
        assert fx.validate(data) == E[want]
    # The sizes of an image are read once. A source that changes during the call breaks the contract of
    # hs_stage, but it gets a status, not a walk off the buffer: the checksum runs over the size that was
    # checked, whatever the header says by then.
    for late_size in (0, 200, 0x7FFFFFFF):
        src = ctypes.create_string_buffer(g1, len(g1))

        def shrink(point, _ctx, src=src, late_size=late_size):
            if point == TP_VALIDATE_SIZED:
                struct.pack_into("<I", src, K["KB_BUNDLE_BYTES"], late_size)

        cb = HOOK(shrink)
        ctypes.c_void_p.in_dll(lib, "hs_test_hook").value = ctypes.cast(cb, ctypes.c_void_p).value
        rc = lib.hs_stage(fx.ctx_p, 0, ctypes.addressof(src), len(g1), fx.buf(receipt_for(g1)))
        rc2 = lib.hs_validate_image(
            fx.ctx_p, ctypes.addressof(src), len(g1), 0, kbundle.KB_F_CANDIDATE, fx.buf(receipt_for(g1))
        )
        ctypes.c_void_p.in_dll(lib, "hs_test_hook").value = None
        assert (rc, rc2) == (E["CRC"], E["SIZE"]), f"size field changed to {late_size} during the call: {rc}, {rc2}"
    rejects += 3
    # the receipt: host-owned, for exactly these bytes, from the rule set the host requires
    renamed = mut(g1, K["KB_NAME"], "<B", ord("K"))  # any change, under a fresh CRC: the seal is not a receipt
    forged = mut(g1, K["KB_RULESET"], "<Q", kbundle.KB_RULESET_HASH)
    assert forged == g1 and kbundle.parse_header(renamed)["crc"] != kbundle.parse_header(g1)["crc"]
    receipt_cases = [
        ("no receipt", g1, None),
        ("the receipt of another image", g1, receipt_for(g2)),
        ("image changed after the gate, CRC recomputed, old receipt", renamed, receipt_for(g1)),
        ("a receipt of another rule set", g1, receipt_for(g1, ruleset=0x1111)),
        ("not a receipt (magic)", g1, receipt_for(g1, magic=kbundle.KB_MAGIC)),
        ("a receipt of another version", g1, receipt_for(g1, version=2)),
        ("a receipt whose digest is the image's CRC", g1, receipt_for(g1)[:16] + g1[K["KB_CRC"] :][:4] * 8),
        ("the image itself passed as its receipt", g1, g1[: kbundle.KR_BYTES]),
    ]
    for what, data, receipt in receipt_cases:
        assert fx.stage_add(0, data, receipt=receipt) == E["UNVERIFIED"], f"accepted with {what}"
        assert fx.validate(data, receipt=receipt) == E["UNVERIFIED"], what
    n_cases = len(cases) + len(receipt_cases)
    assert fx.q(L["HSX_STAT_REJECTS"]) == rejects + n_cases and fx.reg(0, "HSR_REJECTS") >= n_cases
    assert fx.active() == published and bytes(fx.ctx[L["HSX_TBL_GOLDEN"] :]) == snapshot, (
        "a rejected image changed state"
    )
    assert fx.log() == [], "a rejected image reached the backend"
    assert fx.validate(g1) == 0 and fx.validate(g0, kind=kbundle.KB_F_GOLDEN) == 0
    # the mode bits are refused in a golden as well: there is no golden to pin them to
    for desc_off, field, value, hdr_value in ((0x30, "KB_RSRC1", 0xE01F0000, None), (0x34, "KB_RSRC2", 0xC4, 0xC4)):
        assert fx.validate(mut2(g0, desc_off, field, "<I", value, hdr_value), kind=kbundle.KB_F_GOLDEN) == E["MODE"]
    assert fx.validate(g0) == E["FLAGS"] and fx.validate(g1, kind=kbundle.KB_F_GOLDEN) == E["FLAGS"]
    assert fx.validate(mut(g1, K["KB_SLOT"], "<I", 0)) == 0, "a bundle built for exactly this slot"
    assert fx.validate(renamed) == 0, "the renamed image with a receipt of its own"
    # other bytes reach GPU-visible memory than the ones that were verified (self-consistent, CRC and all):
    # the installed copy is compared with the receipt, and the cell stays free
    other = fx.buf(renamed)
    free_cell = fx.d(L["HSX_NEXT_CELL"])
    repl = (ctypes.c_uint64 * 3).in_dll(lib, "hs_mock_replace")
    repl[1], repl[2], repl[0] = other, len(renamed), fx.stage_cpu + free_cell * fx.cell_bytes
    assert fx.stage_add(0, g1) == E["READBACK"] and fx.cell_state(free_cell) == C["FREE"]
    assert [op for op, _ in fx.log()] == ["flush"]
    # policy: the receipt is required unless the host turns that off; any rule set when none is pinned
    lax = Fixture(lib, policy=0)
    assert lax.init() == 0 and lax.golden_add(0, g0, receipt=None) > 0 and lax.seal() == 0
    assert lax.stage_add(0, g1, receipt=None) > 0 and lax.stage_add(0, g1, receipt=receipt_for(g2)) > 0
    anyset = Fixture(lib, ruleset=0)
    assert anyset.init() == 0 and anyset.golden_add(0, g0) > 0 and anyset.seal() == 0
    assert anyset.stage_add(0, g1, receipt=receipt_for(g1, ruleset=0x1111)) > 0
    assert anyset.stage_add(0, g1, receipt=receipt_for(g2, ruleset=0x1111)) == E["UNVERIFIED"], "still these bytes"
    # a backend that cannot program RSRC3 per image accepts only the value its runtime programs at init
    legacy = Fixture(lib, backend="hs_mock_backend_legacy_1")
    assert legacy.init() == 0 and legacy.golden_add(0, g0) > 0 and legacy.seal() == 0
    assert legacy.stage_add(0, g1) == E["RSRC3"] and legacy.stage_add(0, gen(1, generation=5)) == E["RSRC3"]
    assert legacy.stage_add(0, mut2(g1, 0x2C, "KB_RSRC3", "<I", 0x10)) > 0

    # --- 11. backend failures: the swap is refused and the published epoch stays --------------------------------
    fb = Fixture(lib, backend="hs_mock_backend_full", cells=4)
    assert fb.init() == 0 and fb.golden_add(0, g0) > 0
    fb.log()
    fb.fail("protect")
    assert fb.seal() == E["BACKEND"] and fb.active() == 0
    fb.reset_mock()
    assert fb.seal() == 0 and [op for op, _ in fb.log()] == ["protect", "flush", "drain", "invalidate", "icache"]
    assert fb.last()[7] == fb.gold_gpu
    img = fb.stage_add(0, g1)
    fb.log()
    for op, err in (("drain", "DRAIN"), ("icache", "ICACHE"), ("rebind", "REBIND")):
        fb.fail(op)
        before = fb.active()
        assert fb.commit(0, img) == E[err] and fb.active() == before and fb.entry(0)["generation"] == 0
        assert fb.cell_state(0) == C["STAGED"] and fb.q(L["HSX_EPOCH_SEQ"]) == 1
        assert (fb.d(L["HSX_GATE"]), fb.d(L["HSX_CLOSING"])) == (0, 0), "a refused swap reopens admission"
        fb.reset_mock()
    old = fb.active()
    assert fb.commit(0, img) == 0
    assert fb.log() == [("drain", old), ("invalidate", old), ("icache", old), ("rebind", old)]
    assert fb.last()[5:7] == [old, fb.active()], "rebind sees the published table and the one about to be published"
    # hs_rollback_all: the streams are re-recorded for the golden table, after the store and before admission
    # reopens; when that fails the rollback stands, and the status says so
    evolved, golden_table = fb.active(), fb.table("HSX_TBL_GOLDEN")
    assert lib.hs_rollback_all(fb.ctx_p) == 0 and fb.active() == golden_table
    assert [op for op, _ in fb.log()] == ["invalidate", "rebind", "drain", "icache"]
    assert fb.last()[5:7] == [evolved, golden_table] and fb.state_of(img) == C["RETIRED"]
    assert lib.hs_rollback_all(fb.ctx_p) == 0 and [op for op, _ in fb.log()] == ["invalidate", "drain", "icache"], (
        "nothing to re-record when the golden table is published already"
    )
    assert fb.commit(0, img) == 0
    fb.fail("rebind")
    assert lib.hs_rollback_all(fb.ctx_p) == E["REBIND"] and fb.active() == golden_table
    assert fb.state_of(img) == C["RETIRED"] and (fb.d(L["HSX_GATE"]), fb.d(L["HSX_CLOSING"])) == (0, 0)
    fb.reset_mock()
    assert fb.commit(0, img) == 0
    fb.fail("rebind")
    fb.fail("drain")
    assert lib.hs_rollback_all(fb.ctx_p) == E["DRAIN"] and fb.state_of(img) == C["DRAINING"], "the drain comes first"
    fb.reset_mock()
    assert fb.commit(0, img) == 0
    fb.log()
    # a torn write (the GPU-visible copy differs from the source) is caught by the read-back
    ctypes.c_uint64.in_dll(lib, "hs_mock_corrupt").value = fb.stage_cpu + 1 * fb.cell_bytes + 0x108
    assert fb.stage_add(0, g2) == E["READBACK"] and fb.cell_state(1) == C["FREE"], (
        "a torn image must not become resident"
    )
    img_b = fb.stage_add(0, g2)
    assert img_b == fb.cell_va(1), "the cell of the torn image is free again"
    # without receipts the checksum of the installed copy is the read-back
    free_cell = lax.d(L["HSX_NEXT_CELL"])
    ctypes.c_uint64.in_dll(lib, "hs_mock_corrupt").value = lax.stage_cpu + free_cell * lax.cell_bytes + 0x108
    assert lax.stage_add(0, g2, receipt=None) == E["READBACK"] and lax.cell_state(free_cell) == C["FREE"]

    # --- 11b. the read-back is one pass over the installed copy: every line of it is hashed and summed, the
    #          launch record comes from the lines that were read back, and both ways of hashing agree -------------
    # images of every length modulo a line (the code is a multiple of 4 bytes): the last line is whole, or
    # any part of one
    desc, code = assemble(g1201, tiny_kernel(g1201), "k_tiny", BUILD / "k_tail_gold.o")
    tail_common = {"slot": 0, "contract": 9, "wg_size": 64, "name": "k_tail"}
    tail_gold = kbundle.pack_bundle(g1201, desc, code, OBJDUMP, golden=True, generation=0, **tail_common)
    tails = {}
    for nops in range(1, 18):
        body = "\n        ".join(["s_nop 0"] * nops)
        desc, code = assemble(g1201, tiny_kernel(g1201, body=body), "k_tiny", BUILD / f"k_tail_{nops}.o")
        image = kbundle.pack_bundle(g1201, desc, code, OBJDUMP, golden=False, generation=nops, **tail_common)
        tails[len(image) % 64] = image
    assert sorted(tails) == list(range(0, 64, 4)), sorted(tails)
    for policy in (1, 0):
        for way in sha_ways:
            rb = Fixture(lib, policy=policy, cells=4)
            assert rb.init() == 0 and rb.d(L["HSX_CPU"]) == cpu
            struct.pack_into("<I", rb.ctx, L["HSX_CPU"], way)  # what hs_init found, or nothing: the scalar rounds
            keep = None if policy == 0 else AUTO
            assert rb.golden_add(0, tail_gold, receipt=keep) > 0 and rb.seal() == 0
            for image in tails.values():
                h = kbundle.parse_header(image)
                cell = rb.d(L["HSX_NEXT_CELL"])
                at = rb.stage_cpu + cell * rb.cell_bytes
                # one flipped bit anywhere in the installed copy is seen: descriptor, header, the checksum
                # field itself, the first and the last code byte (whole lines and the part of the last one)
                for off in (0x00, 0x30, 0x3F, 0x40, 0x90, 0xFC, 0xFF, 0x100, len(image) - 1):
                    ctypes.c_uint64.in_dll(lib, "hs_mock_corrupt").value = at + off
                    got = rb.stage_add(0, image, receipt=keep)
                    assert got == E["READBACK"] and rb.cell_state(cell) == C["FREE"], (policy, way, len(image), off)
                # the fill behind the image is not part of it: the last line is read whole, and only the
                # bytes of the image are hashed
                staged = rb.stage_add(0, image, receipt=keep)
                assert staged == rb.cell_va(cell), (policy, way, len(image), staged)
                assert rb.stage_mem(cell, len(image)) == image
                assert rb.commit(0, staged) == 0
                e = rb.entry(0)
                assert (e["va"], e["generation"], e["rsrc1"], e["rsrc2"], e["rsrc3"], e["wg"], e["cell"]) == (
                    staged, h["generation"], h["rsrc1"], h["rsrc2"], h["rsrc3"], h["wg_size"], cell
                ), "the launch record is not the header that was read back"  # fmt: skip
                assert lib.hs_rollback(rb.ctx_p, 0) == 0 and rb.release(staged) == 0
            rb.log()
    # images of more than one read-back window (64 lines), up to the largest a 4-page cell takes: a window
    # that ends with the image, one line more, a part of a line more, three whole windows
    rb = Fixture(lib, cells=2)
    assert rb.init() == 0 and rb.golden_add(0, tail_gold) > 0 and rb.seal() == 0
    for size in (4096, 4100, 4160, 8192, 9004, 3 * PAGE):
        body = "\n        ".join(["s_nop 0"] * ((size - 256) // 4 - 1))
        desc, code = assemble(g1201, tiny_kernel(g1201, body=body), "k_tiny", BUILD / f"k_big_{size}.o")
        image = kbundle.pack_bundle(g1201, desc, code, OBJDUMP, golden=False, generation=size, **tail_common)
        assert len(image) == size
        cell = rb.d(L["HSX_NEXT_CELL"])
        at = rb.stage_cpu + cell * rb.cell_bytes
        for off in sorted({0x30, 0xFC, 0x100, 4095, 4096 % size, (size - 1) // 2, size - 65, size - 1}):
            ctypes.c_uint64.in_dll(lib, "hs_mock_corrupt").value = at + off
            assert rb.stage_add(0, image) == E["READBACK"] and rb.cell_state(cell) == C["FREE"], (size, off)
        staged = rb.stage_add(0, image)
        assert staged == rb.cell_va(cell) and rb.stage_mem(cell, size) == image, size
        guard = rb.stage_mem(cell, ((size + PAGE - 1) & -PAGE) + PAGE)[size:]
        assert guard == struct.pack("<I", g1201.endpgm) * (len(guard) // 4), "the guard behind a large image"
        assert rb.commit(0, staged) == 0 and rb.entry(0)["generation"] == size
        assert lib.hs_rollback(rb.ctx_p, 0) == 0 and rb.release(staged) == 0
    too_big = bytearray(image + b"\0" * 4)  # one instruction more than the cell takes with its guard
    too_big[-8:] = struct.pack("<II", 0xBF800000, g1201.endpgm)  # s_nop 0, s_endpgm
    struct.pack_into("<II", too_big, L["KB_BUNDLE_BYTES"], len(too_big), len(too_big) - 256)
    assert rb.stage_add(0, reseal(too_big), receipt=receipt_for(reseal(too_big))) == E["TOOBIG"]
    rb.log()

    # --- 11c. epoch tables against a model. A commit brings the spare table up to date with one record (it was
    #          the published table before); only behind hs_seal, hs_rollback_all and the hs_commit after one is the
    #          table copied whole. Whatever the order of swaps, flips, rollbacks, refused and failed commits, the
    #          published table is exactly: the image the model has for every slot, nothing in any other slot -----
    rng = random.Random(1201)
    mt = Fixture(lib, backend="hs_mock_backend_full", cells=24)
    slots = (0, 1, 7, 85, 200, L["HS_SLOT_CAP"] - 1)
    assert mt.init() == 0 and all(mt.golden_add(slot, g0) > 0 for slot in slots) and mt.seal() == 0
    golden_of = {slot: mt.entry(slot)["va"] for slot in slots}
    pool = [gen(1 + i % 3, generation=100 + i) for i in range(6)]
    published, resident, gen_of = dict(golden_of), {slot: [] for slot in slots}, {}
    whole_copies, scribbled, steps = 0, 0, 4000

    def table_is_the_model(what):
        base = mt.active() - mt.ctx_p
        assert mt.q(base + L["HST_EPOCH"]) == (
            0 if mt.active() == mt.table("HSX_TBL_GOLDEN") else mt.q(L["HSX_EPOCH_SEQ"])
        )
        assert mt.d(base + L["HST_NSLOTS"]) == L["HS_SLOT_CAP"]
        raw = mt.ctx[base + L["HST_ENTRIES"] : base + L["HST_ENTRIES"] + L["HS_SLOT_CAP"] * L["HSE_BYTES"]]
        for slot in range(L["HS_SLOT_CAP"]):
            rec = raw[slot * L["HSE_BYTES"] : (slot + 1) * L["HSE_BYTES"]]
            if slot not in published:
                assert rec == bytes(L["HSE_BYTES"]), (what, slot, "a record in a slot without a golden")
                continue
            e = mt.record(rec)
            want = published[slot]
            assert (e["va"], e["generation"]) == (want, gen_of.get(want, 0)), (what, slot, hex(e["va"]), hex(want))
        assert mt.d(L["HSX_EVOLVED"]) == sum(published[slot] != golden_of[slot] for slot in slots), what

    def unpublish(slot):
        if published[slot] != golden_of[slot]:
            resident[slot].append(published[slot])
        published[slot] = golden_of[slot]

    for step in range(steps):
        slot, roll = rng.choice(slots), rng.random()
        was_unsynced = mt.d(L["HSX_SPARE_DIFF"]) == L["HS_SPARE_UNSYNCED"]
        committed = False
        if roll < 0.30:  # a new image
            image = mt.stage_add(slot, rng.choice(pool))
            if image == E["NOSPACE"]:
                for other in slots:
                    for old_image in resident[other]:
                        assert mt.release(old_image) == 0
                    resident[other] = []
                continue
            assert image > 0, image
            gen_of[image] = mt.record(
                mt.ctx[L["HSX_CELLS"] + ((image - mt.stage_gpu) // mt.cell_bytes) * L["HSC_BYTES"] + L["HSC_ENTRY"] :][
                    :64
                ]
            )["generation"]
            assert mt.commit(slot, image) == 0
            unpublish(slot)
            published[slot], committed = image, True
        elif roll < 0.55 and resident[slot]:  # pointer-only: back to an image that is still resident
            image = resident[slot].pop(rng.randrange(len(resident[slot])))
            assert mt.commit(slot, image) == 0
            unpublish(slot)
            published[slot], committed = image, True
        elif roll < 0.65:
            committed = published[slot] != golden_of[slot]
            assert lib.hs_rollback(mt.ctx_p, slot) == 0
            unpublish(slot)
        elif roll < 0.70:
            assert lib.hs_rollback_all(mt.ctx_p) == 0
            for other in slots:
                unpublish(other)
            assert mt.d(L["HSX_SPARE_DIFF"]) == L["HS_SPARE_UNSYNCED"]
        elif roll < 0.85 and resident[slot]:  # a commit that fails: before the table is built, or behind it
            failing = rng.choice(("drain", "icache", "rebind"))
            before = (mt.active(), mt.q(L["HSX_EPOCH_SEQ"]))
            mt.fail(failing)
            if failing == "rebind" and rng.random() < 0.5:
                # a backend that fails half-way: it has overwritten the record of another slot in the table it
                # was given. That table was never published, and nothing of it may be published later.
                other = rng.choice([s for s in slots if s != slot])
                ctypes.c_uint64.in_dll(lib, "hs_mock_scribble").value = other + 1
                scribbled += 1
            assert mt.commit(slot, resident[slot][0]) == E[failing.upper()], failing
            mt.reset_mock()
            assert (mt.active(), mt.q(L["HSX_EPOCH_SEQ"])) == before, "a failed commit published"
            if failing == "rebind":
                assert mt.d(L["HSX_SPARE_DIFF"]) == L["HS_SPARE_UNSYNCED"], "the table of a failed rebind is kept"
        elif roll < 0.92 and resident[slot]:
            assert mt.release(resident[slot].pop()) == 0
        else:
            assert lib.hs_quiesce(mt.ctx_p) == 0
        whole_copies += committed and was_unsynced
        table_is_the_model(step)
        probe = rng.choice(slots)
        assert mt.enqueue(probe) == 0 and mt.last_record()["va"] == published[probe], (step, probe)
        if step % 7 == 0:
            assert lib.hs_sync(mt.ctx_p) == 0
    assert scribbled > 20, f"{scribbled} failed rebinds overwrote a record"
    assert 0 < whole_copies < steps // 4, f"{whole_copies} commits copied the whole table"
    counted = {name: mt.counter(name) for name in COUNTERS}
    assert mt.stale() == 0 and counted["hs_mock_unproved"] == 0 and counted["hs_mock_overlap"] == 0, counted
    mt.zero_counters()  # (a dispatch behind a commit that failed in its drain counts as mid-sequence: expected here)
    mt.log()

    # --- 12. staging arena: exhaustion, release, an address is reused as late as possible -------------------------
    imgs = [fb.stage_add(0, gen(1, generation=10 + i)) for i in range(3)]
    assert imgs[:2] == [fb.cell_va(2), fb.cell_va(3)] and imgs[2] == E["NOSPACE"]
    assert fb.release(fb.cell_va(1)) == 0 and fb.release(fb.cell_va(3)) == 0
    assert fb.release(fb.cell_va(3)) == E["BADIMAGE"], "double release"
    assert fb.stage_add(0, g2) == fb.cell_va(1) and fb.stage_add(0, g2) == fb.cell_va(3)
    big = gen(2, generation=3)
    tiny_cells = Fixture(lib, cell_bytes=2 * PAGE)
    assert tiny_cells.init() == 0 and tiny_cells.golden_add(0, g0) > 0 and tiny_cells.seal() == 0
    assert tiny_cells.stage_add(0, big) > 0
    huge = bytearray(big + b"\0" * 2 * PAGE)  # code longer than one page: image + guard does not fit a 2-page cell
    huge[256 + len(big) - 256 - 4 : 256 + len(big) - 256] = b"\0\0\x80\xbf"
    struct.pack_into("<II", huge, K["KB_BUNDLE_BYTES"], len(huge), len(huge) - 256)
    assert tiny_cells.stage_add(0, reseal(huge)) == E["TOOBIG"]

    # --- 13. LDS of a launch: static by default, a larger request only within the image's dynamic maximum,
    #         and only on a backend that programs the LDS size of each launch -------------------------------------
    assert kbundle.parse_header(g3)["lds_dyn_max"] == 8192 and kbundle.parse_header(g3)["lds_bytes"] == 512
    dyn = Fixture(lib)
    assert dyn.init() == 0 and dyn.golden_add(0, g0) > 0 and dyn.seal() == 0
    i3 = dyn.stage_add(0, g3)
    assert i3 > 0 and dyn.commit(0, i3) == 0 and dyn.entry(0)["lds_dyn"] == 8192
    for request, want_lds in ((0, 512), (512, 512), (513, 513), (6400, 6400), (8192, 8192)):
        assert dyn.enqueue(0, 1003, lds=request) == 0 and dyn.last()[3] == want_lds, (request, dyn.last()[3])
    dyn.log()
    for request in (1, 511, 8193, 65536, 0xFFFFFFFF):  # under the static size, over the dynamic maximum
        assert dyn.enqueue(0, 1003, lds=request) == E["LDS"], request
    assert dyn.log() == [], "a refused LDS request reached the backend"
    # an image without a dynamic maximum launches with its static size and nothing else
    i1 = dyn.stage_add(0, g1)
    assert dyn.commit(0, i1) == 0
    assert dyn.enqueue(0, 1003, lds=0) == 0 and dyn.enqueue(0, 1003, lds=256) == 0 and dyn.last()[3] == 256
    assert dyn.enqueue(0, 1003, lds=257) == E["LDS"] and dyn.enqueue(0, 1003, lds=255) == E["LDS"]
    assert lib.hs_rollback(dyn.ctx_p, 0) == 0 and dyn.enqueue(0, 1003, lds=512) == E["LDS"], "golden without LDS"
    static_only = Fixture(lib, backend="hs_mock_backend_static_lds")
    assert static_only.init() == 0 and static_only.golden_add(0, g0) > 0 and static_only.seal() == 0
    assert static_only.stage_add(0, g3) == E["LDS"], "dynamic LDS accepted by a backend that cannot program it"
    assert static_only.stage_add(0, g1) > 0

    # --- 14. scratch: only a backend that provisions it takes an image that needs it -----------------------------
    desc, code = assemble(g1201, tiny_kernel(g1201, scratch=64), "k_tiny", BUILD / "k_scratch.o")
    common = {
        "slot": 3,
        "contract": 7,
        "wg_size": 128,
        "name": "k_scratch",
        "caps": kbundle.DEFAULT_CAPS | kbundle.CAP_SCRATCH,
    }
    s_gold = kbundle.pack_bundle(g1201, desc, code, OBJDUMP, golden=True, generation=0, **common)
    s_cand = kbundle.pack_bundle(g1201, desc, code, OBJDUMP, golden=False, generation=1, **common)
    assert kbundle.parse_header(s_gold)["scratch_bytes"] == 64
    for backend in ("hs_mock_backend_1", "hs_mock_backend_legacy_1", "hs_mock_backend_static_lds"):
        no_scratch = Fixture(lib, backend=backend)
        assert no_scratch.init() == 0 and no_scratch.golden_add(3, s_gold) == E["SCRATCH"], backend
    with_scratch = Fixture(lib, backend="hs_mock_backend_full")
    assert with_scratch.init() == 0 and with_scratch.golden_add(3, s_gold) > 0 and with_scratch.seal() == 0
    image = with_scratch.stage_add(3, s_cand)
    assert image > 0 and with_scratch.commit(3, image) == 0 and with_scratch.entry(3)["scratch"] == 64
    assert with_scratch.enqueue(3, 100) == 0 and with_scratch.last_record()["scratch"] == 64

    # --- 15. queue kind is the backend's: gfx1250 through its direct-PM4 and through its AQL runtime ---------------
    g1250 = kbundle.TARGETS["gfx1250"]
    desc, code = assemble(g1250, tiny_kernel(g1250, lds=1024), "k_tiny", BUILD / "k_tiny_gfx1250_lds.o")
    common = {"slot": 3, "contract": 7, "wg_size": 128, "name": "k_tiny_gfx1250"}
    by_queue = {}
    for queue, backend in ((kbundle.KB_Q_PM4, "hs_mock_backend_2"), (kbundle.KB_Q_AQL, "hs_mock_backend_gfx1250_aql")):
        gold = kbundle.pack_bundle(g1250, desc, code, OBJDUMP, golden=True, generation=0, queue=queue, **common)
        cand = kbundle.pack_bundle(g1250, desc, code, OBJDUMP, golden=False, generation=1, queue=queue, **common)
        by_queue[queue] = (gold, cand, backend)
        fq = Fixture(lib, backend=backend)
        assert fq.init() == 0 and fq.d(L["HSX_QUEUE"]) == queue
        assert fq.golden_add(3, gold) > 0 and fq.seal() == 0
        image = fq.stage_add(3, cand)
        assert image > 0 and fq.commit(3, image) == 0 and fq.entry(3)["generation"] == 1, (queue, image)
        # a PM4 host programs RSRC2 with the LDS size folded in (1024 bytes are one unit on gfx1250); on AQL
        # the descriptor value stands
        d_rsrc2 = kbundle.parse_descriptor(cand)["rsrc2"]
        assert fq.entry(3)["rsrc2"] == d_rsrc2 | ((1 << 15) if queue == kbundle.KB_Q_PM4 else 0), hex(
            fq.entry(3)["rsrc2"]
        )
        assert fq.enqueue(3, 100) == 0 and fq.last()[3] == 1024
    for queue, other in ((kbundle.KB_Q_PM4, kbundle.KB_Q_AQL), (kbundle.KB_Q_AQL, kbundle.KB_Q_PM4)):
        gold, cand, backend = by_queue[queue]
        fq = Fixture(lib, backend=by_queue[other][2])
        assert fq.init() == 0 and fq.golden_add(3, gold) == E["TARGET"], "an image sealed for the other queue kind"
        assert fq.golden_add(3, by_queue[other][0]) > 0 and fq.seal() == 0 and fq.stage_add(3, cand) == E["TARGET"]
        # the same image with only the queue byte changed is not what that backend consumes either
        relabelled = mut(cand, K["KB_QUEUE"], "<B", other)
        assert fq.stage_add(3, relabelled) == E["DESC"], "RSRC2 folding belongs to the queue kind"

    # --- 16. SGPRs on the Wave64 targets: declared <= allocated by RSRC1 <= what the target has -------------------
    for name in ("gfx950", "gfx942", "gfx90a"):
        t = kbundle.TARGETS[name]
        desc, code = assemble(t, tiny_kernel(t), "k_tiny", BUILD / f"k_tiny_{name}.o")
        gold = kbundle.pack_bundle(t, desc, code, OBJDUMP, golden=True, generation=0, slot=3, contract=7, wg_size=256)
        rsrc1 = kbundle.parse_descriptor(gold)["rsrc1"]
        alloc = kbundle.allocated_sgprs(t, rsrc1)
        assert alloc == 16 and kbundle.parse_header(gold)["sgprs"] == 2, (name, alloc)
        f64 = Fixture(lib, backend=f"hs_mock_backend_{t.ident}")
        assert f64.init() == 0
        # the kernel's own registers end six below the allocation: VCC, the XNACK mask and flat scratch follow
        own = alloc - kbundle.KB_SGPR_RESERVED
        for sgprs, want in ((own, 0), (own + 1, E["REGS"]), (alloc, E["REGS"]), (24, E["REGS"]), (103, E["REGS"]),
                            (1, E["REGS"])):  # fmt: skip
            assert f64.validate(mut(gold, K["KB_SGPRS"], "<H", sgprs), 3, kbundle.KB_F_GOLDEN) == want, (name, sgprs)
        # RSRC1 itself: 14 blocks (112 registers) are what the assembler allocates for all 102; with 13 the
        # reserved ones do not fit above them, and 15 reach past the target's last register
        for blocks, want in ((14, 0), (13, E["REGS"]), (15, E["REGS"]), (16, E["REGS"])):
            r1 = (rsrc1 & ~(0xF << 6)) | ((blocks - 1) << 6)
            wide = mut(mut2(gold, 0x30, "KB_RSRC1", "<I", r1), K["KB_SGPRS"], "<H", 102)
            assert f64.validate(wide, 3, kbundle.KB_F_GOLDEN) == want, (name, blocks)
        assert f64.validate(mut(gold, K["KB_USER_SGPRS"], "<H", 4), 3, kbundle.KB_F_GOLDEN) == E["REGS"]
        # A declaration that was lowered after the gate (the code uses s20, the header now says 8) is
        # consistent as far as a loader without a decoder can see. What stops it is the receipt: the one of
        # the honest image does not fit these bytes, and the gate issues none for them.
        desc, code = assemble(
            t, tiny_kernel(t, sgprs=24, body="s_mov_b32 s20, s2"), "k_tiny", BUILD / f"k_s20_{name}.o"
        )
        honest = kbundle.pack_bundle(t, desc, code, OBJDUMP, golden=True, generation=0, slot=3, contract=7, wg_size=256)
        assert kbundle.parse_header(honest)["sgprs"] == 21
        receipt = kbundle.issue_receipt(honest, OBJDUMP, name)
        assert f64.validate(honest, 3, kbundle.KB_F_GOLDEN, receipt=receipt) == 0
        lowered = mut(honest, K["KB_SGPRS"], "<H", 8)
        assert f64.validate(lowered, 3, kbundle.KB_F_GOLDEN, receipt=receipt) == E["UNVERIFIED"], name
        try:
            kbundle.issue_receipt(lowered, OBJDUMP, name)
        except kbundle.BundleError as exc:
            assert "uses s20, the bundle declares 8 SGPRs" in str(exc), exc
        else:
            raise AssertionError(f"{name}: the gate issued a receipt for a falsified SGPR declaration")
        # accumulation registers: VGPRs below RSRC3's accumulation offset (8 here), AGPRs from there to the
        # end of what RSRC1 allocates (16)
        desc, code = assemble(t, tiny_kernel(t, vgprs=16), "k_tiny", BUILD / f"k_tiny16_{name}.o")
        wide = kbundle.pack_bundle(t, desc, code, OBJDUMP, golden=True, generation=0, slot=3, contract=7, wg_size=256)
        assert kbundle.allocated_vgprs(t, kbundle.parse_descriptor(wide)["rsrc1"]) == 16
        for field, value, want in (
            ("KB_AGPRS", 8, 0),
            ("KB_AGPRS", 9, E["REGS"]),
            ("KB_VGPRS", 8, 0),
            ("KB_VGPRS", 9, E["REGS"]),
        ):
            assert f64.validate(mut(wide, K[field], "<H", value), 3, kbundle.KB_F_GOLDEN) == want, (name, field, value)

    # --- 17. capacity is a build parameter; all eight targets go through the same core ---------------------------
    lib512 = build_lib("cap512", ("-DHS_SLOT_CAP=512", "-DHS_CELL_CAP=16"))
    f512 = Fixture(lib512, cells=32)
    assert f512.init() == 0 and f512.d(lib512.L["HSX_NCELLS"]) == 16, "cells are capped at HS_CELL_CAP"
    assert f512.golden_add(511, g0) > 0 and f512.seal() == 0
    i511 = f512.stage_add(511, g1)
    assert f512.commit(511, i511) == 0 and f512.entry(511)["va"] == i511 and f512.entry(510) == {}
    for t in kbundle.TARGETS.values():
        queue = kbundle.KB_Q_AQL if t.ident >= 6 else kbundle.KB_Q_PM4  # the kind the mock backend of the target drives
        desc, code = assemble(t, tiny_kernel(t), "k_tiny", BUILD / f"k_tiny_{t.name}.o")
        common = {"slot": 3, "contract": 7, "wg_size": 4 * t.wave, "name": f"k_tiny_{t.name}", "queue": queue}
        gold = kbundle.pack_bundle(t, desc, code, OBJDUMP, golden=True, generation=0, **common)
        cand = kbundle.pack_bundle(t, desc, code, OBJDUMP, golden=False, generation=1, **common)
        for backend in (f"hs_mock_backend_{t.ident}", f"hs_mock_backend_legacy_{t.ident}"):
            ft = Fixture(lib, backend=backend)
            assert ft.init() == 0 and ft.golden_add(3, gold) > 0 and ft.seal() == 0, t.name
            image = ft.stage_add(3, cand)
            assert image > 0 and ft.commit(3, image) == 0 and ft.entry(3)["generation"] == 1, (t.name, image)
            assert ft.entry(3)["wave"] == t.wave and ft.stage_mem(0, 2 * PAGE)[-4:] == struct.pack("<I", t.endpgm)
            other = g1 if t.name != "gfx1201" else None
            if other:
                assert ft.stage_add(3, other) == E["TARGET"], f"{t.name} accepted a gfx1201 image"
        assert Fixture(lib).init() == 0
        f1201 = Fixture(lib)
        assert f1201.init() == 0 and f1201.golden_add(0, g0) > 0 and f1201.seal() == 0
        if t.name != "gfx1201":
            assert f1201.stage_add(0, cand) == E["TARGET"], f"gfx1201 accepted a {t.name} image"

    # --- 18. two threads: a dispatch held inside the core while the control thread swaps and releases -------------
    held = concurrency(lib, gen, gated=True)
    ungated = build_lib("ungated", ("-DHS_TEST_HOOKS", "-DHS_TEST_UNGATED"))
    control = concurrency(ungated, gen, gated=False)
    stressed = stress(lib, gen) + ", " + stress(lib, gen, swaps=1000, dispatchers=3)

    # --- 19. every backend operation was called with a 16-byte aligned stack (SysV), on every path above ---------
    for name, each in (("default", lib), ("512 slots", lib512), ("ungated", ungated)):
        bad_ops = ctypes.c_uint64.in_dll(each, "hs_mock_misaligned").value
        assert not bad_ops, (
            f"{name}: misaligned stack in backend operations {[OPS[i] for i in OPS if bad_ops >> i & 1]}"
        )

    print(f"hot-swap core unit test PASS ({n_cases} planted violations rejected, 8 targets, "
          f"{L['HS_SLOT_CAP']} and 512 slot tables, {held} held-thread scenarios with {control} negative "
          f"controls, {stressed})")  # fmt: skip


_NASM_NAME = {
    "magic": "KB_MAGIC_OFF", "abi": "KB_ABI", "hdr_bytes": "KB_HDR_SIZE", "target": "KB_TARGET", "wave": "KB_WAVE", "queue": "KB_QUEUE",
    "flags": "KB_FLAGS", "generation": "KB_GENERATION", "slot": "KB_SLOT", "contract": "KB_CONTRACT",
    "bundle_bytes": "KB_BUNDLE_BYTES", "code_bytes": "KB_CODE_BYTES", "rsrc1": "KB_RSRC1", "rsrc2": "KB_RSRC2", "rsrc3": "KB_RSRC3",
    "kcp": "KB_KCP", "rsrc3_kind": "KB_RSRC3_KIND", "barrier": "KB_BARRIER", "vgprs": "KB_VGPRS", "sgprs": "KB_SGPRS",
    "agprs": "KB_AGPRS", "user_sgprs": "KB_USER_SGPRS", "lds_bytes": "KB_LDS_BYTES", "lds_dyn_max": "KB_LDS_DYN_MAX",
    "scratch_bytes": "KB_SCRATCH_BYTES", "kernarg_bytes": "KB_KERNARG_BYTES", "wg_size": "KB_WG_SIZE", "grid_mul": "KB_GRID_MUL",
    "grid_shr": "KB_GRID_SHR", "guard": "KB_GUARD", "isa_hash": "KB_ISA_HASH", "ruleset": "KB_RULESET",
    "source_hash": "KB_SOURCE_HASH", "name": "KB_NAME", "rsvd": "KB_RSVD", "crc": "KB_CRC",
}  # fmt: skip


def _fmt_prefix(n: int) -> str:
    """struct format characters of the first n header fields ("64s" counts as one field)."""
    out, fields, fmt = "", 0, kbundle.HDR_STRUCT.format[1:]
    i = 0
    while fields < n:
        j = i
        while fmt[j].isdigit():
            j += 1
        out += fmt[i : j + 1]
        i = j + 1
        fields += 1
    return out


if __name__ == "__main__":
    main()
