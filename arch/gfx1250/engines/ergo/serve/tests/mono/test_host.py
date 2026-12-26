# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Engine side of the monokernel on the CPU (no GPU, no KFD, no weights): test_host.c links the real ergo_batch.o to a fake
packet processor; the kernel image is a stub. Checks packets, grids, kernarg bytes, layer descriptors, unit plans, gates,
cuts and the failure path against a python model.

  test_host.py BUILD [--ref REF_BUILD] [--work DIR]
Run it from a folder without build/: the engine looks there for an image it does not find, and the missing-image cases then fail.
BUILD: a built serve/build. REF_BUILD: the same of the source without the monokernel: packets and kernargs with the switch off
must be byte identical. $NOGPU: optional wrapper script that blocks the GPU devices (run as: python3 $NOGPU cmd ..)."""

import argparse
import os
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PAGES = 66560
NAMES = ("ergo_mono", "ergo_mono_cut")
bad = []
n_checks = 0


def check(cond, what):
    global n_checks
    n_checks += 1
    if not cond:
        bad.append(what)
        if len(bad) <= 40:
            print("FAIL", what)


def build_harness(build, work, tag):
    t = os.path.join(work, tag)
    os.makedirs(t, exist_ok=True)
    weak = [
        f"--weaken-symbol=kfd_mgpu_{s}"
        for s in ("alloc_vram", "alloc_vram_p2p", "alloc_shared", "kick_all", "sync_all")
    ]
    subprocess.check_call(
        ["objcopy", "--globalize-symbol=m_n_gpus", "--redefine-sym", "g_n_gpus=m_n_gpus"]
        + weak
        + [f"{build}/kfd_mgpu.o", f"{t}/k.o"]
    )
    syms = ["cb_kname_tbl", "cb_kv_lptr", "cb_meta_dev", "cb_bt_full_dev", "cb_bt_swa_dev"]
    subprocess.check_call(
        ["objcopy"] + [f"--globalize-symbol={s}" for s in syms] + [f"{build}/ergo_batch.o", f"{t}/b.o"]
    )
    subprocess.check_call(
        [
            "gcc",
            "-O2",
            "-no-pie",
            "-w",
            "-z",
            "noexecstack",
            "-o",
            f"{t}/host",
            f"{HERE}/test_host.c",
            f"{t}/b.o",
            f"{t}/k.o",
        ]
    )
    return f"{t}/host"


def kern_dir(build, work, tag, images):
    d = os.path.join(work, tag)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    for f in os.listdir(build):
        if f.endswith(".bin") and "_mono_" not in f:
            os.symlink(os.path.abspath(os.path.join(build, f)), os.path.join(d, f))
    for name in images:
        with open(os.path.join(d, name), "wb") as fh:
            fh.write(
                bytes(256) + struct.pack("<I", 0xBFB00000) * 64
            )  # a zero kernel descriptor + s_endpgm: a stub, never run
    return d


class Step:
    def __init__(self):
        self.pk = [[], [], [], []]
        self.taps = []  # (layer, [wptr of the 4 queues])
        self.events = []
        self.log = ""
        self.end = None

    def layers(self, g):
        """{layer: packets of queue g}, cut at the tap calls; the last attempt of a repeated step"""
        out, prev = {}, 0
        for il, w in self.taps:
            lo = 0 if il == 0 else prev
            out[il] = [p for p in self.pk[g] if lo <= p["q"] < w[g]]
            prev = w[g]
        return out


class Run:
    def __init__(self, host, kdir):
        self.host, self.kdir, self.cmds = host, kdir, []

    def set(self, **kw):
        for k, v in kw.items():
            self.cmds.append(f"set {k} {v}")

    def step(self, reqs, lm=0):
        """reqs: [(slot, rows, pos)]; lm: 0 argmax, 1 sampling hook, 2 no LM head"""
        self.cmds.append(f"step {lm} {len(reqs)} " + " ".join(f"{s} {r} {p}" for s, r, p in reqs))

    def go(self):
        wrap = ["python3", os.environ["NOGPU"]] if os.environ.get("NOGPU") else []
        r = subprocess.run(  # noqa: PLW1510
            wrap + [self.host, self.kdir],
            input="\n".join(self.cmds) + "\n",
            capture_output=True,
            text=True,
            timeout=600,
        )
        if r.returncode:
            sys.exit(f"harness: exit {r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
        steps, dumps, cur, dump = [], [], None, None
        self.allocs = []
        for line in r.stdout.split("\n"):
            f = line.split(" ")
            if line.startswith("M "):
                self.allocs.append((int(f[1], 16), int(f[2], 16)))
            elif line == "B":
                cur = Step()
            elif cur and line.startswith("P "):
                cur.pk[int(f[1])].append(
                    dict(  # noqa: C408
                        q=int(f[2]),
                        name=f[3][:-4],
                        hdr=int(f[4]),
                        gx=int(f[5]),
                        wx=int(f[6]),
                        lds=int(f[7]),
                        ka=bytes.fromhex(f[9]),
                    )
                )
            elif cur and line.startswith("T "):
                if int(f[1]) == 0:
                    cur.taps = []
                cur.taps.append((int(f[1]), [int(x) for x in f[2:6]]))
            elif cur and line in ("S", "H"):
                cur.events.append(line)
            elif cur and line.startswith("E "):
                cur.end = dict(
                    zip(["rc", "fatal", "seq", "mprev", "fills", "err", "mono", "wsb", "inb"], map(int, f[1:]))
                )
                steps.append(cur)
                cur = None
            elif line.startswith(("L ", "U ", "K ", "A ")):
                dump = dump if dump is not None else {}
                if f[0] == "A":
                    dump[("A", int(f[1]))] = {f[i]: int(f[i + 1], 16) for i in range(2, len(f) - 1, 2)}
                else:
                    dump[(f[0], int(f[1]), int(f[2]))] = bytes.fromhex(f[3])
            elif line.startswith("D "):
                dumps.append(dump or {})
                dump = None
            elif cur:
                cur.log += line + "\n"
        return steps, dumps


# ---------------------------------------------------------------- model
def plan_model(reqs):
    """reqs [(slot, rows, pos)] -> 8192 bytes: [2 types: sliding, global][256 CUs][16 B]"""
    out = bytearray(8192)
    for t in (0, 1):
        span = []
        for slot, rows, pos in reqs:
            if t == 0:
                keys = range(max(0, pos - 511), pos)  # keys a row of the step may still see
                first = keys[0] // 16 if len(keys) else 0
                last = keys[-1] // 16 if len(keys) else 0
            else:
                first, last = 0, max(0, pos - 1) // 16
            span.append((first, last - first + 1))
        w = 2
        while sum((p + w - 1) // w for _, p in span) > 256:
            w += 2
        u, row = 0, 0
        for (slot, rows, pos), (first, pages) in zip(reqs, span):
            n = (pages + w - 1) // w
            for j in range(n):
                struct.pack_into(
                    "<BBBBIII",
                    out,
                    t * 4096 + u * 16,
                    slot,
                    rows,
                    row,
                    j == n - 1,
                    first + j * w,
                    min(w, pages - j * w),
                    pos,
                )
                u += 1
            row += rows
    return bytes(out)


CUTW = {1: 0x0601, 2: 0x0E07, 3: 0x0E01}
IMG = {1: "k_cb_mono_r01a_ergo", 2: "k_cb_mono_r01f_ergo", 3: "k_cb_mono_r01_ergo"}


def mono_packets(st, g):
    return [p for p in st.pk[g] if "_mono_" in p["name"]]


def check_mono_packet(p, d, g, il, M, mprev, seq, cut, nreq, what, flags=6, bound=5000000):
    a = d[("A", g)]
    check(
        (p["gx"], p["wx"], p["lds"]) == (131072, 512, 327680), f"{what}: grid/block/LDS {p['gx']} {p['wx']} {p['lds']}"
    )
    check(p["hdr"] & 0x1FF == 0x102, f"{what}: kernel dispatch with barrier bit, header {p['hdr']:#x}")
    ins = [d[("A", k)]["in"] for k in range(4)]
    ka = struct.pack(
        "<QQ IIIIII II II QQQ 4Q QQ QQQ II QQ",
        a["ltab"],
        a["meta"],
        il,
        il + 1,
        M,
        mprev,
        seq,
        g,
        flags,
        CUTW[cut],
        bound,
        1,
        a["err"],
        a["dbg"],
        a["ws"],
        *ins,
        a["xh"],
        a["xb"],
        a["btf"],
        a["bts"],
        a["tok"],
        PAGES,
        nreq,
        0,
        0,
    )
    ka = ka.ljust(256, b"\0")
    got = p["ka"].ljust(256, b"\0") if len(p["ka"]) < 256 else p["ka"]
    if got != ka:
        diff = [hex(o) for o in range(0, 256, 4) if got[o : o + 4] != ka[o : o + 4]]
        check(False, f"{what}: kernarg differs at {diff[:8]}")
    else:
        check(True, what)


def sig(p):
    return (p["name"], p["hdr"], p["gx"], p["wx"], p["lds"])


def split_ref(pk):
    """one layer of today's path -> (attention half incl. its tail, FFN half)"""
    for i, p in enumerate(pk):
        if "ar" in p["name"] and "tail" in p["name"]:
            return pk[: i + 1], pk[i + 1 :]
    return pk, []


def same_packets(a, b, what):
    for g in range(4):
        x = [sig(p) + (p["ka"],) for p in a.pk[g]]
        y = [sig(p) + (p["ka"],) for p in b.pk[g]]
        if x != y:
            i = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
            check(False, f"{what}: queue {g} differs from packet {i} on ({len(x)} against {len(y)})")
            return
    check(sum(len(q) for q in a.pk) > 1000, what + ": a full step")


def layer_on(il, sliding=1, glob=1):
    return il > 0 and bool(glob if (il + 1) % 4 == 0 else sliding)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("build")
    ap.add_argument("--ref")
    ap.add_argument("--work")
    a = ap.parse_args()
    work = a.work or tempfile.mkdtemp(prefix="test_host.")
    host = build_harness(a.build, work, "h")
    kd = kern_dir(a.build, work, "kern", [f"k_cb_mono_r01{x}_ergo.bin" for x in ("", "a", "f")])
    kd2 = kern_dir(a.build, work, "kern2", ["k_cb_mono_r01_ergo.bin", "k_cb_mono_r01g_ergo.bin"])
    kdf = kern_dir(a.build, work, "kernf", ["k_cb_mono_r01f_ergo.bin"])
    kd0 = kern_dir(a.build, work, "kern0", [])

    # ---- 1. unit plans, kernarg, layer descriptors
    shapes = []
    for ctx in (1, 15, 511, 512, 513, 200000, 800000):
        shapes.append([(0, 7, ctx)])
        shapes.append([(3, 7, ctx), (1, 7, ctx)])
    shapes += [
        [(0, 7, 527)],
        [(0, 7, 528)],
        [(0, 7, 200015)],
        [(0, 7, 16), (1, 7, 543)],
    ]  # a window that starts on a page
    shapes += [
        [(63, 1, 0)],
        [(2, 8, 800000), (5, 8, 1)],
        [(0, 7, 200000), (7, 3, 513)],
        [(4, 1, 16), (9, 8, 17)],
        [(0, 8, PAGES * 16 - 8)],
    ]
    r = Run(host, kd)
    r.set(ergo_mono=64)
    for s in shapes:
        r.step(s, lm=1)
        r.cmds.append("dump")
    steps, dumps = r.go()
    seq, mprev = 0, 0
    for s, st, d in zip(shapes, steps, dumps):
        M = sum(x[1] for x in s)
        what = f"mono all, {s}"
        check(st.end["rc"] == 0 and not st.end["fatal"], f"{what}: rc {st.end}")
        for g in range(4):
            mp = mono_packets(st, g)
            check(len(mp) == 63, f"{what}: {len(mp)} mono packets on queue {g}")
            for k, p in enumerate(mp):
                check_mono_packet(p, d, g, k + 1, M, M if k else mprev, seq + k, 3, len(s), f"{what} g{g} il{k + 1}")
            want = plan_model(s)
            got = d[("U", g, 0)]
            if got != want:
                off = next(i for i in range(0, 8192, 16) if got[i : i + 16] != want[i : i + 16])
                check(
                    False,
                    f"{what}: unit plan type {off // 4096} CU {off % 4096 // 16}: {got[off : off + 16].hex()} model {want[off : off + 16].hex()}",
                )
            else:
                check(True, what)
        seq += 63
        mprev = M
        check((st.end["seq"], st.end["mprev"]) == (seq, mprev), f"{what}: seq/M_prev {st.end}")
    # layer descriptors against the fake ErgoLayer records
    d = dumps[0]
    fields = {
        0x00: 8,
        0x08: 9,
        0x10: 10,
        0x18: 11,
        0x40: 1,
        0x48: 2,
        0x50: 3,
        0x58: 4,
        0x60: 14,
        0x68: 15,
        0x70: 21,
        0x78: 22,
        0x80: 16,
        0x88: 17,
        0x90: 18,
        0x98: 19,
        0xA0: 20,
        0xA8: 23,
        0xB0: 5,
        0xB8: 6,
        0xC0: 7,
    }
    for g in range(4):
        lay = lambda il, i: 0x700000000000 + (g << 32) + (il << 16) + i * 256  # noqa: B023
        for il in range(64):
            x = d[("L", g, il)]
            want = bytearray(256)
            for off, i in fields.items():
                struct.pack_into("<Q", want, off, lay(il, i))
            struct.pack_into("<Q", want, 0xC8, lay(il + 1, 0) if il < 63 else d[("A", g)]["fn"])
            struct.pack_into("<IIII", want, 0xD0, (il + 1) % 4 == 0, il, 0xFFFFFFFF, 0)
            want[0x20:0x40] = d[("K", g, il)]
            check(
                bytes(x) == bytes(want),
                f"descriptor g{g} il{il}: {[hex(o) for o in range(0, 256, 8) if x[o : o + 8] != want[o : o + 8]]}",
            )
            kk = struct.unpack("<4Q", d[("K", g, il)])
            check(kk[0] and kk[1] and bool(kk[2]) == ((il + 1) % 4 == 0), f"KV planes g{g} il{il}")

    # ---- 2. gates: these steps must be today's, packet for packet
    base = [(0, 7, 1000)]
    gates = [
        ("switch 0", {"ergo_mono": 0}, base),
        ("more rows than --mono", {"ergo_mono": 6}, base),
        ("17 rows", {"ergo_mono": 64}, [(0, 8, 100), (1, 8, 100), (2, 1, 100)]),
        ("width off in the mask", {"ergo_mono": 64, "ergo_mono_off": 1 << 7}, base),
        ("3 requests", {"ergo_mono": 64}, [(0, 2, 10), (1, 2, 10), (2, 2, 10)]),
        ("9 rows of a request", {"ergo_mono": 64}, [(0, 9, 100)]),
        ("cut 0", {"ergo_mono": 64, "ergo_mono_cut": 0}, base),
        ("both layer types off", {"ergo_mono": 64, "ergo_mono_sliding": 0, "ergo_mono_global": 0}, base),
        ("sh8", {"ergo_mono": 64, "ergo_sh8": 1}, base),
        ("lamport error", {"ergo_mono": 64, "lamp": 5}, base),
    ]
    reset = {
        "ergo_mono": 0,
        "ergo_mono_cut": 3,
        "ergo_mono_off": 0,
        "ergo_mono_sliding": 1,
        "ergo_mono_global": 1,
        "ergo_sh8": 0,
        "lamp": 0,
    }

    def gate_run(h, kdir, sets):
        r = Run(h, kdir)
        r.step(base)
        for name, kw, reqs in sets:
            if h is host:
                r.set(**{**reset, **kw})
            elif "lamp" in kw:
                r.set(lamp=kw["lamp"])
            r.step(reqs)
            if "lamp" in kw:
                r.set(lamp=0)
        return r.go()[0]

    got = gate_run(host, kd, gates)
    for (name, kw, reqs), st in zip(gates, got[1:]):
        check(not any(mono_packets(st, g) for g in range(4)), f"gate '{name}': sent mono packets")
    noimg = gate_run(host, kd0, [("no image", {"ergo_mono": 64}, base), ("no image, again", {"ergo_mono": 64}, base)])
    check(
        "no kernel image" in noimg[1].log and not any(mono_packets(s, 0) for s in noimg),
        "without the image the switch has no effect",
    )
    if a.ref:
        rhost = build_harness(a.ref, work, "r")
        rkd = kern_dir(a.ref, work, "rkern", [])
        want = gate_run(rhost, rkd, gates)
        for (name, kw, reqs), x, y in zip([("first", {}, base)] + gates, got, want):
            if name == "lamport error":
                check(x.end["rc"] == y.end["rc"], "gate 'lamport error': same result as before")
            same_packets(x, y, f"gate '{name}' against the unchanged source")
        for x, y in zip(noimg, gate_run(rhost, rkd, [("", {}, base), ("", {}, base)])):
            same_packets(x, y, "no image, against the unchanged source")
    else:
        print("no --ref: not compared with the unchanged source")
    r = Run(host, kd)
    r.set(ergo_mono=64, ergo_cb_debug_layers=3)
    r.step(base)
    check(not mono_packets(r.go()[0][0], 0), "gate 'debug layers'")

    # ---- 3. cuts, layer types, images
    nopush = {
        "ergo_ar_push_sh": 0,
        "ergo_ar_push_attn": 0,
        "ergo_ar_push_ffn": 0,
    }  # the shared expert's norm then reads cb_at
    for M_reqs, engine in [
        (q, {}) for q in ([(0, 7, 200000)], [(0, 7, 700), (1, 7, 90000)], [(0, 1, 100)], [(0, 8, 64), (1, 8, 64)])
    ] + [([(0, 7, 3000)], nopush)]:
        M = sum(x[1] for x in M_reqs)
        combos = [(1, 1, 1), (2, 1, 1), (3, 1, 1), (3, 1, 0), (3, 0, 1), (1, 1, 0), (2, 0, 1)]
        r = Run(host, kd)
        r.set(**engine)
        r.step(M_reqs, lm=1)
        for cut, sl, gl in combos:
            r.set(ergo_mono=16, ergo_mono_cut=cut, ergo_mono_sliding=sl, ergo_mono_global=gl)
            r.step(M_reqs, lm=1)
            r.cmds.append("dump")
        steps, dumps = r.go()
        ref = steps[0]
        seq, mprev, lastcut, fills = 0, 0, 0, 0
        for (cut, sl, gl), st, d in zip(combos, steps[1:], dumps):
            what = f"M {M} cut {cut} sliding {sl} global {gl}"
            if lastcut and cut != lastcut:
                mprev, fills = 0, fills + 1
            lastcut = cut
            fills = fills or 1  # the first fill, at set-up
            on = [il for il in range(1, 64) if layer_on(il, sl, gl)]
            s0, m0 = seq, mprev
            for g in range(4):
                rl, ml = ref.layers(g), st.layers(g)
                seq, mprev = s0, m0
                for il in range(64):
                    att, ffn = split_ref(rl[il])
                    check(il == 0 or (att and ffn), f"{what}: layer {il} of today's path has two halves")
                    got = ml[il]
                    if il not in on:
                        check([sig(p) for p in got] == [sig(p) for p in rl[il]], f"{what}: layer {il} as today")
                        continue
                    k = 0 if cut != 2 else len(att)
                    check(
                        len(got) > k and "_mono_" in got[k]["name"] and sum("_mono_" in p["name"] for p in got) == 1,
                        f"{what}: layer {il}: one mono packet at {k}: {[p['name'] for p in got]}",
                    )
                    if len(got) <= k or "_mono_" not in got[k]["name"]:
                        continue
                    want = {1: ffn, 2: att, 3: []}[cut]
                    rest = got[:k] + got[k + 1 :]
                    check(
                        [sig(p) for p in rest] == [sig(p) for p in want],
                        f"{what}: layer {il}: the other half is today's: {[p['name'] for p in rest]} against {[p['name'] for p in want]}",
                    )
                    # their kernargs: the same but for slot numbers and epochs (no pointer may differ)
                    for p, q in zip(rest, want):
                        n = min(len(p["ka"]), len(q["ka"])) // 8 * 8
                        dif = [
                            (o, x, y)
                            for o in range(0, n, 8)
                            for x, y in [
                                (struct.unpack_from("<Q", p["ka"], o)[0], struct.unpack_from("<Q", q["ka"], o)[0])
                            ]
                            if x != y
                        ]
                        # slot numbers and epochs differ (both halves small); two places of one allocation (inbox slots, scratch buffers) may too
                        same = lambda x, y: (
                            (x >> 32 < 0x1000 and y >> 32 < 0x1000)
                            or any(b <= x < b + n and b <= y < b + n for b, n in r.allocs)  # noqa: B023
                        )
                        check(
                            all(same(x, y) for o, x, y in dif),
                            f"{what}: layer {il} {p['name']} kernarg differs: {[(hex(o), hex(x), hex(y)) for o, x, y in dif[:4]]}",
                        )
                    check(got[k]["name"] == IMG[cut], f"{what}: layer {il}: image {got[k]['name']}")
                    check_mono_packet(got[k], d, g, il, M, mprev, seq, cut, len(M_reqs), f"{what} g{g} il{il}")
                    seq += 1
                    mprev = M if cut == 3 else 0
            check(
                (st.end["seq"], st.end["mprev"], st.end["fills"]) == (seq, mprev, fills),
                f"{what}: seq/M_prev/fills {st.end} model {seq} {mprev} {fills}",
            )
    r = Run(host, kd2)
    r.set(ergo_mono=16)
    r.step(base)
    st = r.go()[0][0]
    for il, pk in st.layers(1).items():
        if il:
            want = "k_cb_mono_r01g_ergo" if (il + 1) % 4 == 0 else "k_cb_mono_r01_ergo"
            check([p["name"] for p in pk] == [want], f"two images: layer {il} {[p['name'] for p in pk]}")

    r = Run(host, kdf)  # only the image of cut ffn: the other cuts keep today's kernels
    for cut in (3, 1, 2, 3, 2):
        r.set(ergo_mono=16, ergo_mono_cut=cut)
        r.step(base)
    n = [len(mono_packets(s, 0)) for s in r.go()[0]]
    check(n == [0, 0, 63, 0, 63], f"only r01f: mono packets by step {n}")

    # ---- 4. failure: log, refill, the same step on today's kernels
    for lm in (0, 1, 2):
        for cut in (1, 2, 3):
            r = Run(host, kd)
            r.step(base, lm=lm)
            r.set(ergo_mono=16, ergo_mono_cut=cut)
            r.step(base, lm=lm)
            r.cmds += ["fail 5 1", "poke"]
            r.step(base, lm=lm)
            r.step(base, lm=lm)
            ref, ok, f, after = r.go()[0]
            what = f"failure, cut {cut}, lm mode {lm}"
            check(f.end["rc"] == 0 and f.end["err"] == 0, f"{what}: {f.end}")
            check(
                "step failed: gpu=2 layer=5 phase=6" in f.log
                and "earliest record: gpu=2 cu=17 wave=3 layer=5 site=98 missing=99" in f.log
                and "repeating" in f.log,
                f"{what}: log {f.log!r}",
            )
            check(
                f.end["fills"] == ok.end["fills"] + 1
                and f.end["mprev"] == 0
                and f.end["wsb"] == 255
                and f.end["inb"] == 255,
                f"{what}: slabs refilled {f.end}",
            )
            for g in range(4):
                n_mono = sum("_mono_" in p["name"] for p in ok.pk[g])
                first, second = f.pk[g][: len(ok.pk[g])], f.pk[g][len(ok.pk[g]) :]
                check(
                    sum("_mono_" in p["name"] for p in first) == n_mono
                    and not any("_mono_" in p["name"] for p in second),
                    f"{what}: one attempt with, one without",
                )
                check(
                    [sig(p)[0] for p in second] == [sig(p)[0] for p in ref.pk[g]],
                    f"{what}: the repeat sends today's kernels ({len(second)} against {len(ref.pk[g])})",
                )
            if lm == 1:
                check(f.events.count("H") == 1, f"{what}: sampled once ({f.events})")
            check(
                sum("_mono_" in p["name"] for p in after.pk[0]) == sum("_mono_" in p["name"] for p in ok.pk[0]),
                f"{what}: the next step is a mono step again",
            )
    r = Run(host, kd)
    r.set(ergo_mono=16)
    r.cmds.append("fail 1 100")
    for _ in range(5):
        r.step(base)
    steps = r.go()[0]
    check(
        [bool(mono_packets(s, 0)) for s in steps] == [True, True, True, False, False]
        and steps[2].end["mono"] == 0
        and "off for the rest" in steps[2].log,
        "third failure turns the switch off",
    )

    # ---- 5. on / off alternating (bench: alt ergo_mono 0 64)
    r = Run(host, kd)
    for i in range(6):
        r.set(ergo_mono=64 * (i & 1))
        r.step(base)
    steps = r.go()[0]
    check(
        [s.end["seq"] for s in steps] == [0, 63, 63, 126, 126, 189] and steps[-1].end["fills"] == 1,
        f"alternating: {[s.end['seq'] for s in steps]}",
    )

    print(f"{n_checks} checks, {len(bad)} failed")
    if not a.work:
        shutil.rmtree(work)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
