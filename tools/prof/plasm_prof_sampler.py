#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""plasm_prof_sampler.py - read-only GPU/CPU counter sampler for Plasm profiles (stdlib only).

Samples, every --interval-ms (default 5 ms), with CLOCK_MONOTONIC timestamps:
  per physical GPU (KFD topology nodes -> PCI device with hwmon / gpu_metrics):
    sclk_MHz, mclk_MHz (hwmon freq1/freq2), fclk_MHz (pp_dpm_fclk current level, every --slow-every samples),
    power_W (hwmon power1_input), temp_junction_C, temp_mem_C (hwmon temp2/temp3),
    and from gpu_metrics v1.9 (self-describing attribute table): gfxclk_xcc_min/max_MHz, uclk_MHz,
    socket_power_W, temp_hotspot_C, gfx_busy_pct (mean over XCCs), and throttle residency deltas
    (ppt/socket_thm/hbm_thm/prochot/vr_thm and gfx_below_host_limit_{ppt,thm,total}) per accumulation tick.
  per CPU core the engine runs on (--pid or --pid-name): cpufreq_MHz and util_pct (from /proc/stat).
Only reads files. Never writes sysfs, never changes clocks or power settings.

Output: long-format CSV  t_mono_ns,device,dev_index,gpus,metric,value
Stops on SIGTERM/SIGINT, when --duration-s elapses, or when the --pid-name process exits (after it was seen).
"""

import argparse
import glob
import os
import signal
import struct
import sys
import time
from pathlib import Path

ATTR = {
    0: "temp_hotspot",
    1: "temp_mem",
    2: "temp_vrsoc",
    3: "socket_power",
    4: "avg_gfx_activity",
    5: "avg_umc_activity",
    7: "energy_acc",
    8: "system_clock_counter",
    9: "accumulation_counter",
    10: "prochot_res_acc",
    11: "ppt_res_acc",
    12: "socket_thm_res_acc",
    13: "vr_thm_res_acc",
    14: "hbm_thm_res_acc",
    15: "gfxclk_lock_status",
    32: "firmware_timestamp",
    33: "current_gfxclk",
    34: "current_socclk",
    37: "current_uclk",
    40: "gfx_busy_inst",
    43: "gfx_busy_acc",
    44: "gfx_below_host_limit_ppt_acc",
    45: "gfx_below_host_limit_thm_acc",
    46: "gfx_low_util_acc",
    47: "gfx_below_host_limit_total_acc",
}
TSIZE = {0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4), 5: ("i", 4), 6: ("Q", 8), 7: ("q", 8)}
THROTTLE = (
    "prochot_res_acc",
    "ppt_res_acc",
    "socket_thm_res_acc",
    "vr_thm_res_acc",
    "hbm_thm_res_acc",
    "gfx_below_host_limit_ppt_acc",
    "gfx_below_host_limit_thm_acc",
    "gfx_below_host_limit_total_acc",
)


def rd(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


def parse_metrics(b):
    """gpu_metrics v1.9: header(4) attr_count(i32) then {u64 enc, values[inst]} packed."""
    if not b or len(b) < 8 or b[2] != 1 or b[3] < 9:
        return {}
    size = struct.unpack_from("<H", b, 0)[0]
    n = struct.unpack_from("<i", b, 4)[0]
    off, out = 8, {}
    for _ in range(n):
        if off + 8 > min(size, len(b)):
            break
        enc = struct.unpack_from("<Q", b, off)[0]
        off += 8
        typ = (enc >> 20) & 0xF
        aid = (enc >> 10) & 0x3FF
        inst = enc & 0x3FF
        if typ not in TSIZE:
            break
        fmt, sz = TSIZE[typ]
        vals = list(struct.unpack_from("<%d%s" % (inst, fmt), b, off))
        off += sz * inst
        if aid in ATTR:
            mx = (1 << (8 * sz)) - 1
            out[ATTR[aid]] = [v for v in vals if v != mx and v != -1]
    return out


def gpu_devices():
    """KFD nodes -> physical PCI device dirs with hwmon (DPX: two logical GPUs per device)."""
    devs = {}
    for g in range(8):
        props = rd(f"/sys/class/kfd/kfd/topology/nodes/{g + 2}/properties")
        if not props:
            continue
        p = dict(l.split(" ", 1) for l in props.decode().splitlines() if " " in l)
        minor = p.get("drm_render_minor", "").strip()
        dom = int(p.get("domain", "0"))
        # the PCI device of this domain carries hwmon / gpu_metrics
        cand = [d for d in glob.glob(f"/sys/bus/pci/devices/{dom:04x}:*") if os.path.exists(d + "/gpu_metrics")]
        if not cand:
            continue
        d = os.path.realpath(cand[0])
        devs.setdefault(d, []).append((g, minor))
    out = []
    for i, (d, gl) in enumerate(sorted(devs.items())):
        hw = glob.glob(d + "/hwmon/hwmon*")
        out.append(
            {
                "index": i,
                "path": d,
                "name": os.path.basename(d),
                "gpus": "+".join(f"GPU{g}" for g, _ in gl),
                "hwmon": hw[0] if hw else None,
            }
        )
    return out


def find_pid(name):
    for p in glob.glob("/proc/[0-9]*/comm"):
        try:
            if Path(p).read_text().strip() == name:
                return int(p.split("/")[2])
        except OSError:
            pass
    return None


def pid_cpus(pid):
    cpus = set()
    for t in glob.glob(f"/proc/{pid}/task/*/stat"):
        s = rd(t)
        if s:
            f = s.decode().rsplit(")", 1)[1].split()
            cpus.add(int(f[36]))
    return cpus


def cpu_times():
    out = {}
    with open("/proc/stat") as fh:
        for line in fh:
            if line.startswith("cpu") and line[3].isdigit():
                f = line.split()
                v = list(map(int, f[1:9]))
                out[int(f[0][3:])] = (v[3] + v[4], sum(v))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interval-ms", type=float, default=5.0)
    ap.add_argument("--slow-every", type=int, default=20, help="read pp_dpm_fclk every N samples")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pid", type=int)
    ap.add_argument("--pid-name", default=None)
    ap.add_argument("--duration-s", type=float, default=0)
    a = ap.parse_args()
    stop = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
    devs = gpu_devices()
    with open(a.out, "w", buffering=1 << 20) as out:
        out.write("t_mono_ns,device,dev_index,gpus,metric,value\n")
        now = lambda: time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        t_start = now()
        period = int(a.interval_ms * 1e6)
        nxt = t_start
        prev_acc = {}
        prev_cpu = cpu_times()
        pid, seen, cpus, it = a.pid, False, set(), 0
        cost = []
        while not stop[0]:
            t = now()
            if a.duration_s and t - t_start > a.duration_s * 1e9:
                break
            if it % 50 == 0:
                if a.pid_name and not pid:
                    pid = find_pid(a.pid_name)
                if pid:
                    if os.path.exists(f"/proc/{pid}"):
                        seen = True
                        cpus = pid_cpus(pid) or cpus
                    elif seen:
                        break
            rows = []
            for d in devs:
                dn, di, dg = d["name"], d["index"], d["gpus"]
                hw = d["hwmon"]
                if hw:
                    for fn, m, sc in (
                        ("freq1_input", "sclk_MHz", 1e-6),
                        ("freq2_input", "mclk_MHz", 1e-6),
                        ("power1_input", "power_W", 1e-6),
                        ("temp2_input", "temp_junction_C", 1e-3),
                        ("temp3_input", "temp_mem_C", 1e-3),
                    ):
                        v = rd(f"{hw}/{fn}")
                        if v:
                            rows.append((t, dn, di, dg, m, int(v) * sc))
                if it % a.slow_every == 0:
                    v = rd(d["path"] + "/pp_dpm_fclk")
                    if v:
                        for line in v.decode().splitlines():
                            if line.strip().endswith("*"):
                                rows.append(
                                    (
                                        t,
                                        dn,
                                        di,
                                        dg,
                                        "fclk_MHz",
                                        float(line.split(":")[1].strip().rstrip("*").strip()[:-3]),
                                    )
                                )
                gm = parse_metrics(rd(d["path"] + "/gpu_metrics"))
                if gm:
                    if gm.get("current_gfxclk"):
                        g = gm["current_gfxclk"]
                        rows.append((t, dn, di, dg, "gfxclk_xcc_min_MHz", min(g)))
                        rows.append((t, dn, di, dg, "gfxclk_xcc_max_MHz", max(g)))
                    if gm.get("current_uclk"):
                        rows.append((t, dn, di, dg, "uclk_MHz", max(gm["current_uclk"])))
                    if gm.get("socket_power"):
                        rows.append((t, dn, di, dg, "socket_power_W", gm["socket_power"][0]))
                    if gm.get("temp_hotspot"):
                        rows.append((t, dn, di, dg, "temp_hotspot_C", gm["temp_hotspot"][0]))
                    if gm.get("gfx_busy_inst"):
                        b = gm["gfx_busy_inst"]
                        rows.append((t, dn, di, dg, "gfx_busy_pct", sum(b) / len(b)))
                    acc = gm.get("accumulation_counter", [None])[0]
                    pa = prev_acc.get(dn)
                    if acc is not None and pa and acc > pa[0]:
                        da = acc - pa[0]
                        for k in THROTTLE:
                            if gm.get(k) and k in pa[1]:
                                rows.append(
                                    (
                                        t,
                                        dn,
                                        di,
                                        dg,
                                        "thr_" + k.replace("_acc", "") + "_frac",
                                        (gm[k][0] - pa[1][k]) / da,
                                    )
                                )
                    if acc is not None and (not pa or acc != pa[0]):
                        prev_acc[dn] = (acc, {k: gm[k][0] for k in THROTTLE if gm.get(k)})
            if cpus:
                ct = cpu_times()
                for c in sorted(cpus):
                    v = rd(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq")
                    if v:
                        rows.append((t, f"cpu{c}", c, "", "cpufreq_MHz", int(v) / 1e3))
                    if c in ct and c in prev_cpu and ct[c][1] > prev_cpu[c][1]:
                        idle = ct[c][0] - prev_cpu[c][0]
                        tot = ct[c][1] - prev_cpu[c][1]
                        rows.append((t, f"cpu{c}", c, "", "util_pct", 100.0 * (1 - idle / tot)))
                prev_cpu = ct
            out.writelines("%d,%s,%d,%s,%s,%.3f\n" % r for r in rows)
            it += 1
            t1 = now()
            cost.append(t1 - t)
            nxt += period
            if nxt < t1:
                nxt = t1 + period
            time.sleep(max(0, (nxt - now()) / 1e9))
    cost.sort()
    if cost:
        print(
            f"samples={len(cost)} devices={len(devs)} cpus={sorted(cpus)} sample_cost_us p50={cost[len(cost) // 2] / 1e3:.0f} "
            f"p99={cost[int(len(cost) * 0.99)] / 1e3:.0f}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
