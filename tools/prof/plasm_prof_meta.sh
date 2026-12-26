#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# plasm_prof_meta.sh [engine_binary] > meta.json : read-only node/GPU/driver facts for trace metadata.
# Reads sysfs only (no rocminfo, no amd-smi writes).
ENG=${1:-}
py=$(command -v python3)
$py - "$ENG" <<'PY'
import glob, hashlib, json, os, socket, sys
def rd(p):
    try: return open(p).read().strip()
    except OSError: return None
m = {"node": socket.gethostname(), "kernel": os.uname().release,
     "amdgpu_version": rd("/sys/module/amdgpu/version")}
if sys.argv[1] and os.path.exists(sys.argv[1]):
    m["engine_sha256"] = hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest()[:16]
gpus = []
for g in range(8):
    pr = rd(f"/sys/class/kfd/kfd/topology/nodes/{g+2}/properties")
    if not pr: continue
    p = dict(l.split(" ", 1) for l in pr.splitlines() if " " in l)
    dom = int(p.get("domain", "0"))
    pci = [d for d in glob.glob(f"/sys/bus/pci/devices/{dom:04x}:*") if os.path.exists(d + "/gpu_metrics")]
    gpus.append({"gpu": g, "kfd_node": g + 2, "gpu_id": rd(f"/sys/class/kfd/kfd/topology/nodes/{g+2}/gpu_id"),
                 "render_minor": p.get("drm_render_minor"), "pci": os.path.basename(pci[0]) if pci else None,
                 "location_id": p.get("location_id"), "num_xcc": p.get("num_xcc")})
m["gpu_map"] = gpus
fw = {}
for d in sorted({g["pci"] for g in gpus if g["pci"]}):
    base = f"/sys/bus/pci/devices/{d}"
    fw[d] = {os.path.basename(f): rd(f) for f in sorted(glob.glob(base + "/fw_version/*_fw_version"))
             if os.path.basename(f).split("_")[0] in ("mec", "rlc", "smc", "sdma", "ta", "sos")}
    fw[d]["vbios"] = rd(base + "/vbios_version")
    fw[d]["partition"] = rd(base + "/current_compute_partition")
m["firmware"] = fw
print(json.dumps(m, indent=1))
PY
