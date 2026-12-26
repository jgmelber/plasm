#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Build a tiny UEFI ESP image for BOOTX64.EFI and boot it in QEMU OVMF with
VFIO passthrough of an AMD GPU (default: 0000:13:00.0 on shark-a).

Always restores the GPU back to amdgpu on exit (even on error or timeout).
"""

import os
import re
import selectors
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEV = os.environ.get("AMD_PCI_DEV", "0000:13:00.0")
BUILD = Path(os.environ.get("BUILD_DIR", "build"))
EFI = BUILD / "BOOTX64.EFI"
AMDFW = BUILD / "AMDFW.DAT"
ISO_DIR = BUILD / "amd-m0-iso"
ESP = ISO_DIR / "esp.img"
ISO = BUILD / "amd-m0.iso"
VARS = BUILD / "amd-m0-vars.fd"


def run_sudo(cmd, input_text=None):
    return subprocess.run(
        ["sudo"] + cmd,
        input=input_text,
        text=True,
        capture_output=True,
        check=False,
    )


def current_driver(dev: str) -> str:
    p = Path(f"/sys/bus/pci/devices/{dev}/driver")
    return p.resolve().name if p.exists() else ""


def bind_vfio(dev: str, preserve_post: bool = True):
    run_sudo(["modprobe", "vfio-pci"])
    cur = current_driver(dev)
    if cur and cur != "vfio-pci":
        r = run_sudo(["tee", f"/sys/bus/pci/drivers/{cur}/unbind"], dev + "\n")
        assert r.returncode == 0, f"unbind {cur} failed: {r.stderr}"
    if cur != "vfio-pci":
        run_sudo(["tee", f"/sys/bus/pci/devices/{dev}/driver_override"], "vfio-pci\n")
        run_sudo(["tee", "/sys/bus/pci/drivers_probe"], dev + "\n")
    assert current_driver(dev) == "vfio-pci", f"failed to bind {dev} to vfio-pci"
    if preserve_post:
        # Preserve VBIOS POST state (PSP SOS / SMU / GC) across VFIO assignment
        # by suppressing VFIO's FLR (per start-gpu-vm.sh for gfx1201).
        run_sudo(["tee", f"/sys/bus/pci/devices/{dev}/reset_method"], "\n")


def restore_amdgpu(dev: str):
    run_sudo(["tee", f"/sys/bus/pci/devices/{dev}/reset_method"], "flr bus\n")
    cur = current_driver(dev)
    if cur and cur != "amdgpu":
        run_sudo(["tee", f"/sys/bus/pci/drivers/{cur}/unbind"], dev + "\n")
    run_sudo(["tee", f"/sys/bus/pci/devices/{dev}/driver_override"], "\n")
    run_sudo(["tee", "/sys/bus/pci/drivers_probe"], dev + "\n")


def make_esp(model_path: Path | None = None, efi_path: Path | None = None):
    efi = efi_path if efi_path is not None else EFI
    assert efi.exists(), f"missing {efi}"
    if not AMDFW.exists() and Path("/lib/firmware/amdgpu/psp_14_0_3_sos.bin.zst").exists():
        packer = Path(__file__).resolve().parent.parent / "drivers" / "amd_gfx12" / "pack_amdfw.py"
        if packer.exists():
            subprocess.check_call([sys.executable, str(packer), "-o", str(AMDFW)])
    ISO_DIR.mkdir(parents=True, exist_ok=True)
    if ESP.exists():
        ESP.unlink()
    if ISO.exists():
        ISO.unlink()
    esp_size = "768M" if model_path is not None else "36M"
    subprocess.check_call(["truncate", "-s", esp_size, str(ESP)])
    subprocess.check_call(["mkfs.vfat", "-F", "32", "-n", "AMDM0ESP", str(ESP)], stdout=subprocess.DEVNULL)
    subprocess.check_call(["mmd", "-i", str(ESP), "::/EFI", "::/EFI/BOOT"])
    subprocess.check_call(["mcopy", "-i", str(ESP), str(efi), "::/EFI/BOOT/BOOTX64.EFI"])
    if AMDFW.exists():
        subprocess.check_call(["mcopy", "-i", str(ESP), str(AMDFW), "::/AMDFW.DAT"])
    if model_path is not None:
        assert model_path.exists(), f"missing model {model_path}"
        subprocess.check_call(["mcopy", "-i", str(ESP), str(model_path), "::/MODEL.DAT"])
    else:
        subprocess.check_call(
            [
                "xorriso",
                "-as",
                "mkisofs",
                "-quiet",
                "-V",
                "AMDM0",
                "-e",
                "esp.img",
                "-no-emul-boot",
                "-o",
                str(ISO),
                str(ISO_DIR),
            ]
        )


def main():
    argv = sys.argv[1:]
    model_path = None
    qwen4_s1 = None
    qwen4_s2 = None
    dflash2_w = None
    dflash2_cb = None
    efi_path = None
    smp = 1
    commands = []
    i = 0
    while i < len(argv):
        if argv[i] == "--model" and i + 1 < len(argv):
            model_path = Path(argv[i + 1])
            i += 2
        elif argv[i] == "--qwen4-s1" and i + 1 < len(argv):
            qwen4_s1 = Path(argv[i + 1])
            i += 2
        elif argv[i] == "--qwen4-s2" and i + 1 < len(argv):
            qwen4_s2 = Path(argv[i + 1])
            i += 2
        elif argv[i] == "--dflash2-w" and i + 1 < len(argv):
            dflash2_w = Path(argv[i + 1])
            i += 2
        elif argv[i] == "--dflash2-cb" and i + 1 < len(argv):
            dflash2_cb = Path(argv[i + 1])
            i += 2
        elif argv[i] == "--efi" and i + 1 < len(argv):
            efi_path = Path(argv[i + 1])
            i += 2
        elif argv[i] == "--smp" and i + 1 < len(argv):
            smp = int(argv[i + 1])
            assert smp >= 1, f"invalid --smp {smp}"
            i += 2
        else:
            commands.append(argv[i])
            i += 1
    is_dflash2 = dflash2_w is not None or dflash2_cb is not None
    is_qwen4 = qwen4_s1 is not None or qwen4_s2 is not None or is_dflash2
    if is_qwen4:
        assert qwen4_s1 is not None and qwen4_s1.exists(), f"missing --qwen4-s1 {qwen4_s1}"
        assert qwen4_s2 is not None and qwen4_s2.exists(), f"missing --qwen4-s2 {qwen4_s2}"
        if is_dflash2:
            assert dflash2_w is not None and dflash2_w.exists(), f"missing --dflash2-w {dflash2_w}"
            assert dflash2_cb is not None and dflash2_cb.exists(), f"missing --dflash2-cb {dflash2_cb}"
        if efi_path is None:
            efi_path = BUILD / ("BOOTX64_QWEN4_DFLASH2.EFI" if is_dflash2 else "BOOTX64_QWEN4.EFI")
    if not commands:
        commands = ["shutdown"] if is_qwen4 else ["pat", "selftest", "shutdown"]

    make_esp(model_path, efi_path)
    shutil.copyfile("/usr/share/OVMF/OVMF_VARS_4M.fd", VARS)

    orig_drv = current_driver(DEV)
    bind_vfio(DEV)
    try:
        boot_drive = (
            ["-drive", f"format=raw,file={ESP}"] if model_path is not None else ["-cdrom", str(ISO), "-boot", "order=d"]
        )
        extra_drives = []
        if is_qwen4:
            extra_drives = [
                "-drive",
                f"if=virtio,format=raw,readonly=on,file={qwen4_s1}",
                "-drive",
                f"if=virtio,format=raw,readonly=on,file={qwen4_s2}",
            ]
            if is_dflash2:
                extra_drives += [
                    "-drive",
                    f"if=virtio,format=raw,readonly=on,file={dflash2_w}",
                    "-drive",
                    f"if=virtio,format=raw,readonly=on,file={dflash2_cb}",
                ]
        ram_size = "46G" if is_dflash2 else ("44G" if is_qwen4 else "4G")
        args = [
            "sudo",
            "qemu-system-x86_64",
            "-machine",
            "q35,accel=kvm",
            "-cpu",
            "host,host-phys-bits=on",
            "-smp",
            str(smp),
            "-m",
            ram_size,
            "-vga",
            "std",
            "-display",
            "none",
            "-serial",
            "stdio",
            "-monitor",
            "none",
            "-net",
            "none",
            "-fw_cfg",
            "name=opt/ovmf/X-PciMmio64Mb,string=65536",
            "-drive",
            "if=pflash,unit=0,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd",
            "-drive",
            f"if=pflash,unit=1,format=raw,file={VARS}",
            *boot_drive,
            *extra_drives,
            "-device",
            "pcie-root-port,id=rp0,slot=0,chassis=1,bus=pcie.0",
            "-device",
            f"vfio-pci,host={DEV},bus=rp0,rombar=1",
        ]
        log = bytearray()
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        timeout_s = 600 if is_qwen4 else (180 if model_path is not None else 45)
        try:
            sel = selectors.DefaultSelector()
            sel.register(proc.stdout, selectors.EVENT_READ)
            start = time.monotonic()
            prompts = 0
            while time.monotonic() - start < timeout_s:
                if not sel.select(0.5):
                    if proc.poll() is not None:
                        break
                    continue
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                log.extend(chunk)
                sys.stdout.buffer.write(re.sub(rb"\x1b\[[0-?]*[ -/]*[@-~]", b"", chunk).replace(b"\r", b""))
                sys.stdout.buffer.flush()
                if log.count(b"m0> ") > prompts and prompts < len(commands):
                    proc.stdin.write(commands[prompts].encode() + b"\r")
                    proc.stdin.flush()
                    prompts += 1
        finally:
            if proc.poll() is None:
                run_sudo(["pkill", "-TERM", "qemu-system-x86_64"])
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    run_sudo(["pkill", "-KILL", "qemu-system-x86_64"])
                    proc.kill()
        clean = re.sub(rb"\x1b\[[0-?]*[ -/]*[@-~]", b"", bytes(log)).replace(b"\r", b"")
        assert b"M0-AMD PROBE PASS" in clean, "M0-AMD PROBE PASS not seen!"
        assert b"selftest PASS" in clean or "selftest" not in commands, "selftest failed!"
    finally:
        if orig_drv == "amdgpu":
            restore_amdgpu(DEV)
            print(f"Restored {DEV} -> driver={current_driver(DEV)}")
        else:
            print(f"Left {DEV} on driver={current_driver(DEV)} (orig={orig_drv or 'none'})")


if __name__ == "__main__":
    main()
