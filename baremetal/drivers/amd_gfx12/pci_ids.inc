; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; drivers/amd_gfx12/pci_ids.inc - Supported AMD RDNA4 (gfx1201) PCI SKU Table
;
; Matches hal/gpu_ops.inc 24-byte PIC-safe entry layout:
;   dd ((DEVICE_ID << 16) | VENDOR_ID), flags, (name-tbl), (arch-tbl), (tdp-tbl), 0
; ============================================================================

%macro AMD_GPU_SKU 5
    dd ((%1 << 16) | 0x1002), %2, (%3 - gpu_pci_id_table), (%4 - gpu_pci_id_table), (%5 - gpu_pci_id_table), 0
%endmacro

align 8, db 0
gpu_pci_id_table:
    AMD_GPU_SKU 0x7551, 0, s_sku_r9700,  s_arch_gfx1201, s_tdp_300w
    AMD_GPU_SKU 0x7550, 0, s_sku_9070xt, s_arch_gfx1201, s_tdp_304w
    dd 0, 0, 0, 0, 0, 0

s_sku_r9700:    db 'AMD Radeon AI PRO R9700',0
s_sku_9070xt:   db 'AMD Radeon RX 9070 XT',0
s_arch_gfx1201: db 'RDNA4 (gfx1201)',0
s_tdp_300w:     db '300W',0
s_tdp_304w:     db '304W',0
