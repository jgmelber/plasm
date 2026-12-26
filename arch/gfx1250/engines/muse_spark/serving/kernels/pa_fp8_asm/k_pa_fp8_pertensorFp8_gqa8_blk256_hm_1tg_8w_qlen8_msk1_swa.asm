; SPDX-License-Identifier: MIT
; GFX1250 FP8 paged-attention decode kernel (k_pa_fp8_pertensorFp8_gqa8_blk256_hm_1tg_8w_qlen8_msk1_swa).
; Origin: ROCm/aiter hsa/gfx1250/pa_decode_bf16 (MIT License, Copyright (c) Advanced Micro Devices, Inc.).
bits 64
org 0
; ---- ELF header, program headers, .note, .dynsym, .gnu.hash, .hash, .dynstr: file 0x0..0x580 (1408 bytes)
    db 0x7f,0x45,0x4c,0x46,0x02,0x01,0x01,0x40,0x04,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x03,0x00,0xe0,0x00,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x40,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x48,0x7c,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x49,0x05,0x00,0x00,0x40,0x00,0x38,0x00,0x08,0x00,0x40,0x00,0x0e,0x00,0x0c,0x00
    db 0x06,0x00,0x00,0x00,0x04,0x00,0x00,0x00,0x40,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x40,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x40,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0xc0,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0xc0,0x01,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x08,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x04,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0xc0,0x05,0x00,0x00,0x00,0x00,0x00,0x00
    db 0xc0,0x05,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x10,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x01,0x00,0x00,0x00,0x05,0x00,0x00,0x00,0x00,0x06,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x16,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x16,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x74,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x74,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x10,0x00,0x00,0x00,0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x06,0x00,0x00,0x00
    db 0x00,0x7a,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x9a,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x9a,0x00,0x00,0x00,0x00,0x00,0x00,0x70,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x06,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x10,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x02,0x00,0x00,0x00,0x06,0x00,0x00,0x00,0x00,0x7a,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x9a,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x9a,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x70,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x70,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x08,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x52,0xe5,0x74,0x64,0x04,0x00,0x00,0x00
    db 0x00,0x7a,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x9a,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x9a,0x00,0x00,0x00,0x00,0x00,0x00,0x70,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x06,0x00,0x00,0x00,0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x51,0xe5,0x74,0x64,0x06,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x04,0x00,0x00,0x00,0x04,0x00,0x00,0x00
    db 0x00,0x02,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x02,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x02,0x00,0x00,0x00,0x00,0x00,0x00,0x28,0x02,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x28,0x02,0x00,0x00,0x00,0x00,0x00,0x00,0x04,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x07,0x00,0x00,0x00,0x13,0x02,0x00,0x00,0x20,0x00,0x00,0x00,0x41,0x4d,0x44,0x47
    db 0x50,0x55,0x00,0x00,0x83,0xae,0x61,0x6d,0x64,0x68,0x73,0x61,0x2e,0x6b,0x65,0x72
    db 0x6e,0x65,0x6c,0x73,0x91,0x8e,0xa5,0x2e,0x61,0x72,0x67,0x73,0x91,0x83,0xa7,0x2e
    db 0x6f,0x66,0x66,0x73,0x65,0x74,0x00,0xa5,0x2e,0x73,0x69,0x7a,0x65,0xcc,0x90,0xab
    db 0x2e,0x76,0x61,0x6c,0x75,0x65,0x5f,0x6b,0x69,0x6e,0x64,0xa8,0x62,0x79,0x5f,0x76
    db 0x61,0x6c,0x75,0x65,0xb9,0x2e,0x67,0x72,0x6f,0x75,0x70,0x5f,0x73,0x65,0x67,0x6d
    db 0x65,0x6e,0x74,0x5f,0x66,0x69,0x78,0x65,0x64,0x5f,0x73,0x69,0x7a,0x65,0x00,0xb6
    db 0x2e,0x6b,0x65,0x72,0x6e,0x61,0x72,0x67,0x5f,0x73,0x65,0x67,0x6d,0x65,0x6e,0x74
    db 0x5f,0x61,0x6c,0x69,0x67,0x6e,0x08,0xb5,0x2e,0x6b,0x65,0x72,0x6e,0x61,0x72,0x67
    db 0x5f,0x73,0x65,0x67,0x6d,0x65,0x6e,0x74,0x5f,0x73,0x69,0x7a,0x65,0xcc,0x90,0xb8
    db 0x2e,0x6d,0x61,0x78,0x5f,0x66,0x6c,0x61,0x74,0x5f,0x77,0x6f,0x72,0x6b,0x67,0x72
    db 0x6f,0x75,0x70,0x5f,0x73,0x69,0x7a,0x65,0xcd,0x02,0x00,0xa5,0x2e,0x6e,0x61,0x6d
    db 0x65,0xd9,0x44,0x5f,0x5a,0x4e,0x35,0x61,0x69,0x74,0x65,0x72,0x35,0x36,0x70,0x61
    db 0x5f,0x66,0x70,0x38,0x5f,0x70,0x65,0x72,0x74,0x65,0x6e,0x73,0x6f,0x72,0x46,0x70
    db 0x38,0x5f,0x67,0x71,0x61,0x38,0x5f,0x62,0x6c,0x6b,0x32,0x35,0x36,0x5f,0x68,0x6d
    db 0x5f,0x31,0x74,0x67,0x5f,0x38,0x77,0x5f,0x71,0x6c,0x65,0x6e,0x38,0x5f,0x6d,0x73
    db 0x6b,0x31,0x5f,0x73,0x77,0x61,0x45,0xbb,0x2e,0x70,0x72,0x69,0x76,0x61,0x74,0x65
    db 0x5f,0x73,0x65,0x67,0x6d,0x65,0x6e,0x74,0x5f,0x66,0x69,0x78,0x65,0x64,0x5f,0x73
    db 0x69,0x7a,0x65,0x00,0xab,0x2e,0x73,0x67,0x70,0x72,0x5f,0x63,0x6f,0x75,0x6e,0x74
    db 0x6a,0xa7,0x2e,0x73,0x79,0x6d,0x62,0x6f,0x6c,0xd9,0x47,0x5f,0x5a,0x4e,0x35,0x61
    db 0x69,0x74,0x65,0x72,0x35,0x36,0x70,0x61,0x5f,0x66,0x70,0x38,0x5f,0x70,0x65,0x72
    db 0x74,0x65,0x6e,0x73,0x6f,0x72,0x46,0x70,0x38,0x5f,0x67,0x71,0x61,0x38,0x5f,0x62
    db 0x6c,0x6b,0x32,0x35,0x36,0x5f,0x68,0x6d,0x5f,0x31,0x74,0x67,0x5f,0x38,0x77,0x5f
    db 0x71,0x6c,0x65,0x6e,0x38,0x5f,0x6d,0x73,0x6b,0x31,0x5f,0x73,0x77,0x61,0x45,0x2e
    db 0x6b,0x64,0xb8,0x2e,0x75,0x6e,0x69,0x66,0x6f,0x72,0x6d,0x5f,0x77,0x6f,0x72,0x6b
    db 0x5f,0x67,0x72,0x6f,0x75,0x70,0x5f,0x73,0x69,0x7a,0x65,0x01,0xb3,0x2e,0x75,0x73
    db 0x65,0x73,0x5f,0x64,0x79,0x6e,0x61,0x6d,0x69,0x63,0x5f,0x73,0x74,0x61,0x63,0x6b
    db 0xc2,0xab,0x2e,0x76,0x67,0x70,0x72,0x5f,0x63,0x6f,0x75,0x6e,0x74,0xcd,0x02,0x00
    db 0xaf,0x2e,0x77,0x61,0x76,0x65,0x66,0x72,0x6f,0x6e,0x74,0x5f,0x73,0x69,0x7a,0x65
    db 0x20,0xb9,0x2e,0x77,0x6f,0x72,0x6b,0x67,0x72,0x6f,0x75,0x70,0x5f,0x70,0x72,0x6f
    db 0x63,0x65,0x73,0x73,0x6f,0x72,0x5f,0x6d,0x6f,0x64,0x65,0x01,0xad,0x61,0x6d,0x64
    db 0x68,0x73,0x61,0x2e,0x74,0x61,0x72,0x67,0x65,0x74,0xba,0x61,0x6d,0x64,0x67,0x63
    db 0x6e,0x2d,0x61,0x6d,0x64,0x2d,0x61,0x6d,0x64,0x68,0x73,0x61,0x2d,0x2d,0x67,0x66
    db 0x78,0x31,0x32,0x35,0x30,0xae,0x61,0x6d,0x64,0x68,0x73,0x61,0x2e,0x76,0x65,0x72
    db 0x73,0x69,0x6f,0x6e,0x92,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x01,0x00,0x00,0x00,0x12,0x03,0x07,0x00,0x00,0x16,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x46,0x00,0x00,0x00,0x11,0x00,0x06,0x00
    db 0x80,0x05,0x00,0x00,0x00,0x00,0x00,0x00,0x40,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x01,0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x1a,0x00,0x00,0x00
    db 0x00,0x40,0x02,0x01,0x80,0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x50,0xc5,0x16,0x62
    db 0x8f,0xe1,0x89,0x9e,0x03,0x00,0x00,0x00,0x03,0x00,0x00,0x00,0x02,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x5f,0x5a,0x4e,0x35,0x61,0x69,0x74,0x65,0x72,0x35,0x36
    db 0x70,0x61,0x5f,0x66,0x70,0x38,0x5f,0x70,0x65,0x72,0x74,0x65,0x6e,0x73,0x6f,0x72
    db 0x46,0x70,0x38,0x5f,0x67,0x71,0x61,0x38,0x5f,0x62,0x6c,0x6b,0x32,0x35,0x36,0x5f
    db 0x68,0x6d,0x5f,0x31,0x74,0x67,0x5f,0x38,0x77,0x5f,0x71,0x6c,0x65,0x6e,0x38,0x5f
    db 0x6d,0x73,0x6b,0x31,0x5f,0x73,0x77,0x61,0x45,0x00,0x5f,0x5a,0x4e,0x35,0x61,0x69
    db 0x74,0x65,0x72,0x35,0x36,0x70,0x61,0x5f,0x66,0x70,0x38,0x5f,0x70,0x65,0x72,0x74
    db 0x65,0x6e,0x73,0x6f,0x72,0x46,0x70,0x38,0x5f,0x67,0x71,0x61,0x38,0x5f,0x62,0x6c
    db 0x6b,0x32,0x35,0x36,0x5f,0x68,0x6d,0x5f,0x31,0x74,0x67,0x5f,0x38,0x77,0x5f,0x71
    db 0x6c,0x65,0x6e,0x38,0x5f,0x6d,0x73,0x6b,0x31,0x5f,0x73,0x77,0x61,0x45,0x2e,0x6b
    db 0x64,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
; KD: group_segment(LDS)=0 private=0 kernarg_size=144 entry_off=4224
; KD: rsrc1=0xc00c001f rsrc2=0x00001384 rsrc3=0x00000e50 props=0x0408 kernarg_preload=0x0000
; ---- .rodata = amdhsa kernel descriptor: file 0x580..0x5c0 (64 bytes)
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x90,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x80,0x10,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x50,0x0e,0x00,0x00
    db 0x1f,0x00,0x0c,0xc0,0x84,0x13,0x00,0x00,0x08,0x04,0x00,0x00,0x00,0x00,0x00,0x00
; ---- padding before .text: file 0x5c0..0x600 (64 bytes)
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
; ---- .text: file 0x600, vaddr 0x1600; label names = vaddr
text_start:
    dd 0xB0804009   ; s_version UC_VERSION_GFX12|UC_VERSION_W32_BIT
    dd 0x8B01FF01, 0x01FFFFFF   ; s_and_b32 s1, s1, 0x1ffffff
    dd 0xF4006800, 0xF8000000   ; s_load_b256 s[32:39], s[0:1], 0x0
    dd 0xF4006A00, 0xF8000020   ; s_load_b256 s[40:47], s[0:1], 0x20
    dd 0xF4004400, 0xF8000040   ; s_load_b128 s[16:19], s[0:1], 0x40
    dd 0xF4004F00, 0xF8000050   ; s_load_b128 s[60:63], s[0:1], 0x50
    dd 0xBFC70000   ; s_wait_kmcnt 0x0
    dd 0xBF800000   ; s_nop 0
    dd 0x32200085   ; v_lshrrev_b32_e32 v16, 5, v0
    dd 0x7E040510   ; v_readfirstlane_b32 s2, v16
    dd 0xBF88F19F   ; s_wait_alu depctr_va_sdst(0)
    dd 0x37FE009F   ; v_and_b32_e32 v255, 31, v0
    dd 0x7FFC0280   ; v_mov_b32_e32 v254, 0
    dd 0x8B01FF01, 0x01FFFFFF   ; s_and_b32 s1, s1, 0x1ffffff
    dd 0x9348FF72, 0x0004000C   ; s_bfe_u32 s72, ttmp6, 0x4000c
    dd 0x80488148   ; s_add_co_u32 s72, s72, 1
    dd 0x96487548   ; s_mul_i32 s72, s72, ttmp9
    dd 0x8B498F72   ; s_and_b32 s73, ttmp6, 15
    dd 0x80484948   ; s_add_co_u32 s72, s72, s73
    dd 0xB8C9199C   ; s_getreg_b32 s73, hwreg(HW_REG_IB_STS2, 6, 4)
    dd 0xBF068049   ; s_cmp_eq_u32 s73, 0
    dd 0x98484875   ; s_cselect_b32 s72, ttmp9, s72
    dd 0xBEB4002C   ; s_mov_b32 s52, s44
    dd 0xBEB5002D   ; s_mov_b32 s53, s45
    dd 0x8B21FF21, 0x01FFFFFF   ; s_and_b32 s33, s33, 0x1ffffff
    dd 0x8B23FF23, 0x01FFFFFF   ; s_and_b32 s35, s35, 0x1ffffff
    dd 0x8B25FF25, 0x01FFFFFF   ; s_and_b32 s37, s37, 0x1ffffff
    dd 0x8B27FF27, 0x01FFFFFF   ; s_and_b32 s39, s39, 0x1ffffff
    dd 0x8B29FF29, 0x01FFFFFF   ; s_and_b32 s41, s41, 0x1ffffff
    dd 0x8B2BFF2B, 0x01FFFFFF   ; s_and_b32 s43, s43, 0x1ffffff
    dd 0xBF068435   ; s_cmp_eq_u32 s53, 4
    dd 0x98498182   ; s_cselect_b32 s73, 2, 1
    dd 0xBF068835   ; s_cmp_eq_u32 s53, 8
    dd 0x98494983   ; s_cselect_b32 s73, 3, s73
    dd 0x85424948   ; s_lshr_b32 s66, s72, s73
    dd 0x80C68135   ; s_sub_co_u32 s70, s53, 1
    dd 0x8B684648   ; s_and_b32 s104, s72, s70
    dd 0x84468242   ; s_lshl_b32 s70, s66, 2
    dd 0xF4000193, 0x8C000000   ; s_load_b32 s6, s[38:39], s70 offset:0x0
    dd 0xF4001A54, 0x8C000000   ; s_load_b32 s105, s[40:41], s70 offset:0x0
    dd 0xBEB7003D   ; s_mov_b32 s55, s61
    dd 0xBEB8003E   ; s_mov_b32 s56, s62
    dd 0x96332E42   ; s_mul_i32 s51, s66, s46
    dd 0xBE840068   ; s_mov_b32 s4, s104
    dd 0xBED20033   ; s_mov_b32 s82, s51
    dd 0x964C3752   ; s_mul_i32 s76, s82, s55
    dd 0x96CD3752   ; s_mul_hi_u32 s77, s82, s55
    dd 0x80564C22   ; s_add_co_u32 s86, s34, s76
    dd 0x82574D23   ; s_add_co_ci_u32 s87, s35, s77
    dd 0x7E0003FF   ; v_mov_b32_e32 v0, v255
    dd 0x3620008F   ; v_and_b32_e32 v16, 15, v0
    dd 0x32220084   ; v_lshrrev_b32_e32 v17, 4, v0
    dd 0x30062283   ; v_lshlrev_b32_e32 v3, 3, v17
    dd 0x30242284   ; v_lshlrev_b32_e32 v18, 4, v17
    dd 0x30020084   ; v_lshlrev_b32_e32 v1, 4, v0
    dd 0x7E040301   ; v_mov_b32_e32 v2, v1
    dd 0x322A2083   ; v_lshrrev_b32_e32 v21, 3, v16
    dd 0x362C2087   ; v_and_b32_e32 v22, 7, v16
    dd 0x84478304   ; s_lshl_b32 s71, s4, 3
    dd 0x4A2C2C47   ; v_add_nc_u32_e32 v22, s71, v22
    dd 0xD64600FD, 0x04490D16   ; v_lshl_add_u32 v253, v22, 6, v18
    dd 0xD60B00FD, 0x07F46F15   ; v_mad_u32_u24 v253, v21, s55, v253
    dd 0xEE05C056, 0x00000018, 0x000000FD   ; global_load_b128 v[24:27], v253, s[86:87]
    dd 0xEE05C056, 0x0000001C, 0x000020FD   ; global_load_b128 v[28:31], v253, s[86:87] offset:32
    dd 0x84478137   ; s_lshl_b32 s71, s55, 1
    dd 0x4BFBFA47   ; v_add_nc_u32_e32 v253, s71, v253
    dd 0xEE05C056, 0x00000020, 0x000000FD   ; global_load_b128 v[32:35], v253, s[86:87]
    dd 0xEE05C056, 0x00000024, 0x000020FD   ; global_load_b128 v[36:39], v253, s[86:87] offset:32
    dd 0x4BFBFA47   ; v_add_nc_u32_e32 v253, s71, v253
    dd 0xEE05C056, 0x00000048, 0x000000FD   ; global_load_b128 v[72:75], v253, s[86:87]
    dd 0xEE05C056, 0x0000004C, 0x000020FD   ; global_load_b128 v[76:79], v253, s[86:87] offset:32
    dd 0x4BFBFA47   ; v_add_nc_u32_e32 v253, s71, v253
    dd 0xEE05C056, 0x00000050, 0x000000FD   ; global_load_b128 v[80:83], v253, s[86:87]
    dd 0xEE05C056, 0x00000054, 0x000020FD   ; global_load_b128 v[84:87], v253, s[86:87] offset:32
    dd 0x84488E68   ; s_lshl_b32 s72, s104, 14
    dd 0x80404824   ; s_add_co_u32 s64, s36, s72
    dd 0x82418025   ; s_add_co_ci_u32 s65, s37, 0
    dd 0xBF068010   ; s_cmp_eq_u32 s16, 0
    dd 0x981010FF, 0x3E000000   ; s_cselect_b32 s16, 0x3e000000, s16
    dd 0xBF068011   ; s_cmp_eq_u32 s17, 0
    dd 0x981111F2   ; s_cselect_b32 s17, 1.0, s17
    dd 0xBF068012   ; s_cmp_eq_u32 s18, 0
    dd 0x981212F2   ; s_cselect_b32 s18, 1.0, s18
    dd 0xBF068013   ; s_cmp_eq_u32 s19, 0
    dd 0x981313F2   ; s_cselect_b32 s19, 1.0, s19
    dd 0xA2101110   ; s_mul_f32 s16, s16, s17
    dd 0xA2101210   ; s_mul_f32 s16, s16, s18
    dd 0xA210FF10, 0x3FB8AA3B   ; s_mul_f32 s16, s16, 0x3fb8aa3b
    dd 0x7E205410   ; v_rcp_f32_e32 v16, s16
    dd 0x102020FF, 0x40B8AA3B   ; v_mul_f32_e32 v16, 0x40b8aa3b, v16
    dd 0xBF06FF10, 0x3E38AA3B   ; s_cmp_eq_u32 s16, 0x3e38aa3b
    dd 0x986A80C1   ; s_cselect_b32 vcc_lo, -1, 0
    dd 0xD5010010, 0x01A9FF10, 0x42000000   ; v_cndmask_b32_e64 v16, v16, 0x42000000, vcc_lo
    dd 0x7ED60510   ; v_readfirstlane_b32 vcc_hi, v16
    dd 0xD76100FE, 0x00010410   ; v_writelane_b32 v254, s16, 2
    dd 0xD76100FE, 0x00010613   ; v_writelane_b32 v254, s19, 3
    dd 0xBF800000   ; s_nop 0
    dd 0xBF800000   ; s_nop 0
    dd 0xBF800000   ; s_nop 0
    dd 0xBF04802F   ; s_cmp_lt_i32 s47, 0
    dd 0x98442FFF, 0x7FFFFFFF   ; s_cselect_b32 s68, 0x7fffffff, s47
    dd 0x9632FF02, 0x00006000   ; s_mul_i32 s50, s2, 0x6000
    dd 0x803BFF32, 0x00006000   ; s_add_co_u32 s59, s50, 0x6000
    dd 0xBE8E0032   ; s_mov_b32 s14, s50
    dd 0xBE8C0080   ; s_mov_b32 s12, 0
    dd 0xBFC70000   ; s_wait_kmcnt 0x0
    dd 0x80C82E06   ; s_sub_co_u32 s72, s6, s46
    dd 0x81C84448   ; s_sub_co_i32 s72, s72, s68
    dd 0x8A488048   ; s_max_i32 s72, s72, 0
    dd 0x85488648   ; s_lshr_b32 s72, s72, 6
    dd 0x8049BF06   ; s_add_co_u32 s73, s6, 63
    dd 0x85498649   ; s_lshr_b32 s73, s73, 6
    dd 0x80C94849   ; s_sub_co_u32 s73, s73, s72
    dd 0x8B628302   ; s_and_b32 s98, s2, 3
    dd 0x84628162   ; s_lshl_b32 s98, s98, 1
    dd 0x85468202   ; s_lshr_b32 s70, s2, 2
    dd 0x8C624662   ; s_or_b32 s98, s98, s70
    dd 0x96464962   ; s_mul_i32 s70, s98, s73
    dd 0x85468346   ; s_lshr_b32 s70, s70, 3
    dd 0x80094648   ; s_add_co_u32 s9, s72, s70
    dd 0x80468162   ; s_add_co_u32 s70, s98, 1
    dd 0x96464946   ; s_mul_i32 s70, s70, s73
    dd 0x85468346   ; s_lshr_b32 s70, s70, 3
    dd 0x80464648   ; s_add_co_u32 s70, s72, s70
    dd 0x808A0946   ; s_sub_co_u32 s10, s70, s9
    dd 0xBEBA0009   ; s_mov_b32 s58, s9
    dd 0xBEBD0046   ; s_mov_b32 s61, s70
    dd 0x84478269   ; s_lshl_b32 s71, s105, 2
    dd 0x804A472A   ; s_add_co_u32 s74, s42, s71
    dd 0x824B802B   ; s_add_co_ci_u32 s75, s43, 0
    dd 0xBF06800A   ; s_cmp_eq_u32 s10, 0
    dd 0xBFA20000 | ((((L_1b80 - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc1 L_1b80
    dd 0x85368209   ; s_lshr_b32 s54, s9, 2
    dd 0x80C6813D   ; s_sub_co_u32 s70, s61, 1
    dd 0x85468246   ; s_lshr_b32 s70, s70, 2
    dd 0x84468246   ; s_lshl_b32 s70, s70, 2
    dd 0x84478236   ; s_lshl_b32 s71, s54, 2
    dd 0xF4000B25, 0x8E000000   ; s_load_b32 s44, s[74:75], s71 offset:0x0
    dd 0x80478447   ; s_add_co_u32 s71, s71, 4
    dd 0x89C74647   ; s_min_u32 s71, s71, s70
    dd 0xF4000B65, 0x8E000000   ; s_load_b32 s45, s[74:75], s71 offset:0x0
    dd 0x80478447   ; s_add_co_u32 s71, s71, 4
    dd 0x89C74647   ; s_min_u32 s71, s71, s70
    dd 0xF4000C25, 0x8E000000   ; s_load_b32 s48, s[74:75], s71 offset:0x0
    dd 0x80478447   ; s_add_co_u32 s71, s71, 4
    dd 0x89C74647   ; s_min_u32 s71, s71, s70
    dd 0xF4000C65, 0x8E000000   ; s_load_b32 s49, s[74:75], s71 offset:0x0
    dd 0xBE900080   ; s_mov_b32 s16, 0
    dd 0xBE9100FF, 0x10000000   ; s_mov_b32 s17, 0x10000000
    dd 0xBE9200FF, 0x00010000   ; s_mov_b32 s18, 0x10000
    dd 0xBE9300FF, 0x10000000   ; s_mov_b32 s19, 0x10000000
    dd 0xBE940081   ; s_mov_b32 s20, 1
    dd 0xBE9500FF, 0x00004000   ; s_mov_b32 s21, 0x4000
    dd 0xBE9600FF, 0x10000000   ; s_mov_b32 s22, 0x10000000
    dd 0xBE970080   ; s_mov_b32 s23, 0
    dd 0xBE980081   ; s_mov_b32 s24, 1
    dd 0xBE9C0081   ; s_mov_b32 s28, 1
    dd 0xBFC70000   ; s_wait_kmcnt 0x0
    dd 0xBF090A0C   ; s_cmp_ge_u32 s12, s10
    dd 0xBFA20000 | ((((L_1b80 - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc1 L_1b80
    dd 0x80460C09   ; s_add_co_u32 s70, s9, s12
    dd 0x85478246   ; s_lshr_b32 s71, s70, 2
    dd 0x80C73647   ; s_sub_co_u32 s71, s71, s54
    dd 0xBF0A8447   ; s_cmp_lt_u32 s71, 4
    dd 0xBFA20000 | ((((L_1980 - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc1 L_1980
    dd 0x80473647   ; s_add_co_u32 s71, s71, s54
    dd 0x84478247   ; s_lshl_b32 s71, s71, 2
    dd 0xF4001225, 0x8E000000   ; s_load_b32 s72, s[74:75], s71 offset:0x0
    dd 0xBFC70000   ; s_wait_kmcnt 0x0
    dd 0xBFA00000 | ((((L_1998 - $) - 4) >> 2) & 0xFFFF)   ; s_branch L_1998
L_1980:
    dd 0xBF068047   ; s_cmp_eq_u32 s71, 0
    dd 0x98482D2C   ; s_cselect_b32 s72, s44, s45
    dd 0xBF068247   ; s_cmp_eq_u32 s71, 2
    dd 0x98484830   ; s_cselect_b32 s72, s48, s72
    dd 0xBF068347   ; s_cmp_eq_u32 s71, 3
    dd 0x98484831   ; s_cselect_b32 s72, s49, s72
L_1998:
    dd 0x96493448   ; s_mul_i32 s73, s72, s52
    dd 0x96C83448   ; s_mul_hi_u32 s72, s72, s52
    dd 0x8B468346   ; s_and_b32 s70, s70, 3
    dd 0x84468C46   ; s_lshl_b32 s70, s70, 12
    dd 0x80494649   ; s_add_co_u32 s73, s73, s70
    dd 0x82488048   ; s_add_co_ci_u32 s72, s72, 0
    dd 0x801A4940   ; s_add_co_u32 s26, s64, s73
    dd 0x821B4841   ; s_add_co_ci_u32 s27, s65, s72
    dd 0x801E3C1A   ; s_add_co_u32 s30, s26, s60
    dd 0x821F801B   ; s_add_co_ci_u32 s31, s27, 0
    dd 0x8C1FFF1F, 0x80000000   ; s_or_b32 s31, s31, 0x80000000
    dd 0x8C1BFF1B, 0x80000000   ; s_or_b32 s27, s27, 0x80000000
    dd 0xBE99000E   ; s_mov_b32 s25, s14
    dd 0x801DFF0E, 0x00001000   ; s_add_co_u32 s29, s14, 0x1000
    dd 0xD0310000   ; .long 0xd0310000
    dd 0x00100000   ; .long 0x00100000
    dd 0x7C7C1018   ; v_cmp_ge_u16_e32 vcc_lo, s24, v8.l
    dd 0xD0310000   ; .long 0xd0310000
    dd 0x00100000   ; .long 0x00100000
    dd 0x7C7C101C   ; v_cmp_ge_u16_e32 vcc_lo, s28, v8.l
    dd 0x800C810C   ; s_add_co_u32 s12, s12, 1
    dd 0x800EFF0E, 0x00002000   ; s_add_co_u32 s14, s14, 0x2000
    dd 0xBF093B0E   ; s_cmp_ge_u32 s14, s59
    dd 0x980E0E32   ; s_cselect_b32 s14, s50, s14
    dd 0xBF090A0C   ; s_cmp_ge_u32 s12, s10
    dd 0xBFA20000 | ((((L_1b80 - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc1 L_1b80
    dd 0x80460C09   ; s_add_co_u32 s70, s9, s12
    dd 0x85478246   ; s_lshr_b32 s71, s70, 2
    dd 0x80C73647   ; s_sub_co_u32 s71, s71, s54
    dd 0xBF0A8447   ; s_cmp_lt_u32 s71, 4
    dd 0xBFA20000 | ((((L_1a3c - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc1 L_1a3c
    dd 0x80473647   ; s_add_co_u32 s71, s71, s54
    dd 0x84478247   ; s_lshl_b32 s71, s71, 2
    dd 0xF4001225, 0x8E000000   ; s_load_b32 s72, s[74:75], s71 offset:0x0
    dd 0xBFC70000   ; s_wait_kmcnt 0x0
    dd 0xBFA00000 | ((((L_1a54 - $) - 4) >> 2) & 0xFFFF)   ; s_branch L_1a54
L_1a3c:
    dd 0xBF068047   ; s_cmp_eq_u32 s71, 0
    dd 0x98482D2C   ; s_cselect_b32 s72, s44, s45
    dd 0xBF068247   ; s_cmp_eq_u32 s71, 2
    dd 0x98484830   ; s_cselect_b32 s72, s48, s72
    dd 0xBF068347   ; s_cmp_eq_u32 s71, 3
    dd 0x98484831   ; s_cselect_b32 s72, s49, s72
L_1a54:
    dd 0x96493448   ; s_mul_i32 s73, s72, s52
    dd 0x96C83448   ; s_mul_hi_u32 s72, s72, s52
    dd 0x8B468346   ; s_and_b32 s70, s70, 3
    dd 0x84468C46   ; s_lshl_b32 s70, s70, 12
    dd 0x80494649   ; s_add_co_u32 s73, s73, s70
    dd 0x82488048   ; s_add_co_ci_u32 s72, s72, 0
    dd 0x801A4940   ; s_add_co_u32 s26, s64, s73
    dd 0x821B4841   ; s_add_co_ci_u32 s27, s65, s72
    dd 0x801E3C1A   ; s_add_co_u32 s30, s26, s60
    dd 0x821F801B   ; s_add_co_ci_u32 s31, s27, 0
    dd 0x8C1FFF1F, 0x80000000   ; s_or_b32 s31, s31, 0x80000000
    dd 0x8C1BFF1B, 0x80000000   ; s_or_b32 s27, s27, 0x80000000
    dd 0xBE99000E   ; s_mov_b32 s25, s14
    dd 0x801DFF0E, 0x00001000   ; s_add_co_u32 s29, s14, 0x1000
    dd 0xD0310000   ; .long 0xd0310000
    dd 0x00100000   ; .long 0x00100000
    dd 0x7C7C1018   ; v_cmp_ge_u16_e32 vcc_lo, s24, v8.l
    dd 0xD0310000   ; .long 0xd0310000
    dd 0x00100000   ; .long 0x00100000
    dd 0x7C7C101C   ; v_cmp_ge_u16_e32 vcc_lo, s28, v8.l
    dd 0x800C810C   ; s_add_co_u32 s12, s12, 1
    dd 0x800EFF0E, 0x00002000   ; s_add_co_u32 s14, s14, 0x2000
    dd 0xBF093B0E   ; s_cmp_ge_u32 s14, s59
    dd 0x980E0E32   ; s_cselect_b32 s14, s50, s14
    dd 0xBF090A0C   ; s_cmp_ge_u32 s12, s10
    dd 0xBFA20000 | ((((L_1b80 - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc1 L_1b80
    dd 0x80460C09   ; s_add_co_u32 s70, s9, s12
    dd 0x85478246   ; s_lshr_b32 s71, s70, 2
    dd 0x80C73647   ; s_sub_co_u32 s71, s71, s54
    dd 0xBF0A8447   ; s_cmp_lt_u32 s71, 4
    dd 0xBFA20000 | ((((L_1af8 - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc1 L_1af8
    dd 0x80473647   ; s_add_co_u32 s71, s71, s54
    dd 0x84478247   ; s_lshl_b32 s71, s71, 2
    dd 0xF4001225, 0x8E000000   ; s_load_b32 s72, s[74:75], s71 offset:0x0
    dd 0xBFC70000   ; s_wait_kmcnt 0x0
    dd 0xBFA00000 | ((((L_1b10 - $) - 4) >> 2) & 0xFFFF)   ; s_branch L_1b10
L_1af8:
    dd 0xBF068047   ; s_cmp_eq_u32 s71, 0
    dd 0x98482D2C   ; s_cselect_b32 s72, s44, s45
    dd 0xBF068247   ; s_cmp_eq_u32 s71, 2
    dd 0x98484830   ; s_cselect_b32 s72, s48, s72
    dd 0xBF068347   ; s_cmp_eq_u32 s71, 3
    dd 0x98484831   ; s_cselect_b32 s72, s49, s72
L_1b10:
    dd 0x96493448   ; s_mul_i32 s73, s72, s52
    dd 0x96C83448   ; s_mul_hi_u32 s72, s72, s52
    dd 0x8B468346   ; s_and_b32 s70, s70, 3
    dd 0x84468C46   ; s_lshl_b32 s70, s70, 12
    dd 0x80494649   ; s_add_co_u32 s73, s73, s70
    dd 0x82488048   ; s_add_co_ci_u32 s72, s72, 0
    dd 0x801A4940   ; s_add_co_u32 s26, s64, s73
    dd 0x821B4841   ; s_add_co_ci_u32 s27, s65, s72
    dd 0x801E3C1A   ; s_add_co_u32 s30, s26, s60
    dd 0x821F801B   ; s_add_co_ci_u32 s31, s27, 0
    dd 0x8C1FFF1F, 0x80000000   ; s_or_b32 s31, s31, 0x80000000
    dd 0x8C1BFF1B, 0x80000000   ; s_or_b32 s27, s27, 0x80000000
    dd 0xBE99000E   ; s_mov_b32 s25, s14
    dd 0x801DFF0E, 0x00001000   ; s_add_co_u32 s29, s14, 0x1000
    dd 0xD0310000   ; .long 0xd0310000
    dd 0x00100000   ; .long 0x00100000
    dd 0x7C7C1018   ; v_cmp_ge_u16_e32 vcc_lo, s24, v8.l
    dd 0xD0310000   ; .long 0xd0310000
    dd 0x00100000   ; .long 0x00100000
    dd 0x7C7C101C   ; v_cmp_ge_u16_e32 vcc_lo, s28, v8.l
    dd 0x800C810C   ; s_add_co_u32 s12, s12, 1
    dd 0x800EFF0E, 0x00002000   ; s_add_co_u32 s14, s14, 0x2000
    dd 0xBF093B0E   ; s_cmp_ge_u32 s14, s59
    dd 0x980E0E32   ; s_cselect_b32 s14, s50, s14
L_1b80:
    dd 0xBE830080   ; s_mov_b32 s3, 0
    dd 0x964C3852   ; s_mul_i32 s76, s82, s56
    dd 0x96CD3852   ; s_mul_hi_u32 s77, s82, s56
    dd 0x80584C20   ; s_add_co_u32 s88, s32, s76
    dd 0x82594D21   ; s_add_co_ci_u32 s89, s33, s77
    dd 0xBEE400FF, 0x7FFFFFFF   ; s_mov_b32 s100, 0x7fffffff
    dd 0xBEE500FF, 0x80000000   ; s_mov_b32 s101, 0x80000000
    dd 0xBEE600FF, 0x80000000   ; s_mov_b32 s102, 0x80000000
    dd 0xBEE700FF, 0x7FFFFFFF   ; s_mov_b32 s103, 0x7fffffff
    dd 0x805F8003   ; s_add_co_u32 s95, s3, 0
    dd 0x80DA2E06   ; s_sub_co_u32 s90, s6, s46
    dd 0x805A5F5A   ; s_add_co_u32 s90, s90, s95
    dd 0x81DB445A   ; s_sub_co_i32 s91, s90, s68
    dd 0x8A5B805B   ; s_max_i32 s91, s91, 0
    dd 0x855B865B   ; s_lshr_b32 s91, s91, 6
    dd 0xBF06812E   ; s_cmp_eq_u32 s46, 1
    dd 0x98468180   ; s_cselect_b32 s70, 0, 1
    dd 0x805C465A   ; s_add_co_u32 s92, s90, s70
    dd 0x855C865C   ; s_lshr_b32 s92, s92, 6
    dd 0x805C815C   ; s_add_co_u32 s92, s92, 1
    dd 0x8ADD3A5B   ; s_max_u32 s93, s91, s58
    dd 0x89DE3D5C   ; s_min_u32 s94, s92, s61
    dd 0x8ADE5D5E   ; s_max_u32 s94, s94, s93
    dd 0x80D02E06   ; s_sub_co_u32 s80, s6, s46
    dd 0x80500350   ; s_add_co_u32 s80, s80, s3
    dd 0x80508050   ; s_add_co_u32 s80, s80, 0
    dd 0x81CF4450   ; s_sub_co_i32 s79, s80, s68
    dd 0x8A4F804F   ; s_max_i32 s79, s79, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A4F474F   ; s_max_i32 s79, s79, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89504750   ; s_min_i32 s80, s80, s71
    dd 0xBF05504F   ; s_cmp_le_i32 s79, s80
    dd 0x9847644F   ; s_cselect_b32 s71, s79, s100
    dd 0x98486550   ; s_cselect_b32 s72, s80, s101
    dd 0x89644764   ; s_min_i32 s100, s100, s71
    dd 0x8A654865   ; s_max_i32 s101, s101, s72
    dd 0x8A664F66   ; s_max_i32 s102, s102, s79
    dd 0x89675067   ; s_min_i32 s103, s103, s80
    dd 0x80D02E06   ; s_sub_co_u32 s80, s6, s46
    dd 0x80500350   ; s_add_co_u32 s80, s80, s3
    dd 0x80508150   ; s_add_co_u32 s80, s80, 1
    dd 0x81CF4450   ; s_sub_co_i32 s79, s80, s68
    dd 0x8A4F804F   ; s_max_i32 s79, s79, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A4F474F   ; s_max_i32 s79, s79, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89504750   ; s_min_i32 s80, s80, s71
    dd 0xBF05504F   ; s_cmp_le_i32 s79, s80
    dd 0x9847644F   ; s_cselect_b32 s71, s79, s100
    dd 0x98486550   ; s_cselect_b32 s72, s80, s101
    dd 0x89644764   ; s_min_i32 s100, s100, s71
    dd 0x8A654865   ; s_max_i32 s101, s101, s72
    dd 0x8A664F66   ; s_max_i32 s102, s102, s79
    dd 0x89675067   ; s_min_i32 s103, s103, s80
    dd 0x805F8203   ; s_add_co_u32 s95, s3, 2
    dd 0x80DA2E06   ; s_sub_co_u32 s90, s6, s46
    dd 0x805A5F5A   ; s_add_co_u32 s90, s90, s95
    dd 0x81DB445A   ; s_sub_co_i32 s91, s90, s68
    dd 0x8A5B805B   ; s_max_i32 s91, s91, 0
    dd 0x855B865B   ; s_lshr_b32 s91, s91, 6
    dd 0xBF06812E   ; s_cmp_eq_u32 s46, 1
    dd 0x98468180   ; s_cselect_b32 s70, 0, 1
    dd 0x805C465A   ; s_add_co_u32 s92, s90, s70
    dd 0x855C865C   ; s_lshr_b32 s92, s92, 6
    dd 0x805C815C   ; s_add_co_u32 s92, s92, 1
    dd 0x8ADD3A5B   ; s_max_u32 s93, s91, s58
    dd 0x89DE3D5C   ; s_min_u32 s94, s92, s61
    dd 0x8ADE5D5E   ; s_max_u32 s94, s94, s93
    dd 0x80D02E06   ; s_sub_co_u32 s80, s6, s46
    dd 0x80500350   ; s_add_co_u32 s80, s80, s3
    dd 0x80508250   ; s_add_co_u32 s80, s80, 2
    dd 0x81CF4450   ; s_sub_co_i32 s79, s80, s68
    dd 0x8A4F804F   ; s_max_i32 s79, s79, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A4F474F   ; s_max_i32 s79, s79, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89504750   ; s_min_i32 s80, s80, s71
    dd 0xBF05504F   ; s_cmp_le_i32 s79, s80
    dd 0x9847644F   ; s_cselect_b32 s71, s79, s100
    dd 0x98486550   ; s_cselect_b32 s72, s80, s101
    dd 0x89644764   ; s_min_i32 s100, s100, s71
    dd 0x8A654865   ; s_max_i32 s101, s101, s72
    dd 0x8A664F66   ; s_max_i32 s102, s102, s79
    dd 0x89675067   ; s_min_i32 s103, s103, s80
    dd 0x80D02E06   ; s_sub_co_u32 s80, s6, s46
    dd 0x80500350   ; s_add_co_u32 s80, s80, s3
    dd 0x80508350   ; s_add_co_u32 s80, s80, 3
    dd 0x81CF4450   ; s_sub_co_i32 s79, s80, s68
    dd 0x8A4F804F   ; s_max_i32 s79, s79, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A4F474F   ; s_max_i32 s79, s79, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89504750   ; s_min_i32 s80, s80, s71
    dd 0xBF05504F   ; s_cmp_le_i32 s79, s80
    dd 0x9847644F   ; s_cselect_b32 s71, s79, s100
    dd 0x98486550   ; s_cselect_b32 s72, s80, s101
    dd 0x89644764   ; s_min_i32 s100, s100, s71
    dd 0x8A654865   ; s_max_i32 s101, s101, s72
    dd 0x8A664F66   ; s_max_i32 s102, s102, s79
    dd 0x89675067   ; s_min_i32 s103, s103, s80
    dd 0x805F8403   ; s_add_co_u32 s95, s3, 4
    dd 0x80DA2E06   ; s_sub_co_u32 s90, s6, s46
    dd 0x805A5F5A   ; s_add_co_u32 s90, s90, s95
    dd 0x81DB445A   ; s_sub_co_i32 s91, s90, s68
    dd 0x8A5B805B   ; s_max_i32 s91, s91, 0
    dd 0x855B865B   ; s_lshr_b32 s91, s91, 6
    dd 0xBF06812E   ; s_cmp_eq_u32 s46, 1
    dd 0x98468180   ; s_cselect_b32 s70, 0, 1
    dd 0x805C465A   ; s_add_co_u32 s92, s90, s70
    dd 0x855C865C   ; s_lshr_b32 s92, s92, 6
    dd 0x805C815C   ; s_add_co_u32 s92, s92, 1
    dd 0x8ADD3A5B   ; s_max_u32 s93, s91, s58
    dd 0x89DE3D5C   ; s_min_u32 s94, s92, s61
    dd 0x8ADE5D5E   ; s_max_u32 s94, s94, s93
    dd 0x80D02E06   ; s_sub_co_u32 s80, s6, s46
    dd 0x80500350   ; s_add_co_u32 s80, s80, s3
    dd 0x80508450   ; s_add_co_u32 s80, s80, 4
    dd 0x81CF4450   ; s_sub_co_i32 s79, s80, s68
    dd 0x8A4F804F   ; s_max_i32 s79, s79, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A4F474F   ; s_max_i32 s79, s79, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89504750   ; s_min_i32 s80, s80, s71
    dd 0xBF05504F   ; s_cmp_le_i32 s79, s80
    dd 0x9847644F   ; s_cselect_b32 s71, s79, s100
    dd 0x98486550   ; s_cselect_b32 s72, s80, s101
    dd 0x89644764   ; s_min_i32 s100, s100, s71
    dd 0x8A654865   ; s_max_i32 s101, s101, s72
    dd 0x8A664F66   ; s_max_i32 s102, s102, s79
    dd 0x89675067   ; s_min_i32 s103, s103, s80
    dd 0x80D02E06   ; s_sub_co_u32 s80, s6, s46
    dd 0x80500350   ; s_add_co_u32 s80, s80, s3
    dd 0x80508550   ; s_add_co_u32 s80, s80, 5
    dd 0x81CF4450   ; s_sub_co_i32 s79, s80, s68
    dd 0x8A4F804F   ; s_max_i32 s79, s79, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A4F474F   ; s_max_i32 s79, s79, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89504750   ; s_min_i32 s80, s80, s71
    dd 0xBF05504F   ; s_cmp_le_i32 s79, s80
    dd 0x9847644F   ; s_cselect_b32 s71, s79, s100
    dd 0x98486550   ; s_cselect_b32 s72, s80, s101
    dd 0x89644764   ; s_min_i32 s100, s100, s71
    dd 0x8A654865   ; s_max_i32 s101, s101, s72
    dd 0x8A664F66   ; s_max_i32 s102, s102, s79
    dd 0x89675067   ; s_min_i32 s103, s103, s80
    dd 0x805F8603   ; s_add_co_u32 s95, s3, 6
    dd 0x80DA2E06   ; s_sub_co_u32 s90, s6, s46
    dd 0x805A5F5A   ; s_add_co_u32 s90, s90, s95
    dd 0x81DB445A   ; s_sub_co_i32 s91, s90, s68
    dd 0x8A5B805B   ; s_max_i32 s91, s91, 0
    dd 0x855B865B   ; s_lshr_b32 s91, s91, 6
    dd 0xBF06812E   ; s_cmp_eq_u32 s46, 1
    dd 0x98468180   ; s_cselect_b32 s70, 0, 1
    dd 0x805C465A   ; s_add_co_u32 s92, s90, s70
    dd 0x855C865C   ; s_lshr_b32 s92, s92, 6
    dd 0x805C815C   ; s_add_co_u32 s92, s92, 1
    dd 0x8ADD3A5B   ; s_max_u32 s93, s91, s58
    dd 0x89DE3D5C   ; s_min_u32 s94, s92, s61
    dd 0x8ADE5D5E   ; s_max_u32 s94, s94, s93
    dd 0x80D02E06   ; s_sub_co_u32 s80, s6, s46
    dd 0x80500350   ; s_add_co_u32 s80, s80, s3
    dd 0x80508650   ; s_add_co_u32 s80, s80, 6
    dd 0x81CF4450   ; s_sub_co_i32 s79, s80, s68
    dd 0x8A4F804F   ; s_max_i32 s79, s79, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A4F474F   ; s_max_i32 s79, s79, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89504750   ; s_min_i32 s80, s80, s71
    dd 0xBF05504F   ; s_cmp_le_i32 s79, s80
    dd 0x9847644F   ; s_cselect_b32 s71, s79, s100
    dd 0x98486550   ; s_cselect_b32 s72, s80, s101
    dd 0x89644764   ; s_min_i32 s100, s100, s71
    dd 0x8A654865   ; s_max_i32 s101, s101, s72
    dd 0x8A664F66   ; s_max_i32 s102, s102, s79
    dd 0x89675067   ; s_min_i32 s103, s103, s80
    dd 0x80D02E06   ; s_sub_co_u32 s80, s6, s46
    dd 0x80500350   ; s_add_co_u32 s80, s80, s3
    dd 0x80508750   ; s_add_co_u32 s80, s80, 7
    dd 0x81CF4450   ; s_sub_co_i32 s79, s80, s68
    dd 0x8A4F804F   ; s_max_i32 s79, s79, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A4F474F   ; s_max_i32 s79, s79, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89504750   ; s_min_i32 s80, s80, s71
    dd 0xBF05504F   ; s_cmp_le_i32 s79, s80
    dd 0x9847644F   ; s_cselect_b32 s71, s79, s100
    dd 0x98486550   ; s_cselect_b32 s72, s80, s101
    dd 0x89644764   ; s_min_i32 s100, s100, s71
    dd 0x8A654865   ; s_max_i32 s101, s101, s72
    dd 0x8A664F66   ; s_max_i32 s102, s102, s79
    dd 0x89675067   ; s_min_i32 s103, s103, s80
    dd 0x8048BF66   ; s_add_co_u32 s72, s102, 63
    dd 0x86488648   ; s_ashr_i32 s72, s72, 6
    dd 0x80468167   ; s_add_co_u32 s70, s103, 1
    dd 0x86468646   ; s_ashr_i32 s70, s70, 6
    dd 0x80C68146   ; s_sub_co_u32 s70, s70, 1
    dd 0x80E74846   ; s_sub_co_u32 s103, s70, s72
    dd 0xBEE60048   ; s_mov_b32 s102, s72
    dd 0xBF044846   ; s_cmp_lt_i32 s70, s72
    dd 0x986666FF, 0x80000000   ; s_cselect_b32 s102, 0x80000000, s102
    dd 0x98676780   ; s_cselect_b32 s103, 0, s103
    dd 0xBEE300FF, 0x3B800000   ; s_mov_b32 s99, 0x3b800000
    dd 0xBED400FF, 0x76543210   ; s_mov_b32 s84, 0x76543210
    dd 0xBED500FF, 0xFEDCBA98   ; s_mov_b32 s85, 0xfedcba98
    dd 0xBFC00000   ; s_wait_loadcnt 0x0
    dd 0x7E1002FF, 0xFF7FFFFF   ; v_mov_b32_e32 v8, 0xff7fffff
    dd 0x7FD002FF, 0xFF7FFFFF   ; v_mov_b32_e32 v232, 0xff7fffff
    dd 0x7E1802FF, 0xFF7FFFFF   ; v_mov_b32_e32 v12, 0xff7fffff
    dd 0x101818FF, 0xBE38AA3B   ; v_mul_f32_e32 v12, 0xbe38aa3b, v12
    dd 0x7E1A030C   ; v_mov_b32_e32 v13, v12
    dd 0x7FD4030C   ; v_mov_b32_e32 v234, v12
    dd 0x7FD6030C   ; v_mov_b32_e32 v235, v12
    dd 0x7E2E0280   ; v_mov_b32_e32 v23, 0
    dd 0x7FEA0280   ; v_mov_b32_e32 v245, 0
    dd 0x7FEC02FF, 0x38383838   ; v_mov_b32_e32 v246, 0x38383838
    dd 0x7FEE02FF, 0x38383838   ; v_mov_b32_e32 v247, 0x38383838
    dd 0x7FF002FF, 0x38383838   ; v_mov_b32_e32 v248, 0x38383838
    dd 0x7FF202FF, 0x38383838   ; v_mov_b32_e32 v249, 0x38383838
    dd 0x7FF402FF, 0x38383838   ; v_mov_b32_e32 v250, 0x38383838
    dd 0x7FF602FF, 0x38383838   ; v_mov_b32_e32 v251, 0x38383838
    dd 0x7FF802FF, 0x38383838   ; v_mov_b32_e32 v252, 0x38383838
    dd 0x7FFA02FF, 0x38383838   ; v_mov_b32_e32 v253, 0x38383838
    dd 0x7E500280   ; v_mov_b32_e32 v40, 0
    dd 0x7F500280   ; v_mov_b32_e32 v168, 0
    dd 0x7E520280   ; v_mov_b32_e32 v41, 0
    dd 0x7F520280   ; v_mov_b32_e32 v169, 0
    dd 0x7E540280   ; v_mov_b32_e32 v42, 0
    dd 0x7F540280   ; v_mov_b32_e32 v170, 0
    dd 0x7E560280   ; v_mov_b32_e32 v43, 0
    dd 0x7F560280   ; v_mov_b32_e32 v171, 0
    dd 0x7E580280   ; v_mov_b32_e32 v44, 0
    dd 0x7F580280   ; v_mov_b32_e32 v172, 0
    dd 0x7E5A0280   ; v_mov_b32_e32 v45, 0
    dd 0x7F5A0280   ; v_mov_b32_e32 v173, 0
    dd 0x7E5C0280   ; v_mov_b32_e32 v46, 0
    dd 0x7F5C0280   ; v_mov_b32_e32 v174, 0
    dd 0x7E5E0280   ; v_mov_b32_e32 v47, 0
    dd 0x7F5E0280   ; v_mov_b32_e32 v175, 0
    dd 0x7E600280   ; v_mov_b32_e32 v48, 0
    dd 0x7F600280   ; v_mov_b32_e32 v176, 0
    dd 0x7E620280   ; v_mov_b32_e32 v49, 0
    dd 0x7F620280   ; v_mov_b32_e32 v177, 0
    dd 0x7E640280   ; v_mov_b32_e32 v50, 0
    dd 0x7F640280   ; v_mov_b32_e32 v178, 0
    dd 0x7E660280   ; v_mov_b32_e32 v51, 0
    dd 0x7F660280   ; v_mov_b32_e32 v179, 0
    dd 0x7E680280   ; v_mov_b32_e32 v52, 0
    dd 0x7F680280   ; v_mov_b32_e32 v180, 0
    dd 0x7E6A0280   ; v_mov_b32_e32 v53, 0
    dd 0x7F6A0280   ; v_mov_b32_e32 v181, 0
    dd 0x7E6C0280   ; v_mov_b32_e32 v54, 0
    dd 0x7F6C0280   ; v_mov_b32_e32 v182, 0
    dd 0x7E6E0280   ; v_mov_b32_e32 v55, 0
    dd 0x7F6E0280   ; v_mov_b32_e32 v183, 0
    dd 0x7E700280   ; v_mov_b32_e32 v56, 0
    dd 0x7F700280   ; v_mov_b32_e32 v184, 0
    dd 0x7E720280   ; v_mov_b32_e32 v57, 0
    dd 0x7F720280   ; v_mov_b32_e32 v185, 0
    dd 0x7E740280   ; v_mov_b32_e32 v58, 0
    dd 0x7F740280   ; v_mov_b32_e32 v186, 0
    dd 0x7E760280   ; v_mov_b32_e32 v59, 0
    dd 0x7F760280   ; v_mov_b32_e32 v187, 0
    dd 0x7E780280   ; v_mov_b32_e32 v60, 0
    dd 0x7F780280   ; v_mov_b32_e32 v188, 0
    dd 0x7E7A0280   ; v_mov_b32_e32 v61, 0
    dd 0x7F7A0280   ; v_mov_b32_e32 v189, 0
    dd 0x7E7C0280   ; v_mov_b32_e32 v62, 0
    dd 0x7F7C0280   ; v_mov_b32_e32 v190, 0
    dd 0x7E7E0280   ; v_mov_b32_e32 v63, 0
    dd 0x7F7E0280   ; v_mov_b32_e32 v191, 0
    dd 0x7E800280   ; v_mov_b32_e32 v64, 0
    dd 0x7F800280   ; v_mov_b32_e32 v192, 0
    dd 0x7E820280   ; v_mov_b32_e32 v65, 0
    dd 0x7F820280   ; v_mov_b32_e32 v193, 0
    dd 0x7E840280   ; v_mov_b32_e32 v66, 0
    dd 0x7F840280   ; v_mov_b32_e32 v194, 0
    dd 0x7E860280   ; v_mov_b32_e32 v67, 0
    dd 0x7F860280   ; v_mov_b32_e32 v195, 0
    dd 0x7E880280   ; v_mov_b32_e32 v68, 0
    dd 0x7F880280   ; v_mov_b32_e32 v196, 0
    dd 0x7E8A0280   ; v_mov_b32_e32 v69, 0
    dd 0x7F8A0280   ; v_mov_b32_e32 v197, 0
    dd 0x7E8C0280   ; v_mov_b32_e32 v70, 0
    dd 0x7F8C0280   ; v_mov_b32_e32 v198, 0
    dd 0x7E8E0280   ; v_mov_b32_e32 v71, 0
    dd 0x7F8E0280   ; v_mov_b32_e32 v199, 0
    dd 0xD760006A, 0x000105FE   ; v_readlane_b32 vcc_lo, v254, 2
    dd 0x7E14026A   ; v_mov_b32_e32 v10, vcc_lo
    dd 0x7E16026A   ; v_mov_b32_e32 v11, vcc_lo
    dd 0xBF860055   ; s_set_vgpr_msb 0x55
    dd 0x7E1002FF, 0xFF7FFFFF   ; v_mov_b32_e32 v8 /*v264*/, 0xff7fffff
    dd 0x7FD002FF, 0xFF7FFFFF   ; v_mov_b32_e32 v232 /*v488*/, 0xff7fffff
    dd 0x7E1802FF, 0xFF7FFFFF   ; v_mov_b32_e32 v12 /*v268*/, 0xff7fffff
    dd 0x101818FF, 0xBE38AA3B   ; v_mul_f32_e32 v12 /*v268*/, 0xbe38aa3b, v12 /*v268*/
    dd 0x7E1A030C   ; v_mov_b32_e32 v13 /*v269*/, v12 /*v268*/
    dd 0x7FD4030C   ; v_mov_b32_e32 v234 /*v490*/, v12 /*v268*/
    dd 0x7FD6030C   ; v_mov_b32_e32 v235 /*v491*/, v12 /*v268*/
    dd 0x7E2E0280   ; v_mov_b32_e32 v23 /*v279*/, 0
    dd 0x7FEA0280   ; v_mov_b32_e32 v245 /*v501*/, 0
    dd 0x7FEC02FF, 0x38383838   ; v_mov_b32_e32 v246 /*v502*/, 0x38383838
    dd 0x7FEE02FF, 0x38383838   ; v_mov_b32_e32 v247 /*v503*/, 0x38383838
    dd 0x7FF002FF, 0x38383838   ; v_mov_b32_e32 v248 /*v504*/, 0x38383838
    dd 0x7FF202FF, 0x38383838   ; v_mov_b32_e32 v249 /*v505*/, 0x38383838
    dd 0x7FF402FF, 0x38383838   ; v_mov_b32_e32 v250 /*v506*/, 0x38383838
    dd 0x7FF602FF, 0x38383838   ; v_mov_b32_e32 v251 /*v507*/, 0x38383838
    dd 0x7FF802FF, 0x38383838   ; v_mov_b32_e32 v252 /*v508*/, 0x38383838
    dd 0x7FFA02FF, 0x38383838   ; v_mov_b32_e32 v253 /*v509*/, 0x38383838
    dd 0x7E500280   ; v_mov_b32_e32 v40 /*v296*/, 0
    dd 0x7F500280   ; v_mov_b32_e32 v168 /*v424*/, 0
    dd 0x7E520280   ; v_mov_b32_e32 v41 /*v297*/, 0
    dd 0x7F520280   ; v_mov_b32_e32 v169 /*v425*/, 0
    dd 0x7E540280   ; v_mov_b32_e32 v42 /*v298*/, 0
    dd 0x7F540280   ; v_mov_b32_e32 v170 /*v426*/, 0
    dd 0x7E560280   ; v_mov_b32_e32 v43 /*v299*/, 0
    dd 0x7F560280   ; v_mov_b32_e32 v171 /*v427*/, 0
    dd 0x7E580280   ; v_mov_b32_e32 v44 /*v300*/, 0
    dd 0x7F580280   ; v_mov_b32_e32 v172 /*v428*/, 0
    dd 0x7E5A0280   ; v_mov_b32_e32 v45 /*v301*/, 0
    dd 0x7F5A0280   ; v_mov_b32_e32 v173 /*v429*/, 0
    dd 0x7E5C0280   ; v_mov_b32_e32 v46 /*v302*/, 0
    dd 0x7F5C0280   ; v_mov_b32_e32 v174 /*v430*/, 0
    dd 0x7E5E0280   ; v_mov_b32_e32 v47 /*v303*/, 0
    dd 0x7F5E0280   ; v_mov_b32_e32 v175 /*v431*/, 0
    dd 0x7E600280   ; v_mov_b32_e32 v48 /*v304*/, 0
    dd 0x7F600280   ; v_mov_b32_e32 v176 /*v432*/, 0
    dd 0x7E620280   ; v_mov_b32_e32 v49 /*v305*/, 0
    dd 0x7F620280   ; v_mov_b32_e32 v177 /*v433*/, 0
    dd 0x7E640280   ; v_mov_b32_e32 v50 /*v306*/, 0
    dd 0x7F640280   ; v_mov_b32_e32 v178 /*v434*/, 0
    dd 0x7E660280   ; v_mov_b32_e32 v51 /*v307*/, 0
    dd 0x7F660280   ; v_mov_b32_e32 v179 /*v435*/, 0
    dd 0x7E680280   ; v_mov_b32_e32 v52 /*v308*/, 0
    dd 0x7F680280   ; v_mov_b32_e32 v180 /*v436*/, 0
    dd 0x7E6A0280   ; v_mov_b32_e32 v53 /*v309*/, 0
    dd 0x7F6A0280   ; v_mov_b32_e32 v181 /*v437*/, 0
    dd 0x7E6C0280   ; v_mov_b32_e32 v54 /*v310*/, 0
    dd 0x7F6C0280   ; v_mov_b32_e32 v182 /*v438*/, 0
    dd 0x7E6E0280   ; v_mov_b32_e32 v55 /*v311*/, 0
    dd 0x7F6E0280   ; v_mov_b32_e32 v183 /*v439*/, 0
    dd 0x7E700280   ; v_mov_b32_e32 v56 /*v312*/, 0
    dd 0x7F700280   ; v_mov_b32_e32 v184 /*v440*/, 0
    dd 0x7E720280   ; v_mov_b32_e32 v57 /*v313*/, 0
    dd 0x7F720280   ; v_mov_b32_e32 v185 /*v441*/, 0
    dd 0x7E740280   ; v_mov_b32_e32 v58 /*v314*/, 0
    dd 0x7F740280   ; v_mov_b32_e32 v186 /*v442*/, 0
    dd 0x7E760280   ; v_mov_b32_e32 v59 /*v315*/, 0
    dd 0x7F760280   ; v_mov_b32_e32 v187 /*v443*/, 0
    dd 0x7E780280   ; v_mov_b32_e32 v60 /*v316*/, 0
    dd 0x7F780280   ; v_mov_b32_e32 v188 /*v444*/, 0
    dd 0x7E7A0280   ; v_mov_b32_e32 v61 /*v317*/, 0
    dd 0x7F7A0280   ; v_mov_b32_e32 v189 /*v445*/, 0
    dd 0x7E7C0280   ; v_mov_b32_e32 v62 /*v318*/, 0
    dd 0x7F7C0280   ; v_mov_b32_e32 v190 /*v446*/, 0
    dd 0x7E7E0280   ; v_mov_b32_e32 v63 /*v319*/, 0
    dd 0x7F7E0280   ; v_mov_b32_e32 v191 /*v447*/, 0
    dd 0x7E800280   ; v_mov_b32_e32 v64 /*v320*/, 0
    dd 0x7F800280   ; v_mov_b32_e32 v192 /*v448*/, 0
    dd 0x7E820280   ; v_mov_b32_e32 v65 /*v321*/, 0
    dd 0x7F820280   ; v_mov_b32_e32 v193 /*v449*/, 0
    dd 0x7E840280   ; v_mov_b32_e32 v66 /*v322*/, 0
    dd 0x7F840280   ; v_mov_b32_e32 v194 /*v450*/, 0
    dd 0x7E860280   ; v_mov_b32_e32 v67 /*v323*/, 0
    dd 0x7F860280   ; v_mov_b32_e32 v195 /*v451*/, 0
    dd 0x7E880280   ; v_mov_b32_e32 v68 /*v324*/, 0
    dd 0x7F880280   ; v_mov_b32_e32 v196 /*v452*/, 0
    dd 0x7E8A0280   ; v_mov_b32_e32 v69 /*v325*/, 0
    dd 0x7F8A0280   ; v_mov_b32_e32 v197 /*v453*/, 0
    dd 0x7E8C0280   ; v_mov_b32_e32 v70 /*v326*/, 0
    dd 0x7F8C0280   ; v_mov_b32_e32 v198 /*v454*/, 0
    dd 0x7E8E0280   ; v_mov_b32_e32 v71 /*v327*/, 0
    dd 0x7F8E0280   ; v_mov_b32_e32 v199 /*v455*/, 0
    dd 0xD581000A, 0x0000006A   ; v_mov_b32_e64 v10 /*v266*/, vcc_lo
    dd 0xD581000B, 0x0000006A   ; v_mov_b32_e64 v11 /*v267*/, vcc_lo
    dd 0xBF860040   ; s_set_vgpr_msb 64
    dd 0x7E060303   ; v_mov_b32_e32 v3 /*v259*/, v3
    dd 0xBF860000   ; s_set_vgpr_msb 0
    dd 0xBF860040   ; s_set_vgpr_msb 64
    dd 0x7E300348   ; v_mov_b32_e32 v24 /*v280*/, v72
    dd 0x7E400350   ; v_mov_b32_e32 v32 /*v288*/, v80
    dd 0x7E320349   ; v_mov_b32_e32 v25 /*v281*/, v73
    dd 0x7E420351   ; v_mov_b32_e32 v33 /*v289*/, v81
    dd 0x7E34034A   ; v_mov_b32_e32 v26 /*v282*/, v74
    dd 0x7E440352   ; v_mov_b32_e32 v34 /*v290*/, v82
    dd 0x7E36034B   ; v_mov_b32_e32 v27 /*v283*/, v75
    dd 0x7E460353   ; v_mov_b32_e32 v35 /*v291*/, v83
    dd 0x7E38034C   ; v_mov_b32_e32 v28 /*v284*/, v76
    dd 0x7E480354   ; v_mov_b32_e32 v36 /*v292*/, v84
    dd 0x7E3A034D   ; v_mov_b32_e32 v29 /*v285*/, v77
    dd 0x7E4A0355   ; v_mov_b32_e32 v37 /*v293*/, v85
    dd 0x7E3C034E   ; v_mov_b32_e32 v30 /*v286*/, v78
    dd 0x7E4C0356   ; v_mov_b32_e32 v38 /*v294*/, v86
    dd 0x7E3E034F   ; v_mov_b32_e32 v31 /*v287*/, v79
    dd 0x7E4E0357   ; v_mov_b32_e32 v39 /*v295*/, v87
    dd 0xBF860000   ; s_set_vgpr_msb 0
    dd 0x102014FF, 0x3D000100   ; v_mul_f32_e32 v16, 0x3d000100, v10
    dd 0x7EC40510   ; v_readfirstlane_b32 s98, v16
    dd 0x7EC60510   ; v_readfirstlane_b32 s99, v16
    dd 0x101C18FF, 0x3D000100   ; v_mul_f32_e32 v14, 0x3d000100, v12
    dd 0x061C1CFF, 0x3F378B6F   ; v_add_f32_e32 v14, 0x3f378b6f, v14
    dd 0x7E1E030E   ; v_mov_b32_e32 v15, v14
    dd 0x11D9D4FF, 0x3D000100   ; v_mul_f32_e32 v236, 0x3d000100, v234
    dd 0x07D9D8FF, 0x3F378B6F   ; v_add_f32_e32 v236, 0x3f378b6f, v236
    dd 0x7FDA03EC   ; v_mov_b32_e32 v237, v236
    dd 0xBF860055   ; s_set_vgpr_msb 0x55
    dd 0x101C18FF, 0x3D000100   ; v_mul_f32_e32 v14 /*v270*/, 0x3d000100, v12 /*v268*/
    dd 0x061C1CFF, 0x3F378B6F   ; v_add_f32_e32 v14 /*v270*/, 0x3f378b6f, v14 /*v270*/
    dd 0x7E1E030E   ; v_mov_b32_e32 v15 /*v271*/, v14 /*v270*/
    dd 0x11D9D4FF, 0x3D000100   ; v_mul_f32_e32 v236 /*v492*/, 0x3d000100, v234 /*v490*/
    dd 0x07D9D8FF, 0x3F378B6F   ; v_add_f32_e32 v236 /*v492*/, 0x3f378b6f, v236 /*v492*/
    dd 0x7FDA03EC   ; v_mov_b32_e32 v237 /*v493*/, v236 /*v492*/
    dd 0xBF860000   ; s_set_vgpr_msb 0
    dd 0xBE8B0080   ; s_mov_b32 s11, 0
    dd 0xBE8D0032   ; s_mov_b32 s13, s50
    dd 0xBEE10081   ; s_mov_b32 s97, 1
    dd 0xBF06800A   ; s_cmp_eq_u32 s10, 0
    dd 0xBFA20000 | ((((L_7740 - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc1 L_7740
L_22d8:
    dd 0x80D30B0C   ; s_sub_co_u32 s83, s12, s11
    dd 0x80D38153   ; s_sub_co_u32 s83, s83, 1
    dd 0x84538153   ; s_lshl_b32 s83, s83, 1
    dd 0xBF068053   ; s_cmp_eq_u32 s83, 0
    dd 0xBFA10000 | ((((L_22f4 - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc0 L_22f4
    dd 0xBFCB0000   ; s_wait_tensorcnt 0x0
    dd 0xBFA00000 | ((((L_2318 - $) - 4) >> 2) & 0xFFFF)   ; s_branch L_2318
L_22f4:
    dd 0xBF068253   ; s_cmp_eq_u32 s83, 2
    dd 0xBFA10000 | ((((L_2304 - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc0 L_2304
    dd 0xBFCB0002   ; s_wait_tensorcnt 0x2
    dd 0xBFA00000 | ((((L_2318 - $) - 4) >> 2) & 0xFFFF)   ; s_branch L_2318
L_2304:
    dd 0xBF068453   ; s_cmp_eq_u32 s83, 4
    dd 0xBFA10000 | ((((L_2314 - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc0 L_2314
    dd 0xBFCB0004   ; s_wait_tensorcnt 0x4
    dd 0xBFA00000 | ((((L_2318 - $) - 4) >> 2) & 0xFFFF)   ; s_branch L_2318
L_2314:
    dd 0xBFCB0000   ; s_wait_tensorcnt 0x0
L_2318:
    dd 0x4A08020D   ; v_add_nc_u32_e32 v4, s13, v1
    dd 0x4A0A040D   ; v_add_nc_u32_e32 v5, s13, v2
    dd 0xDBFC0000, 0x68000004   ; ds_load_b128 v[104:107], v4
    dd 0xDBFC0200, 0x6C000004   ; ds_load_b128 v[108:111], v4 offset:512
    dd 0xDBFC0400, 0x70000004   ; ds_load_b128 v[112:115], v4 offset:1024
    dd 0xDBFC0600, 0x74000004   ; ds_load_b128 v[116:119], v4 offset:1536
    dd 0xDBFC0800, 0x78000004   ; ds_load_b128 v[120:123], v4 offset:2048
    dd 0xDBFC0A00, 0x7C000004   ; ds_load_b128 v[124:127], v4 offset:2560
    dd 0xDBFC0C00, 0x80000004   ; ds_load_b128 v[128:131], v4 offset:3072
    dd 0xDBFC0E00, 0x84000004   ; ds_load_b128 v[132:135], v4 offset:3584
    dd 0xDBFC1000, 0x88000005   ; ds_load_b128 v[136:139], v5 offset:4096
    dd 0xDBFC1200, 0x8C000005   ; ds_load_b128 v[140:143], v5 offset:4608
    dd 0xDBFC1400, 0x90000005   ; ds_load_b128 v[144:147], v5 offset:5120
    dd 0xDBFC1600, 0x94000005   ; ds_load_b128 v[148:151], v5 offset:5632
    dd 0xDBFC1800, 0x98000005   ; ds_load_b128 v[152:155], v5 offset:6144
    dd 0xDBFC1A00, 0x9C000005   ; ds_load_b128 v[156:159], v5 offset:6656
    dd 0xDBFC1C00, 0xA0000005   ; ds_load_b128 v[160:163], v5 offset:7168
    dd 0xDBFC1E00, 0xA4000005   ; ds_load_b128 v[164:167], v5 offset:7680
    dd 0x804E0B09   ; s_add_co_u32 s78, s9, s11
    dd 0xBFC60008   ; s_wait_dscnt 0x8
    dd 0xCC6A2048, 0x1A023168   ; v_wmma_f32_16x16x64_fp8_fp8 v[72:79], v[104:111], v[24:31], 0 matrix_a_reuse
    dd 0xCC6A40C8, 0x1A024168   ; v_wmma_f32_16x16x64_fp8_fp8 v[200:207], v[104:111], v[32:39], 0 matrix_b_reuse
    dd 0xCC6A20D0, 0x1A024170   ; v_wmma_f32_16x16x64_fp8_fp8 v[208:215], v[112:119], v[32:39], 0 matrix_a_reuse
    dd 0xCC6A4050, 0x1A023170   ; v_wmma_f32_16x16x64_fp8_fp8 v[80:87], v[112:119], v[24:31], 0 matrix_b_reuse
    dd 0xCC6A2058, 0x1A023178   ; v_wmma_f32_16x16x64_fp8_fp8 v[88:95], v[120:127], v[24:31], 0 matrix_a_reuse
    dd 0xCC6A40D8, 0x1A024178   ; v_wmma_f32_16x16x64_fp8_fp8 v[216:223], v[120:127], v[32:39], 0 matrix_b_reuse
    dd 0xCC6A20E0, 0x1A024180   ; v_wmma_f32_16x16x64_fp8_fp8 v[224:231], v[128:135], v[32:39], 0 matrix_a_reuse
    dd 0xCC6A0060, 0x1A023180   ; v_wmma_f32_16x16x64_fp8_fp8 v[96:103], v[128:135], v[24:31], 0
    dd 0xBF860044   ; s_set_vgpr_msb 0x44
    dd 0xCC6A2048, 0x1A023168   ; v_wmma_f32_16x16x64_fp8_fp8 v[72:79] /*v[328:335]*/, v[104:111], v[24:31] /*v[280:287]*/, 0 matrix_a_reuse
    dd 0xCC6A40C8, 0x1A024168   ; v_wmma_f32_16x16x64_fp8_fp8 v[200:207] /*v[456:463]*/, v[104:111], v[32:39] /*v[288:295]*/, 0 matrix_b_reuse
    dd 0xCC6A20D0, 0x1A024170   ; v_wmma_f32_16x16x64_fp8_fp8 v[208:215] /*v[464:471]*/, v[112:119], v[32:39] /*v[288:295]*/, 0 matrix_a_reuse
    dd 0xCC6A4050, 0x1A023170   ; v_wmma_f32_16x16x64_fp8_fp8 v[80:87] /*v[336:343]*/, v[112:119], v[24:31] /*v[280:287]*/, 0 matrix_b_reuse
    dd 0xCC6A2058, 0x1A023178   ; v_wmma_f32_16x16x64_fp8_fp8 v[88:95] /*v[344:351]*/, v[120:127], v[24:31] /*v[280:287]*/, 0 matrix_a_reuse
    dd 0xCC6A40D8, 0x1A024178   ; v_wmma_f32_16x16x64_fp8_fp8 v[216:223] /*v[472:479]*/, v[120:127], v[32:39] /*v[288:295]*/, 0 matrix_b_reuse
    dd 0xCC6A20E0, 0x1A024180   ; v_wmma_f32_16x16x64_fp8_fp8 v[224:231] /*v[480:487]*/, v[128:135], v[32:39] /*v[288:295]*/, 0 matrix_a_reuse
    dd 0xCC6A0060, 0x1A023180   ; v_wmma_f32_16x16x64_fp8_fp8 v[96:103] /*v[352:359]*/, v[128:135], v[24:31] /*v[280:287]*/, 0
    dd 0xBF860000   ; s_set_vgpr_msb 0
    dd 0x7E000000   ; v_nop
    dd 0x7E000000   ; v_nop
    dd 0x7E000000   ; v_nop
    dd 0x7E000000   ; v_nop
    dd 0x80C6664E   ; s_sub_co_u32 s70, s78, s102
    dd 0xBF086746   ; s_cmp_gt_u32 s70, s103
    dd 0xBFA20000 | ((((L_2ac8 - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc1 L_2ac8
L_244c:
    dd 0xBF06800B   ; s_cmp_eq_u32 s11, 0
    dd 0xBFA20000 | ((((L_4f1c - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc1 L_4f1c
    dd 0xBF078061   ; s_cmp_lg_u32 s97, 0
    dd 0xBFA20000 | ((((L_3fc0 - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc1 L_3fc0
    dd 0xCC1FC048, 0x1C38C548   ; v_pk_fma_f32 v[72:73], v[72:73], s[98:99], v[14:15] clamp
    dd 0xCC1FC0C8, 0x1FB0C5C8   ; v_pk_fma_f32 v[200:201], v[200:201], s[98:99], v[236:237] clamp
    dd 0xCC1FC04A, 0x1C38C54A   ; v_pk_fma_f32 v[74:75], v[74:75], s[98:99], v[14:15] clamp
    dd 0xCC1FC0CA, 0x1FB0C5CA   ; v_pk_fma_f32 v[202:203], v[202:203], s[98:99], v[236:237] clamp
    dd 0xCC1FC04C, 0x1C38C54C   ; v_pk_fma_f32 v[76:77], v[76:77], s[98:99], v[14:15] clamp
    dd 0xCC1FC0CC, 0x1FB0C5CC   ; v_pk_fma_f32 v[204:205], v[204:205], s[98:99], v[236:237] clamp
    dd 0xCC1FC04E, 0x1C38C54E   ; v_pk_fma_f32 v[78:79], v[78:79], s[98:99], v[14:15] clamp
    dd 0xCC1FC0CE, 0x1FB0C5CE   ; v_pk_fma_f32 v[206:207], v[206:207], s[98:99], v[236:237] clamp
    dd 0xD7210048, 0x00029348   ; v_cvt_pk_norm_i16_f32 v72, v72, v73
    dd 0xD72100C8, 0x000393C8   ; v_cvt_pk_norm_i16_f32 v200, v200, v201
    dd 0xD7210049, 0x0002974A   ; v_cvt_pk_norm_i16_f32 v73, v74, v75
    dd 0xD72100C9, 0x000397CA   ; v_cvt_pk_norm_i16_f32 v201, v202, v203
    dd 0xCC1FC050, 0x1C38C550   ; v_pk_fma_f32 v[80:81], v[80:81], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D0, 0x1FB0C5D0   ; v_pk_fma_f32 v[208:209], v[208:209], s[98:99], v[236:237] clamp
    dd 0xCC1FC052, 0x1C38C552   ; v_pk_fma_f32 v[82:83], v[82:83], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D2, 0x1FB0C5D2   ; v_pk_fma_f32 v[210:211], v[210:211], s[98:99], v[236:237] clamp
    dd 0xD721004A, 0x00029B4C   ; v_cvt_pk_norm_i16_f32 v74, v76, v77
    dd 0xD72100CA, 0x00039BCC   ; v_cvt_pk_norm_i16_f32 v202, v204, v205
    dd 0xD721004B, 0x00029F4E   ; v_cvt_pk_norm_i16_f32 v75, v78, v79
    dd 0xD72100CB, 0x00039FCE   ; v_cvt_pk_norm_i16_f32 v203, v206, v207
    dd 0xCC1FC054, 0x1C38C554   ; v_pk_fma_f32 v[84:85], v[84:85], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D4, 0x1FB0C5D4   ; v_pk_fma_f32 v[212:213], v[212:213], s[98:99], v[236:237] clamp
    dd 0xCC1FC056, 0x1C38C556   ; v_pk_fma_f32 v[86:87], v[86:87], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D6, 0x1FB0C5D6   ; v_pk_fma_f32 v[214:215], v[214:215], s[98:99], v[236:237] clamp
    dd 0xD7210050, 0x0002A350   ; v_cvt_pk_norm_i16_f32 v80, v80, v81
    dd 0xD72100D0, 0x0003A3D0   ; v_cvt_pk_norm_i16_f32 v208, v208, v209
    dd 0xD7210051, 0x0002A752   ; v_cvt_pk_norm_i16_f32 v81, v82, v83
    dd 0xD72100D1, 0x0003A7D2   ; v_cvt_pk_norm_i16_f32 v209, v210, v211
    dd 0xCC1FC058, 0x1C38C558   ; v_pk_fma_f32 v[88:89], v[88:89], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D8, 0x1FB0C5D8   ; v_pk_fma_f32 v[216:217], v[216:217], s[98:99], v[236:237] clamp
    dd 0xCC1FC05A, 0x1C38C55A   ; v_pk_fma_f32 v[90:91], v[90:91], s[98:99], v[14:15] clamp
    dd 0xCC1FC0DA, 0x1FB0C5DA   ; v_pk_fma_f32 v[218:219], v[218:219], s[98:99], v[236:237] clamp
    dd 0xD7210052, 0x0002AB54   ; v_cvt_pk_norm_i16_f32 v82, v84, v85
    dd 0xD72100D2, 0x0003ABD4   ; v_cvt_pk_norm_i16_f32 v210, v212, v213
    dd 0xD7210053, 0x0002AF56   ; v_cvt_pk_norm_i16_f32 v83, v86, v87
    dd 0xD72100D3, 0x0003AFD6   ; v_cvt_pk_norm_i16_f32 v211, v214, v215
    dd 0xCC1FC05C, 0x1C38C55C   ; v_pk_fma_f32 v[92:93], v[92:93], s[98:99], v[14:15] clamp
    dd 0xCC1FC0DC, 0x1FB0C5DC   ; v_pk_fma_f32 v[220:221], v[220:221], s[98:99], v[236:237] clamp
    dd 0xCC1FC05E, 0x1C38C55E   ; v_pk_fma_f32 v[94:95], v[94:95], s[98:99], v[14:15] clamp
    dd 0xCC1FC0DE, 0x1FB0C5DE   ; v_pk_fma_f32 v[222:223], v[222:223], s[98:99], v[236:237] clamp
    dd 0xD7210058, 0x0002B358   ; v_cvt_pk_norm_i16_f32 v88, v88, v89
    dd 0xD72100D8, 0x0003B3D8   ; v_cvt_pk_norm_i16_f32 v216, v216, v217
    dd 0xD7210059, 0x0002B75A   ; v_cvt_pk_norm_i16_f32 v89, v90, v91
    dd 0xD72100D9, 0x0003B7DA   ; v_cvt_pk_norm_i16_f32 v217, v218, v219
    dd 0xCC1FC060, 0x1C38C560   ; v_pk_fma_f32 v[96:97], v[96:97], s[98:99], v[14:15] clamp
    dd 0xCC1FC0E0, 0x1FB0C5E0   ; v_pk_fma_f32 v[224:225], v[224:225], s[98:99], v[236:237] clamp
    dd 0xCC1FC062, 0x1C38C562   ; v_pk_fma_f32 v[98:99], v[98:99], s[98:99], v[14:15] clamp
    dd 0xCC1FC0E2, 0x1FB0C5E2   ; v_pk_fma_f32 v[226:227], v[226:227], s[98:99], v[236:237] clamp
    dd 0xD721005A, 0x0002BB5C   ; v_cvt_pk_norm_i16_f32 v90, v92, v93
    dd 0xD72100DA, 0x0003BBDC   ; v_cvt_pk_norm_i16_f32 v218, v220, v221
    dd 0xD721005B, 0x0002BF5E   ; v_cvt_pk_norm_i16_f32 v91, v94, v95
    dd 0xD72100DB, 0x0003BFDE   ; v_cvt_pk_norm_i16_f32 v219, v222, v223
    dd 0xCC1FC064, 0x1C38C564   ; v_pk_fma_f32 v[100:101], v[100:101], s[98:99], v[14:15] clamp
    dd 0xCC1FC0E4, 0x1FB0C5E4   ; v_pk_fma_f32 v[228:229], v[228:229], s[98:99], v[236:237] clamp
    dd 0xCC1FC066, 0x1C38C566   ; v_pk_fma_f32 v[102:103], v[102:103], s[98:99], v[14:15] clamp
    dd 0xCC1FC0E6, 0x1FB0C5E6   ; v_pk_fma_f32 v[230:231], v[230:231], s[98:99], v[236:237] clamp
    dd 0xD7210060, 0x0002C360   ; v_cvt_pk_norm_i16_f32 v96, v96, v97
    dd 0xD72100E0, 0x0003C3E0   ; v_cvt_pk_norm_i16_f32 v224, v224, v225
    dd 0xD7210061, 0x0002C762   ; v_cvt_pk_norm_i16_f32 v97, v98, v99
    dd 0xD72100E1, 0x0003C7E2   ; v_cvt_pk_norm_i16_f32 v225, v226, v227
    dd 0xD7210062, 0x0002CB64   ; v_cvt_pk_norm_i16_f32 v98, v100, v101
    dd 0xD72100E2, 0x0003CBE4   ; v_cvt_pk_norm_i16_f32 v226, v228, v229
    dd 0xD7210063, 0x0002CF66   ; v_cvt_pk_norm_i16_f32 v99, v102, v103
    dd 0xD72100E3, 0x0003CFE6   ; v_cvt_pk_norm_i16_f32 v227, v230, v231
    dd 0xD6C40048, 0x0001E548   ; v_cvt_scalef32_pk8_fp8_f16 v[72:73], v[72:75], 1.0
    dd 0xD6C400C8, 0x0001E5C8   ; v_cvt_scalef32_pk8_fp8_f16 v[200:201], v[200:203], 1.0
    dd 0xD6C4004A, 0x0001E550   ; v_cvt_scalef32_pk8_fp8_f16 v[74:75], v[80:83], 1.0
    dd 0xD6C400CA, 0x0001E5D0   ; v_cvt_scalef32_pk8_fp8_f16 v[202:203], v[208:211], 1.0
    dd 0xD6C4004C, 0x0001E558   ; v_cvt_scalef32_pk8_fp8_f16 v[76:77], v[88:91], 1.0
    dd 0xD6C400CC, 0x0001E5D8   ; v_cvt_scalef32_pk8_fp8_f16 v[204:205], v[216:219], 1.0
    dd 0xD6C4004E, 0x0001E560   ; v_cvt_scalef32_pk8_fp8_f16 v[78:79], v[96:99], 1.0
    dd 0xD6C400CE, 0x0001E5E0   ; v_cvt_scalef32_pk8_fp8_f16 v[206:207], v[224:227], 1.0
    dd 0xCC6A2050, 0x1A0291F6   ; v_wmma_f32_16x16x64_fp8_fp8 v[80:87], v[246:253], v[72:79], 0 matrix_a_reuse
    dd 0xCC6A00D0, 0x1A0391F6   ; v_wmma_f32_16x16x64_fp8_fp8 v[208:215], v[246:253], v[200:207], 0
    dd 0xBF860055   ; s_set_vgpr_msb 0x55
    dd 0xCC1FC048, 0x1C38C548   ; v_pk_fma_f32 v[72:73] /*v[328:329]*/, v[72:73] /*v[328:329]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0C8, 0x1FB0C5C8   ; v_pk_fma_f32 v[200:201] /*v[456:457]*/, v[200:201] /*v[456:457]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC04A, 0x1C38C54A   ; v_pk_fma_f32 v[74:75] /*v[330:331]*/, v[74:75] /*v[330:331]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0CA, 0x1FB0C5CA   ; v_pk_fma_f32 v[202:203] /*v[458:459]*/, v[202:203] /*v[458:459]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC04C, 0x1C38C54C   ; v_pk_fma_f32 v[76:77] /*v[332:333]*/, v[76:77] /*v[332:333]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0CC, 0x1FB0C5CC   ; v_pk_fma_f32 v[204:205] /*v[460:461]*/, v[204:205] /*v[460:461]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC04E, 0x1C38C54E   ; v_pk_fma_f32 v[78:79] /*v[334:335]*/, v[78:79] /*v[334:335]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0CE, 0x1FB0C5CE   ; v_pk_fma_f32 v[206:207] /*v[462:463]*/, v[206:207] /*v[462:463]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210048, 0x00029348   ; v_cvt_pk_norm_i16_f32 v72 /*v328*/, v72 /*v328*/, v73 /*v329*/
    dd 0xD72100C8, 0x000393C8   ; v_cvt_pk_norm_i16_f32 v200 /*v456*/, v200 /*v456*/, v201 /*v457*/
    dd 0xD7210049, 0x0002974A   ; v_cvt_pk_norm_i16_f32 v73 /*v329*/, v74 /*v330*/, v75 /*v331*/
    dd 0xD72100C9, 0x000397CA   ; v_cvt_pk_norm_i16_f32 v201 /*v457*/, v202 /*v458*/, v203 /*v459*/
    dd 0xCC1FC050, 0x1C38C550   ; v_pk_fma_f32 v[80:81] /*v[336:337]*/, v[80:81] /*v[336:337]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D0, 0x1FB0C5D0   ; v_pk_fma_f32 v[208:209] /*v[464:465]*/, v[208:209] /*v[464:465]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC052, 0x1C38C552   ; v_pk_fma_f32 v[82:83] /*v[338:339]*/, v[82:83] /*v[338:339]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D2, 0x1FB0C5D2   ; v_pk_fma_f32 v[210:211] /*v[466:467]*/, v[210:211] /*v[466:467]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD721004A, 0x00029B4C   ; v_cvt_pk_norm_i16_f32 v74 /*v330*/, v76 /*v332*/, v77 /*v333*/
    dd 0xD72100CA, 0x00039BCC   ; v_cvt_pk_norm_i16_f32 v202 /*v458*/, v204 /*v460*/, v205 /*v461*/
    dd 0xD721004B, 0x00029F4E   ; v_cvt_pk_norm_i16_f32 v75 /*v331*/, v78 /*v334*/, v79 /*v335*/
    dd 0xD72100CB, 0x00039FCE   ; v_cvt_pk_norm_i16_f32 v203 /*v459*/, v206 /*v462*/, v207 /*v463*/
    dd 0xCC1FC054, 0x1C38C554   ; v_pk_fma_f32 v[84:85] /*v[340:341]*/, v[84:85] /*v[340:341]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D4, 0x1FB0C5D4   ; v_pk_fma_f32 v[212:213] /*v[468:469]*/, v[212:213] /*v[468:469]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC056, 0x1C38C556   ; v_pk_fma_f32 v[86:87] /*v[342:343]*/, v[86:87] /*v[342:343]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D6, 0x1FB0C5D6   ; v_pk_fma_f32 v[214:215] /*v[470:471]*/, v[214:215] /*v[470:471]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210050, 0x0002A350   ; v_cvt_pk_norm_i16_f32 v80 /*v336*/, v80 /*v336*/, v81 /*v337*/
    dd 0xD72100D0, 0x0003A3D0   ; v_cvt_pk_norm_i16_f32 v208 /*v464*/, v208 /*v464*/, v209 /*v465*/
    dd 0xD7210051, 0x0002A752   ; v_cvt_pk_norm_i16_f32 v81 /*v337*/, v82 /*v338*/, v83 /*v339*/
    dd 0xD72100D1, 0x0003A7D2   ; v_cvt_pk_norm_i16_f32 v209 /*v465*/, v210 /*v466*/, v211 /*v467*/
    dd 0xCC1FC058, 0x1C38C558   ; v_pk_fma_f32 v[88:89] /*v[344:345]*/, v[88:89] /*v[344:345]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D8, 0x1FB0C5D8   ; v_pk_fma_f32 v[216:217] /*v[472:473]*/, v[216:217] /*v[472:473]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC05A, 0x1C38C55A   ; v_pk_fma_f32 v[90:91] /*v[346:347]*/, v[90:91] /*v[346:347]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0DA, 0x1FB0C5DA   ; v_pk_fma_f32 v[218:219] /*v[474:475]*/, v[218:219] /*v[474:475]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210052, 0x0002AB54   ; v_cvt_pk_norm_i16_f32 v82 /*v338*/, v84 /*v340*/, v85 /*v341*/
    dd 0xD72100D2, 0x0003ABD4   ; v_cvt_pk_norm_i16_f32 v210 /*v466*/, v212 /*v468*/, v213 /*v469*/
    dd 0xD7210053, 0x0002AF56   ; v_cvt_pk_norm_i16_f32 v83 /*v339*/, v86 /*v342*/, v87 /*v343*/
    dd 0xD72100D3, 0x0003AFD6   ; v_cvt_pk_norm_i16_f32 v211 /*v467*/, v214 /*v470*/, v215 /*v471*/
    dd 0xCC1FC05C, 0x1C38C55C   ; v_pk_fma_f32 v[92:93] /*v[348:349]*/, v[92:93] /*v[348:349]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0DC, 0x1FB0C5DC   ; v_pk_fma_f32 v[220:221] /*v[476:477]*/, v[220:221] /*v[476:477]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC05E, 0x1C38C55E   ; v_pk_fma_f32 v[94:95] /*v[350:351]*/, v[94:95] /*v[350:351]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0DE, 0x1FB0C5DE   ; v_pk_fma_f32 v[222:223] /*v[478:479]*/, v[222:223] /*v[478:479]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210058, 0x0002B358   ; v_cvt_pk_norm_i16_f32 v88 /*v344*/, v88 /*v344*/, v89 /*v345*/
    dd 0xD72100D8, 0x0003B3D8   ; v_cvt_pk_norm_i16_f32 v216 /*v472*/, v216 /*v472*/, v217 /*v473*/
    dd 0xD7210059, 0x0002B75A   ; v_cvt_pk_norm_i16_f32 v89 /*v345*/, v90 /*v346*/, v91 /*v347*/
    dd 0xD72100D9, 0x0003B7DA   ; v_cvt_pk_norm_i16_f32 v217 /*v473*/, v218 /*v474*/, v219 /*v475*/
    dd 0xCC1FC060, 0x1C38C560   ; v_pk_fma_f32 v[96:97] /*v[352:353]*/, v[96:97] /*v[352:353]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0E0, 0x1FB0C5E0   ; v_pk_fma_f32 v[224:225] /*v[480:481]*/, v[224:225] /*v[480:481]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC062, 0x1C38C562   ; v_pk_fma_f32 v[98:99] /*v[354:355]*/, v[98:99] /*v[354:355]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0E2, 0x1FB0C5E2   ; v_pk_fma_f32 v[226:227] /*v[482:483]*/, v[226:227] /*v[482:483]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD721005A, 0x0002BB5C   ; v_cvt_pk_norm_i16_f32 v90 /*v346*/, v92 /*v348*/, v93 /*v349*/
    dd 0xD72100DA, 0x0003BBDC   ; v_cvt_pk_norm_i16_f32 v218 /*v474*/, v220 /*v476*/, v221 /*v477*/
    dd 0xD721005B, 0x0002BF5E   ; v_cvt_pk_norm_i16_f32 v91 /*v347*/, v94 /*v350*/, v95 /*v351*/
    dd 0xD72100DB, 0x0003BFDE   ; v_cvt_pk_norm_i16_f32 v219 /*v475*/, v222 /*v478*/, v223 /*v479*/
    dd 0xCC1FC064, 0x1C38C564   ; v_pk_fma_f32 v[100:101] /*v[356:357]*/, v[100:101] /*v[356:357]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0E4, 0x1FB0C5E4   ; v_pk_fma_f32 v[228:229] /*v[484:485]*/, v[228:229] /*v[484:485]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC066, 0x1C38C566   ; v_pk_fma_f32 v[102:103] /*v[358:359]*/, v[102:103] /*v[358:359]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0E6, 0x1FB0C5E6   ; v_pk_fma_f32 v[230:231] /*v[486:487]*/, v[230:231] /*v[486:487]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210060, 0x0002C360   ; v_cvt_pk_norm_i16_f32 v96 /*v352*/, v96 /*v352*/, v97 /*v353*/
    dd 0xD72100E0, 0x0003C3E0   ; v_cvt_pk_norm_i16_f32 v224 /*v480*/, v224 /*v480*/, v225 /*v481*/
    dd 0xD7210061, 0x0002C762   ; v_cvt_pk_norm_i16_f32 v97 /*v353*/, v98 /*v354*/, v99 /*v355*/
    dd 0xD72100E1, 0x0003C7E2   ; v_cvt_pk_norm_i16_f32 v225 /*v481*/, v226 /*v482*/, v227 /*v483*/
    dd 0xD7210062, 0x0002CB64   ; v_cvt_pk_norm_i16_f32 v98 /*v354*/, v100 /*v356*/, v101 /*v357*/
    dd 0xD72100E2, 0x0003CBE4   ; v_cvt_pk_norm_i16_f32 v226 /*v482*/, v228 /*v484*/, v229 /*v485*/
    dd 0xD7210063, 0x0002CF66   ; v_cvt_pk_norm_i16_f32 v99 /*v355*/, v102 /*v358*/, v103 /*v359*/
    dd 0xD72100E3, 0x0003CFE6   ; v_cvt_pk_norm_i16_f32 v227 /*v483*/, v230 /*v486*/, v231 /*v487*/
    dd 0xD6C40048, 0x0001E548   ; v_cvt_scalef32_pk8_fp8_f16 v[72:73] /*v[328:329]*/, v[72:75] /*v[328:331]*/, 1.0
    dd 0xD6C400C8, 0x0001E5C8   ; v_cvt_scalef32_pk8_fp8_f16 v[200:201] /*v[456:457]*/, v[200:203] /*v[456:459]*/, 1.0
    dd 0xD6C4004A, 0x0001E550   ; v_cvt_scalef32_pk8_fp8_f16 v[74:75] /*v[330:331]*/, v[80:83] /*v[336:339]*/, 1.0
    dd 0xD6C400CA, 0x0001E5D0   ; v_cvt_scalef32_pk8_fp8_f16 v[202:203] /*v[458:459]*/, v[208:211] /*v[464:467]*/, 1.0
    dd 0xD6C4004C, 0x0001E558   ; v_cvt_scalef32_pk8_fp8_f16 v[76:77] /*v[332:333]*/, v[88:91] /*v[344:347]*/, 1.0
    dd 0xD6C400CC, 0x0001E5D8   ; v_cvt_scalef32_pk8_fp8_f16 v[204:205] /*v[460:461]*/, v[216:219] /*v[472:475]*/, 1.0
    dd 0xD6C4004E, 0x0001E560   ; v_cvt_scalef32_pk8_fp8_f16 v[78:79] /*v[334:335]*/, v[96:99] /*v[352:355]*/, 1.0
    dd 0xD6C400CE, 0x0001E5E0   ; v_cvt_scalef32_pk8_fp8_f16 v[206:207] /*v[462:463]*/, v[224:227] /*v[480:483]*/, 1.0
    dd 0xCC6A2050, 0x1A0291F6   ; v_wmma_f32_16x16x64_fp8_fp8 v[80:87] /*v[336:343]*/, v[246:253] /*v[502:509]*/, v[72:79] /*v[328:335]*/, 0 matrix_a_reuse
    dd 0xCC6A00D0, 0x1A0391F6   ; v_wmma_f32_16x16x64_fp8_fp8 v[208:215] /*v[464:471]*/, v[246:253] /*v[502:509]*/, v[200:207] /*v[456:463]*/, 0
    dd 0xBF860000   ; s_set_vgpr_msb 0
    dd 0xD4180007, 0x0002AF57   ; v_cmp_u_f32_e64 s7, v87, v87
    dd 0xD4180008, 0x0003AFD7   ; v_cmp_u_f32_e64 s8, v215, v215
    dd 0x7E000000   ; v_nop
    dd 0x7E000000   ; v_nop
    dd 0xBF860055   ; s_set_vgpr_msb 0x55
    dd 0xD418004C, 0x0002AF57   ; v_cmp_u_f32_e64 s76, v87 /*v343*/, v87 /*v343*/
    dd 0xD418004D, 0x0003AFD7   ; v_cmp_u_f32_e64 s77, v215 /*v471*/, v215 /*v471*/
    dd 0xBF860000   ; s_set_vgpr_msb 0
    dd 0xBF88F19F   ; s_wait_alu depctr_va_sdst(0)
    dd 0x8C460807   ; s_or_b32 s70, s7, s8
    dd 0x8C464C46   ; s_or_b32 s70, s70, s76
    dd 0x8C464D46   ; s_or_b32 s70, s70, s77
    dd 0xBFA20000 | ((((L_593c - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc1 L_593c
L_2948:
    dd 0x062EAF17   ; v_add_f32_e32 v23, v23, v87
    dd 0x07EBAFF5   ; v_add_f32_e32 v245, v245, v215
    dd 0xBF860055   ; s_set_vgpr_msb 0x55
    dd 0x062EAF17   ; v_add_f32_e32 v23 /*v279*/, v23 /*v279*/, v87 /*v343*/
    dd 0x07EBAFF5   ; v_add_f32_e32 v245 /*v501*/, v245 /*v501*/, v215 /*v471*/
    dd 0xBF860000   ; s_set_vgpr_msb 0
    dd 0xBFC60000   ; s_wait_dscnt 0x0
    dd 0xCC6A2028, 0x1CA29188   ; v_wmma_f32_16x16x64_fp8_fp8 v[40:47], v[136:143], v[72:79], v[40:47] matrix_a_reuse
    dd 0xCC6A40A8, 0x1EA39188   ; v_wmma_f32_16x16x64_fp8_fp8 v[168:175], v[136:143], v[200:207], v[168:175] matrix_b_reuse
    dd 0xCC6A20B0, 0x1EC39190   ; v_wmma_f32_16x16x64_fp8_fp8 v[176:183], v[144:151], v[200:207], v[176:183] matrix_a_reuse
    dd 0xCC6A4030, 0x1CC29190   ; v_wmma_f32_16x16x64_fp8_fp8 v[48:55], v[144:151], v[72:79], v[48:55] matrix_b_reuse
    dd 0xCC6A2038, 0x1CE29198   ; v_wmma_f32_16x16x64_fp8_fp8 v[56:63], v[152:159], v[72:79], v[56:63] matrix_a_reuse
    dd 0xCC6A40B8, 0x1EE39198   ; v_wmma_f32_16x16x64_fp8_fp8 v[184:191], v[152:159], v[200:207], v[184:191] matrix_b_reuse
    dd 0xCC6A20C0, 0x1F0391A0   ; v_wmma_f32_16x16x64_fp8_fp8 v[192:199], v[160:167], v[200:207], v[192:199] matrix_a_reuse
    dd 0xCC6A0040, 0x1D0291A0   ; v_wmma_f32_16x16x64_fp8_fp8 v[64:71], v[160:167], v[72:79], v[64:71]
    dd 0xBF860054   ; s_set_vgpr_msb 0x54
    dd 0xCC6A2028, 0x1CA29188   ; v_wmma_f32_16x16x64_fp8_fp8 v[40:47] /*v[296:303]*/, v[136:143], v[72:79] /*v[328:335]*/, v[40:47] /*v[296:303]*/ matrix_a_reuse
    dd 0xCC6A40A8, 0x1EA39188   ; v_wmma_f32_16x16x64_fp8_fp8 v[168:175] /*v[424:431]*/, v[136:143], v[200:207] /*v[456:463]*/, v[168:175] /*v[424:431]*/ matrix_b_reuse
    dd 0xCC6A20B0, 0x1EC39190   ; v_wmma_f32_16x16x64_fp8_fp8 v[176:183] /*v[432:439]*/, v[144:151], v[200:207] /*v[456:463]*/, v[176:183] /*v[432:439]*/ matrix_a_reuse
    dd 0xCC6A4030, 0x1CC29190   ; v_wmma_f32_16x16x64_fp8_fp8 v[48:55] /*v[304:311]*/, v[144:151], v[72:79] /*v[328:335]*/, v[48:55] /*v[304:311]*/ matrix_b_reuse
    dd 0xCC6A2038, 0x1CE29198   ; v_wmma_f32_16x16x64_fp8_fp8 v[56:63] /*v[312:319]*/, v[152:159], v[72:79] /*v[328:335]*/, v[56:63] /*v[312:319]*/ matrix_a_reuse
    dd 0xCC6A40B8, 0x1EE39198   ; v_wmma_f32_16x16x64_fp8_fp8 v[184:191] /*v[440:447]*/, v[152:159], v[200:207] /*v[456:463]*/, v[184:191] /*v[440:447]*/ matrix_b_reuse
    dd 0xCC6A20C0, 0x1F0391A0   ; v_wmma_f32_16x16x64_fp8_fp8 v[192:199] /*v[448:455]*/, v[160:167], v[200:207] /*v[456:463]*/, v[192:199] /*v[448:455]*/ matrix_a_reuse
    dd 0xCC6A0040, 0x1D0291A0   ; v_wmma_f32_16x16x64_fp8_fp8 v[64:71] /*v[320:327]*/, v[160:167], v[72:79] /*v[328:335]*/, v[64:71] /*v[320:327]*/
    dd 0xBF860000   ; s_set_vgpr_msb 0
    dd 0xBF090A0C   ; s_cmp_ge_u32 s12, s10
    dd 0xBFA20000 | ((((L_2aa8 - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc1 L_2aa8
    dd 0x80460C09   ; s_add_co_u32 s70, s9, s12
    dd 0x85478246   ; s_lshr_b32 s71, s70, 2
    dd 0x80C73647   ; s_sub_co_u32 s71, s71, s54
    dd 0xBF0A8447   ; s_cmp_lt_u32 s71, 4
    dd 0xBFA20000 | ((((L_2a20 - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc1 L_2a20
    dd 0x80473647   ; s_add_co_u32 s71, s71, s54
    dd 0x84478247   ; s_lshl_b32 s71, s71, 2
    dd 0xF4001225, 0x8E000000   ; s_load_b32 s72, s[74:75], s71 offset:0x0
    dd 0xBFC70000   ; s_wait_kmcnt 0x0
    dd 0xBFA00000 | ((((L_2a38 - $) - 4) >> 2) & 0xFFFF)   ; s_branch L_2a38
L_2a20:
    dd 0xBF068047   ; s_cmp_eq_u32 s71, 0
    dd 0x98482D2C   ; s_cselect_b32 s72, s44, s45
    dd 0xBF068247   ; s_cmp_eq_u32 s71, 2
    dd 0x98484830   ; s_cselect_b32 s72, s48, s72
    dd 0xBF068347   ; s_cmp_eq_u32 s71, 3
    dd 0x98484831   ; s_cselect_b32 s72, s49, s72
L_2a38:
    dd 0x96493448   ; s_mul_i32 s73, s72, s52
    dd 0x96C83448   ; s_mul_hi_u32 s72, s72, s52
    dd 0x8B468346   ; s_and_b32 s70, s70, 3
    dd 0x84468C46   ; s_lshl_b32 s70, s70, 12
    dd 0x80494649   ; s_add_co_u32 s73, s73, s70
    dd 0x82488048   ; s_add_co_ci_u32 s72, s72, 0
    dd 0x801A4940   ; s_add_co_u32 s26, s64, s73
    dd 0x821B4841   ; s_add_co_ci_u32 s27, s65, s72
    dd 0x801E3C1A   ; s_add_co_u32 s30, s26, s60
    dd 0x821F801B   ; s_add_co_ci_u32 s31, s27, 0
    dd 0x8C1FFF1F, 0x80000000   ; s_or_b32 s31, s31, 0x80000000
    dd 0x8C1BFF1B, 0x80000000   ; s_or_b32 s27, s27, 0x80000000
    dd 0xBE99000E   ; s_mov_b32 s25, s14
    dd 0x801DFF0E, 0x00001000   ; s_add_co_u32 s29, s14, 0x1000
    dd 0xD0310000   ; .long 0xd0310000
    dd 0x00100000   ; .long 0x00100000
    dd 0x7C7C1018   ; v_cmp_ge_u16_e32 vcc_lo, s24, v8.l
    dd 0xD0310000   ; .long 0xd0310000
    dd 0x00100000   ; .long 0x00100000
    dd 0x7C7C101C   ; v_cmp_ge_u16_e32 vcc_lo, s28, v8.l
    dd 0x800C810C   ; s_add_co_u32 s12, s12, 1
    dd 0x800EFF0E, 0x00002000   ; s_add_co_u32 s14, s14, 0x2000
    dd 0xBF093B0E   ; s_cmp_ge_u32 s14, s59
    dd 0x980E0E32   ; s_cselect_b32 s14, s50, s14
L_2aa8:
    dd 0x800B810B   ; s_add_co_u32 s11, s11, 1
    dd 0x800DFF0D, 0x00002000   ; s_add_co_u32 s13, s13, 0x2000
    dd 0xBF093B0D   ; s_cmp_ge_u32 s13, s59
    dd 0x980D0D32   ; s_cselect_b32 s13, s50, s13
    dd 0xBF0A0A0B   ; s_cmp_lt_u32 s11, s10
    dd 0xBFA20000 | ((((L_22d8 - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc1 L_22d8
    dd 0xBFA00000 | ((((L_7740 - $) - 4) >> 2) & 0xFFFF)   ; s_branch L_7740
L_2ac8:
    dd 0x8446864E   ; s_lshl_b32 s70, s78, 6
    dd 0x81C74606   ; s_sub_co_i32 s71, s6, s70
    dd 0xBF04C047   ; s_cmp_lt_i32 s71, 64
    dd 0xBFA10000 | ((((L_2ca4 - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc0 L_2ca4
    dd 0xBFC60000   ; s_wait_dscnt 0x0
    dd 0xD7250007, 0x00020647   ; v_sub_nc_i32 v7, s71, v3
    dd 0xD7250010, 0x00010107   ; v_sub_nc_i32 v16, v7, 0
    dd 0x24202080   ; v_max_i32_e32 v16, 0, v16
    dd 0x22202084   ; v_min_i32_e32 v16, 4, v16
    dd 0x7C882084   ; v_cmp_gt_i32_e32 vcc_lo, 4, v16
    dd 0x30202083   ; v_lshlrev_b32_e32 v16, 3, v16
    dd 0xD5180010, 0x00010310   ; v_lshlrev_b32_e64 v16, v16, 1
    dd 0x4A2020C1   ; v_add_nc_u32_e32 v16, -1, v16
    dd 0x022020C1   ; v_cndmask_b32_e32 v16, -1, v16, vcc_lo
    dd 0xD7250011, 0x00010907   ; v_sub_nc_i32 v17, v7, 4
    dd 0x24222280   ; v_max_i32_e32 v17, 0, v17
    dd 0x22222284   ; v_min_i32_e32 v17, 4, v17
    dd 0x7C882284   ; v_cmp_gt_i32_e32 vcc_lo, 4, v17
    dd 0x30222283   ; v_lshlrev_b32_e32 v17, 3, v17
    dd 0xD5180011, 0x00010311   ; v_lshlrev_b32_e64 v17, v17, 1
    dd 0x4A2222C1   ; v_add_nc_u32_e32 v17, -1, v17
    dd 0x022222C1   ; v_cndmask_b32_e32 v17, -1, v17, vcc_lo
    dd 0xD7250012, 0x00012107   ; v_sub_nc_i32 v18, v7, 16
    dd 0x24242480   ; v_max_i32_e32 v18, 0, v18
    dd 0x22242484   ; v_min_i32_e32 v18, 4, v18
    dd 0x7C882484   ; v_cmp_gt_i32_e32 vcc_lo, 4, v18
    dd 0x30242483   ; v_lshlrev_b32_e32 v18, 3, v18
    dd 0xD5180012, 0x00010312   ; v_lshlrev_b32_e64 v18, v18, 1
    dd 0x4A2424C1   ; v_add_nc_u32_e32 v18, -1, v18
    dd 0x022424C1   ; v_cndmask_b32_e32 v18, -1, v18, vcc_lo
    dd 0xD7250013, 0x00012907   ; v_sub_nc_i32 v19, v7, 20
    dd 0x24262680   ; v_max_i32_e32 v19, 0, v19
    dd 0x22262684   ; v_min_i32_e32 v19, 4, v19
    dd 0x7C882684   ; v_cmp_gt_i32_e32 vcc_lo, 4, v19
    dd 0x30262683   ; v_lshlrev_b32_e32 v19, 3, v19
    dd 0xD5180013, 0x00010313   ; v_lshlrev_b32_e64 v19, v19, 1
    dd 0x4A2626C1   ; v_add_nc_u32_e32 v19, -1, v19
    dd 0x022626C1   ; v_cndmask_b32_e32 v19, -1, v19, vcc_lo
    dd 0xD7250014, 0x00014107   ; v_sub_nc_i32 v20, v7, 32
    dd 0x24282880   ; v_max_i32_e32 v20, 0, v20
    dd 0x22282884   ; v_min_i32_e32 v20, 4, v20
    dd 0x7C882884   ; v_cmp_gt_i32_e32 vcc_lo, 4, v20
    dd 0x30282883   ; v_lshlrev_b32_e32 v20, 3, v20
    dd 0xD5180014, 0x00010314   ; v_lshlrev_b32_e64 v20, v20, 1
    dd 0x4A2828C1   ; v_add_nc_u32_e32 v20, -1, v20
    dd 0x022828C1   ; v_cndmask_b32_e32 v20, -1, v20, vcc_lo
    dd 0xD7250015, 0x00014907   ; v_sub_nc_i32 v21, v7, 36
    dd 0x242A2A80   ; v_max_i32_e32 v21, 0, v21
    dd 0x222A2A84   ; v_min_i32_e32 v21, 4, v21
    dd 0x7C882A84   ; v_cmp_gt_i32_e32 vcc_lo, 4, v21
    dd 0x302A2A83   ; v_lshlrev_b32_e32 v21, 3, v21
    dd 0xD5180015, 0x00010315   ; v_lshlrev_b32_e64 v21, v21, 1
    dd 0x4A2A2AC1   ; v_add_nc_u32_e32 v21, -1, v21
    dd 0x022A2AC1   ; v_cndmask_b32_e32 v21, -1, v21, vcc_lo
    dd 0xD7250016, 0x00016107   ; v_sub_nc_i32 v22, v7, 48
    dd 0x242C2C80   ; v_max_i32_e32 v22, 0, v22
    dd 0x222C2C84   ; v_min_i32_e32 v22, 4, v22
    dd 0x7C882C84   ; v_cmp_gt_i32_e32 vcc_lo, 4, v22
    dd 0x302C2C83   ; v_lshlrev_b32_e32 v22, 3, v22
    dd 0xD5180016, 0x00010316   ; v_lshlrev_b32_e64 v22, v22, 1
    dd 0x4A2C2CC1   ; v_add_nc_u32_e32 v22, -1, v22
    dd 0x022C2CC1   ; v_cndmask_b32_e32 v22, -1, v22, vcc_lo
    dd 0xD7250006, 0x00016907   ; v_sub_nc_i32 v6, v7, 52
    dd 0x240C0C80   ; v_max_i32_e32 v6, 0, v6
    dd 0x220C0C84   ; v_min_i32_e32 v6, 4, v6
    dd 0x7C880C84   ; v_cmp_gt_i32_e32 vcc_lo, 4, v6
    dd 0x300C0C83   ; v_lshlrev_b32_e32 v6, 3, v6
    dd 0xD5180006, 0x00010306   ; v_lshlrev_b32_e64 v6, v6, 1
    dd 0x4A0C0CC1   ; v_add_nc_u32_e32 v6, -1, v6
    dd 0x020C0CC1   ; v_cndmask_b32_e32 v6, -1, v6, vcc_lo
    dd 0x37102188   ; v_and_b32_e32 v136, v136, v16
    dd 0x37122389   ; v_and_b32_e32 v137, v137, v17
    dd 0x3714258A   ; v_and_b32_e32 v138, v138, v18
    dd 0x3716278B   ; v_and_b32_e32 v139, v139, v19
    dd 0x3718298C   ; v_and_b32_e32 v140, v140, v20
    dd 0x371A2B8D   ; v_and_b32_e32 v141, v141, v21
    dd 0x371C2D8E   ; v_and_b32_e32 v142, v142, v22
    dd 0x371E0D8F   ; v_and_b32_e32 v143, v143, v6
    dd 0x37202190   ; v_and_b32_e32 v144, v144, v16
    dd 0x37222391   ; v_and_b32_e32 v145, v145, v17
    dd 0x37242592   ; v_and_b32_e32 v146, v146, v18
    dd 0x37262793   ; v_and_b32_e32 v147, v147, v19
    dd 0x37282994   ; v_and_b32_e32 v148, v148, v20
    dd 0x372A2B95   ; v_and_b32_e32 v149, v149, v21
    dd 0x372C2D96   ; v_and_b32_e32 v150, v150, v22
    dd 0x372E0D97   ; v_and_b32_e32 v151, v151, v6
    dd 0x37302198   ; v_and_b32_e32 v152, v152, v16
    dd 0x37322399   ; v_and_b32_e32 v153, v153, v17
    dd 0x3734259A   ; v_and_b32_e32 v154, v154, v18
    dd 0x3736279B   ; v_and_b32_e32 v155, v155, v19
    dd 0x3738299C   ; v_and_b32_e32 v156, v156, v20
    dd 0x373A2B9D   ; v_and_b32_e32 v157, v157, v21
    dd 0x373C2D9E   ; v_and_b32_e32 v158, v158, v22
    dd 0x373E0D9F   ; v_and_b32_e32 v159, v159, v6
    dd 0x374021A0   ; v_and_b32_e32 v160, v160, v16
    dd 0x374223A1   ; v_and_b32_e32 v161, v161, v17
    dd 0x374425A2   ; v_and_b32_e32 v162, v162, v18
    dd 0x374627A3   ; v_and_b32_e32 v163, v163, v19
    dd 0x374829A4   ; v_and_b32_e32 v164, v164, v20
    dd 0x374A2BA5   ; v_and_b32_e32 v165, v165, v21
    dd 0x374C2DA6   ; v_and_b32_e32 v166, v166, v22
    dd 0x374E0DA7   ; v_and_b32_e32 v167, v167, v6
L_2ca4:
    dd 0x805F8003   ; s_add_co_u32 s95, s3, 0
    dd 0x80DA2E06   ; s_sub_co_u32 s90, s6, s46
    dd 0x805A5F5A   ; s_add_co_u32 s90, s90, s95
    dd 0x81DB445A   ; s_sub_co_i32 s91, s90, s68
    dd 0x8A5B805B   ; s_max_i32 s91, s91, 0
    dd 0x855B865B   ; s_lshr_b32 s91, s91, 6
    dd 0xBF06812E   ; s_cmp_eq_u32 s46, 1
    dd 0x98468180   ; s_cselect_b32 s70, 0, 1
    dd 0x805C465A   ; s_add_co_u32 s92, s90, s70
    dd 0x855C865C   ; s_lshr_b32 s92, s92, 6
    dd 0x805C815C   ; s_add_co_u32 s92, s92, 1
    dd 0x8ADD3A5B   ; s_max_u32 s93, s91, s58
    dd 0x89DE3D5C   ; s_min_u32 s94, s92, s61
    dd 0x8ADE5D5E   ; s_max_u32 s94, s94, s93
    dd 0x80D02E06   ; s_sub_co_u32 s80, s6, s46
    dd 0x80500350   ; s_add_co_u32 s80, s80, s3
    dd 0x80508050   ; s_add_co_u32 s80, s80, 0
    dd 0x81CF4450   ; s_sub_co_i32 s79, s80, s68
    dd 0x8A4F804F   ; s_max_i32 s79, s79, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A4F474F   ; s_max_i32 s79, s79, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89504750   ; s_min_i32 s80, s80, s71
    dd 0x80C92E06   ; s_sub_co_u32 s73, s6, s46
    dd 0x80490349   ; s_add_co_u32 s73, s73, s3
    dd 0x80498149   ; s_add_co_u32 s73, s73, 1
    dd 0x81C84449   ; s_sub_co_i32 s72, s73, s68
    dd 0x8A488048   ; s_max_i32 s72, s72, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A484748   ; s_max_i32 s72, s72, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89494749   ; s_min_i32 s73, s73, s71
    dd 0x8446864E   ; s_lshl_b32 s70, s78, 6
    dd 0x81CF464F   ; s_sub_co_i32 s79, s79, s70
    dd 0x81D04650   ; s_sub_co_i32 s80, s80, s70
    dd 0x81C84648   ; s_sub_co_i32 s72, s72, s70
    dd 0x81C94649   ; s_sub_co_i32 s73, s73, s70
    dd 0xBEEA00FF, 0xFF00FF00   ; s_mov_b32 vcc_lo, 0xff00ff00
    dd 0x7E0C0248   ; v_mov_b32_e32 v6, s72
    dd 0x020C0C4F   ; v_cndmask_b32_e32 v6, s79, v6, vcc_lo
    dd 0x7E0E0249   ; v_mov_b32_e32 v7, s73
    dd 0x020E0E50   ; v_cndmask_b32_e32 v7, s80, v7, vcc_lo
    dd 0xD7250006, 0x00020706   ; v_sub_nc_i32 v6, v6, v3
    dd 0xD7250007, 0x00020707   ; v_sub_nc_i32 v7, v7, v3
    dd 0xD443006A, 0x00010106   ; v_cmp_le_i32_e64 vcc_lo, v6, 0
    dd 0x029090FF, 0xFF800000   ; v_cndmask_b32_e32 v72, 0xff800000, v72, vcc_lo
    dd 0xD446006A, 0x00010107   ; v_cmp_ge_i32_e64 vcc_lo, v7, 0
    dd 0x029090FF, 0xFF800000   ; v_cndmask_b32_e32 v72, 0xff800000, v72, vcc_lo
    dd 0xD443006A, 0x00010306   ; v_cmp_le_i32_e64 vcc_lo, v6, 1
    dd 0x029292FF, 0xFF800000   ; v_cndmask_b32_e32 v73, 0xff800000, v73, vcc_lo
    dd 0xD446006A, 0x00010307   ; v_cmp_ge_i32_e64 vcc_lo, v7, 1
    dd 0x029292FF, 0xFF800000   ; v_cndmask_b32_e32 v73, 0xff800000, v73, vcc_lo
    dd 0xD443006A, 0x00010506   ; v_cmp_le_i32_e64 vcc_lo, v6, 2
    dd 0x029494FF, 0xFF800000   ; v_cndmask_b32_e32 v74, 0xff800000, v74, vcc_lo
    dd 0xD446006A, 0x00010507   ; v_cmp_ge_i32_e64 vcc_lo, v7, 2
    dd 0x029494FF, 0xFF800000   ; v_cndmask_b32_e32 v74, 0xff800000, v74, vcc_lo
    dd 0xD443006A, 0x00010706   ; v_cmp_le_i32_e64 vcc_lo, v6, 3
    dd 0x029696FF, 0xFF800000   ; v_cndmask_b32_e32 v75, 0xff800000, v75, vcc_lo
    dd 0xD446006A, 0x00010707   ; v_cmp_ge_i32_e64 vcc_lo, v7, 3
    dd 0x029696FF, 0xFF800000   ; v_cndmask_b32_e32 v75, 0xff800000, v75, vcc_lo
    dd 0xD443006A, 0x00010906   ; v_cmp_le_i32_e64 vcc_lo, v6, 4
    dd 0x029898FF, 0xFF800000   ; v_cndmask_b32_e32 v76, 0xff800000, v76, vcc_lo
    dd 0xD446006A, 0x00010907   ; v_cmp_ge_i32_e64 vcc_lo, v7, 4
    dd 0x029898FF, 0xFF800000   ; v_cndmask_b32_e32 v76, 0xff800000, v76, vcc_lo
    dd 0xD443006A, 0x00010B06   ; v_cmp_le_i32_e64 vcc_lo, v6, 5
    dd 0x029A9AFF, 0xFF800000   ; v_cndmask_b32_e32 v77, 0xff800000, v77, vcc_lo
    dd 0xD446006A, 0x00010B07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 5
    dd 0x029A9AFF, 0xFF800000   ; v_cndmask_b32_e32 v77, 0xff800000, v77, vcc_lo
    dd 0xD443006A, 0x00010D06   ; v_cmp_le_i32_e64 vcc_lo, v6, 6
    dd 0x029C9CFF, 0xFF800000   ; v_cndmask_b32_e32 v78, 0xff800000, v78, vcc_lo
    dd 0xD446006A, 0x00010D07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 6
    dd 0x029C9CFF, 0xFF800000   ; v_cndmask_b32_e32 v78, 0xff800000, v78, vcc_lo
    dd 0xD443006A, 0x00010F06   ; v_cmp_le_i32_e64 vcc_lo, v6, 7
    dd 0x029E9EFF, 0xFF800000   ; v_cndmask_b32_e32 v79, 0xff800000, v79, vcc_lo
    dd 0xD446006A, 0x00010F07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 7
    dd 0x029E9EFF, 0xFF800000   ; v_cndmask_b32_e32 v79, 0xff800000, v79, vcc_lo
    dd 0xD443006A, 0x00012106   ; v_cmp_le_i32_e64 vcc_lo, v6, 16
    dd 0x02A0A0FF, 0xFF800000   ; v_cndmask_b32_e32 v80, 0xff800000, v80, vcc_lo
    dd 0xD446006A, 0x00012107   ; v_cmp_ge_i32_e64 vcc_lo, v7, 16
    dd 0x02A0A0FF, 0xFF800000   ; v_cndmask_b32_e32 v80, 0xff800000, v80, vcc_lo
    dd 0xD443006A, 0x00012306   ; v_cmp_le_i32_e64 vcc_lo, v6, 17
    dd 0x02A2A2FF, 0xFF800000   ; v_cndmask_b32_e32 v81, 0xff800000, v81, vcc_lo
    dd 0xD446006A, 0x00012307   ; v_cmp_ge_i32_e64 vcc_lo, v7, 17
    dd 0x02A2A2FF, 0xFF800000   ; v_cndmask_b32_e32 v81, 0xff800000, v81, vcc_lo
    dd 0xD443006A, 0x00012506   ; v_cmp_le_i32_e64 vcc_lo, v6, 18
    dd 0x02A4A4FF, 0xFF800000   ; v_cndmask_b32_e32 v82, 0xff800000, v82, vcc_lo
    dd 0xD446006A, 0x00012507   ; v_cmp_ge_i32_e64 vcc_lo, v7, 18
    dd 0x02A4A4FF, 0xFF800000   ; v_cndmask_b32_e32 v82, 0xff800000, v82, vcc_lo
    dd 0xD443006A, 0x00012706   ; v_cmp_le_i32_e64 vcc_lo, v6, 19
    dd 0x02A6A6FF, 0xFF800000   ; v_cndmask_b32_e32 v83, 0xff800000, v83, vcc_lo
    dd 0xD446006A, 0x00012707   ; v_cmp_ge_i32_e64 vcc_lo, v7, 19
    dd 0x02A6A6FF, 0xFF800000   ; v_cndmask_b32_e32 v83, 0xff800000, v83, vcc_lo
    dd 0xD443006A, 0x00012906   ; v_cmp_le_i32_e64 vcc_lo, v6, 20
    dd 0x02A8A8FF, 0xFF800000   ; v_cndmask_b32_e32 v84, 0xff800000, v84, vcc_lo
    dd 0xD446006A, 0x00012907   ; v_cmp_ge_i32_e64 vcc_lo, v7, 20
    dd 0x02A8A8FF, 0xFF800000   ; v_cndmask_b32_e32 v84, 0xff800000, v84, vcc_lo
    dd 0xD443006A, 0x00012B06   ; v_cmp_le_i32_e64 vcc_lo, v6, 21
    dd 0x02AAAAFF, 0xFF800000   ; v_cndmask_b32_e32 v85, 0xff800000, v85, vcc_lo
    dd 0xD446006A, 0x00012B07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 21
    dd 0x02AAAAFF, 0xFF800000   ; v_cndmask_b32_e32 v85, 0xff800000, v85, vcc_lo
    dd 0xD443006A, 0x00012D06   ; v_cmp_le_i32_e64 vcc_lo, v6, 22
    dd 0x02ACACFF, 0xFF800000   ; v_cndmask_b32_e32 v86, 0xff800000, v86, vcc_lo
    dd 0xD446006A, 0x00012D07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 22
    dd 0x02ACACFF, 0xFF800000   ; v_cndmask_b32_e32 v86, 0xff800000, v86, vcc_lo
    dd 0xD443006A, 0x00012F06   ; v_cmp_le_i32_e64 vcc_lo, v6, 23
    dd 0x02AEAEFF, 0xFF800000   ; v_cndmask_b32_e32 v87, 0xff800000, v87, vcc_lo
    dd 0xD446006A, 0x00012F07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 23
    dd 0x02AEAEFF, 0xFF800000   ; v_cndmask_b32_e32 v87, 0xff800000, v87, vcc_lo
    dd 0xD443006A, 0x00014106   ; v_cmp_le_i32_e64 vcc_lo, v6, 32
    dd 0x02B0B0FF, 0xFF800000   ; v_cndmask_b32_e32 v88, 0xff800000, v88, vcc_lo
    dd 0xD446006A, 0x00014107   ; v_cmp_ge_i32_e64 vcc_lo, v7, 32
    dd 0x02B0B0FF, 0xFF800000   ; v_cndmask_b32_e32 v88, 0xff800000, v88, vcc_lo
    dd 0xD443006A, 0x00014306   ; v_cmp_le_i32_e64 vcc_lo, v6, 33
    dd 0x02B2B2FF, 0xFF800000   ; v_cndmask_b32_e32 v89, 0xff800000, v89, vcc_lo
    dd 0xD446006A, 0x00014307   ; v_cmp_ge_i32_e64 vcc_lo, v7, 33
    dd 0x02B2B2FF, 0xFF800000   ; v_cndmask_b32_e32 v89, 0xff800000, v89, vcc_lo
    dd 0xD443006A, 0x00014506   ; v_cmp_le_i32_e64 vcc_lo, v6, 34
    dd 0x02B4B4FF, 0xFF800000   ; v_cndmask_b32_e32 v90, 0xff800000, v90, vcc_lo
    dd 0xD446006A, 0x00014507   ; v_cmp_ge_i32_e64 vcc_lo, v7, 34
    dd 0x02B4B4FF, 0xFF800000   ; v_cndmask_b32_e32 v90, 0xff800000, v90, vcc_lo
    dd 0xD443006A, 0x00014706   ; v_cmp_le_i32_e64 vcc_lo, v6, 35
    dd 0x02B6B6FF, 0xFF800000   ; v_cndmask_b32_e32 v91, 0xff800000, v91, vcc_lo
    dd 0xD446006A, 0x00014707   ; v_cmp_ge_i32_e64 vcc_lo, v7, 35
    dd 0x02B6B6FF, 0xFF800000   ; v_cndmask_b32_e32 v91, 0xff800000, v91, vcc_lo
    dd 0xD443006A, 0x00014906   ; v_cmp_le_i32_e64 vcc_lo, v6, 36
    dd 0x02B8B8FF, 0xFF800000   ; v_cndmask_b32_e32 v92, 0xff800000, v92, vcc_lo
    dd 0xD446006A, 0x00014907   ; v_cmp_ge_i32_e64 vcc_lo, v7, 36
    dd 0x02B8B8FF, 0xFF800000   ; v_cndmask_b32_e32 v92, 0xff800000, v92, vcc_lo
    dd 0xD443006A, 0x00014B06   ; v_cmp_le_i32_e64 vcc_lo, v6, 37
    dd 0x02BABAFF, 0xFF800000   ; v_cndmask_b32_e32 v93, 0xff800000, v93, vcc_lo
    dd 0xD446006A, 0x00014B07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 37
    dd 0x02BABAFF, 0xFF800000   ; v_cndmask_b32_e32 v93, 0xff800000, v93, vcc_lo
    dd 0xD443006A, 0x00014D06   ; v_cmp_le_i32_e64 vcc_lo, v6, 38
    dd 0x02BCBCFF, 0xFF800000   ; v_cndmask_b32_e32 v94, 0xff800000, v94, vcc_lo
    dd 0xD446006A, 0x00014D07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 38
    dd 0x02BCBCFF, 0xFF800000   ; v_cndmask_b32_e32 v94, 0xff800000, v94, vcc_lo
    dd 0xD443006A, 0x00014F06   ; v_cmp_le_i32_e64 vcc_lo, v6, 39
    dd 0x02BEBEFF, 0xFF800000   ; v_cndmask_b32_e32 v95, 0xff800000, v95, vcc_lo
    dd 0xD446006A, 0x00014F07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 39
    dd 0x02BEBEFF, 0xFF800000   ; v_cndmask_b32_e32 v95, 0xff800000, v95, vcc_lo
    dd 0xD443006A, 0x00016106   ; v_cmp_le_i32_e64 vcc_lo, v6, 48
    dd 0x02C0C0FF, 0xFF800000   ; v_cndmask_b32_e32 v96, 0xff800000, v96, vcc_lo
    dd 0xD446006A, 0x00016107   ; v_cmp_ge_i32_e64 vcc_lo, v7, 48
    dd 0x02C0C0FF, 0xFF800000   ; v_cndmask_b32_e32 v96, 0xff800000, v96, vcc_lo
    dd 0xD443006A, 0x00016306   ; v_cmp_le_i32_e64 vcc_lo, v6, 49
    dd 0x02C2C2FF, 0xFF800000   ; v_cndmask_b32_e32 v97, 0xff800000, v97, vcc_lo
    dd 0xD446006A, 0x00016307   ; v_cmp_ge_i32_e64 vcc_lo, v7, 49
    dd 0x02C2C2FF, 0xFF800000   ; v_cndmask_b32_e32 v97, 0xff800000, v97, vcc_lo
    dd 0xD443006A, 0x00016506   ; v_cmp_le_i32_e64 vcc_lo, v6, 50
    dd 0x02C4C4FF, 0xFF800000   ; v_cndmask_b32_e32 v98, 0xff800000, v98, vcc_lo
    dd 0xD446006A, 0x00016507   ; v_cmp_ge_i32_e64 vcc_lo, v7, 50
    dd 0x02C4C4FF, 0xFF800000   ; v_cndmask_b32_e32 v98, 0xff800000, v98, vcc_lo
    dd 0xD443006A, 0x00016706   ; v_cmp_le_i32_e64 vcc_lo, v6, 51
    dd 0x02C6C6FF, 0xFF800000   ; v_cndmask_b32_e32 v99, 0xff800000, v99, vcc_lo
    dd 0xD446006A, 0x00016707   ; v_cmp_ge_i32_e64 vcc_lo, v7, 51
    dd 0x02C6C6FF, 0xFF800000   ; v_cndmask_b32_e32 v99, 0xff800000, v99, vcc_lo
    dd 0xD443006A, 0x00016906   ; v_cmp_le_i32_e64 vcc_lo, v6, 52
    dd 0x02C8C8FF, 0xFF800000   ; v_cndmask_b32_e32 v100, 0xff800000, v100, vcc_lo
    dd 0xD446006A, 0x00016907   ; v_cmp_ge_i32_e64 vcc_lo, v7, 52
    dd 0x02C8C8FF, 0xFF800000   ; v_cndmask_b32_e32 v100, 0xff800000, v100, vcc_lo
    dd 0xD443006A, 0x00016B06   ; v_cmp_le_i32_e64 vcc_lo, v6, 53
    dd 0x02CACAFF, 0xFF800000   ; v_cndmask_b32_e32 v101, 0xff800000, v101, vcc_lo
    dd 0xD446006A, 0x00016B07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 53
    dd 0x02CACAFF, 0xFF800000   ; v_cndmask_b32_e32 v101, 0xff800000, v101, vcc_lo
    dd 0xD443006A, 0x00016D06   ; v_cmp_le_i32_e64 vcc_lo, v6, 54
    dd 0x02CCCCFF, 0xFF800000   ; v_cndmask_b32_e32 v102, 0xff800000, v102, vcc_lo
    dd 0xD446006A, 0x00016D07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 54
    dd 0x02CCCCFF, 0xFF800000   ; v_cndmask_b32_e32 v102, 0xff800000, v102, vcc_lo
    dd 0xD443006A, 0x00016F06   ; v_cmp_le_i32_e64 vcc_lo, v6, 55
    dd 0x02CECEFF, 0xFF800000   ; v_cndmask_b32_e32 v103, 0xff800000, v103, vcc_lo
    dd 0xD446006A, 0x00016F07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 55
    dd 0x02CECEFF, 0xFF800000   ; v_cndmask_b32_e32 v103, 0xff800000, v103, vcc_lo
    dd 0x805F8203   ; s_add_co_u32 s95, s3, 2
    dd 0x80DA2E06   ; s_sub_co_u32 s90, s6, s46
    dd 0x805A5F5A   ; s_add_co_u32 s90, s90, s95
    dd 0x81DB445A   ; s_sub_co_i32 s91, s90, s68
    dd 0x8A5B805B   ; s_max_i32 s91, s91, 0
    dd 0x855B865B   ; s_lshr_b32 s91, s91, 6
    dd 0xBF06812E   ; s_cmp_eq_u32 s46, 1
    dd 0x98468180   ; s_cselect_b32 s70, 0, 1
    dd 0x805C465A   ; s_add_co_u32 s92, s90, s70
    dd 0x855C865C   ; s_lshr_b32 s92, s92, 6
    dd 0x805C815C   ; s_add_co_u32 s92, s92, 1
    dd 0x8ADD3A5B   ; s_max_u32 s93, s91, s58
    dd 0x89DE3D5C   ; s_min_u32 s94, s92, s61
    dd 0x8ADE5D5E   ; s_max_u32 s94, s94, s93
    dd 0x80D02E06   ; s_sub_co_u32 s80, s6, s46
    dd 0x80500350   ; s_add_co_u32 s80, s80, s3
    dd 0x80508250   ; s_add_co_u32 s80, s80, 2
    dd 0x81CF4450   ; s_sub_co_i32 s79, s80, s68
    dd 0x8A4F804F   ; s_max_i32 s79, s79, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A4F474F   ; s_max_i32 s79, s79, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89504750   ; s_min_i32 s80, s80, s71
    dd 0x80C92E06   ; s_sub_co_u32 s73, s6, s46
    dd 0x80490349   ; s_add_co_u32 s73, s73, s3
    dd 0x80498349   ; s_add_co_u32 s73, s73, 3
    dd 0x81C84449   ; s_sub_co_i32 s72, s73, s68
    dd 0x8A488048   ; s_max_i32 s72, s72, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A484748   ; s_max_i32 s72, s72, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89494749   ; s_min_i32 s73, s73, s71
    dd 0x8446864E   ; s_lshl_b32 s70, s78, 6
    dd 0x81CF464F   ; s_sub_co_i32 s79, s79, s70
    dd 0x81D04650   ; s_sub_co_i32 s80, s80, s70
    dd 0x81C84648   ; s_sub_co_i32 s72, s72, s70
    dd 0x81C94649   ; s_sub_co_i32 s73, s73, s70
    dd 0xBEEA00FF, 0xFF00FF00   ; s_mov_b32 vcc_lo, 0xff00ff00
    dd 0x7E0C0248   ; v_mov_b32_e32 v6, s72
    dd 0x020C0C4F   ; v_cndmask_b32_e32 v6, s79, v6, vcc_lo
    dd 0x7E0E0249   ; v_mov_b32_e32 v7, s73
    dd 0x020E0E50   ; v_cndmask_b32_e32 v7, s80, v7, vcc_lo
    dd 0xD7250006, 0x00020706   ; v_sub_nc_i32 v6, v6, v3
    dd 0xD7250007, 0x00020707   ; v_sub_nc_i32 v7, v7, v3
    dd 0xD443006A, 0x00010106   ; v_cmp_le_i32_e64 vcc_lo, v6, 0
    dd 0x039190FF, 0xFF800000   ; v_cndmask_b32_e32 v200, 0xff800000, v200, vcc_lo
    dd 0xD446006A, 0x00010107   ; v_cmp_ge_i32_e64 vcc_lo, v7, 0
    dd 0x039190FF, 0xFF800000   ; v_cndmask_b32_e32 v200, 0xff800000, v200, vcc_lo
    dd 0xD443006A, 0x00010306   ; v_cmp_le_i32_e64 vcc_lo, v6, 1
    dd 0x039392FF, 0xFF800000   ; v_cndmask_b32_e32 v201, 0xff800000, v201, vcc_lo
    dd 0xD446006A, 0x00010307   ; v_cmp_ge_i32_e64 vcc_lo, v7, 1
    dd 0x039392FF, 0xFF800000   ; v_cndmask_b32_e32 v201, 0xff800000, v201, vcc_lo
    dd 0xD443006A, 0x00010506   ; v_cmp_le_i32_e64 vcc_lo, v6, 2
    dd 0x039594FF, 0xFF800000   ; v_cndmask_b32_e32 v202, 0xff800000, v202, vcc_lo
    dd 0xD446006A, 0x00010507   ; v_cmp_ge_i32_e64 vcc_lo, v7, 2
    dd 0x039594FF, 0xFF800000   ; v_cndmask_b32_e32 v202, 0xff800000, v202, vcc_lo
    dd 0xD443006A, 0x00010706   ; v_cmp_le_i32_e64 vcc_lo, v6, 3
    dd 0x039796FF, 0xFF800000   ; v_cndmask_b32_e32 v203, 0xff800000, v203, vcc_lo
    dd 0xD446006A, 0x00010707   ; v_cmp_ge_i32_e64 vcc_lo, v7, 3
    dd 0x039796FF, 0xFF800000   ; v_cndmask_b32_e32 v203, 0xff800000, v203, vcc_lo
    dd 0xD443006A, 0x00010906   ; v_cmp_le_i32_e64 vcc_lo, v6, 4
    dd 0x039998FF, 0xFF800000   ; v_cndmask_b32_e32 v204, 0xff800000, v204, vcc_lo
    dd 0xD446006A, 0x00010907   ; v_cmp_ge_i32_e64 vcc_lo, v7, 4
    dd 0x039998FF, 0xFF800000   ; v_cndmask_b32_e32 v204, 0xff800000, v204, vcc_lo
    dd 0xD443006A, 0x00010B06   ; v_cmp_le_i32_e64 vcc_lo, v6, 5
    dd 0x039B9AFF, 0xFF800000   ; v_cndmask_b32_e32 v205, 0xff800000, v205, vcc_lo
    dd 0xD446006A, 0x00010B07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 5
    dd 0x039B9AFF, 0xFF800000   ; v_cndmask_b32_e32 v205, 0xff800000, v205, vcc_lo
    dd 0xD443006A, 0x00010D06   ; v_cmp_le_i32_e64 vcc_lo, v6, 6
    dd 0x039D9CFF, 0xFF800000   ; v_cndmask_b32_e32 v206, 0xff800000, v206, vcc_lo
    dd 0xD446006A, 0x00010D07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 6
    dd 0x039D9CFF, 0xFF800000   ; v_cndmask_b32_e32 v206, 0xff800000, v206, vcc_lo
    dd 0xD443006A, 0x00010F06   ; v_cmp_le_i32_e64 vcc_lo, v6, 7
    dd 0x039F9EFF, 0xFF800000   ; v_cndmask_b32_e32 v207, 0xff800000, v207, vcc_lo
    dd 0xD446006A, 0x00010F07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 7
    dd 0x039F9EFF, 0xFF800000   ; v_cndmask_b32_e32 v207, 0xff800000, v207, vcc_lo
    dd 0xD443006A, 0x00012106   ; v_cmp_le_i32_e64 vcc_lo, v6, 16
    dd 0x03A1A0FF, 0xFF800000   ; v_cndmask_b32_e32 v208, 0xff800000, v208, vcc_lo
    dd 0xD446006A, 0x00012107   ; v_cmp_ge_i32_e64 vcc_lo, v7, 16
    dd 0x03A1A0FF, 0xFF800000   ; v_cndmask_b32_e32 v208, 0xff800000, v208, vcc_lo
    dd 0xD443006A, 0x00012306   ; v_cmp_le_i32_e64 vcc_lo, v6, 17
    dd 0x03A3A2FF, 0xFF800000   ; v_cndmask_b32_e32 v209, 0xff800000, v209, vcc_lo
    dd 0xD446006A, 0x00012307   ; v_cmp_ge_i32_e64 vcc_lo, v7, 17
    dd 0x03A3A2FF, 0xFF800000   ; v_cndmask_b32_e32 v209, 0xff800000, v209, vcc_lo
    dd 0xD443006A, 0x00012506   ; v_cmp_le_i32_e64 vcc_lo, v6, 18
    dd 0x03A5A4FF, 0xFF800000   ; v_cndmask_b32_e32 v210, 0xff800000, v210, vcc_lo
    dd 0xD446006A, 0x00012507   ; v_cmp_ge_i32_e64 vcc_lo, v7, 18
    dd 0x03A5A4FF, 0xFF800000   ; v_cndmask_b32_e32 v210, 0xff800000, v210, vcc_lo
    dd 0xD443006A, 0x00012706   ; v_cmp_le_i32_e64 vcc_lo, v6, 19
    dd 0x03A7A6FF, 0xFF800000   ; v_cndmask_b32_e32 v211, 0xff800000, v211, vcc_lo
    dd 0xD446006A, 0x00012707   ; v_cmp_ge_i32_e64 vcc_lo, v7, 19
    dd 0x03A7A6FF, 0xFF800000   ; v_cndmask_b32_e32 v211, 0xff800000, v211, vcc_lo
    dd 0xD443006A, 0x00012906   ; v_cmp_le_i32_e64 vcc_lo, v6, 20
    dd 0x03A9A8FF, 0xFF800000   ; v_cndmask_b32_e32 v212, 0xff800000, v212, vcc_lo
    dd 0xD446006A, 0x00012907   ; v_cmp_ge_i32_e64 vcc_lo, v7, 20
    dd 0x03A9A8FF, 0xFF800000   ; v_cndmask_b32_e32 v212, 0xff800000, v212, vcc_lo
    dd 0xD443006A, 0x00012B06   ; v_cmp_le_i32_e64 vcc_lo, v6, 21
    dd 0x03ABAAFF, 0xFF800000   ; v_cndmask_b32_e32 v213, 0xff800000, v213, vcc_lo
    dd 0xD446006A, 0x00012B07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 21
    dd 0x03ABAAFF, 0xFF800000   ; v_cndmask_b32_e32 v213, 0xff800000, v213, vcc_lo
    dd 0xD443006A, 0x00012D06   ; v_cmp_le_i32_e64 vcc_lo, v6, 22
    dd 0x03ADACFF, 0xFF800000   ; v_cndmask_b32_e32 v214, 0xff800000, v214, vcc_lo
    dd 0xD446006A, 0x00012D07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 22
    dd 0x03ADACFF, 0xFF800000   ; v_cndmask_b32_e32 v214, 0xff800000, v214, vcc_lo
    dd 0xD443006A, 0x00012F06   ; v_cmp_le_i32_e64 vcc_lo, v6, 23
    dd 0x03AFAEFF, 0xFF800000   ; v_cndmask_b32_e32 v215, 0xff800000, v215, vcc_lo
    dd 0xD446006A, 0x00012F07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 23
    dd 0x03AFAEFF, 0xFF800000   ; v_cndmask_b32_e32 v215, 0xff800000, v215, vcc_lo
    dd 0xD443006A, 0x00014106   ; v_cmp_le_i32_e64 vcc_lo, v6, 32
    dd 0x03B1B0FF, 0xFF800000   ; v_cndmask_b32_e32 v216, 0xff800000, v216, vcc_lo
    dd 0xD446006A, 0x00014107   ; v_cmp_ge_i32_e64 vcc_lo, v7, 32
    dd 0x03B1B0FF, 0xFF800000   ; v_cndmask_b32_e32 v216, 0xff800000, v216, vcc_lo
    dd 0xD443006A, 0x00014306   ; v_cmp_le_i32_e64 vcc_lo, v6, 33
    dd 0x03B3B2FF, 0xFF800000   ; v_cndmask_b32_e32 v217, 0xff800000, v217, vcc_lo
    dd 0xD446006A, 0x00014307   ; v_cmp_ge_i32_e64 vcc_lo, v7, 33
    dd 0x03B3B2FF, 0xFF800000   ; v_cndmask_b32_e32 v217, 0xff800000, v217, vcc_lo
    dd 0xD443006A, 0x00014506   ; v_cmp_le_i32_e64 vcc_lo, v6, 34
    dd 0x03B5B4FF, 0xFF800000   ; v_cndmask_b32_e32 v218, 0xff800000, v218, vcc_lo
    dd 0xD446006A, 0x00014507   ; v_cmp_ge_i32_e64 vcc_lo, v7, 34
    dd 0x03B5B4FF, 0xFF800000   ; v_cndmask_b32_e32 v218, 0xff800000, v218, vcc_lo
    dd 0xD443006A, 0x00014706   ; v_cmp_le_i32_e64 vcc_lo, v6, 35
    dd 0x03B7B6FF, 0xFF800000   ; v_cndmask_b32_e32 v219, 0xff800000, v219, vcc_lo
    dd 0xD446006A, 0x00014707   ; v_cmp_ge_i32_e64 vcc_lo, v7, 35
    dd 0x03B7B6FF, 0xFF800000   ; v_cndmask_b32_e32 v219, 0xff800000, v219, vcc_lo
    dd 0xD443006A, 0x00014906   ; v_cmp_le_i32_e64 vcc_lo, v6, 36
    dd 0x03B9B8FF, 0xFF800000   ; v_cndmask_b32_e32 v220, 0xff800000, v220, vcc_lo
    dd 0xD446006A, 0x00014907   ; v_cmp_ge_i32_e64 vcc_lo, v7, 36
    dd 0x03B9B8FF, 0xFF800000   ; v_cndmask_b32_e32 v220, 0xff800000, v220, vcc_lo
    dd 0xD443006A, 0x00014B06   ; v_cmp_le_i32_e64 vcc_lo, v6, 37
    dd 0x03BBBAFF, 0xFF800000   ; v_cndmask_b32_e32 v221, 0xff800000, v221, vcc_lo
    dd 0xD446006A, 0x00014B07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 37
    dd 0x03BBBAFF, 0xFF800000   ; v_cndmask_b32_e32 v221, 0xff800000, v221, vcc_lo
    dd 0xD443006A, 0x00014D06   ; v_cmp_le_i32_e64 vcc_lo, v6, 38
    dd 0x03BDBCFF, 0xFF800000   ; v_cndmask_b32_e32 v222, 0xff800000, v222, vcc_lo
    dd 0xD446006A, 0x00014D07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 38
    dd 0x03BDBCFF, 0xFF800000   ; v_cndmask_b32_e32 v222, 0xff800000, v222, vcc_lo
    dd 0xD443006A, 0x00014F06   ; v_cmp_le_i32_e64 vcc_lo, v6, 39
    dd 0x03BFBEFF, 0xFF800000   ; v_cndmask_b32_e32 v223, 0xff800000, v223, vcc_lo
    dd 0xD446006A, 0x00014F07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 39
    dd 0x03BFBEFF, 0xFF800000   ; v_cndmask_b32_e32 v223, 0xff800000, v223, vcc_lo
    dd 0xD443006A, 0x00016106   ; v_cmp_le_i32_e64 vcc_lo, v6, 48
    dd 0x03C1C0FF, 0xFF800000   ; v_cndmask_b32_e32 v224, 0xff800000, v224, vcc_lo
    dd 0xD446006A, 0x00016107   ; v_cmp_ge_i32_e64 vcc_lo, v7, 48
    dd 0x03C1C0FF, 0xFF800000   ; v_cndmask_b32_e32 v224, 0xff800000, v224, vcc_lo
    dd 0xD443006A, 0x00016306   ; v_cmp_le_i32_e64 vcc_lo, v6, 49
    dd 0x03C3C2FF, 0xFF800000   ; v_cndmask_b32_e32 v225, 0xff800000, v225, vcc_lo
    dd 0xD446006A, 0x00016307   ; v_cmp_ge_i32_e64 vcc_lo, v7, 49
    dd 0x03C3C2FF, 0xFF800000   ; v_cndmask_b32_e32 v225, 0xff800000, v225, vcc_lo
    dd 0xD443006A, 0x00016506   ; v_cmp_le_i32_e64 vcc_lo, v6, 50
    dd 0x03C5C4FF, 0xFF800000   ; v_cndmask_b32_e32 v226, 0xff800000, v226, vcc_lo
    dd 0xD446006A, 0x00016507   ; v_cmp_ge_i32_e64 vcc_lo, v7, 50
    dd 0x03C5C4FF, 0xFF800000   ; v_cndmask_b32_e32 v226, 0xff800000, v226, vcc_lo
    dd 0xD443006A, 0x00016706   ; v_cmp_le_i32_e64 vcc_lo, v6, 51
    dd 0x03C7C6FF, 0xFF800000   ; v_cndmask_b32_e32 v227, 0xff800000, v227, vcc_lo
    dd 0xD446006A, 0x00016707   ; v_cmp_ge_i32_e64 vcc_lo, v7, 51
    dd 0x03C7C6FF, 0xFF800000   ; v_cndmask_b32_e32 v227, 0xff800000, v227, vcc_lo
    dd 0xD443006A, 0x00016906   ; v_cmp_le_i32_e64 vcc_lo, v6, 52
    dd 0x03C9C8FF, 0xFF800000   ; v_cndmask_b32_e32 v228, 0xff800000, v228, vcc_lo
    dd 0xD446006A, 0x00016907   ; v_cmp_ge_i32_e64 vcc_lo, v7, 52
    dd 0x03C9C8FF, 0xFF800000   ; v_cndmask_b32_e32 v228, 0xff800000, v228, vcc_lo
    dd 0xD443006A, 0x00016B06   ; v_cmp_le_i32_e64 vcc_lo, v6, 53
    dd 0x03CBCAFF, 0xFF800000   ; v_cndmask_b32_e32 v229, 0xff800000, v229, vcc_lo
    dd 0xD446006A, 0x00016B07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 53
    dd 0x03CBCAFF, 0xFF800000   ; v_cndmask_b32_e32 v229, 0xff800000, v229, vcc_lo
    dd 0xD443006A, 0x00016D06   ; v_cmp_le_i32_e64 vcc_lo, v6, 54
    dd 0x03CDCCFF, 0xFF800000   ; v_cndmask_b32_e32 v230, 0xff800000, v230, vcc_lo
    dd 0xD446006A, 0x00016D07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 54
    dd 0x03CDCCFF, 0xFF800000   ; v_cndmask_b32_e32 v230, 0xff800000, v230, vcc_lo
    dd 0xD443006A, 0x00016F06   ; v_cmp_le_i32_e64 vcc_lo, v6, 55
    dd 0x03CFCEFF, 0xFF800000   ; v_cndmask_b32_e32 v231, 0xff800000, v231, vcc_lo
    dd 0xD446006A, 0x00016F07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 55
    dd 0x03CFCEFF, 0xFF800000   ; v_cndmask_b32_e32 v231, 0xff800000, v231, vcc_lo
    dd 0xBF860055   ; s_set_vgpr_msb 0x55
    dd 0x805F8403   ; s_add_co_u32 s95, s3, 4
    dd 0x80DA2E06   ; s_sub_co_u32 s90, s6, s46
    dd 0x805A5F5A   ; s_add_co_u32 s90, s90, s95
    dd 0x81DB445A   ; s_sub_co_i32 s91, s90, s68
    dd 0x8A5B805B   ; s_max_i32 s91, s91, 0
    dd 0x855B865B   ; s_lshr_b32 s91, s91, 6
    dd 0xBF06812E   ; s_cmp_eq_u32 s46, 1
    dd 0x98468180   ; s_cselect_b32 s70, 0, 1
    dd 0x805C465A   ; s_add_co_u32 s92, s90, s70
    dd 0x855C865C   ; s_lshr_b32 s92, s92, 6
    dd 0x805C815C   ; s_add_co_u32 s92, s92, 1
    dd 0x8ADD3A5B   ; s_max_u32 s93, s91, s58
    dd 0x89DE3D5C   ; s_min_u32 s94, s92, s61
    dd 0x8ADE5D5E   ; s_max_u32 s94, s94, s93
    dd 0x80D02E06   ; s_sub_co_u32 s80, s6, s46
    dd 0x80500350   ; s_add_co_u32 s80, s80, s3
    dd 0x80508450   ; s_add_co_u32 s80, s80, 4
    dd 0x81CF4450   ; s_sub_co_i32 s79, s80, s68
    dd 0x8A4F804F   ; s_max_i32 s79, s79, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A4F474F   ; s_max_i32 s79, s79, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89504750   ; s_min_i32 s80, s80, s71
    dd 0x80C92E06   ; s_sub_co_u32 s73, s6, s46
    dd 0x80490349   ; s_add_co_u32 s73, s73, s3
    dd 0x80498549   ; s_add_co_u32 s73, s73, 5
    dd 0x81C84449   ; s_sub_co_i32 s72, s73, s68
    dd 0x8A488048   ; s_max_i32 s72, s72, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A484748   ; s_max_i32 s72, s72, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89494749   ; s_min_i32 s73, s73, s71
    dd 0x8446864E   ; s_lshl_b32 s70, s78, 6
    dd 0x81CF464F   ; s_sub_co_i32 s79, s79, s70
    dd 0x81D04650   ; s_sub_co_i32 s80, s80, s70
    dd 0x81C84648   ; s_sub_co_i32 s72, s72, s70
    dd 0x81C94649   ; s_sub_co_i32 s73, s73, s70
    dd 0xBEEA00FF, 0xFF00FF00   ; s_mov_b32 vcc_lo, 0xff00ff00
    dd 0x7E0C0248   ; v_mov_b32_e32 v6 /*v262*/, s72
    dd 0x020C0C4F   ; v_cndmask_b32_e32 v6 /*v262*/, s79, v6 /*v262*/, vcc_lo
    dd 0x7E0E0249   ; v_mov_b32_e32 v7 /*v263*/, s73
    dd 0x020E0E50   ; v_cndmask_b32_e32 v7 /*v263*/, s80, v7 /*v263*/, vcc_lo
    dd 0xD7250006, 0x00020706   ; v_sub_nc_i32 v6 /*v262*/, v6 /*v262*/, v3 /*v259*/
    dd 0xD7250007, 0x00020707   ; v_sub_nc_i32 v7 /*v263*/, v7 /*v263*/, v3 /*v259*/
    dd 0xD443006A, 0x00010106   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 0
    dd 0x029090FF, 0xFF800000   ; v_cndmask_b32_e32 v72 /*v328*/, 0xff800000, v72 /*v328*/, vcc_lo
    dd 0xD446006A, 0x00010107   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 0
    dd 0x029090FF, 0xFF800000   ; v_cndmask_b32_e32 v72 /*v328*/, 0xff800000, v72 /*v328*/, vcc_lo
    dd 0xD443006A, 0x00010306   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 1
    dd 0x029292FF, 0xFF800000   ; v_cndmask_b32_e32 v73 /*v329*/, 0xff800000, v73 /*v329*/, vcc_lo
    dd 0xD446006A, 0x00010307   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 1
    dd 0x029292FF, 0xFF800000   ; v_cndmask_b32_e32 v73 /*v329*/, 0xff800000, v73 /*v329*/, vcc_lo
    dd 0xD443006A, 0x00010506   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 2
    dd 0x029494FF, 0xFF800000   ; v_cndmask_b32_e32 v74 /*v330*/, 0xff800000, v74 /*v330*/, vcc_lo
    dd 0xD446006A, 0x00010507   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 2
    dd 0x029494FF, 0xFF800000   ; v_cndmask_b32_e32 v74 /*v330*/, 0xff800000, v74 /*v330*/, vcc_lo
    dd 0xD443006A, 0x00010706   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 3
    dd 0x029696FF, 0xFF800000   ; v_cndmask_b32_e32 v75 /*v331*/, 0xff800000, v75 /*v331*/, vcc_lo
    dd 0xD446006A, 0x00010707   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 3
    dd 0x029696FF, 0xFF800000   ; v_cndmask_b32_e32 v75 /*v331*/, 0xff800000, v75 /*v331*/, vcc_lo
    dd 0xD443006A, 0x00010906   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 4
    dd 0x029898FF, 0xFF800000   ; v_cndmask_b32_e32 v76 /*v332*/, 0xff800000, v76 /*v332*/, vcc_lo
    dd 0xD446006A, 0x00010907   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 4
    dd 0x029898FF, 0xFF800000   ; v_cndmask_b32_e32 v76 /*v332*/, 0xff800000, v76 /*v332*/, vcc_lo
    dd 0xD443006A, 0x00010B06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 5
    dd 0x029A9AFF, 0xFF800000   ; v_cndmask_b32_e32 v77 /*v333*/, 0xff800000, v77 /*v333*/, vcc_lo
    dd 0xD446006A, 0x00010B07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 5
    dd 0x029A9AFF, 0xFF800000   ; v_cndmask_b32_e32 v77 /*v333*/, 0xff800000, v77 /*v333*/, vcc_lo
    dd 0xD443006A, 0x00010D06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 6
    dd 0x029C9CFF, 0xFF800000   ; v_cndmask_b32_e32 v78 /*v334*/, 0xff800000, v78 /*v334*/, vcc_lo
    dd 0xD446006A, 0x00010D07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 6
    dd 0x029C9CFF, 0xFF800000   ; v_cndmask_b32_e32 v78 /*v334*/, 0xff800000, v78 /*v334*/, vcc_lo
    dd 0xD443006A, 0x00010F06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 7
    dd 0x029E9EFF, 0xFF800000   ; v_cndmask_b32_e32 v79 /*v335*/, 0xff800000, v79 /*v335*/, vcc_lo
    dd 0xD446006A, 0x00010F07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 7
    dd 0x029E9EFF, 0xFF800000   ; v_cndmask_b32_e32 v79 /*v335*/, 0xff800000, v79 /*v335*/, vcc_lo
    dd 0xD443006A, 0x00012106   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 16
    dd 0x02A0A0FF, 0xFF800000   ; v_cndmask_b32_e32 v80 /*v336*/, 0xff800000, v80 /*v336*/, vcc_lo
    dd 0xD446006A, 0x00012107   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 16
    dd 0x02A0A0FF, 0xFF800000   ; v_cndmask_b32_e32 v80 /*v336*/, 0xff800000, v80 /*v336*/, vcc_lo
    dd 0xD443006A, 0x00012306   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 17
    dd 0x02A2A2FF, 0xFF800000   ; v_cndmask_b32_e32 v81 /*v337*/, 0xff800000, v81 /*v337*/, vcc_lo
    dd 0xD446006A, 0x00012307   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 17
    dd 0x02A2A2FF, 0xFF800000   ; v_cndmask_b32_e32 v81 /*v337*/, 0xff800000, v81 /*v337*/, vcc_lo
    dd 0xD443006A, 0x00012506   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 18
    dd 0x02A4A4FF, 0xFF800000   ; v_cndmask_b32_e32 v82 /*v338*/, 0xff800000, v82 /*v338*/, vcc_lo
    dd 0xD446006A, 0x00012507   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 18
    dd 0x02A4A4FF, 0xFF800000   ; v_cndmask_b32_e32 v82 /*v338*/, 0xff800000, v82 /*v338*/, vcc_lo
    dd 0xD443006A, 0x00012706   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 19
    dd 0x02A6A6FF, 0xFF800000   ; v_cndmask_b32_e32 v83 /*v339*/, 0xff800000, v83 /*v339*/, vcc_lo
    dd 0xD446006A, 0x00012707   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 19
    dd 0x02A6A6FF, 0xFF800000   ; v_cndmask_b32_e32 v83 /*v339*/, 0xff800000, v83 /*v339*/, vcc_lo
    dd 0xD443006A, 0x00012906   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 20
    dd 0x02A8A8FF, 0xFF800000   ; v_cndmask_b32_e32 v84 /*v340*/, 0xff800000, v84 /*v340*/, vcc_lo
    dd 0xD446006A, 0x00012907   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 20
    dd 0x02A8A8FF, 0xFF800000   ; v_cndmask_b32_e32 v84 /*v340*/, 0xff800000, v84 /*v340*/, vcc_lo
    dd 0xD443006A, 0x00012B06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 21
    dd 0x02AAAAFF, 0xFF800000   ; v_cndmask_b32_e32 v85 /*v341*/, 0xff800000, v85 /*v341*/, vcc_lo
    dd 0xD446006A, 0x00012B07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 21
    dd 0x02AAAAFF, 0xFF800000   ; v_cndmask_b32_e32 v85 /*v341*/, 0xff800000, v85 /*v341*/, vcc_lo
    dd 0xD443006A, 0x00012D06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 22
    dd 0x02ACACFF, 0xFF800000   ; v_cndmask_b32_e32 v86 /*v342*/, 0xff800000, v86 /*v342*/, vcc_lo
    dd 0xD446006A, 0x00012D07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 22
    dd 0x02ACACFF, 0xFF800000   ; v_cndmask_b32_e32 v86 /*v342*/, 0xff800000, v86 /*v342*/, vcc_lo
    dd 0xD443006A, 0x00012F06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 23
    dd 0x02AEAEFF, 0xFF800000   ; v_cndmask_b32_e32 v87 /*v343*/, 0xff800000, v87 /*v343*/, vcc_lo
    dd 0xD446006A, 0x00012F07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 23
    dd 0x02AEAEFF, 0xFF800000   ; v_cndmask_b32_e32 v87 /*v343*/, 0xff800000, v87 /*v343*/, vcc_lo
    dd 0xD443006A, 0x00014106   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 32
    dd 0x02B0B0FF, 0xFF800000   ; v_cndmask_b32_e32 v88 /*v344*/, 0xff800000, v88 /*v344*/, vcc_lo
    dd 0xD446006A, 0x00014107   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 32
    dd 0x02B0B0FF, 0xFF800000   ; v_cndmask_b32_e32 v88 /*v344*/, 0xff800000, v88 /*v344*/, vcc_lo
    dd 0xD443006A, 0x00014306   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 33
    dd 0x02B2B2FF, 0xFF800000   ; v_cndmask_b32_e32 v89 /*v345*/, 0xff800000, v89 /*v345*/, vcc_lo
    dd 0xD446006A, 0x00014307   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 33
    dd 0x02B2B2FF, 0xFF800000   ; v_cndmask_b32_e32 v89 /*v345*/, 0xff800000, v89 /*v345*/, vcc_lo
    dd 0xD443006A, 0x00014506   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 34
    dd 0x02B4B4FF, 0xFF800000   ; v_cndmask_b32_e32 v90 /*v346*/, 0xff800000, v90 /*v346*/, vcc_lo
    dd 0xD446006A, 0x00014507   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 34
    dd 0x02B4B4FF, 0xFF800000   ; v_cndmask_b32_e32 v90 /*v346*/, 0xff800000, v90 /*v346*/, vcc_lo
    dd 0xD443006A, 0x00014706   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 35
    dd 0x02B6B6FF, 0xFF800000   ; v_cndmask_b32_e32 v91 /*v347*/, 0xff800000, v91 /*v347*/, vcc_lo
    dd 0xD446006A, 0x00014707   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 35
    dd 0x02B6B6FF, 0xFF800000   ; v_cndmask_b32_e32 v91 /*v347*/, 0xff800000, v91 /*v347*/, vcc_lo
    dd 0xD443006A, 0x00014906   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 36
    dd 0x02B8B8FF, 0xFF800000   ; v_cndmask_b32_e32 v92 /*v348*/, 0xff800000, v92 /*v348*/, vcc_lo
    dd 0xD446006A, 0x00014907   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 36
    dd 0x02B8B8FF, 0xFF800000   ; v_cndmask_b32_e32 v92 /*v348*/, 0xff800000, v92 /*v348*/, vcc_lo
    dd 0xD443006A, 0x00014B06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 37
    dd 0x02BABAFF, 0xFF800000   ; v_cndmask_b32_e32 v93 /*v349*/, 0xff800000, v93 /*v349*/, vcc_lo
    dd 0xD446006A, 0x00014B07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 37
    dd 0x02BABAFF, 0xFF800000   ; v_cndmask_b32_e32 v93 /*v349*/, 0xff800000, v93 /*v349*/, vcc_lo
    dd 0xD443006A, 0x00014D06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 38
    dd 0x02BCBCFF, 0xFF800000   ; v_cndmask_b32_e32 v94 /*v350*/, 0xff800000, v94 /*v350*/, vcc_lo
    dd 0xD446006A, 0x00014D07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 38
    dd 0x02BCBCFF, 0xFF800000   ; v_cndmask_b32_e32 v94 /*v350*/, 0xff800000, v94 /*v350*/, vcc_lo
    dd 0xD443006A, 0x00014F06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 39
    dd 0x02BEBEFF, 0xFF800000   ; v_cndmask_b32_e32 v95 /*v351*/, 0xff800000, v95 /*v351*/, vcc_lo
    dd 0xD446006A, 0x00014F07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 39
    dd 0x02BEBEFF, 0xFF800000   ; v_cndmask_b32_e32 v95 /*v351*/, 0xff800000, v95 /*v351*/, vcc_lo
    dd 0xD443006A, 0x00016106   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 48
    dd 0x02C0C0FF, 0xFF800000   ; v_cndmask_b32_e32 v96 /*v352*/, 0xff800000, v96 /*v352*/, vcc_lo
    dd 0xD446006A, 0x00016107   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 48
    dd 0x02C0C0FF, 0xFF800000   ; v_cndmask_b32_e32 v96 /*v352*/, 0xff800000, v96 /*v352*/, vcc_lo
    dd 0xD443006A, 0x00016306   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 49
    dd 0x02C2C2FF, 0xFF800000   ; v_cndmask_b32_e32 v97 /*v353*/, 0xff800000, v97 /*v353*/, vcc_lo
    dd 0xD446006A, 0x00016307   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 49
    dd 0x02C2C2FF, 0xFF800000   ; v_cndmask_b32_e32 v97 /*v353*/, 0xff800000, v97 /*v353*/, vcc_lo
    dd 0xD443006A, 0x00016506   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 50
    dd 0x02C4C4FF, 0xFF800000   ; v_cndmask_b32_e32 v98 /*v354*/, 0xff800000, v98 /*v354*/, vcc_lo
    dd 0xD446006A, 0x00016507   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 50
    dd 0x02C4C4FF, 0xFF800000   ; v_cndmask_b32_e32 v98 /*v354*/, 0xff800000, v98 /*v354*/, vcc_lo
    dd 0xD443006A, 0x00016706   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 51
    dd 0x02C6C6FF, 0xFF800000   ; v_cndmask_b32_e32 v99 /*v355*/, 0xff800000, v99 /*v355*/, vcc_lo
    dd 0xD446006A, 0x00016707   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 51
    dd 0x02C6C6FF, 0xFF800000   ; v_cndmask_b32_e32 v99 /*v355*/, 0xff800000, v99 /*v355*/, vcc_lo
    dd 0xD443006A, 0x00016906   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 52
    dd 0x02C8C8FF, 0xFF800000   ; v_cndmask_b32_e32 v100 /*v356*/, 0xff800000, v100 /*v356*/, vcc_lo
    dd 0xD446006A, 0x00016907   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 52
    dd 0x02C8C8FF, 0xFF800000   ; v_cndmask_b32_e32 v100 /*v356*/, 0xff800000, v100 /*v356*/, vcc_lo
    dd 0xD443006A, 0x00016B06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 53
    dd 0x02CACAFF, 0xFF800000   ; v_cndmask_b32_e32 v101 /*v357*/, 0xff800000, v101 /*v357*/, vcc_lo
    dd 0xD446006A, 0x00016B07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 53
    dd 0x02CACAFF, 0xFF800000   ; v_cndmask_b32_e32 v101 /*v357*/, 0xff800000, v101 /*v357*/, vcc_lo
    dd 0xD443006A, 0x00016D06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 54
    dd 0x02CCCCFF, 0xFF800000   ; v_cndmask_b32_e32 v102 /*v358*/, 0xff800000, v102 /*v358*/, vcc_lo
    dd 0xD446006A, 0x00016D07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 54
    dd 0x02CCCCFF, 0xFF800000   ; v_cndmask_b32_e32 v102 /*v358*/, 0xff800000, v102 /*v358*/, vcc_lo
    dd 0xD443006A, 0x00016F06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 55
    dd 0x02CECEFF, 0xFF800000   ; v_cndmask_b32_e32 v103 /*v359*/, 0xff800000, v103 /*v359*/, vcc_lo
    dd 0xD446006A, 0x00016F07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 55
    dd 0x02CECEFF, 0xFF800000   ; v_cndmask_b32_e32 v103 /*v359*/, 0xff800000, v103 /*v359*/, vcc_lo
    dd 0x805F8603   ; s_add_co_u32 s95, s3, 6
    dd 0x80DA2E06   ; s_sub_co_u32 s90, s6, s46
    dd 0x805A5F5A   ; s_add_co_u32 s90, s90, s95
    dd 0x81DB445A   ; s_sub_co_i32 s91, s90, s68
    dd 0x8A5B805B   ; s_max_i32 s91, s91, 0
    dd 0x855B865B   ; s_lshr_b32 s91, s91, 6
    dd 0xBF06812E   ; s_cmp_eq_u32 s46, 1
    dd 0x98468180   ; s_cselect_b32 s70, 0, 1
    dd 0x805C465A   ; s_add_co_u32 s92, s90, s70
    dd 0x855C865C   ; s_lshr_b32 s92, s92, 6
    dd 0x805C815C   ; s_add_co_u32 s92, s92, 1
    dd 0x8ADD3A5B   ; s_max_u32 s93, s91, s58
    dd 0x89DE3D5C   ; s_min_u32 s94, s92, s61
    dd 0x8ADE5D5E   ; s_max_u32 s94, s94, s93
    dd 0x80D02E06   ; s_sub_co_u32 s80, s6, s46
    dd 0x80500350   ; s_add_co_u32 s80, s80, s3
    dd 0x80508650   ; s_add_co_u32 s80, s80, 6
    dd 0x81CF4450   ; s_sub_co_i32 s79, s80, s68
    dd 0x8A4F804F   ; s_max_i32 s79, s79, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A4F474F   ; s_max_i32 s79, s79, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89504750   ; s_min_i32 s80, s80, s71
    dd 0x80C92E06   ; s_sub_co_u32 s73, s6, s46
    dd 0x80490349   ; s_add_co_u32 s73, s73, s3
    dd 0x80498749   ; s_add_co_u32 s73, s73, 7
    dd 0x81C84449   ; s_sub_co_i32 s72, s73, s68
    dd 0x8A488048   ; s_max_i32 s72, s72, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A484748   ; s_max_i32 s72, s72, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89494749   ; s_min_i32 s73, s73, s71
    dd 0x8446864E   ; s_lshl_b32 s70, s78, 6
    dd 0x81CF464F   ; s_sub_co_i32 s79, s79, s70
    dd 0x81D04650   ; s_sub_co_i32 s80, s80, s70
    dd 0x81C84648   ; s_sub_co_i32 s72, s72, s70
    dd 0x81C94649   ; s_sub_co_i32 s73, s73, s70
    dd 0xBEEA00FF, 0xFF00FF00   ; s_mov_b32 vcc_lo, 0xff00ff00
    dd 0x7E0C0248   ; v_mov_b32_e32 v6 /*v262*/, s72
    dd 0x020C0C4F   ; v_cndmask_b32_e32 v6 /*v262*/, s79, v6 /*v262*/, vcc_lo
    dd 0x7E0E0249   ; v_mov_b32_e32 v7 /*v263*/, s73
    dd 0x020E0E50   ; v_cndmask_b32_e32 v7 /*v263*/, s80, v7 /*v263*/, vcc_lo
    dd 0xD7250006, 0x00020706   ; v_sub_nc_i32 v6 /*v262*/, v6 /*v262*/, v3 /*v259*/
    dd 0xD7250007, 0x00020707   ; v_sub_nc_i32 v7 /*v263*/, v7 /*v263*/, v3 /*v259*/
    dd 0xD443006A, 0x00010106   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 0
    dd 0x039190FF, 0xFF800000   ; v_cndmask_b32_e32 v200 /*v456*/, 0xff800000, v200 /*v456*/, vcc_lo
    dd 0xD446006A, 0x00010107   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 0
    dd 0x039190FF, 0xFF800000   ; v_cndmask_b32_e32 v200 /*v456*/, 0xff800000, v200 /*v456*/, vcc_lo
    dd 0xD443006A, 0x00010306   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 1
    dd 0x039392FF, 0xFF800000   ; v_cndmask_b32_e32 v201 /*v457*/, 0xff800000, v201 /*v457*/, vcc_lo
    dd 0xD446006A, 0x00010307   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 1
    dd 0x039392FF, 0xFF800000   ; v_cndmask_b32_e32 v201 /*v457*/, 0xff800000, v201 /*v457*/, vcc_lo
    dd 0xD443006A, 0x00010506   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 2
    dd 0x039594FF, 0xFF800000   ; v_cndmask_b32_e32 v202 /*v458*/, 0xff800000, v202 /*v458*/, vcc_lo
    dd 0xD446006A, 0x00010507   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 2
    dd 0x039594FF, 0xFF800000   ; v_cndmask_b32_e32 v202 /*v458*/, 0xff800000, v202 /*v458*/, vcc_lo
    dd 0xD443006A, 0x00010706   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 3
    dd 0x039796FF, 0xFF800000   ; v_cndmask_b32_e32 v203 /*v459*/, 0xff800000, v203 /*v459*/, vcc_lo
    dd 0xD446006A, 0x00010707   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 3
    dd 0x039796FF, 0xFF800000   ; v_cndmask_b32_e32 v203 /*v459*/, 0xff800000, v203 /*v459*/, vcc_lo
    dd 0xD443006A, 0x00010906   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 4
    dd 0x039998FF, 0xFF800000   ; v_cndmask_b32_e32 v204 /*v460*/, 0xff800000, v204 /*v460*/, vcc_lo
    dd 0xD446006A, 0x00010907   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 4
    dd 0x039998FF, 0xFF800000   ; v_cndmask_b32_e32 v204 /*v460*/, 0xff800000, v204 /*v460*/, vcc_lo
    dd 0xD443006A, 0x00010B06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 5
    dd 0x039B9AFF, 0xFF800000   ; v_cndmask_b32_e32 v205 /*v461*/, 0xff800000, v205 /*v461*/, vcc_lo
    dd 0xD446006A, 0x00010B07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 5
    dd 0x039B9AFF, 0xFF800000   ; v_cndmask_b32_e32 v205 /*v461*/, 0xff800000, v205 /*v461*/, vcc_lo
    dd 0xD443006A, 0x00010D06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 6
    dd 0x039D9CFF, 0xFF800000   ; v_cndmask_b32_e32 v206 /*v462*/, 0xff800000, v206 /*v462*/, vcc_lo
    dd 0xD446006A, 0x00010D07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 6
    dd 0x039D9CFF, 0xFF800000   ; v_cndmask_b32_e32 v206 /*v462*/, 0xff800000, v206 /*v462*/, vcc_lo
    dd 0xD443006A, 0x00010F06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 7
    dd 0x039F9EFF, 0xFF800000   ; v_cndmask_b32_e32 v207 /*v463*/, 0xff800000, v207 /*v463*/, vcc_lo
    dd 0xD446006A, 0x00010F07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 7
    dd 0x039F9EFF, 0xFF800000   ; v_cndmask_b32_e32 v207 /*v463*/, 0xff800000, v207 /*v463*/, vcc_lo
    dd 0xD443006A, 0x00012106   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 16
    dd 0x03A1A0FF, 0xFF800000   ; v_cndmask_b32_e32 v208 /*v464*/, 0xff800000, v208 /*v464*/, vcc_lo
    dd 0xD446006A, 0x00012107   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 16
    dd 0x03A1A0FF, 0xFF800000   ; v_cndmask_b32_e32 v208 /*v464*/, 0xff800000, v208 /*v464*/, vcc_lo
    dd 0xD443006A, 0x00012306   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 17
    dd 0x03A3A2FF, 0xFF800000   ; v_cndmask_b32_e32 v209 /*v465*/, 0xff800000, v209 /*v465*/, vcc_lo
    dd 0xD446006A, 0x00012307   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 17
    dd 0x03A3A2FF, 0xFF800000   ; v_cndmask_b32_e32 v209 /*v465*/, 0xff800000, v209 /*v465*/, vcc_lo
    dd 0xD443006A, 0x00012506   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 18
    dd 0x03A5A4FF, 0xFF800000   ; v_cndmask_b32_e32 v210 /*v466*/, 0xff800000, v210 /*v466*/, vcc_lo
    dd 0xD446006A, 0x00012507   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 18
    dd 0x03A5A4FF, 0xFF800000   ; v_cndmask_b32_e32 v210 /*v466*/, 0xff800000, v210 /*v466*/, vcc_lo
    dd 0xD443006A, 0x00012706   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 19
    dd 0x03A7A6FF, 0xFF800000   ; v_cndmask_b32_e32 v211 /*v467*/, 0xff800000, v211 /*v467*/, vcc_lo
    dd 0xD446006A, 0x00012707   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 19
    dd 0x03A7A6FF, 0xFF800000   ; v_cndmask_b32_e32 v211 /*v467*/, 0xff800000, v211 /*v467*/, vcc_lo
    dd 0xD443006A, 0x00012906   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 20
    dd 0x03A9A8FF, 0xFF800000   ; v_cndmask_b32_e32 v212 /*v468*/, 0xff800000, v212 /*v468*/, vcc_lo
    dd 0xD446006A, 0x00012907   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 20
    dd 0x03A9A8FF, 0xFF800000   ; v_cndmask_b32_e32 v212 /*v468*/, 0xff800000, v212 /*v468*/, vcc_lo
    dd 0xD443006A, 0x00012B06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 21
    dd 0x03ABAAFF, 0xFF800000   ; v_cndmask_b32_e32 v213 /*v469*/, 0xff800000, v213 /*v469*/, vcc_lo
    dd 0xD446006A, 0x00012B07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 21
    dd 0x03ABAAFF, 0xFF800000   ; v_cndmask_b32_e32 v213 /*v469*/, 0xff800000, v213 /*v469*/, vcc_lo
    dd 0xD443006A, 0x00012D06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 22
    dd 0x03ADACFF, 0xFF800000   ; v_cndmask_b32_e32 v214 /*v470*/, 0xff800000, v214 /*v470*/, vcc_lo
    dd 0xD446006A, 0x00012D07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 22
    dd 0x03ADACFF, 0xFF800000   ; v_cndmask_b32_e32 v214 /*v470*/, 0xff800000, v214 /*v470*/, vcc_lo
    dd 0xD443006A, 0x00012F06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 23
    dd 0x03AFAEFF, 0xFF800000   ; v_cndmask_b32_e32 v215 /*v471*/, 0xff800000, v215 /*v471*/, vcc_lo
    dd 0xD446006A, 0x00012F07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 23
    dd 0x03AFAEFF, 0xFF800000   ; v_cndmask_b32_e32 v215 /*v471*/, 0xff800000, v215 /*v471*/, vcc_lo
    dd 0xD443006A, 0x00014106   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 32
    dd 0x03B1B0FF, 0xFF800000   ; v_cndmask_b32_e32 v216 /*v472*/, 0xff800000, v216 /*v472*/, vcc_lo
    dd 0xD446006A, 0x00014107   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 32
    dd 0x03B1B0FF, 0xFF800000   ; v_cndmask_b32_e32 v216 /*v472*/, 0xff800000, v216 /*v472*/, vcc_lo
    dd 0xD443006A, 0x00014306   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 33
    dd 0x03B3B2FF, 0xFF800000   ; v_cndmask_b32_e32 v217 /*v473*/, 0xff800000, v217 /*v473*/, vcc_lo
    dd 0xD446006A, 0x00014307   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 33
    dd 0x03B3B2FF, 0xFF800000   ; v_cndmask_b32_e32 v217 /*v473*/, 0xff800000, v217 /*v473*/, vcc_lo
    dd 0xD443006A, 0x00014506   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 34
    dd 0x03B5B4FF, 0xFF800000   ; v_cndmask_b32_e32 v218 /*v474*/, 0xff800000, v218 /*v474*/, vcc_lo
    dd 0xD446006A, 0x00014507   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 34
    dd 0x03B5B4FF, 0xFF800000   ; v_cndmask_b32_e32 v218 /*v474*/, 0xff800000, v218 /*v474*/, vcc_lo
    dd 0xD443006A, 0x00014706   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 35
    dd 0x03B7B6FF, 0xFF800000   ; v_cndmask_b32_e32 v219 /*v475*/, 0xff800000, v219 /*v475*/, vcc_lo
    dd 0xD446006A, 0x00014707   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 35
    dd 0x03B7B6FF, 0xFF800000   ; v_cndmask_b32_e32 v219 /*v475*/, 0xff800000, v219 /*v475*/, vcc_lo
    dd 0xD443006A, 0x00014906   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 36
    dd 0x03B9B8FF, 0xFF800000   ; v_cndmask_b32_e32 v220 /*v476*/, 0xff800000, v220 /*v476*/, vcc_lo
    dd 0xD446006A, 0x00014907   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 36
    dd 0x03B9B8FF, 0xFF800000   ; v_cndmask_b32_e32 v220 /*v476*/, 0xff800000, v220 /*v476*/, vcc_lo
    dd 0xD443006A, 0x00014B06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 37
    dd 0x03BBBAFF, 0xFF800000   ; v_cndmask_b32_e32 v221 /*v477*/, 0xff800000, v221 /*v477*/, vcc_lo
    dd 0xD446006A, 0x00014B07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 37
    dd 0x03BBBAFF, 0xFF800000   ; v_cndmask_b32_e32 v221 /*v477*/, 0xff800000, v221 /*v477*/, vcc_lo
    dd 0xD443006A, 0x00014D06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 38
    dd 0x03BDBCFF, 0xFF800000   ; v_cndmask_b32_e32 v222 /*v478*/, 0xff800000, v222 /*v478*/, vcc_lo
    dd 0xD446006A, 0x00014D07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 38
    dd 0x03BDBCFF, 0xFF800000   ; v_cndmask_b32_e32 v222 /*v478*/, 0xff800000, v222 /*v478*/, vcc_lo
    dd 0xD443006A, 0x00014F06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 39
    dd 0x03BFBEFF, 0xFF800000   ; v_cndmask_b32_e32 v223 /*v479*/, 0xff800000, v223 /*v479*/, vcc_lo
    dd 0xD446006A, 0x00014F07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 39
    dd 0x03BFBEFF, 0xFF800000   ; v_cndmask_b32_e32 v223 /*v479*/, 0xff800000, v223 /*v479*/, vcc_lo
    dd 0xD443006A, 0x00016106   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 48
    dd 0x03C1C0FF, 0xFF800000   ; v_cndmask_b32_e32 v224 /*v480*/, 0xff800000, v224 /*v480*/, vcc_lo
    dd 0xD446006A, 0x00016107   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 48
    dd 0x03C1C0FF, 0xFF800000   ; v_cndmask_b32_e32 v224 /*v480*/, 0xff800000, v224 /*v480*/, vcc_lo
    dd 0xD443006A, 0x00016306   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 49
    dd 0x03C3C2FF, 0xFF800000   ; v_cndmask_b32_e32 v225 /*v481*/, 0xff800000, v225 /*v481*/, vcc_lo
    dd 0xD446006A, 0x00016307   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 49
    dd 0x03C3C2FF, 0xFF800000   ; v_cndmask_b32_e32 v225 /*v481*/, 0xff800000, v225 /*v481*/, vcc_lo
    dd 0xD443006A, 0x00016506   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 50
    dd 0x03C5C4FF, 0xFF800000   ; v_cndmask_b32_e32 v226 /*v482*/, 0xff800000, v226 /*v482*/, vcc_lo
    dd 0xD446006A, 0x00016507   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 50
    dd 0x03C5C4FF, 0xFF800000   ; v_cndmask_b32_e32 v226 /*v482*/, 0xff800000, v226 /*v482*/, vcc_lo
    dd 0xD443006A, 0x00016706   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 51
    dd 0x03C7C6FF, 0xFF800000   ; v_cndmask_b32_e32 v227 /*v483*/, 0xff800000, v227 /*v483*/, vcc_lo
    dd 0xD446006A, 0x00016707   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 51
    dd 0x03C7C6FF, 0xFF800000   ; v_cndmask_b32_e32 v227 /*v483*/, 0xff800000, v227 /*v483*/, vcc_lo
    dd 0xD443006A, 0x00016906   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 52
    dd 0x03C9C8FF, 0xFF800000   ; v_cndmask_b32_e32 v228 /*v484*/, 0xff800000, v228 /*v484*/, vcc_lo
    dd 0xD446006A, 0x00016907   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 52
    dd 0x03C9C8FF, 0xFF800000   ; v_cndmask_b32_e32 v228 /*v484*/, 0xff800000, v228 /*v484*/, vcc_lo
    dd 0xD443006A, 0x00016B06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 53
    dd 0x03CBCAFF, 0xFF800000   ; v_cndmask_b32_e32 v229 /*v485*/, 0xff800000, v229 /*v485*/, vcc_lo
    dd 0xD446006A, 0x00016B07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 53
    dd 0x03CBCAFF, 0xFF800000   ; v_cndmask_b32_e32 v229 /*v485*/, 0xff800000, v229 /*v485*/, vcc_lo
    dd 0xD443006A, 0x00016D06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 54
    dd 0x03CDCCFF, 0xFF800000   ; v_cndmask_b32_e32 v230 /*v486*/, 0xff800000, v230 /*v486*/, vcc_lo
    dd 0xD446006A, 0x00016D07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 54
    dd 0x03CDCCFF, 0xFF800000   ; v_cndmask_b32_e32 v230 /*v486*/, 0xff800000, v230 /*v486*/, vcc_lo
    dd 0xD443006A, 0x00016F06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 55
    dd 0x03CFCEFF, 0xFF800000   ; v_cndmask_b32_e32 v231 /*v487*/, 0xff800000, v231 /*v487*/, vcc_lo
    dd 0xD446006A, 0x00016F07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 55
    dd 0x03CFCEFF, 0xFF800000   ; v_cndmask_b32_e32 v231 /*v487*/, 0xff800000, v231 /*v487*/, vcc_lo
    dd 0xBF860000   ; s_set_vgpr_msb 0
    dd 0xBFA00000 | ((((L_244c - $) - 4) >> 2) & 0xFFFF)   ; s_branch L_244c
L_3fc0:
    dd 0xD62A0010, 0x052A9348   ; v_max3_num_f32 v16, v72, v73, v74
    dd 0xD62A00EE, 0x072B93C8   ; v_max3_num_f32 v238, v200, v201, v202
    dd 0xD62A0011, 0x054AA350   ; v_max3_num_f32 v17, v80, v81, v82
    dd 0xD62A00EF, 0x074BA3D0   ; v_max3_num_f32 v239, v208, v209, v210
    dd 0xD62A0012, 0x056AB358   ; v_max3_num_f32 v18, v88, v89, v90
    dd 0xD62A00F0, 0x076BB3D8   ; v_max3_num_f32 v240, v216, v217, v218
    dd 0xD62A0013, 0x058AC360   ; v_max3_num_f32 v19, v96, v97, v98
    dd 0xD62A00F1, 0x078BC3E0   ; v_max3_num_f32 v241, v224, v225, v226
    dd 0xD62A0010, 0x05329710   ; v_max3_num_f32 v16, v16, v75, v76
    dd 0xD62A00EE, 0x073397EE   ; v_max3_num_f32 v238, v238, v203, v204
    dd 0xD62A0011, 0x0552A711   ; v_max3_num_f32 v17, v17, v83, v84
    dd 0xD62A00EF, 0x0753A7EF   ; v_max3_num_f32 v239, v239, v211, v212
    dd 0xD62A0012, 0x0572B712   ; v_max3_num_f32 v18, v18, v91, v92
    dd 0xD62A00F0, 0x0773B7F0   ; v_max3_num_f32 v240, v240, v219, v220
    dd 0xD62A0013, 0x0592C713   ; v_max3_num_f32 v19, v19, v99, v100
    dd 0xD62A00F1, 0x0793C7F1   ; v_max3_num_f32 v241, v241, v227, v228
    dd 0xD62A0010, 0x053A9B10   ; v_max3_num_f32 v16, v16, v77, v78
    dd 0xD62A00EE, 0x073B9BEE   ; v_max3_num_f32 v238, v238, v205, v206
    dd 0xD62A0011, 0x055AAB11   ; v_max3_num_f32 v17, v17, v85, v86
    dd 0xD62A00EF, 0x075BABEF   ; v_max3_num_f32 v239, v239, v213, v214
    dd 0xD62A0012, 0x057ABB12   ; v_max3_num_f32 v18, v18, v93, v94
    dd 0xD62A00F0, 0x077BBBF0   ; v_max3_num_f32 v240, v240, v221, v222
    dd 0xD62A0013, 0x059ACB13   ; v_max3_num_f32 v19, v19, v101, v102
    dd 0xD62A00F1, 0x079BCBF1   ; v_max3_num_f32 v241, v241, v229, v230
    dd 0xD62A0010, 0x055E9F10   ; v_max3_num_f32 v16, v16, v79, v87
    dd 0xD62A00EE, 0x075F9FEE   ; v_max3_num_f32 v238, v238, v207, v215
    dd 0xD62A0011, 0x059EBF11   ; v_max3_num_f32 v17, v17, v95, v103
    dd 0xD62A00EF, 0x079FBFEF   ; v_max3_num_f32 v239, v239, v223, v231
    dd 0xD62A0012, 0x04222712   ; v_max3_num_f32 v18, v18, v19, v8
    dd 0xD62A00F0, 0x07A3E3F0   ; v_max3_num_f32 v240, v240, v241, v232
    dd 0xD62A0010, 0x044A2310   ; v_max3_num_f32 v16, v16, v17, v18
    dd 0xD62A00EE, 0x07C3DFEE   ; v_max3_num_f32 v238, v238, v239, v240
    dd 0xD65C0011, 0x0154A910   ; v_permlanex16_b32 v17, v16, s84, s85
    dd 0xD65C00EF, 0x0154A9EE   ; v_permlanex16_b32 v239, v238, s84, s85
    dd 0x2C202310   ; v_max_num_f32_e32 v16, v16, v17
    dd 0x2DDDDFEE   ; v_max_num_f32_e32 v238, v238, v239
    dd 0xD6138011, 0x0438C510   ; v_fma_f32 v17, v16, s98, v14 clamp
    dd 0xD61380EF, 0x07B0C5EE   ; v_fma_f32 v239, v238, s98, v236 clamp
    dd 0xD7210011, 0x00022311   ; v_cvt_pk_norm_i16_f32 v17, v17, v17
    dd 0xD72100EF, 0x0003DFEF   ; v_cvt_pk_norm_i16_f32 v239, v239, v239
    dd 0xD4490007, 0x000222FF, 0x5F405F40   ; v_cmp_lt_u32_e64 s7, 0x5f405f40, v17
    dd 0xD4490008, 0x0003DEFF, 0x5F405F40   ; v_cmp_lt_u32_e64 s8, 0x5f405f40, v239
    dd 0xBF88F19F   ; s_wait_alu depctr_va_sdst(0)
    dd 0x8C470807   ; s_or_b32 s71, s7, s8
    dd 0xBFA10000 | ((((L_4508 - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc0 L_4508
    dd 0xBEEA0007   ; s_mov_b32 vcc_lo, s7
    dd 0xD5030010, 0x0002206B   ; v_add_f32_e64 v16, vcc_hi, v16
    dd 0x02202108   ; v_cndmask_b32_e32 v16, v8, v16, vcc_lo
    dd 0x08242108   ; v_sub_f32_e32 v18, v8, v16
    dd 0xD5080012, 0x0002250A   ; v_mul_f32_e64 v18, v10, v18
    dd 0x7E1C4B12   ; v_exp_f32_e32 v14, v18
    dd 0xD508000C, 0x2002210A   ; v_mul_f32_e64 v12, -v10, v16
    dd 0x7E100310   ; v_mov_b32_e32 v8, v16
    dd 0x7E1A030C   ; v_mov_b32_e32 v13, v12
    dd 0x7E1E030E   ; v_mov_b32_e32 v15, v14
    dd 0xBEEA0008   ; s_mov_b32 vcc_lo, s8
    dd 0xD50300EE, 0x0003DC6B   ; v_add_f32_e64 v238, vcc_hi, v238
    dd 0x03DDDDE8   ; v_cndmask_b32_e32 v238, v232, v238, vcc_lo
    dd 0x09E1DDE8   ; v_sub_f32_e32 v240, v232, v238
    dd 0xD50800F0, 0x0003E10A   ; v_mul_f32_e64 v240, v10, v240
    dd 0x7FD84BF0   ; v_exp_f32_e32 v236, v240
    dd 0xD50800EA, 0x2003DD0A   ; v_mul_f32_e64 v234, -v10, v238
    dd 0x7FD003EE   ; v_mov_b32_e32 v232, v238
    dd 0x7FD603EA   ; v_mov_b32_e32 v235, v234
    dd 0x7FDA03EC   ; v_mov_b32_e32 v237, v236
    dd 0xCC280028, 0x18021D28   ; v_pk_mul_f32 v[40:41], v[40:41], v[14:15]
    dd 0xCC2800A8, 0x1803D9A8   ; v_pk_mul_f32 v[168:169], v[168:169], v[236:237]
    dd 0xCC28002A, 0x18021D2A   ; v_pk_mul_f32 v[42:43], v[42:43], v[14:15]
    dd 0xCC2800AA, 0x1803D9AA   ; v_pk_mul_f32 v[170:171], v[170:171], v[236:237]
    dd 0xCC28002C, 0x18021D2C   ; v_pk_mul_f32 v[44:45], v[44:45], v[14:15]
    dd 0xCC2800AC, 0x1803D9AC   ; v_pk_mul_f32 v[172:173], v[172:173], v[236:237]
    dd 0xCC28002E, 0x18021D2E   ; v_pk_mul_f32 v[46:47], v[46:47], v[14:15]
    dd 0xCC2800AE, 0x1803D9AE   ; v_pk_mul_f32 v[174:175], v[174:175], v[236:237]
    dd 0xCC280030, 0x18021D30   ; v_pk_mul_f32 v[48:49], v[48:49], v[14:15]
    dd 0xCC2800B0, 0x1803D9B0   ; v_pk_mul_f32 v[176:177], v[176:177], v[236:237]
    dd 0xCC280032, 0x18021D32   ; v_pk_mul_f32 v[50:51], v[50:51], v[14:15]
    dd 0xCC2800B2, 0x1803D9B2   ; v_pk_mul_f32 v[178:179], v[178:179], v[236:237]
    dd 0xCC280034, 0x18021D34   ; v_pk_mul_f32 v[52:53], v[52:53], v[14:15]
    dd 0xCC2800B4, 0x1803D9B4   ; v_pk_mul_f32 v[180:181], v[180:181], v[236:237]
    dd 0xCC280036, 0x18021D36   ; v_pk_mul_f32 v[54:55], v[54:55], v[14:15]
    dd 0xCC2800B6, 0x1803D9B6   ; v_pk_mul_f32 v[182:183], v[182:183], v[236:237]
    dd 0xCC280038, 0x18021D38   ; v_pk_mul_f32 v[56:57], v[56:57], v[14:15]
    dd 0xCC2800B8, 0x1803D9B8   ; v_pk_mul_f32 v[184:185], v[184:185], v[236:237]
    dd 0xCC28003A, 0x18021D3A   ; v_pk_mul_f32 v[58:59], v[58:59], v[14:15]
    dd 0xCC2800BA, 0x1803D9BA   ; v_pk_mul_f32 v[186:187], v[186:187], v[236:237]
    dd 0xCC28003C, 0x18021D3C   ; v_pk_mul_f32 v[60:61], v[60:61], v[14:15]
    dd 0xCC2800BC, 0x1803D9BC   ; v_pk_mul_f32 v[188:189], v[188:189], v[236:237]
    dd 0xCC28003E, 0x18021D3E   ; v_pk_mul_f32 v[62:63], v[62:63], v[14:15]
    dd 0xCC2800BE, 0x1803D9BE   ; v_pk_mul_f32 v[190:191], v[190:191], v[236:237]
    dd 0xCC280040, 0x18021D40   ; v_pk_mul_f32 v[64:65], v[64:65], v[14:15]
    dd 0xCC2800C0, 0x1803D9C0   ; v_pk_mul_f32 v[192:193], v[192:193], v[236:237]
    dd 0xCC280042, 0x18021D42   ; v_pk_mul_f32 v[66:67], v[66:67], v[14:15]
    dd 0xCC2800C2, 0x1803D9C2   ; v_pk_mul_f32 v[194:195], v[194:195], v[236:237]
    dd 0xCC280044, 0x18021D44   ; v_pk_mul_f32 v[68:69], v[68:69], v[14:15]
    dd 0xCC2800C4, 0x1803D9C4   ; v_pk_mul_f32 v[196:197], v[196:197], v[236:237]
    dd 0xCC280046, 0x18021D46   ; v_pk_mul_f32 v[70:71], v[70:71], v[14:15]
    dd 0xCC2800C6, 0x1803D9C6   ; v_pk_mul_f32 v[198:199], v[198:199], v[236:237]
    dd 0x102E1D17   ; v_mul_f32_e32 v23, v23, v14
    dd 0x101C18FF, 0x3D000100   ; v_mul_f32_e32 v14, 0x3d000100, v12
    dd 0x061C1CFF, 0x3F378B6F   ; v_add_f32_e32 v14, 0x3f378b6f, v14
    dd 0x7E1E030E   ; v_mov_b32_e32 v15, v14
    dd 0x11EBD9F5   ; v_mul_f32_e32 v245, v245, v236
    dd 0x11D9D4FF, 0x3D000100   ; v_mul_f32_e32 v236, 0x3d000100, v234
    dd 0x07D9D8FF, 0x3F378B6F   ; v_add_f32_e32 v236, 0x3f378b6f, v236
    dd 0x7FDA03EC   ; v_mov_b32_e32 v237, v236
    dd 0xCC1FC048, 0x1C38C548   ; v_pk_fma_f32 v[72:73], v[72:73], s[98:99], v[14:15] clamp
    dd 0xCC1FC0C8, 0x1FB0C5C8   ; v_pk_fma_f32 v[200:201], v[200:201], s[98:99], v[236:237] clamp
    dd 0xCC1FC04A, 0x1C38C54A   ; v_pk_fma_f32 v[74:75], v[74:75], s[98:99], v[14:15] clamp
    dd 0xCC1FC0CA, 0x1FB0C5CA   ; v_pk_fma_f32 v[202:203], v[202:203], s[98:99], v[236:237] clamp
    dd 0xCC1FC04C, 0x1C38C54C   ; v_pk_fma_f32 v[76:77], v[76:77], s[98:99], v[14:15] clamp
    dd 0xCC1FC0CC, 0x1FB0C5CC   ; v_pk_fma_f32 v[204:205], v[204:205], s[98:99], v[236:237] clamp
    dd 0xCC1FC04E, 0x1C38C54E   ; v_pk_fma_f32 v[78:79], v[78:79], s[98:99], v[14:15] clamp
    dd 0xCC1FC0CE, 0x1FB0C5CE   ; v_pk_fma_f32 v[206:207], v[206:207], s[98:99], v[236:237] clamp
    dd 0xD7210048, 0x00029348   ; v_cvt_pk_norm_i16_f32 v72, v72, v73
    dd 0xD72100C8, 0x000393C8   ; v_cvt_pk_norm_i16_f32 v200, v200, v201
    dd 0xD7210049, 0x0002974A   ; v_cvt_pk_norm_i16_f32 v73, v74, v75
    dd 0xD72100C9, 0x000397CA   ; v_cvt_pk_norm_i16_f32 v201, v202, v203
    dd 0xCC1FC050, 0x1C38C550   ; v_pk_fma_f32 v[80:81], v[80:81], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D0, 0x1FB0C5D0   ; v_pk_fma_f32 v[208:209], v[208:209], s[98:99], v[236:237] clamp
    dd 0xCC1FC052, 0x1C38C552   ; v_pk_fma_f32 v[82:83], v[82:83], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D2, 0x1FB0C5D2   ; v_pk_fma_f32 v[210:211], v[210:211], s[98:99], v[236:237] clamp
    dd 0xD721004A, 0x00029B4C   ; v_cvt_pk_norm_i16_f32 v74, v76, v77
    dd 0xD72100CA, 0x00039BCC   ; v_cvt_pk_norm_i16_f32 v202, v204, v205
    dd 0xD721004B, 0x00029F4E   ; v_cvt_pk_norm_i16_f32 v75, v78, v79
    dd 0xD72100CB, 0x00039FCE   ; v_cvt_pk_norm_i16_f32 v203, v206, v207
    dd 0xCC1FC054, 0x1C38C554   ; v_pk_fma_f32 v[84:85], v[84:85], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D4, 0x1FB0C5D4   ; v_pk_fma_f32 v[212:213], v[212:213], s[98:99], v[236:237] clamp
    dd 0xCC1FC056, 0x1C38C556   ; v_pk_fma_f32 v[86:87], v[86:87], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D6, 0x1FB0C5D6   ; v_pk_fma_f32 v[214:215], v[214:215], s[98:99], v[236:237] clamp
    dd 0xD7210050, 0x0002A350   ; v_cvt_pk_norm_i16_f32 v80, v80, v81
    dd 0xD72100D0, 0x0003A3D0   ; v_cvt_pk_norm_i16_f32 v208, v208, v209
    dd 0xD7210051, 0x0002A752   ; v_cvt_pk_norm_i16_f32 v81, v82, v83
    dd 0xD72100D1, 0x0003A7D2   ; v_cvt_pk_norm_i16_f32 v209, v210, v211
    dd 0xCC1FC058, 0x1C38C558   ; v_pk_fma_f32 v[88:89], v[88:89], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D8, 0x1FB0C5D8   ; v_pk_fma_f32 v[216:217], v[216:217], s[98:99], v[236:237] clamp
    dd 0xCC1FC05A, 0x1C38C55A   ; v_pk_fma_f32 v[90:91], v[90:91], s[98:99], v[14:15] clamp
    dd 0xCC1FC0DA, 0x1FB0C5DA   ; v_pk_fma_f32 v[218:219], v[218:219], s[98:99], v[236:237] clamp
    dd 0xD7210052, 0x0002AB54   ; v_cvt_pk_norm_i16_f32 v82, v84, v85
    dd 0xD72100D2, 0x0003ABD4   ; v_cvt_pk_norm_i16_f32 v210, v212, v213
    dd 0xD7210053, 0x0002AF56   ; v_cvt_pk_norm_i16_f32 v83, v86, v87
    dd 0xD72100D3, 0x0003AFD6   ; v_cvt_pk_norm_i16_f32 v211, v214, v215
    dd 0xCC1FC05C, 0x1C38C55C   ; v_pk_fma_f32 v[92:93], v[92:93], s[98:99], v[14:15] clamp
    dd 0xCC1FC0DC, 0x1FB0C5DC   ; v_pk_fma_f32 v[220:221], v[220:221], s[98:99], v[236:237] clamp
    dd 0xCC1FC05E, 0x1C38C55E   ; v_pk_fma_f32 v[94:95], v[94:95], s[98:99], v[14:15] clamp
    dd 0xCC1FC0DE, 0x1FB0C5DE   ; v_pk_fma_f32 v[222:223], v[222:223], s[98:99], v[236:237] clamp
    dd 0xD7210058, 0x0002B358   ; v_cvt_pk_norm_i16_f32 v88, v88, v89
    dd 0xD72100D8, 0x0003B3D8   ; v_cvt_pk_norm_i16_f32 v216, v216, v217
    dd 0xD7210059, 0x0002B75A   ; v_cvt_pk_norm_i16_f32 v89, v90, v91
    dd 0xD72100D9, 0x0003B7DA   ; v_cvt_pk_norm_i16_f32 v217, v218, v219
    dd 0xCC1FC060, 0x1C38C560   ; v_pk_fma_f32 v[96:97], v[96:97], s[98:99], v[14:15] clamp
    dd 0xCC1FC0E0, 0x1FB0C5E0   ; v_pk_fma_f32 v[224:225], v[224:225], s[98:99], v[236:237] clamp
    dd 0xCC1FC062, 0x1C38C562   ; v_pk_fma_f32 v[98:99], v[98:99], s[98:99], v[14:15] clamp
    dd 0xCC1FC0E2, 0x1FB0C5E2   ; v_pk_fma_f32 v[226:227], v[226:227], s[98:99], v[236:237] clamp
    dd 0xD721005A, 0x0002BB5C   ; v_cvt_pk_norm_i16_f32 v90, v92, v93
    dd 0xD72100DA, 0x0003BBDC   ; v_cvt_pk_norm_i16_f32 v218, v220, v221
    dd 0xD721005B, 0x0002BF5E   ; v_cvt_pk_norm_i16_f32 v91, v94, v95
    dd 0xD72100DB, 0x0003BFDE   ; v_cvt_pk_norm_i16_f32 v219, v222, v223
    dd 0xCC1FC064, 0x1C38C564   ; v_pk_fma_f32 v[100:101], v[100:101], s[98:99], v[14:15] clamp
    dd 0xCC1FC0E4, 0x1FB0C5E4   ; v_pk_fma_f32 v[228:229], v[228:229], s[98:99], v[236:237] clamp
    dd 0xCC1FC066, 0x1C38C566   ; v_pk_fma_f32 v[102:103], v[102:103], s[98:99], v[14:15] clamp
    dd 0xCC1FC0E6, 0x1FB0C5E6   ; v_pk_fma_f32 v[230:231], v[230:231], s[98:99], v[236:237] clamp
    dd 0xD7210060, 0x0002C360   ; v_cvt_pk_norm_i16_f32 v96, v96, v97
    dd 0xD72100E0, 0x0003C3E0   ; v_cvt_pk_norm_i16_f32 v224, v224, v225
    dd 0xD7210061, 0x0002C762   ; v_cvt_pk_norm_i16_f32 v97, v98, v99
    dd 0xD72100E1, 0x0003C7E2   ; v_cvt_pk_norm_i16_f32 v225, v226, v227
    dd 0xD7210062, 0x0002CB64   ; v_cvt_pk_norm_i16_f32 v98, v100, v101
    dd 0xD72100E2, 0x0003CBE4   ; v_cvt_pk_norm_i16_f32 v226, v228, v229
    dd 0xD7210063, 0x0002CF66   ; v_cvt_pk_norm_i16_f32 v99, v102, v103
    dd 0xD72100E3, 0x0003CFE6   ; v_cvt_pk_norm_i16_f32 v227, v230, v231
    dd 0xD6C40048, 0x0001E548   ; v_cvt_scalef32_pk8_fp8_f16 v[72:73], v[72:75], 1.0
    dd 0xD6C400C8, 0x0001E5C8   ; v_cvt_scalef32_pk8_fp8_f16 v[200:201], v[200:203], 1.0
    dd 0xD6C4004A, 0x0001E550   ; v_cvt_scalef32_pk8_fp8_f16 v[74:75], v[80:83], 1.0
    dd 0xD6C400CA, 0x0001E5D0   ; v_cvt_scalef32_pk8_fp8_f16 v[202:203], v[208:211], 1.0
    dd 0xD6C4004C, 0x0001E558   ; v_cvt_scalef32_pk8_fp8_f16 v[76:77], v[88:91], 1.0
    dd 0xD6C400CC, 0x0001E5D8   ; v_cvt_scalef32_pk8_fp8_f16 v[204:205], v[216:219], 1.0
    dd 0xD6C4004E, 0x0001E560   ; v_cvt_scalef32_pk8_fp8_f16 v[78:79], v[96:99], 1.0
    dd 0xD6C400CE, 0x0001E5E0   ; v_cvt_scalef32_pk8_fp8_f16 v[206:207], v[224:227], 1.0
    dd 0xCC6A2050, 0x1A0291F6   ; v_wmma_f32_16x16x64_fp8_fp8 v[80:87], v[246:253], v[72:79], 0 matrix_a_reuse
    dd 0xCC6A00D0, 0x1A0391F6   ; v_wmma_f32_16x16x64_fp8_fp8 v[208:215], v[246:253], v[200:207], 0
    dd 0xBFA00000 | ((((L_4758 - $) - 4) >> 2) & 0xFFFF)   ; s_branch L_4758
L_4508:
    dd 0xCC1FC048, 0x1C38C548   ; v_pk_fma_f32 v[72:73], v[72:73], s[98:99], v[14:15] clamp
    dd 0xCC1FC0C8, 0x1FB0C5C8   ; v_pk_fma_f32 v[200:201], v[200:201], s[98:99], v[236:237] clamp
    dd 0xCC1FC04A, 0x1C38C54A   ; v_pk_fma_f32 v[74:75], v[74:75], s[98:99], v[14:15] clamp
    dd 0xCC1FC0CA, 0x1FB0C5CA   ; v_pk_fma_f32 v[202:203], v[202:203], s[98:99], v[236:237] clamp
    dd 0xCC1FC04C, 0x1C38C54C   ; v_pk_fma_f32 v[76:77], v[76:77], s[98:99], v[14:15] clamp
    dd 0xCC1FC0CC, 0x1FB0C5CC   ; v_pk_fma_f32 v[204:205], v[204:205], s[98:99], v[236:237] clamp
    dd 0xCC1FC04E, 0x1C38C54E   ; v_pk_fma_f32 v[78:79], v[78:79], s[98:99], v[14:15] clamp
    dd 0xCC1FC0CE, 0x1FB0C5CE   ; v_pk_fma_f32 v[206:207], v[206:207], s[98:99], v[236:237] clamp
    dd 0xD7210048, 0x00029348   ; v_cvt_pk_norm_i16_f32 v72, v72, v73
    dd 0xD72100C8, 0x000393C8   ; v_cvt_pk_norm_i16_f32 v200, v200, v201
    dd 0xD7210049, 0x0002974A   ; v_cvt_pk_norm_i16_f32 v73, v74, v75
    dd 0xD72100C9, 0x000397CA   ; v_cvt_pk_norm_i16_f32 v201, v202, v203
    dd 0xCC1FC050, 0x1C38C550   ; v_pk_fma_f32 v[80:81], v[80:81], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D0, 0x1FB0C5D0   ; v_pk_fma_f32 v[208:209], v[208:209], s[98:99], v[236:237] clamp
    dd 0xCC1FC052, 0x1C38C552   ; v_pk_fma_f32 v[82:83], v[82:83], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D2, 0x1FB0C5D2   ; v_pk_fma_f32 v[210:211], v[210:211], s[98:99], v[236:237] clamp
    dd 0xD721004A, 0x00029B4C   ; v_cvt_pk_norm_i16_f32 v74, v76, v77
    dd 0xD72100CA, 0x00039BCC   ; v_cvt_pk_norm_i16_f32 v202, v204, v205
    dd 0xD721004B, 0x00029F4E   ; v_cvt_pk_norm_i16_f32 v75, v78, v79
    dd 0xD72100CB, 0x00039FCE   ; v_cvt_pk_norm_i16_f32 v203, v206, v207
    dd 0xCC1FC054, 0x1C38C554   ; v_pk_fma_f32 v[84:85], v[84:85], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D4, 0x1FB0C5D4   ; v_pk_fma_f32 v[212:213], v[212:213], s[98:99], v[236:237] clamp
    dd 0xCC1FC056, 0x1C38C556   ; v_pk_fma_f32 v[86:87], v[86:87], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D6, 0x1FB0C5D6   ; v_pk_fma_f32 v[214:215], v[214:215], s[98:99], v[236:237] clamp
    dd 0xD7210050, 0x0002A350   ; v_cvt_pk_norm_i16_f32 v80, v80, v81
    dd 0xD72100D0, 0x0003A3D0   ; v_cvt_pk_norm_i16_f32 v208, v208, v209
    dd 0xD7210051, 0x0002A752   ; v_cvt_pk_norm_i16_f32 v81, v82, v83
    dd 0xD72100D1, 0x0003A7D2   ; v_cvt_pk_norm_i16_f32 v209, v210, v211
    dd 0xCC1FC058, 0x1C38C558   ; v_pk_fma_f32 v[88:89], v[88:89], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D8, 0x1FB0C5D8   ; v_pk_fma_f32 v[216:217], v[216:217], s[98:99], v[236:237] clamp
    dd 0xCC1FC05A, 0x1C38C55A   ; v_pk_fma_f32 v[90:91], v[90:91], s[98:99], v[14:15] clamp
    dd 0xCC1FC0DA, 0x1FB0C5DA   ; v_pk_fma_f32 v[218:219], v[218:219], s[98:99], v[236:237] clamp
    dd 0xD7210052, 0x0002AB54   ; v_cvt_pk_norm_i16_f32 v82, v84, v85
    dd 0xD72100D2, 0x0003ABD4   ; v_cvt_pk_norm_i16_f32 v210, v212, v213
    dd 0xD7210053, 0x0002AF56   ; v_cvt_pk_norm_i16_f32 v83, v86, v87
    dd 0xD72100D3, 0x0003AFD6   ; v_cvt_pk_norm_i16_f32 v211, v214, v215
    dd 0xCC1FC05C, 0x1C38C55C   ; v_pk_fma_f32 v[92:93], v[92:93], s[98:99], v[14:15] clamp
    dd 0xCC1FC0DC, 0x1FB0C5DC   ; v_pk_fma_f32 v[220:221], v[220:221], s[98:99], v[236:237] clamp
    dd 0xCC1FC05E, 0x1C38C55E   ; v_pk_fma_f32 v[94:95], v[94:95], s[98:99], v[14:15] clamp
    dd 0xCC1FC0DE, 0x1FB0C5DE   ; v_pk_fma_f32 v[222:223], v[222:223], s[98:99], v[236:237] clamp
    dd 0xD7210058, 0x0002B358   ; v_cvt_pk_norm_i16_f32 v88, v88, v89
    dd 0xD72100D8, 0x0003B3D8   ; v_cvt_pk_norm_i16_f32 v216, v216, v217
    dd 0xD7210059, 0x0002B75A   ; v_cvt_pk_norm_i16_f32 v89, v90, v91
    dd 0xD72100D9, 0x0003B7DA   ; v_cvt_pk_norm_i16_f32 v217, v218, v219
    dd 0xCC1FC060, 0x1C38C560   ; v_pk_fma_f32 v[96:97], v[96:97], s[98:99], v[14:15] clamp
    dd 0xCC1FC0E0, 0x1FB0C5E0   ; v_pk_fma_f32 v[224:225], v[224:225], s[98:99], v[236:237] clamp
    dd 0xCC1FC062, 0x1C38C562   ; v_pk_fma_f32 v[98:99], v[98:99], s[98:99], v[14:15] clamp
    dd 0xCC1FC0E2, 0x1FB0C5E2   ; v_pk_fma_f32 v[226:227], v[226:227], s[98:99], v[236:237] clamp
    dd 0xD721005A, 0x0002BB5C   ; v_cvt_pk_norm_i16_f32 v90, v92, v93
    dd 0xD72100DA, 0x0003BBDC   ; v_cvt_pk_norm_i16_f32 v218, v220, v221
    dd 0xD721005B, 0x0002BF5E   ; v_cvt_pk_norm_i16_f32 v91, v94, v95
    dd 0xD72100DB, 0x0003BFDE   ; v_cvt_pk_norm_i16_f32 v219, v222, v223
    dd 0xCC1FC064, 0x1C38C564   ; v_pk_fma_f32 v[100:101], v[100:101], s[98:99], v[14:15] clamp
    dd 0xCC1FC0E4, 0x1FB0C5E4   ; v_pk_fma_f32 v[228:229], v[228:229], s[98:99], v[236:237] clamp
    dd 0xCC1FC066, 0x1C38C566   ; v_pk_fma_f32 v[102:103], v[102:103], s[98:99], v[14:15] clamp
    dd 0xCC1FC0E6, 0x1FB0C5E6   ; v_pk_fma_f32 v[230:231], v[230:231], s[98:99], v[236:237] clamp
    dd 0xD7210060, 0x0002C360   ; v_cvt_pk_norm_i16_f32 v96, v96, v97
    dd 0xD72100E0, 0x0003C3E0   ; v_cvt_pk_norm_i16_f32 v224, v224, v225
    dd 0xD7210061, 0x0002C762   ; v_cvt_pk_norm_i16_f32 v97, v98, v99
    dd 0xD72100E1, 0x0003C7E2   ; v_cvt_pk_norm_i16_f32 v225, v226, v227
    dd 0xD7210062, 0x0002CB64   ; v_cvt_pk_norm_i16_f32 v98, v100, v101
    dd 0xD72100E2, 0x0003CBE4   ; v_cvt_pk_norm_i16_f32 v226, v228, v229
    dd 0xD7210063, 0x0002CF66   ; v_cvt_pk_norm_i16_f32 v99, v102, v103
    dd 0xD72100E3, 0x0003CFE6   ; v_cvt_pk_norm_i16_f32 v227, v230, v231
    dd 0xD6C40048, 0x0001E548   ; v_cvt_scalef32_pk8_fp8_f16 v[72:73], v[72:75], 1.0
    dd 0xD6C400C8, 0x0001E5C8   ; v_cvt_scalef32_pk8_fp8_f16 v[200:201], v[200:203], 1.0
    dd 0xD6C4004A, 0x0001E550   ; v_cvt_scalef32_pk8_fp8_f16 v[74:75], v[80:83], 1.0
    dd 0xD6C400CA, 0x0001E5D0   ; v_cvt_scalef32_pk8_fp8_f16 v[202:203], v[208:211], 1.0
    dd 0xD6C4004C, 0x0001E558   ; v_cvt_scalef32_pk8_fp8_f16 v[76:77], v[88:91], 1.0
    dd 0xD6C400CC, 0x0001E5D8   ; v_cvt_scalef32_pk8_fp8_f16 v[204:205], v[216:219], 1.0
    dd 0xD6C4004E, 0x0001E560   ; v_cvt_scalef32_pk8_fp8_f16 v[78:79], v[96:99], 1.0
    dd 0xD6C400CE, 0x0001E5E0   ; v_cvt_scalef32_pk8_fp8_f16 v[206:207], v[224:227], 1.0
    dd 0xCC6A2050, 0x1A0291F6   ; v_wmma_f32_16x16x64_fp8_fp8 v[80:87], v[246:253], v[72:79], 0 matrix_a_reuse
    dd 0xCC6A00D0, 0x1A0391F6   ; v_wmma_f32_16x16x64_fp8_fp8 v[208:215], v[246:253], v[200:207], 0
L_4758:
    dd 0xBF860055   ; s_set_vgpr_msb 0x55
    dd 0xD62A0010, 0x052A9348   ; v_max3_num_f32 v16 /*v272*/, v72 /*v328*/, v73 /*v329*/, v74 /*v330*/
    dd 0xD62A00EE, 0x072B93C8   ; v_max3_num_f32 v238 /*v494*/, v200 /*v456*/, v201 /*v457*/, v202 /*v458*/
    dd 0xD62A0011, 0x054AA350   ; v_max3_num_f32 v17 /*v273*/, v80 /*v336*/, v81 /*v337*/, v82 /*v338*/
    dd 0xD62A00EF, 0x074BA3D0   ; v_max3_num_f32 v239 /*v495*/, v208 /*v464*/, v209 /*v465*/, v210 /*v466*/
    dd 0xD62A0012, 0x056AB358   ; v_max3_num_f32 v18 /*v274*/, v88 /*v344*/, v89 /*v345*/, v90 /*v346*/
    dd 0xD62A00F0, 0x076BB3D8   ; v_max3_num_f32 v240 /*v496*/, v216 /*v472*/, v217 /*v473*/, v218 /*v474*/
    dd 0xD62A0013, 0x058AC360   ; v_max3_num_f32 v19 /*v275*/, v96 /*v352*/, v97 /*v353*/, v98 /*v354*/
    dd 0xD62A00F1, 0x078BC3E0   ; v_max3_num_f32 v241 /*v497*/, v224 /*v480*/, v225 /*v481*/, v226 /*v482*/
    dd 0xD62A0010, 0x05329710   ; v_max3_num_f32 v16 /*v272*/, v16 /*v272*/, v75 /*v331*/, v76 /*v332*/
    dd 0xD62A00EE, 0x073397EE   ; v_max3_num_f32 v238 /*v494*/, v238 /*v494*/, v203 /*v459*/, v204 /*v460*/
    dd 0xD62A0011, 0x0552A711   ; v_max3_num_f32 v17 /*v273*/, v17 /*v273*/, v83 /*v339*/, v84 /*v340*/
    dd 0xD62A00EF, 0x0753A7EF   ; v_max3_num_f32 v239 /*v495*/, v239 /*v495*/, v211 /*v467*/, v212 /*v468*/
    dd 0xD62A0012, 0x0572B712   ; v_max3_num_f32 v18 /*v274*/, v18 /*v274*/, v91 /*v347*/, v92 /*v348*/
    dd 0xD62A00F0, 0x0773B7F0   ; v_max3_num_f32 v240 /*v496*/, v240 /*v496*/, v219 /*v475*/, v220 /*v476*/
    dd 0xD62A0013, 0x0592C713   ; v_max3_num_f32 v19 /*v275*/, v19 /*v275*/, v99 /*v355*/, v100 /*v356*/
    dd 0xD62A00F1, 0x0793C7F1   ; v_max3_num_f32 v241 /*v497*/, v241 /*v497*/, v227 /*v483*/, v228 /*v484*/
    dd 0xD62A0010, 0x053A9B10   ; v_max3_num_f32 v16 /*v272*/, v16 /*v272*/, v77 /*v333*/, v78 /*v334*/
    dd 0xD62A00EE, 0x073B9BEE   ; v_max3_num_f32 v238 /*v494*/, v238 /*v494*/, v205 /*v461*/, v206 /*v462*/
    dd 0xD62A0011, 0x055AAB11   ; v_max3_num_f32 v17 /*v273*/, v17 /*v273*/, v85 /*v341*/, v86 /*v342*/
    dd 0xD62A00EF, 0x075BABEF   ; v_max3_num_f32 v239 /*v495*/, v239 /*v495*/, v213 /*v469*/, v214 /*v470*/
    dd 0xD62A0012, 0x057ABB12   ; v_max3_num_f32 v18 /*v274*/, v18 /*v274*/, v93 /*v349*/, v94 /*v350*/
    dd 0xD62A00F0, 0x077BBBF0   ; v_max3_num_f32 v240 /*v496*/, v240 /*v496*/, v221 /*v477*/, v222 /*v478*/
    dd 0xD62A0013, 0x059ACB13   ; v_max3_num_f32 v19 /*v275*/, v19 /*v275*/, v101 /*v357*/, v102 /*v358*/
    dd 0xD62A00F1, 0x079BCBF1   ; v_max3_num_f32 v241 /*v497*/, v241 /*v497*/, v229 /*v485*/, v230 /*v486*/
    dd 0xD62A0010, 0x055E9F10   ; v_max3_num_f32 v16 /*v272*/, v16 /*v272*/, v79 /*v335*/, v87 /*v343*/
    dd 0xD62A00EE, 0x075F9FEE   ; v_max3_num_f32 v238 /*v494*/, v238 /*v494*/, v207 /*v463*/, v215 /*v471*/
    dd 0xD62A0011, 0x059EBF11   ; v_max3_num_f32 v17 /*v273*/, v17 /*v273*/, v95 /*v351*/, v103 /*v359*/
    dd 0xD62A00EF, 0x079FBFEF   ; v_max3_num_f32 v239 /*v495*/, v239 /*v495*/, v223 /*v479*/, v231 /*v487*/
    dd 0xD62A0012, 0x04222712   ; v_max3_num_f32 v18 /*v274*/, v18 /*v274*/, v19 /*v275*/, v8 /*v264*/
    dd 0xD62A00F0, 0x07A3E3F0   ; v_max3_num_f32 v240 /*v496*/, v240 /*v496*/, v241 /*v497*/, v232 /*v488*/
    dd 0xD62A0010, 0x044A2310   ; v_max3_num_f32 v16 /*v272*/, v16 /*v272*/, v17 /*v273*/, v18 /*v274*/
    dd 0xD62A00EE, 0x07C3DFEE   ; v_max3_num_f32 v238 /*v494*/, v238 /*v494*/, v239 /*v495*/, v240 /*v496*/
    dd 0xD65C0011, 0x0154A910   ; v_permlanex16_b32 v17 /*v273*/, v16 /*v272*/, s84, s85
    dd 0xD65C00EF, 0x0154A9EE   ; v_permlanex16_b32 v239 /*v495*/, v238 /*v494*/, s84, s85
    dd 0x2C202310   ; v_max_num_f32_e32 v16 /*v272*/, v16 /*v272*/, v17 /*v273*/
    dd 0x2DDDDFEE   ; v_max_num_f32_e32 v238 /*v494*/, v238 /*v494*/, v239 /*v495*/
    dd 0xD6138011, 0x0438C510   ; v_fma_f32 v17 /*v273*/, v16 /*v272*/, s98, v14 /*v270*/ clamp
    dd 0xD61380EF, 0x07B0C5EE   ; v_fma_f32 v239 /*v495*/, v238 /*v494*/, s98, v236 /*v492*/ clamp
    dd 0xD7210011, 0x00022311   ; v_cvt_pk_norm_i16_f32 v17 /*v273*/, v17 /*v273*/, v17 /*v273*/
    dd 0xD72100EF, 0x0003DFEF   ; v_cvt_pk_norm_i16_f32 v239 /*v495*/, v239 /*v495*/, v239 /*v495*/
    dd 0xD449004C, 0x000222FF, 0x5F405F40   ; v_cmp_lt_u32_e64 s76, 0x5f405f40, v17 /*v273*/
    dd 0xD449004D, 0x0003DEFF, 0x5F405F40   ; v_cmp_lt_u32_e64 s77, 0x5f405f40, v239 /*v495*/
    dd 0xBF860000   ; s_set_vgpr_msb 0
    dd 0xBF88F19F   ; s_wait_alu depctr_va_sdst(0)
    dd 0x8C474D4C   ; s_or_b32 s71, s76, s77
    dd 0xBFA10000 | ((((L_4cb0 - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc0 L_4cb0
    dd 0xBF860055   ; s_set_vgpr_msb 0x55
    dd 0xBEEA004C   ; s_mov_b32 vcc_lo, s76
    dd 0xD5030010, 0x0002206B   ; v_add_f32_e64 v16 /*v272*/, vcc_hi, v16 /*v272*/
    dd 0x02202108   ; v_cndmask_b32_e32 v16 /*v272*/, v8 /*v264*/, v16 /*v272*/, vcc_lo
    dd 0x08242108   ; v_sub_f32_e32 v18 /*v274*/, v8 /*v264*/, v16 /*v272*/
    dd 0xD5080012, 0x0002250A   ; v_mul_f32_e64 v18 /*v274*/, v10 /*v266*/, v18 /*v274*/
    dd 0x7E1C4B12   ; v_exp_f32_e32 v14 /*v270*/, v18 /*v274*/
    dd 0xD508000C, 0x2002210A   ; v_mul_f32_e64 v12 /*v268*/, -v10 /*v266*/, v16 /*v272*/
    dd 0x7E100310   ; v_mov_b32_e32 v8 /*v264*/, v16 /*v272*/
    dd 0x7E1A030C   ; v_mov_b32_e32 v13 /*v269*/, v12 /*v268*/
    dd 0x7E1E030E   ; v_mov_b32_e32 v15 /*v271*/, v14 /*v270*/
    dd 0xBEEA004D   ; s_mov_b32 vcc_lo, s77
    dd 0xD50300EE, 0x0003DC6B   ; v_add_f32_e64 v238 /*v494*/, vcc_hi, v238 /*v494*/
    dd 0x03DDDDE8   ; v_cndmask_b32_e32 v238 /*v494*/, v232 /*v488*/, v238 /*v494*/, vcc_lo
    dd 0x09E1DDE8   ; v_sub_f32_e32 v240 /*v496*/, v232 /*v488*/, v238 /*v494*/
    dd 0xD50800F0, 0x0003E10A   ; v_mul_f32_e64 v240 /*v496*/, v10 /*v266*/, v240 /*v496*/
    dd 0x7FD84BF0   ; v_exp_f32_e32 v236 /*v492*/, v240 /*v496*/
    dd 0xD50800EA, 0x2003DD0A   ; v_mul_f32_e64 v234 /*v490*/, -v10 /*v266*/, v238 /*v494*/
    dd 0x7FD003EE   ; v_mov_b32_e32 v232 /*v488*/, v238 /*v494*/
    dd 0x7FD603EA   ; v_mov_b32_e32 v235 /*v491*/, v234 /*v490*/
    dd 0x7FDA03EC   ; v_mov_b32_e32 v237 /*v493*/, v236 /*v492*/
    dd 0xCC280028, 0x18021D28   ; v_pk_mul_f32 v[40:41] /*v[296:297]*/, v[40:41] /*v[296:297]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800A8, 0x1803D9A8   ; v_pk_mul_f32 v[168:169] /*v[424:425]*/, v[168:169] /*v[424:425]*/, v[236:237] /*v[492:493]*/
    dd 0xCC28002A, 0x18021D2A   ; v_pk_mul_f32 v[42:43] /*v[298:299]*/, v[42:43] /*v[298:299]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800AA, 0x1803D9AA   ; v_pk_mul_f32 v[170:171] /*v[426:427]*/, v[170:171] /*v[426:427]*/, v[236:237] /*v[492:493]*/
    dd 0xCC28002C, 0x18021D2C   ; v_pk_mul_f32 v[44:45] /*v[300:301]*/, v[44:45] /*v[300:301]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800AC, 0x1803D9AC   ; v_pk_mul_f32 v[172:173] /*v[428:429]*/, v[172:173] /*v[428:429]*/, v[236:237] /*v[492:493]*/
    dd 0xCC28002E, 0x18021D2E   ; v_pk_mul_f32 v[46:47] /*v[302:303]*/, v[46:47] /*v[302:303]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800AE, 0x1803D9AE   ; v_pk_mul_f32 v[174:175] /*v[430:431]*/, v[174:175] /*v[430:431]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280030, 0x18021D30   ; v_pk_mul_f32 v[48:49] /*v[304:305]*/, v[48:49] /*v[304:305]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800B0, 0x1803D9B0   ; v_pk_mul_f32 v[176:177] /*v[432:433]*/, v[176:177] /*v[432:433]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280032, 0x18021D32   ; v_pk_mul_f32 v[50:51] /*v[306:307]*/, v[50:51] /*v[306:307]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800B2, 0x1803D9B2   ; v_pk_mul_f32 v[178:179] /*v[434:435]*/, v[178:179] /*v[434:435]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280034, 0x18021D34   ; v_pk_mul_f32 v[52:53] /*v[308:309]*/, v[52:53] /*v[308:309]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800B4, 0x1803D9B4   ; v_pk_mul_f32 v[180:181] /*v[436:437]*/, v[180:181] /*v[436:437]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280036, 0x18021D36   ; v_pk_mul_f32 v[54:55] /*v[310:311]*/, v[54:55] /*v[310:311]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800B6, 0x1803D9B6   ; v_pk_mul_f32 v[182:183] /*v[438:439]*/, v[182:183] /*v[438:439]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280038, 0x18021D38   ; v_pk_mul_f32 v[56:57] /*v[312:313]*/, v[56:57] /*v[312:313]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800B8, 0x1803D9B8   ; v_pk_mul_f32 v[184:185] /*v[440:441]*/, v[184:185] /*v[440:441]*/, v[236:237] /*v[492:493]*/
    dd 0xCC28003A, 0x18021D3A   ; v_pk_mul_f32 v[58:59] /*v[314:315]*/, v[58:59] /*v[314:315]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800BA, 0x1803D9BA   ; v_pk_mul_f32 v[186:187] /*v[442:443]*/, v[186:187] /*v[442:443]*/, v[236:237] /*v[492:493]*/
    dd 0xCC28003C, 0x18021D3C   ; v_pk_mul_f32 v[60:61] /*v[316:317]*/, v[60:61] /*v[316:317]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800BC, 0x1803D9BC   ; v_pk_mul_f32 v[188:189] /*v[444:445]*/, v[188:189] /*v[444:445]*/, v[236:237] /*v[492:493]*/
    dd 0xCC28003E, 0x18021D3E   ; v_pk_mul_f32 v[62:63] /*v[318:319]*/, v[62:63] /*v[318:319]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800BE, 0x1803D9BE   ; v_pk_mul_f32 v[190:191] /*v[446:447]*/, v[190:191] /*v[446:447]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280040, 0x18021D40   ; v_pk_mul_f32 v[64:65] /*v[320:321]*/, v[64:65] /*v[320:321]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800C0, 0x1803D9C0   ; v_pk_mul_f32 v[192:193] /*v[448:449]*/, v[192:193] /*v[448:449]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280042, 0x18021D42   ; v_pk_mul_f32 v[66:67] /*v[322:323]*/, v[66:67] /*v[322:323]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800C2, 0x1803D9C2   ; v_pk_mul_f32 v[194:195] /*v[450:451]*/, v[194:195] /*v[450:451]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280044, 0x18021D44   ; v_pk_mul_f32 v[68:69] /*v[324:325]*/, v[68:69] /*v[324:325]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800C4, 0x1803D9C4   ; v_pk_mul_f32 v[196:197] /*v[452:453]*/, v[196:197] /*v[452:453]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280046, 0x18021D46   ; v_pk_mul_f32 v[70:71] /*v[326:327]*/, v[70:71] /*v[326:327]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800C6, 0x1803D9C6   ; v_pk_mul_f32 v[198:199] /*v[454:455]*/, v[198:199] /*v[454:455]*/, v[236:237] /*v[492:493]*/
    dd 0x102E1D17   ; v_mul_f32_e32 v23 /*v279*/, v23 /*v279*/, v14 /*v270*/
    dd 0x101C18FF, 0x3D000100   ; v_mul_f32_e32 v14 /*v270*/, 0x3d000100, v12 /*v268*/
    dd 0x061C1CFF, 0x3F378B6F   ; v_add_f32_e32 v14 /*v270*/, 0x3f378b6f, v14 /*v270*/
    dd 0x7E1E030E   ; v_mov_b32_e32 v15 /*v271*/, v14 /*v270*/
    dd 0x11EBD9F5   ; v_mul_f32_e32 v245 /*v501*/, v245 /*v501*/, v236 /*v492*/
    dd 0x11D9D4FF, 0x3D000100   ; v_mul_f32_e32 v236 /*v492*/, 0x3d000100, v234 /*v490*/
    dd 0x07D9D8FF, 0x3F378B6F   ; v_add_f32_e32 v236 /*v492*/, 0x3f378b6f, v236 /*v492*/
    dd 0x7FDA03EC   ; v_mov_b32_e32 v237 /*v493*/, v236 /*v492*/
    dd 0xCC1FC048, 0x1C38C548   ; v_pk_fma_f32 v[72:73] /*v[328:329]*/, v[72:73] /*v[328:329]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0C8, 0x1FB0C5C8   ; v_pk_fma_f32 v[200:201] /*v[456:457]*/, v[200:201] /*v[456:457]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC04A, 0x1C38C54A   ; v_pk_fma_f32 v[74:75] /*v[330:331]*/, v[74:75] /*v[330:331]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0CA, 0x1FB0C5CA   ; v_pk_fma_f32 v[202:203] /*v[458:459]*/, v[202:203] /*v[458:459]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC04C, 0x1C38C54C   ; v_pk_fma_f32 v[76:77] /*v[332:333]*/, v[76:77] /*v[332:333]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0CC, 0x1FB0C5CC   ; v_pk_fma_f32 v[204:205] /*v[460:461]*/, v[204:205] /*v[460:461]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC04E, 0x1C38C54E   ; v_pk_fma_f32 v[78:79] /*v[334:335]*/, v[78:79] /*v[334:335]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0CE, 0x1FB0C5CE   ; v_pk_fma_f32 v[206:207] /*v[462:463]*/, v[206:207] /*v[462:463]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210048, 0x00029348   ; v_cvt_pk_norm_i16_f32 v72 /*v328*/, v72 /*v328*/, v73 /*v329*/
    dd 0xD72100C8, 0x000393C8   ; v_cvt_pk_norm_i16_f32 v200 /*v456*/, v200 /*v456*/, v201 /*v457*/
    dd 0xD7210049, 0x0002974A   ; v_cvt_pk_norm_i16_f32 v73 /*v329*/, v74 /*v330*/, v75 /*v331*/
    dd 0xD72100C9, 0x000397CA   ; v_cvt_pk_norm_i16_f32 v201 /*v457*/, v202 /*v458*/, v203 /*v459*/
    dd 0xCC1FC050, 0x1C38C550   ; v_pk_fma_f32 v[80:81] /*v[336:337]*/, v[80:81] /*v[336:337]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D0, 0x1FB0C5D0   ; v_pk_fma_f32 v[208:209] /*v[464:465]*/, v[208:209] /*v[464:465]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC052, 0x1C38C552   ; v_pk_fma_f32 v[82:83] /*v[338:339]*/, v[82:83] /*v[338:339]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D2, 0x1FB0C5D2   ; v_pk_fma_f32 v[210:211] /*v[466:467]*/, v[210:211] /*v[466:467]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD721004A, 0x00029B4C   ; v_cvt_pk_norm_i16_f32 v74 /*v330*/, v76 /*v332*/, v77 /*v333*/
    dd 0xD72100CA, 0x00039BCC   ; v_cvt_pk_norm_i16_f32 v202 /*v458*/, v204 /*v460*/, v205 /*v461*/
    dd 0xD721004B, 0x00029F4E   ; v_cvt_pk_norm_i16_f32 v75 /*v331*/, v78 /*v334*/, v79 /*v335*/
    dd 0xD72100CB, 0x00039FCE   ; v_cvt_pk_norm_i16_f32 v203 /*v459*/, v206 /*v462*/, v207 /*v463*/
    dd 0xCC1FC054, 0x1C38C554   ; v_pk_fma_f32 v[84:85] /*v[340:341]*/, v[84:85] /*v[340:341]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D4, 0x1FB0C5D4   ; v_pk_fma_f32 v[212:213] /*v[468:469]*/, v[212:213] /*v[468:469]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC056, 0x1C38C556   ; v_pk_fma_f32 v[86:87] /*v[342:343]*/, v[86:87] /*v[342:343]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D6, 0x1FB0C5D6   ; v_pk_fma_f32 v[214:215] /*v[470:471]*/, v[214:215] /*v[470:471]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210050, 0x0002A350   ; v_cvt_pk_norm_i16_f32 v80 /*v336*/, v80 /*v336*/, v81 /*v337*/
    dd 0xD72100D0, 0x0003A3D0   ; v_cvt_pk_norm_i16_f32 v208 /*v464*/, v208 /*v464*/, v209 /*v465*/
    dd 0xD7210051, 0x0002A752   ; v_cvt_pk_norm_i16_f32 v81 /*v337*/, v82 /*v338*/, v83 /*v339*/
    dd 0xD72100D1, 0x0003A7D2   ; v_cvt_pk_norm_i16_f32 v209 /*v465*/, v210 /*v466*/, v211 /*v467*/
    dd 0xCC1FC058, 0x1C38C558   ; v_pk_fma_f32 v[88:89] /*v[344:345]*/, v[88:89] /*v[344:345]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D8, 0x1FB0C5D8   ; v_pk_fma_f32 v[216:217] /*v[472:473]*/, v[216:217] /*v[472:473]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC05A, 0x1C38C55A   ; v_pk_fma_f32 v[90:91] /*v[346:347]*/, v[90:91] /*v[346:347]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0DA, 0x1FB0C5DA   ; v_pk_fma_f32 v[218:219] /*v[474:475]*/, v[218:219] /*v[474:475]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210052, 0x0002AB54   ; v_cvt_pk_norm_i16_f32 v82 /*v338*/, v84 /*v340*/, v85 /*v341*/
    dd 0xD72100D2, 0x0003ABD4   ; v_cvt_pk_norm_i16_f32 v210 /*v466*/, v212 /*v468*/, v213 /*v469*/
    dd 0xD7210053, 0x0002AF56   ; v_cvt_pk_norm_i16_f32 v83 /*v339*/, v86 /*v342*/, v87 /*v343*/
    dd 0xD72100D3, 0x0003AFD6   ; v_cvt_pk_norm_i16_f32 v211 /*v467*/, v214 /*v470*/, v215 /*v471*/
    dd 0xCC1FC05C, 0x1C38C55C   ; v_pk_fma_f32 v[92:93] /*v[348:349]*/, v[92:93] /*v[348:349]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0DC, 0x1FB0C5DC   ; v_pk_fma_f32 v[220:221] /*v[476:477]*/, v[220:221] /*v[476:477]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC05E, 0x1C38C55E   ; v_pk_fma_f32 v[94:95] /*v[350:351]*/, v[94:95] /*v[350:351]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0DE, 0x1FB0C5DE   ; v_pk_fma_f32 v[222:223] /*v[478:479]*/, v[222:223] /*v[478:479]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210058, 0x0002B358   ; v_cvt_pk_norm_i16_f32 v88 /*v344*/, v88 /*v344*/, v89 /*v345*/
    dd 0xD72100D8, 0x0003B3D8   ; v_cvt_pk_norm_i16_f32 v216 /*v472*/, v216 /*v472*/, v217 /*v473*/
    dd 0xD7210059, 0x0002B75A   ; v_cvt_pk_norm_i16_f32 v89 /*v345*/, v90 /*v346*/, v91 /*v347*/
    dd 0xD72100D9, 0x0003B7DA   ; v_cvt_pk_norm_i16_f32 v217 /*v473*/, v218 /*v474*/, v219 /*v475*/
    dd 0xCC1FC060, 0x1C38C560   ; v_pk_fma_f32 v[96:97] /*v[352:353]*/, v[96:97] /*v[352:353]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0E0, 0x1FB0C5E0   ; v_pk_fma_f32 v[224:225] /*v[480:481]*/, v[224:225] /*v[480:481]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC062, 0x1C38C562   ; v_pk_fma_f32 v[98:99] /*v[354:355]*/, v[98:99] /*v[354:355]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0E2, 0x1FB0C5E2   ; v_pk_fma_f32 v[226:227] /*v[482:483]*/, v[226:227] /*v[482:483]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD721005A, 0x0002BB5C   ; v_cvt_pk_norm_i16_f32 v90 /*v346*/, v92 /*v348*/, v93 /*v349*/
    dd 0xD72100DA, 0x0003BBDC   ; v_cvt_pk_norm_i16_f32 v218 /*v474*/, v220 /*v476*/, v221 /*v477*/
    dd 0xD721005B, 0x0002BF5E   ; v_cvt_pk_norm_i16_f32 v91 /*v347*/, v94 /*v350*/, v95 /*v351*/
    dd 0xD72100DB, 0x0003BFDE   ; v_cvt_pk_norm_i16_f32 v219 /*v475*/, v222 /*v478*/, v223 /*v479*/
    dd 0xCC1FC064, 0x1C38C564   ; v_pk_fma_f32 v[100:101] /*v[356:357]*/, v[100:101] /*v[356:357]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0E4, 0x1FB0C5E4   ; v_pk_fma_f32 v[228:229] /*v[484:485]*/, v[228:229] /*v[484:485]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC066, 0x1C38C566   ; v_pk_fma_f32 v[102:103] /*v[358:359]*/, v[102:103] /*v[358:359]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0E6, 0x1FB0C5E6   ; v_pk_fma_f32 v[230:231] /*v[486:487]*/, v[230:231] /*v[486:487]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210060, 0x0002C360   ; v_cvt_pk_norm_i16_f32 v96 /*v352*/, v96 /*v352*/, v97 /*v353*/
    dd 0xD72100E0, 0x0003C3E0   ; v_cvt_pk_norm_i16_f32 v224 /*v480*/, v224 /*v480*/, v225 /*v481*/
    dd 0xD7210061, 0x0002C762   ; v_cvt_pk_norm_i16_f32 v97 /*v353*/, v98 /*v354*/, v99 /*v355*/
    dd 0xD72100E1, 0x0003C7E2   ; v_cvt_pk_norm_i16_f32 v225 /*v481*/, v226 /*v482*/, v227 /*v483*/
    dd 0xD7210062, 0x0002CB64   ; v_cvt_pk_norm_i16_f32 v98 /*v354*/, v100 /*v356*/, v101 /*v357*/
    dd 0xD72100E2, 0x0003CBE4   ; v_cvt_pk_norm_i16_f32 v226 /*v482*/, v228 /*v484*/, v229 /*v485*/
    dd 0xD7210063, 0x0002CF66   ; v_cvt_pk_norm_i16_f32 v99 /*v355*/, v102 /*v358*/, v103 /*v359*/
    dd 0xD72100E3, 0x0003CFE6   ; v_cvt_pk_norm_i16_f32 v227 /*v483*/, v230 /*v486*/, v231 /*v487*/
    dd 0xD6C40048, 0x0001E548   ; v_cvt_scalef32_pk8_fp8_f16 v[72:73] /*v[328:329]*/, v[72:75] /*v[328:331]*/, 1.0
    dd 0xD6C400C8, 0x0001E5C8   ; v_cvt_scalef32_pk8_fp8_f16 v[200:201] /*v[456:457]*/, v[200:203] /*v[456:459]*/, 1.0
    dd 0xD6C4004A, 0x0001E550   ; v_cvt_scalef32_pk8_fp8_f16 v[74:75] /*v[330:331]*/, v[80:83] /*v[336:339]*/, 1.0
    dd 0xD6C400CA, 0x0001E5D0   ; v_cvt_scalef32_pk8_fp8_f16 v[202:203] /*v[458:459]*/, v[208:211] /*v[464:467]*/, 1.0
    dd 0xD6C4004C, 0x0001E558   ; v_cvt_scalef32_pk8_fp8_f16 v[76:77] /*v[332:333]*/, v[88:91] /*v[344:347]*/, 1.0
    dd 0xD6C400CC, 0x0001E5D8   ; v_cvt_scalef32_pk8_fp8_f16 v[204:205] /*v[460:461]*/, v[216:219] /*v[472:475]*/, 1.0
    dd 0xD6C4004E, 0x0001E560   ; v_cvt_scalef32_pk8_fp8_f16 v[78:79] /*v[334:335]*/, v[96:99] /*v[352:355]*/, 1.0
    dd 0xD6C400CE, 0x0001E5E0   ; v_cvt_scalef32_pk8_fp8_f16 v[206:207] /*v[462:463]*/, v[224:227] /*v[480:483]*/, 1.0
    dd 0xCC6A2050, 0x1A0291F6   ; v_wmma_f32_16x16x64_fp8_fp8 v[80:87] /*v[336:343]*/, v[246:253] /*v[502:509]*/, v[72:79] /*v[328:335]*/, 0 matrix_a_reuse
    dd 0xCC6A00D0, 0x1A0391F6   ; v_wmma_f32_16x16x64_fp8_fp8 v[208:215] /*v[464:471]*/, v[246:253] /*v[502:509]*/, v[200:207] /*v[456:463]*/, 0
    dd 0xBF860000   ; s_set_vgpr_msb 0
    dd 0xBFA00000 | ((((L_4f08 - $) - 4) >> 2) & 0xFFFF)   ; s_branch L_4f08
L_4cb0:
    dd 0xBF860055   ; s_set_vgpr_msb 0x55
    dd 0xCC1FC048, 0x1C38C548   ; v_pk_fma_f32 v[72:73] /*v[328:329]*/, v[72:73] /*v[328:329]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0C8, 0x1FB0C5C8   ; v_pk_fma_f32 v[200:201] /*v[456:457]*/, v[200:201] /*v[456:457]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC04A, 0x1C38C54A   ; v_pk_fma_f32 v[74:75] /*v[330:331]*/, v[74:75] /*v[330:331]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0CA, 0x1FB0C5CA   ; v_pk_fma_f32 v[202:203] /*v[458:459]*/, v[202:203] /*v[458:459]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC04C, 0x1C38C54C   ; v_pk_fma_f32 v[76:77] /*v[332:333]*/, v[76:77] /*v[332:333]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0CC, 0x1FB0C5CC   ; v_pk_fma_f32 v[204:205] /*v[460:461]*/, v[204:205] /*v[460:461]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC04E, 0x1C38C54E   ; v_pk_fma_f32 v[78:79] /*v[334:335]*/, v[78:79] /*v[334:335]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0CE, 0x1FB0C5CE   ; v_pk_fma_f32 v[206:207] /*v[462:463]*/, v[206:207] /*v[462:463]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210048, 0x00029348   ; v_cvt_pk_norm_i16_f32 v72 /*v328*/, v72 /*v328*/, v73 /*v329*/
    dd 0xD72100C8, 0x000393C8   ; v_cvt_pk_norm_i16_f32 v200 /*v456*/, v200 /*v456*/, v201 /*v457*/
    dd 0xD7210049, 0x0002974A   ; v_cvt_pk_norm_i16_f32 v73 /*v329*/, v74 /*v330*/, v75 /*v331*/
    dd 0xD72100C9, 0x000397CA   ; v_cvt_pk_norm_i16_f32 v201 /*v457*/, v202 /*v458*/, v203 /*v459*/
    dd 0xCC1FC050, 0x1C38C550   ; v_pk_fma_f32 v[80:81] /*v[336:337]*/, v[80:81] /*v[336:337]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D0, 0x1FB0C5D0   ; v_pk_fma_f32 v[208:209] /*v[464:465]*/, v[208:209] /*v[464:465]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC052, 0x1C38C552   ; v_pk_fma_f32 v[82:83] /*v[338:339]*/, v[82:83] /*v[338:339]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D2, 0x1FB0C5D2   ; v_pk_fma_f32 v[210:211] /*v[466:467]*/, v[210:211] /*v[466:467]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD721004A, 0x00029B4C   ; v_cvt_pk_norm_i16_f32 v74 /*v330*/, v76 /*v332*/, v77 /*v333*/
    dd 0xD72100CA, 0x00039BCC   ; v_cvt_pk_norm_i16_f32 v202 /*v458*/, v204 /*v460*/, v205 /*v461*/
    dd 0xD721004B, 0x00029F4E   ; v_cvt_pk_norm_i16_f32 v75 /*v331*/, v78 /*v334*/, v79 /*v335*/
    dd 0xD72100CB, 0x00039FCE   ; v_cvt_pk_norm_i16_f32 v203 /*v459*/, v206 /*v462*/, v207 /*v463*/
    dd 0xCC1FC054, 0x1C38C554   ; v_pk_fma_f32 v[84:85] /*v[340:341]*/, v[84:85] /*v[340:341]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D4, 0x1FB0C5D4   ; v_pk_fma_f32 v[212:213] /*v[468:469]*/, v[212:213] /*v[468:469]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC056, 0x1C38C556   ; v_pk_fma_f32 v[86:87] /*v[342:343]*/, v[86:87] /*v[342:343]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D6, 0x1FB0C5D6   ; v_pk_fma_f32 v[214:215] /*v[470:471]*/, v[214:215] /*v[470:471]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210050, 0x0002A350   ; v_cvt_pk_norm_i16_f32 v80 /*v336*/, v80 /*v336*/, v81 /*v337*/
    dd 0xD72100D0, 0x0003A3D0   ; v_cvt_pk_norm_i16_f32 v208 /*v464*/, v208 /*v464*/, v209 /*v465*/
    dd 0xD7210051, 0x0002A752   ; v_cvt_pk_norm_i16_f32 v81 /*v337*/, v82 /*v338*/, v83 /*v339*/
    dd 0xD72100D1, 0x0003A7D2   ; v_cvt_pk_norm_i16_f32 v209 /*v465*/, v210 /*v466*/, v211 /*v467*/
    dd 0xCC1FC058, 0x1C38C558   ; v_pk_fma_f32 v[88:89] /*v[344:345]*/, v[88:89] /*v[344:345]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D8, 0x1FB0C5D8   ; v_pk_fma_f32 v[216:217] /*v[472:473]*/, v[216:217] /*v[472:473]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC05A, 0x1C38C55A   ; v_pk_fma_f32 v[90:91] /*v[346:347]*/, v[90:91] /*v[346:347]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0DA, 0x1FB0C5DA   ; v_pk_fma_f32 v[218:219] /*v[474:475]*/, v[218:219] /*v[474:475]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210052, 0x0002AB54   ; v_cvt_pk_norm_i16_f32 v82 /*v338*/, v84 /*v340*/, v85 /*v341*/
    dd 0xD72100D2, 0x0003ABD4   ; v_cvt_pk_norm_i16_f32 v210 /*v466*/, v212 /*v468*/, v213 /*v469*/
    dd 0xD7210053, 0x0002AF56   ; v_cvt_pk_norm_i16_f32 v83 /*v339*/, v86 /*v342*/, v87 /*v343*/
    dd 0xD72100D3, 0x0003AFD6   ; v_cvt_pk_norm_i16_f32 v211 /*v467*/, v214 /*v470*/, v215 /*v471*/
    dd 0xCC1FC05C, 0x1C38C55C   ; v_pk_fma_f32 v[92:93] /*v[348:349]*/, v[92:93] /*v[348:349]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0DC, 0x1FB0C5DC   ; v_pk_fma_f32 v[220:221] /*v[476:477]*/, v[220:221] /*v[476:477]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC05E, 0x1C38C55E   ; v_pk_fma_f32 v[94:95] /*v[350:351]*/, v[94:95] /*v[350:351]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0DE, 0x1FB0C5DE   ; v_pk_fma_f32 v[222:223] /*v[478:479]*/, v[222:223] /*v[478:479]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210058, 0x0002B358   ; v_cvt_pk_norm_i16_f32 v88 /*v344*/, v88 /*v344*/, v89 /*v345*/
    dd 0xD72100D8, 0x0003B3D8   ; v_cvt_pk_norm_i16_f32 v216 /*v472*/, v216 /*v472*/, v217 /*v473*/
    dd 0xD7210059, 0x0002B75A   ; v_cvt_pk_norm_i16_f32 v89 /*v345*/, v90 /*v346*/, v91 /*v347*/
    dd 0xD72100D9, 0x0003B7DA   ; v_cvt_pk_norm_i16_f32 v217 /*v473*/, v218 /*v474*/, v219 /*v475*/
    dd 0xCC1FC060, 0x1C38C560   ; v_pk_fma_f32 v[96:97] /*v[352:353]*/, v[96:97] /*v[352:353]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0E0, 0x1FB0C5E0   ; v_pk_fma_f32 v[224:225] /*v[480:481]*/, v[224:225] /*v[480:481]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC062, 0x1C38C562   ; v_pk_fma_f32 v[98:99] /*v[354:355]*/, v[98:99] /*v[354:355]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0E2, 0x1FB0C5E2   ; v_pk_fma_f32 v[226:227] /*v[482:483]*/, v[226:227] /*v[482:483]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD721005A, 0x0002BB5C   ; v_cvt_pk_norm_i16_f32 v90 /*v346*/, v92 /*v348*/, v93 /*v349*/
    dd 0xD72100DA, 0x0003BBDC   ; v_cvt_pk_norm_i16_f32 v218 /*v474*/, v220 /*v476*/, v221 /*v477*/
    dd 0xD721005B, 0x0002BF5E   ; v_cvt_pk_norm_i16_f32 v91 /*v347*/, v94 /*v350*/, v95 /*v351*/
    dd 0xD72100DB, 0x0003BFDE   ; v_cvt_pk_norm_i16_f32 v219 /*v475*/, v222 /*v478*/, v223 /*v479*/
    dd 0xCC1FC064, 0x1C38C564   ; v_pk_fma_f32 v[100:101] /*v[356:357]*/, v[100:101] /*v[356:357]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0E4, 0x1FB0C5E4   ; v_pk_fma_f32 v[228:229] /*v[484:485]*/, v[228:229] /*v[484:485]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC066, 0x1C38C566   ; v_pk_fma_f32 v[102:103] /*v[358:359]*/, v[102:103] /*v[358:359]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0E6, 0x1FB0C5E6   ; v_pk_fma_f32 v[230:231] /*v[486:487]*/, v[230:231] /*v[486:487]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210060, 0x0002C360   ; v_cvt_pk_norm_i16_f32 v96 /*v352*/, v96 /*v352*/, v97 /*v353*/
    dd 0xD72100E0, 0x0003C3E0   ; v_cvt_pk_norm_i16_f32 v224 /*v480*/, v224 /*v480*/, v225 /*v481*/
    dd 0xD7210061, 0x0002C762   ; v_cvt_pk_norm_i16_f32 v97 /*v353*/, v98 /*v354*/, v99 /*v355*/
    dd 0xD72100E1, 0x0003C7E2   ; v_cvt_pk_norm_i16_f32 v225 /*v481*/, v226 /*v482*/, v227 /*v483*/
    dd 0xD7210062, 0x0002CB64   ; v_cvt_pk_norm_i16_f32 v98 /*v354*/, v100 /*v356*/, v101 /*v357*/
    dd 0xD72100E2, 0x0003CBE4   ; v_cvt_pk_norm_i16_f32 v226 /*v482*/, v228 /*v484*/, v229 /*v485*/
    dd 0xD7210063, 0x0002CF66   ; v_cvt_pk_norm_i16_f32 v99 /*v355*/, v102 /*v358*/, v103 /*v359*/
    dd 0xD72100E3, 0x0003CFE6   ; v_cvt_pk_norm_i16_f32 v227 /*v483*/, v230 /*v486*/, v231 /*v487*/
    dd 0xD6C40048, 0x0001E548   ; v_cvt_scalef32_pk8_fp8_f16 v[72:73] /*v[328:329]*/, v[72:75] /*v[328:331]*/, 1.0
    dd 0xD6C400C8, 0x0001E5C8   ; v_cvt_scalef32_pk8_fp8_f16 v[200:201] /*v[456:457]*/, v[200:203] /*v[456:459]*/, 1.0
    dd 0xD6C4004A, 0x0001E550   ; v_cvt_scalef32_pk8_fp8_f16 v[74:75] /*v[330:331]*/, v[80:83] /*v[336:339]*/, 1.0
    dd 0xD6C400CA, 0x0001E5D0   ; v_cvt_scalef32_pk8_fp8_f16 v[202:203] /*v[458:459]*/, v[208:211] /*v[464:467]*/, 1.0
    dd 0xD6C4004C, 0x0001E558   ; v_cvt_scalef32_pk8_fp8_f16 v[76:77] /*v[332:333]*/, v[88:91] /*v[344:347]*/, 1.0
    dd 0xD6C400CC, 0x0001E5D8   ; v_cvt_scalef32_pk8_fp8_f16 v[204:205] /*v[460:461]*/, v[216:219] /*v[472:475]*/, 1.0
    dd 0xD6C4004E, 0x0001E560   ; v_cvt_scalef32_pk8_fp8_f16 v[78:79] /*v[334:335]*/, v[96:99] /*v[352:355]*/, 1.0
    dd 0xD6C400CE, 0x0001E5E0   ; v_cvt_scalef32_pk8_fp8_f16 v[206:207] /*v[462:463]*/, v[224:227] /*v[480:483]*/, 1.0
    dd 0xCC6A2050, 0x1A0291F6   ; v_wmma_f32_16x16x64_fp8_fp8 v[80:87] /*v[336:343]*/, v[246:253] /*v[502:509]*/, v[72:79] /*v[328:335]*/, 0 matrix_a_reuse
    dd 0xCC6A00D0, 0x1A0391F6   ; v_wmma_f32_16x16x64_fp8_fp8 v[208:215] /*v[464:471]*/, v[246:253] /*v[502:509]*/, v[200:207] /*v[456:463]*/, 0
    dd 0xBF860000   ; s_set_vgpr_msb 0
L_4f08:
    dd 0x7E000000   ; v_nop
    dd 0x7E000000   ; v_nop
    dd 0x7E000000   ; v_nop
    dd 0x7E000000   ; v_nop
    dd 0xBFA00000 | ((((L_2948 - $) - 4) >> 2) & 0xFFFF)   ; s_branch L_2948
L_4f1c:
    dd 0xBEC800C1   ; s_mov_b32 s72, -1
    dd 0xD62A0010, 0x052A9348   ; v_max3_num_f32 v16, v72, v73, v74
    dd 0xD62A00EE, 0x072B93C8   ; v_max3_num_f32 v238, v200, v201, v202
    dd 0xD62A0011, 0x054AA350   ; v_max3_num_f32 v17, v80, v81, v82
    dd 0xD62A00EF, 0x074BA3D0   ; v_max3_num_f32 v239, v208, v209, v210
    dd 0xD62A0012, 0x056AB358   ; v_max3_num_f32 v18, v88, v89, v90
    dd 0xD62A00F0, 0x076BB3D8   ; v_max3_num_f32 v240, v216, v217, v218
    dd 0xD62A0013, 0x058AC360   ; v_max3_num_f32 v19, v96, v97, v98
    dd 0xD62A00F1, 0x078BC3E0   ; v_max3_num_f32 v241, v224, v225, v226
    dd 0xD62A0010, 0x05329710   ; v_max3_num_f32 v16, v16, v75, v76
    dd 0xD62A00EE, 0x073397EE   ; v_max3_num_f32 v238, v238, v203, v204
    dd 0xD62A0011, 0x0552A711   ; v_max3_num_f32 v17, v17, v83, v84
    dd 0xD62A00EF, 0x0753A7EF   ; v_max3_num_f32 v239, v239, v211, v212
    dd 0xD62A0012, 0x0572B712   ; v_max3_num_f32 v18, v18, v91, v92
    dd 0xD62A00F0, 0x0773B7F0   ; v_max3_num_f32 v240, v240, v219, v220
    dd 0xD62A0013, 0x0592C713   ; v_max3_num_f32 v19, v19, v99, v100
    dd 0xD62A00F1, 0x0793C7F1   ; v_max3_num_f32 v241, v241, v227, v228
    dd 0xD62A0010, 0x053A9B10   ; v_max3_num_f32 v16, v16, v77, v78
    dd 0xD62A00EE, 0x073B9BEE   ; v_max3_num_f32 v238, v238, v205, v206
    dd 0xD62A0011, 0x055AAB11   ; v_max3_num_f32 v17, v17, v85, v86
    dd 0xD62A00EF, 0x075BABEF   ; v_max3_num_f32 v239, v239, v213, v214
    dd 0xD62A0012, 0x057ABB12   ; v_max3_num_f32 v18, v18, v93, v94
    dd 0xD62A00F0, 0x077BBBF0   ; v_max3_num_f32 v240, v240, v221, v222
    dd 0xD62A0013, 0x059ACB13   ; v_max3_num_f32 v19, v19, v101, v102
    dd 0xD62A00F1, 0x079BCBF1   ; v_max3_num_f32 v241, v241, v229, v230
    dd 0xD62A0010, 0x055E9F10   ; v_max3_num_f32 v16, v16, v79, v87
    dd 0xD62A00EE, 0x075F9FEE   ; v_max3_num_f32 v238, v238, v207, v215
    dd 0xD62A0011, 0x059EBF11   ; v_max3_num_f32 v17, v17, v95, v103
    dd 0xD62A00EF, 0x079FBFEF   ; v_max3_num_f32 v239, v239, v223, v231
    dd 0xD62A0012, 0x04222712   ; v_max3_num_f32 v18, v18, v19, v8
    dd 0xD62A00F0, 0x07A3E3F0   ; v_max3_num_f32 v240, v240, v241, v232
    dd 0xD62A0010, 0x044A2310   ; v_max3_num_f32 v16, v16, v17, v18
    dd 0xD62A00EE, 0x07C3DFEE   ; v_max3_num_f32 v238, v238, v239, v240
    dd 0xD65C0011, 0x0154A910   ; v_permlanex16_b32 v17, v16, s84, s85
    dd 0xD65C00EF, 0x0154A9EE   ; v_permlanex16_b32 v239, v238, s84, s85
    dd 0x2C202310   ; v_max_num_f32_e32 v16, v16, v17
    dd 0x2DDDDFEE   ; v_max_num_f32_e32 v238, v238, v239
    dd 0xBEEA0048   ; s_mov_b32 vcc_lo, s72
    dd 0xD5030010, 0x0002206B   ; v_add_f32_e64 v16, vcc_hi, v16
    dd 0x02202108   ; v_cndmask_b32_e32 v16, v8, v16, vcc_lo
    dd 0x08242108   ; v_sub_f32_e32 v18, v8, v16
    dd 0xD5080012, 0x0002250A   ; v_mul_f32_e64 v18, v10, v18
    dd 0x7E1C4B12   ; v_exp_f32_e32 v14, v18
    dd 0xD508000C, 0x2002210A   ; v_mul_f32_e64 v12, -v10, v16
    dd 0x7E100310   ; v_mov_b32_e32 v8, v16
    dd 0x7E1A030C   ; v_mov_b32_e32 v13, v12
    dd 0x7E1E030E   ; v_mov_b32_e32 v15, v14
    dd 0xBEEA0048   ; s_mov_b32 vcc_lo, s72
    dd 0xD50300EE, 0x0003DC6B   ; v_add_f32_e64 v238, vcc_hi, v238
    dd 0x03DDDDE8   ; v_cndmask_b32_e32 v238, v232, v238, vcc_lo
    dd 0x09E1DDE8   ; v_sub_f32_e32 v240, v232, v238
    dd 0xD50800F0, 0x0003E10A   ; v_mul_f32_e64 v240, v10, v240
    dd 0x7FD84BF0   ; v_exp_f32_e32 v236, v240
    dd 0xD50800EA, 0x2003DD0A   ; v_mul_f32_e64 v234, -v10, v238
    dd 0x7FD003EE   ; v_mov_b32_e32 v232, v238
    dd 0x7FD603EA   ; v_mov_b32_e32 v235, v234
    dd 0x7FDA03EC   ; v_mov_b32_e32 v237, v236
    dd 0xCC280028, 0x18021D28   ; v_pk_mul_f32 v[40:41], v[40:41], v[14:15]
    dd 0xCC2800A8, 0x1803D9A8   ; v_pk_mul_f32 v[168:169], v[168:169], v[236:237]
    dd 0xCC28002A, 0x18021D2A   ; v_pk_mul_f32 v[42:43], v[42:43], v[14:15]
    dd 0xCC2800AA, 0x1803D9AA   ; v_pk_mul_f32 v[170:171], v[170:171], v[236:237]
    dd 0xCC28002C, 0x18021D2C   ; v_pk_mul_f32 v[44:45], v[44:45], v[14:15]
    dd 0xCC2800AC, 0x1803D9AC   ; v_pk_mul_f32 v[172:173], v[172:173], v[236:237]
    dd 0xCC28002E, 0x18021D2E   ; v_pk_mul_f32 v[46:47], v[46:47], v[14:15]
    dd 0xCC2800AE, 0x1803D9AE   ; v_pk_mul_f32 v[174:175], v[174:175], v[236:237]
    dd 0xCC280030, 0x18021D30   ; v_pk_mul_f32 v[48:49], v[48:49], v[14:15]
    dd 0xCC2800B0, 0x1803D9B0   ; v_pk_mul_f32 v[176:177], v[176:177], v[236:237]
    dd 0xCC280032, 0x18021D32   ; v_pk_mul_f32 v[50:51], v[50:51], v[14:15]
    dd 0xCC2800B2, 0x1803D9B2   ; v_pk_mul_f32 v[178:179], v[178:179], v[236:237]
    dd 0xCC280034, 0x18021D34   ; v_pk_mul_f32 v[52:53], v[52:53], v[14:15]
    dd 0xCC2800B4, 0x1803D9B4   ; v_pk_mul_f32 v[180:181], v[180:181], v[236:237]
    dd 0xCC280036, 0x18021D36   ; v_pk_mul_f32 v[54:55], v[54:55], v[14:15]
    dd 0xCC2800B6, 0x1803D9B6   ; v_pk_mul_f32 v[182:183], v[182:183], v[236:237]
    dd 0xCC280038, 0x18021D38   ; v_pk_mul_f32 v[56:57], v[56:57], v[14:15]
    dd 0xCC2800B8, 0x1803D9B8   ; v_pk_mul_f32 v[184:185], v[184:185], v[236:237]
    dd 0xCC28003A, 0x18021D3A   ; v_pk_mul_f32 v[58:59], v[58:59], v[14:15]
    dd 0xCC2800BA, 0x1803D9BA   ; v_pk_mul_f32 v[186:187], v[186:187], v[236:237]
    dd 0xCC28003C, 0x18021D3C   ; v_pk_mul_f32 v[60:61], v[60:61], v[14:15]
    dd 0xCC2800BC, 0x1803D9BC   ; v_pk_mul_f32 v[188:189], v[188:189], v[236:237]
    dd 0xCC28003E, 0x18021D3E   ; v_pk_mul_f32 v[62:63], v[62:63], v[14:15]
    dd 0xCC2800BE, 0x1803D9BE   ; v_pk_mul_f32 v[190:191], v[190:191], v[236:237]
    dd 0xCC280040, 0x18021D40   ; v_pk_mul_f32 v[64:65], v[64:65], v[14:15]
    dd 0xCC2800C0, 0x1803D9C0   ; v_pk_mul_f32 v[192:193], v[192:193], v[236:237]
    dd 0xCC280042, 0x18021D42   ; v_pk_mul_f32 v[66:67], v[66:67], v[14:15]
    dd 0xCC2800C2, 0x1803D9C2   ; v_pk_mul_f32 v[194:195], v[194:195], v[236:237]
    dd 0xCC280044, 0x18021D44   ; v_pk_mul_f32 v[68:69], v[68:69], v[14:15]
    dd 0xCC2800C4, 0x1803D9C4   ; v_pk_mul_f32 v[196:197], v[196:197], v[236:237]
    dd 0xCC280046, 0x18021D46   ; v_pk_mul_f32 v[70:71], v[70:71], v[14:15]
    dd 0xCC2800C6, 0x1803D9C6   ; v_pk_mul_f32 v[198:199], v[198:199], v[236:237]
    dd 0x102E1D17   ; v_mul_f32_e32 v23, v23, v14
    dd 0x101C18FF, 0x3D000100   ; v_mul_f32_e32 v14, 0x3d000100, v12
    dd 0x061C1CFF, 0x3F378B6F   ; v_add_f32_e32 v14, 0x3f378b6f, v14
    dd 0x7E1E030E   ; v_mov_b32_e32 v15, v14
    dd 0x11EBD9F5   ; v_mul_f32_e32 v245, v245, v236
    dd 0x11D9D4FF, 0x3D000100   ; v_mul_f32_e32 v236, 0x3d000100, v234
    dd 0x07D9D8FF, 0x3F378B6F   ; v_add_f32_e32 v236, 0x3f378b6f, v236
    dd 0x7FDA03EC   ; v_mov_b32_e32 v237, v236
    dd 0xCC1FC048, 0x1C38C548   ; v_pk_fma_f32 v[72:73], v[72:73], s[98:99], v[14:15] clamp
    dd 0xCC1FC0C8, 0x1FB0C5C8   ; v_pk_fma_f32 v[200:201], v[200:201], s[98:99], v[236:237] clamp
    dd 0xCC1FC04A, 0x1C38C54A   ; v_pk_fma_f32 v[74:75], v[74:75], s[98:99], v[14:15] clamp
    dd 0xCC1FC0CA, 0x1FB0C5CA   ; v_pk_fma_f32 v[202:203], v[202:203], s[98:99], v[236:237] clamp
    dd 0xCC1FC04C, 0x1C38C54C   ; v_pk_fma_f32 v[76:77], v[76:77], s[98:99], v[14:15] clamp
    dd 0xCC1FC0CC, 0x1FB0C5CC   ; v_pk_fma_f32 v[204:205], v[204:205], s[98:99], v[236:237] clamp
    dd 0xCC1FC04E, 0x1C38C54E   ; v_pk_fma_f32 v[78:79], v[78:79], s[98:99], v[14:15] clamp
    dd 0xCC1FC0CE, 0x1FB0C5CE   ; v_pk_fma_f32 v[206:207], v[206:207], s[98:99], v[236:237] clamp
    dd 0xD7210048, 0x00029348   ; v_cvt_pk_norm_i16_f32 v72, v72, v73
    dd 0xD72100C8, 0x000393C8   ; v_cvt_pk_norm_i16_f32 v200, v200, v201
    dd 0xD7210049, 0x0002974A   ; v_cvt_pk_norm_i16_f32 v73, v74, v75
    dd 0xD72100C9, 0x000397CA   ; v_cvt_pk_norm_i16_f32 v201, v202, v203
    dd 0xCC1FC050, 0x1C38C550   ; v_pk_fma_f32 v[80:81], v[80:81], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D0, 0x1FB0C5D0   ; v_pk_fma_f32 v[208:209], v[208:209], s[98:99], v[236:237] clamp
    dd 0xCC1FC052, 0x1C38C552   ; v_pk_fma_f32 v[82:83], v[82:83], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D2, 0x1FB0C5D2   ; v_pk_fma_f32 v[210:211], v[210:211], s[98:99], v[236:237] clamp
    dd 0xD721004A, 0x00029B4C   ; v_cvt_pk_norm_i16_f32 v74, v76, v77
    dd 0xD72100CA, 0x00039BCC   ; v_cvt_pk_norm_i16_f32 v202, v204, v205
    dd 0xD721004B, 0x00029F4E   ; v_cvt_pk_norm_i16_f32 v75, v78, v79
    dd 0xD72100CB, 0x00039FCE   ; v_cvt_pk_norm_i16_f32 v203, v206, v207
    dd 0xCC1FC054, 0x1C38C554   ; v_pk_fma_f32 v[84:85], v[84:85], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D4, 0x1FB0C5D4   ; v_pk_fma_f32 v[212:213], v[212:213], s[98:99], v[236:237] clamp
    dd 0xCC1FC056, 0x1C38C556   ; v_pk_fma_f32 v[86:87], v[86:87], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D6, 0x1FB0C5D6   ; v_pk_fma_f32 v[214:215], v[214:215], s[98:99], v[236:237] clamp
    dd 0xD7210050, 0x0002A350   ; v_cvt_pk_norm_i16_f32 v80, v80, v81
    dd 0xD72100D0, 0x0003A3D0   ; v_cvt_pk_norm_i16_f32 v208, v208, v209
    dd 0xD7210051, 0x0002A752   ; v_cvt_pk_norm_i16_f32 v81, v82, v83
    dd 0xD72100D1, 0x0003A7D2   ; v_cvt_pk_norm_i16_f32 v209, v210, v211
    dd 0xCC1FC058, 0x1C38C558   ; v_pk_fma_f32 v[88:89], v[88:89], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D8, 0x1FB0C5D8   ; v_pk_fma_f32 v[216:217], v[216:217], s[98:99], v[236:237] clamp
    dd 0xCC1FC05A, 0x1C38C55A   ; v_pk_fma_f32 v[90:91], v[90:91], s[98:99], v[14:15] clamp
    dd 0xCC1FC0DA, 0x1FB0C5DA   ; v_pk_fma_f32 v[218:219], v[218:219], s[98:99], v[236:237] clamp
    dd 0xD7210052, 0x0002AB54   ; v_cvt_pk_norm_i16_f32 v82, v84, v85
    dd 0xD72100D2, 0x0003ABD4   ; v_cvt_pk_norm_i16_f32 v210, v212, v213
    dd 0xD7210053, 0x0002AF56   ; v_cvt_pk_norm_i16_f32 v83, v86, v87
    dd 0xD72100D3, 0x0003AFD6   ; v_cvt_pk_norm_i16_f32 v211, v214, v215
    dd 0xCC1FC05C, 0x1C38C55C   ; v_pk_fma_f32 v[92:93], v[92:93], s[98:99], v[14:15] clamp
    dd 0xCC1FC0DC, 0x1FB0C5DC   ; v_pk_fma_f32 v[220:221], v[220:221], s[98:99], v[236:237] clamp
    dd 0xCC1FC05E, 0x1C38C55E   ; v_pk_fma_f32 v[94:95], v[94:95], s[98:99], v[14:15] clamp
    dd 0xCC1FC0DE, 0x1FB0C5DE   ; v_pk_fma_f32 v[222:223], v[222:223], s[98:99], v[236:237] clamp
    dd 0xD7210058, 0x0002B358   ; v_cvt_pk_norm_i16_f32 v88, v88, v89
    dd 0xD72100D8, 0x0003B3D8   ; v_cvt_pk_norm_i16_f32 v216, v216, v217
    dd 0xD7210059, 0x0002B75A   ; v_cvt_pk_norm_i16_f32 v89, v90, v91
    dd 0xD72100D9, 0x0003B7DA   ; v_cvt_pk_norm_i16_f32 v217, v218, v219
    dd 0xCC1FC060, 0x1C38C560   ; v_pk_fma_f32 v[96:97], v[96:97], s[98:99], v[14:15] clamp
    dd 0xCC1FC0E0, 0x1FB0C5E0   ; v_pk_fma_f32 v[224:225], v[224:225], s[98:99], v[236:237] clamp
    dd 0xCC1FC062, 0x1C38C562   ; v_pk_fma_f32 v[98:99], v[98:99], s[98:99], v[14:15] clamp
    dd 0xCC1FC0E2, 0x1FB0C5E2   ; v_pk_fma_f32 v[226:227], v[226:227], s[98:99], v[236:237] clamp
    dd 0xD721005A, 0x0002BB5C   ; v_cvt_pk_norm_i16_f32 v90, v92, v93
    dd 0xD72100DA, 0x0003BBDC   ; v_cvt_pk_norm_i16_f32 v218, v220, v221
    dd 0xD721005B, 0x0002BF5E   ; v_cvt_pk_norm_i16_f32 v91, v94, v95
    dd 0xD72100DB, 0x0003BFDE   ; v_cvt_pk_norm_i16_f32 v219, v222, v223
    dd 0xCC1FC064, 0x1C38C564   ; v_pk_fma_f32 v[100:101], v[100:101], s[98:99], v[14:15] clamp
    dd 0xCC1FC0E4, 0x1FB0C5E4   ; v_pk_fma_f32 v[228:229], v[228:229], s[98:99], v[236:237] clamp
    dd 0xCC1FC066, 0x1C38C566   ; v_pk_fma_f32 v[102:103], v[102:103], s[98:99], v[14:15] clamp
    dd 0xCC1FC0E6, 0x1FB0C5E6   ; v_pk_fma_f32 v[230:231], v[230:231], s[98:99], v[236:237] clamp
    dd 0xD7210060, 0x0002C360   ; v_cvt_pk_norm_i16_f32 v96, v96, v97
    dd 0xD72100E0, 0x0003C3E0   ; v_cvt_pk_norm_i16_f32 v224, v224, v225
    dd 0xD7210061, 0x0002C762   ; v_cvt_pk_norm_i16_f32 v97, v98, v99
    dd 0xD72100E1, 0x0003C7E2   ; v_cvt_pk_norm_i16_f32 v225, v226, v227
    dd 0xD7210062, 0x0002CB64   ; v_cvt_pk_norm_i16_f32 v98, v100, v101
    dd 0xD72100E2, 0x0003CBE4   ; v_cvt_pk_norm_i16_f32 v226, v228, v229
    dd 0xD7210063, 0x0002CF66   ; v_cvt_pk_norm_i16_f32 v99, v102, v103
    dd 0xD72100E3, 0x0003CFE6   ; v_cvt_pk_norm_i16_f32 v227, v230, v231
    dd 0xD6C40048, 0x0001E548   ; v_cvt_scalef32_pk8_fp8_f16 v[72:73], v[72:75], 1.0
    dd 0xD6C400C8, 0x0001E5C8   ; v_cvt_scalef32_pk8_fp8_f16 v[200:201], v[200:203], 1.0
    dd 0xD6C4004A, 0x0001E550   ; v_cvt_scalef32_pk8_fp8_f16 v[74:75], v[80:83], 1.0
    dd 0xD6C400CA, 0x0001E5D0   ; v_cvt_scalef32_pk8_fp8_f16 v[202:203], v[208:211], 1.0
    dd 0xD6C4004C, 0x0001E558   ; v_cvt_scalef32_pk8_fp8_f16 v[76:77], v[88:91], 1.0
    dd 0xD6C400CC, 0x0001E5D8   ; v_cvt_scalef32_pk8_fp8_f16 v[204:205], v[216:219], 1.0
    dd 0xD6C4004E, 0x0001E560   ; v_cvt_scalef32_pk8_fp8_f16 v[78:79], v[96:99], 1.0
    dd 0xD6C400CE, 0x0001E5E0   ; v_cvt_scalef32_pk8_fp8_f16 v[206:207], v[224:227], 1.0
    dd 0xCC6A2050, 0x1A0291F6   ; v_wmma_f32_16x16x64_fp8_fp8 v[80:87], v[246:253], v[72:79], 0 matrix_a_reuse
    dd 0xCC6A00D0, 0x1A0391F6   ; v_wmma_f32_16x16x64_fp8_fp8 v[208:215], v[246:253], v[200:207], 0
    dd 0xBF860055   ; s_set_vgpr_msb 0x55
    dd 0xD62A0010, 0x052A9348   ; v_max3_num_f32 v16 /*v272*/, v72 /*v328*/, v73 /*v329*/, v74 /*v330*/
    dd 0xD62A00EE, 0x072B93C8   ; v_max3_num_f32 v238 /*v494*/, v200 /*v456*/, v201 /*v457*/, v202 /*v458*/
    dd 0xD62A0011, 0x054AA350   ; v_max3_num_f32 v17 /*v273*/, v80 /*v336*/, v81 /*v337*/, v82 /*v338*/
    dd 0xD62A00EF, 0x074BA3D0   ; v_max3_num_f32 v239 /*v495*/, v208 /*v464*/, v209 /*v465*/, v210 /*v466*/
    dd 0xD62A0012, 0x056AB358   ; v_max3_num_f32 v18 /*v274*/, v88 /*v344*/, v89 /*v345*/, v90 /*v346*/
    dd 0xD62A00F0, 0x076BB3D8   ; v_max3_num_f32 v240 /*v496*/, v216 /*v472*/, v217 /*v473*/, v218 /*v474*/
    dd 0xD62A0013, 0x058AC360   ; v_max3_num_f32 v19 /*v275*/, v96 /*v352*/, v97 /*v353*/, v98 /*v354*/
    dd 0xD62A00F1, 0x078BC3E0   ; v_max3_num_f32 v241 /*v497*/, v224 /*v480*/, v225 /*v481*/, v226 /*v482*/
    dd 0xD62A0010, 0x05329710   ; v_max3_num_f32 v16 /*v272*/, v16 /*v272*/, v75 /*v331*/, v76 /*v332*/
    dd 0xD62A00EE, 0x073397EE   ; v_max3_num_f32 v238 /*v494*/, v238 /*v494*/, v203 /*v459*/, v204 /*v460*/
    dd 0xD62A0011, 0x0552A711   ; v_max3_num_f32 v17 /*v273*/, v17 /*v273*/, v83 /*v339*/, v84 /*v340*/
    dd 0xD62A00EF, 0x0753A7EF   ; v_max3_num_f32 v239 /*v495*/, v239 /*v495*/, v211 /*v467*/, v212 /*v468*/
    dd 0xD62A0012, 0x0572B712   ; v_max3_num_f32 v18 /*v274*/, v18 /*v274*/, v91 /*v347*/, v92 /*v348*/
    dd 0xD62A00F0, 0x0773B7F0   ; v_max3_num_f32 v240 /*v496*/, v240 /*v496*/, v219 /*v475*/, v220 /*v476*/
    dd 0xD62A0013, 0x0592C713   ; v_max3_num_f32 v19 /*v275*/, v19 /*v275*/, v99 /*v355*/, v100 /*v356*/
    dd 0xD62A00F1, 0x0793C7F1   ; v_max3_num_f32 v241 /*v497*/, v241 /*v497*/, v227 /*v483*/, v228 /*v484*/
    dd 0xD62A0010, 0x053A9B10   ; v_max3_num_f32 v16 /*v272*/, v16 /*v272*/, v77 /*v333*/, v78 /*v334*/
    dd 0xD62A00EE, 0x073B9BEE   ; v_max3_num_f32 v238 /*v494*/, v238 /*v494*/, v205 /*v461*/, v206 /*v462*/
    dd 0xD62A0011, 0x055AAB11   ; v_max3_num_f32 v17 /*v273*/, v17 /*v273*/, v85 /*v341*/, v86 /*v342*/
    dd 0xD62A00EF, 0x075BABEF   ; v_max3_num_f32 v239 /*v495*/, v239 /*v495*/, v213 /*v469*/, v214 /*v470*/
    dd 0xD62A0012, 0x057ABB12   ; v_max3_num_f32 v18 /*v274*/, v18 /*v274*/, v93 /*v349*/, v94 /*v350*/
    dd 0xD62A00F0, 0x077BBBF0   ; v_max3_num_f32 v240 /*v496*/, v240 /*v496*/, v221 /*v477*/, v222 /*v478*/
    dd 0xD62A0013, 0x059ACB13   ; v_max3_num_f32 v19 /*v275*/, v19 /*v275*/, v101 /*v357*/, v102 /*v358*/
    dd 0xD62A00F1, 0x079BCBF1   ; v_max3_num_f32 v241 /*v497*/, v241 /*v497*/, v229 /*v485*/, v230 /*v486*/
    dd 0xD62A0010, 0x055E9F10   ; v_max3_num_f32 v16 /*v272*/, v16 /*v272*/, v79 /*v335*/, v87 /*v343*/
    dd 0xD62A00EE, 0x075F9FEE   ; v_max3_num_f32 v238 /*v494*/, v238 /*v494*/, v207 /*v463*/, v215 /*v471*/
    dd 0xD62A0011, 0x059EBF11   ; v_max3_num_f32 v17 /*v273*/, v17 /*v273*/, v95 /*v351*/, v103 /*v359*/
    dd 0xD62A00EF, 0x079FBFEF   ; v_max3_num_f32 v239 /*v495*/, v239 /*v495*/, v223 /*v479*/, v231 /*v487*/
    dd 0xD62A0012, 0x04222712   ; v_max3_num_f32 v18 /*v274*/, v18 /*v274*/, v19 /*v275*/, v8 /*v264*/
    dd 0xD62A00F0, 0x07A3E3F0   ; v_max3_num_f32 v240 /*v496*/, v240 /*v496*/, v241 /*v497*/, v232 /*v488*/
    dd 0xD62A0010, 0x044A2310   ; v_max3_num_f32 v16 /*v272*/, v16 /*v272*/, v17 /*v273*/, v18 /*v274*/
    dd 0xD62A00EE, 0x07C3DFEE   ; v_max3_num_f32 v238 /*v494*/, v238 /*v494*/, v239 /*v495*/, v240 /*v496*/
    dd 0xD65C0011, 0x0154A910   ; v_permlanex16_b32 v17 /*v273*/, v16 /*v272*/, s84, s85
    dd 0xD65C00EF, 0x0154A9EE   ; v_permlanex16_b32 v239 /*v495*/, v238 /*v494*/, s84, s85
    dd 0x2C202310   ; v_max_num_f32_e32 v16 /*v272*/, v16 /*v272*/, v17 /*v273*/
    dd 0x2DDDDFEE   ; v_max_num_f32_e32 v238 /*v494*/, v238 /*v494*/, v239 /*v495*/
    dd 0xBEEA0048   ; s_mov_b32 vcc_lo, s72
    dd 0xD5030010, 0x0002206B   ; v_add_f32_e64 v16 /*v272*/, vcc_hi, v16 /*v272*/
    dd 0x02202108   ; v_cndmask_b32_e32 v16 /*v272*/, v8 /*v264*/, v16 /*v272*/, vcc_lo
    dd 0x08242108   ; v_sub_f32_e32 v18 /*v274*/, v8 /*v264*/, v16 /*v272*/
    dd 0xD5080012, 0x0002250A   ; v_mul_f32_e64 v18 /*v274*/, v10 /*v266*/, v18 /*v274*/
    dd 0x7E1C4B12   ; v_exp_f32_e32 v14 /*v270*/, v18 /*v274*/
    dd 0xD508000C, 0x2002210A   ; v_mul_f32_e64 v12 /*v268*/, -v10 /*v266*/, v16 /*v272*/
    dd 0x7E100310   ; v_mov_b32_e32 v8 /*v264*/, v16 /*v272*/
    dd 0x7E1A030C   ; v_mov_b32_e32 v13 /*v269*/, v12 /*v268*/
    dd 0x7E1E030E   ; v_mov_b32_e32 v15 /*v271*/, v14 /*v270*/
    dd 0xBEEA0048   ; s_mov_b32 vcc_lo, s72
    dd 0xD50300EE, 0x0003DC6B   ; v_add_f32_e64 v238 /*v494*/, vcc_hi, v238 /*v494*/
    dd 0x03DDDDE8   ; v_cndmask_b32_e32 v238 /*v494*/, v232 /*v488*/, v238 /*v494*/, vcc_lo
    dd 0x09E1DDE8   ; v_sub_f32_e32 v240 /*v496*/, v232 /*v488*/, v238 /*v494*/
    dd 0xD50800F0, 0x0003E10A   ; v_mul_f32_e64 v240 /*v496*/, v10 /*v266*/, v240 /*v496*/
    dd 0x7FD84BF0   ; v_exp_f32_e32 v236 /*v492*/, v240 /*v496*/
    dd 0xD50800EA, 0x2003DD0A   ; v_mul_f32_e64 v234 /*v490*/, -v10 /*v266*/, v238 /*v494*/
    dd 0x7FD003EE   ; v_mov_b32_e32 v232 /*v488*/, v238 /*v494*/
    dd 0x7FD603EA   ; v_mov_b32_e32 v235 /*v491*/, v234 /*v490*/
    dd 0x7FDA03EC   ; v_mov_b32_e32 v237 /*v493*/, v236 /*v492*/
    dd 0xCC280028, 0x18021D28   ; v_pk_mul_f32 v[40:41] /*v[296:297]*/, v[40:41] /*v[296:297]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800A8, 0x1803D9A8   ; v_pk_mul_f32 v[168:169] /*v[424:425]*/, v[168:169] /*v[424:425]*/, v[236:237] /*v[492:493]*/
    dd 0xCC28002A, 0x18021D2A   ; v_pk_mul_f32 v[42:43] /*v[298:299]*/, v[42:43] /*v[298:299]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800AA, 0x1803D9AA   ; v_pk_mul_f32 v[170:171] /*v[426:427]*/, v[170:171] /*v[426:427]*/, v[236:237] /*v[492:493]*/
    dd 0xCC28002C, 0x18021D2C   ; v_pk_mul_f32 v[44:45] /*v[300:301]*/, v[44:45] /*v[300:301]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800AC, 0x1803D9AC   ; v_pk_mul_f32 v[172:173] /*v[428:429]*/, v[172:173] /*v[428:429]*/, v[236:237] /*v[492:493]*/
    dd 0xCC28002E, 0x18021D2E   ; v_pk_mul_f32 v[46:47] /*v[302:303]*/, v[46:47] /*v[302:303]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800AE, 0x1803D9AE   ; v_pk_mul_f32 v[174:175] /*v[430:431]*/, v[174:175] /*v[430:431]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280030, 0x18021D30   ; v_pk_mul_f32 v[48:49] /*v[304:305]*/, v[48:49] /*v[304:305]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800B0, 0x1803D9B0   ; v_pk_mul_f32 v[176:177] /*v[432:433]*/, v[176:177] /*v[432:433]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280032, 0x18021D32   ; v_pk_mul_f32 v[50:51] /*v[306:307]*/, v[50:51] /*v[306:307]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800B2, 0x1803D9B2   ; v_pk_mul_f32 v[178:179] /*v[434:435]*/, v[178:179] /*v[434:435]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280034, 0x18021D34   ; v_pk_mul_f32 v[52:53] /*v[308:309]*/, v[52:53] /*v[308:309]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800B4, 0x1803D9B4   ; v_pk_mul_f32 v[180:181] /*v[436:437]*/, v[180:181] /*v[436:437]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280036, 0x18021D36   ; v_pk_mul_f32 v[54:55] /*v[310:311]*/, v[54:55] /*v[310:311]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800B6, 0x1803D9B6   ; v_pk_mul_f32 v[182:183] /*v[438:439]*/, v[182:183] /*v[438:439]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280038, 0x18021D38   ; v_pk_mul_f32 v[56:57] /*v[312:313]*/, v[56:57] /*v[312:313]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800B8, 0x1803D9B8   ; v_pk_mul_f32 v[184:185] /*v[440:441]*/, v[184:185] /*v[440:441]*/, v[236:237] /*v[492:493]*/
    dd 0xCC28003A, 0x18021D3A   ; v_pk_mul_f32 v[58:59] /*v[314:315]*/, v[58:59] /*v[314:315]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800BA, 0x1803D9BA   ; v_pk_mul_f32 v[186:187] /*v[442:443]*/, v[186:187] /*v[442:443]*/, v[236:237] /*v[492:493]*/
    dd 0xCC28003C, 0x18021D3C   ; v_pk_mul_f32 v[60:61] /*v[316:317]*/, v[60:61] /*v[316:317]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800BC, 0x1803D9BC   ; v_pk_mul_f32 v[188:189] /*v[444:445]*/, v[188:189] /*v[444:445]*/, v[236:237] /*v[492:493]*/
    dd 0xCC28003E, 0x18021D3E   ; v_pk_mul_f32 v[62:63] /*v[318:319]*/, v[62:63] /*v[318:319]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800BE, 0x1803D9BE   ; v_pk_mul_f32 v[190:191] /*v[446:447]*/, v[190:191] /*v[446:447]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280040, 0x18021D40   ; v_pk_mul_f32 v[64:65] /*v[320:321]*/, v[64:65] /*v[320:321]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800C0, 0x1803D9C0   ; v_pk_mul_f32 v[192:193] /*v[448:449]*/, v[192:193] /*v[448:449]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280042, 0x18021D42   ; v_pk_mul_f32 v[66:67] /*v[322:323]*/, v[66:67] /*v[322:323]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800C2, 0x1803D9C2   ; v_pk_mul_f32 v[194:195] /*v[450:451]*/, v[194:195] /*v[450:451]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280044, 0x18021D44   ; v_pk_mul_f32 v[68:69] /*v[324:325]*/, v[68:69] /*v[324:325]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800C4, 0x1803D9C4   ; v_pk_mul_f32 v[196:197] /*v[452:453]*/, v[196:197] /*v[452:453]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280046, 0x18021D46   ; v_pk_mul_f32 v[70:71] /*v[326:327]*/, v[70:71] /*v[326:327]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800C6, 0x1803D9C6   ; v_pk_mul_f32 v[198:199] /*v[454:455]*/, v[198:199] /*v[454:455]*/, v[236:237] /*v[492:493]*/
    dd 0x102E1D17   ; v_mul_f32_e32 v23 /*v279*/, v23 /*v279*/, v14 /*v270*/
    dd 0x101C18FF, 0x3D000100   ; v_mul_f32_e32 v14 /*v270*/, 0x3d000100, v12 /*v268*/
    dd 0x061C1CFF, 0x3F378B6F   ; v_add_f32_e32 v14 /*v270*/, 0x3f378b6f, v14 /*v270*/
    dd 0x7E1E030E   ; v_mov_b32_e32 v15 /*v271*/, v14 /*v270*/
    dd 0x11EBD9F5   ; v_mul_f32_e32 v245 /*v501*/, v245 /*v501*/, v236 /*v492*/
    dd 0x11D9D4FF, 0x3D000100   ; v_mul_f32_e32 v236 /*v492*/, 0x3d000100, v234 /*v490*/
    dd 0x07D9D8FF, 0x3F378B6F   ; v_add_f32_e32 v236 /*v492*/, 0x3f378b6f, v236 /*v492*/
    dd 0x7FDA03EC   ; v_mov_b32_e32 v237 /*v493*/, v236 /*v492*/
    dd 0xCC1FC048, 0x1C38C548   ; v_pk_fma_f32 v[72:73] /*v[328:329]*/, v[72:73] /*v[328:329]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0C8, 0x1FB0C5C8   ; v_pk_fma_f32 v[200:201] /*v[456:457]*/, v[200:201] /*v[456:457]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC04A, 0x1C38C54A   ; v_pk_fma_f32 v[74:75] /*v[330:331]*/, v[74:75] /*v[330:331]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0CA, 0x1FB0C5CA   ; v_pk_fma_f32 v[202:203] /*v[458:459]*/, v[202:203] /*v[458:459]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC04C, 0x1C38C54C   ; v_pk_fma_f32 v[76:77] /*v[332:333]*/, v[76:77] /*v[332:333]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0CC, 0x1FB0C5CC   ; v_pk_fma_f32 v[204:205] /*v[460:461]*/, v[204:205] /*v[460:461]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC04E, 0x1C38C54E   ; v_pk_fma_f32 v[78:79] /*v[334:335]*/, v[78:79] /*v[334:335]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0CE, 0x1FB0C5CE   ; v_pk_fma_f32 v[206:207] /*v[462:463]*/, v[206:207] /*v[462:463]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210048, 0x00029348   ; v_cvt_pk_norm_i16_f32 v72 /*v328*/, v72 /*v328*/, v73 /*v329*/
    dd 0xD72100C8, 0x000393C8   ; v_cvt_pk_norm_i16_f32 v200 /*v456*/, v200 /*v456*/, v201 /*v457*/
    dd 0xD7210049, 0x0002974A   ; v_cvt_pk_norm_i16_f32 v73 /*v329*/, v74 /*v330*/, v75 /*v331*/
    dd 0xD72100C9, 0x000397CA   ; v_cvt_pk_norm_i16_f32 v201 /*v457*/, v202 /*v458*/, v203 /*v459*/
    dd 0xCC1FC050, 0x1C38C550   ; v_pk_fma_f32 v[80:81] /*v[336:337]*/, v[80:81] /*v[336:337]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D0, 0x1FB0C5D0   ; v_pk_fma_f32 v[208:209] /*v[464:465]*/, v[208:209] /*v[464:465]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC052, 0x1C38C552   ; v_pk_fma_f32 v[82:83] /*v[338:339]*/, v[82:83] /*v[338:339]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D2, 0x1FB0C5D2   ; v_pk_fma_f32 v[210:211] /*v[466:467]*/, v[210:211] /*v[466:467]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD721004A, 0x00029B4C   ; v_cvt_pk_norm_i16_f32 v74 /*v330*/, v76 /*v332*/, v77 /*v333*/
    dd 0xD72100CA, 0x00039BCC   ; v_cvt_pk_norm_i16_f32 v202 /*v458*/, v204 /*v460*/, v205 /*v461*/
    dd 0xD721004B, 0x00029F4E   ; v_cvt_pk_norm_i16_f32 v75 /*v331*/, v78 /*v334*/, v79 /*v335*/
    dd 0xD72100CB, 0x00039FCE   ; v_cvt_pk_norm_i16_f32 v203 /*v459*/, v206 /*v462*/, v207 /*v463*/
    dd 0xCC1FC054, 0x1C38C554   ; v_pk_fma_f32 v[84:85] /*v[340:341]*/, v[84:85] /*v[340:341]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D4, 0x1FB0C5D4   ; v_pk_fma_f32 v[212:213] /*v[468:469]*/, v[212:213] /*v[468:469]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC056, 0x1C38C556   ; v_pk_fma_f32 v[86:87] /*v[342:343]*/, v[86:87] /*v[342:343]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D6, 0x1FB0C5D6   ; v_pk_fma_f32 v[214:215] /*v[470:471]*/, v[214:215] /*v[470:471]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210050, 0x0002A350   ; v_cvt_pk_norm_i16_f32 v80 /*v336*/, v80 /*v336*/, v81 /*v337*/
    dd 0xD72100D0, 0x0003A3D0   ; v_cvt_pk_norm_i16_f32 v208 /*v464*/, v208 /*v464*/, v209 /*v465*/
    dd 0xD7210051, 0x0002A752   ; v_cvt_pk_norm_i16_f32 v81 /*v337*/, v82 /*v338*/, v83 /*v339*/
    dd 0xD72100D1, 0x0003A7D2   ; v_cvt_pk_norm_i16_f32 v209 /*v465*/, v210 /*v466*/, v211 /*v467*/
    dd 0xCC1FC058, 0x1C38C558   ; v_pk_fma_f32 v[88:89] /*v[344:345]*/, v[88:89] /*v[344:345]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D8, 0x1FB0C5D8   ; v_pk_fma_f32 v[216:217] /*v[472:473]*/, v[216:217] /*v[472:473]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC05A, 0x1C38C55A   ; v_pk_fma_f32 v[90:91] /*v[346:347]*/, v[90:91] /*v[346:347]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0DA, 0x1FB0C5DA   ; v_pk_fma_f32 v[218:219] /*v[474:475]*/, v[218:219] /*v[474:475]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210052, 0x0002AB54   ; v_cvt_pk_norm_i16_f32 v82 /*v338*/, v84 /*v340*/, v85 /*v341*/
    dd 0xD72100D2, 0x0003ABD4   ; v_cvt_pk_norm_i16_f32 v210 /*v466*/, v212 /*v468*/, v213 /*v469*/
    dd 0xD7210053, 0x0002AF56   ; v_cvt_pk_norm_i16_f32 v83 /*v339*/, v86 /*v342*/, v87 /*v343*/
    dd 0xD72100D3, 0x0003AFD6   ; v_cvt_pk_norm_i16_f32 v211 /*v467*/, v214 /*v470*/, v215 /*v471*/
    dd 0xCC1FC05C, 0x1C38C55C   ; v_pk_fma_f32 v[92:93] /*v[348:349]*/, v[92:93] /*v[348:349]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0DC, 0x1FB0C5DC   ; v_pk_fma_f32 v[220:221] /*v[476:477]*/, v[220:221] /*v[476:477]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC05E, 0x1C38C55E   ; v_pk_fma_f32 v[94:95] /*v[350:351]*/, v[94:95] /*v[350:351]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0DE, 0x1FB0C5DE   ; v_pk_fma_f32 v[222:223] /*v[478:479]*/, v[222:223] /*v[478:479]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210058, 0x0002B358   ; v_cvt_pk_norm_i16_f32 v88 /*v344*/, v88 /*v344*/, v89 /*v345*/
    dd 0xD72100D8, 0x0003B3D8   ; v_cvt_pk_norm_i16_f32 v216 /*v472*/, v216 /*v472*/, v217 /*v473*/
    dd 0xD7210059, 0x0002B75A   ; v_cvt_pk_norm_i16_f32 v89 /*v345*/, v90 /*v346*/, v91 /*v347*/
    dd 0xD72100D9, 0x0003B7DA   ; v_cvt_pk_norm_i16_f32 v217 /*v473*/, v218 /*v474*/, v219 /*v475*/
    dd 0xCC1FC060, 0x1C38C560   ; v_pk_fma_f32 v[96:97] /*v[352:353]*/, v[96:97] /*v[352:353]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0E0, 0x1FB0C5E0   ; v_pk_fma_f32 v[224:225] /*v[480:481]*/, v[224:225] /*v[480:481]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC062, 0x1C38C562   ; v_pk_fma_f32 v[98:99] /*v[354:355]*/, v[98:99] /*v[354:355]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0E2, 0x1FB0C5E2   ; v_pk_fma_f32 v[226:227] /*v[482:483]*/, v[226:227] /*v[482:483]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD721005A, 0x0002BB5C   ; v_cvt_pk_norm_i16_f32 v90 /*v346*/, v92 /*v348*/, v93 /*v349*/
    dd 0xD72100DA, 0x0003BBDC   ; v_cvt_pk_norm_i16_f32 v218 /*v474*/, v220 /*v476*/, v221 /*v477*/
    dd 0xD721005B, 0x0002BF5E   ; v_cvt_pk_norm_i16_f32 v91 /*v347*/, v94 /*v350*/, v95 /*v351*/
    dd 0xD72100DB, 0x0003BFDE   ; v_cvt_pk_norm_i16_f32 v219 /*v475*/, v222 /*v478*/, v223 /*v479*/
    dd 0xCC1FC064, 0x1C38C564   ; v_pk_fma_f32 v[100:101] /*v[356:357]*/, v[100:101] /*v[356:357]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0E4, 0x1FB0C5E4   ; v_pk_fma_f32 v[228:229] /*v[484:485]*/, v[228:229] /*v[484:485]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC066, 0x1C38C566   ; v_pk_fma_f32 v[102:103] /*v[358:359]*/, v[102:103] /*v[358:359]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0E6, 0x1FB0C5E6   ; v_pk_fma_f32 v[230:231] /*v[486:487]*/, v[230:231] /*v[486:487]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210060, 0x0002C360   ; v_cvt_pk_norm_i16_f32 v96 /*v352*/, v96 /*v352*/, v97 /*v353*/
    dd 0xD72100E0, 0x0003C3E0   ; v_cvt_pk_norm_i16_f32 v224 /*v480*/, v224 /*v480*/, v225 /*v481*/
    dd 0xD7210061, 0x0002C762   ; v_cvt_pk_norm_i16_f32 v97 /*v353*/, v98 /*v354*/, v99 /*v355*/
    dd 0xD72100E1, 0x0003C7E2   ; v_cvt_pk_norm_i16_f32 v225 /*v481*/, v226 /*v482*/, v227 /*v483*/
    dd 0xD7210062, 0x0002CB64   ; v_cvt_pk_norm_i16_f32 v98 /*v354*/, v100 /*v356*/, v101 /*v357*/
    dd 0xD72100E2, 0x0003CBE4   ; v_cvt_pk_norm_i16_f32 v226 /*v482*/, v228 /*v484*/, v229 /*v485*/
    dd 0xD7210063, 0x0002CF66   ; v_cvt_pk_norm_i16_f32 v99 /*v355*/, v102 /*v358*/, v103 /*v359*/
    dd 0xD72100E3, 0x0003CFE6   ; v_cvt_pk_norm_i16_f32 v227 /*v483*/, v230 /*v486*/, v231 /*v487*/
    dd 0xD6C40048, 0x0001E548   ; v_cvt_scalef32_pk8_fp8_f16 v[72:73] /*v[328:329]*/, v[72:75] /*v[328:331]*/, 1.0
    dd 0xD6C400C8, 0x0001E5C8   ; v_cvt_scalef32_pk8_fp8_f16 v[200:201] /*v[456:457]*/, v[200:203] /*v[456:459]*/, 1.0
    dd 0xD6C4004A, 0x0001E550   ; v_cvt_scalef32_pk8_fp8_f16 v[74:75] /*v[330:331]*/, v[80:83] /*v[336:339]*/, 1.0
    dd 0xD6C400CA, 0x0001E5D0   ; v_cvt_scalef32_pk8_fp8_f16 v[202:203] /*v[458:459]*/, v[208:211] /*v[464:467]*/, 1.0
    dd 0xD6C4004C, 0x0001E558   ; v_cvt_scalef32_pk8_fp8_f16 v[76:77] /*v[332:333]*/, v[88:91] /*v[344:347]*/, 1.0
    dd 0xD6C400CC, 0x0001E5D8   ; v_cvt_scalef32_pk8_fp8_f16 v[204:205] /*v[460:461]*/, v[216:219] /*v[472:475]*/, 1.0
    dd 0xD6C4004E, 0x0001E560   ; v_cvt_scalef32_pk8_fp8_f16 v[78:79] /*v[334:335]*/, v[96:99] /*v[352:355]*/, 1.0
    dd 0xD6C400CE, 0x0001E5E0   ; v_cvt_scalef32_pk8_fp8_f16 v[206:207] /*v[462:463]*/, v[224:227] /*v[480:483]*/, 1.0
    dd 0xCC6A2050, 0x1A0291F6   ; v_wmma_f32_16x16x64_fp8_fp8 v[80:87] /*v[336:343]*/, v[246:253] /*v[502:509]*/, v[72:79] /*v[328:335]*/, 0 matrix_a_reuse
    dd 0xCC6A00D0, 0x1A0391F6   ; v_wmma_f32_16x16x64_fp8_fp8 v[208:215] /*v[464:471]*/, v[246:253] /*v[502:509]*/, v[200:207] /*v[456:463]*/, 0
    dd 0xBF860000   ; s_set_vgpr_msb 0
    dd 0x7E000000   ; v_nop
    dd 0x7E000000   ; v_nop
    dd 0x7E000000   ; v_nop
    dd 0x7E000000   ; v_nop
    dd 0xBFA00000 | ((((L_2948 - $) - 4) >> 2) & 0xFFFF)   ; s_branch L_2948
L_593c:
    dd 0x8C460807   ; s_or_b32 s70, s7, s8
    dd 0xBFA10000 | ((((L_6828 - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc0 L_6828
    dd 0xCC6A2048, 0x1A023168   ; v_wmma_f32_16x16x64_fp8_fp8 v[72:79], v[104:111], v[24:31], 0 matrix_a_reuse
    dd 0xCC6A40C8, 0x1A024168   ; v_wmma_f32_16x16x64_fp8_fp8 v[200:207], v[104:111], v[32:39], 0 matrix_b_reuse
    dd 0xCC6A20D0, 0x1A024170   ; v_wmma_f32_16x16x64_fp8_fp8 v[208:215], v[112:119], v[32:39], 0 matrix_a_reuse
    dd 0xCC6A4050, 0x1A023170   ; v_wmma_f32_16x16x64_fp8_fp8 v[80:87], v[112:119], v[24:31], 0 matrix_b_reuse
    dd 0xCC6A2058, 0x1A023178   ; v_wmma_f32_16x16x64_fp8_fp8 v[88:95], v[120:127], v[24:31], 0 matrix_a_reuse
    dd 0xCC6A40D8, 0x1A024178   ; v_wmma_f32_16x16x64_fp8_fp8 v[216:223], v[120:127], v[32:39], 0 matrix_b_reuse
    dd 0xCC6A20E0, 0x1A024180   ; v_wmma_f32_16x16x64_fp8_fp8 v[224:231], v[128:135], v[32:39], 0 matrix_a_reuse
    dd 0xCC6A0060, 0x1A023180   ; v_wmma_f32_16x16x64_fp8_fp8 v[96:103], v[128:135], v[24:31], 0
    dd 0x7E000000   ; v_nop
    dd 0x7E000000   ; v_nop
    dd 0x7E000000   ; v_nop
    dd 0x7E000000   ; v_nop
    dd 0x80C6664E   ; s_sub_co_u32 s70, s78, s102
    dd 0xBF086746   ; s_cmp_gt_u32 s70, s103
    dd 0xBFA10000 | ((((L_6328 - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc0 L_6328
    dd 0x805F8003   ; s_add_co_u32 s95, s3, 0
    dd 0x80DA2E06   ; s_sub_co_u32 s90, s6, s46
    dd 0x805A5F5A   ; s_add_co_u32 s90, s90, s95
    dd 0x81DB445A   ; s_sub_co_i32 s91, s90, s68
    dd 0x8A5B805B   ; s_max_i32 s91, s91, 0
    dd 0x855B865B   ; s_lshr_b32 s91, s91, 6
    dd 0xBF06812E   ; s_cmp_eq_u32 s46, 1
    dd 0x98468180   ; s_cselect_b32 s70, 0, 1
    dd 0x805C465A   ; s_add_co_u32 s92, s90, s70
    dd 0x855C865C   ; s_lshr_b32 s92, s92, 6
    dd 0x805C815C   ; s_add_co_u32 s92, s92, 1
    dd 0x8ADD3A5B   ; s_max_u32 s93, s91, s58
    dd 0x89DE3D5C   ; s_min_u32 s94, s92, s61
    dd 0x8ADE5D5E   ; s_max_u32 s94, s94, s93
    dd 0x80D02E06   ; s_sub_co_u32 s80, s6, s46
    dd 0x80500350   ; s_add_co_u32 s80, s80, s3
    dd 0x80508050   ; s_add_co_u32 s80, s80, 0
    dd 0x81CF4450   ; s_sub_co_i32 s79, s80, s68
    dd 0x8A4F804F   ; s_max_i32 s79, s79, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A4F474F   ; s_max_i32 s79, s79, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89504750   ; s_min_i32 s80, s80, s71
    dd 0x80C92E06   ; s_sub_co_u32 s73, s6, s46
    dd 0x80490349   ; s_add_co_u32 s73, s73, s3
    dd 0x80498149   ; s_add_co_u32 s73, s73, 1
    dd 0x81C84449   ; s_sub_co_i32 s72, s73, s68
    dd 0x8A488048   ; s_max_i32 s72, s72, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A484748   ; s_max_i32 s72, s72, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89494749   ; s_min_i32 s73, s73, s71
    dd 0x8446864E   ; s_lshl_b32 s70, s78, 6
    dd 0x81CF464F   ; s_sub_co_i32 s79, s79, s70
    dd 0x81D04650   ; s_sub_co_i32 s80, s80, s70
    dd 0x81C84648   ; s_sub_co_i32 s72, s72, s70
    dd 0x81C94649   ; s_sub_co_i32 s73, s73, s70
    dd 0xBEEA00FF, 0xFF00FF00   ; s_mov_b32 vcc_lo, 0xff00ff00
    dd 0x7E0C0248   ; v_mov_b32_e32 v6, s72
    dd 0x020C0C4F   ; v_cndmask_b32_e32 v6, s79, v6, vcc_lo
    dd 0x7E0E0249   ; v_mov_b32_e32 v7, s73
    dd 0x020E0E50   ; v_cndmask_b32_e32 v7, s80, v7, vcc_lo
    dd 0xD7250006, 0x00020706   ; v_sub_nc_i32 v6, v6, v3
    dd 0xD7250007, 0x00020707   ; v_sub_nc_i32 v7, v7, v3
    dd 0xD443006A, 0x00010106   ; v_cmp_le_i32_e64 vcc_lo, v6, 0
    dd 0x029090FF, 0xFF800000   ; v_cndmask_b32_e32 v72, 0xff800000, v72, vcc_lo
    dd 0xD446006A, 0x00010107   ; v_cmp_ge_i32_e64 vcc_lo, v7, 0
    dd 0x029090FF, 0xFF800000   ; v_cndmask_b32_e32 v72, 0xff800000, v72, vcc_lo
    dd 0xD443006A, 0x00010306   ; v_cmp_le_i32_e64 vcc_lo, v6, 1
    dd 0x029292FF, 0xFF800000   ; v_cndmask_b32_e32 v73, 0xff800000, v73, vcc_lo
    dd 0xD446006A, 0x00010307   ; v_cmp_ge_i32_e64 vcc_lo, v7, 1
    dd 0x029292FF, 0xFF800000   ; v_cndmask_b32_e32 v73, 0xff800000, v73, vcc_lo
    dd 0xD443006A, 0x00010506   ; v_cmp_le_i32_e64 vcc_lo, v6, 2
    dd 0x029494FF, 0xFF800000   ; v_cndmask_b32_e32 v74, 0xff800000, v74, vcc_lo
    dd 0xD446006A, 0x00010507   ; v_cmp_ge_i32_e64 vcc_lo, v7, 2
    dd 0x029494FF, 0xFF800000   ; v_cndmask_b32_e32 v74, 0xff800000, v74, vcc_lo
    dd 0xD443006A, 0x00010706   ; v_cmp_le_i32_e64 vcc_lo, v6, 3
    dd 0x029696FF, 0xFF800000   ; v_cndmask_b32_e32 v75, 0xff800000, v75, vcc_lo
    dd 0xD446006A, 0x00010707   ; v_cmp_ge_i32_e64 vcc_lo, v7, 3
    dd 0x029696FF, 0xFF800000   ; v_cndmask_b32_e32 v75, 0xff800000, v75, vcc_lo
    dd 0xD443006A, 0x00010906   ; v_cmp_le_i32_e64 vcc_lo, v6, 4
    dd 0x029898FF, 0xFF800000   ; v_cndmask_b32_e32 v76, 0xff800000, v76, vcc_lo
    dd 0xD446006A, 0x00010907   ; v_cmp_ge_i32_e64 vcc_lo, v7, 4
    dd 0x029898FF, 0xFF800000   ; v_cndmask_b32_e32 v76, 0xff800000, v76, vcc_lo
    dd 0xD443006A, 0x00010B06   ; v_cmp_le_i32_e64 vcc_lo, v6, 5
    dd 0x029A9AFF, 0xFF800000   ; v_cndmask_b32_e32 v77, 0xff800000, v77, vcc_lo
    dd 0xD446006A, 0x00010B07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 5
    dd 0x029A9AFF, 0xFF800000   ; v_cndmask_b32_e32 v77, 0xff800000, v77, vcc_lo
    dd 0xD443006A, 0x00010D06   ; v_cmp_le_i32_e64 vcc_lo, v6, 6
    dd 0x029C9CFF, 0xFF800000   ; v_cndmask_b32_e32 v78, 0xff800000, v78, vcc_lo
    dd 0xD446006A, 0x00010D07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 6
    dd 0x029C9CFF, 0xFF800000   ; v_cndmask_b32_e32 v78, 0xff800000, v78, vcc_lo
    dd 0xD443006A, 0x00010F06   ; v_cmp_le_i32_e64 vcc_lo, v6, 7
    dd 0x029E9EFF, 0xFF800000   ; v_cndmask_b32_e32 v79, 0xff800000, v79, vcc_lo
    dd 0xD446006A, 0x00010F07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 7
    dd 0x029E9EFF, 0xFF800000   ; v_cndmask_b32_e32 v79, 0xff800000, v79, vcc_lo
    dd 0xD443006A, 0x00012106   ; v_cmp_le_i32_e64 vcc_lo, v6, 16
    dd 0x02A0A0FF, 0xFF800000   ; v_cndmask_b32_e32 v80, 0xff800000, v80, vcc_lo
    dd 0xD446006A, 0x00012107   ; v_cmp_ge_i32_e64 vcc_lo, v7, 16
    dd 0x02A0A0FF, 0xFF800000   ; v_cndmask_b32_e32 v80, 0xff800000, v80, vcc_lo
    dd 0xD443006A, 0x00012306   ; v_cmp_le_i32_e64 vcc_lo, v6, 17
    dd 0x02A2A2FF, 0xFF800000   ; v_cndmask_b32_e32 v81, 0xff800000, v81, vcc_lo
    dd 0xD446006A, 0x00012307   ; v_cmp_ge_i32_e64 vcc_lo, v7, 17
    dd 0x02A2A2FF, 0xFF800000   ; v_cndmask_b32_e32 v81, 0xff800000, v81, vcc_lo
    dd 0xD443006A, 0x00012506   ; v_cmp_le_i32_e64 vcc_lo, v6, 18
    dd 0x02A4A4FF, 0xFF800000   ; v_cndmask_b32_e32 v82, 0xff800000, v82, vcc_lo
    dd 0xD446006A, 0x00012507   ; v_cmp_ge_i32_e64 vcc_lo, v7, 18
    dd 0x02A4A4FF, 0xFF800000   ; v_cndmask_b32_e32 v82, 0xff800000, v82, vcc_lo
    dd 0xD443006A, 0x00012706   ; v_cmp_le_i32_e64 vcc_lo, v6, 19
    dd 0x02A6A6FF, 0xFF800000   ; v_cndmask_b32_e32 v83, 0xff800000, v83, vcc_lo
    dd 0xD446006A, 0x00012707   ; v_cmp_ge_i32_e64 vcc_lo, v7, 19
    dd 0x02A6A6FF, 0xFF800000   ; v_cndmask_b32_e32 v83, 0xff800000, v83, vcc_lo
    dd 0xD443006A, 0x00012906   ; v_cmp_le_i32_e64 vcc_lo, v6, 20
    dd 0x02A8A8FF, 0xFF800000   ; v_cndmask_b32_e32 v84, 0xff800000, v84, vcc_lo
    dd 0xD446006A, 0x00012907   ; v_cmp_ge_i32_e64 vcc_lo, v7, 20
    dd 0x02A8A8FF, 0xFF800000   ; v_cndmask_b32_e32 v84, 0xff800000, v84, vcc_lo
    dd 0xD443006A, 0x00012B06   ; v_cmp_le_i32_e64 vcc_lo, v6, 21
    dd 0x02AAAAFF, 0xFF800000   ; v_cndmask_b32_e32 v85, 0xff800000, v85, vcc_lo
    dd 0xD446006A, 0x00012B07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 21
    dd 0x02AAAAFF, 0xFF800000   ; v_cndmask_b32_e32 v85, 0xff800000, v85, vcc_lo
    dd 0xD443006A, 0x00012D06   ; v_cmp_le_i32_e64 vcc_lo, v6, 22
    dd 0x02ACACFF, 0xFF800000   ; v_cndmask_b32_e32 v86, 0xff800000, v86, vcc_lo
    dd 0xD446006A, 0x00012D07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 22
    dd 0x02ACACFF, 0xFF800000   ; v_cndmask_b32_e32 v86, 0xff800000, v86, vcc_lo
    dd 0xD443006A, 0x00012F06   ; v_cmp_le_i32_e64 vcc_lo, v6, 23
    dd 0x02AEAEFF, 0xFF800000   ; v_cndmask_b32_e32 v87, 0xff800000, v87, vcc_lo
    dd 0xD446006A, 0x00012F07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 23
    dd 0x02AEAEFF, 0xFF800000   ; v_cndmask_b32_e32 v87, 0xff800000, v87, vcc_lo
    dd 0xD443006A, 0x00014106   ; v_cmp_le_i32_e64 vcc_lo, v6, 32
    dd 0x02B0B0FF, 0xFF800000   ; v_cndmask_b32_e32 v88, 0xff800000, v88, vcc_lo
    dd 0xD446006A, 0x00014107   ; v_cmp_ge_i32_e64 vcc_lo, v7, 32
    dd 0x02B0B0FF, 0xFF800000   ; v_cndmask_b32_e32 v88, 0xff800000, v88, vcc_lo
    dd 0xD443006A, 0x00014306   ; v_cmp_le_i32_e64 vcc_lo, v6, 33
    dd 0x02B2B2FF, 0xFF800000   ; v_cndmask_b32_e32 v89, 0xff800000, v89, vcc_lo
    dd 0xD446006A, 0x00014307   ; v_cmp_ge_i32_e64 vcc_lo, v7, 33
    dd 0x02B2B2FF, 0xFF800000   ; v_cndmask_b32_e32 v89, 0xff800000, v89, vcc_lo
    dd 0xD443006A, 0x00014506   ; v_cmp_le_i32_e64 vcc_lo, v6, 34
    dd 0x02B4B4FF, 0xFF800000   ; v_cndmask_b32_e32 v90, 0xff800000, v90, vcc_lo
    dd 0xD446006A, 0x00014507   ; v_cmp_ge_i32_e64 vcc_lo, v7, 34
    dd 0x02B4B4FF, 0xFF800000   ; v_cndmask_b32_e32 v90, 0xff800000, v90, vcc_lo
    dd 0xD443006A, 0x00014706   ; v_cmp_le_i32_e64 vcc_lo, v6, 35
    dd 0x02B6B6FF, 0xFF800000   ; v_cndmask_b32_e32 v91, 0xff800000, v91, vcc_lo
    dd 0xD446006A, 0x00014707   ; v_cmp_ge_i32_e64 vcc_lo, v7, 35
    dd 0x02B6B6FF, 0xFF800000   ; v_cndmask_b32_e32 v91, 0xff800000, v91, vcc_lo
    dd 0xD443006A, 0x00014906   ; v_cmp_le_i32_e64 vcc_lo, v6, 36
    dd 0x02B8B8FF, 0xFF800000   ; v_cndmask_b32_e32 v92, 0xff800000, v92, vcc_lo
    dd 0xD446006A, 0x00014907   ; v_cmp_ge_i32_e64 vcc_lo, v7, 36
    dd 0x02B8B8FF, 0xFF800000   ; v_cndmask_b32_e32 v92, 0xff800000, v92, vcc_lo
    dd 0xD443006A, 0x00014B06   ; v_cmp_le_i32_e64 vcc_lo, v6, 37
    dd 0x02BABAFF, 0xFF800000   ; v_cndmask_b32_e32 v93, 0xff800000, v93, vcc_lo
    dd 0xD446006A, 0x00014B07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 37
    dd 0x02BABAFF, 0xFF800000   ; v_cndmask_b32_e32 v93, 0xff800000, v93, vcc_lo
    dd 0xD443006A, 0x00014D06   ; v_cmp_le_i32_e64 vcc_lo, v6, 38
    dd 0x02BCBCFF, 0xFF800000   ; v_cndmask_b32_e32 v94, 0xff800000, v94, vcc_lo
    dd 0xD446006A, 0x00014D07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 38
    dd 0x02BCBCFF, 0xFF800000   ; v_cndmask_b32_e32 v94, 0xff800000, v94, vcc_lo
    dd 0xD443006A, 0x00014F06   ; v_cmp_le_i32_e64 vcc_lo, v6, 39
    dd 0x02BEBEFF, 0xFF800000   ; v_cndmask_b32_e32 v95, 0xff800000, v95, vcc_lo
    dd 0xD446006A, 0x00014F07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 39
    dd 0x02BEBEFF, 0xFF800000   ; v_cndmask_b32_e32 v95, 0xff800000, v95, vcc_lo
    dd 0xD443006A, 0x00016106   ; v_cmp_le_i32_e64 vcc_lo, v6, 48
    dd 0x02C0C0FF, 0xFF800000   ; v_cndmask_b32_e32 v96, 0xff800000, v96, vcc_lo
    dd 0xD446006A, 0x00016107   ; v_cmp_ge_i32_e64 vcc_lo, v7, 48
    dd 0x02C0C0FF, 0xFF800000   ; v_cndmask_b32_e32 v96, 0xff800000, v96, vcc_lo
    dd 0xD443006A, 0x00016306   ; v_cmp_le_i32_e64 vcc_lo, v6, 49
    dd 0x02C2C2FF, 0xFF800000   ; v_cndmask_b32_e32 v97, 0xff800000, v97, vcc_lo
    dd 0xD446006A, 0x00016307   ; v_cmp_ge_i32_e64 vcc_lo, v7, 49
    dd 0x02C2C2FF, 0xFF800000   ; v_cndmask_b32_e32 v97, 0xff800000, v97, vcc_lo
    dd 0xD443006A, 0x00016506   ; v_cmp_le_i32_e64 vcc_lo, v6, 50
    dd 0x02C4C4FF, 0xFF800000   ; v_cndmask_b32_e32 v98, 0xff800000, v98, vcc_lo
    dd 0xD446006A, 0x00016507   ; v_cmp_ge_i32_e64 vcc_lo, v7, 50
    dd 0x02C4C4FF, 0xFF800000   ; v_cndmask_b32_e32 v98, 0xff800000, v98, vcc_lo
    dd 0xD443006A, 0x00016706   ; v_cmp_le_i32_e64 vcc_lo, v6, 51
    dd 0x02C6C6FF, 0xFF800000   ; v_cndmask_b32_e32 v99, 0xff800000, v99, vcc_lo
    dd 0xD446006A, 0x00016707   ; v_cmp_ge_i32_e64 vcc_lo, v7, 51
    dd 0x02C6C6FF, 0xFF800000   ; v_cndmask_b32_e32 v99, 0xff800000, v99, vcc_lo
    dd 0xD443006A, 0x00016906   ; v_cmp_le_i32_e64 vcc_lo, v6, 52
    dd 0x02C8C8FF, 0xFF800000   ; v_cndmask_b32_e32 v100, 0xff800000, v100, vcc_lo
    dd 0xD446006A, 0x00016907   ; v_cmp_ge_i32_e64 vcc_lo, v7, 52
    dd 0x02C8C8FF, 0xFF800000   ; v_cndmask_b32_e32 v100, 0xff800000, v100, vcc_lo
    dd 0xD443006A, 0x00016B06   ; v_cmp_le_i32_e64 vcc_lo, v6, 53
    dd 0x02CACAFF, 0xFF800000   ; v_cndmask_b32_e32 v101, 0xff800000, v101, vcc_lo
    dd 0xD446006A, 0x00016B07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 53
    dd 0x02CACAFF, 0xFF800000   ; v_cndmask_b32_e32 v101, 0xff800000, v101, vcc_lo
    dd 0xD443006A, 0x00016D06   ; v_cmp_le_i32_e64 vcc_lo, v6, 54
    dd 0x02CCCCFF, 0xFF800000   ; v_cndmask_b32_e32 v102, 0xff800000, v102, vcc_lo
    dd 0xD446006A, 0x00016D07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 54
    dd 0x02CCCCFF, 0xFF800000   ; v_cndmask_b32_e32 v102, 0xff800000, v102, vcc_lo
    dd 0xD443006A, 0x00016F06   ; v_cmp_le_i32_e64 vcc_lo, v6, 55
    dd 0x02CECEFF, 0xFF800000   ; v_cndmask_b32_e32 v103, 0xff800000, v103, vcc_lo
    dd 0xD446006A, 0x00016F07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 55
    dd 0x02CECEFF, 0xFF800000   ; v_cndmask_b32_e32 v103, 0xff800000, v103, vcc_lo
    dd 0x805F8203   ; s_add_co_u32 s95, s3, 2
    dd 0x80DA2E06   ; s_sub_co_u32 s90, s6, s46
    dd 0x805A5F5A   ; s_add_co_u32 s90, s90, s95
    dd 0x81DB445A   ; s_sub_co_i32 s91, s90, s68
    dd 0x8A5B805B   ; s_max_i32 s91, s91, 0
    dd 0x855B865B   ; s_lshr_b32 s91, s91, 6
    dd 0xBF06812E   ; s_cmp_eq_u32 s46, 1
    dd 0x98468180   ; s_cselect_b32 s70, 0, 1
    dd 0x805C465A   ; s_add_co_u32 s92, s90, s70
    dd 0x855C865C   ; s_lshr_b32 s92, s92, 6
    dd 0x805C815C   ; s_add_co_u32 s92, s92, 1
    dd 0x8ADD3A5B   ; s_max_u32 s93, s91, s58
    dd 0x89DE3D5C   ; s_min_u32 s94, s92, s61
    dd 0x8ADE5D5E   ; s_max_u32 s94, s94, s93
    dd 0x80D02E06   ; s_sub_co_u32 s80, s6, s46
    dd 0x80500350   ; s_add_co_u32 s80, s80, s3
    dd 0x80508250   ; s_add_co_u32 s80, s80, 2
    dd 0x81CF4450   ; s_sub_co_i32 s79, s80, s68
    dd 0x8A4F804F   ; s_max_i32 s79, s79, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A4F474F   ; s_max_i32 s79, s79, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89504750   ; s_min_i32 s80, s80, s71
    dd 0x80C92E06   ; s_sub_co_u32 s73, s6, s46
    dd 0x80490349   ; s_add_co_u32 s73, s73, s3
    dd 0x80498349   ; s_add_co_u32 s73, s73, 3
    dd 0x81C84449   ; s_sub_co_i32 s72, s73, s68
    dd 0x8A488048   ; s_max_i32 s72, s72, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A484748   ; s_max_i32 s72, s72, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89494749   ; s_min_i32 s73, s73, s71
    dd 0x8446864E   ; s_lshl_b32 s70, s78, 6
    dd 0x81CF464F   ; s_sub_co_i32 s79, s79, s70
    dd 0x81D04650   ; s_sub_co_i32 s80, s80, s70
    dd 0x81C84648   ; s_sub_co_i32 s72, s72, s70
    dd 0x81C94649   ; s_sub_co_i32 s73, s73, s70
    dd 0xBEEA00FF, 0xFF00FF00   ; s_mov_b32 vcc_lo, 0xff00ff00
    dd 0x7E0C0248   ; v_mov_b32_e32 v6, s72
    dd 0x020C0C4F   ; v_cndmask_b32_e32 v6, s79, v6, vcc_lo
    dd 0x7E0E0249   ; v_mov_b32_e32 v7, s73
    dd 0x020E0E50   ; v_cndmask_b32_e32 v7, s80, v7, vcc_lo
    dd 0xD7250006, 0x00020706   ; v_sub_nc_i32 v6, v6, v3
    dd 0xD7250007, 0x00020707   ; v_sub_nc_i32 v7, v7, v3
    dd 0xD443006A, 0x00010106   ; v_cmp_le_i32_e64 vcc_lo, v6, 0
    dd 0x039190FF, 0xFF800000   ; v_cndmask_b32_e32 v200, 0xff800000, v200, vcc_lo
    dd 0xD446006A, 0x00010107   ; v_cmp_ge_i32_e64 vcc_lo, v7, 0
    dd 0x039190FF, 0xFF800000   ; v_cndmask_b32_e32 v200, 0xff800000, v200, vcc_lo
    dd 0xD443006A, 0x00010306   ; v_cmp_le_i32_e64 vcc_lo, v6, 1
    dd 0x039392FF, 0xFF800000   ; v_cndmask_b32_e32 v201, 0xff800000, v201, vcc_lo
    dd 0xD446006A, 0x00010307   ; v_cmp_ge_i32_e64 vcc_lo, v7, 1
    dd 0x039392FF, 0xFF800000   ; v_cndmask_b32_e32 v201, 0xff800000, v201, vcc_lo
    dd 0xD443006A, 0x00010506   ; v_cmp_le_i32_e64 vcc_lo, v6, 2
    dd 0x039594FF, 0xFF800000   ; v_cndmask_b32_e32 v202, 0xff800000, v202, vcc_lo
    dd 0xD446006A, 0x00010507   ; v_cmp_ge_i32_e64 vcc_lo, v7, 2
    dd 0x039594FF, 0xFF800000   ; v_cndmask_b32_e32 v202, 0xff800000, v202, vcc_lo
    dd 0xD443006A, 0x00010706   ; v_cmp_le_i32_e64 vcc_lo, v6, 3
    dd 0x039796FF, 0xFF800000   ; v_cndmask_b32_e32 v203, 0xff800000, v203, vcc_lo
    dd 0xD446006A, 0x00010707   ; v_cmp_ge_i32_e64 vcc_lo, v7, 3
    dd 0x039796FF, 0xFF800000   ; v_cndmask_b32_e32 v203, 0xff800000, v203, vcc_lo
    dd 0xD443006A, 0x00010906   ; v_cmp_le_i32_e64 vcc_lo, v6, 4
    dd 0x039998FF, 0xFF800000   ; v_cndmask_b32_e32 v204, 0xff800000, v204, vcc_lo
    dd 0xD446006A, 0x00010907   ; v_cmp_ge_i32_e64 vcc_lo, v7, 4
    dd 0x039998FF, 0xFF800000   ; v_cndmask_b32_e32 v204, 0xff800000, v204, vcc_lo
    dd 0xD443006A, 0x00010B06   ; v_cmp_le_i32_e64 vcc_lo, v6, 5
    dd 0x039B9AFF, 0xFF800000   ; v_cndmask_b32_e32 v205, 0xff800000, v205, vcc_lo
    dd 0xD446006A, 0x00010B07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 5
    dd 0x039B9AFF, 0xFF800000   ; v_cndmask_b32_e32 v205, 0xff800000, v205, vcc_lo
    dd 0xD443006A, 0x00010D06   ; v_cmp_le_i32_e64 vcc_lo, v6, 6
    dd 0x039D9CFF, 0xFF800000   ; v_cndmask_b32_e32 v206, 0xff800000, v206, vcc_lo
    dd 0xD446006A, 0x00010D07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 6
    dd 0x039D9CFF, 0xFF800000   ; v_cndmask_b32_e32 v206, 0xff800000, v206, vcc_lo
    dd 0xD443006A, 0x00010F06   ; v_cmp_le_i32_e64 vcc_lo, v6, 7
    dd 0x039F9EFF, 0xFF800000   ; v_cndmask_b32_e32 v207, 0xff800000, v207, vcc_lo
    dd 0xD446006A, 0x00010F07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 7
    dd 0x039F9EFF, 0xFF800000   ; v_cndmask_b32_e32 v207, 0xff800000, v207, vcc_lo
    dd 0xD443006A, 0x00012106   ; v_cmp_le_i32_e64 vcc_lo, v6, 16
    dd 0x03A1A0FF, 0xFF800000   ; v_cndmask_b32_e32 v208, 0xff800000, v208, vcc_lo
    dd 0xD446006A, 0x00012107   ; v_cmp_ge_i32_e64 vcc_lo, v7, 16
    dd 0x03A1A0FF, 0xFF800000   ; v_cndmask_b32_e32 v208, 0xff800000, v208, vcc_lo
    dd 0xD443006A, 0x00012306   ; v_cmp_le_i32_e64 vcc_lo, v6, 17
    dd 0x03A3A2FF, 0xFF800000   ; v_cndmask_b32_e32 v209, 0xff800000, v209, vcc_lo
    dd 0xD446006A, 0x00012307   ; v_cmp_ge_i32_e64 vcc_lo, v7, 17
    dd 0x03A3A2FF, 0xFF800000   ; v_cndmask_b32_e32 v209, 0xff800000, v209, vcc_lo
    dd 0xD443006A, 0x00012506   ; v_cmp_le_i32_e64 vcc_lo, v6, 18
    dd 0x03A5A4FF, 0xFF800000   ; v_cndmask_b32_e32 v210, 0xff800000, v210, vcc_lo
    dd 0xD446006A, 0x00012507   ; v_cmp_ge_i32_e64 vcc_lo, v7, 18
    dd 0x03A5A4FF, 0xFF800000   ; v_cndmask_b32_e32 v210, 0xff800000, v210, vcc_lo
    dd 0xD443006A, 0x00012706   ; v_cmp_le_i32_e64 vcc_lo, v6, 19
    dd 0x03A7A6FF, 0xFF800000   ; v_cndmask_b32_e32 v211, 0xff800000, v211, vcc_lo
    dd 0xD446006A, 0x00012707   ; v_cmp_ge_i32_e64 vcc_lo, v7, 19
    dd 0x03A7A6FF, 0xFF800000   ; v_cndmask_b32_e32 v211, 0xff800000, v211, vcc_lo
    dd 0xD443006A, 0x00012906   ; v_cmp_le_i32_e64 vcc_lo, v6, 20
    dd 0x03A9A8FF, 0xFF800000   ; v_cndmask_b32_e32 v212, 0xff800000, v212, vcc_lo
    dd 0xD446006A, 0x00012907   ; v_cmp_ge_i32_e64 vcc_lo, v7, 20
    dd 0x03A9A8FF, 0xFF800000   ; v_cndmask_b32_e32 v212, 0xff800000, v212, vcc_lo
    dd 0xD443006A, 0x00012B06   ; v_cmp_le_i32_e64 vcc_lo, v6, 21
    dd 0x03ABAAFF, 0xFF800000   ; v_cndmask_b32_e32 v213, 0xff800000, v213, vcc_lo
    dd 0xD446006A, 0x00012B07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 21
    dd 0x03ABAAFF, 0xFF800000   ; v_cndmask_b32_e32 v213, 0xff800000, v213, vcc_lo
    dd 0xD443006A, 0x00012D06   ; v_cmp_le_i32_e64 vcc_lo, v6, 22
    dd 0x03ADACFF, 0xFF800000   ; v_cndmask_b32_e32 v214, 0xff800000, v214, vcc_lo
    dd 0xD446006A, 0x00012D07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 22
    dd 0x03ADACFF, 0xFF800000   ; v_cndmask_b32_e32 v214, 0xff800000, v214, vcc_lo
    dd 0xD443006A, 0x00012F06   ; v_cmp_le_i32_e64 vcc_lo, v6, 23
    dd 0x03AFAEFF, 0xFF800000   ; v_cndmask_b32_e32 v215, 0xff800000, v215, vcc_lo
    dd 0xD446006A, 0x00012F07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 23
    dd 0x03AFAEFF, 0xFF800000   ; v_cndmask_b32_e32 v215, 0xff800000, v215, vcc_lo
    dd 0xD443006A, 0x00014106   ; v_cmp_le_i32_e64 vcc_lo, v6, 32
    dd 0x03B1B0FF, 0xFF800000   ; v_cndmask_b32_e32 v216, 0xff800000, v216, vcc_lo
    dd 0xD446006A, 0x00014107   ; v_cmp_ge_i32_e64 vcc_lo, v7, 32
    dd 0x03B1B0FF, 0xFF800000   ; v_cndmask_b32_e32 v216, 0xff800000, v216, vcc_lo
    dd 0xD443006A, 0x00014306   ; v_cmp_le_i32_e64 vcc_lo, v6, 33
    dd 0x03B3B2FF, 0xFF800000   ; v_cndmask_b32_e32 v217, 0xff800000, v217, vcc_lo
    dd 0xD446006A, 0x00014307   ; v_cmp_ge_i32_e64 vcc_lo, v7, 33
    dd 0x03B3B2FF, 0xFF800000   ; v_cndmask_b32_e32 v217, 0xff800000, v217, vcc_lo
    dd 0xD443006A, 0x00014506   ; v_cmp_le_i32_e64 vcc_lo, v6, 34
    dd 0x03B5B4FF, 0xFF800000   ; v_cndmask_b32_e32 v218, 0xff800000, v218, vcc_lo
    dd 0xD446006A, 0x00014507   ; v_cmp_ge_i32_e64 vcc_lo, v7, 34
    dd 0x03B5B4FF, 0xFF800000   ; v_cndmask_b32_e32 v218, 0xff800000, v218, vcc_lo
    dd 0xD443006A, 0x00014706   ; v_cmp_le_i32_e64 vcc_lo, v6, 35
    dd 0x03B7B6FF, 0xFF800000   ; v_cndmask_b32_e32 v219, 0xff800000, v219, vcc_lo
    dd 0xD446006A, 0x00014707   ; v_cmp_ge_i32_e64 vcc_lo, v7, 35
    dd 0x03B7B6FF, 0xFF800000   ; v_cndmask_b32_e32 v219, 0xff800000, v219, vcc_lo
    dd 0xD443006A, 0x00014906   ; v_cmp_le_i32_e64 vcc_lo, v6, 36
    dd 0x03B9B8FF, 0xFF800000   ; v_cndmask_b32_e32 v220, 0xff800000, v220, vcc_lo
    dd 0xD446006A, 0x00014907   ; v_cmp_ge_i32_e64 vcc_lo, v7, 36
    dd 0x03B9B8FF, 0xFF800000   ; v_cndmask_b32_e32 v220, 0xff800000, v220, vcc_lo
    dd 0xD443006A, 0x00014B06   ; v_cmp_le_i32_e64 vcc_lo, v6, 37
    dd 0x03BBBAFF, 0xFF800000   ; v_cndmask_b32_e32 v221, 0xff800000, v221, vcc_lo
    dd 0xD446006A, 0x00014B07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 37
    dd 0x03BBBAFF, 0xFF800000   ; v_cndmask_b32_e32 v221, 0xff800000, v221, vcc_lo
    dd 0xD443006A, 0x00014D06   ; v_cmp_le_i32_e64 vcc_lo, v6, 38
    dd 0x03BDBCFF, 0xFF800000   ; v_cndmask_b32_e32 v222, 0xff800000, v222, vcc_lo
    dd 0xD446006A, 0x00014D07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 38
    dd 0x03BDBCFF, 0xFF800000   ; v_cndmask_b32_e32 v222, 0xff800000, v222, vcc_lo
    dd 0xD443006A, 0x00014F06   ; v_cmp_le_i32_e64 vcc_lo, v6, 39
    dd 0x03BFBEFF, 0xFF800000   ; v_cndmask_b32_e32 v223, 0xff800000, v223, vcc_lo
    dd 0xD446006A, 0x00014F07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 39
    dd 0x03BFBEFF, 0xFF800000   ; v_cndmask_b32_e32 v223, 0xff800000, v223, vcc_lo
    dd 0xD443006A, 0x00016106   ; v_cmp_le_i32_e64 vcc_lo, v6, 48
    dd 0x03C1C0FF, 0xFF800000   ; v_cndmask_b32_e32 v224, 0xff800000, v224, vcc_lo
    dd 0xD446006A, 0x00016107   ; v_cmp_ge_i32_e64 vcc_lo, v7, 48
    dd 0x03C1C0FF, 0xFF800000   ; v_cndmask_b32_e32 v224, 0xff800000, v224, vcc_lo
    dd 0xD443006A, 0x00016306   ; v_cmp_le_i32_e64 vcc_lo, v6, 49
    dd 0x03C3C2FF, 0xFF800000   ; v_cndmask_b32_e32 v225, 0xff800000, v225, vcc_lo
    dd 0xD446006A, 0x00016307   ; v_cmp_ge_i32_e64 vcc_lo, v7, 49
    dd 0x03C3C2FF, 0xFF800000   ; v_cndmask_b32_e32 v225, 0xff800000, v225, vcc_lo
    dd 0xD443006A, 0x00016506   ; v_cmp_le_i32_e64 vcc_lo, v6, 50
    dd 0x03C5C4FF, 0xFF800000   ; v_cndmask_b32_e32 v226, 0xff800000, v226, vcc_lo
    dd 0xD446006A, 0x00016507   ; v_cmp_ge_i32_e64 vcc_lo, v7, 50
    dd 0x03C5C4FF, 0xFF800000   ; v_cndmask_b32_e32 v226, 0xff800000, v226, vcc_lo
    dd 0xD443006A, 0x00016706   ; v_cmp_le_i32_e64 vcc_lo, v6, 51
    dd 0x03C7C6FF, 0xFF800000   ; v_cndmask_b32_e32 v227, 0xff800000, v227, vcc_lo
    dd 0xD446006A, 0x00016707   ; v_cmp_ge_i32_e64 vcc_lo, v7, 51
    dd 0x03C7C6FF, 0xFF800000   ; v_cndmask_b32_e32 v227, 0xff800000, v227, vcc_lo
    dd 0xD443006A, 0x00016906   ; v_cmp_le_i32_e64 vcc_lo, v6, 52
    dd 0x03C9C8FF, 0xFF800000   ; v_cndmask_b32_e32 v228, 0xff800000, v228, vcc_lo
    dd 0xD446006A, 0x00016907   ; v_cmp_ge_i32_e64 vcc_lo, v7, 52
    dd 0x03C9C8FF, 0xFF800000   ; v_cndmask_b32_e32 v228, 0xff800000, v228, vcc_lo
    dd 0xD443006A, 0x00016B06   ; v_cmp_le_i32_e64 vcc_lo, v6, 53
    dd 0x03CBCAFF, 0xFF800000   ; v_cndmask_b32_e32 v229, 0xff800000, v229, vcc_lo
    dd 0xD446006A, 0x00016B07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 53
    dd 0x03CBCAFF, 0xFF800000   ; v_cndmask_b32_e32 v229, 0xff800000, v229, vcc_lo
    dd 0xD443006A, 0x00016D06   ; v_cmp_le_i32_e64 vcc_lo, v6, 54
    dd 0x03CDCCFF, 0xFF800000   ; v_cndmask_b32_e32 v230, 0xff800000, v230, vcc_lo
    dd 0xD446006A, 0x00016D07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 54
    dd 0x03CDCCFF, 0xFF800000   ; v_cndmask_b32_e32 v230, 0xff800000, v230, vcc_lo
    dd 0xD443006A, 0x00016F06   ; v_cmp_le_i32_e64 vcc_lo, v6, 55
    dd 0x03CFCEFF, 0xFF800000   ; v_cndmask_b32_e32 v231, 0xff800000, v231, vcc_lo
    dd 0xD446006A, 0x00016F07   ; v_cmp_ge_i32_e64 vcc_lo, v7, 55
    dd 0x03CFCEFF, 0xFF800000   ; v_cndmask_b32_e32 v231, 0xff800000, v231, vcc_lo
L_6328:
    dd 0xD62A0010, 0x052A9348   ; v_max3_num_f32 v16, v72, v73, v74
    dd 0xD62A00EE, 0x072B93C8   ; v_max3_num_f32 v238, v200, v201, v202
    dd 0xD62A0011, 0x054AA350   ; v_max3_num_f32 v17, v80, v81, v82
    dd 0xD62A00EF, 0x074BA3D0   ; v_max3_num_f32 v239, v208, v209, v210
    dd 0xD62A0012, 0x056AB358   ; v_max3_num_f32 v18, v88, v89, v90
    dd 0xD62A00F0, 0x076BB3D8   ; v_max3_num_f32 v240, v216, v217, v218
    dd 0xD62A0013, 0x058AC360   ; v_max3_num_f32 v19, v96, v97, v98
    dd 0xD62A00F1, 0x078BC3E0   ; v_max3_num_f32 v241, v224, v225, v226
    dd 0xD62A0010, 0x05329710   ; v_max3_num_f32 v16, v16, v75, v76
    dd 0xD62A00EE, 0x073397EE   ; v_max3_num_f32 v238, v238, v203, v204
    dd 0xD62A0011, 0x0552A711   ; v_max3_num_f32 v17, v17, v83, v84
    dd 0xD62A00EF, 0x0753A7EF   ; v_max3_num_f32 v239, v239, v211, v212
    dd 0xD62A0012, 0x0572B712   ; v_max3_num_f32 v18, v18, v91, v92
    dd 0xD62A00F0, 0x0773B7F0   ; v_max3_num_f32 v240, v240, v219, v220
    dd 0xD62A0013, 0x0592C713   ; v_max3_num_f32 v19, v19, v99, v100
    dd 0xD62A00F1, 0x0793C7F1   ; v_max3_num_f32 v241, v241, v227, v228
    dd 0xD62A0010, 0x053A9B10   ; v_max3_num_f32 v16, v16, v77, v78
    dd 0xD62A00EE, 0x073B9BEE   ; v_max3_num_f32 v238, v238, v205, v206
    dd 0xD62A0011, 0x055AAB11   ; v_max3_num_f32 v17, v17, v85, v86
    dd 0xD62A00EF, 0x075BABEF   ; v_max3_num_f32 v239, v239, v213, v214
    dd 0xD62A0012, 0x057ABB12   ; v_max3_num_f32 v18, v18, v93, v94
    dd 0xD62A00F0, 0x077BBBF0   ; v_max3_num_f32 v240, v240, v221, v222
    dd 0xD62A0013, 0x059ACB13   ; v_max3_num_f32 v19, v19, v101, v102
    dd 0xD62A00F1, 0x079BCBF1   ; v_max3_num_f32 v241, v241, v229, v230
    dd 0xD62A0010, 0x055E9F10   ; v_max3_num_f32 v16, v16, v79, v87
    dd 0xD62A00EE, 0x075F9FEE   ; v_max3_num_f32 v238, v238, v207, v215
    dd 0xD62A0011, 0x059EBF11   ; v_max3_num_f32 v17, v17, v95, v103
    dd 0xD62A00EF, 0x079FBFEF   ; v_max3_num_f32 v239, v239, v223, v231
    dd 0xD62A0012, 0x04222712   ; v_max3_num_f32 v18, v18, v19, v8
    dd 0xD62A00F0, 0x07A3E3F0   ; v_max3_num_f32 v240, v240, v241, v232
    dd 0xD62A0010, 0x044A2310   ; v_max3_num_f32 v16, v16, v17, v18
    dd 0xD62A00EE, 0x07C3DFEE   ; v_max3_num_f32 v238, v238, v239, v240
    dd 0xD65C0011, 0x0154A910   ; v_permlanex16_b32 v17, v16, s84, s85
    dd 0xD65C00EF, 0x0154A9EE   ; v_permlanex16_b32 v239, v238, s84, s85
    dd 0x2C202310   ; v_max_num_f32_e32 v16, v16, v17
    dd 0x2DDDDFEE   ; v_max_num_f32_e32 v238, v238, v239
    dd 0xBEEA0007   ; s_mov_b32 vcc_lo, s7
    dd 0xD5030010, 0x0002206B   ; v_add_f32_e64 v16, vcc_hi, v16
    dd 0x02202108   ; v_cndmask_b32_e32 v16, v8, v16, vcc_lo
    dd 0x08242108   ; v_sub_f32_e32 v18, v8, v16
    dd 0xD5080012, 0x0002250A   ; v_mul_f32_e64 v18, v10, v18
    dd 0x7E1C4B12   ; v_exp_f32_e32 v14, v18
    dd 0xD508000C, 0x2002210A   ; v_mul_f32_e64 v12, -v10, v16
    dd 0x7E100310   ; v_mov_b32_e32 v8, v16
    dd 0x7E1A030C   ; v_mov_b32_e32 v13, v12
    dd 0x7E1E030E   ; v_mov_b32_e32 v15, v14
    dd 0xBEEA0008   ; s_mov_b32 vcc_lo, s8
    dd 0xD50300EE, 0x0003DC6B   ; v_add_f32_e64 v238, vcc_hi, v238
    dd 0x03DDDDE8   ; v_cndmask_b32_e32 v238, v232, v238, vcc_lo
    dd 0x09E1DDE8   ; v_sub_f32_e32 v240, v232, v238
    dd 0xD50800F0, 0x0003E10A   ; v_mul_f32_e64 v240, v10, v240
    dd 0x7FD84BF0   ; v_exp_f32_e32 v236, v240
    dd 0xD50800EA, 0x2003DD0A   ; v_mul_f32_e64 v234, -v10, v238
    dd 0x7FD003EE   ; v_mov_b32_e32 v232, v238
    dd 0x7FD603EA   ; v_mov_b32_e32 v235, v234
    dd 0x7FDA03EC   ; v_mov_b32_e32 v237, v236
    dd 0xCC280028, 0x18021D28   ; v_pk_mul_f32 v[40:41], v[40:41], v[14:15]
    dd 0xCC2800A8, 0x1803D9A8   ; v_pk_mul_f32 v[168:169], v[168:169], v[236:237]
    dd 0xCC28002A, 0x18021D2A   ; v_pk_mul_f32 v[42:43], v[42:43], v[14:15]
    dd 0xCC2800AA, 0x1803D9AA   ; v_pk_mul_f32 v[170:171], v[170:171], v[236:237]
    dd 0xCC28002C, 0x18021D2C   ; v_pk_mul_f32 v[44:45], v[44:45], v[14:15]
    dd 0xCC2800AC, 0x1803D9AC   ; v_pk_mul_f32 v[172:173], v[172:173], v[236:237]
    dd 0xCC28002E, 0x18021D2E   ; v_pk_mul_f32 v[46:47], v[46:47], v[14:15]
    dd 0xCC2800AE, 0x1803D9AE   ; v_pk_mul_f32 v[174:175], v[174:175], v[236:237]
    dd 0xCC280030, 0x18021D30   ; v_pk_mul_f32 v[48:49], v[48:49], v[14:15]
    dd 0xCC2800B0, 0x1803D9B0   ; v_pk_mul_f32 v[176:177], v[176:177], v[236:237]
    dd 0xCC280032, 0x18021D32   ; v_pk_mul_f32 v[50:51], v[50:51], v[14:15]
    dd 0xCC2800B2, 0x1803D9B2   ; v_pk_mul_f32 v[178:179], v[178:179], v[236:237]
    dd 0xCC280034, 0x18021D34   ; v_pk_mul_f32 v[52:53], v[52:53], v[14:15]
    dd 0xCC2800B4, 0x1803D9B4   ; v_pk_mul_f32 v[180:181], v[180:181], v[236:237]
    dd 0xCC280036, 0x18021D36   ; v_pk_mul_f32 v[54:55], v[54:55], v[14:15]
    dd 0xCC2800B6, 0x1803D9B6   ; v_pk_mul_f32 v[182:183], v[182:183], v[236:237]
    dd 0xCC280038, 0x18021D38   ; v_pk_mul_f32 v[56:57], v[56:57], v[14:15]
    dd 0xCC2800B8, 0x1803D9B8   ; v_pk_mul_f32 v[184:185], v[184:185], v[236:237]
    dd 0xCC28003A, 0x18021D3A   ; v_pk_mul_f32 v[58:59], v[58:59], v[14:15]
    dd 0xCC2800BA, 0x1803D9BA   ; v_pk_mul_f32 v[186:187], v[186:187], v[236:237]
    dd 0xCC28003C, 0x18021D3C   ; v_pk_mul_f32 v[60:61], v[60:61], v[14:15]
    dd 0xCC2800BC, 0x1803D9BC   ; v_pk_mul_f32 v[188:189], v[188:189], v[236:237]
    dd 0xCC28003E, 0x18021D3E   ; v_pk_mul_f32 v[62:63], v[62:63], v[14:15]
    dd 0xCC2800BE, 0x1803D9BE   ; v_pk_mul_f32 v[190:191], v[190:191], v[236:237]
    dd 0xCC280040, 0x18021D40   ; v_pk_mul_f32 v[64:65], v[64:65], v[14:15]
    dd 0xCC2800C0, 0x1803D9C0   ; v_pk_mul_f32 v[192:193], v[192:193], v[236:237]
    dd 0xCC280042, 0x18021D42   ; v_pk_mul_f32 v[66:67], v[66:67], v[14:15]
    dd 0xCC2800C2, 0x1803D9C2   ; v_pk_mul_f32 v[194:195], v[194:195], v[236:237]
    dd 0xCC280044, 0x18021D44   ; v_pk_mul_f32 v[68:69], v[68:69], v[14:15]
    dd 0xCC2800C4, 0x1803D9C4   ; v_pk_mul_f32 v[196:197], v[196:197], v[236:237]
    dd 0xCC280046, 0x18021D46   ; v_pk_mul_f32 v[70:71], v[70:71], v[14:15]
    dd 0xCC2800C6, 0x1803D9C6   ; v_pk_mul_f32 v[198:199], v[198:199], v[236:237]
    dd 0x102E1D17   ; v_mul_f32_e32 v23, v23, v14
    dd 0x101C18FF, 0x3D000100   ; v_mul_f32_e32 v14, 0x3d000100, v12
    dd 0x061C1CFF, 0x3F378B6F   ; v_add_f32_e32 v14, 0x3f378b6f, v14
    dd 0x7E1E030E   ; v_mov_b32_e32 v15, v14
    dd 0x11EBD9F5   ; v_mul_f32_e32 v245, v245, v236
    dd 0x11D9D4FF, 0x3D000100   ; v_mul_f32_e32 v236, 0x3d000100, v234
    dd 0x07D9D8FF, 0x3F378B6F   ; v_add_f32_e32 v236, 0x3f378b6f, v236
    dd 0x7FDA03EC   ; v_mov_b32_e32 v237, v236
    dd 0xCC1FC048, 0x1C38C548   ; v_pk_fma_f32 v[72:73], v[72:73], s[98:99], v[14:15] clamp
    dd 0xCC1FC0C8, 0x1FB0C5C8   ; v_pk_fma_f32 v[200:201], v[200:201], s[98:99], v[236:237] clamp
    dd 0xCC1FC04A, 0x1C38C54A   ; v_pk_fma_f32 v[74:75], v[74:75], s[98:99], v[14:15] clamp
    dd 0xCC1FC0CA, 0x1FB0C5CA   ; v_pk_fma_f32 v[202:203], v[202:203], s[98:99], v[236:237] clamp
    dd 0xCC1FC04C, 0x1C38C54C   ; v_pk_fma_f32 v[76:77], v[76:77], s[98:99], v[14:15] clamp
    dd 0xCC1FC0CC, 0x1FB0C5CC   ; v_pk_fma_f32 v[204:205], v[204:205], s[98:99], v[236:237] clamp
    dd 0xCC1FC04E, 0x1C38C54E   ; v_pk_fma_f32 v[78:79], v[78:79], s[98:99], v[14:15] clamp
    dd 0xCC1FC0CE, 0x1FB0C5CE   ; v_pk_fma_f32 v[206:207], v[206:207], s[98:99], v[236:237] clamp
    dd 0xD7210048, 0x00029348   ; v_cvt_pk_norm_i16_f32 v72, v72, v73
    dd 0xD72100C8, 0x000393C8   ; v_cvt_pk_norm_i16_f32 v200, v200, v201
    dd 0xD7210049, 0x0002974A   ; v_cvt_pk_norm_i16_f32 v73, v74, v75
    dd 0xD72100C9, 0x000397CA   ; v_cvt_pk_norm_i16_f32 v201, v202, v203
    dd 0xCC1FC050, 0x1C38C550   ; v_pk_fma_f32 v[80:81], v[80:81], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D0, 0x1FB0C5D0   ; v_pk_fma_f32 v[208:209], v[208:209], s[98:99], v[236:237] clamp
    dd 0xCC1FC052, 0x1C38C552   ; v_pk_fma_f32 v[82:83], v[82:83], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D2, 0x1FB0C5D2   ; v_pk_fma_f32 v[210:211], v[210:211], s[98:99], v[236:237] clamp
    dd 0xD721004A, 0x00029B4C   ; v_cvt_pk_norm_i16_f32 v74, v76, v77
    dd 0xD72100CA, 0x00039BCC   ; v_cvt_pk_norm_i16_f32 v202, v204, v205
    dd 0xD721004B, 0x00029F4E   ; v_cvt_pk_norm_i16_f32 v75, v78, v79
    dd 0xD72100CB, 0x00039FCE   ; v_cvt_pk_norm_i16_f32 v203, v206, v207
    dd 0xCC1FC054, 0x1C38C554   ; v_pk_fma_f32 v[84:85], v[84:85], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D4, 0x1FB0C5D4   ; v_pk_fma_f32 v[212:213], v[212:213], s[98:99], v[236:237] clamp
    dd 0xCC1FC056, 0x1C38C556   ; v_pk_fma_f32 v[86:87], v[86:87], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D6, 0x1FB0C5D6   ; v_pk_fma_f32 v[214:215], v[214:215], s[98:99], v[236:237] clamp
    dd 0xD7210050, 0x0002A350   ; v_cvt_pk_norm_i16_f32 v80, v80, v81
    dd 0xD72100D0, 0x0003A3D0   ; v_cvt_pk_norm_i16_f32 v208, v208, v209
    dd 0xD7210051, 0x0002A752   ; v_cvt_pk_norm_i16_f32 v81, v82, v83
    dd 0xD72100D1, 0x0003A7D2   ; v_cvt_pk_norm_i16_f32 v209, v210, v211
    dd 0xCC1FC058, 0x1C38C558   ; v_pk_fma_f32 v[88:89], v[88:89], s[98:99], v[14:15] clamp
    dd 0xCC1FC0D8, 0x1FB0C5D8   ; v_pk_fma_f32 v[216:217], v[216:217], s[98:99], v[236:237] clamp
    dd 0xCC1FC05A, 0x1C38C55A   ; v_pk_fma_f32 v[90:91], v[90:91], s[98:99], v[14:15] clamp
    dd 0xCC1FC0DA, 0x1FB0C5DA   ; v_pk_fma_f32 v[218:219], v[218:219], s[98:99], v[236:237] clamp
    dd 0xD7210052, 0x0002AB54   ; v_cvt_pk_norm_i16_f32 v82, v84, v85
    dd 0xD72100D2, 0x0003ABD4   ; v_cvt_pk_norm_i16_f32 v210, v212, v213
    dd 0xD7210053, 0x0002AF56   ; v_cvt_pk_norm_i16_f32 v83, v86, v87
    dd 0xD72100D3, 0x0003AFD6   ; v_cvt_pk_norm_i16_f32 v211, v214, v215
    dd 0xCC1FC05C, 0x1C38C55C   ; v_pk_fma_f32 v[92:93], v[92:93], s[98:99], v[14:15] clamp
    dd 0xCC1FC0DC, 0x1FB0C5DC   ; v_pk_fma_f32 v[220:221], v[220:221], s[98:99], v[236:237] clamp
    dd 0xCC1FC05E, 0x1C38C55E   ; v_pk_fma_f32 v[94:95], v[94:95], s[98:99], v[14:15] clamp
    dd 0xCC1FC0DE, 0x1FB0C5DE   ; v_pk_fma_f32 v[222:223], v[222:223], s[98:99], v[236:237] clamp
    dd 0xD7210058, 0x0002B358   ; v_cvt_pk_norm_i16_f32 v88, v88, v89
    dd 0xD72100D8, 0x0003B3D8   ; v_cvt_pk_norm_i16_f32 v216, v216, v217
    dd 0xD7210059, 0x0002B75A   ; v_cvt_pk_norm_i16_f32 v89, v90, v91
    dd 0xD72100D9, 0x0003B7DA   ; v_cvt_pk_norm_i16_f32 v217, v218, v219
    dd 0xCC1FC060, 0x1C38C560   ; v_pk_fma_f32 v[96:97], v[96:97], s[98:99], v[14:15] clamp
    dd 0xCC1FC0E0, 0x1FB0C5E0   ; v_pk_fma_f32 v[224:225], v[224:225], s[98:99], v[236:237] clamp
    dd 0xCC1FC062, 0x1C38C562   ; v_pk_fma_f32 v[98:99], v[98:99], s[98:99], v[14:15] clamp
    dd 0xCC1FC0E2, 0x1FB0C5E2   ; v_pk_fma_f32 v[226:227], v[226:227], s[98:99], v[236:237] clamp
    dd 0xD721005A, 0x0002BB5C   ; v_cvt_pk_norm_i16_f32 v90, v92, v93
    dd 0xD72100DA, 0x0003BBDC   ; v_cvt_pk_norm_i16_f32 v218, v220, v221
    dd 0xD721005B, 0x0002BF5E   ; v_cvt_pk_norm_i16_f32 v91, v94, v95
    dd 0xD72100DB, 0x0003BFDE   ; v_cvt_pk_norm_i16_f32 v219, v222, v223
    dd 0xCC1FC064, 0x1C38C564   ; v_pk_fma_f32 v[100:101], v[100:101], s[98:99], v[14:15] clamp
    dd 0xCC1FC0E4, 0x1FB0C5E4   ; v_pk_fma_f32 v[228:229], v[228:229], s[98:99], v[236:237] clamp
    dd 0xCC1FC066, 0x1C38C566   ; v_pk_fma_f32 v[102:103], v[102:103], s[98:99], v[14:15] clamp
    dd 0xCC1FC0E6, 0x1FB0C5E6   ; v_pk_fma_f32 v[230:231], v[230:231], s[98:99], v[236:237] clamp
    dd 0xD7210060, 0x0002C360   ; v_cvt_pk_norm_i16_f32 v96, v96, v97
    dd 0xD72100E0, 0x0003C3E0   ; v_cvt_pk_norm_i16_f32 v224, v224, v225
    dd 0xD7210061, 0x0002C762   ; v_cvt_pk_norm_i16_f32 v97, v98, v99
    dd 0xD72100E1, 0x0003C7E2   ; v_cvt_pk_norm_i16_f32 v225, v226, v227
    dd 0xD7210062, 0x0002CB64   ; v_cvt_pk_norm_i16_f32 v98, v100, v101
    dd 0xD72100E2, 0x0003CBE4   ; v_cvt_pk_norm_i16_f32 v226, v228, v229
    dd 0xD7210063, 0x0002CF66   ; v_cvt_pk_norm_i16_f32 v99, v102, v103
    dd 0xD72100E3, 0x0003CFE6   ; v_cvt_pk_norm_i16_f32 v227, v230, v231
    dd 0xD6C40048, 0x0001E548   ; v_cvt_scalef32_pk8_fp8_f16 v[72:73], v[72:75], 1.0
    dd 0xD6C400C8, 0x0001E5C8   ; v_cvt_scalef32_pk8_fp8_f16 v[200:201], v[200:203], 1.0
    dd 0xD6C4004A, 0x0001E550   ; v_cvt_scalef32_pk8_fp8_f16 v[74:75], v[80:83], 1.0
    dd 0xD6C400CA, 0x0001E5D0   ; v_cvt_scalef32_pk8_fp8_f16 v[202:203], v[208:211], 1.0
    dd 0xD6C4004C, 0x0001E558   ; v_cvt_scalef32_pk8_fp8_f16 v[76:77], v[88:91], 1.0
    dd 0xD6C400CC, 0x0001E5D8   ; v_cvt_scalef32_pk8_fp8_f16 v[204:205], v[216:219], 1.0
    dd 0xD6C4004E, 0x0001E560   ; v_cvt_scalef32_pk8_fp8_f16 v[78:79], v[96:99], 1.0
    dd 0xD6C400CE, 0x0001E5E0   ; v_cvt_scalef32_pk8_fp8_f16 v[206:207], v[224:227], 1.0
    dd 0xCC6A2050, 0x1A0291F6   ; v_wmma_f32_16x16x64_fp8_fp8 v[80:87], v[246:253], v[72:79], 0 matrix_a_reuse
    dd 0xCC6A00D0, 0x1A0391F6   ; v_wmma_f32_16x16x64_fp8_fp8 v[208:215], v[246:253], v[200:207], 0
L_6828:
    dd 0x8C464D4C   ; s_or_b32 s70, s76, s77
    dd 0xBFA10000 | ((((L_772c - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc0 L_772c
    dd 0xBF860044   ; s_set_vgpr_msb 0x44
    dd 0xCC6A2048, 0x1A023168   ; v_wmma_f32_16x16x64_fp8_fp8 v[72:79] /*v[328:335]*/, v[104:111], v[24:31] /*v[280:287]*/, 0 matrix_a_reuse
    dd 0xCC6A40C8, 0x1A024168   ; v_wmma_f32_16x16x64_fp8_fp8 v[200:207] /*v[456:463]*/, v[104:111], v[32:39] /*v[288:295]*/, 0 matrix_b_reuse
    dd 0xCC6A20D0, 0x1A024170   ; v_wmma_f32_16x16x64_fp8_fp8 v[208:215] /*v[464:471]*/, v[112:119], v[32:39] /*v[288:295]*/, 0 matrix_a_reuse
    dd 0xCC6A4050, 0x1A023170   ; v_wmma_f32_16x16x64_fp8_fp8 v[80:87] /*v[336:343]*/, v[112:119], v[24:31] /*v[280:287]*/, 0 matrix_b_reuse
    dd 0xCC6A2058, 0x1A023178   ; v_wmma_f32_16x16x64_fp8_fp8 v[88:95] /*v[344:351]*/, v[120:127], v[24:31] /*v[280:287]*/, 0 matrix_a_reuse
    dd 0xCC6A40D8, 0x1A024178   ; v_wmma_f32_16x16x64_fp8_fp8 v[216:223] /*v[472:479]*/, v[120:127], v[32:39] /*v[288:295]*/, 0 matrix_b_reuse
    dd 0xCC6A20E0, 0x1A024180   ; v_wmma_f32_16x16x64_fp8_fp8 v[224:231] /*v[480:487]*/, v[128:135], v[32:39] /*v[288:295]*/, 0 matrix_a_reuse
    dd 0xCC6A0060, 0x1A023180   ; v_wmma_f32_16x16x64_fp8_fp8 v[96:103] /*v[352:359]*/, v[128:135], v[24:31] /*v[280:287]*/, 0
    dd 0xBF860000   ; s_set_vgpr_msb 0
    dd 0x7E000000   ; v_nop
    dd 0x7E000000   ; v_nop
    dd 0x7E000000   ; v_nop
    dd 0x7E000000   ; v_nop
    dd 0x80C6664E   ; s_sub_co_u32 s70, s78, s102
    dd 0xBF086746   ; s_cmp_gt_u32 s70, s103
    dd 0xBFA10000 | ((((L_7224 - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc0 L_7224
    dd 0xBF860055   ; s_set_vgpr_msb 0x55
    dd 0x805F8403   ; s_add_co_u32 s95, s3, 4
    dd 0x80DA2E06   ; s_sub_co_u32 s90, s6, s46
    dd 0x805A5F5A   ; s_add_co_u32 s90, s90, s95
    dd 0x81DB445A   ; s_sub_co_i32 s91, s90, s68
    dd 0x8A5B805B   ; s_max_i32 s91, s91, 0
    dd 0x855B865B   ; s_lshr_b32 s91, s91, 6
    dd 0xBF06812E   ; s_cmp_eq_u32 s46, 1
    dd 0x98468180   ; s_cselect_b32 s70, 0, 1
    dd 0x805C465A   ; s_add_co_u32 s92, s90, s70
    dd 0x855C865C   ; s_lshr_b32 s92, s92, 6
    dd 0x805C815C   ; s_add_co_u32 s92, s92, 1
    dd 0x8ADD3A5B   ; s_max_u32 s93, s91, s58
    dd 0x89DE3D5C   ; s_min_u32 s94, s92, s61
    dd 0x8ADE5D5E   ; s_max_u32 s94, s94, s93
    dd 0x80D02E06   ; s_sub_co_u32 s80, s6, s46
    dd 0x80500350   ; s_add_co_u32 s80, s80, s3
    dd 0x80508450   ; s_add_co_u32 s80, s80, 4
    dd 0x81CF4450   ; s_sub_co_i32 s79, s80, s68
    dd 0x8A4F804F   ; s_max_i32 s79, s79, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A4F474F   ; s_max_i32 s79, s79, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89504750   ; s_min_i32 s80, s80, s71
    dd 0x80C92E06   ; s_sub_co_u32 s73, s6, s46
    dd 0x80490349   ; s_add_co_u32 s73, s73, s3
    dd 0x80498549   ; s_add_co_u32 s73, s73, 5
    dd 0x81C84449   ; s_sub_co_i32 s72, s73, s68
    dd 0x8A488048   ; s_max_i32 s72, s72, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A484748   ; s_max_i32 s72, s72, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89494749   ; s_min_i32 s73, s73, s71
    dd 0x8446864E   ; s_lshl_b32 s70, s78, 6
    dd 0x81CF464F   ; s_sub_co_i32 s79, s79, s70
    dd 0x81D04650   ; s_sub_co_i32 s80, s80, s70
    dd 0x81C84648   ; s_sub_co_i32 s72, s72, s70
    dd 0x81C94649   ; s_sub_co_i32 s73, s73, s70
    dd 0xBEEA00FF, 0xFF00FF00   ; s_mov_b32 vcc_lo, 0xff00ff00
    dd 0x7E0C0248   ; v_mov_b32_e32 v6 /*v262*/, s72
    dd 0x020C0C4F   ; v_cndmask_b32_e32 v6 /*v262*/, s79, v6 /*v262*/, vcc_lo
    dd 0x7E0E0249   ; v_mov_b32_e32 v7 /*v263*/, s73
    dd 0x020E0E50   ; v_cndmask_b32_e32 v7 /*v263*/, s80, v7 /*v263*/, vcc_lo
    dd 0xD7250006, 0x00020706   ; v_sub_nc_i32 v6 /*v262*/, v6 /*v262*/, v3 /*v259*/
    dd 0xD7250007, 0x00020707   ; v_sub_nc_i32 v7 /*v263*/, v7 /*v263*/, v3 /*v259*/
    dd 0xD443006A, 0x00010106   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 0
    dd 0x029090FF, 0xFF800000   ; v_cndmask_b32_e32 v72 /*v328*/, 0xff800000, v72 /*v328*/, vcc_lo
    dd 0xD446006A, 0x00010107   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 0
    dd 0x029090FF, 0xFF800000   ; v_cndmask_b32_e32 v72 /*v328*/, 0xff800000, v72 /*v328*/, vcc_lo
    dd 0xD443006A, 0x00010306   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 1
    dd 0x029292FF, 0xFF800000   ; v_cndmask_b32_e32 v73 /*v329*/, 0xff800000, v73 /*v329*/, vcc_lo
    dd 0xD446006A, 0x00010307   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 1
    dd 0x029292FF, 0xFF800000   ; v_cndmask_b32_e32 v73 /*v329*/, 0xff800000, v73 /*v329*/, vcc_lo
    dd 0xD443006A, 0x00010506   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 2
    dd 0x029494FF, 0xFF800000   ; v_cndmask_b32_e32 v74 /*v330*/, 0xff800000, v74 /*v330*/, vcc_lo
    dd 0xD446006A, 0x00010507   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 2
    dd 0x029494FF, 0xFF800000   ; v_cndmask_b32_e32 v74 /*v330*/, 0xff800000, v74 /*v330*/, vcc_lo
    dd 0xD443006A, 0x00010706   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 3
    dd 0x029696FF, 0xFF800000   ; v_cndmask_b32_e32 v75 /*v331*/, 0xff800000, v75 /*v331*/, vcc_lo
    dd 0xD446006A, 0x00010707   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 3
    dd 0x029696FF, 0xFF800000   ; v_cndmask_b32_e32 v75 /*v331*/, 0xff800000, v75 /*v331*/, vcc_lo
    dd 0xD443006A, 0x00010906   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 4
    dd 0x029898FF, 0xFF800000   ; v_cndmask_b32_e32 v76 /*v332*/, 0xff800000, v76 /*v332*/, vcc_lo
    dd 0xD446006A, 0x00010907   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 4
    dd 0x029898FF, 0xFF800000   ; v_cndmask_b32_e32 v76 /*v332*/, 0xff800000, v76 /*v332*/, vcc_lo
    dd 0xD443006A, 0x00010B06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 5
    dd 0x029A9AFF, 0xFF800000   ; v_cndmask_b32_e32 v77 /*v333*/, 0xff800000, v77 /*v333*/, vcc_lo
    dd 0xD446006A, 0x00010B07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 5
    dd 0x029A9AFF, 0xFF800000   ; v_cndmask_b32_e32 v77 /*v333*/, 0xff800000, v77 /*v333*/, vcc_lo
    dd 0xD443006A, 0x00010D06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 6
    dd 0x029C9CFF, 0xFF800000   ; v_cndmask_b32_e32 v78 /*v334*/, 0xff800000, v78 /*v334*/, vcc_lo
    dd 0xD446006A, 0x00010D07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 6
    dd 0x029C9CFF, 0xFF800000   ; v_cndmask_b32_e32 v78 /*v334*/, 0xff800000, v78 /*v334*/, vcc_lo
    dd 0xD443006A, 0x00010F06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 7
    dd 0x029E9EFF, 0xFF800000   ; v_cndmask_b32_e32 v79 /*v335*/, 0xff800000, v79 /*v335*/, vcc_lo
    dd 0xD446006A, 0x00010F07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 7
    dd 0x029E9EFF, 0xFF800000   ; v_cndmask_b32_e32 v79 /*v335*/, 0xff800000, v79 /*v335*/, vcc_lo
    dd 0xD443006A, 0x00012106   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 16
    dd 0x02A0A0FF, 0xFF800000   ; v_cndmask_b32_e32 v80 /*v336*/, 0xff800000, v80 /*v336*/, vcc_lo
    dd 0xD446006A, 0x00012107   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 16
    dd 0x02A0A0FF, 0xFF800000   ; v_cndmask_b32_e32 v80 /*v336*/, 0xff800000, v80 /*v336*/, vcc_lo
    dd 0xD443006A, 0x00012306   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 17
    dd 0x02A2A2FF, 0xFF800000   ; v_cndmask_b32_e32 v81 /*v337*/, 0xff800000, v81 /*v337*/, vcc_lo
    dd 0xD446006A, 0x00012307   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 17
    dd 0x02A2A2FF, 0xFF800000   ; v_cndmask_b32_e32 v81 /*v337*/, 0xff800000, v81 /*v337*/, vcc_lo
    dd 0xD443006A, 0x00012506   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 18
    dd 0x02A4A4FF, 0xFF800000   ; v_cndmask_b32_e32 v82 /*v338*/, 0xff800000, v82 /*v338*/, vcc_lo
    dd 0xD446006A, 0x00012507   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 18
    dd 0x02A4A4FF, 0xFF800000   ; v_cndmask_b32_e32 v82 /*v338*/, 0xff800000, v82 /*v338*/, vcc_lo
    dd 0xD443006A, 0x00012706   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 19
    dd 0x02A6A6FF, 0xFF800000   ; v_cndmask_b32_e32 v83 /*v339*/, 0xff800000, v83 /*v339*/, vcc_lo
    dd 0xD446006A, 0x00012707   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 19
    dd 0x02A6A6FF, 0xFF800000   ; v_cndmask_b32_e32 v83 /*v339*/, 0xff800000, v83 /*v339*/, vcc_lo
    dd 0xD443006A, 0x00012906   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 20
    dd 0x02A8A8FF, 0xFF800000   ; v_cndmask_b32_e32 v84 /*v340*/, 0xff800000, v84 /*v340*/, vcc_lo
    dd 0xD446006A, 0x00012907   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 20
    dd 0x02A8A8FF, 0xFF800000   ; v_cndmask_b32_e32 v84 /*v340*/, 0xff800000, v84 /*v340*/, vcc_lo
    dd 0xD443006A, 0x00012B06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 21
    dd 0x02AAAAFF, 0xFF800000   ; v_cndmask_b32_e32 v85 /*v341*/, 0xff800000, v85 /*v341*/, vcc_lo
    dd 0xD446006A, 0x00012B07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 21
    dd 0x02AAAAFF, 0xFF800000   ; v_cndmask_b32_e32 v85 /*v341*/, 0xff800000, v85 /*v341*/, vcc_lo
    dd 0xD443006A, 0x00012D06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 22
    dd 0x02ACACFF, 0xFF800000   ; v_cndmask_b32_e32 v86 /*v342*/, 0xff800000, v86 /*v342*/, vcc_lo
    dd 0xD446006A, 0x00012D07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 22
    dd 0x02ACACFF, 0xFF800000   ; v_cndmask_b32_e32 v86 /*v342*/, 0xff800000, v86 /*v342*/, vcc_lo
    dd 0xD443006A, 0x00012F06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 23
    dd 0x02AEAEFF, 0xFF800000   ; v_cndmask_b32_e32 v87 /*v343*/, 0xff800000, v87 /*v343*/, vcc_lo
    dd 0xD446006A, 0x00012F07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 23
    dd 0x02AEAEFF, 0xFF800000   ; v_cndmask_b32_e32 v87 /*v343*/, 0xff800000, v87 /*v343*/, vcc_lo
    dd 0xD443006A, 0x00014106   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 32
    dd 0x02B0B0FF, 0xFF800000   ; v_cndmask_b32_e32 v88 /*v344*/, 0xff800000, v88 /*v344*/, vcc_lo
    dd 0xD446006A, 0x00014107   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 32
    dd 0x02B0B0FF, 0xFF800000   ; v_cndmask_b32_e32 v88 /*v344*/, 0xff800000, v88 /*v344*/, vcc_lo
    dd 0xD443006A, 0x00014306   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 33
    dd 0x02B2B2FF, 0xFF800000   ; v_cndmask_b32_e32 v89 /*v345*/, 0xff800000, v89 /*v345*/, vcc_lo
    dd 0xD446006A, 0x00014307   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 33
    dd 0x02B2B2FF, 0xFF800000   ; v_cndmask_b32_e32 v89 /*v345*/, 0xff800000, v89 /*v345*/, vcc_lo
    dd 0xD443006A, 0x00014506   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 34
    dd 0x02B4B4FF, 0xFF800000   ; v_cndmask_b32_e32 v90 /*v346*/, 0xff800000, v90 /*v346*/, vcc_lo
    dd 0xD446006A, 0x00014507   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 34
    dd 0x02B4B4FF, 0xFF800000   ; v_cndmask_b32_e32 v90 /*v346*/, 0xff800000, v90 /*v346*/, vcc_lo
    dd 0xD443006A, 0x00014706   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 35
    dd 0x02B6B6FF, 0xFF800000   ; v_cndmask_b32_e32 v91 /*v347*/, 0xff800000, v91 /*v347*/, vcc_lo
    dd 0xD446006A, 0x00014707   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 35
    dd 0x02B6B6FF, 0xFF800000   ; v_cndmask_b32_e32 v91 /*v347*/, 0xff800000, v91 /*v347*/, vcc_lo
    dd 0xD443006A, 0x00014906   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 36
    dd 0x02B8B8FF, 0xFF800000   ; v_cndmask_b32_e32 v92 /*v348*/, 0xff800000, v92 /*v348*/, vcc_lo
    dd 0xD446006A, 0x00014907   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 36
    dd 0x02B8B8FF, 0xFF800000   ; v_cndmask_b32_e32 v92 /*v348*/, 0xff800000, v92 /*v348*/, vcc_lo
    dd 0xD443006A, 0x00014B06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 37
    dd 0x02BABAFF, 0xFF800000   ; v_cndmask_b32_e32 v93 /*v349*/, 0xff800000, v93 /*v349*/, vcc_lo
    dd 0xD446006A, 0x00014B07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 37
    dd 0x02BABAFF, 0xFF800000   ; v_cndmask_b32_e32 v93 /*v349*/, 0xff800000, v93 /*v349*/, vcc_lo
    dd 0xD443006A, 0x00014D06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 38
    dd 0x02BCBCFF, 0xFF800000   ; v_cndmask_b32_e32 v94 /*v350*/, 0xff800000, v94 /*v350*/, vcc_lo
    dd 0xD446006A, 0x00014D07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 38
    dd 0x02BCBCFF, 0xFF800000   ; v_cndmask_b32_e32 v94 /*v350*/, 0xff800000, v94 /*v350*/, vcc_lo
    dd 0xD443006A, 0x00014F06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 39
    dd 0x02BEBEFF, 0xFF800000   ; v_cndmask_b32_e32 v95 /*v351*/, 0xff800000, v95 /*v351*/, vcc_lo
    dd 0xD446006A, 0x00014F07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 39
    dd 0x02BEBEFF, 0xFF800000   ; v_cndmask_b32_e32 v95 /*v351*/, 0xff800000, v95 /*v351*/, vcc_lo
    dd 0xD443006A, 0x00016106   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 48
    dd 0x02C0C0FF, 0xFF800000   ; v_cndmask_b32_e32 v96 /*v352*/, 0xff800000, v96 /*v352*/, vcc_lo
    dd 0xD446006A, 0x00016107   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 48
    dd 0x02C0C0FF, 0xFF800000   ; v_cndmask_b32_e32 v96 /*v352*/, 0xff800000, v96 /*v352*/, vcc_lo
    dd 0xD443006A, 0x00016306   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 49
    dd 0x02C2C2FF, 0xFF800000   ; v_cndmask_b32_e32 v97 /*v353*/, 0xff800000, v97 /*v353*/, vcc_lo
    dd 0xD446006A, 0x00016307   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 49
    dd 0x02C2C2FF, 0xFF800000   ; v_cndmask_b32_e32 v97 /*v353*/, 0xff800000, v97 /*v353*/, vcc_lo
    dd 0xD443006A, 0x00016506   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 50
    dd 0x02C4C4FF, 0xFF800000   ; v_cndmask_b32_e32 v98 /*v354*/, 0xff800000, v98 /*v354*/, vcc_lo
    dd 0xD446006A, 0x00016507   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 50
    dd 0x02C4C4FF, 0xFF800000   ; v_cndmask_b32_e32 v98 /*v354*/, 0xff800000, v98 /*v354*/, vcc_lo
    dd 0xD443006A, 0x00016706   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 51
    dd 0x02C6C6FF, 0xFF800000   ; v_cndmask_b32_e32 v99 /*v355*/, 0xff800000, v99 /*v355*/, vcc_lo
    dd 0xD446006A, 0x00016707   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 51
    dd 0x02C6C6FF, 0xFF800000   ; v_cndmask_b32_e32 v99 /*v355*/, 0xff800000, v99 /*v355*/, vcc_lo
    dd 0xD443006A, 0x00016906   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 52
    dd 0x02C8C8FF, 0xFF800000   ; v_cndmask_b32_e32 v100 /*v356*/, 0xff800000, v100 /*v356*/, vcc_lo
    dd 0xD446006A, 0x00016907   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 52
    dd 0x02C8C8FF, 0xFF800000   ; v_cndmask_b32_e32 v100 /*v356*/, 0xff800000, v100 /*v356*/, vcc_lo
    dd 0xD443006A, 0x00016B06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 53
    dd 0x02CACAFF, 0xFF800000   ; v_cndmask_b32_e32 v101 /*v357*/, 0xff800000, v101 /*v357*/, vcc_lo
    dd 0xD446006A, 0x00016B07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 53
    dd 0x02CACAFF, 0xFF800000   ; v_cndmask_b32_e32 v101 /*v357*/, 0xff800000, v101 /*v357*/, vcc_lo
    dd 0xD443006A, 0x00016D06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 54
    dd 0x02CCCCFF, 0xFF800000   ; v_cndmask_b32_e32 v102 /*v358*/, 0xff800000, v102 /*v358*/, vcc_lo
    dd 0xD446006A, 0x00016D07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 54
    dd 0x02CCCCFF, 0xFF800000   ; v_cndmask_b32_e32 v102 /*v358*/, 0xff800000, v102 /*v358*/, vcc_lo
    dd 0xD443006A, 0x00016F06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 55
    dd 0x02CECEFF, 0xFF800000   ; v_cndmask_b32_e32 v103 /*v359*/, 0xff800000, v103 /*v359*/, vcc_lo
    dd 0xD446006A, 0x00016F07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 55
    dd 0x02CECEFF, 0xFF800000   ; v_cndmask_b32_e32 v103 /*v359*/, 0xff800000, v103 /*v359*/, vcc_lo
    dd 0x805F8603   ; s_add_co_u32 s95, s3, 6
    dd 0x80DA2E06   ; s_sub_co_u32 s90, s6, s46
    dd 0x805A5F5A   ; s_add_co_u32 s90, s90, s95
    dd 0x81DB445A   ; s_sub_co_i32 s91, s90, s68
    dd 0x8A5B805B   ; s_max_i32 s91, s91, 0
    dd 0x855B865B   ; s_lshr_b32 s91, s91, 6
    dd 0xBF06812E   ; s_cmp_eq_u32 s46, 1
    dd 0x98468180   ; s_cselect_b32 s70, 0, 1
    dd 0x805C465A   ; s_add_co_u32 s92, s90, s70
    dd 0x855C865C   ; s_lshr_b32 s92, s92, 6
    dd 0x805C815C   ; s_add_co_u32 s92, s92, 1
    dd 0x8ADD3A5B   ; s_max_u32 s93, s91, s58
    dd 0x89DE3D5C   ; s_min_u32 s94, s92, s61
    dd 0x8ADE5D5E   ; s_max_u32 s94, s94, s93
    dd 0x80D02E06   ; s_sub_co_u32 s80, s6, s46
    dd 0x80500350   ; s_add_co_u32 s80, s80, s3
    dd 0x80508650   ; s_add_co_u32 s80, s80, 6
    dd 0x81CF4450   ; s_sub_co_i32 s79, s80, s68
    dd 0x8A4F804F   ; s_max_i32 s79, s79, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A4F474F   ; s_max_i32 s79, s79, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89504750   ; s_min_i32 s80, s80, s71
    dd 0x80C92E06   ; s_sub_co_u32 s73, s6, s46
    dd 0x80490349   ; s_add_co_u32 s73, s73, s3
    dd 0x80498749   ; s_add_co_u32 s73, s73, 7
    dd 0x81C84449   ; s_sub_co_i32 s72, s73, s68
    dd 0x8A488048   ; s_max_i32 s72, s72, 0
    dd 0x8447865D   ; s_lshl_b32 s71, s93, 6
    dd 0x8A484748   ; s_max_i32 s72, s72, s71
    dd 0x8447865E   ; s_lshl_b32 s71, s94, 6
    dd 0x81C78147   ; s_sub_co_i32 s71, s71, 1
    dd 0x89494749   ; s_min_i32 s73, s73, s71
    dd 0x8446864E   ; s_lshl_b32 s70, s78, 6
    dd 0x81CF464F   ; s_sub_co_i32 s79, s79, s70
    dd 0x81D04650   ; s_sub_co_i32 s80, s80, s70
    dd 0x81C84648   ; s_sub_co_i32 s72, s72, s70
    dd 0x81C94649   ; s_sub_co_i32 s73, s73, s70
    dd 0xBEEA00FF, 0xFF00FF00   ; s_mov_b32 vcc_lo, 0xff00ff00
    dd 0x7E0C0248   ; v_mov_b32_e32 v6 /*v262*/, s72
    dd 0x020C0C4F   ; v_cndmask_b32_e32 v6 /*v262*/, s79, v6 /*v262*/, vcc_lo
    dd 0x7E0E0249   ; v_mov_b32_e32 v7 /*v263*/, s73
    dd 0x020E0E50   ; v_cndmask_b32_e32 v7 /*v263*/, s80, v7 /*v263*/, vcc_lo
    dd 0xD7250006, 0x00020706   ; v_sub_nc_i32 v6 /*v262*/, v6 /*v262*/, v3 /*v259*/
    dd 0xD7250007, 0x00020707   ; v_sub_nc_i32 v7 /*v263*/, v7 /*v263*/, v3 /*v259*/
    dd 0xD443006A, 0x00010106   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 0
    dd 0x039190FF, 0xFF800000   ; v_cndmask_b32_e32 v200 /*v456*/, 0xff800000, v200 /*v456*/, vcc_lo
    dd 0xD446006A, 0x00010107   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 0
    dd 0x039190FF, 0xFF800000   ; v_cndmask_b32_e32 v200 /*v456*/, 0xff800000, v200 /*v456*/, vcc_lo
    dd 0xD443006A, 0x00010306   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 1
    dd 0x039392FF, 0xFF800000   ; v_cndmask_b32_e32 v201 /*v457*/, 0xff800000, v201 /*v457*/, vcc_lo
    dd 0xD446006A, 0x00010307   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 1
    dd 0x039392FF, 0xFF800000   ; v_cndmask_b32_e32 v201 /*v457*/, 0xff800000, v201 /*v457*/, vcc_lo
    dd 0xD443006A, 0x00010506   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 2
    dd 0x039594FF, 0xFF800000   ; v_cndmask_b32_e32 v202 /*v458*/, 0xff800000, v202 /*v458*/, vcc_lo
    dd 0xD446006A, 0x00010507   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 2
    dd 0x039594FF, 0xFF800000   ; v_cndmask_b32_e32 v202 /*v458*/, 0xff800000, v202 /*v458*/, vcc_lo
    dd 0xD443006A, 0x00010706   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 3
    dd 0x039796FF, 0xFF800000   ; v_cndmask_b32_e32 v203 /*v459*/, 0xff800000, v203 /*v459*/, vcc_lo
    dd 0xD446006A, 0x00010707   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 3
    dd 0x039796FF, 0xFF800000   ; v_cndmask_b32_e32 v203 /*v459*/, 0xff800000, v203 /*v459*/, vcc_lo
    dd 0xD443006A, 0x00010906   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 4
    dd 0x039998FF, 0xFF800000   ; v_cndmask_b32_e32 v204 /*v460*/, 0xff800000, v204 /*v460*/, vcc_lo
    dd 0xD446006A, 0x00010907   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 4
    dd 0x039998FF, 0xFF800000   ; v_cndmask_b32_e32 v204 /*v460*/, 0xff800000, v204 /*v460*/, vcc_lo
    dd 0xD443006A, 0x00010B06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 5
    dd 0x039B9AFF, 0xFF800000   ; v_cndmask_b32_e32 v205 /*v461*/, 0xff800000, v205 /*v461*/, vcc_lo
    dd 0xD446006A, 0x00010B07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 5
    dd 0x039B9AFF, 0xFF800000   ; v_cndmask_b32_e32 v205 /*v461*/, 0xff800000, v205 /*v461*/, vcc_lo
    dd 0xD443006A, 0x00010D06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 6
    dd 0x039D9CFF, 0xFF800000   ; v_cndmask_b32_e32 v206 /*v462*/, 0xff800000, v206 /*v462*/, vcc_lo
    dd 0xD446006A, 0x00010D07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 6
    dd 0x039D9CFF, 0xFF800000   ; v_cndmask_b32_e32 v206 /*v462*/, 0xff800000, v206 /*v462*/, vcc_lo
    dd 0xD443006A, 0x00010F06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 7
    dd 0x039F9EFF, 0xFF800000   ; v_cndmask_b32_e32 v207 /*v463*/, 0xff800000, v207 /*v463*/, vcc_lo
    dd 0xD446006A, 0x00010F07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 7
    dd 0x039F9EFF, 0xFF800000   ; v_cndmask_b32_e32 v207 /*v463*/, 0xff800000, v207 /*v463*/, vcc_lo
    dd 0xD443006A, 0x00012106   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 16
    dd 0x03A1A0FF, 0xFF800000   ; v_cndmask_b32_e32 v208 /*v464*/, 0xff800000, v208 /*v464*/, vcc_lo
    dd 0xD446006A, 0x00012107   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 16
    dd 0x03A1A0FF, 0xFF800000   ; v_cndmask_b32_e32 v208 /*v464*/, 0xff800000, v208 /*v464*/, vcc_lo
    dd 0xD443006A, 0x00012306   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 17
    dd 0x03A3A2FF, 0xFF800000   ; v_cndmask_b32_e32 v209 /*v465*/, 0xff800000, v209 /*v465*/, vcc_lo
    dd 0xD446006A, 0x00012307   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 17
    dd 0x03A3A2FF, 0xFF800000   ; v_cndmask_b32_e32 v209 /*v465*/, 0xff800000, v209 /*v465*/, vcc_lo
    dd 0xD443006A, 0x00012506   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 18
    dd 0x03A5A4FF, 0xFF800000   ; v_cndmask_b32_e32 v210 /*v466*/, 0xff800000, v210 /*v466*/, vcc_lo
    dd 0xD446006A, 0x00012507   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 18
    dd 0x03A5A4FF, 0xFF800000   ; v_cndmask_b32_e32 v210 /*v466*/, 0xff800000, v210 /*v466*/, vcc_lo
    dd 0xD443006A, 0x00012706   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 19
    dd 0x03A7A6FF, 0xFF800000   ; v_cndmask_b32_e32 v211 /*v467*/, 0xff800000, v211 /*v467*/, vcc_lo
    dd 0xD446006A, 0x00012707   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 19
    dd 0x03A7A6FF, 0xFF800000   ; v_cndmask_b32_e32 v211 /*v467*/, 0xff800000, v211 /*v467*/, vcc_lo
    dd 0xD443006A, 0x00012906   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 20
    dd 0x03A9A8FF, 0xFF800000   ; v_cndmask_b32_e32 v212 /*v468*/, 0xff800000, v212 /*v468*/, vcc_lo
    dd 0xD446006A, 0x00012907   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 20
    dd 0x03A9A8FF, 0xFF800000   ; v_cndmask_b32_e32 v212 /*v468*/, 0xff800000, v212 /*v468*/, vcc_lo
    dd 0xD443006A, 0x00012B06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 21
    dd 0x03ABAAFF, 0xFF800000   ; v_cndmask_b32_e32 v213 /*v469*/, 0xff800000, v213 /*v469*/, vcc_lo
    dd 0xD446006A, 0x00012B07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 21
    dd 0x03ABAAFF, 0xFF800000   ; v_cndmask_b32_e32 v213 /*v469*/, 0xff800000, v213 /*v469*/, vcc_lo
    dd 0xD443006A, 0x00012D06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 22
    dd 0x03ADACFF, 0xFF800000   ; v_cndmask_b32_e32 v214 /*v470*/, 0xff800000, v214 /*v470*/, vcc_lo
    dd 0xD446006A, 0x00012D07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 22
    dd 0x03ADACFF, 0xFF800000   ; v_cndmask_b32_e32 v214 /*v470*/, 0xff800000, v214 /*v470*/, vcc_lo
    dd 0xD443006A, 0x00012F06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 23
    dd 0x03AFAEFF, 0xFF800000   ; v_cndmask_b32_e32 v215 /*v471*/, 0xff800000, v215 /*v471*/, vcc_lo
    dd 0xD446006A, 0x00012F07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 23
    dd 0x03AFAEFF, 0xFF800000   ; v_cndmask_b32_e32 v215 /*v471*/, 0xff800000, v215 /*v471*/, vcc_lo
    dd 0xD443006A, 0x00014106   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 32
    dd 0x03B1B0FF, 0xFF800000   ; v_cndmask_b32_e32 v216 /*v472*/, 0xff800000, v216 /*v472*/, vcc_lo
    dd 0xD446006A, 0x00014107   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 32
    dd 0x03B1B0FF, 0xFF800000   ; v_cndmask_b32_e32 v216 /*v472*/, 0xff800000, v216 /*v472*/, vcc_lo
    dd 0xD443006A, 0x00014306   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 33
    dd 0x03B3B2FF, 0xFF800000   ; v_cndmask_b32_e32 v217 /*v473*/, 0xff800000, v217 /*v473*/, vcc_lo
    dd 0xD446006A, 0x00014307   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 33
    dd 0x03B3B2FF, 0xFF800000   ; v_cndmask_b32_e32 v217 /*v473*/, 0xff800000, v217 /*v473*/, vcc_lo
    dd 0xD443006A, 0x00014506   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 34
    dd 0x03B5B4FF, 0xFF800000   ; v_cndmask_b32_e32 v218 /*v474*/, 0xff800000, v218 /*v474*/, vcc_lo
    dd 0xD446006A, 0x00014507   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 34
    dd 0x03B5B4FF, 0xFF800000   ; v_cndmask_b32_e32 v218 /*v474*/, 0xff800000, v218 /*v474*/, vcc_lo
    dd 0xD443006A, 0x00014706   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 35
    dd 0x03B7B6FF, 0xFF800000   ; v_cndmask_b32_e32 v219 /*v475*/, 0xff800000, v219 /*v475*/, vcc_lo
    dd 0xD446006A, 0x00014707   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 35
    dd 0x03B7B6FF, 0xFF800000   ; v_cndmask_b32_e32 v219 /*v475*/, 0xff800000, v219 /*v475*/, vcc_lo
    dd 0xD443006A, 0x00014906   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 36
    dd 0x03B9B8FF, 0xFF800000   ; v_cndmask_b32_e32 v220 /*v476*/, 0xff800000, v220 /*v476*/, vcc_lo
    dd 0xD446006A, 0x00014907   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 36
    dd 0x03B9B8FF, 0xFF800000   ; v_cndmask_b32_e32 v220 /*v476*/, 0xff800000, v220 /*v476*/, vcc_lo
    dd 0xD443006A, 0x00014B06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 37
    dd 0x03BBBAFF, 0xFF800000   ; v_cndmask_b32_e32 v221 /*v477*/, 0xff800000, v221 /*v477*/, vcc_lo
    dd 0xD446006A, 0x00014B07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 37
    dd 0x03BBBAFF, 0xFF800000   ; v_cndmask_b32_e32 v221 /*v477*/, 0xff800000, v221 /*v477*/, vcc_lo
    dd 0xD443006A, 0x00014D06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 38
    dd 0x03BDBCFF, 0xFF800000   ; v_cndmask_b32_e32 v222 /*v478*/, 0xff800000, v222 /*v478*/, vcc_lo
    dd 0xD446006A, 0x00014D07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 38
    dd 0x03BDBCFF, 0xFF800000   ; v_cndmask_b32_e32 v222 /*v478*/, 0xff800000, v222 /*v478*/, vcc_lo
    dd 0xD443006A, 0x00014F06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 39
    dd 0x03BFBEFF, 0xFF800000   ; v_cndmask_b32_e32 v223 /*v479*/, 0xff800000, v223 /*v479*/, vcc_lo
    dd 0xD446006A, 0x00014F07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 39
    dd 0x03BFBEFF, 0xFF800000   ; v_cndmask_b32_e32 v223 /*v479*/, 0xff800000, v223 /*v479*/, vcc_lo
    dd 0xD443006A, 0x00016106   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 48
    dd 0x03C1C0FF, 0xFF800000   ; v_cndmask_b32_e32 v224 /*v480*/, 0xff800000, v224 /*v480*/, vcc_lo
    dd 0xD446006A, 0x00016107   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 48
    dd 0x03C1C0FF, 0xFF800000   ; v_cndmask_b32_e32 v224 /*v480*/, 0xff800000, v224 /*v480*/, vcc_lo
    dd 0xD443006A, 0x00016306   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 49
    dd 0x03C3C2FF, 0xFF800000   ; v_cndmask_b32_e32 v225 /*v481*/, 0xff800000, v225 /*v481*/, vcc_lo
    dd 0xD446006A, 0x00016307   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 49
    dd 0x03C3C2FF, 0xFF800000   ; v_cndmask_b32_e32 v225 /*v481*/, 0xff800000, v225 /*v481*/, vcc_lo
    dd 0xD443006A, 0x00016506   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 50
    dd 0x03C5C4FF, 0xFF800000   ; v_cndmask_b32_e32 v226 /*v482*/, 0xff800000, v226 /*v482*/, vcc_lo
    dd 0xD446006A, 0x00016507   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 50
    dd 0x03C5C4FF, 0xFF800000   ; v_cndmask_b32_e32 v226 /*v482*/, 0xff800000, v226 /*v482*/, vcc_lo
    dd 0xD443006A, 0x00016706   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 51
    dd 0x03C7C6FF, 0xFF800000   ; v_cndmask_b32_e32 v227 /*v483*/, 0xff800000, v227 /*v483*/, vcc_lo
    dd 0xD446006A, 0x00016707   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 51
    dd 0x03C7C6FF, 0xFF800000   ; v_cndmask_b32_e32 v227 /*v483*/, 0xff800000, v227 /*v483*/, vcc_lo
    dd 0xD443006A, 0x00016906   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 52
    dd 0x03C9C8FF, 0xFF800000   ; v_cndmask_b32_e32 v228 /*v484*/, 0xff800000, v228 /*v484*/, vcc_lo
    dd 0xD446006A, 0x00016907   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 52
    dd 0x03C9C8FF, 0xFF800000   ; v_cndmask_b32_e32 v228 /*v484*/, 0xff800000, v228 /*v484*/, vcc_lo
    dd 0xD443006A, 0x00016B06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 53
    dd 0x03CBCAFF, 0xFF800000   ; v_cndmask_b32_e32 v229 /*v485*/, 0xff800000, v229 /*v485*/, vcc_lo
    dd 0xD446006A, 0x00016B07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 53
    dd 0x03CBCAFF, 0xFF800000   ; v_cndmask_b32_e32 v229 /*v485*/, 0xff800000, v229 /*v485*/, vcc_lo
    dd 0xD443006A, 0x00016D06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 54
    dd 0x03CDCCFF, 0xFF800000   ; v_cndmask_b32_e32 v230 /*v486*/, 0xff800000, v230 /*v486*/, vcc_lo
    dd 0xD446006A, 0x00016D07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 54
    dd 0x03CDCCFF, 0xFF800000   ; v_cndmask_b32_e32 v230 /*v486*/, 0xff800000, v230 /*v486*/, vcc_lo
    dd 0xD443006A, 0x00016F06   ; v_cmp_le_i32_e64 vcc_lo, v6 /*v262*/, 55
    dd 0x03CFCEFF, 0xFF800000   ; v_cndmask_b32_e32 v231 /*v487*/, 0xff800000, v231 /*v487*/, vcc_lo
    dd 0xD446006A, 0x00016F07   ; v_cmp_ge_i32_e64 vcc_lo, v7 /*v263*/, 55
    dd 0x03CFCEFF, 0xFF800000   ; v_cndmask_b32_e32 v231 /*v487*/, 0xff800000, v231 /*v487*/, vcc_lo
    dd 0xBF860000   ; s_set_vgpr_msb 0
L_7224:
    dd 0xBF860055   ; s_set_vgpr_msb 0x55
    dd 0xD62A0010, 0x052A9348   ; v_max3_num_f32 v16 /*v272*/, v72 /*v328*/, v73 /*v329*/, v74 /*v330*/
    dd 0xD62A00EE, 0x072B93C8   ; v_max3_num_f32 v238 /*v494*/, v200 /*v456*/, v201 /*v457*/, v202 /*v458*/
    dd 0xD62A0011, 0x054AA350   ; v_max3_num_f32 v17 /*v273*/, v80 /*v336*/, v81 /*v337*/, v82 /*v338*/
    dd 0xD62A00EF, 0x074BA3D0   ; v_max3_num_f32 v239 /*v495*/, v208 /*v464*/, v209 /*v465*/, v210 /*v466*/
    dd 0xD62A0012, 0x056AB358   ; v_max3_num_f32 v18 /*v274*/, v88 /*v344*/, v89 /*v345*/, v90 /*v346*/
    dd 0xD62A00F0, 0x076BB3D8   ; v_max3_num_f32 v240 /*v496*/, v216 /*v472*/, v217 /*v473*/, v218 /*v474*/
    dd 0xD62A0013, 0x058AC360   ; v_max3_num_f32 v19 /*v275*/, v96 /*v352*/, v97 /*v353*/, v98 /*v354*/
    dd 0xD62A00F1, 0x078BC3E0   ; v_max3_num_f32 v241 /*v497*/, v224 /*v480*/, v225 /*v481*/, v226 /*v482*/
    dd 0xD62A0010, 0x05329710   ; v_max3_num_f32 v16 /*v272*/, v16 /*v272*/, v75 /*v331*/, v76 /*v332*/
    dd 0xD62A00EE, 0x073397EE   ; v_max3_num_f32 v238 /*v494*/, v238 /*v494*/, v203 /*v459*/, v204 /*v460*/
    dd 0xD62A0011, 0x0552A711   ; v_max3_num_f32 v17 /*v273*/, v17 /*v273*/, v83 /*v339*/, v84 /*v340*/
    dd 0xD62A00EF, 0x0753A7EF   ; v_max3_num_f32 v239 /*v495*/, v239 /*v495*/, v211 /*v467*/, v212 /*v468*/
    dd 0xD62A0012, 0x0572B712   ; v_max3_num_f32 v18 /*v274*/, v18 /*v274*/, v91 /*v347*/, v92 /*v348*/
    dd 0xD62A00F0, 0x0773B7F0   ; v_max3_num_f32 v240 /*v496*/, v240 /*v496*/, v219 /*v475*/, v220 /*v476*/
    dd 0xD62A0013, 0x0592C713   ; v_max3_num_f32 v19 /*v275*/, v19 /*v275*/, v99 /*v355*/, v100 /*v356*/
    dd 0xD62A00F1, 0x0793C7F1   ; v_max3_num_f32 v241 /*v497*/, v241 /*v497*/, v227 /*v483*/, v228 /*v484*/
    dd 0xD62A0010, 0x053A9B10   ; v_max3_num_f32 v16 /*v272*/, v16 /*v272*/, v77 /*v333*/, v78 /*v334*/
    dd 0xD62A00EE, 0x073B9BEE   ; v_max3_num_f32 v238 /*v494*/, v238 /*v494*/, v205 /*v461*/, v206 /*v462*/
    dd 0xD62A0011, 0x055AAB11   ; v_max3_num_f32 v17 /*v273*/, v17 /*v273*/, v85 /*v341*/, v86 /*v342*/
    dd 0xD62A00EF, 0x075BABEF   ; v_max3_num_f32 v239 /*v495*/, v239 /*v495*/, v213 /*v469*/, v214 /*v470*/
    dd 0xD62A0012, 0x057ABB12   ; v_max3_num_f32 v18 /*v274*/, v18 /*v274*/, v93 /*v349*/, v94 /*v350*/
    dd 0xD62A00F0, 0x077BBBF0   ; v_max3_num_f32 v240 /*v496*/, v240 /*v496*/, v221 /*v477*/, v222 /*v478*/
    dd 0xD62A0013, 0x059ACB13   ; v_max3_num_f32 v19 /*v275*/, v19 /*v275*/, v101 /*v357*/, v102 /*v358*/
    dd 0xD62A00F1, 0x079BCBF1   ; v_max3_num_f32 v241 /*v497*/, v241 /*v497*/, v229 /*v485*/, v230 /*v486*/
    dd 0xD62A0010, 0x055E9F10   ; v_max3_num_f32 v16 /*v272*/, v16 /*v272*/, v79 /*v335*/, v87 /*v343*/
    dd 0xD62A00EE, 0x075F9FEE   ; v_max3_num_f32 v238 /*v494*/, v238 /*v494*/, v207 /*v463*/, v215 /*v471*/
    dd 0xD62A0011, 0x059EBF11   ; v_max3_num_f32 v17 /*v273*/, v17 /*v273*/, v95 /*v351*/, v103 /*v359*/
    dd 0xD62A00EF, 0x079FBFEF   ; v_max3_num_f32 v239 /*v495*/, v239 /*v495*/, v223 /*v479*/, v231 /*v487*/
    dd 0xD62A0012, 0x04222712   ; v_max3_num_f32 v18 /*v274*/, v18 /*v274*/, v19 /*v275*/, v8 /*v264*/
    dd 0xD62A00F0, 0x07A3E3F0   ; v_max3_num_f32 v240 /*v496*/, v240 /*v496*/, v241 /*v497*/, v232 /*v488*/
    dd 0xD62A0010, 0x044A2310   ; v_max3_num_f32 v16 /*v272*/, v16 /*v272*/, v17 /*v273*/, v18 /*v274*/
    dd 0xD62A00EE, 0x07C3DFEE   ; v_max3_num_f32 v238 /*v494*/, v238 /*v494*/, v239 /*v495*/, v240 /*v496*/
    dd 0xD65C0011, 0x0154A910   ; v_permlanex16_b32 v17 /*v273*/, v16 /*v272*/, s84, s85
    dd 0xD65C00EF, 0x0154A9EE   ; v_permlanex16_b32 v239 /*v495*/, v238 /*v494*/, s84, s85
    dd 0x2C202310   ; v_max_num_f32_e32 v16 /*v272*/, v16 /*v272*/, v17 /*v273*/
    dd 0x2DDDDFEE   ; v_max_num_f32_e32 v238 /*v494*/, v238 /*v494*/, v239 /*v495*/
    dd 0xBEEA004C   ; s_mov_b32 vcc_lo, s76
    dd 0xD5030010, 0x0002206B   ; v_add_f32_e64 v16 /*v272*/, vcc_hi, v16 /*v272*/
    dd 0x02202108   ; v_cndmask_b32_e32 v16 /*v272*/, v8 /*v264*/, v16 /*v272*/, vcc_lo
    dd 0x08242108   ; v_sub_f32_e32 v18 /*v274*/, v8 /*v264*/, v16 /*v272*/
    dd 0xD5080012, 0x0002250A   ; v_mul_f32_e64 v18 /*v274*/, v10 /*v266*/, v18 /*v274*/
    dd 0x7E1C4B12   ; v_exp_f32_e32 v14 /*v270*/, v18 /*v274*/
    dd 0xD508000C, 0x2002210A   ; v_mul_f32_e64 v12 /*v268*/, -v10 /*v266*/, v16 /*v272*/
    dd 0x7E100310   ; v_mov_b32_e32 v8 /*v264*/, v16 /*v272*/
    dd 0x7E1A030C   ; v_mov_b32_e32 v13 /*v269*/, v12 /*v268*/
    dd 0x7E1E030E   ; v_mov_b32_e32 v15 /*v271*/, v14 /*v270*/
    dd 0xBEEA004D   ; s_mov_b32 vcc_lo, s77
    dd 0xD50300EE, 0x0003DC6B   ; v_add_f32_e64 v238 /*v494*/, vcc_hi, v238 /*v494*/
    dd 0x03DDDDE8   ; v_cndmask_b32_e32 v238 /*v494*/, v232 /*v488*/, v238 /*v494*/, vcc_lo
    dd 0x09E1DDE8   ; v_sub_f32_e32 v240 /*v496*/, v232 /*v488*/, v238 /*v494*/
    dd 0xD50800F0, 0x0003E10A   ; v_mul_f32_e64 v240 /*v496*/, v10 /*v266*/, v240 /*v496*/
    dd 0x7FD84BF0   ; v_exp_f32_e32 v236 /*v492*/, v240 /*v496*/
    dd 0xD50800EA, 0x2003DD0A   ; v_mul_f32_e64 v234 /*v490*/, -v10 /*v266*/, v238 /*v494*/
    dd 0x7FD003EE   ; v_mov_b32_e32 v232 /*v488*/, v238 /*v494*/
    dd 0x7FD603EA   ; v_mov_b32_e32 v235 /*v491*/, v234 /*v490*/
    dd 0x7FDA03EC   ; v_mov_b32_e32 v237 /*v493*/, v236 /*v492*/
    dd 0xCC280028, 0x18021D28   ; v_pk_mul_f32 v[40:41] /*v[296:297]*/, v[40:41] /*v[296:297]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800A8, 0x1803D9A8   ; v_pk_mul_f32 v[168:169] /*v[424:425]*/, v[168:169] /*v[424:425]*/, v[236:237] /*v[492:493]*/
    dd 0xCC28002A, 0x18021D2A   ; v_pk_mul_f32 v[42:43] /*v[298:299]*/, v[42:43] /*v[298:299]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800AA, 0x1803D9AA   ; v_pk_mul_f32 v[170:171] /*v[426:427]*/, v[170:171] /*v[426:427]*/, v[236:237] /*v[492:493]*/
    dd 0xCC28002C, 0x18021D2C   ; v_pk_mul_f32 v[44:45] /*v[300:301]*/, v[44:45] /*v[300:301]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800AC, 0x1803D9AC   ; v_pk_mul_f32 v[172:173] /*v[428:429]*/, v[172:173] /*v[428:429]*/, v[236:237] /*v[492:493]*/
    dd 0xCC28002E, 0x18021D2E   ; v_pk_mul_f32 v[46:47] /*v[302:303]*/, v[46:47] /*v[302:303]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800AE, 0x1803D9AE   ; v_pk_mul_f32 v[174:175] /*v[430:431]*/, v[174:175] /*v[430:431]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280030, 0x18021D30   ; v_pk_mul_f32 v[48:49] /*v[304:305]*/, v[48:49] /*v[304:305]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800B0, 0x1803D9B0   ; v_pk_mul_f32 v[176:177] /*v[432:433]*/, v[176:177] /*v[432:433]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280032, 0x18021D32   ; v_pk_mul_f32 v[50:51] /*v[306:307]*/, v[50:51] /*v[306:307]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800B2, 0x1803D9B2   ; v_pk_mul_f32 v[178:179] /*v[434:435]*/, v[178:179] /*v[434:435]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280034, 0x18021D34   ; v_pk_mul_f32 v[52:53] /*v[308:309]*/, v[52:53] /*v[308:309]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800B4, 0x1803D9B4   ; v_pk_mul_f32 v[180:181] /*v[436:437]*/, v[180:181] /*v[436:437]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280036, 0x18021D36   ; v_pk_mul_f32 v[54:55] /*v[310:311]*/, v[54:55] /*v[310:311]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800B6, 0x1803D9B6   ; v_pk_mul_f32 v[182:183] /*v[438:439]*/, v[182:183] /*v[438:439]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280038, 0x18021D38   ; v_pk_mul_f32 v[56:57] /*v[312:313]*/, v[56:57] /*v[312:313]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800B8, 0x1803D9B8   ; v_pk_mul_f32 v[184:185] /*v[440:441]*/, v[184:185] /*v[440:441]*/, v[236:237] /*v[492:493]*/
    dd 0xCC28003A, 0x18021D3A   ; v_pk_mul_f32 v[58:59] /*v[314:315]*/, v[58:59] /*v[314:315]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800BA, 0x1803D9BA   ; v_pk_mul_f32 v[186:187] /*v[442:443]*/, v[186:187] /*v[442:443]*/, v[236:237] /*v[492:493]*/
    dd 0xCC28003C, 0x18021D3C   ; v_pk_mul_f32 v[60:61] /*v[316:317]*/, v[60:61] /*v[316:317]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800BC, 0x1803D9BC   ; v_pk_mul_f32 v[188:189] /*v[444:445]*/, v[188:189] /*v[444:445]*/, v[236:237] /*v[492:493]*/
    dd 0xCC28003E, 0x18021D3E   ; v_pk_mul_f32 v[62:63] /*v[318:319]*/, v[62:63] /*v[318:319]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800BE, 0x1803D9BE   ; v_pk_mul_f32 v[190:191] /*v[446:447]*/, v[190:191] /*v[446:447]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280040, 0x18021D40   ; v_pk_mul_f32 v[64:65] /*v[320:321]*/, v[64:65] /*v[320:321]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800C0, 0x1803D9C0   ; v_pk_mul_f32 v[192:193] /*v[448:449]*/, v[192:193] /*v[448:449]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280042, 0x18021D42   ; v_pk_mul_f32 v[66:67] /*v[322:323]*/, v[66:67] /*v[322:323]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800C2, 0x1803D9C2   ; v_pk_mul_f32 v[194:195] /*v[450:451]*/, v[194:195] /*v[450:451]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280044, 0x18021D44   ; v_pk_mul_f32 v[68:69] /*v[324:325]*/, v[68:69] /*v[324:325]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800C4, 0x1803D9C4   ; v_pk_mul_f32 v[196:197] /*v[452:453]*/, v[196:197] /*v[452:453]*/, v[236:237] /*v[492:493]*/
    dd 0xCC280046, 0x18021D46   ; v_pk_mul_f32 v[70:71] /*v[326:327]*/, v[70:71] /*v[326:327]*/, v[14:15] /*v[270:271]*/
    dd 0xCC2800C6, 0x1803D9C6   ; v_pk_mul_f32 v[198:199] /*v[454:455]*/, v[198:199] /*v[454:455]*/, v[236:237] /*v[492:493]*/
    dd 0x102E1D17   ; v_mul_f32_e32 v23 /*v279*/, v23 /*v279*/, v14 /*v270*/
    dd 0x101C18FF, 0x3D000100   ; v_mul_f32_e32 v14 /*v270*/, 0x3d000100, v12 /*v268*/
    dd 0x061C1CFF, 0x3F378B6F   ; v_add_f32_e32 v14 /*v270*/, 0x3f378b6f, v14 /*v270*/
    dd 0x7E1E030E   ; v_mov_b32_e32 v15 /*v271*/, v14 /*v270*/
    dd 0x11EBD9F5   ; v_mul_f32_e32 v245 /*v501*/, v245 /*v501*/, v236 /*v492*/
    dd 0x11D9D4FF, 0x3D000100   ; v_mul_f32_e32 v236 /*v492*/, 0x3d000100, v234 /*v490*/
    dd 0x07D9D8FF, 0x3F378B6F   ; v_add_f32_e32 v236 /*v492*/, 0x3f378b6f, v236 /*v492*/
    dd 0x7FDA03EC   ; v_mov_b32_e32 v237 /*v493*/, v236 /*v492*/
    dd 0xCC1FC048, 0x1C38C548   ; v_pk_fma_f32 v[72:73] /*v[328:329]*/, v[72:73] /*v[328:329]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0C8, 0x1FB0C5C8   ; v_pk_fma_f32 v[200:201] /*v[456:457]*/, v[200:201] /*v[456:457]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC04A, 0x1C38C54A   ; v_pk_fma_f32 v[74:75] /*v[330:331]*/, v[74:75] /*v[330:331]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0CA, 0x1FB0C5CA   ; v_pk_fma_f32 v[202:203] /*v[458:459]*/, v[202:203] /*v[458:459]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC04C, 0x1C38C54C   ; v_pk_fma_f32 v[76:77] /*v[332:333]*/, v[76:77] /*v[332:333]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0CC, 0x1FB0C5CC   ; v_pk_fma_f32 v[204:205] /*v[460:461]*/, v[204:205] /*v[460:461]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC04E, 0x1C38C54E   ; v_pk_fma_f32 v[78:79] /*v[334:335]*/, v[78:79] /*v[334:335]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0CE, 0x1FB0C5CE   ; v_pk_fma_f32 v[206:207] /*v[462:463]*/, v[206:207] /*v[462:463]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210048, 0x00029348   ; v_cvt_pk_norm_i16_f32 v72 /*v328*/, v72 /*v328*/, v73 /*v329*/
    dd 0xD72100C8, 0x000393C8   ; v_cvt_pk_norm_i16_f32 v200 /*v456*/, v200 /*v456*/, v201 /*v457*/
    dd 0xD7210049, 0x0002974A   ; v_cvt_pk_norm_i16_f32 v73 /*v329*/, v74 /*v330*/, v75 /*v331*/
    dd 0xD72100C9, 0x000397CA   ; v_cvt_pk_norm_i16_f32 v201 /*v457*/, v202 /*v458*/, v203 /*v459*/
    dd 0xCC1FC050, 0x1C38C550   ; v_pk_fma_f32 v[80:81] /*v[336:337]*/, v[80:81] /*v[336:337]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D0, 0x1FB0C5D0   ; v_pk_fma_f32 v[208:209] /*v[464:465]*/, v[208:209] /*v[464:465]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC052, 0x1C38C552   ; v_pk_fma_f32 v[82:83] /*v[338:339]*/, v[82:83] /*v[338:339]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D2, 0x1FB0C5D2   ; v_pk_fma_f32 v[210:211] /*v[466:467]*/, v[210:211] /*v[466:467]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD721004A, 0x00029B4C   ; v_cvt_pk_norm_i16_f32 v74 /*v330*/, v76 /*v332*/, v77 /*v333*/
    dd 0xD72100CA, 0x00039BCC   ; v_cvt_pk_norm_i16_f32 v202 /*v458*/, v204 /*v460*/, v205 /*v461*/
    dd 0xD721004B, 0x00029F4E   ; v_cvt_pk_norm_i16_f32 v75 /*v331*/, v78 /*v334*/, v79 /*v335*/
    dd 0xD72100CB, 0x00039FCE   ; v_cvt_pk_norm_i16_f32 v203 /*v459*/, v206 /*v462*/, v207 /*v463*/
    dd 0xCC1FC054, 0x1C38C554   ; v_pk_fma_f32 v[84:85] /*v[340:341]*/, v[84:85] /*v[340:341]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D4, 0x1FB0C5D4   ; v_pk_fma_f32 v[212:213] /*v[468:469]*/, v[212:213] /*v[468:469]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC056, 0x1C38C556   ; v_pk_fma_f32 v[86:87] /*v[342:343]*/, v[86:87] /*v[342:343]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D6, 0x1FB0C5D6   ; v_pk_fma_f32 v[214:215] /*v[470:471]*/, v[214:215] /*v[470:471]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210050, 0x0002A350   ; v_cvt_pk_norm_i16_f32 v80 /*v336*/, v80 /*v336*/, v81 /*v337*/
    dd 0xD72100D0, 0x0003A3D0   ; v_cvt_pk_norm_i16_f32 v208 /*v464*/, v208 /*v464*/, v209 /*v465*/
    dd 0xD7210051, 0x0002A752   ; v_cvt_pk_norm_i16_f32 v81 /*v337*/, v82 /*v338*/, v83 /*v339*/
    dd 0xD72100D1, 0x0003A7D2   ; v_cvt_pk_norm_i16_f32 v209 /*v465*/, v210 /*v466*/, v211 /*v467*/
    dd 0xCC1FC058, 0x1C38C558   ; v_pk_fma_f32 v[88:89] /*v[344:345]*/, v[88:89] /*v[344:345]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0D8, 0x1FB0C5D8   ; v_pk_fma_f32 v[216:217] /*v[472:473]*/, v[216:217] /*v[472:473]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC05A, 0x1C38C55A   ; v_pk_fma_f32 v[90:91] /*v[346:347]*/, v[90:91] /*v[346:347]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0DA, 0x1FB0C5DA   ; v_pk_fma_f32 v[218:219] /*v[474:475]*/, v[218:219] /*v[474:475]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210052, 0x0002AB54   ; v_cvt_pk_norm_i16_f32 v82 /*v338*/, v84 /*v340*/, v85 /*v341*/
    dd 0xD72100D2, 0x0003ABD4   ; v_cvt_pk_norm_i16_f32 v210 /*v466*/, v212 /*v468*/, v213 /*v469*/
    dd 0xD7210053, 0x0002AF56   ; v_cvt_pk_norm_i16_f32 v83 /*v339*/, v86 /*v342*/, v87 /*v343*/
    dd 0xD72100D3, 0x0003AFD6   ; v_cvt_pk_norm_i16_f32 v211 /*v467*/, v214 /*v470*/, v215 /*v471*/
    dd 0xCC1FC05C, 0x1C38C55C   ; v_pk_fma_f32 v[92:93] /*v[348:349]*/, v[92:93] /*v[348:349]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0DC, 0x1FB0C5DC   ; v_pk_fma_f32 v[220:221] /*v[476:477]*/, v[220:221] /*v[476:477]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC05E, 0x1C38C55E   ; v_pk_fma_f32 v[94:95] /*v[350:351]*/, v[94:95] /*v[350:351]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0DE, 0x1FB0C5DE   ; v_pk_fma_f32 v[222:223] /*v[478:479]*/, v[222:223] /*v[478:479]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210058, 0x0002B358   ; v_cvt_pk_norm_i16_f32 v88 /*v344*/, v88 /*v344*/, v89 /*v345*/
    dd 0xD72100D8, 0x0003B3D8   ; v_cvt_pk_norm_i16_f32 v216 /*v472*/, v216 /*v472*/, v217 /*v473*/
    dd 0xD7210059, 0x0002B75A   ; v_cvt_pk_norm_i16_f32 v89 /*v345*/, v90 /*v346*/, v91 /*v347*/
    dd 0xD72100D9, 0x0003B7DA   ; v_cvt_pk_norm_i16_f32 v217 /*v473*/, v218 /*v474*/, v219 /*v475*/
    dd 0xCC1FC060, 0x1C38C560   ; v_pk_fma_f32 v[96:97] /*v[352:353]*/, v[96:97] /*v[352:353]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0E0, 0x1FB0C5E0   ; v_pk_fma_f32 v[224:225] /*v[480:481]*/, v[224:225] /*v[480:481]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC062, 0x1C38C562   ; v_pk_fma_f32 v[98:99] /*v[354:355]*/, v[98:99] /*v[354:355]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0E2, 0x1FB0C5E2   ; v_pk_fma_f32 v[226:227] /*v[482:483]*/, v[226:227] /*v[482:483]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD721005A, 0x0002BB5C   ; v_cvt_pk_norm_i16_f32 v90 /*v346*/, v92 /*v348*/, v93 /*v349*/
    dd 0xD72100DA, 0x0003BBDC   ; v_cvt_pk_norm_i16_f32 v218 /*v474*/, v220 /*v476*/, v221 /*v477*/
    dd 0xD721005B, 0x0002BF5E   ; v_cvt_pk_norm_i16_f32 v91 /*v347*/, v94 /*v350*/, v95 /*v351*/
    dd 0xD72100DB, 0x0003BFDE   ; v_cvt_pk_norm_i16_f32 v219 /*v475*/, v222 /*v478*/, v223 /*v479*/
    dd 0xCC1FC064, 0x1C38C564   ; v_pk_fma_f32 v[100:101] /*v[356:357]*/, v[100:101] /*v[356:357]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0E4, 0x1FB0C5E4   ; v_pk_fma_f32 v[228:229] /*v[484:485]*/, v[228:229] /*v[484:485]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xCC1FC066, 0x1C38C566   ; v_pk_fma_f32 v[102:103] /*v[358:359]*/, v[102:103] /*v[358:359]*/, s[98:99], v[14:15] /*v[270:271]*/ clamp
    dd 0xCC1FC0E6, 0x1FB0C5E6   ; v_pk_fma_f32 v[230:231] /*v[486:487]*/, v[230:231] /*v[486:487]*/, s[98:99], v[236:237] /*v[492:493]*/ clamp
    dd 0xD7210060, 0x0002C360   ; v_cvt_pk_norm_i16_f32 v96 /*v352*/, v96 /*v352*/, v97 /*v353*/
    dd 0xD72100E0, 0x0003C3E0   ; v_cvt_pk_norm_i16_f32 v224 /*v480*/, v224 /*v480*/, v225 /*v481*/
    dd 0xD7210061, 0x0002C762   ; v_cvt_pk_norm_i16_f32 v97 /*v353*/, v98 /*v354*/, v99 /*v355*/
    dd 0xD72100E1, 0x0003C7E2   ; v_cvt_pk_norm_i16_f32 v225 /*v481*/, v226 /*v482*/, v227 /*v483*/
    dd 0xD7210062, 0x0002CB64   ; v_cvt_pk_norm_i16_f32 v98 /*v354*/, v100 /*v356*/, v101 /*v357*/
    dd 0xD72100E2, 0x0003CBE4   ; v_cvt_pk_norm_i16_f32 v226 /*v482*/, v228 /*v484*/, v229 /*v485*/
    dd 0xD7210063, 0x0002CF66   ; v_cvt_pk_norm_i16_f32 v99 /*v355*/, v102 /*v358*/, v103 /*v359*/
    dd 0xD72100E3, 0x0003CFE6   ; v_cvt_pk_norm_i16_f32 v227 /*v483*/, v230 /*v486*/, v231 /*v487*/
    dd 0xD6C40048, 0x0001E548   ; v_cvt_scalef32_pk8_fp8_f16 v[72:73] /*v[328:329]*/, v[72:75] /*v[328:331]*/, 1.0
    dd 0xD6C400C8, 0x0001E5C8   ; v_cvt_scalef32_pk8_fp8_f16 v[200:201] /*v[456:457]*/, v[200:203] /*v[456:459]*/, 1.0
    dd 0xD6C4004A, 0x0001E550   ; v_cvt_scalef32_pk8_fp8_f16 v[74:75] /*v[330:331]*/, v[80:83] /*v[336:339]*/, 1.0
    dd 0xD6C400CA, 0x0001E5D0   ; v_cvt_scalef32_pk8_fp8_f16 v[202:203] /*v[458:459]*/, v[208:211] /*v[464:467]*/, 1.0
    dd 0xD6C4004C, 0x0001E558   ; v_cvt_scalef32_pk8_fp8_f16 v[76:77] /*v[332:333]*/, v[88:91] /*v[344:347]*/, 1.0
    dd 0xD6C400CC, 0x0001E5D8   ; v_cvt_scalef32_pk8_fp8_f16 v[204:205] /*v[460:461]*/, v[216:219] /*v[472:475]*/, 1.0
    dd 0xD6C4004E, 0x0001E560   ; v_cvt_scalef32_pk8_fp8_f16 v[78:79] /*v[334:335]*/, v[96:99] /*v[352:355]*/, 1.0
    dd 0xD6C400CE, 0x0001E5E0   ; v_cvt_scalef32_pk8_fp8_f16 v[206:207] /*v[462:463]*/, v[224:227] /*v[480:483]*/, 1.0
    dd 0xCC6A2050, 0x1A0291F6   ; v_wmma_f32_16x16x64_fp8_fp8 v[80:87] /*v[336:343]*/, v[246:253] /*v[502:509]*/, v[72:79] /*v[328:335]*/, 0 matrix_a_reuse
    dd 0xCC6A00D0, 0x1A0391F6   ; v_wmma_f32_16x16x64_fp8_fp8 v[208:215] /*v[464:471]*/, v[246:253] /*v[502:509]*/, v[200:207] /*v[456:463]*/, 0
    dd 0xBF860000   ; s_set_vgpr_msb 0
L_772c:
    dd 0x7E000000   ; v_nop
    dd 0x7E000000   ; v_nop
    dd 0x7E000000   ; v_nop
    dd 0x7E000000   ; v_nop
    dd 0xBFA00000 | ((((L_2948 - $) - 4) >> 2) & 0xFFFF)   ; s_branch L_2948
L_7740:
    dd 0x7E000000   ; v_nop
    dd 0x7E000000   ; v_nop
    dd 0x7E000000   ; v_nop
    dd 0x7E000000   ; v_nop
    dd 0xBFC60000   ; s_wait_dscnt 0x0
    dd 0x3625FE8F   ; v_and_b32_e32 v18, 15, v255
    dd 0x3227FE84   ; v_lshrrev_b32_e32 v19, 4, v255
    dd 0x160824FF, 0x00000110   ; v_mul_u32_u24_e32 v4, 0x110, v18
    dd 0xD6460004, 0x04110B13   ; v_lshl_add_u32 v4, v19, 5, v4
    dd 0x4A080832   ; v_add_nc_u32_e32 v4, s50, v4
    dd 0xD6460005, 0x00C90512   ; v_lshl_add_u32 v5, v18, 2, s50
    dd 0x7E120317   ; v_mov_b32_e32 v9, v23
    dd 0xD414006A, 0x00010109   ; v_cmp_gt_f32_e64 vcc_lo, v9, 0
    dd 0x022012F2   ; v_cndmask_b32_e32 v16, 1.0, v9, vcc_lo
    dd 0x7E224F10   ; v_log_f32_e32 v17, v16
    dd 0xD6130011, 0x04461508   ; v_fma_f32 v17, v8, v10, v17
    dd 0x062222FF, 0xC1000000   ; v_add_f32_e32 v17, 0xc1000000, v17
    dd 0x022222FF, 0xFF800000   ; v_cndmask_b32_e32 v17, 0xff800000, v17, vcc_lo
    dd 0x7E205510   ; v_rcp_f32_e32 v16, v16
    dd 0xD760006A, 0x000107FE   ; v_readlane_b32 vcc_lo, v254, 3
    dd 0x101C206A   ; v_mul_f32_e32 v14, vcc_lo, v16
    dd 0x7E1E030E   ; v_mov_b32_e32 v15, v14
    dd 0xCC280028, 0x18021D28   ; v_pk_mul_f32 v[40:41], v[40:41], v[14:15]
    dd 0xCC28002A, 0x18021D2A   ; v_pk_mul_f32 v[42:43], v[42:43], v[14:15]
    dd 0xCC28002C, 0x18021D2C   ; v_pk_mul_f32 v[44:45], v[44:45], v[14:15]
    dd 0xCC28002E, 0x18021D2E   ; v_pk_mul_f32 v[46:47], v[46:47], v[14:15]
    dd 0xCC280030, 0x18021D30   ; v_pk_mul_f32 v[48:49], v[48:49], v[14:15]
    dd 0xCC280032, 0x18021D32   ; v_pk_mul_f32 v[50:51], v[50:51], v[14:15]
    dd 0xCC280034, 0x18021D34   ; v_pk_mul_f32 v[52:53], v[52:53], v[14:15]
    dd 0xCC280036, 0x18021D36   ; v_pk_mul_f32 v[54:55], v[54:55], v[14:15]
    dd 0xCC280038, 0x18021D38   ; v_pk_mul_f32 v[56:57], v[56:57], v[14:15]
    dd 0xCC28003A, 0x18021D3A   ; v_pk_mul_f32 v[58:59], v[58:59], v[14:15]
    dd 0xCC28003C, 0x18021D3C   ; v_pk_mul_f32 v[60:61], v[60:61], v[14:15]
    dd 0xCC28003E, 0x18021D3E   ; v_pk_mul_f32 v[62:63], v[62:63], v[14:15]
    dd 0xCC280040, 0x18021D40   ; v_pk_mul_f32 v[64:65], v[64:65], v[14:15]
    dd 0xCC280042, 0x18021D42   ; v_pk_mul_f32 v[66:67], v[66:67], v[14:15]
    dd 0xCC280044, 0x18021D44   ; v_pk_mul_f32 v[68:69], v[68:69], v[14:15]
    dd 0xCC280046, 0x18021D46   ; v_pk_mul_f32 v[70:71], v[70:71], v[14:15]
    dd 0xDB7C0000, 0x00002804   ; ds_store_b128 v4, v[40:43]
    dd 0xDB7C0010, 0x00002C04   ; ds_store_b128 v4, v[44:47] offset:16
    dd 0xDB7C0040, 0x00003004   ; ds_store_b128 v4, v[48:51] offset:64
    dd 0xDB7C0050, 0x00003404   ; ds_store_b128 v4, v[52:55] offset:80
    dd 0xDB7C0080, 0x00003804   ; ds_store_b128 v4, v[56:59] offset:128
    dd 0xDB7C0090, 0x00003C04   ; ds_store_b128 v4, v[60:63] offset:144
    dd 0xDB7C00C0, 0x00004004   ; ds_store_b128 v4, v[64:67] offset:192
    dd 0xDB7C00D0, 0x00004404   ; ds_store_b128 v4, v[68:71] offset:208
    dd 0xBEFE00FF, 0x0000FFFF   ; s_mov_b32 exec_lo, 0xffff
    dd 0xD8344400, 0x00001105   ; ds_store_b32 v5, v17 offset:17408
    dd 0xBEFE00C1   ; s_mov_b32 exec_lo, -1
    dd 0x7E1203F5   ; v_mov_b32_e32 v9, v245
    dd 0xD414006A, 0x00010109   ; v_cmp_gt_f32_e64 vcc_lo, v9, 0
    dd 0x022012F2   ; v_cndmask_b32_e32 v16, 1.0, v9, vcc_lo
    dd 0x7E224F10   ; v_log_f32_e32 v17, v16
    dd 0xD6130011, 0x044615E8   ; v_fma_f32 v17, v232, v10, v17
    dd 0x062222FF, 0xC1000000   ; v_add_f32_e32 v17, 0xc1000000, v17
    dd 0x022222FF, 0xFF800000   ; v_cndmask_b32_e32 v17, 0xff800000, v17, vcc_lo
    dd 0x7E205510   ; v_rcp_f32_e32 v16, v16
    dd 0xD760006A, 0x000107FE   ; v_readlane_b32 vcc_lo, v254, 3
    dd 0x11D8206A   ; v_mul_f32_e32 v236, vcc_lo, v16
    dd 0x7FDA03EC   ; v_mov_b32_e32 v237, v236
    dd 0xCC2800A8, 0x1803D9A8   ; v_pk_mul_f32 v[168:169], v[168:169], v[236:237]
    dd 0xCC2800AA, 0x1803D9AA   ; v_pk_mul_f32 v[170:171], v[170:171], v[236:237]
    dd 0xCC2800AC, 0x1803D9AC   ; v_pk_mul_f32 v[172:173], v[172:173], v[236:237]
    dd 0xCC2800AE, 0x1803D9AE   ; v_pk_mul_f32 v[174:175], v[174:175], v[236:237]
    dd 0xCC2800B0, 0x1803D9B0   ; v_pk_mul_f32 v[176:177], v[176:177], v[236:237]
    dd 0xCC2800B2, 0x1803D9B2   ; v_pk_mul_f32 v[178:179], v[178:179], v[236:237]
    dd 0xCC2800B4, 0x1803D9B4   ; v_pk_mul_f32 v[180:181], v[180:181], v[236:237]
    dd 0xCC2800B6, 0x1803D9B6   ; v_pk_mul_f32 v[182:183], v[182:183], v[236:237]
    dd 0xCC2800B8, 0x1803D9B8   ; v_pk_mul_f32 v[184:185], v[184:185], v[236:237]
    dd 0xCC2800BA, 0x1803D9BA   ; v_pk_mul_f32 v[186:187], v[186:187], v[236:237]
    dd 0xCC2800BC, 0x1803D9BC   ; v_pk_mul_f32 v[188:189], v[188:189], v[236:237]
    dd 0xCC2800BE, 0x1803D9BE   ; v_pk_mul_f32 v[190:191], v[190:191], v[236:237]
    dd 0xCC2800C0, 0x1803D9C0   ; v_pk_mul_f32 v[192:193], v[192:193], v[236:237]
    dd 0xCC2800C2, 0x1803D9C2   ; v_pk_mul_f32 v[194:195], v[194:195], v[236:237]
    dd 0xCC2800C4, 0x1803D9C4   ; v_pk_mul_f32 v[196:197], v[196:197], v[236:237]
    dd 0xCC2800C6, 0x1803D9C6   ; v_pk_mul_f32 v[198:199], v[198:199], v[236:237]
    dd 0xDB7C1100, 0x0000A804   ; ds_store_b128 v4, v[168:171] offset:4352
    dd 0xDB7C1110, 0x0000AC04   ; ds_store_b128 v4, v[172:175] offset:4368
    dd 0xDB7C1140, 0x0000B004   ; ds_store_b128 v4, v[176:179] offset:4416
    dd 0xDB7C1150, 0x0000B404   ; ds_store_b128 v4, v[180:183] offset:4432
    dd 0xDB7C1180, 0x0000B804   ; ds_store_b128 v4, v[184:187] offset:4480
    dd 0xDB7C1190, 0x0000BC04   ; ds_store_b128 v4, v[188:191] offset:4496
    dd 0xDB7C11C0, 0x0000C004   ; ds_store_b128 v4, v[192:195] offset:4544
    dd 0xDB7C11D0, 0x0000C404   ; ds_store_b128 v4, v[196:199] offset:4560
    dd 0xBEFE00FF, 0x0000FFFF   ; s_mov_b32 exec_lo, 0xffff
    dd 0xD8344440, 0x00001105   ; ds_store_b32 v5, v17 offset:17472
    dd 0xBEFE00C1   ; s_mov_b32 exec_lo, -1
    dd 0xBF860001   ; s_set_vgpr_msb 1
    dd 0x7E900328   ; v_mov_b32_e32 v72, v40 /*v296*/
    dd 0x7F9003A8   ; v_mov_b32_e32 v200, v168 /*v424*/
    dd 0x7E920329   ; v_mov_b32_e32 v73, v41 /*v297*/
    dd 0x7F9203A9   ; v_mov_b32_e32 v201, v169 /*v425*/
    dd 0x7E94032A   ; v_mov_b32_e32 v74, v42 /*v298*/
    dd 0x7F9403AA   ; v_mov_b32_e32 v202, v170 /*v426*/
    dd 0x7E96032B   ; v_mov_b32_e32 v75, v43 /*v299*/
    dd 0x7F9603AB   ; v_mov_b32_e32 v203, v171 /*v427*/
    dd 0x7E98032C   ; v_mov_b32_e32 v76, v44 /*v300*/
    dd 0x7F9803AC   ; v_mov_b32_e32 v204, v172 /*v428*/
    dd 0x7E9A032D   ; v_mov_b32_e32 v77, v45 /*v301*/
    dd 0x7F9A03AD   ; v_mov_b32_e32 v205, v173 /*v429*/
    dd 0x7E9C032E   ; v_mov_b32_e32 v78, v46 /*v302*/
    dd 0x7F9C03AE   ; v_mov_b32_e32 v206, v174 /*v430*/
    dd 0x7E9E032F   ; v_mov_b32_e32 v79, v47 /*v303*/
    dd 0x7F9E03AF   ; v_mov_b32_e32 v207, v175 /*v431*/
    dd 0x7EA00330   ; v_mov_b32_e32 v80, v48 /*v304*/
    dd 0x7FA003B0   ; v_mov_b32_e32 v208, v176 /*v432*/
    dd 0x7EA20331   ; v_mov_b32_e32 v81, v49 /*v305*/
    dd 0x7FA203B1   ; v_mov_b32_e32 v209, v177 /*v433*/
    dd 0x7EA40332   ; v_mov_b32_e32 v82, v50 /*v306*/
    dd 0x7FA403B2   ; v_mov_b32_e32 v210, v178 /*v434*/
    dd 0x7EA60333   ; v_mov_b32_e32 v83, v51 /*v307*/
    dd 0x7FA603B3   ; v_mov_b32_e32 v211, v179 /*v435*/
    dd 0x7EA80334   ; v_mov_b32_e32 v84, v52 /*v308*/
    dd 0x7FA803B4   ; v_mov_b32_e32 v212, v180 /*v436*/
    dd 0x7EAA0335   ; v_mov_b32_e32 v85, v53 /*v309*/
    dd 0x7FAA03B5   ; v_mov_b32_e32 v213, v181 /*v437*/
    dd 0x7EAC0336   ; v_mov_b32_e32 v86, v54 /*v310*/
    dd 0x7FAC03B6   ; v_mov_b32_e32 v214, v182 /*v438*/
    dd 0x7EAE0337   ; v_mov_b32_e32 v87, v55 /*v311*/
    dd 0x7FAE03B7   ; v_mov_b32_e32 v215, v183 /*v439*/
    dd 0x7EB00338   ; v_mov_b32_e32 v88, v56 /*v312*/
    dd 0x7FB003B8   ; v_mov_b32_e32 v216, v184 /*v440*/
    dd 0x7EB20339   ; v_mov_b32_e32 v89, v57 /*v313*/
    dd 0x7FB203B9   ; v_mov_b32_e32 v217, v185 /*v441*/
    dd 0x7EB4033A   ; v_mov_b32_e32 v90, v58 /*v314*/
    dd 0x7FB403BA   ; v_mov_b32_e32 v218, v186 /*v442*/
    dd 0x7EB6033B   ; v_mov_b32_e32 v91, v59 /*v315*/
    dd 0x7FB603BB   ; v_mov_b32_e32 v219, v187 /*v443*/
    dd 0x7EB8033C   ; v_mov_b32_e32 v92, v60 /*v316*/
    dd 0x7FB803BC   ; v_mov_b32_e32 v220, v188 /*v444*/
    dd 0x7EBA033D   ; v_mov_b32_e32 v93, v61 /*v317*/
    dd 0x7FBA03BD   ; v_mov_b32_e32 v221, v189 /*v445*/
    dd 0x7EBC033E   ; v_mov_b32_e32 v94, v62 /*v318*/
    dd 0x7FBC03BE   ; v_mov_b32_e32 v222, v190 /*v446*/
    dd 0x7EBE033F   ; v_mov_b32_e32 v95, v63 /*v319*/
    dd 0x7FBE03BF   ; v_mov_b32_e32 v223, v191 /*v447*/
    dd 0x7EC00340   ; v_mov_b32_e32 v96, v64 /*v320*/
    dd 0x7FC003C0   ; v_mov_b32_e32 v224, v192 /*v448*/
    dd 0x7EC20341   ; v_mov_b32_e32 v97, v65 /*v321*/
    dd 0x7FC203C1   ; v_mov_b32_e32 v225, v193 /*v449*/
    dd 0x7EC40342   ; v_mov_b32_e32 v98, v66 /*v322*/
    dd 0x7FC403C2   ; v_mov_b32_e32 v226, v194 /*v450*/
    dd 0x7EC60343   ; v_mov_b32_e32 v99, v67 /*v323*/
    dd 0x7FC603C3   ; v_mov_b32_e32 v227, v195 /*v451*/
    dd 0x7EC80344   ; v_mov_b32_e32 v100, v68 /*v324*/
    dd 0x7FC803C4   ; v_mov_b32_e32 v228, v196 /*v452*/
    dd 0x7ECA0345   ; v_mov_b32_e32 v101, v69 /*v325*/
    dd 0x7FCA03C5   ; v_mov_b32_e32 v229, v197 /*v453*/
    dd 0x7ECC0346   ; v_mov_b32_e32 v102, v70 /*v326*/
    dd 0x7FCC03C6   ; v_mov_b32_e32 v230, v198 /*v454*/
    dd 0x7ECE0347   ; v_mov_b32_e32 v103, v71 /*v327*/
    dd 0x7FCE03C7   ; v_mov_b32_e32 v231, v199 /*v455*/
    dd 0x7E0C0308   ; v_mov_b32_e32 v6, v8 /*v264*/
    dd 0x7E0E03E8   ; v_mov_b32_e32 v7, v232 /*v488*/
    dd 0x7ED00317   ; v_mov_b32_e32 v104, v23 /*v279*/
    dd 0x7ED203F5   ; v_mov_b32_e32 v105, v245 /*v501*/
    dd 0xBF860000   ; s_set_vgpr_msb 0
    dd 0x7E120368   ; v_mov_b32_e32 v9, v104
    dd 0xD414006A, 0x00010109   ; v_cmp_gt_f32_e64 vcc_lo, v9, 0
    dd 0x022012F2   ; v_cndmask_b32_e32 v16, 1.0, v9, vcc_lo
    dd 0x7E224F10   ; v_log_f32_e32 v17, v16
    dd 0xD6130011, 0x04461506   ; v_fma_f32 v17, v6, v10, v17
    dd 0x062222FF, 0xC1000000   ; v_add_f32_e32 v17, 0xc1000000, v17
    dd 0x022222FF, 0xFF800000   ; v_cndmask_b32_e32 v17, 0xff800000, v17, vcc_lo
    dd 0x7E205510   ; v_rcp_f32_e32 v16, v16
    dd 0xD760006A, 0x000107FE   ; v_readlane_b32 vcc_lo, v254, 3
    dd 0x101C206A   ; v_mul_f32_e32 v14, vcc_lo, v16
    dd 0x7E1E030E   ; v_mov_b32_e32 v15, v14
    dd 0xCC280048, 0x18021D48   ; v_pk_mul_f32 v[72:73], v[72:73], v[14:15]
    dd 0xCC28004A, 0x18021D4A   ; v_pk_mul_f32 v[74:75], v[74:75], v[14:15]
    dd 0xCC28004C, 0x18021D4C   ; v_pk_mul_f32 v[76:77], v[76:77], v[14:15]
    dd 0xCC28004E, 0x18021D4E   ; v_pk_mul_f32 v[78:79], v[78:79], v[14:15]
    dd 0xCC280050, 0x18021D50   ; v_pk_mul_f32 v[80:81], v[80:81], v[14:15]
    dd 0xCC280052, 0x18021D52   ; v_pk_mul_f32 v[82:83], v[82:83], v[14:15]
    dd 0xCC280054, 0x18021D54   ; v_pk_mul_f32 v[84:85], v[84:85], v[14:15]
    dd 0xCC280056, 0x18021D56   ; v_pk_mul_f32 v[86:87], v[86:87], v[14:15]
    dd 0xCC280058, 0x18021D58   ; v_pk_mul_f32 v[88:89], v[88:89], v[14:15]
    dd 0xCC28005A, 0x18021D5A   ; v_pk_mul_f32 v[90:91], v[90:91], v[14:15]
    dd 0xCC28005C, 0x18021D5C   ; v_pk_mul_f32 v[92:93], v[92:93], v[14:15]
    dd 0xCC28005E, 0x18021D5E   ; v_pk_mul_f32 v[94:95], v[94:95], v[14:15]
    dd 0xCC280060, 0x18021D60   ; v_pk_mul_f32 v[96:97], v[96:97], v[14:15]
    dd 0xCC280062, 0x18021D62   ; v_pk_mul_f32 v[98:99], v[98:99], v[14:15]
    dd 0xCC280064, 0x18021D64   ; v_pk_mul_f32 v[100:101], v[100:101], v[14:15]
    dd 0xCC280066, 0x18021D66   ; v_pk_mul_f32 v[102:103], v[102:103], v[14:15]
    dd 0xDB7C2200, 0x00004804   ; ds_store_b128 v4, v[72:75] offset:8704
    dd 0xDB7C2210, 0x00004C04   ; ds_store_b128 v4, v[76:79] offset:8720
    dd 0xDB7C2240, 0x00005004   ; ds_store_b128 v4, v[80:83] offset:8768
    dd 0xDB7C2250, 0x00005404   ; ds_store_b128 v4, v[84:87] offset:8784
    dd 0xDB7C2280, 0x00005804   ; ds_store_b128 v4, v[88:91] offset:8832
    dd 0xDB7C2290, 0x00005C04   ; ds_store_b128 v4, v[92:95] offset:8848
    dd 0xDB7C22C0, 0x00006004   ; ds_store_b128 v4, v[96:99] offset:8896
    dd 0xDB7C22D0, 0x00006404   ; ds_store_b128 v4, v[100:103] offset:8912
    dd 0xBEFE00FF, 0x0000FFFF   ; s_mov_b32 exec_lo, 0xffff
    dd 0xD8344480, 0x00001105   ; ds_store_b32 v5, v17 offset:17536
    dd 0xBEFE00C1   ; s_mov_b32 exec_lo, -1
    dd 0x7E120369   ; v_mov_b32_e32 v9, v105
    dd 0xD414006A, 0x00010109   ; v_cmp_gt_f32_e64 vcc_lo, v9, 0
    dd 0x022012F2   ; v_cndmask_b32_e32 v16, 1.0, v9, vcc_lo
    dd 0x7E224F10   ; v_log_f32_e32 v17, v16
    dd 0xD6130011, 0x04461507   ; v_fma_f32 v17, v7, v10, v17
    dd 0x062222FF, 0xC1000000   ; v_add_f32_e32 v17, 0xc1000000, v17
    dd 0x022222FF, 0xFF800000   ; v_cndmask_b32_e32 v17, 0xff800000, v17, vcc_lo
    dd 0x7E205510   ; v_rcp_f32_e32 v16, v16
    dd 0xD760006A, 0x000107FE   ; v_readlane_b32 vcc_lo, v254, 3
    dd 0x11D8206A   ; v_mul_f32_e32 v236, vcc_lo, v16
    dd 0x7FDA03EC   ; v_mov_b32_e32 v237, v236
    dd 0xCC2800C8, 0x1803D9C8   ; v_pk_mul_f32 v[200:201], v[200:201], v[236:237]
    dd 0xCC2800CA, 0x1803D9CA   ; v_pk_mul_f32 v[202:203], v[202:203], v[236:237]
    dd 0xCC2800CC, 0x1803D9CC   ; v_pk_mul_f32 v[204:205], v[204:205], v[236:237]
    dd 0xCC2800CE, 0x1803D9CE   ; v_pk_mul_f32 v[206:207], v[206:207], v[236:237]
    dd 0xCC2800D0, 0x1803D9D0   ; v_pk_mul_f32 v[208:209], v[208:209], v[236:237]
    dd 0xCC2800D2, 0x1803D9D2   ; v_pk_mul_f32 v[210:211], v[210:211], v[236:237]
    dd 0xCC2800D4, 0x1803D9D4   ; v_pk_mul_f32 v[212:213], v[212:213], v[236:237]
    dd 0xCC2800D6, 0x1803D9D6   ; v_pk_mul_f32 v[214:215], v[214:215], v[236:237]
    dd 0xCC2800D8, 0x1803D9D8   ; v_pk_mul_f32 v[216:217], v[216:217], v[236:237]
    dd 0xCC2800DA, 0x1803D9DA   ; v_pk_mul_f32 v[218:219], v[218:219], v[236:237]
    dd 0xCC2800DC, 0x1803D9DC   ; v_pk_mul_f32 v[220:221], v[220:221], v[236:237]
    dd 0xCC2800DE, 0x1803D9DE   ; v_pk_mul_f32 v[222:223], v[222:223], v[236:237]
    dd 0xCC2800E0, 0x1803D9E0   ; v_pk_mul_f32 v[224:225], v[224:225], v[236:237]
    dd 0xCC2800E2, 0x1803D9E2   ; v_pk_mul_f32 v[226:227], v[226:227], v[236:237]
    dd 0xCC2800E4, 0x1803D9E4   ; v_pk_mul_f32 v[228:229], v[228:229], v[236:237]
    dd 0xCC2800E6, 0x1803D9E6   ; v_pk_mul_f32 v[230:231], v[230:231], v[236:237]
    dd 0xDB7C3300, 0x0000C804   ; ds_store_b128 v4, v[200:203] offset:13056
    dd 0xDB7C3310, 0x0000CC04   ; ds_store_b128 v4, v[204:207] offset:13072
    dd 0xDB7C3340, 0x0000D004   ; ds_store_b128 v4, v[208:211] offset:13120
    dd 0xDB7C3350, 0x0000D404   ; ds_store_b128 v4, v[212:215] offset:13136
    dd 0xDB7C3380, 0x0000D804   ; ds_store_b128 v4, v[216:219] offset:13184
    dd 0xDB7C3390, 0x0000DC04   ; ds_store_b128 v4, v[220:223] offset:13200
    dd 0xDB7C33C0, 0x0000E004   ; ds_store_b128 v4, v[224:227] offset:13248
    dd 0xDB7C33D0, 0x0000E404   ; ds_store_b128 v4, v[228:231] offset:13264
    dd 0xBEFE00FF, 0x0000FFFF   ; s_mov_b32 exec_lo, 0xffff
    dd 0xD83444C0, 0x00001105   ; ds_store_b32 v5, v17 offset:17600
    dd 0xBEFE00C1   ; s_mov_b32 exec_lo, -1
    dd 0xF4003500, 0xF8000080   ; s_load_b64 s[84:85], s[0:1], 0x80
    dd 0xF4003880, 0xF8000088   ; s_load_b64 s[98:99], s[0:1], 0x88
    dd 0xBFC70000   ; s_wait_kmcnt 0x0
    dd 0x8B55FF55, 0x01FFFFFF   ; s_and_b32 s85, s85, 0x1ffffff
    dd 0xBF108054   ; s_cmp_eq_u64 s[84:85], 0
    dd 0xBFA20000 | ((((L_7d64 - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc1 L_7d64
    dd 0x3229FE82   ; v_lshrrev_b32_e32 v20, 2, v255
    dd 0x362BFE83   ; v_and_b32_e32 v21, 3, v255
    dd 0x84478368   ; s_lshl_b32 s71, s104, 3
    dd 0x4A242847   ; v_add_nc_u32_e32 v18, s71, v20
    dd 0x30242487   ; v_lshlrev_b32_e32 v18, 7, v18
    dd 0xD6460012, 0x04490B15   ; v_lshl_add_u32 v18, v21, 5, v18
    dd 0x96473802   ; s_mul_i32 s71, s2, s56
    dd 0x4A242447   ; v_add_nc_u32_e32 v18, s71, v18
    dd 0xD5260013, 0x00004058   ; v_sub_nc_u32_e64 v19, s88, s32
    dd 0x4A262513   ; v_add_nc_u32_e32 v19, v19, v18
    dd 0x7E287438   ; v_ctz_i32_b32_e32 v20, s56
    dd 0x322A2714   ; v_lshrrev_b32_e32 v21, v20, v19
    dd 0xD6100013, 0x04510113   ; v_bfe_u32 v19, v19, 0, v20
    dd 0xD60B0013, 0x044CC515   ; v_mad_u32_u24 v19, v21, s98, v19
    dd 0xEE05C054, 0x000000C8, 0x00000013   ; global_load_b128 v[200:203], v19, s[84:85]
    dd 0xEE05C054, 0x000000CC, 0x00001013   ; global_load_b128 v[204:207], v19, s[84:85] offset:16
L_7d64:
    dd 0xBFC60000   ; s_wait_dscnt 0x0
    dd 0xBE804EC1   ; s_barrier_signal -1
    dd 0xBF94FFFF   ; s_barrier_wait 0xffff
    dd 0x3229FE82   ; v_lshrrev_b32_e32 v20, 2, v255
    dd 0x362BFE83   ; v_and_b32_e32 v21, 3, v255
    dd 0xBEE90002   ; s_mov_b32 s105, s2
L_7d7c:
    dd 0x84468369   ; s_lshl_b32 s70, s105, 3
    dd 0x4A2C2846   ; v_add_nc_u32_e32 v22, s70, v20
    dd 0x162E2CFF, 0x00000110   ; v_mul_u32_u24_e32 v23, 0x110, v22
    dd 0xD6460017, 0x045D0D15   ; v_lshl_add_u32 v23, v21, 6, v23
    dd 0x302C2C82   ; v_lshlrev_b32_e32 v22, 2, v22
    dd 0x4A202E80   ; v_add_nc_u32_e32 v16, 0, v23
    dd 0x4A222C80   ; v_add_nc_u32_e32 v17, 0, v22
    dd 0xD8D84400, 0xA8000011   ; ds_load_b32 v168, v17 offset:17408
    dd 0xDBFC0000, 0x28000010   ; ds_load_b128 v[40:43], v16
    dd 0xDBFC0010, 0x2C000010   ; ds_load_b128 v[44:47], v16 offset:16
    dd 0xDBFC0020, 0x30000010   ; ds_load_b128 v[48:51], v16 offset:32
    dd 0xDBFC0030, 0x34000010   ; ds_load_b128 v[52:55], v16 offset:48
    dd 0x4A202EFF, 0x00006000   ; v_add_nc_u32_e32 v16, 0x6000, v23
    dd 0x4A222CFF, 0x00006000   ; v_add_nc_u32_e32 v17, 0x6000, v22
    dd 0xD8D84400, 0xA9000011   ; ds_load_b32 v169, v17 offset:17408
    dd 0xDBFC0000, 0x38000010   ; ds_load_b128 v[56:59], v16
    dd 0xDBFC0010, 0x3C000010   ; ds_load_b128 v[60:63], v16 offset:16
    dd 0xDBFC0020, 0x40000010   ; ds_load_b128 v[64:67], v16 offset:32
    dd 0xDBFC0030, 0x44000010   ; ds_load_b128 v[68:71], v16 offset:48
    dd 0x4A202EFF, 0x0000C000   ; v_add_nc_u32_e32 v16, 0xc000, v23
    dd 0x4A222CFF, 0x0000C000   ; v_add_nc_u32_e32 v17, 0xc000, v22
    dd 0xD8D84400, 0xAA000011   ; ds_load_b32 v170, v17 offset:17408
    dd 0xDBFC0000, 0x48000010   ; ds_load_b128 v[72:75], v16
    dd 0xDBFC0010, 0x4C000010   ; ds_load_b128 v[76:79], v16 offset:16
    dd 0xDBFC0020, 0x50000010   ; ds_load_b128 v[80:83], v16 offset:32
    dd 0xDBFC0030, 0x54000010   ; ds_load_b128 v[84:87], v16 offset:48
    dd 0x4A202EFF, 0x00012000   ; v_add_nc_u32_e32 v16, 0x12000, v23
    dd 0x4A222CFF, 0x00012000   ; v_add_nc_u32_e32 v17, 0x12000, v22
    dd 0xD8D84400, 0xAB000011   ; ds_load_b32 v171, v17 offset:17408
    dd 0xDBFC0000, 0x58000010   ; ds_load_b128 v[88:91], v16
    dd 0xDBFC0010, 0x5C000010   ; ds_load_b128 v[92:95], v16 offset:16
    dd 0xDBFC0020, 0x60000010   ; ds_load_b128 v[96:99], v16 offset:32
    dd 0xDBFC0030, 0x64000010   ; ds_load_b128 v[100:103], v16 offset:48
    dd 0x4A202EFF, 0x00018000   ; v_add_nc_u32_e32 v16, 0x18000, v23
    dd 0x4A222CFF, 0x00018000   ; v_add_nc_u32_e32 v17, 0x18000, v22
    dd 0xD8D84400, 0xAC000011   ; ds_load_b32 v172, v17 offset:17408
    dd 0xDBFC0000, 0x68000010   ; ds_load_b128 v[104:107], v16
    dd 0xDBFC0010, 0x6C000010   ; ds_load_b128 v[108:111], v16 offset:16
    dd 0xDBFC0020, 0x70000010   ; ds_load_b128 v[112:115], v16 offset:32
    dd 0xDBFC0030, 0x74000010   ; ds_load_b128 v[116:119], v16 offset:48
    dd 0x4A202EFF, 0x0001E000   ; v_add_nc_u32_e32 v16, 0x1e000, v23
    dd 0x4A222CFF, 0x0001E000   ; v_add_nc_u32_e32 v17, 0x1e000, v22
    dd 0xD8D84400, 0xAD000011   ; ds_load_b32 v173, v17 offset:17408
    dd 0xDBFC0000, 0x78000010   ; ds_load_b128 v[120:123], v16
    dd 0xDBFC0010, 0x7C000010   ; ds_load_b128 v[124:127], v16 offset:16
    dd 0xDBFC0020, 0x80000010   ; ds_load_b128 v[128:131], v16 offset:32
    dd 0xDBFC0030, 0x84000010   ; ds_load_b128 v[132:135], v16 offset:48
    dd 0x4A202EFF, 0x00024000   ; v_add_nc_u32_e32 v16, 0x24000, v23
    dd 0x4A222CFF, 0x00024000   ; v_add_nc_u32_e32 v17, 0x24000, v22
    dd 0xD8D84400, 0xAE000011   ; ds_load_b32 v174, v17 offset:17408
    dd 0xDBFC0000, 0x88000010   ; ds_load_b128 v[136:139], v16
    dd 0xDBFC0010, 0x8C000010   ; ds_load_b128 v[140:143], v16 offset:16
    dd 0xDBFC0020, 0x90000010   ; ds_load_b128 v[144:147], v16 offset:32
    dd 0xDBFC0030, 0x94000010   ; ds_load_b128 v[148:151], v16 offset:48
    dd 0x4A202EFF, 0x0002A000   ; v_add_nc_u32_e32 v16, 0x2a000, v23
    dd 0x4A222CFF, 0x0002A000   ; v_add_nc_u32_e32 v17, 0x2a000, v22
    dd 0xD8D84400, 0xAF000011   ; ds_load_b32 v175, v17 offset:17408
    dd 0xDBFC0000, 0x98000010   ; ds_load_b128 v[152:155], v16
    dd 0xDBFC0010, 0x9C000010   ; ds_load_b128 v[156:159], v16 offset:16
    dd 0xDBFC0020, 0xA0000010   ; ds_load_b128 v[160:163], v16 offset:32
    dd 0xDBFC0030, 0xA4000010   ; ds_load_b128 v[164:167], v16 offset:48
    dd 0xBFC60000   ; s_wait_dscnt 0x0
    dd 0x2C2153A8   ; v_max_num_f32_e32 v16, v168, v169
    dd 0x2C215510   ; v_max_num_f32_e32 v16, v16, v170
    dd 0x2C215710   ; v_max_num_f32_e32 v16, v16, v171
    dd 0x2C215910   ; v_max_num_f32_e32 v16, v16, v172
    dd 0x2C215B10   ; v_max_num_f32_e32 v16, v16, v173
    dd 0x2C215D10   ; v_max_num_f32_e32 v16, v16, v174
    dd 0x2C215F10   ; v_max_num_f32_e32 v16, v16, v175
    dd 0x7C2420FF, 0xFF800000   ; v_cmp_eq_f32_e32 vcc_lo, 0xff800000, v16
    dd 0xD5010010, 0x01A90110   ; v_cndmask_b32_e64 v16, v16, 0, vcc_lo
    dd 0x095021A8   ; v_sub_f32_e32 v168, v168, v16
    dd 0x7F504BA8   ; v_exp_f32_e32 v168, v168
    dd 0x095221A9   ; v_sub_f32_e32 v169, v169, v16
    dd 0x7F524BA9   ; v_exp_f32_e32 v169, v169
    dd 0x095421AA   ; v_sub_f32_e32 v170, v170, v16
    dd 0x7F544BAA   ; v_exp_f32_e32 v170, v170
    dd 0x095621AB   ; v_sub_f32_e32 v171, v171, v16
    dd 0x7F564BAB   ; v_exp_f32_e32 v171, v171
    dd 0x095821AC   ; v_sub_f32_e32 v172, v172, v16
    dd 0x7F584BAC   ; v_exp_f32_e32 v172, v172
    dd 0x095A21AD   ; v_sub_f32_e32 v173, v173, v16
    dd 0x7F5A4BAD   ; v_exp_f32_e32 v173, v173
    dd 0x095C21AE   ; v_sub_f32_e32 v174, v174, v16
    dd 0x7F5C4BAE   ; v_exp_f32_e32 v174, v174
    dd 0x095E21AF   ; v_sub_f32_e32 v175, v175, v16
    dd 0x7F5E4BAF   ; v_exp_f32_e32 v175, v175
    dd 0x7E2203A8   ; v_mov_b32_e32 v17, v168
    dd 0x06235311   ; v_add_f32_e32 v17, v17, v169
    dd 0x06235511   ; v_add_f32_e32 v17, v17, v170
    dd 0x06235711   ; v_add_f32_e32 v17, v17, v171
    dd 0x06235911   ; v_add_f32_e32 v17, v17, v172
    dd 0x06235B11   ; v_add_f32_e32 v17, v17, v173
    dd 0x06235D11   ; v_add_f32_e32 v17, v17, v174
    dd 0x06235F11   ; v_add_f32_e32 v17, v17, v175
    dd 0x11615128   ; v_mul_f32_e32 v176, v40, v168
    dd 0x11635129   ; v_mul_f32_e32 v177, v41, v168
    dd 0x1165512A   ; v_mul_f32_e32 v178, v42, v168
    dd 0x1167512B   ; v_mul_f32_e32 v179, v43, v168
    dd 0x1169512C   ; v_mul_f32_e32 v180, v44, v168
    dd 0x116B512D   ; v_mul_f32_e32 v181, v45, v168
    dd 0x116D512E   ; v_mul_f32_e32 v182, v46, v168
    dd 0x116F512F   ; v_mul_f32_e32 v183, v47, v168
    dd 0x11715130   ; v_mul_f32_e32 v184, v48, v168
    dd 0x11735131   ; v_mul_f32_e32 v185, v49, v168
    dd 0x11755132   ; v_mul_f32_e32 v186, v50, v168
    dd 0x11775133   ; v_mul_f32_e32 v187, v51, v168
    dd 0x11795134   ; v_mul_f32_e32 v188, v52, v168
    dd 0x117B5135   ; v_mul_f32_e32 v189, v53, v168
    dd 0x117D5136   ; v_mul_f32_e32 v190, v54, v168
    dd 0x117F5137   ; v_mul_f32_e32 v191, v55, v168
    dd 0xD61300B0, 0x06C35338   ; v_fma_f32 v176, v56, v169, v176
    dd 0xD61300B1, 0x06C75339   ; v_fma_f32 v177, v57, v169, v177
    dd 0xD61300B2, 0x06CB533A   ; v_fma_f32 v178, v58, v169, v178
    dd 0xD61300B3, 0x06CF533B   ; v_fma_f32 v179, v59, v169, v179
    dd 0xD61300B4, 0x06D3533C   ; v_fma_f32 v180, v60, v169, v180
    dd 0xD61300B5, 0x06D7533D   ; v_fma_f32 v181, v61, v169, v181
    dd 0xD61300B6, 0x06DB533E   ; v_fma_f32 v182, v62, v169, v182
    dd 0xD61300B7, 0x06DF533F   ; v_fma_f32 v183, v63, v169, v183
    dd 0xD61300B8, 0x06E35340   ; v_fma_f32 v184, v64, v169, v184
    dd 0xD61300B9, 0x06E75341   ; v_fma_f32 v185, v65, v169, v185
    dd 0xD61300BA, 0x06EB5342   ; v_fma_f32 v186, v66, v169, v186
    dd 0xD61300BB, 0x06EF5343   ; v_fma_f32 v187, v67, v169, v187
    dd 0xD61300BC, 0x06F35344   ; v_fma_f32 v188, v68, v169, v188
    dd 0xD61300BD, 0x06F75345   ; v_fma_f32 v189, v69, v169, v189
    dd 0xD61300BE, 0x06FB5346   ; v_fma_f32 v190, v70, v169, v190
    dd 0xD61300BF, 0x06FF5347   ; v_fma_f32 v191, v71, v169, v191
    dd 0xD61300B0, 0x06C35548   ; v_fma_f32 v176, v72, v170, v176
    dd 0xD61300B1, 0x06C75549   ; v_fma_f32 v177, v73, v170, v177
    dd 0xD61300B2, 0x06CB554A   ; v_fma_f32 v178, v74, v170, v178
    dd 0xD61300B3, 0x06CF554B   ; v_fma_f32 v179, v75, v170, v179
    dd 0xD61300B4, 0x06D3554C   ; v_fma_f32 v180, v76, v170, v180
    dd 0xD61300B5, 0x06D7554D   ; v_fma_f32 v181, v77, v170, v181
    dd 0xD61300B6, 0x06DB554E   ; v_fma_f32 v182, v78, v170, v182
    dd 0xD61300B7, 0x06DF554F   ; v_fma_f32 v183, v79, v170, v183
    dd 0xD61300B8, 0x06E35550   ; v_fma_f32 v184, v80, v170, v184
    dd 0xD61300B9, 0x06E75551   ; v_fma_f32 v185, v81, v170, v185
    dd 0xD61300BA, 0x06EB5552   ; v_fma_f32 v186, v82, v170, v186
    dd 0xD61300BB, 0x06EF5553   ; v_fma_f32 v187, v83, v170, v187
    dd 0xD61300BC, 0x06F35554   ; v_fma_f32 v188, v84, v170, v188
    dd 0xD61300BD, 0x06F75555   ; v_fma_f32 v189, v85, v170, v189
    dd 0xD61300BE, 0x06FB5556   ; v_fma_f32 v190, v86, v170, v190
    dd 0xD61300BF, 0x06FF5557   ; v_fma_f32 v191, v87, v170, v191
    dd 0xD61300B0, 0x06C35758   ; v_fma_f32 v176, v88, v171, v176
    dd 0xD61300B1, 0x06C75759   ; v_fma_f32 v177, v89, v171, v177
    dd 0xD61300B2, 0x06CB575A   ; v_fma_f32 v178, v90, v171, v178
    dd 0xD61300B3, 0x06CF575B   ; v_fma_f32 v179, v91, v171, v179
    dd 0xD61300B4, 0x06D3575C   ; v_fma_f32 v180, v92, v171, v180
    dd 0xD61300B5, 0x06D7575D   ; v_fma_f32 v181, v93, v171, v181
    dd 0xD61300B6, 0x06DB575E   ; v_fma_f32 v182, v94, v171, v182
    dd 0xD61300B7, 0x06DF575F   ; v_fma_f32 v183, v95, v171, v183
    dd 0xD61300B8, 0x06E35760   ; v_fma_f32 v184, v96, v171, v184
    dd 0xD61300B9, 0x06E75761   ; v_fma_f32 v185, v97, v171, v185
    dd 0xD61300BA, 0x06EB5762   ; v_fma_f32 v186, v98, v171, v186
    dd 0xD61300BB, 0x06EF5763   ; v_fma_f32 v187, v99, v171, v187
    dd 0xD61300BC, 0x06F35764   ; v_fma_f32 v188, v100, v171, v188
    dd 0xD61300BD, 0x06F75765   ; v_fma_f32 v189, v101, v171, v189
    dd 0xD61300BE, 0x06FB5766   ; v_fma_f32 v190, v102, v171, v190
    dd 0xD61300BF, 0x06FF5767   ; v_fma_f32 v191, v103, v171, v191
    dd 0xD61300B0, 0x06C35968   ; v_fma_f32 v176, v104, v172, v176
    dd 0xD61300B1, 0x06C75969   ; v_fma_f32 v177, v105, v172, v177
    dd 0xD61300B2, 0x06CB596A   ; v_fma_f32 v178, v106, v172, v178
    dd 0xD61300B3, 0x06CF596B   ; v_fma_f32 v179, v107, v172, v179
    dd 0xD61300B4, 0x06D3596C   ; v_fma_f32 v180, v108, v172, v180
    dd 0xD61300B5, 0x06D7596D   ; v_fma_f32 v181, v109, v172, v181
    dd 0xD61300B6, 0x06DB596E   ; v_fma_f32 v182, v110, v172, v182
    dd 0xD61300B7, 0x06DF596F   ; v_fma_f32 v183, v111, v172, v183
    dd 0xD61300B8, 0x06E35970   ; v_fma_f32 v184, v112, v172, v184
    dd 0xD61300B9, 0x06E75971   ; v_fma_f32 v185, v113, v172, v185
    dd 0xD61300BA, 0x06EB5972   ; v_fma_f32 v186, v114, v172, v186
    dd 0xD61300BB, 0x06EF5973   ; v_fma_f32 v187, v115, v172, v187
    dd 0xD61300BC, 0x06F35974   ; v_fma_f32 v188, v116, v172, v188
    dd 0xD61300BD, 0x06F75975   ; v_fma_f32 v189, v117, v172, v189
    dd 0xD61300BE, 0x06FB5976   ; v_fma_f32 v190, v118, v172, v190
    dd 0xD61300BF, 0x06FF5977   ; v_fma_f32 v191, v119, v172, v191
    dd 0xD61300B0, 0x06C35B78   ; v_fma_f32 v176, v120, v173, v176
    dd 0xD61300B1, 0x06C75B79   ; v_fma_f32 v177, v121, v173, v177
    dd 0xD61300B2, 0x06CB5B7A   ; v_fma_f32 v178, v122, v173, v178
    dd 0xD61300B3, 0x06CF5B7B   ; v_fma_f32 v179, v123, v173, v179
    dd 0xD61300B4, 0x06D35B7C   ; v_fma_f32 v180, v124, v173, v180
    dd 0xD61300B5, 0x06D75B7D   ; v_fma_f32 v181, v125, v173, v181
    dd 0xD61300B6, 0x06DB5B7E   ; v_fma_f32 v182, v126, v173, v182
    dd 0xD61300B7, 0x06DF5B7F   ; v_fma_f32 v183, v127, v173, v183
    dd 0xD61300B8, 0x06E35B80   ; v_fma_f32 v184, v128, v173, v184
    dd 0xD61300B9, 0x06E75B81   ; v_fma_f32 v185, v129, v173, v185
    dd 0xD61300BA, 0x06EB5B82   ; v_fma_f32 v186, v130, v173, v186
    dd 0xD61300BB, 0x06EF5B83   ; v_fma_f32 v187, v131, v173, v187
    dd 0xD61300BC, 0x06F35B84   ; v_fma_f32 v188, v132, v173, v188
    dd 0xD61300BD, 0x06F75B85   ; v_fma_f32 v189, v133, v173, v189
    dd 0xD61300BE, 0x06FB5B86   ; v_fma_f32 v190, v134, v173, v190
    dd 0xD61300BF, 0x06FF5B87   ; v_fma_f32 v191, v135, v173, v191
    dd 0xD61300B0, 0x06C35D88   ; v_fma_f32 v176, v136, v174, v176
    dd 0xD61300B1, 0x06C75D89   ; v_fma_f32 v177, v137, v174, v177
    dd 0xD61300B2, 0x06CB5D8A   ; v_fma_f32 v178, v138, v174, v178
    dd 0xD61300B3, 0x06CF5D8B   ; v_fma_f32 v179, v139, v174, v179
    dd 0xD61300B4, 0x06D35D8C   ; v_fma_f32 v180, v140, v174, v180
    dd 0xD61300B5, 0x06D75D8D   ; v_fma_f32 v181, v141, v174, v181
    dd 0xD61300B6, 0x06DB5D8E   ; v_fma_f32 v182, v142, v174, v182
    dd 0xD61300B7, 0x06DF5D8F   ; v_fma_f32 v183, v143, v174, v183
    dd 0xD61300B8, 0x06E35D90   ; v_fma_f32 v184, v144, v174, v184
    dd 0xD61300B9, 0x06E75D91   ; v_fma_f32 v185, v145, v174, v185
    dd 0xD61300BA, 0x06EB5D92   ; v_fma_f32 v186, v146, v174, v186
    dd 0xD61300BB, 0x06EF5D93   ; v_fma_f32 v187, v147, v174, v187
    dd 0xD61300BC, 0x06F35D94   ; v_fma_f32 v188, v148, v174, v188
    dd 0xD61300BD, 0x06F75D95   ; v_fma_f32 v189, v149, v174, v189
    dd 0xD61300BE, 0x06FB5D96   ; v_fma_f32 v190, v150, v174, v190
    dd 0xD61300BF, 0x06FF5D97   ; v_fma_f32 v191, v151, v174, v191
    dd 0xD61300B0, 0x06C35F98   ; v_fma_f32 v176, v152, v175, v176
    dd 0xD61300B1, 0x06C75F99   ; v_fma_f32 v177, v153, v175, v177
    dd 0xD61300B2, 0x06CB5F9A   ; v_fma_f32 v178, v154, v175, v178
    dd 0xD61300B3, 0x06CF5F9B   ; v_fma_f32 v179, v155, v175, v179
    dd 0xD61300B4, 0x06D35F9C   ; v_fma_f32 v180, v156, v175, v180
    dd 0xD61300B5, 0x06D75F9D   ; v_fma_f32 v181, v157, v175, v181
    dd 0xD61300B6, 0x06DB5F9E   ; v_fma_f32 v182, v158, v175, v182
    dd 0xD61300B7, 0x06DF5F9F   ; v_fma_f32 v183, v159, v175, v183
    dd 0xD61300B8, 0x06E35FA0   ; v_fma_f32 v184, v160, v175, v184
    dd 0xD61300B9, 0x06E75FA1   ; v_fma_f32 v185, v161, v175, v185
    dd 0xD61300BA, 0x06EB5FA2   ; v_fma_f32 v186, v162, v175, v186
    dd 0xD61300BB, 0x06EF5FA3   ; v_fma_f32 v187, v163, v175, v187
    dd 0xD61300BC, 0x06F35FA4   ; v_fma_f32 v188, v164, v175, v188
    dd 0xD61300BD, 0x06F75FA5   ; v_fma_f32 v189, v165, v175, v189
    dd 0xD61300BE, 0x06FB5FA6   ; v_fma_f32 v190, v166, v175, v190
    dd 0xD61300BF, 0x06FF5FA7   ; v_fma_f32 v191, v167, v175, v191
    dd 0xD414006A, 0x00010111   ; v_cmp_gt_f32_e64 vcc_lo, v17, 0
    dd 0x022222F2   ; v_cndmask_b32_e32 v17, 1.0, v17, vcc_lo
    dd 0x7E225511   ; v_rcp_f32_e32 v17, v17
    dd 0x116023B0   ; v_mul_f32_e32 v176, v176, v17
    dd 0x116223B1   ; v_mul_f32_e32 v177, v177, v17
    dd 0x116423B2   ; v_mul_f32_e32 v178, v178, v17
    dd 0x116623B3   ; v_mul_f32_e32 v179, v179, v17
    dd 0x116823B4   ; v_mul_f32_e32 v180, v180, v17
    dd 0x116A23B5   ; v_mul_f32_e32 v181, v181, v17
    dd 0x116C23B6   ; v_mul_f32_e32 v182, v182, v17
    dd 0x116E23B7   ; v_mul_f32_e32 v183, v183, v17
    dd 0x117023B8   ; v_mul_f32_e32 v184, v184, v17
    dd 0x117223B9   ; v_mul_f32_e32 v185, v185, v17
    dd 0x117423BA   ; v_mul_f32_e32 v186, v186, v17
    dd 0x117623BB   ; v_mul_f32_e32 v187, v187, v17
    dd 0x117823BC   ; v_mul_f32_e32 v188, v188, v17
    dd 0x117A23BD   ; v_mul_f32_e32 v189, v189, v17
    dd 0x117C23BE   ; v_mul_f32_e32 v190, v190, v17
    dd 0x117E23BF   ; v_mul_f32_e32 v191, v191, v17
    dd 0xBF108054   ; s_cmp_eq_u64 s[84:85], 0
    dd 0xBFA20000 | ((((L_87ac - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc1 L_87ac
    dd 0xBFC00000   ; s_wait_loadcnt 0x0
    dd 0xCC3D40D0, 0x2A01FFC8, 0x3FB8AA3B   ; v_fma_mix_f32_bf16 v208, -v200, 0x3fb8aa3b, 0 op_sel_hi:[1,0,1]
    dd 0xCC3D48D1, 0x2A01FFC8, 0x3FB8AA3B   ; v_fma_mix_f32_bf16 v209, -v200, 0x3fb8aa3b, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    dd 0xCC3D40D2, 0x2A01FFC9, 0x3FB8AA3B   ; v_fma_mix_f32_bf16 v210, -v201, 0x3fb8aa3b, 0 op_sel_hi:[1,0,1]
    dd 0xCC3D48D3, 0x2A01FFC9, 0x3FB8AA3B   ; v_fma_mix_f32_bf16 v211, -v201, 0x3fb8aa3b, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    dd 0xCC3D40D4, 0x2A01FFCA, 0x3FB8AA3B   ; v_fma_mix_f32_bf16 v212, -v202, 0x3fb8aa3b, 0 op_sel_hi:[1,0,1]
    dd 0xCC3D48D5, 0x2A01FFCA, 0x3FB8AA3B   ; v_fma_mix_f32_bf16 v213, -v202, 0x3fb8aa3b, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    dd 0xCC3D40D6, 0x2A01FFCB, 0x3FB8AA3B   ; v_fma_mix_f32_bf16 v214, -v203, 0x3fb8aa3b, 0 op_sel_hi:[1,0,1]
    dd 0xCC3D48D7, 0x2A01FFCB, 0x3FB8AA3B   ; v_fma_mix_f32_bf16 v215, -v203, 0x3fb8aa3b, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    dd 0xCC3D40D8, 0x2A01FFCC, 0x3FB8AA3B   ; v_fma_mix_f32_bf16 v216, -v204, 0x3fb8aa3b, 0 op_sel_hi:[1,0,1]
    dd 0xCC3D48D9, 0x2A01FFCC, 0x3FB8AA3B   ; v_fma_mix_f32_bf16 v217, -v204, 0x3fb8aa3b, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    dd 0xCC3D40DA, 0x2A01FFCD, 0x3FB8AA3B   ; v_fma_mix_f32_bf16 v218, -v205, 0x3fb8aa3b, 0 op_sel_hi:[1,0,1]
    dd 0xCC3D48DB, 0x2A01FFCD, 0x3FB8AA3B   ; v_fma_mix_f32_bf16 v219, -v205, 0x3fb8aa3b, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    dd 0xCC3D40DC, 0x2A01FFCE, 0x3FB8AA3B   ; v_fma_mix_f32_bf16 v220, -v206, 0x3fb8aa3b, 0 op_sel_hi:[1,0,1]
    dd 0xCC3D48DD, 0x2A01FFCE, 0x3FB8AA3B   ; v_fma_mix_f32_bf16 v221, -v206, 0x3fb8aa3b, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    dd 0xCC3D40DE, 0x2A01FFCF, 0x3FB8AA3B   ; v_fma_mix_f32_bf16 v222, -v207, 0x3fb8aa3b, 0 op_sel_hi:[1,0,1]
    dd 0xCC3D48DF, 0x2A01FFCF, 0x3FB8AA3B   ; v_fma_mix_f32_bf16 v223, -v207, 0x3fb8aa3b, 0 op_sel:[1,0,0] op_sel_hi:[1,0,1]
    dd 0x7FA04BD0   ; v_exp_f32_e32 v208, v208
    dd 0x7FA24BD1   ; v_exp_f32_e32 v209, v209
    dd 0x7FA44BD2   ; v_exp_f32_e32 v210, v210
    dd 0x7FA64BD3   ; v_exp_f32_e32 v211, v211
    dd 0x7FA84BD4   ; v_exp_f32_e32 v212, v212
    dd 0x7FAA4BD5   ; v_exp_f32_e32 v213, v213
    dd 0x7FAC4BD6   ; v_exp_f32_e32 v214, v214
    dd 0x7FAE4BD7   ; v_exp_f32_e32 v215, v215
    dd 0x7FB04BD8   ; v_exp_f32_e32 v216, v216
    dd 0x7FB24BD9   ; v_exp_f32_e32 v217, v217
    dd 0x7FB44BDA   ; v_exp_f32_e32 v218, v218
    dd 0x7FB64BDB   ; v_exp_f32_e32 v219, v219
    dd 0x7FB84BDC   ; v_exp_f32_e32 v220, v220
    dd 0x7FBA4BDD   ; v_exp_f32_e32 v221, v221
    dd 0x7FBC4BDE   ; v_exp_f32_e32 v222, v222
    dd 0x7FBE4BDF   ; v_exp_f32_e32 v223, v223
    dd 0x07A1A0F2   ; v_add_f32_e32 v208, 1.0, v208
    dd 0x07A3A2F2   ; v_add_f32_e32 v209, 1.0, v209
    dd 0x07A5A4F2   ; v_add_f32_e32 v210, 1.0, v210
    dd 0x07A7A6F2   ; v_add_f32_e32 v211, 1.0, v211
    dd 0x07A9A8F2   ; v_add_f32_e32 v212, 1.0, v212
    dd 0x07ABAAF2   ; v_add_f32_e32 v213, 1.0, v213
    dd 0x07ADACF2   ; v_add_f32_e32 v214, 1.0, v214
    dd 0x07AFAEF2   ; v_add_f32_e32 v215, 1.0, v215
    dd 0x07B1B0F2   ; v_add_f32_e32 v216, 1.0, v216
    dd 0x07B3B2F2   ; v_add_f32_e32 v217, 1.0, v217
    dd 0x07B5B4F2   ; v_add_f32_e32 v218, 1.0, v218
    dd 0x07B7B6F2   ; v_add_f32_e32 v219, 1.0, v219
    dd 0x07B9B8F2   ; v_add_f32_e32 v220, 1.0, v220
    dd 0x07BBBAF2   ; v_add_f32_e32 v221, 1.0, v221
    dd 0x07BDBCF2   ; v_add_f32_e32 v222, 1.0, v222
    dd 0x07BFBEF2   ; v_add_f32_e32 v223, 1.0, v223
    dd 0x7FA055D0   ; v_rcp_f32_e32 v208, v208
    dd 0x7FA255D1   ; v_rcp_f32_e32 v209, v209
    dd 0x7FA455D2   ; v_rcp_f32_e32 v210, v210
    dd 0x7FA655D3   ; v_rcp_f32_e32 v211, v211
    dd 0x7FA855D4   ; v_rcp_f32_e32 v212, v212
    dd 0x7FAA55D5   ; v_rcp_f32_e32 v213, v213
    dd 0x7FAC55D6   ; v_rcp_f32_e32 v214, v214
    dd 0x7FAE55D7   ; v_rcp_f32_e32 v215, v215
    dd 0x7FB055D8   ; v_rcp_f32_e32 v216, v216
    dd 0x7FB255D9   ; v_rcp_f32_e32 v217, v217
    dd 0x7FB455DA   ; v_rcp_f32_e32 v218, v218
    dd 0x7FB655DB   ; v_rcp_f32_e32 v219, v219
    dd 0x7FB855DC   ; v_rcp_f32_e32 v220, v220
    dd 0x7FBA55DD   ; v_rcp_f32_e32 v221, v221
    dd 0x7FBC55DE   ; v_rcp_f32_e32 v222, v222
    dd 0x7FBE55DF   ; v_rcp_f32_e32 v223, v223
    dd 0xD76D00C0, 0x000363B0   ; v_cvt_pk_bf16_f32 v192, v176, v177
    dd 0xD76D00C1, 0x000367B2   ; v_cvt_pk_bf16_f32 v193, v178, v179
    dd 0xD76D00C2, 0x00036BB4   ; v_cvt_pk_bf16_f32 v194, v180, v181
    dd 0xD76D00C3, 0x00036FB6   ; v_cvt_pk_bf16_f32 v195, v182, v183
    dd 0xD76D00C4, 0x000373B8   ; v_cvt_pk_bf16_f32 v196, v184, v185
    dd 0xD76D00C5, 0x000377BA   ; v_cvt_pk_bf16_f32 v197, v186, v187
    dd 0xD76D00C6, 0x00037BBC   ; v_cvt_pk_bf16_f32 v198, v188, v189
    dd 0xD76D00C7, 0x00037FBE   ; v_cvt_pk_bf16_f32 v199, v190, v191
    dd 0xCC3D40E0, 0x1A0381C0   ; v_fma_mix_f32_bf16 v224, v192, v192, 0 op_sel_hi:[1,1,1]
    dd 0xCC3D18E0, 0x1F8381C0   ; v_fma_mix_f32_bf16 v224, v192, v192, v224 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    dd 0xCC3D40E1, 0x1A0383C1   ; v_fma_mix_f32_bf16 v225, v193, v193, 0 op_sel_hi:[1,1,1]
    dd 0xCC3D18E1, 0x1F8783C1   ; v_fma_mix_f32_bf16 v225, v193, v193, v225 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    dd 0xCC3D00E0, 0x1F8385C2   ; v_fma_mix_f32_bf16 v224, v194, v194, v224 op_sel_hi:[1,1,0]
    dd 0xCC3D18E0, 0x1F8385C2   ; v_fma_mix_f32_bf16 v224, v194, v194, v224 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    dd 0xCC3D00E1, 0x1F8787C3   ; v_fma_mix_f32_bf16 v225, v195, v195, v225 op_sel_hi:[1,1,0]
    dd 0xCC3D18E1, 0x1F8787C3   ; v_fma_mix_f32_bf16 v225, v195, v195, v225 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    dd 0xCC3D00E0, 0x1F8389C4   ; v_fma_mix_f32_bf16 v224, v196, v196, v224 op_sel_hi:[1,1,0]
    dd 0xCC3D18E0, 0x1F8389C4   ; v_fma_mix_f32_bf16 v224, v196, v196, v224 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    dd 0xCC3D00E1, 0x1F878BC5   ; v_fma_mix_f32_bf16 v225, v197, v197, v225 op_sel_hi:[1,1,0]
    dd 0xCC3D18E1, 0x1F878BC5   ; v_fma_mix_f32_bf16 v225, v197, v197, v225 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    dd 0xCC3D00E0, 0x1F838DC6   ; v_fma_mix_f32_bf16 v224, v198, v198, v224 op_sel_hi:[1,1,0]
    dd 0xCC3D18E0, 0x1F838DC6   ; v_fma_mix_f32_bf16 v224, v198, v198, v224 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    dd 0xCC3D00E1, 0x1F878FC7   ; v_fma_mix_f32_bf16 v225, v199, v199, v225 op_sel_hi:[1,1,0]
    dd 0xCC3D18E1, 0x1F878FC7   ; v_fma_mix_f32_bf16 v225, v199, v199, v225 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    dd 0x07C1C3E0   ; v_add_f32_e32 v224, v224, v225
    dd 0xBF800001   ; s_nop 1
    dd 0x07C1C0FA, 0xFF0161E0   ; v_add_f32_dpp v224, v224, v224 row_xmask:1 row_mask:0xf bank_mask:0xf
    dd 0xBF800001   ; s_nop 1
    dd 0x07C1C0FA, 0xFF0162E0   ; v_add_f32_dpp v224, v224, v224 row_xmask:2 row_mask:0xf bank_mask:0xf
    dd 0xD61300E0, 0x018DFFE0, 0x3C800000   ; v_fma_f32 v224, v224, 0x3c800000, s99
    dd 0x7FC05DE0   ; v_rsq_f32_e32 v224, v224
    dd 0xCC3D00B0, 0x0BFFC1C0, 0x80000000   ; v_fma_mix_f32_bf16 v176, v192, v224, lit(0x80000000) op_sel_hi:[1,0,0]
    dd 0xCC3D08B1, 0x0BFFC1C0, 0x80000000   ; v_fma_mix_f32_bf16 v177, v192, v224, lit(0x80000000) op_sel:[1,0,0] op_sel_hi:[1,0,0]
    dd 0xCC3D00B2, 0x0BFFC1C1, 0x80000000   ; v_fma_mix_f32_bf16 v178, v193, v224, lit(0x80000000) op_sel_hi:[1,0,0]
    dd 0xCC3D08B3, 0x0BFFC1C1, 0x80000000   ; v_fma_mix_f32_bf16 v179, v193, v224, lit(0x80000000) op_sel:[1,0,0] op_sel_hi:[1,0,0]
    dd 0xCC3D00B4, 0x0BFFC1C2, 0x80000000   ; v_fma_mix_f32_bf16 v180, v194, v224, lit(0x80000000) op_sel_hi:[1,0,0]
    dd 0xCC3D08B5, 0x0BFFC1C2, 0x80000000   ; v_fma_mix_f32_bf16 v181, v194, v224, lit(0x80000000) op_sel:[1,0,0] op_sel_hi:[1,0,0]
    dd 0xCC3D00B6, 0x0BFFC1C3, 0x80000000   ; v_fma_mix_f32_bf16 v182, v195, v224, lit(0x80000000) op_sel_hi:[1,0,0]
    dd 0xCC3D08B7, 0x0BFFC1C3, 0x80000000   ; v_fma_mix_f32_bf16 v183, v195, v224, lit(0x80000000) op_sel:[1,0,0] op_sel_hi:[1,0,0]
    dd 0xCC3D00B8, 0x0BFFC1C4, 0x80000000   ; v_fma_mix_f32_bf16 v184, v196, v224, lit(0x80000000) op_sel_hi:[1,0,0]
    dd 0xCC3D08B9, 0x0BFFC1C4, 0x80000000   ; v_fma_mix_f32_bf16 v185, v196, v224, lit(0x80000000) op_sel:[1,0,0] op_sel_hi:[1,0,0]
    dd 0xCC3D00BA, 0x0BFFC1C5, 0x80000000   ; v_fma_mix_f32_bf16 v186, v197, v224, lit(0x80000000) op_sel_hi:[1,0,0]
    dd 0xCC3D08BB, 0x0BFFC1C5, 0x80000000   ; v_fma_mix_f32_bf16 v187, v197, v224, lit(0x80000000) op_sel:[1,0,0] op_sel_hi:[1,0,0]
    dd 0xCC3D00BC, 0x0BFFC1C6, 0x80000000   ; v_fma_mix_f32_bf16 v188, v198, v224, lit(0x80000000) op_sel_hi:[1,0,0]
    dd 0xCC3D08BD, 0x0BFFC1C6, 0x80000000   ; v_fma_mix_f32_bf16 v189, v198, v224, lit(0x80000000) op_sel:[1,0,0] op_sel_hi:[1,0,0]
    dd 0xCC3D00BE, 0x0BFFC1C7, 0x80000000   ; v_fma_mix_f32_bf16 v190, v199, v224, lit(0x80000000) op_sel_hi:[1,0,0]
    dd 0xCC3D08BF, 0x0BFFC1C7, 0x80000000   ; v_fma_mix_f32_bf16 v191, v199, v224, lit(0x80000000) op_sel:[1,0,0] op_sel_hi:[1,0,0]
    dd 0x1161A1B0   ; v_mul_f32_e32 v176, v176, v208
    dd 0x1163A3B1   ; v_mul_f32_e32 v177, v177, v209
    dd 0x1165A5B2   ; v_mul_f32_e32 v178, v178, v210
    dd 0x1167A7B3   ; v_mul_f32_e32 v179, v179, v211
    dd 0x1169A9B4   ; v_mul_f32_e32 v180, v180, v212
    dd 0x116BABB5   ; v_mul_f32_e32 v181, v181, v213
    dd 0x116DADB6   ; v_mul_f32_e32 v182, v182, v214
    dd 0x116FAFB7   ; v_mul_f32_e32 v183, v183, v215
    dd 0x1171B1B8   ; v_mul_f32_e32 v184, v184, v216
    dd 0x1173B3B9   ; v_mul_f32_e32 v185, v185, v217
    dd 0x1175B5BA   ; v_mul_f32_e32 v186, v186, v218
    dd 0x1177B7BB   ; v_mul_f32_e32 v187, v187, v219
    dd 0x1179B9BC   ; v_mul_f32_e32 v188, v188, v220
    dd 0x117BBBBD   ; v_mul_f32_e32 v189, v189, v221
    dd 0x117DBDBE   ; v_mul_f32_e32 v190, v190, v222
    dd 0x117FBFBF   ; v_mul_f32_e32 v191, v191, v223
    dd 0xD76D00C0, 0x000363B0   ; v_cvt_pk_bf16_f32 v192, v176, v177
    dd 0xD76D00C1, 0x000367B2   ; v_cvt_pk_bf16_f32 v193, v178, v179
    dd 0xD76D00C2, 0x00036BB4   ; v_cvt_pk_bf16_f32 v194, v180, v181
    dd 0xD76D00C3, 0x00036FB6   ; v_cvt_pk_bf16_f32 v195, v182, v183
    dd 0xD76D00C4, 0x000373B8   ; v_cvt_pk_bf16_f32 v196, v184, v185
    dd 0xD76D00C5, 0x000377BA   ; v_cvt_pk_bf16_f32 v197, v186, v187
    dd 0xD76D00C6, 0x00037BBC   ; v_cvt_pk_bf16_f32 v198, v188, v189
    dd 0xD76D00C7, 0x00037FBE   ; v_cvt_pk_bf16_f32 v199, v190, v191
    dd 0xBFA00000 | ((((L_87ec - $) - 4) >> 2) & 0xFFFF)   ; s_branch L_87ec
L_87ac:
    dd 0xD76D00C0, 0x000363B0   ; v_cvt_pk_bf16_f32 v192, v176, v177
    dd 0xD76D00C1, 0x000367B2   ; v_cvt_pk_bf16_f32 v193, v178, v179
    dd 0xD76D00C2, 0x00036BB4   ; v_cvt_pk_bf16_f32 v194, v180, v181
    dd 0xD76D00C3, 0x00036FB6   ; v_cvt_pk_bf16_f32 v195, v182, v183
    dd 0xD76D00C4, 0x000373B8   ; v_cvt_pk_bf16_f32 v196, v184, v185
    dd 0xD76D00C5, 0x000377BA   ; v_cvt_pk_bf16_f32 v197, v186, v187
    dd 0xD76D00C6, 0x00037BBC   ; v_cvt_pk_bf16_f32 v198, v188, v189
    dd 0xD76D00C7, 0x00037FBE   ; v_cvt_pk_bf16_f32 v199, v190, v191
L_87ec:
    dd 0x84478368   ; s_lshl_b32 s71, s104, 3
    dd 0x4A242847   ; v_add_nc_u32_e32 v18, s71, v20
    dd 0x30242487   ; v_lshlrev_b32_e32 v18, 7, v18
    dd 0xD6460012, 0x04490B15   ; v_lshl_add_u32 v18, v21, 5, v18
    dd 0x96473869   ; s_mul_i32 s71, s105, s56
    dd 0x4A242447   ; v_add_nc_u32_e32 v18, s71, v18
    dd 0xEE074058, 0x60000000, 0x00000012   ; global_store_b128 v18, v[192:195], s[88:89]
    dd 0xEE074058, 0x62000000, 0x00001012   ; global_store_b128 v18, v[196:199], s[88:89] offset:16
    dd 0x80698869   ; s_add_co_u32 s105, s105, 8
    dd 0xBF0A8869   ; s_cmp_lt_u32 s105, 8
    dd 0xBFA20000 | ((((L_7d7c - $) - 4) >> 2) & 0xFFFF)   ; s_cbranch_scc1 L_7d7c
    dd 0xBFB00000   ; s_endpgm
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
    dd 0xBF9F0000   ; s_code_end
text_end:
%if (text_end - text_start) != 0x7400
  %error .text size changed: update the ELF section/segment sizes and the KD before shipping an edit
%endif
; ---- tail: .dynamic, .sp3.notes, debug, .comment, symtab, strtab, section headers: file 0x7a00..0x7fc8 (1480 bytes)
    db 0x06,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x28,0x04,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x0b,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x18,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x05,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0xb4,0x04,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x0a,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x8e,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0xf5,0xfe,0xff,0x6f,0x00,0x00,0x00,0x00,0x70,0x04,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x04,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x94,0x04,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x4c,0x69,0x6e,0x6b,0x65,0x72,0x3a,0x20,0x41,0x4d,0x44,0x20,0x4c,0x4c,0x44,0x20
    db 0x32,0x33,0x2e,0x30,0x2e,0x30,0x20,0x28,0x68,0x74,0x74,0x70,0x73,0x3a,0x2f,0x2f
    db 0x67,0x69,0x74,0x68,0x75,0x62,0x2e,0x63,0x6f,0x6d,0x2f,0x52,0x4f,0x43,0x6d,0x2f
    db 0x6c,0x6c,0x76,0x6d,0x2d,0x70,0x72,0x6f,0x6a,0x65,0x63,0x74,0x2e,0x67,0x69,0x74
    db 0x20,0x64,0x31,0x37,0x37,0x39,0x33,0x31,0x65,0x36,0x35,0x65,0x36,0x30,0x35,0x37
    db 0x64,0x63,0x61,0x35,0x39,0x66,0x31,0x63,0x35,0x62,0x39,0x35,0x65,0x36,0x34,0x33
    db 0x64,0x32,0x39,0x38,0x37,0x36,0x64,0x62,0x33,0x29,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x8e,0x00,0x00,0x00,0x00,0x02,0x08,0x00
    db 0x00,0x9a,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x01,0x00,0x00,0x00,0x12,0x03,0x07,0x00,0x00,0x16,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x46,0x00,0x00,0x00,0x11,0x00,0x06,0x00
    db 0x80,0x05,0x00,0x00,0x00,0x00,0x00,0x00,0x40,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x2e,0x6e,0x6f,0x74,0x65,0x00,0x2e,0x64,0x79,0x6e,0x73,0x79,0x6d,0x00,0x2e
    db 0x67,0x6e,0x75,0x2e,0x68,0x61,0x73,0x68,0x00,0x2e,0x68,0x61,0x73,0x68,0x00,0x2e
    db 0x64,0x79,0x6e,0x73,0x74,0x72,0x00,0x2e,0x72,0x6f,0x64,0x61,0x74,0x61,0x00,0x2e
    db 0x74,0x65,0x78,0x74,0x00,0x2e,0x64,0x79,0x6e,0x61,0x6d,0x69,0x63,0x00,0x2e,0x72
    db 0x65,0x6c,0x72,0x6f,0x5f,0x70,0x61,0x64,0x64,0x69,0x6e,0x67,0x00,0x2e,0x63,0x6f
    db 0x6d,0x6d,0x65,0x6e,0x74,0x00,0x2e,0x73,0x79,0x6d,0x74,0x61,0x62,0x00,0x2e,0x73
    db 0x68,0x73,0x74,0x72,0x74,0x61,0x62,0x00,0x2e,0x73,0x74,0x72,0x74,0x61,0x62,0x00
    db 0x00,0x5f,0x5a,0x4e,0x35,0x61,0x69,0x74,0x65,0x72,0x35,0x36,0x70,0x61,0x5f,0x66
    db 0x70,0x38,0x5f,0x70,0x65,0x72,0x74,0x65,0x6e,0x73,0x6f,0x72,0x46,0x70,0x38,0x5f
    db 0x67,0x71,0x61,0x38,0x5f,0x62,0x6c,0x6b,0x32,0x35,0x36,0x5f,0x68,0x6d,0x5f,0x31
    db 0x74,0x67,0x5f,0x38,0x77,0x5f,0x71,0x6c,0x65,0x6e,0x38,0x5f,0x6d,0x73,0x6b,0x31
    db 0x5f,0x73,0x77,0x61,0x45,0x00,0x5f,0x5a,0x4e,0x35,0x61,0x69,0x74,0x65,0x72,0x35
    db 0x36,0x70,0x61,0x5f,0x66,0x70,0x38,0x5f,0x70,0x65,0x72,0x74,0x65,0x6e,0x73,0x6f
    db 0x72,0x46,0x70,0x38,0x5f,0x67,0x71,0x61,0x38,0x5f,0x62,0x6c,0x6b,0x32,0x35,0x36
    db 0x5f,0x68,0x6d,0x5f,0x31,0x74,0x67,0x5f,0x38,0x77,0x5f,0x71,0x6c,0x65,0x6e,0x38
    db 0x5f,0x6d,0x73,0x6b,0x31,0x5f,0x73,0x77,0x61,0x45,0x2e,0x6b,0x64,0x00,0x5f,0x44
    db 0x59,0x4e,0x41,0x4d,0x49,0x43,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x07,0x00,0x00,0x00
    db 0x02,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x02,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x02,0x00,0x00,0x00,0x00,0x00,0x00,0x28,0x02,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x04,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x07,0x00,0x00,0x00,0x0b,0x00,0x00,0x00
    db 0x02,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x28,0x04,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x28,0x04,0x00,0x00,0x00,0x00,0x00,0x00,0x48,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x05,0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x08,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x18,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x0f,0x00,0x00,0x00,0xf6,0xff,0xff,0x6f
    db 0x02,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x70,0x04,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x70,0x04,0x00,0x00,0x00,0x00,0x00,0x00,0x24,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x02,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x08,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x19,0x00,0x00,0x00,0x05,0x00,0x00,0x00
    db 0x02,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x94,0x04,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x94,0x04,0x00,0x00,0x00,0x00,0x00,0x00,0x20,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x02,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x04,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x04,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x1f,0x00,0x00,0x00,0x03,0x00,0x00,0x00
    db 0x02,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0xb4,0x04,0x00,0x00,0x00,0x00,0x00,0x00
    db 0xb4,0x04,0x00,0x00,0x00,0x00,0x00,0x00,0x8e,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x27,0x00,0x00,0x00,0x01,0x00,0x00,0x00
    db 0x02,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x80,0x05,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x80,0x05,0x00,0x00,0x00,0x00,0x00,0x00,0x40,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x40,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x2f,0x00,0x00,0x00,0x01,0x00,0x00,0x00
    db 0x06,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x16,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x06,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x74,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x35,0x00,0x00,0x00,0x06,0x00,0x00,0x00
    db 0x03,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x9a,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x7a,0x00,0x00,0x00,0x00,0x00,0x00,0x70,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x05,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x08,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x10,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x3e,0x00,0x00,0x00,0x08,0x00,0x00,0x00
    db 0x03,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x70,0x9a,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x70,0x7a,0x00,0x00,0x00,0x00,0x00,0x00,0x90,0x05,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x4d,0x00,0x00,0x00,0x01,0x00,0x00,0x00
    db 0x30,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x70,0x7a,0x00,0x00,0x00,0x00,0x00,0x00,0x6b,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x56,0x00,0x00,0x00,0x02,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0xe0,0x7a,0x00,0x00,0x00,0x00,0x00,0x00,0x60,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x0d,0x00,0x00,0x00,0x02,0x00,0x00,0x00,0x08,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x18,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x5e,0x00,0x00,0x00,0x03,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x40,0x7b,0x00,0x00,0x00,0x00,0x00,0x00,0x70,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x68,0x00,0x00,0x00,0x03,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0xb0,0x7b,0x00,0x00,0x00,0x00,0x00,0x00,0x97,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x00
    db 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00
