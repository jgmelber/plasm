; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; baremetal/efi/state.inc - Clean-Room AMD-Only Read-Only Constants & BSS
;
; Plasm (pl.asm) - Standalone AMD RDNA4 (gfx1201) Bare-Metal UEFI Engine
; ============================================================================

; Shared string literals used by amd_probe / amd_m3
k_model:            db 'Loaded MODEL.DAT',0
k_bytes:            db ' bytes=',0
k_crc:              db ' crc=',0
k_m3_smoke_prompt:  db 'What is 2+2?',0

%ifndef HAVE_QWEN4
k_ui_you:           db 13,10,'User: ',0
k_ui_qwen:          db 13,10,'Plasm: ',0
k_ui_stat0:         db 13,10,'[',0
k_ui_stat1:         db ' tok, ',0
k_ui_stat2:         db ' tok/s]',13,10,0
k_ui_stat3:         db ' ms]',13,10,0
k_m3_gpu_err:       db 'M3-AMD: GPU timeout/error',13,10,0

; IEEE-754 double/float constants for Qwen3-0.6B RoPE table generation (amd_m3.inc)
align 16, db 0
m3_d_sign:      dq 0x8000000000000000, 0x8000000000000000
m3_d_one:       dq 1.0
m3_d_half:      dq 0.5
m3_d_sqrt2:     dq 1.4142135623730950488
m3_d_ln2:       dq 0.69314718055994530942
m3_d_log2e:     dq 1.44269504088896340736
m3_d_inv_pio2:  dq 0.63661977236758134308
m3_d_pio2_hi:   dq 1.57079632673412561417
m3_d_pio2_lo:   dq 6.07710050650619224932e-11
m3_d_inv3:      dq 0.33333333333333333333
m3_d_inv5:      dq 0.2
m3_d_inv7:      dq 0.14285714285714285714
m3_d_inv9:      dq 0.11111111111111111111
m3_d_inv11:     dq 0.09090909090909090909
m3_d_inv13:     dq 0.07692307692307692308
m3_d_e3:        dq 0.16666666666666666667
m3_d_e4:        dq 0.04166666666666666667
m3_d_e5:        dq 0.00833333333333333333
m3_d_e6:        dq 0.00138888888888888889
m3_d_e7:        dq 0.00019841269841269841
m3_d_e8:        dq 2.48015873015873015873e-5
m3_d_e9:        dq 2.75573192239858906526e-6
m3_d_e10:       dq 2.75573192239858906526e-7
m3_d_sin_s1:    dq -0.16666666666666666667
m3_d_sin_s2:    dq  0.00833333333333333333
m3_d_sin_s3:    dq -0.00019841269841269841
m3_d_sin_s4:    dq  2.75573192239858906526e-6
m3_d_sin_s5:    dq -2.50521083854417187751e-8
m3_d_cos_c1:    dq -0.5
m3_d_cos_c2:    dq  0.04166666666666666667
m3_d_cos_c3:    dq -0.00138888888888888889
m3_d_cos_c4:    dq  2.48015873015873015873e-5
m3_d_cos_c5:    dq -2.75573192239858906526e-7
m3_f_one:       dd 1.0
%endif

; Pad .text to 4096-byte boundary so .bss (vfollows=.text align=4096) is contiguous
align 4096, db 0
_file_end:

; ============================================================================
; Zero-initialized BSS (virtual addresses immediately following _file_end)
; Zero bytes emitted on disk; zeroed by UEFI PE32+ loader via VirtualSize.
; ============================================================================
absolute _file_end
_bss_start:

; UEFI handles & boot services state
image_handle:       resq 1
system_table:       resq 1
boot_services:      resq 1
loaded_image:       resq 1
simple_fs:          resq 1
volume:             resq 1
protocol:           resq 1
file_handle:        resq 1
io_len:             resq 1
efi_mmap_sz:        resq 1
efi_mmap_key:       resq 1
efi_desc_sz:        resq 1
efi_desc_ver:       resq 1
alignb 16
file_info:          resb 512
efi_mmap_buf:       resb 32768

; ACPI & PCI discovery state
acpi_ecam_base:     resq 1
timer_port:         resw 1
pm1a_cnt_port:      resw 1
pm1a_slp_typ:       resw 1
                    resw 1
pci_hnd_cnt:        resq 1
pci_hnd_buf:        resq 1
pci_bar_res:        resq 1
pci_cfg_bars:       resd 6
pci_tmp_id:         resd 1
pci_tmp_seg:        resq 1
pci_tmp_bus:        resq 1
pci_tmp_dev:        resq 1
pci_tmp_fn:         resq 1
pci_count:          resd 1
                    resd 1
alignb 64
pci_list:           resb 64 * 64
bar_lengths:        resb 64 * 64

; Matched AMD GPU state
gpu_pci_id:         resd 1
                    resd 1
gpu_name_ptr:       resq 1
gpu_arch_ptr:       resq 1
gpu_tdp_ptr:        resq 1
gpu_bar0:           resq 1          ; BAR0 (VRAM aperture)
gpu_bar1:           resq 1          ; BAR2 (Doorbell aperture)
gpu_bar3:           resq 1          ; BAR5 (MMIO aperture)
gpu_ecam:           resq 1          ; PCIe ECAM MMIO address
m1_usable_fb:       resq 1          ; Usable BAR0/VRAM size

; Pre-EBS loaded payloads (MODEL.DAT for M3, AMDFW.DAT for M1)
payloads:           resq 4
amd_fw_pa:          resq 1
amd_fw_size:        resq 1

; Post-EBS CPU runtime: GDTR/IDTR, IDT & 4-level identity page-table pool (2 MiB)
alignb 16
rt_gdtr:            resb 16
rt_idtr:            resb 16
alignb 16
rt_stack:           resb 65536
rt_stack_top:
alignb 4096
rt_idt:             resb 256 * 16
rt_pml4_pa:         resq 1
rt_pt_next:         resq 1
alignb 4096
rt_pt_pool:         resb 513 * 4096

; AMD GFX12 M0/M1/M2 driver state
alignb 64
amd_vram_size:      resq 1
amd_fb_start:       resq 1
amd_m1_status:      resq 1
amd_ip_bases:       resd 16 * 8
amd_ip_ver:         resd 16
amd_ip_present:     resb 16
alignb 64
amd_psp_wptr:       resd 1
amd_psp_fence_seq:  resd 1
amd_psp_tmr_size:   resq 1
alignb 4096
amd_psp_cmd_buf:    resb 4096
alignb 4096
amd_gpuvm_ctx:      resq 8
alignb 4096
amd_gpuvm_arena:    resb 128 * 4096
alignb 64
amd_m2_wptr:        resq 1
amd_m2_fence_seq:   resq 1
amd_m2_pkt_buf:     resd 64
; ring space accounting of amd_m2_ring_append (amd_m2.inc)
amd_m2_rfloor:      resq 1          ; ring position the command processor is known to have passed
amd_m2_mark_seq:    resq 1          ; a fence number, and the ring position its packet lies at or behind
amd_m2_mark_wptr:   resq 1
amd_m2_force_seq:   resq 1          ; the fence the ring writer queued itself (0 = none out)
amd_m2_force_wptr:  resq 1          ; ring position right behind it
amd_m2_ring_dead:   resd 1          ; 1 = that fence timed out: a full ring fails at once
amd_m2_batch_err:   resd 1          ; 1 = an append was refused: the batch lost a packet (amd_m2_batch_reset)

%ifdef QWEN4_EXL3_INT8_B16
; 64-core Zen 5 SMP BSS (baremetal/efi/smp.inc)
smp_bss_reserve

; 64-core Zen 5 L3 AVX-512 VNNI DFlash2 CPU Drafter State
alignb 64
df_cpu_arena_pa:    resq 1          ; 384 MiB WB RAM arena (UEFI AllocatePages)
df_cpu_enabled:     resd 1          ; 1 if 64-core CPU drafter active, 0 = GPU fallback
                    resd 1
df_cpu_ops:         resb 40         ; df_bm_ops_t {dispatch, barrier, arena, size, n_threads, pad}
alignb 64
df_cpu_taps_wb:     resb (8 * 10240 * 4)    ; 320 KiB WB buffer for vmovntdqa taps read
alignb 64
df_cpu_emb_b8:      resb (8 * 2048 * 4)     ; 64 KiB WB buffer for [anchor_emb, mask x 7]
alignb 64
df_cpu_xq8_wb:      resb (7 * 2560)         ; 17,920 B WB buffer for Q8_1 hidden states
alignb 64
df_cpu_hp_wb:       resb (7 * 256 * 4)      ; 7,168 B WB buffer for hp_out_7x256

; Bare-Metal Qwen4-35B-A3B EXL3-INT8 + DFlash2 (B=16 Full-WMMA) Engine State (amd_qwen4_exl3_int8_b16.inc)
alignb 64
q4_bio_cnt:         resq 1
q4_bio_handles:     resq 1
q4_exl3_pa:         resq 1          ; Drive 1: qwen4_exl3_int8.bin (~17.6 GiB)
q4_exl3_size:       resq 1
q4_s2_pa:           resq 1          ; Drive 2: Shard 2 Engram GGUF (11.5 GiB)
q4_s2_size:         resq 1
df_w_pa:            resq 1          ; Drive 3: dflash2_q8_0.bin (272 MiB)
df_w_size:          resq 1
df_cb_pa:           resq 1          ; Drive 4: dflash2_codebooks.bin (243 MiB)
df_cb_size:         resq 1
q4_tok_pa:          resq 1          ; ESP ::/TOK.BIN (10.44 MiB Shard 1 GGUF metadata)
q4_tok_size:        resq 1
q4_cur_dst:         resq 1
q4_rem_bytes:       resq 1
q4_cur_lba:         resq 1
q4_done_mb:         resq 1
q4_tot_bytes:       resq 1
q4_chunk_act:       resq 1
q4_chunk_blks:      resq 1
q4_meta_count:      resq 1
q4_vsize:           resq 1
q4_arena_cpu:       resq 1
q4_arena_va:        resq 1
q4_state_va:        resq 1
q4_weights_va:      resq 1
df_state_va:        resq 1
df_state_cpu:       resq 1
df_weights_va:      resq 1
df_weights_cpu:     resq 1
q4_cur_ka_va:       resq 1
q4_ka_idx:          resq 1
q4_exl3_dslot:      resd 1          ; Q4_KID_EXL3_I8_K4_B16 or Q4_KID_EXL3_I8_K6_B16
q4_cur_slot:        resd 1
q4_queued_disps:    resd 1
q4_last_kid:        resd 1
q4_last_block_x:    resd 1
                    resd 1
q4_gdn_cur:         resq 1
q4_conv_cur:        resq 1
q4_ple_cur:         resq 1
q4_ple_key:         resq 1
q4_ple_val:         resq 1
q4_ple_nk:          resq 1
q4_ple_nq:          resq 1
q4_ple_nc:          resq 1
q4_ple_conv:        resq 1
q4_ple_table_host:  resq 1
q4_tok_embd_host:   resq 1
q4_output_w:        resq 1          ; Q4_0 output.weight [248320, 2048] inside EXL3 VRAM
q4_w2bit_va:        resq 1          ; 135.1 MB 2-bit head_screen shadow inside EXL3 VRAM
q4_out_hc_norm:     resq 1
q4_out_hc_up:       resq 1
q4_out_hc_down:     resq 1
q4_ib_rec_mode:     resd 1
q4_ib_rec_slot:     resd 1
q4_ib_patch_idx:    resd 1
q4_ib_pm4_dw:       resd 1
q4_ib_ka_idx:       resd 1
                    resd 1
q4_ib_pm4_cpu:      resq 1
q4_ib_ka_cpu:       resq 1
q4_ib_ka_va:        resq 1
q4_tok_im_start:    resd 1
q4_tok_im_end:      resd 1
q4_tok_think:       resd 1
q4_tok_think_end:   resd 1
df_ring_end:        resd 1
df_quant_type:      resd 1
df_steps:           resq 1
df_pl_hits:         resq 1
df_ticks_draft:     resq 1
df_ticks_absorb:    resq 1
df_ticks_verify:    resq 1
alignb 64
q4_ple_mult:        resq 4
q4_ple_off:         resq 16
q4_ple_voc:         resq 16
q4_b8_bases:        resq 16
q4_b8_slots:        resd 16
q4_ib_dw_cnt:       resd 32
q4_ib_pos_ptrs:     resq 17 * 16
q4_ib_seq_ptrs:     resq 17 * 16
df_ib_dw_cnt:       resd 8
df_ib_pos_ptrs:     resq 5 * 8
df_ib_rb_ptrs:      resq 5 * 8
df_ib_re_ptrs:      resq 5 * 8
df_blk_toks:        resd 16
df_blk_save:        resd 16
q4_byte_ids:        resd 256
q4_rev_bytes:       resb 512
q4_piece_ids:       resd 4096
q4_tok_hist:        resd 4096
q4_k_meta:          resq 128 * 4
alignb 16
df_pvec:            resd 256
df_mask_emb:        resb 8192
alignb 4096
q4_sb_buf:          resb 4096
q4_merge_buf:       resb 512
alignb 64
q4_layers:          resb 40 * Exl3Layer_size
q4_meta_tbl:        resb 128 * 64
alignb 4096
q4_vtable:          resd 524288
q4_vstrings:        resq 262144
q4_mtable:          resq 524288 * 2
%elifdef QWEN4_EXL3_INT8
; 64-core Zen 5 SMP BSS (baremetal/efi/smp.inc)
smp_bss_reserve

; 64-core Zen 5 L3 AVX-512 VNNI DFlash2 CPU Drafter State
alignb 64
df_cpu_arena_pa:    resq 1          ; 384 MiB WB RAM arena (UEFI AllocatePages)
df_cpu_enabled:     resd 1          ; 1 if 64-core CPU drafter active, 0 = GPU fallback
                    resd 1
df_cpu_ops:         resb 40         ; df_bm_ops_t {dispatch, barrier, arena, size, n_threads, pad}
alignb 64
df_cpu_taps_wb:     resb (8 * 10240 * 4)    ; 320 KiB WB buffer for vmovntdqa taps read
alignb 64
df_cpu_emb_b8:      resb (8 * 2048 * 4)     ; 64 KiB WB buffer for [anchor_emb, mask x 7]
alignb 64
df_cpu_xq8_wb:      resb (7 * 2560)         ; 17,920 B WB buffer for Q8_1 hidden states
alignb 64
df_cpu_hp_wb:       resb (7 * 256 * 4)      ; 7,168 B WB buffer for hp_out_7x256

; Bare-Metal Qwen4-35B-A3B EXL3-INT8 + DFlash2 (B=8) Engine State (amd_qwen4_exl3_int8.inc)
alignb 64
q4_bio_cnt:         resq 1
q4_bio_handles:     resq 1
q4_exl3_pa:         resq 1          ; Drive 1: qwen4_exl3_int8.bin (~17.6 GiB)
q4_exl3_size:       resq 1
q4_s2_pa:           resq 1          ; Drive 2: Shard 2 Engram GGUF (11.5 GiB)
q4_s2_size:         resq 1
df_w_pa:            resq 1          ; Drive 3: dflash2_q8_0.bin (272 MiB)
df_w_size:          resq 1
df_cb_pa:           resq 1          ; Drive 4: dflash2_codebooks.bin (243 MiB)
df_cb_size:         resq 1
q4_tok_pa:          resq 1          ; ESP ::/TOK.BIN (10.44 MiB Shard 1 GGUF metadata)
q4_tok_size:        resq 1
q4_cur_dst:         resq 1
q4_rem_bytes:       resq 1
q4_cur_lba:         resq 1
q4_done_mb:         resq 1
q4_tot_bytes:       resq 1
q4_chunk_act:       resq 1
q4_chunk_blks:      resq 1
q4_meta_count:      resq 1
q4_vsize:           resq 1
q4_arena_cpu:       resq 1
q4_arena_va:        resq 1
q4_state_va:        resq 1
q4_weights_va:      resq 1
df_state_va:        resq 1
df_state_cpu:       resq 1
df_weights_va:      resq 1
df_weights_cpu:     resq 1
q4_cur_ka_va:       resq 1
q4_ka_idx:          resq 1
q4_exl3_dslot:      resd 1          ; Q4_KID_EXL3_I8_K4_B8 or Q4_KID_EXL3_I8_K6_B8
q4_cur_slot:        resd 1
q4_queued_disps:    resd 1
q4_last_kid:        resd 1
q4_last_block_x:    resd 1
                    resd 1
q4_gdn_cur:         resq 1
q4_conv_cur:        resq 1
q4_ple_cur:         resq 1
q4_ple_key:         resq 1
q4_ple_val:         resq 1
q4_ple_nk:          resq 1
q4_ple_nq:          resq 1
q4_ple_nc:          resq 1
q4_ple_conv:        resq 1
q4_ple_table_host:  resq 1
q4_tok_embd_host:   resq 1
q4_output_w:        resq 1          ; Q4_0 output.weight [248320, 2048] inside EXL3 VRAM
q4_w2bit_va:        resq 1          ; 135.1 MB 2-bit head_screen shadow inside EXL3 VRAM
q4_out_hc_norm:     resq 1
q4_out_hc_up:       resq 1
q4_out_hc_down:     resq 1
q4_ib_rec_mode:     resd 1
q4_ib_rec_slot:     resd 1
q4_ib_patch_idx:    resd 1
q4_ib_pm4_dw:       resd 1
q4_ib_ka_idx:       resd 1
                    resd 1
q4_ib_pm4_cpu:      resq 1
q4_ib_ka_cpu:       resq 1
q4_ib_ka_va:        resq 1
q4_tok_im_start:    resd 1
q4_tok_im_end:      resd 1
q4_tok_think:       resd 1
q4_tok_think_end:   resd 1
df_ring_end:        resd 1
df_quant_type:      resd 1
df_steps:           resq 1
df_pl_hits:         resq 1
df_ticks_draft:     resq 1
df_ticks_absorb:    resq 1
df_ticks_verify:    resq 1
alignb 64
q4_ple_mult:        resq 4
q4_ple_off:         resq 16
q4_ple_voc:         resq 16
q4_b8_bases:        resq 16
q4_b8_slots:        resd 16
q4_ib_dw_cnt:       resd 16
q4_ib_pos_ptrs:     resq 9 * 16
q4_ib_seq_ptrs:     resq 9 * 16
df_ib_dw_cnt:       resd 8
df_ib_pos_ptrs:     resq 5 * 8
df_ib_rb_ptrs:      resq 5 * 8
df_ib_re_ptrs:      resq 5 * 8
df_blk_toks:        resd 16
q4_byte_ids:        resd 256
q4_rev_bytes:       resb 512
q4_piece_ids:       resd 4096
q4_tok_hist:        resd 4096
q4_k_meta:          resq 128 * 4
alignb 16
df_pvec:            resd 256
df_mask_emb:        resb 8192
alignb 4096
q4_sb_buf:          resb 4096
q4_merge_buf:       resb 512
alignb 64
q4_layers:          resb 40 * Exl3Layer_size
q4_meta_tbl:        resb 128 * 64
alignb 4096
q4_vtable:          resd 524288
q4_vstrings:        resq 262144
q4_mtable:          resq 524288 * 2
%elifdef QWEN4_DFLASH2
; 64-core Zen 5 SMP BSS (baremetal/efi/smp.inc)
smp_bss_reserve

; 64-core Zen 5 L3 AVX-512 VNNI DFlash2 CPU Drafter State
alignb 64
df_cpu_arena_pa:    resq 1          ; 384 MiB WB RAM arena (UEFI AllocatePages)
df_cpu_enabled:     resd 1          ; 1 if 64-core CPU drafter active, 0 = GPU fallback
                    resd 1
df_cpu_ops:         resb 40         ; df_bm_ops_t {dispatch, barrier, arena, size, n_threads, pad}
alignb 64
df_cpu_taps_wb:     resb (8 * 10240 * 4)    ; 320 KiB WB buffer for vmovntdqa taps read
alignb 64
df_cpu_emb_b8:      resb (8 * 2048 * 4)     ; 64 KiB WB buffer for [anchor_emb, mask x 7]
alignb 64
df_cpu_xq8_wb:      resb (7 * 2560)         ; 17,920 B WB buffer for Q8_1 hidden states
alignb 64
df_cpu_hp_wb:       resb (7 * 256 * 4)      ; 7,168 B WB buffer for hp_out_7x256

; Bare-Metal Qwen4-35B-A3B + DFlash2 (B=8) Engine State (amd_qwen4_dflash2.inc)
alignb 64
q4_bio_cnt:         resq 1
q4_bio_handles:     resq 1
q4_s1_pa:           resq 1
q4_s1_size:         resq 1
q4_s2_pa:           resq 1
q4_s2_size:         resq 1
df_w_pa:            resq 1
df_w_size:          resq 1
df_cb_pa:           resq 1
df_cb_size:         resq 1
q4_s1_data:         resq 1
q4_cur_dst:         resq 1
q4_rem_bytes:       resq 1
q4_cur_lba:         resq 1
q4_done_mb:         resq 1
q4_tot_bytes:       resq 1
q4_chunk_act:       resq 1
q4_chunk_blks:      resq 1
q4_tensor_count:    resq 1
q4_meta_count:      resq 1
q4_vsize:           resq 1
q4_arena_cpu:       resq 1
q4_arena_va:        resq 1
q4_state_va:        resq 1
q4_weights_va:      resq 1
df_state_va:        resq 1
df_state_cpu:       resq 1
df_weights_va:      resq 1
df_weights_cpu:     resq 1
q4_cur_ka_va:       resq 1
q4_ka_idx:          resq 1
q4_cur_slot:        resd 1
q4_queued_disps:    resd 1
q4_last_kid:        resd 1
q4_last_block_x:    resd 1
q4_gdn_cur:         resq 1
q4_conv_cur:        resq 1
q4_ple_cur:         resq 1
q4_ple_key:         resq 1
q4_ple_val:         resq 1
q4_ple_nk:          resq 1
q4_ple_nq:          resq 1
q4_ple_nc:          resq 1
q4_ple_conv:        resq 1
q4_ple_table_host:  resq 1
q4_tok_embd_host:   resq 1
q4_output_w:        resq 1
q4_w2bit_va:        resq 1
q4_out_hc_norm:     resq 1
q4_out_hc_up:       resq 1
q4_out_hc_down:     resq 1
q4_ib_rec_mode:     resd 1
q4_ib_rec_slot:     resd 1
q4_ib_patch_idx:    resd 1
q4_ib_pm4_dw:       resd 1
q4_ib_ka_idx:       resd 1
                    resd 1
q4_ib_pm4_cpu:      resq 1
q4_ib_ka_cpu:       resq 1
q4_ib_ka_va:        resq 1
q4_tok_im_start:    resd 1
q4_tok_im_end:      resd 1
q4_tok_think:       resd 1
q4_tok_think_end:   resd 1
df_ring_end:        resd 1
df_quant_type:      resd 1
df_steps:           resq 1
df_pl_hits:         resq 1
df_ticks_draft:     resq 1
df_ticks_absorb:    resq 1
df_ticks_verify:    resq 1
alignb 64
q4_ple_mult:        resq 4
q4_ple_off:         resq 16
q4_ple_voc:         resq 16
q4_b8_bases:        resq 16
q4_b8_slots:        resd 16
q4_ib_dw_cnt:       resd 16
q4_ib_pos_ptrs:     resq 9 * 16
q4_ib_seq_ptrs:     resq 9 * 16
df_ib_dw_cnt:       resd 8
df_ib_pos_ptrs:     resq 5 * 8
df_ib_rb_ptrs:      resq 5 * 8
df_ib_re_ptrs:      resq 5 * 8
df_blk_toks:        resd 16
q4_byte_ids:        resd 256
q4_rev_bytes:       resb 512
q4_piece_ids:       resd 4096
q4_tok_hist:        resd 4096
q4_k_meta:          resq 128 * 4
alignb 16
df_pvec:            resd 256
df_mask_emb:        resb 8192
alignb 4096
q4_sb_buf:          resb 4096
q4_name_buf:        resb 512
q4_merge_buf:       resb 512
alignb 64
q4_tensors:         resb 1024 * Q4GGTensor_size
q4_layers:          resb 48 * Q4Layer_size
q4_meta_tbl:        resb 128 * 64
alignb 4096
q4_vtable:          resd 524288
q4_vstrings:        resq 262144
q4_mtable:          resq 524288 * 2
%elifdef QWEN4_ENGINE
; Bare-Metal Qwen4-35B-A3B Engine State (amd_qwen4.inc)
alignb 64
q4_bio_cnt:         resq 1
q4_bio_handles:     resq 1
q4_s1_pa:           resq 1
q4_s1_size:         resq 1
q4_s2_pa:           resq 1
q4_s2_size:         resq 1
q4_s1_data:         resq 1
q4_cur_dst:         resq 1
q4_rem_bytes:       resq 1
q4_cur_lba:         resq 1
q4_done_mb:         resq 1
q4_tot_bytes:       resq 1
q4_chunk_act:       resq 1
q4_chunk_blks:      resq 1
q4_tensor_count:    resq 1
q4_meta_count:      resq 1
q4_vsize:           resq 1
q4_arena_cpu:       resq 1
q4_arena_va:        resq 1
q4_state_va:        resq 1
q4_weights_va:      resq 1
q4_cur_ka_va:       resq 1
q4_ka_idx:          resq 1
q4_cur_slot:        resd 1
q4_queued_disps:    resd 1
q4_last_kid:        resd 1
q4_last_block_x:    resd 1
q4_conv_cur:        resd 1
q4_gdn_cur:         resd 1
q4_ple_cur:         resd 1
q4_ple_nc:          resd 1
q4_ple_nk:          resd 1
q4_ple_nq:          resd 1
q4_ple_voc:         resd 1
q4_ple_off:         resq 1
q4_ple_table_host:  resq 1
q4_tok_embd_host:   resq 1
q4_h_mtp_ptr:       resq 1
q4_output_w:        resq 1
q4_draft_output_q4: resq 1
q4_out_hc_norm:     resq 1
q4_out_hc_up:       resq 1
q4_out_hc_down:     resq 1
q4_mtp_enorm:       resq 1
q4_mtp_hnorm:       resq 1
q4_mtp_eh_proj:     resq 1
q4_mtp_hc_norm:     resq 1
q4_mtp_hc_up:       resq 1
q4_mtp_hc_down:     resq 1
q4_mtp_steps:       resd 1
q4_tok_im_start:    resd 1
q4_tok_im_end:      resd 1
q4_tok_think:       resd 1
q4_tok_think_end:   resd 1
q4_rev_bytes:       resb 256
q4_ple_mult:        resq 4
q4_ple_conv:        resq 64
q4_ple_key:         resq 64
q4_ple_val:         resq 64
q4_b4_bases:        resq 16
q4_b4_slots:        resd 16
q4_batch_toks:      resd 16
q4_byte_ids:        resd 256
q4_piece_ids:       resd 4096
q4_tok_hist:        resd 4096
q4_k_meta:          resq 128 * 4
alignb 4096
q4_sb_buf:          resb 4096
q4_name_buf:        resb 512
q4_merge_buf:       resb 512
alignb 64
q4_tensors:         resb 1024 * Q4GGTensor_size
q4_layers:          resb 48 * Q4Layer_size
q4_meta_tbl:        resb 128 * 64
alignb 4096
q4_vtable:          resq 262144 * 2
q4_vstrings:        resb 4 * 1024 * 1024
q4_mtable:          resq 262144 * 2
%elifdef HOTSWAP_TEST
; Live kernel hot-swap test state (drivers/amd_gfx12/amd_hotswap.inc)
    HSBM_BSS
%else
; M3-AMD Qwen3-0.6B Engine State (amd_m3.inc)
alignb 64
m3_dim:             resd 1
m3_hidden_dim:      resd 1
m3_n_layers:        resd 1
m3_n_heads:         resd 1
m3_n_kv_heads:      resd 1
m3_vocab_size:      resd 1
m3_max_seq:         resd 1
m3_head_dim:        resd 1
m3_q_dim:           resd 1
m3_kv_dim:          resd 1
m3_dim_stride:      resd 1
m3_hid_stride:      resd 1
m3_q_stride:        resd 1
m3_layer_kv_bytes:  resq 1
m3_layer_stride:    resq 1
m3_rope_half_bytes: resq 1
m3_rms_eps:         resd 1
m3_rope_theta:      resd 1
m3_att_scale:       resd 1
m3_eos1:            resd 1
m3_eos2:            resd 1
m3_cur_pos:         resd 1
m3_think_mode:      resd 1
                    resd 1
m3_b2t_ptr:         resq 1
m3_tok_bytes_ptr:   resq 1
m3_tok_offs_ptr:    resq 1
m3_ht_ptr:          resq 1
m3_ht_mask:         resq 1
m3_vram_va_cur:     resq 1
m3_vram_code:       resq 1
m3_vram_emb:        resq 1
m3_vram_fnorm:      resq 1
m3_vram_layers:     resq 1
m3_vram_kcache:     resq 1
m3_vram_vcache:     resq 1
m3_vram_rope_cos:   resq 1
m3_vram_rope_sin:   resq 1
m3_va_x:            resq 1
m3_va_xb:           resq 1
m3_va_q:            resq 1
m3_va_k:            resq 1
m3_va_v:            resq 1
m3_va_att_out:      resq 1
m3_va_gate:         resq 1
m3_va_up:           resq 1
m3_va_logits:       resq 1
m3_va_argmax_scr:   resq 1
m3_li_in_norm:      resq 1
m3_li_q_norm:       resq 1
m3_li_k_norm:       resq 1
m3_li_post_norm:    resq 1
m3_li_w_q:          resq 1
m3_li_w_o:          resq 1
m3_li_w_gate:       resq 1
m3_li_w_up:         resq 1
m3_li_w_down:       resq 1
amd_m3_li_w_k:      resq 1
amd_m3_li_w_v:      resq 1
amd_m3_state_cpu:   resq 1
amd_m3_state_va:    resq 1
amd_m3_ka_base_cpu: resq 1
amd_m3_ka_base_va:  resq 1
amd_m3_num_dec:     resd 1
amd_m3_num_pref:    resd 1
amd_m3_pm4_dec_dw:  resd 1
amd_m3_pm4_pref_dw: resd 1
alignb 64
m3_inv_freq:        resd 256
m3_prompt_toks:     resd 2048
amd_m3_descs:       resb 64 * 32
amd_m3_pm4_buf:     resd 65536
%endif

alignb 4096
_bss_end:
