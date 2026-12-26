# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

ROOT := ../../../../..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx1250/runtime/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/
NASM      ?= nasm
CC        ?= gcc
TOP_SERVE := $(ROOT)/serving
TARGET ?=
ifneq ($(TARGET),)
ARCH := $(TARGET)
endif
ARCH ?= gfx1250
STRICT_NASM_FLAGS :=
ifeq ($(ARCH),gfx1250-strict)
STRICT_NASM_FLAGS := -DGFX1250_STRICT=1
endif
SPX_TP4   ?= 0
CB_PROFILE ?= 0
EXTRA_NASM :=
ifeq ($(SPX_TP4),1)
EXTRA_NASM += -DMS_SPX_TP4
ifeq ($(CB_S3),1)
EXTRA_NASM += -DCB_S3
endif
ifeq ($(CB_S4),1)
EXTRA_NASM += -DCB_S4
endif
ifeq ($(CB_S7),1)
EXTRA_NASM += -DCB_S7
endif
ifeq ($(CB_D3),1)
EXTRA_NASM += -DCB_D3
endif
ifeq ($(CB_DECODE_KNOBS),1)
EXTRA_NASM += -DCB_DECODE_KNOBS
endif
ifeq ($(CB_KV_SWA),98K)
EXTRA_NASM += -DCB_KV_SWA_98K
endif
ifeq ($(CB_KV_SWA),128K)
EXTRA_NASM += -DCB_KV_SWA_128K
endif
endif
ifeq ($(CB_PROFILE),1)
EXTRA_NASM += -DCB_PROFILE
endif
CB_META_VRAM ?= 0
ifeq ($(SPX_TP4):$(CB_META_VRAM),1:1)
EXTRA_NASM += -DCB_META_VRAM
endif
NASMFLAGS := -f elf64 -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I. -I$(TOP_SERVE) $(EXTRA_NASM)
KFLAGS    := -f bin -Wall -Werror -w-unknown-warning -I. -I $(ROOT)/toolchain/isa $(STRICT_NASM_FLAGS) $(EXTRA_NASM)

MUSE_OBJS := muse_serve_816b.o muse_batch_816b.o muse_prefill_chunked.o atom_v16_bridge.o
BUILD     := build

P2_BINS   := \
	$(BUILD)/k_paged_kv_scatter_bf16.bin \
	$(BUILD)/k_gqa_paged_wmma_bf16.bin \
	$(BUILD)/k_gqa_paged_wmma_bf16_sp16.bin \
	$(BUILD)/k_gqa_chunked_prefill_wmma_bf16.bin

P3_BINS   := \
	$(P2_BINS) \
	$(BUILD)/k_gqa_mixed_batch_wmma_bf16.bin

P45_BINS  := \
	$(P3_BINS) \
	$(BUILD)/k_lmhead_reduce_softcap_argmax_fsm.bin \
	$(BUILD)/k_prefill_embed.bin \
	$(BUILD)/k_prefill_rs_8gpu.bin \
	$(BUILD)/k_prefill_ag_8gpu.bin \
	$(BUILD)/k_prefill_split_rtr_preexp.bin \
	$(BUILD)/k_prefill_moe_bucket.bin \
	$(BUILD)/k_prefill_moe_gather.bin \
	$(BUILD)/k_prefill_rmsnorm_tiles.bin \
	$(BUILD)/k_prefill_moe_scatter.bin \
	$(BUILD)/k_prefill_moe_gu_mxfp4.bin \
	$(BUILD)/k_prefill_moe_dn_mxfp4.bin \
	$(BUILD)/k_prefill_moe_gu_bf16.bin \
	$(BUILD)/k_prefill_moe_dn_bf16.bin \
	$(BUILD)/k_prefill_res_gate.bin \
	$(BUILD)/k_prefill_qkvg_rope_kv.bin

CB_BINS   := \
	$(BUILD)/k_cb_embed_lookup.bin \
	$(BUILD)/k_cb_split_router_preexp.bin \
	$(BUILD)/k_cb_split_rtr_preexp_bf16.bin \
	$(BUILD)/k_cb_qkvg_rope_paged_kv.bin \
	$(BUILD)/k_cb_moe_tile_build.bin \
	$(BUILD)/k_cb_moe_gather.bin \
	$(BUILD)/k_cb_moe_unpermute_accum.bin \
	$(BUILD)/k_cb_moe_gu_mxfp4.bin \
	$(BUILD)/k_cb_moe_scatter_bf16.bin \
	$(BUILD)/k_cb_rs_bf16_8gpu.bin \
	$(BUILD)/k_cb_ag_bf16_8gpu.bin \
	$(BUILD)/k_cb_ag_attn_tail_bf16.bin \
	$(BUILD)/k_cb_ag_postffn_tail_bf16.bin \
	$(BUILD)/k_cb_ag_preexp_norm_q4.bin \
	$(BUILD)/k_cb_gemm_bf16_m32_n128_tdm.bin \
	$(BUILD)/k_cb_gemm_bf16_n128_sa_tdm.bin \
	$(BUILD)/k_cb_reduce_splitk.bin \
	$(BUILD)/k_cb_moe_bucket_fast.bin \
	$(BUILD)/k_cb_moe_bucket_fast_gf.bin \
	$(BUILD)/k_cb_lamp_ag_preexp_norm_q4_gf.bin \
	$(BUILD)/k_cb_lamp_push_rs_bf16.bin \
	$(BUILD)/k_cb_lamp_rs_push_ag_bf16.bin \
	$(BUILD)/k_cb_lamp_push_ag_bf16.bin \
	$(BUILD)/k_cb_lamp_ag_bf16_8gpu.bin \
	$(BUILD)/k_cb_lamp_ag_attn_tail_bf16.bin \
	$(BUILD)/k_cb_lamp_ag_preexp_norm_q4.bin \
	$(BUILD)/k_cb_lamp_ag_postffn_tail_bf16.bin \
	$(BUILD)/k_cb_lamp_gate_tables_bf16.bin \
	$(BUILD)/k_cb_lamp_ag_attn_tail_bf16_ac.bin \
	$(BUILD)/k_cb_lamp_ag_postffn_tail_bf16_ac.bin \
	$(BUILD)/k_cb_lamp_ag_attn_tail_bf16_pf_ac.bin \
	$(BUILD)/k_cb_lamp_ag_postffn_tail_bf16_pf_ac.bin \
	$(BUILD)/k_cb_moe_gu_mxfp4_persist.bin \
	$(BUILD)/k_cb_moe_dn_mxfp4_persist.bin \
	$(BUILD)/k_cb_moe_gather_persist.bin \
	$(BUILD)/k_cb_rmsnorm_tiles_persist.bin \
	$(BUILD)/k_cb_df_taps_pack.bin \
	$(BUILD)/k_cb_df_dyn_conv.bin \
	$(BUILD)/k_cb_df_qkv_rope_ring.bin \
	$(BUILD)/k_cb_df_gqa_128.bin \
	$(BUILD)/k_cb_gemm_bf16_m64_n128_tdm.bin \
	$(BUILD)/k_cb_gemm_fp8_m64_n128_tdm.bin \
	$(BUILD)/k_cb_df_top1_fp8.bin \
	$(BUILD)/k_cb_df_top1_reduce.bin \
	$(BUILD)/k_cb_lmhead_screen_rescore_argmax.bin \
	$(BUILD)/k_cb_lamp_ag_8k_f32.bin \
	$(BUILD)/k_cb_df_gqa_128_b8.bin \
	$(BUILD)/k_cb_df_gqa_128_wmma.bin \
	$(BUILD)/k_cb_df_swiglu_fp8.bin \
	$(BUILD)/k_cb_moe_norm_scatter_bf16.bin \
	$(BUILD)/k_cb_gqa_mixed_splitkv_bf16.bin \
	$(BUILD)/k_cb_gqa_splitkv_merge_bf16.bin \
	$(BUILD)/k_cb_gemm_bf16_m64_n64_ab.bin \
	$(BUILD)/k_cb_gemm_bf16_m64_n64_ab_rs.bin \
	$(BUILD)/k_cb_gemm_bf16_m64_n64_tdm.bin \
	$(BUILD)/k_cb_gemm_fp8_m64_n64_ab.bin \
	$(BUILD)/k_cb_gemm_fp8_m64_n64_tdm.bin \
	$(BUILD)/k_cb_gemm_fp8_m16_tdm.bin \
	$(BUILD)/k_cb_gemm_fp8_m32_tdm.bin \
	$(BUILD)/k_cb_gemm_fp8_m64_sa_tdm.bin \
	$(BUILD)/k_cb_moe_bucket_m32.bin \
	$(BUILD)/k_cb_moe_gu_mxfp4_m32_persist.bin \
	$(BUILD)/k_cb_moe_dn_mxfp4_m32_persist.bin \
	$(BUILD)/k_cb_df_dyn_conv_res_rmsnorm_fp8.bin \
	$(BUILD)/k_cb_df_gqa_128_wmma_splitkv.bin \
	$(BUILD)/k_cb_df_gqa_128_wmma_splitkv_v3_d.bin \
	$(BUILD)/k_cb_df_gqa_splitkv_merge_fp8.bin \
	$(BUILD)/k_cb_split_rtr_preexp_push_ag_bf16.bin \
	$(BUILD)/k_cb_moe_norm_scatter_push_rs_bf16.bin \
	$(BUILD)/k_cb_reduce_splitk_push_ag_bf16.bin \
	$(BUILD)/k_cb_split_rtr_router_push_ag_bf16.bin \
	$(BUILD)/k_cb_qkvg_rope_paged_kv_fp8.bin \
	$(BUILD)/k_cb_gqa_mixed_splitkv_fp8.bin \
	$(BUILD)/k_cb_lamp_bcast8k_bf16.bin \
	$(BUILD)/k_cb_lamp_ar1hop_attn_tail_bf16.bin \
	$(BUILD)/k_cb_lamp_ar1hop_8k_f32.bin \
	$(BUILD)/k_cb_df_top1_fp8.bin \
	$(BUILD)/k_cb_df_top1_reduce.bin \
	$(BUILD)/k_cb_gemm_bf16_m64_n64_ab.bin \
	$(BUILD)/k_cb_gemm_bf16_m64_n64_ab_rs.bin \
	$(BUILD)/k_cb_gemm_fp8_m64_n64_ab.bin \
	$(BUILD)/k_cb_gemm_bf16_m16_n64_ab.bin \
	$(BUILD)/k_cb_gemm_fp8_m16_n64_ab.bin \
	$(BUILD)/k_cb_gemm_bf16_m16_n64_ab_sk.bin \
	$(BUILD)/k_cb_gemm_fp8_m16_n64_ab_sk.bin \
	$(BUILD)/k_cb_reduce_splitk_bcast8k_bf16.bin \
	$(BUILD)/k_cb_lamp_ar1hop_attn_tail_4wg_tp4.bin \
	$(BUILD)/k_cb_lamp_ag_postffn_tail_4wg_tp4.bin \
	$(BUILD)/k_cb_moe_norm_scatter_ar1hop_4k_bf16.bin \
	$(BUILD)/k_cb_lamp_ar1hop_8k_f32_fused_tp4.bin \
	$(BUILD)/k_cb_split_ag_preexp_norm_q4_tp4.bin \
	$(BUILD)/k_cb_router_bucket_fused_tp4.bin

ifeq ($(SPX_TP4),1)
CB_BINS += \
	$(BUILD)/k_cb_gqa_mixed_splitkv_fp8_swadirect.bin \
	$(BUILD)/k_cb_gqa_mixed_splitkv_fp8_swa9_tr.bin \
	$(BUILD)/k_cb_gqa_mixed_splitkv_fp8_swa9_core.bin \
	$(BUILD)/k_cb_gqa_mixed_splitkv_fp8_swa9_zero.bin \
	$(BUILD)/k_cb_lamp_ar1hop_attn_tail_4wg_tp4_burst.bin \
	$(BUILD)/k_cb_lamp_ar1hop_attn_tail_4wg_tp4_burst_min.bin \
	$(BUILD)/k_cb_lamp_ag_postffn_tail_4wg_tp4_min.bin \
	$(BUILD)/k_cb_moe_norm_scatter_ar1hop_4k_bf16_min.bin \
	$(BUILD)/k_cb_split_ag_preexp_norm_q4_tp4_min.bin \
	$(BUILD)/k_cb_moe_gu_mxfp4_persist_tk512.bin \
	$(BUILD)/k_cb_moe_dn_mxfp4_persist_tk512.bin \
	$(BUILD)/k_cb_df_gqa_128_wmma_splitkv_df9_keep.bin \
	$(BUILD)/k_cb_df_dyn_conv_res_rmsnorm_fp8_dyn9_lean.bin \
	$(BUILD)/k_cb_moe_gu_v11_cut1_epi.bin \
	$(BUILD)/k_cb_moe_gu_v11_cut2_hoist.bin \
	$(BUILD)/k_cb_moe_gu_v11_cut12_both.bin \
	$(BUILD)/k_cb_moe_dn_v11_cut3a_wspad.bin \
	$(BUILD)/k_cb_moe_dn_v11_cut3b_vgpr_sc.bin \
	$(BUILD)/k_cb_moe_dn_v11_cut4_only_1280.bin \
	$(BUILD)/k_cb_moe_dn_v11_cut34_both_1280.bin \
	$(BUILD)/k_cb_gemm_fp8_m16_n64_ab_sk_gem9_pk.bin \
	$(BUILD)/k_cb_gemm_fp8_m16_n64_ab_sk_gem9_fastpk.bin \
	$(BUILD)/k_cb_gemm_fp8_m16_n64_ab_sk_gem9_mask.bin \
	$(BUILD)/k_cb_gemm_fp8_m16_n64_ab_sk_gem9_fast.bin \
	$(BUILD)/k_cb_gemm_fp8_m16_n64_ab_sk_epi_fast.bin \
	$(BUILD)/k_v14_d3_o_push_n64.bin \
	$(BUILD)/k_v14_ck78_recv_1wg.bin \
	$(BUILD)/k_v14_ck79_1wg_no_ssq.bin \
	$(BUILD)/k_v14_d3_post_push_n64.bin \
	$(BUILD)/k_v14_ck79_recv_1wg.bin \
	$(BUILD)/k_v14_e1_gu_dedup_sc.bin \
	$(BUILD)/k_v14_e1_gu_tdm3.bin \
	$(BUILD)/k_v14_e1_gu_dswait.bin \
	$(BUILD)/k_v14_e1_gu_all.bin \
	$(BUILD)/k_v14_e1_dn_bank.bin \
	$(BUILD)/k_v14_e1_dn_vgpr_sc.bin \
	$(BUILD)/k_v14_e1_dn_tdm3_ds.bin \
	$(BUILD)/k_v14_e1_dn_all.bin \
	$(BUILD)/k_v14_e1_dn_all_vgpr.bin \
	$(BUILD)/k_v14_d4_moe_gu_bf16_persist.bin \
	$(BUILD)/k_v14_d4_moe_dn_bf16_persist.bin \
	$(BUILD)/k_v15_d1_ck77_batched.bin \
	$(BUILD)/k_v15_d1_df_rope_ring_batched.bin \
	$(BUILD)/k_v15_qkv_wide.bin \
	$(BUILD)/k_v15_static_gate_init.bin \
	$(BUILD)/k_v15_ck78_4wg_sg.bin \
	$(BUILD)/k_v15_ck78_4wg_sg_pk.bin \
	$(BUILD)/k_v15_ck79_4wg_sg.bin \
	$(BUILD)/k_v15_ck79_4wg_sg_pk.bin \
	$(BUILD)/k_v16_ck80_combo.bin \
	$(BUILD)/k_v16_qkvg_rope_paged_kv_fp8_atom.bin \
	$(BUILD)/k_v16_plasm16_to_atom256_repack.bin \
	$(BUILD)/k_v16_plasm16_to_atom256_swa_repack.bin \
	$(BUILD)/k_v16_check_16l_gtt.bin \
	$(BUILD)/pa_fp8_pertensorFp8_gqa8_blk256_hm_1tg_8w_qlen8_msk1_ps.co \
	$(BUILD)/pa_fp8_pertensorFp8_gqa8_blk256_hm_2tg_8w_qlen8_msk1_swa.co \
	$(BUILD)/pa_fp8_pertensorFp8_gqa8_blk256_hm_1tg_8w_qlen8_msk1_swa.co \
	$(BUILD)/k_v16_d3_qkvg_wide_kvwrite_atom.bin \
	$(BUILD)/k_cb_lamp_ag_postffn_tail_4wg_sg_pk_tap_tp4.bin \
	$(BUILD)/k_v18_qkvg_wide_kvwrite_qwrap.bin \
	$(BUILD)/k_v18_qkvg_wide_kvwrite_qgate.bin \
	$(BUILD)/k_v18_e1_dn_tdm3_ds_1152.bin \
	$(BUILD)/k_cb_router_bucket_ring1_m8_tp4.bin \
	$(BUILD)/k_cb_gemm_bf16_big_ab.bin \
	$(BUILD)/k_cb_gemm_bf16_big_ab_rs.bin \
	$(BUILD)/k_cb_gqa_decode_shkv_fp8.bin \
	$(BUILD)/k_cb_gqa_splitkv_merge_par_bf16.bin \
	$(BUILD)/k_cb_gqa_extend_fp8.bin \
	$(BUILD)/k_cb_gqa_extend_pk4_fp8.bin \
	$(BUILD)/k_cb_gqa_extend_t2_fp8.bin
endif

PATCH_PREF  = python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(min(255,(len(b)-256+127)//128)<<4).to_bytes(4,"little"); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()'
PATCH_KDESC = python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(min(255,(len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()'

ifeq ($(SPX_TP4)$(CB_S3),11)
CB_BINS += $(BUILD)/k_cb_gqa_prefill64_fp8.bin
$(BUILD)/k_cb_gqa_prefill64_fp8.bin: kernels/k_cb_gqa_prefill64_fp8.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_PREF) $@.raw $@
endif

ifeq ($(SPX_TP4):$(CB_S4),1:1)
CB_BINS += $(BUILD)/k_cb_gqa_s4_fp8.bin $(BUILD)/k_cb_gqa_s4_fp8_opt.bin $(BUILD)/k_cb_gqa_s4_fp8_late.bin $(BUILD)/k_cb_gqa_s4_fp8_b1_uncond.bin $(BUILD)/k_cb_gqa_s4_fp8_b1_skip.bin
$(BUILD)/k_cb_gqa_s4_fp8.bin: kernels/k_cb_gqa_s4_fp8.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_PREF) $@.raw $@
$(BUILD)/k_cb_gqa_s4_fp8_opt.bin: kernels/k_cb_gqa_s4_fp8_opt.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_PREF) $@.raw $@
$(BUILD)/k_cb_gqa_s4_fp8_late.bin: kernels/k_cb_gqa_s4_fp8_late.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_PREF) $@.raw $@
$(BUILD)/k_cb_gqa_s4_fp8_b1_uncond.bin: kernels/k_cb_gqa_s4_fp8_b1_uncond.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_PREF) $@.raw $@
$(BUILD)/k_cb_gqa_s4_fp8_b1_skip.bin: kernels/k_cb_gqa_s4_fp8_b1_skip.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_PREF) $@.raw $@
endif
ifeq ($(SPX_TP4)$(CB_D3),11)
CB_BINS += $(BUILD)/k_cb_d3_pre.bin $(BUILD)/k_cb_d3_qkv.bin $(BUILD)/k_cb_d3_o.bin $(BUILD)/k_cb_d3_post.bin $(BUILD)/k_cb_d3_post_kg8.bin
$(BUILD)/k_cb_d3_pre.bin: kernels/d3.asm kernels/d3_out.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -Ikernels/ -DD3_MODE=0 $< -o $@.raw
	$(PATCH_PREF) $@.raw $@
$(BUILD)/k_cb_d3_qkv.bin: kernels/d3.asm kernels/d3_out.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -Ikernels/ -DD3_MODE=1 $< -o $@.raw
	$(PATCH_PREF) $@.raw $@
$(BUILD)/k_cb_d3_o.bin: kernels/d3.asm kernels/d3_out.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -Ikernels/ -DD3_MODE=2 $< -o $@.raw
	$(PATCH_PREF) $@.raw $@
$(BUILD)/k_cb_d3_post.bin: kernels/d3.asm kernels/d3_out.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -Ikernels/ -DD3_MODE=3 $< -o $@.raw
	$(PATCH_PREF) $@.raw $@
$(BUILD)/k_cb_d3_post_kg8.bin: kernels/d3_opt.asm kernels/d3_opt_out.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -Ikernels/ -DD3_MODE=3 -DD3_KG=8 $< -o $@
endif
ifeq ($(SPX_TP4)$(CB_DECODE_KNOBS),11)
CB_BINS += $(BUILD)/k_cb_moe_dn_mxfp4_persist_1280.bin $(BUILD)/k_cb_moe_dn_mxfp4_persist_1536.bin $(BUILD)/k_cb_moe_dn_mxfp4_persist_2560.bin
$(BUILD)/k_cb_moe_dn_mxfp4_persist_1280.bin: kernels/k_cb_moe_dn_mxfp4_persist.asm muse_batch_consts.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DPERSIST_WGS=1280 $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@
$(BUILD)/k_cb_moe_dn_mxfp4_persist_1536.bin: kernels/k_cb_moe_dn_mxfp4_persist.asm muse_batch_consts.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DPERSIST_WGS=1536 $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@
$(BUILD)/k_cb_moe_dn_mxfp4_persist_2560.bin: kernels/k_cb_moe_dn_mxfp4_persist.asm muse_batch_consts.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DPERSIST_WGS=2560 $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@
endif


.PHONY: all objs top_objs kernels test-preempt test-desc-vram-bt clean

all: objs kernels

objs: top_objs $(MUSE_OBJS)

top_objs:
	$(MAKE) -C $(TOP_SERVE) SPX_TP4=$(SPX_TP4) http_epoll.o paged_kv.o radix_tree.o scheduler.o

kernels: $(P45_BINS) $(CB_BINS)

$(BUILD):
	mkdir -p $@

muse_serve_816b.o: muse_serve_816b.asm muse_batch_consts.inc $(TOP_SERVE)/serving_consts.inc $(TOP_SERVE)/scheduler_consts.inc ../muse_consts.inc $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc $(ROOT)/tools/prof/plasm_prof.inc
	$(NASM) $(NASM_INC) $(NASMFLAGS) $< -o $@

muse_batch_816b.o: muse_batch_816b.asm muse_batch_consts.inc cb_desc_vram_fwd.inc cb_kv_layout.inc $(TOP_SERVE)/serving_consts.inc $(TOP_SERVE)/scheduler_consts.inc ../muse_consts.inc ../dflash2/dflash2_consts.inc $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc $(ROOT)/tools/prof/plasm_prof.inc
	$(NASM) $(NASM_INC) $(NASMFLAGS) $< -o $@

muse_prefill_chunked.o: muse_prefill_chunked.asm ../muse_consts.inc ../dflash2/dflash2_consts.inc $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc
	$(NASM) $(NASM_INC) $(NASMFLAGS) $< -o $@

atom_v16_bridge.o: atom_v16_bridge.c atom_v16_bridge.h
	$(CC) -O2 -std=c11 -ffreestanding -fno-builtin -fno-strict-aliasing -fno-tree-loop-distribute-patterns -fno-tree-vectorize -fno-tree-slp-vectorize -mstackrealign -mincoming-stack-boundary=3 -fno-stack-protector -mno-red-zone -fno-pic -fno-pie -Wall -Wextra -Werror -c $< -o $@

$(BUILD)/k_prefill_%.bin: kernels/k_prefill_%.asm muse_batch_consts.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_paged_kv_scatter_bf16.bin: kernels/k_paged_kv_scatter_bf16.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_gqa_paged_wmma_bf16.bin: kernels/k_gqa_paged_wmma_bf16.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_gqa_paged_wmma_bf16_sp16.bin: kernels/k_gqa_paged_wmma_bf16.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DSPLITS=16 $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_gqa_chunked_prefill_wmma_bf16.bin: kernels/k_gqa_chunked_prefill_wmma_bf16.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_gqa_mixed_batch_wmma_bf16.bin: kernels/k_gqa_mixed_batch_wmma_bf16.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_lmhead_reduce_softcap_argmax_fsm.bin: kernels/k_lmhead_reduce_softcap_argmax_fsm.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_cb_df_top1_fp8.bin: kernels/k_cb_gemm_fp8_m64_n128_tdm.asm kernels/df_top1_epilogue.inc kernels/df_top1.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DDF_TOP1 $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_cb_df_top1_reduce.bin: kernels/k_cb_df_top1_reduce.asm kernels/df_top1_reduce.inc kernels/df_top1.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_cb_gemm_fp8_m16_tdm.bin: kernels/k_cb_gemm_fp8_m64_n64_tdm.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DFP8_MSUB=1 -DFP8_APF $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_cb_gemm_fp8_m32_tdm.bin: kernels/k_cb_gemm_fp8_m64_n64_tdm.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DFP8_MSUB=2 -DFP8_APF $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_cb_gemm_fp8_m64_sa_tdm.bin: kernels/k_cb_gemm_fp8_m64_n64_tdm.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DFP8_SA=1 $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_cb_gqa_extend_pk4_fp8.bin: kernels/k_cb_gqa_extend_fp8.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DP7X_NO_K64 -DP7X_LPT -DP7X_DAP $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_cb_gqa_extend_t2_fp8.bin: kernels/k_cb_gqa_extend_fp8.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DP7X_NO_K64 -DP7X_T=2 -DP7X_LPT -DP7X_DAP $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_cb_gqa_mixed_splitkv_fp8_swadirect.bin: kernels/k_cb_gqa_mixed_splitkv_fp8_swadirect.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_gqa_mixed_splitkv_fp8_swa9_core.bin: kernels/k_cb_gqa_mixed_splitkv_fp8_swa9_core.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_gqa_mixed_splitkv_fp8_swa9_tr.bin: kernels/k_cb_gqa_mixed_splitkv_fp8_swa9_tr.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_gqa_mixed_splitkv_fp8_swa9_zero.bin: kernels/k_cb_gqa_mixed_splitkv_fp8_swa9_zero.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_lamp_ar1hop_attn_tail_4wg_tp4_burst.bin: kernels/k_cb_lamp_ar1hop_attn_tail_4wg_tp4_burst.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_lamp_ar1hop_attn_tail_4wg_tp4_burst_min.bin: kernels/k_cb_lamp_ar1hop_attn_tail_4wg_tp4_burst_min.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_lamp_ag_postffn_tail_4wg_tp4_min.bin: kernels/k_cb_lamp_ag_postffn_tail_4wg_tp4_min.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_moe_norm_scatter_ar1hop_4k_bf16_min.bin: kernels/k_cb_moe_norm_scatter_ar1hop_4k_bf16_min.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_split_ag_preexp_norm_q4_tp4_min.bin: kernels/k_cb_split_ag_preexp_norm_q4_tp4_min.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_moe_gu_mxfp4_persist_tk512.bin: kernels/k_cb_moe_gu_mxfp4_persist_tk.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DSTAGES=2 -DTILE_K=512 -DSCALE_MODE=3 -DFE_OPT=1 $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_moe_dn_mxfp4_persist_tk512.bin: kernels/k_cb_moe_dn_mxfp4_persist_tk.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DSTAGES=2 -DTILE_K=512 -DSCALE_MODE=2 -DFE_OPT=1 $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_df_gqa_128_wmma_splitkv_df9_keep.bin: kernels/k_cb_df_gqa_128_wmma_splitkv_df9_keep.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_df_dyn_conv_res_rmsnorm_fp8_dyn9_lean.bin: kernels/k_cb_df_dyn_conv_res_rmsnorm_fp8_dyn9_lean.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_moe_gu_v11_cut1_epi.bin: kernels/k_cb_moe_gu_mxfp4_persist_tk_v10.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DSTAGES=2 -DTILE_K=512 -DSCALE_MODE=3 -DFE_OPT=1 -DCUT1_EPI=1 -DCUT2_HOIST=0 $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_moe_gu_v11_cut2_hoist.bin: kernels/k_cb_moe_gu_mxfp4_persist_tk_v10.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DSTAGES=2 -DTILE_K=512 -DSCALE_MODE=3 -DFE_OPT=1 -DCUT1_EPI=0 -DCUT2_HOIST=1 $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_moe_gu_v11_cut12_both.bin: kernels/k_cb_moe_gu_mxfp4_persist_tk_v10.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DSTAGES=2 -DTILE_K=512 -DSCALE_MODE=3 -DFE_OPT=1 -DCUT1_EPI=1 -DCUT2_HOIST=1 $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_moe_dn_v11_cut3a_wspad.bin: kernels/k_cb_moe_dn_mxfp4_persist_v10.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DSTAGES=2 -DTILE_K=512 -DSCALE_MODE=2 -DWS_PAD=1 -DPERSIST_WGS=1024 -DFE_OPT=1 -DEP_FAST=1 -DHOIST_TDM=1 -DUSE_ADD64=1 $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_moe_dn_v11_cut3b_vgpr_sc.bin: kernels/k_cb_moe_dn_mxfp4_persist_v10.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DSTAGES=2 -DTILE_K=512 -DSCALE_MODE=3 -DWS_PAD=0 -DPERSIST_WGS=1024 -DFE_OPT=1 -DEP_FAST=1 -DHOIST_TDM=1 -DUSE_ADD64=1 $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_moe_dn_v11_cut4_only_1280.bin: kernels/k_cb_moe_dn_mxfp4_persist_v10.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DSTAGES=2 -DTILE_K=512 -DSCALE_MODE=2 -DWS_PAD=0 -DPERSIST_WGS=1280 -DFE_OPT=1 -DEP_FAST=0 -DHOIST_TDM=0 -DUSE_ADD64=0 $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_moe_dn_v11_cut34_both_1280.bin: kernels/k_cb_moe_dn_mxfp4_persist_v10.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DSTAGES=2 -DTILE_K=512 -DSCALE_MODE=3 -DWS_PAD=0 -DPERSIST_WGS=1280 -DFE_OPT=1 -DEP_FAST=1 -DHOIST_TDM=1 -DUSE_ADD64=1 $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_gemm_fp8_m16_n64_ab_sk_gem9_pk.bin: kernels/k_cb_gemm_fp8_m16_n64_ab_sk_gem9_pk.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_gemm_fp8_m16_n64_ab_sk_gem9_fastpk.bin: kernels/k_cb_gemm_fp8_m16_n64_ab_sk_gem9_fastpk.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_gemm_fp8_m16_n64_ab_sk_gem9_mask.bin: kernels/k_cb_gemm_fp8_m16_n64_ab_sk_gem9_mask.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_gemm_fp8_m16_n64_ab_sk_gem9_fast.bin: kernels/k_cb_gemm_fp8_m16_n64_ab_sk_gem9_fast.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_cb_gemm_fp8_m16_n64_ab_sk_epi_fast.bin: kernels/k_cb_gemm_fp8_m16_n64_ab_sk_epi_fast.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

# TP8 loads the original filenames directly. TP4 selects separate variants at runtime.
ifneq ($(SPX_TP4),1)
$(BUILD)/k_cb_df_gqa_128_wmma_splitkv.bin: kernels/k_cb_df_gqa_128_wmma_splitkv_df9_keep.asm muse_batch_consts.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_cb_df_dyn_conv_res_rmsnorm_fp8.bin: kernels/k_cb_df_dyn_conv_res_rmsnorm_fp8_dyn9_lean.asm muse_batch_consts.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_cb_gqa_mixed_splitkv_fp8.bin: kernels/k_cb_gqa_mixed_splitkv_fp8_swa9_tr.asm muse_batch_consts.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

endif

$(BUILD)/k_cb_%.bin: kernels/k_cb_%.asm muse_batch_consts.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v14_ck78_recv_1wg.bin: kernels/k_v14_ck78_recv_1wg.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v14_ck79_1wg_no_ssq.bin: kernels/k_v14_ck79_1wg_no_ssq.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v14_ck79_recv_1wg.bin: kernels/k_v14_ck79_recv_1wg.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v14_d3_o_push_n64.bin: kernels/k_v14_d3_o_push_n64.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v14_d3_post_push_n64.bin: kernels/k_v14_d3_post_push_n64.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v14_d4_moe_gu_bf16_persist.bin: kernels/k_v14_d4_moe_gu_bf16_persist.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@

$(BUILD)/k_v14_d4_moe_dn_bf16_persist.bin: kernels/k_v14_d4_moe_dn_bf16_persist.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@

$(BUILD)/k_v14_e1_gu_dedup_sc.bin: kernels/k_cb_moe_gu_e1.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DDEDUP_SC=1 -DTDM3=0 -DDSWAIT=0 -DHOIST_PROLOGUE=0 $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v14_e1_gu_tdm3.bin: kernels/k_cb_moe_gu_e1.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DDEDUP_SC=0 -DTDM3=1 -DDSWAIT=0 -DHOIST_PROLOGUE=0 $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v14_e1_gu_dswait.bin: kernels/k_cb_moe_gu_e1.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DDEDUP_SC=0 -DTDM3=0 -DDSWAIT=1 -DHOIST_PROLOGUE=0 $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v14_e1_gu_all.bin: kernels/k_cb_moe_gu_e1.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DDEDUP_SC=1 -DTDM3=1 -DDSWAIT=1 -DHOIST_PROLOGUE=1 $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v14_e1_dn_bank.bin: kernels/k_cb_moe_dn_e1.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DBANK_OPT=1 -DDSWAIT=0 -DHOIST_TDM=0 -DUSE_ADD64=0 -DEP_FAST=0 $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v14_e1_dn_vgpr_sc.bin: kernels/k_cb_moe_dn_e1.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DBANK_OPT=2 -DDSWAIT=0 -DHOIST_TDM=0 -DUSE_ADD64=0 -DEP_FAST=0 $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v14_e1_dn_tdm3_ds.bin: kernels/k_cb_moe_dn_e1.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DBANK_OPT=0 -DDSWAIT=1 -DHOIST_TDM=1 -DUSE_ADD64=1 -DEP_FAST=0 $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v14_e1_dn_all.bin: kernels/k_cb_moe_dn_e1.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DBANK_OPT=1 -DDSWAIT=1 -DHOIST_TDM=1 -DUSE_ADD64=1 -DEP_FAST=1 $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v14_e1_dn_all_vgpr.bin: kernels/k_cb_moe_dn_e1.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DBANK_OPT=2 -DDSWAIT=1 -DHOIST_TDM=1 -DUSE_ADD64=1 -DEP_FAST=1 $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v15_d1_ck77_batched.bin: kernels/k_v15_d1_ck77_batched.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@

$(BUILD)/k_v15_d1_df_rope_ring_batched.bin: kernels/k_v15_d1_df_rope_ring_batched.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@

$(BUILD)/k_v15_qkv_wide.bin: kernels/d3.asm kernels/d3_out.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -Ikernels/ -DD3_MODE=1 -DD3_WIDE=1 $< -o $@

$(BUILD)/k_v15_static_gate_init.bin: kernels/k_v15_static_gate_init.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@

$(BUILD)/k_v15_ck78_4wg_sg.bin: kernels/k_v15_ck78_4wg_sg.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DINT_PACK=0 $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v15_ck78_4wg_sg_pk.bin: kernels/k_v15_ck78_4wg_sg.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DINT_PACK=1 $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v15_ck79_4wg_sg.bin: kernels/k_v15_ck79_4wg_sg.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DINT_PACK=0 $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v15_ck79_4wg_sg_pk.bin: kernels/k_v15_ck79_4wg_sg.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DINT_PACK=1 $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v16_ck80_combo.bin: kernels/k_v16_ck80_combo.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@

$(BUILD)/pa_fp8_pertensorFp8_gqa8_blk256_hm_1tg_8w_qlen8_msk1_ps.co: kernels/pa_fp8_asm/k_pa_fp8_pertensorFp8_gqa8_blk256_hm_1tg_8w_qlen8_msk1_ps.asm | $(BUILD)
	$(NASM) -f bin -Wall -Werror -w-unknown-warning $< -o $@

$(BUILD)/pa_fp8_pertensorFp8_gqa8_blk256_hm_2tg_8w_qlen8_msk1_swa.co: kernels/pa_fp8_asm/k_pa_fp8_pertensorFp8_gqa8_blk256_hm_2tg_8w_qlen8_msk1_swa.asm | $(BUILD)
	$(NASM) -f bin -Wall -Werror -w-unknown-warning $< -o $@

$(BUILD)/pa_fp8_pertensorFp8_gqa8_blk256_hm_1tg_8w_qlen8_msk1_swa.co: kernels/pa_fp8_asm/k_pa_fp8_pertensorFp8_gqa8_blk256_hm_1tg_8w_qlen8_msk1_swa.asm | $(BUILD)
	$(NASM) -f bin -Wall -Werror -w-unknown-warning $< -o $@

$(BUILD)/k_v16_qkvg_rope_paged_kv_fp8_atom.bin: kernels/k_v16_qkvg_rope_paged_kv_fp8_atom.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v16_plasm16_to_atom256_repack.bin: kernels/k_v16_plasm16_to_atom256_repack.asm muse_batch_consts.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v16_plasm16_to_atom256_swa_repack.bin: kernels/k_v16_plasm16_to_atom256_swa_repack.asm muse_batch_consts.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v16_check_16l_gtt.bin: kernels/k_v16_check_16l_gtt.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_v16_d3_qkvg_wide_kvwrite_atom.bin: kernels/k_v16_d3_qkvg_wide_kvwrite_atom.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@

$(BUILD)/k_cb_lamp_ag_postffn_tail_4wg_sg_pk_tap_tp4.bin: kernels/k_cb_lamp_ag_postffn_tail_4wg_sg_pk_tap_tp4.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DINT_PACK=1 $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

$(BUILD)/k_v18_qkvg_wide_kvwrite_qwrap.bin: kernels/k_v18_qkvg_wide_kvwrite_qwrap.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@

$(BUILD)/k_v18_qkvg_wide_kvwrite_qgate.bin: kernels/k_v18_qkvg_wide_kvwrite_qgate.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@

$(BUILD)/k_v18_e1_dn_tdm3_ds_1152.bin: kernels/k_cb_moe_dn_e1.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DBANK_OPT=0 -DDSWAIT=1 -DHOIST_TDM=1 -DUSE_ADD64=1 -DEP_FAST=0 -DPERSIST_WGS=1152 $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_cb_router_bucket_ring1_m8_tp4.bin: kernels/k_cb_router_bucket_ring1_m8_tp4.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(((len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()' $@.raw $@

test-preempt: top_objs
	$(NASM) $(NASM_INC) $(NASMFLAGS) -DMUSE_SERVE_TEST_EXPORTS muse_serve_816b.asm -o muse_serve_816b_test.o
	cc -O2 -no-pie -Wall -Wextra -Werror -std=c11 $(EXTRA_NASM) test_muse_serve_preempt.c muse_serve_816b_test.o $(TOP_SERVE)/scheduler.o $(TOP_SERVE)/radix_tree.o $(TOP_SERVE)/paged_kv.o -o test_muse_serve_preempt
	./test_muse_serve_preempt

test-desc-vram-bt: test_desc_vram_bt.c test_desc_vram_bt_asm.asm cb_desc_vram_fwd.inc muse_batch_consts.inc $(TOP_SERVE)/scheduler_consts.inc $(TOP_SERVE)/serving_consts.inc
	$(NASM) $(NASM_INC) $(NASMFLAGS) test_desc_vram_bt_asm.asm -o test_desc_vram_bt_asm.o
	cc -O2 -no-pie -Wall -Wextra -Werror -std=c11 test_desc_vram_bt.c test_desc_vram_bt_asm.o -o test_desc_vram_bt
	./test_desc_vram_bt

clean:
	rm -f $(MUSE_OBJS) muse_serve_816b_test.o test_muse_serve_preempt test_desc_vram_bt_asm.o test_desc_vram_bt
	rm -rf $(BUILD)

$(BUILD)/k_cb_moe_bucket_fast_gf.bin: kernels/k_cb_moe_bucket_fast.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DGFOLD $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_cb_lamp_ag_preexp_norm_q4_gf.bin: kernels/k_cb_lamp_ag_preexp_norm_q4.asm kernels/lamp_dbg.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DGFOLD $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_cb_lamp_gate_tables_bf16.bin: kernels/k_cb_lamp_gate_tables_bf16.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_cb_lamp_ag_attn_tail_bf16_ac.bin: kernels/k_cb_lamp_ag_attn_tail_bf16_ac.asm kernels/lamp_dbg.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DGATE_TAB -DFAST_POLL $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_cb_lamp_ag_postffn_tail_bf16_ac.bin: kernels/k_cb_lamp_ag_postffn_tail_bf16_ac.asm kernels/lamp_dbg.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DGATE_TAB -DFAST_POLL $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_cb_lamp_ag_attn_tail_bf16_pf_ac.bin: kernels/k_cb_lamp_ag_attn_tail_bf16_pf_ac.asm kernels/lamp_dbg.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DGATE_TAB -DFAST_POLL $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_cb_lamp_ag_postffn_tail_bf16_pf_ac.bin: kernels/k_cb_lamp_ag_postffn_tail_bf16_pf_ac.asm kernels/lamp_dbg.inc | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DGATE_TAB -DFAST_POLL $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/k_cb_df_gqa_128_wmma_splitkv_v3_d.bin: kernels/k_cb_df_gqa_128_wmma_splitkv.asm | $(BUILD)
	$(NASM) $(NASM_INC) $(KFLAGS) -DDF_RNE_PACK $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@
