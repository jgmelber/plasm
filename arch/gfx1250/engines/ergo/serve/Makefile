# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1250/engines/ergo/serve/Makefile
# Ergo TP4/EP4 serving engine (fork of the Muse Spark TP4 continuous-batching engine).
#
#   make -C arch/gfx1250/engines/ergo/serve          # build/ergo_serve_kfd + every kernel .bin
#   make -C arch/gfx1250/engines/ergo/serve verify   # amdgpu.py verify of every kernel + static ELF check
#   make -C arch/gfx1250/engines/ergo/serve check-kernels   # list kernels the engine loads that are missing
#   make ... MOE_TEP4=0      # A4W4 serve MoE kernels + raw expert weights (default 1: tep4 A8W4, MOE_TEP4.md)
#
# Everything is built into build/ (the engine loads kernels from the directory of
# the executable by default, or --kern-dir). Muse objects are never touched: the
# serving core (http_epoll, paged_kv, radix_tree, scheduler) is reassembled here
# from serving/*.asm with -DMS_SPX_TP4 -DKV_SWA_WINDOW_DEFAULT=512, so Muse's own
# serving/*.o (window 2048) cannot leak in (the stale scheduler.o pitfall).
ROOT      := ../../../../..
ENG       := $(ROOT)/arch/gfx1250/engines
MUSE      := $(ENG)/muse_spark
ERGO      := $(ENG)/ergo
TOP_SERVE := $(ROOT)/serving
BUILD     := build
NASM      ?= nasm
OBJDUMP   ?= /opt/rocm/llvm/bin/llvm-objdump
ARCH      ?= gfx1250
SWA_WINDOW ?= 512
# 1: routed experts on the tep4 A8W4 GEMMs (MXFP8 activations, preshuffled weights; MOE_TEP4.md)
MOE_TEP4  ?= 1

NASM_INC  := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx1250/runtime/ -I$(ROOT)/tools/prof/ -I$(TOP_SERVE)/
DEFS      := -DMS_SPX_TP4 -DKV_SWA_WINDOW_DEFAULT=$(SWA_WINDOW) -DCB_H1 $(EXTRA_DEFS)
ifeq ($(MOE_TEP4),1)
DEFS      += -DERGO_MOE_TEP4
endif
# Token-parallel shared expert (whole shared weights on every GPU, +14 GB a GPU) from SHTP_MIN_M rows up;
# SHARED_TOKPAR=0 builds without it (TP4 shared expert only). --shtp-min-m <M> overrides at run time (0 = off).
SHARED_TOKPAR ?= 1
SHTP_MIN_M    ?= 192
ifeq ($(SHARED_TOKPAR),1)
DEFS      += -DERGO_SHARED_TOKPAR -DERGO_SHTP_MIN_M=$(SHTP_MIN_M)
endif
OBJFLAGS  := -f elf64 -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs
# Fork includes first (ergo/serve, then ergo/ for ergo_consts.inc), then Muse serving.
ENG_INC   := -I./ -I$(ERGO)/ $(NASM_INC)
KFLAGS    := -f bin -Wall -Werror -w-unknown-warning -I$(ROOT)/toolchain/isa/
# Every NASM rule writes <target>.d (all %include / incbin files), so an .inc change rebuilds its users.
# Rules also depend on this Makefile, which carries the build defines.
DEPF       = -MD $@.d -MT $@ -MP

# --- Kernels the engine loads (ergo_batch.asm cb_kname_tbl + main) ---
MUSE_SERVING_KERNELS := \
	k_cb_gemm_bf16_m32_n128_tdm \
	k_cb_gemm_bf16_m64_n128_tdm \
	k_cb_gemm_bf16_m64_n64_tdm \
	k_cb_gemm_bf16_m64_n64_ab \
	k_cb_gemm_bf16_m16_n64_ab \
	k_cb_gemm_bf16_m16_n64_ab_sk \
	k_cb_reduce_splitk \
	k_cb_lamp_push_rs_bf16 \
	k_cb_lamp_rs_push_ag_bf16 \
	k_cb_lamp_ag_8k_f32 \
	k_cb_lamp_bcast8k_bf16 \
	k_cb_lamp_ar1hop_8k_f32 \
	k_cb_lamp_ar1hop_8k_f32_fused_tp4 \
	k_cb_moe_bucket_fast \
	k_cb_embed_lookup
MUSE_KERNELS := \
	k_gemm_bf16_wmma_n128_tdm \
	k_f32_to_bf16 \
	k_quant_mxfp4 \
	k_lmhead_softcap_argmax
ERGO_REF_KERNELS := \
	k_ergo_rmsnorm \
	k_ergo_relu2 \
	k_ergo_router \
	k_ergo_init_res_coeff
ENGINE_KERNELS := \
	k_cb_ergo_blend_norm_rows \
	k_cb_ergo_norm_accum_rows \
	k_cb_ergo_norm_add_bf16_rows \
	k_cb_ergo_embed_gather_f32 \
	k_cb_ergo_zero_b128 \
	k_cb_ergo_moe_norm_scatter_bf16 \
	k_cb_ergo_tstamp
# Ergo kernel variants owned by the kernel/sampling agents (ergo/serve/kernels/*.asm):
# every .asm there is built; the ones the engine requires are listed for check-kernels.
AGENT_KERNELS_REQUIRED := \
	k_cb_moe_fused_m64_ergo \
	k_cb_moe_fused_m64_c4_ergo \
	k_cb_attn_bf16kvw_q16_ergo \
	k_cb_attn_bf16kvw_q8_ergo \
	k_cb_quant_mxfp8_bf16_ergo \
	k_cb_moe_bucket_m32_ergo \
	k_cb_ergo_moe_norm_scatter_y16_ergo \
	k_cb_qkv_rope_paged_kv_fp8_ergo \
	k_cb_gqa_mixed_splitkv_fp8_ergo \
	k_cb_gqa_splitkv_merge_bf16_ergo \
	k_cb_gqa_pairv_fp8_ergo \
	k_cb_gqa_verify_fp8_ergo \
	k_cb_gqa_decodev_fp8_ergo \
	k_cb_moe_up_relu2_mxfp4_persist_tk512_ergo \
	k_cb_moe_dn_mxfp4_persist_tk512_ergo \
	k_cb_lamp_ar2_fused_tp4_ergo \
	k_cb_ar_tail_tp4_ergo \
	k_cb_ar1w_tail_tp4_ergo \
	k_cb_router_fused_ergo \
	k_cb_router_big_ergo \
	k_cb_moe_scat_shadd_ergo \
	$(foreach n,01 02 03 04 05 06 07 08 09 10 11 12 13 14,k_cb_qkv_fused_r$(n)_ergo) \
	k_cb_attn_swa_fused_p4_ergo k_cb_attn_swa_fused_p6_ergo \
	k_cb_attn_swa_w16_ergo k_cb_attn_swa_w32_ergo \
	$(foreach n,128 160 192 224,k_cb_qkv_tiles_m$(n)_s6_ergo) $(foreach n,128 160 192 224 256,k_cb_qkv_tiles_m$(n)_s3_ergo) \
	k_cb_ar1p_tail_tp4_ergo \
	k_cb_ar2p_tail_tp4_ergo k_cb_scat_opush_ergo \
	k_cb_sh8_up_ergo k_cb_sh8_dn_ergo k_cb_sh8_conv_ergo k_cb_sh16_up_ergo k_cb_sh16_dn_ergo \
	k_cb_attn_gl_bf16_ergo k_cb_attn_gl_merge_ergo
# dense BF16 GEMM images selected by ergo_dense_sel.inc (gluon/dense_import.py): all are loaded
AGENT_KERNELS_REQUIRED += $(patsubst kernels/%.asm,%,$(wildcard kernels/k_cb_dense_*_ergo.asm))
AGENT_KERNELS_REQUIRED += k_cb_qkv_tiles_m288_s3_ergo k_cb_qkv_tiles_m320_s3_ergo $(foreach n,256 288 320 352,k_cb_qkv_tiles_m$(n)_s2_ergo)
AGENT_KERNELS := $(patsubst kernels/%.asm,%,$(wildcard kernels/*.asm))
# tep4 A8W4 expert GEMMs, assembled from ergo/tep4/kernels (Gluon imports, xcnt-fixed; MOE_TEP4.md)
TEP4_KERNELS := \
	ergo_moe_up_m16_n128_k512_b2 \
	ergo_moe_dn_m16_n128_k512_b2 \
	ergo_moe_up_m32_n128_k512_b2 \
	ergo_moe_dn_m32_n128_k512_b2 \
	ergo_moe_up_m64_n256_k256_b2_w4m2 \
	ergo_moe_dn_m64_n256_k256_b2_w4m2 \
	ergo_moe_up_m64_n256_k256_v3_agy \
	ergo_moe_dn_m64_n256_k256_v3_agy \
	ergo_moe_up_m16_n128_k512_df \
	ergo_moe_dn_m16_n128_k512_df \
	ergo_moe_up_m32_n256_k256_df \
	ergo_moe_dn_m32_n256_k256_df \
	ergo_moe_up_m64_n256_k256_df \
	ergo_moe_dn_m64_n256_k256_df \
	ergo_dense_lmhead

# BM 64 / 128 bucket images: k_cb_moe_bucket_m32_ergo.asm with BM_LOG2 6 / 7 (prefill tiles for the tep4 GEMMs)
BUCKET_BM_KERNELS := k_cb_moe_bucket_m64_ergo k_cb_moe_bucket_m128_ergo
# k_cb_ar_tail_tp4_ergo.asm with AR_NORM: all-reduce + output RMSNorm only (shared expert, small steps)
AR_NORM_KERNEL := k_cb_ar_norm_tp4_ergo k_cb_ar1w_norm_tp4_ergo
# k_cb_lmhead_m48_ergo.asm with BM 96
LM_M96_KERNEL := k_cb_lmhead_m96_ergo
# One-hop all-reduce whose partials the producer pushes: the o_proj GEMMs of site WO built with k_cb_dense_push.inc, and
# k_cb_ar1p_tail_tp4_ergo.asm with SCAT (the expert scatter fused in)
WO_PUSH_SRC := \
	k_cb_dense_wo_e0_m16_n128_k64_b4_w4_s4_wn2_ergo \
	k_cb_dense_wo_e0_m32_n128_k64_b6_w4_s2_wn2_ergo \
	k_cb_dense_wo_e0_m64_n64_k64_b6_w4_s2_wn2_ergo \
	k_cb_dense_wo_e0_m64_n128_k64_b6_w4_s1_ergo
AR_PUSH_KERNELS := $(patsubst %,%_push,$(WO_PUSH_SRC)) k_cb_scat_ar1p_tail_tp4_ergo k_cb_ar1p_norm_tp4_ergo
# Two-hop all-reduce whose first hop the producer does (k_cb_ar2p_tail_tp4_ergo): o_proj GEMMs built with k_cb_dense_opush.inc
WO_OPUSH_SRC := \
	k_cb_dense_wo_e0_m64_n128_k64_b6_w4_s1_ergo \
	k_cb_dense_wo_e0_m128_n128_k64_b6_w4_s1_ergo \
	k_cb_dense_wo_e0_m128_n128_k64_b4_w4_s1_ergo
AR_PUSH_KERNELS += $(patsubst %,%_opush,$(WO_OPUSH_SRC))
ALL_KERNELS := $(MUSE_SERVING_KERNELS) $(MUSE_KERNELS) $(ERGO_REF_KERNELS) $(ENGINE_KERNELS) $(AGENT_KERNELS) $(TEP4_KERNELS) $(BUCKET_BM_KERNELS) $(AR_NORM_KERNEL) $(LM_M96_KERNEL) $(AR_PUSH_KERNELS)
KERNEL_BINS := $(patsubst %,$(BUILD)/%.bin,$(ALL_KERNELS))
REQUIRED_BINS := $(patsubst %,$(BUILD)/%.bin,$(MUSE_SERVING_KERNELS) $(MUSE_KERNELS) $(ERGO_REF_KERNELS) $(ENGINE_KERNELS) $(AGENT_KERNELS_REQUIRED) $(TEP4_KERNELS) k_cb_moe_bucket_m64_ergo $(AR_NORM_KERNEL) $(AR_PUSH_KERNELS))

# --- Host objects ---
SERVE_CORE_OBJS := $(BUILD)/http_epoll.o $(BUILD)/paged_kv.o $(BUILD)/radix_tree.o $(BUILD)/scheduler.o
# Extra host sources other agents add here (e.g. ergo_sample_host.asm) are linked automatically.
# ergo_kv_tier.asm (host-DRAM KV tier, unreviewed 12-21 agent work) targets a radix_tier_* API that main's host
# KV offload tier (#109) replaced; not built until it is ported (see KV_TIER.md).
EXTRA_SRCS := $(filter-out ergo_batch.asm ergo_serve.asm ergo_serve_main.asm ergo_kv_tier.asm,$(wildcard *.asm))
EXTRA_OBJS := $(patsubst %.asm,$(BUILD)/%.o,$(EXTRA_SRCS))
# DSpark drafter (dspark/, DSPARK.md): runner + loader objects; its 9 kernel images are installed into $(BUILD)/.
DSPARK_OBJS := dspark/$(BUILD)/dspark_runner.o dspark/$(BUILD)/safetensors_dspark.o
ENGINE_OBJS := $(BUILD)/ergo_serve_main.o $(BUILD)/ergo_batch.o $(BUILD)/ergo_serve.o $(EXTRA_OBJS) \
	$(BUILD)/safetensors_ergo.o $(BUILD)/kfd_mgpu.o $(SERVE_CORE_OBJS) $(DSPARK_OBJS)
FORK_INCS := ergo_batch_consts.inc ergo_serve_consts.inc $(ERGO)/ergo_consts.inc $(wildcard *.inc) \
	$(patsubst %,$(ERGO)/tep4/kernels/%.inc,$(TEP4_KERNELS)) \
	$(TOP_SERVE)/serving_consts.inc $(TOP_SERVE)/scheduler_consts.inc $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc

.PHONY: all kernels check-kernels verify clean

all: kernels dspark $(BUILD)/ergo_serve_kfd check-kernels

# The drafter's own Makefile builds its objects and kernels; install copies the images into build/.
.PHONY: dspark
dspark: | $(BUILD)
	$(MAKE) -C dspark all install NASM=$(NASM)
$(DSPARK_OBJS): dspark

kernels: $(KERNEL_BINS)

$(BUILD):
	mkdir -p $@

# Kernels -------------------------------------------------------------------
$(BUILD)/k_cb_ergo_%.bin: engine_kernels/k_cb_ergo_%.asm Makefile | $(BUILD)
	$(NASM) $(DEPF) $(KFLAGS) $< -o $@

$(BUILD)/k_ergo_%.bin: $(ERGO)/kernels/k_ergo_%.asm Makefile | $(BUILD)
	$(NASM) $(DEPF) $(KFLAGS) $< -o $@

$(patsubst %,$(BUILD)/%.bin,$(AGENT_KERNELS)): $(BUILD)/%.bin: kernels/%.asm Makefile | $(BUILD)
	$(NASM) $(DEPF) $(KFLAGS) -Ikernels/ -I./ $(DEFS) $< -o $@

# Muse serving kernels: TP4 variants (k_cb_moe_bucket_fast has a TP4 64-WG path)
$(patsubst %,$(BUILD)/%.bin,$(MUSE_SERVING_KERNELS)): $(BUILD)/%.bin: $(MUSE)/serving/kernels/%.asm Makefile | $(BUILD)
	$(NASM) $(DEPF) $(KFLAGS) -I$(MUSE)/serving/ -I$(MUSE)/serving/kernels/ -DMS_SPX_TP4 $< -o $@

$(patsubst %,$(BUILD)/%.bin,$(MUSE_KERNELS)): $(BUILD)/%.bin: $(MUSE)/kernels/%.asm Makefile | $(BUILD)
	$(NASM) $(DEPF) $(NASM_INC) $(KFLAGS) $< -o $@

# tep4 images: the same flags as ergo/tep4/Makefile (byte-identical to tep4/build/*.bin)
$(patsubst %,$(BUILD)/%.bin,$(TEP4_KERNELS)): $(BUILD)/%.bin: $(ERGO)/tep4/kernels/%.asm $(ROOT)/toolchain/isa/gfx1250_ext.inc | $(BUILD)
	$(NASM) -I$(ROOT)/toolchain/isa/ -Wall -Werror -f bin $< -o $@

$(BUILD)/k_cb_moe_bucket_m64_ergo.bin: kernels/k_cb_moe_bucket_m32_ergo.asm Makefile | $(BUILD)
	$(NASM) $(DEPF) $(KFLAGS) -Ikernels/ -I./ $(DEFS) -DBM_LOG2=6 $< -o $@
$(BUILD)/k_cb_moe_bucket_m128_ergo.bin: kernels/k_cb_moe_bucket_m32_ergo.asm Makefile | $(BUILD)
	$(NASM) $(DEPF) $(KFLAGS) -Ikernels/ -I./ $(DEFS) -DBM_LOG2=7 $< -o $@

$(BUILD)/k_cb_ar_norm_tp4_ergo.bin: kernels/k_cb_ar_tail_tp4_ergo.asm Makefile | $(BUILD)
	$(NASM) $(DEPF) $(KFLAGS) -Ikernels/ -I./ $(DEFS) -DAR_NORM $< -o $@
$(BUILD)/k_cb_ar1w_norm_tp4_ergo.bin: kernels/k_cb_ar1w_tail_tp4_ergo.asm Makefile | $(BUILD)
	$(NASM) $(DEPF) $(KFLAGS) -Ikernels/ -I./ $(DEFS) -DAR_NORM $< -o $@
$(BUILD)/k_cb_lmhead_m96_ergo.bin: kernels/k_cb_lmhead_m48_ergo.asm Makefile | $(BUILD)
	$(NASM) $(DEPF) $(KFLAGS) -Ikernels/ -I./ $(DEFS) -DBM=96 $< -o $@

$(patsubst %,$(BUILD)/%_push.bin,$(WO_PUSH_SRC)): $(BUILD)/%_push.bin: kernels/%.asm kernels/k_cb_dense_push.inc Makefile | $(BUILD)
	$(NASM) $(DEPF) $(KFLAGS) -Ikernels/ -I./ $(DEFS) -p kernels/k_cb_dense_push.inc $< -o $@
$(patsubst %,$(BUILD)/%_opush.bin,$(WO_OPUSH_SRC)): $(BUILD)/%_opush.bin: kernels/%.asm kernels/k_cb_dense_opush.inc Makefile | $(BUILD)
	$(NASM) $(DEPF) $(KFLAGS) -Ikernels/ -I./ $(DEFS) -p kernels/k_cb_dense_opush.inc $< -o $@
$(BUILD)/k_cb_scat_ar1p_tail_tp4_ergo.bin: kernels/k_cb_ar1p_tail_tp4_ergo.asm Makefile | $(BUILD)
	$(NASM) $(DEPF) $(KFLAGS) -Ikernels/ -I./ $(DEFS) -DSCAT $< -o $@
$(BUILD)/k_cb_ar1p_norm_tp4_ergo.bin: kernels/k_cb_ar1p_tail_tp4_ergo.asm Makefile | $(BUILD)
	$(NASM) $(DEPF) $(KFLAGS) -Ikernels/ -I./ $(DEFS) -DAR_NORM $< -o $@

check-kernels:
	@missing=0; for b in $(REQUIRED_BINS); do \
		if [ ! -f $$b ]; then echo "MISSING KERNEL (engine init will fail): $$b"; missing=1; fi; \
	done; if [ $$missing = 0 ]; then echo "all $(words $(REQUIRED_BINS)) engine kernels present in $(BUILD)/"; fi

# Host objects --------------------------------------------------------------
$(BUILD)/ergo_batch.o: ergo_batch.asm $(FORK_INCS) Makefile | $(BUILD)
	$(NASM) $(DEPF) $(ENG_INC) $(OBJFLAGS) $(DEFS) $< -o $@

$(BUILD)/ergo_serve.o: ergo_serve.asm $(FORK_INCS) Makefile | $(BUILD)
	$(NASM) $(DEPF) $(ENG_INC) $(OBJFLAGS) $(DEFS) $< -o $@

$(BUILD)/ergo_serve_main.o: ergo_serve_main.asm $(FORK_INCS) $(BUILD)/k_ergo_init_res_coeff.bin | $(BUILD)
	$(NASM) $(DEPF) $(ENG_INC) $(OBJFLAGS) $(DEFS) $< -o $@

$(EXTRA_OBJS): $(BUILD)/%.o: %.asm $(FORK_INCS) Makefile | $(BUILD)
	$(NASM) $(DEPF) $(ENG_INC) $(OBJFLAGS) $(DEFS) $< -o $@

$(BUILD)/safetensors_ergo.o: $(ERGO)/safetensors_ergo.asm $(ERGO)/ergo_consts.inc ergo_moe_shuffle.inc $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc Makefile | $(BUILD)
	$(NASM) $(DEPF) $(ENG_INC) $(OBJFLAGS) $(DEFS) $< -o $@

$(BUILD)/kfd_mgpu.o: $(ROOT)/arch/gfx1250/runtime/kfd_mgpu.asm $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc $(ROOT)/tools/prof/plasm_prof.asm $(ROOT)/tools/prof/plasm_prof.inc | $(BUILD)
	$(NASM) $(DEPF) $(NASM_INC) $(OBJFLAGS) $< -o $@

# Serving core rebuilt with the fork's settings (never Muse's serving/*.o)
$(SERVE_CORE_OBJS): $(BUILD)/%.o: $(TOP_SERVE)/%.asm $(TOP_SERVE)/serving_consts.inc $(TOP_SERVE)/scheduler_consts.inc Makefile | $(BUILD)
	$(NASM) $(DEPF) $(NASM_INC) $(OBJFLAGS) $(DEFS) $< -o $@

$(BUILD)/ergo_serve_kfd: $(ENGINE_OBJS)
	ld -static -nostdlib -z noexecstack -o $@ $^
	@! readelf -lW $@ | grep -q INTERP && echo "STATIC_ELF_OK: $@"

verify: kernels $(BUILD)/ergo_serve_kfd
	@for b in $(KERNEL_BINS); do \
		out=$$(python3 $(ROOT)/toolchain/verify/amdgpu.py --arch $(ARCH) --objdump $(OBJDUMP) --skip-desc 256 $$b 2>&1) \
			|| { echo "$$out"; echo "VERIFY FAILED: $$b"; exit 1; }; \
		echo "$$out" | tail -n 1; \
	done
	@python3 $(ROOT)/toolchain/verify/g1250_alu_hazards.py --objdump $(OBJDUMP) $(KERNEL_BINS) \
		&& echo "ALU HAZARDS OK: $(words $(KERNEL_BINS)) images" \
		|| { echo "ALU HAZARDS FOUND (toolchain/verify/g1250_alu_hazards.py)"; exit 1; }
	! readelf -lW $(BUILD)/ergo_serve_kfd | grep -q INTERP
	readelf -lW $(BUILD)/ergo_serve_kfd | grep GNU_STACK

clean:
	rm -rf $(BUILD)

-include $(wildcard $(BUILD)/*.d)

# The monokernel's images (--mono, ergo_mono.inc; generator kernels/gen/mono) are built by the wildcard above once they are checked in.
# r01 = whole layer, r01a / r01f = --mono-cut attn / ffn. All optional: a step whose image is missing keeps today's kernels; r01g, if present, serves
# the global layers. make mono-gen writes the sources again (needs llvm-mc; the build does not).
MONO_KERNELS := k_cb_mono_r01_ergo k_cb_mono_r01g_ergo k_cb_mono_r01a_ergo k_cb_mono_r01f_ergo
.PHONY: mono
mono: $(patsubst %,$(BUILD)/%.bin,$(filter $(AGENT_KERNELS),$(MONO_KERNELS)))

.PHONY: mono-gen
mono-gen: | $(BUILD)
	cd kernels/gen && for x in r01:1-14 r01a:1-6 r01f:7-14; do \
		n=k_cb_mono_$${x%%:*}_ergo; python3 -m mono.build --phases $${x#*:} --out ../$$n.asm --bin $(abspath $(BUILD))/$$n.bin || exit 1; done
