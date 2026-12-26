# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1250/engines/ergo/serve/dspark/Makefile -- DSpark drafter for the Ergo TP4 engine.
#
#   make -C arch/gfx1250/engines/ergo/serve/dspark            # objects + kernels into dspark/build
#   make -C arch/gfx1250/engines/ergo/serve/dspark verify     # amdgpu.py on every kernel image, hazard check of k_dsp_attn_*
#   make -C arch/gfx1250/engines/ergo/serve/dspark linkcheck  # links runner + loader against the
#        engine objects (needs `make -C ..` first) using a generated ergo_batch wrapper that adds the
#        `global` lines DSPARK.md asks for; output build/ergo_serve_kfd_dspark_linkcheck
#   make -C arch/gfx1250/engines/ergo/serve/dspark install    # copy the kernel images into ../build
#        (the engine's --kern-dir default) -- run once the engine integration lands
#   make ... DSP_WINDOW=4096                                  # smaller v1 drafter window
#
# Integration into ../Makefile (DSPARK.md step 6):
#   ENGINE_OBJS += dspark/build/dspark_runner.o dspark/build/safetensors_dspark.o
#   dspark/build/%.o: ; $(MAKE) -C dspark all        (and `$(MAKE) -C dspark install` in kernels)
ROOT      := ../../../../../..
ENG       := $(ROOT)/arch/gfx1250/engines
MUSE      := $(ENG)/muse_spark
ERGO      := $(ENG)/ergo
SERVE     := ..
TOP_SERVE := $(ROOT)/serving
BUILD     := build
NASM      ?= $(HOME)/plasm_work/tools/nasm/usr/bin/nasm
OBJDUMP   ?= /opt/rocm/llvm/bin/llvm-objdump
ARCH      ?= gfx1250
DSP_WINDOW ?= 32768

NASM_INC  := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx1250/runtime/ -I$(ROOT)/tools/prof/ -I$(TOP_SERVE)/
DEFS      := -DMS_SPX_TP4 -DDSP_WINDOW=$(DSP_WINDOW)
OBJFLAGS  := -f elf64 -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs
KFLAGS    := -f bin -Wall -Werror -w-unknown-warning -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx1250/runtime/ -DMS_SPX_TP4 -DDSP_WINDOW=$(DSP_WINDOW)

DSPARK_LOCAL_KERNELS := k_dsp_qkv_rope_ring k_dsp_gqa_splitkv k_dsp_markov_bias k_dsp_attn_bf16 k_dsp_attn_merge_bf16 k_dsp_markov_wmma k_dsp_final_norm k_dsp_trunk_norm
DSPARK_MUSE_SERVING_KERNELS := k_cb_df_taps_pack k_cb_df_gqa_splitkv_merge_fp8
DSPARK_MUSE_DF_KERNELS := k_df_dyn_conv_res_rmsnorm k_df_swiglu_gu_bf16
# also loaded by the runner, built by ../Makefile: k_cb_lmhead_sample_topk_ergo k_cb_embed_lookup
DSPARK_KERNELS := $(DSPARK_LOCAL_KERNELS) $(DSPARK_MUSE_SERVING_KERNELS) $(DSPARK_MUSE_DF_KERNELS)
DSPARK_BINS := $(patsubst %,$(BUILD)/%.bin,$(DSPARK_KERNELS))
DSPARK_OBJS := $(BUILD)/dspark_runner.o $(BUILD)/safetensors_dspark.o
INCS := dspark_consts.inc $(SERVE)/ergo_sample.inc $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc

.PHONY: all kernels verify linkcheck install gen clean
all: $(DSPARK_OBJS) $(DSPARK_BINS)
kernels: $(DSPARK_BINS)

$(BUILD):
	mkdir -p $@

$(BUILD)/dspark_runner.o: dspark_runner.asm $(INCS) | $(BUILD)
	$(NASM) $(NASM_INC) -I./ -I$(SERVE)/ $(DEFS) $(OBJFLAGS) $< -o $@

$(BUILD)/safetensors_dspark.o: safetensors_dspark.asm $(INCS) | $(BUILD)
	$(NASM) $(NASM_INC) -I./ $(DEFS) $(OBJFLAGS) $< -o $@

$(BUILD)/k_dsp_%.bin: kernels/k_dsp_%.asm | $(BUILD)
	$(NASM) $(KFLAGS) $< -o $@

$(BUILD)/k_dsp_trunk_norm.bin: kernels/k_dsp_final_norm.asm | $(BUILD)
	$(NASM) $(KFLAGS) -DTRUNK $< -o $@

$(BUILD)/k_cb_df_%.bin: $(MUSE)/serving/kernels/k_cb_df_%.asm | $(BUILD)
	$(NASM) $(KFLAGS) $< -o $@

$(BUILD)/k_df_%.bin: $(MUSE)/dflash2/kernels/k_df_%.asm | $(BUILD)
	$(NASM) $(KFLAGS) $< -o $@

# regenerate the two constant-patched Muse kernels and the two --dsp-attn2 kernels (kernels/ holds the generated output)
gen:
	python3 tools/gen_kernels.py
	python3 $(ERGO)/gen/gen_dsp_attn_bf16.py kernels

verify: $(DSPARK_BINS)
	@for b in $(DSPARK_BINS); do \
		python3 $(ROOT)/toolchain/verify/amdgpu.py --arch $(ARCH) --objdump $(OBJDUMP) --skip-desc 256 $$b | tail -n 1 || exit 1; \
	done
	python3 $(ROOT)/toolchain/verify/g1250_alu_hazards.py --objdump $(OBJDUMP) $(BUILD)/k_dsp_attn_bf16.bin $(BUILD)/k_dsp_attn_merge_bf16.bin

# --- link check: engine objects + a wrapper of ergo_batch.asm exporting the helpers ---
DSP_EXPORTS := cb_get_ws cb_alloc_ka cb_disp_gemm_bf16_opt cb_ar_8k_bf16_to_f32 cb_p2p_a
ENGINE_OBJS_NO_BATCH := $(filter-out $(SERVE)/build/ergo_batch.o,$(wildcard $(SERVE)/build/*.o))

$(BUILD)/ergo_batch_dspark.asm: $(SERVE)/ergo_batch.asm | $(BUILD)
	( for s in $(DSP_EXPORTS); do echo "global $$s"; done; echo '%include "ergo_batch.asm"' ) > $@

$(BUILD)/ergo_batch_dspark.o: $(BUILD)/ergo_batch_dspark.asm $(SERVE)/ergo_batch.asm | $(BUILD)
	$(NASM) $(NASM_INC) -I$(SERVE)/ -I$(ERGO)/ -DMS_SPX_TP4 -DKV_SWA_WINDOW_DEFAULT=512 $(OBJFLAGS) $< -o $@

linkcheck: $(DSPARK_OBJS) $(BUILD)/ergo_batch_dspark.o
	ld -static -nostdlib -z noexecstack -o $(BUILD)/ergo_serve_kfd_dspark_linkcheck \
		$(BUILD)/ergo_batch_dspark.o $(ENGINE_OBJS_NO_BATCH) $(DSPARK_OBJS)
	@nm $(BUILD)/ergo_serve_kfd_dspark_linkcheck | grep -E ' T (ergo_cb_dspark_init|ergo_cb_dspark_step)$$'

install: $(DSPARK_BINS)
	cp $(DSPARK_BINS) $(SERVE)/$(BUILD)/

clean:
	rm -rf $(BUILD)
