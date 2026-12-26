# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

ROOT := ../../../..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx1250/runtime/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/
BUILD := build
TARGET ?=
ifneq ($(TARGET),)
ARCH := $(TARGET)
endif
ARCH ?= gfx1250
STRICT_NASM_FLAGS :=
ifeq ($(ARCH),gfx1250-strict)
STRICT_NASM_FLAGS := -DGFX1250_STRICT=1
endif
OBJDUMP ?= /opt/rocm/llvm/bin/llvm-objdump

ERGO_KERNELS := \
	k_ergo_rmsnorm \
	k_ergo_blend_norm \
	k_ergo_gemv_bf16 \
	k_ergo_qk_rope_kv \
	k_ergo_gqa_decode \
	k_ergo_router \
	k_ergo_expert_norm_accum \
	k_ergo_lmhead_argmax \
	k_ergo_init_res_coeff \
	k_ergo_lamport_ar_4gpu \
	k_ergo_fill_u32 \
	k_ergo_moe_wmma_ind \
	k_ergo_moe_q4_ind \
	k_ergo_moe_norm_reduce_ind

REUSED_KERNELS := \
	k_quant_mxfp4 \
	k_f32_to_bf16

ALL_BINS := \
	$(patsubst %,$(BUILD)/%.bin,$(ERGO_KERNELS)) \
	$(patsubst %,$(BUILD)/%.bin,$(REUSED_KERNELS))

.PHONY: all clean

all: $(ALL_BINS) $(BUILD)/ergo_kfd

$(BUILD):
	mkdir -p $@

$(BUILD)/k_ergo_%.bin: kernels/k_ergo_%.asm $(ROOT)/toolchain/isa/gfx1250_strict.inc $(ROOT)/toolchain/isa/rdna4_gfx12.inc | $(BUILD)
	nasm $(NASM_INC) $(STRICT_NASM_FLAGS) -Wall -Werror -I $(ROOT)/toolchain/isa -f bin $< -o $@

$(BUILD)/%.bin: ../muse_spark/kernels/%.asm $(ROOT)/toolchain/isa/gfx1250_strict.inc $(ROOT)/toolchain/isa/rdna4_gfx12.inc | $(BUILD)
	nasm $(NASM_INC) $(STRICT_NASM_FLAGS) -Wall -Werror -I $(ROOT)/toolchain/isa -f bin $< -o $@

$(BUILD)/kfd_mgpu.o: $(ROOT)/arch/gfx1250/runtime/kfd_mgpu.asm $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx1250/runtime -f elf64 $< -o $@

$(BUILD)/safetensors_ergo.o: safetensors_ergo.asm ergo_consts.inc $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx1250/runtime -I. -f elf64 $< -o $@

$(BUILD)/ergo_main.o: ergo_main.asm ergo_consts.inc $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc $(ALL_BINS) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx1250/runtime -I. -f elf64 $< -o $@

$(BUILD)/ergo_kfd: $(BUILD)/ergo_main.o $(BUILD)/safetensors_ergo.o $(BUILD)/kfd_mgpu.o
	ld -static -nostdlib -o $@ $^
	@! readelf -lW $@ | grep -q INTERP && echo "STATIC_ELF_OK: $@"

clean:
	rm -rf $(BUILD)
