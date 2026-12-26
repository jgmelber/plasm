# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

ROOT := ../../../..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx90a/runtime/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/
BUILD := build
ARCH := gfx90a
OBJDUMP ?= /opt/rocm/llvm/bin/llvm-objdump

KERNELS := \
	k_embed_bf16 \
	k_rmsnorm_gemma \
	k_gemv_mxfp8 \
	k_gemv_mxfp4 \
	k_gemv_bf16 \
	k_gemv_f32 \
	k_qk_norm_rope_kv \
	k_gqa_decode \
	k_swigluoai \
	k_router_topk4 \
	k_argmax_f32

KERNEL_BINS := $(patsubst %,$(BUILD)/%.bin,$(KERNELS))

.PHONY: all verify clean

all: $(BUILD)/minimax_m31_gfx90a

$(BUILD):
	mkdir -p $@

$(BUILD)/%.bin: kernels/%.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -f bin $< -o $@

$(BUILD)/kfd.o: $(ROOT)/arch/gfx90a/runtime/kfd.asm $(ROOT)/arch/gfx90a/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -w-unknown-warning -I$(ROOT)/arch/gfx90a/runtime -f elf64 $< -o $@

$(BUILD)/minimax_host_gfx90a.o: minimax_host_gfx90a.asm minimax_consts.inc $(ROOT)/arch/gfx90a/runtime/kfd_consts.inc $(KERNEL_BINS) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -w-unknown-warning -I. -I$(ROOT)/arch/gfx90a/runtime -f elf64 $< -o $@

$(BUILD)/minimax_m31_gfx90a: $(BUILD)/minimax_host_gfx90a.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

verify: $(KERNEL_BINS) $(BUILD)/minimax_m31_gfx90a
	@for k in $(KERNELS); do \
		report=$$(python3 $(ROOT)/toolchain/verify/rdna.py --arch $(ARCH) --objdump $(OBJDUMP) --skip-desc 256 $(BUILD)/$$k.bin) || exit 1; \
		printf '%s\n' "$$report" | tail -n 1; \
	done
	! readelf -lW $(BUILD)/minimax_m31_gfx90a | grep -q INTERP
	@echo "STATIC_ELF_OK: $(BUILD)/minimax_m31_gfx90a"

clean:
	rm -rf $(BUILD)
