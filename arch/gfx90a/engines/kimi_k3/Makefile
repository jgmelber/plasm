# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

ROOT := ../../../..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx90a/runtime/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/
BUILD := build
ARCH ?= gfx90a
OBJDUMP ?= llvm-objdump

KERNELS := \
	k_rmsnorm_k3 \
	k_situ_mul_k3 \
	k_attn_res_k3 \
	k_gemv_fp8_k3 \
	k_gemv_mxfp4_k3 \
	k_gemv_bf16_k3 \
	k_kda_conv4_silu_k3 \
	k_kda_recurrent_k3 \
	k_mla_decode_k3 \
	k_moe_router_k3 \
	k_dspark_markov_conf_k3

KERNEL_BINS := $(patsubst %,$(BUILD)/%.bin,$(KERNELS))

.PHONY: all kernels verify clean

all: $(KERNEL_BINS) $(BUILD)/kimi_k3_gfx90a

kernels: $(KERNEL_BINS)

$(BUILD):
	mkdir -p $@

$(BUILD)/%.bin: kernels/%.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc Makefile | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I $(ROOT)/toolchain/isa -f bin $< -o $@

$(BUILD)/kfd.o: $(ROOT)/arch/gfx90a/runtime/kfd.asm $(ROOT)/arch/gfx90a/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx90a/runtime -f elf64 $< -o $@

$(BUILD)/kimi_k3_host.o: kimi_k3_host.asm kimi_k3_consts.inc $(ROOT)/arch/gfx90a/runtime/kfd_consts.inc $(KERNEL_BINS) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx90a/runtime -I. -f elf64 $< -o $@

$(BUILD)/kimi_k3_gfx90a: $(BUILD)/kimi_k3_host.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

verify: $(KERNEL_BINS) $(BUILD)/kimi_k3_gfx90a
	@for k in $(KERNELS); do \
		report=$$(python3 $(ROOT)/toolchain/verify/amdgpu.py --arch $(ARCH) --objdump $(OBJDUMP) --skip-desc 256 $(BUILD)/$$k.bin) || exit 1; \
		printf '%s\n' "$$report" | tail -n 1; \
	done
	python3 $(ROOT)/toolchain/verify/cdna4_verify.py --mcpu gfx90a --inc $(ROOT)/toolchain/isa/cdna2_gfx90a.inc
	! readelf -lW $(BUILD)/kimi_k3_gfx90a | grep -q INTERP
	readelf -lW $(BUILD)/kimi_k3_gfx90a | grep GNU_STACK

clean:
	rm -rf $(BUILD)
