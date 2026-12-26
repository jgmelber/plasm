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
	k_dspark_markov_conf_k3 \
	k_allreduce_8gpu_k3 \
	k_embed_lookup_k3 \
	k_lmhead_argmax_k3

KERNEL_BINS := $(patsubst %,$(BUILD)/%.bin,$(KERNELS))

.PHONY: all kernels verify clean

all: $(KERNEL_BINS) $(BUILD)/kimi_k3_kfd

kernels: $(KERNEL_BINS)

$(BUILD):
	mkdir -p $@

$(BUILD)/%.bin: kernels/%.asm $(ROOT)/toolchain/isa/gfx1250_strict.inc $(ROOT)/toolchain/isa/rdna4_gfx12.inc Makefile | $(BUILD)
	nasm $(NASM_INC) $(STRICT_NASM_FLAGS) -Wall -Werror -I $(ROOT)/toolchain/isa -f bin $< -o $@

$(BUILD)/kfd_mgpu.o: $(ROOT)/arch/gfx1250/runtime/kfd_mgpu.asm $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc $(ROOT)/tools/prof/plasm_prof.asm $(ROOT)/tools/prof/plasm_prof.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx1250/runtime -f elf64 $< -o $@

$(BUILD)/kimi_k3_main.o: kimi_k3_main.asm kimi_k3_consts.inc $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc $(KERNEL_BINS) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx1250/runtime -I. -f elf64 $< -o $@

$(BUILD)/kimi_k3_kfd: $(BUILD)/kimi_k3_main.o $(BUILD)/kfd_mgpu.o
	ld -static -nostdlib -z noexecstack -o $@ $^

verify: $(KERNEL_BINS) $(BUILD)/kimi_k3_kfd
	@for k in $(KERNELS); do \
		python3 $(ROOT)/toolchain/verify/amdgpu.py --arch $(ARCH) --objdump $(OBJDUMP) --skip-desc 256 $(BUILD)/$$k.bin | tail -n 1 || exit 1; \
	done
	! readelf -lW $(BUILD)/kimi_k3_kfd | grep -q INTERP
	readelf -lW $(BUILD)/kimi_k3_kfd | grep GNU_STACK

clean:
	rm -rf $(BUILD)
