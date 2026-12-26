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

GLM_KERNELS := \
	k_glm_embed_lookup \
	k_glm_rmsnorm_bf16 \
	k_glm_gemv_fp8 \
	k_glm_gemv_bf16 \
	k_glm_gemv_mxfp4 \
	k_glm_dense_gu_swiglu_mxfp4 \
	k_glm_mla_rope_kv \
	k_glm_mla_decode \
	k_glm_moe_gu_swiglu_mxfp4 \
	k_glm_moe_dn_accum_mxfp4 \
	k_glm_lamport_ar_res \
	k_glm_fill_u32 \
	k_glm_swiglu \
	k_glm_res_add \
	k_glm_lmhead_argmax

REUSED_MUSE_KERNELS := \
	k_gemv_mxfp4 \
	k_allreduce_8gpu

REUSED_ERGO_KERNELS := \
	k_ergo_router

ALL_BINS := \
	$(patsubst %,$(BUILD)/%.bin,$(GLM_KERNELS)) \
	$(patsubst %,$(BUILD)/%.bin,$(REUSED_MUSE_KERNELS)) \
	$(patsubst %,$(BUILD)/%.bin,$(REUSED_ERGO_KERNELS))

.PHONY: all verify clean

all: $(ALL_BINS) $(BUILD)/glm53_744b_kfd

$(BUILD):
	mkdir -p $@

$(BUILD)/k_glm_%.bin: kernels/k_glm_%.asm kernels/glm_dev_mem.inc $(ROOT)/toolchain/isa/gfx1250_strict.inc $(ROOT)/toolchain/isa/rdna4_gfx12.inc | $(BUILD)
	nasm $(NASM_INC) $(STRICT_NASM_FLAGS) -Wall -Werror -I $(ROOT)/toolchain/isa -I . -f bin $< -o $@

$(BUILD)/k_gemv_mxfp4.bin: ../muse_spark/kernels/k_gemv_mxfp4.asm $(ROOT)/toolchain/isa/gfx1250_strict.inc $(ROOT)/toolchain/isa/rdna4_gfx12.inc | $(BUILD)
	nasm $(NASM_INC) $(STRICT_NASM_FLAGS) -Wall -Werror -I $(ROOT)/toolchain/isa -f bin $< -o $@

$(BUILD)/k_allreduce_8gpu.bin: ../muse_spark/kernels/k_allreduce_8gpu.asm $(ROOT)/toolchain/isa/gfx1250_strict.inc $(ROOT)/toolchain/isa/rdna4_gfx12.inc | $(BUILD)
	nasm $(NASM_INC) $(STRICT_NASM_FLAGS) -Wall -Werror -I $(ROOT)/toolchain/isa -f bin $< -o $@

$(BUILD)/k_ergo_router.bin: ../ergo/kernels/k_ergo_router.asm $(ROOT)/toolchain/isa/gfx1250_strict.inc $(ROOT)/toolchain/isa/rdna4_gfx12.inc | $(BUILD)
	nasm $(NASM_INC) $(STRICT_NASM_FLAGS) -Wall -Werror -I $(ROOT)/toolchain/isa -f bin $< -o $@

$(BUILD)/kfd_mgpu.o: $(ROOT)/arch/gfx1250/runtime/kfd_mgpu.asm $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx1250/runtime -f elf64 $< -o $@

$(BUILD)/safetensors_glm53.o: safetensors_glm53.asm glm53_consts.inc $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx1250/runtime -I. -f elf64 $< -o $@

$(BUILD)/glm53_main.o: glm53_main.asm glm53_consts.inc $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc $(ALL_BINS) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx1250/runtime -I. -f elf64 $< -o $@

$(BUILD)/glm53_744b_kfd: $(BUILD)/glm53_main.o $(BUILD)/safetensors_glm53.o $(BUILD)/kfd_mgpu.o
	ld -static -nostdlib -z noexecstack -o $@ $^
	@! readelf -lW $@ | grep -q INTERP && echo "STATIC_ELF_OK: $@"

verify: $(ALL_BINS) $(BUILD)/glm53_744b_kfd
	@for b in $(ALL_BINS); do \
		python3 $(ROOT)/toolchain/verify/amdgpu.py --arch $(ARCH) --objdump $(OBJDUMP) --skip-desc 256 "$$b" > /dev/null || exit 1; \
		echo "ISA_PASS: $$b"; \
	done
	@! readelf -lW $(BUILD)/glm53_744b_kfd | grep -q INTERP && echo "STATIC_ELF_OK: $(BUILD)/glm53_744b_kfd"

clean:
	rm -rf $(BUILD)
