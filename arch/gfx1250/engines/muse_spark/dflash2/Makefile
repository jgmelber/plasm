# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

ROOT := ../../../../..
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
SPX_TP4 ?= 0
EXTRA_NASM :=
ifeq ($(SPX_TP4),1)
EXTRA_NASM += -DMS_SPX_TP4
endif

KERNELS := \
	k_df_gqa_128 \
	k_df_gqa_merge_128 \
	k_df_dyn_conv \
	k_df_qk_norm_rope_128 \
	k_df_swiglu_bf16 \
	k_df_reduce_splitk_w8g \
	k_df_lamport_ar_8gpu_w16g \
	k_df_dyn_conv_res_rmsnorm \
	k_df_gqa_128_w8g \
	k_df_lmhead_argmax_w8g \
	k_df_gemm_bf16_n128_tdm_sig \
	k_df_qkv_norm_rope_128 \
	k_df_swiglu_gu_bf16 \
	k_df_quant_bf16_to_fp8 \
	k_df_gemm_fp8_n128_tdm_sig \
	k_df_gemm_fp8_wmma_n128_tdm_sig \
	k_df_bf16_to_fp8 \
	k_df_quant_act_bf16_to_fp8 \
	k_df_rmsnorm_fp8 \
	k_df_taps_f32_to_fp8 \
	k_df_gqa_128_wmma_splitkv \
	k_df_gqa_128_wmma_merge
KERNEL_BINS := $(patsubst %,$(BUILD)/%.bin,$(KERNELS))

NASM_ELF_FLAGS := -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx1250/runtime -I. $(EXTRA_NASM) -f elf64

.PHONY: all verify clean kernel-bins

all: $(KERNEL_BINS) $(BUILD)/safetensors_dflash2.o $(BUILD)/dflash2_runner.o $(BUILD)/test_dflash2_bench.o $(BUILD)/test_dflash2_bench

# Every draft kernel dflash2_runner.asm can load; built by the top-level `make all`.
kernel-bins: $(KERNEL_BINS)

$(BUILD):
	mkdir -p $@

../build/kfd_mgpu.o: $(ROOT)/arch/gfx1250/runtime/kfd_mgpu.asm $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc
	$(MAKE) -C .. build/kfd_mgpu.o

PATCH_KDESC = python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(min(255,(len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()'

$(BUILD)/%.bin: kernels/%.asm $(ROOT)/toolchain/isa/gfx1250_strict.inc $(ROOT)/toolchain/isa/rdna4_gfx12.inc | $(BUILD)
	nasm $(NASM_INC) $(STRICT_NASM_FLAGS) -Wall -Werror -I $(ROOT)/toolchain/isa -f bin $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/safetensors_dflash2.o: safetensors_dflash2.asm dflash2_consts.inc $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) $(NASM_ELF_FLAGS) $< -o $@

$(BUILD)/dflash2_runner.o: dflash2_runner.asm dflash2_consts.inc $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) $(NASM_ELF_FLAGS) $< -o $@

$(BUILD)/test_dflash2_bench.o: test_dflash2_bench.asm dflash2_consts.inc $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) $(NASM_ELF_FLAGS) $< -o $@

$(BUILD)/test_dflash2_bench: $(BUILD)/test_dflash2_bench.o $(BUILD)/dflash2_runner.o $(BUILD)/safetensors_dflash2.o ../build/kfd_mgpu.o
	ld -static -nostdlib -z noexecstack -o $@ $^

verify: all
	@for k in $(KERNELS); do \
		python3 $(ROOT)/toolchain/verify/amdgpu.py --arch $(ARCH) --objdump $(OBJDUMP) --skip-desc 256 $(BUILD)/$$k.bin | tail -n 1 || exit 1; \
	done
	! readelf -lW $(BUILD)/test_dflash2_bench | grep -q INTERP
	readelf -lW $(BUILD)/test_dflash2_bench | grep GNU_STACK

clean:
	rm -rf $(BUILD)
