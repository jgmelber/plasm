# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

ROOT := ../../../..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx1201/runtime/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/
BUILD := build
KERNELS := k_df_quant_q8_1 k_df_swiglu k_df_rmsnorm k_df_dyn_conv \
           k_df_qk_norm_rope k_df_causal_gqa k_df_gemv_q8_b8 k_df_gemv_q4_0_b8
KERNEL_BINS := $(patsubst %,$(BUILD)/%.bin,$(KERNELS))

.PHONY: all kernels verify clean

all: $(BUILD)/bench_dflash2

kernels: $(KERNEL_BINS)

$(BUILD):
	mkdir -p $@

$(BUILD)/%.bin: kernels/%.asm $(ROOT)/toolchain/isa/rdna4_gfx12.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels -f bin $< -o $@

$(BUILD)/kfd.o: $(ROOT)/arch/gfx1201/runtime/kfd.asm $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx1201/runtime -f elf64 $< -o $@

$(BUILD)/bench_dflash2.o: bench_dflash2.asm $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(KERNEL_BINS) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx1201/runtime -I. -f elf64 $< -o $@

$(BUILD)/bench_dflash2: $(BUILD)/bench_dflash2.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

verify: $(KERNEL_BINS) $(BUILD)/bench_dflash2
	@for k in $(KERNELS); do \
		echo -n "$$k: "; \
		python3 $(ROOT)/toolchain/verify/amdgpu.py --skip-desc 256 $(BUILD)/$$k.bin | tail -n 1 || exit 1; \
	done
	! readelf -lW $(BUILD)/bench_dflash2 | grep -q INTERP
	readelf -lW $(BUILD)/bench_dflash2 | grep GNU_STACK

clean:
	rm -rf $(BUILD)
