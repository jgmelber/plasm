# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx90a/bench/Makefile - dispatch-overhead benchmark (gfx90a)
ROOT := ../../..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx90a/runtime/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/
BUILD := build
NASMH := nasm -Wall -Werror -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx90a/runtime
.PHONY: all probes
all: $(BUILD)/dispatch_bench
probes: all $(BUILD)/k_gridbar.bin $(BUILD)/k_kapatch.bin $(BUILD)/k_karead.bin $(BUILD)/k_mksynth.bin
$(BUILD):
	mkdir -p $@
$(BUILD)/%.bin: %.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -f bin $< -o $@
$(BUILD)/kfd.o: $(ROOT)/arch/gfx90a/runtime/kfd.asm $(ROOT)/arch/gfx90a/runtime/kfd_consts.inc | $(BUILD)
	$(NASMH) -f elf64 $< -o $@
$(BUILD)/dispatch_bench.o: dispatch_bench.asm $(BUILD)/k_empty.bin $(BUILD)/k_store.bin $(BUILD)/k_load.bin | $(BUILD)
	$(NASMH) -f elf64 $< -o $@
$(BUILD)/dispatch_bench: $(BUILD)/dispatch_bench.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^
