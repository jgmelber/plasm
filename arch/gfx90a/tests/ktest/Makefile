# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

ROOT := ../../../..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx90a/runtime/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/
BUILD := build
.PHONY: all clean
all: $(BUILD)/ktest
$(BUILD):
	mkdir -p $@
$(BUILD)/kfd.o: $(ROOT)/arch/gfx90a/runtime/kfd.asm $(ROOT)/arch/gfx90a/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx90a/runtime -f elf64 $< -o $@
$(BUILD)/ktest.o: ktest.asm $(ROOT)/arch/gfx90a/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx90a/runtime -f elf64 $< -o $@
$(BUILD)/ktest: $(BUILD)/ktest.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^
clean:
	rm -rf $(BUILD)
