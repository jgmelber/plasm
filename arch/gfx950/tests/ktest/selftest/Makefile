# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

ROOT := ../../../../..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx950/runtime/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/
NASM ?= nasm
BUILD := build
all: $(BUILD)/k_red_test.bin
$(BUILD)/%.bin: %.asm $(ROOT)/toolchain/isa/cdna4_gfx950.inc
	@mkdir -p $(BUILD)
	$(NASM) $(NASM_INC) -f bin -Wall -Werror -o $@ $<
clean:
	rm -rf $(BUILD) jobs
