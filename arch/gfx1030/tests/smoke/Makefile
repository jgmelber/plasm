# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

ROOT := ../../../..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx1030/runtime/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/
BUILD := build

.PHONY: all verify run clean

all: $(BUILD)/kfd_smoke

$(BUILD):
	mkdir -p $@

$(BUILD)/k_smoke.bin: k_smoke.asm $(ROOT)/toolchain/isa/rdna2_gfx1030.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -f bin $< -o $@

$(BUILD)/kfd.o: $(ROOT)/arch/gfx1030/runtime/kfd.asm $(ROOT)/arch/gfx1030/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -f elf64 $< -o $@

$(BUILD)/kfd_smoke.o: kfd_smoke.asm $(ROOT)/arch/gfx1030/runtime/kfd_consts.inc $(BUILD)/k_smoke.bin | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -f elf64 $< -o $@

$(BUILD)/kfd_smoke: $(BUILD)/kfd_smoke.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

verify: $(BUILD)/k_smoke.bin $(BUILD)/kfd_smoke
	python3 $(ROOT)/toolchain/verify/cdna4_verify.py --mcpu gfx1030
	python3 $(ROOT)/toolchain/verify/amdgpu.py --arch gfx1030 --skip-desc 256 $(BUILD)/k_smoke.bin
	! readelf -lW $(BUILD)/kfd_smoke | grep -q INTERP
	readelf -lW $(BUILD)/kfd_smoke | grep GNU_STACK

run: $(BUILD)/kfd_smoke
	./$(BUILD)/kfd_smoke

clean:
	rm -rf $(BUILD)
