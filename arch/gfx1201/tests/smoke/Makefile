# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

ROOT := ../../../..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx1201/runtime/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/
BUILD := build

.PHONY: all verify run clean

all: $(BUILD)/kfd_smoke $(BUILD)/kfd_mgpu_smoke

$(BUILD):
	mkdir -p $@

$(BUILD)/k_smoke.bin: k_smoke.asm $(ROOT)/toolchain/isa/rdna4_gfx12.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -f bin $< -o $@

$(BUILD)/kfd.o: $(ROOT)/arch/gfx1201/runtime/kfd.asm $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -f elf64 $< -o $@

$(BUILD)/kfd_smoke.o: kfd_smoke.asm $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(BUILD)/k_smoke.bin | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -f elf64 $< -o $@

$(BUILD)/kfd_smoke: $(BUILD)/kfd_smoke.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

$(BUILD)/kfd_mgpu.o: $(ROOT)/arch/gfx1201/runtime/kfd_mgpu.asm $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -f elf64 $< -o $@

$(BUILD)/kfd_mgpu_smoke.o: kfd_smoke.asm $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(BUILD)/k_smoke.bin | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -DMGPU_TEST=1 -f elf64 $< -o $@

$(BUILD)/kfd_mgpu_smoke: $(BUILD)/kfd_mgpu_smoke.o $(BUILD)/kfd_mgpu.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

verify: $(BUILD)/k_smoke.bin $(BUILD)/kfd_smoke $(BUILD)/kfd_mgpu_smoke
	python3 $(ROOT)/toolchain/verify/amdgpu.py --skip-desc 256 $(BUILD)/k_smoke.bin
	! readelf -lW $(BUILD)/kfd_smoke | grep -q INTERP
	readelf -lW $(BUILD)/kfd_smoke | grep GNU_STACK
	! readelf -lW $(BUILD)/kfd_mgpu_smoke | grep -q INTERP
	readelf -lW $(BUILD)/kfd_mgpu_smoke | grep 'GNU_STACK .* RW '

run: $(BUILD)/kfd_smoke
	./$(BUILD)/kfd_smoke

clean:
	rm -rf $(BUILD)
