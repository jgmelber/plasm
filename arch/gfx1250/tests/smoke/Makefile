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

.PHONY: all verify run clean

all: $(BUILD)/kfd_smoke $(BUILD)/kfd_mgpu_smoke $(BUILD)/k_wmma_probe.bin

$(BUILD):
	mkdir -p $@

$(BUILD)/k_smoke.bin: k_smoke.asm $(ROOT)/toolchain/isa/gfx1250_strict.inc $(ROOT)/toolchain/isa/rdna4_gfx12.inc | $(BUILD)
	nasm $(NASM_INC) $(STRICT_NASM_FLAGS) -Wall -Werror -I $(ROOT)/toolchain/isa -f bin $< -o $@

$(BUILD)/k_wmma_probe.bin: $(ROOT)/arch/gfx1250/tools/k_wmma_probe.asm $(ROOT)/toolchain/isa/gfx1250_strict.inc $(ROOT)/toolchain/isa/rdna4_gfx12.inc | $(BUILD)
	nasm $(NASM_INC) $(STRICT_NASM_FLAGS) -Wall -Werror -I $(ROOT)/toolchain/isa -f bin $< -o $@

$(BUILD)/kfd.o: $(ROOT)/arch/gfx1250/runtime/kfd.asm $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -f elf64 $< -o $@

$(BUILD)/kfd_smoke.o: kfd_smoke.asm $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc $(BUILD)/k_smoke.bin | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -f elf64 $< -o $@

$(BUILD)/kfd_mgpu.o: $(ROOT)/arch/gfx1250/runtime/kfd_mgpu.asm $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc $(ROOT)/tools/prof/plasm_prof.asm $(ROOT)/tools/prof/plasm_prof.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -f elf64 $< -o $@

$(BUILD)/kfd_mgpu_smoke.o: kfd_smoke.asm $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc $(BUILD)/k_smoke.bin | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -DMGPU_TEST=1 -f elf64 $< -o $@

$(BUILD)/kfd_mgpu_smoke: $(BUILD)/kfd_mgpu_smoke.o $(BUILD)/kfd_mgpu.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

$(BUILD)/kfd_smoke: $(BUILD)/kfd_smoke.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

verify: $(BUILD)/k_smoke.bin $(BUILD)/k_wmma_probe.bin $(BUILD)/kfd_smoke $(BUILD)/kfd_mgpu_smoke
	python3 $(ROOT)/toolchain/verify/amdgpu.py --arch $(ARCH) --objdump $(OBJDUMP) --skip-desc 256 $(BUILD)/k_smoke.bin
	python3 $(ROOT)/toolchain/verify/amdgpu.py --arch $(ARCH) --objdump $(OBJDUMP) --skip-desc 256 $(BUILD)/k_wmma_probe.bin
	! readelf -lW $(BUILD)/kfd_smoke | grep -q INTERP
	! readelf -lW $(BUILD)/kfd_mgpu_smoke | grep -q INTERP
	readelf -lW $(BUILD)/kfd_smoke | grep GNU_STACK

run: $(BUILD)/kfd_smoke
	./$(BUILD)/kfd_smoke

clean:
	rm -rf $(BUILD)
