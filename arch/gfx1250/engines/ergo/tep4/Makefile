# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Ergo TEP4 kernels for 4x MI455X (attention TP4, experts EP4), compiled from Gluon and imported as
# plasm macro assembly (see README.md). Only `hwtest` needs a GPU.
#
#   make [all]    assemble kernels/*.asm -> build/<name>.bin
#   make verify   plasm's static verifier on every image, for gfx1250
#   make parity   every image matches kernels/SHA256SUMS (compiler output + regen.sh xcnt fixes); fails by
#                 design once a kernel is hand-edited
#   make krun     build/krun, the spec-driven kernel runner (arch/gfx1250/tools/krun)
#   make hwtest   on-device tests against numpy references (gfx1250 host with /dev/kfd)
ROOT := ../../../../..
ISA := $(ROOT)/toolchain/isa
RT := $(ROOT)/arch/gfx1250/runtime
NASM_INC := -I$(ISA)/ -I$(RT)/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/
BUILD := build
# These kernels target gfx1250 only: ARCH/TARGET from the command line or a parent make are ignored.
GFX := gfx1250
OBJDUMP ?= /opt/rocm/llvm/bin/llvm-objdump
PYTHON ?= python3

KERNELS := $(basename $(notdir $(wildcard kernels/ergo_*.asm)))
BINS := $(patsubst %,$(BUILD)/%.bin,$(KERNELS))
# gfx1250_strict.inc is the file name of plasm's base gfx1250 include (every gfx1250 engine uses it)
ISA_INCS := $(ISA)/gfx1250_ext.inc $(ISA)/gfx1250_strict.inc $(ISA)/rdna4_gfx12.inc

.PHONY: all verify parity krun hwtest clean

all: $(BINS)

$(BUILD):
	mkdir -p $@

$(BUILD)/%.bin: kernels/%.asm $(ISA_INCS) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -f bin $< -o $@

verify: $(BINS)
	@for b in $(BINS); do \
	  $(PYTHON) $(ROOT)/toolchain/verify/amdgpu.py --arch $(GFX) --objdump $(OBJDUMP) --skip-desc 256 $$b \
	    > $$b.verify.txt 2>&1 || { cat $$b.verify.txt; exit 1; }; \
	done; echo "verify OK: $(words $(BINS)) kernels on $(GFX)"

parity: $(BINS)
	@cd $(BUILD) && sha256sum -c --quiet $(CURDIR)/kernels/SHA256SUMS && \
	  echo "parity OK: $(words $(BINS)) images match kernels/SHA256SUMS (compiler output + xcnt fixes)"

$(BUILD)/kfd_mgpu.o: $(RT)/kfd_mgpu.asm $(RT)/kfd_consts.inc $(ROOT)/tools/prof/plasm_prof.asm $(ROOT)/tools/prof/plasm_prof.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -f elf64 $< -o $@

$(BUILD)/krun: $(ROOT)/arch/gfx1250/tools/krun/krun.c $(BUILD)/kfd_mgpu.o
	gcc -O2 -Wall -Wextra -Werror -no-pie -o $@ $^ -lm

krun: $(BUILD)/krun

hwtest: $(BINS) $(BUILD)/krun
	$(PYTHON) hwtest/ergo_hwtest.py --build $(BUILD) $(HWTEST_ARGS)

clean:
	rm -rf $(BUILD)
